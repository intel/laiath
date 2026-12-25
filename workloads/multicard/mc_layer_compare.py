#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-layer comparison of two multicard harness dump trees (plan 6.3-6.5, WP6b; stdlib + numpy).

Dump tree (WP5/WP6a): `<dump>/hidden/index.jsonl` (rows {call, rank, layer, tensor, pos0, m, file, offset, n}, `file`
relative to the hidden dir, `offset` in bytes, `n` in f32) and `<dump>/logits/` (`logits.bin` + `logits.jsonl`). A dump
whose `index.jsonl` sits directly in `<dump>` is accepted too. Only rank 0 rows are compared.

Modes:
  floor --golden D --other label=D [--other label=D ...] --gguf SHARD1 --out floor.json
  gate  --golden D --cand D --gguf SHARD1 --floor floor.json [--harness-log LOG]
  hfref --golden D --hf-dump D   (final KL mean of the golden logits against HF logits, bound HFREF_KL_MAX)

Positions are keyed by (seq, absolute position). A new seq starts at every call whose `pos0` is 0. A call is `prefill`
when its `m` > 1 or its `pos0` is 0, else `decode` (the golden side decides the phase of a key).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modelenable"))  # precedent: tests/test_q4m_oracle.py:12
import me_metrics  # noqa: E402

# ----------------------------------------------------------------------------------------------- constants (DA-6)
COS_MIN_GAP = 5e-4        # cos mean bound: 1 - max(COS_MIN_GAP, FLOOR_FACTOR * (1 - c_mean_floor))
COS_MINPOS_GAP = 2e-3     # cos min-over-positions bound: 1 - max(COS_MINPOS_GAP, FLOOR_FACTOR * (1 - c_min_floor))
KL_MEAN_MIN = 1e-3        # KL mean bound: max(KL_MEAN_MIN, FLOOR_FACTOR * k_mean_floor)
KL_MAX_MIN = 2e-2         # KL max bound: max(KL_MAX_MIN, FLOOR_FACTOR * k_max_floor)
FLOOR_FACTOR = 4
FINAL_FLOOR_SLACK = 1.5   # final KL: slack over floor.final, the same 1.5 x raw-max rule as the thresholds.json row (plan 6.5)
HFREF_KL_MAX = 0.1        # V11 diagnostic bound (2b-2 PROXY, requirements.md:71)
KEY_PREFILL = "2b1.qwen4_35b_a3b.kl_mean.prefill_pair"
KEY_DECODE = "2b1.qwen4_35b_a3b.kl_mean.decode_pair"
N_LAYERS = 40
HC = 4
TENSORS = ("res", "mixer", "moe")
PHASES = ("prefill", "decode")
FLOOR_SCHEMA = "mc-floor/v1"
# The lens costs 2*hidden*vocab flops per position and side (about 1 GFLOP): KL is computed on a bounded set of
# positions per sequence and phase (evenly spaced, first and last included); cosine uses every position.
KL_MAX_POS_PREFILL = 24
KL_MAX_POS_DECODE = 64
LENS_CHUNK = 32

# ----------------------------------------------------------------------------------------------- GGUF reader
GGUF_MAGIC = b"GGUF"
T_F32, T_F16, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_BF16 = 0, 1, 8, 12, 13, 14, 30
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
# (elements per block, bytes per block)
BLOCK = {T_F32: (1, 4), T_F16: (1, 2), T_BF16: (1, 2), T_Q8_0: (32, 34), T_Q4_K: (256, 144), T_Q5_K: (256, 176),
         T_Q6_K: (256, 210)}
_KEEP_KEYS = ("general.alignment", "split.count", "split.no")


class _R:
    def __init__(self, fh):
        self.fh = fh

    def take(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")


def _skip_value(r, vtype):
    if vtype in _SCALAR:
        r.take(struct.calcsize(_SCALAR[vtype]))
    elif vtype == 8:
        r.string()
    elif vtype == 9:
        etype, n = r.unpack("<I"), r.unpack("<Q")
        if etype in _SCALAR:
            r.take(struct.calcsize(_SCALAR[etype]) * n)
        else:
            for _ in range(n):
                _skip_value(r, etype)
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


def _read_value(r, vtype):
    if vtype in _SCALAR:
        return r.unpack(_SCALAR[vtype])
    if vtype == 8:
        return r.string()
    _skip_value(r, vtype)
    return None


def read_gguf_table(path):
    """(meta, tensors) of one GGUF file: meta keeps scalar values only (arrays are skipped); tensors maps
    name -> {file, dims (GGUF order, ne0 first), type, offset (absolute byte offset in the file)}."""
    with open(path, "rb") as fh:
        r = _R(fh)
        if r.take(4) != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        r.unpack("<I")
        n_tensors, n_kv = r.unpack("<Q"), r.unpack("<Q")
        meta = {}
        for _ in range(n_kv):
            key, vtype = r.string(), r.unpack("<I")
            if vtype == 9:
                _skip_value(r, vtype)
            else:
                meta[key] = _read_value(r, vtype)
        infos = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.unpack("<Q") for _ in range(r.unpack("<I"))]
            ty, off = r.unpack("<I"), r.unpack("<Q")
            infos.append((name, dims, ty, off))
        align = int(meta.get("general.alignment", 32))
        pos = fh.tell()
        base = (pos + align - 1) // align * align
    tensors = {n: {"file": str(path), "dims": d, "type": t, "offset": base + o} for n, d, t, o in infos}
    return meta, tensors


def shard_paths(first):
    """All shard files of a split GGUF given the first shard (`...-00001-of-0000N.gguf`); a single file otherwise."""
    first = Path(first)
    m = re.match(r"^(.*)-(\d+)-of-(\d+)\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(3))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def read_gguf_all(first):
    """(meta of the first shard, merged tensor table over every shard)."""
    meta, tensors = None, {}
    for p in shard_paths(first):
        m, t = read_gguf_table(p)
        meta = meta if meta is not None else m
        tensors.update(t)
    return meta, tensors


# ----------------------------------------------------------------------------------------------- dequant
def _f16(b):
    return np.ascontiguousarray(b).view("<f2").reshape(-1).astype(np.float32)


def _scale_min_k4(sc):
    """sc [nb, 12] uint8 -> (scales [nb, 8], mins [nb, 8]) as float32 (ggml get_scale_min_k4)."""
    sc = sc.astype(np.uint8)
    d = np.empty((sc.shape[0], 8), np.uint8)
    m = np.empty((sc.shape[0], 8), np.uint8)
    d[:, :4], m[:, :4] = sc[:, 0:4] & 63, sc[:, 4:8] & 63
    d[:, 4:] = (sc[:, 8:12] & 0x0F) | ((sc[:, 0:4] >> 6) << 4)
    m[:, 4:] = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    return d.astype(np.float32), m.astype(np.float32)


def dequant_blocks(raw, ty):
    """Raw bytes of whole blocks of type `ty` -> flat float32 values."""
    raw = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8))
    elems, nbytes = BLOCK[ty]
    if raw.size % nbytes:
        raise ValueError(f"{raw.size} bytes is not a whole number of type-{ty} blocks")
    if ty == T_F32:
        return raw.view("<f4").astype(np.float32)
    if ty == T_F16:
        return raw.view("<f2").astype(np.float32)
    if ty == T_BF16:
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    b = raw.reshape(-1, nbytes)
    nb = b.shape[0]
    if ty == T_Q8_0:
        d = _f16(b[:, :2])[:, None]
        return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    if ty in (T_Q4_K, T_Q5_K):
        d, dmin = _f16(b[:, 0:2])[:, None], _f16(b[:, 2:4])[:, None]
        sc, mn = _scale_min_k4(b[:, 4:16])
        if ty == T_Q4_K:
            qs = b[:, 16:144].reshape(nb, 4, 32)
            lo, hi = (qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)
        else:
            qh = b[:, 16:48]
            qs = b[:, 48:176].reshape(nb, 4, 32)
            lo, hi = (qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)
            for j in range(4):
                lo[:, j, :] += ((qh >> (2 * j)) & 1).astype(np.float32) * 16.0
                hi[:, j, :] += ((qh >> (2 * j + 1)) & 1).astype(np.float32) * 16.0
        out = np.empty((nb, 4, 2, 32), np.float32)
        for j in range(4):
            out[:, j, 0, :] = d * sc[:, 2 * j, None] * lo[:, j, :] - dmin * mn[:, 2 * j, None]
            out[:, j, 1, :] = d * sc[:, 2 * j + 1, None] * hi[:, j, :] - dmin * mn[:, 2 * j + 1, None]
        return out.reshape(-1)
    if ty == T_Q6_K:
        ql = b[:, 0:128].reshape(nb, 2, 64)
        qh = b[:, 128:192].reshape(nb, 2, 32)
        sc = b[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
        d = _f16(b[:, 208:210])[:, None, None]
        out = np.empty((nb, 2, 4, 32), np.float32)
        lo0, lo1 = ql[:, :, 0:32], ql[:, :, 32:64]
        q = (
            (lo0 & 0x0F) | (((qh >> 0) & 3) << 4),
            (lo1 & 0x0F) | (((qh >> 2) & 3) << 4),
            (lo0 >> 4) | (((qh >> 4) & 3) << 4),
            (lo1 >> 4) | (((qh >> 6) & 3) << 4),
        )
        isel = (np.arange(32) // 16)[None, None, :]
        for k in range(4):
            s = np.take_along_axis(sc, np.broadcast_to(2 * k + isel, (nb, 2, 32)), axis=2)
            out[:, :, k, :] = d * s * (q[k].astype(np.float32) - 32.0)
        return out.reshape(-1)
    raise ValueError(f"unsupported ggml type {ty}")


def load_tensor(info, rows_per_chunk=4096):
    """Tensor of `read_gguf_table` as a float32 array shaped dims reversed (GGUF ne0 is the last numpy axis)."""
    dims, ty = info["dims"], info["type"]
    if ty not in BLOCK:
        raise ValueError(f"tensor type {ty} is not supported (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)")
    shape = tuple(reversed(dims))
    n = int(np.prod(shape))
    elems, nbytes = BLOCK[ty]
    cols = dims[0]
    if cols % elems:
        raise ValueError(f"row length {cols} is not a multiple of the block size {elems}")
    rows = n // cols
    row_bytes = cols // elems * nbytes
    out = np.empty((rows, cols), np.float32)
    with open(info["file"], "rb") as fh:
        fh.seek(info["offset"])
        for r0 in range(0, rows, rows_per_chunk):
            r1 = min(rows, r0 + rows_per_chunk)
            raw = np.frombuffer(fh.read((r1 - r0) * row_bytes), dtype=np.uint8)
            out[r0:r1] = dequant_blocks(raw, ty).reshape(r1 - r0, cols)
    return out.reshape(shape)


# ----------------------------------------------------------------------------------------------- lens
def rms_norm(x, gamma, eps):
    """x [..., n] * rsqrt(mean(x^2) + eps) * gamma, gamma applied as given (hf_ref_qwen4moe.rms :162 with plus1 False)."""
    x = np.asarray(x, np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(eps)) * np.asarray(gamma, np.float32)


def hc_norm(res, gamma, eps):
    """res [T, HC, H] -> per-stream RMS * gamma [HC*H] viewed [HC, H]. The GGUF stores w + 1 already: no +1 here."""
    return rms_norm(res, np.asarray(gamma, np.float32).reshape(HC, -1), eps)


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def hc_mix(xn, w_down, w_up):
    """Stream collapse [T, H]: (1/HC) sum_s xn_s * sigmoid(up(silu(down(xn) / HC))) (hf_ref :182)."""
    t = xn.shape[0]
    lo = _silu((xn.reshape(t, -1) @ w_down.T) / HC)
    gate = (lo @ w_up.T).reshape(t, HC, -1)
    return (xn * _sigmoid(gate)).sum(1) / HC


class Lens:
    """Fixed logit lens L: head HC norm + collapse + LM head (the engine applies no further norm, qwen4moe.rs:465-520)."""

    def __init__(self, hc_gamma, w_down, w_up, head, eps):
        self.gamma = np.asarray(hc_gamma, np.float32)
        self.w_down = np.asarray(w_down, np.float32)
        self.w_up = np.asarray(w_up, np.float32)
        self.head = np.asarray(head, np.float32)
        self.eps = float(eps)

    @classmethod
    def from_gguf(cls, first_shard):
        meta, tensors = read_gguf_all(first_shard)
        eps = next((v for k, v in meta.items() if k.endswith(".attention.layer_norm_rms_epsilon")), None)
        if eps is None:
            raise ValueError("GGUF has no *.attention.layer_norm_rms_epsilon")
        head_name = "output.weight" if "output.weight" in tensors else "token_embd.weight"
        need = ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", head_name)
        missing = [n for n in need if n not in tensors]
        if missing:
            raise ValueError(f"GGUF lacks tensors {missing}")
        return cls(*(load_tensor(tensors[n]) for n in need[:3]), load_tensor(tensors[head_name]), eps)

    def logits(self, res):
        """res [T, HC*H] (the dumped `res` rows) -> logits [T, vocab] float32."""
        res = np.asarray(res, np.float32)
        r = res.reshape(res.shape[0], HC, -1)
        mixed = hc_mix(hc_norm(r, self.gamma, self.eps), self.w_down, self.w_up)
        return mixed.astype(np.float32) @ self.head.T


# ----------------------------------------------------------------------------------------------- dump reader
class Dump:
    def __init__(self, root):
        root = Path(root)
        hidden = root / "hidden" if (root / "hidden" / "index.jsonl").exists() else root
        if not (hidden / "index.jsonl").exists():
            raise FileNotFoundError(f"no index.jsonl under {root} or {root}/hidden")
        self.root, self.hidden = root, hidden
        rows = [json.loads(l) for l in (hidden / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rows = [r for r in rows if r.get("rank", 0) == 0]
        seq_of, phase_of, cur = {}, {}, -1
        first = {}
        for r in rows:
            first.setdefault(r["call"], r)
        for call in sorted(first):
            r0 = first[call]
            if r0["pos0"] == 0:
                cur += 1
            seq_of[call] = max(cur, 0)
            phase_of[call] = "prefill" if (r0["m"] > 1 or r0["pos0"] == 0) else "decode"
        self.by_key = {}
        for r in rows:
            self.by_key.setdefault((r["layer"], r["tensor"]), []).append(r)
        self.seq_of, self.phase_of = seq_of, phase_of

    def layers(self):
        return sorted({l for l, _ in self.by_key})

    def has(self, layer, tensor):
        return (layer, tensor) in self.by_key

    def read(self, layer, tensor):
        """(keys [(seq, pos, phase)], data [N, d] float32) of one layer and tensor, rows in call order."""
        keys, parts = [], []
        for r in sorted(self.by_key[(layer, tensor)], key=lambda r: r["call"]):
            m, n = r["m"], r["n"]
            a = np.fromfile(self.hidden / r["file"], dtype="<f4", count=n, offset=r["offset"])
            if a.size != n:
                raise ValueError(f"{r['file']}: short read at offset {r['offset']}")
            parts.append(a.reshape(m, n // m))
            seq, ph = self.seq_of[r["call"]], self.phase_of[r["call"]]
            keys += [(seq, r["pos0"] + i, ph) for i in range(m)]
        return keys, (np.concatenate(parts) if parts else np.zeros((0, 0), np.float32))


def _pick(idx, limit):
    """Evenly spaced subset of the sorted index list `idx` of at most `limit` entries, first and last kept."""
    if len(idx) <= limit:
        return list(idx)
    sel = np.unique(np.linspace(0, len(idx) - 1, limit).round().astype(int))
    return [idx[i] for i in sel]


def _kl_rows(lens, g, c):
    out = []
    for i in range(0, g.shape[0], LENS_CHUNK):
        out.extend(float(v) for v in me_metrics.kl(lens.logits(g[i:i + LENS_CHUNK]), lens.logits(c[i:i + LENS_CHUNK])))
    return out


# The lens runs in forked worker processes: numpy on the box links the single-threaded reference BLAS (about 3 GFLOP/s),
# so one process needs hours for the ~45 TFLOP of a floor run. Each row's logits are the same whichever process computes
# them; the head matrix is shared copy-on-write.
LENS_WORKERS_MAX = 64
_POOL = {"lens": None, "pool": None}


def _pool_task(args):
    return _kl_rows(_POOL["lens"], *args)


def _lens_kl(lens, g, c):
    n = g.shape[0]
    try:
        workers = min(LENS_WORKERS_MAX, len(os.sched_getaffinity(0)), n)
    except AttributeError:  # no sched_getaffinity (Windows, macOS)
        workers = 1
    if workers <= 1 or "fork" not in mp.get_all_start_methods():
        return _kl_rows(lens, g, c)
    if _POOL["lens"] is not lens:
        if _POOL["pool"] is not None:
            _POOL["pool"].close()
            _POOL["pool"].join()
        _POOL["lens"] = lens
        _POOL["pool"] = mp.get_context("fork").Pool(min(LENS_WORKERS_MAX, len(os.sched_getaffinity(0))))
    step = -(-n // workers)
    parts = _POOL["pool"].map(_pool_task, [(g[i:i + step], c[i:i + step]) for i in range(0, n, step)])
    return [v for p in parts for v in p]


def layer_stats(golden, other, lens, layers, tensors=TENSORS):
    """{(tensor, phase): {layer: {"c_mean", "c_min", "k_mean", "k_max", "n"}}} of `other` against `golden` (k_* for res
    only, None when the lens is None or no KL position exists). A tensor missing on either side is skipped."""
    out = {}
    for layer in layers:
        for tensor in tensors:
            if not (golden.has(layer, tensor) and other.has(layer, tensor)):
                continue
            gk, gd = golden.read(layer, tensor)
            ok, od = other.read(layer, tensor)
            where = {(s, p): i for i, (s, p, _) in enumerate(ok)}
            pairs = [(i, where[(s, p)], ph) for i, (s, p, ph) in enumerate(gk) if (s, p) in where]
            for phase in PHASES:
                sel = [(i, j) for i, j, ph in pairs if ph == phase]
                if not sel:
                    continue
                cos = [me_metrics.cosine_similarity(gd[i], od[j]) for i, j in sel]
                row = {"c_mean": float(np.mean(cos)), "c_min": float(np.min(cos)), "k_mean": None, "k_max": None,
                       "n": len(sel)}
                if tensor == "res" and lens is not None:
                    by_seq = {}
                    for i, j in sel:
                        by_seq.setdefault(gk[i][0], []).append((i, j))
                    chosen = []
                    for _, lst in sorted(by_seq.items()):
                        chosen += _pick(lst, KL_MAX_POS_PREFILL if phase == "prefill" else KL_MAX_POS_DECODE)
                    kl = _lens_kl(lens, gd[[i for i, _ in chosen]], od[[j for _, j in chosen]])
                    row["k_mean"], row["k_max"] = float(np.mean(kl)), float(np.max(kl))
                out.setdefault((tensor, phase), {})[layer] = row
    return out


# ----------------------------------------------------------------------------------------------- floor and bounds
def make_floor(stats_list, finals, n_layers=N_LAYERS):
    """floor.json dict from a list of `layer_stats` results (one per comparison) and `final_kl` results (or None)."""
    tensors = {}
    keys = sorted({k for s in stats_list for k in s})
    for tensor, phase in keys:
        layers = sorted({l for s in stats_list for l in s.get((tensor, phase), {})})
        rows = []
        for l in layers:
            cs = [s[(tensor, phase)][l] for s in stats_list if l in s.get((tensor, phase), {})]
            row = {"layer": l, "c_mean": min(c["c_mean"] for c in cs), "c_min": min(c["c_min"] for c in cs)}
            ks = [c["k_mean"] for c in cs if c["k_mean"] is not None]
            if ks:
                row["k_mean"] = max(ks)
                row["k_max"] = max(c["k_max"] for c in cs if c["k_max"] is not None)
            rows.append(row)
        tensors.setdefault(tensor, {})[phase] = rows
    final = {}
    for ph in PHASES:
        vals = [f[ph] for f in finals if f and f.get(ph) is not None]
        final[f"{ph}_kl_mean"] = max(vals) if vals else None
    return {"schema": FLOOR_SCHEMA, "factor": FLOOR_FACTOR, "n_layers": n_layers, "tensors": tensors, "final": final}


def floor_lookup(floor, tensor, phase, layer):
    for r in (floor or {}).get("tensors", {}).get(tensor, {}).get(phase, []):
        if r["layer"] == layer:
            return r
    return {}


def bounds(fr):
    """DA-6 bounds of one floor row `fr` (empty = no floor measured: the minimum gaps alone)."""
    c_mean, c_min = fr.get("c_mean", 1.0), fr.get("c_min", 1.0)
    k_mean, k_max = fr.get("k_mean", 0.0), fr.get("k_max", 0.0)
    return {"cos": 1 - max(COS_MIN_GAP, FLOOR_FACTOR * (1 - c_mean)),
            "cosmin": 1 - max(COS_MINPOS_GAP, FLOOR_FACTOR * (1 - c_min)),
            "kl": max(KL_MEAN_MIN, FLOOR_FACTOR * k_mean),
            "klmax": max(KL_MAX_MIN, FLOOR_FACTOR * k_max)}


def _f(v):
    return "n/a" if v is None else f"{v:.6g}"


def evaluate(stats, floor, layers):
    """(MC-LAYER lines, sorted failed layer list) of `layer_stats` output against the floor."""
    lines, failed = [], set()
    for layer in layers:
        for tensor in TENSORS:
            for phase in PHASES:
                s = stats.get((tensor, phase), {}).get(layer)
                if s is None:
                    continue
                b = bounds(floor_lookup(floor, tensor, phase, layer))
                ok = s["c_mean"] >= b["cos"] and s["c_min"] >= b["cosmin"]
                kl_part = "kl=n/a klmax=n/a bound=n/a bmax=n/a"
                if s["k_mean"] is not None:
                    ok = ok and s["k_mean"] <= b["kl"] and s["k_max"] <= b["klmax"]
                    kl_part = f"kl={_f(s['k_mean'])} klmax={_f(s['k_max'])} bound={_f(b['kl'])} bmax={_f(b['klmax'])}"
                if not ok:
                    failed.add(layer)
                lines.append(f"MC-LAYER l={layer} tensor={tensor} phase={phase} cos={_f(s['c_mean'])} "
                             f"cosmin={_f(s['c_min'])} bound={_f(b['cos'])} bmin={_f(b['cosmin'])} {kl_part}"
                             + ("" if ok else " FAIL"))
    return lines, sorted(failed)


# ----------------------------------------------------------------------------------------------- final logits
def logits_dir(dump):
    d = Path(dump)
    return d / "logits" if (d / "logits" / "logits.jsonl").exists() else d


def final_kl(golden, other):
    """Mean KL(golden || other) over rows matched by (seq, pos): {"all", "prefill", "decode", "n"}; None when no match."""
    gl = me_metrics.read_logits(logits_dir(golden))
    ol = {(l["seq"], l["pos"]): r for l, r in me_metrics.read_logits(logits_dir(other)) if r is not None}
    by = {"prefill": [], "decode": [], "all": []}
    for l, r in gl:
        q = ol.get((l["seq"], l["pos"]))
        if r is None or q is None:
            continue
        v = float(me_metrics.kl(r, q))
        by["all"].append(v)
        by["prefill" if l["phase"].startswith("prefill") else "decode"].append(v)
    if not by["all"]:
        return None
    out = {k: (float(np.mean(v)) if v else None) for k, v in by.items()}
    out["n"] = len(by["all"])
    return out


def final_bounds(floor=None, thresholds=None):
    """(prefill, decode) final KL mean bounds: the thresholds row, raised to FINAL_FLOOR_SLACK x floor.final, capped at HFREF_KL_MAX."""
    th = me_metrics.load_thresholds() if thresholds is None else thresholds
    out = []
    for ph, key in (("prefill", KEY_PREFILL), ("decode", KEY_DECODE)):
        b = float(th[key]["value"])
        f = (floor or {}).get("final", {}).get(f"{ph}_kl_mean")
        if f is not None:
            b = max(b, FINAL_FLOOR_SLACK * f)
        out.append(min(HFREF_KL_MAX, b))
    return out[0], out[1]


# ----------------------------------------------------------------------------------------------- modes
def run_gate(golden, cand, lens, floor, layers, harness_log=None, thresholds=None, out=print):
    """Prints the gate lines; returns True on PASS."""
    stats = layer_stats(Dump(golden), Dump(cand), lens, layers)
    lines, failed = evaluate(stats, floor, layers)
    for l in lines:
        out(l)
    ok = not failed and bool(lines)
    out(f"MC-LAYER-SUMMARY {'PASS' if ok else 'FAIL'} failed_layers={','.join(map(str, failed)) if failed else 'none'}")
    fin = final_kl(golden, cand)
    if fin is not None:
        bp, bd = final_bounds(floor, thresholds)
        fok = all(fin[p] is None or fin[p] <= b for p, b in (("prefill", bp), ("decode", bd)))
        ffl = (floor or {}).get("final", {})
        out(f"MC-FINAL {'PASS' if fok else 'FAIL'} kl_mean={_f(fin['all'])} prefill={_f(fin['prefill'])} "
            f"decode={_f(fin['decode'])} bound_prefill={_f(bp)} bound_decode={_f(bd)} "
            f"floor_prefill={_f(ffl.get('prefill_kl_mean'))} floor_decode={_f(ffl.get('decode_kl_mean'))}")
        ok = ok and fok
    if harness_log:
        m = re.search(r"MC-IDX-HASH-SUMMARY .*?sparse=(\d+)", Path(harness_log).read_text(encoding="utf-8", errors="replace"))
        if not m:
            out(f"MC-IDX sparse_layers=missing (no MC-IDX-HASH-SUMMARY line in {harness_log})")
            ok = False
        else:
            out(f"MC-IDX sparse_layers={m.group(1)}")
    out(f"MC-GATE {'PASS' if ok else 'FAIL'}")
    return ok


def run_floor(golden, others, lens, out_path, n_layers=N_LAYERS, out=print):
    """`others` = [(label, dump)]. Writes floor.json; True when every tensor and phase holds `n_layers` layers."""
    d0 = Dump(golden)
    layers = [l for l in d0.layers() if l < n_layers]
    stats_list, finals, decode_all = [], [], True
    for _, dump in others:
        s = layer_stats(d0, Dump(dump), lens, layers)
        stats_list.append(s)
        decode_all = decode_all and any(ph == "decode" for _, ph in s)
        finals.append(final_kl(golden, dump))
    floor = make_floor(stats_list, finals, n_layers)
    Path(out_path).write_text(json.dumps(floor, indent=1), encoding="utf-8")
    counts = [len(rows) for ph in floor["tensors"].values() for rows in ph.values()]
    ok = bool(counts) and all(c == n_layers for c in counts)
    out(f"MC-FLOOR written layers={min(counts) if counts else 0}")
    out(f"MC-FLOOR decode measured={'yes' if decode_all else 'no'} "
        f"loopback={'yes' if any(l == 'loopback' for l, _ in others) else 'no'}")
    return ok


def run_hfref(golden, hf_dump, out=print):
    fin = final_kl(golden, hf_dump)
    if fin is None:
        out("MC-HFREF FAIL final_kl_mean=none (no rows matched by seq and pos)")
        return False
    ok = fin["all"] <= HFREF_KL_MAX
    out(f"MC-HFREF {'PASS' if ok else 'FAIL'} final_kl_mean={_f(fin['all'])}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["floor", "gate", "hfref"])
    ap.add_argument("--golden", required=True)
    ap.add_argument("--other", action="append", default=[], help="floor: label=<dump>, repeatable")
    ap.add_argument("--cand")
    ap.add_argument("--gguf", help="first shard of the model GGUF (lens tensors)")
    ap.add_argument("--out", help="floor: floor.json path")
    ap.add_argument("--floor", help="gate: floor.json path")
    ap.add_argument("--harness-log")
    ap.add_argument("--hf-dump")
    ap.add_argument("--layers", type=int, default=N_LAYERS)
    a = ap.parse_args(argv)
    if a.mode == "hfref":
        if not a.hf_dump:
            ap.error("hfref needs --hf-dump")
        return 0 if run_hfref(a.golden, a.hf_dump) else 1
    if not a.gguf:
        ap.error(f"{a.mode} needs --gguf")
    lens = Lens.from_gguf(a.gguf)
    if a.mode == "floor":
        if not a.other or not a.out:
            ap.error("floor needs --other label=<dump> and --out")
        others = []
        for o in a.other:
            label, _, d = o.partition("=")
            if not d:
                ap.error(f"--other {o!r} is not label=<dump>")
            others.append((label, d))
        return 0 if run_floor(a.golden, others, lens, a.out, a.layers) else 1
    if not a.cand or not a.floor:
        ap.error("gate needs --cand and --floor")
    floor = json.loads(Path(a.floor).read_text(encoding="utf-8"))
    layers = [l for l in Dump(a.golden).layers() if l < a.layers]
    return 0 if run_gate(a.golden, a.cand, lens, floor, layers, a.harness_log) else 1


if __name__ == "__main__":
    sys.exit(main())
