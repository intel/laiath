#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Layer-streamed CPU reference forward of the muse_glimmer text path (model-enable reference oracle).

Written from the transformers 5.23 `modeling_muse_glimmer.py` graph (line numbers of that file, cited as HFM <n>, are in
the scope fact table `hf-modeling-facts.md`); the engine is not imported. CPU, f32 activations, one decoder layer
resident at a time, teacher-forced logits at every position, text input only.

Weight sources (`--weights`):
  bf16            safetensors of --hf-dir, names `model.language_model.layers.N.*`
  gguf:<path>     GGUF tensors dequantized with gguf-py; the four layer norms store `1 + w`, so `w = w_gguf - 1`
                  (the final `output_norm` is stored plain). The q/k norm tensors are not used for compute (the
                  reference q/k norm has no weight, the config `qk_scale_factor` is used); they are checked constant.

  --hf-dir <d> --probe-layer 0,3 [--tokens 8] [--head] [--weights ...]   run those layers on a short id run
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import torch
    from safetensors import safe_open
except ImportError as e:
    raise SystemExit(f"hf_ref_muse_glimmer: {e}")

MODEL_TYPE = "muse_glimmer"
LAYER = "model.language_model.layers.{}."
EMBED = "model.language_model.embed_tokens.weight"
FINAL_NORM = "model.language_model.norm.weight"
HEAD = "lm_head.weight"
QBLOCK = 256  # attention query block (keeps the score tensor bounded at long sequences)
HEAD_CHUNK = 8192  # vocab rows per head matmul
QKNORM_TOL = 1e-6


class RefError(Exception):
    pass


# --------------------------------------------------------------------------------------------- config
class Cfg:
    def __init__(self, raw):
        t = raw.get("text_config") or raw
        self.vocab = int(t["vocab_size"])
        self.H = int(t["hidden_size"])
        self.inter = int(t["intermediate_size"])
        self.n_layers = int(t["num_hidden_layers"])
        self.nh = int(t["num_attention_heads"])
        self.nkv = int(t["num_key_value_heads"])
        self.hd = int(t["head_dim"])
        self.eps = float(t["rms_norm_eps"])
        self.post_eps = float(t.get("post_norm_eps", 1e-8))  # HFM 370-373
        self.qk_scale = float(t.get("qk_scale_factor", 3.87))  # HFM 330
        self.out_mult = float(t.get("output_multiplier", 0.19611613513818404))  # HFM 1176-1181
        self.softcap = float(t.get("final_logit_softcapping", 20.0))
        self.window = t.get("sliding_window", 2048)
        self.layer_types = list(t.get("layer_types") or
                                ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                                 for i in range(self.n_layers)])
        rp = t.get("rope_parameters") or {}
        self.theta = float(rp.get("rope_theta", t.get("rope_theta", 500000.0)))  # one cos/sin table, HFM 158-170
        lrt = t.get("layer_rope_theta")
        if lrt is None:  # config default: every 4th layer counted backward from the last is NoPE
            lrt = [0 if (self.n_layers - 1 - i) % 4 == 0 else self.theta for i in range(self.n_layers)]
        self.layer_rope_theta = list(lrt)
        self.gate = True  # attention output gate on (HFM 358); a test switch only
        self.eos = t.get("eos_token_id")


def load_cfg(hf_dir):
    p = Path(hf_dir) / "config.json"
    if not p.is_file():
        raise RefError("no-config")
    return Cfg(json.loads(p.read_text(encoding="utf-8")))


def is_muse_glimmer(raw):
    return isinstance(raw, dict) and raw.get("model_type") == MODEL_TYPE


def weights_source_id(weights):
    """'bf16' | 'gguf:<file basename>' (never a resolved path: it enters a cache key)."""
    if weights == "bf16":
        return "bf16"
    if isinstance(weights, str) and weights.startswith("gguf:"):
        return "gguf:" + Path(weights[5:]).name
    raise RefError(f"weights {weights!r}: expected bf16 or gguf:<path>")


# --------------------------------------------------------------------------------------------- weight sources
class Bf16Src:
    def __init__(self, hf_dir, cfg):
        self.dir, self.cfg = Path(hf_dir), cfg
        idx = self.dir / "model.safetensors.index.json"
        if idx.is_file():
            self.map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            one = self.dir / "model.safetensors"
            with safe_open(str(one), "pt", "cpu") as f:
                self.map = {k: one.name for k in f.keys()}
        self._h = {}

    def _handle(self, name):
        shard = self.map[name]
        if shard not in self._h:
            self._h[shard] = safe_open(str(self.dir / shard), "pt", "cpu")
        return self._h[shard]

    def embed_rows(self, ids):
        sl = self._handle(EMBED).get_slice(EMBED)
        rows = {i: sl[i:i + 1].float()[0] for i in sorted(set(ids))}
        return torch.stack([rows[i] for i in ids])

    def layer(self, i):
        p = LAYER.format(i)
        g = lambda n: self._handle(p + n).get_tensor(p + n)
        return {"in_norm": g("input_layernorm.weight"), "post_attn_norm": g("post_attention_layernorm.weight"),
                "pre_ffn_norm": g("pre_feedforward_layernorm.weight"),
                "post_ffn_norm": g("post_feedforward_layernorm.weight"),
                "q": g("self_attn.q_proj.weight"), "k": g("self_attn.k_proj.weight"),
                "v": g("self_attn.v_proj.weight"), "g": g("self_attn.gate_proj.weight"),
                "o": g("self_attn.o_proj.weight"), "gate": g("mlp.gate_proj.weight"),
                "up": g("mlp.up_proj.weight"), "down": g("mlp.down_proj.weight")}

    def final_norm(self):
        return self._handle(FINAL_NORM).get_tensor(FINAL_NORM).float()

    def head_chunks(self):
        sl = self._handle(HEAD).get_slice(HEAD)
        n = sl.get_shape()[0]
        for a in range(0, n, HEAD_CHUNK):
            yield a, sl[a:min(a + HEAD_CHUNK, n)].float()


def unpermute_qk(w, n_head):
    """Undo the GGUF converter's q/k row permute (llama `permute`: HF row h*hd + j*hd/2 + i is stored at
    h*hd + 2*i + j) so the NEOX RoPE below sees the HF row order. w [n_head * hd, in]."""
    rows, cols = w.shape
    hd = rows // n_head
    return w.reshape(n_head, hd // 2, 2, cols).transpose(1, 2).reshape(rows, cols)


class GgufSrc:
    def __init__(self, path, cfg):
        try:
            import gguf
            from gguf.quants import dequantize
        except ImportError as e:
            raise RefError(f"gguf-py missing: {e}")
        self._gguf, self._deq, self.cfg = gguf, dequantize, cfg
        self.t = {t.name: t for t in gguf.GGUFReader(str(path)).tensors}
        self._check_qknorm()

    def _full(self, name):
        if name not in self.t:
            raise RefError(f"gguf tensor missing: {name}")
        t = self.t[name]
        return torch.from_numpy(np.ascontiguousarray(self._deq(t.data, t.tensor_type), dtype=np.float32))

    def _rows(self, name, a, b):
        t = self.t[name]
        return torch.from_numpy(np.ascontiguousarray(self._deq(t.data[a:b], t.tensor_type), dtype=np.float32))

    def _check_qknorm(self):
        """The loaded GGUF q/k norm weights must be the constants the reference graph implies (qk_scale_factor, 1.0)."""
        c = self.cfg
        for i in range(c.n_layers):
            q, k = self._full(f"blk.{i}.attn_q_norm.weight"), self._full(f"blk.{i}.attn_k_norm.weight")
            if float((q - c.qk_scale).abs().max()) > QKNORM_TOL or float((k - 1.0).abs().max()) > QKNORM_TOL:
                raise RefError(f"qk norm not constant layer={i}")
        print(f"QKNORM layers={c.n_layers} q={c.qk_scale:g} k=1 const=true", flush=True)

    def embed_rows(self, ids):
        rows = {i: self._rows("token_embd.weight", i, i + 1)[0] for i in sorted(set(ids))}
        return torch.stack([rows[i] for i in ids])

    def layer(self, i):
        f, p, c = self._full, f"blk.{i}.", self.cfg
        return {"in_norm": f(p + "attn_norm.weight") - 1.0, "post_attn_norm": f(p + "post_attention_norm.weight") - 1.0,
                "pre_ffn_norm": f(p + "ffn_norm.weight") - 1.0, "post_ffn_norm": f(p + "post_ffw_norm.weight") - 1.0,
                "q": unpermute_qk(f(p + "attn_q.weight"), c.nh), "k": unpermute_qk(f(p + "attn_k.weight"), c.nkv),
                "v": f(p + "attn_v.weight"),
                "g": f(p + "attn_gate.weight"), "o": f(p + "attn_output.weight"),
                "gate": f(p + "ffn_gate.weight"), "up": f(p + "ffn_up.weight"), "down": f(p + "ffn_down.weight")}

    def final_norm(self):
        return self._full("output_norm.weight")

    def head_chunks(self):
        n = self.t["output.weight"].data.shape[0]
        for a in range(0, n, HEAD_CHUNK):
            yield a, self._rows("output.weight", a, min(a + HEAD_CHUNK, n))


def open_source(hf_dir, cfg, weights):
    weights_source_id(weights)
    return Bf16Src(hf_dir, cfg) if weights == "bf16" else GgufSrc(weights[5:], cfg)


def available(hf_dir):
    """None when the checkpoint is usable by this reference, else a reason string. Reads no tensor."""
    d = Path(hf_dir)
    if not d.is_dir():
        return "no-dir"
    p = d / "config.json"
    if not p.is_file():
        return "no-config"
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not is_muse_glimmer(raw):
        return f"model-type-{raw.get('model_type')}"
    if not any(d.glob("*.safetensors")):
        return "no-safetensors"
    text = raw.get("text_config") or {}
    if raw.get("quantization_config") or text.get("quantization_config"):
        return "quantized"
    dt = raw.get("torch_dtype") or raw.get("dtype") or text.get("torch_dtype") or text.get("dtype")
    if str(dt).replace("torch.", "") != "bfloat16":
        return f"dtype-{dt}"
    try:
        cfg = Cfg(raw)
        src = Bf16Src(d, cfg)
    except (KeyError, ValueError, OSError) as e:
        return f"build-failed {type(e).__name__}: {e}"
    need = [EMBED, FINAL_NORM, HEAD]
    for i in range(cfg.n_layers):
        p = LAYER.format(i)
        need += [p + s for s in ("input_layernorm.weight", "post_attention_layernorm.weight",
                                 "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
                                 "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                 "self_attn.gate_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
                                 "mlp.up_proj.weight", "mlp.down_proj.weight")]
    missing = [k for k in need if k not in src.map]
    if missing:
        return f"key-mismatch {len(missing)} first={missing[0]}"
    return None


# --------------------------------------------------------------------------------------------- numerics
def rms_noweight(x, eps):
    """MuseGlimmerRMSNorm(with_scale=False): x * (mean(x^2) + eps)^-0.5 (HFM 101-119)."""
    return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)


def centered_norm(x, w, eps):
    """MuseGlimmerTextCenteredRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w) (HFM 122-135)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def lin(x, w):
    return x @ w.float().T


def rope(x, theta, t0=0):
    """Neox / rotate_half RoPE over the full head dim; x [T, heads, hd] (HFM 158-170, 205-225)."""
    t, _, hd = x.shape
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = (torch.arange(t0, t0 + t, dtype=torch.float32)[:, None] * inv[None])
    cos, sin = torch.cat([ang.cos()] * 2, -1)[:, None, :], torch.cat([ang.sin()] * 2, -1)[:, None, :]
    h = hd // 2
    return x * cos + torch.cat([-x[..., h:], x[..., :h]], -1) * sin


def attention(cfg, lw, i, x):
    """Gated GQA attention over x [T, H] (already input-normed): HFM 276-361."""
    t = x.shape[0]
    q = lin(x, lw["q"]).view(t, cfg.nh, cfg.hd)
    k = lin(x, lw["k"]).view(t, cfg.nkv, cfg.hd)
    v = lin(x, lw["v"]).view(t, cfg.nkv, cfg.hd)
    q = rms_noweight(q, cfg.eps) * cfg.qk_scale  # HFM 330
    k = rms_noweight(k, cfg.eps)  # HFM 331
    if cfg.layer_rope_theta[i]:  # NoPE where layer_rope_theta == 0, HFM 511-512
        q, k = rope(q, cfg.theta), rope(k, cfg.theta)
    rep = cfg.nh // cfg.nkv
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    win = cfg.window if cfg.layer_types[i] == "sliding_attention" else None  # HFM 335
    out = torch.empty(t, cfg.nh, cfg.hd)
    scale = cfg.hd ** -0.5  # HFM 291
    for a in range(0, t, QBLOCK):
        b = min(a + QBLOCK, t)
        lo = 0 if win is None else max(0, a - win + 1)
        sc = torch.einsum("thd,shd->hts", q[a:b], k[lo:b]) * scale
        qi = torch.arange(a, b)[:, None]
        ki = torch.arange(lo, b)[None, :]
        ok = ki <= qi
        if win is not None:
            ok = ok & (qi - ki < win)  # window includes the current token
        sc = sc.masked_fill(~ok[None], float("-inf"))
        out[a:b] = torch.einsum("hts,shd->thd", torch.softmax(sc, -1), v[lo:b])
    out = out.reshape(t, -1)
    if cfg.gate:
        out = out * torch.sigmoid(lin(x, lw["g"]))  # HFM 358
    return lin(out, lw["o"])


def decoder_layer(cfg, lw, i, h):
    """One decoder layer (HFM 363-407): sandwich norms, post-norm eps = post_norm_eps."""
    a = attention(cfg, lw, i, centered_norm(h, lw["in_norm"], cfg.eps))
    h = h + centered_norm(a, lw["post_attn_norm"], cfg.post_eps)
    m = centered_norm(h, lw["pre_ffn_norm"], cfg.eps)
    m = lin(torch.nn.functional.silu(lin(m, lw["gate"])) * lin(m, lw["up"]), lw["down"])
    return h + centered_norm(m, lw["post_ffn_norm"], cfg.post_eps)


def _layer_bytes(lw):
    return sum(v.numel() * v.element_size() for v in lw.values())


def head_logits(cfg, src, h):
    """Final norm (plain w, HFM 457) -> lm_head -> * output_multiplier -> softcap (HFM 1176-1181). h [T, H] -> [T, vocab]."""
    x = rms_noweight(h, cfg.eps) * src.final_norm()
    out = torch.empty(x.shape[0], cfg.vocab)
    for a, w in src.head_chunks():
        out[:, a:a + w.shape[0]] = x @ w.T
    out = out * cfg.out_mult
    return torch.tanh(out / cfg.softcap) * cfg.softcap


def forward_layers(cfg, src, hs, layers=None, on_layer=None):
    """Apply layers (default all) to every hidden state in `hs` (list of [T, H]), one layer resident.
    Returns (hs, per-layer last-position vectors [layer][seq], peak layer bytes)."""
    layers = list(range(cfg.n_layers)) if layers is None else list(layers)
    peak, last = 0, []
    for i in layers:
        t0 = time.time()
        lw = src.layer(i)
        peak = max(peak, _layer_bytes(lw))
        hs = [decoder_layer(cfg, lw, i, h) for h in hs]
        last.append([h[-1].clone().numpy() for h in hs])
        if on_layer:
            on_layer(i, time.time() - t0)
        del lw
    return hs, last, peak


def iter_logits(hf_dir, seqs, weights="bf16", cfg=None):
    """Yield (j, logits [n_j, vocab] f32, hidden_last[layer] vectors, peak layer bytes), one sequence at a time,
    unpadded. All layers run first over every sequence (hidden states are small), then the head runs per sequence so
    only one logits array is alive at a time."""
    cfg = cfg or load_cfg(hf_dir)
    src = open_source(hf_dir, cfg, weights)
    seqs = [[int(i) for i in s] for s in seqs]
    with torch.inference_mode():
        hs = [rms_noweight(src.embed_rows(s), cfg.eps) for s in seqs]  # HFM 428-437
        hs, last, peak = forward_layers(cfg, src, hs)
        for j, h in enumerate(hs):
            yield j, head_logits(cfg, src, h).numpy(), [last[i][j] for i in range(cfg.n_layers)], peak


def run_logits(hf_dir, seqs, weights="bf16", cfg=None):
    """(logits [n, width, vocab] f32, hidden[layer][seq] vectors, n_layers, peak layer bytes). Small inputs only."""
    cfg = cfg or load_cfg(hf_dir)
    rows = list(iter_logits(hf_dir, seqs, weights, cfg))
    width = max(len(s) for s in seqs)
    out = np.zeros((len(seqs), width, cfg.vocab), dtype=np.float32)
    for j, lg, _, _ in rows:
        out[j, :lg.shape[0]] = lg
    hidden = [[r[2][i] for r in rows] for i in range(cfg.n_layers)]
    return out, hidden, cfg.n_layers, rows[0][3]


# --------------------------------------------------------------------------------------------- CLI
def peak_rss_bytes():
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return int(pmc.PeakWorkingSetSize)
    except Exception:
        pass
    return 0


def cmd_probe_layers(a):
    cfg = load_cfg(a.hf_dir)
    src = open_source(a.hf_dir, cfg, a.weights)
    layers = [int(x) for x in a.probe_layer.split(",")]
    n = a.tokens or 8
    ids = list(range(1, n + 1))

    def on_layer(i, secs):
        print(f"LAYER-TIME layer={i} s={secs:.3f}", flush=True)

    with torch.inference_mode():
        hs = [rms_noweight(src.embed_rows(ids), cfg.eps)]
        hs, last, peak = forward_layers(cfg, src, hs, layers=layers, on_layer=on_layer)
        for i, v in zip(layers, last):
            vt = torch.from_numpy(v[0])
            print(f"PROBE-LAYER layer={i} kind={cfg.layer_types[i]} nope={int(not cfg.layer_rope_theta[i])} "
                  f"finite={int(bool(torch.isfinite(vt).all()))} norm={float(vt.norm()):.4f} layer_bytes_max={peak}")
        if a.head:
            lg = head_logits(cfg, src, hs[0])
            print(f"HEAD finite={int(bool(torch.isfinite(lg).all()))} argmax_last={int(lg[-1].argmax())}")
    tail = f" tokens={n} layer={layers[-1]} head=1" if a.head else ""
    print(f"PEAK-RSS bytes={peak_rss_bytes()}{tail}")
    return 0


def cmd_check_qk_layout(a):
    """Compare GGUF attn_q / attn_k of one layer, as stored and after unpermute_qk, with the BF16 q_proj / k_proj. Reads
    two tensors per side. PASS when, for q and k, the unpermuted relative error is under half the stored one, and the k
    (Q8_0) unpermuted error is under 0.05."""
    if not a.gguf:
        raise RefError("--check-qk-layout needs --gguf <path>")
    cfg = load_cfg(a.hf_dir)
    try:
        import gguf
        from gguf.quants import dequantize
    except ImportError as e:
        raise RefError(f"gguf-py missing: {e}")
    l = a.layer
    t = {x.name: x for x in gguf.GGUFReader(str(a.gguf)).tensors}
    deq = lambda n: torch.from_numpy(np.ascontiguousarray(dequantize(t[f"blk.{l}.{n}"].data, t[f"blk.{l}.{n}"].tensor_type),  # noqa: E731
                                                          dtype=np.float32))
    bf = Bf16Src(a.hf_dir, cfg)
    p = LAYER.format(l)
    rel = lambda x, y: float((x - y).norm() / y.norm())  # noqa: E731
    res = {}
    for tag, gname, hname, nh in (("q", "attn_q.weight", "self_attn.q_proj.weight", cfg.nh),
                                  ("k", "attn_k.weight", "self_attn.k_proj.weight", cfg.nkv)):
        g = deq(gname)
        b = bf._handle(p + hname).get_tensor(p + hname).float()
        res[tag] = (rel(unpermute_qk(g, nh), b), rel(g, b))
    ok = all(u < 0.5 * st for u, st in res.values()) and res["k"][0] < 0.05
    print(f"QK-LAYOUT layer={l} q_rel_unperm={res['q'][0]:.6g} q_rel_stored={res['q'][1]:.6g} "
          f"k_rel_unperm={res['k'][0]:.6g} k_rel_stored={res['k'][1]:.6g} {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--weights", default="bf16", help="bf16 | gguf:<path>")
    ap.add_argument("--probe-layer", help="comma list of layers to run, e.g. 0,3")
    ap.add_argument("--tokens", type=int, help="id run length (default 8)")
    ap.add_argument("--head", action="store_true", help="run the final norm + head after the last probed layer")
    ap.add_argument("--check-qk-layout", action="store_true", help="compare GGUF q/k with BF16 q_proj/k_proj of --layer")
    ap.add_argument("--gguf", help="GGUF path for --check-qk-layout")
    ap.add_argument("--layer", type=int, default=0, help="layer for --check-qk-layout (default 0)")
    a = ap.parse_args(argv)
    try:
        if a.check_qk_layout:
            return cmd_check_qk_layout(a)
        if a.probe_layer:
            return cmd_probe_layers(a)
        raise RefError("nothing to do: give --probe-layer")
    except (RefError, ValueError, OSError, KeyError) as e:
        print(f"HF_REF error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
