#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deterministic GGUF capability probe (stdlib only; model subject).

Usage: capability_probe.py <gguf> [--roadmap] [--facts] [--platform ID ...]
       capability_probe.py <gguf> --model-info [--ctx N ...]
Prints one JSON object {"capabilities": [...], "roadmap": [...]?, "platforms": [...]?}.
Rows are only `include` or `n/a`; exit 2 on an unreadable GGUF.
Warning level, stderr only (stdout and the exit code are unchanged): one `WARN <node>: ...` line per
capability-graph versus feature-registry mismatch (`capabilities.registry_warnings`).
--model-info prints the C-12 roofline block {weight_bytes_per_token, flops_per_token,
kv_bytes_per_token: {"<ctx>": n} (stored KV + state), [kv_read_bytes_per_token: {"<ctx>": n} (decode read, top-k sparse
models only)], approx, moe_weight_bytes_per_token, moe_total_bytes} instead (decode, batch 1;
MoE counts the active experts only; the two moe_* fields split routed-expert bytes out for the tier penalty)."""
from __future__ import annotations

import argparse
import io
import json
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capabilities  # noqa: E402
import model_intake  # noqa: E402

_FIXED = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
          10: "<Q", 11: "<q", 12: "<d"}
_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<cnt>\d{5})\.gguf$", re.IGNORECASE)


class _R:
    def __init__(self, src):
        self.fh = io.BytesIO(src) if isinstance(src, (bytes, bytearray, memoryview)) else src

    def _read_exact(self, n: int) -> bytes:
        b = self.fh.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def take(self, fmt: str):
        return struct.unpack(fmt, self._read_exact(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        n = self.take("<Q")
        s = self.fh.read(n)
        if len(s) != n:
            raise ValueError("truncated string")
        return s.decode("utf-8")

    def value(self, t: int):
        if t in _FIXED:
            return self.take(_FIXED[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("<I"), self.take("<Q")
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"bad value type {t}")


_GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
               10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
               16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
               22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
               29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0",
               42: "Q2_0", 143: "PTQ1_0"}


# ggml type id -> (elements per block, bytes per block)
_TYPE_SIZE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
              10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
              16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
              22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
              29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66), 39: (32, 17), 40: (64, 36),
              42: (64, 18),  # Q2_0: laiath-model dequant_ref.rs:21, weight_util.rs:27
              143: (128, 28)}
# positions per pooled indexer key (engine constant KPOOL of the laiath-kernels indexer bindings; not in the GGUF)
INDEXER_KPOOL = 4


def _shard_paths(path: Path) -> list[Path]:
    p = Path(path)
    m = _SHARD_RE.match(p.name)
    if not m:
        return [p]
    cnt = int(m.group("cnt"))
    if cnt <= 1:
        return [p]
    stem = m.group("stem")
    ext = p.name[-5:]
    found: list[Path] = []
    seen: set[Path] = set()
    sibs = [s for s in p.parent.iterdir() if s.is_file()] if p.parent.is_dir() else []
    for idx in range(1, cnt + 1):
        cand = p.parent / f"{stem}-{idx:05d}-of-{cnt:05d}{ext}"
        if not cand.is_file():
            low = cand.name.lower()
            alt = next((s for s in sibs if s.name.lower() == low), None)
            cand = alt if alt is not None else cand
        if not cand.is_file():
            raise ValueError(f"missing split GGUF shard {idx:05d} of {cnt:05d}: {cand.name}")
        rp = cand.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(cand)
    return found


def _read_single_gguf_info(path: Path) -> tuple[dict, list]:
    with Path(path).open("rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        r = _R(fh)
        if r.take("<I") != 3:
            raise ValueError("only GGUF v3 supported")
        n_t, n_kv = r.take("<Q"), r.take("<Q")
        meta = {}
        for _ in range(n_kv):
            k = r.string()
            meta[k] = r.value(r.take("<I"))
        infos = []
        for _ in range(n_t):
            name = r.string()
            dims = [r.take("<Q") for _ in range(r.take("<I"))]
            ty = r.take("<I")
            r.take("<Q")
            infos.append((name, dims, ty))
    return meta, infos


def read_gguf_info(path: Path) -> tuple[dict, list]:
    """(metadata, [(tensor name, dims, ggml type id)]); merges split shards when sharded."""
    shards = _shard_paths(Path(path))
    if len(shards) == 1:
        return _read_single_gguf_info(shards[0])
    merged_meta: dict = {}
    merged_infos: list = []
    seen_tensors: set[str] = set()
    for sp in shards:
        m, inf = _read_single_gguf_info(sp)
        for k, v in m.items():
            if k not in merged_meta:
                merged_meta[k] = v
        for item in inf:
            if item[0] not in seen_tensors:
                seen_tensors.add(item[0])
                merged_infos.append(item)
    return merged_meta, merged_infos


def read_gguf(path: Path) -> tuple[dict, list]:
    meta, infos = read_gguf_info(path)
    return meta, [i[0] for i in infos]


def facts(meta: dict, infos: list) -> dict:
    """Model facts read from the file (never capability states): arch, block mix, expert counts, tensor types.

    Mixer letters in layer_kinds: M Mamba2 (ssm_d), G gated delta net (ssm_alpha/ssm_beta), R other recurrent, A attention.
    """
    arch = str(meta.get("general.architecture", ""))
    kinds: dict[int, set] = {}
    experts = set()
    by_layer: dict[int, int] = {}
    roles: dict[str, set] = {}
    for name, dims, ty in infos:
        role = ".".join("N" if x.isdigit() else x for x in name.split(".")[:2]) + "." + ".".join(name.split(".")[2:]) if name.startswith("blk.") else name
        roles.setdefault(role, set()).add(_GGML_TYPES.get(ty, f"type_{ty}"))
        parts = name.split(".")
        if len(parts) < 3 or parts[0] != "blk" or not parts[1].isdigit():
            continue
        k = kinds.setdefault(int(parts[1]), set())
        if name.endswith((".ssm_d", ".ssm_d.weight")):
            k.add("mamba")
        if ".ssm_alpha." in name or ".ssm_beta." in name:
            k.add("gdn")
        if ".ssm_" in name:
            k.add("ssm")
        if ".attn_q." in name or ".attn_qkv." in name:
            k.add("attn")
        if "_exps." in name or ".ffn_gate_inp." in name:
            k.add("moe")
            if "_exps.weight" in name and len(dims) == 3:
                experts.add(dims[-1])
                by_layer[int(parts[1])] = dims[-1]
        elif ".ffn_up." in name or ".ffn_down." in name:
            k.add("dense_ffn")
    for ks in kinds.values():
        if "mamba" in ks or "gdn" in ks:
            ks.discard("ssm")
        if "gdn" in ks:
            ks.discard("attn")  # attn_qkv inside a GDN layer is the recurrent projection, not attention
        if "ssm" in ks:
            ks.discard("ssm")
            ks.add("ssm_other")
    mix: dict[str, int] = {}
    for ks in kinds.values():
        label = "+".join(sorted(ks)) or "other"
        mix[label] = mix.get(label, 0) + 1
    code = {"mamba": "M", "gdn": "G", "ssm_other": "R", "attn": "A", "moe": "E", "dense_ffn": "F"}
    seq = "".join("".join(code.get(x, "?") for x in sorted(kinds[i])) or "-" for i in sorted(kinds))
    bc = meta.get(f"{arch}.block_count")
    return {"arch": arch, "block_count": bc if isinstance(bc, int) else None,
            "block_kinds": dict(sorted(mix.items())), "layer_kinds": seq,
            "expert_counts": sorted(experts), "expert_counts_by_layer": {str(k): v for k, v in sorted(by_layer.items())},
            "tensor_type_by_role": {k: sorted(v) for k, v in sorted(roles.items())},
            "tensor_types": sorted({_GGML_TYPES.get(t, f"type_{t}") for _, _, t in infos})}


def _signals(meta: dict, tensors: list, gguf: Path) -> dict:
    arch = str(meta.get("general.architecture", ""))
    tokens = meta.get("tokenizer.ggml.tokens") or []
    tmpl = meta.get("tokenizer.chat_template")
    out = {}
    if isinstance(tmpl, str) and "tool_call" in tmpl:
        out["tool_calling"] = "gguf: tokenizer.chat_template contains tool_call"
    elif "<tool_call>" in tokens:
        out["tool_calling"] = "gguf: token <tool_call> in tokenizer.ggml.tokens"
    if "<think>" in tokens and "</think>" in tokens:
        out["thinking"] = "gguf: tokens <think> and </think> in tokenizer.ggml.tokens"
    nl = meta.get(f"{arch}.nextn_predict_layers")
    nextn = sorted(t for t in tensors if t.startswith("blk.") and ".nextn." in t)
    if isinstance(nl, int) and nl > 0:
        out["mtp_spec"] = f"gguf: {arch}.nextn_predict_layers={nl}"
    elif nextn:
        out["mtp_spec"] = f"gguf: tensor {nextn[0]}"
    vis = sorted(t for t in tensors if t.startswith(("v.", "mm.")))
    sib = sorted(p.name for p in gguf.resolve().parent.glob("mmproj-*.gguf"))
    if vis:
        out["vision"] = f"gguf: tensor {vis[0]}"
    elif arch == "clip":
        out["vision"] = "gguf: general.architecture=clip"
    elif sib:
        out["vision"] = f"gguf: sibling {sib[0]}"
    ctx = meta.get(f"{arch}.context_length")
    if isinstance(ctx, int):
        out["long_context"] = f"gguf: {arch}.context_length={ctx}"
    return out


def probe(gguf: Path, graph: dict | None = None) -> list:
    graph = graph or capabilities.load_graph()
    meta, tensors = read_gguf(gguf)
    sig = _signals(meta, tensors, Path(gguf))
    gated = {"tool_calling", "thinking", "mtp_spec", "vision", "long_context"}
    rows = []
    for n in graph["nodes"]:
        i = n["id"]
        row = {"id": i, "platform_sensitive": bool(n.get("platform_sensitive"))}
        if n.get("status") == "planned":
            row.update(state="n/a", evidence="engine: planned, not implemented", evidence_kind="engine-graph")
        elif i in gated:
            if i in sig:
                row.update(state="include", evidence=sig[i], evidence_kind="gguf-probe")
            else:
                row.update(state="n/a", evidence=f"gguf: no {i} signal", evidence_kind="gguf-probe")
        else:
            anchor = n["preconditions"][0]["anchor"]
            row.update(state="include", evidence=f"engine:{anchor}", evidence_kind="engine-graph")
        if n.get("opt_in") and row["state"] == "include":  # opt-in: scope flips it to include with the user's quote
            row.update(state="excluded", evidence=f"opt-in: not requested; {row['evidence']}")
        rows.append(row)
    return sorted(rows, key=lambda r: r["id"])


def _bytes(n_elems: int, ty: int) -> float:
    if ty not in _TYPE_SIZE:
        raise ValueError(f"no size for ggml type {ty}")
    blk, size = _TYPE_SIZE[ty]
    return n_elems / blk * size


def _layers(v, n_layers: int) -> int:
    """Sum of a per-model int or a per-layer list of ints over the layers."""
    if isinstance(v, list):
        return sum(int(x) for x in v)
    return int(v) * n_layers if isinstance(v, int) else 0


# Loop passes of a looped arch when the GGUF has no `{arch}.loop.count` key: inkling2_loop applies layers
# loop.start..loop.end-1 three times (48 applications = 6 + 12 x 3 + 6; epic gguf-analysis.md Layer pattern).
LOOP_PASSES_DEFAULT = 3


# lookup tables: a decoded token reads one row (dims[0] elements), never the table, and no GEMM runs on them
LOOKUP_TABLES = ("token_embd.weight", "per_layer_token_embd.weight")


def mtp_layer_ids(meta: dict, infos: list) -> list:
    """Block indices of the built-in MTP / NextN draft layers: the last `{arch}.nextn_predict_layers` blocks, plus
    any block holding a `.nextn.` tensor. They are not a step of the target model; the roofline prices them as the
    draft (mtp_* keys of model_info)."""
    arch = meta.get("general.architecture", "")
    bc, nn = meta.get(f"{arch}.block_count"), meta.get(f"{arch}.nextn_predict_layers")
    ids = set()
    if isinstance(bc, int) and isinstance(nn, int) and not isinstance(nn, bool) and 0 < nn < bc:
        ids |= set(range(bc - nn, bc))
    for name, _, _ in infos:
        p = name.split(".")
        if len(p) > 2 and p[0] == "blk" and p[1].isdigit() and ".nextn." in name:
            ids.add(int(p[1]))
    return sorted(ids)


def _layer_slice(meta: dict, keep: list, bc: int) -> dict:
    """meta with block_count = len(keep) and every per-layer list (length bc) cut to the kept blocks."""
    arch = meta.get("general.architecture", "")
    out = {}
    for k, v in meta.items():
        if k.startswith(arch + ".") and isinstance(v, list) and len(v) == bc:
            v = [v[i] for i in keep]
        out[k] = v
    out[f"{arch}.block_count"] = len(keep)
    out.pop(f"{arch}.nextn_predict_layers", None)
    return out


def _renumber(infos: list, keep: list) -> list:
    """Block tensors of the kept blocks renamed to 0..len(keep)-1 (order kept); non-block tensors unchanged."""
    pos = {b: i for i, b in enumerate(keep)}
    out = []
    for name, dims, ty in infos:
        p = name.split(".")
        if len(p) > 2 and p[0] == "blk" and p[1].isdigit():
            if int(p[1]) not in pos:
                continue
            name = ".".join(["blk", str(pos[int(p[1])])] + p[2:])
        out.append((name, dims, ty))
    return out


def model_info(meta: dict, infos: list, ctxs: list | None = None) -> dict:
    """C-12 block of the target model (every block of the GGUF, its built-in MTP / NextN layers included, as
    before). When the GGUF has MTP / NextN layers (mtp_layer_ids), the draft keys also say what ONE MTP draft call
    reads: mtp_layers, mtp_dense_bytes (every non-expert weight of those layers), mtp_moe_total_bytes /
    mtp_moe_weight_bytes_per_token (routed experts: in the file / at one row), mtp_kv_read_bytes_per_token
    {ctx: bytes}. The draft LM head is the target head (lm_head_bytes). The target step keeps the MTP layers once
    (AR basis unchanged); a speculative round adds them again per draft call (roofline_basis --draft mtp), so an MTP
    round counts them once more than it reads them (~60 MB on Qwen4-35B-A3B, < 1 point)."""
    arch = meta.get("general.architecture", "")
    bc = meta.get(f"{arch}.block_count")
    mtp = mtp_layer_ids(meta, infos)
    out = _model_info(meta, infos, ctxs)
    if not mtp or not isinstance(bc, int) or max(mtp) >= bc:
        return out
    blk_only = [t for t in _renumber(infos, mtp) if t[0].startswith("blk.")]
    d = _model_info(_layer_slice(meta, mtp, bc), blk_only, ctxs)
    kv = d.get("kv_read_bytes_per_token") or d["kv_bytes_per_token"]
    out.update(mtp_layers=len(mtp), mtp_dense_bytes=int(d["weight_bytes_per_token"] - d["moe_weight_bytes_per_token"]),
               mtp_moe_total_bytes=d["moe_total_bytes"], mtp_moe_weight_bytes_per_token=d["moe_weight_bytes_per_token"],
               mtp_kv_read_bytes_per_token=kv)
    return out


def _model_info(meta: dict, infos: list, ctxs: list | None = None) -> dict:
    """C-12 block from the tensor table: bytes read per decoded token (routed experts used/E of the tensor,
    lookup tables (LOOKUP_TABLES) one row), flops = 2 x elements of every >=2-D weight read, kv bytes per ctx
    (attention KV fp16 + Mamba2 conv/ssm state fp32). approx is true for any recurrent layer (M/G/R) or a missing
    metadata key. A table without output.weight (tied lm head) counts token_embd in full once more for the logits."""
    f = facts(meta, infos)
    arch = f["arch"]
    used = meta.get(f"{arch}.expert_used_count")
    weight, flops = 0.0, 0.0
    moe_act, moe_tot = 0.0, 0.0  # routed-expert bytes read per token / in the file (roofline tier penalty split)
    moe_flops, lm_flops, lm_bytes, layer_bytes = 0.0, 0.0, 0.0, 0.0  # prefill model v3 split (H1 / H2)
    ffn_eff: dict[int, float] = {}  # per layer: SwiGLU width per token (dense ffn, or used x expert ffn + shared)
    tied = None  # token_embd (n, type) when the table has no output.weight: the lm head reads it in full
    # looped arch (C-LOOP): layers ls <= i < le run loop_count times per token; each application owns its KV
    n_layers = f["block_count"] or len(f["layer_kinds"])
    ls, le = meta.get(f"{arch}.loop.start"), meta.get(f"{arch}.loop.end")
    looped = (isinstance(ls, int) and isinstance(le, int) and not isinstance(ls, bool) and not isinstance(le, bool)
              and 0 <= ls < le <= n_layers)
    lc = meta.get(f"{arch}.loop.count")
    loop_count = lc if isinstance(lc, int) and not isinstance(lc, bool) and lc >= 1 else LOOP_PASSES_DEFAULT

    def mult(i: int) -> int:
        return loop_count if looped and ls <= i < le else 1

    n_apps = n_layers + (loop_count - 1) * (le - ls) if looped else n_layers
    for name, dims, ty in infos:
        n = 1
        for d in dims:
            n *= d
        if name in LOOKUP_TABLES:
            weight += _bytes(dims[0], ty)
            if name == "token_embd.weight":
                tied = (n, ty)
            continue
        if name == "output.weight":
            lm_flops += 2 * n
            lm_bytes += _bytes(n, ty)
        frac = 1.0
        u = used
        bp = name.split(".")
        mu = mult(int(bp[1])) if len(bp) > 2 and bp[0] == "blk" and bp[1].isdigit() else 1
        if isinstance(used, list):  # per-layer expert_used_count (e.g. nemotron_h_moe)
            parts = name.split(".")
            li = int(parts[1]) if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit() else -1
            u = used[li] if 0 <= li < len(used) else None
        if "_exps." in name and len(dims) == 3 and isinstance(u, int) and u < dims[-1]:
            frac = u / dims[-1]
        if "_exps." in name and len(dims) == 3:
            moe_act += _bytes(n, ty) * frac * mu
            moe_tot += _bytes(n, ty) * mu
            if len(dims) >= 2:
                moe_flops += 2 * n * frac * mu
        elif name != "output.weight" and len(dims) >= 2:
            layer_bytes += _bytes(n, ty) * mu
        weight += _bytes(n, ty) * frac * mu
        if len(dims) >= 2:
            flops += 2 * n * frac * mu
        parts = name.split(".")
        if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit() and len(dims) >= 2:
            li = int(parts[1])
            if parts[2] == "ffn_up_exps" and len(dims) == 3 and isinstance(u, int):
                ffn_eff[li] = ffn_eff.get(li, 0.0) + dims[1] * u
            elif parts[2] in ("ffn_up", "ffn_up_shexp"):
                ffn_eff[li] = ffn_eff.get(li, 0.0) + dims[1]
    if tied and not any(nm == "output.weight" for nm, _, _ in infos):
        weight += _bytes(tied[0], tied[1])
        flops += 2 * tied[0]
        lm_flops += 2 * tied[0]
        lm_bytes += _bytes(tied[0], tied[1])
    kinds = f["layer_kinds"]
    n_m, n_attn = kinds.count("M"), kinds.count("A")
    approx = any(c in kinds for c in "MGR") or (not isinstance(used, (int, list)) and bool(f["expert_counts"]))
    heads = meta.get(f"{arch}.attention.head_count")
    kvh = meta.get(f"{arch}.attention.head_count_kv", heads)
    if isinstance(kvh, list):
        kv_heads = sum(int(x) for x in kvh)
    else:
        kv_heads = int(kvh) * n_attn if isinstance(kvh, int) else 0
    emb = meta.get(f"{arch}.embedding_length")
    hd = heads if isinstance(heads, int) else None
    klen = meta.get(f"{arch}.attention.key_length", emb // hd if emb and hd else 0)
    vlen = meta.get(f"{arch}.attention.value_length", klen)
    if n_attn and (not kv_heads or not klen):
        approx = True
    per_pos = kv_heads * (klen + vlen) * 2
    state = 0
    if n_m:
        ck, inner = meta.get(f"{arch}.ssm.conv_kernel"), meta.get(f"{arch}.ssm.inner_size")
        st, g = meta.get(f"{arch}.ssm.state_size"), meta.get(f"{arch}.ssm.group_count", 1)
        if all(isinstance(x, int) for x in (ck, inner, st, g)):
            state = n_m * ((ck - 1) * (inner + 2 * g * st) * 4 + inner * st * 4)
        else:
            approx = True
    n_gdn = kinds.count("G")
    if n_gdn:
        ck, inner = meta.get(f"{arch}.ssm.conv_kernel"), meta.get(f"{arch}.ssm.inner_size")
        st = meta.get(f"{arch}.ssm.state_size")
        if all(isinstance(x, int) and not isinstance(x, bool) for x in (inner, st)):
            conv = (ck - 1) * inner * 4 if isinstance(ck, int) and not isinstance(ck, bool) else 0
            state += n_gdn * (conv + inner * st * 4)
    hl = heads if isinstance(heads, list) else ([heads] * n_layers if isinstance(heads, int) else [])
    gdn_l = {int(nm.split(".")[1]) for nm, _, _ in infos
             if nm.startswith("blk.") and (".ssm_alpha." in nm or ".ssm_beta." in nm or ".ssm_d" in nm)}
    attn_idx = sorted({int(nm.split(".")[1]) for nm, _, _ in infos if nm.startswith("blk.")
                       and (".attn_q." in nm or ".attn_qkv." in nm) and nm.split(".")[1].isdigit()} - gdn_l)
    cl = meta.get(f"{arch}.context_length")
    if not ctxs:
        ctxs = sorted({c for c in (2048, 8192, 32768) if not isinstance(cl, int) or c <= cl}
                      | ({cl} if isinstance(cl, int) else set()))
    # --- prefill model v3 (H1): attention FLOPs per (query token, kv position) = QK^T + PV over the attention
    # layers; recurrent state FLOPs per token (update + readout, a floor); glue bytes per token (H2a g_floor, bf16
    # activations): glue ops fuse only among themselves, never into a GEMM / SDP, so each segment between two GEMMs
    # counts its boundary tensors once (GEMM output read, next GEMM input write); a cast belongs to its segment.
    attn_flops_pos = sum(2 * int(hl[i] if i < len(hl) else 0) * (klen + vlen) for i in attn_idx) if klen else 0
    q_dim = sum(int(hl[i] if i < len(hl) else 0) * klen for i in attn_idx) if klen else 0
    kv_dim = kv_heads * klen if klen else 0  # K width summed over the attention layers
    swa_info = {}
    sw_cap = None  # sliding-window length when the looped branch caps the SWA applications' KV
    s_pos = 0
    if looped:
        # per application: KV heads, attention FLOPs, rope widths x mult(i); SWA applications split off (C-LOOP-SWA)
        sw0, pat = meta.get(f"{arch}.attention.sliding_window"), meta.get(f"{arch}.attention.sliding_window_pattern")
        if isinstance(sw0, int) and not isinstance(sw0, bool) and sw0 > 0 and isinstance(pat, list) and len(pat) == n_layers:
            sw_cap = sw0

        def kvl(i):
            if isinstance(kvh, list):
                return int(kvh[i]) if i < len(kvh) else 0
            return int(kvh) if isinstance(kvh, int) else 0
        is_swa = lambda i: sw_cap is not None and bool(pat[i])
        g_kvh = sum(mult(i) * kvl(i) for i in attn_idx if not is_swa(i))
        s_kvh = sum(mult(i) * kvl(i) for i in attn_idx if is_swa(i))
        kv_heads = g_kvh + s_kvh
        per_pos = g_kvh * (klen + vlen) * 2
        s_pos = s_kvh * (klen + vlen) * 2
        g_fl = sum(mult(i) * 2 * int(hl[i] if i < len(hl) else 0) * (klen + vlen) for i in attn_idx if not is_swa(i)) if klen else 0
        s_fl = sum(mult(i) * 2 * int(hl[i] if i < len(hl) else 0) * (klen + vlen) for i in attn_idx if is_swa(i)) if klen else 0
        attn_flops_pos = g_fl
        q_dim = sum(mult(i) * int(hl[i] if i < len(hl) else 0) * klen for i in attn_idx) if klen else 0
        kv_dim = kv_heads * klen if klen else 0
        if sw_cap is not None:
            swa_info = {"swa_kv_bytes_per_pos": int(s_pos), "swa_attn_flops_per_kv_pos": int(s_fl),
                        "sliding_window": int(sw_cap)}
        lcache = meta.get(f"{arch}.shortconv.l_cache")
        if isinstance(lcache, int) and not isinstance(lcache, bool):
            for nm, dims, _ in infos:
                cp = nm.split(".")
                if len(cp) > 2 and cp[0] == "blk" and cp[1].isdigit() and nm.endswith("_conv.weight") and len(dims) >= 2:
                    state += (lcache - 1) * int(dims[1]) * 4 * mult(int(cp[1]))
    state_flops = 0
    n_g = kinds.count("G")
    inner, st = meta.get(f"{arch}.ssm.inner_size"), meta.get(f"{arch}.ssm.state_size")
    if (n_m or n_g) and isinstance(inner, int) and isinstance(st, int):
        state_flops = 4 * inner * st * (n_m + n_g)
    elif n_m or n_g:
        approx = True
    act = 2  # bf16 activation bytes
    emb_i = int(emb) if isinstance(emb, int) else 0
    top_k = used if isinstance(used, int) else 0
    # hyper-connection (mHC) streams: `{arch}.hyper_connection.count` (HC residual streams; the engine loader
    # defaults to 4) and `{arch}.hyper_connection.low_rank` (width of the hc down / up GEMMs). Each of the two sites
    # per layer replaces residual + RMSNorm by three glue segments around the hc down and up GEMMs:
    #   combine + norm  read block output (emb) + HC residual (HC x emb); write HC residual + HC normed (2 HC x emb)
    #   low-rank act    between down and up: read + write low_rank
    #   collapse        after up: read HC gate (HC x emb) + HC normed (HC x emb); write the sublayer input (emb)
    # = (2 x emb + 5 x HC x emb + 2 x low_rank) x act per site. The final output site (stands in for the final
    # norm) is the same without the dead HC residual write: (2 x emb + 4 x HC x emb + 2 x low_rank) x act.
    hc_n, hc_lr = meta.get(f"{arch}.hyper_connection.count"), meta.get(f"{arch}.hyper_connection.low_rank")
    hc = isinstance(hc_n, int) or isinstance(hc_lr, int)
    if hc:
        if not isinstance(hc_n, int):
            hc_n, approx = 4, True  # engine loader default
        if not isinstance(hc_lr, int):
            hc_lr, approx = 0, True
        site = (2 * emb_i + 5 * hc_n * emb_i + 2 * hc_lr) * act
        final = (2 * emb_i + 4 * hc_n * emb_i + 2 * hc_lr) * act
    else:
        site, final = 4 * emb_i * act, 2 * emb_i * act  # residual + RMSNorm: read x, residual; write residual, normed
    glue = 0.0
    glue_rep = 2 * site * n_apps + final  # residual + RMSNorm / hyper-connection sites + final (TP replicated)
    for i in range(n_layers):
        mu = mult(i)  # looped layers run loop_count times
        glue += mu * 2 * site  # two residual + RMSNorm (or hyper-connection) sites per layer
        glue += mu * 3 * ffn_eff.get(i, 0.0) * act  # SwiGLU: read gate + up, write the product
        if top_k and f["expert_counts_by_layer"].get(str(i)):
            glue += mu * 4 * emb_i * top_k * act  # MoE dispatch + combine: gather / scatter of the hidden per expert
    glue += 2 * (q_dim + kv_dim) * act  # rope on q and k (read + write)
    glue += final  # final norm (or the output hyper-connection site)
    sw = meta.get(f"{arch}.attention.sliding_window")
    if isinstance(sw, int) and sw > 0:
        approx = True  # non-looped path: sliding-window layers are counted at full kv length (attention FLOPs are an upper bound); the looped branch caps SWA applications at the window (plan.md C-LOOP-SWA)
    # top-k sparse attention (QSA-style indexer): `{arch}.attention.indexer.top_k` tokens per query; the indexer
    # scores each query (indexer q_proj width over its heads) against one pooled key per INDEXER_KPOOL positions
    extra = {}
    sel = meta.get(f"{arch}.attention.indexer.top_k")
    if isinstance(sel, int) and sel > 0:
        iq = sum(int(dims[1]) for nm, dims, _ in infos if nm.startswith("blk.") and nm.endswith(".indexer.q_proj.weight")
                 and len(dims) >= 2)
        extra["attn_select_positions"] = int(sel)
        extra["indexer_flops_per_kv_pos"] = int(round(2 * iq / INDEXER_KPOOL))
        # decode reads only the selected KV of a sparse layer: min(ctx, S) positions, plus once ctx > S the pooled
        # indexer keys of every position (k_proj width x bf16 / INDEXER_KPOOL per layer) and the int32 index of the
        # S / INDEXER_KPOOL selected groups per layer (skill decode_kv_read_bytes, SKILL.md "Sparse decode rule").
        # kv_bytes_per_token stays the stored KV (capacity, weights_fit); kv_read_bytes_per_token is the decode read.
        sp_l = {int(nm.split(".")[1]) for nm, _, _ in infos if nm.startswith("blk.") and nm.endswith(".indexer.k_proj.weight")}
        ik = sum(int(dims[1]) for nm, dims, _ in infos if nm.startswith("blk.") and nm.endswith(".indexer.k_proj.weight")
                 and len(dims) >= 2)
        n_sp = len(sp_l & set(attn_idx)) if attn_idx else len(sp_l)
        if not n_attn or not n_sp:
            approx = True
        frac = min(1.0, n_sp / n_attn) if n_attn else 0.0
        kv_sp, kv_dn = per_pos * frac, per_pos * (1.0 - frac)
        ix_pos = ik * 2 / INDEXER_KPOOL
        idx = n_sp * (int(sel) // INDEXER_KPOOL) * 4
        extra["kv_bytes_per_pos_sparse"] = int(round(kv_sp))
        extra["indexer_key_bytes_per_kv_pos"] = int(round(ix_pos))
        extra["kv_read_bytes_per_token"] = {
            str(c): int(round(kv_dn * c + kv_sp * min(c, sel) + (ix_pos * c + idx if c > sel else 0) + state))
            for c in ctxs}
    if hc:
        extra.update(hyper_connection_count=int(hc_n), hyper_connection_low_rank=int(hc_lr))
    if looped:
        extra["layer_applications"] = int(n_apps)
        extra.update(swa_info)
    return extra | {"weight_bytes_per_token": int(round(weight)), "flops_per_token": int(round(flops)),
            "kv_bytes_per_token": {str(c): int(per_pos * c + (s_pos * min(c, sw_cap) if sw_cap else 0) + state)
                                   for c in ctxs}, "approx": approx,
            "moe_weight_bytes_per_token": int(round(moe_act)), "moe_total_bytes": int(round(moe_tot)),
            "arch": arch, "model_info_version": 3,
            "gemm_flops_per_token": int(round(flops - lm_flops)), "moe_flops_per_token": int(round(moe_flops)),
            "lm_head_flops": int(round(lm_flops)), "lm_head_bytes": int(round(lm_bytes)),
            "layer_weight_bytes": int(round(layer_bytes)), "attn_flops_per_kv_pos": int(attn_flops_pos),
            "kv_bytes_per_pos": int(per_pos), "state_bytes": int(state), "state_flops_per_token": int(state_flops),
            "glue_bytes_per_token": int(round(glue)), "glue_replicated_bytes_per_token": int(glue_rep),
            "tp_allreduce_bytes_per_token": int(2 * n_apps * emb_i * act),  # TP: attn-out + MLP-out per layer
            "hidden_size": emb_i, "n_layers": int(n_layers)}


def _warn_registry(graph: dict) -> None:
    """stderr `WARN` line per graph-versus-registry mismatch; an unreadable registry is no warning and no error."""
    try:
        warnings = capabilities.registry_warnings(graph)
    except (OSError, ValueError):
        return
    for w in warnings:
        print("WARN " + w, file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--roadmap", action="store_true")
    ap.add_argument("--facts", action="store_true", help="also print model facts (evidence, not states)")
    ap.add_argument("--platform", action="append", default=[])
    ap.add_argument("--model-info", action="store_true", help="print the C-12 roofline block only")
    ap.add_argument("--ctx", type=int, action="append", default=[], help="context for --model-info (repeatable)")
    a = ap.parse_args(argv)
    if Path(a.gguf).is_dir():
        try:
            picked = model_intake.pick_gguf(a.gguf)
        except model_intake.IntakeError as e:
            print(f"capability_probe: {e}", file=sys.stderr)
            return 2
        if picked is None:
            print(f"capability_probe: no gguf in directory {a.gguf}", file=sys.stderr)
            return 2
        a.gguf = str(picked)
    if a.model_info:
        try:
            info = model_info(*read_gguf_info(Path(a.gguf)), a.ctx or None)
        except (OSError, ValueError, struct.error, UnicodeDecodeError) as e:
            print(f"capability_probe: unreadable GGUF: {e}", file=sys.stderr)
            return 2
        print(json.dumps(info, indent=1, sort_keys=True))
        return 0
    try:
        graph = capabilities.load_graph()
        _warn_registry(graph)
        rows = probe(Path(a.gguf), graph)
    except (OSError, ValueError, struct.error, UnicodeDecodeError) as e:
        print(f"capability_probe: unreadable GGUF: {e}", file=sys.stderr)
        return 2
    out = {"capabilities": rows}
    if a.facts:
        try:
            out["facts"] = facts(*read_gguf_info(Path(a.gguf)))
        except (OSError, ValueError, struct.error, UnicodeDecodeError) as e:
            print(f"capability_probe: unreadable GGUF: {e}", file=sys.stderr)
            return 2
    if a.roadmap:
        out["roadmap"] = capabilities.derive_roadmap(rows, graph, a.platform or None)
    if a.platform:
        out["platforms"] = [{"id": p, "source": "user"} for p in sorted(set(a.platform))]
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
