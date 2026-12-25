#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fused-row order checker of the Qwen4-35B-A3B S1 quality stage (D3, formerly case V05).

For the chosen layers, dequantize the GGUF fused roles (Q8_0, numpy) and compare against the BF16 HF tensors for each
candidate block order (A then B, B then A):
  attn_qkv_gate   = in_proj_qkv + in_proj_z        (GDN layers only)
  ssm_beta_alpha  = in_proj_b + in_proj_a          (GDN layers only)
  hc_attn_down_inject / hc_ffn_down_inject = input_mix_weight_down + block_inject_weight
                  of attn_hyper_connection / mlp_hyper_connection (every layer)
GDN roles are also tried with their per-v-head rows (v part of in_proj_qkv, in_proj_z, in_proj_b, in_proj_a)
permuted from the HF grouped order (v = k*r + j) to the tiled order (j*n_k + k) and back (order suffix `/vtiled`,
`/vgrouped`): the v-head order inside the GGUF is a measured fact, not an assumption.
Metric: relative Frobenius error ||g - h|| / ||h||. Prints one `FUSED-ROWS role=<r> layer=<l> order=<o> err=<e>` per
(role, layer) for the best order and `FUSED-ROWS PASS` when every best err <= 0.02 and every other order > 0.2.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

BEST_MAX = 0.02
OTHER_MIN = 0.2
Q8_BLOCK = 32
Q8_BYTES = 34

# role -> (hf module path template, ordered part names, gdn only)
ROLES = {
    "attn_qkv_gate": ("linear_attn.{p}.weight", ("in_proj_qkv", "in_proj_z"), True),
    "ssm_beta_alpha": ("linear_attn.{p}.weight", ("in_proj_b", "in_proj_a"), True),
    "hc_attn_down_inject": ("attn_hyper_connection.{p}.weight", ("input_mix_weight_down", "block_inject_weight"), False),
    "hc_ffn_down_inject": ("mlp_hyper_connection.{p}.weight", ("input_mix_weight_down", "block_inject_weight"), False),
}
SHORT = {"in_proj_qkv": "qkv", "in_proj_z": "z", "in_proj_b": "beta", "in_proj_a": "alpha",
         "input_mix_weight_down": "down", "block_inject_weight": "inject"}


# ---------------------------------------------------------------- pure helpers (tests cover each)
def dequant_q8_0(raw, rows, cols):
    """Q8_0 bytes (any shape, rows*cols/32*34 bytes) -> float32 [rows, cols]."""
    b = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)).reshape(-1, Q8_BYTES)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)  # [n, 1]
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, cols)


def rel_err(g, h):
    return float(np.linalg.norm(g.astype(np.float64) - h.astype(np.float64)) / max(np.linalg.norm(h.astype(np.float64)), 1e-30))


def order_name(names):
    return "_".join(SHORT.get(n, n) for n in names)


def pick_order(g, parts):
    """{order name: err} for every ordering of `parts` ({part name: [rows_i, cols] array}) stacked row-wise vs `g`."""
    errs = {}
    for perm in itertools.permutations(parts):
        h = np.concatenate([parts[n] for n in perm], axis=0)
        errs[order_name(perm)] = rel_err(g, h) if h.shape == g.shape else float("inf")
    return errs


def vhead_reorder(h, n_k, n_v, head_dim, to_tiled=True):
    """Permute per-v-head row blocks of `h` ([n_v*head_dim, cols]). HF groups v heads by k head (v = k*r + j,
    r = n_v / n_k); `to_tiled` gives the tiled order (j*n_k + k), else the inverse permutation."""
    r = n_v // n_k
    rows, cols = h.shape
    a, b = (n_k, r) if to_tiled else (r, n_k)
    return h.reshape(a, b, head_dim, cols).transpose(1, 0, 2, 3).reshape(rows, cols)


def layouts(parts, vrows, n_k, n_v):
    """{suffix: parts}: the parts as stored ('') and with their v-head rows permuted each way ('/vtiled',
    '/vgrouped'). `vrows` = {part: (first v row, head_dim)} names which rows of a part are per-v-head."""
    out = {"": parts}
    if not vrows:
        return out
    for suf, tiled in (("/vtiled", True), ("/vgrouped", False)):
        cur = {}
        for n, h in parts.items():
            if n in vrows:
                start, hd = vrows[n]
                h = np.concatenate([h[:start], vhead_reorder(h[start:], n_k, n_v, hd, tiled)], axis=0)
            cur[n] = h
        out[suf] = cur
    return out


def verdict(errs):
    """(best order, best err, ok): ok when best <= BEST_MAX and every other order > OTHER_MIN."""
    best = min(errs, key=errs.get)
    others = [e for k, e in errs.items() if k != best]
    return best, errs[best], errs[best] <= BEST_MAX and all(e > OTHER_MIN for e in others)


def orient(h, rows, cols):
    """HF tensor as [rows, cols]; transposed when its shape says so, else None."""
    if h.shape == (rows, cols):
        return h
    if h.shape == (cols, rows):
        return h.T
    return None


# ---------------------------------------------------------------- real tensors (lazy imports)
class Hf:
    def __init__(self, hf_dir):
        self.dir = Path(hf_dir)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        cfg = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        tc = cfg.get("text_config") or cfg
        self.layer_types = tc["layer_types"]
        self.n_k, self.n_v = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
        self.dk, self.dv = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])

    def vrows(self, role):
        """{part: (first v row, head_dim)} of the per-v-head rows of a GDN role ({} for other roles)."""
        if role == "attn_qkv_gate":
            return {"in_proj_qkv": (2 * self.n_k * self.dk, self.dv), "in_proj_z": (0, self.dv)}
        if role == "ssm_beta_alpha":
            return {"in_proj_b": (0, 1), "in_proj_a": (0, 1)}
        return {}

    def get(self, name):
        from safetensors import safe_open
        with safe_open(str(self.dir / self.map[name]), framework="pt") as f:
            return f.get_tensor(name).float().numpy()


def run(gguf_path, hf_dir, layers):
    import gguf
    hf = Hf(hf_dir)
    tensors = {t.name: t for t in gguf.GGUFReader(str(gguf_path)).tensors}
    ok_all = True
    checked = 0
    for layer in layers:
        gdn = hf.layer_types[layer] == "linear_attention"
        for role, (tmpl, names, gdn_only) in ROLES.items():
            if gdn_only and not gdn:
                print(f"FUSED-ROWS skip role={role} layer={layer} reason=fa-layer")
                continue
            t = tensors.get(f"blk.{layer}.{role}.weight")
            if t is None:
                print(f"FUSED-ROWS FAIL role={role} layer={layer} reason=gguf tensor missing")
                ok_all = False
                continue
            if t.tensor_type.name != "Q8_0":
                print(f"FUSED-ROWS FAIL role={role} layer={layer} reason=type {t.tensor_type.name} is not Q8_0")
                ok_all = False
                continue
            cols, rows = int(t.shape[0]), int(t.shape[1])  # gguf shape is [ne0 (in), ne1 (out)]
            g = dequant_q8_0(t.data, rows, cols)
            prefix = f"model.language_model.layers.{layer}."
            parts = {}
            for p in names:
                h = hf.get(prefix + tmpl.format(p=p))
                # row count of the part is the HF dim that is not the shared input dim
                parts[p] = h if h.shape[1] == cols else h.T
            errs = {}
            for suf, cand in layouts(parts, hf.vrows(role), hf.n_k, hf.n_v).items():
                errs.update({k + suf: v for k, v in pick_order(g, cand).items()})
            best, err, ok = verdict(errs)
            print(f"FUSED-ROWS role={role} layer={layer} order={best} err={err:.5f} "
                  f"others={','.join(f'{k}:{v:.3f}' for k, v in sorted(errs.items()) if k != best)}")
            ok_all &= ok
            checked += 1
    if checked == 0:
        print("FUSED-ROWS FAIL nothing checked")
        return 1
    print("FUSED-ROWS PASS" if ok_all else "FUSED-ROWS FAIL")
    return 0 if ok_all else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--layers", default="0,1,3,39")
    a = ap.parse_args(argv)
    return run(a.gguf, a.hf_dir, [int(x) for x in a.layers.split(",") if x])


if __name__ == "__main__":
    sys.exit(main())
