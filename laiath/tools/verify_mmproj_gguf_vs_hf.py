#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Byte-level provenance check for the Qwen3.6-VL mmproj GGUF conversion.

Compares tensors in `mmproj-BF16.gguf` (GGUF `v.*` / `mm.*` namespace) against
the corresponding tensors in the HF `Qwen3.6-35B-A3B` safetensors checkpoint
(`model.visual.*` namespace), to confirm `convert_hf_to_gguf.py`'s
tensor-name mapping + dtype handling was applied correctly:

  - F32 tensors (GGUF norms/biases, upconverted from HF's on-disk BF16):
    widen HF's BF16 to F32 and diff against GGUF's F32 bytes directly.
  - BF16 weight tensors (GGUF weights, passthrough copy of HF's BF16):
    widen BOTH to F32 and diff; expect EXACT (0 ULP) equality since this
    should be a straight bit-for-bit copy, no lossy transform.
  - `v.patch_embd.weight` / `v.patch_embd.weight.1`: HF stores the Conv3D
    kernel as a single `[1152, 3, 2, 16, 16]` BF16 tensor (out_ch, in_ch,
    temporal=2, kh, kw). GGUF splits the temporal dim into two F32
    `[16, 16, 3, 1152]` tensors (reversed dim order). Verified by slicing
    HF's temporal dim and permuting to GGUF's dim order before comparing.

Usage: python tools/verify_mmproj_gguf_vs_hf.py
Requires: `gguf`, `safetensors`, `torch` (or `numpy` with `ml_dtypes`) Python
packages — this repo's dev machine already has all three (mambaforge env).
"""

import json
import os
import sys

import gguf
import torch
from safetensors import safe_open

if not os.environ.get("MMPROJ_GGUF") and not os.environ.get("LAIATH_MODEL_DIR"):
    sys.exit("MMPROJ_GGUF and LAIATH_MODEL_DIR are both unset: set LAIATH_MODEL_DIR to the model root")
GGUF_PATH = os.environ.get("MMPROJ_GGUF") or os.path.join(
    os.environ["LAIATH_MODEL_DIR"], "Qwen3.6-35B-A3B-GGUF", "mmproj-BF16.gguf")
HF_DIR = os.environ["QWEN36_HF_DIR"]  # HF safetensors dir (required)
HF_INDEX = HF_DIR + r"\model.safetensors.index.json"


def load_hf_index():
    with open(HF_INDEX) as f:
        return json.load(f)["weight_map"]


def hf_tensor(weight_map, key):
    """Load one HF tensor (by its `model.visual.*` key) as a torch tensor."""
    shard = weight_map[key]
    with safe_open(HF_DIR + "\\" + shard, framework="pt") as f:
        return f.get_tensor(key)


def gguf_tensor_f32(reader_by_name, name):
    """Load a GGUF tensor's raw data as float32 numpy.

    For F32 tensors (`tensor_type == 0`), the `gguf` package's `.data`
    already decodes to float32 directly, with shape = `reversed(t.shape)`
    (`t.shape` is the GGUF file's declared ggml dim order; `.data`'s numpy
    shape is the "natural"/row-major order, e.g. a GGUF-declared
    `[16, 16, 3, 1152]` tensor's `.data` comes back shaped `(1152, 3, 16, 16)`).

    For BF16 tensors (`tensor_type == 30`), the `gguf` package does NOT
    decode BF16 — `.data` comes back as raw `uint8` byte pairs (last dim
    doubled vs the natural element shape, e.g. `(4304, 2304)` instead of
    `(4304, 1152)` for a `[4304, 1152]`-declared BF16 tensor). Widen
    manually: view the raw bytes as uint16 (BF16 bit pattern = truncated
    F32 upper 16 bits), left-shift by 16 into the upper half of a uint32,
    and reinterpret as float32 — standard BF16->F32 widening.
    """
    t = reader_by_name[name]
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return t.data.astype("float32")
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        natural_shape = tuple(reversed(t.shape))
        raw_u16 = t.data.reshape(-1).view("uint16")
        widened_u32 = raw_u16.astype("uint32") << 16
        f32 = widened_u32.view("float32")
        return f32.reshape(natural_shape)
    raise ValueError(f"unexpected GGUF tensor_type {t.tensor_type} for {name}")


# Tensor-name mapping (GGUF `v.*`/`mm.*` <-> HF `model.visual.*`), re-derived
# from the two checkpoints' tensor lists (not assumed) — this is exactly what
# convert_hf_to_gguf.py's clip/qwen3vl conversion path applies:
#
#   v.blk.N.attn_qkv.{weight,bias}  <-> model.visual.blocks.N.attn.qkv.{weight,bias}
#   v.blk.N.attn_out.{weight,bias}  <-> model.visual.blocks.N.attn.proj.{weight,bias}
#   v.blk.N.ffn_up.{weight,bias}    <-> model.visual.blocks.N.mlp.linear_fc1.{weight,bias}
#   v.blk.N.ffn_down.{weight,bias}  <-> model.visual.blocks.N.mlp.linear_fc2.{weight,bias}
#   v.blk.N.ln1.{weight,bias}       <-> model.visual.blocks.N.norm1.{weight,bias}
#   v.blk.N.ln2.{weight,bias}       <-> model.visual.blocks.N.norm2.{weight,bias}
#   v.patch_embd.bias               <-> model.visual.patch_embed.proj.bias
#   v.patch_embd.weight             <-> model.visual.patch_embed.proj.weight[..., 0, :, :]
#                                        (temporal slice 0), permuted (1152,3,16,16)->(16,16,3,1152)
#   v.patch_embd.weight.1           <-> model.visual.patch_embed.proj.weight[..., 1, :, :]
#                                        (temporal slice 1), same permute
#   v.position_embd.weight          <-> model.visual.pos_embed.weight
#   v.post_ln.{weight,bias}         <-> model.visual.merger.norm.{weight,bias}
#   mm.0.{weight,bias}              <-> model.visual.merger.linear_fc1.{weight,bias}
#   mm.2.{weight,bias}              <-> model.visual.merger.linear_fc2.{weight,bias}

F32_PAIRS = [
    ("v.blk.0.ln1.weight", "model.visual.blocks.0.norm1.weight"),
    ("v.blk.0.ln1.bias", "model.visual.blocks.0.norm1.bias"),
    ("v.blk.0.ln2.weight", "model.visual.blocks.0.norm2.weight"),
    ("v.blk.5.ln1.weight", "model.visual.blocks.5.norm1.weight"),
    ("v.patch_embd.bias", "model.visual.patch_embed.proj.bias"),
    ("v.post_ln.weight", "model.visual.merger.norm.weight"),
    ("v.post_ln.bias", "model.visual.merger.norm.bias"),
    ("v.blk.0.attn_qkv.bias", "model.visual.blocks.0.attn.qkv.bias"),
]

BF16_WEIGHT_PAIRS = [
    ("v.blk.0.ffn_up.weight", "model.visual.blocks.0.mlp.linear_fc1.weight"),
    ("v.blk.0.ffn_down.weight", "model.visual.blocks.0.mlp.linear_fc2.weight"),
    ("v.blk.0.attn_qkv.weight", "model.visual.blocks.0.attn.qkv.weight"),
    ("v.blk.0.attn_out.weight", "model.visual.blocks.0.attn.proj.weight"),
    ("v.blk.12.ffn_up.weight", "model.visual.blocks.12.mlp.linear_fc1.weight"),
    ("mm.0.weight", "model.visual.merger.linear_fc1.weight"),
    ("mm.2.weight", "model.visual.merger.linear_fc2.weight"),
]


def compare_f32(name, expected_f32, actual_f32, exact=False, atol=0.0):
    diff = (expected_f32 - actual_f32)
    max_abs = float(diff.abs().max()) if hasattr(diff, "abs") else float(abs(diff).max())
    n_mismatch = int((diff != 0).sum())
    status = "EXACT MATCH" if max_abs == 0.0 else f"MISMATCH max_abs_diff={max_abs}"
    print(f"  {name}: shape={tuple(expected_f32.shape)} n_mismatch_elems={n_mismatch}/{expected_f32.numel() if hasattr(expected_f32,'numel') else expected_f32.size} -> {status}")
    return max_abs == 0.0


def main():
    weight_map = load_hf_index()
    reader = gguf.GGUFReader(GGUF_PATH)
    by_name = {t.name: t for t in reader.tensors}

    all_ok = True

    print("=== F32 tensor comparison (GGUF F32 vs HF BF16-widened-to-F32) ===")
    for gguf_name, hf_key in F32_PAIRS:
        gguf_vals = torch.from_numpy(gguf_tensor_f32(by_name, gguf_name).copy())
        hf_vals = hf_tensor(weight_map, hf_key).to(torch.float32)
        assert gguf_vals.shape == hf_vals.shape, (
            f"{gguf_name} shape {gguf_vals.shape} != {hf_key} shape {hf_vals.shape}"
        )
        ok = compare_f32(f"{gguf_name} <-> {hf_key}", hf_vals, gguf_vals)
        all_ok = all_ok and ok

    print()
    print("=== BF16 weight tensor comparison (both widened to F32, expect EXACT) ===")
    for gguf_name, hf_key in BF16_WEIGHT_PAIRS:
        gguf_vals = torch.from_numpy(gguf_tensor_f32(by_name, gguf_name).copy())
        hf_vals = hf_tensor(weight_map, hf_key).to(torch.float32)
        assert gguf_vals.shape == hf_vals.shape, (
            f"{gguf_name} shape {gguf_vals.shape} != {hf_key} shape {hf_vals.shape}"
        )
        ok = compare_f32(f"{gguf_name} <-> {hf_key}", hf_vals, gguf_vals)
        all_ok = all_ok and ok

    print()
    print("=== patch_embd Conv3D temporal-split comparison ===")
    # HF: [1152 out_ch, 3 in_ch, 2 temporal, 16 kh, 16 kw], BF16. GGUF's
    # `.data` natural numpy shape for a GGUF-declared [16,16,3,1152] tensor
    # is (1152, 3, 16, 16) -- SAME element order as HF's [out_ch, in_ch,
    # kh, kw] temporal slice, so no permute is needed, just the slice.
    hf_patch = hf_tensor(weight_map, "model.visual.patch_embed.proj.weight")
    print(f"  HF model.visual.patch_embed.proj.weight shape={tuple(hf_patch.shape)} dtype={hf_patch.dtype}")
    for temporal_idx, gguf_name in enumerate(["v.patch_embd.weight", "v.patch_embd.weight.1"]):
        hf_slice = hf_patch[:, :, temporal_idx, :, :].to(torch.float32).contiguous()  # [1152,3,16,16]
        gguf_vals = torch.from_numpy(gguf_tensor_f32(by_name, gguf_name).copy())
        assert gguf_vals.shape == hf_slice.shape, (
            f"{gguf_name} shape {gguf_vals.shape} != HF temporal slice shape {hf_slice.shape}"
        )
        ok = compare_f32(f"{gguf_name} <-> HF temporal[{temporal_idx}]", hf_slice, gguf_vals)
        all_ok = all_ok and ok

    print()
    print("=== v.position_embd.weight <-> model.visual.pos_embed.weight ===")
    hf_pos = hf_tensor(weight_map, "model.visual.pos_embed.weight").to(torch.float32)
    gguf_pos = torch.from_numpy(gguf_tensor_f32(by_name, "v.position_embd.weight").copy())
    assert gguf_pos.shape == hf_pos.shape, f"shape mismatch {gguf_pos.shape} vs {hf_pos.shape}"
    ok = compare_f32("v.position_embd.weight <-> model.visual.pos_embed.weight", hf_pos, gguf_pos)
    all_ok = all_ok and ok

    print()
    print("ALL EXACT" if all_ok else "SOME MISMATCHES FOUND")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
