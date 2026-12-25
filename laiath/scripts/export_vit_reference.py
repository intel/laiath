#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch/HF-oracle fixtures for the Qwen3.5/3.6-VL ViT elementwise kernels
and the vit_flash_attn_noncausal attention kernel.

Companion to `export_mrope_rotation_reference.py` (same structure: fixed
seed, calls REAL transformers 5.5.4 functions, dumps `.npy` to `--output`).

Design doc: vit-bf16-gate-oracle-design.md (removed). Consumed by
`crates/laiath-kernels/tests/pytorch_reference_test.rs`'s
`test_vit_*_vs_pytorch` tests.

Sections:
    1. LayerNorm            (real torch.nn.LayerNorm(1152, eps=1e-6))
    2. gelu_tanh            (F.gelu(x, approximate='tanh'), ViT FFN width 4304)
    3. gelu_erf             (F.gelu(x, approximate='none'), PatchMerger width 4608)
    4. vit_rope_2d          (real apply_rotary_pos_emb_vision + rot_pos_emb)
    5. pos_embed_gather_add (real fast_pos_embed_interpolate tap extraction)
    6. add_row_bias         (numpy x + bias broadcast)
    7. add_row_bias_bf16in  (bf16 quantize/widen + numpy add)
    8. vit_flash_attn_noncausal (SDPA MATH backend, bf16-quantized Q/K/V, f32 out)

Usage:
    python export_vit_reference.py --output <dir>
"""
import argparse
import os
import types

import numpy as np
import torch
import torch.nn.functional as F

SEED = 1234

# Qwen3.5/3.6-VL vision-tower config constants (verified against
# Qwen3VLMoeVisionConfig defaults, see design doc).
HIDDEN_SIZE = 1152
INTERMEDIATE_SIZE = 4304
NUM_HEADS = 16
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS  # 72
SPATIAL_MERGE_SIZE = 2
MERGER_HIDDEN = HIDDEN_SIZE * SPATIAL_MERGE_SIZE ** 2  # 4608
NUM_POSITION_EMBEDDINGS = 2304
NUM_GRID_PER_SIDE = int(NUM_POSITION_EMBEDDINGS ** 0.5)  # 48


def save(output_dir, name, tensor, dtype=None):
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().numpy()
    else:
        arr = tensor
    if dtype is not None:
        arr = arr.astype(dtype)
    np.save(os.path.join(output_dir, name), arr)
    print(f"  saved {name}: shape={arr.shape} dtype={arr.dtype}")


def export_layer_norm(output_dir):
    print("\n=== 1. LayerNorm ===")
    nrows = 32
    x = torch.randn(nrows, HIDDEN_SIZE)
    gamma = torch.randn(HIDDEN_SIZE)
    beta = torch.randn(HIDDEN_SIZE)

    ln = torch.nn.LayerNorm(HIDDEN_SIZE, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(gamma)
        ln.bias.copy_(beta)
    y = ln(x)

    save(output_dir, "ln_x.npy", x, np.float32)
    save(output_dir, "ln_weight.npy", gamma, np.float32)
    save(output_dir, "ln_bias.npy", beta, np.float32)
    save(output_dir, "ln_out.npy", y, np.float32)


def export_gelu_tanh(output_dir):
    print("\n=== 2. gelu_tanh ===")
    rows = 17
    x = torch.randn(rows, INTERMEDIATE_SIZE) * 4.0
    y = F.gelu(x, approximate="tanh")

    save(output_dir, "gelu_tanh_in.npy", x, np.float32)
    save(output_dir, "gelu_tanh_out.npy", y, np.float32)


def export_gelu_erf(output_dir):
    print("\n=== 3. gelu_erf ===")
    rows = 17
    x = torch.randn(rows, MERGER_HIDDEN) * 4.0
    y = F.gelu(x, approximate="none")

    save(output_dir, "gelu_erf_in.npy", x, np.float32)
    save(output_dir, "gelu_erf_out.npy", y, np.float32)


def export_vit_rope_2d(output_dir):
    print("\n=== 4. vit_rope_2d ===")
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
        Qwen3VLMoeVisionModel,
        Qwen3VLMoeVisionRotaryEmbedding,
        apply_rotary_pos_emb_vision,
    )

    grid_thw = torch.tensor([[1, 8, 12]], dtype=torch.long)
    p = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())  # 96

    stub = types.SimpleNamespace()
    stub.spatial_merge_size = SPATIAL_MERGE_SIZE
    stub.rotary_pos_emb = Qwen3VLMoeVisionRotaryEmbedding(HEAD_DIM // 2)
    rotary_pos_emb_full = types.MethodType(Qwen3VLMoeVisionModel.rot_pos_emb, stub)(grid_thw)

    seq_len = rotary_pos_emb_full.shape[0]
    assert seq_len == p, f"expected {p} patches, got {seq_len}"
    rotary_pos_emb_full = rotary_pos_emb_full.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb_full, rotary_pos_emb_full), dim=-1)
    cos = emb.cos()
    sin = emb.sin()
    assert cos.shape == (p, HEAD_DIM)

    q_before = torch.randn(p, NUM_HEADS, HEAD_DIM)
    k_before = torch.randn(p, NUM_HEADS, HEAD_DIM)

    q_after, k_after = apply_rotary_pos_emb_vision(q_before, k_before, cos, sin)

    save(output_dir, "vit_rope_q_before.npy", q_before, np.float32)
    save(output_dir, "vit_rope_k_before.npy", k_before, np.float32)
    save(output_dir, "vit_rope_cos.npy", cos, np.float32)
    save(output_dir, "vit_rope_sin.npy", sin, np.float32)
    save(output_dir, "vit_rope_q_after.npy", q_after, np.float32)
    save(output_dir, "vit_rope_k_after.npy", k_after, np.float32)


def export_pos_embed_gather_add(output_dir):
    print("\n=== 5. pos_embed_gather_add ===")
    from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeVisionModel

    grid_thw = torch.tensor([[1, 8, 12]], dtype=torch.long)
    p = int((grid_thw[:, 1] * grid_thw[:, 2]).sum().item())  # 96 (pre-merge h*w)

    pos_table = torch.randn(NUM_POSITION_EMBEDDINGS, HIDDEN_SIZE)
    hidden0 = torch.randn(p, HIDDEN_SIZE)

    stub = types.SimpleNamespace()
    stub.pos_embed = torch.nn.Embedding(NUM_POSITION_EMBEDDINGS, HIDDEN_SIZE)
    with torch.no_grad():
        stub.pos_embed.weight.copy_(pos_table)
    stub.num_grid_per_side = NUM_GRID_PER_SIDE
    stub.config = types.SimpleNamespace(spatial_merge_size=SPATIAL_MERGE_SIZE)

    # Capture idx_tensor / weight_tensor by monkeypatching the Embedding's
    # __call__ to record its input right before the gather, then delegate to
    # the real module — this captures the exact pre-permute tap indices/weights
    # `fast_pos_embed_interpolate` uses, per the design doc's "prefer the
    # latter" recipe.
    captured = {}
    real_forward = stub.pos_embed.forward

    def capturing_forward(idx_tensor):
        captured["idx_tensor"] = idx_tensor.clone()
        return real_forward(idx_tensor)

    stub.pos_embed.forward = capturing_forward

    fast_pos_embed_interpolate = types.MethodType(
        Qwen3VLMoeVisionModel.fast_pos_embed_interpolate, stub
    )
    # weight_tensor isn't separately exposed by the method; recompute via the
    # same closed-form the method uses, by re-deriving from a patched multiply.
    # Simpler: patch `torch.Tensor.__mul__` is fragile; instead reimplement the
    # tiny weight-tensor extraction identically to the method's own math (uses
    # only linspace/int/clip, no model weights) so we get bit-identical taps.
    h, w = int(grid_thw[0, 1]), int(grid_thw[0, 2])
    h_idxs = torch.linspace(0, NUM_GRID_PER_SIDE - 1, h)
    w_idxs = torch.linspace(0, NUM_GRID_PER_SIDE - 1, w)
    h_idxs_floor = h_idxs.int()
    w_idxs_floor = w_idxs.int()
    h_idxs_ceil = (h_idxs.int() + 1).clip(max=NUM_GRID_PER_SIDE - 1)
    w_idxs_ceil = (w_idxs.int() + 1).clip(max=NUM_GRID_PER_SIDE - 1)
    dh = h_idxs - h_idxs_floor
    dw = w_idxs - w_idxs_floor
    weight_list = [
        ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
        ((1 - dh)[None].T * dw[None]).flatten(),
        (dh[None].T * (1 - dw)[None]).flatten(),
        (dh[None].T * dw[None]).flatten(),
    ]
    weight_tensor = torch.stack(weight_list, dim=0)  # [4, p]

    _ = fast_pos_embed_interpolate(grid_thw)  # triggers capture of idx_tensor
    idx_tensor = captured["idx_tensor"]  # [4, p] int64, tap-major
    assert idx_tensor.shape == (4, p)
    assert weight_tensor.shape == (4, p)

    expected = hidden0.clone()
    for t in range(4):
        expected = expected + weight_tensor[t][:, None] * pos_table[idx_tensor[t]]

    save(output_dir, "pos_embed_table.npy", pos_table, np.float32)
    save(output_dir, "pos_embed_hidden0.npy", hidden0, np.float32)
    save(output_dir, "pos_embed_indices.npy", idx_tensor, np.int32)
    save(output_dir, "pos_embed_weights.npy", weight_tensor, np.float32)
    save(output_dir, "pos_embed_out.npy", expected, np.float32)


def export_add_row_bias(output_dir):
    print("\n=== 6. add_row_bias ===")
    m, n = 17, HIDDEN_SIZE
    x = torch.randn(m, n)
    bias = torch.randn(n)
    expected = x + bias

    save(output_dir, "add_row_bias_x.npy", x, np.float32)
    save(output_dir, "add_row_bias_bias.npy", bias, np.float32)
    save(output_dir, "add_row_bias_out.npy", expected, np.float32)


def export_add_row_bias_bf16in(output_dir):
    print("\n=== 7. add_row_bias_bf16in ===")
    m, n = 17, HIDDEN_SIZE
    x_f32 = torch.randn(m, n)
    x_bf16 = x_f32.to(torch.bfloat16)
    x_widened = x_bf16.to(torch.float32)
    bias = torch.randn(n)
    expected = x_widened + bias

    src_u16 = x_bf16.view(torch.uint16).numpy()

    save(output_dir, "add_row_bias_bf16_src.npy", src_u16)
    save(output_dir, "add_row_bias_bf16_bias.npy", bias, np.float32)
    save(output_dir, "add_row_bias_bf16_out.npy", expected, np.float32)


def export_vit_flash_attn_noncausal(output_dir):
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    print("\n=== 8. vit_flash_attn_noncausal ===")
    scale = 1.0 / (HEAD_DIM ** 0.5)  # 1/sqrt(72)
    for p in (96, 200):
        # Head-major [n_heads, P, head_dim]; f32 draw -> bf16 round -> f32 widen.
        q_f32 = torch.randn(NUM_HEADS, p, HEAD_DIM)
        k_f32 = torch.randn(NUM_HEADS, p, HEAD_DIM)
        v_f32 = torch.randn(NUM_HEADS, p, HEAD_DIM)
        q_bf16, k_bf16, v_bf16 = (t.to(torch.bfloat16) for t in (q_f32, k_f32, v_f32))
        q_w, k_w, v_w = (t.to(torch.float32) for t in (q_bf16, k_bf16, v_bf16))
        with sdpa_kernel([SDPBackend.MATH]):
            out = F.scaled_dot_product_attention(
                q_w, k_w, v_w, attn_mask=None, is_causal=False, scale=scale,
            )  # [NUM_HEADS, p, HEAD_DIM] f32

        save(output_dir, f"flash_attn_p{p}_q.npy", q_bf16.view(torch.uint16).numpy())
        save(output_dir, f"flash_attn_p{p}_k.npy", k_bf16.view(torch.uint16).numpy())
        save(output_dir, f"flash_attn_p{p}_v.npy", v_bf16.view(torch.uint16).numpy())
        save(output_dir, f"flash_attn_p{p}_out.npy", out, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    torch.manual_seed(SEED)

    export_layer_norm(args.output)
    export_gelu_tanh(args.output)
    export_gelu_erf(args.output)
    export_vit_rope_2d(args.output)
    export_pos_embed_gather_add(args.output)
    export_add_row_bias(args.output)
    export_add_row_bias_bf16in(args.output)
    export_vit_flash_attn_noncausal(args.output)

    print("\nAll ViT reference fixtures written to:", args.output)


if __name__ == "__main__":
    main()
