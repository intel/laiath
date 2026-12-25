#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Rotation-output oracle for Qwen3.5/3.6-VL M-RoPE (Phase 3, image-support epic).

Companion to `export_mrope_reference.py` (which dumps only `position_ids`).
This script additionally dumps Q/K before/after `apply_rotary_pos_emb` fed by
the real `Qwen3_5MoeTextRotaryEmbedding` (interleaved-mrope cos/sin), for the
`pytorch_reference_test.rs::test_mrope_vs_pytorch_q_and_k` fixtures.

Uses the same synthetic image-bearing sequence as `export_mrope_reference.py`'s
`single_image` case (text prefix + image_grid_thw=(1,8,12) run + text suffix)
so the T/H/W position axes genuinely diverge. Q/K are random (fixed seed, not
time-based), matching the checkpoint's real head_dim/n_heads/n_kv_heads.
`apply_rotary_pos_emb` (the real transformers function, not a reimplementation)
is called with the interleaved-mrope cos/sin to produce the oracle output.

Follows `skills/kernel/laiath-pytorch-validation.md`'s "For Model-Dependent
Kernels" RoPE pattern (monkey-patch-free here since we call the rotary module
and apply_rotary_pos_emb directly rather than hooking a live forward pass —
no model weights are needed for either).

Usage:
    python export_mrope_rotation_reference.py --output <dir>

Outputs (under --output, same convention as reference_data_rope/rope_*.npy):
    mrope_q_before.npy   [1,16,seq,256] f32
    mrope_k_before.npy   [1,2,seq,256]  f32
    mrope_positions.npy  [3,seq]        i32
    mrope_section.npy    [3]            i32  = {11,11,10}
    mrope_q_after.npy    [1,16,seq,256] f32
    mrope_k_after.npy    [1,2,seq,256]  f32
"""
import argparse
import os
import types

import numpy as np
import torch

IMAGE_TOKEN_ID = 248056
SPATIAL_MERGE_SIZE = 2

# Checkpoint config.json values (re-verified, see plan doc §Re-verified ground truth).
HEAD_DIM = 256
N_HEADS = 16
N_KV_HEADS = 2
ROPE_THETA = 10_000_000.0
PARTIAL_ROTARY_FACTOR = 0.25
MROPE_SECTION = [11, 11, 10]
SEED = 1234


def image_block(grid_thw):
    t, h, w = grid_thw
    return t * (h // SPATIAL_MERGE_SIZE) * (w // SPATIAL_MERGE_SIZE)


def make_synthetic_sequence():
    """text prefix + image run (grid_thw=(1,8,12) -> 4x6=24 merged tokens) + text suffix."""
    grid = (1, 8, 12)
    n_img = image_block(grid)
    ids = [1, 2, 3] + [IMAGE_TOKEN_ID] * n_img + [4, 5, 6, 7]
    input_ids = torch.tensor([ids], dtype=torch.long)
    image_grid_thw = torch.tensor([grid], dtype=torch.long)
    return input_ids, image_grid_thw


def get_position_ids(input_ids, image_grid_thw):
    """Call the real transformers get_rope_index via a minimal stand-in
    object (mirrors export_mrope_reference.py's stub)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModel

    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=SPATIAL_MERGE_SIZE)
    )
    stub.get_vision_position_ids = types.MethodType(
        Qwen3_5MoeModel.get_vision_position_ids, stub
    )
    stub.get_rope_index = types.MethodType(Qwen3_5MoeModel.get_rope_index, stub)

    seq_len = input_ids.shape[1]
    mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).to(torch.int32)
    position_ids, _ = stub.get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        attention_mask=None,
    )
    assert position_ids.shape == (3, 1, seq_len)
    return position_ids[:, 0, :].to(torch.long)  # (3, seq)


def make_rotary_embedding():
    """Build the real Qwen3_5MoeTextRotaryEmbedding via a minimal config
    stand-in (only needs .rope_parameters, .max_position_embeddings,
    .hidden_size/.num_attention_heads or .head_dim -- no model weights)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding

    config = types.SimpleNamespace(
        max_position_embeddings=4096,
        head_dim=HEAD_DIM,
        hidden_size=HEAD_DIM * N_HEADS,
        num_attention_heads=N_HEADS,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": ROPE_THETA,
            "partial_rotary_factor": PARTIAL_ROTARY_FACTOR,
            "mrope_section": MROPE_SECTION,
        },
    )
    return Qwen3_5MoeTextRotaryEmbedding(config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    torch.manual_seed(SEED)

    input_ids, image_grid_thw = make_synthetic_sequence()
    seq_len = input_ids.shape[1]
    position_ids = get_position_ids(input_ids, image_grid_thw)  # (3, seq) long

    print(f"seq_len={seq_len}")
    print(f"  T: {position_ids[0].tolist()}")
    print(f"  H: {position_ids[1].tolist()}")
    print(f"  W: {position_ids[2].tolist()}")

    rotary_emb = make_rotary_embedding()

    # Random Q/K, fixed seed (torch.manual_seed above governs this draw).
    q_before = torch.randn(1, N_HEADS, seq_len, HEAD_DIM, dtype=torch.float32)
    k_before = torch.randn(1, N_KV_HEADS, seq_len, HEAD_DIM, dtype=torch.float32)

    # cos/sin from the real rotary module, fed the (3, seq) position_ids.
    # `x` is only used for dtype/device by `forward`, not shape.
    cos, sin = rotary_emb(q_before, position_ids.unsqueeze(1))  # position_ids: (3, 1, seq) expected

    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import apply_rotary_pos_emb

    q_after, k_after = apply_rotary_pos_emb(q_before, k_before, cos, sin, unsqueeze_dim=1)

    def save(name, tensor, dtype=np.float32):
        arr = tensor.detach().numpy().astype(dtype)
        np.save(os.path.join(args.output, name), arr)
        print(f"  saved {name}: shape={arr.shape} dtype={arr.dtype}")

    save("mrope_q_before.npy", q_before)
    save("mrope_k_before.npy", k_before)
    save("mrope_positions.npy", position_ids, dtype=np.int32)
    save("mrope_section.npy", torch.tensor(MROPE_SECTION), dtype=np.int32)
    save("mrope_q_after.npy", q_after)
    save("mrope_k_after.npy", k_after)


if __name__ == "__main__":
    main()
