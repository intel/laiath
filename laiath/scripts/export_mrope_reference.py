#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Position-id oracle for Qwen3.5/3.6-VL M-RoPE (Phase 3, image-support epic).

Calls the installed transformers 5.5.4 `Qwen3_5MoeModel.get_rope_index`
(`modeling_qwen3_5_moe.py:1511-1602`) with synthetic `input_ids` +
`image_grid_thw`, dumping `position_ids` (3, seq) to `.npy` for each of the
covered cases. This is a pure host-logic oracle — no model weights are
loaded, only a bare `Qwen3_5MoeModel.__new__` instance so `get_rope_index`
(an ordinary method, no `self` state besides `self.config`) can run.

Follows `skills/kernel/laiath-pytorch-validation.md`'s "For Model-Dependent
Kernels" pattern, but since `get_rope_index` needs no weights (only
`self.config.vision_config.spatial_merge_size`), we skip the full
`from_pretrained` load and build a minimal stand-in.

Usage:
    python export_mrope_reference.py --output <dir>

Cases covered (mirrors laiath-engine-base's compute_mrope_position_ids
Rust unit tests):
    1. text_only       — no image tokens at all.
    2. single_image     — text prefix + one image block + text suffix.
    3. image_then_text  — image block first, text after (verifies
                          current_pos advance uses the image's merged
                          grid size, not a flat continuation).
    4. multiple_images  — two separate image blocks separated by text.
"""
import argparse
import types

import numpy as np
import torch

IMAGE_TOKEN_ID = 248056
SPATIAL_MERGE_SIZE = 2


def get_rope_index(input_ids: torch.Tensor, image_grid_thw: torch.Tensor | None):
    """Call the real transformers get_rope_index/get_vision_position_ids
    via a minimal stand-in object (only needs .config.vision_config
    .spatial_merge_size — no actual model weights)."""
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModel

    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=SPATIAL_MERGE_SIZE)
    )
    # Bind the real methods onto the stub so `self` resolves correctly.
    stub.get_vision_position_ids = types.MethodType(
        Qwen3_5MoeModel.get_vision_position_ids, stub
    )
    stub.get_rope_index = types.MethodType(Qwen3_5MoeModel.get_rope_index, stub)

    seq_len = input_ids.shape[1]
    mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).to(torch.int32)
    position_ids, mrope_position_deltas = stub.get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=None,
        attention_mask=None,
    )
    assert position_ids.shape == (3, 1, seq_len)
    return position_ids[:, 0, :].to(torch.int32), mrope_position_deltas[0, 0].item()


def image_block(grid_thw):
    """Number of image_token_id tokens a (t,h,w) grid_thw produces after
    spatial_merge_size division (matches get_vision_position_ids)."""
    t, h, w = grid_thw
    return t * (h // SPATIAL_MERGE_SIZE) * (w // SPATIAL_MERGE_SIZE)


def make_case_text_only():
    ids = list(range(100, 100 + 12))  # 12 arbitrary text tokens
    input_ids = torch.tensor([ids], dtype=torch.long)
    return input_ids, None


def make_case_single_image():
    grid = (1, 8, 12)  # matches plan's synthetic example
    n_img = image_block(grid)
    ids = [1, 2, 3] + [IMAGE_TOKEN_ID] * n_img + [4, 5, 6, 7]
    input_ids = torch.tensor([ids], dtype=torch.long)
    image_grid_thw = torch.tensor([grid], dtype=torch.long)
    return input_ids, image_grid_thw


def make_case_image_then_text():
    grid = (1, 4, 6)
    n_img = image_block(grid)
    ids = [IMAGE_TOKEN_ID] * n_img + [10, 11, 12, 13, 14]
    input_ids = torch.tensor([ids], dtype=torch.long)
    image_grid_thw = torch.tensor([grid], dtype=torch.long)
    return input_ids, image_grid_thw


def make_case_multiple_images():
    grid_a = (1, 4, 6)
    grid_b = (1, 6, 4)
    n_a = image_block(grid_a)
    n_b = image_block(grid_b)
    ids = (
        [1, 2]
        + [IMAGE_TOKEN_ID] * n_a
        + [3, 4, 5]
        + [IMAGE_TOKEN_ID] * n_b
        + [6]
    )
    input_ids = torch.tensor([ids], dtype=torch.long)
    image_grid_thw = torch.tensor([grid_a, grid_b], dtype=torch.long)
    return input_ids, image_grid_thw


CASES = {
    "text_only": make_case_text_only,
    "single_image": make_case_single_image,
    "image_then_text": make_case_image_then_text,
    "multiple_images": make_case_multiple_images,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import os
    os.makedirs(args.output, exist_ok=True)

    for name, make_case in CASES.items():
        input_ids, image_grid_thw = make_case()
        position_ids, delta = get_rope_index(input_ids, image_grid_thw)
        pos_np = position_ids.numpy().astype(np.int32)  # (3, seq)
        ids_np = input_ids[0].numpy().astype(np.int32)
        np.save(os.path.join(args.output, f"{name}_input_ids.npy"), ids_np)
        np.save(os.path.join(args.output, f"{name}_position_ids.npy"), pos_np)
        print(f"[{name}] seq_len={ids_np.shape[0]} position_ids.shape={pos_np.shape} "
              f"delta={delta}")
        print(f"  T: {pos_np[0].tolist()}")
        print(f"  H: {pos_np[1].tolist()}")
        print(f"  W: {pos_np[2].tolist()}")


if __name__ == "__main__":
    main()
