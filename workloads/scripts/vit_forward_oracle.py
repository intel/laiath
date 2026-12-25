# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ground-truth oracle for Rust `vit_forward.rs` verification (Phase 4 of the
vision-enablement plan, Verification section).

Runs the REAL transformers 5.5.4 `Qwen3VLMoeVisionModel` (vision tower only,
weights loaded from the sharded HF safetensors checkpoint
`Qwen3.6-35B-A3B`) forward pass, capturing intermediate `.npy` dumps at the
exact stages `vit_forward.rs`'s oracle tests expect:

  1. Patch-embed output, right after `self.patch_embed(hidden_states)`.
  2. Post pos-embed-add, right after `hidden_states = hidden_states + pos_embeds`.
  3. Hidden states after transformer block 0.
  4. Hidden states after transformer block 26 (last block, pre-merger).
  5. Final merged embeddings (`self.merger(hidden_states)` / `pooler_output`).

Two fixtures:
  - Real image `workloads/prompts/mathv-1327.jpg` (P=624 patches), reusing
    `vision_preprocess_oracle.py`'s `Qwen2VLImageProcessorPil` call
    (image_mean=image_std=[0.5,0.5,0.5], min_pixels=65536,
    max_pixels=16777216 -- this checkpoint's real preprocessor_config.json
    values).
  - Synthetic fixture, grid_thw=[1,4,4] (P=16), a fixed-seed
    `torch.manual_seed(0)` random `pixel_values` tensor (no real image), for
    fast iteration. Only the final merged-output oracle is dumped for this
    fixture (per `vit_forward.rs`'s test expectations) plus the input
    `pixel_values` itself (the Rust harness needs it as an input, not just
    an oracle output).

Only the vision-tower weights (`model.visual.*` prefix, ~333 tensors across
shards `model-00001-of-00026.safetensors` and `model-00002-of-00026.safetensors`
per `model.safetensors.index.json`) are loaded -- NOT the full ~70GB
checkpoint -- to keep this fast and memory-light.

Run with:

    QWEN36_HF_DIR=<path to Qwen3.6-35B-A3B HF checkout> \
      python workloads/scripts/vit_forward_oracle.py
"""

import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)
from transformers.models.qwen3_vl_moe.configuration_qwen3_vl_moe import (
    Qwen3VLMoeVisionConfig,
)
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import (
    Qwen3VLMoeVisionModel,
)

HF_DIR = os.environ.get("QWEN36_HF_DIR")
if not HF_DIR:
    sys.exit("set QWEN36_HF_DIR to the Qwen3.6-35B-A3B HF checkpoint directory")
HF_CONFIG_PATH = os.path.join(HF_DIR, "config.json")
HF_INDEX_PATH = os.path.join(HF_DIR, "model.safetensors.index.json")
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IMAGE_PATH = os.path.join(_REPO_ROOT, "workloads", "prompts", "mathv-1327.jpg")
OUT_DIR = os.path.join(_REPO_ROOT, "workloads", "scripts")

VISUAL_PREFIX = "model.visual."  # confirmed against model.safetensors.index.json


def load_vision_config() -> Qwen3VLMoeVisionConfig:
    with open(HF_CONFIG_PATH) as f:
        full_config = json.load(f)
    vision_config = full_config["vision_config"]
    print(f"vision_config from checkpoint: {vision_config}")
    return Qwen3VLMoeVisionConfig(**vision_config)


def load_vision_weights() -> dict:
    """Load ONLY `model.visual.*` tensors from the sharded safetensors
    checkpoint, using the index to find which shard(s) hold them (do not
    load the full ~70GB checkpoint)."""
    with open(HF_INDEX_PATH) as f:
        weight_map = json.load(f)["weight_map"]

    visual_keys = [k for k in weight_map if k.startswith(VISUAL_PREFIX)]
    assert visual_keys, f"no keys with prefix {VISUAL_PREFIX!r} found in index"
    shards_needed = sorted(set(weight_map[k] for k in visual_keys))
    print(f"found {len(visual_keys)} vision-tower tensors across shards: {shards_needed}")

    state_dict = {}
    for shard in shards_needed:
        shard_path = os.path.join(HF_DIR, shard)
        with safe_open(shard_path, framework="pt") as f:
            for key in visual_keys:
                if weight_map[key] != shard:
                    continue
                # Strip the "model.visual." prefix -> Qwen3VLMoeVisionModel's
                # own state_dict namespace (e.g. "patch_embed.proj.weight").
                stripped_key = key[len(VISUAL_PREFIX):]
                state_dict[stripped_key] = f.get_tensor(key).to(torch.float32)
    return state_dict


def build_vision_model() -> Qwen3VLMoeVisionModel:
    config = load_vision_config()
    model = Qwen3VLMoeVisionModel(config)
    model.eval()

    state_dict = load_vision_weights()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # deepstack_merger_list is unused (deepstack_visual_indexes=[]) and has
    # no corresponding checkpoint weights -- expected to be "missing".
    non_deepstack_missing = [k for k in missing if not k.startswith("deepstack_merger_list.")]
    assert not non_deepstack_missing, f"unexpected missing keys: {non_deepstack_missing}"
    assert not unexpected, f"unexpected keys in checkpoint not used by model: {unexpected}"
    print(
        f"load_state_dict: {len(missing)} missing (all deepstack_merger_list, expected "
        f"since deepstack_visual_indexes=[]), {len(unexpected)} unexpected"
    )
    return model


def preprocess_real_image():
    processor = Qwen2VLImageProcessorPil(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=65536,
        max_pixels=16777216,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    image = Image.open(IMAGE_PATH)
    result = processor.preprocess([image], return_tensors="pt")
    pixel_values = result["pixel_values"].to(torch.float32)
    image_grid_thw = result["image_grid_thw"]
    return pixel_values, image_grid_thw


def run_forward_with_hooks(model: Qwen3VLMoeVisionModel, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
    """Run the model's real forward(), capturing intermediates via forward
    hooks on patch_embed / blocks[0] / blocks[26] / merger, staying faithful
    to the real reference implementation (no logic reimplemented)."""
    captured = {}

    def make_hook(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach().clone()
        return hook

    handles = [
        model.patch_embed.register_forward_hook(make_hook("patch_embed_out")),
        model.blocks[0].register_forward_hook(make_hook("block0_out")),
        model.blocks[26].register_forward_hook(make_hook("block26_out")),
        model.merger.register_forward_hook(make_hook("merger_out")),
    ]

    # `hidden_states + pos_embeds` (post pos-embed-add) is a bare tensor op,
    # not a submodule call, so hook pos_embed's Embedding lookup (used inside
    # fast_pos_embed_interpolate) is not enough to capture the *sum*. Hook
    # the first block's input instead: blocks[0]'s forward input IS
    # `hidden_states` after the pos-embed add (see forward():751-807 --
    # `hidden_states = hidden_states + pos_embeds` happens before the block
    # loop, and blocks[0] is called with that exact tensor as its first
    # positional arg).
    def pre_hook(_module, inputs):
        captured["pos_embed_add_out"] = inputs[0].detach().clone()

    handles.append(model.blocks[0].register_forward_pre_hook(pre_hook))

    with torch.no_grad():
        output = model(hidden_states=pixel_values, grid_thw=grid_thw)

    for h in handles:
        h.remove()

    return output, captured


def save_npy(path: str, tensor: torch.Tensor) -> tuple:
    arr = tensor.detach().cpu().to(torch.float32).numpy()
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    np.save(path, arr)
    return arr.shape, arr.dtype


def main() -> None:
    model = build_vision_model()

    written = []

    # ---- Real image fixture: mathv-1327.jpg ----
    pixel_values, image_grid_thw = preprocess_real_image()
    print(f"mathv-1327.jpg: image_grid_thw={image_grid_thw.tolist()}, pixel_values.shape={tuple(pixel_values.shape)}")
    grid_t, grid_h, grid_w = image_grid_thw[0].tolist()
    p_expected = grid_t * grid_h * grid_w
    assert p_expected == 624, f"expected P=624 for mathv-1327.jpg, got {p_expected}"
    assert pixel_values.shape == (624, 1536), f"unexpected pixel_values shape {tuple(pixel_values.shape)}"
    print(f"confirmed P={p_expected} for mathv-1327.jpg")

    _, captured = run_forward_with_hooks(model, pixel_values, image_grid_thw)

    for name, fname in [
        ("patch_embed_out", "mathv-1327.vit_patch_embed.npy"),
        ("pos_embed_add_out", "mathv-1327.vit_pos_embed_add.npy"),
        ("block0_out", "mathv-1327.vit_block0_out.npy"),
        ("block26_out", "mathv-1327.vit_block26_out.npy"),
        ("merger_out", "mathv-1327.vit_merged_out.npy"),
    ]:
        out_path = f"{OUT_DIR}/{fname}"
        shape, dtype = save_npy(out_path, captured[name])
        written.append((fname, shape, dtype))

    # ---- Synthetic fixture: grid_thw=[1,4,4] (P=16) ----
    torch.manual_seed(0)
    synthetic_pixel_values = torch.randn(16, 1536, dtype=torch.float32)
    synthetic_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long)

    with torch.no_grad():
        synthetic_output = model(hidden_states=synthetic_pixel_values, grid_thw=synthetic_grid_thw)
    synthetic_merged = synthetic_output.pooler_output

    fname = "vit-synthetic-grid144.pixel_values.npy"
    out_path = f"{OUT_DIR}/{fname}"
    shape, dtype = save_npy(out_path, synthetic_pixel_values)
    written.append((fname, shape, dtype))

    fname = "vit-synthetic-grid144.vit_merged_out.npy"
    out_path = f"{OUT_DIR}/{fname}"
    shape, dtype = save_npy(out_path, synthetic_merged)
    written.append((fname, shape, dtype))

    print()
    print("=== Summary: files written ===")
    for fname, shape, dtype in written:
        print(f"  {OUT_DIR}/{fname}: shape={shape}, dtype={dtype}")


if __name__ == "__main__":
    main()
