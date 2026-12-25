# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Ground-truth oracle for Rust `vision_preprocess.rs` verification (Phase 1d
of the vision-enablement plan).

Runs the actual HuggingFace transformers PIL-backend Qwen2VL image processor
(`Qwen2VLImageProcessorPil`) on `workloads/prompts/mathv-1327.jpg` and dumps
`pixel_values` (flattened, row-major, float32) to a raw binary fixture file
for the Rust integration test to diff against.

Uses the PIL backend (not the torchvision-backed `Qwen2VLImageProcessor`)
because local environments may lack torchvision, and the two backends are
numerically identical per the plan's research (image_processing_pil_qwen2_vl.py
docstring / re-confirmed algorithm).

Run with a Python environment that has both `transformers` and `PIL`
importable, e.g.:

    PYTHONPATH=<dir-with-just-PIL> \
      python \
      workloads/scripts/vision_preprocess_oracle.py
"""

import os

import numpy as np
from PIL import Image

from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)

_WORKLOADS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE_PATH = os.path.join(_WORKLOADS, "prompts", "mathv-1327.jpg")
OUT_BIN_PATH = os.path.join(_WORKLOADS, "scripts", "mathv-1327.pixel_values.f32.bin")


def main() -> None:
    processor = Qwen2VLImageProcessorPil(
        patch_size=16,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=65536,
        max_pixels=16777216,
        # Real checkpoint's preprocessor_config.json (Qwen3.6-35B-A3B) uses
        # image_mean/image_std = [0.5, 0.5, 0.5], NOT the class's
        # OPENAI_CLIP_MEAN/STD default that applies when these are omitted.
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )

    image = Image.open(IMAGE_PATH)
    print(f"input image size (PIL, width x height): {image.size}")

    result = processor.preprocess([image], return_tensors="np")

    pixel_values = np.asarray(result["pixel_values"], dtype=np.float32)
    image_grid_thw = np.asarray(result["image_grid_thw"])

    flat = pixel_values.reshape(-1)
    flat.tofile(OUT_BIN_PATH)

    print(f"image_grid_thw: {image_grid_thw.tolist()}")
    print(f"pixel_values shape: {pixel_values.shape}")
    print(f"flattened element count: {flat.size}")
    print(f"first 10 values: {flat[:10].tolist()}")
    print(f"last 10 values: {flat[-10:].tolist()}")
    print(f"dumped to: {OUT_BIN_PATH}")


if __name__ == "__main__":
    main()
