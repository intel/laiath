# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Generate random Q4_K GEMV input bins for the golden ULT (same shapes as
# the q4k_matvec_opt_2 case: nrows=6144, ncols=5120, m=8).
# d/dmin are bf16-scale buffers (2 B/elem), scales/qs are uint8, input bf16.
import numpy as np
import os

BUF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF, exist_ok=True)

rng = np.random.default_rng(42)

def write(name, arr):
    path = os.path.join(BUF, name)
    arr.astype(np.float16 if arr.dtype == np.float16 else arr.dtype).tofile(path)
    print(f"{name:12s} shape={str(arr.shape):20s} dtype={arr.dtype} bytes={os.path.getsize(path)}")

# Q4_K super-blocks: 256 weights per block; ncols=5120 = 20 blocks per row
d     = rng.uniform(0.05, 2.0, (6144, 20)).astype(np.float16)   # block scale (bf16)
dmin  = rng.uniform(-0.5, 0.5, (6144, 20)).astype(np.float16)   # block min   (bf16)
scales = rng.integers(0, 256, (6144, 20, 12), dtype=np.uint8)   # Q4_K scale bytes
qs     = rng.integers(0, 256, (6144, 20, 128), dtype=np.uint8)  # 4-bit packed weights
input_ = rng.uniform(-1.0, 1.0, (8, 5120)).astype(np.float16)   # bf16 activations, m=8

write("d.bin", d)
write("dmin.bin", dmin)
write("scales.bin", scales)
write("qs.bin", qs)
write("input.bin", input_)
print("done ->", BUF)
