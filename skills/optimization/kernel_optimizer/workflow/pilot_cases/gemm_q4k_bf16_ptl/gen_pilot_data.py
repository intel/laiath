# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate .bin buffers for the Q4K-SOA BF16 GEMM pilot Input Contract and
measure the baseline's real latency on this box.

Shape: M=4096, N=17408, K=5120 (Qwen3-32B-style MLP up-projection: hidden
5120 -> intermediate 17408; M = 4096 batched tokens). Weight is Q4_K
super-block quantized (SOA buffers), K-contiguous per row; input also
K-contiguous. Output is BF16 [M, N].

Run via: launch_pytorch_xpu.bat gen_pilot_data.py
"""
import json
import os
import sys

import torch

_PILOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PILOT_DIR)
import baseline_gemm_q4k  # noqa: E402

M, N, K = 4096, 17408, 5120
BPR = K // 256  # 20 super-blocks per row
BUF_DIR = os.path.join(_PILOT_DIR, "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

device = "xpu"
torch.manual_seed(0)

# --- random inputs (same ranges as the validated q4k pilot) ---
input_bf16 = torch.rand(M, K, dtype=torch.bfloat16, device=device) * 2.0 - 1.0
d = torch.rand(N, BPR, dtype=torch.float16, device=device) * 1.95 + 0.05   # block scale in [0.05, 2.0)
dmin = torch.rand(N, BPR, dtype=torch.float16, device=device) - 0.5        # block min  in [-0.5, 0.5)
scales = torch.randint(0, 256, (N, BPR, 12), dtype=torch.uint8, device=device)
qs = torch.randint(0, 256, (N, BPR, 128), dtype=torch.uint8, device=device)

# --- reference output (full op: dequant + matmul, once) ---
output = baseline_gemm_q4k.run(input_bf16, qs, scales, d, dmin)
torch.xpu.synchronize()

# --- baseline timing (informational only; benchmark_agent re-measures with
# --- its own canonical roofline-weighted count) ---
WARMUP, ITERS = 20, 200
for _ in range(WARMUP):
    _ = baseline_gemm_q4k.run(input_bf16, qs, scales, d, dmin)
torch.xpu.synchronize()
start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    _ = baseline_gemm_q4k.run(input_bf16, qs, scales, d, dmin)
end.record()
torch.xpu.synchronize()
latency_ms = start.elapsed_time(end) / ITERS

total_flops = 2.0 * M * N * K
tflops = total_flops / (latency_ms / 1000.0) / 1e12
# XMX roofline on B390 (Xe3-PTL 12XE): ~50.4 TFLOPS bf16 @ 2100 MHz lock.
roofline_pct = tflops / 50.4 * 100.0

# --- write bins (raw little-endian) ---
def write(name, arr):
    if arr.dtype == torch.bfloat16:
        arr = arr.view(torch.uint16)  # raw bf16 bits; numpy has no bf16
    arr = arr.cpu().numpy()
    arr.tofile(os.path.join(BUF_DIR, name))
    return arr.size * arr.itemsize

bytes_written = {
    "input.bin": write("input.bin", input_bf16),
    "qs.bin": write("qs.bin", qs),
    "scales.bin": write("scales.bin", scales),
    "d.bin": write("d.bin", d),
    "dmin.bin": write("dmin.bin", dmin),
    "output.bin": write("output.bin", output),
}
for name, nb in bytes_written.items():
    print(f"{name:14s} {nb/1e6:8.2f} MB")

result = {
    "shape": {"m": M, "n": N, "k": K},
    "output_dtype": "bfloat16",
    "latency_ms": latency_ms,
    "tflops": tflops,
    "roofline_pct_vs_50_4": roofline_pct,
    "warmup": WARMUP,
    "iters": ITERS,
}
print(json.dumps(result, indent=2))
with open(os.path.join(_PILOT_DIR, "baseline_measurement.json"), "w") as f:
    json.dump(result, f, indent=2)
print("done ->", BUF_DIR)
