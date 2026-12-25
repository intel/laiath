# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""benchmark_agent harness: reproduce the Q4K-SOA BF16 GEMM baseline
(M=4096, N=17408, K=5120) via PyTorch-XPU, timed with torch.xpu.Event.
Self-sufficient DLL setup (oneAPI runtime dirs via add_dll_directory), so it
works under launch_pytorch_xpu.bat or any python with the DLLs available.

Tolerance: max_rel_err 0.01 (user-selected; BF16 output, fp32 accumulation,
ULP-level diffs ~0.4% max). Reference output.bin is BF16, produced by
gen_pilot_data.py from this same run().
"""
import json
import os
import sys

_oneapi = os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI")

def _oneapi_bin_dirs():
    cands = []
    comp = os.path.join(_oneapi, "compiler")
    if os.path.isdir(comp):
        for v in sorted(os.listdir(comp), reverse=True):
            cands.append(os.path.join(comp, v, "bin"))
    cands.append(os.path.join(_oneapi, "latest", "bin"))
    return cands

for _d in _oneapi_bin_dirs():
    if os.path.isdir(_d) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_d)

import numpy as np
import torch

_PILOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PILOT_DIR)
from baseline_gemm_q4k import run as baseline_run

BUF_DIR = os.path.join(_PILOT_DIR, "buffers")

M, N, K = 4096, 17408, 5120
BPR = K // 256

result = {
    "reproduced": False,
    "baseline_kind": "reference_impl",
    "functional": {"ran": False, "output_matches_buffers": False},
    "perf": {"latency_ms": None, "roofline_pct": 0.0},
    "captured_buffers": {
        "input_bins": [
            {"name": "input", "path": os.path.join(BUF_DIR, "input.bin")},
            {"name": "qs", "path": os.path.join(BUF_DIR, "qs.bin")},
            {"name": "scales", "path": os.path.join(BUF_DIR, "scales.bin")},
            {"name": "d", "path": os.path.join(BUF_DIR, "d.bin")},
            {"name": "dmin", "path": os.path.join(BUF_DIR, "dmin.bin")},
        ],
        "output_bins": [
            {"name": "output", "path": os.path.join(BUF_DIR, "output.bin")},
        ],
    },
    "description": "",
    "error": None,
}

try:
    input_np = np.fromfile(os.path.join(BUF_DIR, "input.bin"), dtype=np.uint16).reshape(M, K)
    qs_np = np.fromfile(os.path.join(BUF_DIR, "qs.bin"), dtype=np.uint8).reshape(N, BPR, 128)
    scales_np = np.fromfile(os.path.join(BUF_DIR, "scales.bin"), dtype=np.uint8).reshape(N, BPR, 12)
    d_np = np.fromfile(os.path.join(BUF_DIR, "d.bin"), dtype=np.float16).reshape(N, BPR)
    dmin_np = np.fromfile(os.path.join(BUF_DIR, "dmin.bin"), dtype=np.float16).reshape(N, BPR)
    output_np = np.fromfile(os.path.join(BUF_DIR, "output.bin"), dtype=np.uint16).reshape(M, N)

    device = "xpu"
    input_bf16 = torch.from_numpy(input_np.copy()).view(torch.bfloat16).to(device)
    qs_t = torch.from_numpy(qs_np.copy()).to(device)
    scales_t = torch.from_numpy(scales_np.copy()).to(device)
    d_t = torch.from_numpy(d_np.copy()).to(device)
    dmin_t = torch.from_numpy(dmin_np.copy()).to(device)

    out = baseline_run(input_bf16, qs_t, scales_t, d_t, dmin_t)
    torch.xpu.synchronize()
    result["functional"]["ran"] = True

    out_cpu = out.detach().float().cpu().numpy()
    # bf16 bits -> fp32 via bit reinterpretation (bf16 is not np.float16)
    expected_f32 = (output_np.astype(np.uint32) << 16).view(np.float32)
    denom = np.maximum(np.abs(expected_f32), 1e-4)  # harness rel-err floor
    max_rel_err = float(np.max(np.abs(out_cpu - expected_f32) / denom))
    tol = 0.01
    matches = max_rel_err <= tol
    result["functional"]["output_matches_buffers"] = bool(matches)
    result["max_rel_err"] = max_rel_err

    warmup = 20
    iters = 800
    for _ in range(warmup):
        _ = baseline_run(input_bf16, qs_t, scales_t, d_t, dmin_t)
    torch.xpu.synchronize()

    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = baseline_run(input_bf16, qs_t, scales_t, d_t, dmin_t)
    end.record()
    torch.xpu.synchronize()
    elapsed_ms = start.elapsed_time(end) / iters

    result["perf"]["latency_ms"] = elapsed_ms

    total_flops = 2.0 * M * N * K
    tflops = total_flops / (elapsed_ms / 1000.0) / 1e12
    result["perf"]["tflops"] = tflops
    # XMX roofline on B390 (Xe3-PTL 12XE): ~50.4 TFLOPS bf16 @ 2100 MHz lock.
    result["perf"]["roofline_pct"] = tflops / 50.4 * 100.0

    result["reproduced"] = True

except Exception as e:
    import traceback
    result["error"] = "".join(traceback.format_exception(type(e), e, e.__traceback__))

print("RESULT_JSON_START")
print(json.dumps(result))
print("RESULT_JSON_END")
