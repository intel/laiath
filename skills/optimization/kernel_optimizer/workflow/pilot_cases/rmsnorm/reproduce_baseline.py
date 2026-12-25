# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""benchmark_agent harness: reproduce the rmsnorm baseline (fp16, [4096,8192])
via PyTorch-XPU, timed with torch.xpu.Event, warmup=20, iterations=800.
"""
import json
import os
import sys

_oneapi = os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI")  # Linux: set ONEAPI_ROOT=/opt/intel/oneapi; add_dll_directory is a no-op there
# Resolve the installed compiler version at runtime (never hardcode): the
# box may have been upgraded since this pilot was written.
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
from baseline_rmsnorm import run as baseline_run

BUF_DIR = os.path.join(_PILOT_DIR, "buffers")

HS_SHAPE = (4096, 8192)
W_SHAPE = (8192,)
OUT_SHAPE = (4096, 8192)

result = {
    "reproduced": False,
    "baseline_kind": "reference_impl",
    "functional": {"ran": False, "output_matches_buffers": False},
    "perf": {"latency_ms": None, "roofline_pct": 0.0},
    "captured_buffers": {
        "input_bins": [
            {"name": "hidden_states", "path": os.path.join(BUF_DIR, "hidden_states.bin")},
            {"name": "weight", "path": os.path.join(BUF_DIR, "weight.bin")},
        ],
        "output_bins": [
            {"name": "output", "path": os.path.join(BUF_DIR, "output.bin")},
        ],
    },
    "description": "",
    "error": None,
}

try:
    hidden_states_np = np.fromfile(os.path.join(BUF_DIR, "hidden_states.bin"), dtype=np.float16).reshape(HS_SHAPE)
    weight_np = np.fromfile(os.path.join(BUF_DIR, "weight.bin"), dtype=np.float16).reshape(W_SHAPE)
    expected_output_np = np.fromfile(os.path.join(BUF_DIR, "output.bin"), dtype=np.float16).reshape(OUT_SHAPE)

    device = "xpu"
    hidden_states = torch.from_numpy(hidden_states_np.copy()).to(device)
    weight = torch.from_numpy(weight_np.copy()).to(device)

    # Functional correctness first
    out = baseline_run(hidden_states, weight, eps=1e-5)
    torch.xpu.synchronize()
    result["functional"]["ran"] = True

    out_cpu = out.detach().to(torch.float32).cpu().numpy()
    expected_f32 = expected_output_np.astype(np.float32)
    denom = np.maximum(np.abs(expected_f32), 1e-6)
    max_rel_err = float(np.max(np.abs(out_cpu - expected_f32) / denom))
    tol = 0.01
    matches = max_rel_err <= tol
    result["functional"]["output_matches_buffers"] = bool(matches)
    result["max_rel_err"] = max_rel_err

    # Perf: warmup=20, iterations=800
    warmup = 20
    iters = 800
    for _ in range(warmup):
        _ = baseline_run(hidden_states, weight, eps=1e-5)
    torch.xpu.synchronize()

    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = baseline_run(hidden_states, weight, eps=1e-5)
    end.record()
    torch.xpu.synchronize()
    elapsed_ms = start.elapsed_time(end) / iters

    result["perf"]["latency_ms"] = elapsed_ms

    # Roofline: total bytes moved = read hidden_states + read weight (negligible) + write output
    n_rows, n_cols = HS_SHAPE
    bytes_moved = (n_rows * n_cols * 2) * 2 + (n_cols * 2)  # read hs (fp16) + write out (fp16) + weight
    achieved_gbps = bytes_moved / (elapsed_ms / 1000) / 1e9
    peak_gbps = 105.0
    result["perf"]["roofline_pct"] = achieved_gbps / peak_gbps * 100.0
    result["perf"]["achieved_gbps"] = achieved_gbps

    result["reproduced"] = True

except Exception as e:
    import traceback
    result["error"] = "".join(traceback.format_exception(type(e), e, e.__traceback__))

print("RESULT_JSON_START")
print(json.dumps(result))
print("RESULT_JSON_END")
