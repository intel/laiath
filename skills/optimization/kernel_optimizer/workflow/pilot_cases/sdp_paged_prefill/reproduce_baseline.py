# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""input_reproducer_agent harness: reproduce the sdp_paged_prefill baseline
(paged-KV GQA SDP prefill, causal, page_size=64, GQA 32:8, head_dim=128,
qlen=kvlen=32768) via PyTorch-XPU, timed with torch.xpu.Event,
warmup=5, iterations=20 (see gen_pilot_data.py for why this heavy eager
baseline uses a much smaller warmup/iters than rmsnorm's 20/800 -- each
call is ~2.3 s of chunked fp32 QK^T/PV+softmax work).
"""
import json
import os
import sys

_oneapi = r"C:\Program Files (x86)\Intel\oneAPI"
for _d in [os.path.join(_oneapi, "compiler", "2026.1", "bin"),
           os.path.join(_oneapi, "2026.1", "bin"),
           os.path.join(_oneapi, "mkl", "2026.1", "bin")]:
    if os.path.isdir(_d) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_d)

import numpy as np
import torch

sys.path.insert(0, r"<KO_ROOT>/workflow/pilot_cases/sdp_paged_prefill")
from baseline_sdp_paged_prefill import run as baseline_run

BUF_DIR = r"<KO_ROOT>/workflow/pilot_cases/sdp_paged_prefill/buffers"

B, SQ, HQ, HKV, D = 1, 32768, 32, 8, 128
CONTEXT_LEN, PAGE_SIZE = 32768, 64
NUM_PHYSICAL_PAGES = CONTEXT_LEN // PAGE_SIZE  # 512

SHAPES = {
    "q": (B, SQ, HQ, D),
    "k": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D),
    "v": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D),
    "block_table": (B, NUM_PHYSICAL_PAGES),
    "seq_lens": (B,),
    "output": (B, SQ, HQ, D),
}
NP_DTYPES = {
    "q": np.float16, "k": np.float16, "v": np.float16,
    "block_table": np.int32, "seq_lens": np.int32,
    "output": np.float16,
}


def load_buf(name):
    path = os.path.join(BUF_DIR, f"{name}.bin")
    raw = np.fromfile(path, dtype=NP_DTYPES[name]).reshape(SHAPES[name])
    return torch.from_numpy(raw.copy())


result = {
    "reproduced": False,
    "baseline_kind": "reference_impl",
    "functional": {"ran": False, "output_matches_buffers": False},
    "perf": {"latency_ms": None, "roofline_pct": 0.0},
    "captured_buffers": {
        "input_bins": [
            {"name": n, "path": os.path.join(BUF_DIR, f"{n}.bin")}
            for n in ["q", "k", "v", "block_table", "seq_lens"]
        ],
        "output_bins": [
            {"name": "output", "path": os.path.join(BUF_DIR, "output.bin")},
        ],
    },
    "description": "",
    "error": None,
}

try:
    device = "xpu"
    q = load_buf("q").to(device)
    k = load_buf("k").to(device)
    v = load_buf("v").to(device)
    block_table = load_buf("block_table").to(device)
    seq_lens = load_buf("seq_lens").to(device)
    expected_output = load_buf("output")  # keep on CPU for comparison

    def call():
        return baseline_run(q, k, v, block_table, seq_lens, page_size=PAGE_SIZE)

    # Functional correctness first
    out = call()
    torch.xpu.synchronize()
    result["functional"]["ran"] = True

    out_cpu = out.detach().to(torch.float32).cpu().numpy()
    expected_f32 = expected_output.to(torch.float32).numpy()
    denom = np.maximum(np.abs(expected_f32), 1e-6)
    max_rel_err = float(np.max(np.abs(out_cpu - expected_f32) / denom))
    tol = 0.01
    matches = max_rel_err <= tol
    result["functional"]["output_matches_buffers"] = bool(matches)
    result["max_rel_err"] = max_rel_err

    # Perf: warmup=5, iterations=20 (diagnostic only, not a target -- see module docstring)
    warmup = 5
    iters = 20
    for _ in range(warmup):
        _ = call()
    torch.xpu.synchronize()

    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _ = call()
    end.record()
    torch.xpu.synchronize()
    elapsed_ms = start.elapsed_time(end) / iters

    result["perf"]["latency_ms"] = elapsed_ms

    # Roofline (diagnostic only): true physical bytes of every io buffer.
    bytes_moved = (
        q.numel() * 2 + k.numel() * 2 + v.numel() * 2
        + block_table.numel() * 4 + seq_lens.numel() * 4
        + out.numel() * 2
    )
    achieved_gbps = bytes_moved / (elapsed_ms / 1000) / 1e9
    peak_gbps = 581.0  # B70 measured peak BW (bmg-b70 skill)
    result["perf"]["roofline_pct"] = achieved_gbps / peak_gbps * 100.0
    result["perf"]["achieved_gbps"] = achieved_gbps
    result["perf"]["bytes_moved"] = bytes_moved

    result["reproduced"] = True

except Exception as e:
    import traceback
    result["error"] = "".join(traceback.format_exception(type(e), e, e.__traceback__))

print("RESULT_JSON_START")
print(json.dumps(result))
print("RESULT_JSON_END")
