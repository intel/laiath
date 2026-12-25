# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""benchmark_agent harness: reproduce the TQ-SDP decode baseline
(K3V4-quantized, FWHT-rotated, paged-KV, MTP q=3, GQA 16:2, head_dim=256,
context_len=65536) via PyTorch-XPU, timed with torch.xpu.Event,
warmup=5, iterations=20 (see gen_pilot_data.py for why this kernel uses a
much smaller warmup/iters than rmsnorm's 20/800 -- it gathers/unpacks/
dequantizes a ~30MB paged buffer set per eager-PyTorch call).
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
from baseline_tq_sdp import run as baseline_run

BUF_DIR = os.path.join(_PILOT_DIR, "buffers")

B, SQ, HQ, HKV, D = 1, 3, 16, 2, 256
CONTEXT_LEN, PAGE_SIZE = 65536, 256
NUM_PHYSICAL_PAGES = CONTEXT_LEN // PAGE_SIZE  # 256
N_BYTES_K = (D * 3 + 7) // 8  # 96
N_BYTES_V = (D * 4 + 7) // 8  # 128

SHAPES = {
    "q": (B, SQ, HQ, D),
    "k_packed": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, N_BYTES_K),
    "v_packed": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, N_BYTES_V),
    "k_scale": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV),
    "v_scale": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV),
    "v_zero": (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV),
    "key_centroids": (HKV, 8),
    "block_table": (B, NUM_PHYSICAL_PAGES),
    "seq_lens": (B,),
    "k_new": (B, SQ, HKV, D),
    "v_new": (B, SQ, HKV, D),
    "output": (B, SQ, HQ, D),
}
BF16_BUFFERS = {"q", "k_new", "v_new", "output"}


def load_buf(name, np_dtype):
    path = os.path.join(BUF_DIR, f"{name}.bin")
    shape = SHAPES[name]
    if name in BF16_BUFFERS:
        # numpy has no bfloat16 -- gen_pilot_data.py wrote the raw uint16 bit
        # pattern; bit-cast back via a uint16 torch tensor's .view(bfloat16).
        raw = np.fromfile(path, dtype=np.uint16).reshape(shape)
        t = torch.from_numpy(raw.copy()).view(torch.bfloat16)
    else:
        raw = np.fromfile(path, dtype=np_dtype).reshape(shape)
        t = torch.from_numpy(raw.copy())
    return t


result = {
    "reproduced": False,
    "baseline_kind": "reference_impl",
    "functional": {"ran": False, "output_matches_buffers": False},
    "perf": {"latency_ms": None, "roofline_pct": 0.0},
    "captured_buffers": {
        "input_bins": [
            {"name": n, "path": os.path.join(BUF_DIR, f"{n}.bin")}
            for n in ["q", "k_packed", "v_packed", "k_scale", "v_scale", "v_zero",
                      "key_centroids", "block_table", "seq_lens", "k_new", "v_new"]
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
    q = load_buf("q", None).to(device)
    k_packed = load_buf("k_packed", np.uint8).to(device)
    v_packed = load_buf("v_packed", np.uint8).to(device)
    k_scale = load_buf("k_scale", np.float16).to(device)
    v_scale = load_buf("v_scale", np.float16).to(device)
    v_zero = load_buf("v_zero", np.float16).to(device)
    key_centroids = load_buf("key_centroids", np.float32).to(device)
    block_table = load_buf("block_table", np.int32).to(device)
    seq_lens = load_buf("seq_lens", np.int32).to(device)
    k_new = load_buf("k_new", None).to(device)
    v_new = load_buf("v_new", None).to(device)
    expected_output = load_buf("output", None)  # keep on CPU for comparison

    def call():
        return baseline_run(
            q, k_packed, v_packed, k_scale, v_scale, v_zero,
            key_centroids, block_table, seq_lens, k_new, v_new,
            page_size=PAGE_SIZE,
        )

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

    # Roofline (diagnostic only): total bytes moved = sum of all packed/quantized
    # input buffers (true physical byte sizes, not decompressed bf16 sizes) + output.
    bytes_moved = (
        q.numel() * 2
        + k_packed.numel() * 1
        + v_packed.numel() * 1
        + k_scale.numel() * 2
        + v_scale.numel() * 2
        + v_zero.numel() * 2
        + key_centroids.numel() * 4
        + block_table.numel() * 4
        + seq_lens.numel() * 4
        + k_new.numel() * 2
        + v_new.numel() * 2
        + out.numel() * 2
    )
    achieved_gbps = bytes_moved / (elapsed_ms / 1000) / 1e9
    peak_gbps = 104.0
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
