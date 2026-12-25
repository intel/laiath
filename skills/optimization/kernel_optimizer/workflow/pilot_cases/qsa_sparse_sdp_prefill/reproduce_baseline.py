# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""benchmark_agent harness: reproduce the qsa_sparse_sdp_prefill baseline
(eager gather + softmax attention over per-query random 4-token block
selections, QSA shape: 24q/2kv GQA, head_dim=256, bf16, KV 128K unpaged,
Q-chunk 4096) via PyTorch-XPU, timed with torch.xpu.Event.

DOCUMENTED TIMING CONVENTION (baseline-only): warmup=3, iterations=10.
Each call gathers ~16 GB of K/V through eager indexing, so the canonical
roofline-weighted count would take minutes wall-clock. benchmark_agent still
computes + exposes the canonical roofline-weighted count
(timing_convention.json) for every downstream ULT; the two are independent
by design (see benchmark_agent.md "Timing convention").

Run via: launch_pytorch_xpu.bat reproduce_baseline.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_qsa_sparse_sdp import run as baseline_run  # noqa: E402

_PILOT_DIR = os.path.dirname(os.path.abspath(__file__))
BUF_DIR = os.path.join(_PILOT_DIR, "buffers")

SMOKE = os.environ.get("SMOKE", "0") == "1"
SQ = 8 if SMOKE else 4096
SKV = 8192 if SMOKE else 131072
HQ, HKV, D, NB, BLOCK = 24, 2, 256, 512, 4
WARMUP, ITERS = (2, 5) if SMOKE else (3, 10)


def load(name, dtype, shape):
    arr = np.fromfile(os.path.join(BUF_DIR, f"{name}.bin"), dtype=dtype)
    assert arr.size == int(np.prod(shape)), f"{name}: {arr.size} != {shape}"
    return torch.from_numpy(arr.reshape(shape))


def main():
    assert torch.xpu.is_available(), (
        "qsa_sparse_sdp_prefill pilot requires torch.xpu (contract-declared "
        "Xe2 device). Refusing to fall back to CPU."
    )
    device = "xpu"
    q = load("q", np.uint16, (SQ, HQ, D)).view(torch.bfloat16).to(device)
    k = load("k", np.uint16, (SKV, HKV, D)).view(torch.bfloat16).to(device)
    v = load("v", np.uint16, (SKV, HKV, D)).view(torch.bfloat16).to(device)
    idx = load("block_indices", np.int32, (SQ, NB)).to(device)

    with torch.no_grad():
        out = baseline_run(q, k, v, idx, block_size=BLOCK)
    torch.xpu.synchronize()

    ref = np.fromfile(os.path.join(BUF_DIR, "output.bin"), dtype=np.uint16).reshape(SQ, HQ, D)
    ref_t = torch.from_numpy(ref).view(torch.bfloat16).float()
    rel = (out.float().cpu() - ref_t).abs() / (ref_t.abs() + 1e-6)
    print(f"max_rel_err vs frozen reference: {rel.max().item():.6f}")

    ev = [torch.xpu.Event(enable_timing=True) for _ in range(2)]
    times_ms = []
    with torch.no_grad():
        for _ in range(WARMUP):
            baseline_run(q, k, v, idx, block_size=BLOCK)
        torch.xpu.synchronize()
        for _ in range(ITERS):
            ev[0].record()
            baseline_run(q, k, v, idx, block_size=BLOCK)
            ev[1].record()
            torch.xpu.synchronize()
            times_ms.append(ev[0].elapsed_time(ev[1]))

    result = {
        "kernel": "qsa_sparse_sdp_chunk_prefill",
        "baseline": "eager_pytorch_gather_softmax",
        "device": torch.xpu.get_device_name(0),
        "warmup": WARMUP, "iters": ITERS,
        "latency_ms": float(np.median(times_ms)),
        "max_rel_err": float(rel.max().item()),
    }
    print(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
