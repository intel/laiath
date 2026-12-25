# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate real .bin buffers for the RMSNorm pilot Input Contract, and
measure the baseline's real latency/bandwidth on this box (expected ~20-30
GB/s vs this box's ~105 GB/s peak, per the plan's bandwidth-bound-op pick).

Run via: launch_pytorch_xpu.bat gen_pilot_data.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_rmsnorm  # noqa: E402

BATCH = 4096
HIDDEN = 8192
DTYPE = torch.float16
BUF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

device = "xpu"
torch.manual_seed(0)
hidden_states = torch.randn(BATCH, HIDDEN, dtype=DTYPE, device=device)
weight = torch.randn(HIDDEN, dtype=DTYPE, device=device)

output = baseline_rmsnorm.run(hidden_states, weight)
torch.xpu.synchronize()

# warmup=20, iters=800 -- the workflow's fixed timing convention.
WARMUP = 20
ITERS = 800
for _ in range(WARMUP):
    _ = baseline_rmsnorm.run(hidden_states, weight)
torch.xpu.synchronize()

start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    _ = baseline_rmsnorm.run(hidden_states, weight)
end.record()
torch.xpu.synchronize()
latency_ms = start.elapsed_time(end) / ITERS

bytes_moved = (BATCH * HIDDEN * 2) * 2 + HIDDEN * 2  # read hidden + write output (+weight, negligible)
bandwidth_gbps = (bytes_moved / (latency_ms / 1000)) / 1e9

hidden_states.cpu().numpy().tofile(os.path.join(BUF_DIR, "hidden_states.bin"))
weight.cpu().numpy().tofile(os.path.join(BUF_DIR, "weight.bin"))
output.cpu().numpy().tofile(os.path.join(BUF_DIR, "output.bin"))

result = {
    "shape": [BATCH, HIDDEN],
    "dtype": "float16",
    "latency_ms": latency_ms,
    "bandwidth_gbps": bandwidth_gbps,
    "warmup": WARMUP,
    "iters": ITERS,
}
print(json.dumps(result, indent=2))
with open(os.path.join(BUF_DIR, "..", "baseline_measurement.json"), "w") as f:
    json.dump(result, f, indent=2)
