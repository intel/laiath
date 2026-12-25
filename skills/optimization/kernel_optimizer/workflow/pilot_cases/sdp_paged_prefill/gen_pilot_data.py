# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate real .bin buffers for the sdp_paged_prefill pilot Input Contract,
and measure the baseline's real latency on this box (functional-correctness
pilot only -- perf here is diagnostic, not a target, per the plan).

Run via: launch_pytorch_xpu.bat ai_kernel gen_pilot_data.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_sdp_paged_prefill  # noqa: E402

B = 1
SQ = 32768
HQ = 32
HKV = 8
D = 128
CONTEXT_LEN = 32768
PAGE_SIZE = 64
NUM_PHYSICAL_PAGES = CONTEXT_LEN // PAGE_SIZE  # 512
MAX_PAGES = NUM_PHYSICAL_PAGES

BUF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

device = "xpu"
torch.manual_seed(0)

# --- Build all buffers on CPU first (cheap to reason about), then move to
# XPU for the timed run. ---

q = torch.randn(B, SQ, HQ, D, dtype=torch.float16)
k = torch.randn(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D, dtype=torch.float16)
v = torch.randn(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D, dtype=torch.float16)

# Genuine non-contiguous logical->physical page mapping -- a correct
# implementation must honor block_table's indirection, not just reshape
# contiguously.
block_table = torch.randperm(NUM_PHYSICAL_PAGES, dtype=torch.int32).unsqueeze(0)  # [B, MAX_PAGES]
seq_lens = torch.tensor([CONTEXT_LEN], dtype=torch.int32)

# --- Move everything to XPU and run/time the reference. ---
q_x = q.to(device)
k_x = k.to(device)
v_x = v.to(device)
block_table_x = block_table.to(device)
seq_lens_x = seq_lens.to(device)

output = baseline_sdp_paged_prefill.run(
    q_x, k_x, v_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
)
torch.xpu.synchronize()
assert not torch.isnan(output.float()).any(), "output contains NaN"
assert not torch.isinf(output.float()).any(), "output contains Inf"
print(f"output stats: mean={output.float().mean().item():.6f}, std={output.float().std().item():.6f}")

# This baseline runs ~0.4 s per eager-PyTorch call (64 chunked fp32
# QK^T/PV+softmax passes over a 32K-long context) -- a much smaller
# warmup/iters than rmsnorm's 20/800 keeps this script's wall time bounded,
# same reasoning as the tq_sdp_decode pilot (which also documented why a
# heavy eager baseline cannot use the 20/500-1000 convention).
WARMUP = 5
ITERS = 20
for _ in range(WARMUP):
    _ = baseline_sdp_paged_prefill.run(
        q_x, k_x, v_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
    )
torch.xpu.synchronize()

start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    _ = baseline_sdp_paged_prefill.run(
        q_x, k_x, v_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
    )
end.record()
torch.xpu.synchronize()
latency_ms = start.elapsed_time(end) / ITERS
print(f"baseline latency: {latency_ms:.3f} ms per call (warmup={WARMUP}, iters={ITERS})")

buffers = {
    "q": q, "k": k, "v": v,
    "block_table": block_table, "seq_lens": seq_lens,
    "output": output.cpu(),
}
dtype_map = {}
shape_map = {}
for name, t in buffers.items():
    np_t = t.cpu()
    dtype_map[name] = str(np_t.numpy().dtype)
    shape_map[name] = list(t.shape)
    np_t.numpy().tofile(os.path.join(BUF_DIR, f"{name}.bin"))

result = {
    "shapes": shape_map,
    "dtypes": dtype_map,
    "latency_ms": latency_ms,
    "warmup": WARMUP,
    "iters": ITERS,
    "context_len": CONTEXT_LEN,
    "page_size": PAGE_SIZE,
    "n_q_heads": HQ,
    "n_kv_heads": HKV,
    "head_dim": D,
    "seq_q": SQ,
}
print(json.dumps(result, indent=2))
with open(os.path.join(BUF_DIR, "..", "baseline_measurement.json"), "w") as f:
    json.dump(result, f, indent=2)
