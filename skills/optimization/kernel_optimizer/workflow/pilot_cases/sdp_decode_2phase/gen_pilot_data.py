# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate real .bin buffers for the sdp_decode_2phase pilot Input Contract,
and measure the baseline's real latency on this box (functional-correctness
pilot only -- perf here is diagnostic, not a target).

Run via: launch_pytorch_xpu.bat gen_pilot_data.py
        (or: <MINIFORGE_ROOT>\\envs\\pytorch-xpu\\python.exe gen_pilot_data.py
         with the oneAPI DLL dirs on PATH, same as the launcher does)
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_sdp_decode  # noqa: E402

B = 1
SQ = 1
HQ = 16
HKV = 2
D = 256
CONTEXT_LEN = 65536
PAGE_SIZE = 64
NUM_PHYSICAL_PAGES = CONTEXT_LEN // PAGE_SIZE  # 1024
MAX_PAGES = NUM_PHYSICAL_PAGES

BUF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

device = "xpu"
torch.manual_seed(0)

# --- Build all buffers on CPU first, then move to XPU for the timed run. ---

q = torch.randn(B, SQ, HQ, D, dtype=torch.float32).to(torch.bfloat16)
k_cache = torch.randn(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D, dtype=torch.float32).to(torch.bfloat16)
v_cache = torch.randn(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D, dtype=torch.float32).to(torch.bfloat16)

# Genuine non-contiguous logical->physical page mapping -- a correct
# implementation must honor block_table's indirection, not just reshape
# contiguously.
block_table = torch.randperm(NUM_PHYSICAL_PAGES, dtype=torch.int32).unsqueeze(0)  # [B, MAX_PAGES]
seq_lens = torch.tensor([CONTEXT_LEN], dtype=torch.int32)

# --- Move everything to XPU and run/time the reference. ---
q_x = q.to(device)
k_cache_x = k_cache.to(device)
v_cache_x = v_cache.to(device)
block_table_x = block_table.to(device)
seq_lens_x = seq_lens.to(device)

output = baseline_sdp_decode.run(
    q_x, k_cache_x, v_cache_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
)
torch.xpu.synchronize()
assert not torch.isnan(output.float()).any(), "output contains NaN"
assert not torch.isinf(output.float()).any(), "output contains Inf"
print(f"output stats: mean={output.float().mean().item():.6f}, std={output.float().std().item():.6f}")

# This baseline gathers + GQA-expands a ~134MB paged K/V set per eager-PyTorch
# call -- far heavier per-call than rmsnorm's two fused elementwise launches,
# so a much smaller warmup/iters than 20/800 keeps this script's wall time
# bounded. 5/20 is this pilot's DOCUMENTED baseline-only convention
# (reproduce_baseline.py reuses it verbatim; benchmark_agent still computes +
# exposes the canonical roofline-weighted count for downstream ULTs).
WARMUP = 5
ITERS = 20
for _ in range(WARMUP):
    _ = baseline_sdp_decode.run(
        q_x, k_cache_x, v_cache_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
    )
torch.xpu.synchronize()

start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    _ = baseline_sdp_decode.run(
        q_x, k_cache_x, v_cache_x, block_table_x, seq_lens_x, page_size=PAGE_SIZE,
    )
end.record()
torch.xpu.synchronize()
latency_ms = start.elapsed_time(end) / ITERS

buffers = {
    "q": q,
    "k_cache": k_cache,
    "v_cache": v_cache,
    "block_table": block_table,
    "seq_lens": seq_lens,
    "output": output.cpu(),
}
dtype_map = {}
shape_map = {}
for name, t in buffers.items():
    np_t = t.cpu()
    if np_t.dtype == torch.bfloat16:
        # numpy has no bfloat16 -- store as raw uint16 bit pattern (dtype
        # recorded as 'bfloat16' in the contract; readers must bit-cast back).
        np_t = np_t.view(torch.uint16)
        dtype_map[name] = "bfloat16"
    else:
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
    "total_bytes": sum(
        t.numel() * (2 if t.dtype == torch.bfloat16 else t.element_size())
        for t in buffers.values()
    ),
}
print(json.dumps(result, indent=2))
with open(os.path.join(BUF_DIR, "..", "baseline_measurement.json"), "w") as f:
    json.dump(result, f, indent=2)
