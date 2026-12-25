# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate real .bin buffers for the qsa_sparse_sdp_prefill pilot Input
Contract, and measure the baseline's real latency on this box.

QSA shape (Qwen3.8-Flash-Next): HQ=24 / HKV=2 (GQA group 12), head_dim=256,
bf16, KV total 128K tokens (NOT paged), Q-chunk = the LAST 4096 tokens of the
context (chunked prefill), every query randomly selects 512 4-token blocks
(= 2048 tokens) subject ONLY to the causal constraint.

Selection construction (pure random, causal-respecting):
  query i (0..SQ-1) has visible prefix length  L_i = SKV - SQ + i + 1.
  Blocks are 4-aligned; block b covers tokens [4b, 4b+3].
  Sample 511 distinct FULLY-VISIBLE blocks (4b+3 <= L_i-1) uniformly, add the
  query's own (possibly partial) block floor(L_i-1 / 4), sort ascending.
  Production QSA sorts/dedups too; rows are NOT guaranteed to have exactly
  512 entries here only if the own-block collides -- it cannot: own block is
  never fully visible, so it is never in the sampled set. Rows are exactly
  NB=512.

Run via: launch_pytorch_xpu.bat gen_pilot_data.py
SMOKE=1 env var shrinks shapes (SQ=8, SKV=8192) for a fast script check.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_qsa_sparse_sdp  # noqa: E402

SMOKE = os.environ.get("SMOKE", "0") == "1"
SQ = 8 if SMOKE else 4096
SKV = 8192 if SMOKE else 131072
HQ, HKV, D = 24, 2, 256
NB = 512           # blocks per query
BLOCK = 4          # tokens per block (QSA pooled-run granularity)
BASE = SKV - SQ    # chunked prefill: chunk = last SQ tokens of SKV

WARMUP, ITERS = (2, 5) if SMOKE else (3, 10)

BUF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

rng = np.random.default_rng(1234)
torch.manual_seed(0)

q = torch.randn(SQ, HQ, D, dtype=torch.float32).to(torch.bfloat16)
k = torch.randn(SKV, HKV, D, dtype=torch.float32).to(torch.bfloat16)
v = torch.randn(SKV, HKV, D, dtype=torch.float32).to(torch.bfloat16)

# --- Random causal selections: [SQ, NB] int32 block-start TOKEN positions ---
# Entries are consumed as token positions (each block = 4 consecutive tokens
# starting there), so the sample space must be the token-start grid
# {0, BLOCK, 2*BLOCK, ...} over the fully visible prefix -- NOT block indices.
nfull_max = SKV // BLOCK
idx = np.zeros((SQ, NB), dtype=np.int32)
for i in range(SQ):
    li = BASE + i + 1                       # visible prefix length
    nfull = (li - BLOCK) // BLOCK + 1       # fully visible block count
    own_tok = ((li - 1) // BLOCK) * BLOCK   # own block's token start
    last_full_tok = (nfull - 1) * BLOCK
    pool = np.concatenate([np.arange(0, own_tok, BLOCK),
                           np.arange(own_tok + BLOCK, last_full_tok + 1, BLOCK)])
    take = rng.choice(pool, size=NB - 1, replace=False)
    row = np.sort(np.concatenate([take, [own_tok]]))
    assert row.shape[0] == NB and row[-1] == own_tok and row[0] >= 0
    idx[i] = row.astype(np.int32)
idx_t = torch.from_numpy(idx)

# bf16 tensors cannot convert to numpy directly -- bit-reinterpret as uint16
# (reproduce_baseline.py / the workflow read them back with the same view).
q.view(torch.uint16).numpy().tofile(os.path.join(BUF_DIR, "q.bin"))
k.view(torch.uint16).numpy().tofile(os.path.join(BUF_DIR, "k.bin"))
v.view(torch.uint16).numpy().tofile(os.path.join(BUF_DIR, "v.bin"))
idx.astype(np.int32).tofile(os.path.join(BUF_DIR, "block_indices.bin"))

# --- Baseline: functional reference output + timed baseline on XPU ---
# XPU is REQUIRED: a CPU fallback here would poison every downstream speedup
# number (workflow roles mandate contract-declared-device measurement).
assert torch.xpu.is_available(), (
    "qsa_sparse_sdp_prefill pilot requires torch.xpu (contract-declared Xe2 "
    "device). Refusing to fall back to CPU -- run under launch_pytorch_xpu.bat."
)
device = "xpu"
q_x, k_x, v_x, idx_x = q.to(device), k.to(device), v.to(device), idx_t.to(device)

with torch.no_grad():
    out = baseline_qsa_sparse_sdp.run(q_x, k_x, v_x, idx_x)
torch.xpu.synchronize()
assert not torch.isnan(out.float()).any(), "output contains NaN"
assert not torch.isinf(out.float()).any(), "output contains Inf"
print(f"output stats: mean={out.float().mean().item():.6f}, std={out.float().std().item():.6f}")
out.detach().cpu().view(torch.uint16).numpy().tofile(os.path.join(BUF_DIR, "output.bin"))

# --- Timed baseline ---
events = [torch.xpu.Event(enable_timing=True) for _ in range(2)]
with torch.no_grad():
    for _ in range(WARMUP):
        baseline_qsa_sparse_sdp.run(q_x, k_x, v_x, idx_x)
    torch.xpu.synchronize()
    times_ms = []
    for _ in range(ITERS):
        events[0].record()
        baseline_qsa_sparse_sdp.run(q_x, k_x, v_x, idx_x)
        events[1].record()
        torch.xpu.synchronize()
        times_ms.append(events[0].elapsed_time(events[1]))

lat = float(np.median(times_ms))
meas = {
    "kernel": "qsa_sparse_sdp_chunk_prefill",
    "device": torch.xpu.get_device_name(0),
    "shapes": {"SQ": SQ, "SKV": SKV, "HQ": HQ, "HKV": HKV, "D": D, "NB": NB, "BLOCK": BLOCK},
    "warmup": WARMUP, "iters": ITERS,
    "latency_ms": lat,
    "all_ms": times_ms,
    "timing_convention": "documented baseline-only count (heavy ~GB-scale gather per call); "
                         "canonical roofline-weighted count is computed separately by benchmark_agent",
}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_measurement.json"), "w", encoding="utf-8") as f:
    json.dump(meas, f, indent=1)
print(f"baseline median latency: {lat:.3f} ms over {ITERS} iters on {meas['device']}")
