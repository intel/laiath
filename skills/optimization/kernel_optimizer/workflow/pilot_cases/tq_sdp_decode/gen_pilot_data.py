# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Generate real .bin buffers for the TQ-SDP decode pilot Input Contract, and
measure the baseline's real latency on this box (functional-correctness pilot
only -- perf here is diagnostic, not a target, per the plan).

Run via: launch_pytorch_xpu.bat gen_pilot_data.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_tq_sdp  # noqa: E402
from baseline_tq_sdp import unpack_kbits  # noqa: E402

B = 1
SQ = 3
HQ = 16
HKV = 2
D = 256
CONTEXT_LEN = 65536
PAGE_SIZE = 256
NUM_PHYSICAL_PAGES = CONTEXT_LEN // PAGE_SIZE  # 256
MAX_PAGES = NUM_PHYSICAL_PAGES
N_BYTES_K = (D * 3 + 7) // 8  # 96
N_BYTES_V = (D * 4 + 7) // 8  # 128

BUF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "buffers")
os.makedirs(BUF_DIR, exist_ok=True)

device = "xpu"
torch.manual_seed(0)


def pack_kbits(idx: torch.Tensor, nbits: int, n_bytes: int) -> torch.Tensor:
    """Inverse of baseline_tq_sdp.unpack_kbits -- generic bit-cursor packer,
    MSB-first within each byte, matching the unpacker's bit-weight convention
    exactly so unpack_kbits(pack_kbits(idx)) == idx (round-trip-checked below
    before any buffer is written to disk)."""
    orig_shape = idx.shape[:-1]
    n_codes = idx.shape[-1]
    code_bit_weights = torch.arange(nbits - 1, -1, -1, dtype=torch.int32)
    bits = ((idx.unsqueeze(-1) >> code_bit_weights) & 1).reshape(*orig_shape, n_codes * nbits)
    pad = n_bytes * 8 - bits.shape[-1]
    if pad > 0:
        bits = torch.cat([bits, torch.zeros(*orig_shape, pad, dtype=bits.dtype)], dim=-1)
    byte_bits = bits.view(*orig_shape, n_bytes, 8)
    byte_weights = 1 << torch.arange(7, -1, -1, dtype=torch.int32)
    packed = (byte_bits.to(torch.int32) * byte_weights).sum(-1).to(torch.uint8)
    return packed


# --- Build all buffers on CPU first (bit-packing/round-trip check is cheap
# and clearer to reason about on CPU), then move to XPU for the timed run. ---

q = torch.randn(B, SQ, HQ, D, dtype=torch.float32).to(torch.bfloat16)
k_new = torch.randn(B, SQ, HKV, D, dtype=torch.float32).to(torch.bfloat16)
v_new = torch.randn(B, SQ, HKV, D, dtype=torch.float32).to(torch.bfloat16)

idx3 = torch.randint(0, 8, (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D), dtype=torch.int32)
idx4 = torch.randint(0, 16, (NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV, D), dtype=torch.int32)
k_packed = pack_kbits(idx3, nbits=3, n_bytes=N_BYTES_K)
v_packed = pack_kbits(idx4, nbits=4, n_bytes=N_BYTES_V)

# Round-trip check before trusting these packed buffers.
assert torch.equal(unpack_kbits(k_packed, nbits=3, n_codes=D), idx3), "K 3-bit pack/unpack round trip failed"
assert torch.equal(unpack_kbits(v_packed, nbits=4, n_codes=D), idx4), "V 4-bit pack/unpack round trip failed"
print("K/V bit-pack round trip OK")

k_scale = (torch.rand(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV) * 0.1 + 0.01).to(torch.float16)
v_scale = (torch.rand(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV) * 0.1 + 0.01).to(torch.float16)
v_zero = (torch.randn(NUM_PHYSICAL_PAGES, PAGE_SIZE, HKV) * 0.05).to(torch.float16)

# 8 sorted centroids per KV head -- mimics a real non-uniform scalar codebook,
# in FWHT-domain (never inverse-transformed here; K stays in FWHT-domain at
# rest, per the K3V4 scheme this pilot models).
key_centroids = torch.sort(torch.randn(HKV, 8), dim=-1).values.to(torch.float32)

# Genuine non-contiguous logical->physical page mapping -- a correct
# implementation must honor block_table's indirection, not just reshape
# contiguously.
block_table = torch.randperm(NUM_PHYSICAL_PAGES, dtype=torch.int32).unsqueeze(0)  # [B, MAX_PAGES]
seq_lens = torch.tensor([CONTEXT_LEN], dtype=torch.int32)

# --- Move everything to XPU and run/time the reference. ---
q_x = q.to(device)
k_packed_x = k_packed.to(device)
v_packed_x = v_packed.to(device)
k_scale_x = k_scale.to(device)
v_scale_x = v_scale.to(device)
v_zero_x = v_zero.to(device)
key_centroids_x = key_centroids.to(device)
block_table_x = block_table.to(device)
seq_lens_x = seq_lens.to(device)
k_new_x = k_new.to(device)
v_new_x = v_new.to(device)

output = baseline_tq_sdp.run(
    q_x, k_packed_x, v_packed_x, k_scale_x, v_scale_x, v_zero_x,
    key_centroids_x, block_table_x, seq_lens_x, k_new_x, v_new_x,
    page_size=PAGE_SIZE,
)
torch.xpu.synchronize()
assert not torch.isnan(output.float()).any(), "output contains NaN"
assert not torch.isinf(output.float()).any(), "output contains Inf"
print(f"output stats: mean={output.float().mean().item():.6f}, std={output.float().std().item():.6f}")

# This kernel gathers/unpacks/dequantizes a ~30MB paged buffer set per eager-
# PyTorch call -- far heavier per-call than rmsnorm's two fused elementwise
# launches, so a much smaller warmup/iters than rmsnorm's (20/800) keeps this
# script's wall time bounded.
WARMUP = 5
ITERS = 20
for _ in range(WARMUP):
    _ = baseline_tq_sdp.run(
        q_x, k_packed_x, v_packed_x, k_scale_x, v_scale_x, v_zero_x,
        key_centroids_x, block_table_x, seq_lens_x, k_new_x, v_new_x,
        page_size=PAGE_SIZE,
    )
torch.xpu.synchronize()

start = torch.xpu.Event(enable_timing=True)
end = torch.xpu.Event(enable_timing=True)
start.record()
for _ in range(ITERS):
    _ = baseline_tq_sdp.run(
        q_x, k_packed_x, v_packed_x, k_scale_x, v_scale_x, v_zero_x,
        key_centroids_x, block_table_x, seq_lens_x, k_new_x, v_new_x,
        page_size=PAGE_SIZE,
    )
end.record()
torch.xpu.synchronize()
latency_ms = start.elapsed_time(end) / ITERS

buffers = {
    "q": q, "k_packed": k_packed, "v_packed": v_packed,
    "k_scale": k_scale, "v_scale": v_scale, "v_zero": v_zero,
    "key_centroids": key_centroids, "block_table": block_table, "seq_lens": seq_lens,
    "k_new": k_new, "v_new": v_new, "output": output.cpu(),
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
}
print(json.dumps(result, indent=2))
with open(os.path.join(BUF_DIR, "..", "baseline_measurement.json"), "w") as f:
    json.dump(result, f, indent=2)
