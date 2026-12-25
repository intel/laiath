# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Roofline calculator for InfLLMv2 sparse attention on Intel GPUs.

Computes theoretical minimum time and peak efficiency for:
- Sparse decode (memory-bound)
- Sparse prefill (compute-bound)
- Pattern detection stages (mixed)

Usage:
    python roofline_sparse.py [--platform bmg|lnl|ptl]
"""
import argparse

PLATFORMS = {
    "bmg": {"name": "Battlemage (Xe2 dGPU)", "bw_gbs": 456, "xmx_tflops": 163.8,
            "xe_cores": 20, "l3_mb": 18},
    "lnl": {"name": "Lunar Lake (Xe2 iGPU)", "bw_gbs": 102, "xmx_tflops": 65.5,
            "xe_cores": 8, "l3_mb": 8},
    "ptl": {"name": "Panther Lake (Xe3 iGPU)", "bw_gbs": 112, "xmx_tflops": 99.6,
            "xe_cores": 12, "l3_mb": 18},
}

# MiniCPM4-8B config
NH = 32
NKVH = 2
HD = 128
TOPK = 64
SPARSE_BLOCK = 64
DTYPE_BYTES = 2  # fp16/bf16


def sparse_decode_roofline(platform, batch=1):
    """Memory-bound: read Q + K/V for topk*sparse_block tokens + write output."""
    kv_bytes = batch * NKVH * TOPK * SPARSE_BLOCK * HD * 2 * DTYPE_BYTES  # K+V
    q_bytes = batch * NH * HD * DTYPE_BYTES
    o_bytes = batch * NH * HD * DTYPE_BYTES
    total_bytes = kv_bytes + q_bytes + o_bytes

    bw = platform["bw_gbs"] * 1e9
    t_min = total_bytes / bw
    return total_bytes, t_min


def sparse_prefill_roofline(platform, q_len=4096, n_sparse_blocks=64):
    """Compute-bound: Q@K + Attn@V for each attended KV block."""
    kv_attended = n_sparse_blocks * SPARSE_BLOCK
    flops = q_len * NH * kv_attended * HD * 4  # QK + SV, multiply-add=2
    xmx = platform["xmx_tflops"] * 1e12
    t_min = flops / xmx
    return flops, t_min


def pattern_detection_roofline(platform, q_len, num_pooled_blocks):
    """Mixed: QK GEMM (compute) + pooling/topk (memory)."""
    # QK GEMM: q_len positions, each scores num_pooled_blocks via DPAS
    qk_flops = q_len * NKVH * num_pooled_blocks * HD * 2  # GEMM
    # TopK: read/write for each position
    topk_bytes = q_len * NKVH * num_pooled_blocks * DTYPE_BYTES * 2
    return qk_flops, topk_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="bmg", choices=PLATFORMS.keys())
    args = parser.parse_args()
    p = PLATFORMS[args.platform]

    print(f"\n{'='*60}")
    print(f"  InfLLMv2 Sparse Attention Roofline — {p['name']}")
    print(f"  BW: {p['bw_gbs']} GB/s, XMX: {p['xmx_tflops']} TFLOPS")
    print(f"  Config: nh={NH}, nkvh={NKVH}, hd={HD}, topk={TOPK}, sblk={SPARSE_BLOCK}")
    print(f"{'='*60}")

    print(f"\n--- Sparse Decode (Memory-Bound) ---")
    for batch in [1, 4, 8]:
        total_bytes, t_min = sparse_decode_roofline(p, batch)
        print(f"  batch={batch:2d}: {total_bytes/1e6:.1f} MB, "
              f"t_min={t_min*1e6:.1f} us, "
              f"max_gbps={total_bytes/t_min/1e9:.0f} GB/s")

    print(f"\n--- Sparse Prefill (Compute-Bound) ---")
    for q_len, nsb in [(4096, 64), (8192, 64), (8192, 128)]:
        flops, t_min = sparse_prefill_roofline(p, q_len, nsb)
        print(f"  q={q_len:5d} nsb={nsb:3d}: {flops/1e12:.2f} TFLOPS work, "
              f"t_min={t_min*1e3:.2f} ms, "
              f"max_tflops={flops/t_min/1e12:.1f} TFLOPS")

    print(f"\n--- Crossover: Sparse vs Dense Decode ---")
    sparse_bytes_per_batch = NKVH * TOPK * SPARSE_BLOCK * HD * 2 * DTYPE_BYTES
    print(f"  Sparse reads: {sparse_bytes_per_batch/1e6:.1f} MB/batch (constant)")
    for kv_len in [4096, 8192, 16384, 65536, 131072]:
        dense_bytes = NKVH * kv_len * HD * 2 * DTYPE_BYTES
        ratio = dense_bytes / sparse_bytes_per_batch
        winner = "SPARSE" if ratio > 1.5 else "DENSE" if ratio < 0.8 else "~TIE"
        print(f"  kv_len={kv_len:6d}: dense={dense_bytes/1e6:.1f} MB, "
              f"ratio={ratio:.1f}x, winner={winner}")
    print()
