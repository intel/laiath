# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Test: ESIMD Flash Attention SDP kernels (non-causal)
  FP16 optimized, BF16 pure, BF16io hybrid
  head_dim=128, heads_num=32, kv_heads=32 (MHA)

Correctness: compare against PyTorch scaled_dot_product_attention on XPU
Performance: 8Kx8K, 8Kx16K, 16Kx16K
Roofline: BMG platform (135 TFLOPS FP16 XMX peak, ~520 GB/s practical BW)

Kernel input layout: [B, L, H, D] (B=1)
PyTorch SDPA layout: [B, H, L, D]

Usage:
  python test_sdp.py            # correctness + perf + roofline
  python test_sdp.py --no-bench # correctness only
"""

import sys
import time
import torch
import torch.nn.functional as F
import sycl_kernels


# -- helpers -----------------------------------------------------------------

def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.float().cpu()
    b_f = b.float().cpu()
    return (
        (a_f - b_f).pow(2).mean().sqrt()
        / (b_f.pow(2).mean().sqrt() + 1e-8)
    ).item()


def sdp_flops(B, H, q_len, kv_len, D):
    """Standard attention FLOPs: 4 * B * H * q_len * kv_len * D"""
    return 4 * B * H * q_len * kv_len * D


def sdp_bytes(B, H, q_len, kv_len, D, elem_bytes=2):
    """Memory bytes: Q + K + V + Out"""
    q_bytes = B * H * q_len * D * elem_bytes
    k_bytes = B * H * kv_len * D * elem_bytes
    v_bytes = B * H * kv_len * D * elem_bytes
    o_bytes = B * H * q_len * D * elem_bytes
    return q_bytes + k_bytes + v_bytes + o_bytes


def make_qkv_blhd(B, H_q, H_kv, q_len, kv_len, D, dtype, device="xpu"):
    """Create Q, K, V in [B, L, H, D] layout (contiguous)."""
    Q = torch.randn(B, q_len, H_q, D, device=device, dtype=dtype)
    K = torch.randn(B, kv_len, H_kv, D, device=device, dtype=dtype)
    V = torch.randn(B, kv_len, H_kv, D, device=device, dtype=dtype)
    return Q, K, V


def blhd_to_bhld(t):
    """[B, L, H, D] -> [B, H, L, D] for PyTorch SDPA."""
    return t.permute(0, 2, 1, 3).contiguous()


def bhld_to_blhd(t):
    """[B, H, L, D] -> [B, L, H, D] for comparison."""
    return t.permute(0, 2, 1, 3).contiguous()


# -- BMG roofline specs ------------------------------------------------------
BMG_PEAK_TFLOPS_FP16 = 135.0   # FP16 XMX peak
BMG_PEAK_BW_GBS = 520.0        # practical memory bandwidth GB/s


# -- test config --------------------------------------------------------------
B = 1
H_Q = 32
H_KV = 32
D = 128

CORRECTNESS_SHAPES = [
    (512, 512, "small 512x512"),
    (1024, 1024, "medium 1Kx1K"),
]

PERF_SHAPES = [
    (8192, 8192, "8Kx8K"),
    (8192, 16384, "8Kx16K"),
    (16384, 16384, "16Kx16K"),
]


# -- correctness --------------------------------------------------------------

def test_correctness_fp16():
    print("=" * 70)
    print("Correctness  FP16 SDP  (ESIMD vs PyTorch SDPA reference)")
    print("=" * 70)
    all_pass = True

    for q_len, kv_len, label in CORRECTNESS_SHAPES:
        torch.manual_seed(42)
        Q, K, V = make_qkv_blhd(B, H_Q, H_KV, q_len, kv_len, D, torch.float16)

        with torch.no_grad():
            # SDPA reference: needs [B, H, L, D]
            ref = F.scaled_dot_product_attention(
                blhd_to_bhld(Q), blhd_to_bhld(K), blhd_to_bhld(V), is_causal=False)
            ref_blhd = bhld_to_blhd(ref)

            # Our kernel: [B, L, H, D]
            out = sycl_kernels.sdp_fp16(Q, K, V)

        err = rel_rms(out, ref_blhd)
        passed = err < 0.05
        all_pass &= passed
        print(f"  [{label}]  q_len={q_len} kv_len={kv_len}  "
              f"rel_rms={err:.4f}  {'PASS' if passed else 'FAIL'}")

    print()
    print("All PASS" if all_pass else "*** Some tests FAILED ***")
    print()
    return all_pass


def test_correctness_bf16():
    print("=" * 70)
    print("Correctness  BF16 SDP  (ESIMD vs PyTorch SDPA reference)")
    print("=" * 70)
    all_pass = True

    for q_len, kv_len, label in CORRECTNESS_SHAPES:
        torch.manual_seed(42)
        Q, K, V = make_qkv_blhd(B, H_Q, H_KV, q_len, kv_len, D, torch.bfloat16)

        with torch.no_grad():
            ref = F.scaled_dot_product_attention(
                blhd_to_bhld(Q), blhd_to_bhld(K), blhd_to_bhld(V), is_causal=False)
            ref_blhd = bhld_to_blhd(ref)
            out = sycl_kernels.sdp_bf16(Q, K, V)

        err = rel_rms(out, ref_blhd)
        passed = err < 0.05
        all_pass &= passed
        print(f"  [bf16 {label}]  q_len={q_len} kv_len={kv_len}  "
              f"rel_rms={err:.4f}  {'PASS' if passed else 'FAIL'}")

    print()

    print("=" * 70)
    print("Correctness  BF16io SDP  (ESIMD vs PyTorch SDPA reference)")
    print("=" * 70)

    for q_len, kv_len, label in CORRECTNESS_SHAPES:
        torch.manual_seed(42)
        Q, K, V = make_qkv_blhd(B, H_Q, H_KV, q_len, kv_len, D, torch.bfloat16)

        with torch.no_grad():
            ref = F.scaled_dot_product_attention(
                blhd_to_bhld(Q), blhd_to_bhld(K), blhd_to_bhld(V), is_causal=False)
            ref_blhd = bhld_to_blhd(ref)
            out = sycl_kernels.sdp_bf16io(Q, K, V)

        err = rel_rms(out, ref_blhd)
        passed = err < 0.05
        all_pass &= passed
        print(f"  [bf16io {label}]  q_len={q_len} kv_len={kv_len}  "
              f"rel_rms={err:.4f}  {'PASS' if passed else 'FAIL'}")

    print()
    print("All PASS" if all_pass else "*** Some tests FAILED ***")
    print()
    return all_pass


# -- benchmark ----------------------------------------------------------------

def bench_kernel(kernel_fn, Q, K, V, label, warmup=10, iters=10):
    """Benchmark a single SDP kernel, return ms/iter."""
    with torch.no_grad():
        for _ in range(warmup):
            kernel_fn(Q, K, V)
        torch.xpu.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            kernel_fn(Q, K, V)
        torch.xpu.synchronize()
        elapsed = time.perf_counter() - t0

    ms = elapsed / iters * 1e3
    return ms


def run_perf():
    print("=" * 70)
    print("Performance benchmark  ESIMD SDP kernels")
    print("=" * 70)

    for q_len, kv_len, label in PERF_SHAPES:
        print(f"\n  --- {label}  B={B} H={H_Q} q_len={q_len} kv_len={kv_len} D={D} ---")
        flops = sdp_flops(B, H_Q, q_len, kv_len, D)

        # Create [B, L, H, D] tensors for our kernels
        torch.manual_seed(42)
        Q_fp16, K_fp16, V_fp16 = make_qkv_blhd(B, H_Q, H_KV, q_len, kv_len, D, torch.float16)

        ms_fp16 = bench_kernel(sycl_kernels.sdp_fp16, Q_fp16, K_fp16, V_fp16, label)
        tflops_fp16 = flops / (ms_fp16 / 1e3) / 1e12
        print(f"  fp16_opt    {ms_fp16:8.3f} ms    {tflops_fp16:7.2f} TFLOPS")
        torch.xpu.synchronize()

        # BF16
        Q_bf16 = Q_fp16.to(torch.bfloat16)
        K_bf16 = K_fp16.to(torch.bfloat16)
        V_bf16 = V_fp16.to(torch.bfloat16)

        ms_bf16 = bench_kernel(sycl_kernels.sdp_bf16, Q_bf16, K_bf16, V_bf16, label)
        tflops_bf16 = flops / (ms_bf16 / 1e3) / 1e12
        print(f"  bf16        {ms_bf16:8.3f} ms    {tflops_bf16:7.2f} TFLOPS")
        torch.xpu.synchronize()

        # BF16io
        ms_bf16io = bench_kernel(sycl_kernels.sdp_bf16io, Q_bf16, K_bf16, V_bf16, label)
        tflops_bf16io = flops / (ms_bf16io / 1e3) / 1e12
        print(f"  bf16io      {ms_bf16io:8.3f} ms    {tflops_bf16io:7.2f} TFLOPS")
        torch.xpu.synchronize()

        # PyTorch SDPA FP16 reference (needs [B, H, L, D])
        Q_sdpa = blhd_to_bhld(Q_fp16)
        K_sdpa = blhd_to_bhld(K_fp16)
        V_sdpa = blhd_to_bhld(V_fp16)
        ms_sdpa = bench_kernel(
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=False),
            Q_sdpa, K_sdpa, V_sdpa, label)
        tflops_sdpa = flops / (ms_sdpa / 1e3) / 1e12
        print(f"  torch_sdpa  {ms_sdpa:8.3f} ms    {tflops_sdpa:7.2f} TFLOPS  (FP16 ref)")
        torch.xpu.synchronize()

        # PyTorch SDPA BF16 reference
        Q_sdpa_bf = blhd_to_bhld(Q_bf16)
        K_sdpa_bf = blhd_to_bhld(K_bf16)
        V_sdpa_bf = blhd_to_bhld(V_bf16)
        ms_sdpa_bf = bench_kernel(
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=False),
            Q_sdpa_bf, K_sdpa_bf, V_sdpa_bf, label)
        tflops_sdpa_bf = flops / (ms_sdpa_bf / 1e3) / 1e12
        print(f"  torch_sdpa  {ms_sdpa_bf:8.3f} ms    {tflops_sdpa_bf:7.2f} TFLOPS  (BF16 ref)")
        torch.xpu.synchronize()

    print()


# -- roofline -----------------------------------------------------------------

def run_roofline():
    print("=" * 70)
    print(f"Roofline analysis  (BMG: {BMG_PEAK_TFLOPS_FP16} TFLOPS FP16 peak, "
          f"{BMG_PEAK_BW_GBS} GB/s BW)")
    print("=" * 70)

    for q_len, kv_len, label in PERF_SHAPES:
        flops = sdp_flops(B, H_Q, q_len, kv_len, D)
        bytes_accessed = sdp_bytes(B, H_Q, q_len, kv_len, D, elem_bytes=2)
        arith_intensity = flops / bytes_accessed  # FLOPs / byte

        # Ridge point: peak_compute / peak_bw
        ridge_point = BMG_PEAK_TFLOPS_FP16 * 1e12 / (BMG_PEAK_BW_GBS * 1e9)

        # Benchmark FP16 with [B, L, H, D]
        torch.manual_seed(42)
        Q, K, V = make_qkv_blhd(B, H_Q, H_KV, q_len, kv_len, D, torch.float16)

        ms = bench_kernel(sycl_kernels.sdp_fp16, Q, K, V, label)
        achieved_tflops = flops / (ms / 1e3) / 1e12
        achieved_bw = bytes_accessed / (ms / 1e3) / 1e9

        pct_compute = achieved_tflops / BMG_PEAK_TFLOPS_FP16 * 100
        pct_bw = achieved_bw / BMG_PEAK_BW_GBS * 100
        bound = "COMPUTE" if arith_intensity > ridge_point else "MEMORY"

        print(f"\n  [{label}]  q_len={q_len} kv_len={kv_len}")
        print(f"    FLOPs:        {flops/1e12:.2f} TFLOPs")
        print(f"    Bytes:        {bytes_accessed/1e9:.3f} GB")
        print(f"    Arith Intens: {arith_intensity:.1f} FLOPs/byte")
        print(f"    Ridge point:  {ridge_point:.1f} FLOPs/byte")
        print(f"    Bound:        {bound}")
        print(f"    Achieved:     {achieved_tflops:.2f} TFLOPS  ({pct_compute:.1f}% of peak)")
        print(f"    Achieved BW:  {achieved_bw:.1f} GB/s  ({pct_bw:.1f}% of peak)")
        torch.xpu.synchronize()

    print()


# -- main ---------------------------------------------------------------------

if __name__ == "__main__":
    no_bench = "--no-bench" in sys.argv

    ok = test_correctness_fp16()
    ok &= test_correctness_bf16()

    if not no_bench:
        run_perf()
        run_roofline()

    sys.exit(0 if ok else 1)
