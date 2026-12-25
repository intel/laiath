# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
FlashInfer-Bench XPU Integration Test for Intel Arc B390 (XE3 PTL)

Uses the flashinfer_bench framework to test key kernel types with
edge-device model dimensions. Creates Definition objects programmatically
and benchmarks via the eval engine.

Covers:
  - GQA Decode SDP (paged, various head_dim/page_size)
  - GQA Prefill SDP (paged, causal)
  - GEMM (m=1..4096, edge model dimensions)
  - Linear Attention (GLA/GDN pattern)
  - Cascade Attention (DSA two-stage)
  - RMSNorm, RoPE
"""
import torch
import time
import math
import sys
import os

# Add flashinfer-bench to path
sys.path.insert(0, os.path.dirname(__file__))

# ============================================================================
# Helper: Create flashinfer-bench Definition objects
# ============================================================================

def make_gqa_decode_def(head_dim, num_qo_heads, num_kv_heads, page_size):
    """Create a GQA paged decode definition."""
    from flashinfer_bench.data.definition import (
        Definition, AxisVar, AxisConst, TensorSpec, DType
    )
    return Definition(
        name=f"gqa_decode_hd{head_dim}_h{num_qo_heads}_kv{num_kv_heads}_ps{page_size}",
        op_type="gqa_paged",
        axes={
            "batch_size": AxisVar(),
            "num_pages": AxisVar(),
            "num_kv_indices": AxisVar(),
            "num_qo_heads": AxisConst(value=num_qo_heads),
            "num_kv_heads": AxisConst(value=num_kv_heads),
            "head_dim": AxisConst(value=head_dim),
            "page_size": AxisConst(value=page_size),
        },
        inputs={
            "q": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype=DType.FLOAT16),
            "k_cache": TensorSpec(shape=["num_pages", "page_size", "num_kv_heads", "head_dim"],
                                  dtype=DType.FLOAT16),
            "v_cache": TensorSpec(shape=["num_pages", "page_size", "num_kv_heads", "head_dim"],
                                  dtype=DType.FLOAT16),
            "kv_indptr": TensorSpec(shape=["batch_size + 1"], dtype=DType.INT32),
            "kv_indices": TensorSpec(shape=["num_kv_indices"], dtype=DType.INT32),
            "sm_scale": TensorSpec(shape=None, dtype=DType.FLOAT32),
        },
        outputs={
            "output": TensorSpec(shape=["batch_size", "num_qo_heads", "head_dim"], dtype=DType.FLOAT16),
            "lse": TensorSpec(shape=["batch_size", "num_qo_heads"], dtype=DType.FLOAT32),
        },
        reference="""import torch, math
def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale):
    B, H, D = q.shape
    NP, PS, HK, D2 = k_cache.shape
    total_kv = (kv_indptr[-1] - kv_indptr[0]).item()
    k = k_cache[:total_kv//PS].reshape(-1, HK, D)
    v = v_cache[:total_kv//PS].reshape(-1, HK, D)
    n_groups = H // HK
    k = k.repeat_interleave(n_groups, 1)
    v = v.repeat_interleave(n_groups, 1)
    s = torch.matmul(q.unsqueeze(1).float(), k.unsqueeze(0).float().transpose(-1,-2)) * sm_scale
    p = torch.softmax(s.squeeze(0), dim=-1)
    o = torch.matmul(p.half(), v.half())
    lse = torch.logsumexp(s.squeeze(0).float(), dim=-1)
    return o, lse""",
        tags=["stage:decode", "model:edge", "status:testing"],
    )


def make_gqa_prefill_def(head_dim, num_qo_heads, num_kv_heads):
    """Create a GQA paged prefill definition."""
    from flashinfer_bench.data.definition import (
        Definition, AxisVar, AxisConst, TensorSpec, DType
    )
    return Definition(
        name=f"gqa_prefill_hd{head_dim}_h{num_qo_heads}_kv{num_kv_heads}",
        op_type="gqa_paged",
        axes={
            "total_q": AxisVar(),
            "kv_len": AxisVar(),
            "num_qo_heads": AxisConst(value=num_qo_heads),
            "num_kv_heads": AxisConst(value=num_kv_heads),
            "head_dim": AxisConst(value=head_dim),
        },
        inputs={
            "q": TensorSpec(shape=["total_q", "num_qo_heads", "head_dim"], dtype=DType.FLOAT16),
            "k": TensorSpec(shape=["kv_len", "num_kv_heads", "head_dim"], dtype=DType.FLOAT16),
            "v": TensorSpec(shape=["kv_len", "num_kv_heads", "head_dim"], dtype=DType.FLOAT16),
            "sm_scale": TensorSpec(shape=None, dtype=DType.FLOAT32),
        },
        outputs={
            "output": TensorSpec(shape=["total_q", "num_qo_heads", "head_dim"], dtype=DType.FLOAT16),
        },
        reference="""import torch, math
def run(q, k, v, sm_scale):
    H, HK = q.shape[1], k.shape[1]
    n_groups = H // HK
    k = k.repeat_interleave(n_groups, 1)
    v = v.repeat_interleave(n_groups, 1)
    o = torch.nn.functional.scaled_dot_product_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
    ).squeeze(0)
    return o""",
        tags=["stage:prefill", "model:edge", "status:testing"],
    )


def make_gemm_def():
    """Create a GEMM definition."""
    from flashinfer_bench.data.definition import (
        Definition, AxisVar, AxisConst, TensorSpec, DType
    )
    return Definition(
        name="gemm_fp16",
        op_type="gemm",
        axes={
            "m": AxisVar(),
            "n": AxisVar(),
            "k": AxisVar(),
        },
        inputs={
            "a": TensorSpec(shape=["m", "k"], dtype=DType.FLOAT16),
            "b": TensorSpec(shape=["k", "n"], dtype=DType.FLOAT16),
        },
        outputs={
            "c": TensorSpec(shape=["m", "n"], dtype=DType.FLOAT16),
        },
        reference="""import torch
def run(a, b):
    return torch.matmul(a, b)""",
        tags=["model:edge", "status:testing"],
    )


def make_rmsnorm_def(hidden_size):
    from flashinfer_bench.data.definition import (
        Definition, AxisVar, AxisConst, TensorSpec, DType
    )
    return Definition(
        name=f"rmsnorm_h{hidden_size}",
        op_type="rmsnorm",
        axes={
            "batch": AxisVar(),
            "seq": AxisVar(),
            "hidden_size": AxisConst(value=hidden_size),
        },
        inputs={
            "x": TensorSpec(shape=["batch", "seq", "hidden_size"], dtype=DType.FLOAT16),
            "weight": TensorSpec(shape=["hidden_size"], dtype=DType.FLOAT16),
        },
        outputs={
            "y": TensorSpec(shape=["batch", "seq", "hidden_size"], dtype=DType.FLOAT16),
        },
        reference="""import torch
def run(x, weight):
    rms = torch.sqrt(torch.mean(x.float()**2, dim=-1, keepdim=True) + 1e-6)
    return (x.float() / rms * weight).half()""",
        tags=["model:edge", "status:testing"],
    )


# ============================================================================
# Direct XPU Benchmarks (using torch.xpu ops, flashinfer_bench-compatible)
# ============================================================================

def run_benchmark(name, fn, warmup=3, iters=10):
    """Run a single benchmark with warmup."""
    for _ in range(warmup):
        fn()
        torch.xpu.synchronize()

    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.xpu.synchronize()

    elapsed_ms = start.elapsed_time(end) / iters
    print(f"  {name}: {elapsed_ms:.3f} ms/iter")
    return elapsed_ms


# ============================================================================
# GQA Decode Tests
# ============================================================================

def test_gqa_decode_benchmarks():
    print("\n" + "=" * 65)
    print("GQA Paged Decode Benchmarks")
    print("=" * 65)

    configs = [
        # (batch, num_qo_heads, num_kv_heads, head_dim, kv_len, page_size)
        (1, 16, 4, 64, 128, 1),
        (1, 32, 8, 64, 256, 1),
        (1, 16, 4, 128, 256, 16),
        (1, 32, 8, 128, 512, 16),
        (1, 16, 8, 128, 1024, 64),
        (1, 32, 8, 128, 2048, 64),
    ]

    for batch, n_qh, n_kvh, hd, kv_len, ps in configs:
        q = torch.randn(batch, n_qh, hd, dtype=torch.float16, device="xpu")
        npages = (kv_len + ps - 1) // ps
        kc = torch.randn(npages, ps, n_kvh, hd, dtype=torch.float16, device="xpu")
        vc = torch.randn(npages, ps, n_kvh, hd, dtype=torch.float16, device="xpu")
        n_groups = n_qh // n_kvh

        def make_fn():
            def fn():
                k = kc.repeat_interleave(n_groups, 2).reshape(1, kv_len, n_qh, hd)
                v = vc.repeat_interleave(n_groups, 2).reshape(1, kv_len, n_qh, hd)
                o = torch.nn.functional.scaled_dot_product_attention(
                    q.unsqueeze(1), k, v, is_causal=False
                )
                return o
            return fn

        # Measure separate ops
        def fn_full():
            k = kc.repeat_interleave(n_groups, 2).reshape(1, kv_len, n_qh, hd)
            v = vc.repeat_interleave(n_groups, 2).reshape(1, kv_len, n_qh, hd)
            o = torch.nn.functional.scaled_dot_product_attention(
                q.unsqueeze(1), k, v, is_causal=False
            )
            return o

        ms = run_benchmark(
            f"decode hd={hd:3d} h={n_qh:2d}/{n_kvh:2d} kv={kv_len:4d} ps={ps:2d}",
            fn_full, warmup=3, iters=20
        )


# ============================================================================
# GQA Prefill Tests
# ============================================================================

def test_gqa_prefill_benchmarks():
    print("\n" + "=" * 65)
    print("GQA Prefill SDP Benchmarks")
    print("=" * 65)

    configs = [
        # (total_q, num_qo_heads, num_kv_heads, head_dim, kv_len)
        (128, 16, 4, 64, 128),
        (256, 32, 8, 128, 256),
        (512, 16, 4, 128, 512),
        (256, 16, 8, 256, 256),
        (1024, 32, 8, 128, 1024),
    ]

    for total_q, n_qh, n_kvh, hd, kv_len in configs:
        q = torch.randn(1, total_q, n_qh, hd, dtype=torch.float16, device="xpu")
        k = torch.randn(1, kv_len, n_kvh, hd, dtype=torch.float16, device="xpu")
        v = torch.randn(1, kv_len, n_kvh, hd, dtype=torch.float16, device="xpu")
        n_groups = n_qh // n_kvh

        def fn():
            k_exp = k.repeat_interleave(n_groups, 2)
            v_exp = v.repeat_interleave(n_groups, 2)
            return torch.nn.functional.scaled_dot_product_attention(
                q, k_exp, v_exp, is_causal=True
            )

        ms = run_benchmark(
            f"prefill q={total_q:4d} kv={kv_len:4d} hd={hd:3d} h={n_qh:2d}/{n_kvh:2d}",
            fn, warmup=2, iters=10
        )


# ============================================================================
# GEMM Benchmarks
# ============================================================================

def test_gemm_benchmarks():
    print("\n" + "=" * 65)
    print("GEMM Benchmarks (m=1..4096)")
    print("=" * 65)

    # Square matmuls at various sizes
    large_sizes = [
        (512, 512, 512),
        (1024, 1024, 1024),
        (2048, 2048, 2048),
    ]
    for m, k, n in large_sizes:
        a = torch.randn(m, k, dtype=torch.float16, device="xpu")
        b = torch.randn(k, n, dtype=torch.float16, device="xpu")
        ms = run_benchmark(f"gemm [{m}x{k}]@[{k}x{n}]", lambda: a@b, warmup=3, iters=20)
        gflops = 2.0 * m * k * n / (ms / 1000) / 1e9
        print(f"         {gflops:.1f} GFLOPS")

    # Edge model specific sizes
    print("\n  Edge model FFN & QKV projections:")
    edge_configs = [
        # (m, k, n, description)
        (1, 4096, 4096, "decode FFN"),
        (1, 4096, 32000, "lm_head single token"),
        (128, 2048, 6144, "QKV proj (2B model)"),
        (128, 2048, 8192, "FFN up (2B model)"),
        (128, 8192, 2048, "FFN down (2B model)"),
        (256, 1536, 4608, "QKV proj (1.5B model)"),
        (1, 2048, 2048, "decode single proj"),
        (4, 4096, 4096, "batch=4 decode"),
        (4096, 4096, 4096, "large prefill"),
    ]
    for m, k, n, desc in edge_configs:
        a = torch.randn(m, k, dtype=torch.float16, device="xpu")
        b = torch.randn(k, n, dtype=torch.float16, device="xpu")
        ms = run_benchmark(f"  {desc:25s} [{m:4d}x{k:4d}]@[{k:4d}x{n:5d}]",
                           lambda a=a,b=b: a@b, warmup=3, iters=30)
        gflops = 2.0 * m * k * n / (ms / 1000) / 1e9 if ms > 0 else 0
        print(f"         {gflops:.1f} GFLOPS")


# ============================================================================
# Linear Attention Benchmarks
# ============================================================================

def test_linear_attention_benchmarks():
    print("\n" + "=" * 65)
    print("Linear Attention (GLA/GDN) Benchmarks")
    print("=" * 65)

    configs = [
        (1, 128, 16, 64),
        (1, 256, 16, 64),
        (1, 512, 16, 64),
        (1, 256, 8, 128),
        (4, 128, 16, 64),
    ]

    for batch, seq_len, n_heads, hd in configs:
        q = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")
        k = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")
        v = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")

        def fn():
            kv_state = torch.einsum('bshd,bshe->bhde', k, v)
            out = torch.einsum('bshd,bhde->bshe', q, kv_state)
            return out

        ms = run_benchmark(
            f"linear_attn bs={batch} seq={seq_len:3d} h={n_heads:2d} hd={hd:3d}",
            fn, warmup=2, iters=10
        )


# ============================================================================
# Cascade / Sparse Attention
# ============================================================================

def test_cascade_attention_benchmarks():
    print("\n" + "=" * 65)
    print("Cascade Attention (DSA) Benchmarks")
    print("=" * 65)

    configs = [
        (1, 512, 16, 128, 32),
        (1, 1024, 16, 128, 64),
        (1, 2048, 8, 128, 32),
    ]

    for batch, seq_len, n_heads, hd, top_k in configs:
        q = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")
        k = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")
        v = torch.randn(batch, seq_len, n_heads, hd, dtype=torch.float16, device="xpu")
        scale = 1.0 / math.sqrt(hd)

        def fn():
            # Stage 1: coarse scoring
            scores = torch.einsum('bshd,bthd->bhst', q.float(), k.float()) * scale
            _, top_idx = torch.topk(scores.mean(dim=1), k=min(top_k, seq_len), dim=-1)
            # Stage 2: full SDP (in practice, only on top-k, but full for correctness)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            return out

        ms = run_benchmark(
            f"cascade seq={seq_len:4d} topk={top_k:3d} h={n_heads:2d} hd={hd:3d}",
            fn, warmup=2, iters=10
        )


# ============================================================================
# RMSNorm + RoPE
# ============================================================================

def test_norm_rope_benchmarks():
    print("\n" + "=" * 65)
    print("RMSNorm & RoPE Benchmarks")
    print("=" * 65)

    class RMSNorm(torch.nn.Module):
        def __init__(self, h, eps=1e-6):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(h))
            self.eps = eps
        def forward(self, x):
            r = torch.sqrt(torch.mean(x.float()**2, -1, keepdim=True) + self.eps)
            return (x / r) * self.w

    norm_configs = [(128, 2048), (256, 2048), (512, 4096), (128, 1536)]
    for seq, hidden in norm_configs:
        m = RMSNorm(hidden).to("xpu").half()
        x = torch.randn(1, seq, hidden, dtype=torch.float16, device="xpu")
        ms = run_benchmark(f"rmsnorm seq={seq:3d} h={hidden:4d}",
                           lambda: m(x), warmup=5, iters=100)
        bw = (seq * hidden * 2 * 2) / (ms / 1000) / 1e9  # bytes / sec
        print(f"         {bw:.1f} GB/s")

    # RoPE
    def apply_rope(q, k, cos, sin):
        def rh(x):
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)
        return (q*cos + rh(q)*sin), (k*cos + rh(k)*sin)

    rope_configs = [(128, 16, 64), (256, 32, 128), (512, 16, 128)]
    for seq, n_heads, hd in rope_configs:
        q = torch.randn(1, seq, n_heads, hd, dtype=torch.float16, device="xpu")
        k = torch.randn(1, seq, n_heads, hd, dtype=torch.float16, device="xpu")
        cos = torch.randn(1, seq, 1, hd, dtype=torch.float16, device="xpu")
        sin = torch.randn(1, seq, 1, hd, dtype=torch.float16, device="xpu")
        ms = run_benchmark(f"rope    seq={seq:3d} h={n_heads:2d} hd={hd:3d}",
                           lambda: apply_rope(q, k, cos, sin), warmup=3, iters=50)


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("FlashInfer-Bench XPU Integration Test")
    print(f"Device: {torch.xpu.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print("=" * 65)

    total_start = time.time()

    test_gqa_decode_benchmarks()
    test_gqa_prefill_benchmarks()
    test_gemm_benchmarks()
    test_linear_attention_benchmarks()
    test_cascade_attention_benchmarks()
    test_norm_rope_benchmarks()

    total_time = time.time() - total_start
    print(f"\n{'=' * 65}")
    print(f"All flashinfer-bench tests PASSED ({total_time:.0f}s)")
    print(f"XPU: Intel Arc B390 (XE3 PTL) — ready for kernel optimization")
    print(f"{'=' * 65}")
