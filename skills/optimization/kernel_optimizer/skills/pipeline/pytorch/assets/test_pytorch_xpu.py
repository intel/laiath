# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Basic PyTorch XPU sanity test for Intel Arc B390 (XE3 PTL).

Verifies that PyTorch can:
  1. Detect the XPU device
  2. Create tensors on XPU
  3. Perform basic arithmetic ops
  4. Run matrix multiplication
  5. Run softmax / reductions
  6. Transfer data between CPU and XPU

Note: First execution may be slow due to SYCL JIT/AOT kernel compilation.
"""
import torch
import time


def test_device_detection():
    print("[1/6] Device detection...")
    print(f"  XPU available: {torch.xpu.is_available()}")
    print(f"  XPU device count: {torch.xpu.device_count()}")
    if torch.xpu.is_available():
        print(f"  Device name: {torch.xpu.get_device_name(0)}")
        print(f"  Device properties: {torch.xpu.get_device_properties(0)}")
    assert torch.xpu.is_available(), "XPU not available!"
    print("  PASSED [OK]")


def test_tensor_creation():
    print("[2/6] Tensor creation on XPU...")
    # Scalar
    a = torch.tensor(3.14, device="xpu")
    print(f"  Scalar: {a}, device={a.device}")

    # Random
    b = torch.randn(3, 4, device="xpu")
    print(f"  Random 3x4: shape={b.shape}, dtype={b.dtype}")

    # Zeros/ones
    c = torch.zeros(2, 3, dtype=torch.float32, device="xpu")
    d = torch.ones(2, 3, dtype=torch.float32, device="xpu")
    print(f"  zeros: {c}")
    print(f"  ones:  {d}")

    assert a.device.type == "xpu"
    assert b.device.type == "xpu"
    print("  PASSED [OK]")


def test_basic_arithmetic():
    print("[3/6] Basic arithmetic on XPU...")
    a = torch.tensor([1.0, 2.0, 3.0, 4.0], device="xpu")
    b = torch.tensor([5.0, 6.0, 7.0, 8.0], device="xpu")

    add = a + b
    sub = a - b
    mul = a * b
    div = a / b

    print(f"  a + b = {add.cpu()}")
    print(f"  a - b = {sub.cpu()}")
    print(f"  a * b = {mul.cpu()}")
    print(f"  a / b = {div.cpu()}")

    expected_add = torch.tensor([6.0, 8.0, 10.0, 12.0])
    assert torch.allclose(add.cpu(), expected_add), f"Addition failed: {add.cpu()}"
    print("  PASSED [OK]")


def test_matmul():
    print("[4/6] Matrix multiplication on XPU...")
    # First call may trigger JIT compilation (can be slow)
    print("  Running warmup matmul (JIT may occur)...")
    t0 = time.time()
    a = torch.randn(256, 512, device="xpu")
    b = torch.randn(512, 128, device="xpu")
    c_warmup = a @ b
    torch.xpu.synchronize()
    warmup_time = time.time() - t0
    print(f"  Warmup took {warmup_time:.3f}s (JIT compile may occur)")

    # Second call should be fast
    print("  Running timed matmul...")
    torch.xpu.synchronize()
    t0 = time.time()
    a = torch.randn(1024, 1024, device="xpu")
    b = torch.randn(1024, 1024, device="xpu")
    c = a @ b
    torch.xpu.synchronize()
    elapsed = time.time() - t0
    print(f"  1024x1024 @ 1024x1024 took {elapsed:.6f}s")

    # Verify correctness
    a_cpu = a.cpu()
    b_cpu = b.cpu()
    c_expected = a_cpu @ b_cpu
    c_cpu = c.cpu()

    max_err = (c_cpu - c_expected).abs().max().item()
    print(f"  Max error vs CPU: {max_err:.6e}")
    assert max_err < 0.01, f"Matmul error too large: {max_err}"
    print("  PASSED [OK]")


def test_softmax():
    print("[5/6] Softmax on XPU...")
    a = torch.randn(4, 8, device="xpu")
    s = torch.nn.functional.softmax(a, dim=-1)

    # Verify: each row sums to 1
    row_sums = s.sum(dim=-1).cpu()
    print(f"  Row sums: {row_sums}")
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6), \
        f"Softmax row sums not 1: {row_sums}"

    # Verify correctness vs CPU
    s_cpu = torch.nn.functional.softmax(a.cpu(), dim=-1)
    max_err = (s.cpu() - s_cpu).abs().max().item()
    print(f"  Max error vs CPU: {max_err:.6e}")
    assert max_err < 1e-5, f"Softmax error too large: {max_err}"
    print("  PASSED [OK]")


def test_reductions():
    print("[6/6] Reductions on XPU...")
    a = torch.randn(1000, device="xpu")

    s = a.sum()
    m = a.mean()
    v = a.var()
    x = a.max()
    n = a.min()

    print(f"  sum={s.item():.4f}, mean={m.item():.4f}, var={v.item():.4f}")
    print(f"  max={x.item():.4f}, min={n.item():.4f}")

    # Verify correctness
    a_cpu = a.cpu()
    assert abs(s.item() - a_cpu.sum().item()) < 1e-4, "Sum mismatch"
    assert abs(m.item() - a_cpu.mean().item()) < 1e-4, "Mean mismatch"
    assert abs(x.item() - a_cpu.max().item()) < 1e-4, "Max mismatch"
    assert abs(n.item() - a_cpu.min().item()) < 1e-4, "Min mismatch"
    print("  PASSED [OK]")


if __name__ == "__main__":
    print("=" * 60)
    print("PyTorch XPU Basic Sanity Test")
    print("Target: Intel Arc B390 (XE3 PTL)")
    print("=" * 60)
    print()

    total_start = time.time()

    test_device_detection()
    test_tensor_creation()
    test_basic_arithmetic()
    test_matmul()
    test_softmax()
    test_reductions()

    total_time = time.time() - total_start

    print()
    print("=" * 60)
    print(f"All 6 tests PASSED! (total: {total_time:.1f}s)")
    print("=" * 60)
