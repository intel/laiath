# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Kernel Integration Test — verifies that the SYCL ESIMD custom kernel
extension can be loaded and that vector_add produces correct results on XPU.

Usage:
    Windows: launch_pytorch_xpu.bat test_kernel_integration.py
    Linux:   launch_env.sh test_kernel_integration.py
"""
import os
import sys
import torch

# Add the kernel_package/python to path
_skill_dir = os.path.dirname(os.path.abspath(__file__))
_kernel_pkg = os.path.join(_skill_dir, "kernel_package", "python")
if os.path.isdir(_kernel_pkg):
    sys.path.insert(0, _kernel_pkg)

# Add oneAPI DLL directories (Windows-only; no-op on Linux via the
# hasattr guard — Linux resolves the .so via rpath/LD_LIBRARY_PATH)
_oneapi = os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI")
for _d in [os.path.join(_oneapi, "compiler", "2026.1", "bin"),
           os.path.join(_oneapi, "2026.1", "bin")]:
    if os.path.isdir(_d) and hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(_d)


def test_import():
    """Test that the extension module can be imported."""
    import sycl_kernels._ext as ext
    print("[1] Extension import: OK")


def test_vector_add_correctness():
    """Test that vector_add produces correct results."""
    import sycl_kernels._ext as ext

    N = 1024 * 1024  # 1M elements
    a_cpu = torch.randn(N, dtype=torch.float32)
    b_cpu = torch.randn(N, dtype=torch.float32)
    expected = a_cpu + b_cpu

    a_xpu = a_cpu.to("xpu")
    b_xpu = b_cpu.to("xpu")

    # Warmup (JIT)
    _ = ext.vector_add(a_xpu[:1000], b_xpu[:1000])

    # Test
    c_xpu = ext.vector_add(a_xpu, b_xpu)
    max_err = (c_xpu.cpu() - expected).abs().max().item()
    assert max_err < 1e-5, f"Max error {max_err} exceeds threshold"
    print(f"[2] Correctness: OK (max error = {max_err:.2e})")


def test_vector_add_perf():
    """Quick performance check."""
    import sycl_kernels._ext as ext

    N = 32 * 1024 * 1024  # 32M elements = 128 MB
    a = torch.randn(N, dtype=torch.float32, device="xpu")
    b = torch.randn(N, dtype=torch.float32, device="xpu")

    for _ in range(5):
        _ = ext.vector_add(a, b)
    torch.xpu.synchronize()

    start = torch.xpu.Event(enable_timing=True)
    end = torch.xpu.Event(enable_timing=True)
    iters = 20

    start.record()
    for _ in range(iters):
        _ = ext.vector_add(a, b)
    end.record()
    torch.xpu.synchronize()

    elapsed_ms = start.elapsed_time(end) / iters
    bw = (N * 4 * 3) / (elapsed_ms / 1000) / 1e9
    print(f"[3] Performance: {elapsed_ms:.3f} ms/iter, {bw:.1f} GB/s")


if __name__ == "__main__":
    print("=" * 60)
    print("Kernel Integration Test")
    print(f"Device: {torch.xpu.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print("=" * 60)

    test_import()
    test_vector_add_correctness()
    test_vector_add_perf()

    print("All kernel integration tests PASSED")
