# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""XPU shim for flashinfer.testing — the flashinfer-bench harness's only
external flashinfer dependency (bench/timing.py imports
`bench_gpu_time_with_cupti` from here).

Why a shim: flashinfer-python's real wheels are CUDA-only — importing the
package touches torch.cuda at module scope and asserts on a PyTorch XPU
build ("Torch not compiled with CUDA enabled"). CUPTI does not exist on
XPU, so the honest XPU timing primitive is torch.xpu.Event; this shim
implements the same contract (a list of per-iteration ms values, median
taken by the caller) on top of it.

Installation (per env):
  pip uninstall flashinfer-python -y
  cp -r skills/pipeline/pytorch/assets/flashinfer_xpu_shim/flashinfer \
        <python_env>/lib/python3.12/site-packages/
"""
from __future__ import annotations

from typing import Any, Callable, List

import torch

# --- neutralize torch.cuda.device(...) context usage ------------------------
# bench/timing.py wraps the call in `with torch.cuda.device(device)`; on an
# XPU-only torch this asserts. Device selection on XPU is env-driven
# (ZE_AFFINITY_MASK), so a no-op context manager is the correct adaptation.
if hasattr(torch, "cuda") and not torch.cuda.is_available():

    class _XpuDeviceContext:  # type: ignore[no-redef]
        def __init__(self, device: Any) -> None:
            pass

        def __enter__(self) -> "_XpuDeviceContext":
            return self

        def __exit__(self, *exc: Any) -> bool:
            return False

    torch.cuda.device = _XpuDeviceContext  # type: ignore[assignment]


def bench_gpu_time_with_cupti(
    fn: Callable,
    dry_run_iters: int = 10,
    repeat_iters: int = 100,
    input_args: tuple = (),
    cold_l2_cache: bool = True,
    use_cuda_graph: bool = False,
) -> List[float]:
    """Time fn(*input_args) on the XPU device; returns per-iteration ms.

    Matches flashinfer.testing.bench_gpu_time_with_cupti's call contract
    (keyword args fn/dry_run_iters/repeat_iters/input_args/cold_l2_cache/
    use_cuda_graph) — use_cuda_graph is unsupported on XPU and ignored.
    cold_l2_cache is also unsupported (no flush knob on XPU); iterations
    run back-to-back.
    """
    device = "xpu"
    for _ in range(dry_run_iters):
        fn(*input_args)
    torch.xpu.synchronize(device)

    times: List[float] = []
    for _ in range(repeat_iters):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn(*input_args)
        end.record()
        torch.xpu.synchronize(device)
        times.append(start.elapsed_time(end))
    return times
