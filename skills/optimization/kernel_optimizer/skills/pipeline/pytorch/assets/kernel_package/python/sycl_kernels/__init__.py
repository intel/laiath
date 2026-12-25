# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
sycl_kernels - PyTorch SYCL ESIMD kernel extension for Intel XPU.

Provides:
  - vector_add: Standard GRF element-wise vector addition

Usage:
    import sys
    sys.path.insert(0, '<path-to>/kernel_package/python')
    import sycl_kernels._ext as ext
    c = ext.vector_add(a_xpu, b_xpu)

Windows: run via launch_pytorch_xpu.bat (oneAPI DLLs on PATH).
Linux: run via launch_env.sh (torch mode — pip runtime libs; the .so's
oneAPI deps resolve via the env torch is linked against).
"""
import os
import sys

# Ensure the package directory is on the extension search path
_dir = os.path.dirname(__file__)
if _dir not in sys.path:
    sys.path.insert(0, _dir)
# Windows-only: extend the DLL search path. On Linux this is a no-op
# (hasattr guard) — the loader finds the .so via rpath/LD_LIBRARY_PATH.
if hasattr(os, 'add_dll_directory'):
    try:
        os.add_dll_directory(_dir)
    except Exception:
        pass

# Import the native extension
from . import _ext

__all__ = ["_ext"]
