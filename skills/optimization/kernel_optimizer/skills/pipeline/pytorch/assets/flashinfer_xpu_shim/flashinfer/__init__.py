# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# XPU shim for the flashinfer-python package (see testing.py).
# The real flashinfer-python wheels are CUDA-only (module-scope torch.cuda
# usage) and cannot import on a PyTorch XPU build; this package provides the
# one symbol the flashinfer-bench harness needs.
