// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// pybind11 entry point — registers custom ops as sycl_kernels._ext
// Usage: from sycl_kernels import _ext; y = _ext.vector_add(a, b)

#include <torch/extension.h>

// Forward declarations from sdp.cpp
torch::Tensor vector_add(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "SYCL ESIMD kernel extension for Intel XPU (XE3 PTL / Arc B390)";

    m.def("vector_add", &vector_add,
          "Element-wise vector addition (standard GRF kernel).\n"
          "  C[i] = A[i] + B[i]\n"
          "All tensors must be on XPU, dtype=float32.");
}
