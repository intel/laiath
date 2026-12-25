// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Host-side wrapper: PyTorch Tensor -> SYCL queue -> ESIMD kernel
// Standard-GRF kernels compiled directly into PYD via add_sycl_to_target.

#include <torch/extension.h>
#include <sycl/sycl.hpp>
#include "utils.h"                 // getCurrentXPUStream helper
#include "../lgrf_uni/single_kernels/vector_add_kernel.h"

// ── Standard GRF kernel: vector_add ──────────────────────────────────────────

torch::Tensor vector_add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.device().is_xpu(), "a must be on XPU");
    TORCH_CHECK(b.device().is_xpu(), "b must be on XPU");
    TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "a must be float32");
    TORCH_CHECK(b.dtype() == torch::kFloat32, "b must be float32");

    auto c = torch::empty_like(a);
    int N = static_cast<int>(a.numel());

    sycl::queue& q = getCurrentXPUStream(a.device().index());

    run_vector_add(q,
                   a.data_ptr<float>(),
                   b.data_ptr<float>(),
                   c.data_ptr<float>(),
                   N);

    return c;
}
