// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD DLL source — compiled with doubleGRF flag
// Exports register-intensive kernels that benefit from 16KB GRF per thread.
#define BUILD_ESIMD_KERNEL_LIB
#include "esimd_kernel_api.h"
#include "single_kernels/fma_reduce_kernel.h"
#include <sycl/sycl.hpp>

extern "C" {

ESIMD_API void fma_reduce_esimd(sycl::queue& q, const float* a, const float* b,
                                const float* c, float* result, int N) {
    run_fma_reduce(q, a, b, c, result, N);
}

}
