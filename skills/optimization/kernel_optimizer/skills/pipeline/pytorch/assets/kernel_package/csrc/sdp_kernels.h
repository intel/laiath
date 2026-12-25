// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
// DLL import declarations for doubleGRF kernels (built into esimd.unify.lgrf.dll)
// The PYD links against these imports via the static import library.

#include <sycl/sycl.hpp>

extern "C" {
    void __declspec(dllimport)
    fma_reduce_esimd(sycl::queue& q, const float* a, const float* b,
                     const float* c, float* result, int N);
}
