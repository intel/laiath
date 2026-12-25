// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// int4-pure add-on: exports the active SYCL queue pointer for the
// LGRF satellite DLL (esimd_dpas_moe_ggemm_lgrf.cpp) so it can share
// the main DLL's queue without re-initialising the device.

#include <sycl/sycl.hpp>
#include <cstdio>
#include "ffi.h"

// Defined in gpu_runtime.cpp; returns the current g_active_queue reference.
extern sycl::queue& get_queue();

extern "C" LAIATH_API
void* laiath_get_active_queue_ptr(void) {
    // &ref -> pointer to the same sycl::queue g_active_queue points at.
    return reinterpret_cast<void*>(&get_queue());
}
