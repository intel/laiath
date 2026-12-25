// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Helper to get the SYCL queue from a PyTorch XPU device index.

#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

inline sycl::queue& getCurrentXPUStream(int device_index) {
    return c10::xpu::getCurrentXPUStream(device_index).queue();
}
