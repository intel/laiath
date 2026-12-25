// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// shim for moe-routing/assets/moe_sigmoid_topk.h outside its extension build
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;
