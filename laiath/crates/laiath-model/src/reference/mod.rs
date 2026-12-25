// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// CPU reference implementations for kernel correctness validation.
// These are naive, correct-by-construction implementations.
// SYCL kernels are validated against these.

pub mod attention;
pub mod dequant;
pub mod elementwise;
pub mod gated_delta_net;
pub mod moe;
pub mod turboquant;
pub mod quant;
pub mod oscar;
pub mod oscar_rotation_io;
