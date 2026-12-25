// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Multi-card SYCL kernels for LAIATH (2-card TP / EP).
//
// The kernels live in sycl/ and are built by build.rs into ONE shared library,
// `laiath_mc_kernels` (Windows .dll + import lib, Linux .so), linked against
// the single-card `laiath_kernels` library. Without the "sycl" feature nothing
// is compiled or linked.

// Level Zero peer-push primitive and per-card context (sycl/mc_peer.cpp, KD1; moved from laiath-kernels in KDLL-1b3).
#[cfg(feature = "sycl")]
pub mod mc_peer;

// Forks of the qwen4moe kernels at their per-card TP2 / EP shapes (sycl/mc_qwen4moe_*.cpp, KDLL-2a..2d). The shape
// constants and helpers are always present; the FFI entries need the "sycl" feature.
pub mod qwen4moe_mc;
