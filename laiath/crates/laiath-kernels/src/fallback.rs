// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ESIMD -> scalar kernel fallback counter (K-084 (cache-observability — deleted, no replacement, issue #1177) §7).
//
// The counters live in C++ (`sycl/gpu_runtime.cpp`) — the 5 ESIMD fallback
// sites are in C++ kernels and call `laiath_kernel_fallback_event` directly
// within the same DLL. Rust just exposes a snapshot reader for the
// /v1/metrics endpoint. This preserves the natural Rust→C++ call direction
// and avoids the C→Rust layering inversion (the C++ DLL is built standalone
// by icpx before the Rust rlib exists, so direct C++→Rust links fail with
// LNK2019).

#[cfg(feature = "sycl")]
unsafe extern "C" {
    fn laiath_kernel_fallback_snapshot(out: *mut u64);
}

/// Initialise the fallback counter subsystem. Kept for API compatibility
/// with previous Rust-side ownership; under the C++-owned design this is
/// a no-op (`std::atomic<uint64_t>` is zero-initialised at DLL load).
/// Safe to call multiple times from any thread.
pub fn init() {}

/// Snapshot of `(esimd_unsupported, esimd_alignment, esimd_shape, total)`.
/// Calls into the C++ DLL when the `sycl` feature is enabled; returns all
/// zeros otherwise (mock-kernels build has no real fallback events).
#[cfg(feature = "sycl")]
pub fn snapshot() -> (u64, u64, u64, u64) {
    let mut buf = [0u64; 4];
    // SAFETY: `laiath_kernel_fallback_snapshot` writes exactly 4 u64 values
    // into the buffer (see `sycl/gpu_runtime.cpp`). The pointer is to a
    // locally-owned stack array of the correct length.
    unsafe { laiath_kernel_fallback_snapshot(buf.as_mut_ptr()); }
    (buf[0], buf[1], buf[2], buf[3])
}

#[cfg(not(feature = "sycl"))]
pub fn snapshot() -> (u64, u64, u64, u64) {
    (0, 0, 0, 0)
}
