// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic: does dropping a `DeviceArena` actually reclaim device memory,
//! or does freed USM accumulate (the suspected cause of the offload-path OOM
//! in #528)? Allocates + frees a 1 GB arena `N` times sequentially. If frees
//! are not reclaimed, cumulative allocation (N GB) blows past the ~16.4 GB
//! device cap and the run OOMs partway. If reclaim works, all N iterations
//! succeed regardless of N.
//!
//! Run:
//!   cargo test -p laiath-kernels --features sycl --release \
//!     --test device_arena_reclaim -- --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceArena, GpuDevice};

#[test]
fn device_arena_alloc_free_reclaims() {
    let gpu = GpuDevice::init().expect("GPU init");
    let dev_mb = gpu.global_mem_size() / (1024 * 1024);
    eprintln!("[reclaim] device global_mem = {dev_mb} MB");

    // 1 GB per arena; 40 iterations = 40 GB cumulative if leaked (>> device cap).
    let arena_bytes = 1024usize * 1024 * 1024;
    let iters = 40;
    eprintln!("[reclaim] allocating+freeing {arena_bytes} bytes x {iters} (cumulative {} GB if leaked)", iters);

    for i in 0..iters {
        let arena = DeviceArena::new(&gpu, arena_bytes)
            .unwrap_or_else(|e| panic!("[reclaim] alloc FAILED at iter {i}: {e:?} — freed USM is NOT being reclaimed (leak confirmed)"));
        // Touch the arena minimally to ensure the allocation is realized.
        std::hint::black_box(&arena);
        drop(arena);
        if i % 10 == 0 {
            eprintln!("[reclaim] iter {i} ok");
        }
    }
    eprintln!("[reclaim] PASS: {iters} alloc/free cycles survived — DeviceArena reclaims device memory");
}

#[test]
fn device_arena_many_live_small() {
    // The offload/pin paths hold 80+ small arenas LIVE simultaneously (41 soa +
    // 41 kq + perm + global). Total bytes are tiny (~1.5 GB) but the failure is
    // always a 2 MB alloc at the last layer. Hypothesis: the OpenCL USM backend
    // caps the NUMBER of concurrent allocations, not the bytes. Allocate many
    // small arenas and HOLD them to find the count ceiling.
    let gpu = GpuDevice::init().expect("GPU init");
    let small = 2usize * 1024 * 1024; // 2 MB — matches the failing alloc size
    let mut held: Vec<DeviceArena> = Vec::new();
    let max = 4096;
    for i in 0..max {
        match DeviceArena::new(&gpu, small) {
            Ok(a) => held.push(a),
            Err(e) => {
                eprintln!("[many-live] alloc FAILED at #{i} ({} MB total live): {e:?}",
                    i as f64 * 2.0);
                eprintln!("[many-live] => concurrent-allocation COUNT ceiling ~= {i}");
                return;
            }
        }
        if i % 100 == 0 { eprintln!("[many-live] #{i} live ok ({} MB)", i as f64 * 2.0); }
    }
    eprintln!("[many-live] PASS: {max} concurrent 2MB allocs OK — count is not the limit");
}

#[test]
fn device_arena_drain_then_realloc() {
    // Same as above but with an explicit queue drain between free and the next
    // alloc — mirrors the offload-path `gpu.sync()` fix. If THIS passes but the
    // no-drain version fails, the fix is "drain before realloc".
    let gpu = GpuDevice::init().expect("GPU init");
    let arena_bytes = 1024usize * 1024 * 1024;
    let iters = 40;
    for i in 0..iters {
        let arena = DeviceArena::new(&gpu, arena_bytes)
            .unwrap_or_else(|e| panic!("[reclaim+drain] alloc FAILED at iter {i}: {e:?}"));
        std::hint::black_box(&arena);
        drop(arena);
        gpu.sync();
    }
    eprintln!("[reclaim+drain] PASS: {iters} drain+realloc cycles survived");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
