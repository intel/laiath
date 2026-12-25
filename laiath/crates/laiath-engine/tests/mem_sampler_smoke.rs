// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Smoke tests for `engine_mem_sampler` (ABI v0.4 mem_peak_* fields).
//!
//! These exercise the public-but-internal sampler module without
//! requiring an `EngineState` / SYCL queue / GGUF — the sampler is
//! transport-only and lives behind the `engine_mem_sampler` module.
//! We re-import it via the crate's path; the module is `pub(crate)` /
//! private from outside, so we use the crate's compiled rlib path
//! through `laiath_engine::engine_mem_sampler` (declared `pub` for the
//! test build only via the integration-test harness — same trick as
//! the existing `radix_reuse_observability.rs` integration test).
//!
//! If the module visibility flip turns out to be more invasive than
//! desired, this test can be moved to a `#[cfg(test)] mod` inside
//! `engine_mem_sampler.rs` instead.

// The sampler module is `pub` in lib.rs for integration tests.
use laiath_engine::engine_mem_sampler::MemSampler;

use std::time::{Duration, Instant};

#[test]
fn test_mem_sampler_records_some_rss() {
    let handle = MemSampler::start();

    // Allocate ~100 MB on the heap to give the sampler something to see.
    // Use Vec::with_capacity + resize so the OS actually maps the pages
    // (`vec![0u8; N]` zero-initialises, which is sufficient on Linux +
    // Windows to commit the pages — the kernel touches them).
    let mut buf = vec![0u8; 100 * 1024 * 1024];
    // Touch every page so the working-set actually grows on Windows
    // (otherwise the commit charge counts but RSS may not).
    for i in (0..buf.len()).step_by(4096) {
        buf[i] = (i as u8).wrapping_add(1);
    }

    // Wait for at least 2 sampler ticks (>100 ms) so the 50 ms cadence
    // gets a chance to land at least one observation past the alloc.
    std::thread::sleep(Duration::from_millis(150));

    // Keep `buf` alive until after peak() reads.
    let peak = handle.peak();
    // Defeat any optimiser that might want to elide the allocation.
    std::hint::black_box(&buf);

    assert!(
        peak.host_rss_mb > 0,
        "sampler observed host RSS = 0 MB; expected > 0 after 100 MB alloc \
         and 150 ms wait. peak={peak:?}",
    );
}

#[test]
fn test_mem_sampler_thread_terminates() {
    let handle = MemSampler::start();
    // Give the sampler thread a chance to do at least one loop.
    std::thread::sleep(Duration::from_millis(60));

    let t0 = Instant::now();
    let _peak = handle.peak();
    let elapsed = t0.elapsed();

    // peak() must signal stop and join the thread. The 50 ms sleep cadence
    // means worst-case we wait ~50 ms + sample overhead. 200 ms is a
    // generous bound that catches a leaked / never-joined thread.
    assert!(
        elapsed < Duration::from_millis(200),
        "peak() did not join sampler thread within 200 ms (took {elapsed:?}); \
         likely a stop-flag / thread-leak regression",
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
