// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Real-hardware sysman frequency test.
//!
//! Runs only on Windows builds. Validates that
//! `SysmanContext::snapshot().frequency.gpu().actual_mhz` actually
//! varies across the sampling window — a static value indicates the
//! driver is reporting a frequency cap rather than runtime telemetry,
//! which would make the per-request histogram surface useless.
//!
//! `#[ignore]` by default because:
//!   1. CI agents without a real Intel GPU will fail
//!      `SysmanContext::new` and the `assert!(varies)` post-check
//!      would also fail (only one bucket gets sampled if freq is
//!      pinned).
//!   2. Even on a real LNL/PTL agent, freq variation requires GPU
//!      activity — pure idle has only the desktop compositor's
//!      occasional ticks. We trigger a small CPU-side load with
//!      `cargo check` from the prior LNL probe; here we lean on
//!      whatever the running system happens to do during the 10 s
//!      window.
//!
//! Run manually pre-merge on LNL with:
//!     cargo test -p laiath-kernels --test sysman_freq_real_hw \
//!         -- --ignored --nocapture
//!
//! Pass criterion: ≥ 2 distinct GPU `actual_mhz` values across 100
//! samples (10 s × 100 ms cadence). If the test sees only a constant,
//! sysman is broken in this driver/build pair and the freq surface
//! must NOT ship.

#![cfg(target_os = "windows")]

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use laiath_kernels::sysman::SysmanContext;

#[test]
#[ignore = "real-hw — run manually on LNL/PTL with --ignored"]
fn gpu_freq_actually_varies() {
    let ctx = match SysmanContext::new() {
        Ok(c) => c,
        Err(e) => panic!(
            "SysmanContext::new failed (no Intel GPU? non-Windows agent?): {e}"
        ),
    };

    let mut distinct: BTreeSet<u64> = BTreeSet::new();
    let mut min_mhz = f64::INFINITY;
    let mut max_mhz = f64::NEG_INFINITY;
    let mut samples = 0usize;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(10) {
        let snap = ctx.snapshot();
        let Some(freq) = snap.frequency else {
            panic!("frequency subsystem absent — driver did not enumerate it");
        };
        let Some(gpu) = freq.gpu() else {
            panic!("no GPU frequency domain on device[0]");
        };
        if gpu.actual_mhz.is_finite() && gpu.actual_mhz > 0.0 {
            samples += 1;
            distinct.insert(gpu.actual_mhz.to_bits());
            min_mhz = min_mhz.min(gpu.actual_mhz);
            max_mhz = max_mhz.max(gpu.actual_mhz);
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    eprintln!(
        "[sysman_freq] samples={samples}, distinct={}, min={:.1} MHz, max={:.1} MHz",
        distinct.len(),
        min_mhz,
        max_mhz,
    );
    assert!(samples >= 50, "expected ≥ 50 samples in 10 s; got {samples}");
    assert!(
        distinct.len() >= 2,
        "GPU actual_mhz never moved across {samples} samples — \
         sysman appears to be reporting a constant cap rather than \
         runtime telemetry. Verified on LNL Arc 130V (probe v1, \
         2026-06-01) that this should fluctuate; if this test fails, \
         the driver/build pair on this machine is reporting a static \
         value and the freq surface should not ship."
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
