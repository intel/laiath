// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Real-hardware sysman memory-state + bandwidth test.
//!
//! Mirrors `sysman_freq_real_hw.rs`. Validates that
//! `SysmanContext::snapshot().memory_state` is internally consistent on
//! a board that actually enumerates a memory module (used ≤ total, total
//! non-zero), and — when the module supports `zesMemoryGetBandwidth` —
//! that the cumulative read/write counters MOVE across the window (a
//! static counter means the driver isn't sampling real traffic).
//!
//! `#[ignore]` by default because:
//!   1. CI agents without a real Intel GPU will fail `SysmanContext::new`.
//!   2. Intel single-iGPU laptops (LNL/PTL) typically enumerate NO memory
//!      module at all (system DRAM controller, not a discrete module —
//!      sysman declines to enumerate it), so `memory_state` is `None`.
//!      On those boards this test SKIPS with a clear message rather than
//!      failing — there is nothing to validate. It only asserts on a
//!      board that does expose a module (discrete Arc dGPU).
//!
//! Run manually pre-merge on hardware with:
//!     cargo test -p laiath-kernels --test sysman_memory_real_hw \
//!         -- --ignored --nocapture

#![cfg(target_os = "windows")]

use std::time::{Duration, Instant};

use laiath_kernels::sysman::SysmanContext;

#[test]
#[ignore = "real-hw — run manually on a board with an enumerable memory module"]
fn gpu_memory_state_consistent_and_bandwidth_moves() {
    let ctx = match SysmanContext::new() {
        Ok(c) => c,
        Err(e) => panic!(
            "SysmanContext::new failed (no Intel GPU? non-Windows agent?): {e}"
        ),
    };

    // First snapshot — establish whether this board even enumerates a
    // memory module. iGPU: None → skip (nothing to test, not a failure).
    let first = ctx.snapshot();
    let Some(ref mem0) = first.memory_state else {
        eprintln!(
            "[sysman_mem] no memory module enumerated on this device \
             (expected on Intel iGPU — system DRAM, not a discrete module). \
             SKIPPING — nothing to validate."
        );
        return;
    };

    eprintln!(
        "[sysman_mem] modules={}, total={:?} bytes, free={:?} bytes, used={:?} bytes",
        mem0.modules.len(),
        mem0.total_bytes,
        mem0.free_bytes,
        mem0.used_bytes(),
    );

    // State consistency: when total / free are reported, used ≤ total and
    // total must be non-zero (a real module has capacity).
    if let (Some(total), Some(free)) = (mem0.total_bytes, mem0.free_bytes) {
        assert!(total > 0, "enumerated memory module reports total=0 bytes");
        assert!(
            free <= total,
            "free ({free}) > total ({total}) — sysman state self-inconsistent"
        );
        let used = total - free;
        assert!(
            used <= total,
            "used ({used}) > total ({total}) — impossible"
        );
    }

    // Bandwidth: only validate if at least one module reports a bandwidth
    // sample. Sample the counters across a 5 s window and require the
    // cumulative read+write to advance (real traffic). If the board
    // reports state but not bandwidth, skip the bandwidth assertion.
    let module_has_bw = mem0.modules.iter().any(|m| m.bandwidth.is_some());
    if !module_has_bw {
        eprintln!("[sysman_mem] no module exposes zesMemoryGetBandwidth — skipping bandwidth check");
        return;
    }

    let sum_counters = |snap: &laiath_kernels::sysman::SysmanSnapshot| -> u128 {
        snap.memory_state
            .as_ref()
            .map(|m| {
                m.modules
                    .iter()
                    .filter_map(|md| md.bandwidth)
                    .map(|b| b.read_counter as u128 + b.write_counter as u128)
                    .sum()
            })
            .unwrap_or(0)
    };

    let start_counters = sum_counters(&first);
    let mut last_counters = start_counters;
    let mut moved = false;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
        let snap = ctx.snapshot();
        let now = sum_counters(&snap);
        // `!=` (not `>`) so a 32-bit rollover still counts as movement.
        if now != last_counters {
            moved = true;
        }
        last_counters = now;
    }

    eprintln!(
        "[sysman_mem] bandwidth counters: start={start_counters}, end={last_counters}, moved={moved}"
    );
    assert!(
        moved,
        "memory bandwidth read+write counters never changed across 5 s — \
         driver appears not to be sampling real traffic, or the counter is \
         pinned. The bandwidth surface should not be trusted on this board."
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
