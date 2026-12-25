// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shared helper for run-to-run (R2R) determinism tests.
//!
//! This module is included via `#[path = "r2r_util.rs"] mod r2r_util;` in test
//! files that need R2R bit-exact comparison.

/// Assert that a kernel launch produces bit-identical output across `runs`
/// consecutive invocations.
///
/// # CRITICAL invariant — residue preservation
///
/// The `launch` closure MUST allocate its output device buffer **once** before
/// calling `assert_r2r_bitexact`, and MUST NOT zero or re-upload zeros to the
/// output buffer between runs. Zeroing between runs scrubs the
/// stale register/SLM residue that the R2R bug depends on, producing a
/// false-negative: the test would pass even on a buggy kernel.
///
/// Correct pattern:
/// ```text
/// let d_out = gpu.alloc::<f32>(n).expect("alloc");
/// // d_out is intentionally NOT zeroed here
/// assert_r2r_bitexact(8, || {
///     unsafe { kernel(d_in.as_ptr(), d_out.as_mut_ptr(), n as i32) };
///     let mut h = vec![0u8; n * 4];
///     d_out.copy_to_host(unsafe {
///         std::slice::from_raw_parts_mut(h.as_mut_ptr() as *mut f32, n)
///     }).expect("d2h");
///     h
/// });
/// ```
pub fn assert_r2r_bitexact<F: FnMut() -> Vec<u8>>(runs: usize, mut launch: F) {
    assert!(runs >= 2, "R2R test needs at least 2 runs");
    let run0 = launch();
    for i in 1..runs {
        let runi = launch();
        assert_eq!(
            run0.len(),
            runi.len(),
            "R2R run {i}: output length changed ({} vs {})",
            run0.len(),
            runi.len(),
        );
        for (byte_idx, (&b0, &bi)) in run0.iter().zip(runi.iter()).enumerate() {
            if b0 != bi {
                panic!(
                    "R2R non-determinism at run {i}, byte {byte_idx}: \
                     run0=0x{b0:02x} run{i}=0x{bi:02x}"
                );
            }
        }
    }
}
