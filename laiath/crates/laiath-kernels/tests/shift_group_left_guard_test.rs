// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Host-side regression lint: count `sycl::shift_group_left` uses in the SYCL
//! source files and assert the count stays at 1 (the known-unfixed site in
//! `laiath_dot_sigmoid`).
//!
//! This test requires no GPU and runs under `cargo test -p laiath-kernels`
//! (no `--features sycl` needed). It is Track-A CI coverage for the R2R
//! determinism harness (design-doc §3).
//!
//! Run: cargo test -p laiath-kernels --test shift_group_left_guard_test -- --nocapture

fn count_shift_group_left_uses(src: &str) -> usize {
    src.lines()
        .filter(|line| {
            let trimmed = line.trim();
            // Ignore comment lines (// or * as in Doxygen/block comments).
            if trimmed.starts_with("//") || trimmed.starts_with('*') {
                return false;
            }
            trimmed.contains("shift_group_left(")
        })
        .count()
}

#[test]
fn shift_group_left_count_stays_at_one() {
    // Embedded at compile time via include_str! (not read at runtime via
    // CARGO_MANIFEST_DIR) so this test's prebuilt exe runs correctly under
    // the "prebuild-in-CI, run-in-nightly" pipeline, where the exe executes
    // on a different node/workspace path than it was compiled on.
    let files = [
        ("sycl/element_wise.cpp", include_str!("../sycl/element_wise.cpp")),
        (
            "sycl/element_wise_int4.cpp",
            include_str!("../sycl/element_wise_int4.cpp"),
        ),
    ];

    let mut total = 0usize;
    for (name, src) in &files {
        let count = count_shift_group_left_uses(src);
        println!("{name}: {count} shift_group_left use(s)");
        total += count;
    }

    println!("Total shift_group_left uses: {total} (expected <= 1)");

    assert!(
        total <= 1,
        "New sycl::shift_group_left use detected — undefined out-of-range-lane behavior \
         (R2R bug, PR #846). Use permute_group_by_xor. \
         Known-unfixed site: laiath_dot_sigmoid (issue #899). \
         Found {total} uses, expected <= 1."
    );

    println!("*** PASS (shift_group_left guard) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
