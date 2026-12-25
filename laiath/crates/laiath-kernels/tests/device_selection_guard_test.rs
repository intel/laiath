// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Ratcheting source-guard against new hardcoded GPU device selection in the
//! SYCL layer.
//!
//! WHY: device selection must go through the single chokepoint
//! `laiath_gpu_init(int device_index)` (+ the L0-filtered enumeration FFIs)
//! — see issue #1455. Ad-hoc `sycl::gpu_selector_v` / `default_selector`
//! constructions, or manual "pick index 0" scans of `devices`/`drivers`
//! vectors, bypass that chokepoint and can silently select the wrong GPU
//! (or ignore the L0 filter) on multi-device machines.
//!
//! This test is a pure host-side file scan (`std::fs` only): no GPU, no
//! `sycl` feature required. It runs under a plain `cargo test -p laiath-kernels`.
//!
//! HOW TO UPDATE THE ALLOWLIST: the audit for #1455 found a fixed set of
//! sanctioned/grandfathered call sites (`SELECTOR_ALLOWLIST` below, total 18).
//! These are allowed to keep their *current* count, but counts may only ever
//! be reduced (fixing a fallback site is fine) — never increased, and no new
//! file may be added to the list, without review. If you legitimately need a
//! new sanctioned site or a higher count, update `SELECTOR_ALLOWLIST` in this
//! test as part of a reviewed PR that explains why the chokepoint doesn't
//! apply there.
//!
//! Run: cargo test -p laiath-kernels --test device_selection_guard_test -- --nocapture

/// (file basename, max allowed occurrences of `gpu_selector_v` + `default_selector`).
/// Baseline from the #1455 audit — total 18. Do not add entries or raise
/// counts without review; see module doc above.
const SELECTOR_ALLOWLIST: &[(&str, usize)] = &[
    ("gpu_runtime.cpp", 3),
    ("ffi.h", 2),
    ("vit_flash_attn_noncausal_lgrf.cpp", 1),
    ("sdp_hd512_bf16_causal_lgrf.cpp", 1),
    ("sdp_hd256_bf16io_causal_lgrf.cpp", 1),
    ("sdp_hd256_bf16_causal_lgrf.cpp", 1),
    ("esimd_dpas_moe_ggemm_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q8_0_m_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q6_k_m_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q5k_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q5_k_m_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q4k_lgrf.cpp", 1),
    ("esimd_dpas_ggemv_q4_k_m_lgrf.cpp", 1),
    ("esimd_dpas_ggemm_q4k_lgrf.cpp", 1),
    ("dpas_rc6_ult.cpp", 1),
];

/// `(basename, contents)` for every `*.cpp`/`*.h`/`*.hpp` file directly inside
/// the sycl dir (the tree is flat). Embedded at compile time by `build.rs`
/// (not read at runtime via CARGO_MANIFEST_DIR) so this test's prebuilt exe
/// runs correctly under the "prebuild-in-CI, run-in-nightly" pipeline, where
/// the exe executes on a different node/workspace path than it was built on.
fn sycl_source_files() -> Vec<(String, String)> {
    const SOURCES: &[(&str, &str)] = include!(concat!(env!("OUT_DIR"), "/sycl_sources.rs"));
    let out: Vec<(String, String)> = SOURCES
        .iter()
        .map(|(n, c)| (n.to_string(), c.to_string()))
        .collect();
    assert!(
        !out.is_empty(),
        "no sycl source files embedded — sycl dir layout changed?"
    );
    out
}

fn count_selector_uses(src: &str) -> usize {
    src.matches("gpu_selector_v").count() + src.matches("default_selector").count()
}

#[test]
fn no_new_default_device_selector() {
    let files = sycl_source_files();

    let mut failures = Vec::new();
    let mut total = 0usize;

    for (name, src) in &files {
        let count = count_selector_uses(src);
        if count == 0 {
            continue;
        }
        total += count;

        match SELECTOR_ALLOWLIST.iter().find(|(f, _)| *f == name) {
            None => {
                failures.push(format!(
                    "{name}: found {count} occurrence(s) of gpu_selector_v/default_selector, \
                     but this file is NOT in SELECTOR_ALLOWLIST (expected 0). \
                     Route device selection through laiath_gpu_init(device_index); \
                     if this is a legitimate sanctioned site, update SELECTOR_ALLOWLIST \
                     in this test (with review)."
                ));
            }
            Some((_, max)) if count > *max => {
                failures.push(format!(
                    "{name}: found {count} occurrence(s) of gpu_selector_v/default_selector, \
                     exceeding allowed max of {max}. \
                     Route device selection through laiath_gpu_init(device_index); \
                     if this is a legitimate sanctioned site, update SELECTOR_ALLOWLIST \
                     in this test (with review)."
                ));
            }
            Some(_) => {
                // At or below allowed max — OK (decreases are welcome).
            }
        }
    }

    println!("Total gpu_selector_v/default_selector uses: {total}");

    assert!(
        failures.is_empty(),
        "device_selection_guard: new/excess hardcoded device selector(s) detected:\n{}",
        failures.join("\n")
    );

    println!("*** PASS (no_new_default_device_selector) ***");
}

/// Returns true if `line` contains a "pick the first device" pattern:
/// `devices[0]`, `drivers[0]` (optional whitespace inside the brackets), or
/// `get_devices(...)` immediately followed by `[0]`/`.at(0)`.
fn line_has_first_device_pick(line: &str) -> bool {
    if contains_index_zero(line, "devices") || contains_index_zero(line, "drivers") {
        return true;
    }

    // get_devices(...)[0] or get_devices(...).at(0)
    let mut search_from = 0usize;
    while let Some(rel) = line[search_from..].find("get_devices(") {
        let call_start = search_from + rel;
        let after_open = call_start + "get_devices(".len();
        // find matching close paren
        let mut depth = 1i32;
        let mut idx = after_open;
        let bytes = line.as_bytes();
        while idx < bytes.len() && depth > 0 {
            match bytes[idx] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            idx += 1;
        }
        if depth == 0 {
            let rest = line[idx..].trim_start();
            if rest.starts_with("[0]") || rest.starts_with(".at(0)") {
                return true;
            }
        }
        search_from = call_start + "get_devices(".len();
    }

    false
}

/// Checks for `<name>` followed by optional whitespace, `[`, optional
/// whitespace, `0`, optional whitespace, `]`.
fn contains_index_zero(line: &str, name: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(rel) = line[search_from..].find(name) {
        let start = search_from + rel;
        let after_name = start + name.len();
        let rest = line[after_name..].trim_start();
        if let Some(rest) = rest.strip_prefix('[') {
            let rest = rest.trim_start();
            if let Some(rest) = rest.strip_prefix('0') {
                let rest = rest.trim_start();
                if rest.starts_with(']') {
                    return true;
                }
            }
        }
        search_from = after_name;
    }
    false
}

#[test]
fn no_first_device_index_pick() {
    let files = sycl_source_files();

    let mut offenses = Vec::new();

    for (name, src) in &files {
        for (i, line) in src.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") || trimmed.starts_with('*') {
                continue;
            }
            if line_has_first_device_pick(line) {
                offenses.push(format!("{name}:{}: {}", i + 1, trimmed));
            }
        }
    }

    assert!(
        offenses.is_empty(),
        "device_selection_guard: first-device index pick(s) detected (would silently \
         choose the wrong GPU) — index into the L0-filtered device list via \
         laiath_gpu_init(device_index) / laiath_gpu_enumerate_device instead of \
         picking the first device.\n{}",
        offenses.join("\n")
    );

    println!("*** PASS (no_first_device_index_pick) ***");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
