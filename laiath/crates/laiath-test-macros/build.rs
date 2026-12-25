// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// build.rs for laiath-test-macros.
//
// Stages `test_markers.yaml` into `OUT_DIR` so the proc-macro can
// `include_str!(concat!(env!("OUT_DIR"), "/test_markers.yaml"))` without
// reaching outside the crate at expansion time.
//
// The marker vocabulary lives at `workloads/test_markers.yaml`.
// Override via LAIATH_MARKERS_PATH if needed.
//
// `cargo:rerun-if-changed` ensures any edit to the marker schema triggers a
// proc-macro rebuild, which closes red-team #1 (silent stale validation).
//
// Override path with the env var `LAIATH_MARKERS_PATH` for vendored / out-of-
// tree builds (the relative-path scheme is unsupported under `cargo package`,
// hence `publish = false` in Cargo.toml; see plan §4 cargo-package portability).

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    // From `laiath/crates/laiath-test-macros/` up to repo root then into workloads/.
    let default_path = format!("{manifest}/../../../workloads/test_markers.yaml");
    let yaml_path =
        std::env::var("LAIATH_MARKERS_PATH").unwrap_or(default_path);

    println!("cargo:rerun-if-changed={yaml_path}");
    println!("cargo:rerun-if-env-changed=LAIATH_MARKERS_PATH");

    let out = std::env::var("OUT_DIR").expect("OUT_DIR");
    let dest = format!("{out}/test_markers.yaml");
    std::fs::copy(&yaml_path, &dest).unwrap_or_else(|e| {
        panic!(
            "laiath-test-macros build.rs: failed to copy `{yaml_path}` -> `{dest}`: {e}\n\
             Hint: set LAIATH_MARKERS_PATH to an absolute path for out-of-tree builds."
        )
    });
}
