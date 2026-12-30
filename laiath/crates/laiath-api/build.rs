// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Copies the workspace `engines.toml` next to the produced `laiath-api`
// exe at build time, so a fresh `cargo build --release` ships with a
// runnable artifact (engine_loader.rs probes `<exe-dir>/engines.toml`).
//
// The checked-in manifest uses Windows cdylib names (`laiath_engine.dll`).
// For non-Windows targets each `path = "<stem>.dll"` value is rewritten to
// the target's cdylib naming (`lib<stem>.so` / `lib<stem>.dylib`), so the
// copied manifest points at the file cargo actually produced. Uses
// CARGO_CFG_TARGET_OS (the build *target*), not std::env::consts (the host
// running this script), so cross-compiles are handled correctly.
use std::env;
use std::path::PathBuf;

#[path = "build_support/engines_manifest.rs"]
mod engines_manifest;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // engines.toml at the cargo workspace root: laiath/engines.toml
    let src = manifest
        .parent()
        .and_then(|p| p.parent())
        .expect("crate is at <ws>/crates/<crate>/")
        .join("engines.toml");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // OUT_DIR = <ws>/target/<profile>/build/<crate>-<hash>/out
    let profile_dir = out_dir
        .ancestors()
        .nth(3)
        .expect("OUT_DIR has the expected depth");
    let dst = profile_dir.join("engines.toml");

    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed=build_support/engines_manifest.rs");
    // `dst` is outside OUT_DIR: a later build of the other feature set in the
    // same target dir must see it change and rerun this script (RT-01).
    println!("cargo:rerun-if-changed={}", dst.display());
    let mut text = std::fs::read_to_string(&src)
        .unwrap_or_else(|e| panic!("read {}: {e}", src.display()));
    if env::var_os("CARGO_FEATURE_NPU").is_some() {
        let npu_src = src.with_file_name("engines.npu.toml");
        println!("cargo:rerun-if-changed={}", npu_src.display());
        let frag = std::fs::read_to_string(&npu_src)
            .unwrap_or_else(|e| panic!("read {}: {e}", npu_src.display()));
        if !text.ends_with('\n') {
            text.push('\n');
        }
        text.push('\n');
        text.push_str(&frag);
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let out = engines_manifest::manifest_for_target(&text, &target_os);
    // Write only when the bytes differ, so this unit does not rerun on every
    // build because of its own write.
    let same = std::fs::read(&dst).map(|cur| cur == out.as_bytes()).unwrap_or(false);
    if !same {
        std::fs::write(&dst, out)
            .unwrap_or_else(|e| panic!("write {}: {e}", dst.display()));
    }
    // Resolve `liblaiath_kernels.so` beside the exe without LD_LIBRARY_PATH
    // (same pattern as laiath-multicard-kernels/build.rs:276). Windows has no
    // rpath; it finds DLLs next to the exe already.
    if target_os != "windows" {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
    }
}
