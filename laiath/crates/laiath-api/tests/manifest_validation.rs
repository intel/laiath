// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! γ-7: Manifest-side boundary tests (path-traversal hardening +
//! engine_id mismatch).
//!
//! These complement the engine-side boundary suite in
//! `laiath-engine/tests/boundary.rs`.

#![cfg(test)]

use std::io::Write;

use laiath_api::engine_loader::{load_manifest, ManifestError};

fn write(path: &std::path::Path, body: &str) {
    let mut f = std::fs::File::create(path).expect("create tmp");
    f.write_all(body.as_bytes()).expect("write tmp");
}

#[test]
fn rejects_path_with_double_dot() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("engines.toml");
    write(
        &manifest,
        r#"
            default = "evil"
            [engines.evil]
            path = "../../sneaky.dll"
            description = "should reject"
        "#,
    );
    let err = load_manifest(Some(&manifest), dir.path()).unwrap_err();
    assert!(matches!(err, ManifestError::PathEscape { .. }));
}

#[test]
fn rejects_unknown_default() {
    let dir = tempfile::tempdir().unwrap();
    let dll_path = dir.path().join("real.dll");
    write(&dll_path, "fake-but-exists");

    let manifest = dir.path().join("engines.toml");
    write(
        &manifest,
        r#"
            default = "ghost"
            [engines.real]
            path = "real.dll"
            description = "exists but no default"
        "#,
    );
    let err = load_manifest(Some(&manifest), dir.path()).unwrap_err();
    assert!(matches!(err, ManifestError::UnknownDefault(_)));
}

#[test]
fn missing_path_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("engines.toml");
    write(
        &manifest,
        r#"
            [engines.ghost]
            path = "ghost.dll"
            description = "file does not exist"
        "#,
    );
    let err = load_manifest(Some(&manifest), dir.path()).unwrap_err();
    assert!(matches!(err, ManifestError::PathMissing { .. }));
}

#[test]
fn zero_config_fallback_with_single_dll_succeeds() {
    let dir = tempfile::tempdir().unwrap();
    let dll_path = dir.path().join("laiath_engine_solo.dll");
    write(&dll_path, "fake-but-exists");
    let m = load_manifest(None, dir.path()).unwrap();
    assert!(m.engines.contains_key("default"));
    assert_eq!(m.default.as_deref(), Some("default"));
}

#[test]
fn zero_config_fallback_ambiguous_with_two_dlls_rejected() {
    let dir = tempfile::tempdir().unwrap();
    write(&dir.path().join("laiath_engine_a.dll"), "x");
    write(&dir.path().join("laiath_engine_b.dll"), "x");
    let err = load_manifest(None, dir.path()).unwrap_err();
    assert!(matches!(err, ManifestError::AmbiguousZeroConfig(_)));
}

#[test]
fn zero_config_fallback_no_dlls_returns_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let err = load_manifest(None, dir.path()).unwrap_err();
    assert!(matches!(err, ManifestError::NotFound));
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
