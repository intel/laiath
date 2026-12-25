// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! The NPU manifest fragment (`laiath/engines.npu.toml`) appended to the
//! default `engines.toml`: selection cascade stays on `laiath` unless
//! `--engine npu` is given (plan.md 4.4, R2/R3).

use laiath_api::engine_loader::load_manifest;
use laiath_api::engine_select::{select, SelectionSource};

const BASE: &str = include_str!("../../../engines.toml");
const FRAGMENT: &str = include_str!("../../../engines.npu.toml");

fn combined() -> String {
    let mut t = BASE.to_owned();
    if !t.ends_with('\n') {
        t.push('\n');
    }
    t.push('\n');
    t.push_str(FRAGMENT);
    t
}

/// Write `text` as engines.toml next to placeholder dlls for every entry
/// (every entry path must exist, engine_loader validate_entry).
fn load(text: &str) -> (tempfile::TempDir, laiath_api::engine_loader::EngineManifest) {
    let dir = tempfile::tempdir().unwrap();
    for f in ["laiath_engine.dll", "laiath_npu_engine.dll"] {
        std::fs::write(dir.path().join(f), b"x").unwrap();
    }
    let p = dir.path().join("engines.toml");
    std::fs::write(&p, text).unwrap();
    let m = load_manifest(Some(&p), dir.path()).expect("manifest loads");
    (dir, m)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn fragment_cascade() {
    let (_d, m) = load(&combined());
    assert_eq!(m.engines.len(), 2);
    assert_eq!(m.default.as_deref(), Some("laiath"));
    assert!(m.engines["npu"].supported_quants.is_empty());

    let s = select(Some("npu"), None, &m).unwrap();
    assert_eq!(s.entry.id, "npu");
    assert_eq!(s.source, SelectionSource::CliFlag);

    let s = select(None, Some("BF16"), &m).unwrap();
    assert_eq!(s.entry.id, "laiath");
    assert_eq!(s.source, SelectionSource::ManifestDefault);

    let s = select(None, Some("Q4_0"), &m).unwrap();
    assert_eq!(s.entry.id, "laiath");
    assert_eq!(s.source, SelectionSource::GgufAutodetect);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn default_manifest_has_one_engine() {
    let (_d, m) = load(BASE);
    assert_eq!(m.engines.len(), 1);
    assert!(m.engines.contains_key("laiath"));
    assert!(select(Some("npu"), None, &m).is_err());
}

mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
