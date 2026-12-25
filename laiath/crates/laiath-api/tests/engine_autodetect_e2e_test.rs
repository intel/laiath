// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! C3.2c (δ-3.c) — E2E for `probe_gguf_quant` → `engine_select::select`
//! cascade wiring.
//!
//! These tests assert the integration between the GGUF quant probe and
//! the selection cascade as wired in `bin/laiath-api.rs` (DLL-default
//! `main`). The probe itself (byte-level GGUF parsing) is unit-tested
//! in `crates/laiath-api/src/engine_autodetect.rs`; the cascade
//! resolution is unit-tested in `crates/laiath-api/src/engine_select.rs`.
//!
//! What's covered here is the *contract* between the two: feeding the
//! canonical quant strings the probe emits ("Q4_0", "Q4_K_M", ...) into
//! `select` and confirming the engine ids/sources match the production
//! `engines.toml` (Q4_0 → int4_pure via `GgufAutodetect`; Q4_K_M →
//! default via `GgufAutodetect`; probe-miss → manifest default).

#![cfg(test)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use laiath_api::engine_loader::{EngineEntry, EngineManifest};
use laiath_api::engine_select::{select, SelectionSource};

fn entry(id: &str, quants: &[&str]) -> EngineEntry {
    EngineEntry {
        id: id.into(),
        path: PathBuf::from(format!("/fake/{id}.dll")),
        description: String::new(),
        supported_quants: quants.iter().map(|s| (*s).into()).collect(),
        min_abi_version: "0.2".to_owned(),
    }
}

/// Mirrors the production `engines.toml` shipped at the workspace root:
/// `default` claims the Q4_K / Q5_K / Q6_K / Q8_0 mixed quants;
/// `int4_pure` claims Q4_0; `default = "default"` is the fallback.
fn shipped_manifest() -> EngineManifest {
    let mut engines = BTreeMap::new();
    let d = entry(
        "default",
        &["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0"],
    );
    let i = entry("int4_pure", &["Q4_0"]);
    engines.insert(d.id.clone(), d);
    engines.insert(i.id.clone(), i);
    EngineManifest {
        manifest_path: None,
        default: Some("default".into()),
        engines,
    }
}

#[test]
fn q4_0_probe_routes_to_int4_pure_via_autodetect() {
    let m = shipped_manifest();
    // Simulates `probe_gguf_quant(<Q4_0 GGUF>)` → Some("Q4_0").
    let sel = select(None, Some("Q4_0"), &m).unwrap();
    assert_eq!(sel.entry.id, "int4_pure");
    assert_eq!(sel.source, SelectionSource::GgufAutodetect);
}

#[test]
fn q4_k_m_probe_routes_to_default_via_autodetect() {
    let m = shipped_manifest();
    // Simulates `probe_gguf_quant(<Q4_K_M GGUF>)` → Some("Q4_K_M").
    let sel = select(None, Some("Q4_K_M"), &m).unwrap();
    assert_eq!(sel.entry.id, "default");
    assert_eq!(sel.source, SelectionSource::GgufAutodetect);
}

#[test]
fn probe_miss_falls_through_to_manifest_default() {
    // `probe_gguf_quant` returns None when the file is unreadable or
    // the ftype is unknown. Cascade must fall through to manifest
    // default, not error.
    let m = shipped_manifest();
    let sel = select(None, None, &m).unwrap();
    assert_eq!(sel.entry.id, "default");
    assert_eq!(sel.source, SelectionSource::ManifestDefault);
}

#[test]
fn cli_engine_flag_wins_over_probe_result() {
    // Layer 1 (CLI flag) must override layer 2 (probe). Sanity-checks
    // that the wire-site doesn't accidentally let probe_gguf_quant
    // shadow `--engine`.
    let m = shipped_manifest();
    let sel = select(Some("default"), Some("Q4_0"), &m).unwrap();
    assert_eq!(sel.entry.id, "default");
    assert_eq!(sel.source, SelectionSource::CliFlag);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
