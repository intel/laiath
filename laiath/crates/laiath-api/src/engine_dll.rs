// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine DLL loader for laiath-api.
//!
//! This module provides a thin handle wrapper around
//! `RootModule::load_from_file` (the abi_stable loader entry point).
//! The api's `main` invokes this after the D-3 selection cascade
//! resolves which cdylib to load.
//!
//! ## Boundary discipline (`docs/architecture/authoritative-architecture.md` §3.10)
//!
//! - We dispatch through `EngineRootRef`'s function pointers (Prefix
//!   struct, abi_stable). We do NOT downcast or peek at engine-side
//!   state.
//! - The loaded library is leaked for process lifetime (TO-14: no
//!   hot-reload). `abi_stable`'s `RootModule::load_from_file` already
//!   uses an internal `OnceLock` so re-loading is a no-op.

use std::path::Path;

use abi_stable::library::{LibraryError, RootModule};

use laiath_engine_abi::EngineRootRef;

use crate::engine_loader::{verify_engine_id, EngineEntry};
use crate::engine_select::{render_log_line, Selection};

#[derive(Debug, thiserror::Error)]
pub enum DllLoadError {
    #[error("abi_stable load failure for engine '{id}' at {path:?}: {source}")]
    Load {
        id: String,
        path: std::path::PathBuf,
        source: LibraryError,
    },
    #[error("engine_id mismatch for {path:?}: {message}")]
    IdMismatch {
        path: std::path::PathBuf,
        message: String,
    },
}

/// Loaded engine handle. Carries the `EngineRootRef` from
/// `abi_stable`; cheap to clone (it's a Prefix-ref + vtable).
#[derive(Clone)]
pub struct LoadedEngine {
    pub id: String,
    pub root: EngineRootRef,
}

/// Load an `EngineEntry` produced by γ-3. Performs the `engine_id`
/// cross-check (D-2 hardening).
#[allow(clippy::result_large_err)] // pub error type; boxing it would change the API
pub fn load_engine(entry: &EngineEntry) -> Result<LoadedEngine, DllLoadError> {
    let path: &Path = &entry.path;
    let root = EngineRootRef::load_from_file(path).map_err(|e| DllLoadError::Load {
        id: entry.id.clone(),
        path: path.to_owned(),
        source: e,
    })?;

    // Cross-check the engine_id reported by the loaded DLL against the
    // manifest key. Mismatch is fatal (D-2).
    //
    // EngineRoot uses `#[sabi(missing_field(panic))]` so the Prefix
    // accessor returns the function pointer directly (not Option).
    // Older engines that lack this field would panic at load time
    // before this code runs.
    let engine_id_fn = root.engine_id();
    let reported = engine_id_fn().into_string();
    verify_engine_id(&reported, &entry.id).map_err(|message| DllLoadError::IdMismatch {
        path: path.to_owned(),
        message,
    })?;

    Ok(LoadedEngine {
        id: entry.id.clone(),
        root,
    })
}

/// Selection-aware loader. Wraps [`load_engine`] with the D-3 INFO
/// log line (DT-009 logged-provenance contract). This is the call
/// site `bin/laiath-api.rs` MUST use when wiring the DLL path in
/// δ-3.b — calling [`load_engine`] directly bypasses the log line
/// and breaks the D-3 contract.
///
/// `gguf_quant` is forwarded so the log can include autodetect detail.
#[allow(clippy::result_large_err)] // pub error type; boxing it would change the signature
pub fn load_selected(
    selection: &Selection,
    gguf_quant: Option<&str>,
) -> Result<LoadedEngine, DllLoadError> {
    // R2-4 (round-2 audit γ #9): D-3 / DT-009 require the chosen
    // layer be logged at INFO. `render_log_line` was previously
    // defined but never called; this is the call site that closes
    // that gap.
    tracing::info!(
        target: "laiath::engine_select",
        "{}",
        render_log_line(selection, gguf_quant)
    );
    load_engine(&selection.entry)
}

#[cfg(test)]
mod tests {
    // The real load test is γ-7's boundary suite (it needs an actual
    // .dll on disk, produced by `cargo build -p laiath-engine`).
    // This module's unit tests are limited to error-shape sanity.

    #[test]
    fn dll_load_error_renders_useful_messages() {
        let e = super::DllLoadError::IdMismatch {
            path: std::path::PathBuf::from("/x/y.dll"),
            message: "DLL reports 'foo' but manifest key is 'bar'".into(),
        };
        let s = format!("{e}");
        assert!(s.contains("y.dll"));
        assert!(s.contains("foo"));
        assert!(s.contains("bar"));
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use crate::engine_loader::EngineEntry;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24e_load_engine_missing_path_maps_load_error() {
        // Runs the map_err closure at the abi_stable load call: a path that does not exist.
        let p = std::env::temp_dir().join("wp24e_no_such_engine_dir").join("missing_engine.dll");
        let entry = EngineEntry {
            id: "wp24e-engine".to_string(),
            path: p.clone(),
            description: String::new(),
            supported_quants: Vec::new(),
            min_abi_version: "0.2".to_string(),
        };
        match load_engine(&entry) {
            Err(DllLoadError::Load { id, path, .. }) => {
                assert_eq!(id, "wp24e-engine");
                assert_eq!(path, p);
            }
            Err(other) => panic!("unexpected error variant: {other}"),
            Ok(_) => panic!("load of a nonexistent library must fail"),
        }
    }
}
