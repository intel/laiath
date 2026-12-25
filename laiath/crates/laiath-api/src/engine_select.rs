// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine selection cascade (D-3).
//!
//! γ-4 deliverable. Implements the layered, deterministic cascade:
//!
//! 1. `--engine <id>` CLI flag (highest; explicit override).
//! 2. GGUF metadata autodetect (probe quant in API layer; the
//!    manifest's per-engine `supported_quants` lists the quants an
//!    engine claims to be the preferred path for).
//! 3. `engines.toml` top-level `default = "<id>"`.
//! 4. None of the above resolves → fatal startup error.
//!
//! Per the locked decision the chosen layer is logged at INFO so users
//! can see WHY a particular engine was picked. The 6-case
//! partial-failure table is treated as **fatal-no-fallback** (per
//! research-plan §4 "Engine selection cascade — partial failure").

use crate::engine_loader::{EngineEntry, EngineManifest};

/// Which layer of the cascade resolved the engine id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionSource {
    CliFlag,
    GgufAutodetect,
    ManifestDefault,
}

/// Resolved selection: engine entry + the source that picked it.
#[derive(Debug, Clone)]
pub struct Selection {
    pub entry: EngineEntry,
    pub source: SelectionSource,
}

#[derive(Debug, thiserror::Error)]
pub enum SelectionError {
    #[error("CLI specified --engine '{0}' but manifest has no entry with that id")]
    CliEngineNotInManifest(String),
    #[error("GGUF autodetect identified quant '{quant}' but no manifest engine declares supported_quants for it")]
    AutodetectNoMatch { quant: String },
    #[error("multiple engines claim quant '{quant}': {ids:?}; cannot autodetect")]
    AutodetectAmbiguous { quant: String, ids: Vec<String> },
    #[error("manifest has neither default = nor matching engine for any cascade source; available engines: {0:?}")]
    NoResolution(Vec<String>),
}

/// Run the cascade.
///
/// `cli_engine`: value of `--engine` flag if user passed it.
/// `gguf_quant`: result of GGUF metadata probe (e.g. "Q4_0", "Q4_K_M").
///   `None` if no GGUF was provided or probe failed.
/// `manifest`: loaded manifest from γ-3.
pub fn select(
    cli_engine: Option<&str>,
    gguf_quant: Option<&str>,
    manifest: &EngineManifest,
) -> Result<Selection, SelectionError> {
    // Layer 1: CLI flag.
    if let Some(id) = cli_engine {
        let entry = manifest
            .engines
            .get(id)
            .ok_or_else(|| SelectionError::CliEngineNotInManifest(id.to_owned()))?
            .clone();
        return Ok(Selection {
            entry,
            source: SelectionSource::CliFlag,
        });
    }

    // Layer 2: GGUF autodetect.
    if let Some(quant) = gguf_quant {
        let matching: Vec<&EngineEntry> = manifest
            .engines
            .values()
            .filter(|e| {
                e.supported_quants.iter().any(|q| q.eq_ignore_ascii_case(quant))
            })
            .collect();
        match matching.len() {
            0 => {
                // Don't fail yet — fall through to manifest default.
                // Only fail at the end if NOTHING resolves.
            }
            1 => {
                return Ok(Selection {
                    entry: matching[0].clone(),
                    source: SelectionSource::GgufAutodetect,
                });
            }
            _ => {
                return Err(SelectionError::AutodetectAmbiguous {
                    quant: quant.to_owned(),
                    ids: matching.iter().map(|e| e.id.clone()).collect(),
                });
            }
        }
    }

    // Layer 3: manifest default.
    if let Some(def) = manifest.default.as_deref() {
        if let Some(entry) = manifest.engines.get(def) {
            return Ok(Selection {
                entry: entry.clone(),
                source: SelectionSource::ManifestDefault,
            });
        }
        // Defensive: γ-3 validate_entry already enforces that
        // `default` names a real engine, but guard anyway.
    }

    // Layer 4: nothing resolved.
    let available: Vec<String> = manifest.engines.keys().cloned().collect();
    Err(SelectionError::NoResolution(available))
}

/// Render a one-line INFO log message describing the choice.
pub fn render_log_line(sel: &Selection, gguf_quant: Option<&str>) -> String {
    let source = match sel.source {
        SelectionSource::CliFlag => "cli",
        SelectionSource::GgufAutodetect => "autodetect:gguf",
        SelectionSource::ManifestDefault => "manifest_default",
    };
    let detail = if let (SelectionSource::GgufAutodetect, Some(q)) = (sel.source, gguf_quant) {
        format!(":{q}")
    } else {
        String::new()
    };
    format!(
        "engine selected: {} (source={}{}; path={})",
        sel.entry.id,
        source,
        detail,
        sel.entry.path.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_loader::{EngineEntry, EngineManifest};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn fake_entry(id: &str, quants: &[&str]) -> EngineEntry {
        EngineEntry {
            id: id.into(),
            path: PathBuf::from(format!("/fake/{id}.dll")),
            description: String::new(),
            supported_quants: quants.iter().map(|s| (*s).into()).collect(),
            min_abi_version: "0.2".to_owned(),
        }
    }

    fn fake_manifest(default: Option<&str>, entries: Vec<EngineEntry>) -> EngineManifest {
        let mut engines = BTreeMap::new();
        for e in entries {
            engines.insert(e.id.clone(), e);
        }
        EngineManifest {
            manifest_path: None,
            default: default.map(|s| s.into()),
            engines,
        }
    }

    #[test]
    fn cli_flag_wins() {
        let m = fake_manifest(
            Some("default"),
            vec![
                fake_entry("default", &["Q4_K"]),
                fake_entry("int4_pure", &["Q4_0"]),
            ],
        );
        let sel = select(Some("int4_pure"), Some("Q4_K"), &m).unwrap();
        assert_eq!(sel.source, SelectionSource::CliFlag);
        assert_eq!(sel.entry.id, "int4_pure");
    }

    #[test]
    fn autodetect_picks_unique_quant_match() {
        let m = fake_manifest(
            Some("default"),
            vec![
                fake_entry("default", &["Q4_K", "Q5_K", "Q6_K"]),
                fake_entry("int4_pure", &["Q4_0"]),
            ],
        );
        let sel = select(None, Some("Q4_0"), &m).unwrap();
        assert_eq!(sel.source, SelectionSource::GgufAutodetect);
        assert_eq!(sel.entry.id, "int4_pure");
    }

    #[test]
    fn autodetect_ambiguous_fails() {
        let m = fake_manifest(
            None,
            vec![
                fake_entry("a", &["Q4_0"]),
                fake_entry("b", &["Q4_0"]),
            ],
        );
        let err = select(None, Some("Q4_0"), &m).unwrap_err();
        assert!(matches!(err, SelectionError::AutodetectAmbiguous { .. }));
    }

    #[test]
    fn manifest_default_falls_through_when_autodetect_misses() {
        let m = fake_manifest(
            Some("default"),
            vec![
                fake_entry("default", &["Q4_K"]),
                fake_entry("int4_pure", &["Q4_0"]),
            ],
        );
        let sel = select(None, Some("Q8_0"), &m).unwrap();
        assert_eq!(sel.source, SelectionSource::ManifestDefault);
        assert_eq!(sel.entry.id, "default");
    }

    #[test]
    fn no_default_no_autodetect_fails() {
        let m = fake_manifest(None, vec![fake_entry("default", &["Q4_K"])]);
        let err = select(None, None, &m).unwrap_err();
        assert!(matches!(err, SelectionError::NoResolution(_)));
    }

    #[test]
    fn cli_engine_not_in_manifest_fails() {
        let m = fake_manifest(Some("default"), vec![fake_entry("default", &["Q4_K"])]);
        let err = select(Some("ghost"), None, &m).unwrap_err();
        assert!(matches!(err, SelectionError::CliEngineNotInManifest(_)));
    }
}
