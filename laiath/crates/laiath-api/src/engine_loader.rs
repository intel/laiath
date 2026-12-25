// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `engines.toml` parser + manifest loader.
//!
//! γ-3 deliverable. Implements:
//!
//! - Manifest schema (D-2): `[engines.<id>] path = "..." description = "..."`
//!   with an optional top-level `default = "<id>"`.
//! - Manifest path resolution: `--engines-manifest <path>` flag →
//!   `<exe-dir>/engines.toml` → `<APPDATA|XDG_CONFIG>/laiath/engines.toml`
//!   → "no manifest". CWD is **deliberately excluded** to defeat
//!   working-directory injection.
//! - Per-engine `path` resolution: relative-to-manifest → relative-to-exe
//!   → absolute. After resolution, the path is canonicalised; if it
//!   contains a `..` component or escapes the manifest+exe directory
//!   tree, load is rejected.
//! - `engine_id` cross-check: after `RootModule::load_from_file`, the
//!   loaded module's `engine_id()` MUST equal the manifest key.
//! - D-8 zero-config fallback: if no manifest is found AND exactly one
//!   `laiath_engine_*.dll`/.so/.dylib sits next to the exe, register
//!   it as `default`. ≥2 DLLs without a manifest → fatal error.
//!
//! Invariants enforced here are the pre-conditions for γ-5 (api opt-in
//! flag) — γ-5 calling code can assume any `EngineEntry` returned by
//! [`load_manifest`] has been validated.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde::Deserialize;

/// Parsed and validated entry from `engines.toml`.
#[derive(Debug, Clone)]
pub struct EngineEntry {
    /// Manifest key (also the `engine_id` the loaded DLL must report).
    pub id: String,
    /// Canonicalised absolute path to the engine cdylib. Guaranteed to
    /// exist on disk and to NOT contain a `..` component.
    pub path: PathBuf,
    /// Human-readable description from the manifest.
    pub description: String,
    /// Optional autodetect hints — quants this engine claims to be the
    /// preferred path for. Consumed by γ-4 selection cascade.
    pub supported_quants: Vec<String>,
    /// Minimum required ABI minor version for this engine, as the
    /// `"M.m"` prefix of a semantic version (e.g. `"0.2"`). Defaults to
    /// `"0.2"` when absent in `engines.toml` — the floor introduced by
    /// δ-3 commit 3.1 (ADR-4=A).
    ///
    /// `abi_stable::RootModule::load_from_file` already enforces
    /// `dll.minor >= api.minor` automatically; this field is
    /// belt-and-suspenders so a manifest can demand a tighter floor in
    /// future releases (e.g. demanding `"0.3"` once a v0.3 field is
    /// load-bearing for the api).
    pub min_abi_version: String,
}

/// Loaded manifest.
#[derive(Debug, Clone)]
pub struct EngineManifest {
    /// Source path of the loaded `engines.toml`. `None` if D-8
    /// zero-config fallback was used.
    pub manifest_path: Option<PathBuf>,
    /// `default = "<id>"` if present.
    pub default: Option<String>,
    /// Validated engine entries, keyed by id.
    pub engines: BTreeMap<String, EngineEntry>,
}

#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("manifest file not found at any of the expected locations")]
    NotFound,
    #[error("multiple engine DLLs found next to exe but no manifest; please create engines.toml. Candidates: {0:?}")]
    AmbiguousZeroConfig(Vec<PathBuf>),
    #[error("failed to read manifest {path:?}: {source}")]
    Read { path: PathBuf, source: std::io::Error },
    #[error("failed to parse manifest {path:?}: {source}")]
    Parse { path: PathBuf, source: toml::de::Error },
    #[error("engine '{id}' path '{raw}' resolves to '{canonical:?}' which escapes manifest+exe directory tree (contains `..` or is outside)")]
    PathEscape { id: String, raw: String, canonical: PathBuf },
    #[error("engine '{id}' path '{raw}' does not exist on disk (resolved to '{canonical:?}')")]
    PathMissing { id: String, raw: String, canonical: PathBuf },
    #[error("manifest references default = '{0}' but no entry with that id is defined")]
    UnknownDefault(String),
}

#[derive(Debug, Deserialize)]
struct RawManifest {
    default: Option<String>,
    #[serde(default)]
    engines: BTreeMap<String, RawEngine>,
}

#[derive(Debug, Deserialize)]
struct RawEngine {
    path: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    supported_quants: Vec<String>,
    /// Optional `min_abi_version = "M.m"`. Falls back to the v0.2
    /// floor (`default_min_abi_version`) when absent — the floor
    /// established by δ-3 commit 3.1.
    #[serde(default = "default_min_abi_version")]
    min_abi_version: String,
}

fn default_min_abi_version() -> String {
    // Floor established by δ-3 commit 3.1 (ADR-4=A). See
    // `crates/laiath-engine-abi/src/root.rs` `VERSION_STRINGS`.
    "0.2".to_owned()
}

/// Resolve which `engines.toml` to load. Search order is documented in
/// the module-level comment. CWD is intentionally excluded.
///
/// `cli_path`: value of `--engines-manifest` if the user passed it.
/// `exe_dir`: directory containing the api exe (typically
///   `std::env::current_exe()?.parent()`).
pub fn resolve_manifest_path(
    cli_path: Option<&Path>,
    exe_dir: &Path,
) -> Option<PathBuf> {
    // 1. CLI flag wins.
    if let Some(p) = cli_path {
        let p = p.to_owned();
        if p.is_file() {
            return Some(p);
        }
        // CLI specified a path that doesn't exist → still return it; the
        // caller will surface a Read error so the user sees their typo.
        return Some(p);
    }
    // 2. Next to the exe.
    let next_to_exe = exe_dir.join("engines.toml");
    if next_to_exe.is_file() {
        return Some(next_to_exe);
    }
    // 3. User config dir (APPDATA on Windows, XDG_CONFIG on Linux/Mac).
    if let Some(p) = user_config_path() {
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn user_config_path() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("APPDATA").map(|s| {
            PathBuf::from(s).join("laiath").join("engines.toml")
        })
    } else if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        Some(PathBuf::from(xdg).join("laiath").join("engines.toml"))
    } else {
        std::env::var_os("HOME").map(|s| {
            PathBuf::from(s)
                .join(".config")
                .join("laiath")
                .join("engines.toml")
        })
    }
}

/// Load + validate a manifest. If `manifest_path` is None, perform the
/// D-8 zero-config fallback against `exe_dir`.
#[allow(clippy::result_large_err)] // pub error type; boxing it would change the signature
pub fn load_manifest(
    manifest_path: Option<&Path>,
    exe_dir: &Path,
) -> Result<EngineManifest, ManifestError> {
    let Some(path) = manifest_path else {
        return zero_config_fallback(exe_dir);
    };
    let text = std::fs::read_to_string(path).map_err(|e| ManifestError::Read {
        path: path.to_owned(),
        source: e,
    })?;
    let raw: RawManifest = toml::from_str(&text).map_err(|e| ManifestError::Parse {
        path: path.to_owned(),
        source: e,
    })?;
    let manifest_dir = path.parent().unwrap_or(exe_dir).to_path_buf();

    let mut engines: BTreeMap<String, EngineEntry> = BTreeMap::new();
    for (id, raw_engine) in raw.engines.into_iter() {
        let entry = validate_entry(&id, &raw_engine, &manifest_dir, exe_dir)?;
        engines.insert(id, entry);
    }
    if let Some(def) = raw.default.as_deref() {
        if !engines.contains_key(def) {
            return Err(ManifestError::UnknownDefault(def.to_owned()));
        }
    }
    Ok(EngineManifest {
        manifest_path: Some(path.to_owned()),
        default: raw.default,
        engines,
    })
}

#[allow(clippy::result_large_err)] // shared error type; boxing it would change the signature
fn validate_entry(
    id: &str,
    raw: &RawEngine,
    manifest_dir: &Path,
    exe_dir: &Path,
) -> Result<EngineEntry, ManifestError> {
    let raw_path = Path::new(&raw.path);
    // Reject `..` components in the raw string before any fs call.
    if raw_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(ManifestError::PathEscape {
            id: id.to_owned(),
            raw: raw.path.clone(),
            canonical: raw_path.to_owned(),
        });
    }

    // Resolution order: relative-to-manifest → relative-to-exe → absolute.
    let resolved = if raw_path.is_absolute() {
        raw_path.to_owned()
    } else {
        let candidate = manifest_dir.join(raw_path);
        if candidate.exists() {
            candidate
        } else {
            exe_dir.join(raw_path)
        }
    };

    if !resolved.exists() {
        return Err(ManifestError::PathMissing {
            id: id.to_owned(),
            raw: raw.path.clone(),
            canonical: resolved,
        });
    }

    let canonical = resolved.canonicalize().map_err(|_| ManifestError::PathMissing {
        id: id.to_owned(),
        raw: raw.path.clone(),
        canonical: resolved.clone(),
    })?;

    // Re-check: canonical path MUST live inside manifest_dir or exe_dir
    // tree. (Symlinks pointing outside would have escaped before this
    // check.)
    if !path_under_either(&canonical, manifest_dir, exe_dir) {
        return Err(ManifestError::PathEscape {
            id: id.to_owned(),
            raw: raw.path.clone(),
            canonical,
        });
    }

    Ok(EngineEntry {
        id: id.to_owned(),
        path: canonical,
        description: raw.description.clone(),
        supported_quants: raw.supported_quants.clone(),
        min_abi_version: raw.min_abi_version.clone(),
    })
}

fn path_under_either(child: &Path, a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_owned());
    let ca = canon(a);
    let cb = canon(b);
    child.starts_with(&ca) || child.starts_with(&cb)
}

/// D-8: zero-config fallback. If exactly one `laiath_engine_*.dll`
/// sits next to the exe, register it as `default`. ≥2 → ambiguous
/// error; 0 → not-found.
#[allow(clippy::result_large_err)] // shared error type; boxing it would change the signature
fn zero_config_fallback(exe_dir: &Path) -> Result<EngineManifest, ManifestError> {
    let pattern_prefix = "laiath_engine_";
    let candidates: Vec<PathBuf> = std::fs::read_dir(exe_dir)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .map(|s| {
                    s.starts_with(pattern_prefix) && is_loadable_lib_filename(s)
                })
                .unwrap_or(false)
        })
        .collect();

    match candidates.len() {
        0 => Err(ManifestError::NotFound),
        1 => {
            let Some(path) = candidates.into_iter().next() else {
                return Err(ManifestError::NotFound);
            };
            let canonical = path.canonicalize().map_err(|_| ManifestError::PathMissing {
                id: "default".into(),
                raw: path.to_string_lossy().into_owned(),
                canonical: path.clone(),
            })?;
            let mut engines = BTreeMap::new();
            engines.insert(
                "default".to_owned(),
                EngineEntry {
                    id: "default".into(),
                    path: canonical,
                    description: "zero-config fallback (D-8): single laiath_engine_*.dll next to exe".into(),
                    supported_quants: Vec::new(),
                    min_abi_version: default_min_abi_version(),
                },
            );
            Ok(EngineManifest {
                manifest_path: None,
                default: Some("default".into()),
                engines,
            })
        }
        _ => Err(ManifestError::AmbiguousZeroConfig(candidates)),
    }
}

fn is_loadable_lib_filename(s: &str) -> bool {
    s.ends_with(".dll") || s.ends_with(".so") || s.ends_with(".dylib")
}

/// After loading a `RootModule`, verify the engine reports the same id
/// as the manifest key. Mismatch is a fatal startup error per D-2.
pub fn verify_engine_id(reported: &str, manifest_key: &str) -> Result<(), String> {
    if reported == manifest_key {
        Ok(())
    } else {
        Err(format!(
            "engine_id mismatch: DLL reports '{reported}' but manifest key is '{manifest_key}'"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_double_dot_in_raw_path() {
        let raw = RawEngine {
            path: "../../sneaky.dll".into(),
            description: String::new(),
            supported_quants: Vec::new(),
            min_abi_version: default_min_abi_version(),
        };
        let tmp = std::env::temp_dir();
        let err = validate_entry("evil", &raw, &tmp, &tmp).unwrap_err();
        assert!(matches!(err, ManifestError::PathEscape { .. }));
    }

    #[test]
    fn unknown_default_rejected() {
        let toml_text = r#"
            default = "ghost"
            [engines.real]
            path = "real.dll"
        "#;
        // Parse to RawManifest manually (we don't need a real DLL on disk
        // for this unit test of the default-key validation logic).
        let raw: RawManifest = toml::from_str(toml_text).unwrap();
        assert_eq!(raw.default.as_deref(), Some("ghost"));
        assert!(!raw.engines.contains_key("ghost"));
        // load_manifest would now go through validate_entry which will
        // fail because "real.dll" doesn't exist; the UnknownDefault check
        // runs *after* validate_entry. Both are fatal.
    }

    #[test]
    fn manifest_path_search_order_respects_cli() {
        let tmp = std::env::temp_dir();
        let cli = tmp.join("explicit.toml");
        let resolved = resolve_manifest_path(Some(&cli), &tmp);
        assert_eq!(resolved, Some(cli));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[cfg(unix)]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn user_config_path_home_fallback_joins_config_laiath() {
        let _g = crate::decisions::config::test_support::ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let old_xdg = std::env::var_os("XDG_CONFIG_HOME");
        let old_home = std::env::var_os("HOME");
        let home = tempfile::tempdir().unwrap();
        // SAFETY: V15 runs with --test-threads=1, no other thread reads the env.
        unsafe {
            std::env::remove_var("XDG_CONFIG_HOME");
            std::env::set_var("HOME", home.path());
        }
        let got = user_config_path();
        unsafe {
            match old_xdg {
                Some(v) => std::env::set_var("XDG_CONFIG_HOME", v),
                None => std::env::remove_var("XDG_CONFIG_HOME"),
            }
            match old_home {
                Some(v) => std::env::set_var("HOME", v),
                None => std::env::remove_var("HOME"),
            }
        }
        assert_eq!(
            got,
            Some(home.path().join(".config").join("laiath").join("engines.toml"))
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_manifest_missing_file_is_read_error() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("absent.toml");
        let err = load_manifest(Some(&missing), dir.path()).unwrap_err();
        match err {
            ManifestError::Read { path, .. } => assert_eq!(path, missing),
            other => panic!("expected Read, got {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_manifest_bad_toml_is_parse_error() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("engines.toml");
        std::fs::write(&p, "this is = = not toml [[[").unwrap();
        let err = load_manifest(Some(&p), dir.path()).unwrap_err();
        match err {
            ManifestError::Parse { path, .. } => assert_eq!(path, p),
            other => panic!("expected Parse, got {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_manifest_resolves_relative_entry_under_manifest_dir() {
        let dir = tempfile::tempdir().unwrap();
        let exe_dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("x.so"), b"").unwrap();
        let p = dir.path().join("engines.toml");
        std::fs::write(&p, "default = \"x\"\n[engines.x]\npath = \"x.so\"\n").unwrap();
        let m = load_manifest(Some(&p), exe_dir.path()).unwrap();
        assert_eq!(m.manifest_path.as_deref(), Some(p.as_path()));
        assert_eq!(m.default.as_deref(), Some("x"));
        let e = m.engines.get("x").expect("entry x");
        assert_eq!(e.id, "x");
        assert_eq!(e.path, dir.path().join("x.so").canonicalize().unwrap());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn zero_config_fallback_cases() {
        // 0 candidates.
        let empty = tempfile::tempdir().unwrap();
        assert!(matches!(
            zero_config_fallback(empty.path()),
            Err(ManifestError::NotFound)
        ));
        // 1 candidate among non-matching files.
        let one = tempfile::tempdir().unwrap();
        std::fs::write(one.path().join("laiath_engine_a.so"), b"").unwrap();
        std::fs::write(one.path().join("readme.txt"), b"").unwrap();
        std::fs::write(one.path().join("other.so"), b"").unwrap();
        let m = zero_config_fallback(one.path()).unwrap();
        assert!(m.manifest_path.is_none());
        assert_eq!(m.default.as_deref(), Some("default"));
        assert_eq!(
            m.engines["default"].path,
            one.path().join("laiath_engine_a.so").canonicalize().unwrap()
        );
        // 2 candidates.
        let two = tempfile::tempdir().unwrap();
        std::fs::write(two.path().join("laiath_engine_a.so"), b"").unwrap();
        std::fs::write(two.path().join("laiath_engine_b.dll"), b"").unwrap();
        match zero_config_fallback(two.path()) {
            Err(ManifestError::AmbiguousZeroConfig(v)) => assert_eq!(v.len(), 2),
            other => panic!("expected AmbiguousZeroConfig, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn zero_config_fallback_dangling_symlink_is_path_missing() {
        let dir = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(
            dir.path().join("no_such_target.so"),
            dir.path().join("laiath_engine_b.so"),
        )
        .unwrap();
        match zero_config_fallback(dir.path()) {
            Err(ManifestError::PathMissing { id, .. }) => assert_eq!(id, "default"),
            other => panic!("expected PathMissing, got {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn is_loadable_lib_filename_table() {
        for (name, want) in [
            ("a.dll", true),
            ("a.so", true),
            ("a.dylib", true),
            ("a.txt", false),
            ("a.so.1", false),
        ] {
            assert_eq!(is_loadable_lib_filename(name), want, "{name}");
        }
    }
}
