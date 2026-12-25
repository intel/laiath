// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `laiath-test-meta` — runtime types and registry for the LAIATH per-`#[test]`
//! catalog (Phase B).
//!
//! Companion to the proc-macro crate `laiath-test-macros`, which emits sibling
//! `static __LAIATH_META_<fn>_L<line>` records that link into the
//! [`LINKME_REGISTRY`] distributed slice declared here.
//!
//! Two-crate split is mandatory: a `proc-macro = true` crate may export only
//! procedural macros, so the [`TestMeta`] struct and the registry slice live
//! in this regular library crate.

#![forbid(unsafe_code)]

// NOTE: consumers must add `linkme = { workspace = true }` to their
// `[dev-dependencies]`. We tried re-exporting `linkme` under a hidden alias
// so the proc-macro could route through this crate, but linkme's
// `#[distributed_slice]` proc-macro internally hardcodes a `::linkme` path
// lookup at the call site, which a re-export cannot satisfy. The previous
// `pub use linkme;` re-export was therefore dead code and has been removed.

/// Metadata describing a single Rust `#[test]` (or `#[tokio::test]`).
///
/// All fields are `&'static`/`bool`/`u32` so `TestMeta` is const-constructible
/// from the macro-emitted static.
///
/// Field semantics mirror the marker vocabulary keys (K-083 — collided legacy ID; the
/// test-markers-schema doc that once claimed it was deleted with no replacement,
/// issue #1177; current marker vocabulary lives at `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md`)
/// plus two
/// catalog-internal fields:
///
/// - `tier_explicit`: `false` when the user omitted `tier=` from
///   `#[laiath_test(...)]` (default-T2 policy, plan §3); CI lints rows where
///   this is `false`.
/// - `krate`/`module_path`/`fn_name`/`file`/`line`: source-side identity for
///   collision-free symbol naming and CSV emission.
#[derive(Debug, serde::Serialize)]
pub struct TestMeta {
    pub krate:         &'static str,
    pub module_path:   &'static str,
    pub fn_name:       &'static str,
    pub file:          &'static str,
    pub line:          u32,
    pub wl:            &'static [&'static str],
    pub suite:         &'static [&'static str],
    pub tier:          &'static str,
    pub tier_explicit: bool,
    pub status:        &'static str,
    pub needs_gpu:     &'static str,
    pub model:         &'static [&'static str],
    pub feature:       &'static [&'static str],
    pub exe:           &'static str,
    pub api:           &'static str,
    pub judgment:      &'static str,
}

/// Distributed slice of `TestMeta` records collected by the linker, one entry
/// per `#[laiath_test(...)]`-annotated function reachable from the current
/// test binary.
#[linkme::distributed_slice]
pub static LINKME_REGISTRY: [TestMeta] = [..];

/// Emit one JSONL record per registry entry to stdout.
///
/// Invoked by the `#[test]` function expanded from [`dump_meta_test!`]. Each
/// integration-test binary calls [`dump_meta_test!`] exactly once, and the
/// generator script (`scripts/gen_test_catalog.py`, Phase C) collects the
/// JSONL via `cargo test __dump_laiath_meta -- --nocapture`.
pub fn dump_jsonl_to_stdout() {
    // Sentinel headers bracket the JSONL block so the Phase C generator can
    // assert the dump test actually ran (i.e. wasn't filtered out by a stray
    // `cargo test <name-filter>`) and that the entry count matches the line
    // count it consumes (red-team HIGH #4: filter-skip detection).
    let n = LINKME_REGISTRY.len();
    println!("# laiath_test_meta dump start: {n} entries");
    for meta in LINKME_REGISTRY.iter() {
        match serde_json::to_string(meta) {
            Ok(line) => println!("{line}"),
            Err(e) => eprintln!("laiath-test-meta: serde_json error: {e}"),
        }
    }
    println!("# laiath_test_meta dump end");
}

/// Expands to a `#[test] fn __dump_laiath_meta()` that prints every collected
/// `TestMeta` as JSONL.
///
/// Canonical idiom (locked across the future ~75 invocations):
///
/// ```ignore
/// #[cfg(test)]
/// mod __laiath_dump {
///     laiath_test_meta::dump_meta_test!();
/// }
/// ```
#[macro_export]
macro_rules! dump_meta_test {
    () => {
        #[test]
        fn __dump_laiath_meta() {
            $crate::dump_jsonl_to_stdout();
        }
    };
}

/// Run-time manifest dir of a crate whose build-time manifest dir is `baked`:
/// `$LAIATH_CRATES_DIR/<crate folder>` when that variable is set and not empty, else `baked`.
/// A prebuilt test exe run from another checkout (nightly Kernel ULT) sets the variable to that
/// checkout's `laiath/crates` so fixtures and sources are read from it, not from the build path.
pub fn crate_dir(baked: &str) -> std::path::PathBuf {
    let baked = std::path::Path::new(baked);
    match (std::env::var_os("LAIATH_CRATES_DIR"), baked.file_name()) {
        (Some(dir), Some(name)) if !dir.is_empty() => std::path::PathBuf::from(dir).join(name),
        _ => baked.to_path_buf(),
    }
}

/// [`crate_dir`] of the calling crate: use in place of `env!("CARGO_MANIFEST_DIR")` where a test
/// reads files of the checkout at run time.
#[macro_export]
macro_rules! manifest_dir {
    () => {
        $crate::crate_dir(env!("CARGO_MANIFEST_DIR"))
    };
}

/// Name of the variable that holds the model / weights root of a test run.
pub const MODEL_DIR_VAR: &str = "LAIATH_MODEL_DIR";

/// Where the panic text of [`model_root`] / [`model_path`] says the root comes from.
const MODEL_DIR_SOURCE: &str = "set the environment variable (see env-registry.md); no default";

/// `<root>/<rel>` for a given value of `$LAIATH_MODEL_DIR` (`None` = unset); `Err` holds the
/// message when the root is unset or empty, or when `<root>/<rel>` does not exist. `rel = ""`
/// checks the root alone. The pure part of [`model_path`], testable without touching the
/// process environment.
pub fn resolve_model_path(
    root: Option<&std::ffi::OsStr>,
    rel: &str,
) -> Result<std::path::PathBuf, String> {
    let root = match root {
        Some(dir) if !dir.is_empty() => std::path::Path::new(dir),
        _ => {
            return Err(format!(
                "{MODEL_DIR_VAR} is not set: it must name the model root folder ({MODEL_DIR_SOURCE}); \
                 model tests take their files from it"
            ))
        }
    };
    let path = if rel.is_empty() { root.to_path_buf() } else { root.join(rel) };
    if !path.exists() {
        return Err(format!(
            "model path {} not found: {MODEL_DIR_VAR} must name the model root folder holding `{rel}` \
             ({MODEL_DIR_SOURCE})",
            path.display()
        ));
    }
    Ok(path)
}

/// Root folder of the test models: the value of `$LAIATH_MODEL_DIR`.
///
/// Tests name model files by their path relative to this root; the root itself is never written
/// in the sources. Panics when the variable is unset or empty, or names no existing folder: a
/// model test that cannot find its model fails, it never skips (a skip would count as a pass).
/// Mark a test `#[ignore]` to keep it out of a default run.
pub fn model_root() -> std::path::PathBuf {
    model_path("")
}

/// `$LAIATH_MODEL_DIR/<rel>` (`rel` uses `/` separators). Panics when the variable is unset (see
/// [`model_root`]) or when the file or folder does not exist under it.
pub fn model_path(rel: &str) -> std::path::PathBuf {
    resolve_model_path(std::env::var_os(MODEL_DIR_VAR).as_deref(), rel)
        .unwrap_or_else(|msg| panic!("{msg}"))
}

/// [`model_path`] as a `String`, for tests that pass model paths as text.
pub fn model_path_str(rel: &str) -> String {
    model_path(rel).to_string_lossy().into_owned()
}
