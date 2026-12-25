// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gate for debug-class environment variables.
//!
//! Debug-class variables (dumps of prompts, logits and hidden states, trace
//! output, fault injection) must not influence a shipped build. Every such read
//! goes through [`diag_env!`] / [`diag_env_os!`]: with the `diagnostics` cargo
//! feature they are plain `std::env` reads, without it they behave as if the
//! variable were unset.
//!
//! Drop-in rule: `std::env::var("N")` becomes `laiath_diag::diag_env!("N")` and
//! `std::env::var_os("N")` becomes `laiath_diag::diag_env_os!("N")`. The return
//! types are identical, so the surrounding `.ok()`, `.is_ok()`, `.map(..)` and
//! `unwrap_or` chains stay as they are. The macros take a string literal only,
//! because the registry lint scans literals. The feature test lives in the
//! functions of this crate, never in the macro body: a `cfg!` inside a
//! `macro_rules!` body is evaluated in the calling crate.
//!
//! The registry of every `LAIATH_*` variable is `env-registry.md`, exposed by
//! [`registry`].

use std::ffi::OsString;
use std::sync::OnceLock;

#[cfg(test)]
mod lint;

/// True when debug-class environment reads are compiled in.
pub const ENABLED: bool = cfg!(feature = "diagnostics");

/// Read a debug-class variable; `Err(NotPresent)` when diagnostics are off.
#[cfg(feature = "diagnostics")]
#[inline]
pub fn diag_env_var(name: &str) -> Result<String, std::env::VarError> {
    std::env::var(name)
}

/// Read a debug-class variable; `Err(NotPresent)` when diagnostics are off.
#[cfg(not(feature = "diagnostics"))]
#[inline]
pub fn diag_env_var(_name: &str) -> Result<String, std::env::VarError> {
    Err(std::env::VarError::NotPresent)
}

/// Read a debug-class variable as an `OsString`; `None` when diagnostics are off.
#[cfg(feature = "diagnostics")]
#[inline]
pub fn diag_env_var_os(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

/// Read a debug-class variable as an `OsString`; `None` when diagnostics are off.
#[cfg(not(feature = "diagnostics"))]
#[inline]
pub fn diag_env_var_os(_name: &str) -> Option<OsString> {
    None
}

/// Like `std::env::var` for a literal name, gated by the `diagnostics` feature.
#[macro_export]
macro_rules! diag_env {
    ($name:literal) => {
        $crate::diag_env_var($name)
    };
}

/// Like `std::env::var_os` for a literal name, gated by the `diagnostics` feature.
#[macro_export]
macro_rules! diag_env_os {
    ($name:literal) => {
        $crate::diag_env_var_os($name)
    };
}

/// One row of `env-registry.md`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub class: String,
    pub crates: String,
    pub default: String,
    pub path: String,
    pub description: String,
}

/// True for the classes that are read only through `diag_env!`.
pub fn is_debug_class(class: &str) -> bool {
    matches!(class, "debug-dump" | "debug-trace" | "debug-fault")
}

/// Rows of `env-registry.md`, parsed once.
pub fn registry() -> &'static [Entry] {
    static REG: OnceLock<Vec<Entry>> = OnceLock::new();
    REG.get_or_init(|| parse_registry(include_str!("../env-registry.md")))
}

/// Parse the registry table. Lines that are not six-column rows starting with
/// `| LAIATH_` are skipped (header, separator, prose).
fn parse_registry(text: &str) -> Vec<Entry> {
    text.lines()
        .filter(|l| l.starts_with("| LAIATH_"))
        .filter_map(|l| {
            let cols: Vec<&str> = l.trim().trim_matches('|').split('|').map(str::trim).collect();
            if cols.len() != 6 {
                return None;
            }
            Some(Entry {
                name: cols[0].to_string(),
                class: cols[1].to_string(),
                crates: cols[2].to_string(),
                default: cols[3].to_string(),
                path: cols[4].to_string(),
                description: cols[5].to_string(),
            })
        })
        .collect()
}

/// Registered debug-class names that are set in the process environment but
/// ignored because diagnostics are off. Names only; values are never read.
pub fn ignored_debug_vars() -> Vec<String> {
    if ENABLED {
        return Vec::new();
    }
    let debug: std::collections::HashSet<&str> = registry()
        .iter()
        .filter(|e| is_debug_class(&e.class))
        .map(|e| e.name.as_str())
        .collect();
    let mut out: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| debug.contains(k.as_str()))
        .collect();
    out.sort();
    out
}

/// Registered debug-class names that are set in the process environment and
/// that a side reading them has off. Names only; values are never read.
///
/// Side rule from the registry `crates` column: `laiath-api` is the api side;
/// every other crate, `laiath-kernels` included, is the engine side (the
/// engine performs GPU init, so the native gate follows the engine's value and
/// the api is never named for a name it does not gate). A name read on both
/// sides is judged on both. The text is `laiath-api`, `the engine library` or
/// `laiath-api and the engine library`, naming only the sides that are off.
/// Sorted by name.
pub fn ignored_debug_vars_by_side(api_on: bool, engine_on: bool) -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    for e in registry().iter().filter(|e| is_debug_class(&e.class)) {
        let api_side = e.crates.split(',').any(|c| c.trim() == "laiath-api");
        let engine_side = e.crates.split(',').any(|c| c.trim() != "laiath-api");
        let api_off = api_side && !api_on;
        let engine_off = engine_side && !engine_on;
        let text = match (api_off, engine_off) {
            (false, false) => continue,
            (true, false) => "laiath-api",
            (false, true) => "the engine library",
            (true, true) => "laiath-api and the engine library",
        };
        if std::env::var_os(&e.name).is_some() {
            out.push((e.name.clone(), text));
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SELFTEST: &str = "LAIATH_DIAG_SELFTEST_ONLY";

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[cfg(not(feature = "diagnostics"))]
    #[test]
    fn off_build_ignores_set_variable() {
        unsafe { std::env::set_var(SELFTEST, "1") };
        assert!(!ENABLED);
        assert_eq!(diag_env!("LAIATH_DIAG_SELFTEST_ONLY"), Err(std::env::VarError::NotPresent));
        assert!(diag_env_os!("LAIATH_DIAG_SELFTEST_ONLY").is_none());
        unsafe { std::env::remove_var(SELFTEST) };
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[cfg(feature = "diagnostics")]
    #[test]
    fn on_build_returns_set_variable() {
        unsafe { std::env::set_var(SELFTEST, "1") };
        assert!(ENABLED);
        assert_eq!(diag_env!("LAIATH_DIAG_SELFTEST_ONLY"), Ok("1".to_string()));
        assert_eq!(diag_env_os!("LAIATH_DIAG_SELFTEST_ONLY"), Some(OsString::from("1")));
        unsafe { std::env::remove_var(SELFTEST) };
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn registry_parses_all_rows() {
        assert!(registry().len() >= 358, "rows: {}", registry().len());
        let debug = registry().iter().filter(|e| is_debug_class(&e.class)).count();
        assert!(debug >= 115, "debug rows: {debug}");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn ignored_debug_vars_lists_set_name_only_when_off() {
        let name = registry()
            .iter()
            .find(|e| is_debug_class(&e.class))
            .expect("a debug row")
            .name
            .clone();
        unsafe { std::env::set_var(&name, "1") };
        let ignored = ignored_debug_vars();
        unsafe { std::env::remove_var(&name) };
        if ENABLED {
            assert!(ignored.is_empty());
        } else {
            assert!(ignored.contains(&name));
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
    #[test]
    fn ignored_debug_vars_by_side_table() {
        const E: &str = "the engine library";
        const A: &str = "laiath-api";
        const B: &str = "laiath-api and the engine library";
        // Names: read by laiath-api only, by an engine crate only, by
        // laiath-kernels only, by laiath-api and an engine crate.
        let names = [
            "LAIATH_HTTP_TRACE_FILE",
            "LAIATH_DBG_DISPATCH",
            "LAIATH_USM_TRACE",
            "LAIATH_DEBUG_DUMP_FILE",
        ];
        // (api_on, engine_on) -> expected text per name, in `names` order.
        let table: [(bool, bool, [Option<&str>; 4]); 4] = [
            (false, false, [Some(A), Some(E), Some(E), Some(B)]),
            (false, true, [Some(A), None, None, Some(A)]),
            (true, false, [None, Some(E), Some(E), Some(E)]),
            (true, true, [None, None, None, None]),
        ];
        for n in names {
            unsafe { std::env::set_var(n, "1") };
        }
        let got: Vec<_> = table
            .iter()
            .map(|(a, e, _)| {
                ignored_debug_vars_by_side(*a, *e)
                    .into_iter()
                    .filter(|(n, _)| names.contains(&n.as_str()))
                    .collect::<Vec<_>>()
            })
            .collect();
        for n in names {
            unsafe { std::env::remove_var(n) };
        }
        for ((a, e, want), got) in table.iter().zip(got) {
            for (n, w) in names.iter().zip(want) {
                let found = got.iter().find(|(g, _)| g == n).map(|(_, t)| *t);
                assert_eq!(found, *w, "{n} with api_on={a} engine_on={e}");
            }
            assert!(got.windows(2).all(|w| w[0].0 <= w[1].0), "sorted");
        }
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}
