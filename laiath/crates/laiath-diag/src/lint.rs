// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Source-scan lint for `env-registry.md` (std only, test builds only).
//!
//! Rule (SDL): a debug/experiment variable (class `debug-*`) takes effect ONLY in a
//! build with the `diagnostics` cargo feature, so a shipped build ignores a leftover or
//! hostile environment variable. This lint forbids `std::env` reads of such names: they
//! must go through `laiath_diag::diag_env!` / `diag_env_os!` (Rust) or
//! `laiath_diag_getenv` (native). Registering a name is not enough, and classifying a
//! variable as `tuning` to pass the lint defeats it. Fix a failure at the read site.
//! The class decision list is in the header of `env-registry.md`.

use crate::{is_debug_class, registry};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const CLASSES: [&str; 6] = [
    "config",
    "tuning",
    "debug-dump",
    "debug-trace",
    "debug-fault",
    "test-only",
];
/// Env-var patterns of a child `Command` or a test guard: they write, never read.
const WRITE_MARKERS: [&str; 4] = [".env(", ".envs(", ".env_remove(", "EnvGuard::set("];
const READ_MARKERS: [&str; 7] = [
    "diag_env!(",
    "diag_env_os!(",
    "diag_env_var(",
    "diag_env_var_os(",
    "set_var(",
    "remove_var(",
    "cfg_attr(feature = \"diagnostics\"",
];

fn crates_dir() -> PathBuf {
    laiath_test_meta::manifest_dir!().join("..")
}

fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// `.cpp`, `.h` and `.hpp` files under `dir`, recursively, sorted.
fn collect_native(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut found = Vec::new();
    collect_native_unsorted(dir, &mut found);
    found.sort();
    out.extend(found);
}

fn collect_native_unsorted(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect_native_unsorted(&p, out);
        } else if p
            .extension()
            .is_some_and(|x| x == "cpp" || x == "h" || x == "hpp")
        {
            out.push(p);
        }
    }
}

/// True for a native source path (as produced by `rel`).
fn is_native(path: &str) -> bool {
    [".cpp", ".h", ".hpp"].iter().any(|x| path.ends_with(x))
}

/// `*/src/**/*.rs` and `*/build.rs` of every crate except `laiath-diag`, plus
/// the native sources `*/sycl/**` and `*/cpu/**` (`.cpp`, `.h`, `.hpp`).
fn scanned_files() -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut crates: Vec<PathBuf> = fs::read_dir(crates_dir())
        .expect("crates dir")
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n != "laiath-diag"))
        .collect();
    crates.sort();
    for c in crates {
        collect_rs(&c.join("src"), &mut files);
        let b = c.join("build.rs");
        if b.is_file() {
            files.push(b);
        }
        collect_native(&c.join("sycl"), &mut files);
        collect_native(&c.join("cpu"), &mut files);
    }
    files
}

/// Each `"LAIATH_[A-Z0-9_]+"` literal in `line`.
fn literals(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = line;
    while let Some(i) = rest.find("\"LAIATH_") {
        let after = &rest[i + 1..];
        let end = after
            .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(after.len());
        // A bare `"LAIATH_"` prefix (as in `starts_with("LAIATH_")`) is not a name.
        if end > "LAIATH_".len() && after[end..].starts_with('"') {
            out.push(after[..end].to_string());
        }
        rest = &rest[i + 1 + end..];
    }
    out
}

fn rel(p: &Path) -> String {
    let base = crates_dir();
    p.strip_prefix(&base)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

/// A line that only names a variable: a const/static definition, or a
/// tuple/array element that starts with the string literal.
fn name_only(line: &str) -> bool {
    let t = line.trim_start();
    let is_def = ["const ", "pub const ", "pub(crate) const ", "static ", "pub static "]
        .iter()
        .any(|p| t.starts_with(p))
        && t.contains(": &str =");
    let is_elem = t.starts_with("(\"LAIATH_") || t.starts_with("[\"LAIATH_") || t.starts_with("\"LAIATH_");
    is_def || is_elem
}

/// `(path, line number, name, line text)` for every literal in scanned sources.
fn scan() -> Vec<(String, usize, String, String)> {
    let mut hits = Vec::new();
    for f in scanned_files() {
        let Ok(text) = fs::read_to_string(&f) else { continue };
        for (i, line) in text.lines().enumerate() {
            for name in literals(line) {
                hits.push((rel(&f), i + 1, name, line.to_string()));
            }
        }
    }
    hits
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
/// Every `"LAIATH_..."` name read by code must have a row in `env-registry.md`.
/// Why: the class of each name decides whether it may use `std::env` or must go through
/// diag (SDL: debug variables take effect only with the `diagnostics` build feature).
/// Fix: add the row with the class from the decision list in the registry header.
fn registered_names_only() {
    let known: HashSet<&str> = registry().iter().map(|e| e.name.as_str()).collect();
    let bad: Vec<String> = scan()
        .into_iter()
        .filter(|(_, _, n, _)| !known.contains(n.as_str()))
        .map(|(p, l, n, _)| format!("{p}:{l}: {n}"))
        .collect();
    assert!(
        bad.is_empty(),
        "names missing from env-registry.md: register the name in env-registry.md; pick the class by the decision list in its header. Debug-class names must be read through laiath_diag::diag_env! / laiath_diag_getenv (they take effect only with the `diagnostics` build feature); do not classify a variable as tuning to avoid this:\n{}",
        bad.join("\n")
    );
}

/// Absolute-path literals that stay in the sources, as `(crate-relative file, text on the line,
/// reason)`. Everything else names a path relative to a root the run passes in:
/// `$LAIATH_MODEL_DIR` (`laiath_test_meta::model_path`) or the checkout
/// (`laiath_test_meta::manifest_dir!`).
const ABS_PATH_ALLOW: [(&str, &str, &str); 7] = [
    ("laiath-api/src/engine_autodetect.rs", "\"Z:/__nope/", "test data: a path that must not exist"),
    ("laiath-api/src/tool_parser/qwen_xml.rs", "C:\\\\Users\\\\test", "test data: a tool-call argument value"),
    ("laiath-kernels/build.rs", "Intel\\oneAPI\\compiler\\latest\\lib", "toolchain: default oneAPI install dir when no env names it"),
    ("laiath-kernels/build.rs", "Intel\\oneAPI\\compiler\\latest\\bin", "toolchain: default oneAPI install dir when no env names it"),
    ("laiath-kernels/build_windows.rs", "compiler\\latest\\bin\\icpx.exe", "toolchain: default icpx location when no env names it"),
    ("laiath-kernels/build_windows.rs", "Intel\\oneAPI\\dnnl\\latest", "toolchain: default oneDNN location when no env names it"),
    ("laiath-multicard-kernels/build.rs", "Intel\\oneAPI\\compiler\\latest\\lib", "toolchain: default oneAPI install dir when no env names it"),
];

/// True when `line` holds a string or char literal that starts with an absolute path: a drive
/// letter (`"C:\\`, `"C:/`) or `/home/`, `/mnt/`, `/c/`.
fn abs_path_literal(line: &str) -> bool {
    let b = line.as_bytes();
    (0..b.len()).filter(|&i| b[i] == b'"' || b[i] == b'\'').any(|i| {
        let r = &b[i + 1..];
        let drive = r.len() >= 3 && r[0].is_ascii_alphabetic() && r[1] == b':' && (r[2] == b'\\' || r[2] == b'/');
        drive || [&b"/home/"[..], b"/mnt/", b"/c/"].iter().any(|p| r.starts_with(p))
    })
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
/// No `.rs` file under `laiath/crates` (src, tests, benches, build scripts) holds an absolute-path
/// literal outside [`ABS_PATH_ALLOW`]; comment lines are not scanned.
/// Why: tests and code must run from any checkout and model share; the CI job passes the roots in
/// (`LAIATH_MODEL_DIR`, `LAIATH_CRATES_DIR`). Fix: name the file relative to the model root with
/// `laiath_test_meta::model_path("<dir>/<file>")`, or relative to the checkout with
/// `laiath_test_meta::manifest_dir!()`; never add an absolute fallback.
fn no_absolute_path_literals() {
    let mut files = Vec::new();
    let mut crates: Vec<PathBuf> =
        fs::read_dir(crates_dir()).expect("crates dir").flatten().map(|e| e.path()).collect();
    crates.sort();
    for c in crates.iter().filter(|c| c.is_dir()) {
        for sub in fs::read_dir(c).expect("crate dir").flatten().map(|e| e.path()) {
            if sub.is_dir() && sub.file_name().is_some_and(|n| n != "target") {
                collect_rs(&sub, &mut files);
            } else if sub.extension().is_some_and(|x| x == "rs") {
                files.push(sub);
            }
        }
    }
    assert!(files.len() > 100, "scanned only {} .rs files under {}", files.len(), crates_dir().display());
    let mut used = vec![false; ABS_PATH_ALLOW.len()];
    let mut bad = Vec::new();
    for f in &files {
        let Ok(text) = fs::read_to_string(f) else { continue };
        let path = rel(f);
        if path == "laiath-diag/src/lint.rs" {
            continue; // this lint: its allowlist and patterns spell the paths it looks for
        }
        for (i, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("//") || !abs_path_literal(line) {
                continue;
            }
            match ABS_PATH_ALLOW.iter().position(|(p, needle, _)| path == *p && line.contains(needle)) {
                Some(k) => used[k] = true,
                None => bad.push(format!("{path}:{}: {}", i + 1, line.trim())),
            }
        }
    }
    assert!(
        bad.is_empty(),
        "absolute-path literals; use laiath_test_meta::model_path(\"<path under $LAIATH_MODEL_DIR>\") or laiath_test_meta::manifest_dir!(), with no absolute fallback:\n{}",
        bad.join("\n")
    );
    let stale: Vec<&str> = ABS_PATH_ALLOW.iter().zip(&used).filter(|(_, u)| !**u).map(|(a, _)| a.0).collect();
    assert!(stale.is_empty(), "ABS_PATH_ALLOW rows that match no line any more; remove them: {stale:?}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
/// `laiath_test_meta::resolve_model_path`: an unset or empty root and a missing file are errors
/// naming `LAIATH_MODEL_DIR` and `env-registry.md`; an existing path resolves.
fn model_path_needs_root_and_file() {
    use laiath_test_meta::{resolve_model_path, MODEL_DIR_VAR};
    use std::ffi::OsStr;
    for root in [None, Some(OsStr::new(""))] {
        let e = resolve_model_path(root, "a.gguf").expect_err("unset root");
        assert!(e.contains(MODEL_DIR_VAR) && e.contains("env-registry.md"), "{e}");
    }
    let root = crates_dir();
    let e = resolve_model_path(Some(root.as_os_str()), "__laiath_no_such_model__.gguf").expect_err("missing file");
    assert!(e.contains("__laiath_no_such_model__.gguf") && e.contains(MODEL_DIR_VAR), "{e}");
    assert_eq!(resolve_model_path(Some(root.as_os_str()), "laiath-diag/env-registry.md"), Ok(root.join("laiath-diag/env-registry.md")));
    assert_eq!(resolve_model_path(Some(root.as_os_str()), ""), Ok(root.clone()));
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
/// Every debug-class name must be read only through `laiath_diag::diag_env!` /
/// `diag_env_os!` (Rust) or `laiath_diag_getenv` (native), never `std::env`.
/// Why: SDL; a debug variable must take effect only in a build with the `diagnostics`
/// feature. Fix: change the read site to diag; do not reclassify the variable.
fn debug_names_read_through_diag_env() {
    let debug: HashSet<&str> = registry()
        .iter()
        .filter(|e| is_debug_class(&e.class))
        .map(|e| e.name.as_str())
        .collect();
    let bad: Vec<String> = scan()
        .into_iter()
        .filter(|(p, _, n, line)| {
            if !debug.contains(n.as_str()) {
                return false;
            }
            let t = line.trim_start();
            if is_native(p) {
                // Native: only the gated getenv wrapper or a comment may name it.
                return !(line.contains("laiath_diag_getenv(")
                    || t.starts_with("//")
                    || t.starts_with("/*")
                    || t.starts_with('*'));
            }
            !t.starts_with("//")
                && !READ_MARKERS.iter().any(|m| line.contains(m))
                && !WRITE_MARKERS.iter().any(|m| line.contains(m))
                && !name_only(line)
        })
        .map(|(p, l, n, _)| format!("{p}:{l}: {n}"))
        .collect();
    if !bad.is_empty() {
        eprintln!("{}", bad.join("\n"));
    }
    assert!(
        bad.is_empty(),
        "{} debug-class reads bypass diag_env: debug-class names must be read through laiath_diag::diag_env! / laiath_diag_getenv (they take effect only with the `diagnostics` build feature); do not classify a variable as tuning to avoid this",
        bad.len()
    );
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn no_stale_rows() {
    let used: HashSet<String> = scan().into_iter().map(|(_, _, n, _)| n).collect();
    let stale: Vec<&str> = registry()
        .iter()
        .map(|e| e.name.as_str())
        .filter(|n| !used.contains(*n))
        .collect();
    assert!(stale.is_empty(), "registry rows with no use in sources: {stale:?}");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn no_dynamic_names() {
    let mut bad = Vec::new();
    for f in scanned_files() {
        let Ok(text) = fs::read_to_string(&f) else { continue };
        for (i, line) in text.lines().enumerate() {
            if line.contains("\"LAIATH_{") || line.contains("concat!(\"LAIATH_") {
                bad.push(format!("{}:{}", rel(&f), i + 1));
            }
        }
    }
    assert!(bad.is_empty(), "dynamic LAIATH_ names:\n{}", bad.join("\n"));
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn registry_well_formed() {
    let text = include_str!("../env-registry.md");
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut problems: BTreeMap<usize, String> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        if !line.starts_with("| LAIATH_") {
            continue;
        }
        let cols: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() != 6 {
            problems.insert(i + 1, format!("{} columns, want 6", cols.len()));
            continue;
        }
        if seen.insert(cols[0], i + 1).is_some() {
            problems.insert(i + 1, format!("duplicate name {}", cols[0]));
        }
        if !CLASSES.contains(&cols[1]) {
            problems.insert(i + 1, format!("bad class {}", cols[1]));
        }
        if !["no", "r", "w", "rw"].contains(&cols[4]) {
            problems.insert(i + 1, format!("bad path {}", cols[4]));
        }
        if cols.iter().any(|c| c.is_empty()) {
            problems.insert(i + 1, "empty cell".to_string());
        }
    }
    assert!(problems.is_empty(), "env-registry.md problems: {problems:?}");
    assert_eq!(seen.len(), registry().len(), "registry() and table disagree");
}

#[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="none", api="none", judgment="deterministic-assert",)]
#[test]
fn every_member_declares_diagnostics() {
    let mut crates: Vec<PathBuf> = fs::read_dir(crates_dir())
        .expect("crates dir")
        .flatten()
        .map(|e| e.path().join("Cargo.toml"))
        .filter(|p| p.is_file())
        .collect();
    crates.sort();
    let mut bad = Vec::new();
    for m in crates {
        let text = fs::read_to_string(&m).unwrap_or_default();
        let mut in_features = false;
        let mut found = false;
        for line in text.lines() {
            let t = line.trim();
            if t.starts_with('[') {
                in_features = t == "[features]";
            } else if in_features
                && t.strip_prefix("diagnostics").is_some_and(|r| r.trim_start().starts_with('='))
            {
                found = true;
            }
        }
        if !found {
            bad.push(rel(&m));
        }
    }
    assert!(
        bad.is_empty(),
        "members without a `diagnostics` feature; add `diagnostics = []` under [features]:
{}",
        bad.join("
")
    );
}

mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
