// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D9 layering gate 1: `laiath-cache` must never learn what a "session" is.
//!
//! Sibling gates: `laiath-engine/src/cache_session.rs`'s `d9_layering_gate`
//! (gate 2 -- `SessionEntry` never names a cache resource handle) is the
//! mirror-image check in the other direction, and predates this file.
//!
//! Pattern follows `laiath-kernels/tests/shift_group_left_guard_test.rs`
//! (`include_str!` + skip-comment-lines + assert-on-a-count/needle-list) and
//! the in-repo `d9_layering_gate` at `laiath-engine/src/cache_session.rs`
//! (needles assembled via `concat!` so this test's own source text can
//! never self-match).
//!
//! ## Known-safe false positives (do NOT trigger the needle list below --
//! confirmed by direct substring inspection, not just assumed)
//!
//! - `pub struct Session` at `cache.rs:65` -- a pre-existing per-inference
//!   KV-cache struct (block layout / paging), unrelated to session
//!   *identity*. Contains the substring "Session" but NOT "SessionId" /
//!   "SessionHandle" / "SessionRegistry" / "SessionKey".
//! - `acquire_session_ref` / `release_session_ref` (`radix.rs`, currently
//!   around lines 6061 / 6161) -- token-path-addressed refcount verbs; no
//!   session *identity* ever crosses into `laiath-cache` through them, the
//!   caller (`laiath-engine`) always operates by token path. Neither name
//!   contains `session_id` or `session_handle` as a substring (verified:
//!   "session_ref" != "session_id" / "session_handle").
//! - `session_ref: AtomicU32` (`PrefixMeta` field, `radix.rs`) -- the D12
//!   refcount field, sanctioned by design. Same substring argument as above.
//!
//! These are recorded here as evidence for why the needle list below is
//! exactly these 6 strings and no broader/narrower.
//!
//! `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: these are D9
//! source-level layering-boundary gates (no session identity may cross into
//! `laiath-cache`) with no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`
//! §P1 exemption, matching `cache_session_admin_endpoints_test.rs`'s sibling
//! session-boundary rationale.
//!
//! ## Why there are TWO checks, not just the needle list
//!
//! A blocklist lint is only as good as its needles, and this one's needles
//! were demonstrably dodgeable: `SessionID` (different casing),
//! `session_key` (the snake_case twin of a needle that IS listed in
//! CamelCase), `SessionUuid`, … all passed the needle scan while being
//! functionally identical leaks. So `d9_cache_names_no_session_identity`
//! (blocklist, the explicitly named threats) is backed by
//! `d9_cache_declares_no_unsanctioned_session_identifier` (ALLOWLIST: every
//! identifier containing "session", in any casing, must be individually
//! sanctioned). The allowlist is the load-bearing one; the needle list is
//! kept for its precise, self-documenting failure message.

/// Every `laiath-cache` source file, as `(display path, source text)`.
///
/// Shared by all tests below so they cannot drift apart
/// (`d9_gate_file_list_covers_every_cache_module` checks that this list has
/// no gaps against the `mod` declarations in the files themselves).
///
/// `lib.rs` is included deliberately: it is the crate's public API root, so
/// a `pub struct SessionId` or a `pub use` re-export placed there is the
/// single most direct way to violate gate 1.
fn scanned_modules() -> Vec<(&'static str, &'static str)> {
    vec![
        ("lib.rs", include_str!("../src/lib.rs")),
        ("backend.rs", include_str!("../src/backend.rs")),
        ("memory.rs", include_str!("../src/memory.rs")),
        ("cache.rs", include_str!("../src/cache.rs")),
        ("dropkv.rs", include_str!("../src/dropkv.rs")),
        ("eviction_policy.rs", include_str!("../src/eviction_policy.rs")),
        ("kv_tiers.rs", include_str!("../src/kv_tiers.rs")),
        ("mamba_lru.rs", include_str!("../src/mamba_lru.rs")),
        ("radix.rs", include_str!("../src/radix.rs")),
        ("radix_publish_lifecycle_tests.rs", include_str!("../src/radix_publish_lifecycle_tests.rs")),
        ("shared_block_pool.rs", include_str!("../src/shared_block_pool.rs")),
        ("stats.rs", include_str!("../src/stats.rs")),
    ]
}

/// Non-comment lines only. Line comments are prose (the design-doc
/// cross-references in `radix.rs` legitimately name `SessionRegistry` /
/// `SessionId` / `cache_session_verbs`), not layering violations. A needle
/// in a *trailing* comment still trips the scan -- a false positive, which
/// is the safe direction for a gate like this.
fn code_lines(src: &'static str) -> impl Iterator<Item = (usize, &'static str)> {
    src.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim_start().starts_with("//"))
        .map(|(i, line)| (i + 1, line))
}

/// Split a line into Rust identifier-ish tokens (also catches identifiers
/// inside string literals, which is intentional -- an extras key named
/// `"session_id"` is as much a leak as a field of that name).
fn identifiers(line: &str) -> impl Iterator<Item = &str> {
    line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|t| !t.is_empty())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_cache_names_no_session_identity() {
    let needles = [
        concat!("Session", "Id"),
        concat!("Session", "Handle"),
        concat!("Session", "Registry"),
        concat!("Session", "Key"),
        concat!("session", "_id"),
        concat!("session", "_handle"),
    ];

    for (name, src) in scanned_modules() {
        for (lineno, line) in code_lines(src) {
            for needle in needles {
                assert!(
                    !line.contains(needle),
                    "D9 violation: laiath-cache/src/{}:{} names `{}` in \
                     code -- laiath-cache must never learn what a session \
                     is: {}",
                    name,
                    lineno,
                    needle,
                    line.trim()
                );
            }
        }
    }
}

/// The ALLOWLIST half of gate 1, and the reason the blocklist above is not
/// sufficient on its own: every identifier in `laiath-cache` code that
/// contains "session" (case-insensitively) must appear here. This is a
/// text lint, not a compiler, so its guarantee is honest in three tiers,
/// not one:
/// 1. HARD (compile-time, not just this lint): `laiath-cache/Cargo.toml`'s
///    `[dependencies]` is `thiserror` + `tracing` only, so this crate can
///    never even *name* an engine-defined session TYPE (`CacheSessionHandle`,
///    `SessionEntry`, ...) -- there is nothing to import. That is a real
///    dependency-graph impossibility, independent of anything below.
/// 2. SOFT (this lint): no session-*spelled* identifier -- any casing or
///    word-boundary variant of "session" (`SessionID`, `session_key`,
///    `SessionUuid`, `sess` doesn't count, `Session_ID` would) -- escapes
///    unreviewed; a new one is caught by construction, without anyone
///    having had to predict its exact spelling.
/// 3. NOT guaranteed by either 1 or 2: a session identity smuggled in as an
///    opaque primitive under an unrelated, non-"session"-spelled name (an
///    `owner: u64`, a `sid`, a `tenant`). No text lint can catch that --
///    closing that residual is a code-review responsibility, not a
///    mechanical one.
///
/// Every entry below is a sanctioned token-path-addressed name -- none of
/// them carries session *identity* into `laiath-cache`:
/// - `Session` -- `cache.rs`'s pre-existing per-inference KV-cache struct
///   (block layout / paging), plus its use sites.
/// - `session_ref` / `session_ref_for_test` / `acquire_session_ref` /
///   `release_session_ref` -- D12's refcount field and its verbs; the
///   caller always addresses them BY TOKEN PATH.
/// - `blocks_per_session` -- a capacity number, not an identity.
/// - `session_serde_tests` -- a test-module name.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_cache_declares_no_unsanctioned_session_identifier() {
    const SANCTIONED: &[&str] = &[
        "Session",
        "session_ref",
        "session_ref_for_test",
        "acquire_session_ref",
        "release_session_ref",
        "blocks_per_session",
        "session_serde_tests",
    ];

    for (name, src) in scanned_modules() {
        for (lineno, line) in code_lines(src) {
            for ident in identifiers(line) {
                if !ident.to_ascii_lowercase().contains("session") {
                    continue;
                }
                assert!(
                    SANCTIONED.contains(&ident),
                    "D9 violation: laiath-cache/src/{}:{} declares/uses the \
                     unsanctioned session-flavoured identifier `{}` -- \
                     laiath-cache must never learn what a session is. If this \
                     name is genuinely token-path-addressed and carries no \
                     session identity, add it to SANCTIONED here WITH a \
                     justification, so the exemption is reviewed rather than \
                     assumed: {}",
                    name,
                    lineno,
                    ident,
                    line.trim()
                );
            }
        }
    }
}

/// Scans a single non-comment line for every standalone `mod` token and
/// tries to confidently classify each one as either:
/// - a `mod X;` declaration (name followed, after whitespace, by `;`) --
///   returned, or
/// - a `mod X { ... }` inline module (name followed, after whitespace, by
///   `{`) -- intentionally NOT returned (it's already inside a scanned
///   file, nothing to resolve), or
/// - anything else -- the caller is told to FAIL loudly rather than
///   silently skip, because a `mod` token this parser can't classify might
///   be a `mod X;` declaration in a shape it wasn't taught to recognize
///   (trailing comment, `#[cfg(...)]`/`pub(super)` prefix, two decls on one
///   line, ...).
///
/// This is a substring/token scan, not a full-line-prefix match, so it
/// catches `pub mod leak; // note`, `#[cfg(feature = "sycl")] mod x;`,
/// `pub(super) mod x;`, and `mod a; mod b;` on one line -- all of which the
/// old `trimmed.strip_prefix("pub mod ")`-style full-line match silently
/// `continue`d past.
fn scan_mod_tokens(path: &str, lineno: usize, line: &str) -> Vec<String> {
    let chars: Vec<char> = line.chars().collect();
    let n = chars.len();
    let mut names = Vec::new();
    let mut i = 0usize;
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';

    while i + 3 <= n {
        let is_mod_here = chars[i] == 'm' && chars[i + 1] == 'o' && chars[i + 2] == 'd';
        let before_ok = i == 0 || !is_ident(chars[i - 1]);
        let after_ok = i + 3 == n || !is_ident(chars[i + 3]);
        if !(is_mod_here && before_ok && after_ok) {
            i += 1;
            continue;
        }

        // Standalone `mod` token found at [i, i+3). Try to parse `mod
        // <ident> ;` or `mod <ident> {` starting right after it.
        let mut j = i + 3;
        while j < n && chars[j].is_whitespace() {
            j += 1;
        }
        let ident_start = j;
        while j < n && is_ident(chars[j]) {
            j += 1;
        }
        let ident_end = j;
        let mut k = ident_end;
        while k < n && chars[k].is_whitespace() {
            k += 1;
        }

        if ident_end > ident_start && k < n && chars[k] == ';' {
            names.push(chars[ident_start..ident_end].iter().collect());
            i = k + 1;
            continue;
        }
        if ident_end > ident_start && k < n && chars[k] == '{' {
            // Inline `mod X { .. }` -- not a cross-file declaration, and
            // deliberately not recorded. Continue scanning after it.
            i = k + 1;
            continue;
        }

        panic!(
            "laiath-cache/src/{path}:{lineno} contains a standalone `mod` \
             token that d9_gate_file_list_covers_every_cache_module cannot \
             confidently parse as either a `mod X;` declaration or a `mod \
             X {{ .. }}` inline module -- fix this parser rather than \
             silently skipping a line that might be a real declaration: {}",
            line.trim()
        );
    }

    names
}

/// Guards against a future new `laiath-cache` module silently escaping the
/// gates above: every `mod X;` declared in any scanned file (`pub`, `pub
/// (crate)`, `pub(super)` or private, at any nesting depth, however it's
/// spelled on the line) must resolve to a file that is itself in
/// `scanned_modules()`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="blocked", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_gate_file_list_covers_every_cache_module() {
    let scanned = scanned_modules();
    let scanned_paths: Vec<&str> = scanned.iter().map(|(p, _)| *p).collect();
    let mut declared_total = 0usize;

    for (path, src) in &scanned {
        // Directory this file's child modules live in: "" for `lib.rs` and
        // other top-level files, "<dir>/" for a `<dir>/mod.rs` child.
        let dir = match path.rsplit_once('/') {
            Some((parent, _)) => format!("{parent}/"),
            None => String::new(),
        };
        for (lineno, line) in code_lines(src) {
            for name in scan_mod_tokens(path, lineno, line) {
                declared_total += 1;
                let as_file = format!("{dir}{name}.rs");
                let as_dir = format!("{dir}{name}/mod.rs");
                assert!(
                    scanned_paths.contains(&as_file.as_str())
                        || scanned_paths.contains(&as_dir.as_str()),
                    "laiath-cache/src/{path} declares `mod {name};` but \
                     `d9_layering_gate_test.rs`'s scanned_modules() covers \
                     neither `{as_file}` nor `{as_dir}` -- add it so the D9 \
                     gates above actually scan it."
                );
            }
        }
    }

    assert!(
        declared_total >= 9,
        "sanity: expected to find at least the 9 `pub mod X;` declarations \
         in lib.rs, found {declared_total} across all scanned files"
    );
}

/// B3: `#[path` / `include!(` evasion guard. Either construct can point a
/// module declaration or a source inclusion at a file this test's
/// `scanned_modules()` list doesn't know about, sidestepping the coverage
/// check above entirely. Neither has any legitimate use in this crate
/// today, so their mere presence (on a non-comment line) is the violation.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d9_gate_rejects_path_attribute_and_include_macro_evasion() {
    for (name, src) in scanned_modules() {
        for (lineno, line) in code_lines(src) {
            assert!(
                !line.contains("#[path"),
                "laiath-cache/src/{name}:{lineno} uses `#[path` -- this can \
                 point a module declaration at a file `scanned_modules()` \
                 doesn't cover, evading the D9 coverage gate: {}",
                line.trim()
            );
            assert!(
                !line.contains("include!("),
                "laiath-cache/src/{name}:{lineno} uses `include!(` -- this \
                 can splice in source from a file `scanned_modules()` \
                 doesn't cover, evading the D9 coverage gate: {}",
                line.trim()
            );
        }
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
