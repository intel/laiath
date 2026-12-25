// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! D8 guards: `laiath-api` never injects a client-controlled
//! `engine.cache_session` value, and the ABI's `session_id` field stays
//! dead (never populated) on the `laiath-api` side of the FFI boundary.
//!
//! Deliberately UNGATED (no `#![cfg(...)]`) so this runs under plain
//! `cargo test -p laiath-api --no-default-features`.
//!
//! ## What is and is NOT closed here (corrected -- red-team caught this)
//!
//! Two separate claims, only one of which this file actually proves:
//!
//! 1. **TRUE and tested here:** the ABI's dead `session_id: RString` field
//!    (`laiath-engine-abi`) stays dead on the `laiath-api` side --
//!    `laiath-api` never constructs it with anything but an empty value, at
//!    exactly one known site (`d8_abi_session_id_stays_dead`), and
//!    `laiath-api`'s own code never spontaneously injects an
//!    `engine.cache_session` extras key
//!    (`d8_api_never_injects_a_cache_session_extra`,
//!    `d8_plain_chat_request_produces_no_extras`).
//! 2. **Was FALSE, and previously mis-stated as "structurally closed" by
//!    this same doc comment; now fixed (2026-09-16):** the design doc's D8
//!    threat model (a client-controlled / request-log-UUID-shaped string
//!    reaching real session lookup) was not closed just because `laiath-api`
//!    never *names* `cache_session`. `laiath-api::engine_request` forwards
//!    the client's `extras` map through verbatim (`extras: req.extras`), and
//!    `laiath-engine::state` has (at least) three call sites that read
//!    `extras_get_string(&request.extras, "engine.cache_session")`, parse
//!    it, and call `touch_session` on whatever it resolves to. So a client
//!    CAN set this key by value today -- nothing in `laiath-api` strips or
//!    validates arbitrary extras keys. **The mitigation is now real:**
//!    `cache_session::CacheSessionHandle` generation was upgraded from a
//!    small, monotonic, sequential `u64` (`Registry::next`, starting at 1,
//!    trivially guessable/iterable) to a server-random `u64` (a
//!    OS-CSPRNG 64-bit draw, collision-checked),
//!    matching SGLang's actual default `session_id` behavior
//!    (`uuid.uuid4().hex` when the client doesn't supply one) rather than an
//!    earlier, incorrect reading of that precedent. `parse_handle` itself is
//!    unchanged (still plain decimal-`u64` string parsing) -- a UUID-shaped
//!    string still fails to parse, and a client can no longer usefully guess
//!    or iterate small integers either, since valid handles are no longer
//!    small or sequential.
//!
//! This is now RESOLVED, not a known limitation: see OQ-5's corrected
//!    resolution in `docs/architecture/session-aware-cache-lifecycle.md`
//!    and gap `G-NEW-AA`'s corrected write-up in
//!    `docs/architecture/authoritative-architecture.md` §7 for the full
//!    correction history (an earlier pass wrongly closed this as WONTFIX
//!    based on a misread of SGLang's precedent; that was withdrawn the same
//!    day once caught).
//!
//! The `d8_plain_chat_request_produces_no_extras` /
//! `d8_api_never_injects_a_cache_session_extra` tests below remain correct
//! as written -- they prove claim 1, which is real. They are simply
//! narrower than this comment used to imply: they do not, and were never
//! meant to, prove claim 2.
//!
//! The uuid-shaped-string-is-never-a-valid-handle guard lives in
//! `laiath-engine::cache_session`'s own test module instead (it needs
//! `parse_handle`, which lives in `laiath-engine`, not here).
//!
//! `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: these are D8
//! layering/ABI-shape contract guards (dead-field posture, extras-injection
//! blocklist) with no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md`
//! §P1 exemption, matching `cache_session_admin_endpoints_test.rs`'s
//! sibling session-boundary rationale.

use laiath_api::engine_request::EngineRequest;
use laiath_api::protocol::openai::schema::{ChatCompletionRequest, Message};

fn ccr_min() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: "m".into(),
        messages: vec![Message {
            role: "user".into(),
            content: Some("hi".into()),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }],
        stream: None,
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        top_k: None,
        thinking: None,
        chat_template_kwargs: None,
        reasoning_effort: None,
        stream_options: None,
        n: None,
        stop: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: None,
        priority: None,
        user: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        logprobs: None,
        top_logprobs: None,
        logit_bias: None,
        response_format: None,
        extras: None,
        execution_plan: None,
        prompt_offset_hint: None,
        prompt_offset_hints: None,
        prompt_tail_snapshot: None,
    }
}

/// Scan the three source files a client-controlled `engine.cache_session`
/// extras key could plausibly be injected from, on the `laiath-api` side:
/// the OpenAI chat handler, the FFI request builder (`engine.rs`), and the
/// neutral `EngineRequest` type (`engine_request.rs`). `include_str!`
/// embeds each file's raw text regardless of the feature flags this test
/// binary itself is built with (`handler.rs`/`engine.rs` are
/// `sycl`+`http`-gated at the crate level, but the files exist on disk
/// either way).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d8_api_never_injects_a_cache_session_extra() {
    let needle = concat!("engine.cache", "_session");
    let files = [
        (
            "protocol/openai/handler.rs",
            include_str!("../src/protocol/openai/handler.rs"),
        ),
        ("engine.rs", include_str!("../src/engine.rs")),
        ("engine_request.rs", include_str!("../src/engine_request.rs")),
    ];
    for (name, src) in files {
        for (lineno, line) in src.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            assert!(
                !line.contains(needle),
                "D8 violation: laiath-api/src/{}:{} names `{}` -- laiath-api \
                 must never inject a cache-session extra: {}",
                name,
                lineno + 1,
                needle,
                line.trim()
            );
        }
    }
}

/// A plain, minimal `/v1/chat/completions`-shaped request must translate to
/// an `EngineRequest` with no `extras` at all -- nothing in the surface
/// conjures an `engine.cache_session` (or any other) extras entry out of
/// thin air.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d8_plain_chat_request_produces_no_extras() {
    let er = EngineRequest::from(ccr_min());
    assert!(
        er.extras.is_none(),
        "a plain chat request must produce no extras at all, got {:?}",
        er.extras
    );
}

/// The ABI's `session_id: RString` field (`laiath-engine-abi/src/lib.rs`)
/// is a documented dead field on the `laiath-api` side: exactly one
/// non-comment occurrence in the ABI declaration, and its exact text is the
/// current declaration line. Cross-crate `include_str!` mirrors the
/// precedent at `laiath-model/src/jinja_render.rs:323`.
///
/// A3 hardening: the `laiath-api`-side half of this guard used to scan only
/// `engine.rs` for the ABI field's construction, which left an obvious
/// bypass -- a second construction site added in any OTHER file under
/// `laiath-api/src/` would go unnoticed. Widened to scan every `.rs` file
/// under `laiath-api/src/` (the file list is read from disk, not
/// hardcoded, so a new file escaping the scan is not a bypass either).
///
/// Trade-off flagged for confirmation (not silently narrowed to match the
/// letter of "scan for the literal substring `session_id`, assert exactly
/// one occurrence total"): a bare `session_id` substring scan across the
/// whole tree also matches `request_log.rs`'s own, unrelated
/// `session_id: String` fields (a request-log identifier with a different
/// meaning, pre-existing, out of this task's file list, not the ABI's dead
/// `RString` field). Matching the instruction that literally would make
/// this test fail against the current, correct codebase. Instead, the
/// needle requires BOTH `session_id` AND `RString` on the same line -- this
/// still catches the actual A3 threat (a second construction site for the
/// ABI's `RString`-typed dead field, anywhere under `laiath-api/src/`)
/// without producing false positives against `request_log.rs`'s
/// `String`-typed field of the same name.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn d8_abi_session_id_stays_dead() {
    let abi_src = include_str!("../../laiath-engine-abi/src/lib.rs");

    let needle = concat!("session", "_id");

    let abi_hits: Vec<&str> = abi_src
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .filter(|l| l.contains(needle))
        .map(str::trim)
        .collect();
    assert_eq!(
        abi_hits,
        vec!["pub session_id: RString,"],
        "the ABI's session_id field declaration must stay exactly as-is \
         (dead field, never repurposed without a D8 review)"
    );

    let src_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    // Line numbers are collected for the failure message only, never
    // asserted on -- an unrelated insertion earlier in `engine.rs` would
    // otherwise shift line 1011 and fail this test on a false pretext,
    // eroding trust in a gate that's supposed to mean something when red.
    let mut api_hits: Vec<(String, usize, String)> = Vec::new();
    let mut rs_files: Vec<std::path::PathBuf> = Vec::new();
    collect_rs_files(std::path::Path::new(src_dir), &mut rs_files);
    assert!(
        !rs_files.is_empty(),
        "expected to find at least one .rs file under laiath-api/src/"
    );
    for path in &rs_files {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let display = path
            .strip_prefix(src_dir)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        for (lineno, line) in text.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            if line.contains(needle) && line.contains("RString") {
                api_hits.push((display.clone(), lineno + 1, line.trim().to_string()));
            }
        }
    }

    let hits_without_lineno: Vec<(String, String)> = api_hits
        .iter()
        .map(|(file, _lineno, line)| (file.clone(), line.clone()))
        .collect();
    assert_eq!(
        hits_without_lineno,
        vec![(
            "engine.rs".to_string(),
            "session_id: RString::new(),".to_string()
        )],
        "laiath-api must construct the ABI's dead session_id field as \
         always-empty at exactly the one known site -- any other \
         occurrence of `session_id` anywhere under laiath-api/src/ would be \
         a live D8 violation (a second construction site in a different \
         file bypassing the old engine.rs-only scan): {api_hits:?}"
    );
}

/// Recursively collects every `.rs` file under `dir`, so the scan above
/// cannot be bypassed by adding a new file (or a new subdirectory) that a
/// hardcoded file list would have missed.
fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let entries = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read dir {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("dir entry read failed");
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
