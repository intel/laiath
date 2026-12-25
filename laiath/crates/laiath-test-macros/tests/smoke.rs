// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end smoke test for the `#[laiath_test]` → `linkme` → JSONL path.
//!
//! Lives inside `laiath-test-macros/tests/` (an integration-test binary) so
//! PR-0 modifies zero existing workspace crates. The `laiath-test-meta`
//! dependency is reached via `[dev-dependencies]` path-dep — the same form
//! PR-1+ consumers will use, so the symbol-collection path under test is the
//! same path exercised in production (plan §6 path-dep symmetry AC).

use laiath_test_macros::laiath_test;

#[laiath_test(
    wl = "WL-04",
    suite = "CI",
    tier = "T2",
    status = "active",
    needs_gpu = "no",
    model = "qwen3-8b",
    feature = "M5-spec-decode",
    exe = "laiath-api",
    api = "OpenAI:/v1/chat/completions",
    judgment = "deterministic-assert"
)]
#[test]
fn smoke_basic() {
    // The macro emits a sibling static; the function body itself is just a
    // marker that the harness runs.
}

#[laiath_test(
    wl = "WL-04,WL-05",
    suite = "CI,Pre-Checkin",
    status = "active",
    needs_gpu = "no",
    model = "qwen3-8b"
)]
#[test]
fn smoke_default_tier() {
    // No tier= ; emitted TestMeta should have tier="T2", tier_explicit=false.
}

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §5.2 manifest cross-product demonstrator: a single test annotation
// with multi-value `model=` AND multi-value `quant=` that should expand to
// 2×2=4 manifest rows under `04-29-catalog-model-quant-cols`.
#[laiath_test(
    wl = "WL-04",
    suite = "Pre-Checkin",
    tier = "T2",
    status = "active",
    needs_gpu = "no",
    model = "qwen3-8b,qwen3.5-moe",
    quant = "Q5_K_M,Q6_K",
    feature = "M5-spec-decode"
)]
#[test]
fn smoke_multi_model_quant_crossproduct() {
    let _ = ();
}

// R3 positive-acceptance probe for `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` R2 follow-ups: confirm the proc-macro
// ACCEPTS `model="server-bound"` (the new meta-value introduced for tests
// that bind to whichever GGUF the live server has loaded). Mirrors the pytest
// probe under workloads/tests_e2e/ — see ADR-K082-server-bound for rationale.
#[laiath_test(
    wl = "WL-04",
    suite = "CI",
    tier = "e2e",
    status = "active",
    needs_gpu = "server-only",
    model = "server-bound"
)]
#[test]
fn smoke_server_bound_probe() {
    let _ = ();
}

#[test]
fn registry_populated() {
    let n = laiath_test_meta::LINKME_REGISTRY.iter().count();
    assert!(
        n >= 2,
        "expected at least 2 TestMeta entries from #[laiath_test]; saw {n}"
    );

    let names: Vec<&str> = laiath_test_meta::LINKME_REGISTRY
        .iter()
        .map(|m| m.fn_name)
        .collect();
    assert!(names.contains(&"smoke_basic"));
    assert!(names.contains(&"smoke_default_tier"));

    let default_meta = laiath_test_meta::LINKME_REGISTRY
        .iter()
        .find(|m| m.fn_name == "smoke_default_tier")
        .unwrap();
    assert_eq!(default_meta.tier, "T2");
    assert!(!default_meta.tier_explicit, "default-tier must record tier_explicit=false");

    let explicit_meta = laiath_test_meta::LINKME_REGISTRY
        .iter()
        .find(|m| m.fn_name == "smoke_basic")
        .unwrap();
    assert_eq!(explicit_meta.tier, "T2");
    assert!(explicit_meta.tier_explicit);
    assert_eq!(explicit_meta.wl, &["WL-04"]);
}

#[test]
fn jsonl_dump_serializes() {
    // Round-trip one entry through serde_json to prove the schema is intact.
    let m = laiath_test_meta::LINKME_REGISTRY
        .iter()
        .find(|m| m.fn_name == "smoke_basic")
        .unwrap();
    let s = serde_json::to_string(m).expect("serialize TestMeta");
    assert!(s.contains("\"fn_name\":\"smoke_basic\""));
    assert!(s.contains("\"tier\":\"T2\""));
    assert!(s.contains("\"tier_explicit\":true"));
}

#[test]
fn trybuild_ui() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/bad_enum.rs");
    t.compile_fail("tests/ui/comma_empty.rs");
    t.compile_fail("tests/ui/comma_trailing.rs");
    t.compile_fail("tests/ui/unknown_key.rs");
    // ADR-4 / ADR-5 cross-axis validation (A8). Rules 1+2 are unconditional;
    // Rule 3 is gated behind LAIATH_MARKER_STRICT=1 (see lib.rs comment) and
    // is therefore not exercised in the default trybuild matrix.
    t.compile_fail("tests/ui/rule1_missing_model.rs");
    t.compile_fail("tests/ui/rule2_model_agnostic_mix.rs");
    t.pass("tests/ui/comma_whitespace.rs");
    t.pass("tests/ui/default_tier.rs");
    t.pass("tests/ui/tokio_order_a.rs");
    t.pass("tests/ui/tokio_order_b.rs");
    t.pass("tests/ui/async_fn.rs");
    t.pass("tests/ui/unsafe_fn.rs");
    t.pass("tests/ui/generic_fn.rs");
}

// Canonical one-line idiom (LOCKED) for the per-binary metadata-dump path.
#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
