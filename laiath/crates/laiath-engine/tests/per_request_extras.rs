// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the per-request `extras_get_flag` helper used by the
//! `engine.disable_mtp` / `engine.disable_radix` overrides.
//!
//! The helper itself lives in `laiath_engine::state` (private module).
//! These tests deliberately re-implement a thin standalone copy with the
//! exact same semantics so we can exercise the truthy-string parsing
//! without dragging in a full engine spin-up. The integration with
//! `handle_open` is covered by the live-server WL-02 / WL-06 paired
//! runs — wiring a true engine fixture from a unit test is out of scope.
//!
//! Update both copies in lock-step if the parsing rules change.

use abi_stable::nonexhaustive_enum::NonExhaustive;
use abi_stable::std_types::{RString, RVec};
use laiath_engine_abi::{RKv, RKvVariantVariant};

/// Mirror of `laiath_engine::state::extras_get_flag` (private). See the
/// module-level comment above for the lock-step contract.
fn extras_get_flag(extras: &RVec<RKv>, key: &str) -> bool {
    let Some(kv) = extras.iter().find(|kv| kv.key.as_str() == key) else {
        return false;
    };
    match kv.value.as_enum() {
        Ok(RKvVariantVariant::Bool(b)) => *b,
        Ok(RKvVariantVariant::String(s)) => {
            matches!(
                s.as_str().trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "y"
            )
        }
        _ => false,
    }
}

fn extras_with_string(key: &str, value: &str) -> RVec<RKv> {
    let mut v = RVec::new();
    v.push(RKv {
        key: RString::from(key),
        value: NonExhaustive::new(RKvVariantVariant::String(RString::from(value))),
    });
    v
}

fn extras_with_bool(key: &str, value: bool) -> RVec<RKv> {
    let mut v = RVec::new();
    v.push(RKv {
        key: RString::from(key),
        value: NonExhaustive::new(RKvVariantVariant::Bool(value)),
    });
    v
}

fn extras_with_int(key: &str, value: i64) -> RVec<RKv> {
    let mut v = RVec::new();
    v.push(RKv {
        key: RString::from(key),
        value: NonExhaustive::new(RKvVariantVariant::Int(value)),
    });
    v
}

/// Mirror of `laiath_engine::state::extras_get_int` (private). Same
/// lock-step contract as `extras_get_flag` above — used to test the
/// `engine.thinking_budget` round trip (api `merge_request_extras` ->
/// engine `extras_get_int`) without a live engine spin-up.
fn extras_get_int(extras: &RVec<RKv>, key: &str) -> Option<i64> {
    let kv = extras.iter().find(|kv| kv.key.as_str() == key)?;
    match kv.value.as_enum() {
        Ok(RKvVariantVariant::Int(i)) => Some(*i),
        Ok(RKvVariantVariant::String(s)) => s.as_str().trim().parse::<i64>().ok(),
        _ => None,
    }
}

#[test]
fn test_extras_get_bool_truthy() {
    // String forms accepted by the helper. Brief calls out
    // "1" / "true" / "yes"; "y" + case-insensitivity follow naturally
    // from `to_ascii_lowercase()` on user-typed values.
    for value in ["1", "true", "yes", "y", "TRUE", "Yes", " 1 "] {
        let extras = extras_with_string("engine.disable_mtp", value);
        assert!(
            extras_get_flag(&extras, "engine.disable_mtp"),
            "expected {value:?} to parse as truthy"
        );
    }
    // Native Bool variant must round-trip.
    let extras = extras_with_bool("engine.disable_mtp", true);
    assert!(extras_get_flag(&extras, "engine.disable_mtp"));
}

#[test]
fn test_extras_get_bool_falsy() {
    for value in ["0", "false", "no", "n", "FALSE", "No"] {
        let extras = extras_with_string("engine.disable_mtp", value);
        assert!(
            !extras_get_flag(&extras, "engine.disable_mtp"),
            "expected {value:?} to parse as falsy"
        );
    }
    // Native Bool(false).
    let extras = extras_with_bool("engine.disable_mtp", false);
    assert!(!extras_get_flag(&extras, "engine.disable_mtp"));
    // Missing key defaults to false (not panic, not Option::None).
    let empty: RVec<RKv> = RVec::new();
    assert!(!extras_get_flag(&empty, "engine.disable_mtp"));
}

#[test]
fn test_extras_get_bool_unknown_string() {
    // Defensive default: anything we don't explicitly recognize is
    // false. Prevents typos like "maybe", "on", "enabled" from silently
    // disabling the feature in production. If this list needs to grow
    // (e.g. accept "on"), update both this test and the helper in
    // state.rs together.
    for value in ["maybe", "on", "enabled", "", "1.0", "yep"] {
        let extras = extras_with_string("engine.disable_mtp", value);
        assert!(
            !extras_get_flag(&extras, "engine.disable_mtp"),
            "expected {value:?} to default to falsy"
        );
    }
}

/// `engine.thinking_budget` round trip: the api side (`merge_request_extras`
/// in `laiath-api/src/engine.rs`) pushes `Thinking::budget_tokens()` as an
/// `RKvVariantVariant::Int`; the engine side (`extras_get_int` in
/// `laiath-engine/src/state.rs`) reads it back. This exercises exactly that
/// shape (a native `Int` KV under the `engine.thinking_budget` key) end to
/// end through the mirrored helper above.
#[test]
fn test_thinking_budget_extras_roundtrip() {
    // A representative budget (well within MAX_THINKING_TOKENS = 8192).
    let extras = extras_with_int("engine.thinking_budget", 2048);
    assert_eq!(
        extras_get_int(&extras, "engine.thinking_budget"),
        Some(2048)
    );

    // Decimal-string fallback also round-trips (mirrors `engine.top_logprobs`'s
    // existing dual-format support).
    let extras = extras_with_string("engine.thinking_budget", "512");
    assert_eq!(
        extras_get_int(&extras, "engine.thinking_budget"),
        Some(512)
    );

    // Missing key -> None (no budget forwarded, e.g. `thinking: true` with
    // no numeric budget).
    let empty: RVec<RKv> = RVec::new();
    assert_eq!(extras_get_int(&empty, "engine.thinking_budget"), None);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
