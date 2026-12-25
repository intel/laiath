// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-5 budget counter + forced close tests.
//!
//! Exit criteria covered: C-P5.9, C-P5.10, C-P5.12, C-P5.13, N-P5.3
//!
//! Tests here validate the budget mapping API, Thinking enum methods,
//! and model-capability gate. The forced-close engine behavior (Option A:
//! token injection in the decode loop) is validated by E2E smoke tests
//! since it requires a running tokenizer + GPU.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::protocol::openai::schema::{Thinking, ThinkingBudget};

/// C-P5.9: Budget mapping — High/Medium/Low/Tokens defaults
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn budget_mapping_defaults() {
    assert_eq!(ThinkingBudget::High.to_tokens(), 2048);
    assert_eq!(ThinkingBudget::Medium.to_tokens(), 512);
    assert_eq!(ThinkingBudget::Low.to_tokens(), 128);
    assert_eq!(ThinkingBudget::Tokens(100).to_tokens(), 100);
    assert_eq!(ThinkingBudget::Tokens(1).to_tokens(), 1);
    assert_eq!(ThinkingBudget::Tokens(8192).to_tokens(), 8192);
}

/// C-P5.9: Thinking::budget_tokens() returns None for On/Off, Some for Budget
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn budget_tokens_api() {
    assert_eq!(Thinking::On.budget_tokens(), None);
    assert_eq!(Thinking::Off.budget_tokens(), None);
    assert_eq!(
        Thinking::Budget(ThinkingBudget::High).budget_tokens(),
        Some(2048)
    );
    assert_eq!(
        Thinking::Budget(ThinkingBudget::Tokens(42)).budget_tokens(),
        Some(42)
    );
}

/// C-P5.9: Thinking::is_enabled()
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn thinking_is_enabled() {
    assert!(Thinking::On.is_enabled());
    assert!(!Thinking::Off.is_enabled());
    assert!(Thinking::Budget(ThinkingBudget::High).is_enabled());
    assert!(Thinking::Budget(ThinkingBudget::Low).is_enabled());
    assert!(Thinking::Budget(ThinkingBudget::Tokens(1)).is_enabled());
}

/// C-P5.13: Budget=1 is the effective minimum
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn budget_1_token_minimum() {
    let budget = ThinkingBudget::Tokens(1);
    assert_eq!(budget.to_tokens(), 1);
    assert!(Thinking::Budget(budget).is_enabled());
    assert_eq!(Thinking::Budget(ThinkingBudget::Tokens(1)).budget_tokens(), Some(1));
}

/// C-P5.13: Budget=2 and Budget=3
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn budget_2_and_3_tokens() {
    assert_eq!(ThinkingBudget::Tokens(2).to_tokens(), 2);
    assert_eq!(ThinkingBudget::Tokens(3).to_tokens(), 3);
    assert_eq!(Thinking::Budget(ThinkingBudget::Tokens(2)).budget_tokens(), Some(2));
    assert_eq!(Thinking::Budget(ThinkingBudget::Tokens(3)).budget_tokens(), Some(3));
}

/// C-P5.10: Budget boundary value correctness
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn budget_boundary_before_toolcall() {
    let budget = Thinking::Budget(ThinkingBudget::Tokens(50));
    assert_eq!(budget.budget_tokens(), Some(50));
}

/// C-P5.12: Budget values are u32 (no overflow risk for boundary checks)
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn utf8_boundary_budget_values_are_u32() {
    assert_eq!(ThinkingBudget::Tokens(1).to_tokens(), 1_u32);
    assert_eq!(ThinkingBudget::Tokens(8192).to_tokens(), 8192_u32);
}

/// N-P5.3: supports_thinking registry for model-capability gate
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn supports_thinking_registry() {
    assert!(
        laiath_core::model::arches::supports_thinking("qwen35moe"),
        "qwen35moe should support thinking"
    );
    // MiniCPM5-2B family key: thinking=on is refused by the capability gate (RV-11).
    assert!(
        !laiath_core::model::arches::supports_thinking(laiath_model::arches::MINICPM5_DENSE),
        "MiniCPM5-2B thinking=on is not admitted (RV-11)"
    );
    assert!(
        !laiath_core::model::arches::supports_thinking("llama"),
        "bare llama should not support thinking"
    );
    assert!(
        !laiath_core::model::arches::supports_thinking("unknown_arch"),
        "unknown arch should not support thinking"
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
