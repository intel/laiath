// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Grammar-constrained decoding for LAIATH, backed by
//! [llguidance](https://github.com/guidance-ai/llguidance).
//!
//! Slice-1 scope: adapter layer only. Compiles LAIATH's BPE tokenizer to
//! llguidance's [`TokenizerEnv`], ports the Qwen3.5/3.6 XML-in-XML
//! envelope's Lark generator from the Python probe, caches compiled
//! grammars by schema hash, and exposes per-request [`GrammarSession`]s.
//!
//! Later slices wire this into the HTTP handler, the SYCL bitmask kernel,
//! and the MTP verification loop.

pub mod cache;
pub mod factory;
pub mod json_schema;
pub mod qwen_envelope;
pub mod session;
pub mod tokenizer;

pub use cache::{keyed_schema_hash, schema_hash, GrammarCache, DEFAULT_CAPACITY};
pub use factory::{install_global, try_global, GrammarSystem};
pub use json_schema::{
    json_object_grammar, response_format_base_schema, response_format_payload_to_grammar,
    response_format_to_grammar,
};
pub use qwen_envelope::{function_name, tools_to_lark, tools_to_lark_named};
pub use session::GrammarSession;
pub use tokenizer::LaiathTokenizerEnv;

// Re-export SimpleVob so API-layer callers don't need a direct toktrie dep.
pub use toktrie::SimpleVob;

/// Set disallowed logits to `f32::NEG_INFINITY` per the SimpleVob mask.
///
/// Bits *set* in `mask` represent *allowed* tokens (llguidance convention);
/// any token whose bit is unset and lies within `logits.len()` has its
/// logit replaced. Tokens beyond `logits.len()` or beyond `mask.len()` are
/// left alone — the sampler sees them as unchanged.
pub fn apply_mask_to_logits_cpu(logits: &mut [f32], mask: &SimpleVob) {
    let n = logits.len().min(mask.len());
    for (idx, logit) in logits.iter_mut().enumerate().take(n) {
        if !mask.is_allowed(idx as u32) {
            *logit = f32::NEG_INFINITY;
        }
    }
}

/// Errors surfaced by this crate. The three variants map onto the three
/// HTTP 422 error codes the API will emit in slice-2
/// (`grammar_compile_failed`, `tool_not_found`/`invalid_schema`, and a
/// generic runtime wrap for mid-decode failures).
#[derive(Debug, thiserror::Error)]
pub enum GrammarError {
    /// Grammar compilation failed — llguidance rejected the Lark/JSON
    /// schema input.
    #[error("grammar compile failed: {0}")]
    Compile(String),

    /// Input schema was structurally invalid (missing fields, unknown
    /// `tool_choice` function, etc).
    #[error("invalid schema: {0}")]
    Schema(String),

    /// Runtime failure during token-by-token matching.
    #[error("grammar runtime error: {0}")]
    Runtime(String),
}

#[cfg(test)]
mod mask_apply_tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
    // (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_mask_sets_neg_infinity() {
        let mut logits = vec![0.1, 0.2, 0.3, 0.4, 0.5];
        let mut mask = SimpleVob::alloc(5);
        mask.allow_token(1);
        mask.allow_token(3);
        apply_mask_to_logits_cpu(&mut logits, &mask);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        assert_eq!(logits[1], 0.2);
        assert_eq!(logits[2], f32::NEG_INFINITY);
        assert_eq!(logits[3], 0.4);
        assert_eq!(logits[4], f32::NEG_INFINITY);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M6-grammar", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_mask_handles_logits_longer_than_mask() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        let mut mask = SimpleVob::alloc(2);
        mask.allow_token(0);
        apply_mask_to_logits_cpu(&mut logits, &mask);
        // Only the first 2 entries are masked; tail is untouched.
        assert_eq!(logits[0], 1.0);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        assert_eq!(logits[2], 3.0);
        assert_eq!(logits[3], 4.0);
    }

    mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
}
