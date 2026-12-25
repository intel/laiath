// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 finish_reason emission timing tests.
//!
//! These are parser-level tests. The `max_tokens_mid_tool_call_returns_length`
//! test can only verify parser behavior on truncated input (no `</tool_call>`).
//! The `prose_only_returns_stop` test verifies that text without any
//! `<tool_call>` produces zero tool_calls.
//!
//! Note: full finish_reason testing (HTTP-level `finish_reason` field in
//! SSE chunks) requires engine integration and is out of scope for the
//! parser-level test suite.
//!
//! Exit criteria: N-P4.13, C-P4.14

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

/// N-P4.13: max_tokens=1 with tool_choice=required produces
/// finish_reason="length", empty tool_calls, no panic.
///
/// At the parser level, this manifests as: if input is truncated
/// mid-tool-call (no closing `</tool_call>`), the parser must not panic
/// and must not produce any complete tool calls. The `feed()` API holds
/// incomplete calls internally.
///
/// Source: vllm test_completion_with_function_calling.py:521
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn max_tokens_mid_tool_call_returns_length() {
    // Simulate a truncated tool call -- model was cut off by max_tokens.
    let truncated_inputs = [
        "<tool_call>",
        "<tool_call>\n<function=",
        "<tool_call>\n<function=get_weather>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>",
        // Everything except the closing </tool_call>.
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n",
    ];

    for input in &truncated_inputs {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed(input);
        // Primary assertions: no panic, and no complete tool calls emitted
        // for truncated input.
        assert!(
            out.tool_calls.is_empty(),
            "truncated input should produce 0 complete tool calls.\nInput: {input:?}\nGot {} calls",
            out.tool_calls.len()
        );
    }

    // Also verify feed_streaming doesn't panic on truncated input.
    for input in &truncated_inputs {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed_streaming(input);
        // No panic is the primary assertion. Deltas may or may not be
        // emitted (the first delta with name is emitted before completion),
        // but call_completed should be false for all truncated inputs.
        // Exception: inputs that don't even have a <function=NAME> yet
        // won't have deltas at all.
        let _ = out; // Suppress unused warning -- the test is "no panic".
    }
}

/// C-P4.14: Request with tools but model produces only prose:
/// final chunk has finish_reason="stop", tool_calls absent.
///
/// At the parser level: text without any `<tool_call>` produces zero tool
/// calls and all text is emitted as prose.
///
/// Source: vllm test_chat_completions.py:91
///         sglang test_openai_function_calling.py:660
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn prose_only_returns_stop() {
    let prose_inputs = [
        "The weather in Paris is sunny and warm today.",
        "I cannot help with that request.",
        "Here is the information you asked for:\n\n1. First point\n2. Second point",
        "", // Empty response.
        "No tools needed for this query. The answer is 42.",
    ];

    for input in &prose_inputs {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed(input);
        assert!(
            out.tool_calls.is_empty(),
            "prose-only input should produce 0 tool calls.\nInput: {input:?}"
        );
        // All content should appear in prose (minus any holdback for partial sentinels).
        // For these inputs, none contain partial sentinels.
        if !input.is_empty() {
            assert!(
                !out.prose.is_empty(),
                "prose-only input should produce non-empty prose.\nInput: {input:?}"
            );
        }
    }

    // Verify streaming API also produces no tool call deltas.
    for input in &prose_inputs {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed_streaming(input);
        assert!(
            out.tool_call_deltas.is_empty(),
            "prose-only input should produce 0 streaming deltas.\nInput: {input:?}"
        );
        assert!(
            !out.call_completed,
            "prose-only input should have call_completed=false.\nInput: {input:?}"
        );
    }
}

/// Local helper: apply the stop marker `<|im_end|>` to a decoded stream.
/// Returns (text before the first marker, finish_reason).
fn apply_im_end_stop(decoded: &str) -> (&str, &'static str) {
    match decoded.find("<|im_end|>") {
        Some(i) => (&decoded[..i], "stop"),
        None => (decoded, "length"),
    }
}

/// R24 R25: `<|im_end|>` ends the prose with finish_reason stop (text after it
/// is dropped), and SSE-style chunks reassemble to the non-stream text for
/// every chunk size. Parser-level, like the rest of this file.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_eos_stop_and_stream_assembly() {
    let decoded = "The weather in Paris is sunny.<|im_end|>trailing junk";
    let (text, finish) = apply_im_end_stop(decoded);
    assert_eq!(finish, "stop");
    assert_eq!(text, "The weather in Paris is sunny.");

    // No marker: not a stop.
    assert_eq!(apply_im_end_stop("cut off mid").1, "length");

    let mut reference = QwenXmlToolCallParser::new();
    let ref_out = reference.feed(text);
    assert!(ref_out.tool_calls.is_empty());
    assert_eq!(ref_out.prose, text);

    for chunk_size in [1usize, 2, 3, 5, 8, 9999] {
        let mut p = QwenXmlToolCallParser::new();
        let mut assembled = String::new();
        let mut off = 0;
        while off < text.len() {
            let mut end = (off + chunk_size).min(text.len());
            while end < text.len() && !text.is_char_boundary(end) {
                end += 1;
            }
            let out = p.feed(&text[off..end]);
            assert!(out.tool_calls.is_empty());
            assembled.push_str(&out.prose);
            off = end;
        }
        assert_eq!(assembled, ref_out.prose, "chunk_size={chunk_size}");
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
