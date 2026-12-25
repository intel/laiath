// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 },{  separator cross-chunk variant tests.
//!
//! Tests that parallel tool calls separated by various whitespace/boundary
//! patterns are correctly parsed across chunk splitting patterns.
//!
//! Exit criteria: C-P4.9, C-P4.26

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

/// Build a single XML-in-XML `<tool_call>` payload for tests.
fn payload(name: &str, args: &[(&str, &str)]) -> String {
    let mut params = String::new();
    for (k, v) in args {
        params.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

/// C-P4.9/C-P4.26: }, and { in the same chunk.
/// Both tool calls delivered in a single feed().
/// Source: sglang test_function_call_parser.py:2693
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn separator_same_chunk() {
    let text = format!(
        "{}{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    assert_eq!(out.tool_calls.len(), 2, "expected 2 tool calls");
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    assert_eq!(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f1")
    );
    assert_eq!(
        out.tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f2")
    );
}

/// C-P4.9/C-P4.26: First tool call in one chunk, second in next chunk.
/// Split exactly between the two </tool_call> and <tool_call> boundaries.
/// Source: sglang test_function_call_parser.py:2708
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn separator_separate_chunks() {
    let call1 = payload("f1", &[("a", "1")]);
    let call2 = payload("f2", &[("b", "2")]);
    let mut p = QwenXmlToolCallParser::new();

    let out1 = p.feed(&call1);
    assert_eq!(out1.tool_calls.len(), 1, "first chunk should produce 1 call");
    assert_eq!(out1.tool_calls[0].index, 0);
    assert_eq!(
        out1.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f1")
    );

    let out2 = p.feed(&call2);
    assert_eq!(out2.tool_calls.len(), 1, "second chunk should produce 1 call");
    assert_eq!(out2.tool_calls[0].index, 1);
    assert_eq!(
        out2.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f2")
    );
}

/// C-P4.26: BPE merged token },{ as single token.
/// At the text level this is invisible to the parser (it operates on text,
/// not tokens). Verify that adjacent calls without any separator parse correctly.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn separator_bpe_merged() {
    // Simulate what a BPE merge would produce: two calls directly adjacent
    // with no whitespace between </tool_call> and <tool_call>.
    let text = format!(
        "{}{}",
        payload("f1", &[("x", "10")]),
        payload("f2", &[("y", "20")])
    );
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    assert_eq!(out.tool_calls.len(), 2);
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    // Verify arguments parse correctly.
    let a0: serde_json::Value = serde_json::from_str(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    let a1: serde_json::Value = serde_json::from_str(
        out.tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(a0["x"].as_i64().unwrap(), 10);
    assert_eq!(a1["y"].as_i64().unwrap(), 20);
}

/// C-P4.26: }\n{ with newline between tool calls.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn separator_newline_between() {
    let text = format!(
        "{}\n{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    assert_eq!(out.tool_calls.len(), 2, "newline separator: expected 2 calls");
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    assert_eq!(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f1")
    );
    assert_eq!(
        out.tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f2")
    );
}

/// C-P4.26: } { with whitespace between tool calls.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn separator_whitespace_between() {
    let text = format!(
        "{}  {}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    assert_eq!(
        out.tool_calls.len(),
        2,
        "whitespace separator: expected 2 calls"
    );
    assert_eq!(out.tool_calls[0].index, 0);
    assert_eq!(out.tool_calls[1].index, 1);
    assert_eq!(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f1")
    );
    assert_eq!(
        out.tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f2")
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
