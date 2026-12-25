// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-5 reasoning extraction + streaming tests.
//!
//! Exit criteria covered: C-P5.4, C-P5.5, C-P5.6, C-P5.8, C-P5.11
//!
//! These tests validate the reasoning-content extraction pipeline at the
//! parser/router level. Engine-level integration (full decode loop with
//! ThinkEndDetector + Utf8Flusher) is exercised by E2E tests.
//!
//! The Router is an internal struct in engine.rs and not directly testable
//! from integration tests. These tests validate the parser behavior that
//! underlies the Router's routing decisions.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

fn payload(name: &str, args: &[(&str, &str)]) -> String {
    let mut params = String::new();
    for (k, v) in args {
        params.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

/// C-P5.4: Parser correctly separates prose (incl. think content) from
/// tool calls. The Router handles reasoning_content vs content split;
/// at the parser level, `<think>...</think>` text is prose.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn think_content_separated() {
    let mut p = QwenXmlToolCallParser::new();
    let input = format!(
        "<think>\nI need to check the weather.\n</think>\n{}",
        payload("get_weather", &[("city", "Tokyo")])
    );
    let out = p.feed(&input);
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(
        out.tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    assert!(
        out.prose.contains("I need to check the weather"),
        "prose should contain thinking text, got: {:?}",
        out.prose
    );
    assert!(
        !out.prose.contains("<tool_call>"),
        "prose should not contain tool_call sentinel"
    );
}

/// C-P5.5 (opening tag): `<think>` split across chunks is transparent
/// to the parser (parser doesn't handle <think> tags — that's the
/// ThinkEndDetector's job). Parser treats `<think>` as prose.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn think_sentinel_split_opening() {
    let mut p = QwenXmlToolCallParser::new();
    // Feed `<thi` then `nk>` — parser treats as prose
    let out1 = p.feed("<thi");
    let out2 = p.feed("nk>some reasoning</think>");
    assert!(out1.tool_calls.is_empty());
    assert!(out2.tool_calls.is_empty());
    let combined_prose = format!("{}{}", out1.prose, out2.prose);
    assert!(
        combined_prose.contains("<think>"),
        "parser should pass through <think> as prose"
    );
}

/// C-P5.5 (closing tag): `</think>` split across chunks.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn think_sentinel_split_closing() {
    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed("<think>reasoning</thi");
    let out2 = p.feed("nk>");
    assert!(out1.tool_calls.is_empty());
    assert!(out2.tool_calls.is_empty());
    let combined = format!("{}{}", out1.prose, out2.prose);
    assert!(
        combined.contains("</think>"),
        "parser should pass through </think> as prose"
    );
}

/// C-P5.6: When thinking is false, the Router suppresses tool_calls=false
/// path. At the parser level, we verify that text without any tool_call
/// tags produces no tool calls (the suppress behavior is in the Router).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn thinking_false_suppresses_block() {
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed("This is a direct answer without any thinking or tool calls.");
    assert!(out.tool_calls.is_empty());
    assert!(!out.prose.is_empty());
}

/// C-P5.8: Tool-call parsing happens only on text that arrives after
/// </think>. At the parser level, <tool_call> inside <think> content
/// is also parsed (parser doesn't know about think boundaries — that's
/// the Router's job). This test verifies the Router contract: if text
/// containing both <think> and <tool_call> arrives, the parser extracts
/// the tool call from the whole text (Router would split before/after
/// </think> and only route post-think text to the parser).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn grammar_after_think_close() {
    let mut p = QwenXmlToolCallParser::new();
    // Simulate what the Router would send to the parser: only post-</think> text
    let post_think = payload("get_weather", &[("city", "Paris")]);
    let out = p.feed(&post_think);
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(
        out.tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
}

/// C-P5.11: At the parser level, prose and tool_calls are returned
/// separately in FeedOutput. The Router maps prose -> Content events
/// and tool_calls -> ToolCall events. This test verifies the separation.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn sse_reasoning_content_split() {
    let mut p = QwenXmlToolCallParser::new();
    let input = format!("Some prose before {}", payload("f", &[("x", "1")]));
    let out = p.feed(&input);
    assert!(!out.prose.is_empty(), "should have prose");
    assert!(!out.tool_calls.is_empty(), "should have tool calls");
    assert!(
        !out.prose.contains("<tool_call>"),
        "prose must not contain tool_call content"
    );
}

/// R23: enable_thinking grid {absent, true, false} x stream {no, yes} for
/// qwen4exp. Absent resolves through `thinking_default_when_unset("qwen4exp")`
/// (on). With thinking on the model output carries a think block that splits
/// from content; with it off there is no think block and reasoning is empty.
/// Streaming (1-byte chunks through the parser) must give the same split.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_thinking_split_default_on() {
    use laiath_model::arches::thinking_default_when_unset;
    use laiath_model::chat_template::split_think;

    assert!(
        thinking_default_when_unset("qwen4exp"),
        "qwen4exp must default thinking on when enable_thinking is absent"
    );

    // Simulated raw model output per effective thinking flag.
    let raw_on = "<think>\nplan the answer\n</think>\n\nThe answer is 42.";
    let raw_off = "The answer is 42.";

    let grid: [Option<bool>; 3] = [None, Some(true), Some(false)];
    for enable in grid {
        let effective = enable.unwrap_or_else(|| thinking_default_when_unset("qwen4exp"));
        let raw = if effective { raw_on } else { raw_off };
        for stream in [false, true] {
            let content = if stream {
                let mut p = QwenXmlToolCallParser::new();
                let mut acc = String::new();
                for ch in raw.chars() {
                    acc.push_str(&p.feed(&ch.to_string()).prose);
                }
                acc
            } else {
                QwenXmlToolCallParser::new().feed(raw).prose
            };
            let (reasoning, main) = split_think(&content);
            if effective {
                assert_eq!(reasoning, "plan the answer", "enable={enable:?} stream={stream}");
            } else {
                assert_eq!(reasoning, "", "enable={enable:?} stream={stream}");
            }
            assert_eq!(main, "The answer is 42.", "enable={enable:?} stream={stream}");
            assert!(!main.contains("<think>") && !main.contains("</think>"));
        }
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }

/// R10: arch-table check only: thinking=on is not admitted for the MiniCPM5 dense
/// family key (RV-11) and nothing in the arch table forces thinking on when unset (the template decides).
/// Open-think routing is tested in `laiath-engine`
/// `think_split_tests::open_think_split_is_partition`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn minicpm5_unset_thinking_defers_to_template() {
    assert!(!laiath_model::arches::supports_thinking(laiath_model::arches::MINICPM5_DENSE));
    // Unset thinking: the template emits nothing after the generation prompt
    // (model decides), so the arch default is false.
    assert!(!laiath_model::arches::thinking_default_when_unset(laiath_model::arches::MINICPM5_DENSE));
}
