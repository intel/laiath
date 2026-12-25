// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (streaming diff-split utility correctness) and have no workload
// coupling — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! Phase-4 incremental diff-split correctness tests.
//!
//! Each variant tests that splitting text at various positions produces
//! the same final result as a single-chunk feed. Since LAIATH's parser
//! does not do diff computation (it accumulates and scans), these verify
//! that splitting at any position produces the same final result.
//!
//! Exit criterion: V-P4.12

use laiath_api::protocol::openai::schema::ToolCallDelta;
use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

/// Build a single XML-in-XML `<tool_call>` payload for tests.
fn payload(name: &str, args: &[(&str, &str)]) -> String {
    let mut params = String::new();
    for (k, v) in args {
        params.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
    }
    format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
}

/// Get reference result from a single-chunk feed.
fn reference_result(text: &str) -> (String, Vec<ToolCallDelta>) {
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(text);
    (out.prose, out.tool_calls)
}

/// Feed text as two chunks split at `pos`, return (prose, calls).
fn split_feed(text: &str, pos: usize) -> (String, Vec<ToolCallDelta>) {
    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed(&text[..pos]);
    let out2 = p.feed(&text[pos..]);
    let prose = format!("{}{}", out1.prose, out2.prose);
    let mut calls = out1.tool_calls;
    calls.extend(out2.tool_calls);
    (prose, calls)
}

/// Assert that a split result matches the reference.
fn assert_matches_reference(
    label: &str,
    (ref_prose, ref_calls): &(String, Vec<ToolCallDelta>),
    (prose, calls): &(String, Vec<ToolCallDelta>),
) {
    assert_eq!(
        ref_calls.len(),
        calls.len(),
        "{label}: call count mismatch (ref={}, got={})",
        ref_calls.len(),
        calls.len()
    );
    for (i, (r, c)) in ref_calls.iter().zip(calls.iter()).enumerate() {
        assert_eq!(r.index, c.index, "{label} call[{i}]: index mismatch");
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
            "{label} call[{i}]: name mismatch"
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
            "{label} call[{i}]: arguments mismatch"
        );
    }
    assert_eq!(ref_prose, prose, "{label}: prose mismatch");
}

/// Prefix overlap: new text extends the previous output.
/// Source: llama.cpp test-chat-auto-parser.cpp:190
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_prefix() {
    let full = format!("Hello world. {}", payload("f", &[("x", "1")]));
    let reference = reference_result(&full);
    // Split at the end of the prose prefix.
    let split_pos = "Hello world. ".len();
    let result = split_feed(&full, split_pos);
    assert_matches_reference("prefix", &reference, &result);
}

/// Suffix overlap: split near the end of the text.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_suffix() {
    let full = format!("{} done", payload("f", &[("x", "1")]));
    let reference = reference_result(&full);
    // Split near the end, inside " done".
    let split_pos = full.len() - 3;
    let result = split_feed(&full, split_pos);
    assert_matches_reference("suffix", &reference, &result);
}

/// Full overlap: feed the entire text twice (idempotency check).
/// After the first feed consumes everything, a second empty-ish feed
/// should not produce duplicates.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_identical() {
    let full = payload("f", &[("x", "1")]);
    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed(&full);
    assert_eq!(out1.tool_calls.len(), 1);
    // Feed empty string -- should produce nothing.
    let out2 = p.feed("");
    assert!(
        out2.tool_calls.is_empty(),
        "second empty feed should produce no additional calls"
    );
    assert!(
        out2.prose.is_empty(),
        "second empty feed should produce no additional prose"
    );
}

/// Empty feed: zero-length chunk between real chunks.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_empty() {
    let full = payload("f", &[("x", "1")]);
    let reference = reference_result(&full);
    let mid = full.len() / 2;

    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed(&full[..mid]);
    let out_empty = p.feed(""); // Empty chunk in between.
    let out2 = p.feed(&full[mid..]);

    let prose = format!("{}{}{}", out1.prose, out_empty.prose, out2.prose);
    let mut calls = out1.tool_calls;
    calls.extend(out_empty.tool_calls);
    calls.extend(out2.tool_calls);
    assert_matches_reference("empty", &reference, &(prose, calls));
}

/// Tag boundary: split falls exactly at <tool_call> boundary.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_tag_boundary() {
    let full = format!("prefix {}", payload("f", &[("x", "1")]));
    let reference = reference_result(&full);
    // Split exactly at the start of <tool_call>.
    let tag_pos = full.find("<tool_call>").unwrap();
    let result = split_feed(&full, tag_pos);
    assert_matches_reference("tag_boundary_start", &reference, &result);

    // Split exactly after <tool_call>.
    let after_tag = tag_pos + "<tool_call>".len();
    let result2 = split_feed(&full, after_tag);
    assert_matches_reference("tag_boundary_after_open", &reference, &result2);
}

/// Generation prompt boundary: split at the point where model output begins
/// (after any system/user prompt). Simulated as split right before the tool call.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_generation_prompt_boundary() {
    let full = format!(
        "I will help you with that.\n\n{}",
        payload("get_weather", &[("city", "Tokyo")])
    );
    let reference = reference_result(&full);
    // Split right after the prose, before the newlines and tool call.
    let boundary = "I will help you with that.".len();
    let result = split_feed(&full, boundary);
    assert_matches_reference("generation_prompt", &reference, &result);
}

/// Disjoint: consecutive feeds with no overlap -- straightforward split.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_disjoint() {
    let full = format!(
        "A{}B{}C",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    let reference = reference_result(&full);
    // Split at multiple disjoint points.
    for divisor in [2, 3, 4, 5] {
        let pos = full.len() / divisor;
        // Ensure valid UTF-8 boundary.
        let pos = (0..=pos)
            .rev()
            .find(|&i| full.is_char_boundary(i))
            .unwrap();
        let result = split_feed(&full, pos);
        assert_matches_reference(&format!("disjoint_1/{divisor}"), &reference, &result);
    }
}

/// Partial sentinel: split inside a sentinel token (<tool_ or </tool_).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_partial_sentinel() {
    let full = payload("f", &[("x", "1")]);
    let reference = reference_result(&full);

    // Split inside "<tool_call>" at various offsets.
    for i in 1.."<tool_call>".len() {
        let result = split_feed(&full, i);
        assert_matches_reference(&format!("partial_open_{i}"), &reference, &result);
    }

    // Split inside "</tool_call>" sentinel.
    let close_pos = full.find("</tool_call>").unwrap();
    for i in 1.."</tool_call>".len() {
        let pos = close_pos + i;
        if full.is_char_boundary(pos) {
            let result = split_feed(&full, pos);
            assert_matches_reference(&format!("partial_close_{i}"), &reference, &result);
        }
    }
}

/// Reversed order regression (ensures no off-by-one in multi-call scenarios).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_reversed() {
    // Two calls, split at every char boundary to find off-by-one bugs.
    let full = format!(
        "{}{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    let reference = reference_result(&full);
    // Test a selection of split points across the full text.
    let positions: Vec<usize> = (0..full.len())
        .filter(|&i| full.is_char_boundary(i))
        .collect();
    // Test every 5th position to keep runtime reasonable.
    for &pos in positions.iter().step_by(5) {
        let result = split_feed(&full, pos);
        assert_matches_reference(&format!("reversed_pos_{pos}"), &reference, &result);
    }
}

/// Multi-byte UTF-8 boundary split.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_llamacpp_diff_split_multibyte_utf8() {
    // Use CJK characters in the payload to create multi-byte boundaries.
    let full = payload("greet", &[("msg", "\u{4f60}\u{597d}\u{4e16}\u{754c}")]);
    let reference = reference_result(&full);

    // Split at every valid char boundary.
    for i in 0..=full.len() {
        if full.is_char_boundary(i) {
            let result = split_feed(&full, i);
            assert_matches_reference(&format!("utf8_pos_{i}"), &reference, &result);
        }
    }
}

/// Overlap function correctness (llama.cpp TestOverlapFunction equivalent).
/// Source: ollama qwen3coder_test.go:1217
/// Verifies that the parser correctly handles the overlap/holdback of
/// partial sentinel bytes at chunk boundaries.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_ollama_overlap_function() {
    // Feed text that ends with a partial sentinel prefix.
    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed("some text <tool_");
    // The "<tool_" suffix should be held back from prose.
    assert_eq!(
        out1.prose, "some text ",
        "partial sentinel '<tool_' should be held back"
    );
    assert!(out1.tool_calls.is_empty());

    // Complete the sentinel + body.
    let out2 = p.feed("call>\n<function=f>\n</function>\n</tool_call>");
    assert_eq!(out2.tool_calls.len(), 1);
    assert_eq!(
        out2.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("f")
    );

    // Test with different overlap lengths.
    let partial_sentinels = ["<", "<t", "<to", "<too", "<tool", "<tool_", "<tool_c", "<tool_ca", "<tool_cal", "<tool_call"];
    for partial in &partial_sentinels {
        let mut p2 = QwenXmlToolCallParser::new();
        let prefix = format!("text {partial}");
        let out = p2.feed(&prefix);
        // The partial sentinel should be held back or, if it doesn't match
        // any prefix of "<tool_call>", emitted as prose.
        assert!(
            out.tool_calls.is_empty(),
            "partial sentinel '{partial}' should not produce tool calls"
        );
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
