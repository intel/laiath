// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP5b / R13: streamed deltas assemble to the non-stream body, and finish_reason is total over the
//! outcome enum. Parser-level (no engine): the stream side runs the parser `parser_for_arch` picks
//! through every two-chunk split and the per-character split; the non-stream side is
//! `extract_tool_calls` on the whole output. Reasoning is routed before `</think>` by the engine
//! (token flag), so it is carried as its own fixture field and must partition the raw output.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

use std::collections::HashMap;

use laiath_api::protocol::openai::schema::{FinishReason, ToolCallDelta};
use laiath_api::tool_support::{extract_tool_calls, parser_for_arch};
use serde_json::Value;

/// (arch, reasoning, content)
fn fixtures() -> Vec<(&'static str, &'static str, String)> {
    vec![
        (
            "minicpm5",
            "The user wants the weather.",
            "Checking. <function name=\"get\"><param name=\"city\">Paris</param><param name=\"n\">3</param></function> ok"
                .to_string(),
        ),
        (
            "minicpm5",
            "Two lookups.",
            "<function name=\"a\"><param name=\"x\">1</param></function>\n<function name=\"b\"><param name=\"y\">two</param></function>"
                .to_string(),
        ),
        ("minicpm5", "Just answer.", "The answer is 42.".to_string()),
        (
            "qwen35moe",
            "Need the tool.",
            "Sure.\n<tool_call>\n<function=get>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
                .to_string(),
        ),
        ("qwen35moe", "", "Plain prose, no tools.".to_string()),
    ]
}

fn call_pair(d: &ToolCallDelta) -> (String, Value) {
    let f = d.function.as_ref().expect("function");
    let args = f.arguments.clone().unwrap_or_else(|| "{}".to_string());
    (
        f.name.clone().expect("name"),
        serde_json::from_str(&args).unwrap_or_else(|e| panic!("arguments not JSON {args:?}: {e}")),
    )
}

/// Chunks of `text` split into two at byte offset `at` (a char boundary), or per char when `at` is None.
fn chunks(text: &str, at: Option<usize>) -> Vec<String> {
    match at {
        Some(i) => vec![text[..i].to_string(), text[i..].to_string()],
        None => text.chars().map(|c| c.to_string()).collect(),
    }
}

/// Stream side through `feed` (the Router path): (reasoning, prose, calls).
fn stream_feed(arch: &str, reasoning: &str, content: &str, at: Option<usize>) -> (String, String, Vec<(String, Value)>) {
    let mut p = parser_for_arch(arch, HashMap::new());
    let (mut prose, mut calls) = (String::new(), Vec::new());
    for c in chunks(content, at) {
        let o = p.feed(&c);
        prose.push_str(&o.prose);
        calls.extend(o.tool_calls.iter().map(call_pair));
    }
    (reasoning.to_string(), prose.trim().to_string(), calls)
}

/// Stream side through `feed_streaming`: name delta first, then argument fragments, per index.
fn stream_incremental(arch: &str, content: &str, at: Option<usize>) -> (String, Vec<(String, Value)>) {
    let mut p = parser_for_arch(arch, HashMap::new());
    let mut prose = String::new();
    let mut names: Vec<(u32, String)> = Vec::new();
    let mut args: HashMap<u32, String> = HashMap::new();
    for c in chunks(content, at) {
        let o = p.feed_streaming(&c);
        prose.push_str(&o.prose);
        for d in o.tool_call_deltas {
            let f = d.function.expect("function");
            if let Some(n) = f.name.filter(|n| !n.is_empty()) {
                names.push((d.index, n));
            }
            if let Some(a) = f.arguments {
                args.entry(d.index).or_default().push_str(&a);
            }
        }
    }
    let calls = names
        .into_iter()
        .map(|(i, n)| {
            let a = args.remove(&i).unwrap_or_else(|| "{}".to_string());
            (n, serde_json::from_str(&a).unwrap_or_else(|e| panic!("assembled arguments not JSON {a:?}: {e}")))
        })
        .collect();
    (prose.trim().to_string(), calls)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn stream_assembles_to_nonstream_every_split() {
    for (arch, reasoning, content) in fixtures() {
        // Non-stream body: reasoning + content merged, as the handlers do before extraction.
        let full = format!("{reasoning}{content}");
        let (calls, body) = extract_tool_calls(&content, arch);
        let want_calls: Vec<(String, Value)> = calls
            .iter()
            .map(|c| (c.function.name.clone(), serde_json::from_str(&c.function.arguments).unwrap()))
            .collect();
        // reasoning + content is a partition of the raw output
        assert_eq!(format!("{reasoning}{content}"), full, "{arch}: partition");

        let mut splits: Vec<Option<usize>> = (0..=content.len()).filter(|i| content.is_char_boundary(*i)).map(Some).collect();
        splits.push(None);
        for at in splits {
            let (r, prose, got) = stream_feed(arch, reasoning, &content, at);
            assert_eq!(r, reasoning, "{arch} {at:?}: reasoning");
            assert_eq!(prose, body, "{arch} {at:?}: prose vs non-stream content for {content:?}");
            assert_eq!(got, want_calls, "{arch} {at:?}: feed calls vs non-stream for {content:?}");

            let (iprose, icalls) = stream_incremental(arch, &content, at);
            assert_eq!(iprose, body, "{arch} {at:?}: feed_streaming prose for {content:?}");
            assert_eq!(icalls, want_calls, "{arch} {at:?}: feed_streaming calls for {content:?}");
        }

        // Positive control: a mutated non-stream expectation must NOT equal the stream result.
        if !want_calls.is_empty() {
            let mut mutated = want_calls.clone();
            mutated[0].1 = serde_json::json!({"mutated": true});
            let (_, _, got) = stream_feed(arch, reasoning, &content, None);
            assert_ne!(got, mutated, "{arch}: control must fail under a mutated expectation");
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn finish_reason_total_over_enum() {
    // The match has no wildcard: a new variant fails to compile until it gets a wire string here.
    fn wire(f: FinishReason) -> &'static str {
        match f {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::CapacityExhausted => "capacity_exhausted",
            FinishReason::Error => "error",
            FinishReason::InvalidRequest => "invalid_request",
        }
    }
    let all = [
        FinishReason::Stop,
        FinishReason::Length,
        FinishReason::Cancelled,
        FinishReason::ToolCalls,
        FinishReason::ContentFilter,
        FinishReason::CapacityExhausted,
        FinishReason::Error,
        FinishReason::InvalidRequest,
    ];
    let mut seen_wire = std::collections::HashSet::new();
    let mut seen_detail = std::collections::HashSet::new();
    for f in all {
        let json = serde_json::to_value(f).unwrap();
        assert_eq!(json, Value::String(wire(f).to_string()), "{f:?}: serde string");
        assert!(!f.as_detail().is_empty(), "{f:?}: detail");
        assert!(seen_wire.insert(wire(f)), "{f:?}: wire string not unique");
        assert!(seen_detail.insert(f.as_detail()), "{f:?}: detail not unique");
    }
    assert_eq!(seen_wire.len(), 8);
    // Positive control: a wrong expected string is detected.
    assert_ne!(serde_json::to_value(FinishReason::Stop).unwrap(), Value::String("length".to_string()));
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
