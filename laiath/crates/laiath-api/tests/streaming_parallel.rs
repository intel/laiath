// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 parallel tool-call streaming tests.
//!
//! Exit criterion: C-P4.15

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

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

/// C-P4.15: Three <tool_call> blocks whose byte boundaries cross two
/// extract_deltas calls produce deltas with index=0,1,2 monotonic,
/// all IDs distinct.
///
/// Source: sglang test_parallel_tool_calls.py:70
///         ollama qwen3_test.go:261
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn three_calls_split_across_chunks_indices_preserved() {
    let call1 = payload("f1", &[("a", "1")]);
    let call2 = payload("f2", &[("b", "2")]);
    let call3 = payload("f3", &[("c", "3")]);
    let full = format!("{call1}{call2}{call3}");

    // Split so that call boundaries cross feed() invocations.
    // Find the boundary between call1 and call2, and split in the middle
    // of call2.
    let call1_len = call1.len();
    let call2_len = call2.len();
    let mid_call2 = call1_len + call2_len / 2;

    let chunk_a = &full[..mid_call2];
    let chunk_b = &full[mid_call2..];

    let mut p = QwenXmlToolCallParser::new();
    let out_a = p.feed(chunk_a);
    let out_b = p.feed(chunk_b);

    let mut all_calls: Vec<ToolCallDelta> = Vec::new();
    all_calls.extend(out_a.tool_calls);
    all_calls.extend(out_b.tool_calls);

    assert_eq!(
        all_calls.len(),
        3,
        "expected 3 tool calls across 2 chunks, got {}",
        all_calls.len()
    );

    // Indices must be monotonic: 0, 1, 2.
    assert_eq!(all_calls[0].index, 0, "first call index");
    assert_eq!(all_calls[1].index, 1, "second call index");
    assert_eq!(all_calls[2].index, 2, "third call index");

    // All IDs must be distinct.
    let ids: Vec<_> = all_calls.iter().map(|c| c.id.as_ref().unwrap()).collect();
    assert_ne!(ids[0], ids[1], "ids[0] and ids[1] must be distinct");
    assert_ne!(ids[1], ids[2], "ids[1] and ids[2] must be distinct");
    assert_ne!(ids[0], ids[2], "ids[0] and ids[2] must be distinct");

    // Names must match.
    assert_eq!(
        all_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("f1")
    );
    assert_eq!(
        all_calls[1].function.as_ref().unwrap().name.as_deref(),
        Some("f2")
    );
    assert_eq!(
        all_calls[2].function.as_ref().unwrap().name.as_deref(),
        Some("f3")
    );

    // Arguments must be correct.
    let a1: serde_json::Value = serde_json::from_str(
        all_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    let a2: serde_json::Value = serde_json::from_str(
        all_calls[1]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    let a3: serde_json::Value = serde_json::from_str(
        all_calls[2]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(a1["a"].as_i64().unwrap(), 1);
    assert_eq!(a2["b"].as_i64().unwrap(), 2);
    assert_eq!(a3["c"].as_i64().unwrap(), 3);

    // Also test with a 3-way split: one chunk per call.
    let mut p2 = QwenXmlToolCallParser::new();
    let o1 = p2.feed(&call1);
    let o2 = p2.feed(&call2);
    let o3 = p2.feed(&call3);

    assert_eq!(o1.tool_calls.len(), 1, "chunk 1 should produce 1 call");
    assert_eq!(o2.tool_calls.len(), 1, "chunk 2 should produce 1 call");
    assert_eq!(o3.tool_calls.len(), 1, "chunk 3 should produce 1 call");
    assert_eq!(o1.tool_calls[0].index, 0);
    assert_eq!(o2.tool_calls[0].index, 1);
    assert_eq!(o3.tool_calls[0].index, 2);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
