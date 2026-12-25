// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Exit criterion: V-P4.8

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

/// Streaming incomplete JSON across chunks: split a parameter value mid-word.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_streaming_incomplete_json_3639() {
    // Build a payload and split it so a parameter value is cut mid-word.
    let full = payload("get_weather", &[("city", "San Francisco"), ("unit", "celsius")]);
    // Find a point inside "San Francisco" to split.
    let split_target = "San Fran";
    let split_pos = full.find(split_target).unwrap() + split_target.len();
    let (chunk1, chunk2) = full.split_at(split_pos);

    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed(chunk1);
    // First chunk should not emit a complete tool call (parameter is incomplete).
    assert!(
        out1.tool_calls.is_empty(),
        "incomplete parameter should not produce a complete tool call"
    );

    let out2 = p.feed(chunk2);
    // Second chunk completes the call.
    assert_eq!(
        out2.tool_calls.len(),
        1,
        "completing the split should produce 1 tool call"
    );
    let args: serde_json::Value = serde_json::from_str(
        out2.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"].as_str().unwrap(), "San Francisco");
    assert_eq!(args["unit"].as_str().unwrap(), "celsius");
}

/// Very small chunks (1-2 bytes) stress test.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_streaming_very_small_chunks_3717() {
    let full = payload("search", &[("query", "rust async"), ("limit", "5")]);

    // Feed 1 byte at a time.
    let mut p = QwenXmlToolCallParser::new();
    let mut all_calls: Vec<ToolCallDelta> = Vec::new();
    let bytes = full.as_bytes();
    for i in 0..bytes.len() {
        // Ensure we produce valid UTF-8 chunks.
        if !full.is_char_boundary(i) {
            continue;
        }
        let end = i + 1;
        if end > bytes.len() || !full.is_char_boundary(end) {
            continue;
        }
        let chunk = &full[i..end];
        let out = p.feed(chunk);
        all_calls.extend(out.tool_calls);
    }

    // Also test with 2-byte chunks via a fresh parser.
    let mut p2 = QwenXmlToolCallParser::new();
    let mut calls_2: Vec<ToolCallDelta> = Vec::new();
    let mut offset = 0;
    while offset < full.len() {
        let mut end = (offset + 2).min(full.len());
        while end < full.len() && !full.is_char_boundary(end) {
            end += 1;
        }
        let chunk = &full[offset..end];
        let out = p2.feed(chunk);
        calls_2.extend(out.tool_calls);
        offset = end;
    }

    // Both should reconstruct the same tool call.
    assert_eq!(
        all_calls.len(),
        1,
        "1-byte chunks should produce 1 call, got {}",
        all_calls.len()
    );
    assert_eq!(
        calls_2.len(),
        1,
        "2-byte chunks should produce 1 call, got {}",
        calls_2.len()
    );
    assert_eq!(
        all_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("search")
    );
    assert_eq!(
        calls_2[0].function.as_ref().unwrap().name.as_deref(),
        Some("search")
    );
    assert_eq!(
        all_calls[0].function.as_ref().unwrap().arguments,
        calls_2[0].function.as_ref().unwrap().arguments,
        "1-byte and 2-byte chunk results should match"
    );
}

/// JSON split at quote boundaries in parameter values.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_streaming_json_split_at_quotes_3759() {
    let full = payload("greet", &[("message", r#""Hello, World!""#)]);
    // Split right at the opening quote of the JSON string value.
    let quote_pos = full.find(r#""Hello"#).unwrap();

    // Split before the quote.
    let (chunk1, chunk2) = full.split_at(quote_pos);
    let mut p = QwenXmlToolCallParser::new();
    let out1 = p.feed(chunk1);
    assert!(
        out1.tool_calls.is_empty(),
        "split before quote should not complete call"
    );
    let out2 = p.feed(chunk2);
    assert_eq!(out2.tool_calls.len(), 1);
    let args: serde_json::Value = serde_json::from_str(
        out2.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["message"].as_str().unwrap(), "Hello, World!");

    // Split after the opening quote.
    let (chunk_a, chunk_b) = full.split_at(quote_pos + 1);
    let mut p2 = QwenXmlToolCallParser::new();
    let out_a = p2.feed(chunk_a);
    assert!(out_a.tool_calls.is_empty());
    let out_b = p2.feed(chunk_b);
    assert_eq!(out_b.tool_calls.len(), 1);
}

/// Tool name streaming with correct index assignment.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_tool_name_streaming_with_correct_index_675() {
    let mut p = QwenXmlToolCallParser::new();

    // Feed in stages, verifying that the streaming deltas carry correct indices.
    let out1 = p.feed_streaming("<tool_call>\n<function=get_weather>\n");
    assert!(
        !out1.tool_call_deltas.is_empty(),
        "should emit first delta with name"
    );
    assert_eq!(out1.tool_call_deltas[0].index, 0);
    assert_eq!(
        out1.tool_call_deltas[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("get_weather")
    );

    // Complete the first call and start a second.
    let out2 = p.feed_streaming(
        "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n\
         <tool_call>\n<function=search>\n",
    );
    // Should have deltas for finishing call 0 and starting call 1.
    let second_call_deltas: Vec<_> = out2
        .tool_call_deltas
        .iter()
        .filter(|d| d.index == 1)
        .collect();
    assert!(
        !second_call_deltas.is_empty(),
        "second call should start with index=1"
    );
    let name_delta = second_call_deltas
        .iter()
        .find(|d| d.function.as_ref().and_then(|f| f.name.as_ref()).is_some());
    assert!(name_delta.is_some(), "second call should have a name delta");
    assert_eq!(
        name_delta
            .unwrap()
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("search")
    );
}

/// Compact args format: parameters rendered compactly still parse.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_streaming_compact_args_format_479() {
    // Compact format: no newlines between parameter tags.
    let compact = "<tool_call>\n<function=calc>\n<parameter=x>\n42\n</parameter>\n<parameter=op>\nadd\n</parameter>\n</function>\n</tool_call>";
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(compact);
    assert_eq!(out.tool_calls.len(), 1);
    let f = out.tool_calls[0].function.as_ref().unwrap();
    assert_eq!(f.name.as_deref(), Some("calc"));
    let args: serde_json::Value =
        serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
    assert_eq!(args["x"].as_i64().unwrap(), 42);
    assert_eq!(args["op"].as_str().unwrap(), "add");

    // Also test streaming through the compact format char-by-char.
    let mut p2 = QwenXmlToolCallParser::new();
    let mut calls: Vec<laiath_api::protocol::openai::schema::ToolCallDelta> = Vec::new();
    for ch in compact.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        let out = p2.feed(s);
        calls.extend(out.tool_calls);
    }
    assert_eq!(calls.len(), 1, "char-by-char compact should produce 1 call");
    assert_eq!(
        calls[0].function.as_ref().unwrap().arguments,
        out.tool_calls[0].function.as_ref().unwrap().arguments,
        "char-by-char and single-chunk should produce same arguments"
    );
}

/// Multiple tool calls with multi-token chunks.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn ext_sglang_multiple_tool_calls_multi_token_chunk_1210() {
    let full = format!(
        "{}{}{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "\"hello\"")]),
        payload("f3", &[("c", "[1,2,3]")]),
    );

    // Multi-token: feed in chunks of ~20 bytes (simulating multi-token decode steps).
    let mut p = QwenXmlToolCallParser::new();
    let mut all_calls: Vec<ToolCallDelta> = Vec::new();
    let mut offset = 0;
    while offset < full.len() {
        let mut end = (offset + 20).min(full.len());
        while end < full.len() && !full.is_char_boundary(end) {
            end += 1;
        }
        let chunk = &full[offset..end];
        let out = p.feed(chunk);
        all_calls.extend(out.tool_calls);
        offset = end;
    }

    assert_eq!(
        all_calls.len(),
        3,
        "expected 3 calls from multi-token chunks, got {}",
        all_calls.len()
    );
    assert_eq!(all_calls[0].index, 0);
    assert_eq!(all_calls[1].index, 1);
    assert_eq!(all_calls[2].index, 2);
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

    // Verify arguments.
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
    assert_eq!(a1["a"].as_i64().unwrap(), 1);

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
    assert_eq!(a2["b"].as_str().unwrap(), "hello");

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
    assert!(a3["c"].is_array());
    assert_eq!(a3["c"].as_array().unwrap().len(), 3);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
