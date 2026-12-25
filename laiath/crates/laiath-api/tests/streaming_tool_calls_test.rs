// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 streaming delta core invariants.
//!
//! Tests the fundamental streaming contracts: first-delta atomicity (ADR-8),
//! chunk-granularity robustness, prose+tool interleaving, parallel call
//! index stability, and argument fragment ordering.
//!
//! Exit criteria: C-P4.1, C-P4.2, C-P4.3, C-P4.4, C-P4.5, C-P4.6, C-P4.11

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

/// Simulate chunked feeding through `feed()`, collecting prose and tool calls.
fn simulate_chunked_feed(text: &str, chunk_size: usize) -> (String, Vec<ToolCallDelta>) {
    let mut p = QwenXmlToolCallParser::new();
    let mut prose = String::new();
    let mut calls = Vec::new();
    let mut offset = 0;
    while offset < text.len() {
        let mut end = (offset + chunk_size).min(text.len());
        // Ensure we don't split inside a multi-byte UTF-8 char.
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        let chunk = &text[offset..end];
        let out = p.feed(chunk);
        prose.push_str(&out.prose);
        calls.extend(out.tool_calls);
        offset = end;
    }
    (prose, calls)
}

/// C-P4.1: First delta per call has Some(function.name) AND Some(id)
/// matching regex ^call_[a-zA-Z0-9_]+$. Subsequent deltas for the same
/// call have id == None and stream arguments fragments only.
///
/// Source: sglang test_function_call_parser.py:669
///         vllm test_hermes_tool_parser.py:112
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn first_delta_has_name_and_id() {
    let mut p = QwenXmlToolCallParser::new();
    // Feed just enough to get <function=NAME>
    let out = p.feed_streaming("<tool_call>\n<function=get_weather>\n");
    assert!(
        !out.tool_call_deltas.is_empty(),
        "should emit first delta when <function=NAME> is seen"
    );
    let d = &out.tool_call_deltas[0];
    assert!(d.id.is_some(), "first delta must have an id");
    assert!(
        d.id.as_ref().unwrap().starts_with("call_"),
        "id must start with 'call_', got: {:?}",
        d.id
    );
    let f = d.function.as_ref().unwrap();
    assert_eq!(f.name.as_deref(), Some("get_weather"));
    assert_eq!(
        f.arguments.as_deref(),
        Some(""),
        "first delta arguments should be empty string, not None"
    );
}

/// C-P4.2: For each stream_interval in {1,2,3,5,8,9999}, reconstructed
/// tool call (concatenating all deltas) equals the non-streaming result
/// byte-for-byte.
///
/// Source: vllm test_hermes_tool_parser.py:191,252,284,307
///         sglang test_function_call_parser.py:1204
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_1_matches_non_streaming() {
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    let chunked = simulate_chunked_feed(&text, 1);
    assert_eq!(
        reference.1.len(),
        chunked.1.len(),
        "tool call count mismatch: ref={} chunked={}",
        reference.1.len(),
        chunked.1.len()
    );
    for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(reference.0, chunked.0, "prose mismatch");
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_2_matches_non_streaming() {
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    let chunked = simulate_chunked_feed(&text, 2);
    assert_eq!(reference.1.len(), chunked.1.len());
    for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(reference.0, chunked.0);
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_3_matches_non_streaming() {
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    let chunked = simulate_chunked_feed(&text, 3);
    assert_eq!(reference.1.len(), chunked.1.len());
    for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(reference.0, chunked.0);
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_5_matches_non_streaming() {
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    let chunked = simulate_chunked_feed(&text, 5);
    assert_eq!(reference.1.len(), chunked.1.len());
    for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(reference.0, chunked.0);
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_8_matches_non_streaming() {
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    let chunked = simulate_chunked_feed(&text, 8);
    assert_eq!(reference.1.len(), chunked.1.len());
    for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(reference.0, chunked.0);
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn stream_interval_9999_matches_non_streaming() {
    // "9999" is effectively single-chunk. Verify it matches itself (baseline).
    let text = format!(
        "intro {} middle {} end",
        payload("alpha", &[("k", "1")]),
        payload("beta", &[("j", r#""v""#)]),
    );
    let ref1 = simulate_chunked_feed(&text, 9999);
    let ref2 = simulate_chunked_feed(&text, 9999);
    assert_eq!(ref1.1.len(), ref2.1.len());
    for (r, c) in ref1.1.iter().zip(ref2.1.iter()) {
        assert_eq!(r.index, c.index);
        assert_eq!(
            r.function.as_ref().unwrap().name,
            c.function.as_ref().unwrap().name,
        );
        assert_eq!(
            r.function.as_ref().unwrap().arguments,
            c.function.as_ref().unwrap().arguments,
        );
    }
    assert_eq!(ref1.0, ref2.0);
}

/// C-P4.3: Stream with prose prefix then tool_call block produces content
/// deltas for prose AND tool-call delta; content precedes tool_calls.
///
/// Source: vllm test_hermes_tool_parser.py:221
///         sglang test_function_call_parser.py:94
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn prose_prefix_then_tool_call() {
    let text = format!(
        "Sure, let me check the weather. {}",
        payload("get_weather", &[("city", "Paris")])
    );
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    assert!(
        out.prose.contains("Sure, let me check the weather."),
        "prose should contain the prefix text, got: {:?}",
        out.prose
    );
    assert_eq!(
        out.tool_calls.len(),
        1,
        "expected exactly 1 tool call"
    );
    assert_eq!(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("get_weather")
    );
    // Prose must NOT contain tool-call sentinel bytes.
    assert!(
        !out.prose.contains("<tool_call>"),
        "prose leaked <tool_call>"
    );
    assert!(
        !out.prose.contains("</tool_call>"),
        "prose leaked </tool_call>"
    );
}

/// C-P4.4: Single decode step producing both prose and <tool_call>
/// boundary emits separate content and tool_calls deltas.
///
/// Source: vllm test_hermes_tool_parser.py:392
///         sglang test_function_call_parser.py:432
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn content_and_tool_call_same_chunk() {
    let text = format!("Hello world{}", payload("ping", &[]));
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(&text);
    // Both prose and tool_calls must be present from the single feed.
    assert!(
        !out.prose.is_empty(),
        "prose should contain 'Hello world'"
    );
    assert!(
        out.prose.contains("Hello world"),
        "prose should contain 'Hello world', got: {:?}",
        out.prose
    );
    assert_eq!(
        out.tool_calls.len(),
        1,
        "expected 1 tool call from same chunk"
    );
    assert_eq!(
        out.tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("ping")
    );
}

/// C-P4.5: 2 and 3 back-to-back <tool_call> blocks produce deltas with
/// index=0,1 (and 0,1,2) stable across any chunk granularity; IDs distinct.
///
/// Source: vllm test_hermes_tool_parser.py:252
///         sglang test_function_call_parser.py:559,619
///         ollama qwen3_test.go:234,261
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn parallel_two_blocks_index_stable() {
    let text = format!(
        "{}{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")])
    );
    // Test across multiple chunk sizes for stability.
    for chunk_size in [1, 3, 7, 50, 9999] {
        let (_, calls) = simulate_chunked_feed(&text, chunk_size);
        assert_eq!(
            calls.len(),
            2,
            "chunk_size={chunk_size}: expected 2 calls, got {}",
            calls.len()
        );
        assert_eq!(calls[0].index, 0, "chunk_size={chunk_size}: first index");
        assert_eq!(calls[1].index, 1, "chunk_size={chunk_size}: second index");
        assert_ne!(
            calls[0].id, calls[1].id,
            "chunk_size={chunk_size}: IDs must be distinct"
        );
        assert_eq!(
            calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("f1"),
            "chunk_size={chunk_size}: first name"
        );
        assert_eq!(
            calls[1].function.as_ref().unwrap().name.as_deref(),
            Some("f2"),
            "chunk_size={chunk_size}: second name"
        );
    }
}

#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn parallel_three_blocks_index_stable() {
    let text = format!(
        "{}{}{}",
        payload("f1", &[("a", "1")]),
        payload("f2", &[("b", "2")]),
        payload("f3", &[("c", "3")])
    );
    for chunk_size in [1, 3, 7, 50, 9999] {
        let (_, calls) = simulate_chunked_feed(&text, chunk_size);
        assert_eq!(
            calls.len(),
            3,
            "chunk_size={chunk_size}: expected 3 calls, got {}",
            calls.len()
        );
        assert_eq!(calls[0].index, 0);
        assert_eq!(calls[1].index, 1);
        assert_eq!(calls[2].index, 2);
        // All IDs distinct.
        assert_ne!(calls[0].id, calls[1].id);
        assert_ne!(calls[1].id, calls[2].id);
        assert_ne!(calls[0].id, calls[2].id);
        assert_eq!(
            calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("f1")
        );
        assert_eq!(
            calls[1].function.as_ref().unwrap().name.as_deref(),
            Some("f2")
        );
        assert_eq!(
            calls[2].function.as_ref().unwrap().name.as_deref(),
            Some("f3")
        );
    }
}

/// C-P4.6: finish_reason: "tool_calls" only fires in the final SSE chunk
/// (after </tool_call><|im_end|>). No intermediate chunk carries non-null
/// finish_reason.
///
/// Note: finish_reason is determined by the Router (engine.rs), not the parser.
/// The parser-level test can only verify the `call_completed` flag on
/// `StreamingFeedOutput`. Full finish_reason testing requires engine integration.
///
/// Source: vllm test_tool_calls.py:21
///         sglang test_function_call_parser.py:1080
///         llama.cpp test_tool_call.py:101
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn finish_reason_tool_calls_only_at_turn_close() {
    let mut p = QwenXmlToolCallParser::new();

    // Feed in stages. call_completed should only be true after </tool_call>.
    let out1 = p.feed_streaming("<tool_call>\n");
    assert!(
        !out1.call_completed,
        "call_completed should be false before <function=>"
    );

    let out2 = p.feed_streaming("<function=get_weather>\n");
    // First delta emitted but call not completed yet.
    assert!(
        !out2.call_completed,
        "call_completed should be false after <function=NAME> but before </tool_call>"
    );

    let out3 = p.feed_streaming("<parameter=city>\nParis\n</parameter>\n");
    assert!(
        !out3.call_completed,
        "call_completed should be false while parameters still arriving"
    );

    let out4 = p.feed_streaming("</function>\n</tool_call>");
    assert!(
        out4.call_completed,
        "call_completed must be true after </tool_call>"
    );
}

/// C-P4.11: After first delta (with function.name), subsequent deltas
/// carry function.arguments fragments whose concatenation equals complete
/// args JSON; function.name appears EXACTLY ONCE across all deltas.
///
/// Source: vllm test_tool_calls.py:21
///         sglang test_openai_function_calling.py:275
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn args_fragments_streamed_in_order() {
    let full = payload("get_weather", &[("city", "Paris"), ("unit", "celsius")]);
    let mut p = QwenXmlToolCallParser::new();

    // Feed char-by-char through feed_streaming and collect all deltas.
    let mut all_deltas: Vec<ToolCallDelta> = Vec::new();
    for ch in full.chars() {
        let mut buf = [0u8; 4];
        let s = ch.encode_utf8(&mut buf);
        let out = p.feed_streaming(s);
        all_deltas.extend(out.tool_call_deltas);
    }

    // Must have at least one delta (the first with name).
    assert!(
        !all_deltas.is_empty(),
        "expected at least one delta from streaming"
    );

    // function.name appears EXACTLY ONCE.
    let name_count = all_deltas
        .iter()
        .filter(|d| {
            d.function
                .as_ref()
                .and_then(|f| f.name.as_ref())
                .is_some()
        })
        .count();
    assert_eq!(
        name_count, 1,
        "function.name must appear exactly once across all deltas, got {name_count}"
    );

    // Verify the name is correct.
    let first_with_name = all_deltas
        .iter()
        .find(|d| {
            d.function
                .as_ref()
                .and_then(|f| f.name.as_ref())
                .is_some()
        })
        .unwrap();
    assert_eq!(
        first_with_name
            .function
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("get_weather")
    );

    // Concatenate all argument fragments.
    let mut args_concat = String::new();
    for d in &all_deltas {
        if let Some(f) = &d.function {
            if let Some(args) = &f.arguments {
                args_concat.push_str(args);
            }
        }
    }

    // The concatenated arguments should be valid JSON matching the expected output.
    assert!(
        !args_concat.is_empty(),
        "concatenated arguments should not be empty"
    );
    let parsed: serde_json::Value = serde_json::from_str(&args_concat).unwrap_or_else(|e| {
        panic!(
            "concatenated arguments should be valid JSON: {e}\nGot: {args_concat:?}"
        )
    });
    let obj = parsed.as_object().unwrap();
    assert_eq!(obj["city"].as_str().unwrap(), "Paris");
    assert_eq!(obj["unit"].as_str().unwrap(), "celsius");
}

/// R26: Qwen XML tool_call/function/parameter blocks parse to `tool_calls`;
/// streamed (1-byte chunks) and non-streamed results are equal on index,
/// function name, arguments and prose.
#[laiath_test_macros::laiath_test(
    wl="WL-04,WL-05,WL-07", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M6-grammar", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn qwen4exp_xml_tool_call_round_trip() {
    let text = format!(
        "Checking. {} and {} done",
        payload("get_weather", &[("city", "Paris"), ("unit", "celsius")]),
        payload("add", &[("a", "1"), ("b", "2")]),
    );
    let reference = simulate_chunked_feed(&text, 9999);
    assert_eq!(reference.1.len(), 2, "expected two tool calls");
    let names: Vec<_> = reference
        .1
        .iter()
        .map(|c| c.function.as_ref().unwrap().name.clone())
        .collect();
    assert_eq!(names, vec![Some("get_weather".to_string()), Some("add".to_string())]);
    let args0 = reference.1[0].function.as_ref().unwrap().arguments.clone().unwrap();
    let v: serde_json::Value = serde_json::from_str(&args0).expect("arguments are JSON");
    assert_eq!(v["city"].as_str(), Some("Paris"));
    assert_eq!(v["unit"].as_str(), Some("celsius"));
    assert!(!reference.0.contains("<tool_call>"));

    for chunk_size in [1usize, 2, 3, 7] {
        let chunked = simulate_chunked_feed(&text, chunk_size);
        assert_eq!(reference.1.len(), chunked.1.len(), "chunk_size={chunk_size}");
        for (r, c) in reference.1.iter().zip(chunked.1.iter()) {
            assert_eq!(r.index, c.index);
            assert_eq!(
                r.function.as_ref().unwrap().name,
                c.function.as_ref().unwrap().name
            );
            assert_eq!(
                r.function.as_ref().unwrap().arguments,
                c.function.as_ref().unwrap().arguments
            );
        }
        assert_eq!(reference.0, chunked.0, "prose mismatch chunk_size={chunk_size}");
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
