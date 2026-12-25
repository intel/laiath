// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 random-chunk streaming fuzzer.
//!
//! Granite-style parametrized fuzzer: for each (min_chunk, max_chunk) config,
//! 1000 random chunk sizes reconstruct the reference tool-call byte-for-byte.
//!
//! Exit criterion: V-P4.7

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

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

/// Deterministic pseudo-random chunk split for reproducibility.
fn random_chunk_split(text: &str, min: usize, max: usize, seed: u64) -> Vec<String> {
    let mut hasher = DefaultHasher::new();
    seed.hash(&mut hasher);
    let mut rng_state = hasher.finish();
    let mut chunks = Vec::new();
    let mut offset = 0;
    while offset < text.len() {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1);
        let range = if max > min { max - min + 1 } else { 1 };
        let size = min + ((rng_state >> 33) as usize % range);
        let mut end = (offset + size).min(text.len());
        // Ensure we don't split inside a multi-byte UTF-8 char.
        while end < text.len() && !text.is_char_boundary(end) {
            end += 1;
        }
        chunks.push(text[offset..end].to_string());
        offset = end;
    }
    chunks
}

/// Feed chunks through `feed()` and collect prose + tool calls.
fn feed_chunks(chunks: &[String]) -> (String, Vec<ToolCallDelta>) {
    let mut p = QwenXmlToolCallParser::new();
    let mut prose = String::new();
    let mut calls = Vec::new();
    for chunk in chunks {
        let out = p.feed(chunk);
        prose.push_str(&out.prose);
        calls.extend(out.tool_calls);
    }
    (prose, calls)
}

/// Get the reference (single-chunk) result.
fn reference_result(text: &str) -> (String, Vec<ToolCallDelta>) {
    let mut p = QwenXmlToolCallParser::new();
    let out = p.feed(text);
    (out.prose, out.tool_calls)
}

/// Run the fuzzer for a given (min, max) config.
fn run_fuzzer(min: usize, max: usize, iterations: usize) {
    let text = format!(
        "prelude {} middle {} end",
        payload("get_weather", &[("city", "Paris"), ("unit", "celsius")]),
        payload("search", &[("query", "rust programming"), ("limit", "10")]),
    );

    let (ref_prose, ref_calls) = reference_result(&text);

    for seed in 0..iterations as u64 {
        let chunks = random_chunk_split(&text, min, max, seed);
        let (prose, calls) = feed_chunks(&chunks);

        assert_eq!(
            ref_calls.len(),
            calls.len(),
            "seed={seed} min={min} max={max}: call count mismatch (ref={}, got={})",
            ref_calls.len(),
            calls.len()
        );
        for (i, (r, c)) in ref_calls.iter().zip(calls.iter()).enumerate() {
            assert_eq!(
                r.index, c.index,
                "seed={seed} call[{i}]: index mismatch"
            );
            assert_eq!(
                r.function.as_ref().unwrap().name,
                c.function.as_ref().unwrap().name,
                "seed={seed} call[{i}]: name mismatch"
            );
            assert_eq!(
                r.function.as_ref().unwrap().arguments,
                c.function.as_ref().unwrap().arguments,
                "seed={seed} call[{i}]: arguments mismatch"
            );
        }
        assert_eq!(
            ref_prose, prose,
            "seed={seed} min={min} max={max}: prose mismatch"
        );
    }
}

/// V-P4.7: Random chunk sizes (1,1) -- every byte is a separate chunk.
/// 1000 runs, each must reconstruct reference byte-for-byte.
///
/// Source: vllm test_granite4_tool_parser.py:69
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn random_chunk_sizes_1_1() {
    run_fuzzer(1, 1, 1000);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn random_chunk_sizes_1_4() {
    run_fuzzer(1, 4, 1000);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn random_chunk_sizes_2_6() {
    run_fuzzer(2, 6, 1000);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn random_chunk_sizes_3_10() {
    run_fuzzer(3, 10, 1000);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn random_chunk_sizes_6_20() {
    run_fuzzer(6, 20, 1000);
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
