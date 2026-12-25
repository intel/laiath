// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Phase-4 ReDoS hardening regression test.
//!
//! The LAIATH parser uses `str::find()` (not regex) for sentinel detection,
//! so it should be inherently immune to ReDoS. This test confirms that
//! pathological inputs complete within a bounded time.
//!
//! Exit criterion: R-P4.10

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use laiath_api::tool_parser::qwen_xml::QwenXmlToolCallParser;

/// R-P4.10: Tool-call body with pathological regex-triggering string
/// does not hang parser beyond a generous wall-clock timeout.
///
/// The time limit is set to 500ms to accommodate debug builds (no
/// optimizations). In release mode these cases complete in < 10ms.
///
/// Source: vllm test_pythonic_tool_parser.py:211
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
    judgment="deterministic-assert",
)]
#[test]
fn regex_timeout_does_not_hang_parser() {
    // Time limit generous enough for unoptimized debug builds.
    let limit_ms: u128 = 500;

    // Pathological inputs that would cause catastrophic backtracking in
    // naive regex-based parsers.
    let pathological_inputs: Vec<(&str, String)> = vec![
        // Deeply nested angle brackets (would confuse naive XML regex).
        (
            "nested_angles",
            format!("<tool_call>\n{}\n</tool_call>", "<".repeat(10000)),
        ),
        // Repeated partial sentinels.
        (
            "repeated_open",
            "<tool_call><tool_call><tool_call>".repeat(500),
        ),
        // Alternating open/close with no valid body.
        (
            "open_close_loop",
            "<tool_call></tool_call>".repeat(1000),
        ),
        // Long string of characters that look like partial XML tags.
        (
            "long_param_value",
            format!(
                "<tool_call>\n<function=f>\n<parameter=x>\n{}\n</parameter>\n</function>\n</tool_call>",
                "a]a]a]a]a]a]a]a]a]a]a]a]".repeat(1000)
            ),
        ),
        // ReDoS-triggering pattern: (a+)+ style repetition in parameter value.
        (
            "long_a_repeat",
            format!(
                "<tool_call>\n<function=f>\n<parameter=x>\n{}\n</parameter>\n</function>\n</tool_call>",
                "a".repeat(50000)
            ),
        ),
        // Partial sentinels interspersed with valid content.
        (
            "partial_sentinels",
            format!(
                "{}{}{}",
                "<tool_".repeat(500),
                "<tool_call>\n<function=f>\n</function>\n</tool_call>",
                "</tool_".repeat(500),
            ),
        ),
    ];

    for (label, input) in &pathological_inputs {
        let start = std::time::Instant::now();
        let mut p = QwenXmlToolCallParser::new();
        // Feed the entire pathological input.
        let _out = p.feed(input);
        let elapsed = start.elapsed();
        assert!(
            elapsed.as_millis() < limit_ms,
            "pathological input '{label}' took {}ms (limit: {limit_ms}ms). \
             Input length: {} bytes",
            elapsed.as_millis(),
            input.len()
        );
    }

    // Also test feed_streaming on pathological input.
    let long_partial = format!(
        "<tool_call>\n<function={name}>\n{params}",
        name = "x".repeat(10000),
        params = "<parameter=k>\nv\n</parameter>\n".repeat(1000),
    );
    let start = std::time::Instant::now();
    let mut p = QwenXmlToolCallParser::new();
    let _out = p.feed_streaming(&long_partial);
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_millis() < limit_ms,
        "long partial streaming input took {}ms (limit: {limit_ms}ms)",
        elapsed.as_millis()
    );
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
