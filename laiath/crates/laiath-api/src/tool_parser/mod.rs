// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Tool-call parser trait + detector state.
//!
//! Phase-1 slice 1 deliverable: the trait shape only. Implementers
//! (`QwenXmlToolCallParser` for `qwen35moe`, and later `DeepSeekV3Parser`,
//! `MistralParser`, `Phi4MiniParser`) land in subsequent slices / phases.
//!
//! Design authority: `.laiath/tasks/04-20-qwen-tool-calling/design.md`
//! §4 + ADR-3 + ADR-8. Home decision (Phase-1 PRD §In-scope item 5):
//! trait lives in `laiath-api` for now; a future Phase-6 migration to a
//! neutral `laiath-parser-core` crate is tracked as its own task so the
//! plugin crate (L7) doesn't depend on the full HTTP surface.
//!
//! **Rename history:** the Qwen3 parser was called `HermesToolCallParser`
//! through Phase-1 slice-5 on the (incorrect) assumption that Qwen3.5/3.6
//! ship the Hermes JSON tool-call surface. Slice-2b.2-sub snapshot tests
//! (2026-04-21) proved they actually use XML-in-XML, so the module moved
//! `hermes.rs` → `qwen_xml.rs` and the struct `HermesToolCallParser` →
//! `QwenXmlToolCallParser`. See
//! `laiath-core/tests/fixtures/divergence-catalog.md` for the archaeology.

use crate::protocol::openai::schema::ToolCallDelta;
use regex::Regex;
use serde_json::Value;

pub mod gemma4;
pub mod invoke_tool_json;
pub mod minicpm5_xml;
pub mod qwen_xml;
pub mod recipient_header;
pub use gemma4::Gemma4ToolCallParser;
pub use invoke_tool_json::InvokeToolJsonParser;
pub use minicpm5_xml::MiniCpm5XmlToolCallParser;
pub use recipient_header::RecipientHeaderParser;
pub use qwen_xml::{build_tool_schemas, FeedOutput, QwenXmlToolCallParser, StreamingFeedOutput};

/// New OpenAI tool-call id: `call_` + a random v4 UUID (32 hex chars).
///
/// Random per call, never a per-request counter: a counter restarts at every
/// request, so turn 2 of a conversation would reuse an id already present in
/// the history (`call_1`) and clients that check id uniqueness reject it.
/// Same shape as sglang (`call_` + uuid4 hex), vllm and llama.cpp.
pub fn new_call_id() -> String {
    format!("call_{}", uuid::Uuid::new_v4().simple())
}

/// End-of-generation result (plan C-PARSE `Finish`).
///
/// `prose` is withheld text that is not part of an open call or a partial
/// opening marker; `tool_calls` are closed calls not yet emitted;
/// `dropped_bytes` counts the dropped open call plus partial marker.
#[derive(Debug, Default)]
pub struct FinishOutput {
    pub prose: String,
    pub tool_calls: Vec<ToolCallDelta>,
    pub dropped_bytes: usize,
}

/// True when the arch's tool calls use the Qwen `<tool_call>` XML envelope
/// (and its grammar-constrained `tool_choice` extras); false for gemma4, inkling2_loop and muse-glimmer.
pub fn uses_qwen_envelope(arch: &str) -> bool {
    !matches!(arch, "gemma4" | "inkling2_loop" | "muse-glimmer")
}

/// Parsed tool call from model output
#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: String,  // JSON string
}

/// Parse tool calls from model output.
///
/// Looks for `<tool_call>...</tool_call>` tags and extracts JSON.
/// Returns vector of parsed tool calls.
pub fn parse_tool_calls(output: &str) -> Vec<ParsedToolCall> {
    let mut tool_calls = Vec::new();

    // Regex to match <tool_call>...</tool_call>
    let re = Regex::new(r"<tool_call>(.*?)</tool_call>").unwrap();

    for cap in re.captures_iter(output) {
        let json_str = cap.get(1).unwrap().as_str().trim();

        // Try to parse JSON
        if let Ok(json) = serde_json::from_str::<Value>(json_str) {
            // Extract name and arguments
            if let (Some(name_val), Some(args_val)) = (json.get("name"), json.get("arguments")) {
                if let Some(name) = name_val.as_str() {
                    // arguments can be object or already a string
                    let arguments = if args_val.is_string() {
                        args_val.as_str().unwrap().to_string()
                    } else {
                        args_val.to_string()
                    };

                    tool_calls.push(ParsedToolCall {
                        name: name.to_string(),
                        arguments,
                    });
                }
            }
        }
    }

    tool_calls
}

/// Remove tool call tags from output (for content field).
///
/// Strips all `<tool_call>...</tool_call>` spans, leaving surrounding text.
pub fn strip_tool_call_tags(output: &str) -> String {
    let re = Regex::new(r"<tool_call>.*?</tool_call>").unwrap();
    re.replace_all(output, "").trim().to_string()
}

/// Streaming state the parser reports to the router.
///
/// Coarse-grained on purpose — fine-grained position tracking lives inside
/// each parser implementation; the router only needs to know whether the
/// stream currently sits outside any tool-call, inside one, or in an
/// ambiguous boundary region (a partial sentinel that could still revert
/// to prose).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectState {
    /// Outside any `<tool_call>` block — normal prose or reasoning stream.
    Outside,
    /// Partial sentinel observed that might open a `<tool_call>` block.
    /// Router should buffer until this resolves either way.
    MaybeOpen,
    /// Inside a `<tool_call>` block; stream content is the JSON body.
    Inside,
    /// Partial sentinel observed that might close the current `<tool_call>`.
    MaybeClose,
}

/// A pluggable tool-call parser. One instance per in-flight request.
///
/// Contract:
/// - `detect(chunk)` inspects `chunk` WITHOUT mutating parser state —
///   the router uses this to decide whether to flush or buffer.
/// - `extract_deltas(chunk)` consumes `chunk` into the parser's state
///   machine and returns any `ToolCallDelta`s that just became emittable
///   (ADR-8: first delta per call MUST carry `function.name` non-empty
///   AND a stable `id`).
/// - `reset()` clears per-request state before reuse.
///
/// Parsers MUST be thread-safe (`Send + Sync`) because the engine thread
/// may move them between request-serving slots.
pub trait ToolCallParser: Send + Sync {
    /// Inspect `chunk` and return the current stream state. Pure / stateless
    /// relative to parser state (implementers may look at prior accumulated
    /// context but MUST NOT mutate it here).
    fn detect(&self, chunk: &str) -> DetectState;

    /// Consume `chunk` and emit zero or more tool-call deltas. Implementers
    /// are responsible for ADR-8 atomicity (first delta per call carries
    /// `function.name` + stable `id`).
    fn extract_deltas(&mut self, chunk: &str) -> Vec<ToolCallDelta>;

    /// Reset per-request state. Called between requests when an engine
    /// reuses the same parser instance.
    fn reset(&mut self);

    /// Non-stream feed: prose plus one complete delta per finished call.
    fn feed(&mut self, chunk: &str) -> FeedOutput;

    /// Streaming feed: prose plus incremental deltas (name first, then argument fragments).
    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput;

    /// End-of-generation flush. Default: nothing withheld (the minicpm5
    /// parser never finished); Qwen and gemma4 override it.
    fn finish(&mut self) -> FinishOutput {
        FinishOutput::default()
    }

    /// Whether a call is open: `feed_streaming` already emitted its name (and
    /// maybe argument fragments) but its close tag has not arrived. Default
    /// false, for parsers whose `feed_streaming` emits only finished calls.
    fn has_open_call(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    // A throwaway parser that demonstrates the trait compiles and can be
    // object-safe-dispatched (boxed). No behaviour worth asserting beyond
    // that; real parsers arrive in a later slice.
    struct NoopParser;

    impl ToolCallParser for NoopParser {
        fn detect(&self, _chunk: &str) -> DetectState {
            DetectState::Outside
        }
        fn extract_deltas(&mut self, _chunk: &str) -> Vec<ToolCallDelta> {
            Vec::new()
        }
        fn reset(&mut self) {}
        fn feed(&mut self, _chunk: &str) -> FeedOutput {
            FeedOutput::default()
        }
        fn feed_streaming(&mut self, _chunk: &str) -> StreamingFeedOutput {
            StreamingFeedOutput::default()
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn trait_is_object_safe() {
        let mut b: Box<dyn ToolCallParser> = Box::new(NoopParser);
        assert_eq!(b.detect("x"), DetectState::Outside);
        assert!(b.extract_deltas("x").is_empty());
        b.reset();
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn arch_tool_parser_selects_by_arch() {
        let g = "<|tool_call>call:f{a:1}<tool_call|>";
        let q = "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>";
        let mut p = crate::tool_support::parser_for_arch("gemma4", Default::default());
        assert_eq!(p.feed(g).tool_calls.len(), 1);
        for arch in ["qwen35moe", "qwen35"] {
            let mut p = crate::tool_support::parser_for_arch(arch, Default::default());
            assert_eq!(p.feed(q).tool_calls.len(), 1);
            assert!(uses_qwen_envelope(arch));
        }
        assert!(!uses_qwen_envelope("gemma4"));
        let mut p = crate::tool_support::parser_for_arch("qwen35moe", Default::default());
        assert_eq!(p.feed("hi <tool").prose, "hi ");
        let o = p.finish();
        assert_eq!((o.prose.as_str(), o.dropped_bytes, o.tool_calls.len()), ("", 5, 0));
        let mut g = crate::tool_support::parser_for_arch("gemma4", Default::default());
        assert_eq!(g.feed("hi <|tool_call>call:f{a:").prose, "hi ");
        let o = g.finish();
        assert_eq!((o.prose.as_str(), o.dropped_bytes), ("", "<|tool_call>call:f{a:".len()));
        let mut m = crate::tool_support::parser_for_arch("minicpm5", Default::default());
        let o = m.finish();
        assert_eq!((o.prose.as_str(), o.dropped_bytes, o.tool_calls.len()), ("", 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_state_variants_distinct() {
        // Guard against accidental re-ordering or merging.
        assert_ne!(DetectState::Outside, DetectState::MaybeOpen);
        assert_ne!(DetectState::Inside, DetectState::MaybeClose);
        assert_ne!(DetectState::MaybeOpen, DetectState::MaybeClose);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    // Valid calls (object and string `arguments`) are kept; non-string name, missing
    // `arguments` and invalid JSON bodies are dropped.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_parse_tool_calls_arms() {
        let out = concat!(
            "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>",
            "<tool_call>{\"name\":\"g\",\"arguments\":\"{\\\"x\\\":2}\"}</tool_call>",
            "<tool_call>{\"name\":5,\"arguments\":{}}</tool_call>",
            "<tool_call>{\"name\":\"h\"}</tool_call>",
            "<tool_call>not json</tool_call>",
        );
        let calls = parse_tool_calls(out);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, "{\"a\":1}");
        assert_eq!(calls[1].name, "g");
        assert_eq!(calls[1].arguments, "{\"x\":2}");
        assert!(parse_tool_calls("no calls here").is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_strip_tool_call_tags_keeps_prose() {
        assert_eq!(strip_tool_call_tags("a <tool_call>{}</tool_call> b"), "a  b");
    }
}
