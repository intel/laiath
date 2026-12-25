// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Chat Completions wire-protocol surface.
//!
//! - `schema` — `ChatCompletionRequest` / `ChatCompletionResponse` /
//!   `Message` / `Tool` / `Choice` / `Usage` / `LaiathMetrics` etc.,
//!   plus `impl From<ChatCompletionRequest> for EngineRequest`.
//!   Always compiled (allocation-free shape types are reachable from
//!   non-HTTP build flavours).
//! - `sse` — `text/event-stream` chunk constructors. Requires the
//!   `sycl` + `http` feature pair (axum / tokio dep).
//! - `handler` — `POST /v1/chat/completions` axum handler. Requires
//!   `sycl` + `http`.

pub mod execution_plan;
pub mod schema;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod completions;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod sse;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod handler;

/// l1-streaming / l1-thinking properties (WP7b): stream equals non-stream over
/// every split, reasoning split is a partition, finish_reason mapping is total.
#[cfg(all(test, feature = "sycl", feature = "http"))]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: framework-level
    // wire-shape properties with no workload coupling --
    // `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

    use std::sync::Arc;
    use std::time::Instant;

    use axum::response::IntoResponse;
    use tokio::sync::{mpsc, oneshot};

    use super::handler::{non_streaming_response, streaming_response};
    use super::schema::{FinishReason, FunctionCallDelta, ToolCallDelta};
    use crate::engine::{
        Outcome, ThinkSplit, TokenEvent, GEMMA4_THINK_CLOSE, GEMMA4_THINK_OPEN,
    };
    use crate::error::ApiError;

    fn outcome(reason: FinishReason) -> Outcome {
        Outcome {
            prompt_tokens: 4, completion_tokens: 2, reasoning_tokens: 0, content_tokens: 2, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: reason,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    fn tool_delta() -> ToolCallDelta {
        ToolCallDelta {
            index: 0,
            id: Some("call_1".to_string()),
            r#type: Some("function".to_string()),
            function: Some(FunctionCallDelta {
                name: Some("get_weather".to_string()),
                arguments: Some("{\"city\":\"Paris\"}".to_string()),
            }),
        }
    }

    async fn channels(
        events: Vec<TokenEvent>,
        reason: FinishReason,
    ) -> (mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>) {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(32);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        for e in events {
            tok_tx.send(e).await.unwrap();
        }
        drop(tok_tx);
        done_tx.send(Ok(outcome(reason))).ok().unwrap();
        (tok_rx, done_rx)
    }

    /// One recorded raw output cut at byte `k` (a char boundary): reasoning part
    /// is `full[..r]`, content part is `full[r..]`; every piece becomes the
    /// events the engine would emit for it, then one tool-call delta.
    fn events_for_split(full: &str, r: usize, k: usize) -> Vec<TokenEvent> {
        let mut ev = Vec::new();
        for (a, b) in [(0usize, k), (k, full.len())] {
            if a < r && a < b.min(r) {
                ev.push(TokenEvent::Reasoning(full[a..b.min(r)].to_string()));
            }
            if b > r && b > a.max(r) {
                ev.push(TokenEvent::Content(full[a.max(r)..b].to_string()));
            }
        }
        ev.push(TokenEvent::ToolCall(tool_delta()));
        ev
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn stream_every_split_equals_nonstream() {
        let reasoning = "step one \u{e9}\nstep two";
        let content = "Answer: 42 \u{2713} done";
        let full = format!("{reasoning}{content}");
        let r = reasoning.len();
        let mut cuts: Vec<usize> = full.char_indices().map(|(i, _)| i).collect();
        cuts.push(full.len());
        assert!(cuts.len() > 20, "enough split points to be a property");
        for k in cuts {
            // Non-stream message.
            let (rx, done) = channels(events_for_split(&full, r, k), FinishReason::Stop).await;
            let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
            let axum::Json(resp) = non_streaming_response(
                "m".to_string(), rx, done, true, None, "req".to_string(), Instant::now(), metrics, None, "qwen4moe",
            )
            .await
            .unwrap_or_else(|_| panic!("non_streaming_response failed at split {k}"));
            let v = serde_json::to_value(&resp).unwrap();
            let msg = &v["choices"][0]["message"];
            assert_eq!(msg["content"], content, "split {k}");
            assert_eq!(msg["reasoning_content"], reasoning, "split {k}");
            assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_weather");

            // Streamed deltas.
            let (rx, done) = channels(events_for_split(&full, r, k), FinishReason::Stop).await;
            let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
            let resp = streaming_response(
                "m".to_string(), false, rx, done, None, "req".to_string(), Instant::now(), metrics, None,
            )
            .into_response();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
            let text = String::from_utf8(body.to_vec()).expect("utf8");
            let (mut c, mut rc, mut name, mut args) = (String::new(), String::new(), String::new(), String::new());
            let mut finish: Option<String> = None;
            for line in text.lines() {
                let Some(d) = line.strip_prefix("data:") else { continue };
                let d = d.trim();
                if d == "[DONE]" {
                    continue;
                }
                let j: serde_json::Value = serde_json::from_str(d).unwrap();
                let Some(choice) = j["choices"].get(0) else { continue };
                if let Some(s) = choice["delta"]["content"].as_str() {
                    c.push_str(s);
                }
                if let Some(s) = choice["delta"]["reasoning_content"].as_str() {
                    rc.push_str(s);
                }
                if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
                    for call in calls {
                        name.push_str(call["function"]["name"].as_str().unwrap_or(""));
                        args.push_str(call["function"]["arguments"].as_str().unwrap_or(""));
                    }
                }
                if let Some(f) = choice["finish_reason"].as_str() {
                    finish = Some(f.to_string());
                }
            }
            assert_eq!(c, msg["content"].as_str().unwrap(), "content, split {k}");
            assert_eq!(rc, msg["reasoning_content"].as_str().unwrap(), "reasoning, split {k}");
            assert_eq!(name, msg["tool_calls"][0]["function"]["name"].as_str().unwrap(), "tool name, split {k}");
            assert_eq!(args, msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap(), "tool args, split {k}");
            assert_eq!(finish.as_deref(), v["choices"][0]["finish_reason"].as_str(), "finish_reason, split {k}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_split_partition() {
        // The splitter drops exactly the OPEN and CLOSE markers: reasoning +
        // markers + answer reassembles the raw output for every split point.
        let raw = format!("{GEMMA4_THINK_OPEN}weigh \u{e9} options\n{GEMMA4_THINK_CLOSE}final \u{2713} answer");
        let mut cuts: Vec<usize> = raw.char_indices().map(|(i, _)| i).collect();
        cuts.push(raw.len());
        for k in cuts {
            let mut s = ThinkSplit::new(false);
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for piece in [&raw[..k], &raw[k..]] {
                let out = s.feed(piece);
                reasoning.push_str(&out.reasoning);
                if let Some(a) = out.answer {
                    answer.push_str(&a);
                }
            }
            assert_eq!(reasoning, "weigh \u{e9} options\n", "reasoning, split {k}");
            assert_eq!(answer, "final \u{2713} answer", "answer, split {k}");
            let rebuilt = format!("{GEMMA4_THINK_OPEN}{reasoning}{GEMMA4_THINK_CLOSE}{answer}");
            assert_eq!(rebuilt, raw, "partition, split {k}");
        }
    }

    /// Wire string for every variant by an exhaustive match (no `_`): a new
    /// `FinishReason` variant fails to compile here until it is mapped.
    fn wire(r: FinishReason) -> &'static str {
        match r {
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

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finish_reason_total() {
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
        let mut seen = std::collections::HashSet::new();
        for r in all {
            let w = wire(r);
            assert_eq!(serde_json::to_value(r).unwrap(), w, "serialized form of {r:?}");
            assert!(!r.as_detail().is_empty(), "detail of {r:?}");
            assert!(seen.insert(w), "distinct wire string for {r:?}");
        }
        assert_eq!(seen.len(), all.len());
    }
}
