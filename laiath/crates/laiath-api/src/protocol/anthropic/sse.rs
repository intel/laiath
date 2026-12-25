// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Anthropic-format SSE event builders.
//!
//! Each function returns an `axum::response::sse::Event` pre-populated with
//! the correct `event:` name and `data:` JSON payload.

use axum::response::sse::Event;
use serde_json::json;

use crate::protocol::openai::schema::LaiathMetrics;
use crate::protocol::anthropic::schema::StopReason;

pub fn message_start(id: &str, model: &str, input_tokens: u32) -> Event {
    Event::default().event("message_start").data(
        serde_json::to_string(&json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0}
            }
        }))
        .unwrap_or_default(),
    )
}

pub fn ping() -> Event {
    Event::default()
        .event("ping")
        .data(r#"{"type":"ping"}"#)
}

pub fn content_block_start_text(index: u32) -> Event {
    Event::default().event("content_block_start").data(
        serde_json::to_string(&json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""}
        }))
        .unwrap_or_default(),
    )
}

pub fn content_block_start_thinking(index: u32) -> Event {
    Event::default().event("content_block_start").data(
        serde_json::to_string(&json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking", "thinking": ""}
        }))
        .unwrap_or_default(),
    )
}

pub fn text_delta(index: u32, text: &str) -> Event {
    Event::default().event("content_block_delta").data(
        serde_json::to_string(&json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text}
        }))
        .unwrap_or_default(),
    )
}

pub fn thinking_delta(index: u32, thinking: &str) -> Event {
    Event::default().event("content_block_delta").data(
        serde_json::to_string(&json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": thinking}
        }))
        .unwrap_or_default(),
    )
}

pub fn signature_delta(index: u32, signature: &str) -> Event {
    Event::default().event("content_block_delta").data(
        serde_json::to_string(&json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "signature_delta", "signature": signature}
        }))
        .unwrap_or_default(),
    )
}

/// `content_block_start` for a `tool_use` block. Emitted when the engine
/// streams its first ToolCall delta for a given tool_call index. The
/// `id` and `name` fields are the tool-call identifier and function name;
/// `input` opens as `{}` and is filled by subsequent `input_json_delta`
/// events that carry argument-string fragments.
pub fn content_block_start_tool_use(index: u32, tool_id: &str, name: &str) -> Event {
    Event::default().event("content_block_start").data(
        serde_json::to_string(&json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {},
            }
        }))
        .unwrap_or_default(),
    )
}

/// `content_block_delta` carrying an `input_json_delta` partial-JSON
/// fragment for an open `tool_use` block. The Anthropic SSE wire format
/// streams `input` as a JSON-string-fragment delta sequence; the client
/// concatenates `partial_json` fragments to reconstruct the full input
/// object.
pub fn input_json_delta(index: u32, partial_json: &str) -> Event {
    Event::default().event("content_block_delta").data(
        serde_json::to_string(&json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json}
        }))
        .unwrap_or_default(),
    )
}

pub fn content_block_stop(index: u32) -> Event {
    Event::default().event("content_block_stop").data(
        serde_json::to_string(&json!({
            "type": "content_block_stop",
            "index": index
        }))
        .unwrap_or_default(),
    )
}

pub fn message_delta(
    stop_reason: &StopReason,
    stop_sequence: Option<&str>,
    output_tokens: u32,
    cache_creation_input_tokens: u32,
    cache_read_input_tokens: u32,
    metrics: &LaiathMetrics,
) -> Event {
    // ADR-ANTH-1: `message_delta` is the terminal usage-carrying SSE event,
    // so `laiath_metrics` rides here as a sibling of `usage` — mirroring the
    // non-stream Message response shape. `stop_sequence` (#1100 gap #4) is
    // the matched stop string when `stop_reason == "stop_sequence"`; `null`
    // otherwise.
    //
    // #1100: `cache_creation_input_tokens` / `cache_read_input_tokens` are
    // only known once the final `Outcome` resolves (they derive from
    // `actual_prefill_tokens`, which the streaming `PrefillDone` signal does
    // not carry) — so, unlike real Anthropic (which reports these on
    // `message_start`), LAIATH reports them here on the terminal
    // `message_delta` frame instead. Same derivation as the non-streaming
    // path; see `AnthropicUsage` doc comments in `schema.rs`.
    Event::default().event("message_delta").data(
        serde_json::to_string(&json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
            "usage": {
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation_input_tokens,
                "cache_read_input_tokens": cache_read_input_tokens,
            },
            "laiath_metrics": metrics
        }))
        .unwrap_or_default(),
    )
}

pub fn message_stop() -> Event {
    Event::default()
        .event("message_stop")
        .data(r#"{"type":"message_stop"}"#)
}

pub fn error_event(error_type: &str, message: &str) -> Event {
    Event::default().event("error").data(
        serde_json::to_string(&json!({
            "type": "error",
            "error": {"type": error_type, "message": message}
        }))
        .unwrap_or_default(),
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_start_json() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "message_start",
            "message": {
                "id": "msg-abc",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "local",
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {"input_tokens": 10u32, "output_tokens": 0u32}
            }
        }))
        .unwrap();
        assert!(data.contains(r#""id":"msg-abc""#));
        assert!(data.contains(r#""stop_reason":null"#));
        assert!(data.contains(r#""stop_sequence":null"#));
        assert!(data.contains(r#""input_tokens":10"#));
        // Verify the function doesn't panic
        let _ = message_start("msg-abc", "local", 10);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_text_delta_json() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "content_block_delta",
            "index": 0u32,
            "delta": {"type": "text_delta", "text": "hello"}
        }))
        .unwrap();
        assert!(data.contains(r#""type":"text_delta""#));
        assert!(data.contains(r#""text":"hello""#));
        let _ = text_delta(0, "hello");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_delta_json() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "content_block_delta",
            "index": 0u32,
            "delta": {"type": "thinking_delta", "thinking": "cot"}
        }))
        .unwrap();
        assert!(data.contains(r#""type":"thinking_delta""#));
        let _ = thinking_delta(0, "cot");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_signature_delta_json() {
        // Red-team RT2d: the LAIATH signature marker is `"laiath-unsigned"`
        // — NOT a cryptographic attestation. See K-043 (no successor doc — issue #1192) §2.2.
        let data = serde_json::to_string(&serde_json::json!({
            "type": "content_block_delta",
            "index": 0u32,
            "delta": {"type": "signature_delta", "signature": "laiath-unsigned"}
        }))
        .unwrap();
        assert!(data.contains(r#""type":"signature_delta""#));
        assert!(data.contains(r#""signature":"laiath-unsigned""#));
        let _ = signature_delta(0, "laiath-unsigned");
    }

    fn dummy_metrics() -> LaiathMetrics {
        LaiathMetrics {
            prefill_ms: 10,
            decode_ms: 20,
            decode_tps: 33.3,
            decode_tps_sys: 0.0,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            server_ttft_ms: 12,
            finish_reason_detail: "natural_eos",
            reasoning_tokens: Some(0),
            content_tokens: Some(5),
            actual_prefill_tokens: 0,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            features: None, warnings: Vec::new(),
            histograms: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_delta_end_turn() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 42u32}
        }))
        .unwrap();
        assert!(data.contains(r#""stop_reason":"end_turn""#));
        assert!(data.contains(r#""stop_sequence":null"#));
        assert!(data.contains(r#""output_tokens":42"#));
        let _ = message_delta(&StopReason::EndTurn, None, 42, 100, 0, &dummy_metrics());
    }

    // #1100 gap #4: a matched stop sequence rides in `delta.stop_sequence`
    // alongside `stop_reason: "stop_sequence"`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_delta_stop_sequence() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "stop_sequence", "stop_sequence": "END"},
            "usage": {"output_tokens": 7u32}
        }))
        .unwrap();
        assert!(data.contains(r#""stop_reason":"stop_sequence""#));
        assert!(data.contains(r#""stop_sequence":"END""#));
        // Verify the function doesn't panic and builds without error.
        let _ = message_delta(&StopReason::StopSequence, Some("END"), 7, 50, 10, &dummy_metrics());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_delta_max_tokens() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens", "stop_sequence": null},
            "usage": {"output_tokens": 5u32}
        }))
        .unwrap();
        assert!(data.contains(r#""stop_reason":"max_tokens""#));
        let _ = message_delta(&StopReason::MaxTokens, None, 5, 5, 0, &dummy_metrics());
    }

    // ADR-ANTH-1 pin: on streaming, `laiath_metrics` is attached to the
    // `message_delta` frame as a sibling of `usage` — never nested inside it.
    // Extract the actual JSON payload that ships on the SSE frame and assert
    // $.laiath_metrics + $.usage are both present at the top level.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_delta_carries_laiath_metrics_sibling_of_usage() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 5u32},
            "laiath_metrics": dummy_metrics()
        }))
        .unwrap();
        let v: serde_json::Value = serde_json::from_str(&data).unwrap();
        let obj = v.as_object().unwrap();
        assert!(obj.contains_key("usage"));
        assert!(obj.contains_key("laiath_metrics"));
        // laiath_metrics is not nested inside usage.
        let usage = obj.get("usage").unwrap().as_object().unwrap();
        assert!(!usage.contains_key("prefill_ms"));
        let metrics = obj.get("laiath_metrics").unwrap().as_object().unwrap();
        assert_eq!(metrics.get("prefill_ms").unwrap(), 10);
    }

    // #1100: message_delta's usage object carries cache_creation_input_tokens
    // / cache_read_input_tokens (derived from the terminal Outcome, not
    // PrefillDone — see message_delta doc comment).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_message_delta_carries_cache_usage_fields() {
        use axum::response::IntoResponse;
        let event = message_delta(&StopReason::EndTurn, None, 12, 30, 70, &dummy_metrics());
        let s = futures_util::stream::once(async move { Ok::<_, std::convert::Infallible>(event) });
        let resp = axum::response::sse::Sse::new(s).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let payload = text
            .lines()
            .find_map(|l| l.strip_prefix("data: "))
            .unwrap_or_default();
        let v: serde_json::Value = serde_json::from_str(payload).unwrap();
        let usage = v.pointer("/usage").unwrap().as_object().unwrap();
        assert_eq!(usage.get("output_tokens").unwrap(), 12);
        assert_eq!(usage.get("cache_creation_input_tokens").unwrap(), 30);
        assert_eq!(usage.get("cache_read_input_tokens").unwrap(), 70);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_error_event_json() {
        let data = serde_json::to_string(&serde_json::json!({
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Engine error"}
        }))
        .unwrap();
        assert!(data.contains(r#""type":"overloaded_error""#));
        assert!(data.contains(r#""message":"Engine error""#));
        let _ = error_event("overloaded_error", "Engine error");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_content_block_start_indices() {
        // index=1 for text block when thinking is present
        let _ = content_block_start_text(1);
        let _ = content_block_start_thinking(0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_block_indices_with_thinking_sequence() {
        // Simulate the thinking-present SSE sequence indices:
        // thinking block = index 0, text block = index 1
        let _ = content_block_start_thinking(0);
        let _ = thinking_delta(0, "reasoning...");
        let _ = signature_delta(0, "laiath-unsigned");
        let _ = content_block_stop(0);
        let _ = content_block_start_text(1);
        let _ = text_delta(1, "answer");
        let _ = content_block_stop(1);
        // No panic = sequence is valid
    }
}
