// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Helpers that build OpenAI-shaped SSE frames.
//!
//! Each frame is `data: {json}\n\n`; the stream terminates with a
//! literal `data: [DONE]\n\n` sentinel (axum's `Event::default().data("[DONE]")`
//! emits that exact bytes). Keep-alive is 15 s (ADR: plan.md SSE section).

use std::convert::Infallible;

use axum::response::sse::{Event, KeepAlive};

use crate::protocol::openai::schema::{
    ChatCompletionChunk, ChoiceDelta, Delta, FinishReason, LaiathMetrics, Logprobs, ToolCallDelta,
    Usage, UsageField,
};

const OBJECT_CHUNK: &str = "chat.completion.chunk";

/// GAP-1 helper: map the request's `include_usage` flag to the `usage`
/// field shape carried by an intermediate (content/role/tool/finish) chunk.
/// `true` → explicit `"usage": null` (OpenAI/sglang/vllm parity); `false` →
/// field omitted (default wire, byte-identical to the pre-include_usage form).
fn intermediate_usage(include_usage: bool) -> UsageField {
    if include_usage {
        UsageField::Null
    } else {
        UsageField::Omit
    }
}

/// First chunk: only the role delta. OpenAI clients expect this exactly.
/// `include_usage` toggles the GAP-1 `"usage": null` field (see
/// [`intermediate_usage`]).
pub fn role_chunk(id: &str, created: i64, model: &str, include_usage: bool) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: OBJECT_CHUNK,
        created,
        model: model.to_string(),
        choices: vec![ChoiceDelta {
            index: 0,
            delta: Delta {
                role: Some("assistant"),
                content: None,
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: None,
            logprobs: None,
        }],
        usage: intermediate_usage(include_usage),
        laiath_metrics: None,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Content or reasoning delta chunk. `include_usage` toggles the GAP-1
/// `"usage": null` field (see [`intermediate_usage`]). `logprobs` carries the
/// OpenAI per-token logprobs object (#512) when the request enabled it.
pub fn content_chunk(
    id: &str,
    created: i64,
    model: &str,
    content: Option<String>,
    reasoning: Option<String>,
    include_usage: bool,
    logprobs: Option<Logprobs>,
) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: OBJECT_CHUNK,
        created,
        model: model.to_string(),
        choices: vec![ChoiceDelta {
            index: 0,
            delta: Delta {
                role: None,
                content,
                reasoning_content: reasoning,
                tool_calls: None,
            },
            finish_reason: None,
            logprobs,
        }],
        usage: intermediate_usage(include_usage),
        laiath_metrics: None,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Tool-call delta chunk. `include_usage` toggles the GAP-1 `"usage": null`
/// field (see [`intermediate_usage`]).
pub fn tool_call_chunk(
    id: &str,
    created: i64,
    model: &str,
    delta: ToolCallDelta,
    include_usage: bool,
) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: OBJECT_CHUNK,
        created,
        model: model.to_string(),
        choices: vec![ChoiceDelta {
            index: 0,
            delta: Delta {
                role: None,
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![delta]),
            },
            finish_reason: None,
            logprobs: None,
        }],
        usage: intermediate_usage(include_usage),
        laiath_metrics: None,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Final chunk carrying `finish_reason`, `usage`, and `laiath_metrics`.
/// GAP-1: `usage` shape depends on `include_usage`:
///   - `include_usage == true`  → `UsageField::Null` (explicit `"usage": null`);
///     the real usage rides on the trailing `usage_only_chunk` instead, so the
///     finish chunk carries `laiath_metrics` + `finish_reason` + `"usage": null`.
///   - `include_usage == false` → `UsageField::Set(usage)` (populated); the
///     finish chunk is the sole usage carrier (benchmark tooling reads it here),
///     byte-identical to the pre-GAP-1 wire.
/// `laiath_metrics` is always present so internal benchmark tooling can read
/// it off the finish chunk in both modes.
pub fn final_chunk(
    id: &str,
    created: i64,
    model: &str,
    finish_reason: FinishReason,
    usage: Usage,
    include_usage: bool,
    metrics: LaiathMetrics,
) -> Event {
    let usage_field = if include_usage {
        UsageField::Null
    } else {
        UsageField::Set(usage)
    };
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: OBJECT_CHUNK,
        created,
        model: model.to_string(),
        choices: vec![ChoiceDelta {
            index: 0,
            delta: Delta::default(),
            finish_reason: Some(finish_reason),
            logprobs: None,
        }],
        usage: usage_field,
        laiath_metrics: Some(metrics),
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Usage-only chunk: empty `choices: []`, populated `usage`, no
/// `laiath_metrics`. Emitted as a trailing frame (after `final_chunk`,
/// before `[DONE]`) ONLY when the client sets
/// `stream_options.include_usage = true`, matching the OpenAI spec shape.
pub fn usage_only_chunk(id: &str, created: i64, model: &str, usage: Usage) -> Event {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: OBJECT_CHUNK,
        created,
        model: model.to_string(),
        choices: vec![],
        usage: UsageField::Set(usage),
        laiath_metrics: None,
    };
    Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
}

/// Literal OpenAI [DONE] sentinel.
pub fn done_event() -> Result<Event, Infallible> {
    Ok(Event::default().data("[DONE]"))
}

/// Standard keep-alive: 15 s interval, empty comment payload.
pub fn keep_alive() -> KeepAlive {
    KeepAlive::new()
        .interval(std::time::Duration::from_secs(15))
        .text("")
}

/// Proxy-safe SSE response headers (R5.d — K-043 (no successor doc — issue #1192) §3.7.3/§3.7.4).
/// Applied symmetrically on `/v1/chat/completions` and `/v1/messages`.
pub fn sse_stream_headers() -> [(axum::http::HeaderName, axum::http::HeaderValue); 2] {
    use axum::http::header::{CACHE_CONTROL, HeaderName, HeaderValue};
    const X_ACCEL_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");
    [
        (CACHE_CONTROL, HeaderValue::from_static("no-cache")),
        (X_ACCEL_BUFFERING, HeaderValue::from_static("no")),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    // GAP-1: the usage-only chunk must serialise with an empty
    // `"choices":[]` array, a populated `usage`, and NO `laiath_metrics`
    // (skipped because None). This is the OpenAI
    // `stream_options.include_usage` trailing-chunk shape.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn usage_only_chunk_serialises_with_empty_choices_and_usage() {
        let usage = Usage {
            prompt_tokens: 7,
            completion_tokens: 3,
            total_tokens: 10,
            ..Default::default()
        };
        // Mirror the builder body so we can inspect the serialised wire
        // shape (axum's `Event` keeps its data string private).
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-x".to_string(),
            object: OBJECT_CHUNK,
            created: 1,
            model: "m".to_string(),
            choices: vec![],
            usage: UsageField::Set(usage),
            laiath_metrics: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(json.contains("\"choices\":[]"), "got: {json}");
        assert!(json.contains("\"usage\":{"), "got: {json}");
        assert!(json.contains("\"prompt_tokens\":7"), "got: {json}");
        assert!(json.contains("\"total_tokens\":10"), "got: {json}");
        assert!(!json.contains("laiath_metrics"), "got: {json}");

        // The builder itself must not panic and must produce an Event.
        let _ev = usage_only_chunk(
            "chatcmpl-x",
            1,
            "m",
            Usage { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10, ..Default::default() },
        );
    }

    // GAP-1: `final_chunk` with include_usage=false carries the populated
    // usage object (sole carrier, benchmark-tooling path); with
    // include_usage=true it carries an explicit `"usage": null` plus
    // laiath_metrics + finish_reason. The struct mirror below lets us inspect
    // the serialised `usage` shape (Set vs Null) the builder produces.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn final_chunk_usage_shape_depends_on_include_usage() {
        let usage = Usage { prompt_tokens: 7, completion_tokens: 3, total_tokens: 10, ..Default::default() };

        // include_usage=false → Set(usage): populated object on the wire.
        let set_chunk = ChatCompletionChunk {
            id: "x".to_string(),
            object: OBJECT_CHUNK,
            created: 1,
            model: "m".to_string(),
            choices: vec![ChoiceDelta {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(FinishReason::Stop),
                logprobs: None,
            }],
            usage: UsageField::Set(usage.clone()),
            laiath_metrics: None,
        };
        let set_json = serde_json::to_string(&set_chunk).unwrap();
        assert!(set_json.contains("\"usage\":{"), "Set → object: {set_json}");
        assert!(set_json.contains("\"total_tokens\":10"), "got: {set_json}");

        // include_usage=true → Null: explicit `"usage":null` on the wire.
        let null_chunk = ChatCompletionChunk {
            id: "x".to_string(),
            object: OBJECT_CHUNK,
            created: 1,
            model: "m".to_string(),
            choices: vec![ChoiceDelta {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(FinishReason::Stop),
                logprobs: None,
            }],
            usage: UsageField::Null,
            laiath_metrics: None,
        };
        let null_json = serde_json::to_string(&null_chunk).unwrap();
        assert!(null_json.contains("\"usage\":null"), "Null → explicit null: {null_json}");

        // Omit: field absent entirely.
        let omit_chunk = ChatCompletionChunk {
            id: "x".to_string(),
            object: OBJECT_CHUNK,
            created: 1,
            model: "m".to_string(),
            choices: vec![ChoiceDelta {
                index: 0,
                delta: Delta::default(),
                finish_reason: Some(FinishReason::Stop),
                logprobs: None,
            }],
            usage: UsageField::Omit,
            laiath_metrics: None,
        };
        let omit_json = serde_json::to_string(&omit_chunk).unwrap();
        assert!(!omit_json.contains("\"usage\""), "Omit → field absent: {omit_json}");

        // Builders must not panic and must produce an Event in both modes.
        let m = LaiathMetrics {
            prefill_ms: 1, decode_ms: 1, decode_tps: 1.0, decode_tps_sys: 0.0,
            sys_decode_active_ms: 0, sys_decode_tokens: 0, server_ttft_ms: 1,
            finish_reason_detail: "natural_eos", reasoning_tokens: None,
            content_tokens: None, actual_prefill_tokens: 0, cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0, features: None, warnings: Vec::new(),
            histograms: None,
        };
        let _e1 = final_chunk("x", 1, "m", FinishReason::Stop, usage.clone(), false, m.clone());
        let _e2 = final_chunk("x", 1, "m", FinishReason::Stop, usage, true, m);
    }
}
