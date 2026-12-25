// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses API (`/v1/responses`) SSE event builders.
//!
//! Each function returns an `axum::response::sse::Event` pre-populated with
//! the correct `event:` name and `data:` JSON payload, shape of
//! `protocol::anthropic::sse`. Every event carries a monotonic
//! `sequence_number` -- a plain `u64` counter OWNED BY THE HANDLER and
//! passed in per call (never global/static).

use axum::response::sse::Event;
use serde_json::json;

use crate::protocol::responses::schema::ResponseObject;

fn ev(name: &'static str, seq: u64, mut payload: serde_json::Value) -> Event {
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("sequence_number".to_string(), json!(seq));
    }
    Event::default().event(name).data(serde_json::to_string(&payload).unwrap_or_default())
}

pub fn response_created(seq: u64, response: &ResponseObject) -> Event {
    ev(
        "response.created",
        seq,
        json!({"type": "response.created", "response": response}),
    )
}

pub fn response_in_progress(seq: u64, response: &ResponseObject) -> Event {
    ev(
        "response.in_progress",
        seq,
        json!({"type": "response.in_progress", "response": response}),
    )
}

pub fn response_output_item_added(
    seq: u64,
    output_index: u32,
    item: &crate::protocol::responses::schema::OutputItem,
) -> Event {
    ev(
        "response.output_item.added",
        seq,
        json!({
            "type": "response.output_item.added",
            "output_index": output_index,
            "item": item,
        }),
    )
}

pub fn response_content_part_added(
    seq: u64,
    output_index: u32,
    content_index: u32,
) -> Event {
    ev(
        "response.content_part.added",
        seq,
        json!({
            "type": "response.content_part.added",
            "output_index": output_index,
            "content_index": content_index,
            "part": {"type": "output_text", "text": "", "annotations": []},
        }),
    )
}

pub fn response_output_text_delta(
    seq: u64,
    output_index: u32,
    content_index: u32,
    delta: &str,
) -> Event {
    ev(
        "response.output_text.delta",
        seq,
        json!({
            "type": "response.output_text.delta",
            "output_index": output_index,
            "content_index": content_index,
            "delta": delta,
        }),
    )
}

pub fn response_reasoning_text_delta(
    seq: u64,
    output_index: u32,
    content_index: u32,
    delta: &str,
) -> Event {
    ev(
        "response.reasoning_text.delta",
        seq,
        json!({
            "type": "response.reasoning_text.delta",
            "output_index": output_index,
            "content_index": content_index,
            "delta": delta,
        }),
    )
}

pub fn response_function_call_arguments_delta(
    seq: u64,
    output_index: u32,
    delta: &str,
) -> Event {
    ev(
        "response.function_call_arguments.delta",
        seq,
        json!({
            "type": "response.function_call_arguments.delta",
            "output_index": output_index,
            "delta": delta,
        }),
    )
}

pub fn response_output_text_done(
    seq: u64,
    output_index: u32,
    content_index: u32,
    text: &str,
) -> Event {
    ev(
        "response.output_text.done",
        seq,
        json!({
            "type": "response.output_text.done",
            "output_index": output_index,
            "content_index": content_index,
            "text": text,
        }),
    )
}

pub fn response_reasoning_text_done(
    seq: u64,
    output_index: u32,
    content_index: u32,
    text: &str,
) -> Event {
    ev(
        "response.reasoning_text.done",
        seq,
        json!({
            "type": "response.reasoning_text.done",
            "output_index": output_index,
            "content_index": content_index,
            "text": text,
        }),
    )
}

pub fn response_function_call_arguments_done(
    seq: u64,
    output_index: u32,
    arguments: &str,
) -> Event {
    ev(
        "response.function_call_arguments.done",
        seq,
        json!({
            "type": "response.function_call_arguments.done",
            "output_index": output_index,
            "arguments": arguments,
        }),
    )
}

pub fn response_content_part_done(
    seq: u64,
    output_index: u32,
    content_index: u32,
) -> Event {
    ev(
        "response.content_part.done",
        seq,
        json!({
            "type": "response.content_part.done",
            "output_index": output_index,
            "content_index": content_index,
        }),
    )
}

pub fn response_output_item_done(
    seq: u64,
    output_index: u32,
    item: &crate::protocol::responses::schema::OutputItem,
) -> Event {
    ev(
        "response.output_item.done",
        seq,
        json!({
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": item,
        }),
    )
}

pub fn response_completed(seq: u64, response: &ResponseObject) -> Event {
    ev(
        "response.completed",
        seq,
        json!({"type": "response.completed", "response": response}),
    )
}

pub fn response_incomplete(seq: u64, response: &ResponseObject) -> Event {
    ev(
        "response.incomplete",
        seq,
        json!({"type": "response.incomplete", "response": response}),
    )
}

pub fn response_failed(seq: u64, response: &ResponseObject) -> Event {
    ev(
        "response.failed",
        seq,
        json!({"type": "response.failed", "response": response}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::responses::schema::{
        IncompleteDetails, OutputItem, OutputTokensDetails, ResponseErrorDetail, ResponsesUsage,
    };
    use crate::protocol::openai::schema::LaiathMetrics;

    fn dummy_response() -> ResponseObject {
        ResponseObject {
            id: "resp_1".to_string(),
            object: "response",
            created_at: 0,
            status: "in_progress".to_string(),
            model: "local".to_string(),
            output: Vec::new(),
            output_text: String::new(),
            usage: ResponsesUsage {
                input_tokens: 0,
                output_tokens: 0,
                total_tokens: 0,
                output_tokens_details: OutputTokensDetails { reasoning_tokens: 0 },
            },
            laiath_metrics: LaiathMetrics {
                prefill_ms: 0,
                decode_ms: 0,
                decode_tps: 0.0,
                decode_tps_sys: 0.0,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                server_ttft_ms: 0,
                finish_reason_detail: "natural_eos",
                reasoning_tokens: None,
                content_tokens: None,
                actual_prefill_tokens: 0,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                features: None,
                warnings: Vec::new(),
                histograms: None,
            },
            incomplete_details: None::<IncompleteDetails>,
            error: None::<ResponseErrorDetail>,
            store: false,
            previous_response_id: None,
            metadata: None,
        }
    }

    /// Renders a single `Event` through the real axum SSE response path
    /// (`Sse::new` -> `IntoResponse` -> body bytes), rather than
    /// reconstructing the expected JSON independently -- so the assertion
    /// actually fails if `ev()` stops inserting `sequence_number`, drops a
    /// field, or a builder function passes the wrong event name/payload.
    async fn render(event: Event) -> String {
        use axum::response::IntoResponse as _;
        let stream = tokio_stream::once(Ok::<_, std::convert::Infallible>(event));
        let resp = axum::response::sse::Sse::new(stream).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        String::from_utf8(body.to_vec()).unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_response_created_carries_sequence_number() {
        let r = dummy_response();
        let rendered = render(response_created(7, &r)).await;
        assert!(rendered.contains("event: response.created"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":7"), "{rendered}");
        assert!(rendered.contains("\"type\":\"response.created\""), "{rendered}");
        assert!(rendered.contains(&format!("\"id\":\"{}\"", r.id)), "{rendered}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_output_item_added_carries_item_and_output_index() {
        let item = OutputItem::Message {
            id: "msg_1".to_string(),
            status: "in_progress",
            role: "assistant",
            content: Vec::new(),
        };
        let rendered = render(response_output_item_added(1, 3, &item)).await;
        assert!(rendered.contains("event: response.output_item.added"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":1"), "{rendered}");
        assert!(rendered.contains("\"output_index\":3"), "{rendered}");
        assert!(rendered.contains("\"id\":\"msg_1\""), "{rendered}");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::protocol::openai::schema::LaiathMetrics;
    use crate::protocol::responses::schema::{
        IncompleteDetails, OutputItem, OutputTokensDetails, ResponseErrorDetail, ResponsesUsage,
    };

    fn dummy_response() -> ResponseObject {
        ResponseObject {
            id: "resp_cov".to_string(),
            object: "response",
            created_at: 0,
            status: "in_progress".to_string(),
            model: "local".to_string(),
            output: Vec::new(),
            output_text: String::new(),
            usage: ResponsesUsage {
                input_tokens: 0,
                output_tokens: 0,
                total_tokens: 0,
                output_tokens_details: OutputTokensDetails { reasoning_tokens: 0 },
            },
            laiath_metrics: LaiathMetrics {
                prefill_ms: 0,
                decode_ms: 0,
                decode_tps: 0.0,
                decode_tps_sys: 0.0,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                server_ttft_ms: 0,
                finish_reason_detail: "natural_eos",
                reasoning_tokens: None,
                content_tokens: None,
                actual_prefill_tokens: 0,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                features: None,
                warnings: Vec::new(),
                histograms: None,
            },
            incomplete_details: None::<IncompleteDetails>,
            error: None::<ResponseErrorDetail>,
            store: false,
            previous_response_id: None,
            metadata: None,
        }
    }

    async fn render(event: Event) -> String {
        use axum::response::IntoResponse as _;
        let stream = tokio_stream::once(Ok::<_, std::convert::Infallible>(event));
        let resp = axum::response::sse::Sse::new(stream).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        String::from_utf8(body.to_vec()).unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cov_sse_lifecycle_events_carry_response() {
        let r = dummy_response();
        let cases = [
            ("response.created", response_created(1, &r)),
            ("response.in_progress", response_in_progress(2, &r)),
            ("response.completed", response_completed(3, &r)),
            ("response.incomplete", response_incomplete(4, &r)),
            ("response.failed", response_failed(5, &r)),
        ];
        for (i, (name, event)) in cases.into_iter().enumerate() {
            let rendered = render(event).await;
            assert!(rendered.contains(&format!("event: {name}")), "{rendered}");
            assert!(rendered.contains(&format!("\"sequence_number\":{}", i + 1)), "{rendered}");
            assert!(rendered.contains(&format!("\"type\":\"{name}\"")), "{rendered}");
            assert!(rendered.contains("\"id\":\"resp_cov\""), "{rendered}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cov_sse_item_and_part_events_carry_indices() {
        let item = OutputItem::Message {
            id: "msg_cov".to_string(),
            status: "completed",
            role: "assistant",
            content: Vec::new(),
        };
        let rendered = render(response_output_item_done(9, 2, &item)).await;
        assert!(rendered.contains("event: response.output_item.done"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":9"), "{rendered}");
        assert!(rendered.contains("\"output_index\":2"), "{rendered}");
        assert!(rendered.contains("\"id\":\"msg_cov\""), "{rendered}");

        let rendered = render(response_content_part_added(10, 2, 1)).await;
        assert!(rendered.contains("event: response.content_part.added"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":10"), "{rendered}");
        assert!(rendered.contains("\"output_index\":2"), "{rendered}");
        assert!(rendered.contains("\"content_index\":1"), "{rendered}");
        assert!(rendered.contains("\"type\":\"output_text\""), "{rendered}");

        let rendered = render(response_content_part_done(11, 3, 4)).await;
        assert!(rendered.contains("event: response.content_part.done"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":11"), "{rendered}");
        assert!(rendered.contains("\"output_index\":3"), "{rendered}");
        assert!(rendered.contains("\"content_index\":4"), "{rendered}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cov_sse_text_and_reasoning_delta_done_events() {
        let rendered = render(response_output_text_delta(1, 0, 2, "hel")).await;
        assert!(rendered.contains("event: response.output_text.delta"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":1"), "{rendered}");
        assert!(rendered.contains("\"content_index\":2"), "{rendered}");
        assert!(rendered.contains("\"delta\":\"hel\""), "{rendered}");

        let rendered = render(response_output_text_done(2, 0, 2, "hello")).await;
        assert!(rendered.contains("event: response.output_text.done"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":2"), "{rendered}");
        assert!(rendered.contains("\"text\":\"hello\""), "{rendered}");

        let rendered = render(response_reasoning_text_delta(3, 1, 0, "thi")).await;
        assert!(rendered.contains("event: response.reasoning_text.delta"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":3"), "{rendered}");
        assert!(rendered.contains("\"output_index\":1"), "{rendered}");
        assert!(rendered.contains("\"delta\":\"thi\""), "{rendered}");

        let rendered = render(response_reasoning_text_done(4, 1, 0, "think")).await;
        assert!(rendered.contains("event: response.reasoning_text.done"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":4"), "{rendered}");
        assert!(rendered.contains("\"text\":\"think\""), "{rendered}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cov_sse_function_call_argument_events() {
        let rendered = render(response_function_call_arguments_delta(5, 2, "{\"a\"")).await;
        assert!(rendered.contains("event: response.function_call_arguments.delta"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":5"), "{rendered}");
        assert!(rendered.contains("\"output_index\":2"), "{rendered}");
        assert!(rendered.contains("\"delta\":\"{\\\"a\\\"\""), "{rendered}");

        let rendered = render(response_function_call_arguments_done(6, 2, "{\"a\":1}")).await;
        assert!(rendered.contains("event: response.function_call_arguments.done"), "{rendered}");
        assert!(rendered.contains("\"sequence_number\":6"), "{rendered}");
        assert!(rendered.contains("\"arguments\":\"{\\\"a\\\":1}\""), "{rendered}");
    }
}
