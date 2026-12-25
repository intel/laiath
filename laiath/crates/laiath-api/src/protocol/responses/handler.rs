// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/responses` + `GET /v1/responses/:id` -- OpenAI Responses API
//! handlers.
//!
//! Validates -> resolves model alias -> translates `ResponsesRequest` ->
//! `EngineRequest` -> submits `ChatJob` -> streams (SSE) or collects tokens,
//! same shape as `protocol::openai::handler` / `protocol::anthropic::handler`.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use async_stream::stream;
use axum::extract::{Path, State};
use axum::response::sse::Sse;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::protocol::capability_gate::{require_capability, ArchCaps, CapId};
use crate::protocol::degrade::{apply_degrade_header, report_request_degrades, DegradeSink};
use crate::engine::{ChatJob, Job, Outcome, TokenEvent, TOK_CHANNEL_CAPACITY};
use crate::error::ApiError;
use crate::protocol::openai::handler::metrics_from;
use crate::protocol::openai::schema::{
    FinishReason, FunctionCall, Message, ToolCall, ToolCallDelta, Warning,
};
use crate::protocol::openai::sse::{keep_alive, sse_stream_headers};
use crate::protocol::responses::schema::{
    build_engine_request, collect_request_warnings, validate_unsupported, IncompleteDetails,
    OutputContentPart, OutputItem, OutputTokensDetails, ReasoningContentPart, ResponseErrorDetail,
    ResponseObject, ResponsesRequest, ResponsesToolChoice, ResponsesUsage, TextFormat,
};
use crate::protocol::responses::store::{ResponseStatus, ResponseStore, StoredResponse};
use crate::state::AppState;

/// Not a cryptographic attestation -- LAIATH does not sign its thinking
/// output. Mirrors `protocol::anthropic::handler::UNSIGNED_SIGNATURE`.
const UNSIGNED_SIGNATURE: &str = "laiath-unsigned";

/// `resp_` + 32 lower-hex chars from 16 OS-CSPRNG bytes.
fn new_resp_id() -> Result<String, laiath_model::crypto::RandomError> {
    Ok(format!("resp_{}", laiath_model::crypto::random_hex(16)?))
}

// ---------------------------------------------------------------------------
// Handler entry points
// ---------------------------------------------------------------------------

/// Route entry for `/v1/responses`: a `priority` parse error is HTTP 400
/// `invalid_request_error`; every other body rejection keeps axum's own status.
pub async fn responses_route(
    state: State<AppState>,
    body: Result<Json<ResponsesRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    use axum::extract::rejection::JsonRejection;
    match body {
        Ok(json) => responses(state, json).await,
        Err(JsonRejection::JsonDataError(e))
            if crate::protocol::priority::is_priority_error(&e.body_text()) =>
        {
            ApiError::BadRequest(e.body_text()).into_response()
        }
        Err(rejection) => rejection.into_response(),
    }
}

pub async fn responses(State(state): State<AppState>, Json(mut req): Json<ResponsesRequest>) -> Response {
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };
    if !state.is_ready() {
        return ApiError::not_ready().into_response();
    }

    // Capture the client-supplied model name BEFORE resolution (echoed back).
    let orig_model = req.model.clone();

    match state.resolve_model_unified(&req.model) {
        Some((physical_id, _profile)) => {
            req.model = physical_id;
        }
        None => {
            return ApiError::ModelNotFound(req.model.clone(), engine.model_card.id.clone())
                .into_response();
        }
    }

    if let Err(e) = validate_unsupported(&req) {
        return e.into_response();
    }

    let tools_present = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    if tools_present {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::ToolCalling) {
            return e.into_response();
        }
    }

    let thinking_requested = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .is_some();
    if thinking_requested {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::Thinking) {
            return e.into_response();
        }
    }

    if let Err(e) = validate_grammar_request(&req) {
        return e.into_response();
    }

    // Capture before `req` moves.
    // `tool_choice:"none"` must also suppress tag-based tool extraction from
    // the raw text, exactly like `openai::handler` does -- otherwise
    // tool-tag-looking text is stripped from `output_text` and re-surfaced as
    // a spurious `function_call` item.
    let suppress_tool_extraction = matches!(
        crate::protocol::responses::schema::translate_responses_tool_choice(&req).0,
        Some(crate::protocol::openai::schema::ToolChoice::None)
    );
    let store_enabled = req.store != Some(false);
    let metadata = req.metadata.clone();
    let previous_response_id = req.previous_response_id.clone();
    let streaming = req.stream.unwrap_or(false);
    let warnings = collect_request_warnings(&req);

    let prior = if let Some(pid) = &previous_response_id {
        match state.response_store.context_of(pid) {
            Some(ctx) => Some(ctx),
            None => {
                return ApiError::bad_request(format!(
                    "previous_response_id '{pid}' not found or expired"
                ))
                .into_response();
            }
        }
    } else {
        None
    };

    // Drawn before the job is queued so an RNG failure wastes no engine work.
    let resp_id = match new_resp_id() {
        Ok(id) => id,
        Err(e) => {
            tracing::error!(error = %e, "resp id: OS RNG failed");
            return ApiError::internal("failed to generate response id").into_response();
        }
    };

    let engine_req = build_engine_request(req, prior);
    let effective_messages = engine_req.messages.clone();

    let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
    let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
    let degrade_sink = DegradeSink::new();
    report_request_degrades(&state.metrics, &degrade_sink, &engine.model_card.id, &engine.arch);
    let job = ChatJob {
        engine_request: engine_req,
        tok_tx,
        done: done_tx,
        arrived_at: Instant::now(),
    };
    if engine.job_tx.send(Job::Chat(job)).is_err() {
        state.metrics.record_request_failed();
        return ApiError::engine_dead().into_response();
    }

    let created_at = now_epoch();

    if store_enabled {
        let skeleton = skeleton_response(
            &resp_id,
            created_at,
            &orig_model,
            store_enabled,
            previous_response_id.clone(),
            metadata.clone(),
        );
        let body = serde_json::to_value(&skeleton).unwrap_or_else(|_| json!({}));
        state.response_store.insert(StoredResponse::new(
            resp_id.clone(),
            created_at,
            orig_model.clone(),
            ResponseStatus::InProgress,
            previous_response_id.clone(),
            body,
            effective_messages.clone(),
            Instant::now(),
        ));
    }

    if streaming {
        apply_degrade_header(&degrade_sink, (
            sse_stream_headers(),
            streaming_response(
                state.response_store.clone(),
                resp_id,
                orig_model,
                warnings,
                store_enabled,
                effective_messages,
                metadata,
                previous_response_id,
                created_at,
                tok_rx,
                done_rx,
                state.metrics.clone(),
            ),
        )
            .into_response())
    } else {
        apply_degrade_header(&degrade_sink, non_streaming_response(
            state.response_store.clone(),
            resp_id,
            orig_model,
            warnings,
            store_enabled,
            effective_messages,
            metadata,
            previous_response_id,
            created_at,
            suppress_tool_extraction,
            tok_rx,
            done_rx,
            state.metrics.clone(),
            &engine.arch,
        )
        .await)
    }
}

pub async fn get_response(State(state): State<AppState>, Path(response_id): Path<String>) -> Response {
    match state.response_store.get(&response_id) {
        Some(body) => Json(body).into_response(),
        None => (
            axum::http::StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "type": "invalid_request_error",
                    "code": "response_not_found",
                    "message": format!("response '{response_id}' not found or expired"),
                }
            })),
        )
            .into_response(),
    }
}

/// Shape-check `tool_choice` / `text.format` combinations before the engine
/// gets involved. Mirrors `openai::handler::validate_grammar_request`.
fn validate_grammar_request(req: &ResponsesRequest) -> Result<(), ApiError> {
    let has_json_schema = matches!(
        req.text.as_ref().and_then(|t| t.format.as_ref()),
        Some(TextFormat::JsonSchema { .. })
    );
    let tool_choice_active = matches!(
        req.tool_choice,
        Some(ResponsesToolChoice::Required) | Some(ResponsesToolChoice::Function { .. })
    );
    if has_json_schema && tool_choice_active {
        return Err(ApiError::GrammarConflict);
    }
    if let Some(ResponsesToolChoice::Function { name }) = &req.tool_choice {
        let present = req
            .tools
            .as_ref()
            .map(|tools| tools.iter().any(|t| t.name == *name))
            .unwrap_or(false);
        if !present {
            return Err(ApiError::ToolNotFound(name.clone()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared assembly helpers
// ---------------------------------------------------------------------------

fn skeleton_response(
    id: &str,
    created_at: i64,
    model: &str,
    store_enabled: bool,
    previous_response_id: Option<String>,
    metadata: Option<serde_json::Value>,
) -> ResponseObject {
    ResponseObject {
        id: id.to_string(),
        object: "response",
        created_at,
        status: "in_progress".to_string(),
        model: model.to_string(),
        output: Vec::new(),
        output_text: String::new(),
        usage: ResponsesUsage {
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            output_tokens_details: OutputTokensDetails { reasoning_tokens: 0 },
        },
        laiath_metrics: crate::protocol::openai::schema::LaiathMetrics {
            prefill_ms: 0,
            decode_ms: 0,
            decode_tps: 0.0,
            decode_tps_sys: 0.0,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            server_ttft_ms: 0,
            finish_reason_detail: "in_progress",
            reasoning_tokens: None,
            content_tokens: None,
            actual_prefill_tokens: 0,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            features: None,
            warnings: Vec::new(),
            histograms: None,
        },
        incomplete_details: None,
        error: None,
        store: store_enabled,
        previous_response_id,
        metadata,
    }
}

/// A terminal (`failed`/`cancelled`) body for the paths that have no
/// generated content to report -- capacity rejection and streaming client
/// disconnect. Reuses `skeleton_response` so the stored body stays a full
/// `ResponseObject` (`object`/`created_at`/`model`/`output`/`usage` all
/// present) rather than a bare `{id,status}` stub no SDK can parse.
#[allow(clippy::too_many_arguments)]
fn terminal_stub_response(
    id: &str,
    created_at: i64,
    model: &str,
    store_enabled: bool,
    previous_response_id: Option<String>,
    metadata: Option<serde_json::Value>,
    status: &str,
    finish_reason_detail: &'static str,
    error: Option<ResponseErrorDetail>,
) -> ResponseObject {
    let mut r = skeleton_response(
        id,
        created_at,
        model,
        store_enabled,
        previous_response_id,
        metadata,
    );
    r.status = status.to_string();
    r.laiath_metrics.finish_reason_detail = finish_reason_detail;
    r.error = error;
    r
}

/// Build `output[]` per the non-streaming assembly rules (§3c): a leading
/// `Reasoning` item (only if non-empty), a `Message` item (elided only when
/// both text AND tool_calls are empty -- keeps exactly one item so
/// `output[]` is never zero-length), then one `FunctionCall` item per tool
/// call.
fn build_output_items(reasoning: &str, content: &str, tool_calls: &[ToolCall]) -> Vec<OutputItem> {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(OutputItem::Reasoning {
            id: format!("rs_{}", Uuid::new_v4().simple()),
            summary: Vec::new(),
            content: vec![ReasoningContentPart {
                part_type: "reasoning_text",
                text: reasoning.to_string(),
                signature: UNSIGNED_SIGNATURE,
            }],
        });
    }
    let has_tool_calls = !tool_calls.is_empty();
    if !content.is_empty() || (output.is_empty() && !has_tool_calls) {
        output.push(OutputItem::Message {
            id: format!("msg_{}", Uuid::new_v4().simple()),
            status: "completed",
            role: "assistant",
            content: vec![OutputContentPart::OutputText {
                text: content.to_string(),
                annotations: Vec::new(),
            }],
        });
    }
    for tc in tool_calls {
        output.push(OutputItem::FunctionCall {
            id: format!("fc_{}", Uuid::new_v4().simple()),
            call_id: tc.id.clone(),
            name: tc.function.name.clone(),
            arguments: tc.function.arguments.clone(),
            status: "completed",
        });
    }
    output
}

/// Map `outcome.finish_reason` -> `(status, incomplete_details, error)` per
/// the §3c status table.
fn map_finish_reason(
    fr: FinishReason,
    error_detail: Option<String>,
) -> (String, Option<IncompleteDetails>, Option<ResponseErrorDetail>) {
    match fr {
        FinishReason::Stop | FinishReason::ToolCalls => ("completed".to_string(), None, None),
        FinishReason::Length => (
            "incomplete".to_string(),
            Some(IncompleteDetails { reason: "max_output_tokens".to_string() }),
            None,
        ),
        FinishReason::ContentFilter => (
            "incomplete".to_string(),
            Some(IncompleteDetails { reason: "content_filter".to_string() }),
            None,
        ),
        FinishReason::Cancelled => ("cancelled".to_string(), None, None),
        FinishReason::Error | FinishReason::InvalidRequest => (
            "failed".to_string(),
            None,
            Some(ResponseErrorDetail {
                code: fr.as_detail().to_string(),
                message: error_detail.unwrap_or_else(|| "request failed".to_string()),
            }),
        ),
        FinishReason::CapacityExhausted => (
            "failed".to_string(),
            None,
            Some(ResponseErrorDetail {
                code: "capacity_exhausted".to_string(),
                message: match error_detail {
                    Some(d) => format!("server could not serve the request: {d}"),
                    None => "server at capacity: KV/GDN pool exhausted, retry shortly".to_string(),
                },
            }),
        ),
    }
}

fn store_status_from_wire(status: &str) -> ResponseStatus {
    match status {
        "completed" => ResponseStatus::Completed,
        "incomplete" => ResponseStatus::Incomplete,
        "cancelled" => ResponseStatus::Cancelled,
        _ => ResponseStatus::Failed,
    }
}

fn assistant_context_message(content: &str, tool_calls: &[ToolCall]) -> Message {
    Message {
        role: "assistant".to_string(),
        content: Some(content.to_string()),
        content_parts: None,
        tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls.to_vec()) },
        tool_call_id: None,
        name: None,
        reasoning_content: None,
    }
}

fn now_epoch() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn non_streaming_response(
    store: Arc<ResponseStore>,
    resp_id: String,
    orig_model: String,
    warnings: Vec<Warning>,
    store_enabled: bool,
    effective_messages: Vec<Message>,
    metadata: Option<serde_json::Value>,
    previous_response_id: Option<String>,
    created_at: i64,
    suppress_tool_extraction: bool,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
    metrics: Arc<crate::metrics::ServerMetrics>,
    arch: &str,
) -> Response {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut full_output = String::new();
    let mut tool_call_deltas: Vec<ToolCallDelta> = Vec::new();

    while let Some(ev) = tok_rx.recv().await {
        match ev {
            TokenEvent::Content(s) => {
                content.push_str(&s);
                full_output.push_str(&s);
            }
            TokenEvent::ContentLogprob { text, .. } => {
                content.push_str(&text);
                full_output.push_str(&text);
            }
            TokenEvent::Reasoning(s) => {
                reasoning.push_str(&s);
                full_output.push_str(&s);
            }
            TokenEvent::ToolCall(delta) => tool_call_deltas.push(delta),
            TokenEvent::PrefillDone { .. } => {}
        }
    }

    let outcome = match done_rx.await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            metrics.record_request_failed();
            return e.into_response();
        }
        Err(_) => {
            metrics.record_request_failed();
            return ApiError::engine_dead().into_response();
        }
    };

    if matches!(outcome.finish_reason, FinishReason::CapacityExhausted) {
        if store_enabled {
            // Must be a full `ResponseObject`-shaped body: a later
            // `GET /v1/responses/{id}` has to deserialize in any Responses SDK.
            let (_, _, error) = map_finish_reason(FinishReason::CapacityExhausted, outcome.error_detail.clone());
            let failed = terminal_stub_response(
                &resp_id,
                created_at,
                &orig_model,
                store_enabled,
                previous_response_id,
                metadata,
                "failed",
                "capacity_exhausted",
                error,
            );
            let body = serde_json::to_value(&failed).unwrap_or_else(|_| json!({}));
            store.finish(&resp_id, ResponseStatus::Failed, body, effective_messages);
        }
        return match outcome.error_detail.clone() {
            Some(d) => ApiError::CapacityFailed(d),
            None => ApiError::overloaded(),
        }
        .into_response();
    }

    use crate::tool_support::extract_tool_calls_for;
    let (tool_calls_vec, stripped_content) = if suppress_tool_extraction {
        (Vec::new(), full_output.clone())
    } else {
        extract_tool_calls_for(arch, &full_output)
    };
    let tool_calls_opt = if tool_calls_vec.is_empty() { None } else { Some(tool_calls_vec) };
    let final_content = if tool_calls_opt.is_some() { stripped_content } else { content };
    let final_tool_calls: Vec<ToolCall> = if let Some(extracted) = tool_calls_opt {
        extracted
    } else if !tool_call_deltas.is_empty() {
        tool_call_deltas
            .into_iter()
            .filter_map(|d| {
                let f = d.function?;
                Some(ToolCall {
                    id: d.id.unwrap_or_default(),
                    r#type: d.r#type.unwrap_or_else(|| "function".to_string()),
                    function: FunctionCall {
                        name: f.name.unwrap_or_default(),
                        arguments: f.arguments.unwrap_or_default(),
                    },
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    let output = build_output_items(&reasoning, &final_content, &final_tool_calls);
    let output_text = final_content.clone();

    let mut metrics = metrics_from(&outcome);
    metrics.warnings = warnings;
    let usage = ResponsesUsage {
        input_tokens: outcome.prompt_tokens,
        output_tokens: outcome.content_tokens + outcome.reasoning_tokens,
        total_tokens: outcome.prompt_tokens + outcome.content_tokens + outcome.reasoning_tokens,
        output_tokens_details: OutputTokensDetails { reasoning_tokens: outcome.reasoning_tokens },
    };
    let (status, incomplete_details, error) =
        map_finish_reason(outcome.finish_reason, outcome.error_detail.clone());

    let response = ResponseObject {
        id: resp_id.clone(),
        object: "response",
        created_at,
        status: status.clone(),
        model: orig_model,
        output,
        output_text,
        usage,
        laiath_metrics: metrics,
        incomplete_details,
        error,
        store: store_enabled,
        previous_response_id,
        metadata,
    };

    if store_enabled {
        let body_value = serde_json::to_value(&response).unwrap_or_else(|_| json!({}));
        let mut ctx = effective_messages;
        ctx.push(assistant_context_message(&final_content, &final_tool_calls));
        store.finish(&resp_id, store_status_from_wire(&status), body_value, ctx);
    }

    Json(response).into_response()
}

// ---------------------------------------------------------------------------
// Streaming path
// ---------------------------------------------------------------------------

struct FinishGuard {
    store: Arc<ResponseStore>,
    id: String,
    enabled: bool,
    finished: bool,
    context: Vec<Message>,
    /// Pre-serialized full `ResponseObject` with `status:"cancelled"` --
    /// built up-front because `drop` can't be async/fallible and a later
    /// `GET /v1/responses/{id}` must still return an SDK-parseable body.
    cancelled_body: serde_json::Value,
}

impl Drop for FinishGuard {
    fn drop(&mut self) {
        if !self.enabled || self.finished {
            return;
        }
        self.finished = true;
        self.store.finish(
            &self.id,
            ResponseStatus::Cancelled,
            std::mem::take(&mut self.cancelled_body),
            std::mem::take(&mut self.context),
        );
    }
}

struct StreamToolAccum {
    item_idx: u32,
    id: String,
    call_id: String,
    name: String,
    arguments: String,
    /// The call's first delta carried no arguments: they arrive as fragments
    /// (a streamed Qwen / MiniCPM5 call) and are JSON only once the call closed.
    fragmented: bool,
}

#[allow(clippy::too_many_arguments)]
fn streaming_response(
    store: Arc<ResponseStore>,
    resp_id: String,
    orig_model: String,
    warnings: Vec<Warning>,
    store_enabled: bool,
    effective_messages: Vec<Message>,
    metadata: Option<serde_json::Value>,
    previous_response_id: Option<String>,
    created_at: i64,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
    metrics: Arc<crate::metrics::ServerMetrics>,
) -> Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, Infallible>> + Send + 'static>
{
    use crate::protocol::responses::sse as rsse;

    let s = stream! {
        let mut seq: u64 = 0;
        let skeleton = skeleton_response(
            &resp_id, created_at, &orig_model, store_enabled,
            previous_response_id.clone(), metadata.clone(),
        );

        let cancelled_body = serde_json::to_value(terminal_stub_response(
            &resp_id, created_at, &orig_model, store_enabled,
            previous_response_id.clone(), metadata.clone(),
            "cancelled", "cancelled", None,
        ))
        .unwrap_or_else(|_| json!({}));

        let mut guard = FinishGuard {
            store: store.clone(),
            id: resp_id.clone(),
            enabled: store_enabled,
            finished: false,
            context: effective_messages.clone(),
            cancelled_body,
        };

        yield Ok(rsse::response_created(seq, &skeleton)); seq += 1;
        yield Ok(rsse::response_in_progress(seq, &skeleton)); seq += 1;

        let mut next_item_idx: u32 = 0;
        let mut reasoning_open: Option<(u32, String)> = None; // (item_idx, id)
        let mut reasoning_text = String::new();
        let mut message_open: Option<(u32, String)> = None; // (item_idx, id)
        let mut message_text = String::new();
        let mut tool_calls: std::collections::BTreeMap<u32, StreamToolAccum> = std::collections::BTreeMap::new();
        let mut tool_order: Vec<u32> = Vec::new();
        // Every item emitted as `response.output_item.done`, keyed by its
        // streamed item index. The terminal payload's `output[]` is rebuilt
        // from THESE -- re-minting fresh ids via `build_output_items` would
        // hand the client two disjoint id sets for the same items.
        let mut done_items: Vec<(u32, OutputItem)> = Vec::new();

        loop {
            let next = tok_rx.recv().await.map(|ev| match ev {
                TokenEvent::ContentLogprob { text, .. } => TokenEvent::Content(text),
                other => other,
            });
            match next {
                Some(TokenEvent::PrefillDone { .. }) => { continue; }
                Some(TokenEvent::Reasoning(text)) => {
                    if reasoning_open.is_none() {
                        let idx = next_item_idx; next_item_idx += 1;
                        let id = format!("rs_{}", Uuid::new_v4().simple());
                        let item = OutputItem::Reasoning { id: id.clone(), summary: Vec::new(), content: Vec::new() };
                        yield Ok(rsse::response_output_item_added(seq, idx, &item)); seq += 1;
                        reasoning_open = Some((idx, id));
                    }
                    let (idx, _) = reasoning_open.clone().unwrap();
                    reasoning_text.push_str(&text);
                    yield Ok(rsse::response_reasoning_text_delta(seq, idx, 0, &text)); seq += 1;
                }
                Some(TokenEvent::Content(text)) => {
                    if let Some((idx, id)) = reasoning_open.take() {
                        yield Ok(rsse::response_reasoning_text_done(seq, idx, 0, &reasoning_text)); seq += 1;
                        let closed = OutputItem::Reasoning {
                            id: id.clone(), summary: Vec::new(),
                            content: vec![ReasoningContentPart { part_type: "reasoning_text", text: reasoning_text.clone(), signature: UNSIGNED_SIGNATURE }],
                        };
                        yield Ok(rsse::response_output_item_done(seq, idx, &closed)); seq += 1;
                        done_items.push((idx, closed));
                    }
                    if message_open.is_none() {
                        let idx = next_item_idx; next_item_idx += 1;
                        let id = format!("msg_{}", Uuid::new_v4().simple());
                        let item = OutputItem::Message { id: id.clone(), status: "in_progress", role: "assistant", content: Vec::new() };
                        yield Ok(rsse::response_output_item_added(seq, idx, &item)); seq += 1;
                        yield Ok(rsse::response_content_part_added(seq, idx, 0)); seq += 1;
                        message_open = Some((idx, id));
                    }
                    let (idx, _) = message_open.clone().unwrap();
                    message_text.push_str(&text);
                    yield Ok(rsse::response_output_text_delta(seq, idx, 0, &text)); seq += 1;
                }
                Some(TokenEvent::ToolCall(delta)) => {
                    // Close any open reasoning/message block before opening tool calls.
                    if let Some((idx, id)) = reasoning_open.take() {
                        yield Ok(rsse::response_reasoning_text_done(seq, idx, 0, &reasoning_text)); seq += 1;
                        let closed = OutputItem::Reasoning {
                            id, summary: Vec::new(),
                            content: vec![ReasoningContentPart { part_type: "reasoning_text", text: reasoning_text.clone(), signature: UNSIGNED_SIGNATURE }],
                        };
                        yield Ok(rsse::response_output_item_done(seq, idx, &closed)); seq += 1;
                        done_items.push((idx, closed));
                    }
                    if let Some((idx, id)) = message_open.take() {
                        yield Ok(rsse::response_output_text_done(seq, idx, 0, &message_text)); seq += 1;
                        yield Ok(rsse::response_content_part_done(seq, idx, 0)); seq += 1;
                        let closed = OutputItem::Message {
                            id, status: "completed", role: "assistant",
                            content: vec![OutputContentPart::OutputText { text: message_text.clone(), annotations: Vec::new() }],
                        };
                        yield Ok(rsse::response_output_item_done(seq, idx, &closed)); seq += 1;
                        done_items.push((idx, closed));
                    }

                    let engine_idx = delta.index;
                    if !tool_calls.contains_key(&engine_idx) {
                        let idx = next_item_idx; next_item_idx += 1;
                        let id = format!("fc_{}", Uuid::new_v4().simple());
                        let call_id = delta.id.clone().unwrap_or_default();
                        let name = delta.function.as_ref().and_then(|f| f.name.clone()).unwrap_or_default();
                        let item = OutputItem::FunctionCall {
                            id: id.clone(), call_id: call_id.clone(), name: name.clone(),
                            arguments: String::new(), status: "in_progress",
                        };
                        yield Ok(rsse::response_output_item_added(seq, idx, &item)); seq += 1;
                        tool_order.push(engine_idx);
                        let fragmented = delta.function.as_ref().is_none_or(|f| f.arguments.as_deref().unwrap_or("").is_empty());
                        tool_calls.insert(engine_idx, StreamToolAccum { item_idx: idx, id, call_id, name, arguments: String::new(), fragmented });
                    } else if let Some(acc) = tool_calls.get_mut(&engine_idx) {
                        if let Some(name) = delta.function.as_ref().and_then(|f| f.name.clone()) {
                            acc.name = name;
                        }
                    }
                    if let Some(func) = delta.function.as_ref() {
                        if let Some(args) = func.arguments.as_deref() {
                            if !args.is_empty() {
                                let acc = tool_calls.get_mut(&engine_idx).unwrap();
                                acc.arguments.push_str(args);
                                yield Ok(rsse::response_function_call_arguments_delta(seq, acc.item_idx, args)); seq += 1;
                            }
                        }
                    }
                }
                // Normalized away above (ContentLogprob -> Content); kept for
                // match exhaustiveness over the non-exhaustive TokenEvent enum.
                Some(TokenEvent::ContentLogprob { .. }) => {}
                None => break,
            }
        }

        // Close any block still open after the token stream ends.
        if let Some((idx, id)) = reasoning_open.take() {
            yield Ok(rsse::response_reasoning_text_done(seq, idx, 0, &reasoning_text)); seq += 1;
            let closed = OutputItem::Reasoning {
                id, summary: Vec::new(),
                content: vec![ReasoningContentPart { part_type: "reasoning_text", text: reasoning_text.clone(), signature: UNSIGNED_SIGNATURE }],
            };
            yield Ok(rsse::response_output_item_done(seq, idx, &closed)); seq += 1;
            done_items.push((idx, closed));
        }
        if let Some((idx, id)) = message_open.take() {
            yield Ok(rsse::response_output_text_done(seq, idx, 0, &message_text)); seq += 1;
            yield Ok(rsse::response_content_part_done(seq, idx, 0)); seq += 1;
            let closed = OutputItem::Message {
                id, status: "completed", role: "assistant",
                content: vec![OutputContentPart::OutputText { text: message_text.clone(), annotations: Vec::new() }],
            };
            yield Ok(rsse::response_output_item_done(seq, idx, &closed)); seq += 1;
            done_items.push((idx, closed));
        }
        // A fragmented call cut before its close tag (end of generation mid call) has arguments that
        // are not JSON: it closes as `incomplete` and stays out of the stored context.
        let call_complete = |acc: &StreamToolAccum| {
            !acc.fragmented || serde_json::from_str::<serde_json::Value>(&acc.arguments).is_ok()
        };
        for engine_idx in &tool_order {
            if let Some(acc) = tool_calls.get(engine_idx) {
                yield Ok(rsse::response_function_call_arguments_done(seq, acc.item_idx, &acc.arguments)); seq += 1;
                let closed = OutputItem::FunctionCall {
                    id: acc.id.clone(), call_id: acc.call_id.clone(), name: acc.name.clone(),
                    arguments: acc.arguments.clone(),
                    status: if call_complete(acc) { "completed" } else { "incomplete" },
                };
                yield Ok(rsse::response_output_item_done(seq, acc.item_idx, &closed)); seq += 1;
                done_items.push((acc.item_idx, closed));
            }
        }

        let final_tool_calls: Vec<ToolCall> = tool_order.iter().filter_map(|i| {
            tool_calls.get(i).filter(|&acc| call_complete(acc)).map(|acc| ToolCall {
                id: acc.call_id.clone(),
                r#type: "function".to_string(),
                function: FunctionCall { name: acc.name.clone(), arguments: acc.arguments.clone() },
            })
        }).collect();

        // Terminal `output[]` == the streamed items, same ids, same order.
        // Only when NOTHING was streamed do we fall back to a freshly minted
        // item (`build_output_items`' never-empty guarantee); there are no
        // streamed ids to contradict in that case.
        let streamed_output: Vec<OutputItem> = if done_items.is_empty() {
            build_output_items(&reasoning_text, &message_text, &final_tool_calls)
        } else {
            done_items.sort_by_key(|(idx, _)| *idx);
            done_items.into_iter().map(|(_, item)| item).collect()
        };

        match done_rx.await {
            Ok(Ok(outcome)) => {
                let output = streamed_output;
                let output_text = message_text.clone();
                let mut metrics = metrics_from(&outcome);
                metrics.warnings = warnings.clone();
                let usage = ResponsesUsage {
                    input_tokens: outcome.prompt_tokens,
                    output_tokens: outcome.content_tokens + outcome.reasoning_tokens,
                    total_tokens: outcome.prompt_tokens + outcome.content_tokens + outcome.reasoning_tokens,
                    output_tokens_details: OutputTokensDetails { reasoning_tokens: outcome.reasoning_tokens },
                };
                let (status, incomplete_details, error) =
                    map_finish_reason(outcome.finish_reason, outcome.error_detail.clone());
                let response = ResponseObject {
                    id: resp_id.clone(), object: "response", created_at,
                    status: status.clone(), model: orig_model.clone(), output, output_text,
                    usage, laiath_metrics: metrics, incomplete_details, error,
                    store: store_enabled, previous_response_id: previous_response_id.clone(),
                    metadata: metadata.clone(),
                };
                if store_enabled {
                    let body_value = serde_json::to_value(&response).unwrap_or_else(|_| json!({}));
                    let mut ctx = effective_messages.clone();
                    ctx.push(assistant_context_message(&message_text, &final_tool_calls));
                    store.finish(&resp_id, store_status_from_wire(&status), body_value, ctx);
                }
                guard.finished = true;
                match status.as_str() {
                    "completed" => yield Ok(rsse::response_completed(seq, &response)),
                    "incomplete" => yield Ok(rsse::response_incomplete(seq, &response)),
                    _ => yield Ok(rsse::response_failed(seq, &response)),
                }
            }
            Ok(Err(e)) => {
                metrics.record_request_failed();
                let response = build_failed_response(
                    &resp_id, created_at, &orig_model, store_enabled,
                    previous_response_id.clone(), metadata.clone(),
                    streamed_output, &message_text,
                    "server_internal_error", &e.to_string(), &warnings,
                );
                if store_enabled {
                    let body_value = serde_json::to_value(&response).unwrap_or_else(|_| json!({}));
                    let mut ctx = effective_messages.clone();
                    ctx.push(assistant_context_message(&message_text, &final_tool_calls));
                    store.finish(&resp_id, ResponseStatus::Failed, body_value, ctx);
                }
                guard.finished = true;
                yield Ok(rsse::response_failed(seq, &response));
            }
            Err(_) => {
                metrics.record_request_failed();
                let response = build_failed_response(
                    &resp_id, created_at, &orig_model, store_enabled,
                    previous_response_id.clone(), metadata.clone(),
                    streamed_output, &message_text,
                    "server_internal_error", "engine dropped the response mid-stream", &warnings,
                );
                if store_enabled {
                    let body_value = serde_json::to_value(&response).unwrap_or_else(|_| json!({}));
                    let mut ctx = effective_messages.clone();
                    ctx.push(assistant_context_message(&message_text, &final_tool_calls));
                    store.finish(&resp_id, ResponseStatus::Failed, body_value, ctx);
                }
                guard.finished = true;
                yield Ok(rsse::response_failed(seq, &response));
            }
        }
    };
    Sse::new(s).keep_alive(keep_alive())
}

#[allow(clippy::too_many_arguments)]
fn build_failed_response(
    id: &str,
    created_at: i64,
    model: &str,
    store_enabled: bool,
    previous_response_id: Option<String>,
    metadata: Option<serde_json::Value>,
    // Already-assembled items carrying the ids emitted during streaming --
    // never re-minted here (see `streamed_output`).
    output: Vec<OutputItem>,
    message_text: &str,
    error_code: &str,
    error_message: &str,
    warnings: &[Warning],
) -> ResponseObject {
    ResponseObject {
        id: id.to_string(),
        object: "response",
        created_at,
        status: "failed".to_string(),
        model: model.to_string(),
        output,
        output_text: message_text.to_string(),
        usage: ResponsesUsage {
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            output_tokens_details: OutputTokensDetails { reasoning_tokens: 0 },
        },
        laiath_metrics: crate::protocol::openai::schema::LaiathMetrics {
            prefill_ms: 0,
            decode_ms: 0,
            decode_tps: 0.0,
            decode_tps_sys: 0.0,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            server_ttft_ms: 0,
            finish_reason_detail: "server_internal_error",
            reasoning_tokens: None,
            content_tokens: None,
            actual_prefill_tokens: 0,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            features: None,
            warnings: warnings.to_vec(),
            histograms: None,
        },
        incomplete_details: None,
        error: Some(ResponseErrorDetail {
            code: error_code.to_string(),
            message: error_message.to_string(),
        }),
        store: store_enabled,
        previous_response_id,
        metadata,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::openai::schema::FunctionCallDelta;
    use crate::protocol::responses::schema::{ResponsesInput, ResponsesRequest};

    #[test]
    fn resp_id_is_resp_prefix_plus_32_lower_hex() {
        let a = new_resp_id().unwrap();
        let b = new_resp_id().unwrap();
        assert_eq!(a.len(), 37);
        assert!(a.starts_with("resp_"));
        assert!(a[5..].bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        assert_ne!(a, b);
    }

    fn test_store() -> Arc<ResponseStore> {
        Arc::new(ResponseStore::new())
    }

    /// Fresh no-op `ServerMetrics` for tests that only exercise the wire
    /// assembly logic and don't assert on metrics counters.
    fn test_metrics() -> Arc<crate::metrics::ServerMetrics> {
        Arc::new(crate::metrics::ServerMetrics::new(None))
    }

    fn outcome(finish_reason: FinishReason, prompt_tokens: u32, content_tokens: u32) -> Outcome {
        Outcome {
            prompt_tokens,
            completion_tokens: content_tokens,
            reasoning_tokens: 0,
            content_tokens,
            prefill_ms: 1,
            decode_ms: 1,
            server_ttft_ms: 1,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            finish_reason,
            actual_prefill_tokens: prompt_tokens,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            histograms: None,
            features: crate::engine::FeatureTrace::default(),
            error_detail: None,
            session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    async fn drain_sse(
        sse: Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, Infallible>> + Send + 'static>,
    ) -> (Vec<String>, Vec<String>) {
        let resp = sse.into_response();
        let body = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let mut event_names = Vec::new();
        let mut data_lines = Vec::new();
        for line in text.lines() {
            if let Some(name) = line.strip_prefix("event: ") {
                event_names.push(name.to_string());
            } else if let Some(data) = line.strip_prefix("data: ") {
                data_lines.push(data.to_string());
            }
        }
        (event_names, data_lines)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_text_only_event_sequence_and_completed_payload() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: 5 }).unwrap();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            store, "resp_1".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;

        assert_eq!(
            event_names,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        assert!(!data_lines.iter().any(|l| l == "[DONE]"), "no [DONE] sentinel expected");

        let seqs: Vec<u64> = data_lines
            .iter()
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                v.get("sequence_number").unwrap().as_u64().unwrap()
            })
            .collect();
        let expected: Vec<u64> = (0..seqs.len() as u64).collect();
        assert_eq!(seqs, expected, "sequence_number must be strictly increasing with no gaps");

        let last: serde_json::Value = serde_json::from_str(data_lines.last().unwrap()).unwrap();
        let response = last.get("response").unwrap();
        assert_eq!(response.get("status").unwrap(), "completed");
        assert_eq!(response.get("output_text").unwrap(), "hello");
        assert_eq!(response.pointer("/usage/input_tokens").unwrap(), 5);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_one_tool_call() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx
            .try_send(TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: Some("call_abc".to_string()),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some("f".to_string()),
                    arguments: Some("{\"x\":".to_string()),
                }),
            }))
            .unwrap();
        tok_tx
            .try_send(TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: None,
                r#type: None,
                function: Some(FunctionCallDelta { name: None, arguments: Some("1}".to_string()) }),
            }))
            .unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::ToolCalls, 3, 1))).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            store, "resp_2".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;

        let added_idx = event_names.iter().position(|n| n == "response.output_item.added").unwrap();
        let added: serde_json::Value = serde_json::from_str(&data_lines[added_idx]).unwrap();
        assert_eq!(added.pointer("/item/type").unwrap(), "function_call");
        assert_eq!(added.pointer("/item/call_id").unwrap(), "call_abc");

        let delta_count = event_names.iter().filter(|n| *n == "response.function_call_arguments.delta").count();
        assert_eq!(delta_count, 2);

        let done_idx = event_names.iter().position(|n| n == "response.function_call_arguments.done").unwrap();
        let done: serde_json::Value = serde_json::from_str(&data_lines[done_idx]).unwrap();
        assert_eq!(done.get("arguments").unwrap(), "{\"x\":1}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_cut_fragmented_call_is_incomplete_and_not_stored() {
        // RTR-11 (a): a streamed call whose name went out with empty arguments and whose fragments
        // stop before the close tag (end of generation mid call) closes `incomplete` and is left
        // out of the stored context; a closed fragmented call next to it stays `completed`.
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        let delta = |index: u32, id: Option<&str>, name: Option<&str>, args: &str| {
            TokenEvent::ToolCall(ToolCallDelta {
                index,
                id: id.map(str::to_string),
                r#type: id.map(|_| "function".to_string()),
                function: Some(FunctionCallDelta { name: name.map(str::to_string), arguments: Some(args.to_string()) }),
            })
        };
        tok_tx.try_send(delta(0, Some("call_ok"), Some("f"), "")).unwrap();
        tok_tx.try_send(delta(0, None, None, "{\"s\":\"ok\"}")).unwrap();
        tok_tx.try_send(delta(1, Some("call_cut"), Some("f"), "")).unwrap();
        tok_tx.try_send(delta(1, None, None, "{\"s\":\"ab")).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 3, 4))).is_ok(), "send failed: receiver dropped");

        store.insert(StoredResponse::new(
            "resp_cut".to_string(), 0, "local".to_string(), ResponseStatus::InProgress, None,
            json!({"id": "resp_cut", "status": "in_progress"}), Vec::new(), Instant::now(),
        ));
        let sse = streaming_response(
            store.clone(), "resp_cut".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;

        let mut status_by_call = std::collections::BTreeMap::new();
        for (name, data) in event_names.iter().zip(&data_lines) {
            if name != "response.output_item.done" {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(data).unwrap();
            if v.pointer("/item/type").and_then(|t| t.as_str()) == Some("function_call") {
                let call_id = v.pointer("/item/call_id").unwrap().as_str().unwrap().to_string();
                status_by_call.insert(call_id, v.pointer("/item/status").unwrap().as_str().unwrap().to_string());
            }
        }
        assert_eq!(status_by_call.get("call_ok").map(String::as_str), Some("completed"));
        assert_eq!(status_by_call.get("call_cut").map(String::as_str), Some("incomplete"));

        let ctx = store.context_of("resp_cut").unwrap();
        let calls = ctx.last().unwrap().tool_calls.clone().unwrap_or_default();
        let ids: Vec<&str> = calls.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(ids, vec!["call_ok"], "the cut call is not stored in the context");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_terminal_error_mid_stream() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hi".to_string())).unwrap();
        drop(tok_tx);
        drop(done_tx); // engine dropped the oneshot -> Err(_) arm

        let sse = streaming_response(
            store, "resp_3".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, _data_lines) = drain_sse(sse).await;

        assert_eq!(event_names.last().map(|s| s.as_str()), Some("response.failed"));
        assert!(!event_names.contains(&"response.completed".to_string()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_text_only() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response(
            store, "resp_4".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(v.get("object").unwrap(), "response");
        assert_eq!(v.get("status").unwrap(), "completed");
        assert_eq!(v.pointer("/output/0/type").unwrap(), "message");
        assert_eq!(v.pointer("/output/0/content/0/type").unwrap(), "output_text");
        assert!(v.get("laiath_metrics").is_some());
        assert!(v.get("usage").is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_reasoning_item_carries_unsigned_signature() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Reasoning("thinking it over".to_string())).unwrap();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response(
            store, "resp_r1".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(v.pointer("/output/0/type").unwrap(), "reasoning");
        assert_eq!(
            v.pointer("/output/0/content/0/signature").unwrap(),
            "laiath-unsigned",
            "reasoning item must carry the honesty marker: {v}"
        );
        assert_eq!(v.pointer("/output/1/type").unwrap(), "message");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_reasoning_item_carries_unsigned_signature() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Reasoning("thinking it over".to_string())).unwrap();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            store, "resp_r2".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;
        let idx = event_names
            .iter()
            .position(|n| *n == "response.completed")
            .expect("no response.completed event found in stream");
        let payload: serde_json::Value = serde_json::from_str(&data_lines[idx]).unwrap();
        assert_eq!(
            payload.pointer("/response/output/0/content/0/signature").unwrap(),
            "laiath-unsigned",
            "streamed reasoning item must carry the honesty marker in the terminal payload: {payload}"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_incomplete_length() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("partial".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Length, 5, 1))).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response(
            store, "resp_5".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(v.get("status").unwrap(), "incomplete");
        assert_eq!(v.pointer("/incomplete_details/reason").unwrap(), "max_output_tokens");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_store_holds_completed_entry_with_assistant_context() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let prior_messages = vec![Message {
            role: "user".to_string(), content: Some("hi".to_string()), content_parts: None,
            tool_calls: None, tool_call_id: None, name: None,
            reasoning_content: None,
        }];
        store.insert(StoredResponse::new(
            "resp_6".to_string(), 0, "local".to_string(), ResponseStatus::InProgress, None,
            json!({"id": "resp_6", "status": "in_progress"}), prior_messages.clone(), Instant::now(),
        ));
        let resp = non_streaming_response(
            store.clone(), "resp_6".to_string(), "local".to_string(), Vec::new(), true,
            prior_messages, None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();

        let stored_body = store.get("resp_6").unwrap();
        assert_eq!(stored_body.get("id").unwrap(), v.get("id").unwrap());
        let ctx = store.context_of("resp_6").unwrap();
        assert_eq!(ctx.last().unwrap().role, "assistant");
        assert_eq!(ctx.last().unwrap().content.as_deref(), Some("hello"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_store_false_leaves_store_empty() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response(
            store.clone(), "resp_7".to_string(), "local".to_string(), Vec::new(), false,
            Vec::new(), None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(v.get("store").unwrap(), false);
        assert!(store.get("resp_7").is_none());
    }

    fn test_app_state(response_store: Arc<ResponseStore>) -> AppState {
        use crate::protocol::openai::schema::ModelCard;
        let (tx, _rx) = std::sync::mpsc::channel::<Job>();
        let handles = crate::state::EngineHandles {
            job_tx: tx,
            model_card: Arc::new(ModelCard { id: "local".to_string(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35moe".to_string(),
            engine_metrics: Arc::new(crate::engine_metrics::EngineMetrics::new()),
        };
        let slot: Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Arc::new(std::sync::OnceLock::new());
        let _ = slot.set(handles);
        AppState {
            engine: slot,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(std::collections::HashMap::new()),
            virtual_profiles: Arc::new(std::collections::HashMap::new()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store,
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_previous_response_id_missing_returns_400() {
        let state = test_app_state(test_store());
        let req = ResponsesRequest {
            model: "local".to_string(),
            input: ResponsesInput::Text("hi".to_string()),
            instructions: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            stream: None,
            text: None,
            reasoning: None,
            metadata: None,
            store: None,
            previous_response_id: Some("resp_missing".to_string()),
            conversation: None,
            background: None,
            include: None,
            priority: None,
        };
        let resp = responses(State(state), Json(req)).await;
        assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_store_lifecycle_body_matches_completed_payload() {
        let store = test_store();
        let resp_id = "resp_9".to_string();
        store.insert(StoredResponse::new(
            resp_id.clone(), 0, "local".to_string(), ResponseStatus::InProgress, None,
            json!({"id": resp_id, "status": "in_progress"}), Vec::new(), Instant::now(),
        ));
        assert_eq!(store.get(&resp_id).unwrap().get("status").unwrap(), "in_progress");

        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hi".to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 1, 1))).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            store.clone(), resp_id.clone(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;
        assert_eq!(event_names.last().map(|s| s.as_str()), Some("response.completed"));
        let last: serde_json::Value = serde_json::from_str(data_lines.last().unwrap()).unwrap();
        let completed_response = last.get("response").unwrap().clone();

        let stored_body = store.get(&resp_id).unwrap();
        assert_eq!(stored_body, completed_response);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_drop_guard_flips_to_cancelled() {
        let store = test_store();
        let resp_id = "resp_drop".to_string();
        store.insert(StoredResponse::new(
            resp_id.clone(), 0, "local".to_string(), ResponseStatus::InProgress, None,
            json!({"id": resp_id, "status": "in_progress"}), Vec::new(), Instant::now(),
        ));

        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (_done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();

        let sse = streaming_response(
            store.clone(), resp_id.clone(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let resp = sse.into_response();
        use futures_util::StreamExt;
        let mut body_stream = Box::pin(resp.into_body().into_data_stream());
        let _first = body_stream.next().await; // polls once, constructs the FinishGuard
        drop(body_stream);
        drop(tok_tx);

        let stored_body = store.get(&resp_id).unwrap();
        assert_eq!(stored_body.get("status").unwrap(), "cancelled");
        assert_well_formed_response_shape(&stored_body);
        assert_eq!(stored_body.get("model").unwrap(), "local");
    }

    /// A stored body must stay a full `ResponseObject` -- a bare
    /// `{id,status}` stub is unparseable by any Responses SDK.
    fn assert_well_formed_response_shape(v: &serde_json::Value) {
        for key in ["id", "object", "created_at", "model", "output", "output_text", "usage"] {
            assert!(v.get(key).is_some(), "stored body missing `{key}`: {v}");
        }
        assert_eq!(v.get("object").unwrap(), "response");
        assert!(v.get("output").unwrap().is_array());
        assert!(v.pointer("/usage/total_tokens").is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_capacity_exhausted_stores_well_formed_failed_response() {
        let store = test_store();
        let resp_id = "resp_cap".to_string();
        store.insert(StoredResponse::new(
            resp_id.clone(), 7, "local".to_string(), ResponseStatus::InProgress, None,
            json!({"id": resp_id, "status": "in_progress"}), Vec::new(), Instant::now(),
        ));

        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::CapacityExhausted, 0, 0))).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response(
            store.clone(), resp_id.clone(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 7, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);

        // What `GET /v1/responses/{id}` would return.
        let stored_body = store.get(&resp_id).unwrap();
        assert_well_formed_response_shape(&stored_body);
        assert_eq!(stored_body.get("status").unwrap(), "failed");
        assert_eq!(stored_body.get("created_at").unwrap(), 7);
        assert_eq!(stored_body.pointer("/error/code").unwrap(), "capacity_exhausted");

        // A failed entry is not continuable (D4).
        assert!(store.context_of(&resp_id).is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_item_ids_match_terminal_output_ids() {
        let store = test_store();
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Reasoning("think".to_string())).unwrap();
        tok_tx.try_send(TokenEvent::Content("hello".to_string())).unwrap();
        tok_tx
            .try_send(TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: Some("call_abc".to_string()),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some("f".to_string()),
                    arguments: Some("{}".to_string()),
                }),
            }))
            .unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::ToolCalls, 5, 2))).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            store, "resp_ids".to_string(), "local".to_string(), Vec::new(), true,
            Vec::new(), None, None, 0, tok_rx, done_rx, test_metrics(),
        );
        let (event_names, data_lines) = drain_sse(sse).await;

        let streamed_ids: Vec<String> = event_names
            .iter()
            .zip(data_lines.iter())
            .filter(|(n, _)| n.as_str() == "response.output_item.added")
            .map(|(_, d)| {
                let v: serde_json::Value = serde_json::from_str(d).unwrap();
                v.pointer("/item/id").unwrap().as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(streamed_ids.len(), 3, "reasoning + message + function_call");

        let last: serde_json::Value = serde_json::from_str(data_lines.last().unwrap()).unwrap();
        let terminal_ids: Vec<String> = last
            .pointer("/response/output")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|it| it.get("id").unwrap().as_str().unwrap().to_string())
            .collect();

        assert_eq!(
            terminal_ids, streamed_ids,
            "terminal output[] ids must be the SAME ids (same order) already streamed"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_streaming_tool_choice_none_suppresses_tool_extraction() {
        let raw = "<tool_call><function=f><parameter=x>1</parameter></function></tool_call>";

        // suppress = false (default): the tag is extracted into a function_call.
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content(raw.to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::ToolCalls, 5, 1))).is_ok(), "send failed: receiver dropped");
        let resp = non_streaming_response(
            test_store(), "resp_tc1".to_string(), "local".to_string(), Vec::new(), false,
            Vec::new(), None, None, 0, false, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v.pointer("/output").unwrap().as_array().unwrap().iter()
                .any(|it| it.get("type").unwrap() == "function_call"),
            "baseline: extraction produces a function_call item"
        );

        // suppress = true (tool_choice:"none"): raw text survives verbatim and
        // no spurious function_call item is synthesised.
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx.try_send(TokenEvent::Content(raw.to_string())).unwrap();
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome(FinishReason::Stop, 5, 1))).is_ok(), "send failed: receiver dropped");
        let resp = non_streaming_response(
            test_store(), "resp_tc2".to_string(), "local".to_string(), Vec::new(), false,
            Vec::new(), None, None, 0, true, tok_rx, done_rx, test_metrics(), "qwen35moe",
        )
        .await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert!(
            !v.pointer("/output").unwrap().as_array().unwrap().iter()
                .any(|it| it.get("type").unwrap() == "function_call"),
            "tool_choice:none must not synthesise a function_call item"
        );
        assert_eq!(
            v.get("output_text").unwrap(), raw,
            "tool_choice:none must not strip tool-tag-looking text from output_text"
        );
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::protocol::openai::schema::FunctionCallDelta;

    fn store() -> Arc<ResponseStore> {
        Arc::new(ResponseStore::new())
    }

    fn metrics() -> Arc<crate::metrics::ServerMetrics> {
        Arc::new(crate::metrics::ServerMetrics::new(None))
    }

    fn outcome(finish_reason: FinishReason, error_detail: Option<String>) -> Outcome {
        Outcome {
            prompt_tokens: 4,
            completion_tokens: 2,
            reasoning_tokens: 0,
            content_tokens: 2,
            prefill_ms: 1,
            decode_ms: 1,
            server_ttft_ms: 1,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            finish_reason,
            actual_prefill_tokens: 4,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            histograms: None,
            features: crate::engine::FeatureTrace::default(),
            error_detail,
            session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    fn tool_call(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            r#type: "function".to_string(),
            function: FunctionCall { name: name.to_string(), arguments: args.to_string() },
        }
    }

    /// Run `non_streaming_response` over scripted events and return (HTTP status, JSON body).
    async fn run(
        store: Arc<ResponseStore>,
        id: &str,
        store_enabled: bool,
        events: Vec<TokenEvent>,
        done: Option<Result<Outcome, ApiError>>,
        suppress: bool,
    ) -> (axum::http::StatusCode, serde_json::Value) {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        for e in events {
            tok_tx.try_send(e).unwrap();
        }
        drop(tok_tx);
        match done {
            Some(d) => {
                done_tx.send(d).ok().unwrap();
            }
            None => drop(done_tx),
        }
        let resp = non_streaming_response(
            store, id.to_string(), "local".to_string(), Vec::new(), store_enabled,
            Vec::new(), None, None, 3, suppress, tok_rx, done_rx, metrics(), "qwen35moe",
        )
        .await;
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v = serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
        (status, v)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn failed_and_skeleton_responses() {
        let meta = Some(json!({"k": "v"}));
        let sk = skeleton_response("resp_a", 11, "m", true, Some("resp_prev".to_string()), meta.clone());
        assert_eq!(sk.id, "resp_a");
        assert_eq!(sk.object, "response");
        assert_eq!(sk.created_at, 11);
        assert_eq!(sk.status, "in_progress");
        assert_eq!(sk.model, "m");
        assert!(sk.output.is_empty());
        assert_eq!(sk.output_text, "");
        assert_eq!(sk.usage.total_tokens, 0);
        assert!(sk.store);
        assert_eq!(sk.previous_response_id.as_deref(), Some("resp_prev"));
        assert_eq!(sk.metadata, meta);
        assert_eq!(sk.laiath_metrics.finish_reason_detail, "in_progress");
        assert!(sk.error.is_none() && sk.incomplete_details.is_none());

        let sk2 = skeleton_response("resp_b", 0, "m", false, None, None);
        assert!(!sk2.store);
        assert!(sk2.previous_response_id.is_none() && sk2.metadata.is_none());

        let stub = terminal_stub_response(
            "resp_c", 5, "m", true, None, None, "cancelled", "cancelled",
            Some(ResponseErrorDetail { code: "c".to_string(), message: "msg".to_string() }),
        );
        assert_eq!(stub.status, "cancelled");
        assert_eq!(stub.laiath_metrics.finish_reason_detail, "cancelled");
        assert_eq!(stub.error.as_ref().unwrap().code, "c");
        assert_eq!(stub.error.as_ref().unwrap().message, "msg");
        assert_eq!(stub.created_at, 5);

        let warns = vec![Warning { code: "w1".to_string(), value: json!(1) }];
        let items = build_output_items("", "partial", &[]);
        let failed = build_failed_response(
            "resp_d", 9, "m", true, Some("resp_prev".to_string()), meta.clone(),
            items, "partial", "engine_error", "boom", &warns,
        );
        assert_eq!(failed.status, "failed");
        assert_eq!(failed.output.len(), 1);
        assert_eq!(failed.output_text, "partial");
        assert_eq!(failed.error.as_ref().unwrap().code, "engine_error");
        assert_eq!(failed.error.as_ref().unwrap().message, "boom");
        assert_eq!(failed.laiath_metrics.finish_reason_detail, "server_internal_error");
        assert_eq!(failed.laiath_metrics.warnings.len(), 1);
        assert_eq!(failed.laiath_metrics.warnings[0].code, "w1");
        assert_eq!(failed.previous_response_id.as_deref(), Some("resp_prev"));
        assert_eq!(failed.metadata, meta);
        let wire = serde_json::to_value(&failed).unwrap();
        assert_eq!(wire.pointer("/error/code").unwrap(), "engine_error");
        assert_eq!(wire.pointer("/output/0/type").unwrap(), "message");

        // map_finish_reason table.
        let (s, inc, err) = map_finish_reason(FinishReason::Stop, None);
        assert_eq!((s.as_str(), inc.is_none(), err.is_none()), ("completed", true, true));
        let (s, inc, _) = map_finish_reason(FinishReason::Length, None);
        assert_eq!(s, "incomplete");
        assert_eq!(inc.unwrap().reason, "max_output_tokens");
        let (s, inc, _) = map_finish_reason(FinishReason::ContentFilter, None);
        assert_eq!(s, "incomplete");
        assert_eq!(inc.unwrap().reason, "content_filter");
        let (s, _, err) = map_finish_reason(FinishReason::Cancelled, None);
        assert_eq!(s, "cancelled");
        assert!(err.is_none());
        let (s, _, err) = map_finish_reason(FinishReason::Error, Some("bad".to_string()));
        assert_eq!(s, "failed");
        assert_eq!(err.unwrap().message, "bad");
        let (_, _, err) = map_finish_reason(FinishReason::InvalidRequest, None);
        assert_eq!(err.unwrap().message, "request failed");
        let (s, _, err) = map_finish_reason(FinishReason::CapacityExhausted, None);
        assert_eq!(s, "failed");
        assert_eq!(err.unwrap().code, "capacity_exhausted");
        // I11 K1: capacity_failed detail goes into the message, code unchanged; None keeps the old text.
        let (_, _, err) = map_finish_reason(FinishReason::CapacityExhausted, Some("x".to_string()));
        let err = err.unwrap();
        assert_eq!(err.code, "capacity_exhausted");
        assert!(err.message.contains('x'), "{}", err.message);
        let (_, _, err) = map_finish_reason(FinishReason::CapacityExhausted, None);
        assert_eq!(err.unwrap().message, "server at capacity: KV/GDN pool exhausted, retry shortly");

        assert!(matches!(store_status_from_wire("completed"), ResponseStatus::Completed));
        assert!(matches!(store_status_from_wire("incomplete"), ResponseStatus::Incomplete));
        assert!(matches!(store_status_from_wire("cancelled"), ResponseStatus::Cancelled));
        assert!(matches!(store_status_from_wire("anything"), ResponseStatus::Failed));

        let m = assistant_context_message("hi", &[]);
        assert_eq!(m.role, "assistant");
        assert_eq!(m.content.as_deref(), Some("hi"));
        assert!(m.tool_calls.is_none());
        let m = assistant_context_message("", &[tool_call("c1", "f", "{}")]);
        assert_eq!(m.tool_calls.unwrap()[0].id, "c1");
        assert!(now_epoch() > 1_600_000_000);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn output_items_from_result() {
        // build_output_items: kinds, order, id prefixes.
        let calls = vec![tool_call("c1", "f", "{\"a\":1}"), tool_call("c2", "g", "{}")];
        let items = build_output_items("why", "text", &calls);
        let wire = serde_json::to_value(&items).unwrap();
        let kinds: Vec<&str> = wire.as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["reasoning", "message", "function_call", "function_call"]);
        assert!(wire[0]["id"].as_str().unwrap().starts_with("rs_"));
        assert!(wire[1]["id"].as_str().unwrap().starts_with("msg_"));
        assert!(wire[2]["id"].as_str().unwrap().starts_with("fc_"));
        assert_eq!(wire[2]["call_id"], "c1");
        assert_eq!(wire[3]["name"], "g");
        assert_eq!(wire[2]["arguments"], "{\"a\":1}");

        // Only tool calls: no empty message item.
        let kinds: Vec<&str> = {
            let w = serde_json::to_value(build_output_items("", "", &calls)).unwrap();
            w.as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap().to_string()).collect::<Vec<_>>()
                .iter().map(|s| if s == "function_call" { "fc" } else { "other" }).collect()
        };
        assert_eq!(kinds, vec!["fc", "fc"]);
        // Nothing at all: exactly one (empty) message so output[] is never empty.
        let w = serde_json::to_value(build_output_items("", "", &[])).unwrap();
        assert_eq!(w.as_array().unwrap().len(), 1);
        assert_eq!(w[0]["type"], "message");
        // Reasoning only: reasoning item and no message.
        let w = serde_json::to_value(build_output_items("r", "", &[])).unwrap();
        assert_eq!(w.as_array().unwrap().len(), 1);
        assert_eq!(w[0]["type"], "reasoning");

        // non_streaming_response: reasoning + content + tool call deltas.
        let delta = |id: Option<&str>, name: Option<&str>, args: &str| {
            TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: id.map(|s| s.to_string()),
                r#type: id.map(|_| "function".to_string()),
                function: Some(FunctionCallDelta {
                    name: name.map(|s| s.to_string()),
                    arguments: Some(args.to_string()),
                }),
            })
        };
        let (st, v) = run(
            store(), "resp_o1", true,
            vec![
                TokenEvent::Reasoning("think".to_string()),
                TokenEvent::Content("answer".to_string()),
                // Non-streaming maps one delta to one call (the router emits
                // completed calls only, tool_parser/qwen_xml.rs feed()).
                delta(Some("call_z"), Some("fn_z"), "{\"q\":2}"),
            ],
            Some(Ok(outcome(FinishReason::ToolCalls, None))),
            false,
        )
        .await;
        assert_eq!(st, axum::http::StatusCode::OK);
        assert_eq!(v["status"], "completed");
        assert_eq!(v["output_text"], "answer");
        assert_eq!(v.pointer("/output/0/type").unwrap(), "reasoning");
        assert_eq!(v.pointer("/output/1/type").unwrap(), "message");
        assert_eq!(v.pointer("/output/2/type").unwrap(), "function_call");
        assert_eq!(v.pointer("/output/2/call_id").unwrap(), "call_z");
        assert_eq!(v.pointer("/output/2/arguments").unwrap(), "{\"q\":2}");
        assert!(v.pointer("/output/3").is_none());

        // Content filter -> incomplete.
        let (_, v) = run(
            store(), "resp_o2", false,
            vec![TokenEvent::Content("x".to_string())],
            Some(Ok(outcome(FinishReason::ContentFilter, None))),
            false,
        )
        .await;
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v.pointer("/incomplete_details/reason").unwrap(), "content_filter");
        assert_eq!(v["store"], false);

        // Engine-reported error -> failed with an error object.
        let (_, v) = run(
            store(), "resp_o3", true,
            Vec::new(),
            Some(Ok(outcome(FinishReason::Error, Some("boom".to_string())))),
            false,
        )
        .await;
        assert_eq!(v["status"], "failed");
        assert!(v.get("error").map(|e| !e.is_null()).unwrap_or(false), "error object missing: {v}");

        // Capacity exhausted with store disabled: 503 and nothing stored.
        let s = store();
        let (st, _) = run(
            s.clone(), "resp_o4", false,
            Vec::new(),
            Some(Ok(outcome(FinishReason::CapacityExhausted, None))),
            false,
        )
        .await;
        assert_eq!(st, axum::http::StatusCode::SERVICE_UNAVAILABLE);
        assert!(s.get("resp_o4").is_none());

        // Engine returned an Err: non-success HTTP status.
        let (st, _) = run(
            store(), "resp_o5", true,
            Vec::new(),
            Some(Err(ApiError::engine_dead())),
            false,
        )
        .await;
        assert!(!st.is_success(), "engine error must not be a 2xx: {st}");

        // Engine dropped the oneshot: non-success HTTP status.
        let (st, _) = run(store(), "resp_o6", true, Vec::new(), None, false).await;
        assert!(!st.is_success(), "dropped engine channel must not be a 2xx: {st}");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use crate::protocol::openai::schema::{FunctionCallDelta, ModelCard};

    fn wp24a1_outcome() -> Outcome {
        Outcome {
            prompt_tokens: 4, completion_tokens: 2, reasoning_tokens: 0, content_tokens: 2, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: FinishReason::Stop,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    // Same state shape as `tests::test_app_state` (in-crate helper of this file), with a chosen arch.
    fn wp24a1_state(arch: &str, job_tx: std::sync::mpsc::Sender<Job>) -> AppState {
        let slot: Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Arc::new(std::sync::OnceLock::new());
        let _ = slot.set(crate::state::EngineHandles {
            job_tx,
            model_card: Arc::new(ModelCard { id: "local".to_string(), object: "model", created: 0, owned_by: "laiath" }),
            arch: arch.to_string(),
            engine_metrics: Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        AppState {
            engine: slot,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(std::collections::HashMap::new()),
            virtual_profiles: Arc::new(std::collections::HashMap::new()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn wp24a1_req(json: serde_json::Value) -> ResponsesRequest {
        serde_json::from_value(json).expect("valid responses request")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24a1_responses_tool_call_roundtrip_and_get_response() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        // Stub engine: answers each chat job with one typeless tool-call delta; ends when the sender is dropped.
        let stub = std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                c.tok_tx
                    .try_send(TokenEvent::ToolCall(ToolCallDelta {
                        index: 0,
                        id: None,
                        r#type: None,
                        function: Some(FunctionCallDelta { name: Some("f".to_string()), arguments: Some("{}".to_string()) }),
                    }))
                    .unwrap();
                drop(c.tok_tx);
                c.done.send(Ok(wp24a1_outcome())).ok().unwrap();
            }
        });
        let state = wp24a1_state("qwen35moe", tx);
        let req = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi",
            "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "f"},
            "reasoning": {"effort": "low"},
            "text": {"format": {"type": "text"}},
        }));
        let resp = responses(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let calls: Vec<&serde_json::Value> =
            v["output"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call").collect();
        assert_eq!(calls.len(), 1, "{v}");
        assert_eq!(calls[0]["name"], "f");
        assert_eq!(calls[0]["arguments"], "{}");

        // get_response: stored id is returned verbatim; an unknown id is a 404 response_not_found.
        let id = v["id"].as_str().unwrap().to_string();
        let got = get_response(State(state.clone()), Path(id.clone())).await;
        assert_eq!(got.status(), axum::http::StatusCode::OK);
        let gb = axum::body::to_bytes(got.into_body(), 1 << 20).await.unwrap();
        let gv: serde_json::Value = serde_json::from_slice(&gb).unwrap();
        assert_eq!(gv["id"].as_str(), Some(id.as_str()));
        let miss = get_response(State(state.clone()), Path("resp_missing".to_string())).await;
        assert_eq!(miss.status(), axum::http::StatusCode::NOT_FOUND);
        let mb = axum::body::to_bytes(miss.into_body(), 1 << 20).await.unwrap();
        let mv: serde_json::Value = serde_json::from_slice(&mb).unwrap();
        assert_eq!(mv["error"]["code"], "response_not_found");

        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_tools_admitted() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                c.tok_tx
                    .try_send(TokenEvent::ToolCall(ToolCallDelta {
                        index: 0,
                        id: None,
                        r#type: None,
                        function: Some(FunctionCallDelta { name: Some("f".to_string()), arguments: Some("{}".to_string()) }),
                    }))
                    .unwrap();
                drop(c.tok_tx);
                c.done.send(Ok(wp24a1_outcome())).ok().unwrap();
            }
        });
        let state = wp24a1_state("gemma4", tx);
        let req = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi", "tools": [{"type": "function", "name": "f"}],
        }));
        let resp = responses(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    // V09/V18: gemma4 `reasoning:{effort:high}` is handed to the engine as Budget(High); no key leaves thinking None.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_reasoning_admitted() {
        use crate::protocol::openai::schema::{Thinking, ThinkingBudget};
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        // Stub engine: reads at most two jobs (bounded, 5 s timeout each), records `thinking`, completes the job.
        let stub = std::thread::spawn(move || {
            let mut seen: Vec<Option<Thinking>> = Vec::new();
            for _ in 0..2 {
                let Ok(job) = rx.recv_timeout(std::time::Duration::from_secs(5)) else { break };
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                seen.push(c.engine_request.thinking.clone());
                drop(c.tok_tx);
                c.done.send(Ok(wp24a1_outcome())).ok().unwrap();
            }
            seen
        });
        let state = wp24a1_state("gemma4", tx);
        let with = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi", "reasoning": {"effort": "high"},
        }));
        let resp = responses(State(state.clone()), Json(with)).await;
        assert!(resp.status().is_success(), "gemma4 reasoning refused: {}", resp.status());
        // Negative twin: no `reasoning` key.
        let without = wp24a1_req(serde_json::json!({"model": "local", "input": "hi"}));
        let resp = responses(State(state.clone()), Json(without)).await;
        assert!(resp.status().is_success());
        drop(state);
        let seen = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert_eq!(seen, vec![Some(Thinking::Budget(ThinkingBudget::High)), None]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24a1_responses_rejects_capability_and_grammar_conflicts() {
        let (tx, _rx) = std::sync::mpsc::channel::<Job>();
        // llama admits no thinking (capability_gate tests; gemma4 admits it, gemma4_reasoning_admitted): refused before the engine.
        let state = wp24a1_state("llama", tx.clone());
        let think = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi", "reasoning": {"effort": "high"},
        }));
        assert!(!responses(State(state), Json(think)).await.status().is_success());

        // Grammar conflicts: json_schema + required tool_choice; a named function missing from `tools`.
        let state = wp24a1_state("qwen35moe", tx);
        let conflict = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi", "tool_choice": "required",
            "text": {"format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}},
        }));
        assert!(matches!(validate_grammar_request(&conflict), Err(ApiError::GrammarConflict)));
        assert!(!responses(State(state.clone()), Json(conflict)).await.status().is_success());
        let missing = wp24a1_req(serde_json::json!({
            "model": "local", "input": "hi", "tool_choice": {"type": "function", "name": "nope"},
            "tools": [{"type": "function", "name": "other"}],
        }));
        assert!(matches!(validate_grammar_request(&missing), Err(ApiError::ToolNotFound(n)) if n == "nope"));
        let unknown = wp24a1_req(serde_json::json!({"model": "nope", "input": "hi"}));
        assert_eq!(responses(State(state), Json(unknown)).await.status(), axum::http::StatusCode::NOT_FOUND);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use crate::protocol::openai::schema::{FunctionCallDelta, ModelCard};

    type Script = fn() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>);

    fn wp28k_outcome(fr: FinishReason) -> Outcome {
        Outcome {
            prompt_tokens: 4, completion_tokens: 2, reasoning_tokens: 1, content_tokens: 2, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: fr,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    fn wp28k_state(job_tx: std::sync::mpsc::Sender<Job>) -> AppState {
        let slot: Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Arc::new(std::sync::OnceLock::new());
        let _ = slot.set(crate::state::EngineHandles {
            job_tx,
            model_card: Arc::new(ModelCard { id: "local".to_string(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35moe".to_string(),
            engine_metrics: Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        AppState {
            engine: slot,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(std::collections::HashMap::new()),
            virtual_profiles: Arc::new(std::collections::HashMap::new()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn wp28k_req(extra: serde_json::Value) -> ResponsesRequest {
        let mut v = serde_json::json!({"model": "local", "input": "hi"});
        for (k, val) in extra.as_object().expect("object").iter() {
            v[k.as_str()] = val.clone();
        }
        serde_json::from_value(v).expect("valid responses request")
    }

    // Stub engine thread: replays `script` per job; ends when the sender is dropped.
    fn wp28k_stub(rx: std::sync::mpsc::Receiver<Job>, script: Script) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                let (events, done) = script();
                for e in events {
                    c.tok_tx.try_send(e).unwrap();
                }
                drop(c.tok_tx);
                if let Some(d) = done {
                    c.done.send(d).ok().unwrap();
                }
            }
        })
    }

    fn wp28k_tool(index: u32, id: Option<&str>, name: Option<&str>, args: Option<&str>) -> TokenEvent {
        TokenEvent::ToolCall(ToolCallDelta {
            index,
            id: id.map(str::to_string),
            r#type: None,
            function: Some(FunctionCallDelta { name: name.map(str::to_string), arguments: args.map(str::to_string) }),
        })
    }

    fn wp28k_script_mixed() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (
            vec![
                TokenEvent::PrefillDone { prompt_tokens: 4 },
                TokenEvent::Reasoning("think".to_string()),
                TokenEvent::ContentLogprob { text: "Hel".to_string(), token_id: 1, logprob: -0.1, top: vec![], bytes: vec![] },
                TokenEvent::Content("lo".to_string()),
                wp28k_tool(0, Some("call_1"), Some("f"), Some("{\"a\"")),
                wp28k_tool(0, None, Some("f2"), Some(":1}")),
                wp28k_tool(0, None, None, Some("")),
            ],
            Some(Ok(wp28k_outcome(FinishReason::Stop))),
        )
    }

    fn wp28k_script_reasoning_only_length() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![TokenEvent::Reasoning("r".to_string())], Some(Ok(wp28k_outcome(FinishReason::Length))))
    }

    fn wp28k_script_tool_after_content() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (
            vec![
                TokenEvent::Reasoning("r".to_string()),
                TokenEvent::Content("c".to_string()),
                wp28k_tool(3, Some("call_9"), Some("g"), Some("{}")),
            ],
            Some(Ok(wp28k_outcome(FinishReason::Stop))),
        )
    }

    fn wp28k_script_capacity() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![], Some(Ok(wp28k_outcome(FinishReason::CapacityExhausted))))
    }

    fn wp28k_script_err() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![TokenEvent::Content("x".to_string())], Some(Err(ApiError::bad_request("boom"))))
    }

    fn wp28k_script_dropped() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![TokenEvent::Content("x".to_string())], None)
    }

    async fn wp28k_json(resp: Response) -> serde_json::Value {
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        serde_json::from_slice(&body).expect("json body")
    }

    async fn wp28k_text(resp: Response) -> String {
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        String::from_utf8(body.to_vec()).expect("utf8")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_responses_gates_refuse_before_engine() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let state = wp28k_state(tx);

        // validate_unsupported arms: each is a 400 before the engine.
        let bad = [
            serde_json::json!({"conversation": "conv_1"}),
            serde_json::json!({"background": true}),
            serde_json::json!({"tools": [{"type": "web_search", "name": "w"}]}),
            serde_json::json!({"reasoning": {"effort": "bogus"}}),
            serde_json::json!({"previous_response_id": "resp_unknown"}),
        ];
        for extra in bad {
            let r = responses(State(state.clone()), Json(wp28k_req(extra.clone()))).await;
            assert_eq!(r.status().as_u16(), 400, "{extra}");
        }

        // Not ready: 503.
        state.ready.store(false, std::sync::atomic::Ordering::SeqCst);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::not_ready().status_code());
        state.ready.store(true, std::sync::atomic::Ordering::SeqCst);

        // No job reached the engine for any refused request.
        assert!(rx.try_recv().is_err());

        // Job queue closed: engine_dead.
        drop(rx);
        let r = responses(State(state), Json(wp28k_req(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::engine_dead().status_code());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_responses_non_streaming_arms() {
        // Reasoning + content + chunked tool deltas (name renamed by the later delta).
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_mixed);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({
            "tools": [{"type": "function", "name": "f"}],
        })))).await;
        assert_eq!(r.status().as_u16(), 200);
        let v = wp28k_json(r).await;
        assert_eq!(v["status"], "completed", "{v}");
        assert_eq!(v["output_text"], "Hello", "{v}");
        assert_eq!(v["output"][0]["type"], "reasoning", "{v}");
        assert_eq!(v["usage"]["total_tokens"], 7, "{v}");
        let id = v["id"].as_str().expect("id").to_string();

        // Continuation: a known previous_response_id is accepted; the new response links to it.
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({
            "previous_response_id": id, "tool_choice": "none", "tools": [{"type": "function", "name": "f"}],
        })))).await;
        assert_eq!(r.status().as_u16(), 200);
        let v2 = wp28k_json(r).await;
        assert_eq!(v2["previous_response_id"].as_str(), Some(id.as_str()), "{v2}");
        assert_eq!(v2["output_text"], "Hello", "{v2}");
        // tool_choice:"none" only suppresses tag extraction from text (handler top); engine-emitted
        // ToolCall deltas from the stub still surface as function_call items.
        let fc2 = v2["output"].as_array().expect("output").iter().filter(|i| i["type"] == "function_call").count();
        assert_eq!(fc2, 3, "{v2}");

        // store:false: nothing stored, GET is 404.
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"store": false})))).await;
        let v3 = wp28k_json(r).await;
        assert_eq!(v3["store"], false, "{v3}");
        let got = get_response(State(state.clone()), Path(v3["id"].as_str().expect("id").to_string())).await;
        assert_eq!(got.status().as_u16(), 404);
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Length finish: incomplete with reason.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_reasoning_only_length);
        let state = wp28k_state(tx);
        let v = wp28k_json(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({})))).await).await;
        assert_eq!(v["status"], "incomplete", "{v}");
        assert_eq!(v["incomplete_details"]["reason"], "max_output_tokens", "{v}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Capacity exhausted: overloaded status, stored body is a failed response.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_capacity);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::overloaded().status_code());
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Capacity exhausted with store:false: same status, nothing stored.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_capacity);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"store": false})))).await;
        assert_eq!(r.status().as_u16(), ApiError::overloaded().status_code());
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Engine error and dropped oneshot.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_err);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), 400);
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_dropped);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::engine_dead().status_code());
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_responses_streaming_arms() {
        // Reasoning -> content -> tool call end to end, completed terminal event.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_mixed);
        let state = wp28k_state(tx);
        let r = responses(State(state.clone()), Json(wp28k_req(serde_json::json!({
            "stream": true, "tools": [{"type": "function", "name": "f"}],
        })))).await;
        assert_eq!(r.status().as_u16(), 200);
        let s = wp28k_text(r).await;
        assert!(s.contains("response.reasoning_text.delta"), "{s}");
        assert!(s.contains("response.output_text.delta"), "{s}");
        assert!(s.contains("response.function_call_arguments.delta"), "{s}");
        assert!(s.contains("response.function_call_arguments.done"), "{s}");
        assert!(s.contains("response.completed"), "{s}");
        assert!(s.contains("\"name\":\"f2\""), "{s}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Reasoning left open at stream end, Length -> response.incomplete.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_reasoning_only_length);
        let state = wp28k_state(tx);
        let s = wp28k_text(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"stream": true})))).await).await;
        assert!(s.contains("response.reasoning_text.done"), "{s}");
        assert!(s.contains("response.incomplete"), "{s}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Tool call after reasoning and content closes both blocks first.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_tool_after_content);
        let state = wp28k_state(tx);
        let s = wp28k_text(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({
            "stream": true, "store": false, "tools": [{"type": "function", "name": "g"}],
        })))).await).await;
        assert!(s.contains("response.output_text.done") && s.contains("response.content_part.done"), "{s}");
        assert!(s.contains("response.completed"), "{s}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Engine error after tokens -> response.failed with the stored failed body.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_err);
        let state = wp28k_state(tx);
        let s = wp28k_text(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"stream": true})))).await).await;
        assert!(s.contains("response.failed") && s.contains("server_internal_error"), "{s}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Engine dropped the oneshot -> response.failed, store:false variant skips the store write.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = wp28k_stub(rx, wp28k_script_dropped);
        let state = wp28k_state(tx);
        let s = wp28k_text(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"stream": true})))).await).await;
        assert!(s.contains("engine dropped the response mid-stream"), "{s}");
        let s = wp28k_text(responses(State(state.clone()), Json(wp28k_req(serde_json::json!({"stream": true, "store": false})))).await).await;
        assert!(s.contains("response.failed"), "{s}");
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28k_map_finish_reason_and_status_tables() {
        let (st, inc, err) = map_finish_reason(FinishReason::ContentFilter, None);
        assert_eq!(st, "incomplete");
        assert_eq!(inc.expect("incomplete").reason, "content_filter");
        assert!(err.is_none());
        let (st, inc, err) = map_finish_reason(FinishReason::Cancelled, None);
        assert_eq!(st, "cancelled");
        assert!(inc.is_none() && err.is_none());
        let (st, _, err) = map_finish_reason(FinishReason::Error, Some("bad".to_string()));
        assert_eq!(st, "failed");
        assert_eq!(err.expect("error").message, "bad");
        let (_, _, err) = map_finish_reason(FinishReason::InvalidRequest, None);
        assert_eq!(err.expect("error").message, "request failed");
        let (_, _, err) = map_finish_reason(FinishReason::CapacityExhausted, None);
        assert_eq!(err.expect("error").code, "capacity_exhausted");
        let (st, _, _) = map_finish_reason(FinishReason::ToolCalls, None);
        assert_eq!(st, "completed");

        assert!(matches!(store_status_from_wire("completed"), ResponseStatus::Completed));
        assert!(matches!(store_status_from_wire("incomplete"), ResponseStatus::Incomplete));
        assert!(matches!(store_status_from_wire("cancelled"), ResponseStatus::Cancelled));
        assert!(matches!(store_status_from_wire("anything"), ResponseStatus::Failed));

        // build_output_items: empty everything keeps one message item; tool calls alone elide the message.
        assert_eq!(build_output_items("", "", &[]).len(), 1);
        let tc = ToolCall {
            id: "c".to_string(), r#type: "function".to_string(),
            function: FunctionCall { name: "f".to_string(), arguments: "{}".to_string() },
        };
        let items = build_output_items("", "", std::slice::from_ref(&tc));
        assert_eq!(items.len(), 1);
        assert!(matches!(items[0], OutputItem::FunctionCall { .. }));
        assert_eq!(build_output_items("r", "t", std::slice::from_ref(&tc)).len(), 3);
    }
}
