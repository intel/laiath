// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/chat/completions` handler (streaming + non-streaming).
//!
//! Flow:
//! 1. Validate `ready` + `model` field.
//! 2. Build a `ChatJob` with fresh bounded `tokio::mpsc::Sender<TokenEvent>`
//!    and `tokio::oneshot::Sender<Result<Outcome, ApiError>>` channels.
//! 3. Submit via `state.engine().job_tx` (`std::mpsc::Sender<Job>`).
//! 4. If `stream=true`: return `Sse<Stream<Event>>` that yields role-first
//!    chunk → content/reasoning chunks → final chunk (finish_reason +
//!    usage + laiath_metrics) → `data: [DONE]`.
//! 5. If `stream=false`: drain events, await oneshot, assemble one
//!    `ChatCompletionResponse`.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use async_stream::stream;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::response::{sse::Sse, IntoResponse, Response};
use axum::Json;
use tokio::sync::{mpsc, oneshot};
use tracing::error;
use uuid::Uuid;

use crate::engine::{ChatJob, Job, Outcome, TokenEvent, TOK_CHANNEL_CAPACITY};
use crate::engine_request::EngineRequest;
use crate::error::ApiError;
use crate::protocol::openai::schema::{
    is_video_frames_error, ChatCompletionRequest, ChatCompletionResponse, Choice, FinishReason,
    LaiathMetrics, ResponseFormat, ResponseMessage, ToolChoice, Usage, Warning,
};
use crate::protocol::openai::sse::{content_chunk, done_event, final_chunk, keep_alive, role_chunk, sse_stream_headers, tool_call_chunk, usage_only_chunk};
use crate::protocol::priority::is_priority_error;
use crate::protocol::capability_gate::{require_capability, ArchCaps, CapId};
use crate::protocol::degrade::{apply_degrade_header, report_request_degrades, DegradeSink};
use crate::state::AppState;
use crate::virtual_profiles::apply_virtual_overrides;

/// Route entry for `/v1/chat/completions`. A body-parse error raised by a `video_frames`
/// content part is HTTP 400 `invalid_request_error` (plan C-API, R18); every other body
/// rejection keeps axum's own status (422 for data errors, 400 for syntax errors).
pub async fn chat_completions_route(
    state: State<AppState>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    match body {
        Ok(json) => chat_completions(state, json).await,
        Err(JsonRejection::JsonDataError(e)) if is_video_frames_error(&e.body_text()) || is_priority_error(&e.body_text()) => {
            ApiError::BadRequest(e.body_text()).into_response()
        }
        Err(rejection) => rejection.into_response(),
    }
}

pub async fn chat_completions(
    State(state): State<AppState>,
    Json(mut req): Json<ChatCompletionRequest>,
) -> Response {
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };
    if !state.is_ready() {
        return ApiError::not_ready().into_response();
    }

    // The client's original message count, before a virtual profile can insert a
    // system message (status-only guard below).
    let client_messages_empty = req.messages.is_empty();

    // Merge OpenAI's newer `max_completion_tokens` field name into
    // `max_tokens` when the caller didn't set `max_tokens` itself.
    if req.max_tokens.is_none() {
        req.max_tokens = req.max_completion_tokens;
    }

    // Capture the model name the client sent — echoed back in the response.
    let orig_model = req.model.clone();

    // Unified model resolution: virtual profiles > aliases > physical ID.
    let profile = match state.resolve_model_unified(&req.model) {
        Some((physical_id, profile)) => {
            req.model = physical_id;
            profile.cloned()
        }
        None => {
            return ApiError::ModelNotFound(req.model.clone(), engine.model_card.id.clone())
                .into_response();
        }
    };

    // Apply virtual profile overrides (request-level values win).
    if let Some(ref p) = profile {
        let _profile_system = apply_virtual_overrides(&mut req, p);
        // Note: the profile system prompt override is handled by the engine
        // thread via the `default_system` field on AppState. For virtual
        // profiles the system prompt flows through the request's messages
        // array (the engine checks for a system message and injects
        // default_system when absent). The profile's system override would
        // need to be injected into messages here if we want it to take
        // effect. We add it as a system message if not already present.
        if let Some(sys) = _profile_system {
            // Insert at position 0 as the system message (shifts a hint index).
            crate::virtual_profiles::inject_profile_system(&mut req, sys);
        }
    }

    // Pre-engine grammar-constraint validation (HTTP 422 shape-checks).
    if let Err(e) = validate_grammar_request(&req) {
        return e.into_response();
    }

    // 422 gate: tools requested against an arch that has no tool-call
    // rendering or extraction. Returning a clean error here avoids the
    // engine silently dropping `tools` from the prompt (then having
    // `extract_tool_calls` look for tags the model wasn't trained on).
    // See `laiath_model::arches::supports_tools`. Honored ALSO when
    // `tool_choice = None` was set by the client because the user may
    // expect the same 422 shape regardless of choice.
    let tools_present = req
        .tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false);
    if tools_present {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::ToolCalling) {
            return e.into_response();
        }
    }

    // D1/D2 fix (enable-thinking HLD) + red-team regression fix: fold the
    // CLIENT's EXPLICIT thinking intent -- from EITHER surface, top-level
    // `thinking` or `chat_template_kwargs.enable_thinking` -- into
    // `req.thinking` BEFORE the 422 gate below. Previously the kwargs branch
    // was folded in AFTER the gate, so a request with only
    // `chat_template_kwargs.enable_thinking:true` bypassed the gate (it saw
    // `None`) and silently injected thinking-mode into an unsupported arch
    // (e.g. Gemma4). Both surfaces must now be gated identically.
    req.thinking = client_explicit_thinking(&req);

    // 422 gate: `thinking` field requested against an arch without
    // <think>...</think> support. `Thinking::Off` is treated as not-requested
    // (matches the Qwen3.5 backwards-compatible meaning); any other variant
    // (`On`, `Budget(_)`) means the client wants thinking-mode active.
    // See `laiath_model::arches::supports_thinking`.
    let thinking_requested = matches!(
        req.thinking.as_ref(),
        Some(crate::protocol::openai::schema::Thinking::On)
        | Some(crate::protocol::openai::schema::Thinking::Budget(_))
    );
    if thinking_requested {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::Thinking) {
            return e.into_response();
        }
    }

    // D2/#1402 C3: per-arch default policy, applied ONLY when the client
    // made no explicit request on either surface (the `None` case above
    // already passed the gate trivially). Gated by `supports_thinking`, so
    // this can never itself trigger a 422 for a non-thinking arch. With env
    // unset it now resolves to `None` (defer to the chat template via
    // key-omission) rather than a forced `Some(Thinking::On)`.
    if req.thinking.is_none() {
        req.thinking = default_thinking(&engine.arch);
    }

    // Capability gate: logprobs requested against an arch without them.
    if req.logprobs == Some(true) || req.top_logprobs.is_some() {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::Logprobs) {
            return e.into_response();
        }
    }

    // #512: `top_logprobs` requires `logprobs: true`; cap k at 20 (OpenAI).
    if let Some(k) = req.top_logprobs {
        if req.logprobs != Some(true) {
            return ApiError::bad_request(
                "`top_logprobs` requires `logprobs` to be true".to_string(),
            )
            .into_response();
        }
        if k > 20 {
            return ApiError::bad_request(
                "`top_logprobs` must be in the range [0, 20]".to_string(),
            )
            .into_response();
        }
    }

    // execution_plan: structural errors -> 400 (before logging / image fetch);
    // resolved pairs ride engine extras.
    let plan = match req.execution_plan.as_ref().map(crate::protocol::openai::execution_plan::parse) {
        Some(Ok(p)) => Some(p),
        Some(Err(msg)) => return ApiError::bad_request(msg).into_response(),
        None => None,
    };
    if plan.is_some() && client_messages_empty {
        // A hint update (plan_id + a valid kv_prefix hint) is applied through
        // the engine `plan_hint` verb with no generation; anything else keeps
        // the status-only refusal.
        let Some((plan_id, tier, scope)) = plan.as_ref().and_then(plan_hint_args) else {
            return status_only_refused();
        };
        let variant = laiath_engine_abi::RCacheControlVariant::PlanHint_NE(
            abi_stable::std_types::RString::from(plan_id),
            tier,
            scope,
        );
        let (status, Json(payload)) =
            crate::handlers::cache_session::dispatch(state.engine_root, variant).await;
        if status != axum::http::StatusCode::OK {
            return (status, Json(payload)).into_response();
        }
        let resp = plan_hint_response(&orig_model, &payload, plan.as_ref());
        if req.stream.unwrap_or(false) {
            return plan_hint_sse(&resp);
        }
        return Json(resp).into_response();
    }
    if let Some(p) = &plan {
        req.extras
            .get_or_insert_with(std::collections::HashMap::new)
            .extend(p.extras_pairs());
        for (field, value) in &p.ignored {
            tracing::warn!(event = "exec_plan_value_ignored", field = %field, value = %value);
        }
    }

    // #1037: resolve every `ContentPart::ImageUrl` (remote http(s):// image
    // fetch) into `ContentPart::Image` before the request is translated
    // into an `EngineRequest`. Must run AFTER model/profile resolution and
    // BEFORE `EngineRequest::from(req)` below -- `ImageUrl` must never
    // reach `build_engine_request` (see the `unreachable!()` guard there).
    let has_image = req.messages.iter().any(|m| {
        m.content_parts.as_ref().map_or(false, |ps| {
            ps.iter().any(|p| {
                matches!(
                    p,
                    crate::protocol::openai::schema::ContentPart::Image { .. }
                        | crate::protocol::openai::schema::ContentPart::ImageUrl { .. }
                        | crate::protocol::openai::schema::ContentPart::Video { .. }
                )
            })
        })
    });
    if has_image {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::Vision) {
            return e.into_response();
        }
    }
    if let Err(e) = crate::image_fetch::resolve_image_urls(&mut req.messages).await {
        return e.into_response();
    }

    let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
    let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();

    let stream_requested = req.stream.unwrap_or(false);
    let suppress_tool_extraction = matches!(req.tool_choice, Some(ToolChoice::None));
    // GAP-1: capture `stream_options.include_usage` BEFORE `req` is moved
    // into `EngineRequest::from(req)` below. When true, the streaming path
    // emits an extra usage-only chunk (empty choices[]) before `[DONE]`.
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);
    let arrived_at = Instant::now();

    // --request-log: session_id from request `user` field (stable across multi-turn),
    // fallback to a per-request UUID when `user` is not set.
    let req_id = req.user.clone().unwrap_or_else(|| Uuid::new_v4().simple().to_string());
    let has_tools = tools_present;
    if let Some(ref log) = state.request_log {
        let prompt_tokens = req.messages.iter().map(|m| {
            m.text().map(|c| c.len() / 4).unwrap_or(0) as u32
        }).sum::<u32>();
        log.log(&crate::request_log::RequestStartEvent::now(
            req_id.clone(), prompt_tokens, stream_requested, has_tools,
            plan.as_ref().and_then(|p| p.lineage_request_id.clone()),
        ));
    }
    let rlog = state.request_log.clone();
    let req_id_clone = req_id.clone();

    let degrade_sink = DegradeSink::new();
    report_request_degrades(&state.metrics, &degrade_sink, &engine.model_card.id, &engine.arch);
    let job = ChatJob {
        engine_request: EngineRequest::from(req),
        tok_tx,
        done: done_tx,
        arrived_at,
    };
    if engine.job_tx.send(Job::Chat(job)).is_err() {
        state.metrics.record_request_failed();
        return ApiError::engine_dead().into_response();
    }

    if stream_requested {
        apply_degrade_header(
            &degrade_sink,
            (sse_stream_headers(), streaming_response(orig_model, include_usage, tok_rx, done_rx, rlog, req_id_clone, arrived_at, state.metrics.clone(), plan)).into_response(),
        )
    } else {
        apply_degrade_header(
            &degrade_sink,
            non_streaming_response(orig_model, tok_rx, done_rx, suppress_tool_extraction, rlog, req_id_clone, arrived_at, state.metrics.clone(), plan, &engine.arch)
                .await
                .into_response(),
        )
    }
}

/// Client's EXPLICIT thinking intent, from EITHER surface: top-level
/// `thinking` (wins) or `chat_template_kwargs.enable_thinking`. Returns
/// `None` when neither field was set on the request -- callers apply the
/// per-arch `default_thinking` separately, and only AFTER the 422 gate, so
/// an injected default can never itself trigger a spurious 422.
fn client_explicit_thinking(
    req: &ChatCompletionRequest,
) -> Option<crate::protocol::openai::schema::Thinking> {
    use crate::protocol::openai::schema::Thinking;
    req.thinking.clone().or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking)
            .map(|b| if b { Thinking::On } else { Thinking::Off })
    })
}

/// Per-arch default thinking policy (D2, enable-thinking HLD). Shared with
/// the Anthropic `/v1/messages` handler -- see
/// `crate::protocol::thinking_policy` for the full doc comment and the
/// `(env, arch) -> Option<Thinking>` decision table.
use crate::protocol::thinking_policy::default_thinking;

/// Shape-check `tool_choice` + `response_format` combinations before the
/// engine gets involved. Full grammar compile happens later in the engine
/// thread (it needs the tokenizer).
fn validate_grammar_request(req: &ChatCompletionRequest) -> Result<(), ApiError> {
    let has_json_schema = matches!(
        req.response_format,
        Some(ResponseFormat::JsonSchema { .. })
    );
    let tool_choice_active = matches!(
        req.tool_choice,
        Some(ToolChoice::Required) | Some(ToolChoice::Function { .. })
    );
    if has_json_schema && tool_choice_active {
        return Err(ApiError::GrammarConflict);
    }

    if let Some(ToolChoice::Function { name }) = &req.tool_choice {
        let present = req
            .tools
            .as_ref()
            .map(|tools| tools.iter().any(|tool| tool.function.name == *name))
            .unwrap_or(false);
        if !present {
            return Err(ApiError::ToolNotFound(name.clone()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) async fn non_streaming_response(
    model_name: String,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
    suppress_tool_extraction: bool,
    rlog: Option<Arc<crate::request_log::RequestLogger>>,
    req_id: String,
    arrived_at: Instant,
    metrics: Arc<crate::metrics::ServerMetrics>,
    plan: Option<crate::protocol::openai::execution_plan::ResolvedPlan>,
    arch: &str,
) -> Result<Json<ChatCompletionResponse>, ApiError> {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut full_output = String::new();
    let mut tool_call_deltas: Vec<crate::protocol::openai::schema::ToolCallDelta> = Vec::new();
    let mut logprobs_content: Vec<crate::protocol::openai::schema::ContentLogprob> = Vec::new();

    while let Some(ev) = tok_rx.recv().await {
        match ev {
            TokenEvent::Content(s) => {
                content.push_str(&s);
                full_output.push_str(&s);
            }
            TokenEvent::ContentLogprob { text, token_id: _, logprob, top, bytes } => {
                content.push_str(&text);
                full_output.push_str(&text);
                logprobs_content.push(content_logprob_to_schema(bytes, logprob, top));
            }
            TokenEvent::Reasoning(s) => {
                reasoning.push_str(&s);
                full_output.push_str(&s);
            }
            TokenEvent::ToolCall(delta) => tool_call_deltas.push(delta),
            TokenEvent::PrefillDone { prompt_tokens } => {
                if let Some(ref log) = rlog {
                    let ttft_ms = arrived_at.elapsed().as_millis() as u64;
                    log.log(&crate::request_log::PrefillDoneEvent::now(
                        req_id.clone(), ttft_ms,
                    ));
                }
                let _ = prompt_tokens;
            }
        }
    }
    let outcome = match done_rx.await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            metrics.record_request_failed();
            return Err(e);
        }
        Err(_) => {
            metrics.record_request_failed();
            return Err(ApiError::engine_dead());
        }
    };

    if let Some(ref log) = rlog {
        let total_ms = arrived_at.elapsed().as_millis() as u64;
        log.log(&crate::request_log::RequestDoneEvent::now(
            req_id, outcome.session_slot, outcome.completion_tokens, total_ms,
            outcome.decode_ms, format!("{:?}", outcome.finish_reason),
            plan.as_ref().and_then(|p| p.lineage_request_id.clone()),
        ));
    }

    if matches!(outcome.finish_reason, FinishReason::CapacityExhausted) {
        return Err(match outcome.error_detail.clone() {
            Some(d) => ApiError::CapacityFailed(d),
            None => ApiError::overloaded(),
        });
    }

    // A failed generate with nothing delivered is an HTTP error, not 200 with empty output (plan 34.20.8 c).
    // Keys on the outcome and on what this handler received, never on arch or route; a partial `Error`
    // (tokens > 0, or any received text or tool delta) keeps 200 + finish "error".
    if matches!(outcome.finish_reason, FinishReason::Error)
        && outcome.completion_tokens == 0
        && full_output.is_empty()
        && tool_call_deltas.is_empty()
    {
        metrics.record_request_failed();
        return Err(ApiError::internal(
            outcome.error_detail.clone().unwrap_or_else(|| "engine error".to_string()),
        ));
    }

    let reasoning_opt = if reasoning.is_empty() { None } else { Some(reasoning) };
    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = now_epoch();

    // Extract tool calls from output (skip when tool_choice=none)
    use crate::tool_support::extract_tool_calls_for;
    let (tool_calls_vec, stripped_content) = if suppress_tool_extraction {
        (Vec::new(), full_output.clone())
    } else {
        extract_tool_calls_for(arch, &full_output)
    };
    let tool_calls_opt = if tool_calls_vec.is_empty() {
        None
    } else {
        Some(tool_calls_vec)
    };

    // Use stripped content if tool calls present
    let final_content = if tool_calls_opt.is_some() {
        stripped_content
    } else {
        content
    };

    // Merge tool_calls from both extraction methods
    let final_tool_calls = if let Some(extracted) = tool_calls_opt {
        Some(extracted)
    } else if !tool_call_deltas.is_empty() {
        Some(tool_call_deltas.into_iter().filter_map(|d| {
            let f = d.function?;
            Some(crate::protocol::openai::schema::ToolCall {
                id: d.id.unwrap_or_default(),
                r#type: d.r#type.unwrap_or_else(|| "function".to_string()),
                function: crate::protocol::openai::schema::FunctionCall {
                    name: f.name.unwrap_or_default(),
                    arguments: f.arguments.unwrap_or_default(),
                },
            })
        }).collect())
    } else {
        None
    };

    Ok(Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![Choice {
            index: 0,
            message: ResponseMessage {
                role: "assistant",
                content: final_content,
                reasoning_content: reasoning_opt,
                tool_calls: final_tool_calls,
            },
            finish_reason: outcome.finish_reason,
            logprobs: if logprobs_content.is_empty() {
                None
            } else {
                Some(crate::protocol::openai::schema::Logprobs { content: logprobs_content })
            },
        }],
        usage: usage_from(&outcome),
        laiath_metrics: {
            let mut m = metrics_from(&outcome);
            apply_plan(&mut m, plan.as_ref());
            m
        },
    }))
}

/// Build an OpenAI `ContentLogprob` wire object from a `ContentLogprob` token
/// event. `bytes` is THIS token's authoritative raw bytes (#532 Item A) — the
/// `token` repr is a per-token lossy decode of those bytes (a partial
/// byte-fallback token correctly renders `\u{FFFD}`; `bytes` stays exact so the
/// client can reconstruct multi-token glyphs).
fn content_logprob_to_schema(
    bytes: Vec<u8>,
    logprob: f32,
    top: Vec<(String, u32, f32)>,
) -> crate::protocol::openai::schema::ContentLogprob {
    let top_logprobs = top
        .into_iter()
        .map(|(tok, _id, lp)| crate::protocol::openai::schema::TopLogprob {
            bytes: Some(tok.as_bytes().to_vec()),
            token: tok,
            logprob: lp,
        })
        .collect();
    crate::protocol::openai::schema::ContentLogprob {
        token: String::from_utf8_lossy(&bytes).into_owned(),
        bytes: Some(bytes),
        logprob,
        top_logprobs,
    }
}

// ---------------------------------------------------------------------------
// Streaming path
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(super) fn streaming_response(
    model_name: String,
    include_usage: bool,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
    rlog: Option<Arc<crate::request_log::RequestLogger>>,
    req_id: String,
    arrived_at: Instant,
    metrics: Arc<crate::metrics::ServerMetrics>,
    plan: Option<crate::protocol::openai::execution_plan::ResolvedPlan>,
) -> Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, Infallible>> + Send + 'static>
{
    let id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let created = now_epoch();
    let model_id = model_name;

    let s = stream! {
        yield Ok(role_chunk(&id, created, &model_id, include_usage));

        while let Some(ev) = tok_rx.recv().await {
            let event = match ev {
                TokenEvent::Content(s) => content_chunk(&id, created, &model_id, Some(s), None, include_usage, None),
                TokenEvent::ContentLogprob { text, token_id: _, logprob, top, bytes } => {
                    let lp = content_logprob_to_schema(bytes, logprob, top);
                    let logprobs = crate::protocol::openai::schema::Logprobs { content: vec![lp] };
                    content_chunk(&id, created, &model_id, Some(text), None, include_usage, Some(logprobs))
                }
                TokenEvent::Reasoning(s) => content_chunk(&id, created, &model_id, None, Some(s), include_usage, None),
                TokenEvent::ToolCall(delta) => tool_call_chunk(&id, created, &model_id, delta, include_usage),
                TokenEvent::PrefillDone { prompt_tokens: _ } => {
                    if let Some(ref log) = rlog {
                        let ttft_ms = arrived_at.elapsed().as_millis() as u64;
                        log.log(&crate::request_log::PrefillDoneEvent::now(
                            req_id.clone(), ttft_ms,
                        ));
                    }
                    continue;
                }
            };
            yield Ok(event);
        }

        match done_rx.await {
            Ok(Ok(outcome)) if matches!(outcome.finish_reason, FinishReason::CapacityExhausted) => {
                // #494 follow-up: capacity-exhausted in streaming mode. SSE
                // headers already flushed (role_chunk above), so we cannot
                // switch to an HTTP 503 — mirror the mid-stream error path:
                // emit an error-tagged terminal frame with a warning so the
                // client can distinguish "server at capacity" from a normal
                // length/stop finish. Capacity exhaustion fails at prefill
                // before any content token, so no partial output precedes this.
                let dummy_usage = Usage::default();
                let dummy_metrics = LaiathMetrics {
                    prefill_ms: 0, decode_ms: 0, decode_tps: 0.0,
                    decode_tps_sys: 0.0, sys_decode_active_ms: 0, sys_decode_tokens: 0,
                    server_ttft_ms: 0,
                    finish_reason_detail: "capacity_exhausted",
                    reasoning_tokens: None, content_tokens: None,
                    actual_prefill_tokens: 0,
                    cache_efficiency: 0.0,
                    expert_cache_hit_rate: 0.0,
                    warnings: vec![Warning {
                        code: "server_overloaded".to_string(),
                        value: serde_json::Value::String(
                            outcome.error_detail.clone().unwrap_or_else(|| {
                                "KV/GDN pool exhausted; request not served, retry shortly".to_string()
                            }),
                        ),
                    }],
                    histograms: None,
                    features: None,
                };
                yield Ok(final_chunk(
                    &id, created, &model_id, FinishReason::CapacityExhausted,
                    dummy_usage, false, dummy_metrics,
                ));
            }
            Ok(Ok(outcome)) => {
                if let Some(ref log) = rlog {
                    let total_ms = arrived_at.elapsed().as_millis() as u64;
                    log.log(&crate::request_log::RequestDoneEvent::now(
                        req_id.clone(), outcome.session_slot, outcome.completion_tokens, total_ms,
                        outcome.decode_ms, format!("{:?}", outcome.finish_reason),
                        plan.as_ref().and_then(|p| p.lineage_request_id.clone()),
                    ));
                }
                let usage = usage_from(&outcome);
                let mut metrics = metrics_from(&outcome);
                apply_plan(&mut metrics, plan.as_ref());
                // GAP-1: when the client opted in via
                // `stream_options.include_usage`, the real `usage` rides on
                // exactly ONE chunk — the trailing usage-only chunk (empty
                // choices[]) emitted after `final_chunk` and before `[DONE]`,
                // the OpenAI spec shape. In that case the `final_chunk` emits
                // an explicit `"usage": null` (field present, JSON null —
                // matching sglang/vllm) but still carries `laiath_metrics` +
                // `finish_reason` for benchmark tooling. Default case
                // (include_usage false/absent): unchanged — the real `usage`
                // stays on `final_chunk` (present, populated), no trailing chunk.
                yield Ok(final_chunk(
                    &id, created, &model_id, outcome.finish_reason, usage.clone(), include_usage, metrics,
                ));
                if include_usage {
                    yield Ok(usage_only_chunk(&id, created, &model_id, usage));
                }
            }
            Ok(Err(e)) => {
                metrics.record_request_failed();
                let msg = e.to_string();
                error!(msg, "chat job reported error");
                // Engine error mid-stream. SSE headers were already flushed when
                // role_chunk yielded, so we can't switch to an HTTP error frame.
                // Synthesise a cancelled-shaped final chunk for OpenAI wire
                // compatibility, but tag it as server_internal_error in
                // finish_reason_detail and surface the engine error string in
                // warnings[] so callers can distinguish this from a real
                // client-disconnect cancellation.
                let dummy_usage = Usage::default();
                let dummy_metrics = LaiathMetrics {
                    prefill_ms: 0, decode_ms: 0, decode_tps: 0.0,
                    decode_tps_sys: 0.0, sys_decode_active_ms: 0, sys_decode_tokens: 0,
                    server_ttft_ms: 0,
                    finish_reason_detail: "server_internal_error",
                    reasoning_tokens: None, content_tokens: None,
                    actual_prefill_tokens: 0,
                    cache_efficiency: 0.0,
                    expert_cache_hit_rate: 0.0,
                    warnings: vec![Warning {
                        code: "server_internal_error".to_string(),
                        value: serde_json::Value::String(msg),
                    }],
                    histograms: None,
                    features: None,
                };
                // Error path emits the dummy usage populated regardless of
                // include_usage (no trailing usage_only_chunk follows here),
                // keeping the error frame byte-identical to its pre-GAP-1
                // shape — pass include_usage=false so `usage` stays Set(..).
                yield Ok(final_chunk(
                    &id, created, &model_id, FinishReason::Cancelled,
                    dummy_usage, false, dummy_metrics,
                ));
            }
            Err(_) => {
                metrics.record_request_failed();
                error!("engine dropped oneshot mid-stream");
            }
        }

        yield done_event();
    };
    Sse::new(s).keep_alive(keep_alive())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn status_only_refused() -> Response {
    tracing::info!(event = "exec_plan_status_only_refused");
    ApiError::bad_request(
        "execution_plan status-only update (messages: []) is not supported by this backend; nothing was applied"
            .to_string(),
    )
    .into_response()
}

/// `stream: true` hint-only reply: the same payload as one SSE chunk
/// (`object: chat.completion.chunk`), then `[DONE]`.
fn plan_hint_sse(resp: &ChatCompletionResponse) -> Response {
    let mut v = serde_json::to_value(resp).unwrap_or_default();
    v["object"] = serde_json::Value::String("chat.completion.chunk".to_string());
    // A chunk carries `choices[].delta`, not `choices[].message`.
    if let Some(choices) = v.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for c in choices {
            if let Some(obj) = c.as_object_mut() {
                if let Some(m) = obj.remove("message") {
                    obj.insert("delta".to_string(), m);
                }
            }
        }
    }
    let s = stream! {
        yield Ok::<_, Infallible>(axum::response::sse::Event::default().data(v.to_string()));
        yield done_event();
    };
    (sse_stream_headers(), Sse::new(s)).into_response()
}

/// `(plan_id, tier, scope code)` of a plan that carries a hint update; `None` = no plan_id / no hint.
fn plan_hint_args(
    p: &crate::protocol::openai::execution_plan::ResolvedPlan,
) -> Option<(String, u8, u8)> {
    let id = p.plan_id.clone()?;
    let (tier, scope) = p.hint?;
    Some((id, tier, if scope == "SESSION" { 1 } else { 0 }))
}

/// 200 `chat.completion` for a hint-only update: one empty assistant message, usage 0/0/0,
/// `laiath_metrics.features` hint fields taken from the verb report.
fn plan_hint_response(
    model: &str,
    report: &serde_json::Value,
    plan: Option<&crate::protocol::openai::execution_plan::ResolvedPlan>,
) -> ChatCompletionResponse {
    let num = |k: &str| report.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    let ft = crate::engine::FeatureTrace {
        hint_tier_requested: num("tier_requested").min(255) as u8,
        hint_tier_applied: report
            .get("tier_applied")
            .and_then(|v| v.as_u64())
            .unwrap_or(255)
            .min(255) as u8,
        hint_p3_degraded_total: num("degraded_total"),
        pin_budget_bytes: num("pin_budget_bytes"),
        pinned_bytes: num("pinned_bytes"),
        ..Default::default()
    };
    let mut m = LaiathMetrics {
        prefill_ms: 0,
        decode_ms: 0,
        decode_tps: 0.0,
        decode_tps_sys: 0.0,
        sys_decode_active_ms: 0,
        sys_decode_tokens: 0,
        server_ttft_ms: 0,
        finish_reason_detail: FinishReason::Stop.as_detail(),
        reasoning_tokens: Some(0),
        content_tokens: Some(0),
        actual_prefill_tokens: 0,
        cache_efficiency: 0.0,
        expert_cache_hit_rate: 0.0,
        warnings: Vec::new(),
        histograms: None,
        features: serde_json::to_value(&ft).ok(),
    };
    apply_plan(&mut m, plan);
    ChatCompletionResponse {
        id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
        object: "chat.completion",
        created: now_epoch(),
        model: model.to_string(),
        choices: vec![Choice {
            index: 0,
            message: ResponseMessage {
                role: "assistant",
                content: String::new(),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: FinishReason::Stop,
            logprobs: None,
        }],
        usage: Usage::default(),
        laiath_metrics: m,
    }
}

/// Chat endpoint only: surface unrecognised-value warnings (no plan echo, no cache feedback).
fn apply_plan(
    m: &mut LaiathMetrics,
    plan: Option<&crate::protocol::openai::execution_plan::ResolvedPlan>,
) {
    let Some(p) = plan else { return };
    for (field, value) in &p.ignored {
        m.warnings.push(Warning {
            code: "execution_plan_value_ignored".to_string(),
            value: serde_json::json!({"field": field, "value": value}),
        });
    }
}

pub(crate) fn metrics_from(o: &Outcome) -> LaiathMetrics {
    let decode_secs = o.decode_ms as f64 / 1000.0;
    let decode_tps = if decode_secs > 0.0 {
        (o.content_tokens + o.reasoning_tokens) as f64 / decode_secs
    } else {
        0.0
    };
    // 2026-05-26 — System-level decode TPS. Denominator is the union
    // wall-clock the engine spent in any decode-class GPU call during
    // THIS request's decode phase (one batched kernel call counted
    // ONCE even when N sessions rode it). Numerator is the sum of
    // accepted-decode tokens across all concurrent sessions during
    // that same window. The two together describe the system's
    // engine-wide throughput as observed by this request — the right
    // number for "what's the engine achieving with N concurrent
    // sessions?" since per-request decode_tps only sees this slot's
    // own slice. Zero when no decode step ran (cancel mid-prefill).
    let decode_tps_sys = if o.sys_decode_active_ms > 0 {
        o.sys_decode_tokens as f64 / (o.sys_decode_active_ms as f64 / 1000.0)
    } else {
        0.0
    };
    LaiathMetrics {
        prefill_ms: o.prefill_ms,
        decode_ms: o.decode_ms,
        decode_tps,
        decode_tps_sys,
        sys_decode_active_ms: o.sys_decode_active_ms,
        sys_decode_tokens: o.sys_decode_tokens,
        server_ttft_ms: o.server_ttft_ms,
        finish_reason_detail: o.finish_reason.as_detail(),
        reasoning_tokens: Some(o.reasoning_tokens),
        content_tokens: Some(o.content_tokens),
        actual_prefill_tokens: o.actual_prefill_tokens,
        cache_efficiency: o.cache_efficiency,
        expert_cache_hit_rate: o.expert_cache_hit_rate,
        warnings: error_detail_warning(o).into_iter().collect(),
        histograms: o.histograms.clone(),
        features: serde_json::to_value(&o.features).ok(),
    }
}

/// Fixed prefix of the engine's spec take-failure detail. Second copy of the text built by
/// `spec_take_fail_detail` (laiath-engine/src/state.rs:2160); laiath-api has no dependency on
/// laiath-engine, so the prefix is matched here.
const SPEC_TAKE_FAIL_PREFIX: &str = "spec set take failed";

/// Fixed prefix of the engine's pool-exhaustion detail. Second copy of
/// `laiath-engine/src/state.rs` `KV_POOL_EXHAUSTED_PREFIX`; laiath-api has no dependency on
/// laiath-engine, so the prefix is matched here.
const KV_POOL_EXHAUSTED_PREFIX: &str = "kv pool exhausted";

/// An `Error` finish from a failed spec set take, or from a decode step that found no free KV block,
/// carries its `error_detail` to the client as a `request_error` warning; without it the reply
/// showed only `finish_reason: error`. Only those details are surfaced, so every other Error reply
/// (flag off included) stays byte-identical.
fn error_detail_warning(o: &Outcome) -> Option<Warning> {
    match (&o.finish_reason, &o.error_detail) {
        (FinishReason::Error, Some(d)) if d.starts_with(SPEC_TAKE_FAIL_PREFIX) => Some(Warning {
            code: "request_error".to_string(),
            value: serde_json::Value::String(d.clone()),
        }),
        (FinishReason::Error, Some(d)) if d.starts_with(KV_POOL_EXHAUSTED_PREFIX) => Some(Warning {
            code: "request_error".to_string(),
            value: serde_json::Value::String(d.clone()),
        }),
        _ => None,
    }
}

fn usage_from(o: &Outcome) -> Usage {
    Usage {
        prompt_tokens: o.prompt_tokens,
        completion_tokens: o.completion_tokens,
        total_tokens: o.prompt_tokens + o.completion_tokens,
        route: o.features.route.clone(),
        route_reason: o.features.route_reason.clone(),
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
// Tests (enable-thinking HLD, D1/D2)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this module's tests are pure
    // framework-level thinking-precedence/default-policy logic with no workload coupling --
    // `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

    use super::*;
    use crate::protocol::openai::schema::{ChatTemplateKwargs, Message, Thinking};
    use crate::protocol::thinking_policy::resolve_default_thinking;

    const THINKING_ARCH: &str = "qwen35moe";
    const NON_THINKING_ARCH: &str = "llama";

    fn ccr_min() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "m".into(),
            messages: vec![Message {
                role: "user".into(),
                content: Some("hi".into()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            stream_options: None,
            n: None,
            stop: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            priority: None,
            user: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            response_format: None,
            extras: None,
            execution_plan: None,
            prompt_offset_hint: None,
            prompt_offset_hints: None,
            prompt_tail_snapshot: None,
        }
    }

    /// Mirrors the two-step fold in `chat_completions` (explicit-intent fold
    /// BEFORE the 422 gate, per-arch default AFTER it): explicit top-level
    /// `thinking` > `chat_template_kwargs.enable_thinking` >
    /// `default_thinking(arch)`.
    fn apply_effective_thinking(req: &mut ChatCompletionRequest, arch: &str) {
        req.thinking = client_explicit_thinking(req);
        if req.thinking.is_none() {
            req.thinking = default_thinking(arch);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_on_for_thinking_arch_variants() {
        for env in [Some("on"), Some("ON"), Some("true"), Some("1")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                Some(Thinking::On),
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_none_for_unset_or_unrecognised_env_thinking_arch() {
        // #1402 C3: unset (and typo/unrecognised) env now DEFERS to the chat
        // template via key-omission (`None`), rather than forcing ON.
        for env in [None, Some("bogus")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                None,
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_off_variants() {
        for env in [Some("off"), Some("OFF"), Some("false"), Some("0")] {
            assert_eq!(
                resolve_default_thinking(env, THINKING_ARCH),
                Some(Thinking::Off),
                "env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn resolve_default_thinking_none_for_non_thinking_arch() {
        for env in [None, Some("on"), Some("off")] {
            assert_eq!(
                resolve_default_thinking(env, NON_THINKING_ARCH),
                None,
                "non-thinking arch must never get an injected default; env={env:?}"
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_lands_in_engine_extras() {
        let key = "engine.reasoning_effort";
        let get = |req: ChatCompletionRequest| {
            crate::engine_request::EngineRequest::from(req)
                .extras
                .and_then(|m| m.get(key).cloned())
        };
        // absent -> no key
        assert_eq!(get(ccr_min()), None);
        // kwargs only
        let mut req = ccr_min();
        req.chat_template_kwargs = Some(ChatTemplateKwargs {
            enable_thinking: None,
            reasoning_effort: Some("high".into()),
        });
        assert_eq!(get(req).as_deref(), Some("high"));
        // top-level wins over kwargs
        let mut req = ccr_min();
        req.reasoning_effort = Some("low".into());
        req.chat_template_kwargs = Some(ChatTemplateKwargs {
            enable_thinking: None,
            reasoning_effort: Some("high".into()),
        });
        assert_eq!(get(req).as_deref(), Some("low"));
        // a client extras copy is dropped when no typed field is set
        let mut req = ccr_min();
        req.extras = Some([(key.to_string(), "off".to_string())].into());
        assert_eq!(get(req), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn precedence_explicit_top_level_wins_over_kwargs() {
        let mut req = ccr_min();
        req.thinking = Some(Thinking::Off);
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        apply_effective_thinking(&mut req, THINKING_ARCH);
        assert_eq!(req.thinking, Some(Thinking::Off), "explicit thinking must not be overridden");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn precedence_kwargs_used_when_top_level_absent() {
        let mut req = ccr_min();
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        apply_effective_thinking(&mut req, THINKING_ARCH);
        assert_eq!(req.thinking, Some(Thinking::On));

        let mut req_off = ccr_min();
        req_off.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(false), reasoning_effort: None });
        apply_effective_thinking(&mut req_off, THINKING_ARCH);
        assert_eq!(req_off.thinking, Some(Thinking::Off));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn precedence_falls_back_to_default_when_both_absent() {
        let mut req = ccr_min();
        apply_effective_thinking(&mut req, THINKING_ARCH);
        assert_eq!(
            req.thinking,
            resolve_default_thinking(std::env::var("LAIATH_DEFAULT_THINKING").ok().as_deref(), THINKING_ARCH)
        );

        let mut req_non_thinking = ccr_min();
        apply_effective_thinking(&mut req_non_thinking, NON_THINKING_ARCH);
        assert!(
            req_non_thinking.thinking.is_none(),
            "non-thinking arch with no explicit/kwargs thinking must stay None"
        );
    }

    // Wiring check (D1): a request carrying ONLY
    // `chat_template_kwargs.enable_thinking=true` (arch qwen35moe) resolves
    // to `req.thinking = Some(Thinking::On)`, which `EngineRequest::from`
    // carries verbatim into `EngineRequest.thinking` -- the unmodified
    // `engine::merge_request_extras` (see `engine.rs`
    // `thinking_forwarded_as_engine_extras_kv`) then forwards that as the
    // `engine.thinking = "true"` KV. This test pins the surface half of
    // that chain (schema -> handler -> EngineRequest); the
    // EngineRequest -> engine.thinking KV half is covered by the existing,
    // untouched `engine.rs` test.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kwargs_only_enable_thinking_true_wires_to_engine_request_thinking_on() {
        let mut req = ccr_min();
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        apply_effective_thinking(&mut req, THINKING_ARCH);
        let er = crate::engine_request::EngineRequest::from(req);
        assert_eq!(er.thinking, Some(Thinking::On));
    }

    // ------------------------------------------------------------------
    // `client_explicit_thinking` (red-team FIX 1: gate-bypass regression)
    // ------------------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_top_level_wins_over_kwargs() {
        let mut req = ccr_min();
        req.thinking = Some(Thinking::Off);
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        assert_eq!(client_explicit_thinking(&req), Some(Thinking::Off));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_uses_kwargs_when_top_level_absent() {
        let mut req = ccr_min();
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        assert_eq!(client_explicit_thinking(&req), Some(Thinking::On));

        let mut req_off = ccr_min();
        req_off.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(false), reasoning_effort: None });
        assert_eq!(client_explicit_thinking(&req_off), Some(Thinking::Off));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_none_when_both_absent() {
        let req = ccr_min();
        assert_eq!(client_explicit_thinking(&req), None);
    }

    // CONFIRMED regression test (red-team FIX 1): a request with NO
    // top-level `thinking` but `chat_template_kwargs.enable_thinking:true`
    // must resolve to `Some(Thinking::On)` from `client_explicit_thinking` --
    // i.e. the exact value the 422 gate now inspects in `chat_completions`
    // (gate runs on `req.thinking` immediately after the
    // `client_explicit_thinking` fold, BEFORE `default_thinking` is ever
    // consulted). Before this fix, the kwargs branch was folded in AFTER the
    // gate, so the gate saw `None` and a `NON_THINKING_ARCH` (Gemma4) request
    // carrying only `chat_template_kwargs.enable_thinking:true` silently
    // bypassed the 422 and injected thinking-mode into an unsupported arch.
    // Contrast with `default_thinking(NON_THINKING_ARCH)`, which is `None`
    // (silent-request default never fires for a non-thinking arch) -- so the
    // only way `Some(Thinking::On)` reaches the gate for Gemma4 is via an
    // explicit client request on one of the two surfaces, exactly what this
    // test pins.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn regression_kwargs_only_enable_thinking_true_is_gated_for_non_thinking_arch() {
        let mut req = ccr_min();
        req.model = NON_THINKING_ARCH.to_string();
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });

        let explicit = client_explicit_thinking(&req);
        assert_eq!(
            explicit,
            Some(Thinking::On),
            "kwargs-only enable_thinking:true must surface as an explicit \
             request BEFORE the 422 gate, so a non-thinking arch rejects it"
        );
        let thinking_requested = matches!(explicit, Some(Thinking::On) | Some(Thinking::Budget(_)));
        assert!(thinking_requested, "gate's `thinking_requested` predicate must fire");
        assert!(
            !laiath_model::arches::supports_thinking(NON_THINKING_ARCH),
            "test fixture assumption: NON_THINKING_ARCH must not support thinking"
        );
        // Sanity: the per-arch default (consulted only AFTER the gate, and
        // only when the client made no explicit request) would NOT itself
        // have produced `Some(Thinking::On)` here -- confirming the bypass
        // could only have come from the unguarded kwargs fold, which is
        // exactly the regression this test guards against.
        assert_eq!(default_thinking(NON_THINKING_ARCH), None);
    }

    // Precedence sanity pinned by the fix: explicit top-level `thinking:false`
    // still wins over `chat_template_kwargs.enable_thinking:true` (top-level
    // wins), even though both are now folded before the gate.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn explicit_top_level_off_wins_over_kwargs_on_pre_gate() {
        let mut req = ccr_min();
        req.thinking = Some(Thinking::Off);
        req.chat_template_kwargs = Some(ChatTemplateKwargs { enable_thinking: Some(true), reasoning_effort: None });
        let explicit = client_explicit_thinking(&req);
        assert_eq!(explicit, Some(Thinking::Off));
        let thinking_requested = matches!(explicit, Some(Thinking::On) | Some(Thinking::Budget(_)));
        assert!(!thinking_requested, "Off must not be treated as a thinking request by the gate");
    }

    fn parsed(plan: serde_json::Value) -> crate::protocol::openai::execution_plan::ResolvedPlan {
        crate::protocol::openai::execution_plan::parse(&plan).expect("plan parses")
    }

    // R9 D24 D25: empty-messages rows. A plan with plan_id + hint yields verb args and a
    // 200-shaped empty completion (known or unknown plan report alike); no plan_id or no
    // hint keeps the 400 refusal.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn empty_messages_plan_hint_rows() {
        let with_id = parsed(serde_json::json!({
            "plan_id": "p1",
            "placement_hints": [{"action": "pin", "priority": 3, "share_scope": "SESSION"}],
        }));
        assert_eq!(plan_hint_args(&with_id), Some(("p1".to_string(), 3, 1)));

        let ok = serde_json::json!({"verb": "plan_hint", "applied": "ok", "tier_requested": 3,
            "tier_applied": 3, "degraded_total": 0, "pin_budget_bytes": 100, "pinned_bytes": 10});
        let unknown = serde_json::json!({"verb": "plan_hint", "applied": "unknown_plan",
            "tier_requested": 3, "tier_applied": 255, "degraded_total": 0,
            "pin_budget_bytes": 100, "pinned_bytes": 0});
        for report in [&ok, &unknown] {
            let r = plan_hint_response("m", report, Some(&with_id));
            let v = serde_json::to_value(&r).unwrap();
            assert_eq!(v["object"], "chat.completion");
            assert_eq!(v["choices"][0]["message"]["role"], "assistant");
            assert_eq!(v["choices"][0]["message"]["content"], "");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
            assert_eq!(v["usage"]["prompt_tokens"], 0);
            assert_eq!(v["usage"]["completion_tokens"], 0);
            assert_eq!(v["usage"]["total_tokens"], 0);
        }

        // no plan_id (hint only) and plan_id without hint: refused as before.
        let no_id = parsed(serde_json::json!({"placement_hints": [{"action": "evict"}]}));
        assert_eq!(plan_hint_args(&no_id), None);
        let no_hint = parsed(serde_json::json!({"plan_id": "p1"}));
        assert_eq!(plan_hint_args(&no_hint), None);
        assert_eq!(
            status_only_refused().status(),
            axum::http::StatusCode::BAD_REQUEST
        );
    }

    // A `stream: true` hint-only update replies as event-stream + [DONE].
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn empty_messages_plan_hint_stream_sse() {
        let report = serde_json::json!({"verb": "plan_hint", "applied": "ok", "tier_requested": 3,
            "tier_applied": 3, "degraded_total": 0, "pin_budget_bytes": 100, "pinned_bytes": 10});
        let resp = plan_hint_response("m", &report, None);
        let r = plan_hint_sse(&resp);
        let ct = r.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        assert!(ct.starts_with("text/event-stream"), "content-type {ct}");
        let bytes = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let datas: Vec<&str> = text.lines().filter_map(|l| l.strip_prefix("data:")).map(str::trim).collect();
        assert_eq!(datas.len(), 2, "{text}");
        let v: serde_json::Value = serde_json::from_str(datas[0]).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        assert!(v["choices"][0].get("message").is_none(), "{text}");
        assert_eq!(v["laiath_metrics"]["features"]["hint_tier_applied"], 3);
        assert_eq!(datas[1], "[DONE]");
    }

    // R7: the five hint fields appear in `laiath_metrics.features` (plan_hint report path and
    // the shared `metrics_from` path both serialise the whole FeatureTrace).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn features_hint_fields_serialized() {
        let report = serde_json::json!({"applied": "degraded", "tier_requested": 3,
            "tier_applied": 2, "degraded_total": 4, "pin_budget_bytes": 1000, "pinned_bytes": 500});
        let r = plan_hint_response("m", &report, None);
        let f = r.laiath_metrics.features.expect("features present");
        assert_eq!(f["hint_tier_requested"], 3);
        assert_eq!(f["hint_tier_applied"], 2);
        assert_eq!(f["hint_p3_degraded_total"], 4);
        assert_eq!(f["pin_budget_bytes"], 1000);
        assert_eq!(f["pinned_bytes"], 500);
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::protocol::openai::execution_plan::ResolvedPlan;

    fn outcome(decode_ms: u64, sys_ms: u64) -> Outcome {
        Outcome {
            prompt_tokens: 40, completion_tokens: 7, reasoning_tokens: 3, content_tokens: 4, prefill_ms: 11, decode_ms,
            server_ttft_ms: 5, sys_decode_active_ms: sys_ms, sys_decode_tokens: 20, finish_reason: FinishReason::Length,
            actual_prefill_tokens: 30, cache_efficiency: 0.25, expert_cache_hit_rate: 0.5, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0, matched_stop_sequence: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn plan_hint_and_usage_helpers() {
        // plan_hint_args: no plan_id / no hint -> None; SESSION -> 1, GLOBAL -> 0.
        let mut p = ResolvedPlan::default();
        assert_eq!(plan_hint_args(&p), None);
        p.plan_id = Some("plan-1".to_string());
        assert_eq!(plan_hint_args(&p), None);
        p.hint = Some((2, "SESSION"));
        assert_eq!(plan_hint_args(&p), Some(("plan-1".to_string(), 2, 1)));
        p.hint = Some((3, "GLOBAL"));
        assert_eq!(plan_hint_args(&p), Some(("plan-1".to_string(), 3, 0)));

        // apply_plan: None is a no-op; ignored entries become warnings.
        let mut m = metrics_from(&outcome(1000, 0));
        apply_plan(&mut m, None);
        assert!(m.warnings.is_empty());
        let mut plan = ResolvedPlan::default();
        plan.ignored.push(("workload.evict_policy".to_string(), "BOGUS".to_string()));
        apply_plan(&mut m, Some(&plan));
        assert_eq!(m.warnings.len(), 1);
        assert_eq!(m.warnings[0].code, "execution_plan_value_ignored");
        assert_eq!(m.warnings[0].value["field"], "workload.evict_policy");
        assert_eq!(m.warnings[0].value["value"], "BOGUS");

        // plan_hint_response: hint fields from the report, defaults when absent.
        let report = serde_json::json!({
            "tier_requested": 300, "tier_applied": 2, "degraded_total": 9,
            "pin_budget_bytes": 4096, "pinned_bytes": 1024
        });
        let r = plan_hint_response("mdl", &report, Some(&plan));
        assert_eq!(r.object, "chat.completion");
        assert!(r.id.starts_with("chatcmpl-"));
        assert_eq!(r.model, "mdl");
        assert_eq!(r.choices.len(), 1);
        assert_eq!(r.choices[0].message.content, "");
        assert_eq!(r.usage.total_tokens, 0);
        assert_eq!(r.laiath_metrics.warnings.len(), 1);
        let f = r.laiath_metrics.features.as_ref().expect("features");
        assert_eq!(f["hint_tier_requested"], 255);
        assert_eq!(f["hint_tier_applied"], 2);
        assert_eq!(f["hint_p3_degraded_total"], 9);
        assert_eq!(f["pin_budget_bytes"], 4096);
        assert_eq!(f["pinned_bytes"], 1024);
        let r2 = plan_hint_response("mdl", &serde_json::json!({}), None);
        let f2 = r2.laiath_metrics.features.as_ref().expect("features");
        assert_eq!(f2["hint_tier_applied"], 255);
        assert_eq!(f2["hint_tier_requested"], 0);
        assert!(r2.laiath_metrics.warnings.is_empty());

        // metrics_from: tps derived from decode_ms / sys window; zero when no decode time.
        let m1 = metrics_from(&outcome(1000, 2000));
        assert!((m1.decode_tps - 7.0).abs() < 1e-9);
        assert!((m1.decode_tps_sys - 10.0).abs() < 1e-9);
        assert_eq!(m1.prefill_ms, 11);
        assert_eq!(m1.reasoning_tokens, Some(3));
        assert_eq!(m1.content_tokens, Some(4));
        assert_eq!(m1.actual_prefill_tokens, 30);
        assert_eq!(m1.finish_reason_detail, "max_tokens_reached");
        let m0 = metrics_from(&outcome(0, 0));
        assert_eq!(m0.decode_tps, 0.0);
        assert_eq!(m0.decode_tps_sys, 0.0);
        // Only an Error finish with the spec take-failure detail surfaces it as one request_error
        // warning; any other detail, no detail, or a non-Error finish adds none.
        assert!(m0.warnings.is_empty());
        let mut oe = outcome(0, 0);
        oe.finish_reason = FinishReason::Error;
        assert!(metrics_from(&oe).warnings.is_empty());
        oe.error_detail = Some("q4m_batch admission refused: no free q4m row".into());
        assert!(metrics_from(&oe).warnings.is_empty());
        oe.error_detail = Some("decode failed: device error".into());
        assert!(metrics_from(&oe).warnings.is_empty());
        oe.error_detail = Some("spec set take failed: qwen_mtp pool empty at first_take (pool sizing bug)".into());
        let me = metrics_from(&oe);
        assert_eq!(me.warnings.len(), 1);
        assert_eq!(me.warnings[0].code, "request_error");
        assert!(me.warnings[0].value.as_str().unwrap_or("").contains("spec set take failed"));
        let mut ol = outcome(0, 0);
        ol.error_detail = Some("spec set take failed: qwen_mtp pool empty at resume (pool sizing bug)".into());
        assert!(metrics_from(&ol).warnings.is_empty());

        // usage_from.
        let u = usage_from(&outcome(1, 1));
        assert_eq!((u.prompt_tokens, u.completion_tokens, u.total_tokens), (40, 7, 47));
        assert_eq!((u.route, u.route_reason), (None, None));
        let mut routed = outcome(1, 1);
        routed.features.route = Some("df2_batch".into());
        routed.features.route_reason = Some("ok".into());
        let u = usage_from(&routed);
        assert_eq!((u.route.as_deref(), u.route_reason.as_deref()), (Some("df2_batch"), Some("ok")));

        // content_logprob_to_schema: lossy token repr, exact bytes, top-logprob bytes of the token text.
        let lp = content_logprob_to_schema(
            vec![0xE2, 0x82],
            -0.5,
            vec![("ab".to_string(), 1, -1.0), ("c".to_string(), 2, -2.0)],
        );
        assert_eq!(lp.token, "\u{FFFD}");
        assert_eq!(lp.bytes, Some(vec![0xE2, 0x82]));
        assert_eq!(lp.logprob, -0.5);
        assert_eq!(lp.top_logprobs.len(), 2);
        assert_eq!(lp.top_logprobs[0].token, "ab");
        assert_eq!(lp.top_logprobs[0].bytes, Some(b"ab".to_vec()));
        assert_eq!(lp.top_logprobs[1].logprob, -2.0);
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24a1_non_streaming_typeless_tool_delta_defaults_to_function() {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(8);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        tok_tx
            .send(TokenEvent::ToolCall(ToolCallDelta {
                index: 0,
                id: None,
                r#type: None,
                function: Some(FunctionCallDelta { name: Some("get_w".to_string()), arguments: Some("{}".to_string()) }),
            }))
            .await
            .unwrap();
        drop(tok_tx);
        let outcome = Outcome {
            prompt_tokens: 4, completion_tokens: 1, reasoning_tokens: 0, content_tokens: 0, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: FinishReason::Stop,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        };
        done_tx.send(Ok(outcome)).ok().unwrap();
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        // suppress_tool_extraction=true: only the structured delta path produces tool calls.
        let Json(resp) = non_streaming_response(
            "m".to_string(), tok_rx, done_rx, true, None, "req".to_string(), Instant::now(), metrics, None, "qwen35moe",
        )
        .await
        .unwrap_or_else(|_| panic!("non_streaming_response failed"));
        let v = serde_json::to_value(&resp).unwrap();
        let call = &v["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["type"], "function", "{v}");
        assert_eq!(call["id"], "");
        assert_eq!(call["function"]["name"], "get_w");
        assert_eq!(call["function"]["arguments"], "{}");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use crate::protocol::openai::schema::{FunctionCallDelta, ModelCard, ToolCallDelta};

    type Seen = (String, Vec<String>, Option<std::collections::HashMap<String, String>>);

    fn wp28k_outcome(reason: FinishReason) -> Outcome {
        Outcome {
            prompt_tokens: 4, completion_tokens: 2, reasoning_tokens: 0, content_tokens: 2, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: reason,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    #[test]
    fn error_detail_warning_kv_pool_exhausted() {
        let with = |reason: FinishReason, d: &str| {
            let mut o = wp28k_outcome(reason);
            o.error_detail = Some(d.to_string());
            o
        };
        let w = error_detail_warning(&with(
            FinishReason::Error,
            "kv pool exhausted during run_decode_step: x",
        ))
        .expect("pool exhaustion detail is surfaced");
        assert_eq!(w.code, "request_error");
        assert_eq!(w.value, serde_json::Value::String("kv pool exhausted during run_decode_step: x".to_string()));
        assert!(error_detail_warning(&with(FinishReason::Error, "other failure")).is_none());
        assert!(
            error_detail_warning(&with(FinishReason::CapacityExhausted, "kv pool exhausted: prefill")).is_none()
        );
    }

    fn wp28k_state(arch: &str, job_tx: std::sync::mpsc::Sender<Job>) -> AppState {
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
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn wp28k_req(json: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(json).expect("valid chat completion request")
    }

    fn wp28k_user(extra: serde_json::Value) -> serde_json::Value {
        let mut v = serde_json::json!({"model": "local", "messages": [{"role": "user", "content": "hi"}]});
        for (k, val) in extra.as_object().expect("object").iter() {
            v[k.as_str()] = val.clone();
        }
        v
    }

    // Stub engine thread: reports (model, roles, extras) of each chat job, answers PrefillDone + one token + Ok(done).
    fn wp28k_stub(
        rx: std::sync::mpsc::Receiver<Job>,
        seen: std::sync::mpsc::Sender<Seen>,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                let er = &c.engine_request;
                seen.send((er.model.clone(), er.messages.iter().map(|m| m.role.clone()).collect(), er.extras.clone()))
                    .ok();
                c.tok_tx.try_send(TokenEvent::PrefillDone { prompt_tokens: 4 }).unwrap();
                c.tok_tx.try_send(TokenEvent::Content("ok".to_string())).unwrap();
                drop(c.tok_tx);
                c.done.send(Ok(wp28k_outcome(FinishReason::Stop))).ok().unwrap();
            }
        })
    }

    async fn wp28k_text(resp: Response) -> String {
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        String::from_utf8(body.to_vec()).expect("utf8")
    }

    async fn wp28k_run(
        events: Vec<TokenEvent>,
        done: Option<Result<Outcome, ApiError>>,
    ) -> (mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>) {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(16);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        for e in events {
            tok_tx.send(e).await.unwrap();
        }
        drop(tok_tx);
        if let Some(d) = done {
            done_tx.send(d).ok().unwrap();
        }
        (tok_rx, done_rx)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28k_chat_validate_grammar_request_arms() {
        let schema = serde_json::json!({"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}});
        let named = serde_json::json!({"type": "function", "function": {"name": "f"}});
        let tool = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        // json_schema + a forced tool_choice: conflict.
        let r = wp28k_req(wp28k_user(serde_json::json!({"response_format": schema, "tool_choice": "required"})));
        assert!(matches!(validate_grammar_request(&r), Err(ApiError::GrammarConflict)));
        // Named function without a tools list: not found.
        let r = wp28k_req(wp28k_user(serde_json::json!({"tool_choice": named})));
        assert!(matches!(validate_grammar_request(&r), Err(ApiError::ToolNotFound(n)) if n == "f"));
        // Named function present in tools: accepted.
        let r = wp28k_req(wp28k_user(serde_json::json!({"tool_choice": named, "tools": tool})));
        assert!(validate_grammar_request(&r).is_ok());
        // json_schema alone and required alone are each fine.
        let r = wp28k_req(wp28k_user(serde_json::json!({"response_format": schema})));
        assert!(validate_grammar_request(&r).is_ok());
        let r = wp28k_req(wp28k_user(serde_json::json!({"tool_choice": "required"})));
        assert!(validate_grammar_request(&r).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_chat_completions_gates_refuse_before_engine() {
        let (tx, _rx) = std::sync::mpsc::channel::<Job>();
        let status = |r: &Response| r.status().as_u16();
        // Not ready flag: 503 even with an engine slot.
        let st = wp28k_state("qwen35", tx.clone());
        st.ready.store(false, std::sync::atomic::Ordering::SeqCst);
        let r = chat_completions(State(st), Json(wp28k_req(wp28k_user(serde_json::json!({}))))).await;
        assert_eq!(status(&r), 503);
        // Unknown model: 404.
        let st = wp28k_state("qwen35", tx.clone());
        let mut body = wp28k_user(serde_json::json!({}));
        body["model"] = serde_json::json!("nope");
        assert_eq!(status(&chat_completions(State(st), Json(wp28k_req(body))).await), 404);
        // llama: no thinking (top-level and via chat_template_kwargs). gemma4 thinking is admitted (gemma4_thinking_admitted).
        let st = wp28k_state("llama", tx.clone());
        for extra in [
            serde_json::json!({"thinking": true}),
            serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}}),
            serde_json::json!({"thinking": "high"}),
        ] {
            let r = chat_completions(State(st.clone()), Json(wp28k_req(wp28k_user(extra)))).await;
            assert_eq!(status(&r), 400);
        }
        // gemma4: tool calling is admitted (gemma4_tools_admitted); no vision.
        let st = wp28k_state("gemma4", tx.clone());
        let img = serde_json::json!({"model": "local", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}]});
        assert_eq!(status(&chat_completions(State(st), Json(wp28k_req(img))).await), 400);
        // An arch outside the logprobs allowlist refuses logprobs.
        let st = wp28k_state("other", tx.clone());
        let r = chat_completions(State(st), Json(wp28k_req(wp28k_user(serde_json::json!({"logprobs": true}))))).await;
        assert_eq!(status(&r), 400);
        // top_logprobs needs logprobs:true and is capped at 20.
        let st = wp28k_state("qwen35", tx.clone());
        let r = chat_completions(State(st.clone()), Json(wp28k_req(wp28k_user(serde_json::json!({"top_logprobs": 3}))))).await;
        assert_eq!(status(&r), 400);
        let r = chat_completions(
            State(st),
            Json(wp28k_req(wp28k_user(serde_json::json!({"logprobs": true, "top_logprobs": 21})))),
        )
        .await;
        assert_eq!(status(&r), 400);
        // Grammar conflict is refused at 422 before any engine work.
        let st = wp28k_state("qwen35", tx);
        let conflict = wp28k_user(serde_json::json!({
            "tool_choice": "required",
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}},
        }));
        assert_eq!(status(&chat_completions(State(st), Json(wp28k_req(conflict))).await), 422);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_tools_admitted() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel::<Seen>();
        let stub = wp28k_stub(rx, seen_tx);
        let st = wp28k_state("gemma4", tx);
        let tool = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        let r = chat_completions(State(st.clone()), Json(wp28k_req(wp28k_user(serde_json::json!({"tools": tool}))))).await;
        assert_eq!(r.status().as_u16(), 200);
        let v: serde_json::Value = serde_json::from_str(&wp28k_text(r).await).unwrap();
        assert_eq!(v["choices"][0]["message"]["content"], "ok");
        // The request reached the engine (the gate admitted tools).
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(st);
        drop(stub);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_thinking_admitted() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel::<Seen>();
        let stub = wp28k_stub(rx, seen_tx);
        let st = wp28k_state("gemma4", tx);
        let r = chat_completions(
            State(st.clone()),
            Json(wp28k_req(wp28k_user(serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}})))),
        )
        .await;
        assert_eq!(r.status().as_u16(), 200);
        // The request reached the engine (the gate admitted thinking).
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(st);
        drop(stub);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_chat_completions_execution_plan_arms() {
        let (tx, _rx) = std::sync::mpsc::channel::<Job>();
        let st = wp28k_state("qwen35", tx);
        let empty = |plan: serde_json::Value, stream: bool| {
            wp28k_req(serde_json::json!({"model": "local", "messages": [], "execution_plan": plan, "stream": stream}))
        };
        // execution_plan must be an object: 400.
        let r = chat_completions(State(st.clone()), Json(empty(serde_json::json!("x"), false))).await;
        assert_eq!(r.status().as_u16(), 400);
        // Empty messages + a plan with no hint: status-only refusal, 400.
        let r = chat_completions(State(st.clone()), Json(empty(serde_json::json!({}), false))).await;
        assert_eq!(r.status().as_u16(), 400);
        assert!(wp28k_text(r).await.contains("status-only"));
        // Empty messages + plan_id + a valid hint: dispatched to the cache verb; no engine root -> 503 (both stream modes).
        let plan = serde_json::json!({"plan_id": "p1", "placement_hints": [{"action": "pin", "priority": 2}]});
        for stream in [false, true] {
            let r = chat_completions(State(st.clone()), Json(empty(plan.clone(), stream))).await;
            assert_eq!(r.status().as_u16(), 503);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_chat_completions_stub_engine_profile_plan_and_log() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel::<Seen>();
        let stub = wp28k_stub(rx, seen_tx);
        let mut st = wp28k_state("qwen35", tx);
        let profile: crate::virtual_profiles::VirtualProfile =
            serde_json::from_value(serde_json::json!({"system": "be brief", "temperature": 0.1})).expect("profile");
        st.virtual_profiles = Arc::new(std::collections::HashMap::from([("prof".to_string(), profile)]));
        st.model_aliases = Arc::new(std::collections::HashMap::from([("alias".to_string(), "local".to_string())]));
        let log_path = std::env::temp_dir().join(format!("wp28k_chat_{}.jsonl", std::process::id()));
        st.request_log = Some(Arc::new(crate::request_log::RequestLogger::new(&log_path).expect("logger")));
        let tool = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);

        // Virtual profile: the profile system prompt is inserted as the first message; the model resolves to "local".
        let mut body = wp28k_user(serde_json::json!({"user": "sess-1", "tools": tool}));
        body["model"] = serde_json::json!("prof");
        let r = chat_completions(State(st.clone()), Json(wp28k_req(body))).await;
        assert_eq!(r.status().as_u16(), 200);
        let v: serde_json::Value = serde_json::from_str(&wp28k_text(r).await).unwrap();
        assert_eq!(v["model"], "prof");
        assert_eq!(v["choices"][0]["message"]["content"], "ok");
        let (model, roles, _) = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        assert_eq!(model, "local");
        assert_eq!(roles, vec!["system".to_string(), "user".to_string()]);

        // Alias + execution plan with a resolved policy and an ignored value (both ride extras / warnings).
        let plan = serde_json::json!({"workload": {"evict_policy": "LRU", "topology": "BOGUS"}});
        let mut body = wp28k_user(serde_json::json!({"execution_plan": plan}));
        body["model"] = serde_json::json!("alias");
        let r = chat_completions(State(st.clone()), Json(wp28k_req(body))).await;
        assert_eq!(r.status().as_u16(), 200);
        let v: serde_json::Value = serde_json::from_str(&wp28k_text(r).await).unwrap();
        let warns = v["laiath_metrics"]["warnings"].as_array().expect("warnings");
        assert!(warns.iter().any(|w| w["code"] == "execution_plan_value_ignored"), "{v}");
        let (_, _, extras) = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        let extras = extras.expect("extras");
        assert!(extras.values().any(|x| x == "RECENT"), "{extras:?}");

        // Streaming with include_usage: role chunk, usage-only chunk and [DONE].
        let body = wp28k_user(serde_json::json!({"stream": true, "stream_options": {"include_usage": true}}));
        let r = chat_completions(State(st), Json(wp28k_req(body))).await;
        assert_eq!(r.status().as_u16(), 200);
        let s = wp28k_text(r).await;
        assert!(s.contains("\"content\":\"ok\""), "{s}");
        assert!(s.contains("\"usage\""), "{s}");
        assert!(s.contains("[DONE]"), "{s}");
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        // The request log recorded start / prefill / done events.
        let logged = std::fs::read_to_string(&log_path).expect("request log");
        assert!(logged.lines().count() >= 3, "{logged}");
        let _ = std::fs::remove_file(&log_path);
        drop(stub);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_chat_completions_engine_dead() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        drop(rx);
        let st = wp28k_state("qwen35", tx);
        let r = chat_completions(State(st.clone()), Json(wp28k_req(wp28k_user(serde_json::json!({}))))).await;
        assert_eq!(r.status().as_u16(), ApiError::engine_dead().status_code());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_non_streaming_response_arms() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let log_path = std::env::temp_dir().join(format!("wp28k_ns_{}.jsonl", std::process::id()));
        let rlog = Some(Arc::new(crate::request_log::RequestLogger::new(&log_path).expect("logger")));
        let call = |rx: (mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>),
                    rlog: Option<Arc<crate::request_log::RequestLogger>>,
                    suppress: bool| {
            non_streaming_response("m".to_string(), rx.0, rx.1, suppress, rlog, "req".to_string(), Instant::now(), metrics.clone(), None, "qwen35moe")
        };

        // Reasoning + logprob content + XML tool call in content: tool call extracted, tag stripped, logprobs kept.
        let xml = "<tool_call><function=get_w><parameter=city>Paris</parameter></function></tool_call>";
        let events = vec![
            TokenEvent::PrefillDone { prompt_tokens: 4 },
            TokenEvent::Reasoning("thinking".to_string()),
            TokenEvent::ContentLogprob {
                text: "A".to_string(), token_id: 1, logprob: -0.5, top: vec![("A".to_string(), 1, -0.5)], bytes: b"A".to_vec(),
            },
            TokenEvent::Content(xml.to_string()),
        ];
        let Json(resp) = call(wp28k_run(events, Some(Ok(wp28k_outcome(FinishReason::Stop)))).await, rlog.clone(), false)
            .await
            .unwrap_or_else(|_| panic!("non_streaming_response failed"));
        let v = serde_json::to_value(&resp).unwrap();
        let msg = &v["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], "thinking", "{v}");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "get_w", "{v}");
        assert!(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap().contains("Paris"), "{v}");
        assert!(!msg["content"].as_str().unwrap().contains("<tool_call>"), "{v}");
        assert_eq!(v["choices"][0]["logprobs"]["content"][0]["token"], "A", "{v}");
        assert!(std::fs::metadata(&log_path).expect("log").len() > 0);
        let _ = std::fs::remove_file(&log_path);

        // suppress_tool_extraction keeps the raw tool-call text as content.
        let events = vec![TokenEvent::Content(xml.to_string())];
        let Json(resp) = call(wp28k_run(events, Some(Ok(wp28k_outcome(FinishReason::Stop)))).await, None, true)
            .await
            .unwrap_or_else(|_| panic!("non_streaming_response failed"));
        let v = serde_json::to_value(&resp).unwrap();
        assert!(v["choices"][0]["message"]["content"].as_str().unwrap().contains("<tool_call>"), "{v}");
        assert!(v["choices"][0]["message"]["tool_calls"].is_null(), "{v}");

        // A tool-call delta without a function is dropped (filter_map), leaving no tool_calls.
        let events = vec![TokenEvent::ToolCall(ToolCallDelta { index: 0, id: Some("c1".to_string()), r#type: None, function: None })];
        let Json(resp) = call(wp28k_run(events, Some(Ok(wp28k_outcome(FinishReason::Stop)))).await, None, false)
            .await
            .unwrap_or_else(|_| panic!("non_streaming_response failed"));
        let v = serde_json::to_value(&resp).unwrap();
        assert!(v["choices"][0]["message"]["tool_calls"].as_array().map_or(true, |a| a.is_empty()), "{v}");
        let events = vec![TokenEvent::ToolCall(ToolCallDelta {
            index: 0, id: Some("c2".to_string()), r#type: Some("function".to_string()),
            function: Some(FunctionCallDelta { name: None, arguments: None }),
        })];
        let Json(resp) = call(wp28k_run(events, Some(Ok(wp28k_outcome(FinishReason::Stop)))).await, None, true)
            .await
            .unwrap_or_else(|_| panic!("non_streaming_response failed"));
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["id"], "c2", "{v}");
        assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "", "{v}");

        // Error arms: engine error, dropped oneshot, capacity exhausted.
        let e = call(wp28k_run(vec![], Some(Err(ApiError::bad_request("boom")))).await, None, false).await;
        assert_eq!(e.err().map(|e| e.status_code()), Some(400));
        let e = call(wp28k_run(vec![], None).await, None, false).await;
        assert_eq!(e.err().map(|e| e.status_code()), Some(ApiError::engine_dead().status_code()));
        let e = call(wp28k_run(vec![], Some(Ok(wp28k_outcome(FinishReason::CapacityExhausted)))).await, None, false).await;
        assert_eq!(e.err().map(|e| e.status_code()), Some(ApiError::overloaded().status_code()));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp33b_non_streaming_failed_generate_is_http_error() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let call = |rx: (mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>)| {
            non_streaming_response("m".to_string(), rx.0, rx.1, false, None, "req".to_string(), Instant::now(), metrics.clone(), None, "qwen35moe")
        };
        let err_outcome = |tokens: u32, detail: Option<&str>| {
            let mut o = wp28k_outcome(FinishReason::Error);
            o.completion_tokens = tokens;
            o.content_tokens = tokens;
            o.error_detail = detail.map(str::to_string);
            o
        };
        let failed = || metrics.snapshot_session().requests_failed;

        // Error + 0 tokens + detail: 500, the body names the detail, the failed-request metric +1 (RT-439).
        let before = failed();
        let detail = "q4e_mtp: generate failed: qwen4exp prefill hc_combine_norm failed rc=-1";
        let e = call(wp28k_run(vec![], Some(Ok(err_outcome(0, Some(detail))))).await).await.err().expect("500");
        assert_eq!(e.status_code(), 500);
        assert!(e.to_string().contains(detail), "{e}");
        assert_eq!(failed(), before + 1);

        // AR-shaped decode-step failure (engine state.rs decode_step_failed: "<step>: <err>"): 500 (RT-429).
        let before = failed();
        let ar = "decode_step: kernel launch failed rc=-1";
        let e = call(wp28k_run(vec![], Some(Ok(err_outcome(0, Some(ar))))).await).await.err().expect("500");
        assert_eq!(e.status_code(), 500);
        assert!(e.to_string().contains(ar), "{e}");
        assert_eq!(failed(), before + 1);

        // Error + 0 tokens without a detail: 500 with the fallback text.
        let e = call(wp28k_run(vec![], Some(Ok(err_outcome(0, None)))).await).await.err().expect("500");
        assert_eq!(e.status_code(), 500);
        assert!(e.to_string().contains("engine error"), "{e}");

        // Error after earned tokens (q4e pool-exhausted-after-tokens, RT-423): 200, finish "error", no failed metric.
        let before = failed();
        let Json(resp) = call(wp28k_run(vec![], Some(Ok(err_outcome(3, Some("pool exhausted"))))).await)
            .await
            .unwrap_or_else(|_| panic!("partial Error must stay 200"));
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "error", "{v}");
        assert_eq!(failed(), before);

        // RT-434: Error with completion_tokens 0 but received text: 200, finish "error", content kept.
        let events = vec![TokenEvent::Content("abc".to_string())];
        let Json(resp) = call(wp28k_run(events, Some(Ok(err_outcome(0, Some("dflash2 round failed"))))).await)
            .await
            .unwrap_or_else(|_| panic!("received text must stay 200"));
        let v = serde_json::to_value(&resp).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "error", "{v}");
        assert_eq!(v["choices"][0]["message"]["content"], "abc", "{v}");
        assert_eq!(failed(), before);

        // CapacityExhausted + 0 tokens: 503 (existing arm).
        let mut cap = wp28k_outcome(FinishReason::CapacityExhausted);
        cap.completion_tokens = 0;
        let e = call(wp28k_run(vec![], Some(Ok(cap))).await).await.err().expect("503");
        assert_eq!(e.status_code(), 503);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_streaming_response_arms() {
        let metrics = Arc::new(crate::metrics::ServerMetrics::new(None));
        let log_path = std::env::temp_dir().join(format!("wp28k_st_{}.jsonl", std::process::id()));
        let rlog = Some(Arc::new(crate::request_log::RequestLogger::new(&log_path).expect("logger")));
        let run = |rx: (mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>),
                   rlog: Option<Arc<crate::request_log::RequestLogger>>,
                   include_usage: bool| {
            streaming_response("m".to_string(), include_usage, rx.0, rx.1, rlog, "req".to_string(), Instant::now(), metrics.clone(), None)
                .into_response()
        };

        // Every event kind, then a normal finish with a request log: chunks + final + usage-only + [DONE].
        let events = vec![
            TokenEvent::PrefillDone { prompt_tokens: 4 },
            TokenEvent::Reasoning("why".to_string()),
            TokenEvent::ContentLogprob {
                text: "A".to_string(), token_id: 1, logprob: -0.5, top: vec![("A".to_string(), 1, -0.5)], bytes: b"A".to_vec(),
            },
            TokenEvent::ToolCall(ToolCallDelta {
                index: 0, id: Some("c1".to_string()), r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta { name: Some("f".to_string()), arguments: Some("{}".to_string()) }),
            }),
        ];
        let s = wp28k_text(run(wp28k_run(events, Some(Ok(wp28k_outcome(FinishReason::Stop)))).await, rlog, true)).await;
        assert!(s.contains("\"reasoning_content\":\"why\""), "{s}");
        assert!(s.contains("\"logprobs\""), "{s}");
        assert!(s.contains("\"name\":\"f\""), "{s}");
        assert!(s.contains("\"finish_reason\":\"stop\""), "{s}");
        assert!(s.contains("[DONE]"), "{s}");
        assert!(std::fs::metadata(&log_path).expect("log").len() > 0);
        let _ = std::fs::remove_file(&log_path);

        // Capacity exhausted: error-tagged terminal frame carrying the server_overloaded warning.
        let s = wp28k_text(run(wp28k_run(vec![], Some(Ok(wp28k_outcome(FinishReason::CapacityExhausted)))).await, None, false)).await;
        assert!(s.contains("capacity_exhausted") && s.contains("server_overloaded"), "{s}");
        // Engine error mid-stream: synthesized cancelled frame tagged server_internal_error.
        let s = wp28k_text(run(wp28k_run(vec![], Some(Err(ApiError::bad_request("boom")))).await, None, false)).await;
        assert!(s.contains("server_internal_error") && s.contains("[DONE]"), "{s}");
        // Dropped oneshot: stream still terminates with [DONE] and no finish_reason frame.
        let s = wp28k_text(run(wp28k_run(vec![], None).await, None, false)).await;
        assert!(s.contains("[DONE]") && !s.contains("\"finish_reason\":\"stop\""), "{s}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_plan_hint_sse_is_one_chunk_then_done() {
        let r = plan_hint_response("mdl", &serde_json::json!({"tier_applied": 2}), None);
        let resp = plan_hint_sse(&r);
        let s = wp28k_text(resp).await;
        assert!(s.contains("chat.completion.chunk"), "{s}");
        assert!(s.contains("\"delta\""), "{s}");
        assert!(!s.contains("\"message\""), "{s}");
        assert!(s.contains("[DONE]"), "{s}");
    }
}
