// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (handler routing / request validation) and have no workload coupling
// — `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! `POST /v1/messages` — Anthropic Messages API handler.
//!
//! Validates → resolves model alias → translates MessagesRequest →
//! ChatCompletionRequest → submits ChatJob → streams or collects tokens.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use async_stream::stream;
use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{sse::Sse, IntoResponse, Response};
use axum::Json;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use tracing::{info, warn};

use crate::engine::{ChatJob, Job, Outcome, TokenEvent, TOK_CHANNEL_CAPACITY};
use crate::engine_request::EngineRequest;
use crate::image_fetch::{resolve_anthropic_document_urls, resolve_anthropic_image_urls};
use crate::protocol::capability_gate::{require_capability, ArchCaps, CapId};
use crate::protocol::degrade::{apply_degrade_header, report_request_degrades, DegradeSink};
use crate::protocol::openai::handler::metrics_from;
use crate::protocol::openai::schema::Warning;
use crate::protocol::anthropic::schema::{
    validate_document_blocks, validate_image_blocks, validate_messages, AnthropicUsage,
    MessageContent, MessagesRequest, MessagesResponse, ResponseContentBlock, StopReason,
};
use crate::protocol::openai::sse::{keep_alive, sse_stream_headers};
use crate::state::AppState;

/// Signature marker attached to a thinking-block / signature_delta event.
///
/// NOT a cryptographic attestation — Anthropic's own
/// `RedactedThinkingBlock` carries a genuine server-side signature, but
/// LAIATH does not sign its thinking output. The literal `"laiath-unsigned"`
/// (red-team RT2d, rename from the earlier `"laiath-local"`) makes the
/// absence of an attestation explicit on the wire. See K-043 (no successor doc — issue #1192) §2.2.
const UNSIGNED_SIGNATURE: &str = "laiath-unsigned";

/// `metrics_from` warnings (e.g. the spec set take-failure `request_error`) come first, the
/// request-level soft warnings after; neither overwrites the other.
fn metrics_with_request_warnings(
    o: &Outcome,
    warnings: Vec<Warning>,
) -> crate::protocol::openai::schema::LaiathMetrics {
    let mut metrics = metrics_from(o);
    metrics.warnings.extend(warnings);
    metrics
}

/// Build the warnings list surfaced on `laiath_metrics.warnings[]` for a
/// given Anthropic request (ADR-ANTH-5 + red-team RT1b / RT8a). Emits a
/// WARN log once per request for each warning code so operators see the
/// silent-ignore condition.
///
/// Warning codes currently surfaced:
/// - `budget_tokens_ignored` — thinking budget was requested but v1 only
///   honours the overall `max_tokens` limit. Gated on
///   `type == "enabled" && budget_tokens > 0` (red-team RT8a); since the
///   serde validator already rejects non-"enabled" types (RT1a) this
///   effectively reduces to `budget_tokens > 0`, but we write the check
///   defensively.
/// - `metadata_ignored` — the `metadata` object is accepted but not
///   used (red-team RT1b). Emitted when the object is non-null and has
///   at least one key.
/// - `cache_control_ignored` — a content block requested a specific
///   `cache_control` breakpoint. The specific requested position is NOT
///   honoured (LAIATH's radix prefix cache reuses KV at its own
///   chunk-boundary granularity, not an arbitrary block boundary), so the
///   warning code name is kept (issue #1100). However, unlike
///   `stop_sequences_ignored` above, this is not a pure no-op: LAIATH's
///   radix cache is always-on regardless of the client hint, and any
///   automatic prefix reuse that does occur this turn is reported
///   honestly via `usage.cache_read_input_tokens` /
///   `usage.cache_creation_input_tokens` on the response (see
///   `AnthropicUsage` doc comments in `schema.rs`).
///
/// `stop_sequences[]` is no longer surfaced here (issue #1100 gap #4):
/// it is now enforced in `engine::dll_path::drive_request`
/// (API-layer text matching against the accumulated output), so warning
/// that it's "ignored" would be a lie about the request.
fn collect_request_warnings(req: &MessagesRequest) -> Vec<Warning> {
    let mut out: Vec<Warning> = Vec::new();
    // budget_tokens is mapped to Thinking::Budget(Tokens(N)) here
    // (translate_to_chat_request) and forwarded to the engine as the
    // `engine.thinking_budget` extras KV — see `merge_request_extras` in
    // `laiath-api/src/engine.rs`, which is where it's actually enforced
    // (force-closes `</think>` once the reasoning-token budget is spent;
    // `laiath-engine/src/state.rs` `note_reasoning_token` /
    // `take_forced_think_close`). The `budget_tokens_ignored` warning is
    // therefore no longer emitted. Left as a comment so a future
    // regression that drops the translation is easier to spot.
    if let Some(ref meta) = req.metadata {
        let non_empty_object = meta
            .as_object()
            .map(|m| !m.is_empty())
            .unwrap_or(false);
        if non_empty_object {
            warn!("anthropic: metadata accepted but not propagated in v1");
            // Issue #1100 follow-up: telemetry-only observability. `metadata`
            // never influences generation/routing/caching (see the warning
            // above), but right now it's fully discarded -- not even visible
            // in logs. Surface it as a structured field on a plain `info!`
            // event so operators can correlate requests (e.g. by
            // `user_id`) without changing any behavior. Serialized to a
            // string because `tracing` event fields must be primitive
            // (str/int/bool) -- there's no established pattern anywhere in
            // this crate for attaching a raw `serde_json::Value` as a
            // structured field, so `%`-display a `to_string()` instead,
            // matching how `count = cache_hits.len()` above already attaches
            // structured fields to a log macro.
            if let Ok(meta_json) = serde_json::to_string(meta) {
                info!(metadata = %meta_json, "anthropic: request metadata (telemetry-only, not used in generation)");
            }
            out.push(Warning {
                code: "metadata_ignored".to_string(),
                value: meta.clone(),
            });
        }
    }
    // 2026-04-23: tools + tool_choice flow through on BOTH non-streaming
    // and streaming /v1/messages (translate_to_engine_request → engine →
    // tool_use blocks). There is no streaming+tools rejection guard in the
    // `messages` handler, so no soft warning is emitted for that case.
    // R5.b / R5.c — cache_control + image/audio block scanner. Walks
    // req.messages[].content[] directly (plan.md §5 forbids calling
    // `to_plain_text` twice and forbids reordering past
    // `translate_to_chat_request`).
    let (cache_hits, image_hits) = scan_message_blocks(
        &req.messages,
        crate::protocol::anthropic::schema::resolve_anthropic_hint(req).mapped_breakpoint,
    );
    if !cache_hits.is_empty() {
        warn!(
            count = cache_hits.len(),
            "anthropic: cache_control breakpoint(s) accepted but the specific requested \
             position is not honoured -- LAIATH's radix prefix cache reuses KV at its own \
             chunk-boundary granularity, always-on, independent of client hints. Any reuse \
             that does occur is still reported honestly via usage.cache_read_input_tokens \
             (see AnthropicUsage docs)."
        );
        out.push(Warning {
            code: "cache_control_ignored".to_string(),
            value: serde_json::Value::Array(cache_hits),
        });
    }
    if !image_hits.is_empty() {
        warn!(
            count = image_hits.len(),
            "anthropic: image/audio content blocks accepted but not processed in v1"
        );
        out.push(Warning {
            code: "image_input_ignored".to_string(),
            value: serde_json::Value::Array(image_hits),
        });
    }
    out
}

/// R5.b / R5.c scanner. Walks block-list `content[]` entries only — the
/// plain-string variant trivially carries none of these fields. Single
/// pass; called exactly once per request from `collect_request_warnings`.
fn scan_message_blocks(
    messages: &[crate::protocol::anthropic::schema::AnthropicMessage],
    mapped_breakpoint: Option<(usize, usize)>,
) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    let mut cache_hits: Vec<serde_json::Value> = Vec::new();
    let mut image_hits: Vec<serde_json::Value> = Vec::new();
    for (mi, m) in messages.iter().enumerate() {
        if let MessageContent::Blocks(blocks) = &m.content {
            for (bi, block) in blocks.iter().enumerate() {
                if let Some(cc) = block.cache_control() {
                    // A breakpoint mapped onto the prompt-offset hint is honoured, not ignored.
                    if mapped_breakpoint != Some((mi, bi)) {
                        cache_hits.push(json!({
                            "message_index": mi,
                            "block_index": bi,
                            "cache_control": cc,
                        }));
                    }
                }
                if block.is_image_or_audio() {
                    image_hits.push(json!({
                        "message_index": mi,
                        "block_index": bi,
                        "type": block.block_type().unwrap_or(""),
                    }));
                }
            }
        }
    }
    (cache_hits, image_hits)
}

// ---------------------------------------------------------------------------
// Handler entry point
// ---------------------------------------------------------------------------

/// Route entry for `/v1/messages`: a `priority` parse error is HTTP 400
/// `invalid_request_error` in the Anthropic envelope; other rejections keep axum's status.
pub async fn messages_route(
    state: State<AppState>,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    match body {
        Ok(json) => messages(state, json).await,
        Err(JsonRejection::JsonDataError(e))
            if crate::protocol::priority::is_priority_error(&e.body_text()) =>
        {
            anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &e.body_text())
        }
        Err(rejection) => rejection.into_response(),
    }
}

pub async fn messages(
    State(state): State<AppState>,
    Json(mut req): Json<MessagesRequest>,
) -> Response {
    // 0. Validate messages[] (red-team RT3a + RT3b). Empty array, a
    //    role: "system" inside messages[], a non-user/assistant role, or
    //    consecutive same-role entries all return 400 invalid_request_error
    //    per the Anthropic wire contract.
    if let Err(msg) = validate_messages(&req.messages) {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &msg);
    }

    // 0a. Validate `type: "image"` content blocks (Phase 5a). Only
    //     `source.type == "base64"` is supported; `source.type == "url"`
    //     (a remote fetch) is a 400 -- no network fetch happens in this
    //     crate.
    if let Err(msg) = validate_image_blocks(&req.messages) {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &msg);
    }

    // 0b. Validate `type: "document"` content blocks (issue #1100 gap
    //     #5). `source.type == "text"` and `source.type == "base64"`
    //     (including full PDF-page rendering) are fully validated here;
    //     `source.type == "url"` is only shape-checked -- the async fetch
    //     happens below at step 3c, mirroring images.
    if let Err(msg) = validate_document_blocks(&req.messages) {
        return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &msg);
    }

    // 1. Resolve model: virtual profiles → aliases → physical ID.
    //    Virtual profile overrides are not applied here because the Anthropic
    //    handler has its own translate_to_chat_request pipeline. If a virtual
    //    profile match is found, the physical ID is extracted and the profile
    //    overrides would need to be applied post-translation (future work for
    //    the Anthropic surface — for now, virtual profiles resolve the model
    //    name but sampling overrides are only applied on the OpenAI surface).
    let resolved = match state.resolve_model_unified(&req.model) {
        Some((physical_id, _profile)) => physical_id,
        None => {
            return anthropic_error(
                StatusCode::NOT_FOUND,
                "not_found_error",
                &format!("model `{}` not found", req.model),
            );
        }
    };

    // 2. Engine must be ready
    let Some(engine) = state.engine() else {
        return anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "engine not ready",
        );
    };
    if !state.is_ready() {
        return anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "engine not ready",
        );
    }

    // 3. Collect soft warnings (ADR-ANTH-5) before the request moves.
    let warnings = collect_request_warnings(&req);

    // 3a. 422 gate: tools / thinking against archs that don't support them.
    // Anthropic uses 400 + invalid_request_error shape (no 422 in the spec
    // matrix), so emit those instead of OpenAI's 422. Matches the OpenAI
    // surface in semantics. See `laiath_model::arches::supports_tools` /
    // `supports_thinking`.
    let tools_present = req.tools.as_ref()
        .map(|v| !v.is_null() && !matches!(v, serde_json::Value::Array(a) if a.is_empty()))
        .unwrap_or(false);
    if tools_present {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::ToolCalling) {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &e.to_string());
        }
    }
    // D1/D2 fix (enable-thinking HLD), mirroring the OpenAI handler's
    // `client_explicit_thinking` + `default_thinking` ordering (required by
    // a red-team finding there -- replicated here so the Anthropic surface
    // can't regress the same way): fold the CLIENT's EXPLICIT thinking
    // intent BEFORE the 422 gate, so `thinking:{type:"enabled"}` on a
    // non-thinking arch still rejects. `Thinking::Off` (from
    // `thinking:{type:"disabled"}`) is treated as not-requested, matching
    // the OpenAI surface's backwards-compatible meaning.
    let explicit_thinking = client_explicit_thinking(&req);
    let thinking_requested = matches!(
        explicit_thinking,
        Some(crate::protocol::openai::schema::Thinking::On)
        | Some(crate::protocol::openai::schema::Thinking::Budget(_))
    );
    if thinking_requested {
        if let Err(e) = require_capability(&ArchCaps(&engine.arch), CapId::Thinking) {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", &e.to_string());
        }
    }

    // D2/#1402 C3: per-arch default policy (shared with the OpenAI handler
    // via `crate::protocol::thinking_policy`), applied ONLY when the client
    // made no explicit request. Gated by `supports_thinking`, so this can
    // never itself trigger a 400 for a non-thinking arch. With env unset it
    // now resolves to `None` (defer to the chat template via key-omission)
    // rather than a forced `Some(Thinking::On)`.
    let effective_thinking = explicit_thinking
        .or_else(|| crate::protocol::thinking_policy::default_thinking(&engine.arch));

    let streaming = req.stream.unwrap_or(false);

    // 3b. #1037: resolve every remote `image.source.type: "url"` block into
    //     an inline `ContentPart::Image` before translation. Must run
    //     AFTER `validate_image_blocks` (step 0a, which only shape-checks)
    //     and BEFORE the request is translated into an `EngineRequest` --
    //     `ContentPart::ImageUrl` must never reach `build_engine_request`.
    if let Err(e) = resolve_anthropic_image_urls(&mut req.messages).await {
        let (status, ty, msg) = api_error_to_anthropic(&e);
        return anthropic_error(status, ty, &msg);
    }

    // 3c. #1100 gap #5: same as 3b, but for `document.source.type: "url"`
    //     blocks -- resolves into an inline base64 `application/pdf`
    //     block before translation. Must run AFTER `validate_document_blocks`
    //     (step 0b) and BEFORE `EngineRequest` translation.
    if let Err(e) = resolve_anthropic_document_urls(&mut req.messages).await {
        let (status, ty, msg) = api_error_to_anthropic(&e);
        return anthropic_error(status, ty, &msg);
    }

    // 4. Translate Anthropic request → EngineRequest. The handler
    //    pre-resolves req.model to the local physical id so the
    //    `From<MessagesRequest>` impl can stay aliasing-free (matches
    //    OpenAI's `From<ChatCompletionRequest>` shape).
    let orig_model = std::mem::replace(&mut req.model, resolved);
    let mut engine_req: EngineRequest = req.into();
    // Overwrite whatever `translate_messages_request` derived from
    // `req.thinking` (which is `None` when the client omitted it) with the
    // effective value computed above -- this is what actually carries the
    // D2 per-arch default through to the engine.
    engine_req.thinking = effective_thinking;

    // 4. Submit job to engine thread
    let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
    let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, crate::error::ApiError>>();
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
        return anthropic_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            "engine thread not accepting jobs",
        );
    }

    if streaming {
        // R5.d (§3.7.3/§3.7.4): proxy-safe SSE headers (symmetric with OpenAI).
        apply_degrade_header(
            &degrade_sink,
            (sse_stream_headers(), streaming_response(orig_model, warnings, tok_rx, done_rx, state.metrics.clone())).into_response(),
        )
    } else {
        apply_degrade_header(
            &degrade_sink,
            non_streaming_response(orig_model, warnings, tok_rx, done_rx, state.metrics.clone()).await,
        )
    }
}

/// Client's EXPLICIT thinking intent from the Anthropic `thinking` field.
/// Mirrors `openai::handler::client_explicit_thinking` (same D1 fix): the
/// Anthropic surface has only one thinking-intent field (no
/// `chat_template_kwargs` equivalent), so this is just
/// `thinking_config_to_engine` applied to `req.thinking`, returning `None`
/// when the client omitted it. Callers apply the per-arch `default_thinking`
/// separately, and only AFTER the 400 gate, so an injected default can
/// never itself trigger a spurious rejection.
fn client_explicit_thinking(
    req: &MessagesRequest,
) -> Option<crate::protocol::openai::schema::Thinking> {
    req.thinking
        .as_ref()
        .map(crate::protocol::anthropic::schema::thinking_config_to_engine)
}

// ---------------------------------------------------------------------------
// Non-streaming path
// ---------------------------------------------------------------------------

async fn non_streaming_response(
    model: String,
    warnings: Vec<Warning>,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, crate::error::ApiError>>,
    metrics: Arc<crate::metrics::ServerMetrics>,
) -> Response {
    let mut thinking_parts: Vec<String> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();
    // Accumulate tool-call deltas (OpenAI frame format) into complete blocks
    // that can be re-emitted as Anthropic `tool_use` content blocks.
    // Key: delta.index.
    let mut tool_acc: std::collections::BTreeMap<u32, ToolUseAccum> = std::collections::BTreeMap::new();

    while let Some(ev) = tok_rx.recv().await {
        match ev {
            TokenEvent::Reasoning(t) => thinking_parts.push(t),
            TokenEvent::Content(t) => text_parts.push(t),
            // Anthropic has no logprobs surface — treat as plain content text.
            TokenEvent::ContentLogprob { text, .. } => text_parts.push(text),
            TokenEvent::ToolCall(delta) => {
                let entry = tool_acc.entry(delta.index).or_default();
                if let Some(id) = delta.id {
                    entry.id = Some(id);
                }
                if let Some(func) = delta.function {
                    if let Some(name) = func.name {
                        entry.name = Some(name);
                    }
                    if let Some(args_fragment) = func.arguments {
                        entry.arguments.push_str(&args_fragment);
                    }
                }
            }
            // Non-stream assembly reads `prompt_tokens` from `outcome` — the
            // signal is only wire-relevant for the streaming path.
            TokenEvent::PrefillDone { .. } => {}
        }
    }

    let outcome = match done_rx.await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            metrics.record_request_failed();
            // Map ApiError variants to Anthropic-shaped errors. Client
            // errors (grammar_compile_failed, tool_not_found,
            // grammar_conflict, bad_request) become 400
            // invalid_request_error so the client can surface a useful
            // message; server errors stay as 5xx overloaded_error.
            let (status, ty, msg) = api_error_to_anthropic(&e);
            return anthropic_error(status, ty, &msg);
        }
        Err(_) => {
            metrics.record_request_failed();
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "overloaded_error",
                "engine error",
            );
        }
    };

    let mut content: Vec<ResponseContentBlock> = Vec::new();
    if !thinking_parts.is_empty() {
        content.push(ResponseContentBlock::Thinking {
            thinking: thinking_parts.join(""),
            signature: UNSIGNED_SIGNATURE.to_string(),
        });
    }
    // Red-team RT2b: elide the trailing empty text block when the model
    // produced thinking-only output. Keep the empty text block only when
    // the response has NO other content (text + tool_use both absent).
    let text_combined = text_parts.join("");
    let has_tool_use = !tool_acc.is_empty();
    if !text_combined.is_empty() || (content.is_empty() && !has_tool_use) {
        content.push(ResponseContentBlock::Text { text: text_combined });
    }
    // Emit accumulated tool_use blocks in index order.
    for (_, acc) in tool_acc {
        if let Some(block) = acc.into_block() {
            content.push(block);
        }
    }

    // ADR-ANTH-5: surface request-level soft warnings alongside the timings.
    let metrics = metrics_with_request_warnings(&outcome, warnings);
    let resp = MessagesResponse {
        id: format!("msg-{}", Uuid::new_v4().simple()),
        r#type: "message",
        role: "assistant",
        content,
        model,
        // #1100 gap #4: a matched stop sequence takes precedence over the
        // generic `finish_reason` mapping (which the driver already
        // normalized to `Stop` for this case — see
        // `engine::dll_path::drive_request`).
        stop_reason: if outcome.matched_stop_sequence.is_some() {
            StopReason::StopSequence
        } else {
            StopReason::from(outcome.finish_reason)
        },
        stop_sequence: outcome.matched_stop_sequence.clone(),
        usage: AnthropicUsage {
            input_tokens: outcome.prompt_tokens,
            output_tokens: outcome.content_tokens + outcome.reasoning_tokens,
            // #1100: cache_read/cache_creation reporting for LAIATH's
            // always-on radix prefix cache (see `AnthropicUsage` doc
            // comments in schema.rs). Derivation:
            //   cache_read_input_tokens     = prompt_tokens - actual_prefill_tokens
            //   cache_creation_input_tokens = actual_prefill_tokens
            // `actual_prefill_tokens` is "oMLX convention: prompt_tokens -
            // cached_tokens" (engine.rs Outcome doc), so
            // `prompt_tokens - actual_prefill_tokens` IS `cached_tokens`
            // (the reused portion) by construction.
            //
            // Cold request (no cache hit at all): actual_prefill_tokens ==
            // prompt_tokens → cache_read = 0, cache_creation = prompt_tokens.
            // This intentionally claims the *entire* cold prompt as
            // "cache creation", which is semantically honest for LAIATH
            // (radix caches the full prefill for future reuse) even though
            // it diverges from real Anthropic's opt-in-only cache_control
            // semantics -- documented divergence, not a bug.
            cache_read_input_tokens: outcome.prompt_tokens.saturating_sub(outcome.actual_prefill_tokens),
            cache_creation_input_tokens: outcome.actual_prefill_tokens,
        },
        // ADR-ANTH-1: sibling of `usage`, not nested — matches K-037 (openai-api-support — deleted, no replacement, issue #1177) shape.
        laiath_metrics: metrics,
    };
    Json(resp).into_response()
}

// ---------------------------------------------------------------------------
// Streaming path
// ---------------------------------------------------------------------------

/// State machine for tracking which content block is open.
enum BlockState {
    /// No block opened yet.
    Start,
    /// Thinking block (index 0) is open.
    InThinking,
    /// Text block is open at the given index (0 if no thinking, 1 if after thinking).
    InText(u32),
    /// Tool-use block is open at the given index.
    InToolUse(u32),
}

fn streaming_response(
    model: String,
    warnings: Vec<Warning>,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, crate::error::ApiError>>,
    metrics: Arc<crate::metrics::ServerMetrics>,
) -> Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, Infallible>> + Send + 'static>
{
    use crate::protocol::anthropic::sse;
    let msg_id = format!("msg-{}", Uuid::new_v4().simple());

    let s = stream! {
        // Red-team RT2a: DELAY `message_start` until the engine signals
        // `PrefillDone` with the authoritative `prompt_tokens` count, so
        // the wire frame ships with `usage.input_tokens = <real>` rather
        // than 0. The engine guarantees PrefillDone arrives exactly once,
        // before any Content/Reasoning token.
        //
        // Non-stream path unchanged (it reads prompt_tokens from
        // `Outcome` after the done-channel resolves).
        let mut block = BlockState::Start;
        let mut started = false;
        // Tracks the next free content_block index. Text/thinking blocks
        // and tool_use blocks share the same monotonic index space (the
        // Anthropic SSE wire contract).
        let mut next_block_idx: u32 = 0;
        // Per-tool-call state: maps the engine's `delta.index` (the
        // OpenAI tool_call index) to the Anthropic content_block index
        // we opened for it. The engine may interleave token deltas
        // across multiple tool calls (`delta.index=0,1,2,...`); we open
        // one Anthropic content_block per distinct OpenAI index in
        // first-seen order.
        let mut tool_block_idx: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();

        loop {
            // Anthropic has no logprobs surface — collapse ContentLogprob to a
            // plain Content event so the text streams through the normal path.
            let next = tok_rx.recv().await.map(|ev| match ev {
                TokenEvent::ContentLogprob { text, .. } => TokenEvent::Content(text),
                other => other,
            });
            match next {
                Some(TokenEvent::PrefillDone { prompt_tokens }) => {
                    // Defensively ignore duplicate signals — engine emits
                    // exactly one, but don't over-trust.
                    if !started {
                        yield Ok(sse::message_start(&msg_id, &model, prompt_tokens));
                        yield Ok(sse::ping());
                        started = true;
                    }
                }
                Some(TokenEvent::Reasoning(text)) => {
                    // If for some reason PrefillDone never arrived (engine
                    // error path or test harness), still emit a valid
                    // message_start with input_tokens=0 so the wire frame
                    // sequence is well-formed.
                    if !started {
                        yield Ok(sse::message_start(&msg_id, &model, 0));
                        yield Ok(sse::ping());
                        started = true;
                    }
                    if matches!(block, BlockState::Start) {
                        yield Ok(sse::content_block_start_thinking(0));
                        block = BlockState::InThinking;
                        next_block_idx = 1;
                    }
                    yield Ok(sse::thinking_delta(0, &text));
                }
                Some(TokenEvent::Content(text)) => {
                    if !started {
                        yield Ok(sse::message_start(&msg_id, &model, 0));
                        yield Ok(sse::ping());
                        started = true;
                    }
                    let idx = match block {
                        BlockState::InThinking => {
                            // Close thinking block before opening text block
                            yield Ok(sse::signature_delta(0, UNSIGNED_SIGNATURE));
                            yield Ok(sse::content_block_stop(0));
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            yield Ok(sse::content_block_start_text(idx));
                            block = BlockState::InText(idx);
                            idx
                        }
                        BlockState::Start => {
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            yield Ok(sse::content_block_start_text(idx));
                            block = BlockState::InText(idx);
                            idx
                        }
                        BlockState::InText(idx) => idx,
                        BlockState::InToolUse(open_idx) => {
                            // Close the open tool_use block before opening
                            // a text block. Engine ordering today is
                            // text-then-tools or tools-only, but the wire
                            // contract is symmetric so we close cleanly
                            // either direction.
                            yield Ok(sse::content_block_stop(open_idx));
                            let idx = next_block_idx;
                            next_block_idx += 1;
                            yield Ok(sse::content_block_start_text(idx));
                            block = BlockState::InText(idx);
                            idx
                        }
                    };
                    yield Ok(sse::text_delta(idx, &text));
                }
                Some(TokenEvent::ToolCall(delta)) => {
                    if !started {
                        yield Ok(sse::message_start(&msg_id, &model, 0));
                        yield Ok(sse::ping());
                        started = true;
                    }
                    // OpenAI's ToolCallDelta carries the function name +
                    // args fragment under `function`; the call's id is
                    // emitted alongside the first delta. Translate to
                    // Anthropic's `tool_use` content block.
                    //
                    // First-seen-per-index opens a new content_block;
                    // subsequent deltas for the same `delta.index` stream
                    // their `arguments` fragments as `input_json_delta`.
                    // Anthropic IDs use `toolu_<suffix>`; OpenAI uses
                    // `call_<suffix>` — rewrite the prefix to match
                    // Anthropic convention (same logic as the
                    // non-streaming `ToolUseAccum::into_block`).
                    let oai_idx = delta.index;
                    let anth_idx = if let Some(&existing) = tool_block_idx.get(&oai_idx) {
                        existing
                    } else {
                        // Close any open text/thinking block before opening
                        // the first tool_use block. Engine ordering today
                        // is text-then-tools, so this branch handles the
                        // text→tools transition; subsequent tool calls
                        // chain via `existing` above.
                        match block {
                            BlockState::InText(open_idx) => {
                                yield Ok(sse::content_block_stop(open_idx));
                            }
                            BlockState::InThinking => {
                                yield Ok(sse::signature_delta(0, UNSIGNED_SIGNATURE));
                                yield Ok(sse::content_block_stop(0));
                            }
                            BlockState::InToolUse(open_idx) => {
                                yield Ok(sse::content_block_stop(open_idx));
                            }
                            BlockState::Start => {}
                        }
                        let new_idx = next_block_idx;
                        next_block_idx += 1;
                        let tool_id = delta.id.as_deref().map(|v| {
                            v.strip_prefix("call_")
                                .map(|s| format!("toolu_{s}"))
                                .unwrap_or_else(|| v.to_string())
                        });
                        let name = delta
                            .function
                            .as_ref()
                            .and_then(|f| f.name.as_deref())
                            .unwrap_or("");
                        let id_str = tool_id.unwrap_or_else(|| {
                            format!("toolu_{}", Uuid::new_v4().simple())
                        });
                        yield Ok(sse::content_block_start_tool_use(new_idx, &id_str, name));
                        tool_block_idx.insert(oai_idx, new_idx);
                        block = BlockState::InToolUse(new_idx);
                        new_idx
                    };
                    if let Some(func) = delta.function.as_ref() {
                        if let Some(args) = func.arguments.as_deref() {
                            if !args.is_empty() {
                                yield Ok(sse::input_json_delta(anth_idx, args));
                            }
                        }
                    }
                }
                // Normalized away above (ContentLogprob → Content); kept for
                // match exhaustiveness over the non-exhaustive TokenEvent enum.
                Some(TokenEvent::ContentLogprob { .. }) => {}
                None => break,
            }
        }

        // If the token stream closed before emitting any event at all,
        // we still owe the client a message_start / ping prelude so the
        // downstream framing remains well-formed.
        if !started {
            yield Ok(sse::message_start(&msg_id, &model, 0));
            yield Ok(sse::ping());
        }

        // Close the open block
        match block {
            BlockState::InThinking => {
                yield Ok(sse::signature_delta(0, UNSIGNED_SIGNATURE));
                yield Ok(sse::content_block_stop(0));
            }
            BlockState::InText(idx) => {
                yield Ok(sse::content_block_stop(idx));
            }
            BlockState::InToolUse(idx) => {
                yield Ok(sse::content_block_stop(idx));
            }
            BlockState::Start => {
                // No tokens — emit empty text block for protocol compliance
                yield Ok(sse::content_block_start_text(0));
                yield Ok(sse::content_block_stop(0));
            }
        }

        match done_rx.await {
            Ok(Ok(outcome)) => {
                let output_tokens = outcome.content_tokens + outcome.reasoning_tokens;
                // ADR-ANTH-1 + ADR-ANTH-5: laiath_metrics (incl. warnings[])
                // rides on message_delta — the terminal usage-carrying
                // Anthropic SSE event, sibling of `usage`.
                //
                // δ-3 C3.2b cancel-final wire path: when `outcome.finish_reason`
                // is `FinishReason::Cancelled`, `StopReason::from` maps to
                // `StopReason::Cancelled` → wire form `"cancelled"`. The pair
                // (message_delta + message_stop) below is the *infrastructure*
                // mandated by test_cancel_latency.py:264-340. The *trigger*
                // that produces an `Outcome { finish_reason: Cancelled, .. }`
                // is now the bounded token channel (F3/F4): on client
                // disconnect axum 0.7.9/hyper drops this SSE body future →
                // drops `tok_rx`, and the producer's `try_send` hits `Closed`
                // and cancels the engine promptly (engine.rs producer loop). A
                // `Full` channel is now transient back-pressure with a bounded
                // grace, not a cancel trigger — see `forward_or_cancel`. axum
                // 0.7.9 still exposes no explicit half-close primitive; the
                // dropped receiver (`Closed`) is what makes disconnect
                // cancellation reliable.
                let metrics = metrics_with_request_warnings(&outcome, warnings);
                // #1100 gap #4: same stop-sequence precedence as the
                // non-streaming path above.
                let stop_reason = if outcome.matched_stop_sequence.is_some() {
                    StopReason::StopSequence
                } else {
                    StopReason::from(outcome.finish_reason)
                };
                // #1100: same cache_read/cache_creation derivation as the
                // non-streaming path (see `AnthropicUsage` doc comments in
                // schema.rs) -- only available now that the final Outcome
                // has resolved.
                yield Ok(sse::message_delta(
                    &stop_reason,
                    outcome.matched_stop_sequence.as_deref(),
                    output_tokens,
                    outcome.actual_prefill_tokens,
                    outcome.prompt_tokens.saturating_sub(outcome.actual_prefill_tokens),
                    &metrics,
                ));
                yield Ok(sse::message_stop());
            }
            _ => {
                metrics.record_request_failed();
                // §3.4.8c/§3.4.8d: an `error` event is itself terminal —
                // `message_stop` MUST NOT follow it.
                yield Ok(sse::error_event("overloaded_error", "Engine error"));
            }
        }
    };

    Sse::new(s).keep_alive(keep_alive())
}

// ---------------------------------------------------------------------------
// Tool-use accumulation (streaming + non-streaming share this)
// ---------------------------------------------------------------------------

/// Accumulator for one OpenAI `ToolCallDelta` index → Anthropic `tool_use` block.
#[derive(Debug, Default)]
struct ToolUseAccum {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ToolUseAccum {
    /// Convert to a `ResponseContentBlock::ToolUse`. Returns `None` if no
    /// name was ever seen (partial frame from an errored stream — drop).
    fn into_block(self) -> Option<ResponseContentBlock> {
        let name = self.name?;
        let input: serde_json::Value = serde_json::from_str(&self.arguments)
            .unwrap_or_else(|_| serde_json::json!({}));
        // Re-id as `toolu_<suffix>`: the OpenAI path emits `call_<suffix>`,
        // Anthropic convention is `toolu_<suffix>`. Rewriting the prefix
        // keeps the underlying random suffix stable across the two surfaces.
        let anth_id = self
            .id
            .map(|v| v.strip_prefix("call_").map(|s| format!("toolu_{s}")).unwrap_or(v))
            .unwrap_or_else(|| format!("toolu_{}", Uuid::new_v4().simple()));
        Some(ResponseContentBlock::ToolUse {
            id: anth_id,
            name,
            input,
        })
    }
}

/// Map an `ApiError` to Anthropic's wire-format error tuple.
///
/// Client errors (`GrammarCompileFailed`, `ToolNotFound`, `GrammarConflict`,
/// `BadRequest`) become 400 `invalid_request_error` so the caller can
/// surface a useful message; server-side failures stay as 5xx
/// `overloaded_error`. Preserves the "one engine, two wire formats"
/// invariant — the OpenAI surface already returns 422 for these cases.
///
/// **Parity contract**: every variant added to
/// [`crate::error::ApiError::envelope`] (the OpenAI renderer in
/// `error.rs`) MUST also be covered here. The exhaustive parity test in
/// `crates/laiath-api/tests/error_parity.rs` will fail to compile if a
/// new variant is introduced without updating both renderers (Policy P6).
#[doc(hidden)]
pub fn api_error_to_anthropic(err: &crate::error::ApiError) -> (StatusCode, &'static str, String) {
    use crate::error::ApiError;
    let msg = err.to_string();
    match err {
        ApiError::GrammarCompileFailed(_)
        | ApiError::ToolNotFound(_)
        | ApiError::GrammarConflict
        | ApiError::CapabilityUnsupported { .. }
        | ApiError::BadRequest(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        ApiError::ModelNotFound(..) => {
            (StatusCode::NOT_FOUND, "not_found_error", msg)
        }
        ApiError::NotReady | ApiError::Overloaded | ApiError::CapacityFailed(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", msg)
        }
        ApiError::EngineDead | ApiError::Internal(_) => {
            (StatusCode::INTERNAL_SERVER_ERROR, "overloaded_error", msg)
        }
    }
}

// ---------------------------------------------------------------------------
// Anthropic-format error response helper
// ---------------------------------------------------------------------------

fn anthropic_error(status: StatusCode, error_type: &'static str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {"type": error_type, "message": message}
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::openai::schema::LaiathMetrics;
    use crate::protocol::anthropic::schema::{
        AnthropicMessage, AnthropicUsage, MessageContent, MessagesResponse, ResponseContentBlock,
        StopReason, ThinkingConfig,
    };

    fn merge_outcome(detail: Option<&str>) -> Outcome {
        Outcome {
            prompt_tokens: 4, completion_tokens: 0, reasoning_tokens: 0, content_tokens: 0, prefill_ms: 1,
            decode_ms: 0, server_ttft_ms: 0, sys_decode_active_ms: 0, sys_decode_tokens: 0,
            finish_reason: crate::protocol::openai::schema::FinishReason::Error,
            actual_prefill_tokens: 4, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: detail.map(str::to_string),
            session_slot: 0, matched_stop_sequence: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn metrics_merge_keeps_take_failure_warning_before_request_warnings() {
        let req = || vec![Warning { code: "metadata_ignored".to_string(), value: json!({"k": 1}) }];
        let m = metrics_with_request_warnings(
            &merge_outcome(Some("spec set take failed: qwen_mtp pool empty at first_take (pool sizing bug)")),
            req(),
        );
        let codes: Vec<_> = m.warnings.iter().map(|w| w.code.as_str()).collect();
        assert_eq!(codes, vec!["request_error", "metadata_ignored"]);
        // Flag-off shape: a non-take-failure Error yields exactly the request warnings.
        let m = metrics_with_request_warnings(&merge_outcome(Some("decode failed")), req());
        let codes: Vec<_> = m.warnings.iter().map(|w| w.code.as_str()).collect();
        assert_eq!(codes, vec!["metadata_ignored"]);
    }

    fn req_with_budget(n: u32) -> MessagesRequest {
        MessagesRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: MessageContent::Text("hi".to_string()),
            }],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "enabled".to_string(), budget_tokens: Some(n), display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        }
    }

    fn req_without_thinking() -> MessagesRequest {
        MessagesRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        }
    }

    // 2026-04-23: budget_tokens is now honoured (threaded through to
    // Thinking::Budget(Tokens(N))), so no warning is emitted. This test
    // now asserts the new (no-warning) behaviour.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_no_longer_emits_on_budget_tokens() {
        let w = collect_request_warnings(&req_with_budget(999));
        let codes: Vec<_> = w.iter().map(|e| e.code.as_str()).collect();
        assert!(
            !codes.contains(&"budget_tokens_ignored"),
            "budget_tokens_ignored must no longer be emitted: {:?}",
            codes
        );
    }

    // ADR-ANTH-5: no thinking config → empty warnings → omitted on the wire.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_empty_without_thinking() {
        let w = collect_request_warnings(&req_without_thinking());
        assert!(w.is_empty());
    }

    // --- A4 (RT1b): stop_sequences + metadata surfaced as warnings ----------

    fn req_with_stop_sequences(seqs: Vec<String>) -> MessagesRequest {
        let mut r = req_without_thinking();
        r.messages = vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Text("hi".to_string()),
        }];
        r.stop_sequences = Some(seqs);
        r
    }

    fn req_with_metadata(meta: serde_json::Value) -> MessagesRequest {
        let mut r = req_without_thinking();
        r.messages = vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Text("hi".to_string()),
        }];
        r.metadata = Some(meta);
        r
    }

    // #1100 gap #4: stop_sequences is now enforced (see
    // `engine::dll_path::drive_request`), so it no longer emits a
    // "not enforced" warning -- that would be a lie about the request.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_no_longer_emits_on_stop_sequences() {
        let w = collect_request_warnings(&req_with_stop_sequences(vec![
            "STOP".to_string(),
            "</answer>".to_string(),
        ]));
        assert!(
            w.iter().all(|e| e.code != "stop_sequences_ignored"),
            "stop_sequences is now enforced; must not warn: {:?}",
            w.iter().map(|e| e.code.as_str()).collect::<Vec<_>>()
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_emits_on_metadata() {
        let meta = serde_json::json!({"user_id": "u123"});
        let w = collect_request_warnings(&req_with_metadata(meta.clone()));
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].code, "metadata_ignored");
        assert_eq!(w[0].value, meta);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_skips_empty_metadata_object() {
        // `metadata: {}` is semantically no metadata — no warning.
        let w = collect_request_warnings(&req_with_metadata(serde_json::json!({})));
        assert!(w.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_skips_null_metadata() {
        // `metadata: null` is modelled as Option::None after deser — covered
        // by req_without_thinking. Pin that case here to document intent.
        let w = collect_request_warnings(&req_without_thinking());
        assert!(w.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_composes_multiple() {
        // 2026-04-23: budget_tokens no longer emits a warning.
        // #1100 gap #4: stop_sequences no longer emits a warning either
        // (now enforced) -- only metadata still does.
        let mut r = req_with_budget(500);
        r.stop_sequences = Some(vec!["X".to_string()]);
        r.metadata = Some(serde_json::json!({"k": "v"}));
        let w = collect_request_warnings(&r);
        let codes: Vec<_> = w.iter().map(|e| e.code.as_str()).collect();
        assert!(!codes.contains(&"budget_tokens_ignored"));
        assert!(!codes.contains(&"stop_sequences_ignored"));
        assert!(codes.contains(&"metadata_ignored"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_collect_warnings_skips_zero_budget_tokens() {
        // budget_tokens=0 means "unlimited" — nothing to warn about.
        let w = collect_request_warnings(&req_with_budget(0));
        assert!(w.is_empty(), "budget_tokens=0 must not emit a warning");
    }

    // --- A1 (RT2a): synthetic engine stream drives streaming_response -------
    //
    // Feed a synthetic TokenEvent sequence `[PrefillDone{42}, Content("hi"),
    // Done]` into streaming_response and verify the FIRST emitted SSE frame
    // is a message_start that carries the real prompt_tokens (42) rather
    // than 0.
    //
    // This exercises the red-team RT2a fix (DELAY message_start until
    // PrefillDone arrives) without needing a live GPU.

    fn engine_outcome(prompt_tokens: u32, content_tokens: u32) -> Outcome {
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
            finish_reason: crate::protocol::openai::schema::FinishReason::Stop,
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

    /// Like `engine_outcome` but with an independently-set
    /// `actual_prefill_tokens`, for #1100 cache-usage derivation tests
    /// (cold request has `actual_prefill_tokens == prompt_tokens`; a
    /// partial-hit request has `actual_prefill_tokens < prompt_tokens`).
    fn engine_outcome_with_prefill(
        prompt_tokens: u32,
        content_tokens: u32,
        actual_prefill_tokens: u32,
    ) -> Outcome {
        let mut o = engine_outcome(prompt_tokens, content_tokens);
        o.actual_prefill_tokens = actual_prefill_tokens;
        o
    }

    /// Drive `non_streaming_response` with a synthetic token stream + a
    /// pre-built `Outcome`, returning the parsed JSON response body.
    /// Fresh no-op `ServerMetrics` for tests that only exercise the wire
    /// assembly logic and don't assert on metrics counters.
    fn test_metrics() -> Arc<crate::metrics::ServerMetrics> {
        Arc::new(crate::metrics::ServerMetrics::new(None))
    }

    async fn non_stream_response_json(tok_events: Vec<TokenEvent>, outcome: Outcome) -> serde_json::Value {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, crate::error::ApiError>>();
        for ev in tok_events {
            tok_tx.try_send(ev).unwrap();
        }
        drop(tok_tx);
        assert!(done_tx.send(Ok(outcome)).is_ok(), "send failed: receiver dropped");

        let resp = non_streaming_response("claude-sonnet-4-6".to_string(), Vec::new(), tok_rx, done_rx, test_metrics()).await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&body).unwrap()
    }

    // #1100: cold request (no cache hit at all) -- actual_prefill_tokens ==
    // prompt_tokens -> cache_creation_input_tokens == prompt_tokens,
    // cache_read_input_tokens == 0.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_stream_usage_cache_fields_cold_request() {
        let outcome = engine_outcome_with_prefill(100, 5, 100);
        let v = non_stream_response_json(vec![TokenEvent::Content("hi".to_string())], outcome).await;
        let usage = v.get("usage").unwrap();
        assert_eq!(usage.get("input_tokens").unwrap(), 100);
        assert_eq!(usage.get("cache_creation_input_tokens").unwrap(), 100);
        assert_eq!(usage.get("cache_read_input_tokens").unwrap(), 0);
    }

    // #1100: warm/partial-hit request -- actual_prefill_tokens (M) < prompt_tokens (N)
    // -> cache_creation_input_tokens == M, cache_read_input_tokens == N - M.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_non_stream_usage_cache_fields_partial_hit() {
        let outcome = engine_outcome_with_prefill(100, 5, 30);
        let v = non_stream_response_json(vec![TokenEvent::Content("hi".to_string())], outcome).await;
        let usage = v.get("usage").unwrap();
        assert_eq!(usage.get("input_tokens").unwrap(), 100);
        assert_eq!(usage.get("cache_creation_input_tokens").unwrap(), 30);
        assert_eq!(usage.get("cache_read_input_tokens").unwrap(), 70);
    }

    async fn first_frame_data(
        tok_events: Vec<TokenEvent>,
        outcome: Outcome,
    ) -> (String, Vec<String>) {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, crate::error::ApiError>>();
        for ev in tok_events {
            tok_tx.try_send(ev).unwrap();
        }
        drop(tok_tx); // close stream so streaming loop exits
        assert!(done_tx.send(Ok(outcome)).is_ok(), "send failed: receiver dropped");

        let sse = streaming_response(
            "claude-sonnet-4-6".to_string(),
            Vec::new(),
            tok_rx,
            done_rx,
            test_metrics(),
        );
        // Unwrap the axum Sse<Stream> so we can drain it. Sse<S> exposes
        // only the IntoResponse path publicly, so re-extract via the
        // Response body.
        use axum::response::IntoResponse;
        let resp = sse.into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let data_lines: Vec<String> = text
            .lines()
            .filter_map(|l| l.strip_prefix("data: ").map(|s| s.to_string()))
            .collect();
        let first = data_lines.first().cloned().unwrap_or_default();
        (first, data_lines)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_message_start_carries_real_prompt_tokens() {
        let (first, _all) = first_frame_data(
            vec![
                TokenEvent::PrefillDone { prompt_tokens: 42 },
                TokenEvent::Content("hi".to_string()),
            ],
            engine_outcome(42, 1),
        )
        .await;
        // The first data frame must be message_start with input_tokens=42.
        let v: serde_json::Value = serde_json::from_str(&first)
            .expect("first data: frame must be valid JSON");
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("message_start"));
        let it = v
            .pointer("/message/usage/input_tokens")
            .and_then(|x| x.as_u64())
            .expect("message.usage.input_tokens must exist");
        assert_eq!(
            it, 42,
            "input_tokens on message_start must reflect PrefillDone (RT2a)"
        );
    }

    // Fallback: if PrefillDone never arrives (e.g. engine error before
    // prefill completes), the streaming handler still emits a well-formed
    // message_start with input_tokens=0 so the wire sequence is valid.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_message_start_falls_back_to_zero() {
        let (first, _all) = first_frame_data(
            vec![TokenEvent::Content("hi".to_string())],
            engine_outcome(0, 1),
        )
        .await;
        let v: serde_json::Value = serde_json::from_str(&first).unwrap();
        assert_eq!(v.get("type").and_then(|t| t.as_str()), Some("message_start"));
        let it = v
            .pointer("/message/usage/input_tokens")
            .and_then(|x| x.as_u64())
            .unwrap();
        assert_eq!(it, 0);
    }

    // --- §3.4.8c/§3.4.8d: engine-error stream is terminated BY the `error`
    // event — `message_stop` MUST NOT follow it -----------------------------
    //
    // Drive streaming_response with a Content token then DROP the done
    // channel (no Ok/Err sent). The terminal `_ =>` arm fires, emitting an
    // `error` event. Per the Anthropic SSE contract the `error` event is
    // itself terminal: assert the LAST SSE event name is `error` and that no
    // `message_stop` follows it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn test_streaming_error_path_is_terminated_by_error_event() {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) =
            oneshot::channel::<Result<Outcome, crate::error::ApiError>>();
        tok_tx.try_send(TokenEvent::Content("hi".to_string())).unwrap();
        drop(tok_tx); // close token stream so the loop exits
        drop(done_tx); // drop done channel → terminal `_ =>` (error) arm

        let sse = streaming_response(
            "claude-sonnet-4-6".to_string(),
            Vec::new(),
            tok_rx,
            done_rx,
            test_metrics(),
        );
        use axum::response::IntoResponse;
        let resp = sse.into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let event_names: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("event: "))
            .collect();
        assert!(
            event_names.contains(&"error"),
            "error path must emit an `error` event: {event_names:?}"
        );
        assert_eq!(
            event_names.last().copied(),
            Some("error"),
            "§3.4.8c/§3.4.8d: the `error` event is terminal — no message_stop \
             may follow it: {event_names:?}"
        );
        assert!(
            !event_names.contains(&"message_stop"),
            "§3.4.8c/§3.4.8d: error path must NOT emit message_stop: {event_names:?}"
        );
    }

    // --- A6 (RT2b): empty trailing text block elided ------------------------

    // Simulate the non-stream assembly path: thinking-only output → content
    // should be a single thinking block, NOT [thinking, empty text].
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_non_stream_elides_empty_text_block_when_thinking_present() {
        let thinking_parts: Vec<String> = vec!["let me think…".to_string()];
        let text_parts: Vec<String> = Vec::new();

        let mut content: Vec<ResponseContentBlock> = Vec::new();
        if !thinking_parts.is_empty() {
            content.push(ResponseContentBlock::Thinking {
                thinking: thinking_parts.join(""),
                signature: UNSIGNED_SIGNATURE.to_string(),
            });
        }
        if !text_parts.is_empty() || content.is_empty() {
            content.push(ResponseContentBlock::Text { text: text_parts.join("") });
        }

        assert_eq!(content.len(), 1, "thinking-only must not ship an empty text block");
        let v = serde_json::to_value(&content).unwrap();
        let arr = v.as_array().unwrap();
        assert_eq!(arr[0].get("type").unwrap(), "thinking");
    }

    // Empty-output path (no thinking, no text) — keep ONE empty text block
    // so `content[]` is never zero-length.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_non_stream_keeps_single_empty_text_block_when_nothing_else() {
        let thinking_parts: Vec<String> = Vec::new();
        let text_parts: Vec<String> = Vec::new();

        let mut content: Vec<ResponseContentBlock> = Vec::new();
        if !thinking_parts.is_empty() {
            content.push(ResponseContentBlock::Thinking {
                thinking: thinking_parts.join(""),
                signature: UNSIGNED_SIGNATURE.to_string(),
            });
        }
        if !text_parts.is_empty() || content.is_empty() {
            content.push(ResponseContentBlock::Text { text: text_parts.join("") });
        }

        assert_eq!(content.len(), 1);
        let v = serde_json::to_value(&content).unwrap();
        assert_eq!(v[0].get("type").unwrap(), "text");
        assert_eq!(v[0].get("text").unwrap(), "");
    }

    // Normal thinking + text path — both blocks ship.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_non_stream_keeps_text_when_present() {
        let thinking_parts: Vec<String> = vec!["cot".to_string()];
        let text_parts: Vec<String> = vec!["answer".to_string()];

        let mut content: Vec<ResponseContentBlock> = Vec::new();
        if !thinking_parts.is_empty() {
            content.push(ResponseContentBlock::Thinking {
                thinking: thinking_parts.join(""),
                signature: UNSIGNED_SIGNATURE.to_string(),
            });
        }
        if !text_parts.is_empty() || content.is_empty() {
            content.push(ResponseContentBlock::Text { text: text_parts.join("") });
        }

        assert_eq!(content.len(), 2);
        let v = serde_json::to_value(&content).unwrap();
        assert_eq!(v[0].get("type").unwrap(), "thinking");
        assert_eq!(v[1].get("type").unwrap(), "text");
        assert_eq!(v[1].get("text").unwrap(), "answer");
    }

    // --- A3 (RT2d): UNSIGNED_SIGNATURE is "laiath-unsigned" -----------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_signature_marker_is_unsigned() {
        assert_eq!(UNSIGNED_SIGNATURE, "laiath-unsigned");
    }

    // ------------------------------------------------------------------
    // enable-thinking HLD parity fix: `client_explicit_thinking` +
    // `default_thinking(arch)` fold, mirroring
    // `openai::handler::client_explicit_thinking` / the D1/D2 tests there.
    // ------------------------------------------------------------------

    use crate::protocol::openai::schema::Thinking;
    use crate::protocol::thinking_policy::{default_thinking, resolve_default_thinking};

    const THINKING_ARCH: &str = "qwen35moe";
    const NON_THINKING_ARCH: &str = "llama";

    fn req_with_thinking(cfg: Option<ThinkingConfig>) -> MessagesRequest {
        let mut r = req_without_thinking();
        r.messages = vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Text("hi".to_string()),
        }];
        r.thinking = cfg;
        r
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_enabled_maps_to_on() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "enabled".to_string(),
            budget_tokens: None,
            display: None,
        }));
        assert_eq!(client_explicit_thinking(&req), Some(Thinking::On));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_enabled_with_budget_maps_to_budget() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "enabled".to_string(),
            budget_tokens: Some(512),
            display: None,
        }));
        assert_eq!(
            client_explicit_thinking(&req),
            Some(Thinking::Budget(crate::protocol::openai::schema::ThinkingBudget::Tokens(512))),
        );
    }

    // enable-thinking HLD parity fix: `disabled` is now accepted at the
    // schema layer AND folds to `Thinking::Off` here, before the 400 gate.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_disabled_maps_to_off() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "disabled".to_string(),
            budget_tokens: None,
            display: None,
        }));
        assert_eq!(client_explicit_thinking(&req), Some(Thinking::Off));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn client_explicit_thinking_none_when_omitted() {
        let req = req_with_thinking(None);
        assert_eq!(client_explicit_thinking(&req), None);
    }

    // D2/#1402 C3: omitted `thinking` falls back to the shared per-arch
    // default -- None (defer to chat template via key-omission) for a
    // thinking-capable arch with env unset, None for a non-thinking arch,
    // or an explicit Some(On)/Some(Off) when env is explicitly set.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn effective_thinking_omitted_falls_back_to_shared_default() {
        let req = req_with_thinking(None);
        let explicit = client_explicit_thinking(&req);
        assert_eq!(explicit, None);
        let effective = explicit.clone().or_else(|| default_thinking(THINKING_ARCH));
        assert_eq!(
            effective,
            resolve_default_thinking(std::env::var("LAIATH_DEFAULT_THINKING").ok().as_deref(), THINKING_ARCH),
        );

        let effective_non_thinking = explicit.or_else(|| default_thinking(NON_THINKING_ARCH));
        assert!(
            effective_non_thinking.is_none(),
            "non-thinking arch with no explicit thinking must stay None"
        );
    }

    // Explicit top-level `thinking:{type:"enabled"}` still wins over the
    // per-arch default (precedence sanity, mirrors the OpenAI-side test).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn explicit_thinking_wins_over_default() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "disabled".to_string(),
            budget_tokens: None,
            display: None,
        }));
        let explicit = client_explicit_thinking(&req);
        let effective = explicit.or_else(|| default_thinking(THINKING_ARCH));
        assert_eq!(
            effective,
            Some(Thinking::Off),
            "explicit disabled must not be overridden by the arch default"
        );
    }

    // Regression guard (mirrors openai's
    // `regression_kwargs_only_enable_thinking_true_is_gated_for_non_thinking_arch`):
    // an explicit `thinking:{type:"enabled"}` on a NON_THINKING_ARCH must
    // still trip the `thinking_requested` gate predicate the handler uses,
    // even though the fold now happens through `client_explicit_thinking`
    // rather than a raw `req.thinking.is_some()` check.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn regression_explicit_enabled_thinking_is_gated_for_non_thinking_arch() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "enabled".to_string(),
            budget_tokens: None,
            display: None,
        }));
        let explicit = client_explicit_thinking(&req);
        assert_eq!(explicit, Some(Thinking::On));
        let thinking_requested = matches!(explicit, Some(Thinking::On) | Some(Thinking::Budget(_)));
        assert!(thinking_requested, "gate's `thinking_requested` predicate must fire");
        assert!(
            !laiath_model::arches::supports_thinking(NON_THINKING_ARCH),
            "test fixture assumption: NON_THINKING_ARCH must not support thinking"
        );
        // Sanity: the per-arch default (consulted only AFTER the gate, and
        // only when the client made no explicit request) would NOT itself
        // have produced `Some(Thinking::On)` here.
        assert_eq!(default_thinking(NON_THINKING_ARCH), None);
    }

    // `Thinking::Off` (from `type:"disabled"`) must NOT be treated as a
    // thinking request by the gate -- same backwards-compatible meaning as
    // the OpenAI surface.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn disabled_thinking_does_not_trip_the_gate() {
        let req = req_with_thinking(Some(ThinkingConfig {
            r#type: "disabled".to_string(),
            budget_tokens: None,
            display: None,
        }));
        let explicit = client_explicit_thinking(&req);
        let thinking_requested = matches!(explicit, Some(Thinking::On) | Some(Thinking::Budget(_)));
        assert!(!thinking_requested, "Off must not be treated as a thinking request by the gate");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::error::ApiError;
    use crate::protocol::anthropic::schema::AnthropicMessage;
    use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

    fn cov_req(metadata: Option<serde_json::Value>) -> MessagesRequest {
        MessagesRequest {
            model: "claude-sonnet-4-6".to_string(),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: MessageContent::Text("hi".to_string()),
            }],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata,
            prompt_offset_hint: None,
            priority: None,
        }
    }

    fn cov_outcome() -> Outcome {
        Outcome {
            prompt_tokens: 3,
            completion_tokens: 2,
            reasoning_tokens: 0,
            content_tokens: 2,
            prefill_ms: 1,
            decode_ms: 1,
            server_ttft_ms: 1,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            finish_reason: crate::protocol::openai::schema::FinishReason::Stop,
            actual_prefill_tokens: 3,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            histograms: None,
            features: crate::engine::FeatureTrace::default(),
            error_detail: None,
            session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    fn cov_metrics() -> Arc<crate::metrics::ServerMetrics> {
        Arc::new(crate::metrics::ServerMetrics::new(None))
    }

    fn cov_tool_events() -> Vec<TokenEvent> {
        let delta = |index: u32, id: Option<&str>, function: Option<FunctionCallDelta>| {
            TokenEvent::ToolCall(ToolCallDelta {
                index,
                id: id.map(|s| s.to_string()),
                r#type: None,
                function,
            })
        };
        let func = |name: Option<&str>, args: Option<&str>| {
            Some(FunctionCallDelta {
                name: name.map(|s| s.to_string()),
                arguments: args.map(|s| s.to_string()),
            })
        };
        vec![
            delta(0, Some("call_abc"), func(Some("f"), Some("{\"a\""))),
            delta(0, None, func(None, Some(":1}"))),
            delta(1, Some("plain"), None),
            delta(2, None, func(None, None)),
        ]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_tools_admitted() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel::<()>();
        // Stub engine: records that the job arrived, ends the stream, answers with an outcome.
        let stub = std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                seen_tx.send(()).ok();
                drop(c.tok_tx);
                c.done.send(Ok(cov_outcome())).ok().unwrap();
            }
        });
        let slot: Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Arc::new(std::sync::OnceLock::new());
        let _ = slot.set(crate::state::EngineHandles {
            job_tx: tx,
            model_card: Arc::new(crate::protocol::openai::schema::ModelCard {
                id: "local".to_string(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }),
            arch: "gemma4".to_string(),
            engine_metrics: Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        let state = AppState {
            engine: slot,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(std::collections::HashMap::new()),
            virtual_profiles: Arc::new(std::collections::HashMap::new()),
            metrics: cov_metrics(),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        };
        let mut req = cov_req(None);
        req.model = "local".to_string();
        req.tools = Some(json!([{"name": "f", "input_schema": {"type": "object", "properties": {}}}]));
        let resp = messages(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        // The request reached the engine (the gate admitted tools).
        seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn gemma4_thinking_admitted() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel::<()>();
        // Stub engine: records that the job arrived, ends the stream, answers with an outcome.
        let stub = std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                seen_tx.send(()).ok();
                drop(c.tok_tx);
                c.done.send(Ok(cov_outcome())).ok().unwrap();
            }
        });
        let slot: Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Arc::new(std::sync::OnceLock::new());
        let _ = slot.set(crate::state::EngineHandles {
            job_tx: tx,
            model_card: Arc::new(crate::protocol::openai::schema::ModelCard {
                id: "local".to_string(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }),
            arch: "gemma4".to_string(),
            engine_metrics: Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        let state = AppState {
            engine: slot,
            ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(std::collections::HashMap::new()),
            virtual_profiles: Arc::new(std::collections::HashMap::new()),
            metrics: cov_metrics(),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        };
        let mut req = cov_req(None);
        req.model = "local".to_string();
        req.thinking = Some(crate::protocol::anthropic::schema::ThinkingConfig { r#type: "enabled".to_string(), budget_tokens: None, display: None });
        let resp = messages(State(state.clone()), Json(req)).await;
        assert_eq!(resp.status(), StatusCode::OK);
        // The request reached the engine (the gate admitted thinking).
        seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(state);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn collect_request_warnings_metadata_nonempty_emits_warning() {
        let w = collect_request_warnings(&cov_req(Some(json!({"user_id": "u"}))));
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].code, "metadata_ignored");
        assert_eq!(w[0].value, json!({"user_id": "u"}));
        assert_eq!(collect_request_warnings(&cov_req(Some(json!({})))).len(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn api_error_to_anthropic_maps_every_variant_table() {
        let table: Vec<(ApiError, StatusCode, &str)> = vec![
            (ApiError::BadRequest("b".into()), StatusCode::BAD_REQUEST, "invalid_request_error"),
            (ApiError::GrammarCompileFailed("g".into()), StatusCode::BAD_REQUEST, "invalid_request_error"),
            (ApiError::ToolNotFound("t".into()), StatusCode::BAD_REQUEST, "invalid_request_error"),
            (ApiError::GrammarConflict, StatusCode::BAD_REQUEST, "invalid_request_error"),
            (
                ApiError::CapabilityUnsupported { cap: "vision", model: "m".into() },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            (ApiError::ModelNotFound("a".into(), "b".into()), StatusCode::NOT_FOUND, "not_found_error"),
            (ApiError::NotReady, StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
            (ApiError::Overloaded, StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
            (ApiError::EngineDead, StatusCode::INTERNAL_SERVER_ERROR, "overloaded_error"),
            (ApiError::Internal("i".into()), StatusCode::INTERNAL_SERVER_ERROR, "overloaded_error"),
        ];
        assert_eq!(table.len(), 10);
        for (err, status, ty) in table {
            let (s, t, m) = api_error_to_anthropic(&err);
            assert_eq!(s, status);
            assert_eq!(t, ty);
            assert_eq!(m, err.to_string());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn anthropic_error_wire_shape() {
        let resp = anthropic_error(StatusCode::NOT_FOUND, "not_found_error", "nope");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            v,
            json!({"type": "error", "error": {"type": "not_found_error", "message": "nope"}})
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_use_accum_bad_json_input_is_empty_object() {
        let acc = ToolUseAccum {
            id: Some("call_x".to_string()),
            name: Some("n".to_string()),
            arguments: "not json".to_string(),
        };
        match acc.into_block() {
            Some(ResponseContentBlock::ToolUse { id, name, input }) => {
                assert_eq!(id, "toolu_x");
                assert_eq!(name, "n");
                assert_eq!(input, json!({}));
            }
            _ => panic!("expected ToolUse"),
        }
        let nameless = ToolUseAccum { id: Some("call_x".to_string()), name: None, arguments: String::new() };
        assert!(nameless.into_block().is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_use_accum_missing_id_generates_toolu_uuid() {
        let acc = ToolUseAccum { id: None, name: Some("n".to_string()), arguments: "{}".to_string() };
        match acc.into_block() {
            Some(ResponseContentBlock::ToolUse { id, .. }) => {
                assert!(id.starts_with("toolu_"), "id {id}");
                assert_eq!(id.len(), 6 + 32);
            }
            _ => panic!("expected ToolUse"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn streaming_tool_call_deltas_emit_tool_use_blocks() {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        for ev in cov_tool_events() {
            tok_tx.try_send(ev).unwrap();
        }
        drop(tok_tx);
        assert!(done_tx.send(Ok(cov_outcome())).is_ok(), "send failed: receiver dropped");
        let sse = streaming_response("claude-sonnet-4-6".to_string(), Vec::new(), tok_rx, done_rx, cov_metrics());
        let resp = sse.into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("\"id\":\"toolu_abc\""), "{text}");
        assert!(text.contains("\"name\":\"f\""), "{text}");
        assert!(text.contains("input_json_delta"), "{text}");
        assert!(text.contains("\"id\":\"plain\""), "{text}");
        // idx0 -> toolu_abc plus the generated uuid id for idx2.
        assert!(text.matches("\"id\":\"toolu_").count() >= 2, "{text}");
        assert!(text.contains("message_stop"), "{text}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn non_stream_tool_use_block_assembled_from_deltas() {
        let (tok_tx, tok_rx) = mpsc::channel::<TokenEvent>(TOK_CHANNEL_CAPACITY);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        for ev in cov_tool_events().into_iter().take(2) {
            tok_tx.try_send(ev).unwrap();
        }
        drop(tok_tx);
        assert!(done_tx.send(Ok(cov_outcome())).is_ok(), "send failed: receiver dropped");
        let resp = non_streaming_response("claude-sonnet-4-6".to_string(), Vec::new(), tok_rx, done_rx, cov_metrics()).await;
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let block = &v["content"][0];
        assert_eq!(block["type"], "tool_use");
        assert_eq!(block["id"], "toolu_abc");
        assert_eq!(block["name"], "f");
        assert_eq!(block["input"], json!({"a": 1}));
    }
}
