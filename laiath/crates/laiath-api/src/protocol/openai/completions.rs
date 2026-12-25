// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/completions` — Legacy text completion endpoint.
//!
//! Wraps the prompt into a single user message and delegates to the
//! chat completion pipeline (chat template applied). This provides compatibility with the
//! OpenAI Completions API for clients that manage their own prompt formatting.
//!
//! **Raw mode** (vLLM-compatible, for engines driven by the upstream decision package): when the request sets
//! `"raw_prompt": true`, or the server runs with `--raw-completions` / `LAIATH_RAW_COMPLETIONS=1`, the
//! prompt text is tokenized as-is (special-token text such as `<|im_start|>` becomes the special token; no
//! chat template, no generation prompt) and the reply is plain text. In either mode the vLLM sampling
//! extensions are honoured: `allowed_token_ids` (logits outside the set are masked before sampling and
//! log-softmax, so `logprobs` are "processed" over exactly those tokens), `seed`, `top_k`, and legacy
//! `logprobs: N` with `return_tokens_as_token_ids` (`token_id:N` keys).

use std::time::Instant;

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::engine::{ChatJob, Job, Outcome, TokenEvent, TOK_CHANNEL_CAPACITY};
use crate::engine_request::EngineRequest;
use crate::error::ApiError;
use crate::protocol::openai::schema::{LaiathMetrics, Message, Thinking};
use crate::state::AppState;

#[derive(Deserialize)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: PromptInput,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub stream: Option<bool>,
    /// `{"include_usage": bool, "continuous_usage_stats": bool}` (OpenAI / vLLM), streaming only.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Legacy OpenAI `logprobs`: number of top alternatives per generated token (0 = chosen token only).
    #[serde(default)]
    pub logprobs: Option<u32>,
    /// vLLM extension: restrict sampling and `logprobs` to these token ids.
    #[serde(default)]
    pub allowed_token_ids: Option<Vec<u32>>,
    /// vLLM extension: name tokens `token_id:N` in `logprobs` instead of their text.
    #[serde(default)]
    pub return_tokens_as_token_ids: Option<bool>,
    /// LAIATH extension: skip the chat template (see the module docs). Defaults to the server setting.
    #[serde(default)]
    pub raw_prompt: Option<bool>,
    /// LAIATH extension: advisory prompt-offset hint `{"byte_offset": u64}` (message index 0).
    #[serde(default)]
    pub prompt_offset_hint: Option<serde_json::Value>,
    /// LAIATH extension: opaque per-request engine knobs (as on chat).
    #[serde(
        default,
        deserialize_with = "super::execution_plan::de_client_extras"
    )]
    pub extras: Option<std::collections::HashMap<String, String>>,
    /// Scheduling priority: 0 high, 1 normal (used when absent), 2 low; other values are a 400.
    #[serde(default, deserialize_with = "crate::protocol::priority::de_priority")]
    pub priority: Option<u8>,
}

#[derive(Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
    /// vLLM: carry cumulative `usage` on every chunk, not only the trailing one.
    #[serde(default)]
    pub continuous_usage_stats: bool,
}

/// Server-wide raw mode (`--raw-completions` sets this env var; read per request like the other
/// `LAIATH_*` switches).
fn raw_completions_default() -> bool {
    matches!(std::env::var("LAIATH_RAW_COMPLETIONS").ok().as_deref(), Some("1") | Some("true"))
}

/// Upper bound on `logprobs` alternatives (vLLM `--max-logprobs 26` is what the upstream decision package asks for).
const MAX_COMPLETION_LOGPROBS: u32 = 32;

fn default_max_tokens() -> usize {
    16
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum PromptInput {
    Single(String),
    Multiple(Vec<String>),
    /// OpenAI token-array prompt (C-RAWPROMPT).
    Tokens(Vec<u32>),
}

impl PromptInput {
    fn as_str(&self) -> &str {
        match self {
            Self::Single(s) => s,
            Self::Multiple(v) => v.first().map(|s| s.as_str()).unwrap_or(""),
            Self::Tokens(_) => "",
        }
    }
}

#[derive(Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: CompletionUsage,
    pub laiath_metrics: LaiathMetrics,
}

#[derive(Serialize)]
pub struct CompletionChoice {
    pub index: u32,
    pub text: String,
    pub finish_reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<CompletionLogprobs>,
}

/// Legacy OpenAI completions `logprobs` object (one entry per generated token).
#[derive(Serialize, Default)]
pub struct CompletionLogprobs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<f32>,
    pub top_logprobs: Vec<std::collections::BTreeMap<String, f32>>,
    pub text_offset: Vec<usize>,
}

#[derive(Serialize)]
pub struct CompletionUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// The chat-pipeline request a `/v1/completions` body maps to. A token-array
/// prompt becomes `prompt_ids` with empty `messages` (C-RAWPROMPT: no chat
/// template, no reasoning split); a string prompt keeps the single-user-message wrap.
fn completion_engine_request(req: &CompletionRequest, raw_prompt: bool) -> EngineRequest {
    let extras = completion_extras(req, raw_prompt);
    let want_logprobs = req.logprobs.is_some();
    let top_k_logprobs = req.logprobs.unwrap_or(0).min(MAX_COMPLETION_LOGPROBS);
    let (messages, prompt_ids) = match &req.prompt {
        PromptInput::Tokens(ids) => (vec![], Some(ids.clone())),
        p => (
            vec![Message {
                role: "user".to_string(),
                content: Some(p.as_str().to_string()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            None,
        ),
    };

    EngineRequest {
        model: req.model.clone(),
        messages,
        stream: false,
        max_tokens: Some(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        // A text completion has no reasoning channel: this handler keeps only
        // content events, so a thinking-by-default model (Qwen3.x) spent the
        // whole budget in <think> and returned empty `text`. Render with
        // thinking off (same as chat `thinking:false`; a no-op on non-thinking arches).
        thinking: Some(Thinking::Off),
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        presence_penalty: None,
        frequency_penalty: None,
        stop: req.stop.clone(),
        logprobs: want_logprobs.then_some(true),
        top_logprobs: want_logprobs.then_some(top_k_logprobs as u8),
        extras: if extras.is_empty() { None } else { Some(extras) },
        prompt_ids,
        priority: req.priority.unwrap_or(crate::protocol::priority::DEFAULT_PRIORITY),
    }
}

/// Engine knobs (`engine.*` extras) implied by the vLLM-style fields of a completion request.
fn completion_extras(req: &CompletionRequest, raw_prompt: bool) -> std::collections::HashMap<String, String> {
    // Client `extras` first; the typed fields below win on a key conflict.
    let mut extras: std::collections::HashMap<String, String> = req.extras.clone().unwrap_or_default();
    if raw_prompt {
        extras.insert("engine.raw_prompt".to_string(), "true".to_string());
    }
    if let Some(ids) = req.allowed_token_ids.as_ref().filter(|v| !v.is_empty()) {
        extras.insert(
            "engine.allowed_token_ids".to_string(),
            ids.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
        );
    }
    if let Some(seed) = req.seed {
        extras.insert("engine.seed".to_string(), seed.to_string());
    }
    // `de_client_extras` strips a client copy of the hint key at deserialization.
    if let Some(v) = req.prompt_offset_hint.as_ref() {
        use crate::protocol::prompt_hint_wire as wire;
        match wire::parse_completions_hint(v) {
            Ok(h) => {
                extras.insert(wire::HINT_EXTRAS_KEY.to_string(), wire::kv_value(&h));
            }
            Err(_) => wire::log_malformed(),
        }
    }
    extras
}

/// Append one generated token to the legacy `logprobs` object. `as_ids` names tokens `token_id:N`
/// (vLLM `return_tokens_as_token_ids`); masked (-inf) alternatives are dropped.
fn push_token_logprob(
    lp: &mut CompletionLogprobs,
    text_offset: usize,
    as_ids: bool,
    token_text: &str,
    token_id: u32,
    logprob: f32,
    top: &[(String, u32, f32)],
) {
    let name = |id: u32, txt: &str| if as_ids { format!("token_id:{id}") } else { txt.to_string() };
    lp.text_offset.push(text_offset);
    lp.tokens.push(name(token_id, token_text));
    lp.token_logprobs.push(logprob);
    lp.top_logprobs.push(
        top.iter()
            .filter(|(_, _, l)| l.is_finite())
            .map(|(tt, id, l)| (name(*id, tt), *l))
            .collect(),
    );
}

/// Route entry for `/v1/completions`: a `priority` parse error is HTTP 400
/// `invalid_request_error`; every other body rejection keeps axum's own status.
pub async fn completions_route(
    state: State<AppState>,
    body: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    use axum::extract::rejection::JsonRejection;
    match body {
        Ok(json) => completions(state, json).await,
        Err(JsonRejection::JsonDataError(e))
            if crate::protocol::priority::is_priority_error(&e.body_text()) =>
        {
            ApiError::BadRequest(e.body_text()).into_response()
        }
        Err(rejection) => rejection.into_response(),
    }
}

pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };

    if state.resolve_model_unified(&req.model).is_none() {
        return ApiError::model_not_found(&req.model).into_response();
    }

    let raw_prompt = req.raw_prompt.unwrap_or_else(raw_completions_default);
    let want_logprobs = req.logprobs.is_some();
    let top_k_logprobs = req.logprobs.unwrap_or(0).min(MAX_COMPLETION_LOGPROBS);
    let as_ids = req.return_tokens_as_token_ids.unwrap_or(false);
    let stream_requested = req.stream.unwrap_or(false);

    let mut engine_request = completion_engine_request(&req, raw_prompt);
    engine_request.stream = stream_requested;

    let (tok_tx, mut tok_rx) = mpsc::channel(TOK_CHANNEL_CAPACITY);
    let (done_tx, done_rx) = oneshot::channel();

    let job = ChatJob {
        engine_request,
        tok_tx,
        done: done_tx,
        arrived_at: Instant::now(),
    };

    if engine.job_tx.send(Job::Chat(job)).is_err() {
        return ApiError::engine_dead().into_response();
    }

    if stream_requested {
        let opts = req.stream_options.unwrap_or_default();
        return streaming_response(
            req.model, req.max_tokens, want_logprobs, as_ids, opts, tok_rx, done_rx,
        )
        .into_response();
    }

    let mut text = String::new();
    let mut lp = CompletionLogprobs::default();
    while let Some(event) = tok_rx.recv().await {
        match event {
            TokenEvent::Content(t) => text.push_str(&t),
            TokenEvent::ContentLogprob { text: t, token_id, logprob, top, .. } => {
                if want_logprobs {
                    push_token_logprob(&mut lp, text.len(), as_ids, &t, token_id, logprob, &top);
                }
                text.push_str(&t)
            }
            _ => {}
        }
    }

    let outcome: Outcome = match done_rx.await {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => return e.into_response(),
        Err(_) => return ApiError::engine_dead().into_response(),
    };

    // A failed generate with nothing delivered is an HTTP error, not 200 with empty text (plan 34.20.8 c).
    // `Error` + 0 tokens + no collected text -> 500 (engine detail); `CapacityExhausted` -> 503. A partial
    // `Error` (tokens > 0 or collected text) keeps 200 + finish "error". The stream path is unchanged.
    if matches!(outcome.finish_reason, crate::protocol::openai::schema::FinishReason::CapacityExhausted) {
        return ApiError::overloaded().into_response();
    }
    if matches!(outcome.finish_reason, crate::protocol::openai::schema::FinishReason::Error)
        && outcome.completion_tokens == 0
        && text.is_empty()
    {
        state.metrics.record_request_failed();
        return ApiError::internal(
            outcome.error_detail.clone().unwrap_or_else(|| "engine error".to_string()),
        )
        .into_response();
    }

    let finish_reason = completion_finish(&outcome, req.max_tokens);

    let resp = CompletionResponse {
        id: format!("cmpl-{}", uuid::Uuid::new_v4().simple()),
        object: "text_completion",
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64,
        model: req.model,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason,
            logprobs: want_logprobs.then_some(lp),
        }],
        usage: CompletionUsage {
            prompt_tokens: outcome.prompt_tokens,
            completion_tokens: outcome.completion_tokens,
            total_tokens: outcome.prompt_tokens + outcome.completion_tokens,
        },
        laiath_metrics: crate::protocol::openai::handler::metrics_from(&outcome),
    };

    Json(resp).into_response()
}

/// Wire `finish_reason`: `"error"` when the engine reported a failure (an `Error` finish or an `error_detail`,
/// the speculative routes' convention), so a failed generation is not a success-shaped empty `"stop"`;
/// else `"length"` at the token cap, `"stop"` otherwise.
fn completion_finish(o: &Outcome, max_tokens: usize) -> &'static str {
    if matches!(o.finish_reason, crate::protocol::openai::schema::FinishReason::Error) || o.error_detail.is_some() {
        "error"
    } else if o.completion_tokens as usize >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

/// One `text_completion` SSE frame (vLLM shape). `usage` is `Some` on the trailing / continuous frames.
fn completion_frame(
    id: &str,
    created: i64,
    model: &str,
    choice: Option<serde_json::Value>,
    usage: Option<serde_json::Value>,
) -> Result<axum::response::sse::Event, std::convert::Infallible> {
    let mut v = serde_json::json!({
        "id": id, "object": "text_completion", "created": created, "model": model,
        "choices": choice.map(|c| vec![c]).unwrap_or_default(),
    });
    if let Some(u) = usage {
        v["usage"] = u;
    }
    Ok(axum::response::sse::Event::default().data(v.to_string()))
}

/// `stream: true`: one frame per generated token (text + optional legacy `logprobs`), a final frame with the
/// finish reason, an optional usage frame, then `[DONE]`. Dropping the connection drops `tok_rx`, which
/// cancels the request in the engine exactly as for `/v1/chat/completions`.
fn streaming_response(
    model: String,
    max_tokens: usize,
    want_logprobs: bool,
    as_ids: bool,
    opts: StreamOptions,
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
) -> axum::response::Sse<impl futures_util::Stream<Item = Result<axum::response::sse::Event, std::convert::Infallible>> + Send + 'static> {
    use crate::protocol::openai::sse::{done_event, keep_alive};
    let id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let s = async_stream::stream! {
        let (mut offset, mut tokens, mut prompt_tokens) = (0usize, 0u32, 0u32);
        let usage_now = |p: u32, c: u32| serde_json::json!({"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c});
        while let Some(event) = tok_rx.recv().await {
            let (t, lp) = match event {
                TokenEvent::Content(t) => (t, None),
                TokenEvent::ContentLogprob { text, token_id, logprob, top, .. } => {
                    let mut lp = CompletionLogprobs::default();
                    if want_logprobs {
                        push_token_logprob(&mut lp, offset, as_ids, &text, token_id, logprob, &top);
                    }
                    (text, want_logprobs.then_some(lp))
                }
                TokenEvent::PrefillDone { prompt_tokens: p } => {
                    prompt_tokens = p as u32;
                    continue;
                }
                _ => continue,
            };
            offset += t.len();
            tokens += 1;
            let mut choice = serde_json::json!({"index": 0, "text": t, "finish_reason": null});
            if let Some(lp) = lp {
                choice["logprobs"] = serde_json::to_value(lp).unwrap_or_default();
            }
            let usage = opts.continuous_usage_stats.then(|| usage_now(prompt_tokens, tokens));
            yield completion_frame(&id, created, &model, Some(choice), usage);
        }
        match done_rx.await {
            Ok(Ok(o)) => {
                let finish = completion_finish(&o, max_tokens);
                let choice = serde_json::json!({"index": 0, "text": "", "finish_reason": finish});
                let usage = opts.continuous_usage_stats.then(|| usage_now(o.prompt_tokens, o.completion_tokens));
                yield completion_frame(&id, created, &model, Some(choice), usage);
                if opts.include_usage {
                    yield completion_frame(&id, created, &model, None, Some(usage_now(o.prompt_tokens, o.completion_tokens)));
                }
            }
            Ok(Err(e)) => tracing::error!(%e, "completion job reported error mid-stream"),
            Err(_) => tracing::error!("engine dropped oneshot mid-stream"),
        }
        yield done_event();
    };
    axum::response::Sse::new(s).keep_alive(keep_alive())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_request_renders_with_thinking_off() {
        let req: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "The three primary colors are", "max_tokens": 64, "temperature": 0
        }))
        .expect("parse");
        let er = completion_engine_request(&req, false);
        assert_eq!(er.thinking, Some(Thinking::Off));
        assert_eq!(er.max_tokens, Some(64));
        assert_eq!(er.messages.len(), 1);
        assert_eq!(er.messages[0].content.as_deref(), Some("The three primary colors are"));
    }

    fn req(json: &str) -> CompletionRequest {
        serde_json::from_str(json).expect("valid completion request")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn completions_prompt_ids_maps_tokens() {
        let r = completion_engine_request(
            &req(r#"{"model":"m","prompt":[1,2,3],"extras":{"engine.disable_mtp":"true"}}"#),
            false,
        );
        assert_eq!(r.prompt_ids, Some(vec![1, 2, 3]));
        assert!(r.messages.is_empty());
        assert_eq!(
            r.extras.as_ref().and_then(|e| e.get("engine.disable_mtp")).map(String::as_str),
            Some("true")
        );

        let s = completion_engine_request(&req(r#"{"model":"m","prompt":"hello"}"#), false);
        assert_eq!(s.prompt_ids, None);
        assert_eq!(s.messages.len(), 1);
        assert_eq!(s.messages[0].role, "user");
        assert_eq!(s.messages[0].content.as_deref(), Some("hello"));
        assert!(s.extras.is_none());

        let m = completion_engine_request(&req(r#"{"model":"m","prompt":["a","b"]}"#), false);
        assert_eq!(m.prompt_ids, None);
        assert_eq!(m.messages[0].content.as_deref(), Some("a"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vllm_fields_parse_and_map_to_engine_extras() {
        let r = req(r#"{"model":"m","prompt":"p","max_tokens":1,"temperature":1.0,"logprobs":26,
                        "allowed_token_ids":[32,33,34],"return_tokens_as_token_ids":true,"seed":7,"top_k":20}"#);
        assert_eq!(r.logprobs, Some(26));
        assert_eq!(r.top_k, Some(20));
        let e = completion_extras(&r, true);
        assert_eq!(e.get("engine.raw_prompt").map(String::as_str), Some("true"));
        assert_eq!(e.get("engine.allowed_token_ids").map(String::as_str), Some("32,33,34"));
        assert_eq!(e.get("engine.seed").map(String::as_str), Some("7"));
        // Plain request: no extras at all (behaviour unchanged for existing clients).
        let plain = completion_extras(&req(r#"{"model":"m","prompt":"p"}"#), false);
        assert!(plain.is_empty());
        // Empty allow-list is ignored rather than masking everything.
        let empty = completion_extras(&req(r#"{"model":"m","prompt":"p","allowed_token_ids":[]}"#), false);
        assert!(!empty.contains_key("engine.allowed_token_ids"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn completions_hint_reaches_extras() {
        use crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY;
        let r = req(r#"{"model":"m","prompt":"p","prompt_offset_hint":{"byte_offset":4500}}"#);
        let er = completion_engine_request(&r, false);
        assert_eq!(
            er.extras.as_ref().and_then(|m| m.get(HINT_EXTRAS_KEY)).map(String::as_str),
            Some("0:4500")
        );
        // Other extras are kept next to the hint.
        let e = completion_extras(
            &req(r#"{"model":"m","prompt":"p","seed":7,"prompt_offset_hint":{"byte_offset":9}}"#),
            false,
        );
        assert_eq!(e.get("engine.seed").map(String::as_str), Some("7"));
        assert_eq!(e.get(HINT_EXTRAS_KEY).map(String::as_str), Some("0:9"));
        // Malformed -> no KV, request still builds.
        for bad in [r#"{"byte_offset":-1}"#, r#""x""#, r#"{}"#, r#"{"byte_offset":1.5}"#] {
            let r = req(&format!(r#"{{"model":"m","prompt":"p","prompt_offset_hint":{bad}}}"#));
            let er = completion_engine_request(&r, false);
            assert_eq!(er.messages.len(), 1);
            assert!(er.extras.is_none(), "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stream_options_parse_and_default() {
        let r = req(r#"{"model":"m","prompt":"p","stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}"#);
        let o = r.stream_options.unwrap();
        assert!(o.include_usage && o.continuous_usage_stats);
        assert!(req(r#"{"model":"m","prompt":"p"}"#).stream_options.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn legacy_logprobs_use_token_id_names_and_drop_masked_entries() {
        let mut lp = CompletionLogprobs::default();
        let top = vec![
            ("A".to_string(), 32u32, -0.5f32),
            ("B".to_string(), 33, -1.5),
            ("C".to_string(), 34, f32::NEG_INFINITY),
        ];
        push_token_logprob(&mut lp, 0, true, "A", 32, -0.5, &top);
        assert_eq!(lp.tokens, vec!["token_id:32"]);
        assert_eq!(lp.token_logprobs, vec![-0.5]);
        let d = &lp.top_logprobs[0];
        assert_eq!(d.len(), 2, "the -inf (masked) alternative is dropped");
        assert_eq!(d["token_id:33"], -1.5);
        // Text names when return_tokens_as_token_ids is off.
        let mut lp2 = CompletionLogprobs::default();
        push_token_logprob(&mut lp2, 3, false, "A", 32, -0.5, &top);
        assert_eq!(lp2.tokens, vec!["A"]);
        assert_eq!(lp2.text_offset, vec![3]);
        assert!(lp2.top_logprobs[0].contains_key("B"));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn req(json: &str) -> CompletionRequest {
        serde_json::from_str(json).expect("valid completion request")
    }

    fn outcome(prompt: u32, completion: u32) -> Outcome {
        Outcome {
            prompt_tokens: prompt, completion_tokens: completion, reasoning_tokens: 0, content_tokens: completion,
            prefill_ms: 1, decode_ms: 1, server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0,
            finish_reason: crate::protocol::openai::schema::FinishReason::Length, actual_prefill_tokens: prompt,
            cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0,
            matched_stop_sequence: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn completions_request_validation() {
        // Defaults and prompt variants.
        let d = req(r#"{"model":"m","prompt":["first","second"]}"#);
        assert_eq!(d.max_tokens, 16);
        assert_eq!(d.prompt.as_str(), "first");
        assert_eq!(req(r#"{"model":"m","prompt":[]}"#).prompt.as_str(), "");
        assert!(serde_json::from_str::<CompletionRequest>(r#"{"model":"m"}"#).is_err());

        // Engine request: logprobs clamp, extras, thinking off, stop passthrough.
        let r = req(r#"{"model":"m","prompt":"p","max_tokens":5,"logprobs":99,"seed":3,"stop":"END"}"#);
        let er = completion_engine_request(&r, true);
        assert_eq!(er.logprobs, Some(true));
        assert_eq!(er.top_logprobs, Some(MAX_COMPLETION_LOGPROBS as u8));
        assert_eq!(er.max_tokens, Some(5));
        assert!(er.stop.is_some());
        let ex = er.extras.expect("extras");
        assert_eq!(ex.get("engine.raw_prompt").map(String::as_str), Some("true"));
        assert_eq!(ex.get("engine.seed").map(String::as_str), Some("3"));
        let plain = completion_engine_request(&req(r#"{"model":"m","prompt":"p"}"#), false);
        assert!(plain.extras.is_none());
        assert_eq!(plain.logprobs, None);
        assert_eq!(plain.top_logprobs, None);

        // Frame shape: with and without choice / usage.
        let ev = completion_frame("cmpl-1", 7, "m", None, Some(serde_json::json!({"total_tokens": 3}))).expect("infallible");
        let _ = ev;

        // Streaming: logprob token, plain token, prefill, ignored reasoning, finish + usage frames.
        let (tok_tx, tok_rx) = mpsc::channel(8);
        let (done_tx, done_rx) = oneshot::channel();
        tok_tx.send(TokenEvent::PrefillDone { prompt_tokens: 4 }).await.unwrap();
        tok_tx.send(TokenEvent::Reasoning("ignored".to_string())).await.unwrap();
        tok_tx.send(TokenEvent::ContentLogprob {
            text: "Hi".to_string(), token_id: 9, logprob: -0.25, top: vec![("Hi".to_string(), 9, -0.25)], bytes: b"Hi".to_vec(),
        }).await.unwrap();
        tok_tx.send(TokenEvent::Content("!".to_string())).await.unwrap();
        drop(tok_tx);
        done_tx.send(Ok(outcome(4, 2))).ok();
        let opts = StreamOptions { include_usage: true, continuous_usage_stats: true };
        let resp = streaming_response("m".to_string(), 2, true, true, opts, tok_rx, done_rx).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("\"text\":\"Hi\""), "{s}");
        assert!(s.contains("token_id:9"), "{s}");
        assert!(s.contains("\"text\":\"!\""), "{s}");
        assert!(!s.contains("ignored"), "{s}");
        assert!(s.contains("\"finish_reason\":\"length\""), "{s}");
        assert!(s.contains("\"total_tokens\":6"), "{s}");
        assert!(s.contains("[DONE]"), "{s}");

        // Streaming without usage options, finish "stop", engine error mid-stream still terminates with [DONE].
        let (tok_tx, tok_rx) = mpsc::channel(2);
        let (done_tx, done_rx) = oneshot::channel();
        drop(tok_tx);
        done_tx.send(Ok(outcome(4, 1))).ok();
        let resp = streaming_response("m".to_string(), 50, false, false, StreamOptions::default(), tok_rx, done_rx).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("\"finish_reason\":\"stop\""), "{s}");
        assert!(!s.contains("usage"), "{s}");
        let (tok_tx, tok_rx) = mpsc::channel(2);
        let (done_tx, done_rx) = oneshot::channel::<Result<Outcome, ApiError>>();
        drop(tok_tx);
        drop(done_tx);
        let resp = streaming_response("m".to_string(), 50, false, false, StreamOptions::default(), tok_rx, done_rx).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("[DONE]") && !s.contains("finish_reason"), "{s}");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    fn wp24a1_state(engine: bool) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Default::default();
        if engine {
            let (tx, _rx) = std::sync::mpsc::channel::<Job>();
            let _ = slot.set(crate::state::EngineHandles {
                job_tx: tx,
                model_card: std::sync::Arc::new(crate::protocol::openai::schema::ModelCard {
                    id: "local".to_string(), object: "model", created: 0, owned_by: "laiath",
                }),
                arch: "qwen35".to_string(),
                engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
            });
        }
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(engine)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Default::default(),
            model_aliases: Default::default(),
            virtual_profiles: Default::default(),
            metrics: std::sync::Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: std::sync::Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: std::sync::Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: std::sync::Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24a1_raw_completions_default_reads_env_per_call() {
        const KEY: &str = "LAIATH_RAW_COMPLETIONS";
        let saved = std::env::var(KEY).ok();
        unsafe { std::env::set_var(KEY, "1") };
        let one = raw_completions_default();
        unsafe { std::env::set_var(KEY, "true") };
        let truthy = raw_completions_default();
        unsafe { std::env::set_var(KEY, "0") };
        let zero = raw_completions_default();
        unsafe { std::env::remove_var(KEY) };
        let unset = raw_completions_default();
        match saved {
            Some(v) => unsafe { std::env::set_var(KEY, v) },
            None => unsafe { std::env::remove_var(KEY) },
        }
        assert!(one && truthy);
        assert!(!zero && !unset);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24a1_completions_handler_not_ready_and_unknown_model() {
        let body = |m: &str| -> CompletionRequest {
            serde_json::from_value(serde_json::json!({"model": m, "prompt": "p"})).expect("valid completion request")
        };
        // No engine yet: 503 (ApiError::NotReady status 503, error.rs).
        let r = completions(State(wp24a1_state(false)), Json(body("local"))).await;
        assert_eq!(r.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
        // Engine present, model id not served and not aliased: 404 model_not_found.
        let r = completions(State(wp24a1_state(true)), Json(body("not-served"))).await;
        assert_eq!(r.status(), axum::http::StatusCode::NOT_FOUND);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use crate::protocol::openai::schema::{FinishReason, ModelCard};

    type Script = fn() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>);

    fn wp28k_outcome(prompt: u32, completion: u32) -> Outcome {
        Outcome {
            prompt_tokens: prompt, completion_tokens: completion, reasoning_tokens: 0, content_tokens: completion,
            prefill_ms: 7, decode_ms: 1, server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0,
            finish_reason: FinishReason::Length, actual_prefill_tokens: prompt, cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace { m2_radix_kv_matched_tokens: Some(3936), ..Default::default() },
            error_detail: None, session_slot: 0, matched_stop_sequence: None,
        }
    }

    fn wp28k_state(job_tx: std::sync::mpsc::Sender<Job>) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<crate::state::EngineHandles>> = Default::default();
        let _ = slot.set(crate::state::EngineHandles {
            job_tx,
            model_card: std::sync::Arc::new(ModelCard { id: "local".to_string(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35".to_string(),
            engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Default::default(),
            model_aliases: std::sync::Arc::new(std::collections::HashMap::from([("alias".to_string(), "local".to_string())])),
            virtual_profiles: Default::default(),
            metrics: std::sync::Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: std::sync::Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: std::sync::Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: std::sync::Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    // Stub engine thread: reports each job's extras, then replays `script`; ends when the sender is dropped.
    fn wp28k_stub(
        rx: std::sync::mpsc::Receiver<Job>,
        seen: std::sync::mpsc::Sender<Option<std::collections::HashMap<String, String>>>,
        script: Script,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                seen.send(c.engine_request.extras.clone()).ok();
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

    fn wp28k_body(extra: serde_json::Value) -> CompletionRequest {
        let mut v = serde_json::json!({"model": "alias", "prompt": "p", "raw_prompt": false});
        for (k, val) in extra.as_object().expect("object").iter() {
            v[k.as_str()] = val.clone();
        }
        serde_json::from_value(v).expect("valid completion request")
    }

    async fn wp28k_json(resp: Response) -> serde_json::Value {
        let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        serde_json::from_slice(&body).expect("json body")
    }

    fn wp28k_script_ok() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (
            vec![
                TokenEvent::PrefillDone { prompt_tokens: 4 },
                TokenEvent::Reasoning("ignored".to_string()),
                TokenEvent::ContentLogprob {
                    text: "Hi".to_string(), token_id: 9, logprob: -0.25,
                    top: vec![("Hi".to_string(), 9, -0.25), ("Yo".to_string(), 5, f32::NEG_INFINITY)],
                    bytes: b"Hi".to_vec(),
                },
                TokenEvent::Content("!".to_string()),
            ],
            Some(Ok(wp28k_outcome(4, 2))),
        )
    }

    fn wp28k_script_err() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![], Some(Err(ApiError::bad_request("boom"))))
    }

    fn wp28k_script_dropped() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![], None)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_completions_non_streaming_logprobs_and_finish() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel();
        let stub = wp28k_stub(rx, seen_tx, wp28k_script_ok);
        let st = wp28k_state(tx);

        // Legacy logprobs with token ids: masked (-inf) alternative dropped, reasoning ignored, 2 >= max_tokens -> length.
        let req = wp28k_body(serde_json::json!({
            "max_tokens": 2, "logprobs": 2, "return_tokens_as_token_ids": true, "seed": 7, "allowed_token_ids": [1, 2],
        }));
        let r = completions(State(st.clone()), Json(req)).await;
        assert_eq!(r.status().as_u16(), 200);
        let v = wp28k_json(r).await;
        assert_eq!(v["model"], "alias", "{v}");
        assert_eq!(v["choices"][0]["text"], "Hi!", "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_eq!(v["choices"][0]["logprobs"]["tokens"][0], "token_id:9", "{v}");
        assert_eq!(v["choices"][0]["logprobs"]["text_offset"][0], 0, "{v}");
        let top = v["choices"][0]["logprobs"]["top_logprobs"][0].as_object().expect("top map");
        assert!(top.contains_key("token_id:9") && !top.contains_key("token_id:5"), "{v}");
        assert_eq!(v["usage"]["total_tokens"], 6, "{v}");
        assert_eq!(v["laiath_metrics"]["features"]["m2_radix_kv_matched_tokens"], 3936, "{v}");
        assert_eq!(v["laiath_metrics"]["prefill_ms"], 7, "{v}");
        let extras = seen_rx.recv().unwrap_or_else(|_| panic!("job seen")).expect("extras");
        assert_eq!(extras.get("engine.seed").map(String::as_str), Some("7"));
        assert_eq!(extras.get("engine.allowed_token_ids").map(String::as_str), Some("1,2"));

        // Text-named tokens without logprobs requested: 2 < 16 -> stop, no logprobs object.
        let r = completions(State(st.clone()), Json(wp28k_body(serde_json::json!({"max_tokens": 16})))).await;
        let v = wp28k_json(r).await;
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
        assert!(v["choices"][0].get("logprobs").is_none(), "{v}");
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));

        // Text-named tokens with logprobs: token text and the chosen token's own alternative.
        let r = completions(State(st), Json(wp28k_body(serde_json::json!({"logprobs": 0})))).await;
        let v = wp28k_json(r).await;
        assert_eq!(v["choices"][0]["logprobs"]["tokens"][0], "Hi", "{v}");
        assert_eq!(v["choices"][0]["logprobs"]["token_logprobs"][0], -0.25, "{v}");
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(stub);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_completions_engine_error_dropped_and_dead() {
        // Engine reports an error: its status is returned.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, _seen_rx) = std::sync::mpsc::channel();
        let stub = wp28k_stub(rx, seen_tx, wp28k_script_err);
        let st = wp28k_state(tx);
        let r = completions(State(st.clone()), Json(wp28k_body(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), 400);
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Engine drops the oneshot without answering: engine_dead.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, _seen_rx) = std::sync::mpsc::channel();
        let stub = wp28k_stub(rx, seen_tx, wp28k_script_dropped);
        let st = wp28k_state(tx);
        let r = completions(State(st.clone()), Json(wp28k_body(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::engine_dead().status_code());
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // Job queue closed: engine_dead before any token.
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        drop(rx);
        let r = completions(State(wp28k_state(tx)), Json(wp28k_body(serde_json::json!({})))).await;
        assert_eq!(r.status().as_u16(), ApiError::engine_dead().status_code());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28k_completions_streaming_handler_usage_modes() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel();
        let stub = wp28k_stub(rx, seen_tx, wp28k_script_ok);
        let st = wp28k_state(tx);

        // stream + continuous usage + include_usage + logprobs: per-frame usage, trailing usage frame, [DONE].
        let req = wp28k_body(serde_json::json!({
            "stream": true, "max_tokens": 2, "logprobs": 1,
            "stream_options": {"include_usage": true, "continuous_usage_stats": true},
        }));
        let r = completions(State(st.clone()), Json(req)).await;
        assert_eq!(r.status().as_u16(), 200);
        let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("\"text\":\"Hi\"") && s.contains("\"text\":\"!\""), "{s}");
        assert!(s.contains("\"logprobs\""), "{s}");
        assert!(s.contains("\"prompt_tokens\":4"), "{s}");
        assert!(s.contains("\"finish_reason\":\"length\""), "{s}");
        assert!(!s.contains("ignored"), "{s}");
        assert!(s.contains("[DONE]"), "{s}");
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));

        // stream without logprobs: logprob token is plain text, no logprobs key, no usage frames.
        let r = completions(State(st), Json(wp28k_body(serde_json::json!({"stream": true, "max_tokens": 16})))).await;
        let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("\"text\":\"Hi\""), "{s}");
        assert!(!s.contains("\"logprobs\"") && !s.contains("usage"), "{s}");
        assert!(s.contains("\"finish_reason\":\"stop\""), "{s}");
        let _ = seen_rx.recv().unwrap_or_else(|_| panic!("job seen"));
        drop(stub);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28k_completion_extras_and_prompt_variants() {
        // Empty allowed_token_ids adds no extra; raw_prompt adds engine.raw_prompt; no field -> extras None.
        let r = wp28k_body(serde_json::json!({"allowed_token_ids": []}));
        assert!(completion_engine_request(&r, false).extras.is_none());
        let ex = completion_engine_request(&r, true).extras.expect("extras");
        assert_eq!(ex.get("engine.raw_prompt").map(String::as_str), Some("true"));
        assert!(!ex.contains_key("engine.allowed_token_ids"));
        // Multiple prompts: the first is used.
        let r = wp28k_body(serde_json::json!({"prompt": ["one", "two"]}));
        assert_eq!(completion_engine_request(&r, false).messages[0].content.as_deref(), Some("one"));
        // logprobs above the cap clamp to MAX_COMPLETION_LOGPROBS.
        let r = wp28k_body(serde_json::json!({"logprobs": 1000}));
        assert_eq!(completion_engine_request(&r, false).top_logprobs, Some(MAX_COMPLETION_LOGPROBS as u8));
    }

    // q4e_mtp failure shape (state.rs `fail`): Length finish, zero tokens, an error_detail.
    fn radix_hang_script_engine_failed() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        let mut o = wp28k_outcome(4096, 0);
        o.error_detail = Some("q4e_mtp: generate failed: qwen4exp prefill hc_combine_norm failed rc=-1".to_string());
        (vec![TokenEvent::PrefillDone { prompt_tokens: 4096 }], Some(Ok(o)))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn completions_engine_failure_is_finish_error_not_empty_stop() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let (seen_tx, seen_rx) = std::sync::mpsc::channel();
        let stub = wp28k_stub(rx, seen_tx, radix_hang_script_engine_failed);
        let st = wp28k_state(tx);
        // Non-streaming: 0 tokens < max_tokens used to read "stop"; the engine failure is "error".
        let r = completions(State(st.clone()), Json(wp28k_body(serde_json::json!({"max_tokens": 256})))).await;
        let v = wp28k_json(r).await;
        assert_eq!(v["choices"][0]["finish_reason"], "error", "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 0, "{v}");
        let _ = seen_rx.recv().expect("job seen");
        // Streaming: the final frame carries the same finish reason.
        let r = completions(State(st), Json(wp28k_body(serde_json::json!({"stream": true, "max_tokens": 256})))).await;
        let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.expect("body");
        let s = String::from_utf8(body.to_vec()).expect("utf8");
        assert!(s.contains("\"finish_reason\":\"error\"") && !s.contains("\"finish_reason\":\"stop\""), "{s}");
        let _ = seen_rx.recv().expect("job seen");
        drop(stub);
    }

    fn wp33b_err_outcome(tokens: u32, detail: &str) -> Outcome {
        let mut o = wp28k_outcome(4, tokens);
        o.finish_reason = FinishReason::Error;
        o.error_detail = Some(detail.to_string());
        o
    }
    fn wp33b_script_err0() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![], Some(Ok(wp33b_err_outcome(0, "q4e_mtp: generate failed: rc=-1"))))
    }
    fn wp33b_script_cap0() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        let mut o = wp28k_outcome(4, 0);
        o.finish_reason = FinishReason::CapacityExhausted;
        (vec![], Some(Ok(o)))
    }
    fn wp33b_script_err3() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![TokenEvent::Content("ab".to_string())], Some(Ok(wp33b_err_outcome(3, "pool exhausted"))))
    }
    fn wp33b_script_err0_text() -> (Vec<TokenEvent>, Option<Result<Outcome, ApiError>>) {
        (vec![TokenEvent::Content("abc".to_string())], Some(Ok(wp33b_err_outcome(0, "dflash2 round failed"))))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="openai:completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp33b_completions_non_streaming_failed_generate_is_http_error() {
        for (script, status, finish, text) in [
            (wp33b_script_err0 as Script, 500u16, None, None),
            (wp33b_script_cap0 as Script, 503u16, None, None),
            (wp33b_script_err3 as Script, 200u16, Some("error"), Some("ab")),
            (wp33b_script_err0_text as Script, 200u16, Some("error"), Some("abc")),
        ] {
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            let (seen_tx, seen_rx) = std::sync::mpsc::channel();
            let stub = wp28k_stub(rx, seen_tx, script);
            let st = wp28k_state(tx);
            let failed_before = st.metrics.snapshot_session().requests_failed;
            let r = completions(State(st.clone()), Json(wp28k_body(serde_json::json!({"max_tokens": 256})))).await;
            assert_eq!(r.status().as_u16(), status);
            let v = wp28k_json(r).await;
            if let Some(f) = finish {
                assert_eq!(v["choices"][0]["finish_reason"], f, "{v}");
                assert_eq!(v["choices"][0]["text"], text.unwrap(), "{v}");
            } else if status == 500 {
                assert!(v.to_string().contains("generate failed"), "{v}");
            }
            let failed_delta = st.metrics.snapshot_session().requests_failed - failed_before;
            assert_eq!(failed_delta, u64::from(status == 500));
            let _ = seen_rx.recv().expect("job seen");
            drop(st);
            drop(stub);
        }
    }
}
