// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/decisions`: validate, gate, then one raw-prompt letter job per question, serially
//! (plan "Recommended approach" item 3, DA-1..DA-4, DA-7). An AutoThink model reads each question
//! once, and when that first read-out is unsure it thinks (chunked generation with a loop check) and
//! reads again; see `think.rs` and `docs/features/native-decisions-api.md`.

use std::time::Instant;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot};

use super::cache::{self, KeyParts};
use super::config::{self, batching_enabled, DecisionMode, DecisionModel, DecisionsGate, ThinkMode};
use super::prompt::{self, Row, RowKind};
use super::schema::{self, CacheRequest};
use laiath_model::crypto::sha256_hex;
use super::think::{self, Ended};
use super::readout::JobStat;
use super::{job, loops, readout};
use crate::engine::{ChatJob, Job, Outcome, TokenEvent, TOK_CHANNEL_CAPACITY};
use crate::engine_request::EngineRequest;
use crate::error::ApiError;
use crate::protocol::openai::schema::FinishReason;
use crate::state::{AppState, EngineHandles};

/// The engine error detail is cut to its first 300 chars.
fn truncate_detail(s: &str) -> String {
    s.chars().take(300).collect()
}

/// Most thought tokens one request may spend over all its questions. A question whose turn comes after the
/// budget is spent is answered from its first read-out alone, and its `x_meta` entry says so.
pub const DEFAULT_REQUEST_THINK_BUDGET: usize = 8192;
pub const ENV_REQUEST_THINK_BUDGET: &str = "LAIATH_DECISIONS_THINK_BUDGET";

fn request_think_budget() -> usize {
    match std::env::var(ENV_REQUEST_THINK_BUDGET) {
        Err(_) => DEFAULT_REQUEST_THINK_BUDGET,
        Ok(v) => v.trim().parse().unwrap_or_else(|_| {
            tracing::warn!("{ENV_REQUEST_THINK_BUDGET}={v:?} is not a whole number; using {DEFAULT_REQUEST_THINK_BUDGET}");
            DEFAULT_REQUEST_THINK_BUDGET
        }),
    }
}

/// Logs `decisions_cancelled` when the handler future is dropped before the response is built.
struct CancelGuard {
    done: usize,
    total: usize,
    finished: bool,
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if !self.finished {
            tracing::info!("decisions_cancelled done={} total={}", self.done, self.total);
        }
    }
}

/// `ApiError::engine_dead()` as a `DecisionError` (same status, type, code and message), so a per-question failure
/// can carry `error.param`.
fn engine_dead() -> schema::DecisionError {
    let e = ApiError::engine_dead();
    schema::DecisionError {
        status: e.status_code(),
        message: e.to_string(),
        kind: e.kind(),
        param: None,
        code: e.code().to_string(),
    }
}

struct JobOutput {
    text: String,
    top: Option<Vec<(String, u32, f32)>>,
    outcome: Outcome,
}

/// Wait for one member's tokens and outcome; any failure is a 502 `backend_error` (DA-3).
async fn await_member(
    mut tok_rx: mpsc::Receiver<TokenEvent>,
    done_rx: oneshot::Receiver<Result<Outcome, ApiError>>,
) -> Result<JobOutput, schema::DecisionError> {
    let mut text = String::new();
    let mut top: Option<Vec<(String, u32, f32)>> = None;
    while let Some(ev) = tok_rx.recv().await {
        match ev {
            TokenEvent::Content(t) => text.push_str(&t),
            TokenEvent::ContentLogprob { text: t, top: tp, .. } => {
                text.push_str(&t);
                if top.is_none() {
                    top = Some(tp);
                }
            }
            _ => {}
        }
    }
    match done_rx.await {
        Ok(Ok(outcome)) => Ok(JobOutput { text, top, outcome }),
        Ok(Err(e)) => Err(schema::backend_error(
            format!(
                "the engine rejected a decision readout call ({}): {}",
                e.status_code(),
                truncate_detail(&e.to_string())
            ),
            502,
        )),
        Err(_) => Err(engine_dead()),
    }
}

/// One member's channels and the `ChatJob` that carries the other ends to the engine.
fn member(mut request: EngineRequest, model_id: &str) -> (ChatJob, mpsc::Receiver<TokenEvent>, oneshot::Receiver<Result<Outcome, ApiError>>) {
    request.model = model_id.to_string();
    let (tok_tx, tok_rx) = mpsc::channel(TOK_CHANNEL_CAPACITY);
    let (done_tx, done_rx) = oneshot::channel();
    (ChatJob { engine_request: request, tok_tx, done: done_tx, arrived_at: Instant::now() }, tok_rx, done_rx)
}

/// Submit one engine job and wait for it.
async fn run_job(engine: &EngineHandles, model_id: &str, request: EngineRequest) -> Result<JobOutput, schema::DecisionError> {
    let (chat, tok_rx, done_rx) = member(request, model_id);
    if engine.job_tx.send(Job::Chat(chat)).is_err() {
        return Err(engine_dead());
    }
    await_member(tok_rx, done_rx).await
}

/// Submit the N question jobs of one request as ONE `Job::Group` and wait for all members (CT-1). A failing member
/// fails the whole group (the engine fails every member, CT-5), reported with the first member's error. Dropping this
/// future drops every member's receiver, which cancels all N engine handles.
async fn run_group(engine: &EngineHandles, model_id: &str, requests: Vec<EngineRequest>) -> Result<Vec<JobOutput>, schema::DecisionError> {
    let mut chats = Vec::with_capacity(requests.len());
    let mut waits = Vec::with_capacity(requests.len());
    for r in requests {
        let (chat, tok_rx, done_rx) = member(r, model_id);
        chats.push(chat);
        waits.push(await_member(tok_rx, done_rx));
    }
    if engine.job_tx.send(Job::Group(chats)).is_err() {
        return Err(engine_dead());
    }
    futures_util::future::join_all(waits).await.into_iter().collect()
}

/// Group ids are unique per API process and never 0.
fn next_group_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn temperature_of(dm: &DecisionModel, kind: RowKind) -> f64 {
    match kind {
        RowKind::Noul => dm.temperatures.noul,
        RowKind::Choice => dm.temperatures.choice,
        RowKind::Score => dm.temperatures.score,
    }
}

fn think_temperature_of(dm: &DecisionModel, kind: RowKind) -> f64 {
    match kind {
        RowKind::Noul => dm.auto.think_temperature.noul,
        RowKind::Choice => dm.auto.think_temperature.choice,
        RowKind::Score => dm.auto.think_temperature.score,
    }
}

/// What limited a thought's token budget.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cap {
    Question,
    Request,
    Context,
}

struct Staged {
    probabilities: Vec<f64>,
    meta: Value,
    thought_tokens: usize,
    /// Engine jobs the thinking half submitted (think chunks and the after-thought read), and the prefill forwards they ran.
    jobs: u32,
    forwards: u32,
}

fn one_pass_meta(reason: &str, first_top: f64) -> Value {
    json!({"mode": "one_pass", "reason": reason, "think_tokens": 0, "first_pass_top": first_top})
}

/// The thinking half of an AutoThink question: decide whether to think, think, read again, mix.
#[allow(clippy::too_many_arguments)]
async fn think_stage(
    engine: &EngineHandles,
    model_id: &str,
    dm: &DecisionModel,
    max_ctx: usize,
    allow_think: bool,
    row: &Row,
    p0: Vec<f64>,
    n_in: usize,
    request_left: usize,
    ids: &[u32],
) -> Result<Staged, schema::DecisionError> {
    let auto = &dm.auto;
    let top = p0.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let wanted = allow_think
        && match auto.think_mode {
            ThinkMode::Never => false,
            ThinkMode::Always => true,
            ThinkMode::Auto => top < auto.gate,
        };
    if !wanted {
        let reason = if allow_think && auto.think_mode != ThinkMode::Never { "confident" } else { "think_never" };
        return Ok(Staged { meta: one_pass_meta(reason, top), probabilities: p0, thought_tokens: 0, jobs: 0, forwards: 0 });
    }
    let room = max_ctx.saturating_sub(n_in).saturating_sub(think::CONTEXT_MARGIN);
    if room <= think::MIN_ROOM {
        tracing::warn!("decisions_degraded reason=no_context_room prompt_tokens={n_in} max_ctx={max_ctx}");
        return Ok(Staged { meta: one_pass_meta("no_context_room", top), probabilities: p0, thought_tokens: 0, jobs: 0, forwards: 0 });
    }
    if request_left < think::MIN_ROOM {
        tracing::warn!("decisions_degraded reason=request_budget_exhausted");
        return Ok(Staged { meta: one_pass_meta("request_budget_exhausted", top), probabilities: p0, thought_tokens: 0, jobs: 0, forwards: 0 });
    }
    let (budget, cap) = [(auto.budget, Cap::Question), (request_left, Cap::Request), (room, Cap::Context)]
        .into_iter()
        .min_by_key(|(b, _)| *b)
        .expect("three caps");

    let render = |m: &[laiath_model::tokenizer::ChatMessage]| dm.tokenizer.render_chat_template_text(m, true, Some(true));
    let msgs = prompt::messages(row).map_err(|e| schema::backend_error(format!("could not render the decision prompt: {e}"), 500))?;
    let base = think::think_prompt(&render, &msgs)
        .map_err(|e| schema::backend_error(format!("could not render the thinking prompt: {e}"), 500))?;
    let prompt = format!("{base}{}", auto.prefix);
    let seed = think::seed_of(&prompt);

    let (mut text, mut tokens, mut ended, mut round) = (String::new(), 0usize, Ended::Budget, 0u64);
    let (mut jobs, mut forwards) = (0u32, 0u32);
    while tokens < budget {
        let step = if auto.chunk_tokens > 0 { auto.chunk_tokens.min(budget - tokens) } else { budget };
        let req = job::think_request(format!("{prompt}{text}"), step, &auto.sampling, think::chunk_seed(seed, round));
        let out = run_job(engine, model_id, req).await?;
        jobs += 1;
        forwards = forwards.saturating_add(out.outcome.features.prefill_forwards);
        text.push_str(&out.text);
        let got = out.outcome.completion_tokens as usize;
        tokens += got;
        match out.outcome.finish_reason {
            FinishReason::Stop => {
                ended = Ended::Closed;
                break;
            }
            FinishReason::Length => {}
            other => {
                return Err(schema::backend_error(
                    format!("the engine did not finish a thought chunk ({other:?}); no answer was produced"),
                    502,
                ))
            }
        }
        if auto.chunk_tokens == 0 || got == 0 {
            break;
        }
        if loops::looping(&text) {
            text = loops::cut_loop(&text);
            ended = Ended::Loop;
            break;
        }
        round += 1;
    }

    let thought = think::clean_thought(auto, &text);
    let read = think::read_prompt(auto, &base, &thought, ended);
    let after = run_job(engine, model_id, job::job_request(read, ids)).await?;
    jobs += 1;
    forwards = forwards.saturating_add(after.outcome.features.prefill_forwards);
    let temp = temperature_of(dm, row.kind);
    let reason = match (ended, cap) {
        (Ended::Closed, _) => "thought_closed",
        (Ended::Loop, _) => "loop_cut",
        (Ended::Budget, Cap::Question) => "question_budget_exhausted",
        (Ended::Budget, Cap::Request) => "request_budget_exhausted",
        (Ended::Budget, Cap::Context) => "context_limit",
    };
    let Some(z1) = after.top.as_deref().and_then(|t| readout::letter_logprobs(t, ids)) else {
        tracing::warn!("decisions_degraded reason=post_thought_readout_failed think_tokens={tokens}");
        let mut meta = one_pass_meta("post_thought_readout_failed", top);
        meta["think_tokens"] = json!(tokens);
        return Ok(Staged { meta, probabilities: p0, thought_tokens: tokens, jobs, forwards });
    };
    let p1 = readout::retemper(&readout::probabilities(&z1, temp), temp, think_temperature_of(dm, row.kind));
    let p = readout::mixture(&p0, &p1, auto.mix);
    if reason != "thought_closed" {
        tracing::warn!("decisions_degraded reason={reason} think_tokens={tokens}");
    }
    Ok(Staged {
        probabilities: p,
        meta: json!({"mode": "thought", "reason": reason, "think_tokens": tokens, "first_pass_top": top}),
        thought_tokens: tokens,
        jobs,
        forwards,
    })
}

/// `POST /v1/admin/decisions/cache/flush`: drop the exact result cache. Body (optional): `{"tenant": "<digest>"}` drops
/// only that tenant's entries; an empty body or `{}` drops everything. Answers `{"flushed": n, "scope": "tenant"|"all"}`.
/// Like the preflight it is an engine-internal endpoint: MS1 is the only caller, and it never lets a tenant flush
/// more than its own entries.
pub async fn flush_cache(State(state): State<AppState>, body: Bytes) -> Response {
    let tenant: Option<String> = if body.iter().all(u8::is_ascii_whitespace) {
        None
    } else {
        match serde_json::from_slice::<Value>(&body) {
            Ok(Value::Object(o)) => {
                if let Some(k) = o.keys().find(|k| k.as_str() != "tenant") {
                    return schema::invalid_request(format!("Unknown field '{k}' (known: tenant)."), k, None).into_response();
                }
                match o.get("tenant") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(t)) if !t.trim().is_empty() => Some(t.trim().to_string()),
                    Some(_) => {
                        return schema::invalid_request("'tenant' must be a non-empty string.", "tenant", None).into_response()
                    }
                }
            }
            _ => return schema::invalid_request("Request body must be a JSON object.", "body", None).into_response(),
        }
    };
    let DecisionsGate::Ready(dm) = &*state.decisions else {
        return schema::capability_unsupported("Decisions are not available on this server, so there is no result cache.", "model")
            .into_response();
    };
    let flushed = dm.cache.flush(tenant.as_deref());
    let scope = if tenant.is_some() { "tenant" } else { "all" };
    tracing::info!("decisions_cache flush scope={scope} flushed={flushed}");
    Json(json!({"flushed": flushed, "scope": scope})).into_response()
}

/// The cache receipt (`x_meta.cache`). `requested` is what the caller asked for (absent without a `cache` object) and
/// `applied` what was done: only a hit or a miss of a served `tenant` request used the cache; everything else is a
/// bypass, with the reason when the cache was asked for and not used.
fn receipt(ask: Option<&CacheRequest>, status: &str, source: &str, reason: Option<&str>) -> Value {
    let used = matches!(status, "hit" | "miss");
    let mut m = json!({"status": status, "result_source": source, "key_version": cache::KEY_SCHEMA_VERSION});
    if let Some(a) = ask {
        m["requested"] = json!({"scope": a.scope, "ttl_s": a.ttl_s});
    }
    m["applied"] = match ask {
        Some(a) if used => json!({"scope": "tenant", "ttl_s": a.ttl_s}),
        _ => json!({"scope": "none"}),
    };
    if used {
        m["ttl_s"] = m["applied"]["ttl_s"].clone();
    }
    if let Some(r) = reason {
        m["degradation_reason"] = json!(r);
    }
    m
}

/// Why a request that asked for the cache is answered without it, if it is.
fn bypass_reason(ask: &CacheRequest) -> Option<&'static str> {
    match ask.scope.as_str() {
        "none" => None,
        "tenant" if !cache::limits().enabled => Some("cache_disabled"),
        "tenant" if ask.spec.is_none() => Some("versions_missing"),
        "tenant" => None,
        _ => Some("scope_unsupported"),
    }
}

/// The stored answer for `key` as a response, with the savings counted; `None` when there is none.
///
/// `first` is the arrival time of the request when this is its first lookup: that lookup is timed, and a hit also records
/// the time to a ready response. A later lookup (after waiting for another request, or the check right after claiming
/// the key) passes `None` and is not timed.
fn cached_response(dm: &DecisionModel, key: &str, ask: &CacheRequest, coalesced: bool, first: Option<Instant>) -> Option<Response> {
    let t = Instant::now();
    let found = dm.cache.lookup(key, t);
    if first.is_some() {
        dm.cache.observe_lookup(t.elapsed());
    }
    let (stored, age_s, ttl_s) = found?;
    let mut out = serde_json::from_str::<Value>(&stored).ok()?;
    tracing::info!("decisions_cache hit key={} age_s={age_s} coalesced={coalesced}", &key[..12]);
    let questions = out["answers"].as_array().map_or(0, |a| a.len() as u64);
    let input_tokens = out["usage"]["input_tokens"].as_u64().unwrap_or(0);
    dm.cache.note_hit(questions, input_tokens, coalesced);
    let mut meta = receipt(Some(ask), "hit", "exact_cache", None);
    // the entry's own TTL (the key does not include `ttl_s`), so that age_s + expires_in_s = ttl_s
    meta["applied"]["ttl_s"] = json!(ttl_s);
    meta["ttl_s"] = json!(ttl_s);
    meta["age_s"] = json!(age_s);
    meta["expires_in_s"] = json!(cache::expires_in_s(ttl_s, age_s));
    if coalesced {
        meta["coalesced"] = json!(true);
    }
    set_cache_meta(&mut out, meta);
    set_coalesce_meta(&mut out, readout::coalesce_hit(questions as usize));
    let resp = Json(out).into_response();
    if let Some(arrived) = first {
        dm.cache.observe_hit(arrived.elapsed());
    }
    Some(resp)
}

/// The `X-Laiath-Tenant` header, trimmed; `None` when absent or empty.
fn tenant_header(headers: &HeaderMap) -> Option<&str> {
    headers.get(cache::TENANT_HEADER).and_then(|v| v.to_str().ok()).map(str::trim).filter(|t| !t.is_empty())
}

fn tenant_required() -> schema::DecisionError {
    schema::invalid_request(
        "cache.scope \"tenant\" needs the X-Laiath-Tenant header (the tenant partition); the request was not served from or stored in the cache.",
        "cache.scope",
        Some("cache_tenant_required"),
    )
}

/// The `X-Laiath-Tenant` header value as `x_coalesce_check.tenant` compares it: trimmed, missing = `""`.
fn request_tenant(headers: &HeaderMap) -> &str {
    headers.get(cache::TENANT_HEADER).and_then(|v| v.to_str().ok()).map(str::trim).unwrap_or("")
}

fn set_cache_meta(out: &mut Value, meta: Value) {
    if out.get("x_meta").is_none() {
        out["x_meta"] = json!({});
    }
    out["x_meta"]["cache"] = meta;
}

fn set_coalesce_meta(out: &mut Value, meta: Value) {
    if out.get("x_meta").is_none() {
        out["x_meta"] = json!({});
    }
    out["x_meta"]["coalesce"] = meta;
}

pub async fn decisions(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    decisions_with(state, headers, body, batching_enabled()).await
}

/// `decisions` with the batching switch given (the handler tests pin it; the route reads the environment once).
async fn decisions_with(state: AppState, headers: HeaderMap, body: Bytes, batching: bool) -> Response {
    let arrived = Instant::now();
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };
    let req = match schema::parse_body(&body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let Some((model_id, _)) = state.resolve_model_unified(&req.model) else {
        return schema::model_not_found(&req.model).into_response();
    };
    let dm = match &*state.decisions {
        DecisionsGate::Ready(m) => m.clone(),
        DecisionsGate::Unavailable(reason) => {
            tracing::warn!("decisions unavailable for model {}: {reason}", req.model);
            return schema::capability_unsupported(
                format!(
                    "Decision readout is not configured on this server for model `{}`.",
                    req.model
                ),
                "model",
            )
            .into_response();
        }
    };

    // `x_coalesce_check`: refuse a merged request the served model cannot honour before the cache and any job.
    if let Some(check) = &req.coalesce_check {
        let model = dm.clone();
        let served = match tokio::task::spawn_blocking(move || model.identity().map(str::to_string)).await {
            Ok(Ok(i)) => i,
            Ok(Err(e)) => {
                return schema::backend_error(format!("cannot identify the model for x_coalesce_check: {e}"), 500).into_response()
            }
            Err(_) => return schema::backend_error("cannot identify the model for x_coalesce_check", 500).into_response(),
        };
        let mismatch = if check.model_revision != served {
            Some(("model_revision", format!("expected {}, served {served}", check.model_revision)))
        } else if check.mode != dm.mode.name() {
            Some(("mode", format!("expected {}, served {}", check.mode, dm.mode.name())))
        } else if check.questions != req.questions.len() as u64 {
            Some(("questions", format!("expected {}, request has {}", check.questions, req.questions.len())))
        } else if check.tenant.as_deref().is_some_and(|t| t != request_tenant(&headers)) {
            Some(("tenant", "the X-Laiath-Tenant header differs".to_string()))
        } else if check.state_digest.as_deref().is_some_and(|d| d != sha256_hex(req.state.as_bytes())) {
            Some(("state_digest", "sha256 of the input differs".to_string()))
        } else {
            None
        };
        if let Some((field, detail)) = mismatch {
            return schema::capability_unsupported(
                format!("x_coalesce_check.{field} does not match what this server serves ({detail})."),
                &format!("x_coalesce_check.{field}"),
            )
            .into_response();
        }
    }

    // Exact result cache: only a `tenant` request is served from it, and only while the switch is on.
    let bypass = req.cache.as_ref().and_then(bypass_reason);
    // a tenant-scoped request is a security boundary even when it is served uncached for its versions
    if bypass == Some("versions_missing") && tenant_header(&headers).is_none() {
        return tenant_required().into_response();
    }
    let cache_ctx: Option<(String, CacheRequest, String)> = match &req.cache {
        Some(ask) if ask.scope == "tenant" && bypass.is_none() => {
            let spec = ask.spec.as_ref().expect("a tenant request carries its cache spec");
            let Some(tenant) = tenant_header(&headers) else {
                return tenant_required().into_response();
            };
            let model = dm.clone();
            let identity = match tokio::task::spawn_blocking(move || model.identity().map(str::to_string)).await {
                Ok(Ok(i)) => i,
                Ok(Err(e)) => {
                    return schema::backend_error(format!("cannot identify the model for the exact result cache: {e}"), 500)
                        .into_response()
                }
                Err(_) => return schema::backend_error("cannot identify the model for the exact result cache", 500).into_response(),
            };
            let request = format!("{:?}|{}|{}", (&req.state, &req.questions), req.allow_think, request_think_budget());
            let key = cache::key(&KeyParts {
                model_identity: &identity,
                settings: &dm.settings_fingerprint(),
                request: &request,
                tenant,
                versions: &spec.versions,
            });
            Some((key, ask.clone(), tenant.to_string()))
        }
        _ => None,
    };

    // Single-flight: an identical request that is already computing answers this one when it finishes. The owner
    // holds `_flight` until the answer is stored (or the request fails or is cancelled, which wakes the next waiter).
    let mut _flight = None;
    match &cache_ctx {
        None => dm.cache.note_bypass(bypass),
        Some((key, ask, _)) => {
            let mut coalesced = false;
            loop {
                if let Some(resp) = cached_response(&dm, key, ask, coalesced, (!coalesced).then_some(arrived)) {
                    return resp;
                }
                match dm.cache.claim(key) {
                    cache::Claim::Wait(mut done) => {
                        coalesced = true;
                        let _ = done.changed().await;
                    }
                    cache::Claim::Owner(flight) => {
                        // the previous owner may have stored the answer between our lookup and our claim
                        if let Some(resp) = cached_response(&dm, key, ask, coalesced, None) {
                            return resp;
                        }
                        dm.cache.note_miss();
                        _flight = Some(flight);
                        break;
                    }
                }
            }
        }
    }

    let total = req.questions.len();
    let autothink = dm.mode == DecisionMode::AutoThink;
    let mut guard = CancelGuard { done: 0, total, finished: false };
    let result: Result<_, schema::DecisionError> = async {
        let mut answers = Vec::with_capacity(total);
        let mut metas: Vec<Value> = Vec::new();
        let mut stats: Vec<JobStat> = Vec::with_capacity(total);
        let (mut other_jobs, mut other_forwards) = (0u32, 0u32);
        // N > 1, switch on (AutoThink: radix on, plain KV): one `Job::Group` for all N first read-outs (CT-1, CT-A1); the loop below then only reads results.
        let mut grouped: Option<std::vec::IntoIter<JobOutput>> = None;
        if job::use_group(dm.mode, total, batching, config::radix_enabled(), config::kv_plain_bf16()) {
            let gid = next_group_id();
            let mut requests = Vec::with_capacity(total);
            for (i, q) in req.questions.iter().enumerate() {
                let row = prompt::row_from_question(&req.state, q);
                let rendered = prompt::render_prompt(&|m| dm.tokenizer.render_chat_template_text(m, true, Some(false)), &row)
                    .map_err(|e| schema::backend_error(format!("could not render the decision prompt: {e}"), 500).with_param(format!("questions[{i}]")))?;
                let mut r = job::job_request(rendered, &dm.letter_token_ids[..row.options.len()]);
                job::group_extras(&mut r, gid, total, i, autothink);
                requests.push(r);
            }
            // a group failure fails every member: it names the first question (CT-9)
            let outs = run_group(engine, &model_id, requests).await.map_err(|e| e.with_param("questions[0]".to_string()))?;
            grouped = Some(outs.into_iter());
        }
        let (mut sum_prompt, mut sum_cached, mut refusals, mut sum_thought) = (0u32, 0u32, 0usize, 0usize);
        let mut request_left = request_think_budget();
        for (i, q) in req.questions.iter().enumerate() {
            let param = || format!("questions[{i}]");
            let row = prompt::row_from_question(&req.state, q);
            let rendered = match prompt::render_prompt(
                &|m| dm.tokenizer.render_chat_template_text(m, true, Some(false)),
                &row,
            ) {
                Ok(p) => p,
                Err(e) => {
                    return Err(schema::backend_error(format!("could not render the decision prompt: {e}"), 500).with_param(param()))
                }
            };
            let n = row.options.len();
            let ids = &dm.letter_token_ids[..n];
            let first = match grouped.as_mut() {
                Some(outs) => outs.next().expect("one group result per question"),
                None => run_job(engine, &model_id, job::job_request(rendered, ids))
                    .await
                    .map_err(|e| e.with_param(param()))?,
            };
            stats.push(JobStat {
                prompt_tokens: first.outcome.prompt_tokens,
                actual_prefill_tokens: first.outcome.actual_prefill_tokens,
                prefill_forwards: first.outcome.features.prefill_forwards,
                prefill_group_fwd_id: first.outcome.features.prefill_group_fwd_id,
                is_group: grouped.is_some(),
            });
            sum_prompt = sum_prompt.saturating_add(first.outcome.prompt_tokens);
            sum_cached = sum_cached
                .saturating_add(first.outcome.prompt_tokens.saturating_sub(first.outcome.actual_prefill_tokens));

            let temp = temperature_of(&dm, row.kind);
            let p0 = first
                .top
                .as_deref()
                .and_then(|t| readout::letter_logprobs(t, ids))
                .map(|z| readout::probabilities(&z, temp));
            let answer = match p0 {
                None => {
                    refusals += 1;
                    metas.push(one_pass_meta("readout_unavailable", 0.0));
                    readout::refusal(q)
                }
                Some(p0) if !autothink => readout::answer(q, &p0),
                Some(p0) => {
                    let staged = think_stage(
                        engine,
                        &model_id,
                        &dm,
                        state.max_ctx,
                        req.allow_think,
                        &row,
                        p0,
                        first.outcome.prompt_tokens as usize,
                        request_left,
                        ids,
                    )
                    .await
                    .map_err(|e| e.with_param(param()))?;
                    request_left = request_left.saturating_sub(staged.thought_tokens);
                    other_jobs += staged.jobs;
                    other_forwards = other_forwards.saturating_add(staged.forwards);
                    sum_thought += staged.thought_tokens;
                    metas.push(staged.meta);
                    readout::answer(q, &staged.probabilities)
                }
            };
            answers.push(answer);
            guard.done += 1;
        }
        guard.finished = true;
        Ok((answers, metas, sum_prompt, sum_cached, refusals, sum_thought, stats, other_jobs, other_forwards))
    }
    .await;
    guard.finished = true;
    let (answers, metas, sum_prompt, sum_cached, refusals, sum_thought, stats, other_jobs, other_forwards) = match result {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    tracing::info!(
        "decisions_done questions={total} refusals={refusals} input_tokens={sum_prompt} think_tokens={sum_thought}"
    );
    let mut out = json!({
        "model": engine.model_card.id,
        "answers": answers,
        "usage": if autothink {
            readout::usage_with_thinking(sum_prompt, sum_cached, u32::try_from(sum_thought).unwrap_or(u32::MAX))
        } else {
            readout::usage(sum_prompt, sum_cached)
        },
    });
    // Only a normal answer is stored: no refusal, and no degraded AutoThink question.
    let cacheable = refusals == 0
        && metas.iter().all(|m| matches!(m["reason"].as_str(), Some("confident" | "thought_closed" | "think_never")));
    if autothink {
        out["x_meta"] = json!({"decisions": metas});
    }
    match &cache_ctx {
        Some((key, ask, tenant)) => {
            let stored = cacheable
                && dm.cache.put(key.clone(), tenant, out.to_string(), std::time::Duration::from_secs(ask.ttl_s), Instant::now());
            if !cacheable {
                dm.cache.note_skipped();
            }
            tracing::info!("decisions_cache miss key={} stored={stored}", &key[..12]);
            let mut meta = receipt(Some(ask), "miss", "model", None);
            meta["stored"] = json!(stored);
            if stored {
                meta["expires_in_s"] = json!(ask.ttl_s);
            } else {
                meta["not_stored_reason"] = json!(if cacheable { "too_large" } else { "refusal_or_degraded_answer" });
            }
            set_cache_meta(&mut out, meta);
        }
        None => set_cache_meta(&mut out, receipt(req.cache.as_ref(), "bypass", "model", bypass)),
    }
    // After `cache.put`: the stored answer never carries a receipt, and a replay gets its own (CT-6).
    set_coalesce_meta(&mut out, readout::coalesce_receipt(total, &stats, other_jobs, other_forwards));
    Json(out).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::config::test_support::{ready_autothink_gate, ready_gate};
    use crate::protocol::openai::schema::ModelCard;

    fn state(job_tx: std::sync::mpsc::Sender<Job>) -> AppState {
        state_with_gate(job_tx, ready_gate())
    }

    fn state_with_gate(job_tx: std::sync::mpsc::Sender<Job>, gate: DecisionsGate) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<EngineHandles>> = Default::default();
        let _ = slot.set(EngineHandles {
            job_tx,
            model_card: std::sync::Arc::new(ModelCard { id: "test-model".into(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35".to_string(),
            engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
        });
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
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
            decisions: std::sync::Arc::new(gate),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn questions(n: usize) -> Vec<Value> {
        (0..n).map(|i| json!({"type": "predicate", "name": format!("q{i}"), "instructions": "Is it?"})).collect()
    }

    async fn post_with(st: &AppState, body: Value, batching: bool) -> (u16, Value) {
        let resp = decisions_with(st.clone(), HeaderMap::new(), Bytes::from(body.to_string()), batching).await;
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    async fn post(st: &AppState, body: Value) -> (u16, Value) {
        post_with(st, body, false).await
    }

    fn outcome() -> Outcome {
        Outcome {
            prompt_tokens: 40, completion_tokens: 1, reasoning_tokens: 0, content_tokens: 1, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: FinishReason::Length,
            actual_prefill_tokens: 40, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0, matched_stop_sequence: None,
        }
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn coalesce_check_tenant_and_digest() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let st = state(tx);
        let DecisionsGate::Ready(dm) = &*st.decisions else { panic!("ready gate") };
        let dm = dm.clone();
        let revision = tokio::task::spawn_blocking(move || dm.identity().map(str::to_string)).await.unwrap().unwrap();
        let input = "Evidence.";
        let good = sha256_hex(input.as_bytes());
        let base = json!({"model_revision": revision, "mode": "instant", "questions": 2});
        let with = |extra: Value| {
            let mut c = base.clone();
            for (k, v) in extra.as_object().unwrap() {
                c[k] = v.clone();
            }
            json!({"model": "test-model", "input": input, "questions": questions(2), "x_coalesce_check": c})
        };
        // no X-Laiath-Tenant header is sent by `post`: the missing header is "", so a non-empty tenant mismatches
        for (extra, param) in [
            (json!({"tenant": "acme"}), "x_coalesce_check.tenant"),
            (json!({"state_digest": "0".repeat(64)}), "x_coalesce_check.state_digest"),
            (json!({"tenant": "", "state_digest": sha256_hex(b"Evidence. ")}), "x_coalesce_check.state_digest"),
        ] {
            let (status, v) = post(&st, with(extra)).await;
            assert_eq!(status, 409, "{v}");
            assert_eq!((v["error"]["code"].as_str(), v["error"]["param"].as_str()), (Some("capability_unsupported"), Some(param)), "{v}");
        }
        assert!(matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)), "a mismatch must not reach the engine");
        // matching values pass the check (with the engine gone the request then fails downstream, never at the check)
        drop(rx);
        let mut hdr = HeaderMap::new();
        hdr.insert(cache::TENANT_HEADER, "acme".parse().unwrap());
        let resp = decisions_with(st.clone(), hdr.clone(), Bytes::from(with(json!({"tenant": "acme"})).to_string()), false).await;
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        let v: Value = serde_json::from_slice(&bytes).expect("json body");
        assert_ne!(v["error"]["code"].as_str(), Some("capability_unsupported"), "{v}");
        let resp = decisions_with(st.clone(), hdr, Bytes::from(with(json!({"tenant": ""})).to_string()), false).await;
        assert_eq!(resp.status().as_u16(), 409);
        for extra in [json!({}), json!({"tenant": ""}), json!({"state_digest": good}), json!({"tenant": "", "state_digest": good})] {
            let (_, v) = post(&st, with(extra)).await;
            assert_ne!(v["error"]["code"].as_str(), Some("capability_unsupported"), "{v}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn coalesce_check_mismatch_no_job() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let st = state(tx);
        let DecisionsGate::Ready(dm) = &*st.decisions else { panic!("ready gate") };
        let dm = dm.clone();
        let revision = tokio::task::spawn_blocking(move || dm.identity().map(str::to_string)).await.unwrap().unwrap();
        // (check, expected param)
        let rows = [
            (json!({"model_revision": "0".repeat(64), "mode": "instant", "questions": 2}), "x_coalesce_check.model_revision"),
            (json!({"model_revision": revision, "mode": "autothink", "questions": 2}), "x_coalesce_check.mode"),
            (json!({"model_revision": revision, "mode": "instant", "questions": 3}), "x_coalesce_check.questions"),
        ];
        for (check, param) in rows {
            let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(2), "x_coalesce_check": check});
            let (status, v) = post(&st, body).await;
            assert_eq!(status, 409, "{v}");
            assert_eq!((v["error"]["code"].as_str(), v["error"]["param"].as_str()), (Some("capability_unsupported"), Some(param)), "{v}");
        }
        assert!(matches!(rx.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)), "a mismatch must not reach the engine");
        println!("COALESCE_CHECK_MISMATCH rows=3 status=409 jobs=0");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn error_param_first_failing_question() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        // Answers question 0, then drops the channel so question 1 cannot be submitted.
        let stub = std::thread::spawn(move || {
            if let Ok(Job::Chat(job)) = rx.recv() {
                let ids: Vec<u32> = job.engine_request.extras.as_ref().expect("extras")["engine.allowed_token_ids"]
                    .split(',')
                    .map(|x| x.parse().expect("token id"))
                    .collect();
                let top: Vec<(String, u32, f32)> =
                    ids.iter().zip([0.0f32, -10.0]).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
                let _ = job.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                let _ = job.done.send(Ok(outcome()));
            }
        });
        let st = state(tx);
        let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(3)});
        let (status, v) = post(&st, body).await;
        assert!(stub.join().is_ok(), "joined thread panicked");
        assert_eq!(status, 500, "{v}");
        assert_eq!(
            (v["error"]["type"].as_str(), v["error"]["code"].as_str(), v["error"]["param"].as_str()),
            (Some("server_error"), Some("engine_dead"), Some("questions[1]")),
            "{v}"
        );
        assert!(v.get("answers").is_none(), "no partial answers: {v}");
        println!("ERROR_PARAM param=questions[1] status=500");

        // group row: a failing member fails the whole group, named questions[0], no answers and no receipt
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = group_stub(rx, Some(2));
        let st = state(tx);
        let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(3)});
        let (status, v) = post_with(&st, body, true).await;
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");
        assert_eq!(status, 502, "{v}");
        assert_eq!(v["error"]["param"].as_str(), Some("questions[0]"), "{v}");
        assert!(v.get("answers").is_none() && v.get("x_meta").is_none(), "no answers or receipt in an error: {v}");
        println!("ERROR_PARAM param=questions[0] group status=502");
    }

    /// Answers every member of a `Job::Group` with a sure letter read-out, one shared group forward id.
    fn group_stub(rx: std::sync::mpsc::Receiver<Job>, fail_member: Option<usize>) -> std::thread::JoinHandle<usize> {
        std::thread::spawn(move || {
            let mut groups = 0;
            while let Ok(job) = rx.recv() {
                let Job::Group(members) = job else { panic!("only group jobs expected") };
                groups += 1;
                for (i, m) in members.into_iter().enumerate() {
                    let e = m.engine_request.extras.as_ref().expect("extras");
                    assert_eq!(e["engine.prefill_group_size"], "3");
                    assert_eq!(e["engine.prefill_group_index"], i.to_string());
                    if fail_member == Some(i) {
                        let _ = m.done.send(Err(ApiError::internal("group failed".to_string())));
                        continue;
                    }
                    let ids: Vec<u32> = e["engine.allowed_token_ids"].split(',').map(|x| x.parse().expect("token id")).collect();
                    let top: Vec<(String, u32, f32)> = ids.iter().zip([0.0f32, -10.0]).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
                    let _ = m.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                    let mut o = outcome();
                    o.features.prefill_forwards = 1;
                    o.features.prefill_group_fwd_id = 5;
                    let _ = m.done.send(Ok(o));
                }
            }
            groups
        })
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn cache_put_excludes_coalesce() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = group_stub(rx, None);
        let st = state(tx);
        let DecisionsGate::Ready(dm) = &*st.decisions else { panic!("ready gate") };
        let dm = dm.clone();
        let body = json!({
            "model": "test-model", "input": "Evidence.", "questions": questions(3),
            "cache": {"scope": "tenant", "ttl_s": 60, "versions": {"policy": "7", "schema": "1", "external_state": "2"}},
        });
        let bytes = Bytes::from(body.to_string());
        let call = |batching: bool| {
            let (st, bytes) = (st.clone(), bytes.clone());
            async move {
                let mut h = HeaderMap::new();
                h.insert(cache::TENANT_HEADER, "tenant-a".parse().unwrap());
                let resp = decisions_with(st, h, bytes, batching).await;
                let b = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
                serde_json::from_slice::<Value>(&b).expect("json")
            }
        };
        let first = call(true).await;
        let c = &first["x_meta"]["coalesce"];
        assert_eq!(
            (c["questions"].as_u64(), c["engine_jobs"].as_u64(), c["prefill_forwards"].as_u64(), c["mode"].as_str()),
            (Some(3), Some(1), Some(1), Some("batched_forward")),
            "{first}"
        );
        // the stored JSON, found through the key the handler computes
        let req = schema::parse_body(&bytes).expect("parse");
        let spec = req.cache.as_ref().and_then(|a| a.spec.as_ref()).expect("spec");
        let model = dm.clone();
        let identity = tokio::task::spawn_blocking(move || model.identity().map(str::to_string)).await.unwrap().unwrap();
        let key = cache::key(&KeyParts {
            model_identity: &identity,
            settings: &dm.settings_fingerprint(),
            request: &format!("{:?}|{}|{}", (&req.state, &req.questions), req.allow_think, request_think_budget()),
            tenant: "tenant-a",
            versions: &spec.versions,
        });
        let (stored, _) = dm.cache.get(&key, Instant::now()).expect("the answer was stored");
        let stored: Value = serde_json::from_str(&stored).expect("stored json");
        assert!(stored.get("x_meta").and_then(|m| m.get("coalesce")).is_none(), "stored JSON has a receipt: {stored}");
        // the replay: same answers bit for bit, its own receipt (no job, no forward)
        let replay = call(true).await;
        assert_eq!(replay["answers"], first["answers"]);
        assert_eq!(replay["usage"], first["usage"]);
        assert_eq!(replay["x_meta"]["cache"]["result_source"], "exact_cache");
        assert_eq!(
            replay["x_meta"]["coalesce"],
            json!({"questions": 3, "engine_jobs": 0, "prefill_forwards": 0, "state_tokens": 0, "cached_tokens": 0, "mode": "none"})
        );
        drop(st);
        assert_eq!(stub.join().unwrap_or_else(|_| panic!("stub")), 1, "one group job, none for the replay");
    }

    /// Letter ids of a read-out request, as the sure/unsure `(text, id, logprob)` top list.
    fn readout_top(m: &EngineRequest, sure: bool) -> (Vec<u32>, Vec<(String, u32, f32)>) {
        let ids: Vec<u32> = m.extras.as_ref().expect("extras")["engine.allowed_token_ids"].split(',').map(|x| x.parse().expect("token id")).collect();
        let lps = if sure { [0.0f32, -10.0] } else { [0.0f32, 0.0] };
        let top = ids.iter().zip(lps).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
        (ids, top)
    }

    /// AutoThink test channel: answers one `Job::Group` (shared group forward 5, every member's first read-out sure or
    /// unsure), then every `Job::Chat` (a think chunk, which has no allowed ids, or an after-thought read-out).
    /// Returns the job kinds in arrival order and the group size.
    fn auto_stub(rx: std::sync::mpsc::Receiver<Job>, sure_first: bool, fail_member: Option<usize>) -> std::thread::JoinHandle<(Vec<&'static str>, usize)> {
        std::thread::spawn(move || {
            let (mut order, mut size) = (Vec::new(), 0);
            while let Ok(job) = rx.recv() {
                match job {
                    Job::Group(members) => {
                        order.push("group");
                        size = members.len();
                        for (i, m) in members.into_iter().enumerate() {
                            let e = m.engine_request.extras.as_ref().expect("extras");
                            assert_eq!(e["engine.prefill_group_kind"], "prefix_suffix");
                            assert_eq!(e["engine.prefill_group_size"], size.to_string());
                            assert_eq!(e["engine.prefill_group_index"], i.to_string());
                            if fail_member == Some(i) {
                                let _ = m.done.send(Err(ApiError::internal("group failed".to_string())));
                                continue;
                            }
                            let (ids, top) = readout_top(&m.engine_request, sure_first);
                            let _ = m.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                            let mut o = outcome();
                            o.features.prefill_forwards = 1;
                            o.features.prefill_group_fwd_id = 5;
                            let _ = m.done.send(Ok(o));
                        }
                    }
                    Job::Chat(c) => {
                        let mut o = outcome();
                        o.features.prefill_forwards = 1;
                        if c.engine_request.extras.as_ref().expect("extras").contains_key("engine.allowed_token_ids") {
                            order.push("read");
                            let (ids, top) = readout_top(&c.engine_request, true);
                            let _ = c.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                        } else {
                            order.push("think");
                            let _ = c.tok_tx.try_send(TokenEvent::Content("because".into()));
                            o.finish_reason = FinishReason::Stop;
                            o.completion_tokens = 5;
                        }
                        let _ = c.done.send(Ok(o));
                    }
                    #[allow(unreachable_patterns)]
                    _ => panic!("unexpected job"),
                }
            }
            (order, size)
        })
    }

    fn auto_state(tx: std::sync::mpsc::Sender<Job>, think_mode: &str) -> AppState {
        state_with_gate(tx, ready_autothink_gate(Some(json!({"think_mode": think_mode}))))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn autothink_group_single_job() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = auto_stub(rx, true, None);
        let st = auto_state(tx, "never");
        let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(4)});
        let (status, v) = post_with(&st, body, true).await;
        drop(st);
        let (order, size) = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert_eq!(status, 200, "{v}");
        assert_eq!((order, size), (vec!["group"], 4), "exactly one Job::Group of 4 and no Job::Chat");
        let c = &v["x_meta"]["coalesce"];
        assert_eq!((c["engine_jobs"].as_u64(), c["prefill_forwards"].as_u64(), c["mode"].as_str()), (Some(1), Some(1), Some("batched_forward")), "{v}");
        assert_eq!(v["answers"].as_array().map(Vec::len), Some(4), "{v}");
        println!("AUTOTHINK_GROUP_SINGLE_JOB groups=1 members=4 engine_jobs=1");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn autothink_think_after_group() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = auto_stub(rx, false, None);
        let st = auto_state(tx, "always");
        let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(2)});
        let (status, v) = post_with(&st, body, true).await;
        drop(st);
        let (order, size) = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert_eq!(status, 200, "{v}");
        assert_eq!(size, 2);
        assert_eq!(order, vec!["group", "think", "read", "think", "read"], "think jobs only after the group answered");
        let c = &v["x_meta"]["coalesce"];
        assert_eq!(c["engine_jobs"].as_u64(), Some(1 + 4), "{v}");
        println!("AUTOTHINK_THINK_AFTER_GROUP order=group,think,read,think,read engine_jobs=5");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn autothink_group_error_param() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = auto_stub(rx, true, Some(2));
        let st = auto_state(tx, "never");
        let body = json!({"model": "test-model", "input": "Evidence.", "questions": questions(3)});
        let (status, v) = post_with(&st, body, true).await;
        drop(st);
        let (order, _) = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert_eq!(order, vec!["group"]);
        assert_eq!(status, 502, "{v}");
        assert_eq!(v["error"]["param"].as_str(), Some("questions[0]"), "{v}");
        assert!(v.get("answers").is_none() && v.get("x_meta").is_none(), "no answers or receipt in an error: {v}");
        println!("AUTOTHINK_GROUP_ERROR_PARAM param=questions[0] status=502");
    }

    #[test]
    fn detail_cut_to_300_chars() {
        assert_eq!(truncate_detail(&"é".repeat(400)).chars().count(), 300);
        assert_eq!(truncate_detail("short"), "short");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use crate::decisions::config::test_support::{ready_autothink_gate, ready_gate};
    use crate::protocol::openai::schema::ModelCard;

    /// How the chat stub answers: think chunks (no allowed ids) and read-outs (allowed ids).
    #[derive(Clone, Copy)]
    struct Script {
        /// Think chunks that finish `Length` before the final one.
        length_chunks: usize,
        think_finish: FinishReason,
        think_tokens: u32,
        think_text: &'static str,
        /// Read-outs carry a sure letter distribution; `false` = no logprobs at all (a refusal).
        read_top: bool,
    }

    const SCRIPT: Script =
        Script { length_chunks: 0, think_finish: FinishReason::Stop, think_tokens: 5, think_text: "because", read_top: true };

    fn engine(tx: std::sync::mpsc::Sender<Job>) -> EngineHandles {
        EngineHandles {
            job_tx: tx,
            model_card: std::sync::Arc::new(ModelCard { id: "test-model".into(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35".to_string(),
            engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
        }
    }

    fn app(engine: Option<EngineHandles>, gate: DecisionsGate) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<EngineHandles>> = Default::default();
        if let Some(e) = engine {
            let _ = slot.set(e);
        }
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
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
            decisions: std::sync::Arc::new(gate),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn out(finish: FinishReason, tokens: u32) -> Outcome {
        Outcome {
            prompt_tokens: 40, completion_tokens: tokens, reasoning_tokens: 0, content_tokens: 1, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: finish,
            actual_prefill_tokens: 40, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0, matched_stop_sequence: None,
        }
    }

    /// Answers every `Job::Chat` per `s`; returns the job kinds ("think" / "read") in arrival order.
    /// Ends when the engine handle (the only sender) is dropped.
    fn chat_stub(rx: std::sync::mpsc::Receiver<Job>, s: Script) -> std::thread::JoinHandle<Vec<&'static str>> {
        std::thread::spawn(move || {
            let (mut order, mut thinks) = (Vec::new(), 0usize);
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                let mut o = out(FinishReason::Length, 1);
                o.features.prefill_forwards = 1;
                if c.engine_request.extras.as_ref().is_some_and(|e| e.contains_key("engine.allowed_token_ids")) {
                    order.push("read");
                    if s.read_top {
                        let e = c.engine_request.extras.as_ref().expect("extras");
                        let ids: Vec<u32> = e["engine.allowed_token_ids"].split(',').map(|x| x.parse().expect("token id")).collect();
                        let top = ids.iter().zip([0.0f32, -10.0]).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
                        let _ = c.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                    }
                } else {
                    order.push("think");
                    let _ = c.tok_tx.try_send(TokenEvent::Content(s.think_text.to_string()));
                    o.completion_tokens = s.think_tokens;
                    o.finish_reason = if thinks < s.length_chunks { FinishReason::Length } else { s.think_finish };
                    thinks += 1;
                }
                let _ = c.done.send(Ok(o));
            }
            order
        })
    }

    fn body(n: usize) -> Value {
        let qs: Vec<Value> = (0..n).map(|i| json!({"type": "predicate", "name": format!("q{i}"), "instructions": "Is it?"})).collect();
        json!({"model": "test-model", "input": "Evidence.", "questions": qs})
    }

    fn row() -> Row {
        let req = schema::parse_body(body(1).to_string().as_bytes()).expect("parse");
        prompt::row_from_question(&req.state, &req.questions[0])
    }

    fn auto_dm(block: Value) -> std::sync::Arc<DecisionModel> {
        match ready_autothink_gate(Some(block)) {
            DecisionsGate::Ready(m) => m,
            DecisionsGate::Unavailable(r) => panic!("gate unavailable: {r}"),
        }
    }

    fn reason(s: &Staged) -> &str {
        s.meta["reason"].as_str().expect("reason")
    }

    async fn call(st: &AppState, headers: HeaderMap, b: Value, batching: bool) -> (u16, Value) {
        let resp = decisions_with(st.clone(), headers, Bytes::from(b.to_string()), batching).await;
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    const LOOP_TEXT: &str = "So the answer is B. So the answer is B. So the answer is B. So the answer is B. So the answer is B. So the answer is B.";

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn think_stage_variants() {
        let p0 = vec![0.9, 0.1];
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let eng = engine(tx);
        drop(rx); // no job may be submitted by the early returns below
        let ids: Vec<u32> = auto_dm(json!({})).letter_token_ids[..2].to_vec();
        let ids = &ids[..];

        // early returns: no engine job at all
        let always = auto_dm(json!({"think_mode": "always"}));
        let s = think_stage(&eng, "test-model", &always, 4096, false, &row(), p0.clone(), 40, 8192, ids).await.expect("no think");
        assert_eq!((reason(&s), s.jobs, s.thought_tokens), ("think_never", 0, 0));
        assert_eq!(s.meta["mode"], "one_pass");
        assert_eq!(s.meta["first_pass_top"].as_f64(), Some(0.9));
        assert_eq!(s.probabilities, p0);
        let never = auto_dm(json!({"think_mode": "never"}));
        let s = think_stage(&eng, "test-model", &never, 4096, true, &row(), p0.clone(), 40, 8192, ids).await.expect("never");
        assert_eq!(reason(&s), "think_never");
        let auto = auto_dm(json!({"think_mode": "auto", "gate": 0.6}));
        let s = think_stage(&eng, "test-model", &auto, 4096, true, &row(), p0.clone(), 40, 8192, ids).await.expect("confident");
        assert_eq!((reason(&s), s.jobs), ("confident", 0));
        let s = think_stage(&eng, "test-model", &always, 100, true, &row(), p0.clone(), 40, 8192, ids).await.expect("no room");
        assert_eq!((reason(&s), s.jobs), ("no_context_room", 0));
        let s = think_stage(&eng, "test-model", &always, 4096, true, &row(), p0.clone(), 40, 10, ids).await.expect("no request budget");
        assert_eq!((reason(&s), s.jobs), ("request_budget_exhausted", 0));
        // an unsure first read-out under Auto does think: the engine is gone, so it fails with engine_dead
        let err = think_stage(&eng, "test-model", &auto, 4096, true, &row(), vec![0.5, 0.5], 40, 8192, ids).await.err().expect("engine gone");
        assert_eq!((err.status, err.code.as_str()), (500, "engine_dead"));
        drop(eng);

        // thinking runs: (config, max_ctx, request_left, script, expected reason, expected think tokens, expected jobs)
        let rows: Vec<(Value, usize, usize, Script, &str, usize, u32)> = vec![
            (json!({"think_mode": "always"}), 4096, 8192, SCRIPT, "thought_closed", 5, 2),
            (json!({"think_mode": "always"}), 4096, 8192, Script { length_chunks: 2, ..SCRIPT }, "thought_closed", 15, 4),
            (json!({"think_mode": "always", "budget": 100, "chunk_tokens": 0}), 4096, 8192,
                Script { think_finish: FinishReason::Length, ..SCRIPT }, "question_budget_exhausted", 5, 2),
            (json!({"think_mode": "always", "budget": 4096, "chunk_tokens": 0}), 4096, 50,
                Script { think_finish: FinishReason::Length, ..SCRIPT }, "request_budget_exhausted", 5, 2),
            (json!({"think_mode": "always", "budget": 100, "chunk_tokens": 0}), 150, 8192,
                Script { think_finish: FinishReason::Length, ..SCRIPT }, "context_limit", 5, 2),
            (json!({"think_mode": "always"}), 4096, 8192,
                Script { think_finish: FinishReason::Length, think_text: LOOP_TEXT, ..SCRIPT }, "loop_cut", 5, 2),
            (json!({"think_mode": "always"}), 4096, 8192, Script { read_top: false, ..SCRIPT }, "post_thought_readout_failed", 5, 2),
        ];
        for (block, max_ctx, left, script, want, tokens, jobs) in rows {
            let (tx, rx) = std::sync::mpsc::channel::<Job>();
            let stub = chat_stub(rx, script);
            let eng = engine(tx);
            let dm = auto_dm(block);
            let p0 = vec![0.5, 0.5];
            let s = think_stage(&eng, "test-model", &dm, max_ctx, true, &row(), p0.clone(), 40, left, ids).await.expect(want);
            drop(eng);
            let order = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
            assert_eq!((reason(&s), s.thought_tokens, s.jobs), (want, tokens, jobs), "{}", s.meta);
            assert_eq!(order.len() as u32, jobs, "{order:?}");
            assert_eq!(*order.last().unwrap(), "read");
            assert_eq!(s.forwards, jobs, "one prefill forward per engine job");
            assert_eq!(s.meta["think_tokens"].as_u64(), Some(tokens as u64));
            if want == "post_thought_readout_failed" {
                assert_eq!(s.meta["mode"], "one_pass");
                assert_eq!(s.probabilities, p0, "the first read-out stands");
            } else {
                assert_eq!(s.meta["mode"], "thought");
                let sum: f64 = s.probabilities.iter().sum();
                assert!((sum - 1.0).abs() < 1e-9, "{sum}");
                assert!(s.probabilities[0] > 0.6, "the sure after-thought read-out pulls the mixture: {:?}", s.probabilities);
            }
        }

        // a thought chunk the engine did not finish is a 502, no answer
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, Script { think_finish: FinishReason::ContentFilter, ..SCRIPT });
        let eng = engine(tx);
        let dm = auto_dm(json!({"think_mode": "always"}));
        let err = think_stage(&eng, "test-model", &dm, 4096, true, &row(), vec![0.5, 0.5], 40, 8192, ids).await.err().expect("filtered");
        drop(eng);
        assert_eq!(stub.join().unwrap_or_else(|_| panic!("stub")), vec!["think"]);
        assert_eq!((err.status, err.code.as_str()), (502, "backend_error"));
        assert!(err.message.contains("did not finish a thought chunk"), "{}", err.message);

        // an engine that rejects a chunk: the 502 detail is the engine's, cut to 300 chars
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = std::thread::spawn(move || {
            if let Ok(Job::Chat(c)) = rx.recv() {
                let _ = c.done.send(Err(ApiError::internal("x".repeat(400))));
            }
        });
        let eng = engine(tx);
        let err = think_stage(&eng, "test-model", &dm, 4096, true, &row(), vec![0.5, 0.5], 40, 8192, ids).await.err().expect("rejected");
        drop(eng);
        assert!(stub.join().is_ok(), "joined thread panicked");
        assert_eq!((err.status, err.code.as_str()), (502, "backend_error"));
        assert!(err.message.starts_with("the engine rejected a decision readout call (500): "), "{}", err.message);
        // "internal error: " (16 chars) + 284 x = the 300 chars kept
        assert_eq!(err.message.matches('x').count(), 284, "detail is truncated: {}", err.message.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn decisions_with_gate_paths() {
        let versions = json!({"policy": "7", "schema": "1", "external_state": "2"});
        let tenant = |t: &str| {
            let mut h = HeaderMap::new();
            h.insert(cache::TENANT_HEADER, t.parse().unwrap());
            h
        };

        // engine not loaded yet
        let st = app(None, ready_gate());
        let (status, _) = call(&st, HeaderMap::new(), body(1), false).await;
        assert_eq!(status, 503);

        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, SCRIPT);
        let st = app(Some(engine(tx)), ready_gate());
        // malformed body, unknown model
        let resp = decisions_with(st.clone(), HeaderMap::new(), Bytes::from_static(b"not json"), false).await;
        assert_eq!(resp.status().as_u16(), 400);
        let mut unknown = body(1);
        unknown["model"] = json!("nope");
        let (status, v) = call(&st, HeaderMap::new(), unknown, false).await;
        assert_eq!((status, v["error"]["code"].as_str(), v["error"]["param"].as_str()), (404, Some("model_not_found"), Some("model")), "{v}");

        // no cache object: bypass receipt, no `requested`
        let (status, v) = call(&st, HeaderMap::new(), body(1), false).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["answers"][0]["type"], "predicate");
        assert!(v["answers"][0]["probability"].as_f64().unwrap() > 0.99, "{v}");
        assert_eq!((v["x_meta"]["cache"]["status"].as_str(), v["x_meta"]["cache"]["applied"]["scope"].as_str()), (Some("bypass"), Some("none")));
        assert!(v["x_meta"]["cache"]["requested"].is_null() && v["x_meta"]["cache"]["degradation_reason"].is_null(), "{v}");
        assert!(v["x_meta"].get("decisions").is_none(), "instant mode has no per-question meta");
        assert_eq!(v["x_meta"]["coalesce"]["engine_jobs"].as_u64(), Some(1));

        // cache variants that are served uncached, each with its reason
        for (cache_obj, hdr, want) in [
            (json!({"scope": "none"}), None, None),
            (json!({"scope": "request"}), None, Some("scope_unsupported")),
            (json!({"scope": "tenant", "ttl_s": 60}), Some("acme"), Some("versions_missing")),
        ] {
            let mut b = body(1);
            b["cache"] = cache_obj;
            let h = hdr.map(&tenant).unwrap_or_default();
            let (status, v) = call(&st, h, b, false).await;
            assert_eq!(status, 200, "{v}");
            let c = &v["x_meta"]["cache"];
            assert_eq!(c["status"], "bypass", "{v}");
            assert_eq!(c["degradation_reason"].as_str(), want, "{v}");
            assert!(c["requested"]["scope"].as_str().is_some(), "{v}");
        }
        // a tenant request needs the tenant header, with or without its versions
        for cache_obj in [json!({"scope": "tenant", "ttl_s": 60}), json!({"scope": "tenant", "ttl_s": 60, "versions": versions})] {
            let mut b = body(1);
            b["cache"] = cache_obj;
            let (status, v) = call(&st, HeaderMap::new(), b, false).await;
            assert_eq!((status, v["error"]["code"].as_str(), v["error"]["param"].as_str()), (400, Some("cache_tenant_required"), Some("cache.scope")), "{v}");
        }
        // miss, then hit; two identical requests at once end with the same answer (single-flight or two misses)
        let mut b = body(2);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, miss) = call(&st, tenant("acme"), b.clone(), false).await;
        assert_eq!(status, 200, "{miss}");
        assert_eq!((miss["x_meta"]["cache"]["status"].as_str(), miss["x_meta"]["cache"]["stored"].as_bool()), (Some("miss"), Some(true)));
        assert_eq!(miss["x_meta"]["cache"]["expires_in_s"].as_u64(), Some(60));
        let (_, hit) = call(&st, tenant("acme"), b.clone(), false).await;
        assert_eq!((hit["x_meta"]["cache"]["result_source"].as_str(), hit["x_meta"]["cache"]["status"].as_str()), (Some("exact_cache"), Some("hit")));
        assert_eq!(hit["answers"], miss["answers"]);
        let mut b2 = b.clone();
        b2["input"] = json!("Other evidence.");
        let ((s1, r1), (s2, r2)) = tokio::join!(call(&st, tenant("acme"), b2.clone(), false), call(&st, tenant("acme"), b2.clone(), false));
        assert_eq!((s1, s2), (200, 200));
        assert_eq!(r1["answers"], r2["answers"]);
        let cache_statuses: Vec<String> = [&r1, &r2].iter().map(|r| r["x_meta"]["cache"]["status"].as_str().unwrap().to_string()).collect();
        assert!(cache_statuses.contains(&"miss".to_string()), "one of the two computed: {cache_statuses:?}");
        drop(st);
        let order = match stub.join() { Ok(v) => v, Err(_) => panic!("joined thread panicked") };
        assert!(order.iter().all(|k| *k == "read"), "instant mode only reads: {order:?}");

        // a decision model that is not configured on this server
        let st = app(Some(engine(std::sync::mpsc::channel::<Job>().0)), DecisionsGate::Unavailable("no config".into()));
        let (status, v) = call(&st, HeaderMap::new(), body(1), false).await;
        assert_eq!((status, v["error"]["code"].as_str(), v["error"]["param"].as_str()), (409, Some("capability_unsupported"), Some("model")), "{v}");

        // a read-out without logprobs is a refusal: counted, never cached
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, Script { read_top: false, ..SCRIPT });
        let st = app(Some(engine(tx)), ready_gate());
        let mut b = body(1);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, v) = call(&st, tenant("acme"), b, false).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["answers"][0], json!({"type": "refusal", "name": "q0"}));
        assert_eq!(
            (v["x_meta"]["cache"]["stored"].as_bool(), v["x_meta"]["cache"]["not_stored_reason"].as_str()),
            (Some(false), Some("refusal_or_degraded_answer")),
            "{v}"
        );
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // the engine went away: question 0 fails with engine_dead
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        drop(rx);
        let st = app(Some(engine(tx)), ready_gate());
        let (status, v) = call(&st, HeaderMap::new(), body(2), false).await;
        assert_eq!((status, v["error"]["code"].as_str(), v["error"]["param"].as_str()), (500, Some("engine_dead"), Some("questions[0]")), "{v}");

        // AutoThink, serial: think then read for each question, thought tokens reported as usage and per-question meta
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, SCRIPT);
        let st = app(Some(engine(tx)), ready_autothink_gate(Some(json!({"think_mode": "always"}))));
        let mut b = body(2);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, v) = call(&st, tenant("acme"), b, false).await;
        assert_eq!(status, 200, "{v}");
        let metas = v["x_meta"]["decisions"].as_array().expect("decisions meta");
        assert_eq!(metas.len(), 2);
        for m in metas {
            assert_eq!((m["mode"].as_str(), m["reason"].as_str(), m["think_tokens"].as_u64()), (Some("thought"), Some("thought_closed"), Some(5)), "{v}");
        }
        assert_eq!(v["usage"]["output_tokens"].as_u64(), Some(10), "{v}");
        assert_eq!(v["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64(), Some(10), "{v}");
        assert_eq!(v["x_meta"]["cache"]["stored"].as_bool(), Some(true), "thought_closed answers are cacheable");
        assert_eq!(v["x_meta"]["coalesce"]["engine_jobs"].as_u64(), Some(6), "{v}");
        drop(st);
        assert_eq!(stub.join().unwrap_or_else(|_| panic!("stub")), vec!["read", "think", "read", "read", "think", "read"]);

        // AutoThink, a thought that hits its budget degrades the answer: not stored
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, Script { think_finish: FinishReason::Length, ..SCRIPT });
        let st = app(Some(engine(tx)), ready_autothink_gate(Some(json!({"think_mode": "always", "budget": 100, "chunk_tokens": 0}))));
        let mut b = body(1);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, v) = call(&st, tenant("acme"), b, false).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "question_budget_exhausted", "{v}");
        assert_eq!(v["x_meta"]["cache"]["stored"].as_bool(), Some(false), "{v}");
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");

        // AutoThink refusal and a failing thought
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, Script { read_top: false, ..SCRIPT });
        let st = app(Some(engine(tx)), ready_autothink_gate(Some(json!({"think_mode": "always"}))));
        let (_, v) = call(&st, HeaderMap::new(), body(1), false).await;
        assert_eq!(v["x_meta"]["decisions"][0]["reason"], "readout_unavailable", "{v}");
        assert_eq!(v["answers"][0]["type"], "refusal");
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let stub = chat_stub(rx, Script { think_finish: FinishReason::ContentFilter, ..SCRIPT });
        let st = app(Some(engine(tx)), ready_autothink_gate(Some(json!({"think_mode": "always"}))));
        let (status, v) = call(&st, HeaderMap::new(), body(1), false).await;
        assert_eq!((status, v["error"]["param"].as_str()), (502, Some("questions[0]")), "{v}");
        drop(st);
        assert!(stub.join().is_ok(), "joined thread panicked");
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    // wp24c1 wave 2 (t148): rows of the V15 lcov that cov_tests left cold.
    use super::*;
    use crate::decisions::config::test_support::{ready_autothink_gate, ready_gate, ENV_LOCK};
    use crate::protocol::openai::schema::ModelCard;

    fn engine(tx: std::sync::mpsc::Sender<Job>) -> EngineHandles {
        EngineHandles {
            job_tx: tx,
            model_card: std::sync::Arc::new(ModelCard { id: "test-model".into(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35".to_string(),
            engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
        }
    }

    // Same AppState shape the existing `cov_tests::app` builds.
    fn app(engine: Option<EngineHandles>, gate: DecisionsGate) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<EngineHandles>> = Default::default();
        if let Some(e) = engine {
            let _ = slot.set(e);
        }
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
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
            decisions: std::sync::Arc::new(gate),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    async fn flush(st: &AppState, body: &str) -> (u16, Value) {
        let resp = flush_cache(State(st.clone()), Bytes::from(body.to_string())).await;
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    #[test]
    fn wp24c1_request_think_budget_bad_env_falls_back() {
        let _g = ENV_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let prev = std::env::var(ENV_REQUEST_THINK_BUDGET).ok();
        unsafe { std::env::set_var(ENV_REQUEST_THINK_BUDGET, "not-a-number") };
        let bad = request_think_budget();
        unsafe { std::env::set_var(ENV_REQUEST_THINK_BUDGET, " 123 ") };
        let good = request_think_budget();
        match prev {
            Some(v) => unsafe { std::env::set_var(ENV_REQUEST_THINK_BUDGET, v) },
            None => unsafe { std::env::remove_var(ENV_REQUEST_THINK_BUDGET) },
        }
        assert_eq!(bad, DEFAULT_REQUEST_THINK_BUDGET);
        assert_eq!(good, 123);
    }

    #[tokio::test]
    async fn wp24c1_flush_cache_scopes_and_rejections() {
        let st = app(None, ready_gate());
        let (status, v) = flush(&st, "").await;
        assert_eq!((status, v["scope"].as_str(), v["flushed"].as_u64()), (200, Some("all"), Some(0)), "{v}");
        let (status, v) = flush(&st, "  {} ").await;
        assert_eq!((status, v["scope"].as_str()), (200, Some("all")), "{v}");
        let (status, v) = flush(&st, r#"{"tenant": " t1 "}"#).await;
        assert_eq!((status, v["scope"].as_str(), v["flushed"].as_u64()), (200, Some("tenant"), Some(0)), "{v}");
        let (status, v) = flush(&st, r#"{"tenant": null}"#).await;
        assert_eq!((status, v["scope"].as_str()), (200, Some("all")), "{v}");
        let (status, v) = flush(&st, r#"{"tenant": "  "}"#).await;
        assert_eq!((status, v["error"]["param"].as_str()), (400, Some("tenant")), "{v}");
        let (status, v) = flush(&st, r#"{"tenant": 5}"#).await;
        assert_eq!((status, v["error"]["param"].as_str()), (400, Some("tenant")), "{v}");
        let (status, v) = flush(&st, r#"{"nope": 1}"#).await;
        assert_eq!((status, v["error"]["param"].as_str()), (400, Some("nope")), "{v}");
        let (status, v) = flush(&st, "[1]").await;
        assert_eq!((status, v["error"]["param"].as_str()), (400, Some("body")), "{v}");
        let st = app(None, DecisionsGate::Unavailable("off".into()));
        let (status, v) = flush(&st, "").await;
        assert_eq!((status, v["error"]["param"].as_str()), (409, Some("model")), "{v}");
    }

    #[tokio::test]
    async fn wp24c1_decisions_route_without_engine_is_not_ready() {
        let st = app(None, ready_gate());
        let resp = decisions(State(st), HeaderMap::new(), Bytes::from("{}")).await;
        assert_eq!(resp.status(), ApiError::not_ready().into_response().status());
    }

    #[tokio::test]
    async fn wp24c1_think_stage_one_option_row_is_backend_error() {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let eng = engine(tx);
        drop(rx); // the error is raised before any job is submitted
        let dm = match ready_autothink_gate(Some(json!({"think_mode": "always"}))) {
            DecisionsGate::Ready(m) => m,
            DecisionsGate::Unavailable(r) => panic!("gate unavailable: {r}"),
        };
        let ids: Vec<u32> = dm.letter_token_ids[..2].to_vec();
        let row = prompt::Row { kind: prompt::RowKind::Choice, state: "s".into(), instructions: "i".into(), options: vec![("a".into(), None)] };
        let err = think_stage(&eng, "test-model", &dm, 4096, true, &row, vec![0.5, 0.5], 40, 8192, &ids).await.err().expect("one option");
        assert_eq!(err.status, 500);
        assert!(err.message.starts_with("could not render the decision prompt:"), "{}", err.message);
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    // wp28m1 wave 3 (t188): arms of think_stage / decisions_with that cov_tests and cov_tests_w2 left cold.
    use super::*;
    use crate::decisions::config::test_support::{ready_autothink_gate, ready_gate};
    use crate::protocol::openai::schema::ModelCard;

    fn engine(tx: std::sync::mpsc::Sender<Job>) -> EngineHandles {
        EngineHandles {
            job_tx: tx,
            model_card: std::sync::Arc::new(ModelCard { id: "test-model".into(), object: "model", created: 0, owned_by: "laiath" }),
            arch: "qwen35".to_string(),
            engine_metrics: std::sync::Arc::new(crate::engine_metrics::EngineMetrics::new()),
        }
    }

    // Same AppState shape the existing `cov_tests::app` builds.
    fn app(engine: Option<EngineHandles>, gate: DecisionsGate) -> AppState {
        let slot: std::sync::Arc<std::sync::OnceLock<EngineHandles>> = Default::default();
        if let Some(e) = engine {
            let _ = slot.set(e);
        }
        AppState {
            engine: slot,
            ready: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true)),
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
            decisions: std::sync::Arc::new(gate),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn out(finish: FinishReason, tokens: u32) -> Outcome {
        Outcome {
            prompt_tokens: 40, completion_tokens: tokens, reasoning_tokens: 0, content_tokens: 1, prefill_ms: 1, decode_ms: 1,
            server_ttft_ms: 1, sys_decode_active_ms: 0, sys_decode_tokens: 0, finish_reason: finish,
            actual_prefill_tokens: 40, cache_efficiency: 0.0, expert_cache_hit_rate: 0.0, histograms: None,
            features: crate::engine::FeatureTrace::default(), error_detail: None, session_slot: 0, matched_stop_sequence: None,
        }
    }

    /// Answers think chunks with `think_tokens` tokens ending `Length`, and read-outs with a sure first letter.
    fn stub(rx: std::sync::mpsc::Receiver<Job>, think_tokens: u32) -> std::thread::JoinHandle<Vec<&'static str>> {
        std::thread::spawn(move || {
            let mut order = Vec::new();
            while let Ok(job) = rx.recv() {
                let Job::Chat(c) = job else { panic!("only chat jobs expected") };
                let mut o = out(FinishReason::Length, 1);
                o.features.prefill_forwards = 1;
                if let Some(e) = c.engine_request.extras.as_ref().filter(|e| e.contains_key("engine.allowed_token_ids")) {
                    order.push("read");
                    let ids: Vec<u32> = e["engine.allowed_token_ids"].split(',').map(|x| x.parse().expect("token id")).collect();
                    let top = ids.iter().zip([0.0f32, -10.0]).map(|(i, lp)| (format!("t{i}"), *i, lp)).collect();
                    let _ = c.tok_tx.try_send(TokenEvent::ContentLogprob { text: "A".into(), token_id: ids[0], logprob: 0.0, top, bytes: vec![] });
                } else {
                    order.push("think");
                    o.completion_tokens = think_tokens;
                }
                let _ = c.done.send(Ok(o));
            }
            order
        })
    }

    fn body(n: usize) -> Value {
        let qs: Vec<Value> = (0..n).map(|i| json!({"type": "predicate", "name": format!("q{i}"), "instructions": "Is it?"})).collect();
        json!({"model": "test-model", "input": "Evidence.", "questions": qs})
    }

    async fn call(st: &AppState, headers: HeaderMap, b: Value) -> (u16, Value) {
        let resp = decisions_with(st.clone(), headers, Bytes::from(b.to_string()), false).await;
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.expect("body");
        (status, serde_json::from_slice(&bytes).expect("json body"))
    }

    /// A ready instant-mode gate whose model is edited through its public fields.
    fn edited_gate(edit: impl FnOnce(&mut DecisionModel)) -> DecisionsGate {
        let DecisionsGate::Ready(m) = ready_gate() else { panic!("fixture gate must be Ready") };
        let mut dm = std::sync::Arc::try_unwrap(m).unwrap_or_else(|_| panic!("the fixture gate holds the only Arc"));
        edit(&mut dm);
        DecisionsGate::Ready(std::sync::Arc::new(dm))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28m1_think_stage_empty_chunk_stops_the_loop() {
        // A chunk that returns 0 tokens ends the thinking loop at once: one think job, then the after-thought read.
        let DecisionsGate::Ready(dm) = ready_autothink_gate(Some(json!({"think_mode": "always", "budget": 100}))) else {
            panic!("gate unavailable")
        };
        let ids: Vec<u32> = dm.letter_token_ids[..2].to_vec();
        let req = schema::parse_body(body(1).to_string().as_bytes()).expect("parse");
        let row = prompt::row_from_question(&req.state, &req.questions[0]);
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let st = stub(rx, 0);
        let eng = engine(tx);
        let s = think_stage(&eng, "test-model", &dm, 4096, true, &row, vec![0.5, 0.5], 40, 8192, &ids).await.expect("empty chunk");
        drop(eng);
        assert_eq!(st.join().unwrap_or_else(|_| panic!("stub")), vec!["think", "read"]);
        assert_eq!((s.thought_tokens, s.jobs, s.forwards), (0, 2, 2));
        assert_eq!(s.meta["reason"], "question_budget_exhausted", "{}", s.meta);
        assert_eq!(s.meta["mode"], "thought");
        let sum: f64 = s.probabilities.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "{sum}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/decisions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp28m1_decisions_identity_failure_and_oversize_answer() {
        let missing = std::env::temp_dir().join(format!("wp28m1-no-such-weights-{}.gguf", std::process::id()));
        let mut tenant_hdr = HeaderMap::new();
        tenant_hdr.insert(cache::TENANT_HEADER, "acme".parse().unwrap());
        let versions = json!({"policy": "7", "schema": "1", "external_state": "2"});

        // identity unreadable (the GGUF is gone): x_coalesce_check and the exact cache both answer 500 before any job
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        drop(rx);
        let gate = edited_gate(|dm| dm.gguf_path = missing.clone());
        let st = app(Some(engine(tx)), gate);
        let mut b = body(1);
        b["x_coalesce_check"] = json!({"model_revision": "r", "mode": "instant", "questions": 1});
        let (status, v) = call(&st, HeaderMap::new(), b).await;
        assert_eq!(status, 500, "{v}");
        let msg = v["error"]["message"].as_str().expect("message");
        assert!(msg.contains("cannot identify the model for x_coalesce_check"), "{v}");
        let mut b = body(1);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, v) = call(&st, tenant_hdr.clone(), b).await;
        assert_eq!(status, 500, "{v}");
        let msg = v["error"]["message"].as_str().expect("message");
        assert!(msg.contains("cannot identify the model for the exact result cache"), "{v}");

        // an answer larger than the whole cache budget is computed and returned, never stored
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let st_thread = stub(rx, 0);
        let gate = edited_gate(|dm| dm.cache = cache::DecisionCache::with_limits(8, 4));
        let st = app(Some(engine(tx)), gate);
        let mut b = body(1);
        b["cache"] = json!({"scope": "tenant", "ttl_s": 60, "versions": versions});
        let (status, v) = call(&st, tenant_hdr, b).await;
        assert_eq!(status, 200, "{v}");
        assert_eq!(v["answers"][0]["type"], "predicate", "{v}");
        assert_eq!(
            (v["x_meta"]["cache"]["status"].as_str(), v["x_meta"]["cache"]["stored"].as_bool(), v["x_meta"]["cache"]["not_stored_reason"].as_str()),
            (Some("miss"), Some(false), Some("too_large")),
            "{v}"
        );
        drop(st);
        assert_eq!(st_thread.join().unwrap_or_else(|_| panic!("stub")), vec!["read"]);
    }
}
