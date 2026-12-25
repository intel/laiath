// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Axum router + `serve` entry point + graceful shutdown.
//!
//! `serve` binds the HTTP listener FIRST and only then kicks off the
//! blocking model-load in a dedicated OS thread (ADR-7). That way
//! `/health` responds 200 immediately and `/ready` flips to 200 once
//! the engine has placed its handles into the `OnceLock` slot.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};

use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderValue, Method};
use axum::routing::{get, post};
use axum::Router;
use tokio::net::TcpListener;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing::{error, info};

use crate::engine::{spawn_engine, EngineConfig};
use crate::handlers::{
    count_tokens,
    health,
    metrics::{json_stats, prometheus_metrics, reset_session_stats},
    models::{list_models, retrieve_model, version},
};
use crate::protocol::openai::completions::completions_route;
use crate::protocol::openai::handler::chat_completions_route;
use crate::request_guard::{self, GuardConfig, HostCheck, OriginPolicy};
use crate::metrics::ServerMetrics;
use crate::state::{AppState, EngineHandles};
use crate::virtual_profiles::VirtualProfile;

use laiath_engine_abi::EngineRootRef;

pub struct ServeConfig {
    pub gguf_path: String,
    pub host: String,
    pub port: u16,
    pub default_max_tokens: usize,
    pub max_ctx: usize,
    pub default_system: String,
    pub model_aliases: std::collections::HashMap<String, String>,
    pub max_concurrent: usize,
    /// Optional path to a JSON file containing virtual model profiles.
    /// When `None`, no virtual profiles are loaded.
    pub profiles_file: Option<std::path::PathBuf>,
    /// Optional path to an MTP head GGUF. When `Some`, the engine loads
    /// MTP weights at startup and serves requests via speculative
    /// decoding; when `None`, decode runs token-by-token.
    pub mtp_gguf_path: Option<std::path::PathBuf>,
    /// Optional path to a vision-tower (mmproj) GGUF. When `Some`, the
    /// engine loads ViT vision weights at startup and can process image
    /// inputs; when `None`, the engine is text-only (no regression).
    pub mmproj_path: Option<std::path::PathBuf>,
    /// Optional path for `ServerMetrics.alltime` persistence (issue #74).
    /// When `None`, alltime counters are in-memory only. Ignored if a
    /// pre-built `metrics` handle is supplied below.
    pub metrics_persist_path: Option<std::path::PathBuf>,
    /// Pre-built `Arc<ServerMetrics>` supplied by `bin/laiath-api.rs`
    /// when it constructs the metrics handle BEFORE `init_logging` so the
    /// K-086 (deleted, no replacement, issue #1177) `MetricsLayer` (PR-5 of unified-memory-tracking) can be
    /// mounted on the global subscriber. When `None`, `serve()` falls
    /// back to building its own handle from `metrics_persist_path` — the
    /// pre-PR-5 path (no `MetricsLayer` installed, K-086 (deleted, no replacement, issue #1177) events go
    /// uncounted at runtime).
    pub metrics: Option<Arc<ServerMetrics>>,
    /// Pre-loaded engine root supplied by `bin/laiath-api.rs` after
    /// `engine_loader::load_manifest` -> `engine_select::select` ->
    /// `engine_dll::load_engine`.
    pub engine_root: Option<EngineRootRef>,
    /// Resolved engine id (matches DLL's `engine_id()`).
    pub engine_id: Option<String>,
    /// Resolved model id reported via `/v1/models`.
    pub model_id: Option<String>,
    /// Canonical `--model-root` dirs preflight may read from; empty = preflight answers 403.
    pub model_roots: Vec<std::path::PathBuf>,
    /// CORS allow-origin policy for GET-only endpoints.
    /// `"off"` = no CORS headers at all (default); only loopback browser origins are accepted.
    /// `"*"` = allow any origin on read requests.
    /// Any other value is treated as a specific origin (e.g. `"http://127.0.0.1:8090"`).
    pub cors_origin: String,
    /// Optional path for the HTTP wire-trace file (`--http-trace-file` /
    /// `LAIATH_HTTP_TRACE_FILE`). When `Some`, every inbound HTTP request
    /// (method, path, content-type, and full body for non-GET) plus its
    /// response status is appended to this file — useful when an embedding
    /// host discards the server's stdout/stderr so `--log-dir` can't capture
    /// the wire. `None` (default) disables the file trace.
    pub http_trace_file: Option<std::path::PathBuf>,
    /// Optional path for JSONL request event log (`--request-log`).
    pub request_log_path: Option<std::path::PathBuf>,
    /// Pre-built request logger (created early in main for server_start timing).
    pub request_logger: Option<Arc<crate::request_log::RequestLogger>>,
    /// Optional path for periodic engine debug-dump JSONL capture
    /// (`--debug-dump-file`). When `Some`, `serve()` spawns a background
    /// loop that appends one `level=summary` `engine_debug_dump` line every
    /// `debug_dump_interval_s` seconds. `None` (default) disables it.
    pub debug_dump_file: Option<std::path::PathBuf>,
    /// Interval, in seconds, between periodic debug-dump captures. Ignored
    /// when `debug_dump_file` is `None`.
    pub debug_dump_interval_s: u64,
    /// Mount the admin routes (`/shutdown`, `/v1/admin/*`). They control the
    /// process and the cache and the server has no authentication, so they are
    /// off unless the operator asks for them.
    pub enable_admin: bool,
    /// Extra `Host` header names accepted besides loopback and the bind address.
    pub allowed_hosts: Vec<String>,
    /// PEM certificate chain for HTTPS (`--tls-cert`); requires `tls_key`.
    pub tls_cert: Option<std::path::PathBuf>,
    /// PEM private key for HTTPS (`--tls-key`); requires `tls_cert`.
    pub tls_key: Option<std::path::PathBuf>,
    /// Minimum inbound TLS version (`--tls-min-version`).
    pub tls_min_version: crate::tls::MinTlsVersion,
    /// Extra PEM CA bundle for outbound fetches (`--tls-ca-bundle`).
    pub tls_ca_bundle: Option<std::path::PathBuf>,
}

/// Build a `CorsLayer` from the operator's `--cors-origin` string.
///
/// - `"*"`   → `allow_origin(Any)`
/// - `"off"` → empty layer (no headers added)
/// - other   → `allow_origin(HeaderValue::from_str(origin))`; falls back to `Any` on parse error
fn cors_layer_from_origin(origin: &str) -> CorsLayer {
    match origin {
        "off" => CorsLayer::new(),
        "*" => CorsLayer::new()
            .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
            .allow_origin(Any)
            .allow_headers(Any),
        specific => match HeaderValue::from_str(specific) {
            Ok(hv) => CorsLayer::new()
                .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
                .allow_origin(hv)
                .allow_headers(Any),
            Err(_) => {
                tracing::warn!(origin = %specific, "invalid --cors-origin value; falling back to Any");
                CorsLayer::new()
                    .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
                    .allow_origin(Any)
                    .allow_headers(Any)
            }
        },
    }
}

/// HTTP wire-trace output file, configured once at startup from
/// `--http-trace-file` / `LAIATH_HTTP_TRACE_FILE` (see `ServeConfig`).
/// `None` (the default) disables the file trace entirely. Set via
/// `set_http_trace_file` before the router starts serving.
static HTTP_TRACE_FILE: std::sync::OnceLock<Option<std::path::PathBuf>> =
    std::sync::OnceLock::new();

/// Install the HTTP wire-trace file path (idempotent; first writer wins).
/// Called from `serve()` with the resolved CLI/env value.
pub fn set_http_trace_file(path: Option<std::path::PathBuf>) {
    let _ = HTTP_TRACE_FILE.set(path);
}

/// Whether HTTP wire-tracing is enabled (a trace file was configured).
fn http_trace_enabled() -> bool {
    matches!(HTTP_TRACE_FILE.get(), Some(Some(_)))
}

/// Append one line to the configured HTTP wire-trace file, independent of the
/// tracing config / stderr. A reverse-proxy or embedding host (e.g. one that
/// launches laiath with a dynamic port and DISCARDS the child's stdout/stderr)
/// can't see `info!` / `--log-dir`; writing straight to a known path is the
/// only capture that survives. No-op when no `--http-trace-file` is set.
/// Best-effort: never panics.
fn http_trace_line(line: &str) {
    use std::io::Write;
    let Some(Some(path)) = HTTP_TRACE_FILE.get() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let wall_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    // Human-readable RFC3339 UTC timestamp prefix, in addition to (not instead
    // of) `wall_ns` -- other tooling keys off wall_ns for causality ordering,
    // this is purely for a human skimming the raw file. Reuses chrono (same
    // crate/mechanism as write_http_trace_header's launch-config timestamp
    // just above, and the request-log's own `ts`), not a new dependency.
    let iso_ts = chrono::Utc::now().to_rfc3339();
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(f, "{iso_ts} [wall_ns={wall_ns}] {line}");
    }
    // Also emit to tracing in case stderr IS captured.
    info!(target: "http_trace", wall_ns, "{}", line);
}

/// Write a one-time header to the HTTP wire-trace file capturing the launch
/// config: full argv + every `LAIATH_*` env var actually set. Without this, a
/// trace file handed to someone later (or found after the fact) has no record
/// of what config produced it — a request/response pair alone doesn't tell
/// you which KV format, MTP mode, or radix setting was active. Mirrors
/// sglang's crash/request dump, which bundles `server_args`/`launch_command`
/// inline for exactly this reason. Best-effort, never panics; no-op when
/// tracing is off. Called once from `serve()` right after
/// `set_http_trace_file`, before any request can be logged.
fn write_http_trace_header() {
    if !http_trace_enabled() {
        return;
    }
    let argv: Vec<String> = std::env::args().collect();
    let mut env_vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("LAIATH_"))
        .collect();
    env_vars.sort();

    http_trace_line(&format!(
        "=== launch config @ {} ===",
        chrono::Utc::now().to_rfc3339()
    ));
    http_trace_line(&format!("argv: {}", argv.join(" ")));
    if env_vars.is_empty() {
        http_trace_line("env: (no LAIATH_* vars set)");
    } else {
        for (k, v) in env_vars {
            http_trace_line(&format!("env: {k}={v}"));
        }
    }
    http_trace_line("=== end launch config ===");
}

/// HTTP wire-trace middleware: when `--http-trace-file` is set, log EVERY
/// inbound request — method, path, query, content-type, and (for non-GET) the
/// full body — to that file. Buffers the body and rebuilds the request so
/// downstream handlers are unaffected. The response is also recorded: the
/// status as a `<--` line, then the full response body (tee'd chunk-by-chunk,
/// streaming-safe) as a `<==` line when the stream ends. When tracing is off
/// this is a cheap pass-through (no body buffering).
async fn log_request_mw(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::body::{to_bytes, Body};

    // Tracing off → pass through untouched (do not buffer the body).
    if !http_trace_enabled() {
        return next.run(req).await;
    }

    let method = req.method().clone();
    let uri = req.uri().clone();
    let ct = req
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("-")
        .to_string();

    // GET/HEAD: no body to capture — log and pass through untouched.
    if method == Method::GET || method == Method::HEAD {
        http_trace_line(&format!("--> {method} {uri} (content-type={ct})"));
        return next.run(req).await;
    }

    // Other methods: buffer the body so we can log it, then reconstruct.
    let (parts, body) = req.into_parts();
    let bytes = match to_bytes(body, 1 << 20).await {
        Ok(b) => b,
        Err(e) => {
            http_trace_line(&format!("--> {method} {uri} (content-type={ct}) [body read error: {e}]"));
            return axum::response::IntoResponse::into_response((
                axum::http::StatusCode::BAD_REQUEST,
                "body read error",
            ));
        }
    };
    let body_str = String::from_utf8_lossy(&bytes);
    http_trace_line(&format!(
        "--> {method} {uri} (content-type={ct}) body[{}B]={body_str}",
        bytes.len()
    ));

    let req = axum::extract::Request::from_parts(parts, Body::from(bytes));
    let resp = next.run(req).await;
    http_trace_line(&format!("<-- {method} {uri} status={}", resp.status()));

    // Tee the response body into the trace file. Each chunk is forwarded to
    // the client the instant it is produced — streaming semantics (SSE, first-
    // token latency, back-pressure) are unchanged; we never block the client on
    // the buffer. A copy is accumulated and flushed as a `<==` line when the
    // stream ends, or when the client disconnects mid-stream (via the guard's
    // Drop). This is what makes the model's generated text — including malformed
    // tool-call output — visible without a separate replay.
    use futures_util::StreamExt;
    let (parts, body) = resp.into_parts();
    let mut inner = Box::pin(body.into_data_stream());

    struct FlushGuard {
        method: String,
        uri: String,
        acc: Vec<u8>,
        flushed: bool,
    }
    impl FlushGuard {
        fn flush(&mut self) {
            if self.flushed {
                return;
            }
            self.flushed = true;
            // Escape newlines so an SSE body (whose frames are separated by
            // "\n\n") stays on ONE physical line — same one-event-per-line
            // contract as the `-->` request lines, so the trace stays grep-able.
            let body_str = String::from_utf8_lossy(&self.acc)
                .replace('\\', "\\\\")
                .replace('\n', "\\n")
                .replace('\r', "\\r");
            http_trace_line(&format!(
                "<== {} {} resp_body[{}B]={body_str}",
                self.method,
                self.uri,
                self.acc.len()
            ));
        }
    }
    impl Drop for FlushGuard {
        fn drop(&mut self) {
            self.flush();
        }
    }

    let mut guard = FlushGuard {
        method: method.to_string(),
        uri: uri.to_string(),
        acc: Vec::new(),
        flushed: false,
    };
    let traced = futures_util::stream::poll_fn(move |cx| match inner.poll_next_unpin(cx) {
        std::task::Poll::Ready(Some(Ok(chunk))) => {
            guard.acc.extend_from_slice(chunk.as_ref());
            std::task::Poll::Ready(Some(Ok::<_, std::io::Error>(chunk)))
        }
        std::task::Poll::Ready(Some(Err(e))) => std::task::Poll::Ready(Some(Err(
            std::io::Error::new(std::io::ErrorKind::Other, e.to_string()),
        ))),
        std::task::Poll::Ready(None) => {
            guard.flush();
            std::task::Poll::Ready(None)
        }
        std::task::Poll::Pending => std::task::Poll::Pending,
    });
    axum::response::Response::from_parts(parts, Body::from_stream(traced))
}

/// Fallback: any request that matches NO route lands here. Logs the unmatched
/// method+path to the HTTP wire-trace (when enabled) so a path mismatch — the
/// prime suspect when a client connects but no compute runs — is obvious, and
/// returns a descriptive 404 instead of axum's silent empty one.
async fn unmatched_route(req: axum::extract::Request) -> axum::response::Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    http_trace_line(&format!("!!! UNMATCHED ROUTE: {method} {uri} — no handler for this path"));
    let path = uri.path();
    let hint = if path == "/shutdown" || path.starts_with("/v1/admin/") {
        " (admin routes need --enable-admin)"
    } else {
        ""
    };
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::NOT_FOUND,
        format!("no route for {method} {uri}{hint}\n"),
    ))
}

/// Router construction options chosen by the operator.
pub struct RouterOptions {
    /// `--cors-origin` value (`"off"`, `"*"` or one origin).
    pub cors_origin: String,
    /// Mount the admin routes.
    pub enable_admin: bool,
    /// Which `Host` header values the request guard accepts.
    pub host_check: HostCheck,
}

/// In-process/test constructor: default CORS (`off`), admin routes mounted.
/// `serve()` uses `build_router_with_options` with the operator's flags.
pub fn build_router(state: AppState) -> Router {
    build_router_with_cors(state, "off")
}

/// In-process/test constructor with a chosen CORS policy; admin routes mounted.
/// `serve()` uses `build_router_with_options` with the operator's flags.
pub fn build_router_with_cors(state: AppState, cors_origin: &str) -> Router {
    build_router_with_options(
        state,
        &RouterOptions {
            cors_origin: cors_origin.to_string(),
            enable_admin: true,
            host_check: HostCheck::for_bind("127.0.0.1", &[]),
        },
    )
}

pub fn build_router_with_options(state: AppState, opts: &RouterOptions) -> Router {
    use crate::protocol::anthropic::handler::messages_route as anthropic_messages;
    use crate::protocol::responses::handler::{
        get_response as openai_get_response, responses_route as openai_responses,
    };

    let cors = cors_layer_from_origin(&opts.cors_origin);

    // Read-only routes get CORS so browsers can fetch metrics/stats directly.
    let read_only = Router::new()
        .route("/v1/metrics", get(prometheus_metrics))
        .route("/v1/stats", get(json_stats))
        .route("/v1/models", get(list_models))
        .route("/v1/models/:model_id", get(retrieve_model))
        .route("/v1/responses/:response_id", get(openai_get_response))
        // NOTE: Axum 0.7 uses `:param` path syntax (not `{param}` which is 0.8+)
        .route("/version", get(version))
        .route("/health", get(health::health))
        .route("/ready", get(health::ready))
        .layer(cors);

    // Mutation routes never get CORS.
    let mutation = Router::new()
        .route("/v1/chat/completions", post(chat_completions_route))
        .route("/v1/completions", post(completions_route))
        .route("/v1/decisions", post(crate::decisions::decisions))
        .route("/v1/messages/count_tokens", post(count_tokens::count_tokens))
        .route("/v1/stats/reset-session", post(reset_session_stats))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/responses", post(openai_responses))
        // axum's DefaultBodyLimit default is 2 MiB, which a multi-image vision
        // request (base64 image_url content, WL-13) blows past with as few as
        // 9 images (~2.1 MB observed) -- raise it so vision chat-completions
        // requests aren't rejected with a 413 before reaching the engine.
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024));

    let mut router = Router::new().merge(read_only).merge(mutation);

    // Admin routes control the process and the cache and the server has no
    // authentication: they are mounted only on request, never get CORS, and
    // refuse any request that carries a browser `Origin`.
    if opts.enable_admin {
        let admin = Router::new()
            .route("/v1/admin/sysman/status", get(crate::handlers::sysman::status))
            .route("/v1/admin/debug/dump", get(crate::handlers::debug_dump::dump))
            .route("/v1/admin/decisions/preflight", post(crate::decisions::preflight::preflight))
            .route("/v1/admin/decisions/cache/flush", post(crate::decisions::flush_cache))
            .route("/v1/admin/sysman/enable", post(crate::handlers::sysman::enable))
            .route("/v1/admin/sysman/disable", post(crate::handlers::sysman::disable))
            .route("/v1/admin/gpu/bw-profile", post(crate::handlers::gpu::bw_profile))
            .route("/v1/admin/cache/open_session", post(crate::handlers::cache_session::open_session))
            .route("/v1/admin/cache/set_priority", post(crate::handlers::cache_session::set_priority))
            .route("/v1/admin/cache/pin", post(crate::handlers::cache_session::pin_session))
            .route("/v1/admin/cache/demote", post(crate::handlers::cache_session::demote_session))
            .route("/v1/admin/cache/release", post(crate::handlers::cache_session::release_session))
            .route("/shutdown", post(health::shutdown))
            .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
            .route_layer(axum::middleware::from_fn(request_guard::admin_origin_guard));
        router = router.merge(admin);
    }

    let guard = Arc::new(GuardConfig {
        host_check: opts.host_check.clone(),
        origin_policy: OriginPolicy::from_cors(&opts.cors_origin),
    });

    router
        // Catch + log (when --http-trace-file is set) any request to an unknown path.
        .fallback(unmatched_route)
        .layer(axum::middleware::from_fn_with_state(guard, request_guard::request_guard))
        .layer(TraceLayer::new_for_http())
        // HTTP wire-trace: log every inbound request (method/path/body) when
        // --http-trace-file is set. Outermost so it also sees requests that
        // fall through to `unmatched_route`. No-op when tracing is off.
        .layer(axum::middleware::from_fn(log_request_mw))
        .with_state(state)
}

pub async fn serve(config: ServeConfig) -> anyhow::Result<()> {
    // Start-up rule (SDL 301): a non-loopback bind needs TLS. Checked before
    // anything is loaded or bound.
    let tls_cfg = crate::tls::prepare(
        &config.host,
        config.tls_cert.as_deref(),
        config.tls_key.as_deref(),
        config.tls_min_version,
    )
    .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(ref ca) = config.tls_ca_bundle {
        crate::tls::client_config(Some(ca)).map_err(|e| anyhow::anyhow!(e))?;
        crate::image_fetch::set_extra_ca_bundle(ca.clone());
    }
    // Install the HTTP wire-trace file (no-op when None) before the router serves.
    set_http_trace_file(config.http_trace_file.clone());
    if let Some(ref p) = config.http_trace_file {
        info!(path = %p.display(), "HTTP wire-trace enabled");
    }
    write_http_trace_header();
    let ready = Arc::new(AtomicBool::new(false));
    let slot: Arc<OnceLock<EngineHandles>> = Arc::new(OnceLock::new());

    // Load virtual model profiles (if a file was specified).
    let virtual_profiles: Arc<HashMap<String, VirtualProfile>> =
        if let Some(ref path) = config.profiles_file {
            match crate::virtual_profiles::load_virtual_profiles(path) {
                Ok(profiles) => {
                    if !profiles.is_empty() {
                        info!(count = profiles.len(), path = %path.display(), "loaded virtual model profiles");
                    }
                    Arc::new(profiles)
                }
                Err(e) => {
                    error!(path = %path.display(), "failed to load virtual profiles: {e}");
                    Arc::new(HashMap::new())
                }
            }
        } else {
            Arc::new(HashMap::new())
        };

    // ServerMetrics singleton (issue #74). When `config.metrics` is
    // `Some`, the binary built it before `init_logging` so the K-086 (deleted, no replacement, issue #1177)
    // `MetricsLayer` could be mounted on the global subscriber (PR-5 of
    // unified-memory-tracking); reuse that handle and assume the binary
    // also spawned the persist loop. Otherwise fall back to constructing
    // a fresh handle here — this preserves the pre-PR-5 in-process test
    // path (`tests/metrics_test.rs` builds a `ServeConfig` without the
    // `metrics` field).
    let metrics = match config.metrics.clone() {
        Some(m) => m,
        None => {
            let m = Arc::new(ServerMetrics::new(config.metrics_persist_path.clone()));
            if config.metrics_persist_path.is_some() {
                let persist_metrics = m.clone();
                tokio::spawn(ServerMetrics::persist_loop(
                    persist_metrics,
                    std::time::Duration::from_secs(300),
                ));
            }
            m
        }
    };

    let request_log = config.request_logger.clone().or_else(|| {
        config.request_log_path.as_ref().map(|p| {
            Arc::new(crate::request_log::RequestLogger::new(p)
                .expect("failed to open --request-log file"))
        })
    });

    // Periodic engine debug-dump JSONL capture (`--debug-dump-file` /
    // `--debug-dump-interval-s`). Secondary/backstop coverage — the primary
    // capture mechanism is a harness's per-turn pull of
    // `GET /v1/admin/debug/dump`; this loop exists so a dump trail still
    // accumulates even without an external harness driving requests.
    // Mirrors `ServerMetrics::persist_loop`'s spawn shape above and reuses
    // the `RequestLogger` JSONL-append writer (`request_log.rs:13-32`)
    // rather than inventing a new file abstraction.
    if let Some(ref path) = config.debug_dump_file {
        let logger = Arc::new(
            crate::request_log::RequestLogger::new(path)
                .expect("failed to open --debug-dump-file"),
        );
        let engine_root = config.engine_root.clone();
        let interval = std::time::Duration::from_secs(config.debug_dump_interval_s.max(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            // First tick fires immediately; skip it so the first capture
            // happens one `interval` from now (mirrors `persist_loop`).
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let Some(root) = engine_root else { continue };
                // The verb touches engine locks (bounded try_lock retry
                // plus, at summary level, a cheap scalar read) — run it on
                // a blocking thread so it never stalls the async runtime.
                let result = tokio::task::spawn_blocking(move || {
                    let f = root.engine_debug_dump();
                    f(0) // level=summary
                })
                .await;
                let dump_value = match result {
                    Ok(abi_stable::std_types::RResult::ROk(d)) => {
                        serde_json::from_str::<serde_json::Value>(d.payload_json.as_str())
                            .unwrap_or_else(|e| serde_json::json!({"parse_error": e.to_string()}))
                    }
                    Ok(abi_stable::std_types::RResult::RErr(e)) => {
                        serde_json::json!({"error": e.message.into_string()})
                    }
                    Err(e) => serde_json::json!({"error": format!("join error: {e}")}),
                };
                logger.log(&serde_json::json!({
                    "ts": std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs_f64(),
                    "type": "periodic_debug_dump",
                    "dump": dump_value,
                }));
            }
        });
    }

    let shutdown = Arc::new(tokio::sync::Notify::new());
    let decisions = Arc::new(crate::decisions::config::load_gate(
        std::path::Path::new(&config.gguf_path),
        std::env::var_os(crate::decisions::config::ENV_DECISION_CONFIG)
            .map(std::path::PathBuf::from)
            .as_deref(),
    ));
    let state = AppState {
        engine: slot.clone(),
        ready: ready.clone(),
        default_max_tokens: config.default_max_tokens,
        max_ctx: config.max_ctx,
        default_system: Arc::new(config.default_system.clone()),
        model_aliases: Arc::new(config.model_aliases),
        virtual_profiles,
        metrics: metrics.clone(),
        engine_root: config.engine_root.clone(),
        shutdown: shutdown.clone(),
        request_log: request_log.clone(),
        response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
        decisions,
        model_roots: config.model_roots.into(),
    };
    // Warm the model digest off the request path so `GET /v1/models` can show `decision_model_revision`
    // without reading the GGUF itself.
    if let crate::decisions::config::DecisionsGate::Ready(m) = &*state.decisions {
        let m = m.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = m.identity() {
                tracing::warn!("decision model identity warm-up failed: {e}");
            }
        });
    }
    if state.model_roots.is_empty() {
        info!("decisions_preflight_roots n=0 (preflight refuses)");
    } else {
        let roots: Vec<String> =
            state.model_roots.iter().map(|p| p.display().to_string()).collect();
        info!("decisions_preflight_roots n={} roots={}", roots.len(), roots.join(","));
    }

    // Kick off engine load on a blocking task. `spawn_engine` returns
    // once weights are loaded; it owns a dedicated OS thread internally.
    let engine_slot = slot.clone();
    let engine_ready = ready.clone();
    // Sniff the GGUF for `general.architecture` ahead of engine boot. This
    // is a cheap (CPU-only) metadata read and lets the HTTP handlers gate
    // model-specific surfaces (tools / thinking) BEFORE the request reaches
    // the engine thread, returning a clean 422 for unsupported requests
    // instead of silently dropping fields. Falls back to "unknown" if the
    // GGUF can't be opened — handlers treat unknown conservatively.
    // The value is the family key (`laiath_model::arches::family_key`, plan.md
    // section 3), not the raw arch: MiniCPM5-2B is `llama` + `tokenizer.ggml.pre = minicpm5`.
    // The engine is known here (`config.engine_id`, the manifest key resolved by
    // the bin's engine cascade): arch `qwen4exp` on the NPU engine gates as
    // `capability_gate::QWEN4EXP_NPU_KEY` (no tools / thinking / logprobs).
    // The same open also yields `fold_reasoning_qwen4` (plan.md section 39.2): true only
    // for the Qwen4-35B-A3B template; the template is read only for family `qwen4exp`.
    let (arch, fold_reasoning_qwen4) = laiath_model::gguf::GgufFile::open(&config.gguf_path)
        .ok()
        .and_then(|g| {
            let arch = g.get_str("general.architecture").ok()?;
            let family = laiath_model::arches::family_key(arch, g.get_str("tokenizer.ggml.pre").ok());
            // C-VOCAB (inkling2_loop only): output.weight carries padded rows beyond the real
            // tokenizer vocab; the logprob candidate cut uses the tokenizer token count.
            // Other archs stay unset (no cut).
            if arch == "inkling2_loop" {
                if let Some(laiath_model::gguf::GgufValue::Array(a)) = g.metadata.get("tokenizer.ggml.tokens") {
                    crate::engine::set_logprob_vocab_limit(a.len() as u32);
                }
            }
            // Qwen4-35B-A3B template only (plan.md §39.2 item 6): read + hash the template only for family qwen4exp.
            let fold = family == "qwen4exp"
                && qwen4_fold_flag(family, g.get_str("tokenizer.chat_template").ok());
            Some((crate::protocol::capability_gate::engine_arch_key(family, config.engine_id.as_deref()), fold))
        })
        .unwrap_or_else(|| ("unknown".to_string(), false));
    info!("fold_reasoning_qwen4={}", fold_reasoning_qwen4);

    let engine_config = EngineConfig {
        engine_root: config
            .engine_root
            .clone()
            .expect("DLL-path serve() requires ServeConfig::engine_root"),
        engine_id: config
            .engine_id
            .clone()
            .unwrap_or_else(|| "default".to_string()),
        model_id: config.model_id.clone().unwrap_or_else(|| {
            crate::decisions::config::model_id_for_gguf(std::path::Path::new(&config.gguf_path))
        }),
        default_max_tokens: config.default_max_tokens,
        arch: arch.clone(),
        default_system: config.default_system,
        metrics: Some(metrics.clone()),
        fold_reasoning_qwen4,
    };
    let rlog_for_engine = request_log.clone();
    let max_concurrent_for_log = config.max_concurrent;
    let kv_dtype_for_log = std::env::var("LAIATH_KV_FORMAT").unwrap_or_else(|_| "bf16".to_string());
    let model_name_for_log = config.model_id.clone().unwrap_or_default();
    tokio::task::spawn_blocking(move || match spawn_engine(engine_config, engine_ready) {
        Ok((job_tx, model_card, engine_metrics, _join)) => {
            let handles = EngineHandles {
                job_tx,
                model_card: Arc::new(model_card),
                arch: arch.clone(),
                engine_metrics,
            };
            if engine_slot.set(handles).is_err() {
                error!("engine slot already initialised -- double-start?");
            }
            info!("engine ready");
            if let Some(ref log) = rlog_for_engine {
                log.log(&crate::request_log::ServerReadyEvent::now(
                    model_name_for_log,
                    max_concurrent_for_log,
                    kv_dtype_for_log,
                ));
            }
        }
        Err(e) => {
            error!("engine boot failed: {e:?}");
        }
    });

    if let Some(msg) =
        request_guard::network_exposure_warning(&config.host, config.port, config.enable_admin)
    {
        tracing::warn!("{msg}");
        eprintln!("WARNING: {msg}");
    }
    let opts = RouterOptions {
        cors_origin: config.cors_origin.clone(),
        enable_admin: config.enable_admin,
        host_check: HostCheck::for_bind(&config.host, &config.allowed_hosts),
    };
    info!(enable_admin = opts.enable_admin, cors_origin = %opts.cors_origin, "router options");
    let app = build_router_with_options(state, &opts);
    let addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&addr).await?;
    match tls_cfg {
        Some(cfg) => {
            info!(%addr, "https listener bound");
            crate::tls::serve_tls(listener, app, cfg, shutdown_signal(shutdown)).await?;
        }
        None => {
            info!(%addr, "http listener bound");
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal(shutdown))
                .await?;
        }
    }
    Ok(())
}

/// Qwen4-35B-A3B template only (plan.md §39.2 item 6): true only for family `qwen4exp` with the Qwen4-35B-A3B
/// template (fingerprint); Flash Next (same family, other template) is false.
fn qwen4_fold_flag(family: &str, template: Option<&str>) -> bool {
    family == "qwen4exp" && template.is_some_and(laiath_model::arches::is_qwen4_35b_a3b_template_text)
}

async fn shutdown_signal(shutdown: Arc<tokio::sync::Notify>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let term = async {
        let mut sig =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect(
                "install SIGTERM handler",
            );
        sig.recv().await;
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    let http = shutdown.notified();
    tokio::select! {
        _ = ctrl_c => info!("Ctrl-C received -- shutting down"),
        _ = term => info!("SIGTERM received -- shutting down"),
        _ = http => info!("POST /shutdown received -- shutting down"),
    }
}

#[cfg(test)]
mod tests {
    use super::qwen4_fold_flag;

    const FLASH_NEXT: &str = include_str!("../../laiath-model/src/testdata/qwen38_chat_template.jinja");
    const QWEN4: &str = include_str!("../../laiath-model/src/testdata/qwen4_35b_a3b_chat_template.jinja");

    #[test]
    fn qwen4_fold_flag_identity() {
        assert!(!qwen4_fold_flag("qwen4exp", Some(FLASH_NEXT)));
        assert!(qwen4_fold_flag("qwen4exp", Some(QWEN4)));
        assert!(!qwen4_fold_flag("qwen35moe", Some(QWEN4)));
        assert!(!qwen4_fold_flag("qwen4exp", None));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn trace_path() -> std::path::PathBuf {
        std::env::temp_dir().join(format!("qpc_cov_http_trace_{}.log", std::process::id()))
    }

    fn init_trace() {
        set_http_trace_file(Some(trace_path()));
    }

    fn state() -> AppState {
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new("You are a helpful assistant.".to_string()),
            model_aliases: Arc::new(HashMap::new()),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            request_log: None,
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable(
                "test".into(),
            )),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    async fn body_text(resp: axum::response::Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn trace_contents() -> String {
        std::fs::read_to_string(trace_path()).unwrap_or_default()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn http_trace_middleware_logs_request_response_and_unmatched_route() {
        init_trace();
        assert!(http_trace_enabled());
        let app = build_router(state());
        let req = Request::builder()
            .method("POST")
            .uri("/nope")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"a":1}"#))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::NOT_FOUND);
        let text = body_text(resp).await;
        assert!(text.starts_with("no route for POST /nope"), "{text}");

        let req = Request::builder()
            .method("GET")
            .uri("/version")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let _ = body_text(resp).await;

        let t = trace_contents();
        assert!(t.contains("--> POST /nope"), "{t}");
        assert!(t.contains(r#"body[7B]={"a":1}"#), "{t}");
        assert!(t.contains("!!! UNMATCHED ROUTE: POST /nope"), "{t}");
        assert!(t.contains("<-- POST /nope status=404"), "{t}");
        assert!(t.contains("<== POST /nope resp_body["), "{t}");
        assert!(t.contains("--> GET /version"), "{t}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn write_http_trace_header_records_launch_config() {
        init_trace();
        // SAFETY: V15 runs with --test-threads=1, no other thread reads the env.
        unsafe { std::env::set_var("LAIATH_COV_X", "1") };
        write_http_trace_header();
        unsafe { std::env::remove_var("LAIATH_COV_X") };
        let t = trace_contents();
        assert!(t.contains("=== launch config"), "{t}");
        assert!(t.contains("env: LAIATH_COV_X=1"), "{t}");
        assert!(t.contains("=== end launch config ==="), "{t}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn build_router_serves_health_and_version() {
        init_trace();
        let app = build_router(state());
        let req = Request::builder().uri("/health").body(Body::empty()).unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        assert_eq!(body_text(resp).await, "ok");

        let req = Request::builder().uri("/version").body(Body::empty()).unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body_text(resp).await).unwrap();
        assert_eq!(v["engine"], "laiath");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn chat_route_video_frames_parse_errors_are_400_others_keep_422() {
        init_trace();
        let app = build_router(state());
        let post = |content: serde_json::Value| {
            let body = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": content}]});
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let png = "data:image/png;base64,AAAA";
        let vf = |v: serde_json::Value| serde_json::json!([{"type": "video_frames", "video_frames": v}]);
        // C-API rejections (V10 rows 1, 4, 5): HTTP 400 invalid_request_error naming the field.
        for (content, want) in [
            (vf(serde_json::json!({"frames": vec![png; 769]})), "video_frames.frames must hold 1..=768 frames"),
            (vf(serde_json::json!({"frames": ["https://example.com/a.png"]})), "must be a data: URL"),
            (vf(serde_json::json!({"frames": [png, png], "frames_indices": [0]})), "frames_indices"),
        ] {
            let resp = app.clone().oneshot(post(content)).await.unwrap();
            assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST);
            let text = body_text(resp).await;
            assert!(text.contains(want) && text.contains("invalid_request_error"), "{text}");
        }
        // Other body data errors keep axum's 422 (unknown part type, bad image data URL).
        for content in [
            serde_json::json!([{"type": "audio"}]),
            serde_json::json!([{"type": "image_url", "image_url": {"url": "ftp://h/x.png"}}]),
        ] {
            let resp = app.clone().oneshot(post(content)).await.unwrap();
            assert_eq!(resp.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
        }
        // A valid video part passes parsing and reaches the handler (no engine here: 503).
        let resp = app.oneshot(post(vf(serde_json::json!({"frames": [png]})))).await.unwrap();
        assert_eq!(resp.status(), axum::http::StatusCode::SERVICE_UNAVAILABLE);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/completions",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn priority_parse_errors_are_400_on_all_routes() {
        init_trace();
        let app = build_router(state());
        let base = |path: &str| -> serde_json::Value {
            match path {
                "/v1/chat/completions" => serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
                "/v1/completions" => serde_json::json!({"model": "m", "prompt": "hi"}),
                "/v1/messages" => serde_json::json!({"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}),
                _ => serde_json::json!({"model": "m", "input": "hi"}),
            }
        };
        let post = |path: &str, body: serde_json::Value| {
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        for path in ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"] {
            for bad in [serde_json::json!(3), serde_json::json!("1")] {
                let mut body = base(path);
                body["priority"] = bad.clone();
                let resp = app.clone().oneshot(post(path, body)).await.unwrap();
                assert_eq!(resp.status(), axum::http::StatusCode::BAD_REQUEST, "{path} priority={bad}");
                let text = body_text(resp).await;
                assert!(text.contains("invalid_request_error"), "{path}: {text}");
            }
            // A valid level passes parsing and reaches the handler (no engine here: 503).
            let mut body = base(path);
            body["priority"] = serde_json::json!(0);
            let resp = app.clone().oneshot(post(path, body)).await.unwrap();
            // /v1/messages resolves the model before the engine check, so an unknown model is 404 there.
            let reached = if path == "/v1/messages" {
                axum::http::StatusCode::NOT_FOUND
            } else {
                axum::http::StatusCode::SERVICE_UNAVAILABLE
            };
            assert_eq!(resp.status(), reached, "{path} priority=0");
            // A non-priority data error keeps axum's 422.
            let mut body = base(path);
            let key = if path == "/v1/responses" { "max_output_tokens" } else { "max_tokens" };
            body[key] = serde_json::json!("x");
            let resp = app.clone().oneshot(post(path, body)).await.unwrap();
            assert_eq!(resp.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY, "{path} max_tokens");
        }
    }
}
