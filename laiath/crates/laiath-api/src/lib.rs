// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! LAIATH OpenAI-compatible HTTP API.
//!
//! See `docs/architecture/authoritative-architecture.md` §3.9 (authoritative architecture, narrow-waist) for this crate's
//! role (L7 tier: entry point, depends on L0–L6).
//!
//! Locked decisions (see `.laiath/tasks/04-18-openai-api-support/plan.md`):
//! - `/v1/chat/completions` (SSE + non-stream) + `/v1/models` + `/health` + `/ready`
//! - axum 0.7 + tower-http
//! - Concurrency: dedicated engine thread + `std::mpsc::Sender<Job>` (ADR-1)
//! - Custom metrics at top-level `laiath_metrics`, not inside `usage` (ADR-2)
//! - Session + GpuSessionCache pooled across requests (ADR-3)
//! - `</think>` token-id primary, text-rolling-window fallback (ADR-4)
//! - Strip `<think>...</think>` from prior assistant messages (ADR-5)
//! - UTF-8 boundary buffering for streaming output (ADR-6)

pub mod engine_autodetect;
pub mod engine_dll;
pub mod engine_loader;
pub mod engine_metrics;
pub mod engine_request;
pub mod engine_select;
pub mod error;
pub mod host_rss;
#[cfg(feature = "http")]
pub mod image_fetch;
pub mod log_sink;
pub mod logging;
pub mod metrics;
pub mod metrics_layer;
pub mod pdf_render;
#[cfg(feature = "http")]
pub mod request_guard;
#[cfg(feature = "http")]
pub mod tls;
pub mod think_detect;
pub mod tool_parser;
pub mod decisions;
pub mod tool_support;
pub mod utf8buf;
pub mod request_log;
pub mod smoe_cli;
pub mod tokenize_reuse_cli;
pub mod virtual_profiles;

/// Wire-protocol surfaces. Each submodule is a peer (`openai`,
/// `anthropic`); both reach the engine via `engine_request::EngineRequest`
/// and share `state::AppState::resolve_model_unified` for model
/// resolution. See `protocol/mod.rs`.
///
/// Imports use the full path: `laiath_api::protocol::openai::schema`,
/// `laiath_api::protocol::anthropic::handler`, etc. Hard-cutover —
/// the previous top-level `schema` / `schema_anthropic` / `sse` /
/// `sse_anthropic` paths and `handlers::{chat,anthropic}` are removed.
pub mod protocol;

// HTTP-facing modules. They depend on axum/tower-http/etc.

#[cfg(feature = "sycl")]
pub mod engine;
#[cfg(feature = "sycl")]
pub mod state;

#[cfg(all(feature = "sycl", feature = "http"))]
pub mod handlers;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod server;

#[cfg(all(feature = "sycl", feature = "http"))]
pub use server::{serve, ServeConfig};
pub use error::ApiError;
