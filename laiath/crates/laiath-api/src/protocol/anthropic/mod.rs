// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Anthropic Messages wire-protocol surface.
//!
//! - `schema` — `MessagesRequest` / `MessagesResponse` /
//!   `AnthropicMessage` / `MessageContent` / `ContentBlock` etc.,
//!   plus `impl From<MessagesRequest> for EngineRequest`.
//! - `sse` — Anthropic event-stream chunk constructors
//!   (`message_start`, `content_block_start`, `content_block_delta`,
//!   `content_block_stop`, `message_delta`, `message_stop`, `ping`).
//! - `handler` — `POST /v1/messages` axum handler.

pub mod schema;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod sse;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod handler;
