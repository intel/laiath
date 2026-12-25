// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses API (`/v1/responses`) wire-protocol surface.
//!
//! - `schema` -- `ResponsesRequest` / `ResponseObject` / `OutputItem` etc.,
//!   plus translation into the neutral `EngineRequest`. Always compiled (no
//!   axum dep).
//! - `store` -- in-memory `previous_response_id` continuation store. Always
//!   compiled (no axum dep; pure std/serde_json/Message) so its tests run
//!   under a plain `cargo test -p laiath-api`.
//! - `sse` -- `text/event-stream` chunk constructors. Requires the `sycl` +
//!   `http` feature pair (axum / tokio dep).
//! - `handler` -- `POST /v1/responses` + `GET /v1/responses/:id` axum
//!   handlers. Requires `sycl` + `http`.

pub mod schema;
pub mod store;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod sse;
#[cfg(all(feature = "sycl", feature = "http"))]
pub mod handler;
