// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Protocol-agnostic HTTP handlers (health, metrics, models, sysman, gpu).
//!
//! Per-protocol handlers live under
//! `crate::protocol::{openai,anthropic}::handler` — those are the
//! `POST /v1/chat/completions` and `POST /v1/messages` entry points.

pub mod cache_session;
pub mod count_tokens;
pub mod debug_dump;
pub mod gpu;
pub mod health;
pub mod metrics;
pub mod models;
pub mod sysman;
