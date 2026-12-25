// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Wire-protocol implementations.
//!
//! Each submodule is a peer protocol surface that converts an
//! incoming wire-shape request to the internal `EngineRequest`,
//! drives generation against the engine, and serialises responses
//! back to the wire shape (streamed via SSE or one-shot JSON).
//!
//! Both protocols route through `state::AppState::resolve_model_unified`
//! for model id / virtual profile / alias resolution; neither is
//! privileged. See `state.rs` for the resolution policy.

pub mod capability_gate;
pub mod degrade;
pub mod openai;
pub mod anthropic;
pub mod responses;
pub mod prompt_hint_wire;
pub mod priority;
pub(crate) mod thinking_policy;
