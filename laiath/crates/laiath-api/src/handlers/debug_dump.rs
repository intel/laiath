// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Admin-surface endpoint exposing the engine-internal debug dump.
//!
//! `GET /v1/admin/debug/dump?level=summary|full` (default `summary`)
//!
//! Surfaces engine state (radix tree shape, GDN snapshot ladder, KV pool
//! occupancy, scheduler state) that previously only existed behind
//! `LAIATH_GDN_TRACE=1` `eprintln!` to stderr — no foreknowledge or server
//! restart required to get a snapshot.
//!
//! Localhost-trust-only (same posture as the other `/v1/admin/*`
//! endpoints — LAIATH binds 127.0.0.1, no auth), matching
//! `handlers/sysman.rs`.
//!
//! `level=full` also walks the radix tree for the GDN ladder / pending-
//! reservation table, which is slower and can fault cold pages back into
//! resident memory (the same documented effect as `/v1/stats`'s tree walk) — use `summary`
//! for frequent polling.

use axum::extract::{Query, State};
use axum::Json;
use serde::Deserialize;

use crate::state::AppState;

/// Query params for the dump.
#[derive(Debug, Deserialize)]
pub struct DebugDumpQuery {
    #[serde(default)]
    pub level: DumpLevel,
}

#[derive(Debug, Default, Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum DumpLevel {
    #[default]
    Summary,
    Full,
}

impl DumpLevel {
    fn as_verb_arg(self) -> u32 {
        match self {
            DumpLevel::Summary => 0,
            DumpLevel::Full => 1,
        }
    }
}

/// `GET /v1/admin/debug/dump`
pub async fn dump(
    State(state): State<AppState>,
    Query(q): Query<DebugDumpQuery>,
) -> Json<serde_json::Value> {
    Json(run_dump(state.engine_root, q.level))
}

#[cfg(feature = "sycl")]
fn run_dump(
    engine_root: Option<laiath_engine_abi::EngineRootRef>,
    level: DumpLevel,
) -> serde_json::Value {
    let Some(root) = engine_root else {
        return serde_json::json!({
            "meta": { "engine_ready": false },
            "error": "engine not loaded",
        });
    };
    let f = root.engine_debug_dump();
    match f(level.as_verb_arg()) {
        abi_stable::std_types::RResult::ROk(dump) => {
            match serde_json::from_str::<serde_json::Value>(dump.payload_json.as_str()) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!(error = %e, "engine_debug_dump returned unparseable JSON");
                    serde_json::json!({
                        "meta": { "engine_ready": true },
                        "error": format!("unparseable debug-dump payload: {e}"),
                    })
                }
            }
        }
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_debug_dump failed");
            serde_json::json!({
                "meta": { "engine_ready": true },
                "error": e.message.into_string(),
            })
        }
    }
}

#[cfg(not(feature = "sycl"))]
fn run_dump(
    _engine_root: Option<laiath_engine_abi::EngineRootRef>,
    _level: DumpLevel,
) -> serde_json::Value {
    serde_json::json!({
        "meta": { "engine_ready": false },
        "error": "debug dump requires a sycl build",
    })
}
