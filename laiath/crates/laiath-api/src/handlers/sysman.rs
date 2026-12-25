// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Admin-surface endpoints for the engine's GPU frequency sampler.
//!
//! `POST /v1/admin/sysman/enable`  — turn the frequency sampler on
//! `POST /v1/admin/sysman/disable` — turn it off
//! `GET  /v1/admin/sysman/status`  — read current toggle state
//!
//! All three are localhost-trust-only (LAIATH binds to 127.0.0.1 by
//! default and has no auth — same posture as `/shutdown`). They route
//! through the engine ABI verbs `engine_sysman_set_enabled` /
//! `engine_sysman_status`, so the toggle state lives in the engine
//! cdylib (which is where the sampler thread runs and where
//! `SysmanContext::new` runs).
//!
//! Lifecycle subtlety: `enable` after a previous `disable` is cheap
//! (just an atomic store). The first `enable` triggers the lazy
//! `SysmanContext::new` (`zesInit` + driver enum + freq-domain enum).
//! `disable` does NOT tear that down — Level Zero Sysman has no
//! spec-defined `zesShutdown`, so the sysman session is bound to the
//! process's lifetime regardless of the toggle. `disable` just makes
//! the sampler skip the `zesFrequencyGetState` call on each tick.

use axum::extract::State;
use axum::Json;
use serde::Serialize;

use crate::state::AppState;

/// JSON body returned by all three sysman admin endpoints. `enabled`
/// reflects the current `SYSMAN_ENABLED` AtomicBool; `initialised`
/// reflects whether `SysmanContext::new` has succeeded at least once
/// during this process's lifetime (one-way — initialisation cannot be
/// reversed).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct SysmanStatusResponse {
    pub enabled: bool,
    pub initialised: bool,
}

/// Public form so `metrics::json_stats` can include the toggle status
/// in `/v1/stats`.
pub fn pull_status_for_stats(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> SysmanStatusResponse {
    pull_status(engine_root)
}

#[cfg(feature = "sycl")]
fn pull_status(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> SysmanStatusResponse {
    let Some(root) = engine_root else {
        return SysmanStatusResponse {
            enabled: false,
            initialised: false,
        };
    };
    let f = root.engine_sysman_status();
    match f() {
        abi_stable::std_types::RResult::ROk(s) => SysmanStatusResponse {
            enabled: s.enabled,
            initialised: s.initialised,
        },
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_sysman_status failed");
            SysmanStatusResponse {
                enabled: false,
                initialised: false,
            }
        }
    }
}

#[cfg(feature = "sycl")]
fn set_enabled(
    engine_root: Option<&laiath_engine_abi::EngineRootRef>,
    enabled: bool,
) -> SysmanStatusResponse {
    let Some(root) = engine_root else {
        return SysmanStatusResponse {
            enabled: false,
            initialised: false,
        };
    };
    let f = root.engine_sysman_set_enabled();
    match f(enabled) {
        abi_stable::std_types::RResult::ROk(s) => SysmanStatusResponse {
            enabled: s.enabled,
            initialised: s.initialised,
        },
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_sysman_set_enabled failed");
            SysmanStatusResponse {
                enabled: false,
                initialised: false,
            }
        }
    }
}

#[cfg(not(feature = "sycl"))]
fn pull_status(
    _engine_root: Option<&laiath_engine_abi::EngineRootRef>,
) -> SysmanStatusResponse {
    // Without sycl the engine-side sysman wrapper isn't compiled in;
    // surface a stable always-disabled response.
    SysmanStatusResponse {
        enabled: false,
        initialised: false,
    }
}

#[cfg(not(feature = "sycl"))]
fn set_enabled(
    _engine_root: Option<&laiath_engine_abi::EngineRootRef>,
    _enabled: bool,
) -> SysmanStatusResponse {
    SysmanStatusResponse {
        enabled: false,
        initialised: false,
    }
}

/// `POST /v1/admin/sysman/enable`
pub async fn enable(State(state): State<AppState>) -> Json<SysmanStatusResponse> {
    Json(set_enabled(state.engine_root.as_ref(), true))
}

/// `POST /v1/admin/sysman/disable`
pub async fn disable(State(state): State<AppState>) -> Json<SysmanStatusResponse> {
    Json(set_enabled(state.engine_root.as_ref(), false))
}

/// `GET /v1/admin/sysman/status`
pub async fn status(State(state): State<AppState>) -> Json<SysmanStatusResponse> {
    Json(pull_status(state.engine_root.as_ref()))
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn app() -> AppState {
        AppState {
            engine: Default::default(),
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
            decisions: std::sync::Arc::new(crate::decisions::config::test_support::ready_gate()),
            model_roots: std::sync::Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    // No engine root: both handlers return the fixed always-disabled body.
    #[tokio::test]
    async fn wp24f_disable_without_engine_root_reports_disabled() {
        let Json(r) = disable(State(app())).await;
        assert!(!r.enabled && !r.initialised, "{r:?}");
    }

    #[tokio::test]
    async fn wp24f_status_without_engine_root_reports_disabled() {
        let Json(r) = status(State(app())).await;
        assert!(!r.enabled && !r.initialised, "{r:?}");
    }
}
