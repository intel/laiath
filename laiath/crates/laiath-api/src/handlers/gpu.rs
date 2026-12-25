// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Admin-surface endpoint for on-demand GPU memory-bandwidth profiling.
//!
//! `POST /v1/admin/gpu/bw-profile?window_ms=200`
//!
//! Runs a `zet` (Level Zero Tools/Metrics, OA/MDAPI) profiling pass via
//! the engine ABI verb `engine_gpu_bw_profile` and returns the averaged
//! GPU memory read/write bandwidth. This captures the bandwidth that
//! `zes` (`zesMemoryGetBandwidth`) cannot expose on the LNL iGPU — see
//! `laiath_kernels::zet`.
//!
//! Localhost-trust-only (same posture as the other `/v1/admin/*`
//! endpoints — LAIATH binds 127.0.0.1, no auth).
//!
//! ## Why it's a blocking, exclusive pass
//!
//! The OA metrics unit is system-exclusive: the streamer owns it for the
//! sampling window, and a co-running unitrace `--metric-sampling` / VTune
//! (or a second concurrent call) makes the verb return `ok:false`. The
//! call BLOCKS for ~`window_ms`, so we run it on a blocking thread
//! (`spawn_blocking`) to avoid stalling the async executor.

use axum::extract::{Query, State};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::state::AppState;

/// Query params for the profiling pass.
#[derive(Debug, Deserialize)]
pub struct BwProfileQuery {
    /// Sampling window in milliseconds. Engine clamps to [10, 5000].
    /// Defaults to 200 ms (≈ a few hundred OA reports at the driver's
    /// sampling period — enough to average out).
    #[serde(default = "default_window_ms")]
    pub window_ms: u32,
}

fn default_window_ms() -> u32 {
    200
}

/// JSON body returned by `POST /v1/admin/gpu/bw-profile`.
#[derive(Debug, Clone, Serialize)]
pub struct BwProfileResponse {
    /// True iff a profiling pass completed. False when GPU bw profiling
    /// is unavailable (no GPU, non-Windows/non-sycl build, OA unit busy,
    /// engine not loaded); `error` then carries the cause.
    pub ok: bool,
    /// Averaged GPU memory read bandwidth in GB/s over the window.
    pub read_gbps: f64,
    /// Averaged GPU memory write bandwidth in GB/s over the window.
    pub write_gbps: f64,
    /// Raw bytes read over the window (0 if the metric group lacks the
    /// byte counters).
    pub read_bytes: u64,
    /// Raw bytes written over the window.
    pub write_bytes: u64,
    /// Number of OA reports collected (0 ⇒ no observation).
    pub reports: u32,
    /// Window the pass actually spanned, microseconds.
    pub window_us: u64,
    /// Metric group used (e.g. "MemoryProfile").
    pub group: String,
    /// Failure cause when `ok == false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl BwProfileResponse {
    fn unavailable(msg: &str) -> Self {
        BwProfileResponse {
            ok: false,
            read_gbps: 0.0,
            write_gbps: 0.0,
            read_bytes: 0,
            write_bytes: 0,
            reports: 0,
            window_us: 0,
            group: String::new(),
            error: Some(msg.to_string()),
        }
    }
}

/// `POST /v1/admin/gpu/bw-profile`
pub async fn bw_profile(
    State(state): State<AppState>,
    Query(q): Query<BwProfileQuery>,
) -> Json<BwProfileResponse> {
    Json(run_profile(state.engine_root, q.window_ms).await)
}

#[cfg(feature = "sycl")]
async fn run_profile(
    engine_root: Option<laiath_engine_abi::EngineRootRef>,
    window_ms: u32,
) -> BwProfileResponse {
    let Some(root) = engine_root else {
        return BwProfileResponse::unavailable("engine not loaded");
    };
    // The verb blocks for ~window_ms (OA streamer sampling), so run it on
    // a blocking thread. EngineRootRef is a Copy abi_stable prefix-ref
    // (Send + 'static), so it moves into the closure cleanly.
    let result = tokio::task::spawn_blocking(move || {
        let f = root.engine_gpu_bw_profile();
        f(window_ms)
    })
    .await;

    let rr = match result {
        Ok(rr) => rr,
        Err(e) => {
            tracing::warn!(error = %e, "engine_gpu_bw_profile join failed");
            return BwProfileResponse::unavailable("profiling task panicked");
        }
    };

    match rr {
        abi_stable::std_types::RResult::ROk(p) => BwProfileResponse {
            ok: p.ok,
            read_gbps: p.read_gbps,
            write_gbps: p.write_gbps,
            read_bytes: p.read_bytes,
            write_bytes: p.write_bytes,
            reports: p.reports,
            window_us: p.window_us,
            group: p.group.into_string(),
            error: p.error.into_option().map(|s| s.into_string()),
        },
        abi_stable::std_types::RResult::RErr(e) => {
            tracing::warn!(error = %e.message, "engine_gpu_bw_profile failed");
            BwProfileResponse::unavailable(&e.message)
        }
    }
}

#[cfg(not(feature = "sycl"))]
async fn run_profile(
    _engine_root: Option<laiath_engine_abi::EngineRootRef>,
    _window_ms: u32,
) -> BwProfileResponse {
    BwProfileResponse::unavailable("gpu bw profiling requires a sycl build")
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn wp24b1_state() -> AppState {
        use std::sync::{atomic::AtomicBool, Arc, OnceLock};
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(Default::default()),
            virtual_profiles: Arc::new(Default::default()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("x".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    fn wp24b1_expected_error() -> &'static str {
        if cfg!(feature = "sycl") { "engine not loaded" } else { "gpu bw profiling requires a sycl build" }
    }

    #[test]
    fn wp24b1_default_window_ms_is_200() {
        assert_eq!(default_window_ms(), 200);
        let q: BwProfileQuery = serde_json::from_str("{}").unwrap();
        assert_eq!(q.window_ms, 200);
    }

    #[test]
    fn wp24b1_unavailable_response_fields() {
        let r = BwProfileResponse::unavailable("boom");
        assert!(!r.ok);
        assert_eq!((r.read_bytes, r.write_bytes, r.reports, r.window_us), (0, 0, 0, 0));
        assert_eq!(r.read_gbps, 0.0);
        assert!(r.group.is_empty());
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["error"], "boom");
    }

    #[tokio::test]
    async fn wp24b1_run_profile_without_engine_root_unavailable() {
        let r = run_profile(None, 50).await;
        assert!(!r.ok);
        assert_eq!(r.error.as_deref(), Some(wp24b1_expected_error()));
    }

    #[tokio::test]
    async fn wp24b1_bw_profile_handler_without_engine_root() {
        let Json(r) = bw_profile(State(wp24b1_state()), Query(BwProfileQuery { window_ms: 50 })).await;
        assert!(!r.ok);
        assert_eq!(r.reports, 0);
        assert_eq!(r.error.as_deref(), Some(wp24b1_expected_error()));
    }
}
