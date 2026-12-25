// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Shared HTTP application state.
//!
//! Design note (ADR-7): `/health` must respond 200 the moment the TCP
//! listener binds, even while the engine is still loading weights (which
//! takes tens of seconds for Qwen3.5-35B). We therefore store the engine
//! handles inside an `Arc<OnceLock<EngineHandles>>` and start axum BEFORE
//! the engine is ready. The `ready` atom flips once the engine thread
//! has finished loading and placed its handles into the slot.

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, OnceLock};

use crate::engine::Job;
use crate::engine_metrics::EngineMetrics;
use crate::metrics::ServerMetrics;
use crate::protocol::openai::schema::ModelCard;
use crate::request_log::RequestLogger;
use crate::virtual_profiles::VirtualProfile;
use laiath_engine_abi::EngineRootRef;

pub struct EngineHandles {
    /// Queue into the engine thread. Cloned per request.
    pub job_tx: mpsc::Sender<Job>,
    /// Immutable model metadata (ref-counted).
    pub model_card: Arc<ModelCard>,
    /// `general.architecture` from the GGUF (e.g. "qwen35moe", "gemma4",
    /// "unknown"). Read once at engine startup. Used by HTTP handlers to
    /// gate model-specific surfaces (e.g. tools 422 for archs without
    /// tool-call rendering — see `laiath_model::arches::supports_tools`).
    pub arch: String,
    /// Process-wide engine-side latency histogram handle (TTFT/ITL),
    /// returned by `spawn_engine` but previously discarded by its only
    /// caller (`server.rs`) — the data it tracks (`engine.rs:1299,1303`)
    /// never reached `/v1/metrics` as a result (issue #1470). Threaded
    /// through here so `handlers::metrics::prometheus_metrics` can read it.
    pub engine_metrics: Arc<EngineMetrics>,
}

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<OnceLock<EngineHandles>>,
    /// Flips to `true` once the engine thread finishes loading weights
    /// and populates `engine`.
    pub ready: Arc<AtomicBool>,
    pub default_max_tokens: usize,
    /// Maximum context length passed via `--max-ctx`. Exposed through
    /// `/v1/stats` so the agent framework sidecar can read the true context window
    /// instead of falling back to its config default.
    pub max_ctx: usize,
    pub default_system: Arc<String>,
    pub model_aliases: Arc<HashMap<String, String>>,
    /// Virtual model profiles loaded from `--profiles-file`.
    /// Each key is a virtual model ID; the value carries optional
    /// overrides (system, temperature, etc.). Empty when no file is given.
    pub virtual_profiles: Arc<HashMap<String, VirtualProfile>>,
    /// Server-side dual-scope metrics aggregator (issue #74). Exposed via
    /// `/v1/metrics` (Prometheus text) + `/v1/stats` (JSON). Always present;
    /// persistence to `~/.laiath/metrics.json` is opt-in at construction.
    pub metrics: Arc<ServerMetrics>,
    /// Reference to the loaded engine `EngineRoot` vtable. Populated when
    /// the api was launched via `bin/laiath-api.rs` (DLL-path); `None` in
    /// unit tests or hypothetical future in-process modes.
    pub engine_root: Option<EngineRootRef>,
    /// Graceful-shutdown notifier. The `POST /shutdown` handler calls
    /// `notify_one()`; `serve()`'s shutdown_signal future awaits this
    /// alongside Ctrl-C/SIGTERM, so an HTTP-driven shutdown takes the
    /// same path that flushes metrics and closes engine handles.
    /// Required on Windows where Bash background tasks have no TTY
    /// signal channel — the per-WL teardown step in the release-notes
    /// pipeline relies on this endpoint instead of `taskkill /F`.
    pub shutdown: Arc<tokio::sync::Notify>,
    /// Optional JSONL request event logger (`--request-log`).
    pub request_log: Option<Arc<RequestLogger>>,
    /// In-memory `previous_response_id` continuation store for the OpenAI
    /// Responses API surface (`/v1/responses`). Always constructed (empty
    /// when unused by other surfaces).
    pub response_store: Arc<crate::protocol::responses::store::ResponseStore>,
    /// Decision gate, loaded once at startup (`Unavailable` when no valid decision config).
    pub decisions: Arc<crate::decisions::config::DecisionsGate>,
    /// Canonical `--model-root` directories; empty = preflight refuses (403).
    pub model_roots: Arc<[std::path::PathBuf]>,
}

impl AppState {
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    /// Access the engine handles once loaded. Returns `None` while the
    /// engine is still coming up.
    pub fn engine(&self) -> Option<&EngineHandles> {
        self.engine.get()
    }

    /// Unified model resolution across all surfaces.
    ///
    /// Precedence:
    /// 1. Virtual profiles (`--profiles-file`)
    /// 2. Model aliases (`--model-alias ALIAS=LOCAL_ID`)
    /// 3. Physical model ID (exact match against engine's loaded model)
    ///
    /// Both /v1/chat/completions and /v1/messages route through this
    /// — neither protocol is privileged. The default-alias seed
    /// (`default_aliases`) currently injects common Claude model
    /// names mapped to the local engine, but the lookup mechanism is
    /// protocol-agnostic; an operator can register `gpt-4o=local-model`
    /// via `--model-alias` and it will resolve on either endpoint.
    ///
    /// Returns `Some((physical_id, Option<&VirtualProfile>))` on match,
    /// `None` when the requested model is unknown.
    pub fn resolve_model_unified(&self, id: &str) -> Option<(String, Option<&VirtualProfile>)> {
        // 1. Virtual profiles (always compiled)
        if let Some(profile) = self.virtual_profiles.get(id) {
            if let Some(handles) = self.engine.get() {
                return Some((handles.model_card.id.clone(), Some(profile)));
            }
            return None;
        }

        // 2. Model aliases.
        if let Some(target) = self.model_aliases.get(id) {
            return Some((target.clone(), None));
        }

        // 3. Physical model ID (exact match)
        if let Some(handles) = self.engine.get() {
            if handles.model_card.id == id {
                return Some((id.to_string(), None));
            }
        }

        None
    }

    /// Seed map used when the operator passes no `--model-alias` flags.
    /// Currently injects common Claude model names mapped to the local
    /// engine so an off-the-shelf Anthropic SDK client works against
    /// `/v1/messages` without per-deploy config. The alias mechanism
    /// itself (`resolve_model_unified` step 2) is protocol-agnostic,
    /// so these aliases also resolve on `/v1/chat/completions` if a
    /// client happens to send one of these names there.
    ///
    /// The OpenAI side does not seed default aliases (e.g. `gpt-4o`)
    /// because most OpenAI clients let the user configure the model
    /// id explicitly per-request, whereas Anthropic SDKs default to
    /// the latest Claude name.
    pub fn default_aliases(local_model_id: &str) -> HashMap<String, String> {
        [
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-haiku-4-5",
            "claude-3-5-sonnet-20241022",
            "claude-3-opus-20240229",
        ]
        .iter()
        .map(|k| (k.to_string(), local_model_id.to_string()))
        .collect()
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;

    fn state_with_aliases(aliases: HashMap<String, String>) -> AppState {
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(aliases),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::new()),
        }
    }

    fn state_with_engine(aliases: HashMap<String, String>, model_id: &str) -> AppState {
        let (tx, _rx) = mpsc::channel::<Job>();
        let handles = EngineHandles {
            job_tx: tx,
            model_card: Arc::new(ModelCard {
                id: model_id.to_string(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }),
            arch: "qwen35moe".to_string(),
            engine_metrics: Arc::new(EngineMetrics::new()),
        };
        let slot = Arc::new(OnceLock::new());
        let _ = slot.set(handles);
        AppState {
            engine: slot,
            ready: Arc::new(AtomicBool::new(true)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(aliases),
            virtual_profiles: Arc::new(HashMap::new()),
            metrics: Arc::new(ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("test".into())),
            model_roots: Arc::from(Vec::new()),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_alias_resolve_known() {
        let mut aliases = HashMap::new();
        aliases.insert("claude-sonnet-4-6".to_string(), "local-model".to_string());
        let state = state_with_aliases(aliases);
        assert_eq!(
            state.resolve_model_unified("claude-sonnet-4-6").map(|(id, _)| id),
            Some("local-model".to_string()),
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_alias_resolve_unknown() {
        let state = state_with_aliases(HashMap::new());
        assert_eq!(
            state.resolve_model_unified("claude-opus-4-7").map(|(id, _)| id),
            None,
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_alias_resolve_exact_id() {
        let state = state_with_engine(HashMap::new(), "Qwen3.5-35B-A3B-Q4_K_M");
        assert_eq!(
            state.resolve_model_unified("Qwen3.5-35B-A3B-Q4_K_M").map(|(id, _)| id),
            Some("Qwen3.5-35B-A3B-Q4_K_M".to_string()),
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_alias_resolve_default_aliases() {
        let aliases = AppState::default_aliases("my-model");
        assert!(aliases.contains_key("claude-sonnet-4-6"));
        assert!(aliases.contains_key("claude-opus-4-7"));
        assert!(aliases.contains_key("claude-haiku-4-5"));
        assert_eq!(aliases.get("claude-sonnet-4-6").unwrap(), "my-model");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unified_resolve_virtual_profile_first() {
        let mut profiles = HashMap::new();
        profiles.insert("laiath-coder".to_string(), VirtualProfile {
            system: Some("Code!".to_string()),
            temperature: Some(0.2),
            top_p: None, top_k: None, thinking: None, max_tokens: None,
        });
        let mut state = state_with_engine(HashMap::new(), "Qwen3.5-35B");
        state.virtual_profiles = Arc::new(profiles);
        let result = state.resolve_model_unified("laiath-coder");
        assert!(result.is_some());
        let (physical, profile) = result.unwrap();
        assert_eq!(physical, "Qwen3.5-35B");
        assert!(profile.is_some());
        assert_eq!(profile.unwrap().temperature, Some(0.2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unified_resolve_alias_second() {
        let mut aliases = HashMap::new();
        aliases.insert("claude-sonnet-4-6".to_string(), "Qwen3.5-35B".to_string());
        let state = state_with_engine(aliases, "Qwen3.5-35B");
        let result = state.resolve_model_unified("claude-sonnet-4-6");
        assert!(result.is_some());
        let (physical, profile) = result.unwrap();
        assert_eq!(physical, "Qwen3.5-35B");
        assert!(profile.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unified_resolve_physical_id_third() {
        let state = state_with_engine(HashMap::new(), "Qwen3.5-35B");
        let result = state.resolve_model_unified("Qwen3.5-35B");
        assert!(result.is_some());
        let (physical, profile) = result.unwrap();
        assert_eq!(physical, "Qwen3.5-35B");
        assert!(profile.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unified_resolve_unknown_returns_none() {
        let state = state_with_engine(HashMap::new(), "Qwen3.5-35B");
        assert!(state.resolve_model_unified("nonexistent").is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unified_virtual_profile_takes_precedence_over_alias() {
        let mut aliases = HashMap::new();
        aliases.insert("shared-name".to_string(), "Qwen3.5-35B".to_string());
        let mut profiles = HashMap::new();
        profiles.insert("shared-name".to_string(), VirtualProfile {
            system: None, temperature: Some(0.5),
            top_p: None, top_k: None, thinking: None, max_tokens: None,
        });
        let mut state = state_with_engine(aliases, "Qwen3.5-35B");
        state.virtual_profiles = Arc::new(profiles);
        let result = state.resolve_model_unified("shared-name");
        assert!(result.is_some());
        let (_physical, profile) = result.unwrap();
        assert!(profile.is_some());
        assert_eq!(profile.unwrap().temperature, Some(0.5));
    }
}
