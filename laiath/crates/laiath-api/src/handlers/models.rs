// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `GET /v1/models` and `GET /v1/models/:model_id` -- never touches the engine channel.

use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::error::ApiError;
use crate::protocol::openai::schema::ModelCard;
use crate::state::AppState;

pub async fn list_models(State(state): State<AppState>) -> Response {
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };

    // Start with the physical model card. `max_model_len` is a vLLM-compatible extension field
    // (clients such as the upstream decision package read the context length from it).
    let mut cards = vec![physical_card_json(&state, &engine.model_card)];

    // Append one card per virtual model profile so they appear in
    // GET /v1/models alongside the physical model.
    for virtual_id in state.virtual_profiles.keys() {
        cards.push(card_json(
            &ModelCard {
                id: virtual_id.clone(),
                object: "model",
                created: engine.model_card.created,
                owned_by: "laiath-virtual",
            },
            state.max_ctx,
        ));
    }

    Json(serde_json::json!({ "object": "list", "data": cards })).into_response()
}

/// A model card plus the vLLM-style `max_model_len` (the server's `--max-ctx`).
fn card_json(card: &ModelCard, max_ctx: usize) -> serde_json::Value {
    let mut v = serde_json::to_value(card).unwrap_or_else(|_| serde_json::json!({}));
    if let Some(o) = v.as_object_mut() {
        o.insert("max_model_len".to_string(), serde_json::json!(max_ctx));
    }
    v
}

/// The physical model card: `card_json` plus `capabilities.decisions` (true only when the
/// decision gate loaded), `decision_multi_question` and `decision_model_revision` (null until the digest is warm) and `decision_mode` (`instant`/`autothink`, null without a decisions model). The single place that builds the physical card.
fn physical_card_json(state: &AppState, card: &ModelCard) -> serde_json::Value {
    let mut v = card_json(card, state.max_ctx);
    if let Some(o) = v.as_object_mut() {
        use crate::decisions::config::{batching_enabled, kv_plain_bf16, radix_enabled, shares_state, DecisionMode, DecisionsGate};
        let ready = matches!(*state.decisions, DecisionsGate::Ready(_));
        let (mode, revision) = match &*state.decisions {
            DecisionsGate::Ready(m) => (m.mode, m.identity_if_ready()),
            DecisionsGate::Unavailable(_) => (DecisionMode::Instant, None),
        };
        // The same source `x_coalesce_check.mode` is validated against (`DecisionMode::name`).
        let decision_mode = match &*state.decisions {
            DecisionsGate::Ready(m) => Some(m.mode.name()),
            DecisionsGate::Unavailable(_) => None,
        };
        o.insert("capabilities".to_string(), serde_json::json!({
            "decisions": ready,
            "decision_cache": ready && crate::decisions::cache::limits().enabled,
            "decision_multi_question": {
                "supported": ready,
                "max_questions": crate::decisions::schema::MAX_QUESTIONS,
                "atomic": true,
                // The optional `x_coalesce_check` keys this build validates (sorted); empty when decisions are not served.
                "check_fields": if ready { vec!["state_digest", "tenant"] } else { Vec::new() },
                "shares_state": shares_state(ready, mode, batching_enabled(), radix_enabled(), kv_plain_bf16()),
            },
            "decision_model_revision": revision,
            "decision_mode": decision_mode,
        }));
    }
    v
}

/// `GET /version` -- vLLM-compatible `{"version": ...}` (clients gate features on it; see `VLLM_API_COMPAT`).
/// vLLM release whose `/v1/completions` surface this server implements for engine clients such as
/// the upstream decision package: streamed completions with usage statistics, `allowed_token_ids`, legacy `logprobs`,
/// `seed`, and radix prefix reuse of raw prompts. Clients gate features on `version`; LAIATH's own
/// release is reported as `laiath_version`.
const VLLM_API_COMPAT: &str = "0.31.0";

/// What the loaded engine library reports about its diagnostics feature.
pub(crate) enum EngineDiag {
    /// No engine library is loaded (in-process routers, tests).
    NotLoaded,
    /// The `engine_diagnostics_enabled` verb answered.
    Reported(bool),
    /// The verb failed (a caught panic included).
    Error,
}

/// `(diagnostics, diagnostics_engine)` for `/version`. An engine verb error fails closed:
/// it never yields the api value, so it cannot mask a mismatch.
pub(crate) fn diagnostics_report(api: bool, engine: EngineDiag) -> (bool, Option<bool>) {
    match engine {
        EngineDiag::NotLoaded => (api, None),
        EngineDiag::Reported(b) => (api && b, Some(b)),
        EngineDiag::Error => (false, None),
    }
}

pub async fn version(State(state): State<AppState>) -> Response {
    let engine = match state.engine_root {
        None => EngineDiag::NotLoaded,
        Some(root) => match root.engine_diagnostics_enabled()() {
            abi_stable::std_types::RResult::ROk(b) => EngineDiag::Reported(b),
            abi_stable::std_types::RResult::RErr(_) => EngineDiag::Error,
        },
    };
    let (diagnostics, diagnostics_engine) = diagnostics_report(laiath_diag::ENABLED, engine);
    Json(serde_json::json!({
        "version": VLLM_API_COMPAT,
        "engine": "laiath",
        "laiath_version": env!("CARGO_PKG_VERSION"),
        "diagnostics": diagnostics,
        "diagnostics_api": laiath_diag::ENABLED,
        "diagnostics_engine": diagnostics_engine,
    }))
    .into_response()
}

/// `GET /v1/models/:model_id` — retrieve a single model card.
/// Returns 404 if the model ID is not the physical model or a virtual profile.
pub async fn retrieve_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
) -> Response {
    let Some(engine) = state.engine() else {
        return ApiError::not_ready().into_response();
    };

    // Check physical model
    if engine.model_card.id == model_id {
        return Json(physical_card_json(&state, &engine.model_card)).into_response();
    }

    // Check virtual profiles
    if state.virtual_profiles.contains_key(&model_id) {
        return Json(ModelCard {
            id: model_id,
            object: "model",
            created: engine.model_card.created,
            owned_by: "laiath-virtual",
        })
        .into_response();
    }

    // Check aliases
    if state.model_aliases.values().any(|v| v == &model_id)
        || state.model_aliases.contains_key(&model_id)
    {
        return Json(ModelCard {
            id: model_id,
            object: "model",
            created: engine.model_card.created,
            owned_by: "laiath",
        })
        .into_response();
    }

    ApiError::model_not_found(&model_id).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::config::{test_support::ready_gate, DecisionsGate};

    fn card() -> ModelCard {
        ModelCard { id: "m".to_string(), object: "model", created: 0, owned_by: "laiath" }
    }

    fn state_with(gate: DecisionsGate) -> AppState {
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
            decisions: Arc::new(gate),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/version",
        judgment="deterministic-assert",
    )]
    #[test]
    fn diagnostics_report_table() {
        let cases: [(bool, fn() -> EngineDiag, bool, Option<bool>); 8] = [
            (true, || EngineDiag::Reported(true), true, Some(true)),
            (true, || EngineDiag::Reported(false), false, Some(false)),
            (false, || EngineDiag::Reported(true), false, Some(true)),
            (false, || EngineDiag::Reported(false), false, Some(false)),
            (true, || EngineDiag::NotLoaded, true, None),
            (false, || EngineDiag::NotLoaded, false, None),
            (true, || EngineDiag::Error, false, None),
            (false, || EngineDiag::Error, false, None),
        ];
        for (api, eng, want, want_engine) in cases {
            assert_eq!(diagnostics_report(api, eng()), (want, want_engine), "api={api}");
        }
        println!("DIAGNOSTICS_REPORT 8 rows, error fails closed");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/models",
        judgment="deterministic-assert",
    )]
    #[test]
    fn models_card_decisions_capability() {
        let ready = physical_card_json(&state_with(ready_gate()), &card());
        assert_eq!(ready["capabilities"]["decisions"], serde_json::json!(true));
        assert_eq!(ready["capabilities"]["decision_cache"], serde_json::json!(true));
        let off = physical_card_json(&state_with(DecisionsGate::Unavailable("x".into())), &card());
        assert_eq!(off["capabilities"]["decisions"], serde_json::json!(false));
        assert_eq!(off["capabilities"]["decision_cache"], serde_json::json!(false));
        let virt = card_json(&card(), 4096);
        assert!(virt.get("capabilities").is_none());
        println!("MODELS_CARD_DECISIONS ready=true unavailable=false virtual=none");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/models",
        judgment="deterministic-assert",
    )]
    #[test]
    fn models_card_multi_question() {
        use crate::decisions::config::test_support::ready_autothink_gate;
        let ready = physical_card_json(&state_with(ready_gate()), &card());
        let mq = &ready["capabilities"]["decision_multi_question"];
        assert_eq!(mq["supported"], serde_json::json!(true));
        assert_eq!(mq["max_questions"], serde_json::json!(32));
        assert_eq!(mq["atomic"], serde_json::json!(true));
        assert_eq!(mq["check_fields"], serde_json::json!(["state_digest", "tenant"]));
        let want = if crate::decisions::config::batching_enabled() && crate::decisions::config::kv_plain_bf16() { "batched_forward" } else { "none" };
        assert_eq!(mq["shares_state"], serde_json::json!(want));
        // the digest is never computed by the card: null until warmed, the digest after
        assert!(ready["capabilities"]["decision_model_revision"].is_null());
        assert_eq!(ready["capabilities"]["decision_mode"], serde_json::json!("instant"));
        let gate = ready_gate();
        let DecisionsGate::Ready(m) = &gate else { panic!("ready gate") };
        let id = m.identity().expect("identity").to_string();
        let warm = physical_card_json(&state_with(gate), &card());
        assert_eq!(warm["capabilities"]["decision_model_revision"], serde_json::json!(id));
        let auto = physical_card_json(&state_with(ready_autothink_gate(None)), &card());
        let want = if crate::decisions::config::radix_enabled() { "prefix_cache" } else { "none" };
        assert_eq!(auto["capabilities"]["decision_multi_question"]["shares_state"], serde_json::json!(want));
        assert_eq!(auto["capabilities"]["decision_mode"], serde_json::json!("autothink"));
        let off = physical_card_json(&state_with(DecisionsGate::Unavailable("x".into())), &card());
        assert!(off["capabilities"]["decision_mode"].is_null());
        assert_eq!(off["capabilities"]["decision_multi_question"]["supported"], serde_json::json!(false));
        assert_eq!(off["capabilities"]["decision_multi_question"]["shares_state"], serde_json::json!("none"));
        assert_eq!(off["capabilities"]["decision_multi_question"]["check_fields"], serde_json::json!([]));
        assert!(off["capabilities"]["decision_model_revision"].is_null());
        println!("MODELS_CARD_MULTI_QUESTION supported max=32 atomic shares_state revision");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/models",
        judgment="deterministic-assert",
    )]
    #[test]
    fn models_card_autothink_shares_state() {
        use crate::decisions::config::test_support::ready_autothink_gate;
        use crate::decisions::config::{radix_enabled, shares_state};
        let card_json = physical_card_json(&state_with(ready_autothink_gate(None)), &card());
        let mq = &card_json["capabilities"]["decision_multi_question"];
        let want = if radix_enabled() { "prefix_cache" } else { "none" };
        assert_eq!(mq["shares_state"], serde_json::json!(want));
        assert_eq!(mq["max_questions"], serde_json::json!(crate::decisions::schema::MAX_QUESTIONS));
        // independent of the batching switch (the State is shared through radix either way)
        for batching in [true, false] {
            assert_eq!(shares_state(true, crate::decisions::config::DecisionMode::AutoThink, batching, true, true), "prefix_cache");
        }
        println!("MODELS_CARD_AUTOTHINK_SHARES_STATE {want}");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// `retrieve_model` before the engine slot is filled answers 503 (not_ready); the
    /// physical / virtual / alias branches need an `EngineHandles` (live engine) and are residue.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/models",
        judgment="deterministic-assert",
    )]
    #[tokio::test]
    async fn wp24b1_retrieve_model_not_ready_503() {
        use std::sync::{atomic::AtomicBool, Arc, OnceLock};
        let state = AppState {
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
        };
        let resp = retrieve_model(State(state), Path("any".to_string())).await;
        assert_eq!(resp.status().as_u16(), ApiError::not_ready().status_code());
        assert_eq!(resp.status().as_u16(), 503);
    }
}
