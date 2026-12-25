// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Engine input contract — the boundary between API surfaces and the
//! engine thread (Plan v3, R2; Policy P3).
//!
//! Each surface (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`,
//! and — once landed — OpenVINO GenAI / `LLMPipeline`) translates its own
//! incoming request into this neutral `EngineRequest` before submitting a
//! `ChatJob`.  The engine reads only this type; surface-specific fields
//! (`seed`, `user`, `n`, `logprobs`) that have no engine
//! interpretation are dropped at the conversion boundary rather than
//! carried opaquely.  `logit_bias` is the one exception: only its presence
//! (a non-empty object) is forwarded as extras `engine.logit_bias`.
//!
//! # MOVE TO laiath-protocol when GenAI adapter lands
//!
//! Today this lives in `laiath-api` because it is the only consumer.
//! When the GenAI adapter (a sibling top-level surface) is added, lift
//! this module to a new `laiath-protocol` crate so both surfaces depend
//! on it without `laiath-api` becoming a transitive dep of the GenAI
//! crate.  See `docs/harness/genai-compat-assessment.md` §4 + plan.md PR-2a.
//!
//! # Field policy (Policy P7)
//!
//! Field-carrying ≠ field-honoring. Some fields are *carried* through
//! `EngineRequest` for forward compatibility but the engine does not
//! act on them yet:
//!
//! - `presence_penalty`, `frequency_penalty` — wired through; engine
//!   ignores until PR-2b lands the penalty application.
//! - `stop` — carried; engine-honoring (streaming-text-match) is Phase 2
//!   per Policy P2.

use crate::protocol::openai::schema::{
    ChatCompletionRequest, Message, ResponseFormat, Thinking, Tool, ToolChoice,
};

/// Neutral engine input. Built by every API surface before a `ChatJob`
/// is constructed.
///
/// This is intentionally a *struct* (not an enum) — every surface produces
/// the same shape. Pre-tokenized prompts are carried as
/// `prompt_ids: Option<Vec<u32>>` (only `/v1/completions` token-array sets it,
/// with empty `messages`); the engine picks whichever is `Some`.
#[derive(Debug, Clone)]
pub struct EngineRequest {
    /// Resolved physical model id (post alias / virtual-profile lookup).
    pub model: String,
    /// Chat history. Roles must be `system` / `user` / `assistant` /
    /// `tool`. Validation lives at the API surface (Anthropic enforces
    /// strict alternation, OpenAI is lax).
    pub messages: Vec<Message>,
    /// Streaming requested. Engine doesn't itself stream — token events
    /// are always sent on `tok_tx` — but the surface uses this to decide
    /// SSE vs JSON response shape.
    pub stream: bool,
    /// Hard upper bound on completion tokens. None → engine default.
    pub max_tokens: Option<usize>,
    /// Sampling temperature. None → surface default selected by
    /// `pick_sampling()` based on `thinking`.
    pub temperature: Option<f32>,
    /// Top-p / nucleus cutoff. None → surface default.
    pub top_p: Option<f32>,
    /// Top-k truncation. None → surface default.
    pub top_k: Option<usize>,
    /// Reasoning / chain-of-thought control (LAIATH extension —
    /// `Thinking::Off` / `On` / `Budget`).
    pub thinking: Option<Thinking>,
    /// Function/tool definitions injected into the chat template.
    pub tools: Option<Vec<Tool>>,
    /// Tool-selection strategy (`none|auto|required|function`).
    pub tool_choice: Option<ToolChoice>,
    /// Whether parallel tool calls are permitted under a constrained
    /// (required / named) `tool_choice`. Defaults are surface-specific.
    pub parallel_tool_calls: Option<bool>,
    /// JSON schema / object output enforcement.
    pub response_format: Option<ResponseFormat>,
    /// Presence penalty (carried; engine honoring lands in PR-2b).
    pub presence_penalty: Option<f32>,
    /// Frequency penalty (carried; engine honoring lands in PR-2b).
    pub frequency_penalty: Option<f32>,
    /// Stop strings (carried; engine honoring deferred to Phase 2 per
    /// Policy P2 — needs `Utf8Flusher` extension).
    pub stop: Option<serde_json::Value>,
    /// OpenAI `logprobs` — return per-token log-probabilities (#512).
    pub logprobs: Option<bool>,
    /// OpenAI `top_logprobs` (0..=20) — number of top alternatives per token.
    /// Requires `logprobs == Some(true)` (validated at the surface).
    pub top_logprobs: Option<u8>,
    /// LAIATH extension — opaque per-request engine knobs forwarded
    /// onto `REngineRequest::extras`. Today's keys are
    /// `engine.disable_mtp` and `engine.disable_radix`; the engine reads
    /// them via `state::extras_get_flag`. The surface neither validates
    /// nor interprets the namespace beyond preventing collision with
    /// `grammar.*` (see `engine::merge_request_extras`).
    pub extras: Option<std::collections::HashMap<String, String>>,
    /// Pre-tokenized prompt (OpenAI token-array `prompt`). Forwarded as the
    /// Json KV `engine.prompt_ids`; `messages` is empty when this is `Some`.
    pub prompt_ids: Option<Vec<u32>>,
    /// Scheduling priority 0 (high), 1 (normal), 2 (low); validated upstream.
    pub priority: u8,
}

impl EngineRequest {
    /// Normalize `stop` into a flat list of non-empty stop strings.
    /// OpenAI's `stop` may be a single string or an array of strings;
    /// Anthropic's `stop_sequences` is forwarded as a JSON array directly
    /// (see `anthropic::schema::translate_messages_request`). Any other
    /// JSON shape (number, object, null) yields an empty list rather than
    /// erroring — malformed `stop` is simply treated as "no stop strings"
    /// at this boundary.
    pub fn stop_sequences(&self) -> Vec<String> {
        match &self.stop {
            Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
            Some(serde_json::Value::Array(arr)) => arr
                .iter()
                .filter_map(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect(),
            _ => Vec::new(),
        }
    }
}

impl From<ChatCompletionRequest> for EngineRequest {
    fn from(req: ChatCompletionRequest) -> Self {
        // Drop surface-specific fields the engine does not interpret:
        //   - `n`, `seed`, `user`, `logit_bias`
        //   - `stream_options` (the surface owns SSE framing)
        // `logprobs` / `top_logprobs` are now carried (#512).
        // Advisory prompt-offset hint -> one extras KV; malformed is ignored.
        // Chat message index is the request index after the handler's
        // virtual-profile system insert (`inject_profile_system`); no other
        // reorder happens between the handler and this conversion.
        let effort = req.effective_reasoning_effort().map(str::to_string);
        let mut extras = req.extras;
        if let Some(v) = req.prompt_offset_hint.as_ref() {
            match crate::protocol::prompt_hint_wire::parse_chat_hint(v) {
                Ok(h) => {
                    extras.get_or_insert_with(Default::default).insert(
                        crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY.to_string(),
                        crate::protocol::prompt_hint_wire::kv_value(&h),
                    );
                }
                Err(_) => crate::protocol::prompt_hint_wire::log_malformed(),
            }
        }
        // Prompt snapshot points (array form); the engine prefers it over the single hint.
        if let Some(v) = req.prompt_offset_hints.as_ref() {
            match crate::protocol::prompt_hint_wire::parse_chat_hints(v) {
                Ok(h) => {
                    extras.get_or_insert_with(Default::default).insert(
                        crate::protocol::prompt_hint_wire::HINTS_EXTRAS_KEY.to_string(),
                        crate::protocol::prompt_hint_wire::kv_value_list(&h),
                    );
                }
                Err(_) => crate::protocol::prompt_hint_wire::log_malformed(),
            }
        }
        if req.prompt_tail_snapshot.as_ref().and_then(serde_json::Value::as_bool) == Some(true) {
            extras.get_or_insert_with(Default::default).insert(
                crate::protocol::prompt_hint_wire::TIP_EXTRAS_KEY.to_string(),
                "1".to_string(),
            );
        }
        // C-ROUTE producer: a non-empty `logit_bias` object forwards only its
        // presence as `engine.logit_bias` (the engine routes such requests to
        // AR); the map itself stays uninterpreted.
        if req.logit_bias.as_ref().and_then(serde_json::Value::as_object).is_some_and(|o| !o.is_empty()) {
            extras
                .get_or_insert_with(Default::default)
                .insert("engine.logit_bias".to_string(), "true".to_string());
        }
        // `reasoning_effort` (top-level wins over kwargs) rides the extras map
        // as `engine.reasoning_effort`; a client extras copy of the key is
        // dropped so only the typed fields can set it.
        if let Some(m) = extras.as_mut() {
            m.remove("engine.reasoning_effort");
        }
        if let Some(e) = effort {
            extras
                .get_or_insert_with(Default::default)
                .insert("engine.reasoning_effort".to_string(), e);
        }
        EngineRequest {
            model: req.model,
            messages: req.messages,
            stream: req.stream.unwrap_or(false),
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            thinking: req.thinking,
            tools: req.tools,
            tool_choice: req.tool_choice,
            parallel_tool_calls: req.parallel_tool_calls,
            response_format: req.response_format,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            stop: req.stop,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            extras,
            prompt_ids: None,
            priority: req.priority.unwrap_or(crate::protocol::priority::DEFAULT_PRIORITY),
        }
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;
    use crate::protocol::openai::schema::{Thinking, ThinkingBudget};

    fn ccr_min() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: "m".into(),
            messages: vec![Message {
                role: "user".into(),
                content: Some("hi".into()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }],
            stream: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            chat_template_kwargs: None,
            reasoning_effort: None,
            stream_options: None,
            n: None,
            stop: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            user: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            response_format: None,
            extras: None,
            execution_plan: None,
            prompt_offset_hint: None,
            prompt_offset_hints: None,
            prompt_tail_snapshot: None,
            priority: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn priority_defaults_to_1_and_carries_level() {
        assert_eq!(EngineRequest::from(ccr_min()).priority, 1);
        let mut req = ccr_min();
        req.priority = Some(0);
        assert_eq!(EngineRequest::from(req).priority, 0);
        let mut req = ccr_min();
        req.priority = Some(2);
        assert_eq!(EngineRequest::from(req).priority, 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_tail_snapshot_reaches_extras() {
        use crate::protocol::prompt_hint_wire::{HINT_EXTRAS_KEY, TIP_EXTRAS_KEY};
        let mut req = ccr_min();
        req.prompt_tail_snapshot = Some(serde_json::json!(true));
        let m = EngineRequest::from(req).extras.unwrap();
        assert_eq!(m.get(TIP_EXTRAS_KEY).map(String::as_str), Some("1"));
        // with a hint -> both keys
        let mut req = ccr_min();
        req.prompt_tail_snapshot = Some(serde_json::json!(true));
        req.prompt_offset_hint = Some(serde_json::json!({"message_index": 0, "byte_offset": 4500}));
        let m = EngineRequest::from(req).extras.unwrap();
        assert_eq!(m.get(TIP_EXTRAS_KEY).map(String::as_str), Some("1"));
        assert_eq!(m.get(HINT_EXTRAS_KEY).map(String::as_str), Some("0:4500"));
        // false / non-bool -> no key
        for v in [
            serde_json::json!(false),
            serde_json::json!("true"),
            serde_json::json!(1),
            serde_json::Value::Null,
        ] {
            let mut req = ccr_min();
            req.prompt_tail_snapshot = Some(v);
            assert!(EngineRequest::from(req).extras.is_none());
        }
        // client extras copy of the key is stripped
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"extras":{{"{TIP_EXTRAS_KEY}":"1"}}}}"#
        );
        let parsed: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        assert!(EngineRequest::from(parsed).extras.is_none_or(|m| !m.contains_key(TIP_EXTRAS_KEY)));
        // a non-bool body value deserializes and gives no key
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"prompt_tail_snapshot":"yes"}"#;
        let parsed: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert!(EngineRequest::from(parsed).extras.is_none_or(|m| !m.contains_key(TIP_EXTRAS_KEY)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn logit_bias_sets_engine_flag() {
        let mut req = ccr_min();
        req.logit_bias = Some(serde_json::json!({"123": -100}));
        let m = EngineRequest::from(req).extras.unwrap();
        assert_eq!(m.get("engine.logit_bias").map(String::as_str), Some("true"));
        // absent, empty object and non-object -> no key
        for v in [None, Some(serde_json::json!({})), Some(serde_json::json!("x"))] {
            let mut req = ccr_min();
            req.logit_bias = v;
            assert!(EngineRequest::from(req).extras.is_none_or(|m| !m.contains_key("engine.logit_bias")));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_hints_array_reaches_extras() {
        use crate::protocol::prompt_hint_wire::{HINTS_EXTRAS_KEY, HINT_EXTRAS_KEY};
        let mut req = ccr_min();
        req.prompt_offset_hint = Some(serde_json::json!({"message_index": 0, "byte_offset": 4500}));
        req.prompt_offset_hints = Some(serde_json::json!([
            {"message_index": 0, "byte_offset": 4500},
            {"at": "end", "pin": "none"}
        ]));
        let m = EngineRequest::from(req).extras.unwrap();
        assert_eq!(m.get(HINTS_EXTRAS_KEY).map(String::as_str), Some("0:4500:hard;end:none"));
        assert_eq!(m.get(HINT_EXTRAS_KEY).map(String::as_str), Some("0:4500"));
        // malformed array -> no key
        let mut req = ccr_min();
        req.prompt_offset_hints = Some(serde_json::json!([{"at": "end", "pin": "soft"}]));
        assert!(EngineRequest::from(req).extras.is_none());
        // client extras copy of the key is stripped at deserialization
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"extras":{{"{HINTS_EXTRAS_KEY}":"end:none"}}}}"#
        );
        let parsed: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        assert!(EngineRequest::from(parsed).extras.is_none_or(|m| !m.contains_key(HINTS_EXTRAS_KEY)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_hint_reaches_extras() {
        use crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY;
        // valid -> KV
        let mut req = ccr_min();
        req.prompt_offset_hint = Some(serde_json::json!({"message_index": 0, "byte_offset": 4500}));
        let er = EngineRequest::from(req);
        assert_eq!(
            er.extras.as_ref().and_then(|m| m.get(HINT_EXTRAS_KEY)).map(String::as_str),
            Some("0:4500")
        );
        // existing extras are kept
        let mut req = ccr_min();
        req.extras = Some([("engine.disable_mtp".to_string(), "1".to_string())].into());
        req.prompt_offset_hint = Some(serde_json::json!({"message_index": 2, "byte_offset": 7}));
        let m = EngineRequest::from(req).extras.unwrap();
        assert_eq!(m.get("engine.disable_mtp").map(String::as_str), Some("1"));
        assert_eq!(m.get(HINT_EXTRAS_KEY).map(String::as_str), Some("2:7"));
        // client extras copy of the key is stripped at deserialization
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"extras":{{"{HINT_EXTRAS_KEY}":"9:9"}}}}"#
        );
        let parsed: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        assert!(EngineRequest::from(parsed).extras.is_none_or(|m| !m.contains_key(HINT_EXTRAS_KEY)));
        // malformed -> no KV, request still converts
        for bad in [
            serde_json::json!({"message_index": -1, "byte_offset": 4}),
            serde_json::json!("x"),
            serde_json::json!({"byte_offset": 4}),
        ] {
            let mut req = ccr_min();
            req.prompt_offset_hint = Some(bad);
            let er = EngineRequest::from(req);
            assert_eq!(er.model, "m");
            assert!(er.extras.is_none());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_minimal_request() {
        let er = EngineRequest::from(ccr_min());
        assert_eq!(er.model, "m");
        assert_eq!(er.messages.len(), 1);
        assert!(!er.stream, "stream defaults to false");
        assert!(er.max_tokens.is_none());
        assert!(er.thinking.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_carries_penalties() {
        let mut req = ccr_min();
        req.presence_penalty = Some(0.5);
        req.frequency_penalty = Some(0.25);
        let er = EngineRequest::from(req);
        assert_eq!(er.presence_penalty, Some(0.5));
        assert_eq!(er.frequency_penalty, Some(0.25));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_carries_stop() {
        let mut req = ccr_min();
        req.stop = Some(serde_json::json!(["END"]));
        let er = EngineRequest::from(req);
        assert_eq!(er.stop, Some(serde_json::json!(["END"])));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_carries_thinking_budget() {
        let mut req = ccr_min();
        req.thinking = Some(Thinking::Budget(ThinkingBudget::Tokens(512)));
        let er = EngineRequest::from(req);
        assert_eq!(
            er.thinking,
            Some(Thinking::Budget(ThinkingBudget::Tokens(512)))
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stop_sequences_normalizes_string() {
        let mut req = ccr_min();
        req.stop = Some(serde_json::json!("END"));
        let er = EngineRequest::from(req);
        assert_eq!(er.stop_sequences(), vec!["END".to_string()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stop_sequences_normalizes_array() {
        let mut req = ccr_min();
        req.stop = Some(serde_json::json!(["END", "STOP", ""]));
        let er = EngineRequest::from(req);
        // Empty-string entries are dropped (would match trivially, never
        // usable as a real stop condition).
        assert_eq!(er.stop_sequences(), vec!["END".to_string(), "STOP".to_string()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn stop_sequences_none_when_absent() {
        let er = EngineRequest::from(ccr_min());
        assert!(er.stop_sequences().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_drops_seed_user_n() {
        let mut req = ccr_min();
        req.seed = Some(42);
        req.user = Some("u".into());
        req.n = Some(2);
        // EngineRequest has no fields for these, so the test simply
        // verifies the conversion compiles without referencing them.
        let _er = EngineRequest::from(req);
    }
}
