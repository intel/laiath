// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level
// (profile config parsing) and have no workload coupling —
// `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! Virtual Model Profiles — expose multiple named model identities from a
//! single loaded physical model.
//!
//! Each virtual profile can pre-configure overrides for system prompt,
//! sampling parameters (temperature, top_p, top_k), thinking mode, and
//! max_tokens. The profiles are loaded from a JSON file at startup
//! (`--profiles-file`). When no file is supplied the map is empty and the
//! server behaves identically to the pre-virtual-model baseline.
//!
//! JSON schema (profiles.json):
//! ```json
//! {
//!   "laiath-coder": {
//!     "system": "You are a coding assistant.",
//!     "temperature": 0.3,
//!     "thinking": true
//!   },
//!   "laiath-creative": {
//!     "system": "You are a creative writer.",
//!     "temperature": 0.9,
//!     "top_p": 0.95,
//!     "max_tokens": 1024
//!   }
//! }
//! ```
//!
//! Override precedence (highest wins):
//!   Request-level  >  Virtual profile  >  Engine defaults

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::protocol::openai::schema::{ChatCompletionRequest, Thinking};

/// A single virtual model profile with optional overrides.
///
/// Every field is optional — absent fields inherit from the engine defaults
/// or the per-request values. JSON keys match the OpenAI / LAIATH request
/// fields for discoverability.
#[derive(Debug, Clone, Deserialize)]
pub struct VirtualProfile {
    /// Override the default system prompt.
    #[serde(default)]
    pub system: Option<String>,

    /// Default temperature (0.0 = argmax).
    #[serde(default)]
    pub temperature: Option<f32>,

    /// Default top-p (nucleus sampling threshold).
    #[serde(default)]
    pub top_p: Option<f32>,

    /// Default top-k.
    #[serde(default)]
    pub top_k: Option<usize>,

    /// Default thinking mode toggle.
    #[serde(default)]
    pub thinking: Option<bool>,

    /// Default max generation tokens.
    #[serde(default)]
    pub max_tokens: Option<usize>,
}

/// Load virtual model profiles from a JSON file.
///
/// The file must be a JSON object mapping virtual model IDs (strings) to
/// `VirtualProfile` objects. Returns an empty map on any IO or parse
/// error (logged via `tracing::warn`).
///
/// # Errors
///
/// Returns `Err` when the file cannot be read or parsed as valid JSON.
/// The caller decides whether to treat this as fatal or fall back to an
/// empty map.
pub fn load_virtual_profiles(
    path: &Path,
) -> Result<HashMap<String, VirtualProfile>, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read profiles file {}: {e}", path.display()))?;
    let profiles: HashMap<String, VirtualProfile> = serde_json::from_str(&contents)
        .map_err(|e| format!("failed to parse profiles file {}: {e}", path.display()))?;
    Ok(profiles)
}

/// Apply virtual profile overrides to a `ChatCompletionRequest`.
///
/// Only fills in fields that the request left unset (i.e., `None`).
/// Request-level values always win over profile defaults — this implements
/// the precedence: Request > Virtual Profile > Engine Defaults.
///
/// `default_system` is passed so the profile's system prompt can be
/// injected when neither the request nor the engine default has one.
/// The system prompt override is stored as the return value (not mutated
/// on the request itself, since `messages` is an opaque array at this
/// point — the caller inserts it into the chat template).
///
/// Returns the effective system prompt if the profile specifies one and
/// the request has no system message.
pub fn apply_virtual_overrides(
    req: &mut ChatCompletionRequest,
    profile: &VirtualProfile,
) -> Option<String> {
    if req.temperature.is_none() {
        req.temperature = profile.temperature;
    }
    if req.top_p.is_none() {
        req.top_p = profile.top_p;
    }
    if req.top_k.is_none() {
        req.top_k = profile.top_k;
    }
    if req.thinking.is_none() {
        req.thinking = profile.thinking.map(|b| if b { Thinking::On } else { Thinking::Off });
    }
    if req.max_tokens.is_none() {
        req.max_tokens = profile.max_tokens;
    }

    // Return the profile's system prompt if the request doesn't already
    // contain one (caller decides how to inject).
    let has_system = req.messages.iter().any(|m| m.role == "system");
    if !has_system {
        return profile.system.clone();
    }
    None
}

/// Insert the profile's system prompt as message 0 and shift a well-formed
/// `prompt_offset_hint` message index by that one insert. A malformed hint is
/// left as is (`EngineRequest::from` logs and ignores it).
#[cfg_attr(not(feature = "sycl"), allow(dead_code))] // only the sycl-gated handlers call this
pub(crate) fn inject_profile_system(req: &mut ChatCompletionRequest, sys: String) {
    req.messages.insert(
        0,
        crate::protocol::openai::schema::Message {
            role: "system".to_string(),
            content: Some(sys),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
    );
    if let Some(v) = req.prompt_offset_hint.as_ref() {
        if let Ok(h) = crate::protocol::prompt_hint_wire::parse_chat_hint(v) {
            req.prompt_offset_hint = Some(serde_json::json!({
                "message_index": u64::from(h.msg_index) + 1,
                "byte_offset": h.byte_offset,
            }));
        }
    }
    if let Some(v) = req.prompt_offset_hints.as_ref() {
        if let Ok(h) = crate::protocol::prompt_hint_wire::parse_chat_hints(v) {
            match crate::protocol::prompt_hint_wire::shift_hints(&h, 1) {
                Some(shifted) => {
                    req.prompt_offset_hints = Some(crate::protocol::prompt_hint_wire::hints_json(&shifted));
                }
                None => {
                    req.prompt_offset_hints = None;
                    crate::protocol::prompt_hint_wire::log_malformed();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::openai::schema::{ChatCompletionRequest, Message};
    use std::io::Write;

    fn minimal_request(model: &str) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: model.to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                content: Some("hello".to_string()),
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
            priority: None,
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
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_hint_index_after_profile_system_insert() {
        use crate::engine_request::EngineRequest;
        use crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY;
        let hint = || Some(serde_json::json!({"message_index": 0, "byte_offset": 123}));
        let kv = |req: ChatCompletionRequest| {
            EngineRequest::from(req).extras.and_then(|m| m.get(HINT_EXTRAS_KEY).cloned())
        };
        // Profile with system + request without system: index shifts to 1.
        let mut req = minimal_request("m");
        req.prompt_offset_hint = hint();
        let sys = apply_virtual_overrides(&mut req, &sample_profile()).expect("profile system");
        inject_profile_system(&mut req, sys);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(kv(req).as_deref(), Some("1:123"));
        // Request with its own system: no insert, index stays 0.
        let mut req = request_with_system("m");
        req.prompt_offset_hint = hint();
        assert!(apply_virtual_overrides(&mut req, &sample_profile()).is_none());
        assert_eq!(kv(req).as_deref(), Some("0:123"));
        // No profile: index stays 0.
        let mut req = minimal_request("m");
        req.prompt_offset_hint = hint();
        assert_eq!(kv(req).as_deref(), Some("0:123"));
        // Malformed hint is left as is by the insert and still ignored by From.
        let mut req = minimal_request("m");
        req.prompt_offset_hint = Some(serde_json::json!("x"));
        inject_profile_system(&mut req, "S".to_string());
        assert_eq!(req.prompt_offset_hint, Some(serde_json::json!("x")));
        assert_eq!(kv(req), None);
    }

    fn request_with_system(model: &str) -> ChatCompletionRequest {
        let mut req = minimal_request(model);
        req.messages.insert(
            0,
            Message {
                role: "system".to_string(),
                content: Some("You are a robot.".to_string()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
        );
        req
    }

    fn request_with_explicit_values(model: &str) -> ChatCompletionRequest {
        let mut req = minimal_request(model);
        req.temperature = Some(0.1);
        req.top_p = Some(0.5);
        req.top_k = Some(10);
        req.thinking = Some(Thinking::Off);
        req.max_tokens = Some(32);
        req
    }

    fn sample_profile() -> VirtualProfile {
        VirtualProfile {
            system: Some("You are a coder.".to_string()),
            temperature: Some(0.3),
            top_p: Some(0.9),
            top_k: Some(30),
            thinking: Some(true),
            max_tokens: Some(512),
        }
    }

    fn empty_profile() -> VirtualProfile {
        VirtualProfile {
            system: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            max_tokens: None,
        }
    }

    // --- Profile loading tests ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_valid_profiles_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        let mut f = std::fs::File::create(&path).unwrap();
        write!(
            f,
            r#"{{
                "laiath-coder": {{"system": "Code!", "temperature": 0.2}},
                "laiath-creative": {{"top_p": 0.95, "max_tokens": 1024}}
            }}"#
        )
        .unwrap();

        let profiles = load_virtual_profiles(&path).unwrap();
        assert_eq!(profiles.len(), 2);
        assert!(profiles.contains_key("laiath-coder"));
        assert!(profiles.contains_key("laiath-creative"));
        assert_eq!(
            profiles["laiath-coder"].system.as_deref(),
            Some("Code!")
        );
        assert_eq!(profiles["laiath-coder"].temperature, Some(0.2));
        assert_eq!(profiles["laiath-creative"].top_p, Some(0.95));
        assert_eq!(profiles["laiath-creative"].max_tokens, Some(1024));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_empty_profiles_json() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.json");
        std::fs::write(&path, "{}").unwrap();
        let profiles = load_virtual_profiles(&path).unwrap();
        assert!(profiles.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_nonexistent_file_returns_error() {
        let result = load_virtual_profiles(Path::new("/nonexistent/path/profiles.json"));
        assert!(result.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_invalid_json_returns_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bad.json");
        std::fs::write(&path, "not json at all").unwrap();
        let result = load_virtual_profiles(&path);
        assert!(result.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_profile_with_all_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full.json");
        std::fs::write(
            &path,
            r#"{"full": {
                "system": "sys",
                "temperature": 0.5,
                "top_p": 0.8,
                "top_k": 15,
                "thinking": true,
                "max_tokens": 256
            }}"#,
        )
        .unwrap();

        let profiles = load_virtual_profiles(&path).unwrap();
        let p = &profiles["full"];
        assert_eq!(p.system.as_deref(), Some("sys"));
        assert_eq!(p.temperature, Some(0.5));
        assert_eq!(p.top_p, Some(0.8));
        assert_eq!(p.top_k, Some(15));
        assert_eq!(p.thinking, Some(true));
        assert_eq!(p.max_tokens, Some(256));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn load_profile_with_no_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sparse.json");
        std::fs::write(&path, r#"{"minimal": {}}"#).unwrap();

        let profiles = load_virtual_profiles(&path).unwrap();
        let p = &profiles["minimal"];
        assert!(p.system.is_none());
        assert!(p.temperature.is_none());
        assert!(p.top_p.is_none());
        assert!(p.top_k.is_none());
        assert!(p.thinking.is_none());
        assert!(p.max_tokens.is_none());
    }

    // --- Override application tests ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_overrides_fills_unset_fields() {
        let mut req = minimal_request("test");
        let profile = sample_profile();
        let sys = apply_virtual_overrides(&mut req, &profile);

        assert_eq!(req.temperature, Some(0.3));
        assert_eq!(req.top_p, Some(0.9));
        assert_eq!(req.top_k, Some(30));
        assert_eq!(req.thinking, Some(Thinking::On));
        assert_eq!(req.max_tokens, Some(512));
        assert_eq!(sys.as_deref(), Some("You are a coder."));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_overrides_respects_request_level_precedence() {
        let mut req = request_with_explicit_values("test");
        let profile = sample_profile();
        let _sys = apply_virtual_overrides(&mut req, &profile);

        // Request-level values must win.
        assert_eq!(req.temperature, Some(0.1));
        assert_eq!(req.top_p, Some(0.5));
        assert_eq!(req.top_k, Some(10));
        assert_eq!(req.thinking, Some(Thinking::Off));
        assert_eq!(req.max_tokens, Some(32));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_overrides_no_system_when_request_has_system() {
        let mut req = request_with_system("test");
        let profile = sample_profile();
        let sys = apply_virtual_overrides(&mut req, &profile);
        // Request already has a system message, so profile system is NOT applied.
        assert!(sys.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_overrides_returns_none_for_empty_profile() {
        let mut req = minimal_request("test");
        let profile = empty_profile();
        let sys = apply_virtual_overrides(&mut req, &profile);

        assert!(req.temperature.is_none());
        assert!(req.top_p.is_none());
        assert!(req.top_k.is_none());
        assert!(req.thinking.is_none());
        assert!(req.max_tokens.is_none());
        assert!(sys.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn apply_overrides_partial_profile() {
        let mut req = minimal_request("test");
        let profile = VirtualProfile {
            system: None,
            temperature: Some(0.7),
            top_p: None,
            top_k: None,
            thinking: None,
            max_tokens: Some(100),
        };
        let sys = apply_virtual_overrides(&mut req, &profile);

        assert_eq!(req.temperature, Some(0.7));
        assert!(req.top_p.is_none());
        assert_eq!(req.max_tokens, Some(100));
        assert!(sys.is_none());
    }

    // --- Validation tests ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn profile_name_with_special_chars_loads_fine() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("special.json");
        std::fs::write(
            &path,
            r#"{"my-model/v2.1": {"temperature": 0.5}}"#,
        )
        .unwrap();

        let profiles = load_virtual_profiles(&path).unwrap();
        assert!(profiles.contains_key("my-model/v2.1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multiple_profiles_independent_configs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.json");
        std::fs::write(
            &path,
            r#"{
                "a": {"temperature": 0.1},
                "b": {"temperature": 0.9, "thinking": true}
            }"#,
        )
        .unwrap();

        let profiles = load_virtual_profiles(&path).unwrap();
        assert_eq!(profiles["a"].temperature, Some(0.1));
        assert!(profiles["a"].thinking.is_none());
        assert_eq!(profiles["b"].temperature, Some(0.9));
        assert_eq!(profiles["b"].thinking, Some(true));
    }
}
