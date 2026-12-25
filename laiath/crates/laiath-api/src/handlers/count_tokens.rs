// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `POST /v1/messages/count_tokens` — Anthropic token counting endpoint.
//!
//! Returns the number of input tokens a Messages request would consume
//! without running inference. Required by the agent framework sidecar surface probing (§12.6.3 A-4).
//!
//! Implementation note: the engine ABI does not currently expose a standalone
//! tokenize function. We approximate using the chat-template rendered prompt
//! length and the model's average bytes-per-token ratio. This is sufficient
//! for the sidecar probe (which only needs a 200 vs 404 signal) and gives
//! a reasonable estimate for budgeting. A future ABI extension
//! (`engine_tokenize_count`) will replace this with exact counts.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::state::AppState;

#[derive(Deserialize)]
pub struct CountTokensRequest {
    pub model: String,
    pub messages: Vec<serde_json::Value>,
    #[serde(default)]
    pub system: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<serde_json::Value>,
}

#[derive(Serialize)]
pub struct CountTokensResponse {
    pub input_tokens: u32,
}

/// Approximate token count from text length.
/// Qwen/Llama BPE tokenizers average ~3.5 bytes per token for English,
/// ~2.0 for CJK. We use 3.2 as a conservative middle ground.
fn approximate_token_count(text: &str) -> u32 {
    let bytes = text.len() as f64;
    (bytes / 3.2).ceil() as u32
}

pub async fn count_tokens(
    State(state): State<AppState>,
    Json(req): Json<CountTokensRequest>,
) -> Response {
    // Validate model exists
    if state.resolve_model_unified(&req.model).is_none() {
        return (
            axum::http::StatusCode::NOT_FOUND,
            Json(serde_json::json!({
                "type": "error",
                "error": {
                    "type": "not_found_error",
                    "message": format!("model `{}` not found", req.model)
                }
            })),
        )
            .into_response();
    }

    // Build approximate text from messages
    let mut total_text = String::new();

    if let Some(sys) = &req.system {
        match sys {
            serde_json::Value::String(s) => total_text.push_str(s),
            serde_json::Value::Array(arr) => {
                for block in arr {
                    if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                        total_text.push_str(t);
                    }
                }
            }
            _ => {}
        }
    }

    for msg in &req.messages {
        if let Some(content) = msg.get("content") {
            match content {
                serde_json::Value::String(s) => total_text.push_str(s),
                serde_json::Value::Array(arr) => {
                    for block in arr {
                        if let Some(t) = block.get("text").and_then(|v| v.as_str()) {
                            total_text.push_str(t);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(tools) = &req.tools {
        total_text.push_str(&tools.to_string());
    }

    // Add overhead for chat template markers (~20 tokens for role tags etc.)
    let content_tokens = approximate_token_count(&total_text);
    let overhead = 4 * req.messages.len() as u32 + 3; // role markers + BOS/EOS
    let input_tokens = content_tokens + overhead;

    Json(CountTokensResponse { input_tokens }).into_response()
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    fn wp24b1_state(alias: Option<(&str, &str)>) -> AppState {
        use std::sync::{atomic::AtomicBool, Arc, OnceLock};
        let mut aliases = std::collections::HashMap::new();
        if let Some((k, v)) = alias {
            aliases.insert(k.to_string(), v.to_string());
        }
        AppState {
            engine: Arc::new(OnceLock::new()),
            ready: Arc::new(AtomicBool::new(false)),
            request_log: None,
            default_max_tokens: 256,
            max_ctx: 4096,
            default_system: Arc::new(String::new()),
            model_aliases: Arc::new(aliases),
            virtual_profiles: Arc::new(Default::default()),
            metrics: Arc::new(crate::metrics::ServerMetrics::new(None)),
            engine_root: None,
            shutdown: Arc::new(tokio::sync::Notify::new()),
            response_store: Arc::new(crate::protocol::responses::store::ResponseStore::new()),
            decisions: Arc::new(crate::decisions::config::DecisionsGate::Unavailable("x".into())),
            model_roots: Arc::from(Vec::<std::path::PathBuf>::new()),
        }
    }

    async fn wp24b1_call(state: AppState, body: serde_json::Value) -> (u16, serde_json::Value) {
        let req: CountTokensRequest = serde_json::from_value(body).unwrap();
        let resp = count_tokens(State(state), Json(req)).await;
        let status = resp.status().as_u16();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[test]
    fn wp24b1_approximate_token_count_ceil() {
        assert_eq!(approximate_token_count(""), 0);
        assert_eq!(approximate_token_count("a"), 1);
        assert_eq!(approximate_token_count("abcdefg"), 3); // ceil(7 / 3.2)
    }

    #[tokio::test]
    async fn wp24b1_count_tokens_unknown_model_404() {
        let (status, v) = wp24b1_call(wp24b1_state(None), serde_json::json!({"model": "nope", "messages": []})).await;
        assert_eq!(status, 404);
        assert_eq!(v["error"]["type"], "not_found_error");
        assert_eq!(v["error"]["message"], "model `nope` not found");
    }

    #[tokio::test]
    async fn wp24b1_count_tokens_string_and_block_content() {
        // text = "abc"(system) + "defg" + "hij" (array block; block without text skipped) = 10 bytes -> 4 tokens; 3 messages -> 15 overhead
        let body = serde_json::json!({
            "model": "a",
            "system": "abc",
            "messages": [
                {"role": "user", "content": "defg"},
                {"role": "user", "content": [{"text": "hij"}, {"type": "image"}]},
                {"role": "user", "content": 5},
            ],
        });
        let (status, v) = wp24b1_call(wp24b1_state(Some(("a", "m"))), body).await;
        assert_eq!(status, 200);
        assert_eq!(v["input_tokens"], 19);
    }

    #[tokio::test]
    async fn wp24b1_count_tokens_system_array_tools_and_other_system() {
        let st = wp24b1_state(Some(("a", "m")));
        // system array text "ab" (block without text skipped) -> 1 token + 3 overhead (0 messages)
        let (_, v) = wp24b1_call(st.clone(), serde_json::json!({"model": "a", "messages": [], "system": [{"text": "ab"}, {"x": 1}]})).await;
        assert_eq!(v["input_tokens"], 4);
        // tools serialise to "[]" (2 bytes) -> 1 token + 3
        let (_, v) = wp24b1_call(st.clone(), serde_json::json!({"model": "a", "messages": [], "tools": []})).await;
        assert_eq!(v["input_tokens"], 4);
        // non-string/array system and message without content add no text
        let (_, v) = wp24b1_call(st, serde_json::json!({"model": "a", "messages": [{"role": "user"}], "system": 5})).await;
        assert_eq!(v["input_tokens"], 7);
    }
}
