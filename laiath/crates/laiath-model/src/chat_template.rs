// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Survivor chat-template helpers (#1402 D1).
//!
//! Historically this module held a hand-rolled `ChatTemplate` enum that
//! reimplemented each supported model's Jinja chat format directly in Rust
//! (`ChatMl`/`ChatMlToolCall`/`Gemma4`), used as the primary renderer and
//! later as a fallback once minijinja (`jinja_render.rs`) took over. #1402
//! retires that enum entirely -- minijinja is now the SOLE renderer (see
//! `Tokenizer::apply_chat_template_with_tools_checked`).
//!
//! What's left here are small pure-Rust helpers that are consumed DIRECTLY
//! by `laiath-engine/src/state.rs` (`build_chat_messages`,
//! `strip_reasoning_from_historical_messages`) to reconstruct/flatten
//! historical assistant turns -- NOT via the deleted `ChatTemplate` enum.
//! They have no minijinja equivalent (they operate on already-decoded
//! response text, not template rendering) and must survive independently.

/// Format one `(key, value)` argument pair as a single
/// `<parameter=K>\nV\n</parameter>\n` block. Used by
/// `render_tool_call_arguments_text` so the value formatting rule (raw
/// string vs `serde_json::to_string`) can't drift between historical-flatten
/// call sites.
fn format_tool_call_argument(k: &str, v: &serde_json::Value, scalars_use_string: bool) -> String {
    let v_text = match v {
        serde_json::Value::String(s) => s.clone(),
        // The template renders mappings/sequences with `| tojson` either way.
        serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
            crate::jinja_render::to_json_py_spaced_value(v)
        }
        other if scalars_use_string => crate::jinja_render::string_py_value(other),
        other => crate::jinja_render::to_json_py_spaced_value(other),
    };
    format!("<parameter={k}>\n{v_text}\n</parameter>\n")
}

/// Full-text (non-tokenized) rendering of a tool call's arguments JSON into
/// `<parameter=K>\nV\n</parameter>\n` blocks -- used by `state.rs`'s
/// historical-message flattening, which re-encodes the whole assistant turn
/// through the (minijinja) chat template later.
pub fn render_tool_call_arguments_text(arguments_json: &str, scalars_use_string: bool) -> String {
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(arguments_json) else {
        return String::new();
    };
    let Some(map) = parsed.as_object() else {
        return String::new();
    };
    let mut out = String::new();
    for (k, v) in map.iter() {
        out.push_str(&format_tool_call_argument(k, v, scalars_use_string));
    }
    out
}

/// Reverse-scan messages to find the index of the last `user` turn whose
/// trimmed content is NOT wrapped in `<tool_response>...</tool_response>`.
/// Mirrors the reference Jinja's `ns.last_query_index` bookkeeping; consumed
/// by `state.rs::build_chat_messages` to decide whether a historical
/// assistant turn's reasoning should be re-wrapped in `<think>...</think>`.
pub fn compute_last_query_index(messages: &[crate::tokenizer::ChatMessage]) -> usize {
    if messages.is_empty() {
        return 0;
    }
    let mut last_query_index = messages.len() - 1;
    for (i, msg) in messages.iter().enumerate().rev() {
        // Mirrors the reference Jinja's reverse scan: only `role == "user"`
        // can terminate the window. `role == "tool"` (and any other role) is
        // skipped over, same as the Jinja `{%- if ns.multi_step_tool and
        // message.role == "user" %}` guard -- it never special-cases "tool".
        if msg.role == "user" {
            let c = msg.content.trim();
            let is_tool_response = c.starts_with("<tool_response>") && c.ends_with("</tool_response>");
            if !is_tool_response {
                last_query_index = i;
                break;
            }
        }
    }
    last_query_index
}

/// Qwen's in-band reasoning extraction. Splits `content` into
/// `(reasoning, main_content)` at the last `</think>` marker.
pub fn split_think(content: &str) -> (String, String) {
    if !content.contains("</think>") {
        return (String::new(), content.to_string());
    }
    let mut parts: Vec<&str> = content.split("</think>").collect();
    let last = parts.pop().expect("split yields >= 1 piece");
    let prefix = parts.join("</think>");
    let reasoning_raw = prefix.trim_end_matches('\n');
    let reasoning = reasoning_raw
        .rsplit("<think>")
        .next()
        .unwrap_or("")
        .trim_start_matches('\n')
        .to_string();
    let main = last.trim_start_matches('\n').to_string();
    (reasoning, main)
}

#[cfg(test)]
mod tests {
    use super::compute_last_query_index;
    use crate::tokenizer::{ChatMessage, ToolCallPayload};

    fn tool_call(name: &str) -> ToolCallPayload {
        ToolCallPayload {
            id: "call_1".into(),
            kind: "function".into(),
            function_name: name.into(),
            function_arguments: "{}".into(),
        }
    }

    /// Regression for the bug where a trailing `role: "tool"` message was
    /// incorrectly treated as terminating the "last query" window (like a
    /// non-tool-response `user` message would). The reference Jinja only
    /// ever checks `role == "user"` when computing this index -- `"tool"`
    /// messages must be skipped over, same as `"assistant"`.
    #[test]
    fn tool_terminated_history_does_not_shift_last_query_index() {
        let messages = vec![
            ChatMessage::user("start the engine"),                    // 0 <- real last query
            ChatMessage::assistant_with_tool_calls("", vec![tool_call("startEngine")]), // 1
            ChatMessage::tool("call_1", "error: doors must be locked"), // 2 <- trailing tool msg
        ];
        // The last non-tool-response "user" message is index 0, NOT the
        // trailing "tool" message at index 2.
        assert_eq!(compute_last_query_index(&messages), 0);
    }

    #[test]
    fn tool_response_wrapped_user_message_is_skipped() {
        let messages = vec![
            ChatMessage::user("real question"),                        // 0 <- real last query
            ChatMessage::assistant_with_tool_calls("", vec![tool_call("f")]), // 1
            ChatMessage::user("<tool_response>\nok\n</tool_response>"), // 2 <- framework-injected, not a real query
        ];
        assert_eq!(compute_last_query_index(&messages), 0);
    }

    #[test]
    fn real_user_message_after_tool_history_wins() {
        let messages = vec![
            ChatMessage::user("first question"),                       // 0
            ChatMessage::assistant_with_tool_calls("", vec![tool_call("f")]), // 1
            ChatMessage::tool("call_1", "result"),                      // 2
            ChatMessage::assistant("done"),                             // 3
            ChatMessage::user("second, unrelated question"),            // 4 <- real last query
        ];
        assert_eq!(compute_last_query_index(&messages), 4);
    }

    const ARGS: &str = r#"{"s":"x","b":true,"f":false,"n":null,"i":5,"l":[1,true],"o":{"k":true}}"#;

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn tool_args_text_scalars_use_tojson_when_template_does() {
        // Qwen3.8-style template: non-string scalars go through `| tojson`.
        let t = super::render_tool_call_arguments_text(ARGS, false);
        assert!(t.contains("<parameter=b>\ntrue\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=n>\nnull\n</parameter>\n"), "{t}");
    }

    #[laiath_test_macros::laiath_test(
        wl = "ALL", suite = "Pre-Checkin,CI", tier = "T1", status = "active", needs_gpu = "no",
        model = "model-agnostic", feature = "none", exe = "none", api = "none",
        judgment = "deterministic-assert"
    )]
    #[test]
    fn tool_args_text_scalars_use_python_str_when_template_does() {
        // Qwen3.5 / decision model / MiniCPM-style template: scalars go through `| string`
        // (Python `str()`), containers still through `| tojson`.
        let t = super::render_tool_call_arguments_text(ARGS, true);
        assert!(t.contains("<parameter=b>\nTrue\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=f>\nFalse\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=n>\nNone\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=i>\n5\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=l>\n[1, true]\n</parameter>\n"), "{t}");
        assert!(t.contains("<parameter=o>\n{\"k\": true}\n</parameter>\n"), "{t}");
    }
}
