// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! gemma4 render vs HF `apply_chat_template` goldens (task 11-30 S1, C-GOLD).
//!
//! `gemma4_render_text_matches_hf_goldens` renders the corrected template the server serves for
//! the unsloth gemma4 GGUF (`arches::GEMMA4_CORRECTED_TEMPLATE`, used in place of its embedded
//! template by `arches::served_template_override`) with `bos_token = "<bos>"` and compares the
//! text; `gemma4_render_ids_match_hf_goldens` runs the engine `Tokenizer` over the real GGUF
//! (`LAIATH_GUARD_GEMMA4_26B_GGUF`), i.e. the runtime load path, and compares ids.

use std::path::{Path, PathBuf};

use laiath_model::arches::GEMMA4_CORRECTED_TEMPLATE;
use laiath_model::gguf::GgufFile;
use laiath_model::jinja_render::{build_environment, message_value_with_json_extras, render_values_with_bos};
use laiath_model::tokenizer::{ChatMessage, Tokenizer, ToolCallPayload};
use serde_json::Value;

const GOLDENS: &str = "laiath/crates/laiath-model/tests/fixtures/gemma4_26b/hf_apply_goldens.json";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read(rel: &str) -> String {
    let p = repo_root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

fn goldens() -> Vec<Value> {
    let v: Value = serde_json::from_str(&read(GOLDENS)).expect("goldens are valid JSON");
    v["cases"].as_array().expect("goldens have `cases`").clone()
}

fn json_str_or_empty(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null | Value::Object(_) => String::new(),
        other => other.to_string(),
    }
}

/// Mirrors the engine's `build_chat_messages` for a native-history arch: the `developer` role is
/// kept and a JSON `null` content sets `content_null` (the template sees none, not "").
fn build_messages(msgs: &[Value]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| {
            let content = json_str_or_empty(&m["content"]);
            let mut cm = match m["role"].as_str().unwrap_or("user") {
                "system" => ChatMessage::system(content),
                "assistant" => {
                    if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                        let payloads = calls
                            .iter()
                            .map(|c| ToolCallPayload {
                                id: c["id"].as_str().unwrap_or_default().to_string(),
                                kind: c["type"].as_str().unwrap_or("function").to_string(),
                                function_name: c["function"]["name"].as_str().unwrap_or_default().to_string(),
                                function_arguments: match &c["function"]["arguments"] {
                                    Value::String(s) => s.clone(),
                                    Value::Null => "{}".to_string(),
                                    other => other.to_string(),
                                },
                            })
                            .collect();
                        ChatMessage::assistant_with_tool_calls(content, payloads)
                    } else {
                        ChatMessage::assistant(content)
                    }
                }
                "tool" => ChatMessage::tool(m["tool_call_id"].as_str().unwrap_or_default(), content),
                "developer" => ChatMessage { role: "developer".into(), ..ChatMessage::user(content) },
                _ => ChatMessage::user(content),
            };
            cm.content_null = m["content"].is_null();
            cm
        })
        .collect()
}

struct Req {
    messages: Vec<Value>,
    tools: Vec<String>,
    gen_prompt: bool,
    thinking: Option<bool>,
}

fn req(case: &Value) -> Req {
    Req {
        messages: case["messages"].as_array().cloned().unwrap_or_default(),
        tools: case["tools"]
            .as_array()
            .map(|a| a.iter().map(|t| t.to_string()).collect())
            .unwrap_or_default(),
        gen_prompt: case.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true),
        thinking: case.get("enable_thinking").and_then(|v| v.as_bool()),
    }
}

#[test]
fn gemma4_render_text_matches_hf_goldens() {
    let env = build_environment(GEMMA4_CORRECTED_TEMPLATE).expect("gemma4 template compiles");
    let cases = goldens();
    assert_eq!(cases.len(), 14, "goldens hold 14 cases");
    for case in &cases {
        let id = case["id"].as_str().unwrap_or("?");
        let r = req(case);
        let messages = build_messages(&r.messages);
        let values: Vec<minijinja::Value> = messages
            .iter()
            .zip(r.messages.iter())
            .map(|(cm, j)| message_value_with_json_extras(cm, j))
            .collect();
        let tool_refs: Vec<&str> = r.tools.iter().map(String::as_str).collect();
        let got = render_values_with_bos(&env, values, &tool_refs, r.gen_prompt, r.thinking, Some("<bos>"))
            .unwrap_or_else(|e| panic!("{id}: render: {e:#}"));
        let want = case["hf_text"].as_str().expect("hf_text");
        assert_eq!(got, want, "{id}: rendered text differs from HF");
    }
}

#[test]
fn gemma4_render_ids_match_hf_goldens() {
    let var = "LAIATH_GUARD_GEMMA4_26B_GGUF";
    let Some(path) = std::env::var_os(var).filter(|v| !v.is_empty()) else {
        println!("GUARD-SKIPPED gemma4_26b reason=env-unset family=hf-apply");
        return;
    };
    let g = GgufFile::open(Path::new(&path)).expect("open gemma4 GGUF");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer from GGUF");
    let cases = goldens();
    let n = cases.len();
    let mut equal = 0usize;
    let mut diffs = Vec::new();
    for case in &cases {
        let id = case["id"].as_str().unwrap_or("?");
        let r = req(case);
        let messages = build_messages(&r.messages);
        let tool_refs: Vec<&str> = r.tools.iter().map(String::as_str).collect();
        let got = tok
            .apply_chat_template_with_tools_checked(&messages, r.gen_prompt, r.thinking, &tool_refs)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        let want: Vec<u32> = case["hf_ids"]
            .as_array()
            .expect("hf_ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        if got == want {
            equal += 1;
        } else {
            let at = got.iter().zip(want.iter()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            diffs.push(format!("{id}: first divergence at {at} (engine {} ids, hf {} ids)", got.len(), want.len()));
        }
    }
    println!("HF-APPLY gemma4_26b cases={n} ids_equal={equal}");
    assert_eq!(equal, n, "{}", diffs.join("; "));
}
