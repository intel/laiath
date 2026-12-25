// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B segment list (plan.md §40).
//!
//! The vendor tokenizer encodes a chat per segment: scaffold with specials allowed, message data
//! with specials disallowed, and every segment boundary is a hard BPE boundary. This module
//! builds that segment list from the same `ChatMessage`s the template renders.

use crate::jinja_render::{qwen4moe_split_fold, to_json_py_spaced_value};
use crate::tokenizer::ChatMessage;

/// One encoder segment: `allow_special` true for template scaffold, false for message data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Segment {
    pub text: String,
    pub allow_special: bool,
}

/// The segment list; `gen_start` is the index of the first generation-prompt segment
/// (`segs.len()` when `add_generation_prompt` is false).
#[derive(Clone, Debug)]
pub struct Qwen4Segments {
    pub segs: Vec<Qwen4Segment>,
    pub gen_start: usize,
}

const PROSE1: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const PROSE2: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const EXAMPLE: &str = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

struct Out(Vec<Qwen4Segment>);

impl Out {
    /// Scaffold segment (specials allowed); empty text is skipped.
    fn s(&mut self, t: &str) {
        if !t.is_empty() {
            self.0.push(Qwen4Segment { text: t.to_string(), allow_special: true });
        }
    }
    /// Data segment (specials disallowed); empty text is skipped.
    fn d(&mut self, t: &str) {
        if !t.is_empty() {
            self.0.push(Qwen4Segment { text: t.to_string(), allow_special: false });
        }
    }
}

fn effort_of(enable_thinking: Option<bool>, reasoning_effort: Option<&str>) -> Result<&'static str, String> {
    let eff = match reasoning_effort {
        None => None,
        Some("xhigh") => Some("xhigh"),
        Some("high") => Some("high"),
        Some("low") => Some("low"),
        Some("off") => Some("off"),
        Some(e) => return Err(format!("Unexpected reasoning effort {e}")),
    };
    match enable_thinking {
        None => Ok(eff.unwrap_or("high")),
        Some(true) => {
            if eff == Some("off") {
                return Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off".into());
            }
            Ok(eff.unwrap_or("high"))
        }
        Some(false) => match eff {
            Some(e) if e != "off" => Err(format!(
                "Conflicting thinking settings: enable_thinking=false with reasoning_effort={e}"
            )),
            _ => Ok("off"),
        },
    }
}

/// Port of template :127-174: tool-result runs sorted by the position of their `tool_call_id`
/// in the last assistant's call ids, only when every id in the run resolves.
fn order_messages(messages: &[ChatMessage]) -> Vec<&ChatMessage> {
    let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
    let mut call_ids: Vec<&str> = Vec::new();
    let mut pending: Vec<(usize, &ChatMessage)> = Vec::new();
    let mut unresolved = false;
    for m in messages.iter().map(Some).chain(std::iter::once(None)) {
        match m {
            Some(m) if m.role == "tool" => {
                let pos = m
                    .tool_call_id
                    .as_deref()
                    .and_then(|cid| call_ids.iter().position(|c| *c == cid));
                match pos {
                    Some(p) => pending.push((p, m)),
                    None => {
                        unresolved = true;
                        pending.push((usize::MAX, m));
                    }
                }
            }
            _ => {
                if !unresolved {
                    pending.sort_by_key(|(p, _)| *p);
                }
                ordered.extend(pending.drain(..).map(|(_, m)| m));
                unresolved = false;
                if let Some(m) = m {
                    if m.role == "assistant" {
                        call_ids = m.tool_calls.iter().flatten().map(|c| c.id.as_str()).collect();
                    }
                    ordered.push(m);
                }
            }
        }
    }
    ordered
}

fn call_body(name: &str, arguments: &str) -> Result<String, String> {
    let args: serde_json::Value = serde_json::from_str(arguments)
        .unwrap_or_else(|_| serde_json::Value::String(arguments.to_string()));
    let mut body = format!("<function={name}>\n");
    match &args {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                body.push_str("<parameter=");
                body.push_str(k);
                body.push_str(">\n");
                match v {
                    serde_json::Value::String(s) => body.push_str(s),
                    other => body.push_str(&to_json_py_spaced_value(other)),
                }
                body.push_str("\n</parameter>\n");
            }
        }
        serde_json::Value::Null => {}
        serde_json::Value::String(s) if s.trim().is_empty() => {}
        _ => return Err("Unexpected argument types. Expected dict.".into()),
    }
    body.push_str("</function>\n");
    Ok(body)
}

/// Qwen4-35B-A3B template only (plan.md §40): port of the vendor `Qwen4ChatEncoder.encode`
/// segment list; separate from the shared render and encode so Flash Next is not touched.
pub fn qwen4moe_segments(
    messages: &[ChatMessage],
    tools_json: &[&str],
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Result<Qwen4Segments, String> {
    let effort = effort_of(enable_thinking, reasoning_effort)?;
    let mut o = Out(Vec::new());

    o.s("<|im_start|>system\n");
    o.d(&format!("Reasoning effort is set to {effort}."));
    if !tools_json.is_empty() {
        o.s("\n\n");
        o.s(PROSE1);
        for t in tools_json {
            let v: serde_json::Value = serde_json::from_str(t).map_err(|e| format!("tool is not JSON: {e}"))?;
            let ok = v.get("type").and_then(|x| x.as_str()) == Some("function")
                && v.get("function").is_some();
            if !ok {
                return Err("tool is not a {type: function, function} object".into());
            }
            o.d(&to_json_py_spaced_value(&v));
            o.s("\n");
        }
        o.s(PROSE2);
        o.s("<tool_call>\n");
        o.d(EXAMPLE);
        o.s("</tool_call>");
    }
    o.s("<|im_end|>\n");

    for m in order_messages(messages) {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        match role {
            "system" | "user" => {
                o.s(&format!("<|im_start|>{role}\n"));
                if !m.content_null {
                    o.d(&m.content);
                }
                o.s("<|im_end|>\n");
            }
            "assistant" => {
                let (r, c) = match qwen4moe_split_fold(m) {
                    Some(rc) => rc,
                    None => ("", if m.content_null { "" } else { m.content.as_str() }),
                };
                o.s("<|im_start|>assistant\n");
                o.s("<think>");
                o.d(r.trim());
                o.s("</think>");
                o.d(c.trim());
                for call in m.tool_calls.iter().flatten() {
                    o.s("<tool_call>\n");
                    o.d(&call_body(&call.function_name, &call.function_arguments)?);
                    o.s("</tool_call>");
                }
                o.s("<|im_end|>");
                o.s("\n");
            }
            "tool" => {
                o.s("<|im_start|>tool\n");
                if !m.content_null {
                    o.d(&m.content);
                }
                o.s("\n<|im_end|>\n");
            }
            other => return Err(format!("Unexpected message role {other}")),
        }
    }

    let gen_start = o.0.len();
    if add_generation_prompt {
        o.s("<|im_start|>assistant\n");
        o.s("<think>");
        if effort == "off" {
            o.s("</think>");
        }
    }
    Ok(Qwen4Segments { segs: o.0, gen_start })
}
