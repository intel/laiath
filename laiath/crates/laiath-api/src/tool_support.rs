// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Tool calling support functions for Phase 4.
//!
//! This module provides:
//! 1. System prompt builder - injects tool definitions into system prompt
//! 2. Tool call detection - extracts tool calls from model output
//! 3. Tool message formatting - formats tool results for multi-turn conversations

use crate::protocol::openai::schema::{Tool, ToolCall, FunctionCall};
use crate::tool_parser::{
    new_call_id, parse_tool_calls, strip_tool_call_tags, uses_qwen_envelope, Gemma4ToolCallParser,
    InvokeToolJsonParser, MiniCpm5XmlToolCallParser, QwenXmlToolCallParser, RecipientHeaderParser,
    ToolCallParser,
};
use std::collections::HashMap;

/// Pick the tool-call parser for a GGUF `general.architecture` string.
/// One minicpm5 arm; every other arch keeps the Qwen XML parser (C-TOOLPARSER).
/// Family key `MINICPM5_DENSE` = MiniCPM5-2B (arch `llama` + pre `minicpm5`), same template (registry template_sha256 cc945752...); bare `llama` keeps the Qwen parser.
pub fn parser_for_arch(
    arch: &str,
    tool_schemas: HashMap<String, HashMap<String, String>>,
) -> Box<dyn ToolCallParser> {
    match arch {
        "minicpm5" | laiath_model::arches::MINICPM5_DENSE => Box::new(MiniCpm5XmlToolCallParser::with_tool_schemas(tool_schemas)),
        "gemma4" => Box::new(Gemma4ToolCallParser::with_tool_schemas(tool_schemas)),
        "inkling2_loop" => Box::new(InvokeToolJsonParser::with_tool_schemas(tool_schemas)),
        "muse-glimmer" => Box::new(RecipientHeaderParser::with_tool_schemas(tool_schemas)),
        _ => Box::new(QwenXmlToolCallParser::with_tool_schemas(tool_schemas)),
    }
}

/// minicpm5's template reads assistant reasoning inside content; other archs keep origin/main bytes.
pub fn folds_reasoning_content(arch: &str) -> bool {
    matches!(arch, "minicpm5" | laiath_model::arches::MINICPM5_DENSE)
}

/// Build tool definitions block for system prompt injection.
///
/// Formats tool definitions in a model-consumable format and returns the string
/// to be appended to the system message.
///
/// # Format
///
/// ```text
/// You have access to the following tools:
///
/// 1. tool_name_1: description
///    Parameters: {"param1": "type", ...}
///
/// 2. tool_name_2: description
///    Parameters: ...
///
/// To call a tool, use this exact format:
/// <tool_call>{"name": "tool_name", "arguments": {"param": "value"}}</tool_call>
/// ```
pub fn build_tool_definitions_prompt(tools: &[Tool]) -> String {
    if tools.is_empty() {
        return String::new();
    }

    let mut prompt = String::from("\n\nYou have access to the following tools:\n\n");

    for (idx, tool) in tools.iter().enumerate() {
        prompt.push_str(&format!("{}. {}", idx + 1, tool.function.name));

        if let Some(ref desc) = tool.function.description {
            prompt.push_str(&format!(": {desc}"));
        }
        prompt.push('\n');

        if let Some(ref params) = tool.function.parameters {
            prompt.push_str(&format!("   Parameters: {params}\n"));
        }
        prompt.push('\n');
    }

    prompt.push_str(
        "To call a tool, use this exact format:\n\
         <tool_call>{\"name\": \"tool_name\", \"arguments\": {\"param\": \"value\"}}</tool_call>\n\n\
         You can call multiple tools by using multiple <tool_call> tags.\n"
    );

    prompt
}

/// Arch-aware extractor: gemma4 output is parsed by the gemma4 grammar, every
/// other arch by [`extract_tool_calls`] (Qwen XML + legacy JSON fallback).
pub fn extract_tool_calls_for(arch: &str, output: &str) -> (Vec<ToolCall>, String) {
    if uses_qwen_envelope(arch) {
        return extract_tool_calls(output, arch);
    }
    let mut parser = parser_for_arch(arch, HashMap::new());
    let mut fed = parser.feed(output);
    let tail = parser.finish();
    fed.prose.push_str(&tail.prose);
    fed.tool_calls.extend(tail.tool_calls);
    let tool_calls: Vec<ToolCall> = fed
        .tool_calls
        .into_iter()
        .filter_map(|d| {
            let f = d.function?;
            let name = f.name.filter(|n| !n.is_empty())?;
            Some(ToolCall {
                id: d.id.unwrap_or_else(new_call_id),
                r#type: "function".to_string(),
                function: FunctionCall { name, arguments: f.arguments.unwrap_or_default() },
            })
        })
        .collect();
    (tool_calls, fed.prose.trim().to_string())
}

/// Extract tool calls from model output and return structured ToolCall objects.
///
/// Generates unique IDs for each tool call (call_abc123 format).
///
/// Returns (tool_calls, content_without_tags).
pub fn extract_tool_calls(output: &str, arch: &str) -> (Vec<ToolCall>, String) {
    // Qwen3.5/3.6 (qwen35moe) emit XML-in-XML tool calls
    // (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`),
    // NOT the legacy JSON `<tool_call>{"name":…}` surface. Parse with the same
    // canonical parser the streaming router uses, fed the full output in one
    // chunk. Because the non-streaming reconciliation scans the whole merged
    // output (content + reasoning), this recovers a tool call regardless of
    // whether it landed in the content stream OR leaked into the reasoning
    // stream (a `<tool_call>` emitted before `</think>`) — the BFCL empty_turn
    // case. Falls back to the legacy JSON surface when the XML parser finds
    // nothing (keeps older/JSON-emitting paths working).
    let mut parser = parser_for_arch(arch, HashMap::new());
    let fed = parser.feed(output);
    if !fed.tool_calls.is_empty() {
        let tool_calls: Vec<ToolCall> = fed
            .tool_calls
            .into_iter()
            .filter_map(|d| {
                let f = d.function?;
                // Require a real <function=NAME>; a JSON-body <tool_call>{…}
                // (no <function=) yields no name here and falls through to the
                // legacy JSON fallback below.
                let name = f.name.filter(|n| !n.is_empty())?;
                Some(ToolCall {
                    id: d.id.unwrap_or_else(new_call_id),
                    r#type: "function".to_string(),
                    function: FunctionCall {
                        name,
                        arguments: f.arguments.unwrap_or_default(),
                    },
                })
            })
            .collect();
        if !tool_calls.is_empty() {
            return (tool_calls, fed.prose.trim().to_string());
        }
    }

    // Legacy JSON `<tool_call>{"name":…,"arguments":…}</tool_call>` fallback.
    let parsed = parse_tool_calls(output);
    let content = strip_tool_call_tags(output);

    let tool_calls: Vec<ToolCall> = parsed
        .into_iter()
        .map(|p| {
            ToolCall {
                id: new_call_id(),
                r#type: "function".to_string(),
                function: FunctionCall {
                    name: p.name,
                    arguments: p.arguments,
                },
            }
        })
        .collect();

    (tool_calls, content)
}

/// Format tool result message for inclusion in conversation history.
///
/// Converts tool execution results into the format expected by apply_chat_template.
///
/// # Example
///
/// Input: tool_call_id="call_0", name="get_cpu", result="{\"cpu\": \"Intel i9\"}"
/// Output: "Tool 'get_cpu' (call_0) returned: {\"cpu\": \"Intel i9\"}"
pub fn format_tool_result(tool_call_id: &str, name: &str, result: &str) -> String {
    format!("Tool '{name}' ({tool_call_id}) returned: {result}")
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;
    use crate::protocol::openai::schema::{Tool, ToolFunction};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn folds_reasoning_content_only_for_minicpm5_family() {
        assert!(folds_reasoning_content("minicpm5"));
        assert!(!folds_reasoning_content("qwen3moe"));
        assert!(folds_reasoning_content(laiath_model::arches::MINICPM5_DENSE));
        assert!(!folds_reasoning_content("llama"));
        let mut p = parser_for_arch(laiath_model::arches::MINICPM5_DENSE, HashMap::new());
        let fed = p.feed("<function name=\"f\"></function>");
        assert_eq!(fed.tool_calls.len(), 1);
        assert_eq!(fed.tool_calls[0].function.as_ref().unwrap().name.as_deref(), Some("f"));
        assert!(!folds_reasoning_content(""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_build_tool_definitions_empty() {
        let prompt = build_tool_definitions_prompt(&[]);
        assert_eq!(prompt, "");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_build_tool_definitions_single_tool() {
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: ToolFunction {
                name: "get_cpu_info".to_string(),
                description: Some("Get CPU information".to_string()),
                parameters: Some(serde_json::json!({"type": "object"})),
                response: None,
            },
        }];

        let prompt = build_tool_definitions_prompt(&tools);
        assert!(prompt.contains("1. get_cpu_info: Get CPU information"));
        assert!(prompt.contains("Parameters:"));
        assert!(prompt.contains("<tool_call>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_build_tool_definitions_multiple_tools() {
        let tools = vec![
            Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: "tool_a".to_string(),
                    description: Some("Tool A".to_string()),
                    parameters: None,
                    response: None,
                },
            },
            Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: "tool_b".to_string(),
                    description: Some("Tool B".to_string()),
                    parameters: None,
                    response: None,
                },
            },
        ];

        let prompt = build_tool_definitions_prompt(&tools);
        assert!(prompt.contains("1. tool_a"));
        assert!(prompt.contains("2. tool_b"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_extract_tool_calls_none() {
        let (calls, content) = extract_tool_calls("Regular response", "qwen35moe");
        assert_eq!(calls.len(), 0);
        assert_eq!(content, "Regular response");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_extract_tool_calls_single() {
        let output = r#"Let me check. <tool_call>{"name": "get_cpu", "arguments": {}}</tool_call>"#;
        let (calls, content) = extract_tool_calls(output, "qwen35moe");

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_cpu");
        assert_eq!(calls[0].r#type, "function");
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(content, "Let me check.");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_extract_tool_calls_multiple() {
        let output = r#"<tool_call>{"name": "tool_a", "arguments": {}}</tool_call> and <tool_call>{"name": "tool_b", "arguments": {"x": 1}}</tool_call>"#;
        let (calls, content) = extract_tool_calls(output, "qwen35moe");

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "tool_a");
        assert_eq!(calls[1].function.name, "tool_b");
        assert!(calls[1].function.arguments.contains("\"x\""));
        assert_eq!(content, "and");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_extract_tool_calls_qwen_xml() {
        // Qwen3.6 native XML surface (multi-line body). The old JSON-only
        // parser dropped this; extract_tool_calls must recover it.
        let output = "The user wants to move the file.\n\
            <tool_call>\n<function=mv>\n\
            <parameter=source>\nprevious_report.pdf\n</parameter>\n\
            <parameter=dest>\ntemp\n</parameter>\n\
            </function>\n</tool_call>";
        let (calls, _content) = extract_tool_calls(output, "qwen35moe");
        assert_eq!(calls.len(), 1, "XML tool call must be extracted");
        assert_eq!(calls[0].function.name, "mv");
        assert!(calls[0].function.arguments.contains("previous_report.pdf"));
        assert!(calls[0].function.arguments.contains("temp"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_format_tool_result() {
        let formatted = format_tool_result("call_0", "get_cpu", r#"{"cpu":"Intel"}"#);
        assert_eq!(formatted, r#"Tool 'get_cpu' (call_0) returned: {"cpu":"Intel"}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn extract_tool_calls_for_gemma4_parallel_mixed() {
        let out = "Checking. <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>\
<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>,n:2}<tool_call|>";
        let (calls, content) = extract_tool_calls_for("gemma4", out);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
        let a: serde_json::Value = serde_json::from_str(&calls[1].function.arguments).unwrap();
        assert_eq!(a["tz"], "UTC");
        assert_eq!(a["n"], 2);
        assert_eq!(content, "Checking.");
        // Qwen arches still go through the Qwen extractor.
        let (qc, _) = extract_tool_calls_for("qwen35moe", out);
        assert!(qc.is_empty());
    }
}
