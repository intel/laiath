// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! OpenAI Responses API (`/v1/responses`) wire types + translation.
//!
//! Modelled on `protocol::anthropic::schema` / `protocol::openai::schema`:
//! request deserialization is hand-rolled where the wire shape is a tagged
//! union serde's derive can't express directly (catch-all unknown `type`
//! values must round-trip without failing deserialization), response
//! serialization is plain derives.
//!
//! Always compiled (no axum dep) — see `protocol/responses/mod.rs`.

use serde::{Deserialize, Serialize};

use crate::engine_request::EngineRequest;
use crate::protocol::openai::schema::{
    FunctionCall, LaiathMetrics, Message, ResponseFormat, Thinking, ThinkingBudget, Tool,
    ToolCall, ToolChoice, ToolFunction, Warning,
};

// ---------------------------------------------------------------------------
// Request types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: ResponsesInput,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<ResponsesTool>>,
    #[serde(default)]
    pub tool_choice: Option<ResponsesToolChoice>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub text: Option<TextConfig>,
    #[serde(default)]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default)]
    pub metadata: Option<serde_json::Value>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub conversation: Option<serde_json::Value>,
    #[serde(default)]
    pub background: Option<bool>,
    #[serde(default)]
    pub include: Option<Vec<String>>,
    /// Scheduling priority (LAIATH extension): 0 high, 1 normal (used when absent), 2 low.
    #[serde(default, deserialize_with = "crate::protocol::priority::de_priority")]
    pub priority: Option<u8>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ResponsesInput {
    Text(String),
    Items(Vec<InputItem>),
}

/// One element of `input[]`. Hand-rolled `Deserialize` (rather than a
/// `#[serde(tag = "type")]` derive) so an unrecognised `type` value round-
/// trips into `Other(Value)` instead of failing deserialization -- the
/// wire may carry future item kinds we don't model yet (`Other` + the
/// `unknown_input_item` warning is the accepted-and-ignored contract).
#[derive(Debug, Clone)]
pub enum InputItem {
    Message { role: String, content: MessageContent },
    FunctionCall { call_id: String, name: String, arguments: String },
    FunctionCallOutput { call_id: String, output: String },
    /// `type: "reasoning"` items are accepted-and-dropped (v1 scope).
    Reasoning,
    /// Any other `type` value -- dropped downstream, surfaced as a soft
    /// `unknown_input_item` warning by `collect_request_warnings`.
    Other(serde_json::Value),
}

impl<'de> Deserialize<'de> for InputItem {
    fn deserialize<D>(de: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;
        let v = serde_json::Value::deserialize(de)?;
        let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match ty {
            "message" => {
                let role = v
                    .get("role")
                    .and_then(|r| r.as_str())
                    .unwrap_or("user")
                    .to_string();
                let content_val = v
                    .get("content")
                    .cloned()
                    .unwrap_or_else(|| serde_json::Value::String(String::new()));
                let content: MessageContent =
                    serde_json::from_value(content_val).map_err(D::Error::custom)?;
                Ok(InputItem::Message { role, content })
            }
            "function_call" => {
                let call_id = v
                    .get("call_id")
                    .and_then(|s| s.as_str())
                    .unwrap_or_default()
                    .to_string();
                let name = v
                    .get("name")
                    .and_then(|s| s.as_str())
                    .unwrap_or_default()
                    .to_string();
                let arguments = v
                    .get("arguments")
                    .and_then(|s| s.as_str())
                    .unwrap_or_default()
                    .to_string();
                Ok(InputItem::FunctionCall { call_id, name, arguments })
            }
            "function_call_output" => {
                let call_id = v
                    .get("call_id")
                    .and_then(|s| s.as_str())
                    .unwrap_or_default()
                    .to_string();
                let output = v
                    .get("output")
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| {
                        v.get("output").map(|o| o.to_string()).unwrap_or_default()
                    });
                Ok(InputItem::FunctionCallOutput { call_id, output })
            }
            "reasoning" => Ok(InputItem::Reasoning),
            _ => Ok(InputItem::Other(v)),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    InputText { text: String },
    OutputText { text: String },
}

impl ContentPart {
    fn text(&self) -> &str {
        match self {
            ContentPart::InputText { text } | ContentPart::OutputText { text } => text,
        }
    }
}

impl MessageContent {
    pub fn to_plain_text(&self) -> String {
        match self {
            MessageContent::Text(s) => s.clone(),
            MessageContent::Parts(parts) => {
                parts.iter().map(|p| p.text()).collect::<Vec<_>>().join("")
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponsesTool {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ResponsesToolChoice {
    Auto,
    None,
    Required,
    Function { name: String },
}

impl<'de> Deserialize<'de> for ResponsesToolChoice {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let v = serde_json::Value::deserialize(de)?;
        match &v {
            serde_json::Value::String(s) => match s.as_str() {
                "auto" => Ok(ResponsesToolChoice::Auto),
                "none" => Ok(ResponsesToolChoice::None),
                "required" => Ok(ResponsesToolChoice::Required),
                other => Err(D::Error::custom(format!(
                    "invalid tool_choice string `{other}`; expected `auto|none|required` or a \
                     function object"
                ))),
            },
            serde_json::Value::Object(map) => {
                let ty = map
                    .get("type")
                    .and_then(|t| t.as_str())
                    .ok_or_else(|| D::Error::custom("tool_choice object missing `type` string"))?;
                if ty != "function" {
                    return Err(D::Error::custom(format!(
                        "tool_choice object `type` must be `function`, got `{ty}`"
                    )));
                }
                let name = map
                    .get("name")
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| D::Error::custom("tool_choice.name missing or non-string"))?
                    .to_string();
                Ok(ResponsesToolChoice::Function { name })
            }
            _ => Err(D::Error::custom(
                "tool_choice must be a string (`auto|none|required`) or an object",
            )),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    #[serde(default)]
    pub format: Option<TextFormat>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TextFormat {
    Text,
    JsonObject,
    JsonSchema { name: String, schema: serde_json::Value, strict: bool },
}

impl<'de> Deserialize<'de> for TextFormat {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let v = serde_json::Value::deserialize(de)?;
        let obj = v
            .as_object()
            .ok_or_else(|| D::Error::custom("text.format must be an object"))?;
        let ty = obj
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| D::Error::custom("text.format missing `type` string"))?;
        match ty {
            "text" => Ok(TextFormat::Text),
            "json_object" => Ok(TextFormat::JsonObject),
            "json_schema" => {
                let js = obj
                    .get("json_schema")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| D::Error::custom("text.format.json_schema missing"))?;
                let name = js
                    .get("name")
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| D::Error::custom("text.format.json_schema.name missing"))?
                    .to_string();
                let schema = js
                    .get("schema")
                    .cloned()
                    .ok_or_else(|| D::Error::custom("text.format.json_schema.schema missing"))?;
                let strict = js.get("strict").and_then(|b| b.as_bool()).unwrap_or(false);
                Ok(TextFormat::JsonSchema { name, schema, strict })
            }
            other => Err(D::Error::custom(format!(
                "invalid text.format.type `{other}`; expected `text`, `json_object`, or \
                 `json_schema`"
            ))),
        }
    }
}

impl TextFormat {
    pub fn to_response_format(&self) -> ResponseFormat {
        match self {
            TextFormat::Text => ResponseFormat::Text,
            TextFormat::JsonObject => ResponseFormat::JsonObject,
            TextFormat::JsonSchema { name, schema, strict } => ResponseFormat::JsonSchema {
                name: name.clone(),
                schema: schema.clone(),
                strict: *strict,
            },
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReasoningConfig {
    #[serde(default)]
    pub effort: Option<String>,
}

/// Map `reasoning.effort` -> `Thinking`, mirroring the OpenAI surface's
/// string-effort mapping (`openai::schema::deserialize_thinking`,
/// "high"/"medium"/"low" -> `Thinking::Budget(ThinkingBudget::{High,Medium,Low})`).
///
/// `"minimal"` (gpt-5-class OpenAI models) aliases onto `Low` -- LAIATH has
/// no budget tier below it. Any other unrecognised value (e.g. `"none"`,
/// which OpenAI does not actually define as an effort string) returns
/// `None` and is REJECTED with a 400 by `validate_unsupported` -- parity
/// with `deserialize_thinking`, which errors on any other string. Mapping
/// an unrecognised value to `Thinking::On` would silently enable thinking,
/// the exact opposite of what an unrecognised-but-disabling value would
/// have requested.
fn effort_to_thinking(effort: &str) -> Option<Thinking> {
    match effort {
        "high" => Some(Thinking::Budget(ThinkingBudget::High)),
        "medium" => Some(Thinking::Budget(ThinkingBudget::Medium)),
        // LAIATH has no budget tier below `Low`; alias OpenAI's "minimal"
        // (gpt-5-class models) onto it rather than adding a new tier shared
        // by all three protocol surfaces for this one alias.
        "low" | "minimal" => Some(Thinking::Budget(ThinkingBudget::Low)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Response types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct ResponseObject {
    pub id: String,
    pub object: &'static str,
    pub created_at: i64,
    pub status: String,
    pub model: String,
    pub output: Vec<OutputItem>,
    pub output_text: String,
    pub usage: ResponsesUsage,
    pub laiath_metrics: LaiathMetrics,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ResponseErrorDetail>,
    pub store: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseErrorDetail {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputItem {
    Message { id: String, status: &'static str, role: &'static str, content: Vec<OutputContentPart> },
    FunctionCall { id: String, call_id: String, name: String, arguments: String, status: &'static str },
    Reasoning { id: String, summary: Vec<()>, content: Vec<ReasoningContentPart> },
}

#[derive(Debug, Clone, Serialize)]
pub struct ReasoningContentPart {
    #[serde(rename = "type")]
    pub part_type: &'static str,
    pub text: String,
    /// Not a cryptographic attestation — LAIATH does not sign its thinking
    /// output. Mirrors the Anthropic surface's `UNSIGNED_SIGNATURE` marker
    /// (`protocol/anthropic/handler.rs:43`), added here for the same reason:
    /// making the absence of an attestation explicit on the wire.
    pub signature: &'static str,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OutputContentPart {
    OutputText { text: String, annotations: Vec<()> },
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponsesUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
    pub output_tokens_details: OutputTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutputTokensDetails {
    pub reasoning_tokens: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct IncompleteDetails {
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Translation
// ---------------------------------------------------------------------------

/// Hard 400 gate for `conversation`, `background:true`, and non-function
/// built-in tools. Does NOT reject `previous_response_id` -- that's
/// validated separately by store lookup (unknown/expired -> 400).
pub fn validate_unsupported(req: &ResponsesRequest) -> Result<(), crate::error::ApiError> {
    use crate::error::ApiError;
    if req.conversation.is_some() {
        return Err(ApiError::bad_request(
            "conversation is not supported in this implementation; use previous_response_id \
             for multi-turn continuation instead",
        ));
    }
    if req.background == Some(true) {
        return Err(ApiError::bad_request(
            "background:true is not supported in this implementation",
        ));
    }
    if let Some(tools) = &req.tools {
        for t in tools {
            if t.tool_type != "function" {
                return Err(ApiError::bad_request(format!(
                    "unsupported tool type `{}`; only `function` tools are supported",
                    t.tool_type
                )));
            }
        }
    }
    // Parity with `openai::schema::deserialize_thinking`, which rejects any
    // effort string outside high/medium/low (`"minimal"` is accepted here
    // as a `Low` alias, see `effort_to_thinking`). Silently mapping an
    // unrecognised value to `Thinking::On` would enable thinking when the
    // caller may have meant to disable it.
    if let Some(effort) = req.reasoning.as_ref().and_then(|r| r.effort.as_deref()) {
        if effort_to_thinking(effort).is_none() {
            return Err(ApiError::bad_request(format!(
                "invalid reasoning.effort `{effort}`; expected `high`, `medium`, `low`, or `minimal`"
            )));
        }
    }
    Ok(())
}

/// Flat Responses tool -> nested Chat-Completions `Tool`. Drops `strict`
/// (soft-warned separately by `collect_request_warnings`).
pub fn translate_responses_tools(tools: &[ResponsesTool]) -> Option<Vec<Tool>> {
    if tools.is_empty() {
        return None;
    }
    Some(
        tools
            .iter()
            .map(|t| Tool {
                tool_type: "function".to_string(),
                function: ToolFunction {
                    name: t.name.clone(),
                    description: t.description.clone(),
                    parameters: Some(
                        t.parameters
                            .clone()
                            .unwrap_or_else(|| serde_json::json!({"type": "object"})),
                    ),
                    response: None,
                },
            })
            .collect(),
    )
}

/// Flat Responses `tool_choice` -> (`ToolChoice`, `parallel_tool_calls`).
/// `req.parallel_tool_calls` always wins over any choice-derived default.
pub fn translate_responses_tool_choice(
    req: &ResponsesRequest,
) -> (Option<ToolChoice>, Option<bool>) {
    let choice = match &req.tool_choice {
        None => None,
        Some(ResponsesToolChoice::Auto) => Some(ToolChoice::Auto),
        Some(ResponsesToolChoice::None) => Some(ToolChoice::None),
        Some(ResponsesToolChoice::Required) => Some(ToolChoice::Required),
        Some(ResponsesToolChoice::Function { name }) => {
            Some(ToolChoice::Function { name: name.clone() })
        }
    };
    (choice, req.parallel_tool_calls)
}

/// Soft warnings surfaced on `laiath_metrics.warnings[]` (analogue of
/// `anthropic::handler::collect_request_warnings`).
pub fn collect_request_warnings(req: &ResponsesRequest) -> Vec<Warning> {
    let mut out = Vec::new();
    if let Some(includes) = &req.include {
        if !includes.is_empty() {
            out.push(Warning {
                code: "include_ignored".to_string(),
                value: serde_json::json!(includes),
            });
        }
    }
    if let Some(tools) = &req.tools {
        for t in tools {
            if t.strict == Some(false) {
                out.push(Warning {
                    code: "unsupported_tool_field".to_string(),
                    value: serde_json::json!({"tool": t.name, "field": "strict"}),
                });
            }
        }
    }
    if let ResponsesInput::Items(items) = &req.input {
        for item in items {
            if let InputItem::Other(v) = item {
                out.push(Warning {
                    code: "unknown_input_item".to_string(),
                    value: v.clone(),
                });
            }
        }
    }
    out
}

/// Push a pending run of accumulated `function_call` items as ONE assistant
/// message (parallel-call collapse), if any are pending.
fn flush_pending_calls(messages: &mut Vec<Message>, pending: &mut Vec<ToolCall>) {
    if pending.is_empty() {
        return;
    }
    messages.push(Message {
        role: "assistant".to_string(),
        content: None,
        content_parts: None,
        tool_calls: Some(std::mem::take(pending)),
        tool_call_id: None,
        name: None,
        reasoning_content: None,
    });
}

/// Lower `req.instructions` + `req.input` into `Vec<Message>` per the
/// input-item lowering table. Reusable standalone (also used to build the
/// "new turn" half of a `previous_response_id` continuation).
pub fn lower_messages(req: &ResponsesRequest) -> Vec<Message> {
    let mut messages: Vec<Message> = Vec::new();
    if let Some(instr) = &req.instructions {
        messages.push(Message {
            role: "system".to_string(),
            content: Some(instr.clone()),
            content_parts: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        });
    }

    match &req.input {
        ResponsesInput::Text(t) => {
            messages.push(Message {
                role: "user".to_string(),
                content: Some(t.clone()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            });
        }
        ResponsesInput::Items(items) => {
            let mut pending_calls: Vec<ToolCall> = Vec::new();
            for item in items {
                match item {
                    InputItem::Message { role, content } => {
                        flush_pending_calls(&mut messages, &mut pending_calls);
                        messages.push(Message {
                            role: role.clone(),
                            content: Some(content.to_plain_text()),
                            content_parts: None,
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                            reasoning_content: None,
                        });
                    }
                    InputItem::FunctionCall { call_id, name, arguments } => {
                        pending_calls.push(ToolCall {
                            id: call_id.clone(),
                            r#type: "function".to_string(),
                            function: FunctionCall {
                                name: name.clone(),
                                arguments: arguments.clone(),
                            },
                        });
                    }
                    InputItem::FunctionCallOutput { call_id, output } => {
                        flush_pending_calls(&mut messages, &mut pending_calls);
                        messages.push(Message {
                            role: "tool".to_string(),
                            content: Some(output.clone()),
                            content_parts: None,
                            tool_calls: None,
                            tool_call_id: Some(call_id.clone()),
                            name: None,
                            reasoning_content: None,
                        });
                    }
                    InputItem::Reasoning | InputItem::Other(_) => {}
                }
            }
            flush_pending_calls(&mut messages, &mut pending_calls);
        }
    }

    messages
}

/// Build the neutral `EngineRequest`, optionally splicing a prior
/// continuation context ahead of this turn's lowered input
/// (`previous_response_id`). See module docs on the plan.md "Continuation
/// splice" section for the exact system-message dedup rule.
pub fn build_engine_request(req: ResponsesRequest, prior: Option<Vec<Message>>) -> EngineRequest {
    let tools = req.tools.as_deref().and_then(translate_responses_tools);
    let (tool_choice, parallel_tool_calls) = translate_responses_tool_choice(&req);
    let response_format = req
        .text
        .as_ref()
        .and_then(|t| t.format.as_ref())
        .map(|f| f.to_response_format());
    // Unrecognised efforts are already rejected by `validate_unsupported`;
    // reaching here with one yields `None` (thinking untouched) rather than
    // silently enabling it.
    let thinking = req
        .reasoning
        .as_ref()
        .and_then(|r| r.effort.as_deref())
        .and_then(effort_to_thinking);
    let has_instructions = req.instructions.is_some();
    let max_tokens = req.max_output_tokens;
    let temperature = req.temperature;
    let top_p = req.top_p;
    let stream = req.stream.unwrap_or(false);
    let model = req.model.clone();
    let priority = req.priority.unwrap_or(crate::protocol::priority::DEFAULT_PRIORITY);

    let new_messages = lower_messages(&req);

    let messages = match prior {
        None => new_messages,
        Some(mut ctx) => {
            if has_instructions {
                if !ctx.is_empty() && ctx[0].role == "system" {
                    ctx.remove(0);
                }
                let mut result = Vec::with_capacity(ctx.len() + new_messages.len());
                // `new_messages[0]` is the freshly built system message
                // (guaranteed non-empty since `has_instructions` is true).
                result.push(new_messages[0].clone());
                result.extend(ctx);
                result.extend(new_messages.into_iter().skip(1));
                result
            } else {
                let mut result = ctx;
                result.extend(new_messages);
                result
            }
        }
    };

    EngineRequest {
        model,
        messages,
        stream,
        max_tokens,
        temperature,
        top_p,
        top_k: None,
        thinking,
        tools,
        tool_choice,
        parallel_tool_calls,
        response_format,
        presence_penalty: None,
        frequency_penalty: None,
        stop: None,
        logprobs: None,
        top_logprobs: None,
        extras: None,
        prompt_ids: None,
        priority,
    }
}

impl From<ResponsesRequest> for EngineRequest {
    fn from(req: ResponsesRequest) -> EngineRequest {
        build_engine_request(req, None)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn translate_to_engine_request(req: ResponsesRequest, resolved_model: &str) -> EngineRequest {
        let mut req = req;
        req.model = resolved_model.to_string();
        EngineRequest::from(req)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn responses_priority_reaches_engine_request() {
        let base = serde_json::json!({"model": "m", "input": "hi"});
        let absent: ResponsesRequest = serde_json::from_value(base.clone()).unwrap();
        assert_eq!(translate_to_engine_request(absent, "local").priority, 1);
        let mut body = base.clone();
        body["priority"] = serde_json::json!(0);
        let zero: ResponsesRequest = serde_json::from_value(body).unwrap();
        assert_eq!(translate_to_engine_request(zero, "local").priority, 0);
        let mut bad = base;
        bad["priority"] = serde_json::json!(-1);
        let err = serde_json::from_value::<ResponsesRequest>(bad).unwrap_err().to_string();
        assert!(err.contains("priority must be an integer 0, 1 or 2"), "{err}");
    }

    fn min_req(input: ResponsesInput) -> ResponsesRequest {
        ResponsesRequest {
            model: "local".to_string(),
            input,
            instructions: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            stream: None,
            text: None,
            reasoning: None,
            metadata: None,
            store: None,
            previous_response_id: None,
            conversation: None,
            background: None,
            include: None,
            priority: None,
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_input_text_becomes_one_user_message() {
        let req = min_req(ResponsesInput::Text("hi".to_string()));
        let er = translate_to_engine_request(req, "local");
        assert_eq!(er.messages.len(), 1);
        assert_eq!(er.messages[0].role, "user");
        assert_eq!(er.messages[0].content.as_deref(), Some("hi"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_instructions_plus_text_input_prepends_system() {
        let mut req = min_req(ResponsesInput::Text("hi".to_string()));
        req.instructions = Some("Be helpful.".to_string());
        let er = translate_to_engine_request(req, "local");
        assert_eq!(er.messages.len(), 2);
        assert_eq!(er.messages[0].role, "system");
        assert_eq!(er.messages[0].content.as_deref(), Some("Be helpful."));
        assert_eq!(er.messages[1].role, "user");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_item_array_message_function_call_and_output() {
        let items = vec![
            InputItem::Message { role: "user".to_string(), content: MessageContent::Text("do it".to_string()) },
            InputItem::FunctionCall { call_id: "call_1".to_string(), name: "f".to_string(), arguments: "{\"x\":1}".to_string() },
            InputItem::FunctionCallOutput { call_id: "call_1".to_string(), output: "ok".to_string() },
        ];
        let req = min_req(ResponsesInput::Items(items));
        let er = translate_to_engine_request(req, "local");
        assert_eq!(er.messages.len(), 3);
        assert_eq!(er.messages[0].role, "user");
        assert_eq!(er.messages[1].role, "assistant");
        let tcs = er.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].id, "call_1");
        assert_eq!(tcs[0].function.arguments, "{\"x\":1}");
        assert_eq!(er.messages[2].role, "tool");
        assert_eq!(er.messages[2].tool_call_id.as_deref(), Some("call_1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_two_adjacent_function_calls_collapse_into_one_assistant_message() {
        let items = vec![
            InputItem::FunctionCall { call_id: "call_1".to_string(), name: "a".to_string(), arguments: "{}".to_string() },
            InputItem::FunctionCall { call_id: "call_2".to_string(), name: "b".to_string(), arguments: "{}".to_string() },
        ];
        let req = min_req(ResponsesInput::Items(items));
        let er = translate_to_engine_request(req, "local");
        assert_eq!(er.messages.len(), 1);
        assert_eq!(er.messages[0].role, "assistant");
        assert_eq!(er.messages[0].tool_calls.as_ref().unwrap().len(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_flat_tools_translate_to_nested_tool() {
        let tools = vec![ResponsesTool {
            tool_type: "function".to_string(),
            name: "get_weather".to_string(),
            description: Some("gets weather".to_string()),
            parameters: None,
            strict: None,
        }];
        let translated = translate_responses_tools(&tools).unwrap();
        assert_eq!(translated.len(), 1);
        assert_eq!(translated[0].function.name, "get_weather");
        assert_eq!(
            translated[0].function.parameters,
            Some(serde_json::json!({"type": "object"}))
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_tool_choice_all_forms_and_parallel_interaction() {
        let mut req = min_req(ResponsesInput::Text("hi".to_string()));
        req.tool_choice = Some(ResponsesToolChoice::Auto);
        assert_eq!(translate_responses_tool_choice(&req).0, Some(ToolChoice::Auto));
        req.tool_choice = Some(ResponsesToolChoice::None);
        assert_eq!(translate_responses_tool_choice(&req).0, Some(ToolChoice::None));
        req.tool_choice = Some(ResponsesToolChoice::Required);
        assert_eq!(translate_responses_tool_choice(&req).0, Some(ToolChoice::Required));
        req.tool_choice = Some(ResponsesToolChoice::Function { name: "f".to_string() });
        assert_eq!(
            translate_responses_tool_choice(&req).0,
            Some(ToolChoice::Function { name: "f".to_string() })
        );
        req.parallel_tool_calls = Some(false);
        assert_eq!(translate_responses_tool_choice(&req).1, Some(false));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_unsupported_rejects_conversation_background_and_bad_tool_type() {
        let mut req = min_req(ResponsesInput::Text("hi".to_string()));
        req.conversation = Some(serde_json::json!({"id": "conv_1"}));
        assert!(validate_unsupported(&req).is_err());

        let mut req2 = min_req(ResponsesInput::Text("hi".to_string()));
        req2.background = Some(true);
        assert!(validate_unsupported(&req2).is_err());

        let mut req3 = min_req(ResponsesInput::Text("hi".to_string()));
        req3.tools = Some(vec![ResponsesTool {
            tool_type: "web_search".to_string(),
            name: "web_search".to_string(),
            description: None,
            parameters: None,
            strict: None,
        }]);
        assert!(validate_unsupported(&req3).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_text_format_json_schema_maps_to_response_format() {
        let mut req = min_req(ResponsesInput::Text("hi".to_string()));
        req.text = Some(TextConfig {
            format: Some(TextFormat::JsonSchema {
                name: "schema1".to_string(),
                schema: serde_json::json!({"type": "object"}),
                strict: true,
            }),
        });
        let er = translate_to_engine_request(req, "local");
        assert_eq!(
            er.response_format,
            Some(ResponseFormat::JsonSchema {
                name: "schema1".to_string(),
                schema: serde_json::json!({"type": "object"}),
                strict: true,
            })
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_reasoning_effort_recognised_values_map_to_budgets() {
        for (effort, want) in [
            ("high", Thinking::Budget(ThinkingBudget::High)),
            ("medium", Thinking::Budget(ThinkingBudget::Medium)),
            ("low", Thinking::Budget(ThinkingBudget::Low)),
            // "minimal" (gpt-5-class OpenAI models) aliases onto `Low` --
            // LAIATH has no budget tier below it.
            ("minimal", Thinking::Budget(ThinkingBudget::Low)),
        ] {
            let mut req = min_req(ResponsesInput::Text("hi".to_string()));
            req.reasoning = Some(ReasoningConfig { effort: Some(effort.to_string()) });
            assert!(validate_unsupported(&req).is_ok(), "`{effort}` must be accepted");
            let er = translate_to_engine_request(req, "local");
            assert_eq!(er.thinking, Some(want), "effort `{effort}`");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_unrecognised_reasoning_effort_rejected_and_never_enables_thinking() {
        // "none" is not a real OpenAI effort value (disabling reasoning is
        // done by omitting `reasoning`, not via an effort string) and must
        // stay rejected rather than silently enabling thinking. "minimal"
        // IS real (gpt-5-class models) and is accepted -- see
        // `test_reasoning_effort_recognised_values_map_to_budgets`.
        for effort in ["none", "bogus"] {
            let mut req = min_req(ResponsesInput::Text("hi".to_string()));
            req.reasoning = Some(ReasoningConfig { effort: Some(effort.to_string()) });
            assert!(
                validate_unsupported(&req).is_err(),
                "effort `{effort}` must be rejected with a 400"
            );
            let er = translate_to_engine_request(req, "local");
            assert_ne!(er.thinking, Some(Thinking::On), "effort `{effort}` must not enable thinking");
            assert_eq!(er.thinking, None, "effort `{effort}`");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_unsupported_does_not_reject_previous_response_id() {
        let mut req = min_req(ResponsesInput::Text("hi".to_string()));
        req.previous_response_id = Some("resp_x".to_string());
        assert!(validate_unsupported(&req).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_build_engine_request_splices_prior_then_new() {
        let prior = vec![
            Message { role: "user".to_string(), content: Some("q1".to_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None },
            Message { role: "assistant".to_string(), content: Some("a1".to_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None },
        ];
        let req = min_req(ResponsesInput::Text("q2".to_string()));
        let er = build_engine_request(req, Some(prior));
        assert_eq!(er.messages.len(), 3);
        assert_eq!(er.messages[0].content.as_deref(), Some("q1"));
        assert_eq!(er.messages[1].content.as_deref(), Some("a1"));
        assert_eq!(er.messages[2].content.as_deref(), Some("q2"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_continuation_instructions_replace_or_keep_leading_system() {
        // Prior context already has a leading system message.
        let prior = vec![
            Message { role: "system".to_string(), content: Some("old sys".to_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None },
            Message { role: "user".to_string(), content: Some("q1".to_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None },
        ];

        // New request WITH instructions -> replaces prior's leading system.
        let mut req_with = min_req(ResponsesInput::Text("q2".to_string()));
        req_with.instructions = Some("new sys".to_string());
        let er_with = build_engine_request(req_with, Some(prior.clone()));
        assert_eq!(er_with.messages[0].role, "system");
        assert_eq!(er_with.messages[0].content.as_deref(), Some("new sys"));
        assert_eq!(
            er_with.messages.iter().filter(|m| m.role == "system").count(),
            1
        );

        // New request WITHOUT instructions -> keeps prior's leading system.
        let req_without = min_req(ResponsesInput::Text("q2".to_string()));
        let er_without = build_engine_request(req_without, Some(prior));
        assert_eq!(er_without.messages[0].role, "system");
        assert_eq!(er_without.messages[0].content.as_deref(), Some("old sys"));
        assert_eq!(
            er_without.messages.iter().filter(|m| m.role == "system").count(),
            1
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_continuation_function_call_output_pairs_with_prior_tool_call() {
        let prior = vec![
            Message { role: "user".to_string(), content: Some("run f".to_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None },
            Message {
                role: "assistant".to_string(),
                content: None,
                content_parts: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".to_string(),
                    r#type: "function".to_string(),
                    function: FunctionCall { name: "f".to_string(), arguments: "{}".to_string() },
                }]),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
        ];
        let req = min_req(ResponsesInput::Items(vec![InputItem::FunctionCallOutput {
            call_id: "call_1".to_string(),
            output: "42".to_string(),
        }]));
        let er = build_engine_request(req, Some(prior));
        assert_eq!(er.messages.len(), 3);
        assert_eq!(er.messages[1].role, "assistant");
        assert_eq!(er.messages[1].tool_calls.as_ref().unwrap()[0].id, "call_1");
        assert_eq!(er.messages[2].role, "tool");
        assert_eq!(er.messages[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(er.messages[2].content.as_deref(), Some("42"));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_input_item_deserialize_variants() {
        // message with no role / content -> defaults
        let it: InputItem = serde_json::from_value(json!({"type": "message"})).unwrap();
        match it {
            InputItem::Message { role, content } => {
                assert_eq!(role, "user");
                assert_eq!(content.to_plain_text(), "");
            }
            other => panic!("expected Message, got {other:?}"),
        }
        // parts joined
        let it: InputItem = serde_json::from_value(json!({
            "type": "message", "role": "assistant",
            "content": [
                {"type": "input_text", "text": "ab"},
                {"type": "output_text", "text": "cd"}
            ]
        }))
        .unwrap();
        match it {
            InputItem::Message { role, content } => {
                assert_eq!(role, "assistant");
                assert_eq!(content.to_plain_text(), "abcd");
            }
            other => panic!("expected Message, got {other:?}"),
        }
        // function_call full and empty
        let it: InputItem = serde_json::from_value(json!({
            "type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"
        }))
        .unwrap();
        match it {
            InputItem::FunctionCall { call_id, name, arguments } => {
                assert_eq!((call_id.as_str(), name.as_str(), arguments.as_str()), ("c1", "f", "{}"));
            }
            other => panic!("expected FunctionCall, got {other:?}"),
        }
        let it: InputItem = serde_json::from_value(json!({"type": "function_call"})).unwrap();
        match it {
            InputItem::FunctionCall { call_id, name, arguments } => {
                assert!(call_id.is_empty() && name.is_empty() && arguments.is_empty());
            }
            other => panic!("expected FunctionCall, got {other:?}"),
        }
        // function_call_output: string, object, missing
        let it: InputItem = serde_json::from_value(json!({
            "type": "function_call_output", "call_id": "c1", "output": "42"
        }))
        .unwrap();
        match it {
            InputItem::FunctionCallOutput { call_id, output } => {
                assert_eq!((call_id.as_str(), output.as_str()), ("c1", "42"));
            }
            other => panic!("expected FunctionCallOutput, got {other:?}"),
        }
        let it: InputItem = serde_json::from_value(json!({
            "type": "function_call_output", "call_id": "c2", "output": {"a": 1}
        }))
        .unwrap();
        match it {
            InputItem::FunctionCallOutput { output, .. } => assert_eq!(output, "{\"a\":1}"),
            other => panic!("expected FunctionCallOutput, got {other:?}"),
        }
        let it: InputItem =
            serde_json::from_value(json!({"type": "function_call_output"})).unwrap();
        match it {
            InputItem::FunctionCallOutput { call_id, output } => {
                assert!(call_id.is_empty());
                assert!(output.is_empty());
            }
            other => panic!("expected FunctionCallOutput, got {other:?}"),
        }
        // reasoning
        let it: InputItem = serde_json::from_value(json!({"type": "reasoning"})).unwrap();
        assert!(matches!(it, InputItem::Reasoning));
        // unknown type -> Other
        let it: InputItem = serde_json::from_value(json!({"type": "future_kind", "x": 1})).unwrap();
        match it {
            InputItem::Other(v) => assert_eq!(v["x"], 1),
            other => panic!("expected Other, got {other:?}"),
        }
        // message content of a number -> Err
        let err = serde_json::from_value::<InputItem>(json!({"type": "message", "content": 5}));
        assert!(err.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tool_choice_deserialize_arms() {
        let p = |v: serde_json::Value| serde_json::from_value::<ResponsesToolChoice>(v);
        assert_eq!(p(json!("auto")).unwrap(), ResponsesToolChoice::Auto);
        assert_eq!(p(json!("none")).unwrap(), ResponsesToolChoice::None);
        assert_eq!(p(json!("required")).unwrap(), ResponsesToolChoice::Required);
        assert!(p(json!("bogus")).unwrap_err().to_string().contains("invalid tool_choice string `bogus`"));
        assert_eq!(
            p(json!({"type": "function", "name": "f"})).unwrap(),
            ResponsesToolChoice::Function { name: "f".to_string() }
        );
        assert!(p(json!({"name": "f"})).unwrap_err().to_string().contains("missing `type`"));
        assert!(p(json!({"type": "other", "name": "f"}))
            .unwrap_err()
            .to_string()
            .contains("must be `function`, got `other`"));
        assert!(p(json!({"type": "function"})).unwrap_err().to_string().contains("tool_choice.name"));
        assert!(p(json!(7)).unwrap_err().to_string().contains("must be a string"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_text_format_deserialize_arms() {
        let p = |v: serde_json::Value| serde_json::from_value::<TextFormat>(v);
        assert_eq!(p(json!({"type": "text"})).unwrap(), TextFormat::Text);
        assert_eq!(p(json!({"type": "json_object"})).unwrap(), TextFormat::JsonObject);
        assert_eq!(
            p(json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {"a": 1}}}))
                .unwrap(),
            TextFormat::JsonSchema { name: "n".to_string(), schema: json!({"a": 1}), strict: false }
        );
        assert_eq!(
            p(json!({"type": "json_schema",
                     "json_schema": {"name": "n", "schema": {}, "strict": true}}))
            .unwrap(),
            TextFormat::JsonSchema { name: "n".to_string(), schema: json!({}), strict: true }
        );
        assert!(p(json!("x")).unwrap_err().to_string().contains("must be an object"));
        assert!(p(json!({})).unwrap_err().to_string().contains("missing `type`"));
        assert!(p(json!({"type": "json_schema"}))
            .unwrap_err()
            .to_string()
            .contains("json_schema missing"));
        assert!(p(json!({"type": "json_schema", "json_schema": {"schema": {}}}))
            .unwrap_err()
            .to_string()
            .contains("json_schema.name missing"));
        assert!(p(json!({"type": "json_schema", "json_schema": {"name": "n"}}))
            .unwrap_err()
            .to_string()
            .contains("json_schema.schema missing"));
        assert!(p(json!({"type": "weird"})).unwrap_err().to_string().contains("invalid text.format.type `weird`"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/responses",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_collect_request_warnings_all_codes() {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "local",
            "input": [{"type": "future_kind", "k": 1}],
            "include": ["x"],
            "tools": [
                {"type": "function", "name": "t1", "strict": false},
                {"type": "function", "name": "t2", "strict": true}
            ]
        }))
        .unwrap();
        let w = collect_request_warnings(&req);
        let codes: Vec<&str> = w.iter().map(|x| x.code.as_str()).collect();
        assert_eq!(codes, vec!["include_ignored", "unsupported_tool_field", "unknown_input_item"]);
        assert_eq!(w[0].value, json!(["x"]));
        assert_eq!(w[1].value, json!({"tool": "t1", "field": "strict"}));
        assert_eq!(w[2].value["k"], 1);
    }
}
