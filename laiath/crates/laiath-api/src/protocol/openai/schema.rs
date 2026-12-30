// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level (schema
// validators / serde round-trips) and have no workload coupling —
// `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! OpenAI Chat Completions schema + LAIATH extensions.
//!
//! Design notes (see plan.md S1):
//! - `ChatCompletionRequest::thinking` is a custom field (ADR: locked).
//!   openai-python's SDK preserves it via `extra_body={"thinking": True}`.
//! - Per ADR-2, custom timings live at top-level `laiath_metrics`, not inside
//!   `usage`. The OpenAI `Usage` block stays standards-clean.
//! - `strip_think_spans` (ADR-5) removes `<think>...</think>` from prior
//!   assistant messages before re-templating, matching the Qwen reference
//!   Jinja. Unclosed `<think>` is dropped to end-of-string.

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Tool calling structures
// ---------------------------------------------------------------------------

/// Tool definition provided by client
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    #[serde(rename = "type")]
    pub tool_type: String,  // "function"
    pub function: ToolFunction,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolFunction {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,  // JSON Schema
    /// BFCL / OpenAI-completions-style tool defs may also carry a `response`
    /// schema describing the function's return value. Accepted and passed to
    /// the engine, but not rendered into the chat-template tools block (the
    /// engine renders `name`, `description` and `parameters`, as llama.cpp does).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response: Option<serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// OpenAI's newer field name for the same limit (`max_tokens` is
    /// deprecated upstream). Callers may send either; merged into
    /// `max_tokens` in the handler if `max_tokens` itself is absent.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Custom extension: Qwen-style `<think>...</think>` CoT control.
    /// Phase-5 (ADR-10): widened from `Option<bool>` to `Option<Thinking>`.
    /// Accepts: bool, "high"/"medium"/"low", integer token budget >= 1.
    #[serde(default, deserialize_with = "deserialize_thinking")]
    pub thinking: Option<Thinking>,
    /// vLLM/SGLang de-facto extension: `chat_template_kwargs.enable_thinking`.
    /// Parsed only — precedence against the top-level `thinking` field is
    /// resolved in the handler (see `openai::handler::default_thinking` and
    /// the effective-thinking merge ahead of `EngineRequest::from(req)`).
    /// `#[serde(default)]` and the absence of `deny_unknown_fields` on
    /// `ChatTemplateKwargs` mean unrecognised sibling keys are ignored.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// OpenAI-standard top-level `reasoning_effort`; wins over
    /// `chat_template_kwargs.reasoning_effort`. Forwarded verbatim as the
    /// `engine.reasoning_effort` extras KV; the chat template validates it.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Accepted and ignored in v1 (see plan S5).
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub stop: Option<serde_json::Value>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Scheduling priority: 0 high, 1 normal (used when absent), 2 low; other values are a 400.
    #[serde(default, deserialize_with = "crate::protocol::priority::de_priority")]
    pub priority: Option<u8>,
    #[serde(default)]
    pub user: Option<String>,
    /// Tool definitions (Phase 4)
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    /// Tool choice strategy (Phase 4)
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// OpenAI `parallel_tool_calls`. Defaults to `true` when unset. When
    /// `false`, a grammar-constrained (tool_choice=required|named) request
    /// is forced to emit exactly one tool_call block.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    /// OpenAI `top_logprobs` (0..=20). Requires `logprobs: true`. Number of
    /// most-likely alternative tokens to return per position, each with its
    /// log-probability.
    #[serde(default)]
    pub top_logprobs: Option<u8>,
    #[serde(default)]
    pub logit_bias: Option<serde_json::Value>,
    /// OpenAI structured-outputs control: forces the model to emit a
    /// response matching a given JSON schema (or plain JSON object).
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// LAIATH extension — namespaced engine knobs threaded through to
    /// the cdylib's `REngineRequest::extras`. Accepted keys today
    /// (case-sensitive):
    ///   * `engine.disable_mtp` — `"1"` / `"true"` / `"yes"` / `"y"`
    ///     skips MTP scratch acquire and runs AR-only for this request.
    ///   * `engine.disable_radix` — same truthy parsing; bypasses the
    ///     radix prefix tree (no `match_prefix_and_lock`, no insert).
    ///
    /// Unknown keys are forwarded to the engine; non-engine namespaces
    /// (e.g. `grammar.*` produced by the surface itself) take
    /// precedence — see `engine::merge_request_extras`.
    #[serde(
        default,
        deserialize_with = "super::execution_plan::de_client_extras"
    )]
    pub extras: Option<std::collections::HashMap<String, String>>,
    /// LAIATH extension — raw agent execution plan (parsed by
    /// `execution_plan::parse`). Reserved plan keys in client `extras` are
    /// stripped at deserialization.
    #[serde(
        default,
        deserialize_with = "super::execution_plan::de_raw_plan"
    )]
    pub execution_plan: Option<serde_json::Value>,
    /// LAIATH extension — advisory prompt-offset hint
    /// `{"message_index": u32, "byte_offset": u64}`; parsed in
    /// `EngineRequest::from`, malformed values are ignored.
    #[serde(default)]
    pub prompt_offset_hint: Option<serde_json::Value>,
    /// LAIATH extension — advisory prompt snapshot points, an array of at most
    /// four `{"message_index", "byte_offset"}` or `{"at": "end"}` entries, each
    /// with optional `"pin"` (`"hard"` default, `"none"`). Wins over
    /// `prompt_offset_hint`; parsed in `EngineRequest::from`, a malformed array
    /// is ignored whole.
    #[serde(default)]
    pub prompt_offset_hints: Option<serde_json::Value>,
    /// LAIATH extension — `true` asks for one extra Gemma 4 SWA snapshot at the tail
    /// of the prompt (page-aligned), finer than the 2048-token grid snapshots the
    /// engine already stores, so the next turn can reuse almost the whole prefix.
    /// It takes one slot of the tip pool. Missing or any non-`true` value = no tail
    /// snapshot; parsed in `EngineRequest::from`.
    #[serde(default)]
    pub prompt_tail_snapshot: Option<serde_json::Value>,
}

/// `chat_template_kwargs` object (vLLM/SGLang/OVMS de-facto shape). Only
/// `enable_thinking` is recognised today; other sibling keys are ignored
/// (no `deny_unknown_fields`).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

impl ChatCompletionRequest {
    /// Effective `reasoning_effort`: top-level wins over
    /// `chat_template_kwargs.reasoning_effort`.
    pub fn effective_reasoning_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref().or_else(|| {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.reasoning_effort.as_deref())
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    /// Vision content-part list (Phase 5a). Populated only when the wire
    /// `content` was an OpenAI-style array (`[{"type":"text",...},
    /// {"type":"image_url",...}]`); `None` for the plain-string shape.
    /// `content` above is kept byte-compatible with pre-vision callers,
    /// derived as the flattened text of this list (see
    /// [`Message::text`]). Phase 5b's engine-facing call site uses
    /// [`Message::parts`] to get image data.
    pub content_parts: Option<Vec<ContentPart>>,
    /// Present when this message is an assistant turn carrying tool calls.
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Present when this message is a `role: "tool"` follow-up.
    pub tool_call_id: Option<String>,
    /// Optional `name` field (used by some OpenAI clients for tool messages).
    pub name: Option<String>,
    /// Assistant reasoning from the wire; folded into content only for archs
    /// where `tool_support::folds_reasoning_content` is true.
    pub reasoning_content: Option<String>,
}

impl Message {
    /// All text parts, concatenated. For plain-string `content` this is
    /// exactly `content` (matching every existing call site's semantics of
    /// `msg.content` -- pre-vision behaviour preserved byte-for-byte). For
    /// content-part arrays, the `Text` parts are joined with no separator
    /// (mirrors `MessageContent::to_plain_text` on the Anthropic side).
    pub fn text(&self) -> Option<String> {
        if let Some(parts) = &self.content_parts {
            let joined: String = parts
                .iter()
                .filter_map(|p| match p {
                    ContentPart::Text(t) => Some(t.as_str()),
                    ContentPart::Image { .. }
                    | ContentPart::ImageUrl { .. }
                    | ContentPart::Video { .. } => None,
                })
                .collect();
            Some(joined)
        } else {
            self.content.clone()
        }
    }

    /// Full content-part list for vision-aware call sites (Phase 5b). Empty
    /// when this message never carried an array-shaped `content` (i.e. the
    /// legacy plain-string form).
    pub fn parts(&self) -> &[ContentPart] {
        match &self.content_parts {
            Some(p) => p.as_slice(),
            None => &[],
        }
    }
}

/// One element of an OpenAI-style `content` array.
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    Text(String),
    Image { data: Vec<u8>, mime: String },
    /// A remote `http(s)://` image URL captured verbatim at parse time
    /// (issue #1037). Parsing is a pure/sync operation — no network I/O
    /// happens here (axum's `Json<...>` extractor deserializes
    /// synchronously before the async handler body runs). The handler's
    /// async stage resolves every `ImageUrl` into `ContentPart::Image`
    /// (SSRF-guarded fetch, see `crate::image_fetch`) or rejects the
    /// request with a 400 before it ever reaches the engine translation
    /// layer -- `ImageUrl` must never survive to `build_engine_request`.
    ImageUrl { url: String },
    /// LAIATH custom `video_frames` part: an ordered list of already-extracted
    /// encoded frame images plus source-video metadata (defaults applied at
    /// parse time: fps 24.0, indices `0..n`, total `max+1`).
    Video { frames: Vec<Vec<u8>>, fps: f64, frames_indices: Vec<u32>, total_num_frames: u32 },
}

/// Manual `Deserialize` for `Message`: `content` accepts either the legacy
/// plain string or an OpenAI content-part array. Written by hand (rather
/// than `#[serde(untagged)]` on a helper enum) because the array case must
/// populate two sibling fields (`content` as flattened text, `content_parts`
/// as the structured list) from one wire field -- an untagged enum can't
/// project into two struct fields, so a `Deserialize for Message` visitor is
/// the natural fit here. String-content requests are byte-for-byte
/// unaffected: they hit the `Value::String` branch exactly as the old
/// `#[derive(Deserialize)]` + `Option<String>` did.
impl<'de> Deserialize<'de> for Message {
    fn deserialize<D>(de: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error as _;

        #[derive(Deserialize)]
        struct RawMessage {
            role: String,
            #[serde(default)]
            content: Option<serde_json::Value>,
            #[serde(default)]
            tool_calls: Option<Vec<ToolCall>>,
            #[serde(default)]
            tool_call_id: Option<String>,
            #[serde(default)]
            name: Option<String>,
            #[serde(default)]
            reasoning_content: Option<String>,
        }

        let raw = RawMessage::deserialize(de)?;
        let (content, content_parts) = match raw.content {
            None => (None, None),
            Some(serde_json::Value::Null) => (None, None),
            Some(serde_json::Value::String(s)) => (Some(s), None),
            Some(serde_json::Value::Array(items)) => {
                let parts = items
                    .into_iter()
                    .map(parse_content_part)
                    .collect::<Result<Vec<ContentPart>, D::Error>>()?;
                let text: String = parts
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text(t) => Some(t.as_str()),
                        ContentPart::Image { .. }
                        | ContentPart::ImageUrl { .. }
                        | ContentPart::Video { .. } => None,
                    })
                    .collect();
                (Some(text), Some(parts))
            }
            Some(other) => {
                return Err(D::Error::custom(format!(
                    "message.content must be a string, array, or null; got {other}"
                )));
            }
        };

        Ok(Message {
            role: raw.role,
            content,
            content_parts,
            tool_calls: raw.tool_calls,
            tool_call_id: raw.tool_call_id,
            name: raw.name,
            reasoning_content: raw.reasoning_content,
        })
    }
}

/// Fold an assistant turn's `reasoning_content` into a leading `<think>`
/// block of its content (templates that read `reasoning_content` split the
/// same text back out on `</think>`). Returns the folded clone, or `None`
/// when the message needs no fold.
pub fn fold_reasoning_content(m: &Message) -> Option<Message> {
    let r = m.reasoning_content.as_deref().filter(|r| !r.is_empty())?;
    let inline = m.content.as_deref().is_some_and(|c| c.contains("</think>"));
    if m.role != "assistant" || inline {
        return None;
    }
    let mut out = m.clone();
    let think = format!("<think>\n{r}\n</think>\n\n");
    out.content = Some(format!("{think}{}", m.content.clone().unwrap_or_default()));
    if let Some(parts) = out.content_parts.as_mut() {
        parts.insert(0, ContentPart::Text(think));
    }
    Some(out)
}

/// Parse one element of an OpenAI content-part array.
/// Supported shapes:
///   - `{"type":"text","text":"..."}`
///   - `{"type":"image_url","image_url":{"url":"data:<mime>;base64,<data>"}}`
///   - `{"type":"image_url","image_url":{"url":"http(s)://..."}}`
///
/// `image_url.url` values with an `http`/`https` scheme (issue #1037) are
/// captured verbatim as `ContentPart::ImageUrl` -- no network I/O happens
/// during parsing (this function must stay pure/sync; axum's `Json<...>`
/// extractor runs before the async handler body). The handler resolves
/// `ImageUrl` into `ContentPart::Image` via an SSRF-guarded fetch
/// (`crate::image_fetch`) before the request reaches the engine. Any other
/// scheme is rejected here.
fn parse_content_part<E: serde::de::Error>(v: serde_json::Value) -> Result<ContentPart, E> {
    let obj = v
        .as_object()
        .ok_or_else(|| E::custom("content part must be an object"))?;
    let ty = obj
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or_else(|| E::custom("content part missing `type` string"))?;
    match ty {
        "text" => {
            let text = obj
                .get("text")
                .and_then(|t| t.as_str())
                .ok_or_else(|| E::custom("content part type=text missing `text` string"))?;
            Ok(ContentPart::Text(text.to_string()))
        }
        "image_url" => {
            let url = obj
                .get("image_url")
                .and_then(|iu| iu.get("url"))
                .and_then(|u| u.as_str())
                .ok_or_else(|| {
                    E::custom("content part type=image_url missing `image_url.url` string")
                })?;
            if url.starts_with("http://") || url.starts_with("https://") {
                return Ok(ContentPart::ImageUrl { url: url.to_string() });
            }
            let (mime, data) = parse_data_url(url).map_err(E::custom)?;
            Ok(ContentPart::Image { data, mime })
        }
        "video_frames" => parse_video_frames(obj.get("video_frames")),
        other => Err(E::custom(format!(
            "unsupported content part type `{other}`; expected `text`, `image_url` or \
             `video_frames`"
        ))),
    }
}

/// Maximum frames in one `video_frames` part (HF `max_frames`).
const MAX_VIDEO_FRAMES: usize = 768;

/// Parse and validate the body of a `video_frames` content part.
fn parse_video_frames<E: serde::de::Error>(
    body: Option<&serde_json::Value>,
) -> Result<ContentPart, E> {
    let body = body.and_then(|b| b.as_object()).ok_or_else(|| {
        E::custom("content part type=video_frames missing `video_frames` object")
    })?;
    let frames_json = body
        .get("frames")
        .and_then(|f| f.as_array())
        .filter(|f| (1..=MAX_VIDEO_FRAMES).contains(&f.len()))
        .ok_or_else(|| E::custom("video_frames.frames must hold 1..=768 frames"))?;
    let mut frames = Vec::with_capacity(frames_json.len());
    for (i, f) in frames_json.iter().enumerate() {
        let url = f
            .as_str()
            .filter(|u| u.starts_with("data:"))
            .ok_or_else(|| E::custom(format!("video_frames.frames[{i}] must be a data: URL")))?;
        let (_mime, data) = parse_data_url(url)
            .map_err(|e| E::custom(format!("video_frames.frames[{i}]: {e}")))?;
        frames.push(data);
    }
    let n = frames.len();
    let fps = match body.get("fps") {
        None | Some(serde_json::Value::Null) => 24.0,
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite() && *f > 0.0)
            .ok_or_else(|| E::custom("video_frames.fps must be a positive number"))?,
    };
    let idx_err = || E::custom("video_frames.frames_indices must be non-decreasing with one entry per frame");
    let frames_indices: Vec<u32> = match body.get("frames_indices") {
        None | Some(serde_json::Value::Null) => (0..n as u32).collect(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(idx_err)?;
            let mut out = Vec::with_capacity(arr.len());
            for x in arr {
                let u = x
                    .as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .ok_or_else(idx_err)?;
                out.push(u);
            }
            out
        }
    };
    if frames_indices.len() != n || frames_indices.windows(2).any(|w| w[1] < w[0]) {
        return Err(idx_err());
    }
    let min_total = frames_indices.last().map_or(0, |m| m.saturating_add(1));
    let total_num_frames = match body.get("total_num_frames") {
        None | Some(serde_json::Value::Null) => min_total,
        Some(v) => v
            .as_u64()
            .and_then(|u| u32::try_from(u).ok())
            .filter(|t| *t >= min_total)
            .ok_or_else(|| E::custom("video_frames.total_num_frames must exceed every frame index"))?,
    };
    Ok(ContentPart::Video { frames, fps, frames_indices, total_num_frames })
}

/// True when a request-body parse error came from `parse_video_frames` (each of its messages starts
/// with `video_frames.` or `content part type=video_frames `, after the serde path's `": "`): the
/// C-API answers those with HTTP 400 `invalid_request_error`, not axum's 422 for data errors.
pub(crate) fn is_video_frames_error(msg: &str) -> bool {
    msg.split(": ")
        .any(|s| s.starts_with("video_frames.") || s.starts_with("content part type=video_frames "))
}

/// Parse a `data:<mime>;base64,<payload>` URL into `(mime, decoded_bytes)`.
/// `http`/`https` URLs are handled by the caller before this function runs
/// (see `parse_content_part`). Any other scheme (e.g. `ftp://`) is rejected.
fn parse_data_url(url: &str) -> Result<(String, Vec<u8>), String> {
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        format!(
            "image_url.url must be a `data:` URL (base64-inline) or an `http(s)://` URL; got \
             scheme in `{}`",
            url.split(':').next().unwrap_or(url)
        )
    })?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or_else(|| "image_url.url data: URL missing `,` payload separator".to_string())?;
    let mime = header
        .strip_suffix(";base64")
        .ok_or_else(|| "image_url.url data: URL must be `;base64` encoded".to_string())?
        .to_string();
    if mime.is_empty() {
        return Err("image_url.url data: URL missing a mime type before `;base64`".to_string());
    }
    use base64::Engine as _;
    let data = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| format!("image_url.url base64 payload invalid: {e}"))?;
    Ok((mime, data))
}

// ---------------------------------------------------------------------------
// Tool-call types (ADR-2 / ADR-3 / ADR-8)
// ---------------------------------------------------------------------------

/// A single tool call emitted by the assistant turn. OpenAI shape:
/// ```json
/// {"id":"call_abc","type":"function","function":{"name":"f","arguments":"{...}"}}
/// ```
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded string of the arguments object (per OpenAI spec).
    /// A request may also carry the arguments as a JSON object (HF
    /// `apply_chat_template` shape); it is re-encoded to its JSON string.
    #[serde(deserialize_with = "deserialize_arguments")]
    pub arguments: String,
}

/// `function.arguments` on input: a string is taken as is; any other JSON
/// value (an object in practice) is encoded with `serde_json::to_string`
/// (`preserve_order` keeps the client's key order).
fn deserialize_arguments<'de, D>(de: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match serde_json::Value::deserialize(de)? {
        serde_json::Value::String(s) => Ok(s),
        other => serde_json::to_string(&other).map_err(serde::de::Error::custom),
    }
}

/// Streaming delta for a single tool call.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub r#type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<FunctionCallDelta>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionCallDelta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

/// OpenAI `tool_choice` field. Four shapes (from spec):
///   - `"none"` -- model may not call any tool
///   - `"auto"` -- model chooses (default when `tools` set)
///   - `"required"` -- model MUST call at least one tool
///   - `{"type":"function","function":{"name":"X"}}` -- model MUST call `X`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function { name: String },
}

impl Serialize for ToolChoice {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        match self {
            ToolChoice::None => ser.serialize_str("none"),
            ToolChoice::Auto => ser.serialize_str("auto"),
            ToolChoice::Required => ser.serialize_str("required"),
            ToolChoice::Function { name } => {
                let mut outer = ser.serialize_struct("ToolChoice", 2)?;
                outer.serialize_field("type", "function")?;
                #[derive(Serialize)]
                struct Inner<'a> {
                    name: &'a str,
                }
                outer.serialize_field("function", &Inner { name })?;
                outer.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for ToolChoice {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let v = serde_json::Value::deserialize(de)?;
        match &v {
            serde_json::Value::String(s) => match s.as_str() {
                "none" => Ok(ToolChoice::None),
                "auto" => Ok(ToolChoice::Auto),
                "required" => Ok(ToolChoice::Required),
                other => Err(D::Error::custom(format!(
                    "invalid tool_choice string `{other}`; expected `none|auto|required` or a function object"
                ))),
            },
            serde_json::Value::Object(map) => {
                let ty = map
                    .get("type")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| D::Error::custom("tool_choice object missing `type` string"))?;
                if ty != "function" {
                    return Err(D::Error::custom(format!(
                        "tool_choice object `type` must be `function`, got `{ty}`"
                    )));
                }
                let func = map
                    .get("function")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| D::Error::custom("tool_choice object missing `function` object"))?;
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| D::Error::custom("tool_choice.function.name missing or non-string"))?
                    .to_string();
                Ok(ToolChoice::Function { name })
            }
            _ => Err(D::Error::custom(
                "tool_choice must be a string (`none|auto|required`) or an object",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// ResponseFormat (OpenAI structured outputs)
// ---------------------------------------------------------------------------

/// Client request for `response_format`. Three flavours:
///   - `{"type":"text"}` — no-op (free-form output)
///   - `{"type":"json_object"}` — output must be a valid JSON object
///   - `{"type":"json_schema","json_schema":{"name":..., "schema":..., "strict":bool}}`
///     — output must match the given JSON schema
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: serde_json::Value,
        strict: bool,
    },
}

impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let v = serde_json::Value::deserialize(de)?;
        let obj = v
            .as_object()
            .ok_or_else(|| D::Error::custom("response_format must be an object"))?;
        let ty = obj
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| D::Error::custom("response_format missing `type` string"))?;
        match ty {
            "text" => Ok(ResponseFormat::Text),
            "json_object" => Ok(ResponseFormat::JsonObject),
            "json_schema" => {
                let js = obj
                    .get("json_schema")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        D::Error::custom("response_format.json_schema missing or not an object")
                    })?;
                let name = js
                    .get("name")
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| {
                        D::Error::custom("response_format.json_schema.name missing or non-string")
                    })?
                    .to_string();
                let schema = js
                    .get("schema")
                    .cloned()
                    .ok_or_else(|| D::Error::custom("response_format.json_schema.schema missing"))?;
                let strict = js.get("strict").and_then(|b| b.as_bool()).unwrap_or(false);
                Ok(ResponseFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                })
            }
            other => Err(D::Error::custom(format!(
                "invalid response_format.type `{other}`; expected `text`, `json_object`, or `json_schema`"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Non-streaming response
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    pub laiath_metrics: LaiathMetrics,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: ResponseMessage,
    pub finish_reason: FinishReason,
    /// OpenAI per-token log-probabilities (#512). Present only when the
    /// request set `logprobs: true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
}

// ---------------------------------------------------------------------------
// OpenAI logprobs wire objects (#512). Exact OpenAI field names: `token`,
// `logprob`, `bytes`, `top_logprobs`.
// ---------------------------------------------------------------------------

/// One alternative `(token, logprob)` candidate in a position's top list.
#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    pub token: String,
    pub logprob: f32,
    /// UTF-8 bytes of `token` (OpenAI emits this; `null` allowed).
    pub bytes: Option<Vec<u8>>,
}

/// Log-probability for a single chosen content token, plus its top-k
/// alternatives.
#[derive(Debug, Clone, Serialize)]
pub struct ContentLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogprob>,
}

/// OpenAI `choices[].logprobs` object: `{ content: [...] }`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Logprobs {
    pub content: Vec<ContentLogprob>,
}

#[derive(Debug, Serialize)]
pub struct ResponseMessage {
    pub role: &'static str,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Tool calls made by assistant
    /// Tool calls emitted by the assistant turn (ADR-2).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

// ---------------------------------------------------------------------------
// Streaming chunk
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChoiceDelta>,
    /// Streaming `usage` field with three serialization states (GAP-1).
    /// See [`UsageField`]. `Omit` skips the field entirely (default, byte-
    /// identical to the pre-include_usage wire); `Null` emits an explicit
    /// `"usage": null`; `Set(u)` emits the populated object.
    #[serde(skip_serializing_if = "UsageField::is_omit")]
    pub usage: UsageField,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub laiath_metrics: Option<LaiathMetrics>,
}

/// Three-state serialization control for `ChatCompletionChunk.usage` (GAP-1,
/// OpenAI `stream_options.include_usage` parity):
///   - `Omit`   — field is absent from the wire (default; include_usage off).
///   - `Null`   — field is present with JSON `null` (every content/finish
///     chunk when include_usage on, matching sglang/vllm).
///   - `Set(u)` — field is present with the populated usage object (the
///     trailing usage-only chunk, and the finish chunk when include_usage off).
#[derive(Debug, Clone, Default)]
pub enum UsageField {
    #[default]
    Omit,
    Null,
    Set(Usage),
}

impl UsageField {
    /// `true` only for `Omit` — drives `skip_serializing_if` so the field is
    /// dropped from the wire in the default (include_usage-off) case.
    pub fn is_omit(&self) -> bool {
        matches!(self, UsageField::Omit)
    }
}

impl Serialize for UsageField {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        match self {
            // `Omit` is filtered out by `skip_serializing_if`; reaching the
            // serializer means the caller bypassed the skip — emit null
            // rather than panic so the wire stays well-formed.
            UsageField::Omit | UsageField::Null => ser.serialize_none(),
            UsageField::Set(u) => u.serialize(ser),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ChoiceDelta {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<FinishReason>,
    /// OpenAI streaming per-token log-probabilities (#512). Present only when
    /// the request set `logprobs: true` and this chunk carries content.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<Logprobs>,
}

#[derive(Debug, Default, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Streaming tool-call delta fragments (ADR-3 / ADR-8).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

// ---------------------------------------------------------------------------
// Usage + LAIATH metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
    /// LAIATH extension: speculation route the request took (`spec`, `ar`, `df2_batch`); qwen4moe only,
    /// omitted for every other model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<String>,
    /// LAIATH extension: why the request took `route` (`ok`, `images`, `grammar`, `igpu_no_ragged`, ...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LaiathMetrics {
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub decode_tps: f64,
    /// 2026-05-26 — System-level decode throughput observed during this
    /// request's decode phase. `decode_tps_sys = sys_decode_tokens /
    /// (sys_decode_active_ms / 1000)`. When 4 sessions ride one
    /// batched kernel call, the call's wall-clock counts ONCE in the
    /// denominator. This is the right number for a "what is the engine
    /// achieving system-wide?" question; per-request `decode_tps` only
    /// reflects this slot's slice.
    pub decode_tps_sys: f64,
    pub sys_decode_active_ms: u64,
    pub sys_decode_tokens: u64,
    pub server_ttft_ms: u64,
    pub finish_reason_detail: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_tokens: Option<u32>,
    /// Actual prefill tokens = `prompt_tokens - cached_tokens` (oMLX convention).
    /// Excludes KV cache hits from the prefill-TPS denominator so cross-engine
    /// comparisons stay honest. Added for issue #74.
    pub actual_prefill_tokens: u32,
    /// `cached_tokens / prompt_tokens` in [0.0, 1.0]. 0.0 when no prompt.
    pub cache_efficiency: f32,
    /// Global expert-cache hit rate at response time, in [0.0, 1.0]. 0.0
    /// for non-MoE models or when the cache has not yet seen any lookups.
    pub expert_cache_hit_rate: f32,
    /// Per-request feature activation trace (M1-M6).
    #[cfg_attr(not(feature = "sycl"), serde(skip))]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<serde_json::Value>,
    /// Soft warnings surfaced to the caller (ADR-ANTH-5). Omitted when empty
    /// so the OpenAI wire shape stays byte-identical to the pre-warning form.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub warnings: Vec<Warning>,
    /// Process-wide TTFT/ITL histogram snapshot (Plan v3 C5b / Policy P4).
    /// Optional + skipped when None so legacy responses stay byte-identical.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub histograms: Option<crate::engine_metrics::HistogramSnapshot>,
}

/// A single soft warning attached to `LaiathMetrics.warnings[]`.
#[derive(Debug, Clone, Serialize)]
pub struct Warning {
    pub code: String,
    pub value: serde_json::Value,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
    /// Assistant turn closed on `</tool_call>` (ADR-2). Serializes as `"tool_calls"`.
    ToolCalls,
    /// Engine halted the turn on a content-safety trigger. Serializes as
    /// `"content_filter"` (OpenAI parity).
    ContentFilter,
    /// Engine could not allocate KV/GDN resources to run the request (pool
    /// exhausted). #494 follow-up: an ERROR outcome, surfaced as a 503-class
    /// capacity error by the handler — never as a successful completion.
    CapacityExhausted,
    /// (#580) A decode/prefill step failed — request did NOT complete
    /// normally. Distinct from `Length`. Serializes as `"error"`.
    Error,
    /// The request was rejected at admission as malformed (explicit
    /// `max_tokens` + prompt exceeds the server `max_ctx`). Surfaced by the
    /// handler as a 400 `invalid_request_error`; never serialized on a
    /// successful completion. Serializes as `"invalid_request"` only on the
    /// defensive streaming-error path (headers already flushed).
    InvalidRequest,
}

impl FinishReason {
    pub fn as_detail(&self) -> &'static str {
        match self {
            Self::Stop => "natural_eos",
            Self::Length => "max_tokens_reached",
            Self::Cancelled => "client_disconnected",
            Self::ToolCalls => "tool_calls_emitted",
            Self::ContentFilter => "content_filtered",
            Self::CapacityExhausted => "capacity_exhausted",
            Self::Error => "decode_step_failed",
            Self::InvalidRequest => "invalid_request",
        }
    }
}

// ---------------------------------------------------------------------------
// /v1/models
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub owned_by: &'static str,
}

// ---------------------------------------------------------------------------
// Request normalisation helpers
// ---------------------------------------------------------------------------

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Strip every `<think>...</think>` span from `s` (non-greedy). An unclosed
/// `<think>` is dropped from its offset to the end of the string.
pub fn strip_think_spans(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    loop {
        match rest.find(THINK_OPEN) {
            Some(start) => {
                out.push_str(&rest[..start]);
                let after_open = &rest[start + THINK_OPEN.len()..];
                match after_open.find(THINK_CLOSE) {
                    Some(end) => {
                        rest = &after_open[end + THINK_CLOSE.len()..];
                    }
                    None => return out,
                }
            }
            None => {
                out.push_str(rest);
                return out;
            }
        }
    }
}

/// Normalise request messages: for every assistant message, strip any
/// `<think>...</think>` spans before feeding the history back into
/// `apply_chat_template`. Leaves user/system/tool messages untouched.
pub fn normalise_history(messages: &mut [Message]) {
    for m in messages.iter_mut() {
        if m.role == "assistant" {
            if let Some(content) = &m.content {
                if content.contains(THINK_OPEN) {
                    m.content = Some(strip_think_spans(content));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tool helpers for engine
// ---------------------------------------------------------------------------

pub fn serialise_tools_json(tools: Option<&Vec<Tool>>) -> Vec<String> {
    let Some(tools_vec) = tools else {
        return Vec::new();
    };
    tools_vec
        .iter()
        .filter_map(|t| serde_json::to_string(t).ok())
        .collect()
}

pub fn parse_tool_choice(tc: Option<&serde_json::Value>) -> ToolChoice {
    let Some(v) = tc else { return ToolChoice::Auto };
    if let Some(s) = v.as_str() {
        return match s {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        };
    }
    if let Some(obj) = v.as_object() {
        if let Some(func) = obj.get("function").and_then(|f| f.as_object()) {
            if let Some(name) = func.get("name").and_then(|n| n.as_str()) {
                return ToolChoice::Function { name: name.to_string() };
            }
        }
    }
    ToolChoice::Auto
}

// ---------------------------------------------------------------------------
// Thinking enum (Phase-5, ADR-10)
// ---------------------------------------------------------------------------

/// Per-request thinking control. Backward-compatible with `Option<bool>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(untagged)]
pub enum Thinking {
    Off,
    On,
    Budget(ThinkingBudget),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingBudget {
    High,
    Medium,
    Low,
    Tokens(u32),
}

const MAX_THINKING_TOKENS: u32 = 8192;

impl Thinking {
    pub fn is_enabled(&self) -> bool {
        !matches!(self, Thinking::Off)
    }

    pub fn budget_tokens(&self) -> Option<u32> {
        match self {
            Thinking::Off | Thinking::On => None,
            Thinking::Budget(b) => Some(b.to_tokens()),
        }
    }
}

impl ThinkingBudget {
    pub fn to_tokens(&self) -> u32 {
        match self {
            ThinkingBudget::High => std::env::var("LAIATH_THINKING_BUDGET_HIGH")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(2048),
            ThinkingBudget::Medium => std::env::var("LAIATH_THINKING_BUDGET_MEDIUM")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(512),
            ThinkingBudget::Low => std::env::var("LAIATH_THINKING_BUDGET_LOW")
                .ok().and_then(|v| v.parse().ok()).unwrap_or(128),
            ThinkingBudget::Tokens(n) => *n,
        }
    }
}

fn deserialize_thinking<'de, D>(de: D) -> Result<Option<Thinking>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error as _;
    let v = Option::<serde_json::Value>::deserialize(de)?;
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(b) = v.as_bool() {
        return Ok(Some(if b { Thinking::On } else { Thinking::Off }));
    }
    if let Some(s) = v.as_str() {
        return match s {
            "high" => Ok(Some(Thinking::Budget(ThinkingBudget::High))),
            "medium" => Ok(Some(Thinking::Budget(ThinkingBudget::Medium))),
            "low" => Ok(Some(Thinking::Budget(ThinkingBudget::Low))),
            other => Err(D::Error::custom(format!(
                "invalid thinking value `{other}`; expected true/false/\"high\"/\"medium\"/\"low\"/integer"
            ))),
        };
    }
    if let Some(n) = v.as_u64() {
        if n == 0 {
            return Err(D::Error::custom("invalid_thinking_budget: zero tokens"));
        }
        if n > MAX_THINKING_TOKENS as u64 {
            return Err(D::Error::custom(format!(
                "invalid_thinking_budget: {n} exceeds maximum {MAX_THINKING_TOKENS}"
            )));
        }
        return Ok(Some(Thinking::Budget(ThinkingBudget::Tokens(n as u32))));
    }
    if v.is_i64() {
        return Err(D::Error::custom("invalid thinking value: negative integers not allowed"));
    }
    Err(D::Error::custom(format!(
        "invalid thinking value: expected bool/string/integer, got {v}"
    )))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn video_frames_parse_defaults_and_rejections() {
        let png = "data:image/png;base64,AAAA";
        let parse = |vf: serde_json::Value| {
            serde_json::from_value::<Message>(json!({"role":"user","content":[
                {"type":"video_frames","video_frames":vf}]}))
        };
        let err = |vf: serde_json::Value| parse(vf).unwrap_err().to_string();

        // Defaults.
        let m = parse(json!({"frames":[png, png, png]})).unwrap();
        assert_eq!(
            m.parts(),
            &[ContentPart::Video {
                frames: vec![vec![0u8; 3]; 3],
                fps: 24.0,
                frames_indices: vec![0, 1, 2],
                total_num_frames: 3,
            }]
        );
        assert_eq!(m.text().as_deref(), Some(""));
        // Explicit metadata.
        let m = parse(json!({"frames":[png, png],"fps":29.97,"frames_indices":[0,9],
            "total_num_frames":100}))
        .unwrap();
        assert_eq!(
            m.parts(),
            &[ContentPart::Video {
                frames: vec![vec![0u8; 3]; 2],
                fps: 29.97,
                frames_indices: vec![0, 9],
                total_num_frames: 100,
            }]
        );
        // Rejections.
        let many: Vec<&str> = vec![png; 769];
        for bad in [json!({"frames":[]}), json!({"frames":many}), json!({})] {
            assert!(err(bad).contains("video_frames.frames must hold 1..=768 frames"));
        }
        assert!(err(json!({"frames":["http://h/x.png"]}))
            .contains("video_frames.frames[0] must be a data: URL"));
        assert!(err(json!({"frames":[png, 5]}))
            .contains("video_frames.frames[1] must be a data: URL"));
        assert!(err(json!({"frames":[png, "data:image/png;base64,!!!"]}))
            .contains("video_frames.frames[1]: image_url.url base64 payload invalid"));
        for bad in [json!({"frames":[png,png],"frames_indices":[0]}),
                    json!({"frames":[png,png],"frames_indices":[3,1]})] {
            assert!(err(bad).contains(
                "video_frames.frames_indices must be non-decreasing with one entry per frame"));
        }
        for fps in [json!(0), json!(-1.0), json!("x")] {
            assert!(err(json!({"frames":[png],"fps":fps}))
                .contains("video_frames.fps must be a positive number"));
        }
        assert!(err(json!({"frames":[png,png],"frames_indices":[0,5],"total_num_frames":5}))
            .contains("video_frames.total_num_frames must exceed every frame index"));
        // Unknown type message lists video_frames.
        let e = serde_json::from_value::<Message>(
            json!({"role":"user","content":[{"type":"audio"}]}))
        .unwrap_err()
        .to_string();
        assert!(e.contains("video_frames"));
        // is_video_frames_error: every video_frames rejection above is one (HTTP 400 at the route);
        // the unknown-type and image_url messages are not (they keep axum's 422).
        assert!(!is_video_frames_error(&e), "{e}");
        let video_errs = [
            err(json!({"frames":[]})),
            err(json!({"frames":["http://h/x.png"]})),
            err(json!({"frames":[png, "data:image/png;base64,!!!"]})),
            err(json!({"frames":[png,png],"frames_indices":[0]})),
            err(json!({"frames":[png],"fps":0})),
            err(json!({"frames":[png,png],"frames_indices":[0,5],"total_num_frames":5})),
            serde_json::from_value::<Message>(json!({"role":"user","content":[{"type":"video_frames"}]}))
                .unwrap_err()
                .to_string(),
        ];
        for v in &video_errs {
            assert!(is_video_frames_error(v), "{v}");
            assert!(is_video_frames_error(&format!(
                "Failed to deserialize the JSON body into the target type: messages[0]: {v}")), "{v}");
        }
        let img = serde_json::from_value::<Message>(json!({"role":"user","content":[
            {"type":"image_url","image_url":{"url":"ftp://h/video_frames.png"}}]}))
        .unwrap_err()
        .to_string();
        assert!(!is_video_frames_error(&img), "{img}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn execution_plan_null_is_structure_error() {
        let null: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"m","messages":[],"execution_plan":null}"#).unwrap();
        assert_eq!(null.execution_plan, Some(serde_json::Value::Null));
        assert!(crate::protocol::openai::execution_plan::parse(null.execution_plan.as_ref().unwrap()).is_err());
        let absent: ChatCompletionRequest =
            serde_json::from_str(r#"{"model":"m","messages":[]}"#).unwrap();
        assert!(absent.execution_plan.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn execution_plan_client_keys_stripped() {
        let raw = r#""extras": {"engine.evict_policy": "UNIFORM_PREFIX",
            "engine.evict_policy_src": "topology", "engine.agent_type": "x",
            "engine.topology": "y", "engine.disable_mtp": "1"}"#;
        let with_plan = format!(
            r#"{{"model":"m","messages":[],{raw},"execution_plan":{{"plan_id":"p1"}}}}"#
        );
        let no_plan = format!(r#"{{"model":"m","messages":[],{raw}}}"#);
        let r1: ChatCompletionRequest = serde_json::from_str(&with_plan).unwrap();
        let r2: ChatCompletionRequest = serde_json::from_str(&no_plan).unwrap();
        assert!(r1.execution_plan.is_some());
        assert!(r2.execution_plan.is_none());
        for r in [&r1, &r2] {
            let e = r.extras.as_ref().unwrap();
            for k in crate::protocol::openai::execution_plan::PLAN_EXTRAS_KEYS {
                assert!(!e.contains_key(k), "{k} not stripped");
            }
            assert_eq!(e.get("engine.disable_mtp").map(String::as_str), Some("1"));
            assert!(!e.contains_key("engine.evict_policy"));
            assert!(!e.contains_key("engine.evict_policy_src"));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_empty() {
        assert_eq!(strip_think_spans(""), "");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_no_tags() {
        assert_eq!(strip_think_spans("hello world"), "hello world");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_single_span() {
        assert_eq!(
            strip_think_spans("prefix<think>cot</think>suffix"),
            "prefixsuffix"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_newlines_in_cot() {
        assert_eq!(
            strip_think_spans("A<think>line1\nline2\n</think>B"),
            "AB"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_multiple_spans() {
        assert_eq!(
            strip_think_spans("a<think>1</think>b<think>2</think>c"),
            "abc"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_unclosed_drops_to_end() {
        assert_eq!(
            strip_think_spans("kept<think>runaway cot never closes"),
            "kept"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_cjk_content_inside() {
        assert_eq!(
            strip_think_spans("答案是<think>思考过程：1+1=2</think>42"),
            "答案是42"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_nested_looking_keeps_nearest_close() {
        assert_eq!(
            strip_think_spans("<think>outer <think>inner</think> rest</think>"),
            " rest</think>"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn normalise_history_skips_user() {
        let mut msgs = vec![
            Message {
                role: "user".into(),
                content: Some("<think>fake</think>hi".into()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            Message {
                role: "assistant".into(),
                content: Some("<think>real</think>ok".into()),
                content_parts: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
        ];
        normalise_history(&mut msgs);
        // user content preserved verbatim
        assert_eq!(msgs[0].content.as_ref().unwrap(), "<think>fake</think>hi");
        assert_eq!(msgs[1].content.as_ref().unwrap(), "ok");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finish_reason_serde() {
        let fr = FinishReason::Length;
        let json = serde_json::to_string(&fr).unwrap();
        assert_eq!(json, "\"length\"");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finish_reason_content_filter_serde() {
        let fr = FinishReason::ContentFilter;
        let json = serde_json::to_string(&fr).unwrap();
        assert_eq!(json, "\"content_filter\"");
        assert_eq!(fr.as_detail(), "content_filtered");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_minimal() {
        let body = r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.model, "qwen");
        assert_eq!(req.messages.len(), 1);
        assert!(req.thinking.is_none());
        assert_eq!(req.stream, None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_with_thinking() {
        let body = r#"{"model":"q","messages":[],"thinking":true,"stream":true,"max_tokens":50}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.thinking, Some(Thinking::On));
        assert_eq!(req.stream, Some(true));
        assert_eq!(req.max_tokens, Some(50));
    }

    // D1 fix (enable-thinking HLD): `chat_template_kwargs.enable_thinking`
    // parses into `ChatCompletionRequest.chat_template_kwargs`. Precedence
    // against the top-level `thinking` field is resolved in the handler,
    // not here -- this is a pure parse test.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_chat_template_kwargs_enable_thinking_true() {
        let body = r#"{"model":"q","messages":[],"chat_template_kwargs":{"enable_thinking":true}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(
            req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking),
            Some(true)
        );
        assert!(req.thinking.is_none(), "top-level thinking untouched by parsing");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_chat_template_kwargs_enable_thinking_false() {
        let body = r#"{"model":"q","messages":[],"chat_template_kwargs":{"enable_thinking":false}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(
            req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking),
            Some(false)
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_chat_template_kwargs_absent() {
        let body = r#"{"model":"q","messages":[]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert!(req.chat_template_kwargs.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_chat_template_kwargs_ignores_unknown_siblings() {
        let body = r#"{"model":"q","messages":[],"chat_template_kwargs":{"enable_thinking":true,"some_other_vllm_kwarg":42}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(
            req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking),
            Some(true)
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialise_reasoning_effort_top_level_wins() {
        let body = r#"{"model":"q","messages":[],"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.effective_reasoning_effort(), Some("low"));
        let body = r#"{"model":"q","messages":[],"chat_template_kwargs":{"reasoning_effort":"high"}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.effective_reasoning_effort(), Some("high"));
        let body = r#"{"model":"q","messages":[]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.effective_reasoning_effort(), None);
    }

    // ADR-ANTH-5 pin: when warnings[] is non-empty it serialises; when empty
    // it is omitted (preserving the OpenAI wire shape byte-for-byte).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn laiath_metrics_warnings_serialises_only_when_present() {
        let mut m = LaiathMetrics {
            prefill_ms: 1,
            decode_ms: 1,
            decode_tps: 1.0,
            decode_tps_sys: 0.0,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            server_ttft_ms: 1,
            finish_reason_detail: "natural_eos",
            reasoning_tokens: None,
            content_tokens: None,
            actual_prefill_tokens: 0,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            features: None, warnings: Vec::new(),
            histograms: None,
        };
        let json = serde_json::to_string(&m).unwrap();
        assert!(!json.contains("\"warnings\""), "empty warnings[] must be omitted");
        m.warnings.push(Warning {
            code: "budget_tokens_ignored".to_string(),
            value: serde_json::json!(999),
        });
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"warnings\""));
        assert!(json.contains("\"code\":\"budget_tokens_ignored\""));
        assert!(json.contains("\"value\":999"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn laiath_metrics_serialises_with_sibling_shape() {
        let m = LaiathMetrics {
            prefill_ms: 100,
            decode_ms: 200,
            decode_tps: 33.3,
            decode_tps_sys: 0.0,
            sys_decode_active_ms: 0,
            sys_decode_tokens: 0,
            server_ttft_ms: 105,
            finish_reason_detail: "natural_eos",
            reasoning_tokens: Some(40),
            content_tokens: Some(20),
            actual_prefill_tokens: 0,
            cache_efficiency: 0.0,
            expert_cache_hit_rate: 0.0,
            features: None, warnings: Vec::new(),
            histograms: None,
        };
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"prefill_ms\":100"));
        assert!(json.contains("\"decode_tps\":33.3"));
        assert!(json.contains("\"finish_reason_detail\":\"natural_eos\""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn model_card_serialises_like_openai() {
        let card = ModelCard {
            id: "Qwen3.5-35B-A3B-Q4_K_M".into(),
            object: "model",
            created: 1_713_398_000,
            owned_by: "laiath",
        };
        let json = serde_json::to_string(&card).unwrap();
        assert!(json.contains("\"id\":\"Qwen3.5-35B-A3B-Q4_K_M\""));
        assert!(json.contains("\"object\":\"model\""));
        assert!(json.contains("\"created\":1713398000"));
        assert!(json.contains("\"owned_by\":\"laiath\""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn models_response_has_object_list() {
        let resp = ModelsResponse {
            object: "list",
            data: vec![ModelCard {
                id: "m".into(),
                object: "model",
                created: 0,
                owned_by: "laiath",
            }],
        };
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("\"object\":\"list\""));
        assert!(json.contains("\"data\":["));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chunk_roundtrip() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-abc".into(),
            object: "chat.completion.chunk",
            created: 1_713_000_000,
            model: "qwen".into(),
            choices: vec![ChoiceDelta {
                index: 0,
                delta: Delta {
                    role: Some("assistant"),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            usage: UsageField::Omit,
            laiath_metrics: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(json.contains("\"object\":\"chat.completion.chunk\""));
        assert!(json.contains("\"delta\":{\"role\":\"assistant\"}"));
        assert!(!json.contains("\"content\""));
        assert!(!json.contains("\"usage\""));
    }

    // ---------------------------------------------------------------
    // Tool-calling schema tests (Phase-1 slice 1)
    // ---------------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_choice_deserialise_string_variants() {
        let none: ToolChoice = serde_json::from_str("\"none\"").unwrap();
        assert_eq!(none, ToolChoice::None);
        let auto: ToolChoice = serde_json::from_str("\"auto\"").unwrap();
        assert_eq!(auto, ToolChoice::Auto);
        let req: ToolChoice = serde_json::from_str("\"required\"").unwrap();
        assert_eq!(req, ToolChoice::Required);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_choice_deserialise_named_function() {
        let body = r#"{"type":"function","function":{"name":"get_weather"}}"#;
        let tc: ToolChoice = serde_json::from_str(body).unwrap();
        assert_eq!(
            tc,
            ToolChoice::Function {
                name: "get_weather".into()
            }
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_choice_serialise_round_trip() {
        let cases = vec![
            (ToolChoice::None, "\"none\""),
            (ToolChoice::Auto, "\"auto\""),
            (ToolChoice::Required, "\"required\""),
            (
                ToolChoice::Function {
                    name: "f".into(),
                },
                r#"{"type":"function","function":{"name":"f"}}"#,
            ),
        ];
        for (val, want) in cases {
            let got = serde_json::to_string(&val).unwrap();
            assert_eq!(got, want, "serialising {val:?}");
            let back: ToolChoice = serde_json::from_str(&got).unwrap();
            assert_eq!(back, val);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_choice_invalid_string_errors() {
        let err = serde_json::from_str::<ToolChoice>("\"garbage\"");
        assert!(err.is_err());
        let err2 = serde_json::from_str::<ToolChoice>(r#"{"type":"weird"}"#);
        assert!(err2.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_call_round_trip_openai_shape() {
        let body = r#"{"id":"call_abc123","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}"#;
        let tc: ToolCall = serde_json::from_str(body).unwrap();
        assert_eq!(tc.id, "call_abc123");
        assert_eq!(tc.r#type, "function");
        assert_eq!(tc.function.name, "get_weather");
        assert_eq!(tc.function.arguments, "{\"city\":\"Paris\"}");
        let reser = serde_json::to_string(&tc).unwrap();
        assert_eq!(reser, body);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_call_delta_streaming_shape() {
        let first = ToolCallDelta {
            index: 0,
            id: Some("call_xyz".into()),
            r#type: Some("function".into()),
            function: Some(FunctionCallDelta {
                name: Some("do_thing".into()),
                arguments: Some("".into()),
            }),
        };
        let j = serde_json::to_string(&first).unwrap();
        assert!(j.contains("\"index\":0"));
        assert!(j.contains("\"id\":\"call_xyz\""));
        assert!(j.contains("\"type\":\"function\""));
        assert!(j.contains("\"name\":\"do_thing\""));

        let mid = ToolCallDelta {
            index: 0,
            id: None,
            r#type: None,
            function: Some(FunctionCallDelta {
                name: None,
                arguments: Some("{\"x\":".into()),
            }),
        };
        let j2 = serde_json::to_string(&mid).unwrap();
        assert!(!j2.contains("\"id\""));
        assert!(!j2.contains("\"type\""));
        assert!(!j2.contains("\"name\""));
        assert!(j2.contains("\"arguments\":\"{\\\"x\\\":\""));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn finish_reason_tool_calls_serialises_as_openai_string() {
        let fr = FinishReason::ToolCalls;
        let j = serde_json::to_string(&fr).unwrap();
        assert_eq!(j, "\"tool_calls\"");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_accepts_tool_call_round_trip_fields() {
        let body = r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#;
        let m: Message = serde_json::from_str(body).unwrap();
        assert_eq!(m.role, "assistant");
        assert_eq!(m.content.as_deref(), Some(""));
        let tcs = m.tool_calls.as_ref().unwrap();
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "f");

        let body2 = r#"{"role":"tool","tool_call_id":"c1","content":"42"}"#;
        let m2: Message = serde_json::from_str(body2).unwrap();
        assert_eq!(m2.role, "tool");
        assert_eq!(m2.tool_call_id.as_deref(), Some("c1"));
        assert_eq!(m2.content.as_deref(), Some("42"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_accepts_tool_call_arguments_as_object() {
        // tok-conformance corpus gap 9 "arguments as dict": an object is
        // accepted and re-encoded in the client's key order.
        let body = r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"_days":2,"_city_name":"Oslo"}}}]}"#;
        let m: Message = serde_json::from_str(body).unwrap();
        let tcs = m.tool_calls.as_ref().unwrap();
        assert_eq!(tcs[0].function.arguments, r#"{"_days":2,"_city_name":"Oslo"}"#);
        let body_s = r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"not json"}}]}"#;
        let m_s: Message = serde_json::from_str(body_s).unwrap();
        assert_eq!(m_s.tool_calls.as_ref().unwrap()[0].function.arguments, "not json");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_deserialize_keeps_reasoning_content_separate() {
        let m: Message = serde_json::from_str(
            r#"{"role":"assistant","content":"Hi.","reasoning_content":"greet"}"#,
        ).unwrap();
        assert_eq!(m.content.as_deref(), Some("Hi."));
        assert_eq!(m.reasoning_content.as_deref(), Some("greet"));
        let m: Message = serde_json::from_str(r#"{"role":"assistant","content":"Hi."}"#).unwrap();
        assert_eq!(m.reasoning_content, None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fold_reasoning_content_matches_v11_think_block() {
        let fold = |body: &str| {
            let m: Message = serde_json::from_str(body).unwrap();
            fold_reasoning_content(&m).map(|f| f.content)
        };
        assert_eq!(
            fold(r#"{"role":"assistant","content":"Hi.","reasoning_content":"greet"}"#),
            Some(Some("<think>\ngreet\n</think>\n\nHi.".to_string()))
        );
        // Null content with reasoning: the think block alone.
        assert_eq!(
            fold(r#"{"role":"assistant","content":null,"reasoning_content":"r"}"#),
            Some(Some("<think>\nr\n</think>\n\n".to_string()))
        );
        // Inline reasoning already present, empty reasoning, or a non-assistant role: no fold.
        assert_eq!(
            fold(r#"{"role":"assistant","content":"<think>a</think>b","reasoning_content":"r"}"#),
            None
        );
        assert_eq!(fold(r#"{"role":"assistant","content":"b","reasoning_content":""}"#), None);
        assert_eq!(fold(r#"{"role":"user","content":"b","reasoning_content":"r"}"#), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_deserialises_tool_choice_field() {
        let body = r#"{"model":"q","messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"tool_choice":"required"}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.tool_choice, Some(ToolChoice::Required));
        assert!(req.tools.is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_text_deserialises() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"text"}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.response_format, Some(ResponseFormat::Text));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_json_object_deserialises() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"json_object"}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.response_format, Some(ResponseFormat::JsonObject));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_json_schema_deserialises() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"person","strict":true,"schema":{"type":"object"}}}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        match req.response_format {
            Some(ResponseFormat::JsonSchema { name, strict, schema }) => {
                assert_eq!(name, "person");
                assert!(strict);
                assert_eq!(schema, serde_json::json!({"type":"object"}));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_json_schema_strict_defaults_to_false() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"p","schema":{"type":"object"}}}}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        match req.response_format {
            Some(ResponseFormat::JsonSchema { strict, .. }) => assert!(!strict),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_invalid_type_errors() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"bogus"}}"#;
        let err = serde_json::from_str::<ChatCompletionRequest>(body);
        assert!(err.is_err());
        let msg = format!("{}", err.unwrap_err());
        assert!(
            msg.contains("invalid response_format.type"),
            "unexpected error: {msg}"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn response_format_json_schema_missing_name_errors() {
        let body = r#"{"model":"q","messages":[],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}}"#;
        let err = serde_json::from_str::<ChatCompletionRequest>(body);
        assert!(err.is_err());
    }

    // ---------------------------------------------------------------
    // Vision content-part schema tests (Phase 5a)
    // ---------------------------------------------------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_plain_string_content_unaffected() {
        // Pins the pre-vision wire shape byte-for-byte: plain-string content
        // still deserialises into `content: Some(..)` with `content_parts: None`.
        let body = r#"{"role":"user","content":"hi there"}"#;
        let m: Message = serde_json::from_str(body).unwrap();
        assert_eq!(m.content.as_deref(), Some("hi there"));
        assert!(m.content_parts.is_none());
        assert_eq!(m.text().as_deref(), Some("hi there"));
        assert!(m.parts().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_content_array_text_and_image_data_url() {
        let body = r#"{"role":"user","content":[
            {"type":"text","text":"describe this"},
            {"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}
        ]}"#;
        let m: Message = serde_json::from_str(body).unwrap();
        assert_eq!(m.text().as_deref(), Some("describe this"));
        let parts = m.parts();
        assert_eq!(parts.len(), 2);
        match &parts[0] {
            ContentPart::Text(t) => assert_eq!(t, "describe this"),
            other => panic!("unexpected: {other:?}"),
        }
        match &parts[1] {
            ContentPart::Image { data, mime } => {
                assert_eq!(mime, "image/png");
                assert_eq!(data, b"hello");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_content_array_remote_url_deserialises_to_image_url() {
        // Issue #1037: remote http(s):// image_url values are now accepted
        // at parse time (no network fetch happens here -- resolution is
        // deferred to the async handler stage; see `crate::image_fetch`).
        let body = r#"{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"https://example.com/cat.png"}}
        ]}"#;
        let m: Message = serde_json::from_str(body).unwrap();
        let parts = m.parts();
        assert_eq!(parts.len(), 1);
        match &parts[0] {
            ContentPart::ImageUrl { url } => assert_eq!(url, "https://example.com/cat.png"),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_content_array_unsupported_scheme_rejected() {
        let body = r#"{"role":"user","content":[
            {"type":"image_url","image_url":{"url":"ftp://example.com/cat.png"}}
        ]}"#;
        let err = serde_json::from_str::<Message>(body).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("data:") && msg.contains("http(s)"),
            "unexpected error: {msg}"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn message_content_array_unsupported_part_type_rejected() {
        let body = r#"{"role":"user","content":[{"type":"video_url","video_url":{"url":"x"}}]}"#;
        let err = serde_json::from_str::<Message>(body).unwrap_err();
        assert!(err.to_string().contains("unsupported content part type"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chat_request_with_vision_content_still_parses() {
        let body = r#"{"model":"q","messages":[{"role":"user","content":[
            {"type":"text","text":"hi"},
            {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,aGVsbG8="}}
        ]}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(body).unwrap();
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.messages[0].text().as_deref(), Some("hi"));
        assert_eq!(req.messages[0].parts().len(), 2);
    }
}

/// Coverage-only tests (qwen-path ULT coverage).
#[cfg(test)]
mod cov_tests {
    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_content_part_and_data_url_errors() {
        let err = |content: serde_json::Value| -> String {
            serde_json::from_value::<Message>(json!({"role":"user","content":content}))
                .unwrap_err()
                .to_string()
        };
        assert!(err(json!(["x"])).contains("content part must be an object"));
        assert!(err(json!([{"text":"a"}])).contains("missing `type`"));
        assert!(err(json!([{"type":"text"}])).contains("missing `text`"));
        assert!(err(json!([{"type":"image_url"}])).contains("missing `image_url.url`"));
        assert!(err(json!([{"type":"audio"}])).contains("unsupported content part type `audio`"));
        let url = |u: &str| err(json!([{"type":"image_url","image_url":{"url":u}}]));
        assert!(url("ftp://h/x.png").contains("scheme in `ftp`"));
        assert!(url("data:image/png;base64").contains("missing `,`"));
        assert!(url("data:image/png,AAAA").contains("must be `;base64`"));
        assert!(url("data:;base64,AAAA").contains("missing a mime type"));
        assert!(url("data:image/png;base64,!!!").contains("base64 payload invalid"));
        let ok: Message = serde_json::from_value(json!({"role":"user","content":[
            {"type":"image_url","image_url":{"url":"http://h/x.png"}}]}))
        .unwrap();
        assert_eq!(ok.parts(), &[ContentPart::ImageUrl { url: "http://h/x.png".to_string() }]);
        let other = serde_json::from_value::<Message>(json!({"role":"user","content":5}))
            .unwrap_err()
            .to_string();
        assert!(other.contains("must be a string, array, or null"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tool_choice_serialize_and_object_errors() {
        assert_eq!(serde_json::to_string(&ToolChoice::None).unwrap(), "\"none\"");
        assert_eq!(serde_json::to_string(&ToolChoice::Auto).unwrap(), "\"auto\"");
        assert_eq!(serde_json::to_string(&ToolChoice::Required).unwrap(), "\"required\"");
        assert_eq!(
            serde_json::to_string(&ToolChoice::Function { name: "f".to_string() }).unwrap(),
            r#"{"type":"function","function":{"name":"f"}}"#
        );
        let err = |v: serde_json::Value| serde_json::from_value::<ToolChoice>(v).unwrap_err().to_string();
        assert!(err(json!({"function":{"name":"f"}})).contains("missing `type`"));
        assert!(err(json!({"type":"function"})).contains("missing `function` object"));
        assert!(err(json!({"type":"function","function":{}})).contains("function.name missing"));
        assert!(err(json!({"type":"other","function":{"name":"f"}})).contains("must be `function`"));
        assert!(err(json!("bogus")).contains("invalid tool_choice string"));
        assert!(err(json!(3)).contains("must be a string"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_response_format_error_arms() {
        let err = |v: serde_json::Value| serde_json::from_value::<ResponseFormat>(v).unwrap_err().to_string();
        assert!(err(json!("x")).contains("must be an object"));
        assert!(err(json!({})).contains("missing `type`"));
        assert!(err(json!({"type":"json_schema"})).contains("json_schema missing"));
        assert!(err(json!({"type":"json_schema","json_schema":{"schema":{}}})).contains("name missing"));
        assert!(err(json!({"type":"json_schema","json_schema":{"name":"n"}})).contains("schema missing"));
        assert!(err(json!({"type":"bogus"})).contains("invalid response_format.type"));
        assert_eq!(
            serde_json::from_value::<ResponseFormat>(
                json!({"type":"json_schema","json_schema":{"name":"n","schema":{"a":1}}})
            )
            .unwrap(),
            ResponseFormat::JsonSchema { name: "n".to_string(), schema: json!({"a":1}), strict: false }
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn usage_route_fields_serialize_only_when_set() {
        let plain = Usage { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3, ..Default::default() };
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            json!({"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}),
            "no route fields for a model that reports none"
        );
        let routed = Usage { route: Some("ar".into()), route_reason: Some("images".into()), ..plain.clone() };
        assert_eq!(
            serde_json::to_value(&routed).unwrap(),
            json!({"prompt_tokens":1,"completion_tokens":2,"total_tokens":3,"route":"ar","route_reason":"images"})
        );
        // the non-streaming response and the final streaming usage chunk both serialize `Usage` as is
        assert_eq!(serde_json::to_value(UsageField::Set(routed)).unwrap()["route"], "ar");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_usage_field_serialize() {
        assert!(UsageField::Omit.is_omit());
        assert!(!UsageField::Null.is_omit());
        assert_eq!(serde_json::to_string(&UsageField::Omit).unwrap(), "null");
        assert_eq!(serde_json::to_string(&UsageField::Null).unwrap(), "null");
        let set = UsageField::Set(Usage { prompt_tokens: 1, completion_tokens: 2, total_tokens: 3, ..Default::default() });
        assert_eq!(
            serde_json::to_value(&set).unwrap(),
            json!({"prompt_tokens":1,"completion_tokens":2,"total_tokens":3})
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tool_helpers_serialise_and_parse_choice() {
        assert!(serialise_tools_json(None).is_empty());
        let tool = Tool {
            tool_type: "function".to_string(),
            function: ToolFunction { name: "f".to_string(), description: None, parameters: None, response: None },
        };
        let out = serialise_tools_json(Some(&vec![tool]));
        assert_eq!(out, vec![r#"{"type":"function","function":{"name":"f"}}"#.to_string()]);
        assert_eq!(parse_tool_choice(None), ToolChoice::Auto);
        assert_eq!(parse_tool_choice(Some(&json!("none"))), ToolChoice::None);
        assert_eq!(parse_tool_choice(Some(&json!("auto"))), ToolChoice::Auto);
        assert_eq!(parse_tool_choice(Some(&json!("required"))), ToolChoice::Required);
        assert_eq!(parse_tool_choice(Some(&json!("bogus"))), ToolChoice::Auto);
        assert_eq!(
            parse_tool_choice(Some(&json!({"function":{"name":"f"}}))),
            ToolChoice::Function { name: "f".to_string() }
        );
        assert_eq!(parse_tool_choice(Some(&json!({"function":{}}))), ToolChoice::Auto);
        assert_eq!(parse_tool_choice(Some(&json!({}))), ToolChoice::Auto);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_thinking_budget_env_overrides() {
        let _g = crate::decisions::config::test_support::ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cases = [
            (ThinkingBudget::High, "LAIATH_THINKING_BUDGET_HIGH", 2048u32),
            (ThinkingBudget::Medium, "LAIATH_THINKING_BUDGET_MEDIUM", 512),
            (ThinkingBudget::Low, "LAIATH_THINKING_BUDGET_LOW", 128),
        ];
        for (b, var, default) in cases {
            let prev = std::env::var(var).ok();
            unsafe { std::env::set_var(var, "7") };
            assert_eq!(b.to_tokens(), 7);
            unsafe { std::env::set_var(var, "x") };
            assert_eq!(b.to_tokens(), default);
            match prev {
                Some(p) => unsafe { std::env::set_var(var, p) },
                None => unsafe { std::env::remove_var(var) },
            }
        }
        assert_eq!(ThinkingBudget::Tokens(9).to_tokens(), 9);
    }
}
