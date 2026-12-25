// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level (schema
// validators / request translation) and have no workload coupling —
// `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

//! Anthropic Messages API schema types and request translation.
//! Always compiled in (the previous `feature = "anthropic"` gate was
//! removed because every shipping build enabled it).

use serde::{Deserialize, Serialize};

use crate::engine_request::EngineRequest;
use crate::protocol::openai::schema::{ContentPart, FinishReason, LaiathMetrics, Message};

// --- Request types ---

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<AnthropicMessage>,
    pub max_tokens: u32,
    pub system: Option<SystemPrompt>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub thinking: Option<ThinkingConfig>,
    pub stop_sequences: Option<Vec<String>>,
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
    pub metadata: Option<serde_json::Value>,
    /// LAIATH extension: `{"message_index": u32, "byte_offset": u64}` or
    /// `{"system": true, "byte_offset": u64}` (advisory prompt-offset hint).
    #[serde(default)]
    pub prompt_offset_hint: Option<serde_json::Value>,
    /// Scheduling priority (LAIATH extension): 0 high, 1 normal (used when absent), 2 low.
    #[serde(default, deserialize_with = "crate::protocol::priority::de_priority")]
    pub priority: Option<u8>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum SystemPrompt {
    Text(String),
    Blocks(Vec<TextBlockParam>),
}

impl SystemPrompt {
    pub fn into_string(self) -> String {
        match self {
            SystemPrompt::Text(s) => s,
            SystemPrompt::Blocks(blocks) => {
                blocks
                    .into_iter()
                    .filter(|b| b.r#type == "text")
                    .map(|b| b.text)
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct TextBlockParam {
    pub r#type: String,
    pub text: String,
    #[serde(default)]
    pub cache_control: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct ThinkingConfig {
    /// `"enabled"`, `"adaptive"`, and `"disabled"` are accepted (parity
    /// fix for the enable-thinking HLD: `"disabled"` used to be rejected
    /// here, which meant a client could never explicitly request
    /// thinking-mode OFF on the Anthropic surface -- see
    /// `translate_messages_request` for the `"disabled"` ->
    /// `Thinking::Off` mapping). A serde-level validator still rejects
    /// any other string (e.g. `"auto"`), which axum renders as a 400 Bad
    /// Request (red-team RT1a) -- this keeps silently-dropped unknown
    /// intents from reaching the engine.
    #[serde(deserialize_with = "deserialize_thinking_type")]
    pub r#type: String,
    /// Required/meaningful only when `r#type == "enabled"`. Anthropic's
    /// `"adaptive"` mode does not take a token budget; if a caller sends
    /// one alongside `type: "adaptive"` anyway, it is accepted but
    /// ignored (see `translate_messages_request`) rather than rejected.
    /// Also ignored (rather than rejected) when `r#type == "disabled"`.
    pub budget_tokens: Option<u32>,
    /// Anthropic `thinking.display` — `"summarized"` / `"omitted"` /
    /// etc. Accepted and parsed but currently a no-op: LAIATH has no
    /// summarized/omitted thinking display modes (same
    /// accepted-but-no-op treatment as `MessagesRequest::metadata`).
    pub display: Option<String>,
}

/// Custom deserializer for `ThinkingConfig.r#type` — rejects anything
/// other than the literal strings `"enabled"` / `"adaptive"` / `"disabled"`
/// (red-team RT1a, extended to accept `"disabled"` for parity with
/// vLLM/SGLang). Note that the server has no branch for any OTHER value
/// (e.g. `"auto"`); treating those as 400 is the honest contract.
fn deserialize_thinking_type<'de, D>(d: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let s = String::deserialize(d)?;
    if s == "enabled" || s == "adaptive" || s == "disabled" {
        Ok(s)
    } else {
        Err(D::Error::custom(format!(
            "thinking.type: expected \"enabled\", \"adaptive\", or \"disabled\", got {s:?}"
        )))
    }
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessage {
    pub role: String,
    pub content: MessageContent,
}

/// Blocks variant must come first for correct serde untagged matching.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Blocks(Vec<ContentBlock>),
    Text(String),
}

impl MessageContent {
    pub fn to_plain_text(self) -> String {
        match self {
            MessageContent::Text(s) => s,
            MessageContent::Blocks(blocks) => blocks
                .into_iter()
                .filter_map(|b| b.as_text().map(str::to_string).or_else(|| b.as_document_text()))
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

/// Single Anthropic content block. Deserialised as raw JSON so the handler
/// can inspect every field (`type`, `cache_control`, image source, …)
/// without enumerating every future Anthropic block variant — the scanner
/// in `handlers/anthropic.rs` needs `cache_control` visibility for R5.b
/// and `type ∈ {image, audio, image_url, input_audio}` for R5.c without
/// losing the raw payload to a serde catch-all.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
pub struct ContentBlock(pub serde_json::Value);

impl ContentBlock {
    pub fn block_type(&self) -> Option<&str> {
        self.0.get("type").and_then(|v| v.as_str())
    }
    pub fn as_text(&self) -> Option<&str> {
        if self.block_type() == Some("text") {
            self.0.get("text").and_then(|v| v.as_str())
        } else {
            None
        }
    }
    /// Plain-text extraction for a `type: "document"` block whose
    /// `source.type == "text"` (issue #1100 gap #5) -- Anthropic's
    /// text-source document shape is semantically equivalent to a `type:
    /// "text"` block, so `to_plain_text()` folds it in the same way.
    /// Returns `None` for every other document source type (`base64` /
    /// `url`), which have no plain-text representation.
    fn as_document_text(&self) -> Option<String> {
        if self.block_type() != Some("document") {
            return None;
        }
        let source = self.0.get("source")?.as_object()?;
        if source.get("type").and_then(|t| t.as_str()) != Some("text") {
            return None;
        }
        source.get("data").and_then(|d| d.as_str()).map(str::to_string)
    }
    pub fn cache_control(&self) -> Option<&serde_json::Value> {
        self.0.get("cache_control").filter(|v| !v.is_null())
    }
    /// True for content-block types this crate accepts but does not
    /// process (surfaced via the `image_input_ignored` soft warning).
    /// `"image"` is excluded (Phase 5a) -- Anthropic's own image block
    /// shape is now translated into `ContentPart::Image`, not ignored;
    /// `"audio"` / `"image_url"` / `"input_audio"` remain unsupported.
    pub fn is_image_or_audio(&self) -> bool {
        matches!(
            self.block_type(),
            Some("audio") | Some("image_url") | Some("input_audio")
        )
    }
}

// --- Response types ---

#[derive(Debug, Serialize)]
pub struct MessagesResponse {
    pub id: String,
    pub r#type: &'static str,
    pub role: &'static str,
    pub content: Vec<ResponseContentBlock>,
    pub model: String,
    pub stop_reason: StopReason,
    pub stop_sequence: Option<String>,
    pub usage: AnthropicUsage,
    /// LAIATH-specific timings + warnings, sibling of `usage` (ADR-ANTH-1).
    /// Reuses the same struct used by the OpenAI surface (K-037 (openai-api-support — deleted, no replacement, issue #1177) key-point 3).
    pub laiath_metrics: LaiathMetrics,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseContentBlock {
    Text { text: String },
    Thinking { thinking: String, signature: String },
    /// Anthropic `tool_use` block. `id` matches the request's OpenAI-style
    /// tool_call id (LAIATH auto-prefixes `toolu_` to match Anthropic's
    /// conventions rather than OpenAI's `call_`). `input` is the parsed
    /// JSON arguments (not the raw string — Anthropic semantics).
    ToolUse { id: String, name: String, input: serde_json::Value },
}

#[derive(Debug, Serialize)]
pub struct AnthropicUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Tokens freshly computed during this request's prefill (issue #1100
    /// gap: cache-hint reporting). Derived from `Outcome.actual_prefill_tokens`
    /// -- see the derivation comment at the `AnthropicUsage` construction
    /// site in `handler.rs::non_streaming_response` for the cold/warm
    /// semantics and the intentional divergence from real Anthropic
    /// (which only reports cache_creation when the caller opts in with
    /// `cache_control`; LAIATH's radix cache is always-on, so this reports
    /// what actually happened regardless of the client hint).
    pub cache_creation_input_tokens: u32,
    /// Tokens whose KV was reused from an existing radix-cache entry this
    /// turn (`prompt_tokens - actual_prefill_tokens`). See
    /// `cache_creation_input_tokens` doc for the full derivation rationale.
    pub cache_read_input_tokens: u32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    StopSequence,
    /// Client disconnected mid-stream; emitted on the terminal
    /// `message_delta` SSE frame so test_cancel_latency.py (Task 05-04
    /// commit 4 acceptance gate) can observe a clean cancellation rather
    /// than a torn-down connection. Wire form: `"cancelled"`.
    Cancelled,
}

impl From<FinishReason> for StopReason {
    fn from(r: FinishReason) -> Self {
        match r {
            FinishReason::Length => StopReason::MaxTokens,
            FinishReason::ToolCalls => StopReason::ToolUse,
            FinishReason::Cancelled => StopReason::Cancelled,
            // Anthropic has no `content_filter` stop_reason; fold into the
            // generic end_turn (same as the catch-all below).
            FinishReason::ContentFilter => StopReason::EndTurn,
            // CapacityExhausted should never reach this mapping — the handler
            // turns it into a 503 error response before building a Messages
            // body. Folded to end_turn only as a defensive catch-all.
            FinishReason::CapacityExhausted => StopReason::EndTurn,
            // (#580) Anthropic has no `error` stop_reason either; fold to
            // end_turn explicitly (the cause is surfaced via error_detail /
            // server logs, not the stop_reason). Explicit arm so a new
            // FinishReason can't silently inherit this fold.
            FinishReason::Error => StopReason::EndTurn,
            _ => StopReason::EndTurn,
        }
    }
}

// --- Translation ---

/// Validate the `messages[]` array per Anthropic wire rules (red-team
/// RT3a + RT3b). Returned error is surfaced as a 400 with
/// `type: "invalid_request_error"` by the handler.
///
/// Rules:
/// 1. `messages` must not be empty.
/// 2. Each role must be `"user"` or `"assistant"` (no `"system"` — the
///    top-level `system` parameter owns that channel on Anthropic).
/// 3. Roles must alternate — no two consecutive messages share a role.
pub fn validate_messages(messages: &[AnthropicMessage]) -> Result<(), String> {
    if messages.is_empty() {
        return Err("messages: must not be empty".to_string());
    }
    let mut prev: Option<&str> = None;
    for m in messages {
        if m.role != "user" && m.role != "assistant" {
            return Err(format!(
                "messages: role must be \"user\" or \"assistant\", got {:?}",
                m.role
            ));
        }
        if let Some(p) = prev {
            if p == m.role {
                return Err("messages: must alternate roles".to_string());
            }
        }
        prev = Some(&m.role);
    }
    Ok(())
}

/// Validate every `type: "image"` content block across `messages[]` (Phase
/// 5a). `source.type == "base64"` (inline) and `source.type == "url"`
/// (remote `http(s)://` fetch, issue #1037) are both supported. Parsing
/// here is pure/sync -- no network I/O happens in this function; the
/// handler's async stage resolves any `ContentPart::ImageUrl` produced by a
/// `url` source into `ContentPart::Image` via an SSRF-guarded fetch
/// (`crate::image_fetch`) before the request reaches the engine. Returned
/// error is surfaced as a 400 `invalid_request_error` by the handler,
/// mirroring `validate_messages`.
pub fn validate_image_blocks(messages: &[AnthropicMessage]) -> Result<(), String> {
    for (mi, m) in messages.iter().enumerate() {
        if let MessageContent::Blocks(blocks) = &m.content {
            for (bi, block) in blocks.iter().enumerate() {
                if block.block_type() == Some("image") {
                    parse_anthropic_image_block(block)
                        .map_err(|e| format!("messages[{mi}].content[{bi}]: {e}"))?;
                }
            }
        }
    }
    Ok(())
}

/// Parse a single Anthropic `type: "image"` content block. Two shapes:
/// ```json
/// {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"<base64>"}}
/// {"type":"image","source":{"type":"url","url":"https://example.com/cat.png"}}
/// ```
/// `source.type == "base64"` decodes the inline payload directly.
/// `source.type == "url"` (issue #1037) captures the `http(s)://` URL
/// verbatim into `ContentPart::ImageUrl` -- this function performs no
/// network I/O; the handler's async stage resolves `ImageUrl` into
/// `ContentPart::Image` via an SSRF-guarded fetch (`crate::image_fetch`)
/// or rejects the request with a 400 before it reaches the engine.
fn parse_anthropic_image_block(block: &ContentBlock) -> Result<ContentPart, String> {
    let source = block
        .0
        .get("source")
        .and_then(|s| s.as_object())
        .ok_or_else(|| "image block missing `source` object".to_string())?;
    let source_type = source
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or_else(|| "image.source missing `type` string".to_string())?;
    match source_type {
        "base64" => {
            let mime = source
                .get("media_type")
                .and_then(|m| m.as_str())
                .ok_or_else(|| "image.source missing `media_type` string".to_string())?
                .to_string();
            let data_b64 = source
                .get("data")
                .and_then(|d| d.as_str())
                .ok_or_else(|| "image.source missing `data` base64 string".to_string())?;
            use base64::Engine as _;
            let data = base64::engine::general_purpose::STANDARD
                .decode(data_b64)
                .map_err(|e| format!("image.source.data base64 payload invalid: {e}"))?;
            Ok(ContentPart::Image { data, mime })
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(|u| u.as_str())
                .ok_or_else(|| "image.source missing `url` string".to_string())?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(format!(
                    "image.source.url scheme in `{}` is not supported; only `http`/`https` \
                     are allowed",
                    url.split(':').next().unwrap_or(url)
                ));
            }
            Ok(ContentPart::ImageUrl { url: url.to_string() })
        }
        other => Err(format!(
            "image.source.type `{other}` is not supported; only `base64` (inline) or \
             `url` (http/https) sources are accepted"
        )),
    }
}

/// Validate every `type: "document"` content block across `messages[]`
/// (issue #1100 gap #5). Mirrors `validate_image_blocks`: pure/sync,
/// surfaces malformed blocks as a 400 `invalid_request_error` before any
/// async work happens. `source.type == "text"` and `source.type ==
/// "base64"` (including base64 `application/pdf`, which is fully rendered
/// here -- see the doc comment on `parse_anthropic_document_block`) are
/// validated in full; `source.type == "url"` is only shape-checked (no
/// network I/O in this function) -- the handler's async stage resolves it
/// via `crate::image_fetch::resolve_anthropic_document_urls` before the
/// request reaches `translate_messages_request`, exactly like image `url`
/// blocks.
pub fn validate_document_blocks(messages: &[AnthropicMessage]) -> Result<(), String> {
    for (mi, m) in messages.iter().enumerate() {
        if let MessageContent::Blocks(blocks) = &m.content {
            for (bi, block) in blocks.iter().enumerate() {
                if block.block_type() == Some("document") {
                    parse_anthropic_document_block(block)
                        .map_err(|e| format!("messages[{mi}].content[{bi}]: {e}"))?;
                }
            }
        }
    }
    Ok(())
}

/// Parse a single Anthropic `type: "document"` content block. Three
/// shapes (issue #1100 gap #5):
/// ```json
/// {"type":"document","source":{"type":"text","media_type":"text/plain","data":"raw text..."}}
/// {"type":"document","source":{"type":"url","url":"https://example.com/file.pdf"}}
/// {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"<base64 pdf bytes>"}}
/// ```
/// - `source.type == "text"` (`media_type` `text/plain` or
///   `text/markdown`, treated identically) is folded into a single
///   `ContentPart::Text`.
/// - `source.type == "base64"` with `media_type: "application/pdf"`
///   renders every page of the PDF (via `crate::pdf_render`, PDFium bound
///   dynamically at runtime -- see that module's doc comment) into one
///   `ContentPart::Image` per page, in page order, feeding the SAME vision
///   pipeline real `type: "image"` blocks use. If the native PDFium
///   library can't be loaded, or the PDF is corrupt/unrenderable, this
///   returns `Err` -- surfaced as a 400 by `validate_document_blocks`
///   (chosen over `is_image_or_audio`'s soft-warn-and-drop convention:
///   see the trade-off note in the task report).
/// - `source.type == "url"` (issue #1100 gap #5, mirrors image `url`
///   blocks / issue #1037) captures the URL after a pure shape check
///   (`http`/`https` scheme only) -- no network I/O happens in this
///   function. By the time this function is called from
///   `translate_messages_request`, every `url` source has already been
///   rewritten to `base64` in place by
///   `crate::image_fetch::resolve_anthropic_document_urls`, so this
///   branch only ever actually returns a (discarded) empty part list from
///   `validate_document_blocks`'s pre-resolution shape check.
fn parse_anthropic_document_block(block: &ContentBlock) -> Result<Vec<ContentPart>, String> {
    let source = block
        .0
        .get("source")
        .and_then(|s| s.as_object())
        .ok_or_else(|| "document block missing `source` object".to_string())?;
    let source_type = source
        .get("type")
        .and_then(|t| t.as_str())
        .ok_or_else(|| "document.source missing `type` string".to_string())?;
    match source_type {
        "text" => {
            let media_type = source
                .get("media_type")
                .and_then(|m| m.as_str())
                .ok_or_else(|| "document.source missing `media_type` string".to_string())?;
            if media_type != "text/plain" && media_type != "text/markdown" {
                return Err(format!(
                    "document.source.media_type `{media_type}` is not supported for \
                     source.type \"text\"; only `text/plain` or `text/markdown` are accepted"
                ));
            }
            let data = source
                .get("data")
                .and_then(|d| d.as_str())
                .ok_or_else(|| "document.source missing `data` string".to_string())?;
            Ok(vec![ContentPart::Text(data.to_string())])
        }
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(|m| m.as_str())
                .ok_or_else(|| "document.source missing `media_type` string".to_string())?;
            if media_type != "application/pdf" {
                return Err(format!(
                    "document.source.media_type `{media_type}` is not supported for \
                     source.type \"base64\"; only `application/pdf` is accepted"
                ));
            }
            let data_b64 = source
                .get("data")
                .and_then(|d| d.as_str())
                .ok_or_else(|| "document.source missing `data` base64 string".to_string())?;
            use base64::Engine as _;
            let pdf_bytes = base64::engine::general_purpose::STANDARD
                .decode(data_b64)
                .map_err(|e| format!("document.source.data base64 payload invalid: {e}"))?;
            let pages = crate::pdf_render::render_pdf_pages_to_png(&pdf_bytes)
                .map_err(|e| format!("failed to render PDF document: {e}"))?;
            Ok(pages
                .into_iter()
                .map(|(data, mime)| ContentPart::Image { data, mime })
                .collect())
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(|u| u.as_str())
                .ok_or_else(|| "document.source missing `url` string".to_string())?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(format!(
                    "document.source.url scheme in `{}` is not supported; only `http`/`https` \
                     are allowed",
                    url.split(':').next().unwrap_or(url)
                ));
            }
            // No `ContentPart::DocumentUrl` variant exists -- unlike
            // images, by the time `translate_messages_request` runs, a
            // `url` source has already been rewritten to `base64` in
            // place (see the doc comment above), so this branch is only
            // ever exercised by `validate_document_blocks`'s
            // pre-resolution shape check, which only inspects the `Err`
            // case.
            Ok(Vec::new())
        }
        other => Err(format!(
            "document.source.type `{other}` is not supported; only `text`, `base64` (inline), \
             or `url` (http/https) sources are accepted"
        )),
    }
}

/// Translate an Anthropic `MessagesRequest` into the engine-neutral
/// `EngineRequest` (Plan v3 R2 / Policy P3).
///
/// `From` impl mirrors the OpenAI side's
/// `impl From<ChatCompletionRequest> for EngineRequest` — both protocols
/// reach the engine via the same idiom. Caller is responsible for
/// resolving `req.model` to the local physical id (via
/// `AppState::resolve_model_unified`) BEFORE invoking the conversion;
/// `From` does no aliasing.
///
/// Anthropic-specific fields without an engine equivalent (`metadata`,
/// etc.) are omitted; the Anthropic handler surfaces them as soft
/// warnings on `laiath_metrics.warnings[]` per ADR-ANTH-5.
/// `stop_sequences` IS forwarded (issue #1100 gap #4) — see
/// `EngineRequest::stop` / `engine::dll_path::apply_stop_sequences`.
impl From<MessagesRequest> for EngineRequest {
    fn from(req: MessagesRequest) -> EngineRequest {
        translate_messages_request(req)
    }
}

/// Map a single Anthropic `ThinkingConfig` to the engine-neutral `Thinking`.
/// Shared between `translate_messages_request` (the translation path) and
/// the handler's pre-gate explicit-intent check (`client_explicit_thinking`
/// in `handler.rs`) so the two call sites can't drift on the mapping.
///
/// - `"disabled"` → `Thinking::Off` (enable-thinking HLD parity fix:
///   `budget_tokens` is meaningless here and ignored, matching the
///   "enabled"/"adaptive" ignore-if-inapplicable convention below).
/// - `"adaptive"` has no token-budget concept on real Anthropic; any
///   `budget_tokens` sent alongside it is accepted but ignored, and it
///   always maps to `Thinking::On` (LAIATH has no adaptive-depth
///   mechanism of its own, so unlimited/model-decides is the closest
///   honest equivalent).
/// - `"enabled"` with `budget_tokens == Some(0)` or absent means
///   "unlimited" (degrade gracefully rather than error now that the
///   field is optional), which also maps to `Thinking::On`.
/// - `"enabled"` with `budget_tokens == Some(n > 0)` maps to
///   `Thinking::Budget(Tokens(n))`.
pub(crate) fn thinking_config_to_engine(t: &ThinkingConfig) -> crate::protocol::openai::schema::Thinking {
    use crate::protocol::openai::schema::{Thinking, ThinkingBudget};
    if t.r#type == "disabled" {
        Thinking::Off
    } else if t.r#type == "adaptive" {
        Thinking::On
    } else {
        match t.budget_tokens {
            None | Some(0) => Thinking::On,
            Some(n) => Thinking::Budget(ThinkingBudget::Tokens(n)),
        }
    }
}

/// Result of mapping the Anthropic hint (explicit field, else the shallowest
/// `cache_control` breakpoint) onto the engine message list.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct HintResolution {
    /// `"<engine_msg_index>:<byte_offset>"` extras value, when mapped.
    pub kv: Option<String>,
    /// `(request message index, block index)` of the breakpoint that was mapped
    /// (None for an explicit hint or no mapping); it is not `cache_control_ignored`.
    pub mapped_breakpoint: Option<(usize, usize)>,
}

/// Text of a `tool_result` block as `translate_messages_request` emits it.
fn tool_result_text(block: &ContentBlock) -> String {
    if let Some(c) = block.0.get("content") {
        if let Some(s) = c.as_str() {
            s.to_string()
        } else if let Some(arr) = c.as_array() {
            arr.iter()
                .filter_map(|b| {
                    if b.get("type").and_then(|v| v.as_str()) == Some("text") {
                        b.get("text").and_then(|v| v.as_str())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("")
        } else {
            c.to_string()
        }
    } else {
        String::new()
    }
}

/// Engine layout of one request message: index of its text-bearing engine
/// message (if any), first tool-message index, and the next free index.
struct EngineSpan {
    text_idx: Option<usize>,
    tool_first: usize,
    next: usize,
}

fn engine_span(m: &AnthropicMessage, start: usize) -> EngineSpan {
    let blocks = match &m.content {
        MessageContent::Text(_) => {
            return EngineSpan { text_idx: Some(start), tool_first: start + 1, next: start + 1 }
        }
        MessageContent::Blocks(b) => b,
    };
    let has_use = blocks.iter().any(|b| b.block_type() == Some("tool_use"));
    let n_results = blocks.iter().filter(|b| b.block_type() == Some("tool_result")).count();
    if has_use || n_results == 0 {
        return EngineSpan { text_idx: Some(start), tool_first: start + 1, next: start + 1 };
    }
    let has_text = blocks.iter().any(|b| match b.as_text() {
        Some(t) => !t.is_empty(),
        None => b.as_document_text().is_some_and(|t| !t.is_empty()),
    });
    let off = usize::from(has_text);
    EngineSpan {
        text_idx: has_text.then_some(start),
        tool_first: start + off,
        next: start + off + n_results,
    }
}

pub(crate) fn resolve_anthropic_hint(req: &MessagesRequest) -> HintResolution {
    use crate::protocol::prompt_hint_wire::{
        kv_value, log_malformed, message_block_ends, parse_anthropic_explicit,
        pick_shallowest_breakpoint, system_block_ends, AnthropicHint, WireHint,
    };
    let base = usize::from(req.system.is_some());
    let mk = |idx: usize, byte: u64| {
        u32::try_from(idx)
            .ok()
            .map(|i| kv_value(&WireHint { msg_index: i, byte_offset: byte }))
    };

    // Engine layout per request message.
    let mut spans: Vec<EngineSpan> = Vec::with_capacity(req.messages.len());
    let mut next = base;
    for m in &req.messages {
        let s = engine_span(m, next);
        next = s.next;
        spans.push(s);
    }

    if let Some(v) = &req.prompt_offset_hint {
        let kv = match parse_anthropic_explicit(v) {
            Err(_) => {
                log_malformed();
                None
            }
            Ok(AnthropicHint::System { byte }) => {
                if req.system.is_some() { mk(0, byte) } else { None }
            }
            Ok(AnthropicHint::Message { index, byte }) => spans
                .get(index as usize)
                .and_then(|s| s.text_idx)
                .and_then(|i| mk(i, byte)),
        };
        return HintResolution { kv, mapped_breakpoint: None };
    }

    // System breakpoints (blocks only; a plain-string system has none).
    if let Some(SystemPrompt::Blocks(blocks)) = &req.system {
        let input: Vec<(bool, usize, bool)> = blocks
            .iter()
            .map(|b| {
                (
                    b.r#type == "text",
                    b.text.len(),
                    b.cache_control.as_ref().is_some_and(|v| !v.is_null()),
                )
            })
            .collect();
        let sys = system_block_ends(&input);
        if let Some(AnthropicHint::System { byte }) = pick_shallowest_breakpoint(&sys, &[]) {
            return HintResolution { kv: mk(0, byte), mapped_breakpoint: None };
        }
    }

    // Message breakpoints in engine order: a message's text blocks first,
    // then its tool_result blocks (each becomes its own tool message).
    let mut entries: Vec<(usize, usize, bool)> = Vec::new();
    let mut ids: Vec<(usize, usize)> = Vec::new();
    for (mi, m) in req.messages.iter().enumerate() {
        let MessageContent::Blocks(blocks) = &m.content else { continue };
        // A message carrying an image is not mapped (offsets unclear).
        if blocks.iter().any(|b| b.block_type() == Some("image")) {
            continue;
        }
        let span = &spans[mi];
        let input: Vec<(usize, bool, usize, bool)> = blocks
            .iter()
            .map(|b| {
                let len = b.as_text().map(str::len).or_else(|| b.as_document_text().map(|t| t.len()));
                (0, len.is_some(), len.unwrap_or(0), b.cache_control().is_some())
            })
            .collect();
        let ends = message_block_ends(&input);
        let kept: Vec<usize> = input
            .iter()
            .enumerate()
            .filter(|(_, t)| t.1 && t.2 > 0)
            .map(|(bi, _)| bi)
            .collect();
        if let Some(ti) = span.text_idx {
            for (&(_, end, cc), &bi) in ends.iter().zip(kept.iter()) {
                entries.push((ti, end, cc));
                ids.push((mi, bi));
            }
        }
        if blocks.iter().all(|b| b.block_type() != Some("tool_use")) {
            let mut j = 0usize;
            for (bi, b) in blocks.iter().enumerate() {
                if b.block_type() == Some("tool_result") {
                    entries.push((span.tool_first + j, tool_result_text(b).len(), b.cache_control().is_some()));
                    ids.push((mi, bi));
                    j += 1;
                }
            }
        }
    }
    match pick_shallowest_breakpoint(&[], &entries) {
        Some(AnthropicHint::Message { index, byte }) => {
            // First entry with a breakpoint is the one picked.
            let pos = entries.iter().position(|e| e.2);
            HintResolution {
                kv: mk(index as usize, byte),
                mapped_breakpoint: pos.map(|p| ids[p]),
            }
        }
        _ => HintResolution::default(),
    }
}

fn translate_messages_request(req: MessagesRequest) -> EngineRequest {
    let hint_kv = resolve_anthropic_hint(&req).kv;
    let priority = req.priority.unwrap_or(crate::protocol::priority::DEFAULT_PRIORITY);
    let mut messages: Vec<Message> = Vec::new();
    if let Some(system) = req.system {
        messages.push(Message { role: "system".to_string(), content: Some(system.into_string()), content_parts: None, tool_calls: None, tool_call_id: None, name: None, reasoning_content: None });
    }
    for msg in req.messages {
        match msg.content {
            MessageContent::Text(s) => {
                messages.push(Message {
                    role: msg.role,
                    content: Some(s),
                    content_parts: None,
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                    reasoning_content: None,
                });
            }
            MessageContent::Blocks(blocks) => {
                // Separate text, tool_use, and tool_result blocks.
                let mut text_parts: Vec<String> = Vec::new();
                // `ContentPart`s in wire order (text interleaved with images),
                // populated so `Message::parts()` exposes image data to
                // Phase 5b. `parse_anthropic_image_block` cannot fail here --
                // `validate_image_blocks` already rejected malformed / URL
                // sources before this function runs.
                let mut content_parts: Vec<ContentPart> = Vec::new();
                let mut tool_calls: Vec<crate::protocol::openai::schema::ToolCall> = Vec::new();
                let mut tool_results: Vec<(String, String)> = Vec::new(); // (tool_use_id, content)

                for block in &blocks {
                    match block.block_type() {
                        Some("text") => {
                            if let Some(t) = block.0.get("text").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    text_parts.push(t.to_string());
                                    content_parts.push(ContentPart::Text(t.to_string()));
                                }
                            }
                        }
                        Some("image") => {
                            if let Ok(part) = parse_anthropic_image_block(block) {
                                content_parts.push(part);
                            }
                        }
                        // #1100 gap #5. `parse_anthropic_document_block`
                        // cannot fail here for the same reason the image
                        // arm above can't -- `validate_document_blocks`
                        // already rejected malformed / URL sources before
                        // this function runs. A text-source document
                        // block behaves exactly like a `type: "text"`
                        // block (pushed into both `text_parts` and
                        // `content_parts`); a base64 PDF's rendered pages
                        // go into `content_parts` only, same as images.
                        Some("document") => {
                            if let Ok(parts) = parse_anthropic_document_block(block) {
                                for part in parts {
                                    if let ContentPart::Text(t) = &part {
                                        if !t.is_empty() {
                                            text_parts.push(t.clone());
                                        }
                                    }
                                    content_parts.push(part);
                                }
                            }
                        }
                        Some("tool_use") => {
                            let id = block.0.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let name = block.0.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let input = block.0.get("input").cloned().unwrap_or(serde_json::json!({}));
                            let arguments = serde_json::to_string(&input).unwrap_or_default();
                            tool_calls.push(crate::protocol::openai::schema::ToolCall {
                                id: id.clone(),
                                r#type: "function".to_string(),
                                function: crate::protocol::openai::schema::FunctionCall {
                                    name,
                                    arguments,
                                },
                            });
                        }
                        Some("tool_result") => {
                            let tool_use_id = block.0.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let content = tool_result_text(block);
                            tool_results.push((tool_use_id, content));
                        }
                        _ => {}
                    }
                }

                if !tool_calls.is_empty() {
                    // Assistant message with tool calls
                    messages.push(Message {
                        role: msg.role,
                        content: Some(text_parts.join("")),
                        content_parts: None,
                        tool_calls: Some(tool_calls),
                        tool_call_id: None,
                        name: None,
                        reasoning_content: None,
                    });
                } else if !tool_results.is_empty() {
                    // User message containing tool results → emit as role:"tool" messages
                    // First emit any text content as a regular user message
                    let text_combined = text_parts.join("");
                    if !text_combined.is_empty() {
                        messages.push(Message {
                            role: "user".to_string(),
                            content: Some(text_combined),
                            content_parts: None,
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                            reasoning_content: None,
                        });
                    }
                    for (tool_use_id, content) in tool_results {
                        messages.push(Message {
                            role: "tool".to_string(),
                            content: Some(content),
                            content_parts: None,
                            tool_calls: None,
                            tool_call_id: Some(tool_use_id),
                            name: None,
                            reasoning_content: None,
                        });
                    }
                } else {
                    // Plain text (+ optional image) message
                    let has_image = content_parts.iter().any(|p| {
                        matches!(p, ContentPart::Image { .. } | ContentPart::ImageUrl { .. })
                    });
                    messages.push(Message {
                        role: msg.role,
                        content: Some(text_parts.join("")),
                        content_parts: if has_image { Some(content_parts) } else { None },
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                        reasoning_content: None,
                    });
                }
            }
        }
    }
    // Anthropic `tools` shape: [{name, description?, input_schema}].
    // OpenAI `tools` shape: [{type:"function", function:{name, description?, parameters}}].
    // We translate field-by-field so the OpenAI engine path accepts it.
    let tools = req.tools.and_then(|v| translate_anthropic_tools(&v));
    // Anthropic `tool_choice` shape: {type: "auto"|"any"|"tool"|"none", name?,
    //                                  disable_parallel_tool_use?: bool}
    //   - "auto"  → OpenAI "auto"
    //   - "any"   → OpenAI "required" (force ≥1 tool call)
    //   - "tool"  → OpenAI {type:function, function:{name}}
    //   - "none"  → OpenAI "none"
    // `disable_parallel_tool_use: true` maps to OpenAI
    // `parallel_tool_calls: false` so the grammar admits exactly one
    // tool_call. Anthropic's stricter-than-OpenAI default for `type=tool`
    // is to force exactly one call — we mirror that by also defaulting
    // parallel=false for `type=tool` unless the caller sets
    // disable_parallel_tool_use=false explicitly.
    let (tool_choice, parallel_tool_calls) = req
        .tool_choice
        .map(translate_anthropic_tool_choice_with_parallel)
        .unwrap_or((None, None));

    // Map Anthropic thinking.{type,budget_tokens} → LAIATH Thinking. See
    // `thinking_config_to_engine` -- shared with the handler's pre-gate
    // explicit-intent check so the mapping can't drift between the two
    // call sites.
    let thinking = req.thinking.as_ref().map(thinking_config_to_engine);

    EngineRequest {
        model: req.model,
        messages,
        stream: req.stream.unwrap_or(false),
        max_tokens: Some(req.max_tokens as usize),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        thinking,
        tools,
        tool_choice,
        parallel_tool_calls,
        response_format: None,
        presence_penalty: None,
        frequency_penalty: None,
        // #1100 gap #4 — forward stop_sequences as the shared `stop`
        // field (`EngineRequest::stop_sequences()` normalizes both this
        // array shape and OpenAI's string-or-array shape at the
        // consumption site in `engine::dll_path::drive_request`).
        stop: req.stop_sequences.map(serde_json::Value::from),
        // Anthropic has no logprobs surface (#512).
        logprobs: None,
        top_logprobs: None,
        extras: hint_kv.map(|kv| {
            let mut m = std::collections::HashMap::new();
            m.insert(crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY.to_string(), kv);
            m
        }),
        prompt_ids: None,
        priority,
    }
}

/// Translate Anthropic `tools` array (each element has `name`,
/// `description?`, `input_schema`) into the OpenAI shape the engine's
/// grammar builder expects (`{type:"function", function:{name,
/// description, parameters}}`). Returns `None` when `tools` is absent,
/// not an array, or empty — matching OpenAI "no tools" semantics.
pub fn translate_anthropic_tools(tools: &serde_json::Value) -> Option<Vec<crate::protocol::openai::schema::Tool>> {
    let arr = tools.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let obj = match t.as_object() {
            Some(o) => o,
            None => continue,
        };
        let name = obj.get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let description = obj.get("description")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        // Anthropic calls the schema `input_schema`; OpenAI calls it `parameters`.
        let parameters = obj
            .get("input_schema")
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or(serde_json::json!({"type": "object"}));

        out.push(crate::protocol::openai::schema::Tool {
            tool_type: "function".to_string(),
            function: crate::protocol::openai::schema::ToolFunction { name, description, parameters: Some(parameters), response: None },
        });
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Translate Anthropic `tool_choice` → OpenAI `ToolChoice`.
pub fn translate_anthropic_tool_choice(
    raw: serde_json::Value,
) -> Option<crate::protocol::openai::schema::ToolChoice> {
    translate_anthropic_tool_choice_with_parallel(raw).0
}

/// Translate Anthropic `tool_choice` → (OpenAI `ToolChoice`, parallel flag).
///
/// Parallel semantics:
/// - `type: "tool"` → default parallel=false (Anthropic forces exactly
///   one call under named tool_choice unless the caller opts out).
/// - `type: "any"` → default parallel=true (Anthropic semantic is
///   "≥1 tool call, your pick").
/// - `disable_parallel_tool_use: true` → parallel=false (overrides).
/// - `disable_parallel_tool_use: false` → parallel=true (overrides).
/// - `auto` / `none` → parallel=None (irrelevant; grammar not engaged).
pub fn translate_anthropic_tool_choice_with_parallel(
    raw: serde_json::Value,
) -> (Option<crate::protocol::openai::schema::ToolChoice>, Option<bool>) {
    use crate::protocol::openai::schema::ToolChoice;
    let Some(obj) = raw.as_object() else { return (None, None) };
    let Some(ty) = obj.get("type").and_then(|v| v.as_str()) else { return (None, None) };
    let disable_parallel = obj
        .get("disable_parallel_tool_use")
        .and_then(|v| v.as_bool());
    match ty {
        "auto" => (Some(ToolChoice::Auto), None),
        "any" => {
            // Anthropic default for `any` is parallel=true; an explicit
            // disable_parallel_tool_use=true flips it to single.
            let parallel = disable_parallel.map(|d| !d).or(Some(true));
            (Some(ToolChoice::Required), parallel)
        }
        "none" => (Some(ToolChoice::None), None),
        "tool" => {
            let Some(name) = obj.get("name").and_then(|v| v.as_str()) else {
                return (None, None);
            };
            // Anthropic default for named `type:tool` is parallel=false
            // (exactly one call); caller can opt in with
            // disable_parallel_tool_use=false.
            let parallel = disable_parallel.map(|d| !d).or(Some(false));
            (Some(ToolChoice::Function { name: name.to_string() }), parallel)
        }
        _ => (None, None),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Test helper preserving the call-shape of the old free function
    /// `translate_to_engine_request(req, "local")` so the body of each
    /// case test reads the same. Caller passes the request and the
    /// already-resolved local model id; we mutate `req.model` and run
    /// the new `From` impl. Production code does the same dance in
    /// `handlers::anthropic::messages` (see `std::mem::replace` site).
    fn translate_to_engine_request(mut req: MessagesRequest, resolved_model: String) -> EngineRequest {
        req.model = resolved_model;
        EngineRequest::from(req)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn messages_priority_reaches_engine_request() {
        let base = serde_json::json!({
            "model": "m", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let absent: MessagesRequest = serde_json::from_value(base.clone()).unwrap();
        assert_eq!(translate_to_engine_request(absent, "local".to_string()).priority, 1);
        let mut body = base.clone();
        body["priority"] = serde_json::json!(2);
        let two: MessagesRequest = serde_json::from_value(body).unwrap();
        assert_eq!(translate_to_engine_request(two, "local".to_string()).priority, 2);
        let mut bad = base;
        bad["priority"] = serde_json::json!(3);
        let err = serde_json::from_value::<MessagesRequest>(bad).unwrap_err().to_string();
        assert!(err.contains("priority must be an integer 0, 1 or 2"), "{err}");
    }

    // --- SystemPrompt ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_system_string_normalize() {
        let s: SystemPrompt = serde_json::from_str(r#""You are helpful.""#).unwrap();
        assert_eq!(s.into_string(), "You are helpful.");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_system_block_normalize() {
        let json = r#"[{"type":"text","text":"Block one."},{"type":"text","text":"Block two."}]"#;
        let s: SystemPrompt = serde_json::from_str(json).unwrap();
        assert_eq!(s.into_string(), "Block one.\nBlock two.");
    }

    // --- MessageContent ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_content_string() {
        let c: MessageContent = serde_json::from_str(r#""hello""#).unwrap();
        assert_eq!(c.to_plain_text(), "hello");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_message_content_blocks() {
        let json = r#"[{"type":"text","text":"A"},{"type":"text","text":"B"}]"#;
        let c: MessageContent = serde_json::from_str(json).unwrap();
        assert_eq!(c.to_plain_text(), "AB");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_to_plain_text_drops_thinking() {
        let json = r#"[{"type":"thinking","thinking":"cot"},{"type":"text","text":"answer"}]"#;
        let c: MessageContent = serde_json::from_str(json).unwrap();
        assert_eq!(c.to_plain_text(), "answer");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_to_plain_text_drops_unknown_blocks() {
        let json = r#"[{"type":"image","source":{}},{"type":"text","text":"ok"}]"#;
        let c: MessageContent = serde_json::from_str(json).unwrap();
        assert_eq!(c.to_plain_text(), "ok");
    }

    // --- MessagesRequest deserialization ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_messages_request_deser_minimal() {
        let json = r#"{
            "model": "claude-sonnet-4-6",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 64
        }"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "claude-sonnet-4-6");
        assert_eq!(req.max_tokens, 64);
        assert_eq!(req.messages.len(), 1);
        assert!(req.thinking.is_none());
        assert!(req.stream.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_messages_request_deser_full() {
        let json = r#"{
            "model": "claude-sonnet-4-6",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 128,
            "system": "Be concise.",
            "stream": true,
            "temperature": 0.7,
            "thinking": {"type":"enabled","budget_tokens":1024}
        }"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.stream, Some(true));
        assert!((req.temperature.unwrap() - 0.7).abs() < 1e-5);
        assert!(req.thinking.is_some());
        assert_eq!(req.thinking.as_ref().unwrap().budget_tokens, Some(1024));
    }

    // --- Translation ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_max_tokens() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 256,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.max_tokens, Some(256usize));
    }

    // #1100 gap #4 — stop_sequences must now reach EngineRequest.stop
    // (previously hardcoded to `None`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_forwards_stop_sequences() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: Some(vec!["END".to_string(), "STOP".to_string()]),
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(
            ccr.stop_sequences(),
            vec!["END".to_string(), "STOP".to_string()]
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_no_stop_sequences_means_empty() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert!(ccr.stop_sequences().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_thinking_budget_tokens_honoured() {
        // 2026-04-23: budget_tokens is now threaded through to LAIATH as
        // Thinking::Budget(Tokens(N)). Previously it was dropped with a
        // `budget_tokens_ignored` warning.
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "enabled".to_string(), budget_tokens: Some(512), display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(
            ccr.thinking,
            Some(crate::protocol::openai::schema::Thinking::Budget(
                crate::protocol::openai::schema::ThinkingBudget::Tokens(512),
            )),
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_thinking_zero_budget_means_unlimited() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "enabled".to_string(), budget_tokens: Some(0), display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.thinking, Some(crate::protocol::openai::schema::Thinking::On));
    }

    // `type: "enabled"` with budget_tokens absent (now legal since the
    // field is Option) degrades gracefully to unlimited, same as
    // budget_tokens: Some(0).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_thinking_enabled_without_budget_means_unlimited() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "enabled".to_string(), budget_tokens: None, display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.thinking, Some(crate::protocol::openai::schema::Thinking::On));
    }

    // `type: "adaptive"` always maps to Thinking::On regardless of
    // budget_tokens (LAIATH has no adaptive-depth mechanism; unlimited is
    // the closest honest equivalent).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_thinking_adaptive_maps_to_on() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "adaptive".to_string(), budget_tokens: None, display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.thinking, Some(crate::protocol::openai::schema::Thinking::On));
    }

    // `type: "adaptive"` with a stray budget_tokens is still ignored.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_thinking_adaptive_ignores_budget_tokens() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![],
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: Some(ThinkingConfig { r#type: "adaptive".to_string(), budget_tokens: Some(999), display: None }),
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.thinking, Some(crate::protocol::openai::schema::Thinking::On));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translation_system_prepended() {
        let req = MessagesRequest {
            model: "local".to_string(),
            messages: vec![AnthropicMessage {
                role: "user".to_string(),
                content: MessageContent::Text("hello".to_string()),
            }],
            max_tokens: 64,
            system: Some(SystemPrompt::Text("Be helpful.".to_string())),
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        };
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 2);
        assert_eq!(ccr.messages[0].role, "system");
        assert_eq!(ccr.messages[0].content.as_deref(), Some("Be helpful."));
        assert_eq!(ccr.messages[1].role, "user");
    }

    // --- StopReason ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_stop_reason_end_turn_serializes() {
        let json = serde_json::to_string(&StopReason::EndTurn).unwrap();
        assert_eq!(json, r#""end_turn""#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_stop_reason_max_tokens_serializes() {
        let json = serde_json::to_string(&StopReason::MaxTokens).unwrap();
        assert_eq!(json, r#""max_tokens""#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_stop_reason_from_finish_reason_length() {
        let sr = StopReason::from(FinishReason::Length);
        let json = serde_json::to_string(&sr).unwrap();
        assert_eq!(json, r#""max_tokens""#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_stop_reason_from_finish_reason_stop() {
        let sr = StopReason::from(FinishReason::Stop);
        let json = serde_json::to_string(&sr).unwrap();
        assert_eq!(json, r#""end_turn""#);
    }

    // C3.2b: FinishReason::Cancelled → StopReason::Cancelled → wire form
    // `"cancelled"`. test_cancel_latency.py:255 detects this exact literal
    // on the terminal `message_delta` SSE frame; if this assertion ever
    // changes spelling (e.g. `"canceled"`), the e2e contract breaks.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_stop_reason_from_finish_reason_cancelled() {
        let sr = StopReason::from(FinishReason::Cancelled);
        let json = serde_json::to_string(&sr).unwrap();
        assert_eq!(json, r#""cancelled""#);
    }

    // --- MessagesResponse serialization ---

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_messages_response_shape() {
        let resp = MessagesResponse {
            id: "msg-abc".to_string(),
            r#type: "message",
            role: "assistant",
            content: vec![ResponseContentBlock::Text { text: "hi".to_string() }],
            model: "local".to_string(),
            stop_reason: StopReason::EndTurn,
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens: 10,
                output_tokens: 5,
                cache_creation_input_tokens: 10,
                cache_read_input_tokens: 0,
            },
            laiath_metrics: LaiathMetrics {
                prefill_ms: 100,
                decode_ms: 200,
                decode_tps: 25.0,
                decode_tps_sys: 0.0,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                server_ttft_ms: 110,
                finish_reason_detail: "natural_eos",
                reasoning_tokens: Some(0),
                content_tokens: Some(5),
                actual_prefill_tokens: 0,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                features: None, warnings: Vec::new(),
                histograms: None,
            },
        };
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains(r#""id":"msg-abc""#));
        assert!(json.contains(r#""type":"message""#));
        assert!(json.contains(r#""role":"assistant""#));
        assert!(json.contains(r#""stop_reason":"end_turn""#));
        assert!(json.contains(r#""stop_sequence":null"#));
        assert!(json.contains(r#""input_tokens":10"#));
        assert!(json.contains(r#""laiath_metrics":"#));
    }

    // #1100 gap: usage.cache_creation_input_tokens / cache_read_input_tokens
    // wire shape — both flat u32 keys, sibling of input_tokens/output_tokens.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_anthropic_usage_cache_fields_wire_shape() {
        let usage = AnthropicUsage {
            input_tokens: 100,
            output_tokens: 20,
            cache_creation_input_tokens: 40,
            cache_read_input_tokens: 60,
        };
        let v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&usage).unwrap()).unwrap();
        let obj = v.as_object().unwrap();
        assert_eq!(obj.get("input_tokens").unwrap(), 100);
        assert_eq!(obj.get("output_tokens").unwrap(), 20);
        assert_eq!(obj.get("cache_creation_input_tokens").unwrap(), 40);
        assert_eq!(obj.get("cache_read_input_tokens").unwrap(), 60);
    }

    // ADR-ANTH-1 pin: laiath_metrics is a top-level sibling of usage on the
    // non-stream Message response; its JSON path is $.laiath_metrics and the
    // usage block is $.usage — neither nested inside the other.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_non_stream_laiath_metrics_sibling_of_usage() {
        let resp = MessagesResponse {
            id: "msg-x".to_string(),
            r#type: "message",
            role: "assistant",
            content: vec![ResponseContentBlock::Text { text: "ok".to_string() }],
            model: "local".to_string(),
            stop_reason: StopReason::EndTurn,
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens: 3,
                output_tokens: 2,
                cache_creation_input_tokens: 3,
                cache_read_input_tokens: 0,
            },
            laiath_metrics: LaiathMetrics {
                prefill_ms: 10,
                decode_ms: 20,
                decode_tps: 100.0,
                decode_tps_sys: 0.0,
                sys_decode_active_ms: 0,
                sys_decode_tokens: 0,
                server_ttft_ms: 12,
                finish_reason_detail: "natural_eos",
                reasoning_tokens: Some(0),
                content_tokens: Some(2),
                actual_prefill_tokens: 0,
                cache_efficiency: 0.0,
                expert_cache_hit_rate: 0.0,
                features: None, warnings: Vec::new(),
                histograms: None,
            },
        };
        let v: serde_json::Value = serde_json::from_str(&serde_json::to_string(&resp).unwrap()).unwrap();
        let obj = v.as_object().unwrap();
        assert!(obj.contains_key("usage"), "usage must be top-level");
        assert!(obj.contains_key("laiath_metrics"), "laiath_metrics must be top-level (ADR-ANTH-1)");
        // usage is not polluted with LAIATH keys
        let usage = obj.get("usage").unwrap().as_object().unwrap();
        assert!(!usage.contains_key("prefill_ms"));
        assert!(!usage.contains_key("decode_tps"));
        // laiath_metrics is not nested inside usage
        let metrics = obj.get("laiath_metrics").unwrap().as_object().unwrap();
        assert_eq!(metrics.get("prefill_ms").unwrap(), 10);
        assert!((metrics.get("decode_tps").unwrap().as_f64().unwrap() - 100.0).abs() < 1e-9);
    }

    // --- A2 (RT1a): thinking.type serde validator --------------------------

    // Only "enabled" deserialises successfully.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_type_enabled_accepted() {
        let json = r#"{"type":"enabled","budget_tokens":1024}"#;
        let cfg: ThinkingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.r#type, "enabled");
        assert_eq!(cfg.budget_tokens, Some(1024));
    }

    // "adaptive" is also accepted — no budget_tokens required.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_type_adaptive_accepted_without_budget() {
        let json = r#"{"type":"adaptive"}"#;
        let cfg: ThinkingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.r#type, "adaptive");
        assert_eq!(cfg.budget_tokens, None);
    }

    // "adaptive" + a stray budget_tokens deserialises fine (ignored at
    // translation time, not a parse error).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_type_adaptive_accepted_with_budget() {
        let json = r#"{"type":"adaptive","budget_tokens":999}"#;
        let cfg: ThinkingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.r#type, "adaptive");
        assert_eq!(cfg.budget_tokens, Some(999));
    }

    // `display` is accepted and parsed but has no functional effect.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_display_accepted() {
        let json = r#"{"type":"adaptive","display":"summarized"}"#;
        let cfg: ThinkingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.display, Some("summarized".to_string()));
    }

    // enable-thinking HLD parity fix: `"disabled"` is now ACCEPTED (it used
    // to be rejected -- see `test_thinking_type_auto_rejected` below for the
    // still-rejected unknown-type case). `budget_tokens` is meaningless for
    // "disabled" and ignored (not required to be absent/zero).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_type_disabled_accepted() {
        let json = r#"{"type":"disabled","budget_tokens":0}"#;
        let cfg: ThinkingConfig = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.r#type, "disabled");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_thinking_type_auto_rejected() {
        let json = r#"{"type":"auto","budget_tokens":1}"#;
        assert!(serde_json::from_str::<ThinkingConfig>(json).is_err());
    }

    // Full MessagesRequest with type="disabled" now parses successfully and
    // translates to `Thinking::Off` (enable-thinking HLD parity fix).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_messages_request_accepts_thinking_disabled() {
        let json = r#"{
            "model": "claude-sonnet-4-6",
            "messages": [{"role":"user","content":"hi"}],
            "max_tokens": 64,
            "thinking": {"type":"disabled","budget_tokens":0}
        }"#;
        let req: MessagesRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.thinking.as_ref().unwrap().r#type, "disabled");
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.thinking, Some(crate::protocol::openai::schema::Thinking::Off));
    }

    // --- A5 (RT3a+RT3b): messages[] alternation + role validator ------------

    fn msg(role: &str, text: &str) -> AnthropicMessage {
        AnthropicMessage {
            role: role.to_string(),
            content: MessageContent::Text(text.to_string()),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_accepts_alternating() {
        let v = vec![msg("user", "hi"), msg("assistant", "hey"), msg("user", "?")];
        validate_messages(&v).expect("alternating user/assistant must pass");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_accepts_single_user() {
        let v = vec![msg("user", "hi")];
        validate_messages(&v).expect("single user message must pass");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_rejects_empty() {
        let v: Vec<AnthropicMessage> = Vec::new();
        let err = validate_messages(&v).unwrap_err();
        assert!(err.contains("must not be empty"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_rejects_system_role() {
        let v = vec![msg("system", "be terse"), msg("user", "hi")];
        let err = validate_messages(&v).unwrap_err();
        assert!(err.contains("system"), "error must name the bad role: {err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_rejects_unknown_role() {
        let v = vec![msg("tool", "...")];
        let err = validate_messages(&v).unwrap_err();
        assert!(err.contains("tool"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_rejects_consecutive_same_role() {
        let v = vec![msg("user", "a"), msg("user", "b")];
        let err = validate_messages(&v).unwrap_err();
        assert!(err.contains("alternate"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_messages_rejects_consecutive_assistants() {
        let v = vec![
            msg("user", "q"),
            msg("assistant", "a1"),
            msg("assistant", "a2"),
        ];
        let err = validate_messages(&v).unwrap_err();
        assert!(err.contains("alternate"), "{err}");
    }

    // --- Anthropic tool_use / tool_result translation -------------------------
    //
    // These tests validate that translate_to_engine_request correctly maps
    // Anthropic's ContentBlock-based tool protocol to the OpenAI Message
    // shape consumed by the engine + chat template.

    fn make_req(messages: Vec<AnthropicMessage>) -> MessagesRequest {
        MessagesRequest {
            model: "local".to_string(),
            messages,
            max_tokens: 64,
            system: None,
            stream: None,
            temperature: None,
            top_p: None,
            top_k: None,
            thinking: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            metadata: None,
            prompt_offset_hint: None,
            priority: None,
        }
    }

    fn blocks_msg(role: &str, blocks_json: &str) -> AnthropicMessage {
        AnthropicMessage {
            role: role.to_string(),
            content: serde_json::from_str(blocks_json).unwrap(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn anthropic_hint_reaches_extras() {
        use crate::protocol::prompt_hint_wire::HINT_EXTRAS_KEY;
        fn parse(v: serde_json::Value) -> MessagesRequest {
            serde_json::from_value(v).unwrap()
        }
        fn kv(req: MessagesRequest) -> Option<String> {
            translate_to_engine_request(req, "local".to_string())
                .extras
                .and_then(|m| m.get(HINT_EXTRAS_KEY).cloned())
        }
        let m = |text: &str| serde_json::json!({"role": "user", "content": text});

        // Explicit message hint, with and without a system message (index shift).
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8, "messages": [m("hi"), m("yo")],
            "prompt_offset_hint": {"message_index": 1, "byte_offset": 3}
        }));
        assert_eq!(kv(req).as_deref(), Some("1:3"));
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8, "system": "s", "messages": [m("hi"), m("yo")],
            "prompt_offset_hint": {"message_index": 1, "byte_offset": 3}
        }));
        assert_eq!(kv(req).as_deref(), Some("2:3"));

        // Explicit system hint.
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8, "system": "sys", "messages": [m("hi")],
            "prompt_offset_hint": {"system": true, "byte_offset": 2}
        }));
        assert_eq!(kv(req).as_deref(), Some("0:2"));

        // System block cache_control: "abc" + "\n" + "defg" -> end 8.
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8, "messages": [m("hi")],
            "system": [
                {"type": "text", "text": "abc"},
                {"type": "text", "text": "defg", "cache_control": {"type": "ephemeral"}}
            ]
        }));
        assert_eq!(kv(req).as_deref(), Some("0:8"));

        // Message cache_control after a tool_result expansion: engine index shifts
        // (system 0, user 1, assistant tool_use 2, two tool messages 3-4, assistant 5).
        let body = serde_json::json!({
            "model": "m", "max_tokens": 8, "system": "s",
            "messages": [
                m("q"),
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "r2"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "ab"},
                    {"type": "text", "text": "cd", "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        });
        let req = parse(body);
        assert_eq!(resolve_anthropic_hint(&req).mapped_breakpoint, Some((3, 1)));
        assert_eq!(kv(req).as_deref(), Some("5:4"));

        // Breakpoint on a tool_result block maps to its tool message.
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8,
            "messages": [
                m("q"),
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "res2",
                     "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        }));
        assert_eq!(kv(req).as_deref(), Some("3:4"));

        // Tools-only breakpoint: skipped, no KV.
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8, "messages": [m("hi")],
            "tools": [{"name": "f", "input_schema": {"type": "object"},
                       "cache_control": {"type": "ephemeral"}}]
        }));
        assert_eq!(kv(req), None);

        // Explicit hint wins over a cache_control breakpoint.
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "abcdef", "cache_control": {"type": "ephemeral"}}
            ]}],
            "prompt_offset_hint": {"message_index": 0, "byte_offset": 2}
        }));
        assert_eq!(resolve_anthropic_hint(&req).mapped_breakpoint, None);
        assert_eq!(kv(req).as_deref(), Some("0:2"));

        // Malformed explicit hint: no KV (and no fallback to the breakpoint).
        let req = parse(serde_json::json!({
            "model": "m", "max_tokens": 8,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "abcdef", "cache_control": {"type": "ephemeral"}}
            ]}],
            "prompt_offset_hint": {"message_index": -1, "byte_offset": 2}
        }));
        assert_eq!(kv(req), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_assistant_tool_use_populates_tool_calls() {
        let req = make_req(vec![
            msg("user", "Write hello.txt"),
            blocks_msg("assistant", r#"[
                {"type":"text","text":"I'll create the file."},
                {"type":"tool_use","id":"toolu_1","name":"Write","input":{"file_path":"hello.txt","content":"Hello"}}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 2);
        let assistant = &ccr.messages[1];
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.content.as_deref(), Some("I'll create the file."));
        let tc = assistant.tool_calls.as_ref().expect("tool_calls must be Some");
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].id, "toolu_1");
        assert_eq!(tc[0].r#type, "function");
        assert_eq!(tc[0].function.name, "Write");
        let args: serde_json::Value = serde_json::from_str(&tc[0].function.arguments).unwrap();
        assert_eq!(args["file_path"], "hello.txt");
        assert_eq!(args["content"], "Hello");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_tool_result_becomes_role_tool() {
        let req = make_req(vec![
            msg("user", "Write hello.txt"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_1","name":"Write","input":{"file_path":"hello.txt","content":"Hello"}}
            ]"#),
            blocks_msg("user", r#"[
                {"type":"tool_result","tool_use_id":"toolu_1","content":"File created successfully"}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 3);
        let tool_msg = &ccr.messages[2];
        assert_eq!(tool_msg.role, "tool");
        assert_eq!(tool_msg.content.as_deref(), Some("File created successfully"));
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_tool_result_with_block_content() {
        let req = make_req(vec![
            msg("user", "read file"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_2","name":"Read","input":{"file_path":"test.txt"}}
            ]"#),
            blocks_msg("user", r#"[
                {"type":"tool_result","tool_use_id":"toolu_2","content":[
                    {"type":"text","text":"line 1\n"},
                    {"type":"text","text":"line 2\n"}
                ]}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        let tool_msg = &ccr.messages[2];
        assert_eq!(tool_msg.role, "tool");
        assert_eq!(tool_msg.content.as_deref(), Some("line 1\nline 2\n"));
        assert_eq!(tool_msg.tool_call_id.as_deref(), Some("toolu_2"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_parallel_tool_use() {
        let req = make_req(vec![
            msg("user", "check weather in Paris and London"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}},
                {"type":"tool_use","id":"toolu_2","name":"get_weather","input":{"city":"London"}}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        let assistant = &ccr.messages[1];
        let tc = assistant.tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 2);
        assert_eq!(tc[0].id, "toolu_1");
        assert_eq!(tc[1].id, "toolu_2");
        let a0: serde_json::Value = serde_json::from_str(&tc[0].function.arguments).unwrap();
        let a1: serde_json::Value = serde_json::from_str(&tc[1].function.arguments).unwrap();
        assert_eq!(a0["city"], "Paris");
        assert_eq!(a1["city"], "London");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_multi_turn_tool_chain() {
        let req = make_req(vec![
            msg("user", "Write a report"),
            blocks_msg("assistant", r##"[
                {"type":"tool_use","id":"toolu_1","name":"Write","input":{"file_path":"report.md","content":"# Report"}}
            ]"##),
            blocks_msg("user", r#"[
                {"type":"tool_result","tool_use_id":"toolu_1","content":"File created at report.md"}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 3);

        assert_eq!(ccr.messages[0].role, "user");
        assert_eq!(ccr.messages[0].content.as_deref(), Some("Write a report"));

        assert_eq!(ccr.messages[1].role, "assistant");
        assert!(ccr.messages[1].tool_calls.is_some());
        assert_eq!(ccr.messages[1].tool_calls.as_ref().unwrap()[0].function.name, "Write");

        assert_eq!(ccr.messages[2].role, "tool");
        assert_eq!(ccr.messages[2].content.as_deref(), Some("File created at report.md"));
        assert_eq!(ccr.messages[2].tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_multiple_tool_results() {
        let req = make_req(vec![
            msg("user", "check two cities"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"Paris"}},
                {"type":"tool_use","id":"toolu_2","name":"weather","input":{"city":"London"}}
            ]"#),
            blocks_msg("user", r#"[
                {"type":"tool_result","tool_use_id":"toolu_1","content":"sunny 22C"},
                {"type":"tool_result","tool_use_id":"toolu_2","content":"rainy 15C"}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        // user + assistant(2 calls) + tool(Paris) + tool(London) = 4 messages
        assert_eq!(ccr.messages.len(), 4);

        let tc = ccr.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 2);

        assert_eq!(ccr.messages[2].role, "tool");
        assert_eq!(ccr.messages[2].content.as_deref(), Some("sunny 22C"));
        assert_eq!(ccr.messages[2].tool_call_id.as_deref(), Some("toolu_1"));

        assert_eq!(ccr.messages[3].role, "tool");
        assert_eq!(ccr.messages[3].content.as_deref(), Some("rainy 15C"));
        assert_eq!(ccr.messages[3].tool_call_id.as_deref(), Some("toolu_2"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_tool_result_with_text_preserves_user_text() {
        let req = make_req(vec![
            msg("user", "do something"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"ls"}}
            ]"#),
            blocks_msg("user", r#"[
                {"type":"tool_result","tool_use_id":"toolu_1","content":"file1.txt\nfile2.txt"},
                {"type":"text","text":"now also check the other dir"}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        // user + assistant(tool) + user(text) + tool(result) = 4
        // Text is emitted first so the tool response closes the tool turn cleanly.
        assert_eq!(ccr.messages.len(), 4);
        assert_eq!(ccr.messages[2].role, "user");
        assert_eq!(ccr.messages[2].content.as_deref(), Some("now also check the other dir"));
        assert_eq!(ccr.messages[3].role, "tool");
        assert_eq!(ccr.messages[3].content.as_deref(), Some("file1.txt\nfile2.txt"));
        assert_eq!(ccr.messages[3].tool_call_id.as_deref(), Some("toolu_1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_plain_text_messages_unchanged() {
        let req = make_req(vec![
            msg("user", "hello"),
            msg("assistant", "hi there"),
            msg("user", "bye"),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 3);
        assert_eq!(ccr.messages[0].role, "user");
        assert_eq!(ccr.messages[0].content.as_deref(), Some("hello"));
        assert!(ccr.messages[0].tool_calls.is_none());
        assert_eq!(ccr.messages[1].role, "assistant");
        assert_eq!(ccr.messages[1].content.as_deref(), Some("hi there"));
        assert!(ccr.messages[1].tool_calls.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_assistant_tool_use_no_text() {
        let req = make_req(vec![
            msg("user", "write file"),
            blocks_msg("assistant", r#"[
                {"type":"tool_use","id":"toolu_1","name":"Write","input":{"file_path":"a.txt","content":"x"}}
            ]"#),
        ]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        let assistant = &ccr.messages[1];
        assert_eq!(assistant.content.as_deref(), Some(""));
        let tc = assistant.tool_calls.as_ref().unwrap();
        assert_eq!(tc.len(), 1);
        assert_eq!(tc[0].function.name, "Write");
    }

    // --- Anthropic image block translation (Phase 5a) -----------------------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_image_block_base64() {
        let json = r#"{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"aGVsbG8="}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let part = parse_anthropic_image_block(&block).unwrap();
        match part {
            ContentPart::Image { data, mime } => {
                assert_eq!(mime, "image/jpeg");
                assert_eq!(data, b"hello");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_image_block_url_source_deserialises_to_image_url() {
        // Issue #1037: `source.type: "url"` is now accepted at parse time
        // (no network fetch happens here -- resolution is deferred to the
        // async handler stage; see `crate::image_fetch`).
        let json = r#"{"type":"image","source":{"type":"url","url":"https://example.com/cat.png"}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let part = parse_anthropic_image_block(&block).unwrap();
        match part {
            ContentPart::ImageUrl { url } => assert_eq!(url, "https://example.com/cat.png"),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_image_block_rejects_unsupported_source_type() {
        let json = r#"{"type":"image","source":{"type":"ftp","url":"ftp://example.com/cat.png"}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let err = parse_anthropic_image_block(&block).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_image_blocks_accepts_base64() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"text","text":"describe"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}
        ]"#)];
        validate_image_blocks(&msgs).expect("base64 image source must pass validation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_image_blocks_accepts_url_source() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"image","source":{"type":"url","url":"https://example.com/cat.png"}}
        ]"#)];
        validate_image_blocks(&msgs).expect("url image source must pass parse-level validation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_image_blocks_rejects_unsupported_source_type() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"image","source":{"type":"ftp","url":"ftp://example.com/cat.png"}}
        ]"#)];
        let err = validate_image_blocks(&msgs).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_image_block_populates_content_parts() {
        let req = make_req(vec![blocks_msg("user", r#"[
            {"type":"text","text":"describe this"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}
        ]"#)]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 1);
        let m = &ccr.messages[0];
        assert_eq!(m.content.as_deref(), Some("describe this"));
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
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_text_only_message_has_no_content_parts() {
        // Non-image plain text still yields `content_parts: None` (no
        // regression to the pre-vision text-only translation path).
        let req = make_req(vec![blocks_msg("user", r#"[{"type":"text","text":"hi"}]"#)]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert!(ccr.messages[0].parts().is_empty());
    }

    // --- Anthropic document block translation (issue #1100 gap #5) ---------

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_text_source() {
        let json = r#"{"type":"document","source":{"type":"text","media_type":"text/plain","data":"hello doc"}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let parts = parse_anthropic_document_block(&block).unwrap();
        assert_eq!(parts.len(), 1);
        match &parts[0] {
            ContentPart::Text(t) => assert_eq!(t, "hello doc"),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_text_markdown_media_type_accepted() {
        // Anthropic also allows `media_type: "text/markdown"` for a
        // text-source document, treated identically to `text/plain`.
        let json = r##"{"type":"document","source":{"type":"text","media_type":"text/markdown","data":"# heading"}}"##;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let parts = parse_anthropic_document_block(&block).unwrap();
        match &parts[0] {
            ContentPart::Text(t) => assert_eq!(t, "# heading"),
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_url_source_shape_checks_only() {
        // No network I/O happens here -- resolution is deferred to the
        // async handler stage (`crate::image_fetch::resolve_anthropic_document_urls`),
        // mirroring the image `url` source. A valid http(s) URL shape
        // parses to an (intentionally empty, deferred) part list.
        let json = r#"{"type":"document","source":{"type":"url","url":"https://example.com/file.pdf"}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let parts = parse_anthropic_document_block(&block).unwrap();
        assert!(parts.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_rejects_unsupported_source_type() {
        let json = r#"{"type":"document","source":{"type":"ftp","url":"ftp://example.com/file.pdf"}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let err = parse_anthropic_document_block(&block).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_rejects_unsupported_base64_media_type() {
        let json = r#"{"type":"document","source":{"type":"base64","media_type":"application/msword","data":"aGVsbG8="}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let err = parse_anthropic_document_block(&block).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_parse_anthropic_document_block_base64_pdf_without_native_pdfium_fails_cleanly() {
        // This sandbox does not have the PDFium native library installed
        // (the task's own build-time constraint). This exercises the
        // graceful-degradation path end to end: a syntactically valid
        // base64 `application/pdf` block fails with a clean `Err`
        // (surfaced as a 400 by `validate_document_blocks`), never a
        // panic, regardless of whether the payload bytes are a real PDF.
        let json = r#"{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"aGVsbG8="}}"#;
        let block: ContentBlock = serde_json::from_str(json).unwrap();
        let err = parse_anthropic_document_block(&block).unwrap_err();
        assert!(err.contains("PDF"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_document_blocks_accepts_text_source() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"document","source":{"type":"text","media_type":"text/plain","data":"hi"}}
        ]"#)];
        validate_document_blocks(&msgs).expect("text document source must pass validation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_document_blocks_accepts_url_source() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"document","source":{"type":"url","url":"https://example.com/file.pdf"}}
        ]"#)];
        validate_document_blocks(&msgs).expect("url document source must pass parse-level validation");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_validate_document_blocks_rejects_unsupported_source_type() {
        let msgs = vec![blocks_msg("user", r#"[
            {"type":"document","source":{"type":"ftp","url":"ftp://example.com/file.pdf"}}
        ]"#)];
        let err = validate_document_blocks(&msgs).unwrap_err();
        assert!(err.contains("not supported"), "{err}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_translate_document_text_block_becomes_text_content_part() {
        let req = make_req(vec![blocks_msg("user", r#"[
            {"type":"text","text":"see attached: "},
            {"type":"document","source":{"type":"text","media_type":"text/plain","data":"doc body"}}
        ]"#)]);
        let ccr = translate_to_engine_request(req, "local".to_string());
        assert_eq!(ccr.messages.len(), 1);
        let m = &ccr.messages[0];
        // Document-text is folded into the plain `content` string exactly
        // like a `type: "text"` block.
        assert_eq!(m.content.as_deref(), Some("see attached: doc body"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_to_plain_text_includes_document_text_source() {
        let c: MessageContent = serde_json::from_str(
            r#"[{"type":"document","source":{"type":"text","media_type":"text/plain","data":"doc text"}}]"#,
        )
        .unwrap();
        assert_eq!(c.to_plain_text(), "doc text");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_to_plain_text_drops_document_base64_source() {
        // A base64/url-source document has no plain-text representation;
        // `to_plain_text` drops it (same "unknown/unsupported blocks are
        // dropped" behavior as `test_to_plain_text_drops_unknown_blocks`).
        let c: MessageContent = serde_json::from_str(
            r#"[
                {"type":"text","text":"before "},
                {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"aGVsbG8="}},
                {"type":"text","text":"after"}
            ]"#,
        )
        .unwrap();
        assert_eq!(c.to_plain_text(), "before after");
    }
}

/// Coverage-only tests (qwen-path ULT coverage).
#[cfg(test)]
mod cov_tests {
    use super::*;
    use serde_json::json;

    fn msgs(block: serde_json::Value) -> Vec<AnthropicMessage> {
        vec![AnthropicMessage {
            role: "user".to_string(),
            content: MessageContent::Blocks(vec![ContentBlock(block)]),
        }]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_content_block_helpers() {
        let b = ContentBlock(json!({"type":"text","text":"t","cache_control":null}));
        assert!(b.cache_control().is_none());
        let b = ContentBlock(json!({"type":"text","text":"t","cache_control":{"type":"ephemeral"}}));
        assert_eq!(b.cache_control(), Some(&json!({"type":"ephemeral"})));
        for t in ["audio", "image_url", "input_audio"] {
            assert!(ContentBlock(json!({"type":t})).is_image_or_audio(), "{t}");
        }
        for t in ["image", "text"] {
            assert!(!ContentBlock(json!({"type":t})).is_image_or_audio(), "{t}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_image_block_error_arms() {
        let err = |src: serde_json::Value| {
            validate_image_blocks(&msgs(json!({"type":"image","source":src}))).unwrap_err()
        };
        let none = validate_image_blocks(&msgs(json!({"type":"image"}))).unwrap_err();
        assert!(none.contains("image block missing `source` object"), "{none}");
        assert!(err(json!({})).contains("missing `type`"));
        assert!(err(json!({"type":"base64","data":"AA=="})).contains("missing `media_type`"));
        assert!(err(json!({"type":"base64","media_type":"image/png"})).contains("missing `data`"));
        assert!(err(json!({"type":"base64","media_type":"image/png","data":"!!!"}))
            .contains("base64 payload invalid"));
        assert!(err(json!({"type":"url"})).contains("missing `url`"));
        assert!(err(json!({"type":"url","url":"ftp://h/x"})).contains("scheme in `ftp`"));
        assert!(err(json!({"type":"file"})).contains("is not supported"));
        assert!(validate_image_blocks(&msgs(
            json!({"type":"image","source":{"type":"url","url":"https://h/x.png"}})
        ))
        .is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_document_block_error_arms() {
        let err = |src: serde_json::Value| {
            validate_document_blocks(&msgs(json!({"type":"document","source":src}))).unwrap_err()
        };
        let none = validate_document_blocks(&msgs(json!({"type":"document"}))).unwrap_err();
        assert!(none.contains("document block missing `source` object"), "{none}");
        assert!(err(json!({})).contains("missing `type`"));
        assert!(err(json!({"type":"text"})).contains("missing `media_type`"));
        assert!(err(json!({"type":"text","media_type":"text/html","data":"x"}))
            .contains("not supported for source.type \"text\""));
        assert!(err(json!({"type":"text","media_type":"text/plain"})).contains("missing `data`"));
        assert!(err(json!({"type":"base64"})).contains("missing `media_type`"));
        assert!(err(json!({"type":"base64","media_type":"image/png","data":"AA=="}))
            .contains("only `application/pdf`"));
        assert!(err(json!({"type":"base64","media_type":"application/pdf"})).contains("missing `data`"));
        assert!(err(json!({"type":"base64","media_type":"application/pdf","data":"!!!"}))
            .contains("base64 payload invalid"));
        assert!(err(json!({"type":"url"})).contains("missing `url`"));
        assert!(err(json!({"type":"url","url":"ftp://h/x"})).contains("scheme in `ftp`"));
        assert!(err(json!({"type":"file"})).contains("is not supported"));
        assert!(validate_document_blocks(&msgs(
            json!({"type":"document","source":{"type":"text","media_type":"text/plain","data":"x"}})
        ))
        .is_ok());
        assert!(validate_document_blocks(&msgs(
            json!({"type":"document","source":{"type":"url","url":"https://h/x.pdf"}})
        ))
        .is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tool_choice_translation_arms() {
        use crate::protocol::openai::schema::ToolChoice;
        let p = translate_anthropic_tool_choice_with_parallel;
        assert_eq!(translate_anthropic_tool_choice(json!({"type":"auto"})), Some(ToolChoice::Auto));
        assert_eq!(translate_anthropic_tool_choice(json!({"type":"any"})), Some(ToolChoice::Required));
        assert_eq!(translate_anthropic_tool_choice(json!({"type":"none"})), Some(ToolChoice::None));
        assert_eq!(
            translate_anthropic_tool_choice(json!({"type":"tool","name":"f"})),
            Some(ToolChoice::Function { name: "f".to_string() })
        );
        assert_eq!(p(json!({"type":"any"})), (Some(ToolChoice::Required), Some(true)));
        assert_eq!(
            p(json!({"type":"any","disable_parallel_tool_use":true})),
            (Some(ToolChoice::Required), Some(false))
        );
        let f = Some(ToolChoice::Function { name: "f".to_string() });
        assert_eq!(p(json!({"type":"tool","name":"f"})), (f.clone(), Some(false)));
        assert_eq!(
            p(json!({"type":"tool","name":"f","disable_parallel_tool_use":false})),
            (f, Some(true))
        );
        assert_eq!(p(json!({"type":"tool"})), (None, None));
        assert_eq!(p(json!("auto")), (None, None));
        assert_eq!(p(json!({"x":1})), (None, None));
        assert_eq!(p(json!({"type":"bogus"})), (None, None));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="Anthropic:/v1/messages",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_translate_tools_parameters_fallback() {
        let tools = translate_anthropic_tools(&json!([
            {"name":"a","parameters":{"type":"object","properties":{"x":{}}}},
            {"name":"b"}
        ]))
        .unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].function.parameters, Some(json!({"type":"object","properties":{"x":{}}})));
        assert_eq!(tools[1].function.parameters, Some(json!({"type":"object"})));
    }
}
