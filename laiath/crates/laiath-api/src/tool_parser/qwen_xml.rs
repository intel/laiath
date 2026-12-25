// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M6-grammar
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature="M6-grammar" per test).
// (Stage 2 audit: 2026-04-29)

//! Qwen3.5/3.6 XML-in-XML `<tool_call>…</tool_call>` parser.
//!
//! Parses the tool-call surface that `qwen35moe`-arch models ACTUALLY emit:
//!
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=KEY1>
//! VALUE1
//! </parameter>
//! <parameter=KEY2>
//! VALUE2
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! **Historical note (2026-04-21):** this module superseded `hermes.rs`,
//! which expected `{"name": …, "arguments": {…}}` inside `<tool_call>`
//! — a format taken from Qwen-Agent's `nous_fncall_prompt.py` + Qwen3-8B.
//! Byte-exact snapshot comparison (slice-2b.2-sub; the `.snap` files are not in the tree,
//! the live fixtures are `tools/tok-conformance/tool_fixtures/` via the registry
//! `tools/tok-conformance/models.json`) proved that
//! the 35B-A3B MoE variants ship a different template, and the old
//! JSON-surface parser could not extract a single call from a real
//! Qwen3.5/3.6 response. `divergence-catalog.md` in that directory has
//! the full archaeology.
//!
//! Phase-4 (Slice P4.2) adds `feed_streaming()` for incremental delta
//! emission: the first delta carries `function.name` + `id` as soon as
//! `<function=NAME>` is parsed (ADR-8), and subsequent deltas stream
//! `function.arguments` JSON fragments as each `<parameter>` block
//! completes. The original `feed()` method is preserved as a backward-
//! compatible wrapper that coalesces streaming deltas into one-delta-
//! per-call shape (R-P4.16 regression gate).
//!
//! Parallel calls: `next_index` increments across completed calls, so
//! repeated `<tool_call>` blocks in the same request produce deltas
//! with indices `0, 1, 2, …`. `id` is generated as `call_<n>` with `n`
//! incrementing independently so each call carries a client-stable id
//! per ADR-8.
//!
//! Value coercion on the parse side mirrors the template's render-side
//! coercion (Qwen Jinja `args_value | string if args_value is string
//! else args_value | tojson | safe`): each parameter's raw text is first
//! tried as JSON. If parseable (number, bool, null, array, object, or
//! quoted string), the parsed value is carried forward verbatim; if
//! not, the raw text is wrapped as a JSON string. Lossy round-trip on
//! `"42"` vs `42` is inherent to the surface — both render identically
//! on the way out.

use std::collections::HashMap;

use serde_json::Value;

use super::{DetectState, FinishOutput, ToolCallParser};
use crate::protocol::openai::schema::{FunctionCallDelta, Tool, ToolCallDelta};

const OPEN_TAG: &str = "<tool_call>";
const CLOSE_TAG: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

/// Qwen3.5/3.6 XML-in-XML tool-call parser. One instance per in-flight request.
pub struct QwenXmlToolCallParser {
    /// All chunks seen so far, concatenated. Scanning resumes from `cursor`.
    buffer: String,
    /// Byte offset in `buffer` past which we've already emitted / considered.
    cursor: usize,
    /// Next `ToolCallDelta::index` to emit.
    next_index: u32,

    // --- Phase-4 streaming state ---

    /// When inside a `<tool_call>` block and `<function=NAME>` has been
    /// seen, this holds the in-progress call's state. `None` when idle.
    in_progress: Option<InProgressCall>,
    /// Accumulator for `feed()` coalescing: (index, id, name, args_json).
    /// Entries are held until the call completes (no matching in_progress).
    feed_pending: Vec<(u32, Option<String>, Option<String>, String)>,

    /// Per-tool declared parameter types, `func_name -> { param_name ->
    /// declared_type_lowercased }`, built from the request's `tools` JSON
    /// schema. Drives schema-aware value coercion. Empty when the request carries no
    /// tools — coercion then uses the schema-blind fallback.
    tool_schemas: HashMap<String, HashMap<String, String>>,
}

/// Tracks a tool call whose first delta has been emitted but whose body
/// is still arriving. Used only by `feed_streaming()`.
struct InProgressCall {
    index: u32,
    /// Byte offset of this call's `<tool_call>` tag in `buffer`.
    open_offset: usize,
    /// Parsed `<function=NAME>` name, used to look the call's parameter
    /// types up in `tool_schemas` during value coercion.
    func_name: String,
    /// Number of `<parameter>` blocks emitted so far for this call.
    params_emitted: u32,
    /// Byte offset past which we've already emitted parameters / scanned.
    param_cursor: usize,
    /// True after `</function>` has been seen and the closing `}` argument
    /// fragment has been emitted. Only `</tool_call>` remains.
    function_closed: bool,
    /// A string-typed `<parameter>` whose value is being streamed before its
    /// `</parameter>` arrives. `None` when no value is open.
    open_string: Option<OpenString>,
}

/// A string value streamed in fragments: its key and opening quote are out,
/// and `buffer[val_start..sent]` (less the stripped leading newline) has been
/// sent JSON-escaped. The closing quote goes out at the value's end tag (see
/// [`first_value_end`]).
struct OpenString {
    val_start: usize,
    sent: usize,
}

/// What may follow a string value's last byte: the template's trailing newline
/// and an end tag, or the end tag alone. A value missing `</parameter>` ends at
/// `</function>`, so that is a value end too.
const VALUE_TAILS: [&str; 4] = ["\n</parameter>", PARAMETER_CLOSE, "\n</function>", FUNCTION_CLOSE];

/// Declared types whose values are kept verbatim as JSON strings (and streamed
/// before their close tag).
fn is_string_type(declared_type: Option<&str>) -> bool {
    matches!(declared_type.map(str::trim), Some("string" | "str" | "text" | "varchar" | "char" | "enum"))
}

/// Where a string value that starts at `s[0]` ends.
enum ValueEnd {
    /// The value ends at offset `.0`, at the end tag `.1`.
    At(usize, &'static str),
    /// A `</function>` at this offset is followed so far only by whitespace and
    /// a prefix of `</tool_call>`: the next bytes decide whether it ends the value.
    Pending(usize),
}

/// End of a string value in `s` (RV-15): the first `</parameter>`, or an earlier
/// `</function>` followed by optional whitespace and `</tool_call>` (a value
/// missing `</parameter>`). Any other `</function>` is value text. Streamed,
/// per-token and whole-text parses all use this rule, so they agree for every
/// chunking.
fn string_value_end(s: &str) -> Option<ValueEnd> {
    let param = s.find(PARAMETER_CLOSE);
    let limit = param.unwrap_or(s.len());
    let mut from = 0;
    while let Some(rel) = s[from..].find(FUNCTION_CLOSE) {
        let i = from + rel;
        if i >= limit {
            break;
        }
        let after = s[i + FUNCTION_CLOSE.len()..].trim_start();
        if after.starts_with(CLOSE_TAG) {
            return Some(ValueEnd::At(i, FUNCTION_CLOSE));
        }
        if CLOSE_TAG.starts_with(after) {
            return Some(ValueEnd::Pending(i));
        }
        from = i + FUNCTION_CLOSE.len();
    }
    param.map(|p| ValueEnd::At(p, PARAMETER_CLOSE))
}

/// The call's `</function>` as seen by `find_function_close`.
enum FunctionClose {
    At(usize),
    /// Undecided until more bytes arrive (a `</function>` inside a string value, see [`ValueEnd::Pending`]).
    Wait,
    NotYet,
}

impl QwenXmlToolCallParser {
    /// Schema-blind parser (no per-param type info). Value coercion uses the
    /// generic fallback (`coerce_argument_value(_, None)`).
    pub fn new() -> Self {
        Self::with_tool_schemas(HashMap::new())
    }

    /// Schema-aware parser. `tool_schemas` maps `func_name -> { param_name ->
    /// declared_type_lowercased }`; coercion follows the declared type. Build the map with
    /// [`build_tool_schemas`] from the request's `tools`.
    pub fn with_tool_schemas(tool_schemas: HashMap<String, HashMap<String, String>>) -> Self {
        Self {
            buffer: String::new(),
            cursor: 0,
            next_index: 0,
            in_progress: None,
            feed_pending: Vec::new(),
            tool_schemas,
        }
    }
}

/// Build the `func_name -> { param_name -> declared_type_lowercased }` map
/// from a request's `tools`. Reads each tool's
/// `function.parameters["properties"][NAME]["type"]`; only params whose
/// `type` is a JSON string are recorded. Tools without parameters/properties
/// contribute an empty inner map.
pub fn build_tool_schemas(tools: Option<&[Tool]>) -> HashMap<String, HashMap<String, String>> {
    let mut out = HashMap::new();
    let Some(tools) = tools else { return out };
    for tool in tools {
        let mut inner = HashMap::new();
        if let Some(props) = tool
            .function
            .parameters
            .as_ref()
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (name, spec) in props {
                if let Some(ty) = spec.get("type").and_then(|t| t.as_str()) {
                    inner.insert(name.clone(), ty.to_lowercase());
                }
            }
        }
        out.insert(tool.function.name.clone(), inner);
    }
    out
}

impl Default for QwenXmlToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

/// Output of `QwenXmlToolCallParser::feed` — the prose bytes safe to emit
/// on the content stream plus any tool-call deltas that just became
/// emittable. Prose withholds any trailing bytes that might be the start
/// of an incomplete `<tool_call>` sentinel, so the router can emit prose
/// greedily without leaking sentinel bytes into `delta.content`.
#[derive(Debug, Default)]
pub struct FeedOutput {
    /// Text safely outside any tool-call block, ready for content stream.
    pub prose: String,
    /// Tool-call deltas whose `<tool_call>…</tool_call>` bodies are now
    /// complete and parsable (ADR-8: each delta carries `function.name`
    /// + stable `id`).
    pub tool_calls: Vec<ToolCallDelta>,
}

/// Output of `feed_streaming()` — extends `FeedOutput` with incremental
/// tool-call deltas that may be partial (first delta with name only, or
/// argument fragment deltas).
#[derive(Debug, Default)]
pub struct StreamingFeedOutput {
    pub prose: String,
    pub tool_call_deltas: Vec<ToolCallDelta>,
    /// True if at least one `</tool_call>` was seen in this chunk.
    pub call_completed: bool,
}

impl QwenXmlToolCallParser {
    /// Incremental streaming feed (Phase-4, C-P4.1 / C-P4.11).
    ///
    /// Emits the first delta with `function.name` + `id` as soon as
    /// `<function=NAME>` is parsed. Subsequent deltas carry argument
    /// fragments as each `<parameter>...</parameter>` completes.
    /// On `</tool_call>`, emits a closing `}` fragment and marks
    /// `call_completed = true`.
    pub fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        self.buffer.push_str(chunk);
        let mut out = StreamingFeedOutput::default();

        loop {
            // If we have an in-progress call, try to advance it.
            if self.in_progress.is_some() {
                let mut ipc = self.in_progress.take().unwrap();
                let completed = self.try_advance_in_progress(&mut ipc, &mut out);
                if completed {
                    // Call done — don't put ipc back. Loop to find next <tool_call>.
                    continue;
                }
                // Still in progress — put it back and wait for more data.
                self.in_progress = Some(ipc);
                break;
            }

            // No in-progress call — look for the next <tool_call>.
            let Some(rel_open) = self.buffer[self.cursor..].find(OPEN_TAG) else {
                // No OPEN tag — emit prose with holdback.
                let remainder_start = self.cursor;
                let remainder_end = self.buffer.len();
                let hold = longest_open_prefix_suffix(&self.buffer[remainder_start..remainder_end]);
                let emit_end = remainder_end - hold;
                if emit_end > remainder_start {
                    out.prose.push_str(&self.buffer[remainder_start..emit_end]);
                    self.cursor = emit_end;
                }
                break;
            };
            let abs_open = self.cursor + rel_open;
            // Prose before this OPEN tag.
            if abs_open > self.cursor {
                out.prose.push_str(&self.buffer[self.cursor..abs_open]);
            }
            let body_start = abs_open + OPEN_TAG.len();

            // Try to extract <function=NAME>.
            let remaining = &self.buffer[body_start..];
            let Some(func_rel) = remaining.find(FUNCTION_OPEN) else {
                // No <function= yet — check if </tool_call> already closed
                // (malformed body).
                if let Some(close_rel) = remaining.find(CLOSE_TAG) {
                    // Malformed: skip this entire block.
                    self.cursor = body_start + close_rel + CLOSE_TAG.len();
                    continue;
                }
                // Need more data; park cursor at the OPEN tag.
                self.cursor = abs_open;
                break;
            };
            let name_search_start = body_start + func_rel + FUNCTION_OPEN.len();
            let Some(gt_rel) = self.buffer[name_search_start..].find('>') else {
                self.cursor = abs_open;
                break; // need more data for the `>`
            };
            let name = self.buffer[name_search_start..name_search_start + gt_rel].trim().to_string();
            if name.is_empty() {
                // Empty name — try to skip to </tool_call>.
                if let Some(close_rel) = self.buffer[body_start..].find(CLOSE_TAG) {
                    self.cursor = body_start + close_rel + CLOSE_TAG.len();
                    continue;
                }
                self.cursor = abs_open;
                break;
            }

            // We have a valid name. Emit first delta (C-P4.1).
            let index = self.next_index;
            self.next_index += 1;
            let id = super::new_call_id();

            let func_name = name.clone();
            out.tool_call_deltas.push(ToolCallDelta {
                index,
                id: Some(id),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name: Some(name),
                    arguments: Some(String::new()),
                }),
            });

            let param_scan_start = name_search_start + gt_rel + 1;
            self.in_progress = Some(InProgressCall {
                index,
                open_offset: abs_open,
                func_name,
                params_emitted: 0,
                param_cursor: param_scan_start,
                function_closed: false,
                open_string: None,
            });
            self.cursor = param_scan_start;
            // Loop back to try_advance_in_progress on the next iteration.
        }

        // Check if any call was completed (for the Router to know).
        // We track this via whether in_progress was consumed.
        // A simpler check: did we emit deltas AND is in_progress None?
        // `|=`: a call that closed earlier in this chunk stays counted when another one opened after it.
        out.call_completed |= !out.tool_call_deltas.is_empty() && self.in_progress.is_none();

        if self.cursor >= 4096 && self.in_progress.is_none() {
            let drain = self.cursor;
            self.buffer.drain(..drain);
            self.cursor = 0;
        }
        out
    }

    /// Try to advance an in-progress call by scanning for more parameters
    /// or `</function>` + `</tool_call>`. Returns true if the call completed.
    fn try_advance_in_progress(
        &mut self,
        ipc: &mut InProgressCall,
        out: &mut StreamingFeedOutput,
    ) -> bool {
        // If </function> already seen, just wait for </tool_call>.
        if ipc.function_closed {
            if let Some(tool_close_rel) = self.buffer[ipc.param_cursor..].find(CLOSE_TAG) {
                self.cursor = ipc.param_cursor + tool_close_rel + CLOSE_TAG.len();
                out.call_completed = true;
                return true;
            }
            return false;
        }

        // Scan for parameters and </function>.
        loop {
            if let Some(mut open) = ipc.open_string.take() {
                let end = match string_value_end(&self.buffer[open.val_start..]) {
                    Some(ValueEnd::At(close_rel, tag)) => {
                        let close_abs = open.val_start + close_rel;
                        let rest = &self.buffer[open.sent..close_abs];
                        let rest = rest.strip_suffix('\n').unwrap_or(rest);
                        push_args(out, ipc.index, format!("{}\"", json_string_body(rest)));
                        // A value missing `</parameter>` ends at `</function>`; the scan below closes the call there.
                        ipc.param_cursor = if tag == PARAMETER_CLOSE { close_abs + PARAMETER_CLOSE.len() } else { close_abs };
                        continue;
                    }
                    // Hold the undecided `</function>` (and the newline before it) back.
                    Some(ValueEnd::Pending(rel)) => {
                        let at = open.val_start + rel;
                        if at > open.sent && self.buffer[..at].ends_with('\n') { at - 1 } else { at }
                    }
                    None => self.buffer.len() - held_value_tail(&self.buffer[open.sent..]),
                };
                if end > open.sent {
                    push_args(out, ipc.index, json_string_body(&self.buffer[open.sent..end]));
                    open.sent = end;
                }
                ipc.open_string = Some(open);
                return false;
            }

            let scan_from = ipc.param_cursor;
            let remaining = &self.buffer[scan_from..];

            // Check for </function> first.
            let func_close = self.find_function_close(ipc, scan_from);
            if matches!(func_close, FunctionClose::Wait) {
                return false;
            }
            if let FunctionClose::At(func_close_abs) = func_close {
                // Extract any remaining parameters before </function>.
                self.extract_params_up_to(ipc, func_close_abs, out);

                // Emit closing `}` for the arguments JSON.
                out.tool_call_deltas.push(ToolCallDelta {
                    index: ipc.index,
                    id: None,
                    r#type: None,
                    function: Some(FunctionCallDelta {
                        name: None,
                        arguments: Some(if ipc.params_emitted == 0 {
                            "{}".to_string()
                        } else {
                            "}".to_string()
                        }),
                    }),
                });

                let after_func_close = func_close_abs + FUNCTION_CLOSE.len();
                ipc.param_cursor = after_func_close;
                ipc.function_closed = true;

                // Now look for </tool_call>.
                if let Some(tool_close_rel) = self.buffer[after_func_close..].find(CLOSE_TAG) {
                    self.cursor = after_func_close + tool_close_rel + CLOSE_TAG.len();
                    out.call_completed = true;
                    return true;
                }
                return false; // wait for </tool_call>
            }

            // No </function> yet — look for complete <parameter>...</parameter>.
            let Some(param_open_rel) = remaining.find(PARAMETER_OPEN) else {
                return false;
            };
            let key_start = scan_from + param_open_rel + PARAMETER_OPEN.len();
            let Some(gt_rel) = self.buffer[key_start..].find('>') else {
                return false;
            };
            let key = self.buffer[key_start..key_start + gt_rel].trim().to_string();
            let val_start = key_start + gt_rel + 1;
            let Some(param_close_rel) = self.buffer[val_start..].find(PARAMETER_CLOSE) else {
                self.open_string_value(ipc, &key, val_start, out);
                return false;
            };

            let raw_val = &self.buffer[val_start..val_start + param_close_rel];
            let after_lead = raw_val.strip_prefix('\n').unwrap_or(raw_val);
            let val_text = after_lead.strip_suffix('\n').unwrap_or(after_lead);
            let dt = self
                .tool_schemas
                .get(&ipc.func_name)
                .and_then(|m| m.get(&key))
                .map(|s| s.as_str());
            let coerced = coerce_argument_value(val_text, dt);
            let val_json = serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
            let key_json = serde_json::to_string(&key).unwrap_or_else(|_| format!("\"{key}\""));
            let fragment = if ipc.params_emitted == 0 {
                format!("{{{key_json}:{val_json}")
            } else {
                format!(",{key_json}:{val_json}")
            };
            ipc.params_emitted += 1;

            out.tool_call_deltas.push(ToolCallDelta {
                index: ipc.index,
                id: None,
                r#type: None,
                function: Some(FunctionCallDelta {
                    name: None,
                    arguments: Some(fragment),
                }),
            });

            ipc.param_cursor = val_start + param_close_rel + PARAMETER_CLOSE.len();
        }
    }

    /// The call's `</function>` at or after `from`. A `</function>` inside a
    /// string-typed value is skipped unless [`string_value_end`] ends the value
    /// there; one inside any other unclosed value ends the call (that value is
    /// dropped, as in base).
    fn find_function_close(&self, ipc: &InProgressCall, mut from: usize) -> FunctionClose {
        loop {
            let Some(rel) = self.buffer[from..].find(FUNCTION_CLOSE) else { return FunctionClose::NotYet };
            let close = from + rel;
            let Some(val_start) = self.unclosed_string_value(ipc, from, close) else { return FunctionClose::At(close) };
            match string_value_end(&self.buffer[val_start..]) {
                Some(ValueEnd::At(i, FUNCTION_CLOSE)) => return FunctionClose::At(val_start + i),
                Some(ValueEnd::At(i, _)) => from = val_start + i + PARAMETER_CLOSE.len(),
                Some(ValueEnd::Pending(_)) => return FunctionClose::Wait,
                None => return FunctionClose::NotYet,
            }
        }
    }

    /// Start (absolute) of a string-typed value that opens in `buffer[from..to]`
    /// and has no `</parameter>` before `to`; `None` when the first unclosed value
    /// there is not string-typed or every value is closed.
    fn unclosed_string_value(&self, ipc: &InProgressCall, from: usize, to: usize) -> Option<usize> {
        let region = &self.buffer[from..to];
        let mut cursor = 0;
        while let Some(rel) = region[cursor..].find(PARAMETER_OPEN) {
            let key_start = cursor + rel + PARAMETER_OPEN.len();
            let gt_rel = region[key_start..].find('>')?;
            let val_start = key_start + gt_rel + 1;
            if let Some(close_rel) = region[val_start..].find(PARAMETER_CLOSE) {
                cursor = val_start + close_rel + PARAMETER_CLOSE.len();
                continue;
            }
            let key = region[key_start..key_start + gt_rel].trim();
            let dt = self.tool_schemas.get(&ipc.func_name).and_then(|m| m.get(key)).map(|s| s.as_str());
            return is_string_type(dt).then_some(from + val_start);
        }
        None
    }

    /// Extract all complete `<parameter>...</parameter>` blocks between
    /// `ipc.param_cursor` and `up_to_abs` (a `</function>`), emitting argument
    /// fragments. A string-typed value missing `</parameter>` ends at
    /// `up_to_abs`, as in the streamed path; any other unclosed value is dropped.
    fn extract_params_up_to(
        &self,
        ipc: &mut InProgressCall,
        up_to_abs: usize,
        out: &mut StreamingFeedOutput,
    ) {
        let region = &self.buffer[ipc.param_cursor..up_to_abs];
        let mut cursor = 0;
        while let Some(rel) = region[cursor..].find(PARAMETER_OPEN) {
            let key_start = cursor + rel + PARAMETER_OPEN.len();
            let Some(gt_rel) = region[key_start..].find('>') else { break };
            let key = region[key_start..key_start + gt_rel].trim().to_string();
            let val_start = key_start + gt_rel + 1;
            let dt = self
                .tool_schemas
                .get(&ipc.func_name)
                .and_then(|m| m.get(&key))
                .map(|s| s.as_str());
            let (val_end, next) = match region[val_start..].find(PARAMETER_CLOSE) {
                Some(rel) => (val_start + rel, val_start + rel + PARAMETER_CLOSE.len()),
                None if is_string_type(dt) => (region.len(), region.len()),
                None => break,
            };
            let raw_val = &region[val_start..val_end];
            let after_lead = raw_val.strip_prefix('\n').unwrap_or(raw_val);
            let val_text = after_lead.strip_suffix('\n').unwrap_or(after_lead);
            let coerced = coerce_argument_value(val_text, dt);
            let val_json = serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
            let key_json = serde_json::to_string(&key).unwrap_or_else(|_| format!("\"{key}\""));
            let fragment = if ipc.params_emitted == 0 {
                format!("{{{key_json}:{val_json}")
            } else {
                format!(",{key_json}:{val_json}")
            };
            ipc.params_emitted += 1;
            out.tool_call_deltas.push(ToolCallDelta {
                index: ipc.index,
                id: None,
                r#type: None,
                function: Some(FunctionCallDelta {
                    name: None,
                    arguments: Some(fragment),
                }),
            });
            cursor = next;
        }
    }

    /// Start streaming a string-typed value whose end tag has not arrived.
    /// Waits while the value could still be `null` (coerced to JSON null for
    /// any declared type) or while its leading newline is undecided; other
    /// types wait for the close tag as before.
    fn open_string_value(&self, ipc: &mut InProgressCall, key: &str, val_start: usize, out: &mut StreamingFeedOutput) {
        let dt = self.tool_schemas.get(&ipc.func_name).and_then(|m| m.get(key)).map(|s| s.as_str());
        if !is_string_type(dt) {
            return;
        }
        let raw = &self.buffer[val_start..];
        if raw.is_empty() {
            return;
        }
        let lead = usize::from(raw.starts_with('\n'));
        let body = &raw[lead..];
        let visible = &body[..body.len() - held_value_tail(body)];
        if "null".starts_with(&visible.trim().to_ascii_lowercase()) {
            return;
        }
        let key_json = serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""));
        let sep = if ipc.params_emitted == 0 { "{" } else { "," };
        push_args(out, ipc.index, format!("{sep}{key_json}:\"{}", json_string_body(visible)));
        ipc.params_emitted += 1;
        ipc.open_string = Some(OpenString { val_start, sent: val_start + lead + visible.len() });
    }

    /// End of generation: an unclosed call and a trailing partial open-tag
    /// prefix are dropped, never returned as prose. `dropped_bytes` is the
    /// span from the open call's `<tool_call>` tag (or, with no call in
    /// progress, from `cursor`, i.e. the withheld partial marker) to the end
    /// of the buffer.
    pub fn finish(&mut self) -> FinishOutput {
        let start = self.in_progress.as_ref().map_or(self.cursor, |ipc| ipc.open_offset);
        let dropped = self.buffer.len().saturating_sub(start);
        self.reset();
        FinishOutput { prose: String::new(), tool_calls: Vec::new(), dropped_bytes: dropped }
    }

    /// Feed a chunk and partition it into prose + **complete** tool-call deltas.
    ///
    /// Backward-compatible wrapper over `feed_streaming()` that buffers
    /// incremental deltas and only emits a call once `</tool_call>` is
    /// seen, coalescing the name + all argument fragments into one delta
    /// (R-P4.16 regression gate). Incomplete calls are held internally
    /// until the next `feed()` call completes them.
    pub fn feed(&mut self, chunk: &str) -> FeedOutput {
        let s = self.feed_streaming(chunk);
        let mut out = FeedOutput {
            prose: s.prose,
            tool_calls: Vec::new(),
        };

        // Accumulate streaming deltas into the pending buffer.
        for d in s.tool_call_deltas {
            let f = d.function.as_ref();
            let name = f.and_then(|f| f.name.clone());
            let id = d.id.clone();
            let args_frag = f.and_then(|f| f.arguments.clone()).unwrap_or_default();

            if let Some(entry) = self.feed_pending.iter_mut().find(|e| e.0 == d.index) {
                if name.is_some() {
                    entry.2 = name;
                }
                entry.3.push_str(&args_frag);
            } else {
                self.feed_pending.push((d.index, id, name, args_frag));
            }
        }

        // Only emit calls that are fully complete (no in_progress for them).
        // A call is complete when: it's in feed_pending AND in_progress is
        // either None or has a different index.
        let in_progress_index = self.in_progress.as_ref().map(|ipc| ipc.index);
        let mut completed = Vec::new();
        let mut kept = Vec::new();
        for entry in self.feed_pending.drain(..) {
            if Some(entry.0) == in_progress_index {
                kept.push(entry);
            } else {
                completed.push(entry);
            }
        }
        self.feed_pending = kept;
        for (index, id, name, args) in completed {
            out.tool_calls.push(ToolCallDelta {
                index,
                id,
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta {
                    name,
                    arguments: if args.is_empty() { None } else { Some(args) },
                }),
            });
        }
        out
    }
}


/// Coerce a raw parameter text value to the most-specific JSON type.
///
/// Mirror-image of the render-side logic in
/// `laiath-core::model::chat_template::render_tool_call_arguments`:
///   - If the text parses as a JSON value (number, bool, null, quoted
///     string, array, or object), use the parsed value.
///   - Otherwise, wrap as a JSON string.
///
/// This is lossy on round-trip (the text `42` parses as the number 42
/// even if the caller meant the string "42"), but lossiness is inherent
/// to the surface — unquoted bare text and quoted `"string"` are
/// represented identically once rendered by the template.
///
/// Python-style literals (`True`/`False`/`None`) are also coerced to their
/// JSON equivalents. Qwen emits these in the untyped XML parameter surface,
/// and strict `serde_json` (which only accepts lowercase `true`/`false`/`null`)
/// would otherwise leave them as the strings `"True"`/`"False"`/`"None"` — a
/// truthy string that breaks boolean-typed tools downstream (e.g. a
/// `lockDoors(unlock="False")` is taken as truthy). Over-coercion of a param whose value is *literally* the string
/// "True"/"False"/"None" is the accepted trade-off.
///
/// Schema-awareness: when
/// `declared_type` is `Some(type)`, coercion follows the param's declared
/// JSON-schema type rather than guessing. The key fix: a `string`-typed
/// param keeps a numeric/boolean-looking value verbatim as a JSON string
/// (so `echo(content=9)` -> `{"content":"9"}`, not `9`). `declared_type ==
/// None` (no tools / param not in schema) uses the schema-blind logic above.
/// Object/array parse failures and unknown declared types fall through to the
/// blind path (its JSON-then-Python-literal-then-string ladder).
pub(super) fn coerce_argument_value(text: &str, declared_type: Option<&str>) -> Value {
    // `null` (any case) -> JSON null for ANY value, schema'd or not. Hoisted above the
    // no-schema early-return so uppercase `NULL`/`Null` maps to null on
    // both paths.
    if text.trim().eq_ignore_ascii_case("null") {
        return Value::Null;
    }

    let Some(declared_type) = declared_type else {
        return coerce_blind(text);
    };

    let dt = declared_type.trim();
    match dt {
        "string" | "str" | "text" | "varchar" | "char" | "enum" => {
            // Core fix: keep the raw text verbatim as a JSON string.
            Value::String(text.to_string())
        }
        "boolean" | "bool" | "binary" => Value::Bool(text.trim().eq_ignore_ascii_case("true")),
        _ if dt.starts_with("int")
            || dt.starts_with("uint")
            || dt.starts_with("long")
            || dt.starts_with("short")
            || dt.starts_with("unsigned") =>
        {
            match text.trim().parse::<i64>() {
                Ok(n) => Value::Number(n.into()),
                Err(_) => Value::String(text.to_string()),
            }
        }
        _ if dt.starts_with("num") || dt.starts_with("float") => {
            let t = text.trim();
            match t.parse::<f64>() {
                Ok(f) => {
                    // No `.`/`e`/`E` and integer-valued -> emit an integer
                    // ("9" -> 9, "9.0" -> 9.0, "9.5" -> 9.5).
                    let maybe_int = !t.contains('.') && !t.contains('e') && !t.contains('E');
                    if maybe_int && f.fract() == 0.0 && f.is_finite() {
                        Value::Number((f as i64).into())
                    } else {
                        serde_json::Number::from_f64(f)
                            .map(Value::Number)
                            .unwrap_or_else(|| Value::String(text.to_string()))
                    }
                }
                Err(_) => Value::String(text.to_string()),
            }
        }
        _ if dt == "object"
            || dt == "array"
            || dt == "arr"
            || dt.starts_with("dict")
            || dt.starts_with("list") =>
        {
            match serde_json::from_str::<Value>(text) {
                Ok(v) => v,
                Err(_) => coerce_blind(text),
            }
        }
        // Unknown declared type -> generic fallback.
        _ => coerce_blind(text),
    }
}

/// Schema-blind coercion (the historical behavior): try JSON, then map
/// Python `True`/`False`/`None`, else wrap as a JSON string.
fn coerce_blind(text: &str) -> Value {
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        return v;
    }
    match text.trim() {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => Value::String(text.to_string()),
    }
}

/// An argument-fragment delta for call `index`.
fn push_args(out: &mut StreamingFeedOutput, index: u32, arguments: String) {
    out.tool_call_deltas.push(ToolCallDelta {
        index,
        id: None,
        r#type: None,
        function: Some(FunctionCallDelta { name: None, arguments: Some(arguments) }),
    });
}

/// `s` JSON-escaped without the surrounding quotes. Escaping is per
/// character, so the bodies of consecutive pieces concatenate to the body
/// of the whole.
fn json_string_body(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_default();
    quoted[1..quoted.len() - 1].to_string()
}

/// Length of the longest suffix of `s` that could begin a value's end (a
/// prefix of one of `VALUE_TAILS`); those bytes are held back until the
/// next chunk decides whether they belong to the value.
fn held_value_tail(s: &str) -> usize {
    VALUE_TAILS
        .iter()
        .flat_map(|tail| (1..=s.len().min(tail.len())).filter(move |&i| s.is_char_boundary(s.len() - i) && s.ends_with(&tail[..i])))
        .max()
        .unwrap_or(0)
}

/// Return the length of the longest prefix of `OPEN_TAG` that appears as
/// a suffix of `s`. Used to hold back bytes that might be the start of an
/// incomplete sentinel. Returns 0 if no such overlap exists.
fn longest_open_prefix_suffix(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    let max = s.len().min(OPEN_TAG.len() - 1);
    for i in (1..=max).rev() {
        if s.is_char_boundary(s.len() - i)
            && OPEN_TAG.is_char_boundary(i)
            && s[s.len() - i..] == OPEN_TAG[..i]
        {
            return i;
        }
    }
    0
}

impl ToolCallParser for QwenXmlToolCallParser {
    fn detect(&self, chunk: &str) -> DetectState {
        // Stateless relative to parser state — we look at the committed
        // buffer tail + the incoming chunk to classify, but do NOT mutate.
        let unconsumed = &self.buffer[self.cursor..];
        let open_count_pre = unconsumed.matches(OPEN_TAG).count();
        let close_count_pre = unconsumed.matches(CLOSE_TAG).count();
        let currently_inside = open_count_pre > close_count_pre;

        if currently_inside {
            if chunk.contains(CLOSE_TAG) {
                return DetectState::Outside;
            }
            if ends_with_prefix_of(chunk, CLOSE_TAG) {
                return DetectState::MaybeClose;
            }
            return DetectState::Inside;
        }

        if let Some(open_i) = chunk.rfind(OPEN_TAG) {
            let after_open = &chunk[open_i + OPEN_TAG.len()..];
            if after_open.contains(CLOSE_TAG) {
                return DetectState::Outside;
            }
            if ends_with_prefix_of(after_open, CLOSE_TAG) {
                return DetectState::MaybeClose;
            }
            return DetectState::Inside;
        }
        if ends_with_prefix_of(chunk, OPEN_TAG) {
            return DetectState::MaybeOpen;
        }
        DetectState::Outside
    }

    fn extract_deltas(&mut self, chunk: &str) -> Vec<ToolCallDelta> {
        // Backward-compatible thin wrapper over `feed` — discards prose.
        self.feed(chunk).tool_calls
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.cursor = 0;
        self.next_index = 0;
        self.in_progress = None;
        self.feed_pending.clear();
    }

    fn feed(&mut self, chunk: &str) -> FeedOutput {
        QwenXmlToolCallParser::feed(self, chunk)
    }

    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        QwenXmlToolCallParser::feed_streaming(self, chunk)
    }

    fn finish(&mut self) -> FinishOutput {
        QwenXmlToolCallParser::finish(self)
    }

    /// A call whose `</function>` arrived has complete arguments: only `</tool_call>` is missing.
    fn has_open_call(&self) -> bool {
        self.in_progress.as_ref().is_some_and(|ipc| !ipc.function_closed)
    }
}

/// True if a non-empty strict prefix of `needle` appears as a suffix of
/// `s`. Used to detect partial sentinels split across chunk boundaries.
fn ends_with_prefix_of(s: &str, needle: &str) -> bool {
    if s.is_empty() || needle.is_empty() {
        return false;
    }
    let max = s.len().min(needle.len() - 1);
    for i in 1..=max {
        if s.is_char_boundary(s.len() - i)
            && needle.is_char_boundary(i)
            && s[s.len() - i..] == needle[..i]
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a single XML-in-XML `<tool_call>` payload for tests. Each
    /// parameter renders as `<parameter=K>\nV\n</parameter>\n`, matching
    /// the bytes Qwen's Jinja emits. Key order matters — the tests assert
    /// that the parser preserves insertion order.
    fn payload(name: &str, args: &[(&str, &str)]) -> String {
        let mut params = String::new();
        for (k, v) in args {
            params.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
        }
        format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>")
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn single_tool_call_emits_one_delta_with_name_and_string_arg() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("get_weather", &[("city", "Paris")]));
        assert_eq!(deltas.len(), 1);
        let d = &deltas[0];
        assert_eq!(d.index, 0);
        assert!(d.id.as_deref().unwrap().starts_with("call_"));
        assert_eq!(d.r#type.as_deref(), Some("function"));
        let f = d.function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_weather"));
        // Bare `Paris` text → string coercion → JSON-quoted.
        assert_eq!(f.arguments.as_deref(), Some(r#"{"city":"Paris"}"#));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn number_and_bool_args_coerce_to_json_scalars() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "set_threshold",
            &[("count", "42"), ("enabled", "true"), ("ratio", "3.14")],
        ));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        // preserve_order keeps insertion order; numbers + bools coerce to
        // JSON scalars (not strings).
        assert_eq!(args, r#"{"count":42,"enabled":true,"ratio":3.14}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn json_object_arg_passes_through_as_object() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "configure",
            &[("opts", r#"{"debug":true,"level":3}"#)],
        ));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"opts":{"debug":true,"level":3}}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn quoted_string_arg_preserves_quotes_on_roundtrip() {
        let mut p = QwenXmlToolCallParser::new();
        // Caller emitted a quoted JSON string literal (tojson|safe path).
        let deltas = p.extract_deltas(&payload("echo", &[("msg", r#""hello""#)]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"msg":"hello"}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_tool_calls_emit_incrementing_index() {
        let mut p = QwenXmlToolCallParser::new();
        let mut text = payload("f1", &[("a", "1")]);
        text.push_str(&payload("f2", &[("b", "2")]));
        let deltas = p.extract_deltas(&text);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].index, 0);
        assert_eq!(deltas[1].index, 1);
        let id0 = deltas[0].id.as_deref().unwrap();
        let id1 = deltas[1].id.as_deref().unwrap();
        assert!(id0.starts_with("call_") && id1.starts_with("call_"));
        assert_ne!(id0, id1);
        assert_eq!(
            deltas[0].function.as_ref().unwrap().name.as_deref(),
            Some("f1")
        );
        assert_eq!(
            deltas[1].function.as_ref().unwrap().name.as_deref(),
            Some("f2")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn multi_parameter_preserves_insertion_order() {
        let mut p = QwenXmlToolCallParser::new();
        // Keys intentionally NOT alphabetical — if preserve_order regresses,
        // this test catches it immediately.
        let deltas = p.extract_deltas(&payload(
            "call",
            &[("zebra", "1"), ("alpha", "2"), ("middle", "3")],
        ));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"zebra":1,"alpha":2,"middle":3}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn sentinel_split_across_chunks_still_extracts_call() {
        let mut p = QwenXmlToolCallParser::new();
        let full = payload("f", &[("x", "1")]);
        // Split inside OPEN_TAG.
        let (a, b) = full.split_at(6); // "<tool_"
        assert!(p.extract_deltas(a).is_empty());
        let deltas = p.extract_deltas(b);
        assert_eq!(deltas.len(), 1);
        assert_eq!(
            deltas[0].function.as_ref().unwrap().name.as_deref(),
            Some("f")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn body_split_across_chunks_still_extracts() {
        let mut p = QwenXmlToolCallParser::new();
        let full = payload("f", &[("x", "1")]);
        let open_end = OPEN_TAG.len() + 5;
        let (a, b) = full.split_at(open_end);
        assert!(p.extract_deltas(a).is_empty());
        let deltas = p.extract_deltas(b);
        assert_eq!(deltas.len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_tool_call_returns_empty() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas("plain prose response with no tool call markers");
        assert!(deltas.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn malformed_body_without_function_block_is_silently_skipped() {
        let mut p = QwenXmlToolCallParser::new();
        let bad = "<tool_call>\njust prose without function wrapper\n</tool_call>";
        let deltas = p.extract_deltas(bad);
        assert!(deltas.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn empty_function_name_is_skipped() {
        let mut p = QwenXmlToolCallParser::new();
        let text = "<tool_call>\n<function=>\n</function>\n</tool_call>";
        let deltas = p.extract_deltas(text);
        assert!(deltas.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn function_with_no_parameters_emits_empty_arguments() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("ping", &[]));
        assert_eq!(deltas.len(), 1);
        assert_eq!(
            deltas[0].function.as_ref().unwrap().arguments.as_deref(),
            Some("{}")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn truncated_parameter_block_emits_partial_arguments() {
        // `<parameter=k>` opened but no closing `</parameter>` — parser
        // should stop at that point and emit whatever parameters it already
        // accumulated (zero here). Defense against a malformed assistant
        // emission mid-stream; does not panic.
        let mut p = QwenXmlToolCallParser::new();
        let text =
            "<tool_call>\n<function=f>\n<parameter=k>\nvalue_but_no_close\n</function>\n</tool_call>";
        let deltas = p.extract_deltas(text);
        assert_eq!(deltas.len(), 1);
        assert_eq!(
            deltas[0].function.as_ref().unwrap().arguments.as_deref(),
            Some("{}")
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_outside_before_any_tag() {
        let p = QwenXmlToolCallParser::new();
        assert_eq!(p.detect("plain text"), DetectState::Outside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_maybe_open_on_partial_open_tag() {
        let p = QwenXmlToolCallParser::new();
        assert_eq!(p.detect("prefix<tool_"), DetectState::MaybeOpen);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_inside_after_open_not_closed() {
        let mut p = QwenXmlToolCallParser::new();
        // Feed the open + partial body so buffer state says "inside".
        p.extract_deltas("<tool_call>\n<function=");
        assert_eq!(p.detect("get_weather"), DetectState::Inside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_maybe_close_on_partial_close_tag() {
        let mut p = QwenXmlToolCallParser::new();
        // Feed the full tool call body without the closing </tool_call>.
        // The streaming parser advances past </function> (emitting the
        // first delta + closing }), so internal state is function_closed
        // with cursor past </function>. The detect() method sees the
        // unconsumed region as empty, and the chunk "</tool" doesn't
        // match any OPEN_TAG prefix, so it returns Outside.
        // (Phase-4 behavioral change: detect() is no longer used by the
        // Router; it uses feed()/feed_streaming() directly.)
        p.extract_deltas("<tool_call>\n<function=f>\n</function>");
        assert_eq!(p.detect("</tool"), DetectState::Outside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn detect_outside_after_complete_tool_call() {
        let mut p = QwenXmlToolCallParser::new();
        p.extract_deltas(&payload("f", &[]));
        assert_eq!(p.detect("tail prose"), DetectState::Outside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reset_clears_state() {
        let mut p = QwenXmlToolCallParser::new();
        let first = p.extract_deltas(&payload("f", &[]));
        assert_eq!(p.next_index, 1);
        p.reset();
        assert_eq!(p.next_index, 0);
        assert!(p.buffer.is_empty());
        assert_eq!(p.cursor, 0);
        // After reset, index counting starts over but ids stay unique.
        let deltas = p.extract_deltas(&payload("g", &[]));
        assert_eq!(deltas[0].index, 0);
        assert_ne!(deltas[0].id, first[0].id);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn tool_call_ids_unique_across_requests() {
        // Regression: ids were `call_<per-request counter>`, so turn 2 of a
        // conversation reused `call_1` already present in the history.
        let text = format!("{}{}", payload("f", &[("a", "1")]), payload("g", &[("b", "2")]));
        let ids = |text: &str| -> Vec<String> {
            QwenXmlToolCallParser::new()
                .feed(text)
                .tool_calls
                .into_iter()
                .map(|d| d.id.unwrap())
                .collect()
        };
        let turn1 = ids(&text);
        let turn2 = ids(&text);
        assert_eq!(turn1.len(), 2);
        assert_eq!(turn2.len(), 2);
        for id in turn1.iter().chain(turn2.iter()) {
            assert!(id.starts_with("call_"), "{id}");
            assert_eq!(id.len(), "call_".len() + 32, "{id}");
        }
        assert_ne!(turn1[0], turn1[1]);
        assert_ne!(turn2[0], turn2[1]);
        assert!(turn1.iter().all(|id| !turn2.contains(id)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feed_splits_prose_and_tool_calls() {
        let mut p = QwenXmlToolCallParser::new();
        let mut text = String::from("prelude text ");
        text.push_str(&payload("f", &[("x", "1")]));
        text.push_str(" middle ");
        text.push_str(&payload("g", &[("y", "2")]));
        text.push_str(" epilogue");
        let out = p.feed(&text);
        assert_eq!(out.tool_calls.len(), 2);
        assert!(
            !out.prose.contains("<tool_call>") && !out.prose.contains("</tool_call>"),
            "prose leaked sentinel bytes: {:?}",
            out.prose
        );
        assert!(out.prose.contains("prelude text"));
        assert!(out.prose.contains("middle"));
        assert!(out.prose.contains("epilogue"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feed_holds_back_partial_open_sentinel() {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed("talking then <tool_");
        // The "<tool_" tail is held back, not emitted as prose.
        assert_eq!(out.prose, "talking then ");
        assert!(out.tool_calls.is_empty());
        // Complete the sentinel + body in a second feed.
        let out2 = p.feed("call>\n<function=f>\n</function>\n</tool_call> done");
        assert_eq!(out2.tool_calls.len(), 1);
        assert_eq!(out2.prose, " done");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feed_prose_before_and_after_single_call() {
        let mut p = QwenXmlToolCallParser::new();
        let text = format!("hello {} world", payload("t", &[("a", "1")]));
        let out = p.feed(&text);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.prose, "hello  world");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feed_empty_chunk_empty_output() {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed("");
        assert!(out.prose.is_empty());
        assert!(out.tool_calls.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn buffer_reclaim_after_large_consumed_prefix() {
        let mut p = QwenXmlToolCallParser::new();
        // Emit many small tool calls so cursor crosses the 4 KiB threshold.
        let one = payload("t", &[("k", "\"v\"")]);
        let mut text = String::new();
        while text.len() < 5000 {
            text.push_str(&one);
        }
        let n_expected = text.matches(OPEN_TAG).count();
        let deltas = p.extract_deltas(&text);
        assert_eq!(deltas.len(), n_expected);
        assert!(
            p.buffer.len() < 5000,
            "buffer not reclaimed: len={}",
            p.buffer.len()
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen_jinja_snapshot_format_parses() {
        // Byte-exact end-to-end: this is the exact text between
        // <tool_call> and </tool_call> in scenario 03's rendered snapshot.
        // Locks the "what a real Qwen3.5/3.6 model will emit" contract.
        // Any regression in the parser (or a render-side change that
        // mutates this surface) is caught here.
        let scenario_03_body = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(scenario_03_body);
        assert_eq!(deltas.len(), 1);
        let d = &deltas[0];
        assert_eq!(d.function.as_ref().unwrap().name.as_deref(), Some("get_weather"));
        assert_eq!(
            d.function.as_ref().unwrap().arguments.as_deref(),
            Some(r#"{"city":"Paris"}"#)
        );
    }

    // ---- EXT gap coverage (ext-framework-test-analysis.md Part III) ----
    // P1-B → all_json_value_types_preserved
    // P1-C → escaped_strings_in_args_preserved + cjk_and_emoji_args_preserved
    // P2   → streaming_equals_nonstreaming_result (Principle 2: equivalence invariant)
    // P1-A → parallel_same_name_calls_get_distinct_ids (distinct IDs for same-name calls)
    // P1   → malformed_xml_various_shapes_silently_skipped (Principle 1 #8: malformed robustness)
    // P3   → feed_streaming_reconstruction_cross_product (Principle 3: chunk boundary stress)

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::approx_constant)] // 3.14 is parsed test data, not PI
    fn all_json_value_types_preserved() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "multi_type",
            &[
                ("msg", r#""hello""#),
                ("count", "42"),
                ("ratio", "3.14"),
                ("flag", "true"),
                ("empty", "null"),
                ("items", "[1,2,3]"),
                ("cfg", r#"{"a":{"b":1}}"#),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args_str = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(args_str).unwrap();
        let obj = args.as_object().unwrap();
        assert!(obj["msg"].is_string());
        assert_eq!(obj["msg"].as_str().unwrap(), "hello");
        assert!(obj["count"].is_i64());
        assert_eq!(obj["count"].as_i64().unwrap(), 42);
        assert!(obj["ratio"].is_f64());
        assert!((obj["ratio"].as_f64().unwrap() - 3.14).abs() < 1e-12);
        assert!(obj["flag"].is_boolean());
        assert!(obj["flag"].as_bool().unwrap());
        assert!(obj["empty"].is_null());
        assert!(obj["items"].is_array());
        assert_eq!(obj["items"].as_array().unwrap().len(), 3);
        assert!(obj["cfg"].is_object());
        assert_eq!(obj["cfg"]["a"]["b"].as_i64().unwrap(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn escaped_strings_in_args_preserved() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "escapes",
            &[
                ("text", r#""line1\nline2""#),
                ("path", r#""C:\\Users\\test""#),
                ("tab", r#""col1\tcol2""#),
                ("unicode", r#""世界""#),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args_str = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(args_str).unwrap();
        let obj = args.as_object().unwrap();
        assert_eq!(obj["text"].as_str().unwrap(), "line1\nline2");
        assert_eq!(obj["path"].as_str().unwrap(), "C:\\Users\\test");
        assert_eq!(obj["tab"].as_str().unwrap(), "col1\tcol2");
        assert_eq!(obj["unicode"].as_str().unwrap(), "\u{4e16}\u{754c}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cjk_and_emoji_args_preserved() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "i18n",
            &[
                ("city", "\u{5317}\u{4eac}"),
                ("mood", "\"\u{1f60a}\""),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args_str = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let args: serde_json::Value = serde_json::from_str(args_str).unwrap();
        let obj = args.as_object().unwrap();
        // Bare CJK text is not valid JSON, so coerced to string.
        assert_eq!(obj["city"].as_str().unwrap(), "\u{5317}\u{4eac}");
        // Quoted emoji is valid JSON string, preserved as-is.
        assert_eq!(obj["mood"].as_str().unwrap(), "\u{1f60a}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streaming_equals_nonstreaming_result() {
        let full = format!(
            "intro {}{}tail",
            payload("alpha", &[("k", "1")]),
            payload("beta", &[("j", "\"v\"")]),
        );

        // Non-streaming: single feed.
        let mut p_bulk = QwenXmlToolCallParser::new();
        let out_bulk = p_bulk.feed(&full);

        // Streaming: char-by-char feed, accumulate outputs.
        let mut p_stream = QwenXmlToolCallParser::new();
        let mut stream_prose = String::new();
        let mut stream_calls: Vec<ToolCallDelta> = Vec::new();
        for ch in full.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let out = p_stream.feed(s);
            stream_prose.push_str(&out.prose);
            stream_calls.extend(out.tool_calls);
        }

        assert_eq!(out_bulk.tool_calls.len(), stream_calls.len());
        for (b, s) in out_bulk.tool_calls.iter().zip(stream_calls.iter()) {
            assert_eq!(b.index, s.index);
            assert_eq!(
                b.function.as_ref().unwrap().name,
                s.function.as_ref().unwrap().name,
            );
            assert_eq!(
                b.function.as_ref().unwrap().arguments,
                s.function.as_ref().unwrap().arguments,
            );
        }
        // Prose content should match (may differ in whitespace accumulation
        // order, but the total collected chars must be equal).
        assert_eq!(out_bulk.prose, stream_prose);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn parallel_same_name_calls_get_distinct_ids() {
        let mut p = QwenXmlToolCallParser::new();
        let mut text = payload("get_weather", &[("city", "Paris")]);
        text.push_str(&payload("get_weather", &[("city", "London")]));
        let deltas = p.extract_deltas(&text);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].index, 0);
        assert_eq!(deltas[1].index, 1);
        assert_ne!(deltas[0].id, deltas[1].id);
        assert_eq!(
            deltas[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather"),
        );
        assert_eq!(
            deltas[1].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather"),
        );
        // Verify different arguments.
        let args0: serde_json::Value =
            serde_json::from_str(deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap())
                .unwrap();
        let args1: serde_json::Value =
            serde_json::from_str(deltas[1].function.as_ref().unwrap().arguments.as_deref().unwrap())
                .unwrap();
        assert_eq!(args0["city"].as_str().unwrap(), "Paris");
        assert_eq!(args1["city"].as_str().unwrap(), "London");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn malformed_xml_various_shapes_silently_skipped() {
        // Sub-case 1: body is not XML at all.
        {
            let mut p = QwenXmlToolCallParser::new();
            let deltas = p.extract_deltas("<tool_call>\nnot xml at all\n</tool_call>");
            assert!(deltas.is_empty(), "non-XML body should produce 0 deltas");
        }
        // Sub-case 2: empty function name.
        {
            let mut p = QwenXmlToolCallParser::new();
            let deltas =
                p.extract_deltas("<tool_call>\n<function=>\n</function>\n</tool_call>");
            assert!(deltas.is_empty(), "empty function name should produce 0 deltas");
        }
        // Sub-case 3: unclosed parameter + missing </function>.
        {
            let mut p = QwenXmlToolCallParser::new();
            let deltas = p.extract_deltas(
                "<tool_call>\n<function=f>\n<parameter=k>\n</tool_call>",
            );
            assert!(
                deltas.is_empty(),
                "unclosed param without </function> should produce 0 deltas"
            );
        }
        // Sub-case 4: empty body.
        {
            let mut p = QwenXmlToolCallParser::new();
            let deltas = p.extract_deltas("<tool_call>\n</tool_call>");
            assert!(deltas.is_empty(), "empty body should produce 0 deltas");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn feed_streaming_reconstruction_cross_product() {
        let full = format!(
            "prelude {}  middle {} end",
            payload("f1", &[("a", "1")]),
            payload("f2", &[("b", "2")]),
        );

        for chunk_size in [1, 3, 7, 50, 9999] {
            let mut p = QwenXmlToolCallParser::new();
            let mut prose = String::new();
            let mut calls: Vec<ToolCallDelta> = Vec::new();

            let bytes = full.as_bytes();
            let mut offset = 0;
            while offset < bytes.len() {
                let end = (offset + chunk_size).min(bytes.len());
                // Ensure we don't split inside a multi-byte char.
                let end = if full.is_char_boundary(end) {
                    end
                } else {
                    let mut e = end;
                    while e < bytes.len() && !full.is_char_boundary(e) {
                        e += 1;
                    }
                    e
                };
                let chunk = &full[offset..end];
                let out = p.feed(chunk);
                prose.push_str(&out.prose);
                calls.extend(out.tool_calls);
                offset = end;
            }

            assert_eq!(
                calls.len(),
                2,
                "chunk_size={chunk_size}: expected 2 tool calls, got {}",
                calls.len()
            );
            assert_eq!(
                calls[0].function.as_ref().unwrap().name.as_deref(),
                Some("f1"),
                "chunk_size={chunk_size}: first call name mismatch",
            );
            assert_eq!(
                calls[1].function.as_ref().unwrap().name.as_deref(),
                Some("f2"),
                "chunk_size={chunk_size}: second call name mismatch",
            );
            assert!(
                prose.contains("prelude"),
                "chunk_size={chunk_size}: prose missing 'prelude'",
            );
            assert!(
                prose.contains("middle"),
                "chunk_size={chunk_size}: prose missing 'middle'",
            );
            assert!(
                prose.contains("end"),
                "chunk_size={chunk_size}: prose missing 'end'",
            );
            assert!(
                !prose.contains("<tool_call>") && !prose.contains("</tool_call>"),
                "chunk_size={chunk_size}: prose leaked sentinel bytes: {prose:?}",
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_single_tool_weather_dallas() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "get_current_weather",
            &[("city", "Dallas"), ("state", "TX"), ("unit", "fahrenheit")],
        ));
        assert_eq!(deltas.len(), 1);
        let f = deltas[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["city"].as_str().unwrap(), "Dallas");
        assert_eq!(args["state"].as_str().unwrap(), "TX");
        assert_eq!(args["unit"].as_str().unwrap(), "fahrenheit");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_single_tool_with_content_prefix() {
        let mut p = QwenXmlToolCallParser::new();
        let input = format!(
            "Sure! Let me check the weather for you.{}",
            payload(
                "get_current_weather",
                &[("city", "Dallas"), ("state", "TX"), ("unit", "fahrenheit")],
            ),
        );
        let out = p.feed(&input);
        assert!(
            out.prose.contains("Sure! Let me check"),
            "prose should contain the content prefix, got: {:?}",
            out.prose,
        );
        assert_eq!(out.tool_calls.len(), 1);
        let f = out.tool_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_multiline_json_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "calculate_area",
            &[
                ("shape", "rectangle"),
                ("dimensions", "{\"width\": 10, \n \"height\": 20}"),
                ("precision", "2"),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        // The multiline JSON object is parsed as an object, not a string.
        let dims = &args["dimensions"];
        assert!(dims.is_object(), "dimensions should be an object, got: {dims}");
        assert_eq!(dims["width"].as_i64().unwrap(), 10);
        assert_eq!(dims["height"].as_i64().unwrap(), 20);
        // "2" parses as the number 2.
        assert_eq!(args["precision"].as_i64().unwrap(), 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_parallel_tools_two_cities() {
        let mut p = QwenXmlToolCallParser::new();
        let input = format!(
            "{}{}",
            payload(
                "get_current_weather",
                &[("city", "Dallas"), ("state", "TX"), ("unit", "fahrenheit")],
            ),
            payload(
                "get_current_weather",
                &[("city", "Orlando"), ("state", "FL"), ("unit", "fahrenheit")],
            ),
        );
        let deltas = p.extract_deltas(&input);
        assert_eq!(deltas.len(), 2);
        assert_eq!(deltas[0].index, 0);
        assert_eq!(deltas[1].index, 1);
        let f0 = deltas[0].function.as_ref().unwrap();
        let f1 = deltas[1].function.as_ref().unwrap();
        assert_eq!(f0.name.as_deref(), Some("get_current_weather"));
        assert_eq!(f1.name.as_deref(), Some("get_current_weather"));
        let a0: serde_json::Value =
            serde_json::from_str(f0.arguments.as_deref().unwrap()).unwrap();
        let a1: serde_json::Value =
            serde_json::from_str(f1.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(a0["city"].as_str().unwrap(), "Dallas");
        assert_eq!(a1["city"].as_str().unwrap(), "Orlando");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_typed_params_with_content() {
        let mut p = QwenXmlToolCallParser::new();
        let input = format!(
            "Let me calculate that area for you.{}",
            payload(
                "calculate_area",
                &[
                    ("shape", "circle"),
                    ("dimensions", "{\"radius\": 15.5}"),
                    ("precision", "3"),
                ],
            ),
        );
        let out = p.feed(&input);
        assert!(
            out.prose.contains("Let me calculate"),
            "prose should contain prefix, got: {:?}",
            out.prose,
        );
        assert_eq!(out.tool_calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            out.tool_calls[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert!(
            (args["dimensions"]["radius"].as_f64().unwrap() - 15.5).abs() < 1e-12,
            "radius should be 15.5",
        );
        assert_eq!(args["precision"].as_i64().unwrap(), 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::approx_constant)] // 3.14 is parsed test data, not PI
    fn ext_vllm_type_conversion_all_types() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "test_types",
            &[
                ("int_param", "42"),
                ("float_param", "3.14"),
                ("bool_param", "true"),
                ("str_param", "hello world"),
                ("obj_param", "{\"key\": \"value\"}"),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        // 42 -> number
        assert!(args["int_param"].is_number());
        assert_eq!(args["int_param"].as_i64().unwrap(), 42);
        // 3.14 -> number
        assert!(args["float_param"].is_number());
        assert!((args["float_param"].as_f64().unwrap() - 3.14).abs() < 1e-12);
        // true -> bool
        assert!(args["bool_param"].is_boolean());
        assert!(args["bool_param"].as_bool().unwrap());
        // "hello world" is not valid JSON -> coerced to string
        assert!(args["str_param"].is_string());
        assert_eq!(args["str_param"].as_str().unwrap(), "hello world");
        // {"key": "value"} -> object
        assert!(args["obj_param"].is_object());
        assert_eq!(args["obj_param"]["key"].as_str().unwrap(), "value");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_missing_closing_parameter_tag() {
        // The <parameter=city> has NO </parameter> closing tag. The next
        // <parameter=state> immediately follows. Our parser looks for
        // </parameter> from the start of city's value text, so it will
        // find the </parameter> that closes state's value. This causes
        // city's value to absorb the raw text of the state parameter
        // tags, and state itself is lost. This is a known limitation. The key requirement
        // is: no panic.
        let input = "\
<tool_call>\n\
<function=get_current_weather>\n\
<parameter=city>\n\
Dallas\n\
<parameter=state>\n\
TX\n\
</parameter>\n\
<parameter=unit>\n\
fahrenheit\n\
</parameter>\n\
</function>\n\
</tool_call>";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(input);
        // Parser must not panic. It extracts a call (possibly with
        // garbled city value absorbing the state param).
        assert!(
            !deltas.is_empty(),
            "expected at least one delta (function block is present)",
        );
        let f = deltas[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        // Verify arguments parse as valid JSON (even if city absorbed
        // extra text). The unit parameter should be extracted correctly
        // since it has proper closing tags after the absorbed region.
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert!(
            args.as_object().unwrap().contains_key("unit"),
            "unit parameter should be present; args = {args}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_anyof_not_double_encoded() {
        let input =
            "<tool_call>\n<function=update_record>\n<parameter=data>\n{\"key\": \"value\", \"count\": 42}\n</parameter>\n</function>\n</tool_call>";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(input);
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        // The object must be a nested object, NOT a double-encoded string.
        let data = &args["data"];
        assert!(
            data.is_object(),
            "data should be an object, not double-encoded string; got: {data}",
        );
        assert_eq!(data["key"].as_str().unwrap(), "value");
        assert_eq!(data["count"].as_i64().unwrap(), 42);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_no_double_serialization_string_args() {
        let input =
            "<tool_call>\n<function=greet>\n<parameter=message>\nhello world\n</parameter>\n</function>\n</tool_call>";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(input);
        assert_eq!(deltas.len(), 1);
        let raw_args = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        assert_eq!(raw_args, r#"{"message":"hello world"}"#);
        // Must NOT contain escaped quotes around the value (double-serialized).
        assert!(
            !raw_args.contains(r#"\"hello world\""#),
            "arguments should not be double-serialized: {raw_args}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_none_filtered_malformed_plus_valid() {
        // First block: malformed — <function=bad_func has NO > after the name.
        // The parser's find('>') will find the > inside <parameter=city>,
        // producing a garbled name. This is acceptable; the important thing
        // is no panic and the valid second block is also extracted.
        let malformed = "<tool_call>\n<function=bad_func\n<parameter=city>Dallas</parameter>\n</function>\n</tool_call>";
        let valid = payload("get_current_weather", &[("city", "Dallas"), ("state", "TX")]);
        let input = format!("{malformed}{valid}");
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&input);
        // No panic is the primary assertion. The valid call must be present.
        assert!(
            !deltas.is_empty(),
            "expected at least one delta from the valid tool_call block",
        );
        assert!(
            deltas.len() <= 2,
            "expected at most 2 deltas (malformed may or may not extract); got {}",
            deltas.len(),
        );
        // The last delta should be the valid one.
        let last = deltas.last().unwrap();
        let last_f = last.function.as_ref().unwrap();
        assert_eq!(last_f.name.as_deref(), Some("get_current_weather"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_vllm_streaming_multi_param_single_chunk() {
        let chunks = [
            "<tool_call>",
            "\n<function=get_current_weather>",
            "\n",
            "<parameter=city>\nDallas\n</parameter>\n<parameter=state>\nTX\n</parameter>\n<parameter=unit>\nfahrenheit\n</parameter>",
            "\n</function>",
            "\n</tool_call>",
        ];
        let mut p = QwenXmlToolCallParser::new();
        let mut all_calls: Vec<ToolCallDelta> = Vec::new();
        for chunk in &chunks {
            let out = p.feed(chunk);
            all_calls.extend(out.tool_calls);
        }
        assert_eq!(all_calls.len(), 1);
        let f = all_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["city"].as_str().unwrap(), "Dallas");
        assert_eq!(args["state"].as_str().unwrap(), "TX");
        assert_eq!(args["unit"].as_str().unwrap(), "fahrenheit");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_integer_parameter_conversion() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "get_current_weather",
            &[("location", "Tokyo"), ("days", "5")],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert!(
            args["days"].is_number(),
            "days should be a number (not string), got: {}",
            args["days"],
        );
        assert_eq!(args["days"].as_i64().unwrap(), 5);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_boolean_parameter_conversion() {
        // Python-style `True`. JSON parse fails first (`True` is
        // not valid JSON), then `coerce_argument_value` maps the Python literal
        // `True` -> boolean true. (Previously this was a
        // known divergence that left the value as the string "True"; issue
        // #777's base_68 showed `unlock="False"` then read as a truthy string.)
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "sql_interpreter",
            &[("query", "SELECT 1"), ("dry_run", "True")],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert!(
            args["dry_run"].is_boolean(),
            "dry_run should coerce Python `True` -> boolean true, got: {}",
            args["dry_run"],
        );
        assert!(args["dry_run"].as_bool().unwrap());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_python_false_and_none_literals_coerce() {
        // issue #777 base_68: model emits `<parameter=unlock>False</parameter>`;
        // strict serde_json can't parse Python `False`/`None`, so without
        // coercion they degrade to truthy strings. Confirm both coerce.
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "lockDoors",
            &[("unlock", "False"), ("note", "None")],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap(),
        )
        .unwrap();
        assert!(!args["unlock"].as_bool().unwrap(), "got: {}", args["unlock"]);
        assert!(args["note"].is_null(), "Python None -> JSON null, got: {}", args["note"]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_complex_array_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "TodoWrite",
            &[(
                "todos",
                "[{\"content\": \"Buy groceries\", \"status\": \"pending\"}, {\"content\": \"Finish report\", \"status\": \"completed\"}]",
            )],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        let todos = args["todos"].as_array().unwrap();
        assert_eq!(todos.len(), 2);
        assert_eq!(todos[0]["content"].as_str().unwrap(), "Buy groceries");
        assert_eq!(todos[0]["status"].as_str().unwrap(), "pending");
        assert_eq!(todos[1]["content"].as_str().unwrap(), "Finish report");
        assert_eq!(todos[1]["status"].as_str().unwrap(), "completed");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_empty_parameter_value() {
        // Empty value between parameter tags (just two newlines).
        let input =
            "<tool_call>\n<function=get_current_weather>\n<parameter=location>\n\n</parameter>\n</function>\n</tool_call>";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(input);
        assert_eq!(deltas.len(), 1, "empty parameter should still produce a delta");
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        // After stripping the leading \n and trailing \n from "\n\n", the
        // remaining value is "" (empty string). Not valid JSON, so coerced
        // to string.
        assert_eq!(
            args["location"].as_str().unwrap(),
            "",
            "empty parameter value should coerce to empty string",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_parameter_with_special_characters() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "sql_interpreter",
            &[("query", "SELECT * FROM users WHERE name = 'John \"Doe\"'")],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        let query = args["query"].as_str().unwrap();
        // The raw text contains single quotes and unescaped double quotes,
        // so it is not valid JSON and gets coerced to a JSON string. The
        // original single quotes and double quotes should be preserved in
        // the string value.
        assert!(
            query.contains("'John"),
            "single quotes should be preserved, got: {query}",
        );
        assert!(
            query.contains("Doe"),
            "content around quotes should be preserved, got: {query}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_incomplete_tool_call_no_crash() {
        // Truncated input: no closing tags at all.
        let input = "<tool_call>\n<function=get_current_weather>\n<parameter=location>London";
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed(input);
        // Primary assertion: no panic. Deltas should be empty because the
        // <tool_call> block is never closed.
        assert!(
            out.tool_calls.is_empty(),
            "incomplete tool_call should not produce deltas",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_has_tool_call_detection() {
        // Test detect() on various inputs.
        let p = QwenXmlToolCallParser::new();

        // "<tool_call>" is the exact open sentinel -- detect should NOT
        // return Outside (it is Inside or MaybeClose depending on state).
        let state = p.detect("<tool_call>");
        assert_ne!(
            state,
            DetectState::Outside,
            "exact <tool_call> sentinel should not be Outside",
        );

        // Text containing <tool_call> somewhere in the middle.
        let state = p.detect("text <tool_call> more");
        assert_ne!(
            state,
            DetectState::Outside,
            "text containing <tool_call> should not be Outside",
        );

        // Plain text without any sentinel.
        let state = p.detect("plain text only");
        assert_eq!(state, DetectState::Outside);

        // Empty string.
        let state = p.detect("");
        assert_eq!(state, DetectState::Outside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_streaming_single_tool_call() {
        let chunks = [
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>",
            "Boston",
            "</parameter>",
            "<parameter=unit>celsius</parameter>",
            "</function>",
            "</tool_call>",
        ];
        let mut p = QwenXmlToolCallParser::new();
        let mut all_calls: Vec<ToolCallDelta> = Vec::new();
        for chunk in &chunks {
            let out = p.feed(chunk);
            all_calls.extend(out.tool_calls);
        }
        assert_eq!(all_calls.len(), 1);
        let f = all_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        // "Boston" without surrounding \n is passed as-is (no \n stripping
        // needed since the raw value is "Boston" with no leading/trailing
        // newlines). Coerced to string.
        assert_eq!(args["location"].as_str().unwrap(), "Boston");
        assert_eq!(args["unit"].as_str().unwrap(), "celsius");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_sglang_streaming_with_text_and_tool() {
        let chunks = [
            "Let me ",
            "help you.\n\n",
            "<tool_call>",
            "<function=get_current_weather>",
            "<parameter=location>Paris</parameter>",
            "</function>",
            "</tool_call>",
        ];
        let mut p = QwenXmlToolCallParser::new();
        let mut all_prose = String::new();
        let mut all_calls: Vec<ToolCallDelta> = Vec::new();
        for chunk in &chunks {
            let out = p.feed(chunk);
            all_prose.push_str(&out.prose);
            all_calls.extend(out.tool_calls);
        }
        assert_eq!(all_calls.len(), 1);
        let f = all_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert_eq!(args["location"].as_str().unwrap(), "Paris");
        assert!(
            all_prose.contains("Let me"),
            "prose should contain 'Let me', got: {all_prose:?}",
        );
        assert!(
            all_prose.contains("help you"),
            "prose should contain 'help you', got: {all_prose:?}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_llamacpp_required_tool_call_test_tool() {
        // Tool "test" with param success: boolean (const true).
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("test", &[("success", "true")]));
        assert_eq!(deltas.len(), 1);
        let f = deltas[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("test"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert!(
            args.as_object().unwrap().contains_key("success"),
            "arguments should contain 'success' key",
        );
        assert!(args["success"].as_bool().unwrap());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_llamacpp_weather_istanbul_pattern() {
        // Expects get_current_weather with location matching Istanbul.
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "get_current_weather",
            &[("location", "Istanbul, Turkey")],
        ));
        assert_eq!(deltas.len(), 1);
        let f = deltas[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("get_current_weather"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        assert!(
            args["location"].as_str().unwrap().contains("Istanbul"),
            "location should contain Istanbul",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_llamacpp_calc_result_multi_turn_no_second_call() {
        // Multi-turn scenario: model returns text only (no tool call).
        // Parser should produce zero deltas.
        let text_only =
            "The result of sin(30\u{00b0}) is approximately 0.5, which means...";
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(text_only);
        assert!(
            deltas.is_empty(),
            "text-only response should produce 0 deltas",
        );
        // Also verify via feed() that all content is prose.
        let mut p2 = QwenXmlToolCallParser::new();
        let out = p2.feed(text_only);
        assert!(
            out.tool_calls.is_empty(),
            "feed() should produce 0 tool_calls for text-only input",
        );
        assert!(
            !out.prose.is_empty(),
            "feed() should emit the text as prose",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_llamacpp_python_tool_hello_world() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "python",
            &[("code", "print(\"Hello, World!\")")],
        ));
        assert_eq!(deltas.len(), 1);
        let f = deltas[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("python"));
        let args: serde_json::Value =
            serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
        let code = args["code"].as_str().unwrap();
        assert!(
            code.contains("Hello, World!"),
            "code should contain Hello, World!, got: {code}",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_pure_json_object_in_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas(&payload("query", &[("data", r#"{"name":"John","age":30}"#)]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(v["data"]["name"], "John");
        assert_eq!(v["data"]["age"], 30);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_json_with_whitespace_tolerance() {
        let mut p = QwenXmlToolCallParser::new();
        // Manually build input with extra whitespace around the parameter value.
        let input = "<tool_call>\n<function=f>\n<parameter=x>\n   {\"key\": \"value\"}   \n</parameter>\n</function>\n</tool_call>";
        let deltas = p.extract_deltas(input);
        assert_eq!(deltas.len(), 1);
        let args = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(v["x"]["key"], "value");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_nested_json_deep() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "deep",
            &[("obj", r#"{"outer":{"inner":{"deep":"value"}}}"#)],
        ));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(args).unwrap();
        assert_eq!(v["obj"]["outer"]["inner"]["deep"], "value");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_json_with_unicode_world() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas(&payload("greet", &[("message", r#""Hello, 世界!""#)]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref()
            .unwrap();
        assert!(args.contains("\u{4e16}\u{754c}"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_no_json_plain_text_no_false_positive() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas("This is just plain text without any JSON or tool calls.");
        assert!(deltas.is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_invalid_json_unquoted_key_in_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas(&payload("query", &[("data", "{name: \"John\", age: 30}")]));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        // `{name: "John", age: 30}` is NOT valid JSON (unquoted keys).
        // Coercion wraps it as a JSON string.
        assert!(
            args["data"].is_string(),
            "invalid JSON should be coerced to a string, got: {}",
            args["data"],
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_thinking_fallback_tool_call_in_think_block() {
        let mut p = QwenXmlToolCallParser::new();
        let input = "<think>Let me think about this...</think><tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a.py\n</parameter>\n</function>\n</tool_call>";
        let out = p.feed(input);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(
            out.tool_calls[0]
                .function
                .as_ref()
                .unwrap()
                .name
                .as_deref(),
            Some("read_file"),
        );
        assert!(
            out.prose.contains("Let me think"),
            "prose should contain thinking text, got: {:?}",
            out.prose,
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_tool_call_after_think_block_prose_separated() {
        let mut p = QwenXmlToolCallParser::new();
        let input = format!(
            "<think>\nI need to check the weather.\n</think>\n{}",
            payload("get_weather", &[("city", "Tokyo")]),
        );
        let out = p.feed(&input);
        assert_eq!(out.tool_calls.len(), 1);
        assert!(
            out.prose.contains("I need to check the weather"),
            "prose should contain thinking text, got: {:?}",
            out.prose,
        );
        assert!(
            !out.prose.contains("<tool_call>"),
            "prose should not leak <tool_call> sentinel",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_schema_validation_required_field_present() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas(&payload("create_user", &[("name", "\"John\""), ("age", "30")]));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["name"], "John");
        assert_eq!(args["age"], 30);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_additional_properties_accepted() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "f",
            &[("expected", "1"), ("extra_field", "\"bonus\"")],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["expected"], 1);
        assert_eq!(args["extra_field"], "bonus");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_empty_schema_accepts_any() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("ping", &[]));
        assert_eq!(deltas.len(), 1);
        assert_eq!(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref(),
            Some("{}"),
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_bracket_format_not_parsed_as_tool_call() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas("[Tool call: get_weather({\"city\":\"Tokyo\"})] done");
        assert!(
            deltas.is_empty(),
            "bracket format should not be parsed as XML tool call",
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_array_items_in_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas =
            p.extract_deltas(&payload("process", &[("items", "[\"a\", \"b\", \"c\"]")]));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert!(args["items"].is_array());
        assert_eq!(args["items"].as_array().unwrap().len(), 3);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_null_value_parameter() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("clear", &[("data", "null")]));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert!(args["data"].is_null());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ext_omlx_numeric_coercion_int_and_float() {
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload(
            "config",
            &[
                ("count", "5"),
                ("ratio", "3.14"),
                ("verbose", "true"),
                ("nothing", "null"),
            ],
        ));
        assert_eq!(deltas.len(), 1);
        let args: serde_json::Value = serde_json::from_str(
            deltas[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["count"], 5);
        assert!(
            args["ratio"].as_f64().unwrap() > 3.13
                && args["ratio"].as_f64().unwrap() < 3.15,
        );
        assert_eq!(args["verbose"], true);
        assert!(args["nothing"].is_null());
    }

    /// Build a one-tool schema map (`func -> { param -> type }`) for the
    /// schema-aware tests below.
    fn schema(func: &str, params: &[(&str, &str)]) -> HashMap<String, HashMap<String, String>> {
        let mut inner = HashMap::new();
        for (k, v) in params {
            inner.insert(k.to_string(), v.to_string());
        }
        let mut outer = HashMap::new();
        outer.insert(func.to_string(), inner);
        outer
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_string_keeps_numeric_value_as_string() {
        // BFCL multi_turn_base_6: a word-count "9" written to a file must
        // stay a string, not be coerced to int 9.
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("echo", &[("content", "string")]));
        let deltas = p.extract_deltas(&payload("echo", &[("content", "9")]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"content":"9"}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_string_keeps_boolean_literal_as_string() {
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("echo", &[("content", "string")]));
        let deltas = p.extract_deltas(&payload("echo", &[("content", "True")]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"content":"True"}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_integer_coerces() {
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("f", &[("n", "integer")]));
        let deltas = p.extract_deltas(&payload("f", &[("n", "9")]));
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"n":9}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_number_coerces() {
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("f", &[("a", "number"), ("b", "number")]));
        let deltas = p.extract_deltas(&payload("f", &[("a", "9"), ("b", "9.5")]));
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        // No `.`/`e` and integer-valued -> emit integer; "9.5" -> 9.5.
        assert_eq!(args, r#"{"a":9,"b":9.5}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_boolean_coerces() {
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema(
            "f",
            &[("a", "boolean"), ("b", "boolean"), ("c", "boolean")],
        ));
        let deltas = p.extract_deltas(&payload("f", &[("a", "false"), ("b", "False"), ("c", "true")]));
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"a":false,"b":false,"c":true}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn schema_null_is_null() {
        // `null` (any case) -> JSON null regardless of declared type.
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("f", &[("a", "string")]));
        let deltas = p.extract_deltas(&payload("f", &[("a", "null")]));
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"a":null}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_schema_uppercase_null_is_null() {
        // `null` is checked first, before the param-in-config gate. So even on the no-schema path an
        // uppercase `NULL`/`Null` coerces to JSON null (not the string).
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("f", &[("a", "NULL"), ("b", "Null")]));
        assert_eq!(deltas.len(), 1);
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"a":null,"b":null}"#);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn no_schema_falls_back_to_blind() {
        // With new() (empty schema map) the blind path is preserved: bare
        // "9" parses as JSON int 9.
        let mut p = QwenXmlToolCallParser::new();
        let deltas = p.extract_deltas(&payload("echo", &[("content", "9")]));
        let args = deltas[0].function.as_ref().unwrap().arguments.as_deref().unwrap();
        assert_eq!(args, r#"{"content":9}"#);
    }

    /// Feed `text` in pieces of `chunk_chars` characters and join the argument fragments.
    fn streamed_args(p: &mut QwenXmlToolCallParser, text: &str, chunk_chars: usize) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut args = String::new();
        for piece in chars.chunks(chunk_chars) {
            let piece: String = piece.iter().collect();
            for d in p.feed_streaming(&piece).tool_call_deltas {
                args.push_str(d.function.and_then(|f| f.arguments).as_deref().unwrap_or(""));
            }
        }
        args
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn string_value_streams_before_its_close_tag_and_matches_the_whole_call() {
        let sch = schema("write", &[("path", "string"), ("content", "string"), ("mode", "integer"), ("note", "string")]);
        let content = "line \"one\" \\ é\n\nline two </par not a tag\n";
        let text = payload("write", &[("path", "/tmp/a b"), ("content", content), ("mode", "644"), ("note", "NULL")]);
        let whole = QwenXmlToolCallParser::with_tool_schemas(sch.clone()).extract_deltas(&text);
        let want = whole[0].function.as_ref().unwrap().arguments.clone().unwrap();
        assert_eq!(
            want,
            r#"{"path":"/tmp/a b","content":"line \"one\" \\ é\n\nline two </par not a tag\n","mode":644,"note":null}"#
        );
        for chunk_chars in [1, 2, 3, 7, 50, 10_000] {
            let mut p = QwenXmlToolCallParser::with_tool_schemas(sch.clone());
            assert_eq!(streamed_args(&mut p, &text, chunk_chars), want, "chunk_chars={chunk_chars}");
        }
        // Part of the content goes out before `</parameter>` is generated.
        let mut p = QwenXmlToolCallParser::with_tool_schemas(sch);
        let cut = text.find("line two").unwrap();
        let early = streamed_args(&mut p, &text[..cut], 1);
        assert!(early.ends_with(r#""content":"line \"one\" \\ é\n"#), "{early}");
    }

    /// Non-streamed per-token path (the router's `feed` per token): feed `text` in pieces of
    /// `chunk_chars` characters through `feed()` and return each completed call's arguments.
    fn fed_args(p: &mut QwenXmlToolCallParser, text: &str, chunk_chars: usize) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut calls = Vec::new();
        for piece in chars.chunks(chunk_chars) {
            let piece: String = piece.iter().collect();
            for d in p.feed(&piece).tool_calls {
                calls.push(d.function.and_then(|f| f.arguments).unwrap_or_default());
            }
        }
        calls
    }

    /// Whole `feed`, per-token `feed` and streamed `feed_streaming` give `want` for every chunking.
    fn assert_all_paths(sch: &HashMap<String, HashMap<String, String>>, text: &str, want: &[&str]) {
        let whole = fed_args(&mut QwenXmlToolCallParser::with_tool_schemas(sch.clone()), text, usize::MAX);
        assert_eq!(whole, want, "whole feed; text={text:?}");
        for chunk_chars in [1, 2, 3, 7, 13] {
            let mut p = QwenXmlToolCallParser::with_tool_schemas(sch.clone());
            assert_eq!(fed_args(&mut p, text, chunk_chars), want, "per-token feed chunk_chars={chunk_chars}; text={text:?}");
            if want.len() == 1 {
                let mut p = QwenXmlToolCallParser::with_tool_schemas(sch.clone());
                assert_eq!(streamed_args(&mut p, text, chunk_chars), want[0], "streamed chunk_chars={chunk_chars}; text={text:?}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn string_value_missing_parameter_close_ends_at_function_close() {
        // E7 (RV-14): a string value without `</parameter>` ends at `</function>` on every
        // path, so the call completes (it streamed `{"s":"abc` before, so base's `{}` cannot
        // be its result) and the next call is not lost.
        let sch = schema("f", &[("s", "string")]);
        let open = "<tool_call>\n<function=f>\n<parameter=s>\n";
        assert_all_paths(&sch, &format!("{open}abc</function>\n</tool_call>"), &[r#"{"s":"abc"}"#]);
        assert_all_paths(&sch, &format!("{open}abc\n</function>\n</tool_call>"), &[r#"{"s":"abc"}"#]);
        assert_all_paths(&sch, &format!("{open}nu</function>\n</tool_call>"), &[r#"{"s":"nu"}"#]);
        assert_all_paths(&sch, &format!("{open}null</function>\n</tool_call>"), &[r#"{"s":null}"#]);
        let two = format!("{open}abc</function>\n</tool_call>{}", payload("f", &[("s", "two")]));
        assert_all_paths(&sch, &two, &[r#"{"s":"abc"}"#, r#"{"s":"two"}"#]);
        // `</tool_call>` alone is not a value end (as in base): the call never completes.
        assert_all_paths(&sch, &format!("{open}abc</tool_call>"), &[]);
        // Schema-blind and non-string values keep base behavior: the unclosed value is dropped.
        let blind = "<tool_call>\n<function=f>\n<parameter=k>\nabc</function>\n</tool_call>";
        assert_all_paths(&HashMap::new(), blind, &["{}"]);
        assert_all_paths(&schema("f", &[("k", "integer")]), blind, &["{}"]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn literal_function_close_inside_string_value_cuts_it_on_every_path() {
        // RV-15 / RTR-9: a `</function>` not followed by `</tool_call>` is value text, whether
        // it arrives whole or token by token; the value is not cut.
        let sch = schema("write", &[("content", "string")]);
        let text = payload("write", &[("content", "x</function>y")]);
        assert_all_paths(&sch, &text, &[r#"{"content":"x</function>y"}"#]);
        // Whitespace after the literal tag, and a literal tag followed by a partial `</tool_call>`.
        let text = payload("write", &[("content", "x</function>\n  </tool y")]);
        assert_all_paths(&sch, &text, &[r#"{"content":"x</function>\n  </tool y"}"#]);
        // Missing `</parameter>` with a literal tag before the real end: the value runs to the real end.
        let text = "<tool_call>\n<function=write>\n<parameter=content>\nx</function>y\n</function>\n</tool_call>";
        assert_all_paths(&sch, text, &[r#"{"content":"x</function>y"}"#]);
        // `</tool_call>` inside a value is value text on every path (unchanged from base).
        let text = payload("write", &[("content", "x</tool_call>y")]);
        assert_all_paths(&sch, &text, &[r#"{"content":"x</tool_call>y"}"#]);
        // Schema-blind: base result `{}` on every path.
        assert_all_paths(&HashMap::new(), &payload("write", &[("content", "x</function>y")]), &["{}"]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn per_token_feed_equals_whole_feed_for_well_formed_calls() {
        // The non-streamed request path feeds one token at a time (RTR-1): same calls as one feed.
        let sch = schema("write", &[("path", "string"), ("content", "string"), ("mode", "integer"), ("note", "string")]);
        let content = "line \"one\" \\ é\n\nline two </par not a tag </f </tool\n";
        let text = format!(
            "pre {} mid {} post",
            payload("write", &[("path", "/tmp/a b"), ("content", content), ("mode", "644"), ("note", "NULL")]),
            payload("write", &[("content", "nuance")])
        );
        assert_all_paths(
            &sch,
            &text,
            &[
                r#"{"path":"/tmp/a b","content":"line \"one\" \\ é\n\nline two </par not a tag </f </tool\n","mode":644,"note":null}"#,
                r#"{"content":"nuance"}"#,
            ],
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn has_open_call_until_the_call_closes() {
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("f", &[("s", "string")]));
        assert!(!ToolCallParser::has_open_call(&p));
        p.feed_streaming("<tool_call>\n<function=f>\n<parameter=s>\nab");
        assert!(ToolCallParser::has_open_call(&p));
        p.feed_streaming("c\n</parameter>\n</function>\n</tool_call>");
        assert!(!ToolCallParser::has_open_call(&p));
        p.feed_streaming("<tool_call>\n<function=f>\n");
        assert!(ToolCallParser::has_open_call(&p));
        p.finish();
        assert!(!ToolCallParser::has_open_call(&p));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn has_open_call_is_false_once_function_closes() {
        // RTR-10: after `</function>` the arguments JSON is complete; only `</tool_call>` is missing.
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("f", &[("s", "string")]));
        p.feed_streaming("<tool_call>\n<function=f>\n<parameter=s>\nok\n</parameter>\n</function>\n");
        assert!(!ToolCallParser::has_open_call(&p));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="laiath-api", api="OpenAI:/v1/chat/completions",
        judgment="deterministic-assert",
    )]
    #[test]
    fn streamed_value_holds_an_undecided_function_close_and_releases_it() {
        // RTR-9: a `</function>` inside a string value is held, never sent as an end, until the
        // next bytes decide; when they break the `</tool_call>` pattern it goes out as value text.
        let mut p = QwenXmlToolCallParser::with_tool_schemas(schema("write", &[("content", "string")]));
        let head = "<tool_call>\n<function=write>\n<parameter=content>\nab</function>\n";
        let early = streamed_args(&mut p, head, 1);
        assert_eq!(early, r#"{"content":"ab"#, "the undecided tag and its whitespace are held");
        assert!(ToolCallParser::has_open_call(&p));
        let mut rest = String::new();
        for d in p.feed_streaming("y\n</parameter>\n</function>\n</tool_call>").tool_call_deltas {
            rest.push_str(&d.function.and_then(|f| f.arguments).unwrap_or_default());
        }
        assert_eq!(format!("{early}{rest}"), r#"{"content":"ab</function>\ny"}"#);
        assert!(!ToolCallParser::has_open_call(&p));
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24f_default_parser_matches_new() {
        let mut p = QwenXmlToolCallParser::default();
        let out = p.feed("plain prose");
        assert_eq!(out.prose, "plain prose");
        assert!(out.tool_calls.is_empty());
    }

    // `NaN` parses as f64 but has no JSON number form: coercion keeps the text.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp24f_non_finite_number_stays_string() {
        assert_eq!(coerce_argument_value("NaN", Some("number")), Value::String("NaN".to_string()));
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;
    use serde_json::json;

    fn blk(name: &str, body: &str) -> String {
        format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    }

    // Malformed block (no `<function=`) is skipped up to its close tag; trailing prose survives.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_stream_malformed_block_skipped() {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed_streaming("<tool_call>junk</tool_call>after");
        assert!(out.tool_call_deltas.is_empty());
        assert_eq!(out.prose, "after");
    }

    // `<function=` with no `>` yet parks the cursor; the next chunk completes the call.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_stream_name_without_gt_waits() {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed_streaming("<tool_call><function=");
        assert!(out.tool_call_deltas.is_empty());
        let out = p.feed_streaming("get>\n</function>\n</tool_call>");
        assert_eq!(out.tool_call_deltas.len(), 2);
        let f0 = out.tool_call_deltas[0].function.as_ref().unwrap();
        assert_eq!(f0.name.as_deref(), Some("get"));
        let f1 = out.tool_call_deltas[1].function.as_ref().unwrap();
        assert_eq!(f1.arguments.as_deref(), Some("{}"));
        assert!(out.call_completed);
    }

    // Empty function name: skipped when the block closes, parked when it does not.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_stream_empty_name_skipped_or_parked() {
        let mut p = QwenXmlToolCallParser::new();
        let out = p.feed_streaming("<tool_call><function=>x</tool_call>tail");
        assert!(out.tool_call_deltas.is_empty());
        assert_eq!(out.prose, "tail");
        let mut q = QwenXmlToolCallParser::new();
        let out = q.feed_streaming("<tool_call><function=>");
        assert!(out.tool_call_deltas.is_empty());
        assert!(out.prose.is_empty());
    }

    // More than 4096 consumed bytes of prose drains the buffer; parsing continues afterwards.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_stream_buffer_drain_after_long_prose() {
        let mut p = QwenXmlToolCallParser::new();
        let long = "a".repeat(5000);
        let out = p.feed_streaming(&long);
        assert_eq!(out.prose.len(), 5000);
        let out = p.feed_streaming(&blk("f", "<parameter=k>\nv\n</parameter>\n"));
        let args: Vec<_> = out
            .tool_call_deltas
            .iter()
            .filter_map(|d| d.function.as_ref().and_then(|f| f.arguments.clone()))
            .collect();
        assert_eq!(args.concat(), "{\"k\":\"v\"}");
    }

    // A call split over two `feed` calls is held until it completes, then emitted coalesced.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_feed_split_call_coalesces() {
        let mut p = QwenXmlToolCallParser::new();
        let a = p.feed("<tool_call>\n<function=f>\n<parameter=k>\n1\n</parameter>\n");
        assert!(a.tool_calls.is_empty());
        let b = p.feed("</function>\n</tool_call>");
        assert_eq!(b.tool_calls.len(), 1);
        let f = b.tool_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("f"));
        assert_eq!(f.arguments.as_deref(), Some("{\"k\":1}"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_string_like_types_keep_text() {
        for dt in ["string", "str", "text", "varchar", "char", "enum"] {
            assert_eq!(coerce_argument_value("9", Some(dt)), json!("9"), "{dt}");
        }
        assert_eq!(coerce_argument_value("NULL", Some("string")), Value::Null);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_boolean_types() {
        for dt in ["boolean", "bool", "binary"] {
            assert_eq!(coerce_argument_value(" TRUE ", Some(dt)), json!(true), "{dt}");
            assert_eq!(coerce_argument_value("no", Some(dt)), json!(false), "{dt}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_integer_types() {
        for dt in ["int", "integer", "uint8", "long", "short", "unsigned"] {
            assert_eq!(coerce_argument_value(" 12 ", Some(dt)), json!(12), "{dt}");
            assert_eq!(coerce_argument_value("1.5", Some(dt)), json!("1.5"), "{dt}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_number_types() {
        assert_eq!(coerce_argument_value("9", Some("number")), json!(9));
        assert_eq!(coerce_argument_value("9.0", Some("float")), json!(9.0));
        assert_eq!(coerce_argument_value("9.5", Some("num")), json!(9.5));
        assert_eq!(coerce_argument_value("1e3", Some("number")), json!(1000.0));
        assert_eq!(coerce_argument_value("inf", Some("number")), json!("inf"));
        assert_eq!(coerce_argument_value("abc", Some("float")), json!("abc"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_container_types() {
        for dt in ["object", "array", "arr", "dict", "dictionary", "list", "list[str]"] {
            assert_eq!(coerce_argument_value("[1,2]", Some(dt)), json!([1, 2]), "{dt}");
            assert_eq!(coerce_argument_value("{\"a\":1}", Some(dt)), json!({"a": 1}), "{dt}");
            assert_eq!(coerce_argument_value("True", Some(dt)), json!(true), "{dt}");
            assert_eq!(coerce_argument_value("oops", Some(dt)), json!("oops"), "{dt}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_coerce_unknown_type_and_blind_literals() {
        assert_eq!(coerce_argument_value("False", Some("mystery")), json!(false));
        assert_eq!(coerce_argument_value("None", Some("mystery")), Value::Null);
        assert_eq!(coerce_argument_value("7", None), json!(7));
        assert_eq!(coerce_argument_value("True", None), json!(true));
        assert_eq!(coerce_argument_value("plain", None), json!("plain"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_detect_inside_and_outside_states() {
        // Cursor parks at the open tag while `<function=` has no `>` yet: parser is "inside".
        let mut p = QwenXmlToolCallParser::new();
        p.feed_streaming("<tool_call><function=");
        assert_eq!(p.detect("x"), DetectState::Inside);
        assert_eq!(p.detect("</tool_"), DetectState::MaybeClose);
        assert_eq!(p.detect("</tool_call>"), DetectState::Outside);

        let q = QwenXmlToolCallParser::new();
        assert_eq!(q.detect("<tool_call>abc</tool_call>"), DetectState::Outside);
        assert_eq!(q.detect("a<tool_call>x</tool_c"), DetectState::MaybeClose);
        assert_eq!(q.detect("<tool_call>body"), DetectState::Inside);
        assert_eq!(q.detect("<tool_"), DetectState::MaybeOpen);
        assert_eq!(q.detect("hello"), DetectState::Outside);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28l1_ends_with_prefix_of_boundaries() {
        assert!(!ends_with_prefix_of("", "abc"));
        assert!(!ends_with_prefix_of("abc", ""));
        assert!(ends_with_prefix_of("xa", "abc"));
        assert!(!ends_with_prefix_of("xabc", "abc"));
        // `é` is 2 bytes: a byte-1 split of `s` is not a char boundary.
        assert!(!ends_with_prefix_of("é", OPEN_TAG));
        // needle boundary at 1 is not a char boundary.
        assert!(!ends_with_prefix_of("xxx", "éa"));
    }
}
