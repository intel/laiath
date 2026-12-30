// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `recipient_header` tool-call output parser (muse-glimmer).
//!
//! Grammar the model emits for a function call (the chat template's `to=<recipient>`
//! header): `to=NAME<|message|>BODY<|eom|>` (the message may also end with `<|eot|>` or
//! `<|end|>`). BODY is one of two forms. A JSON object (`{json arguments}`) is one call,
//! emitted whole once the object closes. The template's `atem` block
//! (`<atem:function_calls>`, one `<atem:invoke name="N">` per call holding one
//! `<atem:parameter name="K">V</atem:parameter>` per argument) is one call per invoke, each
//! emitted when its `</atem:invoke>` closes; names and keys carry the template's attribute
//! escaping and values its `<|` escaping, both undone here. A body that is neither form is
//! prose. The router feeds this parser the text that starts at `to=` of a function recipient
//! (not `self`, `user` or `commentary`), so a call starts at the beginning of the stream or
//! right after an end marker; the raw generation text (`<|start|>assistant to=...`) parses
//! too. The header name is the function name with a leading `functions.` recipient namespace
//! removed. Argument values keep their JSON type, except a string value whose declared schema
//! type is not a string type, which is coerced like the Qwen XML parser's
//! `coerce_argument_value`. Message markers never reach prose, an invoke cut off by the end
//! of its message is dropped, and a trailing partial marker is withheld until it resolves.

use std::collections::HashMap;

use serde_json::Value;

use super::qwen_xml::{coerce_argument_value, FeedOutput, StreamingFeedOutput};
use super::{new_call_id, DetectState, FinishOutput, ToolCallParser};
use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

const HEADER: &str = "to=";
const MESSAGE: &str = "<|message|>";
const START: &str = "<|start|>";
const ROLE: &str = "assistant";
const MARKERS: [&str; 5] = ["<|eom|>", "<|eot|>", "<|end|>", START, MESSAGE];
const ATEM_OPEN: &str = "<atem:function_calls>";
const ATEM_CLOSE: &str = "</atem:function_calls>";
const INVOKE_OPEN: &str = "<atem:invoke name=\"";
const INVOKE_CLOSE: &str = "</atem:invoke>";
const PARAM_OPEN: &str = "<atem:parameter name=\"";
const PARAM_CLOSE: &str = "</atem:parameter>";

enum PErr {
    Incomplete,
    Bad,
}

/// A parsed message body.
enum Parsed {
    /// JSON object body: function name, arguments JSON text, bytes consumed after `to=`.
    Json(String, String, usize),
    /// `<atem:function_calls>` opened: bytes consumed after `to=`.
    AtemOpen(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Atem {
    Off,
    /// Inside a `<atem:function_calls>` block.
    Block,
    /// Just after the block's closing tag: whitespace is consumed, then prose.
    After,
}

enum Role<'a> {
    /// Could still become a role prefix: wait for more text.
    Wait,
    /// Role prefix and spaces removed; the rest starts with `to=`.
    Strip(&'a str),
    No,
}

/// Streaming `recipient_header` parser. One instance per request.
#[derive(Debug)]
pub struct RecipientHeaderParser {
    buffer: String,
    cursor: usize,
    next_index: u32,
    /// True at the start of a message (stream start or after a marker): a `to=` header
    /// is only recognised there.
    at_start: bool,
    /// True when the last marker was `<|start|>`: a role prefix may precede the header.
    after_start: bool,
    atem: Atem,
    /// Bytes of invokes cut off by the end of their message.
    dropped: usize,
    tool_schemas: HashMap<String, HashMap<String, String>>,
}

impl RecipientHeaderParser {
    pub fn new() -> Self {
        Self::with_tool_schemas(HashMap::new())
    }

    /// `schemas` is `func_name -> { param_name -> declared_type_lowercased }`
    /// (`build_tool_schemas`).
    pub fn with_tool_schemas(tool_schemas: HashMap<String, HashMap<String, String>>) -> Self {
        Self {
            buffer: String::new(),
            cursor: 0,
            next_index: 0,
            at_start: true,
            after_start: false,
            atem: Atem::Off,
            dropped: 0,
            tool_schemas,
        }
    }

    fn push_call(&mut self, out: &mut FeedOutput, name: String, args: String) {
        out.tool_calls.push(ToolCallDelta {
            index: self.next_index,
            id: Some(new_call_id()),
            r#type: Some("function".to_string()),
            function: Some(FunctionCallDelta { name: Some(name), arguments: Some(args) }),
        });
        self.next_index += 1;
    }

    /// One step inside an atem block. Returns false when more text is needed.
    fn step_block(&mut self, out: &mut FeedOutput) -> bool {
        let rem = &self.buffer[self.cursor..];
        let t = rem.trim_start();
        let lead = rem.len() - t.len();
        if t.is_empty() {
            return false;
        }
        if t.starts_with(ATEM_CLOSE) {
            self.cursor += lead + ATEM_CLOSE.len();
            self.atem = Atem::After;
            return true;
        }
        if t.starts_with(INVOKE_OPEN) {
            // The template escapes `<|`, so an end marker before the invoke closes means
            // the message ended mid-invoke.
            let marker = earliest_marker(t);
            let scope = marker.map_or(t, |(i, _)| &t[..i]);
            return match self.parse_invoke(scope) {
                Ok((name, args, used)) => {
                    self.cursor += lead + used;
                    self.push_call(out, name, args);
                    true
                }
                Err(PErr::Incomplete) => match marker {
                    Some((i, m)) => {
                        self.dropped += i;
                        self.cursor += lead + i + m.len();
                        self.leave_message(m);
                        true
                    }
                    None => false,
                },
                Err(PErr::Bad) => {
                    self.atem = Atem::Off;
                    self.at_start = false;
                    true
                }
            };
        }
        if INVOKE_OPEN.starts_with(t) || ATEM_CLOSE.starts_with(t) || is_marker_prefix(t) {
            return false;
        }
        if let Some(m) = MARKERS.iter().find(|m| t.starts_with(**m)) {
            self.cursor += lead + m.len();
            self.leave_message(m);
            return true;
        }
        // Not part of a block: prose from here to the next marker.
        self.atem = Atem::Off;
        self.at_start = false;
        true
    }

    /// A message end marker was consumed: the next text starts a new message.
    fn leave_message(&mut self, marker: &str) {
        self.atem = Atem::Off;
        self.at_start = true;
        self.after_start = marker == START;
    }

    pub fn feed(&mut self, chunk: &str) -> FeedOutput {
        self.buffer.push_str(chunk);
        let mut out = FeedOutput::default();
        loop {
            match self.atem {
                Atem::Block => {
                    if self.step_block(&mut out) {
                        continue;
                    }
                    break;
                }
                Atem::After => {
                    let rem = &self.buffer[self.cursor..];
                    let t = rem.trim_start();
                    self.cursor += rem.len() - t.len();
                    if t.is_empty() {
                        break;
                    }
                    self.atem = Atem::Off;
                    self.at_start = false;
                    continue;
                }
                Atem::Off => {}
            }
            let rem = &self.buffer[self.cursor..];
            if self.at_start {
                let t = rem.trim_start();
                let lead = rem.len() - t.len();
                if t.is_empty() {
                    break;
                }
                if let Some(m) = MARKERS.iter().find(|m| t.starts_with(**m)) {
                    self.cursor += lead + m.len();
                    self.after_start = *m == START;
                    continue;
                }
                if self.after_start {
                    match strip_role(t) {
                        Role::Wait => break,
                        Role::Strip(r) => {
                            self.cursor += lead + (t.len() - r.len());
                            self.after_start = false;
                            continue;
                        }
                        Role::No => {}
                    }
                }
                if HEADER.starts_with(t) || is_marker_prefix(t) {
                    break;
                }
                if !t.starts_with(HEADER) {
                    self.at_start = false;
                    continue;
                }
                match self.parse_call(&t[HEADER.len()..]) {
                    Ok(Parsed::Json(name, args, used)) => {
                        self.cursor += lead + HEADER.len() + used;
                        self.after_start = false;
                        self.push_call(&mut out, name, args);
                    }
                    Ok(Parsed::AtemOpen(used)) => {
                        self.cursor += lead + HEADER.len() + used;
                        self.after_start = false;
                        self.atem = Atem::Block;
                        self.at_start = false;
                    }
                    Err(PErr::Incomplete) => break,
                    // Not a call: the text is prose from here to the next marker.
                    Err(PErr::Bad) => self.at_start = false,
                }
                continue;
            }
            match earliest_marker(rem) {
                Some((pos, m)) => {
                    out.prose.push_str(&rem[..pos]);
                    self.cursor += pos + m.len();
                    self.at_start = true;
                    self.after_start = m == START;
                }
                None => {
                    let end = self.buffer.len() - partial_len(rem);
                    out.prose.push_str(&self.buffer[self.cursor..end]);
                    self.cursor = end;
                    break;
                }
            }
        }
        self.buffer.drain(..self.cursor);
        self.cursor = 0;
        out
    }

    /// Parse the text after `to=`: `NAME<|message|>BODY`.
    fn parse_call(&self, s: &str) -> Result<Parsed, PErr> {
        let Some(h) = s.find(MESSAGE) else {
            // Without the message marker yet: a header holds no whitespace or `<` past
            // a possible partial marker, so anything else is not a call.
            let head = &s[..s.len() - partial_len(s)];
            return if head.chars().any(|c| c.is_whitespace() || c == '<') { Err(PErr::Bad) } else { Err(PErr::Incomplete) };
        };
        let name = unescape_header(&s[..h]);
        if name.is_empty() || s[..h].chars().any(|c| c.is_whitespace()) {
            return Err(PErr::Bad);
        }
        if matches!(name.as_str(), "self" | "user" | "commentary") {
            return Err(PErr::Bad);
        }
        let body = &s[h + MESSAGE.len()..];
        let t = body.trim_start();
        let lead = body.len() - t.len();
        if t.starts_with(ATEM_OPEN) {
            return Ok(Parsed::AtemOpen(h + MESSAGE.len() + lead + ATEM_OPEN.len()));
        }
        match t.chars().next() {
            None => return Err(PErr::Incomplete),
            Some('{') => {}
            Some(_) if ATEM_OPEN.starts_with(t) => return Err(PErr::Incomplete),
            Some(_) => return Err(PErr::Bad),
        }
        let mut de = serde_json::Deserializer::from_str(t).into_iter::<Value>();
        let v = match de.next() {
            None => return Err(PErr::Incomplete),
            Some(Ok(v)) => v,
            Some(Err(e)) if e.is_eof() => return Err(PErr::Incomplete),
            Some(Err(_)) => return Err(PErr::Bad),
        };
        let used = h + MESSAGE.len() + lead + de.byte_offset();
        let Value::Object(mut obj) = v else { return Err(PErr::Bad) };
        if let Some(types) = self.tool_schemas.get(&name) {
            for (k, val) in obj.iter_mut() {
                if let (Value::String(text), Some(dt)) = (&*val, types.get(k)) {
                    if !is_string_type(dt) {
                        *val = coerce_argument_value(text, Some(dt));
                    }
                }
            }
        }
        Ok(Parsed::Json(name, Value::Object(obj).to_string(), used))
    }

    /// Parse one `<atem:invoke ...>...</atem:invoke>` at the start of `s`: the call name,
    /// the arguments JSON text and the bytes consumed.
    fn parse_invoke(&self, s: &str) -> Result<(String, String, usize), PErr> {
        let rest = &s[INVOKE_OPEN.len()..];
        let Some(q) = rest.find('"') else { return Err(PErr::Incomplete) };
        let after = &rest[q + 1..];
        if after.is_empty() {
            return Err(PErr::Incomplete);
        }
        if !after.starts_with('>') {
            return Err(PErr::Bad);
        }
        let name = unescape_header(&unescape_entities(&rest[..q]));
        if name.is_empty() {
            return Err(PErr::Bad);
        }
        let types = self.tool_schemas.get(&name);
        let mut obj = serde_json::Map::new();
        let mut i = INVOKE_OPEN.len() + q + 2;
        let used = loop {
            let t = s[i..].trim_start();
            let lead = s.len() - i - t.len();
            if t.is_empty() {
                return Err(PErr::Incomplete);
            }
            if t.starts_with(INVOKE_CLOSE) {
                break i + lead + INVOKE_CLOSE.len();
            }
            if let Some(p) = t.strip_prefix(PARAM_OPEN) {
                let Some(kq) = p.find('"') else { return Err(PErr::Incomplete) };
                let a = &p[kq + 1..];
                if a.is_empty() {
                    return Err(PErr::Incomplete);
                }
                if !a.starts_with('>') {
                    return Err(PErr::Bad);
                }
                let v = &a[1..];
                let Some(e) = v.find(PARAM_CLOSE) else { return Err(PErr::Incomplete) };
                let key = unescape_esc(&unescape_entities(&p[..kq]));
                let text = unescape_esc(&v[..e]);
                let val = match types.and_then(|m| m.get(&key)) {
                    Some(dt) if is_string_type(dt) => Value::String(text),
                    Some(dt) => coerce_argument_value(&text, Some(dt.as_str())),
                    None => coerce_argument_value(&text, None),
                };
                obj.insert(key, val);
                i += lead + PARAM_OPEN.len() + kq + 2 + e + PARAM_CLOSE.len();
                continue;
            }
            if PARAM_OPEN.starts_with(t) || INVOKE_CLOSE.starts_with(t) {
                return Err(PErr::Incomplete);
            }
            return Err(PErr::Bad);
        };
        Ok((name, Value::Object(obj).to_string(), used))
    }

    /// End of generation: an open call and a trailing partial marker are dropped
    /// (counted in `dropped_bytes`), never returned as prose.
    pub fn finish(&mut self) -> FinishOutput {
        let buf = std::mem::take(&mut self.buffer);
        let rem = &buf[self.cursor.min(buf.len())..];
        self.cursor = 0;
        let dropped = std::mem::take(&mut self.dropped);
        let atem = std::mem::replace(&mut self.atem, Atem::Off);
        let at_start = std::mem::replace(&mut self.at_start, true);
        let after_start = std::mem::replace(&mut self.after_start, false);
        if atem == Atem::Block {
            return FinishOutput { prose: String::new(), tool_calls: Vec::new(), dropped_bytes: dropped + rem.trim_start().len() };
        }
        if at_start && atem == Atem::Off {
            let mut t = rem.trim_start();
            if after_start {
                match strip_role(t) {
                    Role::Wait => t = "",
                    Role::Strip(r) => t = r,
                    Role::No => {}
                }
                if t.is_empty() && !rem.trim().is_empty() {
                    return FinishOutput { prose: String::new(), tool_calls: Vec::new(), dropped_bytes: dropped + rem.trim().len() };
                }
            }
            if t.starts_with(HEADER) || (!t.is_empty() && HEADER.starts_with(t)) {
                return FinishOutput { prose: String::new(), tool_calls: Vec::new(), dropped_bytes: dropped + t.len() };
            }
        }
        let rem = if atem == Atem::After { rem.trim_start() } else { rem };
        let partial = partial_len(rem);
        FinishOutput {
            prose: rem[..rem.len() - partial].to_string(),
            tool_calls: Vec::new(),
            dropped_bytes: dropped + partial,
        }
    }
}

impl ToolCallParser for RecipientHeaderParser {
    fn detect(&self, chunk: &str) -> DetectState {
        let mut all = self.buffer[self.cursor..].to_string();
        all.push_str(chunk);
        match self.atem {
            Atem::Block => {
                let closed = all.contains(ATEM_CLOSE) || MARKERS[..3].iter().any(|m| all.contains(m));
                return if closed { DetectState::Outside } else { DetectState::Inside };
            }
            Atem::After => {
                return if partial_len(&all) > 0 { DetectState::MaybeOpen } else { DetectState::Outside };
            }
            Atem::Off => {}
        }
        if !self.at_start {
            return if partial_len(&all) > 0 { DetectState::MaybeOpen } else { DetectState::Outside };
        }
        let mut t = all.trim_start();
        if self.after_start {
            match strip_role(t) {
                Role::Wait => return DetectState::MaybeOpen,
                Role::Strip(r) => t = r,
                Role::No => {}
            }
        }
        if t.starts_with(HEADER) {
            let closed = t.find(MESSAGE).is_some_and(|i| {
                let after = &t[i + MESSAGE.len()..];
                MARKERS[..3].iter().any(|m| after.contains(m))
                    || (after.trim_start().starts_with(ATEM_OPEN) && after.contains(ATEM_CLOSE))
            });
            if closed { DetectState::Outside } else { DetectState::Inside }
        } else if (!t.is_empty() && HEADER.starts_with(t)) || is_marker_prefix(t) {
            DetectState::MaybeOpen
        } else {
            DetectState::Outside
        }
    }

    fn extract_deltas(&mut self, chunk: &str) -> Vec<ToolCallDelta> {
        self.feed(chunk).tool_calls
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.cursor = 0;
        self.next_index = 0;
        self.at_start = true;
        self.after_start = false;
        self.atem = Atem::Off;
        self.dropped = 0;
    }

    fn feed(&mut self, chunk: &str) -> FeedOutput {
        RecipientHeaderParser::feed(self, chunk)
    }

    /// Calls arrive whole (one delta with id, name and full arguments), so this is
    /// `feed` re-shaped: stream and non-stream give the same tool_calls.
    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        let o = RecipientHeaderParser::feed(self, chunk);
        StreamingFeedOutput {
            prose: o.prose,
            call_completed: !o.tool_calls.is_empty(),
            tool_call_deltas: o.tool_calls,
        }
    }

    fn finish(&mut self) -> FinishOutput {
        RecipientHeaderParser::finish(self)
    }
}

fn is_string_type(dt: &str) -> bool {
    matches!(dt.trim(), "string" | "str" | "text" | "varchar" | "char" | "enum")
}

/// A role prefix (`assistant` and spaces) before a `to=` header, after `<|start|>`.
fn strip_role(t: &str) -> Role<'_> {
    if let Some(r) = t.strip_prefix(ROLE) {
        let r2 = r.trim_start();
        if r2.starts_with(HEADER) {
            Role::Strip(r2)
        } else if r2.is_empty() || HEADER.starts_with(r2) {
            Role::Wait
        } else {
            Role::No
        }
    } else if !t.is_empty() && ROLE.starts_with(t) {
        Role::Wait
    } else {
        Role::No
    }
}

/// Inverse of the template's `esc_attr` entity rewrites (`&` last).
fn unescape_entities(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// Inverse of the template's `esc` rewrites: `< |` to `<|`, `< image>` to `<image>`, `< video>` to `<video>`.
fn unescape_esc(s: &str) -> String {
    s.replace("< |", "<|").replace("< image>", "<image>").replace("< video>", "<video>")
}

/// Function name from the header text: trimmed, without the `functions.` recipient namespace,
/// with the chat template's `esc_header` undone. The macro rewrites `<|` to `< |`, `<image>` to
/// `< image>` and `<video>` to `< video>` (then CR and LF to a space); this restores the first
/// three. A CR or LF turned into a space cannot be told from a space and stays a space.
fn unescape_header(h: &str) -> String {
    let h = h.trim();
    let h = h.strip_prefix("functions.").unwrap_or(h);
    unescape_esc(h)
}

fn earliest_marker(s: &str) -> Option<(usize, &'static str)> {
    MARKERS.iter().filter_map(|m| s.find(m).map(|i| (i, *m))).min_by_key(|(i, _)| *i)
}

/// True when `s` is a non-empty proper prefix of some marker.
fn is_marker_prefix(s: &str) -> bool {
    !s.is_empty() && MARKERS.iter().any(|m| m.len() > s.len() && m.starts_with(s))
}

/// Longest proper prefix of any marker that is a suffix of `s`.
fn partial_len(s: &str) -> usize {
    MARKERS
        .iter()
        .map(|m| {
            let max = s.len().min(m.len() - 1);
            (1..=max)
                .rev()
                .find(|&i| s.is_char_boundary(s.len() - i) && s[s.len() - i..] == m[..i])
                .unwrap_or(0)
        })
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = r#"to=functions.get_weather<|message|>{"city":"Paris","days":"3"}<|eom|>"#;

    fn schemas() -> HashMap<String, HashMap<String, String>> {
        let mut inner = HashMap::new();
        inner.insert("city".to_string(), "string".to_string());
        inner.insert("days".to_string(), "integer".to_string());
        HashMap::from([("get_weather".to_string(), inner)])
    }

    fn run_chunks(chunks: &[&str]) -> (String, Vec<(String, String)>) {
        let mut p = RecipientHeaderParser::with_tool_schemas(schemas());
        let mut prose = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let o = ToolCallParser::feed_streaming(&mut p, c);
            prose.push_str(&o.prose);
            for d in o.tool_call_deltas {
                let f = d.function.unwrap();
                calls.push((f.name.unwrap(), f.arguments.unwrap()));
            }
        }
        let f = p.finish();
        prose.push_str(&f.prose);
        (prose, calls)
    }

    fn split_every_char(s: &str) -> (String, Vec<(String, String)>) {
        let parts: Vec<String> = s.chars().map(|c| c.to_string()).collect();
        let refs: Vec<&str> = parts.iter().map(|x| x.as_str()).collect();
        run_chunks(&refs)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_single_coerced_and_split() {
        let (prose, calls) = run_chunks(&[CALL]);
        assert_eq!(prose, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["city"], "Paris");
        assert_eq!(v["days"], 3);
        assert_eq!(split_every_char(CALL), (prose, calls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_multiple_nested_and_end_markers() {
        let text = concat!(
            r#"to=a<|message|>{"o":{"k":[1,2,{"z":null}]},"s":"q\"x\\y}"}<|eom|>"#,
            r#"to=functions.b<|message|>{}<|eot|>"#,
        );
        let (prose, calls) = run_chunks(&[text]);
        assert_eq!(prose, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "a");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["o"]["k"][2]["z"], Value::Null);
        assert_eq!(v["s"], "q\"x\\y}");
        assert_eq!(calls[1], ("b".to_string(), "{}".to_string()));
        assert_eq!(split_every_char(text), (prose, calls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_prose_drops_markers() {
        let (prose, calls) = run_chunks(&["The answer is 42.<|eom|>"]);
        assert_eq!(prose, "The answer is 42.");
        assert!(calls.is_empty());
        let (prose, _) = run_chunks(&["hello <|eo", "m|>world<|eot|>"]);
        assert_eq!(prose, "hello world");
        assert_eq!(split_every_char("hello <|eom|>world"), ("hello world".to_string(), vec![]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_unescape_inverts_esc_header() {
        // The template's `esc_header` (chat template macro): `<|` -> `< |`, `<image>` -> `< image>`,
        // `<video>` -> `< video>`; unescape is its inverse on those rewrites.
        fn esc_header(v: &str) -> String {
            v.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
        }
        for name in ["get_weather", "a<|b", "x<image>y", "<video>", "p<|q<image>r<video>s", "plain.name"] {
            assert_eq!(unescape_header(&esc_header(name)), name, "{name}");
            assert_eq!(unescape_header(&format!("functions.{}", esc_header(name))), name, "{name}");
        }
        // Positive control: without the inverse the escaped form differs from the name.
        assert_ne!(esc_header("a<|b"), "a<|b");
        assert_eq!(unescape_header("  functions.f \n"), "f");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_truncated_call_dropped() {
        let cut = r#"to=functions.get_weather<|message|>{"city":"Pa"#;
        let mut p = RecipientHeaderParser::new();
        let o = p.feed(cut);
        assert_eq!(o.prose, "");
        assert!(o.tool_calls.is_empty());
        let f = p.finish();
        assert_eq!(f.prose, "");
        assert_eq!(f.dropped_bytes, cut.len());
        assert!(f.tool_calls.is_empty());
    }

    // ---- atem body form ----

    type Schemas = HashMap<String, HashMap<String, String>>;

    fn schema(entries: &[(&str, &[(&str, &str)])]) -> Schemas {
        entries
            .iter()
            .map(|(f, ps)| (f.to_string(), ps.iter().map(|(k, t)| (k.to_string(), t.to_string())).collect()))
            .collect()
    }

    /// Schemas from the `tools` array of a captured fixture (`function.parameters.properties.<k>.type`).
    fn schema_from_tools(tools: &Value) -> Schemas {
        let mut out = HashMap::new();
        for t in tools.as_array().unwrap() {
            let f = &t["function"];
            let mut inner = HashMap::new();
            if let Some(props) = f["parameters"]["properties"].as_object() {
                for (k, v) in props {
                    if let Some(ty) = v["type"].as_str() {
                        inner.insert(k.clone(), ty.to_lowercase());
                    }
                }
            }
            out.insert(f["name"].as_str().unwrap().to_string(), inner);
        }
        out
    }

    /// (prose, calls as (name, arguments), dropped bytes) of the chunks fed then finished.
    fn run_full(schemas: &Schemas, chunks: &[String]) -> (String, Vec<(String, Value)>, usize) {
        let mut p = RecipientHeaderParser::with_tool_schemas(schemas.clone());
        let mut prose = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let o = ToolCallParser::feed_streaming(&mut p, c);
            prose.push_str(&o.prose);
            for d in o.tool_call_deltas {
                let f = d.function.unwrap();
                calls.push((f.name.unwrap(), serde_json::from_str(&f.arguments.unwrap()).unwrap()));
            }
        }
        let f = p.finish();
        prose.push_str(&f.prose);
        (prose, calls, f.dropped_bytes)
    }

    /// Runs `text` whole, per char and at every two-way split; all must agree. Returns the result.
    fn all_splits_agree(schemas: &Schemas, text: &str) -> (String, Vec<(String, Value)>, usize) {
        let whole = run_full(schemas, &[text.to_string()]);
        let chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        assert_eq!(run_full(schemas, &chars), whole, "per char: {text:?}");
        for i in (0..=text.len()).filter(|i| text.is_char_boundary(*i)) {
            let two = [text[..i].to_string(), text[i..].to_string()];
            assert_eq!(run_full(schemas, &two), whole, "split at {i}: {text:?}");
        }
        whole
    }

    fn atem_block(name: &str, params: &[(&str, &str)]) -> String {
        let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
        for (k, v) in params {
            s.push_str(&format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n"));
        }
        s.push_str("</atem:invoke>\n</atem:function_calls>");
        s
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_atem_single_typed() {
        let s = schema(&[(
            "f_all",
            &[("city", "string"), ("days", "integer"), ("metric", "boolean"), ("unit", "string"), ("tags", "array")],
        )]);
        let block = atem_block(
            "f_all",
            &[
                ("city", "Berlin"),
                ("days", "3"),
                ("metric", "true"),
                ("unit", "celsius"),
                ("tags", r#"["a", "b"]"#),
            ],
        );
        let want = serde_json::json!({"city": "Berlin", "days": 3, "metric": true, "unit": "celsius", "tags": ["a", "b"]});
        for text in [
            format!("to=functions.f_all<|message|>{block}<|eot|>"),
            format!("to=f_all<|message|>{block}"),
            format!("<|start|>assistant to=f_all<|message|>{block}<|eot|>"),
            format!("<|start|>assistant  \n to=f_all<|message|>{block}<|eom|>"),
        ] {
            let (prose, calls, dropped) = all_splits_agree(&s, &text);
            assert_eq!(prose, "", "{text:?}");
            assert_eq!(calls, vec![("f_all".to_string(), want.clone())], "{text:?}");
            assert_eq!(dropped, 0, "{text:?}");
        }
        // Text after the block is prose; whitespace around the closing tag is consumed.
        let text = format!("to=f_all<|message|>{block}\n  tail words<|eot|>");
        let (prose, calls, _) = all_splits_agree(&s, &text);
        assert_eq!(calls.len(), 1);
        assert_eq!(prose, "tail words");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_atem_parallel_and_reserved_recipients() {
        let s = schema(&[("f_add", &[("a", "integer"), ("b", "integer")]), ("f_str", &[("p", "string")])]);
        let b1 = atem_block("f_add", &[("a", "2"), ("b", "40")]);
        let b2 = atem_block("f_str", &[("p", "second")]);
        let text = format!("<|start|>assistant to=f_add<|message|>{b1}<|eom|><|start|>assistant to=f_str<|message|>{b2}<|eot|>");
        let (prose, calls, dropped) = all_splits_agree(&s, &text);
        assert_eq!(prose, "");
        assert_eq!(dropped, 0);
        assert_eq!(
            calls,
            vec![
                ("f_add".to_string(), serde_json::json!({"a": 2, "b": 40})),
                ("f_str".to_string(), serde_json::json!({"p": "second"})),
            ]
        );
        // `self`, `user` and `commentary` (with or without `functions.`) are never calls, whatever the body.
        for rec in ["self", "user", "commentary", "functions.self", "functions.user", "functions.commentary"] {
            for body in [b1.clone(), r#"{"a":1}"#.to_string()] {
                let text = format!("<|start|>assistant to={rec}<|message|>{body}<|eom|>");
                let (prose, calls, _) = all_splits_agree(&s, &text);
                assert!(calls.is_empty(), "{rec} {body}");
                assert!(!prose.contains("to=f_"), "{rec} {body}: {prose:?}");
            }
        }
        // A real call after a reserved message still parses.
        let text = format!("<|start|>assistant to=self<|message|>thinking<|eom|><|start|>assistant to=f_add<|message|>{b1}<|eot|>");
        let (_, calls, _) = all_splits_agree(&s, &text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "f_add");
        // A body that is neither form is prose.
        let (prose, calls, _) = all_splits_agree(&s, "to=f_add<|message|>just words<|eot|>");
        assert!(calls.is_empty());
        assert!(prose.contains("just words"), "{prose:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_atem_escapes_round_trip() {
        let s = schema(&[("f&\"'<>", &[("k&\"'<>", "string")])]);
        let text = concat!(
            "to=f&amp;&quot;&#39;&lt;&gt;<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"f&amp;&quot;&#39;&lt;&gt;\">\n",
            "<atem:parameter name=\"k&amp;&quot;&#39;&lt;&gt;\">a< |b & \"c\" <x> &amp; </tag></atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>",
        );
        let (prose, calls, dropped) = all_splits_agree(&s, text);
        assert_eq!(prose, "");
        assert_eq!(dropped, 0);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "f&\"'<>");
        assert_eq!(calls[0].1, serde_json::json!({"k&\"'<>": "a<|b & \"c\" <x> &amp; </tag>"}));
        // Positive control: the value before the `esc` inverse differs from the expected text.
        assert_ne!("a< |b", "a<|b");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_atem_truncated_dropped() {
        let s = schema(&[("f_add", &[("a", "integer"), ("b", "integer")])]);
        let open = "to=f_add<|message|><atem:function_calls>\n<atem:invoke name=\"f_add\">\n<atem:parameter name=\"a\">2</atem:parameter>\n<atem:parameter name=\"b\">4";
        // Ended by an end marker mid-value, and ended by the stream finishing.
        for text in [format!("{open}<|eom|>"), open.to_string()] {
            let (prose, calls, dropped) = all_splits_agree(&s, &text);
            assert!(calls.is_empty(), "{text:?}");
            assert!(dropped > 0, "{text:?}");
            assert_eq!(prose, "", "{text:?}");
        }
        // The drop does not hide a later message.
        let b = atem_block("f_add", &[("a", "1"), ("b", "2")]);
        let text = format!("{open}<|eom|><|start|>assistant to=f_add<|message|>{b}<|eot|>");
        let (prose, calls, dropped) = all_splits_agree(&s, &text);
        assert_eq!(calls, vec![("f_add".to_string(), serde_json::json!({"a": 1, "b": 2}))]);
        assert!(dropped > 0);
        assert_eq!(prose, "");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_atem_edges() {
        let s = schema(&[("f", &[("s", "string"), ("n", "integer")])]);
        let inv = |name: &str, params: &str| format!("<atem:invoke name=\"{name}\">\n{params}</atem:invoke>\n");
        let p = |k: &str, v: &str| format!("<atem:parameter name=\"{k}\">{v}</atem:parameter>\n");
        let call = |text: String| all_splits_agree(&s, &text);
        // (a) block ends at the invoke close with no block close, then an end marker or the stream end.
        for tail in ["<|eot|>", ""] {
            let (prose, calls, dropped) = call(format!("to=f<|message|><atem:function_calls>\n{}{tail}", inv("f", &p("n", "7"))));
            assert_eq!(calls, vec![("f".to_string(), serde_json::json!({"n": 7}))], "tail {tail:?}");
            assert_eq!((prose.as_str(), dropped), ("", 0), "tail {tail:?}");
        }
        // (b) unclosed parameter then `<|eom|>`.
        let (prose, calls, dropped) = call("to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"s\">abc<|eom|>".to_string());
        assert!(calls.is_empty());
        assert!(dropped > 0);
        assert!(!prose.contains("atem"), "{prose:?}");
        // (c) a value that holds invoke-close text ends at the first parameter close.
        let (_, calls, _) = call(format!(
            "to=f<|message|><atem:function_calls>\n{}<|eot|>",
            inv("f", &p("s", "x</atem:invoke>y"))
        ));
        assert_eq!(calls, vec![("f".to_string(), serde_json::json!({"s": "x</atem:invoke>y"}))]);
        // (d) verbatim values, empty values, `null` of a string-typed key.
        let (_, calls, _) = call(format!(
            "to=f<|message|><atem:function_calls>\n{}<|eot|>",
            inv("f", &p("s", "<b> & &amp;"))
        ));
        assert_eq!(calls[0].1, serde_json::json!({"s": "<b> & &amp;"}));
        let (_, calls, _) = call(format!("to=f<|message|><atem:function_calls>\n{}<|eot|>", inv("f", &p("s", ""))));
        assert_eq!(calls[0].1, serde_json::json!({"s": ""}));
        let (_, calls, _) = call(format!("to=f<|message|><atem:function_calls>\n{}<|eot|>", inv("f", &p("n", ""))));
        assert_eq!(calls[0].1, serde_json::json!({"n": ""}));
        let (_, calls, _) = call(format!("to=f<|message|><atem:function_calls>\n{}<|eot|>", inv("f", &p("s", "null"))));
        assert_eq!(calls[0].1, serde_json::json!({"s": "null"}));
        // (e) two invokes in one block are two calls in order.
        let (prose, calls, _) = call(format!(
            "to=f<|message|><atem:function_calls>\n{}{}</atem:function_calls><|eot|>",
            inv("f", &p("n", "1")),
            inv("f", &p("n", "2"))
        ));
        assert_eq!(
            calls,
            vec![
                ("f".to_string(), serde_json::json!({"n": 1})),
                ("f".to_string(), serde_json::json!({"n": 2})),
            ]
        );
        assert_eq!(prose, "");
        // (f) the invoke name wins over the header name; keys are kept as written.
        let (_, calls, _) = call(format!(
            "to=f_a<|message|><atem:function_calls>\n{}<|eot|>",
            inv("f_b", &format!("{}{}", p(" x", "1"), p("functions.x", "2")))
        ));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "f_b");
        assert_eq!(calls[0].1, serde_json::json!({" x": 1, "functions.x": 2}));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn recipient_header_captured_fixtures() {
        const FIXTURES: [&str; 2] = [
            include_str!("../../../../../tools/tok-conformance/tool_fixtures/captured_muse_glimmer_30b_single_typed.json"),
            include_str!("../../../../../tools/tok-conformance/tool_fixtures/captured_muse_glimmer_30b_parallel.json"),
        ];
        for raw in FIXTURES {
            let fx: Value = serde_json::from_str(raw).unwrap();
            let s = schema_from_tools(&fx["tools"]);
            let text = fx["raw_output"].as_str().unwrap();
            let (prose, calls, dropped) = all_splits_agree(&s, text);
            let want: Vec<(String, Value)> = fx["expected_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| (c["name"].as_str().unwrap().to_string(), c["arguments"].clone()))
                .collect();
            assert!(!want.is_empty());
            assert_eq!(calls, want, "{}", fx["scenario"]);
            assert_eq!(dropped, 0);
            for bad in ["<atem:", "</atem:", "to=f_"] {
                assert!(!prose.contains(bad), "{}: prose has {bad}: {prose:?}", fx["scenario"]);
            }
        }
    }
}
