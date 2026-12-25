// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma4 tool-call output parser (plan C-PARSE).
//!
//! Grammar the model emits: `<|tool_call>call:NAME{ARGS}` with an optional
//! `<tool_call|>` / `<turn|>` closer. ARGS is a typed DSL: unquoted keys,
//! strings between `<|"|>`, bare numbers / `true` / `false` / `null`, nested
//! `{}` and `[]`. A call is emitted once its top-level `}` closes; prose
//! withholds a trailing partial marker and the whole of an open call.

use std::collections::HashMap;

use serde_json::{Map, Number, Value};

use super::qwen_xml::{FeedOutput, StreamingFeedOutput};
use super::{new_call_id, DetectState, FinishOutput, ToolCallParser};
use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

const OPEN_TAG: &str = "<|tool_call>";
const CALL_PREFIX: &str = "call:";
const STR_QUOTE: &str = "<|\"|>";
const CLOSERS: [&str; 2] = ["<tool_call|>", "<turn|>"];

#[derive(Debug)]
enum PErr {
    /// More input could still complete the call.
    Incomplete,
    /// The text cannot be a call.
    Bad,
}

type PRes<T> = Result<T, PErr>;

/// Streaming gemma4 tool-call parser. One instance per request.
#[derive(Debug, Default)]
pub struct Gemma4ToolCallParser {
    buffer: String,
    cursor: usize,
    next_index: u32,
    /// A call just closed: an immediately following closer is consumed.
    after_call: bool,
    tool_schemas: HashMap<String, HashMap<String, String>>,
}

impl Gemma4ToolCallParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Schema-aware parser: a bare top-level value whose declared type is
    /// `string` stays a string.
    pub fn with_tool_schemas(tool_schemas: HashMap<String, HashMap<String, String>>) -> Self {
        Self { tool_schemas, ..Self::default() }
    }

    /// Feed a chunk; returns released prose and the calls that just closed.
    pub fn feed(&mut self, chunk: &str) -> FeedOutput {
        self.buffer.push_str(chunk);
        let mut out = FeedOutput::default();
        loop {
            if self.after_call {
                let rem = &self.buffer[self.cursor..];
                if let Some(c) = CLOSERS.iter().find(|c| rem.starts_with(**c)) {
                    self.cursor += c.len();
                    continue;
                }
                if rem.is_empty() || CLOSERS.iter().any(|c| c.starts_with(rem)) {
                    break;
                }
                self.after_call = false;
            }
            let rem = &self.buffer[self.cursor..];
            let Some(rel) = rem.find(OPEN_TAG) else {
                let hold = longest_prefix_suffix(rem, OPEN_TAG);
                let emit_end = self.buffer.len() - hold;
                out.prose.push_str(&self.buffer[self.cursor..emit_end]);
                self.cursor = emit_end;
                break;
            };
            let abs_open = self.cursor + rel;
            out.prose.push_str(&self.buffer[self.cursor..abs_open]);
            self.cursor = abs_open;
            match parse_call(&self.buffer[abs_open + OPEN_TAG.len()..], &self.tool_schemas) {
                Ok((name, args, used)) => {
                    out.tool_calls.push(ToolCallDelta {
                        index: self.next_index,
                        id: Some(new_call_id()),
                        r#type: Some("function".to_string()),
                        function: Some(FunctionCallDelta { name: Some(name), arguments: Some(args) }),
                    });
                    self.next_index += 1;
                    self.cursor = abs_open + OPEN_TAG.len() + used;
                    self.after_call = true;
                }
                Err(PErr::Incomplete) => break,
                // Not a call: drop the marker so it never reaches content.
                Err(PErr::Bad) => self.cursor = abs_open + OPEN_TAG.len(),
            }
        }
        self.buffer.drain(..self.cursor);
        self.cursor = 0;
        out
    }

    /// End of generation: an open call and a trailing partial opening marker
    /// are dropped (counted in `dropped_bytes`), never returned as prose. A
    /// partial closer after a closed call is dropped without counting.
    pub fn finish(&mut self) -> FinishOutput {
        let buf = std::mem::take(&mut self.buffer);
        let rem = &buf[self.cursor.min(buf.len())..];
        let out = if self.after_call {
            FinishOutput::default()
        } else if let Some(i) = rem.find(OPEN_TAG) {
            FinishOutput { prose: rem[..i].to_string(), tool_calls: Vec::new(), dropped_bytes: rem.len() - i }
        } else {
            let hold = longest_prefix_suffix(rem, OPEN_TAG);
            FinishOutput {
                prose: rem[..rem.len() - hold].to_string(),
                tool_calls: Vec::new(),
                dropped_bytes: hold,
            }
        };
        self.cursor = 0;
        self.after_call = false;
        out
    }
}

impl ToolCallParser for Gemma4ToolCallParser {
    fn detect(&self, chunk: &str) -> DetectState {
        let mut all = self.buffer[self.cursor..].to_string();
        all.push_str(chunk);
        match all.rfind(OPEN_TAG) {
            Some(i) => {
                if all[i..].contains('}') && all[i..].contains(CLOSERS[0]) {
                    DetectState::Outside
                } else {
                    DetectState::Inside
                }
            }
            None if longest_prefix_suffix(&all, OPEN_TAG) > 0 => DetectState::MaybeOpen,
            None => DetectState::Outside,
        }
    }

    fn extract_deltas(&mut self, chunk: &str) -> Vec<ToolCallDelta> {
        self.feed(chunk).tool_calls
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.cursor = 0;
        self.next_index = 0;
        self.after_call = false;
    }

    fn feed(&mut self, chunk: &str) -> FeedOutput {
        Gemma4ToolCallParser::feed(self, chunk)
    }

    /// Gemma4 calls arrive whole (one delta with id, name and full arguments),
    /// so this is `feed` re-shaped, not a second state machine.
    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        let o = Gemma4ToolCallParser::feed(self, chunk);
        StreamingFeedOutput {
            prose: o.prose,
            call_completed: !o.tool_calls.is_empty(),
            tool_call_deltas: o.tool_calls,
        }
    }

    fn finish(&mut self) -> FinishOutput {
        Gemma4ToolCallParser::finish(self)
    }
}

/// Length of the longest proper prefix of `needle` that is a suffix of `s`.
fn longest_prefix_suffix(s: &str, needle: &str) -> usize {
    let max = s.len().min(needle.len() - 1);
    (1..=max)
        .rev()
        .find(|&i| s.is_char_boundary(s.len() - i) && s[s.len() - i..] == needle[..i])
        .unwrap_or(0)
}

/// Parse `call:NAME{ARGS}` (text after the open marker). Returns the name,
/// the arguments JSON text and the byte length consumed.
fn parse_call(
    s: &str,
    schemas: &HashMap<String, HashMap<String, String>>,
) -> PRes<(String, String, usize)> {
    if !s.starts_with(CALL_PREFIX) {
        return if CALL_PREFIX.starts_with(s) { Err(PErr::Incomplete) } else { Err(PErr::Bad) };
    }
    let rest = &s[CALL_PREFIX.len()..];
    let brace = rest.find('{').ok_or(PErr::Incomplete)?;
    let name = rest[..brace].trim();
    if name.is_empty() || name.contains(OPEN_TAG) || name.contains('<') {
        return Err(PErr::Bad);
    }
    let hints = schemas.get(name);
    let start = CALL_PREFIX.len() + brace;
    let (obj, end) = parse_object(s, start, hints, 0)?;
    let args = serde_json::to_string(&Value::Object(obj)).map_err(|_| PErr::Bad)?;
    Ok((name.to_string(), args, end))
}

/// Match a marker at `i`: Ok(true) = present, Ok(false) = absent,
/// Err(Incomplete) = the remaining text is a proper prefix of it.
fn at_marker(s: &str, i: usize, m: &str) -> PRes<bool> {
    let rem = &s[i..];
    if rem.starts_with(m) {
        Ok(true)
    } else if m.starts_with(rem) {
        Err(PErr::Incomplete)
    } else {
        Ok(false)
    }
}

/// Maximum `{`/`[` nesting accepted in model output (stack-overflow guard).
const MAX_DEPTH: usize = 64;

fn parse_object(
    s: &str,
    mut i: usize,
    hints: Option<&HashMap<String, String>>,
    depth: usize,
) -> PRes<(Map<String, Value>, usize)> {
    debug_assert_eq!(s.as_bytes()[i], b'{');
    if depth > MAX_DEPTH {
        return Err(PErr::Bad);
    }
    i += 1;
    let mut map = Map::new();
    loop {
        i = skip_ws(s, i);
        match s.as_bytes().get(i) {
            None => return Err(PErr::Incomplete),
            Some(b'}') => return Ok((map, i + 1)),
            Some(b',') => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let key;
        if at_marker(s, i, STR_QUOTE)? {
            let (k, n) = parse_string(s, i)?;
            key = k;
            i = n;
        } else {
            let colon = s[i..].find(':').ok_or(PErr::Incomplete)?;
            key = s[i..i + colon].trim().to_string();
            if key.is_empty() || key.contains(['{', '}', '[', ']', ',']) {
                return Err(PErr::Bad);
            }
            i += colon;
        }
        i = skip_ws(s, i);
        match s.as_bytes().get(i) {
            None => return Err(PErr::Incomplete),
            Some(b':') => i += 1,
            _ => return Err(PErr::Bad),
        }
        i = skip_ws(s, i);
        let hint = hints.and_then(|h| h.get(&key)).map(String::as_str);
        let (v, n) = parse_value(s, i, hint, depth + 1)?;
        i = n;
        map.insert(key, v);
    }
}

fn parse_value(s: &str, i: usize, hint: Option<&str>, depth: usize) -> PRes<(Value, usize)> {
    match s.as_bytes().get(i) {
        None => Err(PErr::Incomplete),
        Some(b'{') => parse_object(s, i, None, depth).map(|(m, n)| (Value::Object(m), n)),
        Some(b'[') => parse_array(s, i, depth),
        _ => {
            if at_marker(s, i, STR_QUOTE)? {
                return parse_string(s, i).map(|(t, n)| (Value::String(t), n));
            }
            // Bare token: only a delimiter ends it, so a chunk-end token is held.
            let end = s[i..].find([',', '}', ']']).ok_or(PErr::Incomplete)? + i;
            let tok = s[i..end].trim();
            Ok((bare_value(tok, hint), end))
        }
    }
}

fn parse_array(s: &str, mut i: usize, depth: usize) -> PRes<(Value, usize)> {
    if depth > MAX_DEPTH {
        return Err(PErr::Bad);
    }
    i += 1;
    let mut items = Vec::new();
    loop {
        i = skip_ws(s, i);
        match s.as_bytes().get(i) {
            None => return Err(PErr::Incomplete),
            Some(b']') => return Ok((Value::Array(items), i + 1)),
            Some(b',') => {
                i += 1;
                continue;
            }
            _ => {}
        }
        let (v, n) = parse_value(s, i, None, depth + 1)?;
        // An element that consumed nothing sits on a `}`, which cannot
        // continue an array: reject instead of looping forever.
        if n == i {
            return Err(PErr::Bad);
        }
        items.push(v);
        i = n;
    }
}

/// `<|"|>text<|"|>` at `i`; the contents are taken verbatim.
fn parse_string(s: &str, i: usize) -> PRes<(String, usize)> {
    let body = i + STR_QUOTE.len();
    let rel = s[body..].find(STR_QUOTE).ok_or(PErr::Incomplete)?;
    Ok((s[body..body + rel].to_string(), body + rel + STR_QUOTE.len()))
}

fn bare_value(tok: &str, hint: Option<&str>) -> Value {
    if hint == Some("string") {
        return Value::String(tok.to_string());
    }
    match tok {
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        "null" => return Value::Null,
        _ => {}
    }
    if let Ok(n) = tok.parse::<i64>() {
        return Value::Number(n.into());
    }
    if let Ok(n) = tok.parse::<u64>() {
        return Value::Number(n.into());
    }
    if let Some(n) = tok.parse::<f64>().ok().and_then(Number::from_f64) {
        return Value::Number(n);
    }
    Value::String(tok.to_string())
}

fn skip_ws(s: &str, mut i: usize) -> usize {
    while s.as_bytes().get(i).is_some_and(|b| b.is_ascii_whitespace()) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL_A: &str = "<|tool_call>call:get_weather{city:<|\"|>Paris, FR<|\"|>,days:3}<tool_call|>";
    const CALL_B: &str = "<|tool_call>call:ping{}<tool_call|>";

    fn run_all(chunks: &[&str]) -> (String, Vec<ToolCallDelta>) {
        let mut p = Gemma4ToolCallParser::new();
        let mut prose = String::new();
        let mut calls = Vec::new();
        for c in chunks {
            let o = p.feed(c);
            prose.push_str(&o.prose);
            calls.extend(o.tool_calls);
        }
        let o = p.finish();
        prose.push_str(&o.prose);
        calls.extend(o.tool_calls);
        (prose, calls)
    }

    fn name(d: &ToolCallDelta) -> &str {
        d.function.as_ref().unwrap().name.as_deref().unwrap()
    }

    fn args(d: &ToolCallDelta) -> &str {
        d.function.as_ref().unwrap().arguments.as_deref().unwrap()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_single_call() {
        let (prose, calls) = run_all(&[CALL_A]);
        assert_eq!(prose, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(name(&calls[0]), "get_weather");
        assert_eq!(args(&calls[0]), r#"{"city":"Paris, FR","days":3}"#);
        assert!(calls[0].id.as_deref().unwrap().starts_with("call_"));
        assert_eq!(calls[0].r#type.as_deref(), Some("function"));
        assert_eq!(calls[0].index, 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_parallel_calls_in_order() {
        let input = format!("{CALL_A}{CALL_B}");
        let (prose, calls) = run_all(&[&input]);
        assert_eq!(prose, "");
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].index, calls[1].index), (0, 1));
        assert_eq!(name(&calls[0]), "get_weather");
        assert_eq!(name(&calls[1]), "ping");
        assert_eq!(args(&calls[1]), "{}");
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_nested_args() {
        let input = "<|tool_call>call:f{o:{a:1,b:[1,2.5,{c:true}],s:<|\"|>x}y,z<|\"|>},n:null,u:<|\"|>é<|\"|>}<tool_call|>";
        let (_, calls) = run_all(&[input]);
        assert_eq!(calls.len(), 1);
        assert_eq!(
            args(&calls[0]),
            r#"{"o":{"a":1,"b":[1,2.5,{"c":true}],"s":"x}y,z"},"n":null,"u":"é"}"#
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_mixed_text() {
        let input = format!("Sure. {CALL_B} then more");
        let (prose, calls) = run_all(&[&input]);
        assert_eq!(prose, "Sure.  then more");
        assert_eq!(calls.len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_closers() {
        for closer in ["<tool_call|>", "<turn|>", ""] {
            let input = format!("<|tool_call>call:ping{{}}{closer}ok");
            let (prose, calls) = run_all(&[&input]);
            assert_eq!(prose, "ok", "closer {closer:?}");
            assert_eq!(calls.len(), 1);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_every_split_no_leak() {
        let input = format!("Hi there. {CALL_A}mid {CALL_B}<turn|>end");
        let (want_prose, want_calls) = run_all(&[&input]);
        assert_eq!(want_prose, "Hi there. mid end");
        assert_eq!(want_calls.len(), 2);
        let check = |chunks: &[&str]| {
            let mut p = Gemma4ToolCallParser::new();
            let mut prose = String::new();
            let mut got = Vec::new();
            for c in chunks {
                let o = p.feed(c);
                assert!(!o.prose.contains("<|") && !o.prose.contains("|>"), "leak {:?}", o.prose);
                prose.push_str(&o.prose);
                got.extend(o.tool_calls);
            }
            prose.push_str(&p.finish().prose);
            assert_eq!(prose, want_prose);
            assert_eq!(got.len(), 2);
            for (g, w) in got.iter().zip(&want_calls) {
                assert_eq!((name(g), args(g)), (name(w), args(w)));
            }
        };
        for (i, _) in input.char_indices().skip(1) {
            check(&[&input[..i], &input[i..]]);
        }
        let singles: Vec<String> = input.chars().map(String::from).collect();
        let refs: Vec<&str> = singles.iter().map(String::as_str).collect();
        check(&refs);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_finish_cut_mid_call() {
        let mut p = Gemma4ToolCallParser::new();
        let o = p.feed("ok <|tool_call>call:f{a:1");
        assert_eq!(o.prose, "ok ");
        assert!(o.tool_calls.is_empty());
        let f = p.finish();
        assert_eq!(f.prose, "");
        assert!(f.tool_calls.is_empty());
        assert_eq!(f.dropped_bytes, "<|tool_call>call:f{a:1".len());
        let again = p.finish();
        assert_eq!((again.prose.as_str(), again.dropped_bytes), ("", 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_finish_trailing_partial_marker() {
        for tail in ["<", "<|", "<|tool_ca"] {
            let mut p = Gemma4ToolCallParser::new();
            let o = p.feed(&format!("hi{tail}"));
            assert_eq!(o.prose, "hi");
            let f = p.finish();
            assert_eq!((f.prose.as_str(), f.dropped_bytes), ("", tail.len()));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_finish_closed_call_no_closer() {
        let mut p = Gemma4ToolCallParser::new();
        let o = p.feed("<|tool_call>call:ping{}");
        assert_eq!(o.tool_calls.len(), 1);
        let f = p.finish();
        assert_eq!(f.prose, "");
        assert!(f.tool_calls.is_empty());
        assert_eq!(f.dropped_bytes, 0);
        // A partial closer after a closed call is dropped, not leaked.
        let mut p = Gemma4ToolCallParser::new();
        p.feed("<|tool_call>call:ping{}<tool_c");
        let f = p.finish();
        assert_eq!((f.prose.as_str(), f.dropped_bytes), ("", 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_finish_twelve_token_cut() {
        let input = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>";
        let mut p = Gemma4ToolCallParser::new();
        let o = p.feed(input);
        assert_eq!(o.prose, "");
        assert!(o.tool_calls.is_empty());
        let f = p.finish();
        assert_eq!(f.prose, "");
        assert!(f.tool_calls.is_empty());
        assert_eq!(f.dropped_bytes, input.len());
        // Trailing partial marker after prose.
        let mut p = Gemma4ToolCallParser::new();
        assert_eq!(p.feed("ok <|").prose, "ok ");
        let f = p.finish();
        assert_eq!((f.prose.as_str(), f.dropped_bytes), ("", 2));
        // A closed call then nothing.
        let mut p = Gemma4ToolCallParser::new();
        assert_eq!(p.feed("<|tool_call>call:ping{}").tool_calls.len(), 1);
        let f = p.finish();
        assert_eq!((f.prose.as_str(), f.dropped_bytes, f.tool_calls.len()), ("", 0, 0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_feed_streaming_via_box() {
        let mut p: Box<dyn ToolCallParser> = Box::new(Gemma4ToolCallParser::new());
        let o = p.feed_streaming("hi <|tool_call>call:f{a:1}<tool_call|>");
        assert_eq!(o.prose, "hi ");
        assert_eq!(o.tool_call_deltas.len(), 1);
        assert_eq!(name(&o.tool_call_deltas[0]), "f");
        assert!(o.call_completed);
        let mut p: Box<dyn ToolCallParser> = Box::new(Gemma4ToolCallParser::new());
        let o = p.feed_streaming("<|tool_call>call:f{a");
        assert!(o.tool_call_deltas.is_empty());
        assert!(!o.call_completed);
        let o = p.feed_streaming(":1}<tool_call|>");
        assert_eq!(o.tool_call_deltas.len(), 1);
        assert!(o.call_completed);
    }

    /// SDL505 D-1 regression: an array element position holding `}` made no
    /// progress and looped forever (fuzz OOM). Each shape must terminate as a
    /// rejected call: no tool call, the marker dropped, the rest as prose.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_malformed_array_terminates() {
        // The 26-byte fuzz input minus its 3 harness control bytes, via the
        // harness entry (feed_streaming on the boxed trait object).
        let mut p: Box<dyn ToolCallParser> = Box::new(Gemma4ToolCallParser::new());
        let o = p.feed_streaming("<|tool_call>call:g{a:[}");
        assert!(o.tool_call_deltas.is_empty());
        assert!(!o.call_completed);
        assert_eq!(o.prose, "call:g{a:[}");
        for body in ["g{a:[}", "g{a:[1}", "g{a:[1,}", "g{a:[ }]}", "g{a:[{b:1}}", "g{a:[[}]]}"] {
            let input = format!("<|tool_call>call:{body}");
            let (prose, calls) = run_all(&[&input]);
            assert!(calls.is_empty(), "{body:?}");
            assert!(!prose.contains("<|tool_call>"), "{body:?}");
        }
        // A well-formed array after the fix still parses.
        let (_, calls) = run_all(&["<|tool_call>call:f{a:[1, ,2]}"]);
        assert_eq!(args(&calls[0]), r#"{"a":[1,2]}"#);
    }

    /// SDL523 F-05 regression: unbounded `[`/`{` nesting recursed without a
    /// limit and could overflow the stack. Over-deep input is a rejected call.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_deep_nesting_is_rejected() {
        let arrays = format!("<|tool_call>call:f{{a:{}", "[".repeat(10_000));
        let objects = format!("<|tool_call>call:f{{{}", "a:{".repeat(10_000));
        for input in [&arrays, &objects] {
            let (prose, calls) = run_all(&[input.as_str()]);
            assert!(calls.is_empty());
            assert!(!prose.contains("<|tool_call>"));
        }
        // Depth 10 still parses.
        let ok = format!("<|tool_call>call:f{{a:{}1{}}}", "[".repeat(10), "]".repeat(10));
        let (_, calls) = run_all(&[&ok]);
        assert_eq!(calls.len(), 1);
        let expected = format!(r#"{{"a":{}1{}}}"#, "[".repeat(10), "]".repeat(10));
        assert_eq!(args(&calls[0]), expected);
    }
}
