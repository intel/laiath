// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! MiniCPM5 XML tool-call parser: `<function name="N"><param name="P">V</param></function>`
//! (a value may be wrapped in `<![CDATA[...]]>`), no `<tool_call>` wrapper.
//!
//! Same output contract as `QwenXmlToolCallParser` (`feed` = one complete delta per call,
//! `feed_streaming` = name delta first, then one argument fragment per parameter). A call is
//! complete only at `</function>`; an unclosed `<function>` is never emitted as a finished call.
//! Value coercion is the Qwen one (schema-aware when `tool_schemas` is given).

use std::collections::HashMap;

use super::qwen_xml::{coerce_argument_value, FeedOutput, StreamingFeedOutput};
use super::{DetectState, ToolCallParser};
use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

const FUNCTION_OPEN: &str = "<function name=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<param name=";
const PARAM_CLOSE: &str = "</param>";
const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";

struct InProgressCall {
    index: u32,
    func_name: String,
    params_emitted: u32,
}

/// MiniCPM5 tool-call parser. One instance per in-flight request.
pub struct MiniCpm5XmlToolCallParser {
    buffer: String,
    cursor: usize,
    next_index: u32,
    in_progress: Option<InProgressCall>,
    feed_pending: Vec<(u32, Option<String>, Option<String>, String)>,
    tool_schemas: HashMap<String, HashMap<String, String>>,
}

impl MiniCpm5XmlToolCallParser {
    pub fn new() -> Self {
        Self::with_tool_schemas(HashMap::new())
    }

    /// `tool_schemas`: `func_name -> { param_name -> declared_type_lowercased }`
    /// (see `qwen_xml::build_tool_schemas`).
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

impl Default for MiniCpm5XmlToolCallParser {
    fn default() -> Self {
        Self::new()
    }
}

/// `"N"` / `'N'` / `N` -> `N`.
fn unquote(s: &str) -> String {
    let t = s.trim();
    let t = t.strip_prefix('"').or_else(|| t.strip_prefix('\'')).unwrap_or(t);
    let t = t.strip_suffix('"').or_else(|| t.strip_suffix('\'')).unwrap_or(t);
    t.to_string()
}

/// Find the end of a parameter value starting at `s` (just after the `>` of `<param name=..>`).
/// Returns `(value, bytes consumed incl. </param>)`, `None` when more data is needed.
fn parse_param_value(s: &str) -> Option<(String, usize)> {
    let lead_ws = s.len() - s.trim_start().len();
    let body = &s[lead_ws..];
    if let Some(after_open) = body.strip_prefix(CDATA_OPEN) {
        let cd_end = after_open.find(CDATA_CLOSE)?;
        let inner = &after_open[..cd_end];
        let rest = &after_open[cd_end + CDATA_CLOSE.len()..];
        let close = rest.find(PARAM_CLOSE)?;
        if rest[..close].trim().is_empty() {
            let used = lead_ws + CDATA_OPEN.len() + cd_end + CDATA_CLOSE.len() + close + PARAM_CLOSE.len();
            return Some((inner.to_string(), used));
        }
    }
    let close = s.find(PARAM_CLOSE)?;
    let raw = &s[..close];
    let v = raw.strip_prefix('\n').unwrap_or(raw);
    let v = v.strip_suffix('\n').unwrap_or(v);
    Some((v.to_string(), close + PARAM_CLOSE.len()))
}

/// Qwen coercion, plus the MiniCPM5 template's own value form: the template renders a non-string
/// argument with `{{ param_value }}` (Python `str()`), so a list/dict arrives as `['a', 'b']` /
/// `{'k': 1}` with `True`/`False`/`None`. When the declared type is array/object (or undeclared)
/// and JSON parsing left the text a string, read it as a Python literal instead.
fn coerce_minicpm5(text: &str, declared_type: Option<&str>) -> serde_json::Value {
    let v = coerce_argument_value(text, declared_type);
    let container = match declared_type.map(str::trim) {
        None => true,
        Some(d) => matches!(d, "object" | "array" | "arr") || d.starts_with("dict") || d.starts_with("list"),
    };
    if let serde_json::Value::String(s) = &v {
        let t = s.trim();
        if container && (t.starts_with('[') || t.starts_with('{') || t.starts_with('(')) {
            if let Some(j) = python_literal_to_json(t) {
                return j;
            }
        }
    }
    v
}

/// Python literal (str/int/float/bool/None/list/tuple/dict) -> JSON value; `None` if it is not one.
fn python_literal_to_json(s: &str) -> Option<serde_json::Value> {
    let mut out = String::with_capacity(s.len() + 8);
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '\'' | '"' => {
                let mut lit = String::new();
                loop {
                    let ch = it.next()?;
                    if ch == c {
                        break;
                    }
                    if ch == '\\' {
                        match it.next()? {
                            'n' => lit.push('\n'),
                            't' => lit.push('\t'),
                            'r' => lit.push('\r'),
                            other => lit.push(other),
                        }
                    } else {
                        lit.push(ch);
                    }
                }
                out.push_str(&serde_json::to_string(&lit).ok()?);
            }
            '(' => out.push('['),
            ')' => out.push(']'),
            // exponent of a number such as `1e5`: copy as-is
            c if (c == 'e' || c == 'E') && out.ends_with(|p: char| p.is_ascii_digit() || p == '.') => out.push(c),
            c if c.is_ascii_alphabetic() || c == '_' => {
                let mut id = String::from(c);
                while let Some(&n) = it.peek() {
                    if n.is_ascii_alphanumeric() || n == '_' {
                        id.push(n);
                        it.next();
                    } else {
                        break;
                    }
                }
                out.push_str(match id.as_str() {
                    "True" => "true",
                    "False" => "false",
                    "None" => "null",
                    _ => return None,
                });
            }
            other => out.push(other),
        }
    }
    serde_json::from_str(&out).ok()
}

/// Length of the longest proper prefix of `FUNCTION_OPEN` that is a suffix of `s`.
fn open_prefix_suffix(s: &str) -> usize {
    let max = s.len().min(FUNCTION_OPEN.len() - 1);
    for i in (1..=max).rev() {
        if s.is_char_boundary(s.len() - i) && s[s.len() - i..] == FUNCTION_OPEN[..i] {
            return i;
        }
    }
    0
}

fn frag_delta(index: u32, fragment: String) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: None,
        r#type: None,
        function: Some(FunctionCallDelta { name: None, arguments: Some(fragment) }),
    }
}

impl MiniCpm5XmlToolCallParser {
    pub fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        self.buffer.push_str(chunk);
        let mut out = StreamingFeedOutput::default();

        loop {
            if let Some(ipc) = self.in_progress.as_mut() {
                let rest = &self.buffer[self.cursor..];
                let pf = rest.find(PARAM_OPEN);
                let cf = rest.find(FUNCTION_CLOSE);
                if let Some(c) = cf {
                    if pf.is_none_or(|p| c < p) {
                        out.tool_call_deltas.push(frag_delta(
                            ipc.index,
                            if ipc.params_emitted == 0 { "{}".to_string() } else { "}".to_string() },
                        ));
                        self.cursor += c + FUNCTION_CLOSE.len();
                        self.in_progress = None;
                        out.call_completed = true;
                        continue;
                    }
                }
                let Some(p) = pf else { break };
                let key_start = p + PARAM_OPEN.len();
                let Some(gt) = rest[key_start..].find('>') else { break };
                let key = unquote(&rest[key_start..key_start + gt]);
                let val_start = key_start + gt + 1;
                let Some((val, used)) = parse_param_value(&rest[val_start..]) else { break };
                let dt = self
                    .tool_schemas
                    .get(&ipc.func_name)
                    .and_then(|m| m.get(&key))
                    .map(|s| s.as_str());
                let coerced = coerce_minicpm5(&val, dt);
                let val_json = serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
                let key_json = serde_json::to_string(&key).unwrap_or_else(|_| format!("\"{key}\""));
                let fragment = if ipc.params_emitted == 0 {
                    format!("{{{key_json}:{val_json}")
                } else {
                    format!(",{key_json}:{val_json}")
                };
                ipc.params_emitted += 1;
                out.tool_call_deltas.push(frag_delta(ipc.index, fragment));
                self.cursor += val_start + used;
                continue;
            }

            // Outside a call: look for the next `<function name=`.
            let Some(rel_open) = self.buffer[self.cursor..].find(FUNCTION_OPEN) else {
                let end = self.buffer.len();
                let hold = open_prefix_suffix(&self.buffer[self.cursor..end]);
                let emit_end = end - hold;
                if emit_end > self.cursor {
                    out.prose.push_str(&self.buffer[self.cursor..emit_end]);
                    self.cursor = emit_end;
                }
                break;
            };
            let abs_open = self.cursor + rel_open;
            if abs_open > self.cursor {
                out.prose.push_str(&self.buffer[self.cursor..abs_open]);
                self.cursor = abs_open;
            }
            let name_start = abs_open + FUNCTION_OPEN.len();
            let Some(gt) = self.buffer[name_start..].find('>') else { break };
            let name = unquote(&self.buffer[name_start..name_start + gt]);
            let after_gt = name_start + gt + 1;
            if name.is_empty() {
                // Nameless call: drop the open tag, keep scanning.
                self.cursor = after_gt;
                continue;
            }
            let index = self.next_index;
            self.next_index += 1;
            out.tool_call_deltas.push(ToolCallDelta {
                index,
                id: Some(super::new_call_id()),
                r#type: Some("function".to_string()),
                function: Some(FunctionCallDelta { name: Some(name.clone()), arguments: Some(String::new()) }),
            });
            self.in_progress = Some(InProgressCall { index, func_name: name, params_emitted: 0 });
            self.cursor = after_gt;
        }

        if self.cursor >= 4096 && self.in_progress.is_none() {
            let drain = self.cursor;
            self.buffer.drain(..drain);
            self.cursor = 0;
        }
        out
    }

    /// Non-stream feed: one complete delta (name + all arguments) per finished call.
    pub fn feed(&mut self, chunk: &str) -> FeedOutput {
        let s = self.feed_streaming(chunk);
        let mut out = FeedOutput { prose: s.prose, tool_calls: Vec::new() };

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

        let in_progress_index = self.in_progress.as_ref().map(|ipc| ipc.index);
        let mut kept = Vec::new();
        for entry in self.feed_pending.drain(..) {
            if Some(entry.0) == in_progress_index {
                kept.push(entry);
            } else {
                let (index, id, name, args) = entry;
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
        }
        self.feed_pending = kept;
        out
    }
}

impl ToolCallParser for MiniCpm5XmlToolCallParser {
    fn detect(&self, chunk: &str) -> DetectState {
        let unconsumed = &self.buffer[self.cursor..];
        let inside = self.in_progress.is_some() || unconsumed.matches(FUNCTION_OPEN).count() > unconsumed.matches(FUNCTION_CLOSE).count();
        if inside {
            if chunk.contains(FUNCTION_CLOSE) {
                return DetectState::Outside;
            }
            if ends_with_prefix_of(chunk, FUNCTION_CLOSE) {
                return DetectState::MaybeClose;
            }
            return DetectState::Inside;
        }
        if let Some(i) = chunk.rfind(FUNCTION_OPEN) {
            let after = &chunk[i + FUNCTION_OPEN.len()..];
            if after.contains(FUNCTION_CLOSE) {
                return DetectState::Outside;
            }
            if ends_with_prefix_of(after, FUNCTION_CLOSE) {
                return DetectState::MaybeClose;
            }
            return DetectState::Inside;
        }
        if ends_with_prefix_of(chunk, FUNCTION_OPEN) {
            return DetectState::MaybeOpen;
        }
        DetectState::Outside
    }

    fn extract_deltas(&mut self, chunk: &str) -> Vec<ToolCallDelta> {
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
        MiniCpm5XmlToolCallParser::feed(self, chunk)
    }

    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        MiniCpm5XmlToolCallParser::feed_streaming(self, chunk)
    }

    fn has_open_call(&self) -> bool {
        self.in_progress.is_some()
    }
}

fn ends_with_prefix_of(s: &str, needle: &str) -> bool {
    let max = s.len().min(needle.len().saturating_sub(1));
    (1..=max).any(|i| s.is_char_boundary(s.len() - i) && s[s.len() - i..] == needle[..i])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn schemas(entries: &[(&str, &str, &str)]) -> HashMap<String, HashMap<String, String>> {
        let mut m: HashMap<String, HashMap<String, String>> = HashMap::new();
        for (f, p, t) in entries {
            m.entry(f.to_string()).or_default().insert(p.to_string(), t.to_string());
        }
        m
    }

    fn collect(deltas: Vec<ToolCallDelta>) -> Vec<(String, Value)> {
        deltas
            .into_iter()
            .map(|d| {
                let f = d.function.unwrap();
                let a = f.arguments.unwrap_or_else(|| "{}".to_string());
                (f.name.unwrap(), serde_json::from_str(&a).unwrap())
            })
            .collect()
    }

    fn whole(text: &str, sch: &HashMap<String, HashMap<String, String>>) -> (String, Vec<(String, Value)>) {
        let mut p = MiniCpm5XmlToolCallParser::with_tool_schemas(sch.clone());
        let o = p.feed(text);
        (o.prose, collect(o.tool_calls))
    }

    fn per_char(text: &str, sch: &HashMap<String, HashMap<String, String>>) -> (String, Vec<(String, Value)>) {
        let mut p = MiniCpm5XmlToolCallParser::with_tool_schemas(sch.clone());
        let (mut prose, mut calls) = (String::new(), Vec::new());
        for c in text.chars() {
            let o = p.feed(&c.to_string());
            prose.push_str(&o.prose);
            calls.extend(collect(o.tool_calls));
        }
        (prose, calls)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_xml_parse_table() {
        let typed = schemas(&[("f", "n", "integer"), ("f", "b", "boolean"), ("f", "o", "object"), ("f", "s", "string")]);
        let none = HashMap::new();
        let pyt = schemas(&[("f_all", "metric", "boolean"), ("f_all", "tags", "array"), ("f_all", "o", "object"), ("f_all", "s", "string")]);
        // Prose passes through verbatim (same contract as qwen_xml, and the "prose around a call"
        // case below): the newline between two parallel calls is prose.
        type Schemas = HashMap<String, HashMap<String, String>>;
        type Case<'a> = (&'a str, &'a Schemas, &'a str, &'a str, Vec<(&'a str, Value)>);
        let table: Vec<Case> = vec![
            ("single", &none, "<function name=\"get\"><param name=\"city\">Paris</param></function>", "",
                vec![("get", json!({"city": "Paris"}))]),
            ("parallel", &none,
                "<function name=\"a\"><param name=\"x\">1</param></function>\n<function name=\"b\"><param name=\"y\">two</param></function>", "\n",
                vec![("a", json!({"x": 1})), ("b", json!({"y": "two"}))]),
            ("cdata", &none,
                "<function name=\"w\"><param name=\"code\"><![CDATA[a < b </param> && c\nline2]]></param></function>", "",
                vec![("w", json!({"code": "a < b </param> && c\nline2"}))]),
            ("typed", &typed,
                "<function name=\"f\"><param name=\"n\">7</param><param name=\"b\">true</param><param name=\"o\">{\"k\":[1,2]}</param><param name=\"s\">9</param></function>", "",
                vec![("f", json!({"n": 7, "b": true, "o": {"k": [1, 2]}, "s": "9"}))]),
            ("no_params", &none, "<function name=\"ping\"></function>", "", vec![("ping", json!({}))]),
            // The template renders non-string values via Python str(): the model emits that form.
            ("python_literal", &pyt,
                "<function name=\"f_all\"><param name=\"metric\">True</param><param name=\"tags\">['a', 'b']</param><param name=\"o\">{'k': (1, None, 2e3), 'q': \"it's\"}</param><param name=\"s\">['x']</param></function>", "",
                vec![("f_all", json!({"metric": true, "tags": ["a", "b"], "o": {"k": [1, null, 2000.0], "q": "it's"}, "s": "['x']"}))]),
        ];
        for (label, sch, text, want_prose, expected) in &table {
            let (prose, calls) = whole(text, sch);
            assert_eq!(prose, *want_prose, "{label}: prose");
            let want: Vec<(String, Value)> = expected.iter().map(|(n, v)| (n.to_string(), v.clone())).collect();
            assert_eq!(calls, want, "{label}: feed");
            let (prose_c, calls_c) = per_char(text, sch);
            assert_eq!(prose_c, *want_prose, "{label}: per-char prose");
            assert_eq!(calls_c, want, "{label}: per-char feed");
        }

        // prose around a call
        let text = "Sure. <function name=\"get\"><param name=\"city\">Paris</param></function> done";
        let (prose, calls) = whole(text, &none);
        assert_eq!(prose, "Sure.  done");
        assert_eq!(calls, vec![("get".to_string(), json!({"city": "Paris"}))]);
        assert_eq!(per_char(text, &none), (prose, calls));

        // unclosed call is never emitted
        let (_, calls) = whole("<function name=\"get\"><param name=\"city\">Paris</param>", &none);
        assert!(calls.is_empty());

        // streaming: name delta first with id, fragments reassemble to the whole-parse arguments
        let mut p = MiniCpm5XmlToolCallParser::new();
        let mut args = String::new();
        let mut first = true;
        for c in "<function name=\"a\"><param name=\"x\">1</param><param name=\"y\">z</param></function>".chars() {
            for d in p.feed_streaming(&c.to_string()).tool_call_deltas {
                let f = d.function.as_ref().unwrap();
                if first {
                    assert!(d.id.is_some() && f.name.as_deref() == Some("a"));
                    first = false;
                }
                args.push_str(f.arguments.as_deref().unwrap_or(""));
            }
        }
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"x": 1, "y": "z"}));
    }
}
