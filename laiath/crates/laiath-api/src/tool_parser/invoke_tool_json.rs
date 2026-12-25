// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! `invoke_tool_json` tool-call output parser (inkling2_loop).
//!
//! Grammar the model emits (template `inkling2_mini_chat_template.jinja:113-120`):
//! `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`.
//! The generation prompt already ends with `<|message_model|>`, so the first call of
//! a turn starts at `NAME<|content_invoke_tool_json|>`. The body JSON is authoritative
//! for the name; the header name is only a fallback. A call is emitted once its JSON
//! object closes. Prose drops the framing markers (`<|message_model|>`,
//! `<|end_message|>`), the header name in front of an invoke marker, and withholds a
//! trailing partial marker (and the name-like word before it) until it resolves.

use std::collections::HashMap;

use serde_json::Value;

use super::qwen_xml::{FeedOutput, StreamingFeedOutput};
use super::{new_call_id, DetectState, FinishOutput, ToolCallParser};
use crate::protocol::openai::schema::{FunctionCallDelta, ToolCallDelta};

const INVOKE: &str = "<|content_invoke_tool_json|>";
const END_MSG: &str = "<|end_message|>";
const MSG_MODEL: &str = "<|message_model|>";
const MARKERS: [&str; 3] = [INVOKE, END_MSG, MSG_MODEL];

enum PErr {
    Incomplete,
    Bad,
}

/// Streaming `invoke_tool_json` parser. One instance per request.
#[derive(Debug, Default)]
pub struct InvokeToolJsonParser {
    buffer: String,
    cursor: usize,
    next_index: u32,
}

impl InvokeToolJsonParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Argument values are typed JSON, so schema hints are not needed.
    pub fn with_tool_schemas(_tool_schemas: HashMap<String, HashMap<String, String>>) -> Self {
        Self::default()
    }

    pub fn feed(&mut self, chunk: &str) -> FeedOutput {
        self.buffer.push_str(chunk);
        let mut out = FeedOutput::default();
        loop {
            let rem = &self.buffer[self.cursor..];
            let Some((pos, m)) = earliest_marker(rem) else {
                let hold = hold_len(rem);
                let end = self.buffer.len() - hold;
                out.prose.push_str(&self.buffer[self.cursor..end]);
                self.cursor = end;
                break;
            };
            if m != INVOKE {
                out.prose.push_str(&rem[..pos]);
                self.cursor += pos + m.len();
                continue;
            }
            let run = name_run(&rem[..pos]);
            let head = pos - run;
            out.prose.push_str(&rem[..head]);
            let header = rem[head..pos].to_string();
            let abs_head = self.cursor + head;
            match parse_body(&rem[pos + INVOKE.len()..], &header) {
                Ok((name, args, used)) => {
                    out.tool_calls.push(ToolCallDelta {
                        index: self.next_index,
                        id: Some(new_call_id()),
                        r#type: Some("function".to_string()),
                        function: Some(FunctionCallDelta { name: Some(name), arguments: Some(args) }),
                    });
                    self.next_index += 1;
                    self.cursor += pos + INVOKE.len() + used;
                }
                Err(PErr::Incomplete) => {
                    self.cursor = abs_head;
                    break;
                }
                // Not a call: drop the marker so it never reaches content.
                Err(PErr::Bad) => self.cursor += pos + INVOKE.len(),
            }
        }
        self.buffer.drain(..self.cursor);
        self.cursor = 0;
        out
    }

    /// End of generation: an open call and a trailing partial marker are dropped
    /// (counted in `dropped_bytes`), never returned as prose; a held name-like
    /// word is released.
    pub fn finish(&mut self) -> FinishOutput {
        let buf = std::mem::take(&mut self.buffer);
        let rem = &buf[self.cursor.min(buf.len())..];
        self.cursor = 0;
        if let Some(i) = rem.find(INVOKE) {
            let head = i - name_run(&rem[..i]);
            return FinishOutput {
                prose: rem[..head].to_string(),
                tool_calls: Vec::new(),
                dropped_bytes: rem.len() - head,
            };
        }
        let partial = partial_len(rem);
        FinishOutput {
            prose: rem[..rem.len() - partial].to_string(),
            tool_calls: Vec::new(),
            dropped_bytes: partial,
        }
    }
}

impl ToolCallParser for InvokeToolJsonParser {
    fn detect(&self, chunk: &str) -> DetectState {
        let mut all = self.buffer[self.cursor..].to_string();
        all.push_str(chunk);
        match all.rfind(INVOKE) {
            Some(i) => {
                if all[i..].contains(END_MSG) {
                    DetectState::Outside
                } else {
                    DetectState::Inside
                }
            }
            None if partial_len(&all) > 0 => DetectState::MaybeOpen,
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
    }

    fn feed(&mut self, chunk: &str) -> FeedOutput {
        InvokeToolJsonParser::feed(self, chunk)
    }

    /// Calls arrive whole (one delta with id, name and full arguments), so this is
    /// `feed` re-shaped: stream and non-stream give the same tool_calls.
    fn feed_streaming(&mut self, chunk: &str) -> StreamingFeedOutput {
        let o = InvokeToolJsonParser::feed(self, chunk);
        StreamingFeedOutput {
            prose: o.prose,
            call_completed: !o.tool_calls.is_empty(),
            tool_call_deltas: o.tool_calls,
        }
    }

    fn finish(&mut self) -> FinishOutput {
        InvokeToolJsonParser::finish(self)
    }
}

fn earliest_marker(s: &str) -> Option<(usize, &'static str)> {
    MARKERS.iter().filter_map(|m| s.find(m).map(|i| (i, *m))).min_by_key(|(i, _)| *i)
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

fn is_name_char(c: char) -> bool {
    c.is_alphanumeric() || "_-.:/".contains(c)
}

/// Byte length of the trailing run of tool-name characters of `s`.
fn name_run(s: &str) -> usize {
    s.len() - s.trim_end_matches(is_name_char).len()
}

/// Bytes withheld at the end of `s`: a partial marker plus the name-like word in
/// front of it, else just the trailing name-like word (a possible call header).
fn hold_len(s: &str) -> usize {
    let p = partial_len(s);
    p + name_run(&s[..s.len() - p])
}

/// Parse the text after the invoke marker: `{"name":..,"args":{..}}`. Returns the
/// tool name, the arguments JSON text and the byte length consumed.
fn parse_body(s: &str, header: &str) -> Result<(String, String, usize), PErr> {
    let t = s.trim_start();
    let lead = s.len() - t.len();
    match t.chars().next() {
        None => return Err(PErr::Incomplete),
        Some('{') => {}
        Some(_) => return Err(PErr::Bad),
    }
    let mut de = serde_json::Deserializer::from_str(t).into_iter::<Value>();
    let v = match de.next() {
        None => return Err(PErr::Incomplete),
        Some(Ok(v)) => v,
        Some(Err(e)) if e.is_eof() => return Err(PErr::Incomplete),
        Some(Err(_)) => return Err(PErr::Bad),
    };
    let used = lead + de.byte_offset();
    let Value::Object(obj) = v else { return Err(PErr::Bad) };
    let name = obj
        .get("name")
        .and_then(|n| n.as_str())
        .filter(|n| !n.is_empty())
        .unwrap_or(header)
        .to_string();
    if name.is_empty() {
        return Err(PErr::Bad);
    }
    let args = match obj.get("args").or_else(|| obj.get("arguments")) {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    Ok((name, args, used))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CALL: &str = r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#;

    fn run_chunks(chunks: &[&str]) -> (String, Vec<(String, String)>) {
        let mut p = InvokeToolJsonParser::new();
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

    fn split_every_byte(s: &str) -> (String, Vec<(String, String)>) {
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
    fn invoke_tool_json_single_and_split() {
        let (prose, calls) = run_chunks(&[CALL]);
        assert_eq!(prose, "");
        assert_eq!(calls, vec![("get_weather".to_string(), r#"{"city":"Paris"}"#.to_string())]);
        assert_eq!(split_every_byte(CALL), (prose, calls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn invoke_tool_json_multiple_nested_array_escape() {
        let text = concat!(
            r#"a<|content_invoke_tool_json|>{"name":"a","args":{"o":{"k":[1,2,{"z":null}]},"s":"q\"x\\y}"}}<|end_message|>"#,
            r#"<|message_model|>b<|content_invoke_tool_json|>{"name":"b","args":{}}<|end_message|>"#,
        );
        let (prose, calls) = run_chunks(&[text]);
        assert_eq!(prose, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "a");
        let v: Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(v["o"]["k"][2]["z"], Value::Null);
        assert_eq!(v["s"], "q\"x\\y}");
        assert_eq!(calls[1], ("b".to_string(), "{}".to_string()));
        assert_eq!(split_every_byte(text), (prose, calls));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn invoke_tool_json_prose_and_trailing_end_message() {
        // Answer text then a trailing `<|end_message|>`: the marker never reaches content.
        let (prose, calls) = run_chunks(&["The answer is 42.<|end_message|>"]);
        assert_eq!(prose, "The answer is 42.");
        assert!(calls.is_empty());
        let t = "Let me check.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"c\":1}}<|end_message|>";
        let (prose, calls) = run_chunks(&[t]);
        assert_eq!(prose, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(split_every_byte(t), (prose, calls));
        // A trailing name-like word is held then released at finish.
        let (prose, _) = run_chunks(&["hello wor", "ld"]);
        assert_eq!(prose, "hello world");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn invoke_tool_json_truncated_block_dropped() {
        let cut = r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Pa"#;
        let mut p = InvokeToolJsonParser::new();
        let o = p.feed(&format!("hi {cut}"));
        assert_eq!(o.prose, "hi ");
        assert!(o.tool_calls.is_empty());
        let f = p.finish();
        assert_eq!(f.prose, "");
        assert_eq!(f.dropped_bytes, cut.len());
        assert!(f.tool_calls.is_empty());
    }
}
