// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Pure wire parsing of the advisory `prompt_offset_hint` request field.
//!
//! Malformed input is a value (`WireHintError::Malformed`), never an error
//! status: the hint is advisory and an unusable one is ignored.

use serde_json::Value;

/// Engine extras key carrying the parsed hint (`"<msg_index>:<byte_offset>"`).
pub const HINT_EXTRAS_KEY: &str = "engine.prompt_offset_hint";

/// Engine extras key set to "1" by the chat field `prompt_tail_snapshot: true`.
pub const TIP_EXTRAS_KEY: &str = "engine.swa_turn_tip";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireHint {
    pub msg_index: u32,
    pub byte_offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireHintError {
    Malformed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnthropicHint {
    Message { index: u32, byte: u64 },
    System { byte: u64 },
}

fn get_u64(obj: &serde_json::Map<String, Value>, key: &str) -> Result<u64, WireHintError> {
    // `as_u64` is None for negatives, floats and non-numbers.
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or(WireHintError::Malformed)
}

/// `{"message_index": u32, "byte_offset": u64}`.
pub fn parse_chat_hint(v: &Value) -> Result<WireHint, WireHintError> {
    let obj = v.as_object().ok_or(WireHintError::Malformed)?;
    let idx = get_u64(obj, "message_index")?;
    let msg_index = u32::try_from(idx).map_err(|_| WireHintError::Malformed)?;
    let byte_offset = get_u64(obj, "byte_offset")?;
    Ok(WireHint { msg_index, byte_offset })
}

/// `{"byte_offset": u64}`, message index 0.
pub fn parse_completions_hint(v: &Value) -> Result<WireHint, WireHintError> {
    let obj = v.as_object().ok_or(WireHintError::Malformed)?;
    let byte_offset = get_u64(obj, "byte_offset")?;
    Ok(WireHint { msg_index: 0, byte_offset })
}

/// `{"message_index": u32, "byte_offset": u64}` or `{"system": true, "byte_offset": u64}`.
pub fn parse_anthropic_explicit(v: &Value) -> Result<AnthropicHint, WireHintError> {
    let obj = v.as_object().ok_or(WireHintError::Malformed)?;
    let byte = get_u64(obj, "byte_offset")?;
    if obj.contains_key("message_index") {
        let idx = get_u64(obj, "message_index")?;
        let index = u32::try_from(idx).map_err(|_| WireHintError::Malformed)?;
        return Ok(AnthropicHint::Message { index, byte });
    }
    match obj.get("system") {
        Some(Value::Bool(true)) => Ok(AnthropicHint::System { byte }),
        _ => Err(WireHintError::Malformed),
    }
}

/// First system block with cache_control, else the first message block with it.
/// Tools-only breakpoints are not passed in.
pub fn pick_shallowest_breakpoint(
    system: &[(usize, usize, bool)],
    messages: &[(usize, usize, bool)],
) -> Option<AnthropicHint> {
    if let Some(&(_, end, _)) = system.iter().find(|(_, _, cc)| *cc) {
        return Some(AnthropicHint::System { byte: end as u64 });
    }
    messages
        .iter()
        .find(|(_, _, cc)| *cc)
        .map(|&(msg, end, _)| AnthropicHint::Message { index: msg as u32, byte: end as u64 })
}

/// Input `(is_text, text_len, has_cc)` per system block, in order. Non-text
/// blocks are dropped; text blocks are joined with "\n" and an empty text block
/// is kept (adds its separator). Returns `(block, byte_end, has_cc)` where
/// `block` is the index in the input slice.
pub fn system_block_ends(blocks: &[(bool, usize, bool)]) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut first = true;
    for (i, &(is_text, len, cc)) in blocks.iter().enumerate() {
        if !is_text {
            continue;
        }
        if !first {
            pos += 1; // "\n" separator
        }
        first = false;
        pos += len;
        out.push((i, pos, cc));
    }
    out
}

/// Input `(request_msg_index, is_text, text_len, has_cc)` per message block, in
/// order. Text blocks are joined with "" per message; empty text blocks are
/// skipped. Returns `(request_msg, byte_end_in_joined_msg_text, has_cc)`.
pub fn message_block_ends(blocks: &[(usize, bool, usize, bool)]) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut cur_msg: Option<usize> = None;
    let mut pos = 0usize;
    for &(msg, is_text, len, cc) in blocks {
        if cur_msg != Some(msg) {
            cur_msg = Some(msg);
            pos = 0;
        }
        if !is_text || len == 0 {
            continue;
        }
        pos += len;
        out.push((msg, pos, cc));
    }
    out
}

/// `"<msg_index>:<byte_offset>"`.
pub fn kv_value(h: &WireHint) -> String {
    format!("{}:{}", h.msg_index, h.byte_offset)
}

/// Engine extras key carrying the parsed `prompt_offset_hints` array.
pub const HINTS_EXTRAS_KEY: &str = "engine.prompt_offset_hints";

/// Most entries one request may carry (wire limit; the engine keeps at most
/// `prompt_hint::boundary_room` non-pin boundaries (snapshot retention cap) and
/// echoes the rest `reason=snap_cap`).
pub const MAX_HINTS: usize = 4;

/// Where one array entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WirePoint {
    Message(WireHint),
    /// End of this request's prompt history (no generation prompt).
    End,
}

/// One `prompt_offset_hints` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireHintEntry {
    pub point: WirePoint,
    /// `true` = pin the snapshot in the radix tree, `false` = keep it only
    /// through this request's snapshot thinning.
    pub hard: bool,
}

fn get_choice(obj: &serde_json::Map<String, Value>, key: &str, values: [&str; 2]) -> Result<bool, WireHintError> {
    match obj.get(key) {
        None => Ok(false),
        Some(Value::String(s)) if s == values[0] => Ok(false),
        Some(Value::String(s)) if s == values[1] => Ok(true),
        Some(_) => Err(WireHintError::Malformed),
    }
}

/// `[{"message_index", "byte_offset" | "at": "end", "pin"?}, ...]`,
/// 1..=`MAX_HINTS` entries. Any malformed entry rejects the whole array.
pub fn parse_chat_hints(v: &Value) -> Result<Vec<WireHintEntry>, WireHintError> {
    let arr = v.as_array().ok_or(WireHintError::Malformed)?;
    if arr.is_empty() || arr.len() > MAX_HINTS {
        return Err(WireHintError::Malformed);
    }
    arr.iter()
        .map(|e| {
            let obj = e.as_object().ok_or(WireHintError::Malformed)?;
            let point = match obj.get("at") {
                Some(Value::String(s)) if s == "end" => {
                    if obj.contains_key("message_index") || obj.contains_key("byte_offset") {
                        return Err(WireHintError::Malformed);
                    }
                    WirePoint::End
                }
                Some(_) => return Err(WireHintError::Malformed),
                None => WirePoint::Message(parse_chat_hint(e)?),
            };
            // pin: "hard" (default) | "none".
            let none = get_choice(obj, "pin", ["hard", "none"])?;
            Ok(WireHintEntry { point, hard: !none })
        })
        .collect()
}

/// `;`-joined `"<msg>:<byte>:<pin>"` / `"end:<pin>"`.
pub fn kv_value_list(v: &[WireHintEntry]) -> String {
    v.iter()
        .map(|e| {
            let pin = if e.hard { "hard" } else { "none" };
            match e.point {
                WirePoint::Message(h) => format!("{}:{}:{pin}", h.msg_index, h.byte_offset),
                WirePoint::End => format!("end:{pin}"),
            }
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// Shift every message entry's index by `by` (a system message inserted in front).
/// None when an index would leave `u32`.
pub fn shift_hints(v: &[WireHintEntry], by: u32) -> Option<Vec<WireHintEntry>> {
    v.iter()
        .map(|e| match e.point {
            WirePoint::Message(h) => Some(WireHintEntry {
                point: WirePoint::Message(WireHint { msg_index: h.msg_index.checked_add(by)?, ..h }),
                ..*e
            }),
            WirePoint::End => Some(*e),
        })
        .collect()
}

/// Wire JSON of `v` (the inverse of [`parse_chat_hints`]).
pub fn hints_json(v: &[WireHintEntry]) -> Value {
    Value::Array(
        v.iter()
            .map(|e| {
                let mut m = serde_json::Map::new();
                match e.point {
                    WirePoint::Message(h) => {
                        m.insert("message_index".into(), h.msg_index.into());
                        m.insert("byte_offset".into(), h.byte_offset.into());
                    }
                    WirePoint::End => {
                        m.insert("at".into(), "end".into());
                    }
                }
                m.insert("pin".into(), (if e.hard { "hard" } else { "none" }).into());
                Value::Object(m)
            })
            .collect(),
    )
}

pub fn log_malformed() {
    tracing::info!(event = "prompt_hint", outcome = "ignored", reason = "malformed");
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn chat_hint_parse_rows() {
        assert_eq!(
            parse_chat_hint(&json!({"message_index": 1, "byte_offset": 42})),
            Ok(WireHint { msg_index: 1, byte_offset: 42 })
        );
        for bad in [
            json!({"message_index": -1, "byte_offset": 4}),
            json!({"message_index": 1, "byte_offset": -4}),
            json!({"message_index": 1.5, "byte_offset": 4}),
            json!({"message_index": "1", "byte_offset": 4}),
            json!({"message_index": 1}),
            json!({"byte_offset": 4}),
            json!({"message_index": 4294967296u64, "byte_offset": 4}),
            json!(7),
            json!(null),
        ] {
            assert_eq!(parse_chat_hint(&bad), Err(WireHintError::Malformed), "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn completions_hint_parse_rows() {
        assert_eq!(
            parse_completions_hint(&json!({"byte_offset": 9})),
            Ok(WireHint { msg_index: 0, byte_offset: 9 })
        );
        for bad in [json!({"byte_offset": -1}), json!({"byte_offset": 1.0}), json!({}), json!("x")] {
            assert_eq!(parse_completions_hint(&bad), Err(WireHintError::Malformed), "{bad}");
        }
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn anthropic_explicit_and_breakpoint_pick_rows() {
        assert_eq!(
            parse_anthropic_explicit(&json!({"message_index": 2, "byte_offset": 5})),
            Ok(AnthropicHint::Message { index: 2, byte: 5 })
        );
        assert_eq!(
            parse_anthropic_explicit(&json!({"system": true, "byte_offset": 7})),
            Ok(AnthropicHint::System { byte: 7 })
        );
        assert_eq!(parse_anthropic_explicit(&json!({"byte_offset": 7})), Err(WireHintError::Malformed));
        assert_eq!(
            parse_anthropic_explicit(&json!({"system": false, "byte_offset": 7})),
            Err(WireHintError::Malformed)
        );

        // Joins: system "\n", message "".
        let sys = system_block_ends(&[(true, 3, false), (true, 4, true)]);
        assert_eq!(sys, vec![(0, 3, false), (1, 8, true)]);
        // RT-60: empty text block before the cc block counts its "\n".
        let sys = system_block_ends(&[(true, 3, false), (true, 0, false), (true, 4, true)]);
        assert_eq!(sys, vec![(0, 3, false), (1, 4, false), (2, 9, true)]);
        // RT-60: non-text block before the cc block is not counted.
        let sys = system_block_ends(&[(true, 3, false), (false, 100, false), (true, 4, true)]);
        assert_eq!(sys, vec![(0, 3, false), (2, 8, true)]);
        // cache_control on a dropped non-text block yields no hint.
        let sys = system_block_ends(&[(true, 3, false), (false, 100, true)]);
        assert_eq!(pick_shallowest_breakpoint(&sys, &[]), None);

        // Message joins with "", empty text blocks skipped, per-message reset.
        let msgs = message_block_ends(&[
            (0, true, 2, false),
            (0, true, 0, true), // skipped, so its cc is lost
            (1, true, 3, false),
            (1, true, 4, true),
        ]);
        assert_eq!(msgs, vec![(0, 2, false), (1, 3, false), (1, 7, true)]);

        // Pick: system wins over messages; message-only; none.
        assert_eq!(
            pick_shallowest_breakpoint(&[(0, 3, false), (1, 8, true)], &[(0, 2, true)]),
            Some(AnthropicHint::System { byte: 8 })
        );
        assert_eq!(
            pick_shallowest_breakpoint(&[(0, 3, false)], &msgs),
            Some(AnthropicHint::Message { index: 1, byte: 7 })
        );
        assert_eq!(pick_shallowest_breakpoint(&[(0, 3, false)], &[(0, 2, false)]), None);
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn extras_kv_value_rows() {
        assert_eq!(HINT_EXTRAS_KEY, "engine.prompt_offset_hint");
        assert_eq!(kv_value(&WireHint { msg_index: 0, byte_offset: 0 }), "0:0");
        assert_eq!(kv_value(&WireHint { msg_index: 3, byte_offset: 4500 }), "3:4500");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn chat_hints_array_rows() {
        let v = json!([
            {"message_index": 1, "byte_offset": 9210, "pin": "hard"},
            {"at": "end", "pin": "none"},
            {"message_index": 0, "byte_offset": 3}
        ]);
        let p = parse_chat_hints(&v).unwrap();
        assert_eq!(
            p,
            vec![
                WireHintEntry { point: WirePoint::Message(WireHint { msg_index: 1, byte_offset: 9210 }), hard: true },
                WireHintEntry { point: WirePoint::End, hard: false },
                WireHintEntry { point: WirePoint::Message(WireHint { msg_index: 0, byte_offset: 3 }), hard: true },
            ]
        );
        assert_eq!(kv_value_list(&p), "1:9210:hard;end:none;0:3:hard");
        assert_eq!(parse_chat_hints(&hints_json(&p)).unwrap(), p);
        assert_eq!(kv_value_list(&shift_hints(&p, 1).unwrap()), "2:9210:hard;end:none;1:3:hard");
        // Unknown keys are ignored, an old client's `align` included.
        let plain = parse_chat_hints(&json!([{"at": "end"}]));
        assert_eq!(parse_chat_hints(&json!([{"at": "end", "align": "page"}])), plain);
        assert_eq!(parse_chat_hints(&json!([{"at": "end", "foo": 1}])), plain);
        for bad in [
            json!([]),
            json!({"at": "end"}),
            json!([{"at": "start"}]),
            json!([{"at": "end", "byte_offset": 3}]),
            json!([{"at": "end", "pin": "soft"}]),
            json!([{"message_index": 1}]),
            json!([{"at": "end"}, {"at": "end"}, {"at": "end"}, {"at": "end"}, {"at": "end"}]),
        ] {
            assert_eq!(parse_chat_hints(&bad), Err(WireHintError::Malformed), "{bad}");
        }
        assert_eq!(HINTS_EXTRAS_KEY, "engine.prompt_offset_hints");
    }

    #[laiath_test_macros::laiath_test(wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no", model="model-agnostic", feature="none", exe="laiath-api", api="none", judgment="deterministic-assert")]
    #[test]
    fn shift_hints_overflow_rows() {
        let at = |msg_index, hard| WireHintEntry {
            point: WirePoint::Message(WireHint { msg_index, byte_offset: 3 }),
            hard,
        };
        let end = WireHintEntry { point: WirePoint::End, hard: false };
        assert_eq!(shift_hints(&[at(u32::MAX - 1, true), end], 1), Some(vec![at(u32::MAX, true), end]));
        assert_eq!(shift_hints(&[at(u32::MAX, false)], 1), None);
        assert_eq!(shift_hints(&[at(u32::MAX, false)], 0), Some(vec![at(u32::MAX, false)]));
    }
}
