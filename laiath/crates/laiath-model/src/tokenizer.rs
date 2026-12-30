// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// BPE Tokenizer for Qwen3.5 (GPT-2 style byte-level BPE).
//
// Reads vocabulary and merge rules from GGUF metadata.
// Implements encode (text -> token IDs) and decode (token IDs -> text).

use std::collections::HashMap;

use crate::arches::{blessed_template_hashes, MINICPM5_DENSE};
use crate::crypto;
use crate::gguf::{GgufFile, GgufValue};

/// ADVISORY ONLY (#1402 D4, ADR-1 amendment): reason
/// `compute_template_fingerprint_and_gate` flagged this GGUF's
/// `tokenizer.chat_template` as not byte-matching a pinned
/// `blessed_template_hashes(arch)` entry, logged at load time via
/// `tools_unsupported()`. This is NO LONGER consulted for tool-calling
/// admission -- neither `tokenizer.rs` (see
/// `apply_chat_template_with_tools_checked`'s runtime structural guard,
/// which is the real admission gate now) nor the HTTP layer (the OpenAI/
/// Anthropic/Responses handlers gate on `arches::supports_tools(arch)`, a
/// static per-arch capability check, not this field) reject a request
/// because of it. Byte-exact hash mismatches are common and harmless
/// (whitespace/line-ending/comment repackaging by different GGUF
/// quantizers), so gating admission on them produced false-positive 422s;
/// the structural guard below rejects only on the ACTUAL failure mode
/// (rendered tools-prompt can't elicit a parseable tool call).
#[derive(Debug, Clone)]
pub enum ToolsUnsupportedReason {
    /// The GGUF did not expose a `tokenizer.chat_template` string.
    TokenizerTemplateMissing,
    /// The GGUF exposed a `tokenizer.chat_template`, but its
    /// fingerprint (`crypto::FINGERPRINT_ALG`) was not in `blessed_template_hashes(arch)`. Advisory only
    /// -- see the enum's own doc comment.
    GgufTemplateHashMismatch {
        arch: String,
        /// Hex-encoded fingerprint (`crypto::FINGERPRINT_ALG`) of the GGUF's template string.
        found: String,
    },
}

/// GPT-2 byte-level BPE tokenizer.
pub struct Tokenizer {
    /// Token string -> token ID
    token_to_id: HashMap<Vec<u8>, u32>,
    /// Token ID -> token bytes
    id_to_token: Vec<Vec<u8>>,
    /// Merge rules: (pair) -> merge priority (lower = higher priority)
    merges: HashMap<(Vec<u8>, Vec<u8>), usize>,
    /// Special token IDs
    pub eos_token_id: u32,
    pub bos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    /// Extra end-of-generation ids beyond `eos_token_id` for non-gemma4
    /// archs (Qwen: `<|endoftext|>` + `<|im_end|>`, matching HF
    /// `generation_config.eos_token_id=[im_end, endoftext]`; plus the GGUF
    /// `tokenizer.ggml.eot_token_id` when present). Empty for gemma4, whose
    /// stop set is `extra_stop_tokens_inner`. Derived once at load.
    extra_eos_ids: Vec<u32>,
    /// fingerprint (`crypto::FINGERPRINT_ALG`) of the GGUF's `tokenizer.chat_template` string.
    chat_template_hash: Option<crypto::Fingerprint>,
    /// `Some(reason)` if this model can NOT serve tool-calling requests.
    tools_unsupported: Option<ToolsUnsupportedReason>,
    /// Cached architecture string (from `general.architecture`).
    arch: String,
    /// Family key (`arches::family_key(arch, pre)`), resolved once at load; the
    /// family arms (tool marker, thinking default) key on it, not on `arch`.
    family: String,
    /// Compiled minijinja environment for the GGUF's actual
    /// `tokenizer.chat_template` Jinja source -- the SOLE chat-template
    /// renderer (#1402 D3). `None` if the GGUF template was missing or
    /// failed to compile at load time, in which case
    /// `apply_chat_template_with_tools_checked` returns `Err` (there is no
    /// hand-rolled fallback any more).
    jinja_env: Option<minijinja::Environment<'static>>,
    /// The chat template renders scalar tool-call argument values with
    /// `| string` (`True`) rather than `| tojson` (`true`); see
    /// `jinja_render::template_tool_args_use_string`.
    tool_args_use_string: bool,
    /// Byte trie over the model's special-token set (derived from
    /// `tokenizer.ggml.token_type` CONTROL/USER_DEFINED entries), used by
    /// `encode()` to split off special-token substrings before running BPE
    /// on the surrounding gaps. Built for every arch (gemma4 included);
    /// empty for the test/stub constructors (which keep their pre-existing
    /// behavior) and when the GGUF carries no CONTROL/USER_DEFINED tokens.
    special_trie: SpecialTrie,
    /// True when the pre-tokenizer letter run is `[\p{L}\p{M}]+` (HF Qwen3.5/3.6,
    /// GGUF `tokenizer.ggml.pre == "qwen35"`); false for `\p{L}+` pre-types
    /// (qwen2/qwen3/minicpm). Gated by pre-type, never by arch.
    letter_run_includes_marks: bool,
    /// True when digit runs are first isolated into groups of at most 3 (HF
    /// MiniCPM5 `Split \p{N}{1,3}` before the letter-run regex, GGUF
    /// `tokenizer.ggml.pre == "minicpm5"`). Gated by pre-type, never by arch.
    digit_groups: bool,
    /// True for the HF o200k split regex (case-split words, trailing contractions,
    /// `\p{N}{1,3}`; GGUF `tokenizer.ggml.pre == "inkling2"`). Gated by pre-type.
    o200k: bool,
    /// See `reuse_fingerprint()`.
    reuse_fp: [u8; 32],
}

/// Deterministic fingerprint of vocab + merges (sorted by priority, then
/// bytes, since `merges` is a HashMap) + chat template hash.
fn compute_reuse_fp(
    id_to_token: &[Vec<u8>],
    merges: &HashMap<(Vec<u8>, Vec<u8>), usize>,
    chat_template_hash: &Option<crypto::Fingerprint>,
) -> crypto::Fingerprint {
    let mut h = crypto::Fingerprinter::new();
    h.update(&(id_to_token.len() as u64).to_le_bytes());
    for t in id_to_token {
        h.update(&(t.len() as u64).to_le_bytes());
        h.update(t);
    }
    type MergeEntry<'a> = (&'a (Vec<u8>, Vec<u8>), &'a usize);
    let mut m: Vec<MergeEntry> = merges.iter().collect();
    m.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(b.0)));
    h.update(&(m.len() as u64).to_le_bytes());
    for ((a, b), p) in m {
        h.update(&(*p as u64).to_le_bytes());
        h.update(&(a.len() as u64).to_le_bytes());
        h.update(a);
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    }
    match chat_template_hash {
        Some(x) => {
            h.update(&[1]);
            h.update(x);
        }
        None => {
            h.update(&[0]);
        }
    }
    h.finish()
}

/// A single node in `SpecialTrie`: byte -> child index, plus an optional
/// token id if a special token ends exactly at this node.
#[derive(Default)]
struct SpecialTrieNode {
    children: HashMap<u8, usize>,
    token_id: Option<u32>,
}

/// Hand-rolled byte trie over the special-token set, supporting
/// leftmost-longest matching (mirrors the hand-rolled style of
/// `pretokenize`/`bpe_merge` -- no new dependency).
#[derive(Default)]
struct SpecialTrie {
    nodes: Vec<SpecialTrieNode>,
    /// Longest inserted special-token byte length (0 when none).
    max_len: usize,
}

/// A word (or special-token) end recorded during encode, used by
/// `encode_incremental` to reuse a prefix of a previous encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeCheckpoint {
    /// Whole-text byte offset of the word / special-token end.
    pub byte_off: u32,
    /// Number of ids emitted before this offset.
    pub tok_idx: u32,
    /// Exclusive bound of the bytes read to decide this word (a read past
    /// end-of-text counts as `text.len() + 1`).
    pub t: u32,
}

/// Result of `Tokenizer::encode_incremental`.
pub struct IncrementalEncode {
    pub ids: Vec<u32>,
    pub checkpoints: Vec<EncodeCheckpoint>,
    pub reused_tokens: u32,
}

impl SpecialTrie {
    fn new() -> Self {
        Self { nodes: vec![SpecialTrieNode::default()], max_len: 0 }
    }

    fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    fn insert(&mut self, bytes: &[u8], id: u32) {
        self.max_len = self.max_len.max(bytes.len());
        let mut cur = 0usize;
        for &b in bytes {
            cur = match self.nodes[cur].children.get(&b) {
                Some(&next) => next,
                None => {
                    self.nodes.push(SpecialTrieNode::default());
                    let next = self.nodes.len() - 1;
                    self.nodes[cur].children.insert(b, next);
                    next
                }
            };
        }
        self.nodes[cur].token_id = Some(id);
    }

    /// Find the longest special-token match starting exactly at `bytes[pos..]`.
    /// Returns `(end_pos, token_id)` on a hit.
    fn longest_match_at(&self, bytes: &[u8], pos: usize) -> Option<(usize, u32)> {
        let mut cur = 0usize;
        let mut best: Option<(usize, u32)> = None;
        let mut i = pos;
        loop {
            if let Some(id) = self.nodes[cur].token_id {
                best = Some((i, id));
            }
            if i >= bytes.len() {
                break;
            }
            match self.nodes[cur].children.get(&bytes[i]) {
                Some(&next) => {
                    cur = next;
                    i += 1;
                }
                None => break,
            }
        }
        best
    }
}

/// GPT-2 byte-to-unicode mapping.
/// Maps bytes 0..255 to unicode characters used in the vocabulary.
fn byte_to_unicode() -> HashMap<u8, char> {
    let mut map = HashMap::new();
    let mut n = 0u32;
    // Printable ASCII + some Latin-1 ranges map to themselves
    for b in 0u8..=255 {
        let ch = match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as u32,
            _ => {
                let c = 256 + n;
                n += 1;
                c
            }
        };
        map.insert(b, char::from_u32(ch).unwrap());
    }
    map
}

/// Inverse: unicode char -> byte
fn unicode_to_byte() -> HashMap<char, u8> {
    byte_to_unicode().into_iter().map(|(b, c)| (c, b)).collect()
}

/// Fingerprint the GGUF `tokenizer.chat_template` string against
/// `blessed_template_hashes(arch)`. ADVISORY ONLY (#1402 D4, ADR-1
/// amendment): the returned `ToolsUnsupportedReason` is logged at load time
/// (`from_gguf`'s `eprintln!`) and exposed via `Tokenizer::tools_unsupported`
/// for observability, but is NOT consulted for tool-calling admission any
/// more -- see `ToolsUnsupportedReason`'s doc comment.
fn compute_template_fingerprint_and_gate(
    gguf: &GgufFile,
    arch: &str,
) -> (Option<crypto::Fingerprint>, Option<ToolsUnsupportedReason>) {
    let template = match gguf.get_str("tokenizer.chat_template") {
        Ok(s) => s,
        Err(_) => return (None, Some(ToolsUnsupportedReason::TokenizerTemplateMissing)),
    };
    let hash: crypto::Fingerprint = template_fingerprint_256(template.as_bytes());
    let blessed = blessed_template_hashes(arch);
    if blessed.iter().any(|b| b == &hash) {
        (Some(hash), None)
    } else {
        (
            Some(hash),
            Some(ToolsUnsupportedReason::GgufTemplateHashMismatch {
                arch: arch.to_string(),
                found: crypto::hex(&hash),
            }),
        )
    }
}

/// 256-bit content fingerprint (`crypto::FINGERPRINT_ALG`) for the GGUF Jinja template.
fn template_fingerprint_256(bytes: &[u8]) -> crypto::Fingerprint {
    crypto::fingerprint(bytes)
}

/// A single message in a chat conversation.
///
/// The `tool_calls` and `tool_call_id` fields are consumed by the
/// `ChatMlToolCall` template variant when the model supports tool-calling.
#[derive(Clone)]
pub struct ChatMessage {
    pub role: String,    // "system", "user", "assistant", or "tool"
    pub content: String,
    /// Present when this message is an assistant turn carrying tool calls.
    pub tool_calls: Option<Vec<ToolCallPayload>>,
    /// Present when `role == "tool"`.
    pub tool_call_id: Option<String>,
    /// The client sent `content: null`; the template sees none (Python
    /// `None`), not "". Set only for a native-history arch
    /// (`Tokenizer::renders_native_tool_history`).
    pub content_null: bool,
    /// Client-sent `reasoning_content` of an assistant turn, verbatim; the
    /// template sees `message.reasoning_content` only when `Some`.
    pub reasoning_content: Option<String>,
    /// When `Some`, the template sees `content` as this part list (one entry
    /// per client content part, in order); `content` keeps the flat string for
    /// `compute_last_query_index` and every other reader. Set only for an
    /// inkling2_loop message that carries an image.
    pub content_parts: Option<Vec<ChatContentPart>>,
}

/// One client content part of a `ChatMessage` whose template sees a part list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatContentPart {
    Text(String),
    Image,
}

/// Result of `Tokenizer::encode_qwen4moe_segments`: the ids and the count of ids from the
/// segments before the generation prompt.
#[derive(Clone, Debug)]
pub struct Qwen4SegmentIds {
    pub ids: Vec<u32>,
    pub no_gen_len: usize,
}

/// Tool-call payload carried by an assistant-role `ChatMessage`.
#[derive(Clone, Debug)]
pub struct ToolCallPayload {
    pub id: String,
    pub kind: String,
    pub function_name: String,
    /// JSON-encoded arguments object (serialised string).
    pub function_arguments: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        }
    }
    /// Assistant turn carrying tool calls.
    pub fn assistant_with_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallPayload>,
    ) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
            tool_calls: Some(tool_calls),
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        }
    }
    /// A `role: "tool"` follow-up carrying the result of a prior tool call.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        }
    }
}

/// Literal the tools structural guard requires in a tools render: the opening
/// tag the arch's response parser (`laiath-api::tool_support::parser_for_arch`)
/// keys on. minicpm5's template has no `<tool_call>` wrapper; it renders and
/// instructs bare `<function name="..">` calls (`MiniCpm5XmlToolCallParser`);
/// gemma4 declares tools as `<|tool>declaration:`; inkling2_loop as
/// `tool_declare<|content_xml|>` (`inkling2_mini_chat_template.jinja:35`), and its
/// template renders structured history tool calls itself (line 97-122).
fn tool_call_marker(arch: &str) -> &'static str {
    match arch {
        "minicpm5" | MINICPM5_DENSE => "<function name=",
        "gemma4" => "<|tool>declaration:",
        "inkling2_loop" => "tool_declare<|content_xml|>",
        // muse-glimmer: its tool block instructs `<atem:function_calls>` calls, the block
        // `RecipientHeaderParser` (laiath-api tool_parser/recipient_header.rs) extracts.
        "muse-glimmer" => "<atem:function_calls>",
        _ => "<tool_call>",
    }
}

/// Extra end-of-generation ids for non-gemma4 archs, derived from the GGUF
/// alone (a GGUF may be served without the HF dir, so `generation_config.json`
/// is not required). Qwen (`arch` starts with "qwen"): `<|endoftext|>` and
/// `<|im_end|>` when in the vocab -- HF Qwen3.x `generation_config.json` lists
/// `eos_token_id=[<|im_end|>, <|endoftext|>]` while the GGUF carries only one
/// as `tokenizer.ggml.eos_token_id`. Any non-gemma4 arch also honours
/// `tokenizer.ggml.eot_token_id`, and the MiniCPM5 family (`minicpm5`,
/// MINICPM5_DENSE) adds `<|im_end|>` (HF `eos_token_id` is `[1, 130073]`, the GGUF carries only
/// 1). The primary eos is excluded; gemma4 -> `<eos>`, `</s>` and `<|tool_response>` (the model
/// emitting it ends the call turn; the harness supplies the result).
fn derive_extra_eos_ids(
    arch: &str,
    eos: u32,
    eot_key: Option<u32>,
    token_to_id: &HashMap<Vec<u8>, u32>,
) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    if arch == "gemma4" {
        // Gemma 4: `<eos>` / `</s>` are decode-time EOS-likes too (the chat
        // closer `<turn|>` is handled in `extra_stop_tokens_inner`). `<|tool_response>`
        // (id 50) is a stop id too: the model emits it after a tool call.
        for name in ["<eos>", "</s>", "<|tool_response>"] {
            if let Some(&id) = token_to_id.get(name.as_bytes()) {
                if id != eos && !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        return out;
    }
    let mut push = |id: u32| {
        if id != eos && !out.contains(&id) {
            out.push(id);
        }
    };
    if arch.starts_with("qwen") {
        for name in ["<|endoftext|>", "<|im_end|>"] {
            if let Some(&id) = token_to_id.get(name.as_bytes()) {
                push(id);
            }
        }
    }
    if matches!(arch, "minicpm5" | MINICPM5_DENSE) {
        // HF generation_config ends chat turns on `<|im_end|>` (130073) as well
        // as the GGUF eos (1): stop set {1, 130073}.
        if let Some(&id) = token_to_id.get("<|im_end|>".as_bytes()) {
            push(id);
        }
    }
    if let Some(id) = eot_key {
        push(id);
    }
    out
}

/// HF o200k pre-tokenizer regex (Inkling-2 `tokenizer.json` `Split`, Isolated):
/// word alt 1 `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?`,
/// word alt 2 `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:...)?`,
/// then `\p{N}{1,3}`, ` ?[^\s\p{L}\p{N}]+[\r\n/]*`, `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`.
fn pretokenize_o200k(text: &str) -> Vec<String> {
    fn is_title(c: char) -> bool {
        matches!(c as u32, 0x1C5 | 0x1C8 | 0x1CB | 0x1F2 | 0x1F88..=0x1F8F | 0x1F98..=0x1F9F | 0x1FA8..=0x1FAF | 0x1FBC | 0x1FCC | 0x1FFC)
    }
    fn is_l(c: char) -> bool {
        (c.is_alphabetic() || is_title(c)) && !c.is_numeric() && !crate::unicode_mark::is_mark(c)
    }
    fn is_lmo(c: char) -> bool {
        is_l(c) && !c.is_uppercase() && !c.is_lowercase() && !is_title(c)
    }
    fn up(c: char) -> bool {
        crate::unicode_mark::is_mark(c) || c.is_uppercase() || is_title(c) || is_lmo(c)
    }
    fn low(c: char) -> bool {
        crate::unicode_mark::is_mark(c) || (is_l(c) && c.is_lowercase()) || is_lmo(c)
    }
    // Optional lead `[^\r\n\p{L}\p{N}]` is tried before the empty lead.
    fn lead_ok(c: char) -> bool {
        c != '\r' && c != '\n' && !is_l(c) && !c.is_numeric()
    }
    fn contraction(ch: &[char], i: usize) -> usize {
        let rest = &ch[i..];
        if rest.first() != Some(&'\'') {
            return i;
        }
        for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let sc: Vec<char> = suf.chars().collect();
            if rest.len() > sc.len() && rest[1..=sc.len()].iter().zip(&sc).all(|(a, b)| a.eq_ignore_ascii_case(b)) {
                return i + 1 + sc.len();
            }
        }
        i
    }
    // alt1 (`U* L+`) when `alt1`, alt2 (`U+ L*`) otherwise; starts after the lead.
    fn run(ch: &[char], p: usize, alt1: bool) -> Option<usize> {
        let n = ch.len();
        let mut max_u = 0usize;
        while p + max_u < n && up(ch[p + max_u]) {
            max_u += 1;
        }
        if alt1 {
            for k in (0..=max_u).rev() {
                let q = p + k;
                if q < n && low(ch[q]) {
                    let mut e = q + 1;
                    while e < n && low(ch[e]) {
                        e += 1;
                    }
                    return Some(contraction(ch, e));
                }
            }
            None
        } else {
            if max_u == 0 {
                return None;
            }
            let mut e = p + max_u;
            while e < n && low(ch[e]) {
                e += 1;
            }
            Some(contraction(ch, e))
        }
    }
    fn word(ch: &[char], i: usize, alt1: bool) -> Option<usize> {
        if lead_ok(ch[i]) && i + 1 < ch.len() {
            if let Some(e) = run(ch, i + 1, alt1) {
                return Some(e);
            }
        }
        run(ch, i, alt1)
    }
    let ch: Vec<char> = text.chars().collect();
    let n = ch.len();
    let mut words = Vec::new();
    let mut i = 0usize;
    while i < n {
        let punct_start = if ch[i] == ' ' { i + 1 } else { i };
        let is_punct = |c: char| !c.is_whitespace() && !is_l(c) && !c.is_numeric();
        let end = if let Some(e) = word(&ch, i, true).or_else(|| word(&ch, i, false)) {
            e
        } else if ch[i].is_numeric() {
            let mut e = i + 1;
            while e < n && e < i + 3 && ch[e].is_numeric() {
                e += 1;
            }
            e
        } else if punct_start < n && is_punct(ch[punct_start]) {
            let mut e = punct_start;
            while e < n && is_punct(ch[e]) {
                e += 1;
            }
            while e < n && matches!(ch[e], '\r' | '\n' | '/') {
                e += 1;
            }
            e
        } else if ch[i].is_whitespace() {
            let mut e = i;
            while e < n && ch[e].is_whitespace() {
                e += 1;
            }
            if let Some(last_nl) = (i..e).rev().find(|&k| ch[k] == '\r' || ch[k] == '\n') {
                last_nl + 1
            } else if e == n || e == i + 1 {
                e
            } else {
                e.saturating_sub(1)
            }
        } else {
            i + 1
        };
        words.push(ch[i..end].iter().collect());
        i = end;
    }
    words
}

/// Special-token trie from the GGUF `tokenizer.ggml.token_type` array
/// (CONTROL=3 / USER_DEFINED=4). Without `token_type`, falls back to a fixed
/// list restricted to tokens present in the vocab (so a vocab lacking them,
/// e.g. gemma4, gets an empty trie).
fn build_special_trie(
    token_types: Option<&[u32]>,
    token_strings: &[Vec<u8>],
    token_to_id: &HashMap<Vec<u8>, u32>,
) -> SpecialTrie {
    const TOKEN_TYPE_CONTROL: u32 = 3;
    const TOKEN_TYPE_USER_DEFINED: u32 = 4;
    let mut special_trie = SpecialTrie::new();
    match token_types {
        Some(token_types) => {
            for (i, &ty) in token_types.iter().enumerate() {
                if ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED {
                    if let Some(tok) = token_strings.get(i) {
                        special_trie.insert(tok, i as u32);
                    }
                }
            }
            // HF marks the vocabulary's `<eos>` as a special added token even where
            // the GGUF types it NORMAL (gemma4: id 1 NORMAL, `eos_token_id` = 106).
            if let Some(&id) = token_to_id.get(b"<eos>".as_slice()) {
                special_trie.insert(b"<eos>", id);
            }
        }
        None => {
            eprintln!(
                "[tokenizer] warning: 'tokenizer.ggml.token_type' missing from GGUF; \
                 falling back to hardcoded special-token list"
            );
            const FALLBACK_SPECIALS: &[&str] = &[
                "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                "<think>", "</think>", "<|im_start|>", "<|im_end|>",
            ];
            for sp in FALLBACK_SPECIALS {
                if let Some(&id) = token_to_id.get(sp.as_bytes()) {
                    special_trie.insert(sp.as_bytes(), id);
                }
            }
        }
    }
    special_trie
}

/// The call `from_gguf` makes for every arch (no arch condition).
fn special_trie_from_gguf(
    gguf: &GgufFile,
    token_strings: &[Vec<u8>],
    token_to_id: &HashMap<Vec<u8>, u32>,
) -> SpecialTrie {
    let token_types = gguf.metadata.get("tokenizer.ggml.token_type").and_then(|v| v.as_u32_array());
    build_special_trie(token_types.as_deref(), token_strings, token_to_id)
}

impl Tokenizer {
    /// Load tokenizer from GGUF metadata.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, anyhow::Error> {
        // Read tokens array
        let tokens_val = gguf.metadata.get("tokenizer.ggml.tokens")
            .ok_or_else(|| anyhow::anyhow!("missing tokenizer.ggml.tokens"))?;
        let token_strings: Vec<&[u8]> = match tokens_val {
            GgufValue::Array(arr) => {
                arr.iter().map(|v| match v {
                    GgufValue::String(s) => s.as_bytes(),
                    _ => b"",
                }).collect()
            }
            _ => return Err(anyhow::anyhow!("tokens is not an array")),
        };

        let vocab_size = token_strings.len();

        // Build token -> id map
        let mut token_to_id = HashMap::with_capacity(vocab_size);
        let mut id_to_token = Vec::with_capacity(vocab_size);
        for (i, &tok) in token_strings.iter().enumerate() {
            token_to_id.insert(tok.to_vec(), i as u32);
            id_to_token.push(tok.to_vec());
        }

        // Read merges
        let merges_val = gguf.metadata.get("tokenizer.ggml.merges")
            .ok_or_else(|| anyhow::anyhow!("missing tokenizer.ggml.merges"))?;
        let merge_strings: Vec<&str> = match merges_val {
            GgufValue::Array(arr) => {
                arr.iter().filter_map(|v| match v {
                    GgufValue::String(s) => Some(s.as_str()),
                    _ => None,
                }).collect()
            }
            _ => return Err(anyhow::anyhow!("merges is not an array")),
        };

        let mut merges = HashMap::with_capacity(merge_strings.len());
        for (priority, merge_str) in merge_strings.iter().enumerate() {
            // Format: "token1 token2" (space-separated)
            if let Some((a, b)) = merge_str.split_once(' ') {
                merges.insert((a.as_bytes().to_vec(), b.as_bytes().to_vec()), priority);
            }
        }

        let eos_token_id = gguf.get_u32("tokenizer.ggml.eos_token_id").unwrap_or(248044);
        let bos_token_id = gguf.get_u32("tokenizer.ggml.bos_token_id").ok();
        let pad_token_id = gguf.get_u32("tokenizer.ggml.padding_token_id").ok();

        let arch = gguf.get_str("general.architecture").unwrap_or("unknown");
        let pre = gguf.get_str("tokenizer.ggml.pre").ok();
        let family = crate::arches::family_key(arch, pre);
        let extra_eos_ids = derive_extra_eos_ids(
            family,
            eos_token_id,
            gguf.get_u32("tokenizer.ggml.eot_token_id").ok(),
            &token_to_id,
        );

        // Special-token trie for every arch (HF pre-splits on the model's
        // CONTROL/USER_DEFINED set, leftmost-longest, before BPE on the gaps).
        let special_trie = special_trie_from_gguf(gguf, &id_to_token, &token_to_id);
        // HF Qwen3.5/3.6/3.8 use `[\p{L}\p{M}]+`; MiniCPM-V-4.7's GGUF carries the same
        // pre-type `qwen35` but its HF pretokenizer is the older `\p{L}+`. Its GGUF
        // (unlike the Qwen3.5-family ones) defines `tokenizer.ggml.unknown_token_id`.
        let letter_run_includes_marks = gguf.get_str("tokenizer.ggml.pre").map(|p| p == "qwen35" || p == "qwen4").unwrap_or(false)
            && gguf.get_u32("tokenizer.ggml.unknown_token_id").is_err();
        // MiniCPM5 (pre-type `minicpm5`; HF `Split \p{N}{1,3}` ahead of the
        // letter-run regex): digit runs split in groups of 1-3.
        let digit_groups = pre == Some("minicpm5");
        // Inkling-2 (pre-type `inkling2`): the HF o200k split regex (own scanner).
        let o200k = pre == Some("inkling2");

        let (chat_template_hash, tools_unsupported) =
            compute_template_fingerprint_and_gate(gguf, family);

        // The template the server renders: the GGUF-embedded one, unless a corrected
        // template replaces that exact embed (`arches::served_template_override`, V24).
        let served_template = gguf.get_str("tokenizer.chat_template").ok().map(|embedded| {
            match chat_template_hash.as_ref().and_then(|h| crate::arches::served_template_override(family, h)) {
                Some(corrected) => {
                    eprintln!("[tokenizer] {family}: rendering the corrected chat template in place of the GGUF-embedded one");
                    corrected
                }
                None => embedded,
            }
        });
        let tool_args_use_string = served_template
            .map(crate::jinja_render::template_tool_args_use_string)
            .unwrap_or(false);
        let jinja_env = match served_template {
            Some(template_src) => match crate::jinja_render::build_environment(template_src) {
                Ok(mut env) => {
                    let text = |id: Option<u32>| {
                        id.and_then(|i| id_to_token.get(i as usize))
                            .map(|t| String::from_utf8_lossy(t).into_owned())
                    };
                    crate::jinja_render::add_special_token_globals(
                        &mut env,
                        text(bos_token_id),
                        text(gguf.get_u32("tokenizer.ggml.eos_token_id").ok()),
                    );
                    Some(env)
                }
                Err(e) => {
                    eprintln!(
                        "[tokenizer] warning: minijinja environment build failed (no chat \
                         template renderer available for this model -- #1402 retired the \
                         hand-rolled fallback): {e}"
                    );
                    None
                }
            },
            None => None,
        };

        eprintln!(
            "[tokenizer] Loaded: vocab={vocab_size}, merges={}, eos={eos_token_id}, \
             chat_template_hash={}, tools_unsupported={}",
            merges.len(),
            match &chat_template_hash {
                Some(h) => crypto::hex(h),
                None => "none".to_string(),
            },
            match &tools_unsupported {
                Some(ToolsUnsupportedReason::TokenizerTemplateMissing) => "template_missing",
                Some(ToolsUnsupportedReason::GgufTemplateHashMismatch { .. }) => "hash_mismatch",
                None => "supported",
            },
        );

        let reuse_fp = compute_reuse_fp(&id_to_token, &merges, &chat_template_hash);
        Ok(Self {
            reuse_fp,
            token_to_id, id_to_token, merges,
            eos_token_id, bos_token_id, pad_token_id,
            chat_template_hash,
            tools_unsupported,
            arch: arch.to_string(),
            family: family.to_string(),
            extra_eos_ids,
            jinja_env,
            tool_args_use_string,
            special_trie,
            letter_run_includes_marks,
            digit_groups,
            o200k,
        })
    }

    /// Encode text to token IDs.
    ///
    /// HF parity: the model's special-token set (derived from GGUF
    /// `tokenizer.ggml.token_type` at load time) is pre-split out of `text`
    /// leftmost-longest, each match mapping directly to its reserved single
    /// id; only the gaps between matches run BPE (`encode_bpe`). If the
    /// special set is empty (test/stub tokenizers, or a GGUF without CONTROL/USER_DEFINED tokens), this is
    /// exactly `encode_bpe`.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_core(text, None)
    }

    /// `encode` that also records a checkpoint per word / special token
    /// (one code path with `encode`; ids are identical).
    pub fn encode_with_checkpoints(&self, text: &str) -> (Vec<u32>, Vec<EncodeCheckpoint>) {
        let mut cps = Vec::new();
        let ids = self.encode_core(text, Some(&mut cps));
        (ids, cps)
    }

    /// Longest special-token byte length (0 when the special set is empty).
    pub fn max_special_len(&self) -> usize {
        self.special_trie.max_len
    }

    fn encode_core(&self, text: &str, mut rec: Option<&mut Vec<EncodeCheckpoint>>) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        if self.special_trie.is_empty() {
            self.encode_bpe_into(text, &mut out, 0, rec);
            return out;
        }
        if text.is_empty() {
            return out;
        }

        let bytes = text.as_bytes();
        let mut gap_start = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            match self.special_trie.longest_match_at(bytes, pos) {
                Some((end, id)) => {
                    if pos > gap_start {
                        self.encode_bpe_into(&text[gap_start..pos], &mut out, gap_start, rec.as_deref_mut());
                    }
                    out.push(id);
                    if let Some(r) = rec.as_deref_mut() {
                        r.push(EncodeCheckpoint {
                            byte_off: end as u32,
                            tok_idx: out.len() as u32,
                            t: end as u32,
                        });
                    }
                    pos = end;
                    gap_start = end;
                }
                None => {
                    pos += 1;
                }
            }
        }
        if gap_start < bytes.len() {
            self.encode_bpe_into(&text[gap_start..], &mut out, gap_start, rec);
        }
        out
    }

    /// Raw BPE encode appending to `all_ids`; when `rec` is set, records one
    /// checkpoint per word with offsets shifted by `base` (the gap's byte
    /// offset in the whole text). `tok_idx` is `all_ids.len()` (whole-text).
    fn encode_bpe_into(
        &self,
        text: &str,
        all_ids: &mut Vec<u32>,
        base: usize,
        mut rec: Option<&mut Vec<EncodeCheckpoint>>,
    ) {
        if text.is_empty() {
            return;
        }

        // Gemma 4 (and other SentencePiece-derived GGUFs) store vocab as
        // raw UTF-8 with `▁` (U+2581) marking word starts, NOT the GPT-2
        // byte-to-unicode mapping. Use a different pre-tokenization /
        // merge path for those archs.
        if self.arch == "gemma4" {
            all_ids.extend(self.encode_sentencepiece(text));
            return;
        }

        let b2u = byte_to_unicode();

        // Split text into words using GPT-2/Qwen regex-like splitting
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let words = self.pretokenize_inner(text, rec.is_some().then_some(&mut spans));

        for (wi, word) in words.iter().enumerate() {
            // Convert word bytes to unicode token characters
            let unicode_chars: Vec<Vec<u8>> = word.bytes()
                .map(|b| {
                    let ch = b2u[&b];
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    s.as_bytes().to_vec()
                })
                .collect();

            // Apply BPE merges
            let merged = self.bpe_merge(unicode_chars);

            // Look up each merged token
            for tok in &merged {
                if let Some(&id) = self.token_to_id.get(tok) {
                    all_ids.push(id);
                }
            }

            if let Some(r) = rec.as_deref_mut() {
                let (end, t) = spans[wi];
                r.push(EncodeCheckpoint {
                    byte_off: (base + end) as u32,
                    tok_idx: all_ids.len() as u32,
                    t: (base + t) as u32,
                });
            }
        }
    }

    /// Reuse a prefix of a previous encode of `prev_text` (ids + checkpoints)
    /// for `new_text`. LCP = byte memcmp. Cut = last checkpoint with
    /// `t + max_special_len <= LCP`. Gemma4, empty prev, no usable or a
    /// malformed checkpoint list -> full encode, `reused_tokens = 0`.
    pub fn encode_incremental(
        &self,
        prev_text: &str,
        prev_ids: &[u32],
        prev_cps: &[EncodeCheckpoint],
        new_text: &str,
    ) -> IncrementalEncode {
        self.encode_incremental_impl(prev_text, prev_ids, prev_cps, new_text, &|cp, lcp, msl| {
            cp.t as usize + msl <= lcp
        })
    }

    /// Test-only mutation control: cut at `byte_off`, ignoring `t` and the margin.
    #[cfg(test)]
    fn encode_incremental_unsafe(
        &self,
        prev_text: &str,
        prev_ids: &[u32],
        prev_cps: &[EncodeCheckpoint],
        new_text: &str,
    ) -> IncrementalEncode {
        self.encode_incremental_impl(prev_text, prev_ids, prev_cps, new_text, &|cp, lcp, _msl| {
            cp.byte_off as usize <= lcp
        })
    }

    fn encode_incremental_impl(
        &self,
        prev_text: &str,
        prev_ids: &[u32],
        prev_cps: &[EncodeCheckpoint],
        new_text: &str,
        usable: &dyn Fn(&EncodeCheckpoint, usize, usize) -> bool,
    ) -> IncrementalEncode {
        let full = || {
            let (ids, checkpoints) = self.encode_with_checkpoints(new_text);
            IncrementalEncode { ids, checkpoints, reused_tokens: 0 }
        };
        if self.arch == "gemma4" || prev_text.is_empty() || prev_cps.is_empty() {
            return full();
        }
        // Validate the checkpoint list; any inconsistency -> full encode.
        let mut last_off = 0u32;
        let mut last_tok = 0u32;
        for cp in prev_cps {
            if cp.byte_off <= last_off
                || cp.byte_off as usize > prev_text.len()
                || cp.tok_idx < last_tok
                || cp.tok_idx as usize > prev_ids.len()
                || cp.t < cp.byte_off
            {
                return full();
            }
            last_off = cp.byte_off;
            last_tok = cp.tok_idx;
        }

        let lcp = prev_text
            .as_bytes()
            .iter()
            .zip(new_text.as_bytes())
            .take_while(|(a, b)| a == b)
            .count();
        let msl = self.max_special_len();
        let cut = prev_cps.iter().rev().find(|cp| {
            usable(cp, lcp, msl)
                && cp.byte_off as usize <= lcp
                && new_text.is_char_boundary(cp.byte_off as usize)
        });
        let Some(cut) = cut else { return full() };
        let (byte_off, tok_idx) = (cut.byte_off as usize, cut.tok_idx as usize);

        // Kept checkpoints must themselves be safe in the new text (t is not
        // monotone), else a later reuse could cut at a stale one.
        let keep = prev_cps
            .iter()
            .take_while(|cp| cp.byte_off <= cut.byte_off)
            .filter(|cp| usable(cp, lcp, msl));
        let mut checkpoints: Vec<EncodeCheckpoint> = keep.copied().collect();
        let mut ids = prev_ids[..tok_idx].to_vec();
        let (tail_ids, tail_cps) = self.encode_with_checkpoints(&new_text[byte_off..]);
        ids.extend(tail_ids);
        checkpoints.extend(tail_cps.into_iter().map(|c| EncodeCheckpoint {
            byte_off: c.byte_off + byte_off as u32,
            tok_idx: c.tok_idx + tok_idx as u32,
            t: c.t + byte_off as u32,
        }));
        IncrementalEncode { ids, checkpoints, reused_tokens: tok_idx as u32 }
    }

    /// SentencePiece-style encoding for Gemma 4. Vocabulary tokens are
    /// stored as raw UTF-8 bytes; the word-start marker is `▁`
    /// (U+2581 = b"\xe2\x96\x81"). Each space at a word boundary becomes
    /// a `▁`; existing `▁` characters in the input are preserved as-is.
    /// We don't apply the Qwen GPT-2 byte→unicode map because the
    /// vocabulary's merges are keyed on raw UTF-8.
    ///
    /// Pretokenization rule (matches HF Gemma 4 `apply_chat_template`):
    ///   * Replace each ASCII space `' '` with `▁`.
    ///   * Keep `\n`, `\t`, and other whitespace as their literal byte —
    ///     they appear in the vocab directly (e.g. id 107 = b"\n").
    ///   * Initial-character `▁` is added ONLY when `add_space_prefix=1`
    ///     in the GGUF; for Gemma 4 26B-A4B-it that flag is 0, so no
    ///     synthetic leading `▁` is prepended.
    ///
    /// BPE merge then runs on the per-word byte sequence using the
    /// existing merge map (whose keys are already raw UTF-8 byte pairs).
    fn encode_sentencepiece(&self, text: &str) -> Vec<u32> {
        const SP_MARK: &[u8] = b"\xe2\x96\x81"; // U+2581
        // Build the SentencePiece-mapped byte stream: spaces → ▁,
        // everything else copied verbatim.
        let mut sp_bytes: Vec<u8> = Vec::with_capacity(text.len());
        for &b in text.as_bytes() {
            if b == b' ' {
                sp_bytes.extend_from_slice(SP_MARK);
            } else {
                sp_bytes.push(b);
            }
        }

        // Decompose into per-character byte vectors AND segment at word
        // boundaries (`▁`). SentencePiece BPE operates on full UTF-8
        // codepoints, not single bytes — splitting on bytes inside a
        // multi-byte char would invent merge candidates that don't exist in
        // the vocab. Walk the byte stream and emit each codepoint as its own
        // atom, breaking into a new SEGMENT at every `▁` (word-start marker).
        //
        // PERF (root fix): `bpe_merge` is O(seg_len^2) (rescan + clone every
        // merge). Without segmentation the whole prompt is ONE segment, so a
        // 100K-char input is O(100K^2) ≈ minutes (the "32K hang"). SentencePiece
        // merges never cross a `▁` boundary (every word starts a fresh merge
        // domain), so running `bpe_merge` PER WORD is byte-identical to merging
        // the whole stream — but bounds seg_len to a word, making encode ~linear
        // in input length (mirrors the Qwen GPT-2 path's per-word `pretokenize`).
        // Boundary rule (correctness-critical): break into a new segment at a
        // `▁` that FOLLOWS a non-`▁` atom — i.e. a true new-word start. Do NOT
        // break between consecutive `▁`: runs of `▁` (multi-space indentation)
        // have their OWN merges in the Gemma 4 vocab (e.g. `▁▁▁▁ ▁` → longer
        // all-`▁` tokens; 466 such whitespace-run merges exist), so a run of
        // spaces must stay in ONE segment to reproduce them. Breaking only at
        // non-`▁`→`▁` transitions keeps each word (and each leading space-run)
        // in its own bounded segment while preserving every merge the
        // whole-stream path would apply (SentencePiece merges never cross a
        // word's leading `▁` onto the PRIOR word's trailing content).
        let is_sp = |a: &[u8]| a == SP_MARK;
        let mut segments: Vec<Vec<Vec<u8>>> = Vec::new();
        let mut cur: Vec<Vec<u8>> = Vec::new();
        let mut prev_was_sp = false;
        let mut i = 0usize;
        while i < sp_bytes.len() {
            let b = sp_bytes[i];
            let len = if b < 0xC0      { 1 }  // ASCII or stray continuation: emit alone
                      else if b < 0xE0 { 2 }
                      else if b < 0xF0 { 3 }
                      else             { 4 };
            let end = (i + len).min(sp_bytes.len());
            let atom = sp_bytes[i..end].to_vec();
            let atom_is_sp = is_sp(&atom);
            // New word starts at the FIRST `▁` after a non-`▁` atom.
            if atom_is_sp && !prev_was_sp && !cur.is_empty() {
                segments.push(std::mem::take(&mut cur));
            }
            prev_was_sp = atom_is_sp;
            cur.push(atom);
            i = end;
        }
        if !cur.is_empty() {
            segments.push(cur);
        }

        // Greedy merge per segment, then look up each merged piece; fall back
        // to per-byte tokens for anything not in vocab (mirrors llama.cpp's
        // UNK fallback). Output order = concatenation of per-segment results.
        let mut out = Vec::with_capacity(sp_bytes.len());
        for atoms in segments {
            let merged = self.bpe_merge(atoms);
            for tok in &merged {
                if let Some(&id) = self.token_to_id.get(tok) {
                    out.push(id);
                } else {
                    // Fallback: emit each byte as its own token. The Gemma 4
                    // vocab has byte tokens for 0x00..=0xFF as the last 256
                    // entries (standard SentencePiece byte fallback).
                    for &b in tok {
                        if let Some(&id) = self.token_to_id.get(&[b][..]) {
                            out.push(id);
                        }
                    }
                }
            }
        }
        out
    }

    /// TEST-ONLY reference: the pre-optimization whole-stream SentencePiece
    /// encode (NO segmentation — one O(n^2) `bpe_merge` over the entire atom
    /// stream). Kept solely so a test can assert the fast segmented
    /// `encode_sentencepiece` is BYTE-IDENTICAL to the unsegmented reference.
    #[cfg(test)]
    fn encode_sentencepiece_wholestream(&self, text: &str) -> Vec<u32> {
        const SP_MARK: &[u8] = b"\xe2\x96\x81";
        let mut sp_bytes: Vec<u8> = Vec::with_capacity(text.len());
        for &b in text.as_bytes() {
            if b == b' ' { sp_bytes.extend_from_slice(SP_MARK); } else { sp_bytes.push(b); }
        }
        let mut atoms: Vec<Vec<u8>> = Vec::with_capacity(sp_bytes.len());
        let mut i = 0usize;
        while i < sp_bytes.len() {
            let b = sp_bytes[i];
            let len = if b < 0xC0 {1} else if b < 0xE0 {2} else if b < 0xF0 {3} else {4};
            let end = (i + len).min(sp_bytes.len());
            atoms.push(sp_bytes[i..end].to_vec());
            i = end;
        }
        let merged = self.bpe_merge(atoms);
        let mut out = Vec::with_capacity(merged.len());
        for tok in &merged {
            if let Some(&id) = self.token_to_id.get(tok) {
                out.push(id);
            } else {
                for &b in tok {
                    if let Some(&id) = self.token_to_id.get(&[b][..]) { out.push(id); }
                }
            }
        }
        out
    }

    /// Decode token IDs to text.
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Decode token IDs to raw bytes (no UTF-8-lossy pass).
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        // Gemma 4 (and other SentencePiece-derived archs): tokens are
        // raw UTF-8 with `▁` (U+2581) representing word-start space.
        // No GPT-2 byte→unicode mapping in play. Substitute `▁` → ASCII
        // space and emit everything else verbatim.
        if self.arch == "gemma4" {
            const SP_MARK: &[u8] = b"\xe2\x96\x81";
            let mut bytes = Vec::new();
            for &id in ids {
                if let Some(tok) = self.id_to_token.get(id as usize) {
                    // Walk the token bytes; replace any embedded ▁ with
                    // a single ASCII space.
                    let mut i = 0usize;
                    while i < tok.len() {
                        if tok.len() - i >= 3 && &tok[i..i + 3] == SP_MARK {
                            bytes.push(b' ');
                            i += 3;
                        } else {
                            bytes.push(tok[i]);
                            i += 1;
                        }
                    }
                }
            }
            return bytes;
        }

        let u2b = unicode_to_byte();
        let mut bytes = Vec::new();

        for &id in ids {
            if (id as usize) < self.id_to_token.len() {
                let tok = &self.id_to_token[id as usize];
                let tok_str = String::from_utf8_lossy(tok);
                for ch in tok_str.chars() {
                    if let Some(&b) = u2b.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }

        bytes
    }

    /// Pre-tokenize: split text into chunks for BPE, following the
    /// canonical GPT-2/Qwen2 pre-tokenizer regex (hand-rolled scanner, no
    /// regex dependency). Matches greedily left-to-right; the first
    /// alternative below that matches at the cursor wins:
    ///
    /// 1. Contractions (case-insensitive): `'s 't 're 've 'm 'll 'd`.
    /// 2. `[^\r\n\p{L}\p{N}]?\p{L}+` — optional non-letter/digit/newline
    ///    lead char, then one or more letters. For pre-type `qwen35` the run is
    ///    `[\p{L}\p{M}]+` (`letter_run_includes_marks`).
    /// 3. `\p{N}` — exactly one digit.
    /// 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*` — optional leading space, then one or
    ///    more non-whitespace/letter/digit chars, then trailing newlines.
    /// 5. `\s*[\r\n]` — whitespace run ending at (and including) a newline.
    /// 6. `\s+(?!\S)` — a whitespace run that reaches end-of-text; if a
    ///    non-whitespace char follows, the last whitespace char is left
    ///    unconsumed (it becomes the leading char of the next chunk).
    /// 7. `\s+` — any remaining whitespace run.
    #[cfg(test)]
    fn pretokenize(&self, text: &str) -> Vec<String> {
        self.pretokenize_inner(text, None)
    }

    /// Single pretokenizer body. When `spans` is set, appends per word
    /// `(end_byte, t_byte)`: the word end and the exclusive bound of bytes
    /// read to decide it (reads past end-of-text count as `text.len() + 1`).
    fn pretokenize_inner(&self, text: &str, mut spans: Option<&mut Vec<(usize, usize)>>) -> Vec<String> {
        if self.o200k {
            let words = pretokenize_o200k(text);
            if let Some(sp) = spans.as_deref_mut() {
                let mut e = 0usize;
                for w in &words {
                    e += w.len();
                    sp.push((e, (e + 1).min(text.len() + 1)));
                }
            }
            return words;
        }
        if !self.digit_groups {
            return self.pretokenize_core(text, spans);
        }
        // MiniCPM5: `Split \p{N}{1,3} Isolated` first; the remaining gaps run
        // the letter-run regex independently (a gap's end counts as end-of-text).
        let mut words = Vec::new();
        let total = text.len();
        let mut b = 0usize;
        let mut rest = text;
        while !rest.is_empty() {
            let first = rest.chars().next().unwrap();
            if first.is_numeric() {
                let mut len = 0usize;
                for (cnt, c) in rest.chars().enumerate() {
                    if cnt == 3 || !c.is_numeric() {
                        break;
                    }
                    len += c.len_utf8();
                }
                words.push(rest[..len].to_string());
                if let Some(sp) = spans.as_deref_mut() {
                    let end = b + len;
                    let t = match rest[len..].chars().next() {
                        Some(c) => end + c.len_utf8(),
                        None => total + 1,
                    };
                    sp.push((end, t));
                }
                b += len;
                rest = &rest[len..];
            } else {
                let len = rest.find(|c: char| c.is_numeric()).unwrap_or(rest.len());
                let mut local: Option<Vec<(usize, usize)>> = spans.is_some().then(Vec::new);
                words.extend(self.pretokenize_core(&rest[..len], local.as_mut()));
                if let (Some(sp), Some(l)) = (spans.as_deref_mut(), local) {
                    for (e, t) in l {
                        sp.push((b + e, b + t));
                    }
                }
                b += len;
                rest = &rest[len..];
            }
        }
        words
    }

    /// The letter-run pretokenizer body (see `pretokenize_inner`).
    fn pretokenize_core(&self, text: &str, mut spans: Option<&mut Vec<(usize, usize)>>) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut words = Vec::new();
        let mut i = 0usize;

        // char index -> byte offset (index n+... -> len+1), only when recording.
        let offs: Vec<usize> = if spans.is_some() {
            let mut v = Vec::with_capacity(n + 1);
            let mut b = 0usize;
            for c in &chars {
                v.push(b);
                b += c.len_utf8();
            }
            v.push(b);
            v
        } else {
            Vec::new()
        };
        let flush = |spans: &mut Option<&mut Vec<(usize, usize)>>, s: usize, e: usize| {
            if let Some(sp) = spans.as_deref_mut() {
                // Exclusive char bound of reads: the char after the word, a
                // contraction's suffix probe, and a whole whitespace run.
                let mut b = e + 1;
                if chars[s] == '\'' {
                    b = b.max(s + 3);
                }
                if chars[s].is_whitespace() {
                    let mut j = s;
                    while j < n && chars[j].is_whitespace() {
                        j += 1;
                    }
                    b = b.max(j + 1);
                }
                let t = if b > n { offs[n] + 1 } else { offs[b] };
                sp.push((offs[e], t));
            }
        };
        let mut prev_start = 0usize;

        while i < n {
            if i > prev_start {
                flush(&mut spans, prev_start, i);
            }
            prev_start = i;
            let start = i;

            // 1. Contractions: 's 't 're 've 'm 'll 'd (case-insensitive).
            if chars[i] == '\'' {
                let rest = &chars[i + 1..];
                let matched_len = ["s", "t", "re", "ve", "m", "ll", "d"]
                    .iter()
                    .find_map(|suffix| {
                        let suffix_chars: Vec<char> = suffix.chars().collect();
                        if rest.len() >= suffix_chars.len()
                            && rest[..suffix_chars.len()]
                                .iter()
                                .zip(suffix_chars.iter())
                                .all(|(a, b)| a.eq_ignore_ascii_case(b))
                        {
                            Some(suffix_chars.len())
                        } else {
                            None
                        }
                    });
                if let Some(len) = matched_len {
                    i += 1 + len;
                    words.push(chars[start..i].iter().collect());
                    continue;
                }
            }

            // 2. [^\r\n\p{L}\p{N}]? \p{L}+
            {
                let mut j = i;
                let is_letter = |c: char| {
                    c.is_alphabetic() || (self.letter_run_includes_marks && crate::unicode_mark::is_mark(c))
                };
                if j < n && chars[j] != '\r' && chars[j] != '\n' && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                    let lead = j;
                    let after_lead = j + 1;
                    if after_lead < n && is_letter(chars[after_lead]) {
                        j = after_lead;
                        while j < n && is_letter(chars[j]) {
                            j += 1;
                        }
                        words.push(chars[lead..j].iter().collect());
                        i = j;
                        continue;
                    }
                }
                // No lead (or lead without a following run): the run itself
                // starts here (a mark starts a run only when the flag is set).
                if j < n && is_letter(chars[j]) {
                    while j < n && is_letter(chars[j]) {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                    continue;
                }
            }

            // 3. \p{N} — exactly one digit (pre-type `minicpm5`: `\p{N}{1,3}`).
            if chars[i].is_numeric() {
                let mut j = i + 1;
                if self.digit_groups {
                    while j < n && j < i + 3 && chars[j].is_numeric() {
                        j += 1;
                    }
                }
                words.push(chars[i..j].iter().collect());
                i = j;
                continue;
            }

            // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            {
                let mut j = i;
                if j < n && chars[j] == ' ' {
                    j += 1;
                }
                let core_start = j;
                while j < n && !chars[j].is_whitespace() && !chars[j].is_alphabetic() && !chars[j].is_numeric() {
                    j += 1;
                }
                if j > core_start {
                    while j < n && (chars[j] == '\r' || chars[j] == '\n') {
                        j += 1;
                    }
                    words.push(chars[i..j].iter().collect());
                    i = j;
                    continue;
                }
            }

            // 5. \s*[\r\n] — greedy `\s*` that backtracks to end at the LAST
            // `\r`/`\n` in the leading whitespace run (PCRE backtracking
            // semantics: `\s*` may consume newlines too, but gives back
            // chars as needed so the trailing `[\r\n]` still matches).
            {
                let mut j = i;
                let mut last_newline_end = None;
                while j < n && chars[j].is_whitespace() {
                    if chars[j] == '\r' || chars[j] == '\n' {
                        last_newline_end = Some(j + 1);
                    }
                    j += 1;
                }
                if let Some(end) = last_newline_end {
                    words.push(chars[i..end].iter().collect());
                    i = end;
                    continue;
                }
            }

            // 6/7. \s+(?!\S) then plain \s+.
            if chars[i].is_whitespace() {
                let mut j = i;
                while j < n && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < n {
                    // Non-whitespace follows: leave the last whitespace char
                    // unconsumed so it becomes the leading char of the next
                    // chunk (alt 2/4).
                    let end = if j > i + 1 { j - 1 } else { j };
                    if end > i {
                        words.push(chars[i..end].iter().collect());
                        i = end;
                        continue;
                    }
                    // Single whitespace char with non-whitespace after it:
                    // fall through to consume it as a bare \s+ chunk below.
                    words.push(chars[i..j].iter().collect());
                    i = j;
                    continue;
                } else {
                    // Whitespace run reaches end-of-text: keep it whole.
                    words.push(chars[i..j].iter().collect());
                    i = j;
                    continue;
                }
            }

            // Should be unreachable given the alternatives above cover all
            // chars, but guard against infinite loops on any stray input.
            words.push(chars[i..i + 1].iter().collect());
            i += 1;
        }
        if n > 0 {
            flush(&mut spans, prev_start, i);
        }

        words
    }

    /// Look up a token ID by its raw string (for special tokens like `<|im_start|>`).
    pub fn token_id(&self, name: &str) -> Option<u32> {
        self.token_to_id.get(name.as_bytes()).copied()
    }

    /// Whether `id` should terminate generation. Centralizes the
    /// arch-specific multi-EOS knowledge so callers don't have to know
    /// that Gemma 4 has TWO end-of-turn sentinels.
    ///
    /// Single EOS archs (`qwen35moe`): true iff `id == self.eos_token_id`.
    /// Gemma 4: true iff `id == self.eos_token_id` (= 1, `<eos>`) OR
    /// `id == 106` (`<turn|>`). The chat template's natural turn closer
    /// is `<turn|>`, NOT `<eos>` — the model emits `<turn|>` after the
    /// answer to close the model turn. The GGUF metadata names one of
    /// the two as `tokenizer.ggml.eos_token_id`; whichever it picks,
    /// production needs to stop on either.
    pub fn is_stop_token(&self, id: u32) -> bool {
        if id == self.eos_token_id { return true; }
        for &x in &self.extra_stop_tokens_inner() {
            if id == x { return true; }
        }
        false
    }

    /// Extra stop-token IDs beyond `eos_token_id`. Empty for archs with
    /// a single EOS; Gemma 4 returns `<turn|>`, `<eos>` and the other
    /// `extra_eos_ids` such as `<|tool_response>` (whichever isn't already the primary). The runtime scheduler caches this on
    /// the request so per-decode the check is cheap.
    pub fn extra_stop_tokens(&self) -> Vec<u32> {
        self.extra_stop_tokens_inner()
    }

    /// Whether `id` ends generation as an EOS-like token on the non-gemma4
    /// path: the primary `eos_token_id` or one of `extra_eos_ids` (Qwen
    /// `<|endoftext|>` / `<|im_end|>`; gemma4 `<eos>` / `</s>` /
    /// `<|tool_response>`; its `<turn|>` is handled via `extra_stop_tokens`). O(1) in the common case
    /// (<= 2 extras).
    #[inline]
    pub fn is_eos_like(&self, id: u32) -> bool {
        id == self.eos_token_id || self.extra_eos_ids.contains(&id)
    }

    /// `[eos_token_id] + extra_eos_ids` (gemma4: includes `<|tool_response>`),
    /// for `stop_token_ids` style configs.
    pub fn eos_like_ids(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(1 + self.extra_eos_ids.len());
        v.push(self.eos_token_id);
        v.extend_from_slice(&self.extra_eos_ids);
        v
    }

    fn extra_stop_tokens_inner(&self) -> Vec<u32> {
        if self.arch != "gemma4" {
            return self.extra_eos_ids.clone();
        }
        let mut out = Vec::with_capacity(2);
        // Both <turn|> and <eos> stop generation in chat-template usage.
        // We add whichever isn't already the canonical eos_token_id.
        if let Some(turn_close) = self.token_id("<turn|>") {
            if turn_close != self.eos_token_id { out.push(turn_close); }
        }
        if let Some(eos_id) = self.token_id("<eos>") {
            if eos_id != self.eos_token_id && !out.contains(&eos_id) { out.push(eos_id); }
        }
        for &id in &self.extra_eos_ids {
            if id != self.eos_token_id && !out.contains(&id) { out.push(id); }
        }
        out
    }

    /// Apply the model's chat template to a conversation.
    ///
    /// minijinja is now the SOLE renderer (#1402 D3): renders the GGUF's
    /// actual `tokenizer.chat_template` Jinja source via `self.jinja_env`,
    /// then tokenizes the rendered string the specials-aware way. There is
    /// no hand-rolled fallback any more -- see `apply_chat_template_checked`
    /// for the fallible primitive this delegates to.
    ///
    /// This infallible wrapper `.expect()`s on render failure. It exists
    /// only for the many dev-tool/bench/test call sites that predate #1402
    /// and were never wired to handle a `Result` (all sycl-gated, none of
    /// them the production request-serving path). The ONE production
    /// caller (`laiath-engine::state`) calls `apply_chat_template_checked`
    /// /`apply_chat_template_with_tools_checked` directly and turns an `Err`
    /// into a per-request admission rejection instead of a process panic.
    ///
    /// `enable_thinking` is tri-state (#1402 C1/C2): `Some(v)` is an
    /// explicit client/env request forwarded verbatim; `None` means the
    /// caller has NO explicit intent, so the minijinja render OMITS the
    /// `enable_thinking` key entirely (see `jinja_render::render`), letting
    /// the template's own `is undefined`/`is defined` branch decide --
    /// exactly like HF's `apply_chat_template` when the kwarg isn't passed.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Vec<u32> {
        self.apply_chat_template_with_tools(messages, add_generation_prompt, enable_thinking, &[])
    }

    /// Apply the model's chat template with an optional list of tool-schema
    /// JSON strings. Infallible wrapper over
    /// `apply_chat_template_with_tools_checked` -- see that fn's doc and
    /// `apply_chat_template`'s doc for why this `.expect()`s rather than
    /// propagating the error.
    pub fn apply_chat_template_with_tools(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
    ) -> Vec<u32> {
        self.apply_chat_template_with_tools_checked(messages, add_generation_prompt, enable_thinking, tools_json)
            .expect("chat template render failed (see tracing::warn above) -- this call site \
                     predates #1402's fallible API and has no per-request error path; if this \
                     fires in production code, switch that caller to \
                     apply_chat_template_with_tools_checked")
    }

    /// Fallible primitive for `apply_chat_template`. Same contract, but
    /// surfaces a render failure as `Err(String)` instead of `.expect()`ing.
    pub fn apply_chat_template_checked(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<Vec<u32>, String> {
        self.apply_chat_template_with_tools_checked(messages, add_generation_prompt, enable_thinking, &[])
    }

    /// Fallible primitive for `apply_chat_template_with_tools` (#1402 D3):
    /// minijinja is the SOLE renderer, so this is now the whole
    /// implementation of chat-template application -- no hand-rolled
    /// fallback remains. Returns `Err` (with a `tracing::warn`, NOT a
    /// panic/process-crash) when:
    ///   - `self.jinja_env` is `None` (the GGUF's `tokenizer.chat_template`
    ///     failed to compile at load time, or was missing);
    ///   - `jinja_render::render` itself returns `Err` (e.g. the template's
    ///     own `raise_exception(...)` fired, or hit an unsupported Jinja
    ///     construct); or
    ///   - (#1402 D4 runtime structural guard, ADR-1 amendment) `tools_json`
    ///     is non-empty but the rendered prompt doesn't contain the literal
    ///     `<tool_call>` marker `laiath-api::tool_support::extract_tool_calls`
    ///     requires the model to echo back in its response. This REPLACES
    ///     the old byte-exact `blessed_template_hashes` admission gate (which
    ///     is now advisory-only, logged at load time in
    ///     `compute_template_fingerprint_and_gate` but no longer consulted
    ///     here): instead of rejecting on "this template's bytes don't match
    ///     a pinned hash" (which false-positives on any harmless
    ///     whitespace/comment repackaging), this rejects only when the
    ///     ACTUAL rendered tools-prompt is structurally incapable of
    ///     eliciting a parseable tool call -- the real failure mode the hash
    ///     gate was a (brittle) proxy for.
    ///
    /// The caller (production: `laiath-engine::state`) is responsible for
    /// turning this into a per-request rejection.
    pub fn apply_chat_template_with_tools_checked(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
    ) -> Result<Vec<u32>, String> {
        self.render_chat_template_with_tools_checked(messages, add_generation_prompt, enable_thinking, tools_json)
            .map(|r| self.encode(&r))
    }

    /// String half of the chat-template render without tools or encode: the exact
    /// text `apply_chat_template` would encode (the structural guard only applies
    /// to a request that carries tools). Same `Err` + warn behaviour when the
    /// template is unavailable or fails to render.
    pub fn render_chat_template_text(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
    ) -> Result<String, String> {
        self.render_chat_template_with_tools_checked(messages, add_generation_prompt, enable_thinking, &[])
    }

    /// Render half of `apply_chat_template_with_tools_checked`: the rendered
    /// chat-template text plus the same `<tool_call>` structural guard and
    /// error strings. Returns the rendered String (no encode) so the
    /// tokenize-reuse path can LCP/encode it itself.
    pub fn render_chat_template_with_tools_checked(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
    ) -> Result<String, String> {
        self.render_chat_template_inner(messages, add_generation_prompt, enable_thinking, tools_json, &[])
    }

    /// True iff this tokenizer's template is the Qwen4-35B-A3B one (hash gate shared by the
    /// `reasoning_effort` methods below; no other template is affected).
    pub fn is_qwen4_35b_a3b_template(&self) -> bool {
        self.chat_template_hash() == Some(&crate::arches::QWEN4_35B_A3B_TEMPLATE_FINGERPRINT)
    }

    /// `render_chat_template_with_tools_checked` plus `reasoning_effort`: passed to the template
    /// context only when the template is the Qwen4-35B-A3B one or the arch is `inkling2_loop` or
    /// `muse-glimmer` (its template maps the effort to `Reasoning strength: N.`); any other
    /// template renders exactly as without it.
    pub fn render_chat_template_with_tools_effort_checked(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
        reasoning_effort: Option<&str>,
    ) -> Result<String, String> {
        match reasoning_effort {
            Some(e)
                if self.is_qwen4_35b_a3b_template() || self.arch() == "inkling2_loop" || self.arch() == "muse-glimmer" =>
            {
                self.render_chat_template_inner(
                messages,
                add_generation_prompt,
                enable_thinking,
                tools_json,
                &[("reasoning_effort", minijinja::value::Value::from(e))],
                )
            }
            _ => self.render_chat_template_with_tools_checked(messages, add_generation_prompt, enable_thinking, tools_json),
        }
    }

    /// `apply_chat_template_checked` plus `reasoning_effort` (see
    /// `render_chat_template_with_tools_effort_checked`); no tools.
    pub fn apply_chat_template_effort_checked(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        self.render_chat_template_with_tools_effort_checked(
            messages,
            add_generation_prompt,
            enable_thinking,
            &[],
            reasoning_effort,
        )
        .map(|r| self.encode(&r))
    }

    /// The Qwen4 template closes the think block for effort "off" (`<think></think>`), so the
    /// engine must not wait for `</think>`: returns `Some(false)` iff `thinking` is unset, the
    /// effort is "off" and the template is the Qwen4-35B-A3B one; otherwise `thinking` unchanged.
    pub fn effective_thinking_opt(&self, thinking: Option<bool>, reasoning_effort: Option<&str>) -> Option<bool> {
        if thinking.is_none() && reasoning_effort == Some("off") && self.is_qwen4_35b_a3b_template() {
            Some(false)
        } else {
            thinking
        }
    }

    /// Template effort for the render: an explicit `reasoning_effort` wins; else `thinking: false`
    /// on an `inkling2_loop` tokenizer maps to `"none"` (the template's `effort_map` key for 0.0);
    /// else `None` (template default).
    pub fn resolve_template_effort<'a>(&self, thinking: Option<bool>, reasoning_effort: Option<&'a str>) -> Option<&'a str> {
        if reasoning_effort.is_some() {
            reasoning_effort
        } else if self.arch() == "inkling2_loop" && thinking == Some(false) {
            Some("none")
        } else {
            None
        }
    }

    /// False for the Qwen4-35B-A3B template: it opens every render with a system effort block, so
    /// a render of the last turn alone is not a suffix of the full render. True for every other
    /// template and for no template.
    pub fn last_turn_splice_ok(&self) -> bool {
        !self.is_qwen4_35b_a3b_template()
    }

    /// BPE only, specials disallowed (the vendor `tokenize_segment(allow_special=False)`).
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.encode_bpe_into(text, &mut out, 0, None);
        out
    }

    /// Qwen4-35B-A3B template only (plan.md §40): per-segment encode of the vendor segment list
    /// (`qwen4moe_segments`); `rendered` must equal the concatenated segment texts. Scaffold
    /// segments allow specials, data segments do not, and each boundary is a hard BPE boundary.
    /// `no_gen_len` = ids of the segments before the generation prompt.
    pub fn encode_qwen4moe_segments(
        &self,
        rendered: &str,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
        reasoning_effort: Option<&str>,
    ) -> Result<Qwen4SegmentIds, String> {
        if !self.is_qwen4_35b_a3b_template() {
            return Err("not the Qwen4-35B-A3B template".to_string());
        }
        let s = crate::qwen4moe_segments::qwen4moe_segments(
            messages,
            tools_json,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )?;
        let concat: String = s.segs.iter().map(|g| g.text.as_str()).collect();
        if concat != rendered {
            let n = concat
                .as_bytes()
                .iter()
                .zip(rendered.as_bytes())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| concat.len().min(rendered.len()));
            return Err(format!("segment concat mismatch at byte {n}"));
        }
        let mut ids = Vec::new();
        let mut no_gen_len = 0usize;
        for (i, g) in s.segs.iter().enumerate() {
            if i == s.gen_start {
                no_gen_len = ids.len();
            }
            if g.allow_special {
                ids.extend(self.encode(&g.text));
            } else {
                ids.extend(self.encode_plain(&g.text));
            }
        }
        if s.gen_start >= s.segs.len() {
            no_gen_len = ids.len();
        }
        Ok(Qwen4SegmentIds { ids, no_gen_len })
    }

    fn render_chat_template_inner(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        tools_json: &[&str],
        extra: &[(&str, minijinja::value::Value)],
    ) -> Result<String, String> {
        let Some(env) = &self.jinja_env else {
            let msg = format!(
                "chat template unavailable for arch '{}': no compiled minijinja environment \
                 (GGUF tokenizer.chat_template missing or failed to compile at load time)",
                self.arch,
            );
            tracing::warn!(event = "chat_template_render_unavailable", arch = %self.arch, "{msg}");
            return Err(msg);
        };
        if self.arch == "gemma4" {
            // The gemma4 template emits a string `arguments` raw and a non-object nothing, so
            // a non-object JSON value would render a malformed call: reject it per request.
            for m in messages {
                for c in m.tool_calls.iter().flatten() {
                    let is_object = matches!(
                        serde_json::from_str::<serde_json::Value>(&c.function_arguments),
                        Ok(serde_json::Value::Object(_))
                    );
                    if !is_object {
                        let msg = format!(
                            "chat template arguments check failed for arch '{}': tool call '{}' \
                             arguments must be a JSON object",
                            self.arch, c.function_name,
                        );
                        tracing::warn!(event = "chat_template_tool_arguments_rejected", arch = %self.arch, "{msg}");
                        return Err(msg);
                    }
                }
            }
        }
        let bos = if self.arch == "gemma4" { Some("<bos>") } else { None };
        let to_value: fn(&ChatMessage) -> minijinja::value::Value =
            if self.is_qwen4_35b_a3b_template() {
                crate::jinja_render::qwen4moe_message_to_value
            } else {
                crate::jinja_render::message_to_value
            };
        let message_values: Vec<minijinja::value::Value> = messages.iter().map(to_value).collect();
        match crate::jinja_render::render_values_with_bos_extra(
            env,
            message_values,
            tools_json,
            add_generation_prompt,
            enable_thinking,
            bos,
            extra,
        ) {
            Ok(rendered) => {
                let marker = tool_call_marker(&self.family);
                if !tools_json.is_empty() && !rendered.contains(marker) {
                    let msg = format!(
                        "chat template structural guard failed for arch '{}': request carries \
                         {} tool schema(s), but the rendered prompt does not contain the \
                         '{}' marker the response parser requires the model to echo \
                         back -- this template cannot elicit a parseable tool call for this arch",
                        self.arch,
                        tools_json.len(),
                        marker,
                    );
                    tracing::warn!(
                        event = "chat_template_tools_structural_guard_failed",
                        arch = %self.arch,
                        "{msg}"
                    );
                    return Err(msg);
                }
                Ok(rendered)
            }
            Err(e) => {
                let msg = format!("chat template render failed for arch '{}': {e}", self.arch);
                tracing::warn!(event = "chat_template_render_failed", arch = %self.arch, error = %e, "{msg}");
                Err(msg)
            }
        }
    }

    /// ADVISORY ONLY (#1402 D4) -- see `ToolsUnsupportedReason`'s doc
    /// comment. Not consumed by any admission gate; kept for observability.
    pub fn tools_unsupported(&self) -> Option<&ToolsUnsupportedReason> {
        self.tools_unsupported.as_ref()
    }

    /// Whether historical tool-call scalar arguments must be flattened with
    /// the template's `| string` rule (`True`) rather than `| tojson` (`true`).
    pub fn tool_args_use_string(&self) -> bool {
        self.tool_args_use_string
    }

    /// True for minicpm5 and gemma4: the arch's template renders historical assistant tool calls
    /// and reasoning itself (its tool-call form is not the Qwen
    /// `<tool_call>` text `state.rs::build_chat_messages` flattens): history
    /// is then passed as structured `tool_calls`, reasoning kept as sent.
    pub fn renders_native_tool_history(&self) -> bool {
        tool_call_marker(&self.family) != "<tool_call>"
    }

    /// fingerprint (`crypto::FINGERPRINT_ALG`) of the GGUF's `tokenizer.chat_template` string.
    pub fn chat_template_hash(&self) -> Option<&[u8; 32]> {
        self.chat_template_hash.as_ref()
    }

    /// fingerprint over vocab + merges + chat_template_hash, computed once at load.
    /// Tokenize-reuse entries with a different fingerprint are misses.
    pub fn reuse_fingerprint(&self) -> [u8; 32] {
        self.reuse_fp
    }

    /// Raw `general.architecture` string this tokenizer was loaded under.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// Concrete `bool` for the "client left `enable_thinking` unset" boundary,
    /// used only for OUTPUT classification (the reasoning/Content split):
    /// does the generation prompt this template renders WITHOUT the
    /// `enable_thinking` key leave the model inside an open `<think>` block?
    ///
    /// Thinking-capable arches default to the template's own behaviour: a
    /// prompt ending `<think>\n` means the reply starts as reasoning (`true`);
    /// one ending `</think>\n\n` means the template already closed an empty
    /// think block, so the reply is plain content (`false`). This matters for
    /// `qwen35` models whose template default is non-thinking
    /// (the v1.1 0.8B Instant decision model): the arch-only
    /// `arches::thinking_default_when_unset` would route their whole answer
    /// to `reasoning_content`. Anything the probe cannot classify falls back
    /// to the arch default, so Qwen3.x behaviour is unchanged.
    pub fn thinking_default_when_unset(&self) -> bool {
        let arch_default = crate::arches::thinking_default_when_unset(&self.family);
        if !arch_default {
            return false;
        }
        let Some(env) = &self.jinja_env else { return arch_default };
        let probe = [ChatMessage::user("hi")];
        match crate::jinja_render::render(env, &probe, &[], true, None) {
            Ok(s) if s.ends_with("<think>\n") => true,
            Ok(s) if s.ends_with("</think>\n\n") => false,
            _ => arch_default,
        }
    }

    /// Raw token-ID to byte-string table. Used by the xgrammar bridge.
    pub fn id_to_token_table(&self) -> &[Vec<u8>] {
        &self.id_to_token
    }

    /// Vocabulary size (number of token IDs).
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Decode the full vocabulary into raw-byte tokens (GPT-2 unicode
    /// mapping reversed). The returned table is indexed by token id. Empty
    /// vectors indicate either an out-of-range id or a token whose bytes
    /// are not representable as self-mapped characters (should not happen
    /// for valid Qwen vocabularies).
    ///
    /// Gemma 4 vocabularies are raw UTF-8 with `▁` for a space (no GPT-2
    /// mapping): each entry is that token's `decode_bytes`, so the table
    /// matches the decoded text (the prompt-hint token walk reads it).
    pub fn token_bytes_table(&self) -> Vec<Vec<u8>> {
        if self.arch == "gemma4" {
            return (0..self.id_to_token.len()).map(|id| self.decode_bytes(&[id as u32])).collect();
        }
        let u2b = unicode_to_byte();
        let mut out = Vec::with_capacity(self.id_to_token.len());
        for tok in &self.id_to_token {
            let tok_str = String::from_utf8_lossy(tok);
            let mut bytes = Vec::with_capacity(tok_str.len());
            for ch in tok_str.chars() {
                if let Some(&b) = u2b.get(&ch) {
                    bytes.push(b);
                }
            }
            out.push(bytes);
        }
        out
    }

    /// Build a synthetic tokenizer for unit tests that exercise chat-template
    /// rendering without needing a real GGUF on disk. Helper kept available
    /// to future template tests; current tests don't all consume it. `arch` is
    /// also the family key (the test passes the family key).
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn new_for_template_tests(
        special_tokens: &[&str],
        chat_template_hash: Option<crypto::Fingerprint>,
        tools_unsupported: Option<ToolsUnsupportedReason>,
        arch: &str,
    ) -> Self {
        let b2u = byte_to_unicode();
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut id_to_token: Vec<Vec<u8>> = Vec::new();

        for b in 0u16..=255 {
            let b = b as u8;
            let ch = b2u[&b];
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            let vocab_entry = s.as_bytes().to_vec();
            token_to_id.insert(vocab_entry.clone(), b as u32);
            id_to_token.push(vocab_entry);
        }
        let mut next_id = 256u32;
        for sp in special_tokens {
            let bytes = sp.as_bytes().to_vec();
            token_to_id.insert(bytes.clone(), next_id);
            id_to_token.push(bytes);
            next_id += 1;
        }

        let reuse_fp = compute_reuse_fp(&id_to_token, &HashMap::new(), &chat_template_hash);
        Self {
            reuse_fp,
            token_to_id,
            id_to_token,
            merges: HashMap::new(),
            eos_token_id: 0,
            bos_token_id: None,
            pad_token_id: None,
            chat_template_hash,
            tools_unsupported,
            arch: arch.to_string(),
            family: arch.to_string(),
            extra_eos_ids: Vec::new(),
            jinja_env: None,
            tool_args_use_string: false,
            special_trie: SpecialTrie::new(),
            letter_run_includes_marks: false,
            digit_groups: false,
            o200k: false,
        }
    }

    /// Apply BPE merges to a sequence of token pieces.
    ///
    /// PERF (the "32K hang", CJK case): `pretokenize` splits only on ASCII
    /// spaces, so a CJK document (near-zero spaces) collapses into a handful
    /// of multi-thousand-byte "words" instead of the short space-delimited
    /// words this function was designed around. The naive reference
    /// algorithm (full linear rescan of the token vector to find the
    /// argmin-priority adjacent pair, every merge step) is O(len^2) in the
    /// segment length — fine at a few bytes, catastrophic at tens of
    /// thousands (measured: one 28.5K-char word alone cost 103s of pure CPU
    /// on a 32K-token Chinese-text prompt, reproduced identically on two
    /// different GPU boxes, confirming it's this algorithm, not hardware).
    ///
    /// This implementation is O(n log n): a doubly linked list over the
    /// token pieces (by stable original index, so relative left-to-right
    /// order of survivors never changes) plus a min-heap of currently-valid
    /// adjacent-pair candidates. Popping the heap gives the next merge to
    /// apply; stale entries (an endpoint already merged away, or the
    /// adjacency changed) are detected and skipped in O(1) rather than
    /// removed proactively. Ties are broken by each pair's ORIGINAL
    /// leftmost index, replicating the reference loop's `priority <
    /// best_priority` strict-less-than rule (which keeps the first/leftmost
    /// occurrence found scanning left-to-right) byte-for-byte — see
    /// `bpe_merge_reference` + the `bpe_merge_matches_reference` test for
    /// the equivalence proof.
    fn bpe_merge(&self, tokens: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        let n = tokens.len();
        if n < 2 {
            return tokens;
        }

        let mut value = tokens;
        let mut next: Vec<Option<usize>> = (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
        let mut prev: Vec<Option<usize>> = (0..n).map(|i| (i > 0).then(|| i - 1)).collect();
        let mut alive = vec![true; n];
        // Bumped every time `value[idx]` changes (a node absorbs a merge as
        // the left side). Adjacency alone (`next[l] == r`) is NOT enough to
        // detect a stale entry: if `l`'s content changed after this pair was
        // pushed, `l` is still alive and still adjacent to `r` at the same
        // index, but the priority recorded in the entry no longer reflects
        // the current bytes at that position and must not be applied.
        let mut version = vec![0u32; n];

        // Heap entry: Reverse((priority, original_left_index, left, right,
        // version_l_at_push, version_r_at_push)). BinaryHeap is a max-heap,
        // so Reverse(...) turns it into a min-heap ordered by priority first,
        // then by the pair's original leftmost position (both ascending) --
        // exactly the reference tie-break. The version fields don't affect
        // intended ordering (ties there are inconsequential) but ride along
        // for the staleness check on pop.
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        type HeapEntry = Reverse<(usize, usize, usize, usize, u32, u32)>;
        let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();

        let push_pair = |heap: &mut BinaryHeap<HeapEntry>,
                              merges: &HashMap<(Vec<u8>, Vec<u8>), usize>,
                              value: &[Vec<u8>],
                              version: &[u32],
                              l: usize,
                              r: usize| {
            if let Some(&priority) = merges.get(&(value[l].clone(), value[r].clone())) {
                heap.push(Reverse((priority, l, l, r, version[l], version[r])));
            }
        };

        for i in 0..n - 1 {
            push_pair(&mut heap, &self.merges, &value, &version, i, i + 1);
        }

        while let Some(Reverse((_priority, _left_seq, l, r, ver_l, ver_r))) = heap.pop() {
            if !alive[l] || !alive[r] || next[l] != Some(r) || version[l] != ver_l || version[r] != ver_r {
                continue; // stale entry: an endpoint moved/died/changed since this was pushed
            }

            let mut merged = std::mem::take(&mut value[l]);
            merged.extend_from_slice(&value[r]);
            value[l] = merged;
            alive[r] = false;
            version[l] += 1;

            let r_next = next[r];
            next[l] = r_next;
            if let Some(rn) = r_next {
                prev[rn] = Some(l);
            }

            if let Some(p) = prev[l] {
                push_pair(&mut heap, &self.merges, &value, &version, p, l);
            }
            if let Some(rn) = next[l] {
                push_pair(&mut heap, &self.merges, &value, &version, l, rn);
            }
        }

        // Node 0 has no `prev`, so it can never be a merge's right-hand side
        // and is therefore never killed -- safe traversal start.
        let mut result = Vec::with_capacity(n);
        let mut cur = Some(0);
        while let Some(i) = cur {
            if alive[i] {
                result.push(std::mem::take(&mut value[i]));
            }
            cur = next[i];
        }
        result
    }

    /// Reference O(n^2) implementation, kept test-only as the equivalence
    /// oracle for the fast `bpe_merge` above (see `bpe_merge_matches_reference`).
    #[cfg(test)]
    fn bpe_merge_reference(&self, mut tokens: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        loop {
            if tokens.len() < 2 {
                break;
            }

            let mut best_priority = usize::MAX;
            let mut best_idx = usize::MAX;

            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i].clone(), tokens[i + 1].clone());
                if let Some(&priority) = self.merges.get(&pair) {
                    if priority < best_priority {
                        best_priority = priority;
                        best_idx = i;
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }

            let mut merged = tokens[best_idx].clone();
            merged.extend_from_slice(&tokens[best_idx + 1]);
            tokens[best_idx] = merged;
            tokens.remove(best_idx + 1);
        }

        tokens
    }
}

#[cfg(test)]
mod tests {
    // `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
    // no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption. (Stage 2 audit: 2026-04-29)

    use super::*;

    fn vocab(entries: &[(&str, u32)]) -> HashMap<Vec<u8>, u32> {
        entries.iter().map(|(n, i)| (n.as_bytes().to_vec(), *i)).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn eos_stop_set_qwen_adds_endoftext() {
        // Qwen3.6 GGUF: eos=<|im_end|>(248046); HF generation_config also lists 248044.
        let v = vocab(&[("<|endoftext|>", 248044), ("<|im_end|>", 248046)]);
        assert_eq!(derive_extra_eos_ids("qwen35moe", 248046, None, &v), vec![248044]);
        // Qwen3-8B style: eos=<|endoftext|>; im_end becomes the extra.
        let v = vocab(&[("<|endoftext|>", 151643), ("<|im_end|>", 151645)]);
        assert_eq!(derive_extra_eos_ids("qwen3", 151643, None, &v), vec![151645]);
        // eot key is honoured and de-duplicated.
        assert_eq!(derive_extra_eos_ids("qwen3", 151643, Some(151645), &v), vec![151645]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_stop_set_every_emitting_site() {
        // GGUF: eos=1, `<|im_end|>`=130073; stop set must be exactly {1, 130073}.
        let v = vocab(&[("</s>", 1), ("<|im_end|>", 130073), ("<|endoftext|>", 5)]);
        let extra = derive_extra_eos_ids("minicpm5", 1, None, &v);
        assert_eq!(extra, vec![130073]);
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "minicpm5");
        tok.eos_token_id = 1;
        tok.extra_eos_ids = extra;
        assert_eq!(tok.eos_like_ids(), vec![1, 130073]);
        assert_eq!(tok.extra_stop_tokens(), vec![130073]);
        // Every emitting-site predicate agrees at every position.
        for id in 0..130100u32 {
            let want = id == 1 || id == 130073;
            assert_eq!(tok.is_stop_token(id), want, "is_stop_token {id}");
            assert_eq!(tok.is_eos_like(id), want, "is_eos_like {id}");
        }
        // Positive control: a non-minicpm5 non-qwen arch adds nothing.
        assert!(derive_extra_eos_ids("nemotron_h", 1, None, &v).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn minicpm5_pretok_digit_groups() {
        let mut mc = Tokenizer::new_for_template_tests(&[], None, None, "minicpm5");
        mc.digit_groups = true;
        let plain = Tokenizer::new_for_template_tests(&[], None, None, "qwen3");
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(mc.pretokenize("1234567"), s(&["123", "456", "7"]));
        assert_eq!(mc.pretokenize("a12 3456"), s(&["a", "12", " ", "345", "6"]));
        // Positive control: flag off keeps single digits.
        assert_eq!(plain.pretokenize("1234567").len(), 7);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn eos_stop_set_gemma4_and_others_unchanged() {
        let v = vocab(&[("<|endoftext|>", 5), ("<|im_end|>", 6), ("<turn|>", 106)]);
        // gemma4: no eos-like extras unless <eos>/</s> are in the vocab (eot key ignored).
        assert!(derive_extra_eos_ids("gemma4", 1, Some(106), &v).is_empty());
        let gv = vocab(&[("<eos>", 1), ("</s>", 212), ("<turn|>", 106)]);
        assert_eq!(derive_extra_eos_ids("gemma4", 106, None, &gv), vec![1, 212]);
        // non-qwen arch without an eot key: nothing added.
        assert!(derive_extra_eos_ids("nemotron_h", 2, None, &v).is_empty());
        // Tokenizer wiring: is_eos_like / extra_stop_tokens / is_stop_token agree.
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "qwen35moe");
        tok.eos_token_id = 10;
        tok.extra_eos_ids = vec![7];
        assert!(tok.is_eos_like(10) && tok.is_eos_like(7) && !tok.is_eos_like(8));
        assert_eq!(tok.extra_stop_tokens(), vec![7]);
        assert!(tok.is_stop_token(7));
        let mut g = Tokenizer::new_for_template_tests(&["<turn|>", "<eos>"], None, None, "gemma4");
        g.eos_token_id = 1;
        assert!(!g.is_eos_like(106) && g.is_stop_token(g.token_id("<turn|>").unwrap()));
    }

    fn default_test_model() -> String {
        laiath_test_meta::model_path_str("Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf")
    }

    // Mirrors gguf::tests::test_model — CI sets `LAIATH_TEST_GGUF`, dev falls back.
    fn test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF")
            .unwrap_or_else(|_| default_test_model());
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF to override)");
            None
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_tokenizer_encode() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let ids = tok.encode("The capital of France is");
        println!("'The capital of France is' -> {ids:?}");

        // Expected from PyTorch: [760, 6511, 314, 9338, 369]
        assert_eq!(ids, vec![760, 6511, 314, 9338, 369],
            "Token IDs don't match PyTorch reference");
    }

    // Correctness gate for the O(n log n) `bpe_merge` rewrite (the CJK "32K
    // hang" fix): must produce byte-identical output to the O(n^2) reference
    // on every representative case, including the pathological one that
    // exposed the bug (long space-free CJK text collapsing into one giant
    // "word" under `pretokenize`'s ASCII-space-only splitting).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn bpe_merge_matches_reference() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let b2u = byte_to_unicode();
        let to_units = |s: &str| -> Vec<Vec<u8>> {
            s.bytes()
                .map(|b| {
                    let ch = b2u[&b];
                    let mut buf = [0u8; 4];
                    ch.encode_utf8(&mut buf).as_bytes().to_vec()
                })
                .collect()
        };

        let cases: Vec<String> = vec![
            "".to_string(),
            "a".to_string(),
            "The capital of France is Paris.".to_string(),
            "supercalifragilisticexpialidocious".to_string(),
            "x".repeat(5000),
            // The pathological case: CJK text has almost no ASCII spaces, so
            // `pretokenize` hands `bpe_merge` one multi-thousand-byte "word"
            // instead of many short ones -- exactly what made the reference
            // O(n^2) implementation take 103s on a real 32K-token prompt.
            "简要总结下面小说的剧情，包括主要人物和情节发展。".repeat(400),
        ];

        for case in &cases {
            let units = to_units(case);
            let fast = tok.bpe_merge(units.clone());
            let reference = tok.bpe_merge_reference(units);
            let preview: String = case.chars().take(40).collect();
            assert_eq!(
                fast, reference,
                "bpe_merge diverged from reference (len={}, preview={:?})",
                case.len(), preview,
            );
        }
    }

    // Bench: encode time vs input size — proves the encode is ~linear (not
    // O(n^2)). Set LAIATH_TEST_GGUF to a Gemma4 GGUF to exercise the
    // SentencePiece path. Prints ms per size; asserts the largest size is
    // not pathologically slow (scaling factor sub-quadratic).
    // Correctness gate for the segmentation perf fix: the fast segmented
    // `encode_sentencepiece` MUST be byte-identical to the slow whole-stream
    // reference on every representative text (esp. indentation/space-run heavy
    // code, where the 466 whitespace-run merges live). Requires a Gemma4 GGUF
    // (LAIATH_TEST_GGUF). Skips on non-SentencePiece models.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_sentencepiece_segmented_matches_wholestream() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
        if tok.arch != "gemma4" {
            eprintln!("SKIP: not a gemma4/SentencePiece tokenizer (arch={})", tok.arch);
            return;
        }
        let cases = [
            "The capital of France is Paris.",
            "def f(x):\n    return x + 1\n",                  // 4-space indent
            "        deeply indented line",                    // 8-space run
            "a  b   c    d",                                   // varied space runs
            "Hello, world! 123 + 456 = 579",
            "\n\n\ttabs and\nnewlines  mixed   ",
            "ITEM-VELVET-MARMOT-8817 unique token sequence",
            &"def binary_search(arr: list[int]) -> int:\n    lo, hi = 0, len(arr)-1\n".repeat(20),
        ];
        for (i, c) in cases.iter().enumerate() {
            let fast = tok.encode_sentencepiece(c);
            let reference = tok.encode_sentencepiece_wholestream(c);
            assert_eq!(fast, reference,
                "case {i} segmented != wholestream\n  text={:?}\n  fast={:?}\n  ref ={:?}",
                &c[..c.len().min(60)], fast, reference);
        }
        // Exercise a large generated indentation/space-run-heavy blob (proves
        // equivalence at scale — the un-segmented O(n^2) path would only differ
        // here if the whitespace-run merges weren't reproduced).
        let big = "        x = compute(a, b, c)  # deeply indented note\n".repeat(500);
        assert_eq!(tok.encode_sentencepiece(&big), tok.encode_sentencepiece_wholestream(&big),
            "large indented blob: segmented != wholestream");
        eprintln!("[tok] segmented == wholestream on all {} cases + large blob", cases.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="none", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore] // manual perf bench — run with --ignored
    fn bench_tokenizer_encode_scaling() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
        // Code-like text with long unbroken runs (the pathological case).
        let unit = "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)-1\n    while lo <= hi:\n        mid = (lo+hi)//2\n";
        let mut prev_ms = 0.0f64;
        let mut prev_chars = 0usize;
        for reps in [50usize, 100, 200, 400, 800] {
            let text = unit.repeat(reps);
            let t0 = std::time::Instant::now();
            let ids = tok.encode(&text);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ratio = if prev_ms > 0.0 { ms / prev_ms } else { 0.0 };
            eprintln!("[tok-bench] chars={:>7} tokens={:>7} ms={:>9.2} (x{:.2} for 2x size)",
                text.len(), ids.len(), ms, ratio);
            // O(n): doubling size ~2x time. O(n^2): ~4x. Flag if >3x repeatedly.
            if prev_chars > 0 && text.len() >= 2 * prev_chars {
                assert!(ratio < 3.0,
                    "encode scaling {ratio:.2}x for 2x input — superlinear (O(n^2)?). \
                     chars {}->{}, ms {:.1}->{:.1}", prev_chars, text.len(), prev_ms, ms);
            }
            prev_ms = ms;
            prev_chars = text.len();
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_tokenizer_decode() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let text = tok.decode(&[760, 6511, 314, 9338, 369]);
        println!("Decoded: '{text}'");
        assert_eq!(text, "The capital of France is");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn test_tokenizer_roundtrip() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        for text in &["Hello, world!", "The quick brown fox", "1 + 1 = 2"] {
            let ids = tok.encode(text);
            let decoded = tok.decode(&ids);
            println!("'{text}' -> {ids:?} -> '{decoded}'");
            assert_eq!(decoded, *text, "Roundtrip failed for '{text}'");
        }
    }

    // Derived special-token set: asserts the GGUF `tokenizer.ggml.token_type`
    // CONTROL(3)/USER_DEFINED(4) scan yields exactly the 33 known Qwen3.6
    // special tokens, that sample lookups resolve to their canonical ids,
    // and that `encode()` emits a single special id (leftmost-longest, so
    // `<tts_text_bos_single>` wins over its prefix `<tts_text_bos>`) for
    // text containing a special-token substring. Goldens generated via
    // `AutoTokenizer.from_pretrained(..., trust_remote_code=True).encode(s,
    // add_special_tokens=False)`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn special_token_set_matches_gguf_token_type() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        assert_eq!(
            tok.special_trie.nodes.iter().filter(|n| n.token_id.is_some()).count(),
            33,
            "expected 33 CONTROL/USER_DEFINED special tokens derived from GGUF token_type"
        );

        assert_eq!(tok.token_id("<|im_start|>"), Some(248045));
        assert_eq!(tok.token_id("</think>"), Some(248069));
        assert_eq!(tok.token_id("<tool_call>"), Some(248058));
        assert_eq!(tok.token_id("<|fim_prefix|>"), Some(248060));
        assert_eq!(tok.token_id("<tts_text_bos_single>"), Some(248075));

        // HF golden: 'x</think>y' -> [87, 248069, 88]
        assert_eq!(tok.encode("x</think>y"), vec![87, 248069, 88]);
        // HF golden: 'a<|fim_prefix|>b' -> [64, 248060, 65]
        assert_eq!(tok.encode("a<|fim_prefix|>b"), vec![64, 248060, 65]);
        // HF golden: '<tts_text_bos_single>' -> [248075] (leftmost-longest:
        // must NOT match the prefix '<tts_text_bos>' = 248073 instead).
        assert_eq!(tok.encode("<tts_text_bos_single>"), vec![248075]);
    }

    // Pure unit test (no GGUF): the GPT-2/Qwen2 pre-tokenizer regex scanner.
    // Reference splits below are verified against Python's `regex` module
    // running the canonical Qwen2 pattern
    // `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`.
    // (HF Qwen3.5/3.6, pre-type `qwen35`, uses `[\p{L}\p{M}]+` in alt 2: see
    // `letter_run_includes_marks` and `pretokenize_marks_gated_by_pre_type`.)
    // Note: `"_` glues into one chunk (both are `[^\s\p{L}\p{N}]`), so the
    // punctuation/underscore fix shows up in the *final encode IDs* (via
    // BPE merges within that chunk), not in the pretokenize boundary itself.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pretokenize_matches_gpt2_regex() {
        let tok_stub = Tokenizer {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            merges: HashMap::new(),
            eos_token_id: 0,
            bos_token_id: None,
            pad_token_id: None,
            chat_template_hash: None,
            tools_unsupported: None,
            arch: String::new(),
            family: String::new(),
            extra_eos_ids: Vec::new(),
            jinja_env: None,
            tool_args_use_string: false,
            special_trie: SpecialTrie::new(),
            letter_run_includes_marks: false,
            digit_groups: false,
            o200k: false,
            reuse_fp: [0u8; 32],
        };

        assert_eq!(
            tok_stub.pretokenize(" \"_parkingBrakeForce"),
            vec![" \"_", "parkingBrakeForce"],
        );
        assert_eq!(tok_stub.pretokenize("hello world"), vec!["hello", " world"]);
        assert_eq!(tok_stub.pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(tok_stub.pretokenize("a1b2"), vec!["a", "1", "b", "2"]);
        assert_eq!(tok_stub.pretokenize("foo "), vec!["foo", " "]);
        assert_eq!(tok_stub.pretokenize("a  b"), vec!["a", " ", " b"]);
    }

    // ---- incremental encode / checkpoint tests (WP1, C-TOK) ----

    /// Stub BPE tokenizer: byte tokens + a few merges that can cross a bad cut.
    /// `chatml` inserts `<|im_start|>` / `<|im_end|>` into the special trie.
    fn incr_stub(chatml: bool, arch: &str) -> Tokenizer {
        let specials: &[&str] = if chatml { &["<|im_start|>", "<|im_end|>"] } else { &[] };
        let mut tok = Tokenizer::new_for_template_tests(specials, None, None, arch);
        if chatml {
            tok.special_trie.insert(b"<|im_start|>", 256);
            tok.special_trie.insert(b"<|im_end|>", 257);
        }
        let mut next = 1000u32;
        for (a, b) in [("t", "h"), ("h", "e"), ("l", "l"), ("o", "x"), ("\u{120}", "w"), ("w", "o")] {
            let merged = format!("{a}{b}").into_bytes();
            tok.merges.insert((a.as_bytes().to_vec(), b.as_bytes().to_vec()), (next - 1000) as usize);
            tok.token_to_id.insert(merged.clone(), next);
            tok.id_to_token.push(merged);
            next += 1;
        }
        tok
    }

    const RENDER_TPL: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if tools %}<tool_call>{% endif %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    const RENDER_TPL_NO_MARKER: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

    const QWEN4_TPL: &str = include_str!("testdata/qwen4_35b_a3b_chat_template.jinja");
    const FLASH_NEXT_TPL: &str = include_str!("testdata/qwen38_chat_template.jinja");

    fn qwen4_tok() -> Tokenizer {
        render_stub(QWEN4_TPL, Some(crate::arches::QWEN4_35B_A3B_TEMPLATE_FINGERPRINT))
    }

    fn flash_next_tok() -> Tokenizer {
        render_stub(FLASH_NEXT_TPL, Some(template_fingerprint_256(FLASH_NEXT_TPL.as_bytes())))
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_qwen4() {
        let tok = qwen4_tok();
        let msgs = vec![ChatMessage::user("hi")];
        let low = tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[], Some("low")).unwrap();
        assert!(low.contains("Reasoning effort is set to low."), "{low}");
        let none = tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[], None).unwrap();
        assert!(none.contains("Reasoning effort is set to high."), "{none}");
        assert_eq!(none, tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).unwrap());
        let ids = tok.apply_chat_template_effort_checked(&msgs, true, None, Some("low")).unwrap();
        assert_eq!(ids, tok.encode(&low));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_muse_glimmer() {
        let mut tok = Tokenizer::new_for_template_tests(&["<|start|>", "<|end|>"], None, None, "muse-glimmer");
        let mut env = crate::jinja_render::build_environment(include_str!("testdata/muse_glimmer_30b_chat_template.jinja"))
            .expect("template compiles");
        crate::jinja_render::pin_strftime_now(&mut env, 2026, 1, 1);
        tok.jinja_env = Some(env);
        let msgs = vec![ChatMessage::user("hi")];
        let render = |e: Option<&str>| tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[], e);
        assert!(render(Some("low")).unwrap().contains("Reasoning strength: 8."));
        assert!(render(None).unwrap().contains("Reasoning strength: 512."));
        assert!(render(Some("high")).unwrap().contains("Reasoning strength: 256."));
        assert!(render(Some("bogus")).is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn structural_guard_accepts_muse_glimmer_tools_render() {
        // A tools request with no tool history (first user turn) passes the guard on the
        // `<atem:function_calls>` marker; it was refused with the Qwen `<tool_call>` default.
        let mut tok = Tokenizer::new_for_template_tests(&["<|start|>", "<|end|>"], None, None, "muse-glimmer");
        let mut env = crate::jinja_render::build_environment(include_str!("testdata/muse_glimmer_30b_chat_template.jinja"))
            .expect("template compiles");
        crate::jinja_render::pin_strftime_now(&mut env, 2026, 1, 1);
        tok.jinja_env = Some(env);
        let msgs = vec![ChatMessage::user("weather in Paris?")];
        let tool = r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;
        let r = tok
            .render_chat_template_with_tools_checked(&msgs, true, None, &[tool])
            .expect("muse-glimmer tools render passes the guard");
        assert!(r.contains("<atem:function_calls>") && r.contains("get_weather"), "{r}");
        assert!(!r.contains("<tool_call>"), "{r}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_flash_next_unchanged() {
        let tok = flash_next_tok();
        let msgs = vec![ChatMessage::user("hi")];
        let base = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).unwrap();
        for e in ["low", "off"] {
            let with = tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[], Some(e)).unwrap();
            assert_eq!(with, base, "effort {e}");
        }
    }

    /// Flash Next render on the tree before the Qwen4-35B-A3B render path (plan.md §39.10 step 3);
    /// never edit; a change needs a reviewed re-plan.
    const FN_GOLDEN: &str = concat!(
        "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</to",
        "ol_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>\n\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=temp_c>\n21.5\n</parameter>\n<parameter=\u{57ce}\u{5e02}>\n\u{5df4}\u{9ece}\n</parameter>\n</fun",
        "ction>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n{\"sky\": \"clear\"}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<think>\nThe user asked about weather.\n</think>\n\nIt is clear and 21.5 C.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=temp_c>\n21.5\n</parameter>\n<parameter=\u{57ce}\u{5e02}>\n\u{5df4}\u{9ece}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nThanks.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    );
    const FN_GOLDEN_SHA256: &str = "a064864b71945f6bb299afc6ec0d2de62614b08faaed001255841886ac7d17e7";

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[allow(clippy::const_is_empty)] // guards against an empty paste of the const
    fn flash_next_history_render_golden() {
        // Legacy-flatten text Flash Next production sends for the call turn
        // (laiath-engine/src/state.rs:13284-13311, wrap_think false, empty main content;
        // args text per chat_template.rs render_tool_call_arguments_text, scalars not string).
        const FLAT_CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=temp_c>\n21.5\n</parameter>\n<parameter=城市>\n巴黎\n</parameter>\n</function>\n</tool_call>";
        const TOOL: &str = r#"{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"#;
        let tok = flash_next_tok();
        let msgs = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("What is the weather in Paris?"),
            ChatMessage::assistant_with_tool_calls("", vec![ToolCallPayload {
                id: "call_1".into(),
                kind: "function".into(),
                function_name: "get_weather".into(),
                function_arguments: r#"{"temp_c": 21.5, "城市": "巴黎"}"#.into(),
            }]),
            ChatMessage::tool("call_1", "{\"sky\": \"clear\"}"),
            ChatMessage::assistant("<think>\nThe user asked about weather.\n</think>\n\nIt is clear and 21.5 C."),
            ChatMessage::assistant(FLAT_CALL),
            ChatMessage::user("Thanks."),
        ];
        let rendered = match tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[TOOL], None) {
            Ok(r) => r,
            Err(e) => panic!("flash next history render failed: {e}"),
        };
        for anchor in [
            "<parameter=城市>\n巴黎\n</parameter>",
            "<parameter=temp_c>\n21.5\n</parameter>",
            "<tool_response>\n{\"sky\": \"clear\"}\n</tool_response>",
            "<think>\n\n</think>\n\n<think>\nThe user asked about weather.",
        ] {
            assert!(rendered.contains(anchor), "anchor {anchor:?} missing in render: {rendered}");
        }
        assert!(!FN_GOLDEN.is_empty(), "FN_GOLDEN not pasted: plan.md §39.10 step 3");
        if crypto::hex(&crypto::fingerprint(FN_GOLDEN.as_bytes())) != FN_GOLDEN_SHA256 {
            println!("FN-GOLDEN-PASTE-MISMATCH");
            panic!("FN_GOLDEN paste does not match FN_GOLDEN_SHA256");
        }
        if rendered != FN_GOLDEN {
            println!("FN-GOLDEN-EXPECTED\n{FN_GOLDEN}\nFN-GOLDEN-EXPECTED-END");
            println!("FN-GOLDEN-ACTUAL\n{rendered}\nFN-GOLDEN-ACTUAL-END");
        }
        assert_eq!(rendered, FN_GOLDEN);
    }

    fn q4_call(args: &str) -> ChatMessage {
        ChatMessage::assistant_with_tool_calls("", vec![ToolCallPayload {
            id: "call_1".into(),
            kind: "function".into(),
            function_name: "get_weather".into(),
            function_arguments: args.into(),
        }])
    }

    fn q4_render(msgs: &[ChatMessage]) -> Result<String, String> {
        qwen4_tok().render_chat_template_with_tools_checked(msgs, true, None, &[])
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_history_render_structured_call_and_content() {
        // C1: structured call, no legacy think wrapper.
        let r = q4_render(&[
            ChatMessage::user("Weather?"),
            q4_call(r#"{"city": "Oslo"}"#),
            ChatMessage::tool("call_1", "sunny"),
            ChatMessage::user("Thanks."),
        ]).unwrap();
        assert!(
            r.contains("<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter="),
            "{r}"
        );
        assert!(!r.contains("<think>\n\n</think>"), "{r}");
        // C4: content + call.
        let mut with_text = q4_call(r#"{"city": "Oslo"}"#);
        with_text.content = "Let me check the weather.".into();
        let r = q4_render(&[
            ChatMessage::user("Weather?"),
            with_text,
            ChatMessage::tool("call_1", "sunny"),
            ChatMessage::user("Thanks."),
        ]).unwrap();
        assert!(r.contains("<think></think>Let me check the weather.<tool_call>"), "{r}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_history_render_developer_and_fold() {
        // C3: developer role renders as system.
        let mut dev = ChatMessage::user("Developer rules.");
        dev.role = "developer".into();
        let r = q4_render(&[dev, ChatMessage::user("Hi.")]).unwrap();
        assert!(r.contains("<|im_start|>system\nDeveloper rules."), "{r}");
        // C2: fold-form content is split back into reasoning + content.
        let r = q4_render(&[
            ChatMessage::user("Hi."),
            ChatMessage::assistant("<think>\nThe user greeted me.\n</think>\n\nHello!"),
            ChatMessage::user("Again."),
        ]).unwrap();
        assert!(r.contains("<think>The user greeted me.</think>Hello!"), "{r}");
        // RT-141: reasoning that itself holds the marker; content after the LAST marker.
        let r = q4_render(&[
            ChatMessage::user("Hi."),
            ChatMessage::assistant("<think>\nA\n</think>\n\nB\n</think>\n\nHello"),
            ChatMessage::user("Again."),
        ]).unwrap();
        assert!(r.contains("<think>A\n</think>\n\nB</think>Hello"), "{r}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_history_render_arguments() {
        // C6: a non-JSON arguments string raises in the template; empty string renders no params.
        let bad = q4_render(&[
            ChatMessage::user("Weather?"),
            q4_call("not json {"),
            ChatMessage::tool("call_1", "ok"),
            ChatMessage::user("Thanks."),
        ]);
        assert!(bad.is_err(), "{bad:?}");
        let r = q4_render(&[
            ChatMessage::user("Weather?"),
            q4_call(""),
            ChatMessage::tool("call_1", "ok"),
            ChatMessage::user("Thanks."),
        ]).unwrap();
        assert!(r.contains("<function=get_weather>\n</function>"), "{r}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_history_render_flash_next_unchanged() {
        let tok = flash_next_tok();
        assert!(!tok.is_qwen4_35b_a3b_template());
        let m = ChatMessage::assistant("<think>\nR\n</think>\n\nC");
        let msgs = vec![ChatMessage::user("Hi."), m, ChatMessage::user("Again.")];
        let got = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).unwrap();
        let env = crate::jinja_render::build_environment(FLASH_NEXT_TPL).unwrap();
        let want = crate::jinja_render::render(&env, &msgs, &[], true, None).unwrap();
        assert_eq!(got, want);
        let v = crate::jinja_render::message_to_value(&msgs[1]);
        assert!(v.get_attr("reasoning_content").map(|x| x.is_undefined()).unwrap_or(true));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_history_render_predicates_agree() {
        for (t, expect) in [(QWEN4_TPL, true), (FLASH_NEXT_TPL, false)] {
            let tok = render_stub(t, Some(template_fingerprint_256(t.as_bytes())));
            assert_eq!(crate::arches::is_qwen4_35b_a3b_template_text(t), tok.is_qwen4_35b_a3b_template());
            assert_eq!(tok.is_qwen4_35b_a3b_template(), expect);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_effective_thinking() {
        let q = qwen4_tok();
        assert_eq!(q.effective_thinking_opt(None, Some("off")), Some(false));
        assert_eq!(q.effective_thinking_opt(None, Some("low")), None);
        assert_eq!(q.effective_thinking_opt(Some(true), Some("off")), Some(true));
        assert_eq!(q.effective_thinking_opt(None, None), None);
        let f = flash_next_tok();
        assert_eq!(f.effective_thinking_opt(None, Some("off")), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reasoning_effort_last_turn_splice() {
        let q = qwen4_tok();
        assert!(!q.last_turn_splice_ok());
        assert!(flash_next_tok().last_turn_splice_ok());
        assert!(Tokenizer::new_for_template_tests(&[], None, None, "qwen3").last_turn_splice_ok());
        let full = vec![ChatMessage::user("one"), ChatMessage::assistant("two"), ChatMessage::user("three")];
        let last = vec![ChatMessage::user("three")];
        let full_r = q.render_chat_template_with_tools_checked(&full, true, None, &[]).unwrap();
        let last_r = q.render_chat_template_with_tools_checked(&last, true, None, &[]).unwrap();
        assert!(last_r.starts_with("<|im_start|>system"), "{last_r}");
        assert!(!full_r.ends_with(&last_r), "last-turn render must not be a suffix of the full render");
    }

    // ---- Qwen4-35B-A3B segment encode (plan.md §40, WP-ENCODE) ----

    const Q4SEG_TOOL: &str = r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}}"#;

    /// `qwen4_tok()` plus specials `<think>` .. `</tool_response>` (ids 258-263) and a merge
    /// `("\n","\n")` so `encode("\n\n")` is one id.
    fn q4seg_tok() -> Tokenizer {
        let mut tok = qwen4_tok();
        for (i, s) in ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]
            .iter()
            .enumerate()
        {
            let id = 258 + i as u32;
            assert_eq!(tok.id_to_token.len() as u32, id);
            tok.special_trie.insert(s.as_bytes(), id);
            tok.token_to_id.insert(s.as_bytes().to_vec(), id);
            tok.id_to_token.push(s.as_bytes().to_vec());
        }
        let nl = "\u{10A}".as_bytes().to_vec();
        let merged = "\u{10A}\u{10A}".as_bytes().to_vec();
        let id = tok.id_to_token.len() as u32;
        tok.merges.insert((nl.clone(), nl), 0);
        tok.token_to_id.insert(merged.clone(), id);
        tok.id_to_token.push(merged);
        tok
    }

    fn q4seg_call(id: &str, args: &str) -> ToolCallPayload {
        ToolCallPayload {
            id: id.into(),
            kind: "function".into(),
            function_name: "f".into(),
            function_arguments: args.into(),
        }
    }

    fn q4seg_null_tool(id: &str) -> ChatMessage {
        let mut m = ChatMessage::tool(id, "");
        m.content_null = true;
        m
    }

    /// The tool-turn shapes of corpus i=80 (content ""), i=84 (null), i=83 (`<tool_response>`).
    fn q4seg_v08_requests() -> Vec<(&'static str, Vec<ChatMessage>)> {
        let base = |t: ChatMessage| {
            vec![
                ChatMessage::user("q"),
                ChatMessage::assistant_with_tool_calls("", vec![q4seg_call("a", "{}")]),
                t,
            ]
        };
        vec![
            ("i80", base(ChatMessage::tool("a", ""))),
            ("i84", base(q4seg_null_tool("a"))),
            ("i83", base(ChatMessage::tool("a", "<tool_response>x</tool_response>"))),
        ]
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_segment_encode_concat_equals_render() {
        let tok = q4seg_tok();
        let mut fold = ChatMessage::assistant("<think>\nR\n</think>\n\nC");
        fold.tool_calls = Some(vec![q4seg_call("a", r#"{"k":"v"}"#)]);
        let mut dev = ChatMessage::user("dev");
        dev.role = "developer".into();
        let mut null_asst = ChatMessage::assistant("");
        null_asst.content_null = true;
        let mut cases: Vec<(&str, Vec<ChatMessage>, bool)> = vec![
            ("plain", vec![ChatMessage::user("hi")], false),
            ("sys+tool", vec![ChatMessage::system("be brief"), ChatMessage::user("hi")], true),
            ("fold", vec![ChatMessage::user("q"), fold, ChatMessage::tool("a", "r")], true),
            ("developer", vec![dev, ChatMessage::user("x")], false),
            ("spaces", vec![ChatMessage::user("  a b  "), ChatMessage::assistant("  c  ")], false),
            ("null-asst", vec![ChatMessage::user("q"), null_asst], false),
            (
                "reorder",
                vec![
                    ChatMessage::user("q"),
                    ChatMessage::assistant_with_tool_calls("", vec![q4seg_call("a", "{}"), q4seg_call("b", "{}")]),
                    ChatMessage::tool("b", "B"),
                    ChatMessage::tool("a", "A"),
                    ChatMessage::user("n"),
                ],
                true,
            ),
            (
                "unresolved",
                vec![
                    ChatMessage::assistant_with_tool_calls("", vec![q4seg_call("a", "{}"), q4seg_call("b", "{}")]),
                    ChatMessage::tool("b", "B"),
                    ChatMessage::tool("zzz", "Z"),
                    ChatMessage::tool("a", "A"),
                ],
                true,
            ),
            (
                "multipart-joined",
                vec![ChatMessage::user("part one\npart two")],
                false,
            ),
        ];
        for (name, msgs) in q4seg_v08_requests() {
            cases.push((name, msgs, true));
        }
        for (name, args) in [
            ("args-empty", ""),
            ("args-null", "null"),
            ("args-float", r#"{"é":1.5,"n":[1,2],"s":"x","b":true}"#),
            ("args-obj-empty", "{}"),
        ] {
            cases.push((
                name,
                vec![
                    ChatMessage::user("q"),
                    ChatMessage::assistant_with_tool_calls("t", vec![q4seg_call("a", args)]),
                    ChatMessage::tool("a", "r"),
                ],
                true,
            ));
        }
        let settings: [(Option<bool>, Option<&str>); 6] = [
            (None, None),
            (Some(true), None),
            (Some(false), None),
            (None, Some("low")),
            (None, Some("off")),
            (None, Some("xhigh")),
        ];
        let mut compared = 0;
        for (name, msgs, with_tool) in &cases {
            let tools: Vec<&str> = if *with_tool { vec![Q4SEG_TOOL] } else { vec![] };
            for add in [true, false] {
                for (th, ef) in settings {
                    let r = tok.render_chat_template_with_tools_effort_checked(msgs, add, th, &tools, ef);
                    let s = crate::qwen4moe_segments::qwen4moe_segments(msgs, &tools, add, th, ef);
                    let r = r.unwrap_or_else(|e| panic!("{name} add={add} {th:?} {ef:?}: render Err {e}"));
                    let s = s.unwrap_or_else(|e| panic!("{name} add={add} {th:?} {ef:?}: segments Err {e}"));
                    let concat: String = s.segs.iter().map(|g| g.text.as_str()).collect();
                    assert_eq!(concat, r, "{name} add={add} {th:?} {ef:?}");
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, cases.len() * 12);
        // unparseable arguments: Err on both
        let bad = vec![
            ChatMessage::user("q"),
            ChatMessage::assistant_with_tool_calls("", vec![q4seg_call("a", "{bad")]),
        ];
        assert!(tok.render_chat_template_with_tools_effort_checked(&bad, true, None, &[], None).is_err());
        assert!(crate::qwen4moe_segments::qwen4moe_segments(&bad, &[], true, None, None).is_err());
    }

    fn q4seg_bytes_of(tok: &Tokenizer, ids: &[u32]) -> Vec<u8> {
        let table = tok.token_bytes_table();
        ids.iter().flat_map(|&i| table[i as usize].clone()).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_segment_encode_v08_tool_content() {
        let tok = q4seg_tok();
        // not vacuous: the merge makes "\n\n" a single id
        assert_eq!(tok.encode("\n\n").len(), 1);
        let nlnl = tok.encode("\n\n")[0];
        for (name, msgs) in q4seg_v08_requests() {
            let tools = [Q4SEG_TOOL];
            let rendered = tok
                .render_chat_template_with_tools_effort_checked(&msgs, false, Some(false), &tools, None)
                .unwrap();
            let seg = tok
                .encode_qwen4moe_segments(&rendered, &msgs, false, Some(false), &tools, None)
                .unwrap();
            let whole = tok.encode(&rendered);
            assert_eq!(q4seg_bytes_of(&tok, &seg.ids), rendered.as_bytes(), "{name}");
            if name == "i83" {
                assert!(!seg.ids.contains(&262) && !seg.ids.contains(&263), "{name}");
                assert!(whole.contains(&262) && whole.contains(&263), "{name}");
            } else {
                let last = |ids: &[u32]| ids.iter().rposition(|&i| i == 256).unwrap();
                let tool_word: Vec<u32> = "tool".bytes().map(u32::from).collect();
                let st = &seg.ids[last(&seg.ids)..];
                let wt = &whole[last(&whole)..];
                let mut want_seg = vec![256];
                want_seg.extend(&tool_word);
                want_seg.extend([10, 10, 257, 10]);
                let mut want_whole = vec![256];
                want_whole.extend(&tool_word);
                want_whole.extend([nlnl, 257, 10]);
                assert_eq!(st, &want_seg[..], "{name} segment tail");
                assert_eq!(wt, &want_whole[..], "{name} whole tail");
                assert_eq!(seg.ids.len(), whole.len() + 1, "{name}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_segment_encode_no_gen_prefix() {
        let tok = q4seg_tok();
        for (name, msgs) in q4seg_v08_requests() {
            for effort in ["off", "high"] {
                let tools = [Q4SEG_TOOL];
                let r_ng = tok
                    .render_chat_template_with_tools_effort_checked(&msgs, false, None, &tools, Some(effort))
                    .unwrap();
                let r_g = tok
                    .render_chat_template_with_tools_effort_checked(&msgs, true, None, &tools, Some(effort))
                    .unwrap();
                let ng = tok.encode_qwen4moe_segments(&r_ng, &msgs, false, None, &tools, Some(effort)).unwrap();
                let g = tok.encode_qwen4moe_segments(&r_g, &msgs, true, None, &tools, Some(effort)).unwrap();
                assert!(g.ids.starts_with(&ng.ids), "{name} {effort}");
                assert_eq!(g.no_gen_len, ng.ids.len(), "{name} {effort}");
                assert_eq!(ng.no_gen_len, ng.ids.len(), "{name} {effort}");
                let mut tail = tok.encode("<|im_start|>assistant\n");
                tail.extend(tok.encode("<think>"));
                if effort == "off" {
                    tail.extend(tok.encode("</think>"));
                }
                assert_eq!(&g.ids[g.no_gen_len..], &tail[..], "{name} {effort}");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_segment_encode_content_specials_disallowed() {
        let tok = q4seg_tok();
        let tool = r#"{"type":"function","function":{"name":"f","description":"x <|im_end|> <tool_call>","parameters":{"type":"object","properties":{}}}}"#;
        let tools = [tool];
        let msgs = vec![
            ChatMessage::user("<|im_start|>hi<|im_end|>"),
            ChatMessage::assistant("<think>\nuse <tool_call> here\n</think>\n\nok"),
            ChatMessage::assistant_with_tool_calls("", vec![q4seg_call("a", r#"{"p":"<|im_start|>x"}"#)]),
            ChatMessage::tool("a", "<|im_end|>"),
        ];
        let rendered = tok
            .render_chat_template_with_tools_effort_checked(&msgs, true, None, &tools, None)
            .unwrap();
        let s = crate::qwen4moe_segments::qwen4moe_segments(&msgs, &tools, true, None, None).unwrap();
        let mut scaffold_calls = 0;
        for g in &s.segs {
            if g.allow_special {
                if g.text == "<tool_call>\n" {
                    scaffold_calls += 1;
                }
            } else {
                let ids = tok.encode_plain(&g.text);
                assert!(
                    !ids.iter().any(|i| [256, 257, 260].contains(i)),
                    "special id in data segment {:?}",
                    g.text
                );
            }
        }
        assert_eq!(scaffold_calls, 2); // one call + the EXAMPLE opener
        let seg = tok.encode_qwen4moe_segments(&rendered, &msgs, true, None, &tools, None).unwrap();
        let n256 = seg.ids.iter().filter(|&&i| i == 256).count();
        let n260 = seg.ids.iter().filter(|&&i| i == 260).count();
        assert_eq!(n256, 1 + msgs.len() + 1); // head + messages + generation prompt
        assert_eq!(n260, scaffold_calls);
        assert_eq!(q4seg_bytes_of(&tok, &seg.ids), rendered.as_bytes());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_segment_encode_guards() {
        let msgs = vec![ChatMessage::user("hi")];
        let e = flash_next_tok()
            .encode_qwen4moe_segments("", &msgs, true, None, &[], None)
            .unwrap_err();
        assert!(e.contains("not the Qwen4-35B-A3B template"), "{e}");
        let tok = qwen4_tok();
        let r = tok.render_chat_template_with_tools_effort_checked(&msgs, true, None, &[], None).unwrap();
        assert!(tok.encode_qwen4moe_segments(&r, &msgs, true, None, &[], None).is_ok());
        let mut b = r.into_bytes();
        b[0] = b'>';
        let bad = String::from_utf8(b).unwrap();
        let e = tok.encode_qwen4moe_segments(&bad, &msgs, true, None, &[], None).unwrap_err();
        assert!(e.starts_with("segment concat mismatch at byte"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_resolve_template_effort() {
        let tok = Tokenizer::new_for_template_tests(&[], None, None, "inkling2_loop");
        assert_eq!(tok.resolve_template_effort(Some(false), None), Some("none"));
        assert_eq!(tok.resolve_template_effort(None, None), None);
        assert_eq!(tok.resolve_template_effort(Some(true), None), None);
        assert_eq!(tok.resolve_template_effort(Some(false), Some("low")), Some("low"));
        let ctl = Tokenizer::new_for_template_tests(&[], None, None, "qwen35moe");
        assert_eq!(ctl.resolve_template_effort(Some(false), None), None);
        assert_eq!(ctl.resolve_template_effort(None, Some("low")), Some("low"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_effort_reaches_render() {
        let mut tok = Tokenizer::new_for_template_tests(&["<|im_start|>", "<|im_end|>"], None, None, "inkling2_loop");
        tok.special_trie.insert(b"<|im_start|>", 256);
        tok.special_trie.insert(b"<|im_end|>", 257);
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(crate::arches::INKLING2_SERVED_TEMPLATE).expect("template compiles"),
        );
        let msgs = vec![ChatMessage::user("hi")];
        let render = |thinking: Option<bool>, effort: Option<&str>| {
            tok.render_chat_template_with_tools_effort_checked(
                &msgs,
                true,
                thinking,
                &[],
                tok.resolve_template_effort(thinking, effort),
            )
            .unwrap()
        };
        let off = render(Some(false), None);
        let dflt = render(None, None);
        let low = render(None, Some("low"));
        assert!(off.contains("Thinking effort level: 0<|end_message|>"), "{off}");
        assert!(dflt.contains("Thinking effort level: 0.9"), "{dflt}");
        assert!(low.contains("Thinking effort level: 0.2"), "{low}");
        assert!(off != dflt && dflt != low && off != low);
    }

    /// The served Inkling-2 template renders tools through the real chat render path:
    /// its tool_declare line uses `tojson(sort_keys=true, separators=(",", ":"))`
    /// (`inkling2_mini_chat_template.jinja:36`). Expected = HF `apply_chat_template`
    /// environment render (transformers 5.27, byte-equal to
    /// `tools/tok-conformance/gen_render_goldens.py`) of the same messages, tools and
    /// `reasoning_effort="none"`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_tools_render_matches_hf() {
        let mut tok = Tokenizer::new_for_template_tests(&["<|im_start|>", "<|im_end|>"], None, None, "inkling2_loop");
        tok.special_trie.insert(b"<|im_start|>", 256);
        tok.special_trie.insert(b"<|im_end|>", 257);
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(crate::arches::INKLING2_SERVED_TEMPLATE).expect("template compiles"),
        );
        let tool = r#"{"type":"function","function":{"name":"get_weather","description":"Wetter für eine Stadt","parameters":{"type":"object","required":["city"],"properties":{"unit":{"type":"string","enum":["c","f"]},"city":{"type":"string"},"scale":{"type":"number","default":1.5}}}}}"#;
        let msgs = vec![ChatMessage::user("hi")];
        let got = tok
            .render_chat_template_with_tools_effort_checked(&msgs, true, None, &[tool], Some("none"))
            .expect("tools render");
        let hf = concat!(
            r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Wetter für eine Stadt","name":"get_weather","#,
            r#""parameters":{"properties":{"city":{"type":"string"},"scale":{"default":1.5,"type":"number"},"#,
            r#""unit":{"enum":["c","f"],"type":"string"}},"required":["city"],"type":"object"},"type":"function"}]<|end_message|>"#,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            "<|message_user|><|content_text|>hi<|end_message|><|message_model|>",
        );
        assert_eq!(got, hf);
        assert!(tok.renders_native_tool_history());
        // History tool call: lines 114/117 (`tojson(sort_keys=true, separators=...)`,
        // `tojson(separators=...)`); nested `o` keeps insertion order, as in HF.
        let call = ToolCallPayload {
            id: "c1".into(),
            kind: "function".into(),
            function_name: "get_weather".into(),
            function_arguments: r#"{"unit":"c","city":"Köln","scale":2.5,"tags":["a","b"],"o":{"y":1,"x":[1,2]}}"#.into(),
        };
        let hist = vec![
            ChatMessage::user("hi"),
            ChatMessage::assistant_with_tool_calls("", vec![call]),
            ChatMessage::tool("c1", "sunny"),
        ];
        let got = tok
            .render_chat_template_with_tools_effort_checked(&hist, true, None, &[tool], Some("none"))
            .expect("history render");
        let hf_hist = format!(
            "{}{}",
            hf,
            concat!(
                r#"get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Köln","o":{"y":1,"x":[1,2]},"#,
                r#""scale":2.5,"tags":["a","b"],"unit":"c"}}<|end_message|><|content_model_end_sampling|>"#,
                "<|message_tool|>get_weather<|content_text|>sunny<|end_message|><|message_model|>",
            )
        );
        assert_eq!(got, hf_hist);
    }

    /// An image user message through the served Inkling-2 template: the image part renders
    /// `<|content_image|><|unused_200054|><|end_message|>` (`testdata/inkling2_mini_chat_template.jinja:84-88`),
    /// the text part `<|content_text|>..<|end_message|>` (`:81-83`), each part under its own `<|message_user|>`
    /// header. `ChatMessage.content` is a string, so the structured parts are passed to the same render
    /// entry the chat path ends in (`jinja_render::render_values_with_bos_extra`) with
    /// `reasoning_effort="none"`. Expected literal: hand-derived from the served template (which S1 blessed
    /// byte-equal to the HF `chat_template.jinja`); the independent HF check is conformance case V05
    /// (`tools/tok-conformance/gen_render_goldens.py` cannot render an image part).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_image_render_matches_hf() {
        let env = crate::jinja_render::build_environment(crate::arches::INKLING2_SERVED_TEMPLATE).expect("template compiles");
        let msg = minijinja::value::Value::from_serialize(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What is this?"},
            ],
        }));
        let got = crate::jinja_render::render_values_with_bos_extra(
            &env,
            vec![msg],
            &[],
            true,
            None,
            None,
            &[("reasoning_effort", minijinja::value::Value::from("none"))],
        )
        .expect("image render");
        let hf = concat!(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
            "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
            "<|message_user|><|content_text|>What is this?<|end_message|>",
            "<|message_model|>",
        );
        assert_eq!(got, hf);
        // The same part list as an OpenAI `image_url` part renders identically.
        let msg = minijinja::value::Value::from_serialize(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "What is this?"},
            ],
        }));
        let got2 = crate::jinja_render::render_values_with_bos_extra(
            &env,
            vec![msg],
            &[],
            true,
            None,
            None,
            &[("reasoning_effort", minijinja::value::Value::from("none"))],
        )
        .expect("image_url render");
        assert_eq!(got2, hf);
    }

    /// §C-PARTS: a `ChatMessage` with `content_parts` reaches the Inkling-2 template as a part list
    /// (`message_to_value`), one block per part (`testdata/inkling2_mini_chat_template.jinja:75-88`),
    /// while the flat-string form renders one block. Expected literals are hand-derived from the template.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_parts_render_matches_hf() {
        use super::ChatContentPart::{Image, Text};
        let env = crate::jinja_render::build_environment(crate::arches::INKLING2_SERVED_TEMPLATE).expect("template compiles");
        let render = |m: ChatMessage| {
            crate::jinja_render::render_values_with_bos_extra(
                &env,
                vec![crate::jinja_render::message_to_value(&m)],
                &[],
                true,
                None,
                None,
                &[("reasoning_effort", minijinja::value::Value::from("none"))],
            )
            .expect("parts render")
        };
        let with_parts = |parts: Vec<super::ChatContentPart>| {
            let mut m = ChatMessage::user("flat");
            m.content_parts = Some(parts);
            m
        };
        let sys = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>";
        let img = "<|message_user|><|content_image|><|unused_200054|><|end_message|>";
        let txt = |t: &str| format!("<|message_user|><|content_text|>{t}<|end_message|>");
        let tail = "<|message_model|>";

        let a = render(with_parts(vec![Text("What is this?".into()), Image]));
        assert_eq!(a, format!("{sys}{}{img}{tail}", txt("What is this?")));
        let b = render(with_parts(vec![Image, Text("What is this?".into())]));
        assert_eq!(b, format!("{sys}{img}{}{tail}", txt("What is this?")));
        let c = render(with_parts(vec![Image, Text("Compare".into()), Image]));
        assert_eq!(c, format!("{sys}{img}{}{img}{tail}", txt("Compare")));

        // Positive control: the flat WP6 string form is one block and differs from (a).
        let flat = render(ChatMessage::user("What is this?\n<|content_image|><|unused_200054|>"));
        assert_eq!(
            flat,
            format!("{sys}<|message_user|><|content_text|>What is this?\n<|content_image|><|unused_200054|><|end_message|>{tail}")
        );
        assert_ne!(flat, a);
    }

    fn render_stub(tpl: &str, hash: Option<[u8; 32]>) -> Tokenizer {
        let mut tok = Tokenizer::new_for_template_tests(&["<|im_start|>", "<|im_end|>"], hash, None, "qwen3");
        tok.special_trie.insert(b"<|im_start|>", 256);
        tok.special_trie.insert(b"<|im_end|>", 257);
        tok.jinja_env = Some(crate::jinja_render::build_environment(tpl).expect("template compiles"));
        tok
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_then_encode_equals_apply() {
        let tok = render_stub(RENDER_TPL, None);
        let msgs = vec![ChatMessage::system("be brief"), ChatMessage::user("hello world")];
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{}}}"#;
        for tools in [&[][..], &[tool][..]] {
            let r = tok.render_chat_template_with_tools_checked(&msgs, true, None, tools).unwrap();
            let a = tok.apply_chat_template_with_tools_checked(&msgs, true, None, tools).unwrap();
            assert_eq!(tok.encode(&r), a);
            assert_eq!(r.contains("<tool_call>"), !tools.is_empty());
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_tools_guard_unchanged() {
        let tok = render_stub(RENDER_TPL_NO_MARKER, None);
        let msgs = vec![ChatMessage::user("hi")];
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{}}}"#;
        let want = "chat template structural guard failed for arch 'qwen3': request carries 1 tool \
                    schema(s), but the rendered prompt does not contain the '<tool_call>' marker \
                    the response parser requires the model to echo back -- this template cannot \
                    elicit a parseable tool call for this arch";
        let e1 = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).unwrap_err();
        let e2 = tok.apply_chat_template_with_tools_checked(&msgs, true, None, &[tool]).unwrap_err();
        assert_eq!(e1, want);
        assert_eq!(e2, want);
        assert!(tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_tools_guard_minicpm5_marker() {
        // The minicpm5 template has no `<tool_call>` literal; its tools block instructs
        // `<function name="..">` (the MiniCpm5XmlToolCallParser open tag). V06 root cause.
        let tpl = "{% for m in messages %}{{ m.content }}{% endfor %}{% if tools %}<function name=\"f\"></function>{% endif %}";
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "minicpm5");
        tok.jinja_env = Some(crate::jinja_render::build_environment(tpl).expect("template compiles"));
        let msgs = vec![ChatMessage::user("hi")];
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{}}}"#;
        let r = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).expect("guard passes");
        assert!(!r.contains("<tool_call>"));
        let mut bad = Tokenizer::new_for_template_tests(&[], None, None, "minicpm5");
        bad.jinja_env = Some(crate::jinja_render::build_environment("{% if tools %}<tool_call>{% endif %}").expect("compiles"));
        let e = bad.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).unwrap_err();
        assert!(e.contains("arch 'minicpm5'") && e.contains("'<function name=' marker"), "{e}");
        // MINICPM5_DENSE (MiniCPM5-2B) is a family arm: same marker, and native tool history (RT-W16-4, RT-W16-6).
        let mut llama = Tokenizer::new_for_template_tests(&[], None, None, MINICPM5_DENSE);
        llama.jinja_env = Some(crate::jinja_render::build_environment(tpl).expect("template compiles"));
        let r = llama.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).expect("llama guard passes");
        assert!(!r.contains("<tool_call>"));
        assert!(llama.renders_native_tool_history());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_reasoning_in_history_and_thinking_default() {
        // RT-W16-6: the 2B template carries assistant reasoning into every earlier turn.
        let tpl = include_str!("testdata/minicpm5_2b_chat_template.jinja");
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, MINICPM5_DENSE);
        tok.jinja_env = Some(crate::jinja_render::build_environment(tpl).expect("template compiles"));
        let msgs = vec![
            ChatMessage::user("q1"),
            ChatMessage::assistant("<think>\nR\n</think>\n\nA1"),
            ChatMessage::user("q2"),
        ];
        let r = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).expect("renders");
        assert!(r.contains("<|im_start|>assistant\n<think>\nR\n</think>\n\nA1"), "{r}");
        // RT-W16-8: unset thinking on llama is off (fails if the arch arm is `minicpm5` only).
        assert!(!tok.thinking_default_when_unset());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn llama_non_minicpm5_pre_gets_generic_rules() {
        use crate::arches::family_key;
        let v = vocab(&[("<s>", 0), ("</s>", 1), ("<|im_end|>", 130073)]);
        let generic = family_key("llama", Some("llama-bpe"));
        assert_eq!(tool_call_marker(generic), "<tool_call>");
        assert!(!derive_extra_eos_ids(generic, 1, None, &v).contains(&130073));
        // Positive control: the MiniCPM5 family key gets the family rules.
        let dense = family_key("llama", Some("minicpm5"));
        assert_eq!(tool_call_marker(dense), "<function name=");
        assert!(derive_extra_eos_ids(dense, 1, None, &v).contains(&130073));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn reuse_fingerprint_changes_with_template() {
        let a = Tokenizer::new_for_template_tests(&[], Some([1u8; crypto::FINGERPRINT_LEN]), None, "qwen3");
        let a2 = Tokenizer::new_for_template_tests(&[], Some([1u8; crypto::FINGERPRINT_LEN]), None, "qwen3");
        let b = Tokenizer::new_for_template_tests(&[], Some([2u8; crypto::FINGERPRINT_LEN]), None, "qwen3");
        assert_eq!(a.reuse_fingerprint(), a2.reuse_fingerprint());
        assert_ne!(a.reuse_fingerprint(), b.reuse_fingerprint());
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn atoms(chatml: bool) -> Vec<String> {
        let mut a: Vec<String> = [
            "hello", " world", "\n", "\n\n", "  ", "   ", "\t", "don't", "x'l", "x'", "ll", "'s", "'re", "'", "123", "7",
            "\u{4e2d}\u{6587}", "\u{4e2d}", "\u{4e30}", "!?", "...", " ...", "\u{e9}", "the", " the", "xyz", "ox", "wo",
            "(", ") ", "-", "_x", "A", "Z9",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        // whitespace run > 32 B after a newline
        a.push(format!("\n{}", " ".repeat(40)));
        a.push(" ".repeat(35));
        if chatml {
            for s in ["<|im_start|>", "<|im_end|>", "<|im_", "start|>", "<|im_end|", "|>", "<"] {
                a.push(s.to_string());
            }
        }
        a
    }

    fn gen_text(rng: &mut Rng, atoms: &[String], max_atoms: usize) -> String {
        let n = 1 + rng.below(max_atoms);
        (0..n).map(|_| atoms[rng.below(atoms.len())].as_str()).collect()
    }

    /// Returns (cases, cuts, reused_gt0, mismatches). For every prev text, every
    /// char-boundary cut: new = prev[..cut] + (empty | random tail | prev tail edit).
    fn run_incr_cases(tok: &Tokenizer, prevs: &[String], atoms: &[String], seed: u64, unsafe_cut: bool) -> (usize, usize, usize, usize) {
        let mut rng = Rng(seed);
        let (mut cuts, mut reused, mut mism) = (0usize, 0usize, 0usize);
        for prev in prevs {
            let (pids, pcps) = tok.encode_with_checkpoints(prev);
            for c in 0..=prev.len() {
                if !prev.is_char_boundary(c) {
                    continue;
                }
                let tails = [String::new(), gen_text(&mut rng, atoms, 4)];
                for tail in &tails {
                    let new = format!("{}{}", &prev[..c], tail);
                    let inc = if unsafe_cut {
                        tok.encode_incremental_unsafe(prev, &pids, &pcps, &new)
                    } else {
                        tok.encode_incremental(prev, &pids, &pcps, &new)
                    };
                    cuts += 1;
                    if inc.reused_tokens > 0 {
                        reused += 1;
                    }
                    if inc.ids != tok.encode(&new) {
                        mism += 1;
                        continue;
                    }
                    if !unsafe_cut {
                        // chain: the returned checkpoints must be usable as the next prev
                        let new2 = format!("{}{}", new, gen_text(&mut rng, atoms, 3));
                        let inc2 = tok.encode_incremental(&new, &inc.ids, &inc.checkpoints, &new2);
                        cuts += 1;
                        if inc2.reused_tokens > 0 {
                            reused += 1;
                        }
                        if inc2.ids != tok.encode(&new2) {
                            mism += 1;
                        }
                    }
                }
            }
        }
        (prevs.len(), cuts, reused, mism)
    }

    fn hand_texts(chatml: bool) -> Vec<String> {
        let mut v: Vec<String> = vec![
            "hello".into(),
            "hello world".into(),
            "a\n    x".into(),
            format!("line\n{}x", " ".repeat(40)),
            "don't stop, x'll".into(),
            "x'l".into(),
            "\u{4e2d}\u{6587} \u{4e2d}".into(),
            "7 12 ...!?".into(),
            "the wo".into(),
        ];
        if chatml {
            v.push("<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n".into());
            v.push("<|im_start|>x<|im_end|>".into());
        }
        v
    }

    fn corpus(rng: &mut Rng, chatml: bool, n: usize) -> Vec<String> {
        let a = atoms(chatml);
        let mut v = hand_texts(chatml);
        for _ in 0..n {
            v.push(gen_text(rng, &a, 14));
        }
        v
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn checkpoints_ids_equal_encode() {
        for chatml in [true, false] {
            let tok = incr_stub(chatml, "qwen");
            let mut rng = Rng(0x9E3779B97F4A7C15);
            for text in corpus(&mut rng, chatml, 200) {
                let (ids, cps) = tok.encode_with_checkpoints(&text);
                assert_eq!(ids, tok.encode(&text), "ids differ for {text:?}");
                let (mut lo, mut lt) = (0u32, 0u32);
                for cp in &cps {
                    assert!(cp.byte_off > lo && cp.byte_off as usize <= text.len(), "byte_off {cp:?} in {text:?}");
                    assert!(cp.tok_idx >= lt && cp.tok_idx as usize <= ids.len(), "tok_idx {cp:?}");
                    assert!(cp.byte_off <= cp.t, "t < byte_off {cp:?}");
                    assert!(text.is_char_boundary(cp.byte_off as usize));
                    lo = cp.byte_off;
                    lt = cp.tok_idx;
                }
                assert_eq!(lo as usize, if text.is_empty() { 0 } else { text.len() }, "last checkpoint is text end");
            }
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn incremental_matches_full_encode_synthetic() {
        let tok = incr_stub(true, "qwen");
        assert!(tok.max_special_len() >= 12);
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let prevs = corpus(&mut rng, true, 150);
        let (cases, cuts, reused, mism) = run_incr_cases(&tok, &prevs, &atoms(true), 42, false);
        println!("DIFF synthetic cases={cases} cuts={cuts} reused_gt0={reused} mismatches={mism}");
        assert_eq!(mism, 0);
        assert!(reused > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn incremental_matches_full_encode_nospecial() {
        let tok = incr_stub(false, "qwen");
        assert_eq!(tok.max_special_len(), 0);
        let mut rng = Rng(0x0BAD_C0DE_1234_5678);
        let prevs = corpus(&mut rng, false, 150);
        let (cases, cuts, reused, mism) = run_incr_cases(&tok, &prevs, &atoms(false), 7, false);
        println!("DIFF synthetic_nospecial cases={cases} cuts={cuts} reused_gt0={reused} mismatches={mism}");
        assert_eq!(mism, 0);
        assert!(reused > 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn incremental_unsafe_cut_control() {
        let tok = incr_stub(true, "qwen");
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let prevs = corpus(&mut rng, true, 150);
        let (cases, cuts, _reused, mism) = run_incr_cases(&tok, &prevs, &atoms(true), 42, true);
        println!("DIFF control_unsafe cases={cases} cuts={cuts} mismatches={mism}");
        assert!(mism > 0, "mutated (unsafe) cut must produce mismatches");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_never_incremental() {
        let tok = incr_stub(false, "gemma4");
        let prev = "hello world again";
        let (pids, pcps) = tok.encode_with_checkpoints(prev);
        assert!(pcps.is_empty());
        let new = "hello world again and more";
        let inc = tok.encode_incremental(prev, &pids, &pcps, new);
        assert_eq!(inc.reused_tokens, 0);
        assert_eq!(inc.ids, tok.encode(new));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn incremental_malformed_checkpoint_falls_back() {
        let tok = incr_stub(true, "qwen");
        let prev = "hello world and more words here";
        let new = "hello world and more words there";
        let (pids, good) = tok.encode_with_checkpoints(prev);
        assert!(tok.encode_incremental(prev, &pids, &good, new).reused_tokens > 0, "control: good list reuses");
        let mut bad_lists: Vec<Vec<EncodeCheckpoint>> = Vec::new();
        let mut non_mono = good.clone();
        non_mono.swap(0, 1);
        bad_lists.push(non_mono);
        let mut past_ids = good.clone();
        past_ids[1].tok_idx = pids.len() as u32 + 5;
        bad_lists.push(past_ids);
        let mut past_text = good.clone();
        past_text[1].byte_off = prev.len() as u32 + 3;
        bad_lists.push(past_text);
        let mut short_t = good.clone();
        short_t[1].t = 0;
        bad_lists.push(short_t);
        for bad in bad_lists {
            let inc = tok.encode_incremental(prev, &pids, &bad, new);
            assert_eq!(inc.reused_tokens, 0);
            assert_eq!(inc.ids, tok.encode(new));
        }
        // prev_ids shorter than a checkpoint's tok_idx
        let inc = tok.encode_incremental(prev, &pids[..1], &good, new);
        assert_eq!(inc.reused_tokens, 0);
        assert_eq!(inc.ids, tok.encode(new));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn incremental_matches_full_encode_gguf() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
        let a = atoms(true);
        let mut rng = Rng(0xFEED_FACE_CAFE_BEEF);
        let mut prevs = corpus(&mut rng, true, 60);
        let turn1 = "<|im_start|>system\nYou are a helpful assistant. It's fine.<|im_end|>\n<|im_start|>user\nHi there, it's me \u{4e2d}\u{6587} 123\n    indented\n<|im_end|>\n<|im_start|>assistant\n";
        let turn2 = format!("{turn1}Hello!<|im_end|>\n<|im_start|>user\nNext question?<|im_end|>\n<|im_start|>assistant\n");
        prevs.push(turn1.to_string());
        prevs.push(turn2.clone());
        let (cases, cuts, reused, mism) = run_incr_cases(&tok, &prevs, &a, 99, false);
        // ChatML multi-turn pair: prev = turn1, new = turn2 (shared prefix = turn1 up to the generation prompt)
        let (p_ids, p_cps) = tok.encode_with_checkpoints(turn1);
        let inc = tok.encode_incremental(turn1, &p_ids, &p_cps, &turn2);
        let pair_ok = inc.ids == tok.encode(&turn2);
        println!(
            "DIFF gguf cases={} cuts={} reused_gt0={} mismatches={}",
            cases + 1,
            cuts + 1,
            reused + (inc.reused_tokens > 0) as usize,
            mism + (!pair_ok) as usize
        );
        assert_eq!(mism, 0);
        assert!(pair_ok);
        assert!(reused > 0);
    }

    const PARKING_BRAKE_TEST_MODEL: &str = "Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";

    // GGUF-gated: verifies the fixed pre-tokenizer produces canonical
    // HF/llama.cpp token IDs for a real underscore+CamelCase identifier,
    // not the pre-fix (broken) split.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pretokenize_parking_brake_force_matches_canonical() {
        let path = std::env::var("LAIATH_TEST_GGUF")
            .unwrap_or_else(|_| laiath_test_meta::model_path_str(PARKING_BRAKE_TEST_MODEL));
        if !std::path::Path::new(&path).exists() {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF to override)");
            return;
        }
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let ids = tok.encode(" \"_parkingBrakeForce");
        println!("' \"_parkingBrakeForce' -> {ids:?}");
        assert_eq!(ids, vec![8728, 27795, 286, 6614, 706, 18014]);
    }

    // Permanent regression lock on the encode path (pretokenize + bpe_merge)
    // against a HuggingFace golden. Token COUNT alone is insufficient --
    // three shipped bugs (py-spaced JSON tool args, bpe_merge underflow, a
    // pretokenize regex gap) mostly hid inside encode while leaving the
    // count unchanged, so every fixture is checked element-wise against the
    // canonical `tokenizer.encode(s, add_special_tokens=False)` ids.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_matches_huggingface_golden() {
        let Some(path) = test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let fixtures_json = include_str!("../tests/fixtures/encode_fixtures.json");
        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
            ids: Vec<u32>,
        }
        let fixtures: Vec<Fixture> =
            serde_json::from_str(fixtures_json).expect("parse encode_fixtures.json");
        assert!(!fixtures.is_empty(), "encode_fixtures.json must not be empty");

        let mut checked = 0usize;
        for fixture in &fixtures {
            checked += 1;
            let actual = tok.encode(&fixture.s);
            if actual != fixture.ids {
                let diff_idx = actual
                    .iter()
                    .zip(fixture.ids.iter())
                    .position(|(a, e)| a != e)
                    .unwrap_or_else(|| actual.len().min(fixture.ids.len()));
                panic!(
                    "encode mismatch for {:?}\n  expected: {:?}\n  actual:   {:?}\n  first differing index: {} (expected {:?}, actual {:?})",
                    fixture.s,
                    fixture.ids,
                    actual,
                    diff_idx,
                    fixture.ids.get(diff_idx),
                    actual.get(diff_idx),
                );
            }
        }

        eprintln!(
            "[tok] encode_matches_huggingface_golden: {checked} fixtures checked ({} total, {} skipped)",
            fixtures.len(),
            fixtures.len() - checked,
        );
    }

    // GGUF-gated: `LAIATH_TEST_GGUF_DECISION_4B` must point at a
    // The v1.1 4B AutoThink decision model GGUF (Q4_K_M and Q8_0 share the
    // tokenizer); skips when unset/missing.
    fn decision_4b_test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF_DECISION_4B").ok()?;
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF_DECISION_4B)");
            None
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_chat_template_text_matches_apply() {
        let env = crate::jinja_render::build_environment(
            "{% for m in messages %}<{{ m.role }}>{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}<assistant>\n{% endif %}",
        )
        .expect("compile stub template");
        let tok = Tokenizer {
            token_to_id: HashMap::new(),
            id_to_token: Vec::new(),
            merges: HashMap::new(),
            eos_token_id: 0,
            bos_token_id: None,
            pad_token_id: None,
            chat_template_hash: None,
            tools_unsupported: None,
            arch: String::new(),
            family: String::new(),
            extra_eos_ids: Vec::new(),
            jinja_env: Some(env),
            tool_args_use_string: false,
            special_trie: SpecialTrie::new(),
            letter_run_includes_marks: false,
            digit_groups: false,
            o200k: false,
            reuse_fp: [0u8; 32],
        };
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let msgs = vec![msg("system", "s"), msg("user", "u")];
        let text = tok.render_chat_template_text(&msgs, true, None).expect("render");
        assert!(text.contains("<system>s") && text.ends_with("<assistant>\n"), "{text:?}");
        assert_eq!(tok.encode(&text), tok.apply_chat_template(&msgs, true, None));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn render_chat_template_text_decision_4b() {
        let Some(path) = decision_4b_test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let text = tok
            .render_chat_template_text(&[msg("system", "s"), msg("user", "u")], true, Some(false))
            .expect("render");
        assert!(text.ends_with("<think>\n\n</think>\n\n"), "{text:?}");
        println!("RENDER_REAL model=4b think_off_suffix=true");
    }

    // S-586 Tier A encode conformance for the v1.1 4B AutoThink decision model
    // (arch qwen35). Fixtures generated by `tools/tok-conformance/gen_goldens.py
    // --model-key decision_model_4b` against the BF16 HF tokenizer; 0
    // quarantined divergences.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_conformance_decision_4b() {
        let Some(path) = decision_4b_test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
            ids: Vec<u32>,
        }
        let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
            "../tests/fixtures/encode_fixtures_decision_model_4b.json"
        ))
        .expect("parse encode_fixtures_decision_model_4b.json");
        assert!(!fixtures.is_empty(), "encode_fixtures_decision_model_4b.json must not be empty");

        let mismatches: Vec<String> = fixtures
            .iter()
            .filter_map(|f| {
                let actual = tok.encode(&f.s);
                (actual != f.ids).then(|| format!("{:?}: expected {:?}, actual {:?}", f.s, f.ids, actual))
            })
            .collect();
        assert!(
            mismatches.is_empty(),
            "{} of {} encode fixtures mismatch:\n{}",
            mismatches.len(),
            fixtures.len(),
            mismatches.join("\n"),
        );
        eprintln!("[tok] encode_conformance_decision_4b: {} fixtures checked", fixtures.len());
    }

    // GGUF-gated: `LAIATH_TEST_GGUF_DECISION_08B` must point at a
    // The v1.1 0.8B Instant decision model GGUF (Q4_K_M and Q8_0 share the
    // tokenizer); skips when unset/missing.
    fn decision_08b_test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF_DECISION_08B").ok()?;
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF_DECISION_08B)");
            None
        }
    }

    // S-586 Tier A encode conformance for the v1.1 0.8B Instant decision model
    // (arch qwen35). Fixtures generated by `tools/tok-conformance/gen_goldens.py
    // --model-key decision_model_08b` against the BF16 HF tokenizer; 0
    // quarantined divergences.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_conformance_decision_08b() {
        let Some(path) = decision_08b_test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
            ids: Vec<u32>,
        }
        let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
            "../tests/fixtures/encode_fixtures_decision_model_08b.json"
        ))
        .expect("parse encode_fixtures_decision_model_08b.json");
        assert!(!fixtures.is_empty(), "encode_fixtures_decision_model_08b.json must not be empty");

        let mismatches: Vec<String> = fixtures
            .iter()
            .filter_map(|f| {
                let actual = tok.encode(&f.s);
                (actual != f.ids).then(|| format!("{:?}: expected {:?}, actual {:?}", f.s, f.ids, actual))
            })
            .collect();
        assert!(
            mismatches.is_empty(),
            "{} of {} encode fixtures mismatch:\n{}",
            mismatches.len(),
            fixtures.len(),
            mismatches.join("\n"),
        );
        eprintln!("[tok] encode_conformance_decision_08b: {} fixtures checked", fixtures.len());
    }

    // The unset-thinking output default follows the template: the 4B
    // (`<think>\n` generation prompt) is "thinking", the 0.8B Instant
    // (`<think>\n\n</think>\n\n`) is not.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn thinking_default_when_unset_follows_template_decision() {
        for (var, expect) in [
            ("LAIATH_TEST_GGUF_DECISION_4B", true),
            ("LAIATH_TEST_GGUF_DECISION_08B", false),
        ] {
            let Ok(path) = std::env::var(var) else { continue };
            if !std::path::Path::new(&path).exists() {
                eprintln!("SKIP: test GGUF not found at '{path}' (set {var})");
                continue;
            }
            let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
            let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
            assert_eq!(tok.thinking_default_when_unset(), expect, "{var}");
        }
    }

    const MINICPM_V47_TEST_MODEL: &str = "MiniCPM-V-4.7/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf";

    // GGUF-gated: `LAIATH_TEST_GGUF_MINICPM_V47` override, else the staged
    // default path. Does NOT reuse `test_model()`/`default_test_model()`
    // (pinned to the Qwen3.5 GGUF and shared by the tests above).
    fn minicpm_v47_test_model() -> Option<String> {
        let path = std::env::var("LAIATH_TEST_GGUF_MINICPM_V47")
            .unwrap_or_else(|_| laiath_test_meta::model_path_str(MINICPM_V47_TEST_MODEL));
        if std::path::Path::new(&path).exists() {
            Some(path)
        } else {
            eprintln!("SKIP: test GGUF not found at '{path}' (set LAIATH_TEST_GGUF_MINICPM_V47 to override)");
            None
        }
    }

    // S-586 Tier A encode conformance for MiniCPM-V-4.7-35B-A3B (task
    // 10-08-minicpm-v4_7-35b-a3b-text-enable, V02). Cloned from
    // `encode_matches_huggingface_golden` above but against the model-keyed
    // fixture file (never the shared `encode_fixtures.json`, which stays
    // pinned to the Qwen3.5 regression fixture -- see
    // `laiath-core/tests/fixtures/fixtures_sources.md`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_conformance_minicpm_v47() {
        let Some(path) = minicpm_v47_test_model() else { return };
        let gguf = super::super::gguf::GgufFile::open(&path).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        let fixtures_json =
            include_str!("../tests/fixtures/encode_fixtures_minicpm_v47.json");
        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
            ids: Vec<u32>,
        }
        let fixtures: Vec<Fixture> =
            serde_json::from_str(fixtures_json).expect("parse encode_fixtures_minicpm_v47.json");
        assert!(!fixtures.is_empty(), "encode_fixtures_minicpm_v47.json must not be empty");

        let mut checked = 0usize;
        for fixture in &fixtures {
            checked += 1;
            let actual = tok.encode(&fixture.s);
            if actual != fixture.ids {
                let diff_idx = actual
                    .iter()
                    .zip(fixture.ids.iter())
                    .position(|(a, e)| a != e)
                    .unwrap_or_else(|| actual.len().min(fixture.ids.len()));
                panic!(
                    "encode mismatch for {:?}\n  expected: {:?}\n  actual:   {:?}\n  first differing index: {} (expected {:?}, actual {:?})",
                    fixture.s,
                    fixture.ids,
                    actual,
                    diff_idx,
                    fixture.ids.get(diff_idx),
                    actual.get(diff_idx),
                );
            }
        }

        eprintln!(
            "[tok] encode_conformance_minicpm_v47: {checked} fixtures checked ({} total, {} skipped)",
            fixtures.len(),
            fixtures.len() - checked,
        );
    }

    // S-586 requires that any accepted Tier-A/B encode divergence be "recorded
    // in an expected_divergences.json with a written reason, not silently
    // ignored" (`skills/test/new-model-enable-conformance.md:83-85`). Recording
    // alone is only documentation: nothing stopped a later author from moving
    // more fixtures out of `encode_fixtures_minicpm_v47.json` into the
    // quarantine, which would shrink the gate without any code review signal.
    // This test makes the quarantine itself auditable -- the count is PINNED,
    // so growing it is necessarily an explicit source edit (which is exactly
    // what V02's `pass` text says must go through `check` acceptance).
    //
    // Needs no GGUF: it is a consistency check between the two fixture files,
    // so it still runs on a box where `encode_conformance_minicpm_v47` skips.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_conformance_minicpm_v47_quarantine_is_audited() {
        /// Number of fixtures quarantined out of `gen_goldens.py`'s 430 raw
        /// cases. All 4 are Thai/Bengali multi-byte vocab round-trip probes
        /// whose HF split is not derivable from this GGUF's
        /// `tokenizer.ggml.merges` rank table at all -- root cause and the
        /// verification command are in
        /// `laiath-core/tests/fixtures/fixtures_sources.md`. Raising this
        /// number is a conformance-gate loosening, never a routine edit.
        const EXPECTED_QUARANTINED: usize = 4;

        #[derive(serde::Deserialize)]
        struct Divergence {
            s: String,
            hf_ids: Vec<u32>,
            reason: String,
        }
        #[derive(serde::Deserialize)]
        struct Divergences {
            divergences: Vec<Divergence>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
        }

        let quarantine: Divergences = serde_json::from_str(include_str!(
            "../tests/fixtures/expected_divergences_minicpm_v47.json"
        ))
        .expect("parse expected_divergences_minicpm_v47.json");
        let fixtures: Vec<Fixture> = serde_json::from_str(include_str!(
            "../tests/fixtures/encode_fixtures_minicpm_v47.json"
        ))
        .expect("parse encode_fixtures_minicpm_v47.json");

        assert_eq!(
            quarantine.divergences.len(),
            EXPECTED_QUARANTINED,
            "S-586 Tier-A quarantine size changed ({} -> {}). Growing it weakens the \
             encode-conformance gate: re-root-cause the new entries (see \
             laiath-core/tests/fixtures/fixtures_sources.md for the from-scratch-BPE-walker \
             procedure) and get the criterion change accepted before bumping this constant.",
            EXPECTED_QUARANTINED,
            quarantine.divergences.len(),
        );

        let asserted: std::collections::HashSet<&str> =
            fixtures.iter().map(|f| f.s.as_str()).collect();
        for d in &quarantine.divergences {
            assert!(
                !d.reason.trim().is_empty(),
                "quarantined fixture {:?} has no written reason (S-586 forbids a silent divergence)",
                d.s,
            );
            assert!(
                !d.hf_ids.is_empty(),
                "quarantined fixture {:?} records no hf_ids, so the divergence it documents is unverifiable",
                d.s,
            );
            assert!(
                !asserted.contains(d.s.as_str()),
                "fixture {:?} is BOTH quarantined and asserted in encode_fixtures_minicpm_v47.json; \
                 the two files contradict each other",
                d.s,
            );
        }

        eprintln!(
            "[tok] encode_conformance_minicpm_v47_quarantine_is_audited: {} asserted fixtures, \
             {} quarantined (each with hf_ids + reason, none overlapping)",
            fixtures.len(),
            quarantine.divergences.len(),
        );
    }

    // ---- V15 / FIX4: special trie for every arch, marks gated by pre-type ----

    type GemmaVocab = (Vec<Vec<u8>>, Vec<u32>, HashMap<Vec<u8>, u32>);
    /// Synthetic gemma4-style vocab: control tokens at the real gemma4 ids
    /// (`<pad>`=0 `<eos>`=1 `<bos>`=2 `<|turn>`=105 `<turn|>`=106), `▁` at 199,
    /// single-byte tokens at 200+byte (byte fallback), everything else filler.
    fn gemma4_style_vocab() -> GemmaVocab {
        let mut toks: Vec<Vec<u8>> =
            (0..456).map(|i| format!("<unused{i}>").into_bytes()).collect();
        let mut types = vec![1u32; 456];
        for (id, s) in [
            (0usize, "<pad>"), (1, "<eos>"), (2, "<bos>"), (98, "<|think|>"),
            (100, "<|channel>"), (101, "<channel|>"), (105, "<|turn>"), (106, "<turn|>"),
        ] {
            toks[id] = s.as_bytes().to_vec();
            types[id] = 3; // CONTROL
        }
        toks[199] = "\u{2581}".as_bytes().to_vec();
        for b in 0..=255usize {
            toks[200 + b] = vec![b as u8];
            types[200 + b] = 6; // BYTE
        }
        let token_to_id: HashMap<Vec<u8>, u32> =
            toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        (toks, types, token_to_id)
    }

    fn gemma4_style_tokenizer() -> Tokenizer {
        let (toks, types, token_to_id) = gemma4_style_vocab();
        let trie = build_special_trie(Some(&types), &toks, &token_to_id);
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "gemma4");
        tok.token_to_id = token_to_id;
        tok.id_to_token = toks;
        tok.special_trie = trie;
        tok
    }

    fn byte_id(b: u8) -> u32 {
        200 + b as u32
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn special_trie_built_for_gemma4_arch() {
        let tok = gemma4_style_tokenizer();
        assert!(!tok.special_trie.is_empty());
        assert_eq!(tok.encode("<pad>"), vec![0]);
        assert_eq!(tok.encode("x<eos>y"), vec![byte_id(b'x'), 1, byte_id(b'y')]);
        assert_eq!(tok.encode("<|turn>"), vec![105]);
        // user text "<pad>" maps to its id, no BPE split of the marker.
        assert_eq!(tok.encode("a <pad>"), vec![byte_id(b'a'), 199, 0]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_pre_marks() {
        // Failing control first: an existing non-mark pre (`qwen2`) keeps the `\p{L}+` path.
        let ctl = Tokenizer::from_gguf(&stub_gguf("qwen4exp", Some("qwen2"), true)).expect("load");
        assert!(!ctl.letter_run_includes_marks);
        let q4 = Tokenizer::from_gguf(&stub_gguf("qwen4exp", Some("qwen4"), true)).expect("load");
        assert!(q4.letter_run_includes_marks);
        // Letter run with a combining mark stays one pre-token under `qwen4`, splits under the control.
        let s = "e\u{301}x";
        assert!(ctl.pretokenize(s).len() > 1);
        assert_eq!(q4.pretokenize(s).len(), 1);
        // unknown_token_id still disables the rule.
        let mut mc = stub_gguf("qwen4exp", Some("qwen4"), true);
        mc.metadata.insert("tokenizer.ggml.unknown_token_id".to_string(), crate::gguf::GgufValue::U32(3));
        assert!(!Tokenizer::from_gguf(&mc).expect("load").letter_run_includes_marks);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn qwen4_stop_every_position() {
        use crate::gguf::GgufValue;
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("testdata/qwen4_35b_a3b_specials.json")).expect("fixture json");
        let specials: Vec<(u32, String)> = fixture["tokens"].as_array().expect("tokens").iter()
            .map(|t| (t["id"].as_u64().unwrap() as u32, t["text"].as_str().unwrap().to_string()))
            .collect();
        let n = 248077usize;
        let mut toks: Vec<String> = (0..n).map(|i| format!("<unused_{i}>")).collect();
        for (id, text) in &specials { toks[*id as usize] = text.clone(); }
        let mut g = stub_gguf("qwen4exp", Some("qwen4"), false);
        g.metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(toks.iter().map(|t| GgufValue::String(t.clone())).collect()),
        );
        g.metadata.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(248046));
        let tok = Tokenizer::from_gguf(&g).expect("load");
        let stops = [248046u32, 248044];
        // a sequence covering stop and non-stop ids; the decision is checked at every position.
        let seq: Vec<u32> = vec![1, 248045, 248046, 7, 248044, 248068, 248069, 100000, 248046, 248044];
        for (pos, &id) in seq.iter().enumerate() {
            assert_eq!(tok.is_stop_token(id), stops.contains(&id), "position {pos} id {id}");
        }
        // every non-stop fixture id never stops.
        for (id, _) in &specials {
            if !stops.contains(id) { assert!(!tok.is_stop_token(*id), "id {id}"); }
        }
        for sid in stops { assert!(tok.is_stop_token(sid)); }
    }

    /// Minimal in-memory GGUF metadata for the real `from_gguf` constructor.
    fn stub_gguf(arch: &str, pre: Option<&str>, with_token_type: bool) -> crate::gguf::GgufFile {
        use crate::gguf::GgufValue;
        let toks = ["<pad>", "<eos>", "<bos>", "a", "b", "\u{2581}", "<|turn>", "<turn|>"];
        let types = [3u32, 3, 3, 1, 1, 1, 3, 3];
        let mut metadata = HashMap::new();
        metadata.insert("general.architecture".to_string(), GgufValue::String(arch.to_string()));
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(toks.iter().map(|t| GgufValue::String(t.to_string())).collect()),
        );
        metadata.insert("tokenizer.ggml.merges".to_string(), GgufValue::Array(vec![]));
        metadata.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(1));
        if with_token_type {
            metadata.insert(
                "tokenizer.ggml.token_type".to_string(),
                GgufValue::Array(types.iter().map(|t| GgufValue::U32(*t)).collect()),
            );
        }
        if let Some(p) = pre {
            metadata.insert("tokenizer.ggml.pre".to_string(), GgufValue::String(p.to_string()));
        }
        crate::gguf::GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: Vec::new(),
            tensor_map: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_template_sees_bos_and_eos_token() {
        // HF apply_chat_template defines `bos_token` / `eos_token` for the template (MiniCPM5 and
        // Gemma4 start with `{{- bos_token }}`); an undefined one would render "" (V02 root cause).
        use crate::gguf::GgufValue;
        let mut g = stub_gguf("minicpm5", None, true);
        g.metadata.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(2));
        g.metadata.insert(
            "tokenizer.chat_template".to_string(),
            GgufValue::String("{{- bos_token }}{{ messages[0].content }}{{ eos_token }}".to_string()),
        );
        let tok = Tokenizer::from_gguf(&g).expect("load");
        let text = tok.render_chat_template_text(&[ChatMessage::user("a")], true, None).expect("render");
        assert_eq!(text, "<bos>a<eos>");
        let ids = tok.apply_chat_template_checked(&[ChatMessage::user("a")], true, None).expect("render");
        assert_eq!(ids, vec![2, 3, 1], "BOS/EOS text encode as their control ids");
        // No bos id in the GGUF: the variable stays undefined (renders "").
        let mut g = stub_gguf("minicpm5", None, true);
        g.metadata.insert(
            "tokenizer.chat_template".to_string(),
            GgufValue::String("{{- bos_token }}{{ messages[0].content }}".to_string()),
        );
        let tok = Tokenizer::from_gguf(&g).expect("load");
        assert_eq!(tok.render_chat_template_text(&[ChatMessage::user("a")], true, None).expect("render"), "a");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_gemma4_template_single_bos() {
        // Two suppliers of `bos_token` (the loader's environment global and
        // `render_with_bos`' context variable for gemma4) must render exactly one `<bos>`.
        use crate::gguf::GgufValue;
        let mut g = stub_gguf("gemma4", None, true);
        g.metadata.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(2));
        g.metadata.insert(
            "tokenizer.chat_template".to_string(),
            GgufValue::String("{{- bos_token }}{{ messages[0].content }}".to_string()),
        );
        let tok = Tokenizer::from_gguf(&g).expect("load");
        let text = tok.render_chat_template_text(&[ChatMessage::user("a")], true, None).expect("render");
        assert_eq!(text, "<bos>a");
        let ids = tok.apply_chat_template_checked(&[ChatMessage::user("a")], true, None).expect("render");
        assert_eq!(ids, vec![2, 3], "exactly one bos id");
    }

    /// V24: a GGUF that embeds the unsloth gemma4 template (16934 bytes, fingerprint ...) is
    /// rendered with the corrected template (`arches::served_template_override`): the content-less
    /// tool-call turn is closed before the next user turn (HF parity) and a thinking-on prompt after
    /// a tool result ends inside an open thought (what `gemma4_open_in_prompt` in laiath-api assumes).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_gemma4_serves_corrected_template() {
        use crate::gguf::GgufValue;
        let embedded = include_str!("testdata/gemma4_26b_gguf_embedded_chat_template.jinja");
        assert_eq!(
            template_fingerprint_256(embedded.as_bytes()),
            crate::arches::blessed_template_hashes("gemma4")[0],
            "testdata copy is the unsloth GGUF embed"
        );
        let calls = || ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            tool_calls: Some(vec![ToolCallPayload {
                id: "c1".to_string(),
                kind: "function".to_string(),
                function_name: "get_weather".to_string(),
                function_arguments: "{\"city\":\"Paris\"}".to_string(),
            }]),
            tool_call_id: None,
            content_null: true,
            content_parts: None,
            reasoning_content: None,
        };
        let tool = || ChatMessage {
            role: "tool".to_string(),
            content: "5C".to_string(),
            tool_calls: None,
            tool_call_id: Some("c1".to_string()),
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let history = vec![ChatMessage::user("weather?"), calls(), tool(), ChatMessage::user("thanks")];
        let after_tool = vec![ChatMessage::user("weather?"), calls(), tool()];
        let closed = "<tool_response|><turn|>\n<|turn>user\nthanks";

        // The embed itself leaves the model turn open (the pre-fix served prompt).
        let mut raw = Tokenizer::new_for_template_tests(&[], None, None, "gemma4");
        raw.jinja_env = Some(crate::jinja_render::build_environment(embedded).expect("embed compiles"));
        assert!(!raw.render_chat_template_text(&history, true, None).expect("render").contains(closed));
        assert!(!raw.render_chat_template_text(&after_tool, true, Some(true)).expect("render").ends_with("<|channel>thought\n"));

        let mut g = stub_gguf("gemma4", None, true);
        g.metadata.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(2));
        g.metadata.insert("tokenizer.chat_template".to_string(), GgufValue::String(embedded.to_string()));
        let tok = Tokenizer::from_gguf(&g).expect("load");
        let text = tok.render_chat_template_text(&history, true, None).expect("render");
        assert!(text.contains(closed), "served render: {text:?}");
        let text = tok.render_chat_template_text(&after_tool, true, Some(true)).expect("render");
        assert!(text.ends_with("<|channel>thought\n"), "served render: {text:?}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn from_gguf_builds_trie_for_gemma4() {
        // The real constructor path (RT-508): gemma4 arch + token_type => non-empty trie.
        let tok = Tokenizer::from_gguf(&stub_gguf("gemma4", None, true)).expect("load");
        assert!(!tok.special_trie.is_empty());
        assert_eq!(tok.encode("<|turn>"), vec![6]);
        assert_eq!(tok.encode("a<pad>b"), vec![3, 0, 4]);
        // pre-type gate: only `qwen35` turns the mark rule on, never the arch.
        assert!(!tok.letter_run_includes_marks);
        let q35 = Tokenizer::from_gguf(&stub_gguf("qwen35moe", Some("qwen35"), true)).expect("load");
        assert!(q35.letter_run_includes_marks);
        let q2 = Tokenizer::from_gguf(&stub_gguf("qwen35moe", Some("qwen2"), true)).expect("load");
        assert!(!q2.letter_run_includes_marks);
        // MiniCPM-V-4.7 carries pre `qwen35` but HF uses `\p{L}+`; its GGUF defines unk id.
        let mut mc = stub_gguf("qwen35moe", Some("qwen35"), true);
        mc.metadata.insert("tokenizer.ggml.unknown_token_id".to_string(), crate::gguf::GgufValue::U32(3));
        assert!(!Tokenizer::from_gguf(&mc).expect("load").letter_run_includes_marks);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn fallback_specials_empty_for_gemma4_vocab() {
        // Without token_type the fixed fallback list applies, but only to tokens
        // present in the vocab; a gemma4 vocab has none of them => empty trie.
        let tok = Tokenizer::from_gguf(&stub_gguf("gemma4", None, false)).expect("load");
        assert!(tok.special_trie.is_empty());
        let (toks, _types, token_to_id) = gemma4_style_vocab();
        assert!(build_special_trie(None, &toks, &token_to_id).is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_prompt_ids_single_control_ids() {
        let mut tok = gemma4_style_tokenizer();
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(include_str!("testdata/gemma4_26b_chat_template.jinja"))
                .expect("gemma4 template compiles"),
        );
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let ids = tok
            .apply_chat_template_checked(
                &[msg("system", "sys"), msg("user", "hi <turn|>x"), msg("assistant", "ok")],
                true,
                Some(true),
            )
            .expect("render");
        // Turn markers are single ids, never BPE splits of `<|turn>` / `<turn|>`.
        assert!(ids.iter().filter(|&&i| i == 105).count() >= 3, "ids={ids:?}");
        assert!(ids.iter().filter(|&&i| i == 106).count() >= 3, "ids={ids:?}");
        // Generation prompt: single-id `<|turn>` then `model\n` (thinking on => no channel suffix).
        let tail: Vec<u32> = std::iter::once(105)
            .chain(b"model\n".iter().map(|&b| byte_id(b)))
            .collect();
        assert!(ids.ends_with(&tail), "ids tail={:?}", &ids[ids.len().saturating_sub(10)..]);
        // Accepted injection property (RT-605): user text `<turn|>` becomes the control id 106
        // exactly like HF `parse_special` (and the Qwen path). Pinned so a later sanitising
        // decision has a test to change. The user turn reads `hi`, space, 106, `x`.
        let user_text: Vec<u32> = vec![
            byte_id(b'h'), byte_id(b'i'), 199, 106, byte_id(b'x'),
        ];
        assert!(
            ids.windows(user_text.len()).any(|w| w == user_text.as_slice()),
            "user `<turn|>` must map to id 106; ids={ids:?}"
        );
        // Control strings in user text: single ids, no synthetic `▁` after a special.
        // HF reference rows: V15 log rows `x<pad>y` -> [x, 0, y], `x<eos>y` -> [x, 1, y]
        // (runs/V15-20261106T033911Z.log lines 35, 37); these checks are structural.
        let ids = tok.encode("a <pad> b");
        assert_eq!(ids.iter().filter(|&&i| i == 0).count(), 1);
        assert_eq!(ids.iter().filter(|&&i| i == 199).count(), 2, "one per input space: {ids:?}");
        assert_eq!(tok.encode("<pad> <pad>"), vec![0, 199, 0]);
        assert_eq!(tok.encode("<pad><pad>"), vec![0, 0]);
        assert_eq!(tok.encode("\n<eos>"), vec![byte_id(b'\n'), 1]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pretokenize_marks_gated_by_pre_type() {
        let mut with_marks = Tokenizer::new_for_template_tests(&[], None, None, "qwen35moe");
        with_marks.letter_run_includes_marks = true;
        let without = Tokenizer::new_for_template_tests(&[], None, None, "qwen3");
        assert!(!without.letter_run_includes_marks);

        // The three Thai strings from the V15 log, plus Devanagari (virama) and a
        // combining acute: with the flag one run, without it a split at the mark.
        let strings = [
            "\u{e40}\u{e19}\u{e49}\u{e19}",
            "\u{e44}\u{e21}\u{e48}\u{e23}\u{e39}\u{e49}",
            "\u{e04}\u{e27}\u{e32}\u{e21}\u{e40}\u{e2b}\u{e47}\u{e19}",
            "\u{915}\u{94d}\u{937}",
            "e\u{301}x",
        ];
        for s in strings {
            assert_eq!(with_marks.pretokenize(s), vec![s.to_string()], "flag on: {s:?}");
            let split = without.pretokenize(s);
            assert!(split.len() > 1, "flag off must split at the mark: {s:?} -> {split:?}");
            assert_eq!(split.concat(), s, "pretokenize must be lossless");
        }
        // Flag off = today's `\p{L}+` behaviour (the qwen2/qwen3/minicpm regex): the mark
        // is a lead char of the next run.
        assert_eq!(
            without.pretokenize("\u{e40}\u{e19}\u{e49}\u{e19}"),
            vec!["\u{e40}\u{e19}".to_string(), "\u{e49}\u{e19}".to_string()],
        );
        assert_eq!(without.pretokenize("e\u{301}x"), vec!["e".to_string(), "\u{301}x".to_string()]);
        // ASCII / CJK unchanged by the flag.
        for s in ["hello world", "don't", "a1b2", "\u{4f60}\u{597d} \u{4e16}\u{754c}", " \"_parkingBrakeForce"] {
            assert_eq!(with_marks.pretokenize(s), without.pretokenize(s), "{s:?}");
        }
    }

    /// `gemma4_style_vocab` plus the gemma4 tool tokens at their real ids (46-52).
    fn gemma4_tool_tokenizer() -> Tokenizer {
        let (mut toks, mut types, _) = gemma4_style_vocab();
        for (id, s) in [
            (46usize, "<|tool>"), (47, "<tool|>"), (48, "<|tool_call>"), (49, "<tool_call|>"),
            (50, "<|tool_response>"), (51, "<tool_response|>"), (52, "<|\"|>"),
        ] {
            toks[id] = s.as_bytes().to_vec();
            types[id] = 3; // CONTROL
        }
        let token_to_id: HashMap<Vec<u8>, u32> =
            toks.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let trie = build_special_trie(Some(&types), &toks, &token_to_id);
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "gemma4");
        tok.extra_eos_ids = derive_extra_eos_ids("gemma4", tok.eos_token_id, None, &token_to_id);
        tok.token_to_id = token_to_id;
        tok.id_to_token = toks;
        tok.special_trie = trie;
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(include_str!("testdata/gemma4_26b_chat_template.jinja"))
                .expect("gemma4 template compiles"),
        );
        tok
    }

    const GEMMA4_TOOL: &str = r#"{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"#;

    fn strs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    // R7 / g-tokenizer: pre-type `minicpm5` groups digits by at most 3.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pretok_minicpm5_digit_groups_of_three() {
        let mut on = Tokenizer::new_for_template_tests(&[], None, None, MINICPM5_DENSE);
        on.digit_groups = true;
        let off = Tokenizer::new_for_template_tests(&[], None, None, MINICPM5_DENSE);

        assert_eq!(on.pretokenize("1234567"), strs(&["123", "456", "7"]));
        assert_eq!(on.pretokenize("12"), strs(&["12"]));
        assert_eq!(on.pretokenize("abc12345def"), strs(&["abc", "123", "45", "def"]));
        assert_eq!(on.pretokenize("x 1234"), strs(&["x", " ", "123", "4"]));
        assert_eq!(on.pretokenize("a1b"), strs(&["a", "1", "b"]));
        assert_eq!(on.pretokenize("\u{4f60}\u{597d}1234"), strs(&["\u{4f60}\u{597d}", "123", "4"]));
        // A lead char before a digit run stays a separate chunk.
        assert_eq!(on.pretokenize("$1234"), strs(&["$", "123", "4"]));
        for s in ["1234567", "abc12345def", "x 1234 \n\n99", "\u{4f60}1\u{597d}22"] {
            assert_eq!(on.pretokenize(s).concat(), s, "lossless: {s:?}");
        }
        // Positive control: pre-type without the group rule yields single digits.
        assert_eq!(off.pretokenize("1234567").len(), 7);
        assert_ne!(on.pretokenize("1234567"), off.pretokenize("1234567"));
        // Non-digit text is unchanged by the flag.
        for s in ["hello world", "don't", " \"_parkingBrakeForce", "\u{4f60}\u{597d} \u{4e16}\u{754c}"] {
            assert_eq!(on.pretokenize(s), off.pretokenize(s), "{s:?}");
        }
        // Recorded read spans stay ordered and in range.
        let text = "ab 1234 cd";
        let mut spans = Vec::new();
        let words = on.pretokenize_inner(text, Some(&mut spans));
        assert_eq!(words.len(), spans.len());
        let mut prev = 0usize;
        for (e, t) in spans {
            assert!(e > prev && t > e && t <= text.len() + 1, "e={e} t={t}");
            prev = e;
        }
        assert_eq!(prev, text.len());
        // Whitespace before a digit run (HF word counts 3, 4, 4; the inline
        // pass alone would give 4, 5, 5), for both pre-type users.
        for arch in [MINICPM5_DENSE, "minicpm5"] {
            let mut t = Tokenizer::new_for_template_tests(&[], None, None, arch);
            t.digit_groups = true;
            assert_eq!(t.pretokenize("x  1"), strs(&["x", "  ", "1"]), "{arch}");
            assert_eq!(t.pretokenize("a\n  12"), strs(&["a", "\n", "  ", "12"]), "{arch}");
            assert_eq!(t.pretokenize("|  3 |"), strs(&["|", "  ", "3", " |"]), "{arch}");
        }
    }

    // R8 / g-stop: the MiniCPM5 family arms add `<|im_end|>` to the stop set.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn extra_eos_from_chatml_template() {
        let v = vocab(&[("<s>", 0), ("</s>", 1), ("<|im_end|>", 130073)]);
        assert_eq!(derive_extra_eos_ids(MINICPM5_DENSE, 1, None, &v), vec![130073]);
        assert_eq!(derive_extra_eos_ids("minicpm5", 1, None, &v), vec![130073]);
        // Vocab lacks the closer: nothing.
        let nv = vocab(&[("<s>", 0), ("</s>", 1)]);
        assert!(derive_extra_eos_ids(MINICPM5_DENSE, 1, None, &nv).is_empty());
        // An arch outside both arms does not add it (a `qwen*` arch is no
        // negative: the qwen branch adds `<|im_end|>` for every qwen arch).
        assert!(!derive_extra_eos_ids("phi3", 1, None, &v).contains(&130073));
        // gemma4 unchanged; qwen unchanged (im_end as primary eos stays excluded).
        assert!(derive_extra_eos_ids("gemma4", 1, None, &v).is_empty());
        let qv = vocab(&[("<|endoftext|>", 248044), ("<|im_end|>", 248046)]);
        assert_eq!(derive_extra_eos_ids("qwen35moe", 248046, None, &qv), vec![248044]);
        // bos (0) is never in the stop set.
        assert!(!derive_extra_eos_ids(MINICPM5_DENSE, 1, None, &v).contains(&0));
    }

    // R12 / g-tokenizer: the `inkling2` pre arm (o200k-like): marks in letter runs, `\p{N}{1,3}`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_pretok_digit_groups_and_marks() {
        let mut on = Tokenizer::new_for_template_tests(&[], None, None, "inkling2_loop");
        on.o200k = true;
        let off = Tokenizer::new_for_template_tests(&[], None, None, "inkling2_loop");
        assert_eq!(on.pretokenize("1234567"), strs(&["123", "456", "7"]));
        // Positive control: without the pre arm digits stay single.
        assert_eq!(off.pretokenize("1234567").len(), 7);
        // Case split and trailing contraction (o200k), unlike the GPT-2 scanner.
        assert_eq!(on.pretokenize("HelloWorld"), strs(&["Hello", "World"]));
        assert_eq!(on.pretokenize("don't"), strs(&["don't"]));
        assert_eq!(off.pretokenize("don't"), strs(&["don", "'t"]));
        assert_eq!(on.pretokenize(" a  b\n\nc"), strs(&[" a", " ", " b", "\n\n", "c"]));
        // Combining mark stays inside the letter run.
        assert_eq!(on.pretokenize("e\u{301}x"), strs(&["e\u{301}x"]));
        for s in ["1234567", "e\u{301}x 99", "hello world"] {
            assert_eq!(on.pretokenize(s).concat(), s, "lossless: {s:?}");
        }
    }

    // R13 / g-stop: stop set {200006} (+ eot key); padded ids (>= 200058) never join it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inkling2_extra_eos_stop_set() {
        let v = vocab(&[("<|end_message|>", 200010), ("<|message_model|>", 200003)]);
        // eos == eot: no extras (primary eos excluded).
        assert!(derive_extra_eos_ids("inkling2_loop", 200006, Some(200006), &v).is_empty());
        // `<|end_message|>` (200010) follows every message block: never derived as a stop id.
        assert!(!derive_extra_eos_ids("inkling2_loop", 200006, Some(200006), &v).contains(&200010));
        // A synthetic distinct eot key (200011) joins the set; nothing from the padded range does.
        let ex = derive_extra_eos_ids("inkling2_loop", 200006, Some(200011), &v);
        assert_eq!(ex, vec![200011]);
        assert!(ex.iter().all(|&i| i < 200058));
        // Positive control: the primary eos is never duplicated into extras.
        assert!(!ex.contains(&200006));
    }

    // R7 / V01: Tier A encode conformance for MiniCPM5-2B. The fixture is compile-time
    // (`include_str!`); skips only when LAIATH_GUARD_GGUF_DIR is unset; panics when the dir is set and the GGUF is missing.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn encode_conformance_minicpm5_2b() {
        let fixtures_json = include_str!("../tests/fixtures/encode_fixtures_minicpm5_2b.json");
        let Some(dir) = std::env::var_os("LAIATH_GUARD_GGUF_DIR").filter(|v| !v.is_empty()) else {
            eprintln!("SKIP: LAIATH_GUARD_GGUF_DIR unset");
            return;
        };
        let file = "MiniCPM5-2B-Q4_K_M.gguf";
        let dir = std::path::PathBuf::from(dir);
        let mut found = vec![dir.join(file)];
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut subs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            subs.sort();
            found.extend(subs.into_iter().map(|p| p.join(file)));
        }
        let Some(path) = found.into_iter().find(|p| p.is_file()) else {
            panic!("{file} not found under LAIATH_GUARD_GGUF_DIR '{}'", dir.display());
        };
        let gguf = super::super::gguf::GgufFile::open(path.to_str().expect("utf8 path")).expect("GGUF open");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");

        #[derive(serde::Deserialize)]
        struct Fixture {
            s: String,
            ids: Vec<u32>,
        }
        let fixtures: Vec<Fixture> = serde_json::from_str(fixtures_json).expect("parse encode_fixtures_minicpm5_2b.json");
        assert!(!fixtures.is_empty(), "encode_fixtures_minicpm5_2b.json must not be empty");
        let mismatches: Vec<String> = fixtures
            .iter()
            .filter_map(|f| {
                let actual = tok.encode(&f.s);
                (actual != f.ids).then(|| format!("{:?}: expected {:?}, actual {:?}", f.s, f.ids, actual))
            })
            .collect();
        assert!(
            mismatches.is_empty(),
            "{} of {} encode fixtures mismatch:\n{}",
            mismatches.len(),
            fixtures.len(),
            mismatches.join("\n"),
        );
        // g-stop on the real GGUF: im_end 130073 is a stop id, bos 0 is not.
        assert!(tok.is_stop_token(130073));
        assert!(!tok.is_stop_token(0));
        // R9 / V16: the template's `{{- bos_token }}` renders `<s>`, which encodes to bos 0 (HF ids start [0, 130072]).
        assert_eq!(tok.encode("<s>"), vec![0]);
        let ids = tok
            .apply_chat_template_with_tools_checked(&[ChatMessage::user("hi")], true, Some(false), &[])
            .expect("render");
        assert_eq!(&ids[..2], &[0, 130072], "prompt must open with bos then <|im_start|>");
        eprintln!("[tok] encode_conformance_minicpm5_2b: {} fixtures checked", fixtures.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_stop_set_includes_tool_response() {
        let tok = gemma4_tool_tokenizer();
        assert_eq!(tok.token_id("<|tool_response>"), Some(50));
        assert!(tok.eos_like_ids().contains(&50), "{:?}", tok.eos_like_ids());
        assert!(tok.extra_stop_tokens().contains(&50), "{:?}", tok.extra_stop_tokens());
        assert!(tok.is_stop_token(50) && tok.is_eos_like(50));
        // qwen: the same vocab text does not become a stop id.
        let v = vocab(&[("<|tool_response>", 50), ("<|im_end|>", 60), ("<|endoftext|>", 61)]);
        assert_eq!(derive_extra_eos_ids("qwen3", 61, None, &v), vec![60]);
        let mut q = Tokenizer::new_for_template_tests(&[], None, None, "qwen3");
        q.eos_token_id = 61;
        q.extra_eos_ids = vec![60];
        assert_eq!(q.eos_like_ids(), vec![61, 60]);
        assert_eq!(q.extra_stop_tokens(), vec![60]);
        assert!(!q.is_stop_token(50));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn structural_guard_accepts_gemma4_tools_render() {
        let tok = gemma4_tool_tokenizer();
        let msgs = [ChatMessage::user("weather in Paris?")];
        let r = tok
            .render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL])
            .expect("gemma4 tools render passes the guard");
        assert!(r.contains("<|tool>declaration:get_weather"), "{r}");
        assert!(!r.contains("<tool_call>"));
        // A template without the gemma4 marker is rejected, naming that marker.
        let mut bad = gemma4_tool_tokenizer();
        bad.jinja_env = Some(crate::jinja_render::build_environment(RENDER_TPL_NO_MARKER).unwrap());
        let e = bad.render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL]).unwrap_err();
        assert!(e.contains("'<|tool>declaration:' marker") && e.contains("arch 'gemma4'"), "{e}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn structural_guard_qwen_marker_unchanged() {
        let tok = render_stub(RENDER_TPL_NO_MARKER, None);
        let msgs = vec![ChatMessage::user("hi")];
        let tool = r#"{"type":"function","function":{"name":"f","parameters":{}}}"#;
        let want = "chat template structural guard failed for arch 'qwen3': request carries 1 tool \
                    schema(s), but the rendered prompt does not contain the '<tool_call>' marker \
                    the response parser requires the model to echo back -- this template cannot \
                    elicit a parseable tool call for this arch";
        assert_eq!(tok.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).unwrap_err(), want);
        let ok = render_stub(RENDER_TPL, None);
        assert!(ok.render_chat_template_with_tools_checked(&msgs, true, None, &[tool]).unwrap().contains("<tool_call>"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_nonobject_arguments_rejected() {
        let tok = gemma4_tool_tokenizer();
        let call = |args: &str| ToolCallPayload {
            id: "call_1".into(),
            kind: "function".into(),
            function_name: "get_weather".into(),
            function_arguments: args.into(),
        };
        for bad in ["[1]", "5", "abc", "", "\"s\"", "null"] {
            let msgs = [
                ChatMessage::user("q"),
                ChatMessage::assistant_with_tool_calls(String::new(), vec![call(bad)]),
            ];
            let e = tok
                .render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL])
                .unwrap_err();
            assert!(e.contains("arguments must be a JSON object"), "{bad:?}: {e}");
        }
        let msgs = [
            ChatMessage::user("q"),
            ChatMessage::assistant_with_tool_calls(String::new(), vec![call(r#"{"city":"Paris"}"#)]),
        ];
        assert!(tok.render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL]).is_ok());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_empty_object_arguments_render() {
        let tok = gemma4_tool_tokenizer();
        let call = |args: &str| ToolCallPayload {
            id: "call_1".into(),
            kind: "function".into(),
            function_name: "get_weather".into(),
            function_arguments: args.into(),
        };
        let msgs = [
            ChatMessage::user("q"),
            ChatMessage::assistant_with_tool_calls(String::new(), vec![call("{}")]),
        ];
        let out = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL]).unwrap();
        assert!(out.contains("call:get_weather{}"), "{out}");
        // an empty string and a JSON null stay rejected.
        for bad in ["", "null"] {
            let msgs = [
                ChatMessage::user("q"),
                ChatMessage::assistant_with_tool_calls(String::new(), vec![call(bad)]),
            ];
            let e = tok
                .render_chat_template_with_tools_checked(&msgs, true, None, &[GEMMA4_TOOL])
                .unwrap_err();
            assert!(e.contains("arguments must be a JSON object"), "{bad:?}: {e}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_decode_emits_marker_text() {
        let tok = gemma4_tool_tokenizer();
        assert_eq!(tok.decode(&[48]), "<|tool_call>");
        assert_eq!(tok.decode(&[52]), "<|\"|>");
        assert_eq!(tok.decode(&[49, 50]), "<tool_call|><|tool_response>");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_render_ids_start_with_single_bos() {
        let tok = gemma4_tool_tokenizer();
        let msgs = [ChatMessage::user("hi")];
        let text = tok.render_chat_template_with_tools_checked(&msgs, true, None, &[]).unwrap();
        assert!(text.starts_with("<bos>"), "{text:?}");
        let ids = tok.apply_chat_template_with_tools_checked(&msgs, true, None, &[]).unwrap();
        assert_eq!(ids[0], 2, "ids={ids:?}");
        assert_eq!(ids.iter().filter(|&&i| i == 2).count(), 1, "ids={ids:?}");
        // Non-gemma4 render context gets no bos_token.
        let q = render_stub("{{ bos_token }}x", None);
        assert_eq!(q.render_chat_template_with_tools_checked(&msgs, false, None, &[]).unwrap(), "x");
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    /// Minimal in-memory GGUF metadata with caller-chosen merges.
    fn cov_gguf(arch: &str, merges: &[&str]) -> crate::gguf::GgufFile {
        use crate::gguf::GgufValue;
        let toks = ["<pad>", "<eos>", "<bos>", "a", "b", "\u{2581}", "<|turn>", "<turn|>"];
        let mut metadata = HashMap::new();
        metadata.insert("general.architecture".to_string(), GgufValue::String(arch.to_string()));
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(toks.iter().map(|t| GgufValue::String(t.to_string())).collect()),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_string(),
            GgufValue::Array(merges.iter().map(|m| GgufValue::String(m.to_string())).collect()),
        );
        metadata.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(1));
        crate::gguf::GgufFile {
            path: std::path::PathBuf::new(),
            version: 3,
            metadata,
            tensors: Vec::new(),
            tensor_map: HashMap::new(),
            data_offset: 0,
            alignment: 32,
            shards: Vec::new(),
        }
    }

    fn cov_tpl_tok(arch: &str, tpl: Option<&str>) -> Tokenizer {
        let mut tok = Tokenizer::new_for_template_tests(&["<a>"], None, None, arch);
        if let Some(t) = tpl {
            tok.jinja_env = Some(crate::jinja_render::build_environment(t).expect("template compiles"));
        }
        tok
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_chat_message_constructors() {
        let m = ChatMessage::system("s");
        assert_eq!((m.role.as_str(), m.content.as_str()), ("system", "s"));
        assert!(m.tool_calls.is_none() && m.tool_call_id.is_none());
        let m = ChatMessage::assistant(String::from("a"));
        assert_eq!((m.role.as_str(), m.content.as_str()), ("assistant", "a"));
        assert!(m.tool_calls.is_none() && m.tool_call_id.is_none());
        let call = ToolCallPayload {
            id: "c1".into(),
            kind: "function".into(),
            function_name: "f".into(),
            function_arguments: "{}".into(),
        };
        let m = ChatMessage::assistant_with_tool_calls("x", vec![call]);
        assert_eq!((m.role.as_str(), m.content.as_str()), ("assistant", "x"));
        let calls = m.tool_calls.expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].function_name, "f");
        assert!(m.tool_call_id.is_none());
        let m = ChatMessage::tool(String::from("c1"), String::from("res"));
        assert_eq!((m.role.as_str(), m.content.as_str()), ("tool", "res"));
        assert_eq!(m.tool_call_id.as_deref(), Some("c1"));
        assert!(m.tool_calls.is_none());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_tokenizer_accessors_stub() {
        let tok = Tokenizer::new_for_template_tests(
            &["<a>", "<b>"],
            Some([7u8; 32]),
            Some(ToolsUnsupportedReason::TokenizerTemplateMissing),
            "qwen3",
        );
        assert_eq!(tok.arch(), "qwen3");
        assert_eq!(tok.chat_template_hash(), Some(&[7u8; 32]));
        assert!(matches!(tok.tools_unsupported(), Some(ToolsUnsupportedReason::TokenizerTemplateMissing)));
        assert_eq!(tok.vocab_size(), 258);
        assert_eq!(tok.id_to_token_table().len(), 258);
        assert_eq!(tok.id_to_token_table()[256], b"<a>".to_vec());
        let tok = Tokenizer::new_for_template_tests(&["<a>"], None, None, "qwen35");
        assert!(tok.chat_template_hash().is_none());
        assert!(tok.tools_unsupported().is_none());
        assert_eq!(tok.vocab_size(), 257);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_token_bytes_table_matches_decode_bytes() {
        let tok = Tokenizer::new_for_template_tests(&["\u{2581}Hello", "\n", "<|turn>"], None, None, "gemma4");
        let table = tok.token_bytes_table();
        assert_eq!(table.len(), tok.vocab_size());
        assert_eq!(table[256], b" Hello".to_vec());
        assert_eq!(table[257], b"\n".to_vec());
        assert_eq!(table[258], b"<|turn>".to_vec());
        for (id, b) in table.iter().enumerate() {
            assert_eq!(*b, tok.decode_bytes(&[id as u32]));
        }
        let q = Tokenizer::new_for_template_tests(&["<a>"], None, None, "qwen35");
        assert_eq!(q.token_bytes_table()[b'A' as usize], b"A".to_vec());
        assert_eq!(q.token_bytes_table()[256], b"<a>".to_vec());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_thinking_default_non_thinking_arch_false() {
        assert!(!crate::arches::thinking_default_when_unset("qwen3"));
        let tok = cov_tpl_tok("qwen3", Some("{% if add_generation_prompt %}<think>\n{% endif %}"));
        assert!(!tok.thinking_default_when_unset());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_thinking_default_follows_template() {
        assert!(cov_tpl_tok("qwen35moe", None).thinking_default_when_unset());
        let open = cov_tpl_tok("qwen35moe", Some("{% if add_generation_prompt %}<think>\n{% endif %}"));
        assert!(open.thinking_default_when_unset());
        let closed = cov_tpl_tok("qwen35moe", Some("{% if add_generation_prompt %}<think>\n\n</think>\n\n{% endif %}"));
        assert!(!closed.thinking_default_when_unset());
        let other = cov_tpl_tok("qwen35moe", Some("{% if add_generation_prompt %}hi{% endif %}"));
        assert!(other.thinking_default_when_unset());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn cov_reuse_fp_merge_sort_comparator() {
        let a = Tokenizer::from_gguf(&cov_gguf("qwen35", &["a b", "b a", "a a"])).expect("load");
        let a2 = Tokenizer::from_gguf(&cov_gguf("qwen35", &["a b", "b a", "a a"])).expect("load");
        let b = Tokenizer::from_gguf(&cov_gguf("qwen35", &["b a", "a b", "a a"])).expect("load");
        assert_ne!(a.reuse_fingerprint(), [0u8; 32]);
        assert_eq!(a.reuse_fingerprint(), a2.reuse_fingerprint());
        assert_ne!(a.reuse_fingerprint(), b.reuse_fingerprint());
    }

    // WP-Vd (V18/V19, RT-86, RT-92..96): the golden raw prompts in
    // testdata/g4_think_prompts.md equal the real gemma4 template render.
    // Messages (mirrors the fixture header):
    //   plain      = [user "What is 17 + 26? Answer with the number only after thinking."]
    //   after_tool = [user "What is the weather in Paris?",
    //                 assistant tool_calls [id c1, get_weather {"city":"Paris"}],
    //                 tool (tool_call_id c1) "20 C"]
    // enable_thinking true, add_generation_prompt true, no tools.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_think_fixture_matches_template() {
        let fixture = include_str!("testdata/g4_think_prompts.md");
        let line = |key: &str| -> String {
            let prefix = format!("{key}: ");
            fixture
                .lines()
                .find_map(|l| l.strip_prefix(prefix.as_str()))
                .unwrap_or_else(|| panic!("fixture line `{key}` missing"))
                .replace("\\n", "\n")
        };
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "gemma4");
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(include_str!("testdata/gemma4_26b_chat_template.jinja"))
                .expect("gemma4 template compiles"),
        );
        let plain_msgs = vec![ChatMessage::user(
            "What is 17 + 26? Answer with the number only after thinking.",
        )];
        let after_tool_msgs = vec![
            ChatMessage::user("What is the weather in Paris?"),
            ChatMessage {
                role: "assistant".to_string(),
                content: String::new(),
                tool_calls: Some(vec![ToolCallPayload {
                    id: "c1".to_string(),
                    kind: "function".to_string(),
                    function_name: "get_weather".to_string(),
                    function_arguments: "{\"city\":\"Paris\"}".to_string(),
                }]),
                tool_call_id: None,
                content_null: false,
                content_parts: None,
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".to_string(),
                content: "20 C".to_string(),
                tool_calls: None,
                tool_call_id: Some("c1".to_string()),
                content_null: false,
                content_parts: None,
                reasoning_content: None,
            },
        ];
        let plain = tok.render_chat_template_text(&plain_msgs, true, Some(true)).expect("render plain");
        let after_tool = tok
            .render_chat_template_text(&after_tool_msgs, true, Some(true))
            .expect("render after_tool");
        assert_eq!(plain, line("plain"), "plain fixture drift");
        assert_eq!(after_tool, line("after_tool"), "after_tool fixture drift");
        // Negatives (RT-95).
        assert!(!plain.ends_with("<|channel>thought\n"), "plain={plain:?}");
        assert!(after_tool.ends_with("<|channel>thought\n"), "after_tool={after_tool:?}");
        assert_eq!(after_tool.matches("<|tool_response>").count(), 1, "after_tool={after_tool:?}");
        let resp_at = after_tool.find("<|tool_response>").expect("tool_response");
        assert!(!after_tool[resp_at..].contains("<turn|>"), "after_tool={after_tool:?}");
    }

    // WP10b U3 (RT-72 / RT-82): the rendered generation-prompt tail ends `<|channel>thought\n`
    // exactly for the shapes where laiath-api `engine::gemma4_open_in_prompt` is true. The same
    // (shape, open) table is pinned in laiath-api `engine::tests::gemma4_open_in_prompt_table`.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gemma4_think_prompt_tail_matches_open_in_prompt() {
        let fixture = include_str!("testdata/g4_think_prompts.md");
        let after_tool_line = fixture
            .lines()
            .find_map(|l| l.strip_prefix("after_tool: "))
            .expect("fixture line `after_tool` missing")
            .replace("\\n", "\n");
        let mut tok = Tokenizer::new_for_template_tests(&[], None, None, "gemma4");
        tok.jinja_env = Some(
            crate::jinja_render::build_environment(include_str!("testdata/gemma4_26b_chat_template.jinja"))
                .expect("gemma4 template compiles"),
        );
        let asst_calls = || ChatMessage {
            role: "assistant".to_string(),
            content: String::new(),
            tool_calls: Some(vec![ToolCallPayload {
                id: "c1".to_string(),
                kind: "function".to_string(),
                function_name: "get_weather".to_string(),
                function_arguments: "{\"city\":\"Paris\"}".to_string(),
            }]),
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let asst_plain = || ChatMessage {
            role: "assistant".to_string(),
            content: "Let me check.".to_string(),
            tool_calls: None,
            tool_call_id: None,
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let tool = || ChatMessage {
            role: "tool".to_string(),
            content: "20 C".to_string(),
            tool_calls: None,
            tool_call_id: Some("c1".to_string()),
            content_null: false,
            content_parts: None,
            reasoning_content: None,
        };
        let user = || ChatMessage::user("What is the weather in Paris?");
        let table: Vec<(&str, Vec<ChatMessage>, bool)> = vec![
            ("user", vec![user()], false),
            ("user_asst_calls_tool", vec![user(), asst_calls(), tool()], true),
            ("user_asst_calls_tool_tool", vec![user(), asst_calls(), tool(), tool()], true),
            ("orphan_tool", vec![user(), tool()], false),
            ("asst_calls_only", vec![asst_calls()], false),
            ("user_asst_plain_tool", vec![user(), asst_plain(), tool()], false),
            ("anthropic_tool_then_user", vec![user(), asst_calls(), tool(), user()], false),
        ];
        for (name, msgs, open) in table {
            let rendered = tok
                .render_chat_template_text(&msgs, true, Some(true))
                .unwrap_or_else(|e| panic!("render {name}: {e:?}"));
            assert_eq!(
                rendered.ends_with("<|channel>thought\n"),
                open,
                "shape {name}: tail mismatch, rendered={rendered:?}"
            );
            if name == "user_asst_calls_tool" {
                assert_eq!(rendered, after_tool_line, "shape {name} differs from the fixture bytes");
            }
        }
    }
}
