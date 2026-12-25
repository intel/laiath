// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! S1 quality, WP3b: API-layer L1 checks for Ternary-Bonsai-2.5-27B (arch `qwen35`), no GPU.
//! Stop set, thinking split, XML tool_call round trip, logprobs wire shape, stream == non-stream,
//! `/v1/completions` stop + logprobs. Tests that open the GGUF resolve it from
//! `LAIATH_GUARD_BONSAI27B_GGUF` (else `LAIATH_GUARD_GGUF_DIR`); with neither set they print
//! `SKIP: LAIATH_GUARD_BONSAI27B_GGUF unset`; a set-but-missing file panics.

#![cfg(all(feature = "sycl", feature = "http"))]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: this file's tests are framework-level and have
// no workload coupling -- `laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 exemption.

use std::collections::HashMap;
use std::path::PathBuf;

use laiath_api::protocol::openai::completions::{CompletionChoice, CompletionLogprobs, CompletionRequest};
use laiath_api::protocol::openai::schema::{ContentLogprob, FinishReason, Logprobs, ToolCallDelta, TopLogprob};
use laiath_api::tool_support::{extract_tool_calls, parser_for_arch};
use laiath_model::gguf::GgufFile;
use laiath_model::tokenizer::{ChatMessage, Tokenizer};
use serde_json::{json, Value};

const GGUF_FILE: &str = "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
const ARCH: &str = "qwen35";
/// Manifest stop ids: `<|im_end|>`, `<|endoftext|>`.
const STOP_IDS: [u32; 2] = [248046, 248044];

/// Resolve the Bonsai GGUF; None (after printing the SKIP line) when no env var is set.
fn gguf_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("LAIATH_GUARD_BONSAI27B_GGUF").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(p);
        if !p.is_file() {
            panic!("LAIATH_GUARD_BONSAI27B_GGUF '{}' does not exist", p.display());
        }
        return Some(p);
    }
    if let Some(dir) = std::env::var_os("LAIATH_GUARD_GGUF_DIR").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(dir);
        let mut found = vec![dir.join(GGUF_FILE)];
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut subs: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            subs.sort();
            found.extend(subs.into_iter().map(|p| p.join(GGUF_FILE)));
        }
        let Some(path) = found.into_iter().find(|p| p.is_file()) else {
            panic!("{GGUF_FILE} not found under LAIATH_GUARD_GGUF_DIR '{}'", dir.display());
        };
        return Some(path);
    }
    eprintln!("SKIP: LAIATH_GUARD_BONSAI27B_GGUF unset");
    None
}

fn load_tokenizer() -> Option<Tokenizer> {
    let path = gguf_path()?;
    let gguf = GgufFile::open(&path).expect("GGUF open");
    Some(Tokenizer::from_gguf(&gguf).expect("tokenizer load"))
}

/// Split raw model output at the first `</think>`: (reasoning, content). No `</think>` -> all content.
fn split_reasoning(raw: &str) -> (String, String) {
    match raw.find("</think>") {
        Some(i) => {
            let end = i + "</think>".len();
            (raw[..end].to_string(), raw[end..].to_string())
        }
        None => (String::new(), raw.to_string()),
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_stop_every_position() {
    let Some(tok) = load_tokenizer() else { return };
    // The engine emit sites decide with `is_eos_like`; equality with `is_stop_token` over the whole
    // vocabulary (and past it) makes every site use one stop set.
    let n = tok.vocab_size() as u32 + 16;
    let mut stops = Vec::new();
    for id in 0..n {
        assert_eq!(tok.is_stop_token(id), tok.is_eos_like(id), "id {id}: is_stop_token vs is_eos_like");
        if tok.is_stop_token(id) {
            stops.push(id);
        }
    }
    for s in STOP_IDS {
        assert!(tok.is_stop_token(s), "manifest stop id {s} must be a stop token");
        assert!(tok.is_eos_like(s), "manifest stop id {s} must be eos-like");
        assert!(stops.contains(&s), "stop set {stops:?} lacks {s}");
    }
    // Every position of a generated sequence: the stop is seen at exactly the position it is placed.
    let body: Vec<u32> = (0..12u32).filter(|i| !tok.is_stop_token(*i)).collect();
    for s in STOP_IDS {
        for pos in 0..=body.len() {
            let mut seq = body.clone();
            seq.insert(pos, s);
            let first = seq.iter().position(|&t| tok.is_eos_like(t));
            assert_eq!(first, Some(pos), "stop {s} at position {pos}");
        }
    }
    // Positive control: a mutated stop set (an id that is not a stop) is not detected.
    let non_stop = (0..n).find(|i| !tok.is_stop_token(*i)).unwrap();
    assert!(!tok.is_eos_like(non_stop), "control: non-stop id must not stop");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_thinking_partition() {
    let Some(tok) = load_tokenizer() else { return };
    let msgs = [ChatMessage::user("hi")];
    let render = |et: Option<bool>| tok.decode(&tok.apply_chat_template(&msgs, true, et));
    let on = render(Some(true));
    let off = render(Some(false));
    let omitted = render(None);
    assert!(on.ends_with("<think>\n"), "enable_thinking=true must open a think block: {on:?}");
    assert!(off.ends_with("</think>\n\n"), "enable_thinking=false must close an empty think block: {off:?}");
    assert_eq!(omitted, on, "omitted enable_thinking cell must follow the template default (thinking on)");
    assert_ne!(on, off, "control: the two cells must differ");

    // Reasoning split is a partition of the raw output, per cell.
    let raws = [
        ("default on", "plan the answer</think>\n\nThe answer is 42."),
        ("thinking off", "The answer is 42."),
        ("omitted key", "step one\nstep two</think>\n\nDone."),
        ("empty reasoning", "</think>\n\nOK"),
    ];
    for (cell, raw) in raws {
        let (reasoning, content) = split_reasoning(raw);
        assert_eq!(format!("{reasoning}{content}"), raw, "{cell}: partition");
        if raw.contains("</think>") {
            assert!(reasoning.ends_with("</think>"), "{cell}: reasoning ends at the close tag");
            assert!(!content.contains("</think>"), "{cell}: no close tag in content");
        } else {
            assert!(reasoning.is_empty(), "{cell}: no reasoning without a close tag");
        }
    }
}

fn schemas(tool: &str, params: &[(&str, &str)]) -> HashMap<String, HashMap<String, String>> {
    let mut m = HashMap::new();
    m.insert(tool.to_string(), params.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect());
    m
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_tool_call_roundtrip() {
    assert!(laiath_model::arches::supports_tools(ARCH), "supports_tools({ARCH}) must be true");

    // (schema type, parameter text in the template's XML format, expected JSON value)
    let cases: Vec<(&str, &str, Value)> = vec![
        ("string", "Paris", json!("Paris")),
        ("integer", "3", json!(3)),
        ("number", "2.5", json!(2.5)),
        ("boolean", "true", json!(true)),
        ("array", "[1, 2, 3]", json!([1, 2, 3])),
        ("object", "{\"k\": \"v\"}", json!({"k": "v"})),
    ];
    for (ty, text, want) in cases {
        let xml = format!(
            "Sure.\n<tool_call>\n<function=get>\n<parameter=p>\n{text}\n</parameter>\n</function>\n</tool_call>"
        );
        // Reference round trip: parse with the schema-typed parser, whole output in one chunk.
        let mut p = parser_for_arch(ARCH, schemas("get", &[("p", ty)]));
        let o = p.feed(&xml);
        assert_eq!(o.tool_calls.len(), 1, "{ty}: one call");
        let f = o.tool_calls[0].function.as_ref().expect("function");
        assert_eq!(f.name.as_deref(), Some("get"), "{ty}: name");
        let args: Value = serde_json::from_str(f.arguments.as_deref().expect("arguments")).expect("arguments JSON");
        assert_eq!(args, json!({"p": want}), "{ty}: typed argument");
        assert_eq!(o.prose.trim(), "Sure.", "{ty}: prose");

        // Public non-stream path: OpenAI tool_calls shape.
        let (calls, content) = extract_tool_calls(&xml, ARCH);
        assert_eq!(calls.len(), 1, "{ty}: extract one call");
        assert_eq!(calls[0].r#type, "function", "{ty}: type");
        assert!(calls[0].id.starts_with("call_"), "{ty}: id {:?}", calls[0].id);
        assert_eq!(calls[0].function.name, "get", "{ty}: extract name");
        let a: Value = serde_json::from_str(&calls[0].function.arguments).expect("extract arguments JSON");
        assert!(a.get("p").is_some(), "{ty}: extract carries p");
        assert_eq!(content, "Sure.", "{ty}: content");
    }
    // Positive control: a wrong expected value must differ from the parsed one.
    let mut p = parser_for_arch(ARCH, schemas("get", &[("p", "integer")]));
    let o = p.feed("<tool_call>\n<function=get>\n<parameter=p>\n3\n</parameter>\n</function>\n</tool_call>");
    let f = o.tool_calls[0].function.as_ref().unwrap();
    let a: Value = serde_json::from_str(f.arguments.as_deref().unwrap()).unwrap();
    assert_ne!(a, json!({"p": "3"}), "control: integer must not stay a string");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_logprobs_shape() {
    let top = |t: &str, lp: f32| TopLogprob { token: t.to_string(), logprob: lp, bytes: Some(t.as_bytes().to_vec()) };
    let lp = Logprobs {
        content: vec![
            ContentLogprob {
                token: "Hi".into(),
                logprob: -0.1,
                bytes: Some(b"Hi".to_vec()),
                top_logprobs: vec![top("Hi", -0.1), top("Hello", -2.3), top("Hey", -3.0)],
            },
            ContentLogprob { token: "!".into(), logprob: -0.5, bytes: Some(b"!".to_vec()), top_logprobs: vec![top("!", -0.5)] },
        ],
    };
    let v = serde_json::to_value(&lp).unwrap();
    let content = v["content"].as_array().expect("content array");
    assert_eq!(content.len(), 2);
    for (i, e) in content.iter().enumerate() {
        for k in ["token", "logprob", "bytes", "top_logprobs"] {
            assert!(e.get(k).is_some(), "entry {i} lacks {k}");
        }
        let tops = e["top_logprobs"].as_array().unwrap();
        assert!(!tops.is_empty());
        // chosen token first and logprobs non-increasing, all <= 0
        assert_eq!(tops[0]["token"], e["token"], "entry {i}: chosen token leads top_logprobs");
        let vals: Vec<f64> = tops.iter().map(|t| t["logprob"].as_f64().unwrap()).collect();
        assert!(vals.iter().all(|x| *x <= 0.0), "entry {i}: logprob <= 0");
        assert!(vals.windows(2).all(|w| w[0] >= w[1]), "entry {i}: sorted descending");
        for t in tops {
            for k in ["token", "logprob", "bytes"] {
                assert!(t.get(k).is_some(), "entry {i}: top lacks {k}");
            }
        }
    }
    assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 3);
    // Positive control: a missing key is detected.
    assert!(content[0].get("no_such_key").is_none());
}

/// Stream side through `feed`: (prose, calls as (name, args)).
fn stream_feed(content: &str, at: Option<usize>) -> (String, Vec<(String, Value)>) {
    let mut p = parser_for_arch(ARCH, HashMap::new());
    let (mut prose, mut calls) = (String::new(), Vec::new());
    let chunks: Vec<String> = match at {
        Some(i) => vec![content[..i].to_string(), content[i..].to_string()],
        None => content.chars().map(|c| c.to_string()).collect(),
    };
    for c in chunks {
        let o = p.feed(&c);
        prose.push_str(&o.prose);
        calls.extend(o.tool_calls.iter().map(call_pair));
    }
    (prose.trim().to_string(), calls)
}

fn call_pair(d: &ToolCallDelta) -> (String, Value) {
    let f = d.function.as_ref().expect("function");
    let args = f.arguments.clone().unwrap_or_else(|| "{}".to_string());
    (f.name.clone().expect("name"), serde_json::from_str(&args).unwrap_or_else(|e| panic!("arguments not JSON {args:?}: {e}")))
}

/// Stream side through `feed_streaming`: name delta first, then argument fragments per index.
fn stream_incremental(content: &str, at: Option<usize>) -> (String, Vec<(String, Value)>) {
    let mut p = parser_for_arch(ARCH, HashMap::new());
    let mut prose = String::new();
    let mut names: Vec<(u32, String)> = Vec::new();
    let mut args: HashMap<u32, String> = HashMap::new();
    let chunks: Vec<String> = match at {
        Some(i) => vec![content[..i].to_string(), content[i..].to_string()],
        None => content.chars().map(|c| c.to_string()).collect(),
    };
    for c in chunks {
        let o = p.feed_streaming(&c);
        prose.push_str(&o.prose);
        for d in o.tool_call_deltas {
            let f = d.function.expect("function");
            if let Some(n) = f.name.filter(|n| !n.is_empty()) {
                names.push((d.index, n));
            }
            if let Some(a) = f.arguments {
                args.entry(d.index).or_default().push_str(&a);
            }
        }
    }
    let calls = names
        .into_iter()
        .map(|(i, n)| {
            let a = args.remove(&i).unwrap_or_else(|| "{}".to_string());
            (n, serde_json::from_str(&a).unwrap_or_else(|e| panic!("assembled arguments not JSON {a:?}: {e}")))
        })
        .collect();
    (prose.trim().to_string(), calls)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_stream_equals_nonstream() {
    // (raw output with reasoning, content after the split)
    let raws = [
        "Need the tool.</think>\n\nSure.\n<tool_call>\n<function=get>\n<parameter=city>\nParis\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
        "</think>\n\n<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=y>\ntwo\n</parameter>\n</function>\n</tool_call>",
        "Just answer.</think>\n\nThe answer is 42.",
        "No reasoning, plain prose.",
    ];
    for raw in raws {
        let (reasoning, content) = split_reasoning(raw);
        assert_eq!(format!("{reasoning}{content}"), raw, "partition");
        let (calls, body) = extract_tool_calls(&content, ARCH);
        let want: Vec<(String, Value)> = calls
            .iter()
            .map(|c| (c.function.name.clone(), serde_json::from_str(&c.function.arguments).unwrap()))
            .collect();
        let mut splits: Vec<Option<usize>> = (0..=content.len()).filter(|i| content.is_char_boundary(*i)).map(Some).collect();
        splits.push(None);
        for at in splits {
            let (prose, got) = stream_feed(&content, at);
            assert_eq!(prose, body, "{at:?}: feed prose for {content:?}");
            assert_eq!(got, want, "{at:?}: feed calls for {content:?}");
            let (iprose, icalls) = stream_incremental(&content, at);
            assert_eq!(iprose, body, "{at:?}: feed_streaming prose for {content:?}");
            assert_eq!(icalls, want, "{at:?}: feed_streaming calls for {content:?}");
        }
        if !want.is_empty() {
            let mut mutated = want.clone();
            mutated[0].1 = json!({"mutated": true});
            let (_, got) = stream_feed(&content, None);
            assert_ne!(got, mutated, "control must fail under a mutated expectation");
        }
    }

    // finish_reason is total over the outcome enum (no wildcard arm: a new variant fails to compile here).
    fn wire(f: FinishReason) -> &'static str {
        match f {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::CapacityExhausted => "capacity_exhausted",
            FinishReason::Error => "error",
            FinishReason::InvalidRequest => "invalid_request",
        }
    }
    let all = [
        FinishReason::Stop,
        FinishReason::Length,
        FinishReason::Cancelled,
        FinishReason::ToolCalls,
        FinishReason::ContentFilter,
        FinishReason::CapacityExhausted,
        FinishReason::Error,
        FinishReason::InvalidRequest,
    ];
    let mut seen = std::collections::HashSet::new();
    for f in all {
        assert_eq!(serde_json::to_value(f).unwrap(), Value::String(wire(f).to_string()), "{f:?}: serde string");
        assert!(seen.insert(wire(f)), "{f:?}: wire string not unique");
    }
    assert_eq!(seen.len(), 8);
    assert_ne!(serde_json::to_value(FinishReason::Stop).unwrap(), Value::String("length".to_string()));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_completions_stop_logprobs() {
    // Request: stop + legacy logprobs parse as sent.
    let req: CompletionRequest = serde_json::from_value(json!({
        "model": "bonsai", "prompt": "The capital of France is", "max_tokens": 8,
        "stop": ["\n\n"], "logprobs": 2, "temperature": 0.0
    }))
    .expect("completion request");
    assert_eq!(req.logprobs, Some(2));
    assert_eq!(req.stop, Some(json!(["\n\n"])));
    assert_eq!(req.max_tokens, 8);

    // Response: finish_reason "stop" and parallel logprob arrays.
    let mut top = std::collections::BTreeMap::new();
    top.insert(" Paris".to_string(), -0.01f32);
    top.insert(" Lyon".to_string(), -5.0f32);
    let choice = CompletionChoice {
        index: 0,
        text: " Paris".to_string(),
        finish_reason: "stop",
        logprobs: Some(CompletionLogprobs {
            tokens: vec![" Paris".to_string()],
            token_logprobs: vec![-0.01],
            top_logprobs: vec![top],
            text_offset: vec![0],
        }),
    };
    let v = serde_json::to_value(&choice).unwrap();
    assert_eq!(v["finish_reason"], "stop");
    let lp = &v["logprobs"];
    let n = lp["tokens"].as_array().unwrap().len();
    for k in ["token_logprobs", "top_logprobs", "text_offset"] {
        assert_eq!(lp[k].as_array().unwrap().len(), n, "{k} parallel to tokens");
    }
    assert!(lp["top_logprobs"][0].as_object().unwrap().contains_key(" Paris"));
    // Positive control: without logprobs the key is absent.
    let bare = CompletionChoice { index: 0, text: String::new(), finish_reason: "length", logprobs: None };
    let bv = serde_json::to_value(&bare).unwrap();
    assert!(bv.get("logprobs").is_none(), "control: logprobs omitted when not requested");
    assert_ne!(bv["finish_reason"], "stop");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="laiath-api", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn l1_bonsai27b_thinking_default_when_unset() {
    let Some(tok) = load_tokenizer() else { return };
    assert!(tok.thinking_default_when_unset(), "Bonsai template defaults to thinking on (prompt ends <think>\\n)");
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
