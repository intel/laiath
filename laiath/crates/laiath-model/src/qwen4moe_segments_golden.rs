// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Test-only: compare the Qwen4-35B-A3B segment builder with the vendor `Qwen4ChatEncoder.encode`
//! golden (plan.md §40.8, §40.9, WP-ENCODE-GOLD). The golden is generated on the box on every run by
//! `workloads/modelenable/q4m_seg_golden.py` and read from `LAIATH_Q4M_SEG_GOLDEN`; nothing generated is committed.

use crate::qwen4moe_segments::qwen4moe_segments;
use crate::tokenizer::*;
use serde_json::Value;

/// The 18 grid rows of `tools/tok-conformance/corpus_qwen4_seg_grid.jsonl`: (name, expect).
const GRID: &[(&str, &str)] = &[
    ("json-tool-result", "match"),
    ("json-array-tool-result", "match"),
    ("tool-result-trailing-nl", "match"),
    ("tool-result-leading-nl", "match"),
    ("parallel-nonstring-args", "match"),
    ("fold-reasoning-call", "match"),
    ("developer-msg", "match"),
    ("two-tools", "match"),
    ("tool-desc-specials", "match"),
    ("arg-specials", "match"),
    ("effort-xhigh", "match"),
    ("effort-low", "match"),
    ("effort-off", "match"),
    ("thinking-off", "match"),
    ("thinking-true-effort-off", "reject"),
    ("multipart-user", "diverge"),
    ("multipart-tool", "diverge"),
    ("assistant-edge-x1c", "diverge"),
];

fn golden() -> Value {
    let path = std::env::var("LAIATH_Q4M_SEG_GOLDEN")
        .unwrap_or_else(|_| panic!("LAIATH_Q4M_SEG_GOLDEN is not set: a skip is not a pass"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read golden {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("golden {path} is not JSON: {e}"))
}

fn rows(g: &Value) -> &Vec<Value> {
    g["rows"].as_array().expect("golden rows")
}

fn check_rows(g: &Value) {
    let rs = rows(g);
    let name = |r: &Value| r["name"].as_str().unwrap_or("").to_string();
    let corpus = rs.iter().filter(|r| name(r).starts_with("corpus-")).count();
    assert_eq!(corpus, 100, "golden must hold 100 corpus rows");
    let rejected_corpus: Vec<String> = rs
        .iter()
        .filter(|r| name(r).starts_with("corpus-") && r.get("rejected").is_some())
        .map(name)
        .collect();
    assert_eq!(rejected_corpus, vec!["corpus-87".to_string()], "vendor-rejected corpus rows");
    for (n, expect) in GRID {
        let hits: Vec<&Value> = rs.iter().filter(|r| name(r) == *n).collect();
        assert_eq!(hits.len(), 1, "grid row {n} must appear once");
        assert_eq!(hits[0]["expect"].as_str(), Some(*expect), "grid row {n} expect");
        assert_eq!(hits[0].get("rejected").is_some(), *expect == "reject", "grid row {n} vendor rejection");
    }
}

type Request = (Vec<ChatMessage>, Vec<String>, Option<bool>, Option<String>);

fn text_of(content: &Value) -> Option<String> {
    match content {
        Value::Null => None,
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => Some(
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
        ),
        other => Some(other.to_string()),
    }
}

/// What the served path gives the builder for these shapes: api `fold_reasoning_messages` then the
/// engine's `build_chat_messages_qwen4moe` (list content joined with "", null -> `content_null`).
fn to_request(row: &Value) -> Request {
    let mut msgs = Vec::new();
    for m in row["messages"].as_array().expect("messages") {
        let role = m["role"].as_str().expect("role").to_string();
        let mut content = text_of(&m["content"]);
        let reasoning = m.get("reasoning_content").and_then(|r| r.as_str()).filter(|r| !r.is_empty());
        if let Some(r) = reasoning {
            let inline = content.as_deref().is_some_and(|c| c.contains("</think>"));
            if role == "assistant" && !inline {
                content = Some(format!("<think>\n{r}\n</think>\n\n{}", content.unwrap_or_default()));
            }
        }
        let tool_calls = m.get("tool_calls").and_then(|t| t.as_array()).map(|calls| {
            calls
                .iter()
                .map(|c| ToolCallPayload {
                    id: c["id"].as_str().unwrap_or("").to_string(),
                    kind: "function".to_string(),
                    function_name: c["function"]["name"].as_str().unwrap_or("").to_string(),
                    function_arguments: match &c["function"]["arguments"] {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    },
                })
                .collect::<Vec<_>>()
        });
        msgs.push(ChatMessage {
            role,
            content_null: content.is_none(),
            content_parts: None,
            content: content.unwrap_or_default(),
            tool_calls,
            tool_call_id: m.get("tool_call_id").and_then(|t| t.as_str()).map(|s| s.to_string()),
            reasoning_content: None,
        });
    }
    let tools: Vec<String> = row
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|ts| ts.iter().map(|t| serde_json::to_string(t).expect("tool json")).collect())
        .unwrap_or_default();
    let enable_thinking = if row.get("thinking_omitted").and_then(|v| v.as_bool()).unwrap_or(false) {
        None
    } else {
        let on = match row.get("thinking") {
            None | Some(Value::Null) => false,
            Some(Value::String(s)) => matches!(s.to_lowercase().as_str(), "high" | "medium" | "low" | "true" | "on"),
            Some(Value::Bool(b)) => *b,
            Some(other) => matches!(other.to_string().to_lowercase().as_str(), "high" | "medium" | "low" | "true" | "on"),
        };
        Some(on)
    };
    let effort = row
        .get("reasoning_effort")
        .and_then(|e| e.as_str())
        .filter(|e| !e.is_empty())
        .map(|e| e.to_string());
    (msgs, tools, enable_thinking, effort)
}

struct Counts {
    compared: usize,
    rejected: usize,
    diverge: usize,
    mismatches: usize,
}

/// Shared row loop. `engine` returns the engine side of a row (`Err` = engine rejection); `vendor` reads the
/// vendor side of an accepted row; `diff` describes the first difference of a `match` row; `diverge_note` prints
/// the divergence line of a `diverge` row.
fn run_rows<T: PartialEq>(
    g: &Value,
    engine: impl Fn(&Request) -> Result<T, String>,
    vendor: impl Fn(&Value) -> T,
    diff: impl Fn(&str, &T, &T) -> String,
    diverge_note: impl Fn(&str, &T, &T) -> String,
) -> Counts {
    let mut c = Counts { compared: 0, rejected: 0, diverge: 0, mismatches: 0 };
    for r in rows(g) {
        let name = r["name"].as_str().expect("name");
        let expect = r["expect"].as_str().unwrap_or("match");
        let req = to_request(&r["row"]);
        let eng = engine(&req);
        if r.get("rejected").is_some() {
            match eng {
                Err(_) => c.rejected += 1,
                Ok(_) => {
                    println!("SEG-GOLDEN-REJECT-DIFF name={name}");
                    c.mismatches += 1;
                }
            }
            continue;
        }
        let eng = match eng {
            Ok(e) => e,
            Err(e) => {
                println!("SEG-GOLDEN-ENGINE-ERR name={name} err={e}");
                c.mismatches += 1;
                continue;
            }
        };
        c.compared += 1;
        let v = vendor(r);
        if expect == "diverge" {
            c.diverge += 1;
            if eng == v {
                println!("SEG-GOLDEN-DIVERGE-LOST name={name}: engine equals vendor, the diverge label is stale");
                c.mismatches += 1;
            } else {
                println!("{}", diverge_note(name, &eng, &v));
            }
        } else if eng != v {
            println!("{}", diff(name, &eng, &v));
            c.mismatches += 1;
        }
    }
    c
}

fn finish(tag: &str, c: &Counts) {
    println!(
        "{tag} compared={} rejected={} diverge={} mismatches={}",
        c.compared, c.rejected, c.diverge, c.mismatches
    );
    assert_eq!(c.compared, 116, "compared (vendor-accepted rows: 99 corpus + 17 grid)");
    assert_eq!(c.rejected, 2, "rejected");
    assert_eq!(c.diverge, 3, "diverge");
    assert_eq!(c.mismatches, 0, "mismatches");
}

type SegVec = Vec<(String, bool)>;

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4_segment_list_matches_vendor_golden() {
    let g = golden();
    check_rows(&g);
    let c = run_rows::<SegVec>(
        &g,
        |(msgs, tools, think, effort)| {
            let tr: Vec<&str> = tools.iter().map(|s| s.as_str()).collect();
            qwen4moe_segments(msgs, &tr, true, *think, effort.as_deref())
                .map(|s| s.segs.into_iter().map(|x| (x.text, x.allow_special)).collect())
        },
        |r| {
            r["segs"]
                .as_array()
                .expect("segs")
                .iter()
                .map(|s| (s[0].as_str().unwrap_or("").to_string(), s[1].as_bool().unwrap_or(false)))
                .collect()
        },
        |name, e, v| {
            let k = (0..e.len().min(v.len())).find(|&i| e[i] != v[i]).unwrap_or(e.len().min(v.len()));
            format!(
                "SEG-GOLDEN-DIFF name={name} index={k} engine={:?} vendor={:?}",
                e.get(k),
                v.get(k)
            )
        },
        |name, e, v| format!("SEG-GOLDEN-DIVERGE name={name} engine_segs={} vendor_segs={}", e.len(), v.len()),
    );
    finish("SEG-GOLDEN-LIST", &c);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen4_segment_ids_match_vendor_golden() {
    let g = golden();
    check_rows(&g);
    let path = std::env::var("LAIATH_Q4M_GGUF")
        .unwrap_or_else(|_| panic!("LAIATH_Q4M_GGUF is not set: a skip is not a pass"));
    let gguf = crate::gguf::GgufFile::open(&path).expect("GGUF open");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer load");
    assert!(tok.is_qwen4_35b_a3b_template(), "GGUF template is not the Qwen4-35B-A3B one");
    let c = run_rows::<Vec<u32>>(
        &g,
        |(msgs, tools, think, effort)| {
            let tr: Vec<&str> = tools.iter().map(|s| s.as_str()).collect();
            let rendered =
                tok.render_chat_template_with_tools_effort_checked(msgs, true, *think, &tr, effort.as_deref())?;
            tok.encode_qwen4moe_segments(&rendered, msgs, true, *think, &tr, effort.as_deref())
                .map(|o| o.ids)
        },
        |r| {
            r["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|x| x.as_u64().expect("id") as u32)
                .collect()
        },
        |name, e, v| {
            let p = (0..e.len().min(v.len())).find(|&i| e[i] != v[i]).unwrap_or(e.len().min(v.len()));
            format!(
                "SEG-GOLDEN-IDS-DIFF name={name} pos={p} engine={:?} vendor={:?} (engine len {}, vendor len {})",
                e.get(p),
                v.get(p),
                e.len(),
                v.len()
            )
        },
        |name, e, v| format!("SEG-GOLDEN-IDS-DIVERGE name={name} engine_ids={} vendor_ids={}", e.len(), v.len()),
    );
    finish("SEG-GOLDEN-IDS", &c);
}
