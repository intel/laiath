// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Registry loop over `tools/tok-conformance/models.json` (task 10-28 WP5b, V06).
//!
//! Invariants: T1 (engine token ids == HF ids on generated probes), T2 (special-token
//! table), R1 (render grid byte-equal to the Python Jinja2 goldens, omitted cells included).
//! Render runs locally for every row that has a template file and goldens. The tokenizer
//! and special-token families need the real GGUF (`Tokenizer` is GGUF-only), so they run
//! the engine comparison only when `LAIATH_GUARD_<KEY>_GGUF` is set; otherwise they print
//! `GUARD-SKIPPED <key> reason=env-unset` (never silent) and only the pure fixture-shape
//! check runs.
//!
//! Comparison fns are pure and return `Option<Diff>` so the mutants can assert on them.

use std::path::{Path, PathBuf};

use laiath_model::gguf::{GgufFile, GgufValue};
use laiath_model::jinja_render::{build_environment, message_value_with_json_extras, pin_strftime_now, render_values_with_bos_extra};
use laiath_model::tokenizer::{ChatMessage, Tokenizer, ToolCallPayload};
use serde_json::Value;

/// A reported difference (human-readable); `None` from a compare fn means "equal".
#[derive(Debug, Clone, PartialEq)]
struct Diff(String);

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read(rel: &str) -> String {
    let p = repo_root().join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

fn registry() -> Vec<(String, Value)> {
    let v: Value = serde_json::from_str(&read("tools/tok-conformance/models.json"))
        .expect("models.json is valid JSON");
    let models = v["models"].as_object().expect("models.json has `models`");
    assert!(!models.is_empty(), "models.json has no rows");
    models.iter().map(|(k, r)| (k.clone(), r.clone())).collect()
}

/// `dir/file`, else `dir/<subdir>/file` (one level; model dirs hold one GGUF each).
fn find_gguf_in(dir: &Path, file: &str) -> Option<PathBuf> {
    let direct = dir.join(file);
    if direct.is_file() {
        return Some(direct);
    }
    let mut subs: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    subs.sort();
    subs.into_iter().map(|p| p.join(file)).find(|c| c.is_file())
}

/// Resolution order: env `LAIATH_GUARD_<KEY>_GGUF`, else `$LAIATH_GUARD_GGUF_DIR/<gguf_file>`
/// (the row's bare file name, searched in the dir and one level below), else `None`.
fn guard_gguf(key: &str, row: &Value) -> Option<PathBuf> {
    let var = format!("LAIATH_GUARD_{}_GGUF", key.to_uppercase());
    if let Some(p) = std::env::var_os(var).filter(|v| !v.is_empty()) {
        return Some(native_path(PathBuf::from(p)));
    }
    let dir = std::env::var_os("LAIATH_GUARD_GGUF_DIR").filter(|v| !v.is_empty())?;
    find_gguf_in(&native_path(PathBuf::from(dir)), row["gguf_file"].as_str()?)
}

/// On Windows, an MSYS drive path (`/c/Users/...`, what Git Bash `pwd` prints) reaches the test
/// unconverted when the caller disables MSYS path conversion (`MSYS_NO_PATHCONV=1`); map it to
/// `C:/Users/...` when the raw path does not exist. Elsewhere the path is returned unchanged.
fn native_path(p: PathBuf) -> PathBuf {
    if cfg!(windows) && !p.exists() {
        if let Some(s) = p.to_str() {
            let b = s.as_bytes();
            if b.len() >= 2 && b[0] == b'/' && b[1].is_ascii_alphabetic() && (b.len() == 2 || b[2] == b'/') {
                return PathBuf::from(format!("{}:/{}", b[1] as char, s.get(3..).unwrap_or("")));
            }
        }
    }
    p
}

fn skipped(key: &str, family: &str) {
    println!("GUARD-SKIPPED {key} reason=env-unset family={family}");
}

// ---------------------------------------------------------------- render (R1)

fn is_thinking_on(v: &Value) -> bool {
    let s = match v {
        Value::String(s) => s.to_lowercase(),
        Value::Bool(b) => b.to_string(),
        _ => return false,
    };
    matches!(s.as_str(), "high" | "medium" | "low" | "true" | "on")
}

fn json_str_or_empty(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null | Value::Object(_) => String::new(),
        other => other.to_string(),
    }
}

fn build_messages(msgs: &[Value]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| {
            let content = json_str_or_empty(&m["content"]);
            match m["role"].as_str().unwrap_or("user") {
                "system" => ChatMessage::system(content),
                "assistant" => {
                    if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                        let payloads = calls
                            .iter()
                            .map(|c| ToolCallPayload {
                                id: c["id"].as_str().unwrap_or_default().to_string(),
                                kind: c["type"].as_str().unwrap_or("function").to_string(),
                                function_name: c["function"]["name"]
                                    .as_str()
                                    .unwrap_or_default()
                                    .to_string(),
                                // String (incl. empty / invalid JSON) passes through as given;
                                // a dict/list is serialized; absent -> "{}".
                                function_arguments: match &c["function"]["arguments"] {
                                    Value::String(s) => s.clone(),
                                    Value::Null => "{}".to_string(),
                                    other => other.to_string(),
                                },
                            })
                            .collect();
                        ChatMessage::assistant_with_tool_calls(content, payloads)
                    } else {
                        ChatMessage::assistant(content)
                    }
                }
                "tool" => ChatMessage::tool(m["tool_call_id"].as_str().unwrap_or_default(), content),
                _ => ChatMessage::user(content),
            }
        })
        .collect()
}

/// Render one corpus line; an omitted cell passes `enable_thinking == None`.
fn engine_render(env: &minijinja::Environment<'static>, req: &Value, bos: Option<&str>) -> Result<String, String> {
    let msgs: Vec<Value> = req["messages"].as_array().cloned().unwrap_or_default();
    let messages = build_messages(&msgs);
    let tools: Vec<String> = req["tools"]
        .as_array()
        .map(|a| a.iter().map(|t| t.to_string()).collect())
        .unwrap_or_default();
    let tool_refs: Vec<&str> = tools.iter().map(String::as_str).collect();
    let omitted = req.get("thinking_omitted").and_then(|v| v.as_bool()).unwrap_or(false);
    let thinking = if omitted { None } else { Some(is_thinking_on(&req["thinking"])) };
    let gen_prompt = req.get("add_generation_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    let values: Vec<minijinja::Value> =
        messages.iter().zip(msgs.iter()).map(|(cm, j)| message_value_with_json_extras(cm, j)).collect();
    // Optional corpus-line key `reasoning_effort` becomes a template variable; absent = omitted.
    let effort: Vec<(&str, minijinja::Value)> = match req.get("reasoning_effort").and_then(|v| v.as_str()) {
        Some(e) => vec![("reasoning_effort", minijinja::Value::from(e))],
        None => Vec::new(),
    };
    render_values_with_bos_extra(env, values, &tool_refs, gen_prompt, thinking, bos, &effort)
        .map_err(|e| format!("RENDER ERROR: {e:#}"))
}

/// Byte-compare every golden cell; returns the diff of the first mismatch and the cell count.
fn compare_render(template_src: &str, corpus_src: &str, goldens_src: &str, bos: Option<&str>) -> Result<(Option<Diff>, usize), String> {
    let mut env = build_environment(template_src).map_err(|e| format!("template does not compile: {e}"))?;
    // goldens are rendered with strftime_now pinned to 2026-01-01 (gen_render_goldens.py `_FIXED_NOW`)
    pin_strftime_now(&mut env, 2026, 1, 1);
    let corpus: Vec<Value> = corpus_src
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("corpus line is not JSON: {e}")))
        .collect::<Result<_, _>>()?;
    let goldens: Vec<Value> =
        serde_json::from_str(goldens_src).map_err(|e| format!("goldens are not JSON: {e}"))?;
    let mut bad = Vec::new();
    for g in &goldens {
        let idx = g["index"].as_u64().expect("golden index") as usize;
        let want = g["rendered"].as_str().expect("golden rendered");
        match engine_render(&env, &corpus[idx], bos) {
            Ok(s) if s == want => {}
            Ok(s) => {
                let at = want.bytes().zip(s.bytes()).position(|(a, b)| a != b).unwrap_or(want.len().min(s.len()));
                bad.push(format!("index {idx}: first byte diff @ {at}"));
            }
            Err(e) => bad.push(format!("index {idx}: {e}")),
        }
    }
    let diff = if bad.is_empty() { None } else { Some(Diff(format!("{} of {} cells differ: {}", bad.len(), goldens.len(), bad.join("; ")))) };
    Ok((diff, goldens.len()))
}

fn sha256_hex(s: &str) -> String {
    laiath_model::crypto::sha256_hex(s.as_bytes())
}

/// Row `template_sha256` (when present) vs the SHA-256 of `template`.
fn compare_template_hash(row_hash: Option<&str>, template: &str) -> Option<Diff> {
    let want = row_hash?;
    let got = sha256_hex(template);
    (want != got).then(|| Diff(format!("template sha256 registry={want} actual={got}")))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_models_render_match() {
    let default_corpus = read("tools/tok-conformance/corpus.jsonl");
    let mut compared = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (key, row) in registry() {
        let (Some(tpl), Some(gold)) = (row["template_jinja"].as_str(), row["render_goldens"].as_str()) else {
            println!("RENDER-SKIPPED {key} reason=no-template-or-goldens-in-row");
            continue;
        };
        // Optional row key `render_corpus` (repo-relative); default corpus.jsonl.
        let own_corpus = row["render_corpus"].as_str().map(read);
        let corpus = own_corpus.as_deref().unwrap_or(&default_corpus);
        let tpl_src = read(tpl);
        if let Some(d) = compare_template_hash(row["template_sha256"].as_str(), &tpl_src) {
            failures.push(format!("{key}: {}", d.0));
        }
        let (diff, cells) = match compare_render(&tpl_src, corpus, &read(gold), row["render_bos_token"].as_str()) {
            Ok(v) => v,
            Err(e) => {
                failures.push(format!("{key}: {e}"));
                continue;
            }
        };
        println!("render {key}: cells={cells} {}", if diff.is_none() { "match" } else { "MISMATCH" });
        if let Some(d) = diff {
            failures.push(format!("{key}: {}", d.0));
        }
        println!("COMPARED key={key} family=render rows=1");
        // Printed only when the whole row rendered byte-equal and the corpus carries a
        // `reasoning_effort` cell (its rows were part of that comparison).
        let has_effort_cell = corpus.lines().any(|l| l.contains("\"reasoning_effort\""));
        if cells > 0 && has_effort_cell && failures.iter().all(|f| !f.starts_with(&format!("{key}:"))) {
            println!("COMPARED key={key} family=render cell=reasoning_effort");
        }
        compared += 1;
    }
    println!("COMPARED family=render rows={compared}");
    assert!(compared >= 1, "no registry row has a template + render goldens");
    assert!(failures.is_empty(), "render guard failures:\n{}", failures.join("\n"));
}

// ------------------------------------------------------- tokenizer ids (T1)

/// `tokenizer_fixtures` is a list of file paths or a directory string; a directory contributes its
/// `encode_fixtures.json` and `expected_divergences.json` (the other files there are metadata).
fn fixture_files(v: &Value) -> Vec<String> {
    if let Some(dir) = v.as_str() {
        return ["encode_fixtures.json", "expected_divergences.json"]
            .iter()
            .map(|n| format!("{}/{n}", dir.trim_end_matches('/')))
            .filter(|p| repo_root().join(p).is_file())
            .collect();
    }
    v.as_array().map(|a| a.iter().map(|x| x.as_str().expect("fixture path").to_string()).collect()).unwrap_or_default()
}

type FixtureList = Vec<(String, Vec<u32>)>;

/// (string, expected ids) from a row's tokenizer fixtures; quarantined divergences are
/// returned separately as (string, hf_ids).
fn load_fixtures(row: &Value) -> (FixtureList, FixtureList) {
    let ids = |v: &Value| -> Vec<u32> {
        v.as_array().map(|a| a.iter().map(|x| x.as_u64().expect("id") as u32).collect()).unwrap_or_default()
    };
    let (mut cases, mut quarantined) = (Vec::new(), Vec::new());
    for f in fixture_files(&row["tokenizer_fixtures"]) {
        let v: Value = serde_json::from_str(&read(&f)).expect("fixture JSON");
        if let Some(arr) = v.as_array() {
            cases.extend(arr.iter().map(|c| (c["s"].as_str().expect("s").to_string(), ids(&c["ids"]))));
        } else if let Some(d) = v["divergences"].as_array() {
            quarantined.extend(d.iter().map(|c| (c["s"].as_str().expect("s").to_string(), ids(&c["hf_ids"]))));
        }
    }
    (cases, quarantined)
}

/// Pure id comparison; `None` when equal.
fn compare_ids(s: &str, want: &[u32], got: &[u32]) -> Option<Diff> {
    if want == got {
        return None;
    }
    let at = want.iter().zip(got).position(|(a, b)| a != b).unwrap_or(want.len().min(got.len()));
    Some(Diff(format!("{s:?}: ids differ at {at}: hf={want:?} engine={got:?}")))
}

fn engine_tokenizer(path: &Path) -> (GgufFile, Tokenizer) {
    let g = GgufFile::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let t = Tokenizer::from_gguf(&g).expect("Tokenizer::from_gguf");
    (g, t)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_tokenizer_property() {
    let (mut compared, mut skipped_rows) = (0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();
    for (key, row) in registry() {
        let (cases, quarantined) = load_fixtures(&row);
        // Pure shape check (always runs): fixtures must carry non-empty id lists.
        for (s, ids) in cases.iter().chain(quarantined.iter()) {
            if ids.is_empty() && !s.is_empty() {
                failures.push(format!("{key}: fixture {s:?} has no ids"));
            }
        }
        let Some(path) = guard_gguf(&key, &row) else {
            skipped(&key, "tokenizer");
            skipped_rows += 1;
            continue;
        };
        println!("GGUF-PATH {key} {}", path.display());
        let (_g, tok) = engine_tokenizer(&path);
        for (s, want) in &cases {
            if let Some(d) = compare_ids(s, want, &tok.encode(s)) {
                failures.push(format!("{key}: {}", d.0));
            }
            // decode(encode(s)) == s for non-special text.
            if !s.contains('<') && !s.contains('|') && tok.decode(&tok.encode(s)) != *s {
                failures.push(format!("{key}: decode(encode({s:?})) != input"));
            }
        }
        // Each quarantined divergence must still diverge (a stale entry is a failure).
        for (s, hf) in &quarantined {
            if compare_ids(s, hf, &tok.encode(s)).is_none() {
                failures.push(format!("{key}: quarantined {s:?} no longer diverges from HF; remove it"));
            }
        }
        println!("tokenizer {key}: cases={} quarantined={}", cases.len(), quarantined.len());
        println!("COMPARED key={key} family=tokenizer rows=1");
        compared += 1;
    }
    println!("COMPARED family=tokenizer rows={compared} skipped={skipped_rows}");
    assert!(failures.is_empty(), "tokenizer guard failures:\n{}", failures.join("\n"));
}

// ------------------------------------------------- special tokens (T2) / pre (A3)

#[derive(Debug, Clone, PartialEq, Default)]
struct SpecialActual {
    bos: Option<u32>,
    pad: Option<u32>,
    /// sorted union of eos and eot ids
    eos: Vec<u32>,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
}

fn id_list(v: &Value) -> Vec<u32> {
    let mut out: Vec<u32> = match v {
        Value::Array(a) => a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect(),
        Value::Number(n) => n.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        _ => Vec::new(),
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Registry `special` table vs the actual one; null registry fields are not compared.
fn compare_special(table: &Value, actual: &SpecialActual) -> Option<Diff> {
    let mut d = Vec::new();
    if let Some(b) = table["bos"].as_u64() {
        if actual.bos != Some(b as u32) {
            d.push(format!("bos registry={b} actual={:?}", actual.bos));
        }
    }
    if let Some(p) = table["pad"].as_u64() {
        if actual.pad != Some(p as u32) {
            d.push(format!("pad registry={p} actual={:?}", actual.pad));
        }
    }
    if !table["eos"].is_null() {
        let want = id_list(&table["eos"]);
        if want != actual.eos {
            d.push(format!("eos/eot ids registry={want:?} actual={:?}", actual.eos));
        }
    }
    for (name, want, got) in [
        ("add_bos", table["add_bos"].as_bool(), actual.add_bos),
        ("add_eos", table["add_eos"].as_bool(), actual.add_eos),
    ] {
        if let Some(w) = want {
            if got != Some(w) {
                d.push(format!("{name} registry={w} actual={got:?}"));
            }
        }
    }
    (!d.is_empty()).then(|| Diff(d.join("; ")))
}

/// A3: the row's `pre` must equal the actual `tokenizer.ggml.pre` and be a known family.
/// An absent `tokenizer.ggml.pre` is accepted only when the row carries `pre_absent_ok` with a non-empty reason.
fn compare_pre(
    row_pre: Option<&str>,
    actual_pre: Option<&str>,
    families: &[String],
    pre_absent_ok: Option<&str>,
) -> Option<Diff> {
    let Some(actual) = actual_pre else {
        return match pre_absent_ok {
            Some(r) if !r.trim().is_empty() => None,
            _ => Some(Diff("GGUF has no tokenizer.ggml.pre and the row has no non-empty pre_absent_ok reason".to_string())),
        };
    };
    if !families.iter().any(|f| f == actual) {
        return Some(Diff(format!("pre {actual:?} not in known families {families:?}")));
    }
    match row_pre {
        Some(r) if r != actual => Some(Diff(format!("pre registry={r:?} actual={actual:?}"))),
        _ => None,
    }
}

fn meta_ids(g: &GgufFile, key: &str) -> Vec<u32> {
    match g.metadata.get(key) {
        Some(v) => v.as_u32().map(|n| vec![n]).or_else(|| v.as_u32_array()).unwrap_or_default(),
        None => Vec::new(),
    }
}

fn meta_bool(g: &GgufFile, key: &str) -> Option<bool> {
    match g.metadata.get(key) {
        Some(GgufValue::Bool(b)) => Some(*b),
        Some(GgufValue::U8(b)) => Some(*b != 0),
        Some(GgufValue::I8(b)) => Some(*b != 0),
        _ => None,
    }
}

fn actual_special(g: &GgufFile, tok: &Tokenizer) -> SpecialActual {
    let mut eos = vec![tok.eos_token_id];
    eos.extend(meta_ids(g, "tokenizer.ggml.eot_token_id"));
    eos.sort_unstable();
    eos.dedup();
    SpecialActual {
        bos: tok.bos_token_id,
        pad: tok.pad_token_id,
        eos,
        add_bos: meta_bool(g, "tokenizer.ggml.add_bos_token"),
        add_eos: meta_bool(g, "tokenizer.ggml.add_eos_token"),
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_special_table_matches() {
    let reg: Value = serde_json::from_str(&read("tools/tok-conformance/models.json")).unwrap();
    let families: Vec<String> = reg["pre_family"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let (mut compared, mut skipped_rows) = (0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();
    for (key, row) in registry() {
        let Some(path) = guard_gguf(&key, &row) else {
            skipped(&key, "special");
            skipped_rows += 1;
            continue;
        };
        let (g, tok) = engine_tokenizer(&path);
        if row["special"].is_null() {
            println!("GUARD-SKIPPED {key} reason=registry-special-null (run gguf_guard.py to fill)");
            skipped_rows += 1;
            continue;
        }
        if let Some(d) = compare_special(&row["special"], &actual_special(&g, &tok)) {
            failures.push(format!("{key}: {}", d.0));
        }
        if let Ok(tpl) = g.get_str("tokenizer.chat_template") {
            // `embedded_template_sha256` (optional): the GGUF-embedded text's hash, for a row whose
            // `template_jinja` is a served template that differs from the embedded one (inkling2_mini:
            // the embedded text lacks the upstream generation tail, accepted_diffs.A6).
            let fallback = row["template_jinja"].as_str().map(read);
            let want = row["embedded_template_sha256"]
                .as_str()
                .or_else(|| row["template_sha256"].as_str())
                .map(String::from)
                .or_else(|| fallback.as_deref().map(sha256_hex));
            if let Some(d) = compare_template_hash(want.as_deref(), tpl) {
                failures.push(format!("{key}: embedded {}", d.0));
            }
        }
        let actual_pre = g.get_str("tokenizer.ggml.pre").ok();
        if let Some(d) = compare_pre(row["pre"].as_str(), actual_pre, &families, row["pre_absent_ok"].as_str()) {
            failures.push(format!("{key}: {}", d.0));
        }
        println!("COMPARED key={key} family=special rows=1");
        compared += 1;
    }
    println!("COMPARED family=special rows={compared} skipped={skipped_rows}");
    assert!(failures.is_empty(), "special-token guard failures:\n{}", failures.join("\n"));
}

// ------------------------------------------------------------------ mutants

/// A2: perturb each entry of the special table fed to the production compare fn.
fn mutate_a2_table() -> (usize, usize) {
    let base: Value = serde_json::json!({
        "bos": 1, "pad": 2, "eos": [3, 4], "add_bos": false, "add_eos": false
    });
    let actual = SpecialActual { bos: Some(1), pad: Some(2), eos: vec![3, 4], add_bos: Some(false), add_eos: Some(false) };
    assert!(compare_special(&base, &actual).is_none(), "unmutated table must compare equal");
    let mutants = [
        ("bos", serde_json::json!(9)),
        ("pad", serde_json::json!(9)),
        ("eos", serde_json::json!([3, 9])),
        ("add_bos", serde_json::json!(true)),
        ("add_eos", serde_json::json!(true)),
    ];
    let mut caught = 0;
    for (field, val) in &mutants {
        let mut t = base.clone();
        t[*field] = val.clone();
        if compare_special(&t, &actual).is_some() {
            caught += 1;
        } else {
            println!("MUTANT-MISSED mutate_a2_table field={field}");
        }
    }
    (mutants.len(), caught)
}

/// A3: perturb the family selection fed to the production compare fn.
fn mutate_a3_family() -> (usize, usize) {
    let fams: Vec<String> = ["qwen35", "qwen2", "gpt-2"].map(String::from).to_vec();
    assert!(compare_pre(Some("qwen35"), Some("qwen35"), &fams, None).is_none(), "unmutated family must compare equal");
    // pre_absent_ok (DA-32): only an absent pre WITH a non-empty reason is green
    assert!(compare_pre(None, None, &fams, Some("sentencepiece path")).is_none(), "absent pre with a reason must be green");
    type PreCase<'a> = (Option<&'a str>, Option<&'a str>, Vec<String>, Option<&'a str>);
    let cases: [PreCase; 7] = [
        (Some("qwen2"), Some("qwen35"), fams.clone(), None),                     // registry names another family
        (Some("qwen35"), Some("qwen35"), vec!["qwen2".to_string()], None),       // family dropped from the known set
        (Some("qwen35"), Some("unknown-pre"), fams.clone(), None),               // actual family unknown
        (None, None, fams.clone(), None),                                        // absent pre, no pre_absent_ok field
        (None, None, fams.clone(), Some("")),                                    // absent pre, empty reason
        (None, None, fams.clone(), Some("  	")),                                // absent pre, blank reason
        (None, Some("unknown-pre"), fams.clone(), Some("a reason")),             // present-but-unknown pre stays red with the field
    ];
    let mut caught = 0;
    for (i, (r, a, f, ok)) in cases.iter().enumerate() {
        if compare_pre(*r, *a, f, *ok).is_some() {
            caught += 1;
        } else {
            println!("MUTANT-MISSED mutate_a3_family case={i}");
        }
    }
    (cases.len(), caught)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_generic_mutants_are_caught() {
    let mut enumerated = 0;
    let mut caught = 0;
    for (name, f) in [("mutate_a2_table", mutate_a2_table as fn() -> (usize, usize)), ("mutate_a3_family", mutate_a3_family)] {
        let (n, c) = f();
        enumerated += 1;
        if n >= 1 && n == c {
            caught += 1;
            println!("MUTANT-CAUGHT {name} perturbations={n}");
        }
    }
    println!("MUTANTS enumerated={enumerated} caught={caught}");
    assert_eq!(enumerated, caught, "a mutant was not caught");
}

// ------------------------------------------------- stop-set coverage (S4, V13)

const PATH_DECODE: &str = "is_eos_like";
const PATH_SCHED: &str = "scheduler_extra";

/// One checked id: (id, text, role `eos|found|bos`, in_decode, in_sched, verdict `ok|accepted|RED`).
type StopRow = (u32, String, &'static str, bool, bool, &'static str);

/// Pure S4 check over plain data, two hard production paths (never a union): decode set `decode`
/// (= `eos_like_ids()`) and scheduler set `sched` (= `eos + extra_stop_tokens()`). `declared` = `eos`;
/// `found` = every vocab id whose text is in `texts`; each must be in BOTH sets unless
/// `accepted["A2.stop_set"]` records exactly the missing `[[id,"text","path"],..]` (sorted by id then
/// path; hf null, non-empty reason). `bos` (when != eos) must be in neither set.
/// Accept rule = `gguf_guard.py::apply_accepted` for the single axis `A2.stop_set`.
fn check_stop_set(
    texts: &[String],
    vocab: &[(u32, String)],
    eos: u32,
    bos: Option<u32>,
    decode: &[u32],
    sched: &[u32],
    accepted: &Value,
) -> (Vec<StopRow>, Vec<String>) {
    let text_of = |id: u32| vocab.iter().find(|(i, _)| *i == id).map(|(_, t)| t.clone()).unwrap_or_else(|| "?".to_string());
    let mut ids: Vec<(u32, String, &'static str)> = vec![(eos, text_of(eos), "eos")];
    for (id, t) in vocab {
        if *id != eos && texts.iter().any(|x| x == t) {
            ids.push((*id, t.clone(), "found"));
        }
    }
    let mut missing: Vec<(u32, String, &'static str)> = Vec::new();
    for (id, t, _) in &ids {
        if !decode.contains(id) {
            missing.push((*id, t.clone(), PATH_DECODE));
        }
        if !sched.contains(id) {
            missing.push((*id, t.clone(), PATH_SCHED));
        }
    }
    missing.sort();
    let missing_json = Value::Array(missing.iter().map(|(i, t, p)| serde_json::json!([i, t, p])).collect());

    let mut reds: Vec<String> = Vec::new();
    let mut accepted_ok = false;
    if let Some(obj) = accepted.as_object() {
        // other axes (A1.*, A2.eos_ids, A6.*, ...) are owned and exact-matched by gguf_guard.py; ignored here
        if let Some(rec) = obj.get("A2.stop_set") {
            let reason_ok = rec["reason"].as_str().is_some_and(|r| !r.trim().is_empty());
            if !reason_ok || !rec["hf"].is_null() {
                reds.push("BAD-ACCEPT A2.stop_set: needs hf=null and a non-empty reason".to_string());
            } else if missing.is_empty() {
                reds.push("STALE-ACCEPT A2.stop_set: nothing is missing any more; remove the record".to_string());
            } else if rec["gguf"] != missing_json {
                reds.push(format!("STALE-ACCEPT A2.stop_set: record gguf={} missing={missing_json}", rec["gguf"]));
            } else {
                accepted_ok = true;
            }
        }
    }
    let mut rows: Vec<StopRow> = Vec::new();
    for (id, t, role) in &ids {
        let (in_d, in_s) = (decode.contains(id), sched.contains(id));
        let verdict = if in_d && in_s { "ok" } else if accepted_ok { "accepted" } else { "RED" };
        if verdict == "RED" {
            reds.push(format!("id={id} text={t} role={role} missing: decode(is_eos_like)={} scheduler(extra_stop)={}", yn(in_d), yn(in_s)));
        }
        rows.push((*id, t.clone(), role, in_d, in_s, verdict));
    }
    if let Some(b) = bos {
        // bos that aliases a declared/found eos-like id (Qwen: bos==pad==<|endoftext|>, an HF generation_config
        // eos) is covered by the coverage rule above; only a pure start token must stay out of the stop set.
        let aliases_eos_like = ids.iter().any(|(i, _, _)| *i == b);
        if b != eos && !aliases_eos_like && (decode.contains(&b) || sched.contains(&b)) {
            reds.push(format!("bos id={b} is in the engine stop set"));
            rows.push((b, text_of(b), "bos", decode.contains(&b), sched.contains(&b), "RED"));
        }
    }
    (rows, reds)
}

/// Report-only generation_config line (RT-44): `None` when no HF generation_config is given.
fn genconfig_not_in_stop(key: &str, gen_config: Option<&Value>, stop: &[u32]) -> Option<String> {
    let v = gen_config?;
    let hf = id_list(&v["eos_token_id"]);
    let not_in: Vec<u32> = hf.iter().copied().filter(|i| !stop.contains(i)).collect();
    Some(format!("GENCFG-EOS {key} hf={hf:?} not_in_stop={not_in:?} report-only"))
}

fn vocab_of(g: &GgufFile) -> Vec<(u32, String)> {
    match g.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(a)) => a
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if let GgufValue::String(s) = v { Some((i as u32, s.clone())) } else { None })
            .collect(),
        _ => Vec::new(),
    }
}

fn yn(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

/// `LAIATH_GUARD_REQUIRE=<key,key>` (default empty): a required row that resolves no GGUF is red.
fn required_keys() -> Vec<String> {
    std::env::var("LAIATH_GUARD_REQUIRE")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn sorted_dedup(mut v: Vec<u32>) -> Vec<u32> {
    v.sort_unstable();
    v.dedup();
    v
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_stop_set_covers_eos_like() {
    let reg: Value = serde_json::from_str(&read("tools/tok-conformance/models.json")).unwrap();
    let texts: Vec<String> = reg["eos_like_texts"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    assert!(!texts.is_empty(), "models.json has no eos_like_texts");
    let required = required_keys();
    let rows_reg = registry();
    let mut failures: Vec<String> = Vec::new();
    for k in &required {
        if !rows_reg.iter().any(|(key, _)| key == k) {
            println!("GUARD-REQUIRED-SKIPPED {k} (no registry row)");
            failures.push(format!("GUARD-REQUIRED-SKIPPED {k}: required key has no registry row"));
        }
    }
    let (mut compared, mut skipped_rows, mut eos_total, mut found_total) = (0usize, 0usize, 0usize, 0usize);
    let (mut ctl_n, mut ctl_caught) = (0usize, 0usize);
    for (key, row) in rows_reg {
        let Some(path) = guard_gguf(&key, &row) else {
            if required.contains(&key) {
                println!("GUARD-REQUIRED-SKIPPED {key}");
                failures.push(format!("GUARD-REQUIRED-SKIPPED {key}: required row resolved no GGUF"));
            } else {
                skipped(&key, "stop");
            }
            skipped_rows += 1;
            continue;
        };
        println!("GGUF-PATH {key} {}", path.display());
        let (g, tok) = engine_tokenizer(&path);
        let vocab = vocab_of(&g);
        let decode = sorted_dedup(tok.eos_like_ids());
        let mut s = vec![tok.eos_token_id];
        s.extend(tok.extra_stop_tokens());
        let sched = sorted_dedup(s);
        let (rows, reds) = check_stop_set(&texts, &vocab, tok.eos_token_id, tok.bos_token_id, &decode, &sched, &row["accepted_diffs"]);
        for (id, text, role, in_d, in_s, verdict) in &rows {
            println!(
                "STOP-CHECK {key} id={id} text={text} role={role} in_stop={} eos_like={} stop_token={} verdict={verdict}",
                yn(*in_d && *in_s),
                yn(*in_d),
                yn(*in_s),
            );
            for (path_name, inside) in [(PATH_DECODE, *in_d), (PATH_SCHED, *in_s)] {
                let st = if inside { "yes" } else if *verdict == "accepted" { "accepted" } else { "no" };
                println!("PATH-CHECK {key} id={id} path={path_name} in={st}");
            }
            match *role {
                "eos" => eos_total += 1,
                "found" => found_total += 1,
                _ => {}
            }
        }
        // report-only: eot, pad, and CONTROL-type vocab tokens that look like stops but are not listed
        let union: Vec<u32> = sorted_dedup(decode.iter().chain(&sched).copied().collect());
        let pad: Vec<u32> = tok.pad_token_id.into_iter().collect();
        for (role, ids) in [("eot", meta_ids(&g, "tokenizer.ggml.eot_token_id")), ("pad", pad)] {
            match ids.first() {
                Some(id) => println!("STOP-INFO {key} role={role} id={id} in_stop={}", yn(union.contains(id))),
                None => println!("STOP-INFO {key} role={role} id=none in_stop=no"),
            }
        }
        if let Some(types) = g.metadata.get("tokenizer.ggml.token_type").and_then(|v| v.as_u32_array()) {
            for (id, text) in &vocab {
                let lower = text.to_lowercase();
                let looks = ["end", "eos", "eot", "stop", "return"].iter().any(|w| lower.contains(w));
                if types.get(*id as usize) == Some(&3) && looks && !texts.contains(text) {
                    println!("STOP-INFO {key} role=candidate id={id} text={text} in_stop={}", yn(union.contains(id)));
                }
            }
        }
        if let Some(dir) = std::env::var_os(format!("LAIATH_GUARD_{}_HF", key.to_uppercase())).filter(|v| !v.is_empty()) {
            if let Ok(s) = std::fs::read_to_string(Path::new(&dir).join("generation_config.json")) {
                let v: Value = serde_json::from_str(&s).unwrap_or(Value::Null);
                if let Some(line) = genconfig_not_in_stop(&key, Some(&v), &union) {
                    println!("{line}");
                }
            }
        }
        // tie test: printed columns are bound to the production predicates
        let mut tie_ids: Vec<u32> = rows.iter().map(|r| r.0).collect();
        if let Some((id, _)) = vocab.iter().find(|(i, t)| !tie_ids.contains(i) && !texts.contains(t)) {
            tie_ids.push(*id);
        }
        for id in &tie_ids {
            if tok.is_stop_token(*id) != sched.contains(id) || tok.is_eos_like(*id) != decode.contains(id) {
                failures.push(format!("{key}: TIE broken for id={id}: is_stop_token={} sched={} is_eos_like={} decode={}",
                    tok.is_stop_token(*id), sched.contains(id), tok.is_eos_like(*id), decode.contains(id)));
            }
        }
        println!("TIE is_stop_token==sched is_eos_like==decode ids={}", tie_ids.len());
        // real control: removing a declared/found id from the REAL sets must turn the row red
        for (id, _, role, in_d, in_s, _) in &rows {
            if *role == "bos" || !(*in_d && *in_s) {
                continue;
            }
            ctl_n += 1;
            let d: Vec<u32> = decode.iter().copied().filter(|x| x != id).collect();
            let sc: Vec<u32> = sched.iter().copied().filter(|x| x != id).collect();
            if check_stop_set(&texts, &vocab, tok.eos_token_id, tok.bos_token_id, &d, &sc, &row["accepted_diffs"]).1.is_empty() {
                println!("REAL-CONTROL-MISSED {key} id={id}");
            } else {
                ctl_caught += 1;
            }
        }
        failures.extend(reds.into_iter().map(|r| format!("{key}: {r}")));
        compared += 1;
    }
    println!("COMPARED family=stop rows={compared} skipped={skipped_rows} eos_found={eos_total} eos_like_found={found_total}");
    println!("REAL-CONTROL enumerated={ctl_n} caught={ctl_caught}");
    if compared > 0 && found_total == 0 {
        failures.push("no resolved row has any vocab token from eos_like_texts (found is empty everywhere)".to_string());
    }
    if ctl_n != ctl_caught {
        failures.push(format!("REAL-CONTROL: {} real-set mutant(s) not caught", ctl_n - ctl_caught));
    }
    assert!(failures.is_empty(), "stop-set guard failures:\n{}", failures.join("\n"));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_stop_set_genconfig_report() {
    let stop = [1u32, 2];
    assert_eq!(genconfig_not_in_stop("k", None, &stop), None, "HF unset: no line");
    let gc = serde_json::json!({"eos_token_id": [1, 2, 9]});
    assert_eq!(
        genconfig_not_in_stop("k", Some(&gc), &stop).as_deref(),
        Some("GENCFG-EOS k hf=[1, 2, 9] not_in_stop=[9] report-only")
    );
    let gc1 = serde_json::json!({"eos_token_id": 2});
    assert_eq!(
        genconfig_not_in_stop("k", Some(&gc1), &stop).as_deref(),
        Some("GENCFG-EOS k hf=[2] not_in_stop=[] report-only")
    );
}

/// Each perturbation of the `check_stop_set` input must turn green into red.
fn stop_mutants() -> (usize, usize) {
    let texts: Vec<String> = ["<e>", "<a>", "<b>", "<c>"].map(String::from).to_vec();
    let vocab: Vec<(u32, String)> = [(1u32, "<s>"), (2, "<e>"), (3, "<a>"), (4, "<b>"), (5, "<c>"), (6, "x")]
        .iter()
        .map(|(i, t)| (*i, t.to_string()))
        .collect();
    let (eos, bos) = (2u32, Some(1u32));
    let base = vec![2u32, 3, 4, 5];
    let none = Value::Null;
    let (rows, reds) = check_stop_set(&texts, &vocab, eos, bos, &base, &base, &none);
    assert!(reds.is_empty(), "unmutated base must be green: {reds:?}");
    let base_ids: Vec<u32> = rows.iter().map(|r| r.0).collect();
    assert!(base_ids.len() >= 3, "base set must hold >= 3 ids");
    let rec = |gguf: Value, hf: Value, reason: &str| serde_json::json!({"A2.stop_set": {"gguf": gguf, "hf": hf, "reason": reason}});
    let good_gguf = serde_json::json!([[5, "<c>", PATH_DECODE], [5, "<c>", PATH_SCHED]]);
    let good = rec(good_gguf.clone(), Value::Null, "noise workaround");
    let part = vec![2u32, 3, 4];
    let (_, reds) = check_stop_set(&texts, &vocab, eos, bos, &part, &part, &good);
    assert!(reds.is_empty(), "a matching accept record must be green: {reds:?}");
    // one path only missing: the record names that path alone
    let one_path = rec(serde_json::json!([[5, "<c>", PATH_DECODE]]), Value::Null, "noise workaround");
    let (_, reds) = check_stop_set(&texts, &vocab, eos, bos, &part, &base, &one_path);
    assert!(reds.is_empty(), "a one-path accept record must be green: {reds:?}");

    let (mut n, mut caught) = (0usize, 0usize);
    let mut run = |name: String, t: &[String], d: &[u32], s: &[u32], b: Option<u32>, acc: &Value| {
        n += 1;
        if check_stop_set(t, &vocab, eos, b, d, s, acc).1.is_empty() {
            println!("MUTANT-MISSED {name}");
        } else {
            caught += 1;
            println!("MUTANT-CAUGHT {name}");
        }
    };
    let without = |v: &[u32], id: u32| -> Vec<u32> { v.iter().copied().filter(|x| *x != id).collect() };
    for id in &base_ids {
        run(format!("mutate_stop_drop_{id}"), &texts, &without(&base, *id), &without(&base, *id), bos, &none);
        run(format!("mutate_decode_drop_{id}"), &texts, &without(&base, *id), &base, bos, &none);
        run(format!("mutate_sched_drop_{id}"), &texts, &base, &without(&base, *id), bos, &none);
    }
    let mut with_bos = base.clone();
    with_bos.push(1);
    run("mutate_stop_add_bos".into(), &texts, &with_bos, &with_bos, bos, &none);
    run("mutate_decode_add_bos".into(), &texts, &with_bos, &base, bos, &none);
    run("mutate_sched_add_bos".into(), &texts, &base, &with_bos, bos, &none);
    run("mutate_accept_value".into(), &texts, &part, &part, bos, &rec(serde_json::json!([[4, "<b>", PATH_DECODE], [4, "<b>", PATH_SCHED]]), Value::Null, "noise workaround"));
    run("mutate_accept_path".into(), &texts, &part, &part, bos, &rec(serde_json::json!([[5, "<c>", PATH_DECODE]]), Value::Null, "noise workaround"));
    run("mutate_accept_reason".into(), &texts, &part, &part, bos, &rec(good_gguf.clone(), Value::Null, "  "));
    run("mutate_accept_stale".into(), &texts, &base, &base, bos, &good);
    run("mutate_accept_hf".into(), &texts, &part, &part, bos, &rec(good_gguf.clone(), serde_json::json!([5]), "noise workaround"));
    run("mutate_accept_axis".into(), &texts, &part, &part, bos, &serde_json::json!({"A2.other": {"gguf": good_gguf, "hf": null, "reason": "r"}}));
    // text-list mutants: one eos_like_texts entry removed must make `found` lose that id
    for i in 0..texts.len() {
        let lost = vocab.iter().find(|(_, t)| *t == texts[i]).map(|(id, _)| *id).unwrap();
        if lost == eos {
            continue; // the declared eos stays checked whatever the list says
        }
        let mut t2 = texts.clone();
        t2.remove(i);
        n += 1;
        let still = check_stop_set(&t2, &vocab, eos, bos, &base, &base, &none).0.iter().any(|r| r.0 == lost);
        if still {
            println!("MUTANT-MISSED mutate_texts_drop_{i}");
        } else {
            caught += 1;
            println!("MUTANT-CAUGHT mutate_texts_drop_{i}");
        }
    }
    let (an, ac) = arch_mutants();
    (n + an, caught + ac)
}

// ------------------------------------------------- arch coverage (I1)

const CONFIG_RS: &str = include_str!("../../laiath-engine-base/src/model/config.rs");

/// Quoted strings on the pattern side of the arms of a `match arch { ... }` fn body; the `_` arm and
/// comment lines are skipped; the body ends at the first closing brace (arms hold no braces).
fn arch_arms(src: &str) -> Vec<String> {
    let Some(fn_at) = src.find("fn from_arch_str") else { return Vec::new() };
    let rest = &src[fn_at..];
    let Some(m) = rest.find("match arch {") else { return Vec::new() };
    let body = &rest[m + "match arch {".len()..];
    let body = &body[..body.find('}').unwrap_or(body.len())];
    let (mut arms, mut continued) = (Vec::new(), false);
    for line in body.lines() {
        let t = line.trim();
        if t.starts_with("//") || t.is_empty() {
            continue;
        }
        let has_arrow = t.contains("=>");
        if has_arrow || continued || t.ends_with('|') {
            let lhs = t.split("=>").next().unwrap_or("");
            for (i, part) in lhs.split('"').enumerate() {
                if i % 2 == 1 {
                    arms.push(part.to_string());
                }
            }
        }
        continued = !has_arrow && t.ends_with('|');
    }
    arms.sort();
    arms.dedup();
    arms
}

/// One registry row for I1: (key, row arch, GGUF `general.architecture` if resolved, required).
type ArchRow = (String, String, Option<String>, bool);

/// Pure: coverage of the engine arch arms by registry rows. An arm is covered by >= 1 row that
/// resolved a GGUF whose `general.architecture` equals the row arch; a row with no resolved GGUF is
/// `unresolved` (red only when required; the arm stays pending); a differing arch is `mismatch` (red);
/// an arm with no row and no waiver is `ARCH-UNGUARDED`; a waiver needs a reason and is stale when the
/// arch has a row.
fn check_arch_coverage(
    arches: &[String],
    rows: &[ArchRow],
    waivers: &[(String, String)],
) -> (Vec<String>, Vec<String>) {
    let (mut lines, mut reds) = (Vec::new(), Vec::new());
    for a in arches {
        let mine: Vec<&ArchRow> = rows.iter().filter(|r| &r.1 == a).collect();
        let waiver = waivers.iter().find(|w| &w.0 == a);
        let (mut ok, mut pending) = (false, false);
        for (key, arch, got, required) in &mine {
            let status = match got {
                Some(g) if g == arch => {
                    ok = true;
                    "ok"
                }
                Some(_) => {
                    reds.push(format!("ARCH-MISMATCH {a} key={key}: GGUF general.architecture differs from row arch"));
                    "mismatch"
                }
                None => {
                    pending = true;
                    if *required {
                        reds.push(format!("ARCH-UNRESOLVED {a} key={key}: required row resolved no GGUF"));
                    }
                    "unresolved"
                }
            };
            lines.push(format!(
                "ARCH-COVERAGE arch={a} key={key} gguf_arch={} status={status} rows=1",
                got.as_deref().unwrap_or("none")
            ));
        }
        if let Some((_, reason)) = waiver {
            if reason.trim().is_empty() {
                reds.push(format!("ARCH-WAIVER {a}: waiver has no reason"));
            } else if !mine.is_empty() {
                reds.push(format!("ARCH-WAIVER {a}: stale waiver, the arch has a registry row"));
            } else {
                lines.push(format!("ARCH-COVERAGE arch={a} key=- gguf_arch=- status=waived rows=0"));
            }
        } else if mine.is_empty() {
            reds.push(format!("ARCH-UNGUARDED {a}: no registry row with this arch and no waiver"));
        } else if !ok && !pending {
            reds.push(format!("ARCH-UNGUARDED {a}: no row resolved to a matching GGUF"));
        }
    }
    (lines, reds)
}

fn arch_mutants() -> (usize, usize) {
    let arches: Vec<String> = ["a1", "b2"].map(String::from).to_vec();
    let row = |k: &str, a: &str, g: Option<&str>, req: bool| -> ArchRow {
        (k.to_string(), a.to_string(), g.map(String::from), req)
    };
    let base = vec![row("ka", "a1", Some("a1"), false), row("kb", "b2", Some("b2"), false)];
    assert!(check_arch_coverage(&arches, &base, &[]).1.is_empty(), "unmutated arch base must be green");
    let waiver = |a: &str, r: &str| vec![(a.to_string(), r.to_string())];
    assert!(
        check_arch_coverage(&arches, &base[1..], &waiver("a1", "user accepted: no weights available")).1.is_empty(),
        "a valid waiver for an arch without a row must be green"
    );
    let pending = vec![row("ka", "a1", None, false), base[1].clone()];
    assert!(check_arch_coverage(&arches, &pending, &[]).1.is_empty(), "an unresolved non-required row is not red");
    let (mut n, mut caught) = (0usize, 0usize);
    let mut run = |name: String, reds: Vec<String>| {
        n += 1;
        if reds.is_empty() {
            println!("MUTANT-MISSED {name}");
        } else {
            caught += 1;
            println!("MUTANT-CAUGHT {name}");
        }
    };
    for a in &arches {
        let kept: Vec<ArchRow> = base.iter().filter(|r| &r.1 != a).cloned().collect();
        run(format!("mutate_arch_drop_{a}"), check_arch_coverage(&arches, &kept, &[]).1);
    }
    run("mutate_arch_mismatch".into(), check_arch_coverage(&arches, &[row("ka", "a1", Some("zz"), false), base[1].clone()], &[]).1);
    run("mutate_arch_required_unresolved".into(), check_arch_coverage(&arches, &[row("ka", "a1", None, true), base[1].clone()], &[]).1);
    run("mutate_arch_waiver_reason".into(), check_arch_coverage(&arches, &base[1..], &waiver("a1", "  ")).1);
    run("mutate_arch_waiver_stale".into(), check_arch_coverage(&arches, &base, &waiver("a1", "user accepted: no weights available")).1);
    // parser mutants over a synthetic fn text
    let text = |arms: &str| format!("pub fn from_arch_str(arch: &str) -> Self {{\n    match arch {{\n{arms}        _ => X::Other,\n    }}\n}}\n");
    let full = "        // \"quoted\" => X::C,\n        \"a1\" | \"b2\" => X::A,\n        \"c3\" => X::C,\n";
    let want = vec!["a1".to_string(), "b2".to_string(), "c3".to_string()];
    assert_eq!(arch_arms(&text(full)), want, "arch_arms parser must read multi-pattern arms, skip comments and `_`");
    assert_eq!(arch_arms(&text("        \"a1\" |\n        \"b2\" => X::A,\n        \"c3\" => X::C,\n")), want, "multi-line pattern arm");
    for (name, arms) in [
        ("drop_arm", "        \"a1\" | \"b2\" => X::A,\n"),
        ("drop_alt", "        \"a1\" => X::A,\n        \"c3\" => X::C,\n"),
        ("add_arm", "        \"a1\" | \"b2\" => X::A,\n        \"c3\" => X::C,\n        \"d4\" => X::D,\n"),
    ] {
        let differs = arch_arms(&text(arms)) != want;
        run(format!("mutate_arch_parser_{name}"), if differs { vec!["differs".into()] } else { vec![] });
    }
    (n, caught)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_covers_engine_arches() {
    let arms = arch_arms(CONFIG_RS);
    println!("ARCH-ARMS parsed={} arms={}", arms.len(), arms.join(","));
    assert!(!arms.is_empty(), "ARCH-ARMS parsed=0: the from_arch_str parser found no arms");
    let reg: Value = serde_json::from_str(&read("tools/tok-conformance/models.json")).unwrap();
    let waivers: Vec<(String, String)> = reg["arch_waivers"]
        .as_object()
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect())
        .unwrap_or_default();
    let required = required_keys();
    let mut rows: Vec<ArchRow> = Vec::new();
    for (key, row) in registry() {
        let (Some(arch), Some(_)) = (row["arch"].as_str(), row["gguf_file"].as_str()) else { continue };
        let got = guard_gguf(&key, &row).map(|p| {
            let g = GgufFile::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display()));
            g.get_str("general.architecture").unwrap_or("").to_string()
        });
        let req = required.contains(&key);
        rows.push((key, arch.to_string(), got, req));
    }
    let (lines, reds) = check_arch_coverage(&arms, &rows, &waivers);
    for l in &lines {
        println!("{l}");
    }
    assert!(reds.is_empty(), "arch coverage failures:\n{}", reds.join("\n"));
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn registry_stop_set_mutants_are_caught() {
    let (n, caught) = stop_mutants();
    println!("MUTANTS enumerated={n} caught={caught}");
    assert!(n >= 8, "base set too small, drop loop shrank: n={n}");
    assert_eq!(n, caught, "a stop-set mutant was not caught");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}

