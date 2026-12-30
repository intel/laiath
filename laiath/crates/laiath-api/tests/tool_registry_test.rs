// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! tool_call registry fixtures (design record: docs/testing/feature-acceptance/tool_call.md).
//!
//! P1  parse(render_ref(value)) == value, argument types preserved, for every engine
//!     tool-format parser x every A7 schema type (`tool_roundtrip_schema_algebra`).
//! P2  streaming parse == whole parse at every A9 split (`tool_parse_split_invariant`).
//! P3  strings sampled from the tool-call grammar parse and validate against the schema
//!     (`grammar_subset_of_parser`); P5 terminal-state mask is asserted on the same samples.
//! P4  `supports_tools(arch) == registry tools.applicable` (`supports_tools_matches_registry`).
//!
//! The expected input is never rendered by the engine: `tools/tok-conformance/gen_tool_goldens.py`
//! renders it with the reference Jinja2 template and commits it as
//! `tools/tok-conformance/tool_fixtures/golden_<key>.json`. Recorded real model output
//! (`tools.fixtures` of a registry row) is an extra golden input to the same round trip.
//!
//! Negative control: `mutate_a7_<type>` drives the PUBLIC parser with a deliberately wrong
//! schema-type map for that type (the coercion fn is private) and requires the round trip to differ.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use laiath_api::protocol::openai::schema::Tool;
use laiath_api::tool_parser::minicpm5_xml::MiniCpm5XmlToolCallParser;
use laiath_api::tool_parser::qwen_xml::{build_tool_schemas, QwenXmlToolCallParser};
use laiath_api::tool_parser::Gemma4ToolCallParser;
use laiath_api::tool_parser::InvokeToolJsonParser;
use laiath_api::tool_parser::RecipientHeaderParser;
use laiath_api::tool_parser::ToolCallParser;
use laiath_grammar::{GrammarSession, GrammarSystem};
use serde_json::{json, Value};

type Schemas = HashMap<String, HashMap<String, String>>;

const A7_TYPES: [&str; 10] = [
    "bool", "int", "number", "string", "enum", "null", "array", "object", "nested", "optional",
];

/// Engine tool-format parsers. `tool_parser_enumeration_complete` fails when a new
/// `impl ToolCallParser for` appears under src/tool_parser without being listed here,
/// so a new format cannot be added without a round-trip row.
const PARSERS: [&str; 5] = ["qwen_xml", "minicpm5_xml", "gemma4", "invoke_tool_json", "recipient_header"];

// ---------------------------------------------------------------------------
// data loading
// ---------------------------------------------------------------------------

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn read_json(rel: &str) -> Value {
    let p = repo_root().join(rel);
    let s = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse {}: {e}", p.display()))
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Applic {
    Yes,
    No,
    Unverified,
}

struct Row {
    key: String,
    arch: String,
    /// `tokenizer.ggml.pre` of the row (`pre`), for the family key (server.rs `family_key(arch, pre)`).
    pre: Option<String>,
    /// Serving engine id (`engine`, default `laiath`); `npu` rows go through laiath-npu-engine.
    engine: String,
    template_sha256: String,
    applic: Applic,
    reason: String,
    fixtures: Vec<String>,
    /// Parser name from `tools.parser` (default `qwen_xml`); one of PARSERS.
    parser: String,
    /// True when the row names `tools.parser` itself.
    parser_explicit: bool,
    /// `tools.waived {reason, accepted_by}` (user-authored only); `None` when absent.
    waived: Option<(String, String)>,
}

fn registry() -> Vec<Row> {
    let reg = read_json("tools/tok-conformance/models.json");
    let models = reg["models"].as_object().expect("models.json: models object");
    let mut rows = Vec::new();
    for (key, m) in models {
        let tools = &m["tools"];
        let applic = match &tools["applicable"] {
            Value::Bool(true) if tools["unverified"] == json!(true) => Applic::Unverified,
            Value::Bool(true) => Applic::Yes,
            Value::Bool(false) => Applic::No,
            Value::String(s) if s == "unverified" => Applic::Unverified,
            other => panic!("registry row {key}: tools.applicable = {other} (want true/false/\"unverified\")"),
        };
        rows.push(Row {
            key: key.clone(),
            arch: m["arch"].as_str().unwrap_or_else(|| panic!("row {key}: arch")).to_string(),
            pre: m["pre"].as_str().map(str::to_string),
            engine: m["engine"].as_str().unwrap_or("laiath").to_string(),
            template_sha256: m["template_sha256"].as_str().unwrap_or("").to_string(),
            applic,
            reason: tools["reason"].as_str().unwrap_or("").to_string(),
            parser: match tools["parser"].as_str() {
                None => "qwen_xml".to_string(),
                Some(p) if PARSERS.contains(&p) => p.to_string(),
                Some(p) => panic!("registry row {key}: unknown tools.parser {p:?} (want one of {PARSERS:?})"),
            },
            parser_explicit: tools["parser"].as_str().is_some(),
            fixtures: tools["fixtures"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                .unwrap_or_default(),
            waived: tools["waived"].as_object().map(|w| {
                (
                    w.get("reason").and_then(Value::as_str).unwrap_or("").to_string(),
                    w.get("accepted_by").and_then(Value::as_str).unwrap_or("").to_string(),
                )
            }),
        });
    }
    assert!(!rows.is_empty(), "registry has no rows");
    rows
}

struct Case {
    ty: String,
    omitted: bool,
    tools: Vec<Value>,
    calls: Vec<(String, Value)>,
    rendered: String,
}

fn load_golden(row: &Row) -> Vec<Case> {
    let g = read_json(&format!("tools/tok-conformance/tool_fixtures/golden_{}.json", row.key));
    assert_eq!(
        g["template_sha256"].as_str().unwrap_or(""),
        row.template_sha256,
        "golden_{}.json was rendered from a different template than the registry row (rerun gen_tool_goldens.py)",
        row.key
    );
    g["cases"]
        .as_array()
        .expect("golden cases")
        .iter()
        .map(|c| Case {
            ty: c["type"].as_str().unwrap().to_string(),
            omitted: c["omitted"] == json!(true),
            tools: c["tools"].as_array().unwrap().clone(),
            calls: c["calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| (x["name"].as_str().unwrap().to_string(), x["arguments"].clone()))
                .collect(),
            rendered: c["rendered"].as_str().unwrap().to_string(),
        })
        .collect()
}

fn schemas_of(tools: &[Value]) -> Schemas {
    let parsed: Vec<Tool> = tools
        .iter()
        .map(|t| serde_json::from_value(t.clone()).expect("tool def"))
        .collect();
    build_tool_schemas(Some(&parsed))
}

// ---------------------------------------------------------------------------
// parse helpers
// ---------------------------------------------------------------------------

fn make_parser(parser: &str, schemas: Schemas) -> Box<dyn ToolCallParser> {
    match parser {
        "qwen_xml" => Box::new(QwenXmlToolCallParser::with_tool_schemas(schemas)),
        "minicpm5_xml" => Box::new(MiniCpm5XmlToolCallParser::with_tool_schemas(schemas)),
        "gemma4" => Box::new(Gemma4ToolCallParser::with_tool_schemas(schemas)),
        "invoke_tool_json" => Box::new(InvokeToolJsonParser::with_tool_schemas(schemas)),
        "recipient_header" => Box::new(RecipientHeaderParser::with_tool_schemas(schemas)),
        other => panic!("unknown parser {other}"),
    }
}

/// (index, id, name, args)
type ParsedCall = (u32, Option<String>, String, Value);

fn parse_chunks(parser: &str, schemas: &Schemas, chunks: &[&str]) -> (String, Vec<ParsedCall>) {
    let mut p = make_parser(parser, schemas.clone());
    let mut prose = String::new();
    let mut calls = Vec::new();
    for c in chunks {
        let out = p.feed(c);
        prose.push_str(&out.prose);
        for d in out.tool_calls {
            let f = d.function.as_ref();
            let name = f.and_then(|f| f.name.clone()).unwrap_or_default();
            let args = match f.and_then(|f| f.arguments.as_deref()) {
                None => json!({}),
                Some(a) => serde_json::from_str(a).unwrap_or_else(|_| json!({"__unparseable_args": a})),
            };
            // Ids are random per call (`call_<uuid>`), so two parses of the
            // same text never share one: keep only presence + format.
            let id = d.id.as_ref().map(|id| {
                assert!(id.starts_with("call_"), "tool-call id {id:?} lacks call_ prefix");
                "call_*".to_string()
            });
            calls.push((d.index, id, name, args));
        }
    }
    (prose, calls)
}

fn name_args(calls: &[ParsedCall]) -> Vec<(String, Value)> {
    calls.iter().map(|c| (c.2.clone(), c.3.clone())).collect()
}

fn char_boundaries(s: &str) -> Vec<usize> {
    (1..s.len()).filter(|i| s.is_char_boundary(*i)).collect()
}

/// P1 over one rendered text; returns Err(description) on mismatch.
fn roundtrip(parser: &str, schemas: &Schemas, text: &str, expected: &[(String, Value)]) -> Result<(), String> {
    let (_, calls) = parse_chunks(parser, schemas, &[text]);
    let got = name_args(&calls);
    if got == expected {
        Ok(())
    } else {
        Err(format!("expected {expected:?}\n   got {got:?}\n  text {text:?}"))
    }
}

/// P2 over one text: every 2-way split and the per-char stream equal the whole parse.
fn split_invariant(parser: &str, schemas: &Schemas, text: &str) -> Result<usize, String> {
    let whole = parse_chunks(parser, schemas, &[text]);
    let mut n = 0;
    for k in char_boundaries(text) {
        let split = parse_chunks(parser, schemas, &[&text[..k], &text[k..]]);
        if split != whole {
            return Err(format!("split at {k} differs: {split:?} vs whole {whole:?} (text {text:?})"));
        }
        n += 1;
    }
    let chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
    let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
    let per_char = parse_chunks(parser, schemas, &refs);
    if per_char != whole {
        return Err(format!("per-char stream differs: {per_char:?} vs whole {whole:?}"));
    }
    Ok(n + 1)
}

// ---------------------------------------------------------------------------
// recorded fixtures
// ---------------------------------------------------------------------------

struct Fixture {
    path: String,
    raw_output: String,
    expected: Vec<(String, Value)>,
    schemas: Schemas,
}

/// A fixture counts as recorded when model_sha256 and captured_at are non-empty.
fn load_recorded_fixture(path: &str) -> Option<Fixture> {
    // A row whose listed fixtures are not captured yet is pending (not a panic); a present
    // but malformed file still panics in `read_json`.
    if !repo_root().join(path).is_file() {
        return None;
    }
    let v = read_json(path);
    let nonempty = |k: &str| v[k].as_str().map(|s| !s.is_empty()).unwrap_or(false);
    if !(nonempty("model_sha256") && nonempty("captured_at") && nonempty("raw_output") && v["expected_calls"].is_array()) {
        return None;
    }
    let (Some(calls), Some(raw_output)) = (v["expected_calls"].as_array(), v["raw_output"].as_str()) else {
        return None;
    };
    let expected = calls
        .iter()
        .map(|c| (c["name"].as_str().unwrap_or("").to_string(), c["arguments"].clone()))
        .collect();
    // Optional extra field `tools` (OpenAI tool defs) enables schema-aware coercion.
    let schemas = v["tools"].as_array().map(|t| schemas_of(t)).unwrap_or_default();
    Some(Fixture {
        path: path.to_string(),
        raw_output: raw_output.to_string(),
        expected,
        schemas,
    })
}

fn recorded_fixtures(row: &Row) -> Vec<Fixture> {
    row.fixtures.iter().filter_map(|p| load_recorded_fixture(p)).collect()
}

fn row_pending(row: &Row) -> bool {
    !matches!(row.applic, Applic::No) && (row.applic == Applic::Unverified || row.fixtures.is_empty() || recorded_fixtures(row).len() != row.fixtures.len())
}

/// Rows the golden-driven tests (P1/P2/mutants) run on: `tools.applicable != false`, minus a pending row
/// that has no golden yet (`gen_tool_goldens.py` has not captured it; `tool_guard_pending_zero` keeps it red).
fn golden_rows() -> Vec<Row> {
    registry()
        .into_iter()
        .filter(|r| r.applic != Applic::No)
        .filter(|r| {
            let has = repo_root().join(format!("tools/tok-conformance/tool_fixtures/golden_{}.json", r.key)).is_file();
            has || !row_pending(r)
        })
        .collect()
}

/// A waiver counts only when user-authored: `accepted_by == "user"` and a reason of >= 15 chars.
fn row_waiver_valid(row: &Row) -> bool {
    matches!(&row.waived, Some((reason, by)) if by == "user" && reason.trim().chars().count() >= 15)
}

// ---------------------------------------------------------------------------
// P1 / P2
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn tool_parser_enumeration_complete() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/tool_parser");
    let mut impls = 0;
    for e in std::fs::read_dir(&dir).expect("src/tool_parser") {
        let p = e.unwrap().path();
        if p.extension().map(|x| x == "rs").unwrap_or(false) {
            let s = std::fs::read_to_string(&p).unwrap();
            impls += s.lines().filter(|l| l.starts_with("impl ToolCallParser for")).count();
        }
    }
    assert_eq!(
        impls,
        PARSERS.len(),
        "src/tool_parser has {impls} `impl ToolCallParser for`, PARSERS lists {}: add the new format to PARSERS and a registry fixture row",
        PARSERS.len()
    );
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn tool_roundtrip_schema_algebra() {
    let mut typed: BTreeMap<String, String> = BTreeMap::new();
    let (mut n_cases, mut n_fix) = (0, 0);
    let mut rows_run = 0;
    for row in golden_rows().iter() {
        rows_run += 1;
        let cases = load_golden(row);
        for ty in A7_TYPES {
            assert!(cases.iter().any(|c| c.ty == ty), "golden_{} has no case for A7 type {ty}", row.key);
        }
        {
            let parser = row.parser.as_str();
            assert!(
                row.parser_explicit || parser == "qwen_xml",
                "row {} has no tools.parser but resolves to {parser}",
                row.key
            );
            println!("TOOLS-PARSER {} parser={parser}", row.key);
            for c in &cases {
                let schemas = schemas_of(&c.tools);
                if let Err(e) = roundtrip(parser, &schemas, &c.rendered, &c.calls) {
                    panic!("P1 row={} parser={parser} type={} omitted={}: {e}", row.key, c.ty, c.omitted);
                }
                n_cases += 1;
                if let Some((f, ps)) = c.calls.first().and_then(|(f, _)| schemas.get(f).map(|m| (f, m))) {
                    if let Some(t) = ps.get("p") {
                        let known = ["string", "boolean", "integer", "number", "object", "array"].contains(&t.as_str());
                        typed.insert(c.ty.clone(), if known { "schema".into() } else { format!("blind({f}:{t})") });
                    }
                }
            }
            for fx in recorded_fixtures(row) {
                if let Err(e) = roundtrip(parser, &fx.schemas, &fx.raw_output, &fx.expected) {
                    panic!("P1 recorded fixture {} row={} parser={parser}: {e}", fx.path, row.key);
                }
                n_fix += 1;
            }
        }
    }
    assert!(rows_run > 0, "no registry row with tools.applicable != false");
    for (t, how) in &typed {
        println!("A7 type={t} typed={how}");
    }
    println!("tool_roundtrip rows={rows_run} cases={n_cases} recorded_fixtures={n_fix}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn tool_parse_split_invariant() {
    let mut splits = 0;
    for row in golden_rows().iter() {
        let cases = load_golden(row);
        {
            let parser = row.parser.as_str();
            for c in &cases {
                match split_invariant(parser, &schemas_of(&c.tools), &c.rendered) {
                    Ok(n) => splits += n,
                    Err(e) => panic!("P2 row={} parser={parser} type={}: {e}", row.key, c.ty),
                }
            }
            for fx in recorded_fixtures(row) {
                match split_invariant(parser, &fx.schemas, &fx.raw_output) {
                    Ok(n) => splits += n,
                    Err(e) => panic!("P2 recorded fixture {}: {e}", fx.path),
                }
            }
        }
    }
    println!("tool_parse_split_invariant splits_checked={splits}");
}

// ---------------------------------------------------------------------------
// P4: registry consistency, N/A, pending
// ---------------------------------------------------------------------------

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn supports_tools_matches_registry() {
    for row in registry() {
        // A row served by laiath-npu-engine (`engine: npu`) shares its GGUF arch string with a
        // GPU-served model (qwen4exp: Qwen3.8-Flash-Next on the GPU, qwen4-4b-dsl on the NPU);
        // its tool support is decided by that engine, which refuses `tools` itself
        // (laiath-npu-engine/src/request.rs check_supported), not by the arch table.
        if row.engine == "npu" {
            assert_eq!(
                row.applic,
                Applic::No,
                "row {}: laiath-npu-engine refuses tools (request.rs check_supported), registry must say tools.applicable=false",
                row.key
            );
            println!("NPU-ENGINE {} arch={} tools refused by laiath-npu-engine", row.key, row.arch);
            continue;
        }
        // Same key the server gates on (server.rs: family_key(general.architecture, tokenizer.ggml.pre)).
        let family = laiath_model::arches::family_key(&row.arch, row.pre.as_deref());
        let engine = laiath_model::arches::supports_tools(family);
        // Unverified rows carry the engine's current assumption (qwen35, arches.rs:34-43):
        // the engine must still claim support; GUARD-PENDING keeps the gate red until a
        // real fixture is recorded (Q6).
        let want = row.applic != Applic::No;
        assert_eq!(
            engine, want,
            "row {} arch {}: supports_tools={engine} but registry tools.applicable={:?}",
            row.key, row.arch, row.applic
        );
        if row.applic == Applic::Unverified {
            println!("UNVERIFIED {} tool_call arch={} (tier1 canary needed)", row.key, row.arch);
        }
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn tool_guard_pending_zero() {
    let rows = registry();
    let (mut pending, mut waived, mut applicable) = (0, 0, 0);
    let na_keys: Vec<&str> = rows.iter().filter(|r| r.applic == Applic::No).map(|r| r.key.as_str()).collect();
    println!(
        "GUARD-NA count={} rows={}",
        na_keys.len(),
        if na_keys.is_empty() { "-".to_string() } else { na_keys.join(",") }
    );
    for row in &rows {
        match row.applic {
            Applic::No => {
                assert!(!row.reason.trim().is_empty(), "row {}: tools.applicable=false needs a reason", row.key);
                println!("GUARD-NA {} tool_call reason={}", row.key, row.reason);
            }
            _ => {
                applicable += 1;
                let state = if !row_pending(row) {
                    "ok"
                } else if row_waiver_valid(row) {
                    waived += 1;
                    "waived"
                } else {
                    pending += 1;
                    println!(
                        "GUARD-PENDING {} tool_call: no recorded fixture with model_sha256 and captured_at, no valid user waiver (applic={:?})",
                        row.key, row.applic
                    );
                    "pending"
                };
                println!("TOOLS-ROW {} state={state}", row.key);
            }
        }
    }
    println!("GUARD-PENDING count={pending} waived={waived} applicable_rows={applicable}");
    assert_eq!(pending, 0, "{pending} applicable registry row(s) lack a recorded tool_call fixture or a user waiver");
}

// ---------------------------------------------------------------------------
// P3 / P5: grammar vs parser
// ---------------------------------------------------------------------------

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

const MAX_STEPS: usize = 4000;

/// Sample one complete single tool call from the grammar with the approximate single-byte
/// tokenizer; returns the text and the session positioned right after `</tool_call>`.
fn sample_call(system: &GrammarSystem, tools: &[Value], rng: &mut Lcg) -> (String, GrammarSession) {
    let mut s = GrammarSession::for_tool_choice_required(system, tools, false).expect("grammar session");
    let trie = system.tok_env().tok_trie();
    let eos = trie.eos_token();
    let mut text = String::new();
    for _ in 0..MAX_STEPS {
        if s.is_stopped() {
            return (text, s);
        }
        // compute_mask_or_eos never poisons the matcher at the terminal state.
        let mask = s.compute_mask_or_eos().expect("compute_mask_or_eos");
        if text.ends_with("</tool_call>") && s.is_accepting().unwrap_or(false) {
            return (text, s);
        }
        let cands: Vec<(u32, u8)> = mask
            .iter()
            .filter(|t| *t != eos)
            .filter_map(|t| {
                let b = trie.token(t);
                (b.len() == 1 && b[0].is_ascii()).then(|| (t, b[0]))
            })
            .collect();
        assert!(!cands.is_empty(), "no sampleable token after {text:?}");
        let (t, b) = cands[(rng.next() as usize) % cands.len()];
        s.consume_token(t).expect("consume_token");
        text.push(b as char);
    }
    panic!("grammar sample did not complete within {MAX_STEPS} steps: {text:?}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn grammar_subset_of_parser() {
    let system = GrammarSystem::for_tests().expect("grammar system");
    let trie_open = system.tok_env().tokenize("<")[0];
    let eos = system.tok_env().tok_trie().eos_token();
    let schemas_by_type: BTreeMap<&str, Value> = [
        ("bool", json!({"type": "boolean"})),
        ("int", json!({"type": "integer"})),
        ("enum", json!({"type": "string", "enum": ["celsius", "2"]})),
        ("number", json!({"type": "number"})),
        ("string", json!({"type": "string"})),
        ("null", json!({"type": "null"})),
        ("array", json!({"type": "array"})),
        ("object", json!({"type": "object"})),
        ("nested", json!({"type": "object", "properties": {"a": {"type": "object"}}})),
        ("optional", json!({"type": "string"})),
    ]
    .into_iter()
    .collect();
    let mut rng = Lcg(0x5eed_1234);
    let mut samples = 0;
    for ty in A7_TYPES {
        let schema = &schemas_by_type[ty];
        // Only enum / boolean / integer are constrained by the grammar (qwen_envelope.rs:102-108);
        // every other type is a free-text terminal, recorded not claimed.
        let constrained = matches!(ty, "enum" | "bool" | "int");
        if !constrained {
            println!("GRAMMAR-FREE type={ty}");
            continue;
        }
        let name = format!("f_{ty}");
        let tools = vec![json!({
            "type": "function",
            "function": {"name": name, "parameters": {"type": "object", "properties": {"p": schema}, "required": ["p"]}}
        })];
        let parser_schemas = schemas_of(&tools);
        for i in 0..16 {
            let (text, mut s) = sample_call(&system, &tools, &mut rng);
            let (_, calls) = parse_chunks("qwen_xml", &parser_schemas, &[&text]);
            assert_eq!(calls.len(), 1, "type={ty} sample {i}: parser found {} calls in {text:?}", calls.len());
            assert_eq!(calls[0].2, name, "type={ty} sample {i}: name in {text:?}");
            let v = &calls[0].3["p"];
            let ok = match ty {
                "bool" => v.is_boolean(),
                // a JSON integer, or an all-digit String longer than 19 digits (the grammar's integer
                // is unbounded; the parser keeps a run past i64 as a String). Any other String or a float fails.
                "int" => {
                    if v.is_i64() || v.is_u64() {
                        true
                    } else if let Some(d) = v.as_str().map(|s| s.strip_prefix('-').unwrap_or(s)) {
                        let long_run = d.len() > 19 && d.chars().all(|c| c.is_ascii_digit());
                        if long_run {
                            println!("UNBOUNDED-INT type=int len={}", d.len());
                        }
                        long_run
                    } else {
                        false
                    }
                }
                "enum" => matches!(v.as_str(), Some("celsius") | Some("2")),
                _ => unreachable!(),
            };
            assert!(ok, "type={ty} sample {i}: grammar-accepted text parsed to {v} (text {text:?})");
            // P5: at the end of the call, a second <tool_call> is masked out and EOS is allowed.
            let m = s.compute_mask_or_eos().expect("P5: compute_mask_or_eos at terminal state");
            assert!(m.is_allowed(eos), "P5 type={ty}: EOS not allowed after a complete call");
            assert!(!m.is_allowed(trie_open), "P5 type={ty}: a second <tool_call> is allowed (single grammar)");
            samples += 1;
        }
    }
    println!("grammar_subset samples={samples}");
}

// ---------------------------------------------------------------------------
// negative control: one mutant per A7 type
// ---------------------------------------------------------------------------

/// (wrong declared type, optional text transform of the rendered call).
/// The coercion is private, so the mutation is a wrong schema-type map given to the public parser.
/// `null` is hoisted above the schema in the coercion, so its mutant also respells the null token
/// as the Python literal `None`, which only the blind path maps back to null.
fn mutant_spec(ty: &str) -> (&'static str, fn(&str) -> String) {
    fn id(s: &str) -> String {
        s.to_string()
    }
    fn none_literal(s: &str) -> String {
        s.replace("\nnull\n</parameter>", "\nNone\n</parameter>")
    }
    match ty {
        "string" | "enum" | "optional" => ("integer", id),
        "null" => ("string", none_literal),
        _ => ("string", id),
    }
}

fn run_mutant(ty: &str) -> bool {
    let (wrong, transform) = mutant_spec(ty);
    let mut compared = 0;
    let mut caught = false;
    for row in golden_rows().iter().filter(|r| r.parser == "qwen_xml") {
        for c in load_golden(row).iter().filter(|c| c.ty == ty && !c.omitted) {
            let schemas = schemas_of(&c.tools);
            // baseline must be green or the mutant proves nothing
            roundtrip(&row.parser, &schemas, &c.rendered, &c.calls)
                .unwrap_or_else(|e| panic!("mutant baseline broken for type={ty} row={}: {e}", row.key));
            let mut mutated = schemas.clone();
            if let Some(t) = mutated.get_mut(&c.calls[0].0).and_then(|m| m.get_mut("p")) {
                *t = wrong.to_string();
            }
            let text = transform(&c.rendered);
            compared += 1;
            if roundtrip(&row.parser, &mutated, &text, &c.calls).is_err() {
                caught = true;
            }
        }
    }
    assert!(compared > 0, "no golden case for type {ty}");
    if caught {
        println!("MUTANT-CAUGHT mutate_a7_{ty}");
    }
    caught
}

macro_rules! mutant_tests {
    ($($name:ident => $ty:literal),* $(,)?) => {
        $(
            #[laiath_test_macros::laiath_test(
                wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
                model="model-agnostic", feature="none", exe="none", api="none",
                judgment="deterministic-assert",
            )]
            #[test]
            fn $name() {
                assert!(run_mutant($ty), "mutant for A7 type {} survived: wrong schema type did not change the round trip", $ty);
            }
        )*
    };
}

mutant_tests! {
    mutate_a7_bool => "bool",
    mutate_a7_int => "int",
    mutate_a7_number => "number",
    mutate_a7_string => "string",
    mutate_a7_enum => "enum",
    mutate_a7_null => "null",
    mutate_a7_array => "array",
    mutate_a7_object => "object",
    mutate_a7_nested => "nested",
    mutate_a7_optional => "optional",
}

/// gemma4 negative control: a typed bare top-level value (`p:0`) respelled as a quoted string
/// (`p:<|"|>0<|"|>`) must change the parsed arguments, so the round trip must fail.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mutate_g4_typed_value_quoted() {
    let mut n = 0;
    for row in golden_rows().iter().filter(|r| r.parser == "gemma4") {
        for c in load_golden(row).iter().filter(|c| matches!(c.ty.as_str(), "int" | "number" | "bool" | "null") && !c.omitted) {
            let schemas = schemas_of(&c.tools);
            roundtrip("gemma4", &schemas, &c.rendered, &c.calls)
                .unwrap_or_else(|e| panic!("mutant baseline broken for type={} row={}: {e}", c.ty, row.key));
            let mutated = c
                .rendered
                .replacen("{p:", "{p:<|\"|>", 1)
                .replacen("}<tool_call|>", "<|\"|>}<tool_call|>", 1);
            assert_ne!(mutated, c.rendered, "mutation did not apply to {:?}", c.rendered);
            assert!(
                roundtrip("gemma4", &schemas, &mutated, &c.calls).is_err(),
                "quoted typed value survived for type={} text {mutated:?}",
                c.ty
            );
            n += 1;
        }
    }
    assert!(n >= 4, "only {n} gemma4 typed cases");
    println!("MUTANT-CAUGHT mutate_g4_typed_value_quoted cases={n}");
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn mutants_enumerated_equals_caught() {
    let enumerated = A7_TYPES.len();
    let caught = A7_TYPES.iter().filter(|t| run_mutant(t)).count();
    println!("MUTANTS enumerated={enumerated} caught={caught}");
    assert_eq!(enumerated, caught);
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="none", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn minicpm5_xml_deep_nesting_no_abort() {
    use laiath_api::protocol::openai::schema::ToolCallDelta;
    let schemas = || -> Schemas {
        HashMap::from([("f".to_string(), HashMap::from([("v".to_string(), "array".to_string())]))])
    };
    let text = |v: &str| format!("<function name=\"f\"><param name=\"v\">{v}</param></function>");
    let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));

    // One call named `f` out of whole-text feed: arguments are valid JSON.
    let whole = |v: &str| -> Value {
        let mut p = MiniCpm5XmlToolCallParser::with_tool_schemas(schemas());
        let out = p.feed(&text(v));
        assert_eq!(out.tool_calls.len(), 1);
        let f = out.tool_calls[0].function.as_ref().unwrap();
        assert_eq!(f.name.as_deref(), Some("f"));
        serde_json::from_str(f.arguments.as_deref().unwrap()).expect("arguments are valid JSON")
    };
    // Same text through feed_streaming in 7-char chunks: name once, argument fragments joined.
    let streamed = |v: &str| -> Value {
        let t = text(v);
        let chars: Vec<char> = t.chars().collect();
        let mut p = MiniCpm5XmlToolCallParser::with_tool_schemas(schemas());
        let mut deltas: Vec<ToolCallDelta> = Vec::new();
        for ch in chars.chunks(7) {
            let piece: String = ch.iter().collect();
            deltas.extend(p.feed_streaming(&piece).tool_call_deltas);
        }
        let names: Vec<_> = deltas
            .iter()
            .filter_map(|d| d.function.as_ref().and_then(|f| f.name.clone()))
            .filter(|n| !n.is_empty())
            .collect();
        assert_eq!(names, vec!["f".to_string()]);
        let args: String = deltas
            .iter()
            .filter_map(|d| d.function.as_ref().and_then(|f| f.arguments.clone()))
            .collect();
        serde_json::from_str(&args).expect("streamed arguments are valid JSON")
    };

    // (a) 100000-deep value: no stack overflow on parse or drop.
    let huge = deep(100_000);
    drop(whole(&huge));
    drop(streamed(&huge));

    // (b) 100-deep value: `v` is a JSON array nested 100 deep.
    let hundred = deep(100);
    for args in [whole(&hundred), streamed(&hundred)] {
        let mut cur = &args["v"];
        let mut depth = 0;
        while let Some(inner) = cur.as_array() {
            depth += 1;
            match inner.first() {
                Some(n) => cur = n,
                None => break,
            }
        }
        assert_eq!(depth, 100);
    }
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
