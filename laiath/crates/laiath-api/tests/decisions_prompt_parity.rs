// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! V03: the decisions prompt LAIATH renders is byte-identical to MS1 `sld.prompt` + the HF chat
//! template (thinking off) for every golden row, for the 4B and 0.8B Instant templates.
//! Fixture: `workloads/decisions/prompt_parity.json` (see `gen_prompt_parity_fixture.py`).
//! Ungated on purpose: the decisions module needs neither sycl nor http.

use laiath_api::decisions::{prompt, schema};
use laiath_model::jinja_render;
use laiath_model::tokenizer::ChatMessage;
use serde_json::{json, Value};

const FIXTURE: &str = include_str!("../../../../workloads/decisions/prompt_parity.json");

fn first_diff(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()))
}

fn tail(s: &str, from: usize) -> String {
    let from = from.saturating_sub(40).min(s.len());
    String::from_utf8_lossy(&s.as_bytes()[from..(from + 120).min(s.len())]).escape_debug().to_string()
}

fn check(model: &str) {
    let fx: Value = serde_json::from_str(FIXTURE).expect("fixture json");
    let tpl = fx["templates"][model].as_str().expect("template");
    let env = jinja_render::build_environment(tpl).expect("template compiles");
    let render = |m: &[ChatMessage]| {
        jinja_render::render(&env, m, &[], true, Some(false)).map_err(|e| e.to_string())
    };
    let (mut n, mut bad) = (0usize, 0usize);
    for r in fx["rows"].as_array().expect("rows").iter().filter(|r| r["model"] == model) {
        n += 1;
        let body = json!({"model": "m", "input": r["input"], "questions": [r["question"]]});
        let req = schema::parse_body(body.to_string().as_bytes()).expect("parse_body");
        let row = prompt::row_from_question(&req.state, &req.questions[0]);
        let got = prompt::render_prompt(&render, &row).expect("render_prompt");
        let want = r["text"].as_str().expect("text");
        if got != want {
            bad += 1;
            let off = first_diff(&got, want);
            eprintln!("MISMATCH row {n} offset {off}\n got : {}\n want: {}", tail(&got, off), tail(want, off));
        }
    }
    // Written to the real stdout: libtest swallows `println!` of a passing test without --nocapture.
    use std::io::Write;
    #[allow(clippy::explicit_write)] // explicit stdout write: libtest swallows println! of a passing test
    let _ = writeln!(std::io::stdout(), "PARITY model={model} rows={n} mismatches={bad}");
    assert_eq!((n, bad), (137, 0));
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Pre-Checkin,CI",
    tier = "T1",
    status = "active",
    needs_gpu = "no",
    model = "model-agnostic",
    feature = "none",
    exe = "laiath-api",
    api = "none",
    judgment = "deterministic-assert",
)]
#[test]
fn decisions_prompt_parity_4b() {
    check("4b");
}

#[laiath_test_macros::laiath_test(
    wl = "ALL",
    suite = "Pre-Checkin,CI",
    tier = "T1",
    status = "active",
    needs_gpu = "no",
    model = "model-agnostic",
    feature = "none",
    exe = "laiath-api",
    api = "none",
    judgment = "deterministic-assert",
)]
#[test]
fn decisions_prompt_parity_08() {
    check("08");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
