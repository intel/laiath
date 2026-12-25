// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! WP-S1q29b: Q2 real-text quality gate for the D-b numerics change (plan.md 34.17.4, 34.17.9 (d), 34.17.10 (a)-(k)).
//!
//! `q4e_tf_record` runs prefill + 256 greedy m = 1 decode steps per prompt on the built kernel and stores ids plus the
//! top-64 logprobs and the log of the remaining mass of every step. `q4e_tf_compare` feeds the stored ids (teacher
//! forced, no sampling) on the built kernel and compares: self mode (same kernel blob) asserts determinism, compare mode
//! asserts the B3 bounds. Test code only.

use crate::model::forward::qwen4exp::decode_step_qwen4exp;
use crate::model::forward::qwen4exp_prefill::prefill_qwen4exp;
use crate::model::forward::qwen4exp_rows::tests::{fresh, load_trunk};
use crate::model::forward_result::DecodeOpts;
use serde_json::{json, Value};

const N_STEPS: usize = 256;
const TOPK: usize = 64;
const PROMPTS: [&str; 4] = ["chat", "code", "zh_prose", "zh_code"];

// Bounds of plan.md 34.17.9 (d) / 34.17.10 (d): N = 4 x 256 = 1024, allowed_flips = max(1, floor(0.001 N)) = 1,
// every flip only at an old top-2 margin <= 1e-3 nats, mean KL <= 2e-6 nats, p99 KL <= 6e-5.
const N_TOTAL: usize = PROMPTS.len() * N_STEPS;
const ALLOWED_FLIPS: usize = 1;
const FLIP_MARGIN_MAX: f64 = 1e-3;
const KL_MEAN_MAX: f64 = 2e-6;
const KL_P99_MAX: f64 = 6e-5;

/// The fixture (RT-365 / 34.17.10 (a)); a test constant, no env.
fn testdata(name: &str) -> String {
    laiath_test_meta::manifest_dir!().join("src/model/testdata").join(name).to_string_lossy().into_owned()
}
fn fixture() -> String {
    testdata("q4e-tf-logits.json")
}
fn chat_code_prompts() -> String {
    testdata("q4e_chat_code_prompts.json")
}
fn draft_prompts() -> String {
    testdata("q4e_draft_vocab_prompts.json")
}
const KERNEL_SRC: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../laiath-kernels/sycl/dequant_matvec_iq.cpp"));

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for i in 0..5 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Git blob SHA-1 of `bytes` (`blob <len>\0<bytes>`), hex.
fn git_blob_sha1(bytes: &[u8]) -> String {
    let mut buf = format!("blob {}\0", bytes.len()).into_bytes();
    buf.extend_from_slice(bytes);
    sha1(&buf).iter().map(|b| format!("{b:02x}")).collect()
}

/// Blob of the built kernel source, CRLF -> LF first (RT-365).
fn kblob() -> String {
    let mut lf = Vec::with_capacity(KERNEL_SRC.len());
    let mut i = 0;
    while i < KERNEL_SRC.len() {
        if KERNEL_SRC[i] == b'\r' && KERNEL_SRC.get(i + 1) == Some(&b'\n') {
            i += 1;
            continue;
        }
        lf.push(KERNEL_SRC[i]);
        i += 1;
    }
    git_blob_sha1(&lf)
}

fn read_json(path: &str) -> Value {
    let s = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&s).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

fn prompt_text(name: &str) -> String {
    let src = if name == "chat" || name == "code" { chat_code_prompts() } else { draft_prompts() };
    read_json(&src)[name].as_str().unwrap_or_else(|| panic!("prompt {name} missing in {src}")).to_string()
}

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b as u32
}

fn logsumexp(it: impl Iterator<Item = f64>, max: f64) -> f64 {
    let s: f64 = it.map(|x| (x - max).exp()).sum();
    max + s.ln()
}

/// Logprobs (f64) of `ids` and the log of the mass outside `ids`.
fn lp_of(logits: &[f32], ids: &[u32]) -> (Vec<f64>, f64) {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = logsumexp(logits.iter().map(|&x| x as f64), max);
    let mut in_top = vec![false; logits.len()];
    for &i in ids {
        in_top[i as usize] = true;
    }
    let rest_max = logits.iter().enumerate().filter(|(i, _)| !in_top[*i]).map(|(_, &x)| x as f64).fold(f64::NEG_INFINITY, f64::max);
    let rest = logsumexp(logits.iter().enumerate().filter(|(i, _)| !in_top[*i]).map(|(_, &x)| x as f64), rest_max) - lse;
    (ids.iter().map(|&i| logits[i as usize] as f64 - lse).collect(), rest)
}

/// Top-`TOPK` ids by logit (descending, lower id first on ties).
fn top_ids(logits: &[f32]) -> Vec<u32> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap().then(a.cmp(&b)));
    idx.truncate(TOPK);
    idx
}

/// Prefill `ids` then call `step(i, &logits) -> next token id` after each of `N_STEPS` m = 1 decode steps; the step
/// callback returns the id to feed at step i + 1 (the first fed id is `first`).
fn run_steps(
    weights: &crate::model::weights::ModelWeights,
    gpu: &laiath_kernels::gpu::GpuDevice,
    ids: &[u32],
    mut feed: impl FnMut(usize, Option<&[f32]>) -> u32,
    mut on_logits: impl FnMut(usize, &[f32]),
) {
    let max_ctx = ids.len() + N_STEPS + 64;
    let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
    gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
    let r = prefill_qwen4exp(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill");
    let mut tok = feed(0, Some(&r.logits));
    for i in 0..N_STEPS {
        let l = decode_step_qwen4exp(weights, tok, &mut session, gpu, Some(&mut gc), DecodeOpts::default())
            .expect("decode step")
            .logits;
        on_logits(i, &l);
        if i + 1 < N_STEPS {
            tok = feed(i + 1, Some(&l));
        }
    }
}

/// U1: record on the built kernel.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_tf_record() {
    let Some((gpu, weights)) = load_trunk() else { return };
    let tok = crate::model::tokenizer::Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let kb = kblob();
    let mut out_prompts = Vec::new();
    for name in PROMPTS {
        let ids = tok.encode(&prompt_text(name));
        assert!(!ids.is_empty(), "{name}: empty token list");
        let mut fed: Vec<u32> = Vec::new();
        let mut steps: Vec<Value> = Vec::new();
        run_steps(
            &weights,
            &gpu,
            &ids,
            |i, l| {
                let t = argmax(l.expect("logits"));
                debug_assert_eq!(fed.len(), i);
                fed.push(t);
                t
            },
            |_, l| {
                let top = top_ids(l);
                let (lps, rest) = lp_of(l, &top);
                steps.push(json!({ "top": top.iter().zip(&lps).map(|(&i, &p)| json!([i, p])).collect::<Vec<_>>(), "rest": rest }));
            },
        );
        assert_eq!(fed.len(), N_STEPS, "{name}: fed ids");
        assert_eq!(steps.len(), N_STEPS, "{name}: recorded steps");
        println!("Q4E-TF-REC prompt={name} n={N_STEPS} kblob={kb}");
        out_prompts.push(json!({ "name": name, "ids": ids, "fed": fed, "steps": steps }));
    }
    let doc = json!({ "kernel_blob": kb, "prompts": out_prompts });
    let bytes = serde_json::to_vec(&doc).expect("serialize fixture");
    if let Some(dir) = std::path::Path::new(&fixture()).parent() {
        std::fs::create_dir_all(dir).expect("create fixture dir");
    }
    std::fs::write(fixture(), &bytes).expect("write fixture");
    println!("Q4E-TF-REC-FILE path={} blob={} bytes={}", fixture(), git_blob_sha1(&bytes), bytes.len());
    println!("RAN q4e_tf_record");
}

struct Stat {
    n: usize,
    agree: usize,
    flips: usize,
    kls: Vec<f64>,
}

/// `x` through the fixture's JSON write + read (`json!` -> bytes -> `Value::as_f64`).
fn json_rt(x: f64) -> f64 {
    let b = serde_json::to_vec(&json!(x)).expect("serialize f64");
    serde_json::from_slice::<Value>(&b).expect("parse f64").as_f64().unwrap_or_else(|| panic!("non-finite logprob {x}"))
}

fn p99(kls: &[f64]) -> f64 {
    let mut s = kls.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((s.len() as f64 * 0.99).ceil() as usize).max(1) - 1;
    s[idx]
}

fn cmp_line(label: &str, st: &Stat, tail: &str) {
    let mean = st.kls.iter().sum::<f64>() / st.kls.len() as f64;
    let max = st.kls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    println!(
        "Q4E-TF-CMP prompt={label} n={} top1_agree={:.6} flips={} kl_mean={mean:e} kl_p99={:e} kl_max={max:e} {tail}",
        st.n,
        st.agree as f64 / st.n as f64,
        st.flips,
        p99(&st.kls)
    );
}

/// U2: teacher-forced compare on the built kernel against the committed fixture.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_tf_compare() {
    let Some((gpu, weights)) = load_trunk() else { return };
    let bytes = std::fs::read(fixture()).unwrap_or_else(|e| panic!("fixture missing ({}): {e}", fixture()));
    let fixture_blob = git_blob_sha1(&bytes);
    let fx: Value = serde_json::from_slice(&bytes).expect("parse fixture");
    let ref_blob = fx["kernel_blob"].as_str().expect("kernel_blob").to_string();
    let kb = kblob();
    let self_mode = ref_blob == kb;
    let mode = if self_mode { "self" } else { "compare" };
    let tail = format!("mode={mode} ref_blob={ref_blob} kblob={kb} fixture_blob={fixture_blob}");
    let tok = crate::model::tokenizer::Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let fx_prompts = fx["prompts"].as_array().expect("prompts");
    assert_eq!(fx_prompts.len(), PROMPTS.len(), "fixture prompt count");
    let mut all = Stat { n: 0, agree: 0, flips: 0, kls: Vec::new() };
    let mut flip_margins: Vec<f64> = Vec::new();
    for name in PROMPTS {
        let p = fx_prompts.iter().find(|p| p["name"] == name).unwrap_or_else(|| panic!("fixture lacks {name}"));
        let ids: Vec<u32> = p["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(ids, tok.encode(&prompt_text(name)), "{name}: prompt ids differ from the fixture");
        let fed: Vec<u32> = p["fed"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let steps = p["steps"].as_array().unwrap();
        assert_eq!(fed.len(), N_STEPS);
        assert_eq!(steps.len(), N_STEPS);
        let mut st = Stat { n: 0, agree: 0, flips: 0, kls: Vec::new() };
        run_steps(&weights, &gpu, &ids, |i, _| fed[i], |i, l| {
            let top: Vec<(u32, f64)> = steps[i]["top"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_f64().unwrap()))
                .collect();
            let rest_old = steps[i]["rest"].as_f64().unwrap();
            let tids: Vec<u32> = top.iter().map(|t| t.0).collect();
            let (new_lp, rest_new) = lp_of(l, &tids);
            // Same serialize + parse path as the stored values: serde_json here is built without `float_roundtrip`
            // (only laiath-api enables it), so a parsed f64 may sit 1 ULP off the written one; equal kernels must
            // still give kl == 0.0 exactly in self mode.
            let new_lp: Vec<f64> = new_lp.into_iter().map(json_rt).collect();
            let rest_new = json_rt(rest_new);
            // KL(old || new) over the stored top-64 plus one rest bucket (kl_kind=top64_lb).
            let mut kl = 0.0f64;
            for (k, &(_, lo)) in top.iter().enumerate() {
                kl += lo.exp() * (lo - new_lp[k]);
            }
            kl += rest_old.exp() * (rest_old - rest_new);
            let old_top1 = top[0].0;
            let new_top1 = argmax(l);
            st.n += 1;
            st.kls.push(kl);
            if old_top1 == new_top1 {
                st.agree += 1;
            } else {
                st.flips += 1;
                let margin = top[0].1 - top[1].1;
                flip_margins.push(margin);
                println!("Q4E-TF-FLIP prompt={name} pos={i} old_top1={old_top1} new_top1={new_top1} margin_nats={margin:e}");
            }
        });
        cmp_line(name, &st, &tail);
        all.n += st.n;
        all.agree += st.agree;
        all.flips += st.flips;
        all.kls.extend(st.kls);
    }
    assert_eq!(all.n, N_TOTAL);
    cmp_line("all", &all, &format!("N={N_TOTAL} allowed_flips={ALLOWED_FLIPS} kl_kind=top64_lb {tail}"));
    let kl_max = all.kls.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let kl_mean = all.kls.iter().sum::<f64>() / all.kls.len() as f64;
    if self_mode {
        assert_eq!(all.flips, 0, "self mode: flips");
        assert!(kl_max == 0.0, "self mode: kl_max {kl_max:e} != 0 (determinism)");
    } else {
        assert!(all.flips <= ALLOWED_FLIPS, "flips {} > allowed {ALLOWED_FLIPS}", all.flips);
        for m in &flip_margins {
            assert!(*m <= FLIP_MARGIN_MAX, "flip at old top-2 margin {m:e} > {FLIP_MARGIN_MAX:e}");
        }
        assert!(kl_mean <= KL_MEAN_MAX, "kl_mean {kl_mean:e} > {KL_MEAN_MAX:e}");
        assert!(p99(&all.kls) <= KL_P99_MAX, "kl_p99 {:e} > {KL_P99_MAX:e}", p99(&all.kls));
    }
    println!("RAN q4e_tf_compare mode={mode}");
}

// ---------------------------------------------------------------------------------------------------------------
// WP-S1q81: teacher-forced quality probe of the lossy q4e knobs (plan.md 37). `q4e_lossy_record` stores the exact
// baseline (arm B) on the m = 1 decode path and on the M = 4 verify-rows path; `q4e_lossy_compare` runs any arm
// against that reference and prints the plan 37.3 lines. The verdict is a printed line, never an assert. Test code only.
// ---------------------------------------------------------------------------------------------------------------

/// Plan 37.4: PROXY gross-defect bound, top64_lb untrimmed.
const AGREE_MIN: f64 = 0.95;
const KL_BOUND: f64 = 0.019;
// Tight bound of this probe: the in-model numerics constants at the top of this file (:18-24) KL_MEAN_MAX / KL_P99_MAX
// and flips <= ceil(n / 1024).

/// Gate of plan 37.4: both bounds inclusive.
fn lossy_gate(agree: f64, kl_mean: f64) -> bool {
    agree >= AGREE_MIN && kl_mean <= KL_BOUND
}

fn tight_flips_max(n: usize) -> usize {
    (n + 1023) / 1024
}

/// In-model numerics bound of the probe (REPORT).
fn lossy_tight(kl_mean: f64, kl_p99: f64, flips: usize, n: usize) -> bool {
    kl_mean <= KL_MEAN_MAX && kl_p99 <= KL_P99_MAX && flips <= tight_flips_max(n)
}

/// Row pairs (arm row i, ref row i + 1) of the synthetic one-row shift control CTL-S: `n - 1` per prompt.
fn shift_pairs(n: usize) -> std::ops::Range<usize> {
    0..n.saturating_sub(1)
}

struct RefStep {
    top: Vec<(u32, f64)>,
    rest: f64,
    tlp: Option<f64>,
}

#[derive(Default)]
struct LStat {
    n: usize,
    agree: usize,
    flips: usize,
    kls: Vec<f64>,
    nll_arm: f64,
    nll_ref: f64,
    nll_n: usize,
}

impl LStat {
    /// One step of the arm's logits `l` against the reference step `rs`; `next` = the teacher-forced next id.
    /// The arm's logprobs pass through `json_rt` like the stored reference (as :295-296).
    fn add(&mut self, rs: &RefStep, l: &[f32], next: Option<u32>) {
        let tids: Vec<u32> = rs.top.iter().map(|t| t.0).collect();
        let (lps, rest_new) = lp_of(l, &tids);
        let mut kl = 0.0f64;
        for (k, &(_, lo)) in rs.top.iter().enumerate() {
            kl += lo.exp() * (lo - json_rt(lps[k]));
        }
        kl += rs.rest.exp() * (rs.rest - json_rt(rest_new));
        assert!(kl.is_finite(), "non-finite kl");
        self.n += 1;
        self.kls.push(kl);
        if rs.top[0].0 == argmax(l) {
            self.agree += 1;
        } else {
            self.flips += 1;
        }
        if let (Some(id), Some(rt)) = (next, rs.tlp) {
            self.nll_arm += -json_rt(lp_one(l, id));
            self.nll_ref += -rt;
            self.nll_n += 1;
        }
    }

    fn merge(&mut self, o: &LStat) {
        self.n += o.n;
        self.agree += o.agree;
        self.flips += o.flips;
        self.kls.extend_from_slice(&o.kls);
        self.nll_arm += o.nll_arm;
        self.nll_ref += o.nll_ref;
        self.nll_n += o.nll_n;
    }

    fn agree_frac(&self) -> f64 {
        self.agree as f64 / self.n as f64
    }

    fn kl_mean(&self) -> f64 {
        self.kls.iter().sum::<f64>() / self.kls.len() as f64
    }

    fn kl_max(&self) -> f64 {
        self.kls.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Logprob of one id.
fn lp_one(logits: &[f32], id: u32) -> f64 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    logits[id as usize] as f64 - logsumexp(logits.iter().map(|&x| x as f64), max)
}

/// One stored step: top-64 [id, lp], the log rest mass and `tlp` = lp of `next` (null when absent).
fn step_json(l: &[f32], next: Option<u32>) -> Value {
    let top = top_ids(l);
    let (lps, rest) = lp_of(l, &top);
    assert!(rest.is_finite() && lps.iter().all(|x| x.is_finite()), "non-finite logprob while recording");
    let tlp = next.map(|n| lp_one(l, n));
    json!({ "top": top.iter().zip(&lps).map(|(&i, &p)| json!([i, p])).collect::<Vec<_>>(), "rest": rest, "tlp": tlp })
}

fn parse_steps(v: &Value) -> Vec<RefStep> {
    v.as_array()
        .expect("steps array")
        .iter()
        .map(|s| RefStep {
            top: s["top"].as_array().unwrap().iter().map(|e| (e[0].as_u64().unwrap() as u32, e[1].as_f64().unwrap())).collect(),
            rest: s["rest"].as_f64().unwrap(),
            tlp: s["tlp"].as_f64(),
        })
        .collect()
}

fn u32s(v: &Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect()
}

/// The prompt list: the four `PROMPTS` plus `doc32k` when `LAIATH_Q4E_LOSSY_EXTRA_IDS` names an ids file (every
/// integer in the file, any non-digit separator; unreadable or empty panics).
fn lossy_prompts(tok: &crate::model::tokenizer::Tokenizer) -> Vec<(String, Vec<u32>)> {
    let mut out: Vec<(String, Vec<u32>)> = PROMPTS
        .iter()
        .map(|&name| {
            let ids = tok.encode(&prompt_text(name));
            assert!(!ids.is_empty(), "{name}: empty token list");
            (name.to_string(), ids)
        })
        .collect();
    if let Ok(path) = std::env::var("LAIATH_Q4E_LOSSY_EXTRA_IDS") {
        let s = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read LAIATH_Q4E_LOSSY_EXTRA_IDS {path}: {e}"));
        let ids: Vec<u32> = s.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).map(|t| t.parse().expect("id")).collect();
        assert!(!ids.is_empty(), "LAIATH_Q4E_LOSSY_EXTRA_IDS {path}: no ids");
        out.push(("doc32k".to_string(), ids));
    }
    out
}

fn print_stats(weights: &crate::model::weights::ModelWeights) {
    for l in weights.with_decode_ssd_pool(|p| Ok(p.table_stats_lines())).unwrap_or_default() {
        println!("{l}");
    }
}

/// m = 1 decode path with a timed prefill (as `run_steps`, plus the `Q4E-LOSSY-PREFILL` line).
fn run_decode_lossy(
    weights: &crate::model::weights::ModelWeights,
    gpu: &laiath_kernels::gpu::GpuDevice,
    name: &str,
    ids: &[u32],
    mut feed: impl FnMut(usize, &[f32]) -> u32,
    mut on_logits: impl FnMut(usize, &[f32]),
) {
    let max_ctx = ids.len() + N_STEPS + 64;
    let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
    gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
    let t0 = std::time::Instant::now();
    let r = prefill_qwen4exp(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill");
    println!("Q4E-LOSSY-PREFILL prompt={name} path=decode ms={}", t0.elapsed().as_millis());
    let mut tok = feed(0, &r.logits);
    for i in 0..N_STEPS {
        let l = decode_step_qwen4exp(weights, tok, &mut session, gpu, Some(&mut gc), DecodeOpts::default()).expect("decode step").logits;
        on_logits(i, &l);
        if i + 1 < N_STEPS {
            tok = feed(i + 1, &l);
        }
    }
}

/// M = 4 verify-rows path: prefill `ids`, then 64 verify calls on `fed[4c..4c+4]`; row r of call c is step `4c + r`
/// (the distribution after feeding `fed[4c + r]`, aligned with decode step `4c + r`).
fn run_rows(
    weights: &crate::model::weights::ModelWeights,
    gpu: &laiath_kernels::gpu::GpuDevice,
    name: &str,
    ids: &[u32],
    fed: &[u32],
    mut on_row: impl FnMut(usize, &[f32]),
) {
    use crate::model::forward::qwen4exp_verify::{verify_qwen4exp_ex, Qwen4ExpVerifyScratch};
    assert_eq!(fed.len(), N_STEPS, "{name}: fed ids");
    let max_ctx = ids.len() + N_STEPS + 64;
    let (mut session, mut gc) = fresh(weights, gpu, max_ctx);
    gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
    let t0 = std::time::Instant::now();
    prefill_qwen4exp(weights, ids, &mut session, gpu, Some(&mut gc), 0).expect("prefill");
    println!("Q4E-LOSSY-PREFILL prompt={name} path=rows ms={}", t0.elapsed().as_millis());
    let mut vs = Qwen4ExpVerifyScratch::new(gpu, weights).expect("verify scratch");
    let vocab = weights.vocab_size;
    for c in 0..N_STEPS / 4 {
        let (vo, _) = verify_qwen4exp_ex(weights, &fed[4 * c..4 * c + 4], &mut session, gpu, &mut gc, &mut vs, true, false, 0, 0, None, None)
            .expect("verify");
        let lg = vo.logits.expect("verify logits");
        assert_eq!(lg.len(), 4 * vocab, "verify logits shape");
        for r in 0..4 {
            on_row(4 * c + r, &lg[r * vocab..(r + 1) * vocab]);
        }
    }
}

/// WP-S1q81 record: the exact baseline (arm B) on the decode and rows paths.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_lossy_record() {
    let Some((gpu, weights)) = load_trunk() else { return };
    let ref_path = std::env::var("LAIATH_Q4E_LOSSY_REF").expect("LAIATH_Q4E_LOSSY_REF is required");
    let tok = crate::model::tokenizer::Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let prompts = lossy_prompts(&tok);
    for (name, ids) in &prompts {
        if name == "doc32k" {
            println!("Q4E-LOSSY-REC prompt=doc32k n_ids={}", ids.len());
        }
    }
    // Decode path of every prompt first (greedy feed), then the rows path on the same fed ids.
    let mut feds: Vec<Vec<u32>> = Vec::new();
    let mut decs: Vec<Vec<Value>> = Vec::new();
    for (name, ids) in &prompts {
        let mut fed: Vec<u32> = Vec::new();
        let mut dec: Vec<Value> = Vec::new();
        run_decode_lossy(
            &weights,
            &gpu,
            name,
            ids,
            |_, l| {
                let t = argmax(l);
                fed.push(t);
                t
            },
            |i, l| dec.push(step_json(l, if i + 1 < N_STEPS { Some(argmax(l)) } else { None })),
        );
        assert_eq!(fed.len(), N_STEPS, "{name}: fed ids");
        assert_eq!(dec.len(), N_STEPS, "{name}: decode steps");
        feds.push(fed);
        decs.push(dec);
    }
    print_stats(&weights);
    let mut rowss: Vec<Vec<Value>> = Vec::new();
    for (pi, (name, ids)) in prompts.iter().enumerate() {
        let fed = &feds[pi];
        let dref = parse_steps(&Value::Array(decs[pi].clone()));
        let mut rows: Vec<Value> = Vec::new();
        let mut st = LStat::default();
        run_rows(&weights, &gpu, name, ids, fed, |i, l| {
            rows.push(step_json(l, if i + 1 < N_STEPS { Some(fed[i + 1]) } else { None }));
            st.add(&dref[i], l, None);
        });
        assert_eq!(rows.len(), N_STEPS, "{name}: rows");
        println!("Q4E-LOSSY-RD prompt={name} top1_agree={:.6} kl_mean={:e}", st.agree_frac(), st.kl_mean());
        rowss.push(rows);
    }
    print_stats(&weights);
    let out_prompts: Vec<Value> = prompts
        .iter()
        .enumerate()
        .map(|(pi, (name, ids))| json!({ "name": name, "ids": ids, "fed": feds[pi], "decode": decs[pi], "rows": rowss[pi] }))
        .collect();
    let arm = std::env::var("LAIATH_Q4E_LOSSY_ARM").unwrap_or_else(|_| "unset".to_string());
    let doc = json!({ "arm": arm, "prompts": out_prompts });
    let bytes = serde_json::to_vec(&doc).expect("serialize ref");
    if let Some(dir) = std::path::Path::new(&ref_path).parent() {
        std::fs::create_dir_all(dir).expect("create ref dir");
    }
    std::fs::write(&ref_path, &bytes).expect("write ref");
    println!("Q4E-LOSSY-REC-FILE path={ref_path} bytes={}", bytes.len());
    println!("RAN q4e_lossy_record");
}

/// Per-prompt CMP lines, the `all` line, EXACT, GATE and TIGHT of one path.
fn report_path(arm: &str, path: &str, per: &[(String, LStat)]) -> LStat {
    let mut all = LStat::default();
    for (name, st) in per {
        assert_eq!(st.n, N_STEPS, "{name} {path}: steps");
        cmp_line_lossy(arm, path, name, st);
        all.merge(st);
    }
    cmp_line_lossy(arm, path, "all", &all);
    let exact = all.flips == 0 && all.kl_max() == 0.0;
    println!("Q4E-LOSSY-EXACT arm={arm} path={path} exact={}", exact as u8);
    let (agree, klm) = (all.agree_frac(), all.kl_mean());
    println!(
        "Q4E-LOSSY-GATE arm={arm} path={path} n={} top1_agree={agree:.6} kl_mean={klm:e} agree_min={AGREE_MIN} kl_bound={KL_BOUND} pass={}",
        all.n,
        lossy_gate(agree, klm) as u8
    );
    let p = p99(&all.kls);
    println!(
        "Q4E-LOSSY-TIGHT arm={arm} path={path} n={} kl_mean={klm:e} kl_p99={p:e} flips={} tight_kl_mean={KL_MEAN_MAX:e} tight_kl_p99={KL_P99_MAX:e} tight_flips_max={} within={}",
        all.n,
        all.flips,
        tight_flips_max(all.n),
        lossy_tight(klm, p, all.flips, all.n) as u8
    );
    all
}

fn cmp_line_lossy(arm: &str, path: &str, prompt: &str, st: &LStat) {
    let nll_delta = if st.nll_n > 0 { (st.nll_arm - st.nll_ref) / st.nll_n as f64 } else { 0.0 };
    println!(
        "Q4E-LOSSY-CMP arm={arm} path={path} prompt={prompt} n={} top1_agree={:.6} kl_mean={:e} kl_p99={:e} kl_max={:e} nll_delta={nll_delta:e} ppl_ratio={:e}",
        st.n,
        st.agree_frac(),
        st.kl_mean(),
        p99(&st.kls),
        st.kl_max(),
        nll_delta.exp()
    );
}

/// WP-S1q81 compare: any arm against the recorded baseline, rows path first, then decode.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn q4e_lossy_compare() {
    let Some((gpu, weights)) = load_trunk() else { return };
    let ref_path = std::env::var("LAIATH_Q4E_LOSSY_REF").expect("LAIATH_Q4E_LOSSY_REF is required");
    let arm = std::env::var("LAIATH_Q4E_LOSSY_ARM").unwrap_or_else(|_| "unset".to_string());
    let bytes = std::fs::read(&ref_path).unwrap_or_else(|e| panic!("ref missing ({ref_path}): {e}"));
    let mtime = std::fs::metadata(&ref_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rf: Value = serde_json::from_slice(&bytes).expect("parse ref");
    let tok = crate::model::tokenizer::Tokenizer::from_gguf(weights.gguf()).expect("tokenizer");
    let prompts = lossy_prompts(&tok);
    let rp = rf["prompts"].as_array().expect("ref prompts");
    let mut want: Vec<&str> = prompts.iter().map(|p| p.0.as_str()).collect();
    let mut have: Vec<&str> = rp.iter().map(|p| p["name"].as_str().expect("ref prompt name")).collect();
    want.sort_unstable();
    have.sort_unstable();
    assert_eq!(want, have, "prompt name set differs from the ref");
    let gu_q8 = std::env::var("LAIATH_GU_Q8").unwrap_or_else(|_| "unset".to_string());
    println!(
        "Q4E-LOSSY-ARM arm={arm} gu_q8={gu_q8} prompts={} ref_bytes={} ref_mtime={mtime}",
        prompts.len(),
        bytes.len()
    );
    struct RefP {
        fed: Vec<u32>,
        dec: Vec<RefStep>,
        rows: Vec<RefStep>,
    }
    let refs: Vec<RefP> = prompts
        .iter()
        .map(|(name, ids)| {
            let p = rp.iter().find(|p| p["name"] == name.as_str()).expect("ref prompt");
            assert_eq!(&u32s(&p["ids"]), ids, "{name}: prompt ids differ from the ref");
            let r = RefP { fed: u32s(&p["fed"]), dec: parse_steps(&p["decode"]), rows: parse_steps(&p["rows"]) };
            assert!(r.fed.len() == N_STEPS && r.dec.len() == N_STEPS && r.rows.len() == N_STEPS, "{name}: ref step counts");
            r
        })
        .collect();
    // Rows path (the gate) for every prompt, plus the synthetic one-row shift control CTL-S.
    let mut per_rows: Vec<(String, LStat)> = Vec::new();
    let mut shift = LStat::default();
    for (pi, (name, ids)) in prompts.iter().enumerate() {
        let r = &refs[pi];
        let mut st = LStat::default();
        run_rows(&weights, &gpu, name, ids, &r.fed, |i, l| {
            st.add(&r.rows[i], l, r.fed.get(i + 1).copied().filter(|_| i + 1 < N_STEPS));
            if shift_pairs(N_STEPS).contains(&i) {
                shift.add(&r.rows[i + 1], l, None);
            }
        });
        per_rows.push((name.clone(), st));
    }
    print_stats(&weights);
    report_path(&arm, "rows", &per_rows);
    println!(
        "Q4E-LOSSY-GATE arm=CTL-S path=rows n={} top1_agree={:.6} kl_mean={:e} agree_min={AGREE_MIN} kl_bound={KL_BOUND} pass={}",
        shift.n,
        shift.agree_frac(),
        shift.kl_mean(),
        lossy_gate(shift.agree_frac(), shift.kl_mean()) as u8
    );
    // Decode path for every prompt.
    let mut per_dec: Vec<(String, LStat)> = Vec::new();
    for (pi, (name, ids)) in prompts.iter().enumerate() {
        let r = &refs[pi];
        let mut st = LStat::default();
        run_decode_lossy(&weights, &gpu, name, ids, |i, _| r.fed[i], |i, l| {
            st.add(&r.dec[i], l, r.fed.get(i + 1).copied().filter(|_| i + 1 < N_STEPS));
        });
        per_dec.push((name.clone(), st));
    }
    print_stats(&weights);
    report_path(&arm, "decode", &per_dec);
    println!("RAN q4e_lossy_compare arm={arm}");
}

/// U3: the pure gate helpers (host only, no GPU).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
    model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn lossy_gate_math() {
    // Both gate bounds inclusive.
    assert!(lossy_gate(0.95, 0.019));
    assert!(lossy_gate(1.0, 0.0));
    assert!(!lossy_gate(0.949999, 0.0));
    assert!(!lossy_gate(1.0, 0.019000001));
    assert!(!lossy_gate(0.5, 0.5));
    // Tight: flips <= ceil(n / 1024), bounds inclusive.
    assert_eq!(tight_flips_max(1024), 1);
    assert_eq!(tight_flips_max(1025), 2);
    assert_eq!(tight_flips_max(1280), 2);
    assert_eq!(tight_flips_max(1), 1);
    assert!(lossy_tight(2e-6, 6e-5, 1, 1024));
    assert!(!lossy_tight(2e-6, 6e-5, 2, 1024));
    assert!(lossy_tight(2e-6, 6e-5, 2, 1280));
    assert!(!lossy_tight(2.1e-6, 0.0, 0, 1024));
    assert!(!lossy_tight(0.0, 6.1e-5, 0, 1024));
    // Shift pairs: 255 per prompt of 256 steps, the last row has no successor.
    assert_eq!(shift_pairs(N_STEPS).count(), 255);
    assert_eq!(shift_pairs(N_STEPS).last(), Some(254));
    assert_eq!(shift_pairs(0).count(), 0);
    assert_eq!(shift_pairs(1).count(), 0);
    // Positive control: a CTL-S style shifted comparison of distinct rows fails the gate, an identical one passes.
    // Vocab wider than TOPK so the rest mass is non-empty (a TOPK-wide vector gives rest = ln 0 = -inf).
    let (mut a, mut b) = (vec![0.0f32; 2 * TOPK], vec![0.0f32; 2 * TOPK]);
    a[3] = 8.0;
    b[9] = 8.0;
    let rs = |l: &[f32]| {
        let top = top_ids(l);
        let (lps, rest) = lp_of(l, &top);
        // Through json_rt like a stored reference (parse_steps); serde_json here lacks float_roundtrip.
        RefStep { top: top.iter().copied().zip(lps.into_iter().map(json_rt)).collect(), rest: json_rt(rest), tlp: None }
    };
    let mut same = LStat::default();
    same.add(&rs(&a), &a, None);
    assert!(lossy_gate(same.agree_frac(), same.kl_mean()) && same.kl_max() == 0.0);
    let mut shifted = LStat::default();
    shifted.add(&rs(&b), &a, None);
    assert!(!lossy_gate(shifted.agree_frac(), shifted.kl_mean()), "shifted rows must fail the gate");
}
