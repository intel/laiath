// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU unit test (no server) for the merged Instant batched forward (`prefill_multi_qwen`),
//! task 10-30-batched-path-trim, validation case V18 (WP-T2).
//!
//! Live same-tree checks with NO golden for the serial comparison: the merged forward vs the
//! serial path (`prefill_with_cache_qwen`) of the same prompt in the same process (device GDN
//! state/conv relative L2 + a 1-token continuation), member isolation, reversed order, the
//! 65/64 window boundary, and a default-env twin that compares against the letters recorded in
//! `TRIM_GOLDEN_FILE` (written by `prefill_multi_trim_gpu.rs`). Since issue 301 the default env
//! (knob unset) already builds the dense prefill oneDNN primitives deterministic; `=1` additionally
//! turns on the Rust-side switches (bf16-input `_det` GEMM, no f32-input fallback).
//!
//! Skips itself (passes) when `LAIATH_TEST_GGUF_DECISION_4B` is unset.
//! Run:
//!   LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1 LAIATH_TEST_GGUF_DECISION_4B=.../<decision model>-Q8_0.gguf \
//!   cargo test -p laiath-engine-base --features sycl --test prefill_multi_trim_live_gpu \
//!     -- live_det --nocapture --test-threads=1
//!   TRIM_GOLDEN_FILE=.../golden-digests.json LAIATH_TEST_GGUF_DECISION_4B=... \
//!   cargo test ... -- live_default --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::forward::int4::{
    decode_step, prefill_multi_qwen, prefill_with_cache_qwen, GpuSessionCache, MultiSeq,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_model::tokenizer::Tokenizer;

/// Flipped to true by WP6b when the D6 batched GDN projection is compiled in.
const D6_BUILT: bool = false;

const STATE_BOUND: f32 = 0.05;
const DP_BOUND: f32 = 0.011;

struct Ctx {
    gpu: GpuDevice,
    weights: ModelWeights,
    texts: Vec<String>,
    tok: Tokenizer,
    letters: [u32; 4],
}

fn load_texts() -> Vec<String> {
    let path = std::env::var("LAIATH_TEST_HARD_JSON")
        .unwrap_or_else(|_| "data/hard.json".to_string());
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let v: serde_json::Value = serde_json::from_str(&raw).expect("hard.json parses");
    v.as_array()
        .expect("hard.json is an array")
        .iter()
        .map(|r| {
            let row = &r["row"];
            format!(
                "State: {}\nQuestion: {}\nOptions: {}\nAnswer with the letter of the best option.\n\n",
                row["state"].as_str().map(str::to_string).unwrap_or_else(|| row["state"].to_string()),
                row["instructions"].as_str().unwrap_or(""),
                row["options"],
            )
        })
        .collect()
}

/// A merged-forward arm member: its host session, device cache and last-token logits.
struct Member {
    sess: Session,
    cache: GpuSessionCache,
    logits: Vec<f32>,
}

impl Ctx {
    /// A prompt of exactly `len` tokens built from records starting at `start`.
    fn prompt(&self, start: usize, len: usize) -> Vec<u32> {
        let mut text = String::new();
        let mut k = start;
        loop {
            text.push_str(&self.texts[k % self.texts.len()]);
            k += 1;
            if k - start >= 2 {
                let ids = self.tok.encode(&text);
                if ids.len() >= len {
                    return ids[..len].to_vec();
                }
            }
        }
    }

    fn new_session(&self, len: usize) -> Session {
        Session::new_paged(
            &self.weights.layer_types,
            self.weights.n_kv_heads,
            self.weights.head_dim,
            len + 64,
            self.weights.config.gdn_geometry(),
        )
    }

    /// Serial-arm cache: always the standard constructor (the serial path never changes).
    fn serial_session(&self, len: usize) -> (Session, GpuSessionCache) {
        let sess = self.new_session(len);
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &self.weights, &self.gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, len).expect("allocate_paged_blocks");
        }
        (sess, cache)
    }

    /// Merged-arm cache: the production group constructor (GDN state left to be overwritten by
    /// the cold non-causal `prefill_multi_qwen`).
    fn merged_session(&self, len: usize) -> (Session, GpuSessionCache) {
        let sess = self.new_session(len);
        let mut cache = GpuSessionCache::from_session_standalone_gdn_overwritten(&sess, &self.weights, &self.gpu)
            .expect("from_session_standalone_gdn_overwritten");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, len).expect("allocate_paged_blocks");
        }
        (sess, cache)
    }

    /// The serial reference arm: `prefill_with_cache_qwen` of one prompt.
    fn serial(&self, ids: &[u32]) -> Member {
        let (mut sess, mut cache) = self.serial_session(ids.len());
        let mut emb = Vec::new();
        let logits = prefill_with_cache_qwen(
            &self.weights, ids, &mut sess, &self.gpu, Some(&mut cache), Vec::new(), &mut emb,
        )
        .expect("serial prefill")
        .logits;
        Member { sess, cache, logits }
    }

    /// ONE merged forward over `prompts`.
    fn merged(&self, prompts: &[Vec<u32>]) -> Vec<Member> {
        let mut states: Vec<(Session, GpuSessionCache)> =
            prompts.iter().map(|p| self.merged_session(p.len())).collect();
        let out = {
            let mut seqs: Vec<MultiSeq<'_>> = states
                .iter_mut()
                .zip(prompts)
                .map(|((s, c), p)| MultiSeq { input_ids: p, session: s, gpu_cache: c })
                .collect();
            prefill_multi_qwen(&self.weights, &mut seqs, &self.gpu).expect("prefill_multi")
        };
        assert_eq!(out.len(), prompts.len());
        states
            .into_iter()
            .zip(out)
            .map(|((sess, cache), r)| Member { sess, cache, logits: r.logits })
            .collect()
    }

    fn merged_logits(&self, prompts: &[Vec<u32>]) -> Vec<Vec<f32>> {
        self.merged(prompts).into_iter().map(|m| m.logits).collect()
    }

    /// 1-token continuation at position `len` from the member's own cache.
    fn continuation(&self, m: &mut Member) -> Vec<f32> {
        decode_step(&self.weights, self.letters[0], &mut m.sess, &self.gpu, Some(&mut m.cache), None)
            .expect("continuation decode_step")
            .logits
    }

    fn letter_logits(&self, l: &[f32]) -> [f32; 4] {
        [0, 1, 2, 3].map(|i| l[self.letters[i] as usize])
    }

    /// bf16 GDN prefill possible: every GDN layer has both K-quant SOA shadows (V03 D6_PROBE).
    fn bf16_possible(&self) -> bool {
        let (mut n, mut q, mut g) = (0usize, 0usize, 0usize);
        for gdn in self.weights.layers.iter().filter_map(|l| l.gdn.as_ref()) {
            n += 1;
            q += gdn.attn_qkv_kq_soa.is_some() as usize;
            g += gdn.attn_gate_kq_soa.is_some() as usize;
        }
        n > 0 && q == n && g == n
    }
}

fn read_bufs(bufs: &[DeviceBuffer<f32>]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in bufs {
        let n = b.len();
        if n == 0 {
            continue;
        }
        let mut h = vec![0.0f32; n];
        b.copy_to_host(&mut h).expect("copy_to_host");
        out.extend_from_slice(&h);
    }
    out
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64) - (*y as f64);
        num += d * d;
        den += (*y as f64) * (*y as f64);
    }
    (num.sqrt() / (den.sqrt() + 1e-30)) as f32
}

fn softmax4(l: &[f32; 4]) -> [f32; 4] {
    let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let e = l.map(|x| (x - m).exp());
    let s: f32 = e.iter().sum();
    e.map(|x| x / s)
}

fn argmax4(l: &[f32; 4]) -> usize {
    (0..4).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap()
}

/// mean_abs_dp of the option-letter softmaxes + whether the argmax agrees.
fn letters_dp(a: &[f32; 4], b: &[f32; 4]) -> (f32, bool) {
    let (pa, pb) = (softmax4(a), softmax4(b));
    let dp = pa.iter().zip(&pb).map(|(x, y)| (x - y).abs()).sum::<f32>() / 4.0;
    (dp, argmax4(a) == argmax4(b))
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn verdict(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn load_ctx() -> Option<Ctx> {
    let Some(path) = std::env::var("LAIATH_TEST_GGUF_DECISION_4B").ok() else {
        eprintln!("LAIATH_TEST_GGUF_DECISION_4B not set - skipping");
        return None;
    };
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(weights.config.prompt_bidirectional, "V18 needs the bidirectional Instant model");
    let letters = ["A", "B", "C", "D"].map(|l| tok.encode(l)[0]);
    Some(Ctx { gpu, weights, texts: load_texts(), tok, letters })
}

/// The 14-member groups of LIVE_SERIAL_CMP. Prompts follow the sibling tests: `prompt(i*7, len)`.
fn groups(c: &Ctx) -> Vec<(&'static str, Vec<Vec<u32>>)> {
    let g1: Vec<_> = (0..4).map(|_| c.prompt(0, 89)).collect();
    let g3: Vec<_> = [89usize, 517, 333, 1334].iter().enumerate().map(|(i, &l)| c.prompt(i * 7, l)).collect();
    let g5: Vec<_> = [3usize, 517].iter().enumerate().map(|(i, &l)| c.prompt(i * 7, l)).collect();
    let base = c.prompt(0, 89);
    let g6: Vec<_> = (0..4).map(|i| base[i * 4..i * 4 + 4].to_vec()).collect();
    vec![("G1", g1), ("G3", g3), ("G5", g5), ("G6", g6)]
}

fn live_serial_cmp(c: &Ctx) {
    let (mut members, mut st_max, mut cv_max, mut dp_sum) = (0usize, 0.0f32, 0.0f32, 0.0f32);
    let (mut ok, mut argmax_eq) = (true, true);
    for (name, prompts) in groups(c) {
        let mut merged = c.merged(&prompts);
        for (i, (m, p)) in merged.iter_mut().zip(&prompts).enumerate() {
            let mut s = c.serial(p);
            let st = rel_l2(&read_bufs(&m.cache.gdn_states), &read_bufs(&s.cache.gdn_states));
            let cv = rel_l2(&read_bufs(&m.cache.gdn_conv_states), &read_bufs(&s.cache.gdn_conv_states));
            let (lm, ls) = (c.continuation(m), c.continuation(&mut s));
            let (dp, eq) = letters_dp(&c.letter_logits(&lm), &c.letter_logits(&ls));
            println!("LIVE_SERIAL_MEMBER group={name} idx={i} len={} state_rel_l2={st:e} conv_rel_l2={cv:e} cont_dp={dp:e} argmax_equal={eq}", p.len());
            ok &= st <= STATE_BOUND && cv <= STATE_BOUND && dp <= DP_BOUND && eq;
            argmax_eq &= eq;
            st_max = st_max.max(st);
            cv_max = cv_max.max(cv);
            dp_sum += dp;
            members += 1;
        }
    }
    println!(
        "LIVE_SERIAL_CMP groups=G1,G3,G5,G6 members={members} state_rel_l2_max={st_max:e} conv_rel_l2_max={cv_max:e} state_bound=0.05 cont_dp_mean={:e} cont_bound=0.011 cont_argmax_equal={argmax_eq} verdict={}",
        dp_sum / members as f32,
        verdict(ok && members == 14)
    );
    assert!(ok && members == 14, "LIVE_SERIAL_CMP failed");
}

fn live_isolation(c: &Ctx) {
    let lens = [89usize, 517, 333, 1334];
    let g3: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, &l)| c.prompt(i * 7, l)).collect();
    let base = c.merged_logits(&g3);

    let mut eq_len = g3.clone();
    eq_len[2] = c.prompt(100, 333);
    let equal_len_member1_bitwise = bits_equal(&c.merged_logits(&eq_len)[1], &base[1]);

    let mut argmax_equal = true;
    let mut diff_len = g3.clone();
    diff_len[2] = c.prompt(200, 250);
    let diff_len_out = c.merged_logits(&diff_len);
    let mut diff_len_letters_dp = 0.0f32;
    for i in [0usize, 1, 3] {
        let (dp, eq) = letters_dp(&c.letter_logits(&diff_len_out[i]), &c.letter_logits(&base[i]));
        diff_len_letters_dp = diff_len_letters_dp.max(dp);
        argmax_equal &= eq;
    }

    let rev: Vec<Vec<u32>> = g3.iter().rev().cloned().collect();
    let rev_out = c.merged_logits(&rev);
    let mut reversed_letters_dp = 0.0f32;
    for i in 0..4 {
        let (dp, eq) = letters_dp(&c.letter_logits(&rev_out[3 - i]), &c.letter_logits(&base[i]));
        reversed_letters_dp = reversed_letters_dp.max(dp);
        argmax_equal &= eq;
    }

    let ok = equal_len_member1_bitwise
        && diff_len_letters_dp <= DP_BOUND
        && reversed_letters_dp <= DP_BOUND
        && argmax_equal;
    println!(
        "LIVE_ISOLATION det=1 equal_len_member1_bitwise={equal_len_member1_bitwise} diff_len_letters_dp={diff_len_letters_dp:e} reversed_letters_dp={reversed_letters_dp:e} bound=0.011 argmax_equal={argmax_equal} verdict={}",
        verdict(ok)
    );
    assert!(ok, "LIVE_ISOLATION failed");
}

fn live_boundary(c: &Ctx) {
    let pair = vec![c.prompt(0, 65), c.prompt(7, 64)];
    let out = c.merged_logits(&pair);
    let mut dp_max = 0.0f32;
    let mut argmax_ok = true;
    for (p, o) in pair.iter().zip(&out) {
        let alone = c.serial(p).logits;
        let (dp, eq) = letters_dp(&c.letter_logits(o), &c.letter_logits(&alone));
        dp_max = dp_max.max(dp);
        argmax_ok &= eq;
    }
    let mut changed = pair.clone();
    changed[1] = c.prompt(300, 64);
    let isolation_bitwise = bits_equal(&c.merged_logits(&changed)[0], &out[0]);
    let rev: Vec<Vec<u32>> = pair.iter().rev().cloned().collect();
    let rev_out = c.merged_logits(&rev);
    let mut reversed_letters_dp = 0.0f32;
    for (r, o) in [(&rev_out[1], &out[0]), (&rev_out[0], &out[1])] {
        let (dp, eq) = letters_dp(&c.letter_logits(r), &c.letter_logits(o));
        reversed_letters_dp = reversed_letters_dp.max(dp);
        argmax_ok &= eq;
    }
    let ok = dp_max <= DP_BOUND && reversed_letters_dp <= DP_BOUND && argmax_ok && isolation_bitwise;
    println!(
        "LIVE_BOUNDARY lens=65,64 letters_dp={dp_max:e} bound=0.011 isolation_bitwise={isolation_bitwise} reversed_letters_dp={reversed_letters_dp:e} argmax_equal={argmax_ok} verdict={}",
        verdict(ok)
    );
    assert!(ok, "LIVE_BOUNDARY failed (argmax_ok={argmax_ok})");
}

/// Letters of group `name` from the golden file (WP-T flat map): key "{name}/{i}/letters" =
/// four 8-digit hex f32 bit patterns joined by ','.
fn golden_letters(v: &serde_json::Value, name: &str) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    while let Some(x) = v.get(format!("{name}/{}/letters", out.len())) {
        let s = x.as_str().unwrap_or_else(|| panic!("golden {name}/{}/letters is not a string", out.len()));
        let bits: Vec<f32> = s
            .split(',')
            .map(|h| f32::from_bits(u32::from_str_radix(h.trim(), 16).expect("hex f32")))
            .collect();
        assert_eq!(bits.len(), 4, "golden letters of {name} must have 4 entries");
        out.push([bits[0], bits[1], bits[2], bits[3]]);
    }
    assert!(!out.is_empty(), "base-missing: golden has no letters for {name}");
    out
}

fn live_default_env(c: &Ctx) {
    let det = std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").map(|v| v == "1").unwrap_or(false);
    assert!(!det, "live_default must run without LAIATH_PREFILL_ONEDNN_DETERMINISTIC");
    let gf = std::env::var("TRIM_GOLDEN_FILE").expect("TRIM_GOLDEN_FILE must name the recorded golden");
    let raw = std::fs::read_to_string(&gf).unwrap_or_else(|e| panic!("base-missing: read {gf}: {e}"));
    let golden: serde_json::Value = serde_json::from_str(&raw).expect("golden parses");
    let (mut dp_max, mut argmax_ok) = (0.0f32, true);
    for (name, prompts) in groups(c).into_iter().filter(|(n, _)| *n == "G1" || *n == "G3") {
        let g = golden_letters(&golden, name);
        assert_eq!(g.len(), prompts.len(), "golden member count of {name}");
        for (o, gl) in c.merged_logits(&prompts).iter().zip(&g) {
            let (dp, eq) = letters_dp(&c.letter_logits(o), gl);
            dp_max = dp_max.max(dp);
            argmax_ok &= eq;
        }
    }
    let ok = dp_max <= DP_BOUND && argmax_ok;
    println!(
        "LIVE_DEFAULT_ENV knob=unset groups=G1,G3 letters_dp={dp_max:e} bound=0.011 argmax_equal={argmax_ok} verdict={}",
        verdict(ok)
    );
    assert!(ok, "LIVE_DEFAULT_ENV failed");
}

#[test]
fn live_det() {
    let Some(c) = load_ctx() else { return };
    assert_eq!(
        std::env::var("LAIATH_PREFILL_ONEDNN_DETERMINISTIC").as_deref(),
        Ok("1"),
        "live_det must run under LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1"
    );
    println!(
        "LIVE_BF16_ACTIVE bf16_prefill_possible={} d6_live={} verdict=INFO",
        c.bf16_possible(),
        D6_BUILT && c.bf16_possible()
    );
    live_serial_cmp(&c);
    live_isolation(&c);
    live_boundary(&c);
}

#[test]
fn live_default() {
    let Some(c) = load_ctx() else { return };
    live_default_env(&c);
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
