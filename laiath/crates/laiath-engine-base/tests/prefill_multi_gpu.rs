// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU unit test (no server) for `prefill_multi_qwen` (plan CT-3, validation case V03):
//! N cold bidirectional (Instant) sequences in ONE forward vs each sequence's own
//! `prefill_with_cache_qwen`.
//!
//! Skips itself (not `#[ignore]`) when `LAIATH_TEST_GGUF_DECISION_4B` is unset.
//! Run:
//!   LAIATH_TEST_GGUF_DECISION_4B=.../<4B Instant decision model>-Q8_0.gguf \
//!   cargo test -p laiath-engine-base --features sycl --test prefill_multi_gpu \
//!     -- --nocapture --test-threads=1
//!
//! Prompts: records of data/hard.json (override with
//! LAIATH_TEST_HARD_JSON) rendered as plain "state / question / options" text,
//! tokenized with the model's own tokenizer and cut to the exact target length.

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::forward::int4::{
    prefill_multi_qwen, prefill_with_cache_qwen, GpuSessionCache, MultiSeq,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;
use laiath_model::tokenizer::Tokenizer;

/// Noise-calibrated bounds (plan V03 rev 4, DA-11): bound = min(spread + MARGIN, CAP).
/// Rev 6: MULTI_ISOLATION / MULTI_ISOLATION_LEN use the FIXED bound CAP (default-config
/// oneDNN results depend on the batch total M); `seq2_changed` keeps bound(multi_spread).
/// Exact (bitwise) isolation is checked by the det twin: `LAIATH_V03_DET=1
/// LAIATH_PREFILL_M64_ONEDNN=0 LAIATH_GDN_PREFILL_BF16=0` runs only the MULTI_DET_* rows.
const MARGIN: f32 = 0.15;
const CAP: f32 = 0.5;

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

    fn session(&self, len: usize) -> (Session, GpuSessionCache) {
        let sess = Session::new_paged(
            &self.weights.layer_types,
            self.weights.n_kv_heads,
            self.weights.head_dim,
            len + 64,
            self.weights.config.gdn_geometry(),
        );
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &self.weights, &self.gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, len).expect("allocate_paged_blocks");
        }
        (sess, cache)
    }

    fn single(&self, ids: &[u32]) -> Vec<f32> {
        let (mut sess, mut cache) = self.session(ids.len());
        let mut emb = Vec::new();
        prefill_with_cache_qwen(
            &self.weights, ids, &mut sess, &self.gpu, Some(&mut cache), Vec::new(), &mut emb,
        )
        .expect("single prefill")
        .logits
    }

    fn multi(&self, prompts: &[Vec<u32>]) -> Vec<Vec<f32>> {
        let mut states: Vec<(Session, GpuSessionCache)> =
            prompts.iter().map(|p| self.session(p.len())).collect();
        let mut seqs: Vec<MultiSeq<'_>> = states
            .iter_mut()
            .zip(prompts)
            .map(|((s, c), p)| MultiSeq { input_ids: p, session: s, gpu_cache: c })
            .collect();
        let out = prefill_multi_qwen(&self.weights, &mut seqs, &self.gpu).expect("prefill_multi");
        assert_eq!(out.len(), prompts.len());
        out.into_iter().map(|r| r.logits).collect()
    }

    fn argmax_letters(&self, l: &[f32]) -> usize {
        (0..4)
            .max_by(|&a, &b| l[self.letters[a] as usize].total_cmp(&l[self.letters[b] as usize]))
            .unwrap()
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn bound(spread: f32) -> f32 {
    (spread + MARGIN).min(CAP)
}

/// Measurements of one group: two single prefills and two multi calls of identical input.
struct Group {
    single: Vec<[Vec<f32>; 2]>,
    multi: [Vec<Vec<f32>>; 2],
}

impl Group {
    fn measure(c: &Ctx, prompts: &[Vec<u32>]) -> Group {
        let single = prompts.iter().map(|p| [c.single(p), c.single(p)]).collect();
        let multi = [c.multi(prompts), c.multi(prompts)];
        Group { single, multi }
    }

    fn single_spread(&self) -> f32 {
        self.single.iter().map(|s| max_abs(&s[0], &s[1])).fold(0.0, f32::max)
    }

    fn multi_spread(&self) -> f32 {
        self.multi[0].iter().zip(&self.multi[1]).map(|(a, b)| max_abs(a, b)).fold(0.0, f32::max)
    }

    /// (worst max_abs_dlogit of the first multi call vs each first single, letter-argmax-equal count)
    fn vs_single(&self, c: &Ctx) -> (f32, usize) {
        let mut worst = 0.0f32;
        let mut eq = 0;
        for (s, m) in self.single.iter().zip(&self.multi[0]) {
            worst = worst.max(max_abs(&s[0], m));
            if c.argmax_letters(&s[0]) == c.argmax_letters(m) {
                eq += 1;
            }
        }
        (worst, eq)
    }
}

fn verdict(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

#[test]
fn prefill_multi_gpu() {
    let Some(path) = std::env::var("LAIATH_TEST_GGUF_DECISION_4B").ok() else {
        eprintln!("LAIATH_TEST_GGUF_DECISION_4B not set - skipping");
        return;
    };
    if std::env::var("LAIATH_V03_DET").as_deref() == Ok("1") {
        for knob in ["LAIATH_PREFILL_M64_ONEDNN", "LAIATH_GDN_PREFILL_BF16"] {
            assert_eq!(
                std::env::var(knob).ok().as_deref(),
                Some("0"),
                "LAIATH_V03_DET=1 requires {knob}=0 (a det run without the knobs would run the noisy path)"
            );
        }
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(weights.config.prompt_bidirectional, "model must be a bidirectional (Instant) GGUF");
    let letters = ["A", "B", "C", "D"].map(|l| tok.encode(l)[0]);
    let c = Ctx { gpu, weights, texts: load_texts(), tok, letters };

    let mut fails: Vec<String> = Vec::new();
    let det = std::env::var("LAIATH_V03_DET").as_deref() == Ok("1");

    let lens = [89usize, 517, 333, 1334];
    let prompts: Vec<Vec<u32>> = lens.iter().enumerate().map(|(i, &l)| c.prompt(i * 7, l)).collect();
    let s1 = c.prompt(3, 333);
    let s2 = c.prompt(11, 517);
    let s2b = c.prompt(29, 517);
    let s2c = c.prompt(11, 700);

    if det {
        let m = [c.multi(&prompts), c.multi(&prompts)];
        let ms = m[0].iter().zip(&m[1]).map(|(a, b)| max_abs(a, b)).fold(0.0, f32::max);
        let rep = m[0].iter().zip(&m[1]).all(|(a, b)| bits_equal(a, b));
        println!("MULTI_DET_NOISE multi_spread={ms:.5} multi_bitwise_repeat={rep} verdict={}", verdict(rep));
        if !rep { fails.push("MULTI_DET_NOISE".into()); }

        let a = c.multi(&[s1.clone(), s2.clone()]);
        let b = c.multi(&[s1.clone(), s2b.clone()]);
        let d = max_abs(&a[0], &b[0]);
        let eq = bits_equal(&a[0], &b[0]);
        let ch = max_abs(&a[1], &b[1]) > 0.0;
        println!(
            "MULTI_DET_ISOLATION changed=seq2 seq1_max_abs_dlogit={d:.5} seq1_bitwise_equal={eq} seq2_changed={ch} verdict={}",
            verdict(eq && ch)
        );
        if !(eq && ch) { fails.push("MULTI_DET_ISOLATION".into()); }

        let b = c.multi(&[s1.clone(), s2c]);
        let d = max_abs(&a[0], &b[0]);
        let eq = bits_equal(&a[0], &b[0]);
        println!(
            "MULTI_DET_ISOLATION_LEN changed=seq2_len seq1_max_abs_dlogit={d:.5} seq1_bitwise_equal={eq} verdict={}",
            verdict(eq)
        );
        if !eq { fails.push("MULTI_DET_ISOLATION_LEN".into()); }

        assert!(fails.is_empty(), "failed: {fails:?}");
        return;
    }

    // 0. calibration: spreads of identical-input repeats in this very run
    let g4 = Group::measure(&c, &prompts);
    let single_spread = g4.single_spread();
    let multi_spread = g4.multi_spread();
    let large_prompts: Vec<Vec<u32>> = (0..3).map(|i| c.prompt(i * 13, 5418)).collect();
    let gl = Group::measure(&c, &large_prompts);
    let large_spread = gl.single_spread().max(gl.multi_spread());
    // offset1: pure pipeline offset = prefill_with_cache_qwen vs a ONE-member prefill_multi_qwen
    let offset1 = prompts
        .iter()
        .zip(&g4.single)
        .map(|(p, s)| max_abs(&s[0], &c.multi(std::slice::from_ref(p))[0]))
        .fold(0.0, f32::max);
    println!(
        "MULTI_NOISE single_spread={single_spread:.5} multi_spread={multi_spread:.5} large_spread={large_spread:.5} offset1={offset1:.5} margin={MARGIN} cap={CAP}"
    );
    let cmp_bound = bound(single_spread.max(multi_spread));
    let iso_bound = CAP;
    let change_bound = bound(multi_spread);

    // 1. variable lengths in one forward vs single prefills
    let (d, eq) = g4.vs_single(&c);
    let ok = d <= cmp_bound && eq == 4;
    println!("MULTI_VS_SINGLE n=4 max_abs_dlogit={d:.5} bound={cmp_bound:.5} argmax_equal={eq}/4 verdict={}", verdict(ok));
    if !ok { fails.push("MULTI_VS_SINGLE".into()); }

    // 2. isolation: change seq 2's tokens at the SAME length -> seq 1 unmoved, seq 2 visibly moved
    let a = c.multi(&[s1.clone(), s2.clone()]);
    let b = c.multi(&[s1.clone(), s2b.clone()]);
    let d1 = max_abs(&a[0], &b[0]);
    let seq2_changed = max_abs(&a[1], &b[1]) > change_bound;
    let ok = d1 <= iso_bound && c.argmax_letters(&a[0]) == c.argmax_letters(&b[0]) && seq2_changed;
    println!(
        "MULTI_ISOLATION changed=seq2 seq1_dlogit={d1:.5} bound={iso_bound:.5} seq2_changed={seq2_changed} verdict={}",
        verdict(ok)
    );
    if !ok { fails.push("MULTI_ISOLATION".into()); }

    // 3. isolation with a different seq-2 LENGTH (m_total and bucketed M change)
    let b = c.multi(&[s1.clone(), s2c]);
    let d = max_abs(&a[0], &b[0]);
    let ok = d <= iso_bound && c.argmax_letters(&a[0]) == c.argmax_letters(&b[0]);
    println!("MULTI_ISOLATION_LEN changed=seq2_len max_abs_dlogit={d:.5} bound={iso_bound:.5} verdict={}", verdict(ok));
    if !ok { fails.push("MULTI_ISOLATION_LEN".into()); }

    // 4. a <= 64-token member together with a 517-token member
    let short_len = 48usize;
    let prompts = vec![c.prompt(5, short_len), c.prompt(11, 517)];
    let (d, eq) = Group::measure(&c, &prompts).vs_single(&c);
    let ok = d <= cmp_bound && eq == 2;
    println!("MULTI_SHORT lens={short_len},517 max_abs_dlogit={d:.5} bound={cmp_bound:.5} argmax_equal={eq}/2 verdict={}", verdict(ok));
    if !ok { fails.push("MULTI_SHORT".into()); }

    // 5. 3 x 5418 tokens (m_total = 16254 <= 16384)
    let m_total: usize = large_prompts.iter().map(Vec::len).sum();
    let large_bound = bound(large_spread.max(offset1));
    let (d, eq) = gl.vs_single(&c);
    // batching check: each member vs its own one-member prefill_multi_qwen run
    let member_bound = bound(large_spread.max(multi_spread));
    let member_d = large_prompts
        .iter()
        .zip(&gl.multi[0])
        .map(|(p, m)| max_abs(m, &c.multi(std::slice::from_ref(p))[0]))
        .fold(0.0, f32::max);
    let ok = d <= large_bound && eq == 3 && member_d <= member_bound;
    println!(
        "MULTI_LARGE n=3 m_total={m_total} max_abs_dlogit={d:.5} bound={large_bound:.5} argmax_equal={eq}/3 member_dlogit={member_d:.5} member_bound={member_bound:.5} verdict={}",
        verdict(ok)
    );
    if !ok { fails.push("MULTI_LARGE".into()); }

    assert!(fails.is_empty(), "failed: {fails:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
