// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! GPU unit test (no server) for `prefill_multi_from_pos_qwen` (plan CT-A4, cases V06 / V07):
//! N causal windows with per-member `start_pos` in ONE forward vs each member's own
//! `prefill_from_pos_qwen` window run, on the AutoThink (causal) GGUF.
//!
//! Skips itself (not `#[ignore]`) when `LAIATH_TEST_GGUF_DECISION_4B_AT` is unset.
//! Run:
//!   LAIATH_TEST_GGUF_DECISION_4B_AT=.../<4B AutoThink decision model>-Q8_0.gguf \
//!   cargo test -p laiath-engine-base --features sycl --test prefill_multi_causal_gpu \
//!     -- --nocapture --test-threads=1
//!
//! Every member first gets its prefix prefilled by `prefill_from_pos_qwen` (start 0) into its
//! own paged cache (the stand-in for a forked radix snapshot); the window then runs either alone
//! (`prefill_from_pos_qwen`) or batched (`prefill_multi_from_pos_qwen`).
//!
//! Bounds are noise-calibrated as in `prefill_multi_gpu.rs`: bound = min(spread + MARGIN, CAP).
//! Exact (bitwise) isolation is the det twin: `LAIATH_V06_DET=1 LAIATH_PREFILL_M64_ONEDNN=0
//! LAIATH_GDN_PREFILL_BF16=0` runs only the CAUSAL_DET_* rows.

#![cfg(feature = "sycl")]

use laiath_cache::cache::Session;
use laiath_engine_base::model::forward::int4::{
    prefill_from_pos_qwen, prefill_multi_from_pos_qwen, GpuSessionCache, MultiSeqAt,
};
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;
use laiath_model::tokenizer::Tokenizer;

const MARGIN: f32 = 0.15;
const CAP: f32 = 0.5;
/// Bound formula: max(recorded * 2, 0.02). The report-only first run (bound = INFINITY) recorded 0.21121,
/// so max(0.21121 * 2, 0.02) = 0.42242.
const DET_VS_SINGLE_BOUND: f32 = 0.42242;

struct Ctx {
    gpu: GpuDevice,
    weights: ModelWeights,
    texts: Vec<String>,
    tok: Tokenizer,
    letters: [u32; 4],
}

/// One member: tokens already in its cache (`prefix`, may be empty = cold) and the window to run.
#[derive(Clone)]
struct Member {
    prefix: Vec<u32>,
    window: Vec<u32>,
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

    /// Member = the first `start` tokens of a `start + win` token prompt as prefix, the rest as window.
    fn member(&self, rec: usize, start: usize, win: usize) -> Member {
        let p = self.prompt(rec, start + win);
        Member { prefix: p[..start].to_vec(), window: p[start..].to_vec() }
    }

    /// Fresh session + cache with the member's prefix already prefilled.
    fn warm(&self, m: &Member) -> (Session, GpuSessionCache) {
        let total = m.prefix.len() + m.window.len();
        let mut sess = Session::new_paged(
            &self.weights.layer_types,
            self.weights.n_kv_heads,
            self.weights.head_dim,
            total + 64,
            self.weights.config.gdn_geometry(),
        );
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &self.weights, &self.gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, total).expect("allocate_paged_blocks");
        }
        if !m.prefix.is_empty() {
            let mut emb = Vec::new();
            prefill_from_pos_qwen(
                &self.weights, &m.prefix, &mut sess, &self.gpu, Some(&mut cache), 0, Vec::new(), &mut emb,
            )
            .expect("prefix prefill");
        }
        (sess, cache)
    }

    /// The member's window alone through the single path.
    fn single(&self, m: &Member) -> Vec<f32> {
        let (mut sess, mut cache) = self.warm(m);
        let mut emb = Vec::new();
        prefill_from_pos_qwen(
            &self.weights, &m.window, &mut sess, &self.gpu, Some(&mut cache), m.prefix.len(), Vec::new(), &mut emb,
        )
        .expect("single window prefill")
        .logits
    }

    /// All windows in one batched forward.
    fn multi(&self, members: &[Member]) -> Vec<Vec<f32>> {
        let mut states: Vec<(Session, GpuSessionCache)> = members.iter().map(|m| self.warm(m)).collect();
        let mut seqs: Vec<MultiSeqAt<'_>> = states
            .iter_mut()
            .zip(members)
            .map(|((s, c), m)| MultiSeqAt {
                input_ids: &m.window,
                start_pos: m.prefix.len(),
                session: s,
                gpu_cache: c,
            })
            .collect();
        let out = prefill_multi_from_pos_qwen(&self.weights, &mut seqs, &self.gpu).expect("prefill_multi_from_pos");
        assert_eq!(out.len(), members.len());
        for (s, m) in states.iter().zip(members) {
            assert_eq!(s.0.pos, m.prefix.len() + m.window.len(), "session.pos after the batched forward");
        }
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

fn verdict(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

/// Two single runs and two multi runs of the same members.
struct Group {
    single: Vec<[Vec<f32>; 2]>,
    multi: [Vec<Vec<f32>>; 2],
}

impl Group {
    fn measure(c: &Ctx, members: &[Member]) -> Group {
        let single = members.iter().map(|m| [c.single(m), c.single(m)]).collect();
        let multi = [c.multi(members), c.multi(members)];
        Group { single, multi }
    }

    fn single_spread(&self) -> f32 {
        self.single.iter().map(|s| max_abs(&s[0], &s[1])).fold(0.0, f32::max)
    }

    fn multi_spread(&self) -> f32 {
        self.multi[0].iter().zip(&self.multi[1]).map(|(a, b)| max_abs(a, b)).fold(0.0, f32::max)
    }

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

fn starts(ms: &[Member]) -> String {
    ms.iter().map(|m| m.prefix.len().to_string()).collect::<Vec<_>>().join(",")
}

#[test]
fn prefill_multi_causal_gpu() {
    let Some(path) = std::env::var("LAIATH_TEST_GGUF_DECISION_4B_AT").ok() else {
        eprintln!("LAIATH_TEST_GGUF_DECISION_4B_AT not set - skipping");
        return;
    };
    let det = std::env::var("LAIATH_V06_DET").as_deref() == Ok("1");
    if det {
        for knob in ["LAIATH_PREFILL_M64_ONEDNN", "LAIATH_GDN_PREFILL_BF16"] {
            assert_eq!(
                std::env::var(knob).ok().as_deref(),
                Some("0"),
                "LAIATH_V06_DET=1 requires {knob}=0 (a det run without the knobs would run the noisy path)"
            );
        }
    }
    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    assert!(!weights.config.prompt_bidirectional, "model must be a causal (AutoThink) GGUF");
    let letters = ["A", "B", "C", "D"].map(|l| tok.encode(l)[0]);
    let c = Ctx { gpu, weights, texts: load_texts(), tok, letters };

    let mut fails: Vec<String> = Vec::new();

    // Records chosen so the letter argmax has a clear margin on the single run (a near-tie
    // flips on run-to-run oneDNN noise alone). member 1 = 1300 prefix + 41 window; member 2 = 490 + 34 (other tokens / other length: 60)
    let m1 = c.member(0, 1300, 41);
    let m2 = c.member(6, 490, 34);
    let m2b = c.member(29, 490, 34);
    let m2c = c.member(6, 490, 60);

    if det {
        let a = c.multi(&[m1.clone(), m2.clone()]);
        let b = c.multi(&[m1.clone(), m2b.clone()]);
        let eq = bits_equal(&a[0], &b[0]);
        let ch = max_abs(&a[1], &b[1]) > 0.0;
        let d = c.multi(&[m1.clone(), m2c]);
        let eq_len = bits_equal(&a[0], &d[0]);
        let ok = eq && ch && eq_len;
        println!(
            "CAUSAL_DET_ISOLATION changed=seq2 seq1_bitwise={eq} seq1_len_changed_bitwise={eq_len} verdict={} seq2_changed={ch}",
            verdict(ok)
        );
        if !ok { fails.push("CAUSAL_DET_ISOLATION".into()); }

        let m3 = c.member(7, 1024, 60);
        let g3 = [m1, m2, m3];
        let rep = [c.multi(&g3), c.multi(&g3)];
        let ok = rep[0].iter().zip(&rep[1]).all(|(x, y)| bits_equal(x, y));
        println!("CAUSAL_DET_REPEAT bitwise={ok} verdict={}", verdict(ok));
        if !ok { fails.push("CAUSAL_DET_REPEAT".into()); }

        // RT-8: the batched row vs the member's own single window prefill, knobs off.
        // Bound = max(recorded * 2, 0.02); first run was report-only (bound = INFINITY).
        let singles: Vec<Vec<f32>> = g3.iter().map(|m| c.single(m)).collect();
        let d = singles.iter().zip(&rep[0]).map(|(s, b)| max_abs(s, b)).fold(0.0, f32::max);
        let eq = singles.iter().zip(&rep[0]).filter(|(s, b)| c.argmax_letters(s) == c.argmax_letters(b)).count();
        let det_bound = DET_VS_SINGLE_BOUND;
        let ok = d <= det_bound && eq == 3;
        println!(
            "CAUSAL_DET_VS_SINGLE n=3 starts={} max_abs_dlogit={d:.5} bound={det_bound:.5} argmax_equal={eq}/3 verdict={}",
            starts(&g3), verdict(ok)
        );
        if !ok { fails.push("CAUSAL_DET_VS_SINGLE".into()); }

        assert!(fails.is_empty(), "failed: {fails:?}");
        return;
    }

    // 0. calibration on the 3-member group (starts 1300/490/1024, windows 41/34/60)
    let m3 = c.member(7, 1024, 60);
    let g3 = vec![m1.clone(), m2.clone(), m3.clone()];
    let g = Group::measure(&c, &g3);
    let single_spread = g.single_spread();
    let multi_spread = g.multi_spread();
    // offset1: pure pipeline offset = prefill_from_pos_qwen vs a ONE-member prefill_multi_from_pos_qwen
    let offset1 = g3
        .iter()
        .zip(&g.single)
        .map(|(m, s)| max_abs(&s[0], &c.multi(std::slice::from_ref(m))[0]))
        .fold(0.0, f32::max);
    let large: Vec<Member> = (0..3).map(|i| c.member(i * 13, 5380, 45)).collect();
    let gl = Group::measure(&c, &large);
    let large_spread = gl.single_spread().max(gl.multi_spread());
    println!(
        "CAUSAL_NOISE single_spread={single_spread:.5} multi_spread={multi_spread:.5} offset1={offset1:.5} margin={MARGIN} cap={CAP} large_spread={large_spread:.5}"
    );
    let cmp_bound = bound(single_spread.max(multi_spread).max(offset1));
    let change_bound = bound(multi_spread);

    // 1. three warm members of different starts / windows in one forward vs single
    let (d, eq) = g.vs_single(&c);
    let ok = d <= cmp_bound && eq == 3;
    println!(
        "CAUSAL_VS_SINGLE n=3 starts={} max_abs_dlogit={d:.5} bound={cmp_bound:.5} argmax_equal={eq}/3 verdict={}",
        starts(&g3), verdict(ok)
    );
    if !ok { fails.push("CAUSAL_VS_SINGLE".into()); }

    // 2. cold member (start 0, whole prompt) mixed with two warm members
    let cold = c.member(3, 0, 300);
    let mix = vec![cold, m1.clone(), m2.clone()];
    let singles: Vec<Vec<f32>> = mix.iter().map(|m| c.single(m)).collect();
    let multi = c.multi(&mix);
    let d = singles.iter().zip(&multi).map(|(s, m)| max_abs(s, m)).fold(0.0, f32::max);
    let eq = singles.iter().zip(&multi).filter(|(s, m)| c.argmax_letters(s) == c.argmax_letters(m)).count();
    let ok = d <= cmp_bound && eq == 3;
    println!(
        "CAUSAL_COLD_MIX starts={} max_abs_dlogit={d:.5} bound={cmp_bound:.5} argmax_equal={eq}/3 verdict={}",
        starts(&mix), verdict(ok)
    );
    if !ok { fails.push("CAUSAL_COLD_MIX".into()); }

    // 3. isolation: change member 2's window tokens at the SAME length
    let a = c.multi(&[m1.clone(), m2.clone()]);
    let b = c.multi(&[m1.clone(), m2b]);
    let d1 = max_abs(&a[0], &b[0]);
    let seq2_changed = max_abs(&a[1], &b[1]) > change_bound;
    let ok = d1 <= CAP && c.argmax_letters(&a[0]) == c.argmax_letters(&b[0]) && seq2_changed;
    println!(
        "CAUSAL_ISOLATION changed=seq2 seq1_dlogit={d1:.5} bound={CAP:.5} seq2_changed={seq2_changed} verdict={}",
        verdict(ok)
    );
    if !ok { fails.push("CAUSAL_ISOLATION".into()); }

    // 4. 3 members with a 5380-token prefix and 45-row windows
    let large_bound = bound(large_spread.max(offset1));
    let (d, eq) = gl.vs_single(&c);
    let member_bound = bound(large_spread.max(multi_spread));
    let member_d = large
        .iter()
        .zip(&gl.multi[0])
        .map(|(m, r)| max_abs(r, &c.multi(std::slice::from_ref(m))[0]))
        .fold(0.0, f32::max);
    let ok = d <= large_bound && eq == 3 && member_d <= member_bound;
    println!(
        "CAUSAL_LARGE n=3 prefix=5380 windows=45,45,45 max_abs_dlogit={d:.5} bound={large_bound:.5} argmax_equal={eq}/3 member_dlogit={member_d:.5} member_bound={member_bound:.5} verdict={}",
        verdict(ok)
    );
    if !ok { fails.push("CAUSAL_LARGE".into()); }

    assert!(fails.is_empty(), "failed: {fails:?}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
