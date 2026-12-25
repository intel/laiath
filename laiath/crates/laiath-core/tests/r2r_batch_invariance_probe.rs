// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Probe for the R2R batch-invariance fix: is one session's greedy
//! decode output a function of WHO it is co-batched with?
//!
//! Each prompt P is decoded K steps solo (`decode_step_fast_logprobs`, the
//! N=1 engine path, the reference) and as one row of
//! `batched_decode_n_sessions_lp` in several batches, from identical prefilled
//! state. Every row of every batch is compared BITWISE (token + top-k logprob
//! bits, no tolerance) with the solo run of its own prompt:
//!   AB, BA (row order), AA (identical partner), ABB (N=3), ABBA (N=4).
//! Prints the first differing step per (variant, row) and one summary line
//!   `[r2r-probe] SUMMARY all_equal=<bool> rows=<n> mismatched=<n>`.
//! Run (GPU, ignored):
//!   LAIATH_TEST_GGUF=<UD-Q4_K_M.gguf> [R2R_PROBE_STEPS=24] [R2R_PROBE_REPEAT=1]
//!   [R2R_PROBE_REPEAT_B=<n>] cargo test -p laiath-core --features sycl --release \
//!     --test r2r_batch_invariance_probe -- --ignored --nocapture --test-threads=1
//! `R2R_PROBE_ROUNDS=<n>` repeats the batched variants n times in one process.
//! `R2R_PROBE_REPEAT_B` sets prompt B's length independently (mixed SDP chunk
//! sizes across the batch, e.g. A < 4096 tokens and B > 4096). The test asserts
//! by default: it fails when any row differs from solo decode, or when any
//! DecodeOrderM op declined (`decode_order_declined()`).

#![cfg(feature = "sycl")]

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_decode_n_sessions_lp, decode_step_fast_logprobs, prefill_with_cache, GpuSessionCache,
};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const K: u8 = 5;

fn build(prompt: &[u32], w: &ModelWeights, gpu: &GpuDevice, max_ctx: usize) -> (Session, GpuSessionCache, u32) {
    let mut s = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
    let mut c = GpuSessionCache::from_session_standalone(&s, w, gpu).expect("gpu_cache");
    c.ensure_paged_block_capacity_self(prompt.len() - 1).expect("blocks");
    let r = prefill_with_cache(w, prompt, &mut s, gpu, Some(&mut c), Vec::new(), &mut Vec::new()).expect("prefill");
    let t = argmax(&r.logits);
    (s, c, t)
}

type Row = (u32, Vec<(u32, u32)>); // token, top-k (id, logprob bits)

fn row_of(tok: u32, lp: &laiath_core::model::forward_result::TokenLogprobs) -> Row {
    (tok, lp.top.iter().map(|&(i, v)| (i, v.to_bits())).collect())
}

/// Decode `steps` tokens of one prompt solo.
fn run_solo(p: &[u32], w: &ModelWeights, gpu: &GpuDevice, max_ctx: usize, eos: u32, steps: usize) -> Vec<Row> {
    let (mut s, mut c, t0) = build(p, w, gpu, max_ctx);
    let mut last = t0;
    let mut out = Vec::new();
    let tm = std::time::Instant::now();
    for _ in 0..steps {
        c.ensure_paged_block_capacity_self(s.pos).expect("blocks");
        let r = decode_step_fast_logprobs(w, last, &mut s, gpu, Some(&mut c), eos, true, K).expect("solo");
        let lp = r.logprobs.expect("logprobs");
        out.push(row_of(r.next_token, &lp));
        last = r.next_token;
    }
    let ms = tm.elapsed().as_secs_f64() * 1e3 / steps.max(1) as f64;
    eprintln!("[r2r-probe] solo: {ms:.2} ms/step ({:.1} tok/s)", 1e3 / ms);
    out
}

/// Decode `steps` tokens with sessions built from `prompts`; rows per session.
fn run_batched(prompts: &[&[u32]], w: &ModelWeights, gpu: &GpuDevice, max_ctx: usize, eos: u32, steps: usize) -> Vec<Vec<Row>> {
    let mut ss = Vec::new();
    let mut cs = Vec::new();
    let mut last = Vec::new();
    for p in prompts {
        let (s, c, t) = build(p, w, gpu, max_ctx);
        ss.push(s);
        cs.push(c);
        last.push(t);
    }
    let n = prompts.len();
    let mut out = vec![Vec::new(); n];
    let t0 = std::time::Instant::now();
    for _ in 0..steps {
        for (s, c) in ss.iter().zip(cs.iter_mut()) {
            c.ensure_paged_block_capacity_self(s.pos).expect("blocks");
        }
        let r = {
            let mut sr: Vec<&mut Session> = ss.iter_mut().collect();
            let mut cr: Vec<&mut GpuSessionCache> = cs.iter_mut().collect();
            batched_decode_n_sessions_lp(w, &last, &mut sr, &mut cr, gpu, eos, &vec![true; n], &vec![true; n], K)
                .expect("batched")
        };
        for (i, o) in out.iter_mut().enumerate() {
            let lp = r.logprobs[i].as_ref().expect("logprobs");
            o.push(row_of(r.next_tokens[i], lp));
        }
        last = r.next_tokens.clone();
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / steps.max(1) as f64;
    eprintln!("[r2r-probe] batched N={n}: {ms:.2} ms/step ({:.1} tok/s aggregate)", n as f64 * 1e3 / ms);
    out
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn r2r_batch_invariance_probe() {
    let path = std::env::var("LAIATH_TEST_GGUF").expect("LAIATH_TEST_GGUF");
    let env_n = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let steps = env_n("R2R_PROBE_STEPS", 24);
    let repeat = env_n("R2R_PROBE_REPEAT", 1);
    let repeat_b = env_n("R2R_PROBE_REPEAT_B", repeat);
    let gguf = GgufFile::open(&path).expect("gguf");
    let tok = Tokenizer::from_gguf(&gguf).expect("tok");
    let gpu = GpuDevice::init().expect("gpu");
    let mut w = ModelWeights::load(&gguf, &gpu).expect("load");
    w.convert_layers_q8_to_soa(&gpu).expect("soa");
    let eos = tok.eos_token_id;

    let a_txt = "Explain step by step how a hash map handles collisions, and compare open addressing with chaining. ".repeat(repeat);
    let b_txt = "Write a short poem about the sea at night, then list three facts about tides. ".repeat(repeat_b);
    let pa = tok.apply_chat_template(&[ChatMessage::user(&a_txt)], true, Some(false));
    let pb = tok.apply_chat_template(&[ChatMessage::user(&b_txt)], true, Some(false));
    let max_ctx = pa.len().max(pb.len()) + steps + 64;
    eprintln!("[r2r-probe] len_a={} len_b={} steps={steps}", pa.len(), pb.len());

    let sa = run_solo(&pa, &w, &gpu, max_ctx, eos, steps);
    let sa2 = run_solo(&pa, &w, &gpu, max_ctx, eos, steps);
    let sb = run_solo(&pb, &w, &gpu, max_ctx, eos, steps);
    let solo_rep = (0..steps).find(|&i| sa[i] != sa2[i]);
    eprintln!("[r2r-probe] solo A repeat: first_bit_diff_step={solo_rep:?}");

    // (name, prompt labels): each row compared with the solo run of its label.
    let variants: [(&str, &[char]); 5] = [
        ("AB", &['A', 'B']), ("BA", &['B', 'A']), ("AA", &['A', 'A']),
        ("ABB", &['A', 'B', 'B']), ("ABBA", &['A', 'B', 'B', 'A']),
    ];
    let mut rows = 0usize;
    let mut mismatched = 0usize;
    // R2R_PROBE_ROUNDS > 1 repeats every batched variant (round 1 also warms
    // the JIT-compiled kernels, so later rounds give the steady-state ms/step).
    let rounds = env_n("R2R_PROBE_ROUNDS", 1);
    for round in 1..=rounds {
    eprintln!("[r2r-probe] round {round}");
    for (name, labels) in variants.iter() {
        let prompts: Vec<&[u32]> = labels.iter().map(|&l| if l == 'A' { pa.as_slice() } else { pb.as_slice() }).collect();
        let out = run_batched(&prompts, &w, &gpu, max_ctx, eos, steps);
        for (i, &l) in labels.iter().enumerate() {
            let solo = if l == 'A' { &sa } else { &sb };
            let first = (0..steps).find(|&s| out[i][s] != solo[s]);
            let first_tok = (0..steps).find(|&s| out[i][s].0 != solo[s].0);
            let d0 = first.map(|s| (f32::from_bits(solo[s].1[0].1), f32::from_bits(out[i][s].1[0].1)));
            eprintln!("[r2r-probe] {name} row {i} ({l}) vs solo {l}: first_bit_diff_step={first:?} first_token_diff_step={first_tok:?} top1_logprob(solo,row)@first={d0:?}");
            rows += 1;
            if first.is_some() { mismatched += 1; }
        }
    }
    }
    for i in 0..steps.min(8) {
        eprintln!("[r2r-probe] step {i:2}: solo A tok={} lp={:.6} | solo B tok={} lp={:.6}",
            sa[i].0, f32::from_bits(sa[i].1[0].1), sb[i].0, f32::from_bits(sb[i].1[0].1));
    }
    let all_equal = mismatched == 0 && solo_rep.is_none();
    eprintln!("[r2r-probe] SUMMARY all_equal={all_equal} rows={rows} mismatched={mismatched} solo_repeat_ok={}", solo_rep.is_none());
    let declined = laiath_core::model::utils::decode_order_declined();
    eprintln!("[r2r-probe] decode_order_declined={declined}");
    assert!(all_equal, "batched rows differ from solo decode ({mismatched}/{rows} rows)");
    assert!(!declined, "a DecodeOrderM op declined (batch_invariant=false): see the [decode-order] ERROR lines");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
