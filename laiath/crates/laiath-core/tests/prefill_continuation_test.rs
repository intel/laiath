// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! §3.1 + §3.2: Validate that a continuation prefill (`int4::prefill_from_pos`
//! on a paged `GpuSessionCache`) continues a session the same way a full
//! `int4::prefill_with_cache` does: same next token (§3.1) and the same next
//! `GREEDY_STEPS` greedy tokens on the paged decode path (§3.2).
//!
//! §3.2 used to require bit-identical GDN/FA state. That compare was removed
//! on 2026-10-28 (user decision) and must not be reinstated: prefill state
//! depends on the length of the prefill call, so chunked and single-shot
//! prefill are never byte-identical even when correct. See the module doc of
//! `gdn_chunk_continuity_matrix_test.rs` for the measurements (expV/expW) and
//! the kernel arm (laiath-engine-base layers/moe_qwen.rs:276-280,
//! utils.rs:1538).
//!
//! Gated on the `sycl` feature and `LAIATH_TEST_GGUF`.

#![cfg(feature = "sycl")]

// `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` wl="ALL" rationale: feature-isolated unit tests for M3-batching
// (`laiath/crates/laiath-test-macros/docs/canonical-workload-strategy.md` §P1 + `laiath/crates/laiath-test-macros/docs/marker-vocabulary-spec.md` §6.6 Case-B convention; feature= set per test).

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    decode_step, prefill_from_pos, prefill_with_cache, ForwardResult, GpuSessionCache,
};
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

/// Greedy tokens compared after the chunked vs the single-shot prefill.
const GREEDY_STEPS: usize = 16;
/// Golden (single-shot) top-1 vs top-2 logit gap below which a divergence is a
/// near-tie rather than a failure. Reasoning as in
/// `cb_batch_n_m_verify_paged_equiv_test.rs` NEAR_TIE_LOGIT_MARGIN: a gap moves
/// by at most ~2x the per-token logit deviation between two correct paths.
/// Measured for chunked vs single-shot prefill on Qwen3.6-35B-A3B-UD-Q4_K_M
/// (debug-graph-20261028T_core_test_compile.json expY2): max logit deviation
/// 1.65 over 16 greedy steps, so a correct gap can move by up to ~3.3; 3.5
/// keeps a correct path from failing. Cost: a real flip at a margin < 3.5
/// after MIN_MATCHED_STEPS is reported as a near-tie stop instead of failing.
/// The deviation is printed per run (`max logit dev`); re-measure if it grows.
const NEAR_TIE_LOGIT_MARGIN: f32 = 3.5;
/// A near-tie divergence earlier than this many matched steps is inconclusive
/// and fails.
const MIN_MATCHED_STEPS: usize = 4;

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| {
        laiath_test_meta::model_path_str("Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf")
    })
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
            if v > bv { (i, v) } else { (bi, bv) }
        })
        .0
}

fn top2_margin(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in logits {
        if x > a { b = a; a = x; } else if x > b { b = x; }
    }
    a - b
}

/// One greedy step: chosen token, top-1 vs top-2 margin, full logits.
type GreedyStep = (u32, f32, Vec<f32>);

/// Near-tie rule (same as `gdn_chunk_continuity_matrix_test.rs`): tokens must
/// match step by step. At the first divergence step k the SINGLE-SHOT top-1 vs
/// top-2 margin at k decides: >= NEAR_TIE_LOGIT_MARGIN -> failure; below it and
/// k >= MIN_MATCHED_STEPS -> reported near-tie stop; below it and
/// k < MIN_MATCHED_STEPS -> failure (inconclusive).
fn compare_greedy(golden: &[GreedyStep], other: &[GreedyStep]) -> Result<String, String> {
    let toks = |s: &[GreedyStep]| s.iter().map(|x| x.0).collect::<Vec<u32>>();
    let mut max_dev = 0f32;
    let mut min_margin = f32::INFINITY;
    for k in 0..golden.len().min(other.len()) {
        let (g_tok, g_margin, g_logits) = &golden[k];
        let (o_tok, _, o_logits) = &other[k];
        let dev = g_logits.iter().zip(o_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        if g_tok != o_tok {
            let msg = format!(
                "greedy diverges at step {k}: single-shot {g_tok} vs chunked {o_tok}, \
                 single-shot top1-top2 margin {g_margin:.3} (near-tie threshold {NEAR_TIE_LOGIT_MARGIN}, \
                 min matched steps {MIN_MATCHED_STEPS}), logit dev at step {dev:.3}, max before {max_dev:.3}; \
                 single-shot {:?} chunked {:?}",
                toks(golden), toks(other));
            if *g_margin < NEAR_TIE_LOGIT_MARGIN && k >= MIN_MATCHED_STEPS {
                return Ok(format!("NEAR-TIE STOP {msg}"));
            }
            return Err(msg);
        }
        max_dev = max_dev.max(dev);
        min_margin = min_margin.min(*g_margin);
    }
    if golden.len() != other.len() {
        return Err(format!("greedy length differs: single-shot {:?} chunked {:?}", toks(golden), toks(other)));
    }
    Ok(format!("{} greedy tokens identical {:?}, max logit dev {max_dev:.3}, min single-shot margin {min_margin:.3}",
        golden.len(), toks(golden)))
}

/// The single-shot answer must not end before `GREEDY_STEPS` tokens, or the
/// gate silently compares fewer tokens than designed.
fn assert_full_budget(golden: &[GreedyStep], eos: u32) {
    let toks: Vec<u32> = golden.iter().map(|x| x.0).collect();
    assert!(golden.len() == GREEDY_STEPS && !toks[..GREEDY_STEPS - 1].contains(&eos),
        "single-shot answer is {} tokens ({toks:?}); the prompt must yield >= {GREEDY_STEPS} greedy tokens",
        golden.len());
}

/// Session + paged `GpuSessionCache` driven through the production
/// chunked-prefill path (laiath-engine `state.rs` cold path): chunk 1 via
/// `prefill_with_cache`, chunk 2+ via `prefill_from_pos`. The session-only
/// `forward::prefill` / `forward::prefill_continuation` were removed in
/// 46b24f6ce, and `int4::prefill_from_pos` refuses `gpu_cache = None`.
struct PagedSession {
    session: Session,
    gc: GpuSessionCache,
}

impl PagedSession {
    fn new(weights: &ModelWeights, gpu: &GpuDevice, max_ctx: usize) -> Self {
        let session = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx, weights.config.gdn_geometry());
        let gc = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu cache");
        Self { session, gc }
    }

    /// First chunk (session.pos == 0).
    fn prefill(&mut self, weights: &ModelWeights, ids: &[u32], gpu: &GpuDevice) -> ForwardResult {
        self.gc.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
        prefill_with_cache(weights, ids, &mut self.session, gpu, Some(&mut self.gc), Vec::new(), &mut Vec::new())
            .expect("prefill")
    }

    /// Continue from `session.pos` (pos > 0).
    fn prefill_continuation(&mut self, weights: &ModelWeights, ids: &[u32], gpu: &GpuDevice) -> ForwardResult {
        let start = self.session.pos;
        self.gc.ensure_paged_block_capacity_self(start + ids.len() - 1).expect("paged blocks");
        prefill_from_pos(weights, ids, &mut self.session, gpu, Some(&mut self.gc), start, Vec::new(), &mut Vec::new())
            .expect("continuation prefill")
    }

    /// Greedy-decode up to `GREEDY_STEPS` tokens starting from the prefill
    /// logits, through the paged decode path with blocks reserved before each
    /// step. Stops early at EOS.
    fn greedy(&mut self, weights: &ModelWeights, first_logits: Vec<f32>, eos: u32, gpu: &GpuDevice) -> Vec<GreedyStep> {
        let mut out: Vec<GreedyStep> = Vec::with_capacity(GREEDY_STEPS);
        let mut logits = first_logits;
        loop {
            let tok = argmax(&logits) as u32;
            let margin = top2_margin(&logits);
            out.push((tok, margin, logits));
            if out.len() == GREEDY_STEPS || tok == eos {
                return out;
            }
            self.gc.ensure_paged_block_capacity_self(self.session.pos).expect("paged blocks (decode)");
            logits = decode_step(weights, tok, &mut self.session, gpu, Some(&mut self.gc), None)
                .expect("decode_step")
                .logits;
        }
    }
}

fn load_weights(gguf: &GgufFile, gpu: &GpuDevice) -> ModelWeights {
    let mut weights = ModelWeights::load(gguf, gpu).expect("load");
    // Production weight layout (laiath-engine-base lib.rs:793-798).
    weights.convert_layers_q8_to_soa(gpu).expect("convert_layers_q8_to_soa");
    weights
}

/// §3.1: `prefill(full)` and `prefill(half) + prefill_continuation(other_half)`
/// must select the same next token (argmax equivalence).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn prefill_continuation_matches_full_prefill_argmax() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = load_weights(&gguf, &gpu);

    let prompt_ids = tokenizer.apply_chat_template(
        &[
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("List three primary colors in one short sentence."),
        ],
        true,
        Some(false));
    assert!(prompt_ids.len() >= 8, "need a non-trivial prompt for chunk split");

    let split = prompt_ids.len() / 2;
    let (first, second) = prompt_ids.split_at(split);

    // Path A: full prefill.
    let mut full = PagedSession::new(&weights, &gpu, 512);
    let r_full = full.prefill(&weights, &prompt_ids, &gpu);
    let tok_full = argmax(&r_full.logits);

    // Path B: split prefill + continuation.
    let mut split_s = PagedSession::new(&weights, &gpu, 512);
    split_s.prefill(&weights, first, &gpu);
    let r_cont = split_s.prefill_continuation(&weights, second, &gpu);
    let tok_cont = argmax(&r_cont.logits);

    assert_eq!(
        tok_full, tok_cont,
        "argmax diverges: full={} split+continuation={}",
        tok_full, tok_cont
    );
    assert_eq!(
        full.session.pos, split_s.session.pos,
        "session.pos mismatch after chunked path"
    );
}

/// §3.2: continuity across a chunk boundary — after a two-chunk prefill the
/// next `GREEDY_STEPS` greedy tokens (paged decode) must equal those after a
/// single-shot prefill, under the near-tie rule on `compare_greedy`.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_state_continuity_across_chunk_boundary() {
    let gguf = GgufFile::open(&gguf_path()).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let weights = load_weights(&gguf, &gpu);
    let eos = tokenizer.eos_token_id;

    let prompt_ids = tokenizer.apply_chat_template(
        &[
            ChatMessage::system("You are a helpful assistant."),
            // Long-answer request so the greedy gate compares the full
            // GREEDY_STEPS budget (a one-word answer ends at EOS after 2).
            ChatMessage::user("List the seven colors of the rainbow in order, one per line, each with a short description."),
        ],
        true,
        Some(false));
    let split = prompt_ids.len() / 2;
    let (first, second) = prompt_ids.split_at(split);

    let mut p_full = PagedSession::new(&weights, &gpu, 512);
    let r_full = p_full.prefill(&weights, &prompt_ids, &gpu);

    let mut p_split = PagedSession::new(&weights, &gpu, 512);
    p_split.prefill(&weights, first, &gpu);
    let r_split = p_split.prefill_continuation(&weights, second, &gpu);

    assert_eq!(p_full.session.pos, p_split.session.pos, "pos differs full vs split");

    let golden = p_full.greedy(&weights, r_full.logits, eos, &gpu);
    assert_full_budget(&golden, eos);
    let chunked = p_split.greedy(&weights, r_split.logits, eos, &gpu);
    assert_eq!(p_full.session.pos, p_split.session.pos, "pos differs after greedy decode");

    match compare_greedy(&golden, &chunked) {
        Ok(summary) => println!("[pass] split={split}: {summary}"),
        Err(msg) => panic!("split={split}: {msg}"),
    }
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
