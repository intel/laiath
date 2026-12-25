// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! T-REL-015 — GDN Chunk Continuity Matrix Test
//!
//! Extends `prefill_continuation_test.rs::gdn_state_continuity_across_chunk_boundary`
//! (which covers a single mid-split) to a **chunk-size × split-position matrix**.
//! Validates that the continuation after a chunked prefill is independent of
//! WHERE the chunk boundary falls.
//!
//! Spec: `release-e2e-test-matrix.md` (removed) §1 T-REL-015 (maps to `release-e2e-strategy.md` (removed) gap G-REL-5, test-strategy §3.2)
//!
//! Pass gate (2026-10-28, user decision): for every (chunk_size, split_position)
//! combination, `session.pos` equals the single-shot path and the next
//! `GREEDY_STEPS` greedy tokens decoded on the paged path equal the single-shot
//! path's, under the near-tie rule documented on `compare_greedy` (margin threshold
//! `NEAR_TIE_LOGIT_MARGIN` = 3.5, measured).
//!
//! Why there is no bit-exact state compare any more (do not reinstate it):
//! prefill K/V and GDN state depend on the length of the prefill call, so a
//! chunked prefill can never be byte-identical to a single-shot one. Measured on
//! Qwen3.6-35B-A3B-UD-Q4_K_M (debug-graph-20261028T_core_test_compile.json):
//! same-length prefills are bit-exact, but any pair of lengths >= 65 differs on
//! the rows they share (expV: 64 vs 80, 128 vs 160, 200 vs 335, 332 vs 335),
//! and chunk_size=128 vs single-shot differs by up to 22 in FA K at layer 23
//! with GDN state off by up to 0.3 (expW), while the next token is identical.
//! Cause: at seq_len >= MOE_GROUP_GEMM_MIN_SEQ_LEN (65, laiath-engine-base
//! utils.rs:1538) K-quant routed MoE runs the per-expert oneDNN hybrid
//! (layers/moe_qwen.rs:276-280), whose per-expert GEMM size is the number of
//! tokens routed to that expert, i.e. depends on the whole call. Even below 65
//! tokens `prefill_from_pos` and `prefill_with_cache` are not bit-identical.
//! The per-class state mismatch numbers are still printed as information.
//!
//! Matrix:
//!   chunk sizes tested: 32, 128, 512 tokens per chunk
//!   split positions: 4, 17, n/4, n/2, 3n/4, n-3
//!
//! Run:
//!   cargo test -p laiath-core --features sycl \
//!       --test gdn_chunk_continuity_matrix_test -- --nocapture
//!
//! Skip behavior: requires `LAIATH_TEST_GGUF` + GPU; skips if either absent.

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
/// and fails (the check must not pass having compared almost nothing).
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

/// Build a prompt long enough to exercise multi-chunk paths. We use a
/// deliberately long user message rather than filler tokens so real GDN
/// recurrence is exercised.
fn build_long_prompt(tokenizer: &Tokenizer) -> Vec<u32> {
    // Repeat a diverse short paragraph; tokens should reach >600 to allow
    // 32/128/512 chunk sizes × multiple chunks each.
    let long_text: String = std::iter::repeat(
        "In machine learning, attention mechanisms allow a model to focus on \
         relevant parts of the input. The transformer architecture, introduced \
         in 2017, popularized this approach. Gated DeltaNet variants further \
         refine recurrence by blending delta updates with a gating signal. "
    ).take(6).collect();
    tokenizer.apply_chat_template(
        &[
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user(&long_text),
        ],
        true, Some(false))
}

/// One greedy step: chosen token, golden-side top-1 vs top-2 margin, full logits.
type GreedyStep = (u32, f32, Vec<f32>);

/// Near-tie rule: tokens must match step by step. At the first divergence
/// step k, the GOLDEN (single-shot) top-1 vs top-2 margin at k decides:
///   - margin >= NEAR_TIE_LOGIT_MARGIN -> failure (a confident token changed);
///   - margin <  NEAR_TIE_LOGIT_MARGIN and k >= MIN_MATCHED_STEPS -> near-tie
///     stop: the comparison ends there (later tokens follow different
///     prefixes) and the stop is reported, not hidden;
///   - margin <  NEAR_TIE_LOGIT_MARGIN and k <  MIN_MATCHED_STEPS -> failure
///     (inconclusive: too few steps compared).
/// Ok carries the summary line printed by the caller.
fn compare_greedy(label: &str, golden: &[GreedyStep], other: &[GreedyStep]) -> Result<String, String> {
    let toks = |s: &[GreedyStep]| s.iter().map(|x| x.0).collect::<Vec<u32>>();
    let mut max_dev = 0f32;
    let mut min_margin = f32::INFINITY;
    for k in 0..golden.len().min(other.len()) {
        let (g_tok, g_margin, g_logits) = &golden[k];
        let (o_tok, _, o_logits) = &other[k];
        let dev = g_logits.iter().zip(o_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        if g_tok != o_tok {
            let near_tie = *g_margin < NEAR_TIE_LOGIT_MARGIN;
            let msg = format!(
                "{label}: greedy diverges at step {k}: single-shot {g_tok} vs chunked {o_tok}, \
                 single-shot top1-top2 margin {g_margin:.3} (near-tie threshold {NEAR_TIE_LOGIT_MARGIN}, \
                 min matched steps {MIN_MATCHED_STEPS}), logit dev at step {dev:.3}, max before {max_dev:.3}; \
                 single-shot {:?} chunked {:?}",
                toks(golden), toks(other));
            if near_tie && k >= MIN_MATCHED_STEPS {
                return Ok(format!("NEAR-TIE STOP {msg}"));
            }
            return Err(msg);
        }
        max_dev = max_dev.max(dev);
        min_margin = min_margin.min(*g_margin);
    }
    if golden.len() != other.len() {
        return Err(format!("{label}: greedy length differs: single-shot {:?} chunked {:?}",
            toks(golden), toks(other)));
    }
    Ok(format!("{label}: {} greedy tokens identical, max logit dev {max_dev:.3}, min single-shot margin {min_margin:.3}",
        golden.len()))
}

/// The single-shot answer must not end before `GREEDY_STEPS` tokens, or the
/// gate silently compares fewer tokens than designed.
fn assert_full_budget(golden: &[GreedyStep], eos: u32) {
    let toks: Vec<u32> = golden.iter().map(|x| x.0).collect();
    assert!(golden.len() == GREEDY_STEPS && !toks[..GREEDY_STEPS - 1].contains(&eos),
        "single-shot answer is {} tokens ({toks:?}); the prompt must yield >= {GREEDY_STEPS} greedy tokens",
        golden.len());
}

/// Informational only (never asserted, see the module doc): per-class
/// mismatch counts between two synced host sessions.
fn state_diff_info(full: &Session, chunked: &Session) -> String {
    let kv_stride = full.n_kv_heads * full.head_dim;
    let fa_floats = full.pos.min(chunked.pos) * kv_stride;
    let mut stats = [DiffStats::default(); 3];
    let q16 = |x: f32| half::f16::from_f32(x).to_bits();
    for il in 0..full.fa_k.len() {
        if let (Some(a_k), Some(b_k)) = (&full.fa_k[il], &chunked.fa_k[il]) {
            let a_v = full.fa_v[il].as_ref().expect("FA v");
            let b_v = chunked.fa_v[il].as_ref().expect("FA v");
            for i in 0..fa_floats {
                stats[0].add(il, a_k[i], b_k[i], q16(a_k[i]) != q16(b_k[i]));
                stats[0].add(il, a_v[i], b_v[i], q16(a_v[i]) != q16(b_v[i]));
            }
        } else {
            let (a_s, b_s) = (full.gdn_states[il].as_ref().expect("GDN state"), chunked.gdn_states[il].as_ref().expect("GDN state"));
            for (a, b) in a_s.iter().zip(b_s.iter()) {
                stats[1].add(il, *a, *b, a.to_bits() != b.to_bits());
            }
            let (a_c, b_c) = (full.gdn_conv_states[il].as_ref().expect("GDN conv"), chunked.gdn_conv_states[il].as_ref().expect("GDN conv"));
            for (a, b) in a_c.iter().zip(b_c.iter()) {
                stats[2].add(il, *a, *b, a.to_bits() != b.to_bits());
            }
        }
    }
    format!("FA (f16): {} | GDN state (f32): {} | GDN conv (f32): {}", stats[0], stats[1], stats[2])
}

/// Mismatch statistics for one state class (information only).
#[derive(Clone, Copy, Default)]
struct DiffStats {
    mismatched: usize,
    total: usize,
    max_abs_diff: f32,
    first_bad_layer: Option<usize>,
}

impl DiffStats {
    fn add(&mut self, il: usize, a: f32, b: f32, mismatch: bool) {
        self.total += 1;
        if mismatch {
            self.mismatched += 1;
            self.max_abs_diff = self.max_abs_diff.max((a - b).abs());
            self.first_bad_layer.get_or_insert(il);
        }
    }
}

impl std::fmt::Display for DiffStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{} differ, max |diff| {:e}, first layer {:?}",
            self.mismatched, self.total, self.max_abs_diff, self.first_bad_layer)
    }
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
    fn new(weights: &ModelWeights, gpu: &GpuDevice) -> Self {
        let session = Session::new(
            &weights.layer_types, weights.n_kv_heads, weights.head_dim, 2048,
            weights.config.gdn_geometry(),
        );
        let gc = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu cache");
        Self { session, gc }
    }

    /// First chunk (session.pos == 0).
    fn prefill(&mut self, weights: &ModelWeights, ids: &[u32], gpu: &GpuDevice) -> ForwardResult {
        self.gc.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
        prefill_with_cache(weights, ids, &mut self.session, gpu, Some(&mut self.gc), Vec::new(), &mut Vec::new())
            .expect("first chunk prefill")
    }

    /// Continue from `session.pos` (pos > 0).
    fn prefill_continuation(&mut self, weights: &ModelWeights, ids: &[u32], gpu: &GpuDevice) -> ForwardResult {
        let start = self.session.pos;
        self.gc.ensure_paged_block_capacity_self(start + ids.len() - 1).expect("paged blocks");
        prefill_from_pos(weights, ids, &mut self.session, gpu, Some(&mut self.gc), start, Vec::new(), &mut Vec::new())
            .expect("continuation prefill")
    }

    /// Download GDN state and paged FA K/V into the host `Session` in place
    /// (information only; decode keeps reading the GPU cache).
    fn sync_host(&mut self, weights: &ModelWeights) {
        self.gc.sync_to_session(&mut self.session, weights).expect("sync GDN state");
        self.gc.sync_paged_to_session(&mut self.session, weights).expect("sync paged FA KV");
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

/// Prefill `prompt` in chunks of `chunk_size` (first via `prefill`, rest via
/// `prefill_continuation`); returns the session and the last prefill logits.
fn prefill_in_chunks(
    weights: &ModelWeights,
    prompt: &[u32],
    chunk_size: usize,
    gpu: &GpuDevice,
) -> (PagedSession, Vec<f32>) {
    let mut ps = PagedSession::new(weights, gpu);
    let mut pos = 0;
    let mut last = None;
    while pos < prompt.len() {
        let end = (pos + chunk_size).min(prompt.len());
        let chunk = &prompt[pos..end];
        last = Some(if pos == 0 {
            ps.prefill(weights, chunk, gpu)
        } else {
            ps.prefill_continuation(weights, chunk, gpu)
        });
        pos = end;
    }
    (ps, last.expect("non-empty prompt").logits)
}

/// Single-shot reference: synced host session (information) + greedy tokens.
fn single_shot(weights: &ModelWeights, prompt: &[u32], eos: u32, gpu: &GpuDevice) -> (Session, Vec<GreedyStep>) {
    let mut ps = PagedSession::new(weights, gpu);
    let r = ps.prefill(weights, prompt, gpu);
    ps.sync_host(weights);
    let host = Session::new(&weights.layer_types, weights.n_kv_heads, weights.head_dim, 2048, weights.config.gdn_geometry());
    let host = copy_state(&ps.session, host);
    let steps = ps.greedy(weights, r.logits, eos, gpu);
    assert_full_budget(&steps, eos);
    (host, steps)
}

/// Copy the post-prefill host state so it survives the greedy decode that
/// follows on the same session (information only).
fn copy_state(src: &Session, mut dst: Session) -> Session {
    dst.pos = src.pos;
    for il in 0..src.fa_k.len() {
        if let (Some(s), Some(d)) = (&src.fa_k[il], dst.fa_k[il].as_mut()) { d.copy_from_slice(s); }
        if let (Some(s), Some(d)) = (&src.fa_v[il], dst.fa_v[il].as_mut()) { d.copy_from_slice(s); }
        if let (Some(s), Some(d)) = (&src.gdn_states[il], dst.gdn_states[il].as_mut()) { d.copy_from_slice(s); }
        if let (Some(s), Some(d)) = (&src.gdn_conv_states[il], dst.gdn_conv_states[il].as_mut()) { d.copy_from_slice(s); }
    }
    dst
}

/// Check one chunked variant against the single-shot reference: position,
/// informational state numbers, then the greedy-token gate.
#[allow(clippy::too_many_arguments)]
fn check_variant(
    label: &str,
    mut ps: PagedSession,
    last_logits: Vec<f32>,
    full: &Session,
    golden: &[GreedyStep],
    weights: &ModelWeights,
    eos: u32,
    gpu: &GpuDevice,
) -> Result<String, String> {
    assert_eq!(ps.session.pos, full.pos, "{label}: session.pos mismatch after chunked prefill");
    ps.sync_host(weights);
    println!("[info] {label}: state vs single-shot (not asserted): {}", state_diff_info(full, &ps.session));
    let steps = ps.greedy(weights, last_logits, eos, gpu);
    compare_greedy(label, golden, &steps)
}

fn load_weights(gguf: &GgufFile, gpu: &GpuDevice) -> ModelWeights {
    let mut weights = ModelWeights::load(gguf, gpu).expect("load");
    // Production weight layout (laiath-engine-base lib.rs:793-798): every
    // engine converts after load; unconverted weights are not a shipped state.
    weights.convert_layers_q8_to_soa(gpu).expect("convert_layers_q8_to_soa");
    weights
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_state_stable_across_chunk_size_matrix() {
    let gp = gguf_path();
    if !std::path::Path::new(&gp).exists() {
        println!("SKIP: GGUF not found at {gp}");
        return;
    }
    let gguf = GgufFile::open(&gp).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => { println!("SKIP: GPU init: {e:?}"); return; }
    };
    let weights = load_weights(&gguf, &gpu);
    let eos = tokenizer.eos_token_id;

    let prompt = build_long_prompt(&tokenizer);
    assert!(prompt.len() >= 64,
        "prompt too short for matrix ({} tokens); adjust build_long_prompt",
        prompt.len());
    println!("[prompt] {} tokens", prompt.len());

    // Single-shot reference
    let (full, golden) = single_shot(&weights, &prompt, eos, &gpu);

    // Matrix: chunk sizes covering fine / medium / coarse granularities.
    // We deliberately include sizes that do NOT evenly divide the prompt
    // length — uneven trailing chunks are the most common real-world case
    // and the most likely to surface off-by-one state bugs.
    // Every combination runs; failures are collected and reported together.
    let mut failures: Vec<String> = Vec::new();
    for &cs in &[32usize, 128, 512] {
        if cs >= prompt.len() {
            println!("[skip] chunk_size {cs} ≥ prompt len {}", prompt.len());
            continue;
        }
        let (ps, last) = prefill_in_chunks(&weights, &prompt, cs, &gpu);
        let label = format!("chunk_size={cs} ({} chunks)", prompt.len().div_ceil(cs));
        match check_variant(&label, ps, last, &full, &golden, &weights, eos, &gpu) {
            Ok(summary) => println!("[pass] {summary}"),
            Err(msg) => { println!("[fail] {msg}"); failures.push(msg); }
        }
    }
    assert!(failures.is_empty(), "{} combination(s) differ:\n{}", failures.len(), failures.join("\n"));
}

/// Split-position stress: for a fixed chunk size, vary the FIRST split so
/// GDN boundary lands at different positions relative to GDN-layer strides
/// (some implementations bucket work at power-of-two boundaries; bugs
/// there only surface at specific offsets).
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="CI,Nightly", tier="T2", status="active", needs_gpu="inference",
    model="qwen3.5-moe", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
fn gdn_state_stable_across_split_positions() {
    let gp = gguf_path();
    if !std::path::Path::new(&gp).exists() {
        println!("SKIP: GGUF not found at {gp}");
        return;
    }
    let gguf = GgufFile::open(&gp).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = match GpuDevice::init() {
        Ok(g) => g,
        Err(e) => { println!("SKIP: GPU init: {e:?}"); return; }
    };
    let weights = load_weights(&gguf, &gpu);
    let eos = tokenizer.eos_token_id;

    let prompt = build_long_prompt(&tokenizer);
    let n = prompt.len();
    assert!(n >= 64);

    let (full, golden) = single_shot(&weights, &prompt, eos, &gpu);

    // Split positions covering: near start, near end, mid, and odd boundaries.
    let splits: Vec<usize> = vec![
        4,                  // very early
        17,                 // odd / small prime offset
        n / 4,
        n / 2,
        (n * 3) / 4,
        n.saturating_sub(3), // very late
    ];

    // Every split runs; failures are collected and reported together.
    let mut failures: Vec<String> = Vec::new();
    for split in splits {
        if split == 0 || split >= n { continue; }
        let (first, second) = prompt.split_at(split);
        let mut ps = PagedSession::new(&weights, &gpu);
        ps.prefill(&weights, first, &gpu);
        let last = ps.prefill_continuation(&weights, second, &gpu).logits;
        let label = format!("split={split} (first={} second={})", first.len(), second.len());
        match check_variant(&label, ps, last, &full, &golden, &weights, eos, &gpu) {
            Ok(summary) => println!("[pass] {summary}"),
            Err(msg) => { println!("[fail] {msg}"); failures.push(msg); }
        }
    }
    assert!(failures.is_empty(), "{} split(s) differ:\n{}", failures.len(), failures.join("\n"));
}

#[cfg(test)]
mod __laiath_dump { laiath_test_meta::dump_meta_test!(); }
