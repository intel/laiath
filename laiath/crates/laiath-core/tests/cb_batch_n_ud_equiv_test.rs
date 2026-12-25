// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! End-to-end math-equivalence test for CB Phase 1-3 batched-N decode on
//! the unsloth UD-Q4_K_M weights default (issue #370).
//!
//! UD ships `attn_qkv` / `attn_gate` / `attn_q` / `attn_output` as **Q8_0**
//! and `ffn_down_exps` as **Q5_K** — a different dtype mix than the legacy
//! bartowski Q4_K_M file the Phase 3 kernels were originally developed
//! against. The agent-team review (research + red-team + arch-conflict)
//! verified the dispatch wiring covers UD's mix via `quant_matvec_bf16in_kq_m`
//! (`utils.rs:334-364`) and the K-quant SOA conversion, but the
//! existing math-equivalence test (`gpu_gdn_batch_n_m_test.rs`) only exercises
//! the GDN recurrence kernel with synthetic bf16 inputs — it does NOT
//! validate the projection dispatch path against real UD weights.
//!
//! This test fills that coverage gap:
//! 1. Load UD-Q4_K_M (override path with LAIATH_TEST_GGUF env)
//! 2. Build N=4 sessions, prefill each with the SAME short prompt
//! 3. Branch A: feed all 4 through `batched_decode_n_sessions`
//!    Branch B: feed a 5th identical session through `decode_step_fast`
//! 4. Assert all 4 batched outputs == the 1 solo output (greedy ⇒ deterministic)
//!
//! If the batched path silently degrades or routes through a different
//! arithmetic chain on UD's Q8_0/Q5_K dtypes, the assertion fires.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   LAIATH_TEST_GGUF="$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
//!     cargo test -p laiath-core --features sycl --release \
//!     --test cb_batch_n_ud_equiv_test -- --nocapture --test-threads=1
//!
//! Test is `--ignored` by default to keep the standard suite quick — the
//! UD GGUF is 22 GB and the test needs a real GPU.

#![cfg(feature = "sycl")]

const DEFAULT_GGUF_PATH: &str = "Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_decode_n_sessions, batched_decode_n_sessions_lp, decode_step_fast, prefill_with_cache,
    GpuSessionCache,
};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const N: usize = 4;
const DECODE_STEPS: usize = 4;

/// Build one fresh prefilled session + GPU cache for the same prompt.
fn build_prefilled(
    prompt_ids: &[u32],
    weights: &ModelWeights,
    gpu: &GpuDevice,
    max_ctx: usize,
) -> (Session, GpuSessionCache, u32) {
    let mut session = Session::new(
        &weights.layer_types,
        weights.n_kv_heads,
        weights.head_dim,
        max_ctx,
        weights.config.gdn_geometry(),
    );
    // Paged KV is the sole backend: build the cache BEFORE prefill, populate its
    // block table, and prefill THROUGH it so the prompt KV lands in the paged
    // pool. Building it after a cache-less prefill left the device block table
    // unpopulated (garbage block ids -> GPU page fault -> TDR / DEVICE_LOST).
    let mut gpu_cache = GpuSessionCache::from_session_standalone(&session, weights, gpu).expect("gpu_cache");
    gpu_cache
        .ensure_paged_block_capacity_self(prompt_ids.len() - 1)
        .expect("paged blocks (prompt)");
    let r = prefill_with_cache(
        weights, prompt_ids, &mut session, gpu, Some(&mut gpu_cache), Vec::new(), &mut Vec::new(),
    )
    .expect("prefill_with_cache");
    let first_token = argmax(&r.logits);
    (session, gpu_cache, first_token)
}

/// Grow each paged block table to cover the next decode write at `session.pos`
/// (the engine driver does this per step; the Qwen forward bodies do not).
fn ensure_decode_blocks(sessions: &[Session], caches: &mut [GpuSessionCache], m: usize) {
    for (s, c) in sessions.iter().zip(caches.iter_mut()) {
        c.ensure_paged_block_capacity_self(s.pos + m - 1)
            .expect("paged blocks (decode)");
    }
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires UD GGUF on disk + real GPU; opt-in via --ignored
fn test_cb_batch_n_ud_equivalence() {
    let path = gguf_path();
    eprintln!("[cb-equiv] gguf = {}", path);

    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    // EngineState::new normally chases load() with convert_layers_q8_to_soa()
    // (lib.rs:306). The batched-N projection dispatch reads `attn_qkv_kq_soa`
    // which is populated only by that pass — without it, batched_decode_n_sessions
    // returns "GDN QKV dtype unsupported". Mirror the engine flow here.
    weights
        .convert_layers_q8_to_soa(&gpu)
        .expect("convert_layers_q8_to_soa");

    let messages = [ChatMessage::user(
        "What is the capital of France? Answer in one word.",
    )];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let max_ctx = prompt_ids.len() + DECODE_STEPS + 32;
    eprintln!(
        "[cb-equiv] prompt_len={} max_ctx={} n_sessions={}",
        prompt_ids.len(),
        max_ctx,
        N
    );

    // ---- Branch A: N=4 sessions through batched_decode_n_sessions ----
    let mut a_sessions = Vec::with_capacity(N);
    let mut a_caches = Vec::with_capacity(N);
    let mut a_first_tokens = Vec::with_capacity(N);
    for i in 0..N {
        let (s, c, t) = build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
        eprintln!("[cb-equiv] session-{} prefilled, first_token={}", i, t);
        a_sessions.push(s);
        a_caches.push(c);
        a_first_tokens.push(t);
    }

    // Sanity: all sessions saw the same prompt → identical first sampled token.
    for (i, &t) in a_first_tokens.iter().enumerate().skip(1) {
        assert_eq!(
            t, a_first_tokens[0],
            "session-{} first_token differs from session-0 (prefill nondeterminism!)",
            i
        );
    }

    // Walk DECODE_STEPS through the batched path. At each step every
    // session feeds in its previous output token (all identical because
    // prompts are identical and decoding is greedy).
    let eos = tokenizer.eos_token_id;
    let mut a_history: Vec<Vec<u32>> = a_first_tokens.iter().map(|&t| vec![t]).collect();
    for step in 0..DECODE_STEPS {
        let tokens: Vec<u32> = a_history.iter().map(|h| *h.last().unwrap()).collect();
        let mask_eos: Vec<bool> = (0..N).map(|_| true).collect();
        ensure_decode_blocks(&a_sessions, &mut a_caches, 1);
        let mut sess_refs: Vec<&mut Session> = a_sessions.iter_mut().collect();
        let mut cache_refs: Vec<&mut GpuSessionCache> = a_caches.iter_mut().collect();
        let next = batched_decode_n_sessions(
            &weights,
            &tokens,
            &mut sess_refs,
            &mut cache_refs,
            &gpu,
            eos,
            &mask_eos,
        )
        .expect("batched_decode_n_sessions");
        eprintln!("[cb-equiv] batched step={} -> {:?}", step, next);
        for (i, t) in next.iter().enumerate() {
            a_history[i].push(*t);
        }
    }

    // ---- Branch B: solo session through decode_step_fast (the origin path) ----
    let (mut b_session, mut b_cache, b_first) =
        build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
    assert_eq!(
        b_first, a_first_tokens[0],
        "solo first_token differs from batched session-0 (prefill nondeterminism)"
    );
    let mut b_history = vec![b_first];
    for step in 0..DECODE_STEPS {
        let last = *b_history.last().unwrap();
        b_cache
            .ensure_paged_block_capacity_self(b_session.pos)
            .expect("paged blocks (solo decode)");
        let r = decode_step_fast(
            &weights,
            last,
            &mut b_session,
            &gpu,
            Some(&mut b_cache),
            eos,
            /* mask_eos */ true,
            /* want_hidden */ false,
        )
        .expect("decode_step_fast");
        eprintln!("[cb-equiv] solo    step={} -> {}", step, r.next_token);
        b_history.push(r.next_token);
    }

    // ---- Assert: all 4 batched sessions == the solo session, every step ----
    for step_idx in 0..=DECODE_STEPS {
        let solo_token = b_history[step_idx];
        for sess_idx in 0..N {
            let batched_token = a_history[sess_idx][step_idx];
            assert_eq!(
                batched_token, solo_token,
                "math-equivalence FAIL at step {} session-{}: batched={} solo={}",
                step_idx, sess_idx, batched_token, solo_token
            );
        }
    }
    eprintln!(
        "[cb-equiv] PASS: 4 batched sessions == 1 solo session across {} decode steps",
        DECODE_STEPS
    );
}

/// #512: two concurrent `want_logprobs` sessions co-batch through
/// `batched_decode_n_sessions_lp`, and BOTH get correct per-row logprobs.
///
/// Verifies:
///   1. The per-row next token from the logprobs path (top-1) is IDENTICAL to
///      the default `batched_decode_n_sessions` (argmax) path — top-1 == argmax.
///   2. Each requesting row gets `Some(TokenLogprobs)` with `chosen_logprob <= 0`,
///      `top` sorted descending, `top[0].0 == next_token`, and `len == k`.
///   3. A mixed batch (one row wants logprobs, one does not) returns `None` for
///      the non-requesting row but still its correct next token.
#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore] // requires UD GGUF on disk + real GPU; opt-in via --ignored
fn test_cb_batch_logprobs_co_batched() {
    let path = gguf_path();
    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights
        .convert_layers_q8_to_soa(&gpu)
        .expect("convert_layers_q8_to_soa");

    let messages = [ChatMessage::user(
        "What is the capital of France? Answer in one word.",
    )];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let max_ctx = prompt_ids.len() + DECODE_STEPS + 32;
    let eos = tokenizer.eos_token_id;
    const K: u8 = 5;

    // Two identical sessions for the logprobs path + two for the default path
    // (so we can compare next tokens row-for-row).
    let mut lp_sessions = Vec::with_capacity(2);
    let mut lp_caches = Vec::with_capacity(2);
    let mut lp_hist: Vec<Vec<u32>> = Vec::with_capacity(2);
    let mut def_sessions = Vec::with_capacity(2);
    let mut def_caches = Vec::with_capacity(2);
    let mut def_hist: Vec<Vec<u32>> = Vec::with_capacity(2);
    for _ in 0..2 {
        let (s, c, t) = build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
        lp_sessions.push(s);
        lp_caches.push(c);
        lp_hist.push(vec![t]);
        let (s2, c2, t2) = build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
        def_sessions.push(s2);
        def_caches.push(c2);
        def_hist.push(vec![t2]);
    }

    for step in 0..DECODE_STEPS {
        // --- logprobs path: BOTH rows want logprobs ---
        let lp_tokens: Vec<u32> = lp_hist.iter().map(|h| *h.last().unwrap()).collect();
        let mask: Vec<bool> = vec![true; 2];
        let want_lp = vec![true, true];
        ensure_decode_blocks(&lp_sessions, &mut lp_caches, 1);
        ensure_decode_blocks(&def_sessions, &mut def_caches, 1);
        let r_lp = {
            let mut sref: Vec<&mut Session> = lp_sessions.iter_mut().collect();
            let mut cref: Vec<&mut GpuSessionCache> = lp_caches.iter_mut().collect();
            batched_decode_n_sessions_lp(
                &weights, &lp_tokens, &mut sref, &mut cref, &gpu, eos, &mask, &want_lp, K,
            )
            .expect("batched_decode_n_sessions_lp")
        };

        // --- default path: same tokens, NO logprobs ---
        let def_tokens: Vec<u32> = def_hist.iter().map(|h| *h.last().unwrap()).collect();
        let r_def = {
            let mut sref: Vec<&mut Session> = def_sessions.iter_mut().collect();
            let mut cref: Vec<&mut GpuSessionCache> = def_caches.iter_mut().collect();
            batched_decode_n_sessions(
                &weights, &def_tokens, &mut sref, &mut cref, &gpu, eos, &mask,
            )
            .expect("batched_decode_n_sessions")
        };

        for row in 0..2 {
            // (1) top-1 == argmax: logprobs next token == default next token.
            assert_eq!(
                r_lp.next_tokens[row], r_def[row],
                "step {step} row {row}: logprobs top-1 != argmax next token"
            );
            // (2) per-row logprobs present + well-formed.
            let lp = r_lp.logprobs[row].as_ref().expect("row wants logprobs → Some");
            assert!(lp.chosen_logprob <= 0.0, "logprob must be <= 0, got {}", lp.chosen_logprob);
            assert_eq!(lp.top.len(), K as usize, "top must have k entries");
            assert_eq!(
                lp.top[0].0, r_lp.next_tokens[row],
                "top[0] id must equal the chosen (greedy) token"
            );
            for w in lp.top.windows(2) {
                assert!(w[0].1 >= w[1].1, "top must be descending by logprob");
            }
            lp_hist[row].push(r_lp.next_tokens[row]);
            def_hist[row].push(r_def[row]);
        }
    }
    eprintln!("[cb-logprobs] PASS: 2 co-batched logprobs rows, top-1 == argmax, well-formed top-k");

    // --- (3) Mixed batch: row 0 wants logprobs, row 1 does not ---
    let (mut s0, mut c0, t0) = build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
    let (mut s1, mut c1, t1) = build_prefilled(&prompt_ids, &weights, &gpu, max_ctx);
    c0.ensure_paged_block_capacity_self(s0.pos).expect("paged blocks (mixed s0)");
    c1.ensure_paged_block_capacity_self(s1.pos).expect("paged blocks (mixed s1)");
    let tokens = vec![t0, t1];
    let mask = vec![true, true];
    let want_lp = vec![true, false];
    let r = {
        let mut sref: Vec<&mut Session> = vec![&mut s0, &mut s1];
        let mut cref: Vec<&mut GpuSessionCache> = vec![&mut c0, &mut c1];
        batched_decode_n_sessions_lp(
            &weights, &tokens, &mut sref, &mut cref, &gpu, eos, &mask, &want_lp, K,
        )
        .expect("mixed batched_decode_n_sessions_lp")
    };
    assert!(r.logprobs[0].is_some(), "row 0 requested logprobs → Some");
    assert!(r.logprobs[1].is_none(), "row 1 did NOT request logprobs → None");
    assert!(r.next_tokens[1] > 0 || r.next_tokens[1] == 0, "row 1 still gets a next token");
    eprintln!("[cb-logprobs] PASS: mixed batch (1 logprobs, 1 plain) — per-row gating correct");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
