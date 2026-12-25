// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DIAGNOSTIC (read-only root-cause harness): is fast_batched_verify_qwen
//! M-row-count invariant?
//!
//! Contract under test (lossless spec-decode contract): for a FIXED prefilled
//! state and a FIXED teacher-forced token sequence T, the first MA rows of
//! fast_batched_verify_qwen(T[0..MB]) must equal fast_batched_verify_qwen(
//! T[0..MA]) for any MA <= MB, and both must equal MA sequential
//! decode_step_fast (AR) results.
//!
//! Run:
//!   set LAIATH_TEST_QWEN_GGUF=...Qwen3.8-27B-Q4_K_M.gguf
//!   cargo test -p laiath-engine-base --test qwen_verify_m_invariance
//!     --release --features sycl -- --nocapture --ignored
//! Optional: LAIATH_VERIFY_MA (4), LAIATH_VERIFY_MB (8),
//!           LAIATH_VERIFY_PROMPT_LEN (160).

#![cfg(feature = "sycl")]

use laiath_engine_base::model::forward::int4::{
    prefill_with_cache_qwen, decode_step_fast, fast_batched_verify_qwen,
    GpuSessionCache,
};
use laiath_engine_base::model::gdn_pertok_pool::GdnPertokPool;
use laiath_engine_base::model::gguf::GgufFile;
use laiath_engine_base::model::weights::ModelWeights;
use laiath_engine_base::model::generate::argmax;
use laiath_kernels::gpu::GpuDevice;
use laiath_cache::cache::Session;

const QWEN_IM_END: u32 = 248046;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn max_abs(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut best = 0.0f32;
    let mut idx = usize::MAX;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > best { best = d; idx = i; }
    }
    (best, idx)
}

fn first_bit_diff(a: &[f32], b: &[f32]) -> Option<usize> {
    a.iter().zip(b.iter()).position(|(x, y)| x.to_bits() != y.to_bits())
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn qwen_verify_m_invariance() {
    let Some(path) = std::env::var("LAIATH_TEST_QWEN_GGUF").ok() else {
        eprintln!("LAIATH_TEST_QWEN_GGUF not set - skipping");
        return;
    };
    let ma = env_usize("LAIATH_VERIFY_MA", 4);
    let mb = env_usize("LAIATH_VERIFY_MB", 8);
    let prompt_len = env_usize("LAIATH_VERIFY_PROMPT_LEN", 160);
    assert!(ma >= 1 && mb >= ma, "need 1 <= MA <= MB");
    eprintln!("[m-inv] MA={ma} MB={mb} prompt_len={prompt_len} gguf={path}");

    let gpu = GpuDevice::init().expect("GPU init");
    let gguf = GgufFile::open(&path).expect("open");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    let layer_types = weights.layer_types.clone();
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    eprintln!(
        "[m-inv] n_layers={} hidden={} n_heads={} n_kv={} head_dim={} vocab={}",
        weights.n_layers, weights.hidden_size, weights.n_heads, n_kv, head_dim,
        weights.vocab_size);

    let prompt: Vec<u32> =
        (0..prompt_len).map(|i| ((i as u32 * 37 + 11) % 60000) + 100).collect();

    let prefill_fresh = |m_cap: usize| -> (Session, GpuSessionCache, u32) {
        let max_context = prompt.len() + m_cap + 32;
        let mut sess = Session::new_paged(
            &layer_types, n_kv, head_dim, max_context, weights.config.gdn_geometry());
        let mut cache = GpuSessionCache::from_session_standalone(&sess, &weights, &gpu)
            .expect("from_session_standalone");
        if let Some(coord) = cache.coord.clone() {
            cache.allocate_paged_blocks(&coord, prompt.len()).expect("alloc");
        }
        let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
        let pre = prefill_with_cache_qwen(
            &weights, &prompt, &mut sess, &gpu, Some(&mut cache), Vec::new(),
            &mut computed_embeddings,
        ).expect("prefill");
        let first_pred = argmax(&pre.logits);
        // Blocks for the M tokens that AR-decode / verify will WRITE next.
        // `allocate_paged_blocks` only covers the prompt; every production
        // caller (state.rs:7632 for the M-token verify, generate.rs:475 for
        // AR decode) calls `ensure_paged_block_capacity` before the write.
        // Without it the block-table entry for the not-yet-allocated page is
        // still 0, so BOTH the paged KV write and the SDP read alias to
        // physical block 0 — silently clobbering logical positions [0, M) of
        // this session's own KV and making the result M-dependent.
        if let Some(coord) = cache.coord.clone() {
            cache
                .ensure_paged_block_capacity(&coord, prompt.len() + m_cap)
                .expect("ensure_paged_block_capacity");
        }
        (sess, cache, first_pred)
    };

    // ---- 1. AR reference: MB chained greedy decode_step_fast --------------
    let (mut sess, mut cache, first_pred) = prefill_fresh(mb);
    let mut feed_tokens: Vec<u32> = Vec::with_capacity(mb);
    let mut ar_next: Vec<u32> = Vec::with_capacity(mb);
    let mut ar_hidden: Vec<Vec<f32>> = Vec::with_capacity(mb);
    let mut feed = first_pred;
    for _ in 0..mb {
        feed_tokens.push(feed);
        let r = decode_step_fast(
            &weights, feed, &mut sess, &gpu, Some(&mut cache),
            QWEN_IM_END, false, true,
        ).expect("decode_step_fast");
        ar_next.push(r.next_token);
        ar_hidden.push(r.hidden_state.expect("want_hidden"));
        feed = r.next_token;
    }
    drop(cache);
    drop(sess);
    eprintln!("[m-inv] AR feed = {feed_tokens:?}");
    eprintln!("[m-inv] AR next = {ar_next:?}");

    // ---- 2. Leg A: verify at M = MA from a FRESH identical prefill --------
    let (mut sa, mut ca, fp_a) = prefill_fresh(mb);
    assert_eq!(fp_a, first_pred, "prefill not deterministic across repeats");
    let mut pool_a = GdnPertokPool::new(1);
    let a = fast_batched_verify_qwen(
        &weights, &feed_tokens[0..ma], &mut sa, &gpu, &mut ca, &mut pool_a, 0,
        QWEN_IM_END, false, true,
    ).expect("verify M=MA");
    eprintln!("[m-inv] A(M={ma}).next = {:?}", a.next_tokens);

    // ---- 3. Leg B: verify at M = MB from a FRESH identical prefill --------
    let (mut sb, mut cb, fp_b) = prefill_fresh(mb);
    assert_eq!(fp_b, first_pred, "prefill not deterministic across repeats");
    let mut pool_b = GdnPertokPool::new(1);
    let b = fast_batched_verify_qwen(
        &weights, &feed_tokens[0..mb], &mut sb, &gpu, &mut cb, &mut pool_b, 0,
        QWEN_IM_END, false, true,
    ).expect("verify M=MB");
    eprintln!("[m-inv] B(M={mb}).next = {:?}", b.next_tokens);

    // ---- 4. Compare -------------------------------------------------------
    let ah = a.hidden_states.as_ref().expect("A hidden");
    let bh = b.hidden_states.as_ref().expect("B hidden");
    let mut fail = false;

    for j in 0..ma {
        let (md, mi) = max_abs(&ah[j], &bh[j]);
        let fd = first_bit_diff(&ah[j], &bh[j]);
        let (md_ar_a, _) = max_abs(&ah[j], &ar_hidden[j]);
        let (md_ar_b, _) = max_abs(&bh[j], &ar_hidden[j]);
        eprintln!(
            "[m-inv] row {j}: A={} B={} AR={} | AvsB max_abs={md:.6e} @{mi} bitdiff@{fd:?} | AvsAR={md_ar_a:.6e} BvsAR={md_ar_b:.6e}",
            a.next_tokens[j], b.next_tokens[j], ar_next[j]);
        if a.next_tokens[j] != b.next_tokens[j] {
            eprintln!("[m-inv]   ROW {j} TOKEN MISMATCH A vs B");
            fail = true;
        }
        if a.next_tokens[j] != ar_next[j] {
            eprintln!("[m-inv]   ROW {j} TOKEN MISMATCH A vs AR");
            fail = true;
        }
        if b.next_tokens[j] != ar_next[j] {
            eprintln!("[m-inv]   ROW {j} TOKEN MISMATCH B vs AR");
            fail = true;
        }
    }
    for j in ma..mb {
        let (md_ar_b, _) = max_abs(&bh[j], &ar_hidden[j]);
        eprintln!(
            "[m-inv] row {j}: B={} AR={} | BvsAR max_abs={md_ar_b:.6e}",
            b.next_tokens[j], ar_next[j]);
        if b.next_tokens[j] != ar_next[j] {
            eprintln!("[m-inv]   ROW {j} TOKEN MISMATCH B vs AR");
            fail = true;
        }
    }

    assert!(!fail, "M-INVARIANCE FAIL: verify(M={mb}) != M={ma} / AR row-for-row");
    eprintln!("[m-inv] PASS - verify is M-invariant for MA={ma} MB={mb}");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
