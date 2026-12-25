// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Math-equivalence test for `batched_verify_n_sessions_m` on the
//! paged KV cache backend (the sole backend since 2026-05-30; radix
//! prefix cache is always on). Constructs sessions through
//! `from_session_with_paged` so the FA KV write/read goes through
//! `laiath_kv_write_pos_bf16_paged_m` and the paged `_paged` SDP
//! kernel chain.
//!
//! Why this exists: production WL-07 runs with `--max-concurrent 4
//! --mtp-gguf`. Server-side smoke tests previously showed per-session
//! output truncation that did NOT reproduce on the (now-removed) flat
//! path's math-equiv test. This test isolates whether
//! `batched_verify_n_sessions_m` is bit-equivalent to single-session
//! `fast_batched_verify` when both run on the paged backend.
//!
//! Verify tokens are a window of the model's own greedy chain (golden:
//! prefill + sequential `decode_step_fast_logprobs`), i.e. an all-accept MTP
//! round, chosen deterministically as the first window whose golden top-1 vs
//! top-2 logit margin is >= NEAR_TIE_LOGIT_MARGIN at every compared position
//! (fails loudly if none). Asserts batched == solo per position and solo ==
//! golden next token.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   LAIATH_TEST_GGUF="$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
//!     cargo test -p laiath-core --features sycl --release \
//!     --test cb_batch_n_m_verify_paged_equiv_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    batched_verify_n_sessions_m, decode_step_fast_logprobs, fast_batched_verify, prefill_with_cache,
    GpuSessionCache,
};
use laiath_core::model::gdn_pertok_pool::GdnPertokPool;
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const DEFAULT_GGUF_PATH: &str = "Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";
const N: usize = 4;
const M: usize = 3;

/// Top-1 vs top-2 logit gap below which a golden position is a near-tie and
/// is not used. exp-4v (debug-graph-20261028T_verify_paged_equiv.json,
/// 2026-10-28) measured per-token logit deviations between correct verify
/// paths (batched N=4/N=1, solo verify, sequential decode) of up to ~0.96 and
/// a batched-vs-solo top-2 gap swing of ~0.57. A gap moves by at most ~2x the
/// per-token deviation (~1.9) when its two logits move in opposite
/// directions, so 2.0 keeps every compared argmax out of reach of that noise.
const NEAR_TIE_LOGIT_MARGIN: f32 = 2.0;
/// Golden decode steps searched for a near-tie-free verify window.
const MAX_GOLDEN_STEPS: usize = 48;

fn top2_margin(logits: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in logits {
        if x > a { b = a; a = x; } else if x > b { b = x; }
    }
    a - b
}

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

struct PagedRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
}

fn build_paged_rig(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    max_ctx: usize,
    max_concurrent: usize,
) -> PagedRig {
    let n_fa_layers = weights.layer_types.iter()
        .filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention))
        .count();
    let page_size = 64usize;
    let kv_stride = weights.n_kv_heads * weights.head_dim;
    let blocks_per_session = max_ctx.div_ceil(page_size);
    let cushion_mul = 3usize;
    let total_blocks = max_concurrent * blocks_per_session * cushion_mul + 8;

    let shared_fa = Arc::new(SharedBlockPool::new(
        0, n_fa_layers, total_blocks, page_size, kv_stride,
    ));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, None, radix);

    let pool_blocks = max_concurrent * blocks_per_session * cushion_mul + 8;
    let pool = BlockPool::with_blocks(pool_blocks.max(64), max_ctx, 16);
    let coord = KVCacheCoordinator::new(pool, weights.layer_types.clone())
        .with_backend(backend);
    let coord_arc = Arc::new(Mutex::new(coord));

    let fa_backing = {
        let g = coord_arc.lock().expect("coord poisoned");
        let b = g.backend().expect("backend");
        let d = &b.shared_fa_pool;
        Arc::new(
            SharedKvBacking::alloc(gpu, d.num_layers(), d.total_blocks_per_layer(),
                                   d.page_size(), d.kv_stride())
                .expect("alloc fa_backing"),
        )
    };

    PagedRig { coord: coord_arc, fa_backing }
}

fn build_prefilled_paged(
    prompt_ids: &[u32],
    weights: &ModelWeights,
    gpu: &GpuDevice,
    rig: &PagedRig,
    max_ctx: usize,
) -> (Session, GpuSessionCache, u32, f32) {
    let mut session = Session::new(
        &weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx,
        weights.config.gdn_geometry(),
    );
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, weights, gpu, backend,
            None,                       // gdn_pool — None in this test
            Some(rig.fa_backing.clone()),
            None,                       // fa_backing_tq
            None,                       // fa_backing_oscar
            None,                       // mtp_backing — verifying main-model only
            rig.coord.clone(),
        ).expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, prompt_ids.len()).expect("allocate prompt blocks");
    let r = prefill_with_cache(weights, prompt_ids, &mut session, gpu, Some(&mut gc), Vec::new(), &mut Vec::new())
        .expect("prefill_with_cache (paged)");
    let first = argmax(&r.logits);
    (session, gc, first, top2_margin(&r.logits))
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn test_batched_verify_n_m_paged_equivalence() {
    let path = gguf_path();
    eprintln!("[verify-paged-equiv] gguf = {}", path);

    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");

    let messages = [ChatMessage::user(
        "Explain in two sentences why the sky is blue.",
    )];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    let eos = tokenizer.eos_token_id;
    // Room for prompt + golden prefix (<= MAX_GOLDEN_STEPS) + M verify tokens + headroom.
    let max_ctx = (prompt_ids.len() + MAX_GOLDEN_STEPS + 4 * M + 32).max(128);
    eprintln!(
        "[verify-paged-equiv] prompt_len={} max_ctx={} N={} M={} near_tie_margin={}",
        prompt_ids.len(), max_ctx, N, M, NEAR_TIE_LOGIT_MARGIN,
    );

    // Golden chain: prefill + sequential single-token decode (top-2 logprobs)
    // on its own rig. golden[k] = k-th greedy answer token, margin[k] = its
    // top-1 minus top-2 logit (logprob differences equal logit differences).
    let (golden, margin) = {
        let rig_g = build_paged_rig(&weights, &gpu, max_ctx, 1);
        let (mut g_session, mut g_cache, g0, m0) =
            build_prefilled_paged(&prompt_ids, &weights, &gpu, &rig_g, max_ctx);
        let mut golden = vec![g0];
        let mut margin = vec![m0];
        while golden.len() <= MAX_GOLDEN_STEPS && golden[golden.len() - 1] != eos {
            let tok = golden[golden.len() - 1];
            g_cache.ensure_paged_block_capacity(&rig_g.coord, g_session.pos)
                .expect("ensure paged blocks (golden)");
            let r = decode_step_fast_logprobs(
                &weights, tok, &mut g_session, &gpu, Some(&mut g_cache), eos, false, 2,
            ).expect("decode_step_fast_logprobs (golden)");
            let lp = r.logprobs.expect("golden logprobs");
            assert!(
                lp.top.len() >= 2 && lp.top[0].0 == r.next_token,
                "golden top-2 malformed: top={:?} next_token={}", lp.top, r.next_token,
            );
            golden.push(r.next_token);
            margin.push(lp.top[0].1 - lp.top[1].1);
        }
        (golden, margin)
    };
    eprintln!("[verify-paged-equiv] golden chain (token, margin): {:?}",
              golden.iter().zip(margin.iter()).collect::<Vec<_>>());

    // Deterministic start point: the first k whose golden tokens k..=k+M are
    // all non-EOS with margin >= NEAR_TIE_LOGIT_MARGIN (the prefill must
    // reproduce golden[k], and verify outputs k+1..=k+M are compared). No
    // such window -> fail loudly, naming every near-tie position.
    let start = (0..golden.len().saturating_sub(M))
        .find(|&s| (s..=s + M).all(|k| golden[k] != eos && margin[k] >= NEAR_TIE_LOGIT_MARGIN))
        .unwrap_or_else(|| panic!(
            "no verify window of {} consecutive golden tokens with top-1/top-2 logit margin >= {} \
             in {} golden steps; near-tie positions (k, token, margin): {:?}",
            M + 1, NEAR_TIE_LOGIT_MARGIN, golden.len(),
            golden.iter().zip(margin.iter()).enumerate()
                .filter(|(_, (_, m))| **m < NEAR_TIE_LOGIT_MARGIN)
                .map(|(k, (&t, &m))| (k, t, m))
                .collect::<Vec<_>>(),
        ));
    let mut ctx_ids = prompt_ids.clone();
    ctx_ids.extend_from_slice(&golden[..start]);
    let verify_tokens: Vec<u32> = golden[start..start + M].to_vec();
    let golden_next: Vec<u32> = golden[start + 1..start + 1 + M].to_vec();
    let golden_next_margin: Vec<f32> = margin[start + 1..start + 1 + M].to_vec();
    eprintln!(
        "[verify-paged-equiv] window start={start} ctx_len={} verify={:?} golden_next={:?} margins={:?}",
        ctx_ids.len(), verify_tokens, golden_next, golden_next_margin,
    );

    // Branch A: N=4 paged sessions through batched_verify_n_sessions_m.
    let rig_a = build_paged_rig(&weights, &gpu, max_ctx, N + 1);
    let mut a_sessions: Vec<Session> = Vec::with_capacity(N);
    let mut a_caches: Vec<GpuSessionCache> = Vec::with_capacity(N);
    let mut a_first_tokens: Vec<u32> = Vec::with_capacity(N);
    for _ in 0..N {
        let (s, c, t, _) = build_prefilled_paged(&ctx_ids, &weights, &gpu, &rig_a, max_ctx);
        a_sessions.push(s);
        a_caches.push(c);
        a_first_tokens.push(t);
    }
    eprintln!("[verify-paged-equiv] prefilled {} paged sessions, first_token={}",
              N, a_first_tokens[0]);
    // Confirm all 4 prefilled to the same first_token (deterministic given same prompt).
    for i in 1..N {
        assert_eq!(a_first_tokens[i], a_first_tokens[0],
            "paged prefill not deterministic across sessions: s0={} s{}={}",
            a_first_tokens[0], i, a_first_tokens[i]);
    }
    assert_eq!(
        a_first_tokens[0], verify_tokens[0],
        "prefill of prompt+golden[..{start}] did not reproduce golden[{start}] (margin {}): prefill={} golden={}",
        margin[start], a_first_tokens[0], verify_tokens[0],
    );

    // Verify tokens: the golden chain window (an all-accept MTP round:
    // in-distribution, varied tokens, every compared argmax clear of the
    // near-tie margin).
    let verify_tokens_per_session: Vec<Vec<u32>> = vec![verify_tokens.clone(); N];

    // Reserve KV-pool capacity for the M verify tokens per session BEFORE
    // dispatch. `batched_verify_n_sessions_m` writes via the paged_m KV write
    // which assumes the block table for `[pos_i .. pos_i + M)` is populated.
    for (s, c) in a_sessions.iter().zip(a_caches.iter_mut()) {
        let abs_pos_after = s.pos + M - 1;
        c.ensure_paged_block_capacity(&rig_a.coord, abs_pos_after)
            .expect("ensure_paged_block_capacity (verify)");
    }

    // EOS is NOT masked (same policy as qwen_verify_parity.rs). With masking
    // on, <|im_end|> (the true top-1 at every position, margin >= 1.7 logits)
    // was hidden and the assert compared a near-tie runner-up ('</' vs
    // '</think>', ~0.2-0.4 logit apart) that even solo-verify vs sequential
    // decode_step_fast disagreed on (debug-graph exp-4v, 2026-10-28). Both
    // paths share the same masked-argmax kernel, so masking added no
    // batched-vs-solo coverage. Do not re-enable without that context.
    let mask_eos = [false; N];
    let mut sess_refs: Vec<&mut Session> = a_sessions.iter_mut().collect();
    let mut cache_refs: Vec<&mut GpuSessionCache> = a_caches.iter_mut().collect();
    let mut a_pool = GdnPertokPool::new(N);
    let a_pool_slots: Vec<usize> = (0..N).collect();
    let a_results = batched_verify_n_sessions_m(
        &weights, &verify_tokens_per_session,
        &mut sess_refs, &mut cache_refs,
        &gpu, &mut a_pool, &a_pool_slots, eos, &mask_eos, true,
    ).expect("batched_verify_n_sessions_m (paged)");
    eprintln!("[verify-paged-equiv] batched results: {} sessions × {} tokens",
              a_results.len(), a_results[0].next_tokens.len());

    // Branch B: 1 reference paged session through fast_batched_verify.
    // Use a fresh rig + coord so its block-pool state is independent (no
    // accidental sharing with branch-A allocations).
    let rig_b = build_paged_rig(&weights, &gpu, max_ctx, 1);
    let (mut b_session, mut b_cache, b_first_token, _) =
        build_prefilled_paged(&ctx_ids, &weights, &gpu, &rig_b, max_ctx);
    assert_eq!(
        b_first_token, a_first_tokens[0],
        "paged solo first_token diverged from paged batched: solo={} batched={}",
        b_first_token, a_first_tokens[0],
    );
    let abs_pos_after = b_session.pos + M - 1;
    b_cache.ensure_paged_block_capacity(&rig_b.coord, abs_pos_after)
        .expect("ensure paged blocks (solo)");
    let b_verify_tokens = verify_tokens.clone();
    let mut b_pool = GdnPertokPool::new(1);
    let b_result = fast_batched_verify(
        &weights, &b_verify_tokens, &mut b_session, &gpu, &mut b_cache, &mut b_pool, 0,
        eos, /*mask_eos=*/ false, true, // see mask_eos note above
    ).expect("fast_batched_verify (paged)");
    eprintln!("[verify-paged-equiv] solo result: {:?}", b_result.next_tokens);

    // Print all 4 batched outputs for visibility.
    for (i, r) in a_results.iter().enumerate() {
        eprintln!("[verify-paged-equiv] sess{i}: {:?}", r.next_tokens);
    }

    // Assert per-position next_token matches across all sessions.
    for sess_idx in 0..N {
        for pos in 0..M {
            let a_tok = a_results[sess_idx].next_tokens[pos];
            let b_tok = b_result.next_tokens[pos];
            assert_eq!(
                a_tok, b_tok,
                "math-equiv FAIL (paged) session {sess_idx} pos {pos}: batched={a_tok} solo={b_tok}",
            );
        }
    }
    // Golden check: every window position has margin >= NEAR_TIE_LOGIT_MARGIN
    // by construction (asserted here, never skipped), so solo (== batched
    // above) must reproduce the golden next token.
    for pos in 0..M {
        assert!(
            golden_next_margin[pos] >= NEAR_TIE_LOGIT_MARGIN,
            "window invariant broken at pos {pos}: margin {}", golden_next_margin[pos],
        );
        assert_eq!(
            b_result.next_tokens[pos], golden_next[pos],
            "golden FAIL (paged) pos {pos}: verify={} golden={} golden_margin={}",
            b_result.next_tokens[pos], golden_next[pos], golden_next_margin[pos],
        );
    }
    eprintln!("[verify-paged-equiv] PASS — N={N} sessions × M={M} golden-chain verify tokens bit-identical to solo per-position and equal to golden next tokens (paged)");
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
