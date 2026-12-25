// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Math-equivalence test for `batched_mtp_draft_step_n_sessions` on
//! the paged KV cache backend. Mirrors `cb_batch_n_m_verify_paged_equiv_test.rs`
//! layout but exercises the new batched MTP draft path.
//!
//! AC1 (Plan §5): for every session × every draft step k, argmax token
//! id from the batched dispatch must equal the per-session sequential
//! `mtp_draft_step_chained` baseline. NOT logits bit-identity.
//!
//! Run:
//!   export PATH="/c/Program Files (x86)/Intel/oneAPI/2026.1/bin:$PATH"
//!   LAIATH_TEST_GGUF="$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" \
//!   LAIATH_TEST_MTP_GGUF="$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/qwen3.6-35b-Q4_0-pure-MTP.gguf" \
//!     cargo test -p laiath-core --features sycl --release \
//!     --test cb_batch_n_m_draft_paged_equiv_test -- --ignored --nocapture --test-threads=1

#![cfg(feature = "sycl")]

use std::sync::{Arc, Mutex};

use laiath_cache::backend::KvCacheBackend;
use laiath_cache::cache::KVCacheCoordinator;
use laiath_cache::memory::BlockPool;
use laiath_cache::radix::RadixTree;
use laiath_cache::SharedBlockPool;

use laiath_core::cache::Session;
use laiath_core::model::forward::int4::{
    prefill_with_cache, GpuSessionCache,
};
use laiath_core::model::generate::argmax;
use laiath_core::model::gguf::GgufFile;
use laiath_core::model::mtp::{
    batched_mtp_draft_step_n_sessions, mtp_draft_step_chained, mtp_draft_step_soa,
    mtp_prefill_soa, MtpHeadWeightsSoa, MtpPagedSideChannel,
    MtpPagedSideChannelBatched, MtpScratchBuffersSoa, SessionMtpInputs,
};
use laiath_core::model::mtp_scratch_pool::MtpBatchedScratch;
use laiath_core::model::shared_kv_backing::SharedKvBacking;
use laiath_core::model::tokenizer::{ChatMessage, Tokenizer};
use laiath_core::model::weights::ModelWeights;
use laiath_kernels::gpu::GpuDevice;

const DEFAULT_GGUF_PATH: &str = "Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";
const DEFAULT_MTP_PATH: &str = "Qwen3.6-35B-A3B-GGUF/qwen3.6-35b-Q4_0-pure-MTP.gguf";

const N: usize = 2;  // batch size — keeping at 2 for fast test
const K: usize = 2;  // draft steps per session

fn gguf_path() -> String {
    std::env::var("LAIATH_TEST_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_GGUF_PATH))
}

fn mtp_path() -> String {
    std::env::var("LAIATH_TEST_MTP_GGUF").unwrap_or_else(|_| laiath_test_meta::model_path_str(DEFAULT_MTP_PATH))
}

struct PagedRig {
    coord: Arc<Mutex<KVCacheCoordinator>>,
    fa_backing: Arc<SharedKvBacking>,
    mtp_backing: Arc<SharedKvBacking>,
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
    // MTP shared pool — single-layer paged pool for the MTP-head KV.
    // Without this the cache `from_session_with_paged` skips the
    // `mtp_block_table_dev` allocation and the test panics later.
    let shared_mtp = Arc::new(SharedBlockPool::new(
        1, /*num_layers=*/ 1, total_blocks, page_size, kv_stride,
    ));
    let radix = Arc::new(RadixTree::new());
    let backend = KvCacheBackend::new(shared_fa, Some(shared_mtp), radix);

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

    // MTP backing: 1 layer, sized for the same paged shape.
    let mtp_backing = Arc::new(
        SharedKvBacking::alloc(gpu, 1, total_blocks, page_size, kv_stride)
            .expect("alloc mtp_backing"),
    );

    PagedRig { coord: coord_arc, fa_backing, mtp_backing }
}

fn build_prefilled_paged(
    prompt_ids: &[u32],
    weights: &ModelWeights,
    gpu: &GpuDevice,
    rig: &PagedRig,
    max_ctx: usize,
) -> (Session, GpuSessionCache, u32, Vec<f32>) {
    let mut session = Session::new(
        &weights.layer_types, weights.n_kv_heads, weights.head_dim, max_ctx,
        weights.config.gdn_geometry(),
    );
    let mut gc = {
        let g = rig.coord.lock().expect("coord poisoned");
        let backend = g.backend().expect("backend");
        GpuSessionCache::from_session_with_paged(
            &session, weights, gpu, backend,
            None,                              // gdn_pool
            Some(rig.fa_backing.clone()),
            None,                              // fa_backing_tq
            None,                              // fa_backing_oscar
            Some(rig.mtp_backing.clone()),     // MTP backing for paged MTP KV
            rig.coord.clone(),
        ).expect("from_session_with_paged")
    };
    gc.allocate_paged_blocks(&rig.coord, prompt_ids.len()).expect("allocate prompt blocks");
    let r = prefill_with_cache(weights, prompt_ids, &mut session, gpu, Some(&mut gc), Vec::new(), &mut Vec::new())
        .expect("prefill_with_cache (paged)");
    let first = argmax(&r.logits);
    // Build all_hidden host vec for MTP prefill.
    let all_hidden = r.all_hidden_states
        .expect("prefill_with_cache must return all_hidden_states when MTP path is exercised");
    (session, gc, first, all_hidden)
}

#[laiath_test_macros::laiath_test(
    wl="ALL", suite="none", tier="T3", status="ignored", needs_gpu="inference",
    model="qwen3.6", feature="M3-batching,M5-spec-decode", exe="none", api="none",
    judgment="deterministic-assert",
)]
#[test]
#[ignore]
fn test_batched_mtp_draft_paged_equivalence() {
    let path = gguf_path();
    let mtp = mtp_path();
    eprintln!("[draft-paged-equiv] gguf = {}", path);
    eprintln!("[draft-paged-equiv] mtp  = {}", mtp);

    let gguf = GgufFile::open(&path).expect("GGUF open");
    let tokenizer = Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let gpu = GpuDevice::init().expect("GPU init");
    let mut weights = ModelWeights::load(&gguf, &gpu).expect("load");
    weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
    // LAIATH_TEST_MTP_GGUF=embedded: the NextN head embedded in the main GGUF
    // (Qwen3.6 UD, dense Qwen3.8-27B), loaded the way the engine does.
    let mtp_head = if mtp == "embedded" {
        let blk_idx = weights.config.mtp_block_idx.expect("GGUF has no embedded MTP block");
        MtpHeadWeightsSoa::load_embedded(&gguf, &path, blk_idx, &gpu).expect("embedded MTP head load")
    } else {
        MtpHeadWeightsSoa::load(&mtp, &gpu).expect("MTP head load")
    };

    let messages = [ChatMessage::user(
        "What is the capital of France? Answer in one word.",
    )];
    let prompt_ids = tokenizer.apply_chat_template(&messages, true, Some(false));
    // Reserve enough room for prompt + K draft tokens + headroom.
    let max_ctx = (prompt_ids.len() + 4 * K + 32).max(128);
    let h = weights.hidden_size;
    eprintln!(
        "[draft-paged-equiv] prompt_len={} max_ctx={} N={} K={}",
        prompt_ids.len(), max_ctx, N, K,
    );

    // ===== Branch A: batched draft over N sessions =====
    let rig_a = build_paged_rig(&weights, &gpu, max_ctx, N + 1);

    let mut a_sessions: Vec<Session> = Vec::with_capacity(N);
    let mut a_caches: Vec<GpuSessionCache> = Vec::with_capacity(N);
    let mut a_first_tokens: Vec<u32> = Vec::with_capacity(N);
    let mut a_last_hidden: Vec<Vec<f32>> = Vec::with_capacity(N);
    let mut a_scratches: Vec<MtpScratchBuffersSoa> = Vec::with_capacity(N);

    for _ in 0..N {
        let (s, c, t, all_hidden) =
            build_prefilled_paged(&prompt_ids, &weights, &gpu, &rig_a, max_ctx);
        // last_hidden = the final post-prefill hidden row (length h).
        let lh = all_hidden[(prompt_ids.len() - 1) * h..prompt_ids.len() * h].to_vec();
        a_last_hidden.push(lh);

        // Allocate MTP scratch + run MTP prefill so the MTP KV cache is
        // populated up to position prompt_len.
        let mut scratch = MtpScratchBuffersSoa::alloc(
            &gpu, &weights, max_ctx, rig_a.mtp_backing.clone(),
        ).expect("scratch alloc");

        let mtp_paged = c.mtp_block_table_dev.as_ref().map(|bt| MtpPagedSideChannel {
            block_table_dev: bt.as_ptr(),
            page_size: c.page_size as i32,
            n_blocks_per_session: max_ctx.div_ceil(c.page_size) as i32,
        }).expect("mtp_block_table_dev present");

        mtp_prefill_soa(
            &mtp_head, &weights, &all_hidden, &prompt_ids,
            &mut scratch, &gpu, Some(mtp_paged), /*main_scratch=*/ None,
        ).expect("mtp_prefill_soa");

        a_sessions.push(s);
        a_caches.push(c);
        a_first_tokens.push(t);
        a_scratches.push(scratch);
    }
    eprintln!("[draft-paged-equiv] prefilled {} paged sessions, first_token={}",
              N, a_first_tokens[0]);
    for i in 1..N {
        assert_eq!(a_first_tokens[i], a_first_tokens[0],
            "paged prefill not deterministic across sessions: s0={} s{}={}",
            a_first_tokens[0], i, a_first_tokens[i]);
    }

    // Allocate enough paged blocks for K draft positions.
    for c in a_caches.iter_mut() {
        c.ensure_paged_block_capacity(&rig_a.coord, prompt_ids.len() + K)
            .expect("ensure_paged_block_capacity (draft)");
    }

    // Build MtpPagedSideChannelBatched.
    let block_tables: Vec<*const i32> = a_caches.iter()
        .map(|c| c.mtp_block_table_dev.as_ref().expect("mtp bt").as_ptr())
        .collect();
    let n_blocks: Vec<i32> = a_caches.iter()
        .map(|c| max_ctx.div_ceil(c.page_size) as i32)
        .collect();
    let page_size = a_caches[0].page_size as i32;
    let paged = MtpPagedSideChannelBatched {
        block_tables_dev: &block_tables,
        page_size,
        n_blocks_per_session: &n_blocks,
    };

    // Per-session inputs.
    let mut a_draft_tokens: Vec<Vec<u32>> = (0..N).map(|_| Vec::with_capacity(K)).collect();
    let mut a_kv_checkpoints: Vec<usize> = vec![0usize; N];

    // Build SessionMtpInputs slice.
    let draft_start_pos = prompt_ids.len();
    {
        let mut inputs: Vec<SessionMtpInputs<'_>> = Vec::with_capacity(N);
        for i in 0..N {
            let dt_ref: &mut Vec<u32> = unsafe {
                &mut *(a_draft_tokens.as_mut_ptr().add(i))
            };
            let ck_ref: &mut usize = unsafe {
                &mut *(a_kv_checkpoints.as_mut_ptr().add(i))
            };
            inputs.push(SessionMtpInputs {
                last_confirmed: a_first_tokens[i],
                last_hidden: a_last_hidden[i].as_slice(),
                draft_start_pos,
                draft_tokens: dt_ref,
                mtp_kv_checkpoint: ck_ref,
            });
        }
        let mut scratch_refs: Vec<&mut MtpScratchBuffersSoa> = a_scratches.iter_mut().collect();
        let mut batched_scratch = MtpBatchedScratch::alloc(&gpu, &weights, N)
            .expect("MtpBatchedScratch alloc");

        batched_mtp_draft_step_n_sessions(
            &mtp_head, &weights,
            &mut inputs,
            &mut scratch_refs,
            &mut batched_scratch,
            paged,
            K,
            &gpu,
            /*eos_id=*/ 0,
            /*cascade_shared_len=*/ 0,
            /*cascade_part_out=*/ std::ptr::null_mut(),
            /*cascade_part_max=*/ std::ptr::null_mut(),
            /*cascade_part_lse=*/ std::ptr::null_mut(),
        ).expect("batched_mtp_draft_step_n_sessions");
    }

    // Print all 4 batched outputs for visibility.
    for (i, dt) in a_draft_tokens.iter().enumerate() {
        eprintln!("[draft-paged-equiv] (batched) sess{i}: {dt:?}");
    }

    // MTP KV cursor invariant: K draft steps write exactly K MTP KV slots
    // (checkpoint..checkpoint+K). V05: on a head without the batched-MoE
    // route (dense / mixed-quant embedded head, e.g. Qwen3.8-27B) Phase A and
    // the per-session fallback both ran, advancing the cursor by 2K and
    // writing past the block table. Run this test with such a GGUF too.
    for i in 0..N {
        let kv_after = a_scratches[i].kv.kv_pos();
        assert_eq!(
            kv_after, a_kv_checkpoints[i] + K,
            "batched draft MTP KV cursor: sess{i} checkpoint={} after={kv_after} (expected +{K})",
            a_kv_checkpoints[i],
        );
    }

    // ===== Branch B: per-session sequential draft (reference) =====
    // Use a fresh rig + prefilled sessions to avoid cross-branch state.
    let rig_b = build_paged_rig(&weights, &gpu, max_ctx, N + 1);
    let mut b_draft_tokens: Vec<Vec<u32>> = (0..N).map(|_| Vec::with_capacity(K)).collect();

    for i in 0..N {
        let (s, mut c, t, all_hidden) =
            build_prefilled_paged(&prompt_ids, &weights, &gpu, &rig_b, max_ctx);
        assert_eq!(t, a_first_tokens[0],
            "ref prefill diverged: solo={} batched_a={}", t, a_first_tokens[0]);
        let last_hidden = all_hidden[(prompt_ids.len() - 1) * h..prompt_ids.len() * h].to_vec();

        let mut scratch = MtpScratchBuffersSoa::alloc(
            &gpu, &weights, max_ctx, rig_b.mtp_backing.clone(),
        ).expect("scratch alloc (ref)");
        let mtp_paged = c.mtp_block_table_dev.as_ref().map(|bt| MtpPagedSideChannel {
            block_table_dev: bt.as_ptr(),
            page_size: c.page_size as i32,
            n_blocks_per_session: max_ctx.div_ceil(c.page_size) as i32,
        }).expect("mtp bt (ref)");

        mtp_prefill_soa(
            &mtp_head, &weights, &all_hidden, &prompt_ids,
            &mut scratch, &gpu, Some(mtp_paged), /*main_scratch=*/ None,
        ).expect("mtp_prefill_soa (ref)");

        c.ensure_paged_block_capacity(&rig_b.coord, prompt_ids.len() + K)
            .expect("ensure_paged_block_capacity (ref)");

        let _ = s; // session.pos unchanged from prefill end

        // Run K draft steps sequentially per session.
        let mut tokens = Vec::with_capacity(K);
        for step in 0..K {
            if step == 0 {
                let r = mtp_draft_step_soa(
                    &mtp_head, &weights, Some(last_hidden.as_slice()),
                    a_first_tokens[i], draft_start_pos + step,
                    &mut scratch, &gpu, false, Some(mtp_paged),
                ).expect("mtp_draft_step_soa (ref)");
                tokens.push(r.token_id);
            } else {
                let prev_ptr = unsafe {
                    scratch.argmax_out.as_ptr().add(step - 1) as *const i32
                };
                mtp_draft_step_chained(
                    &mtp_head, &weights, None, prev_ptr,
                    draft_start_pos + step,
                    &mut scratch, &gpu, false, step, Some(mtp_paged),
                ).expect("mtp_draft_step_chained (ref)");
                tokens.push(u32::MAX);
            }
        }
        // Batched D→H of the chained tokens.
        if K > 1 {
            let mut tok_host = vec![0i32; 8];
            scratch.argmax_out.copy_to_host(&mut tok_host).expect("argmax D→H");
            for step in 1..K {
                tokens[step] = tok_host[step] as u32;
            }
        }
        b_draft_tokens[i] = tokens;
    }

    for (i, dt) in b_draft_tokens.iter().enumerate() {
        eprintln!("[draft-paged-equiv] (per-session) sess{i}: {dt:?}");
    }

    // ===== Assert: per-session per-step argmax tokens match =====
    for sess_idx in 0..N {
        for step in 0..K {
            let a_tok = a_draft_tokens[sess_idx][step];
            let b_tok = b_draft_tokens[sess_idx][step];
            assert_eq!(
                a_tok, b_tok,
                "math-equiv FAIL (draft) session {sess_idx} step {step}: batched={a_tok} per-session={b_tok}",
            );
        }
    }
    eprintln!(
        "[draft-paged-equiv] PASS — N={N} sessions × K={K} draft tokens \
         per-session per-step argmax-token-id identical between batched and per-session",
    );
}

#[cfg(test)]
mod __laiath_dump {
    laiath_test_meta::dump_meta_test!();
}
