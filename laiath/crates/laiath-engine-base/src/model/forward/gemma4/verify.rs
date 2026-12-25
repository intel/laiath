// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 multi-token speculative verify forward.
//!
//! Issue #668 (Gemma4 MTP continuous batching). `verify_seq_gemma4` runs a
//! single session's M-token verify sequence `[last_confirmed, draft_0, ..]`
//! through ONE `seq_q = M` paged forward and returns the per-position argmax
//! (size M) plus optional per-position post-output_norm hidden states.
//!
//! This is the single-session core unit that the N-session batched verify
//! host wraps. It is the fused counterpart to running M sequential
//! `decode_step_gemma4` calls; the AC1 reference test
//! (`gemma4_verify_parity`) pins that the per-position argmax of this fused
//! forward equals the chained sequential decode under greedy + the
//! production quant path (Phase 0(c) CAVEAT 1 — numerical parity is the
//! load-bearing risk, unproven for Gemma4 until that test passes).
//!
//! The layer loop is identical to `prefill_from_pos_gemma4` (same
//! `gemma4_layer_paged` calls, same per-session paged KV write + SDP), so a
//! kernel refactor cannot silently diverge the verify path from prefill. The
//! only differences vs `prefill_from_pos_gemma4` are at the tail: the LM head
//! runs over ALL M rows (not just the last), and argmax is per-position.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::weights::ModelWeights;
use crate::model::forward_result::BatchedVerifyResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::utils::embed_lookup;

/// Run one session's M-token verify sequence through a single fused
/// `seq_q = M` paged forward.
///
/// `tokens` are the M verify tokens `[last_confirmed, draft_0, .., draft_{k-1}]`
/// to be consumed at positions `[start_pos .. start_pos + M)`. On return the
/// session's paged KV holds these M tokens and `session.pos == start_pos + M`
/// — the caller (verify driver) is responsible for any accept-prefix rollback
/// (`set_kv_pos`-style) on reject, since this writes all M tokens'
/// (speculative) KV up front.
///
/// Returns `BatchedVerifyResult { next_tokens, hidden_states }` where
/// `next_tokens[j]` is the main-model greedy prediction after consuming
/// `tokens[0..=j]` (i.e. the verify target for `draft_j`), and
/// `hidden_states[j]` (when `want_hidden`) is the post-output_norm hidden at
/// position j, used to seed the next draft on a full-accept.
#[cfg(feature = "sycl")]
pub fn verify_seq_gemma4(
    weights: &ModelWeights,
    tokens: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut crate::model::forward::int4::GpuSessionCache>,
    start_pos: usize,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
    // #668 ROOT-CAUSE FIX: when `true`, the K/V for ROW 0 (the seed token at
    // `start_pos`) is NOT written to the paged pool — the existing K/V there
    // (from a prior PREFILL write) is preserved and attended. Used on the FIRST
    // verify round, where the seed is the last prompt token whose K/V the
    // prefill already wrote: the seq_q=M verify K/V write is NOT bit-identical
    // to prefill's for that token/position (proven: gemma4_round0_rewrite_pin),
    // so re-writing it would drift the KV history from AR. Row 0 still attends
    // [0..=start_pos] (its own position uses the preserved prefill K/V) and
    // still produces verify_ids[0]; only the WRITE is suppressed. `false` on
    // later rounds (deferred-bonus seed whose K/V this verify legitimately
    // installs, matching AR's seq_q=1 decode write).
    skip_seed_kv_write: bool,
) -> Result<BatchedVerifyResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::forward_gemma4::gemma4_layer_paged;
    use crate::model::weights::{LayerType, LayerWeights, tensor_dtype};

    let m = tokens.len();
    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let total_seq_k = start_pos + m;

    assert!(m > 0, "verify_seq_gemma4: tokens must not be empty");
    assert!(start_pos > 0,
        "verify_seq_gemma4 requires a prefilled session (start_pos > 0)");
    assert!(
        session.pos == start_pos,
        "verify_seq_gemma4: session.pos {} != start_pos {}",
        session.pos, start_pos,
    );
    assert!(
        total_seq_k <= session.max_context,
        "verify_seq_gemma4: context overflow {} + {} > {}",
        start_pos, m, session.max_context,
    );

    let gc = gpu_cache.as_mut().ok_or_else(|| anyhow::anyhow!(
        "verify_seq_gemma4 requires Some(gpu_cache)"
    ))?;

    // Reuse the persistent chunked-prefill scratch (sized for seq_len rows).
    // Verify M is small (k+1, typically 3), so this is always a cheap reuse
    // of the prefill scratch that already exists post-prefill.
    let cached_ok = gc.chunked_scratch.is_some()
        && gc.chunked_scratch_seq_len >= m;
    let mut buf = if cached_ok {
        gc.chunked_scratch.take().unwrap()
    } else {
        let new_buf = ScratchBuffers::alloc_soa(gpu, m, 1, weights)?;
        gc.chunked_scratch_seq_len = m.max(gc.chunked_scratch_seq_len);
        new_buf
    };

    // Position IDs for the M verify tokens: [start_pos .. total_seq_k).
    let pos_ids: Vec<i32> = (start_pos as i32..total_seq_k as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup + sqrt(hidden_size) scale (Gemma 4 quirk) — identical
    // to prefill_from_pos_gemma4 / decode_step_gemma4.
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, tokens, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), m * hidden_size);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;
    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

    // Grow the paged block-table to cover the M verify positions
    // [start_pos .. start_pos + m). Without this, when the verify tokens
    // cross a page boundary (e.g. page_size=64, start_pos=128, m=3 spills
    // into page 2 = positions 128..191), the device block-table entry for
    // the new page is the still-unallocated sentinel/zero, so the paged KV
    // WRITE for those positions aliases physical block 0 — silently clobbering
    // an earlier prompt position's K/V (#668: M=3 position-1 corruption, the
    // root cause of the seq_q>1 paged-forward parity failure). Same pattern as
    // the MTP decode-loop fix (commit 38e3d32e) and `generate.rs`'s
    // `ensure_paged_block_capacity` decode call. Mirrors
    // `prefill_from_pos_gemma4` which must also cover its continuation chunk.
    // Self-sufficient variant: cheap no-op when the driver already pre-grew.
    gc.ensure_paged_block_capacity_self(total_seq_k - 1)?;

    // Per-layer paged forward — byte-for-byte the same call shape as
    // prefill_from_pos_gemma4's layer loop (seq_q = m, pos_start = start_pos).
    for il in 0..weights.n_layers {
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len() {
            &weights.layers[il]
        } else {
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "verify_seq_gemma4 requires fa_block_tables_dev populated"
            ))?[fa_rank].as_ptr();

        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "verify_seq_gemma4 requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);

        // #668 bisect: expose the absolute layer index to the paged-attention
        // per-substage dump (no-op unless LAIATH_GEMMA4_PAGED_SUBSTAGE_DUMP set).
        crate::model::layers::attention_gemma4_decode::PAGED_DUMP_LAYER_IDX
            .with(|c| c.set(Some(il)));

        // True PHYSICAL pool block count (2026-07 OOB-read fix) — distinct
        // from `blocks_per_session` (the per-session LOGICAL block-table
        // bound). See `attention_gemma4_decode::gemma4_attn_paged_io` doc.
        let total_pool_blocks = backing.blocks_for(fa_rank) as i32;
        gemma4_layer_paged(
            layer, il, weights, &mut buf,
            /*seq_q=*/ m, /*pos_start=*/ start_pos,
            gpu, window_len,
            k_pool, v_pool, bt_dev,
            page_size_i32, fa_rank as i32, blocks_per_session,
            total_pool_blocks,
            /*skip_first_row_kv_write=*/ skip_seed_kv_write,
        )?;
    }
    // Clear the dump thread-local so a later decode on this thread doesn't
    // inherit a stale layer index.
    crate::model::layers::attention_gemma4_decode::PAGED_DUMP_LAYER_IDX
        .with(|c| c.set(None));

    // Final output_norm over all M rows.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            m as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("verify_seq_gemma4 final norm failed")); }

    // Capture per-position post-output_norm hidden BEFORE the LM head (the LM
    // head reads buf.scratch but does not mutate it). M rows of hidden_size.
    let hidden_states: Option<Vec<Vec<f32>>> = if want_hidden {
        let mut h = vec![0.0f32; m * hidden_size];
        buf.scratch.copy_to_host(&mut h)?;
        Some((0..m).map(|j| h[j * hidden_size..(j + 1) * hidden_size].to_vec()).collect())
    } else {
        None
    };

    // Batched LM head over all M rows: [M, hidden] → [M, vocab]. Uses the SAME
    // kernel (quant_matvec_batched_soa_kq) as decode_step_gemma4 /
    // prefill_from_pos_gemma4 — only the row count differs (m vs 1) — so any
    // per-position argmax divergence vs sequential decode is attributable to
    // the attention/KV path (seq_q=M paged SDP vs seq_q=1 decode SDP), which
    // is exactly what the AC1 parity test isolates.
    //
    // buf.logits is sized [vocab_size] (1 row); allocate an M-row logits slab
    // locally for Phase 1 correctness. Phase 2 promotes this to a persistent
    // gc buffer to avoid the per-call alloc.
    let logits_batch = gpu.alloc::<f32>(m * vocab_size)?;
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            logits_batch.as_mut_ptr(),
            m as i32, vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("verify_seq_gemma4 LM head matvec failed")); }

    // Final logit softcap over all M*vocab elements (the kernel is elementwise
    // over n; pass m*vocab so every row is capped).
    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                logits_batch.as_mut_ptr(),
                g4.final_logit_softcap,
                (m * vocab_size) as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "verify_seq_gemma4 logit softcap failed (rc={rc})"
        )); }
    }

    // Per-position argmax over M rows.
    let argmax_dev = gpu.alloc::<i32>(m)?;
    let rc = unsafe {
        elementwise::laiath_argmax_f32_m(
            logits_batch.as_ptr(),
            vocab_size as i32,
            eos_id as i32,
            if mask_eos { 1 } else { 0 },
            argmax_dev.as_mut_ptr(),
            m as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("verify_seq_gemma4 argmax_f32_m failed")); }

    let mut argmax_host = vec![0i32; m];
    argmax_dev.copy_to_host(&mut argmax_host)?;
    let next_tokens: Vec<u32> = argmax_host.iter().map(|&t| t as u32).collect();

    // Advance session position past the M verify tokens.
    session.pos = total_seq_k;

    // Return scratch for reuse.
    gc.chunked_scratch = Some(buf);

    Ok(BatchedVerifyResult { next_tokens, hidden_states })
}

/// **N-session batched speculative-verify** for Gemma4 (#668, issue task #3).
///
/// Runs M verify tokens for each of N concurrent `ReadyToVerify` sessions.
/// The signature mirrors `batched_verify_n_sessions_m_qwen`, but Gemma4 is
/// structurally much simpler: FROZEN_KV / 0-GDN means there is no GDN
/// recurrence ptr-array bundle, no per-tok conv/state snapshots, no rollback
/// side channel, and no `set_kv_pos` — none of the Qwen verify machinery
/// applies here.
///
/// **Phase 1 (correctness-first):** the body is a per-session loop that calls
/// the validated single-session `verify_seq_gemma4` for each session. This is
/// correct by construction — each session's result is identical to its
/// single-session verify, which AC1 (`gemma4_verify_parity`) already proved
/// equals the chained sequential decode.
///
/// Phase 2 / follow-up would amortise the shared MTP/LM-head weights across
/// the N sessions by stacking their N×M verify rows into one contiguous
/// forward so the weights load once. See the marker in the loop body.
///
/// Per-session math is bit-identical to running each session through
/// `verify_seq_gemma4(tokens, session, gpu, gpu_cache, start_pos, ..)`
/// separately.
///
/// Pre-conditions:
/// - `n >= 2` (N=1 callers fall through to `verify_seq_gemma4` directly).
/// - `n == sessions.len() == gpu_caches.len() == mask_eos_flags.len()`.
/// - All sessions have the same M (`tokens_per_session[i].len()`).
#[cfg(feature = "sycl")]
pub fn batched_verify_n_sessions_m_gemma4(
    weights: &ModelWeights,
    tokens_per_session: &[Vec<u32>],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
    // #668 ROOT-CAUSE FIX: per-session — when `true`, the seed (row 0) K/V is
    // NOT written (preserves the prefill write on the first verify round). See
    // `verify_seq_gemma4`.
    skip_seed_kv_write: &[bool],
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    let n = tokens_per_session.len();
    assert!(n >= 2, "batched_verify_n_sessions_m_gemma4 requires n >= 2");
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, skip_seed_kv_write.len());
    let m = tokens_per_session[0].len();
    assert!(m >= 1, "M must be >= 1");
    for tps in tokens_per_session.iter() {
        assert_eq!(tps.len(), m, "all sessions must have same M");
    }

    // Phase 2: when M==1 (the scheduler's per-round case — verify and AR both
    // run one token per round), delegate to the weight-amortized batched-N
    // decode forward (`batched_decode_n_sessions_gemma4`). That stacks the N
    // rows into ONE forward so the weight-bound stages (norms, Q/K/V/O proj,
    // dense MLP, MoE, LM head) load once across the N sessions instead of N
    // times. The per-session math is byte-identical to the M=1 per-session loop
    // (the per-session SDP is the same seq_q=1 decode path) — the
    // `gemma4_batched_decode_equiv` test (gemma4_verify_parity.rs) is the guard.
    if m == 1 {
        // M==1 (k==0): the single verify token IS the seed and MUST be written
        // (a plain decode). first-round skip never applies here — gemma4 spec_k
        // is >= 1 so the first verify always has M >= 2. Guard it.
        debug_assert!(
            skip_seed_kv_write.iter().all(|&s| !s),
            "M==1 verify cannot skip the seed K/V write (gemma4 spec_k >= 1 \
             guarantees first-round M >= 2)",
        );
        let tokens: Vec<u32> = tokens_per_session.iter().map(|t| t[0]).collect();
        return crate::model::forward::gemma4::batched_decode::batched_decode_n_sessions_gemma4(
            weights, &tokens, sessions, gpu_caches, gpu, eos_id, mask_eos_flags, want_hidden,
        );
    }

    // M > 1: the N×M flatten fused forward (#668). Each session contributes M
    // rows (M_total = N*M); the weight-bound stages load weights ONCE across
    // all N*M rows, and attention is a per-session `gemma4_attn_paged(seq_q=M)`
    // loop — the SAME path `verify_seq_gemma4` uses. So each session's result is
    // byte-identical to running it SOLO through `verify_seq_gemma4` (the
    // `gemma4_nxm_flatten_equiv` test in gemma4_verify_parity.rs is the guard).
    crate::model::forward::gemma4::batched_decode::batched_verify_n_m_gemma4(
        weights, tokens_per_session, sessions, gpu_caches, gpu,
        eos_id, mask_eos_flags, want_hidden, skip_seed_kv_write,
    )
}
