// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen MTP / speculative-decode verify phase.
//!
//! Issue #643. Extracted from forward/qwen/mod.rs. Hosts:
//!
//!   - `batched_verify_n_sessions_m_qwen` — N concurrent sessions ×
//!     M verify tokens fused into a single forward pass (Phase 4b).
//!   - `fast_batched_verify_qwen` — single-session M-token batched
//!     verify; the spec-decode counterpart to `decode_step_fast`.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use crate::model::weights::{ModelWeights, LayerType, LayerWeights};
use crate::model::scratch::ScratchBuffers;
use crate::model::forward_result::BatchedVerifyResult;
use crate::model::session_cache::GpuSessionCache;
use crate::model::gdn_pertok_pool::GdnPertokPool;
use crate::model::utils::{
    save_npy, embed_lookup_rot,
    quant_matvec_bf16in_kq_m,
    CASCADE_VERIFY_M, MAX_CHUNK_TOTAL,
    RowInvariantMultiM, DecodeOrderM,
};

#[allow(unused_imports)]
use super::layer_dispatch::*;
#[allow(unused_imports)]
use super::phase_state::*;
use crate::model::bf16_act;

// Per-tok rollback fallback path uses the single-token decode wrapper.
use super::decode::decode_step_fast;

/// C-BV: why the rotated verify took the sequential route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RotSeqReason {
    Env,
    Pool,
    F32State,
    DropKv,
}

/// C-BV: route of a Hadamard-rotated verify with M >= 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RotVerifyRoute {
    Batched,
    Seq(RotSeqReason),
}

impl RotVerifyRoute {
    fn labels(self) -> (&'static str, &'static str) {
        match self {
            RotVerifyRoute::Batched => ("batched", "default"),
            RotVerifyRoute::Seq(RotSeqReason::Env) => ("seq", "env"),
            RotVerifyRoute::Seq(RotSeqReason::Pool) => ("seq", "pool"),
            RotVerifyRoute::Seq(RotSeqReason::F32State) => ("seq", "f32_state"),
            RotVerifyRoute::Seq(RotSeqReason::DropKv) => ("seq", "dropkv"),
        }
    }

    fn bit(self) -> u8 {
        match self {
            RotVerifyRoute::Batched => 1,
            RotVerifyRoute::Seq(RotSeqReason::Env) => 2,
            RotVerifyRoute::Seq(RotSeqReason::Pool) => 4,
            RotVerifyRoute::Seq(RotSeqReason::F32State) => 8,
            RotVerifyRoute::Seq(RotSeqReason::DropKv) => 16,
        }
    }
}

/// C-BV selection (pure). `Batched` iff `!seq_env && pool_rows_ok && f32_state_ok && !dropkv`;
/// otherwise the first failing precondition in the order env, dropkv, pool, f32_state.
pub(crate) fn rot_verify_route(
    seq_env: bool,
    pool_rows_ok: bool,
    f32_state_ok: bool,
    dropkv: bool,
) -> RotVerifyRoute {
    if seq_env {
        RotVerifyRoute::Seq(RotSeqReason::Env)
    } else if dropkv {
        RotVerifyRoute::Seq(RotSeqReason::DropKv)
    } else if !pool_rows_ok {
        RotVerifyRoute::Seq(RotSeqReason::Pool)
    } else if !f32_state_ok {
        RotVerifyRoute::Seq(RotSeqReason::F32State)
    } else {
        RotVerifyRoute::Batched
    }
}

static ROT_VERIFY_ECHOED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static ROT_VERIFY_BATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROT_VERIFY_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// C-ECHO-RV: print the counts line (the driver takes the last one in the log).
pub fn rot_verify_dump_counts() {
    use std::sync::atomic::Ordering::Relaxed;
    crate::eprint_line(&format!(
        "[LAIATH] rotated verify counts batched={} seq={}",
        ROT_VERIFY_BATCHED.load(Relaxed),
        ROT_VERIFY_SEQ.load(Relaxed)
    ));
}

/// C-ECHO-RV: one route line per process per distinct (route, reason), plus the
/// per-call counters (counts line printed whenever a counter reaches a power of two).
fn rot_verify_note(route: RotVerifyRoute) {
    use std::sync::atomic::Ordering::Relaxed;
    let (r, why) = route.labels();
    if ROT_VERIFY_ECHOED.fetch_or(route.bit(), Relaxed) & route.bit() == 0 {
        crate::eprint_line(&format!("[LAIATH] rotated verify route={r} reason={why}"));
    }
    let counter = if route == RotVerifyRoute::Batched { &ROT_VERIFY_BATCHED } else { &ROT_VERIFY_SEQ };
    let now = counter.fetch_add(1, Relaxed) + 1;
    if now.is_power_of_two() {
        rot_verify_dump_counts();
    }
}

/// C-SEQ / C-RB: sequential (oracle) rotated verify. Loops `decode_step_fast`
/// over the tokens and stops after step t when the output mismatches the next
/// draft; later positions hold `u32::MAX` and an empty hidden. Needs no pool rows.
fn rot_verify_seq(
    weights: &ModelWeights,
    tokens: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
) -> Result<BatchedVerifyResult, anyhow::Error> {
    let m = tokens.len();
    gpu_cache.gdn_replay_armed = false;
    gpu_cache.seq_verify_executed = None;
    let mut next_tokens = vec![u32::MAX; m];
    let mut hiddens: Option<Vec<Vec<f32>>> = if want_hidden { Some(vec![Vec::new(); m]) } else { None };
    for t in 0..m {
        let r = decode_step_fast(
            weights, tokens[t], session, gpu, Some(&mut *gpu_cache),
            eos_id, mask_eos, want_hidden,
        )?;
        next_tokens[t] = r.next_token;
        if let Some(hs) = hiddens.as_mut() {
            hs[t] = r.hidden_state.ok_or_else(|| anyhow::anyhow!(
                "rotated verify seq route: decode_step_fast returned no hidden at step {t}"))?;
        }
        if t + 1 < m && r.next_token != tokens[t + 1] {
            gpu_cache.seq_verify_executed = Some(t);
            break;
        }
    }
    Ok(BatchedVerifyResult { next_tokens, hidden_states: hiddens })
}

#[cfg(feature = "sycl")]
fn ensure_inkling2_verify_shapes(a: usize, b: usize, c: usize, d: usize) -> Result<(), anyhow::Error> {
    if a != b || b != c || c != d {
        anyhow::bail!("inkling2_loop verify: per-session argument lengths differ ({a}, {b}, {c}, {d})");
    }
    Ok(())
}

/// Inkling-2 spec verify (S3 WP2, C-VERIFY): `tokens` (K+1 rows) from the committed `session.pos` through
/// `verify_rows_inkling2`; `next_tokens[i]` = full-vocabulary argmax of row `i` (EOS excluded when
/// `mask_eos`). No hidden states are returned (the draft reads the device taps instead). `session.pos`
/// advances by `tokens.len()`; rolling back a rejection is the caller's.
#[cfg(feature = "sycl")]
fn inkling2_verify_one(
    weights: &ModelWeights,
    tokens: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    eos_id: u32,
    mask_eos: bool,
) -> Result<BatchedVerifyResult, anyhow::Error> {
    let pos0 = session.pos;
    let mut logits = Vec::new();
    crate::model::arch::inkling2_loop::prefill::verify_rows_inkling2(weights, session, gpu, gpu_cache, pos0, tokens, &mut logits, None)?;
    Ok(inkling2_argmax_rows(&logits, tokens.len(), eos_id, mask_eos))
}

/// Full-vocabulary argmax of each of `n_rows` all-row logits rows (EOS excluded when `mask_eos`).
#[cfg(feature = "sycl")]
fn inkling2_argmax_rows(logits: &[f32], n_rows: usize, eos_id: u32, mask_eos: bool) -> BatchedVerifyResult {
    let rows = logits.len() / n_rows.max(1);
    let next_tokens = logits
        .chunks(rows.max(1))
        .map(|row| {
            let mut best = (0usize, f32::NEG_INFINITY);
            for (i, &v) in row.iter().enumerate() {
                if mask_eos && i as u32 == eos_id {
                    continue;
                }
                if v > best.1 {
                    best = (i, v);
                }
            }
            best.0 as u32
        })
        .collect();
    BatchedVerifyResult { next_tokens, hidden_states: None }
}

/// **N-session × M-token batched verify** — the MTP analogue of
/// `batched_decode_n_sessions`. Each of N concurrent MTP sessions
/// runs M verify tokens through ONE forward pass: weights load once
/// across N×M = M_total rows. Wired through the same multi-M /
/// batch_n_m kernel chain used by single-session verify, but
/// extended to fuse the session axis.
///
/// - GDN recurrence + conv1d mega-fuse: use the
///   `laiath_esimd_gated_delta_net_bf16_batch_n_m` /
///   `laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m` kernels
///   (Phase 4b additions, math-equiv verified bit-identical).
/// - Projections: M_total multi-M GEMV.
/// - FA SDP: per-session loop (each session has its own KV state +
///   pos), but Q/K/V projections are batched at M_total.
/// - LM head + argmax: M_total batched.
///
/// Per-session math is bit-identical to running each session through
/// `fast_batched_verify(tokens, session, gpu_cache, ...)` separately.
///
/// Pre-conditions:
/// - Unrotated arm: all sessions have the same M (== `tokens_per_session[i].len()`).
///   Rotated arm (`weights.hadamard`): ragged M_s allowed (`batched_verify_rot_n_m`).
/// - `bf16_hidden_valid` shadows allocated on every gpu_cache (kv_is_bf16=true).
/// - GDN per-token snapshot buffers are allocated unconditionally (independent
///   of `LAIATH_FAST_ROLLBACK`, which only selects solo's rollback COMMIT
///   strategy) — matches `fast_batched_verify_qwen`'s allocation so both
///   paths pick the same GDN carrier (#964).
#[cfg(feature = "sycl")]
pub fn batched_verify_n_sessions_m_qwen(
    weights: &ModelWeights,
    tokens_per_session: &[Vec<u32>],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    // ADR-018 Change B: `GdnPertokPool` slot each co-batched session holds
    // for the round (index-aligned with `tokens_per_session`/`sessions`/
    // `gpu_caches`). For MTP this is each session's persistent
    // `MtpSlotState::scratch_index` — NOT the session's position in this
    // co-batch — because the pool's slot assignment must be stable across
    // rounds while a session may enter/leave the co-batch. That "must be
    // stable across rounds" requirement is MTP's OWN convention, not a
    // property this function itself demands: this call only requires
    // within-call slot distinctness (see the assert immediately below).
    // DFlash2 instead passes co-batch POSITIONS (`0..n`, not persistent
    // per-session indices) because its GDN snapshot lifetime is
    // intra-round-only — written here, read once immediately after by
    // `rollback_gdn_to_committed`, same call, same in-order GPU queue,
    // never read across a round boundary — so position-based reuse is safe
    // (see `gdn_pertok_pool.rs`'s module doc and ADR-017 §9 Gate G3-c for
    // the empirical proof). Distinctness within this call is REQUIRED (the
    // bundle layout aliases pool rows by slot); callers must not pass
    // duplicate slots.
    pool: &mut GdnPertokPool,
    slots: &[usize],
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::dequant_q4_0 as dequant;

    // The batch's rows go into the first cache's verify-logits buffer.
    if let Some(gc) = gpu_caches.first_mut() {
        gc.verify_rows_m = None;
    }

    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        // S3 WP2 (C-VERIFY): no Qwen GDN pool involved; each session is one all-row chunk forward.
        ensure_inkling2_verify_shapes(tokens_per_session.len(), sessions.len(), gpu_caches.len(), mask_eos_flags.len())?;
        // S4 WP4 (C-VERIFY-N): one N-segment step; row i of segment s predicts `pos0_s + i + 1`.
        use crate::model::arch::inkling2_loop::prefill::{verify_rows_inkling2_n, Inkling2VerifySeg};
        let pos0s: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
        let mut logits: Vec<Vec<f32>> = vec![Vec::new(); sessions.len()];
        {
            let mut segs: Vec<Inkling2VerifySeg<'_>> = sessions
                .iter_mut()
                .zip(gpu_caches.iter_mut())
                .zip(logits.iter_mut())
                .enumerate()
                .map(|(i, ((s, gc), lo))| Inkling2VerifySeg {
                    session: &mut **s,
                    gc: &mut **gc,
                    pos0: pos0s[i],
                    tokens: &tokens_per_session[i],
                    logits_out: lo,
                    taps_out: None,
                })
                .collect();
            verify_rows_inkling2_n(weights, gpu, &mut segs)?;
        }
        let mut out = Vec::with_capacity(logits.len());
        for (i, lg) in logits.iter().enumerate() {
            out.push(inkling2_argmax_rows(lg, tokens_per_session[i].len(), eos_id, mask_eos_flags[i]));
        }
        return Ok(out);
    }
    if crate::model::arch_dispatch::is_llama(weights) {
        return Err(crate::model::forward::llama::llama_capability_error("batched_verify_n_sessions_m"));
    }
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        return Err(crate::model::forward::muse_glimmer::muse_glimmer_capability_error("batched_verify_n_sessions_m"));
    }
    // The 12-10 DA-1 / scope C7 [invariant] (no fused N x M rotated verify) is retired by task
    // 12-12 (C-ROTF): a Hadamard-rotated trunk verifies N sessions with ragged M in ONE rotated
    // forward (`batched_rot_n_m_qwen`); the equal-M precondition below is the unrotated arm's.
    if weights.hadamard.is_some() {
        return batched_verify_rot_n_m(
            weights, tokens_per_session, sessions, gpu_caches, gpu, pool, slots, eos_id,
            mask_eos_flags, want_hidden);
    }
    let n = tokens_per_session.len();
    // SDP_ARBITRARY_BATCH_DPAS_PLAN.md step 5 (N=1 entry): N=1 now routes
    // through the same batched-tail DPAS path (`if !cascade_active` below
    // calls `laiath_esimd_cascade_tail_phase1_nsess_lgrf` unconditionally
    // for all N, including 1) instead of the separate single-session
    // `fast_batched_verify_qwen`. Lowered from `n >= 2`.
    assert!(n >= 1, "batched_verify_n_sessions_m_qwen requires n >= 1");
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, slots.len());
    assert!(
        slots.iter().all(|&s| s < pool.slots()),
        "batched_verify_n_sessions_m_qwen: pool slot(s) out of bounds for pool sized {} slots, got {slots:?}",
        pool.slots()
    );
    {
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        assert!(
            sorted.windows(2).all(|w| w[0] != w[1]),
            "batched_verify_n_sessions_m_qwen: pool slots must be pairwise distinct, got {slots:?}"
        );
    }
    let m = tokens_per_session[0].len();
    assert!(m >= 1, "M must be >= 1");
    for tps in tokens_per_session.iter() {
        assert_eq!(tps.len(), m, "all sessions must have same M for now");
    }
    // SDP_ARBITRARY_BATCH_DPAS_PLAN.md step 2 / A1 investigation: this used
    // to hard-reject N*M>15 because `fa_forward_kv_only_batched` /
    // `fa_apply_gate_and_out_qwen` have a `m>=2 && m<=15` gate for their FAST
    // multi-M GEMV dispatch (`quant_matvec_bf16in_m` /
    // `quant_matvec_bf16in_kq_m`). Investigation of both helpers
    // (attention_qwen.rs) confirmed this is a pure SOFTWARE convenience cap,
    // NOT a hardware/buffer-size limit: outside that fast-path envelope (or
    // when its dtype/shape preconditions aren't met) both helpers already
    // fall back to an unconditional, uncapped per-token loop
    // (`for t in 0..m { quant_matvec_bf16in(...) }` for
    // `fa_forward_kv_only_batched`; a fully-batched
    // `quant_matvec_batched_soa_kq_bf16in`-style call with no m-cap for
    // `fa_apply_gate_and_out_qwen`'s seq_len<=64 branch, which verify's
    // m_total always is for realistic N). No genuine HW limit was found, so
    // the cap is removed here — larger N*M configurations simply miss the
    // fast multi-M GEMV path and use the slower-but-correct fallback loop
    // instead of erroring out.

    // Perf-visibility: batched N-session MTP verify forward (b=n, M=k+1 each).
    // Mirrors the single-session `fast_batched_verify_qwen` marker so the
    // unitrace device timeline can segment the 3-session round (verify phase).
    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("mtp_verify|b={n}|m={m}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpVerify);

    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let m_total = n * m;
    let total_act = m_total * hidden_size;
    let eps = 1e-6_f32;

    // Use the FIRST session's gpu_cache as the "scratch host" — like
    // batched_decode_n_sessions. We need `multi_scratch` sized for
    // M_total rows so projections / norms can run in one shot.
    // #819 parity (N-session): the batched verify GDN recurrence carries the
    // recurrent [128,128] state f32 (matching AR) when the f32 per-token
    // snapshot is active on the (now single, driver-owned) pool.
    //
    // ADR-018 Change B: `GdnPertokPool` is ONE pool shared by every
    // co-batched session (sized `slots * m_cap` rows per GDN layer), so
    // there is exactly one carrier decision for the whole batch by
    // construction — the pre-Change-B "per-session carrier must agree"
    // cross-check (#964) is now structurally impossible to violate and has
    // been removed. `pool.ensure_cap` reads its per-layer sizes from
    // `gpu_caches[0]`'s `gdn_states`/`gdn_conv_states` (invariant across
    // sessions for a given loaded model).
    let gdn_cfg_pertok = weights.config.gdn();
    pool.ensure_cap(
        gpu, &gpu_caches[0].gdn_states, &gpu_caches[0].gdn_conv_states,
        m, gdn_cfg_pertok.s_k, gdn_cfg_pertok.s_v,
    )?;
    let n_gdn = gpu_caches[0].gdn_states_bf16.len();
    let gdn_f32state_active = pool.use_f32_state(n_gdn);
    // FIX7 2a-c1b: a batched AR round leaves the bf16 recurrent shadow stale
    // (f32 canonical); the bf16-carrier verify reads it, so re-derive first.
    if !gdn_f32state_active {
        for gc in gpu_caches.iter_mut() {
            gc.resync_gdn_bf16_shadow();
        }
    }
    // ADR-018 Change A: `gdn_states_pertok_bf16` is only allocated when the
    // f32-carrier verify is unavailable. `laiath_esimd_gated_delta_net_bf16_batch_n_m_verify`
    // (the bf16-carrier kernel) WRITES through its `state_per_tok_ptrs` block
    // unconditionally (`bf16_gdn_kernels.cpp:2371`, write at `:2497`), so it must
    // never be dispatched with the null placeholders block 3 carries when the
    // buffers are absent.
    let bf16_pertok_present = pool.bf16_state_present(n_gdn);
    if !gdn_f32state_active && !bf16_pertok_present {
        return Err(anyhow::anyhow!(
            "batched_verify_n_m: bf16-carrier GDN verify selected but the bf16 per-token \
             state snapshots are absent — `GdnPertokPool::ensure_cap` must allocate them \
             whenever the f32 carrier is unavailable (ADR-018 Change A)"
        ));
    }

    // S3 KD: N-session paged K+V write descriptors appended to the same bundle
    // (one H2D per verify call): per FA layer [k_pool n | v_pool n | bt n], then
    // [pos n | n_blocks n]. Eligible when every session is paged with a bf16
    // fa_backing and device block tables; otherwise the per-session KV write
    // loop below runs (kvw_n_fa = 0).
    let kvw_n_fa = {
        let all_ok = (0..n).all(|i| {
            let gc = &*gpu_caches[i];
            gc.page_size > 0 && gc.fa_backing.is_some() && gc.fa_block_tables_dev.is_some()
        });
        if all_ok {
            let nf = gpu_caches[0].fa_block_tables_dev.as_ref().map(|v| v.len()).unwrap_or(0);
            if (0..n).all(|i| gpu_caches[i].fa_block_tables_dev.as_ref().map(|v| v.len()) == Some(nf)) { nf } else { 0 }
        } else { 0 }
    };
    let kvw_len = if kvw_n_fa > 0 { 3 * kvw_n_fa * n + 2 * n } else { 0 };
    let primary = &mut *gpu_caches[0];
    if primary.multi_seq_len < m_total
        || primary.multi_scratch.as_ref().map_or(false, |sc| sc.cascade_part_regions < n)
        // C-VOSDP 4 / DA-29: a reused scratch (e.g. decode-built, n-entry arrays) that cannot hold
        // the n*m pseudo-sessions of the fused verify SDP is reallocated, never capped.
        || (crate::model::utils::row_invariant_multi_m()
            && crate::model::utils::batched_decode_order_enabled()
            && primary.multi_scratch.as_ref().map_or(false, |sc| {
                crate::model::layers::attention::scratch_vosdp_capacity(
                    sc, m_total, 64 * weights.n_heads, weights.head_dim).is_err()
            }))
    {
        primary.multi_scratch = Some(ScratchBuffers::alloc_soa_verify(gpu, m_total, n, weights)?);
        primary.multi_seq_len = m_total;
    }
    if primary.verify_batch_cap < m_total {
        let hb = gpu.alloc::<f32>(m_total * hidden_size)?;
        let lb = gpu.alloc::<f32>(m_total * vocab_size)?;
        crate::memtrace_alloc!(scope = "session_scratch.verify_hidden_batch", bytes = hb.size_bytes(), device = "gpu");
        crate::memtrace_alloc!(scope = "session_scratch.verify_logits_batch", bytes = lb.size_bytes(), device = "gpu");
        primary.verify_hidden_batch = Some(hb);
        primary.verify_logits_batch = Some(lb);
        primary.verify_batch_cap = m_total;
    }
    if primary.multi_argmax_cap < m_total {
        primary.multi_argmax_dev = Some(gpu.alloc::<i32>(m_total)?);
        primary.multi_argmax_cap = m_total;
    }
    // Perf (I4): GDN seq_q[n] + cumsum[n+1] — contents depend only on (n, m),
    // constant in steady state. Cache on `primary`; rebuild (alloc + 2 blocking
    // copy_from_host) only when (n, m) changes. Was a per-round fresh alloc +
    // 2 H2D = a per-round sync stall.
    if primary.verify_seq_cumsum_nm != Some((n, m)) {
        let seq_q_host: Vec<i32> = vec![m as i32; n];
        let mut cumsum_host: Vec<i32> = Vec::with_capacity(n + 1);
        cumsum_host.push(0);
        for i in 0..n {
            cumsum_host.push(cumsum_host[i] + m as i32);
        }
        let sq = gpu.alloc::<i32>(n)?;
        let cs = gpu.alloc::<i32>(n + 1)?;
        sq.copy_from_host(&seq_q_host)?;
        cs.copy_from_host(&cumsum_host)?;
        primary.verify_seq_q_dev = Some(sq);
        primary.verify_cumsum_dev = Some(cs);
        primary.verify_seq_cumsum_nm = Some((n, m));
    }
    // Raw ptrs captured while `primary` is borrowed; used in the per-session
    // SDP loop below (after `primary` is dropped). The buffers are owned by
    // gpu_caches[0] for the call's lifetime — stable.
    let seq_q_dev_ptr = primary.verify_seq_q_dev.as_ref().unwrap().as_ptr();
    let cumsum_dev_ptr = primary.verify_cumsum_dev.as_ref().unwrap().as_ptr();
    // Bundled GDN ptr-array buffer (5 * n_gdn * n entries, single H2D).
    // Layout: [state | conv | conv_new | state_per_tok | conv_state_per_tok].
    // The pertok blocks feed `_batch_n_m_verify` so MTP rejection rollback
    // can D→D memcpy each session's GDN/conv state to any committed token.
    // Without these snapshots the dispatcher's rollback path errors out
    // and `to_complete.push(req_id)` truncates the session early.
    debug_assert_eq!(n_gdn, primary.gdn_states_bf16.len());
    let cap_needed = n_gdn * n;
    // Two extra ptr-array blocks hold the f32 state and f32 per-token pointers
    // ([state_f32 | state_per_tok_f32]) appended to the bundle when the
    // f32-carrier verify path is active (gdn_f32state_active, computed above).
    let gdn_bundle_cap = if gdn_f32state_active { 7 * cap_needed } else { 5 * cap_needed };
    let bundle_cap = gdn_bundle_cap + kvw_len;
    if primary.gdn_ptr_arr_cap < cap_needed
        || primary.gdn_ptr_arr_state.as_ref().map(|b| b.len()).unwrap_or(0) < bundle_cap
    {
        primary.gdn_ptr_arr_state = Some(gpu.alloc::<u64>(bundle_cap)?);
        primary.gdn_ptr_arr_conv = Some(gpu.alloc::<u64>(1)?);
        primary.gdn_ptr_arr_conv_new = Some(gpu.alloc::<u64>(1)?);
        primary.gdn_ptr_arr_cap = cap_needed;
    }
    // (Per-session pertok buffers for the `_batch_n_m_verify` kernels were
    // allocated up-front, before the carrier decision — see the #964 note above.)
    let logits_batch_ptr = primary.verify_logits_batch.as_ref()
        .expect("verify_logits_batch").as_mut_ptr();
    let argmax_dev_ptr = primary.multi_argmax_dev.as_ref()
        .expect("multi_argmax_dev").as_mut_ptr();
    let verify_hidden_batch_ptr = primary.verify_hidden_batch.as_ref()
        .expect("verify_hidden_batch").as_mut_ptr();

    // Invalidate caps before take; restore on success path.
    let multi_seq_len_saved = primary.multi_seq_len;
    primary.multi_seq_len = 0;
    primary.gdn_ptr_arr_cap = 0;
    let mut buf = primary.multi_scratch.take()
        .expect("multi_scratch");
    let gdn_ptr_state = primary.gdn_ptr_arr_state.take()
        .expect("gdn_ptr_arr_state");
    let gdn_ptr_conv = primary.gdn_ptr_arr_conv.take()
        .expect("gdn_ptr_arr_conv");
    let gdn_ptr_conv_new = primary.gdn_ptr_arr_conv_new.take()
        .expect("gdn_ptr_arr_conv_new");

    // GDN seq_q + cumsum: cached on `primary` (built above, only on (n,m)
    // change); raw ptrs captured as seq_q_dev_ptr / cumsum_dev_ptr.

    // Build flat ptr-array bundle. Layout
    //   [state | conv | conv_new | state_per_tok | conv_state_per_tok],
    // each block [il, sess].
    {
        let mut bundle: Vec<u64> = Vec::with_capacity(bundle_cap);
        for gdn_idx in 0..n_gdn {
            for gc in gpu_caches.iter() {
                if gc.gdn_states_bf16.is_empty() || gc.gdn_conv_states_bf16.is_empty() {
                    return Err(anyhow::anyhow!(
                        "batched_verify_n_m: bf16 GDN state shadows missing"));
                }
                bundle.push(gc.gdn_states_bf16[gdn_idx].as_mut_ptr() as u64);
            }
        }
        for gdn_idx in 0..n_gdn {
            for gc in gpu_caches.iter() {
                bundle.push(gc.gdn_conv_states_bf16[gdn_idx].as_ptr() as u64);
            }
        }
        for gdn_idx in 0..n_gdn {
            for gc in gpu_caches.iter() {
                bundle.push(gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr() as u64);
            }
        }
        // ADR-018 Change A: the bf16 per-token state snapshot is only
        // allocated when the f32-carrier verify is unavailable (see
        // `GdnPertokPool::ensure_cap`), so this block may be null
        // placeholders. Invariant that makes that safe: block 3 is
        // consumed ONLY by
        // `laiath_esimd_gated_delta_net_bf16_batch_n_m_verify`, which writes
        // through it unconditionally — and that kernel is now unreachable
        // unless `bf16_pertok_present` (guarded above for the
        // `!gdn_f32state_active` dispatch, and at the `rc_f32 == -1`
        // exception-fallback below). The `_f32state` twin takes no bf16
        // state-per-tok parameter at all (`bf16_gdn_kernels.cpp:2558-2576`).
        //
        // ADR-018 Change B: pointers now come from the driver-owned pool at
        // this session's assigned `slots[idx]`, not a per-session buffer.
        for gdn_idx in 0..n_gdn {
            for &slot in slots.iter() {
                let ptr = if bf16_pertok_present {
                    pool.state_bf16_mut_ptr(gdn_idx, slot) as u64
                } else {
                    0
                };
                bundle.push(ptr);
            }
        }
        for gdn_idx in 0..n_gdn {
            for &slot in slots.iter() {
                bundle.push(pool.conv_bf16_mut_ptr(gdn_idx, slot) as u64);
            }
        }
        // #819 parity blocks (only when f32-carrier verify is active):
        //   block 5 = f32 recurrent state (gc.gdn_states, f32 authoritative)
        //   block 6 = f32 per-token snapshots (pool, slot-offset)
        if gdn_f32state_active {
            for gdn_idx in 0..n_gdn {
                for gc in gpu_caches.iter() {
                    bundle.push(gc.gdn_states[gdn_idx].as_mut_ptr() as u64);
                }
            }
            for gdn_idx in 0..n_gdn {
                for &slot in slots.iter() {
                    bundle.push(pool.state_f32_mut_ptr(gdn_idx, slot) as u64);
                }
            }
        }
        debug_assert_eq!(bundle.len(), gdn_bundle_cap);
        if kvw_n_fa > 0 {
            for fa in 0..kvw_n_fa {
                for gc in gpu_caches.iter() {
                    bundle.push(gc.fa_backing.as_ref().unwrap().k_mut_ptr(fa) as u64);
                }
                for gc in gpu_caches.iter() {
                    bundle.push(gc.fa_backing.as_ref().unwrap().v_mut_ptr(fa) as u64);
                }
                for gc in gpu_caches.iter() {
                    bundle.push(gc.fa_block_tables_dev.as_ref().unwrap()[fa].as_ptr() as u64);
                }
            }
            for s in sessions.iter() {
                bundle.push(s.pos as u64);
            }
            // Real table capacity (includes the C-PADW headroom page).
            for gc in gpu_caches.iter() {
                bundle.push(gc.block_table_cap() as u64);
            }
        }
        debug_assert_eq!(bundle.len(), bundle_cap);
        gdn_ptr_state.copy_from_host(&bundle)?;
    }

    // Per-position position IDs: row i*m+j has session i's pos+j. M-RoPE
    // (Phase 3, image-support epic): verify/speculative-decode never
    // introduces new image tokens, so all 3 axes are identical — each
    // uses `session.pos + session.mrope_position_delta + j` (mirrors
    // transformers' decode-time `position_ids = cache_position +
    // rope_deltas`). When no image was ever prefilled,
    // `mrope_position_delta == 0` so this is exactly `pos+j`,
    // bit-identical to today (regression guard). `buf.positions` is
    // row-major by axis (3 * m_total i32s); RoPE kernels read all 3 axes
    // via `mrope_axis_of_slot`, which degenerates to plain 1D RoPE when all
    // 3 slots are equal (as they are here).
    let mut flat_pos: Vec<i32> = Vec::with_capacity(m_total);
    for i in 0..n {
        let base = sessions[i].pos as i64 + sessions[i].mrope_position_delta;
        for j in 0..(m as i64) {
            flat_pos.push((base + j) as i32);
        }
    }
    let pos_ids: Vec<i32> = [flat_pos.clone(), flat_pos.clone(), flat_pos].concat();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embed: flatten tokens row-major [session, token].
    let mut flat_tokens: Vec<u32> = Vec::with_capacity(m_total);
    for i in 0..n {
        flat_tokens.extend_from_slice(&tokens_per_session[i]);
    }
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, &flat_tokens, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), total_act);
    buf.hidden.copy_from_host(&hidden_host)?;

    let bf16_hidden_valid = std::cell::Cell::new(false);
    let mut skip_next_attn_norm = false;
    let fold_n = weights.layers.len();
    // Alias-to-`layers[il % fold_n]` ONLY under the LAIATH_DEBUG_FOLD_LAYERS
    // perf hack (`weights.fold_mode`). A partial cache (offload mode) also
    // has `fold_n < n_layers` but must fall through to on-demand
    // `load_layer`, not alias — aliasing an FA layer onto a cached GDN
    // layer panics in `gdn_state`. See ModelWeights::fold_mode.
    let fold_active = weights.fold_mode && fold_n > 0;

    let gdn_cfg = weights.config.gdn();
    let n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let s_k = gdn_cfg.s_k;
    let s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let kv_stride = n_kv * head_dim;
    let fa_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let gdn_scale = 1.0_f32 / (s_k as f32).sqrt();

    // Cross-layer predictive-prefetch worker (mirrors decode_step_fast's
    // per-call construction). `moe_forward_streaming_qwen` is called below
    // with `is_streaming_step=true`, so this now actively fires once per
    // layer per verify step (t==0 proxy over verify's seq_len = m_total > 1,
    // since m_total==1 callers go through decode_step_fast elsewhere).
    // Gated on SSD offload being on at all (not on predict-prefetch), so the
    // evict thread keeps free_list topped up even with predict-prefetch off —
    // see decode.rs's identical call site for the full rationale.
    let mut ssd_prefetch: Option<crate::model::layers::moe_qwen::SsdPrefetchState> =
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            let pf = crate::model::layers::moe_qwen::SsdPrefetchState::new();
            // Token-boundary evict trigger (P3): see decode.rs's identical
            // call site.
            if crate::model::expert_ssd_store::ssd_pool_evict_thread_enabled() {
                pf.try_evict(weights as *const ModelWeights as usize);
            }
            Some(pf)
        } else {
            None
        };

    // The underlying SOA `*_bf16in_m` / `*_bf16io_m` kernels (all dtypes,
    // including Q4_0's `quant_matvec_bf16_m`) still hard-cap at m<=15 to keep
    // the inner unroll bounded; the Q8_0/Q6_K DPAS-fp16 kernels now accept m
    // up to 32 in one dispatch (esimd_dpas_ggemv_q8_0_m_lgrf.cpp /
    // esimd_dpas_ggemv_q6_k_m_lgrf.cpp, M_SUBS=2 sub-tile). `quant_matvec_
    // bf16in_kq_m` / `quant_matvec_bf16io_kq_m` (K-quants + Q8_0) and
    // `quant_matvec_bf16in_m` / `quant_matvec_bf16_m` (Q4_0) all now
    // internally split any m>15 into <=15-row sub-calls when the wide DPAS
    // path isn't eligible (Q4_0/Q4_K/Q5_K, or out-of-gate Q8_0/Q6_K), so
    // raising this cap to 32 is safe for every dtype and lets N=6 batched-
    // verify (m_total = n*m, e.g. n=6,m=3 -> 18) dispatch as one chunk
    // instead of splitting into a [15,3] pair whose 3-remainder drops below
    // the m>=6 DPAS threshold and falls back to slow scalar SOA.
    const MAX_M_PER_DISPATCH: usize = 32;
    // S3 KD: the K-quant multi-M GEMVs (and the f32-weight alpha/beta GEMV,
    // which takes any m) run the whole m_total in ONE launch inside a
    // RowInvariantMultiM scope (cap ROW_INVARIANT_MAX_M), so the launch count
    // per layer does not grow with the co-batch width. Q4_0 / Q4_K-ab call
    // sites keep MAX_M_PER_DISPATCH (their kernels cap at 32).
    let max_m_kq: usize = crate::model::utils::multi_m_dispatch_cap();

    for il in 0..weights.n_layers {
        // Same "offloaded beyond resident range" concept decode.rs uses
        // (weights.layers only holds resident layers): SSD-enabled always
        // streams; legacy expert-offload (no SSD) also streams once past
        // the resident range, mirroring decode.rs:259-262.
        let eo_enabled = weights.decode_expert_offload_enabled();
        let expert_offload = eo_enabled && il >= weights.layers.len();
        let moe_streaming = expert_offload
            || crate::model::expert_ssd_store::moe_ssd_enabled();
        // The `None` initializer is only ever overwritten (never read) on the
        // offload branch below, but the binding must live here (not just in
        // that branch) so `layer`'s borrow from `Some(map)` is valid across
        // the whole if/else — an unavoidable false-positive dead-store.
        #[allow(unused_assignments)]
        let mut resident_guard: Option<std::sync::MutexGuard<'_, std::collections::HashMap<usize, LayerWeights>>> = None;
        let owned_layer;
        let layer: &LayerWeights = if fold_active {
            &weights.layers[il % fold_n]
        } else if il < weights.layers.len() {
            &weights.layers[il]
        } else if moe_streaming {
            // Build-once resident, expert-skipped layer (decode.rs:269-283):
            // only the non-expert weights are uploaded/SOA-converted; routed
            // experts are served by the ExpertCache / HostSoaPool instead of
            // reloading the full 256-expert SOA plane every call.
            {
                let mut map = weights.decode_resident_layers.lock().unwrap();
                if !map.contains_key(&il) {
                    gpu.sync();
                    let l = weights.build_decode_resident_layer(il, gpu)?;
                    map.insert(il, l);
                }
                resident_guard = Some(map);
            }
            resident_guard.as_ref().unwrap().get(&il).unwrap()
        } else {
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        // 1. attn_norm at M_total rows.
        let rc = if skip_next_attn_norm {
            skip_next_attn_norm = false;
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);
            0
        } else if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
                unsafe {
                    elementwise::laiath_esimd_rms_norm_bf16(
                        h_bf.as_ptr(), layer.attn_norm.as_ptr(), s_bf.as_mut_ptr(),
                        m_total as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                        m_total as i32, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    m_total as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, total_act);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: attn_norm failed at layer {il}")); }
        if !bf16_hidden_valid.get() {
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);
        }

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                let gdn_ref = layer.gdn.as_ref().unwrap();
                let gdn_idx = gpu_caches[0].sub_idx(il);
                let layer_off = gdn_idx * n;


                let scratch_bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                let qkv_bf16_ptr = buf.qkv_bf16.as_ref().unwrap().as_mut_ptr();
                let gate_bf16_ptr = buf.gate_bf16.as_ref().unwrap().as_mut_ptr();
                let alpha_bf16_ptr = buf.alpha_bf16.as_ref().unwrap().as_mut_ptr();
                let beta_bf16_ptr = buf.beta_bf16.as_ref().unwrap().as_mut_ptr();
                let q_expanded_bf16_ptr = buf.q_expanded_bf16.as_ref().unwrap().as_mut_ptr();
                let k_expanded_bf16_ptr = buf.k_expanded_bf16.as_ref().unwrap().as_mut_ptr();
                let gdn_out_bf16_ptr = buf.gdn_out_bf16.as_ref().unwrap().as_mut_ptr();
                let gdn_out_bf16_cptr = buf.gdn_out_bf16.as_ref().unwrap().as_ptr();
                let norm_buf_bf16_ptr = buf.norm_buf_bf16.as_ref().unwrap().as_mut_ptr();
                let attn_out_bf16_ptr = buf.attn_out_bf16.as_ref().unwrap().as_mut_ptr();

                // 2a. GDN QKV projection at M_total. K-quant: route through
                // bf16-in/f32-out + explicit sync_to_bf16 to match solo
                // `gdn_forward_batched_decode` rounding (gdn.rs:974-985).
                // bf16-in/bf16-out multi-M accumulates differently and costs
                // ~9pp MTP accept on Q4_K_M. Chunk on m to stay within the
                // 15-row kernel limit.
                let qkv_kq_ok = gdn_ref.attn_qkv_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.attn_qkv_dtype, &gdn_ref.attn_qkv_kq_soa);
                if qkv_kq_ok {
                    let qkv_f32_ptr = buf.qkv.as_mut_ptr();
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(max_m_kq);
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16in_kq_m(
                                gdn_ref.attn_qkv_dtype, &gdn_ref.attn_qkv_kq_soa,
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                qkv_f32_ptr.add(row_off * qkv_dim),
                                qkv_dim as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN QKV proj failed")); }
                        row_off += chunk;
                    }
                    bf16_act::sync_to_bf16(&buf.qkv, &buf.qkv_bf16, m_total * qkv_dim);
                } else if gdn_ref.attn_qkv_dtype == 2 && gdn_ref.attn_qkv_soa.is_some() {
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16_m(
                                gdn_ref.attn_qkv_dtype, gdn_ref.attn_qkv.as_ptr(), &gdn_ref.attn_qkv_soa,
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                qkv_bf16_ptr.add(row_off * qkv_dim),
                                qkv_dim as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN QKV proj (Q4_0) failed")); }
                        row_off += chunk;
                    }
                } else {
                    return Err(anyhow::anyhow!("batched_verify_n_m: GDN QKV dtype unsupported"));
                }

                // Gate proj at M_total (chunked). K-quant: bf16-in/f32-out
                // + sync_to_bf16 for solo-path rounding parity.
                let gate_kq_ok = gdn_ref.attn_gate_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.attn_gate_dtype, &gdn_ref.attn_gate_kq_soa);
                if gate_kq_ok {
                    let gate_f32_ptr = buf.gate.as_mut_ptr();
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(max_m_kq);
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16in_kq_m(
                                gdn_ref.attn_gate_dtype, &gdn_ref.attn_gate_kq_soa,
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                gate_f32_ptr.add(row_off * v_dim),
                                v_dim as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN gate proj failed")); }
                        row_off += chunk;
                    }
                    bf16_act::sync_to_bf16(&buf.gate, &buf.gate_bf16, m_total * v_dim);
                } else if gdn_ref.attn_gate_dtype == 2 && gdn_ref.attn_gate_soa.is_some() {
                    let (gs, gq) = gdn_ref.attn_gate_soa.as_ref().unwrap();
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                        let rc = unsafe {
                            dequant::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
                                gs.as_ptr(), gq.as_ptr(),
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                gate_bf16_ptr.add(row_off * v_dim),
                                v_dim as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN gate proj (Q4_0) failed")); }
                        row_off += chunk;
                    }
                } else {
                    return Err(anyhow::anyhow!("batched_verify_n_m: GDN gate dtype unsupported"));
                }

                // Alpha + Beta projections at M_total (chunked).
                if gdn_ref.ssm_alpha_dtype == 0 && gdn_ref.ssm_beta_dtype == 0 {
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(max_m_kq);
                        let rc = unsafe {
                            elementwise::laiath_matvec_f32w_bf16io_m_ab_fused1(
                                gdn_ref.ssm_alpha.as_ptr() as *const f32,
                                gdn_ref.ssm_beta.as_ptr() as *const f32,
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                alpha_bf16_ptr.add(row_off * n_v_heads),
                                beta_bf16_ptr.add(row_off * n_v_heads),
                                n_v_heads as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN alpha+beta fused failed")); }
                        row_off += chunk;
                    }
                } else if {
                    let fused_ab_enabled = std::env::var("LAIATH_GDN_AB_FUSED").ok().as_deref() != Some("0");
                    fused_ab_enabled
                        && matches!(&gdn_ref.ssm_alpha_kq_soa, Some(crate::model::weights::KQuantSoa::Q4K { .. }))
                        && matches!(&gdn_ref.ssm_beta_kq_soa, Some(crate::model::weights::KQuantSoa::Q4K { .. }))
                } {
                    // Fused Q4_K α+β projection: single kernel launch computes
                    // both alpha and beta in one dispatch (K_SPLIT=8), replacing
                    // the two separate quant_matvec_bf16in_kq_m calls below.
                    use crate::model::weights::KQuantSoa;
                    let (Some(KQuantSoa::Q4K { d: a_d, dmin: a_dmin, scales: a_scales, qs: a_qs }),
                         Some(KQuantSoa::Q4K { d: b_d, dmin: b_dmin, scales: b_scales, qs: b_qs })) =
                        (&gdn_ref.ssm_alpha_kq_soa, &gdn_ref.ssm_beta_kq_soa) else { unreachable!() };
                    let alpha_f32_ptr = buf.alpha.as_mut_ptr();
                    let beta_f32_ptr = buf.beta.as_mut_ptr();
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                        let rc = unsafe {
                            laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16in_m(
                                a_d.as_ptr(), a_dmin.as_ptr(), a_scales.as_ptr(), a_qs.as_ptr(),
                                b_d.as_ptr(), b_dmin.as_ptr(), b_scales.as_ptr(), b_qs.as_ptr(),
                                scratch_bf16_ptr.add(row_off * hidden_size),
                                alpha_f32_ptr.add(row_off * n_v_heads),
                                beta_f32_ptr.add(row_off * n_v_heads),
                                n_v_heads as i32, hidden_size as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN alpha+beta fused (Q4_K) failed")); }
                        row_off += chunk;
                    }
                    bf16_act::sync_to_bf16(&buf.alpha, &buf.alpha_bf16, m_total * n_v_heads);
                    bf16_act::sync_to_bf16(&buf.beta, &buf.beta_bf16, m_total * n_v_heads);
                } else {
                    // Alpha proj (chunked). K-quant (pruned-v2 Q4_K α/β):
                    // bf16-in/f32-out + sync_to_bf16 for solo-path rounding
                    // parity (mirrors the gate proj above). Q4_0: direct
                    // bf16-out via the Q4_0-only quant_matvec_bf16_m.
                    let alpha_kq_ok = gdn_ref.ssm_alpha_kq_soa.is_some()
                        && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_alpha_dtype, &gdn_ref.ssm_alpha_kq_soa);
                    if alpha_kq_ok {
                        let alpha_f32_ptr = buf.alpha.as_mut_ptr();
                        let mut row_off = 0usize;
                        while row_off < m_total {
                            let chunk = (m_total - row_off).min(max_m_kq);
                            let rc = unsafe {
                                crate::model::utils::quant_matvec_bf16in_kq_m(
                                    gdn_ref.ssm_alpha_dtype, &gdn_ref.ssm_alpha_kq_soa,
                                    scratch_bf16_ptr.add(row_off * hidden_size),
                                    alpha_f32_ptr.add(row_off * n_v_heads),
                                    n_v_heads as i32, hidden_size as i32, chunk as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN alpha proj failed")); }
                            row_off += chunk;
                        }
                        bf16_act::sync_to_bf16(&buf.alpha, &buf.alpha_bf16, m_total * n_v_heads);
                    } else {
                        let mut row_off = 0usize;
                        while row_off < m_total {
                            let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                            let rc = unsafe {
                                crate::model::utils::quant_matvec_bf16_m(
                                    gdn_ref.ssm_alpha_dtype, gdn_ref.ssm_alpha.as_ptr(), &gdn_ref.ssm_alpha_soa,
                                    scratch_bf16_ptr.add(row_off * hidden_size),
                                    alpha_bf16_ptr.add(row_off * n_v_heads),
                                    n_v_heads as i32, hidden_size as i32, chunk as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN alpha proj failed")); }
                            row_off += chunk;
                        }
                    }

                    // Beta proj (chunked), same dispatch policy as alpha.
                    let beta_kq_ok = gdn_ref.ssm_beta_kq_soa.is_some()
                        && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_beta_dtype, &gdn_ref.ssm_beta_kq_soa);
                    if beta_kq_ok {
                        let beta_f32_ptr = buf.beta.as_mut_ptr();
                        let mut row_off = 0usize;
                        while row_off < m_total {
                            let chunk = (m_total - row_off).min(max_m_kq);
                            let rc = unsafe {
                                crate::model::utils::quant_matvec_bf16in_kq_m(
                                    gdn_ref.ssm_beta_dtype, &gdn_ref.ssm_beta_kq_soa,
                                    scratch_bf16_ptr.add(row_off * hidden_size),
                                    beta_f32_ptr.add(row_off * n_v_heads),
                                    n_v_heads as i32, hidden_size as i32, chunk as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN beta proj failed")); }
                            row_off += chunk;
                        }
                        bf16_act::sync_to_bf16(&buf.beta, &buf.beta_bf16, m_total * n_v_heads);
                    } else {
                        let mut row_off = 0usize;
                        while row_off < m_total {
                            let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                            let rc = unsafe {
                                crate::model::utils::quant_matvec_bf16_m(
                                    gdn_ref.ssm_beta_dtype, gdn_ref.ssm_beta.as_ptr(), &gdn_ref.ssm_beta_soa,
                                    scratch_bf16_ptr.add(row_off * hidden_size),
                                    beta_bf16_ptr.add(row_off * n_v_heads),
                                    n_v_heads as i32, hidden_size as i32, chunk as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN beta proj failed")); }
                            row_off += chunk;
                        }
                    }
                }

                // 2b. BATCH-N + multi-M conv1d_silu mega-fuse (VERIFY variant).
                // Inputs: qkv [M_total, qkv_dim] bf16, alpha [M_total, n_v_heads] bf16,
                //         beta [M_total, n_v_heads] bf16, gate not used here.
                // Outputs: q_expanded [M_total, n_qk_heads, s_k] bf16,
                //          k_expanded [M_total, n_qk_heads, s_k] bf16,
                //          v / gdn_out [M_total, n_v_heads, s_v] bf16,
                //          conv_state_per_tok per session (for MTP rollback).
                // Per-session conv state via state_ptrs[N] (slice of bundled buffer).
                let conv_layer_ptr = unsafe {
                    gdn_ptr_state.as_ptr().add(cap_needed + layer_off)
                } as *const *const u16;
                let conv_new_layer_ptr = unsafe {
                    gdn_ptr_state.as_ptr().add(2 * cap_needed + layer_off)
                } as *const *mut u16;
                let state_layer_ptr = unsafe {
                    gdn_ptr_state.as_ptr().add(layer_off)
                } as *const *mut u16;
                let state_per_tok_layer_ptr = unsafe {
                    gdn_ptr_state.as_ptr().add(3 * cap_needed + layer_off)
                } as *const *mut u16;
                let conv_state_per_tok_layer_ptr = unsafe {
                    gdn_ptr_state.as_ptr().add(4 * cap_needed + layer_off)
                } as *const *mut u16;

                let rc = unsafe {
                    elementwise::laiath_conv1d_silu_split_gate_sigmoid_bf16_batch_n_m_verify(
                        conv_layer_ptr,
                        qkv_bf16_ptr,
                        gdn_ref.ssm_conv1d.as_ptr(),
                        conv_new_layer_ptr,
                        conv_state_per_tok_layer_ptr,
                        q_expanded_bf16_ptr, k_expanded_bf16_ptr, gdn_out_bf16_ptr,
                        alpha_bf16_ptr, gdn_ref.ssm_a.as_ptr(), gdn_ref.ssm_dt_bias.as_ptr(),
                        alpha_bf16_ptr,
                        beta_bf16_ptr, beta_bf16_ptr,
                        seq_q_dev_ptr, cumsum_dev_ptr,
                        n_qk_heads as i32, n_v_heads as i32, s_k as i32, n as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: conv1d_silu mega-fuse failed (rc={rc})")); }

                // 2c. BATCH-N + multi-M GDN recurrence (VERIFY variant).
                // #819 parity: prefer the f32-carrier kernel (recurrent state +
                // per-token snapshots f32, matching AR). state_f32_layer_ptr and
                // state_per_tok_f32_layer_ptr point at bundle blocks 5 and 6.
                // Falls back to the bf16-carrier kernel on rc == -1 or when the
                // f32 pointer bundle is absent.
                let rc = if gdn_f32state_active {
                    let state_f32_layer_ptr = unsafe {
                        gdn_ptr_state.as_ptr().add(5 * cap_needed + layer_off)
                    } as *const *mut f32;
                    let state_per_tok_f32_layer_ptr = unsafe {
                        gdn_ptr_state.as_ptr().add(6 * cap_needed + layer_off)
                    } as *const *mut f32;
                    let rc_f32 = unsafe {
                        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify_f32state(
                            q_expanded_bf16_ptr, k_expanded_bf16_ptr,
                            gdn_out_bf16_ptr,
                            alpha_bf16_ptr, beta_bf16_ptr,
                            state_f32_layer_ptr,
                            state_per_tok_f32_layer_ptr,
                            norm_buf_bf16_ptr,
                            seq_q_dev_ptr, cumsum_dev_ptr,
                            n as i32, n_v_heads as i32, n_qk_heads as i32,
                            s_k as i32, s_v as i32, gdn_scale,
                        )
                    };
                    if rc_f32 != -1 {
                        // f32-carrier kernel wrote the CANONICAL final state into
                        // each session's f32 gc.gdn_states. Re-derive the bf16
                        // shadow so bf16 consumers (radix snapshot / M=1 fallback)
                        // stay coherent — mirrors the single-session path.
                        // S3 KD: ONE launch over the n sessions (was one copy per
                        // session): bundle block 5 (f32 state ptrs) -> block 0
                        // (bf16 state ptrs) at this layer, same per-element math.
                        let n_state = gpu_caches[0].gdn_states[gdn_idx].len();
                        if gpu_caches.iter().all(|gc| gc.gdn_states[gdn_idx].len() == n_state
                            && gc.gdn_states_bf16[gdn_idx].len() == n_state)
                        {
                            let rc_cp = unsafe {
                                elementwise::laiath_esimd_f32_to_bf16_copy_nptr(
                                    gdn_ptr_state.as_ptr().add(5 * cap_needed + layer_off) as *const u64,
                                    gdn_ptr_state.as_ptr().add(layer_off) as *const u64,
                                    n as i32, n_state as i32,
                                )
                            };
                            if rc_cp != 0 {
                                return Err(anyhow::anyhow!("batched_verify_n_m: GDN state bf16 shadow copy failed (rc={rc_cp})"));
                            }
                        } else {
                            for gc in gpu_caches.iter() {
                                let n_state = gc.gdn_states[gdn_idx].len();
                                unsafe {
                                    elementwise::laiath_esimd_f32_to_bf16_copy(
                                        gc.gdn_states[gdn_idx].as_ptr(),
                                        gc.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                                        n_state as i32,
                                    );
                                }
                            }
                        }
                        rc_f32
                    } else {
                        // FIX7 2a-c1b (user rule: the GDN recurrent state is f32
                        // on every default path, no bf16 fallback): the f32-carrier
                        // kernel being unavailable is an error, never a silent
                        // switch to the bf16 carrier (which would also read a
                        // bf16 shadow a batched AR round left stale).
                        let _ = bf16_pertok_present;
                        return Err(anyhow::anyhow!(
                            "batched_verify_n_m: f32-carrier GDN verify kernel returned -1 \
                             (layer {il}); no bf16-carrier fallback on the f32 path. Set \
                             LAIATH_GDN_VERIFY_F32STATE=0 to select the bf16 carrier."
                        ));
                    }
                } else {
                    unsafe {
                        laiath_kernels::gated_delta_net::laiath_esimd_gated_delta_net_bf16_batch_n_m_verify(
                            q_expanded_bf16_ptr, k_expanded_bf16_ptr,
                            gdn_out_bf16_ptr,
                            alpha_bf16_ptr, beta_bf16_ptr,
                            state_layer_ptr,
                            state_per_tok_layer_ptr,
                            norm_buf_bf16_ptr,
                            seq_q_dev_ptr, cumsum_dev_ptr,
                            n as i32, n_v_heads as i32, n_qk_heads as i32,
                            s_k as i32, s_v as i32, gdn_scale,
                        )
                    }
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN recurrence failed (rc={rc})")); }

                // 2d. RMSNorm + SwiGLU at M_total × n_v_heads rows.
                // Same kernel as the per-session path; M_total rows
                // mean it sees the full N×M-token chunk in one call.
                let rc = unsafe {
                    elementwise::laiath_rms_norm_swiglu_bf16_gdn(
                        norm_buf_bf16_ptr,
                        gdn_ref.ssm_norm.as_ptr(),
                        gate_bf16_ptr,
                        gdn_out_bf16_ptr,
                        (m_total * n_v_heads) as i32, s_v as i32, 1e-6_f32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN rms_swiglu failed (rc={rc})")); }

                // 2e. ssm_out projection at M_total (chunked on m). K-quant:
                // bf16-in/f32-out + double-sync (sync_to_bf16 then
                // sync_from_bf16) so f32 view holds the bf16-rounded value.
                // Mirrors solo gdn.rs:1320-1379. Skipping the round-trip
                // drops MTP accept ~13pp on Q4_K_M.
                let ssm_out_kq_ok = gdn_ref.ssm_out_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_out_dtype, &gdn_ref.ssm_out_kq_soa);
                if ssm_out_kq_ok {
                    let attn_out_f32_ptr = buf.attn_out.as_mut_ptr();
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(max_m_kq);
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16in_kq_m(
                                gdn_ref.ssm_out_dtype, &gdn_ref.ssm_out_kq_soa,
                                gdn_out_bf16_cptr.add(row_off * v_dim),
                                attn_out_f32_ptr.add(row_off * hidden_size),
                                hidden_size as i32, v_dim as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN out proj failed")); }
                        row_off += chunk;
                    }
                    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, total_act);
                    bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, total_act);
                } else if gdn_ref.ssm_out_dtype == 2 && gdn_ref.ssm_out_soa.is_some() {
                    let mut row_off = 0usize;
                    while row_off < m_total {
                        let chunk = (m_total - row_off).min(MAX_M_PER_DISPATCH);
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16_m(
                                gdn_ref.ssm_out_dtype, gdn_ref.ssm_out.as_ptr(), &gdn_ref.ssm_out_soa,
                                gdn_out_bf16_cptr.add(row_off * v_dim),
                                attn_out_bf16_ptr.add(row_off * hidden_size),
                                hidden_size as i32, v_dim as i32, chunk as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: GDN out proj (Q4_0) failed")); }
                        row_off += chunk;
                    }
                    if !bf16_hidden_valid.get() {
                        bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, total_act);
                    }
                } else {
                    return Err(anyhow::anyhow!("batched_verify_n_m: GDN out_proj dtype unsupported"));
                }

                // Mark f32 GDN shadow stale; flush_gdn_f32_shadow handles it.
                // FIX7 2a-c1b (F1): on the f32 carrier the f32 recurrent state
                // is canonical, so the flush must never copy the bf16 rounding
                // back into it (`gdn_flags_after_batched_verify`).
                let (f32_dirty, bf16_stale) =
                    crate::model::session_cache::gdn_flags_after_batched_verify(gdn_f32state_active);
                for gc in gpu_caches.iter_mut() {
                    gc.gdn_f32_shadow_dirty = f32_dirty;
                    if bf16_stale { gc.gdn_bf16_state_stale = true; }
                }
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                let fa_ref = layer.fa.as_ref().unwrap();
                let fa_idx = gpu_caches[0].sub_idx(il);

                // Q+gate / K / V projections at M_total. Reuse the
                // existing batched helper — it works on M_total
                // rows because all per-session math is local to
                // each row pair (M_total × kv_stride).
                crate::model::layers::attention::fa_forward_kv_only_batched(
                    fa_ref, weights, &mut buf, m_total, gpu,
                )?;

                // === Cascade shared-prefix SDP eligibility (Stage 3) ===
                // 3 sessions share the same radix-deduped ~98K KV prefix. The
                // cascade kernel reads that shared prefix ONCE via DPAS for all
                // sessions, then each session's short divergent tail is a
                // per-session causal phase1. Falls back to the per-session
                // `fa_decode_sdp_with_paging` loop when ineligible.
                //
                // Eligibility (Qwen 3.6 FA, bf16 paged, radix-shared prefix):
                //   - all sessions non-TQ bf16 paged, page_size == 64
                //   - n ∈ [2,4], m ∈ [1,4], shape (n_h=16, n_kv=2, hd=256)
                //   - shared_len S > 0
                // Disable with LAIATH_CASCADE_SDP=0.
                //
                // CRITICAL: S must be ≤ the TRUE shared prefix — the logical
                // range over which ALL sessions' block_tables map to the SAME
                // physical pool blocks (radix-dedup). The shared FFI reads
                // session-0's KV pool over [0..S) and applies it to every
                // session, so any position where a session's block_table
                // diverges from session 0 would feed that session session-0's
                // KV → wrong logits → spec-decode accept collapse. We compute S
                // from the per-session block_table host shadow (longest common
                // physical-block prefix), NOT from min(pos_i): pos_i overshoots
                // the shared prefix by each session's already-generated tail
                // (e.g. pos≈102K but the radix-shared system prompt is ≈98K).
                const CASCADE_CS_SHARED: usize = 1536;
                // CS_TAIL=512 (was 256): with the phase1 cap raised to 128, the
                // shared prefix can use its full chunk_num (e.g. WL-11 101376 =
                // 66 chunks) AND the per-session causal tail still fits in the
                // 128-slot part buffer for a full 28K decode: 66 shared + tail
                // (29337/512 = 58) = 124 ≤ 128. A 256-tail would need 66+115=181
                // > 128. Larger tail chunks → fewer slots, no extra scratch VRAM.
                // ULT sweep (SDP_ARBITRARY_BATCH_DPAS_PLAN): CS=1024 is the sweet
                // spot for cascade tail chunks — close to CS=1536 in BW% but finer
                // granularity for short per-session tails (6–16 chunks at 8K–25K).
                const CASCADE_CS_TAIL: usize = 1024;
                // Per-session row-slot stride into sdp_part_*. MUST match the
                // partitioning the buffers were allocated for in scratch.rs
                // (MAX_CASCADE_N regions of MAX_CHUNK_TOTAL * CASCADE_VERIFY_M *
                // n_heads each). The kernel writes chunk_num(≤MAX_CHUNK_TOTAL) ×
                // m(≤CASCADE_VERIFY_M=4) × n_heads slots per session, so this
                // stride is the exact per-session capacity. (Was SDP_MAX_SEQ_Q=8
                // → 2× oversized; the buffer + stride were right-sized to the
                // asserted verify M≤4 as a pure dead-reservation reclaim.)
                let cascade_part_session_stride =
                    (MAX_CHUNK_TOTAL * CASCADE_VERIFY_M * n_heads) as i32; // = MAX_CHUNK_TOTAL*CASCADE_VERIFY_M*n_heads (8192 @ n_heads=16, 12288 @ n_heads=24)
                let cascade_enabled = std::env::var("LAIATH_CASCADE_SDP")
                    .map(|s| s != "0")
                    .unwrap_or(true);
                let all_bf16_paged = (0..n).all(|i| {
                    let gc = &*gpu_caches[i];
                    gc.page_size == 64
                        && gc.fa_backing.is_some()
                        && gc.fa_block_tables.is_some()
                        && !(gc.kv_format.is_turboquant()
                             && !gc.tq_skip_layers.contains(&fa_idx)
                             && gc.fa_backing_tq.is_some())
                });
                // Longest common physical-block prefix across all sessions for
                // this FA layer → shared positions. Floor to a CASCADE_CS_SHARED
                // (1536) multiple (also a multiple of page_size 64, required by
                // the shared FFI's non-causal page alignment).
                let shared_len = if all_bf16_paged {
                    let bt0 = &gpu_caches[0].fa_block_tables.as_ref().unwrap()[fa_idx];
                    // # of leading block entries that match across all sessions.
                    let mut common_blocks = bt0.len();
                    for i in 1..n {
                        let bti = &gpu_caches[i].fa_block_tables.as_ref().unwrap()[fa_idx];
                        let mut k = 0usize;
                        let lim = common_blocks.min(bti.len());
                        while k < lim && bt0[k] == bti[k] { k += 1; }
                        common_blocks = k;
                        if common_blocks == 0 { break; }
                    }
                    // Cap at min committed pos (a block may be allocated but not
                    // yet fully written past pos_i), then floor to 1536. The full
                    // floored prefix is used (phase1 cap is 128 chunks; WL-11's
                    // 101376 = 66 chunks is well within it). The cascade_active
                    // tail-fit guard below deactivates gracefully if shared+tail
                    // ever exceeds the 128-slot part buffer.
                    let min_pos = (0..n).map(|i| sessions[i].pos).min().unwrap_or(0);
                    let common_pos = (common_blocks * 64).min(min_pos);
                    (common_pos / CASCADE_CS_SHARED) * CASCADE_CS_SHARED
                } else {
                    0
                };
                let chunk_num_shared = shared_len / CASCADE_CS_SHARED;
                // ULT-verified: shared-prefix kernel dispatch covers N=2..8
                // (sdp_cascade_shared_lgrf.cpp DISPATCH_CASCADE_CS for N=2..8).
                // The cascade kernel's N is a compile-time template arg, so
                // N ∈ 9..MAX_CASCADE_N(16) is NOT extended here — it degrades
                // to the full-sequence-as-tail `tail_nsess_dpas` route below
                // instead (still a batched DPAS kernel, not the per-session
                // fallback — GQA-6 batch/cascade design doc §8 trade-off 2).
                // Hence the explicit `n <= 8` cap on cascade_active itself.
                let cascade_eligible = cascade_enabled
                    && n >= 2 && n <= 8
                    && m >= 1 && m <= 4
                    && crate::model::layers::attention::cascade_dpas_shape_ok(n_heads, n_kv, head_dim)
                    && shared_len > 0
                    && all_bf16_paged
                    // B3 guard: the shared-prefix cascade reads session 0's
                    // fa_backing for the whole shared range (below), which is
                    // only correct when every co-batched session's fa_backing
                    // is the SAME underlying allocation (today's engine-wide
                    // MTP shared_fa_kv_backing). Matching block-table entries
                    // across sessions is NOT sufficient proof of that — a
                    // per-session-private backing (e.g. DFlash2's
                    // GpuSessionCache::from_session_standalone) can have
                    // trivially-identical (identity) block tables while
                    // pointing at entirely different physical buffers, which
                    // would make this cascade path silently broadcast
                    // session 0's KV data into every other session. Compare
                    // the actual backing pointer identity, not block ids, and
                    // fail closed (cascade inactive) on any mismatch/None.
                    && crate::model::layers::attention::cascade_backings_shared(
                        &(0..n).map(|i| gpu_caches[i].fa_backing.as_ref().map(|b| b.k_mut_ptr(fa_idx)))
                            .collect::<Vec<_>>(),
                    )
                    // tail chunks must fit alongside the shared chunks
                    && {
                        let max_tail = (0..n).map(|i| {
                            let attend = sessions[i].pos + m;
                            (attend - shared_len).div_ceil(CASCADE_CS_TAIL)
                        }).max().unwrap_or(0);
                        chunk_num_shared + max_tail <= MAX_CHUNK_TOTAL
                    };
                let cascade_active = cascade_eligible
                    && crate::dspine_cascade_allowed(crate::dspine_engine_active());

                // DIAG (one-time per fa_idx==first): why cascade_active?
                if laiath_diag::diag_env!("LAIATH_CASCADE_DIAG").is_ok() && fa_idx == 0 {
                    // Route through `tracing` (bounded, off-thread sink)
                    // rather than a synchronous `eprintln!` — a blocking
                    // stderr write on this hot decode/verify path would
                    // wedge the shared engine-driver thread (issue #964).
                    let min_pos: Vec<_> = (0..n).map(|i| sessions[i].pos).collect();
                    tracing::info!(
                        "[CASCADE_DIAG] leg=verify fa_idx={fa_idx} cascade_enabled={cascade_enabled} n={n} m={m} \
                        n_heads={n_heads} n_kv={n_kv} head_dim={head_dim} shared_len={shared_len} \
                        chunk_num_shared={chunk_num_shared} all_bf16_paged={all_bf16_paged} \
                        decode_eq={} cascade_eligible={cascade_eligible} \
                        cascade_active={cascade_active} min_pos={min_pos:?}",
                        crate::dspine_engine_active() as u8
                    );
                }

                // S3 KD: ONE N-session paged K+V write for this layer when every
                // session is bf16-paged here (no TQ-packed layer) and the bundle
                // carries the descriptors; the per-session write below is then
                // skipped. Host bound check == the per-session kernel's -4.
                let kvw_nsess = kvw_n_fa > 0 && fa_idx < kvw_n_fa && (0..n).all(|i| {
                    let gc = &*gpu_caches[i];
                    !(gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                        && gc.fa_backing_tq.is_some())
                });
                if kvw_nsess {
                    for i in 0..n {
                        let ps = gpu_caches[i].page_size;
                        let nblk = gpu_caches[i].block_table_cap();
                        if (sessions[i].pos + m - 1) / ps >= nblk {
                            return Err(anyhow::anyhow!(
                                "batched_verify_n_m: KV write past the block table (s{i} pos={} m={m} n_blocks={nblk})",
                                sessions[i].pos));
                        }
                    }
                    if (0..n).any(|i| gpu_caches[i].page_size != gpu_caches[0].page_size) {
                        return Err(anyhow::anyhow!("batched_verify_n_m: mixed page sizes in one co-batch"));
                    }
                    let base = gdn_bundle_cap + 3 * fa_idx * n;
                    let tail = gdn_bundle_cap + 3 * kvw_n_fa * n;
                    let bp = gdn_ptr_state.as_ptr();
                    let rc = unsafe {
                        elementwise::laiath_kv_write_pos_bf16_paged_m_nsess(
                            bp.add(base) as *const u64,
                            bp.add(base + n) as *const u64,
                            bp.add(base + 2 * n) as *const u64,
                            bp.add(tail) as *const u64,
                            bp.add(tail + n) as *const u64,
                            n as i32, gpu_caches[0].page_size as i32, kv_stride as i32, m as i32,
                            buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: N-session paged KV write rc={rc}")); }
                }

                // Per-session KV write + SDP. Each session i has
                // M tokens at rows [i*m, i*m+m). KV is written in
                // place into session i's KV cache starting at pos.
                for i in 0..n {
                    let pos_i = sessions[i].pos;
                    let gc = &mut *gpu_caches[i];
                    let use_paged = gc.page_size > 0;
                    let page_size_i32 = gc.page_size as i32;
                    let blocks_per_session_i32 = if use_paged {
                        gc.block_table_cap() as i32
                    } else {
                        0
                    };
                    let row_off_elems = i * m * kv_stride;
                    let k_src = unsafe { buf.fa_k.as_ptr().add(row_off_elems) };
                    let v_src = unsafe { buf.fa_v.as_ptr().add(row_off_elems) };

                    // KV write — M tokens starting at pos_i. FFI sig:
                    //   paged_m: (..., pos_start, kv_stride, m, src)
                    //   out_m:   (dst, src, pos_start, stride, m)
                    // Under TQ paged (turboquant_k3v4 + non-skip layer +
                    // fa_backing_tq present), per-token compress into the
                    // packed pool. Mirrors fast_batched_verify branch at
                    // forward.rs:6823-6852 but writes session i's M-token
                    // slice [pos_i .. pos_i+m).
                    let is_tq_paged = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                        && gc.fa_backing_tq.is_some();
                    let tq_key_fp8 = gc.kv_format.tq_key_is_fp8();
                    if is_tq_paged {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev")[fa_idx].as_ptr();
                        for t in 0..m {
                            let abs_pos = (pos_i + t) as i32;
                            let k_src_t = unsafe { buf.fa_k.as_ptr().add(row_off_elems + t * kv_stride) };
                            let v_src_t = unsafe { buf.fa_v.as_ptr().add(row_off_elems + t * kv_stride) };
                            let rc = if tq_key_fp8 {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8_paged(
                                        k_src_t, tq_backing.k_mut_ptr(fa_idx),
                                        tq_backing.k_scale_mut_ptr(fa_idx), bt,
                                        blocks_per_session_i32, page_size_i32,
                                        abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                    )
                                }
                            } else {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_paged(
                                        k_src_t, tq_backing.k_mut_ptr(fa_idx),
                                        tq_backing.k_scale_mut_ptr(fa_idx), bt,
                                        blocks_per_session_i32, page_size_i32,
                                        abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                    )
                                }
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: TQ K compress s{i} pos {abs_pos} rc={rc}")); }
                            let rc = unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_values_paged(
                                    v_src_t, tq_backing.v_mut_ptr(fa_idx),
                                    tq_backing.v_scale_mut_ptr(fa_idx), bt,
                                    blocks_per_session_i32, page_size_i32,
                                    abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: TQ V compress s{i} pos {abs_pos} rc={rc}")); }
                        }
                    } else if !kvw_nsess {
                        let backing = gc.fa_backing.as_ref()
                            .expect("paged bf16: fa_backing required (TQ off / skip-layer)");
                        let k_dst = backing.k_mut_ptr(fa_idx);
                        let v_dst = backing.v_mut_ptr(fa_idx);
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev")[fa_idx].as_ptr();
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged_m(
                                k_dst, bt, 0,
                                blocks_per_session_i32, page_size_i32,
                                pos_i as i32, kv_stride as i32, m as i32, k_src,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: paged K write s{i}")); }
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged_m(
                                v_dst, bt, 0,
                                blocks_per_session_i32, page_size_i32,
                                pos_i as i32, kv_stride as i32, m as i32, v_src,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: paged V write s{i}")); }
                    }

                  // Cascade path runs the SDP after the loop (one shared call +
                  // per-session tail + phase2); the batched-tail-DPAS path
                  // (below, after this loop) handles the `all_bf16_paged`
                  // case (ALL N sessions bf16-paged, matching the same
                  // batch-wide predicate the cascade eligibility check
                  // already uses — the device-pointer-array kernel indexes
                  // sessions densely by slot `i` and shares one
                  // `part_session_stride`, so mixing eligible/ineligible
                  // sessions within one launch is not supported; treat it as
                  // all-or-nothing per batch, same as the cascade stage)
                  // in ONE launch. TQ-paged sessions, and any batch with a
                  // non-bf16-paged session, keep the existing per-session SDP
                  // here (unaffected by the new default).
                  if !cascade_active
                      && !(all_bf16_paged
                          && crate::model::layers::attention::cascade_dpas_shape_ok(n_heads, n_kv, head_dim))
                  {
                    // SDP per session: seq_q=M, seq_k=pos_i+M.
                    // Q layout in fa_q is [M_total, n_heads*head_dim]
                    // (post-fa_forward_kv_only_batched). Per-session i
                    // slice starts at row i*m → byte offset i*m*n_heads*head_dim.
                    let seq_k_i = pos_i + m;
                    let q_off_elems = i * m * n_heads * head_dim;
                    let out_off_elems = i * m * n_heads * head_dim;
                    let q_src = unsafe { buf.fa_q.as_ptr().add(q_off_elems) };
                    let out_dst = unsafe { buf.fa_out.as_mut_ptr().add(out_off_elems) };

                    // TQ paged: try the FUSED-DEQUANT kernel first
                    // (consumes TQ-packed K/V directly inside the V2 LGRF
                    // SDP — no decompress + bf16 scratch round-trip).
                    // Falls back to the legacy decompress + bf16 SDP path
                    // if the fused kernel returns 1 (shape not in its
                    // dispatch table) — the dispatch covers
                    // (seq_q, qhpt) ∈ {(1,2), (2,4), (3,6), (4,4)} ×
                    // cs ∈ {128, 256, 512, 1024} which matches the
                    // verify dispatcher in fa_decode_sdp_with_paging.
                    let is_tq_paged_sdp = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                        && gc.fa_backing_tq.is_some();
                    if is_tq_paged_sdp && tq_key_fp8 {
                        // k8v4 (FP8 keys): no fused LGRF. Decompress FP8 K +
                        // 4-bit V [0..seq_k_i) → contiguous bf16 scratch, then
                        // bf16 SDP via the synthetic single-block table
                        // (page_size = seq_k_i). m queries, seq_k_i keys.
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev")[fa_idx].as_ptr();
                        let scratch = gc.tq_scratch_bf16.as_ref().expect(
                            "batched_verify_n_m: k8v4 tq_scratch_bf16 missing — enable_turboquant not called");
                        let half = seq_k_i * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8_paged(
                                tq_backing.k_ptr(fa_idx), tq_backing.k_scale_ptr(fa_idx), bt,
                                k_scratch, blocks_per_session_i32, page_size_i32,
                                0, seq_k_i as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: TQ-FP8 K decompress s{i} fa_idx={fa_idx} rc={rc}")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_values_paged(
                                tq_backing.v_ptr(fa_idx), tq_backing.v_scale_ptr(fa_idx), bt,
                                v_scratch, std::ptr::null(),
                                blocks_per_session_i32, page_size_i32,
                                0, seq_k_i as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: TQ-FP8 V decompress s{i} fa_idx={fa_idx} rc={rc}")); }
                        let bt0 = gc.tq_sdp_block_table.as_ref()
                            .expect("k8v4 implies tq_sdp_block_table set").as_ptr();
                        // TQ-FP8 (k8v4) has no cascade-DPAS equivalent at all
                        // (separate, out-of-scope enablement — design doc
                        // §5.5), so this per-session call is not itself a
                        // regression for a validated shape; still warn-once
                        // so a validated-shape model running under k8v4 is
                        // visible in the logs rather than silently slower.
                        crate::model::layers::attention::warn_once_cascade_fallback(
                            "batched_verify_n_m TQ-FP8 (k8v4) per-session fallback",
                            n_heads, n_kv, head_dim,
                        );
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            q_src, k_scratch as *const u16, v_scratch as *const u16,
                            std::ptr::null(), std::ptr::null(),
                            out_dst,
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            true, m, seq_k_i,
                            n_heads, n_kv, head_dim, fa_scale, pos_i,
                            k_scratch as *const u16, v_scratch as *const u16, bt0,
                            seq_k_i as i32, fa_idx as i32,
                            /*window_len*/ 0,
                        )?;
                    } else if is_tq_paged_sdp {
                        if gc.tq_scratch_bf16.is_none() {
                            return Err(anyhow::anyhow!(
                                "batched_verify_n_m: TQ paged but tq_scratch_bf16 missing on session {i} layer {fa_idx} — enable_turboquant likely not called",
                            ));
                        }
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev")[fa_idx].as_ptr();
                        let attend_len = (pos_i as i32) + (m as i32);
                        // CS ladder updated 2026-05-28 from FAST sweep
                        // (`tq_cs_threshold_sweep` in
                        // tests/gpu_turboquant_paged_sdp_ult.rs):
                        //   ≤4K → 128, ≤8K → 256, ≤24K → 512,
                        //   ≤48K → 1024, else → 2048.
                        // sp_blk = cs (no SLM-reduce) — required to
                        // enable step-2 cooperative dequant in the TQ
                        // fused-SDP kernel. Step-2 is gated on
                        // sp_blk_num_per_t == 1; the prior `cs/2`
                        // SLM-on dispatch DISABLED step-2 and was
                        // ~2× slower at 32K hot path post-step-2.
                        let cs_v2 = if attend_len <= 4096 { 128 }
                            else if attend_len <= 8192 { 256 }
                            else if attend_len <= 24000 { 512 }
                            else if attend_len <= 48000 { 1024 }
                            else { 2048 };
                        let chunk_num = (attend_len + cs_v2 - 1) / cs_v2;
                        let qhpt = match m { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 };
                        // Production shape (Qwen3.6 FA, m∈[1,4], chunk_num≤64).
                        // Anything else is unsupported — fail loudly rather
                        // than silently degrade to the legacy decompress
                        // fallback (numerically broken on conc=N AR cold,
                        // #481).
                        if !(m >= 1 && m <= 4 && chunk_num <= 64
                            && n_heads == 16 && n_kv == 2 && head_dim == 256)
                        {
                            return Err(anyhow::anyhow!(
                                "batched_verify_n_m: TQ paged shape mismatch \
                                 (m={m}, n_heads={n_heads}, n_kv={n_kv}, \
                                 head_dim={head_dim}, chunk_num={chunk_num}); \
                                 only Qwen3.6 FA shape is supported",
                            ));
                        }
                        let sp_blk_v2 = cs_v2;  // no SLM, step-2 coop dequant ON
                        let fused_rc = unsafe {
                            laiath_kernels::attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                                q_src, out_dst,
                                buf.sdp_part_out.as_mut_ptr(),
                                buf.sdp_part_max.as_mut_ptr(),
                                buf.sdp_part_lse.as_mut_ptr(),
                                m as i32, seq_k_i as i32,
                                n_heads as i32, n_kv as i32, head_dim as i32,
                                fa_scale, pos_i as i32,
                                qhpt, sp_blk_v2, cs_v2,
                                tq_backing.k_ptr(fa_idx),
                                tq_backing.v_ptr(fa_idx),
                                tq_backing.k_scale_ptr(fa_idx),
                                tq_backing.v_scale_ptr(fa_idx),
                                gc.tq_key_centroids.as_ref().unwrap().as_ptr(),
                                std::ptr::null(),
                                bt,
                                page_size_i32,
                                fa_idx as i32,
                            )
                        };
                        if fused_rc != 0 {
                            return Err(anyhow::anyhow!(
                                "batched_verify_n_m: TQ fused SDP kernel returned \
                                 rc={fused_rc} on session {i} fa_idx={fa_idx}",
                            ));
                        }
                    } else {
                        // Not TQ (is_tq_paged_sdp false): this is the
                        // legacy non-bf16-paged-eligible fallback (e.g.
                        // page_size != 64, or fa_backing/fa_block_tables
                        // missing) — the pre-existing per-session SDP call,
                        // unaffected by the new batched-tail DPAS default.
                        let kk_bf16: *const u16 = std::ptr::null();
                        let kv_bf16: *const u16 = std::ptr::null();
                        let kk_f32: *const f32 = std::ptr::null();
                        let kv_f32: *const f32 = std::ptr::null();
                        let backing = gc.fa_backing.as_ref()
                            .expect("paged bf16 SDP: fa_backing required");
                        let (paged_k_read, paged_v_read, paged_bt_read, paged_ps) = (
                            backing.k_mut_ptr(fa_idx) as *const u16,
                            backing.v_mut_ptr(fa_idx) as *const u16,
                            gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr(),
                            page_size_i32,
                        );
                        crate::model::layers::attention::warn_once_cascade_fallback(
                            "batched_verify_n_m per-session bf16-paged fallback",
                            n_heads, n_kv, head_dim,
                        );
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            q_src, kk_bf16, kv_bf16, kk_f32, kv_f32,
                            out_dst,
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            gc.kv_is_bf16, m, seq_k_i,
                            n_heads, n_kv, head_dim, fa_scale, pos_i,
                            paged_k_read, paged_v_read, paged_bt_read,
                            paged_ps, fa_idx as i32,
                            /*window_len*/ 0,
                        )?;
                    }
                  } // end if !cascade_active && !all_bf16_paged
                }

                // === Non-cascade default SDP (SDP_ARBITRARY_BATCH_DPAS_PLAN.md
                // step 3): batched-tail DPAS for ALL non-TQ bf16-paged sessions
                // in ONE launch, replacing the old per-session
                // `fa_decode_sdp_with_paging` loop. Uses
                // `laiath_esimd_cascade_tail_phase1_nsess_lgrf` with
                // `kv_start=0, chunk_base=0` (whole sequence as "tail" — no
                // shared prefix to skip) + phase2 merge, mirroring the
                // device-pointer-array pattern the cascade tail stage already
                // uses below. Runs whenever this batch is NOT running the
                // shared-prefix cascade AND is eligible (`all_bf16_paged` plus
                // the (16,2,256) geometry the DPAS kernel is compile-time
                // template-bound to — other geometries fall through to the
                // per-session loop above instead); TQ-paged sessions were
                // already handled per-session above
                // (no DPAS-tail FFI variant for TQ-packed K/V).
                //
                // C-VOSDP 1: under RowInvariantMultiM with the decode-order switch on, a
                // served shape runs the bit-exact fused verify SDP instead: ONE v2_lgrf nsess
                // launch (+ one chunked nsess launch when Tier-3 rows exist) over the n*m
                // pseudo-sessions p = i*m + j, cs per `verify_order_sdp_split`. Every Err
                // propagates (no DPAS-tail, per-session or solo fallback; N never capped).
                let vosdp_ri = !cascade_active && all_bf16_paged
                    && crate::model::utils::row_invariant_multi_m()
                    && crate::model::utils::batched_decode_order_enabled();
                let vosdp_shape_ok =
                    crate::model::layers::attention::decode_order_sdp_shape_ok(n_heads, n_kv, head_dim);
                if vosdp_ri && !vosdp_shape_ok {
                    crate::model::utils::record_decode_order_decline(
                        "verify_sdp_nsess",
                        &format!("unserved shape n_heads={n_heads} n_kv={n_kv} head_dim={head_dim}"));
                }
                if vosdp_ri && vosdp_shape_ok {
                    let pos_i: Vec<usize> = (0..n).map(|i| sessions[i].pos).collect();
                    let mut vosdp_sessions = Vec::with_capacity(n * m);
                    for i in 0..n {
                        let gc = &*gpu_caches[i];
                        let backing = gc.fa_backing.as_ref()
                            .ok_or_else(|| anyhow::anyhow!(
                                "verify_order_sdp_nsess: session {i} fa_backing missing (fa_idx={fa_idx})"))?;
                        let bt_dev = gc.fa_block_tables_dev.as_ref()
                            .ok_or_else(|| anyhow::anyhow!(
                                "verify_order_sdp_nsess: session {i} fa_block_tables_dev missing (fa_idx={fa_idx})"))?;
                        let k_ptr = backing.k_mut_ptr(fa_idx) as u64;
                        let v_ptr = backing.v_mut_ptr(fa_idx) as u64;
                        let bt_ptr = bt_dev[fa_idx].as_ptr() as u64;
                        for j in 0..m {
                            vosdp_sessions.push(crate::model::layers::attention::CascadeTailSession {
                                k_ptr, v_ptr, bt_ptr,
                                attend_len: (sessions[i].pos + j + 1) as i32,
                            });
                        }
                    }
                    let q_ptr = buf.fa_q.as_ptr();
                    let out_ptr = buf.fa_out.as_mut_ptr();
                    crate::model::layers::attention::verify_order_sdp_nsess(
                        &mut buf, q_ptr, out_ptr, &vosdp_sessions, &pos_i, m,
                        n_heads, n_kv, head_dim, fa_scale,
                        (64 * n_heads) as i32, gpu_caches[0].page_size as i32, fa_idx,
                    )?;
                } else if !cascade_active && all_bf16_paged
                    && crate::model::layers::attention::cascade_dpas_shape_ok(n_heads, n_kv, head_dim)
                {
                    let stride = cascade_part_session_stride;
                    crate::model::scratch::cascade_regions_ok(buf.cascade_part_regions, n)
                        .map_err(|e| anyhow::anyhow!("non-cascade batched-tail DPAS: {e}"))?;

                    // Whole sequence as "tail": kv_start=0, chunk_base=0.
                    // CS ladder tuned from ULT sweep (SDP_ARBITRARY_BATCH_DPAS_PLAN):
                    // CS=1536 is optimal for ≥48K-context DPAS tail (88% BW avg);
                    // CS=256 is best for 4K–8K short contexts. No 512 in the ladder
                    // — ULT showed 1024 materially better for 8K+.
                    // ≥48K: N=1 prefers CS=2048 (fewer chunks, less phase2 overhead
                    // for single session); N≥2 prefers CS=1536 (best batch BW%).
                    let max_attend_len = (0..n)
                        .map(|i| sessions[i].pos + m)
                        .max()
                        .unwrap_or(m);
                    let cs_tail = if max_attend_len <= 4096 { 128 }
                        else if max_attend_len <= 8192 { 256 }
                        else if max_attend_len <= 48000 { 1024 }
                        else if n == 1 { 2048 }
                        else { 1536 };

                    let tail_sessions: Vec<_> = (0..n).map(|i| {
                        let gc = &*gpu_caches[i];
                        let backing = gc.fa_backing.as_ref()
                            .expect("non-cascade batched-tail DPAS: fa_backing required");
                        crate::model::layers::attention::CascadeTailSession {
                            k_ptr: backing.k_mut_ptr(fa_idx) as u64,
                            v_ptr: backing.v_mut_ptr(fa_idx) as u64,
                            bt_ptr: gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr() as u64,
                            attend_len: (sessions[i].pos + m) as i32,
                        }
                    }).collect();

                    let q_ptr = buf.fa_q.as_ptr();
                    let out_ptr = buf.fa_out.as_mut_ptr();
                    crate::model::layers::attention::cascade_tail_phase1_nsess_and_merge(
                        &mut buf,
                        q_ptr,
                        out_ptr,
                        &tail_sessions,
                        m, n_heads, n_kv, head_dim, fa_scale,
                        /*kv_start*/ 0, /*chunk_base*/ 0, cs_tail as i32,
                        stride, fa_idx,
                    )?;
                }

                // === Cascade SDP (Stage 3): shared prefix once + per-session
                // tail + phase2 merge. Runs after all KV writes for this layer
                // (the tail reads [S..pos_i+m) which includes the M tokens just
                // written; the shared range [0..S) is committed prefix). ===
                if cascade_active {
                    // Shared pool + block_table come from session 0 — the radix-
                    // deduped [0..S) range points at identical physical blocks
                    // across all sessions (shared prefix), so session 0's view
                    // is the shared view.
                    let (shared_k, shared_v, shared_bt) = {
                        let gc0 = &*gpu_caches[0];
                        let backing = gc0.fa_backing.as_ref()
                            .expect("cascade: fa_backing required on session 0");
                        (
                            backing.k_mut_ptr(fa_idx) as *const u16,
                            backing.v_mut_ptr(fa_idx) as *const u16,
                            gc0.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr(),
                        )
                    };
                    // The N-partitioned cascade partials require a batched-instance
                    // ScratchBuffers (cascade_part_regions >= n). The
                    // prefill / single-decode instances are region-0-only and must
                    // never reach here. Fail loudly rather than write OOB.
                    crate::model::scratch::cascade_regions_ok(buf.cascade_part_regions, n)
                        .map_err(|e| anyhow::anyhow!("cascade verify: {e}"))?;
                    let stride = cascade_part_session_stride;
                    // `buf.fa_q`/`buf.fa_out` are stable pooled buffers for
                    // the whole layer — bind once and reuse across both
                    // calls below (they don't move between the shared-prefix
                    // and tail stages).
                    let q_ptr = buf.fa_q.as_ptr();
                    let out_ptr = buf.fa_out.as_mut_ptr();

                    // Step 2: ONE shared-prefix call over [0..S) for all sessions.
                    // Pooled Q = buf.fa_q (session i at row i*m). Writes shared
                    // chunk partials into slots [0..chunk_num_shared) per session.
                    crate::model::layers::attention::cascade_shared_prefix_sdp(
                        &mut buf,
                        q_ptr,
                        n, m, shared_len, n_heads, n_kv, head_dim, fa_scale,
                        CASCADE_CS_SHARED,
                        shared_k, shared_v, shared_bt,
                        stride, fa_idx,
                    )?;

                    // Step 3: ONE N-session-BATCHED causal tail phase1 over all
                    // sessions' divergent tails [S..pos_i+m) (was N launches →
                    // latency-bound at ~4K tokens), then per-session phase2
                    // merge (shared ∪ tail).
                    let tail_sessions: Vec<_> = (0..n).map(|i| {
                        let gc = &*gpu_caches[i];
                        let backing = gc.fa_backing.as_ref().expect("cascade tail: fa_backing required");
                        crate::model::layers::attention::CascadeTailSession {
                            k_ptr: backing.k_mut_ptr(fa_idx) as u64,
                            v_ptr: backing.v_mut_ptr(fa_idx) as u64,
                            bt_ptr: gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr() as u64,
                            attend_len: (sessions[i].pos + m) as i32,
                        }
                    }).collect();

                    crate::model::layers::attention::cascade_tail_phase1_nsess_and_merge(
                        &mut buf,
                        q_ptr,
                        out_ptr,
                        &tail_sessions,
                        m, n_heads, n_kv, head_dim, fa_scale,
                        shared_len as i32, chunk_num_shared as i32, CASCADE_CS_TAIL as i32,
                        stride, fa_idx,
                    )?;
                }

                // DropKV (DFlash2 scheduler slot): stage each session's m Q rows and pre-gate
                // SDP output rows (f32 buffers, every SDP arm above wrote `fa_out`). Inert
                // when the session has no ring.
                for i in 0..n {
                    if let Some(ring) = gpu_caches[i].dropkv_ring.as_mut() {
                        let off = crate::model::dropkv_round::dropkv_tap_elem_offset(i, m, n_heads * head_dim);
                        let (q_p, a_p) = unsafe {
                            (buf.fa_q.as_ptr().add(off) as *const u8, buf.fa_out.as_ptr().add(off) as *const u8)
                        };
                        ring.stage_rows(fa_idx, q_p, false, a_p, false, m)?;
                    }
                }

                // Output projection at M_total (after all per-session SDPs).
                let need_f32_attn_out = !bf16_hidden_valid.get()
                    || buf.hidden_bf16.is_none()
                    || buf.scratch2_bf16.is_none();
                let tier_a = crate::model::layers::attention::fa_apply_gate_and_out_qwen(
                    fa_ref, weights, &mut buf, m_total, gpu, need_f32_attn_out,
                )?;
                if !tier_a {
                    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, total_act);
                }
            }
        }

        // 3. Attn residual + post-attention norm at M_total.
        let rc = if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(ao_bf), Some(s2_bf)) =
                (&buf.hidden_bf16, &buf.attn_out_bf16, &buf.scratch2_bf16)
            {
                unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), ao_bf.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        s2_bf.as_mut_ptr(),
                        m_total as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                let r = unsafe {
                    elementwise::laiath_esimd_add(
                        buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                        total_act as i32,
                    )
                };
                if r != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: attn residual at {il}")); }
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                        buf.scratch2.as_mut_ptr(),
                        m_total as i32, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            let r = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                    total_act as i32,
                )
            };
            if r != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: attn residual at {il}")); }
            bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, total_act);
            bf16_hidden_valid.set(true);
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                    buf.scratch2.as_mut_ptr(),
                    m_total as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, total_act);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: post-attn norm at {il}")); }
        // ADR-007 dense-FFN path (Qwen3.8-27B-Dense) only ever writes/reads
        // the f32 scratch buffers, never the bf16 shadows the MoE path
        // maintains — so the f32 mirror-in must run even when the bf16
        // shadow path is otherwise active (`use_batched_moe_bf16` below).
        let need_f32_mirror_for_moe =
            std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() == Some("0")
            || !bf16_hidden_valid.get()
            // moe_forward_streaming_qwen reads its normed input (including
            // token 0, now used as the predictive-prefetch proxy) from f32
            // `buf.scratch2`; the bf16 path above only writes scratch2_bf16,
            // so scratch2 would be stale for the streaming call otherwise
            // (mirrors decode.rs:1137-1149's identical requirement).
            || moe_streaming
            || layer.dense_mlp.is_some()
            // MiniCPM5 MoE reads its normed input only from f32 `buf.scratch2`.
            || weights.config.expert_gating_sigmoid;
        if need_f32_mirror_for_moe {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, total_act);
            bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, total_act);
        }

        // 4. MoE at M_total.
        let use_batched_moe_bf16 =
            std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() != Some("0");
        if moe_streaming {
            weights.with_decode_expert_cache(|ec| {
                crate::model::layers::moe::moe_forward_streaming_qwen(
                    &layer.moe, weights, &mut buf, m_total, true, gpu, il, ec,
                    &mut ssd_prefetch,
                )
            })?;
            // EXCEPTION — SSD-offload only (decode.rs:1168-1180's identical
            // invariant): when moe_ssd_enabled(), moe_forward_streaming_qwen's
            // scattered dispatch is the SOLE authoritative writer of
            // moe_accum_bf16 (per-step bf16 rounding order). Re-deriving it
            // from f32 here would discard that and revert to a single final
            // round. Scoped strictly to moe_ssd_enabled() so the legacy
            // (non-SSD) expert-offload path keeps the sync.
            let moe_used_bf16 = buf.scratch2_bf16.is_some() && buf.moe_accum_bf16.is_some();
            let ssd_authoritative_bf16 = crate::model::expert_ssd_store::moe_ssd_enabled();
            if moe_used_bf16 && !ssd_authoritative_bf16 {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, total_act);
            }
        } else if use_batched_moe_bf16 {
            let _moe_bf16_guard = MoeBf16IoGuard::new();
            ffn_forward(layer, weights, &mut buf, m_total, gpu, il)?;
            // bf16 path wrote moe_accum_bf16 directly — no sync needed.
            // EXCEPT the dense-FFN path (ADR-007), which only writes the
            // f32 buf.moe_accum regardless of the bf16-shadow guard above;
            // sync it explicitly so downstream residual/cross-layer-fuse
            // code (which assumes moe_accum_bf16 is authoritative here)
            // doesn't read a stale mirror.
            if layer.dense_mlp.is_some() {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, total_act);
            }
        } else {
            ffn_forward(layer, weights, &mut buf, m_total, gpu, il)?;
            bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, total_act);
        }

        // 5. FFN residual: hidden += moe_accum.
        let try_cross_layer_fuse = bf16_hidden_valid.get()
            && il + 1 < weights.n_layers
            && il + 1 < weights.layers.len()
            && buf.scratch_bf16.is_some();
        let rc = if try_cross_layer_fuse {
            if let (Some(h_bf), Some(m_bf), Some(s_bf)) =
                (&buf.hidden_bf16, &buf.moe_accum_bf16, &buf.scratch_bf16)
            {
                let next_idx = if fold_active { (il + 1) % fold_n } else { il + 1 };
                let next_norm = weights.layers[next_idx].attn_norm.as_ptr();
                let r = unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), m_bf.as_ptr(),
                        next_norm, s_bf.as_mut_ptr(),
                        m_total as i32, hidden_size as i32, eps,
                    )
                };
                if r == 0 { skip_next_attn_norm = true; }
                r
            } else { 0 }
        } else if let (Some(h_bf), Some(m_bf)) = (&buf.hidden_bf16, &buf.moe_accum_bf16) {
            unsafe {
                elementwise::laiath_esimd_add_bf16(
                    h_bf.as_ptr(), m_bf.as_ptr(), h_bf.as_mut_ptr(),
                    total_act as i32,
                )
            }
        } else {
            unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
                    total_act as i32,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: FFN residual at {il}")); }
        // DFlash2 real-batching Gap B2 fix: mirror `fast_batched_verify_qwen`'s
        // gated sync (~2797-2804) — a layer with an active tap-capture target
        // needs a fresh f32 mirror even when the unconditional
        // `!bf16_hidden_valid` branch alone wouldn't have produced one.
        let keep_f32_hidden = !bf16_hidden_valid.get()
            || laiath_diag::diag_env!("LAIATH_DUMP_BATCHED_VERIFY").is_ok()
            || EXTRACT_LAYERS.with(|el| {
                el.borrow().as_ref().is_some_and(|layers| layers.contains(&il))
            });
        if keep_f32_hidden {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, total_act);
        }

        // DFlash2 real-batching Gap B1 fix: N-session hidden-state
        // tap-capture (DFlash2's per-session `thc_gpu`), the batched
        // equivalent of the solo path's capture at ~2806-2813.
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    capture_tap_gpu_batched(li, layers.len(), hidden_size, n, m, &buf.hidden);
                }
            }
        });
    }

    // 6. Final output_norm + LM head + argmax over M_total rows.
    let rc = if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
        unsafe {
            elementwise::laiath_esimd_rms_norm_bf16(
                h_bf.as_ptr(), weights.output_norm.as_ptr(), s_bf.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: final output_norm")); }
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);

    // Stash post-output_norm hidden in verify_hidden_batch BEFORE LM head.
    // Each row is hidden_size f32; M_total rows total.
    if want_hidden {
        unsafe {
            let bytes = (m_total * hidden_size * std::mem::size_of::<f32>()) as i64;
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                verify_hidden_batch_ptr as *mut u8,
                buf.scratch.as_ptr() as *const u8,
                bytes,
            );
        }
    }

    // Batched LM head [M_total, hidden] → [M_total, vocab].
    if weights.output_dtype == 2 && weights.output_soa.is_some()
        && (vocab_size % 32) == 0 && (hidden_size % 32) == 0
    {
        if let Some((scales, qs)) = &weights.output_soa {
            let rc = unsafe {
                dequant::laiath_esimd_dpas_gemm_q4_0_soa(
                    scales.as_ptr(), qs.as_ptr(),
                    buf.scratch.as_ptr(), logits_batch_ptr,
                    m_total as i32, vocab_size as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: LM head DPAS failed")); }
        }
    } else {
        let kq_ok = m_total >= 1 && weights.output_kq_soa.is_some()
            && buf.scratch_bf16.is_some();
        if kq_ok {
            // Chunk on m to stay within the 15-row kernel limit.
            let scr_bf = buf.scratch_bf16.as_ref().unwrap().as_ptr();
            let mut row_off = 0usize;
            while row_off < m_total {
                let chunk = (m_total - row_off).min(max_m_kq);
                let rc = unsafe {
                    crate::model::utils::quant_matvec_bf16in_kq_m(
                        weights.output_dtype, &weights.output_kq_soa,
                        scr_bf.add(row_off * hidden_size),
                        logits_batch_ptr.add(row_off * vocab_size),
                        vocab_size as i32, hidden_size as i32, chunk as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: LM head bf16in_kq_m failed")); }
                row_off += chunk;
            }
        } else {
            // Per-row scalar fallback.
            for i in 0..m_total {
                let scr_off_f32 = unsafe { buf.scratch.as_ptr().add(i * hidden_size) };
                let logit_off = unsafe { logits_batch_ptr.add(i * vocab_size) };
                let rc = unsafe {
                    crate::model::utils::quant_matvec(
                        weights.output_dtype, weights.output.as_ptr(),
                        &weights.output_soa,
                        scr_off_f32, logit_off,
                        vocab_size as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: LM head row {i}")); }
            }
        }
    }

    // M_total argmaxes — call the multi-M argmax kernel PER SESSION.
    // Each session's `m` rows occupy a contiguous slice of
    // logits_batch_ptr/argmax_dev_ptr (see per-session result extraction
    // below: argmax_host[i * m + j]). Applying mask_eos per session (rather
    // than a batch-wide OR of mask_eos_flags) prevents a mature session's
    // legitimate EOS from being masked just because a co-batched fresh
    // session (<4 generated tokens) still needs its EOS masked.
    // S3 KD: ONE launch over the m_total rows (was one per session); session
    // i's mask is bit i of `mask_bits` (n <= 64; the kernel clamps the bit
    // index at 63). Per-row result == laiath_argmax_f32_m on that row.
    if n <= 64 {
        let mask_bits: u64 = mask_eos_flags.iter().enumerate()
            .fold(0u64, |acc, (i, &f)| if f { acc | (1u64 << i) } else { acc });
        let rc = unsafe {
            elementwise::laiath_argmax_f32_m_sessmask(
                logits_batch_ptr, vocab_size as i32, eos_id as i32,
                mask_bits, m as i32, argmax_dev_ptr, m_total as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: argmax_f32_m_sessmask failed (rc={rc})")); }
    } else {
        for i in 0..n {
            let mask_i: i32 = if mask_eos_flags[i] { 1 } else { 0 };
            let logits_i = unsafe { logits_batch_ptr.add(i * m * vocab_size) };
            let argmax_i = unsafe { argmax_dev_ptr.add(i * m) };
            let rc = unsafe {
                elementwise::laiath_argmax_f32_m(
                    logits_i, vocab_size as i32, eos_id as i32, mask_i, argmax_i, m as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: argmax_f32_m failed (session {i})")); }
        }
    }

    // D→H argmax: M_total i32.
    let mut argmax_host = vec![0i32; m_total];
    unsafe {
        let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            argmax_host.as_mut_ptr() as *mut u8,
            argmax_dev_ptr as *const u8,
            (m_total * std::mem::size_of::<i32>()) as i64,
        );
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: argmax D→H failed")); }
    }

    // D→H hidden states (M_total × hidden_size f32) when requested.
    let hidden_host_out: Option<Vec<f32>> = if want_hidden {
        let mut buf_h = vec![0f32; m_total * hidden_size];
        unsafe {
            let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                buf_h.as_mut_ptr() as *mut u8,
                verify_hidden_batch_ptr as *const u8,
                (buf_h.len() * std::mem::size_of::<f32>()) as i64,
            );
            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_n_m: hidden D→H failed")); }
        }
        Some(buf_h)
    } else { None };

    // Advance each session's pos by M.
    for s in sessions.iter_mut() {
        s.pos += m;
    }

    // Restore primary cache buffers + caps.
    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = multi_seq_len_saved.max(m_total);
    gpu_caches[0].gdn_ptr_arr_state = Some(gdn_ptr_state);
    gpu_caches[0].gdn_ptr_arr_conv = Some(gdn_ptr_conv);
    gpu_caches[0].gdn_ptr_arr_conv_new = Some(gdn_ptr_conv_new);
    gpu_caches[0].gdn_ptr_arr_cap = cap_needed;
    gpu_caches[0].verify_rows_m = Some(m_total);

    // Build per-session results.
    let mut results: Vec<BatchedVerifyResult> = Vec::with_capacity(n);
    for i in 0..n {
        let next_tokens: Vec<u32> = (0..m)
            .map(|j| argmax_host[i * m + j] as u32)
            .collect();
        let hidden_states: Option<Vec<Vec<f32>>> = hidden_host_out.as_ref().map(|h| {
            (0..m).map(|j| {
                let off = (i * m + j) * hidden_size;
                h[off..off + hidden_size].to_vec()
            }).collect()
        });
        results.push(BatchedVerifyResult { next_tokens, hidden_states });
    }

    // Flush any Candidate slot still pending from this call's prefetch
    // round(s) before `ssd_prefetch` drops — see `flush`'s doc comment on
    // why the worker's own next-round reclaim can't cover the last one.
    if let Some(pf) = ssd_prefetch.as_mut() {
        pf.flush(weights as *const ModelWeights as usize);
    }

    Ok(results)
}

/// C-ROTF verify arm: N sessions, ragged `M_s = tokens_per_session[s].len()` (k = 0 rows as M = 1),
/// ONE rotated forward over `sum M_s` rows (`batched_rot_n_m_qwen`, `RotGdnIo::Verify`), then the
/// per-row argmax. Marks every slot's f32 rows written (C-POOLF) so each session's
/// `rollback_gdn_to_committed` restores its own conv_f32 rows (C-RB). Accept / rollback stay with
/// the caller.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn batched_verify_rot_n_m(
    weights: &ModelWeights,
    tokens_per_session: &[Vec<u32>],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    pool: &mut GdnPertokPool,
    slots: &[usize],
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let n = tokens_per_session.len();
    assert!(n >= 1, "batched_verify_n_sessions_m_qwen requires n >= 1");
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, slots.len());
    let ms: Vec<usize> = tokens_per_session.iter().map(|t| t.len()).collect();
    assert!(ms.iter().all(|&m| m >= 1), "M must be >= 1");
    let rows: usize = ms.iter().sum();
    let vocab_size = weights.vocab_size;
    let hidden_size = weights.hidden_size;

    let _fwd = laiath_kernels::trace::FwdScope::new(&format!(
        "mtp_verify|b={n}|m={}", ms.iter().max().copied().unwrap_or(1)));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpVerify);

    let starts: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
    let toks: Vec<&[u32]> = tokens_per_session.iter().map(|t| t.as_slice()).collect();
    let out = super::batched_rot::batched_rot_n_m_qwen(
        weights, &toks, &starts, gpu_caches, gpu,
        super::batched_rot::RotGdnIo::Verify { pool: &mut *pool, slots }, want_hidden)?;
    // C-POOLF: the forward returned Ok, so every slot's f32 state + conv rows are written.
    for &slot in slots {
        pool.mark_f32_rows_written(slot);
    }

    let primary = &mut *gpu_caches[0];
    if primary.multi_argmax_cap < rows {
        primary.multi_argmax_dev = Some(gpu.alloc::<i32>(rows)?);
        primary.multi_argmax_cap = rows;
    }
    let argmax_dev_ptr = primary.multi_argmax_dev.as_ref().expect("multi_argmax_dev").as_mut_ptr();
    let all_same_mask = mask_eos_flags.iter().all(|&f| f == mask_eos_flags[0]);
    if all_same_mask {
        let rc = unsafe {
            elementwise::laiath_argmax_f32_m(
                out.logits as *const f32, vocab_size as i32, eos_id as i32,
                if mask_eos_flags[0] { 1 } else { 0 }, argmax_dev_ptr, rows as i32)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_rot: argmax_f32_m failed (rc={rc})")); }
    } else {
        // Ragged rows with per-session EOS masks: one argmax launch per session's row block.
        for s in 0..n {
            let row0 = out.cumsum[s] as usize;
            let rc = unsafe {
                elementwise::laiath_argmax_f32_m(
                    out.logits.add(row0 * vocab_size) as *const f32, vocab_size as i32, eos_id as i32,
                    if mask_eos_flags[s] { 1 } else { 0 }, argmax_dev_ptr.add(row0), ms[s] as i32)
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_verify_rot: argmax_f32_m failed (session {s}, rc={rc})")); }
        }
    }
    let mut argmax_host = vec![0i32; rows];
    unsafe {
        let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            argmax_host.as_mut_ptr() as *mut u8,
            argmax_dev_ptr as *const u8,
            (rows * std::mem::size_of::<i32>()) as i64);
        if rc != 0 { return Err(anyhow::anyhow!("batched_verify_rot: argmax D->H failed")); }
    }
    let hidden_host: Option<Vec<f32>> = match out.hidden {
        Some(hp) if want_hidden => {
            let mut h = vec![0f32; rows * hidden_size];
            unsafe {
                let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                    h.as_mut_ptr() as *mut u8, hp as *const u8,
                    (h.len() * std::mem::size_of::<f32>()) as i64);
                if rc != 0 { return Err(anyhow::anyhow!("batched_verify_rot: hidden D->H failed")); }
            }
            Some(h)
        }
        _ => None,
    };

    for (s, sess) in sessions.iter_mut().enumerate() {
        sess.pos += ms[s];
    }

    let mut results: Vec<BatchedVerifyResult> = Vec::with_capacity(n);
    for s in 0..n {
        let row0 = out.cumsum[s] as usize;
        let next_tokens: Vec<u32> = (0..ms[s]).map(|j| argmax_host[row0 + j] as u32).collect();
        let hidden_states = hidden_host.as_ref().map(|h| {
            (0..ms[s]).map(|j| {
                let off = (row0 + j) * hidden_size;
                h[off..off + hidden_size].to_vec()
            }).collect()
        });
        results.push(BatchedVerifyResult { next_tokens, hidden_states });
    }
    Ok(results)
}

/// Result of `fast_batched_verify`: per-token next-token prediction (argmax
/// on-device) plus optional per-token post-output_norm hidden (needed by MTP
/// to seed the next draft round / by DFlash to rebuild target_hidden_concat).
#[cfg(feature = "sycl")]

/// **Batched verify decode**: process M tokens in a single forward pass
/// through every layer (seq_q = M). Reads and writes GPU-resident state in
/// `gpu_cache` (GDN recurrent + FA KV cache). Returns per-position argmax
/// next tokens + optional hiddens.
///
/// This is the speculative-verify counterpart to `decode_step_fast`: same
/// decode pipeline, same optimizations (bf16 activations, bf16 KV cache,
/// GPU argmax, fused add+rms_norm, bf16 GDN path), but with `seq_q = M`
/// throughout — weights stream from DRAM once per layer and amortize across M
/// verify tokens. For M ≥ `QUANT_MATVEC_BATCHED_THRESHOLD` the Q/K/V/output
/// projections dispatch as Q4_0 SOA DPAS GEMM; for small M they fall back to
/// the per-token GEMV loop (still amortizes the KV-cache layer state).
///
/// After the layer loop runs a single DPAS GEMM LM head over [M, vocab] and
/// M argmaxes on-device — saving (M-1) LM-head weight loads (~(M-1)×256 MB)
/// and (M-1) logits D->H copies.
///
/// `session.pos` advances by M on success. `gpu_cache` state is updated
/// in-place. Caller is responsible for rolling state back on rejection.
#[cfg(feature = "sycl")]
pub fn fast_batched_verify_qwen(
    weights: &ModelWeights,
    tokens: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: &mut GpuSessionCache,
    pool: &mut GdnPertokPool,
    slot: usize,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
) -> Result<BatchedVerifyResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::dequant_q4_0 as dequant;

    // Only the multi-row LM head below leaves rows; every earlier return leaves none.
    gpu_cache.verify_rows_m = None;

    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        return inkling2_verify_one(weights, tokens, session, gpu, gpu_cache, eos_id, mask_eos);
    }
    if crate::model::arch_dispatch::is_llama(weights) {
        return Err(crate::model::forward::llama::llama_capability_error("fast_batched_verify"));
    }
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        return Err(crate::model::forward::muse_glimmer::muse_glimmer_capability_error("fast_batched_verify"));
    }
    // One-shot (DSpark sets it just before this call); taken at entry so it never
    // outlives one verify, even on an early return / Err.
    let skip_bf16_resync = std::mem::take(&mut gpu_cache.skip_next_verify_bf16_state_resync);

    // One-shot replay-mode request (DSpark solo loop). Armed only when the
    // f32 carrier + megafuse are available; else the legacy snapshot path runs
    // and `commit_gdn_replay` falls back to `rollback_gdn_to_committed`.
    let replay_requested = std::mem::take(&mut gpu_cache.gdn_replay_next_verify);
    gpu_cache.gdn_replay_armed = false;

    let m = tokens.len();
    assert!(m >= 1, "fast_batched_verify_qwen requires at least 1 token");
    // The replay predicate reads the pool's m_cap / f32 carrier, which the
    // unconditional `pool.ensure_cap` below allocates lazily: grow it first so
    // the very first verify of the process can arm too (idempotent later).
    // `gdn_geometry()` (not `gdn()`): an all-FA model (minicpm5) has no GDN
    // config; its zero geometry is never read since `ensure_cap` returns early
    // on empty `gdn_states`, leaving `m_cap` 0 so replay never arms.
    if replay_requested && m >= 2 {
        let g = weights.config.gdn_geometry();
        pool.ensure_cap(gpu, &gpu_cache.gdn_states, &gpu_cache.gdn_conv_states, m, g.s_k, g.s_v)?;
    }
    // C-BV: a rotated trunk never uses replay (per-token f32 snapshots + snapshot rollback).
    let rotated = weights.hadamard.is_some();
    let replay = replay_requested
        && !rotated
        && m >= 2
        && pool.m_cap() >= m
        && pool.use_f32_state(gpu_cache.gdn_states.len())
        && !gpu_cache.gdn_states_bf16.is_empty()
        && crate::model::layers::gdn::verify_megafuse_enabled();
    if replay {
        let g = weights.config.gdn();
        gpu_cache.ensure_gdn_replay_bufs(gpu, pool.m_cap(), g.n_v_heads, g.n_qk_heads, g.s_k, g.s_v)?;
    }
    gpu_cache.gdn_replay_armed = replay;
    assert!(
        slot < pool.slots(),
        "fast_batched_verify_qwen: pool slot {slot} out of bounds for pool sized {} slots",
        pool.slots()
    );

    // G2 (perf-visibility #606): MTP verify forward, single-session (b=1), M=k+1
    // tokens. Set before the m==1 short-circuit so even the degenerate case is
    // tagged (it routes to decode_step_fast which carries its own scope).
    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("mtp_verify|b=1|m={m}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::MtpVerify);

    // M == 1: identical to decode_step_fast. Short-circuit.
    if m == 1 {
        let r = decode_step_fast(
            weights, tokens[0], session, gpu, Some(gpu_cache),
            eos_id, mask_eos, want_hidden,
        )?;
        return Ok(BatchedVerifyResult {
            next_tokens: vec![r.next_token],
            hidden_states: r.hidden_state.map(|h| vec![h]),
        });
    }

    // C-BV: route of a rotated verify (M >= 2). Computed AFTER ensure_cap (RT-22).
    let mut rot_batched = false;
    if rotated {
        let g = weights.config.gdn_geometry();
        let ensured = pool.ensure_cap(
            gpu, &gpu_cache.gdn_states, &gpu_cache.gdn_conv_states, m, g.s_k, g.s_v,
        );
        let pool_rows_ok = ensured.is_ok() && pool.m_cap() >= m;
        let f32_state_ok = pool.use_f32_state(gpu_cache.gdn_states.len());
        let dropkv = gpu_cache.dropkv_ring.is_some();
        let seq_env = std::env::var("LAIATH_ROT_VERIFY_SEQ").ok().as_deref() == Some("1");
        let route = rot_verify_route(seq_env, pool_rows_ok, f32_state_ok, dropkv);
        rot_verify_note(route);
        match route {
            RotVerifyRoute::Batched => rot_batched = true,
            RotVerifyRoute::Seq(RotSeqReason::DropKv) => {
                return Err(anyhow::anyhow!(
                    "rotated verify: dropkv eviction is not supported on the sequential route"));
            }
            RotVerifyRoute::Seq(_) => {
                return rot_verify_seq(
                    weights, tokens, session, gpu, gpu_cache, eos_id, mask_eos, want_hidden,
                );
            }
        }
    }
    // RI + decode-order guards (DSpine precedent): entered before the first layer,
    // dropped after the LM head. Early `?` returns drop them too.
    let rot_guards = if rot_batched {
        Some((RowInvariantMultiM::enter(), DecodeOrderM::enter()))
    } else {
        None
    };

    // =====================================================================
    // TRUE SINGLE-PASS MULTI-M DECODE.
    //
    // Mirrors decode_step_fast's kernel pipeline but with seq_q = M through
    // every layer. Per explicit user directive, this MUST NOT
    // loop over `decode_step_impl` / `decode_step_fast`. Kernels without a
    // true seq_q>1 variant (bf16 GDN fused-4-proj, conv1d_decode_silu,
    // ESIMD single-Q SDP) are called via tight inner M loops passing
    // per-token pointer offsets into the shared [M, hidden] scratch.
    // =====================================================================

    let pos_start = session.pos;
    let seq_k_final = pos_start + m;
    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let kv_stride = n_kv * head_dim;
    let fa_scale = 1.0 / (head_dim as f32).sqrt();
    let n = m * hidden_size;
    let eps = 1e-6_f32;

    assert!(pos_start > 0, "fast_batched_verify_qwen requires a prefilled session");
    assert!(seq_k_final <= session.max_context,
        "context overflow: {} > {}", seq_k_final, session.max_context);

    // Lazily grow the persistent verify scratch buffers to hold M rows.
    if gpu_cache.verify_batch_cap < m {
        let hb = gpu.alloc::<f32>(m * hidden_size)?;
        let lb = gpu.alloc::<f32>(m * vocab_size)?;
        crate::memtrace_alloc!(scope = "session_scratch.verify_hidden_batch", bytes = hb.size_bytes(), device = "gpu");
        crate::memtrace_alloc!(scope = "session_scratch.verify_logits_batch", bytes = lb.size_bytes(), device = "gpu");
        gpu_cache.verify_hidden_batch = Some(hb);
        gpu_cache.verify_logits_batch = Some(lb);
        gpu_cache.verify_batch_cap = m;
    }
    // Lazily grow per-layer GDN + conv per-token state scratch. Allocated
    // unconditionally — independent of LAIATH_FAST_ROLLBACK, which only
    // selects the rollback COMMIT strategy (cheap D→D memcpy from these
    // snapshots vs. the legacy checkpoint+replay path in generate.rs), not
    // whether the snapshots exist. Gating this alloc on that flag used to
    // make solo silently fall back to the bf16-carrier GDN recurrence
    // whenever LAIATH_FAST_ROLLBACK=0, while `batched_verify_n_sessions_m_qwen`
    // (which has no legacy-rollback fallback to gate on) always allocated and
    // always got the f32 carrier — a solo/batched divergence of the same
    // shape as #964. Matches batched's unconditional call; perf-neutral
    // (these buffers are wanted for the f32-carrier precision match to AR
    // regardless of which rollback commit strategy is used).
    let gdn_cfg_pertok = weights.config.gdn_geometry(); // all-FA safe, see above
    pool.ensure_cap(
        gpu, &gpu_cache.gdn_states, &gpu_cache.gdn_conv_states,
        m, gdn_cfg_pertok.s_k, gdn_cfg_pertok.s_v,
    )?;
    let logits_batch_ptr = gpu_cache.verify_logits_batch.as_ref()
        .expect("verify_logits_batch must be allocated").as_mut_ptr();

    // Allocate / reuse the M-row ScratchBuffers on gpu_cache. Allocating a
    // fresh one per call is ~10ms of gpu.alloc on UMA; pin and reuse.
    if gpu_cache.batched_seq_len != m {
        gpu_cache.scratch_batched = Some(ScratchBuffers::alloc_soa(gpu, m, 1, weights)?);
        gpu_cache.batched_seq_len = m;
    }
    let mut buf = gpu_cache.scratch_batched.take()
        .expect("scratch_batched must be allocated");

    // Cross-layer predictive-prefetch worker (mirrors decode_step_fast's
    // per-call construction). `moe_forward_streaming_qwen` is called below
    // with `is_streaming_step=true`, so this now actively fires once per
    // layer per verify step (t==0 proxy over this function's seq_len = m > 1,
    // since m==1 short-circuits to decode_step_fast above).
    // Gated on SSD offload being on at all (not on predict-prefetch), so the
    // evict thread keeps free_list topped up even with predict-prefetch off —
    // see decode.rs's identical call site for the full rationale.
    let mut ssd_prefetch: Option<crate::model::layers::moe_qwen::SsdPrefetchState> =
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            let pf = crate::model::layers::moe_qwen::SsdPrefetchState::new();
            // Token-boundary evict trigger (P3): see decode.rs's identical
            // call site.
            if crate::model::expert_ssd_store::ssd_pool_evict_thread_enabled() {
                pf.try_evict(weights as *const ModelWeights as usize);
            }
            Some(pf)
        } else {
            None
        };

    // Upload position IDs [pos_start, pos_start+1, ..., pos_start+M-1].
    // M-RoPE (Phase 3, image-support epic): verify never introduces new
    // image tokens, so all 3 axes are identical —
    // `pos_start + session.mrope_position_delta + i` (mirrors
    // transformers' decode-time `position_ids = cache_position +
    // rope_deltas`). When no image was ever prefilled,
    // `mrope_position_delta == 0` so this is exactly `pos_start+i`,
    // bit-identical to today (regression guard).
    let mrope_base = pos_start as i64 + session.mrope_position_delta;
    let flat_pos: Vec<i32> = (0..m as i64).map(|i| (mrope_base + i) as i32).collect();
    let positions: Vec<i32> = [flat_pos.clone(), flat_pos.clone(), flat_pos].concat();
    buf.positions.copy_from_host(&positions)?;

    // Token embeddings for M tokens (dtype-aware).
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, tokens, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), n);
    buf.hidden.copy_from_host(&hidden_host)?;

    // hidden_bf16 is NOT seeded from raw embedding (Q4_0 small-value rounding
    // causes rms_norm denominator divergence — same invariant as
    // decode_step_impl). First layer's attn_norm uses f32 path; residual add
    // seeds the bf16 shadow.
    let bf16_hidden_valid = std::cell::Cell::new(false);
    // Cross-layer residual+norm fuse: when the MoE residual add at layer il
    // can be fused with layer (il+1)'s attn_norm (via
    // laiath_fused_add_rms_norm_bf16), we set skip_next_attn_norm=true and
    // avoid the redundant rms_norm at the top of the next iteration. This
    // mirrors decode_step_fast's layer-loop pattern exactly, eliminating one
    // kernel launch per layer boundary.
    let mut skip_next_attn_norm = false;
    let fold_n = weights.layers.len();
    // Alias-to-`layers[il % fold_n]` ONLY under the LAIATH_DEBUG_FOLD_LAYERS
    // perf hack (`weights.fold_mode`). A partial cache (offload mode) also
    // has `fold_n < n_layers` but must fall through to on-demand
    // `load_layer`, not alias — aliasing an FA layer onto a cached GDN
    // layer panics in `gdn_state`. See ModelWeights::fold_mode.
    let fold_active = weights.fold_mode && fold_n > 0;

    // S1 quality §C-SCOPE: every MoE call of this m >= 2 verify forward runs inside the scope
    // (dropped at function end), so the MiniCPM5 offload arm sees verify rows.
    let _mc5_verify_scope = crate::model::expert_prefetch::Mc5VerifyScope::enter();

    for il in 0..weights.n_layers {
        // Same "offloaded beyond resident range" concept decode.rs uses
        // (weights.layers only holds resident layers): SSD-enabled always
        // streams; legacy expert-offload (no SSD) also streams once past
        // the resident range, mirroring decode.rs:259-262.
        let eo_enabled = weights.decode_expert_offload_enabled();
        let expert_offload = eo_enabled && il >= weights.layers.len();
        let moe_streaming = expert_offload
            || crate::model::expert_ssd_store::moe_ssd_enabled();
        // The `None` initializer is only ever overwritten (never read) on the
        // offload branch below, but the binding must live here (not just in
        // that branch) so `layer`'s borrow from `Some(map)` is valid across
        // the whole if/else — an unavoidable false-positive dead-store.
        #[allow(unused_assignments)]
        let mut resident_guard: Option<std::sync::MutexGuard<'_, std::collections::HashMap<usize, LayerWeights>>> = None;
        let owned_layer;
        let layer: &LayerWeights = if fold_active {
            &weights.layers[il % fold_n]
        } else if il < weights.layers.len() {
            &weights.layers[il]
        } else if moe_streaming {
            // Build-once resident, expert-skipped layer (decode.rs:269-283):
            // only the non-expert weights are uploaded/SOA-converted; routed
            // experts are served by the ExpertCache / HostSoaPool instead of
            // reloading the full 256-expert SOA plane every call.
            {
                let mut map = weights.decode_resident_layers.lock().unwrap();
                if !map.contains_key(&il) {
                    gpu.sync();
                    let l = weights.build_decode_resident_layer(il, gpu)?;
                    map.insert(il, l);
                }
                resident_guard = Some(map);
            }
            resident_guard.as_ref().unwrap().get(&il).unwrap()
        } else {
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        // --- 1. attn_norm on M rows. bf16 in/out once shadow is valid. ---
        //
        // skip_next_attn_norm short-circuits this: the previous layer's
        // fused MoE-add + next-layer-norm already wrote scratch_bf16 with
        // the normalized value, so we skip this call entirely (bit-identical
        // math to decode_step_fast's cross-layer fuse path).
        let rc = if skip_next_attn_norm {
            skip_next_attn_norm = false;
            // scratch_bf16 already holds rms_norm(hidden, layer.attn_norm).
            // Sync to f32 scratch for GDN/FA consumers.
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, n);
            0
        } else if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
                unsafe {
                    elementwise::laiath_esimd_rms_norm_bf16(
                        h_bf.as_ptr(), layer.attn_norm.as_ptr(), s_bf.as_mut_ptr(),
                        m as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                        m as i32, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    m as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, n);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: attn_norm failed at layer {il}")); }
        // GDN/FA bf16 fast paths read `scratch_bf16` directly; f32 `scratch`
        // is only consumed by fallback paths. At steady state (bf16 shadow
        // valid), the skip_next_attn_norm branch above ALREADY synced
        // scratch if needed — the unconditional sync here is redundant.
        // Guard keeps it for first-layer warmup and the f32 fallback case.
        let keep_f32_scratch = !bf16_hidden_valid.get()
            || rot_batched
            || laiath_diag::diag_env!("LAIATH_DUMP_BATCHED_VERIFY").is_ok();
        if keep_f32_scratch {
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, n);
        }

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                // --- 2a. GDN — single-pass multi-M bf16 path. ---
                // Mirrors decode_step_fast's bf16 GDN (numerical behavior
                // identical to M sequential single-token bf16 GDN steps).
                // Projections bf16-in→bf16-out via quant_matvec_bf16 per
                // token; conv1d_decode_silu_bf16 + qkv_split_expand_bf16
                // tight M-loops; recurrence kernel gated_delta_net_bf16 ONE
                // call with n_tokens=M.
                let gdn_ref = layer.gdn.as_ref().unwrap();
                let gdn_idx = gpu_cache.sub_idx(il);

                // CB Phase 3 lazy back-sync: ensure f32 mirror is fresh
                // before swapping into the kernel's state buffer. No-op
                // when the bf16 shadow has not been written by a prior
                // batched-N decode step.
                gpu_cache.flush_gdn_f32_shadow();

                // Swap BOTH the f32 and bf16 state shadows into the scratch
                // slots so both code paths (bf16 fast path + f32 fallback)
                // have their state available.
                std::mem::swap(&mut buf.gdn_state, &mut gpu_cache.gdn_states[gdn_idx]);
                std::mem::swap(&mut buf.conv_state_gpu, &mut gpu_cache.gdn_conv_states[gdn_idx]);
                if !gpu_cache.gdn_states_bf16.is_empty() {
                    if let Some(ref mut s) = buf.gdn_state_bf16 {
                        std::mem::swap(s, &mut gpu_cache.gdn_states_bf16[gdn_idx]);
                    }
                    if let Some(ref mut s) = buf.conv_state_gpu_bf16 {
                        std::mem::swap(s, &mut gpu_cache.gdn_conv_states_bf16[gdn_idx]);
                    }
                }

                // Per-token state snapshots for cheap rollback on spec-decode
                // rejection. Gated on LAIATH_FAST_ROLLBACK=1 and pertok cap
                // having been pre-allocated in fast_batched_verify.
                // ADR-018 Change A: gate on the CONV snapshot, not the bf16
                // state snapshot. `rollback_gdn_to_committed` restores conv
                // from `gdn_conv_states_pertok_bf16` unconditionally
                // (`session_cache.rs:3391`), so the conv snapshot must be
                // written on every verify call. The bf16 state snapshot is now
                // only allocated when the f32-carrier verify kernel is
                // unavailable, and is passed as an inner `Option`.
                let pertok_snap = if pool.m_cap() >= m
                    && pool.n_gdn() > gdn_idx
                {
                    Some((
                        if pool.bf16_state_present(gpu_cache.gdn_states.len()) {
                            Some(pool.state_bf16_mut_ptr(gdn_idx, slot))
                        } else {
                            None
                        },
                        pool.conv_bf16_mut_ptr(gdn_idx, slot),
                    ))
                } else {
                    None
                };
                // #819 parity: f32 per-token GDN state snapshot for the
                // f32-carrier verify kernel. When present, the recurrence keeps
                // the state f32 across the M verify tokens (matching AR) and
                // rollback restores the f32 shadow bit-exactly. Read the
                // slot-offset pointer directly from the pool.
                let pertok_snap_f32 = if !replay
                    && pool.m_cap() >= m
                    && pool.use_f32_state(gpu_cache.gdn_states.len())
                    && pool.n_gdn() > gdn_idx
                {
                    Some(pool.state_f32_mut_ptr(gdn_idx, slot))
                } else {
                    None
                };
                // Replay mode: no f32 snapshots; the final state goes to
                // `gdn_states_next[gdn_idx]` and q/k/v/g/beta are retained per
                // layer for the commit's partial-accept replay. Raw pointers
                // are taken before the call (borrowck); the buffers outlive it.
                let replay_io = if replay {
                    let rb = gpu_cache.gdn_replay_buf.as_ref().expect("replay bufs ensured");
                    Some(crate::model::layers::gdn::GdnReplayIo {
                        state_out: gpu_cache.gdn_states_next[gdn_idx].as_mut_ptr(),
                        q: rb.q[gdn_idx].as_mut_ptr(),
                        k: rb.k[gdn_idx].as_mut_ptr(),
                        v: rb.v[gdn_idx].as_mut_ptr(),
                        g: rb.g[gdn_idx].as_mut_ptr(),
                        beta: rb.beta[gdn_idx].as_mut_ptr(),
                    })
                } else {
                    None
                };
                // Verify multi-M: skip the helper's internal bf16->f32
                // sync when AR steady-state holds. The post-attn-norm
                // reads `attn_out_bf16` via the fused kernel.
                let gdn_need_f32_attn_out = !bf16_hidden_valid.get()
                    || buf.hidden_bf16.is_none()
                    || buf.scratch2_bf16.is_none();
                if rot_batched {
                    // C-PCONV: rotated GDN entry; f32 per-token state + conv rows go
                    // straight into the pool (no bf16 snapshots on this route).
                    crate::model::layers::gdn::gdn_forward_batched_decode_rot(
                        gdn_ref, weights, &mut buf, m, gpu, il,
                        pool.state_f32_mut_ptr(gdn_idx, slot),
                        pool.conv_f32_mut_ptr(gdn_idx, slot),
                    )?;
                } else {
                    gdn_forward_batched_decode(gdn_ref, weights, &mut buf, m, gpu, il, pertok_snap, pertok_snap_f32, replay_io.as_ref(), gdn_need_f32_attn_out)?;
                }

                // Swap state back. (conv_state_gpu may have been
                // std::mem::swap'd with conv_state_new inside the helper; the
                // final state is in whichever slot is now in `buf.conv_*`.)
                std::mem::swap(&mut buf.gdn_state, &mut gpu_cache.gdn_states[gdn_idx]);
                std::mem::swap(&mut buf.conv_state_gpu, &mut gpu_cache.gdn_conv_states[gdn_idx]);
                if !gpu_cache.gdn_states_bf16.is_empty() {
                    if let Some(ref mut s) = buf.gdn_state_bf16 {
                        std::mem::swap(s, &mut gpu_cache.gdn_states_bf16[gdn_idx]);
                    }
                    if let Some(ref mut s) = buf.conv_state_gpu_bf16 {
                        std::mem::swap(s, &mut gpu_cache.gdn_conv_states_bf16[gdn_idx]);
                    }
                }

                // Keep the f32 and bf16 GDN state shadows coherent.
                //   * f32-carrier verify (pertok_snap_f32=Some): the kernel wrote
                //     the CANONICAL final state into the f32 `gdn_states` shadow.
                //     Sync f32 -> bf16 so bf16 consumers stay valid (do NOT clobber
                //     the good f32 with the stale bf16 shadow).
                //   * legacy bf16-carrier verify: the kernel wrote bf16; re-expand
                //     bf16 -> f32 so f32 consumers (radix snapshot / M=1 fallback)
                //     read matching state.
                // Conv state is bf16-carrier in both paths, so always bf16 -> f32.
                if !gpu_cache.gdn_states_bf16.is_empty() {
                    let n_state = gpu_cache.gdn_states[gdn_idx].len();
                    let n_conv = gpu_cache.gdn_conv_states[gdn_idx].len();
                    unsafe {
                        if replay {
                            // Replay mode: the commit (`commit_gdn_replay`) owns the
                            // state + bf16 shadow; a bf16->f32 copy here would clobber
                            // the pre-verify f32 state the replay needs.
                        } else if pertok_snap_f32.is_some() || rot_batched {
                            // DSpark: rollback_gdn_to_committed re-derives the bf16
                            // shadow right after verify; this copy is dead there.
                            if !skip_bf16_resync {
                                elementwise::laiath_esimd_f32_to_bf16_copy(
                                    gpu_cache.gdn_states[gdn_idx].as_ptr(),
                                    gpu_cache.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                                    n_state as i32,
                                );
                            }
                        } else {
                            elementwise::laiath_esimd_bf16_to_f32_copy(
                                gpu_cache.gdn_states_bf16[gdn_idx].as_ptr(),
                                gpu_cache.gdn_states[gdn_idx].as_mut_ptr(),
                                n_state as i32,
                            );
                        }
                        if rot_batched {
                            // RT-37: the f32 conv is canonical on the rotated route
                            // (no bf16->f32 resync); write the bf16 shadow from it,
                            // one device launch per GDN layer, after the swap-back.
                            elementwise::laiath_esimd_f32_to_bf16_copy(
                                gpu_cache.gdn_conv_states[gdn_idx].as_ptr(),
                                gpu_cache.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(),
                                n_conv as i32,
                            );
                        } else {
                            elementwise::laiath_esimd_bf16_to_f32_copy(
                                gpu_cache.gdn_conv_states_bf16[gdn_idx].as_ptr(),
                                gpu_cache.gdn_conv_states[gdn_idx].as_mut_ptr(),
                                n_conv as i32,
                            );
                        }
                    }
                }

                // attn_out_bf16 is populated by the bf16 output projection
                // inside the helper; the fused add+rms_norm below reads it.
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                // --- 2b. FA — single-pass multi-M. ---
                // Q+gate / K / V projections batch at seq=M via DPAS GEMM
                // (quant_matvec_batched). RoPE/norm all take seq_len=M.
                // KV cache write: M single-slot calls writing into
                // gpu_cache.fa_kv_k_bf16[fa_idx] at positions pos_start+i.
                // SDP: ESIMD single-Q kernel called M times with per-pos Q
                // offset + per-pos causal attend_len — this is the fastest
                // path on Xe2 until seq_q>1 ESIMD SDP lands.
                let fa_ref = layer.fa.as_ref().unwrap();
                let fa_idx = gpu_cache.sub_idx(il);

                fa_forward_kv_only_batched(fa_ref, weights, &mut buf, m, gpu)?;

                // P2.3-d — paged write path mirrors decode_step_impl:
                // scatter-write the M new K/V rows into the shared pool
                // via `_bf16_paged_m`.
                let page_size_i32 = gpu_cache.page_size as i32;
                let blocks_per_session_i32 =
                    session.max_context.div_ceil(gpu_cache.page_size) as i32;
                let (paged_k_dst, paged_v_dst, paged_bt) = {
                    let (k, v) = if let Some(backing) = gpu_cache.fa_backing.as_ref() {
                        (backing.k_mut_ptr(fa_idx), backing.v_mut_ptr(fa_idx))
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    let bt = gpu_cache.fa_block_tables_dev.as_ref()
                        .expect("paged: fa_block_tables_dev set")
                        [fa_idx].as_ptr();
                    (k, v, bt)
                };

                let is_tq_paged_v = gpu_cache.kv_format.is_turboquant()
                    && !gpu_cache.tq_skip_layers.contains(&fa_idx)
                    && gpu_cache.fa_backing_tq.is_some();
                let tq_key_fp8 = gpu_cache.kv_format.tq_key_is_fp8();
                if is_tq_paged_v {
                    let tq_backing = gpu_cache.fa_backing_tq.as_ref().unwrap();
                    for t in 0..m {
                        let abs_pos = (pos_start + t) as i32;
                        let k_src = unsafe { buf.fa_k.as_ptr().add(t * kv_stride) };
                        let v_src = unsafe { buf.fa_v.as_ptr().add(t * kv_stride) };
                        let rc = if tq_key_fp8 {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8_paged(
                                    k_src, tq_backing.k_mut_ptr(fa_idx),
                                    tq_backing.k_scale_mut_ptr(fa_idx), paged_bt,
                                    blocks_per_session_i32, page_size_i32,
                                    abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            }
                        } else {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_paged(
                                    k_src, tq_backing.k_mut_ptr(fa_idx),
                                    tq_backing.k_scale_mut_ptr(fa_idx), paged_bt,
                                    blocks_per_session_i32, page_size_i32,
                                    abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            }
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: TQ K compress failed")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_compress_values_paged(
                                v_src, tq_backing.v_mut_ptr(fa_idx),
                                tq_backing.v_scale_mut_ptr(fa_idx), paged_bt,
                                blocks_per_session_i32, page_size_i32,
                                abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: TQ V compress failed")); }
                    }
                } else if gpu_cache.kv_format == laiath_cache::KvFormat::OscarInt2
                    && gpu_cache.fa_backing_oscar.is_some()
                {
                    // #528 STAGE 2 — OSCAR INT2 write for the M verify tokens
                    // (compress each row into the paged INT2 pool, mirroring
                    // the TQ per-token loop). Enables OSCAR + MTP-verify.
                    let osc = gpu_cache.fa_backing_oscar.as_ref().unwrap();
                    for t in 0..m {
                        let abs_pos = (pos_start + t) as i32;
                        let k_src = unsafe { buf.fa_k.as_ptr().add(t * kv_stride) };
                        let v_src = unsafe { buf.fa_v.as_ptr().add(t * kv_stride) };
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress_paged(
                                k_src, gpu_cache.fa_oscar_rot_k[fa_idx].as_ptr(),
                                osc.k_mut_ptr(fa_idx), osc.k_scale_mut_ptr(fa_idx),
                                paged_bt, page_size_i32, abs_pos,
                                n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: OSCAR K compress failed")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress_paged(
                                v_src, gpu_cache.fa_oscar_rot_v[fa_idx].as_ptr(),
                                osc.v_mut_ptr(fa_idx), osc.v_scale_mut_ptr(fa_idx),
                                paged_bt, page_size_i32, abs_pos,
                                n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: OSCAR V compress failed")); }
                    }
                } else if !paged_k_dst.is_null() {
                    let rc = unsafe {
                        elementwise::laiath_kv_write_pos_bf16_paged_m(
                            paged_k_dst, paged_bt,
                            0 /* fa_layer_rank — per-layer pool pre-offset */,
                            blocks_per_session_i32, page_size_i32,
                            pos_start as i32, kv_stride as i32, m as i32,
                            buf.fa_k.as_ptr(),
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: paged K write (multi-M) failed")); }
                    let rc = unsafe {
                        elementwise::laiath_kv_write_pos_bf16_paged_m(
                            paged_v_dst, paged_bt,
                            0 /* fa_layer_rank */,
                            blocks_per_session_i32, page_size_i32,
                            pos_start as i32, kv_stride as i32, m as i32,
                            buf.fa_v.as_ptr(),
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: paged V write (multi-M) failed")); }
                } else {
                    // TQ skip-layer on paged — fa_backing is None, skip bf16 write
                }

                // Decode SDP: dispatch ladder bf16 ESIMD → chunked → scalar → f32.
                let is_tq_paged_sdp = gpu_cache.kv_format.is_turboquant()
                    && !gpu_cache.tq_skip_layers.contains(&fa_idx)
                    && gpu_cache.fa_backing_tq.is_some();
                if is_tq_paged_sdp && tq_key_fp8 {
                    // k8v4 (FP8 keys): no fused LGRF. Decompress FP8 K + 4-bit V
                    // [0..seq_k_final) → contiguous bf16 scratch, then bf16 SDP
                    // via the synthetic single-block table (page_size = seq_k).
                    let tq_backing = gpu_cache.fa_backing_tq.as_ref().unwrap();
                    let scratch = gpu_cache.tq_scratch_bf16.as_ref().expect(
                        "fast_batched_verify_qwen: k8v4 tq_scratch_bf16 missing — enable_turboquant not called");
                    let half = seq_k_final * kv_stride;
                    let k_scratch = scratch.as_mut_ptr();
                    let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                    let rc = unsafe {
                        laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8_paged(
                            tq_backing.k_ptr(fa_idx), tq_backing.k_scale_ptr(fa_idx), paged_bt,
                            k_scratch, blocks_per_session_i32, page_size_i32,
                            0, seq_k_final as i32, n_kv as i32, head_dim as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: TQ-FP8 K decompress rc={rc} fa_idx={fa_idx}")); }
                    let rc = unsafe {
                        laiath_kernels::turboquant::laiath_turboquant_decompress_values_paged(
                            tq_backing.v_ptr(fa_idx), tq_backing.v_scale_ptr(fa_idx), paged_bt,
                            v_scratch, std::ptr::null(),
                            blocks_per_session_i32, page_size_i32,
                            0, seq_k_final as i32, n_kv as i32, head_dim as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: TQ-FP8 V decompress rc={rc} fa_idx={fa_idx}")); }
                    let bt0 = gpu_cache.tq_sdp_block_table.as_ref()
                        .expect("k8v4 implies tq_sdp_block_table set").as_ptr();
                    crate::model::layers::attention::fa_decode_sdp_with_paging(
                        buf.fa_q.as_ptr(), k_scratch as *const u16, v_scratch as *const u16,
                        std::ptr::null(), std::ptr::null(),
                        buf.fa_out.as_mut_ptr(),
                        buf.sdp_part_out.as_mut_ptr(),
                        buf.sdp_part_max.as_mut_ptr(),
                        buf.sdp_part_lse.as_mut_ptr(),
                        true, m, seq_k_final,
                        n_heads, n_kv, head_dim, fa_scale, pos_start,
                        k_scratch as *const u16, v_scratch as *const u16, bt0,
                        seq_k_final as i32, fa_idx as i32,
                        /*window_len*/ 0,
                    )?;
                } else if is_tq_paged_sdp {
                    // TQ paged path:
                    //   (1) Try fused-dequant SDP — consumes packed K/V
                    //       directly inside the V2 LGRF kernel. No scratch
                    //       round-trip. sp_blk = cs (no SLM) — enables
                    //       step-2 cooperative dequant. CS ladder from
                    //       2026-05-28 sweep (see batched_verify_n
                    //       site for the same comment).
                    //   (2) Fallback: decompress → bf16 scratch → bf16 SDP
                    //       if the fused kernel returns 1 (shape miss).
                    let tq_backing = gpu_cache.fa_backing_tq.as_ref().unwrap();
                    let attend_len = seq_k_final as i32;
                    let cs_v2 = if attend_len <= 4096 { 128 }
                        else if attend_len <= 8192 { 256 }
                        else if attend_len <= 24000 { 512 }
                        else if attend_len <= 48000 { 1024 }
                        else { 2048 };
                    let chunk_num_v2 = (attend_len + cs_v2 - 1) / cs_v2;
                    let qhpt = match m { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 };
                    let sp_blk_v2 = cs_v2;  // no SLM, step-2 coop dequant ON
                    // Production shape (Qwen3.6 FA, m∈[1,4], chunk_num_v2≤64).
                    // Anything else is unsupported — fail loudly rather than
                    // fall back to the legacy decompress path (#481).
                    if !(m >= 1 && m <= 4 && chunk_num_v2 <= 64
                        && n_heads == 16 && n_kv == 2 && head_dim == 256)
                    {
                        return Err(anyhow::anyhow!(
                            "verify multi-M: TQ paged shape mismatch \
                             (m={m}, n_heads={n_heads}, n_kv={n_kv}, \
                             head_dim={head_dim}, chunk_num_v2={chunk_num_v2})",
                        ));
                    }
                    let fused_rc = unsafe {
                        laiath_kernels::attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                            buf.fa_q.as_ptr(), buf.fa_out.as_mut_ptr(),
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            m as i32, attend_len,
                            n_heads as i32, n_kv as i32, head_dim as i32,
                            fa_scale, pos_start as i32,
                            qhpt, sp_blk_v2, cs_v2,
                            tq_backing.k_ptr(fa_idx),
                            tq_backing.v_ptr(fa_idx),
                            tq_backing.k_scale_ptr(fa_idx),
                            tq_backing.v_scale_ptr(fa_idx),
                            gpu_cache.tq_key_centroids.as_ref().unwrap().as_ptr(),
                            std::ptr::null(),
                            paged_bt,
                            page_size_i32,
                            fa_idx as i32,
                        )
                    };
                    if fused_rc != 0 {
                        return Err(anyhow::anyhow!(
                            "verify multi-M: TQ fused SDP kernel rc={fused_rc} \
                             at fa_idx={fa_idx}",
                        ));
                    }
                } else if gpu_cache.kv_format == laiath_cache::KvFormat::OscarInt2
                    && gpu_cache.fa_backing_oscar.is_some()
                    && std::env::var("LAIATH_OSCAR_FUSED_DECODE").as_deref() == Ok("1")
                {
                    // #528 STAGE 2 — OSCAR fused multi-query causal SDP for
                    // the M verify tokens: reads packed INT2 directly (one
                    // kernel, no decompress→scratch→SDP). Row r attends
                    // causally to [0..pos_start+r]. Parity vs CPU fused ref
                    // (oscar_fused_mq_causal_matches_cpu_reference).
                    let osc = gpu_cache.fa_backing_oscar.as_ref().unwrap();
                    let rc = unsafe {
                        laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf_mq(
                            buf.fa_q.as_ptr(), buf.fa_out.as_mut_ptr(),
                            osc.k_ptr(fa_idx), osc.v_ptr(fa_idx),
                            osc.k_scale_ptr(fa_idx), osc.v_scale_ptr(fa_idx),
                            gpu_cache.fa_oscar_rot_k[fa_idx].as_ptr(),
                            gpu_cache.fa_oscar_rot_v[fa_idx].as_ptr(),
                            paged_bt, page_size_i32,
                            m as i32, seq_k_final as i32, pos_start as i32,
                            n_heads as i32, n_kv as i32, head_dim as i32,
                            fa_scale, 0,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("verify multi-M: OSCAR fused mq rc={rc} fa_idx={fa_idx}")); }
                } else {
                // Paged bf16: pass kv_pool pointers + block_table.
                let (kk_bf16, kv_bf16): (*const u16, *const u16) = (std::ptr::null(), std::ptr::null());
                let (kk_f32, kv_f32): (*const f32, *const f32) = (std::ptr::null(), std::ptr::null());
                let (paged_k_read, paged_v_read, paged_bt_read, paged_ps) = (
                    paged_k_dst as *const u16,
                    paged_v_dst as *const u16,
                    paged_bt,
                    page_size_i32,
                );
                crate::model::layers::attention::fa_decode_sdp_with_paging(
                    buf.fa_q.as_ptr(), kk_bf16, kv_bf16, kk_f32, kv_f32,
                    buf.fa_out.as_mut_ptr(),
                    buf.sdp_part_out.as_mut_ptr(),
                    buf.sdp_part_max.as_mut_ptr(),
                    buf.sdp_part_lse.as_mut_ptr(),
                    gpu_cache.kv_is_bf16, m, seq_k_final,
                    n_heads, n_kv, head_dim, fa_scale, pos_start,
                    paged_k_read, paged_v_read, paged_bt_read,
                    paged_ps, fa_idx as i32,
                    /*window_len*/ 0,
                )?;
                }

                // DropKV tap (AR C-7): stage the m verify rows (pre-gate SDP out, post-norm/RoPE Q);
                // the caller commits only the accepted rows via `commit_staged`. Single f32 dtype here.
                if let Some(ring) = gpu_cache.dropkv_ring.as_mut() {
                    ring.stage_rows(fa_idx, buf.fa_q.as_ptr() as *const u8, false,
                        buf.fa_out.as_ptr() as *const u8, false, m)?;
                }

                // Gate + output projection. Tier A K-quant bf16io fast path
                // may have already populated attn_out_bf16 directly; in that
                // case skip the redundant f32->bf16 round-trip since the
                // downstream post-attn-norm bf16 path reads attn_out_bf16.
                // When bf16 shadows are missing (first-layer / fallback), we
                // sync bf16->f32 so the f32 attn_out is usable.
                // Skip the redundant Tier A bf16->f32 sync inside
                // `fa_apply_gate_and_out` on the AR steady-state path; the
                // post-attn-norm reads `attn_out_bf16` via the fused
                // kernel below.
                let need_f32_attn_out = !bf16_hidden_valid.get()
                    || buf.hidden_bf16.is_none()
                    || buf.scratch2_bf16.is_none();
                let tier_a = fa_apply_gate_and_out(fa_ref, weights, &mut buf, m, gpu, need_f32_attn_out)?;
                if !tier_a {
                    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, n);
                }
                // (When tier_a && need_f32_attn_out, the helper already
                // propagated bf16->f32 internally.)
            }
        }

        // --- 3. Attn residual + post_attention_norm (M rows). ---
        let rc = if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(ao_bf), Some(s2_bf)) =
                (&buf.hidden_bf16, &buf.attn_out_bf16, &buf.scratch2_bf16)
            {
                unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), ao_bf.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        s2_bf.as_mut_ptr(),
                        m as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                let r = unsafe {
                    elementwise::laiath_esimd_add(
                        buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                        n as i32,
                    )
                };
                if r != 0 { return Err(anyhow::anyhow!(
                    "fast_batched_verify_qwen: attn residual failed at layer {il}")); }
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                        buf.scratch2.as_mut_ptr(),
                        m as i32, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            // First layer: f32 add seeds hidden_bf16, then f32 rms_norm + sync.
            let r = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                    n as i32,
                )
            };
            if r != 0 { return Err(anyhow::anyhow!(
                "fast_batched_verify_qwen: attn residual failed at layer {il}")); }
            bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, n);
            bf16_hidden_valid.set(true);
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                    buf.scratch2.as_mut_ptr(),
                    m as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, n);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "fast_batched_verify_qwen: post-attn norm failed at layer {il}")); }
        // Skip redundant f32 shadow syncs in the steady-state bf16 path.
        // Downstream: MoE reads `scratch2_bf16` directly (via `moe_fused_m`
        // or `moe_forward` bf16 gate), and the FFN residual reads
        // `hidden_bf16` + `moe_accum_bf16` via `fused_add_rms_norm_bf16`.
        // Keep syncs only when the bf16 shadow isn't authoritative.
        let keep_f32 = !bf16_hidden_valid.get()
            || laiath_diag::diag_env!("LAIATH_DUMP_BATCHED_VERIFY").is_ok()
            // When LAIATH_BATCHED_MOE_BF16=0 the f32 MoE branch below reads
            // its normed input from f32 `buf.scratch2`, which the bf16 path
            // above leaves stale — mirror the bf16 shadow back into f32 (same
            // requirement as need_f32_mirror_for_moe in
            // batched_verify_n_sessions_m_qwen).
            || std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() == Some("0")
            // moe_forward_streaming_qwen reads its normed input (including
            // token 0, now used as the predictive-prefetch proxy) from f32
            // `buf.scratch2`, which the bf16 path above leaves stale
            // (mirrors decode.rs:1137-1149's identical requirement).
            || moe_streaming
            // ADR-007 dense-FFN path (Qwen3.8-27B-Dense) only ever
            // writes/reads the f32 scratch buffers, never the bf16
            // shadows the MoE path maintains.
            || layer.dense_mlp.is_some()
            // MiniCPM5 MoE (moe_forward_minicpm5) reads its normed input only
            // from f32 `buf.scratch2`; without this every MoE layer saw the
            // stale mirror left by the dense layer 0.
            || weights.config.expert_gating_sigmoid;
        if keep_f32 {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, n);
            bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, n);
        }

        // --- 4. MoE with seq_len=M. Two modes:
        //   * LAIATH_BATCHED_MOE_BF16=1: opt into the fused kernel's bf16
        //     fast path at M>1 (per-token scratch2_bf16/moe_accum_bf16
        //     offsets). Enabling the bf16 path at M>1 via per-token pointer
        //     offsets built cleanly in Task #34 — the kernel writes
        //     moe_accum_bf16 directly per-token, no post-sync needed.
        //     Numerically differs from the f32+sync path because the fused
        //     bf16 kernel rounds at different points than M sequential
        //     seq=1 calls. Which is "better" (closer to golden's seq=1
        //     bf16 MoE chain) turns out to be prompt-dependent — on some
        //     workloads the bf16 path beats the f32 path for accept rate.
        //   * default: f32 MoE + sync_to_bf16 → matches the pre-Task-34
        //     behavior. This produced 2/27 probe mismatches on Shanghai
        //     travel prompt vs 5/28 for the bf16 M>1 path.
        // The env var lets us A/B test at runtime without a rebuild.
        // --- 4. MoE with seq_len=M. Two modes:
        //   * LAIATH_BATCHED_MOE_BF16=1: opt into the fused kernel's bf16
        //     fast path at M>1 (per-token scratch2_bf16/moe_accum_bf16
        //     offsets). Enabling the bf16 path at M>1 via per-token pointer
        //     offsets built cleanly in Task #34 — the kernel writes
        //     moe_accum_bf16 directly per-token, no post-sync needed.
        //     Numerically differs from the f32+sync path because the fused
        //     bf16 kernel rounds at different points than M sequential
        //     seq=1 calls. Which is "better" (closer to golden's seq=1
        //     bf16 MoE chain) turns out to be prompt-dependent — on some
        //     workloads the bf16 path beats the f32 path for accept rate.
        //   * default: f32 MoE + sync_to_bf16 → matches the pre-Task-34
        //     behavior. This produced 2/27 probe mismatches on Shanghai
        //     travel prompt vs 5/28 for the bf16 M>1 path.
        // The env var lets us A/B test at runtime without a rebuild.
        let use_batched_moe_bf16 =
            std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() != Some("0");
        // Opt-in DSpark route capture (LAIATH_ROUTE_CAPTURE_DUMP, WP6): async D2D
        // copies of the f32 ffn_norm rows before `ffn_forward` and of the router
        // top-16 rows after it. Never syncs, never writes an engine buffer.
        // Not a hook site on the streaming branch (no `ffn_forward` there).
        let cap_rows = !moe_streaming && super::router_capture::rows_enabled();
        if cap_rows {
            super::router_capture::on_ffn_input_rows(il, &buf.scratch2, m, gpu);
        }
        if moe_streaming {
            weights.with_decode_expert_cache(|ec| {
                crate::model::layers::moe::moe_forward_streaming_qwen(
                    &layer.moe, weights, &mut buf, m, true, gpu, il, ec,
                    &mut ssd_prefetch,
                )
            })?;
            // EXCEPTION — SSD-offload only (decode.rs:1168-1180's identical
            // invariant): when moe_ssd_enabled(), moe_forward_streaming_qwen's
            // scattered dispatch is the SOLE authoritative writer of
            // moe_accum_bf16 (per-step bf16 rounding order). Re-deriving it
            // from f32 here would discard that. Scoped strictly to
            // moe_ssd_enabled() so the legacy (non-SSD) expert-offload path
            // keeps the sync.
            let moe_used_bf16 = buf.scratch2_bf16.is_some() && buf.moe_accum_bf16.is_some();
            let ssd_authoritative_bf16 = crate::model::expert_ssd_store::moe_ssd_enabled();
            if moe_used_bf16 && !ssd_authoritative_bf16 {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, n);
            }
        } else if use_batched_moe_bf16 {
            let _moe_bf16_guard = MoeBf16IoGuard::new();
            ffn_forward(layer, weights, &mut buf, m, gpu, il)?;
            if cap_rows && layer.dense_mlp.is_none() {
                super::router_capture::on_router_rows(il, &buf.moe_g_topk_idx, m, gpu);
            }
            // bf16 path: kernel wrote moe_accum_bf16 directly — no sync.
            // EXCEPT the dense-FFN path (ADR-007), which only writes the
            // f32 buf.moe_accum regardless of the bf16-shadow guard above;
            // sync it explicitly so downstream residual/cross-layer-fuse
            // code (which assumes moe_accum_bf16 is authoritative here)
            // doesn't read a stale mirror.
            if layer.dense_mlp.is_some() {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, n);
            }
        } else {
            ffn_forward(layer, weights, &mut buf, m, gpu, il)?;
            if cap_rows && layer.dense_mlp.is_none() {
                super::router_capture::on_router_rows(il, &buf.moe_g_topk_idx, m, gpu);
            }
            bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, n);
        }

        // --- 5. FFN residual: hidden += moe_accum (bf16 in-place). ---
        //
        // Cross-layer fuse: when the next layer is resident and bf16 shadow
        // is valid, use laiath_fused_add_rms_norm_bf16 to compute
        //   hidden_bf16 += moe_accum_bf16
        //   scratch_bf16 = rms_norm(hidden_bf16, next_layer.attn_norm)
        // in ONE kernel launch, and set skip_next_attn_norm=true so the next
        // iteration reuses the already-normed scratch_bf16. Bit-identical
        // math to decode_step_fast's equivalent fuse. Falls back to the
        // plain add when next layer isn't available or shadow invalid.
        let try_cross_layer_fuse = bf16_hidden_valid.get()
            && il + 1 < weights.n_layers
            && il + 1 < weights.layers.len()
            && buf.scratch_bf16.is_some();

        let rc = if try_cross_layer_fuse {
            if let (Some(h_bf), Some(m_bf), Some(s_bf)) =
                (&buf.hidden_bf16, &buf.moe_accum_bf16, &buf.scratch_bf16) {
                let next_idx = if fold_active { (il + 1) % fold_n } else { il + 1 };
                let next_norm = weights.layers[next_idx].attn_norm.as_ptr();
                let r = unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), m_bf.as_ptr(),
                        next_norm, s_bf.as_mut_ptr(),
                        m as i32, hidden_size as i32, eps,
                    )
                };
                if r == 0 { skip_next_attn_norm = true; }
                r
            } else { 0 }
        } else if let (Some(h_bf), Some(m_bf)) = (&buf.hidden_bf16, &buf.moe_accum_bf16) {
            unsafe {
                elementwise::laiath_esimd_add_bf16(
                    h_bf.as_ptr(), m_bf.as_ptr(), h_bf.as_mut_ptr(),
                    n as i32,
                )
            }
        } else {
            unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
                    n as i32,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "fast_batched_verify_qwen: FFN residual failed at layer {il}")); }
        // Skip redundant f32 hidden sync in the steady-state bf16 path:
        // next layer's attn_norm reads `hidden_bf16` directly (via the
        // `bf16_hidden_valid=true` branch at ~3811). The f32 `buf.hidden`
        // is only consumed on the f32 fallback path (shadows missing) or
        // by debug-extraction hooks (LAIATH_DUMP_BATCHED_VERIFY /
        // EXTRACT_LAYERS). Saves ~3 µs × n_layers × M / M = ~96 µs/step.
        //
        // EXTRACT_LAYERS only needs this sync on the LAYERS IT ACTUALLY
        // TAPS (e.g. DSpark/DFlash's 5 target_layer_ids out of 64 total),
        // not on every layer merely because the hook is installed for the
        // call — `capture_tap_gpu` just below already gates on membership
        // the same way. Checking `is_some()` here instead of "is `il` one
        // of the tapped layers" forced this sync on all 64 layers when
        // only 5 needed it (DSpark perf follow-up, issue #1247).
        let keep_f32_hidden = !bf16_hidden_valid.get()
            || laiath_diag::diag_env!("LAIATH_DUMP_BATCHED_VERIFY").is_ok()
            || EXTRACT_LAYERS.with(|el| {
                el.borrow().as_ref().is_some_and(|layers| layers.contains(&il))
            });
        if keep_f32_hidden {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, n);
        }

        // Hidden extraction for DFlash/DSpark (M rows at a time).
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    capture_tap_gpu(li, layers.len(), hidden_size, m, &buf.hidden);
                }
            }
        });

        // Per-layer hidden dump for the divergence hunt. When
        // `LAIATH_DUMP_BATCHED_VERIFY=dir` is set we write one
        // `hidden_after_layer_XX_tok{t}.npy` per token row at this layer's
        // post-FFN-residual point — matching the semantics of the
        // decode_step_impl LAIATH_DUMP_DECODE hook so a diff against the
        // golden single-token sequence pinpoints the first divergent layer.
        if let Some(ref dir) = laiath_diag::diag_env!("LAIATH_DUMP_BATCHED_VERIFY").ok() {
            gpu.sync();
            std::fs::create_dir_all(dir).ok();
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h)?;
            for t in 0..m {
                let row = &h[t * hidden_size..(t + 1) * hidden_size];
                save_npy(
                    &std::path::Path::new(dir).join(
                        format!("hidden_after_layer_{il:02}_tok{t}.npy")),
                    row,
                    &[1, hidden_size],
                );
            }
        }
    }

    // RT-38 b: every GDN layer of this forward returned Ok, so the pool's f32
    // state + conv rows are written; an Err before here leaves the flag unset.
    if rot_batched {
        pool.mark_f32_rows_written(slot);
    }

    // --- 6. Final output_norm + batched LM head + M argmaxes. ---
    let rc = if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
        unsafe {
            elementwise::laiath_esimd_rms_norm_bf16(
                h_bf.as_ptr(), weights.output_norm.as_ptr(), s_bf.as_mut_ptr(),
                m as i32, hidden_size as i32, 1e-6_f32,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                m as i32, hidden_size as i32, 1e-6_f32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: final norm failed")); }
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, n);
    // Defer the hidden D→H copy until AFTER the argmax D→H (below). That way
    // the verify tail produces: LM head → argmax → argmax_out D→H (blocks),
    // then a single-row `scratch` D→H that is non-blocking (rms_norm already
    // done by the time argmax_out wait returns). Saves one ~3 ms wait/round
    // at k=3 on the spec-decode hot path. The caller only ever consumes ONE
    // row (`verify_hiddens[reject_idx]` in generate_speculative), so this
    // also shrinks the transfer from M×hidden_size to 1×hidden_size.

    // LM head dispatch — two modes for math-identity with decode_step_fast:
    //   * LAIATH_LM_HEAD_BF16IN=1 (opt-in): M calls to
    //     `laiath_esimd_dequant_matvec_q4_0_soa_bf16in` using the SAME bf16-in
    //     single-row kernel decode_step_fast uses. Bit-identical LM head
    //     math. Costs M separate Q4_0 weight reads (~M × ~260 MB DRAM) but
    //     numerical path matches seq=1.
    //   * default: batched DPAS GEMM [M, vocab] (f32-in) — faster above M≥2
    //     but diverges from decode_step_fast's bf16-in path.
    let use_bf16in_lm = std::env::var("LAIATH_LM_HEAD_BF16IN").ok().as_deref() != Some("0");
    let bf16in_lm_ok = use_bf16in_lm
        && weights.output_dtype == 2
        && weights.output_soa.is_some()
        && buf.scratch_bf16.is_some();

    if bf16in_lm_ok {
        if let (Some((scales, qs)), Some(scr_bf)) = (&weights.output_soa, &buf.scratch_bf16) {
            // Use the multi-M kernel to amortize the 286 MiB LM-head weight
            // read across all M=vocab output rows. Kernel writes to
            // `[m, vocab]` layout matching the DPAS path, so downstream
            // argmax loop is unchanged. For m==1 the multi-M kernel is
            // within noise of the single-row bf16in kernel; for m>=2 it's
            // ~2x faster because the 286 MB weight is loaded once not M
            // times from DRAM.
            if m > 15 {
                return Err(anyhow::anyhow!(
                    "fast_batched_verify_qwen: Q4_0 bf16-in LM head supports verify width m <= 15 \
                     (laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m limit), got m={m}; \
                     use a verify width <= 15 (DSpark: --dspark-verify-k <= 14) or LAIATH_LM_HEAD_BF16IN=0"));
            }
            if m >= 2 && m <= 15 {
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q4_0_soa_bf16in_m(
                        scales.as_ptr(), qs.as_ptr(),
                        scr_bf.as_ptr(),
                        logits_batch_ptr,
                        vocab_size as i32, hidden_size as i32, m as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!(
                    "fast_batched_verify_qwen: bf16-in LM head (multi-M) failed")); }
            } else {
                // M=1 path — single-row bf16in matvec. No amortization opp.
                let rc = unsafe {
                    dequant::laiath_esimd_dequant_matvec_q4_0_soa_bf16in(
                        scales.as_ptr(), qs.as_ptr(),
                        scr_bf.as_ptr(),
                        logits_batch_ptr,
                        vocab_size as i32, hidden_size as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!(
                    "fast_batched_verify_qwen: bf16-in LM head (M=1) failed")); }
            }
        }
    } else if (weights.output_dtype == 2)
        && weights.output_soa.is_some()
        && (vocab_size % 32) == 0
        && (hidden_size % 32) == 0
    {
        if let Some((scales, qs)) = &weights.output_soa {
            let rc = unsafe {
                dequant::laiath_esimd_dpas_gemm_q4_0_soa(
                    scales.as_ptr(), qs.as_ptr(),
                    buf.scratch.as_ptr(),
                    logits_batch_ptr,
                    m as i32, vocab_size as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!(
                "fast_batched_verify_qwen: batched LM head DPAS failed")); }
        }
    } else {
        // Non-Q4_0 LM head: try K-quant multi-M bf16in first (weight
        // streamed once from DRAM, amortized over M tokens). Fall back
        // to per-position f32 quant_matvec on miss.
        // OLD parity: forward_int4.rs:5665-5710 (Q4_K_M verify LM head).
        // Without this, Q4_K_M verify uses scalar per-token f32 input
        // and accept rate drops ~9pp vs OLD bf16-in path.
        let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
        let lm_mm_ok = enable_mm && m >= 2 && m <= 32
            && !rot_batched
            && weights.output_kq_soa.is_some()
            && buf.scratch_bf16.is_some();
        let mut lm_mm_done = false;
        if lm_mm_ok {
            let scr_bf = buf.scratch_bf16.as_ref().unwrap();
            let rc = unsafe {
                quant_matvec_bf16in_kq_m(
                    weights.output_dtype, &weights.output_kq_soa,
                    scr_bf.as_ptr(), logits_batch_ptr,
                    vocab_size as i32, hidden_size as i32, m as i32,
                )
            };
            lm_mm_done = rc == 0;
        }
        if !lm_mm_done && rot_batched {
            // RT-40: rotate a copy of the M post-norm rows (hidden_states keep the
            // unrotated `buf.scratch`, E7) and run ONE m=M 143 output matvec (K1m).
            let h = weights.hadamard.as_ref().expect("rot_batched implies hadamard");
            let scratch_src = buf.scratch.as_ptr();
            let rot_ptr = crate::model::layers::dense_mlp::rotate_into_scratch(
                h, &mut buf, scratch_src, m, hidden_size, None, gpu,
            )?;
            let rc = unsafe {
                crate::model::utils::quant_matvec_batched_soa_kq(
                    weights.output_dtype,
                    weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                    rot_ptr, logits_batch_ptr,
                    m as i32, vocab_size as i32, hidden_size as i32, gpu,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!(
                "fast_batched_verify_qwen: rotated LM head (m={m}) failed")); }
        } else if !lm_mm_done {
            for i in 0..m {
                let input_ptr = unsafe { buf.scratch.as_ptr().offset((i * hidden_size) as isize) };
                let out_ptr = unsafe { logits_batch_ptr.add(i * vocab_size) };
                let rc = unsafe {
                    crate::model::utils::quant_matvec_batched_soa_kq(
                        weights.output_dtype,
                        weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                        input_ptr, out_ptr,
                        1, vocab_size as i32, hidden_size as i32, gpu,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!(
                    "fast_batched_verify_qwen: LM head fallback failed")); }
            }
        }
    }

    // RI + decode-order scopes end after the LM head.
    drop(rot_guards);

    // Multi-M argmax in ONE launch → one M-int D→H (replaces an M-call loop
    // with one argmax launch + one D→H; math-identical to seq=1 × M).
    let rc = unsafe {
        elementwise::laiath_argmax_f32_m(
            logits_batch_ptr as *const f32,
            vocab_size as i32,
            eos_id as i32,
            if mask_eos { 1 } else { 0 },
            buf.argmax_out.as_mut_ptr(),
            m as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("fast_batched_verify_qwen: argmax_m failed")); }
    let mut argmax_host = vec![0i32; m];
    buf.argmax_out.copy_to_host(&mut argmax_host)?;
    let next_tokens: Vec<u32> = argmax_host.iter().map(|&x| x as u32).collect();

    // Now that the argmax wait has returned, all earlier kernels (including
    // the final rms_norm that filled `buf.scratch`) are known to be complete.
    // Download ONLY the single row the caller will actually use — either
    // `verify_hiddens[reject_idx]` on rejection or `verify_hiddens[M-1]`
    // when all drafts accept. The caller can't know `reject_idx` in advance,
    // so for API stability we return `Some(Vec<Vec<f32>>)` containing all M
    // row slots but only fill rows that are needed. This keeps caller code
    // unchanged while shrinking the D→H from M×hidden to 1×hidden in the
    // common case.
    let hidden_states = if want_hidden {
        // Find reject index (first position where argmax != prior draft).
        // The caller only consumes `verify_hiddens[reject_idx]` (or `[M-1]`
        // when all accepted). We don't have access to the draft list here,
        // so conservatively download the last row (bonus_hidden = argmax[M-1]
        // for all-accepted) AND the full batch when caller opts in. At
        // k=3 we unconditionally download all rows to preserve the MTP
        // chain invariant — still done with one blocking call.
        // TODO: refactor caller to tell us the reject index so we can
        // single-row the copy. Deferred — current bottleneck is the waits,
        // not the bytes.
        let mut h = vec![0.0f32; n];
        buf.scratch.copy_to_host(&mut h)?;
        let mut per_pos = Vec::with_capacity(m);
        for i in 0..m {
            per_pos.push(h[i * hidden_size..(i + 1) * hidden_size].to_vec());
        }
        Some(per_pos)
    } else {
        None
    };

    session.pos += m;

    // Return scratch to the cache.
    gpu_cache.scratch_batched = Some(buf);
    gpu_cache.verify_rows_m = Some(m);

    // Flush any Candidate slot still pending from this call's prefetch
    // round(s) before `ssd_prefetch` drops — see `flush`'s doc comment on
    // why the worker's own next-round reclaim can't cover the last one.
    if let Some(pf) = ssd_prefetch.as_mut() {
        pf.flush(weights as *const ModelWeights as usize);
    }

    Ok(BatchedVerifyResult { next_tokens, hidden_states })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn rot_verify_route_select() {
        // C-BV: Batched iff !seq_env && pool_rows_ok && f32_state_ok && !dropkv.
        assert_eq!(rot_verify_route(false, true, true, false), RotVerifyRoute::Batched);
        assert_eq!(rot_verify_route(true, true, true, false), RotVerifyRoute::Seq(RotSeqReason::Env));
        assert_eq!(rot_verify_route(false, false, true, false), RotVerifyRoute::Seq(RotSeqReason::Pool));
        assert_eq!(rot_verify_route(false, true, false, false), RotVerifyRoute::Seq(RotSeqReason::F32State));
        assert_eq!(rot_verify_route(false, true, true, true), RotVerifyRoute::Seq(RotSeqReason::DropKv));
        // labels / bits distinct per (route, reason)
        let all = [
            RotVerifyRoute::Batched,
            RotVerifyRoute::Seq(RotSeqReason::Env),
            RotVerifyRoute::Seq(RotSeqReason::Pool),
            RotVerifyRoute::Seq(RotSeqReason::F32State),
            RotVerifyRoute::Seq(RotSeqReason::DropKv),
        ];
        let mut mask = 0u8;
        for r in all {
            assert_eq!(mask & r.bit(), 0);
            mask |= r.bit();
        }
        assert_eq!(RotVerifyRoute::Seq(RotSeqReason::F32State).labels(), ("seq", "f32_state"));
        assert_eq!(RotVerifyRoute::Batched.labels(), ("batched", "default"));
    }
}
