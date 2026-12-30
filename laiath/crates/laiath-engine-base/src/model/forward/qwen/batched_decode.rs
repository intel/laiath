// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen full N-session batched decode (Phase 3 continuous batching).
//!
//! Issue #643. Extracted from forward/qwen/mod.rs. Hosts:
//!   - `batched_decode_n_sessions_qwen` (no-logprobs back-compat wrapper)
//!   - `batched_decode_n_sessions_lp_qwen` (with optional per-row logprobs)

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use crate::model::weights::{ModelWeights, LayerType, LayerWeights};
use crate::model::scratch::ScratchBuffers;
use crate::model::forward_result::{TokenLogprobs, MAX_TOP_LOGPROBS_K, BatchedDecodeResult};
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::embed_lookup_rot;

// Bring layer_dispatch wrappers (gdn_forward / fa_forward / moe_forward / etc.)
// into scope so unqualified call sites resolve.
#[allow(unused_imports)]
use super::layer_dispatch::*;
// Per-thread phase state (DUMP_TAG, EXTRACT_LAYERS, MoeBf16IoGuard, etc.).
#[allow(unused_imports)]
use super::phase_state::*;
use crate::model::bf16_act;

/// **Full N-session batched decode**: process N decode tokens (one per
/// session) through ALL 40 layers with batched projections + new batch-N
/// GDN kernels + per-session FA + batched MoE + batched LM head.
///
/// This is the Phase 3 path: amortizes weight loads across N sessions for
/// the entire forward pass, not just the LM head (Phase 2). At batch=4
/// the theoretical gain is ~2.3× over single-session decode (per the
/// continuous-batching roofline doc), bounded in practice by per-session
/// state-bound ops (GDN recurrence, FA per-session paged SDP).
///
/// Gated by `n >= 2`. Caller (driver loop) routes here only when
/// `max_concurrent > 1` and there are >=2 eligible greedy sessions in
/// the current batch step. N=1 falls back to `decode_step_fast`.
///
/// Invariants:
///   * Each session must have a prefilled session.pos > 0
///   * All sessions use the same model architecture (Qwen3.6 GDN-hybrid)
///   * bf16 shadow buffers must be allocated on each gpu_cache
/// Per-row result of the batched co-decode (#512). `next_tokens[i]` is row
/// `i`'s greedy next token; `logprobs[i]` is `Some` only when row `i`
/// requested logprobs (top-1 of the device top-k == argmax).
#[cfg(feature = "sycl")]

/// Back-compat wrapper: the default batched co-decode path with NO logprobs.
/// Byte-for-byte the prior `laiath_argmax_f32_m` behavior (bench + the
/// equivalence test depend on this exact `Vec<u32>` shape).
#[cfg(feature = "sycl")]
pub fn batched_decode_n_sessions_qwen(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
) -> Result<Vec<u32>, anyhow::Error> {
    let n = tokens.len();
    let r = batched_decode_n_sessions_lp_qwen(
        weights, tokens, sessions, gpu_caches, gpu, eos_id, mask_eos_flags,
        /* want_logprobs_flags */ &vec![false; n], /* top_logprobs_k */ 0,
    )?;
    Ok(r.next_tokens)
}

/// **Full N-session batched decode with optional per-row logprobs** (#512).
/// When `want_logprobs_flags` has ANY `true`, the LM-head output reduction
/// uses `laiath_logprobs_topk_rows` over the `[N, vocab]` logits batch
/// (top-1 == argmax, so non-logprobs rows still get their correct next
/// token from `out_topk_ids[row*k+0]`) and per-row `TokenLogprobs` are
/// returned for the requesting rows. When ALL flags are `false`, the
/// existing `laiath_argmax_f32_m` path runs unchanged (zero perf impact).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn batched_decode_n_sessions_lp_qwen(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_logprobs_flags: &[bool],
    top_logprobs_k: u8,
) -> Result<BatchedDecodeResult, anyhow::Error> {
    if crate::model::arch::inkling2_loop::batched::batch_host_for(crate::model::arch_dispatch::is_inkling2_loop(weights))
        == crate::model::arch::inkling2_loop::batched::BatchHost::Inkling2
    {
        use crate::model::arch::inkling2_loop::batched::{batched_decode_n_sessions_inkling2, Inkling2Row};
        let n = tokens.len();
        anyhow::ensure!(
            n == sessions.len() && n == gpu_caches.len() && n == mask_eos_flags.len() && n == want_logprobs_flags.len(),
            "inkling2_loop batched step: row count mismatch"
        );
        let rows: Vec<Inkling2Row> = (0..n)
            .map(|i| Inkling2Row {
                token: tokens[i],
                pos: sessions[i].pos,
                mask_eos: mask_eos_flags[i],
                want_logprobs: want_logprobs_flags[i],
                top_logprobs_k: top_logprobs_k,
            })
            .collect();
        let advanced = std::cell::Cell::new(false);
        return batched_decode_n_sessions_inkling2(weights, &rows, sessions, gpu_caches, gpu, eos_id, &advanced)
            .map_err(|e| super::batched_err::attach_advanced(e, advanced.get()));
    }
    if crate::model::arch_dispatch::is_llama(weights) {
        return Err(crate::model::forward::llama::llama_capability_error("batched_decode_n_sessions"));
    }
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        return Err(crate::model::forward::muse_glimmer::muse_glimmer_capability_error("batched_decode_n_sessions"));
    }
    // S3 FIX8 (DA-20): `advanced` is set before the layer loop, the first point that
    // writes session state; an Err after it carries `BatchedStateAdvanced`.
    let advanced = std::cell::Cell::new(false);
    batched_decode_n_sessions_lp_qwen_inner(
        weights, tokens, sessions, gpu_caches, gpu, eos_id, mask_eos_flags,
        want_logprobs_flags, top_logprobs_k, &advanced,
    )
    .map_err(|e| super::batched_err::attach_advanced(e, advanced.get()))
}

#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn batched_decode_n_sessions_lp_qwen_inner(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_logprobs_flags: &[bool],
    top_logprobs_k: u8,
    advanced: &std::cell::Cell<bool>,
) -> Result<BatchedDecodeResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::dequant_q4_0 as dequant;

    let n = tokens.len();
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, want_logprobs_flags.len());
    assert!(n >= 2, "batched_decode_n_sessions_qwen requires n >= 2");
    // AR rows overwrite the first cache's verify-logits buffer.
    gpu_caches[0].verify_rows_m = None;

    // Hadamard-rotated trunk (Bonsai 27B, type 143): one N x 1 rotated forward (C-ROTF, AR),
    // then the shared argmax / logprobs tail. No per-session loop.
    if weights.hadamard.is_some() {
        advanced.set(true);
        let starts: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
        let toks: Vec<&[u32]> = tokens.iter().map(std::slice::from_ref).collect();
        let out = super::batched_rot::batched_rot_n_m_qwen(
            weights, &toks, &starts, gpu_caches, gpu, super::batched_rot::RotGdnIo::Ar, false)?;
        let primary = &mut *gpu_caches[0];
        if primary.multi_argmax_cap < n {
            primary.multi_argmax_dev = Some(gpu.alloc::<i32>(n)?);
            primary.multi_argmax_cap = n;
        }
        let argmax_dev_ptr = primary.multi_argmax_dev.as_ref().expect("multi_argmax_dev").as_mut_ptr();
        let any_want_logprobs = want_logprobs_flags.iter().any(|&w| w);
        let lp_k = (top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
        let (argmax_host, row_logprobs) = ar_next_tokens(
            gpu, out.logits, argmax_dev_ptr, n, weights.vocab_size, eos_id, mask_eos_flags,
            want_logprobs_flags, any_want_logprobs, lp_k)?;
        for s in sessions.iter_mut() {
            s.pos += 1;
        }
        return Ok(BatchedDecodeResult {
            next_tokens: argmax_host.iter().map(|&x| x as u32).collect(),
            logprobs: row_logprobs,
        });
    }

    // R2R batch-invariance fix: every m-row op below takes its
    // seq=1 decode order, so row i equals `decode_step_fast` on session i alone
    // whatever the batch membership (Q8_0 GEMVs, Q6_K LM head, FA K/V, SDP,
    // router top-k, MoE). `LAIATH_BATCHED_DECODE_ORDER=0` restores the pre-fix
    // kernels (perf A/B only).
    let decode_order = crate::model::utils::batched_decode_order_enabled();
    let _decode_order_scope = decode_order.then(crate::model::utils::DecodeOrderM::enter);

    // #512: opt-in gate. Default batched path (all false) is untouched.
    let any_want_logprobs = want_logprobs_flags.iter().any(|&w| w);
    let lp_k = (top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);

    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let total_act = n * hidden_size;
    let eps = 1e-6_f32;

    // Use the FIRST session's gpu_cache as the "scratch host" — the
    // ScratchBuffers belong to one session but operate on [N, hidden]
    // rows. Other sessions contribute their per-session state buffers.
    // CB Phase 3 uses DEDICATED `multi_scratch` field, separate from
    // `scratch_batched` (which `fast_batched_verify` uses at M=k+1).
    // Keeping them separate prevents the realloc thrash that would
    // happen when a session toggles between MTP verify and AR multi-
    // session decode within the same batch step.
    // FIX7 2a-c1b: the batched round reads the f32 recurrent state. A bf16
    // state newer than f32 (`gdn_flush_plan` state_bf16_to_f32: an older
    // bf16-carrier writer) is flushed first; otherwise nothing is copied.
    for gc in gpu_caches.iter_mut() {
        if crate::model::session_cache::gdn_flush_plan(
            gc.gdn_f32_shadow_dirty, gc.gdn_bf16_state_stale).state_bf16_to_f32
        {
            gc.flush_gdn_f32_shadow();
        }
    }
    let primary = &mut *gpu_caches[0];
    if primary.multi_seq_len != n {
        primary.multi_scratch = Some(ScratchBuffers::alloc_soa(gpu, n, n, weights)?);
    }
    if primary.verify_batch_cap < n {
        primary.verify_hidden_batch = Some(gpu.alloc::<f32>(n * hidden_size)?);
        primary.verify_logits_batch = Some(gpu.alloc::<f32>(n * vocab_size)?);
        primary.verify_batch_cap = n;
    }
    if primary.multi_argmax_cap < n {
        primary.multi_argmax_dev = Some(gpu.alloc::<i32>(n)?);
        primary.multi_argmax_cap = n;
    }
    // CB Phase 3 (revised 2026-05-20, refined 2026-05-21): one bundled
    // ptr-array buffer of size 3*n_gdn*n, packing state/conv/conv_new
    // contiguously so we do a SINGLE H2D per round.
    let n_gdn = primary.gdn_states_bf16.len();
    let cap_needed = n_gdn * n;
    // FIX7 2a-c1b: [state | conv | conv_new | 0 | 0 | state_f32], the verify
    // layout's block 5 (verify.rs) carries the f32 state pointers.
    let bundle_cap = 6 * cap_needed;
    if primary.gdn_ptr_arr_cap < cap_needed
        || primary.gdn_ptr_arr_state.as_ref().map(|b| b.len()).unwrap_or(0) < bundle_cap
    {
        primary.gdn_ptr_arr_state = Some(gpu.alloc::<u64>(bundle_cap)?);
        primary.gdn_ptr_arr_conv = Some(gpu.alloc::<u64>(1)?);
        primary.gdn_ptr_arr_conv_new = Some(gpu.alloc::<u64>(1)?);
        primary.gdn_ptr_arr_cap = cap_needed;
    }
    // FIX7 2a-c1b: seq_q[n] = 1 then cumsum[n+1] = 0..=n in one i32 buffer,
    // rebuilt only when n changes (kept apart from the verify (n, m) cache so
    // AR / verify alternation does not re-upload).
    if primary.ar_seq_cumsum_n != n || primary.ar_seq_cumsum_dev.is_none() {
        let mut host: Vec<i32> = vec![1; n];
        host.extend(0..=n as i32);
        let b = gpu.alloc::<i32>(2 * n + 1)?;
        b.copy_from_host(&host)?;
        primary.ar_seq_cumsum_dev = Some(b);
        primary.ar_seq_cumsum_n = n;
    }
    let ar_seq_q_dev_ptr = primary.ar_seq_cumsum_dev.as_ref().unwrap().as_ptr();
    let ar_cumsum_dev_ptr = unsafe { ar_seq_q_dev_ptr.add(n) };
    let logits_batch_ptr = primary.verify_logits_batch.as_ref()
        .expect("verify_logits_batch").as_mut_ptr();
    let argmax_dev_ptr = primary.multi_argmax_dev.as_ref()
        .expect("multi_argmax_dev").as_mut_ptr();
    // Invalidate the caps BEFORE taking the buffers. If any kernel below
    // returns Err, owned buffers drop (USM freed) and we leave the caps
    // at 0 so the next call re-allocates fresh instead of hitting
    // `take().expect()` panic on a `None`. Caps are restored at the
    // bottom on the success path.
    primary.multi_seq_len = 0;
    primary.gdn_ptr_arr_cap = 0;
    let mut buf = primary.multi_scratch.take()
        .expect("multi_scratch");
    // Take the cached pointer-array USM buffers out of the primary cache
    // so the layer loop can call into helpers that mutably-iterate
    // `gpu_caches` without aliasing primary's borrow. They're put back
    // at the bottom on the success path.
    let gdn_ptr_state = primary.gdn_ptr_arr_state.take()
        .expect("gdn_ptr_arr_state");
    let gdn_ptr_conv = primary.gdn_ptr_arr_conv.take()
        .expect("gdn_ptr_arr_conv");
    let gdn_ptr_conv_new = primary.gdn_ptr_arr_conv_new.take()
        .expect("gdn_ptr_arr_conv_new");

    // Bundle: [state | conv | conv_new], 3 × n_gdn × n entries.
    // Single H2D replaces 3 separate copy_from_host calls (~180 us
    // cumulative on LNL).
    {
        let mut bundle: Vec<u64> = Vec::with_capacity(bundle_cap);
        for gdn_idx in 0..n_gdn {
            for gc in gpu_caches.iter() {
                if gc.gdn_states_bf16.is_empty() || gc.gdn_conv_states_bf16.is_empty() {
                    return Err(anyhow::anyhow!(
                        "batched_n: bf16 GDN state shadows missing — required for batch-N path"));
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
        // Blocks 3, 4 (verify per-token snapshot slots) are unused on AR.
        bundle.resize(5 * cap_needed, 0);
        for gdn_idx in 0..n_gdn {
            for gc in gpu_caches.iter() {
                if gc.gdn_states.len() != n_gdn {
                    return Err(anyhow::anyhow!(
                        "batched_n: f32 GDN state carrier missing — required for batch-N path"));
                }
                bundle.push(gc.gdn_states[gdn_idx].as_mut_ptr() as u64);
            }
        }
        debug_assert_eq!(bundle.len(), bundle_cap);
        gdn_ptr_state.copy_from_host(&bundle)?;
    }

    // Position IDs (one per session, NOT contiguous). M-RoPE (Phase 3,
    // image-support epic): decode never introduces new image tokens, so
    // all 3 axes are identical per-session —
    // `session.pos + session.mrope_position_delta` (mirrors transformers'
    // decode-time `position_ids = cache_position + rope_deltas`). When no
    // image was ever prefilled, `mrope_position_delta == 0` so this is
    // exactly `s.pos`, bit-identical to today (regression guard).
    // `buf.positions` is row-major by axis: axis 0's N values, then axis
    // 1's N values, then axis 2's N values; RoPE kernels read all 3 axes
    // via `mrope_axis_of_slot`, which degenerates to plain 1D RoPE when all
    // 3 slots are equal (as they are here).
    let positions: Vec<i32> = sessions.iter()
        .map(|s| (s.pos as i64 + s.mrope_position_delta) as i32)
        .collect();
    let pos_ids: Vec<i32> = [positions.clone(), positions.clone(), positions].concat();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embed N tokens into row i of buf.hidden [N, hidden_size].
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, tokens, hidden_size, weights.config.embed_inverse_signs())?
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

    // Per-layer scratch: pointer arrays for N sessions' GDN state buffers.
    // Reused across layer iterations (re-populated for each GDN layer).
    let gdn_cfg = weights.config.gdn();
    let _n_qk_heads = gdn_cfg.n_qk_heads;
    let n_v_heads = gdn_cfg.n_v_heads;
    let _s_k = gdn_cfg.s_k;
    let _s_v = gdn_cfg.s_v;
    let qkv_dim = gdn_cfg.qkv_dim();
    let v_dim = gdn_cfg.v_dim();
    let n_heads = weights.n_heads;
    let n_kv = weights.n_kv_heads;
    let head_dim = weights.head_dim;
    let kv_stride = n_kv * head_dim;
    let fa_scale = 1.0_f32 / (head_dim as f32).sqrt();

    // SSD expert offload (10-20 V24): the resident layers carry no routed-expert planes, so the MoE must take
    // `moe_forward_streaming_qwen` like the single-row decode (decode.rs:306) and both verify hosts (verify.rs:449,
    // 2127); `ffn_forward` here read NULL+offset expert planes (xe CAT page faults on the first AR batch of 2).
    // Prefetch / evict state mirrors verify.rs:414-425.
    let moe_streaming = crate::model::expert_ssd_store::moe_ssd_enabled();
    let mut ssd_prefetch: Option<crate::model::layers::moe_qwen::SsdPrefetchState> = if moe_streaming {
        let pf = crate::model::layers::moe_qwen::SsdPrefetchState::new();
        if crate::model::expert_ssd_store::ssd_pool_evict_thread_enabled() {
            pf.try_evict(weights as *const ModelWeights as usize);
        }
        Some(pf)
    } else {
        None
    };

    advanced.set(true);
    for il in 0..weights.n_layers {
        // Same binding discipline as verify.rs:451-456 (borrow of `layer` from the resident map).
        #[allow(unused_assignments)]
        let mut resident_guard: Option<std::sync::MutexGuard<'_, std::collections::HashMap<usize, LayerWeights>>> = None;
        let owned_layer;
        let layer: &LayerWeights = if fold_active {
            &weights.layers[il % fold_n]
        } else if il < weights.layers.len() {
            &weights.layers[il]
        } else if moe_streaming {
            // Build-once resident, expert-skipped layer (verify.rs:462-476).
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
            // Offload: drain before freeing the prior layer's arenas +
            // allocating this one (same reclaim/use-after-free discipline as
            // prefill and single-session decode). load_layer also builds the
            // SOA shadows so the batched GDN/MoE kernels match cached layers.
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        // 1. attn_norm at M=N rows.
        let rc = if skip_next_attn_norm {
            skip_next_attn_norm = false;
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);
            0
        } else if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
                unsafe {
                    elementwise::laiath_esimd_rms_norm_bf16(
                        h_bf.as_ptr(), layer.attn_norm.as_ptr(), s_bf.as_mut_ptr(),
                        n as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                        n as i32, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    n as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, total_act);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n: attn_norm failed at layer {il}")); }
        // Ensure both shadows are valid for downstream consumers.
        if !bf16_hidden_valid.get() {
            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);
        }

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                // 2a. GDN — batched-N path using new kernels.
                let gdn_ref = layer.gdn.as_ref().unwrap();
                let gdn_idx = gpu_caches[0].sub_idx(il);
                // Pre-built per-session ptr arrays live on the cached
                // device buffers above. Each layer reads its [N] slice
                // at offset `gdn_idx * n` (layout matches the flat host
                // build at function entry).
                let layer_off = gdn_idx * n;

                // Pre-compute projections at M=N: QKV, gate, alpha, beta.
                // Use the same multi-M projection kernels that gdn_forward_batched_decode uses.
                let scratch_bf16_ptr = buf.scratch_bf16.as_ref().unwrap().as_ptr();
                let qkv_bf16_ptr = buf.qkv_bf16.as_ref().unwrap().as_mut_ptr();
                let gate_bf16_ptr = buf.gate_bf16.as_ref().unwrap().as_mut_ptr();
                let alpha_bf16_ptr = buf.alpha_bf16.as_ref().unwrap().as_mut_ptr();
                let beta_bf16_ptr = buf.beta_bf16.as_ref().unwrap().as_mut_ptr();

                // QKV projection [N, hidden] → [N, qkv_dim]. Use the
                // bf16io_m variant directly to write `qkv_bf16` —
                // downstream conv1d_silu_split_gate_sigmoid_bf16_batch_n
                // only reads qkv_bf16 (gdn.rs:1488), so the f32 qkv
                // mirror is unused. Saves the per-layer sync_to_bf16
                // (30 GDN layers / round).
                let qkv_kq_ok = gdn_ref.attn_qkv_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.attn_qkv_dtype, &gdn_ref.attn_qkv_kq_soa);
                if qkv_kq_ok {
                    let rc = unsafe {
                        crate::model::utils::quant_matvec_bf16io_kq_m(
                            gdn_ref.attn_qkv_dtype, &gdn_ref.attn_qkv_kq_soa,
                            scratch_bf16_ptr, qkv_bf16_ptr,
                            qkv_dim as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN QKV proj (bf16io) failed")); }
                } else if gdn_ref.attn_qkv_dtype == 2 && gdn_ref.attn_qkv_soa.is_some() {
                    if decode_order {
                        crate::model::utils::record_decode_order_decline(
                            "gdn_qkv_q4_0_m", "no decode-order m-row Q4_0 form");
                    }
                    let rc = unsafe {
                        crate::model::utils::quant_matvec_bf16_m(
                            gdn_ref.attn_qkv_dtype, gdn_ref.attn_qkv.as_ptr(), &gdn_ref.attn_qkv_soa,
                            scratch_bf16_ptr, qkv_bf16_ptr,
                            qkv_dim as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN QKV proj (Q4_0) failed")); }
                } else {
                    return Err(anyhow::anyhow!("batched_n: GDN QKV dtype unsupported"));
                }

                // Gate projection [N, hidden] → [N, v_dim]. Direct
                // bf16io variant — downstream rms_norm_swiglu_bf16_gdn
                // (gdn.rs:1551) reads gate_bf16. Saves per-layer
                // sync_to_bf16.
                let gate_kq_ok = gdn_ref.attn_gate_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.attn_gate_dtype, &gdn_ref.attn_gate_kq_soa);
                if gate_kq_ok {
                    let rc = unsafe {
                        crate::model::utils::quant_matvec_bf16io_kq_m(
                            gdn_ref.attn_gate_dtype, &gdn_ref.attn_gate_kq_soa,
                            scratch_bf16_ptr, gate_bf16_ptr,
                            v_dim as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN gate proj (bf16io) failed")); }
                } else if gdn_ref.attn_gate_dtype == 2 && gdn_ref.attn_gate_soa.is_some() {
                    let (gs, gq) = gdn_ref.attn_gate_soa.as_ref().unwrap();
                    if decode_order {
                        crate::model::utils::record_decode_order_decline(
                            "gdn_gate_q4_0_m", "no decode-order m-row Q4_0 form");
                    }
                    let rc = unsafe {
                        dequant::laiath_esimd_dequant_matvec_q4_0_soa_bf16_m(
                            gs.as_ptr(), gq.as_ptr(),
                            scratch_bf16_ptr, gate_bf16_ptr,
                            v_dim as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN gate proj (Q4_0) failed")); }
                } else {
                    return Err(anyhow::anyhow!("batched_n: GDN gate dtype unsupported"));
                }

                // Alpha + Beta projections [N, hidden] → [N, n_v_heads].
                // f32-weight fused path matches the decode helper's behavior.
                if gdn_ref.ssm_alpha_dtype == 0 && gdn_ref.ssm_beta_dtype == 0 {
                    let rc = unsafe {
                        elementwise::laiath_matvec_f32w_bf16io_m_ab_fused1(
                            gdn_ref.ssm_alpha.as_ptr() as *const f32,
                            gdn_ref.ssm_beta.as_ptr()  as *const f32,
                            scratch_bf16_ptr,
                            alpha_bf16_ptr, beta_bf16_ptr,
                            n_v_heads as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN α+β fused failed")); }
                } else if {
                    let fused_ab_enabled = std::env::var("LAIATH_GDN_AB_FUSED").ok().as_deref() != Some("0");
                    fused_ab_enabled
                        && matches!(&gdn_ref.ssm_alpha_kq_soa, Some(crate::model::weights::KQuantSoa::Q4K { .. }))
                        && matches!(&gdn_ref.ssm_beta_kq_soa, Some(crate::model::weights::KQuantSoa::Q4K { .. }))
                } {
                    // Fused Q4_K α+β projection: single kernel launch, direct
                    // bf16-out to alpha_bf16_ptr/beta_bf16_ptr (K_SPLIT=8),
                    // replacing the two separate quant_matvec_bf16io_kq_m calls.
                    use crate::model::weights::KQuantSoa;
                    let (Some(KQuantSoa::Q4K { d: a_d, dmin: a_dmin, scales: a_scales, qs: a_qs }),
                         Some(KQuantSoa::Q4K { d: b_d, dmin: b_dmin, scales: b_scales, qs: b_qs })) =
                        (&gdn_ref.ssm_alpha_kq_soa, &gdn_ref.ssm_beta_kq_soa) else { unreachable!() };
                    let rc = unsafe {
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q4_k_soa_ab_bf16io_m(
                            a_d.as_ptr(), a_dmin.as_ptr(), a_scales.as_ptr(), a_qs.as_ptr(),
                            b_d.as_ptr(), b_dmin.as_ptr(), b_scales.as_ptr(), b_qs.as_ptr(),
                            scratch_bf16_ptr, alpha_bf16_ptr, beta_bf16_ptr,
                            n_v_heads as i32, hidden_size as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN alpha+beta fused (Q4_K) failed")); }
                } else {
                    // Per-projection multi-M GEMV. K-quant (pruned-v2 Q4_K
                    // α/β): bf16io direct, mirroring the QKV/gate bf16io paths
                    // above. Q4_0: the Q4_0-only quant_matvec_bf16_m.
                    let alpha_kq_ok = gdn_ref.ssm_alpha_kq_soa.is_some()
                        && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_alpha_dtype, &gdn_ref.ssm_alpha_kq_soa);
                    let rc = if alpha_kq_ok {
                        unsafe {
                            crate::model::utils::quant_matvec_bf16io_kq_m(
                                gdn_ref.ssm_alpha_dtype, &gdn_ref.ssm_alpha_kq_soa,
                                scratch_bf16_ptr, alpha_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32, n as i32,
                            )
                        }
                    } else {
                        if decode_order {
                            crate::model::utils::record_decode_order_decline(
                                "gdn_alpha_bf16_m", &format!("dtype={}", gdn_ref.ssm_alpha_dtype));
                        }
                        unsafe {
                            crate::model::utils::quant_matvec_bf16_m(
                                gdn_ref.ssm_alpha_dtype, gdn_ref.ssm_alpha.as_ptr(), &gdn_ref.ssm_alpha_soa,
                                scratch_bf16_ptr, alpha_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32, n as i32,
                            )
                        }
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN alpha proj failed")); }
                    let beta_kq_ok = gdn_ref.ssm_beta_kq_soa.is_some()
                        && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_beta_dtype, &gdn_ref.ssm_beta_kq_soa);
                    let rc = if beta_kq_ok {
                        unsafe {
                            crate::model::utils::quant_matvec_bf16io_kq_m(
                                gdn_ref.ssm_beta_dtype, &gdn_ref.ssm_beta_kq_soa,
                                scratch_bf16_ptr, beta_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32, n as i32,
                            )
                        }
                    } else {
                        if decode_order {
                            crate::model::utils::record_decode_order_decline(
                                "gdn_beta_bf16_m", &format!("dtype={}", gdn_ref.ssm_beta_dtype));
                        }
                        unsafe {
                            crate::model::utils::quant_matvec_bf16_m(
                                gdn_ref.ssm_beta_dtype, gdn_ref.ssm_beta.as_ptr(), &gdn_ref.ssm_beta_soa,
                                scratch_bf16_ptr, beta_bf16_ptr,
                                n_v_heads as i32, hidden_size as i32, n as i32,
                            )
                        }
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN beta proj failed")); }
                }

                // Slice into bundled buffer:
                // [0 .. cap)         = state
                // [cap .. 2*cap)     = conv
                // [2*cap .. 3*cap)   = conv_new
                crate::model::layers::gdn::gdn_forward_batched_n_sessions(
                    gdn_ref, weights, &mut buf,
                    unsafe { gdn_ptr_state.as_ptr().add(cap_needed + layer_off) },
                    unsafe { gdn_ptr_state.as_ptr().add(2 * cap_needed + layer_off) },
                    unsafe { gdn_ptr_state.as_ptr().add(layer_off) },
                    unsafe { gdn_ptr_state.as_ptr().add(5 * cap_needed + layer_off) },
                    ar_seq_q_dev_ptr, ar_cumsum_dev_ptr,
                    n,
                )?;

                // Output projection [N, v_dim] → [N, hidden_size] (multi-M).
                let gdn_out_bf16_cptr = buf.gdn_out_bf16.as_ref().unwrap().as_ptr();
                let attn_out_bf16_ptr = buf.attn_out_bf16.as_ref().unwrap().as_mut_ptr();
                let ssm_out_kq_ok = gdn_ref.ssm_out_kq_soa.is_some()
                    && crate::model::utils::has_kquant_bf16io(gdn_ref.ssm_out_dtype, &gdn_ref.ssm_out_kq_soa);
                if ssm_out_kq_ok {
                    // 2026-05-21: prefer bf16io_m (bf16 in → bf16 out)
                    // when downstream fast path is active; saves the
                    // sync_to_bf16 launch (1/layer × 30 GDN = 30
                    // events/round). Fall back to bf16in_m + sync_to
                    // when slow path could read f32 attn_out.
                    let need_f32_attn_out = !bf16_hidden_valid.get();
                    if need_f32_attn_out {
                        let attn_out_f32_ptr = buf.attn_out.as_mut_ptr();
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16in_kq_m(
                                gdn_ref.ssm_out_dtype, &gdn_ref.ssm_out_kq_soa,
                                gdn_out_bf16_cptr, attn_out_f32_ptr,
                                hidden_size as i32, v_dim as i32, n as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN out proj failed")); }
                        bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, total_act);
                        // R2R: the f32 view must hold the bf16-rounded value, as
                        // the N=1 decode leaves it (gdn.rs out-proj: bf16io then
                        // sync_from_bf16); the f32 residual add below reads it.
                        bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, total_act);
                    } else {
                        let rc = unsafe {
                            crate::model::utils::quant_matvec_bf16io_kq_m(
                                gdn_ref.ssm_out_dtype, &gdn_ref.ssm_out_kq_soa,
                                gdn_out_bf16_cptr, attn_out_bf16_ptr,
                                hidden_size as i32, v_dim as i32, n as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN out proj (bf16io) failed")); }
                    }
                } else if gdn_ref.ssm_out_dtype == 2 && gdn_ref.ssm_out_soa.is_some() {
                    let rc = unsafe {
                        crate::model::utils::quant_matvec_bf16_m(
                            gdn_ref.ssm_out_dtype, gdn_ref.ssm_out.as_ptr(), &gdn_ref.ssm_out_soa,
                            gdn_out_bf16_cptr, attn_out_bf16_ptr,
                            hidden_size as i32, v_dim as i32, n as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("batched_n: GDN out proj (Q4_0) failed")); }
                    // Q4_0 path: kernel wrote bf16 attn_out_bf16 directly.
                    // Only mirror back to f32 when downstream slow path
                    // (bf16_hidden_valid=false) actually consumes it.
                    // Steady-state CB decode keeps bf16_hidden_valid=true
                    // after the first layer, so this fires once per step
                    // at most.
                    if !bf16_hidden_valid.get() {
                        bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, total_act);
                    }
                } else {
                    return Err(anyhow::anyhow!("batched_n: GDN out_proj dtype unsupported"));
                }

                // Mark the f32 GDN shadow stale on every session in the
                // batch. The batched-N kernel wrote bf16 only; the f32
                // mirror is read only by radix snapshot capture (see
                // `state.rs::capture_from_buffers_with_evict`) which now
                // calls `gc.flush_gdn_f32_shadow()` before reading. This
                // moves what used to be 8 sync_from_bf16 launches per
                // GDN layer (4 sessions × 2 buffers) into a single
                // batched flush at finalize / snapshot time. Total
                // savings: 240 launches per CB decode step on Qwen3.6
                // (30 GDN × 8). See unitrace 20260520_193148 hotspot
                // analysis (b2f_copy was 8.8% / 8.5 ms per round).
                // FIX7 2a-c1b: the recurrent state is now written in f32
                // (canonical); the bf16 recurrent shadow is stale and the
                // conv f32 mirror lags (`gdn_flags_after_batched_ar`).
                let (f32_dirty, bf16_stale) =
                    crate::model::session_cache::gdn_flags_after_batched_ar();
                for gc in gpu_caches.iter_mut() {
                    gc.gdn_f32_shadow_dirty = f32_dirty;
                    gc.gdn_bf16_state_stale = bf16_stale;
                }
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                // 2b. FA — batched Q+gate/K/V projection at M=N, then per-session
                // KV write and SDP. This is the same structure used by
                // fast_batched_verify but with N independent sessions instead of
                // M sequential tokens.
                let fa_ref = layer.fa.as_ref().unwrap();
                let fa_idx = gpu_caches[0].sub_idx(il);

                // Batched Q+gate/K/V projections.
                crate::model::layers::attention::fa_forward_kv_only_batched(
                    fa_ref, weights, &mut buf, n, gpu,
                )?;

                // GQA-6 / GQA-8 batched-tail DPAS eligibility — mirrors the
                // `all_bf16_paged` predicate `verify.rs`'s MTP cascade path
                // already uses: page_size==64, bf16-paged backing present,
                // and not TQ-paged or OSCAR-paged (both use a different,
                // non-bf16 backing, so this predicate explicitly excludes
                // sessions on either path rather than relying on
                // `fa_backing`/`fa_backing_oscar` being mutually exclusive
                // upstream). All-or-nothing per batch — the
                // batched kernels index sessions densely by slot and share
                // one `part_session_stride`, so a mixed-eligibility batch
                // keeps every session on the existing per-session path below.
                let all_bf16_paged = (0..n).all(|i| {
                    let gc = &*gpu_caches[i];
                    gc.page_size == 64
                        && gc.fa_backing.is_some()
                        && gc.fa_block_tables.is_some()
                        && !(gc.kv_format.is_turboquant()
                             && !gc.tq_skip_layers.contains(&fa_idx)
                             && gc.fa_backing_tq.is_some())
                        && !(gc.kv_format == laiath_cache::KvFormat::OscarInt2
                             && gc.fa_backing_oscar.is_some())
                });
                // R2R: in decode order every bf16-paged session's SDP is the
                // body of the seq=1 decode tier that session's own length picks
                // (Tier-0 v2_lgrf by runtime cs, or the Tier-3 form), run by
                // the N-session launches (no DPAS tail, no shared-prefix
                // cascade split); shapes it does not serve keep today's
                // routing and are recorded as a decode-order decline.
                // FIX14: the part-region count is no longer an eligibility term
                // (a short scratch would silently fall to the per-session SDP
                // loop); it is an Err below.
                let decode_order_sdp = decode_order
                    && all_bf16_paged
                    && crate::model::layers::attention::decode_order_sdp_shape_ok(n_heads, n_kv, head_dim);
                if decode_order && !decode_order_sdp {
                    crate::model::utils::record_decode_order_decline(
                        "sdp_nsess",
                        &format!("all_bf16_paged={all_bf16_paged} shape_ok={}",
                            crate::model::layers::attention::decode_order_sdp_shape_ok(n_heads, n_kv, head_dim)));
                }
                let batched_tail_eligible = !decode_order_sdp
                    && all_bf16_paged
                    && crate::model::layers::attention::cascade_dpas_shape_ok(n_heads, n_kv, head_dim);
                if decode_order_sdp || batched_tail_eligible {
                    // FIX14: a short scratch is an Err, never the silent per-session SDP loop.
                    crate::model::scratch::cascade_regions_ok(buf.cascade_part_regions, n)
                        .map_err(|e| anyhow::anyhow!("batched AR tail: {e}"))?;
                }

                // Radix-shared-prefix detection (cascade path) — same
                // longest-common-physical-block-prefix pattern as verify.rs's
                // MTP cascade eligibility check (verify.rs ~:958-981), reused
                // via `cascade_common_block_prefix`.
                const AR_CASCADE_CS_SHARED: usize = 1536;
                const AR_CASCADE_CS_TAIL: usize = 1024;
                let cascade_part_session_stride = (crate::model::utils::MAX_CHUNK_TOTAL
                    * crate::model::utils::CASCADE_VERIFY_M * n_heads) as i32;
                let shared_len = if batched_tail_eligible {
                    let block_tables: Vec<&Vec<i32>> = (0..n)
                        .map(|i| {
                            let gc = &*gpu_caches[i];
                            &gc.fa_block_tables.as_ref().unwrap()[fa_idx]
                        })
                        .collect();
                    let min_pos = (0..n).map(|i| sessions[i].pos).min().unwrap_or(0);
                    crate::model::layers::attention::cascade_common_block_prefix(
                        &block_tables, min_pos, 64, AR_CASCADE_CS_SHARED,
                    )
                } else {
                    0
                };
                let chunk_num_shared = shared_len / AR_CASCADE_CS_SHARED;
                let cascade_eligible = batched_tail_eligible
                    && n >= 2
                    && n <= 8
                    && shared_len > 0
                    && {
                        let max_tail = (0..n).map(|i| {
                            let attend_len = sessions[i].pos + 1;
                            attend_len.saturating_sub(shared_len).div_ceil(AR_CASCADE_CS_TAIL)
                        }).max().unwrap_or(0);
                        chunk_num_shared + max_tail <= crate::model::utils::MAX_CHUNK_TOTAL
                    };
                let cascade_active = cascade_eligible
                    && crate::dspine_cascade_allowed(crate::dspine_engine_active());

                // DIAG (one-time per fa_idx==first): why cascade_active?
                if laiath_diag::diag_env!("LAIATH_CASCADE_DIAG").is_ok() && fa_idx == 0 {
                    // Route through `tracing` (bounded, off-thread sink)
                    // rather than a synchronous `eprintln!` — a blocking
                    // stderr write on this hot decode path would wedge
                    // the shared engine-driver thread (issue #964).
                    let min_pos: Vec<_> = (0..n).map(|i| sessions[i].pos).collect();
                    tracing::info!(
                        "[CASCADE_DIAG] leg=ar fa_idx={fa_idx} n={n} m=1 n_heads={n_heads} n_kv={n_kv} \
                        head_dim={head_dim} all_bf16_paged={all_bf16_paged} \
                        batched_tail_eligible={batched_tail_eligible} shared_len={shared_len} \
                        chunk_num_shared={chunk_num_shared} decode_eq={} \
                        cascade_eligible={cascade_eligible} cascade_active={cascade_active} \
                        decode_order_sdp={decode_order_sdp} min_pos={min_pos:?}",
                        crate::dspine_engine_active() as u8
                    );
                }

                // Per-session KV write. Each session has its own pos +
                // KV cache + (optional) paged block table. SDP itself is
                // handled per-session below EXCEPT when `batched_tail_eligible`
                // (validated GQA-8/GQA-6 shape, all sessions bf16-paged): in
                // that case the per-session SDP branch is skipped and a single
                // batched-tail (+ cascade, if a shared radix prefix exists)
                // call runs once after this loop for all N sessions.
                for i in 0..n {
                    let pos_i = sessions[i].pos;
                    let gc = &mut *gpu_caches[i];
                    let use_paged = gc.page_size > 0;
                    let page_size_i32 = gc.page_size as i32;
                    let blocks_per_session_i32 = if use_paged {
                        sessions[i].max_context.div_ceil(gc.page_size) as i32
                    } else {
                        0
                    };
                    let k_src = unsafe { buf.fa_k.as_ptr().offset((i * kv_stride) as isize) };
                    let v_src = unsafe { buf.fa_v.as_ptr().offset((i * kv_stride) as isize) };

                    // KV write (per-session).
                    if use_paged {
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev")[fa_idx].as_ptr();
                        if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                            && gc.fa_backing_oscar.is_some()
                        {
                            // OSCAR INT2 paged batched-AR write (#528).
                            let osc = gc.fa_backing_oscar.as_ref().unwrap();
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    k_src, gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                    osc.k_mut_ptr(fa_idx), osc.k_scale_mut_ptr(fa_idx),
                                    bt, page_size_i32,
                                    pos_i as i32, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged OSCAR K compress s{i}")); }
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    v_src, gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                    osc.v_mut_ptr(fa_idx), osc.v_scale_mut_ptr(fa_idx),
                                    bt, page_size_i32,
                                    pos_i as i32, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged OSCAR V compress s{i}")); }
                        } else {
                        let (k_dst, v_dst) = if let Some(backing) = gc.fa_backing.as_ref() {
                            (backing.k_mut_ptr(fa_idx), backing.v_mut_ptr(fa_idx))
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        if !k_dst.is_null() {
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged(
                                k_dst, bt, 0,
                                blocks_per_session_i32, page_size_i32,
                                pos_i as i32, kv_stride as i32, k_src,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged K write s{i}")); }
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged(
                                v_dst, bt, 0,
                                blocks_per_session_i32, page_size_i32,
                                pos_i as i32, kv_stride as i32, v_src,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged V write s{i}")); }
                        }
                        }
                    }

                    // Per-session SDP.
                    let q_src = unsafe { buf.fa_q.as_ptr().offset((i * n_heads * head_dim) as isize) };
                    let out_dst = unsafe { buf.fa_out.as_mut_ptr().offset((i * n_heads * head_dim) as isize) };
                    let seq_k = pos_i + 1;
                    let (kk_bf16, kv_bf16): (*const u16, *const u16) = (std::ptr::null(), std::ptr::null());
                    let (kk_f32, kv_f32): (*const f32, *const f32) = (std::ptr::null(), std::ptr::null());
                    let is_tq_paged_decode = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                        && gc.fa_backing_tq.is_some();
                    let tq_key_fp8 = gc.kv_format.tq_key_is_fp8();
                    if is_tq_paged_decode && tq_key_fp8 {
                        // k8v4 (FP8 keys): no fused LGRF kernel. Decompress the
                        // paged FP8 K + 4-bit V pool [0..seq_k) into contiguous
                        // bf16 scratch, then bf16 SDP (mirrors the OSCAR
                        // non-fused branch below).
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr();
                        let blocks_ps = sessions[i].max_context.div_ceil(gc.page_size) as i32;
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8_paged(
                                tq_backing.k_ptr(fa_idx), tq_backing.k_scale_ptr(fa_idx), bt,
                                k_scratch, blocks_ps, page_size_i32,
                                0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged TQ-FP8 K decompress s{i}")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_values_paged(
                                tq_backing.v_ptr(fa_idx), tq_backing.v_scale_ptr(fa_idx), bt,
                                v_scratch, std::ptr::null(),
                                blocks_ps, page_size_i32,
                                0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged TQ-FP8 V decompress s{i}")); }
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            q_src, k_scratch as *const u16, v_scratch as *const u16,
                            std::ptr::null(), std::ptr::null(),
                            out_dst,
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            true, 1, seq_k,
                            n_heads, n_kv, head_dim, fa_scale, pos_i,
                            std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, fa_idx as i32,
                            /*window_len*/ 0,
                        )?;
                    } else if is_tq_paged_decode {
                        // TQ paged: try fused ESIMD k3v4 path first (consumes
                        // packed K/V directly inside V2 LGRF kernel — same
                        // path used by single-session AR decode_step_impl
                        // and MTP batched_verify_n_sessions_m). If shape
                        // misses (rc=1) or fused is disabled, fall back to
                        // standalone decompress → bf16 scratch → bf16 SDP.
                        //
                        // Without this fused-first dispatch, conc=N AR cold
                        // sessions go through the fallback path which is
                        // numerically broken (#481 follow-up: cold conc=2
                        // AR catastrophic word loop on Dict). Fused path
                        // applies per-vector RMS scale + V (scale,zero)
                        // affine inline, matching the fast paths.
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr();
                        let attend_len = seq_k as i32;
                        let cs_v2 = if attend_len <= 4096 { 128 }
                            else if attend_len <= 8192 { 256 }
                            else if attend_len <= 24000 { 512 }
                            else if attend_len <= 48000 { 1024 }
                            else { 2048 };
                        let chunk_num_v2 = (attend_len + cs_v2 - 1) / cs_v2;
                        let qhpt = 2; // seq_q=1 in AR-decode
                        // Production shape (Qwen3.6 FA: HD=256, n_h=16,
                        // n_kv=2, chunk_num_v2 ≤ 64 within max_ctx) is
                        // the only path the v0.7-cleanup keeps. Any
                        // shape mismatch is an unsupported config and
                        // should fail loudly rather than fall back to
                        // the legacy decompress-then-bf16-SDP path
                        // (which is documented numerically broken on
                        // conc=N AR cold sessions, #481).
                        if !(chunk_num_v2 <= 64
                            && n_heads == 16 && n_kv == 2 && head_dim == 256)
                        {
                            return Err(anyhow::anyhow!(
                                "batched_n: TQ paged decode shape mismatch \
                                 (n_heads={n_heads}, n_kv={n_kv}, head_dim={head_dim}, \
                                 chunk_num_v2={chunk_num_v2}); only Qwen3.6 FA shape \
                                 (16/2/256, chunk_num≤64) is supported",
                            ));
                        }
                        let sp_blk_v2 = cs_v2;  // no SLM, step-2 coop dequant ON
                        let fused_rc = unsafe {
                            laiath_kernels::attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                                q_src, out_dst,
                                buf.sdp_part_out.as_mut_ptr(),
                                buf.sdp_part_max.as_mut_ptr(),
                                buf.sdp_part_lse.as_mut_ptr(),
                                1, attend_len,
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
                                "batched_n: TQ fused SDP kernel returned rc={fused_rc} \
                                 (shape match but kernel failed) at fa_idx={fa_idx}",
                            ));
                        }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some()
                    {
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let bt = gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr();
                        let oscar_fused = std::env::var("LAIATH_OSCAR_FUSED_DECODE")
                            .as_deref() == Ok("1");
                        if oscar_fused {
                            let rc = unsafe {
                                laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
                                    q_src, out_dst,
                                    osc.k_ptr(fa_idx), osc.v_ptr(fa_idx),
                                    osc.k_scale_ptr(fa_idx), osc.v_scale_ptr(fa_idx),
                                    gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                    gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                    bt, page_size_i32, seq_k as i32,
                                    n_heads as i32, n_kv as i32, head_dim as i32,
                                    fa_scale, 0,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("batched_n: OSCAR fused decode rc={rc} s{i}")); }
                        } else {
                        // OSCAR INT2 paged batched-AR read (#528): decompress
                        // [0..seq_k) from the pool to scratch, then bf16 SDP.
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.k_ptr(fa_idx), osc.k_scale_ptr(fa_idx), bt,
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(), k_scratch,
                                page_size_i32, 0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged OSCAR K decompress s{i}")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.v_ptr(fa_idx), osc.v_scale_ptr(fa_idx), bt,
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(), v_scratch,
                                page_size_i32, 0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("batched_n: paged OSCAR V decompress s{i}")); }
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            q_src, k_scratch as *const u16, v_scratch as *const u16,
                            std::ptr::null(), std::ptr::null(),
                            out_dst,
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            true, 1, seq_k,
                            n_heads, n_kv, head_dim, fa_scale, pos_i,
                            std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, fa_idx as i32,
                            /*window_len*/ 0,
                        )?;
                        }
                    } else if !batched_tail_eligible && !decode_order_sdp {
                        // Plain bf16-paged per-session fallback. When
                        // `batched_tail_eligible` (validated GQA-8/GQA-6 shape,
                        // all N sessions bf16-paged), this branch is skipped
                        // entirely and the single post-loop batched-tail
                        // (+ cascade) call below handles every session's SDP in
                        // one launch instead.
                        crate::model::layers::attention::warn_once_cascade_fallback(
                            "batched_decode_n_sessions per-session bf16-paged fallback",
                            n_heads, n_kv, head_dim,
                        );
                        let backing = gc.fa_backing.as_ref().unwrap();
                        let (paged_k_read, paged_v_read, paged_bt_read, paged_ps) = (
                            backing.k_mut_ptr(fa_idx) as *const u16,
                            backing.v_mut_ptr(fa_idx) as *const u16,
                            gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr(),
                            page_size_i32,
                        );
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            q_src, kk_bf16, kv_bf16, kk_f32, kv_f32,
                            out_dst,
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            gc.kv_is_bf16, 1, seq_k,
                            n_heads, n_kv, head_dim, fa_scale, pos_i,
                            paged_k_read, paged_v_read, paged_bt_read,
                            paged_ps, fa_idx as i32,
                            /*window_len*/ 0,
                        )?;
                    }
                }

                // Batched-tail DPAS (+ cascade, if a shared radix prefix
                // exists) for the two validated GQA-8/GQA-6 shapes: ONE
                // launch covering every session's SDP, replacing the
                // per-session `fa_decode_sdp_with_paging` loop above (which
                // was skipped for every session in this case). New wiring
                // (#SDP_ARBITRARY_BATCH_DPAS_PLAN AR extension) — the AR path
                // previously had no batched-tail call at all.
                if decode_order_sdp {
                    let sdp_sessions: Vec<_> = (0..n).map(|i| -> anyhow::Result<_> {
                        let gc = &*gpu_caches[i];
                        let backing = gc.fa_backing.as_ref()
                            .ok_or_else(|| anyhow::anyhow!(
                                "decode-order SDP: session {i} fa_backing missing (fa_idx={fa_idx})"))?;
                        let bt_dev = gc.fa_block_tables_dev.as_ref()
                            .ok_or_else(|| anyhow::anyhow!(
                                "decode-order SDP: session {i} fa_block_tables_dev missing (fa_idx={fa_idx})"))?;
                        Ok(crate::model::layers::attention::CascadeTailSession {
                            k_ptr: backing.k_mut_ptr(fa_idx) as u64,
                            v_ptr: backing.v_mut_ptr(fa_idx) as u64,
                            bt_ptr: bt_dev[fa_idx].as_ptr() as u64,
                            attend_len: (sessions[i].pos + 1) as i32,
                        })
                    }).collect::<anyhow::Result<Vec<_>>>()?;
                    let q_ptr = buf.fa_q.as_ptr();
                    let out_ptr = buf.fa_out.as_mut_ptr();
                    crate::model::layers::attention::decode_order_sdp_nsess(
                        &mut buf, q_ptr, out_ptr, &sdp_sessions,
                        n_heads, n_kv, head_dim, fa_scale,
                        cascade_part_session_stride, gpu_caches[0].page_size as i32, fa_idx,
                    )?;
                } else if batched_tail_eligible {
                    if cascade_active {
                        let (shared_k, shared_v, shared_bt) = {
                            let gc0 = &*gpu_caches[0];
                            let backing = gc0.fa_backing.as_ref()
                                .expect("AR cascade: fa_backing required on session 0");
                            (
                                backing.k_mut_ptr(fa_idx) as *const u16,
                                backing.v_mut_ptr(fa_idx) as *const u16,
                                gc0.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr(),
                            )
                        };
                        let q_ptr = buf.fa_q.as_ptr();
                        crate::model::layers::attention::cascade_shared_prefix_sdp(
                            &mut buf,
                            q_ptr,
                            n, 1, shared_len, n_heads, n_kv, head_dim, fa_scale,
                            AR_CASCADE_CS_SHARED,
                            shared_k, shared_v, shared_bt,
                            cascade_part_session_stride, fa_idx,
                        )?;

                        let tail_sessions: Vec<_> = (0..n).map(|i| {
                            let gc = &*gpu_caches[i];
                            let backing = gc.fa_backing.as_ref()
                                .expect("AR cascade tail: fa_backing required");
                            crate::model::layers::attention::CascadeTailSession {
                                k_ptr: backing.k_mut_ptr(fa_idx) as u64,
                                v_ptr: backing.v_mut_ptr(fa_idx) as u64,
                                bt_ptr: gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr() as u64,
                                attend_len: (sessions[i].pos + 1) as i32,
                            }
                        }).collect();
                        let out_ptr = buf.fa_out.as_mut_ptr();
                        crate::model::layers::attention::cascade_tail_phase1_nsess_and_merge(
                            &mut buf,
                            q_ptr,
                            out_ptr,
                            &tail_sessions,
                            1, n_heads, n_kv, head_dim, fa_scale,
                            shared_len as i32, chunk_num_shared as i32, AR_CASCADE_CS_TAIL as i32,
                            cascade_part_session_stride, fa_idx,
                        )?;
                    } else {
                        // No shared radix prefix (or it doesn't fit): whole
                        // sequence as "tail" — kv_start=0, chunk_base=0. Same
                        // CS ladder verify.rs's non-cascade batched-tail uses.
                        let max_attend_len = (0..n)
                            .map(|i| sessions[i].pos + 1)
                            .max()
                            .unwrap_or(1);
                        let cs_tail = if max_attend_len <= 4096 { 128 }
                            else if max_attend_len <= 8192 { 256 }
                            else if max_attend_len <= 48000 { 1024 }
                            else if n == 1 { 2048 }
                            else { 1536 };
                        let tail_sessions: Vec<_> = (0..n).map(|i| {
                            let gc = &*gpu_caches[i];
                            let backing = gc.fa_backing.as_ref()
                                .expect("AR batched-tail DPAS: fa_backing required");
                            crate::model::layers::attention::CascadeTailSession {
                                k_ptr: backing.k_mut_ptr(fa_idx) as u64,
                                v_ptr: backing.v_mut_ptr(fa_idx) as u64,
                                bt_ptr: gc.fa_block_tables_dev.as_ref().unwrap()[fa_idx].as_ptr() as u64,
                                attend_len: (sessions[i].pos + 1) as i32,
                            }
                        }).collect();
                        let q_ptr = buf.fa_q.as_ptr();
                        let out_ptr = buf.fa_out.as_mut_ptr();
                        crate::model::layers::attention::cascade_tail_phase1_nsess_and_merge(
                            &mut buf,
                            q_ptr,
                            out_ptr,
                            &tail_sessions,
                            1, n_heads, n_kv, head_dim, fa_scale,
                            /*kv_start*/ 0, /*chunk_base*/ 0, cs_tail as i32,
                            cascade_part_session_stride, fa_idx,
                        )?;
                    }
                }

                // Output projection (gate × attn_out → hidden) at M=N.
                // Skip the redundant Tier A bf16->f32 sync inside
                // `fa_apply_gate_and_out` when AR steady-state holds and
                // the post-attn-norm will read `attn_out_bf16` via the
                // fused kernel. The same condition is used for the
                // explicit `sync_from_bf16` below: when both are false,
                // the f32 attn_out is unused on this path.
                let need_f32_attn_out = !bf16_hidden_valid.get()
                    || buf.hidden_bf16.is_none()
                    || buf.scratch2_bf16.is_none();
                let tier_a = crate::model::layers::attention::fa_apply_gate_and_out_qwen(
                    fa_ref, weights, &mut buf, n, gpu, need_f32_attn_out,
                )?;
                if !tier_a {
                    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, total_act);
                }
                // (When tier_a && need_f32_attn_out, the helper already
                // propagated bf16->f32 internally; the previously-explicit
                // outer sync is now redundant.)
            }
        }

        // 3. Attn residual + post-attention norm at M=N.
        let rc = if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(ao_bf), Some(s2_bf)) =
                (&buf.hidden_bf16, &buf.attn_out_bf16, &buf.scratch2_bf16)
            {
                unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), ao_bf.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        s2_bf.as_mut_ptr(),
                        n as i32, hidden_size as i32, eps,
                    )
                }
            } else {
                let r = unsafe {
                    elementwise::laiath_esimd_add(
                        buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                        total_act as i32,
                    )
                };
                if r != 0 { return Err(anyhow::anyhow!("batched_n: attn residual at {il}")); }
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                        buf.scratch2.as_mut_ptr(),
                        n as i32, hidden_size as i32, eps,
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
            if r != 0 { return Err(anyhow::anyhow!("batched_n: attn residual at {il}")); }
            bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, total_act);
            bf16_hidden_valid.set(true);
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                    buf.scratch2.as_mut_ptr(),
                    n as i32, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, total_act);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n: post-attn norm at {il}")); }
        // CB Phase 3 (2026-05-21): skip f32 mirror-back when bf16
        // fast path is active. MoE q4km_routed_fused / shexp multi-M
        // consume hidden_bf16 / scratch2_bf16 directly (moe.rs:271-274,
        // moe.rs:495-505). f32 mirrors are only needed for the slow
        // path (LAIATH_BATCHED_MOE_BF16=0). Saves 2 launches/layer ×
        // 40 layers = 80 kernel events/round.
        // ADR-007 dense-FFN path (Qwen3.8-27B-Dense) only ever writes/reads
        // the f32 scratch buffers, never the bf16 shadows the MoE path
        // maintains — so the f32 mirror-in must run even when the bf16
        // shadow path is otherwise active (`use_batched_moe_bf16` below).
        let need_f32_mirror_for_moe =
            std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() == Some("0")
            || !bf16_hidden_valid.get()
            // moe_forward_streaming_qwen reads its normed input from f32 `buf.scratch2` (verify.rs:1618).
            || moe_streaming
            || layer.dense_mlp.is_some()
            // MiniCPM5 MoE reads its normed input only from f32 `buf.scratch2`.
            || weights.config.expert_gating_sigmoid;
        if need_f32_mirror_for_moe {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, total_act);
            bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, total_act);
        }

        // 4. MoE at M=N — existing kernel handles N independent tokens.
        // Mirror fast_batched_verify's bf16/f32 dispatch: when
        // LAIATH_BATCHED_MOE_BF16 != "0" and bf16 shadows are valid,
        // run the fused MoE bf16 path (kernel writes moe_accum_bf16
        // directly, no post-sync). Otherwise fall back to f32 + sync.
        // This is the fix for the previously hardcoded bf16_io_ok=false
        // which forced the slower f32 path on every MoE layer.
        let use_batched_moe_bf16 =
            std::env::var("LAIATH_BATCHED_MOE_BF16").ok().as_deref() != Some("0");
        if moe_streaming {
            // SSD offload: the scattered dispatch is the sole authoritative writer of moe_accum_bf16
            // (verify.rs:1628-1646), so no bf16 re-sync follows.
            if decode_order {
                crate::model::utils::record_decode_order_decline(
                    "moe_ssd_streaming", "SSD streaming MoE has no decode-order form");
            }
            weights.with_decode_expert_cache(|ec| {
                crate::model::layers::moe::moe_forward_streaming_qwen(
                    &layer.moe, weights, &mut buf, n, true, gpu, il, ec,
                    &mut ssd_prefetch,
                )
            })?;
        } else if use_batched_moe_bf16 {
            let _moe_bf16_guard = MoeBf16IoGuard::new();
            ffn_forward(layer, weights, &mut buf, n, gpu, il)?;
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
            ffn_forward(layer, weights, &mut buf, n, gpu, il)?;
            bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, total_act);
        }

        // 5. FFN residual: hidden += moe_accum, with optional cross-layer fuse.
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
                        n as i32, hidden_size as i32, eps,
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
        if rc != 0 { return Err(anyhow::anyhow!("batched_n: FFN residual at {il}")); }
        // Skip f32-hidden mirror-back at end of layer when bf16 fast
        // path is active (next layer's attn_norm reads hidden_bf16
        // directly via line 4147 fast-path branch). Saves 1 launch
        // per layer × 40 = 40 kernel events / round.
        if !bf16_hidden_valid.get() {
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, total_act);
        }
    }

    // 6. Final output_norm + batched LM head + N argmaxes.
    let rc = if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
        unsafe {
            elementwise::laiath_esimd_rms_norm_bf16(
                h_bf.as_ptr(), weights.output_norm.as_ptr(), s_bf.as_mut_ptr(),
                n as i32, hidden_size as i32, eps,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                n as i32, hidden_size as i32, eps,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n: final output_norm")); }
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, total_act);

    // C-ROT: lm head input R5120 for the [N, hidden] batch (copy-then-rotate). A rotated
    // model (`config.hadamard` set) never reaches batched N-session decode (the `can_fast` gate in
    // `laiath-engine` `state.rs` excludes it); kept for consistency.
    let lm_in_base = match weights.hadamard.as_ref() {
        Some(h) => {
            let src = buf.scratch.as_ptr();
            crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, src, n, hidden_size, None, gpu)?
        }
        None => buf.scratch.as_ptr(),
    };

    // Batched LM head [N, hidden] → [N, vocab].
    if weights.output_dtype == 2 && weights.output_soa.is_some()
        && (vocab_size % 32) == 0 && (hidden_size % 32) == 0
    {
        if let Some((scales, qs)) = &weights.output_soa {
            let rc = unsafe {
                dequant::laiath_esimd_dpas_gemm_q4_0_soa(
                    scales.as_ptr(), qs.as_ptr(),
                    buf.scratch.as_ptr(), logits_batch_ptr,
                    n as i32, vocab_size as i32, hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_n: LM head DPAS failed")); }
        }
    } else {
        let kq_ok = n >= 2 && n <= 15 && weights.output_kq_soa.is_some()
            && buf.scratch_bf16.is_some();
        let mut done = false;
        if kq_ok {
            let scr_bf = buf.scratch_bf16.as_ref().unwrap();
            let rc = unsafe {
                crate::model::utils::quant_matvec_bf16in_kq_m(
                    weights.output_dtype, &weights.output_kq_soa,
                    scr_bf.as_ptr(), logits_batch_ptr,
                    vocab_size as i32, hidden_size as i32, n as i32,
                )
            };
            done = rc == 0;
        }
        if !done {
            for i in 0..n {
                let ip = unsafe { lm_in_base.offset((i * hidden_size) as isize) };
                let op = unsafe { logits_batch_ptr.add(i * vocab_size) };
                let rc = unsafe {
                    crate::model::utils::quant_matvec_batched_soa_kq(
                        weights.output_dtype,
                        weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                        ip, op,
                        1, vocab_size as i32, hidden_size as i32, gpu,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_n: LM head fallback row {i}")); }
            }
        }
    }

    // Per-row next-token reduction over the [N, vocab] logits batch.
    //   * Default (no logprobs): N argmaxes via `laiath_argmax_f32_m`
    //     (uniform mask) / per-row `laiath_argmax_f32` — byte-for-byte
    //     the prior path.
    //   * #512 logprobs: when ANY row wants logprobs, run
    //     `laiath_logprobs_topk_rows` over [N, vocab] (top-1 == argmax),
    //     reading back [N] logsumexp + [N*k] ids/logits. Non-logprobs rows
    //     still take their next token from `out_topk_ids[row*k+0]`.
    let (argmax_host, row_logprobs) = ar_next_tokens(
        gpu, logits_batch_ptr, argmax_dev_ptr, n, vocab_size, eos_id, mask_eos_flags,
        want_logprobs_flags, any_want_logprobs, lp_k)?;

    // Advance each session's pos by 1.
    for s in sessions.iter_mut() {
        s.pos += 1;
    }

    // Restore the scratch buffer + pointer-array buffers to the primary
    // cache for reuse. Re-arm `multi_seq_len = n` only on success (we
    // deferred this from the alloc path so an Err mid-step leaves the
    // cache in a sound re-allocate-fresh state — see comment at the
    // top of this function).
    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = n;
    gpu_caches[0].gdn_ptr_arr_state = Some(gdn_ptr_state);
    gpu_caches[0].gdn_ptr_arr_conv = Some(gdn_ptr_conv);
    gpu_caches[0].gdn_ptr_arr_conv_new = Some(gdn_ptr_conv_new);
    gpu_caches[0].gdn_ptr_arr_cap = cap_needed;
    gpu_caches[0].verify_rows_m = Some(n);

    Ok(BatchedDecodeResult {
        next_tokens: argmax_host.iter().map(|&x| x as u32).collect(),
        logprobs: row_logprobs,
    })
}

/// Per-row next-token reduction over a `[n, vocab]` f32 logits batch (shared by the bf16 batched
/// decode and the rotated `batched_rot_n_m_qwen` AR arm; body moved verbatim from the inner fn).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn ar_next_tokens(
    gpu: &GpuDevice,
    logits_batch_ptr: *mut f32,
    argmax_dev_ptr: *mut i32,
    n: usize,
    vocab_size: usize,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_logprobs_flags: &[bool],
    any_want_logprobs: bool,
    lp_k: usize,
) -> Result<(Vec<i32>, Vec<Option<TokenLogprobs>>), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    let all_same_mask = mask_eos_flags.iter().all(|&m| m == mask_eos_flags[0]);
    let mut argmax_host = vec![0i32; n];
    let mut row_logprobs: Vec<Option<TokenLogprobs>> = vec![None; n];

    if any_want_logprobs {
        // On-demand logprobs scratch (opt-in path only; default path never
        // allocates these). `[N]` lse + `[N*k]` ids/logits.
        let d_lse = gpu.alloc::<f32>(n)?;
        let d_ids = gpu.alloc::<i32>(n * lp_k)?;
        let d_top = gpu.alloc::<f32>(n * lp_k)?;

        if all_same_mask {
            let rc = unsafe {
                elementwise::laiath_logprobs_topk_rows(
                    logits_batch_ptr as *const f32, vocab_size as i32,
                    eos_id as i32, if mask_eos_flags[0] { 1 } else { 0 },
                    lp_k as i32, d_lse.as_mut_ptr(), d_ids.as_mut_ptr(),
                    d_top.as_mut_ptr(), n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_n: logprobs_topk_rows failed")); }
        } else {
            // Non-uniform EOS mask + logprobs: per-row m=1 launches so each
            // row honors its own mask flag.
            for i in 0..n {
                let row_ptr = unsafe { (logits_batch_ptr as *const f32).add(i * vocab_size) };
                let rc = unsafe {
                    elementwise::laiath_logprobs_topk_rows(
                        row_ptr, vocab_size as i32, eos_id as i32,
                        if mask_eos_flags[i] { 1 } else { 0 }, lp_k as i32,
                        d_lse.as_mut_ptr().add(i),
                        d_ids.as_mut_ptr().add(i * lp_k),
                        d_top.as_mut_ptr().add(i * lp_k),
                        1,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("batched_n: logprobs row {i}")); }
            }
        }

        let mut lse_host = vec![0.0f32; n];
        let mut ids_host = vec![0i32; n * lp_k];
        let mut top_host = vec![0.0f32; n * lp_k];
        d_lse.copy_to_host(&mut lse_host)?;
        d_ids.copy_to_host(&mut ids_host)?;
        d_top.copy_to_host(&mut top_host)?;

        for i in 0..n {
            // Greedy next token = top-1 (== argmax, same tie-break).
            argmax_host[i] = ids_host[i * lp_k];
            if want_logprobs_flags[i] {
                let logsumexp = lse_host[i];
                let chosen_logprob = top_host[i * lp_k] - logsumexp;
                let top: Vec<(u32, f32)> = (0..lp_k)
                    .filter(|&j| ids_host[i * lp_k + j] >= 0)
                    .map(|j| {
                        (ids_host[i * lp_k + j] as u32,
                         top_host[i * lp_k + j] - logsumexp)
                    })
                    .collect();
                row_logprobs[i] = Some(TokenLogprobs { chosen_logprob, top });
            }
        }
    } else if all_same_mask {
        let rc = unsafe {
            elementwise::laiath_argmax_f32_m(
                logits_batch_ptr as *const f32,
                vocab_size as i32, eos_id as i32,
                if mask_eos_flags[0] { 1 } else { 0 },
                argmax_dev_ptr,
                n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n: argmax_m failed")); }
        // Manual D→H since we only have a raw ptr to the cached USM buffer.
        unsafe {
            let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                argmax_host.as_mut_ptr() as *mut u8,
                argmax_dev_ptr as *const u8,
                (n * std::mem::size_of::<i32>()) as i64,
            );
            if rc != 0 { return Err(anyhow::anyhow!("batched_n: argmax D→H failed")); }
        }
    } else {
        for i in 0..n {
            let row_ptr = unsafe { (logits_batch_ptr as *const f32).add(i * vocab_size) };
            let out_ptr = unsafe { argmax_dev_ptr.add(i) };
            let rc = unsafe {
                elementwise::laiath_argmax_f32(
                    row_ptr, vocab_size as i32, eos_id as i32,
                    if mask_eos_flags[i] { 1 } else { 0 },
                    out_ptr,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_n: argmax row {i}")); }
        }
        unsafe {
            let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
                argmax_host.as_mut_ptr() as *mut u8,
                argmax_dev_ptr as *const u8,
                (n * std::mem::size_of::<i32>()) as i64,
            );
            if rc != 0 { return Err(anyhow::anyhow!("batched_n: argmax D→H failed")); }
        }
    }

    Ok((argmax_host, row_logprobs))
}
