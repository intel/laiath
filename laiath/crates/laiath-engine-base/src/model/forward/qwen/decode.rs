// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen decode-step (single-token) phase.
//!
//! Issue #643. Extracted from forward/qwen/mod.rs. Hosts the four
//! decode entry points used by the bench / API path:
//!
//!   - `decode_step` (back-compat: returns full logits)
//!   - `decode_step_fast` (on-device argmax + optional hidden state)
//!   - `decode_step_fast_logprobs` (#512: logprobs of chosen + top-k alts)
//!   - `decode_step_impl_qwen` (the single-token decode body all three
//!     wrap; called by verify.rs's per-tok rollback fallback too)

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use crate::model::weights::{ModelWeights, LayerType, LayerWeights};
use crate::model::scratch::ScratchBuffers;
use crate::model::forward_result::{ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K, FastDecodeResult, DecodeOpts};
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::{
    save_npy, embed_lookup_rot,
    has_bf16_matvec_input,
    quant_matvec_bf16in,
};

#[allow(unused_imports)]
use super::layer_dispatch::*;
#[allow(unused_imports)]
use super::phase_state::*;
use crate::model::bf16_act;

/// ADR-B70 A1 step 1: one-shot log of which GDN decode-state residency path
/// (GPU-resident pointer-swap vs D<->H fallback) a layer takes, so a run
/// reveals whether the fallback is ever live without inferring it from
/// source reading. One-shot per (il, path) to avoid flooding the decode
/// hot path. Instrumentation only -- does not affect dispatch.
fn gdn_log_residency_once(il: usize, gpu_resident: bool) {
    use std::collections::HashSet;
    use std::sync::Mutex;
    static SEEN: std::sync::OnceLock<Mutex<HashSet<(usize, bool)>>> = std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| Mutex::new(HashSet::new()));
    let mut seen = seen.lock().unwrap();
    if seen.insert((il, gpu_resident)) {
        let path = if gpu_resident { "gpu_resident" } else { "host_roundtrip" };
        eprintln!("[LAIATH][gdn-residency] il={il} path={path}");
    }
}

/// Decode step: process a single new token using the KV cache from `session`.
///
/// Computes the forward pass for one token at position `session.pos`,
/// using cached K/V for FA layers and the saved GDN recurrent state.
/// Appends the new K/V to the session cache and increments `session.pos`.
///
/// Returns logits for the new token.
#[cfg(feature = "sycl")]
pub fn decode_step(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    grammar_mask: Option<&laiath_grammar::SimpleVob>,
) -> Result<ForwardResult, anyhow::Error> {
    decode_step_impl_qwen(weights, token_id, session, gpu, gpu_cache, DecodeOpts::default(), grammar_mask)
}

/// Fast decode step: same pipeline as `decode_step`, but
///   * runs argmax on-device (with optional eos masking) and returns only the
///     winning token — saving the 993 KB logits D->H per step,
///   * skips the MTP hidden_state D->H unless `want_hidden=true`.
///
/// Used by the bench greedy path and the OpenAI-API greedy (non-sampling) path
/// when MTP speculative decoding is disabled.
#[cfg(feature = "sycl")]
pub fn decode_step_fast(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
) -> Result<FastDecodeResult, anyhow::Error> {
    decode_step_fast_impl(weights, token_id, session, gpu, gpu_cache, eos_id, mask_eos, want_hidden, false)
}

/// `decode_step_fast` for single-session AR callers (S1 quality WP4, DA-7): identical, but sets
/// `DecodeOpts::mc5_prefetch_ok` so the MiniCPM5 predictor prefetch hook may run. The verify m=1
/// short-circuit calls `decode_step_fast` instead and leaves the flag false.
#[cfg(feature = "sycl")]
pub fn decode_step_fast_ar(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
) -> Result<FastDecodeResult, anyhow::Error> {
    decode_step_fast_impl(weights, token_id, session, gpu, gpu_cache, eos_id, mask_eos, want_hidden, true)
}

#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn decode_step_fast_impl(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    want_hidden: bool,
    mc5_prefetch_ok: bool,
) -> Result<FastDecodeResult, anyhow::Error> {
    // G2 (perf-visibility #606): AR decode forward, b=1, m=1.
    let _fwd = laiath_kernels::trace::FwdScope::new("ar_decode|b=1|m=1");
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::Decode);
    let opts = DecodeOpts {
        want_logits: false,
        want_hidden,
        mask_eos,
        eos_id,
        skip_lm_head: false,
        store_hidden_to: None,
        want_logprobs: false,
        top_logprobs_k: 0,
        mc5_prefetch_ok,
    };
    // `decode_step_fast` never runs with an active grammar (see `can_fast`'s
    // `slot.grammar.is_none()` gate in state.rs) so the sparse LM-head path
    // never fires here — pass `None`.
    let r = decode_step_impl_qwen(weights, token_id, session, gpu, gpu_cache, opts, None)?;
    Ok(FastDecodeResult {
        next_token: r.next_token.expect("decode_step_impl_qwen must populate next_token"),
        hidden_state: r.hidden_state,
        logprobs: r.logprobs,
    })
}

/// #512: like `decode_step_fast` but additionally runs the logprobs device
/// kernel (`laiath_logprobs_topk_rows`) and returns the chosen token's
/// logprob + top-`k` alternatives. The chosen token is the kernel's top-1
/// (== greedy argmax). Copies back only `1 + 2k` small entries — never the
/// 993 KB logits tensor.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn decode_step_fast_logprobs(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    top_logprobs_k: u8,
) -> Result<FastDecodeResult, anyhow::Error> {
    decode_step_fast_logprobs_impl(weights, token_id, session, gpu, gpu_cache, eos_id, mask_eos, top_logprobs_k, false)
}

/// `decode_step_fast_logprobs` for single-session AR callers (sets `mc5_prefetch_ok`, DA-7).
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn decode_step_fast_logprobs_ar(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    top_logprobs_k: u8,
) -> Result<FastDecodeResult, anyhow::Error> {
    decode_step_fast_logprobs_impl(weights, token_id, session, gpu, gpu_cache, eos_id, mask_eos, top_logprobs_k, true)
}

#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
fn decode_step_fast_logprobs_impl(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    eos_id: u32,
    mask_eos: bool,
    top_logprobs_k: u8,
    mc5_prefetch_ok: bool,
) -> Result<FastDecodeResult, anyhow::Error> {
    let opts = DecodeOpts {
        want_logits: false,
        want_hidden: false,
        mask_eos,
        eos_id,
        skip_lm_head: false,
        store_hidden_to: None,
        want_logprobs: true,
        top_logprobs_k: top_logprobs_k.min(MAX_TOP_LOGPROBS_K as u8),
        mc5_prefetch_ok,
    };
    // Same reasoning as `decode_step_fast`: never reached with an active
    // grammar, so no sparse LM-head path here.
    let r = decode_step_impl_qwen(weights, token_id, session, gpu, gpu_cache, opts, None)?;
    Ok(FastDecodeResult {
        next_token: r.next_token.expect("decode_step_impl_qwen must populate next_token"),
        hidden_state: r.hidden_state,
        logprobs: r.logprobs,
    })
}

/// S5 prefetch hook, step start: tell the pool whether this row counts into the §C-COUNT counters
/// (false for a sequence's first decode row, which has no t-1 state).
#[cfg(feature = "sycl")]
fn mc5_pf_set_scored(weights: &ModelWeights, scored: bool) {
    if let Ok(mut g) = weights.mc5_offload.lock() {
        if let Some(st) = g.as_mut() {
            st.pool.set_scored(scored);
        }
    }
}

/// S5 prefetch hook, before block `il`'s FFN: read its `ffn_norm` (one D2H), score block `il + 1`
/// from it and the previous row's state, and enqueue that set's copies without waiting. The MoE
/// still computes the router's real top-16, so this never changes the output.
#[cfg(feature = "sycl")]
fn mc5_pf_before_ffn(
    weights: &ModelWeights,
    scratch2: &laiath_kernels::gpu::DeviceBuffer<f32>,
    il: usize,
    hidden_size: usize,
) -> Result<(), anyhow::Error> {
    let mut x = vec![0f32; hidden_size];
    scratch2.copy_to_host(&mut x)?;
    let pred = crate::model::expert_prefetch::mc5_prefetch_with(|rt| {
        rt.record_norm(il, &x);
        rt.predict(il)
    })
    .flatten();
    if let Some(ids) = pred {
        let mut g = weights.mc5_offload.lock()
            .map_err(|_| anyhow::anyhow!("minicpm5 prefetch: pool lock poisoned"))?;
        if let Some(st) = g.as_mut() {
            st.pool.prefetch(il + 1, &ids)?;
        }
    }
    Ok(())
}

/// S5 prefetch hook, after block `il`'s FFN: keep the router's real top-16 for the step's push.
#[cfg(feature = "sycl")]
fn mc5_pf_after_ffn(
    topk_idx: &laiath_kernels::gpu::DeviceBuffer<i32>,
    il: usize,
) -> Result<(), anyhow::Error> {
    let mut ids = [0i32; crate::model::router_predictor::TOP_K];
    topk_idx.copy_to_host(&mut ids)?;
    crate::model::expert_prefetch::mc5_prefetch_with(|rt| rt.record_topk(il, &ids));
    Ok(())
}

#[cfg(feature = "sycl")]
pub(crate) fn decode_step_impl_qwen(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut GpuSessionCache>,
    opts: DecodeOpts,
    grammar_mask: Option<&laiath_grammar::SimpleVob>,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // memprof: one-shot stage marker for the first decode step of any arch (no-op unless LAIATH_MEMTRACE_LOG is set).
    {
        static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !FIRST.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::memtrace::stage("decode_first");
        }
    }

    // Stage C.3: Gemma 4 decode — dispatch to gemma4_layer_decode for
    // per-layer body. Routes K/V through the paged pool and uses the
    // Stage C.4 paged-decode SDP kernels with window_len from
    // Gemma4Config.sliding_window for SWA layers.
    if crate::model::arch_dispatch::is_gemma4(weights) {
        return crate::model::forward_gemma4::decode_step_gemma4(weights, token_id, session, gpu, gpu_cache, opts);
    }

    if crate::model::arch_dispatch::is_qwen4exp(weights) {
        return crate::model::forward::qwen4exp::decode_step_qwen4exp(weights, token_id, session, gpu, gpu_cache, opts);
    }

    if crate::model::arch_dispatch::is_qwen4moe(weights) {
        return crate::model::forward::qwen4moe::decode_step_qwen4moe(weights, token_id, session, gpu, gpu_cache, opts);
    }

    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        return crate::model::arch::inkling2_loop::driver::decode_step_inkling2(weights, token_id, session, gpu, gpu_cache, opts);
    }

    // Llama (MiniCPM5): dense all-FA decode with the K2 paged HD 128 kernel.
    if crate::model::arch_dispatch::is_llama(weights) {
        return crate::model::forward::llama::decode_step_llama(weights, token_id, session, gpu, gpu_cache, opts);
    }
    // muse-glimmer (sliding window + NoPE global attention): own paged decode step.
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        return crate::model::forward::muse_glimmer::decode::decode_step_muse_glimmer(weights, token_id, session, gpu, gpu_cache, opts);
    }

    let pos = session.pos;
    let seq_q = 1usize; // single new token
    let seq_k = pos + 1; // full context including new token

    let hidden_size = weights.hidden_size;

    assert!(pos > 0, "decode_step() requires a prefilled session (pos > 0)");
    assert!(seq_k <= session.max_context, "context overflow: {} > {}", seq_k, session.max_context);

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[decode_step] pos={pos}, seq_k={seq_k}");
    }

    let t_step_start = std::time::Instant::now();

    // Use persistent scratch buffers from gpu_cache, or allocate fresh
    let mut owned_buf: Option<ScratchBuffers> = None;
    if gpu_cache.is_none() || gpu_cache.as_ref().unwrap().scratch.is_none() {
        owned_buf = Some(ScratchBuffers::alloc_soa(gpu, seq_q, 1, weights)?);
    }
    // Take scratch from gpu_cache if available, otherwise use owned
    let mut buf = if let Some(ref mut gc) = gpu_cache {
        if gc.scratch.is_none() {
            gc.scratch = owned_buf.take();
        }
        gc.scratch.take().unwrap()
    } else {
        owned_buf.take().unwrap()
    };

    let t_after_alloc = std::time::Instant::now();

    // Position ID for the new token. M-RoPE (Phase 3, image-support epic):
    // decode never introduces new image tokens, so all 3 axes are
    // identical — `session.pos + session.mrope_position_delta` (mirrors
    // transformers' decode-time `position_ids = cache_position +
    // rope_deltas`). When no image was ever prefilled,
    // `mrope_position_delta == 0` so this is exactly `pos`, bit-identical
    // to today (regression guard). `buf.positions` is row-major by axis
    // (3 i32s here); RoPE kernels read all 3 axes via `mrope_axis_of_slot`,
    // which degenerates to plain 1D RoPE when all 3 slots are equal.
    let mrope_pos = pos as i64 + session.mrope_position_delta;
    buf.positions.copy_from_host(&[mrope_pos as i32; 3])?;

    // Embedding lookup for the single new token — dtype-aware
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, &[token_id], hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), hidden_size);
    buf.hidden.copy_from_host(&hidden_host)?;
    // Do NOT sync embedding to hidden_bf16 here — Q4_0 embeddings have many
    // small values that round to bf16 zero, causing rms_norm denominator
    // divergence. hidden_bf16 stays stale until the first attn_norm writes
    // to scratch_bf16 via the f32→bf16 path, and the first residual-add
    // seeds hidden_bf16 from buf.hidden after the attention output is added.
    // The first layer's attn_norm falls back to f32 rms_norm (hidden_bf16
    // is invalid), which is correct since hidden is f32 from embedding.
    let bf16_hidden_valid = std::cell::Cell::new(false);

    let eps = 1e-6_f32;

    let profile = laiath_diag::diag_env!("LAIATH_PROFILE").is_ok();
    let mut t_gdn_state_io = std::time::Duration::ZERO;
    let mut t_gdn_compute = std::time::Duration::ZERO;
    let mut t_fa_kv_io = std::time::Duration::ZERO;
    let mut t_fa_compute = std::time::Duration::ZERO;
    let mut t_moe = std::time::Duration::ZERO;
    let mut t_residual_norm = std::time::Duration::ZERO;
    let mut _t_scratch_alloc = std::time::Duration::ZERO;
    // Offload-reload attribution (#528 perf): per-token cost of re-uploading
    // and re-converting the layers that don't fit resident. `load_layer`
    // lumps both into "overhead"; split them so we know whether the win is
    // in killing re-conversion (cache SOA in host RAM) or the H2D upload
    // (prefetch / expert-level offload).
    let mut t_offload_upload = std::time::Duration::ZERO;
    let mut t_offload_soa = std::time::Duration::ZERO;
    let mut n_offload_layers = 0usize;

    // Cross-layer fuse flag: when the previous layer's MoE residual was fused
    // with this layer's attn_norm (into scratch_bf16), skip the redundant norm.
    let mut skip_next_attn_norm = false;

    // WP-DK1 (MiniCPM5 m=1 decode launch fusion). Only the sigmoid-router arch
    // with bf16 shadows takes these; every other model keeps the old launches.
    let dk1_mc5 = weights.config.expert_gating_sigmoid && buf.scratch_bf16.is_some();
    buf.dk1_scratch_f32_fresh = false;
    buf.dk1_k2 = false;
    let dk2 = dk2_off();
    let mut dk2_normf32_used = false;
    let mut dk1_k1_used = false;
    let mut dk1_kvw = false;
    let mut dk1_n_fa = 0usize;
    if dk1_mc5 {
        // H1: build the per-token bundle `[k,v,bt] * n_fa ++ [pos, nblk]` (layout of
        // verify.rs n=1) and upload it with one H2D before layer 0.
        if let Some(ref gc) = gpu_cache {
            if let (Some(bts), Some(backing)) = (gc.fa_block_tables_dev.as_ref(), gc.fa_backing.as_ref()) {
                if gc.page_size > 0 && !gc.kv_format.is_turboquant() && gc.fa_backing_oscar.is_none() {
                    let n_fa = bts.len();
                    let k: Vec<u64> = (0..n_fa).map(|f| backing.k_mut_ptr(f) as u64).collect();
                    let v: Vec<u64> = (0..n_fa).map(|f| backing.v_mut_ptr(f) as u64).collect();
                    let bt: Vec<u64> = bts.iter().map(|b| b.as_ptr() as u64).collect();
                    let bundle = kv_write_bundle_n1(
                        &k, &v, &bt, pos as u64, gc.block_table_cap() as u64, gc.page_size as u64)?;
                    if buf.dk1_kv_bundle.as_ref().map_or(true, |b| b.len() < bundle.len()) {
                        buf.dk1_kv_bundle = Some(gpu.alloc::<u64>(bundle.len())?);
                    }
                    buf.dk1_kv_bundle.as_ref().unwrap().copy_from_host(&bundle)?;
                    dk1_kvw = true;
                    dk1_n_fa = n_fa;
                }
            }
        }
    }
    let fold_n = weights.layers.len();
    // Alias-to-`layers[il % fold_n]` ONLY under the LAIATH_DEBUG_FOLD_LAYERS
    // perf hack (`weights.fold_mode`). A partial cache (offload mode) also
    // has `fold_n < n_layers` but must fall through to on-demand
    // `load_layer`, not alias — aliasing an FA layer onto a cached GDN
    // layer panics in `gdn_state`. See ModelWeights::fold_mode.
    let fold_active = weights.fold_mode && fold_n > 0;

    // Cross-layer predictive-prefetch worker (Optimization 2) + evict worker.
    // A single persistent thread pair with bounded channels replaces the old
    // per-layer `std::thread::spawn`; completion is tracked via AtomicBool
    // instead of blocking `join()`. Created once per decode step, dropped
    // at scope exit (Drop joins the workers). Gated on SSD offload being on
    // at all (not on predict-prefetch) so the evict thread keeps the pool's
    // free_list reserve topped up even when predict-prefetch is disabled;
    // the per-layer prefetch trigger below still separately checks
    // `ssd_pool_predict_prefetch_enabled()`, so `try_prefetch()` stays a
    // no-op when that flag is off.
    let mut ssd_prefetch: Option<crate::model::layers::moe_qwen::SsdPrefetchState> =
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            let pf = crate::model::layers::moe_qwen::SsdPrefetchState::new();
            // Token-boundary evict trigger: refill the pool's free_list
            // reserve from this step's worst Occupied slots, on the
            // dedicated evict thread, non-blocking (see P3 in
            // the SSD-MoE prefetch tri-state slot plan, 2026-07-23).
            // Gated separately by ssd_pool_evict_thread_enabled() for the A/B
            // baseline (no background evict thread, sync-fallback only).
            if crate::model::expert_ssd_store::ssd_pool_evict_thread_enabled() {
                pf.try_evict(weights as *const ModelWeights as usize);
            }
            Some(pf)
        } else {
            None
        };

    // MiniCPM5 S5 predictor prefetch (S1 quality WP4, plan §C-PF): only single-session AR decode
    // (`mc5_prefetch_ok`, m = 1, not verify) with the knob on. Off = no hook call below.
    let mc5_pf = crate::model::expert_prefetch::mc5_prefetch_ctx(
        crate::model::expert_prefetch::mc5_prefetch_on(),
        opts.mc5_prefetch_ok,
        seq_q,
        opts.skip_lm_head,
        false,
        false,
    );
    if mc5_pf {
        let scored = crate::model::expert_prefetch::mc5_prefetch_with(|rt| rt.begin_step(pos)).unwrap_or(false);
        mc5_pf_set_scored(weights, scored);
    }

    for il in 0..weights.n_layers {
        // WP-DK2 NORMF32: set when the post-attn bf16 sync of `attn_out` is
        // deferred into the fused add+norm call below.
        let mut dk2_attn_sync_pending = false;
        let _s_layer = laiath_kernels::trace_span!("layer",
            "il={} kind={}",
            il,
            match weights.layer_types.get(il) {
                Some(crate::model::weights::LayerType::Gdn) => "gdn",
                Some(crate::model::weights::LayerType::FullAttention | crate::model::weights::LayerType::SlidingWindow) => "fa",
                None => "?",
            });
        // Expert-offload (#528 perf, default-on under offload): a layer that
        // would otherwise be reloaded+reconverted every token is instead
        // served from a resident, expert-skipped, converted layer kept in
        // `weights.decode_resident_layers` (built once — #2), and its MoE runs
        // via `moe_forward_streaming` + the ExpertCache (only the ~8 routed
        // experts/token uploaded — #1). Validated token-identical to baseline
        // (2026-06-02: 8/8 prompts, 104/104 tokens) at ~75-100x decode speed.
        // Only the offloaded layers take this path; resident layers keep their
        // normal fused-SOA MoE (the cached-SOA vs offloaded-AOS expert kernels
        // give the same greedy tokens — verified by the parity sweep). The
        // `resident_guard` holds the cached layer for the whole layer body.
        let eo_enabled = !fold_active && weights.decode_expert_offload_enabled();
        let expert_offload = eo_enabled && il >= weights.layers.len();
        let moe_streaming = expert_offload
            || crate::model::expert_ssd_store::moe_ssd_enabled();
        // The `None` initializer is only ever overwritten (never read) on the
        // `expert_offload` branch below, but the binding must live here (not
        // just in that branch) so `layer`'s borrow from `Some(map)` is valid
        // across the whole if/else — an unavoidable false-positive dead-store.
        #[allow(unused_assignments)]
        let mut resident_guard: Option<std::sync::MutexGuard<'_, std::collections::HashMap<usize, LayerWeights>>> = None;
        let owned_layer;
        let layer: &LayerWeights = if fold_active {
            &weights.layers[il % fold_n]
        } else if il < weights.layers.len() {
            &weights.layers[il]
        } else if expert_offload {
            // Build-once resident expert-skipped layer (#1 + #2). Lock the
            // map and keep the guard alive for the layer body; the resident
            // layer never moves, so the borrow is stable.
            {
                let mut map = weights.decode_resident_layers.lock().unwrap();
                if !map.contains_key(&il) {
                    gpu.sync();
                    let l = weights.build_decode_resident_layer(il, gpu)?;
                    map.insert(il, l);
                    n_offload_layers += 1; // counts a build, not a per-token reload
                }
                resident_guard = Some(map);
            }
            resident_guard.as_ref().unwrap().get(&il).unwrap()
        } else {
            // Legacy offload path: drain the queue before freeing the
            // previous offloaded layer's arenas (dropped at the end of the
            // prior iteration) and allocating this one — same reclaim
            // discipline as prefill. Without it, decode of an offloaded
            // layer can read a layer whose backing arena was freed/reused
            // mid-flight, corrupting output (#528 chassis).
            gpu.sync();
            if profile {
                let (l, up, soa) = weights.load_layer_timed(il, gpu)?;
                t_offload_upload += up;
                t_offload_soa += soa;
                n_offload_layers += 1;
                owned_layer = l;
            } else {
                owned_layer = weights.load_layer(il, gpu)?;
            }
            &owned_layer
        };

        let t_layer_start = std::time::Instant::now();

        // Prefetch next layer's largest weights into L3 cache while current layer executes.
        if il + 1 < weights.n_layers && (fold_active || il + 1 < weights.layers.len()) {
            let next_idx = if fold_active { (il + 1) % fold_n } else { il + 1 };
            let next = &weights.layers[next_idx];
            match next.layer_type {
                crate::model::weights::LayerType::Gdn => {
                    if let Some(ref gdn) = next.gdn {
                        gpu.prefetch(gdn.attn_qkv.as_ptr() as *const u8, gdn.attn_qkv.len() * 34 / 32);
                    }
                }
                crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                    if let Some(ref fa) = next.fa {
                        gpu.prefetch(fa.attn_q.as_ptr() as *const u8, fa.attn_q.len() * 34 / 32);
                    }
                }
            }
        }

        // attn_norm on single-token hidden state. Use bf16 rms_norm only when
        // hidden_bf16 has been seeded with valid data (after the first residual
        // add). Before that, use f32 rms_norm to avoid bf16 precision loss on
        // the raw embedding.
        let rc = if skip_next_attn_norm {
            skip_next_attn_norm = false;
            0 // scratch_bf16 was written by the fused MoE-residual+attn-norm at end of previous layer
        } else if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
                unsafe {
                    elementwise::laiath_esimd_rms_norm_bf16(
                        h_bf.as_ptr(), layer.attn_norm.as_ptr(), s_bf.as_mut_ptr(),
                        1, hidden_size as i32, eps,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                        1, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            // First layer: f32 rms_norm, then sync result to scratch_bf16.
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    1, hidden_size as i32, eps,
                )
            };
            if rc == 0 {
                bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden_size);
            }
            rc
        };
        if rc != 0 { return Err(anyhow::anyhow!("RMSNorm failed at layer {il}")); }

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                let t0 = std::time::Instant::now();
                let t1;

                if let Some(ref mut gc) = gpu_cache {
                    // GPU-resident path: state already on GPU, no D↔H
                    gdn_log_residency_once(il, true);
                    let gdn_idx = gc.sub_idx(il);
                    // CB Phase 3 lazy back-sync — see batched_decode_n_sessions.
                    // The dirty flag is set when a session was last decoded
                    // through the batched-N path; flushing here keeps the
                    // f32 mirror coherent before swapping into the kernel.
                    gc.flush_gdn_f32_shadow();
                    std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                    std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                    // Swap bf16 state shadows when available (bf16 GDN decode path)
                    if !gc.gdn_states_bf16.is_empty() {
                        if let Some(ref mut s) = buf.gdn_state_bf16 {
                            std::mem::swap(s, &mut gc.gdn_states_bf16[gdn_idx]);
                        }
                        if let Some(ref mut s) = buf.conv_state_gpu_bf16 {
                            std::mem::swap(s, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                        }
                    }

                    if profile { t_gdn_state_io += t0.elapsed(); }
                    t1 = std::time::Instant::now();

                    // bf16 GDN decode: when scratch_bf16/qkv_bf16 are present
                    // AND QKV+gate weights have bf16-in kernels (Q4_0 SOA),
                    // route AR (seq_q=1) through gdn_forward_batched_decode(m=1)
                    // so the _m kernel variants fire (matches verify path and
                    // old-repo AR trace). The batched path writes attn_out_bf16
                    // directly and calls sync_from_bf16 internally — no outer
                    // sync_to_bf16 needed. Fallback: legacy gdn_forward + sync.
                    // Source: OLD forward_int4.rs:6916-6932.
                    let gdn_ref = layer.gdn.as_ref().unwrap();
                    let gdn_bf16_batched_ok = buf.scratch_bf16.is_some()
                        && buf.qkv_bf16.is_some()
                        && has_bf16_matvec_input(gdn_ref.attn_qkv_dtype, &gdn_ref.attn_qkv_soa, &gdn_ref.attn_qkv_kq_soa)
                        && has_bf16_matvec_input(gdn_ref.attn_gate_dtype, &gdn_ref.attn_gate_soa, &gdn_ref.attn_gate_kq_soa);
                    if laiath_diag::diag_env!("LAIATH_DBG_DECODE_GDN").is_ok() {
                        eprintln!("[dbg-decode-gdn] il={il} offloaded={} qkv_dtype={} qkv_soa={} qkv_kq={} bf16_batched_ok={}",
                            il >= weights.layers.len(), gdn_ref.attn_qkv_dtype,
                            gdn_ref.attn_qkv_soa.is_some(), gdn_ref.attn_qkv_kq_soa.is_some(), gdn_bf16_batched_ok);
                    }
                    if gdn_bf16_batched_ok {
                        // AR steady-state: when bf16_hidden_valid is set
                        // and bf16 shadows are present, the post-attn-norm
                        // reads `attn_out_bf16` via the fused kernel and
                        // never consumes f32 attn_out. Skip the helper's
                        // internal bf16->f32 sync to save 1 launch/layer.
                        let gdn_need_f32_attn_out = !bf16_hidden_valid.get()
                            || buf.hidden_bf16.is_none()
                            || buf.scratch2_bf16.is_none();
                        gdn_forward_batched_decode(gdn_ref, weights, &mut buf, 1, gpu, il, None, None, None, gdn_need_f32_attn_out)?;
                    } else {
                        let gdn_has_bf16 = buf.qkv_bf16.is_some() && gdn_ref.attn_qkv_dtype == 2;
                        if !gdn_has_bf16 {
                            bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden_size);
                        }
                        // scratch_bf16_live=true: the top-of-loop attn-norm
                        // above keeps buf.scratch_bf16 live in every branch
                        // (rms_norm_bf16 direct-write, or f32 + sync_to_bf16).
                        // Moot in practice since bf16_prefill_ok requires
                        // seq_len>1 and this is the seq_q==1 decode path.
                        gdn_forward(gdn_ref, weights, &mut buf, seq_q, gpu, il,
                            None, true, false, true)?;
                        // bf16 GDN path syncs attn_out→attn_out_bf16 internally.
                        // f32 path needs explicit sync.
                        if !gdn_has_bf16 {
                            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
                        }
                    }

                    // Swap back (conv_state_gpu may have been swapped with conv_state_new inside)
                    std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                    std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                    if !gc.gdn_states_bf16.is_empty() {
                        if let Some(ref mut s) = buf.gdn_state_bf16 {
                            std::mem::swap(s, &mut gc.gdn_states_bf16[gdn_idx]);
                        }
                        if let Some(ref mut s) = buf.conv_state_gpu_bf16 {
                            std::mem::swap(s, &mut gc.gdn_conv_states_bf16[gdn_idx]);
                        }
                    }
                    // The bf16 path advanced the conv in bf16 only; the snapshot
                    // capture copies it to f32 (sync_gdn_conv_f32_for_capture).
                    gc.gdn_conv_f32_lags = crate::model::session_cache::gdn_conv_f32_lags_after_ar(
                        gc.gdn_conv_f32_lags, gdn_bf16_batched_ok, !gc.gdn_conv_states_bf16.is_empty());
                } else {
                    // Fallback: D↔H path
                    gdn_log_residency_once(il, false);
                    buf.gdn_state.copy_from_host(session.gdn_state(il))?;
                    let mut conv_state = session.gdn_conv_state(il).to_vec();

                    if profile { t_gdn_state_io += t0.elapsed(); }
                    t1 = std::time::Instant::now();

                    // D↔H fallback: bf16 GDN is only for GPU-resident path.
                    // Always sync here.
                    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden_size);
                    // scratch_bf16_live=true: see rationale above (top-of-loop
                    // attn-norm keeps the shadow live regardless of branch).
                    gdn_forward(layer.gdn.as_ref().unwrap(), weights, &mut buf, seq_q, gpu, il,
                        Some(&mut conv_state), false, false, true)?;
                    bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
                    session.gdn_conv_state_mut(il).copy_from_slice(&conv_state);
                    buf.gdn_state.copy_to_host(session.gdn_state_mut(il))?;
                }

                if profile { t_gdn_compute += t1.elapsed(); }
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                let t0 = std::time::Instant::now();
                // fa_forward_kv_only reads bf16 directly when all FA
                // projection dtypes support bf16in. Otherwise sync f32.
                {
                    let fa_ref = layer.fa.as_ref().unwrap();
                    let fa_can_bf16in = buf.scratch_bf16.is_some()
                        && has_bf16_matvec_input(fa_ref.attn_q_dtype, &fa_ref.attn_q_soa, &fa_ref.attn_q_kq_soa)
                        && has_bf16_matvec_input(fa_ref.attn_k_dtype, &fa_ref.attn_k_soa, &fa_ref.attn_k_kq_soa)
                        && has_bf16_matvec_input(fa_ref.attn_v_dtype, &fa_ref.attn_v_soa, &fa_ref.attn_v_kq_soa);
                    if !fa_can_bf16in {
                        bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden_size);
                    }
                }
                // WP-DK2 ROPEKV: hand the DK1 bundle pointers of this layer to the
                // rope kernel (it also writes K/V); only where the dk1 write below runs.
                use crate::model::layers::attention_qwen::{Dk2KvCtx, DK2_ROPEKV_CTX, DK2_ROPEKV_DONE, DK2_GATE_PTR, DK2_GATE_DONE};
                DK2_ROPEKV_DONE.with(|c| c.set(false));
                if dk1_kvw && !dk2.ropekv {
                    if let Some(ref gc) = gpu_cache {
                        let fa_idx = gc.sub_idx(il);
                        if fa_idx < dk1_n_fa {
                            let bp = buf.dk1_kv_bundle.as_ref().unwrap().as_ptr();
                            let base = 3 * fa_idx;
                            let tail = 3 * dk1_n_fa;
                            DK2_ROPEKV_CTX.with(|c| c.set(Some(Dk2KvCtx {
                                k: unsafe { bp.add(base) }, v: unsafe { bp.add(base + 1) },
                                bt: unsafe { bp.add(base + 2) },
                                pos: unsafe { bp.add(tail) }, nblk: unsafe { bp.add(tail + 1) },
                                page_size: gc.page_size as i32,
                            })));
                        }
                    }
                }
                let fa_kv_res = fa_forward_kv_only(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_q, gpu);
                DK2_ROPEKV_CTX.with(|c| c.set(None));
                fa_kv_res?;
                let dk2_rope_done = DK2_ROPEKV_DONE.with(|c| c.take());

                let kv_stride = weights.n_kv_heads * weights.head_dim;
                let n_heads = weights.n_heads;
                let n_kv = weights.n_kv_heads;
                let head_dim = weights.head_dim;
                let scale = 1.0 / (head_dim as f32).sqrt();

                // Step-2.2: FA-interior buffers (Q, gate, K, V, out) are transient
                // per-layer; bf16 precision is captured at the layer boundaries
                // (hidden_bf16, scratch_bf16, attn_out_bf16, moe_accum_bf16)
                // and the KV cache (bf16 write). The interior stays f32 for
                // arithmetic precision; no round-trips needed.
                let q_dim = n_heads * head_dim;
                let _ = q_dim; // suppress unused warning

                if let Some(ref mut gc) = gpu_cache {
                    let fa_idx = gc.sub_idx(il);

                    // P2.3-d — scatter-write directly to the shared pool
                    // via paged FFI and read via fa_decode_sdp_with_paging.
                    let use_paged = gc.page_size > 0;
                    let page_size_i32 = gc.page_size as i32;
                    let blocks_per_session = if use_paged {
                        session.max_context.div_ceil(gc.page_size) as i32
                    } else {
                        0
                    };
                    // Raw pointers captured before kernel calls that
                    // need &mut on `gc.fa_backing` — Rust borrow rules
                    // would otherwise require simultaneous &mut + &.
                    let (paged_k_dst, paged_v_dst, paged_bt) = if use_paged {
                        let bt = gc.fa_block_tables_dev.as_ref()
                            .expect("paged: fa_block_tables_dev set")
                            [fa_idx].as_ptr();
                        let (k, v) = if let Some(backing) = gc.fa_backing.as_ref() {
                            (backing.k_mut_ptr(fa_idx), backing.v_mut_ptr(fa_idx))
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        (k, v, bt)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null())
                    };

                    if gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                        && gc.fa_backing_tq.is_some()
                    {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        // Key compress: FP8 (k8v4) or 3-bit MSE (k3v4). Same FFI
                        // signature; the FP8 kernel writes 256 B/head + maxabs
                        // scale, the 3-bit kernel writes 96 B/head + RMS scale.
                        let rc = if gc.kv_format.tq_key_is_fp8() {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8_paged(
                                    buf.fa_k.as_ptr(),
                                    tq_backing.k_mut_ptr(fa_idx),
                                    tq_backing.k_scale_mut_ptr(fa_idx),
                                    paged_bt,
                                    blocks_per_session, page_size_i32,
                                    pos as i32, n_kv as i32,
                                    head_dim as i32, kv_stride as i32,
                                )
                            }
                        } else {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_paged(
                                    buf.fa_k.as_ptr(),
                                    tq_backing.k_mut_ptr(fa_idx),
                                    tq_backing.k_scale_mut_ptr(fa_idx),
                                    paged_bt,
                                    blocks_per_session, page_size_i32,
                                    pos as i32, n_kv as i32,
                                    head_dim as i32, kv_stride as i32,
                                )
                            }
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged TQ compress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_compress_values_paged(
                                buf.fa_v.as_ptr(),
                                tq_backing.v_mut_ptr(fa_idx),
                                tq_backing.v_scale_mut_ptr(fa_idx),
                                paged_bt,
                                blocks_per_session, page_size_i32,
                                pos as i32, n_kv as i32,
                                head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged TQ compress V failed")); }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some()
                    {
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress_paged(
                                buf.fa_k.as_ptr(),
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                osc.k_mut_ptr(fa_idx),
                                osc.k_scale_mut_ptr(fa_idx),
                                paged_bt, page_size_i32,
                                pos as i32, n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged OSCAR compress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress_paged(
                                buf.fa_v.as_ptr(),
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                osc.v_mut_ptr(fa_idx),
                                osc.v_scale_mut_ptr(fa_idx),
                                paged_bt, page_size_i32,
                                pos as i32, n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged OSCAR compress V failed")); }
                    } else if dk2_rope_done {
                        // WP-DK2 ROPEKV: the rope kernel already wrote K/V
                        // (same bundle pointers as the branch below).
                    } else if dk1_kvw && fa_idx < dk1_n_fa && !paged_k_dst.is_null() {
                        // WP-DK1 H1: one N=1/M=1 paged K+V write from the per-token
                        // bundle (byte-identical to the two single writes below).
                        let bp = buf.dk1_kv_bundle.as_ref().unwrap().as_ptr();
                        let base = 3 * fa_idx;
                        let tail = 3 * dk1_n_fa;
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged_m_nsess(
                                bp.add(base), bp.add(base + 1), bp.add(base + 2),
                                bp.add(tail), bp.add(tail + 1),
                                1, page_size_i32, kv_stride as i32, 1,
                                buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged decode N-session K/V write rc={rc}")); }
                    } else if !paged_k_dst.is_null() {
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged(
                                paged_k_dst, paged_bt,
                                0 /* fa_layer_rank — per-layer pool pre-offset */,
                                blocks_per_session, page_size_i32,
                                pos as i32, kv_stride as i32,
                                buf.fa_k.as_ptr(),
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged decode K write failed")); }
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged(
                                paged_v_dst, paged_bt,
                                0 /* fa_layer_rank */,
                                blocks_per_session, page_size_i32,
                                pos as i32, kv_stride as i32,
                                buf.fa_v.as_ptr(),
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged decode V write failed")); }
                    } else if gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                    {
                        // TQ write (flat): compress f32 K/V into packed format.
                        // Key kernel selected by preset (FP8 k8v4 vs 3-bit k3v4).
                        let rc = if gc.kv_format.tq_key_is_fp8() {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8(
                                    buf.fa_k.as_ptr(),
                                    gc.fa_kv_k_tq[fa_idx].as_mut_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_mut_ptr(),
                                    pos as i32, 1, n_kv as i32,
                                    head_dim as i32, kv_stride as i32,
                                )
                            }
                        } else {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys(
                                    buf.fa_k.as_ptr(),
                                    gc.fa_kv_k_tq[fa_idx].as_mut_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_mut_ptr(),
                                    pos as i32, 1, n_kv as i32,
                                    head_dim as i32, kv_stride as i32,
                                )
                            }
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("TQ compress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_compress_values(
                                buf.fa_v.as_ptr(),
                                gc.fa_kv_v_tq[fa_idx].as_mut_ptr(),
                                gc.fa_kv_v_tq_scale[fa_idx].as_mut_ptr(),
                                pos as i32, 1, n_kv as i32,
                                head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("TQ compress V failed")); }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2 {
                        // OSCAR INT2 decode write (#528): rotate + INT2-pack the
                        // single new token's K/V into the per-FA-layer OSCAR
                        // store at `pos`. Mirrors the TQ branch above and the
                        // OSCAR prefill compress (forward.rs:4441).
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress(
                                buf.fa_k.as_ptr(),
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                gc.fa_kv_k_oscar[fa_idx].as_mut_ptr(),
                                gc.fa_kv_k_oscar_scale[fa_idx].as_mut_ptr(),
                                pos as i32, 1, n_kv as i32,
                                head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("OSCAR decode compress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress(
                                buf.fa_v.as_ptr(),
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                gc.fa_kv_v_oscar[fa_idx].as_mut_ptr(),
                                gc.fa_kv_v_oscar_scale[fa_idx].as_mut_ptr(),
                                pos as i32, 1, n_kv as i32,
                                head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("OSCAR decode compress V failed")); }
                    } else if gc.kv_is_bf16 {
                        // Write new K/V directly to GPU cache at position `pos` — no D↔H!
                        // bf16 cache: convert-and-write in one kernel.
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_out(
                                gc.fa_kv_k_bf16[fa_idx].as_mut_ptr(), buf.fa_k.as_ptr(),
                                pos as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("KV write K (bf16) failed")); }
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_out(
                                gc.fa_kv_v_bf16[fa_idx].as_mut_ptr(), buf.fa_v.as_ptr(),
                                pos as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("KV write V (bf16) failed")); }
                    } else {
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos(
                                gc.fa_kv_k[fa_idx].as_mut_ptr(), buf.fa_k.as_ptr(),
                                pos as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("KV write K failed")); }

                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos(
                                gc.fa_kv_v[fa_idx].as_mut_ptr(), buf.fa_v.as_ptr(),
                                pos as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("KV write V failed")); }
                    }

                    if profile { t_fa_kv_io += t0.elapsed(); }
                    let t1 = std::time::Instant::now();

                    if laiath_diag::diag_env!("LAIATH_PROFILE_LAYERS").is_ok() {
                        gpu.sync();
                        let fa_proj_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!("    FA proj+kv: {fa_proj_ms:.2}ms");
                    }

                    // Decode SDP: dispatch ladder bf16 ESIMD → chunked → scalar → f32.
                    // Under paged: pass kv_pool_k/v (layer rank offset) + block_table.
                    // Under TQ: decompress packed → scratch bf16, then pass scratch as kv_bf16.
                    let is_tq = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx);
                    let key_fp8 = gc.kv_format.tq_key_is_fp8();
                    let is_tq_paged = is_tq && gc.fa_backing_tq.is_some();
                    // k8v4 (FP8 keys) cannot use the fused LGRF kernel (it is
                    // 3-bit-key only — centroid lookup + Q-FWHT). It reads via
                    // decompress→bf16-scratch→paged bf16 SDP (the OSCAR
                    // non-fused shape). k3v4 keeps the fused path.
                    let is_tq_fp8_paged = is_tq_paged && key_fp8;
                    // For AR-decode TQ-paged (k3v4 only): dispatch the
                    // FUSED-DEQUANT kernel (consumes packed K/V directly inside
                    // V2 LGRF). The post-#511 contract is shape-strict —
                    // Qwen3.6 FA (HD=256, n_h=16, n_kv=2, chunk_num_v2≤64). On
                    // any mismatch we fail loudly rather than fall back to the
                    // legacy decompress + bf16 SDP path (#481 documents it as
                    // numerically broken on conc=N AR cold).
                    // `tq_paged_fused_used` stays meaningful for the post-call
                    // gate that skips the unrelated bf16 SDP.
                    let mut tq_paged_fused_used = false;
                    if is_tq_paged && !key_fp8 {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let attend_len = (pos + 1) as i32;
                        // CS ladder from 2026-05-28 sweep — see
                        // batched_verify_n site for full comment.
                        let cs_v2 = if attend_len <= 4096 { 128 }
                            else if attend_len <= 8192 { 256 }
                            else if attend_len <= 24000 { 512 }
                            else if attend_len <= 48000 { 1024 }
                            else { 2048 };
                        let chunk_num_v2 = (attend_len + cs_v2 - 1) / cs_v2;
                        let qhpt = 2; // seq_q=1 in AR-decode
                        if !(chunk_num_v2 <= 64
                            && n_heads == 16 && n_kv == 2 && head_dim == 256)
                        {
                            return Err(anyhow::anyhow!(
                                "AR-decode TQ paged shape mismatch \
                                 (n_heads={n_heads}, n_kv={n_kv}, \
                                 head_dim={head_dim}, chunk_num_v2={chunk_num_v2})",
                            ));
                        }
                        // sp_blk = cs (no SLM, step-2 coop dequant ON).
                        let sp_blk_v2 = cs_v2;
                        let fused_rc = unsafe {
                            laiath_kernels::attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                                buf.fa_q.as_ptr(),
                                buf.fa_out.as_mut_ptr(),
                                buf.sdp_part_out.as_mut_ptr(),
                                buf.sdp_part_max.as_mut_ptr(),
                                buf.sdp_part_lse.as_mut_ptr(),
                                1, seq_k as i32,
                                n_heads as i32, n_kv as i32, head_dim as i32,
                                scale, pos as i32,
                                qhpt, sp_blk_v2, cs_v2,
                                tq_backing.k_ptr(fa_idx),
                                tq_backing.v_ptr(fa_idx),
                                tq_backing.k_scale_ptr(fa_idx),
                                tq_backing.v_scale_ptr(fa_idx),
                                gc.tq_key_centroids.as_ref().unwrap().as_ptr(),
                                std::ptr::null(),
                                paged_bt,
                                page_size_i32,
                                fa_idx as i32,
                            )
                        };
                        if fused_rc != 0 {
                            return Err(anyhow::anyhow!(
                                "AR-decode TQ fused SDP kernel rc={fused_rc} \
                                 at fa_idx={fa_idx}",
                            ));
                        }
                        tq_paged_fused_used = true;
                    }
                    // OSCAR INT2 paged decode read (#528): decompress the
                    // block-table-indexed pool [0..seq_k) into contiguous
                    // oscar_scratch_bf16, then feed SDP as bf16.
                    let is_oscar_paged = gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some();

                    // #528 STAGE 2 — fused dequant-in-attention decode.
                    // When LAIATH_OSCAR_FUSED_DECODE=1, replace the
                    // 2x decompress_paged (rotated-INT2 -> unrotated bf16
                    // scratch) + fa_decode_sdp_with_paging round-trip with a
                    // SINGLE kernel that reads packed INT2 K/V directly:
                    // rotate q once by R_k (forward), score against stored
                    // rotated+dequant keys, accumulate weighted rotated
                    // values, apply R_v once. The decompress step is ~98% of
                    // OSCAR decode-attention at long context (it re-applies
                    // the 256x256 rotation to every one of seq_k keys); the
                    // fused path applies it to the single query instead.
                    // Math proven equal to the decompress->SDP path
                    // (oscar_fused_kernel_parity ULT, cos 1.0 incl. real R).
                    let oscar_fused = is_oscar_paged
                        && std::env::var("LAIATH_OSCAR_FUSED_DECODE").as_deref() == Ok("1");
                    if oscar_fused {
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let sdp_scale = 1.0f32 / (head_dim as f32).sqrt();
                        let rc = unsafe {
                            laiath_kernels::attention::laiath_esimd_gqa_attention_oscar_decode_paged_lgrf(
                                buf.fa_q.as_ptr(),
                                buf.fa_out.as_mut_ptr(),
                                osc.k_ptr(fa_idx),
                                osc.v_ptr(fa_idx),
                                osc.k_scale_ptr(fa_idx),
                                osc.v_scale_ptr(fa_idx),
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                paged_bt,
                                page_size_i32,
                                seq_k as i32,
                                n_heads as i32,
                                n_kv as i32,
                                head_dim as i32,
                                sdp_scale,
                                0,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("OSCAR fused decode kernel rc={rc} fa_idx={fa_idx}")); }
                    }
                    if is_oscar_paged && !oscar_fused {
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.k_ptr(fa_idx), osc.k_scale_ptr(fa_idx), paged_bt,
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(), k_scratch,
                                page_size_i32, 0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged OSCAR decompress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.v_ptr(fa_idx), osc.v_scale_ptr(fa_idx), paged_bt,
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(), v_scratch,
                                page_size_i32, 0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged OSCAR decompress V failed")); }
                        if laiath_diag::diag_env!("LAIATH_DBG_OSCAR_PAGED").is_ok() && fa_idx == 0 {
                            gpu.sync();
                            let mut h = vec![0u16; (2 * half).min(2 * seq_k * kv_stride)];
                            scratch.copy_to_host(&mut h).ok();
                            let kf = |b: u16| f32::from_bits((b as u32) << 16);
                            let nf = h.iter().filter(|&&b| !kf(b).is_finite()).count();
                            let l2: f64 = h.iter().take(half).map(|&b| { let x = kf(b) as f64; x*x }).sum::<f64>().sqrt();
                            let n_pg = ((seq_k.div_ceil(gc.page_size)).min(8)).max(1);
                            let mut bt = vec![0i32; n_pg];
                            unsafe { std::ptr::copy_nonoverlapping(paged_bt, bt.as_mut_ptr(), n_pg); }
                            eprintln!("[dbg-oscar-paged] decode read fa0 seq_k={seq_k} K_L2={l2:.4} nf={nf} page_size={} bt[0..{n_pg}]={:?}",
                                gc.page_size, bt);
                        }
                    }
                    // k8v4 (FP8-key) paged decode read: decompress the
                    // block-table-indexed FP8 K + 4-bit V pool [0..seq_k) into
                    // the contiguous tq_scratch_bf16, then feed the paged bf16
                    // SDP via the synthetic single-block table (mirrors the
                    // OSCAR non-fused branch above). The 3-bit fused path is
                    // skipped for FP8 keys.
                    if is_tq_fp8_paged {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8_paged(
                                tq_backing.k_ptr(fa_idx), tq_backing.k_scale_ptr(fa_idx),
                                paged_bt, k_scratch,
                                blocks_per_session, page_size_i32,
                                0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged TQ-FP8 decompress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_values_paged(
                                tq_backing.v_ptr(fa_idx), tq_backing.v_scale_ptr(fa_idx),
                                paged_bt, v_scratch,
                                std::ptr::null(),
                                blocks_per_session, page_size_i32,
                                0, seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("paged TQ-FP8 decompress V failed")); }
                    }
                    let is_oscar = is_oscar_paged;
                    let (kk_bf16, kv_bf16) = if is_tq {
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        (scratch.as_ptr(), unsafe { scratch.as_ptr().add(half) })
                    } else if is_oscar {
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        (scratch.as_ptr(), unsafe { scratch.as_ptr().add(half) })
                    } else if !use_paged && gc.kv_is_bf16 {
                        (gc.fa_kv_k_bf16[fa_idx].as_ptr(), gc.fa_kv_v_bf16[fa_idx].as_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };
                    let (kk_f32, kv_f32) = if !use_paged && !gc.kv_is_bf16 && !is_tq && !is_oscar {
                        (gc.fa_kv_k[fa_idx].as_ptr(), gc.fa_kv_v[fa_idx].as_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };
                    // SDP read-pointer selection. OSCAR and k8v4 (FP8 keys) both
                    // feed decompressed contiguous bf16 scratch through the
                    // paged kernel via a synthetic single-block table
                    // (page_size = seq_k → block 0, slot p → scratch + p*stride).
                    let (paged_k_read, paged_v_read, paged_bt_read, paged_ps) = if is_oscar {
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let bt0 = gc.oscar_sdp_block_table.as_ref()
                            .expect("OSCAR enabled implies oscar_sdp_block_table set")
                            .as_ptr();
                        (
                            scratch.as_ptr(),
                            unsafe { scratch.as_ptr().add(half) },
                            bt0,
                            seq_k as i32,
                        )
                    } else if is_tq_fp8_paged {
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = seq_k * kv_stride;
                        let bt0 = gc.tq_sdp_block_table.as_ref()
                            .expect("k8v4 enabled implies tq_sdp_block_table set")
                            .as_ptr();
                        (
                            scratch.as_ptr(),
                            unsafe { scratch.as_ptr().add(half) },
                            bt0,
                            seq_k as i32,
                        )
                    } else {
                        (
                            paged_k_dst as *const u16,
                            paged_v_dst as *const u16,
                            paged_bt,
                            page_size_i32,
                        )
                    };
                    // Skip SDP when the fused OSCAR kernel already produced
                    // fa_out (it does the full decompress+score+AV+output),
                    // or when the TQ fused path ran.
                    if !tq_paged_fused_used && !oscar_fused {
                        // WP-DK2 GATE2: request the `_gated` SDP entry only where no
                        // pre-gate f32 `fa_out` reader remains (same condition as K2,
                        // and no DropKV tap, which reads the pre-gate output).
                        DK2_GATE_DONE.with(|c| c.set(false));
                        let gate2_req = dk1_mc5 && !dk2.gate2
                            && bf16_hidden_valid.get()
                            && buf.hidden_bf16.is_some()
                            && buf.scratch2_bf16.is_some()
                            && layer.fa.as_ref().map_or(false, |f| f.attn_gate.is_some())
                            && gc.dropkv_ring.is_none();
                        if gate2_req { DK2_GATE_PTR.with(|c| c.set(buf.fa_gate.as_ptr())); }
                        let sdp_res = crate::model::layers::attention::fa_decode_sdp_with_paging(
                            buf.fa_q.as_ptr(), kk_bf16, kv_bf16, kk_f32, kv_f32,
                            buf.fa_out.as_mut_ptr(),
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            gc.kv_is_bf16 || is_tq || is_oscar, 1, seq_k,
                            n_heads, n_kv, head_dim, scale, pos,
                            paged_k_read, paged_v_read, paged_bt_read,
                            paged_ps, fa_idx as i32,
                            /*window_len*/ 0,
                        );
                        DK2_GATE_PTR.with(|c| c.set(std::ptr::null()));
                        sdp_res?;
                    }

                    // DropKV tap: Q (SDP input) and a (SDP out, pre-gate), 1 row, f32.
                    if let Some(ring) = gc.dropkv_ring.as_mut() {
                        ring.push_rows(
                            fa_idx, buf.fa_q.as_ptr() as *const u8, false,
                            buf.fa_out.as_ptr() as *const u8, false, 1)?;
                    }

                    if laiath_diag::diag_env!("LAIATH_PROFILE_LAYERS").is_ok() {
                        gpu.sync();
                        let fa_attn_ms = (std::time::Instant::now() - t1).as_secs_f64() * 1000.0;
                        eprintln!("    FA attn: {fa_attn_ms:.2}ms");
                    }

                    // Tier A K-quant bf16io: skip redundant sync_to_bf16.
                    // First layer / fallback: need f32 attn_out for the
                    // non-bf16 residual add path, so sync bf16->f32 then.
                    // AR steady-state (bf16_hidden_valid + bf16 shadows)
                    // never consumes f32 attn_out — the post-attn-norm
                    // uses `laiath_fused_add_rms_norm_bf16` reading
                    // `attn_out_bf16` directly. Skip the helper's
                    // internal Tier A bf16->f32 sync in that case.
                    let need_f32_attn_out = !bf16_hidden_valid.get()
                        || buf.hidden_bf16.is_none()
                        || buf.scratch2_bf16.is_none();
                    // WP-DK1 K2: no f32 `fa_out` reader when need_f32_attn_out is false.
                    buf.dk1_k2 = dk1_mc5 && !need_f32_attn_out;
                    let tier_a = fa_apply_gate_and_out(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_q, gpu, need_f32_attn_out);
                    buf.dk1_k2 = false;
                    let tier_a = tier_a?;
                    if !tier_a {
                        // WP-DK2 NORMF32: defer the sync into the fused post-attn norm.
                        if dk1_mc5 && !dk2.normf32 && !need_f32_attn_out
                            && hidden_size % 64 == 0 && buf.attn_out_bf16.is_some() {
                            dk2_attn_sync_pending = true;
                        } else {
                            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
                        }
                    }
                    // (When tier_a && need_f32_attn_out, the helper
                    // already propagated bf16->f32 internally.)

                    if laiath_diag::diag_env!("LAIATH_PROFILE_LAYERS").is_ok() {
                        gpu.sync();
                        let fa_gate_ms = (std::time::Instant::now() - t1).as_secs_f64() * 1000.0;
                        eprintln!("    FA attn+gate+out: {fa_gate_ms:.2}ms");
                    }

                    if profile { t_fa_compute += t1.elapsed(); }
                } else {
                    // Fallback: D↔H path
                    let mut k_new = vec![0.0f32; kv_stride];
                    let mut v_new = vec![0.0f32; kv_stride];
                    buf.fa_k.copy_to_host(&mut k_new)?;
                    buf.fa_v.copy_to_host(&mut v_new)?;
                    session.write_fa_k(il, pos, &k_new);
                    session.write_fa_v(il, pos, &v_new);

                    let k_full = session.fa_k_slice(il, seq_k);
                    let v_full = session.fa_v_slice(il, seq_k);
                    let kv_full_buf_k = gpu.alloc::<f32>(seq_k * kv_stride)?;
                    let kv_full_buf_v = gpu.alloc::<f32>(seq_k * kv_stride)?;
                    kv_full_buf_k.copy_from_host(k_full)?;
                    kv_full_buf_v.copy_from_host(v_full)?;

                    if profile { t_fa_kv_io += t0.elapsed(); }
                    let t1 = std::time::Instant::now();

                    let rc = unsafe {
                        laiath_kernels::attention::laiath_gqa_attention(
                            buf.fa_q.as_ptr(),
                            kv_full_buf_k.as_ptr(),
                            kv_full_buf_v.as_ptr(),
                            buf.fa_out.as_mut_ptr(),
                            1, seq_k as i32,
                            n_heads as i32, n_kv as i32, head_dim as i32,
                            scale, pos as i32,
                        )
                    };
                    if rc != 0 { return Err(anyhow::anyhow!("Decode attention failed at layer {il}")); }

                    // Tier A K-quant bf16io: skip redundant sync_to_bf16.
                    // First layer / fallback: need f32 attn_out, sync back.
                    // AR steady-state path: see twin block above.
                    let need_f32_attn_out = !bf16_hidden_valid.get()
                        || buf.hidden_bf16.is_none()
                        || buf.scratch2_bf16.is_none();
                    // WP-DK1 K2: no f32 `fa_out` reader when need_f32_attn_out is false.
                    buf.dk1_k2 = dk1_mc5 && !need_f32_attn_out;
                    let tier_a = fa_apply_gate_and_out(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_q, gpu, need_f32_attn_out);
                    buf.dk1_k2 = false;
                    let tier_a = tier_a?;
                    if !tier_a {
                        // WP-DK2 NORMF32: defer the sync into the fused post-attn norm.
                        if dk1_mc5 && !dk2.normf32 && !need_f32_attn_out
                            && hidden_size % 64 == 0 && buf.attn_out_bf16.is_some() {
                            dk2_attn_sync_pending = true;
                        } else {
                            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
                        }
                    }
                    // (When tier_a && need_f32_attn_out, the helper
                    // already propagated bf16->f32 internally.)

                    if profile { t_fa_compute += t1.elapsed(); }
                }
            }
        }

        let t_res = std::time::Instant::now();



        // Fused: attn residual add + post_attention_norm (bf16 path).
        // fused_add_rms_norm_bf16 is bit-exact vs separate add_bf16+rms_norm_bf16
        // (validated by tests_ult/fused_add_norm_correctness.exe).
        // `post_norm_f32_fresh`: the f32 `scratch2` already holds the widened
        // bf16 post-norm (K1), so the sync_from_bf16 before the MoE FFN is skipped.
        let mut post_norm_f32_fresh = false;
        let rc = if bf16_hidden_valid.get() {
            if let (Some(h_bf), Some(ao_bf), Some(s2_bf)) =
                (&buf.hidden_bf16, &buf.attn_out_bf16, &buf.scratch2_bf16) {
                if dk1_mc5 {
                    // WP-DK1 K1: also writes the widened f32 `scratch2`, so the
                    // bf16->f32 sync before the MoE FFN is skipped below.
                    post_norm_f32_fresh = true;
                    dk1_k1_used = true;
                    // WP-DK2 NORMF32: the deferred `attn_out` -> bf16 sync and the
                    // `_f32out` norm as one launch (`attn_out_bf16` still written).
                    // Non-zero rc launched nothing: sync, then the HEAD norm.
                    let mut fused_rc = 1;
                    if dk2_attn_sync_pending {
                        fused_rc = unsafe {
                            elementwise::laiath_fused_add_rms_norm_f32add_bf16_f32out(
                                h_bf.as_mut_ptr(), buf.attn_out.as_ptr(),
                                layer.post_attention_norm.as_ptr(),
                                s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(),
                                ao_bf.as_mut_ptr(),
                                1, hidden_size as i32, eps,
                            )
                        };
                        if fused_rc == 0 {
                            dk2_normf32_used = true;
                        } else {
                            bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden_size);
                        }
                    }
                    if fused_rc == 0 {
                        0
                    } else {
                    unsafe {
                        elementwise::laiath_fused_add_rms_norm_bf16_f32out(
                            h_bf.as_mut_ptr(), ao_bf.as_ptr(),
                            layer.post_attention_norm.as_ptr(),
                            s2_bf.as_mut_ptr(), buf.scratch2.as_mut_ptr(),
                            1, hidden_size as i32, eps,
                        )
                    }
                    }
                } else {
                unsafe {
                    elementwise::laiath_fused_add_rms_norm_bf16(
                        h_bf.as_mut_ptr(), ao_bf.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        s2_bf.as_mut_ptr(),
                        1, hidden_size as i32, eps,
                    )
                }
                }
            } else {
                let r = unsafe {
                    elementwise::laiath_esimd_add(
                        buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                        hidden_size as i32,
                    )
                };
                if r != 0 { return Err(anyhow::anyhow!("Attn residual failed at layer {il}")); }
                unsafe {
                    elementwise::laiath_esimd_rms_norm(
                        buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                        buf.scratch2.as_mut_ptr(),
                        1, hidden_size as i32, eps,
                    )
                }
            }
        } else {
            // First layer: f32 add, seed bf16, then f32 norm + sync to bf16.
            let rc = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                    hidden_size as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("Attn residual failed at layer {il}")); }
            bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, hidden_size);
            bf16_hidden_valid.set(true);
            let r = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                    buf.scratch2.as_mut_ptr(),
                    1, hidden_size as i32, eps,
                )
            };
            if r == 0 {
                bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, hidden_size);
            }
            r
        };
        if rc != 0 { return Err(anyhow::anyhow!("Attn residual + FFN norm failed at layer {il}")); }

        if profile { t_residual_norm += t_res.elapsed(); }
        let t_moe_start = std::time::Instant::now();

        let moe_used_bf16 = buf.moe_accum_bf16.is_some()
            && buf.scratch2_bf16.is_some();

        // The shared expert uses bf16in matvec when use_bf16 (reads input_bf16
        // directly). Only sync bf16→f32 when the shared expert needs f32 input
        // (non-Q4_0 shared expert, or bf16 not active).
        if !moe_used_bf16 {
            bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, hidden_size);
        }
        if moe_streaming {
            if super::router_capture::enabled() {
                super::router_capture::note_streaming();
            }
            // moe_forward_streaming reads its normed MoE input from the f32
            // `buf.scratch2`. But the common bf16 decode path computes the
            // post-attn-norm via `laiath_fused_add_rms_norm_bf16`, which
            // writes ONLY `scratch2_bf16` — so f32 `scratch2` is STALE for
            // every layer past the first (the `!moe_used_bf16` sync above was
            // skipped). Feeding that stale input was THE expert-offload parity
            // bug: it produced a structurally different MoE output (top-1
            // collapsed to token 220 regardless of context). Sync the fresh
            // bf16 normed hidden into f32 scratch2 before streaming reads it.
            if moe_used_bf16 {
                bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, hidden_size);
            }
            // #1: only the ~8 routed experts/token are fetched (ExpertCache),
            // not all 256. Routed via the ExpertCache for EVERY layer so all
            // layers use the SAME (AOS) routed-expert kernel — uniform with
            // the offloaded layers, avoiding the SOA-vs-AOS divergence. The
            // cached layer's `layer.moe` still has its resident experts, but
            // moe_forward_streaming ignores them and gathers from host RAM.
            weights.with_decode_expert_cache(|ec| {
                crate::model::layers::moe::moe_forward_streaming_qwen(
                    &layer.moe, weights, &mut buf, seq_q, true, gpu, il, ec,
                    &mut ssd_prefetch,
                )
            })?;
            // moe_forward_streaming writes only the f32 `buf.moe_accum`. The
            // residual-add below reads `buf.moe_accum_bf16` when moe_used_bf16
            // (both shadow buffers exist), so without this sync it would add a
            // STALE bf16 MoE output — corrupting the residual every layer and
            // compounding to a wrong token (#528 expert-offload parity bug).
            //
            // EXCEPTION — SSD-offload only: when `moe_ssd_enabled()`, the SSD
            // scattered dispatch inside `moe_forward_streaming_qwen` is now
            // the SOLE authoritative writer of `buf.moe_accum_bf16` (routed
            // experts via `laiath_moe_scattered_weighted_accum_bf16`'s
            // baseline-matching per-expert-round-then-bf16-accumulate
            // schedule, PLUS the shared-expert bf16 fused kernels below,
            // which also accumulate directly into `moe_accum_bf16`). Re-
            // deriving `moe_accum_bf16` from the f32 sum here would discard
            // that per-step bf16 rounding order and revert to a single final
            // round — exactly the divergence this whole fix exists to close.
            // Scoped strictly to `moe_ssd_enabled()` so the legacy (non-SSD)
            // expert-offload path — where the #528 comment above applies —
            // is completely unaffected.
            let ssd_authoritative_bf16 = crate::model::expert_ssd_store::moe_ssd_enabled();
            if moe_used_bf16 && !ssd_authoritative_bf16 {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, hidden_size);
            }
        } else {
            // The resident (non-streaming) routed-expert fused kernel
            // (`laiath_moe_fused`) reads its per-token input from the f32
            // `buf.scratch2`. On the bf16 decode path the post-attn-norm for
            // layers >=1 is done by `laiath_fused_add_rms_norm_bf16`, which
            // writes ONLY `scratch2_bf16` — leaving f32 `buf.scratch2` STALE
            // (it still holds layer-0's normed hidden, the last time the f32
            // norm ran). The `!moe_used_bf16` sync above is skipped when the
            // bf16 shadows exist, so without this the routed experts compute on
            // the wrong (stale) input for every layer past the first, while the
            // router (which reads the fresh `scratch2_bf16`) still selects the
            // correct experts — producing a correct routing but wrong expert
            // output that compounds into decode degeneration. Mirror the
            // streaming-path sync (see the `moe_streaming` branch above).
            if moe_used_bf16 && !post_norm_f32_fresh {
                bf16_act::sync_from_bf16(&buf.scratch2_bf16, &buf.scratch2, hidden_size);
            }
            if super::router_capture::enabled() {
                super::router_capture::on_ffn_input(il, &buf.scratch2, gpu);
            }
            if mc5_pf {
                mc5_pf_before_ffn(weights, &buf.scratch2, il, hidden_size)?;
            }
            ffn_forward(layer, weights, &mut buf, seq_q, gpu, il)?;
            if super::router_capture::enabled() && layer.dense_mlp.is_none() {
                super::router_capture::on_router(il, &buf.moe_g_topk_idx, gpu);
            }
            if mc5_pf && layer.dense_mlp.is_none() {
                mc5_pf_after_ffn(&buf.moe_g_topk_idx, il)?;
            }
            // ADR-007 dense-FFN path (Qwen3.8-27B-Dense) only writes the f32
            // `buf.moe_accum`, unlike the MoE path which also maintains the
            // bf16 mirror. `moe_used_bf16` downstream means "bf16 shadow
            // buffers exist", not "the FFN that just ran wrote them" — sync
            // explicitly so the residual add + cross-layer fuse below don't
            // read a stale/garbage `moe_accum_bf16`.
            if layer.dense_mlp.is_some() && moe_used_bf16 {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, hidden_size);
            }
        }

        // Cross-layer fuse: fuse MoE residual add with next layer's attn_norm
        // when next layer is resident and bf16 path is active. Writes normed
        // output to scratch_bf16 (next layer's attn_norm target) and sets
        // skip_next_attn_norm so the next iteration skips the redundant norm.
        let try_cross_layer_fuse = bf16_hidden_valid.get() && moe_used_bf16
            && il + 1 < weights.n_layers
            && il + 1 < weights.layers.len()
            && buf.scratch_bf16.is_some();

        let mut cross_f32_fresh = false;
        let rc = if try_cross_layer_fuse {
            if let (Some(h_bf), Some(m_bf), Some(s_bf)) =
                (&buf.hidden_bf16, &buf.moe_accum_bf16, &buf.scratch_bf16) {
                let next_idx = if fold_active { (il + 1) % fold_n } else { il + 1 };
                let next_norm = weights.layers[next_idx].attn_norm.as_ptr();
                // WP-DK1 K1: next layer is a MiniCPM5 FA layer, whose Q/gate/K/V
                // GEMV reads the f32 `scratch`; write it widened in the same launch.
                let k1_next = dk1_mc5
                    && weights.layers[next_idx].fa.as_ref().map_or(false, |f| f.attn_gate.is_some());
                let r = if k1_next {
                    unsafe {
                        elementwise::laiath_fused_add_rms_norm_bf16_f32out(
                            h_bf.as_mut_ptr(), m_bf.as_ptr(),
                            next_norm, s_bf.as_mut_ptr(), buf.scratch.as_mut_ptr(),
                            1, hidden_size as i32, eps,
                        )
                    }
                } else {
                    unsafe {
                        elementwise::laiath_fused_add_rms_norm_bf16(
                            h_bf.as_mut_ptr(), m_bf.as_ptr(),
                            next_norm, s_bf.as_mut_ptr(),
                            1, hidden_size as i32, eps,
                        )
                    }
                };
                if r == 0 {
                    skip_next_attn_norm = true;
                    if k1_next { cross_f32_fresh = true; dk1_k1_used = true; }
                }
                r
            } else { 0 }
        } else if bf16_hidden_valid.get() && moe_used_bf16 {
            // Last layer or no scratch_bf16: plain bf16 residual add.
            if let (Some(h_bf), Some(m_bf)) = (&buf.hidden_bf16, &buf.moe_accum_bf16) {
                unsafe {
                    elementwise::laiath_esimd_add_bf16(
                        h_bf.as_ptr(), m_bf.as_ptr(), h_bf.as_mut_ptr(),
                        hidden_size as i32,
                    )
                }
            } else { 0 }
        } else if bf16_hidden_valid.get() {
            // bf16 hidden valid but MoE used f32 — sync accum to bf16.
            bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, hidden_size);
            if let (Some(h_bf), Some(m_bf)) = (&buf.hidden_bf16, &buf.moe_accum_bf16) {
                unsafe {
                    elementwise::laiath_esimd_add_bf16(
                        h_bf.as_ptr(), m_bf.as_ptr(), h_bf.as_mut_ptr(),
                        hidden_size as i32,
                    )
                }
            } else {
                unsafe {
                    elementwise::laiath_esimd_add(
                        buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
                        hidden_size as i32,
                    )
                }
            }
        } else {
            // First layer: f32 path, then seed bf16.
            if moe_used_bf16 {
                bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, hidden_size);
            } else {
                bf16_act::sync_to_bf16(&buf.moe_accum, &buf.moe_accum_bf16, hidden_size);
            }
            let r = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
                    hidden_size as i32,
                )
            };
            if r == 0 {
                bf16_act::sync_to_bf16(&buf.hidden, &buf.hidden_bf16, hidden_size);
                bf16_hidden_valid.set(true);
            }
            r
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN residual failed at layer {il}")); }
        // WP-DK1 K1: consumed (and cleared) by `fa_qkv_rope_minicpm5` of the next layer.
        buf.dk1_scratch_f32_fresh = cross_f32_fresh;

        // #528 offload-decode bisection: per-layer hidden L2, to pinpoint
        // which layer first diverges across offload depths. Gated on
        // LAIATH_DBG_LAYER_L2; run with --steps 1 to see the first decode.
        if laiath_diag::diag_env!("LAIATH_DBG_LAYER_L2").is_ok() {
            gpu.sync();
            if bf16_hidden_valid.get() {
                bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, hidden_size);
            }
            let mut h = vec![0.0f32; hidden_size];
            buf.hidden.copy_to_host(&mut h).ok();
            let l2: f64 = h.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let nf = h.iter().filter(|x| !x.is_finite()).count();
            eprintln!("[dbg-l2] il={il} offloaded={} hidden_L2={l2:.6} nonfinite={nf}",
                il >= weights.layers.len());
        }

        // DFlash/DSpark hidden extraction in decode_step (seq_len = 1).
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    gpu.sync();
                    bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, hidden_size);
                    capture_tap_gpu(li, layers.len(), hidden_size, 1, &buf.hidden);
                }
            }
        });

        // Configurable sync frequency for batch size testing
        if let Ok(freq) = std::env::var("LAIATH_SYNC_FREQ") {
            let f: usize = freq.parse().unwrap_or(0);
            if f > 0 && (il + 1) % f == 0 {
                gpu.sync();
            }
        }

        if profile { t_moe += t_moe_start.elapsed(); }

        // Deep per-layer profiling
        if laiath_diag::diag_env!("LAIATH_PROFILE_LAYERS").is_ok() {
            gpu.sync();
            let layer_ms = t_layer_start.elapsed().as_secs_f64() * 1000.0;
            let lt = match layer.layer_type {
                crate::model::weights::LayerType::Gdn => "GDN",
                crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => "FA ",
            };
            eprintln!("[LAYER {il:2}] {lt} {layer_ms:.2}ms");
        }

        // Debug: dump per-layer hidden states for decode comparison.
        // Filename uses the DUMP_TAG thread_local (set by the caller) so a
        // sequence of decode_step_fast calls can produce distinct files.
        if let Some(ref dir) = laiath_diag::diag_env!("LAIATH_DUMP_DECODE").ok() {
            gpu.sync();
            bf16_act::sync_from_bf16(&buf.hidden_bf16, &buf.hidden, hidden_size);
            std::fs::create_dir_all(dir).ok();
            let mut h = vec![0.0f32; hidden_size];
            buf.hidden.copy_to_host(&mut h)?;
            let tag = dump_tag();
            save_npy(
                &std::path::Path::new(dir).join(
                    format!("hidden_after_layer_{il:02}{tag}.npy")),
                &h,
                &[1, hidden_size],
            );
        }
    }

    // Push this step's all-layer norm / real top-16 row once, after the last block (§C-PF).
    if mc5_pf {
        crate::model::expert_prefetch::mc5_prefetch_with(|rt| rt.end_step(pos));
    }

    // WP-DK1 decision echo: once per process, at the first decode token, with
    // the values actually taken (shexp state is known after the first MoE layer).
    buf.dk1_scratch_f32_fresh = false;
    if dk1_mc5 {
        static ECHOED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !ECHOED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let k2 = crate::model::layers::attention_qwen::DK1_K2_FUSED.load(std::sync::atomic::Ordering::Relaxed);
            let shexp = match crate::model::layers::moe_qwen::DK1_SHEXP_STATE.load(std::sync::atomic::Ordering::Relaxed) {
                1 => "1", 2 => "fallback", _ => "0",
            };
            use crate::model::layers::attention_qwen::{DK2_QGKV_STATE, DK2_ROPEKV_USED, DK2_GATE2_USED};
            let qgkv = match DK2_QGKV_STATE.load(std::sync::atomic::Ordering::Relaxed) {
                1 => "1", 2 => "fallback", _ => "0",
            };
            let ropekv = DK2_ROPEKV_USED.load(std::sync::atomic::Ordering::Relaxed) as u8;
            let gate2 = DK2_GATE2_USED.load(std::sync::atomic::Ordering::Relaxed) as u8;
            eprintln!("[decode-fuse] minicpm5 k1={} k2={} shexp_merged={} kvw_nsess={} qgkv={} ropekv={} normf32={} gate2={}",
                dk1_k1_used as u8, k2 as u8, shexp, dk1_kvw as u8,
                qgkv, ropekv, dk2_normf32_used as u8, gate2);
        }
    }

    let t_lmhead_start = std::time::Instant::now();

    // Final norm + LM head. Step-2.2: bf16 path reads hidden_bf16, writes
    // scratch_bf16. When both bf16 and a bf16-input LM head kernel are
    // available (Q4_0 SOA output), we feed the bf16 scratch directly into
    // the matvec and skip the `sync_from_bf16` kernel launch.
    let bf16_final = buf.hidden_bf16.is_some() && buf.scratch_bf16.is_some();
    let rc = if let (Some(h_bf), Some(s_bf)) = (&buf.hidden_bf16, &buf.scratch_bf16) {
        unsafe {
            elementwise::laiath_esimd_rms_norm_bf16(
                h_bf.as_ptr(), weights.output_norm.as_ptr(), s_bf.as_mut_ptr(),
                1, hidden_size as i32, 1e-6_f32,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                1, hidden_size as i32, 1e-6_f32,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("Final norm failed")); }

    // Decide whether the caller needs the post-output_norm hidden state.
    // Fast path (`decode_step_fast`) passes `want_hidden=false` when MTP is
    // off; legacy `decode_step` consults the `LAIATH_SKIP_MTP_HIDDEN` env var
    // for backwards compatibility with callers that still go through the
    // default-options entry point (api/session).
    let want_hidden = opts.want_hidden && !bf16_act::skip_mtp_hidden();
    // Select the LM head path. Prefer bf16-in matvec when: bf16_final path is
    // active AND the output dtype has a bf16-input ESIMD kernel (Q4_0 SOA).
    // Falls back to f32 path otherwise (requires sync_from_bf16 first).
    let use_bf16_lm_head =
        bf16_final && has_bf16_matvec_input(weights.output_dtype, &weights.output_soa, &weights.output_kq_soa);

    // ADR-019 (grammar-guided sparse Q6_K LM-head gather). PROPOSED, not
    // validated — default OFF / opt-in (opposite polarity of
    // LAIATH_MOE_EXPERT_STREAM's default-on/opt-out) until a decode_tps
    // measurement exists.
    const SPARSE_LM_HEAD_THRESHOLD_FRACTION: f64 = 0.03; // 3% of vocab_size, ADR-019 SS2's 1-5% range midpoint
    fn sparse_lm_head_enabled() -> bool {
        laiath_diag::diag_env!("LAIATH_SPARSE_LM_HEAD").ok().as_deref() == Some("1")
    }
    const Q6_K: u32 = 14;
    // Row-index list for the sparse gather: allowed token ids under
    // `grammar_mask`, PLUS the tail `[mask.len(), vocab_size)` range that
    // `apply_mask_to_logits_cpu` (laiath-grammar/src/lib.rs:38) treats as
    // unconditionally allowed. Must match that function's tail behavior
    // exactly or the sparse path silently under-allows tokens relative to
    // the CPU mask-apply it's meant to short-circuit.
    //
    // Only built when the sparse path could actually fire (opt-in flag +
    // Q6_K + active grammar) — default-off is a true no-op, no wasted
    // allocation on the common path.
    let sparse_row_idx: Option<Vec<u32>> = if use_bf16_lm_head
        && weights.output_dtype == Q6_K
        && sparse_lm_head_enabled()
    {
        grammar_mask.map(|mask| {
            // Clamp to vocab_size unconditionally rather than relying on the
            // (currently believed but unenforced) invariant that
            // mask.len() <= vocab_size. `apply_mask_to_logits_cpu`
            // (laiath-grammar/src/lib.rs:38-45) itself never looks past
            // `logits.len().min(mask.len())`, so matching that exactly here
            // also prevents an OOB row id reaching the GPU gather kernel if
            // that invariant is ever violated.
            let effective_mask_len = (mask.len() as u32).min(weights.vocab_size as u32);
            let mut row_idx: Vec<u32> = (0..effective_mask_len).filter(|&i| mask.is_allowed(i)).collect();
            row_idx.extend(effective_mask_len..(weights.vocab_size as u32));
            row_idx
        })
    } else {
        None
    };
    let use_sparse_lm_head = sparse_row_idx.as_ref().is_some_and(|row_idx| {
        (row_idx.len() as f64) < SPARSE_LM_HEAD_THRESHOLD_FRACTION * (weights.vocab_size as f64)
    });

    // Batched-verify: skip the per-step LM head + argmax (caller will batch
    // them across M tokens). We still must populate f32 `scratch` — the
    // batched LM head consumes a contiguous [M, hidden_size] f32 buffer,
    // and this step's f32 scratch is the row for this token. The optional
    // `store_hidden_to` D→D copy puts this row into the M-row batch buffer.
    if opts.skip_lm_head {
        // f32 batched DPAS LM head requires f32 scratch. (The bf16-in LM head
        // kernel supports single-row only; we use the f32 DPAS path to share
        // weights across M rows.)
        bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden_size);

        if let Some(dst) = opts.store_hidden_to {
            let bytes = (hidden_size * std::mem::size_of::<f32>()) as i64;
            // UMA queue.memcpy works D→D through the h2d entry.
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_h2d_raw(
                    dst as *mut u8,
                    buf.scratch.as_ptr() as *const u8,
                    bytes,
                );
            }
        }

        let hidden_out = if want_hidden {
            let mut h = vec![0.0f32; hidden_size];
            buf.scratch.copy_to_host(&mut h)?;
            Some(h)
        } else {
            None
        };

        session.pos += 1;
        if let Some(ref mut gc) = gpu_cache {
            gc.scratch = Some(buf);
        }
        return Ok(ForwardResult {
            logits: Vec::new(),
            all_logits: None,
            hidden_state: hidden_out,
            all_hidden_states: None,
            next_token: None,
            logprobs: None,
        });
    }

    // If we take the f32 LM head path we need the f32 scratch populated.
    // If we take the bf16 LM head path but still need hidden_out, we must
    // also sync for the D->H. Otherwise skip the sync_from_bf16 entirely.
    if !use_bf16_lm_head || want_hidden {
        bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden_size);
    }

    // Copy POST-output_norm hidden state for MTP speculative decoding (8KB D->H).
    let hidden_out = if want_hidden {
        let mut h = vec![0.0f32; hidden_size];
        buf.scratch.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };

    let _s_lmhead = laiath_kernels::trace_span!("lm_head",
        "vocab={} hidden={} bf16={} sparse={}",
        weights.vocab_size, hidden_size, use_bf16_lm_head as u32, use_sparse_lm_head as u32);
    let rc = if use_sparse_lm_head {
        // ADR-019: grammar-guided sparse Q6_K LM-head gather. Only the rows
        // in `row_idx` are dequant-matvec'd; the kernel fills every other
        // vocab row with -INFINITY, so downstream sample_logits/
        // apply_mask_to_logits_cpu see a full-vocab logits buffer exactly
        // like the dense paths (re-masking is then a harmless no-op).
        let row_idx = sparse_row_idx.as_ref()
            .expect("use_sparse_lm_head implies sparse_row_idx is Some");
        buf.row_idx.copy_from_host(row_idx)?;
        let s_bf = buf.scratch_bf16.as_ref().unwrap();
        match &weights.output_kq_soa {
            Some(crate::model::weights::KQuantSoa::Q6K { ql, qh, scales, d }) => unsafe {
                laiath_kernels::dequant::laiath_esimd_dequant_matvec_q6_k_soa_bf16in_rows(
                    ql.as_ptr(), qh.as_ptr(), scales.as_ptr(), d.as_ptr(),
                    buf.row_idx.as_ptr(), s_bf.as_ptr(), buf.logits.as_mut_ptr(),
                    weights.vocab_size as i32, row_idx.len() as i32, hidden_size as i32,
                )
            },
            _ => -1,
        }
    } else if use_bf16_lm_head {
        // bf16 scratch feeds Q4_0 SOA bf16-in LM head directly, no scratch sync.
        let s_bf = buf.scratch_bf16.as_ref().unwrap();
        unsafe {
            quant_matvec_bf16in(
                weights.output_dtype,
                weights.output.as_ptr(), &weights.output_soa,
                &weights.output_kq_soa,
                s_bf.as_ptr(), buf.logits.as_mut_ptr(),
                weights.vocab_size as i32, hidden_size as i32,
            )
        }
    } else {
        // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated
        // post-norm hidden). The f32 sibling of the bf16-input site gets `rot` (RT-44).
        let lm_in_ptr = match weights.hadamard.as_ref() {
            Some(h) => {
                let src = buf.scratch.as_ptr();
                crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, src, 1, hidden_size, None, gpu)?
            }
            None => buf.scratch.as_ptr(),
        };
        unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype,
                weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                lm_in_ptr, buf.logits.as_mut_ptr(),
                1, weights.vocab_size as i32, hidden_size as i32, gpu,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("LM head failed")); }

    // GPU argmax: compute `next_token` on-device to let callers skip the CPU
    // scan over 248 k logits. Tie-break matches the CPU `argmax` in
    // generate.rs (lower index wins on equal value). When `opts.mask_eos` is
    // set the kernel treats `logits[eos_id]` as -inf (thinking-mode prompts
    // that must suppress EOS until `</think>` has been emitted).
    // #512: logprobs path runs the top-k+logsumexp kernel and derives the
    // chosen token from its top-1 (== argmax). Default path keeps the
    // plain argmax kernel (no extra D->H, byte-for-byte unchanged).
    //
    // ADR-019 sparse path: `decode_step` (the only entry point that can ever
    // reach here with `use_sparse_lm_head == true`, since the fast paths
    // always pass `grammar_mask = None`) always runs with
    // `opts.want_logprobs == false` and its caller (state.rs's grammar/
    // sampling slow path) only consumes `r.logits` via `sample_logits` —
    // `r.next_token` is unread there. Safe to skip the on-device argmax
    // kernel entirely in that case; the placeholder value is never used.
    let (next_token, token_logprobs) = if use_sparse_lm_head {
        (0u32, None)
    } else if opts.want_logprobs {
        let k = (opts.top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
        let rc = unsafe {
            elementwise::laiath_logprobs_topk_rows(
                buf.logits.as_ptr(), weights.vocab_size as i32,
                opts.eos_id as i32,
                if opts.mask_eos { 1 } else { 0 },
                k as i32,
                buf.logprobs_lse.as_mut_ptr(),
                buf.logprobs_ids.as_mut_ptr(),
                buf.logprobs_logits.as_mut_ptr(),
                1,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GPU logprobs kernel failed (rc={rc})")); }
        let mut lse = [0.0f32; 1];
        let mut ids = vec![0i32; k];
        let mut logits_top = vec![0.0f32; k];
        buf.logprobs_lse.copy_to_host(&mut lse)?;
        buf.logprobs_ids.copy_to_host(&mut ids)?;
        buf.logprobs_logits.copy_to_host(&mut logits_top)?;
        let logsumexp = lse[0];
        // top[0] is the greedy choice (top-1 == argmax, same tie-break).
        let chosen_id = ids[0] as u32;
        let chosen_logprob = logits_top[0] - logsumexp;
        let top: Vec<(u32, f32)> = ids
            .iter()
            .zip(logits_top.iter())
            .filter(|&(&id, _)| id >= 0)
            .map(|(&id, &lg)| (id as u32, lg - logsumexp))
            .collect();
        (chosen_id, Some(TokenLogprobs { chosen_logprob, top }))
    } else {
        let rc = unsafe {
            elementwise::laiath_argmax_f32(
                buf.logits.as_ptr(), weights.vocab_size as i32,
                opts.eos_id as i32,
                if opts.mask_eos { 1 } else { 0 },
                buf.argmax_out.as_mut_ptr(),
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("GPU argmax failed")); }
        let mut argmax_host = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut argmax_host)?;
        (argmax_host[0] as u32, None)
    };

    // Copy full vocab logits to host only when the caller asked for them (legacy
    // `decode_step`). Fast path (`decode_step_fast`) elides this 993 KB D->H.
    let logits_host = if opts.want_logits {
        let mut h = vec![0.0f32; weights.vocab_size];
        buf.logits.copy_to_host(&mut h)?;
        h
    } else {
        Vec::new()
    };

    session.pos += 1;

    if profile {
        let t_total = t_step_start.elapsed();
        let t_alloc = t_after_alloc.duration_since(t_step_start);
        let t_lmhead = t_lmhead_start.elapsed();
        let t_gpu_sum = t_gdn_state_io + t_gdn_compute + t_fa_kv_io + t_fa_compute
            + t_residual_norm + t_moe;
        let t_offload = t_offload_upload + t_offload_soa;
        eprintln!("[PROFILE decode_step] total={:.1}ms  gpu_sections={:.1}ms  offload_reload={:.1}ms  other_overhead={:.1}ms",
            t_total.as_secs_f64() * 1000.0,
            t_gpu_sum.as_secs_f64() * 1000.0,
            t_offload.as_secs_f64() * 1000.0,
            (t_total.as_secs_f64() - t_gpu_sum.as_secs_f64() - t_alloc.as_secs_f64() - t_lmhead.as_secs_f64() - t_offload.as_secs_f64()) * 1000.0);
        eprintln!("  scratch_alloc: {:.1}ms | gdn_io: {:.1}ms | gdn_gpu: {:.1}ms | fa_io: {:.1}ms | fa_gpu: {:.1}ms | res+norm: {:.1}ms | moe: {:.1}ms | lm_head: {:.1}ms",
            t_alloc.as_secs_f64() * 1000.0,
            t_gdn_state_io.as_secs_f64() * 1000.0,
            t_gdn_compute.as_secs_f64() * 1000.0,
            t_fa_kv_io.as_secs_f64() * 1000.0,
            t_fa_compute.as_secs_f64() * 1000.0,
            t_residual_norm.as_secs_f64() * 1000.0,
            t_moe.as_secs_f64() * 1000.0,
            t_lmhead.as_secs_f64() * 1000.0);
        if n_offload_layers > 0 {
            eprintln!("  OFFLOAD RELOAD: {} layers/token | upload(H2D+read): {:.1}ms ({:.1}ms/layer) | soa_reconvert: {:.1}ms ({:.1}ms/layer)",
                n_offload_layers,
                t_offload_upload.as_secs_f64() * 1000.0,
                t_offload_upload.as_secs_f64() * 1000.0 / n_offload_layers as f64,
                t_offload_soa.as_secs_f64() * 1000.0,
                t_offload_soa.as_secs_f64() * 1000.0 / n_offload_layers as f64);
        }
    }

    // Return scratch to gpu_cache for reuse
    if let Some(ref mut gc) = gpu_cache {
        gc.scratch = Some(buf);
    }

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[decode_step] Done. session.pos={}", session.pos);
    }

    // Flush any Candidate slot still pending from this step's prefetch
    // round(s) before `ssd_prefetch` drops — a fresh SsdPrefetchState (with
    // a fresh worker) is spawned next step, so nothing else will ever
    // reclaim this step's last prefetch otherwise (see `flush`'s doc).
    if let Some(pf) = ssd_prefetch.as_mut() {
        pf.flush(weights as *const ModelWeights as usize);
    }

    Ok(ForwardResult { logits: logits_host, all_logits: None, hidden_state: hidden_out, all_hidden_states: None, next_token: Some(next_token), logprobs: token_logprobs })
}

/// WP-DK2 per-item off switches (`true` = item disabled), parsed from the
/// comma list `LAIATH_MC5_DK2_OFF` of `qgkv,ropekv,normf32,gate2`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Dk2Off {
    pub qgkv: bool,
    pub ropekv: bool,
    pub normf32: bool,
    pub gate2: bool,
    /// Tokens that named no item (ignored; reported once on stderr).
    pub unknown: Vec<String>,
}

/// Pure parser of `LAIATH_MC5_DK2_OFF`: `None` = all items on; tokens are
/// trimmed; unknown tokens are collected in `unknown`.
pub(crate) fn dk2_off_parse(s: Option<&str>) -> Dk2Off {
    let mut off = Dk2Off::default();
    let Some(s) = s else { return off };
    for tok in s.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        match tok {
            "qgkv" => off.qgkv = true,
            "ropekv" => off.ropekv = true,
            "normf32" => off.normf32 = true,
            "gate2" => off.gate2 = true,
            other => off.unknown.push(other.to_string()),
        }
    }
    off
}

/// `LAIATH_MC5_DK2_OFF`, read once per process; unknown tokens named once.
pub(crate) fn dk2_off() -> &'static Dk2Off {
    static OFF: std::sync::OnceLock<Dk2Off> = std::sync::OnceLock::new();
    OFF.get_or_init(|| {
        let off = dk2_off_parse(std::env::var("LAIATH_MC5_DK2_OFF").ok().as_deref());
        for t in &off.unknown {
            eprintln!("[decode-fuse] LAIATH_MC5_DK2_OFF: unknown token '{t}' ignored");
        }
        off
    })
}

/// WP-DK1 H1: the n=1 bundle consumed by `laiath_kv_write_pos_bf16_paged_m_nsess`
/// (same layout as verify.rs `batched_verify_n_m` with n = 1): per FA layer `l`
/// `[k_pool, v_pool, bt]` at `3*l`, then the tail `[pos, nblk]` at `3*n_fa`.
/// A write past the block table (`pos / page >= nblk`, m = 1) is an error, the
/// host bound check of verify.rs:1192.
pub(crate) fn kv_write_bundle_n1(
    k: &[u64], v: &[u64], bt: &[u64], pos: u64, nblk: u64, page: u64,
) -> anyhow::Result<Vec<u64>> {
    if k.len() != v.len() || k.len() != bt.len() {
        return Err(anyhow::anyhow!(
            "kv_write_bundle_n1: k/v/bt layer counts differ ({} {} {})", k.len(), v.len(), bt.len()));
    }
    if page == 0 || pos / page >= nblk {
        return Err(anyhow::anyhow!(
            "decode: KV write past the block table (pos={pos} page={page} n_blocks={nblk})"));
    }
    let mut b = Vec::with_capacity(3 * k.len() + 2);
    for l in 0..k.len() {
        b.push(k[l]);
        b.push(v[l]);
        b.push(bt[l]);
    }
    b.push(pos);
    b.push(nblk);
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::{dk2_off_parse, kv_write_bundle_n1, Dk2Off};

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dk2_off_parse_cases() {
        assert_eq!(dk2_off_parse(None), Dk2Off::default());
        let a = dk2_off_parse(Some("qgkv,gate2"));
        assert!(a.qgkv && a.gate2 && !a.ropekv && !a.normf32 && a.unknown.is_empty());
        let b = dk2_off_parse(Some(" ropekv , bogus"));
        assert!(b.ropekv && !b.qgkv && !b.normf32 && !b.gate2);
        assert_eq!(b.unknown, vec!["bogus".to_string()]);
        // Positive control: a mutated token (wrong case) is not an item.
        let c = dk2_off_parse(Some("QGKV"));
        assert!(!c.qgkv);
        assert_eq!(c.unknown, vec!["QGKV".to_string()]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn dk1_kv_bundle_n1() {
        let k = [11u64, 12, 13];
        let v = [21u64, 22, 23];
        let bt = [31u64, 32, 33];
        let b = kv_write_bundle_n1(&k, &v, &bt, 70, 5, 16).unwrap();
        let n_fa = 3;
        assert_eq!(b.len(), 3 * n_fa + 2);
        for l in 0..n_fa {
            assert_eq!(b[3 * l], k[l]);
            assert_eq!(b[3 * l + 1], v[l]);
            assert_eq!(b[3 * l + 2], bt[l]);
        }
        assert_eq!(b[3 * n_fa], 70);
        assert_eq!(b[3 * n_fa + 1], 5);
        // Boundary: pos/page == nblk - 1 is the last valid page, == nblk is an error.
        assert!(kv_write_bundle_n1(&k, &v, &bt, 5 * 16 - 1, 5, 16).is_ok());
        assert!(kv_write_bundle_n1(&k, &v, &bt, 5 * 16, 5, 16).is_err());
        // Positive control: the mutated input (zero capacity) must be rejected.
        assert!(kv_write_bundle_n1(&k, &v, &bt, 0, 0, 16).is_err());
        assert!(kv_write_bundle_n1(&k, &v[..2], &bt, 0, 5, 16).is_err());
    }
}
