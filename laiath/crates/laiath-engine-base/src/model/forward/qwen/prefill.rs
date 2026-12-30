// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen prefill phases.
//!
//! Issue #643. Extracted from forward/qwen/mod.rs. Hosts:
//!
//!   - `forward_qwen` — single forward pass (no cache), returns last-token
//!     logits. Used by the legacy bench prefill path and the Gemma 4
//!     dispatch tee.
//!   - `prefill` — back-compat alias that routes to `prefill_with_cache_qwen`
//!     with `gpu_cache = None`.
//!   - `prefill_with_cache_qwen` — paged-aware prefill (the production path).
//!   - `prefill_from_pos_qwen` — chunked-resume prefill for radix prefix hits.

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use crate::model::weights::{ModelWeights, LayerType, LayerWeights, PrefillLayer};
use crate::model::scratch::ScratchBuffers;
use super::super::gemma4::prefill_dense_m_bucket;
use crate::model::forward_result::ForwardResult;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::{
    save_npy, embed_lookup_rot,
};

#[allow(unused_imports)]
use super::layer_dispatch::*;
#[allow(unused_imports)]
use super::phase_state::*;
#[allow(unused_imports)]
use super::debug::*;
use crate::model::bf16_act;

/// `LAIATH_TRACE_SPLICE_ROWS` (diagnostics build only, read once): log one `vit_splice_rows`
/// event per ViT splice piece with per-row hashes and the M-RoPE ids of the spliced rows.
pub(crate) fn splice_rows_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_TRACE_SPLICE_ROWS").is_ok())
}

/// Reads `src` and the position axes only; caller checks `splice_rows_trace_on()` first.
/// `axes_*` are the chunk-relative t/h/w ids; the piece's rows start at `img.splice_start`.
fn trace_splice_rows(
    img: &super::mrope::PendingVitSplice<'_>,
    src: &[f32],
    hidden: usize,
    abs_start: usize,
    axis_t: &[i32],
    axis_h: &[i32],
    axis_w: &[i32],
) {
    trace_splice_piece(
        img.image_index, img.image_hash, img.embedding_row_offset, img.splice_start, img.splice_len,
        src, hidden, abs_start, axis_t, axis_h, axis_w,
    );
}

/// [`trace_splice_rows`] on the piece scalars (the Q4M vit path has no per-chunk `PendingVitSplice`).
/// `rel_start` / `len` index the chunk-relative axes; `abs_start` is the absolute prompt row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_splice_piece(
    image_index: usize,
    image_hash: u128,
    row_offset: usize,
    rel_start: usize,
    len: usize,
    src: &[f32],
    hidden: usize,
    abs_start: usize,
    axis_t: &[i32],
    axis_h: &[i32],
    axis_w: &[i32],
) {
    let r = rel_start..rel_start + len;
    let hashes_str = super::mrope::hex_hashes(&super::mrope::splice_row_hashes(src, hidden));
    let mrope_str = super::mrope::mrope_triples(&axis_t[r.clone()], &axis_h[r.clone()], &axis_w[r]);
    let hash_hex = format!("{:032x}", image_hash);
    tracing::info!(
        event = "vit_splice_rows",
        abs_start = abs_start as u64,
        len = len as u64,
        image_index = image_index as u64,
        row_offset = row_offset as u64,
        image_hash = %hash_hex,
        mrope = %mrope_str,
        row_hashes = %hashes_str
    );
}

/// 12-10 S1 item B gate: the fused prefill add + rms_norm + bf16 cast + rotate kernel runs
/// only on the plain prefill route (m > 64, not row-invariant multi-m) of a rotated model,
/// where every dropped `maybe_roundtrip` is a no-op (so the fused kernel is bitwise equal
/// to the chain). `LAIATH_FUSED_NORM_ROT=0` disables it (A/B timing escape hatch).
fn fused_norm_rot_on(weights: &ModelWeights, seq_len: usize) -> bool {
    static OPT_OUT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let opt_out = *OPT_OUT.get_or_init(|| {
        std::env::var("LAIATH_FUSED_NORM_ROT").map(|v| v == "0").unwrap_or(false)
    });
    !opt_out
        && seq_len > 64
        && !crate::model::utils::row_invariant_multi_m()
        && bf16_act::roundtrip_is_noop()
        && weights.hadamard.as_ref().is_some_and(|h| h.signs_for(weights.hidden_size).is_some())
}

/// Clears the one-shot pre-rotation token on prefill entry and exit (incl. `?` early returns),
/// so a token can never outlive the prefill call that set it.
struct PrerotGuard;
impl PrerotGuard {
    fn new() -> Self {
        crate::model::layers::dense_mlp::clear_prerotated();
        PrerotGuard
    }
}
impl Drop for PrerotGuard {
    fn drop(&mut self) {
        crate::model::layers::dense_mlp::clear_prerotated();
    }
}

/// Fused `hidden += delta` (delta may be null) + rms_norm(weight) + bf16 cast + rotate.
/// `to_scratch2 = false`: normed -> `scratch` / `scratch_bf16`; `true`: `scratch2` /
/// `scratch2_bf16`. `rot_rows >= seq_len` rows of `buf.rot` get the rotation, then the
/// pre-rotation token is set so the next `rotate_into_scratch(normed, rot_rows)` reuses it.
/// Returns `Ok(false)` when the kernel declined (the caller runs the unfused chain).
/// `consumer_n` (12-10 S1 item C): `Some(n)` when the next PTQ1_0 GEMM reads `rot` as its
/// `rot_rows x hidden` X with `n` output columns; the kernel then also writes that GEMM's
/// bf16 X stage into the pgq arena and seeds its X-stage record (prefill LGRF arm only).
#[allow(clippy::too_many_arguments)]
fn fused_norm_rot(
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    delta: *const f32,
    weight: *const f32,
    to_scratch2: bool,
    seq_len: usize,
    rot_rows: usize,
    eps: f32,
    consumer_n: Option<usize>,
) -> anyhow::Result<bool> {
    let Some(h) = weights.hadamard.as_ref() else { return Ok(false) };
    let width = weights.hidden_size;
    buf.ensure_rot(gpu, rot_rows, width)?;
    let rot = buf.rot.as_ref().expect("rot ensured").as_mut_ptr();
    let (normed, normed_bf16) = if to_scratch2 {
        (buf.scratch2.as_mut_ptr(), buf.scratch2_bf16.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()))
    } else {
        (buf.scratch.as_mut_ptr(), buf.scratch_bf16.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()))
    };
    // Both pending tokens on `rot` die here: this launch rewrites it.
    crate::model::layers::dense_mlp::clear_prerotated();
    let stage = consumer_n.and_then(|n| crate::model::utils::ptq1_0_stage_block(rot, rot_rows, n, width));
    let rc = unsafe {
        h.add_rms_norm_rotate_into(
            buf.hidden.as_mut_ptr(), delta, weight, normed, normed_bf16, rot,
            stage.map_or(std::ptr::null_mut(), |s| s.0),
            seq_len, rot_rows, width, eps,
        )
    };
    if rc != 0 {
        return Ok(false);
    }
    crate::model::layers::dense_mlp::set_prerotated(normed, rot, rot_rows, width);
    if let Some((xb, arena_gen)) = stage {
        crate::model::utils::seed_ptq1_0_stage(rot, rot_rows, width, xb, arena_gen);
    }
    Ok(true)
}

/// 12-10 S1 item C: output columns of layer `il`'s first attention-side PTQ1_0 GEMM that
/// reads the attn-norm rotation (`rot`, K = hidden): GDN `attn_qkv`, or FA `attn_q` (only
/// when FA rotates, i.e. no separate `attn_gate`). `None` = no fold for that layer.
fn attn_stage_consumer_n(weights: &ModelWeights, il: usize) -> Option<usize> {
    let layer = weights.layers.get(il)?;
    if let Some(gdn) = layer.gdn.as_ref() {
        return (gdn.attn_qkv_dtype == 143).then(|| weights.config.gdn().qkv_dim());
    }
    let fa = layer.fa.as_ref()?;
    (fa.attn_gate.is_none() && fa.attn_q_dtype == 143).then(|| weights.n_heads * weights.head_dim * 2)
}

/// 12-10 S1 item C: output columns of the Qwen dense FFN gate GEMM (the first PTQ1_0 GEMM
/// reading the post-attn-norm rotation; `up` then reuses its stage through item A).
fn dense_gate_stage_n(layer: &crate::model::weights::LayerWeights, weights: &ModelWeights) -> Option<usize> {
    let mlp = layer.dense_mlp.as_ref()?;
    let qwen_dense = matches!(weights.config.arch_tag(), crate::model::config::ModelArch::Qwen35Dense);
    (qwen_dense && mlp.gate_dtype == 143).then(|| weights.config.moe().shared_intermediate)
}

/// Run a single forward pass (prefill).
///
/// input_ids: token IDs [seq_len]
/// Returns logits for the last token position.
#[cfg(feature = "sycl")]
pub fn forward_qwen(
    weights: &ModelWeights,
    input_ids: &[u32],
    gpu: &GpuDevice,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // Stage C.1: Gemma 4 forward — dispatch to gemma4_layer_forward
    // for the per-layer body, share embedding lookup and final
    // norm + LM head with the Qwen path. Prefill-only (no cache).
    if crate::model::arch_dispatch::is_gemma4(weights) {
        return crate::model::forward_gemma4::forward_gemma4_prefill(weights, input_ids, gpu);
    }
    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        return crate::model::arch::inkling2_loop::prefill::forward_inkling2_prefill(weights, input_ids, gpu);
    }
    if crate::model::arch_dispatch::is_llama(weights) {
        return super::super::llama::forward_llama_prefill(weights, input_ids, gpu);
    }
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        return super::super::muse_glimmer::forward_muse_glimmer_prefill(weights, input_ids, gpu);
    }

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let n = seq_len * hidden_size;

    // Debug: dump hidden states to .npy files for layer-by-layer comparison
    let dump_dir = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok();
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).ok();
        eprintln!("[forward] Dumping hidden states to {dir}");
    }

    // ADR-007 Phase 4 bring-up (T2), stage 1: dump the post-attn-RMSNorm
    // tensor per layer. `LAIATH_DUMP_HIDDEN` only covers pre/post-layer
    // hidden states, not this intermediate, so it gets its own flag.
    let dump_attn_norm_dir = laiath_diag::diag_env!("LAIATH_DUMP_ATTN_NORM").ok();
    if let Some(ref dir) = dump_attn_norm_dir {
        std::fs::create_dir_all(dir).ok();
    }

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[forward] seq_len={seq_len}, hidden_size={hidden_size}, n_layers={}", weights.n_layers);
    }

    // Allocate all scratch buffers upfront. Bucketed to
    // `prefill_dense_m_bucket(seq_len)` — the dense-MLP GEMMs in
    // `layers/dense_mlp.rs` dispatch at that bucketed M, so the buffer
    // must have at least that much capacity or the bucketed GEMM
    // dispatch would read/write OOB.
    let mut buf = ScratchBuffers::alloc_soa(gpu, prefill_dense_m_bucket(seq_len), 1, weights)?;

    // Upload position IDs (0..seq_len for prefill). M-RoPE (Phase 3,
    // image-support epic): every call site here passes `image_grid_thw =
    // None` (no live image request exists yet), so
    // `compute_mrope_position_ids` returns 3 identical `0..seq_len`
    // copies — bit-identical to the pre-M-RoPE upload below. `buf.positions`
    // is row-major by axis (`[T seq..., H seq..., W seq...]`); RoPE kernels
    // read all 3 axes via `mrope_axis_of_slot` (see attention_qwen.rs call
    // sites and element_wise.cpp's `kernel_rope_neox_mrope`).
    let [pos_t, pos_h, pos_w] = super::mrope::compute_mrope_position_ids(
        input_ids, None, crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID,
        crate::model::config::QWEN35_VL_SPATIAL_MERGE_SIZE,
    ).map_err(anyhow::Error::msg)?;
    let pos_ids: Vec<i32> = [pos_t, pos_h, pos_w].concat();
    buf.positions.copy_from_host(&pos_ids)?;

    // Step 1: Embedding lookup (CPU-side dequant; dtype-aware)
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let embd_data = weights.read_tensor_bytes("token_embd.weight")?;
        embed_lookup_rot(&embd_data, embd_dtype, input_ids, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), n);

    buf.hidden.copy_from_host(&hidden_host)?;
    // Step-1 BF16 sim: treat embedding-derived hidden state as bf16-stored.
    bf16_act::maybe_roundtrip(&buf.hidden, n);

    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_emb.npy"),
            &hidden_host,
            &[seq_len, hidden_size],
        );
    }

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[forward] Embedding done, starting layers...");
    }

    // Debug: skip_attn / skip_moe to isolate GPU corruption
    let skip_attn = laiath_diag::diag_env!("LAIATH_SKIP_ATTN").is_ok();
    let skip_moe = laiath_diag::diag_env!("LAIATH_SKIP_MOE").is_ok();

    // Step 2: Process each layer
    for il in 0..weights.n_layers {
        let _s_layer = super::debug::layer_span(weights, il, "prefill");
        // Clear oneDNN scale-transpose cache per layer.
        // Under SSD MoE offload, GPU memory addresses are reused across
        // layers; the cache keyed by (ptr,N,bpr) returns stale transposed
        // scales from a previous layer whose tensor landed at the same address.
        // Gated on moe_ssd_enabled(): SSD OFF never frees/reuses layer arenas
        // (weights.layers is fully resident for the session), so the cache
        // lookup by address is safe there and clearing it would be pure
        // per-layer overhead with no correctness benefit.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }

        // Use pre-loaded layer if available, otherwise load on-demand
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len() {
            &weights.layers[il]
        } else {
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };
        let eps = 1e-6_f32;

        // a. attn_norm = RMSNorm(hidden, attn_norm_weight)
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("RMSNorm failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.scratch, n);
        // Populate the bf16 shadow so GDN's bf16-prefill dispatch (gated by
        // `scratch_bf16_live` below) reads real values instead of the
        // zero-initialized allocation. Mirrors prefill_from_pos's Round-17
        // sync_to_bf16 call sites (prefill.rs:691, :1813).
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, n);

        if let Some(ref dir) = dump_attn_norm_dir {
            let mut h = vec![0.0f32; n];
            buf.scratch.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("attn_norm_layer_{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
        }

        // b. Attention (GDN or FA)
        // Note: normed input is in buf.scratch (written by RMSNorm above)
        if !skip_attn {
            match layer.layer_type {
                LayerType::Gdn => {
                    // Reset GDN recurrent state for each layer (each layer has independent state)
                    let zero_state = vec![0.0f32; buf.gdn_state.len()];
                    buf.gdn_state.copy_from_host(&zero_state)?;
                    // scratch_bf16_live=true: this fn (forward_qwen) syncs
                    // buf.scratch -> buf.scratch_bf16 right after the
                    // attn-norm RMSNorm above, before this call.
                    gdn_forward(layer.gdn.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il, None, false, false, true)?;
                }
                LayerType::FullAttention | LayerType::SlidingWindow => {
                    fa_forward(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il)?;
                }
            }
            bf16_act::maybe_roundtrip(&buf.attn_out, n);

            // c. Residual: hidden = hidden + attn_out
            let rc = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                    n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("Attn residual add failed at layer {il}")); }
            bf16_act::maybe_roundtrip(&buf.hidden, n);
        }

        // d. post_attention_norm = RMSNorm(hidden, post_attention_norm_weight)
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN norm failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.scratch2, n);

        // e. MoE FFN
        // Note: normed input is in buf.scratch2 (written by RMSNorm above)
        if !skip_moe {
            ffn_forward(layer, weights, &mut buf, seq_len, gpu, il)?;
            bf16_act::maybe_roundtrip(&buf.moe_accum, n);

            // f. Residual: hidden = hidden + moe_out
            let rc = unsafe {
                elementwise::laiath_esimd_add(
                    buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(),
                    n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("FFN residual add failed at layer {il}")); }
            bf16_act::maybe_roundtrip(&buf.hidden, n);
        }

        // Sync GPU before dropping layer arena to ensure kernels finish
        gpu.sync();

        if let Some(ref dir) = dump_dir {
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("hidden_after_layer_{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
            // Also dump attn_out and moe_accum when explicitly requested (for debug).
            if laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok() {
                let mut ao = vec![0.0f32; n];
                buf.attn_out.copy_to_host(&mut ao)?;
                save_npy(&std::path::Path::new(dir).join(format!("attn_out_layer_{il:02}.npy")),
                    &ao, &[seq_len, hidden_size]);
                let mut mo = vec![0.0f32; n];
                buf.moe_accum.copy_to_host(&mut mo)?;
                save_npy(&std::path::Path::new(dir).join(format!("moe_accum_layer_{il:02}.npy")),
                    &mo, &[seq_len, hidden_size]);
            }
        }

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() && (il % 10 == 0 || il == weights.n_layers - 1) {
            eprintln!("[forward] Layer {il}/{} done", weights.n_layers);
        }
        // `layer` dropped here → arena freed → GPU memory reclaimed
    }

    // Step 3: Final RMSNorm
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, 1e-6_f32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Final norm failed")); }
    bf16_act::maybe_roundtrip(&buf.scratch, n);

    // ADR-007 Phase 4 bring-up (T2), stage 7: dump the final-norm output.
    // Reuses LAIATH_DUMP_INTERMEDIATES (already gates the per-layer
    // attn_out/moe_accum dumps above) since this is the same "opt-in extra
    // intermediates" tier, and LAIATH_DUMP_HIDDEN's dir is required for it.
    if let (Some(dir), true) = (&dump_dir, laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok()) {
        let mut fn_out = vec![0.0f32; n];
        buf.scratch.copy_to_host(&mut fn_out)?;
        save_npy(&std::path::Path::new(dir).join("final_norm.npy"), &fn_out, &[seq_len, hidden_size]);
    }

    // Step 4: LM head — dequant-matvec on last token only (dtype-aware)
    // Extract last token hidden state
    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated hidden).
    let last_hidden_ptr = match weights.hadamard.as_ref() {
        Some(h) => crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, last_hidden_ptr, 1, hidden_size, None, gpu)?,
        None => last_hidden_ptr,
    };

    // LM head: use KQuantSoa path when available (Q6_K SOA parity),
    // falling back to packed AOS if output_kq_soa is None.
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("LM head matvec failed")); }

    // Download logits
    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    // ADR-007 Phase 4 bring-up (T2), stage 7: dump the last-token logits.
    if let (Some(dir), true) = (&dump_dir, laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok()) {
        save_npy(&std::path::Path::new(dir).join("logits.npy"), &logits_host, &[weights.vocab_size]);
    }

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[forward] Forward pass complete");
    }

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: None,
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}


// ---------------------------------------------------------------------------
// KV-cache-aware prefill and decode step (Phase 3)
// ---------------------------------------------------------------------------

/// Prefill with KV cache: process all prompt tokens and populate the session KV state.
///
/// Like `forward()` but additionally:
///   - Stores FA K/V for each token in `session.fa_k` / `session.fa_v`
///   - Saves final GDN recurrent state to `session.gdn_states`
///   - Sets `session.pos = input_ids.len()`
///
/// Returns logits for the last token.
///
/// Legacy public entry; every existing `int4::prefill`
/// call site (laiath-bench, generate.rs, tests, session/, etc.) stays
/// on this signature and the byte-for-byte pr-196 behavior. The paged
/// variant `prefill_with_cache` takes an optional `&mut GpuSessionCache`
/// and routes FA KV writes to the shared pool via
/// `laiath_kv_write_pos_bf16_paged_m`.
#[cfg(feature = "sycl")]
pub fn prefill(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
) -> Result<ForwardResult, anyhow::Error> {
    let mut computed_embeddings: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    prefill_with_cache_qwen(weights, input_ids, session, gpu, None, Vec::new(), &mut computed_embeddings)
}

/// Phase 2.3-d — paged-aware prefill. When `gpu_cache.is_some()`,
/// the FA layer KV write goes straight to the shared paged pool
/// (`gc.fa_backing.as_ref()?.k/v_mut_ptr(rank)`) via
/// `laiath_kv_write_pos_bf16_paged_m`, skipping the legacy host D->H
/// memcpy into `session.fa_k/v`.
///
/// GDN layers still write their state to `session.gdn_states[il]` —
/// GDN snapshot lives separately in `gdn_state_pool`, not in the paged
/// FA pool.
///
/// When `gpu_cache.is_none()` this bails (callers must provide a
/// paged cache).
#[cfg(feature = "sycl")]
pub fn prefill_with_cache_qwen(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut GpuSessionCache>,
    pending_vits: Vec<super::mrope::PendingVitSplice>,
    // Phase B (chunk-straddling image splice) — write-back out-param: on a
    // ViT cache MISS (fresh `vit_forward_one_image` call), the newly
    // computed FULL merged embedding is pushed here as
    // `(image_index, embedding)` so the caller can stash it onto
    // `PendingImageSplice::cached_embedding` for reuse by later chunks.
    // Untouched on a cache HIT (nothing new was computed).
    computed_embeddings: &mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    // Stage C.2: Gemma 4 prefill with paged KV write per layer.
    if crate::model::arch_dispatch::is_gemma4(weights) {
        // Phase 5d (vision-support epic): Gemma 4 has no vision tower wired
        // up — the image-admission path (`laiath-engine::state.rs`) only
        // ever populates `pending_vits` for Qwen-VL requests, so this should
        // never fire for Gemma 4. Upgraded from `debug_assert!` to a real
        // `Result` rejection: the admission-time gate in `state.rs` only
        // checks whether *any* vision weights were loaded (`--mmproj`), not
        // whether the loaded base model is actually Gemma4 vs Qwen-VL, so a
        // request-routing bug could otherwise reach this point in a release
        // build with a non-empty `pending_vits` and have the image silently
        // dropped instead of the request failing loudly.
        if !pending_vits.is_empty() {
            anyhow::bail!("Gemma 4 prefill does not support pending_vits (images)");
        }
        // Lever C Increment 0 (`LAIATH_GEMMA4_FULLSEQ_MOE=1`): this call
        // site is only reached for a cold, non-MTP, no-radix-hit prefill
        // (the MTP driver calls `prefill_with_cache_gemma4` directly, and
        // radix-hit continuations go through `prefill_from_pos_qwen`
        // instead) — i.e. exactly the precondition the full-seq MoE entry
        // requires. `lib.rs` widens the scheduler's outer prefill chunk to
        // `max_ctx` under this flag so `input_ids` here already spans the
        // whole prompt.
        if gpu_cache.is_some() && super::super::gemma4::gemma4_fullseq_moe_enabled() {
            return crate::model::forward_gemma4::prefill_fullseq_moe_gemma4(
                weights, input_ids, session, gpu, gpu_cache,
            );
        }
        return crate::model::forward_gemma4::prefill_with_cache_gemma4(weights, input_ids, session, gpu, gpu_cache);
    }

    if crate::model::arch_dispatch::is_qwen4exp(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("qwen4exp prefill does not support pending_vits (images)");
        }
        return crate::model::forward::qwen4exp_prefill::prefill_qwen4exp(weights, input_ids, session, gpu, gpu_cache, 0);
    }
    if crate::model::arch_dispatch::is_qwen4moe(weights) {
        // Image / video request (splices, or a position table whose text windows need the shifted positions).
        if !pending_vits.is_empty() || session.mrope_positions.is_some() {
            return crate::model::forward::qwen4moe_prefill::prefill_qwen4moe_vit(
                weights, input_ids, session, gpu, gpu_cache, 0, &pending_vits, computed_embeddings,
            );
        }
        // A text-only prefill resets the decode position delta (a stale image delta would shift text positions).
        crate::model::forward::qwen4moe::reset_text_prefill_delta(session);
        return crate::model::forward::qwen4moe_prefill::prefill_qwen4moe(weights, input_ids, session, gpu, gpu_cache, 0);
    }

    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        if !pending_vits.is_empty() {
            anyhow::ensure!(session.pos == 0, "inkling2_loop: prefill_with_cache requires an empty session (pos == 0), got {}", session.pos);
            return crate::model::arch::inkling2_loop::prefill::prefill_from_pos_inkling2_vit(
                weights, input_ids, session, gpu, gpu_cache, 0, &pending_vits, computed_embeddings,
            );
        }
        return crate::model::arch::inkling2_loop::prefill::prefill_with_cache_inkling2(weights, input_ids, session, gpu, gpu_cache);
    }

    // Llama peer (dense, all full attention): own paged prefill body.
    if crate::model::arch_dispatch::is_llama(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("llama prefill does not support pending_vits (images)");
        }
        return super::super::llama::prefill_with_cache_llama(weights, input_ids, session, gpu, gpu_cache);
    }
    // muse-glimmer: own paged prefill body.
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("muse-glimmer prefill does not support pending_vits (images)");
        }
        return super::super::muse_glimmer::prefill_with_cache_muse_glimmer(weights, input_ids, session, gpu, gpu_cache);
    }
    crate::model::expert_prefetch::mc5_prefetch_with(|rt| rt.reset_row());

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let n = seq_len * hidden_size;

    // ADR-007 Phase 4 bring-up (T2): dump hidden states / attn-norm
    // intermediates to .npy files for layer-by-layer comparison. Mirrors
    // `forward_qwen`'s dump setup above — same env vars, same guard
    // semantics (no-op / zero cost unless the vars are set).
    let dump_dir = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok();
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).ok();
        eprintln!("[prefill] Dumping hidden states to {dir}");
    }
    let dump_attn_norm_dir = laiath_diag::diag_env!("LAIATH_DUMP_ATTN_NORM").ok();
    if let Some(ref dir) = dump_attn_norm_dir {
        std::fs::create_dir_all(dir).ok();
    }

    // G2 (perf-visibility #606): tag every kernel event in this forward with the
    // ForwardType key so the triage can segment the host trace per type. b=1
    // (single-session chunk-1), m=seq_len (the chunk size). The device marker
    // (same in-order queue, fire-and-forget) lets unitrace segment the DEVICE
    // timeline per forward type — the host tag's device counterpart.
    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("prefill_with_cache|b=1|m={seq_len}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::PrefillWithCache);

    assert!(
        session.pos == 0,
        "prefill() requires an empty session (pos == 0). Call session.reset() first."
    );
    assert!(
        seq_len <= session.max_context,
        "seq_len {} > max_context {}", seq_len, session.max_context
    );

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[prefill] seq_len={seq_len}, hidden_size={hidden_size}, n_layers={}", weights.n_layers);
    }

    // Bucketed to `prefill_dense_m_bucket(seq_len)` — see the matching
    // comment in `forward_qwen` above; the dense-MLP GEMM dispatch below
    // reads/writes at that bucketed M.
    // dGPU 3-tier: reuse the previous request's cold scratch of the same bucket (see `spare_scratch_offer`).
    // Issue 312 WP-MEM1: drop the decode-time SSD pool extension before scratch is allocated.
    weights.smoe_pool_decode_ext_shrink(gpu);
    let scratch_m = prefill_dense_m_bucket(seq_len);
    let mut buf = match crate::model::session_cache::spare_scratch_take(
        crate::model::session_cache::SpareFlavor::Cold, |cap, _| cap == scratch_m,
    ) {
        Some((b, _)) => b,
        None => ScratchBuffers::alloc_soa(gpu, scratch_m, 1, weights)?,
    };

    // Upload position IDs (0..seq_len, or the real M-RoPE 3-axis positions
    // when this request carries image(s)). Phase B (chunk-straddling image
    // splice): when the request's FULL 3-axis position table was
    // precomputed at admission (`session.mrope_positions`, over the fully
    // expanded prompt), slice out this chunk's `[0, seq_len)` range per
    // axis (single-source-of-truth with `prefill_from_pos_qwen`'s chunk
    // 2+ slicing) instead of recomputing from just this chunk's
    // `input_ids`. Falls back to a fresh `compute_mrope_position_ids` call
    // when `mrope_positions` is `None` (text-only requests, or a session
    // predating this feature) — with an empty `pending_vits` (the vast
    // majority of calls — no image) that returns 3 identical `0..seq_len`
    // copies, bit-identical to the pre-M-RoPE upload. `buf.positions` is
    // row-major by axis; RoPE kernels read all 3 axes via
    // `mrope_axis_of_slot` (see attention_qwen.rs call sites).
    let mrope_pos: [Vec<i32>; 3] = if let Some(positions) = session.mrope_positions.as_ref() {
        [
            positions[0][..seq_len].to_vec(),
            positions[1][..seq_len].to_vec(),
            positions[2][..seq_len].to_vec(),
        ]
    } else {
        let image_grid_thw_vec: Vec<(u32, u32, u32)> = pending_vits.iter().map(|img| {
            let [t, h, w] = img.image_grid_thw;
            (t as u32, h as u32, w as u32)
        }).collect();
        super::mrope::compute_mrope_position_ids(
            input_ids,
            if image_grid_thw_vec.is_empty() { None } else { Some(image_grid_thw_vec.as_slice()) },
            crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID,
            crate::model::config::QWEN35_VL_SPATIAL_MERGE_SIZE,
        ).map_err(anyhow::Error::msg)?
    };
    // `mrope_position_delta = (max_axis_value_after_prefill + 1) - seq_len`
    // (mirrors transformers' `rope_deltas`). With no image, every axis is
    // `0..seq_len` so `max + 1 - seq_len == 0` exactly — decode position
    // stays `session.pos` unchanged (regression guard).
    //
    // Chunked prefill (chunk-straddling image splice): `mrope_position_delta`
    // is write-once, set here in chunk 1 and never recomputed by later
    // chunks (`prefill_from_pos_qwen`). When `session.mrope_positions` holds
    // the FULL 3-axis table for the entire (expanded) prompt, the delta must
    // be derived from that full table's max and full length — NOT from this
    // chunk's own `mrope_pos` slice / `seq_len` — otherwise a high-water-mark
    // (image H/W axis, or later text positions) outside chunk 1 is missed
    // and every decode-time RoPE position for the rest of the request is
    // corrupted.
    if let Some(positions) = session.mrope_positions.as_ref() {
        session.mrope_position_delta = super::mrope::mrope_position_delta_from_full_table(positions);
    } else {
        let max_axis_pos = mrope_pos.iter()
            .flat_map(|axis| axis.iter().copied())
            .max()
            .unwrap_or(-1);
        session.mrope_position_delta = (max_axis_pos as i64 + 1) - seq_len as i64;
    }
    let pos_ids: Vec<i32> = mrope_pos.concat();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup — dtype-aware (Qwen3.5: Q8_0; Qwen3.6: Q4_K)
    // R97d: use cached weights.token_embd_cpu instead of re-reading from
    // disk every prefill (previously ~430MB/call wasted I/O at chunk=512).
    let mut hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), n);

    // Phase A (multi-image support) / Phase 5d (image-support epic) — ViT
    // forward + embedding splice. Loops over every pending image (in prompt
    // order), overwriting each image's own `splice_len` placeholder-token
    // rows of the just-computed text embedding with that image's ViT merged
    // output rows, BEFORE the buffer is uploaded to the GPU and layer 0
    // runs. `state.rs`'s admission-time check already guarantees each
    // image's whole image-token run fits in this one (cold, single-chunk)
    // prefill call.
    // A video item yields one splice per span sharing one `image_index`:
    // compute its ViT output once per call (memo keyed by `image_index`).
    let mut vit_memo: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    for img in pending_vits.iter() {
        // On a cache HIT, `cached_embedding` is the already-computed merged
        // output for this exact image — use it verbatim and skip the GPU
        // ViT forward entirely. On a MISS, run the ViT forward as before.
        let vit_out = if let Some(cached) = img.cached_embedding.as_ref() {
            cached.clone()
        } else if let Some((_, m)) = vit_memo.iter().find(|(i, _)| *i == img.image_index) {
            m.clone()
        } else {
            let out = std::sync::Arc::new(crate::model::vit_forward::vit_forward_one_image(
                img.vit_weights,
                gpu,
                &crate::model::vit_forward::VitImageInput {
                    pixel_values: img.pixel_values,
                    grid_thw: img.image_grid_thw,
                },
            )?);
            computed_embeddings.push((img.image_index, out.clone()));
            vit_memo.push((img.image_index, out.clone()));
            out
        };
        anyhow::ensure!(
            img.vit_weights.config.out_hidden_size == hidden_size,
            "prefill_with_cache_qwen: ViT output hidden size {} != model hidden_size {hidden_size}",
            img.vit_weights.config.out_hidden_size,
        );
        anyhow::ensure!(
            vit_out.len() == img.full_splice_len * hidden_size,
            "prefill_with_cache_qwen: ViT output rows {} != full_splice_len {}",
            vit_out.len() / hidden_size, img.full_splice_len,
        );
        anyhow::ensure!(
            img.splice_start + img.splice_len <= seq_len,
            "prefill_with_cache_qwen: splice range [{}, {}) out of bounds for seq_len {seq_len}",
            img.splice_start, img.splice_start + img.splice_len,
        );
        let src = &vit_out[img.embedding_row_offset * hidden_size
            ..(img.embedding_row_offset + img.splice_len) * hidden_size];
        let dst_off = img.splice_start * hidden_size;
        hidden_host[dst_off..dst_off + src.len()].copy_from_slice(src);
        if splice_rows_trace_on() {
            trace_splice_rows(img, src, hidden_size, img.splice_start, &mrope_pos[0], &mrope_pos[1], &mrope_pos[2]);
        }
    }
    // int4-pure debug: dump the embedding at position 0 and last. Opt-in via
    // `LAIATH_INT4_DEBUG_LM=1`. Upstream corruption vs. lm-head corruption can
    // be distinguished by comparing these values across branches.
    if laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LM").is_ok() {
        let last_base = (seq_len - 1) * hidden_size;
        eprintln!("[int4-debug] embd_dtype={} first_token_id={} last_token_id={}",
            {
                use crate::model::weights::tensor_dtype;
                tensor_dtype(&weights.gguf, "token_embd.weight")
            },
            input_ids[0], input_ids[seq_len - 1]);
        eprintln!("[int4-debug] embed[t=0,  0..8] = {:?}",
            &hidden_host[..8.min(hidden_size)]);
        eprintln!("[int4-debug] embed[t=last, 0..8] = {:?}",
            &hidden_host[last_base..last_base + 8.min(hidden_size)]);
        let last_norm_sq: f64 = hidden_host[last_base..last_base + hidden_size]
            .iter().map(|&v| (v as f64) * (v as f64)).sum();
        eprintln!("[int4-debug] embed[t=last] L2 = {:.6}", last_norm_sq.sqrt());
        // phase_b_debug3 Recommendation A: RoPE sanity check. The Qwen3.6
        // GGUF should report freq_base=10_000_000 and dim_count=64. If
        // either is the generic default (10_000 / head_dim=256) the
        // model loses positional info — every token looks like sequence
        // start and the lm_head favors chat-structure tokens.
        // Debug-print uses FA arm (Qwen3.6 has only one RoPE arm; Gemma 4
        // log path will need a per-layer dump, not in scope here).
        let rope_fa = weights.config.rope.fa;
        eprintln!("[int4-debug] RoPE theta_base={:.1} dim_count={} n_heads={} head_dim={}",
            rope_fa.theta_base,
            rope_fa.dim_count,
            weights.n_heads,
            weights.head_dim);
    }
    buf.hidden.copy_from_host(&hidden_host)?;
    bf16_act::maybe_roundtrip(&buf.hidden, n);

    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_emb.npy"),
            &hidden_host,
            &[seq_len, hidden_size],
        );
    }

    // int4-pure debug: sanity-check the embedding after upload. Opt-in via
    // LAIATH_INT4_DEBUG_LAYERS=1. Expected L2(last) ≈ 0.315 on qwen3.6-Q4_0
    // with "What is 2+2?" prompt. If ≫ 0.3, embed_lookup is the bug.
    if laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
        let mut h = vec![0.0f32; n];
        buf.hidden.copy_to_host(&mut h).ok();
        let off = (seq_len - 1) * hidden_size;
        let last = &h[off..off + hidden_size];
        let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        eprintln!(
            "[int4-debug] POST-EMBED L2(last)={:.4} first8={:?}",
            l2, &last[..8.min(hidden_size)]
        );
    }

    let eps = 1e-6_f32;

    // Phase-level timers enabled with LAIATH_PROFILE_PREFILL=1. Each bucket wall-clocks
    // one kernel group across all layers; we sync before/after so the number reflects
    // GPU execute + host overhead, not just submission.
    let profile_prefill = laiath_diag::diag_env!("LAIATH_PROFILE_PREFILL").is_ok();
    // Per-layer timing enabled with LAIATH_PROFILE_PREFILL_LAYERS=1. Logs
    // wall time of each full layer (attn_norm + gdn/fa + residual + ffn_norm + moe).
    let profile_layers = laiath_diag::diag_env!("LAIATH_PROFILE_PREFILL_LAYERS").is_ok();
    let mut t_attn_norm = std::time::Duration::ZERO;
    let mut t_gdn = std::time::Duration::ZERO;
    let mut t_gdn_save = std::time::Duration::ZERO;
    let mut t_fa = std::time::Duration::ZERO;
    let mut t_residual = std::time::Duration::ZERO;
    let mut t_ffn_norm = std::time::Duration::ZERO;
    let mut t_moe = std::time::Duration::ZERO;
    let mut per_layer_us: Vec<u64> = if profile_layers { Vec::with_capacity(weights.n_layers) } else { Vec::new() };
    // Fine-grained GDN sub-stage buckets (only filled when profile_layers is on).
    // Each bucket wraps gpu.sync() so the timing reflects GPU execute + host D->H cost
    // rather than async submission overhead.
    let mut t_gdn_fwd: u64 = 0;
    let mut t_gdn_save_conv_kernel: u64 = 0;
    let mut t_gdn_conv_d2h: u64 = 0;
    let mut t_gdn_state_d2h: u64 = 0;

    // LAIATH_DEBUG_FOLD_LAYERS: if the weight loader only cached N < n_layers
    // layers (fold experiment), alias index i % N for the rest of the forward
    // pass so compute/activation traffic remains identical while weight
    // footprint is N/n_layers of the full model.
    let fold_n = weights.layers.len();
    // Alias-to-`layers[il % fold_n]` ONLY under the LAIATH_DEBUG_FOLD_LAYERS
    // perf hack (`weights.fold_mode`). A partial cache (offload mode) also
    // has `fold_n < n_layers` but must fall through to on-demand
    // `load_layer`, not alias — aliasing an FA layer onto a cached GDN
    // layer panics in `gdn_state`. See ModelWeights::fold_mode.
    let fold_active = weights.fold_mode && fold_n > 0;
    // Task smoe-pruned-v2-wl14-gaps Step 1 (Lever B — real overlap). Whether
    // the arena pipeline is on at all (checked once, not per-layer).
    let arena_pipeline_on = crate::model::prefill_soa_arena::prefill_arena_enabled();
    // Holds a layer that was `prepare_prefill_layer_pipelined`-ed AHEAD OF
    // TIME (at the end of the PREVIOUS iteration, right after that layer's
    // compute kernels were enqueued — see the lookahead call below) so this
    // layer's gather + bulk H2D genuinely overlapped the previous layer's
    // GPU compute, instead of the host blocking on a `gpu.sync()` first.
    let mut prepared_next: Option<(usize, PrefillLayer)> = None;
    // 12-10 S1 item B: fused add + rms_norm + bf16 cast + rotate (prefill m > 64 only).
    // `attn_norm_done`: the previous layer's FFN residual kernel already wrote this
    // layer's attn_norm output (scratch, scratch_bf16) and its rotation (rot).
    let fnr_on = fused_norm_rot_on(weights, seq_len);
    let _fnr_guard = PrerotGuard::new();
    let mut attn_norm_done = false;
    for il in 0..weights.n_layers {
        let _s_layer = super::debug::layer_span(weights, il, "prefill");
        // See the cold-prefill loop above: only needed under SSD MoE offload.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let layer_t0 = if profile_layers { Some(std::time::Instant::now()) } else { None };
        let owned_layer;
        // Whether THIS layer was served by the arena pipeline's slot alias
        // (i.e. `owned_layer` borrows pipeline-owned device memory and owns
        // no `DeviceArena` of its own). This — NOT the global
        // `arena_pipeline_on` flag — is what gates skipping the per-layer
        // end-of-iteration `gpu.sync()` below: `owned_layer` is dropped at
        // the end of this loop body, and on every OTHER arm that drop runs
        // `DeviceArena::drop` -> `laiath_gpu_free` IMMEDIATELY (see
        // gpu.rs `impl Drop for DeviceArena`), which would free ~0.5 GB of
        // layer weights while this layer's kernels are still in flight.
        let mut layer_from_pipeline = false;
        let layer: &LayerWeights = if fold_active {
            &weights.layers[il % fold_n]
        } else if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else if arena_pipeline_on && weights.prefill_pipeline_fast_path_eligible(il, seq_len) {
            // Fast path via the reusable pipeline: no per-layer `DeviceArena`
            // alloc/free happens here (the pipeline's 2 slots are fixed for
            // the whole session, and the non-routed alias below borrows —
            // never owns — device memory), so the "previous iteration's
            // freed arena hasn't drained yet" reclaim-drain sync in the
            // `else` arm below does not apply and is skipped for this layer.
            owned_layer = match prepared_next.take() {
                Some((pl, prepped)) if pl == il => prepped,
                // No (or stale) lookahead — e.g. the very first layer of
                // this request, or an eligibility flip vs. the previous
                // iteration's lookahead. Prepare synchronously now (no
                // overlap for THIS transition, but still correct and still
                // uses the reusable pipeline).
                _ => weights.prepare_prefill_layer_pipelined(il, gpu)?,
            };
            layer_from_pipeline = true;
            // dGPU device gather: submit layer il+1's staged H2D now (its gather kernel is
            // enqueued by the lookahead prepare at the end of this layer), so the copies run
            // under this layer's compute. No-op off the device-gather path.
            weights.stage_prefill_layer_pipelined(il + 1, gpu, seq_len)?;
            &owned_layer
        } else {
            // Offload path (baseline / cold-fallback: streaming, fold,
            // gemma4, non-resident, short-chunk-AOS, or the arena pipeline
            // disabled entirely): the previous iteration's `owned_layer` was
            // dropped (device free *enqueued*) but the in-order queue has
            // not drained, so the driver has not physically reclaimed it.
            // Drain here before allocating this layer's arenas, otherwise
            // ~0.5 GB/layer of "freed" memory piles up and a later malloc
            // OOMs (observed: ~30 offloaded layers exhausted UMA before
            // layer 40). Cost is paid only on this (real per-layer
            // DeviceArena-allocating) path — the arena-pipeline fast path
            // above never reaches this arm.
            gpu.sync();
            owned_layer = weights.load_layer_prefill(il, gpu, seq_len)?;
            &owned_layer
        };
        // [prefill-pool] compute_ms: wall-clock time from load_layer_prefill
        // returning to this layer's forward compute (attn + MoE) finishing,
        // logged just before the loop moves to layer il+1. Only meaningful
        // (and only logged) on the SSD-offload path where load_layer_prefill
        // actually ran above.
        let t_compute_start = std::time::Instant::now();

        // attn_norm
        let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
        let fused_top = std::mem::take(&mut attn_norm_done)
            || (fnr_on
                && fused_norm_rot(weights, &mut buf, gpu, std::ptr::null(), layer.attn_norm.as_ptr(),
                                  false, seq_len, seq_len, eps, attn_stage_consumer_n(weights, il))?);
        if !fused_top {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("RMSNorm failed at layer {il}")); }
        // Round-30: skip the in-place f32 round-trip when seq_len > 64.
        // After Round-17 added sync_to_bf16(&buf.scratch -> &buf.scratch_bf16)
        // and Round-19A.2 routed all GDN/FA/MoE-shexp f32 consumers of
        // buf.scratch through bf16-input oneDNN dispatches that read
        // ONLY from scratch_bf16 (when m>64), the f32 buf.scratch is no
        // longer consumed on the steady-state prefill path. The round-trip
        // becomes dead memory traffic. bf16-rounding is idempotent so the
        // sync_to_bf16 below produces bit-identical output regardless of
        // whether maybe_roundtrip ran first.
        if seq_len <= 64 {
            bf16_act::maybe_roundtrip(&buf.scratch, seq_len * hidden_size);
        }
        // Round-17: populate scratch_bf16 shadow so GDN α/β can dispatch
        // the true bf16-input oneDNN GEMM (`laiath_onednn_matmul_bf16_bt`)
        // instead of the f32-input variant whose internal staging stages
        // f32→bf16 every call (~500 ms/iter on 35B-A3B). The bf16 here is
        // bit-identical to the high-16 bits of the (already maybe_roundtrip-rounded)
        // f32 scratch — so passing it as bf16 is lossless.
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, seq_len * hidden_size);
        }
        if profile_prefill { gpu.sync(); t_attn_norm += t0.unwrap().elapsed(); }

        if let Some(ref dir) = dump_attn_norm_dir {
            let mut h = vec![0.0f32; seq_len * hidden_size];
            buf.scratch.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("attn_norm_layer_{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
        }

        // int4-pure fine-grained debug (layer 0 only): probe each sub-stage
        // of layer 0 so we can pinpoint which sub-op produces the 10x
        // amplification reported in layer_l2_compare.md.
        if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            gpu.sync();
            let mut sc = vec![0.0f32; seq_len * hidden_size];
            buf.scratch.copy_to_host(&mut sc).ok();
            let off = (seq_len - 1) * hidden_size;
            let last = &sc[off..off + hidden_size];
            let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[int4-debug] L0 POST-ATTN_NORM L2(last)={:.4} max|x|={:.4} first8={:?}",
                l2, max_abs, &last[..8.min(hidden_size)]
            );
            // Also sample the attn_norm learned weight (f32, [hidden_size]).
            let mut w = vec![0.0f32; hidden_size];
            layer.attn_norm.copy_to_host(&mut w).ok();
            let w_l2: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let w_max = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[int4-debug] L0 attn_norm.weight L2={:.4} max|x|={:.4} first8={:?}",
                w_l2, w_max, &w[..8.min(hidden_size)]
            );
        }

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                // Reset GDN state from session (zeros on first call). dGPU device gather: the next
                // layer's staged expert H2D was just submitted to the copy queue, and a blocking upload
                // here waits for all of it (every memcpy queues behind the copy-queue memcpys) before
                // this layer's attention is even submitted, so the copies never overlap compute on GDN
                // layers (task 10-10 round 2). A fresh session's state is zero: zero it on the device
                // instead (in order on the compute queue, no host wait).
                let st = session.gdn_state(il);
                if crate::model::prefill_soa_arena::staged_h2d_in_flight() && st.iter().all(|&x| x == 0.0) {
                    let rc = unsafe { laiath_kernels::elementwise::laiath_zero(buf.gdn_state.as_mut_ptr(), st.len() as i32) };
                    if rc != 0 { return Err(anyhow::anyhow!("gdn state zero failed at layer {il}")); }
                } else {
                    buf.gdn_state.copy_from_host(st)?;
                }

                // Trace state entering GDN kernel (cold path: expect zeros).
                if il < 3 {
                    trace_state_f32(gpu, &buf.gdn_state, 32, il, "GDN_IN_state");
                    trace_state_f32(gpu, &buf.conv_state_gpu, 32, il, "GDN_IN_conv");
                }

                // Prefill: use GPU conv1d (None = no state), but save conv state after
                let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
                let t_fwd_start = if profile_layers { Some(std::time::Instant::now()) } else { None };
                crate::model::layers::gdn::gdn_forward(layer.gdn.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il,
                    None, false, false, /*skip_attn_out_f32_sync=*/ false,
                    /*scratch_bf16_live=*/ true)?;
                bf16_act::maybe_roundtrip(&buf.attn_out, seq_len * hidden_size);
                if profile_prefill { gpu.sync(); t_gdn += t0.unwrap().elapsed(); }
                if profile_layers { gpu.sync(); t_gdn_fwd += t_fwd_start.unwrap().elapsed().as_micros() as u64; }

                // Layer trace: dump attn_out's last token hash + first 4 f32.
                trace_layer_attn_out(gpu, &buf.attn_out, seq_len, hidden_size, il, "GDN_cold");
                // FULL-buffer hash companion -- see FA_cold_fullbuf comment
                // below for why (last-token-only trace_layer_attn_out can't
                // catch a divergence at an earlier sequence position).
                crate::model::forward::qwen::debug::trace_raw_hash(gpu, buf.attn_out.as_ptr(), seq_len * hidden_size, il, "GDN_cold_fullbuf");

                // int4-pure fine-grained debug (layer 0): probe attn_out after GDN.
                if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
                    gpu.sync();
                    let mut ao = vec![0.0f32; seq_len * hidden_size];
                    buf.attn_out.copy_to_host(&mut ao).ok();
                    let off = (seq_len - 1) * hidden_size;
                    let last = &ao[off..off + hidden_size];
                    let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                    let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    eprintln!(
                        "[int4-debug] L0 POST-GDN attn_out L2(last)={:.4} max|x|={:.4} first8={:?}",
                        l2, max_abs, &last[..8.min(hidden_size)]
                    );
                }
                let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };

                // Save last (kernel_size-1)=3 tokens' PRE-conv QKV projection for decode
                // conv1d state. MUST read from buf.qkv_conv — that holds the pre-conv
                // values in channels-first layout [qkv_dim, seq_len]. Previously read
                // from buf.qkv, which was correct before conv1d was moved out-of-place
                // but now holds POST-conv+silu values in [qkv_dim, seq_len] layout —
                // wrong both semantically (post-conv vs pre-conv) and layout-wise
                // (indexing as [seq_len, qkv_dim]). Decode's first conv1d step then
                // mixed wrong history into the attention inputs, producing logits with
                // ~half the expected magnitude (Multi 4 turn 2 regression on Qwen3.6).
                // GPU-side pack (d3300adc port); see mirror in forward.rs.
                {
                    let gdn_cfg = weights.config.gdn();
                    let qkv_dim = gdn_cfg.qkv_dim();
                    let conv_pad = gdn_cfg.conv_kernel - 1;
                    let tk = if profile_layers { Some(std::time::Instant::now()) } else { None };
                    // When the bf16 GDN prefill path ran, it already populated
                    // buf.conv_state_new directly from qkv_conv_bf16 (the f32
                    // qkv_conv was NOT reconstructed — that full seq*qkv_dim
                    // conversion was the dominant bf16 prefill-TTFT regression).
                    // Skip the redundant f32 save here; otherwise run the normal
                    // f32 save reading buf.qkv_conv. The fused f32 prep kernel
                    // likewise wrote conv_state_new itself (qkv_conv not filled).
                    if !super::phase_state::gdn_bf16_prefill_ran()
                        && !super::phase_state::gdn_prep_fused_saved_conv() {
                        let rc = unsafe {
                            laiath_kernels::elementwise::laiath_gdn_save_conv_state(
                                buf.qkv_conv.as_ptr(),
                                buf.conv_state_new.as_mut_ptr(),
                                qkv_dim as i32, seq_len as i32, conv_pad as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("gdn_save_conv_state failed at layer {il}")); }
                    }
                    if profile_layers { gpu.sync(); t_gdn_save_conv_kernel += tk.unwrap().elapsed().as_micros() as u64; }
                    let state = session.gdn_conv_state_mut(il);
                    debug_assert_eq!(state.len(), qkv_dim * conv_pad);
                    let td = if profile_layers { Some(std::time::Instant::now()) } else { None };
                    buf.conv_state_new.copy_to_host(&mut state[..qkv_dim * conv_pad])?;
                    if profile_layers { t_gdn_conv_d2h += td.unwrap().elapsed().as_micros() as u64; }
                }

                // Save updated GDN state back to session
                let td = if profile_layers { Some(std::time::Instant::now()) } else { None };
                buf.gdn_state.copy_to_host(session.gdn_state_mut(il))?;
                if profile_layers { t_gdn_state_d2h += td.unwrap().elapsed().as_micros() as u64; }
                // Trace END-of-prefill state at L0-L2 (cold reference truth).
                if il < 3 {
                    trace_state_f32(gpu, &buf.gdn_state, 4, il, "GDN_END_state");
                }
                // P2.3-d: also mirror the final GDN state + conv state
                // into `gpu_cache.gdn_states[gdn_idx]` / `gdn_conv_states[gdn_idx]`
                // so subsequent decode_step_impl (which reads the
                // gpu_cache GPU buffers, NOT session) sees the post-
                // prefill state. Without this, decode's GDN recurrent
                // state starts from the zero-init buffers that
                // `from_session` allocated — producing the wrong Q for
                // every subsequent decode step.
                if let Some(ref mut gc) = gpu_cache {
                    let gdn_idx = gc.sub_idx(il);
                    // f32 state + conv state: d2d copy from buf → gc. Both sides are GPU
                    // buffers (`gpu.alloc`), so use the d2d entry: the h2d entry's pinned
                    // bounce CPU-reads the GPU-resident shared-USM source, a page fault that
                    // deadlocks libze against a concurrent copy from another thread (#507).
                    unsafe {
                        let n_state =
                            (session.gdn_state(il).len() * std::mem::size_of::<f32>()) as i64;
                        let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            gc.gdn_states[gdn_idx].as_mut_ptr() as *mut u8,
                            buf.gdn_state.as_ptr() as *const u8,
                            n_state,
                        );
                        if rc != 0 { return Err(anyhow::anyhow!("gdn state d2d to gpu_cache failed at layer {il} rc={rc}")); }
                        let n_conv =
                            (session.gdn_conv_state(il).len() * std::mem::size_of::<f32>()) as i64;
                        let rc = laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                            gc.gdn_conv_states[gdn_idx].as_mut_ptr() as *mut u8,
                            buf.conv_state_new.as_ptr() as *const u8,
                            n_conv,
                        );
                        if rc != 0 { return Err(anyhow::anyhow!("gdn conv state d2d to gpu_cache failed at layer {il} rc={rc}")); }
                    }
                    // bf16 shadow, if the cache has one.
                    if !gc.gdn_states_bf16.is_empty() {
                        let n_state = session.gdn_state(il).len() as i32;
                        let n_conv = session.gdn_conv_state(il).len() as i32;
                        unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_states[gdn_idx].as_ptr(),
                                gc.gdn_states_bf16[gdn_idx].as_mut_ptr(),
                                n_state,
                            );
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_conv_states[gdn_idx].as_ptr(),
                                gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(),
                                n_conv,
                            );
                        }
                    }
                }
                if profile_prefill { t_gdn_save += t0.unwrap().elapsed(); }
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
                // WP-PF4A: paged K/V context for the chunk-0 attention arm
                // (MiniCPM5, plain bf16 paged, no DropKV ring). Short shared
                // borrow of gpu_cache, ends with this statement.
                let paged0 = if matches!(weights.config.arch_tag(), crate::model::config::ModelArch::MiniCpm5) {
                    gpu_cache.as_ref().and_then(|gc| {
                        let fa_rank = gc.layer_map[il].1;
                        let is_tq = gc.kv_format.is_turboquant()
                            && !gc.tq_skip_layers.contains(&fa_rank)
                            && gc.fa_backing_tq.is_some();
                        let is_oscar = gc.kv_format == laiath_cache::KvFormat::OscarInt2
                            && gc.fa_backing_oscar.is_some();
                        if is_tq || is_oscar || gc.dropkv_ring.is_some() || gc.page_size == 0 {
                            return None;
                        }
                        let backing = gc.fa_backing.as_ref()?;
                        let k_dst = backing.k_mut_ptr(fa_rank);
                        let v_dst = backing.v_mut_ptr(fa_rank);
                        let block_table = gc.fa_block_tables_dev.as_ref()?.get(fa_rank)?.as_ptr();
                        if k_dst.is_null() || v_dst.is_null() || block_table.is_null() {
                            return None;
                        }
                        Some(crate::model::layers::attention::FaPaged0 {
                            k_dst, v_dst, block_table,
                            page_size: gc.page_size as i32,
                            blocks_per_session: session.max_context.div_ceil(gc.page_size) as i32,
                            fa_rank: fa_rank as i32,
                        })
                    })
                } else { None };
                let pre_gate_tap = gpu_cache.as_mut().and_then(|gc| {
                    let rank = gc.layer_map[il].1;
                    gc.dropkv_ring.as_mut().map(|r| (r, rank))
                });
                crate::model::layers::attention::fa_forward_qwen(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il, pre_gate_tap, paged0)?;
                // Step-1 BF16 sim: round-trip K/V before they are copied to the
                // host-side KV cache, so decode attention reads bf16-rounded values.
                // attn_out is rounded at the caller level below (after residual).
                let kv_stride = weights.n_kv_heads * weights.head_dim;
                bf16_act::maybe_roundtrip(&buf.fa_k, seq_len * kv_stride);
                bf16_act::maybe_roundtrip(&buf.fa_v, seq_len * kv_stride);
                {
                    // DropKV oracle dump (cold chunk K/V, start 0).
                    let c = crate::model::layers::attention::fa_dump_cfg();
                    if c.k_or_v() { crate::model::layers::attention::dump_fa_kv(gpu, weights, &buf, il, 0, seq_len); }
                }
                bf16_act::maybe_roundtrip(&buf.attn_out, seq_len * hidden_size);
                // Layer trace: dump the FA layer's own attn_out (post-SDP,
                // post-out-projection) -- mirrors the GDN branch's
                // trace_layer_attn_out(..., "GDN_cold") above. Existing FA
                // traces (buf_fa_k_pretoken/prefill_with_cache_bt/paged_K_*)
                // only cover the K/V projection+cache-write BEFORE attention
                // runs; this is the first trace point downstream of the
                // actual scaled-dot-product-attention (SDP) softmax kernel,
                // added to localize whether cross-device float divergence
                // (issue #841 PTL-vs-local) originates in SDP itself or is
                // only first observed one layer later (next GDN layer).
                trace_layer_attn_out(gpu, &buf.attn_out, seq_len, hidden_size, il, "FA_cold");
                // FULL-buffer hash (all seq_len tokens, not just the last)
                // -- trace_layer_attn_out above only samples the LAST token,
                // so it can't catch a divergence at an earlier position in
                // the sequence. The GDN sub-stage bisection traces (gdn.rs)
                // hash their FULL buffers, so this makes L3 directly
                // comparable to them apples-to-apples.
                crate::model::forward::qwen::debug::trace_raw_hash(gpu, buf.attn_out.as_ptr(), seq_len * hidden_size, il, "FA_cold_fullbuf");
                // OSCAR calibration hook (#528): when LAIATH_DUMP_QKV names a
                // directory, append this FA layer's post-RoPE K and pre-write V
                // activations as raw f32. Off by default — zero cost otherwise.
                if let Ok(dump_dir) = laiath_diag::diag_env!("LAIATH_DUMP_QKV") {
                    crate::model::utils::append_qkv_dump(
                        &dump_dir, il, &buf.fa_k, &buf.fa_v, seq_len * kv_stride,
                    );
                }
                if profile_prefill { gpu.sync(); t_fa += t0.unwrap().elapsed(); }

                // Save K and V for all prompt tokens. Paged path:
                // scatter-write K/V straight into the shared pool via
                // `laiath_kv_write_pos_bf16_paged_m`, bypassing the
                // legacy host D->H memcpy. Session's CPU-side fa_k/v
                // stays unused (radix and decode both read KV from pool).
                //
                // Kernel contract (elementwise_q4_0.rs:850):
                //   fn laiath_kv_write_pos_bf16_paged_m(
                //     kv_pool: *mut u16, block_table: *const i32,
                //     fa_layer_rank: i32, n_blocks_per_session: i32,
                //     page_size: i32, pos_start: i32, kv_stride: i32,
                //     m: i32, src_f32: *const f32) -> i32;
                if let Some(gc) = gpu_cache.as_mut() {
                    // Resolve FA-layer rank. layer_map[il] = (Gdn|FA, rank).
                    let (_, fa_rank) = gc.layer_map[il];
                    let page_size_i32 = gc.page_size as i32;
                    // n_blocks_per_session = device-side mirror capacity;
                    // paged kernel reads block_table[i] with
                    // 0 <= i < blocks_per_session. We sized this to
                    // max_ctx at from_session_with_paged.
                    let blocks_per_session =
                        session.max_context.div_ceil(gc.page_size) as i32;
                    let bt_dev = gc.fa_block_tables_dev.as_ref()
                        .expect("paged path requires fa_block_tables_dev populated")[fa_rank]
                        .as_ptr();
                    let is_tq_paged_prefill = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_rank)
                        && gc.fa_backing_tq.is_some();
                    let tq_key_fp8 = gc.kv_format.tq_key_is_fp8();
                    if is_tq_paged_prefill {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let n_kv_heads = weights.n_kv_heads;
                        let hd = weights.head_dim;
                        for pos in 0..seq_len {
                            let k_src = unsafe { buf.fa_k.as_ptr().add(pos * kv_stride) };
                            let v_src = unsafe { buf.fa_v.as_ptr().add(pos * kv_stride) };
                            let rc = if tq_key_fp8 {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8_paged(
                                        k_src,
                                        tq_backing.k_mut_ptr(fa_rank),
                                        tq_backing.k_scale_mut_ptr(fa_rank),
                                        bt_dev,
                                        blocks_per_session, page_size_i32,
                                        pos as i32, n_kv_heads as i32, hd as i32, kv_stride as i32,
                                    )
                                }
                            } else {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_paged(
                                        k_src,
                                        tq_backing.k_mut_ptr(fa_rank),
                                        tq_backing.k_scale_mut_ptr(fa_rank),
                                        bt_dev,
                                        blocks_per_session, page_size_i32,
                                        pos as i32, n_kv_heads as i32, hd as i32, kv_stride as i32,
                                    )
                                }
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!("prefill TQ paged K compress (layer {il} pos {pos}) rc={rc}"));
                            }
                            let rc = unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_values_paged(
                                    v_src,
                                    tq_backing.v_mut_ptr(fa_rank),
                                    tq_backing.v_scale_mut_ptr(fa_rank),
                                    bt_dev,
                                    blocks_per_session, page_size_i32,
                                    pos as i32, n_kv_heads as i32, hd as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!("prefill TQ paged V compress (layer {il} pos {pos}) rc={rc}"));
                            }
                        }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some()
                    {
                        // OSCAR INT2 paged prefill write (#528): per-position
                        // rotate + INT2-pack into the block-table-indexed pool.
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let n_kv_heads = weights.n_kv_heads;
                        let hd = weights.head_dim;
                        for pos in 0..seq_len {
                            let k_src = unsafe { buf.fa_k.as_ptr().add(pos * kv_stride) };
                            let v_src = unsafe { buf.fa_v.as_ptr().add(pos * kv_stride) };
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    k_src, gc.fa_oscar_rot_k[fa_rank].as_ptr(),
                                    osc.k_mut_ptr(fa_rank), osc.k_scale_mut_ptr(fa_rank),
                                    bt_dev, page_size_i32,
                                    pos as i32, n_kv_heads as i32, hd as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("prefill OSCAR paged K compress (layer {il} pos {pos}) rc={rc}")); }
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    v_src, gc.fa_oscar_rot_v[fa_rank].as_ptr(),
                                    osc.v_mut_ptr(fa_rank), osc.v_scale_mut_ptr(fa_rank),
                                    bt_dev, page_size_i32,
                                    pos as i32, n_kv_heads as i32, hd as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("prefill OSCAR paged V compress (layer {il} pos {pos}) rc={rc}")); }
                        }
                        if laiath_diag::diag_env!("LAIATH_DBG_OSCAR_PAGED").is_ok() && fa_rank == 0 {
                            gpu.sync();
                            let n_pg = (seq_len.div_ceil(gc.page_size)).min(8);
                            let mut bt = vec![0i32; n_pg];
                            unsafe { std::ptr::copy_nonoverlapping(bt_dev, bt.as_mut_ptr(), n_pg); }
                            // bt_dev is a device USM ptr; on UMA we can read it after sync.
                            eprintln!("[dbg-oscar-paged] prefill write fa0: {seq_len} pos, page_size={}, bt[0..{n_pg}]={:?}",
                                gc.page_size, bt);
                        }
                    } else {
                    let (k_dst, v_dst) = if let Some(backing) = gc.fa_backing.as_ref() {
                        (backing.k_mut_ptr(fa_rank), backing.v_mut_ptr(fa_rank))
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    // Trace buf.fa_k before KV write (cold reference side).
                    if fa_rank == 0 {
                        trace_state_f32(gpu, &buf.fa_k, 8, il, "buf_fa_k_pretoken");
                    }
                    if !k_dst.is_null() {
                    let rc_k = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                            k_dst, bt_dev,
                            0 /* fa_layer_rank — pool is pre-offset per layer */,
                            blocks_per_session, page_size_i32,
                            0 /* pos_start */, kv_stride as i32, seq_len as i32,
                            buf.fa_k.as_ptr(),
                        )
                    };
                    if rc_k != 0 {
                        return Err(anyhow::anyhow!("paged K write (layer {il} rank {fa_rank}) rc={rc_k}"));
                    }
                    let rc_v = unsafe {
                        laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                            v_dst, bt_dev,
                            0 /* fa_layer_rank */,
                            blocks_per_session, page_size_i32,
                            0, kv_stride as i32, seq_len as i32,
                            buf.fa_v.as_ptr(),
                        )
                    };
                    if rc_v != 0 {
                        return Err(anyhow::anyhow!("paged V write (layer {il} rank {fa_rank}) rc={rc_v}"));
                    }
                    }
                    // Cold-prefill KV trace (bf16 path only).
                    if fa_rank == 0 {
                        let n_blocks_dump = (seq_len.div_ceil(gc.page_size)).min(12);
                        trace_block_table(gpu, bt_dev, n_blocks_dump, il, "prefill_with_cache_bt");
                        let bt = gc.fa_block_tables.as_ref().unwrap()[fa_rank].clone();
                        if !bt.is_empty() {
                            trace_paged_k_bf16(gpu, k_dst as *const u16, bt[0], 0,
                                gc.page_size, kv_stride, il, "paged_K_pos0");
                            if bt.len() >= 2 {
                                trace_paged_k_bf16(gpu, k_dst as *const u16, bt[1], 36,
                                    gc.page_size, kv_stride, il, "paged_K_pos100");
                            }
                            let last_pos = seq_len.saturating_sub(1);
                            let lp_blk = last_pos / gc.page_size;
                            let lp_slot = last_pos % gc.page_size;
                            if lp_blk < bt.len() {
                                trace_paged_k_bf16(gpu, k_dst as *const u16, bt[lp_blk], lp_slot,
                                    gc.page_size, kv_stride, il, "paged_K_lastnew");
                            }
                        }
                    }
                    } // else (bf16 path)
                } else {
                    // Legacy session-slab path (byte-identical to pre-2.3-d).
                    let bytes = (seq_len * kv_stride * std::mem::size_of::<f32>()) as i64;
                    unsafe {
                        let k_dst = session.fa_k[il].as_mut().expect("FA layer K slab").as_mut_ptr();
                        let v_dst = session.fa_v[il].as_mut().expect("FA layer V slab").as_mut_ptr();
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                            k_dst as *mut u8, buf.fa_k.as_ptr() as *const u8, bytes);
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                            v_dst as *mut u8, buf.fa_v.as_ptr() as *const u8, bytes);
                    }
                }
            }
        }

        // Residual: hidden = hidden + attn_out
        // Item B: with a dense FFN, fuse residual + post_attention_norm + bf16 cast + the
        // dense-FFN input rotation (rot rows = the FFN m bucket) into one launch.
        let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
        let attn_out_ptr = buf.attn_out.as_ptr();
        let fused_post = fnr_on
            && layer.dense_mlp.is_some()
            && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_err()
            && fused_norm_rot(weights, &mut buf, gpu, attn_out_ptr,
                              layer.post_attention_norm.as_ptr(), true, seq_len,
                              prefill_dense_m_bucket(seq_len), eps,
                              dense_gate_stage_n(layer, weights))?;
        if !fused_post {
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Attn residual failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);
        }
        if profile_prefill { gpu.sync(); t_residual += t0.unwrap().elapsed(); }

        // int4-pure fine-grained debug (layer 0): probe hidden after attn residual.
        if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            gpu.sync();
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h).ok();
            let off = (seq_len - 1) * hidden_size;
            let last = &h[off..off + hidden_size];
            let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[int4-debug] L0 POST-ATTN-RESIDUAL hidden L2(last)={:.4} max|x|={:.4} first8={:?}",
                l2, max_abs, &last[..8.min(hidden_size)]
            );
        }

        // post_attention_norm
        let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
        if !fused_post {
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN norm failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.scratch2, seq_len * hidden_size);
        // Round-17: populate scratch2_bf16 shadow so the MoE router can
        // dispatch the true bf16-input oneDNN GEMM
        // (`laiath_onednn_matmul_bf16_bt`) instead of the f32-input
        // variant whose internal staging stages f32→bf16 every call.
        // Bit-identical because bf16 == high-16 of maybe_roundtrip'd f32.
        bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, seq_len * hidden_size);
        }
        if profile_prefill { gpu.sync(); t_ffn_norm += t0.unwrap().elapsed(); }

        // int4-pure fine-grained debug (layer 0): probe post_attention_norm output.
        if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            gpu.sync();
            let mut h = vec![0.0f32; seq_len * hidden_size];
            buf.scratch2.copy_to_host(&mut h).ok();
            let off = (seq_len - 1) * hidden_size;
            let last = &h[off..off + hidden_size];
            let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[int4-debug] L0 POST-POSTATTN_NORM L2(last)={:.4} max|x|={:.4} first8={:?}",
                l2, max_abs, &last[..8.min(hidden_size)]
            );
        }

        // int4-pure fine-grained debug (layer 0): dump MoE dtypes & SOA presence.
        if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            eprintln!(
                "[int4-debug] L0 MoE dtypes: gate_exp={} up_exp={} down_exp={} shexp={} | SOA: ge={} ue={} de={} gs={} us={} ds={}",
                layer.moe.gate_exp_dtype, layer.moe.up_exp_dtype, layer.moe.down_exp_dtype, layer.moe.shexp_dtype,
                layer.moe.gate_exps_soa.is_some(), layer.moe.up_exps_soa.is_some(), layer.moe.down_exps_soa.is_some(),
                layer.moe.gate_shexp_soa.is_some(), layer.moe.up_shexp_soa.is_some(), layer.moe.down_shexp_soa.is_some()
            );
        }

        let t0 = if profile_prefill { Some(std::time::Instant::now()) } else { None };
        ffn_forward(layer, weights, &mut buf, seq_len, gpu, il)?;
        // A 1-token prompt takes the fused MoE bf16-out arm (decode convention),
        // which leaves f32 moe_accum unwritten; the residual below reads f32.
        if super::phase_state::take_moe_bf16_out_ran() {
            bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, seq_len * hidden_size);
        }
        bf16_act::maybe_roundtrip(&buf.moe_accum, seq_len * hidden_size);
        if profile_prefill { gpu.sync(); t_moe += t0.unwrap().elapsed(); }

        // int4-pure fine-grained debug (layer 0): probe moe_accum output.
        if il == 0 && laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            gpu.sync();
            let mut h = vec![0.0f32; n];
            buf.moe_accum.copy_to_host(&mut h).ok();
            let off = (seq_len - 1) * hidden_size;
            let last = &h[off..off + hidden_size];
            let l2: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
            let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "[int4-debug] L0 POST-MOE moe_accum L2(last)={:.4} max|x|={:.4} first8={:?}",
                l2, max_abs, &last[..8.min(hidden_size)]
            );
        }

        // Residual: hidden = hidden + moe_out
        // Item B: when the next layer is resident, fuse this residual with the NEXT
        // layer's attn_norm + bf16 cast + rotation.
        let next_attn_norm = if fnr_on && !fold_active && il + 1 < weights.n_layers
            && il + 1 < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            Some(weights.layers[il + 1].attn_norm.as_ptr())
        } else {
            None
        };
        let moe_accum_ptr = buf.moe_accum.as_ptr();
        attn_norm_done = match next_attn_norm {
            Some(w) => fused_norm_rot(weights, &mut buf, gpu, moe_accum_ptr, w,
                                      false, seq_len, seq_len, eps,
                                      attn_stage_consumer_n(weights, il + 1))?,
            None => false,
        };
        if !attn_norm_done {
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN residual failed at layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);
        }

        // Task smoe-pruned-v2-wl14-gaps Step 1 (Lever B — the actual
        // overlap): right after enqueuing THIS layer's compute kernels
        // (all the kernel launches above — SYCL queue submission is async,
        // so the GPU is now free to work on them), do the NEXT layer's
        // host-side gather + issue its bulk async H2D copy into the OTHER
        // pipeline slot. The host CPU work (gather) and the GPU copy-engine
        // work (H2D) overlap this layer's compute-engine work WHEN the
        // target slot is free (see `PrefillSoaPipeline::prepare`'s per-slot
        // `pending` fence in `prefill_soa_arena.rs`) — that fence
        // transparently inserts a `gpu.sync()` instead when the slot isn't
        // proven idle yet, so this call is always safe (no reuse race) even
        // though it isn't unconditionally free (roughly every other layer
        // transition overlaps; the alternating one pays a drain — see that
        // module's doc comment for the full call-by-call trace).
        if arena_pipeline_on {
            let next_il = il + 1;
            prepared_next = if next_il < weights.n_layers
                && weights.prefill_pipeline_fast_path_eligible(next_il, seq_len)
            {
                Some((next_il, weights.prepare_prefill_layer_pipelined(next_il, gpu)?))
            } else {
                None
            };
        }

        // Keep this per-layer sync EXACTLY as-is (unconditional in effect)
        // for every layer NOT served by the arena pipeline — that covers the
        // whole default path (flag off) byte-for-byte, and also every
        // fallback/fold/resident layer interleaved among pipelined ones when
        // the flag IS on. It must stay for those layers because `owned_layer`
        // is dropped at the end of this loop body and, on the offload arm,
        // that drop calls `laiath_gpu_free` on this layer's ~0.5 GB of
        // `DeviceArena`s IMMEDIATELY (no queue wait — see
        // `impl Drop for DeviceArena` in gpu.rs). Without this drain the free
        // would race this layer's still-in-flight kernels: a use-after-free
        // of device memory, not merely a delayed reclaim. The `else` arm's
        // own leading `gpu.sync()` does NOT cover it — by the time the next
        // iteration runs, the free has already happened.
        //
        // Skipping it is correct (and is the point of the change) ONLY on the
        // pipeline fast path: there `owned_layer` is a pure alias
        // (`DeviceArena::empty()` views into pipeline-owned slots, drop is a
        // no-op), and the bulk H2D's ordering against a layer's MoE kernels
        // is carried by `depend_on_copies()` (a barrier on the in-order
        // compute queue), not by a host-side sync — leaving this sync in
        // would serialize compute behind H2D and defeat the lookahead above.
        // Slot reuse itself is fenced separately by
        // `PrefillSoaPipeline::prepare`'s per-slot `pending` flag.
        //
        // Do NOT call `weights.note_prefill_pipeline_device_idle()` here.
        // This drain sits AFTER the lookahead `prepare(il + 1)` above, so
        // the slot that call just wrote is `pending` precisely because its
        // reader (layer il+1's MoE kernels) has not been ENQUEUED yet —
        // a drain here proves nothing about it. Clearing `pending` on it
        // would let `prepare(il + 3)` skip its slot-reuse fence and let the
        // copy queue overwrite that slot while layer il+1's compute is
        // still in flight (the exact silent-corruption race
        // `PrefillSoaPipeline::prepare`'s per-slot `pending` flag exists to
        // close). The only sound "device is idle" notification is one taken
        // after EVERY prepared slot's reader has been enqueued — see the
        // end-of-loop fence in `prefill_from_pos_qwen`, which is placed
        // after the final iteration (which issues no lookahead) and is
        // therefore safe.
        if !layer_from_pipeline {
            gpu.sync();
        }

        if let Some(ref dir) = dump_dir {
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("hidden_after_layer_{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
            // Also dump attn_out and moe_accum when explicitly requested (for debug).
            if laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok() {
                let mut ao = vec![0.0f32; n];
                buf.attn_out.copy_to_host(&mut ao)?;
                save_npy(&std::path::Path::new(dir).join(format!("attn_out_layer_{il:02}.npy")),
                    &ao, &[seq_len, hidden_size]);
                let mut mo = vec![0.0f32; n];
                buf.moe_accum.copy_to_host(&mut mo)?;
                save_npy(&std::path::Path::new(dir).join(format!("moe_accum_layer_{il:02}.npy")),
                    &mo, &[seq_len, hidden_size]);
            }
        }

        // int4-pure debug: emit per-layer L2 norm of the (last-token) hidden
        // state after each complete layer. Opt-in via
        // LAIATH_INT4_DEBUG_LAYERS=1. Enables the next implementer to see
        // whether drift accumulates gradually (MoE/bf16 helper bug) or
        // appears sharply (a single layer's attention kernel).
        if laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LAYERS").is_ok() {
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h).ok();
            let off = (seq_len - 1) * hidden_size;
            let last = &h[off..off + hidden_size];
            let sum_sq: f64 = last.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let nan_count = last.iter().filter(|v| v.is_nan()).count();
            let max_abs = last.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let layer_kind = match layer.layer_type {
                crate::model::weights::LayerType::Gdn => "GDN",
                crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => "FA ",
            };
            eprintln!(
                "[int4-debug] layer {il:02} {layer_kind} L2(last)={:.4} max|x|={:.4} nan={} first8={:?}",
                sum_sq.sqrt(), max_abs, nan_count, &last[..8.min(hidden_size)]
            );
        }

        // DFlash/DSpark hidden extraction: write post-FFN hidden
        // [seq_len, hidden_size] directly into the GPU-resident tap target
        // (see phase_state::capture_tap_gpu) at specified target layers.
        // Triggered by set_extract_layers_gpu().
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    capture_tap_gpu(li, layers.len(), hidden_size, seq_len, &buf.hidden);
                }
            }
        });

        // DUMP per-layer hidden state for debugging (compare with vLLM)
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_PREFILL") {
            std::fs::create_dir_all(&dir).ok();
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(&dir).join(format!("layer{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
        }

        if profile_layers {
            gpu.sync();
            per_layer_us.push(layer_t0.unwrap().elapsed().as_micros() as u64);
        }

        // Gated on its OWN env var, not LAIATH_VERBOSE: this block inserts a
        // `gpu.sync()` that does not otherwise exist, so folding it into
        // LAIATH_VERBOSE would silently change the timing profile of every
        // verbose run (and, in `prefill_from_pos_qwen`, would reintroduce
        // exactly the per-layer sync R97c deleted). Opt in explicitly.
        if crate::model::expert_ssd_store::moe_ssd_enabled()
            && laiath_diag::diag_env!("LAIATH_PREFILL_POOL_PROFILE").is_ok()
        {
            gpu.sync();
            let compute_ms = t_compute_start.elapsed().as_millis();
            eprintln!("[prefill-pool] layer={il} chunk_seq_len={seq_len} compute_ms={compute_ms}");
        }

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() && (il % 10 == 0 || il == weights.n_layers - 1) {
            eprintln!("[prefill] Layer {il}/{} done", weights.n_layers);
        }
    }
    // dGPU device gather (plan 10-10 §3.3 step 5): the last two layers' gather rings still
    // pin their tier sources. Releasing only waits the gather events (no device drain, so
    // no `note_device_idle` here — see the end-of-loop comment above).
    if arena_pipeline_on {
        weights.release_prefill_rings();
    }

    if profile_layers {
        let total_us: u64 = per_layer_us.iter().sum();
        eprintln!("[PROFILE_PREFILL_LAYERS] seq_len={seq_len} total={}us ({:.2}s)",
            total_us, total_us as f64 / 1e6);
        for (il, &us) in per_layer_us.iter().enumerate() {
            let layer_kind = match weights.layer_types[il] {
                crate::model::weights::LayerType::Gdn => "GDN",
                crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => "FA ",
            };
            eprintln!("  L{il:02} {layer_kind}  {us:>9} us  ({:.3}s)", us as f64 / 1e6);
        }
        // GDN sub-stage totals across all 30 GDN layers. Isolates whether the
        // per-layer wall time is spent in the kernel forward, the conv-state
        // save kernel, or the two D->H copies into the session cache.
        let n_gdn = weights.layer_types.iter()
            .filter(|t| matches!(**t, crate::model::weights::LayerType::Gdn))
            .count() as u64;
        let mean = |sum: u64| -> f64 {
            if n_gdn == 0 { 0.0 } else { sum as f64 / n_gdn as f64 / 1e3 }
        };
        eprintln!("[PROFILE_GDN_SUBSTAGES] across {n_gdn} GDN layers (sum / mean-per-layer):");
        eprintln!("  gdn_forward              : {:>7.3}s  /  {:.2} ms", t_gdn_fwd as f64 / 1e6, mean(t_gdn_fwd));
        eprintln!("  gdn_save_conv_kernel     : {:>7.3}s  /  {:.2} ms", t_gdn_save_conv_kernel as f64 / 1e6, mean(t_gdn_save_conv_kernel));
        eprintln!("  conv_state_new D->H copy : {:>7.3}s  /  {:.2} ms", t_gdn_conv_d2h as f64 / 1e6, mean(t_gdn_conv_d2h));
        eprintln!("  gdn_state      D->H copy : {:>7.3}s  /  {:.2} ms", t_gdn_state_d2h as f64 / 1e6, mean(t_gdn_state_d2h));
        let sub_total = t_gdn_fwd + t_gdn_save_conv_kernel + t_gdn_conv_d2h + t_gdn_state_d2h;
        eprintln!("  --- GDN sub-stage sum     : {:>7.3}s", sub_total as f64 / 1e6);

        // Fine-grained breakdown inside gdn_forward (14 buckets) if the
        // env LAIATH_PROFILE_GDN_SUBSTEPS=1 is set at the gdn layer level.
        if crate::model::layers::gdn::gdn_profile::enabled() {
            crate::model::layers::gdn::gdn_profile::dump(n_gdn);
            crate::model::layers::gdn::gdn_profile::reset_all();
        }
    }

    if profile_prefill {
        let us = |d: std::time::Duration| (d.as_secs_f64() * 1e6) as u64;
        let total = t_attn_norm + t_gdn + t_gdn_save + t_fa + t_residual + t_ffn_norm + t_moe;
        eprintln!("[PROFILE_PREFILL] seq_len={seq_len} -- phase breakdown (all layers, us):");
        eprintln!("  attn_norm: {}", us(t_attn_norm));
        eprintln!("  gdn:       {} (30 layers)", us(t_gdn));
        eprintln!("  gdn_save:  {}", us(t_gdn_save));
        eprintln!("  fa:        {} (10 layers)", us(t_fa));
        eprintln!("  residual:  {}", us(t_residual));
        eprintln!("  ffn_norm:  {}", us(t_ffn_norm));
        eprintln!("  moe:       {} (40 layers)", us(t_moe));
        eprintln!("  measured_total: {} us", us(total));
    }


    // int4-pure debug: dump pre-final-norm hidden state at the last position.
    // Opt-in via `LAIATH_INT4_DEBUG_LM=1`; prints first 8 values + L2 norm +
    // NaN count. Helps isolate whether the EOS-argmax bug originates upstream
    // (layers or residual) or at the lm_head / final-norm boundary.
    let int4_debug_lm = laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LM").is_ok();
    if int4_debug_lm {
        let mut pre = vec![0.0f32; hidden_size];
        let off = (seq_len - 1) * hidden_size;
        let mut full = vec![0.0f32; seq_len * hidden_size];
        buf.hidden.copy_to_host(&mut full)?;
        pre.copy_from_slice(&full[off..off + hidden_size]);
        let sum_sq: f64 = pre.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let nan_count = pre.iter().filter(|v| v.is_nan()).count();
        eprintln!("[int4-debug] pre-final-norm hidden[last, 0..8] = {:?}",
            &pre[..8.min(hidden_size)]);
        eprintln!("[int4-debug] pre-final-norm L2 norm = {:.6}, nan = {}",
            sum_sq.sqrt(), nan_count);
        // #528 merge debug: dump output_norm weight to check if the global
        // norm tensor itself is corrupt (clean pre-norm hidden + NaN
        // post-norm => the norm weight or the kernel is the culprit).
        let mut onw = vec![0.0f32; hidden_size];
        weights.output_norm.copy_to_host(&mut onw).ok();
        let onw_nan = onw.iter().filter(|v| !v.is_finite()).count();
        let onw_l2: f64 = onw.iter().map(|&v| (v as f64)*(v as f64)).sum::<f64>().sqrt();
        eprintln!("[int4-debug] output_norm weight[0..8]={:?} L2={onw_l2:.4} nonfinite={onw_nan}",
            &onw[..8.min(hidden_size)]);
    }

    // Final norm + LM head
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, 1e-6_f32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Final norm failed")); }
    bf16_act::maybe_roundtrip(&buf.scratch, seq_len * hidden_size);

    // ADR-007 Phase 4 bring-up (T2), stage 7: dump the final-norm output.
    // Mirrors forward_qwen's equivalent dump (same LAIATH_DUMP_INTERMEDIATES
    // guard, requires LAIATH_DUMP_HIDDEN's dir).
    if let (Some(dir), true) = (&dump_dir, laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok()) {
        let mut fn_out = vec![0.0f32; seq_len * hidden_size];
        buf.scratch.copy_to_host(&mut fn_out)?;
        save_npy(&std::path::Path::new(dir).join("final_norm.npy"), &fn_out, &[seq_len, hidden_size]);
    }

    // Extract ALL hidden states AFTER output_norm for MTP prefill [seq_len * hidden_size].
    // vLLM feeds MTP the post-output_norm hidden; pre-norm input produces ~6.5x wrong
    // magnitude (Gemma scaling lost) and breaks MTP predictions.
    let mut all_hidden = vec![0.0f32; seq_len * hidden_size];
    buf.scratch.copy_to_host(&mut all_hidden)?;
    let last_hidden_out = all_hidden[(seq_len - 1) * hidden_size..].to_vec();

    if int4_debug_lm {
        let sum_sq: f64 = last_hidden_out.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let nan_count = last_hidden_out.iter().filter(|v| v.is_nan()).count();
        eprintln!("[int4-debug] post-final-norm hidden[last, 0..8] = {:?}",
            &last_hidden_out[..8.min(hidden_size)]);
        eprintln!("[int4-debug] post-final-norm L2 norm = {:.6}, nan = {}",
            sum_sq.sqrt(), nan_count);
        eprintln!("[int4-debug] output_norm weight[0..8] = query via dump LAIATH_DUMP_PREFILL");
        eprintln!("[int4-debug] weights.output_dtype = {}", weights.output_dtype);
        eprintln!("[int4-debug] weights.output_soa.is_some() = {}", weights.output_soa.is_some());
        eprintln!("[int4-debug] vocab_size = {}, hidden_size = {}",
            weights.vocab_size, hidden_size);
    }

    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated hidden).
    let last_hidden_ptr = match weights.hadamard.as_ref() {
        Some(h) => crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, last_hidden_ptr, 1, hidden_size, None, gpu)?,
        None => last_hidden_ptr,
    };

    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr, buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("LM head failed")); }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    // ADR-007 Phase 4 bring-up (T2), stage 7: dump the last-token logits.
    if let (Some(dir), true) = (&dump_dir, laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").is_ok()) {
        save_npy(&std::path::Path::new(dir).join("logits.npy"), &logits_host, &[weights.vocab_size]);
    }

    if int4_debug_lm {
        eprintln!("[int4-debug] raw logits[0..8] = {:?}",
            &logits_host[..8.min(weights.vocab_size)]);
        // Top-5 indices + values
        let mut ranked: Vec<(usize, f32)> = logits_host
            .iter().enumerate().map(|(i, &v)| (i, v)).collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!("[int4-debug] top-5 logits:");
        for (tok, lg) in ranked.iter().take(5) {
            eprintln!("[int4-debug]   tok={} logit={:.4}", tok, lg);
        }
        // Also log logits at a few fixed small token ids for cross-run
        // comparison (these are typically punctuation / low-frequency — will
        // reveal an additive/rotational bias in the projection).
        eprintln!("[int4-debug] logits[fixed] t0={:.4} t100={:.4} t1000={:.4} t10000={:.4} t100000={:.4}",
            logits_host[0], logits_host[100], logits_host[1000],
            logits_host[10000], logits_host[100000]);
    }

    // Phase B debug3: CPU-reference logit check against the raw GGUF
    // `output.weight` bytes. Enabled by `LAIATH_INT4_DEBUG_LM_CPUREF=1`.
    // If the CPU-ref logit agrees with the GPU logit, the Q4_0 SOA GEMV
    // kernel is correct and the bug is upstream (hidden state corruption).
    // If they disagree, the SOA weight upload is wrong.
    if laiath_diag::diag_env!("LAIATH_INT4_DEBUG_LM_CPUREF").is_ok() {
        let gguf = &weights.gguf;
        if let Some(&idx) = gguf.tensor_map.get("output.weight") {
            let info = &gguf.tensors[idx];
            let dtype = info.dtype;
            if dtype == 2 {
                let ncols = hidden_size;
                let nrows = weights.vocab_size;
                let blocks_per_row = ncols / 32;
                let byte_size = nrows * blocks_per_row * 18;
                let offset = gguf.tensor_data_offset(info);
                use std::io::{Read as _, Seek as _, SeekFrom};
                let mut file = std::fs::File::open(&weights.gguf_path)?;
                file.seek(SeekFrom::Start(offset))?;
                let mut packed = vec![0u8; byte_size];
                file.read_exact(&mut packed)?;
                // Inline fp16→f32 conversion (no half crate dep in laiath-core).
                fn fp16_to_f32(bits: u16) -> f32 {
                    let sign = ((bits >> 15) & 0x1) as u32;
                    let exp  = ((bits >> 10) & 0x1F) as u32;
                    let mant =  (bits & 0x3FF) as u32;
                    let f_bits = if exp == 0 {
                        if mant == 0 { sign << 31 }
                        else {
                            // Subnormal: normalize.
                            let mut e = 1u32;
                            let mut m = mant;
                            while (m & 0x400) == 0 { m <<= 1; e += 1; }
                            let m = m & 0x3FF;
                            (sign << 31) | ((127 - 15 - e + 1) << 23) | (m << 13)
                        }
                    } else if exp == 0x1F {
                        (sign << 31) | (0xFF << 23) | (mant << 13)
                    } else {
                        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
                    };
                    f32::from_bits(f_bits)
                }
                let cpu_logit = |n: usize| -> f64 {
                    let mut acc = 0.0f64;
                    for b in 0..blocks_per_row {
                        let blk_off = (n * blocks_per_row + b) * 18;
                        let sc_bits = u16::from_le_bytes([packed[blk_off], packed[blk_off + 1]]);
                        let scale = fp16_to_f32(sc_bits) as f64;
                        for i in 0..16 {
                            let p = packed[blk_off + 2 + i];
                            let lo = (p & 0x0F) as i32 - 8;
                            let hi = ((p >> 4) & 0x0F) as i32 - 8;
                            acc += (lo as f64) * scale * last_hidden_out[b * 32 + i] as f64;
                            acc += (hi as f64) * scale * last_hidden_out[b * 32 + 16 + i] as f64;
                        }
                    }
                    acc
                };
                // Check the reported top-5 IDs from the GPU result.
                let mut ranked: Vec<(usize, f32)> = logits_host
                    .iter().enumerate().map(|(i, &v)| (i, v)).collect();
                ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                eprintln!("[int4-debug-cpuref] comparing top-5 GPU logits to CPU ref:");
                for &(tok, gpu_logit) in ranked.iter().take(5) {
                    let cpu = cpu_logit(tok);
                    eprintln!("[int4-debug-cpuref]   tok={tok:<8} GPU={gpu_logit:+.4} CPU={cpu:+.4} diff={:+.4e}",
                        gpu_logit as f64 - cpu);
                }
                // Also check a handful of "expected" content tokens.
                for &tok in &[15u32, 22, 1121, 2828, 3838, 10704, 38178] {
                    let cpu = cpu_logit(tok as usize);
                    eprintln!("[int4-debug-cpuref]   tok={tok:<8} GPU={:+.4} CPU={:+.4} diff={:+.4e}",
                        logits_host[tok as usize], cpu, logits_host[tok as usize] as f64 - cpu);
                }
            } else {
                eprintln!("[int4-debug-cpuref] output.weight dtype={dtype} not Q4_0; skipping");
            }
        }
    }

    session.pos = seq_len;
    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[prefill] Done. session.pos={}", session.pos);
    }

    crate::model::session_cache::spare_scratch_offer(crate::model::session_cache::SpareFlavor::Cold, buf, scratch_m, 0);
    Ok(ForwardResult { logits: logits_host, all_logits: None, hidden_state: Some(last_hidden_out), all_hidden_states: Some(all_hidden), next_token: None, logprobs: None })
}

/// Phase 2.1-b — suffix prefill.
///
/// Processes `new_len = input_ids.len()` tokens starting at position
/// `start_pos`. The prior context (positions 0..start_pos) must already
/// be populated: FA K/V blocks must be bound in
/// `gpu_cache.fa_block_tables` and populated in `fa_backing.k/v[rank]`
/// (either from a cold prefill that wrote them, or from
/// `GpuSessionCache::from_radix_hit` that installed shared blocks from
/// a radix entry). GDN state must be in `gpu_cache.gdn_states[gdn_idx]`
/// (from radix `fork_from`, or from an earlier turn whose state was
/// kept resident).
///
/// Signature mirrors `prefill_with_cache` + a `start_pos` parameter.
/// `session.pos` must equal `start_pos` at entry (caller sets it),
/// and will be advanced to `start_pos + new_len` on success.
///
/// # Panics
/// - `input_ids` empty
/// - `session.pos != start_pos`
/// - `start_pos + new_len > session.max_context`
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn prefill_from_pos_qwen(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    pending_vits: Vec<super::mrope::PendingVitSplice>,
    // Phase B (chunk-straddling image splice) — write-back out-param;
    // see `prefill_with_cache_qwen`'s matching parameter for the full
    // rationale.
    computed_embeddings: &mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
) -> Result<ForwardResult, anyhow::Error> {
    // Per-arch chunked-prefill dispatch (mirrors `prefill` /
    // `prefill_with_cache`). Gemma 4 has its own paged-prefill body
    // because the FA + SWA hybrid layer types and per-layer head
    // shapes don't fit the Qwen-tuned function below.
    if crate::model::arch_dispatch::is_gemma4(weights) {
        // See the matching guard + rationale in `prefill_with_cache_qwen`
        // above (upgraded from `debug_assert!` to a real rejection since
        // the admission-time gate in `state.rs` doesn't check model family).
        if !pending_vits.is_empty() {
            anyhow::bail!("Gemma 4 prefill does not support pending_vits (images)");
        }
        return crate::model::forward_gemma4::prefill_from_pos_gemma4(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }
    if crate::model::arch_dispatch::is_qwen4exp(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("qwen4exp prefill does not support pending_vits (images)");
        }
        return crate::model::forward::qwen4exp_prefill::prefill_qwen4exp(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }
    if crate::model::arch_dispatch::is_qwen4moe(weights) {
        if !pending_vits.is_empty() || session.mrope_positions.is_some() {
            return crate::model::forward::qwen4moe_prefill::prefill_qwen4moe_vit(
                weights, input_ids, session, gpu, gpu_cache, start_pos, &pending_vits, computed_embeddings,
            );
        }
        if start_pos == 0 {
            session.mrope_position_delta = 0;
        }
        return crate::model::forward::qwen4moe_prefill::prefill_qwen4moe(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }
    if crate::model::arch_dispatch::is_inkling2_loop(weights) {
        if !pending_vits.is_empty() {
            return crate::model::arch::inkling2_loop::prefill::prefill_from_pos_inkling2_vit(
                weights, input_ids, session, gpu, gpu_cache, start_pos, &pending_vits, computed_embeddings,
            );
        }
        return crate::model::arch::inkling2_loop::prefill::prefill_from_pos_inkling2(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }
    if crate::model::arch_dispatch::is_llama(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("llama prefill does not support pending_vits (images)");
        }
        return super::super::llama::prefill_from_pos_llama(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }
    if crate::model::arch_dispatch::is_muse_glimmer(weights) {
        if !pending_vits.is_empty() {
            anyhow::bail!("muse-glimmer prefill does not support pending_vits (images)");
        }
        return super::super::muse_glimmer::prefill_from_pos_muse_glimmer(
            weights, input_ids, session, gpu, gpu_cache, start_pos,
        );
    }

    crate::model::expert_prefetch::mc5_prefetch_with(|rt| rt.reset_row());

    use laiath_kernels::elementwise_q4_0 as elementwise;

    // Bidirectional-prompt models (`attention.causal=false`): every prompt token must see the
    // whole prompt, so only a cold whole-prompt call over the plain bf16 paged KV is valid.
    // The compressed-KV (TQ/OSCAR) and flat-cache branches below are causal-only.
    if weights.config.prompt_bidirectional {
        if start_pos != 0 {
            anyhow::bail!(
                "bidirectional prompt attention needs a whole-prompt prefill from position 0 \
                 (got start_pos={start_pos}); chunked / prefix-reused prefill is unsupported for this model");
        }
        if let Some(gc) = gpu_cache.as_ref() {
            if gc.kv_format.is_turboquant() || gc.fa_backing_oscar.is_some() || gc.fa_backing.is_none() {
                anyhow::bail!(
                    "bidirectional prompt attention is only supported on the plain bf16 paged KV cache \
                     (no TurboQuant / OSCAR / flat cache)");
            }
        }
    }

    let new_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let n = new_len * hidden_size;
    let total_seq_k = start_pos + new_len;

    // G2 (perf-visibility #606): ForwardType tag for the chunked-prefill forward
    // (chunks 2..N of a cold prefill, AND the radix-hit suffix replay). m=new_len.
    let _fwd = laiath_kernels::trace::FwdScope::new(&format!("chunk_prefill_fwd|b=1|m={new_len}"));
    laiath_kernels::gpu::fwd_marker(laiath_kernels::gpu::FwdMarker::ChunkPrefill);

    assert!(new_len > 0, "prefill_from_pos: input_ids must not be empty");
    assert!(
        session.pos == start_pos,
        "prefill_from_pos: session.pos {} != start_pos {}", session.pos, start_pos
    );
    assert!(
        total_seq_k <= session.max_context,
        "prefill_from_pos: context overflow {} + {} > {}",
        start_pos, new_len, session.max_context
    );
    // A radix-hit replay starts here at snap_pos and never runs chunk 1,
    // where the M-RoPE decode delta is set (V08, see `resume_mrope_delta`).
    session.mrope_position_delta =
        super::mrope::resume_mrope_delta(session.mrope_position_delta, session.mrope_positions.as_ref());

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!(
            "[prefill_from_pos] start_pos={start_pos} new_len={new_len} total_seq_k={total_seq_k}"
        );
    }

    // R97: reuse persistent ScratchBuffers from gpu_cache when available
    // (chunked prefill: 32× chunks reuse the same buffers, saving ~50
    // GPU buffer allocs per chunk). When the cached scratch is too small
    // (or absent), allocate a new one sized for new_len; will be cached
    // back at the end if gpu_cache is present.
    // Issue 312 WP-MEM1: drop the decode-time SSD pool extension before scratch is allocated.
    weights.smoe_pool_decode_ext_shrink(gpu);
    let cached_ok = gpu_cache.as_ref().map(|gc|
        gc.chunked_scratch.is_some() && gc.chunked_scratch_seq_len >= new_len
    ).unwrap_or(false);
    // P3 (MTP-scratch unified arena): `gc.mtp_bp_reserve_cap` (positions) is
    // 0 unless a live MTP session is attached to THIS session (see its doc
    // comment in `session_cache.rs`) — convert to the actual byte reserve
    // via `mtp_bp_layout` so `alloc_soa_opt`'s arena f32-region floor is
    // wide enough for MTP's own bp_* scratch to borrow_bytes from it at its
    // full requested cap (no more donor_cap-style clamping).
    let mtp_bp_reserve = gpu_cache.as_ref()
        .map(|gc| gc.mtp_bp_reserve_cap)
        .filter(|&cap| cap > 0)
        .map(|cap| crate::model::scratch::mtp_bp_layout_for_weights(weights, cap).bytes)
        .unwrap_or(0);
    // FADONOR (FA-co-pinned donor bf16-width shrink) is correct ONLY on this
    // resident-gpu_cache chunked path: it runs the BF16 FA path
    // (fa_forward_kv_only's bf16 Q-side + the bf16io SDP + bf16 gate/o_proj)
    // that writes fa_q_gate/fa_q/fa_gate/fa_out at bf16 width into the shrunk
    // donors. The other prefill entry points run the canonical f32
    // `fa_forward`, which writes those buffers at FULL f32 width and would
    // overflow the bf16-shrunk donors (norm_buf → hidden) → garbage. A small
    // final chunk here (new_len<=64) takes the f32 kv-only fallback but writes
    // <= 64*qg_dim*4 bytes << the chunk=4096-sized donor, so it still fits.
    let spare = if cached_ok {
        None
    } else {
        // dGPU 3-tier: the previous request's released scratch (see `spare_scratch_offer`).
        let mtp_cap = gpu_cache.as_ref().map_or(0, |gc| gc.mtp_bp_reserve_cap);
        crate::model::session_cache::spare_scratch_take(
            crate::model::session_cache::SpareFlavor::Chunked,
            |cap, mcap| cap >= new_len && mcap >= mtp_cap,
        )
    };
    let mut buf = if cached_ok {
        gpu_cache.as_mut().unwrap().chunked_scratch.take().unwrap()
    } else if let Some((b, cap)) = spare {
        if let Some(gc) = gpu_cache.as_mut() {
            gc.chunked_scratch_seq_len = cap.max(gc.chunked_scratch_seq_len);
        }
        b
    } else {
        // Bucketed to `prefill_dense_m_bucket(new_len)` — see the matching
        // comment in `forward_qwen` above; the dense-MLP GEMM dispatch
        // reads/writes at that bucketed M.
        ScratchBuffers::alloc_soa_opt(gpu, prefill_dense_m_bucket(new_len), 1, weights, /*allow_fadonor=*/ true, mtp_bp_reserve)?
    };

    // R97g: per-chunk profile
    let profile_chunk = laiath_diag::diag_env!("LAIATH_PROFILE_CHUNK").is_ok();
    let chunk_t0 = if profile_chunk {
        gpu.sync(); Some(std::time::Instant::now())
    } else { None };
    let t_attn_norm = std::time::Duration::ZERO;
    let t_gdn = std::time::Duration::ZERO;
    let t_fa = std::time::Duration::ZERO;
    let t_residual = std::time::Duration::ZERO;
    let t_ffn_norm = std::time::Duration::ZERO;
    let mut t_moe = std::time::Duration::ZERO;

    // Position IDs for the new tokens: [start_pos .. start_pos+new_len].
    // RoPE inside fa_forward_kv_only reads these — that's the one and
    // only place the absolute position leaks into the FA kernels.
    //
    // M-RoPE (Phase B, chunk-straddling image splice): the request's FULL
    // 3-axis position table was precomputed ONCE at admission
    // (`laiath-engine::state.rs`, over the fully expanded prompt) and
    // stashed on `session.mrope_positions`. When present, slice out just
    // this chunk's `[start_pos, start_pos+new_len)` range per axis instead
    // of recomputing from a partial (single-chunk) view of the prompt —
    // this is what makes it safe for an image's splice span to straddle a
    // prefill-chunk boundary (a per-chunk recompute could not, since a
    // straddling image's grid_thw entry may not even be visible in this
    // chunk's `input_ids`). `None` (text-only requests, or a session
    // predating this feature) falls back to the flat
    // `start_pos..total_seq_k` range on all 3 axes — bit-identical to the
    // pre-M-RoPE upload. `buf.positions` is row-major by axis (3*new_len
    // i32s); RoPE kernels read all 3 axes via `mrope_axis_of_slot`.
    let pos_ids: Vec<i32> = if let Some(positions) = session.mrope_positions.as_ref() {
        let axis_slice = |axis: &[i32]| axis[start_pos..total_seq_k].to_vec();
        [
            axis_slice(&positions[0]),
            axis_slice(&positions[1]),
            axis_slice(&positions[2]),
        ].concat()
    } else {
        let flat_pos: Vec<i32> = (start_pos as i32..total_seq_k as i32).collect();
        [flat_pos.clone(), flat_pos.clone(), flat_pos].concat()
    };
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup — dtype-aware. R97d: use weights.token_embd_cpu
    // cached blob (loaded once at model load) instead of re-reading the
    // full ~430MB tensor from disk every chunk. Was reading 14GB+ of
    // disk traffic on a 32-chunk 16K prefill before this fix.
    let mut hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), n);

    // Phase A (multi-image support) / Phase 5d (image-support epic) — ViT
    // forward + embedding splice. Mirrors `prefill_with_cache_qwen`'s splice
    // loop (see that function for the detailed comment); duplicated here
    // because this is a structurally separate cold chunk-1 entry point (the
    // non-paged `will_chunk` fallback), not a shared helper, to keep this
    // change purely additive.
    let mut vit_memo: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    for img in pending_vits.iter() {
        // Mirrors `prefill_with_cache_qwen`'s vit-splice block above — see
        // that function for the detailed rationale. Cache HIT skips
        // `vit_forward_one_image` entirely; cache MISS runs it.
        let vit_out = if let Some(cached) = img.cached_embedding.as_ref() {
            cached.clone()
        } else if let Some((_, m)) = vit_memo.iter().find(|(i, _)| *i == img.image_index) {
            m.clone()
        } else {
            let out = std::sync::Arc::new(crate::model::vit_forward::vit_forward_one_image(
                img.vit_weights,
                gpu,
                &crate::model::vit_forward::VitImageInput {
                    pixel_values: img.pixel_values,
                    grid_thw: img.image_grid_thw,
                },
            )?);
            computed_embeddings.push((img.image_index, out.clone()));
            vit_memo.push((img.image_index, out.clone()));
            out
        };
        anyhow::ensure!(
            img.vit_weights.config.out_hidden_size == hidden_size,
            "prefill_from_pos_qwen: ViT output hidden size {} != model hidden_size {hidden_size}",
            img.vit_weights.config.out_hidden_size,
        );
        anyhow::ensure!(
            vit_out.len() == img.full_splice_len * hidden_size,
            "prefill_from_pos_qwen: ViT output rows {} != full_splice_len {}",
            vit_out.len() / hidden_size, img.full_splice_len,
        );
        anyhow::ensure!(
            img.splice_start + img.splice_len <= new_len,
            "prefill_from_pos_qwen: splice range [{}, {}) out of bounds for new_len {new_len}",
            img.splice_start, img.splice_start + img.splice_len,
        );
        let src = &vit_out[img.embedding_row_offset * hidden_size
            ..(img.embedding_row_offset + img.splice_len) * hidden_size];
        let dst_off = img.splice_start * hidden_size;
        hidden_host[dst_off..dst_off + src.len()].copy_from_slice(src);
        if splice_rows_trace_on() {
            trace_splice_rows(
                img, src, hidden_size, start_pos + img.splice_start,
                &pos_ids[..new_len], &pos_ids[new_len..2 * new_len], &pos_ids[2 * new_len..3 * new_len],
            );
        }
    }

    buf.hidden.copy_from_host(&hidden_host)?;
    bf16_act::maybe_roundtrip(&buf.hidden, n);

    let eps = 1e-6_f32;

    // Stage 3 (LAIATH_BF16_NORM_DIRECT): fuse the per-layer attn_norm /
    // post_attention_norm RMSNorm directly into the bf16 shadow, dropping
    // the redundant f32-write + maybe_roundtrip + sync_to_bf16 cast.
    //
    // DEFAULT FLIPPED TO OFF (2026-06-08): this optimization is BROKEN at
    // MULTI-CHUNK prefill (>4096 tokens / chunks 2+). It writes ONLY the
    // bf16 shadow (scratch_bf16/scratch2_bf16) and leaves the f32
    // scratch/scratch2 STALE — but a downstream consumer in prefill_from_pos
    // (or the MTP bp_* / radix-snapshot path) still reads the f32 buffer
    // across chunk boundaries, getting stale data → multi-chunk early-EOS.
    // Bisected definitively vs origin/main (47d1bf8a): perf-sweep 16K
    // completion 1025→111, accept 0.84→0.57 when this was default-ON
    // (commit 0e7b7fed Stage 3); =0 restores completion 1027 / accept 0.87.
    // Single-chunk (≤4096) is unaffected. The commit's "f32 scratch dead
    // after sync_to_bf16" premise holds within a chunk but NOT across the
    // multi-chunk loop. Opt back IN with =1 only for single-chunk workloads.
    let bf16_norm_direct =
        std::env::var("LAIATH_BF16_NORM_DIRECT").ok().as_deref() == Some("1");

    // bf16 main4 residual carrier (LAIATH_GDN_PREFILL_BF16_RESIDUAL=1,
    // default OFF, AND-ed with the main LAIATH_GDN_PREFILL_BF16 gate).
    // When ON, the per-layer residual accumulator is the bf16 hidden shadow
    // (buf.hidden_bf16) rather than the f32 buf.hidden: GDN attn-residual +
    // post_attention_norm fuse via laiath_fused_add_rms_norm_bf16 reading
    // attn_out_bf16 DIRECTLY (so the GDN o_proj's per-layer bf16→f32
    // sync_from_bf16 — the prefill-TTFT regression — is dropped, see
    // gdn.rs). The f32 buf.hidden is kept in lockstep at every layer
    // boundary (bf16_to_f32 / f32_to_bf16) so the FA layers + the next
    // layer's attn_norm (which read f32 hidden) stay coherent. Sub-step A:
    // GDN-only carrier; FA + FFN residuals remain f32 with a carrier
    // resync. Requires the bf16 main4 shadows to be allocated.
    let bf16_residual = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
        && std::env::var("LAIATH_GDN_PREFILL_BF16_RESIDUAL").ok().as_deref() != Some("0")
        && buf.hidden_bf16.is_some()
        && buf.attn_out_bf16.is_some()
        && buf.scratch2_bf16.is_some();
    if bf16_residual {
        // Seed the bf16 carrier from the f32 embedding ONCE per chunk.
        bf16_act::f32_to_bf16(&buf.hidden, buf.hidden_bf16.as_ref().unwrap(), n);
    }

    // Stage A: bf16 GDN state carrier. When the bf16 prefill path is gated ON
    // and a resident gpu_cache holds the per-session bf16 GDN state mirrors
    // (gc.gdn_states_bf16 / gdn_conv_states_bf16), carry the recurrent +
    // conv state in BF16 across the chunk loop — swap the bf16 mirror into
    // buf.gdn_state_bf16 / conv_state_gpu_bf16 (the GDN bf16 kernel's live
    // buffers) instead of round-tripping f32↔bf16 every layer×chunk. The f32
    // gc.gdn_states is resynced (bf16→f32) once per layer below for radix
    // snapshot validity. Matches the helper's `state_carrier_is_bf16` gate
    // (gdn.rs). Opt out: LAIATH_GDN_BF16_STATE=0.
    // NOTE: default OFF — the bf16 state carrier (Stage A) was measured to
    // (a) NOT reduce TTFT (the residual +3s is not the GDN-state round-trips,
    // which are tiny: 524288 elems) and (b) risk conv-state continuity across
    // chunks. Kept behind an explicit opt-in until the conv-carry semantics
    // are reconciled. The default keeps the f32 state carrier + per-call
    // round-trips (correct, coherent).
    let gdn_bf16_state = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
        && std::env::var("LAIATH_GDN_BF16_STATE").ok().as_deref() == Some("1");

    // Task smoe-pruned-v2-wl14-gaps Step 1 (Lever B — real overlap). See the
    // cold-prefill loop above for the full rationale; mirrored here.
    let arena_pipeline_on = crate::model::prefill_soa_arena::prefill_arena_enabled();
    let mut prepared_next: Option<(usize, PrefillLayer)> = None;
    for il in 0..weights.n_layers {
        let _s_layer = super::debug::layer_span(weights, il, "prefill");
        // See the cold-prefill loop above: only needed under SSD MoE offload.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let owned_layer;
        // WL-02 radix+SSD fix: mirror cold prefill's SSD gate (line ~464).
        // When MoE SSD-offload is ON, resident layers have empty AOS + null SOA
        // (skip_routed_experts at load time). Must route through load_layer so
        // convert_layer_soa populates Q4_K/Q5_K SOA from the prefill pool.
        let layer: &LayerWeights = if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else if arena_pipeline_on && weights.prefill_pipeline_fast_path_eligible(il, new_len) {
            // Fast path via the reusable pipeline — see the cold-prefill
            // loop's matching arm for the full rationale (no per-layer
            // DeviceArena churn here, so no reclaim-drain sync needed).
            owned_layer = match prepared_next.take() {
                Some((pl, prepped)) if pl == il => prepped,
                _ => weights.prepare_prefill_layer_pipelined(il, gpu)?,
            };
            // dGPU device gather: stage layer il+1 one layer ahead (see the cold-prefill loop).
            weights.stage_prefill_layer_pipelined(il + 1, gpu, new_len)?;
            &owned_layer
        } else {
            owned_layer = weights.load_layer_prefill(il, gpu, new_len)?;
            &owned_layer
        };
        // [prefill-pool] compute_ms: see cold-prefill loop above for rationale.
        let t_compute_start = std::time::Instant::now();

        // --- attn_norm (new tokens only) ---
        // Sub-step C (bf16_residual): for il>0 the attn_norm output already
        // lives in scratch_bf16 — it was produced by the PRIOR layer's
        // FFN-residual→next-attn-norm fused kernel (laiath_fused_f32_add_
        // rms_norm_bf16 below), normed by THIS layer's attn_norm weight. So
        // skip the redundant top-of-layer norm. L0 still runs it explicitly
        // (no prior layer; reads the f32 embedding hidden).
        let skip_attn_norm = bf16_residual && il > 0;
        if skip_attn_norm {
            // scratch_bf16 already holds this layer's normed attn input
            // (produced by the prior layer's fused FFN-residual+next-attn-norm,
            // line ~7319). Mirror it down to f32 scratch so the FA layers'
            // f32-in projection fallback (m<=64 partial final chunk, where
            // fa_bf16_prefill is gated OFF and quant_matvec reads `normed_ptr`
            // = buf.scratch) reads the CURRENT chunk's attn input rather than a
            // stale prior-chunk value. The m>64 bf16-in path ignores f32
            // scratch, so this only matters for the small-tail chunk — but the
            // cast is cheap (new_len*hidden) and keeps both shadows coherent.
            bf16_act::sync_from_bf16(
                &buf.scratch_bf16, &buf.scratch, new_len * hidden_size);
        } else if bf16_norm_direct && bf16_act::is_enabled() && buf.scratch_bf16.is_some() {
            // Stage 3: RMSNorm writes the bf16 shadow directly — skips the
            // f32 scratch write, maybe_roundtrip, and sync_to_bf16 cast.
            // (elementwise here aliases elementwise_q4_0, which lacks the
            // bf16_out sibling — use the fully-qualified elementwise path.)
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_esimd_rms_norm_bf16_out(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(),
                    buf.scratch_bf16.as_ref().unwrap().as_mut_ptr(),
                    new_len as i32, hidden_size as i32, eps,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: RMSNorm(bf16_out) failed at layer {il}")); }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                    new_len as i32, hidden_size as i32, eps,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: RMSNorm failed at layer {il}")); }
            bf16_act::maybe_roundtrip(&buf.scratch, new_len * hidden_size);
            // P2.1-b-tail fix: sync the post-RMSNorm scratch into the bf16
            // shadow so fa_forward_kv_only's bf16-in projections read real
            // hidden values, not zeros. Without this, L3+ (FA) reads
            // scratch_bf16 which was never populated by prefill_from_pos's
            // RMSNorm and produces all-zero K/V writes to the paged pool
            // (confirmed via paged_K_firstnew trace = 0 before this fix).
            bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, new_len * hidden_size);
        }

        // Whether the FA o_proj left attn_out_bf16 authoritative (m>64
        // bf16-out path or the m<=64 Tier-A bf16io path) vs only f32
        // attn_out (m<=64 Tier-0 f32-out path). Drives the residual fused
        // add's bf16-vs-f32 addend choice under the carrier. GDN layers
        // always produce attn_out_bf16 (set true in their arm).
        let mut fa_attn_out_is_bf16 = false;

        match layer.layer_type {
            crate::model::weights::LayerType::Gdn => {
                // GDN is stateful — load recurrent state from gpu_cache
                // (preferred) or from `session.gdn_state()` (fallback).
                let gdn_idx_opt = gpu_cache.as_ref().map(|gc| gc.sub_idx(il));
                if let (Some(ref mut gc), Some(gdn_idx)) = (gpu_cache.as_mut(), gdn_idx_opt) {
                    // CB Phase 3 lazy back-sync: if a prior batched-N
                    // decode left the bf16 shadow dirty, flush to f32
                    // before swapping into the kernel's state buffer.
                    gc.flush_gdn_f32_shadow();
                    std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                    std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                    // Stage A: swap the per-session BF16 state mirror into the
                    // GDN kernel's live bf16 buffers so the bf16 recurrence
                    // reads/writes the carrier IN PLACE with NO per-layer
                    // f32↔bf16 round-trip. This is a pointer swap (both
                    // DeviceBuffer<u16>), zero conversions. The bf16 mirror is
                    // the authoritative cross-chunk carrier here; gc.gdn_states
                    // (f32) is resynced (bf16→f32) once per layer at swap-back
                    // for radix-snapshot validity. flush_gdn_f32_shadow() above
                    // already reconciled any prior decode dirtiness into f32,
                    // and the swap-back's f32→bf16 (existing mirror, line ~6040)
                    // kept gc.gdn_states_bf16 current with gc.gdn_states on the
                    // previous chunk — so the bf16 mirror entering here equals
                    // the f32 truth (bf16-rounded), the correct carrier start.
                    if gdn_bf16_state && !gc.gdn_states_bf16.is_empty() {
                        // FIRST chunk (start_pos==0): the per-session bf16 state
                        // mirror is uninitialized — seed it from the f32 truth
                        // (which IS zero/valid at session start) ONCE. Subsequent
                        // chunks carry the advanced bf16 state directly (the
                        // swap-back below keeps the mirror current), so this
                        // f32→bf16 seed runs only on chunk 1.
                        if start_pos == 0 {
                            let n_state = session.gdn_state(il).len() as i32;
                            let n_conv = session.gdn_conv_state(il).len() as i32;
                            unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_states[gdn_idx].as_ptr(),
                                    gc.gdn_states_bf16[gdn_idx].as_mut_ptr(), n_state);
                                laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                    gc.gdn_conv_states[gdn_idx].as_ptr(),
                                    gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(), n_conv);
                            }
                        }
                        std::mem::swap(
                            buf.gdn_state_bf16.as_mut().unwrap(),
                            &mut gc.gdn_states_bf16[gdn_idx]);
                        std::mem::swap(
                            buf.conv_state_gpu_bf16.as_mut().unwrap(),
                            &mut gc.gdn_conv_states_bf16[gdn_idx]);
                    }
                } else {
                    buf.gdn_state.copy_from_host(session.gdn_state(il))?;
                }

                // Trace state entering GDN kernel (hit path: expect fork values).
                if il < 3 {
                    trace_state_f32(gpu, &buf.gdn_state, 32, il, "GDN_IN_state");
                    trace_state_f32(gpu, &buf.conv_state_gpu, 32, il, "GDN_IN_conv");
                }

                // Batched GDN forward with resident state (seq_len = new_len,
                // start_pos > 0). Internally this advances the recurrent
                // state by new_len steps; conv1d carries its prior 3-token
                // tail through `conv_state_gpu`. use_conv_history=true
                // makes conv1d read the entry's kernel_size-1 history taps
                // from buf.conv_state_gpu instead of left-zero-padding.
                crate::model::layers::gdn::gdn_forward(
                    layer.gdn.as_ref().unwrap(), weights, &mut buf, new_len, gpu, il,
                    None, true, start_pos > 0, /* use_conv_history: only when
                    continuing from a prior chunk; at start_pos=0 there is no
                    prior conv history — use zero-pad (same as prefill_with_cache) */
                    // bf16 residual carrier: skip the GDN o_proj bf16→f32
                    // attn_out sync (the +3s TTFT lever); the fused bf16
                    // residual add below reads attn_out_bf16 directly.
                    bf16_residual,
                    // scratch_bf16_live=true: both branches above (bf16-out
                    // RMSNorm and the f32 RMSNorm + sync_to_bf16 at :1813)
                    // populate buf.scratch_bf16 before this match arm.
                    /*scratch_bf16_live=*/ true,
                )?;
                bf16_act::maybe_roundtrip(&buf.attn_out, new_len * hidden_size);

                // Layer trace: dump attn_out's last token hash + first 4 f32.
                trace_layer_attn_out(gpu, &buf.attn_out, new_len, hidden_size, il, "GDN_hit");

                // Swap state back.
                if let (Some(ref mut gc), Some(gdn_idx)) = (gpu_cache.as_mut(), gdn_idx_opt) {
                    std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
                    std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
                    if gdn_bf16_state && !gc.gdn_states_bf16.is_empty() {
                        // Stage A bf16-carrier: swap the advanced bf16 state
                        // back into the per-session mirror (pointer swap, the
                        // authoritative carrier), then sync bf16→f32 into
                        // gc.gdn_states ONCE so radix snapshots (which capture
                        // the f32 state) stay valid. This is 1 conversion/layer
                        // (bf16→f32) vs the prior 2 per-layer round-trips inside
                        // the kernel — and the conv-state f32↔bf16 round-trips
                        // are eliminated entirely (kernel reads/writes the bf16
                        // conv carrier in place).
                        std::mem::swap(
                            buf.gdn_state_bf16.as_mut().unwrap(),
                            &mut gc.gdn_states_bf16[gdn_idx]);
                        std::mem::swap(
                            buf.conv_state_gpu_bf16.as_mut().unwrap(),
                            &mut gc.gdn_conv_states_bf16[gdn_idx]);
                        let n_state = session.gdn_state(il).len() as i32;
                        let n_conv = session.gdn_conv_state(il).len() as i32;
                        unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                                gc.gdn_states_bf16[gdn_idx].as_ptr(),
                                gc.gdn_states[gdn_idx].as_mut_ptr(), n_state);
                            laiath_kernels::elementwise_q4_0::laiath_esimd_bf16_to_f32_copy(
                                gc.gdn_conv_states_bf16[gdn_idx].as_ptr(),
                                gc.gdn_conv_states[gdn_idx].as_mut_ptr(), n_conv);
                        }
                    } else if !gc.gdn_states_bf16.is_empty() {
                        // f32-carrier path: mirror f32 → bf16 (decode consumer).
                        let n_state = session.gdn_state(il).len() as i32;
                        let n_conv = session.gdn_conv_state(il).len() as i32;
                        unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_states[gdn_idx].as_ptr(),
                                gc.gdn_states_bf16[gdn_idx].as_mut_ptr(), n_state);
                            laiath_kernels::elementwise_q4_0::laiath_esimd_f32_to_bf16_copy(
                                gc.gdn_conv_states[gdn_idx].as_ptr(),
                                gc.gdn_conv_states_bf16[gdn_idx].as_mut_ptr(), n_conv);
                        }
                    }
                    // f32 and bf16 shadows are now in sync at this layer;
                    // reset the dirty flag once the last GDN layer in the
                    // chunk completes. Conservative: reset every layer.
                    gc.gdn_f32_shadow_dirty = false;
                    gc.gdn_conv_f32_lags = false;
                } else {
                    buf.gdn_state.copy_to_host(session.gdn_state_mut(il))?;
                }

                // Save conv1d tail for subsequent decode — only when running
                // without a resident gpu_cache.
                if gpu_cache.is_none() {
                    let gdn_cfg = weights.config.gdn();
                    let qkv_dim = gdn_cfg.qkv_dim();
                    let conv_pad = gdn_cfg.conv_kernel - 1;
                    // The fused f32 prep kernel already wrote conv_state_new
                    // (qkv_conv not filled): skip the save from qkv_conv.
                    let rc = if super::phase_state::gdn_prep_fused_saved_conv() { 0 } else { unsafe {
                        laiath_kernels::elementwise::laiath_gdn_save_conv_state(
                            buf.qkv_conv.as_ptr(),
                            buf.conv_state_new.as_mut_ptr(),
                            qkv_dim as i32, new_len as i32, conv_pad as i32,
                        )
                    } };
                    if rc != 0 {
                        return Err(anyhow::anyhow!(
                            "prefill_from_pos: gdn_save_conv_state failed at layer {il}"
                        ));
                    }
                    let state = session.gdn_conv_state_mut(il);
                    debug_assert_eq!(state.len(), qkv_dim * conv_pad);
                    buf.conv_state_new.copy_to_host(&mut state[..qkv_dim * conv_pad])?;
                }
            }
            crate::model::weights::LayerType::FullAttention | LayerType::SlidingWindow => {
                // Compute Q/K/V/gate for the new tokens only. fa_forward_kv_only
                // applies attn_q_norm + attn_k_norm + RoPE using `buf.positions`
                // — which we uploaded as [start_pos..total_seq_k]. So Q/K for
                // the new tokens carry the correct absolute-position phase.
                crate::model::layers::attention::fa_forward_kv_only_qwen(
                    layer.fa.as_ref().unwrap(), weights, &mut buf, new_len, gpu,
                )?;

                // Sub-stage NaN-bisect dumps (debug-only). Gated by a NEW env
                // var, independent of LAIATH_DUMP_HIDDEN. Only runs for FA
                // layers (this match arm). Encodes start_pos + il in filenames.
                let substage_dir = laiath_diag::diag_env!("LAIATH_DUMP_SUBSTAGE").ok();
                let dump_f32 = |tag: &str, b: &DeviceBuffer<f32>, rows: usize, cols: usize| {
                    if let Some(ref dir) = substage_dir {
                        std::fs::create_dir_all(dir).ok();
                        let mut h = vec![0.0f32; rows * cols];
                        b.copy_to_host(&mut h).ok();
                        save_npy(&std::path::Path::new(dir)
                            .join(format!("sub_start{start_pos:06}_l{il:02}_{tag}.npy")), &h, &[rows, cols]);
                    }
                };
                dump_f32("fa_q_proj", &buf.fa_q, new_len, weights.n_heads * weights.head_dim);
                dump_f32("fa_k_proj", &buf.fa_k, new_len, weights.n_kv_heads * weights.head_dim);
                dump_f32("fa_v_proj", &buf.fa_v, new_len, weights.n_kv_heads * weights.head_dim);

                let kv_stride = weights.n_kv_heads * weights.head_dim;
                let n_heads = weights.n_heads;
                let n_kv = weights.n_kv_heads;
                let head_dim = weights.head_dim;
                let scale = 1.0 / (head_dim as f32).sqrt();
                bf16_act::maybe_roundtrip(&buf.fa_k, new_len * kv_stride);
                bf16_act::maybe_roundtrip(&buf.fa_v, new_len * kv_stride);
                {
                    // DropKV oracle dump (later chunk): K/V full chunk, Q tail (SDP input).
                    let c = crate::model::layers::attention::fa_dump_cfg();
                    if c.k_or_v() {
                        crate::model::layers::attention::dump_fa_kv(gpu, weights, &buf, il, start_pos, new_len);
                    }
                    if c.q_on() {
                        let q_bf16 = crate::model::layers::attention::FA_Q_BF16.with(|c| c.get());
                        crate::model::layers::attention::dump_fa_tail(gpu, weights, &buf, il, start_pos, new_len, "q", q_bf16);
                    }
                }

                // ----- KV write + attention (paged) -----
                if let Some(gc) = gpu_cache.as_mut() {
                    let (_, fa_rank) = gc.layer_map[il];
                    let fa_rank_i32 = fa_rank as i32;
                    let page_size_i32 = gc.page_size as i32;
                    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

                    let bt_dev = gc.fa_block_tables_dev.as_ref()
                        .expect("paged prefill_from_pos: fa_block_tables_dev populated")[fa_rank]
                        .as_ptr();
                    // True PHYSICAL pool block count (2026-07 OOB-read fix) —
                    // distinct from `blocks_per_session` (the per-session LOGICAL
                    // block-table bound). The paged attention kernel's 2D-surface
                    // height must be bounded by the actual shared-pool slab size,
                    // not a session's own logical block-table length, else a
                    // physical block id handed out under cross-session pool
                    // pressure (>= blocks_per_session) causes an OOB K/V read.
                    let (k_dst, v_dst, total_pool_blocks_i32) = if let Some(backing) = gc.fa_backing.as_ref() {
                        (backing.k_mut_ptr(fa_rank), backing.v_mut_ptr(fa_rank), backing.blocks_for(fa_rank) as i32)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut(), 0)
                    };

                    // Trace buf.fa_k values BEFORE the KV write kernel —
                    // if these are already zero, the bug is upstream
                    // (fa_forward_kv_only didn't compute K).
                    if fa_rank == 0 {
                        trace_state_f32(gpu, &buf.fa_k, 8, il, "buf_fa_k_pretoken");
                    }

                    // Write new K/V to positions [start_pos..total_seq_k].
                    let is_tq_paged_pfx = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_rank)
                        && gc.fa_backing_tq.is_some();
                    let tq_key_fp8 = gc.kv_format.tq_key_is_fp8();
                    if is_tq_paged_pfx {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        for t in 0..new_len {
                            let abs_pos = (start_pos + t) as i32;
                            let k_src = unsafe { buf.fa_k.as_ptr().add(t * kv_stride) };
                            let v_src = unsafe { buf.fa_v.as_ptr().add(t * kv_stride) };
                            let rc = if tq_key_fp8 {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8_paged(
                                        k_src,
                                        tq_backing.k_mut_ptr(fa_rank),
                                        tq_backing.k_scale_mut_ptr(fa_rank),
                                        bt_dev,
                                        blocks_per_session, page_size_i32,
                                        abs_pos, n_kv as i32,
                                        head_dim as i32, kv_stride as i32,
                                    )
                                }
                            } else {
                                unsafe {
                                    laiath_kernels::turboquant::laiath_turboquant_compress_keys_paged(
                                        k_src,
                                        tq_backing.k_mut_ptr(fa_rank),
                                        tq_backing.k_scale_mut_ptr(fa_rank),
                                        bt_dev,
                                        blocks_per_session, page_size_i32,
                                        abs_pos, n_kv as i32,
                                        head_dim as i32, kv_stride as i32,
                                    )
                                }
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos: paged TQ K compress failed layer={il} pos={abs_pos}"
                                ));
                            }
                            let rc = unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_values_paged(
                                    v_src,
                                    tq_backing.v_mut_ptr(fa_rank),
                                    tq_backing.v_scale_mut_ptr(fa_rank),
                                    bt_dev,
                                    blocks_per_session, page_size_i32,
                                    abs_pos, n_kv as i32,
                                    head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos: paged TQ V compress failed layer={il} pos={abs_pos}"
                                ));
                            }
                        }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some()
                    {
                        // OSCAR INT2 paged suffix-replay write (#528): rotate +
                        // INT2-pack positions [start_pos..) into the pool.
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        for t in 0..new_len {
                            let abs_pos = (start_pos + t) as i32;
                            let k_src = unsafe { buf.fa_k.as_ptr().add(t * kv_stride) };
                            let v_src = unsafe { buf.fa_v.as_ptr().add(t * kv_stride) };
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    k_src, gc.fa_oscar_rot_k[fa_rank].as_ptr(),
                                    osc.k_mut_ptr(fa_rank), osc.k_scale_mut_ptr(fa_rank),
                                    bt_dev, page_size_i32,
                                    abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: paged OSCAR K compress failed layer={il} pos={abs_pos}")); }
                            let rc = unsafe {
                                laiath_kernels::oscar::laiath_oscar_compress_paged(
                                    v_src, gc.fa_oscar_rot_v[fa_rank].as_ptr(),
                                    osc.v_mut_ptr(fa_rank), osc.v_scale_mut_ptr(fa_rank),
                                    bt_dev, page_size_i32,
                                    abs_pos, n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            };
                            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: paged OSCAR V compress failed layer={il} pos={abs_pos}")); }
                        }
                    } else if !k_dst.is_null() {
                        let rc_k = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged_m(
                                k_dst, bt_dev,
                                0 /* fa_layer_rank — per-layer pool pre-offset */,
                                blocks_per_session, page_size_i32,
                                start_pos as i32, kv_stride as i32, new_len as i32,
                                buf.fa_k.as_ptr(),
                            )
                        };
                        if rc_k != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos: paged K write failed layer={il} rc={rc_k}"
                            ));
                        }
                        let rc_v = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_paged_m(
                                v_dst, bt_dev,
                                0 /* fa_layer_rank */,
                                blocks_per_session, page_size_i32,
                                start_pos as i32, kv_stride as i32, new_len as i32,
                                buf.fa_v.as_ptr(),
                            )
                        };
                        if rc_v != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos: paged V write failed layer={il} rc={rc_v}"
                            ));
                        }
                    }

                    // Trace paged KV read: dump first block's slot 0
                    // (= absolute pos 0) and the head-n full's last block
                    // at a known offset for the FIRST FA layer only.
                    // Also dump the block table used.
                    //
                    // Env-gated (LAIATH_TRACE_PAGED_KV): this is pure
                    // diagnostic (per-layer device reads, real overhead) AND
                    // it indexes `fa_block_tables[fa_rank]` host-side, which is
                    // EMPTY (`Vec::with_capacity` → len 0) on paths that do not
                    // populate the host block table before prefill (e.g. the
                    // standalone-cache REPL greedy path: from_session_standalone
                    // builds a paged cache but the chunked prefill_from_pos loop
                    // never calls allocate_paged_blocks). The KV writes use the
                    // full-size device `fa_block_tables_dev`, so the empty host
                    // table is harmless EXCEPT for this trace's `bt[0]` — which
                    // panicked (index out of bounds, len 0). Gating off by
                    // default fixes the crash and removes the trace cost from
                    // the production prefill path.
                    if fa_rank == 0 && laiath_diag::diag_env_os!("LAIATH_TRACE_PAGED_KV").is_some()
                        && !gc.fa_block_tables.as_ref().unwrap()[fa_rank].is_empty() {
                        let n_blocks_dump = (total_seq_k.div_ceil(gc.page_size)).min(12);
                        trace_block_table(gpu, bt_dev, n_blocks_dump, il, "prefill_from_pos_bt");
                        let bt = gc.fa_block_tables.as_ref().unwrap()[fa_rank].clone();
                        trace_paged_k_bf16(gpu, k_dst as *const u16, bt[0], 0,
                            gc.page_size, kv_stride, il, "paged_K_pos0");
                        // pos (start_pos - 1) — last shared K from entry
                        let last_shared_pos = start_pos.saturating_sub(1);
                        let lsp_blk = last_shared_pos / gc.page_size;
                        let lsp_slot = last_shared_pos % gc.page_size;
                        if lsp_blk < bt.len() {
                            trace_paged_k_bf16(gpu, k_dst as *const u16, bt[lsp_blk], lsp_slot,
                                gc.page_size, kv_stride, il, "paged_K_lastshared");
                        }
                        // pos (start_pos) — first newly-written K
                        let first_new_pos = start_pos;
                        let fnp_blk = first_new_pos / gc.page_size;
                        let fnp_slot = first_new_pos % gc.page_size;
                        if fnp_blk < bt.len() {
                            trace_paged_k_bf16(gpu, k_dst as *const u16, bt[fnp_blk], fnp_slot,
                                gc.page_size, kv_stride, il, "paged_K_firstnew");
                        }
                        // pos = start_of_next_new_block (first slot of an
                        // all-newly-alloc block, no COW interaction).
                        let second_blk_idx = fnp_blk + 1;
                        if second_blk_idx < bt.len() {
                            let mid_pos = second_blk_idx * gc.page_size;
                            trace_paged_k_bf16(gpu, k_dst as *const u16, bt[second_blk_idx], 0,
                                gc.page_size, kv_stride, il, "paged_K_newblk0");
                            let _ = mid_pos;
                        }
                        // pos (total_seq_k - 1) — last newly-written K
                        let last_new_pos = total_seq_k.saturating_sub(1);
                        let lnp_blk = last_new_pos / gc.page_size;
                        let lnp_slot = last_new_pos % gc.page_size;
                        if lnp_blk < bt.len() {
                            trace_paged_k_bf16(gpu, k_dst as *const u16, bt[lnp_blk], lnp_slot,
                                gc.page_size, kv_stride, il, "paged_K_lastnew");
                        }
                    }

                    // Attention: Q = new_len, K/V = [0..total_seq_k] from pool.
                    // TQ prefill fast path (default ON): decompress the full
                    // K/V history [0..total_seq_k) from the paged TQ pool into
                    // the contiguous bf16 scratch (2 kernel calls), then run the
                    // whole chunk through ONE optimized HD256 bf16io LGRF SDP
                    // call — instead of the decode-style multiq-4 kernel that
                    // launches ceil(new_len/4) times per chunk (~128 launches at
                    // new_len=512). Keeps TQ's 4x KV memory saving; recovers the
                    // bf16-native prefill speed. Set LAIATH_TQ_PREFILL_BF16SDP=0
                    // to fall back to the inline-decompress multiq-4 path.
                    // k8v4 (FP8 keys) has NO fused prefill kernel, so it ALWAYS
                    // takes the decompress→bf16-SDP path (forced on regardless
                    // of new_len / the env knob). k3v4 keeps the original gate.
                    let tq_prefill_bf16sdp = is_tq_paged_pfx
                        && head_dim == 256
                        && (tq_key_fp8
                            || (new_len >= 64
                                && std::env::var("LAIATH_TQ_PREFILL_BF16SDP").ok().as_deref() != Some("0")));
                    if tq_prefill_bf16sdp {
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let scratch = gc.tq_scratch_bf16.as_ref().expect(
                            "TQ prefill bf16sdp: tq_scratch_bf16 missing (enable_turboquant not called)");
                        let kv_stride_tq = n_kv * head_dim;
                        // K decompressed into scratch[0..], V into scratch[half..].
                        let half = total_seq_k * kv_stride_tq;
                        // Key decompress: FP8 (no centroids) or 3-bit (centroids).
                        let rc_dk = if tq_key_fp8 {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8_paged(
                                    tq_backing.k_ptr(fa_rank),
                                    tq_backing.k_scale_ptr(fa_rank),
                                    bt_dev,
                                    scratch.as_mut_ptr(),
                                    blocks_per_session, page_size_i32,
                                    0, total_seq_k as i32,
                                    n_kv as i32, head_dim as i32,
                                )
                            }
                        } else {
                            let centroids = gc.tq_key_centroids.as_ref().unwrap().as_ptr();
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_decompress_keys_paged(
                                    tq_backing.k_ptr(fa_rank),
                                    tq_backing.k_scale_ptr(fa_rank),
                                    bt_dev,
                                    scratch.as_mut_ptr(),
                                    centroids,
                                    blocks_per_session, page_size_i32,
                                    0, total_seq_k as i32,
                                    n_kv as i32, head_dim as i32,
                                )
                            }
                        };
                        if rc_dk != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos TQ K decompress failed layer={il} rc={rc_dk}"));
                        }
                        let rc_dv = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_values_paged(
                                tq_backing.v_ptr(fa_rank),
                                tq_backing.v_scale_ptr(fa_rank),
                                bt_dev,
                                scratch.as_mut_ptr().add(half),
                                std::ptr::null(),
                                blocks_per_session, page_size_i32,
                                0, total_seq_k as i32,
                                n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc_dv != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos TQ V decompress failed layer={il} rc={rc_dv}"));
                        }
                        // Q f32 -> bf16 into fa_qbf16; alpha-ones + bf16 O scratch.
                        buf.ensure_fa_bf16(gpu, new_len, weights)?;
                        unsafe {
                            laiath_kernels::elementwise::laiath_f32_to_bf16(
                                buf.fa_q.as_ptr(),
                                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                                (new_len * n_heads * head_dim) as i32,
                            );
                        }
                        // One contiguous HD256 bf16io causal SDP over the whole
                        // chunk. kv_len > q_len => kernel applies causal_offset
                        // = kv_len - q_len internally (full hist + causal new).
                        let rc_sdp = unsafe {
                            laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
                                buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                                scratch.as_ptr(),
                                scratch.as_ptr().add(half),
                                buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                                buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                                new_len as i32, total_seq_k as i32,
                                n_heads as i32, n_kv as i32, 1, /* causal */
                            )
                        };
                        if rc_sdp != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos TQ bf16io SDP failed layer={il} rc={rc_sdp}"));
                        }
                        // O bf16 -> f32 into fa_out.
                        unsafe {
                            laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                                buf.fa_obf16.as_ref().unwrap().as_ptr(),
                                buf.fa_out.as_mut_ptr(),
                                (new_len * n_heads * head_dim) as i32,
                            );
                        }
                    } else if is_tq_paged_pfx {
                        // Fused TQ paged attention: the v2-LGRF kernel reads packed
                        // TQ data directly and decompresses inline. Process queries
                        // in batches of up to 4 (same as batched_n_sessions decode).
                        let tq_backing = gc.fa_backing_tq.as_ref().unwrap();
                        let mut qi_off = 0usize;
                        while qi_off < new_len {
                            let batch = (new_len - qi_off).min(4);
                            let batch_pos_start = start_pos + qi_off;
                            let attend_len = (batch_pos_start + batch) as i32;
                            let cs_v2 = if attend_len <= 4096 { 128 }
                                else if attend_len <= 8192 { 256 }
                                else if attend_len <= 24000 { 512 }
                                else if attend_len <= 48000 { 1024 }
                                else { 2048 };
                            let chunk_num_v2 = (attend_len + cs_v2 - 1) / cs_v2;
                            if chunk_num_v2 > 64 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos TQ: chunk_num_v2={chunk_num_v2} > 64 at layer {il}"
                                ));
                            }
                            let qhpt = match batch { 1 => 2, 2 => 4, 3 => 6, 4 => 4, _ => 2 };
                            let qi = unsafe { buf.fa_q.as_ptr().offset((qi_off * n_heads * head_dim) as isize) };
                            let oi = unsafe { buf.fa_out.as_mut_ptr().offset((qi_off * n_heads * head_dim) as isize) };
                            let rc = unsafe {
                                laiath_kernels::attention::laiath_esimd_gqa_attention_turboquant_paged_v2_lgrf(
                                    qi, oi,
                                    buf.sdp_part_out.as_mut_ptr(),
                                    buf.sdp_part_max.as_mut_ptr(),
                                    buf.sdp_part_lse.as_mut_ptr(),
                                    batch as i32, attend_len,
                                    n_heads as i32, n_kv as i32, head_dim as i32,
                                    scale, batch_pos_start as i32,
                                    qhpt, cs_v2, cs_v2,
                                    tq_backing.k_ptr(fa_rank),
                                    tq_backing.v_ptr(fa_rank),
                                    tq_backing.k_scale_ptr(fa_rank),
                                    tq_backing.v_scale_ptr(fa_rank),
                                    gc.tq_key_centroids.as_ref().unwrap().as_ptr(),
                                    std::ptr::null(),
                                    bt_dev,
                                    page_size_i32,
                                    fa_rank as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos TQ fused attention failed layer={il} batch_pos={batch_pos_start} rc={rc}"
                                ));
                            }
                            qi_off += batch;
                        }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2
                        && gc.fa_backing_oscar.is_some()
                    {
                        // #584 level-2 (fully-fused warm prefill via the `_mq`
                        // kernel over packed INT2) was TRIED and REJECTED: even
                        // with the q-hoist it measured 9–50× SLOWER than this
                        // level-1 path at prefill seq_q (kernel A/B: 0.11×/0.02×/
                        // 0.02× at seq_q 128/512). Reason: level-1's bf16io SDP
                        // is XMX/DPAS-accelerated over the decompressed scratch,
                        // while the `_mq` kernel does scalar online-softmax with
                        // per-key INT2 unpack and no XMX. Decompress is cheap and
                        // amortized; the matmul is the cost, and XMX wins. So
                        // OSCAR warm prefill stays on decompress + bf16io SDP.
                        // OSCAR INT2 paged suffix-replay read (#528): decompress
                        // [0..total_seq_k] from the pool to scratch, then flat
                        // bf16 attention (scratch is contiguous).
                        let osc = gc.fa_backing_oscar.as_ref().unwrap();
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = total_seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.k_ptr(fa_rank), osc.k_scale_ptr(fa_rank), bt_dev,
                                gc.fa_oscar_rot_k[fa_rank].as_ptr(), k_scratch,
                                page_size_i32, 0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: paged OSCAR K decompress failed layer={il}")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress_paged(
                                osc.v_ptr(fa_rank), osc.v_scale_ptr(fa_rank), bt_dev,
                                gc.fa_oscar_rot_v[fa_rank].as_ptr(), v_scratch,
                                page_size_i32, 0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: paged OSCAR V decompress failed layer={il}")); }
                        // #584 — OSCAR prefill was on the SLOW path: it fed the
                        // decompressed contiguous bf16 scratch to
                        // `fa_decode_sdp_with_paging` (the DECODE multiq SDP,
                        // which falls to scalar/f32 tiers at seq_q>4, ~3×
                        // slower for large chunks). The scratch layout is
                        // exactly what the contiguous HD256 bf16io-causal
                        // prefill SDP wants — the same kernel TQ prefill uses
                        // by default. Route OSCAR through it too. Opt out with
                        // LAIATH_OSCAR_PREFILL_BF16SDP=0 (legacy multiq path).
                        let oscar_bf16sdp = std::env::var("LAIATH_OSCAR_PREFILL_BF16SDP")
                            .ok().as_deref() != Some("0");
                        if oscar_bf16sdp {
                            buf.ensure_fa_bf16(gpu, new_len, weights)?;
                            unsafe {
                                laiath_kernels::elementwise::laiath_f32_to_bf16(
                                    buf.fa_q.as_ptr(),
                                    buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                                    (new_len * n_heads * head_dim) as i32,
                                );
                            }
                            let rc_sdp = unsafe {
                                laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
                                    buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                                    k_scratch as *const u16, v_scratch as *const u16,
                                    buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                                    buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                                    new_len as i32, total_seq_k as i32,
                                    n_heads as i32, n_kv as i32, 1, /* causal */
                                )
                            };
                            if rc_sdp != 0 { return Err(anyhow::anyhow!("prefill_from_pos OSCAR bf16io SDP failed layer={il} rc={rc_sdp}")); }
                            unsafe {
                                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                                    buf.fa_out.as_mut_ptr(),
                                    (new_len * n_heads * head_dim) as i32,
                                );
                            }
                        } else {
                        crate::model::layers::attention::fa_decode_sdp_with_paging(
                            buf.fa_q.as_ptr(),
                            k_scratch as *const u16, v_scratch as *const u16,
                            std::ptr::null(), std::ptr::null(),
                            buf.fa_out.as_mut_ptr(),
                            buf.sdp_part_out.as_mut_ptr(),
                            buf.sdp_part_max.as_mut_ptr(),
                            buf.sdp_part_lse.as_mut_ptr(),
                            true /* kv_is_bf16 */,
                            new_len, total_seq_k,
                            n_heads, n_kv, head_dim,
                            scale, start_pos,
                            std::ptr::null(), std::ptr::null(),
                            std::ptr::null(), 0, 0,
                            /*window_len*/ 0,
                        )?;
                        }
                    } else {
                        // Chunked prefill fast path: when new_len is large
                        // (typical chunk size ≥ 128), the bf16io HD=256
                        // prefill paged kernel handles the kvlen>qlen causal
                        // case directly via causal_offset = kv_len - q_len.
                        // This is the same kernel prefill_with_cache uses.
                        // The decode-style multiq path in
                        // fa_decode_sdp_with_paging processes 4 queries at
                        // a time and is ~3× slower for large chunks.
                        let used_prefill = crate::model::layers::attention::fa_prefill_sdp_hd256_paged(
                            &mut buf, weights, gpu,
                            new_len, total_seq_k, n_heads, n_kv, head_dim,
                            k_dst as *const u16,
                            v_dst as *const u16,
                            bt_dev,
                            page_size_i32,
                            blocks_per_session,
                            fa_rank_i32,
                            total_pool_blocks_i32,
                        )?;
                        // head_dim <= 256 (non-HD256, e.g. MiniCPM5 hd128), new_len >= 64:
                        // doubleGRF hd128 paged DPAS prefill kernel instead of the
                        // ceil(new_len/4) decode multiq launches (fa_prefill_dpas_paged):
                        // default-on for MiniCPM5, opt-out LAIATH_PREFILL_DPAS_PAGED=0,
                        // capped at seq_k <= LAIATH_PREFILL_DPAS_PAGED_MAX_SEQ_K (32768).
                        // A null pool pointer, a seq_k above the cap or an rc != 0
                        // keeps the decode fallback below.
                        let used_dpas = if used_prefill {
                            false
                        } else {
                            match crate::model::layers::attention::fa_prefill_dpas_paged(
                                buf.fa_q.as_ptr(),
                                buf.fa_out.as_mut_ptr(),
                                new_len, total_seq_k, start_pos,
                                n_heads, n_kv, head_dim,
                                scale,
                                k_dst as *const u16,
                                v_dst as *const u16,
                                bt_dev, page_size_i32, fa_rank_i32,
                                matches!(
                                    weights.config.arch_tag(),
                                    crate::model::config::ModelArch::MiniCpm5
                                ),
                                false,
                            ) {
                                Some(0) => true,
                                Some(rc) => {
                                    eprintln!("[prefill-attn] dpas_paged rc={rc} fallback");
                                    false
                                }
                                None => false,
                            }
                        };
                        if !used_prefill && !used_dpas {
                            crate::model::layers::attention::fa_decode_sdp_with_paging(
                                buf.fa_q.as_ptr(),
                                std::ptr::null(), std::ptr::null(),
                                std::ptr::null(), std::ptr::null(),
                                buf.fa_out.as_mut_ptr(),
                                buf.sdp_part_out.as_mut_ptr(),
                                buf.sdp_part_max.as_mut_ptr(),
                                buf.sdp_part_lse.as_mut_ptr(),
                                true,
                                new_len, total_seq_k,
                                n_heads, n_kv, head_dim,
                                scale, start_pos,
                                k_dst as *const u16,
                                v_dst as *const u16,
                                bt_dev, page_size_i32, fa_rank_i32,
                                /*window_len*/ 0,
                            )?;
                        }
                    }
                } else if let Some(ref mut gc) = gpu_cache {
                    // Flat GpuSessionCache: write into fa_kv_k_bf16 at
                    // positions [start_pos..total_seq_k], attention reads
                    // the bf16 slab via fa_decode_sdp (flat dispatch).
                    let fa_idx = gc.sub_idx(il);
                    if gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx)
                    {
                        // TQ prefill write (flat): compress M positions in one
                        // launch. Key kernel selected by preset (FP8 vs 3-bit).
                        let rc = if gc.kv_format.tq_key_is_fp8() {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys_fp8(
                                    buf.fa_k.as_ptr(),
                                    gc.fa_kv_k_tq[fa_idx].as_mut_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_mut_ptr(),
                                    start_pos as i32, new_len as i32,
                                    n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            }
                        } else {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_compress_keys(
                                    buf.fa_k.as_ptr(),
                                    gc.fa_kv_k_tq[fa_idx].as_mut_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_mut_ptr(),
                                    start_pos as i32, new_len as i32,
                                    n_kv as i32, head_dim as i32, kv_stride as i32,
                                )
                            }
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos (TQ): K compress failed"
                            ));
                        }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_compress_values(
                                buf.fa_v.as_ptr(),
                                gc.fa_kv_v_tq[fa_idx].as_mut_ptr(),
                                gc.fa_kv_v_tq_scale[fa_idx].as_mut_ptr(),
                                start_pos as i32, new_len as i32,
                                n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos (TQ): V compress failed"
                            ));
                        }
                    } else if gc.kv_format == laiath_cache::KvFormat::OscarInt2 {
                        // OSCAR INT2 prefill write (#528): rotate (loaded
                        // R_k / R_v per FA layer) + INT2-pack, mirroring the
                        // TQ branch above. Flat per-session buffers.
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress(
                                buf.fa_k.as_ptr(),
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                gc.fa_kv_k_oscar[fa_idx].as_mut_ptr(),
                                gc.fa_kv_k_oscar_scale[fa_idx].as_mut_ptr(),
                                start_pos as i32, new_len as i32,
                                n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!("prefill_from_pos (OSCAR): K compress failed"));
                        }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_compress(
                                buf.fa_v.as_ptr(),
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                gc.fa_kv_v_oscar[fa_idx].as_mut_ptr(),
                                gc.fa_kv_v_oscar_scale[fa_idx].as_mut_ptr(),
                                start_pos as i32, new_len as i32,
                                n_kv as i32, head_dim as i32, kv_stride as i32,
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!("prefill_from_pos (OSCAR): V compress failed"));
                        }
                    } else if gc.kv_is_bf16 {
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_out_m(
                                gc.fa_kv_k_bf16[fa_idx].as_mut_ptr(),
                                buf.fa_k.as_ptr(),
                                start_pos as i32, kv_stride as i32, new_len as i32,
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos (flat bf16): K multi-M write failed"
                            ));
                        }
                        let rc = unsafe {
                            elementwise::laiath_kv_write_pos_bf16_out_m(
                                gc.fa_kv_v_bf16[fa_idx].as_mut_ptr(),
                                buf.fa_v.as_ptr(),
                                start_pos as i32, kv_stride as i32, new_len as i32,
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos (flat bf16): V multi-M write failed"
                            ));
                        }
                    } else {
                        for i in 0..new_len {
                            let abs_pos = (start_pos + i) as i32;
                            let k_src = unsafe { buf.fa_k.as_ptr().offset((i * kv_stride) as isize) };
                            let v_src = unsafe { buf.fa_v.as_ptr().offset((i * kv_stride) as isize) };
                            let rc = unsafe {
                                elementwise::laiath_kv_write_pos(
                                    gc.fa_kv_k[fa_idx].as_mut_ptr(), k_src,
                                    abs_pos, kv_stride as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos (flat f32): K write failed"
                                ));
                            }
                            let rc = unsafe {
                                elementwise::laiath_kv_write_pos(
                                    gc.fa_kv_v[fa_idx].as_mut_ptr(), v_src,
                                    abs_pos, kv_stride as i32,
                                )
                            };
                            if rc != 0 {
                                return Err(anyhow::anyhow!(
                                    "prefill_from_pos (flat f32): V write failed"
                                ));
                            }
                        }
                    }

                    // Flat attention.
                    let is_tq_prefill = gc.kv_format.is_turboquant()
                        && !gc.tq_skip_layers.contains(&fa_idx);
                    if is_tq_prefill {
                        // Decompress full [0..total_seq_k] for SDP.
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = total_seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        // Key decompress: FP8 (no centroids) or 3-bit (centroids).
                        let rc = if gc.kv_format.tq_key_is_fp8() {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_decompress_keys_fp8(
                                    gc.fa_kv_k_tq[fa_idx].as_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_ptr(),
                                    k_scratch,
                                    0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                                )
                            }
                        } else {
                            unsafe {
                                laiath_kernels::turboquant::laiath_turboquant_decompress_keys(
                                    gc.fa_kv_k_tq[fa_idx].as_ptr(),
                                    gc.fa_kv_k_tq_scale[fa_idx].as_ptr(),
                                    k_scratch,
                                    gc.tq_key_centroids.as_ref().unwrap().as_ptr(),
                                    0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                                )
                            }
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill TQ decompress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::turboquant::laiath_turboquant_decompress_values(
                                gc.fa_kv_v_tq[fa_idx].as_ptr(),
                                gc.fa_kv_v_tq_scale[fa_idx].as_ptr(),
                                v_scratch,
                                std::ptr::null(),
                                0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill TQ decompress V failed")); }
                    }
                    // OSCAR INT2 flat decompress (#528): unpack + INT2
                    // dequant + inverse-rotation to bf16 scratch, then feed
                    // SDP via the same kk_bf16/kv_bf16 path as TQ.
                    let is_oscar_prefill =
                        gc.kv_format == laiath_cache::KvFormat::OscarInt2;
                    if is_oscar_prefill {
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = total_seq_k * kv_stride;
                        let k_scratch = scratch.as_mut_ptr();
                        let v_scratch = unsafe { scratch.as_mut_ptr().add(half) };
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress(
                                gc.fa_kv_k_oscar[fa_idx].as_ptr(),
                                gc.fa_kv_k_oscar_scale[fa_idx].as_ptr(),
                                gc.fa_oscar_rot_k[fa_idx].as_ptr(),
                                k_scratch,
                                0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill OSCAR decompress K failed")); }
                        let rc = unsafe {
                            laiath_kernels::oscar::laiath_oscar_decompress(
                                gc.fa_kv_v_oscar[fa_idx].as_ptr(),
                                gc.fa_kv_v_oscar_scale[fa_idx].as_ptr(),
                                gc.fa_oscar_rot_v[fa_idx].as_ptr(),
                                v_scratch,
                                0, total_seq_k as i32, n_kv as i32, head_dim as i32,
                            )
                        };
                        if rc != 0 { return Err(anyhow::anyhow!("prefill OSCAR decompress V failed")); }
                    }
                    let (kk_bf16, kv_bf16) = if is_tq_prefill {
                        let scratch = gc.tq_scratch_bf16.as_ref().unwrap();
                        let half = total_seq_k * kv_stride;
                        (scratch.as_ptr(), unsafe { scratch.as_ptr().add(half) })
                    } else if is_oscar_prefill {
                        let scratch = gc.oscar_scratch_bf16.as_ref().unwrap();
                        let half = total_seq_k * kv_stride;
                        (scratch.as_ptr(), unsafe { scratch.as_ptr().add(half) })
                    } else if gc.kv_is_bf16 {
                        (gc.fa_kv_k_bf16[fa_idx].as_ptr(), gc.fa_kv_v_bf16[fa_idx].as_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };
                    let (kk_f32, kv_f32) = if !gc.kv_is_bf16 && !is_tq_prefill && !is_oscar_prefill {
                        (gc.fa_kv_k[fa_idx].as_ptr(), gc.fa_kv_v[fa_idx].as_ptr())
                    } else {
                        (std::ptr::null(), std::ptr::null())
                    };
                    // STAGE 2 (FA prefill bf16): when gated AND the K/V source
                    // is a CONTIGUOUS bf16 slab (bf16-KV / TQ / OSCAR — all
                    // have a bf16io SDP), route the whole chunk through the
                    // contiguous bf16io HD=256 causal SDP, mirroring the TQ
                    // prefill path (forward.rs ~6295). fa_q is already bf16
                    // (written by fa_forward_kv_only's bf16 Q-side), so we
                    // use it directly as the bf16 Q — NO new SDP kernel, and
                    // the DECODE fa_decode_sdp_with_paging is untouched (only
                    // this PREFILL call site is rerouted). kk_bf16/kv_bf16 are
                    // the contiguous slab pointers selected just above.
                    let fa_bf16_sdp = std::env::var("LAIATH_GDN_PREFILL_BF16").ok().as_deref() != Some("0")
                        && head_dim == 256
                        && new_len > 64
                        && !kk_bf16.is_null()
                        // fa_q is bf16 only when the Q-side said so (type 143 /
                        // Hadamard keeps an f32 fa_q at new_len > 64).
                        && crate::model::layers::attention::FA_Q_BF16.with(|c| c.get());
                    if fa_bf16_sdp {
                        // Only fa_alpha_ones is needed (the SDP reads bf16 fa_q
                        // directly and writes bf16 into fa_out — no fa_qbf16/
                        // fa_obf16 staging). Calling ensure_fa_bf16 here would
                        // over-allocate ~128MB of unused fa_*bf16 buffers and
                        // OOM the ~900MB-headroom 32K iGPU. Allocate alpha-ones
                        // alone, idempotently.
                        if buf.fa_alpha_ones.as_ref().map_or(true, |b| b.len() < n_heads * head_dim) {
                            let alpha = gpu.alloc::<f32>(n_heads * head_dim)?;
                            alpha.copy_from_host(&vec![1.0f32; n_heads * head_dim])?;
                            buf.fa_alpha_ones = Some(alpha);
                        }
                        // fa_q holds bf16 (Stage 2 FA wiring). Use directly.
                        // Write SDP output (bf16) STRAIGHT into fa_out
                        // (reinterpreted) — no fa_obf16 staging, no f32
                        // round-trip (TTFT). The bf16 gate-apply in
                        // fa_apply_gate_and_out fuses sigmoid(fa_gate)*fa_out
                        // → fa_out in bf16; the bf16-in output-proj then writes
                        // f32 attn_out. fa_out (=norm_buf donor) is bf16-width.
                        let q_bf16 = buf.fa_q.as_ptr() as *const u16;
                        let rc = unsafe {
                            laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16io_causal_lgrf(
                                q_bf16, kk_bf16, kv_bf16,
                                buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                                buf.fa_out.as_mut_ptr() as *mut u16,
                                new_len as i32, total_seq_k as i32,
                                n_heads as i32, n_kv as i32, 1, /* causal */
                            )
                        };
                        if rc != 0 {
                            return Err(anyhow::anyhow!(
                                "prefill_from_pos: FA bf16io flat SDP failed layer={il} rc={rc}"));
                        }
                    } else {
                    crate::model::layers::attention::fa_decode_sdp_with_paging(
                        buf.fa_q.as_ptr(), kk_bf16, kv_bf16, kk_f32, kv_f32,
                        buf.fa_out.as_mut_ptr(),
                        buf.sdp_part_out.as_mut_ptr(),
                        buf.sdp_part_max.as_mut_ptr(),
                        buf.sdp_part_lse.as_mut_ptr(),
                        gc.kv_is_bf16 || is_tq_prefill, new_len, total_seq_k,
                        n_heads, n_kv, head_dim,
                        scale, start_pos,
                        std::ptr::null(), std::ptr::null(), std::ptr::null(), 0, 0,
                        /*window_len*/ 0,
                    )?;
                    }
                } else {
                    // No gpu_cache provided — fall back to session.fa_k/v.
                    // Write new K/V into session slabs at start_pos..
                    let bytes = (new_len * kv_stride * std::mem::size_of::<f32>()) as i64;
                    unsafe {
                        let k_dst = session.fa_k[il].as_mut().expect("FA K slab").as_mut_ptr()
                            .add(start_pos * kv_stride);
                        let v_dst = session.fa_v[il].as_mut().expect("FA V slab").as_mut_ptr()
                            .add(start_pos * kv_stride);
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                            k_dst as *mut u8, buf.fa_k.as_ptr() as *const u8, bytes);
                        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                            v_dst as *mut u8, buf.fa_v.as_ptr() as *const u8, bytes);
                    }
                    // Attention via prefill-DPAS using in-buf Q and session
                    // KV slabs is not directly available without re-uploading
                    // session.fa_k/v to a GPU buffer. For this rare path we
                    // fall back to the top-level prefill_from_pos
                    // semantics: call the f32 scalar GQA via session slabs.
                    // Refuse this path — callers with no gpu_cache should
                    // use the top-level `forward::prefill_from_pos` instead.
                    anyhow::bail!(
                        "int4::prefill_from_pos without gpu_cache is not supported; \
                         use forward::prefill_from_pos for the pure-session path"
                    );
                }

                dump_f32("fa_out_sdp", &buf.fa_out, new_len, weights.n_heads * weights.head_dim);
                if crate::model::layers::attention::fa_dump_cfg().v_on() {
                    // DropKV oracle dump: a = SDP output before the gate.
                    let o_bf16 = crate::model::layers::attention::FA_OUT_BF16.with(|c| c.get());
                    crate::model::layers::attention::dump_fa_tail(gpu, weights, &buf, il, start_pos, new_len, "a", o_bf16);
                }
                // DropKV tap: last min(8, new_len) rows of Q / a (pre-gate); bf16 rows are
                // widened per the arms' own flags (same flags the oracle dump uses).
                if let Some(gc) = gpu_cache.as_mut() {
                    let rank = gc.layer_map[il].1;
                    if let Some(ring) = gc.dropkv_ring.as_mut() {
                        let q_bf16 = crate::model::layers::attention::FA_Q_BF16.with(|c| c.get());
                        let o_bf16 = crate::model::layers::attention::FA_OUT_BF16.with(|c| c.get());
                        ring.push_rows(
                            rank, buf.fa_q.as_ptr() as *const u8, q_bf16,
                            buf.fa_out.as_ptr() as *const u8, o_bf16, new_len)?;
                    }
                }

                // Apply gate + output projection. Under the bf16 residual
                // carrier the FA o_proj writes attn_out_bf16 (bf16-out) and
                // the residual reads it directly — pass propagate_to_f32 =
                // false so the f32 attn_out sync is skipped (TTFT). The
                // returned bool tells us whether attn_out_bf16 is
                // authoritative (true) or only f32 attn_out is (false, the
                // m<=64 Tier-0/A fallback paths) so the residual add below
                // picks the matching bf16/f32 fused-norm variant.
                fa_attn_out_is_bf16 = crate::model::layers::attention::fa_apply_gate_and_out_qwen(
                    layer.fa.as_ref().unwrap(), weights, &mut buf, new_len, gpu,
                    /*propagate_to_f32=*/ !bf16_residual,
                )?;

                // Layer trace: FA layer's own attn_out on the radix-hit/
                // continuation path (mirrors "FA_cold" in the with_cache
                // path above, and "GDN_hit" for this same from_pos path's
                // GDN branch). buf.attn_out (f32) is authoritative for FA
                // layers regardless of the bf16-residual carrier -- see
                // comment below ("FA o_proj is still f32-authoritative").
                trace_layer_attn_out(gpu, &buf.attn_out, new_len, hidden_size, il, "FA_hit");

                dump_f32("attn_out_f32", &buf.attn_out, new_len, hidden_size);
                if let Some(ref dir) = substage_dir {
                    if let Some(ab) = buf.attn_out_bf16.as_ref() {
                        std::fs::create_dir_all(dir).ok();
                        let mut hb = vec![0u16; new_len * hidden_size];
                        ab.copy_to_host(&mut hb).ok();
                        let hf: Vec<f32> = hb.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
                        save_npy(&std::path::Path::new(dir).join(format!("sub_start{start_pos:06}_l{il:02}_attn_out_bf16.npy")), &hf, &[new_len, hidden_size]);
                    }
                }
            }
        }

        // bf16 main4 residual carrier: fuse the attn-residual +
        // post_attention_norm directly on the bf16 shadows. GDN layers add
        // attn_out_bf16 (the GDN o_proj skipped its sync_from_bf16 in
        // gdn.rs, so the bf16 shadow is the live producer); FA layers add
        // the f32 attn_out via the f32-addend variant (FA o_proj is still
        // f32-authoritative). Both write the post-attn-normed result into
        // scratch2_bf16 (the MoE router's input). The carrier is the single
        // residual through-line — no per-layer f32-hidden resync; the
        // next layer's attn_norm comes from the FFN-residual fused norm
        // below (scratch_bf16), and the last layer resyncs hidden→f32 once.
        let layer_is_gdn = matches!(layer.layer_type, crate::model::weights::LayerType::Gdn);
        let did_fused_attn_resid = if bf16_residual {
            if layer_is_gdn && super::phase_state::gdn_bf16_prefill_ran() {
                // GDN o_proj wrote attn_out_bf16 (bf16 prefill path ran and
                // skipped its f32 sync): bf16 += bf16 fused residual +
                // post-attn-norm.
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_add_rms_norm_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.attn_out_bf16.as_ref().unwrap().as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        buf.scratch2_bf16.as_ref().unwrap().as_mut_ptr(),
                        new_len as i32, hidden_size as i32, eps,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: fused attn residual+norm (bf16) layer {il}")); }
            } else if layer_is_gdn {
                // GDN took the f32 prefill path (bf16_prefill_ok was false —
                // e.g. K-quant ssm_alpha/beta), so attn_out_bf16 is STALE and
                // only the f32 buf.attn_out holds this layer's o_proj output.
                // Fall back to the f32-addend variant (mirrors the m<=64 case
                // below) so the carrier reads the live f32 attn_out.
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_f32_add_rms_norm_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.attn_out.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        buf.scratch2_bf16.as_ref().unwrap().as_mut_ptr(),
                        new_len as i32, hidden_size as i32, eps,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: fused GDN attn residual+norm (f32-add bf16) layer {il}")); }
            } else if fa_attn_out_is_bf16 {
                // FA o_proj wrote attn_out_bf16 (bf16-OUT path): bf16 += bf16
                // fused residual + post-attn-norm. Every GEMM out is bf16.
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_add_rms_norm_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.attn_out_bf16.as_ref().unwrap().as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        buf.scratch2_bf16.as_ref().unwrap().as_mut_ptr(),
                        new_len as i32, hidden_size as i32, eps,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: fused FA attn residual+norm (bf16) layer {il}")); }
            } else {
                // m<=64 Tier-0 fallback wrote only f32 attn_out: bf16 +=
                // f32-addend fused residual + post-attn-norm.
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_f32_add_rms_norm_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.attn_out.as_ptr(),
                        layer.post_attention_norm.as_ptr(),
                        buf.scratch2_bf16.as_ref().unwrap().as_mut_ptr(),
                        new_len as i32, hidden_size as i32, eps,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: fused FA attn residual+norm (f32-add bf16) layer {il}")); }
            }
            // Sub-step C: NO f32-hidden resync here. The next layer's
            // attn_norm reads scratch_bf16 (produced by the FFN-residual
            // fused norm below), not f32 hidden; the last layer resyncs
            // hidden→f32 once for the LM head. The carrier is authoritative.
            true
        } else {
            false
        };

        // Sub-stage NaN-bisect dump (debug-only): bf16 residual outputs after
        // the fused add-residual + post_attention_norm. This block is OUTSIDE
        // the FA match arm (runs for GDN + FA), so the FA-arm `substage_dir`
        // closure is not in scope — re-read the env var locally and guard to
        // FA layers only via `!layer_is_gdn` (in scope from line above).
        if !layer_is_gdn {
            if let Some(dir) = laiath_diag::diag_env!("LAIATH_DUMP_SUBSTAGE").ok() {
                std::fs::create_dir_all(&dir).ok();
                let conv = |x: u16| f32::from_bits((x as u32) << 16);
                if let Some(hb) = buf.hidden_bf16.as_ref() {
                    let mut t = vec![0u16; new_len * hidden_size]; hb.copy_to_host(&mut t).ok();
                    let f: Vec<f32> = t.iter().map(|&x| conv(x)).collect();
                    save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_hidden_bf16_postresid.npy")), &f, &[new_len, hidden_size]);
                }
                if let Some(sb) = buf.scratch2_bf16.as_ref() {
                    let mut t = vec![0u16; new_len * hidden_size]; sb.copy_to_host(&mut t).ok();
                    let f: Vec<f32> = t.iter().map(|&x| conv(x)).collect();
                    save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_scratch2_bf16_moein.npy")), &f, &[new_len, hidden_size]);
                }
            }
        }

        if !did_fused_attn_resid {
        // Residual: hidden += attn_out
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: attn residual layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);

        // post_attention_norm.
        if bf16_norm_direct && bf16_act::is_enabled() && buf.scratch2_bf16.is_some() {
            // Stage 3: post-attn RMSNorm writes the bf16 shadow directly —
            // skips the f32 scratch2 write, maybe_roundtrip, and
            // sync_to_bf16 cast (MoE router reads only scratch2_bf16).
            let rc = unsafe {
                laiath_kernels::elementwise::laiath_esimd_rms_norm_bf16_out(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(),
                    buf.scratch2_bf16.as_ref().unwrap().as_mut_ptr(),
                    new_len as i32, hidden_size as i32, eps,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: FFN norm(bf16_out) layer {il}")); }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_rms_norm(
                    buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                    new_len as i32, hidden_size as i32, eps,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: FFN norm layer {il}")); }
            bf16_act::maybe_roundtrip(&buf.scratch2, new_len * hidden_size);
            // Symmetric to prefill_with_cache:3603 — populate scratch2_bf16
            // shadow so the MoE router's bf16-input oneDNN GEMM
            // (`laiath_onednn_matmul_bf16_bt`) reads real post-FFN-norm hidden
            // values, not stale data left from a prior chunk. Without this
            // sync, the M>64 router dispatch reads zeros / chunk-1 residue and
            // routes tokens to the wrong experts → first-EOS at chunked
            // prefill (8K with chunk_size=4096 reproduces).
            bf16_act::sync_to_bf16(&buf.scratch2, &buf.scratch2_bf16, new_len * hidden_size);
        }
        } // end if !did_fused_attn_resid (bf16 GDN fused attn-residual+norm)

        // bf16 residual carrier: the fused attn-residual+post_attn_norm above
        // wrote ONLY scratch2_bf16 (the MoE router's bf16 input) and left f32
        // buf.scratch2 STALE. But the kquant-hybrid MoE (and the Q4_0 group
        // GEMM) read f32 scratch2 (= `normed_ptr`) for the routed-expert row
        // gather AND the shared-expert gate/up/gate_inp projections (no bf16
        // sibling FFI on those paths). Within a single chunk f32 scratch2
        // happens to still carry usable values, but across the multi-chunk
        // loop it holds the PRIOR chunk's post-attn-norm → the experts compute
        // on stale hidden while the router (bf16) selected experts from the
        // CURRENT chunk → corrupted MoE output → multi-chunk early-EOS. Sync
        // the carrier's bf16 post-attn-norm down to f32 scratch2 so every MoE
        // consumer reads coherent data. One bf16→f32 cast (new_len*hidden) —
        // far cheaper than the per-layer GDN o_proj sync the carrier removed.
        if did_fused_attn_resid {
            bf16_act::sync_from_bf16(
                &buf.scratch2_bf16, &buf.scratch2, new_len * hidden_size);
        }

        // Sub-stage NaN-bisect dump (debug-only): MoE-router input (post
        // FFN-norm) for ALL layers (no GDN guard — we want GDN-layer MoE too).
        // Dumps both the f32 scratch2 and the bf16 scratch2_bf16 shadow the
        // router actually consumes on the bf16 path.
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_SUBSTAGE") {
            std::fs::create_dir_all(&dir).ok();
            let mut h = vec![0.0f32; new_len * hidden_size];
            buf.scratch2.copy_to_host(&mut h).ok();
            save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_moe_in_scratch2_f32.npy")), &h, &[new_len, hidden_size]);
            if let Some(sb) = buf.scratch2_bf16.as_ref() {
                let mut t = vec![0u16; new_len * hidden_size]; sb.copy_to_host(&mut t).ok();
                let f: Vec<f32> = t.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
                save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_moe_in_scratch2_bf16.npy")), &f, &[new_len, hidden_size]);
            }
        }

        // MoE.
        let t0 = if profile_chunk { gpu.sync(); Some(std::time::Instant::now()) } else { None };
        ffn_forward(layer, weights, &mut buf, new_len, gpu, il)?;
        // A 1-token chunk takes the fused MoE bf16-out arm (decode convention),
        // which leaves f32 moe_accum unwritten; the residual below reads f32.
        if super::phase_state::take_moe_bf16_out_ran() {
            bf16_act::sync_from_bf16(&buf.moe_accum_bf16, &buf.moe_accum, new_len * hidden_size);
        }
        bf16_act::maybe_roundtrip(&buf.moe_accum, new_len * hidden_size);
        // Sub-stage NaN-bisect dump (debug-only): MoE output accumulator for
        // ALL layers.
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_SUBSTAGE") {
            std::fs::create_dir_all(&dir).ok();
            let mut h = vec![0.0f32; new_len * hidden_size];
            buf.moe_accum.copy_to_host(&mut h).ok();
            save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_moe_accum.npy")), &h, &[new_len, hidden_size]);
        }
        if profile_chunk { gpu.sync(); t_moe += t0.unwrap().elapsed(); }

        // FFN residual.
        if bf16_residual {
            // Sub-step C: fuse FFN-residual + NEXT-layer attn_norm. The MoE
            // output (moe_accum, f32) is added into the bf16 carrier and the
            // result is RMSNorm'd with the NEXT layer's attn_norm weight
            // straight into scratch_bf16 — which the next iteration consumes
            // as its (already-normed) attn input (top-of-layer norm skipped
            // for il>0). The LAST layer has no next attn_norm: just add
            // moe_accum into the carrier and materialize f32 hidden for the
            // post-loop final output_norm + LM head.
            let is_last = il + 1 >= weights.n_layers;
            if is_last {
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_f32_add_to_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.moe_accum.as_ptr(), n as i32,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: FFN residual (bf16 add, last) layer {il}")); }
                // Materialize f32 hidden for the final output_norm + LM head
                // path below (reads buf.hidden). Only matters on the final
                // chunk; non-final chunks skip the LM head but the carrier is
                // re-seeded from the f32 embedding next chunk so this is cheap
                // and harmless either way.
                bf16_act::bf16_to_f32(buf.hidden_bf16.as_ref().unwrap(), &buf.hidden, n);
            } else {
                // Next layer's attn_norm weight. Resident in weights.layers
                // for the primary (32K resident gpu_cache) path; fall back to
                // an on-demand load for the streaming case (kept alive for the
                // in-order kernel enqueue below).
                let next_owned;
                let next_norm_ptr = if il + 1 < weights.layers.len() {
                    weights.layers[il + 1].attn_norm.as_ptr()
                } else {
                    next_owned = weights.load_layer(il + 1, gpu)?;
                    next_owned.attn_norm.as_ptr()
                };
                let rc = unsafe {
                    laiath_kernels::elementwise_q4_0::laiath_fused_f32_add_rms_norm_bf16(
                        buf.hidden_bf16.as_ref().unwrap().as_mut_ptr(),
                        buf.moe_accum.as_ptr(),
                        next_norm_ptr,
                        buf.scratch_bf16.as_ref().unwrap().as_mut_ptr(),
                        new_len as i32, hidden_size as i32, eps,
                    )
                };
                if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: fused FFN residual + next attn_norm (bf16) layer {il}")); }
            }
        } else {
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: FFN residual layer {il}")); }
        bf16_act::maybe_roundtrip(&buf.hidden, n);
        }

        // DFlash/DSpark hidden extraction (ADR-008 §5.2 risk R4): mirrors the
        // hook in `prefill_with_cache_qwen` (~line 1270) — the radix-hit /
        // chunk-continuation prefill path (this function) previously had NO
        // extraction hook, so a radix HIT produced an empty target_hidden_cat
        // and the draft proposed garbage. Same capture point (immediately
        // after the FFN residual add) as the cold-prefill path. On the
        // bf16_residual carrier, `buf.hidden` (f32) is stale mid-loop for
        // non-last layers — materialize it from the bf16 carrier first (same
        // pattern as the `LAIATH_DUMP_HIDDEN` block below) so the tap always
        // reads the current post-FFN-residual value.
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    if bf16_residual {
                        if let Some(hb) = buf.hidden_bf16.as_ref() {
                            bf16_act::bf16_to_f32(hb, &buf.hidden, n);
                        }
                    }
                    capture_tap_gpu(li, layers.len(), hidden_size, new_len, &buf.hidden);
                }
            }
        });

        // Sub-stage NaN-bisect dump (debug-only): post-FFN-residual carrier for
        // ALL layers. On the fused bf16 path hidden_bf16 holds the result; the
        // non-fused / last-layer path leaves f32 hidden current. Dump both.
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_SUBSTAGE") {
            std::fs::create_dir_all(&dir).ok();
            let conv = |x: u16| f32::from_bits((x as u32) << 16);
            if let Some(hb) = buf.hidden_bf16.as_ref() {
                let mut t = vec![0u16; new_len * hidden_size]; hb.copy_to_host(&mut t).ok();
                let f: Vec<f32> = t.iter().map(|&x| conv(x)).collect();
                save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_postffn_hidden_bf16.npy")), &f, &[new_len, hidden_size]);
            }
            let mut hf = vec![0.0f32; new_len * hidden_size];
            buf.hidden.copy_to_host(&mut hf).ok();
            save_npy(&std::path::Path::new(&dir).join(format!("sub_start{start_pos:06}_l{il:02}_postffn_hidden_f32.npy")), &hf, &[new_len, hidden_size]);
        }

        // R97c: per-layer gpu.sync() removed for chunked prefill. The
        // SYCL queue is in-order, so subsequent layers' kernels naturally
        // serialize behind this layer's work. The sync cost per chunk is
        // ~1ms × 40 layers = 40ms; at chunk_size=512 with 32 chunks it's
        // ~1.3s of pure host idle. Single end-of-prefill sync below
        // (the LM head's copy_to_host serves as implicit sync for the
        // final chunk; for non-final chunks the next chunk's first
        // kernel will block on this chunk's tail anyway).
        // (R57 measured this as 0% wall at seq_len=16412 — but at
        // small chunk seq_len the per-call sync dominates.)

        // Debug: dump per-layer hidden state for layer-by-layer comparison against
        // a reference (paged chunked-resume path). Gated by LAIATH_DUMP_HIDDEN.
        // start_pos is encoded in the filename so multiple chunks of one prompt
        // do not collide (the final <64-token chunk gets its own files).
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN") {
            std::fs::create_dir_all(&dir).ok();
            // In bf16_residual mode buf.hidden (f32) is stale mid-loop; materialize
            // it from the bf16 carrier before reading. In non-fused mode buf.hidden
            // is already current.
            if bf16_residual {
                if let Some(hb) = buf.hidden_bf16.as_ref() {
                    bf16_act::bf16_to_f32(hb, &buf.hidden, n);
                }
            }
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h).ok();
            save_npy(
                &std::path::Path::new(&dir).join(format!("frompos_start{start_pos:06}_layer{il:02}.npy")),
                &h,
                &[new_len, hidden_size],
            );
        }

        // See the cold-prefill loop: dedicated env var, NOT LAIATH_VERBOSE —
        // this block's `gpu.sync()` would otherwise resurrect the per-layer
        // sync R97c deliberately removed from this loop.
        if crate::model::expert_ssd_store::moe_ssd_enabled()
            && laiath_diag::diag_env!("LAIATH_PREFILL_POOL_PROFILE").is_ok()
        {
            gpu.sync();
            let compute_ms = t_compute_start.elapsed().as_millis();
            eprintln!("[prefill-pool] layer={il} chunk_seq_len={new_len} compute_ms={compute_ms}");
        }

        // Task smoe-pruned-v2-wl14-gaps Step 1 (Lever B — real overlap),
        // additive-only: R97c (comment above) deliberately removed this
        // loop's per-layer sync to save ~1.3s of host-idle time on
        // 32K-style multi-chunk requests — that saving stays fully intact
        // when the arena pipeline is off (this whole block is gated on
        // `arena_pipeline_on`). When the pipeline IS on, do the SAME
        // lookahead as the cold-prefill loop: gather + issue the NEXT
        // layer's bulk H2D right after THIS layer's compute kernels were
        // enqueued above. `PrefillSoaPipeline::prepare`'s per-slot `pending`
        // fence (`prefill_soa_arena.rs`) transparently syncs instead of
        // overlapping whenever the target slot isn't proven idle yet, so
        // this is always safe — see that module's doc comment for the exact
        // overlap cadence this produces.
        if arena_pipeline_on {
            let next_il = il + 1;
            prepared_next = if next_il < weights.n_layers
                && weights.prefill_pipeline_fast_path_eligible(next_il, new_len)
            {
                Some((next_il, weights.prepare_prefill_layer_pipelined(next_il, gpu)?))
            } else {
                None
            };
        }
    }
    // R97c: end-of-loop fence ensures session.pos write below races
    // properly with KV-cache writes during the layer loop.
    gpu.sync();
    // Task smoe-pruned-v2-wl14-gaps Step 1 follow-up: unlike the
    // cold-prefill loop above, this loop has no per-layer
    // `layer_from_pipeline`-gated sync (R97c deliberately removed it for
    // chunked prefill) — this single end-of-loop drain is the only point
    // that proves every kernel, including any pipeline slot's reader, has
    // retired. Tell the pipeline so its NEXT `prepare()` call (the next
    // chunk's layer 0, or a later request) can skip a redundant drain.
    // No-op when the flag is off or no pipeline was ever built.
    weights.note_prefill_pipeline_device_idle();

    // R97: when LAIATH_SKIP_LM_HEAD=1 (set by chunked driver for
    // non-final chunks), skip final RMSNorm + LM head + the heavy
    // all_hidden D2H + logits D2H. Saves ~10MB+1MB host transfers and
    // the 5120×151936 vocab matvec per chunk. Only valid when caller
    // doesn't consume the returned logits/hidden_state of this call.
    let skip_lm_head = laiath_diag::diag_env!("LAIATH_SKIP_LM_HEAD").is_ok();
    let (logits_host, last_hidden_out, all_hidden_opt) = if skip_lm_head {
        (Vec::new(), Vec::new(), None)
    } else {
        // Final norm + LM head (last token only).
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                new_len as i32, hidden_size as i32, 1e-6_f32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: final norm failed")); }
        bf16_act::maybe_roundtrip(&buf.scratch, new_len * hidden_size);

        let mut all_hidden = vec![0.0f32; new_len * hidden_size];
        buf.scratch.copy_to_host(&mut all_hidden)?;
        let last_hidden_out = all_hidden[(new_len - 1) * hidden_size..].to_vec();

        let last_offset = ((new_len - 1) * hidden_size) as isize;
        let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
        // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated hidden).
        let last_hidden_ptr = match weights.hadamard.as_ref() {
            Some(h) => crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, last_hidden_ptr, 1, hidden_size, None, gpu)?,
            None => last_hidden_ptr,
        };

        let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
        let rc = unsafe {
            crate::model::utils::quant_matvec_batched_soa_kq(
                weights.output_dtype,
                weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
                last_hidden_ptr, buf.logits.as_mut_ptr(),
                1, weights.vocab_size as i32, hidden_size as i32, gpu,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("prefill_from_pos: LM head failed")); }

        let mut logits_host = vec![0.0f32; weights.vocab_size];
        buf.logits.copy_to_host(&mut logits_host)?;
        (logits_host, last_hidden_out, Some(all_hidden))
    };

    session.pos = total_seq_k;
    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[prefill_from_pos] Done. session.pos={}", session.pos);
    }
    if profile_chunk {
        gpu.sync();
        let total = chunk_t0.unwrap().elapsed();
        eprintln!(
            "[chunk-profile new_len={new_len} start={start_pos}] total={:>7.1}ms moe={:>6.1}ms",
            total.as_millis(),
            t_moe.as_millis(),
        );
        let _ = (t_attn_norm, t_gdn, t_fa, t_residual, t_ffn_norm);
    }
    // GDN bf16 conv-chain substep breakdown (LAIATH_PROFILE_GDN_SUBSTEPS=1).
    if crate::model::layers::gdn::gdn_profile::enabled() {
        let n_gdn = weights.layers.iter()
            .filter(|l| matches!(l.layer_type, crate::model::weights::LayerType::Gdn))
            .count().max(1) as u64;
        crate::model::layers::gdn::gdn_profile::dump(n_gdn);
        crate::model::layers::gdn::gdn_profile::reset_all();
    }

    // R97: cache the ScratchBuffers back into gpu_cache for the next chunk.
    // Sized for new_len; subsequent chunks ≤ new_len reuse without realloc.
    if let Some(gc) = gpu_cache.as_mut() {
        let prev_len = gc.chunked_scratch_seq_len;
        // Only update the cached scratch if (a) it was empty, or (b) we
        // grew the seq_len. In both cases buf is sized for max(prev, new_len).
        if gc.chunked_scratch.is_none() || new_len > prev_len {
            gc.chunked_scratch_seq_len = new_len.max(prev_len);
        }
        gc.chunked_scratch = Some(buf);
    }

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: if skip_lm_head { None } else { Some(last_hidden_out) },
        all_hidden_states: all_hidden_opt,
        next_token: None,
        logprobs: None,
    })
}
