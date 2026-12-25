// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 per-layer forward orchestration (forward + decode + paged variants).
//!
//! Issue #643. Lifted out of `forward_gemma4.rs` (the single-file
//! gemma4 module) into the per-arch `forward/gemma4/` sibling tree.
//! See parent `mod.rs` for the per-layer pipeline diagram.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::weights::{LayerWeights, ModelWeights};
use crate::model::scratch::ScratchBuffers;
use crate::model::layers::{attention_gemma4, dense_mlp, moe_gemma4};
use crate::model::bf16_act;


/// Run a single Gemma 4 decoder-layer forward pass for `seq_len` tokens.
///
/// `window_len`: 0 for FullAttention layers, `sliding_window` for SWA
///   layers. Stage C plumbs this through the SDP dispatch; Stage B.3
///   accepts the parameter but ignores it (works correctly for short
///   prompts where the window doesn't kick in).
///
/// On entry: `buf.hidden` carries the layer's input (post-residual from
///   the previous layer or the embedding).
/// On exit:  `buf.hidden` carries the layer's output (post per-layer
///   scalar, ready for the next layer's `attn_norm`).
pub fn gemma4_layer_forward(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    window_len: i32,
) -> Result<()> {
    // Dispatch to the dump-aware variant. Callers that don't need
    // intermediate dumps just pass `None` for the layer index.
    gemma4_layer_forward_with_idx(layer, weights, buf, seq_len, gpu, window_len, None)
}


/// `gemma4_layer_forward_with_idx`: like `gemma4_layer_forward` but threads
/// an optional `layer_idx` through so per-stage dumps (gated by
/// `LAIATH_DUMP_HIDDEN` + `LAIATH_DUMP_INTERMEDIATES=1`) can be labeled
/// with their layer index. Stage R6 divergence-narrowing per
/// `skills/kernel/vllm_mtp_debug.md` Strategy B.
pub fn gemma4_layer_forward_with_idx(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    window_len: i32,
    layer_idx: Option<usize>,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::weights::LayerType;
    use crate::model::utils::save_npy;

    debug_assert!(
        matches!(layer.layer_type, LayerType::FullAttention | LayerType::SlidingWindow),
        "Gemma 4 expects FA or SWA layers only — got {:?}", layer.layer_type
    );

    let n = seq_len * weights.hidden_size;
    let hidden_size = weights.hidden_size;
    let eps = weights.config.rms_eps;

    // Per-stage dumps for divergence narrowing. Active when both
    // LAIATH_DUMP_INTERMEDIATES=1 AND LAIATH_DUMP_HIDDEN=<dir> are set
    // AND a `layer_idx` was passed in. File naming mirrors vLLM's
    // patch_gemma4_dump.py keys for direct comparison:
    //   post_attn_pre_residual, post_attn, mlp_pre, mlp_post,
    //   moe_pre, moe_post, merged, layer_out_pre_scalar.
    let dump_intermediates = layer_idx.is_some()
        && laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").ok().as_deref() == Some("1")
        && laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").is_ok();
    let dump_dir = if dump_intermediates {
        laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok()
    } else {
        None
    };
    let dump_buf = |buf: &laiath_kernels::gpu::DeviceBuffer<f32>, stage: &str| -> Result<()> {
        if let (Some(dir), Some(il)) = (dump_dir.as_ref(), layer_idx) {
            let mut h = vec![0.0f32; n];
            buf.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("layer{il:02}_{stage}.npy")),
                &h, &[seq_len, hidden_size],
            );
        }
        Ok(())
    };

    // Phase 9 main-per-layer dump (parallel to dump_buf above; independent
    // env so a single LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP=<dir> is sufficient
    // to drive the comparator). Only the layer-level stages whose names
    // appear in the comparator's HF<->LAIATH mapping are written here:
    //   attn_out_pre_post_norm -> L{il}_attn_out.npy
    // (hidden_in / hidden_out are written from prefill_with_cache_gemma4
    //  so the read fires before/after the entire layer including post_attn
    //  norm + MLP + MoE + per-layer scalar.)
    let main_pl_dir: Option<String> = if layer_idx.is_some() {
        laiath_diag::diag_env!("LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP").ok()
    } else {
        None
    };
    let dump_buf_main_pl = |buf: &laiath_kernels::gpu::DeviceBuffer<f32>, out_stage: &str| -> Result<()> {
        if let (Some(dir), Some(il)) = (main_pl_dir.as_ref(), layer_idx) {
            let mut h = vec![0.0f32; n];
            buf.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("L{il}_{out_stage}.npy")),
                &h, &[seq_len, hidden_size],
            );
        }
        Ok(())
    };

    // Phase 9 iter 2: companion helper for intermediate-dim dense-MLP
    // substage buffers (`shared_gate_out`, `shared_up_out`, `shared_act`).
    // Same env gate, but copies `seq_len * intermediate` f32s and labels
    // the npy shape `[seq_len, intermediate]`. Caller passes the right
    // intermediate dim so we don't have to look it up per call.
    let dump_buf_main_pl_inter = |
        buf: &laiath_kernels::gpu::DeviceBuffer<f32>,
        out_stage: &str,
        intermediate: usize,
    | -> Result<()> {
        if let (Some(dir), Some(il)) = (main_pl_dir.as_ref(), layer_idx) {
            let mut h = vec![0.0f32; seq_len * intermediate];
            buf.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("L{il}_{out_stage}.npy")),
                &h, &[seq_len, intermediate],
            );
        }
        Ok(())
    };

    // Per-stage injection diagnostic. When LAIATH_GEMMA4_INJECT_INPUT_DIR is
    // set AND the (layer, stage) combo is selected, overwrite the buffer
    // with vLLM's reference value for that exact intermediate. The dump
    // call above runs FIRST so we still capture LAIATH's natural value to
    // disk for inspection; the injection then replaces the live GPU buffer
    // before any downstream consumer reads it. This isolates a single
    // stage's quantization/numerics error from upstream-drift amplification.
    //
    // Selection:
    //   LAIATH_GEMMA4_INJECT_STAGES (csv): which stage names to inject.
    //     Defaults to empty (no injection) when var unset/empty.
    //   LAIATH_GEMMA4_INJECT_LAYERS (csv): which layer indices to inject
    //     (empty = all layers).
    let inj_dir = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_INPUT_DIR").ok();
    let inj_stages: Vec<String> = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_STAGES")
        .ok().unwrap_or_default()
        .split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    let inj_layers: Vec<usize> = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_LAYERS")
        .ok().unwrap_or_default()
        .split(',').filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<usize>().ok()).collect();
    let inject_buf = |buf: &mut laiath_kernels::gpu::DeviceBuffer<f32>, stage: &str| -> Result<()> {
        let Some(ref dir) = inj_dir else { return Ok(()); };
        let Some(il) = layer_idx else { return Ok(()); };
        if !inj_stages.iter().any(|s| s == stage) { return Ok(()); }
        if !inj_layers.is_empty() && !inj_layers.contains(&il) { return Ok(()); }
        let p = std::path::Path::new(dir).join(format!("layer{il:02}_{stage}.npy"));
        let host = crate::model::utils::load_npy_f32(&p)?;
        if host.len() != n {
            return Err(anyhow::anyhow!(
                "inject layer{il:02}_{stage}: {p:?} has {} f32 vals, expected {n}",
                host.len()
            ));
        }
        buf.copy_from_host(&host)?;
        eprintln!("[gemma4-inject] layer {il} stage {stage} <- {p:?}");
        Ok(())
    };

    // -------------------------------------------------------------------
    // 1. attn_norm(x) → buf.scratch
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn_norm failed (rc={rc})")); }
    dump_buf(&buf.scratch, "attn_norm_out")?;

    // Round 3: populate scratch_bf16 shadow so the Q/K/V projections dispatch
    // the bf16-input oneDNN prefill_dense FFI (skips per-call f32->bf16 staging).
    // Mirrors Qwen forward/qwen/prefill.rs:490.
    bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, seq_len * hidden_size);

    // -------------------------------------------------------------------
    // 2. Plain attention. Reads from buf.scratch, writes to buf.attn_out.
    // -------------------------------------------------------------------
    attention_gemma4::gemma4_attn_forward_with_idx(
        layer, weights, buf, seq_len, gpu, window_len, layer_idx)?;
    dump_buf(&buf.attn_out, "attn_out_pre_post_norm")?;
    // Phase 9 main-per-layer: capture attn block output (post o_proj, pre
    // post_attention_norm, pre residual add). Apples-to-apples partner of
    // HF's Lli_o_proj_out hook output.
    dump_buf_main_pl(&buf.attn_out, "attn_out")?;

    // -------------------------------------------------------------------
    // 3. post_attention_norm(attn_out). In-place into buf.attn_out.
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(), buf.attn_out.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 post_attention_norm failed (rc={rc})")); }
    dump_buf(&buf.attn_out, "post_attn_pre_residual")?;
    inject_buf(&mut buf.attn_out, "post_attn_pre_residual")?;
    // Phase 9 iter 2 main-per-layer: post_attention_norm output.
    dump_buf_main_pl(&buf.attn_out, "post_attn_norm_out")?;

    // -------------------------------------------------------------------
    // 4. attn residual: hidden = hidden + attn_out (in-place into hidden)
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
            n as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn residual add failed (rc={rc})")); }
    dump_buf(&buf.hidden, "post_attn")?;
    inject_buf(&mut buf.hidden, "post_attn")?;
    // Phase 9 iter 2 main-per-layer: post first (attn) residual.
    dump_buf_main_pl(&buf.hidden, "post_attn_residual_out")?;
    // `buf.hidden` is now the post-attn-residual state; this is what feeds
    // BOTH the dense MLP branch and the MoE branch (vLLM's reference uses
    // this same residual-pre-ffn-norm state for both).

    // -------------------------------------------------------------------
    // 5. ffn_norm(hidden) → scratch2 (= input to dense MLP)
    // -------------------------------------------------------------------
    let ffn_norm = layer.ffn_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing ffn_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), ffn_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 ffn_norm failed (rc={rc})")); }
    dump_buf(&buf.scratch2, "mlp_pre")?;
    inject_buf(&mut buf.scratch2, "mlp_pre")?;
    // Phase 9 iter 2 main-per-layer: ffn_norm output (= dense MLP input).
    // HF naming: model.layers.{il}.pre_feedforward_layernorm output.
    dump_buf_main_pl(&buf.scratch2, "pre_ffw_norm_out")?;

    // -------------------------------------------------------------------
    // 6. Dense MLP branch. Writes to buf.shared_down [seq, hidden].
    //    Internal substage buffers (`shared_gate_out`, `shared_up_out`,
    //    `shared_act`) at [seq, intermediate=2112] are left populated and
    //    can be dumped here for HF substage parity (vs Lli_mlp_{gate,up,
    //    act,down}_out hooks).
    // -------------------------------------------------------------------
    dense_mlp::dense_mlp_forward(layer, weights, buf, seq_len, gpu, layer_idx)?;
    dump_buf(&buf.shared_down, "mlp_post")?;
    inject_buf(&mut buf.shared_down, "mlp_post")?;
    // Phase 9 iter 2 main-per-layer: dense MLP substage tensors. The
    // intermediate-dim buffers carry [seq, intermediate]; the down output
    // returns to hidden dim. `mlp_down_out` and the alias `mlp_out` both
    // refer to the same tensor (alias kept for HF-key compat).
    {
        let intermediate = weights.config.gemma4().dense_mlp_intermediate;
        dump_buf_main_pl_inter(&buf.shared_gate_out, "mlp_gate_out", intermediate)?;
        dump_buf_main_pl_inter(&buf.shared_up_out,   "mlp_up_out",   intermediate)?;
        dump_buf_main_pl_inter(&buf.shared_act,      "mlp_act_out",  intermediate)?;
        dump_buf_main_pl(&buf.shared_down, "mlp_down_out")?;
        dump_buf_main_pl(&buf.shared_down, "mlp_out")?;
    }

    // -------------------------------------------------------------------
    // 7. post_ffw_norm_1 on the dense MLP output (in-place into shared_down).
    // -------------------------------------------------------------------
    let post_ffw_norm_1 = layer.post_ffw_norm_1.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing post_ffw_norm_1"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm_1.as_ptr(), buf.shared_down.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 post_ffw_norm_1 failed (rc={rc})")); }
    // Phase 9 iter 2 main-per-layer: post_ffw_norm_1 output.
    dump_buf_main_pl(&buf.shared_down, "post_ffw_norm_1_out")?;

    let g4 = weights.config.gemma4.as_ref().expect("gemma4 config");

    // -------------------------------------------------------------------
    // 8. MoE branch (parallel to dense MLP).
    //    Both branches read the SAME post-attn-residual state (buf.hidden).
    //    We've already overwritten buf.scratch2 with `ffn_norm(hidden)` for
    //    the dense MLP — that's fine because the MoE branch needs
    //    `pre_ffw_norm_2(hidden)`, which it computes itself.
    // -------------------------------------------------------------------
    if g4.enable_moe_block {
        let pre_ffw_norm_2 = layer.pre_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing pre_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), pre_ffw_norm_2.as_ptr(), buf.scratch2.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 pre_ffw_norm_2 failed (rc={rc})")); }
        dump_buf(&buf.scratch2, "moe_pre")?;
        inject_buf(&mut buf.scratch2, "moe_pre")?;
        // Phase 9 iter 2 main-per-layer: pre_ffw_norm_2 output (= MoE input).
        dump_buf_main_pl(&buf.scratch2, "pre_ffw_norm_2_out")?;

        // Run MoE. Router input is the PRE-norm residual (buf.hidden);
        // expert input is the post-pre_ffw_norm_2 hidden state (buf.scratch2).
        // moe_forward_gemma4 writes the weighted-summed output to buf.moe_accum.
        // SSD-offload pool lookups (issue #1172) need a real layer index;
        // `layer_idx` is `None` only from the dump-agnostic `gemma4_layer_forward`
        // wrapper, which has no callers today — `usize::MAX` there fails loudly
        // (bounds check in `Gemma4SlotPool::ensure_resident`/`planes`) instead of
        // silently mis-addressing the pool if that wrapper ever gains a caller.
        moe_gemma4::moe_forward_gemma4(
            layer, layer_idx.unwrap_or(usize::MAX), weights, buf,
            buf.hidden.as_ptr(),
            seq_len, gpu,
        )?;
        dump_buf(&buf.moe_accum, "moe_post")?;
        inject_buf(&mut buf.moe_accum, "moe_post")?;
        // Phase 9 iter 2 main-per-layer: MoE output (post weighted-sum,
        // pre post_ffw_norm_2). Apples-to-apples with HF Lli_moe_out hook.
        dump_buf_main_pl(&buf.moe_accum, "moe_out")?;

        // post_ffw_norm_2 on the MoE output (in-place into moe_accum).
        let post_ffw_norm_2 = layer.post_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing post_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.moe_accum.as_ptr(), post_ffw_norm_2.as_ptr(), buf.moe_accum.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 post_ffw_norm_2 failed (rc={rc})")); }
        // Phase 9 iter 2 main-per-layer: post_ffw_norm_2 output.
        dump_buf_main_pl(&buf.moe_accum, "post_ffw_norm_2_out")?;

        // Parallel merge: shared_down += moe_accum
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.shared_down.as_ptr(), buf.moe_accum.as_ptr(), buf.shared_down.as_mut_ptr(),
                n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 MLP/MoE merge failed (rc={rc})")); }
        dump_buf(&buf.shared_down, "merged")?;
        inject_buf(&mut buf.shared_down, "merged")?;
        // Phase 9 iter 2 main-per-layer: shared_down + moe_accum merge result.
        dump_buf_main_pl(&buf.shared_down, "merged_out")?;
    }

    // -------------------------------------------------------------------
    // 9. post_ffw_norm(merged) — in-place into shared_down.
    // -------------------------------------------------------------------
    let post_ffw_norm = layer.post_ffw_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing post_ffw_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm.as_ptr(), buf.shared_down.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 post_ffw_norm failed (rc={rc})")); }
    // Phase 9 iter 2 main-per-layer: final post_ffw_norm output (in-place
    // into shared_down, fed to the ffn-residual add below).
    dump_buf_main_pl(&buf.shared_down, "post_ffw_norm_out")?;

    // -------------------------------------------------------------------
    // 10. FFN residual: hidden = hidden + post_ffw_norm(merged)
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.shared_down.as_ptr(), buf.hidden.as_mut_ptr(),
            n as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 ffn residual add failed (rc={rc})")); }
    dump_buf(&buf.hidden, "layer_out_pre_scalar")?;
    inject_buf(&mut buf.hidden, "layer_out_pre_scalar")?;
    // Phase 9 iter 2 main-per-layer: post-ffn-residual, pre per-layer scalar.
    // Captures hidden BEFORE the `* layer_scalar` so a regression in the
    // scalar mul is isolable from a regression in the merge/residual.
    dump_buf_main_pl(&buf.hidden, "layer_pre_scalar_out")?;

    // -------------------------------------------------------------------
    // 11. Per-layer scalar: hidden *= layer_scalar (Stage B.2 mul_scalar kernel)
    // -------------------------------------------------------------------
    if let Some(s) = layer.layer_scalar {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), s, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 per-layer scalar mul failed (rc={rc})"
        )); }
    }
    dump_buf(&buf.hidden, "layer_out")?;

    Ok(())
}


/// Single-token decode variant of `gemma4_layer_forward` (Stage C.3).
///
/// Same topology as the prefill driver above but the attention step
/// goes through `gemma4_attn_paged` (paged-KV write + paged decode
/// SDP via `fa_decode_sdp_with_paging`). MoE / dense MLP / scalar are
/// reused (they already handle seq_len=1 correctly post-Stage B.3).
///
/// Now a thin wrapper over the multi-token paged driver
/// `gemma4_layer_paged` (`seq_q = 1`).
#[allow(clippy::too_many_arguments)]
pub fn gemma4_layer_decode(
    layer: &LayerWeights,
    layer_idx: usize,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    pos: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). See
    // `attention_gemma4_decode::gemma4_attn_paged_io` doc for rationale.
    total_pool_blocks: i32,
) -> Result<()> {
    gemma4_layer_paged(
        layer, layer_idx, weights, buf,
        /*seq_q=*/ 1, /*pos_start=*/ pos,
        gpu, window_len,
        k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
        blocks_per_session,
        total_pool_blocks,
        /*skip_first_row_kv_write=*/ false,
    )
}


/// Multi-token paged-KV layer driver. Powers both:
///   * `gemma4_layer_decode` (`seq_q = 1`, `pos_start = session.pos`)
///   * `prefill_from_pos_gemma4` chunked prefill
///     (`seq_q = chunk_len`, `pos_start = absolute first-token position`)
///
/// All intermediate buffers (`buf.hidden`, `buf.scratch`, `buf.attn_out`,
/// `buf.shared_down`, `buf.moe_accum`) are sized for `seq_q` rows; norms /
/// MLP / MoE all already handle batched `seq_len > 1` (post Stage B.3).
/// Attention is paged (reads K/V from pool[0..pos_start), writes new
/// K/V at [pos_start..pos_start+seq_q), runs SDP via the decode-SDP
/// dispatcher which scales to multi-token Q via the scalar fallback).
#[allow(clippy::too_many_arguments)]
pub fn gemma4_layer_paged(
    layer: &LayerWeights,
    layer_idx: usize,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_q: usize,
    pos_start: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). See
    // `attention_gemma4_decode::gemma4_attn_paged_io` doc for rationale.
    total_pool_blocks: i32,
    // #668 ROOT-CAUSE FIX: forwarded to `gemma4_attn_paged` — when `true`,
    // ROW 0's K/V is not written to the pool (the prior PREFILL write is
    // preserved). Set only by the first MTP verify round; `false` for decode
    // and chunked-prefill callers.
    skip_first_row_kv_write: bool,
) -> Result<()> {
    // Thin composition of the two Lever C halves (2026-07, full-seq MoE
    // batching Increment 0) — see `gemma4_attn_paged_chunk` /
    // `gemma4_mlp_moe_fullseq`.
    //
    // Fix #2: at seq_q==1 (decode/single-token verify), re-fuse the
    // attn-residual-add with ffn_norm across the split seam so decode keeps
    // the pre-split fused-kernel launch count. `gemma4_attn_paged_chunk` is
    // told to stop right after post_attention_norm (leaving `buf.hidden`
    // pre-residual and `buf.attn_out` holding the norm output); the fused
    // kernel below then does `hidden += attn_out` AND `ffn_norm(hidden) ->
    // scratch2` in one launch — bit-identical to the separate add+norm
    // calls (same primitive already used for the step 8b+9 merge below).
    // `gemma4_mlp_moe_fullseq` is told to skip its own (now redundant)
    // ffn_norm step. For seq_q > 1 (chunked prefill / batched verify) the
    // seam stays a plain unfused add + norm, same as before this fix.
    if seq_q == 1 {
        gemma4_attn_paged_chunk(
            layer, weights, buf, seq_q, pos_start, gpu, window_len,
            k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
            blocks_per_session, total_pool_blocks, skip_first_row_kv_write,
            /*skip_attn_residual=*/ true,
        )?;

        use laiath_kernels::elementwise_q4_0 as elementwise;
        let ffn_norm = layer.ffn_norm.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 layer missing ffn_norm"))?;
        let eps = weights.config.rms_eps;
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32(
                buf.hidden.as_mut_ptr(), buf.attn_out.as_ptr(), ffn_norm.as_ptr(),
                buf.scratch2.as_mut_ptr(),
                seq_q as i32, weights.hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 decode fused attn-residual+ffn_norm failed (rc={rc})"
        )); }

        gemma4_mlp_moe_fullseq(layer, layer_idx, weights, buf, seq_q, gpu, /*skip_ffn_norm=*/ true)
    } else {
        gemma4_attn_paged_chunk(
            layer, weights, buf, seq_q, pos_start, gpu, window_len,
            k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
            blocks_per_session, total_pool_blocks, skip_first_row_kv_write,
            /*skip_attn_residual=*/ false,
        )?;
        gemma4_mlp_moe_fullseq(layer, layer_idx, weights, buf, seq_q, gpu, /*skip_ffn_norm=*/ false)
    }
}

/// Attention half of `gemma4_layer_paged` (Lever C split, Increment 0):
/// attn_norm → paged attention → post_attention_norm → attn residual.
/// Leaves `buf.hidden` holding the post-attn-residual stream (input to
/// `gemma4_mlp_moe_fullseq`'s ffn_norm).
///
/// `buf.hidden`/`buf.scratch`/`buf.attn_out` are `seq_q`-row buffers (row 0
/// convention) — unchanged from `gemma4_layer_paged`'s prior body, so
/// existing chunk-sized-`ScratchBuffers` callers (decode, chunked prefill,
/// batched verify) are unaffected.
#[allow(clippy::too_many_arguments)]
pub fn gemma4_attn_paged_chunk(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_q: usize,
    pos_start: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    total_pool_blocks: i32,
    skip_first_row_kv_write: bool,
    // Fix #2: when `true`, skip the attn-residual add below — the caller
    // (decode via `gemma4_layer_paged`) instead fuses it with the next
    // stage's ffn_norm in a single kernel launch. `buf.hidden` is left
    // pre-residual and `buf.attn_out` holds the post_attention_norm output
    // for the caller to consume. `false` preserves this function's prior
    // self-contained behavior (used by chunked prefill / batched verify).
    skip_attn_residual: bool,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::layers::attention_gemma4_decode;
    use crate::model::weights::LayerType;

    debug_assert!(
        matches!(layer.layer_type, LayerType::FullAttention | LayerType::SlidingWindow),
        "Gemma 4 expects FA or SWA layers only — got {:?}", layer.layer_type
    );

    let seq_len = seq_q;
    let n = seq_len * weights.hidden_size;
    let hidden_size = weights.hidden_size;
    let eps = weights.config.rms_eps;

    let rms_norm = |x: *const f32, w: *const f32, dst: *mut f32, nrows: i32, ncols: i32| -> i32 {
        if seq_len == 1 {
            unsafe { elementwise::laiath_esimd_rms_norm_mt(x, w, dst, nrows, ncols, eps) }
        } else {
            unsafe { elementwise::laiath_esimd_rms_norm(x, w, dst, nrows, ncols, eps) }
        }
    };

    // 1. attn_norm(x) → buf.scratch
    let rc = rms_norm(
        buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
        seq_len as i32, hidden_size as i32,
    );
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged attn_norm failed (rc={rc})")); }

    if seq_len > 1 {
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, seq_len * hidden_size);
    }

    // 2. Paged attention: paged K/V write at [pos_start..pos_start+seq_q),
    //    then paged SDP attending [0..pos_start+seq_q).
    attention_gemma4_decode::gemma4_attn_paged(
        layer, weights, buf, seq_q, pos_start, gpu, window_len,
        k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
        blocks_per_session, total_pool_blocks, skip_first_row_kv_write,
    )?;

    // 3. post_attention_norm(attn_out) — in-place into buf.attn_out.
    let rc = rms_norm(
        buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(), buf.attn_out.as_mut_ptr(),
        seq_len as i32, hidden_size as i32,
    );
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode post_attention_norm failed (rc={rc})")); }

    // 4. attn residual: hidden = hidden + attn_out. Skipped when
    //    `skip_attn_residual` — the caller fuses this add with the next
    //    stage's ffn_norm into one kernel launch instead (see
    //    `gemma4_layer_paged`).
    if !skip_attn_residual {
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
                n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode attn residual add failed (rc={rc})")); }
    }

    Ok(())
}

/// MLP/MoE half of `gemma4_layer_paged` (Lever C split, Increment 0):
/// ffn_norm → dense MLP → MoE branch → merges → post_ffw_norm → FFN
/// residual → per-layer scalar. Reads/writes `buf.hidden` in place.
///
/// `seq_len` is the row count of `buf.hidden`/`buf.scratch2`/
/// `buf.shared_down`/`buf.moe_accum` etc. — for the chunked callers this is
/// `seq_q` (unchanged); for `prefill_fullseq_moe_gemma4` this is the FULL
/// prefill length (the MoE/MLP full-seq batching this split enables).
pub fn gemma4_mlp_moe_fullseq(
    layer: &LayerWeights,
    layer_idx: usize,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    // Fix #2: when `true`, skip the ffn_norm step below — the caller
    // (decode via `gemma4_layer_paged`) already computed `ffn_norm(hidden)`
    // into `buf.scratch2` as part of a fused attn-residual+ffn_norm launch
    // that also applied the attn residual to `buf.hidden`. `false`
    // preserves this function's prior self-contained behavior (used by
    // chunked prefill / batched verify / the full-seq MoE entry).
    skip_ffn_norm: bool,
) -> Result<()> {
    // Composed of the two Lever C 32K-unblock halves below, run
    // back-to-back on the SAME `buf` — byte-identical to this function's
    // prior monolithic body. `prefill_fullseq_moe_gemma4` instead calls the
    // two halves on DIFFERENT buffers (dense-MLP half per-chunk on
    // `chunk_buf`, MoE-tail half once per layer on the full-seq `buf`).
    gemma4_dense_mlp_chunk(layer, weights, buf, seq_len, gpu, skip_ffn_norm)?;
    gemma4_moe_merge_tail(layer, layer_idx, weights, buf, seq_len, gpu)
}

/// Dense-MLP half of `gemma4_mlp_moe_fullseq` (Lever C 32K-unblock split):
/// ffn_norm → dense MLP → post_ffw_norm_1. Writes `buf.shared_down`.
/// Reads/writes only `buf.hidden` (read-only here), `buf.scratch2`, and the
/// dense-MLP transient buffers (`shared_gate_out/up_out/act`) — none of
/// which the MoE tail below touches, so this half can run against a
/// chunk-capacity `ScratchBuffers` distinct from the one the MoE tail uses.
pub(crate) fn gemma4_dense_mlp_chunk(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    skip_ffn_norm: bool,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let eps = weights.config.rms_eps;

    let rms_norm = |x: *const f32, w: *const f32, dst: *mut f32, nrows: i32, ncols: i32| -> i32 {
        if seq_len == 1 {
            unsafe { elementwise::laiath_esimd_rms_norm_mt(x, w, dst, nrows, ncols, eps) }
        } else {
            unsafe { elementwise::laiath_esimd_rms_norm(x, w, dst, nrows, ncols, eps) }
        }
    };

    // 5. ffn_norm(hidden) → scratch2. Skipped when the caller already fused
    //    this into the preceding attn-residual add (decode fast path).
    if !skip_ffn_norm {
        let ffn_norm = layer.ffn_norm.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing ffn_norm"))?;
        let rc = rms_norm(
            buf.hidden.as_ptr(), ffn_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
            seq_len as i32, hidden_size as i32,
        );
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode ffn_norm failed (rc={rc})")); }
    }

    // 6. Dense MLP. Writes buf.shared_down [seq_len, hidden].
    use crate::model::layers::dense_mlp;
    dense_mlp::dense_mlp_forward(layer, weights, buf, seq_len, gpu, None)?;

    // 7. post_ffw_norm_1 on the dense MLP output.
    let post_ffw_norm_1 = layer.post_ffw_norm_1.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing post_ffw_norm_1"))?;
    let rc = rms_norm(
        buf.shared_down.as_ptr(), post_ffw_norm_1.as_ptr(), buf.shared_down.as_mut_ptr(),
        seq_len as i32, hidden_size as i32,
    );
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode post_ffw_norm_1 failed (rc={rc})")); }

    Ok(())
}

/// MoE-tail half of `gemma4_mlp_moe_fullseq` (Lever C 32K-unblock split):
/// pre_ffw_norm_2 → MoE → merge with `buf.shared_down` (already populated by
/// `gemma4_dense_mlp_chunk`, chunk-by-chunk, before this runs) → post_ffw_norm
/// → FFN residual → per-layer scalar. Reads/writes `buf.hidden` in place.
pub(crate) fn gemma4_moe_merge_tail(
    layer: &LayerWeights,
    layer_idx: usize,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let n = seq_len * weights.hidden_size;
    let hidden_size = weights.hidden_size;
    let eps = weights.config.rms_eps;

    let rms_norm = |x: *const f32, w: *const f32, dst: *mut f32, nrows: i32, ncols: i32| -> i32 {
        if seq_len == 1 {
            unsafe { elementwise::laiath_esimd_rms_norm_mt(x, w, dst, nrows, ncols, eps) }
        } else {
            unsafe { elementwise::laiath_esimd_rms_norm(x, w, dst, nrows, ncols, eps) }
        }
    };

    // R2 fused residual-add + RMSNorm (decode only). One launch for
    //   hidden[i] += addend[i] (stored back); normed[i] = rms(hidden)*weight.
    // Bit-identical to `laiath_esimd_add(hidden, addend, hidden)` then
    // `laiath_esimd_rms_norm_mt(hidden, weight, normed)`. `normed` may alias
    // `hidden` (in-place fuse site). Only valid at seq_len==1 (nrows=1) where
    // the standalone norm already routes to the `_mt` SLM-reduce kernel.
    // (This fuse no longer spans the attn/mlp split boundary — see
    // `gemma4_attn_paged_chunk` — it is used only for the step 8b+9 merge
    // below, which is entirely within this half.)
    let fused_add_rms_norm =
        |hidden: *mut f32, addend: *const f32, weight: *const f32, normed: *mut f32| -> i32 {
            unsafe {
                elementwise::laiath_esimd_fused_add_rms_norm_f32(
                    hidden, addend, weight, normed,
                    seq_len as i32, hidden_size as i32, eps,
                )
            }
        };

    let g4 = weights.config.gemma4.as_ref().expect("gemma4 config");

    // 8. MoE branch.
    if g4.enable_moe_block {
        use crate::model::layers::moe_gemma4;

        let pre_ffw_norm_2 = layer.pre_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing pre_ffw_norm_2"))?;
        let rc = rms_norm(
            buf.hidden.as_ptr(), pre_ffw_norm_2.as_ptr(), buf.scratch2.as_mut_ptr(),
            seq_len as i32, hidden_size as i32,
        );
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode pre_ffw_norm_2 failed (rc={rc})")); }

        moe_gemma4::moe_forward_gemma4(
            layer, layer_idx, weights, buf,
            buf.hidden.as_ptr(),
            seq_len, gpu,
        )?;

        let post_ffw_norm_2 = layer.post_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing post_ffw_norm_2"))?;
        let rc = rms_norm(
            buf.moe_accum.as_ptr(), post_ffw_norm_2.as_ptr(), buf.moe_accum.as_mut_ptr(),
            seq_len as i32, hidden_size as i32,
        );
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode post_ffw_norm_2 failed (rc={rc})")); }

        // 8b+9. MLP/MoE merge + post_ffw_norm. At decode (seq_len==1) fuse into
        //        ONE launch: shared_down += moe_accum (stored back) then
        //        shared_down = rms(shared_down) * post_ffw_norm (in-place,
        //        normed aliases hidden). This consumes step 9 below, so it is
        //        skipped when this branch ran. Prefill keeps the separate add.
        if seq_len == 1 {
            let post_ffw_norm = layer.post_ffw_norm.as_ref()
                .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing post_ffw_norm"))?;
            let rc = fused_add_rms_norm(
                buf.shared_down.as_mut_ptr(), buf.moe_accum.as_ptr(),
                post_ffw_norm.as_ptr(), buf.shared_down.as_mut_ptr(),
            );
            if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode fused MLP/MoE-merge+post_ffw_norm failed (rc={rc})")); }
        } else {
            let rc = unsafe {
                elementwise::laiath_esimd_add(
                    buf.shared_down.as_ptr(), buf.moe_accum.as_ptr(), buf.shared_down.as_mut_ptr(),
                    n as i32,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode MLP/MoE merge failed (rc={rc})")); }
        }
    }

    // 9. post_ffw_norm. At decode with MoE enabled this was already fused into
    //    the step-8b merge above; run the standalone norm only when that fuse
    //    did NOT apply (prefill, or a dense layer with MoE disabled).
    if !(seq_len == 1 && g4.enable_moe_block) {
        let post_ffw_norm = layer.post_ffw_norm.as_ref()
            .ok_or_else(|| anyhow::anyhow!("Gemma4 decode layer missing post_ffw_norm"))?;
        let rc = rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm.as_ptr(), buf.shared_down.as_mut_ptr(),
            seq_len as i32, hidden_size as i32,
        );
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode post_ffw_norm failed (rc={rc})")); }
    }

    // 10. FFN residual.
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.shared_down.as_ptr(), buf.hidden.as_mut_ptr(),
            n as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode ffn residual add failed (rc={rc})")); }

    // 11. Per-layer scalar.
    if let Some(s) = layer.layer_scalar {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), s, n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 decode per-layer scalar mul failed (rc={rc})"
        )); }
    }

    Ok(())
}
