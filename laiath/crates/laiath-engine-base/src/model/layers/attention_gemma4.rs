// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Plain attention component for Gemma 4.
//!
//! Sibling to `attention.rs` (which holds the Qwen3.5/3.6 FA path).
//! Differences vs. Qwen FA:
//!   - NO fused Q+gate projection / sigmoid-gate-mul.
//!     Gemma's `attn_q.weight` is shaped `[hidden, n_q*head_dim]`
//!     (no gate dim); Qwen's is `[hidden, n_q*head_dim*2]` (Q+gate
//!     interleaved).
//!   - Reads RoPE params per-layer via
//!     `weights.config.rope.for_layer(layer.layer_type)` — SWA layers
//!     get `theta=10_000, n_rot=256` and FA layers get
//!     `theta=1_000_000, n_rot=512` (from the GGUF's
//!     `gemma4.rope.dimension_count` / `_swa` keys).
//!   - Q/K-norm before RoPE (same as Qwen3.6 FA via
//!     `laiath_esimd_rms_norm`).
//!   - Per-layer `head_dim` and `n_kv_heads` come from `LayerWeights`,
//!     NOT from the model-global `weights.head_dim`. (SWA: 256/8;
//!     FA: 512/2.)
//!
//! Stage B.3 ships the prefill path (multi-token, in-buffer SDP). Decode
//! through the paged pool reuses `attention::fa_decode_sdp_with_paging`
//! once Stage C lands the `window_len` argument; for now the SWA layers
//! work correctly only when seq_pos < sliding_window (long-context
//! windowing is Stage C scope).

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use super::super::weights::{FaWeights, LayerWeights, ModelWeights};
use super::super::forward::{ScratchBuffers, quant_matvec};
use super::super::forward::gemma4::prefill_dense_m_bucket;
use super::super::utils::{
    quant_matvec_batched_soa_kq, quant_matvec_batched_soa_kq_bf16in, has_bf16_matvec_input,
    quant_matvec_bf16in,
};

/// Gemma 4 plain-attention forward pass for `seq_len` tokens; threads `layer_idx` for the per-substage
/// dump + injection diagnostic path. When LAIATH_DUMP_INTERMEDIATES=1 +
/// LAIATH_DUMP_HIDDEN=<dir> are set, dumps `layer{NN}_attn_*.npy` files
/// (one per substage). When LAIATH_GEMMA4_INJECT_STAGES contains an
/// `attn_*` name AND LAIATH_GEMMA4_INJECT_INPUT_DIR is set, overwrites
/// the corresponding GPU buffer with vLLM reference data after the
/// natural dump runs (mirrors the layer-level inject_buf in forward_gemma4).
pub(crate) fn gemma4_attn_forward_with_idx(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_len: usize,
    gpu: &GpuDevice,
    window_len: i32,
    layer_idx: Option<usize>,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::attention;

    let fa = layer.fa.as_ref().expect("Gemma attn layer must have FaWeights");

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    // Per-layer head shape (SWA: 256/8, FA: 512/2 for Gemma 4 26B-A4B).
    let head_dim = layer.head_dim;
    let n_kv = layer.n_kv_heads;

    // -------------------------------------------------------------------
    // Diagnostic plumbing: per-substage dump + injection. Mirrors the
    // closure-style helpers used in `forward_gemma4.rs` but scoped here so
    // we can hook every projection / norm / RoPE / SDP boundary.
    // -------------------------------------------------------------------
    let dump_dir = if layer_idx.is_some()
        && laiath_diag::diag_env!("LAIATH_DUMP_INTERMEDIATES").ok().as_deref() == Some("1")
    {
        laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok()
    } else {
        None
    };
    // Phase 9 main-per-layer dump (parallel scheme). Env-gated independently
    // of LAIATH_DUMP_INTERMEDIATES so the comparator can use either layout
    // (existing layer{NN}_attn_* or new L{i}_*) without one polluting the
    // other. Filenames: L{il}_q_proj_out.npy, L{il}_q_norm_out.npy,
    // L{il}_q_rope_out.npy, L{il}_k_proj_out.npy, L{il}_k_norm_out.npy,
    // L{il}_k_rope_out.npy, L{il}_v_norm_out.npy. (attn_out is written by
    // the layer-level forward AFTER this function returns — gemma4_layer_
    // forward_with_idx owns that boundary.)
    let main_pl_dir: Option<String> = if layer_idx.is_some() {
        laiath_diag::diag_env!("LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP").ok()
    } else {
        None
    };
    let inj_dir = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_INPUT_DIR").ok();
    let inj_stages: Vec<String> = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_STAGES")
        .ok().unwrap_or_default()
        .split(',').filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    let inj_layers: Vec<usize> = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_LAYERS")
        .ok().unwrap_or_default()
        .split(',').filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<usize>().ok()).collect();

    let dump_named = |buf_dev: &laiath_kernels::gpu::DeviceBuffer<f32>,
                      stage: &str, n_elem: usize, shape: &[usize]| -> Result<()> {
        if let (Some(dir), Some(il)) = (dump_dir.as_ref(), layer_idx) {
            let mut h = vec![0.0f32; n_elem];
            buf_dev.copy_to_host(&mut h)?;
            crate::model::utils::save_npy(
                &std::path::Path::new(dir).join(format!("layer{il:02}_{stage}.npy")),
                &h, shape,
            );
        }
        // Phase 9 main-per-layer parallel write. Maps the substage names
        // expected by the existing dump_named call sites to the L{il}_*
        // filenames the cosine-staircase comparator wants:
        //   attn_q_proj  -> L{il}_q_proj_out.npy
        //   attn_q_norm  -> L{il}_q_norm_out.npy
        //   attn_q_rope  -> L{il}_q_rope_out.npy
        //   attn_k_proj  -> L{il}_k_proj_out.npy
        //   attn_k_norm  -> L{il}_k_norm_out.npy
        //   attn_k_rope  -> L{il}_k_rope_out.npy
        //   attn_v_norm  -> L{il}_v_norm_out.npy
        // Other stages (attn_input, attn_v_proj, attn_sdp_out, attn_o_proj)
        // are skipped here: attn_o_proj is the same buffer the layer-level
        // dump captures as L{il}_attn_out, the others are not in the plan
        // mapping table.
        if let (Some(dir), Some(il)) = (main_pl_dir.as_ref(), layer_idx) {
            let mapped: Option<&str> = match stage {
                "attn_q_proj" => Some("q_proj_out"),
                "attn_q_norm" => Some("q_norm_out"),
                "attn_q_rope" => Some("q_rope_out"),
                "attn_k_proj" => Some("k_proj_out"),
                "attn_k_norm" => Some("k_norm_out"),
                "attn_k_rope" => Some("k_rope_out"),
                "attn_v_norm" => Some("v_norm_out"),
                _ => None,
            };
            if let Some(out_stage) = mapped {
                let mut h = vec![0.0f32; n_elem];
                buf_dev.copy_to_host(&mut h)?;
                crate::model::utils::save_npy(
                    &std::path::Path::new(dir).join(format!("L{il}_{out_stage}.npy")),
                    &h, shape,
                );
            }
        }
        Ok(())
    };
    let inject_named = |buf_dev: &mut laiath_kernels::gpu::DeviceBuffer<f32>,
                        stage: &str, n_elem: usize| -> Result<()> {
        let Some(ref dir) = inj_dir else { return Ok(()); };
        let Some(il) = layer_idx else { return Ok(()); };
        if !inj_stages.iter().any(|s| s == stage) { return Ok(()); }
        if !inj_layers.is_empty() && !inj_layers.contains(&il) { return Ok(()); }
        let p = std::path::Path::new(dir).join(format!("layer{il:02}_{stage}.npy"));
        let host = crate::model::utils::load_npy_f32(&p)?;
        if host.len() != n_elem {
            return Err(anyhow::anyhow!(
                "inject layer{il:02}_{stage}: {p:?} has {} f32 vals, expected {n_elem}",
                host.len()
            ));
        }
        buf_dev.copy_from_host(&host)?;
        eprintln!("[gemma4-attn-inject] layer {il} stage {stage} <- {p:?}");
        Ok(())
    };

    let q_n = seq_len * n_heads * head_dim;
    let kv_n = seq_len * n_kv * head_dim;

    let normed_ptr = buf.scratch.as_ptr();
    let scratch_bf16_in = buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16);
    let q_dim = n_heads * head_dim;       // 4096 (SWA) / 8192 (FA)
    let k_dim = n_kv * head_dim;          // 2048 (SWA) /  1024 (FA)
    let v_dim = n_kv * head_dim;          // same as k_dim

    // Dump the attention block input (= rms_norm(x, attn_norm)). This is the
    // input the Q/K/V projections see; useful as the upstream baseline.
    dump_named(&buf.scratch, "attn_input", seq_len * hidden_size,
        &[seq_len, hidden_size])?;

    // -------------------------------------------------------------------
    // 1. Q projection (PLAIN — no fused gate). hidden -> [seq, q_dim].
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_q_dtype, fa.attn_q.as_ptr(),
            &fa.attn_q_soa, &fa.attn_q_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_q.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn Q projection failed (rc={rc})")); }
    dump_named(&buf.fa_q, "attn_q_proj", q_n, &[seq_len, n_heads, head_dim])?;
    inject_named(&mut buf.fa_q, "attn_q_proj", q_n)?;

    // -------------------------------------------------------------------
    // 2. K projection. hidden -> [seq, n_kv, head_dim].
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_k_dtype, fa.attn_k.as_ptr(),
            &fa.attn_k_soa, &fa.attn_k_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_k.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32, k_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn K projection failed (rc={rc})")); }
    dump_named(&buf.fa_k, "attn_k_proj", kv_n, &[seq_len, n_kv, head_dim])?;
    inject_named(&mut buf.fa_k, "attn_k_proj", kv_n)?;

    // -------------------------------------------------------------------
    // 3. V projection. For Gemma 4 FA layers with k_eq_v, the loader
    //    populated `fa.attn_v` from a second read of `attn_k.weight`'s
    //    bytes — forward path is uniform (no aliasing trick).
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_v_dtype, fa.attn_v.as_ptr(),
            &fa.attn_v_soa, &fa.attn_v_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_v.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32, v_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn V projection failed (rc={rc})")); }
    dump_named(&buf.fa_v, "attn_v_proj", kv_n, &[seq_len, n_kv, head_dim])?;
    inject_named(&mut buf.fa_v, "attn_v_proj", kv_n)?;

    // -------------------------------------------------------------------
    // 4. Q-norm per head. Treat [seq*n_heads, head_dim] with attn_q_norm
    //    [head_dim] weight (same shape as Qwen3.6 — re-uses the existing
    //    laiath_esimd_rms_norm kernel).
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
            (seq_len * n_heads) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 Q norm failed (rc={rc})")); }
    dump_named(&buf.fa_q, "attn_q_norm", q_n, &[seq_len, n_heads, head_dim])?;
    inject_named(&mut buf.fa_q, "attn_q_norm", q_n)?;

    // 5. K-norm per head.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
            (seq_len * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 K norm failed (rc={rc})")); }
    dump_named(&buf.fa_k, "attn_k_norm", kv_n, &[seq_len, n_kv, head_dim])?;
    inject_named(&mut buf.fa_k, "attn_k_norm", kv_n)?;

    // 5b. V-norm per head — Gemma 4 SPECIFIC. vLLM:
    //   self.v_norm = RMSNorm(self.head_dim, eps=..., has_weight=False)
    //   v = v_norm(v)  # pure normalization, no learnable scale
    // Implemented as `rms_norm` with a unit-1 weight buffer (since LAIATH's
    // kernel always multiplies by `weight`). Reuse `buf.fa_alpha_ones` (the
    // [n_heads, max_head_dim] all-1.0 scratch primed by ensure_fa_bf16) to
    // avoid a per-layer gpu.alloc + H2D — that allocation was a 30× bubble
    // on prefill. We only consume the first `head_dim` elements; sized
    // envelope-style for the larger of SWA/FA head_dims.
    buf.ensure_fa_bf16(gpu, seq_len, weights)?;
    let v_norm_ones_ptr = buf.fa_alpha_ones.as_ref()
        .expect("ensure_fa_bf16 must populate fa_alpha_ones")
        .as_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_v.as_ptr(), v_norm_ones_ptr, buf.fa_v.as_mut_ptr(),
            (seq_len * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 V norm failed (rc={rc})")); }
    dump_named(&buf.fa_v, "attn_v_norm", kv_n, &[seq_len, n_kv, head_dim])?;
    inject_named(&mut buf.fa_v, "attn_v_norm", kv_n)?;

    // -------------------------------------------------------------------
    // 6. RoPE.
    //
    // SWA layers (head_dim=256, n_rot=256, full rotation): standard NeoX
    //   RoPE via `laiath_rope_neox`. Pair (i, i+128), denominator 256.
    //
    // FA layers (head_dim=512, n_rot=128 = head_dim/4 from
    //   partial_rotary_factor=0.25): vLLM Gemma4RotaryEmbedding uses
    //   "proportional" pairing with partner = head_dim/2 = 256 and
    //   denominator = head_dim = 512, plus identity rotation for the
    //   non-rotated 384 dims. Standard `laiath_rope_neox` with n_rot=128
    //   would pair (i, i+64) and use denominator 128 — doesn't match.
    //   Dispatch to `laiath_rope_neox_proportional` for FA layers.
    // -------------------------------------------------------------------
    let rope = weights.config.rope.for_layer(layer.layer_type);
    let n_rot = rope.dim_count as i32;
    let theta_base = rope.theta_base;
    let use_proportional = (n_rot as usize) < head_dim;

    let rope_q_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_q_rc != 0 { return Err(anyhow::anyhow!(
        "Gemma4 Q RoPE failed (rc={rope_q_rc}, proportional={use_proportional})"
    )); }
    dump_named(&buf.fa_q, "attn_q_rope", q_n, &[seq_len, n_heads, head_dim])?;
    inject_named(&mut buf.fa_q, "attn_q_rope", q_n)?;

    let rope_k_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(),
                seq_len as i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_k_rc != 0 { return Err(anyhow::anyhow!(
        "Gemma4 K RoPE failed (rc={rope_k_rc}, proportional={use_proportional})"
    )); }
    dump_named(&buf.fa_k, "attn_k_rope", kv_n, &[seq_len, n_kv, head_dim])?;
    inject_named(&mut buf.fa_k, "attn_k_rope", kv_n)?;

    // R6 debug: dump post-RoPE Q if requested, plus a marker file naming
    // which RoPE path took. We don't have layer_idx here, so always
    // overwrite the same "postrope_q.npy" — caller is responsible for
    // setting LAIATH_GEMMA4_DEBUG_DUMP_DIR + LAIATH_GEMMA4_DEBUG_LAYER_IDX
    // and only invoking the desired layer.
    if laiath_diag::diag_env!("LAIATH_GEMMA4_RAW_DUMP").ok().as_deref() == Some("1") {
        if let Ok(dir) = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN") {
            // Write a marker file so we know which arm fired.
            let _ = std::fs::write(
                std::path::Path::new(&dir).join("rope_dispatch.txt"),
                format!("use_proportional={} n_rot={} head_dim={} theta={}\n",
                        use_proportional, n_rot, head_dim, theta_base),
            );
        }
    }

    // -------------------------------------------------------------------
    // 7. SDP attention. Prefill: in-buffer SDP over [0, seq_len).
    //    Decode/cache integration lands when prefill_with_cache is wired.
    //    For now this matches Qwen3.6's prefill SDP dispatch ladder
    //    (bf16-HD=256 for seq>256+HD=256, DPAS for 64≤seq≤256, scalar).
    //
    //    SWA layers should ALSO restrict the score matrix to a band of
    //    width window_len (Stage C); for prefill of seq_len <= window_len
    //    the band is the same as causal-only, so prefill works correctly
    //    on short prompts without Stage C.
    //
    //    Scale: Gemma 4 uses 1.0, NOT 1/sqrt(head_dim). vLLM
    //    `Gemma4Attention.__init__` sets `self.scaling = 1.0` with
    //    comment "Gemma4 uses scaling=1.0. Q/K norms with learnable
    //    weights handle scaling implicitly." The Q-norm weight (1.0234)
    //    plus K-norm weight (0.1221) effectively folds the scale into
    //    the projections.
    // -------------------------------------------------------------------
    let scale = 1.0f32;
    let use_bf16_hd256 = seq_len > 256
        && head_dim == 256
        && laiath_diag::diag_env!("LAIATH_FORCE_SCALAR_SDP").is_err();

    let rc = if use_bf16_hd256 {
        // Convert Q/K/V f32 -> bf16, run bf16 HD=256 causal kernel,
        // convert O back. (Mirrors Qwen3.6 FA prefill path exactly.)
        buf.ensure_fa_bf16(gpu, seq_len, weights)?;
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_q.as_ptr(),
                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_heads * head_dim) as i32,
            );
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_k.as_ptr(),
                buf.fa_kbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_kv * head_dim) as i32,
            );
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_v.as_ptr(),
                buf.fa_vbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_len * n_kv * head_dim) as i32,
            );
        }
        // SWA layers (window_len > 0) route through the band-mask kernel
        // (Stage C.5). FA layers (window_len = 0) use the existing causal
        // kernel. For seq_len ≤ window_len the band_swa kernel is bit-exact
        // with _causal (lower-bound mask never fires); routing through the
        // band kernel anyway keeps the dispatch shape uniform across SWA/FA.
        let rc = if window_len > 0 {
            unsafe {
                attention::laiath_esimd_sdp_hd256_bf16_band_swa(
                    buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_kbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_vbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                    buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                    seq_len as i32, seq_len as i32,
                    n_heads as i32, n_kv as i32,
                    1, /* causal */
                    window_len,
                )
            }
        } else {
            unsafe {
                attention::laiath_esimd_sdp_hd256_bf16_causal(
                    buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_kbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_vbf16.as_ref().unwrap().as_ptr(),
                    buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                    buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                    seq_len as i32, seq_len as i32,
                    n_heads as i32, n_kv as i32,
                    1, /* causal */
                )
            }
        };
        if rc == 0 {
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                    buf.fa_out.as_mut_ptr(),
                    (seq_len * n_heads * head_dim) as i32,
                );
            }
        }
        rc
    } else if window_len <= 0 && head_dim == 512 && seq_len >= 64
    {
        // Gemma 4 FA layers (5 of 30): head_dim=512, n_heads=16, n_kv=2,
        // CAUSAL-only (window_len=0). Replace the per-token scalar SDP
        // (~1.7s/layer at seq=1610 — was the top single cost on the trace
        // after Q5_1/Q4_K oneDNN dispatch landed) with a oneDNN bf16
        // batched matmul ladder running over n_heads:
        //
        //   1. Q f32 [T,H,D]  -> bf16 [H,T,D]    (transpose+cast)
        //   2. K f32 [T,Hk,D] -> bf16 [Hk,T,D]   (transpose+cast)
        //   3. V f32 [T,Hk,D] -> bf16 [Hk,T,D]   (transpose+cast)
        //   4. K bf16 [Hk,T,D] -> [H,T,D]        (GQA repeat to n_heads)
        //   5. V bf16 [Hk,T,D] -> [H,T,D]        (GQA repeat to n_heads)
        //   6. scores f32 [H,T,T] = Q @ K^T      (oneDNN batched bf16 BT)
        //   7. probs bf16 [H,T,T] = causal_softmax(scores * scale=1.0)
        //   8. out f32 [H,T,D] = P @ V           (oneDNN batched bf16)
        //   9. out f32 [H,T,D] -> [T,H,D]        (layout transpose into fa_out)
        //
        // Nine device launches, all with cached primitives — bypasses the
        // seq*n_heads work-group explosion of the scalar fallback (which
        // dispatched n_heads*seq sub-groups in one kernel but each
        // performed an O(seq) sequential V accumulation per work-group).
        //
        // Gemma 4 scale=1.0 (Q-norm/K-norm fold the 1/sqrt(D) into the
        // projections), causal-only (FA = no SWA window). Output bit-exact
        // up to softmax fp32 reduction order vs the scalar SDP.
        buf.ensure_fa_hd512_scratch(gpu, seq_len, n_heads, head_dim)?;
        let q_htd = buf.fa_q_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let k_htd = buf.fa_k_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let v_htd = buf.fa_v_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let scores_ptr = buf.fa_scores_f32.as_ref().unwrap().as_mut_ptr();
        let scores_cptr = buf.fa_scores_f32.as_ref().unwrap().as_ptr();
        let probs_ptr  = buf.fa_probs_bf16.as_ref().unwrap().as_mut_ptr();
        let probs_cptr = buf.fa_probs_bf16.as_ref().unwrap().as_ptr();
        let out_htd_mut = buf.fa_out_htd_f32.as_ref().unwrap().as_mut_ptr();
        let out_htd_cst = buf.fa_out_htd_f32.as_ref().unwrap().as_ptr();

        // Steps 1-3: f32 [T, *, D] -> bf16 [*, T, D] head-major.
        // Re-use existing bf16 envelope mirrors for K/V (sized for max(swa, fa)).
        buf.ensure_fa_bf16(gpu, seq_len, weights)?;
        let k_src = buf.fa_kbf16.as_ref().unwrap().as_mut_ptr();
        let v_src = buf.fa_vbf16.as_ref().unwrap().as_mut_ptr();
        let inner_rc = unsafe {
            let r1 = laiath_kernels::elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.fa_q.as_ptr(), q_htd,
                seq_len as i32, n_heads as i32, head_dim as i32,
                (seq_len * head_dim) as i32);
            if r1 != 0 { return Err(anyhow::anyhow!("Gemma4 FA Q transpose rc={r1}")); }
            let r2 = laiath_kernels::elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.fa_k.as_ptr(), k_src,
                seq_len as i32, n_kv as i32, head_dim as i32,
                (seq_len * head_dim) as i32);
            if r2 != 0 { return Err(anyhow::anyhow!("Gemma4 FA K transpose rc={r2}")); }
            let r3 = laiath_kernels::elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.fa_v.as_ptr(), v_src,
                seq_len as i32, n_kv as i32, head_dim as i32,
                (seq_len * head_dim) as i32);
            if r3 != 0 { return Err(anyhow::anyhow!("Gemma4 FA V transpose rc={r3}")); }
            // Steps 4-5: GQA repeat n_kv -> n_heads.
            let r4 = laiath_kernels::elementwise::laiath_repeat_kv_bf16(
                k_src, k_htd,
                n_kv as i32, n_heads as i32,
                seq_len as i32, head_dim as i32,
                (seq_len * head_dim) as i32);
            if r4 != 0 { return Err(anyhow::anyhow!("Gemma4 FA K repeat rc={r4}")); }
            let r5 = laiath_kernels::elementwise::laiath_repeat_kv_bf16(
                v_src, v_htd,
                n_kv as i32, n_heads as i32,
                seq_len as i32, head_dim as i32,
                (seq_len * head_dim) as i32);
            if r5 != 0 { return Err(anyhow::anyhow!("Gemma4 FA V repeat rc={r5}")); }
            // Step 6: scores = Q @ K^T  ([H,T,D] @ [H,T,D]^T -> [H,T,T] f32)
            let r6 = laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt(
                q_htd as *const u16,
                k_htd as *const u16,
                scores_ptr,
                n_heads as i32, seq_len as i32, head_dim as i32, seq_len as i32,
            );
            if r6 != 0 { return Err(anyhow::anyhow!("Gemma4 FA BMM1 rc={r6}")); }
            // Step 7: probs = causal_softmax(scores * scale)
            let r7 = laiath_kernels::elementwise::laiath_causal_scale_softmax_bf16_out(
                scores_cptr, probs_ptr,
                n_heads as i32, seq_len as i32, seq_len as i32,
                /*start_pos=*/ 0, scale,
            );
            if r7 != 0 { return Err(anyhow::anyhow!("Gemma4 FA softmax rc={r7}")); }
            // Step 8: out = P @ V  ([H,T,T] @ [H,T,D] -> [H,T,D] f32)
            let r8 = laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched(
                probs_cptr as *const u16,
                v_htd as *const u16,
                out_htd_mut,
                n_heads as i32, seq_len as i32, seq_len as i32, head_dim as i32,
            );
            if r8 != 0 { return Err(anyhow::anyhow!("Gemma4 FA BMM2 rc={r8}")); }
            // Step 9: out [H,T,D] f32 -> [T,H,D] f32 = fa_out (= [T, hidden] flat).
            laiath_kernels::elementwise::laiath_transpose_htd_to_thd_f32(
                out_htd_cst, buf.fa_out.as_mut_ptr(),
                n_heads as i32, seq_len as i32, head_dim as i32,
            )
        };
        inner_rc
    } else if seq_len >= 64 && head_dim <= 256 {
        // DPAS prefill path (causal-only, head_dim ≤ 256). For SWA layers
        // this is correct when seq_len ≤ window_len (the band-mask never
        // fires); otherwise we'd need a band-mask DPAS variant (out of
        // Stage C.5 scope — production prefills run through the bf16
        // HD=256 path above).
        //
        // Gemma 4 FA layers have head_dim=512 → handled above; this arm
        // only fires for SWA prefill at seq < 256 (HD=256).
        debug_assert!(window_len <= 0 || seq_len as i32 <= window_len,
            "Gemma4 DPAS prefill exceeds sliding_window={window_len} (seq_len={seq_len}) — \
             SWA mask not applied on this code path");
        unsafe {
            attention::laiath_gqa_attention_prefill_dpas(
                buf.fa_q.as_ptr(), buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                buf.fa_out.as_mut_ptr(),
                seq_len as i32, seq_len as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, 0,
            )
        }
    } else {
        // Scalar SDP path. Same caveat as the DPAS arm — band-mask not
        // applied; correct when seq_len ≤ window_len.
        debug_assert!(window_len <= 0 || seq_len as i32 <= window_len,
            "Gemma4 scalar SDP exceeds sliding_window={window_len} (seq_len={seq_len})");
        unsafe {
            attention::laiath_gqa_attention(
                buf.fa_q.as_ptr(), buf.fa_k.as_ptr(), buf.fa_v.as_ptr(),
                buf.fa_out.as_mut_ptr(),
                seq_len as i32, seq_len as i32,
                n_heads as i32, n_kv as i32, head_dim as i32,
                scale, 0,
            )
        }
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 GQA attention failed (rc={rc})")); }
    dump_named(&buf.fa_out, "attn_sdp_out", q_n, &[seq_len, n_heads, head_dim])?;
    inject_named(&mut buf.fa_out, "attn_sdp_out", q_n)?;

    // -------------------------------------------------------------------
    // 8. NO sigmoid-gate-mul (this is the key Qwen-vs-Gemma divergence).
    //    Gemma's attention is plain Q/K/V/O — the attention output goes
    //    directly into the output projection.
    // -------------------------------------------------------------------

    // -------------------------------------------------------------------
    // 9. Output projection. [seq, n_heads*head_dim] -> [seq, hidden].
    // -------------------------------------------------------------------
    let o_dim = n_heads * head_dim;
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_output_dtype, fa.attn_output.as_ptr(),
            &fa.attn_output_soa, &fa.attn_output_kq_soa,
            buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
            prefill_dense_m_bucket(seq_len) as i32, hidden_size as i32, o_dim as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 attn O projection failed (rc={rc})")); }
    dump_named(&buf.attn_out, "attn_o_proj", seq_len * hidden_size,
        &[seq_len, hidden_size])?;
    inject_named(&mut buf.attn_out, "attn_o_proj", seq_len * hidden_size)?;

    // Suppress unused-import warning when not all helpers are needed.
    let _ = (fa as &FaWeights, quant_matvec, has_bf16_matvec_input, quant_matvec_bf16in);
    Ok(())
}
