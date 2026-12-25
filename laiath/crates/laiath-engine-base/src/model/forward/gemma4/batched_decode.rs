// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 weight-amortized N-session batched decode (Phase 2 of #668).
//!
//! `batched_decode_n_sessions_gemma4` runs **N sessions × 1 token** through
//! all decoder layers in ONE forward pass so the weight-bound stages (norms,
//! Q/K/V/O projections, dense MLP, MoE, LM head) load their weights ONCE
//! across the N rows instead of N times (the per-session loop of Phase 1).
//!
//! Gemma 4 is FROZEN_KV / 0-GDN, so this is structurally MUCH simpler than the
//! Qwen `batched_decode_n_sessions_lp_qwen` template: there is NO GDN bundle,
//! NO `gdn_ptr_arr`, NO multi-state recurrence machinery. The ONLY per-session
//! work is the paged KV write + SDP (each session owns its own pool / block
//! table / position), exactly mirroring the per-session FA loop in the Qwen
//! template (batched_decode.rs:501-725).
//!
//! Structural finding (verified by the main agent): `gemma4_layer_paged`
//! (layer.rs:457) already processes `seq_q` rows for EVERY stage except
//! attention — the norms / residuals / dense MLP / MoE / LM head all take a row
//! count and process `rows * hidden`. They batch natively. So the only NEW
//! code is a **batched-N attention** (`gemma4_attn_paged_batched_n` below) that
//! batches Q/K/V/O projection + Q/K/V-norm + RoPE at M=N and loops per-session
//! for KV-write + SDP. The per-session SDP at seq_q=1 is the SAME proven decode
//! SDP path (`fa_decode_sdp_with_paging`) that single-session decode uses — so
//! AC1's M=1 byte-identical proof carries over (S-024 I2: no new SDP).
//!
//! S-024 invariants upheld:
//!   * I4 — one host↔device sync per phase: a single batched argmax D→H at the
//!     end (`laiath_argmax_f32_m` over [N, vocab]).
//!   * K-F1 — the FA output projection is the loudest accept-rate landmine
//!     (Qwen 97%→1% when batched into multi-M DPAS). We build the o_proj
//!     batched at M=N first and let the equiv test decide; if it diverges,
//!     `LAIATH_GEMMA4_BATCHED_OPROJ=0` falls back to a per-session o_proj loop.
//!   * I2 — per-session SDP is the seq_q=1 path, no new SDP.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::weights::{LayerWeights, ModelWeights};
use crate::model::forward_result::BatchedVerifyResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::utils::{embed_lookup, quant_matvec_batched_soa_kq};

/// **Full N-session batched decode** for Gemma 4: N sessions × 1 token through
/// all layers in one forward. The weight-bound stages run at M=N rows; only the
/// paged KV write + SDP loop per session.
///
/// Signature mirrors `batched_decode_n_sessions_lp_qwen` minus the logprobs
/// machinery (verify only ever needs greedy argmax tokens + optional hidden).
///
/// Pre-conditions:
///   * `n >= 2` (N=1 callers fall through to `verify_seq_gemma4` / decode).
///   * `n == tokens.len() == sessions.len() == gpu_caches.len()
///         == mask_eos_flags.len()`.
///   * Every session prefilled (`session.pos > 0`) and paged.
///
/// On return each `session.pos` is advanced by 1 and its paged KV holds the new
/// token's K/V. `results[i].next_tokens` is a single-element vec (the M=1
/// greedy argmax); `results[i].hidden_states` is `Some([row_i])` when
/// `want_hidden`.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn batched_decode_n_sessions_gemma4(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::weights::{LayerType, tensor_dtype};

    // R2R: Gemma4 is outside the decode-order (batch-invariance) scope.
    crate::model::utils::record_decode_order_decline(
        "gemma4-batched", "Gemma4 batched decode has no decode-order form");

    let n = tokens.len();
    assert!(n >= 2, "batched_decode_n_sessions_gemma4 requires n >= 2");
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());

    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let total_act = n * hidden_size;
    let eps = weights.config.rms_eps;

    // Per-session pre-checks (mirror decode_step_gemma4 / verify_seq_gemma4).
    for s in sessions.iter() {
        assert!(s.pos > 0,
            "batched_decode_n_sessions_gemma4 requires prefilled sessions (pos > 0)");
        assert!(s.pos + 1 <= s.max_context,
            "context overflow: {} > {}", s.pos + 1, s.max_context);
    }

    // Scratch: dedicated [N, hidden] multi-session buffer on the primary cache,
    // separate from `chunked_scratch` (sized for prefill chunks) and `scratch`
    // (sized for seq_len=1 single decode). Allocated lazily / re-sized on N
    // change, mirroring the Qwen `multi_scratch` discipline.
    {
        let primary = &mut *gpu_caches[0];
        if primary.multi_seq_len != n || primary.multi_scratch.is_none() {
            primary.multi_scratch = Some(ScratchBuffers::alloc_soa(gpu, n, n, weights)?);
        }
    }
    // Invalidate the cap BEFORE taking the buffer. If any `?` below returns Err,
    // `buf` drops (USM freed) and the cap stays at 0 so the next call
    // re-allocates fresh instead of reusing a half-mutated scratch. The cap is
    // restored to `n` at the bottom on the success path (Qwen discipline).
    gpu_caches[0].multi_seq_len = 0;
    let mut buf = gpu_caches[0].multi_scratch.take()
        .expect("multi_scratch populated above");

    // Position IDs: one per session (NOT contiguous — RoPE indexes
    // positions[row], so per-row arbitrary positions are fine).
    let positions: Vec<i32> = sessions.iter().map(|s| s.pos as i32).collect();
    buf.positions.copy_from_host(&positions)?;

    // Embed N tokens into [N, hidden] + sqrt(hidden) scale (Gemma 4 quirk).
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, tokens, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), total_act);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;

    // Per-session: grow the paged block-table to cover the new token at
    // absolute `pos` (#665 / #668). Self-sufficient no-op in the hosted path
    // when the driver already pre-grew; acts on the standalone/test path.
    for i in 0..n {
        let pos_i = sessions[i].pos;
        gpu_caches[i].ensure_paged_block_capacity_self(pos_i)?;
    }

    // Per-layer batched forward. On any `?`-error `buf` drops (USM freed) and
    // `multi_seq_len` is already 0, so the cache is in a re-allocate-fresh state.
    for il in 0..weights.n_layers {
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len() {
            &weights.layers[il]
        } else {
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        gemma4_layer_paged_batched_n(
            layer, weights, &mut buf, n, sessions, gpu_caches, gpu, window_len, il,
        )?;
    }

    // Final output_norm over all N rows.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_decode_n_gemma4 final norm failed (rc={rc})"));
    }

    // Capture per-row post-output_norm hidden BEFORE the LM head (the LM head
    // reads buf.scratch but does not mutate it).
    let hidden_states: Option<Vec<Vec<f32>>> = if want_hidden {
        let mut h = vec![0.0f32; total_act];
        buf.scratch.copy_to_host(&mut h)?;
        Some((0..n).map(|i| h[i * hidden_size..(i + 1) * hidden_size].to_vec()).collect())
    } else {
        None
    };

    // Batched LM head [N, hidden] → [N, vocab]. Same kernel
    // (quant_matvec_batched_soa_kq) as decode_step_gemma4 / verify_seq_gemma4,
    // only the row count differs (N vs 1) — so the LM head weights load once.
    let logits_batch = gpu.alloc::<f32>(n * vocab_size)?;
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            logits_batch.as_mut_ptr(),
            n as i32, vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_decode_n_gemma4 LM head matvec failed (rc={rc})"));
    }

    // Final logit softcap over all N*vocab elements (elementwise over n).
    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                logits_batch.as_mut_ptr(),
                g4.final_logit_softcap,
                (n * vocab_size) as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("batched_decode_n_gemma4 logit softcap failed (rc={rc})"));
        }
    }

    // Per-row argmax over N rows. I4: one batched D→H of N i32s.
    // The verify path uses mask_eos=false uniformly; honor a non-uniform mask
    // with per-row launches only if needed (mirrors the Qwen batched path).
    let all_same_mask = mask_eos_flags.iter().all(|&m| m == mask_eos_flags[0]);
    let argmax_dev = gpu.alloc::<i32>(n)?;
    if all_same_mask {
        let rc = unsafe {
            elementwise::laiath_argmax_f32_m(
                logits_batch.as_ptr(),
                vocab_size as i32,
                eos_id as i32,
                if mask_eos_flags[0] { 1 } else { 0 },
                argmax_dev.as_mut_ptr(),
                n as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("batched_decode_n_gemma4 argmax_f32_m failed (rc={rc})"));
        }
    } else {
        for i in 0..n {
            let row_ptr = unsafe { logits_batch.as_ptr().add(i * vocab_size) };
            let out_ptr = unsafe { argmax_dev.as_mut_ptr().add(i) };
            let rc = unsafe {
                elementwise::laiath_argmax_f32(
                    row_ptr, vocab_size as i32, eos_id as i32,
                    if mask_eos_flags[i] { 1 } else { 0 },
                    out_ptr,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("batched_decode_n_gemma4 argmax row {i} failed (rc={rc})"));
            }
        }
    }

    let mut argmax_host = vec![0i32; n];
    argmax_dev.copy_to_host(&mut argmax_host)?;

    // Advance each session's pos by 1.
    for s in sessions.iter_mut() {
        s.pos += 1;
    }

    // Restore scratch to the primary cache for reuse.
    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = n;

    // Build per-session results (M=1: a single next-token + optional hidden).
    let results = (0..n).map(|i| BatchedVerifyResult {
        next_tokens: vec![argmax_host[i] as u32],
        hidden_states: hidden_states.as_ref().map(|h| vec![h[i].clone()]),
    }).collect();

    Ok(results)
}

/// Batched-N variant of `gemma4_layer_paged`. Mirrors that function's per-layer
/// pipeline EXACTLY — only the attention call differs (batched-N instead of the
/// single-session `gemma4_attn_paged`). All norm / residual / dense-MLP / MoE /
/// scalar stages already process `n` rows natively (they take a row count and
/// process `rows * hidden`), so they batch without change.
#[allow(clippy::too_many_arguments)]
fn gemma4_layer_paged_batched_n(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    n: usize,
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    window_len: i32,
    il: usize,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let total_act = n * hidden_size;
    let eps = weights.config.rms_eps;

    // 1. attn_norm(x) → buf.scratch  (N rows)
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 attn_norm failed (rc={rc})")); }

    // 2. Batched-N attention: batched QKV/O proj at M=N + per-session
    //    KV-write/SDP loop. Reads buf.scratch, writes buf.attn_out (both N rows).
    gemma4_attn_paged_batched_n(
        layer, weights, buf, n, sessions, gpu_caches, gpu, window_len, il,
    )?;

    // 3. post_attention_norm(attn_out) — in-place into buf.attn_out (N rows).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(), buf.attn_out.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 post_attention_norm failed (rc={rc})")); }

    // 4. attn residual: hidden = hidden + attn_out
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
            total_act as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 attn residual add failed (rc={rc})")); }

    // 5. ffn_norm(hidden) → scratch2
    let ffn_norm = layer.ffn_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n gemma4 layer missing ffn_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), ffn_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 ffn_norm failed (rc={rc})")); }

    // 6. Dense MLP. Writes buf.shared_down [N, hidden].
    crate::model::layers::dense_mlp::dense_mlp_forward(layer, weights, buf, n, gpu, None)?;

    // 7. post_ffw_norm_1 on the dense MLP output.
    let post_ffw_norm_1 = layer.post_ffw_norm_1.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n gemma4 layer missing post_ffw_norm_1"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm_1.as_ptr(), buf.shared_down.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 post_ffw_norm_1 failed (rc={rc})")); }

    let g4 = weights.config.gemma4.as_ref().expect("gemma4 config");

    // 8. MoE branch (parallel to dense MLP).
    if g4.enable_moe_block {
        let pre_ffw_norm_2 = layer.pre_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("batched_n gemma4 layer missing pre_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), pre_ffw_norm_2.as_ptr(), buf.scratch2.as_mut_ptr(),
                n as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 pre_ffw_norm_2 failed (rc={rc})")); }

        crate::model::layers::moe_gemma4::moe_forward_gemma4(
            layer, il, weights, buf,
            buf.hidden.as_ptr(),
            n, gpu,
        )?;

        let post_ffw_norm_2 = layer.post_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("batched_n gemma4 layer missing post_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.moe_accum.as_ptr(), post_ffw_norm_2.as_ptr(), buf.moe_accum.as_mut_ptr(),
                n as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 post_ffw_norm_2 failed (rc={rc})")); }

        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.shared_down.as_ptr(), buf.moe_accum.as_ptr(), buf.shared_down.as_mut_ptr(),
                total_act as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 MLP/MoE merge failed (rc={rc})")); }
    }

    // 9. post_ffw_norm.
    let post_ffw_norm = layer.post_ffw_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n gemma4 layer missing post_ffw_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm.as_ptr(), buf.shared_down.as_mut_ptr(),
            n as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 post_ffw_norm failed (rc={rc})")); }

    // 10. FFN residual.
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.shared_down.as_ptr(), buf.hidden.as_mut_ptr(),
            total_act as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 ffn residual add failed (rc={rc})")); }

    // 11. Per-layer scalar.
    if let Some(s) = layer.layer_scalar {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), s, total_act as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "batched_n gemma4 per-layer scalar mul failed (rc={rc})"
        )); }
    }

    Ok(())
}

/// **Batched-N Gemma 4 attention.** Generalizes `gemma4_attn_paged`
/// (attention_gemma4_decode.rs:95) from one session's seq_q rows to N sessions'
/// rows at M=1 each. The weight-bound projections (Q/K/V/O) + Q/K/V-norm + RoPE
/// run ONCE over all N rows; the KV-write + SDP loop per session (each at its
/// own pool / block table / position) is the proven seq_q=1 decode SDP path
/// (S-024 I2: no new SDP).
///
/// On entry: `buf.scratch[i*hidden..(i+1)*hidden]` holds attn_norm(hidden) for
///   session i's new token; `buf.positions[i]` holds session i's absolute pos.
/// On exit:  `buf.attn_out[i*hidden..]` holds session i's attention output; each
///   session's pool holds its new K/V at its position.
#[allow(clippy::too_many_arguments)]
fn gemma4_attn_paged_batched_n(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    n: usize,
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    window_len: i32,
    il: usize,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let fa = layer.fa.as_ref().expect("Gemma attn layer must have FaWeights");

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    let head_dim = layer.head_dim;
    let n_kv = layer.n_kv_heads;
    let kv_stride = n_kv * head_dim;

    let normed_ptr = buf.scratch.as_ptr();
    let q_dim = n_heads * head_dim;
    let k_dim = kv_stride;
    let v_dim = kv_stride;
    let n_i32 = n as i32;

    // -------------------------------------------------------------------
    // 1. Q / K / V projections at M=N rows (ONE matvec each — weights load
    //    once across all N sessions).
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_q_dtype, fa.attn_q.as_ptr(),
            &fa.attn_q_soa, &fa.attn_q_kq_soa,
            normed_ptr, buf.fa_q.as_mut_ptr(),
            n_i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 Q proj failed (rc={rc})")); }

    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_k_dtype, fa.attn_k.as_ptr(),
            &fa.attn_k_soa, &fa.attn_k_kq_soa,
            normed_ptr, buf.fa_k.as_mut_ptr(),
            n_i32, k_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 K proj failed (rc={rc})")); }

    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_v_dtype, fa.attn_v.as_ptr(),
            &fa.attn_v_soa, &fa.attn_v_kq_soa,
            normed_ptr, buf.fa_v.as_mut_ptr(),
            n_i32, v_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 V proj failed (rc={rc})")); }

    // -------------------------------------------------------------------
    // 2. Q-norm / K-norm / V-norm per head, then RoPE. The norm kernels treat
    //    [N, n_heads, head_dim] as `N*n_heads` rows of head_dim. RoPE reads
    //    positions[row] per row, so non-contiguous per-session positions are
    //    handled correctly.
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
            (n * n_heads) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 Q norm failed (rc={rc})")); }

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
            (n * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 K norm failed (rc={rc})")); }

    // V-norm — Gemma 4 specific (RMSNorm with unit-1 weight, no learnable
    // scale). Reuse buf.fa_alpha_ones (the all-1.0 weight) primed by
    // ensure_fa_bf16. Position-independent, so it reuses across all N rows.
    // At M=1 per-session SDP we don't touch the bf16 mirrors, so seq_len=1 here
    // just sizes fa_alpha_ones to [n_heads, head_dim] (envelope across SWA/FA).
    buf.ensure_fa_bf16(gpu, 1, weights)?;
    let v_norm_ones_ptr = buf.fa_alpha_ones.as_ref()
        .expect("ensure_fa_bf16 must populate fa_alpha_ones")
        .as_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_v.as_ptr(), v_norm_ones_ptr, buf.fa_v.as_mut_ptr(),
            (n * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 V norm failed (rc={rc})")); }

    let rope = weights.config.rope.for_layer(layer.layer_type);
    let n_rot = rope.dim_count as i32;
    let theta_base = rope.theta_base;
    let use_proportional = (n_rot as usize) < head_dim;

    let rope_q_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(),
                n_i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), buf.positions.as_ptr(),
                n_i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_q_rc != 0 { return Err(anyhow::anyhow!(
        "batched_n gemma4 Q RoPE failed (rc={rope_q_rc}, proportional={use_proportional})"
    )); }

    let rope_k_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(),
                n_i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), buf.positions.as_ptr(),
                n_i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_k_rc != 0 { return Err(anyhow::anyhow!(
        "batched_n gemma4 K RoPE failed (rc={rope_k_rc}, proportional={use_proportional})"
    )); }

    // -------------------------------------------------------------------
    // 3 + 4. Per-session paged KV write + SDP. Each session writes its single
    //   new token's K/V at its own position into its own pool, then runs the
    //   seq_q=1 decode SDP attending its own [0..=pos] range. This is the SAME
    //   path single-session decode/verify(M=1) takes — byte-identical (AC1 at
    //   M=1). The Gemma 4 SDP scale is 1.0 (Q-norm/K-norm fold 1/sqrt(hd)).
    // -------------------------------------------------------------------
    let scale = 1.0f32;
    for i in 0..n {
        let pos_i = sessions[i].pos;
        let seq_k = pos_i + 1;
        let gc = &mut *gpu_caches[i];

        let page_size_i32 = gc.page_size as i32;
        let blocks_per_session = sessions[i].max_context.div_ceil(gc.page_size) as i32;
        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "batched_n gemma4 requires fa_block_tables_dev populated"
            ))?[fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "batched_n gemma4 requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);

        // Per-session source slices into the batched Q/K/V buffers.
        let q_src = unsafe { buf.fa_q.as_ptr().add(i * n_heads * head_dim) };
        let k_src = unsafe { buf.fa_k.as_ptr().add(i * kv_stride) };
        let v_src = unsafe { buf.fa_v.as_ptr().add(i * kv_stride) };
        let out_dst = unsafe { buf.fa_out.as_mut_ptr().add(i * n_heads * head_dim) };

        // KV write at the session's own position (seq_q=1).
        let rc_k = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                k_pool, bt_dev,
                0 /* fa_layer_rank — pool pre-offset per layer */,
                blocks_per_session, page_size_i32,
                pos_i as i32, kv_stride as i32, /*seq_q=*/ 1,
                k_src,
            )
        };
        if rc_k != 0 { return Err(anyhow::anyhow!("batched_n gemma4 paged K write s{i} failed (rc={rc_k})")); }
        let rc_v = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                v_pool, bt_dev,
                0,
                blocks_per_session, page_size_i32,
                pos_i as i32, kv_stride as i32, /*seq_q=*/ 1,
                v_src,
            )
        };
        if rc_v != 0 { return Err(anyhow::anyhow!("batched_n gemma4 paged V write s{i} failed (rc={rc_v})")); }

        // Per-session SDP (seq_q=1, the proven decode SDP path).
        crate::model::layers::attention::fa_decode_sdp_with_paging(
            q_src,
            std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            out_dst,
            buf.sdp_part_out.as_mut_ptr(),
            buf.sdp_part_max.as_mut_ptr(),
            buf.sdp_part_lse.as_mut_ptr(),
            true, /* kv_is_bf16 */
            /*seq_q=*/ 1, seq_k,
            n_heads, n_kv, head_dim,
            scale,
            pos_i,
            k_pool as *const u16, v_pool as *const u16,
            bt_dev, page_size_i32, fa_rank as i32,
            window_len,
        )?;
    }

    // -------------------------------------------------------------------
    // 5. Output projection [N, n_heads*head_dim] → [N, hidden].
    //
    //    S-024 K-F1 guard: batching the FA output projection into multi-M
    //    collapsed Qwen accept (97%→1%). We batch at M=N first and let the
    //    equiv test decide; `LAIATH_GEMMA4_BATCHED_OPROJ=0` forces the
    //    per-session (M=1) o_proj loop, which is byte-identical to the
    //    single-session decode/verify o_proj.
    // -------------------------------------------------------------------
    let o_dim = n_heads * head_dim;
    let batched_oproj = std::env::var("LAIATH_GEMMA4_BATCHED_OPROJ").ok().as_deref() != Some("0");
    if batched_oproj {
        let rc = unsafe {
            quant_matvec_batched_soa_kq(
                fa.attn_output_dtype, fa.attn_output.as_ptr(),
                &fa.attn_output_soa, &fa.attn_output_kq_soa,
                buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
                n_i32, hidden_size as i32, o_dim as i32, gpu)
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 O proj failed (rc={rc})")); }
    } else {
        // Per-session M=1 o_proj loop (K-F1 fallback). Byte-identical to the
        // single-session path's o_proj at seq_q=1.
        for i in 0..n {
            let in_ptr = unsafe { buf.fa_out.as_ptr().add(i * o_dim) };
            let out_ptr = unsafe { buf.attn_out.as_mut_ptr().add(i * hidden_size) };
            let rc = unsafe {
                quant_matvec_batched_soa_kq(
                    fa.attn_output_dtype, fa.attn_output.as_ptr(),
                    &fa.attn_output_soa, &fa.attn_output_kq_soa,
                    in_ptr, out_ptr,
                    1, hidden_size as i32, o_dim as i32, gpu)
            };
            if rc != 0 { return Err(anyhow::anyhow!("batched_n gemma4 O proj s{i} failed (rc={rc})")); }
        }
    }

    Ok(())
}

/// **Full N-session × M-token batched verify** for Gemma 4 (#668 N×M flatten).
///
/// Generalizes `batched_decode_n_sessions_gemma4` from `seq_q = 1` per session
/// to `seq_q = M` per session: session `i` contributes its M verify tokens
/// `tokens_per_session[i] = [last_confirmed, draft_0, .., draft_{k-1}]` at
/// absolute positions `[sessions[i].pos .. sessions[i].pos + M)`. Total rows
/// `M_total = N*M`, laid out SESSION-MAJOR `[s0_t0 .. s0_t{M-1}, s1_t0 ..]`.
///
/// Weight-bound stages (embed, norms, dense MLP, MoE, output_norm, LM head)
/// run at `M_total` rows — ONE weight load across all N*M rows. Attention is a
/// PER-SESSION loop: each session calls the EXISTING `gemma4_attn_paged` (via
/// `gemma4_attn_paged_io`) at `seq_q = M`, `pos_start = sessions[i].pos`, on
/// its M-row window of the shared buffers. That per-session attention is the
/// SAME path `verify_seq_gemma4` uses (AC1-proven at M=2/3/4) — including its
/// internal Q/K/V/O projection — so each session's result is byte-identical to
/// running it SOLO through `verify_seq_gemma4`. The double-QKV-projection
/// caveat is avoided by NOT batching QKV at `M_total`: the layer wrapper only
/// batches the NON-attention stages, and `gemma4_attn_paged` owns the whole
/// attention block (QKV proj + norms + RoPE + KV write + SDP + O proj) for its
/// session slice.
///
/// On return each `session.pos` is advanced by M and its paged KV holds the M
/// verify tokens' (speculative) K/V at `[pos .. pos + M)`. The caller (verify
/// driver) owns any accept-prefix rollback — this writes all M tokens' KV up
/// front, identical to `verify_seq_gemma4`'s single-session contract.
///
/// `results[i].next_tokens` is the M per-position argmax;
/// `results[i].hidden_states` is `Some([M rows])` when `want_hidden`.
///
/// Pre-conditions (mirror `batched_decode_n_sessions_gemma4`):
///   * `n >= 2`, `m >= 1`, all sessions share the same M.
///   * `n == tokens_per_session.len() == sessions.len() == gpu_caches.len()
///         == mask_eos_flags.len()`.
///   * Every session prefilled (`session.pos > 0`) and paged.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn batched_verify_n_m_gemma4(
    weights: &ModelWeights,
    tokens_per_session: &[Vec<u32>],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
    // #668 ROOT-CAUSE FIX: per-session row-0 (seed) K/V write suppression —
    // `true` preserves the prefill K/V for the first verify round. Threaded
    // into each session's `gemma4_attn_paged_io` call.
    skip_seed_kv_write: &[bool],
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::weights::{LayerType, LayerWeights, tensor_dtype};

    let n = tokens_per_session.len();
    assert!(n >= 2, "batched_verify_n_m_gemma4 requires n >= 2");
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, skip_seed_kv_write.len());
    let m = tokens_per_session[0].len();
    assert!(m >= 1, "M must be >= 1");
    for tps in tokens_per_session.iter() {
        assert_eq!(tps.len(), m, "all sessions must have same M");
    }

    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let m_total = n * m;
    let total_act = m_total * hidden_size;
    let eps = weights.config.rms_eps;

    // Per-session pre-checks (mirror verify_seq_gemma4).
    for s in sessions.iter() {
        assert!(s.pos > 0,
            "batched_verify_n_m_gemma4 requires prefilled sessions (pos > 0)");
        assert!(s.pos + m <= s.max_context,
            "context overflow: {} + {} > {}", s.pos, m, s.max_context);
    }

    // Scratch: dedicated [M_total, hidden] buffer on the primary cache (reuses
    // the `multi_scratch` slot — sized for M_total here vs N for the M=1 decode
    // path; the != cap gate below re-allocs on transition, which is rare).
    {
        let primary = &mut *gpu_caches[0];
        if primary.multi_seq_len != m_total || primary.multi_scratch.is_none() {
            primary.multi_scratch = Some(ScratchBuffers::alloc_soa(gpu, m_total, n, weights)?);
        }
    }
    // Invalidate the cap BEFORE taking the buffer (Qwen discipline): on any `?`
    // Err below `buf` drops and the cap stays 0 so the next call re-allocates.
    gpu_caches[0].multi_seq_len = 0;
    let mut buf = gpu_caches[0].multi_scratch.take()
        .expect("multi_scratch populated above");

    // Position IDs: session-major [s.pos .. s.pos + M) per session.
    let mut positions: Vec<i32> = Vec::with_capacity(m_total);
    for s in sessions.iter() {
        let p = s.pos;
        positions.extend((p..p + m).map(|x| x as i32));
    }
    buf.positions.copy_from_host(&positions)?;

    // Embed all M_total tokens session-major into [M_total, hidden] + the
    // sqrt(hidden) scale (Gemma 4 quirk). Token order MUST match the row layout.
    let flat_tokens: Vec<u32> = tokens_per_session.iter().flatten().copied().collect();
    debug_assert_eq!(flat_tokens.len(), m_total);
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, &flat_tokens, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), total_act);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;

    // Per-session: grow the paged block-table to cover the LAST verify position
    // `pos + M - 1` (the M tokens span pos..pos+M, may cross a page boundary —
    // #665 / #668). Self-sufficient no-op when the driver already pre-grew.
    for i in 0..n {
        let last_pos = sessions[i].pos + m - 1;
        gpu_caches[i].ensure_paged_block_capacity_self(last_pos)?;
    }

    // Per-layer batched forward. Mirrors `verify_seq_gemma4`'s layer loop, but
    // the NON-attention stages run at M_total rows (one weight load) and the
    // attention is a per-session `gemma4_attn_paged_io(seq_q=M)` loop sliced
    // into each session's M-row window. On any `?`-error `buf` drops (USM freed)
    // and `multi_seq_len` is already 0 → re-allocate-fresh state.
    for il in 0..weights.n_layers {
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len() {
            &weights.layers[il]
        } else {
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        gemma4_layer_paged_batched_n_m(
            layer, weights, &mut buf, n, m, sessions, gpu_caches, gpu, window_len, il,
            skip_seed_kv_write,
        )?;
    }

    // Final output_norm over all M_total rows.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 final norm failed (rc={rc})"));
    }

    // Capture per-row post-output_norm hidden BEFORE the LM head (read-only).
    let hidden_states_flat: Option<Vec<f32>> = if want_hidden {
        let mut h = vec![0.0f32; total_act];
        buf.scratch.copy_to_host(&mut h)?;
        Some(h)
    } else {
        None
    };

    // Batched LM head [M_total, hidden] → [M_total, vocab]. Same kernel as
    // verify_seq_gemma4 (quant_matvec_batched_soa_kq); only the row count differs.
    let logits_batch = gpu.alloc::<f32>(m_total * vocab_size)?;
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            logits_batch.as_mut_ptr(),
            m_total as i32, vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 LM head matvec failed (rc={rc})"));
    }

    // Final logit softcap over all M_total*vocab elements (elementwise over n).
    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                logits_batch.as_mut_ptr(),
                g4.final_logit_softcap,
                (m_total * vocab_size) as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 logit softcap failed (rc={rc})"));
        }
    }

    // Per-position argmax over M_total rows. The verify path uses mask_eos=false
    // uniformly; honor a non-uniform per-session mask with per-row launches.
    let all_same_mask = mask_eos_flags.iter().all(|&f| f == mask_eos_flags[0]);
    let argmax_dev = gpu.alloc::<i32>(m_total)?;
    if all_same_mask {
        let rc = unsafe {
            elementwise::laiath_argmax_f32_m(
                logits_batch.as_ptr(),
                vocab_size as i32,
                eos_id as i32,
                if mask_eos_flags[0] { 1 } else { 0 },
                argmax_dev.as_mut_ptr(),
                m_total as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 argmax_f32_m failed (rc={rc})"));
        }
    } else {
        // Per-session mask applied to all M rows of that session.
        for i in 0..n {
            for j in 0..m {
                let row = i * m + j;
                let row_ptr = unsafe { logits_batch.as_ptr().add(row * vocab_size) };
                let out_ptr = unsafe { argmax_dev.as_mut_ptr().add(row) };
                let rc = unsafe {
                    elementwise::laiath_argmax_f32(
                        row_ptr, vocab_size as i32, eos_id as i32,
                        if mask_eos_flags[i] { 1 } else { 0 },
                        out_ptr,
                    )
                };
                if rc != 0 {
                    return Err(anyhow::anyhow!(
                        "batched_verify_n_m_gemma4 argmax row {row} failed (rc={rc})"));
                }
            }
        }
    }

    let mut argmax_host = vec![0i32; m_total];
    argmax_dev.copy_to_host(&mut argmax_host)?;

    // Advance each session's pos by M (matches verify_seq_gemma4's
    // session.pos = start_pos + m). The driver owns accept-prefix rollback.
    for s in sessions.iter_mut() {
        s.pos += m;
    }

    // Restore scratch to the primary cache for reuse.
    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = m_total;

    // Build per-session results from the session-major rows.
    let results = (0..n).map(|i| {
        let next_tokens: Vec<u32> = (0..m)
            .map(|j| argmax_host[i * m + j] as u32)
            .collect();
        let hidden_states = hidden_states_flat.as_ref().map(|h| {
            (0..m).map(|j| {
                let row = i * m + j;
                h[row * hidden_size..(row + 1) * hidden_size].to_vec()
            }).collect()
        });
        BatchedVerifyResult { next_tokens, hidden_states }
    }).collect();

    Ok(results)
}

/// Per-layer batched forward for the N×M flatten. Mirrors `gemma4_layer_paged`
/// (the single-session seq_q=M layer) EXACTLY, but the NON-attention stages run
/// at `M_total = N*M` rows and attention is a per-session loop. The
/// `attn_fn` is `gemma4_attn_paged_io`, called once per session on its M-row
/// window of `buf.scratch` (input) / `buf.attn_out` (output) / `buf.positions`.
#[allow(clippy::too_many_arguments)]
fn gemma4_layer_paged_batched_n_m(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    n: usize,
    m: usize,
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    window_len: i32,
    il: usize,
    // #668 ROOT-CAUSE FIX: per-session row-0 (seed) K/V write suppression.
    skip_seed_kv_write: &[bool],
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::layers::attention_gemma4_decode::gemma4_attn_paged_io;

    let hidden_size = weights.hidden_size;
    let m_total = n * m;
    let total_act = m_total * hidden_size;
    let eps = weights.config.rms_eps;

    // 1. attn_norm(x) → buf.scratch  (M_total rows)
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 attn_norm failed (rc={rc})")); }

    // 2. Per-session attention at seq_q=M. Each session's M rows live at the
    //    contiguous window [i*M .. (i+1)*M) of buf.scratch / buf.attn_out /
    //    buf.positions. The per-session attention is the SAME path
    //    verify_seq_gemma4 uses (gemma4_attn_paged at seq_q=M); reading the
    //    block-table / pool / pos from session i's own cache. Sequential on the
    //    in-order queue, so the internal fa_* scratch (used at row 0) is safe to
    //    reuse across sessions.
    for i in 0..n {
        let pos_i = sessions[i].pos;
        let gc = &mut *gpu_caches[i];
        let page_size_i32 = gc.page_size as i32;
        let blocks_per_session = sessions[i].max_context.div_ceil(gc.page_size) as i32;
        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "batched_n_m gemma4 requires fa_block_tables_dev populated"
            ))?[fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "batched_n_m gemma4 requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);

        // Per-session I/O windows into the M_total buffers.
        let row0 = i * m * hidden_size;
        let in_ptr = unsafe { buf.scratch.as_ptr().add(row0) };
        let out_ptr = unsafe { buf.attn_out.as_mut_ptr().add(row0) };
        let pos_ptr = unsafe { buf.positions.as_ptr().add(i * m) };

        // True PHYSICAL pool block count (2026-07 OOB-read fix) — distinct
        // from `blocks_per_session` (the per-session LOGICAL block-table
        // bound). See `attention_gemma4_decode::gemma4_attn_paged_io` doc.
        let total_pool_blocks = backing.blocks_for(fa_rank) as i32;
        gemma4_attn_paged_io(
            layer, weights, buf, /*seq_q=*/ m, /*pos_start=*/ pos_i,
            gpu, window_len,
            k_pool, v_pool, bt_dev,
            page_size_i32, fa_rank as i32, blocks_per_session,
            total_pool_blocks,
            /*layer_idx=*/ None,
            in_ptr, pos_ptr, out_ptr,
            /*skip_first_row_kv_write=*/ skip_seed_kv_write[i],
        )?;
    }

    // 3. post_attention_norm(attn_out) — in-place into buf.attn_out (M_total rows).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.attn_out.as_ptr(), layer.post_attention_norm.as_ptr(), buf.attn_out.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 post_attention_norm failed (rc={rc})")); }

    // 4. attn residual: hidden = hidden + attn_out
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(),
            total_act as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 attn residual add failed (rc={rc})")); }

    // 5. ffn_norm(hidden) → scratch2
    let ffn_norm = layer.ffn_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n_m gemma4 layer missing ffn_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), ffn_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 ffn_norm failed (rc={rc})")); }

    // 6. Dense MLP. Writes buf.shared_down [M_total, hidden].
    crate::model::layers::dense_mlp::dense_mlp_forward(layer, weights, buf, m_total, gpu, None)?;

    // 7. post_ffw_norm_1 on the dense MLP output.
    let post_ffw_norm_1 = layer.post_ffw_norm_1.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n_m gemma4 layer missing post_ffw_norm_1"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm_1.as_ptr(), buf.shared_down.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 post_ffw_norm_1 failed (rc={rc})")); }

    let g4 = weights.config.gemma4.as_ref().expect("gemma4 config");

    // 8. MoE branch (parallel to dense MLP).
    if g4.enable_moe_block {
        let pre_ffw_norm_2 = layer.pre_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("batched_n_m gemma4 layer missing pre_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), pre_ffw_norm_2.as_ptr(), buf.scratch2.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 pre_ffw_norm_2 failed (rc={rc})")); }

        crate::model::layers::moe_gemma4::moe_forward_gemma4(
            layer, il, weights, buf,
            buf.hidden.as_ptr(),
            m_total, gpu,
        )?;

        let post_ffw_norm_2 = layer.post_ffw_norm_2.as_ref()
            .ok_or_else(|| anyhow::anyhow!("batched_n_m gemma4 layer missing post_ffw_norm_2"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.moe_accum.as_ptr(), post_ffw_norm_2.as_ptr(), buf.moe_accum.as_mut_ptr(),
                m_total as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 post_ffw_norm_2 failed (rc={rc})")); }

        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.shared_down.as_ptr(), buf.moe_accum.as_ptr(), buf.shared_down.as_mut_ptr(),
                total_act as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 MLP/MoE merge failed (rc={rc})")); }
    }

    // 9. post_ffw_norm.
    let post_ffw_norm = layer.post_ffw_norm.as_ref()
        .ok_or_else(|| anyhow::anyhow!("batched_n_m gemma4 layer missing post_ffw_norm"))?;
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.shared_down.as_ptr(), post_ffw_norm.as_ptr(), buf.shared_down.as_mut_ptr(),
            m_total as i32, hidden_size as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 post_ffw_norm failed (rc={rc})")); }

    // 10. FFN residual.
    let rc = unsafe {
        elementwise::laiath_esimd_add(
            buf.hidden.as_ptr(), buf.shared_down.as_ptr(), buf.hidden.as_mut_ptr(),
            total_act as i32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 ffn residual add failed (rc={rc})")); }

    // 11. Per-layer scalar.
    if let Some(s) = layer.layer_scalar {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_mul_scalar(
                buf.hidden.as_mut_ptr(), s, total_act as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "batched_n_m gemma4 per-layer scalar mul failed (rc={rc})"
        )); }
    }

    Ok(())
}
