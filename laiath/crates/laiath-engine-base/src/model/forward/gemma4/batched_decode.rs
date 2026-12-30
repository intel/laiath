// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 weight-amortized N-session batched decode (Phase 2 of #668).
//!
//! `batched_verify_n_m_gemma4` is the N-session x M-row speculative verify; its
//! attention is the N-session `gemma4_attn_nsess` (no per-session launch).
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
use super::verify::{VerifyRowsOut, VerifyRowsWant};
use crate::model::scratch::ScratchBuffers;
use crate::model::utils::{embed_lookup, quant_matvec_batched_soa_kq, G4BatchScope, RowInvariantMultiM};
use crate::model::layers::attention_gemma4_decode::{gemma4_attn_nsess, g4_sess_row, SessArrays};
use super::rows::{g4_call_tag, g4_verify_guards, RaggedRows};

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
    let want = vec![VerifyRowsWant::None; tokens.len()];
    batched_decode_n_sessions_gemma4_rows(
        weights, tokens, sessions, gpu_caches, gpu, eos_id, mask_eos_flags, want_hidden, &want,
    )
    .map(|(results, _)| results)
}

/// [`batched_decode_n_sessions_gemma4`] that also copies the post-softcap row of each session whose `want` asks
/// for it.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn batched_decode_n_sessions_gemma4_rows(
    weights: &ModelWeights,
    tokens: &[u32],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
    want: &[VerifyRowsWant],
) -> Result<(Vec<BatchedVerifyResult>, Vec<VerifyRowsOut>), anyhow::Error> {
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
    assert_eq!(n, want.len());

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
    let rows = session_rows_to_host(&logits_batch, want, 1, &vec![1; n], vocab_size)?;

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

    Ok((results, rows))
}

/// Host copy of each session's `m[i]` logits rows (session-major, session `i` starting at row `i * stride`) for the
/// sessions whose `want` asks for them. One device-to-host copy, over the span from the first to the last wanted
/// session, whatever the number of sessions; the split is host memory only. No copy when no session wants rows.
/// Every entry carries its session's first row (`i * stride`), wanted or not.
#[cfg(feature = "sycl")]
pub(super) fn session_rows_to_host(
    logits: &laiath_kernels::gpu::DeviceBuffer<f32>,
    want: &[VerifyRowsWant],
    stride: usize,
    m: &[usize],
    vocab: usize,
) -> Result<Vec<VerifyRowsOut>, anyhow::Error> {
    let wanted = |w: &VerifyRowsWant| *w != VerifyRowsWant::None;
    let (Some(first), Some(last)) = (want.iter().position(wanted), want.iter().rposition(wanted)) else {
        return Ok((0..want.len()).map(|i| VerifyRowsOut { rows: None, row0: i * stride }).collect());
    };
    let base = first * stride * vocab;
    let end = (last * stride + m[last]) * vocab;
    if logits.len() < end {
        anyhow::bail!("logits hold {} values, the verify rows need {end}", logits.len());
    }
    let mut span = vec![0.0f32; end - base];
    // SAFETY: the length check above covers the source range; `span` has exactly its size.
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h(
            span.as_mut_ptr() as *mut u8,
            logits.as_ptr().add(base) as *const u8,
            std::mem::size_of_val(span.as_slice()) as i64,
        )
    };
    if rc != 0 {
        anyhow::bail!("verify rows D2H failed (rc={rc})");
    }
    Ok(want.iter()
        .enumerate()
        .map(|(i, w)| VerifyRowsOut {
            rows: wanted(w).then(|| span[i * stride * vocab - base..][..m[i] * vocab].to_vec()),
            row0: i * stride,
        })
        .collect())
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

/// **Full N-session x M-row batched verify** for Gemma 4.
///
/// Session `i` contributes its `m_i` verify tokens
/// `tokens_per_session[i] = [last_confirmed, draft_0, ..]` at absolute positions
/// `[sessions[i].pos .. pos + m_i)`. `m_i` may differ between sessions (and may
/// be 1); the rows are laid out session-major and padded to `mx = max m_i`
/// ([`RaggedRows`]). Every stage is one launch over all `n * mx` rows or all `n`
/// sessions: embed, norms, Q/K/V/O projections, RoPE, KV write, the two SDP
/// phases, dense MLP, MoE, LM head and argmax. Padding rows are never written
/// to KV and their results are dropped here.
///
/// On return each `session.pos` is advanced by `m_i` and its paged KV holds the
/// verify tokens' (speculative) K/V; the caller owns any accept-prefix
/// rollback. `results[i]` has `m_i` next tokens and, when `want_hidden`, `m_i`
/// hidden rows.
///
/// Errors: `n` outside `1..=64`, a session with no token, `skip_seed_kv_write`
/// set for a session with `m_i == 1`, or rows past a session's block table.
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
    // `true` preserves the prefill K/V for the first verify round.
    skip_seed_kv_write: &[bool],
) -> Result<Vec<BatchedVerifyResult>, anyhow::Error> {
    let want = vec![VerifyRowsWant::None; tokens_per_session.len()];
    batched_verify_n_m_gemma4_rows(
        weights, tokens_per_session, sessions, gpu_caches, gpu, eos_id, mask_eos_flags, want_hidden,
        skip_seed_kv_write, &want,
    )
    .map(|(results, _)| results)
}

/// [`batched_verify_n_m_gemma4`] that also copies the post-softcap rows of each session whose `want` asks for them.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn batched_verify_n_m_gemma4_rows(
    weights: &ModelWeights,
    tokens_per_session: &[Vec<u32>],
    sessions: &mut [&mut crate::cache::Session],
    gpu_caches: &mut [&mut crate::model::forward::int4::GpuSessionCache],
    gpu: &GpuDevice,
    eos_id: u32,
    mask_eos_flags: &[bool],
    want_hidden: bool,
    skip_seed_kv_write: &[bool],
    want: &[VerifyRowsWant],
) -> Result<(Vec<BatchedVerifyResult>, Vec<VerifyRowsOut>), anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::weights::{LayerType, LayerWeights};

    let n = tokens_per_session.len();
    let m: Vec<usize> = tokens_per_session.iter().map(Vec::len).collect();
    g4_verify_guards(&m, skip_seed_kv_write)?;
    assert_eq!(n, sessions.len());
    assert_eq!(n, gpu_caches.len());
    assert_eq!(n, mask_eos_flags.len());
    assert_eq!(n, want.len());

    let rows = RaggedRows::new(&m);
    let t = rows.t;
    let hidden_size = weights.hidden_size;
    let vocab_size = weights.vocab_size;
    let total_act = t * hidden_size;
    let eps = weights.config.rms_eps;

    // Per-session pre-checks (mirror verify_seq_gemma4).
    for (s, &rows_s) in sessions.iter().zip(&m) {
        assert!(s.pos > 0,
            "batched_verify_n_m_gemma4 requires prefilled sessions (pos > 0)");
        assert!(s.pos + rows_s <= s.max_context,
            "context overflow: {} + {} > {}", s.pos, rows_s, s.max_context);
    }
    let page_size = gpu_caches[0].page_size;
    if gpu_caches.iter().any(|gc| gc.page_size != page_size) {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4: mixed page sizes in one batch"));
    }

    // The embedding rows are gathered from the tied LM head's device SOA view.
    if let Some(why) = crate::model::utils::g4_embed_refusal(
        weights.output_dtype,
        weights.gguf.tensor_map.contains_key("output.weight"),
        weights.output_soa.is_some(),
    ) {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4: {why}"));
    }
    let (embd_scales, embd_values) = weights.output_soa.as_ref().ok_or_else(|| {
        anyhow::anyhow!("batched_verify_n_m_gemma4: no output_soa")
    })?;

    // Scratch: dedicated [t, hidden] buffer on the primary cache (the
    // `multi_scratch` slot; the != cap gate re-allocs on transition).
    // Allocated and primed BEFORE the verify call tag: a fresh ScratchBuffers
    // uploads one-time constants (mrope_section, the all-1.0 V-norm weight,
    // the grouped-MoE row ids 0..t), which must not land inside the tagged
    // call, so every verify call issues the same events for any N and M.
    {
        let primary = &mut *gpu_caches[0];
        if primary.multi_seq_len != t || primary.multi_scratch.is_none() {
            primary.multi_scratch = Some(ScratchBuffers::alloc_soa(gpu, t, n, weights)?);
        }
    }
    // Invalidate the cap BEFORE taking the buffer (Qwen discipline): on any `?`
    // Err below `buf` drops and the cap stays 0 so the next call re-allocates.
    gpu_caches[0].multi_seq_len = 0;
    // No rows of `verify_logits_batch` are readable until this verify wrote them.
    gpu_caches[0].verify_rows_m = None;
    // The LM head writes the primary cache's persistent `verify_logits_batch`
    // (grown here, before the call tag, like the scratch; no per-round alloc).
    let logits_ptr = super::verify::verify_logits_ptr(&mut *gpu_caches[0], gpu, t * vocab_size)?;
    let mut buf = gpu_caches[0].multi_scratch.take()
        .expect("multi_scratch populated above");
    buf.ensure_fa_bf16(gpu, 1, weights)?;
    buf.ensure_gemma4_moe_grouped_bufs(
        gpu, t, hidden_size, weights.config.moe().n_experts as usize,
    )?;

    // Inside these scopes a dense matvec is one m-grid launch or an error, the
    // MoE takes the grouped arm, and no row depends on the row count.
    let _g4 = G4BatchScope::enter(true);
    let _row_invariant = RowInvariantMultiM::enter();
    let _fwd = laiath_kernels::trace::FwdScope::new(&g4_call_tag("verify", &[("b", n), ("m", rows.mx)]));

    // Per-session: grow the paged block-table to cover the last verify position.
    for i in 0..n {
        let last_pos = sessions[i].pos + m[i] - 1;
        gpu_caches[i].ensure_paged_block_capacity_self(last_pos)?;
    }

    // One upload of the per-session device arrays, reused by every layer. The
    // capacity check runs here, before any launch.
    let pos0: Vec<usize> = sessions.iter().map(|s| s.pos).collect();
    let mut sess_rows = Vec::with_capacity(n);
    for i in 0..n {
        sess_rows.push(g4_sess_row(&*gpu_caches[i], pos0[i], pos0[i] + 1, m[i], skip_seed_kv_write[i])?);
    }
    let sess = SessArrays::upload(gpu, &sess_rows, page_size)?;

    buf.positions.copy_from_host(&rows.positions(&pos0))?;

    // Embed every row on device, with the sqrt(hidden) scale (Gemma 4 quirk).
    let ids: Vec<i32> = rows.flat_tokens(tokens_per_session).iter().map(|&x| x as i32).collect();
    let ids_dev = gpu.alloc::<i32>(t)?;
    ids_dev.copy_from_host(&ids)?;
    let rc = unsafe {
        laiath_kernels::dequant_q4_0::laiath_gather_rows_q8_0_soa_scaled_f32(
            embd_scales.as_ptr(), embd_values.as_ptr(), ids_dev.as_ptr(),
            t as i32, hidden_size as i32, weights.config.vocab_size as i32,
            (hidden_size as f32).sqrt(), buf.hidden.as_mut_ptr(), hidden_size as i32, 0,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 embed gather failed (rc={rc})"));
    }

    // The SDP merge leaves padding rows of fa_out untouched; zero them once so
    // the O projection and the MoE router only ever see finite values.
    let rc = unsafe { elementwise::laiath_zero(buf.fa_out.as_mut_ptr(), buf.fa_out.len() as i32) };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 attention output zero failed (rc={rc})"));
    }

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;

    // Per-layer batched forward. On any `?`-error `buf` drops (USM freed) and
    // `multi_seq_len` is already 0 -> re-allocate-fresh state.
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
        let (_, rank) = gpu_caches[0].layer_map[il];

        gemma4_layer_paged_batched_n_m(
            layer, weights, &mut buf, &rows, &sess, gpu, window_len, rank, il,
        )?;
    }

    // Final output_norm over all rows.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            t as i32, hidden_size as i32, eps,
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

    // Batched LM head [t, hidden] -> [t, vocab].
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            logits_ptr,
            t as i32, vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 LM head matvec failed (rc={rc})"));
    }

    // Final logit softcap over all t*vocab elements (elementwise over n).
    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                logits_ptr,
                g4.final_logit_softcap,
                (t * vocab_size) as i32,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 logit softcap failed (rc={rc})"));
        }
    }

    // One argmax over all rows: bit s of the mask applies to session s's rows.
    let mask_bits = mask_eos_flags.iter().enumerate()
        .fold(0u64, |bits, (s, &mask)| bits | (u64::from(mask) << s));
    let argmax_dev = gpu.alloc::<i32>(t)?;
    let rc = unsafe {
        elementwise::laiath_argmax_f32_m_sessmask(
            logits_ptr, vocab_size as i32, eos_id as i32, mask_bits,
            rows.mx as i32, argmax_dev.as_mut_ptr(), t as i32,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("batched_verify_n_m_gemma4 argmax failed (rc={rc})"));
    }

    let mut argmax_host = vec![0i32; t];
    argmax_dev.copy_to_host(&mut argmax_host)?;
    let logits_batch = gpu_caches[0].verify_logits_batch.as_ref().expect("grown above");
    let host_rows = session_rows_to_host(logits_batch, want, rows.mx, &m, vocab_size)?;
    gpu_caches[0].verify_rows_m = Some(t);

    // Advance each session's pos by its own M.
    for (s, &rows_s) in sessions.iter_mut().zip(&m) {
        s.pos += rows_s;
    }

    // Restore scratch to the primary cache for reuse.
    gpu_caches[0].multi_scratch = Some(buf);
    gpu_caches[0].multi_seq_len = t;

    // Per-session results; padding rows are dropped.
    let results = (0..n).map(|i| {
        let valid = rows.row(i, 0)..rows.row(i, rows.m[i]);
        let next_tokens: Vec<u32> = argmax_host[valid.clone()].iter().map(|&x| x as u32).collect();
        let hidden_states = hidden_states_flat.as_ref().map(|h| {
            valid.map(|row| h[row * hidden_size..(row + 1) * hidden_size].to_vec()).collect()
        });
        BatchedVerifyResult { next_tokens, hidden_states }
    }).collect();

    Ok((results, host_rows))
}

/// Per-layer batched forward of the N x M verify. Mirrors `gemma4_layer_paged`,
/// every stage over all `rows.t` rows; attention is one Q/K/V/O projection, one
/// ragged KV write and one N-session SDP.
#[allow(clippy::too_many_arguments)]
fn gemma4_layer_paged_batched_n_m(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    rows: &RaggedRows,
    sess: &SessArrays,
    gpu: &GpuDevice,
    window_len: i32,
    rank: usize,
    il: usize,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let hidden_size = weights.hidden_size;
    let m_total = rows.t;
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

    // 2. Attention at M_total rows: buf.scratch -> buf.attn_out.
    let fa = layer.fa.as_ref().expect("Gemma attn layer must have FaWeights");
    let n_heads = weights.n_heads;
    let head_dim = layer.head_dim;
    let n_kv = layer.n_kv_heads;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;
    let t_i32 = m_total as i32;

    let normed_ptr = buf.scratch.as_ptr();
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa,
            normed_ptr, buf.fa_q.as_mut_ptr(), t_i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 Q proj failed (rc={rc})")); }
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_k_dtype, fa.attn_k.as_ptr(), &fa.attn_k_soa, &fa.attn_k_kq_soa,
            normed_ptr, buf.fa_k.as_mut_ptr(), t_i32, kv_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 K proj failed (rc={rc})")); }
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_v_dtype, fa.attn_v.as_ptr(), &fa.attn_v_soa, &fa.attn_v_kq_soa,
            normed_ptr, buf.fa_v.as_mut_ptr(), t_i32, kv_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 V proj failed (rc={rc})")); }

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
            (m_total * n_heads) as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 Q norm failed (rc={rc})")); }
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
            (m_total * n_kv) as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 K norm failed (rc={rc})")); }

    // V-norm: RMSNorm with the all-1.0 weight primed by ensure_fa_bf16.
    buf.ensure_fa_bf16(gpu, 1, weights)?;
    let v_norm_ones_ptr = buf.fa_alpha_ones.as_ref()
        .expect("ensure_fa_bf16 must populate fa_alpha_ones")
        .as_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_v.as_ptr(), v_norm_ones_ptr, buf.fa_v.as_mut_ptr(),
            (m_total * n_kv) as i32, head_dim as i32, eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 V norm failed (rc={rc})")); }

    // RoPE reads buf.positions[row], so each session keeps its own positions.
    let rope = weights.config.rope.for_layer(layer.layer_type);
    let n_rot = rope.dim_count as i32;
    let theta_base = rope.theta_base;
    let use_proportional = (n_rot as usize) < head_dim;
    for (data, out, heads) in [
        (buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), n_heads),
        (buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), n_kv),
    ] {
        let rc = if use_proportional {
            unsafe {
                elementwise::laiath_rope_neox_proportional(
                    data, out, buf.positions.as_ptr(),
                    t_i32, heads as i32, head_dim as i32, n_rot, theta_base,
                )
            }
        } else {
            unsafe {
                elementwise::laiath_rope_neox(
                    data, out, buf.positions.as_ptr(),
                    t_i32, heads as i32, head_dim as i32, n_rot, theta_base,
                )
            }
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "batched_n_m gemma4 RoPE failed (rc={rc}, proportional={use_proportional})"
        )); }
    }

    let (q_ptr, k_ptr, v_ptr, o_ptr) =
        (buf.fa_q.as_ptr(), buf.fa_k.as_ptr(), buf.fa_v.as_ptr(), buf.fa_out.as_mut_ptr());
    gemma4_attn_nsess(
        layer, weights, buf, gpu, rows, sess, rank, window_len, /*write_kv=*/ true,
        q_ptr, k_ptr, v_ptr, o_ptr,
    ).map_err(|e| e.context(format!("batched_n_m gemma4 layer {il} attention")))?;

    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_output_dtype, fa.attn_output.as_ptr(),
            &fa.attn_output_soa, &fa.attn_output_kq_soa,
            buf.fa_out.as_ptr(), buf.attn_out.as_mut_ptr(),
            t_i32, hidden_size as i32, q_dim as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("batched_n_m gemma4 O proj failed (rc={rc})")); }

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
