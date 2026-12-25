// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen prefill with Flash-MoE expert streaming.
//!
//! Issue #643. `prefill_streaming_qwen` mirrors `prefill_with_cache_qwen`
//! but routes routed-expert weights through the ExpertCache LRU VRAM
//! cache via `moe_forward_streaming` (kept on `model::layers::moe`).

#![cfg(feature = "sycl")]

use laiath_kernels::gpu::GpuDevice;
use crate::model::weights::{ModelWeights, LayerType, LayerWeights, PinnedLayers};
use crate::model::scratch::ScratchBuffers;
use crate::model::forward_result::ForwardResult;
use crate::model::utils::embed_lookup_rot;

// Bring layer_dispatch wrappers (gdn_forward / fa_forward / moe_forward / etc.)
// into scope so unqualified call sites resolve.
#[allow(unused_imports)]
use super::layer_dispatch::*;

/// Prefill with KV cache using Flash-MoE expert streaming.
///
/// Like `prefill()` but uses `load_layer_streaming()` and `moe_forward_streaming()`
/// so that routed expert weights are served from the ExpertCache LRU VRAM cache.
#[cfg(feature = "sycl")]
pub fn prefill_streaming_qwen(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    expert_cache: &mut crate::model::expert_cache::ExpertCache,
    pinned: Option<&PinnedLayers>,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let n = seq_len * hidden_size;

    assert!(
        session.pos == 0,
        "prefill_streaming_qwen() requires an empty session (pos == 0). Call session.reset() first."
    );
    assert!(
        seq_len <= session.max_context,
        "seq_len {} > max_context {}", seq_len, session.max_context
    );

    eprintln!("[prefill_streaming] seq_len={seq_len}, hidden_size={hidden_size}, n_layers={}", weights.n_layers);

    let mut buf = ScratchBuffers::alloc_soa(gpu, seq_len, 1, weights)?;

    // Upload position IDs (0..seq_len for prefill). M-RoPE (Phase 3,
    // image-support epic): this call site passes `image_grid_thw = None`
    // (no live image request exists yet), so `compute_mrope_position_ids`
    // returns 3 identical `0..seq_len` copies — bit-identical to the
    // pre-M-RoPE upload below. `buf.positions` is row-major by axis; RoPE
    // kernels read all 3 axes via `mrope_axis_of_slot` (see
    // attention_qwen.rs call sites).
    let mrope_pos = super::mrope::compute_mrope_position_ids(
        input_ids, None, crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID,
        crate::model::config::QWEN35_VL_SPATIAL_MERGE_SIZE,
    ).map_err(anyhow::Error::msg)?;
    let pos_ids: Vec<i32> = mrope_pos.concat();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup — dtype-aware (Qwen3.5: Q8_0; Qwen3.6: Q4_K)
    // R97d: use cached weights.token_embd_cpu instead of re-reading from
    // disk every prefill (previously ~430MB/call wasted I/O at chunk=512).
    let hidden_host = {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup_rot(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size, weights.config.embed_inverse_signs())?
    };
    debug_assert_eq!(hidden_host.len(), n);
    buf.hidden.copy_from_host(&hidden_host)?;

    let eps = 1e-6_f32;

    expert_cache.reset_stats();

    // NaN bisection probe (#528 layer 35/39 NaN). When LAIATH_PROBE_NAN is
    // set, after each forward sub-stage copy the buffer to host and report
    // the first layer + stage that produces a non-finite value, then stop.
    // Zero cost on the normal path. `probe` returns the count of non-finite
    // elements (0 = clean).
    let probe_nan = laiath_diag::diag_env!("LAIATH_PROBE_NAN").is_ok();
    let probe = |gpu: &GpuDevice, buf: &laiath_kernels::gpu::DeviceBuffer<f32>, n_el: usize| -> usize {
        gpu.sync();
        let mut host = vec![0.0f32; n_el];
        if buf.copy_to_host(&mut host).is_err() { return usize::MAX; }
        host.iter().filter(|x| !x.is_finite()).count()
    };

    for il in 0..weights.n_layers {
        let _s_layer = super::debug::layer_span(weights, il, "prefill");
        // Only needed under SSD MoE offload — see prefill.rs's cold-prefill
        // loop for the full rationale (stale-scale-cache fix, PR #1003).
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let _layer_owned;
        let layer: &LayerWeights = if let Some(p) = pinned {
            &p.layers[il]
        } else {
            _layer_owned = weights.load_layer_streaming(il, gpu)?;
            &_layer_owned
        };

        if probe_nan {
            let bad = probe(gpu, &buf.hidden, n);
            eprintln!("[probe] layer {il:>2} ({:?}) ENTRY hidden non-finite={bad}", layer.layer_type);
        }

        // attn_norm
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.attn_norm.as_ptr(), buf.scratch.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("RMSNorm failed at layer {il}")); }
        if probe_nan {
            let bad = probe(gpu, &buf.scratch, n);
            eprintln!("[probe] layer {il:>2} after attn_norm scratch non-finite={bad}");
        }

        match layer.layer_type {
            LayerType::Gdn => {
                buf.gdn_state.copy_from_host(session.gdn_state(il))?;
                // scratch_bf16_live=false: this streaming path's attn-norm
                // (above) never syncs buf.scratch -> buf.scratch_bf16, so
                // the shadow is only allocated, not populated for this call.
                gdn_forward(layer.gdn.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il, None, false, false, false)?;
                buf.gdn_state.copy_to_host(session.gdn_state_mut(il))?;
                if probe_nan {
                    let bad = probe(gpu, &buf.attn_out, n);
                    eprintln!("[probe] layer {il:>2} after gdn_forward attn_out non-finite={bad}");
                }
            }
            LayerType::FullAttention | LayerType::SlidingWindow => {
                fa_forward(layer.fa.as_ref().unwrap(), weights, &mut buf, seq_len, gpu, il)?;
                if probe_nan {
                    let kvs = weights.n_kv_heads * weights.head_dim;
                    let bk = probe(gpu, &buf.fa_k, seq_len * kvs);
                    let bv = probe(gpu, &buf.fa_v, seq_len * kvs);
                    let ba = probe(gpu, &buf.attn_out, n);
                    eprintln!("[probe] layer {il:>2} after fa_forward fa_k_nf={bk} fa_v_nf={bv} attn_out_nf={ba}");
                }

                let kv_stride = weights.n_kv_heads * weights.head_dim;
                let mut k_host = vec![0.0f32; seq_len * kv_stride];
                let mut v_host = vec![0.0f32; seq_len * kv_stride];
                buf.fa_k.copy_to_host(&mut k_host)?;
                buf.fa_v.copy_to_host(&mut v_host)?;

                for t in 0..seq_len {
                    session.write_fa_k(il, t, &k_host[t * kv_stride..(t + 1) * kv_stride]);
                    session.write_fa_v(il, t, &v_host[t * kv_stride..(t + 1) * kv_stride]);
                }
            }
        }

        // Residual: hidden = hidden + attn_out
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.attn_out.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Attn residual failed at layer {il}")); }

        // post_attention_norm
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                buf.hidden.as_ptr(), layer.post_attention_norm.as_ptr(), buf.scratch2.as_mut_ptr(),
                seq_len as i32, hidden_size as i32, eps,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN norm failed at layer {il}")); }

        // Prefill (seq_len > 1) never triggers the predictive-prefetch block
        // (gated on is_streaming_step=false inside), so None is sufficient.
        //
        // Dense-arch guard (ADR-007 §0.4-2 / R1b): Qwen35Dense has no MoE
        // block to stream from an ExpertCache at all, and streaming a dense
        // model is an anti-mitigation (every "offloaded" layer would be 100%
        // resident anyway, outside the streaming-guard's accounting). Route
        // dense layers through the same dense_mlp_forward path used
        // everywhere else instead of the expert-cache path.
        if layer.dense_mlp.is_some() {
            crate::model::layers::dense_mlp::dense_mlp_forward(layer, weights, &mut buf, seq_len, gpu, Some(il))?;
        } else {
            crate::model::layers::moe::moe_forward_streaming_qwen(&layer.moe, weights, &mut buf, seq_len, false, gpu, il, expert_cache, &mut None)?;
        }
        if probe_nan {
            let bm = probe(gpu, &buf.moe_accum, n);
            eprintln!("[probe] layer {il:>2} after moe_forward moe_accum non-finite={bm}");
        }

        // Residual: hidden = hidden + moe_out
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                buf.hidden.as_ptr(), buf.moe_accum.as_ptr(), buf.hidden.as_mut_ptr(), n as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("FFN residual failed at layer {il}")); }

        gpu.sync();
        if probe_nan {
            let bad = probe(gpu, &buf.hidden, n);
            eprintln!("[probe] layer {il:>2} EXIT hidden non-finite={bad}");
        }

        if il % 10 == 0 || il == weights.n_layers - 1 {
            eprintln!("[prefill_streaming] Layer {il}/{} done", weights.n_layers);
        }
    }

    expert_cache.report_stats();

    // Final norm + LM head
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, 1e-6_f32,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Final norm failed")); }

    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    // C-ROT: lm head input R5120 (copy-then-rotate; `buf.scratch` keeps the unrotated hidden).
    let last_hidden_ptr = match weights.hadamard.as_ref() {
        Some(h) => crate::model::layers::dense_mlp::rotate_into_scratch(h, &mut buf, last_hidden_ptr, 1, hidden_size, None, gpu)?,
        None => last_hidden_ptr,
    };

    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
            last_hidden_ptr, buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("LM head failed")); }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    session.pos = seq_len;
    eprintln!("[prefill_streaming_qwen] Done. session.pos={}", session.pos);

    Ok(ForwardResult { logits: logits_host, all_logits: None, hidden_state: None, all_hidden_states: None, next_token: None, logprobs: None })
}
