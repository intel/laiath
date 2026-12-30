// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 single-token decode.
//!
//! Issue #643. `decode_step_gemma4` is invoked once per generated
//! token by the engine's decode loop and by the Qwen dispatch shim
//! when `arch_dispatch::is_gemma4` is true.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::weights::{LayerWeights, ModelWeights};
use crate::model::forward_result::ForwardResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::utils::embed_lookup;


// ---------------------------------------------------------------------------
// Gemma 4 single-token decode (Stage C.3)
// ---------------------------------------------------------------------------

/// Mirror of `decode_step_impl` for Gemma 4. Single new token at
/// position `session.pos`; reads K/V from the paged pool and writes
/// the new K/V at `pos`. Per-layer body goes through
/// `gemma4_layer_decode` which dispatches to the paged-decode SDP
/// (Stage C.4) with window_len from `Gemma4Config.sliding_window`
/// for SWA layers.
#[cfg(feature = "sycl")]
pub fn decode_step_gemma4(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut crate::model::forward::int4::GpuSessionCache>,
    opts: crate::model::forward::int4::DecodeOpts,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::forward_gemma4::gemma4_layer_decode;
    use crate::model::weights::{LayerType, tensor_dtype};

    let pos = session.pos;
    let hidden_size = weights.hidden_size;

    assert!(pos > 0,
        "decode_step_gemma4 requires a prefilled session (pos > 0)");
    assert!(pos + 1 <= session.max_context,
        "context overflow: {} > {}", pos + 1, session.max_context);

    // Q8_0 dense matvecs (layers and the tied LM head) take the m-row verify
    // kernel at m = 1, so the AR row equals a verify row.
    let _g4_dense = crate::model::utils::G4DenseScope::enter();

    let gc = gpu_cache.as_mut().ok_or_else(|| anyhow::anyhow!(
        "decode_step_gemma4 requires Some(gpu_cache)"
    ))?;

    // Step 3 (mem-pool): reuse persistent ScratchBuffers from gc.scratch
    // across decode steps. First-token allocates, every subsequent token
    // reuses the same ~62 GPU buffers. At seq_len=1 each ScratchBuffers
    // alloc_soa burns ~62 mallocs × ~150 µs = ~9 ms/token of pure L0
    // alloc latency; over 12 decode tokens × 30 layers = ~110 ms saved.
    // Buffers are sized for seq_len=1 (decode shape) — distinct from
    // gc.chunked_scratch (sized for prefill chunks) and from
    // gc.scratch_batched (sized for fast_batched_verify M).
    if gc.scratch.is_none() {
        gc.scratch = Some(ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?);
    }
    let mut buf = gc.scratch.take().unwrap();

    // Position id for the new token = pos.
    buf.positions.copy_from_host(&[pos as i32])?;

    // Embedding lookup for the single new token. Gemma 4 quirk:
    // embeddings scaled by sqrt(hidden_size) before entering the
    // first layer. See `forward_gemma4_prefill` for context.
    // Use the pre-cached `token_embd_cpu` (populated once at load
    // time — see weights.rs:2370 / 3216) instead of re-reading the
    // GGUF on every decode step. Mirrors the Qwen decode path
    // (this file:8272). Gemma 4's vocab is 262144 × 2816 bytes ≈
    // 17.8 MB at Q4_K_M; re-reading per token added ~5 ms / step
    // host I/O for no functional benefit.
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, &[token_id], hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), hidden_size);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;
    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

    // Grow the paged block-table to cover the new token at absolute `pos`.
    // When `pos` crosses a page boundary the new page's block-table entry is
    // an unallocated sentinel/zero unless we allocate it here, which would make
    // the paged KV write for this token alias an earlier page's physical block
    // (same #668 class as the verify-path fix). The engine driver pre-grows the
    // table per step; this self-sufficient variant is a true no-op in that
    // hosted path (cheap length check, no coord lock) and only acts on the
    // standalone/test/REPL path where no driver pre-allocation happened.
    gc.ensure_paged_block_capacity_self(pos)?;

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
            .ok_or_else(|| anyhow::anyhow!("paged path requires fa_block_tables_dev"))?
            [fa_rank].as_ptr();

        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "Gemma4 decode_step requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);

        // True PHYSICAL pool block count (2026-07 OOB-read fix) — distinct
        // from `blocks_per_session` (the per-session LOGICAL block-table
        // bound). See `attention_gemma4_decode::gemma4_attn_paged_io` doc.
        let total_pool_blocks = backing.blocks_for(fa_rank) as i32;
        gemma4_layer_decode(
            layer, il, weights, &mut buf, pos, gpu, window_len,
            k_pool, v_pool, bt_dev, page_size_i32, fa_rank as i32, blocks_per_session,
            total_pool_blocks,
        )?;

        // Step 2: per-layer gpu.sync() removed. Was draining the queue
        // after every decode layer (~8 ms/layer × 30 layers × N tokens),
        // which dominated decode-time bubbles. The in-order SYCL queue
        // already serializes layer N+1's reads behind layer N's writes,
        // and the final logits.copy_to_host() at end-of-decode-step
        // provides the only host-visible barrier we actually need.
    }

    // Final norm + LM head + softcap.
    // Decode-only call (seq_len hardcoded to 1): route to the multi-thread
    // SLM-reduce RMSNorm so the hidden-size reduction is not serialized on a
    // single EU thread (anti-pattern F-F4).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            /*seq_len=*/ 1, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode final norm failed")); }

    // Phase 5: capture the hidden state for MTP draft seeding.
    // Default = post-output_norm (`buf.scratch`). With env
    // LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM=1 returns the pre-norm
    // hidden (`buf.hidden`) instead — matches HF Gemma4Assistant
    // semantics. Cheap (1 row × 11 KB D->H), gated on opts.want_hidden.
    let hidden_out: Option<Vec<f32>> = if opts.want_hidden {
        let prenorm = std::env::var("LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM")
            .ok().as_deref() == Some("1");
        let mut h = vec![0.0f32; hidden_size];
        if prenorm {
            buf.hidden.copy_to_host(&mut h)?;
        } else {
            buf.scratch.copy_to_host(&mut h)?;
        }
        Some(h)
    } else {
        None
    };

    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode LM head matvec failed")); }

    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                buf.logits.as_mut_ptr(),
                g4.final_logit_softcap,
                weights.vocab_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode logit softcap failed (rc={rc})")); }
    }

    // Advance session position past the new token.
    session.pos = pos + 1;

    // Step 5 (GPU argmax): On-device argmax with optional EOS mask. Avoids
    // the 1 MiB (262144 × f32) logits D->H per decode token — was a sync
    // memcpy that drained the full prefill+decode GPU pipeline once per
    // generated token (~12 D2Hs × 1 MB = 12 MB transferred, but the WAIT
    // is what hurts: each D2H stalls until ALL queued GPU work for the
    // step finishes, and decode_step_impl runs every layer back-to-back
    // before this barrier). The argmax kernel writes a single i32 to
    // `buf.argmax_out`; we D2H 4 bytes instead of 1 MiB.
    //
    // `opts.mask_eos`: kernel internally treats logits[eos_id] = -inf
    // before argmax, so the bench thinking-mode path doesn't need a host
    // post-process pass. `opts.want_logits`: legacy callers (logprob,
    // logit-dump tests) still get full logits D->H — only paid when asked.
    let next_token = {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_argmax_f32(
                buf.logits.as_ptr(),
                weights.vocab_size as i32,
                opts.eos_id as i32,
                if opts.mask_eos { 1 } else { 0 },
                buf.argmax_out.as_mut_ptr(),
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 decode GPU argmax failed (rc={rc})")); }
        let mut argmax_host = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut argmax_host)?;
        argmax_host[0] as u32
    };

    // Only D->H the full logits tensor when the caller asked for it
    // (legacy `decode_step` path / want_logprobs cases). Fast path skips.
    let logits_host = if opts.want_logits || opts.want_logprobs {
        let mut h = vec![0.0f32; weights.vocab_size];
        buf.logits.copy_to_host(&mut h)?;
        h
    } else {
        Vec::new()
    };

    // #512: per-request logprobs (host log-softmax over the same logits the argmax read).
    // The chosen token is the GPU argmax; its logprob is read from the same row.
    let logprobs = if opts.want_logprobs {
        let k = (opts.top_logprobs_k as usize).clamp(1, crate::model::forward_result::MAX_TOP_LOGPROBS_K);
        let (logsumexp, mut top) = laiath_sampling::log_softmax_topk(&logits_host, k);
        top.truncate(k);
        Some(crate::model::forward_result::TokenLogprobs {
            chosen_logprob: logits_host
                .get(next_token as usize)
                .map(|&l| l - logsumexp)
                .unwrap_or(f32::NEG_INFINITY),
            top,
        })
    } else {
        None
    };
    let logits_host = if opts.want_logits { logits_host } else { Vec::new() };

    // Step 3: return ScratchBuffers to gc for the next decode step. Without
    // this the buf would be dropped here and ~62 GPU buffers would be freed,
    // forcing a fresh alloc on the next token.
    gc.scratch = Some(buf);

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: hidden_out,
        all_hidden_states: None,
        next_token: Some(next_token),
        logprobs,
    })
}


