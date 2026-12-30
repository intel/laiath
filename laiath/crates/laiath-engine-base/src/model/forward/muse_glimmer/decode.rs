// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! muse-glimmer single-token decode and the logits head.
//!
//! Peer of `forward/llama/decode.rs`. Per token: embedding lookup (Q4_K) -> weightless
//! RMSNorm (eps = the GGUF rms eps) -> every layer at absolute position `session.pos`
//! (`muse_glimmer_layer_forward`, window 2048 on sliding layers, 0 on global layers) ->
//! `output_norm` -> `output` -> logits head `softcap * tanh(logit_scale * x / softcap)`.
//!
//! The head is applied in place to the buffer the sampler, the argmax and the logprobs kernels
//! read, and `LAIATH_DUMP_LOGITS` dumps that same post-softcap buffer.
//! The driver emits no token decision of its own: sampling and stop stay in the engine callers,
//! which route through `eos_mask_min_tokens_for_model`.
//!
//! The head reference function and the host embedding norm compile without `sycl`; only the
//! driver is `sycl`-gated.

/// CPU reference of the logits head, in place: `x = logit_scale * x`, then
/// `x = softcap * tanh(x / softcap)` (scale before softcap; `softcap <= 0` means no softcap).
pub fn muse_glimmer_logits_head(logits: &mut [f32], logit_scale: f32, softcap: f32) {
    for x in logits.iter_mut() {
        let scaled = *x * logit_scale;
        *x = if softcap > 0.0 { softcap * (scaled / softcap).tanh() } else { scaled };
    }
}

/// Weightless RMSNorm (embedding norm) in place over rows of `hidden`:
/// `x = x / sqrt(mean(x^2) + eps)`. Done on the host: the embedding rows are looked up on the host
/// already, so no device ones-weight is needed.
#[cfg_attr(not(any(feature = "sycl", test)), allow(dead_code))]
pub(in crate::model) fn embedding_norm_host(rows: &mut [f32], hidden: usize, eps: f32) {
    for row in rows.chunks_mut(hidden) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
        let s = 1.0 / (ms + eps).sqrt();
        for v in row.iter_mut() {
            *v *= s;
        }
    }
}

#[cfg(feature = "sycl")]
pub use driver::decode_step_muse_glimmer;
#[cfg(feature = "sycl")]
pub(in crate::model) use driver::muse_glimmer_output_matvec;
#[cfg(feature = "sycl")]
#[allow(unused_imports)]
pub(crate) use driver::apply_logits_head_device;

#[cfg(feature = "sycl")]
mod driver {
    use anyhow::Result;
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use laiath_kernels::gpu::GpuDevice;

    use super::super::layer::{muse_glimmer_layer_forward, LayerKind, LayerMode, MuseGlimmerDims};
    use super::embedding_norm_host;
    use crate::model::forward::llama::layer::PagedKv;
    use crate::model::forward_result::{DecodeOpts, ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};
    use crate::model::scratch::ScratchBuffers;
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::utils::{embed_lookup, quant_matvec_batched_soa_kq};
    use crate::model::weights::{tensor_dtype, LayerWeights, ModelWeights};

    /// Output projection of one final-norm row (`input`, `hidden_size` f32) into `logits` (`vocab_size` f32): the m = 1
    /// lm_head of decode and of the last prefill row, so the first generated token and later tokens use the same
    /// kernel. A Q4_K `output` with SoA planes first tries the muse-glimmer lm_head entry (202048 x 6656, K split 2);
    /// its -1 (shape or alignment declined, nothing launched) falls through to the shared dispatcher, as do all other
    /// output quants. Returns the kernel rc (0 = ok).
    pub(in crate::model) fn muse_glimmer_output_matvec(
        weights: &ModelWeights, input: *const f32, logits: *mut f32, hidden_size: usize, gpu: &GpuDevice,
    ) -> i32 {
        use crate::model::weights::KQuantSoa;
        if weights.output_dtype == 12 {
            if let Some(KQuantSoa::Q4K { d, dmin, scales, qs }) = &weights.output_kq_soa {
                let rc = unsafe {
                    laiath_kernels::dequant::laiath_muse_glimmer_q4k_lm_head_m1_soa(
                        d.as_ptr(), dmin.as_ptr(), scales.as_ptr(), qs.as_ptr(), input, logits,
                        weights.vocab_size as i32, hidden_size as i32)
                };
                if rc != -1 {
                    if rc == 0 {
                        static MG_LM_HEAD_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                        if !MG_LM_HEAD_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("[laiath] KERNEL-TIER op=lm_head dtype=Q4_K tier=muse_glimmer_q4k_lm_head_ks2");
                        }
                    }
                    return rc;
                }
            }
        }
        let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
        unsafe {
            quant_matvec_batched_soa_kq(
                weights.output_dtype,
                weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
                input, logits,
                1, weights.vocab_size as i32, hidden_size as i32, gpu,
            )
        }
    }

    /// Apply the logits head in place on `n` device logits: `* logit_scale`, then the softcap.
    pub(crate) fn apply_logits_head_device(
        logits: *mut f32, n: usize, logit_scale: f32, softcap: f32,
    ) -> Result<()> {
        let rc = unsafe { laiath_kernels::elementwise::laiath_esimd_mul_scalar(logits, logit_scale, n as i32) };
        if rc != 0 {
            return Err(anyhow::anyhow!("muse-glimmer logit scale failed (rc={rc})"));
        }
        if softcap > 0.0 {
            let rc = unsafe { laiath_kernels::elementwise::laiath_esimd_logit_softcap(logits, softcap, n as i32) };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer logit softcap failed (rc={rc})"));
            }
        }
        Ok(())
    }

    /// One decode step for a muse-glimmer model: embeds `token_id`, runs every layer at absolute
    /// position `session.pos`, applies the final norm, `output` and the logits head, and returns
    /// the greedy `next_token` (device argmax, or the logprobs top-1) plus full post-softcap logits
    /// when `opts.want_logits`. Advances `session.pos` by one.
    pub fn decode_step_muse_glimmer(
        weights: &ModelWeights,
        token_id: u32,
        session: &mut crate::cache::Session,
        gpu: &GpuDevice,
        gpu_cache: Option<&mut GpuSessionCache>,
        opts: DecodeOpts,
    ) -> Result<ForwardResult, anyhow::Error> {
        let pos = session.pos;

        anyhow::ensure!(pos > 0, "muse-glimmer decode_step requires a prefilled session (pos > 0)");
        anyhow::ensure!(
            pos + 1 <= session.max_context,
            "muse-glimmer decode: context overflow {} > {}", pos + 1, session.max_context
        );
        let gc = gpu_cache.ok_or_else(|| anyhow::anyhow!("muse-glimmer decode requires Some(gpu_cache)"))?;

        // Persistent seq_len = 1 scratch, reused across decode steps.
        if gc.scratch.is_none() {
            gc.scratch = Some(ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?);
        }
        let mut buf = gc.scratch.take().unwrap();

        // The scratch goes back to the cache on every exit, error included.
        let result = decode_body(weights, token_id, session, gpu, gc, &mut buf, opts);
        gc.scratch = Some(buf);
        result
    }

    fn decode_body(
        weights: &ModelWeights,
        token_id: u32,
        session: &mut crate::cache::Session,
        gpu: &GpuDevice,
        gc: &mut GpuSessionCache,
        buf: &mut ScratchBuffers,
        opts: DecodeOpts,
    ) -> Result<ForwardResult, anyhow::Error> {
        let pos = session.pos;
        let hidden_size = weights.hidden_size;
        let cfg = weights.config.muse_glimmer.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer decode on a model without a muse-glimmer config"))?;

        buf.positions.copy_from_host(&[pos as i32])?;

        // Embedding lookup, then the weightless embedding RMSNorm.
        let hidden_host = {
            let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
            let mut h = embed_lookup(&weights.token_embd_cpu, embd_dtype, &[token_id], hidden_size)?;
            debug_assert_eq!(h.len(), hidden_size);
            embedding_norm_host(&mut h, hidden_size, cfg.rms_eps);
            h
        };
        buf.hidden.copy_from_host(&hidden_host)?;

        let page_size_i32 = gc.page_size as i32;
        let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;
        // Block table must cover the page of the new token before the paged write.
        gc.ensure_paged_block_capacity_self(pos)?;

        let inter = weights.gguf.get_u32("muse-glimmer.feed_forward_length")? as usize;
        let dims_for = |il: usize| {
            let global = cfg.layer_global[il];
            MuseGlimmerDims {
                mode: LayerMode::Decode,
                hidden: hidden_size,
                n_heads: weights.n_heads,
                n_kv: weights.n_kv_heads,
                head_dim: weights.head_dim,
                inter,
                seq_q: 1,
                pos_start: pos,
                window_len: if global { 0 } else { cfg.sliding_window },
                kind: if global { LayerKind::Global } else { LayerKind::Sliding },
                rms_eps: cfg.rms_eps,
                post_norm_eps: cfg.post_norm_eps,
                verify_dpas: false,
            }
        };

        for il in 0..weights.n_layers {
            let owned_layer;
            let layer: &LayerWeights = if il < weights.layers.len() {
                &weights.layers[il]
            } else {
                owned_layer = weights.load_layer(il, gpu)?;
                &owned_layer
            };

            let (_, fa_rank) = gc.layer_map[il];
            let block_table = gc.fa_block_tables_dev.as_ref()
                .ok_or_else(|| anyhow::anyhow!("muse-glimmer decode requires fa_block_tables_dev populated"))?
                [fa_rank].as_ptr();
            let backing = gc.fa_backing.as_ref()
                .ok_or_else(|| anyhow::anyhow!("muse-glimmer decode requires the bf16 paged KV backing"))?;
            let kv = PagedKv {
                k_pool: backing.k_mut_ptr(fa_rank),
                v_pool: backing.v_mut_ptr(fa_rank),
                block_table,
                page_size: page_size_i32,
                fa_layer_rank: fa_rank as i32,
                blocks_per_session,
                total_pool_blocks: backing.blocks_for(fa_rank) as i32,
            };
            muse_glimmer_layer_forward(layer, weights, buf, gpu, &dims_for(il), kv)?;
            // No per-layer sync: the in-order queue serializes layers and the
            // argmax / logits D->H below is the only host barrier.
        }

        // Final norm (muse-only one-row entry at width 6656, else the shared multi-thread reduce at seq_len 1)
        // + output projection.
        let rc = unsafe {
            let (x, w, y) = (buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr());
            let rc_mg = elementwise::laiath_muse_glimmer_rms_norm_f32_6656(x, w, y, 1, hidden_size as i32, cfg.rms_eps);
            if rc_mg == -1 {
                elementwise::laiath_esimd_rms_norm_mt(x, w, y, 1, hidden_size as i32, cfg.rms_eps)
            } else {
                rc_mg
            }
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("muse-glimmer decode final norm failed (rc={rc})"));
        }
        let rc = muse_glimmer_output_matvec(weights, buf.scratch.as_ptr(), buf.logits.as_mut_ptr(), hidden_size, gpu);
        if rc != 0 {
            return Err(anyhow::anyhow!("muse-glimmer decode output matvec failed (rc={rc})"));
        }
        // Logits head in place: every reader below (argmax, logprobs, host copy, dump) sees the
        // post-softcap values.
        apply_logits_head_device(buf.logits.as_mut_ptr(), weights.vocab_size, cfg.logit_scale, cfg.final_softcap)?;

        // Greedy token on device. `opts.mask_eos` is passed through to the
        // kernels that apply the shared eos mask; the logprobs top-1 equals argmax.
        let eos_flag = if opts.mask_eos { 1 } else { 0 };
        let (next_token, token_logprobs) = if opts.want_logprobs {
            let k = (opts.top_logprobs_k as usize).clamp(1, MAX_TOP_LOGPROBS_K);
            let rc = unsafe {
                elementwise::laiath_logprobs_topk_rows(
                    buf.logits.as_ptr(), weights.vocab_size as i32,
                    opts.eos_id as i32, eos_flag, k as i32,
                    buf.logprobs_lse.as_mut_ptr(),
                    buf.logprobs_ids.as_mut_ptr(),
                    buf.logprobs_logits.as_mut_ptr(),
                    1,
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer decode logprobs kernel failed (rc={rc})"));
            }
            let mut lse = [0.0f32; 1];
            let mut ids = vec![0i32; k];
            let mut logits_top = vec![0.0f32; k];
            buf.logprobs_lse.copy_to_host(&mut lse)?;
            buf.logprobs_ids.copy_to_host(&mut ids)?;
            buf.logprobs_logits.copy_to_host(&mut logits_top)?;
            let top: Vec<(u32, f32)> = ids.iter().zip(logits_top.iter())
                .filter(|&(&id, _)| id >= 0)
                .map(|(&id, &lg)| (id as u32, lg - lse[0]))
                .collect();
            (ids[0] as u32, Some(TokenLogprobs { chosen_logprob: logits_top[0] - lse[0], top }))
        } else {
            let rc = unsafe {
                elementwise::laiath_argmax_f32(
                    buf.logits.as_ptr(), weights.vocab_size as i32,
                    opts.eos_id as i32, eos_flag,
                    buf.argmax_out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(anyhow::anyhow!("muse-glimmer decode GPU argmax failed (rc={rc})"));
            }
            let mut argmax_host = [0i32; 1];
            buf.argmax_out.copy_to_host(&mut argmax_host)?;
            (argmax_host[0] as u32, None)
        };

        // Host copy of the post-softcap row for the caller (`want_logits`). The LAIATH_DUMP_LOGITS
        // row is written by the engine from this return under the request id (laiath-engine
        // state.rs), never here: a forward-level row would duplicate every request as seq 0.
        let logits_host = if opts.want_logits {
            let mut h = vec![0.0f32; weights.vocab_size];
            buf.logits.copy_to_host(&mut h)?;
            h
        } else {
            Vec::new()
        };

        session.pos = pos + 1;

        Ok(ForwardResult {
            logits: if opts.want_logits { logits_host } else { Vec::new() },
            all_logits: None,
            hidden_state: None,
            all_hidden_states: None,
            next_token: Some(next_token),
            logprobs: token_logprobs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCALE: f32 = 0.196_116_13;
    const CAP: f32 = 20.0;

    /// Independent per-element form of the spec: `cap * tanh(scale * x / cap)`.
    fn spec(x: f32) -> f32 {
        CAP * (SCALE * x / CAP).tanh()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_logits_head_order() {
        let xs = [-300.0f32, -80.0, -12.5, -1.0, 0.0, 0.5, 7.0, 40.0, 150.0, 400.0];
        let mut got = xs.to_vec();
        muse_glimmer_logits_head(&mut got, SCALE, CAP);
        for (x, g) in xs.iter().zip(&got) {
            let want = spec(*x);
            assert!((g - want).abs() <= 1e-5 * want.abs().max(1.0), "x={x}: head {g} != spec {want}");
            assert!(g.abs() <= CAP, "x={x}: head output {g} not bounded by the softcap {CAP}");
        }

        // Positive control: the swapped order (softcap first, then scale) must differ from the head
        // at a large input, so a swap in the implementation cannot pass the equalities above.
        let x = 150.0f32;
        let swapped = SCALE * (CAP * (x / CAP).tanh());
        let mut one = [x];
        muse_glimmer_logits_head(&mut one, SCALE, CAP);
        assert!((one[0] - swapped).abs() > 1.0, "swapped-order control not detected: {} vs {swapped}", one[0]);

        // softcap <= 0 is scale only (no softcap).
        let mut plain = [3.0f32, -4.0];
        muse_glimmer_logits_head(&mut plain, 0.5, 0.0);
        assert_eq!(plain, [1.5, -2.0]);
        println!("MUSE-GLIMMER-LOGITS-HEAD scale={SCALE} cap={CAP} bound_ok=true");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn muse_glimmer_embedding_norm_is_weightless_rms() {
        let mut row = vec![3.0f32, -4.0, 0.0, 0.0];
        embedding_norm_host(&mut row, 4, 0.0);
        // rms = sqrt(25 / 4) = 2.5
        assert!((row[0] - 1.2).abs() < 1e-6 && (row[1] + 1.6).abs() < 1e-6, "{row:?}");
        // each row of a batch is normalised on its own
        let mut two = vec![3.0f32, -4.0, 6.0, -8.0];
        embedding_norm_host(&mut two, 2, 0.0);
        assert!((two[0] - two[2]).abs() < 1e-6 && (two[1] - two[3]).abs() < 1e-6, "{two:?}");
    }
}
