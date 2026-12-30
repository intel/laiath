// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! muse-glimmer prefill entry points (peer of `llama/prefill.rs`).
//!
//! - `forward_muse_glimmer_prefill`   - cacheless entry (unsupported: K/V live in a paged pool).
//! - `prefill_with_cache_muse_glimmer` - first chunk (`session.pos == 0`).
//! - `prefill_from_pos_muse_glimmer`   - chunk at `start_pos > 0`.
//!
//! Both cached entries run the same chunk body: embedding lookup -> weightless RMSNorm (host)
//! -> N x [`muse_glimmer_layer_forward`] (K/V into the paged pool at `[start_pos, start_pos + len)`)
//! -> `output_norm` -> `output` on the last row -> the logits head (`logit_scale`, then softcap),
//! so the returned logits are the post-softcap row, as in decode.
//! The driver emits no token: sampling and stop stay in the engine callers.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

use super::decode::{embedding_norm_host, muse_glimmer_output_matvec};
use super::layer::{muse_glimmer_layer_forward, LayerKind, LayerMode, MuseGlimmerDims};
use crate::model::forward::gemma4::prefill_dense_m_bucket;
use crate::model::forward::llama::layer::PagedKv;
use crate::model::forward::qwen::phase_state::{capture_tap_gpu, EXTRACT_LAYERS};
use crate::model::forward::llama::take_or_alloc_chunk_scratch;
use crate::model::forward_result::ForwardResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::{embed_lookup, save_npy};
use crate::model::weights::{tensor_dtype, LayerWeights, ModelWeights};

/// Cacheless prefill: attention reads K/V from the paged pool, so a call without a cache
/// cannot run. Fail loudly, never fall back to the Qwen path.
pub fn forward_muse_glimmer_prefill(
    _weights: &ModelWeights,
    _input_ids: &[u32],
    _gpu: &GpuDevice,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::bail!("muse-glimmer has no cacheless forward; it requires a paged KV cache")
}

/// First-chunk prefill into an empty session.
pub fn prefill_with_cache_muse_glimmer(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::ensure!(
        session.pos == 0,
        "prefill_with_cache_muse_glimmer requires an empty session (pos == 0), got {}", session.pos
    );
    prefill_chunk_muse_glimmer(weights, input_ids, session, gpu, gpu_cache, 0)
}

/// Chunked-resume prefill at absolute position `start_pos`.
pub fn prefill_from_pos_muse_glimmer(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::ensure!(
        session.pos == start_pos,
        "prefill_from_pos_muse_glimmer: session.pos {} != start_pos {start_pos}", session.pos
    );
    prefill_chunk_muse_glimmer(weights, input_ids, session, gpu, gpu_cache, start_pos)
}

fn prefill_chunk_muse_glimmer(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    let new_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let total_seq_k = start_pos + new_len;
    let cfg = weights.config.muse_glimmer.as_ref()
        .ok_or_else(|| anyhow::anyhow!("muse-glimmer prefill on a model without a muse-glimmer config"))?;

    // Hidden-state dumps only for a prompt starting at position 0 (shapes match HF).
    let dump_dir = if start_pos == 0 { laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok() } else { None };
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).ok();
        eprintln!("[forward_muse_glimmer] Dumping hidden states to {dir}");
    }

    anyhow::ensure!(new_len > 0, "muse-glimmer prefill: input_ids must not be empty");
    anyhow::ensure!(
        total_seq_k <= session.max_context,
        "muse-glimmer prefill: context overflow {start_pos} + {new_len} > {}", session.max_context
    );
    let gc = gpu_cache.ok_or_else(|| anyhow::anyhow!("muse-glimmer prefill requires Some(gpu_cache)"))?;
    crate::model::session_cache::set_spare_scratch_keep();

    // Persistent chunk scratch, reused across chunks and requests (as llama / gemma4).
    let mut buf = take_or_alloc_chunk_scratch(
        &mut gc.chunked_scratch,
        &mut gc.chunked_scratch_seq_len,
        new_len,
        prefill_dense_m_bucket,
        |alloc_len| match crate::model::session_cache::spare_scratch_take(
            crate::model::session_cache::SpareFlavor::Chunked, |cap, _| cap == alloc_len,
        ) {
            Some((b, _)) => Ok(b),
            None => ScratchBuffers::alloc_soa(gpu, alloc_len, 1, weights),
        },
    )?;

    // Absolute positions of the new rows (sliding-layer RoPE; global layers carry none).
    let pos_ids: Vec<i32> = (start_pos as i32..total_seq_k as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup, then the weightless embedding RMSNorm on the host.
    let hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let mut h = embed_lookup(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size)?;
        debug_assert_eq!(h.len(), new_len * hidden_size);
        embedding_norm_host(&mut h, hidden_size, cfg.rms_eps);
        h
    };
    buf.hidden.copy_from_host(&hidden_host)?;
    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_emb.npy"),
            &hidden_host,
            &[new_len, hidden_size],
        );
    }

    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;
    // Block table must cover [start_pos, total_seq_k) before the paged writes.
    gc.ensure_paged_block_capacity_self(total_seq_k - 1)?;

    let inter = weights.gguf.get_u32("muse-glimmer.feed_forward_length")? as usize;
    let dims_for = |il: usize| {
        let global = cfg.layer_global[il];
        MuseGlimmerDims {
            mode: LayerMode::Prefill,
            hidden: hidden_size,
            n_heads: weights.n_heads,
            n_kv: weights.n_kv_heads,
            head_dim: weights.head_dim,
            inter,
            seq_q: new_len,
            pos_start: start_pos,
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
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer prefill requires fa_block_tables_dev populated"))?
            [fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!("muse-glimmer prefill requires the bf16 paged KV backing"))?;
        let kv = PagedKv {
            k_pool: backing.k_mut_ptr(fa_rank),
            v_pool: backing.v_mut_ptr(fa_rank),
            block_table,
            page_size: page_size_i32,
            fa_layer_rank: fa_rank as i32,
            blocks_per_session,
            total_pool_blocks: backing.blocks_for(fa_rank) as i32,
        };
        muse_glimmer_layer_forward(layer, weights, &mut buf, gpu, &dims_for(il), kv)?;
        // Hidden tap for the speculative drafter: the post-layer hidden of the new rows, same call as the
        // Qwen prefill. Nothing happens when no extract list is installed.
        EXTRACT_LAYERS.with(|el| {
            if let Some(ref layers) = *el.borrow() {
                if let Some(li) = layers.iter().position(|&l| l == il) {
                    capture_tap_gpu(li, layers.len(), hidden_size, new_len, &buf.hidden);
                }
            }
        });
        if let Some(ref dir) = dump_dir {
            gpu.sync();
            let mut h = vec![0.0f32; new_len * hidden_size];
            buf.hidden.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("hidden_after_layer_{il:02}.npy")),
                &h,
                &[new_len, hidden_size],
            );
        }
    }

    // Final RMSNorm over all new rows, then `output` on the last row only.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            new_len as i32, hidden_size as i32, cfg.rms_eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("muse-glimmer final norm failed (rc={rc})"));
    }
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().add((new_len - 1) * hidden_size) };
    // Step-0 final-norm hidden (output input) for the decode oracle; best-effort.
    let dump_final = laiath_diag::diag_env!("LAIATH_DUMP_FINAL_HIDDEN").ok().filter(|s| !s.is_empty());
    if let Some(ref dir) = dump_final {
        let mut all = vec![0.0f32; new_len * hidden_size];
        match buf.scratch.copy_to_host(&mut all) {
            Ok(()) => {
                let bytes: Vec<u8> = all[(new_len - 1) * hidden_size..].iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = std::path::Path::new(dir).join("hidden_step0.f32");
                if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, bytes)) {
                    eprintln!("[forward_muse_glimmer] final hidden dump write failed {}: {e}", path.display());
                }
            }
            Err(e) => eprintln!("[forward_muse_glimmer] final hidden dump read failed: {e}"),
        }
    }
    let rc = muse_glimmer_output_matvec(weights, last_hidden_ptr, buf.logits.as_mut_ptr(), hidden_size, gpu);
    if rc != 0 {
        return Err(anyhow::anyhow!("muse-glimmer output matvec failed (rc={rc})"));
    }
    // Logits head in place (scale, then softcap): the host row below is the post-softcap row.
    let n_vocab = weights.vocab_size;
    let rc = unsafe {
        laiath_kernels::elementwise::laiath_esimd_mul_scalar(buf.logits.as_mut_ptr(), cfg.logit_scale, n_vocab as i32)
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("muse-glimmer logit scale failed (rc={rc})"));
    }
    if cfg.final_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(buf.logits.as_mut_ptr(), cfg.final_softcap, n_vocab as i32)
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("muse-glimmer logit softcap failed (rc={rc})"));
        }
    }

    let mut logits_host = vec![0.0f32; n_vocab];
    buf.logits.copy_to_host(&mut logits_host)?;
    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_logits_last.npy"),
            &logits_host,
            &[1, n_vocab],
        );
    }
    // No LAIATH_DUMP_LOGITS row here: the engine writes the prefill row from these returned
    // post-softcap logits under the request id (laiath-engine state.rs); a second row from the
    // forward would add a seq-0 duplicate per request (and one per chunk).

    session.pos = total_seq_k;
    gc.chunked_scratch = Some(buf);

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: None,
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}
