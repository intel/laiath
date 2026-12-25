// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Llama-arch prefill entry points (dense, all full attention).
//!
//! - `forward_llama_prefill`   - cacheless entry (unsupported: K1 reads a paged pool).
//! - `prefill_with_cache_llama` - first chunk (`session.pos == 0`).
//! - `prefill_from_pos_llama`   - chunk at `start_pos > 0`.
//!
//! Both cached entries run the same chunk body: embed -> N x
//! [`llama_layer_forward`] (K/V written into the paged pool at
//! `[start_pos, start_pos + len)`, attention over `[0, start_pos + len)`) ->
//! final RMSNorm -> `lm_head` on the last row.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

use super::take_or_alloc_chunk_scratch;
use super::layer::{llama_layer_forward, LlamaDims, PagedKv};
use crate::model::forward::gemma4::prefill_dense_m_bucket;
use crate::model::forward_result::ForwardResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::{embed_lookup, save_npy};
use crate::model::weights::{tensor_dtype, LayerWeights, ModelWeights};

/// Cacheless prefill. The HD 128 attention kernel reads K/V from the paged
/// pool, so a call without a cache cannot run: fail loudly, never fall back
/// to the Qwen path.
pub fn forward_llama_prefill(
    _weights: &ModelWeights,
    _input_ids: &[u32],
    _gpu: &GpuDevice,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::bail!("llama (MiniCPM5) has no cacheless forward; it requires a paged KV cache")
}

/// First-chunk prefill into an empty session.
pub fn prefill_with_cache_llama(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::ensure!(
        session.pos == 0,
        "prefill_with_cache_llama requires an empty session (pos == 0), got {}", session.pos
    );
    prefill_chunk_llama(weights, input_ids, session, gpu, gpu_cache, 0)
}

/// Chunked-resume prefill at absolute position `start_pos`.
pub fn prefill_from_pos_llama(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    anyhow::ensure!(
        session.pos == start_pos,
        "prefill_from_pos_llama: session.pos {} != start_pos {start_pos}", session.pos
    );
    prefill_chunk_llama(weights, input_ids, session, gpu, gpu_cache, start_pos)
}

fn prefill_chunk_llama(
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

    // Hidden-state dumps only for a prompt starting at position 0 (shapes match HF).
    let dump_dir = if start_pos == 0 { laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok() } else { None };
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).ok();
        eprintln!("[forward_llama] Dumping hidden states to {dir}");
    }

    anyhow::ensure!(new_len > 0, "llama prefill: input_ids must not be empty");
    anyhow::ensure!(
        total_seq_k <= session.max_context,
        "llama prefill: context overflow {start_pos} + {new_len} > {}", session.max_context
    );
    let gc = gpu_cache.ok_or_else(|| anyhow::anyhow!("llama prefill requires Some(gpu_cache)"))?;
    crate::model::session_cache::set_spare_scratch_keep();

    // Persistent chunk scratch, reused across chunks and requests (as gemma4).
    // Bucketed capacity: the dense GEMMs dispatch at prefill_dense_m_bucket(M). The
    // tag is set to the new buffer's capacity exactly (an error drops the taken buffer).
    let mut buf = take_or_alloc_chunk_scratch(
        &mut gc.chunked_scratch,
        &mut gc.chunked_scratch_seq_len,
        new_len,
        prefill_dense_m_bucket,
        |alloc_len| match crate::model::session_cache::spare_scratch_take(
            crate::model::session_cache::SpareFlavor::Chunked, |cap, _| cap == alloc_len,
        ) {
            // The previous request's released scratch: no fresh shared-USM allocation (~100 ms at 4096 rows).
            Some((b, _)) => Ok(b),
            None => ScratchBuffers::alloc_soa(gpu, alloc_len, 1, weights),
        },
    )?;

    // Absolute positions of the new rows for RoPE.
    let pos_ids: Vec<i32> = (start_pos as i32..total_seq_k as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup (no embedding scale for llama).
    let hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), new_len * hidden_size);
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

    let dims = LlamaDims {
        hidden: hidden_size,
        n_heads: weights.n_heads,
        n_kv: weights.n_kv_heads,
        head_dim: weights.head_dim,
        inter: weights.gguf.get_u32("llama.feed_forward_length")? as usize,
        seq_q: new_len,
        pos_start: start_pos,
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
            .ok_or_else(|| anyhow::anyhow!("llama prefill requires fa_block_tables_dev populated"))?
            [fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!("llama prefill requires the bf16 paged KV backing"))?;
        let kv = PagedKv {
            k_pool: backing.k_mut_ptr(fa_rank),
            v_pool: backing.v_mut_ptr(fa_rank),
            block_table,
            page_size: page_size_i32,
            fa_layer_rank: fa_rank as i32,
            blocks_per_session,
            // True physical block count of this layer's pool slice.
            total_pool_blocks: backing.blocks_for(fa_rank) as i32,
        };
        llama_layer_forward(layer, weights, &mut buf, gpu, &dims, kv)?;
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

    // Final RMSNorm, then lm_head on the last row only.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            new_len as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("llama final norm failed (rc={rc})"));
    }
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().add((new_len - 1) * hidden_size) };
    // Step-0 final-norm hidden (lm_head input) for the decode oracle; best-effort.
    let dump_final = laiath_diag::diag_env!("LAIATH_DUMP_FINAL_HIDDEN").ok().filter(|s| !s.is_empty());
    if let Some(ref dir) = dump_final {
        let mut all = vec![0.0f32; new_len * hidden_size];
        match buf.scratch.copy_to_host(&mut all) {
            Ok(()) => {
                let bytes: Vec<u8> = all[(new_len - 1) * hidden_size..].iter().flat_map(|v| v.to_le_bytes()).collect();
                let path = std::path::Path::new(dir).join("hidden_step0.f32");
                if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, bytes)) {
                    eprintln!("[forward_llama] final hidden dump write failed {}: {e}", path.display());
                }
            }
            Err(e) => eprintln!("[forward_llama] final hidden dump read failed: {e}"),
        }
    }
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        // Caller role: the llama-arch lm_head (the only Q6_K m=1 call that may take the <8,1> lm_head config).
        crate::model::utils::quant_matvec_batched_soa_kq_role(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
            laiath_kernels::dequant::Q6kM1Role::LlamaLmHead,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("llama LM head matvec failed (rc={rc})"));
    }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;
    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_logits_last.npy"),
            &logits_host,
            &[1, weights.vocab_size],
        );
    }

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
