// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Llama-arch single-token decode (dense, all full attention; MiniCPM5-2B).
//!
//! Peer of `forward/gemma4/decode.rs`. `decode_step_impl_qwen` returns into
//! [`decode_step_llama`] when `arch_dispatch::is_llama(weights)`.
//!
//! Per layer it runs the same `llama_layer_forward` op schedule as prefill
//! (`LlamaDims { seq_q: 1, pos_start: pos }`); the layer's attention op takes
//! the K2 paged HD 128 decode kernel for `seq_q == 1` (hard error on any
//! non-zero return, no fallback). The new K/V row is written at `pos` before
//! attention reads `[0, pos + 1)`.
//!
//! No MTP and no hidden-state export: `hidden_state` is always `None`.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::GpuDevice;

use super::layer::{llama_layer_forward, LlamaDims, PagedKv};
use crate::model::forward_result::{DecodeOpts, ForwardResult, TokenLogprobs, MAX_TOP_LOGPROBS_K};
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::utils::embed_lookup;
use crate::model::weights::{tensor_dtype, LayerWeights, ModelWeights};

/// One decode step for a llama model: embeds `token_id`, runs every layer at
/// absolute position `session.pos`, applies the final norm and `lm_head`, and
/// returns the greedy `next_token` (device argmax, or the logprobs top-1) plus
/// full logits when `opts.want_logits`. Advances `session.pos` by one.
pub fn decode_step_llama(
    weights: &ModelWeights,
    token_id: u32,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    opts: DecodeOpts,
) -> Result<ForwardResult, anyhow::Error> {
    let pos = session.pos;

    anyhow::ensure!(pos > 0, "llama decode_step requires a prefilled session (pos > 0)");
    anyhow::ensure!(
        pos + 1 <= session.max_context,
        "llama decode: context overflow {} > {}", pos + 1, session.max_context
    );
    let gc = gpu_cache.ok_or_else(|| anyhow::anyhow!("llama decode requires Some(gpu_cache)"))?;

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

    buf.positions.copy_from_host(&[pos as i32])?;

    // Embedding lookup (no embedding scale for llama).
    let hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, &[token_id], hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), hidden_size);
    buf.hidden.copy_from_host(&hidden_host)?;

    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;
    // Block table must cover the page of the new token before the paged write.
    gc.ensure_paged_block_capacity_self(pos)?;

    let dims = LlamaDims {
        hidden: hidden_size,
        n_heads: weights.n_heads,
        n_kv: weights.n_kv_heads,
        head_dim: weights.head_dim,
        inter: weights.gguf.get_u32("llama.feed_forward_length")? as usize,
        seq_q: 1,
        pos_start: pos,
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
            .ok_or_else(|| anyhow::anyhow!("llama decode requires fa_block_tables_dev populated"))?
            [fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!("llama decode requires the bf16 paged KV backing"))?;
        let kv = PagedKv {
            k_pool: backing.k_mut_ptr(fa_rank),
            v_pool: backing.v_mut_ptr(fa_rank),
            block_table,
            page_size: page_size_i32,
            fa_layer_rank: fa_rank as i32,
            blocks_per_session,
            total_pool_blocks: backing.blocks_for(fa_rank) as i32,
        };
        llama_layer_forward(layer, weights, buf, gpu, &dims, kv)?;
        // No per-layer sync: the in-order queue serializes layers and the
        // argmax / logits D->H below is the only host barrier.
    }

    // Final norm (multi-thread reduce at seq_len 1) + lm_head.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm_mt(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            1, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("llama decode final norm failed (rc={rc})"));
    }
    let dump = laiath_diag::diag_env!("LAIATH_DUMP_FINAL_HIDDEN").ok().filter(|s| !s.is_empty());
    if dump.is_some() {
        let filter = laiath_diag::diag_env!("LAIATH_DUMP_FINAL_HIDDEN_POS").ok();
        let scratch = &buf.scratch;
        dump_final_hidden(dump.as_deref(), filter.as_deref(), pos, hidden_size, |h| {
            scratch.copy_to_host(h).map_err(Into::into)
        });
    }
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        // Caller role: the llama-arch lm_head (the only Q6_K m=1 call that may take the <8,1> lm_head config).
        crate::model::utils::quant_matvec_batched_soa_kq_role(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            buf.scratch.as_ptr(),
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
            laiath_kernels::dequant::Q6kM1Role::LlamaLmHead,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("llama decode LM head matvec failed (rc={rc})"));
    }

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
            return Err(anyhow::anyhow!("llama decode logprobs kernel failed (rc={rc})"));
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
            return Err(anyhow::anyhow!("llama decode GPU argmax failed (rc={rc})"));
        }
        let mut argmax_host = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut argmax_host)?;
        (argmax_host[0] as u32, None)
    };

    let logits_host = if opts.want_logits {
        let mut h = vec![0.0f32; weights.vocab_size];
        buf.logits.copy_to_host(&mut h)?;
        h
    } else {
        Vec::new()
    };

    session.pos = pos + 1;

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: None,
        all_hidden_states: None,
        next_token: Some(next_token),
        logprobs: token_logprobs,
    })
}

/// `LAIATH_DUMP_FINAL_HIDDEN_POS` filter: `None` selects every position, else a
/// comma list of absolute positions; malformed tokens are ignored.
fn final_hidden_dump_wanted(pos: usize, filter: Option<&str>) -> bool {
    match filter {
        None => true,
        Some(list) => list.split(',').filter_map(|t| t.trim().parse::<usize>().ok()).any(|p| p == pos),
    }
}

/// Best-effort write of the post-final-norm f32 hidden as `<dir>/hidden_pos<pos>.f32`
/// (raw little-endian). `dir == None` returns before `read` runs. Errors go to
/// stderr and never abort the forward pass.
fn dump_final_hidden(
    dir: Option<&str>,
    filter: Option<&str>,
    pos: usize,
    hidden_size: usize,
    read: impl FnOnce(&mut [f32]) -> Result<()>,
) {
    let Some(dir) = dir else { return };
    if !final_hidden_dump_wanted(pos, filter) {
        return;
    }
    let mut h = vec![0.0f32; hidden_size];
    if let Err(e) = read(&mut h) {
        eprintln!("[llama decode] final hidden dump read failed at pos {pos}: {e}");
        return;
    }
    let bytes: Vec<u8> = h.iter().flat_map(|v| v.to_le_bytes()).collect();
    let path = std::path::Path::new(dir).join(format!("hidden_pos{pos}.f32"));
    if let Err(e) = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, bytes)) {
        eprintln!("[llama decode] final hidden dump write failed {}: {e}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_hidden_dump_wanted_filter_none_is_every_pos() {
        assert!(final_hidden_dump_wanted(0, None));
        assert!(final_hidden_dump_wanted(12345, None));
    }

    #[test]
    fn final_hidden_dump_wanted_position_set_and_malformed_token() {
        assert!(final_hidden_dump_wanted(5, Some("5,7")));
        assert!(final_hidden_dump_wanted(7, Some("5, 7")));
        assert!(!final_hidden_dump_wanted(6, Some("5,7")));
        assert!(!final_hidden_dump_wanted(0, Some("5,x,7")));
        assert!(final_hidden_dump_wanted(7, Some("5,x,7")));
        assert!(!final_hidden_dump_wanted(1, Some("")));
    }

    #[test]
    fn final_hidden_dump_unset_path_is_noop() {
        dump_final_hidden(None, None, 3, 8, |_| panic!("buffer read on the unset path"));
        // Filtered-out position also reads nothing.
        dump_final_hidden(Some("unused-dir"), Some("9"), 3, 8, |_| panic!("buffer read for unwanted pos"));
    }

    #[test]
    fn final_hidden_dump_writes_raw_le_file() {
        let d = std::env::temp_dir().join(format!("laiath_final_hidden_dump_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        dump_final_hidden(d.to_str(), Some("4"), 4, 3, |h| { h.copy_from_slice(&[1.0, -2.0, 0.5]); Ok(()) });
        let b = std::fs::read(d.join("hidden_pos4.f32")).unwrap();
        assert_eq!(b.len(), 12);
        assert_eq!(f32::from_le_bytes(b[4..8].try_into().unwrap()), -2.0);
        let _ = std::fs::remove_dir_all(&d);
    }
}
