// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DFlash speculative decode driver.
//!
//! `modeling_dflash.py::DFlashDraftModel::spec_generate`
//! (lines 226–313) against LAIATH's own primitives:
//!
//!   - `dense_prefill` for target prefill AND per-round verify (the
//!     function is polymorphic on `session.pos` and per-position argmax).
//!   - `dflash_forward` for the 5-layer draft cross-attention propose.
//!   - Target `lm_head` GEMM (oneDNN BF16) for the draft's own logits.
//!   - A host-side argmax across `[block_size-1, vocab]` logits.
//!
//! ## Round layout (greedy, temperature=0)
//!
//! ```text
//! block[0]          = last_accepted_token  (already known)
//! block[1..B]       = MASK × (B-1)                  // will be filled by draft
//! noise_embedding   = target.embed(block)           // [B, hidden]
//! draft_hidden      = dflash_forward(noise, thc)    // [B, hidden]
//! draft_logits      = target.lm_head(draft_hidden[-B+1:])   // [B-1, vocab]
//! draft_ids         = argmax(draft_logits)          // [B-1]
//! block[1..B]       = draft_ids
//! verify_result     = dense_prefill(block, session, want=TARGET_LAYER_IDS,
//!                                    return_argmax_ids=true)
//! posterior         = verify_result.argmax_ids      // [B]
//! accept_len        = cumprod(draft_ids == posterior[..B-1]).sum()
//! output_ids       += block[..accept_len+1] ++ posterior[accept_len]
//! session.pos       = start + accept_len + 1          // rollback / crop
//! thc              += interleave5(verify_hidden[..accept_len+1])
//! ```
//!
//! Reference: `$LAIATH_MODEL_DIR/Qwen3-8B-DFlash-b16/modeling_dflash.py`.


#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail, Result};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[cfg(feature = "sycl")]
use crate::model::dense::{dense_prefill, DenseSession, Qwen3DenseWeights};
#[cfg(feature = "sycl")]
use crate::model::drafts::dflash::{dflash_forward, DFlashCtxCache, DFlashRoundScratch};
#[cfg(feature = "sycl")]
use crate::model::weights_dflash::DFlashWeights;

// ---------------------------------------------------------------------------
// Config + result
// ---------------------------------------------------------------------------

/// Configuration for a single `dflash_generate` invocation.
#[derive(Clone, Debug)]
pub struct DFlashGenerateConfig {
    /// `block_size` from the DFlash config — number of tokens per round.
    /// `B-1` drafts + 1 bonus are produced per round in the best case.
    pub block_size: usize,
    /// Maximum new tokens to emit past the prompt (post-mask-strip). Acts
    /// as a ceiling — generation also stops on EOS.
    pub max_new_tokens: usize,
    /// Mask-token id to splat into MASK slots of the round's block. Must
    /// be a reserved/zero-embedding row in the target's `token_embd` so
    /// the draft sees a zero-ish input (matches reference: 151669 for
    /// Qwen3-8B via `tokenizer.add_special_tokens`).
    pub mask_token_id: u32,
    /// Early-exit tokens (EOS / stop-ids). Generation stops as soon as
    /// any of these appears in the output stream after the prompt.
    pub stop_token_ids: Vec<u32>,
    /// If set, cap session KV growth at this many positions. Defaults to
    /// `prompt_len + max_new_tokens + block_size` when `None`.
    pub max_context: Option<usize>,
}

/// Result of a `dflash_generate` run.
pub struct DFlashGenerateResult {
    /// Full output stream: prompt prefix followed by generated tokens.
    /// Mask-token IDs are stripped. If a stop token hit, the stream is
    /// truncated at its first occurrence (inclusive) in the new-tokens
    /// suffix.
    pub output_ids: Vec<u32>,
    /// Per-round count of accepted tokens (each = `acceptance_length + 1`).
    /// Sums to `output_ids.len() - prompt_len`.
    pub acceptance_lengths: Vec<usize>,
    /// Number of spec-decode rounds executed.
    pub rounds: usize,
}

// ---------------------------------------------------------------------------
// Per-call scratch — reused across every round
// ---------------------------------------------------------------------------

#[cfg(feature = "sycl")]
struct DFlashDriverScratch {
    /// `[max_ctx, n_extract * hidden]` F32 on GPU — target_hidden_cat upload.
    thc_gpu: DeviceBuffer<f32>,
    /// `[block_size]` i32 on GPU — holds `block_output_ids` for embed lookup.
    block_ids_gpu: DeviceBuffer<i32>,
    /// `[block_size, hidden]` F32 on GPU — noise_embedding after embed lookup.
    noise_f32: DeviceBuffer<f32>,
    /// `[block_size - 1, hidden]` BF16 on GPU — last B-1 rows of draft_hidden
    /// cast to BF16 for the lm_head matmul.
    draft_hidden_bf16: DeviceBuffer<u16>,
    /// `[block_size - 1, vocab]` F32 on GPU — draft_logits from lm_head.
    draft_logits_gpu: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
impl DFlashDriverScratch {
    fn alloc(
        block_size: usize,
        hidden: usize,
        vocab: usize,
        n_extract: usize,
        max_ctx: usize,
        gpu: &GpuDevice,
    ) -> Result<Self> {
        let thc_gpu = gpu.alloc::<f32>(max_ctx * n_extract * hidden)
            .map_err(|e| anyhow!("thc_gpu alloc: {e:?}"))?;
        let block_ids_gpu = gpu.alloc::<i32>(block_size)
            .map_err(|e| anyhow!("block_ids_gpu alloc: {e:?}"))?;
        let noise_f32 = gpu.alloc::<f32>(block_size * hidden)
            .map_err(|e| anyhow!("noise_f32 alloc: {e:?}"))?;
        let draft_hidden_bf16 = gpu.alloc::<u16>((block_size - 1).max(1) * hidden)
            .map_err(|e| anyhow!("draft_hidden_bf16 alloc: {e:?}"))?;
        let draft_logits_gpu = gpu.alloc::<f32>((block_size - 1).max(1) * vocab)
            .map_err(|e| anyhow!("draft_logits_gpu alloc: {e:?}"))?;
        Ok(Self {
            thc_gpu,
            block_ids_gpu,
            noise_f32,
            draft_hidden_bf16,
            draft_logits_gpu,
        })
    }
}

// ---------------------------------------------------------------------------
// dflash_generate — the main driver
// ---------------------------------------------------------------------------

/// Run DFlash speculative generation for a single greedy prompt.
///
/// The caller owns the target session (for KV cache residence across
/// calls) and the `DFlashScratch` (for the draft's per-round buffers).
/// Both are in/out-borrowed here.
#[cfg(feature = "sycl")]
pub fn dflash_generate(
    target: &Qwen3DenseWeights,
    draft: &DFlashWeights,
    prompt_ids: &[u32],
    cfg: &DFlashGenerateConfig,
    session: &mut DenseSession,
    dflash_ctx: &mut DFlashCtxCache,
    dflash_round: &mut DFlashRoundScratch,
    gpu: &GpuDevice,
) -> Result<DFlashGenerateResult> {
    use laiath_kernels::{elementwise, onednn};

    let block_size = cfg.block_size;
    if block_size < 2 {
        bail!("block_size must be >= 2 (got {block_size})");
    }
    let hidden = target.config.hidden_size;
    let vocab = target.config.vocab_size;
    let prompt_len = prompt_ids.len();
    let target_layers: Vec<usize> = draft.target_layer_ids.clone();
    let n_extract = target_layers.len();
    let max_ctx = cfg.max_context.unwrap_or(prompt_len + cfg.max_new_tokens + block_size);
    assert!(max_ctx <= session.max_context,
        "requested max_ctx {max_ctx} exceeds session.max_context {}", session.max_context);
    assert!(prompt_len >= 1, "prompt must be non-empty");
    assert_eq!(session.pos, 0, "dflash_generate expects a fresh session");

    let scratch = DFlashDriverScratch::alloc(
        block_size, hidden, vocab, n_extract, max_ctx, gpu,
    )?;

    // -----------------------------------------------------------------------
    // Prefill — seeds the target KV cache and gives us `first_token`.
    // -----------------------------------------------------------------------
    eprintln!(
        "[dflash] prefill: prompt_len={prompt_len}, block_size={block_size}, \
         max_new={} (max_ctx={max_ctx})",
        cfg.max_new_tokens,
    );
    let prefill = dense_prefill(
        target, prompt_ids, session, gpu,
        Some(&target_layers), false,
    )?;
    let first_token = argmax_row(&prefill.logits) as u32;
    let prefill_hidden = prefill.intermediate_hidden
        .ok_or_else(|| anyhow!("prefill returned no intermediate_hidden"))?;
    if prefill_hidden.len() != n_extract {
        bail!("prefill produced {} hidden captures, expected {n_extract}", prefill_hidden.len());
    }

    // Host-side target_hidden_cat. Rows grow by `accept_len + 1` each round,
    // up to `prompt_len + max_new_tokens` in the worst case.
    let mut thc_host: Vec<f32> = vec![0f32; max_ctx * n_extract * hidden];
    for (li, (_layer_idx, buf)) in prefill_hidden.iter().enumerate() {
        if buf.len() != prompt_len * hidden {
            bail!("layer {li} prefill hidden has wrong shape");
        }
        for t in 0..prompt_len {
            let src = t * hidden;
            let dst = t * n_extract * hidden + li * hidden;
            thc_host[dst..dst + hidden].copy_from_slice(&buf[src..src + hidden]);
        }
    }

    // Output buffer: prompt prefix + first_token + drafted tokens + bonuses.
    // `output_ids` tracks ALL slots ever visited (including mask-filled ones
    // that may be re-stomped by a partial accept).
    let mut output_ids: Vec<u32> = prompt_ids.to_vec();
    output_ids.push(first_token);
    let mut start = prompt_len; // index of the next unverified-as-bonus token
    let mut acceptance_lengths: Vec<usize> = Vec::new();

    let max_length = (prompt_len + cfg.max_new_tokens).min(max_ctx - block_size);
    eprintln!("[dflash] first_token={first_token}, max_length={max_length}");

    // Did we produce a stop token after the prompt? Tracked so we can
    // truncate cleanly at the end.
    let mut stop_hit: Option<usize> = None;

    let mut rounds = 0usize;
    while start < max_length {
        rounds += 1;
        let ctx_len = start + 1; // thc rows = positions 0..=start

        // Build block_output_ids = [output_ids[start], MASK, MASK, ...]
        let mut block_ids_host: Vec<i32> = vec![cfg.mask_token_id as i32; block_size];
        block_ids_host[0] = output_ids[start] as i32;

        // ---- 1. Upload block_ids; embed on target's BF16 table → F32 noise ----
        scratch.block_ids_gpu.copy_from_host(&block_ids_host)
            .map_err(|e| anyhow!("block_ids h2d: {e:?}"))?;
        let rc = unsafe {
            elementwise::laiath_embed_bf16_to_f32(
                target.embed.as_ptr(),
                scratch.block_ids_gpu.as_ptr(),
                scratch.noise_f32.as_mut_ptr(),
                block_size as i32, hidden as i32, vocab as i32,
            )
        };
        if rc != 0 { bail!("round {rounds}: embed_bf16_to_f32 failed"); }

        // ---- 2. Upload target_hidden_cat[0..ctx_len] to GPU ----
        let thc_slice_len = ctx_len * n_extract * hidden;
        scratch.thc_gpu.copy_from_host(&thc_host[..thc_slice_len])
            .map_err(|e| anyhow!("thc h2d: {e:?}"))?;

        // ---- 3. Draft forward → [block_size, hidden] F32 in scratch.out_f32 ----
        // reuse_ctx=false: this driver re-uploads `thc_host[..ctx_len]` to a
        // NEW device buffer every round (see step 2 above) with
        // `ctx_len = start + 1`, not the append-only/monotonic-into-a-
        // stable-buffer growth `dflash_forward`'s incremental cache assumes
        // — always fully recompute here.
        let draft_hidden_gpu = dflash_forward(
            draft, &scratch.noise_f32, &scratch.thc_gpu,
            block_size, ctx_len, /*reuse_ctx=*/ false, /*thc_relative_to_valid=*/ false,
            dflash_ctx, dflash_round, gpu,
        )?;

        // ---- 4. LM head over draft_hidden[-B+1:] → draft_logits [B-1, vocab] ----
        // Cast last (B-1) rows of draft_hidden (F32) to BF16.
        let b1 = block_size - 1;
        let skip_offset = (hidden as isize) * 1;
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16(
                draft_hidden_gpu.as_ptr().offset(skip_offset),
                scratch.draft_hidden_bf16.as_mut_ptr(),
                (b1 * hidden) as i32,
            )
        };
        if rc != 0 { bail!("round {rounds}: draft_hidden f32→bf16 failed"); }

        let rc = unsafe {
            onednn::laiath_onednn_matmul_bf16_batched_bt(
                scratch.draft_hidden_bf16.as_ptr(),
                target.lm_head.as_ptr(),
                scratch.draft_logits_gpu.as_mut_ptr(),
                1, b1 as i32, hidden as i32, vocab as i32,
            )
        };
        if rc != 0 { bail!("round {rounds}: draft lm_head failed"); }

        let mut draft_logits_host = vec![0f32; b1 * vocab];
        scratch.draft_logits_gpu.copy_to_host(&mut draft_logits_host)
            .map_err(|e| anyhow!("draft_logits d2h: {e:?}"))?;

        // ---- 5. Argmax each row → draft_ids [B-1] ----
        let mut draft_ids: Vec<u32> = Vec::with_capacity(b1);
        for t in 0..b1 {
            let row = &draft_logits_host[t * vocab..(t + 1) * vocab];
            draft_ids.push(argmax_row(row) as u32);
        }

        // Fill block[1..] with draft_ids.
        let mut block_ids_final: Vec<u32> = vec![0; block_size];
        block_ids_final[0] = output_ids[start];
        block_ids_final[1..].copy_from_slice(&draft_ids);

        // ---- 6. Target verify on block_ids_final ----
        //    (session.pos == start here, KV cache holds positions [0..start).)
        let verify = dense_prefill(
            target, &block_ids_final, session, gpu,
            Some(&target_layers), true,
        )?;
        let posterior = verify.argmax_ids
            .ok_or_else(|| anyhow!("verify returned no argmax_ids"))?;
        if posterior.len() != block_size {
            bail!("posterior has {} tokens, expected {block_size}", posterior.len());
        }
        let verify_hidden = verify.intermediate_hidden
            .ok_or_else(|| anyhow!("verify returned no intermediate_hidden"))?;
        if verify_hidden.len() != n_extract {
            bail!("verify has {} hidden captures, expected {n_extract}", verify_hidden.len());
        }

        // ---- 7. Acceptance: longest prefix of draft_ids == posterior[..B-1] ----
        let mut accept_len = 0usize;
        for i in 0..b1 {
            if draft_ids[i] == posterior[i] {
                accept_len += 1;
            } else {
                break;
            }
        }

        // ---- 8. Emit: block[..accept_len+1] + posterior[accept_len] as bonus ----
        // The first `accept_len+1` slots of `output_ids` starting at `start`
        // are overwritten with the accepted block prefix. Slot
        // `start + accept_len + 1` gets the bonus token.
        // `output_ids` length must grow to accommodate the bonus.
        let new_len = start + accept_len + 2;
        if new_len > output_ids.len() {
            output_ids.resize(new_len, 0);
        }
        // block_ids_final[0] == output_ids[start] already; we re-write slots
        // [start+1 .. start+accept_len+1] with the accepted drafts, then
        // [start+accept_len+1] with the bonus token.
        for i in 0..accept_len {
            output_ids[start + 1 + i] = block_ids_final[1 + i];
        }
        output_ids[start + accept_len + 1] = posterior[accept_len];

        // ---- 9. Rollback target KV — drop wrong verify writes ----
        session.pos = start + accept_len + 1;

        // ---- 10. Extend thc with verify_hidden[..accept_len+1] rows ----
        for (li, (_layer_idx, buf)) in verify_hidden.iter().enumerate() {
            if buf.len() != block_size * hidden {
                bail!("verify layer {li} hidden has wrong shape");
            }
            for i in 0..=accept_len {
                let src = i * hidden;
                let dst = (start + i) * n_extract * hidden + li * hidden;
                thc_host[dst..dst + hidden].copy_from_slice(&buf[src..src + hidden]);
            }
        }

        start += accept_len + 1;
        acceptance_lengths.push(accept_len + 1);

        eprintln!(
            "[dflash] round {rounds}: accept={accept_len}/{b1}  bonus={}  start→{start}  \
             draft_ids={:?}  posterior={:?}",
            posterior[accept_len], draft_ids, posterior,
        );

        // ---- 11. Early-stop on EOS (after prompt only) ----
        if !cfg.stop_token_ids.is_empty() {
            for (i, &tok) in output_ids[prompt_len..start + 1].iter().enumerate() {
                if cfg.stop_token_ids.contains(&tok) {
                    stop_hit = Some(prompt_len + i);
                    break;
                }
            }
            if stop_hit.is_some() { break; }
        }
    }

    // -----------------------------------------------------------------------
    // Post-process: truncate at stop token, then strip mask tokens.
    // -----------------------------------------------------------------------
    let length_cap = (prompt_len + cfg.max_new_tokens).min(output_ids.len());
    output_ids.truncate(length_cap);

    if let Some(stop_idx) = stop_hit {
        // Include the stop token itself (modeling_dflash.py: stop_token_indices[0] + 1).
        output_ids.truncate(stop_idx + 1);
    }

    // Strip mask tokens across the entire sequence (prompt + gen).
    output_ids.retain(|&t| t != cfg.mask_token_id);

    eprintln!(
        "[dflash] done: rounds={rounds}  acceptance_lengths={:?}  out_len={}",
        acceptance_lengths, output_ids.len(),
    );

    Ok(DFlashGenerateResult {
        output_ids,
        acceptance_lengths,
        rounds,
    })
}

#[cfg(feature = "sycl")]
fn argmax_row(row: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = row[0];
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > best_v { best_v = v; best_i = i; }
    }
    best_i
}

// ---------------------------------------------------------------------------
// Non-SYCL stub so the module compiles with `--no-default-features`
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sycl"))]
pub fn dflash_generate_requires_sycl() -> ! {
    panic!("dflash_generate requires the `sycl` feature")
}
