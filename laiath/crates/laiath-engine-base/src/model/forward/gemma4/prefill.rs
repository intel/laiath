// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 prefill phase entry points.
//!
//! Issue #643.
//!
//! - `forward_gemma4_prefill` — cacheless prefill (no paged KV write).
//! - `prefill_with_cache_gemma4` — Stage C.2 paged-KV first-chunk prefill.
//! - `prefill_from_pos_gemma4` — chunked prefill resume at pos > 0.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use crate::model::weights::{LayerWeights, ModelWeights};
use crate::model::forward_result::ForwardResult;
use crate::model::scratch::ScratchBuffers;
use crate::model::utils::{embed_lookup, save_npy};
use super::prefill_dense_m_bucket;


// =============================================================================
// Phase entry-points lifted out of `forward.rs` (issue #643).
//
// These four pub fns used to live inside `model::forward::int4` as a
// gemma4-suffixed exception alongside the unsuffixed Qwen body. Moving
// them into `forward_gemma4.rs` makes the asymmetry physical: gemma4
// prefill / decode are siblings of `forward_qwen` / `prefill_with_cache_qwen`
// etc., not arms tucked inside the Qwen module.
//
// External callers reach these via `model::forward::int4::*_gemma4`
// re-exports preserved in `forward.rs`; new code should call them
// directly via `crate::model::forward_gemma4::*`.
// =============================================================================

/// Run a single forward pass for Gemma 4 weights.
///
/// Mirrors `forward()` but routes per-layer through
/// `gemma4_layer_forward` (which orchestrates 7 RMSNorms, plain
/// attention, parallel dense MLP + MoE merge, per-layer scalar).
/// After the layer loop: final norm + LM head + final logit
/// softcap (`gemma4.final_logit_softcap`, 30.0 in 26B-A4B).
///
/// `window_len` is hardcoded to 0 (no SWA banding) — works for
/// `seq_len <= sliding_window=1024`. Stage C.4 lands the band
/// kernel for longer prefills.
#[cfg(feature = "sycl")]
pub fn forward_gemma4_prefill(
    weights: &ModelWeights,
    input_ids: &[u32],
    gpu: &GpuDevice,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::forward_gemma4::gemma4_layer_forward_with_idx;
    use crate::model::weights::{LayerType, tensor_dtype};

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let n = seq_len * hidden_size;

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[forward_gemma4] seq_len={seq_len}, hidden_size={hidden_size}, n_layers={}",
            weights.n_layers);
    }

    // PRD R6 cosine staircase support: when LAIATH_DUMP_HIDDEN is set,
    // dump per-layer hidden state to {dir}/hidden_after_layer_{il:02}.npy
    // for comparison against vLLM dumps via compare_layers.py.
    let dump_dir = laiath_diag::diag_env!("LAIATH_DUMP_HIDDEN").ok();
    if let Some(ref dir) = dump_dir {
        std::fs::create_dir_all(dir).ok();
        eprintln!("[forward_gemma4] Dumping hidden states to {dir}");
    }

    // Bucket the alloc capacity to the same M-bucketing the attention /
    // dense-MLP dense projections use below (`prefill_dense_m_bucket`) —
    // this path shares `gemma4_layer_forward_with_idx` with
    // `prefill_with_cache_gemma4`, so its scratch must have the same
    // padded-M capacity or the bucketed GEMM dispatch would read/write OOB.
    let mut buf = ScratchBuffers::alloc_soa(gpu, prefill_dense_m_bucket(seq_len), 1, weights)?;

    let pos_ids: Vec<i32> = (0..seq_len as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup (CPU-side dequant — same as Qwen path).
    // Gemma 4 quirk: embeddings are scaled by sqrt(hidden_size) before
    // entering the first layer. vLLM does this in
    // `Gemma4ForCausalLM.get_input_embeddings` via
    // `self.embed_tokens(input_ids) * (self.config.hidden_size ** 0.5)`.
    // The cosine-staircase test confirms a 53× magnitude offset
    // (sqrt(2816) ≈ 53.07) without this multiplier; cos was 1.0000
    // (right direction) but the scale was wrong.
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let embd_data = weights.read_tensor_bytes("token_embd.weight")?;
        embed_lookup(&embd_data, embd_dtype, input_ids, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), n);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    if let Some(ref dir) = dump_dir {
        save_npy(
            &std::path::Path::new(dir).join("hidden_after_emb.npy"),
            &hidden_host,
            &[seq_len, hidden_size],
        );
    }

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;

    // PRD R6 staircase support: when LAIATH_GEMMA4_STOP_AFTER_LAYER=N is
    // set, run only layers [0..=N] and skip the rest of the layer loop +
    // final norm + LM head. The dumped hidden_after_layer_{N}.npy can be
    // compared against the vLLM reference. Negative values disabled.
    let stop_after_layer: Option<usize> = laiath_diag::diag_env!("LAIATH_GEMMA4_STOP_AFTER_LAYER")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());

    // Per-layer-input injection (per-layer error isolation diagnostic):
    // when LAIATH_GEMMA4_INJECT_INPUT_DIR is set, before each layer N
    // we overwrite buf.hidden with vLLM's `layer{N:02}_input_hidden.npy`
    // from that directory. The post-layer dump then captures LAIATH's
    // `layer N output given vLLM's layer N input`, so the per-layer dump
    // for layer N is now bit-exact comparable to vLLM's layer{N}.layer_out
    // WITHOUT cumulative input drift from earlier layers. Use this to
    // pinpoint which layer's output deviates most when each is fed the
    // same input.
    let inject_input_dir = laiath_diag::diag_env!("LAIATH_GEMMA4_INJECT_INPUT_DIR").ok();

    // Per-layer Gemma 4 forward.
    for il in 0..weights.n_layers {
        // Clear the oneDNN prefill-dense scale-transpose cache per layer.
        // Under SSD MoE offload the fresh-loaded layer's attention (Q/K/V/O)
        // weight arena is reallocated at a possibly-reused GPU address; the
        // cache keyed by (scales ptr, N, bpr) would otherwise return a
        // stale transposed-scale buffer from a previous layer whose
        // K-quant/Q8_0 tensor landed at the same address. Mirrors Qwen's
        // identical per-layer clear (forward/qwen/prefill.rs).
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else {
            // Offload path: mirror Qwen's cold-prefill arena-pileup fix
            // (forward/qwen/prefill.rs) — drain the queue before allocating
            // this layer's fresh arenas so the previous iteration's
            // enqueued-but-undrained free is physically reclaimed first.
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        // window_len: 0 for FA layers; sliding_window for SWA layers.
        // The current SDP dispatch ignores it (works for short prompts);
        // Stage C.4 wires the band-mask kernel.
        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        // Inject vLLM's layer-N input *just before* dispatching layer N.
        if let Some(ref dir) = inject_input_dir {
            let p = std::path::Path::new(dir)
                .join(format!("layer{il:02}_input_hidden.npy"));
            let injected = crate::model::utils::load_npy_f32(&p)?;
            if injected.len() != n {
                return Err(anyhow::anyhow!(
                    "inject layer {il}: {p:?} has {} f32 values, expected {n} \
                     (seq_len={seq_len} hidden={hidden_size})",
                    injected.len()
                ));
            }
            buf.hidden.copy_from_host(&injected)?;
            eprintln!("[forward_gemma4] injected vLLM input for layer {il} from {p:?}");
        }

        gemma4_layer_forward_with_idx(layer, weights, &mut buf, seq_len, gpu,
            window_len, Some(il))?;
        gpu.sync();

        if let Some(ref dir) = dump_dir {
            let mut h = vec![0.0f32; n];
            buf.hidden.copy_to_host(&mut h)?;
            save_npy(
                &std::path::Path::new(dir).join(format!("hidden_after_layer_{il:02}.npy")),
                &h,
                &[seq_len, hidden_size],
            );
        }

        // Stop early when LAIATH_GEMMA4_STOP_AFTER_LAYER is set (R6
        // staircase test runs layers 0..=4 only). Returns a "partial"
        // ForwardResult with empty logits; caller is the test harness,
        // not production code.
        if let Some(stop) = stop_after_layer {
            if il == stop {
                eprintln!("[forward_gemma4] stopped after layer {stop} \
                           (LAIATH_GEMMA4_STOP_AFTER_LAYER)");
                return Ok(ForwardResult {
                    logits: Vec::new(),
                    all_logits: None,
                    hidden_state: None,
                    all_hidden_states: None,
                    next_token: None,
                    logprobs: None,
                });
            }
        }
    }

    // Final RMSNorm.
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 final norm failed")); }

    // LM head — last-token only (tied embeddings: weights.output is
    // an alias of token_embd; KQuantSoa path covers both).
    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 LM head matvec failed")); }

    // Final logit softcap: logits = softcap * tanh(logits / softcap).
    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                buf.logits.as_mut_ptr(),
                g4.final_logit_softcap,
                weights.vocab_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 logit softcap failed (rc={rc})")); }
    }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: None,
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}


// ---------------------------------------------------------------------------
// Gemma 4 prefill with paged KV cache (Stage C.2)
// ---------------------------------------------------------------------------

/// Mirror of `prefill_with_cache` for Gemma 4.
///
/// Per-layer flow:
///   1. `gemma4_layer_forward` (in-buffer prefill SDP — Stage B.3 +
///       SWA band-mask via Stage C.5).
///   2. Write `buf.fa_k` / `buf.fa_v` for all `seq_len` tokens into
///      the paged KV pool via `laiath_kv_write_pos_bf16_paged_m`.
///      `kv_stride` is per-layer (SWA: 8*256=2048; FA: 2*512=1024).
///   3. Decode (Stage C.3) reads the same paged pool with `window_len`.
///
/// `gpu_cache` MUST be Some — Gemma's prefill_with_cache without a
/// paged pool falls back to the cacheless `forward()` (caller's
/// responsibility).
#[cfg(feature = "sycl")]
pub fn prefill_with_cache_gemma4(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut crate::model::forward::int4::GpuSessionCache>,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::forward_gemma4::gemma4_layer_forward_with_idx;
    use crate::model::weights::{LayerType, tensor_dtype};

    // Phase 9: residual-stream dump path. When
    // LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP=<dir> is set we capture, for each
    // layer i: L{i}_hidden_in.npy (= input to attn_norm) before the layer
    // forward, and L{i}_hidden_out.npy (= post layer_scalar) after it.
    // The matching attn substages (q_proj_out, q_norm_out, q_rope_out,
    // k_proj_out, k_norm_out, k_rope_out, v_norm_out, attn_out) are
    // written from inside gemma4_attn_forward_with_idx /
    // gemma4_layer_forward_with_idx which read the same env. The dir is
    // created exactly once (Once gate) so re-entrant prefill calls don't
    // race on mkdir.
    let main_per_layer_dump_dir: Option<std::path::PathBuf> =
        laiath_diag::diag_env!("LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP").ok()
            .map(std::path::PathBuf::from);
    if let Some(ref dir) = main_per_layer_dump_dir {
        static MKDIR_ONCE: std::sync::Once = std::sync::Once::new();
        let dir_clone = dir.clone();
        MKDIR_ONCE.call_once(move || {
            let _ = std::fs::create_dir_all(&dir_clone);
        });
    }

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let _n = seq_len * hidden_size;

    assert!(
        session.pos == 0,
        "prefill_with_cache_gemma4() requires an empty session (pos == 0)"
    );
    assert!(
        seq_len <= session.max_context,
        "seq_len {} > max_context {}", seq_len, session.max_context
    );

    let gc = gpu_cache.as_mut().ok_or_else(|| anyhow::anyhow!(
        "prefill_with_cache_gemma4 requires Some(gpu_cache) — \
         use forward() for the cacheless path"
    ))?;

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!("[prefill_gemma4] seq_len={seq_len}, hidden_size={hidden_size}, n_layers={}",
            weights.n_layers);
    }

    // Step 3: reuse chunked_scratch for prefill too. The chunked-prefill
    // path (R97) sized this for the chunk_size (default 2048 for Gemma 4),
    // which is >= the typical first-prefill seq_len at chunk_size=2048.
    // For seq_len > chunk_size_cap we'd grow on first call; subsequent
    // requests of the same shape reuse without alloc. Saves ~62 GPU buffer
    // mallocs per prefill request after the first.
    let cached_ok = gc.chunked_scratch.is_some() && gc.chunked_scratch_seq_len >= seq_len;
    let mut buf = if cached_ok {
        gc.chunked_scratch.take().unwrap()
    } else {
        // Bucket the alloc capacity (`prefill_dense_m_bucket`) so the
        // dense Q/K/V/O + dense-MLP GEMMs' bucketed M dispatch below never
        // reads/writes past this buffer's real capacity.
        let alloc_len = prefill_dense_m_bucket(seq_len);
        let new_buf = ScratchBuffers::alloc_soa(gpu, alloc_len, 1, weights)?;
        // Step 7 fix: monotone-grow `chunked_scratch_seq_len`, mirroring
        // prefill_from_pos_gemma4 (line 4065) and Qwen prefill_from_pos
        // (line 6562). The previous unconditional assign would shrink
        // the recorded length tag if request N's chunk0 seq_len < request
        // N-1's chunk-N seq_len (e.g. probe1 ran chunked 2048+1900 →
        // tag=1900; probe2's chunk0 with seq=2048 found cached_ok=false,
        // re-allocs but then resets tag to 2048 — fine for that case,
        // but the inverse path (chunk0=512 after chunk-N=1900) would
        // shrink the tag and confuse the chunk-N `>= new_len` check on
        // a still-large buffer). Tag tracks the ACTUAL allocated (bucketed)
        // capacity, not the raw request length, so the `>= seq_len`/
        // `>= new_len` reuse checks above stay correct (bucketed >= raw).
        gc.chunked_scratch_seq_len = alloc_len.max(gc.chunked_scratch_seq_len);
        new_buf
    };

    let pos_ids: Vec<i32> = (0..seq_len as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let embd_data = weights.read_tensor_bytes("token_embd.weight")?;
        embed_lookup(&embd_data, embd_dtype, input_ids, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), seq_len * hidden_size);

    // Phase 11: dump the dequantized token_embd row for the LAST prompt
    // token id BEFORE embed_scale multiply. Gated on the same env var
    // (LAIATH_GEMMA4_MAIN_PER_LAYER_DUMP) used by the per-layer dump path.
    if let Some(ref dir) = main_per_layer_dump_dir {
        let last = seq_len - 1;
        let row = &hidden_host[last * hidden_size..(last + 1) * hidden_size];
        crate::model::utils::save_npy(
            &dir.join("embed_raw_table_lookup.npy"),
            row, &[hidden_size],
        );
    }

    // Gemma 4 quirk: embeddings scaled by sqrt(hidden_size) before
    // entering the first layer. See `forward_gemma4_prefill` for context.
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }

    // Phase 11: dump the same last-row row AFTER embed_scale multiply,
    // the FULL post-scale embedding matrix (should equal L0_hidden_in),
    // and the scalar embed_scale value LAIATH used.
    if let Some(ref dir) = main_per_layer_dump_dir {
        let last = seq_len - 1;
        let row = &hidden_host[last * hidden_size..(last + 1) * hidden_size];
        crate::model::utils::save_npy(
            &dir.join("embed_post_scale.npy"),
            row, &[hidden_size],
        );
        crate::model::utils::save_npy(
            &dir.join("embed_full_post_scale.npy"),
            &hidden_host, &[seq_len, hidden_size],
        );
        crate::model::utils::save_npy(
            &dir.join("embed_scale.npy"),
            &[embed_scale], &[1],
        );
    }

    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;

    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

    // Per-layer.
    for il in 0..weights.n_layers {
        // See `forward_gemma4_prefill` for the SSD-offload scale-cache
        // staleness rationale.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else {
            // Offload path: mirror Qwen's cold-prefill arena-pileup fix
            // (forward/qwen/prefill.rs) — drain the queue before allocating
            // this layer's fresh arenas so the previous iteration's
            // enqueued-but-undrained free is physically reclaimed first.
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        // Phase 9: dump the residual-stream input to layer `il`
        // (= input to attn_norm). Captured BEFORE the layer forward so
        // the substage helpers below (which run inside the layer) see
        // the same upstream value the comparator will check against HF.
        if let Some(ref dir) = main_per_layer_dump_dir {
            let mut h = vec![0.0f32; seq_len * hidden_size];
            buf.hidden.copy_to_host(&mut h)?;
            crate::model::utils::save_npy(
                &dir.join(format!("L{il}_hidden_in.npy")),
                &h, &[seq_len, hidden_size],
            );
        }

        // Run layer forward (attn + MLP + MoE merge + scalar) — leaves
        // K/V in buf.fa_k / buf.fa_v (size: seq_len * layer.kv_stride).
        // Pass Some(il) so the inner attention path can write its own
        // per-substage L{il}_*.npy files alongside the residual dumps.
        gemma4_layer_forward_with_idx(
            layer, weights, &mut buf, seq_len, gpu, window_len, Some(il))?;

        // Phase 9: dump the residual-stream output of layer `il`
        // (= post per-layer scalar, ready for the next layer's
        // attn_norm). This is the apples-to-apples partner of HF's
        // Lli_layer_final hook output.
        if let Some(ref dir) = main_per_layer_dump_dir {
            let mut h = vec![0.0f32; seq_len * hidden_size];
            buf.hidden.copy_to_host(&mut h)?;
            crate::model::utils::save_npy(
                &dir.join(format!("L{il}_hidden_out.npy")),
                &h, &[seq_len, hidden_size],
            );
        }

        // Write K/V to paged pool. Per-layer kv_stride: SWA layers
        // have n_kv=8, head_dim=256 → 2048; FA layers n_kv=2,
        // head_dim=512 → 1024.
        let kv_stride = layer.n_kv_heads * layer.head_dim;
        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!("paged path requires fa_block_tables_dev populated"))?
            [fa_rank].as_ptr();

        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "Gemma4 prefill_with_cache requires bf16 paged KV backing \
                 (TurboQuant K3V4 path TBD for Gemma)"
            ))?;
        let k_dst = backing.k_mut_ptr(fa_rank);
        let v_dst = backing.v_mut_ptr(fa_rank);

        let rc_k = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                k_dst, bt_dev,
                0 /* fa_layer_rank — pool pre-offset per layer */,
                blocks_per_session, page_size_i32,
                0 /* pos_start */, kv_stride as i32, seq_len as i32,
                buf.fa_k.as_ptr(),
            )
        };
        if rc_k != 0 {
            return Err(anyhow::anyhow!(
                "Gemma4 paged K write (layer {il} rank {fa_rank}) rc={rc_k}"
            ));
        }

        let rc_v = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                v_dst, bt_dev,
                0,
                blocks_per_session, page_size_i32,
                0, kv_stride as i32, seq_len as i32,
                buf.fa_v.as_ptr(),
            )
        };
        if rc_v != 0 {
            return Err(anyhow::anyhow!(
                "Gemma4 paged V write (layer {il} rank {fa_rank}) rc={rc_v}"
            ));
        }

        // No periodic sync needed post-batched-MoE: per-layer launch
        // count dropped from ~470 (per-token MoE) to ~10. Total queue
        // depth across 30 layers is now ~300 — well under the L0 command
        // list slot ceiling that forced the prior 4-layer drain. The
        // final logits.copy_to_host() at end-of-prefill provides the
        // only host-visible barrier.

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() && (il % 10 == 0 || il == weights.n_layers - 1) {
            eprintln!("[prefill_gemma4] Layer {il}/{} done", weights.n_layers);
        }
    }

    // Final norm + LM head + softcap (same as forward_gemma4_prefill).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 final norm failed")); }

    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 LM head matvec failed")); }

    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                buf.logits.as_mut_ptr(),
                g4.final_logit_softcap,
                weights.vocab_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!("Gemma4 logit softcap failed (rc={rc})")); }
    }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    // Phase 5: expose the last-token hidden state for the Gemma 4 MTP
    // draft step. The MTP head's `pre_projection` consumes
    // [main_hidden(2816) || embed_padded(2816)]; this 11 KB last-row
    // D->H gives the bench the prev_hidden it needs to seed round 0.
    //
    // Source: post-output_norm by default (matches Qwen MTP semantics);
    // env LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM=1 switches to pre-norm
    // (HF Gemma4Assistant semantic per candidate_generator.py — uses the
    // last-decoder-block output BEFORE the final norm). Lets the Phase 5
    // bench A/B both modes if accept rate is unstable.
    let prenorm = std::env::var("LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM")
        .ok().as_deref() == Some("1");
    let last_hidden_host: Vec<f32> = {
        let mut h = vec![0.0f32; hidden_size];
        let src_ptr = if prenorm {
            unsafe { buf.hidden.as_ptr().add((seq_len - 1) * hidden_size) }
        } else {
            unsafe { buf.scratch.as_ptr().add((seq_len - 1) * hidden_size) }
        };
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            h.as_mut_ptr() as *mut u8,
            src_ptr as *const u8,
            hidden_size * std::mem::size_of::<f32>(),
        );
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "Gemma4 prefill last_hidden D->H failed (rc={rc})"
            ));
        }
        h
    };

    // Advance the session position so decode_step picks up at seq_len.
    session.pos = seq_len;

    // Step 3: return ScratchBuffers to gc for reuse on the next prefill.
    gc.chunked_scratch = Some(buf);

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: Some(last_hidden_host),
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}


// ---------------------------------------------------------------------------
// Gemma 4 chunked prefill — pos > 0 entry (parallel to Qwen's
// `prefill_from_pos`).
//
// Used by the engine driver when the scheduler hands a chunk that
// starts at session.pos > 0 (any chunk after the first when the
// prompt was split via `prefill_chunk_size`). Reuses the
// `gemma4_layer_paged` driver — same path single-token decode walks
// through, but with `seq_q = chunk_len`, and writes the new K/V at
// absolute positions [start_pos..start_pos+chunk_len) and runs SDP
// attending the entire pool up to that range.
//
// Final norm + LM head only run after the LAST chunk (caller knows
// when that is — controlled via `is_last_chunk` flag). Intermediate
// chunks return an empty logits Vec to skip the LM head matvec.
// ---------------------------------------------------------------------------

pub fn prefill_from_pos_gemma4(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut crate::model::forward::int4::GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::forward_gemma4::gemma4_layer_paged;
    use crate::model::weights::{LayerType, tensor_dtype};

    let new_len = input_ids.len();
    let hidden_size = weights.hidden_size;
    let total_seq_k = start_pos + new_len;

    assert!(new_len > 0, "prefill_from_pos_gemma4: input_ids must not be empty");
    assert!(
        session.pos == start_pos,
        "prefill_from_pos_gemma4: session.pos {} != start_pos {}",
        session.pos, start_pos,
    );
    assert!(
        total_seq_k <= session.max_context,
        "prefill_from_pos_gemma4: context overflow {} + {} > {}",
        start_pos, new_len, session.max_context,
    );

    let gc = gpu_cache.as_mut().ok_or_else(|| anyhow::anyhow!(
        "prefill_from_pos_gemma4 requires Some(gpu_cache)"
    ))?;

    if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
        eprintln!(
            "[prefill_from_pos_gemma4] start_pos={start_pos} new_len={new_len} \
             total_seq_k={total_seq_k}"
        );
    }

    // Step 3 (chunk>1 path): reuse persistent ScratchBuffers from
    // gc.chunked_scratch, mirroring `prefill_with_cache_gemma4`. Each
    // chunked-prefill call (e.g. 4k input split into chunk_size=2048
    // → 2 chunks) re-allocates ~62 GPU buffers per invocation
    // (alloc_soa + Drop = ~9 ms / call). Reusing across chunks AND
    // across requests halves the alloc/free traffic for chunked
    // prefill flows.
    // Bucket the alloc capacity — see `prefill_with_cache_gemma4` for the full
    // rationale (the paged attention / dense-MLP GEMMs below dispatch at
    // `prefill_dense_m_bucket(new_len)`, so the buffer must have at least that
    // much capacity). A held scratch too small for `new_len` is freed before the
    // larger alloc, so a grow never holds two scratches.
    let mut buf = crate::model::forward::llama::take_or_alloc_chunk_scratch(
        &mut gc.chunked_scratch,
        &mut gc.chunked_scratch_seq_len,
        new_len,
        prefill_dense_m_bucket,
        |alloc_len| ScratchBuffers::alloc_soa(gpu, alloc_len, 1, weights),
    )?;

    // Position IDs for the new tokens: [start_pos .. total_seq_k).
    let pos_ids: Vec<i32> = (start_pos as i32..total_seq_k as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    // Embedding lookup + sqrt(hidden_size) scale (Gemma 4 quirk).
    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        embed_lookup(&weights.token_embd_cpu, embd_dtype, input_ids, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), new_len * hidden_size);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;
    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

    // Grow the paged block-table to cover the continuation chunk
    // [start_pos .. total_seq_k). The chunk almost always crosses page
    // boundaries; without a covered block-table entry the paged KV write
    // aliases an earlier page's physical block (#668 class). Self-sufficient
    // when a coordinator is attached (standalone / radix-replay-suffix); a true
    // no-op in the hosted path (cheap length check, no coord lock) since the
    // engine driver pre-grows the table before calling.
    gc.ensure_paged_block_capacity_self(total_seq_k - 1)?;

    for il in 0..weights.n_layers {
        // See `forward_gemma4_prefill` for the SSD-offload scale-cache
        // staleness rationale.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else {
            // Mirrors Qwen's chunked-continuation path
            // (prefill_from_pos_qwen), which likewise does not add the
            // cold-prefill arena-pileup gpu.sync() here.
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "prefill_from_pos_gemma4 requires fa_block_tables_dev populated"
            ))?[fa_rank].as_ptr();

        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "prefill_from_pos_gemma4 requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);

        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[prefill_from_pos_gemma4] >>> layer {il} new_len={new_len} pos={start_pos}");
        }
        // True PHYSICAL pool block count (2026-07 OOB-read fix) — distinct
        // from `blocks_per_session` (the per-session LOGICAL block-table
        // bound). See `attention_gemma4_decode::gemma4_attn_paged_io` doc.
        let total_pool_blocks = backing.blocks_for(fa_rank) as i32;
        gemma4_layer_paged(
            layer, il, weights, &mut buf,
            /*seq_q=*/ new_len, /*pos_start=*/ start_pos,
            gpu, window_len,
            k_pool, v_pool, bt_dev,
            page_size_i32, fa_rank as i32, blocks_per_session,
            total_pool_blocks,
            /*skip_first_row_kv_write=*/ false,
        )?;
        if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
            eprintln!("[prefill_from_pos_gemma4] <<< layer {il} submitted");
        }
    }

    // Final norm + LM head over the LAST token's hidden (the chunk's
    // last token IS the next-token target if this is the final chunk;
    // for intermediate chunks the engine driver discards the logits).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            new_len as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 prefill_from_pos final norm failed")); }

    let last_offset = ((new_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 prefill_from_pos LM head matvec failed")); }

    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                buf.logits.as_mut_ptr(),
                g4.final_logit_softcap,
                weights.vocab_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 prefill_from_pos logit softcap failed (rc={rc})"
        )); }
    }

    // Step 5 (chunk>1 path): GPU argmax in addition to the legacy
    // 1 MiB logits D->H. Populating `next_token` lets downstream
    // callers that only need the predicted token (e.g. when this is
    // the FINAL chunk and decode_step_fast picks up immediately
    // afterwards) skip the full vocab read. We still copy the full
    // logits for backward compat with callers that store
    // `r.logits` for sampling (state.rs:3172) — but the GPU argmax
    // adds only ~10 µs and a 4-byte D->H, negligible vs the chunk's
    // hundreds-of-ms compute.
    //
    // EOS masking is OFF here: prefill_from_pos has no crate::model::forward::int4::DecodeOpts
    // surface and intermediate chunks shouldn't suppress EOS; the
    // caller post-processes the returned logits if needed.
    let next_token = {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_argmax_f32(
                buf.logits.as_ptr(),
                weights.vocab_size as i32,
                /*eos_id=*/ 0,
                // eos-mask-off: prefill chunk argmax is not a decode step; caller post-processes logits
                /*mask_eos=*/ 0,
                buf.argmax_out.as_mut_ptr(),
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 prefill_from_pos GPU argmax failed (rc={rc})"
        )); }
        let mut argmax_host = [0i32; 1];
        buf.argmax_out.copy_to_host(&mut argmax_host)?;
        argmax_host[0] as u32
    };

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    // Surface the post-norm last-token hidden state so chunked-prefill
    // callers (gemma4 MTP driver in laiath-engine::state.rs) can seed
    // the draft head after the FINAL chunk. Mirrors the `last_hidden_host`
    // block in `prefill_with_cache_gemma4` (~line 555-574) — same
    // pre-norm/post-norm env switch, same per-chunk last-token offset.
    // Cost: one ~11 KB D->H per chunk; negligible vs the per-chunk
    // SDP/MoE compute. Intermediate-chunk consumers (e.g. the AR
    // scheduler's radix-hit replay loop in laiath-engine::state.rs)
    // simply discard the field — they only read it on the final
    // iteration when used at all.
    let prenorm = std::env::var("LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM")
        .ok().as_deref() == Some("1");
    let last_hidden_host: Vec<f32> = {
        let mut h = vec![0.0f32; hidden_size];
        let last_off = (new_len - 1) * hidden_size;
        let src_ptr = if prenorm {
            unsafe { buf.hidden.as_ptr().add(last_off) }
        } else {
            unsafe { buf.scratch.as_ptr().add(last_off) }
        };
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            h.as_mut_ptr() as *mut u8,
            src_ptr as *const u8,
            hidden_size * std::mem::size_of::<f32>(),
        );
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "Gemma4 prefill_from_pos last_hidden D->H failed (rc={rc})"
            ));
        }
        h
    };

    // Advance session position past the new chunk.
    session.pos = total_seq_k;

    // Step 3: return ScratchBuffers to gc for reuse on the next chunk
    // / next request. Without this, drop frees ~62 GPU buffers and
    // the next chunk pays the alloc cost again.
    gc.chunked_scratch = Some(buf);

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: Some(last_hidden_host),
        all_hidden_states: None,
        next_token: Some(next_token),
        logprobs: None,
    })
}

// ---------------------------------------------------------------------------
// Lever C Increment 0 — full-sequence MoE batching (correctness-only).
//
// The chunked paths above (`prefill_with_cache_gemma4` / `prefill_from_pos_gemma4`)
// run attention AND the dense-MLP/MoE tail once PER CHUNK. MoE has no
// OOM-sensitive working set (unlike attention's paged SDP scratch, which is
// why chunking exists at all) — so paying its per-expert oneDNN
// submit/gather overhead once per chunk instead of once per prefill is
// pure waste on large prompts.
//
// `prefill_fullseq_moe_gemma4` inverts the loop nesting: the LAYER loop is
// outer, the CHUNK loop is inner and drives BOTH attention (writing paged
// K/V in order, preserving causality via `gemma4_attn_paged_chunk`'s
// existing pos_start/seq_k contract — unchanged, reused as-is) AND the
// dense MLP (`gemma4_dense_mlp_chunk` — the shared expert has no
// per-chunk reload-floor penalty, so it stays chunked); only the MoE tail
// (`gemma4_moe_merge_tail`) runs ONCE per layer over the entire sequence
// (32K-unblock update — see below).
//
// Scratch: `buf` (full-seq capacity) holds the persistent residual stream
// (`hidden`), the routed-MoE gather/staging buffers (MoE group-GEMM bf16,
// `moe_accum`), and the small per-layer merge output `shared_down` (needed
// to combine the chunked dense-MLP output with the full-seq MoE output) —
// allocated via `alloc_soa_fullseq_moe_scoped`, which sizes everything else
// (FA-projection buffers, dense-MLP transients) down to a placeholder since
// this instance never runs attention or the dense MLP. `chunk_buf` is a
// SEPARATE, chunk-capacity `ScratchBuffers` (reusing the
// `gc.chunked_scratch` cache exactly as the existing chunked path does)
// that hosts the attention working set (`attn_out`, `fa_q/k/v`, SDP
// scratch) AND the dense-MLP working set (`scratch2`,
// `shared_gate_out/up_out/act`, `shared_down`) — `gemma4_attn_paged_chunk`
// and `gemma4_dense_mlp_chunk` run unmodified against `chunk_buf`, with the
// chunk's `hidden` and dense-MLP `shared_down` output staged in/out of
// `buf` via a device-to-device memcpy per chunk per layer.
//
// Preconditions (checked by the caller, `laiath-engine::state.rs`, not
// here): cold single prefill (`session.pos == 0`), no radix-cache hit,
// `--no-mtp`. Gated behind `LAIATH_GEMMA4_FULLSEQ_MOE` (default OFF).
#[cfg(feature = "sycl")]
pub fn prefill_fullseq_moe_gemma4(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    mut gpu_cache: Option<&mut crate::model::forward::int4::GpuSessionCache>,
) -> Result<ForwardResult, anyhow::Error> {
    use laiath_kernels::elementwise_q4_0 as elementwise;
    use crate::model::weights::{LayerType, tensor_dtype};
    use super::layer::{gemma4_attn_paged_chunk, gemma4_dense_mlp_chunk, gemma4_moe_merge_tail};

    let seq_len = input_ids.len();
    let hidden_size = weights.hidden_size;

    assert!(
        session.pos == 0,
        "prefill_fullseq_moe_gemma4() requires an empty session (pos == 0)"
    );
    assert!(
        seq_len <= session.max_context,
        "seq_len {} > max_context {}", seq_len, session.max_context
    );

    let gc = gpu_cache.as_mut().ok_or_else(|| anyhow::anyhow!(
        "prefill_fullseq_moe_gemma4 requires Some(gpu_cache)"
    ))?;

    // Full-seq scratch: hidden/scratch2/shared_down/moe_accum/moe_g_* all
    // sized to the full prefill length. Increment 0 trade-off — this is
    // NOT reused across calls (unlike `gc.chunked_scratch`); see the
    // "Trade-offs" note in the implementation report.
    //
    // Lever C 32K-unblock: attention AND the dense MLP now run chunked (on
    // `chunk_buf` below, not on `buf`) — `alloc_soa_fullseq_moe_scoped`
    // sizes the FA-projection and dense-MLP-transient buffers down to a
    // placeholder in `buf` instead of full-seq, since this instance never
    // touches them.
    let alloc_len = prefill_dense_m_bucket(seq_len);
    let mut buf = ScratchBuffers::alloc_soa_fullseq_moe_scoped(gpu, alloc_len, 1, weights)?;

    let pos_ids: Vec<i32> = (0..seq_len as i32).collect();
    buf.positions.copy_from_host(&pos_ids)?;

    let mut hidden_host = {
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        let embd_data = weights.read_tensor_bytes("token_embd.weight")?;
        embed_lookup(&embd_data, embd_dtype, input_ids, hidden_size)?
    };
    debug_assert_eq!(hidden_host.len(), seq_len * hidden_size);
    let embed_scale = (hidden_size as f32).sqrt();
    for x in hidden_host.iter_mut() { *x *= embed_scale; }
    buf.hidden.copy_from_host(&hidden_host)?;

    let g4 = weights.config.gemma4();
    let sliding_window = g4.sliding_window as i32;
    let page_size_i32 = gc.page_size as i32;
    let blocks_per_session = session.max_context.div_ceil(gc.page_size) as i32;

    // Grow the paged block table to cover the WHOLE sequence up front —
    // the chunked callers grow lazily per-chunk; here every layer's chunk
    // loop needs the full range covered before the first paged write.
    gc.ensure_paged_block_capacity_self(seq_len.saturating_sub(1))?;

    // Chunk-capacity attention scratch, reused across all chunks/layers.
    // Mirrors `prefill_from_pos_gemma4`'s `gc.chunked_scratch` reuse
    // convention exactly, so this stays cheap across repeated calls.
    let chunk_size = super::effective_prefill_chunk_size();
    let max_chunk = chunk_size.min(seq_len);
    let cached_ok = gc.chunked_scratch.is_some()
        && gc.chunked_scratch_seq_len >= max_chunk;
    let mut chunk_buf = if cached_ok {
        gc.chunked_scratch.take().unwrap()
    } else {
        let chunk_alloc_len = prefill_dense_m_bucket(max_chunk);
        let new_buf = ScratchBuffers::alloc_soa(gpu, chunk_alloc_len, 1, weights)?;
        gc.chunked_scratch_seq_len = chunk_alloc_len.max(gc.chunked_scratch_seq_len);
        new_buf
    };

    for il in 0..weights.n_layers {
        // See `forward_gemma4_prefill` for the SSD-offload scale-cache
        // staleness rationale.
        if crate::model::expert_ssd_store::moe_ssd_enabled() {
            unsafe { laiath_kernels::onednn::laiath_pgq_clear_scale_cache(); }
        }
        let owned_layer;
        let layer: &LayerWeights = if il < weights.layers.len()
            && !crate::model::expert_ssd_store::moe_ssd_enabled()
        {
            &weights.layers[il]
        } else {
            // Offload path: mirror Qwen's cold-prefill arena-pileup fix
            // (forward/qwen/prefill.rs) — drain the queue before allocating
            // this layer's fresh arenas so the previous iteration's
            // enqueued-but-undrained free is physically reclaimed first.
            gpu.sync();
            owned_layer = weights.load_layer(il, gpu)?;
            &owned_layer
        };

        let window_len = match layer.layer_type {
            LayerType::SlidingWindow => sliding_window,
            _ => 0,
        };

        let (_, fa_rank) = gc.layer_map[il];
        let bt_dev = gc.fa_block_tables_dev.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "prefill_fullseq_moe_gemma4 requires fa_block_tables_dev populated"
            ))?[fa_rank].as_ptr();
        let backing = gc.fa_backing.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "prefill_fullseq_moe_gemma4 requires bf16 paged KV backing"
            ))?;
        let k_pool = backing.k_mut_ptr(fa_rank);
        let v_pool = backing.v_mut_ptr(fa_rank);
        let total_pool_blocks = backing.blocks_for(fa_rank) as i32;

        // --- attention sub-pass: chunked over Q positions, causal order
        //     preserved (chunk 0 first, its K/V land in the pool before
        //     chunk 1 attends to them, etc). ---
        let mut start = 0usize;
        while start < seq_len {
            let this_chunk = chunk_size.min(seq_len - start);
            let byte_len = (this_chunk * hidden_size) * std::mem::size_of::<f32>();

            // Stage this chunk's residual-stream slice into chunk_buf (row 0).
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    chunk_buf.hidden.as_mut_ptr() as *mut u8,
                    buf.hidden.as_ptr().add(start * hidden_size) as *const u8,
                    byte_len as i64,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!(
                "Gemma4 fullseq-moe chunk hidden stage-in D2D failed (rc={rc})"
            )); }
            chunk_buf.positions.copy_from_host(&pos_ids[start..start + this_chunk])?;

            gemma4_attn_paged_chunk(
                layer, weights, &mut chunk_buf,
                /*seq_q=*/ this_chunk, /*pos_start=*/ start,
                gpu, window_len,
                k_pool, v_pool, bt_dev,
                page_size_i32, fa_rank as i32, blocks_per_session,
                total_pool_blocks,
                /*skip_first_row_kv_write=*/ false,
                /*skip_attn_residual=*/ false,
            )?;

            // Write the post-attn-residual chunk back into the full-seq
            // residual stream.
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    buf.hidden.as_mut_ptr().add(start * hidden_size) as *mut u8,
                    chunk_buf.hidden.as_ptr() as *const u8,
                    byte_len as i64,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!(
                "Gemma4 fullseq-moe chunk hidden stage-out D2D failed (rc={rc})"
            )); }

            // --- dense-MLP sub-pass: chunked, on `chunk_buf` (the shared
            //     expert has no per-chunk reload-floor penalty — a single
            //     expert's weights are read once per chunk regardless of
            //     whether the tokens are batched full-seq or per-chunk).
            //     `chunk_buf.hidden` still holds this chunk's post-attn
            //     residual from the stage-out D2D above, so no re-copy is
            //     needed before running ffn_norm on it. ---
            gemma4_dense_mlp_chunk(
                layer, weights, &mut chunk_buf,
                /*seq_len=*/ this_chunk, gpu, /*skip_ffn_norm=*/ false,
            )?;

            // Stage this chunk's dense-MLP output into the full-seq
            // `buf.shared_down` slice for the merge in the MoE tail below.
            let rc = unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
                    buf.shared_down.as_mut_ptr().add(start * hidden_size) as *mut u8,
                    chunk_buf.shared_down.as_ptr() as *const u8,
                    byte_len as i64,
                )
            };
            if rc != 0 { return Err(anyhow::anyhow!(
                "Gemma4 fullseq-moe chunk shared_down stage-out D2D failed (rc={rc})"
            )); }

            start += this_chunk;
        }

        // --- MoE tail: once per layer, over the FULL sequence. Merges with
        //     `buf.shared_down` (assembled above, chunk by chunk). ---
        gemma4_moe_merge_tail(layer, il, weights, &mut buf, seq_len, gpu)?;
    }

    // Return the chunk scratch to gc for reuse (same convention as the
    // existing chunked paths); the full-seq `buf` is not cached (Increment
    // 0 trade-off — see report).
    gc.chunked_scratch = Some(chunk_buf);

    // Final norm + LM head + softcap (lifted from `prefill_with_cache_gemma4`).
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.hidden.as_ptr(), weights.output_norm.as_ptr(), buf.scratch.as_mut_ptr(),
            seq_len as i32, hidden_size as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 fullseq-moe final norm failed")); }

    let last_offset = ((seq_len - 1) * hidden_size) as isize;
    let last_hidden_ptr = unsafe { buf.scratch.as_ptr().offset(last_offset) };
    let no_soa: Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)> = None;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_soa_kq(
            weights.output_dtype,
            weights.output.as_ptr(), &no_soa, &weights.output_kq_soa,
            last_hidden_ptr,
            buf.logits.as_mut_ptr(),
            1, weights.vocab_size as i32, hidden_size as i32, gpu,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 fullseq-moe LM head matvec failed")); }

    if g4.final_logit_softcap > 0.0 {
        let rc = unsafe {
            laiath_kernels::elementwise::laiath_esimd_logit_softcap(
                buf.logits.as_mut_ptr(),
                g4.final_logit_softcap,
                weights.vocab_size as i32,
            )
        };
        if rc != 0 { return Err(anyhow::anyhow!(
            "Gemma4 fullseq-moe logit softcap failed (rc={rc})"
        )); }
    }

    let mut logits_host = vec![0.0f32; weights.vocab_size];
    buf.logits.copy_to_host(&mut logits_host)?;

    let prenorm = std::env::var("LAIATH_GEMMA4_MTP_PREV_HIDDEN_PRENORM")
        .ok().as_deref() == Some("1");
    let last_hidden_host: Vec<f32> = {
        let mut h = vec![0.0f32; hidden_size];
        let src_ptr = if prenorm {
            unsafe { buf.hidden.as_ptr().add((seq_len - 1) * hidden_size) }
        } else {
            unsafe { buf.scratch.as_ptr().add((seq_len - 1) * hidden_size) }
        };
        let rc = laiath_kernels::gpu::raw_memcpy_d2h(
            h.as_mut_ptr() as *mut u8,
            src_ptr as *const u8,
            hidden_size * std::mem::size_of::<f32>(),
        );
        if rc != 0 {
            return Err(anyhow::anyhow!(
                "Gemma4 fullseq-moe last_hidden D->H failed (rc={rc})"
            ));
        }
        h
    };

    session.pos = seq_len;

    Ok(ForwardResult {
        logits: logits_host,
        all_logits: None,
        hidden_state: Some(last_hidden_host),
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}
