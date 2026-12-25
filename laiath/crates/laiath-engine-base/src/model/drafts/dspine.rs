// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! DSpine draft forward (task 11-09-dspine-qwen38-27b-s2-quality, WP3, C-FWD).
//!
//! Follows the DFlash draft contract (`drafts/dflash.rs` module doc: `fc` +
//! `hidden_norm` over the target taps, ctx K/V + block K/V, absolute rope) with
//! three differences:
//!
//! * block-causal attention (KA: `laiath_gqa_attention_noncausal_ct` with
//!   `causal_tail = T`; block row `i` sees the window `[win_start, ctx_len)` and
//!   block rows `0..=i`),
//! * no conv, no YaRN, rope over the full head_dim at flat 1-D absolute
//!   positions `ctx_len + i` (also for image prompts, A8),
//! * a bridge write (KB `laiath_dspine_bridge_write`) after every layer: the next
//!   layer reads `next_norm(out)` and the residual `out` (reference
//!   `dspine_mlx_dspine_mlx_model.py:202-235`); after the last layer
//!   `next_norm` is `output_norm`.
//!
//! The context side is the DFlash one: `dspine_ingest_ctx` runs the shared
//! `ingest_ctx_view` over `DSpineWeights::ctx_view()` (window 8192, rebase on
//! overflow, same `DFlashCtxCache`).

/// First absolute K/V row inside the sliding window: the DFlash rule
/// `ctx_len - (w - 1)` (`dflash.rs` `win_start`), 0 while `ctx_len < w`.
pub fn dspine_win_start(ctx_len: usize, w: usize) -> usize {
    if w > 0 {
        ctx_len.saturating_sub(w - 1)
    } else {
        0
    }
}

/// Absolute K/V rows `[lo, hi)` visible to block row `i` (block-causal): the
/// window context plus block rows `0..=i`. Matches KA's rule `col <= (seq_k -
/// seq_q) + i` in window coordinates (`seq_k = ctx_len + T - win_start`).
pub fn dspine_visible_rows(ctx_len: usize, w: usize, i: usize) -> (usize, usize) {
    (dspine_win_start(ctx_len, w), ctx_len + i + 1)
}

#[cfg(feature = "sycl")]
use anyhow::{anyhow, bail, Context, Result};

#[cfg(feature = "sycl")]
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

#[cfg(feature = "sycl")]
use super::super::weights_dflash::DFlashProjWeight;
#[cfg(feature = "sycl")]
use super::super::weights_dspine::DSpineWeights;
#[cfg(feature = "sycl")]
use super::dflash::{
    ingest_ctx_view, run_proj_pair_quant, run_proj_quant, DFlashCtxCache, DFlashRoundScratch,
    DraftCtxLayer, DraftCtxView, DraftDims, ThcRef,
};
#[cfg(feature = "sycl")]
use super::yarn_rope::rope_asymmetric_maybe_yarn;

#[cfg(feature = "sycl")]
impl DSpineWeights {
    /// Borrowed ctx-ingest view over the draft (rope over the full head_dim,
    /// no YaRN, window = `config.sliding_window`).
    pub(crate) fn ctx_view(&self) -> DraftCtxView<'_> {
        let cfg = &self.config;
        DraftCtxView {
            fc: &self.fc,
            hidden_norm: &self.enc_output_norm,
            layers: self
                .layers
                .iter()
                .map(|l| DraftCtxLayer { k_proj: &l.k_proj, v_proj: &l.v_proj, k_norm: &l.k_norm })
                .collect(),
            hidden: cfg.hidden_size,
            n_kv: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            rms_eps: cfg.rms_eps,
            rope_theta: cfg.rope_theta,
            rope_dim: cfg.head_dim,
            sliding_window: Some(cfg.sliding_window),
            n_extract: cfg.target_layer_ids.len(),
        }
    }
}

/// Per-round scratch of the DSpine draft: a `DFlashRoundScratch` built from
/// explicit dims (BF16 taps, no conv, no YaRN) plus the KB bridge buffers.
#[cfg(feature = "sycl")]
pub struct DSpineRoundScratch {
    pub(super) df: DFlashRoundScratch,
    /// `[C]` bf16: `sqrt(C) * dequant(codebook[anchor])`, once per round.
    anchor_code: DeviceBuffer<u16>,
    /// `laiath_dspine_bridge_scratch_bytes(T, H, C, R)` device bytes.
    bridge_scratch: DeviceBuffer<u8>,
    /// Last-layer stash (KB layout): raw `[T,H]`, rms `[T]`, packed `[T,3R]`.
    stash_raw: DeviceBuffer<f32>,
    stash_rms: DeviceBuffer<f32>,
    stash_packed: DeviceBuffer<f32>,
}

#[cfg(feature = "sycl")]
impl DSpineRoundScratch {
    /// Sized for `T = config.block_size` rows, window `config.sliding_window`
    /// (+T), `chunk_t` = ctx-ingest slab rows. Returns the ctx cache and the
    /// scratch, like `DFlashRoundScratch::alloc_bf16_thc`.
    pub fn alloc(
        w: &DSpineWeights,
        max_ctx_len: usize,
        chunk_t: usize,
        gpu: &GpuDevice,
    ) -> Result<(DFlashCtxCache, Self)> {
        let cfg = &w.config;
        let t = cfg.block_size;
        let dims = DraftDims {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            n_layers: cfg.n_layers,
            n_extract: cfg.target_layer_ids.len(),
            sliding_window: Some(cfg.sliding_window),
            conv: None,
        };
        let (ctx, df) = DFlashRoundScratch::alloc_impl_dims(
            &dims, None, t, max_ctx_len, chunk_t, /*n_slots=*/ 1, gpu, /*use_bf16_thc=*/ true,
        )?;
        let (h, c, r) = (cfg.hidden_size, cfg.code_size, cfg.bridge_rank);
        let scratch_bytes =
            laiath_kernels::dspine::laiath_dspine_bridge_scratch_bytes(t as i32, h as i32, c as i32, r as i32);
        let mk = |what: &str, e: String| anyhow!("dspine scratch {what}: {e}");
        let this = Self {
            df,
            anchor_code: gpu.alloc::<u16>(c).map_err(|e| mk("anchor_code", format!("{e:?}")))?,
            bridge_scratch: gpu
                .alloc::<u8>(scratch_bytes)
                .map_err(|e| mk("bridge_scratch", format!("{e:?}")))?,
            stash_raw: gpu.alloc::<f32>(t * h).map_err(|e| mk("stash_raw", format!("{e:?}")))?,
            stash_rms: gpu.alloc::<f32>(t).map_err(|e| mk("stash_rms", format!("{e:?}")))?,
            stash_packed: gpu
                .alloc::<f32>(t * 3 * r)
                .map_err(|e| mk("stash_packed", format!("{e:?}")))?,
        };
        Ok((ctx, this))
    }

    /// Ctx-ingest slab size this scratch was built with (single source of truth
    /// for `[valid, ctx_len)` chunking, as `DFlashRoundScratch::chunk_t`).
    pub fn chunk_t(&self) -> usize {
        self.df.chunk_t
    }

    /// Block rows this scratch was sized for (`config.block_size`).
    pub fn max_q_len(&self) -> usize {
        self.df.max_q_len
    }
}

/// `dspine_forward` result: borrows of the round scratch, valid until the next call.
#[cfg(feature = "sycl")]
pub struct DSpineFwdOut<'s> {
    /// `[T,H]` bf16: `output_norm(out)` of the last layer (rows 1..T feed the head logits).
    pub normed: &'s DeviceBuffer<u16>,
    /// Last-layer stash (KB layout) for the refinement: `[T,H]` f32 raw.
    pub raw: &'s DeviceBuffer<f32>,
    /// `[T]` f32 rms.
    pub rms: &'s DeviceBuffer<f32>,
    /// `[T,3R]` f32 packed.
    pub packed: &'s DeviceBuffer<f32>,
}

/// Ingest target taps `[valid, ctx_len)` into the draft ctx cache (window 8192
/// rebase included). `thc` holds only the not-yet-ingested rows at local row 0
/// (same contract as `dflash_ingest_ctx`); the caller invalidates the cache
/// once per fresh request.
#[cfg(feature = "sycl")]
pub fn dspine_ingest_ctx<'t>(
    w: &DSpineWeights,
    thc: impl Into<ThcRef<'t>>,
    ctx_len: usize,
    ctx: &mut DFlashCtxCache,
    round: &mut DSpineRoundScratch,
) -> Result<()> {
    ingest_ctx_view(&w.ctx_view(), thc.into(), ctx_len, ctx, &mut round.df)
}

/// One DSpine draft forward over a block of `t` rows (row 0 = anchor, the rest
/// mask rows; `block_embed` = their target embeddings, f32 `[t,H]`).
///
/// Ingests any missing ctx rows first (`thc` as in `dspine_ingest_ctx`; a
/// no-op when `ctx.valid_ctx_len() == ctx_len`), then runs the layers. The
/// ctx watermark stays at `ctx_len`: the block rows written at
/// `[ctx_len, ctx_len + t)` are overwritten next round.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dspine_forward<'s, 't>(
    w: &DSpineWeights,
    block_embed: &DeviceBuffer<f32>,
    anchor_id: u32,
    thc: impl Into<ThcRef<'t>>,
    t: usize,
    ctx_len: usize,
    ctx: &mut DFlashCtxCache,
    round: &'s mut DSpineRoundScratch,
    _gpu: &GpuDevice,
) -> Result<DSpineFwdOut<'s>> {
    use laiath_kernels::{attention, dspine as kb, elementwise, gpu as kgpu};

    let cfg = &w.config;
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let n_h = cfg.n_heads;
    let n_kv = cfg.n_kv_heads;
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps;
    let rope_theta = cfg.rope_theta;
    let (c, r) = (cfg.code_size, cfg.bridge_rank);
    let n_layers = w.layers.len();
    let kv_len = ctx_len + t;

    if n_layers == 0 {
        bail!("dspine_forward: draft has zero layers");
    }
    if t == 0 || t > round.df.max_q_len {
        bail!("dspine_forward: t {t} outside 1..={} (round.max_q_len)", round.df.max_q_len);
    }
    if block_embed.len() < t * hidden {
        bail!("dspine_forward: block_embed buffer too small for t*hidden");
    }
    if ctx.k_ctx_cache.len() != n_layers {
        bail!("dspine_forward: ctx cache has {} layers, draft {n_layers}", ctx.k_ctx_cache.len());
    }
    if round.df.tcat_bf16.is_some() {
        bail!("dspine_forward: scratch has an F32-thc cast buffer (DSpine scratch is BF16-thc only)");
    }
    let thc: ThcRef<'t> = thc.into();
    if matches!(thc, ThcRef::F32(_)) {
        bail!("dspine_forward: target taps must be BF16 (ThcRef::Bf16)");
    }

    // Ctx rows [valid, ctx_len) -> cache (also rebases the window cache so the
    // block rows below fit: ctx_len < cache_base + 2w afterwards).
    ingest_ctx_view(&w.ctx_view(), thc, ctx_len, ctx, &mut round.df)?;

    let win_start = dspine_win_start(ctx_len, cfg.sliding_window);
    let kv_len_win = kv_len - win_start;
    if kv_len_win > round.df.kv_exp_len {
        bail!("dspine_forward: kv_len_win {kv_len_win} exceeds k_exp capacity {}", round.df.kv_exp_len);
    }
    let noise_local_off = (round.df.chunk_t * n_kv * hd) as isize;
    let cache_dst_off = ((ctx_len - ctx.cache_base) * hd) as isize;
    let cache_src_off = ((win_start - ctx.cache_base) * hd) as isize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    // Anchor code: once per round (KB section 2).
    let rc = unsafe {
        kb::laiath_dspine_codebook_rows_bf16(
            w.codebook.as_ptr(), w.codebook.dtype() as i32, anchor_id as i32, 1, c as i32,
            (c as f32).sqrt(), round.anchor_code.as_mut_ptr(),
        )
    };
    if rc != 0 {
        bail!("dspine anchor codebook_rows_bf16 failed (rc={rc})");
    }

    // Residual stream = embeddings; layer 0 input = attn_norm_0(embed).
    {
        let bytes = (t * hidden * std::mem::size_of::<f32>()) as i64;
        let rc = unsafe {
            kgpu::laiath_gpu_memcpy_d2d_async(
                round.df.hidden_f32.as_mut_ptr() as *mut u8,
                block_embed.as_ptr() as *const u8,
                bytes,
            )
        };
        if rc != 0 {
            bail!("dspine init residual d2d memcpy failed");
        }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                round.df.hidden_f32.as_ptr(), w.layers[0].attn_norm.as_ptr(),
                round.df.norm1_bf16.as_mut_ptr(), t as i32, hidden as i32, eps,
            )
        };
        if rc != 0 {
            bail!("dspine layer 0 attn_norm failed");
        }
    }

    for (li, layer) in w.layers.iter().enumerate() {
        let df = &mut round.df;
        // `norm1_bf16` holds this layer's input: attn_norm_0(embed) for layer 0,
        // the previous bridge write's `normed_bf16` after that.
        let run = |a: *const u16, wt: &DFlashProjWeight, out: *mut f32, m: usize, k: usize,
                   n_out: usize, name: &str|
         -> Result<()> {
            run_proj_quant(a, wt, out, m, k, n_out, name).with_context(|| format!("layer {li}"))
        };

        run(df.norm1_bf16.as_ptr(), &layer.q_proj, df.q_f32.as_mut_ptr(), t, hidden, n_h * hd, "q_proj")?;
        run_proj_pair_quant(
            df.norm1_bf16.as_ptr(), &layer.k_proj, &layer.v_proj,
            unsafe { df.k_full_f32.as_mut_ptr().offset(noise_local_off) },
            unsafe { df.v_full_f32.as_mut_ptr().offset(noise_local_off) },
            t, hidden, n_kv * hd, "k_proj noise", "v_proj noise",
        )
        .with_context(|| format!("layer {li}"))?;

        // Per-head q_norm / k_norm.
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                df.q_f32.as_ptr(), layer.q_norm.as_ptr(), df.q_f32.as_mut_ptr(),
                (t * n_h) as i32, hd as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} q_norm failed");
        }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                df.k_full_f32.as_ptr().offset(noise_local_off), layer.k_norm.as_ptr(),
                df.k_full_f32.as_mut_ptr().offset(noise_local_off),
                (t * n_kv) as i32, hd as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} k_norm failed");
        }

        // Rope at flat 1-D absolute positions ctx_len + i (q and block k), full head_dim.
        unsafe {
            rope_asymmetric_maybe_yarn(None, df.q_f32.as_mut_ptr(), t, n_h, hd, hd, rope_theta, ctx_len)
        }
        .map_err(|e| anyhow!("layer {li} q rope failed: {e}"))?;
        unsafe {
            rope_asymmetric_maybe_yarn(
                None, df.k_full_f32.as_mut_ptr().offset(noise_local_off), t, n_kv, hd, hd,
                rope_theta, ctx_len,
            )
        }
        .map_err(|e| anyhow!("layer {li} k rope failed: {e}"))?;

        // q -> [n_h, t, hd] bf16; block k/v -> cache rows [ctx_len, ctx_len + t).
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                df.q_f32.as_ptr(), df.q_bf16.as_mut_ptr(), t as i32, n_h as i32, hd as i32,
                (t * hd) as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} q transpose failed");
        }
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                df.k_full_f32.as_ptr().offset(noise_local_off),
                ctx.k_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                t as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} k transpose failed");
        }
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                df.v_full_f32.as_ptr().offset(noise_local_off),
                ctx.v_ctx_cache[li].as_mut_ptr().offset(cache_dst_off),
                t as i32, n_kv as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} v transpose failed");
        }

        // GQA expand the window [win_start, kv_len) and run block-causal attention
        // (the last t window rows are the block itself: causal_tail = t).
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                ctx.k_ctx_cache[li].as_ptr().offset(cache_src_off), df.k_exp.as_mut_ptr(),
                n_kv as i32, n_h as i32, kv_len_win as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} k gqa expand failed");
        }
        let rc = unsafe {
            elementwise::laiath_repeat_kv_bf16(
                ctx.v_ctx_cache[li].as_ptr().offset(cache_src_off), df.v_exp.as_mut_ptr(),
                n_kv as i32, n_h as i32, kv_len_win as i32, hd as i32, ctx.kv_head_stride as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} v gqa expand failed");
        }
        let rc = unsafe {
            attention::laiath_gqa_attention_noncausal_ct(
                df.q_bf16.as_ptr(), df.k_exp.as_ptr(), df.v_exp.as_ptr(),
                df.attn_out_htd.as_mut_ptr(), t as i32, kv_len_win as i32, n_h as i32,
                n_kv as i32, hd as i32, scale, t as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} gqa_attention_noncausal_ct failed (rc={rc})");
        }

        // o_proj, then attn residual + post-attn norm (fused), SwiGLU MLP.
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                df.attn_out_htd.as_ptr(), df.attn_out_bf16.as_mut_ptr(), n_h as i32, t as i32,
                hd as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} attn out transpose failed");
        }
        run(df.attn_out_bf16.as_ptr(), &layer.o_proj, df.o_proj_out_f32.as_mut_ptr(), t, n_h * hd, hidden, "o_proj")?;
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                df.hidden_f32.as_mut_ptr(), df.o_proj_out_f32.as_ptr(), layer.ffn_norm.as_ptr(),
                df.norm2_bf16.as_mut_ptr(), t as i32, hidden as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} fused attn-residual + post_attn_norm failed");
        }
        run_proj_pair_quant(
            df.norm2_bf16.as_ptr(), &layer.gate_proj, &layer.up_proj,
            df.gate_f32.as_mut_ptr(), df.up_f32.as_mut_ptr(), t, hidden, intermediate,
            "gate_proj", "up_proj",
        )
        .with_context(|| format!("layer {li}"))?;
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu_bf16_out(
                df.gate_f32.as_ptr(), df.up_f32.as_ptr(), df.act_bf16.as_mut_ptr(),
                (t * intermediate) as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} swiglu_bf16_out failed");
        }
        run(df.act_bf16.as_ptr(), &layer.down_proj, df.mlp_out_f32.as_mut_ptr(), t, intermediate, hidden, "down_proj")?;
        // x = h + mlp_out, in place in the residual stream (the bridge reads it).
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                df.hidden_f32.as_ptr(), df.mlp_out_f32.as_ptr(), df.hidden_f32.as_mut_ptr(),
                (t * hidden) as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} mlp residual add failed");
        }

        // Bridge write: out_resid aliases x (allowed); normed_bf16 is the next
        // layer's input (or output_norm(out) after the last layer). Every layer
        // overwrites the stash; the last layer's survives.
        let next_norm_w = if li + 1 < n_layers {
            w.layers[li + 1].attn_norm.as_ptr()
        } else {
            w.output_norm.as_ptr()
        };
        let rc = unsafe {
            kb::laiath_dspine_bridge_write(
                df.hidden_f32.as_ptr(), layer.read.as_ptr(), round.anchor_code.as_ptr(),
                w.packed_w.as_ptr(), w.gate_b.as_ptr(), layer.write.as_ptr(), next_norm_w, eps,
                cfg.pinned.bridge_eps, t as i32, hidden as i32, c as i32, r as i32,
                round.stash_raw.as_mut_ptr(), round.stash_rms.as_mut_ptr(),
                round.stash_packed.as_mut_ptr(), df.hidden_f32.as_mut_ptr(),
                df.norm1_bf16.as_mut_ptr(), round.bridge_scratch.as_mut_ptr(),
            )
        };
        if rc != 0 {
            bail!("layer {li} dspine bridge write failed (rc={rc})");
        }
    }

    let round: &'s DSpineRoundScratch = round;
    Ok(DSpineFwdOut {
        normed: &round.df.norm1_bf16,
        raw: &round.stash_raw,
        rms: &round.stash_rms,
        packed: &round.stash_packed,
    })
}

/// Byte size of every `DSpineBatchScratch` buffer for `n` co-batched sessions of
/// `t` rows each (host-only: `DSpineBatchScratch::alloc` uses it, and the size
/// test runs without the `sycl` feature). `bridge_bytes` is
/// `laiath_dspine_bridge_scratch_bytes(n*t, h, c, r)` (KF FFI, never a typed
/// number); the KE entry needs no scratch.
#[allow(clippy::too_many_arguments)]
pub fn dspine_batch_scratch_sizes(
    t: usize, h: usize, c: usize, r: usize, n: usize,
    n_heads: usize, n_kv: usize, hd: usize, inter: usize, n_layers: usize,
    bridge_bytes: usize,
) -> Vec<(&'static str, usize)> {
    let nt = n * t;
    vec![
        ("hidden_f32", nt * h * 4),
        ("norm1_bf16", nt * h * 2),
        ("norm2_bf16", nt * h * 2),
        ("q_f32", nt * n_heads * hd * 4),
        ("k_f32", nt * n_kv * hd * 4),
        ("v_f32", nt * n_kv * hd * 4),
        ("q_bf16", nt * n_heads * hd * 2),
        ("k_blk_bf16", nt * n_kv * hd * 2),
        ("v_blk_bf16", nt * n_kv * hd * 2),
        ("attn_out_htd", nt * n_heads * hd * 4),
        ("attn_out_bf16", nt * n_heads * hd * 2),
        ("o_proj_out_f32", nt * h * 4),
        ("gate_f32", nt * inter * 4),
        ("up_f32", nt * inter * 4),
        ("act_bf16", nt * inter * 2),
        ("mlp_out_f32", nt * h * 4),
        ("anchor_ids", n * 4),
        ("anchor_codes", n * c * 2),
        ("positions", nt * 4),
        ("params", n * 4 * 4),
        ("k_ctx_ptrs", n_layers * n * 8),
        ("v_ctx_ptrs", n_layers * n * 8),
        ("bridge_scratch", bridge_bytes),
        ("stash_raw", nt * h * 4),
        ("stash_rms", nt * 4),
        ("stash_packed", nt * 3 * r * 4),
    ]
}

/// True when a K-quant projection of `ncols` input columns with this SOA
/// variant takes the single grid-split launch inside a `RowInvariantMultiM`
/// scope (`utils.rs` `quant_matvec_bf16in_kq_m`); everything else would fall to
/// the balanced split, whose launch count grows with m. `soa_dtype` is the
/// `KQuantSoa` variant's id (Q4K 12, Q5K 13, Q6K 14), `None` without SOA.
#[cfg_attr(not(feature = "sycl"), allow(dead_code))]
pub(crate) fn ri_grid_shape_ok(dtype: u32, soa_dtype: Option<u32>, ncols: usize) -> bool {
    soa_dtype == Some(dtype) && matches!(dtype, 12..=14) && ncols >= 256 && ncols % 256 == 0
}

/// Scratch of `dspine_forward_batched`: every buffer holds the rows of all
/// `n_slots` co-batched sessions (`n*T` rows, session-major).
#[cfg(feature = "sycl")]
pub struct DSpineBatchScratch {
    n_slots: usize,
    t: usize,
    hidden_f32: DeviceBuffer<f32>,
    norm1_bf16: DeviceBuffer<u16>,
    norm2_bf16: DeviceBuffer<u16>,
    q_f32: DeviceBuffer<f32>,
    k_f32: DeviceBuffer<f32>,
    v_f32: DeviceBuffer<f32>,
    q_bf16: DeviceBuffer<u16>,
    /// Pooled block K/V `[n_kv, n*T, hd]` bf16 (session s at rows `s*T..s*T+T`); never written to the ctx caches.
    k_blk_bf16: DeviceBuffer<u16>,
    v_blk_bf16: DeviceBuffer<u16>,
    attn_out_htd: DeviceBuffer<f32>,
    attn_out_bf16: DeviceBuffer<u16>,
    o_proj_out_f32: DeviceBuffer<f32>,
    gate_f32: DeviceBuffer<f32>,
    up_f32: DeviceBuffer<f32>,
    act_bf16: DeviceBuffer<u16>,
    mlp_out_f32: DeviceBuffer<f32>,
    anchor_ids: DeviceBuffer<i32>,
    /// `[n, C]` bf16 anchor codes (one row per session).
    anchor_codes: DeviceBuffer<u16>,
    /// `[n*T]` i32 rope positions `ctx_len_s + j`.
    positions: DeviceBuffer<i32>,
    /// `[n][4]` i32 `{ctx_len, win_start, cache_base, kv_head_stride}` for KE.
    params: DeviceBuffer<i32>,
    /// `[n_layers][n]` device pointers of each session's layer ctx K / V cache.
    k_ctx_ptrs: DeviceBuffer<u64>,
    v_ctx_ptrs: DeviceBuffer<u64>,
    bridge_scratch: DeviceBuffer<u8>,
    stash_raw: DeviceBuffer<f32>,
    stash_rms: DeviceBuffer<f32>,
    stash_packed: DeviceBuffer<f32>,
    /// The projection dtype/shape guard (`ri_grid_shape_ok`) ran once.
    ri_checked: bool,
}

#[cfg(feature = "sycl")]
impl DSpineBatchScratch {
    pub fn alloc(w: &DSpineWeights, n_slots: usize, gpu: &GpuDevice) -> Result<Self> {
        let cfg = &w.config;
        let t = cfg.block_size;
        if n_slots == 0 {
            bail!("DSpineBatchScratch::alloc: n_slots must be >= 1");
        }
        let (h, c, r) = (cfg.hidden_size, cfg.code_size, cfg.bridge_rank);
        let bridge_bytes = laiath_kernels::dspine::laiath_dspine_bridge_scratch_bytes(
            (n_slots * t) as i32, h as i32, c as i32, r as i32,
        );
        let sizes = dspine_batch_scratch_sizes(
            t, h, c, r, n_slots, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.intermediate_size,
            cfg.n_layers, bridge_bytes,
        );
        let bytes = |name: &str| sizes.iter().find(|(k, _)| *k == name).map(|(_, b)| *b).unwrap_or(0);
        macro_rules! buf {
            ($ty:ty, $name:literal) => {
                gpu.alloc::<$ty>(bytes($name) / std::mem::size_of::<$ty>())
                    .map_err(|e| anyhow!("dspine batch scratch {}: {e:?}", $name))?
            };
        }
        Ok(Self {
            n_slots,
            t,
            hidden_f32: buf!(f32, "hidden_f32"),
            norm1_bf16: buf!(u16, "norm1_bf16"),
            norm2_bf16: buf!(u16, "norm2_bf16"),
            q_f32: buf!(f32, "q_f32"),
            k_f32: buf!(f32, "k_f32"),
            v_f32: buf!(f32, "v_f32"),
            q_bf16: buf!(u16, "q_bf16"),
            k_blk_bf16: buf!(u16, "k_blk_bf16"),
            v_blk_bf16: buf!(u16, "v_blk_bf16"),
            attn_out_htd: buf!(f32, "attn_out_htd"),
            attn_out_bf16: buf!(u16, "attn_out_bf16"),
            o_proj_out_f32: buf!(f32, "o_proj_out_f32"),
            gate_f32: buf!(f32, "gate_f32"),
            up_f32: buf!(f32, "up_f32"),
            act_bf16: buf!(u16, "act_bf16"),
            mlp_out_f32: buf!(f32, "mlp_out_f32"),
            anchor_ids: buf!(i32, "anchor_ids"),
            anchor_codes: buf!(u16, "anchor_codes"),
            positions: buf!(i32, "positions"),
            params: buf!(i32, "params"),
            k_ctx_ptrs: buf!(u64, "k_ctx_ptrs"),
            v_ctx_ptrs: buf!(u64, "v_ctx_ptrs"),
            bridge_scratch: buf!(u8, "bridge_scratch"),
            stash_raw: buf!(f32, "stash_raw"),
            stash_rms: buf!(f32, "stash_rms"),
            stash_packed: buf!(f32, "stash_packed"),
            ri_checked: false,
        })
    }

    /// Sessions this scratch was sized for.
    pub fn n_slots(&self) -> usize {
        self.n_slots
    }
}

/// Vocabulary rows of the codebook (`[V, C]`; Q4_K = 144 B per 256 values).
#[cfg(feature = "sycl")]
fn codebook_vocab(w: &DSpineWeights) -> usize {
    use super::super::weights_dspine::DSpineCodebook;
    let c = w.config.code_size;
    match &w.codebook {
        DSpineCodebook::Q4kAos(b) => b.len() / (c / 256 * 144),
        DSpineCodebook::Bf16(b) => b.len() / c,
    }
}

/// `KQuantSoa` variant id (Q4K 12, Q5K 13, Q6K 14) for `ri_grid_shape_ok`.
#[cfg(feature = "sycl")]
fn soa_variant_id(soa: &Option<crate::model::weights::KQuantSoa>) -> Option<u32> {
    use crate::model::weights::KQuantSoa;
    match soa {
        Some(KQuantSoa::Q4K { .. }) => Some(12),
        Some(KQuantSoa::Q5K { .. }) => Some(13),
        Some(KQuantSoa::Q6K { .. }) => Some(14),
        _ => None,
    }
}

/// Batched DSpine draft forward: ONE pass over `n` co-batched sessions' `t`-row
/// blocks (`block_embed` f32 `[n*t, H]`, session-major; `anchor_ids[s]` = row 0
/// of session s). Output `[n*t, H]` bf16 normed + the `[n*t]` stash (KB layout).
///
/// Reuse-before-new (D14): `dspine_forward` is not extended with an n loop. Its
/// attention is the S2 KA oneDNN chain over one uniform `seq_k` (cannot take
/// ragged per-session windows in one launch) and it writes block K/V into the
/// ctx cache and GQA-expands the window, so a loop would make launches grow with
/// n. This entry keeps the S2 function untouched as the tolerance oracle (C-KE
/// P2) and runs every per-layer op once over `n*t` rows, with KE for attention
/// and KF `bridge_write_n`. Only the ctx ingest (D51) is per session.
///
/// Projections run inside one `RowInvariantMultiM` scope through
/// `quant_matvec_bf16in_kq_m`, one grid-split launch per projection for any n
/// (FIX16-K: was chunks of 128 rows, one launch for n <= 8), never `run_proj_quant` /
/// `run_proj_pair_quant`, so a session's rows do not depend on n.
#[cfg(feature = "sycl")]
#[allow(clippy::too_many_arguments)]
pub fn dspine_forward_batched<'s>(
    w: &DSpineWeights,
    block_embed: &DeviceBuffer<f32>,
    anchor_ids: &[u32],
    thcs: &[ThcRef<'_>],
    t: usize,
    ctx_lens: &[usize],
    ctxs: &mut [&mut DFlashCtxCache],
    rounds: &mut [&mut DSpineRoundScratch],
    batch: &'s mut DSpineBatchScratch,
    _gpu: &GpuDevice,
) -> Result<DSpineFwdOut<'s>> {
    use crate::model::utils::{quant_matvec_bf16in_kq_m, RowInvariantMultiM};
    use laiath_kernels::{attention, dspine as kb, elementwise};

    let cfg = &w.config;
    let hidden = cfg.hidden_size;
    let intermediate = cfg.intermediate_size;
    let (n_h, n_kv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    let eps = cfg.rms_eps;
    let (c, r) = (cfg.code_size, cfg.bridge_rank);
    let n_layers = w.layers.len();
    let n = anchor_ids.len();
    let nt = n * t;

    if n_layers == 0 {
        bail!("dspine_forward_batched: draft has zero layers");
    }
    if n == 0 || n > batch.n_slots {
        bail!("dspine_forward_batched: n {n} outside 1..={} (batch.n_slots)", batch.n_slots);
    }
    if t != batch.t || t != 16 {
        bail!("dspine_forward_batched: t {t} must equal the block size 16 (KE width), batch.t {}", batch.t);
    }
    if thcs.len() != n || ctx_lens.len() != n || ctxs.len() != n || rounds.len() != n {
        bail!(
            "dspine_forward_batched: per-session slices disagree (anchors {n}, thcs {}, ctx_lens {}, ctxs {}, rounds {})",
            thcs.len(), ctx_lens.len(), ctxs.len(), rounds.len()
        );
    }
    if block_embed.len() < nt * hidden {
        bail!("dspine_forward_batched: block_embed buffer too small for n*t*hidden");
    }
    for s in 0..n {
        if ctxs[s].k_ctx_cache.len() != n_layers {
            bail!("dspine_forward_batched: session {s} ctx cache has {} layers, draft {n_layers}", ctxs[s].k_ctx_cache.len());
        }
        if rounds[s].df.tcat_bf16.is_some() || matches!(thcs[s], ThcRef::F32(_)) {
            bail!("dspine_forward_batched: session {s} taps must be BF16 (ThcRef::Bf16)");
        }
    }

    // Projection dtype/shape guard, once (weights do not change): a K-quant
    // whose grid arm would decline falls to the balanced split inside the RI
    // scope (launch count grows with m), so it is an error here.
    if !batch.ri_checked {
        for (li, l) in w.layers.iter().enumerate() {
            for (name, wt, k) in [
                ("q_proj", &l.q_proj, hidden),
                ("k_proj", &l.k_proj, hidden),
                ("v_proj", &l.v_proj, hidden),
                ("o_proj", &l.o_proj, n_h * hd),
                ("gate_proj", &l.gate_proj, hidden),
                ("up_proj", &l.up_proj, hidden),
                ("down_proj", &l.down_proj, intermediate),
            ] {
                let (dtype, soa_id, ok) = match wt {
                    DFlashProjWeight::Quant { dtype, soa, .. } => {
                        let sid = soa_variant_id(soa);
                        (*dtype as i64, sid, ri_grid_shape_ok(*dtype, sid, k))
                    }
                    DFlashProjWeight::Bf16(_) => (-1, None, false),
                };
                if !ok {
                    bail!(
                        "DSPINE_RI_PROJ_UNSUPPORTED proj={name} layer={li} dtype={dtype} ncols={k} soa={}",
                        soa_id.map(|v| v.to_string()).unwrap_or_else(|| "none".into())
                    );
                }
            }
        }
        batch.ri_checked = true;
    }

    // Per-session ctx ingest (D51): same call and same m as the solo path; outside the RI scope.
    for s in 0..n {
        let thc = match &thcs[s] {
            ThcRef::F32(b) => ThcRef::F32(*b),
            ThcRef::Bf16(b) => ThcRef::Bf16(*b),
        };
        ingest_ctx_view(&w.ctx_view(), thc, ctx_lens[s], &mut *ctxs[s], &mut rounds[s].df)
            .with_context(|| format!("session {s} ctx ingest"))?;
    }

    // Host-built per-forward tables, one H2D copy each (constant in n).
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut positions = Vec::with_capacity(nt);
    let mut params = Vec::with_capacity(n * 4);
    for s in 0..n {
        let ctx_len = ctx_lens[s];
        let win_start = dspine_win_start(ctx_len, cfg.sliding_window);
        positions.extend((0..t).map(|j| (ctx_len + j) as i32));
        params.extend_from_slice(&[
            ctx_len as i32, win_start as i32, ctxs[s].cache_base as i32, ctxs[s].kv_head_stride as i32,
        ]);
    }
    let mut k_ptrs = Vec::with_capacity(n_layers * n);
    let mut v_ptrs = Vec::with_capacity(n_layers * n);
    for li in 0..n_layers {
        for ctx in ctxs.iter() {
            k_ptrs.push(ctx.k_ctx_cache[li].as_ptr() as u64);
            v_ptrs.push(ctx.v_ctx_cache[li].as_ptr() as u64);
        }
    }
    let ids: Vec<i32> = anchor_ids.iter().map(|&a| a as i32).collect();
    // Synchronous H2D copies: complete before the first kernel below reads them.
    let up = |what: &str, e: laiath_kernels::gpu::GpuError| anyhow!("dspine batch {what} upload: {e:?}");
    batch.positions.copy_from_host(&positions).map_err(|e| up("positions", e))?;
    batch.params.copy_from_host(&params).map_err(|e| up("params", e))?;
    batch.k_ctx_ptrs.copy_from_host(&k_ptrs).map_err(|e| up("k_ctx_ptrs", e))?;
    batch.v_ctx_ptrs.copy_from_host(&v_ptrs).map_err(|e| up("v_ctx_ptrs", e))?;
    batch.anchor_ids.copy_from_host(&ids).map_err(|e| up("anchor_ids", e))?;
    let (p0, p1, p2, p3) = (params[0], params[1], params[2], params[3]);

    // Anchor codes `[n, C]`: one gather launch for all sessions (KF).
    let rc = unsafe {
        kb::laiath_dspine_codebook_gather_bf16(
            w.codebook.as_ptr(), w.codebook.dtype() as i32, batch.anchor_ids.as_ptr(), n as i32,
            codebook_vocab(w) as i32, c as i32, (c as f32).sqrt(), batch.anchor_codes.as_mut_ptr(),
        )
    };
    if rc != 0 {
        bail!("dspine batch anchor codebook_gather_bf16 failed (rc={rc})");
    }

    let _ri = RowInvariantMultiM::enter();
    // `c[nt, n_out] = a[nt, k] @ wt^T`: ONE call per projection for all nt rows
    // (FIX16-K C-RILIFT: was chunks of ROW_INVARIANT_MAX_M = 128 rows; the RI
    // grid arm has no m bound, so the launch count is constant in n).
    let proj = |a: *const u16, wt: &DFlashProjWeight, out: *mut f32, k: usize, n_out: usize, name: &str|
     -> Result<()> {
        let DFlashProjWeight::Quant { dtype, soa, .. } = wt else {
            bail!("{name}: BF16-resident weight in the row-invariant batched path");
        };
        let rc = unsafe {
            quant_matvec_bf16in_kq_m(*dtype, soa, a, out, n_out as i32, k as i32, nt as i32)
        };
        if rc != 0 {
            bail!("{name} (ri grid, nt={nt}) failed (rc={rc})");
        }
        Ok(())
    };

    // Residual stream = embeddings; layer 0 input = attn_norm_0(embed).
    {
        let bytes = (nt * hidden * std::mem::size_of::<f32>()) as i64;
        let rc = unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                batch.hidden_f32.as_mut_ptr() as *mut u8, block_embed.as_ptr() as *const u8, bytes,
            )
        };
        if rc != 0 {
            bail!("dspine batch init residual d2d memcpy failed");
        }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm_bf16_out(
                batch.hidden_f32.as_ptr(), w.layers[0].attn_norm.as_ptr(),
                batch.norm1_bf16.as_mut_ptr(), nt as i32, hidden as i32, eps,
            )
        };
        if rc != 0 {
            bail!("dspine batch layer 0 attn_norm failed");
        }
    }

    for (li, layer) in w.layers.iter().enumerate() {
        let ctxl = |e: anyhow::Error| e.context(format!("layer {li}"));
        proj(batch.norm1_bf16.as_ptr(), &layer.q_proj, batch.q_f32.as_mut_ptr(), hidden, n_h * hd, "q_proj").map_err(ctxl)?;
        proj(batch.norm1_bf16.as_ptr(), &layer.k_proj, batch.k_f32.as_mut_ptr(), hidden, n_kv * hd, "k_proj").map_err(ctxl)?;
        proj(batch.norm1_bf16.as_ptr(), &layer.v_proj, batch.v_f32.as_mut_ptr(), hidden, n_kv * hd, "v_proj").map_err(ctxl)?;

        // Per-head q_norm / k_norm.
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                batch.q_f32.as_ptr(), layer.q_norm.as_ptr(), batch.q_f32.as_mut_ptr(),
                (nt * n_h) as i32, hd as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} q_norm failed");
        }
        let rc = unsafe {
            elementwise::laiath_esimd_rms_norm(
                batch.k_f32.as_ptr(), layer.k_norm.as_ptr(), batch.k_f32.as_mut_ptr(),
                (nt * n_kv) as i32, hd as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} k_norm failed");
        }

        // Rope: ONE call each, per-row positions ctx_len_s + j, full head_dim.
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                batch.q_f32.as_ptr(), batch.q_f32.as_mut_ptr(), batch.positions.as_ptr(),
                nt as i32, n_h as i32, hd as i32, hd as i32, cfg.rope_theta,
            )
        };
        if rc != 0 {
            bail!("layer {li} q rope failed (rc={rc})");
        }
        let rc = unsafe {
            elementwise::laiath_rope_neox(
                batch.k_f32.as_ptr(), batch.k_f32.as_mut_ptr(), batch.positions.as_ptr(),
                nt as i32, n_kv as i32, hd as i32, hd as i32, cfg.rope_theta,
            )
        };
        if rc != 0 {
            bail!("layer {li} k rope failed (rc={rc})");
        }

        // q -> [n_h, nt, hd]; block k/v -> pooled [n_kv, nt, hd] (not the ctx caches).
        let head_stride = (nt * hd) as i32;
        for (what, src, dst, heads) in [
            ("q", batch.q_f32.as_ptr(), batch.q_bf16.as_mut_ptr(), n_h),
            ("k", batch.k_f32.as_ptr(), batch.k_blk_bf16.as_mut_ptr(), n_kv),
            ("v", batch.v_f32.as_ptr(), batch.v_blk_bf16.as_mut_ptr(), n_kv),
        ] {
            let rc = unsafe {
                elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                    src, dst, nt as i32, heads as i32, hd as i32, head_stride,
                )
            };
            if rc != 0 {
                bail!("layer {li} {what} transpose failed");
            }
        }

        // ONE KE launch over n sessions.
        let rc = unsafe {
            attention::laiath_esimd_dspine_attn_nsess_lgrf(
                batch.q_bf16.as_ptr(), batch.attn_out_htd.as_mut_ptr(), batch.k_blk_bf16.as_ptr(),
                batch.v_blk_bf16.as_ptr(), n as i32, t as i32, n_h as i32, n_kv as i32, hd as i32,
                scale,
                batch.k_ctx_ptrs.as_ptr().add(li * n) as *const *const u16,
                batch.v_ctx_ptrs.as_ptr().add(li * n) as *const *const u16,
                batch.params.as_ptr(), p0, p1, p2, p3,
            )
        };
        if rc != 0 {
            bail!("layer {li} dspine_attn_nsess_lgrf failed (rc={rc})");
        }

        // o_proj, attn residual + post-attn norm (fused), SwiGLU MLP.
        let rc = unsafe {
            elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(
                batch.attn_out_htd.as_ptr(), batch.attn_out_bf16.as_mut_ptr(), n_h as i32,
                nt as i32, hd as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} attn out transpose failed");
        }
        proj(batch.attn_out_bf16.as_ptr(), &layer.o_proj, batch.o_proj_out_f32.as_mut_ptr(), n_h * hd, hidden, "o_proj").map_err(ctxl)?;
        let rc = unsafe {
            elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                batch.hidden_f32.as_mut_ptr(), batch.o_proj_out_f32.as_ptr(), layer.ffn_norm.as_ptr(),
                batch.norm2_bf16.as_mut_ptr(), nt as i32, hidden as i32, eps,
            )
        };
        if rc != 0 {
            bail!("layer {li} fused attn-residual + post_attn_norm failed");
        }
        proj(batch.norm2_bf16.as_ptr(), &layer.gate_proj, batch.gate_f32.as_mut_ptr(), hidden, intermediate, "gate_proj").map_err(ctxl)?;
        proj(batch.norm2_bf16.as_ptr(), &layer.up_proj, batch.up_f32.as_mut_ptr(), hidden, intermediate, "up_proj").map_err(ctxl)?;
        let rc = unsafe {
            elementwise::laiath_esimd_swiglu_bf16_out(
                batch.gate_f32.as_ptr(), batch.up_f32.as_ptr(), batch.act_bf16.as_mut_ptr(),
                (nt * intermediate) as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} swiglu_bf16_out failed");
        }
        proj(batch.act_bf16.as_ptr(), &layer.down_proj, batch.mlp_out_f32.as_mut_ptr(), intermediate, hidden, "down_proj").map_err(ctxl)?;
        let rc = unsafe {
            elementwise::laiath_esimd_add(
                batch.hidden_f32.as_ptr(), batch.mlp_out_f32.as_ptr(), batch.hidden_f32.as_mut_ptr(),
                (nt * hidden) as i32,
            )
        };
        if rc != 0 {
            bail!("layer {li} mlp residual add failed");
        }

        // KF bridge write over n*t rows with each session's anchor code row.
        let next_norm_w = if li + 1 < n_layers {
            w.layers[li + 1].attn_norm.as_ptr()
        } else {
            w.output_norm.as_ptr()
        };
        let rc = unsafe {
            kb::laiath_dspine_bridge_write_n(
                batch.hidden_f32.as_ptr(), layer.read.as_ptr(), batch.anchor_codes.as_ptr(),
                w.packed_w.as_ptr(), w.gate_b.as_ptr(), layer.write.as_ptr(), next_norm_w, eps,
                cfg.pinned.bridge_eps, n as i32, t as i32, hidden as i32, c as i32, r as i32,
                batch.stash_raw.as_mut_ptr(), batch.stash_rms.as_mut_ptr(),
                batch.stash_packed.as_mut_ptr(), batch.hidden_f32.as_mut_ptr(),
                batch.norm1_bf16.as_mut_ptr(), batch.bridge_scratch.as_mut_ptr(),
            )
        };
        if rc != 0 {
            bail!("layer {li} dspine bridge write_n failed (rc={rc})");
        }
    }

    let batch: &'s DSpineBatchScratch = batch;
    Ok(DSpineFwdOut {
        normed: &batch.norm1_bf16,
        raw: &batch.stash_raw,
        rms: &batch.stash_rms,
        packed: &batch.stash_packed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// R2: `DSpineBatchScratch` byte sizes for n = 1, 2, 4 follow the formula.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn batch_scratch_sizes_rows() {
        let (t, h, c, r, nh, nkv, hd, inter, layers) = (16usize, 5120, 1024, 64, 32, 8, 128, 17408, 5);
        let get = |v: &[(&str, usize)], k: &str| v.iter().find(|(n, _)| *n == k).unwrap().1;
        for n in [1usize, 2, 4] {
            let nt = n * t;
            let s = dspine_batch_scratch_sizes(t, h, c, r, n, nh, nkv, hd, inter, layers, 777);
            assert_eq!(get(&s, "hidden_f32"), nt * h * 4, "hidden n={n}");
            assert_eq!(get(&s, "q_bf16"), nt * nh * hd * 2, "q_bf16 n={n}");
            assert_eq!(get(&s, "k_blk_bf16"), nt * nkv * hd * 2, "k_blk n={n}");
            assert_eq!(get(&s, "attn_out_htd"), nt * nh * hd * 4, "attn_out n={n}");
            assert_eq!(get(&s, "gate_f32"), nt * inter * 4, "gate n={n}");
            assert_eq!(get(&s, "anchor_codes"), n * c * 2, "anchor_codes n={n}");
            assert_eq!(get(&s, "positions"), nt * 4, "positions n={n}");
            assert_eq!(get(&s, "params"), n * 16, "params n={n}");
            assert_eq!(get(&s, "k_ctx_ptrs"), layers * n * 8, "k ptrs n={n}");
            assert_eq!(get(&s, "stash_packed"), nt * 3 * r * 4, "stash_packed n={n}");
            assert_eq!(get(&s, "stash_rms"), nt * 4, "stash_rms n={n}");
            // The KF byte term enters unchanged.
            assert_eq!(get(&s, "bridge_scratch"), 777, "bridge n={n}");
            // Negative control: every row-scaled buffer is exactly n x the n=1 size.
            let s1 = dspine_batch_scratch_sizes(t, h, c, r, 1, nh, nkv, hd, inter, layers, 777);
            for (name, b) in &s {
                if *name != "bridge_scratch" {
                    assert_eq!(*b, n * get(&s1, name), "{name} not linear in n={n}");
                }
            }
        }
    }

    /// R2 (item 15): the grid-arm dtype/shape guard.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn ri_grid_shape_rows() {
        assert!(ri_grid_shape_ok(12, Some(12), 5120));
        assert!(ri_grid_shape_ok(14, Some(14), 17408));
        assert!(ri_grid_shape_ok(13, Some(13), 6144));
        assert!(!ri_grid_shape_ok(8, None, 5120), "Q8_0");
        assert!(!ri_grid_shape_ok(12, None, 5120), "no SOA");
        assert!(!ri_grid_shape_ok(12, Some(14), 5120), "SOA variant mismatch");
        assert!(!ri_grid_shape_ok(12, Some(12), 5000), "ncols not a multiple of 256");
        assert!(!ri_grid_shape_ok(12, Some(12), 128), "ncols < 256");
    }

    /// R3, R6: window start and the block-causal visible range per block row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none",
        api="none", judgment="deterministic-assert",
    )]
    #[test]
    fn window_rows() {
        let w = 8192;
        // (ctx_len, win_start)
        for (ctx, start) in [(100usize, 0usize), (8191, 0), (8192, 1), (20000, 20000 - 8191)] {
            assert_eq!(dspine_win_start(ctx, w), start, "win_start ctx={ctx}");
            // row 0 sees the window + itself; row 15 sees the window + block rows 0..=15.
            assert_eq!(dspine_visible_rows(ctx, w, 0), (start, ctx + 1), "row 0 ctx={ctx}");
            assert_eq!(dspine_visible_rows(ctx, w, 15), (start, ctx + 16), "row 15 ctx={ctx}");
            let (lo, hi) = dspine_visible_rows(ctx, w, 15);
            // Window never holds more than w-1 ctx rows + the 16 block rows.
            assert!(hi - lo <= (w - 1) + 16, "span ctx={ctx}");
            // KA rule in window coordinates: col <= (seq_k - seq_q) + i.
            let seq_k = ctx + 16 - start;
            assert_eq!(hi - start - 1, (seq_k - 16) + 15, "KA col rule ctx={ctx}");
        }
        // Negative control: an off-by-one window (`ctx - w`) must not equal the rule.
        assert_ne!(dspine_win_start(8192, w), 8192 - w);
        // w = 0 disables the window.
        assert_eq!(dspine_win_start(20000, 0), 0);
    }
}
