// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 DSpark draft forward (task 12-08 S3, WP4, C-DRAFT / R4).
//!
//! Host orchestration over existing kernels only (no kernel source):
//!
//! * ctx side: per draft layer `l`, `cur = rms_norm(sum_i alpha[l][i] * tap_i) * dflare_norm[l]`, the
//!   `attn_k_ctx` / `attn_v_ctx` projections, `k_ctx_norm`, RoPE, then the transpose into a
//!   [`DFlashCtxCache`] (taps are the C-TAP buffer, `[rows][4][2304]` f32);
//! * noise block: 8 rows (slot 0 = `rms(embed[anchor]) * token_embd_norm`, slots 1..7 = `mask_embd`), 3
//!   blocks, 24 q / 8 kv heads, hd 128, non-causal attention over `[win_start, ctx_len + 8)` with the
//!   per-layer SWA flag as a k/v pointer offset;
//! * Markov rnn head, per draft position `i = 1..=7` (state starts at 0, first `prev` = anchor):
//!   `joint = joint_proj(concat(state, markov_w1[prev], hidden_i, f_rnn))`, gates on the host,
//!   `v = hidden_out * markov + b`, ONE full-vocab lm_head matvec of `hidden_i + v` (the unembed is linear,
//!   so this equals `unembed(hidden_i) + unembed(v)`), softcap, argmax. Full vocabulary, no subset
//!   and no shadow copy (behavioral guideline 9).
//!
//! `draft()` has no position argument: the draft owns the ctx watermark. Each call ingests ALL rows of
//! `taps` at absolute positions `[valid, valid + taps.rows())` and the noise block sits at
//! `ctx_len = valid + rows`; `f_rnn` is taken from the last tap row.

use anyhow::{anyhow, bail, ensure, Context, Result};
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::{attention, dequant_q4_0, elementwise, elementwise_q4_0, gpu as kgpu, onednn};

use super::dflash::{run_proj_pair_quant, run_proj_quant, DFlashCtxCache};
use super::yarn_rope::rope_asymmetric_maybe_yarn;
use crate::model::arch::inkling2_loop::taps::{Inkling2Taps, N_TAPS, TAP_H};
use crate::model::weights::ModelWeights;
use crate::model::weights_dflash::DFlashWeights;

/// Noise-block rows (anchor + 7 mask slots).
const BLOCK: usize = 8;
/// Draft ids returned per call.
pub const N_DRAFT: usize = BLOCK - 1;
/// Tap rows ingested per ctx chunk.
const CHUNK: usize = 256;
const MARKOV_RANK: usize = 256;
const JOINT_IN: usize = MARKOV_RANK + MARKOV_RANK + 2 * TAP_H;
const JOINT_OUT: usize = 3 * MARKOV_RANK;

fn ck(rc: i32, what: &str) -> Result<()> {
    if rc != 0 {
        bail!("dspark_inkling: {what} failed (rc={rc})");
    }
    Ok(())
}

fn buf<T: Copy>(gpu: &GpuDevice, n: usize, what: &str) -> Result<DeviceBuffer<T>> {
    gpu.alloc::<T>(n.max(1)).map_err(|e| anyhow!("dspark_inkling alloc {what} ({n}): {e:?}"))
}

fn bf16_rne(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    ((b + ((b >> 16) & 1) + 0x7fff) >> 16) as u16
}

fn h2d<T>(dst: *mut T, src: &[T]) -> Result<()> {
    let rc = unsafe { kgpu::laiath_gpu_memcpy_h2d(dst as *mut u8, src.as_ptr() as *const u8, std::mem::size_of_val(src) as i64) };
    ck(rc, "h2d")
}

/// Target-side handles the draft needs (lm_head, embedding, `token_embd_norm`). Raw pointers into the
/// target [`ModelWeights`]: the weights must outlive the draft (the engine owns both).
pub struct InklingTargetRefs {
    lm_head: *const u8,
    lm_dtype: u32,
    lm_rows: usize,
    /// Q8_0 lm_head SOA planes (scales, values) of the target globals: the same bf16-in m-row function as
    /// the target's `driver::lm_head_logits` (S3 perf r1, rule 9). `None` -> the AoS `quant_matvec`.
    lm_soa: Option<(*const u8, *const u8)>,
    softcap: f32,
    eps: f32,
    token_embd_norm: *const f32,
    embd: *const u8,
    embd_len: usize,
    embd_dtype: u32,
}

// SAFETY: read-only views of immutable target weights that outlive the draft.
unsafe impl Send for InklingTargetRefs {}

impl InklingTargetRefs {
    pub fn from_weights(weights: &ModelWeights) -> Result<Self> {
        let cfg = weights.config.inkling2.as_ref().ok_or_else(|| anyhow!("dspark_inkling: target is not inkling2"))?;
        let g = weights.inkling2.as_ref().ok_or_else(|| anyhow!("dspark_inkling: target has no inkling2 globals"))?;
        Ok(Self {
            lm_head: weights.output.as_ptr(),
            lm_dtype: weights.output_dtype,
            lm_rows: crate::model::arch::inkling2_loop::forward::lm_head_rows(&weights.config),
            lm_soa: if weights.output_dtype == 8 { g.lm_head_soa.as_ref().map(|(s, v)| (s.as_ptr(), v.as_ptr())) } else { None },
            softcap: cfg.final_logit_softcap,
            eps: cfg.rms_eps,
            token_embd_norm: g.token_embd_norm.as_ptr(),
            embd: weights.token_embd_cpu.as_ptr(),
            embd_len: weights.token_embd_cpu.len(),
            embd_dtype: crate::model::weight_util::tensor_dtype(&weights.gguf, "token_embd.weight"),
        })
    }
}

/// Fuse matrix `[4][4]`: as-is when every row is >= 0 and sums to 1 +- 1e-3, else a softmax per row.
fn resolve_fuse(raw: &[f32; 16]) -> ([[f32; 4]; 4], bool) {
    let as_is = raw.chunks(4).all(|r| r.iter().all(|&v| v >= 0.0) && (r.iter().sum::<f32>() - 1.0).abs() <= 1e-3);
    let mut a = [[0f32; 4]; 4];
    for (i, r) in raw.chunks(4).enumerate() {
        if as_is {
            a[i].copy_from_slice(r);
        } else {
            let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = r.iter().map(|v| (v - m).exp()).collect();
            let s: f32 = e.iter().sum();
            for j in 0..4 {
                a[i][j] = e[j] / s;
            }
        }
    }
    (a, as_is)
}

/// Host copies of the draft-side diagnostic tensors of the last call (`capture` on).
#[derive(Default)]
pub struct DraftDiag {
    pub noise_in: Vec<f32>,
    pub block_first: Vec<f32>,
    pub block_last: Vec<f32>,
}

pub struct DSparkInklingDraft {
    w: *const DFlashWeights,
    refs: InklingTargetRefs,
    ctx: DFlashCtxCache,
    /// Rows the `ctx` cache was allocated for (grown on demand by `ensure_ctx_capacity`).
    ctx_cap: usize,
    valid: usize,
    alpha: [[f32; 4]; 4],
    alpha_rep: Vec<DeviceBuffer<f32>>,
    swa: Vec<bool>,
    window: usize,
    // ctx ingest scratch
    c_fused: DeviceBuffer<f32>,
    c_norm_bf16: DeviceBuffer<u16>,
    c_k: DeviceBuffer<f32>,
    c_v: DeviceBuffer<f32>,
    // noise block scratch (BLOCK rows)
    hidden: DeviceBuffer<f32>,
    out_f32: DeviceBuffer<f32>,
    norm1: DeviceBuffer<u16>,
    norm2: DeviceBuffer<u16>,
    q_f32: DeviceBuffer<f32>,
    q_bf16: DeviceBuffer<u16>,
    k_f32: DeviceBuffer<f32>,
    v_f32: DeviceBuffer<f32>,
    attn_htd: DeviceBuffer<f32>,
    attn_bf16: DeviceBuffer<u16>,
    o_out: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    act: DeviceBuffer<u16>,
    mlp_out: DeviceBuffer<f32>,
    exp_cap: usize,
    k_exp: Option<DeviceBuffer<u16>>,
    v_exp: Option<DeviceBuffer<u16>>,
    // markov head scratch
    embd_dev: DeviceBuffer<f32>,
    f_rnn: DeviceBuffer<f32>,
    concat: DeviceBuffer<u16>,
    idx: DeviceBuffer<i32>,
    joint: DeviceBuffer<f32>,
    markov_bf16: DeviceBuffer<u16>,
    hid_out: DeviceBuffer<f32>,
    x_f32: DeviceBuffer<f32>,
    /// `[2][lm_rows]`: the SOA route writes the padded second row too (row 0 is read).
    logits: DeviceBuffer<f32>,
    /// `[2][h]` bf16 lm_head input of the SOA route (the row twice: m=2 padding).
    lm_bf: DeviceBuffer<u16>,
    tok: DeviceBuffer<i32>,
    pub capture: bool,
    pub last_diag: Option<DraftDiag>,
}

// SAFETY: `w` points at the draft weights owned by the engine next to this struct (contract of `new`).
unsafe impl Send for DSparkInklingDraft {}

impl DSparkInklingDraft {
    /// `weights` (an Inkling DSpark draft, `inkling: Some`) and the target behind `refs` must outlive
    /// the returned draft. `max_ctx_len` bounds the ctx rows (cache allocated without a sliding window:
    /// SWA layers read through a pointer offset only).
    pub fn new(weights: &DFlashWeights, refs: InklingTargetRefs, max_ctx_len: usize, gpu: &GpuDevice) -> Result<Self> {
        let ex = weights.inkling.as_ref().ok_or_else(|| anyhow!("dspark_inkling: draft weights carry no inkling extras"))?;
        let (h, nh, nkv, hd, nl) = (weights.hidden_size, weights.n_heads, weights.n_kv_heads, weights.head_dim, weights.layers.len());
        ensure!(h == TAP_H && hd == 128 && nh * hd >= 1 && nl > 0 && weights.markov_w1.is_some(), "dspark_inkling: unexpected draft dims");
        ensure!(nl == ex.attn_k_ctx.len() && nl == ex.dflare_norm.len() && nl == ex.k_ctx_norm.len(), "dspark_inkling: per-layer ctx tensors != layers");
        ensure!(N_TAPS == 4, "dspark_inkling: tap count");
        let mut raw = [0f32; 16];
        ex.dspark_fuse.copy_to_host(&mut raw).map_err(|e| anyhow!("dspark_inkling fuse D2H: {e:?}"))?;
        let (alpha, as_is) = resolve_fuse(&raw);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("INKLING2-SPEC fuse={}", if as_is { "as-is" } else { "softmax" }));
        let mut alpha_rep = Vec::with_capacity(4);
        for row in &alpha {
            let rep: Vec<f32> = (0..CHUNK).flat_map(|_| row.iter().cloned()).collect();
            let b = buf::<f32>(gpu, CHUNK * 4, "alpha_rep")?;
            b.copy_from_host(&rep).map_err(|e| anyhow!("alpha_rep H2D: {e:?}"))?;
            alpha_rep.push(b);
        }
        let swa: Vec<bool> = (0..nl).map(|l| ex.swa_layers.contains(&l)).collect();
        let inter = weights.intermediate_size;
        let lm_rows = refs.lm_rows;
        let ctx = DFlashCtxCache::alloc_dims(nkv, hd, nl, None, BLOCK, max_ctx_len, gpu)?;
        Ok(Self {
            w: weights as *const _,
            refs,
            ctx,
            ctx_cap: max_ctx_len,
            valid: 0,
            alpha,
            alpha_rep,
            swa,
            window: ex.window,
            c_fused: buf(gpu, CHUNK * h, "c_fused")?,
            c_norm_bf16: buf(gpu, CHUNK * h, "c_norm")?,
            c_k: buf(gpu, CHUNK * nkv * hd, "c_k")?,
            c_v: buf(gpu, CHUNK * nkv * hd, "c_v")?,
            hidden: buf(gpu, BLOCK * h, "hidden")?,
            out_f32: buf(gpu, BLOCK * h, "out")?,
            norm1: buf(gpu, BLOCK * h, "norm1")?,
            norm2: buf(gpu, BLOCK * h, "norm2")?,
            q_f32: buf(gpu, BLOCK * nh * hd, "q")?,
            q_bf16: buf(gpu, BLOCK * nh * hd, "q_bf16")?,
            k_f32: buf(gpu, BLOCK * nkv * hd, "k")?,
            v_f32: buf(gpu, BLOCK * nkv * hd, "v")?,
            attn_htd: buf(gpu, BLOCK * nh * hd, "attn_htd")?,
            attn_bf16: buf(gpu, BLOCK * nh * hd, "attn_bf16")?,
            o_out: buf(gpu, BLOCK * h, "o_out")?,
            gate: buf(gpu, BLOCK * inter, "gate")?,
            up: buf(gpu, BLOCK * inter, "up")?,
            act: buf(gpu, BLOCK * inter, "act")?,
            mlp_out: buf(gpu, BLOCK * h, "mlp_out")?,
            exp_cap: 0,
            k_exp: None,
            v_exp: None,
            embd_dev: buf(gpu, h, "embd")?,
            f_rnn: buf(gpu, h, "f_rnn")?,
            concat: buf(gpu, JOINT_IN, "concat")?,
            idx: buf(gpu, 1, "idx")?,
            joint: buf(gpu, JOINT_OUT, "joint")?,
            markov_bf16: buf(gpu, MARKOV_RANK, "markov_bf16")?,
            hid_out: buf(gpu, h, "hid_out")?,
            x_f32: buf(gpu, h, "x")?,
            logits: buf(gpu, 2 * lm_rows, "logits")?,
            lm_bf: buf(gpu, 2 * h, "lm_bf16")?,
            tok: buf(gpu, 1, "tok")?,
            capture: false,
            last_diag: None,
        })
    }

    fn weights(&self) -> &DFlashWeights {
        // SAFETY: contract of `new`.
        unsafe { &*self.w }
    }

    /// Grow the ctx cache (re-alloc, rows dropped) so it holds `rows` rounded up to BLOCK; a no-op when it
    /// already does. Call at request start before `reset()` / seeding.
    pub fn ensure_ctx_capacity(&mut self, rows: usize, gpu: &GpuDevice) -> Result<()> {
        let need = rows.div_ceil(BLOCK) * BLOCK;
        if need <= self.ctx_cap {
            return Ok(());
        }
        let w = self.weights();
        let (nkv, hd, nl) = (w.n_kv_heads, w.head_dim, w.layers.len());
        self.ctx = DFlashCtxCache::alloc_dims(nkv, hd, nl, None, BLOCK, need, gpu)?;
        self.ctx_cap = need;
        self.valid = 0;
        Ok(())
    }

    /// Forget all ctx rows (new request).
    pub fn reset(&mut self) {
        self.valid = 0;
        self.ctx.invalidate_ctx_cache();
    }

    pub fn ctx_len(&self) -> usize {
        self.valid
    }

    /// Seed rows `[0, len)` from the engine-owned draft sub-pool (radix hit) and move the watermark.
    pub fn seed_from_pool(
        &mut self, pool_k: &dyn Fn(usize) -> *const u16, pool_v: &dyn Fn(usize) -> *const u16, block_refs: &[u32],
        page: usize, len: usize, gpu: &GpuDevice,
    ) -> Result<()> {
        let w = self.weights();
        let (nkv, hd) = (w.n_kv_heads, w.head_dim);
        self.ctx.seed_from_pool(pool_k, pool_v, block_refs, page, nkv, hd, len, std::ptr::null(), gpu)?;
        self.valid = len;
        Ok(())
    }

    /// Publish rows `[0, len)` to the draft sub-pool.
    pub fn publish_to_pool(
        &self, pool_k: &dyn Fn(usize) -> *mut u16, pool_v: &dyn Fn(usize) -> *mut u16, block_refs: &[u32],
        page: usize, len: usize, dst_rows: usize, gpu: &GpuDevice,
    ) -> Result<()> {
        let w = self.weights();
        self.ctx.publish_to_pool(pool_k, pool_v, block_refs, page, w.n_kv_heads, w.head_dim, len, dst_rows, gpu)
    }

    /// Ingest `taps` rows into the ctx cache at positions `[valid, valid + rows)`.
    fn ingest(&mut self, taps: &Inkling2Taps) -> Result<()> {
        let (rows, valid) = (taps.rows(), self.valid);
        let w = unsafe { &*self.w };
        let ex = w.inkling.as_ref().unwrap();
        let (h, nkv, hd, eps, theta) = (w.hidden_size, w.n_kv_heads, w.head_dim, w.rms_eps, w.rope_theta);
        let mut r0 = 0;
        while r0 < rows {
            let m = (rows - r0).min(CHUNK);
            let p0 = valid + r0;
            for l in 0..w.layers.len() {
                unsafe {
                    ck(
                        elementwise_q4_0::laiath_moe_weighted_sum_f32_m(
                            taps.ptr(r0, 0), self.alpha_rep[l].as_ptr(), std::ptr::null(), self.c_fused.as_mut_ptr(),
                            std::ptr::null_mut(), m as i32, 4, h as i32,
                        ),
                        "ctx tap fuse",
                    )?;
                    ck(
                        elementwise::laiath_esimd_rms_norm_bf16_out(
                            self.c_fused.as_ptr(), ex.dflare_norm[l].as_ptr(), self.c_norm_bf16.as_mut_ptr(), m as i32, h as i32, eps,
                        ),
                        "ctx dflare_norm",
                    )?;
                    ck(
                        onednn::laiath_onednn_matmul_bf16_batched_bt(
                            self.c_norm_bf16.as_ptr(), ex.attn_k_ctx[l].as_ptr(), self.c_k.as_mut_ptr(), 1, m as i32, h as i32, (nkv * hd) as i32,
                        ),
                        "attn_k_ctx",
                    )?;
                    ck(
                        onednn::laiath_onednn_matmul_bf16_batched_bt(
                            self.c_norm_bf16.as_ptr(), ex.attn_v_ctx[l].as_ptr(), self.c_v.as_mut_ptr(), 1, m as i32, h as i32, (nkv * hd) as i32,
                        ),
                        "attn_v_ctx",
                    )?;
                    ck(
                        elementwise::laiath_esimd_rms_norm(
                            self.c_k.as_ptr(), ex.k_ctx_norm[l].as_ptr(), self.c_k.as_mut_ptr(), (m * nkv) as i32, hd as i32, eps,
                        ),
                        "k_ctx_norm",
                    )?;
                    rope_asymmetric_maybe_yarn(None, self.c_k.as_mut_ptr(), m, nkv, hd, hd, theta, p0)
                        .map_err(|e| anyhow!("ctx k rope: {e}"))?;
                    let dst = ((p0 - self.ctx.cache_base) * hd) as isize;
                    ck(
                        elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                            self.c_k.as_ptr(), self.ctx.k_ctx_cache[l].as_mut_ptr().offset(dst), m as i32, nkv as i32, hd as i32,
                            self.ctx.kv_head_stride as i32,
                        ),
                        "ctx k transpose",
                    )?;
                    ck(
                        elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                            self.c_v.as_ptr(), self.ctx.v_ctx_cache[l].as_mut_ptr().offset(dst), m as i32, nkv as i32, hd as i32,
                            self.ctx.kv_head_stride as i32,
                        ),
                        "ctx v transpose",
                    )?;
                }
            }
            r0 += m;
        }
        self.valid += rows;
        Ok(())
    }

    fn host(&self, b: &DeviceBuffer<f32>, n: usize, gpu: &GpuDevice) -> Result<Vec<f32>> {
        gpu.sync();
        let mut v = vec![0f32; n];
        b.copy_to_host(&mut v).map_err(|e| anyhow!("dspark_inkling D2H: {e:?}"))?;
        Ok(v)
    }

    /// One draft round: ingest `taps`, run the noise block, return the 7 draft ids (positions 1..=7).
    pub fn draft(&mut self, taps: &Inkling2Taps, anchor: u32, gpu: &GpuDevice) -> Result<[u32; N_DRAFT]> {
        ensure!(taps.rows() > 0, "dspark_inkling: empty taps");
        let w = unsafe { &*self.w };
        let ex = w.inkling.as_ref().unwrap();
        let (h, nh, nkv, hd, inter, eps, theta) =
            (w.hidden_size, w.n_heads, w.n_kv_heads, w.head_dim, w.intermediate_size, w.rms_eps, w.rope_theta);
        let nl = w.layers.len();
        self.ingest(taps)?;
        let ctx_len = self.valid;
        let kv_len = ctx_len + BLOCK;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let t = BLOCK;

        // f_rnn = rms(sum alpha[3][i] * tap_i[last row]) * dspark_norm (kept bf16 inside `concat`).
        unsafe {
            ck(
                elementwise_q4_0::laiath_moe_weighted_sum_f32_m(
                    taps.ptr(taps.rows() - 1, 0), self.alpha_rep[3].as_ptr(), std::ptr::null(), self.c_fused.as_mut_ptr(),
                    std::ptr::null_mut(), 1, 4, h as i32,
                ),
                "f_rnn fuse",
            )?;
            ck(
                elementwise::laiath_esimd_rms_norm(self.c_fused.as_ptr(), w.hidden_norm.as_ptr(), self.f_rnn.as_mut_ptr(), 1, h as i32, eps),
                "f_rnn norm",
            )?;
            ck(
                elementwise::laiath_f32_to_bf16(self.f_rnn.as_ptr(), self.concat.as_mut_ptr().add(2 * MARKOV_RANK + h), h as i32),
                "f_rnn bf16",
            )?;
        }

        // Noise block input: slot 0 = rms(embed[anchor]) * token_embd_norm, slots 1.. = mask_embd.
        let emb_slice = unsafe { std::slice::from_raw_parts(self.refs.embd, self.refs.embd_len) };
        let emb = crate::model::utils::embed_lookup(emb_slice, self.refs.embd_dtype, &[anchor], h)?;
        ensure!(emb.len() == h, "dspark_inkling: embedding row {} != {h}", emb.len());
        self.embd_dev.copy_from_host(&emb).map_err(|e| anyhow!("embd H2D: {e:?}"))?;
        unsafe {
            ck(
                elementwise::laiath_esimd_rms_norm(self.embd_dev.as_ptr(), self.refs.token_embd_norm, self.hidden.as_mut_ptr(), 1, h as i32, self.refs.eps),
                "anchor embd norm",
            )?;
            for i in 1..BLOCK {
                ck(
                    kgpu::laiath_gpu_memcpy_d2d_async(
                        self.hidden.as_mut_ptr().add(i * h) as *mut u8, ex.mask_embd.as_ptr() as *const u8, (h * 4) as i64,
                    ),
                    "mask_embd copy",
                )?;
            }
        }
        let mut diag = self.capture.then(DraftDiag::default);
        if let Some(d) = diag.as_mut() {
            d.noise_in = self.host(&self.hidden, BLOCK * h, gpu)?;
        }
        unsafe {
            ck(
                elementwise::laiath_esimd_rms_norm_bf16_out(
                    self.hidden.as_ptr(), w.layers[0].input_norm.as_ptr(), self.norm1.as_mut_ptr(), t as i32, h as i32, eps,
                ),
                "layer 0 input norm",
            )?;
        }

        for (li, layer) in w.layers.iter().enumerate() {
            let win_start = if self.swa[li] && self.window > 0 { ctx_len.saturating_sub(self.window - 1) } else { 0 };
            let kv_len_win = kv_len - win_start;
            let dst_off = ((ctx_len - self.ctx.cache_base) * hd) as isize;
            let src_off = ((win_start - self.ctx.cache_base) * hd) as isize;
            run_proj_quant(self.norm1.as_ptr(), &layer.q_proj, self.q_f32.as_mut_ptr(), t, h, nh * hd, "q_proj").with_context(|| format!("layer {li}"))?;
            run_proj_pair_quant(
                self.norm1.as_ptr(), &layer.k_proj, &layer.v_proj, self.k_f32.as_mut_ptr(), self.v_f32.as_mut_ptr(), t, h, nkv * hd,
                "k_proj noise", "v_proj noise",
            )
            .with_context(|| format!("layer {li}"))?;
            unsafe {
                ck(elementwise::laiath_esimd_rms_norm(self.q_f32.as_ptr(), layer.q_norm.as_ptr(), self.q_f32.as_mut_ptr(), (t * nh) as i32, hd as i32, eps), "q_norm")?;
                ck(elementwise::laiath_esimd_rms_norm(self.k_f32.as_ptr(), layer.k_norm.as_ptr(), self.k_f32.as_mut_ptr(), (t * nkv) as i32, hd as i32, eps), "k_norm")?;
                rope_asymmetric_maybe_yarn(None, self.q_f32.as_mut_ptr(), t, nh, hd, hd, theta, ctx_len).map_err(|e| anyhow!("q rope: {e}"))?;
                rope_asymmetric_maybe_yarn(None, self.k_f32.as_mut_ptr(), t, nkv, hd, hd, theta, ctx_len).map_err(|e| anyhow!("k rope: {e}"))?;
                ck(elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(self.q_f32.as_ptr(), self.q_bf16.as_mut_ptr(), t as i32, nh as i32, hd as i32, (t * hd) as i32), "q transpose")?;
                ck(
                    elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                        self.k_f32.as_ptr(), self.ctx.k_ctx_cache[li].as_mut_ptr().offset(dst_off), t as i32, nkv as i32, hd as i32, self.ctx.kv_head_stride as i32,
                    ),
                    "k transpose",
                )?;
                ck(
                    elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                        self.v_f32.as_ptr(), self.ctx.v_ctx_cache[li].as_mut_ptr().offset(dst_off), t as i32, nkv as i32, hd as i32, self.ctx.kv_head_stride as i32,
                    ),
                    "v transpose",
                )?;
                // Native hd128 kernel (24/8, q_len <= 8); rc != 0 falls back to repeat_kv + noncausal.
                let rc = attention::laiath_esimd_gqa_nc_native_hd128(
                    self.q_bf16.as_ptr(), self.ctx.k_ctx_cache[li].as_ptr().offset(src_off), self.ctx.v_ctx_cache[li].as_ptr().offset(src_off),
                    self.attn_htd.as_mut_ptr(), t as i32, kv_len_win as i32, nh as i32, nkv as i32, hd as i32, scale, self.ctx.kv_head_stride as i64,
                );
                crate::model::kernels::kernel_tier_once("df2_draft_attn", "bf16", if rc == 0 { "fast" } else { "fallback" });
                if rc != 0 {
                    if self.exp_cap < kv_len_win {
                        self.k_exp = Some(buf(gpu, nh * kv_len_win * hd, "k_exp")?);
                        self.v_exp = Some(buf(gpu, nh * kv_len_win * hd, "v_exp")?);
                        self.exp_cap = kv_len_win;
                    }
                    let (ke, ve) = (self.k_exp.as_ref().unwrap(), self.v_exp.as_ref().unwrap());
                    ck(elementwise::laiath_repeat_kv_bf16(self.ctx.k_ctx_cache[li].as_ptr().offset(src_off), ke.as_mut_ptr(), nkv as i32, nh as i32, kv_len_win as i32, hd as i32, self.ctx.kv_head_stride as i32), "k gqa expand")?;
                    ck(elementwise::laiath_repeat_kv_bf16(self.ctx.v_ctx_cache[li].as_ptr().offset(src_off), ve.as_mut_ptr(), nkv as i32, nh as i32, kv_len_win as i32, hd as i32, self.ctx.kv_head_stride as i32), "v gqa expand")?;
                    ck(
                        attention::laiath_gqa_attention_noncausal(
                            self.q_bf16.as_ptr(), ke.as_ptr(), ve.as_ptr(), self.attn_htd.as_mut_ptr(), t as i32, kv_len_win as i32, nh as i32, nkv as i32, hd as i32, scale,
                        ),
                        "gqa_attention_noncausal",
                    )?;
                }
                ck(elementwise::laiath_f32_to_bf16_transpose_htd_to_thd(self.attn_htd.as_ptr(), self.attn_bf16.as_mut_ptr(), nh as i32, t as i32, hd as i32), "attn transpose")?;
            }
            run_proj_quant(self.attn_bf16.as_ptr(), &layer.o_proj, self.o_out.as_mut_ptr(), t, nh * hd, h, "o_proj").with_context(|| format!("layer {li}"))?;
            unsafe {
                ck(
                    elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                        self.hidden.as_mut_ptr(), self.o_out.as_ptr(), layer.post_attn_norm.as_ptr(), self.norm2.as_mut_ptr(), t as i32, h as i32, eps,
                    ),
                    "attn residual + post_attn_norm",
                )?;
            }
            run_proj_pair_quant(self.norm2.as_ptr(), &layer.gate_proj, &layer.up_proj, self.gate.as_mut_ptr(), self.up.as_mut_ptr(), t, h, inter, "gate_proj", "up_proj")
                .with_context(|| format!("layer {li}"))?;
            unsafe { ck(elementwise::laiath_esimd_swiglu_bf16_out(self.gate.as_ptr(), self.up.as_ptr(), self.act.as_mut_ptr(), (t * inter) as i32), "swiglu")? };
            run_proj_quant(self.act.as_ptr(), &layer.down_proj, self.mlp_out.as_mut_ptr(), t, inter, h, "down_proj").with_context(|| format!("layer {li}"))?;
            unsafe {
                if li + 1 < nl {
                    ck(
                        elementwise::laiath_esimd_fused_add_rms_norm_f32_bf16out(
                            self.hidden.as_mut_ptr(), self.mlp_out.as_ptr(), w.layers[li + 1].input_norm.as_ptr(), self.norm1.as_mut_ptr(), t as i32, h as i32, eps,
                        ),
                        "mlp residual + next input_norm",
                    )?;
                } else {
                    ck(
                        elementwise::laiath_esimd_fused_add_rms_norm_f32(
                            self.hidden.as_mut_ptr(), self.mlp_out.as_ptr(), w.norm.as_ptr(), self.out_f32.as_mut_ptr(), t as i32, h as i32, eps,
                        ),
                        "mlp residual + output_norm",
                    )?;
                }
            }
            if li == 0 {
                if let Some(d) = diag.as_mut() {
                    d.block_first = self.host(&self.hidden, BLOCK * h, gpu)?;
                }
            }
        }
        if let Some(d) = diag.as_mut() {
            // Residual stream after the last layer, before output_norm: the same form as block_first and the
            // oracle's default comparison (dspark_draft_oracle.py `last` without --last-post-norm).
            d.block_last = self.host(&self.hidden, BLOCK * h, gpu)?;
        }
        self.last_diag = diag;
        self.markov(anchor, gpu)
    }

    /// Markov rnn head over `out_f32` rows 1..=7 (`hidden_i` is already `output_norm`'d).
    fn markov(&mut self, anchor: u32, gpu: &GpuDevice) -> Result<[u32; N_DRAFT]> {
        let w = unsafe { &*self.w };
        let ex = w.inkling.as_ref().unwrap();
        let h = w.hidden_size;
        let mw1 = w.markov_w1.as_ref().unwrap();
        let rows = self.refs.lm_rows;
        let mut state = vec![0f32; MARKOV_RANK];
        let mut jb = vec![0f32; JOINT_OUT];
        let mut bias = vec![0f32; JOINT_OUT];
        ex.joint_proj_b.copy_to_host(&mut bias).map_err(|e| anyhow!("joint_proj_b D2H: {e:?}"))?;
        let mut prev = anchor;
        let mut out = [0u32; N_DRAFT];
        for i in 1..BLOCK {
            h2d(self.idx.as_mut_ptr(), &[prev as i32])?;
            unsafe {
                ck(
                    dequant_q4_0::laiath_gather_rows_bf16(mw1.as_ptr(), self.idx.as_ptr(), self.concat.as_mut_ptr().add(MARKOV_RANK), 1, MARKOV_RANK as i32),
                    "markov_w1 gather",
                )?;
                let sb: Vec<u16> = state.iter().map(|&v| bf16_rne(v)).collect();
                h2d(self.concat.as_mut_ptr(), &sb)?;
                ck(
                    elementwise::laiath_f32_to_bf16(self.out_f32.as_ptr().add(i * h), self.concat.as_mut_ptr().add(2 * MARKOV_RANK), h as i32),
                    "hidden_i bf16",
                )?;
                ck(
                    elementwise_q4_0::laiath_esimd_matvec_bf16(ex.joint_proj_w.as_ptr(), self.concat.as_ptr(), self.joint.as_mut_ptr(), JOINT_OUT as i32, JOINT_IN as i32),
                    "joint_proj",
                )?;
            }
            gpu.sync();
            self.joint.copy_to_host(&mut jb).map_err(|e| anyhow!("joint D2H: {e:?}"))?;
            let r = MARKOV_RANK;
            let mut markov = vec![0u16; r];
            for j in 0..r {
                let gate = 1.0 / (1.0 + (-(jb[j] + bias[j])).exp());
                let cand = (jb[r + j] + bias[r + j]).tanh();
                state[j] = cand + gate * (state[j] - cand);
                markov[j] = bf16_rne((jb[2 * r + j] + bias[2 * r + j]).tanh());
            }
            h2d(self.markov_bf16.as_mut_ptr(), &markov)?;
            unsafe {
                ck(
                    elementwise_q4_0::laiath_esimd_matvec_bf16(ex.hidden_out_w.as_ptr(), self.markov_bf16.as_ptr(), self.hid_out.as_mut_ptr(), h as i32, MARKOV_RANK as i32),
                    "hidden_out",
                )?;
                ck(elementwise::laiath_esimd_add(self.hid_out.as_ptr(), ex.hidden_out_b.as_ptr(), self.hid_out.as_mut_ptr(), h as i32), "hidden_out bias")?;
                ck(elementwise::laiath_esimd_add(self.hid_out.as_ptr(), self.out_f32.as_ptr().add(i * h), self.x_f32.as_mut_ptr(), h as i32), "hidden + bias vector")?;
                if let Some((s, v)) = self.refs.lm_soa {
                    // Same function as the target lm_head (driver::lm_head_logits, g=1): bf16 input, m=2 padded.
                    let bf = self.lm_bf.as_mut_ptr();
                    ck(elementwise::laiath_f32_to_bf16(self.x_f32.as_ptr(), bf, h as i32), "lm_head input to bf16")?;
                    ck(elementwise::laiath_f32_to_bf16(self.x_f32.as_ptr(), bf.add(h), h as i32), "lm_head input to bf16 (pad)")?;
                    ck(
                        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_m(s, v, bf, self.logits.as_mut_ptr(), rows as i32, h as i32, 2),
                        "lm_head soa bf16in_m",
                    )?;
                } else {
                    ck(
                        crate::model::utils::quant_matvec(
                            self.refs.lm_dtype, self.refs.lm_head, &None, self.x_f32.as_ptr(), self.logits.as_mut_ptr(), rows as i32, h as i32,
                        ),
                        "lm_head",
                    )?;
                }
                ck(elementwise::laiath_esimd_logit_softcap(self.logits.as_mut_ptr(), self.refs.softcap, rows as i32), "softcap")?;
                ck(elementwise_q4_0::laiath_argmax_f32_m(self.logits.as_ptr(), rows as i32, 0, 0, self.tok.as_mut_ptr(), 1), "argmax")?;
            }
            gpu.sync();
            let mut t = [0i32; 1];
            self.tok.copy_to_host(&mut t).map_err(|e| anyhow!("argmax D2H: {e:?}"))?;
            prev = t[0] as u32;
            out[i - 1] = prev;
        }
        Ok(out)
    }

    /// Diagnostic one-shot (`LAIATH_INKLING2_TAP_DUMP`): read `taps.npy` / `logits_argmax.npy` written by the
    /// target prefill in `dir`, run one draft call (anchor = argmax of the last prompt row) and write
    /// `fuse_alpha.npy` [4,4], `noise_in.npy`, `block_first.npy`, `block_last.npy` [8,2304], `draft_argmax.npy` [7].
    pub fn dump_diag(&mut self, dir: &std::path::Path, gpu: &GpuDevice) -> Result<()> {
        let taps_h = read_npy_f32(&dir.join("taps.npy"))?;
        let argmax = read_npy_f32(&dir.join("logits_argmax.npy"))?;
        let n = taps_h.len() / (N_TAPS * TAP_H);
        ensure!(n > 0 && !argmax.is_empty(), "dspark_inkling dump: empty taps/argmax in {dir:?}");
        let taps = Inkling2Taps::alloc(gpu, n)?;
        taps.buf.copy_from_host(&taps_h).map_err(|e| anyhow!("taps H2D: {e:?}"))?;
        let anchor = *argmax.last().unwrap() as u32;
        let was = self.capture;
        self.capture = true;
        self.reset();
        let r = self.draft(&taps, anchor, gpu);
        self.capture = was;
        let ids = r?;
        let d = self.last_diag.take().ok_or_else(|| anyhow!("dspark_inkling dump: no diag captured"))?;
        let save = crate::model::utils::save_npy;
        let flat: Vec<f32> = self.alpha.iter().flatten().cloned().collect();
        save(&dir.join("fuse_alpha.npy"), &flat, &[4, 4]);
        save(&dir.join("noise_in.npy"), &d.noise_in, &[BLOCK, TAP_H]);
        save(&dir.join("block_first.npy"), &d.block_first, &[BLOCK, TAP_H]);
        save(&dir.join("block_last.npy"), &d.block_last, &[BLOCK, TAP_H]);
        let ids_f: Vec<f32> = ids.iter().map(|&v| v as f32).collect();
        save(&dir.join("draft_argmax.npy"), &ids_f, &[N_DRAFT]);
        self.reset();
        Ok(())
    }
}

fn read_npy_f32(p: &std::path::Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).map_err(|e| anyhow!("read {p:?}: {e}"))?;
    ensure!(b.len() >= 10 && &b[..6] == b"\x93NUMPY", "{p:?}: not an npy file");
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    Ok(b[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
