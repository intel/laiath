// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Multi-card (TP2) FA-layer glue: copies of the qwen4moe indexer + sparse FA decode / prefill functions of
//! laiath-engine-base at c909df022 (and the private helpers they call), calling the TP2 kernel entries of
//! `laiath_multicard_kernels::qwen4moe_mc`, the F4b / F4c leaves of engine-base and the engine-base shared FA flags
//! through `layer_dispatch` (plan 18.16 - 18.18). Every copied item carries the origin file and line.

use anyhow::{bail, Result};
use laiath_engine_base::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use laiath_engine_base::model::bf16_act;
use laiath_engine_base::model::config::ModelArch;
use laiath_engine_base::model::forward::qwen::layer_dispatch::{self, fa_apply_gate_and_out, fa_forward_kv_only};
use laiath_engine_base::model::forward::qwen4moe_attn::{Qwen4MoeAttnPrefillScratch, Qwen4MoeAttnScratch};
use laiath_engine_base::model::scratch::ScratchBuffers;
use laiath_engine_base::model::session_cache::GpuSessionCache;
use laiath_engine_base::model::weights::{FaWeights, KQuantSoa, LayerWeights, ModelWeights};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceView, GpuDevice};
use laiath_kernels::qwen4exp_indexer as k6;
use laiath_kernels::qwen4moe as kd1;
use laiath_multicard_kernels::qwen4moe_mc as q4m_k;

// copied from laiath-engine-base/src/model/utils.rs:1083 at c909df022
/// K-quant SOA kind of a projection (`KQuantSoa` variant), the input of [`fa_kv_decode_pair`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KqKind { Q4K, Q5K, Q6K, Q8_0 }

// copied from laiath-engine-base/src/model/utils.rs:1087 at c909df022
#[inline]
fn kq_kind(kq: &Option<KQuantSoa>) -> Option<KqKind> {
    match kq {
        Some(KQuantSoa::Q4K { .. }) => Some(KqKind::Q4K),
        Some(KQuantSoa::Q5K { .. }) => Some(KqKind::Q5K),
        Some(KQuantSoa::Q6K { .. }) => Some(KqKind::Q6K),
        Some(KQuantSoa::Q8_0 { .. }) => Some(KqKind::Q8_0),
        None => None,
    }
}

// copied from laiath-engine-base/src/model/utils.rs:1101 at c909df022
/// A (K, V) dtype pair served by a fused 1-row `_kv` decode kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvPair { Q8_0Q8_0, Q4KQ4K, Q4KQ6K }

// copied from laiath-engine-base/src/model/utils.rs:1118 at c909df022
/// The fused 1-row K/V pair the seq=1 decode takes, or None when decode runs the two 1-row SOA launches. Pure (no
/// env read: the caller reads `LAIATH_FA_KV_FUSED` into `fused_enabled`). Q8_0 needs the legacy
/// `attn_k_soa`/`attn_v_soa`.
#[allow(clippy::too_many_arguments)]
fn fa_kv_decode_pair(
    fused_enabled: bool, use_bf16in: bool,
    k_dtype: u32, v_dtype: u32,
    k_legacy_soa: bool, v_legacy_soa: bool,
    k_kq: Option<KqKind>, v_kq: Option<KqKind>,
    k_dim: usize, v_dim: usize,
) -> Option<KvPair> {
    const GGML_Q8_0: u32 = 8;
    if !fused_enabled || !use_bf16in || k_dim != v_dim { return None; }
    if k_dtype == GGML_Q8_0 && v_dtype == GGML_Q8_0 && k_legacy_soa && v_legacy_soa {
        return Some(KvPair::Q8_0Q8_0);
    }
    match (k_kq, v_kq) {
        (Some(KqKind::Q4K), Some(KqKind::Q4K)) => Some(KvPair::Q4KQ4K),
        (Some(KqKind::Q4K), Some(KqKind::Q6K)) => Some(KvPair::Q4KQ6K),
        _ => None,
    }
}

// copied from laiath-engine-base/src/model/utils.rs:775 at c909df022
/// Whether the projection can consume a bf16 input directly.
#[inline]
fn has_bf16_matvec_input(
    dtype: u32,
    soa: &Option<(DeviceView<u8>, DeviceView<u8>)>,
    kq_soa: &Option<KQuantSoa>,
) -> bool {
    // Legacy Q4_0 path: 2-view tuple.
    if dtype == 2 && soa.is_some() {
        return true;
    }
    // KQuantSoa path: kernel hook + matching enum variant populated.
    if kq_soa.is_some() && laiath_engine_base::model::kernels::lookup_quant(dtype).matvec_bf16in_f32out.is_some() {
        return true;
    }
    false
}

// copied from laiath-engine-base/src/model/utils.rs:219 at c909df022
/// IQ4_XS (dtype 23) oneDNN arm threshold.
const IQ4_XS_ARM_MIN_M: i32 = 16;
// copied from laiath-engine-base/src/model/utils.rs:222 at c909df022
/// Arm threshold of dtypes 20 / 21.
const IQ_ARM_DEFAULT_MIN_M: i32 = 64;

// copied from laiath-engine-base/src/model/utils.rs:227 at c909df022
/// True when the IQ dtype (20 / 21 / 23) at batch `m` takes the oneDNN bf16 GEMM arm.
#[inline]
fn iq_arm_route(dtype: u32, m: i32) -> bool {
    match dtype {
        23 => m >= IQ4_XS_ARM_MIN_M,
        20 | 21 => m >= IQ_ARM_DEFAULT_MIN_M,
        _ => false,
    }
}

// copied from laiath-engine-base/src/model/utils.rs:254 at c909df022
/// Grain passed by the sites of `arch`: the F4c grain constant for qwen4exp, 0 otherwise.
#[inline]
fn iq_grain_for(arch: ModelArch) -> i32 {
    if arch == ModelArch::Qwen4Exp { layer_dispatch::IQ_GEMM_GRAIN } else { 0 }
}

// copied from laiath-engine-base/src/model/utils.rs:269 at c909df022
/// True when the IQ arm is taken: with `grain > 0` every IQ dtype (20 / 21 / 23) at m > 1, otherwise the
/// `iq_arm_route` threshold.
#[inline]
fn iq_arm_take(dtype: u32, m: i32, grain: i32) -> bool {
    if grain > 0 { matches!(dtype, 20 | 21 | 23) && m > 1 } else { iq_arm_route(dtype, m) }
}

// copied from laiath-engine-base/src/model/layers/gdn.rs:212 at c909df022
#[inline]
fn iq_gemm_route_arch(arch: ModelArch, dtype: u32, m: usize) -> bool {
    arch == ModelArch::Qwen4Exp && iq_arm_take(dtype, m as i32, iq_grain_for(arch))
}

// copied from laiath-engine-base/src/model/layers/gdn.rs:227 at c909df022
#[inline]
fn iq_gemm_route(weights: &ModelWeights, dtype: u32, m: usize) -> bool {
    iq_gemm_route_arch(weights.config.arch_tag(), dtype, m)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:24 at c909df022
/// Indexer q width (4 heads x 128) and index-key width.
const IDX_Q_DIM: usize = 512;
const IDX_K_DIM: usize = 128;
/// BF16 GGUF dtype id (`quant_matvec(30, ..)`, K4).
const DTYPE_BF16: u32 = 30;
/// K6 caller constants: rotated dims, eps, kv row stride (`n_kv * head_dim` = 2 * 256).
const IDX_N_ROT: i32 = 64;
const IDX_EPS: f32 = 1e-6;
const KV_STRIDE: i32 = 512;
/// Per-card TP2 kv row stride (KD3, multi-card: 1 kv head x 256 per card).
const KV_STRIDE_TP2: i32 = 256;

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:103 at c909df022
/// Sub-batch scratch budget of the prefill indexer (64 MiB, as the Flash Next default).
const IDX_SCRATCH_BUDGET_BYTES: usize = 64 << 20;

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:36 at c909df022
/// KV pool row stride of the decode / prefill FA path for `n_kv` heads of `head_dim`: [`KV_STRIDE`] (single card,
/// 2 x 256) or [`KV_STRIDE_TP2`] (one kv head per card); `None` for any other geometry.
fn kv_row_stride(n_kv: usize, head_dim: usize) -> Option<i32> {
    match n_kv * head_dim {
        s if s == KV_STRIDE as usize => Some(KV_STRIDE),
        s if s == KV_STRIDE_TP2 as usize => Some(KV_STRIDE_TP2),
        _ => None,
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:47 at c909df022
/// Row stride used to count pool rows of a backing with row stride `backing_stride`: [`KV_STRIDE_TP2`] for a TP2
/// rank's backing, [`KV_STRIDE`] for every other backing.
fn pool_row_stride(backing_stride: usize) -> usize {
    if backing_stride == KV_STRIDE_TP2 as usize { KV_STRIDE_TP2 as usize } else { KV_STRIDE as usize }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:88 at c909df022
/// Allocation of the m-row prefill scratch (the origin `alloc` is private to engine-base).
fn alloc_prefill_scratch(
    gpu: &GpuDevice, base: &Qwen4MoeAttnScratch, m_cap: usize, sub_rows: usize,
) -> Result<Qwen4MoeAttnPrefillScratch> {
    let (pa, pm) = k6::sparse_fa_scratch_floats(sub_rows, base.kv.n_q_heads, base.kv.top_k / KPOOL);
    Ok(Qwen4MoeAttnPrefillScratch {
        q: gpu.alloc::<f32>(m_cap * IDX_Q_DIM)?,
        k_raw: gpu.alloc::<f32>(m_cap * IDX_K_DIM)?,
        scores: gpu.alloc::<f32>(sub_rows * base.ld_s)?,
        sel: gpu.alloc::<i32>(sub_rows * base.ld_sel)?,
        part_acc: gpu.alloc::<f32>(pa)?,
        part_ml: gpu.alloc::<f32>(pm)?,
        // This copy runs the legacy split-K `sparse_fa_m` path: the origin's legacy layout (1-element mask).
        mask: gpu.alloc::<u32>(1)?,
        ld_mask: kd1::fa_prefill_mask_words(base.max_ctx),
        m_cap,
        sub_rows,
        legacy: true,
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:135 at c909df022
fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe {op} failed rc={rc}");
    }
    Ok(())
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:142 at c909df022
/// `LAIATH_QWEN4MOE_FA_GLUE_FUSED` (read once): `0` keeps the five-launch decode glue (split, rope Q, rope K,
/// K write, V write) instead of `laiath_qwen4moe_fa_decode_glue` (no-idx mode; the idx key write is inside the
/// indexer decode entry on both paths).
fn fa_glue_fused_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_QWEN4MOE_FA_GLUE_FUSED").map_or(true, |v| v != "0"))
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:150 at c909df022
/// Whether `fa_forward_kv_only_qwen` would take, at seq 1, exactly the arm `fa_glue_decode` reproduces:
/// no separate attn_gate, no Hadamard rotation, bf16-in Q+gate projection, the fused Q8_0/Q8_0 K/V
/// projection, head_dim 256, n_rot 64, n_kv * head_dim = 512.
fn fa_glue_eligible(fa: &FaWeights, weights: &ModelWeights, buf: &ScratchBuffers) -> bool {
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return false;
    }
    let (n_kv, head_dim) = (weights.n_kv_heads, weights.head_dim);
    if (head_dim, weights.config.rope.fa.dim_count as usize) != kd1::FA_DECODE_GLUE_SHAPE
        || kv_row_stride(n_kv, head_dim).is_none()
    {
        return false;
    }
    let use_bf16in = buf.scratch_bf16.is_some()
        && has_bf16_matvec_input(fa.attn_q_dtype, &fa.attn_q_soa, &fa.attn_q_kq_soa)
        && has_bf16_matvec_input(fa.attn_k_dtype, &fa.attn_k_soa, &fa.attn_k_kq_soa)
        && has_bf16_matvec_input(fa.attn_v_dtype, &fa.attn_v_soa, &fa.attn_v_kq_soa);
    let kv_fused_enabled = std::env::var("LAIATH_FA_KV_FUSED").ok().as_deref() != Some("0");
    let kv_dim = n_kv * head_dim;
    fa_kv_decode_pair(
        kv_fused_enabled, use_bf16in, fa.attn_k_dtype, fa.attn_v_dtype,
        fa.attn_k_soa.is_some(), fa.attn_v_soa.is_some(),
        kq_kind(&fa.attn_k_kq_soa), kq_kind(&fa.attn_v_kq_soa), kv_dim, kv_dim)
        == Some(KvPair::Q8_0Q8_0)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:177 at c909df022
/// Fused decode glue of one FA layer (caller checked [`fa_glue_eligible`]).
/// Issues the Q+gate and fused K/V projections of `fa_forward_kv_only_qwen` (seq 1), then
/// `laiath_qwen4moe_fa_decode_glue` in its no-idx mode (split, norm/RoPE Q and K, bf16 K/V row(pos)).
/// Leaves `fa_q`, `fa_gate`, `fa_k`, `fa_v` and the K/V pools as the unfused path (projection + norm/RoPE +
/// two K/V writes) does; the indexer group stays with the indexer decode entry.
#[allow(clippy::too_many_arguments)]
fn fa_glue_decode(
    fa: &FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    k_mut: *mut u16,
    v_mut: *mut u16,
    bt: *const i32,
    n_blocks: i32,
    page_i: i32,
    pos_i: i32,
) -> Result<()> {
    layer_dispatch::reset_fa_bf16_flags();
    let hidden = weights.hidden_size;
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let qg_dim = n_heads * head_dim * 2;
    let kv_dim = n_kv * head_dim;
    let bf16_ptr = buf.scratch_bf16.as_ref().expect("fa_glue_eligible: scratch_bf16").as_ptr();

    // Q+gate projection (bf16 in), as fa_forward_kv_only_qwen at seq 1.
    let rc = unsafe {
        layer_dispatch::quant_matvec_bf16in(
            fa.attn_q_dtype, fa.attn_q.as_ptr(), &fa.attn_q_soa, &fa.attn_q_kq_soa,
            bf16_ptr, buf.fa_q_gate.as_mut_ptr(), qg_dim as i32, hidden as i32)
    };
    check_rc("FA glue Q+gate projection", rc)?;
    // Fused Q8_0 K/V projection.
    let (Some((k_scales, k_values)), Some((v_scales, v_values))) = (fa.attn_k_soa.as_ref(), fa.attn_v_soa.as_ref())
    else {
        bail!("qwen4moe FA glue: Q8_0 K/V SOA missing");
    };
    let rc = unsafe {
        laiath_kernels::dequant::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv(
            k_scales.as_ptr(), k_values.as_ptr(), v_scales.as_ptr(), v_values.as_ptr(),
            bf16_ptr, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(), kv_dim as i32, hidden as i32)
    };
    check_rc("FA glue K/V projection", rc)?;

    let rope_fa = weights.config.rope.fa;
    let rc = unsafe {
        kd1::laiath_qwen4moe_fa_decode_glue(
            buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
            buf.fa_k.as_mut_ptr(), buf.fa_v.as_ptr(),
            fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            k_mut, v_mut, bt, 0, n_blocks, page_i, pos_i, std::ptr::null(), std::ptr::null_mut(),
            n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32, rope_fa.theta_base, 1e-6)
    };
    check_rc("fa_decode_glue", rc)?;
    Ok(())
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:235 at c909df022
/// The paged KV pools of one FA layer: raw device pointers into the shared backing plus the block table.
#[derive(Clone, Copy)]
pub(crate) struct KvSlot<'a> {
    pub k_mut: *mut u16,
    pub v_mut: *mut u16,
    pub k_ro: *const u16,
    pub v_ro: *const u16,
    pub idx_mut: *mut u16,
    pub idx_ro: *const u16,
    pub block_table: *const i32,
    pub page: usize,
    /// Rows of the K and V pools (`min(len) / kv_stride`), the `pool_rows` bound of the indexer decode entry.
    pub pool_rows: i32,
    _slot: std::marker::PhantomData<&'a ()>,
}

impl<'a> KvSlot<'a> {
    /// Explicit constructor for a caller that owns its own pools and block table.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        k_mut: *mut u16, v_mut: *mut u16, k_ro: *const u16, v_ro: *const u16,
        idx_mut: *mut u16, idx_ro: *const u16, block_table: *const i32, page: usize, pool_rows: i32,
    ) -> Self {
        Self { k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro, block_table, page, pool_rows, _slot: std::marker::PhantomData }
    }

    /// The slot of `layer_idx` as the decode / prefill read it from `gc`.
    fn from_gc(layer_idx: usize, gc: &'a GpuSessionCache) -> Result<Self> {
        if gc.page_size == 0 {
            bail!("qwen4moe layer {layer_idx}: paged KV required (page_size == 0), no dense fallback");
        }
        let fa_idx = gc.sub_idx(layer_idx);
        let Some(backing) = gc.fa_backing.as_ref() else {
            bail!("qwen4moe layer {layer_idx}: no shared KV backing");
        };
        if backing.idx.is_empty() {
            bail!("qwen4moe layer {layer_idx}: KV backing has no index pool");
        }
        let Some(bts) = gc.fa_block_tables_dev.as_ref() else {
            bail!("qwen4moe layer {layer_idx}: fa_block_tables_dev not set");
        };
        Ok(Self::new(
            backing.k_mut_ptr(fa_idx), backing.v_mut_ptr(fa_idx), backing.k_ptr(fa_idx), backing.v_ptr(fa_idx),
            backing.idx_mut_ptr(fa_idx), backing.idx_ptr(fa_idx), bts[fa_idx].as_ptr(), gc.page_size,
            // KD3: a TP2 rank's backing has row stride 256; every other backing keeps KV_STRIDE (as before).
            (backing.k[fa_idx].len().min(backing.v[fa_idx].len()) / pool_row_stride(backing.kv_stride)) as i32))
    }
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:285 at c909df022
/// One FA-layer step at position `pos`. Input: `buf.scratch` = normed (hc-down) hidden, `buf.positions` set.
/// Output: `buf.attn_out` (f32; the bf16 mirror is the caller's, as in the Flash Next decode).
pub fn mc_fa_indexer_decode(
    weights: &ModelWeights,
    layer_idx: usize,
    pos: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
) -> Result<bool> {
    let layer = &weights.layers[layer_idx];
    let slot = KvSlot::from_gc(layer_idx, gc)?;
    fa_indexer_decode_with(weights, layer, layer_idx, slot, pos, max_ctx, kv, buf, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:302 at c909df022
/// [`mc_fa_indexer_decode`] on an explicit layer and KV slot (`layer_idx` only labels errors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_decode_with(
    weights: &ModelWeights,
    layer: &LayerWeights,
    layer_idx: usize,
    slot: KvSlot<'_>,
    pos: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
) -> Result<bool> {
    let Some(fa) = layer.fa.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: FA layer without FaWeights");
    };
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: no qwen4moe layer weights");
    };
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe layer {layer_idx}: missing indexer weights on an FA layer");
    };
    let page = slot.page;
    if page == 0 {
        bail!("qwen4moe layer {layer_idx}: paged KV required (page_size == 0), no dense fallback");
    }
    if page % KPOOL != 0 {
        bail!("qwen4moe layer {layer_idx}: page_size {page} is not a multiple of {KPOOL}");
    }
    if pos >= max_ctx {
        bail!("qwen4moe layer {layer_idx}: pos {pos} >= max_ctx {max_ctx}");
    }
    let n_kv = weights.config.n_kv_heads;
    let head_dim = weights.config.head_dim;
    let Some(kv_stride) = kv_row_stride(n_kv, head_dim) else {
        bail!("qwen4moe layer {layer_idx}: n_kv {n_kv} x head_dim {head_dim} is not a kv stride {KV_STRIDE} / {KV_STRIDE_TP2}");
    };
    let KvSlot { k_mut, v_mut, k_ro, v_ro, idx_mut, pool_rows, block_table: bt, .. } = slot;

    let hidden = weights.hidden_size;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let pos_i = pos as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (1) the q/k/v projections and K4 read f32 `scratch`; bf16 shadow is canonical when present.
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, hidden);

    if fa_glue_fused_on() && fa_glue_eligible(fa, weights, buf) {
        // (2)-(3) fused: the same projections, then split + norm/RoPE Q,K + bf16 K/V row(pos) in ONE launch
        // (no-idx mode). Same bytes as the path below.
        fa_glue_decode(fa, weights, buf, k_mut, v_mut, bt, n_blocks, page_i, pos_i)?;
    } else {
        // (2) q/k/v + norm + RoPE.
        fa_forward_kv_only(fa, weights, buf, 1, gpu)?;

        // (3) K/V into the paged bf16 pool (per-layer pool pre-offset, fa_rank 0).
        let rc = unsafe {
            elementwise::laiath_kv_write_pos_bf16_paged(k_mut, bt, 0, n_blocks, page_i, pos_i, kv_stride, buf.fa_k.as_ptr())
        };
        check_rc("K write", rc)?;
        let rc = unsafe {
            elementwise::laiath_kv_write_pos_bf16_paged(v_mut, bt, 0, n_blocks, page_i, pos_i, kv_stride, buf.fa_v.as_ptr())
        };
        check_rc("V write", rc)?;
    }

    // A model shape or max_ctx the fused decode kernel cannot serve fails here, at scratch-ensure time (before
    // the first decoded token of a context this size), naming the layer and the op, never as rc -4 mid-generation.
    // (A few integer compares; checked on every call because the prefill twin may have ensured the scratch.)
    if let Some(why) = q4m_k::idx_attn_decode_tp2_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim,
                                                              kv.top_k / KPOOL) {
        bail!("qwen4moe layer {layer_idx}: idx_attn_decode cannot serve max_ctx {max_ctx}: {why}");
    }
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let s = buf.qwen4moe_attn.as_ref().expect("qwen4moe_attn ensured");

    // (4)-(5) indexer q/k bf16 matvecs, kwrite_pool, q_prep, score, select and sparse FA (GQA 8) + combine in
    // one call of four launches, reading the weight / KV / index pools in place.
    // The scratch holds the scores of max_ctx / 4 groups and pos < max_ctx.
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let rc = unsafe {
        q4m_k::laiath_mc_qwen4moe_idx_attn_decode_tp2(
            buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16, iq_norm.as_ptr(),
            ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, buf.fa_q.as_ptr(), k_ro, v_ro, kv_stride, pool_rows,
            pos_i, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32, IDX_N_ROT, freq_base, IDX_EPS, scale,
            buf.fa_out.as_mut_ptr(), s.ia_scratch.as_mut_ptr(), s.ia_ctr.as_mut_ptr())
    };
    if rc != 0 {
        bail!("qwen4moe layer {layer_idx}: idx_attn_decode failed rc={rc} (pos {pos}, page {page}, n_kv {n_kv})");
    }

    // (6) log once the pooled-group count exceeds top_k / KPOOL.
    qwen4moe_kv::note_query(pos + 1, kv.top_k);

    // (7) gate + output projection; always propagate the f32 attn_out.
    fa_apply_gate_and_out(fa, weights, buf, 1, gpu, true)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:404 at c909df022
/// Batched twin of [`mc_fa_indexer_decode`] for `m` prompt rows at `[pos_start, pos_start + m)`.
/// Input: `buf.scratch` = normed hidden `[m, hidden]`, `buf.positions` set for the m rows. Output as the decode.
/// Raw K/V and the indexer q/k are produced for all m rows; the index write, q_prep, score, select and sparse FA
/// then run in sub-batches of `idx_prefill_rows` rows in position order, so each row sees what decode sees.
#[allow(clippy::too_many_arguments)]
pub fn mc_fa_indexer_prefill(
    weights: &ModelWeights,
    layer_idx: usize,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
) -> Result<bool> {
    if m == 0 {
        bail!("qwen4moe layer {layer_idx}: indexer prefill with m == 0");
    }
    let layer = &weights.layers[layer_idx];
    let slot = KvSlot::from_gc(layer_idx, gc)?;
    fa_indexer_prefill_with(weights, layer, layer_idx, slot, pos_start, m, max_ctx, kv, buf, gpu)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:428 at c909df022
/// [`mc_fa_indexer_prefill`] on an explicit layer and KV slot (`layer_idx` only labels errors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_prefill_with(
    weights: &ModelWeights,
    layer: &LayerWeights,
    layer_idx: usize,
    slot: KvSlot<'_>,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
) -> Result<bool> {
    if m == 0 {
        bail!("qwen4moe layer {layer_idx}: indexer prefill with m == 0");
    }
    let Some(fa) = layer.fa.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: FA layer without FaWeights");
    };
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: no qwen4moe layer weights");
    };
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe layer {layer_idx}: missing indexer weights on an FA layer");
    };
    let page = slot.page;
    if page == 0 {
        bail!("qwen4moe layer {layer_idx}: paged KV required (page_size == 0), no dense fallback");
    }
    if page % KPOOL != 0 {
        bail!("qwen4moe layer {layer_idx}: page_size {page} is not a multiple of {KPOOL}");
    }
    if pos_start + m > max_ctx {
        bail!("qwen4moe layer {layer_idx}: rows [{pos_start}, {}) exceed max_ctx {max_ctx}", pos_start + m);
    }
    let n_kv = weights.config.n_kv_heads;
    let head_dim = weights.config.head_dim;
    let Some(kv_stride) = kv_row_stride(n_kv, head_dim) else {
        bail!("qwen4moe layer {layer_idx}: n_kv {n_kv} x head_dim {head_dim} is not a kv stride {KV_STRIDE} / {KV_STRIDE_TP2}");
    };
    let KvSlot { k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro, block_table: bt, .. } = slot;

    let hidden = weights.hidden_size;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;
    // Per-row f32 strides of fa_q / fa_out as fa_forward_kv_only lays them out: [m, n_heads, head_dim].
    let q_row = kv.n_q_heads * head_dim;
    let out_row = q_row;

    // (1) bf16 shadow is canonical when present; the projections read f32 `scratch`.
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, m * hidden);

    // (2) q/k/v + norm + RoPE for m rows; the sparse FA kernel reads f32 q.
    if !fa_qkv_q8_mrow(fa, weights, buf, m)? {
        fa_forward_kv_only(fa, weights, buf, m, gpu)?;
    }
    if layer_dispatch::fa_q_bf16() {
        bail!("qwen4moe layer {layer_idx}: fa_forward_kv_only produced bf16 fa_q (m={m}); sparse FA needs f32 q");
    }

    // (3) raw K/V of the m rows into the paged bf16 pool.
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            k_mut, bt, 0, n_blocks, page_i, pos_start as i32, kv_stride, m as i32, buf.fa_k.as_ptr())
    };
    check_rc("K write m", rc)?;
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            v_mut, bt, 0, n_blocks, page_i, pos_start as i32, kv_stride, m as i32, buf.fa_v.as_ptr())
    };
    check_rc("V write m", rc)?;

    // Scratch: base as the decode, then the m-row `pf` (realloc only on a larger m / sub-batch).
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    let sub_rows = kv.idx_prefill_rows(max_ctx, IDX_SCRATCH_BUDGET_BYTES).min(m);
    if !base.pf.as_ref().is_some_and(|p| p.m_cap >= m && p.sub_rows >= sub_rows) {
        let m_cap = base.pf.as_ref().map_or(m, |p| p.m_cap.max(m));
        let sub = base.pf.as_ref().map_or(sub_rows, |p| p.sub_rows.max(sub_rows));
        base.pf = None;
        base.pf = Some(alloc_prefill_scratch(gpu, base, m_cap, sub)?);
    }
    let (ld_s, ld_sel) = (base.ld_s, base.ld_sel);
    let s = base.pf.as_ref().expect("pf ensured");

    // (4) K4: indexer q [m, 512] and k [m, 128] (BF16 weights) from the same input as decode.
    let rc = unsafe {
        layer_dispatch::quant_matvec_batched_g(
            DTYPE_BF16, iq_w.as_ptr(), &None, buf.scratch.as_ptr(), s.q.as_mut_ptr(),
            m as i32, IDX_Q_DIM as i32, hidden as i32, layer_dispatch::IQ_GEMM_GRAIN)
    };
    check_rc("indexer q matvec m", rc)?;
    let rc = unsafe {
        layer_dispatch::quant_matvec_batched_g(
            DTYPE_BF16, ik_w.as_ptr(), &None, buf.scratch.as_ptr(), s.k_raw.as_mut_ptr(),
            m as i32, IDX_K_DIM as i32, hidden as i32, layer_dispatch::IQ_GEMM_GRAIN)
    };
    check_rc("indexer k matvec m", rc)?;

    // (5) K6 per sub-batch, in position order; E3 sparse FA at GQA 8.
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut r0 = 0usize;
    while r0 < m {
        let mi = sub_rows.min(m - r0);
        let (mi_i, p0) = (mi as i32, (pos_start + r0) as i32);
        let k_raw = unsafe { s.k_raw.as_ptr().add(r0 * IDX_K_DIM) };
        let q = unsafe { s.q.as_mut_ptr().add(r0 * IDX_Q_DIM) };
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_kwrite_pool_m(
                idx_mut, bt, 0, n_blocks, page_i, p0, mi_i, k_raw, ik_norm.as_ptr(), IDX_N_ROT, freq_base, IDX_EPS)
        };
        check_rc("idx_kwrite_pool_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_q_prep_m(q, iq_norm.as_ptr(), p0, mi_i, IDX_N_ROT, freq_base, IDX_EPS)
        };
        check_rc("idx_q_prep_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_score_m(
                q as *const f32, idx_ro, bt, 0, n_blocks, page_i, p0, mi_i, s.scores.as_mut_ptr(), ld_s as i32)
        };
        check_rc("idx_score_m", rc)?;
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_select_m(
                s.scores.as_ptr(), ld_s as i32, p0, mi_i, top_g, s.sel.as_mut_ptr(), ld_sel as i32)
        };
        check_rc("idx_select_m", rc)?;
        let fa_q = unsafe { buf.fa_q.as_ptr().add(r0 * q_row) };
        let fa_out = unsafe { buf.fa_out.as_mut_ptr().add(r0 * out_row) };
        let rc = unsafe {
            kd1::laiath_qwen4moe_sparse_fa_m(
                fa_q, k_ro, v_ro, bt, 0, n_blocks, page_i, kv_stride,
                s.sel.as_ptr(), ld_sel as i32, p0, mi_i, top_g, kv.n_q_heads as i32, n_kv as i32, scale,
                fa_out, s.part_acc.as_mut_ptr(), s.part_ml.as_mut_ptr())
        };
        check_rc("sparse_fa_m", rc)?;
        r0 += mi;
    }

    // (6) log per row in order.
    for p in pos_start..pos_start + m {
        qwen4moe_kv::note_query(p + 1, kv.top_k);
    }

    // (7) gate + output projection for m rows; always propagate the f32 attn_out.
    fa_apply_gate_and_out(fa, weights, buf, m, gpu, true)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:1080 at c909df022
/// `LAIATH_Q4M_VERIFY_Q8_MROW` (read once, default on): `0` keeps the per-row Q+gate / K / V projection
/// loop of `fa_forward_kv_only` (3 x m M=1 Q8_0 launches) in the m-row verify instead of the one-launch
/// `laiath_qwen4moe_q8_0_mrow` (same per-row f32 results bit for bit).
fn q8_mrow_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let env_on = |k: &str| std::env::var(k).ok().as_deref() != Some("0");
        // The per-row loop is reached only while the SOA aosparity arm is enabled (utils.rs
        // quant_matvec_batched_soa_kq_no_onednn); with it disabled the reference path differs.
        env_on("LAIATH_Q4M_VERIFY_Q8_MROW") && env_on("LAIATH_PREFILL_SOA_KQ") && env_on("LAIATH_PREFILL_SOA_KQ_Q8_0")
    })
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:1095 at c909df022
/// m-row (2..=5) Q+gate / K / V projections of the FA layer in ONE `laiath_qwen4moe_q8_0_mrow` launch, then
/// the Q/gate split and the Q / K RMSNorm+RoPE exactly as `fa_forward_kv_only_qwen` runs them at
/// `1 < seq <= 64` (attention_qwen.rs: `fa_proj_batched` x 3 -> `laiath_interleaved_split` ->
/// `laiath_rms_norm_rope_neox_per_head_mrope` Q, K). Taken only where that path runs the per-row M=1 Q8_0
/// SOA aosparity loop for all three projections: no attn_gate, no Hadamard, Q8_0 SOA weights, arch with
/// grain 0 (not qwen4exp: no IQ / grain arm), m <= 64 (no oneDNN arm), knob on. Returns `Ok(false)` (nothing
/// launched) when not eligible or when the kernel refuses its arguments (-4); the caller then runs
/// `fa_forward_kv_only`.
fn fa_qkv_q8_mrow(fa: &FaWeights, weights: &ModelWeights, buf: &mut ScratchBuffers, m: usize) -> Result<bool> {
    if !fa_qkv_q8_mrow_proj(fa, weights, buf, m)? {
        return Ok(false);
    }
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let rc = unsafe {
        elementwise::laiath_interleaved_split(
            buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(), (m * n_heads) as i32,
            head_dim as i32)
    };
    check_rc("q8 mrow fa q/gate split", rc)?;
    let rope_fa = weights.config.rope.fa;
    let (n_rot, theta_base) = (rope_fa.dim_count as i32, rope_fa.theta_base);
    let rc = unsafe {
        elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            buf.fa_q.as_mut_ptr(), m as i32, n_heads as i32, head_dim as i32, n_rot, theta_base, 1e-6)
    };
    check_rc("q8 mrow fa q rms+rope", rc)?;
    let rc = unsafe {
        elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
            buf.fa_k.as_mut_ptr(), m as i32, n_kv as i32, head_dim as i32, n_rot, theta_base, 1e-6)
    };
    check_rc("q8 mrow fa k rms+rope", rc)?;
    Ok(true)
}

// copied from laiath-engine-base/src/model/forward/qwen4moe_attn.rs:1139 at c909df022
/// The projection step of [`fa_qkv_q8_mrow`]: eligibility and the one `laiath_qwen4moe_q8_0_mrow` launch
/// (Q+gate into `fa_q_gate`, K into `fa_k`, V into `fa_v`, f32). `Ok(false)` = nothing launched.
fn fa_qkv_q8_mrow_proj(fa: &FaWeights, weights: &ModelWeights, buf: &mut ScratchBuffers, m: usize) -> Result<bool> {
    use laiath_kernels::qwen4moe_q8_mrow::{laiath_qwen4moe_q8_0_mrow, Q8MrowMat, Q8_MROW_M_MAX, Q8_MROW_NCOLS};

    if !(2..=Q8_MROW_M_MAX).contains(&m) || !q8_mrow_on() {
        return Ok(false);
    }
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return Ok(false);
    }
    if iq_grain_for(weights.config.arch_tag()) != 0 || iq_gemm_route(weights, fa.attn_q_dtype, m) {
        return Ok(false);
    }
    let hidden = weights.hidden_size;
    if hidden != Q8_MROW_NCOLS {
        return Ok(false);
    }
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let (qg_dim, kv_dim) = (n_heads * head_dim * 2, n_kv * head_dim);
    let mat = |dtype: u32, kq: &Option<KQuantSoa>, out: *mut f32, nrows: usize| -> Option<Q8MrowMat> {
        match (dtype, kq) {
            (8, Some(KQuantSoa::Q8_0 { scales, values })) => Some(Q8MrowMat {
                sc: scales.as_ptr() as *const u16,
                va: values.as_ptr() as *const i8,
                out,
                nrows: nrows as i32,
            }),
            _ => None,
        }
    };
    let (Some(q), Some(k), Some(v)) = (
        mat(fa.attn_q_dtype, &fa.attn_q_kq_soa, buf.fa_q_gate.as_mut_ptr(), qg_dim),
        mat(fa.attn_k_dtype, &fa.attn_k_kq_soa, buf.fa_k.as_mut_ptr(), kv_dim),
        mat(fa.attn_v_dtype, &fa.attn_v_kq_soa, buf.fa_v.as_mut_ptr(), kv_dim),
    ) else {
        return Ok(false);
    };
    if buf.fa_q_gate.len() < m * qg_dim || buf.fa_k.len() < m * kv_dim || buf.fa_v.len() < m * kv_dim
        || buf.scratch.len() < m * hidden
    {
        return Ok(false);
    }

    let rc = unsafe { laiath_qwen4moe_q8_0_mrow([q, k, v], buf.scratch.as_ptr(), hidden as i32, m as i32) };
    if rc == -4 {
        return Ok(false);
    }
    check_rc("q8_0_mrow fa q/k/v", rc)?;
    layer_dispatch::reset_fa_bf16_flags();
    Ok(true)
}
