// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Gemma 4 single-token decode attention (Stage C.3).
//!
//! Mirror of `attention_gemma4::gemma4_attn_forward_with_idx` but for the
//! decode path: seq_q = 1, K/V come from the paged KV pool (not
//! from the layer's local fa_k/fa_v scratch). The new token's K/V
//! is computed locally, written into the pool at the current
//! `pos`, then the full attention is computed via
//! `fa_decode_sdp_with_paging` (which respects `window_len` after
//! Stage C.4).
//!
//! Stage C scope-cut: this file does NOT call back into
//! `gemma4_attn_forward_with_idx` — the prefill SDP arm is irrelevant for
//! decode. The Q/K/V projections + RoPE are duplicated; the savings
//! from sharing aren't worth coupling decode to the prefill scratch
//! convention.

#![cfg(feature = "sycl")]

use anyhow::Result;
use laiath_kernels::gpu::GpuDevice;

use super::super::weights::{LayerWeights, ModelWeights};
use super::super::forward::ScratchBuffers;
use super::super::forward::gemma4::prefill_dense_m_bucket;
use super::super::forward::gemma4::rows::{g4_sess_pack, G4SessLayout, G4SessRow, RaggedRows};
use super::super::forward::int4::GpuSessionCache;
use super::super::utils::{quant_matvec_batched_soa_kq, quant_matvec_batched_soa_kq_bf16in};
use super::attention::fa_decode_sdp_with_paging;

thread_local! {
    /// Current layer index for the paged-attention per-substage dump
    /// diagnostic (#668 bisect). Set by the verify/prefill layer loop before
    /// each `gemma4_layer_paged` call; read by `gemma4_attn_paged` when
    /// `LAIATH_GEMMA4_PAGED_SUBSTAGE_DUMP` is set. `None` disables the dump.
    pub(crate) static PAGED_DUMP_LAYER_IDX: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Widest head the N-session SDP serves (FA layers); the partial buffers are
/// sized for it so every layer of a round asks for the same size.
const G4_SDP_MAX_HEAD_DIM: usize = 512;

/// The per-session device arrays of one verify round or draft pass: one u64
/// bundle (layout [`G4SessLayout`]), uploaded once and reused by every layer.
pub(crate) struct SessArrays {
    dev: laiath_kernels::gpu::DeviceBuffer<u64>,
    layout: G4SessLayout,
    page_size: usize,
    max_end: usize,
}

impl SessArrays {
    pub(crate) fn upload(gpu: &GpuDevice, sessions: &[G4SessRow], page_size: usize) -> Result<Self> {
        let packed = g4_sess_pack(sessions, page_size)?;
        let dev = gpu.alloc::<u64>(packed.words.len())?;
        dev.copy_from_host(&packed.words)?;
        Ok(Self { dev, layout: packed.layout, page_size, max_end: packed.max_end })
    }

    fn array(&self, offset: usize) -> *const u64 {
        // SAFETY: every `G4SessLayout` offset lies inside the `words()`-long buffer.
        unsafe { self.dev.as_ptr().add(offset) }
    }
}

/// One session's entry of [`SessArrays`], taken from its paged KV cache.
pub(crate) fn g4_sess_row(
    gc: &GpuSessionCache,
    pos0: usize,
    kv_len0: usize,
    m_valid: usize,
    skip_row0: bool,
) -> Result<G4SessRow> {
    let tables = gc.fa_block_tables_dev.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 nsess attention requires fa_block_tables_dev populated"))?;
    let backing = gc.fa_backing.as_ref()
        .ok_or_else(|| anyhow::anyhow!("Gemma4 nsess attention requires bf16 paged KV backing"))?;
    let ranks = gc.layer_map.iter().map(|&(_, rank)| rank + 1).max().unwrap_or(0);
    if tables.len() < ranks {
        return Err(anyhow::anyhow!(
            "Gemma4 nsess attention: {} block tables for {ranks} attention ranks", tables.len()
        ));
    }
    let pools = (0..ranks)
        .map(|rank| [
            backing.k_mut_ptr(rank) as u64,
            backing.v_mut_ptr(rank) as u64,
            tables[rank].as_ptr() as u64,
        ])
        .collect();
    Ok(G4SessRow { pools, pos0, kv_len0, m_valid, skip_row0, nblk: gc.block_table_cap() })
}

/// Grow-only SDP partial buffers. Called before the SDP with a size that is the
/// same for every layer of a round, so a reallocation only happens while no
/// launch of the round holds the old buffers.
fn ensure_nsess_part(buf: &mut ScratchBuffers, gpu: &GpuDevice, slots: usize) -> Result<()> {
    if buf.sdp_part_out.len() >= slots * G4_SDP_MAX_HEAD_DIM
        && buf.sdp_part_max.len() >= slots
        && buf.sdp_part_lse.len() >= slots
    {
        return Ok(());
    }
    let cap = slots.next_multiple_of(1024);
    buf.sdp_part_out = gpu.alloc(cap * G4_SDP_MAX_HEAD_DIM)?;
    buf.sdp_part_max = gpu.alloc(cap)?;
    buf.sdp_part_lse = gpu.alloc(cap)?;
    Ok(())
}

/// Paged KV write and SDP of one Gemma 4 layer for N sessions x Mx rows: one
/// ragged KV write launch (skipped when `write_kv` is false) and the two SDP
/// launches. `q` is `[t, n_heads*head_dim]`, `k` / `v` are `[t, kv_stride]`,
/// `out` is `[t, n_heads*head_dim]`; `t = n * mx`, session-major. Rows of `out`
/// past a session's `m_valid` are left untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemma4_attn_nsess(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    rows: &RaggedRows,
    sess: &SessArrays,
    rank: usize,
    window: i32,
    write_kv: bool,
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
) -> Result<()> {
    use laiath_kernels::attention as sdp;

    let layout = sess.layout;
    if rows.n != layout.n || rank >= layout.ranks {
        return Err(anyhow::anyhow!(
            "Gemma4 nsess attention: rows n={} rank={rank} against a bundle of n={} ranks={}",
            rows.n, layout.n, layout.ranks
        ));
    }
    let n = rows.n as i32;
    let mx = rows.mx as i32;
    let max_end = sess.max_end as i32;
    let page_size = sess.page_size as i32;
    let n_heads = weights.n_heads as i32;
    let n_kv = layer.n_kv_heads as i32;
    let head_dim = layer.head_dim as i32;
    let k_pools = sess.array(layout.k_pool(rank));
    let v_pools = sess.array(layout.v_pool(rank));
    let tables = sess.array(layout.bt(rank));
    let kv_len0 = sess.array(layout.kv_len0());
    let m_valid = sess.array(layout.m_valid());
    let nblk = sess.array(layout.nblk());

    if write_kv {
        let rc = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m_nsess_ragged(
                k_pools, v_pools, tables,
                sess.array(layout.pos0()), nblk, m_valid, sess.array(layout.skip_row0()),
                n, page_size, (layer.n_kv_heads * layer.head_dim) as i32, mx, k, v,
            )
        };
        if rc != 0 {
            return Err(anyhow::anyhow!("Gemma4 nsess KV write failed (rc={rc})"));
        }
    }

    // Window 0 has the most chunk slots, so this size covers every layer.
    let slots = sdp::laiath_esimd_gemma4_sdp_paged_nsess_part_slots(n, mx, max_end, 0, n_heads);
    if slots <= 0 {
        return Err(anyhow::anyhow!(
            "Gemma4 nsess SDP: no partial slots for n={n} mx={mx} max_end={max_end}"
        ));
    }
    ensure_nsess_part(buf, gpu, slots as usize)?;

    // Scale 1.0: the Q/K norms fold 1/sqrt(head_dim) into the projections.
    let rc = unsafe {
        sdp::laiath_esimd_gemma4_sdp_paged_nsess_mrows(
            q,
            buf.sdp_part_out.as_mut_ptr(), buf.sdp_part_max.as_mut_ptr(), buf.sdp_part_lse.as_mut_ptr(),
            k_pools, v_pools, tables, kv_len0, m_valid, nblk,
            n, mx, max_end, page_size, window, n_heads, n_kv, head_dim, 1.0,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("Gemma4 nsess SDP failed (rc={rc})"));
    }
    let rc = unsafe {
        sdp::laiath_esimd_gemma4_sdp_paged_nsess_merge(
            buf.sdp_part_out.as_ptr(), buf.sdp_part_max.as_ptr(), buf.sdp_part_lse.as_ptr(),
            out, kv_len0, m_valid,
            n, mx, max_end, window, n_heads, head_dim,
        )
    };
    if rc != 0 {
        return Err(anyhow::anyhow!("Gemma4 nsess SDP merge failed (rc={rc})"));
    }
    Ok(())
}

/// Multi-token paged-KV attention for Gemma 4. Used by:
///   * `prefill_from_pos_gemma4` chunked prefill
///     (`seq_q = chunk_len`, `pos_start = absolute position of first new token`)
///
/// Reads K/V from the paged pool for absolute positions [0..pos_start),
/// computes new K/V for [pos_start..pos_start+seq_q), writes them into
/// the pool at those absolute positions, then runs paged SDP that
/// attends Q[0..seq_q] against pool[0..pos_start+seq_q] with causal +
/// optional SWA-band masking (`window_len > 0` for SWA layers).
///
/// On entry:
///   * `buf.scratch[0..seq_q*hidden]` holds attn_norm(hidden) for the new
///     tokens (caller computes the per-chunk RMSNorm).
///   * `buf.positions[0..seq_q]` holds absolute positions
///     `[pos_start..pos_start+seq_q]`.
/// On exit:
///   * `buf.attn_out[0..seq_q*hidden]` holds the layer's attention output.
///   * The pool now contains valid K/V for [0..pos_start+seq_q].
pub(crate) fn gemma4_attn_paged(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_q: usize,
    pos_start: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). See
    // `gemma4_attn_paged_io` doc for the full rationale.
    total_pool_blocks: i32,
    skip_first_row_kv_write: bool,
) -> Result<()> {
    let layer_idx = PAGED_DUMP_LAYER_IDX.with(|c| c.get());
    gemma4_attn_paged_with_idx(
        layer, weights, buf, seq_q, pos_start, gpu, window_len,
        k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
        blocks_per_session, total_pool_blocks, layer_idx, skip_first_row_kv_write,
    )
}

/// Like `gemma4_attn_paged` but threads an optional `layer_idx` so the
/// per-substage paged-attention dump diagnostic can fire. Bisection facility
/// for the seq_q>1 paged parity bug (#668): set
/// `LAIATH_GEMMA4_PAGED_SUBSTAGE_DUMP=<dir>` and `LAIATH_GEMMA4_PAGED_DUMP_TAG=<tag>`
/// to write `<dir>/<tag>_L{il}_<stage>.npy` for each substage
/// (qkv proj / norm / rope / sdp_out / o_proj). Comparing the same
/// absolute position's row across an M=1 and an M=3 run isolates the
/// first diverging substage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemma4_attn_paged_with_idx(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_q: usize,
    pos_start: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). See
    // `gemma4_attn_paged_io` doc for the full rationale.
    total_pool_blocks: i32,
    layer_idx: Option<usize>,
    skip_first_row_kv_write: bool,
) -> Result<()> {
    // Default I/O windows: row 0 of the per-pass scratch (single-session /
    // chunked-prefill convention). The `_io` variant takes explicit windows.
    let in_ptr = buf.scratch.as_ptr();
    let pos_ptr = buf.positions.as_ptr();
    let out_ptr = buf.attn_out.as_mut_ptr();
    gemma4_attn_paged_io(
        layer, weights, buf, seq_q, pos_start, gpu, window_len,
        k_pool_ptr, v_pool_ptr, block_table, page_size, fa_layer_rank,
        blocks_per_session, total_pool_blocks, layer_idx, in_ptr, pos_ptr, out_ptr,
        skip_first_row_kv_write,
    )
}

/// Like `gemma4_attn_paged_with_idx` but with explicit attention I/O windows:
///   * `in_ptr`  — attn_norm(hidden) source, `seq_q * hidden` f32 (read).
///   * `pos_ptr` — absolute positions for the `seq_q` rows (read by RoPE).
///   * `out_ptr` — attention output destination, `seq_q * hidden` f32 (write).
///
/// All other scratch (`fa_q/fa_k/fa_v/fa_out`, the bf16 mirrors, `sdp_part_*`)
/// is used at row 0 with `seq_q` rows. The body is byte-for-byte the previous
/// `gemma4_attn_paged_with_idx` with `buf.scratch`/`buf.positions`/`buf.attn_out`
/// replaced by the three pointer params — so the single-session callers (which
/// pass the row-0 defaults) are unchanged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemma4_attn_paged_io(
    layer: &LayerWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    seq_q: usize,
    pos_start: usize,
    gpu: &GpuDevice,
    window_len: i32,
    k_pool_ptr: *mut u16,
    v_pool_ptr: *mut u16,
    block_table: *const i32,
    page_size: i32,
    fa_layer_rank: i32,
    blocks_per_session: i32,
    // True PHYSICAL pool block count (2026-07 OOB-read fix). Distinct from
    // `blocks_per_session` (the per-session LOGICAL block-table bound,
    // still correctly used for the paged kernels' logical `_pi` clamp).
    // This is `SharedKvBacking::blocks_for(fa_layer_rank)` — the actual size
    // of the shared GLOBAL KV pool slab for this FA layer. Using
    // `blocks_per_session` for the kernel's 2D-surface HEIGHT (instead of
    // just the logical page-index bound) caused an OOB paged K/V read when
    // a session was handed a physical block id >= blocks_per_session under
    // cross-session pool pressure — root cause of the GDN/kb_v2
    // hallucination bug (2026-07).
    total_pool_blocks: i32,
    layer_idx: Option<usize>,
    in_ptr: *const f32,
    pos_ptr: *const i32,
    out_ptr: *mut f32,
    // #668 ROOT-CAUSE FIX: when `true`, suppress the paged K/V WRITE for ROW 0
    // (the seed token at `pos_start`). Row 0's freshly-projected K/V is NOT
    // stored — the pool's existing K/V at `pos_start` (a prior PREFILL write)
    // is preserved and attended. Rows 1..seq_q still write at
    // [pos_start+1 .. pos_start+seq_q). Used by the first MTP verify round so
    // the seed's prefill K/V is not clobbered by a non-bit-identical verify
    // write (which would drift the KV history from AR).
    skip_first_row_kv_write: bool,
) -> Result<()> {
    use laiath_kernels::elementwise_q4_0 as elementwise;

    let fa = layer.fa.as_ref().expect("Gemma attn layer must have FaWeights");

    // Per-substage dump diagnostic (paged path). Gated by env + layer_idx.
    let paged_dump_dir: Option<String> = if layer_idx.is_some() {
        laiath_diag::diag_env!("LAIATH_GEMMA4_PAGED_SUBSTAGE_DUMP").ok()
    } else {
        None
    };
    let paged_dump_tag: String =
        laiath_diag::diag_env!("LAIATH_GEMMA4_PAGED_DUMP_TAG").unwrap_or_else(|_| "x".to_string());
    let dump_paged = |buf_dev: &laiath_kernels::gpu::DeviceBuffer<f32>,
                      stage: &str, n_elem: usize, shape: &[usize]| -> Result<()> {
        if let (Some(dir), Some(il)) = (paged_dump_dir.as_ref(), layer_idx) {
            let mut h = vec![0.0f32; n_elem];
            buf_dev.copy_to_host(&mut h)?;
            crate::model::utils::save_npy(
                &std::path::Path::new(dir)
                    .join(format!("{paged_dump_tag}_L{il}_{stage}.npy")),
                &h, shape,
            );
        }
        Ok(())
    };

    let hidden_size = weights.hidden_size;
    let n_heads = weights.n_heads;
    let head_dim = layer.head_dim;
    let n_kv = layer.n_kv_heads;
    let kv_stride = n_kv * head_dim;

    let normed_ptr = in_ptr;
    let q_dim = n_heads * head_dim;
    let k_dim = kv_stride;
    let v_dim = kv_stride;
    // Round 3: bf16-input shadow for the chunked-prefill (seq_q > 1) oneDNN
    // dispatch. Only meaningful when `in_ptr` is `buf.scratch` itself (the
    // chunked-prefill caller, `gemma4_layer_paged`, syncs the shadow right
    // before this call). The internal `_bf16in` wrapper gates on `m > 64`,
    // so seq_q<=1 decode / seq_q<=few batched-verify callers (which never
    // sync the shadow for this call) fall through to the f32in path
    // unaffected.
    let scratch_bf16_in = if seq_q > 1 {
        buf.scratch_bf16.as_ref().map(|b| b.as_ptr() as *const u16)
    } else {
        None
    };

    let seq_q_i32 = seq_q as i32;
    let seq_k = pos_start + seq_q;

    let q_n = seq_q * n_heads * head_dim;
    let kv_n = seq_q * n_kv * head_dim;
    dump_paged(&buf.scratch, "attn_input", seq_q * hidden_size, &[seq_q, hidden_size])?;

    // -------------------------------------------------------------------
    // 1. Q / K / V projections for the new tokens (seq_q rows).
    // -------------------------------------------------------------------
    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_q_dtype, fa.attn_q.as_ptr(),
            &fa.attn_q_soa, &fa.attn_q_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_q.as_mut_ptr(),
            prefill_dense_m_bucket(seq_q) as i32, q_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged Q proj failed (rc={rc})")); }

    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_k_dtype, fa.attn_k.as_ptr(),
            &fa.attn_k_soa, &fa.attn_k_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_k.as_mut_ptr(),
            prefill_dense_m_bucket(seq_q) as i32, k_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged K proj failed (rc={rc})")); }

    let rc = unsafe {
        quant_matvec_batched_soa_kq_bf16in(
            fa.attn_v_dtype, fa.attn_v.as_ptr(),
            &fa.attn_v_soa, &fa.attn_v_kq_soa,
            scratch_bf16_in,
            normed_ptr, buf.fa_v.as_mut_ptr(),
            prefill_dense_m_bucket(seq_q) as i32, v_dim as i32, hidden_size as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged V proj failed (rc={rc})")); }
    dump_paged(&buf.fa_q, "q_proj", q_n, &[seq_q, n_heads, head_dim])?;
    dump_paged(&buf.fa_k, "k_proj", kv_n, &[seq_q, n_kv, head_dim])?;
    dump_paged(&buf.fa_v, "v_proj", kv_n, &[seq_q, n_kv, head_dim])?;

    // -------------------------------------------------------------------
    // 2. Q-norm / K-norm per head, then RoPE. The norm kernels treat
    //    [seq_q, n_heads, head_dim] as `seq_q*n_heads` rows of head_dim,
    //    so we pass the multiplied count.
    // -------------------------------------------------------------------
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_q.as_ptr(), fa.attn_q_norm.as_ptr(), buf.fa_q.as_mut_ptr(),
            (seq_q * n_heads) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged Q norm failed (rc={rc})")); }

    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_k.as_ptr(), fa.attn_k_norm.as_ptr(), buf.fa_k.as_mut_ptr(),
            (seq_q * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged K norm failed (rc={rc})")); }

    // V-norm — Gemma 4 specific. vLLM:
    //   self.v_norm = RMSNorm(self.head_dim, eps=..., has_weight=False)
    //   v = v_norm(v)
    // Pure normalization (no learnable scale). Implemented as rms_norm with
    // a unit-1 weight buffer since LAIATH's kernel always multiplies by
    // `weight`. The prefill path (`attention_gemma4.rs`) does this same
    // step; the decode path was missing it, causing un-normalized V to be
    // written into the paged pool — KV cache is then permanently corrupted
    // for that token, breaking everything downstream of the first decode.
    // Reuse buf.fa_alpha_ones (sized [n_heads, max(swa_head_dim, fa_head_dim)]
    // and primed all-1.0 by ensure_fa_bf16) instead of a per-call gpu.alloc +
    // H2D — that allocation was hit on every layer × every decode step.
    //
    // Size for `seq_k.max(seq_q)` instead of `seq_q` so the chunk-N FA-paged
    // ladder (which needs the bf16 envelope sized for seq_k = pos_start+seq_q
    // for the K/V gather destination) doesn't re-grow the buffer on its first
    // call — that re-grow triggered a Level Zero queue drain (~hundreds of ms
    // bubble) on the first chunk-N FA layer because the chunk-0 path sized
    // the envelope for chunk-0's seq_q (e.g. 2048) and chunk-N's seq_k=3974
    // forced a `gpu.alloc + Drop` mid-prefill.
    buf.ensure_fa_bf16(gpu, seq_k.max(seq_q), weights)?;
    let v_norm_ones_ptr = buf.fa_alpha_ones.as_ref()
        .expect("ensure_fa_bf16 must populate fa_alpha_ones")
        .as_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_rms_norm(
            buf.fa_v.as_ptr(), v_norm_ones_ptr, buf.fa_v.as_mut_ptr(),
            (seq_q * n_kv) as i32, head_dim as i32, weights.config.rms_eps,
        )
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged V norm failed (rc={rc})")); }
    dump_paged(&buf.fa_q, "q_norm", q_n, &[seq_q, n_heads, head_dim])?;
    dump_paged(&buf.fa_k, "k_norm", kv_n, &[seq_q, n_kv, head_dim])?;
    dump_paged(&buf.fa_v, "v_norm", kv_n, &[seq_q, n_kv, head_dim])?;

    let rope = weights.config.rope.for_layer(layer.layer_type);
    let n_rot = rope.dim_count as i32;
    let theta_base = rope.theta_base;
    // FA layers (n_rot < head_dim) use Gemma 4 proportional RoPE.
    let use_proportional = (n_rot as usize) < head_dim;

    let rope_q_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), pos_ptr,
                seq_q_i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_q.as_ptr(), buf.fa_q.as_mut_ptr(), pos_ptr,
                seq_q_i32, n_heads as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_q_rc != 0 { return Err(anyhow::anyhow!(
        "Gemma4 paged Q RoPE failed (rc={rope_q_rc}, proportional={use_proportional})"
    )); }

    let rope_k_rc = if use_proportional {
        unsafe {
            elementwise::laiath_rope_neox_proportional(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), pos_ptr,
                seq_q_i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    } else {
        unsafe {
            elementwise::laiath_rope_neox(
                buf.fa_k.as_ptr(), buf.fa_k.as_mut_ptr(), pos_ptr,
                seq_q_i32, n_kv as i32, head_dim as i32, n_rot, theta_base,
            )
        }
    };
    if rope_k_rc != 0 { return Err(anyhow::anyhow!(
        "Gemma4 paged K RoPE failed (rc={rope_k_rc}, proportional={use_proportional})"
    )); }
    dump_paged(&buf.fa_q, "q_rope", q_n, &[seq_q, n_heads, head_dim])?;
    dump_paged(&buf.fa_k, "k_rope", kv_n, &[seq_q, n_kv, head_dim])?;

    // -------------------------------------------------------------------
    // 3. Write new K/V into the paged pool at positions
    //    [pos_start .. pos_start+seq_q). Use the multi-position kernel
    //    (`_paged_m`) so chunked prefill (seq_q > 1) writes all positions
    //    in a single launch.
    // -------------------------------------------------------------------
    // #668 ROOT-CAUSE FIX: optionally suppress ROW 0's K/V write. When
    // `skip_first_row_kv_write`, write only rows [1..seq_q) at positions
    // [pos_start+1 .. pos_start+seq_q): offset the THD source by one row
    // (`kv_stride` u16 words) and the position base by 1. Row 0's pool slot
    // keeps its prior (prefill) K/V. When seq_q==1 there is nothing left to
    // write, so the write is skipped entirely.
    let (write_seq_q, write_pos_start, k_src, v_src) = if skip_first_row_kv_write {
        let off = kv_stride; // one THD row of u16 words
        (
            seq_q_i32 - 1,
            (pos_start + 1) as i32,
            unsafe { buf.fa_k.as_ptr().add(off) },
            unsafe { buf.fa_v.as_ptr().add(off) },
        )
    } else {
        (seq_q_i32, pos_start as i32, buf.fa_k.as_ptr(), buf.fa_v.as_ptr())
    };

    if write_seq_q > 0 {
        let rc_k = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                k_pool_ptr, block_table,
                0 /* fa_layer_rank — pool pre-offset per layer */,
                blocks_per_session, page_size,
                write_pos_start, kv_stride as i32, write_seq_q,
                k_src,
            )
        };
        if rc_k != 0 { return Err(anyhow::anyhow!("Gemma4 paged K write failed (rc={rc_k})")); }

        let rc_v = unsafe {
            laiath_kernels::elementwise_q4_0::laiath_kv_write_pos_bf16_paged_m(
                v_pool_ptr, block_table,
                0,
                blocks_per_session, page_size,
                write_pos_start, kv_stride as i32, write_seq_q,
                v_src,
            )
        };
        if rc_v != 0 { return Err(anyhow::anyhow!("Gemma4 paged V write failed (rc={rc_v})")); }
    }

    // -------------------------------------------------------------------
    // 4. Paged SDP.
    //
    //    Scale: Gemma 4 uses 1.0, NOT 1/sqrt(head_dim). vLLM
    //    `Gemma4Attention.__init__` sets `self.scaling = 1.0` because
    //    the Q-norm/K-norm learnable weights fold the 1/sqrt(head_dim)
    //    into the projections. Same convention as the prefill path.
    //
    //    Fast path for chunked prefill on SWA layers: when seq_q > 4
    //    AND head_dim==256 (SWA shape) AND window_len > 0, route through
    //    the bf16-paged + SWA-band kernel (gather → contiguous BMM) that
    //    processes ALL Q rows in a single launch.
    //
    //    #668: seq_q ∈ [2,4] (the fused MTP verify) is INTENTIONALLY excluded
    //    here so it falls through to `fa_decode_sdp_with_paging`, which routes
    //    it through the SAME `v2_lgrf` online-softmax kernel that the seq_q=1
    //    decode uses (now QLEN=2..4 eligible for NKV=8/HD=256). The band_swa
    //    gather path computes row 0 with a different softmax/accumulation order
    //    than the seq_q=1 decode kernel, which produced a 0.0147 row-0 sdp_out
    //    delta that flipped greedy argmax at near-ties and broke MTP
    //    losslessness. Routing the verify through v2_lgrf makes row j of the
    //    M-token forward bit-identical to the seq_q=1 decode of that row.
    //    The gate stays at seq_q > 4 (not > 1) because v2_lgrf caps at QLEN=4;
    //    true chunked prefill (seq_q ≫ 4) keeps band_swa.
    //    Falls back to `fa_decode_sdp_with_paging` on rc != 0.
    let scale = 1.0f32;
    let used_swa_paged = if seq_q > 4 && head_dim == 256 && window_len > 0 {
        // f32 Q -> bf16
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_q.as_ptr(),
                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_q * n_heads * head_dim) as i32,
            );
        }
        let n_blocks_per_session = blocks_per_session;
        // Gather-then-contiguous-SDP (`band_swa`) for chunk-N SWA layers. The
        // in-kernel paged `_band_swa_paged_lgrf` alternative had a multi-request
        // state-leak bug (3rd same-prompt rerun produced garbage — lgrf's
        // per-Q-tile paged read saw stale K/V from a freed-and-realloced pool
        // block in the inter-request window), so it was never safe to enable and
        // is removed. The gather pre-reads all K/V into a session-private bf16
        // buffer before the SDP runs.
        let rc = {
            let g_k = unsafe {
                laiath_kernels::elementwise_q4_0::laiath_kv_read_paged_to_thd_bf16(
                    k_pool_ptr as *const u16, block_table,
                    /*fa_layer_rank=*/ 0, n_blocks_per_session, page_size,
                    seq_k as i32, n_kv as i32, head_dim as i32,
                    buf.fa_kbf16.as_ref().unwrap().as_mut_ptr(),
                )
            };
            let g_v = if g_k == 0 { unsafe {
                laiath_kernels::elementwise_q4_0::laiath_kv_read_paged_to_thd_bf16(
                    v_pool_ptr as *const u16, block_table,
                    /*fa_layer_rank=*/ 0, n_blocks_per_session, page_size,
                    seq_k as i32, n_kv as i32, head_dim as i32,
                    buf.fa_vbf16.as_ref().unwrap().as_mut_ptr(),
                )
            } } else { -1 };
            if g_k != 0 || g_v != 0 {
                eprintln!("[gemma4-paged] SWA gather rc_k={g_k} rc_v={g_v}, falling back");
                -1
            } else {
                unsafe {
                    laiath_kernels::attention::laiath_esimd_sdp_hd256_bf16_band_swa(
                        buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                        buf.fa_kbf16.as_ref().unwrap().as_ptr(),
                        buf.fa_vbf16.as_ref().unwrap().as_ptr(),
                        buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                        buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                        seq_q as i32, seq_k as i32,
                        n_heads as i32, n_kv as i32,
                        /*is_causal=*/ 1, window_len,
                    )
                }
            }
        };
        if rc == 0 {
            // bf16 O -> f32
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                    buf.fa_out.as_mut_ptr(),
                    (seq_q * n_heads * head_dim) as i32,
                );
            }
            true
        } else {
            // Fall through to the slow per-token path below.
            if laiath_diag::diag_env!("LAIATH_VERBOSE").is_ok() {
                eprintln!("[gemma4-paged] band_swa_paged rc={rc}, falling back");
            }
            false
        }
    } else {
        false
    };

    // FA-layer (head_dim=512, window_len=0) chunk-N fast path: gather paged
    // K/V into contiguous bf16 [n_kv, seq_k, head_dim], GQA-repeat to n_heads,
    // then run the same oneDNN bf16 BMM ladder used by the chunk-0 prefill
    // path (`attention_gemma4.rs:414`). Without this, FA layers with seq_q>1
    // fall through to `fa_decode_sdp_with_paging`'s per-token Tier-3 fallback
    // — Tier 2 multi-Q is shape-gated to n_heads=16/n_kv=2/HD=256 so HD=512
    // doesn't match. At seq_q=1900 × 5 FA layers × 30 layers that's ~10k
    // launches per chunk, dominating wallclock.
    // Gate the FA-paged oneDNN ladder on `seq_q >= 64` to match the chunk-0
    // prefill arm (`attention_gemma4.rs:414` uses `seq_len >= 64`). For tiny
    // suffixes (radix-replay at near-full-prefix match → seq_q ∈ {1..few})
    // the per-token Tier 0/1 multi-Q path is competitive, so the gate stays at
    // 64. (Earlier the small-seq_q multi-Q path was suspected of a "numerical
    // difference"; #668 traced that to a host-side paged block-table aliasing
    // bug — the device table aliased physical block 0 when the caller hadn't
    // grown capacity — NOT a kernel issue. Fixed via `ensure_paged_block_capacity_self`
    // in the paged forward bodies; the multi-Q SDP kernels are correct.)
    // FLASH2 — the dedicated HD=512 large-Q-tile flash kernel (online softmax,
    // in-kernel paged KV read per 128-token chunk) — is the DEFAULT FA chunk-N
    // prefill path (2026-06-17). ONE launch per 64-Q tile with KV reused across
    // the tile, reading paged KV directly (k_pool_ptr/v_pool_ptr + block_table):
    // no bubble AND no O(seq_k) gather scratch. Its prefill scratch is O(chunk),
    // not the oneDNN ladder's O(seq_k) — at 32K ~34 MB vs ~4.2 GB (the O(seq_k)
    // gather/score scratch was the 32K prefill OOM), and prefill is faster (71s
    // vs 108s @ 26.8K). FA layers have window_len=0 (full causal) and FA KV is
    // never evicted, so the SWA-paged stale-KV hazard does NOT apply.
    // Scale=1.0 (QK_SCALE_INV_SQRT_HD=false baked into the kernel) matches the
    // SWA band convention — Q/K-norm fold 1/sqrt(HD) into the projections.
    // Restricted to seq_q > 4 (true chunked prefill): decode (seq_q=1) and
    // MTP-verify (seq_q∈2..4) use the v2_lgrf DECODE kernel via
    // `fa_decode_sdp_with_paging` (HD=512 n_kv=2 seq_q≤4); routing a single
    // decode token through the 64-Q tile would waste 63/64 of the workgroup.
    // Opt OUT with LAIATH_GEMMA4_FA_FLASH2=0 to fall back to the oneDNN gather
    // ladder (the kernel also auto-falls-back on rc != 0 below).
    let fa_flash2_enabled =
        std::env::var("LAIATH_GEMMA4_FA_FLASH2").as_deref() != Ok("0");
    let used_fa_paged_flash2 = if !used_swa_paged
        && seq_q > 4 && head_dim == 512 && window_len <= 0
        && fa_flash2_enabled
    {
        // f32 Q -> bf16 (into fa_qbf16, envelope sized for n_heads*512).
        unsafe {
            laiath_kernels::elementwise::laiath_f32_to_bf16(
                buf.fa_q.as_ptr(),
                buf.fa_qbf16.as_ref().unwrap().as_mut_ptr(),
                (seq_q * n_heads * head_dim) as i32,
            );
        }
        let rc = unsafe {
            laiath_kernels::attention::laiath_esimd_sdp_hd512_bf16_causal_paged_lgrf(
                buf.fa_qbf16.as_ref().unwrap().as_ptr(),
                buf.fa_obf16.as_ref().unwrap().as_mut_ptr(),
                buf.fa_alpha_ones.as_ref().unwrap().as_ptr(),
                seq_q as i32, seq_k as i32,
                n_heads as i32, n_kv as i32,
                /*is_causal=*/ 1,
                k_pool_ptr as *const u16, v_pool_ptr as *const u16,
                block_table, page_size, blocks_per_session,
                fa_layer_rank,
                total_pool_blocks,
            )
        };
        if rc == 0 {
            // bf16 O -> f32
            unsafe {
                laiath_kernels::elementwise_q4_0::laiath_bf16_to_f32_copy(
                    buf.fa_obf16.as_ref().unwrap().as_ptr(),
                    buf.fa_out.as_mut_ptr(),
                    (seq_q * n_heads * head_dim) as i32,
                );
            }
            true
        } else {
            eprintln!("[gemma4-paged] FA HD512 flash2 rc={rc}, falling back to oneDNN gather");
            false
        }
    } else {
        false
    };

    // oneDNN gather ladder — now ONLY the FLASH2 fallback (LAIATH_GEMMA4_FA_FLASH2=0
    // or FLASH2 rc != 0). Its O(seq_k) gather/score scratch is why FLASH2 is the
    // default (see the flash2 block above).
    let used_fa_paged_onednn = if !used_swa_paged && !used_fa_paged_flash2
        && seq_q >= 64 && head_dim == 512 && window_len <= 0
    {
        buf.ensure_fa_hd512_scratch_chunked(gpu, seq_q, seq_k, n_heads, head_dim)?;
        // ensure_fa_bf16 already hoisted to seq_k.max(seq_q) at the layer-start
        // V-norm site (decode.rs:182). Removing the redundant call here saves a
        // potential resize bubble on the first chunk-N FA layer (was a Level
        // Zero queue drain when chunk-0 sized for seq=2048 then chunk-N grew
        // to seq_k=3974).
        let q_htd = buf.fa_q_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let k_htd = buf.fa_k_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let v_htd = buf.fa_v_htd_bf16.as_ref().unwrap().as_mut_ptr();
        let scores_ptr = buf.fa_scores_f32.as_ref().unwrap().as_mut_ptr();
        let scores_cptr = buf.fa_scores_f32.as_ref().unwrap().as_ptr();
        let probs_ptr  = buf.fa_probs_bf16.as_ref().unwrap().as_mut_ptr();
        let probs_cptr = buf.fa_probs_bf16.as_ref().unwrap().as_ptr();
        let out_htd_mut = buf.fa_out_htd_f32.as_ref().unwrap().as_mut_ptr();
        let out_htd_cst = buf.fa_out_htd_f32.as_ref().unwrap().as_ptr();
        // K/V scratch raw bf16 (sized for max(seq_q, seq_k) * n_kv * head_dim
        // via ensure_fa_bf16 envelope).
        let k_src = buf.fa_kbf16.as_ref().unwrap().as_mut_ptr();
        let v_src = buf.fa_vbf16.as_ref().unwrap().as_mut_ptr();
        let inner_rc: i32 = unsafe {
            // 1. Q [seq_q, n_heads, D] f32 -> [n_heads, seq_q, D] bf16
            let r1 = laiath_kernels::elementwise::laiath_f32_to_bf16_transpose_thd_to_htd(
                buf.fa_q.as_ptr(), q_htd,
                seq_q as i32, n_heads as i32, head_dim as i32,
                (seq_q * head_dim) as i32);
            if r1 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged Q transpose rc={r1}")); }

            // 2. Gather paged K -> bf16 [n_kv, seq_k, D] head-major.
            //    The pool already contains all of [0..seq_k) since we wrote
            //    new K/V at [pos_start..pos_start+seq_q) above.
            //    `k_pool_ptr` is the per-layer pre-offset pool (mirrors the
            //    write kernel's `fa_layer_rank=0` convention at line 247).
            let r2 = laiath_kernels::elementwise_q4_0::laiath_kv_read_paged_to_htd_bf16(
                k_pool_ptr as *const u16, block_table,
                /*fa_layer_rank=*/ 0, blocks_per_session, page_size,
                seq_k as i32, n_kv as i32, head_dim as i32,
                k_src);
            if r2 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged K gather rc={r2}")); }

            // 3. Gather paged V -> bf16 [n_kv, seq_k, D] head-major.
            let r3 = laiath_kernels::elementwise_q4_0::laiath_kv_read_paged_to_htd_bf16(
                v_pool_ptr as *const u16, block_table,
                /*fa_layer_rank=*/ 0, blocks_per_session, page_size,
                seq_k as i32, n_kv as i32, head_dim as i32,
                v_src);
            if r3 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged V gather rc={r3}")); }

            // 4-5. GQA repeat n_kv -> n_heads.
            let r4 = laiath_kernels::elementwise::laiath_repeat_kv_bf16(
                k_src, k_htd,
                n_kv as i32, n_heads as i32,
                seq_k as i32, head_dim as i32,
                (seq_k * head_dim) as i32);
            if r4 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged K repeat rc={r4}")); }
            let r5 = laiath_kernels::elementwise::laiath_repeat_kv_bf16(
                v_src, v_htd,
                n_kv as i32, n_heads as i32,
                seq_k as i32, head_dim as i32,
                (seq_k * head_dim) as i32);
            if r5 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged V repeat rc={r5}")); }

            // 6. scores = Q @ K^T  ([H, seq_q, D] @ [H, seq_k, D]^T -> [H, seq_q, seq_k] f32)
            let r6 = laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt(
                q_htd as *const u16,
                k_htd as *const u16,
                scores_ptr,
                n_heads as i32, seq_q as i32, head_dim as i32, seq_k as i32,
            );
            if r6 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged BMM1 rc={r6}")); }

            // 7. probs = causal_softmax(scores * scale, start_pos = pos_start)
            //    The kernel applies `q_pos = start_pos + qi` for the causal
            //    mask cutoff — chunked-prefill correct.
            let r7 = laiath_kernels::elementwise::laiath_causal_scale_softmax_bf16_out(
                scores_cptr, probs_ptr,
                n_heads as i32, seq_q as i32, seq_k as i32,
                pos_start as i32, scale,
            );
            if r7 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged softmax rc={r7}")); }

            // 8. out = P @ V  ([H, seq_q, seq_k] @ [H, seq_k, D] -> [H, seq_q, D] f32)
            let r8 = laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched(
                probs_cptr as *const u16,
                v_htd as *const u16,
                out_htd_mut,
                n_heads as i32, seq_q as i32, seq_k as i32, head_dim as i32,
            );
            if r8 != 0 { return Err(anyhow::anyhow!("Gemma4 FA-paged BMM2 rc={r8}")); }

            // 9. out [H, seq_q, D] f32 -> [seq_q, H, D] f32 = fa_out (= [seq_q, hidden]).
            laiath_kernels::elementwise::laiath_transpose_htd_to_thd_f32(
                out_htd_cst, buf.fa_out.as_mut_ptr(),
                n_heads as i32, seq_q as i32, head_dim as i32,
            )
        };
        if inner_rc == 0 { true } else {
            eprintln!("[gemma4-paged] FA HD512 oneDNN ladder rc={inner_rc}, falling back");
            false
        }
    } else {
        false
    };

    if !used_swa_paged && !used_fa_paged_onednn && !used_fa_paged_flash2 {
        fa_decode_sdp_with_paging(
            buf.fa_q.as_ptr(),
            std::ptr::null(), std::ptr::null(),
            std::ptr::null(), std::ptr::null(),
            buf.fa_out.as_mut_ptr(),
            buf.sdp_part_out.as_mut_ptr(),
            buf.sdp_part_max.as_mut_ptr(),
            buf.sdp_part_lse.as_mut_ptr(),
            true, /* kv_is_bf16 */
            seq_q, seq_k,
            n_heads, n_kv, head_dim,
            scale,
            pos_start,
            k_pool_ptr as *const u16, v_pool_ptr as *const u16,
            block_table, page_size, fa_layer_rank,
            window_len,
        )?;
    }
    let _ = scale; // silence unused when fast paths take over
    dump_paged(&buf.fa_out, "sdp_out", q_n, &[seq_q, n_heads, head_dim])?;

    // -------------------------------------------------------------------
    // 5. Output projection. [seq_q, n_heads*head_dim] -> [seq_q, hidden].
    // -------------------------------------------------------------------
    let o_dim = n_heads * head_dim;
    let rc = unsafe {
        quant_matvec_batched_soa_kq(
            fa.attn_output_dtype, fa.attn_output.as_ptr(),
            &fa.attn_output_soa, &fa.attn_output_kq_soa,
            buf.fa_out.as_ptr(), out_ptr,
            seq_q_i32, hidden_size as i32, o_dim as i32, gpu)
    };
    if rc != 0 { return Err(anyhow::anyhow!("Gemma4 paged O proj failed (rc={rc})")); }
    dump_paged(&buf.attn_out, "o_proj", seq_q * hidden_size, &[seq_q, hidden_size])?;

    Ok(())
}
