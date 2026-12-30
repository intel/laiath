// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe full-attention layer with the lightning indexer, one decoded position (WP4, plan §7.5).
//!
//! Copy-and-adapt of `qwen4exp_attn::fa_indexer_decode` (C-SEP): the Q head count and the indexer top-k
//! come from the model (`Qwen4MoeKv`), the sparse FA is the KD1 Part C entry (E3, GQA 8), the FA scale is
//! `1 / sqrt(head_dim)` from the config. No dense fallback: a missing capability bails. The prefill twin
//! (`fa_indexer_prefill`, WP5) follows the decode half.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};
use laiath_kernels::qwen4exp_indexer as k6;
use laiath_kernels::qwen4moe as kd1;

use crate::model::arch::qwen4moe_kv::{self, Qwen4MoeKv, KPOOL};
use crate::model::bf16_act;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{LayerWeights, ModelWeights};

use super::qwen::layer_dispatch::{fa_apply_gate_and_out, fa_forward_kv_only};

/// Indexer q width (4 heads x 128) and index-key width.
const IDX_Q_DIM: usize = 512;
const IDX_K_DIM: usize = 128;
/// BF16 GGUF dtype id (`quant_matvec(30, ..)`, K4).
const DTYPE_BF16: u32 = 30;
/// K6 caller constants: rotated dims, eps, kv row stride (`n_kv * head_dim` = 2 * 256).
pub(crate) const IDX_N_ROT: i32 = 64;
pub(crate) const IDX_EPS: f32 = 1e-6;
pub(crate) const KV_STRIDE: i32 = 512;

/// Device scratch of the indexer + sparse FA path (decode, m = 1).
pub struct Qwen4MoeAttnScratch {
    /// Decode indexer group + sparse FA (`laiath_qwen4moe_idx_attn_decode`) scratch f32.
    pub ia_scratch: DeviceBuffer<f32>,
    /// Its arrival tickets u32, zeroed once here; the kernels reset them themselves.
    pub ia_ctr: DeviceBuffer<u32>,
    pub max_ctx: usize,
    pub ld_s: usize,
    pub ld_sel: usize,
    /// The model numbers the buffers were sized for.
    pub kv: Qwen4MoeKv,
    /// m-row scratch of `fa_indexer_prefill` (WP5); decode never touches it.
    pub pf: Option<Qwen4MoeAttnPrefillScratch>,
    /// Scratch f32 and tickets u32 of the MTP-verify m-row indexer (`laiath_qwen4moe_idx_attn_mrow`), sized for
    /// `max_ctx`; allocated on the first verify that takes it.
    pub mrow: Option<(DeviceBuffer<f32>, DeviceBuffer<u32>)>,
    /// FA glue (LAIATH_Q4M_FA_GLUE): bf16 normed hidden `[m, hidden]` and bf16 gated attention `[m, q_row]`.
    pub glue_x: Option<DeviceBuffer<u16>>,
    pub glue_o: Option<DeviceBuffer<u16>>,
    /// Pair GEMM (LAIATH_Q4M_PAIR_GEMM): f32 k rows [0, m) then v rows [m, 2m), `[m, KV_STRIDE]` each.
    pub glue_kv: Option<DeviceBuffer<f32>>,
    /// Scratch f32 and tickets u32 of `laiath_qwen4moe_idx_attn_vrow` (`LAIATH_Q4M_VERIFY_IDXV`), sized for `max_ctx`;
    /// allocated on the first verify that takes it.
    pub vrow: Option<(DeviceBuffer<f32>, DeviceBuffer<u32>)>,
    /// `LAIATH_Q4M_FA_SPARSE` plan scratch (q4m_dec I): `ceil(sub_rows / 16) * fa_sp_plan_stride(ld_mask)` u32.
    pub sp_plan: Option<DeviceBuffer<u32>>,
}

/// Device scratch of `fa_indexer_prefill`, sized for `m_cap` chunk rows and `sub_rows` sub-batch rows.
pub struct Qwen4MoeAttnPrefillScratch {
    /// Indexer q `[m_cap, 512]` f32.
    pub q: DeviceBuffer<f32>,
    /// Indexer raw k `[m_cap, 128]` f32.
    pub k_raw: DeviceBuffer<f32>,
    /// `[sub_rows, ld_s]` f32 (one sub-batch).
    pub scores: DeviceBuffer<f32>,
    /// `[sub_rows, ld_sel]` i32.
    pub sel: DeviceBuffer<i32>,
    /// Split-K scratch of the legacy `sparse_fa_m` path (1 element when the prefill FA kernel is used).
    pub part_acc: DeviceBuffer<f32>,
    pub part_ml: DeviceBuffer<f32>,
    /// `[sub_rows, ld_mask]` u32 group mask of the sparse rows (prefill FA path; 1 element on legacy).
    pub mask: DeviceBuffer<u32>,
    pub ld_mask: usize,
    pub m_cap: usize,
    pub sub_rows: usize,
    pub legacy: bool,
}

impl Qwen4MoeAttnPrefillScratch {
    /// Element counts `[q, k_raw, scores, sel (i32), part_acc, part_ml, mask (u32)]`; shared by `alloc` and `bytes`.
    /// `legacy` keeps the split-K scratch and a 1-element mask; the default FA path the reverse.
    fn elems(kv: &Qwen4MoeKv, ld_s: usize, ld_sel: usize, ld_mask: usize, m_cap: usize, sub_rows: usize, legacy: bool) -> [usize; 7] {
        let (pa, pm) = if legacy {
            k6::sparse_fa_scratch_floats(sub_rows, kv.n_q_heads, kv.top_k / KPOOL)
        } else {
            (1, 1)
        };
        let mask = if legacy { 1 } else { sub_rows * ld_mask };
        [m_cap * IDX_Q_DIM, m_cap * IDX_K_DIM, sub_rows * ld_s, sub_rows * ld_sel, pa, pm, mask]
    }

    /// Bytes of one instance: 4 bytes per element (f32, i32 and u32 alike).
    pub(crate) fn bytes(
        kv: &Qwen4MoeKv, ld_s: usize, ld_sel: usize, ld_mask: usize, m_cap: usize, sub_rows: usize, legacy: bool,
    ) -> u64 {
        Self::elems(kv, ld_s, ld_sel, ld_mask, m_cap, sub_rows, legacy).iter().map(|&e| e as u64 * 4).sum()
    }

    fn alloc(gpu: &GpuDevice, base: &Qwen4MoeAttnScratch, m_cap: usize, sub_rows: usize, legacy: bool) -> Result<Self> {
        let ld_mask = kd1::fa_prefill_mask_words(base.max_ctx);
        let e = Self::elems(&base.kv, base.ld_s, base.ld_sel, ld_mask, m_cap, sub_rows, legacy);
        Ok(Self {
            q: gpu.alloc::<f32>(e[0])?,
            k_raw: gpu.alloc::<f32>(e[1])?,
            scores: gpu.alloc::<f32>(e[2])?,
            sel: gpu.alloc::<i32>(e[3])?,
            part_acc: gpu.alloc::<f32>(e[4])?,
            part_ml: gpu.alloc::<f32>(e[5])?,
            mask: gpu.alloc::<u32>(e[6])?,
            ld_mask,
            m_cap,
            sub_rows,
            legacy,
        })
    }
}

/// `LAIATH_Q4M_FA_GLUE=0`: the FA-layer projections / q rms+rope / gate through the shared chain
/// (`fa_forward_kv_only` + `fa_apply_gate_and_out`: per-GEMM f32 -> bf16 staging, interleaved split, sigmoid, mul).
/// Default: one bf16 staging of the normed hidden for every projection, q rms+rope read from the interleaved q+gate
/// rows, one gate kernel writing the bf16 o_proj input (bit-identical results). Read once.
fn fa_glue_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4M_FA_GLUE").ok().as_deref() != Some("0"))
}

/// `LAIATH_Q4M_FA_V2=0`: the original FA core launches (dense rows, then masked per sub-batch, separate gate
/// kernel). Default: `laiath_qwen4moe_fa_prefill2` (same bits): one launch over all m rows after the indexer
/// when one sub-batch holds every masked row, and on the glue path the gate fused into its epilogue. Read once.
fn fa_v2_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4M_FA_V2").ok().as_deref() != Some("0"))
}

/// `LAIATH_Q4M_FA_SPARSE=1` (q4m_dec I): the rows with an indexer selection go through
/// `laiath_qwen4moe_fa_prefill_sp` (16 tokens x 8 heads per WG over the union of the tokens' selected groups)
/// instead of the masked dense FA; leading dense rows of the same sub-batch get their own dense launch. Same cells,
/// different chunking: not bitwise vs the masked path (prefill contract = greedy argmax), deterministic. Read once.
fn fa_sparse_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4M_FA_SPARSE").ok().as_deref() == Some("1"))
}

/// `LAIATH_Q4M_FA_SKIP_STATS=1` (diagnostic, q4m_dec I): after each group mask, copy it to the host (sync) and print
/// per row-tile size the fraction of needed 128-cell KV chunks / 4-cell groups that the tile's rows select (union),
/// and the per-row selected fraction. Read once.
fn fa_skip_stats_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_FA_SKIP_STATS").ok().as_deref() == Some("1"))
}

/// See [`fa_skip_stats_enabled`]. Launch rows `[0, rows)` at positions `ps + t`, mask row `t - mr0` for `t >= mr0`.
fn fa_skip_stats(mask: &DeviceBuffer<u32>, ld_mask: usize, ps: usize, mr0: usize, rows: usize) {
    let n = (rows - mr0) * ld_mask;
    let mut h = vec![0u32; n];
    if mask.copy_to_host(&mut h).is_err() {
        return;
    }
    // LAIATH_Q4M_FA_MASK_DUMP=<dir>: raw mask rows [mr0, rows) (u32, ld_mask words each) for the sparse-FA ULT.
    if let Ok(dir) = laiath_diag::diag_env!("LAIATH_Q4M_FA_MASK_DUMP") {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let f = format!("{dir}/mask_{k:04}_ps{}_n{}_ld{ld_mask}.bin", ps + mr0, rows - mr0);
        let bytes: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(f, bytes);
    }
    let mut line = format!("FASKIP ps={ps} rows={rows} mr0={mr0}");
    // 16-token tiles: union list ascending in 32-slot tiles; quads of slots (4 groups = one 16-cell K/V block of a
    // thread) whose groups are consecutive (logical) and also 16-cell aligned (one aligned 16-row block).
    {
        let (mut quads, mut consec, mut aligned, mut pairs, mut pair_c) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut b = 0usize;
        while b * 16 < rows {
            let y0 = b * 16;
            b += 1;
            if y0 < mr0 {
                continue;
            }
            let last = (y0 + 15).min(rows - 1);
            let gmax = (last + ps) / 4;
            let mut list = Vec::new();
            for g in 0..=gmax {
                let mut w = 0u32;
                for t in y0..=last {
                    w |= h[(t - mr0) * ld_mask + g / 32];
                }
                if (w >> (g % 32)) & 1 == 1 {
                    list.push(g);
                }
            }
            for q in list.chunks(4) {
                quads += 1;
                if q.len() == 4 && q[3] == q[0] + 3 {
                    consec += 1;
                    if q[0] % 4 == 0 {
                        aligned += 1;
                    }
                }
            }
            for p in list.chunks(2) {
                pairs += 1;
                if p.len() == 2 && p[1] == p[0] + 1 {
                    pair_c += 1;
                }
            }
        }
        line += &format!(" T16quads={quads},consec={:.3},aligned={:.3},pairs_consec={:.3}",
            consec as f64 / quads.max(1) as f64, aligned as f64 / quads.max(1) as f64, pair_c as f64 / pairs.max(1) as f64);
    }
    for &tile in &[128usize, 64, 32, 16] {
        let (mut need_c, mut act_c, mut need_g, mut uni_g, mut row_g, mut row_need_g) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut b = 0usize;
        while b * tile < rows {
            let y0 = b * tile;
            b += 1;
            if y0 < mr0 {
                continue;
            }
            let last = (y0 + tile - 1).min(rows - 1);
            let nch = (last + ps + 1).div_ceil(128).min(ld_mask);
            need_c += nch as u64;
            need_g += ((last + ps + 1).div_ceil(4)) as u64;
            for c in 0..nch {
                let mut w = 0u32;
                for t in y0..=last {
                    let x = h[(t - mr0) * ld_mask + c];
                    w |= x;
                    if tile == 128 {
                        row_g += x.count_ones() as u64;
                    }
                }
                if w != 0 || c + 1 == nch {
                    act_c += 1;
                }
                uni_g += w.count_ones() as u64;
            }
            if tile == 128 {
                for t in y0..=last {
                    row_need_g += ((t + ps + 1).div_ceil(4)) as u64;
                }
            }
        }
        if tile == 128 {
            line += &format!(" row_sel={:.4}", row_g as f64 / row_need_g.max(1) as f64);
        }
        line += &format!(" T{tile}:need_c={need_c},chunk={:.4},grp={:.4}", act_c as f64 / need_c.max(1) as f64,
            uni_g as f64 / need_g.max(1) as f64);
    }
    eprintln!("{line}");
}

/// `LAIATH_Q4M_IDX_V2=0`: the original indexer score / select kernels on the prefill path. Default: the v2 entries
/// (same bits: score loads hoisted ahead of the dots, select's bin search as a group scan). Read once.
fn idx_v2_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4M_IDX_V2").ok().as_deref() != Some("0"))
}

/// `LAIATH_Q4M_IDX_V3=1` (q4m_dec I3): prefill indexer score via `laiath_qwen4exp_idx_score3_m` (bitwise equal to v2,
/// tree tail + relu vectorized over 16 groups). Needs the v2 path (LAIATH_Q4M_IDX_V2 != 0). Read once.
fn idx_v3_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_IDX_V3").ok().as_deref() == Some("1"))
}

/// `LAIATH_Q4M_IDX_DPAS=<v>` (q4m_dec I4): prefill indexer score via the DPAS entry `laiath_qwen4exp_idx_score4_m`
/// (fp32 q split into bf16 terms, exact residuals, fp32 accumulation; not bitwise vs v2). `1` = variant 22 (2 terms,
/// 2 tokens per work item); 21 / 31 also valid. 0 / unset = off. Needs the v2 path. Read once.
fn idx_dpas_variant() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("LAIATH_Q4M_IDX_DPAS").ok().as_deref() {
        None | Some("") | Some("0") => 0,
        Some("1") => 22,
        Some(x) => x.parse().unwrap_or(0),
    })
}

/// `LAIATH_Q4M_IDX_CMP=<v>` (diagnostic, q4m_dec I4): per prefill sub-batch also run score2 + select2 and
/// score4(v) + select2 into private buffers, copy both to the host (sync) and print the top-group set agreement
/// (`IDXCMP` lines): rows that differ, flipped groups, and the largest relative score gap of a flipped group to the
/// row's k-th score (near-tie check). Does not change what the model uses.
fn idx_cmp_variant() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_IDX_CMP").ok().and_then(|x| x.parse().ok()).unwrap_or(0))
}

#[allow(clippy::too_many_arguments)]
fn idx_cmp(gpu: &GpuDevice, layer_idx: usize, q: *const f32, idx_ro: *const u16, bt: *const i32, n_blocks: i32, page_i: i32,
           p0: usize, mi: usize, top_g: i32, ld_s: usize, ld_sel: usize, v: i32) -> Result<()> {
    let sa = gpu.alloc::<f32>(mi * ld_s)?;
    let sb = gpu.alloc::<f32>(mi * ld_s)?;
    let la = gpu.alloc::<i32>(mi * ld_sel)?;
    let lb = gpu.alloc::<i32>(mi * ld_sel)?;
    unsafe {
        check_rc("cmp score2", k6::laiath_qwen4exp_idx_score2_m(q, idx_ro, bt, 0, n_blocks, page_i, p0 as i32, mi as i32,
            sa.as_mut_ptr(), ld_s as i32))?;
        check_rc("cmp score4", k6::laiath_qwen4exp_idx_score4_m(q, idx_ro, bt, 0, n_blocks, page_i, p0 as i32, mi as i32,
            sb.as_mut_ptr(), ld_s as i32, v))?;
        check_rc("cmp sel a", k6::laiath_qwen4exp_idx_select2_m(sa.as_ptr(), ld_s as i32, p0 as i32, mi as i32, top_g,
            la.as_mut_ptr(), ld_sel as i32))?;
        check_rc("cmp sel b", k6::laiath_qwen4exp_idx_select2_m(sb.as_ptr(), ld_s as i32, p0 as i32, mi as i32, top_g,
            lb.as_mut_ptr(), ld_sel as i32))?;
    }
    gpu.sync();
    let (mut ha, mut hb) = (vec![0f32; mi * ld_s], vec![0f32; mi * ld_s]);
    let (mut ga, mut gb) = (vec![0i32; mi * ld_sel], vec![0i32; mi * ld_sel]);
    sa.copy_to_host(&mut ha)?;
    sb.copy_to_host(&mut hb)?;
    la.copy_to_host(&mut ga)?;
    lb.copy_to_host(&mut gb)?;
    let k = top_g as usize;
    let (mut rows, mut rows_diff, mut flips, mut max_row) = (0usize, 0usize, 0usize, 0usize);
    let (mut max_gap, mut max_rel) = (0f64, 0f64);
    for t in 0..mi {
        let nv = (p0 + t + 1) / KPOOL;
        let (ra, rb) = (&ha[t * ld_s..t * ld_s + nv], &hb[t * ld_s..t * ld_s + nv]);
        let mx = ra.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30) as f64;
        for g in 0..nv {
            max_rel = max_rel.max((ra[g] as f64 - rb[g] as f64).abs() / mx);
        }
        if nv <= k {
            continue;
        }
        rows += 1;
        let mut a: Vec<i32> = (0..k).map(|i| ga[t * ld_sel + 4 * i] / 4).collect();
        let mut b: Vec<i32> = (0..k).map(|i| gb[t * ld_sel + 4 * i] / 4).collect();
        a.sort_unstable();
        b.sort_unstable();
        let thr = a.iter().map(|&g| ra[g as usize]).fold(f32::INFINITY, f32::min) as f64;
        let d: Vec<i32> = a.iter().copied().filter(|x| b.binary_search(x).is_err()).collect();
        if !d.is_empty() {
            rows_diff += 1;
            flips += d.len();
            max_row = max_row.max(d.len());
            for &g in &d {
                max_gap = max_gap.max((ra[g as usize] as f64 - thr).abs() / thr.abs().max(1e-30));
            }
        }
    }
    eprintln!("IDXCMP L{layer_idx} p0={p0} m={mi} v{v}: rows {rows} rows_diff {rows_diff} flips {flips} max_row_flips {max_row} \
               max_flip_gap_rel {max_gap:.3e} max_score_rel {max_rel:.3e}");
    Ok(())
}

/// Q8_0 SOA (fp16 scales, i8 values) of a projection, in either layout the prefill dispatcher accepts.
fn q8_0_soa(
    dtype: u32,
    kq: &Option<crate::model::weights::KQuantSoa>,
    soa: &Option<(laiath_kernels::gpu::DeviceView<u8>, laiath_kernels::gpu::DeviceView<u8>)>,
) -> Option<(*const u16, *const i8)> {
    if dtype != 8 {
        return None;
    }
    match (kq, soa) {
        (Some(crate::model::weights::KQuantSoa::Q8_0 { scales, values }), _) => {
            Some((scales.as_ptr() as *const u16, values.as_ptr() as *const i8))
        }
        (None, Some((scales, values))) => Some((scales.as_ptr() as *const u16, values.as_ptr() as *const i8)),
        _ => None,
    }
}

fn ensure_f32(slot: &mut Option<DeviceBuffer<f32>>, gpu: &GpuDevice, n: usize) -> Result<()> {
    if !slot.as_ref().is_some_and(|b| b.len() >= n) {
        *slot = None;
        *slot = Some(gpu.alloc::<f32>(n)?);
    }
    Ok(())
}

fn ensure_u16(slot: &mut Option<DeviceBuffer<u16>>, gpu: &GpuDevice, n: usize) -> Result<()> {
    if !slot.as_ref().is_some_and(|b| b.len() >= n) {
        *slot = None;
        *slot = Some(gpu.alloc::<u16>(n)?);
    }
    Ok(())
}

/// Device bytes of the attention scratch of one Qwen4 offload session for `max_ctx`: the decode base
/// (`ia_scratch` f32 + `ia_ctr` u32), the prefill instance for `m_cap` chunk rows and its sub-batch
/// (`idx_prefill_rows` capped at `m_cap`, as `fa_indexer_prefill_with`), and for `mtp_rows = Some(r)` the MTP-verify
/// part. Verify case: `idx_attn_mrow_rows` allocates the separate `mrow` instance (f32 + u32 tickets, sized by
/// `max_ctx`, live next to `pf`), added in full; a verify chunk that falls back to `fa_indexer_prefill_with`
/// regrows the same `pf` instance, so `pf` is sized for `max(m_cap, r)` rows (the larger of the two).
pub(crate) fn attn_pf_bytes(
    kv: &Qwen4MoeKv, max_ctx: usize, hidden: usize, m_cap: usize, mtp_rows: Option<usize>,
) -> u64 {
    let sz = kv.attn_scratch_sizes(max_ctx);
    let pf_rows = m_cap.max(mtp_rows.unwrap_or(0));
    let legacy = fa_prefill_legacy();
    let ld_mask = kd1::fa_prefill_mask_words(max_ctx);
    let sub = if legacy {
        kv.idx_prefill_rows(max_ctx, IDX_SCRATCH_BUDGET_BYTES)
    } else {
        fa_prefill_sub_rows(sz.ld_s, sz.ld_sel, ld_mask, IDX_SCRATCH_BUDGET_BYTES)
    }
    .min(pf_rows);
    let pf = Qwen4MoeAttnPrefillScratch::bytes(kv, sz.ld_s, sz.ld_sel, ld_mask, pf_rows, sub, legacy);
    let (ia_f32, ia_u32) = kd1::idx_attn_decode_scratch(max_ctx);
    let mut total = pf + (ia_f32 as u64 + ia_u32 as u64) * 4;
    if mtp_rows.is_some() {
        let (nf, nu) = kd1::idx_attn_mrow_scratch(max_ctx);
        total += (nf as u64 + nu as u64) * 4;
    }
    // FA glue buffers (`fa_forward_prefill`): bf16 normed hidden `[rows, hidden]`, bf16 gated attention
    // `[rows, q_row]` (head_dim 256 is a glue precondition) and, with the pair GEMM, f32 k and v rows `[2 rows, 512]`.
    if fa_glue_enabled() && !legacy {
        let rows = pf_rows as u64;
        total += rows * hidden as u64 * 2 + rows * (kv.n_q_heads as u64 * 256) * 2;
        if crate::model::forward::qwen4moe_moe::pair_gemm_enabled() {
            total += 2 * rows * KV_STRIDE as u64 * 4;
        }
    }
    total
}

/// Sub-batch scratch budget of the prefill indexer (64 MiB, as the Flash Next default).
const IDX_SCRATCH_BUDGET_BYTES: usize = 64 << 20;

/// `LAIATH_Q4M_FA_PREFILL_LEGACY=1`: prefill attention through the decode-shaped `sparse_fa_m` on every
/// row (the pre-12-08 path, A/B reference). Default: `laiath_qwen4moe_fa_prefill` (dense causal rows
/// without score / select, group-masked rows with them). Read once.
fn fa_prefill_legacy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_FA_PREFILL_LEGACY").is_ok_and(|v| v == "1"))
}

/// Sparse-row sub-batch of the prefill FA path: the largest multiple of 4 (>= 4) whose scores, cell
/// list and group mask fit `budget_bytes` (no split-K scratch on this path).
fn fa_prefill_sub_rows(ld_s: usize, ld_sel: usize, ld_mask: usize, budget_bytes: usize) -> usize {
    ((budget_bytes / ((ld_s + ld_sel + ld_mask) * 4)) / 4 * 4).max(4)
}

impl Qwen4MoeAttnScratch {
    fn alloc(gpu: &GpuDevice, max_ctx: usize, kv: Qwen4MoeKv) -> Result<Self> {
        let sz = kv.attn_scratch_sizes(max_ctx);
        // The decode scores region scales with max_ctx (max_ctx / 4 groups), as ld_s of the chain did.
        let (ia_f32, ia_u32) = kd1::idx_attn_decode_scratch(max_ctx);
        let ia_ctr = gpu.alloc::<u32>(ia_u32)?;
        ia_ctr.copy_from_host(&vec![0u32; ia_u32])?;
        Ok(Self {
            ia_scratch: gpu.alloc::<f32>(ia_f32)?,
            ia_ctr,
            max_ctx,
            ld_s: sz.ld_s,
            ld_sel: sz.ld_sel,
            kv,
            pf: None,
            mrow: None,
            glue_x: None,
            glue_o: None,
            glue_kv: None,
            vrow: None,
            sp_plan: None,
        })
    }

    /// Allocate on first use; re-allocate when `max_ctx` grows or the model numbers differ.
    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, max_ctx: usize, kv: Qwen4MoeKv) -> Result<()> {
        if slot.as_ref().is_some_and(|s| s.max_ctx >= max_ctx && s.kv == kv) {
            return Ok(());
        }
        *slot = Some(Self::alloc(gpu, max_ctx, kv)?);
        Ok(())
    }
}

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe {op} failed rc={rc}");
    }
    Ok(())
}

/// `LAIATH_QWEN4MOE_FA_GLUE_FUSED` (read once): `0` keeps the five-launch decode glue (split, rope Q, rope K,
/// K write, V write) instead of `laiath_qwen4moe_fa_decode_glue` (no-idx mode; the idx key write is inside
/// `laiath_qwen4moe_idx_attn_decode` on both paths).
pub(crate) fn fa_glue_fused_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_QWEN4MOE_FA_GLUE_FUSED").map_or(true, |v| v != "0"))
}

/// Whether `fa_forward_kv_only_qwen` would take, at seq 1, exactly the arm `fa_glue_decode` reproduces:
/// no separate attn_gate, no Hadamard rotation, bf16-in Q+gate projection, the fused Q8_0/Q8_0 K/V
/// projection, head_dim 256, n_rot 64, n_kv * head_dim = 512.
pub(crate) fn fa_glue_eligible(fa: &crate::model::weights::FaWeights, weights: &ModelWeights, buf: &ScratchBuffers) -> bool {
    use crate::model::utils::{fa_kv_decode_pair, has_bf16_matvec_input, kq_kind, KvPair};
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return false;
    }
    let (n_kv, head_dim) = (weights.n_kv_heads, weights.head_dim);
    if (head_dim, weights.config.rope.fa.dim_count as usize) != kd1::FA_DECODE_GLUE_SHAPE
        || n_kv * head_dim != KV_STRIDE as usize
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

/// Fused decode glue of one FA layer (caller checked [`fa_glue_eligible`]).
/// Issues the Q+gate and fused K/V projections of `fa_forward_kv_only_qwen` (seq 1), then
/// `laiath_qwen4moe_fa_decode_glue` in its no-idx mode (split, norm/RoPE Q and K, bf16 K/V row(pos)).
/// Leaves `fa_q`, `fa_gate`, `fa_k`, `fa_v` and the K/V pools as the unfused path (projection + norm/RoPE +
/// two K/V writes) does; the indexer group stays with `laiath_qwen4moe_idx_attn_decode`.
#[allow(clippy::too_many_arguments)]
fn fa_glue_decode(
    fa: &crate::model::weights::FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    k_mut: *mut u16,
    v_mut: *mut u16,
    bt: *const i32,
    n_blocks: i32,
    page_i: i32,
    pos_i: i32,
) -> Result<()> {
    use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
    FA_Q_BF16.with(|c| c.set(false));
    FA_OUT_BF16.with(|c| c.set(false));
    let hidden = weights.hidden_size;
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let qg_dim = n_heads * head_dim * 2;
    let kv_dim = n_kv * head_dim;
    let bf16_ptr = buf.scratch_bf16.as_ref().expect("fa_glue_eligible: scratch_bf16").as_ptr();

    // Q+gate projection (bf16 in), as fa_forward_kv_only_qwen at seq 1.
    let rc = unsafe {
        crate::model::utils::quant_matvec_bf16in(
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

/// The paged KV pools of one FA layer: raw device pointers into the shared backing plus the block table.
/// Built from `gc` for a layer of `weights.layers`, or by a caller for a layer outside it (the MTP block).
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
    /// Rows of the K and V pools (`min(len) / KV_STRIDE`), the `pool_rows` bound of `laiath_qwen4moe_idx_attn_decode`.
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

    /// The slot of `layer_idx` as today's decode / prefill read it from `gc`.
    pub(crate) fn from_gc(layer_idx: usize, gc: &'a GpuSessionCache) -> Result<Self> {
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
            (backing.k[fa_idx].len().min(backing.v[fa_idx].len()) / KV_STRIDE as usize) as i32))
    }
}

/// One FA-layer step at position `pos`. Input: `buf.scratch` = normed (hc-down) hidden, `buf.positions` set.
/// Output: `buf.attn_out` (f32; the bf16 mirror is the caller's, as in the Flash Next decode).
pub(crate) fn fa_indexer_decode(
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

/// [`fa_indexer_decode`] on an explicit layer and KV slot (`layer_idx` only labels errors).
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
    if n_kv * head_dim != KV_STRIDE as usize {
        bail!("qwen4moe layer {layer_idx}: n_kv {n_kv} x head_dim {head_dim} != kv stride {KV_STRIDE}");
    }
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
            elementwise::laiath_kv_write_pos_bf16_paged(k_mut, bt, 0, n_blocks, page_i, pos_i, KV_STRIDE, buf.fa_k.as_ptr())
        };
        check_rc("K write", rc)?;
        let rc = unsafe {
            elementwise::laiath_kv_write_pos_bf16_paged(v_mut, bt, 0, n_blocks, page_i, pos_i, KV_STRIDE, buf.fa_v.as_ptr())
        };
        check_rc("V write", rc)?;
    }

    // A model shape or max_ctx the fused decode kernel cannot serve fails here, at scratch-ensure time (before
    // the first decoded token of a context this size), naming the layer and the op, never as rc -4 mid-generation.
    // (A few integer compares; checked on every call because the prefill twin may have ensured the scratch.)
    if let Some(why) = kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim,
                                                        kv.top_k / KPOOL) {
        bail!("qwen4moe layer {layer_idx}: idx_attn_decode cannot serve max_ctx {max_ctx}: {why}");
    }
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let s = buf.qwen4moe_attn.as_ref().expect("qwen4moe_attn ensured");

    // (4)-(5) indexer q/k bf16 matvecs, kwrite_pool, q_prep, score, select and sparse FA (GQA 8) + combine in
    // one call of four launches (`laiath_qwen4moe_idx_attn_decode`), reading the weight / KV / index pools in place.
    // The scratch holds the scores of max_ctx / 4 groups (`idx_attn_decode_scratch(max_ctx)`) and pos < max_ctx.
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let rc = unsafe {
        kd1::laiath_qwen4moe_idx_attn_decode(
            buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16, iq_norm.as_ptr(),
            ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, buf.fa_q.as_ptr(), k_ro, v_ro, KV_STRIDE, pool_rows,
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

/// Batched twin of [`fa_indexer_decode`] for `m` prompt rows at `[pos_start, pos_start + m)` (WP5, plan §7.5).
/// Input: `buf.scratch` = normed hidden `[m, hidden]`, `buf.positions` set for the m rows. Output as the decode.
/// Raw K/V and the indexer q/k are produced for all m rows; the index write, q_prep, score, select and sparse FA
/// then run in sub-batches of `idx_prefill_rows` rows in position order, so each row sees what decode sees.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_prefill(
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
        bail!("qwen4moe layer {layer_idx}: fa_indexer_prefill with m == 0");
    }
    let layer = &weights.layers[layer_idx];
    let slot = KvSlot::from_gc(layer_idx, gc)?;
    fa_indexer_prefill_with(weights, layer, layer_idx, slot, pos_start, m, max_ctx, kv, buf, gpu)
}

/// [`fa_indexer_prefill`] on an explicit layer and KV slot (`layer_idx` only labels errors).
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
        bail!("qwen4moe layer {layer_idx}: fa_indexer_prefill with m == 0");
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
    if n_kv * head_dim != KV_STRIDE as usize {
        bail!("qwen4moe layer {layer_idx}: n_kv {n_kv} x head_dim {head_dim} != kv stride {KV_STRIDE}");
    }
    let KvSlot { k_mut, v_mut, k_ro, v_ro, idx_mut, idx_ro, block_table: bt, pool_rows, .. } = slot;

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
    // Glue path (default): all four projections Q8_0, interleaved q+gate (no separate attn_gate), `prefill_onednn_rows(m)`
    // (the chain's oneDNN prefill arm: m > 64, or m >= LAIATH_QWEN4_SMALLM_ONEDNN in a small-m prefill scope),
    // head_dim 256 / n_rot 64. One RNE bf16 staging of the normed hidden feeds the
    // q+gate / k / v GEMMs (bf16-in pgq entry = the f32-in entry minus its own staging) and the indexer GEMMs.
    let n_heads_w = weights.n_heads;
    let rope_fa = weights.config.rope.fa;
    let q8 = [
        q8_0_soa(fa.attn_q_dtype, &fa.attn_q_kq_soa, &fa.attn_q_soa),
        q8_0_soa(fa.attn_k_dtype, &fa.attn_k_kq_soa, &fa.attn_k_soa),
        q8_0_soa(fa.attn_v_dtype, &fa.attn_v_kq_soa, &fa.attn_v_soa),
        q8_0_soa(fa.attn_output_dtype, &fa.attn_output_kq_soa, &fa.attn_output_soa),
    ];
    let glue = fa_glue_enabled()
        && !fa_prefill_legacy()
        && crate::model::utils::prefill_onednn_rows(m)
        && fa.attn_gate.is_none()
        && q8.iter().all(|x| x.is_some())
        && head_dim == 256
        && rope_fa.dim_count == 64
        && n_heads_w == kv.n_q_heads
        && (m * hidden) % 16 == 0;
    let mut glue_xb: Option<*const u16> = None;
    // Raw k / v rows of this chunk: buf.fa_k / fa_v, or the glue pair buffer (one allocation, k then v).
    let mut kv_ptrs: (*mut f32, *mut f32) = (buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr());
    // v2 + glue: q goes to the FA kernel as RNE bf16 (gate fused in its epilogue), written into fa_q's storage.
    let q_b16 = glue && fa_v2_enabled();
    if glue {
        Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
        let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
        ensure_u16(&mut base.glue_x, gpu, m * hidden)?;
        ensure_u16(&mut base.glue_o, gpu, m * q_row)?;
        let xb = base.glue_x.as_ref().unwrap().as_mut_ptr();
        let kv_pair = crate::model::forward::qwen4moe_moe::pair_gemm_enabled();
        if kv_pair {
            let n = m * KV_STRIDE as usize;
            ensure_f32(&mut base.glue_kv, gpu, 2 * n)?;
            let p = base.glue_kv.as_ref().unwrap().as_mut_ptr();
            kv_ptrs = (p, unsafe { p.add(n) });
        }
        let rc = unsafe { kd1::laiath_qwen4moe_f32_to_bf16_rne(buf.scratch.as_ptr(), xb, (m * hidden) as i64) };
        check_rc("glue x bf16", rc)?;
        glue_xb = Some(xb as *const u16);
        let (mi, hi) = (m as i32, hidden as i32);
        let proj = |sv: (*const u16, *const i8), out: *mut f32, n: usize, what: &str| -> Result<()> {
            let rc = unsafe {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0(
                    sv.0, sv.1, xb as *const u16, out, mi, n as i32, hi, 0)
            };
            check_rc(what, rc)
        };
        proj(q8[0].unwrap(), buf.fa_q_gate.as_mut_ptr(), 2 * q_row, "glue q+gate proj")?;
        // k / v as one batched pair GEMM when fa_v lies >= m rows after fa_k (bit-identical; rc -5 -> two calls).
        let (kq, vq) = (q8[1].unwrap(), q8[2].unwrap());
        let rc = if kv_pair {
            unsafe {
                laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0_pair(
                    kq.0, kq.1, vq.0, vq.1, xb as *const u16, kv_ptrs.0, kv_ptrs.1, mi, KV_STRIDE as i32, hi)
            }
        } else {
            -5
        };
        if rc == -5 {
            proj(kq, kv_ptrs.0, KV_STRIDE as usize, "glue k proj")?;
            proj(vq, kv_ptrs.1, KV_STRIDE as usize, "glue v proj")?;
        } else {
            check_rc("glue k+v pair proj", rc)?;
        }
        let rc = unsafe {
            if q_b16 {
                kd1::laiath_qwen4moe_fa_q_rmsrope_qg_bf16(
                    buf.fa_q_gate.as_ptr(), fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                    buf.fa_q.as_mut_ptr() as *mut u16, mi, n_heads_w as i32, head_dim as i32, rope_fa.dim_count as i32,
                    rope_fa.theta_base, 1e-6)
            } else {
                kd1::laiath_qwen4moe_fa_q_rmsrope_qg(
                    buf.fa_q_gate.as_ptr(), fa.attn_q_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                    buf.fa_q.as_mut_ptr(), mi, n_heads_w as i32, head_dim as i32, rope_fa.dim_count as i32,
                    rope_fa.theta_base, 1e-6)
            }
        };
        check_rc("glue q rms+rope", rc)?;
        let rc = unsafe {
            elementwise::laiath_rms_norm_rope_neox_per_head_mrope(
                kv_ptrs.0 as *const f32, fa.attn_k_norm.as_ptr(), buf.positions.as_ptr(), buf.mrope_section.as_ptr(),
                kv_ptrs.0, mi, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32,
                rope_fa.theta_base, 1e-6)
        };
        check_rc("glue k rms+rope", rc)?;
        crate::model::layers::attention::FA_Q_BF16.with(|c| c.set(false));
    } else {
        if !fa_qkv_q8_mrow(fa, weights, buf, m)? {
            // The per-row Q8 projection loop of `fa_forward_kv_only` (one launch per row and projection).
            super::qwen4moe_verify_rule::note_scoped_rowloop("fa_forward_kv_only_rows", m);
            fa_forward_kv_only(fa, weights, buf, m, gpu)?;
        }
        if crate::model::layers::attention::FA_Q_BF16.with(|c| c.get()) {
            bail!("qwen4moe layer {layer_idx}: fa_forward_kv_only produced bf16 fa_q (m={m}); sparse FA needs f32 q");
        }
    }

    // (3) raw K/V of the m rows into the paged bf16 pool.
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            k_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, kv_ptrs.0 as *const f32)
    };
    check_rc("K write m", rc)?;
    let rc = unsafe {
        elementwise::laiath_kv_write_pos_bf16_paged_m(
            v_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, kv_ptrs.1 as *const f32)
    };
    check_rc("V write m", rc)?;

    // Scratch: base as the decode, then the m-row `pf` (realloc only on a larger m / sub-batch).
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    let legacy = fa_prefill_legacy();
    let sub_rows = if legacy {
        kv.idx_prefill_rows(max_ctx, IDX_SCRATCH_BUDGET_BYTES)
    } else {
        fa_prefill_sub_rows(base.ld_s, base.ld_sel, kd1::fa_prefill_mask_words(base.max_ctx), IDX_SCRATCH_BUDGET_BYTES)
    }
    .min(m);
    if !base.pf.as_ref().is_some_and(|p| p.m_cap >= m && p.sub_rows >= sub_rows && p.legacy == legacy) {
        let m_cap = base.pf.as_ref().map_or(m, |p| p.m_cap.max(m));
        let sub = base.pf.as_ref().map_or(sub_rows, |p| p.sub_rows.max(sub_rows));
        base.pf = None;
        base.pf = Some(Qwen4MoeAttnPrefillScratch::alloc(gpu, base, m_cap, sub, legacy)?);
    }
    let sparse = !legacy && fa_v2_enabled() && fa_sparse_enabled() && kv.n_q_heads == 8 * n_kv;
    if sparse {
        let pf = base.pf.as_ref().expect("pf ensured");
        let need = pf.sub_rows.div_ceil(16) * kd1::fa_sp_plan_stride(pf.ld_mask);
        if !base.sp_plan.as_ref().is_some_and(|b| b.len() >= need) {
            base.sp_plan = None;
            base.sp_plan = Some(gpu.alloc::<u32>(need)?);
        }
    }
    let sp_plan: *mut u32 = base.sp_plan.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
    let (ld_s, ld_sel) = (base.ld_s, base.ld_sel);
    let s = base.pf.as_ref().expect("pf ensured");

    // (4) K4: indexer q [m, 512] and k [m, 128] (BF16 weights) from the same input as decode. Glue path with
    // m >= grain: the same grain tiles on the staged bf16 input (no per-tile staging).
    let glue_x = glue_xb;
    let g = crate::model::utils::IQ_GEMM_GRAIN;
    let idx_bf16 = glue_x.is_some() && m >= g as usize && {
        let xb = glue_x.unwrap();
        let rq = unsafe {
            kd1::laiath_qwen4moe_bf16w_gemm_bf16in(
                iq_w.as_ptr() as *const u16, xb, s.q.as_mut_ptr(), m as i32, IDX_Q_DIM as i32, hidden as i32, g)
        };
        let rk = if rq == 0 {
            unsafe {
                kd1::laiath_qwen4moe_bf16w_gemm_bf16in(
                    ik_w.as_ptr() as *const u16, xb, s.k_raw.as_mut_ptr(), m as i32, IDX_K_DIM as i32, hidden as i32, g)
            }
        } else {
            rq
        };
        if rk < 0 && rk != -4 {
            check_rc("glue indexer bf16in", rk)?;
        }
        rq == 0 && rk == 0
    };
    if !idx_bf16 {
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_g(
            DTYPE_BF16, iq_w.as_ptr(), &None, buf.scratch.as_ptr(), s.q.as_mut_ptr(),
            m as i32, IDX_Q_DIM as i32, hidden as i32, crate::model::utils::IQ_GEMM_GRAIN)
    };
    check_rc("indexer q matvec m", rc)?;
    let rc = unsafe {
        crate::model::utils::quant_matvec_batched_g(
            DTYPE_BF16, ik_w.as_ptr(), &None, buf.scratch.as_ptr(), s.k_raw.as_mut_ptr(),
            m as i32, IDX_K_DIM as i32, hidden as i32, crate::model::utils::IQ_GEMM_GRAIN)
    };
    check_rc("indexer k matvec m", rc)?;
    }

    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    if !legacy {
        // (5a) indexer keys (raw + pooled) of all m rows: later rows and decode read them. The pooling
        // launch follows the raw-key launch on the in-order queue, so in-chunk group members are present.
        let rc = unsafe {
            k6::laiath_qwen4exp_idx_kwrite_pool_m(
                idx_mut, bt, 0, n_blocks, page_i, pos_start as i32, m as i32, s.k_raw.as_ptr(), ik_norm.as_ptr(),
                IDX_N_ROT, freq_base, IDX_EPS)
        };
        check_rc("idx_kwrite_pool_m", rc)?;
        // (5b) rows with p <= 4 * top_g + 2 select every cell 0..=p (idx_select_m keeps all groups while
        // n_vis <= top_g, plus the tail): dense causal FA, no score / select.
        let n_dense = kd1::fa_prefill_dense_rows(pos_start, m, top_g as usize);
        // Dense rows go to their own launch in whole 128-row Q tiles; a remainder (< 128 rows, e.g. the
        // 3 rows p = 2048..2050 of the 2nd 4K chunk) rides in the first masked launch as its unmasked
        // leading rows (mask_row0) instead of a separate under-filled launch.
        let v2 = fa_v2_enabled();
        // v2: all m rows in the last launch when the masked rows fit one sub-batch (the 4K shapes); gate fused
        // into the epilogue on the glue path (writes glue_o bf16, fa_out untouched).
        let one = v2 && m.saturating_sub(n_dense) <= sub_rows;
        let d0 = if one { 0 } else if n_dense < m { n_dense / 128 * 128 } else { m };
        let gate_o: Option<*mut u16> = if v2 && glue {
            base.glue_o.as_ref().map(|b| b.as_mut_ptr())
        } else {
            None
        };
        let fa_qg = buf.fa_q_gate.as_ptr();
        let fa_q0 = buf.fa_q.as_ptr();
        debug_assert_eq!(gate_o.is_some(), q_b16);
        let fa2 = |q: *const f32, ps: usize, rows: usize, mask: *const u32, ld_mask: usize, mr0: usize, r: usize,
                   out: *mut f32|
         -> i32 {
            let _ = q;
            // rows from `r`: q f32, or bf16 in fa_q's storage on the gated path
            let (g, ob, qp) = match gate_o {
                Some(o) => unsafe {
                    (fa_qg.add(r * 2 * q_row), o.add(r * q_row), (fa_q0 as *const u16).add(r * q_row) as *const f32)
                },
                None => (std::ptr::null(), std::ptr::null_mut(), unsafe { fa_q0.add(r * q_row) }),
            };
            unsafe {
                kd1::laiath_qwen4moe_fa_prefill2(
                    qp, k_ro, v_ro, bt, n_blocks, page_i, KV_STRIDE, pool_rows, ps as i32, rows as i32,
                    kv.n_q_heads as i32, n_kv as i32, scale, mask, ld_mask as i32, mr0 as i32, out, g, ob)
            }
        };
        if one && n_dense >= m {
            check_rc("fa_prefill2 dense", fa2(buf.fa_q.as_ptr(), pos_start, m, std::ptr::null(), 0, 0, 0,
                buf.fa_out.as_mut_ptr()))?;
        }
        if v2 && d0 > 0 {
            check_rc("fa_prefill2 dense", fa2(buf.fa_q.as_ptr(), pos_start, d0, std::ptr::null(), 0, 0, 0,
                buf.fa_out.as_mut_ptr()))?;
        } else if d0 > 0 {
            let rc = unsafe {
                kd1::laiath_qwen4moe_fa_prefill(
                    buf.fa_q.as_ptr(), k_ro, v_ro, bt, n_blocks, page_i, KV_STRIDE, pool_rows,
                    pos_start as i32, d0 as i32, kv.n_q_heads as i32, n_kv as i32, scale,
                    std::ptr::null(), 0, 0, buf.fa_out.as_mut_ptr())
            };
            check_rc("fa_prefill dense", rc)?;
        }
        // (5c) the other rows: q_prep, score, select, group mask, masked FA per sub-batch.
        let mut r0 = n_dense;
        let mut fs = d0;
        super::qwen4moe_verify_rule::note_scoped_rowloop("fa_indexer_prefill_sub_batches", m.saturating_sub(r0).div_ceil(sub_rows));
        while r0 < m {
            debug_assert!(!one || r0 == n_dense);
            let mi = sub_rows.min(m - r0);
            let (mi_i, p0) = (mi as i32, (pos_start + r0) as i32);
            let q = unsafe { s.q.as_mut_ptr().add(r0 * IDX_Q_DIM) };
            let rc = unsafe {
                k6::laiath_qwen4exp_idx_q_prep_m(q, iq_norm.as_ptr(), p0, mi_i, IDX_N_ROT, freq_base, IDX_EPS)
            };
            check_rc("idx_q_prep_m", rc)?;
            let idx2 = idx_v2_enabled();
            let idx_dp = idx_dpas_variant();
            let rc = unsafe {
                if idx2 && idx_dp > 0 {
                    k6::laiath_qwen4exp_idx_score4_m(
                        q as *const f32, idx_ro, bt, 0, n_blocks, page_i, p0, mi_i, s.scores.as_mut_ptr(), ld_s as i32, idx_dp)
                } else if idx2 && idx_v3_enabled() {
                    k6::laiath_qwen4exp_idx_score3_m(
                        q as *const f32, idx_ro, bt, 0, n_blocks, page_i, p0, mi_i, s.scores.as_mut_ptr(), ld_s as i32)
                } else if idx2 {
                    k6::laiath_qwen4exp_idx_score2_m(
                        q as *const f32, idx_ro, bt, 0, n_blocks, page_i, p0, mi_i, s.scores.as_mut_ptr(), ld_s as i32)
                } else {
                    k6::laiath_qwen4exp_idx_score_m(
                        q as *const f32, idx_ro, bt, 0, n_blocks, page_i, p0, mi_i, s.scores.as_mut_ptr(), ld_s as i32)
                }
            };
            check_rc("idx_score_m", rc)?;
            let rc = unsafe {
                if idx2 {
                    k6::laiath_qwen4exp_idx_select2_m(
                        s.scores.as_ptr(), ld_s as i32, p0, mi_i, top_g, s.sel.as_mut_ptr(), ld_sel as i32)
                } else {
                    k6::laiath_qwen4exp_idx_select_m(
                        s.scores.as_ptr(), ld_s as i32, p0, mi_i, top_g, s.sel.as_mut_ptr(), ld_sel as i32)
                }
            };
            check_rc("idx_select_m", rc)?;
            if idx_cmp_variant() > 0 {
                idx_cmp(gpu, layer_idx, q as *const f32, idx_ro, bt, n_blocks, page_i, p0 as usize, mi, top_g, ld_s, ld_sel,
                    idx_cmp_variant())?;
            }
            let rc = unsafe {
                kd1::laiath_qwen4moe_sel_group_mask_m(
                    s.sel.as_ptr(), ld_sel as i32, p0, mi_i, top_g, s.mask.as_mut_ptr(), s.ld_mask as i32)
            };
            check_rc("sel_group_mask_m", rc)?;
            if fa_skip_stats_enabled() {
                fa_skip_stats(&s.mask, s.ld_mask, pos_start + fs, r0 - fs, r0 + mi - fs);
            }
            // FA rows [fs, r0 + mi): rows [fs, r0) are dense leftovers (unmasked), mask row 0 = row r0.
            let fa_q = unsafe { buf.fa_q.as_ptr().add(fs * q_row) };
            let fa_out = unsafe { buf.fa_out.as_mut_ptr().add(fs * out_row) };
            let rc = if sparse {
                let rc = if r0 > fs {
                    fa2(fa_q, pos_start + fs, r0 - fs, std::ptr::null(), 0, 0, fs, fa_out)
                } else {
                    0
                };
                if rc != 0 {
                    rc
                } else {
                    let (g, ob, qp, o) = match gate_o {
                        Some(o) => unsafe {
                            (fa_qg.add(r0 * 2 * q_row), o.add(r0 * q_row), (fa_q0 as *const u16).add(r0 * q_row) as *const f32,
                             std::ptr::null_mut())
                        },
                        None => unsafe {
                            (std::ptr::null(), std::ptr::null_mut(), fa_q0.add(r0 * q_row), buf.fa_out.as_mut_ptr().add(r0 * out_row))
                        },
                    };
                    unsafe {
                        kd1::laiath_qwen4moe_fa_prefill_sp(
                            qp, k_ro, v_ro, bt, n_blocks, page_i, KV_STRIDE, pool_rows, (pos_start + r0) as i32, mi as i32,
                            kv.n_q_heads as i32, n_kv as i32, scale, s.mask.as_ptr(), s.ld_mask as i32, sp_plan, o, g, ob)
                    }
                }
            } else if v2 {
                fa2(fa_q, pos_start + fs, r0 + mi - fs, s.mask.as_ptr(), s.ld_mask, r0 - fs, fs, fa_out)
            } else {
                unsafe {
                    kd1::laiath_qwen4moe_fa_prefill(
                        fa_q, k_ro, v_ro, bt, n_blocks, page_i, KV_STRIDE, pool_rows, (pos_start + fs) as i32,
                        (r0 + mi - fs) as i32, kv.n_q_heads as i32, n_kv as i32, scale, s.mask.as_ptr(),
                        s.ld_mask as i32, (r0 - fs) as i32, fa_out)
                }
            };
            check_rc("fa_prefill masked", rc)?;
            r0 += mi;
            fs = r0;
        }
    }

    // (5) legacy: K6 per sub-batch, in position order; E3 sparse FA at GQA 8.
    let mut r0 = if legacy { 0usize } else { m };
    super::qwen4moe_verify_rule::note_scoped_rowloop("fa_indexer_prefill_sub_batches", (m - r0).div_ceil(sub_rows));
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
                fa_q, k_ro, v_ro, bt, 0, n_blocks, page_i, KV_STRIDE,
                s.sel.as_ptr(), ld_sel as i32, p0, mi_i, top_g, kv.n_q_heads as i32, n_kv as i32, scale,
                fa_out, s.part_acc.as_mut_ptr(), s.part_ml.as_mut_ptr())
        };
        check_rc("sparse_fa_m", rc)?;
        r0 += mi;
    }

    // (6) log per row in order.
    super::qwen4moe_verify_rule::note_scoped_rowloop("fa_indexer_prefill_with_rows", m);
    for p in pos_start..pos_start + m {
        qwen4moe_kv::note_query(p + 1, kv.top_k);
    }

    // (7) gate + output projection for m rows; always propagate the f32 attn_out.
    if glue {
        let ob = buf.qwen4moe_attn.as_ref().and_then(|b| b.glue_o.as_ref()).expect("glue_o ensured").as_mut_ptr();
        if legacy || !fa_v2_enabled() {
            // v2 (non-legacy) wrote the gated bf16 rows in the FA epilogue.
            let rc = unsafe {
                kd1::laiath_qwen4moe_fa_gate_bf16(buf.fa_out.as_ptr(), buf.fa_q_gate.as_ptr(), ob, (m * n_heads_w) as i32)
            };
            check_rc("glue gate bf16", rc)?;
        }
        let (sc, va) = q8[3].unwrap();
        let rc = unsafe {
            laiath_kernels::onednn::laiath_onednn_prefill_dense_q8_0(
                sc, va, ob as *const u16, buf.attn_out.as_mut_ptr(), m as i32, hidden as i32, q_row as i32, 0)
        };
        check_rc("glue o proj", rc)?;
        return Ok(false);
    }
    fa_apply_gate_and_out(fa, weights, buf, m, gpu, true)
}

/// `LAIATH_Q4M_VERIFY_ATTN_MROW` (read once; default on, `0` disables): the per-row snapshot MTP verify runs the
/// FA-layer indexer group + sparse FA of its m (2..=5) rows in one m-row call (`laiath_qwen4moe_idx_attn_mrow`, row t
/// bit-identical to the AR decode `laiath_qwen4moe_idx_attn_decode` at pos + t) instead of the prefill-shaped chain
/// of [`fa_indexer_prefill`].
pub(crate) fn verify_attn_mrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_ATTN_MROW").map_or(true, |v| v != "0"))
}

/// MTP-verify twin of [`fa_indexer_prefill`] for `m` (2..=5) rows at `[pos_start, pos_start + m)`: steps (1)-(3) and
/// (6)-(7) as the prefill (q/k/v + norm/RoPE of the m rows, raw K/V rows written, gate + out projection), steps
/// (4)-(5) (indexer q/k, index key write + pooling, q_prep, score, select, sparse FA + combine) in one
/// `laiath_qwen4moe_idx_attn_mrow` call whose row t equals the AR decode indexer at pos_start + t.
/// Returns `Ok(false)` without issuing anything when the model / context is outside the m-row kernel (the caller
/// then runs [`fa_indexer_prefill`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_verify_mrow(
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
    if !(2..=kd1::IDX_ATTN_MROW_MAX).contains(&m) || pos_start + m > max_ctx {
        return Ok(false);
    }
    let layer = &weights.layers[layer_idx];
    let Some(fa) = layer.fa.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: FA layer without FaWeights");
    };
    let Some(q4) = layer.qwen4moe.as_ref() else {
        bail!("qwen4moe layer {layer_idx}: no qwen4moe layer weights");
    };
    let n_kv = weights.config.n_kv_heads;
    let head_dim = weights.config.head_dim;
    let hidden = weights.hidden_size;
    let slot = KvSlot::from_gc(layer_idx, gc)?;
    let page = slot.page;
    if page % KPOOL != 0 || n_kv * head_dim != KV_STRIDE as usize {
        return Ok(false);
    }
    if kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL)
        .is_some()
    {
        return Ok(false);
    }
    let KvSlot { k_mut, v_mut, block_table: bt, .. } = slot;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (1) bf16 shadow is canonical when present; the projections and the indexer read f32 `scratch`.
    bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, m * hidden);
    // (2)+(3) with LAIATH_Q4M_VERIFY_SMALLFUSE: the m-row Q8_0 projections, then split + norm/RoPE Q, K + the
    // K/V pool writes in ONE `laiath_qwen4moe_fa_verify_glue` launch (bit-identical to the five launches below).
    let rope_fa = weights.config.rope.fa;
    let glued = verify_smallfuse()
        && m <= kd1::FA_VERIFY_GLUE_M_MAX
        && (head_dim, rope_fa.dim_count as usize) == kd1::FA_DECODE_GLUE_SHAPE
        && fa_qkv_q8_mrow_proj(fa, weights, buf, m)?;
    if glued {
        let rc = unsafe {
            kd1::laiath_qwen4moe_fa_verify_glue(
                m as i32, buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
                buf.fa_k.as_mut_ptr(), buf.fa_v.as_ptr(), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(),
                buf.positions.as_ptr(), buf.mrope_section.as_ptr(), k_mut, v_mut, bt, 0, n_blocks, page_i,
                pos_start as i32, weights.n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32,
                rope_fa.theta_base, 1e-6)
        };
        check_rc("fa_verify_glue", rc)?;
    } else {
        // (2) q/k/v + norm + RoPE for m rows; the sparse FA reads f32 q.
        if !fa_qkv_q8_mrow(fa, weights, buf, m)? {
            fa_forward_kv_only(fa, weights, buf, m, gpu)?;
        }
        if crate::model::layers::attention::FA_Q_BF16.with(|c| c.get()) {
            bail!("qwen4moe layer {layer_idx}: fa_forward_kv_only produced bf16 fa_q (m={m}); sparse FA needs f32 q");
        }
        // (3) raw K/V of the m rows into the paged bf16 pool (before the sparse FA reads the tail cells).
        let rc = unsafe {
            elementwise::laiath_kv_write_pos_bf16_paged_m(
                k_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, buf.fa_k.as_ptr())
        };
        check_rc("K write m", rc)?;
        let rc = unsafe {
            elementwise::laiath_kv_write_pos_bf16_paged_m(
                v_mut, bt, 0, n_blocks, page_i, pos_start as i32, KV_STRIDE, m as i32, buf.fa_v.as_ptr())
        };
        check_rc("V write m", rc)?;
    }

    idx_attn_mrow_rows(layer_idx, q4, slot, pos_start, m, max_ctx, kv, buf, gpu, freq_base, hidden, n_kv, head_dim)?;
    // (7) gate + output projection for m rows; always propagate the f32 attn_out.
    if !(verify_smallfuse() && fa_gate_out_verify(fa, weights, buf, m)?)
        && !(verify_fa_tail() && fa_gate_out_verify_bf16in(fa, weights, buf, m)?)
    {
        fa_apply_gate_and_out(fa, weights, buf, m, gpu, true)?;
    }
    Ok(true)
}

/// `LAIATH_Q4M_VERIFY_FA_DO` (read once; default on, `0` disables): the snapshot verify runs the FA layers through
/// [`fa_indexer_verify_do`] (m-row launches whose row t is bit-equal to the AR decode FA step at pos_start + t).
pub(crate) fn verify_fa_do() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_FA_DO").map_or(true, |v| v != "0"))
}

/// Decode-order twin of [`fa_indexer_verify_mrow`] for `m` (2..=`FA_VERIFY_GLUE_M_MAX`; the DFlash2 verify width up
/// to 8, K-M16) snapshot-verify rows at `[pos_start, pos_start + m)`: row t equals [`fa_indexer_decode`] at `pos_start + t` (the AR decode FA step, fused glue arm), in m-row
/// launches. Input: `buf.scratch` f32 rows, `buf.scratch_bf16` present (not hidden), `buf.positions` the chunk layout.
/// Per step, the decode op and its m-row twin:
/// - (1) bf16 input: decode rounds the row (`sync_to_bf16` + `sync_from_bf16`, elementwise) -> the same two
///   elementwise copies over m rows;
/// - (2) Q+gate `laiath_esimd_dequant_matvec_q8_0_soa_bf16in` and K/V `..._q8_0_soa_bf16in_kv` -> their
///   `_decode_order_m` twins (documented: row r bit-equal to the 1-row kernel on row r);
/// - (3) `laiath_qwen4moe_fa_decode_glue` (split, norm/RoPE Q, K, bf16 K/V rows) -> `laiath_qwen4moe_fa_verify_glue`;
/// - (4)-(5) `laiath_qwen4moe_idx_attn_decode` -> the m-row indexer ([`idx_attn_mrow_rows`]);
/// - (7) sigmoid, mul, f32->bf16 copy (elementwise, over m rows) + Tier A `..._q8_0_soa_bf16io` -> its
///   `_decode_order_m` twin, then `sync_from_bf16` of `attn_out` (the decode's propagate).
/// Returns `Ok(false)` without issuing anything when a part is not the arm the decode takes for this model.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fa_indexer_verify_do(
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
    use crate::model::utils::has_kquant_bf16io;
    use crate::model::weights::KQuantSoa;
    use laiath_kernels::dequant as dq;
    // m > IDX_ATTN_MROW_MAX: the indexer step runs in row chunks ([`idx_attn_mrow_rows`]); every other launch takes
    // all m rows (the decode-order m-row GEMVs take up to 128 rows, the glue FA_VERIFY_GLUE_M_MAX). m = 1 is the
    // one-row snapshot verify.
    if !(1..=kd1::FA_VERIFY_GLUE_M_MAX).contains(&m) || pos_start + m > max_ctx {
        return Ok(false);
    }
    let layer = &weights.layers[layer_idx];
    let (Some(fa), Some(q4)) = (layer.fa.as_ref(), layer.qwen4moe.as_ref()) else {
        return Ok(false);
    };
    // The decode takes the fused glue arm (no attn_gate, no Hadamard, bf16-in Q8_0 Q+gate, fused Q8_0/Q8_0 K/V).
    if !(fa_glue_fused_on() && fa_glue_eligible(fa, weights, buf)) {
        return Ok(false);
    }
    let (n_heads, n_kv, head_dim) = (weights.n_heads, weights.n_kv_heads, weights.head_dim);
    let hidden = weights.hidden_size;
    let (qg_dim, kv_dim, o_dim) = (n_heads * head_dim * 2, n_kv * head_dim, n_heads * head_dim);
    let (Some(KQuantSoa::Q8_0 { scales: q_sc, values: q_va }), Some((k_sc, k_va)), Some((v_sc, v_va))) =
        (fa.attn_q_kq_soa.as_ref(), fa.attn_k_soa.as_ref(), fa.attn_v_soa.as_ref())
    else {
        return Ok(false);
    };
    // The decode's gate + o_proj arm: sigmoid, mul, Tier A bf16io (Q8_0 SOA), propagate to f32.
    let Some(KQuantSoa::Q8_0 { scales: o_sc, values: o_va }) = fa.attn_output_kq_soa.as_ref() else {
        return Ok(false);
    };
    if !has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
        || buf.attn_out_bf16.is_none()
        || !buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= m * o_dim)
        || !buf.scratch_bf16.as_ref().is_some_and(|b| b.len() >= m * hidden)
        || buf.fa_q_gate.len() < m * qg_dim || buf.fa_k.len() < m * kv_dim || buf.fa_v.len() < m * kv_dim
        || buf.fa_gate.len() < m * o_dim || buf.fa_out.len() < m * o_dim || buf.attn_out.len() < m * hidden
        || buf.attn_out_bf16.as_ref().is_some_and(|b| b.len() < m * hidden)
    {
        return Ok(false);
    }
    let slot = KvSlot::from_gc(layer_idx, gc)?;
    let page = slot.page;
    if page % KPOOL != 0
        || kd1::idx_attn_decode_unsupported(max_ctx, page, hidden, kv.n_q_heads, n_kv, head_dim, kv.top_k / KPOOL)
            .is_some()
    {
        return Ok(false);
    }
    let KvSlot { k_mut, v_mut, block_table: bt, .. } = slot;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let freq_base = weights.config.rope.for_layer(laiath_cache::LayerType::FullAttention).theta_base;

    // (1) the decode's bf16 input rounding, m rows (K-M20 `LAIATH_Q4M_VERIFY_FA_DUAL`: the pair in one launch,
    // same bytes in `scratch_bf16` and `scratch`).
    let x16 = buf.scratch_bf16.as_ref().expect("checked").as_ptr();
    if verify_fa_dual() {
        let rc = unsafe { elementwise::laiath_esimd_f32_bf16_round_dual(buf.scratch.as_mut_ptr(), x16 as *mut u16, (m * hidden) as i32) };
        check_rc("verify FA-DO input bf16 round (dual)", rc)?;
    } else {
        bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, m * hidden);
        bf16_act::sync_from_bf16(&buf.scratch_bf16, &buf.scratch, m * hidden);
    }
    // (2) Q+gate and K/V projections, decode-order m-row.
    {
        use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
        FA_Q_BF16.with(|c| c.set(false));
        FA_OUT_BF16.with(|c| c.set(false));
    }
    // LAIATH_Q4M_VERIFY_PROJ_DPAS: the m-row XMX twins (rc -5 = shape outside the kernel -> the decode-order kernel).
    let pd = verify_proj_dpas() && m <= laiath_kernels::q8_0_dpas_rows::Q8_DPAS_ROWS_M_MAX;
    let mut rc = -5;
    if pd {
        rc = unsafe {
            laiath_kernels::q8_0_dpas_rows::laiath_q8_0_dpas_rows_bf16in(
                q_sc.as_ptr() as *const u8, q_va.as_ptr() as *const u8, x16, buf.fa_q_gate.as_mut_ptr(), qg_dim as i32,
                hidden as i32, m as i32)
        };
    }
    if rc == -5 {
        rc = unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_decode_order_m(
                q_sc.as_ptr() as *const u8, q_va.as_ptr() as *const u8, x16, buf.fa_q_gate.as_mut_ptr(), qg_dim as i32,
                hidden as i32, m as i32)
        };
    }
    check_rc("verify FA-DO Q+gate projection", rc)?;
    let mut rc = -5;
    if pd {
        rc = unsafe {
            laiath_kernels::q8_0_dpas_rows::laiath_q8_0_dpas_rows_bf16in_kv(
                k_sc.as_ptr() as *const u8, k_va.as_ptr() as *const u8, v_sc.as_ptr() as *const u8,
                v_va.as_ptr() as *const u8, x16, buf.fa_k.as_mut_ptr(), buf.fa_v.as_mut_ptr(), kv_dim as i32,
                hidden as i32, m as i32)
        };
    }
    if rc == -5 {
        rc = unsafe {
            dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16in_kv_decode_order_m(
                k_sc.as_ptr(), k_va.as_ptr(), v_sc.as_ptr(), v_va.as_ptr(), x16, buf.fa_k.as_mut_ptr(),
                buf.fa_v.as_mut_ptr(), kv_dim as i32, hidden as i32, m as i32)
        };
    }
    check_rc("verify FA-DO K/V projection", rc)?;
    // (3) split + norm/RoPE Q, K + bf16 K/V rows, m rows.
    let rope_fa = weights.config.rope.fa;
    let rc = unsafe {
        kd1::laiath_qwen4moe_fa_verify_glue(
            m as i32, buf.fa_q_gate.as_ptr(), buf.fa_q.as_mut_ptr(), buf.fa_gate.as_mut_ptr(),
            buf.fa_k.as_mut_ptr(), buf.fa_v.as_ptr(), fa.attn_q_norm.as_ptr(), fa.attn_k_norm.as_ptr(),
            buf.positions.as_ptr(), buf.mrope_section.as_ptr(), k_mut, v_mut, bt, 0, n_blocks, page as i32,
            pos_start as i32, n_heads as i32, n_kv as i32, head_dim as i32, rope_fa.dim_count as i32,
            rope_fa.theta_base, 1e-6)
    };
    check_rc("verify FA-DO glue", rc)?;
    // (4)-(6) indexer + sparse FA, m rows.
    idx_attn_mrow_rows(layer_idx, q4, slot, pos_start, m, max_ctx, kv, buf, gpu, freq_base, hidden, n_kv, head_dim)?;
    // (7) gate (sigmoid, mul, f32->bf16 copy), Tier A o_proj, propagate.
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let n = (m * o_dim) as i32;
    let g16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    if verify_smallfuse() && (m * o_dim) % 64 == 0 {
        // K-M13: the three launches as one `laiath_esimd_sigmoid_mul_bf16out` (its documented bit contract: same
        // per-element expressions, same 64-element chunks; n is a multiple of 64), as `fa_gate_out_verify` does.
        // `fa_gate` / `fa_out` keep their pre-gate values: nothing reads them after this point.
        let rc = unsafe { elementwise::laiath_esimd_sigmoid_mul_bf16out(buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), g16, n) };
        check_rc("verify FA-DO gate sigmoid-mul bf16out", rc)?;
    } else {
        let rc = unsafe { elementwise::laiath_esimd_sigmoid(buf.fa_gate.as_ptr(), buf.fa_gate.as_mut_ptr(), n) };
        check_rc("verify FA-DO gate sigmoid", rc)?;
        let rc = unsafe { elementwise::laiath_esimd_mul(buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), buf.fa_out.as_mut_ptr(), n) };
        check_rc("verify FA-DO gate mul", rc)?;
        let rc = unsafe { elementwise::laiath_esimd_f32_to_bf16_copy(buf.fa_out.as_ptr(), g16, n) };
        check_rc("verify FA-DO gate f32->bf16", rc)?;
    }
    let o16 = buf.attn_out_bf16.as_ref().expect("checked").as_mut_ptr();
    if verify_fa_dual() {
        // K-M20: o_proj and the propagate (`sync_from_bf16` of `attn_out`) in one launch, same bytes in both.
        let mut rc = -5;
        if pd {
            rc = unsafe {
                laiath_kernels::q8_0_dpas_rows::laiath_q8_0_dpas_rows_bf16io_f32(
                    o_sc.as_ptr() as *const u8, o_va.as_ptr() as *const u8, g16 as *const u16, o16,
                    buf.attn_out.as_mut_ptr(), hidden as i32, o_dim as i32, m as i32)
            };
        }
        if rc == -5 {
            rc = unsafe {
                dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m(
                    o_sc.as_ptr() as *const u8, o_va.as_ptr() as *const u8, g16 as *const u16, o16,
                    buf.attn_out.as_mut_ptr(), hidden as i32, o_dim as i32, m as i32)
            };
        }
        check_rc("verify FA-DO o_proj (dual)", rc)?;
        return Ok(true);
    }
    let rc = unsafe {
        dq::laiath_esimd_dequant_matvec_q8_0_soa_bf16io_decode_order_m(
            o_sc.as_ptr() as *const u8, o_va.as_ptr() as *const u8, g16 as *const u16, o16, hidden as i32,
            o_dim as i32, m as i32)
    };
    check_rc("verify FA-DO o_proj", rc)?;
    bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, m * hidden);
    Ok(true)
}

/// Steps (4)-(6) of the m-row verify FA layer: indexer q/k, index key write + pooling, q_prep, score, select,
/// sparse FA + combine of rows `pos_start .. pos_start + m` in one m-row call (row t equal to the AR decode indexer at
/// `pos_start + t` on the same `scratch` row and `fa_q` row), then the per-row query log. m > `IDX_ATTN_MROW_MAX`
/// (K-M16, the DFlash2 verify width up to 8) runs balanced row chunks of at most `IDX_ATTN_MROW_MAX` rows in row order
/// (6 = 3 + 3, 7 = 4 + 3, 8 = 4 + 4): the kernel's contract is bit-identity to the AR calls made in row order on the
/// same pools, so consecutive chunks equal one m-row call.
#[allow(clippy::too_many_arguments)]
pub(crate) fn idx_attn_mrow_rows(
    layer_idx: usize,
    q4: &crate::model::arch::qwen4moe::Qwen4MoeLayerWeights,
    slot: KvSlot<'_>,
    pos_start: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    freq_base: f32,
    hidden: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<()> {
    let (Some(iq_w), Some(ik_w), Some(iq_norm), Some(ik_norm)) =
        (q4.indexer_q_proj.as_ref(), q4.indexer_k_proj.as_ref(), q4.indexer_q_norm.as_ref(), q4.indexer_k_norm.as_ref())
    else {
        bail!("qwen4moe layer {layer_idx}: missing indexer weights on an FA layer");
    };
    let KvSlot { k_ro, v_ro, idx_mut, pool_rows, block_table: bt, page, .. } = slot;
    let n_blocks = max_ctx.div_ceil(page) as i32;
    let page_i = page as i32;
    // (4)-(5) one m-row call. Scratch sized for max_ctx (re-made when the base scratch was re-made).
    Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, *kv)?;
    let base = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured");
    let top_g = (kv.top_k / KPOOL) as i32;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    if verify_idxv() && m <= laiath_kernels::qwen4moe_idx_attn_vrow::IDX_ATTN_VROW_MAX {
        // ONE call for every m <= 8 (row t bitwise independent of m; tolerance vs the AR kernel, not bit-equal).
        use laiath_kernels::qwen4moe_idx_attn_vrow::{idx_attn_vrow_scratch, laiath_qwen4moe_idx_attn_vrow};
        if base.vrow.is_none() {
            let (nf, nu) = idx_attn_vrow_scratch(base.max_ctx);
            let ctr = gpu.alloc::<u32>(nu)?;
            ctr.copy_from_host(&vec![0u32; nu])?;
            base.vrow = Some((gpu.alloc::<f32>(nf)?, ctr));
        }
        let (scr, ctr) = base.vrow.as_ref().expect("vrow scratch");
        let rc = unsafe {
            laiath_qwen4moe_idx_attn_vrow(
                m as i32, buf.scratch.as_ptr(), iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
                iq_norm.as_ptr(), ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, buf.fa_q.as_ptr(), k_ro, v_ro,
                KV_STRIDE, pool_rows, pos_start as i32, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32,
                IDX_N_ROT, freq_base, IDX_EPS, scale, buf.fa_out.as_mut_ptr(), scr.as_mut_ptr(), base.max_ctx as i32,
                ctr.as_mut_ptr())
        };
        if rc != 0 {
            bail!("qwen4moe layer {layer_idx}: idx_attn_vrow failed rc={rc} (pos {pos_start}, m {m}, page {page})");
        }
        for p in pos_start..pos_start + m {
            qwen4moe_kv::note_query(p + 1, kv.top_k);
        }
        return Ok(());
    }
    if base.mrow.is_none() {
        let (nf, nu) = kd1::idx_attn_mrow_scratch(base.max_ctx);
        let ctr = gpu.alloc::<u32>(nu)?;
        ctr.copy_from_host(&vec![0u32; nu])?;
        base.mrow = Some((gpu.alloc::<f32>(nf)?, ctr));
    }
    let ld_s = kd1::idx_attn_mrow_ld_s(base.max_ctx) as i32;
    let (scr, ctr) = base.mrow.as_ref().expect("mrow scratch");
    let q_row = kv.n_q_heads * head_dim; // fa_q / fa_out row stride ([m, 16, 256])
    // KD1 C-IDX8: the mrow2 schedule takes `idx_attn_mrow_cap()` rows per call (8 on the iGPU, one call for a verify);
    // mrow1 (IDX2 off) and the dGPU keep the 5-row chunks.
    let cap = if verify_idx2() { kd1::idx_attn_mrow_cap() } else { kd1::IDX_ATTN_MROW_MAX };
    let n_ch = m.div_ceil(cap);
    super::qwen4moe_verify::igpu_verify_rowloop_refuse("fa_idx_chunks", m, n_ch > 1, !verify_idx2())?;
    let mut r0 = 0usize;
    for ci in 0..n_ch {
    let mc = m / n_ch + usize::from(ci < m % n_ch);
    let pos_c = pos_start + r0;
    let (x_c, q_c, o_c) = unsafe {
        (buf.scratch.as_ptr().add(r0 * hidden), buf.fa_q.as_ptr().add(r0 * q_row), buf.fa_out.as_mut_ptr().add(r0 * q_row))
    };
    let rc = unsafe {
        if verify_idx2() {
            // Same arguments, scratch and output bits; the shipped mrow2 schedule.
            use laiath_kernels::qwen4moe_idx_attn_mrow2::{laiath_qwen4moe_idx_attn_mrow2, IDX_MROW2_RPT, IDX_MROW2_SPLIT};
            laiath_qwen4moe_idx_attn_mrow2(
                mc as i32, x_c, iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
                iq_norm.as_ptr(), ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, q_c, k_ro, v_ro,
                KV_STRIDE, pool_rows, pos_c as i32, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32,
                IDX_N_ROT, freq_base, IDX_EPS, scale, o_c, scr.as_mut_ptr(), ld_s, ctr.as_mut_ptr(),
                IDX_MROW2_RPT, IDX_MROW2_SPLIT)
        } else {
            kd1::laiath_qwen4moe_idx_attn_mrow(
                mc as i32, x_c, iq_w.as_ptr() as *const u16, ik_w.as_ptr() as *const u16,
                iq_norm.as_ptr(), ik_norm.as_ptr(), idx_mut, bt, 0, n_blocks, page_i, q_c, k_ro, v_ro,
                KV_STRIDE, pool_rows, pos_c as i32, top_g, kv.n_q_heads as i32, n_kv as i32, hidden as i32,
                IDX_N_ROT, freq_base, IDX_EPS, scale, o_c, scr.as_mut_ptr(), ld_s, ctr.as_mut_ptr())
        }
    };
    if rc != 0 {
        bail!("qwen4moe layer {layer_idx}: idx_attn_mrow failed rc={rc} (pos {pos_c}, rows {mc} of m {m}, page {page})");
    }
    r0 += mc;
    }
    debug_assert_eq!(r0, m);

    // (6) log per row in order.
    for p in pos_start..pos_start + m {
        qwen4moe_kv::note_query(p + 1, kv.top_k);
    }
    Ok(())
}

/// `LAIATH_Q4M_VERIFY_FA_DUAL` (read once; default on, `0` disables): in [`fa_indexer_verify_do`], (1) the bf16
/// input rounding pair (`sync_to_bf16` + `sync_from_bf16` of `scratch`) runs as one
/// `laiath_esimd_f32_bf16_round_dual` launch and (7) the o_proj + `sync_from_bf16` of `attn_out` as one
/// `laiath_esimd_dequant_matvec_q8_0_soa_bf16io_f32_decode_order_m` launch (K-M20; 2 launches per FA layer fewer,
/// every buffer byte-identical).
pub(crate) fn verify_fa_dual() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_FA_DUAL").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_PROJ_DPAS` (read once; default off, `1` enables): in [`fa_indexer_verify_do`] the Q+gate, K/V and
/// (dual) o_proj m-row projections (m <= 8) run the dGPU XMX kernels of `laiath_kernels::q8_0_dpas_rows` (one weight
/// pass, m-flat cost) instead of the decode-order twins. Contract: verify rows (row r bitwise independent of m,
/// position and the other rows, R2R), tolerance vs the AR decode projections (not bit-equal). Only the verify path:
/// the batched AR decode (DecodeOrderM) keeps its kernels. Not on the iGPU.
pub(crate) fn verify_proj_dpas() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_PROJ_DPAS").is_ok_and(|v| v == "1")
            && !laiath_kernels::gpu::q4m_igpu_batch_kernels()
    })
}

/// `LAIATH_Q4M_VERIFY_IDX2` (read once; default on, `0` disables): [`fa_indexer_verify_mrow`] calls
/// `laiath_qwen4moe_idx_attn_mrow2` (schedule `IDX_MROW2_RPT` / `IDX_MROW2_SPLIT`: more L1 work-groups, the L4
/// split-K combine as its own launch) instead of `laiath_qwen4moe_idx_attn_mrow`; same arguments, scratch and
/// output bits (tests/gpu_qwen4moe_idx_attn_mrow2_test.rs, r2r_qwen4moe_idx_attn_mrow2).
pub(crate) fn verify_idx2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_IDX2").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_IDXV` (read once; default off, `1` enables): [`idx_attn_mrow_rows`] makes ONE
/// `laiath_qwen4moe_idx_attn_vrow` call for m <= 8 (positional XMX sparse FA shared by all rows) instead of the
/// mrow2 / mrow row-chunk calls. Contract: tolerance vs the m = 1 AR kernel (not bit-equal), row t bitwise
/// independent of m and of the other rows, R2R bitwise (tests/gpu_qwen4moe_idx_attn_vrow_test.rs).
pub(crate) fn verify_idxv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_IDXV").is_ok_and(|v| v == "1"))
}

/// `LAIATH_Q4M_VERIFY_FA_TAIL` (read once; default on, `0` disables): in [`fa_indexer_verify_mrow`], when the
/// shared gate + output projection would take its bf16-in multi-M arm (Q8_0 attn_output: sigmoid + mul +
/// f32->bf16 copy, then `quant_matvec_bf16in_kq_m`), run [`fa_gate_out_verify_bf16in`] instead (the three
/// elementwise launches -> one `laiath_esimd_sigmoid_mul_bf16out`); the projection input and attn_out are
/// bit-identical.
pub(crate) fn verify_fa_tail() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_FA_TAIL").map_or(true, |v| v != "0"))
}

/// Gate + output projection of the m-row verify, Qwen4Moe-only copy of the arm `fa_apply_gate_and_out_qwen`
/// (attention_qwen.rs) takes at `2 <= seq_len <= multi_m_dispatch_cap()` with no separate attn_gate, no Hadamard,
/// grain 0, no Tier A K-quant bf16io o_proj and a bf16-in attn_output kernel (the Q8_0 o_proj of qwen4moe): there
/// `laiath_esimd_sigmoid` (gate in place) + `laiath_esimd_mul` (fa_out in place) + `laiath_esimd_f32_to_bf16_copy`
/// (fa_out -> gate_bf16) feed `quant_matvec_bf16in_kq_m` (f32 attn_out, per-row `quant_matvec_bf16in` loop when
/// that refuses); here `laiath_esimd_sigmoid_mul_bf16out` writes the same gate_bf16 bytes in one launch (its
/// documented bit contract: same per-element expressions, same 64-element chunks), then the same projection calls.
/// `fa_gate` / `fa_out` keep their pre-gate values (no reader after this point, as in [`fa_gate_out_verify`]).
/// Returns `Ok(false)` (nothing launched) when that arm would not be taken.
pub(crate) fn fa_gate_out_verify_bf16in(
    fa: &crate::model::weights::FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
) -> Result<bool> {
    use crate::model::utils::{
        has_bf16_matvec_input, has_kquant_bf16io, iq_grain_for, multi_m_dispatch_cap, quant_matvec_bf16in,
        quant_matvec_bf16in_kq_m,
    };
    let (hidden, o_dim) = (weights.hidden_size, weights.n_heads * weights.head_dim);
    let gate_ok = buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= m * o_dim);
    let tier_a = has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa) && buf.attn_out_bf16.is_some() && gate_ok;
    let enable_mm = std::env::var("LAIATH_MULTI_M_GEMV").ok().as_deref() != Some("0");
    if fa.attn_gate.is_some() || weights.hadamard.is_some()
        || iq_grain_for(weights.config.arch_tag()) != 0
        || !(2..=multi_m_dispatch_cap()).contains(&m)
        || tier_a
        || !has_bf16_matvec_input(fa.attn_output_dtype, &fa.attn_output_soa, &fa.attn_output_kq_soa)
        || !gate_ok
        || fa.attn_output_kq_soa.is_none() || !enable_mm
        || (m * o_dim) % 64 != 0
        || buf.fa_gate.len() < m * o_dim || buf.fa_out.len() < m * o_dim || buf.attn_out.len() < m * hidden
    {
        return Ok(false);
    }
    // The shared path consumes the m = 1 SDP gate flag on every call (it is never set on this path).
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let gate_bf16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid_mul_bf16out(
            buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), gate_bf16, (m * o_dim) as i32)
    };
    check_rc("verify FA gate sigmoid-mul bf16out (bf16in arm)", rc)?;
    let rc = if super::qwen4moe_verify_rule::fault_decline("fa_out_rows_bf16in") {
        -99
    } else {
        unsafe {
            quant_matvec_bf16in_kq_m(
                fa.attn_output_dtype, &fa.attn_output_kq_soa, gate_bf16 as *const u16, buf.attn_out.as_mut_ptr(), hidden as i32,
                o_dim as i32, m as i32)
        }
    };
    if rc != 0 {
        // As the shared path's per-token fallback.
        super::qwen4moe_verify::igpu_verify_rowloop_refuse("fa_out_rows_bf16in", m, true, false)?;
        for t in 0..m {
            let rc = unsafe {
                quant_matvec_bf16in(
                    fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_soa, &fa.attn_output_kq_soa,
                    gate_bf16.add(t * o_dim) as *const u16, buf.attn_out.as_mut_ptr().add(t * hidden),
                    hidden as i32, o_dim as i32)
            };
            check_rc("verify FA attn_output bf16in GEMV", rc)?;
        }
    }
    Ok(true)
}

/// `LAIATH_Q4M_VERIFY_SMALLFUSE` (read once; default on, `0` disables): in [`fa_indexer_verify_mrow`], (a) the
/// Q/gate split, Q/K norm+RoPE and the K/V pool writes run as one `laiath_qwen4moe_fa_verify_glue` launch after
/// the m-row Q8_0 projections (5 launches -> 1), and (b) the gate apply runs as one
/// `laiath_esimd_sigmoid_mul_bf16out` launch into `gate_bf16` ([`fa_gate_out_verify`]; sigmoid + mul +
/// f32->bf16 copy, 3 launches -> 1). Every value the layer produces is bit-identical to the unfused path.
pub(crate) fn verify_smallfuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_SMALLFUSE").map_or(true, |v| v != "0"))
}

/// Gate + output projection of the m-row verify, Qwen4Moe-only copy of the arm `fa_apply_gate_and_out_qwen`
/// (attention_qwen.rs) takes at `2 <= seq_len <= 32` with no separate attn_gate, no Hadamard, grain 0 and the
/// Tier A K-quant bf16io multi-M o_proj (`propagate_to_f32 = true`): there `laiath_esimd_sigmoid` (gate in place)
/// + `laiath_esimd_mul` (fa_out in place) + `laiath_esimd_f32_to_bf16_copy` (fa_out -> gate_bf16) feed
/// `quant_matvec_bf16io_kq_m`; here `laiath_esimd_sigmoid_mul_bf16out` writes the same gate_bf16 bytes in one
/// launch (its documented bit contract; n = m * o_dim is a multiple of its 64-element chunk), so the projection
/// input, `attn_out_bf16` and the propagated `attn_out` are identical. `fa_gate` / `fa_out` keep their pre-gate
/// values (no reader after this point). Returns `Ok(false)` (nothing launched) when that arm would not be taken.
pub(crate) fn fa_gate_out_verify(
    fa: &crate::model::weights::FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
) -> Result<bool> {
    use crate::model::utils::{
        has_kquant_bf16io, iq_grain_for, multi_m_dispatch_cap, quant_matvec_bf16io_kq_m, quant_matvec_kquant_bf16io,
        row_invariant_multi_m,
    };
    let (hidden, o_dim) = (weights.hidden_size, weights.n_heads * weights.head_dim);
    if fa.attn_gate.is_some() || weights.hadamard.is_some() || row_invariant_multi_m()
        || iq_grain_for(weights.config.arch_tag()) != 0
        || !(2..=multi_m_dispatch_cap()).contains(&m)
        || fa.attn_output_kq_soa.is_none()
        || !has_kquant_bf16io(fa.attn_output_dtype, &fa.attn_output_kq_soa)
        || buf.attn_out_bf16.is_none()
        || !buf.gate_bf16.as_ref().is_some_and(|b| b.len() >= m * o_dim)
        || (m * o_dim) % 64 != 0
        || buf.fa_gate.len() < m * o_dim || buf.fa_out.len() < m * o_dim
    {
        return Ok(false);
    }
    // The shared path consumes the m = 1 SDP gate flag on every call (it is never set on this path).
    crate::model::layers::attention_qwen::DK2_GATE_DONE.with(|c| c.take());
    let gate_bf16 = buf.gate_bf16.as_ref().expect("checked").as_mut_ptr();
    let out_bf16 = buf.attn_out_bf16.as_ref().expect("checked").as_mut_ptr();
    let rc = unsafe {
        elementwise::laiath_esimd_sigmoid_mul_bf16out(
            buf.fa_gate.as_ptr(), buf.fa_out.as_ptr(), gate_bf16, (m * o_dim) as i32)
    };
    check_rc("verify FA gate sigmoid-mul bf16out", rc)?;
    let rc = if super::qwen4moe_verify_rule::fault_decline("fa_out_rows") {
        -99
    } else {
        unsafe {
            quant_matvec_bf16io_kq_m(
                fa.attn_output_dtype, &fa.attn_output_kq_soa, gate_bf16, out_bf16, hidden as i32, o_dim as i32,
                m as i32)
        }
    };
    if rc != 0 {
        // As the shared path's per-token fallback (its per-row f32->bf16 copy equals the rows of gate_bf16).
        super::qwen4moe_verify::igpu_verify_rowloop_refuse("fa_out_rows", m, true, false)?;
        for t in 0..m {
            let rc = unsafe {
                quant_matvec_kquant_bf16io(
                    fa.attn_output_dtype, fa.attn_output.as_ptr(), &fa.attn_output_kq_soa,
                    gate_bf16.add(t * o_dim) as *const u16, out_bf16.add(t * hidden), hidden as i32, o_dim as i32)
            };
            check_rc("verify FA attn_output bf16io GEMV", rc)?;
        }
    }
    bf16_act::sync_from_bf16(&buf.attn_out_bf16, &buf.attn_out, m * hidden);
    Ok(true)
}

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

/// m-row (2..=5) Q+gate / K / V projections of the FA layer in ONE `laiath_qwen4moe_q8_0_mrow` launch, then
/// the Q/gate split and the Q / K RMSNorm+RoPE exactly as `fa_forward_kv_only_qwen` runs them at
/// `1 < seq <= 64` (attention_qwen.rs: `fa_proj_batched` x 3 -> `laiath_interleaved_split` ->
/// `laiath_rms_norm_rope_neox_per_head_mrope` Q, K). Taken only where that path runs the per-row M=1 Q8_0
/// SOA aosparity loop for all three projections: no attn_gate, no Hadamard, Q8_0 SOA weights, arch with
/// grain 0 (not qwen4exp: no IQ / grain arm), m <= 64 (no oneDNN arm), knob on. Returns `Ok(false)` (nothing
/// launched) when not eligible or when the kernel refuses its arguments (-4); the caller then runs
/// `fa_forward_kv_only`.
fn fa_qkv_q8_mrow(
    fa: &crate::model::weights::FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
) -> Result<bool> {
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

/// The projection step of [`fa_qkv_q8_mrow`]: eligibility and the one `laiath_qwen4moe_q8_0_mrow` launch
/// (Q+gate into `fa_q_gate`, K into `fa_k`, V into `fa_v`, f32). `Ok(false)` = nothing launched.
fn fa_qkv_q8_mrow_proj(
    fa: &crate::model::weights::FaWeights,
    weights: &ModelWeights,
    buf: &mut ScratchBuffers,
    m: usize,
) -> Result<bool> {
    use crate::model::layers::attention::{FA_OUT_BF16, FA_Q_BF16};
    use crate::model::weights::KQuantSoa;
    use laiath_kernels::qwen4moe_q8_mrow::{laiath_qwen4moe_q8_0_mrow, Q8MrowMat, Q8_MROW_M_MAX, Q8_MROW_NCOLS};

    // every device but the PTL iGPU keeps main's band (2..=5).
    let q8_mrow_max = laiath_kernels::qwen4moe::q4m_cap(Q8_MROW_M_MAX, laiath_kernels::qwen4moe::dgpu_caps::Q8_MROW_M_MAX);
    if !(2..=q8_mrow_max).contains(&m) || !q8_mrow_on() {
        return Ok(false);
    }
    if fa.attn_gate.is_some() || weights.hadamard.is_some() {
        return Ok(false);
    }
    if crate::model::utils::iq_grain_for(weights.config.arch_tag()) != 0
        || crate::model::layers::gdn::iq_gemm_route(weights, fa.attn_q_dtype, m)
    {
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
    FA_Q_BF16.with(|c| c.set(false));
    FA_OUT_BF16.with(|c| c.set(false));
    Ok(true)
}

#[cfg(test)]
mod attn_prefill_scratch_bytes_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attn_prefill_scratch_bytes_match_elems() {
        let kv = Qwen4MoeKv::new(10, 16, 2048);
        let sz = kv.attn_scratch_sizes(8192);
        let mut seen = Vec::new();
        for (m_cap, sub) in [(64usize, 16usize), (1257, 128)] {
            let (pa, pm) = k6::sparse_fa_scratch_floats(sub, kv.n_q_heads, kv.top_k / KPOOL);
            let ld_mask = 7usize;
            let base = m_cap * IDX_Q_DIM + m_cap * IDX_K_DIM + sub * sz.ld_s + sub * sz.ld_sel;
            // legacy: split-K scratch and a 1-element mask
            let want = 4 * (base + pa + pm + 1) as u64;
            let got = Qwen4MoeAttnPrefillScratch::bytes(&kv, sz.ld_s, sz.ld_sel, ld_mask, m_cap, sub, true);
            assert_eq!(got, want);
            // default FA path: 1-element split-K scratch and a `[sub, ld_mask]` mask
            let want_fa = 4 * (base + 2 + sub * ld_mask) as u64;
            assert_eq!(Qwen4MoeAttnPrefillScratch::bytes(&kv, sz.ld_s, sz.ld_sel, ld_mask, m_cap, sub, false), want_fa);
            seen.push(got);
        }
        // positive control: the two points differ, so the equality above is not vacuous.
        assert_ne!(seen[0], seen[1]);
        // attn_pf_bytes: decode base + prefill instance; the verify part only adds.
        let base = attn_pf_bytes(&kv, 8192, 2048, 64, None);
        let (ia_f32, ia_u32) = kd1::idx_attn_decode_scratch(8192);
        assert!(base > (ia_f32 as u64 + ia_u32 as u64) * 4);
        assert!(attn_pf_bytes(&kv, 8192, 2048, 64, Some(5)) > base);
    }
}
