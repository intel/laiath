// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4moe prefill (Qwen4-35B-A3B, WP5; plan §7.4/§7.5, C-HC, C-PLE, C-MOE; DA-1, DA-6, DA-7).
//!
//! The decode body (`qwen4moe.rs`) batched over prompt rows, copy-and-adapt of the Flash Next prefill
//! (`qwen4exp_prefill.rs`, C-SEP): no code is shared with it. The new model is resident, so there is no
//! tiered pool, arena reserve, staging or layer-major mode: the prompt runs chunk-major in body chunks of at
//! most `DEFAULT_PREFILL_M` rows, each chunk through all layers before the next. Per-token residual state is
//! not recurrent (layer 0 INIT re-seeds it), so rows batch; recurrent state is GDN state, PLE conv/history and
//! KV only. Attention goes through `fa_indexer_prefill`, the MoE through `moe_prefill` (K-quant layers on the
//! shared route, IQ4_XS layers on KD1 E1 in 64-row slices). The hc low rank, PLE dims and Q heads come from the
//! model. Every rc != 0 is an `anyhow::bail!` naming op + rc. No stop / eos logic here (DA-6).

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{bail, Result};
use laiath_kernels::bf16w;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::hc_mix as k5;
use laiath_kernels::ple as k7;

use crate::model::arch::qwen4moe::{HcWeight, Qwen4MoeGlobals, Qwen4MoeLayerWeights};
use crate::model::arch::qwen4moe_kv::Qwen4MoeKv;
use crate::model::arch::qwen4moe_ple::{gather_rows, ple_row_ids, ple_state_elems, PleParams, PLE_N_HEADS};
use crate::model::forward_result::{DecodeOpts, ForwardResult};
use crate::model::kernels::kernel_tier_once;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{LayerType, ModelWeights};

use super::qwen::layer_dispatch::gdn_forward;
use super::qwen4moe::{capture_tap_q4m, capture_value, decode_step_qwen4moe, ple_history_sync, CaptureValue};
use super::qwen4moe_attn::fa_indexer_prefill;
use super::qwen4moe_gdn::{self as gdn_verify, gdn_rows_device_conv};
use super::qwen4moe_verify::{igpu_verify_rowloop_refuse, Qwen4MoeRowSnaps};
use super::qwen4moe_verify_rule::{in_verify_scope, note_scoped_rowloop};
use super::qwen4moe_moe::{MOE_M_MAX, moe_prefill, moe_verify_rows, verify_perrow_moe, Qwen4MoeMoeScratch};

/// Hyper-connection streams (K5).
pub const HC: usize = 4;
/// BF16 GGUF dtype id (K4 `quant_matvec_batched(30, ..)`).
const DTYPE_BF16: u32 = 30;
/// Body chunk rows (the Flash Next default).
pub const DEFAULT_PREFILL_M: usize = 4096;

/// Low-rank width of the hc down/up projections: `{arch}.hyper_connection.low_rank` (256).
pub(crate) fn hc_low_rank(weights: &ModelWeights) -> Result<usize> {
    let key = format!("{}.hyper_connection.low_rank", weights.config.arch);
    let v = weights.gguf.get_u32(&key).map_err(|e| anyhow::anyhow!("qwen4moe prefill: {e}"))? as usize;
    if v == 0 || v % 64 != 0 {
        bail!("qwen4moe prefill: {key} = {v} is not a positive multiple of 64");
    }
    Ok(v)
}

/// Printed once per process: the request path's `pf_scratch_live` line.
static PF_SCRATCH_LOGGED: AtomicBool = AtomicBool::new(false);
/// The first request of the process owns the `req_ws_live` window.
static REQ_WS_CLAIMED: AtomicBool = AtomicBool::new(false);
/// True while that window is open: `with_decode_ssd_pool` adds the tracker growth of its closures to
/// [`REQ_WS_POOL_BYTES`] (expert-pool slot allocations, which are not part of the working set).
pub(crate) static REQ_WS_WINDOW: AtomicBool = AtomicBool::new(false);
pub(crate) static REQ_WS_POOL_BYTES: AtomicU64 = AtomicU64::new(0);
/// Stage image bytes of the load-time budget (`stage`), set by the engine load on the offload arm; the image is
/// allocated lazily at the first staged prefill layer, so the first request's window subtracts it.
pub(crate) static Q4M_STAGE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Live device bytes as the VRAM tracker counts them.
pub(crate) fn tracked_now() -> u64 {
    laiath_kernels::vram_tracker::snapshot().0 as u64
}

/// The generic chunked prefill scratch for `m_cap` rows plus the qwen4moe prefill scratch on it (one call for the
/// prefill's non-reuse branch and the load-time work probe).
pub(crate) fn alloc_prefill_chunk_scratch(
    gpu: &GpuDevice, weights: &ModelWeights, low_rank: usize, g4: &Qwen4MoeGlobals, m_cap: usize,
) -> Result<ScratchBuffers> {
    // The Qwen4Moe head never runs `mtp_prefill_soa`: no Qwen3.6 MTP bp arena on this scratch.
    let mtp_bp_reserve = 0;
    let mut buf = ScratchBuffers::alloc_soa_opt(
        gpu, crate::model::forward::gemma4::prefill_dense_m_bucket(m_cap), 1, weights,
        /*allow_fadonor=*/ false, mtp_bp_reserve,
    )?;
    Qwen4MoePrefillScratch::ensure(&mut buf.qwen4moe_pf, gpu, weights, low_rank, &g4.ple_params, m_cap)?;
    Ok(buf)
}

/// C-POOL `work` term of the Qwen4 offload arm for a prefill chunk of `m_cap` rows (plan.md 21): the prefill scratch
/// is measured by one allocation (tracker delta, then freed), the rest comes from the dims-derived helpers.
/// `mtp_rows = Some(r)` adds the MTP verify share. No log line.
pub(crate) fn q4m_offload_work(
    gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize, m_cap: usize, mtp_rows: Option<usize>,
) -> Result<crate::model::mem_budget::Q4mWork> {
    use super::qwen4moe_attn::attn_pf_bytes;
    use super::qwen4moe_moe::{moe_fixed_scratch_bytes, pf_routed_bytes, pf_sh_bytes};
    use super::qwen4moe_verify::{verify_gdn_lazy, verify_lazy_log_bytes};
    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe work probe: model has no qwen4moe globals");
    };
    let low_rank = hc_low_rank(weights)?;
    gpu.sync();
    let before = tracked_now();
    let buf = alloc_prefill_chunk_scratch(gpu, weights, low_rank, g4, m_cap)?;
    let after = tracked_now();
    drop(buf);
    gpu.sync();
    let scratch_pf = after.saturating_sub(before);
    if scratch_pf == 0 {
        bail!("qwen4moe work probe: the VRAM tracker read 0 bytes for the prefill scratch of m_cap={m_cap}");
    }
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    let (hidden, ffn) = (weights.hidden_size, weights.intermediate_size);
    let n_gdn = weights.layer_types.iter().filter(|lt| matches!(lt, LayerType::Gdn)).count();
    let attn_pf = attn_pf_bytes(&kv, max_ctx, hidden, m_cap, None);
    let verify_pf = match mtp_rows {
        Some(r) => verify_lazy_log_bytes(n_gdn, verify_gdn_lazy())
            .saturating_add(attn_pf_bytes(&kv, max_ctx, hidden, m_cap, Some(r)).saturating_sub(attn_pf)),
        None => 0,
    };
    let g = weights.config.gdn();
    let gdn_layers = vec![(g.state_size(), g.qkv_dim() * (g.conv_kernel - 1)); n_gdn];
    Ok(crate::model::mem_budget::Q4mWork {
        scratch_pf,
        verify_pf,
        pf_routed: pf_routed_bytes(m_cap) as u64,
        pf_shexp: pf_sh_bytes(m_cap, ffn, hidden)
            .saturating_add(moe_fixed_scratch_bytes(MOE_M_MAX, weights.n_experts, weights.n_experts_used, ffn, hidden)),
        attn_pf,
        sess_gdn: crate::model::session_cache::session_gdn_arena_bytes(&gdn_layers, crate::model::bf16_act::is_enabled()),
    })
}

/// Device scratch of one qwen4moe prefill chunk (up to `m_cap` rows), stored in `ScratchBuffers::qwen4moe_pf`.
pub struct Qwen4MoePrefillScratch {
    /// `[m, hc, hidden]` residual streams, normed streams, up-projection gate.
    pub res: DeviceBuffer<f32>,
    pub xn: DeviceBuffer<f32>,
    /// RNE bf16 copies of `xn` / `lo` written by the producing kernels: the hc down / up GEMM operands (no staging).
    pub xn_bf16: DeviceBuffer<u16>,
    pub lo_bf16: DeviceBuffer<u16>,
    pub gate: DeviceBuffer<f32>,
    /// `[m, hc]` per-(token, stream) 1/rms of the grouped norm (fused hc path: xn is recomputed from `res`).
    pub rms: DeviceBuffer<f32>,
    /// `[m, hc]` ping-pong inject logits.
    pub inj: [DeviceBuffer<f32>; 2],
    /// `[m, low_rank]` low-rank activation.
    pub lo: DeviceBuffer<f32>,
    /// `[HC_DOWN_SK_MAX, m, low_rank]` split-K partials of the HC down GEMM (LAIATH_Q4M_HC_DOWN_SK).
    pub lo_sk: DeviceBuffer<f32>,
    /// `[m, hidden]` collapsed stream (head row), block output (the embedding at layer 0), PLE value.
    pub mixed: DeviceBuffer<f32>,
    pub block_out: DeviceBuffer<f32>,
    pub val: DeviceBuffer<f32>,
    /// PLE: gathered rows `[m, emb_len]`, K4 key `[m, conv_channels]`, K7 gate `[m, 4]`.
    pub emb: DeviceBuffer<f32>,
    /// `[m, emb_len]` RNE bf16 copy of `emb` for both PLE GEMMs (LAIATH_Q4M_PF_SMALL).
    pub emb_bf16: DeviceBuffer<u16>,
    pub key: DeviceBuffer<f32>,
    pub ple_gate: DeviceBuffer<f32>,
    pub emb_host: Vec<f32>,
    /// PLE raw path: packed IQ4_NL rows `[m * heads, row_bytes]` (host staging + device), dequantised on device.
    pub ple_raw: DeviceBuffer<u8>,
    pub ple_raw_host: Vec<u8>,
    /// Q5_K token_embd rows of the chunk, packed (host staging + device), dequantised on device.
    pub emb_raw: DeviceBuffer<u8>,
    pub emb_raw_host: Vec<u8>,
    /// Pinned host staging of `ple_raw` / `emb_raw` (LAIATH_Q4M_PF_PIN != 0): rows are gathered straight into
    /// pinned memory and uploaded with a non-blocking copy (a pageable `copy_from_host` of the 2.9 MB PLE rows
    /// stalled the in-order queue ~3.7 ms in the middle of layer 0). WAR: both are next written at the next
    /// chunk (or request) entry / PLE layer, after the blocking `positions` upload of that chunk (in-order
    /// queue drained, the earlier copies are complete); a later change that makes that upload async must wait
    /// on these copies first. Prefill only (the snapshot verify never takes the raw routes).
    pub ple_raw_pin: Option<HostBuffer>,
    pub emb_raw_pin: Option<HostBuffer>,
    /// `LAIATH_Q4M_VERIFY_PIN`: pinned staging of the snapshot verify's host inputs (see [`Qwen4MoePrefillScratch::upload`]).
    pub(crate) pin: Option<laiath_kernels::gpu::HostBuffer>,
    /// BF16 widen target of one hc group (down | inject | up, `HC_W_ELEMS` u16), only when the hc weights are Q8_0 SOA.
    pub(crate) hc_w: Option<DeviceBuffer<u16>>,
    /// MoE scratch of the IQ4_XS route (and the shared expert), 64 rows.
    pub moe: Qwen4MoeMoeScratch,
    /// Grow-only call scratch of the batched row bodies (verify / AR rows and the batched MTP draft).
    pub rows_tmp: RowsTmp,
    pub hidden: usize,
    pub low_rank: usize,
    pub emb_len: usize,
    pub conv_channels: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub ffn: usize,
    pub m_cap: usize,
}

impl Qwen4MoePrefillScratch {
    pub fn alloc(gpu: &GpuDevice, weights: &ModelWeights, low_rank: usize, p: &PleParams, m: usize) -> Result<Self> {
        let hidden = weights.hidden_size;
        if p.conv_channels != HC * hidden {
            bail!("qwen4moe prefill: ple conv channels {} != hc {HC} x hidden {hidden}", p.conv_channels);
        }
        let (n_experts, n_used, ffn) = (weights.n_experts, weights.n_experts_used, weights.intermediate_size);
        let hc_w = if Self::hc_is_q8(weights) { Some(gpu.alloc::<u16>(HC_W_ELEMS)?) } else { None };
        Ok(Self {
            res: gpu.alloc::<f32>(m * HC * hidden)?,
            xn: gpu.alloc::<f32>(m * HC * hidden)?,
            xn_bf16: gpu.alloc::<u16>(m * HC * hidden)?,
            lo_bf16: gpu.alloc::<u16>(m * low_rank)?,
            gate: gpu.alloc::<f32>(m * HC * hidden)?,
            rms: gpu.alloc::<f32>(m * HC)?,
            inj: [gpu.alloc::<f32>(m * HC)?, gpu.alloc::<f32>(m * HC)?],
            lo: gpu.alloc::<f32>(m * low_rank)?,
            lo_sk: gpu.alloc::<f32>(HC_DOWN_SK_MAX * m * low_rank)?,
            mixed: gpu.alloc::<f32>(m * hidden)?,
            block_out: gpu.alloc::<f32>(m * hidden)?,
            val: gpu.alloc::<f32>(m * hidden)?,
            emb: gpu.alloc::<f32>(m * p.emb_len)?,
            emb_bf16: gpu.alloc::<u16>(m * p.emb_len)?,
            key: gpu.alloc::<f32>(m * p.conv_channels)?,
            ple_gate: gpu.alloc::<f32>(m * HC)?,
            emb_host: vec![0.0; m * p.emb_len],
            ple_raw: gpu.alloc::<u8>(m * p.emb_len / 32 * 18)?,
            ple_raw_host: vec![0u8; m * p.emb_len / 32 * 18],
            emb_raw: gpu.alloc::<u8>(m * hidden / 256 * 176)?,
            emb_raw_host: vec![0u8; m * hidden / 256 * 176],
            ple_raw_pin: if pf_pin_enabled() { HostBuffer::new(m * p.emb_len / 32 * 18).ok() } else { None },
            emb_raw_pin: if pf_pin_enabled() { HostBuffer::new(m * hidden / 256 * 176).ok() } else { None },
            pin: None,
            hc_w,
            moe: Qwen4MoeMoeScratch::alloc_rows(gpu, n_experts, n_used, ffn, hidden, m.clamp(MOE_M_MAX, 80))?,
            rows_tmp: RowsTmp::default(),
            hidden,
            low_rank,
            emb_len: p.emb_len,
            conv_channels: p.conv_channels,
            n_experts,
            n_used,
            ffn,
            m_cap: m,
        })
    }

    /// True when the model's hc weights are the Q8_0 SOA variant (one model holds one variant).
    fn hc_is_q8(weights: &ModelWeights) -> bool {
        weights.qwen4moe.as_ref().is_some_and(|g| g.output_hc_down.q8().is_some())
    }

    /// Reallocates on a larger `m_cap` or different model numbers.
    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, weights: &ModelWeights, low_rank: usize, p: &PleParams, m_cap: usize,
    ) -> Result<()> {
        if slot.as_ref().is_some_and(|s| {
            s.hidden == weights.hidden_size
                && s.low_rank == low_rank
                && s.emb_len == p.emb_len
                && s.conv_channels == p.conv_channels
                && s.n_experts == weights.n_experts
                && s.n_used == weights.n_experts_used
                && s.ffn == weights.intermediate_size
                && s.hc_w.is_some() == Self::hc_is_q8(weights)
                && s.m_cap >= m_cap
        }) {
            return Ok(());
        }
        *slot = None;
        *slot = Some(Self::alloc(gpu, weights, low_rank, p, m_cap)?);
        Ok(())
    }
}

/// Device scratch of the batched row calls (`qwen4moe_batched::rows_body`, the batched MTP draft), kept across calls
/// so a decode round allocates and frees nothing: every buffer was allocated and freed per call before, and each
/// free cost 0.2-1 ms of host time with the device idle (perf-wl07 trace). Grow-only: a slot is reallocated only
/// when a call needs more elements. The kernels need no zeroed scratch except the integer arrival tickets (`ia_ctr`),
/// which are zeroed once at allocation and reset by the kernels after each call.
#[derive(Default)]
pub(crate) struct RowsTmp {
    pub(crate) gdn_conv: Option<DeviceBuffer<f32>>,
    pub(crate) gdn_o: Option<DeviceBuffer<f32>>,
    pub(crate) gdn_part: Option<DeviceBuffer<f32>>,
    /// `laiath_q4m_idx_attn_rows` scratch and its arrival tickets.
    pub(crate) ia_scr: Option<DeviceBuffer<f32>>,
    pub(crate) ia_ctr: Option<DeviceBuffer<u32>>,
    /// `laiath_q4m_hc_mix_rows_*` scratch.
    pub(crate) hc: Option<DeviceBuffer<f32>>,
    /// Per-range `[3][nr]` FA positions of the batched draft, every range back to back.
    pub(crate) pos: Option<DeviceBuffer<i32>>,
    /// Top-k / lse outputs of the batched LM head.
    pub(crate) lse: Option<DeviceBuffer<f32>>,
    pub(crate) ids: Option<DeviceBuffer<i32>>,
    pub(crate) tlg: Option<DeviceBuffer<f32>>,
    /// `[rows, vocab]` logits of a batched verify that draws its targets (`qwen4moe_batched`, `want_logits`).
    pub(crate) vlogits: Option<DeviceBuffer<f32>>,
}

impl RowsTmp {
    /// Makes `slot` hold at least `n` (>= 1) elements; a new buffer is zero-filled when `zero`. A replaced buffer is
    /// freed after a queue drain (queued kernels may still read it).
    pub(crate) fn grow<T: Copy + Default>(
        slot: &mut Option<DeviceBuffer<T>>, gpu: &GpuDevice, n: usize, zero: bool,
    ) -> Result<()> {
        let n = n.max(1);
        if slot.as_ref().is_some_and(|b| b.len() >= n) {
            return Ok(());
        }
        if slot.is_some() {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
            *slot = None;
        }
        let b = gpu.alloc::<T>(n)?;
        if zero {
            b.copy_from_host(&vec![T::default(); n])?;
        }
        *slot = Some(b);
        Ok(())
    }

    /// The buffer of a slot [`RowsTmp::grow`] filled.
    pub(crate) fn get<T: Copy>(slot: &Option<DeviceBuffer<T>>) -> &DeviceBuffer<T> {
        slot.as_ref().expect("RowsTmp slot grown before use")
    }
}

impl Drop for RowsTmp {
    fn drop(&mut self) {
        // Queued kernels may still read the scratch (an error return skips the readback): drain before the frees.
        let any = self.gdn_conv.is_some() || self.gdn_o.is_some() || self.gdn_part.is_some() || self.ia_scr.is_some()
            || self.ia_ctr.is_some() || self.hc.is_some() || self.pos.is_some() || self.lse.is_some()
            || self.ids.is_some() || self.tlg.is_some() || self.vlogits.is_some();
        if any {
            unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
        }
    }
}

/// Regions of the pinned verify staging buffer.
#[derive(Clone, Copy)]
pub(crate) enum PinSlot {
    Emb,
    Ple,
    Pos,
}

/// `LAIATH_Q4M_VERIFY_PIN` (read once, default on; `0` disables): the snapshot verify (MTP K >= 1 rounds) uploads its
/// three host inputs (token embedding rows, PLE rows, positions) through a pinned staging buffer with in-queue
/// copies instead of blocking `copy_from_host` calls (each waits for the queue to drain: the PLE upload sits in the
/// middle of the layer loop). Same bytes reach the same device buffers in the same queue order.
/// `LAIATH_G_EMB_FAST=1` (read once, default off): the snapshot verify's Q5_K token embedding rows are dequantised on
/// the host in f32 ([`g_q5k_rows_f32`], ~10x faster than the f64 reference path, bit-identical) instead of
/// `embed_lookup`. `LAIATH_G_EMB_FAST_CHECK=1` compares every table row with the reference once, at the first use.
fn g_verify_emb_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G_EMB_FAST").is_ok_and(|v| v == "1"))
}

/// Q5_K rows `ids` of `tbl` (176 B per 256 values) to f32, row-major. Each value is `d*sc*q - dmin*m` with `d*sc*q`
/// (<= 22 significant bits) and `dmin*m` (<= 17 bits) exact in f32, so the one rounding of the subtraction equals the
/// f64 reference (`dequantize_q5_k`, exact in f64) cast to f32: bit-identical (same argument as the device
/// `laiath_q5k_blocks_to_f32`). Rust does not contract `a * b - c` into an FMA (and an FMA would round the same).
pub(crate) fn g_q5k_rows_f32(tbl: &[u8], ids: &[u32], hidden: usize) -> Result<Vec<f32>> {
    let rb = hidden / 256 * 176;
    let mut out = vec![0f32; ids.len() * hidden];
    for (t, &id) in ids.iter().enumerate() {
        let lo = id as usize * rb;
        let Some(row) = tbl.get(lo..lo + rb) else { bail!("token_embd row {id} outside the table") };
        for b in 0..hidden / 256 {
            g_q5k_block_f32(&row[b * 176..(b + 1) * 176], &mut out[t * hidden + b * 256..t * hidden + (b + 1) * 256]);
        }
    }
    Ok(out)
}

#[inline]
fn g_q5k_block_f32(blk: &[u8], y: &mut [f32]) {
    let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
    let dmin = half::f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
    let sc = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let scm = |j: usize| -> (f32, f32) {
        if j < 4 {
            ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
        } else {
            (((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)) as f32, ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)) as f32)
        }
    };
    for chunk in 0..4 {
        let is = chunk * 2;
        let (u1, u2) = (1u8 << (chunk * 2), 2u8 << (chunk * 2));
        let (s0, m0) = scm(is);
        let (s1, m1) = scm(is + 1);
        let (d1, mm1, d2, mm2) = (d * s0, dmin * m0, d * s1, dmin * m1);
        let ql = &qs[chunk * 32..chunk * 32 + 32];
        for l in 0..32 {
            let lo = ((ql[l] & 0xF) + if qh[l] & u1 != 0 { 16 } else { 0 }) as f32;
            let hi = ((ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 }) as f32;
            y[is * 32 + l] = d1 * lo - mm1;
            y[(is + 1) * 32 + l] = d2 * hi - mm2;
        }
    }
}

/// `LAIATH_G_EMB_FAST_CHECK=1`: once per process, every row of the Q5_K table through [`g_q5k_rows_f32`] and the
/// reference `embed_lookup`, compared bitwise; a mismatch is an error (the verify fails loudly).
fn g_emb_fast_check(tbl: &[u8], hidden: usize) -> Result<()> {
    static DONE: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    let r = DONE.get_or_init(|| {
        if !laiath_diag::diag_env!("LAIATH_G_EMB_FAST_CHECK").is_ok_and(|v| v == "1") {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let rows = tbl.len() / (hidden / 256 * 176);
        let nth = 32usize;
        let per = rows.div_ceil(nth);
        let bad: usize = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..nth).map(|k| sc.spawn(move || {
                let mut bad = 0usize;
                let ids: Vec<u32> = ((k * per)..((k + 1) * per).min(rows)).map(|i| i as u32).collect();
                for c in ids.chunks(48) {
                    let a = g_q5k_rows_f32(tbl, c, hidden).expect("fast rows");
                    let b = crate::model::utils::embed_lookup(tbl, 13, c, hidden).expect("reference rows");
                    bad += a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                }
                bad
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap_or(usize::MAX / 64)).sum()
        });
        eprintln!("[g_emb_fast_check] rows={rows} values_differing={bad} ms={:.0}", t0.elapsed().as_secs_f64() * 1e3);
        if bad == 0 { Ok(()) } else { Err(format!("{bad} values differ")) }
    });
    r.clone().map_err(|e| anyhow::anyhow!("LAIATH_G_EMB_FAST check failed: {e}"))
}

/// `LAIATH_G_EMB_DEV=1` (read once, default off): the snapshot verify's Q5_K token embedding is dequantised on the
/// device (packed rows through the pinned verify staging) instead of on the host.
fn g_verify_emb_dev() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G_EMB_DEV").is_ok_and(|v| v == "1"))
}

fn verify_pin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_PIN").map_or(true, |v| v != "0"))
}

impl Qwen4MoePrefillScratch {
    /// Byte sizes of the pinned staging regions (`PinSlot` order): rows enough for the solo snapshot verify
    /// (`VERIFY_M_MAX`) and main's batched verify (`Q4M_ROWS_FA_CAP` = N x M rows of the served max_concurrent 4).
    pub(crate) fn pin_sizes(&self) -> [usize; 3] {
        use super::qwen4moe_verify::VERIFY_M_MAX;
        self.pin_sizes_rows(VERIFY_M_MAX.max(laiath_kernels::qwen4moe::Q4M_ROWS_FA_CAP))
    }

    /// Pinned staging sizes for `rows` rows (the MTP batch verify stages up to 80).
    pub(crate) fn pin_sizes_rows(&self, rows: usize) -> [usize; 3] {
        [rows * self.hidden * 4, rows * self.emb_len * 4, 3 * rows * 4]
    }
}

/// `dst[..data.len()] = data`. Pinned (`pinned`, the knob on, the slot large enough): the bytes go to the slot's
/// region of the staging buffer `pin` and an in-queue copy is issued. Reuse rule: a region is rewritten only by the
/// next snapshot verify, and every verify ends in a blocking argmax readback (queue drained), so the earlier copy out
/// of it has completed. Otherwise a blocking copy.
pub(crate) fn upload<T: Copy>(
    pin: &mut Option<laiath_kernels::gpu::HostBuffer>, sizes: [usize; 3], slot: PinSlot, dst: &DeviceBuffer<T>,
    data: &[T], pinned: bool,
) -> Result<()> {
    let idx = slot as usize;
    let bytes = std::mem::size_of_val(data);
    if !(pinned && verify_pin() && bytes <= sizes[idx]) {
        dst.copy_from_host(data)?;
        return Ok(());
    }
    anyhow::ensure!(dst.len() >= data.len(), "qwen4moe verify upload: {} > device {}", data.len(), dst.len());
    if pin.is_none() {
        *pin = Some(laiath_kernels::gpu::HostBuffer::new(sizes.iter().sum())?);
    }
    let off: usize = sizes[..idx].iter().sum();
    let p = pin.as_ref().expect("pin allocated");
    unsafe { p.write(off, std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)) };
    p.async_copy_to_device(dst.as_mut_ptr() as *mut u8, off, bytes)?;
    Ok(())
}

pub fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4moe prefill {op} failed rc={rc}");
    }
    Ok(())
}

/// Process-wide spare of the qwen4moe prefill chunk scratch: (buffers, row capacity).
/// Not keyed by the session's `mtp_bp_reserve_cap`: the Qwen4Moe head never runs `mtp_prefill_soa`, so this
/// scratch never uses an MTP bp arena (`alloc_prefill_chunk_scratch` builds it with none). Keying it made the
/// q4m batch route (cap 0) and the generic AR route (cap = chunk size) miss each other's spare and hold two
/// chunk scratches at once (task 12-18 V15: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY on a 26 GB UMA device).
struct PfSpare(ScratchBuffers, usize);
// SAFETY: device allocations only; taken and returned by the engine thread that runs the prefill.
unsafe impl Send for PfSpare {}
static PF_SPARE: std::sync::Mutex<Option<PfSpare>> = std::sync::Mutex::new(None);

fn pf_spare_take(m_cap: usize) -> Option<(ScratchBuffers, usize)> {
    let mut g = PF_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_some_and(|s| s.1 >= m_cap) {
        return g.take().map(|s| (s.0, s.1));
    }
    None
}

fn pf_spare_put(buf: ScratchBuffers, cap: usize) {
    let mut g = PF_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().map_or(true, |s| s.1 <= cap) {
        *g = Some(PfSpare(buf, cap));
    }
}

/// Push `tok` and keep the last `keep` tokens (same rule as `Session::ple_history_push`).
pub(crate) fn push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// Host only: PLE row ids of a chunk, token by token in decode order: ids from `ple_row_ids(hist ++ tok)`,
/// then `tok` is pushed (keep `ngram_size - 1`) to both history carriers.
pub(crate) fn ple_chunk_row_ids(
    sess_hist: &mut Vec<u32>, gc_hist: &mut Vec<u32>, tokens: &[u32], params: &PleParams,
) -> Vec<[i32; PLE_N_HEADS]> {
    let keep = params.ngram_size - 1;
    let mut out = Vec::with_capacity(tokens.len());
    for &tok in tokens {
        let mut h = sess_hist.clone();
        h.push(tok);
        out.push(ple_row_ids(&h, params));
        push_keep(sess_hist, tok, keep);
        push_keep(gc_hist, tok, keep);
    }
    out
}

/// `hc_w` layout (u16 elements): down [256, 8192] at 0, inject [4, 8192] at `HC_W_INJECT_OFF`, up [8192, 256] at
/// `HC_W_UP_OFF`; every byte offset is 64 B aligned.
const HC_W_DOWN_ELEMS: usize = 256 * 8192;
const HC_W_INJECT_OFF: usize = HC_W_DOWN_ELEMS;
const HC_W_INJECT_ELEMS: usize = 4 * 8192;
const HC_W_UP_OFF: usize = HC_W_INJECT_OFF + HC_W_INJECT_ELEMS;
const HC_W_ELEMS: usize = HC_W_UP_OFF + 8192 * 256;

/// One hc weight (rows x n_in) to BF16 pointers: the resident bytes for `Bf16`, or a K1b widen into `dst` for `Q8`.
unsafe fn hc_widen_one(w: &HcWeight, dst: *mut u16, rows: usize, n_in: usize) -> Result<*const u16> {
    if let Some(p) = w.bf16() {
        return Ok(p);
    }
    let Some((d, q)) = w.q8() else { bail!("qwen4moe prefill hc weight has no readable layout") };
    let rc = unsafe {
        laiath_kernels::qwen4moe::laiath_qwen4moe_hc_q8_widen_bf16(d, q, dst, rows as i32, n_in as i32)
    };
    check_rc("hc q8 widen", rc)?;
    kernel_tier_once("hc_widen", "q8_0", "fast");
    Ok(dst as *const u16)
}

/// BF16 views of one hc group `(inject, down, up)` (inject null for `None`). `Bf16` weights return their resident
/// pointers; `Q8` weights are widened into the reused `hc_w` on the in-order main queue, so the group's readers that
/// follow see the data and the next group's widen follows them. Mixed variants bail.
pub unsafe fn hc_group_bf16(
    s: &Qwen4MoePrefillScratch, inject: Option<&HcWeight>, down: &HcWeight, up: &HcWeight,
) -> Result<(*const u16, *const u16, *const u16)> {
    let all_q8 = down.q8().is_some() && up.q8().is_some() && inject.map_or(true, |w| w.q8().is_some());
    let all_bf16 = down.bf16().is_some() && up.bf16().is_some() && inject.map_or(true, |w| w.bf16().is_some());
    if !all_q8 && !all_bf16 {
        bail!("qwen4moe prefill hc group mixes Q8_0 and BF16 weights");
    }
    let (pi, pd, pu) = if all_q8 {
        let Some(buf) = s.hc_w.as_ref() else { bail!("qwen4moe prefill: Q8_0 hc weights without the hc_w widen buffer") };
        let base = buf.as_mut_ptr();
        unsafe {
            (base.add(HC_W_INJECT_OFF), base, base.add(HC_W_UP_OFF))
        }
    } else {
        (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
    };
    let w_inject = match inject {
        Some(w) => unsafe { hc_widen_one(w, pi, 4, HC * s.hidden)? },
        None => std::ptr::null(),
    };
    let w_down = unsafe { hc_widen_one(down, pd, s.low_rank, HC * s.hidden)? };
    let w_up = unsafe { hc_widen_one(up, pu, HC * s.hidden, s.low_rank)? };
    Ok((w_inject, w_down, w_up))
}

/// Fused prefill hc mix (default on; `LAIATH_Q4M_HC_FUSED=0` restores the 3-kernel chain): for n > 1 step A writes
/// xn_bf16 + per-stream 1/rms instead of xn f32, and steps D + E are one XMX kernel (`hc_up_collapse`) that
/// recomputes xn from the residual bit-identically, so neither xn f32 nor the gate touches memory.
fn hc_fused() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LAIATH_Q4M_HC_FUSED").map_or(true, |v| v != "0"))
}

/// Fused path: `hc_up_collapse` also writes the RNE bf16 copy of the mix output into `scratch_bf16` (GDN layers) /
/// `scratch2_bf16` (MoE input), taken by the GDN input projections / the shared expert gate+up instead of their own
/// f32 -> bf16 staging (same bits). `LAIATH_Q4M_HC_BF16OUT=0` keeps the staging.
fn hc_bf16_out() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("LAIATH_Q4M_HC_BF16OUT").map_or(true, |v| v != "0"))
}

/// K5 step A over rows `[r0, r0 + n)`: residual update + grouped norm + inject logits. `block_out` is already
/// offset to row `r0` by the caller (null in NORM_ONLY mode).
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_a(
    s: &Qwen4MoePrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, eps: f32, r0: usize, n: usize,
) -> Result<()> {
    unsafe { hc_a_x(s, mode, block_out, p, gamma, w_inject, with_xn, inj_out, eps, r0, n, false) }
}

/// [`hc_a`] of the prefill chunk path (`pf`): for n > 1 step A also writes the bf16 copy of xn (the full-m oneDNN
/// GEMM operand of [`hc_bcde_x`]), and with [`hc_fused`] the per-stream 1/rms instead of xn f32. Pair it with
/// [`hc_bcde_x`] with the same `pf` and rows; every other caller (MTP, verify, head) keeps `pf = false`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hc_a_x(
    s: &Qwen4MoePrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, with_xn: bool, inj_out: bool, eps: f32, r0: usize, n: usize, pf: bool,
) -> Result<()> {
    let wide = r0 * HC * s.hidden;
    let bf = pf && n > 1;
    let fused = bf && hc_fused();
    let xn_bf = if with_xn && bf { unsafe { s.xn_bf16.as_mut_ptr().add(wide) } } else { std::ptr::null_mut() };
    let inj = if inj_out { unsafe { s.inj[1 - p].as_mut_ptr().add(r0 * HC) } } else { std::ptr::null_mut() };
    let rc = unsafe {
        if fused {
            k5::laiath_esimd_hc_combine_norm_rms(
                mode,
                s.res.as_mut_ptr().add(wide),
                block_out,
                s.inj[p].as_ptr().add(r0 * HC),
                gamma,
                w_inject,
                std::ptr::null_mut(),
                xn_bf,
                inj,
                if with_xn { s.rms.as_mut_ptr().add(r0 * HC) } else { std::ptr::null_mut() },
                n as i32,
                HC as i32,
                s.hidden as i32,
                eps,
            )
        } else {
            k5::laiath_esimd_hc_combine_norm(
                mode,
                s.res.as_mut_ptr().add(wide),
                block_out,
                s.inj[p].as_ptr().add(r0 * HC),
                gamma,
                w_inject,
                if with_xn { s.xn.as_mut_ptr().add(wide) } else { std::ptr::null_mut() },
                xn_bf,
                inj,
                n as i32,
                HC as i32,
                s.hidden as i32,
                eps,
            )
        }
    };
    check_rc("hc_combine_norm", rc)?;
    kernel_tier_once("hc_mix", "f32", "fast");
    Ok(())
}

/// q4m-dec-H4 LAIATH_H_MOE_DEFER: [`hc_a_x`] COMBINE over all `n` rows of the prefill chunk (`pf`, fused form, with xn
/// and inj out) whose block_out is fl(C + `s_blk`) with C the deferred routed MoE combine `d` (bit-equal to hc_a_x on
/// the materialised block_out).
#[allow(clippy::too_many_arguments)]
unsafe fn hc_a_moe(
    s: &Qwen4MoePrefillScratch, d: &k5::MoeDeferred, s_blk: *const f32, p: usize, gamma: *const f32,
    w_inject: *const u16, eps: f32, n: usize,
) -> Result<()> {
    let rc = unsafe {
        k5::laiath_esimd_hc_combine_norm_rms_moe(
            s.res.as_mut_ptr(), s_blk, d, s.inj[p].as_ptr(), gamma, w_inject, s.xn_bf16.as_mut_ptr(),
            s.inj[1 - p].as_mut_ptr(), s.rms.as_mut_ptr(), n as i32, HC as i32, s.hidden as i32, eps)
    };
    check_rc("hc_combine_norm_moe", rc)?;
    kernel_tier_once("hc_mix", "f32", "fast");
    Ok(())
}

/// q4m-dec-H4: a deferred MoE combine must be consumed by the next layer's mixer COMBINE ([`hc_a_moe`]); the request
/// conditions guarantee it, so one left over here is a bug (block_out holds S only) -> error, never silent.
fn h_pend_check(pend: &mut Option<k5::MoeDeferred>) -> Result<()> {
    if pend.take().is_some() {
        bail!("qwen4moe prefill: deferred MoE combine left without a fused consumer (LAIATH_H_MOE_DEFER bug)");
    }
    Ok(())
}

/// K5 steps B-E over rows `[r0, r0 + n)`: down (BF16), low-rank act, up, collapse into `out` (offset to `r0`).
/// One row uses the decode matvec; several rows use the BF16 GEMM.
pub unsafe fn hc_bcde(
    s: &Qwen4MoePrefillScratch, w_down: *const u16, w_up: *const u16, out: *mut f32, r0: usize, n: usize,
) -> Result<()> {
    unsafe { hc_bcde_x(s, std::ptr::null(), w_down, w_up, out, std::ptr::null_mut(), r0, n, false).map(|_| ()) }
}

/// [`hc_bcde`] of the prefill chunk path (`pf`, after [`hc_a_x`] with the same `pf`): for n > 1 the bf16 operands
/// come straight from the producing kernels (combine_norm writes xn_bf16, lowrank_act writes lo_bf16, both RNE like
/// the staging they replace) into full-m deterministic oneDNN bf16 GEMMs, then (with [`hc_fused`]) the XMX up +
/// collapse. `gamma` is the norm weight step A used (the fused collapse recomputes xn with it).
/// `out_bf16` (nullable): the fused path also writes the RNE bf16 copy of `out` there; returns whether it did.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn hc_bcde_x(
    s: &Qwen4MoePrefillScratch, gamma: *const f32, w_down: *const u16, w_up: *const u16, out: *mut f32,
    out_bf16: *mut u16, r0: usize, n: usize, pf: bool,
) -> Result<bool> {
    let wide = HC * s.hidden;
    let xn = unsafe { s.xn.as_ptr().add(r0 * wide) };
    let lo = unsafe { s.lo.as_mut_ptr().add(r0 * s.low_rank) };
    let gate = unsafe { s.gate.as_mut_ptr().add(r0 * wide) };
    let (nr, wd, lr) = (s.low_rank as i32, wide as i32, s.low_rank as i32);
    let bf = pf && n > 1;
    let xn_b = unsafe { s.xn_bf16.as_ptr().add(r0 * wide) };
    let lo_b = unsafe { s.lo_bf16.as_mut_ptr().add(r0 * s.low_rank) };
    let kg = hc_down_sk();
    if bf && n >= 256 && kg >= 2 && wide % (kg * 32) == 0 {
        // Split-K over the 4 x hidden contraction (one batched deterministic launch, 2.1x faster at m = 2548),
        // partials summed in fixed order inside the act kernel. Not bit-identical to the single-K GEMM.
        check_rc("hc down splitk", unsafe {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_bt_splitk_det(
                xn_b, w_down, s.lo_sk.as_ptr() as *mut f32, n as i32, wd, nr, kg as i32)
        })?;
        check_rc("hc lowrank_act_sk", unsafe {
            laiath_kernels::qwen4moe::laiath_qwen4moe_hc_lowrank_act_sk(
                s.lo_sk.as_ptr(), lo, lo_b, (n * s.low_rank) as i32, kg as i32, HC as i32)
        })?;
    } else {
    check_rc("hc down", unsafe {
        if n == 1 {
            bf16w::laiath_bf16w_matvec_f32io_m(w_down, xn, lo, 1, nr, wd)
        } else if bf {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt_det(xn_b, w_down, lo, 1, n as i32, wd, nr)
        } else {
            crate::model::utils::bf16w_gemm_g(w_down, xn, lo, n as i32, nr, wd, crate::model::utils::IQ_GEMM_GRAIN)
        }
    })?;
    check_rc("hc lowrank_act", unsafe {
        k5::laiath_esimd_hc_lowrank_act(lo, if bf { lo_b } else { std::ptr::null_mut() }, (n * s.low_rank) as i32, HC as i32)
    })?;
    }
    if bf && hc_fused() {
        let ob = if hc_bf16_out() { out_bf16 } else { std::ptr::null_mut() };
        check_rc("hc up_collapse", unsafe {
            k5::laiath_esimd_hc_up_collapse(
                s.res.as_ptr().add(r0 * wide), s.rms.as_ptr().add(r0 * HC), gamma, lo_b, w_up, out, ob, n as i32,
                HC as i32, s.hidden as i32, lr,
            )
        })?;
        return Ok(!ob.is_null());
    }
    check_rc("hc up", unsafe {
        if n == 1 {
            bf16w::laiath_bf16w_matvec_f32io_m(w_up, lo, gate, 1, wd, lr)
        } else if bf {
            laiath_kernels::onednn::laiath_onednn_matmul_bf16_batched_bt_det(lo_b, w_up, gate, 1, n as i32, lr, wd)
        } else {
            crate::model::utils::bf16w_gemm_g(w_up, lo, gate, n as i32, wd, lr, crate::model::utils::IQ_GEMM_GRAIN)
        }
    })?;
    check_rc("hc_pre", unsafe {
        k5::laiath_esimd_hc_pre(xn, gate, out, std::ptr::null_mut(), n as i32, HC as i32, s.hidden as i32)
    })?;
    Ok(false)
}

/// `LAIATH_Q4M_VERIFY_PERROW_HC` (default on; `0` disables): the per-row snapshot MTP verify runs every hc mix
/// as `m` AR decode mixes ([`hc_mix_rows`]) instead of the combine-norm + widen + GEMM chain.
pub(crate) fn verify_perrow_hc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_PERROW_HC").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_HC_MROW` (default on; `0` disables): [`hc_mix_rows`] runs the Q8_0 mix of all `m` rows
/// (2..=`HC_MIX_MROW_ROWS_MAX`; 6..=20 as row groups of the same kernels, K-M16) in one m-row launch (`laiath_qwen4moe_hc_mix_mrow_q8`, weights read once, each row bit-identical to the
/// AR decode mix) instead of `m` AR decode mixes.
pub(crate) fn verify_hc_mrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_HC_MROW").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_PTL_KERNELS` (read once, default OFF; `1` enables): the verify hc mix uses the PTL-branch m-row
/// kernel (K-M5, `laiath_qwen4moe_hc_mix_decode_q8_m`) instead of PR #297's `*_mrow` hc mix, so the two can be
/// A/B-measured.
pub(crate) fn verify_ptl_kernels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_PTL_KERNELS").map_or(false, |v| v == "1"))
}

/// K5 steps A-E of one mix over rows `0..m` as `m` AR decode mixes (`laiath_qwen4moe_hc_mix_decode_q8`, or the
/// BF16 `laiath_qwen4moe_hc_mix_decode`; the AR step's kernel, so every row equals the AR mix on the same input).
/// Row t: residual `s.res` row t, `block_out` row t (null stays null for NORM_ONLY), inject logits
/// `s.inj[p]` row t -> `s.inj[1 - p]` row t when `w_inject` is set, collapse into `out` row t. `s.lo` (at least
/// low_rank + hc floats) is the shared mix scratch, reused row after row on the in-order queue. The caller checked
/// the AR mix shape.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_mix_rows(
    s: &Qwen4MoePrefillScratch, mode: i32, block_out: *const f32, p: usize, gamma: *const f32,
    w_inject: Option<&HcWeight>, w_down: &HcWeight, w_up: &HcWeight, out: *mut f32, eps: f32, m: usize, il: usize,
    what: &str,
) -> Result<()> {
    use laiath_kernels::qwen4moe as q4m_k;
    let (hidden, wide) = (s.hidden, HC * s.hidden);
    // PTL K-M5 m-row decode_q8 (LAIATH_Q4M_VERIFY_PTL_KERNELS): Q8_0 weights at the kernel shape, 2 <= m <= 5,
    // `s.gate` ([m, hc * hidden], >= m * HC_MIX_DECODE_SCRATCH) is its scratch.
    if verify_ptl_kernels()
        && (2..=q4m_k::HC_MIX_DECODE_Q8_M_MAX).contains(&m)
        && (HC, s.hidden, s.low_rank) == q4m_k::HC_MIX_DECODE_SHAPE
        && s.gate.len() >= m * q4m_k::HC_MIX_DECODE_SCRATCH
    {
        if let (Some(dn), Some(up), true) = (w_down.q8(), w_up.q8(), w_inject.map_or(true, |w| w.q8().is_some())) {
            let inj = w_inject.and_then(|w| w.q8()).unwrap_or((std::ptr::null(), std::ptr::null()));
            let inj_out = if w_inject.is_none() { std::ptr::null_mut() } else { s.inj[1 - p].as_mut_ptr() };
            let rc = unsafe {
                q4m_k::laiath_qwen4moe_hc_mix_decode_q8_m(
                    mode, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1, up.0, up.1,
                    s.gate.as_mut_ptr(), out, inj_out, m as i32, HC as i32, hidden as i32, s.low_rank as i32, eps,
                )
            };
            if rc != 0 {
                bail!("qwen4moe verify layer {il} {what} hc_mix ptl m-row (m={m}) failed rc={rc}");
            }
            kernel_tier_once("hc_mix", "ptl_decode_q8_m", "fast");
            return Ok(());
        }
    }
    // m-row launch (LAIATH_Q4M_VERIFY_HC_MROW): Q8_0 weights, 2 <= m <= HC_MIX_MROW_ROWS_MAX (m 6..=8 of the DFlash2
    // verify run the kernel's row groups, each row bit-identical to the AR mix; K-M16), `s.lo` holds m lo rows.
    // -5 (grid not co-resident on this device) falls through to the per-row mixes below.
    // every device but the PTL iGPU runs main's dGPU kernel, whose band is 2..=20 (6..=20 its
    // row groups; the DFlash2 verify width up to 8 uses them, K-M16).
    let mrow_max = q4m_k::q4m_cap(q4m_k::HC_MIX_MROW_ROWS_MAX, q4m_k::dgpu_caps::HC_MIX_MROW_ROWS_MAX);
    if verify_hc_mrow() && (2..=mrow_max).contains(&m) && s.lo.len() >= m * s.low_rank {
        if let (Some(dn), Some(up)) = (w_down.q8(), w_up.q8()) {
            let inj = match w_inject {
                None => (std::ptr::null(), std::ptr::null()),
                Some(w) => match w.q8() {
                    Some(pair) => pair,
                    None => bail!("qwen4moe verify layer {il} {what} hc_mix: inject is BF16 but down/up are Q8_0"),
                },
            };
            let inj_out = if w_inject.is_none() { std::ptr::null_mut() } else { s.inj[1 - p].as_mut_ptr() };
            let rc = unsafe {
                q4m_k::laiath_qwen4moe_hc_mix_mrow_verify_q8(
                    mode, m as i32, s.res.as_mut_ptr(), block_out, s.inj[p].as_ptr(), gamma, inj.0, inj.1, dn.0, dn.1,
                    up.0, up.1, s.lo.as_mut_ptr(), out, inj_out, HC as i32, hidden as i32, s.low_rank as i32, eps,
                )
            };
            if rc == 0 {
                kernel_tier_once("hc_mix", "mrow_q8", "fast");
                return Ok(());
            }
            if rc != -5 {
                bail!("qwen4moe verify layer {il} {what} hc_mix m-row (m={m}) failed rc={rc}");
            }
        }
    }
    // S1: the per-row hc mixes; reached on the iGPU with HC_MROW=0 (the explicit knob), a BF16 down/up or m > the cap.
    igpu_verify_rowloop_refuse("hc_mix_rows", m, in_verify_scope(), !verify_hc_mrow())?;
    for t in 0..m {
        let (res, bo, inj_prev, o) = unsafe {
            (
                s.res.as_mut_ptr().add(t * wide),
                if block_out.is_null() { block_out } else { block_out.add(t * hidden) },
                s.inj[p].as_ptr().add(t * HC),
                out.add(t * hidden),
            )
        };
        let inj_out = if w_inject.is_none() { std::ptr::null_mut() } else { unsafe { s.inj[1 - p].as_mut_ptr().add(t * HC) } };
        let rc = if let (Some(dn), Some(up)) = (w_down.q8(), w_up.q8()) {
            let inj = match w_inject {
                None => (std::ptr::null(), std::ptr::null()),
                Some(w) => match w.q8() {
                    Some(pair) => pair,
                    None => bail!("qwen4moe verify layer {il} {what} hc_mix: inject is BF16 but down/up are Q8_0"),
                },
            };
            unsafe {
                q4m_k::laiath_qwen4moe_hc_mix_decode_q8(
                    mode, res, bo, inj_prev, gamma, inj.0, inj.1, dn.0, dn.1, up.0, up.1,
                    s.lo.as_mut_ptr(), o, inj_out, HC as i32, hidden as i32, s.low_rank as i32, eps,
                )
            }
        } else if let (Some(dn), Some(up)) = (w_down.bf16(), w_up.bf16()) {
            let inj = match w_inject {
                None => std::ptr::null(),
                Some(w) => match w.bf16() {
                    Some(ptr) => ptr,
                    None => bail!("qwen4moe verify layer {il} {what} hc_mix: inject is Q8_0 but down/up are BF16"),
                },
            };
            unsafe {
                q4m_k::laiath_qwen4moe_hc_mix_decode(
                    mode, res, bo, inj_prev, gamma, inj, dn, up,
                    s.lo.as_mut_ptr(), o, inj_out, HC as i32, hidden as i32, s.low_rank as i32, eps,
                )
            }
        } else {
            bail!("qwen4moe verify layer {il} {what} hc_mix: down/up mix Q8_0 and BF16 weights");
        };
        if rc != 0 {
            bail!("qwen4moe verify layer {il} {what} hc_mix row {t} failed rc={rc}");
        }
    }
    kernel_tier_once("hc_mix", "rows", perrow_tier("fast"));
    Ok(())
}

const HC_DOWN_SK_MAX: usize = 4;
/// `LAIATH_Q4M_HC_DOWN_SK=<kg>`: split-K ways of the prefill HC down GEMM (default 2; 0 / 1 = the single-K
/// deterministic GEMM; capped at HC_DOWN_SK_MAX).
fn hc_down_sk() -> usize {
    static KG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KG.get_or_init(|| std::env::var("LAIATH_Q4M_HC_DOWN_SK").ok().and_then(|v| v.parse().ok()).unwrap_or(2).min(HC_DOWN_SK_MAX))
}

/// `LAIATH_Q4M_PF_PIN=0`: blocking pageable uploads of the packed PLE / embedding rows (old path).
fn pf_pin_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_PF_PIN").map_or(true, |v| v != "0"))
}

/// `LAIATH_PLE_RAW=0`: old PLE prefill input (host dequant to f32 + 4 B/value H2D). Default: packed rows + device dequant.
fn ple_raw_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_PLE_RAW").map_or(true, |v| v != "0"))
}

/// The PLE raw route (packed rows from the mmap'd table + device dequant) applies: prefill only (a snapshot verify keeps
/// the f32 gather), `LAIATH_PLE_RAW` on, an IQ4_NL table (18 B per 32 values) read from the mmap (not the SSD source).
/// q4m_dec G3 (`LAIATH_G3_PLE_RAW_VERIFY=1`, default off): the snapshot verify also takes the PLE raw route
/// (main-thread memcpy gather of the packed IQ4_NL rows + device dequant) instead of waiting for the prefetch worker's
/// f32 rows at the PLE layer. IQ4_NL dequant = int8 code x f16 scale, exact in f32 on either side -> same values.
fn g3_ple_raw_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_G3_PLE_RAW_VERIFY").is_ok_and(|v| v == "1"))
}

fn ple_raw_route(weights: &ModelWeights, g4: &Qwen4MoeGlobals, verify: bool) -> bool {
    (!verify || g3_ple_raw_verify())
        && ple_raw_enabled()
        && g4.ple_source != crate::model::arch::qwen4moe_ple::PleSourceKind::Ssd
        && !g4.ple_prefetch.as_ref().is_some_and(|p| p.is_ssd())
        && g4.ple.row_bytes == g4.ple_params.head_dim / 32 * 18
        && weights.weight_cache().is_some()
}

/// PLE at the PLE layer over a chunk of `m` rows (C-PLE): host row ids and gather, K4 key/value, K7 on the residual.
#[allow(clippy::too_many_arguments)]
pub fn ple_block(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    q4: &Qwen4MoeLayerWeights,
    ple_ids: &[[i32; PLE_N_HEADS]],
    gc: &mut GpuSessionCache,
    s: &mut Qwen4MoePrefillScratch,
    eps: f32,
    snaps: Option<&Qwen4MoeRowSnaps>,
    ltg: Option<&GpuDevice>,
) -> Result<()> {
    let pp = &g4.ple_params;
    let lt0 = std::time::Instant::now();
    let mut ltv: Vec<f64> = Vec::new();
    let mut ltm = |g: Option<&GpuDevice>| { if let Some(g) = g { g.sync(); ltv.push(lt0.elapsed().as_secs_f64() * 1e3); } };
    let m = ple_ids.len();
    let (Some(ple_key), Some(ple_value), Some(conv1d), Some(nk), Some(nq), Some(nc)) = (
        q4.ple_key.as_ref(), q4.ple_value.as_ref(), q4.ple_conv1d.as_ref(),
        q4.ple_norm_key.as_ref(), q4.ple_norm_query.as_ref(), q4.ple_norm_conv.as_ref(),
    ) else {
        bail!("qwen4moe PLE layer {}: missing ple tensors", pp.layer);
    };
    let conv_elems = ple_state_elems(pp);
    let Some(conv_state) = gc.ple_conv_state.as_ref() else {
        bail!("qwen4moe PLE: GpuSessionCache has no ple_conv_state");
    };
    if conv_state.len() < conv_elems {
        bail!("qwen4moe PLE: ple_conv_state len {} < {conv_elems}", conv_state.len());
    }

    // Row ids were formed at chunk entry (and issued to the prefetcher before layer 0).
    let emb_len = s.emb_len;
    if ple_raw_route(weights, g4, snaps.is_some()) {
        // Packed rows only (72 B per 128-value row): host memcpy gather, ~2.9 MB H2D, IQ4_NL dequant on device.
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4moe PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let rb = g4.ple.row_bytes;
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        let n = m * PLE_N_HEADS;
        let pin = s.ple_raw_pin.as_ref().filter(|b| b.size() >= n * rb);
        let dst: &mut [u8] = match pin {
            // SAFETY: the pinned buffer holds >= n * rb bytes and no copy reads it now (WAR note on the field).
            Some(b) => unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr(), n * rb) },
            None => &mut s.ple_raw_host[..n * rb],
        };
        for (t, row_ids) in ple_ids.iter().enumerate() {
            for (k, &id) in row_ids.iter().enumerate() {
                let lo = id as usize * rb;
                let src = table.get(lo..lo + rb).ok_or_else(|| anyhow::anyhow!("qwen4moe PLE row {id} outside the table"))?;
                let o = (t * PLE_N_HEADS + k) * rb;
                dst[o..o + rb].copy_from_slice(src);
            }
        }
        ltm(ltg);
        if let Some(b) = pin {
            b.async_copy_to_device(s.ple_raw.as_mut_ptr(), 0, n * rb)?;
        } else {
            s.ple_raw.copy_from_host(&s.ple_raw_host[..n * rb])?;
        }
        check_rc("ple raw dequant", unsafe {
            laiath_kernels::dequant_iq::laiath_dequant_iq_rows_f32(
                20, s.ple_raw.as_ptr(), std::ptr::null(), s.emb.as_mut_ptr(), n as i32, n as i32, pp.head_dim as i32)
        })?;
        // q4m_dec G3 `LAIATH_G3_CHECK=1` (diagnostic): first 20 verify calls compare the device-dequantised rows with the
        // host f32 gather the verify used before (gather_rows on the same table).
        if snaps.is_some() && laiath_diag::diag_env!("LAIATH_G3_CHECK").is_ok_and(|v| v == "1") {
            static NCHK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if NCHK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                let mut host = vec![0f32; m * emb_len];
                for (i, row_ids) in ple_ids.iter().enumerate() {
                    gather_rows(table, g4.ple.row_bytes, pp.head_dim, row_ids, &mut host[i * emb_len..(i + 1) * emb_len])
                        .map_err(|e| anyhow::anyhow!("g3 chk gather: {e}"))?;
                }
                let mut dev = vec![0f32; m * emb_len];
                s.emb.copy_to_host(&mut dev).map_err(|e| anyhow::anyhow!("g3 chk d2h: {e:?}"))?;
                let neq = host.iter().zip(dev.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                eprintln!("[g3_check] ple raw verify m={m} values_differing={neq}/{}", m * emb_len);
            }
        }
        ltm(ltg);
    } else {
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async() || p.is_ssd()) {
        let rows = pf.collect_prefill(ple_ids).map_err(|e| anyhow::anyhow!("qwen4moe PLE prefetch: {e}"))?;
        s.emb_host[..m * emb_len].copy_from_slice(&rows);
    } else {
        if g4.ple_source == crate::model::arch::qwen4moe_ple::PleSourceKind::Ssd {
            bail!("qwen4moe PLE: ple_source=ssd but no SSD prefetcher is attached");
        }
        let Some(wc) = weights.weight_cache() else {
            bail!("qwen4moe PLE: no weight cache (the PLE table is read from the mmap)");
        };
        let table = wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes());
        for (i, row_ids) in ple_ids.iter().enumerate() {
            gather_rows(table, g4.ple.row_bytes, pp.head_dim, row_ids, &mut s.emb_host[i * emb_len..(i + 1) * emb_len])
                .map_err(|e| anyhow::anyhow!("qwen4moe PLE gather: {e}"))?;
        }
    }
    ltm(ltg);
    let sizes = s.pin_sizes();
    upload(&mut s.pin, sizes, PinSlot::Ple, &s.emb, &s.emb_host[..m * emb_len], snaps.is_some())?;
    ltm(ltg);
    }

    let hidden = s.hidden;
    if snaps.is_some() && verify_ple_rows() {
        // Snapshot verify (LAIATH_Q4M_VERIFY_PLE_ROWS): key / value of row t as the AR decode's m = 1 BF16 matvec
        // (qwen4moe.rs `ple_block`), so the row equals the decode step (the m-row GEMM below stages the activations
        // to bf16 at IQ_GEMM_GRAIN).
        let wide = HC * hidden;
        // K-M13 (LAIATH_Q4M_VERIFY_PLE_MROW): the m rows in ONE call of the same BF16 matvec entry per weight
        // (`laiath_bf16w_matvec_f32io_m`, the m = 1 decode's kernel: same K split G, per-row expressions independent
        // of the row count), each weight read once instead of m times.
        let mrow = verify_ple_mrow() && m <= 8;
        if mrow {
            check_rc("ple key matvec rows", unsafe {
                laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(
                    ple_key.as_ptr() as *const u16, s.emb.as_ptr(), s.key.as_mut_ptr(), m as i32, wide as i32,
                    emb_len as i32,
                )
            })?;
            check_rc("ple value matvec rows", unsafe {
                laiath_kernels::bf16w::laiath_bf16w_matvec_f32io_m(
                    ple_value.as_ptr() as *const u16, s.emb.as_ptr(), s.val.as_mut_ptr(), m as i32, hidden as i32,
                    emb_len as i32,
                )
            })?;
        }
        if !mrow {
            // S2: only with LAIATH_Q4M_VERIFY_PLE_MROW=0 (the knob) or m > 8.
            igpu_verify_rowloop_refuse("ple_matvec_rows", m, true, !verify_ple_mrow())?;
        }
        for t in (0..m).filter(|_| !mrow) {
            check_rc("ple key matvec row", unsafe {
                crate::model::utils::quant_matvec(
                    DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr().add(t * emb_len), s.key.as_mut_ptr().add(t * wide),
                    wide as i32, emb_len as i32,
                )
            })?;
            check_rc("ple value matvec row", unsafe {
                crate::model::utils::quant_matvec(
                    DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr().add(t * emb_len), s.val.as_mut_ptr().add(t * hidden),
                    hidden as i32, emb_len as i32,
                )
            })?;
        }
    } else {
        // LAIATH_Q4M_PF_SMALL: stage emb to RNE bf16 once for both GEMMs (the f32 path stages it per GEMM tile;
        // same grain tiling and det GEMM, bit-identical). m < grain keeps the f32 path.
        let g = crate::model::utils::IQ_GEMM_GRAIN;
        let staged = crate::model::session_cache::q4m_pf_small_enabled() && m >= g as usize && {
            let eb = s.emb_bf16.as_mut_ptr();
            check_rc("ple emb bf16", unsafe {
                laiath_kernels::qwen4moe::laiath_qwen4moe_f32_to_bf16_rne(s.emb.as_ptr(), eb, (m * emb_len) as i64)
            })?;
            let rk = unsafe { laiath_kernels::qwen4moe::laiath_qwen4moe_bf16w_gemm_bf16in(
                ple_key.as_ptr() as *const u16, eb, s.key.as_mut_ptr(), m as i32, (HC * hidden) as i32, emb_len as i32, g) };
            if rk == 0 {
                check_rc("ple value gemm bf16in", unsafe { laiath_kernels::qwen4moe::laiath_qwen4moe_bf16w_gemm_bf16in(
                    ple_value.as_ptr() as *const u16, eb, s.val.as_mut_ptr(), m as i32, hidden as i32, emb_len as i32, g) })?;
                true
            } else if rk == -4 {
                false
            } else {
                check_rc("ple key gemm bf16in", rk)?;
                false
            }
        };
        if !staged {
        check_rc("ple key gemm", unsafe {
            crate::model::utils::quant_matvec_batched_g(
                DTYPE_BF16, ple_key.as_ptr(), &None, s.emb.as_ptr(), s.key.as_mut_ptr(),
                m as i32, (HC * hidden) as i32, emb_len as i32, crate::model::utils::IQ_GEMM_GRAIN,
            )
        })?;
        check_rc("ple value gemm", unsafe {
            crate::model::utils::quant_matvec_batched_g(
                DTYPE_BF16, ple_value.as_ptr(), &None, s.emb.as_ptr(), s.val.as_mut_ptr(),
                m as i32, hidden as i32, emb_len as i32, crate::model::utils::IQ_GEMM_GRAIN,
            )
        })?;
        }
    }
    ltm(ltg);
    if let Some(sn) = snaps.filter(|_| m >= 2) {
        // Verify with per-row snapshots: one decode-shaped mix per row (the AR decode call), the conv state after
        // row t (t < m - 1) copied into slot t for the rollback (no replay).
        let wide = HC * hidden;
        // K-M13 (LAIATH_Q4M_VERIFY_PLE_MROW): the m per-row mixes and the m - 1 slot copies as ONE m-row mix that
        // writes the slots itself (`laiath_ple_mix_rows_snap_f32`: every output equal to the per-row loop below).
        let slots = sn.ple_slot_ptrs(m - 1, conv_elems);
        if let Some(slots) = slots.filter(|_| verify_ple_mrow() && conv_state.len() == conv_elems) {
            let rc = unsafe {
                k7::laiath_ple_mix_rows_snap_f32(
                    s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
                    conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
                    m as i32, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps, &slots,
                )
            };
            check_rc("ple_mix rows snap", rc)?;
            kernel_tier_once("ple_mix", "f32", "fast");
            return Ok(());
        }
        // S3: unreachable at m <= 8 in the default env on the iGPU (ple_slot_ptrs cap = ple_mix_snap_max() = 7).
        igpu_verify_rowloop_refuse("ple_mix_rows", m, true, !verify_ple_mrow())?;
        for t in 0..m {
            let rc = unsafe {
                k7::laiath_ple_mix_f32(
                    s.key.as_mut_ptr().add(t * wide), s.val.as_ptr().add(t * hidden), s.res.as_mut_ptr().add(t * wide),
                    nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
                    conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr().add(t * HC),
                    1, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
                )
            };
            check_rc("ple_mix row", rc)?;
            if t + 1 < m {
                sn.save_ple(t, conv_state)?;
            }
        }
        kernel_tier_once("ple_mix", "f32", perrow_tier("fast"));
        return Ok(());
    }
    // LAIATH_Q4M_PLE_CONV_TB=0: the original per-(token, channel) conv/output kernel (the default is bit-identical).
    static TB: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let tb = *TB.get_or_init(|| std::env::var("LAIATH_Q4M_PLE_CONV_TB").map_or(true, |v| v != "0")) && pp.conv_kernel <= 8;
    let mix = if tb { k7::laiath_ple_mix_f32_tb } else { k7::laiath_ple_mix_f32 };
    let rc = unsafe {
        mix(
            s.key.as_mut_ptr(), s.val.as_ptr(), s.res.as_mut_ptr(), nk.as_ptr(), nq.as_ptr(), nc.as_ptr(),
            conv1d.as_ptr() as *const u16, conv_state.as_mut_ptr(), s.ple_gate.as_mut_ptr(),
            m as i32, HC as i32, hidden as i32, pp.conv_kernel as i32, pp.ngram_size as i32, eps,
        )
    };
    check_rc("ple_mix", rc)?;
    ltm(ltg);
    if ltg.is_some() { eprintln!("[pf_layer_timing] ple gather/h2d/gemms/mix cum_ms={ltv:.2?}"); }
    kernel_tier_once("ple_mix", "f32", "fast");
    Ok(())
}

/// `LAIATH_Q4M_VERIFY_PLE_ROWS` (read once; default on, `0` disables): in the per-row snapshot verify the PLE key /
/// value projections run per row as the AR decode's m = 1 BF16 matvec instead of the m-row BF16 GEMM.
pub(crate) fn verify_ple_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_PLE_ROWS").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_PLE_MROW` (read once; default on, `0` disables; K-M13): in the per-row snapshot verify the PLE
/// key / value projections run as one m-row call of the decode's BF16 matvec entry and the m per-row mixes plus the
/// m - 1 conv-state slot copies run as one `laiath_ple_mix_rows_snap_f32` (same values, 6m + m - 1 launches -> 5).
pub(crate) fn verify_ple_mrow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| laiath_diag::diag_env!("LAIATH_Q4M_VERIFY_PLE_MROW").map_or(true, |v| v != "0"))
}

/// `LAIATH_Q4M_VERIFY_FA_AR` (read once; default off, `1` enables): the per-row snapshot verify runs every FA-layer
/// row as the AR decode step (`fa_indexer_decode` at pos0 + t with the decode's bf16 shadow sync of `scratch` and
/// `attn_out`), rows in position order, so row t reads the K/V and index rows the earlier rows wrote, as decode
/// does; the m-row route (`fa_indexer_verify_mrow`) projects f32 rows and differs from the decode in the low bits.
pub(crate) fn verify_fa_ar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LAIATH_Q4M_VERIFY_FA_AR").is_ok_and(|v| v == "1"))
}

/// Tier label of a per-row site: `perrow` on the iGPU (RT-248), the PR #349 label `dgpu_label` on every other device
/// so the B70 log output is unchanged.
fn perrow_tier(dgpu_label: &'static str) -> &'static str {
    if laiath_kernels::gpu::q4m_igpu_batch_kernels() { "perrow" } else { dgpu_label }
}

/// The `3 x m` i32 position table of a verify chunk at KV slot `pos0`: `pos0 + delta + t` on all 3 axes (the M-RoPE
/// position of a verify row after an image span). The KV slot stays `pos0`; delta 0 is the plain flat table.
pub(crate) fn q4m_verify_pos_table(pos0: usize, m: usize, delta: i64) -> Vec<i32> {
    let flat: Vec<i32> = (0..m).map(|t| (pos0 as i64 + delta + t as i64) as i32).collect();
    [flat.clone(), flat.clone(), flat].concat()
}

/// One FA layer of the snapshot verify as `m` AR decode steps ([`verify_fa_ar`]). The decode reads row 0 of `scratch`
/// and writes row 0 of `attn_out`: row t (t >= 1) is copied into row 0 of `scratch` (its own row stays, rows > t are
/// untouched), every row's output is staged in row t of `scratch2` (the FFN-mix output, free until the FFN mix of
/// this layer; the FA step does not touch it), then rows 0..m go back into `attn_out`. The decode's `[pos; 3]`
/// positions upload replaces the chunk layout, which is restored on return.
#[allow(clippy::too_many_arguments)]
fn fa_verify_rows_ar(
    weights: &ModelWeights,
    il: usize,
    pos0: usize,
    m: usize,
    max_ctx: usize,
    kv: &Qwen4MoeKv,
    buf: &mut ScratchBuffers,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    pos_delta: i64,
) -> Result<()> {
    let hidden = weights.hidden_size;
    anyhow::ensure!(
        buf.scratch2.len() >= m * hidden && buf.attn_out.len() >= m * hidden,
        "qwen4moe verify FA rows: scratch2 {} / attn_out {} < {m} x {hidden}", buf.scratch2.len(), buf.attn_out.len()
    );
    let bytes = (hidden * std::mem::size_of::<f32>()) as i64;
    let d2d = |what: &str, dst: *mut f32, src: *const f32, n: i64| -> Result<()> {
        check_rc(what, unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(dst as *mut u8, src as *const u8, n) })
    };
    // S6: only reached through `verify_fa_ar()` (LAIATH_Q4M_VERIFY_FA_AR=1), the knob that allows the AR loop.
    igpu_verify_rowloop_refuse("fa_rows_ar", m, true, verify_fa_ar())?;
    for t in 0..m {
        if t > 0 {
            d2d("verify FA row stage", buf.scratch.as_mut_ptr(), unsafe { buf.scratch.as_ptr().add(t * hidden) }, bytes)?;
        }
        buf.positions.copy_from_host(&[(pos0 as i64 + pos_delta + t as i64) as i32; 3])?;
        crate::model::bf16_act::sync_to_bf16(&buf.scratch, &buf.scratch_bf16, hidden);
        let tier_a = super::qwen4moe_attn::fa_indexer_decode(weights, il, pos0 + t, max_ctx, kv, buf, gpu, gc)?;
        if !tier_a {
            crate::model::bf16_act::sync_to_bf16(&buf.attn_out, &buf.attn_out_bf16, hidden);
        }
        d2d("verify FA row out", unsafe { buf.scratch2.as_mut_ptr().add(t * hidden) }, buf.attn_out.as_ptr(), bytes)?;
    }
    d2d("verify FA rows out", buf.attn_out.as_mut_ptr(), buf.scratch2.as_ptr(), bytes * m as i64)?;
    buf.positions.copy_from_host(&q4m_verify_pos_table(pos0, m, pos_delta))?;
    Ok(())
}

/// Whether the prefill chunk at position `_tpos` runs the GDN conv with the resident history: always
/// (a chunk at pos 0 must still write its tail back). Position-independent by design.
#[inline]
fn gdn_conv_use_history(_tpos: usize) -> bool {
    true
}

/// Swap the GDN state of layer `gdn_idx` between the cache and the scratch (as decode does); an involution.
pub(crate) fn gdn_swap(buf: &mut ScratchBuffers, gc: &mut GpuSessionCache, gdn_idx: usize) {
    std::mem::swap(&mut buf.gdn_state, &mut gc.gdn_states[gdn_idx]);
    std::mem::swap(&mut buf.conv_state_gpu, &mut gc.gdn_conv_states[gdn_idx]);
    if !gc.gdn_states_bf16.is_empty() {
        if let Some(ref mut b) = buf.gdn_state_bf16 {
            std::mem::swap(b, &mut gc.gdn_states_bf16[gdn_idx]);
        }
        if let Some(ref mut b) = buf.conv_state_gpu_bf16 {
            std::mem::swap(b, &mut gc.gdn_conv_states_bf16[gdn_idx]);
        }
    }
}

/// Largest chunk whose PLE rows are advised at issue (`PlePrefetcher::issue_advised`): the speculative verify
/// blocks (at most 8 rows). Prefill chunks keep the plain issue (one madvise per row would cost more there).
const PLE_ADVISE_MAX_ROWS: usize = 8;

/// Vision input of one prefill chunk: the three M-RoPE position axes of its rows and the ViT rows that replace
/// the token embedding of image/video pad rows. `rows` = `(row in the chunk, n * hidden f32 values)`.
pub(crate) struct ChunkVision<'a> {
    pub(crate) positions: [&'a [i32]; 3],
    pub(crate) rows: Vec<(usize, &'a [f32])>,
}

/// Patch ViT rows into the host f32 embedding `emb` (`[m, hidden]`). This runs on the host buffer BEFORE the
/// upload to `block_out`, so layer 0 `HC_MODE_INIT` broadcasts the spliced rows into every HC stream.
pub(crate) fn splice_rows_into(emb: &mut [f32], hidden: usize, rows: &[(usize, &[f32])]) -> Result<()> {
    for &(row, src) in rows {
        anyhow::ensure!(hidden > 0 && src.len() % hidden == 0, "vit splice: {} values not a multiple of hidden {hidden}", src.len());
        let (lo, hi) = (row * hidden, row * hidden + src.len());
        anyhow::ensure!(hi <= emb.len(), "vit splice: rows [{lo}, {hi}) outside the chunk embedding of {}", emb.len());
        emb[lo..hi].copy_from_slice(src);
    }
    Ok(())
}

/// The vision input of a whole prefill call (rows are relative to `input_ids`): the full-call position table
/// (built once) and the ViT splices as `(start row, row count, ViT output, first source row)`.
pub(crate) struct PrefillVision {
    pub(crate) table: [Vec<i32>; 3],
    pub(crate) spans: Vec<(usize, usize, std::sync::Arc<Vec<f32>>, usize)>,
    /// `(image_index, image_hash)` per span, for the `vit_splice_rows` trace (empty: no trace).
    pub(crate) meta: Vec<(usize, u128)>,
}

/// One image piece inside a chunk: chunk-relative start, first source row, row count, image identity.
#[derive(Debug, PartialEq)]
pub(crate) struct ChunkPiece {
    pub(crate) rel: usize,
    pub(crate) src_row: usize,
    pub(crate) n: usize,
    pub(crate) image_index: usize,
    pub(crate) image_hash: u128,
}

/// The `mrope_position_delta=<n>` log line (the driver's `parse_delta` regex reads it).
pub(crate) fn mrope_delta_log_line(delta: i64) -> String {
    format!("mrope_position_delta={delta}")
}

/// Decode delta of a vit prefill call: from the full table when the session carries one (start 0: whole table;
/// resumed: `resume_mrope_delta`), else from this call's own table.
pub(crate) fn vit_prefill_delta(
    full: Option<&[Vec<i32>; 3]>,
    start_pos: usize,
    prev_delta: i64,
    table: &[Vec<i32>; 3],
    total: usize,
) -> i64 {
    use super::qwen::mrope;
    match full {
        Some(full) if start_pos == 0 => mrope::mrope_position_delta_from_full_table(full),
        Some(full) => mrope::resume_mrope_delta(prev_delta, Some(full)),
        None => table.iter().flat_map(|a| a.iter().copied()).max().unwrap_or(-1) as i64 + 1 - total as i64,
    }
}

impl PrefillVision {
    /// The slice of this vision input for the chunk `[done, done + m)`; an image span that straddles the chunk
    /// edge contributes the rows inside the chunk only.
    pub(crate) fn chunk(&self, done: usize, m: usize, hidden: usize) -> Result<ChunkVision<'_>> {
        let positions = super::qwen::mrope::mrope_chunk_slice(&self.table, done, done + m).map_err(anyhow::Error::msg)?;
        let mut rows = Vec::new();
        for (start, len, out, src_off) in &self.spans {
            if let Some((rel, row_off, n)) = super::qwen::mrope::image_chunk_intersection(*start, *len, done, m) {
                let lo = (src_off + row_off) * hidden;
                anyhow::ensure!(lo + n * hidden <= out.len(), "vit splice: source rows [{lo}, {}) outside the ViT output of {}", lo + n * hidden, out.len());
                rows.push((rel, &out.as_slice()[lo..lo + n * hidden]));
            }
        }
        Ok(ChunkVision { positions, rows })
    }

    /// The image pieces of the chunk `[done, done + m)`, in the order of `chunk(..).rows`.
    pub(crate) fn pieces(&self, done: usize, m: usize) -> Vec<ChunkPiece> {
        let mut out = Vec::new();
        for (i, (start, len, _, src_off)) in self.spans.iter().enumerate() {
            if let Some((rel, row_off, n)) = super::qwen::mrope::image_chunk_intersection(*start, *len, done, m) {
                let (image_index, image_hash) = self.meta.get(i).copied().unwrap_or((0, 0));
                out.push(ChunkPiece { rel, src_row: src_off + row_off, n, image_index, image_hash });
            }
        }
        out
    }
}

/// `vit_splice_rows` trace of the chunk `[done, done + m)`: one event per splice piece (chunk-relative axes,
/// absolute start). Caller checks `splice_rows_trace_on()` first.
fn trace_chunk_splices(v: &PrefillVision, cv: &ChunkVision<'_>, done: usize, m: usize, hidden: usize, start_pos: usize) {
    if v.meta.len() != v.spans.len() {
        return;
    }
    for (p, (_, src)) in v.pieces(done, m).iter().zip(cv.rows.iter()) {
        super::qwen::prefill::trace_splice_piece(
            p.image_index, p.image_hash, p.src_row, p.rel, p.n, src, hidden, start_pos + done + p.rel,
            cv.positions[0], cv.positions[1], cv.positions[2],
        );
    }
}

/// [`run_chunk_vis`] without vision input (prefill of text, verify).
#[allow(clippy::too_many_arguments)]
pub fn run_chunk(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    ids: &[u32],
    pos0: usize,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    snaps: Option<&Qwen4MoeRowSnaps>,
    cap_row0: usize,
    lt_rows: Option<&mut Vec<(usize, usize, f64)>>,
    pos_delta: i64,
) -> Result<()> {
    run_chunk_vis(weights, g4, kv, ids, pos0, session, gpu, gc, buf, s, snaps, cap_row0, lt_rows, None, pos_delta)
}

/// One body chunk of `ids` at `[pos0, pos0 + ids.len())` through every layer (embedding, PLE ids, positions, layer
/// loop). On return the per-row MoE output of the last layer is in `s.block_out` and `s.res` holds the stream
/// WITHOUT it (the head COMBINE adds it). Shared by prefill and verify; `m == ids.len()` <= the scratch `m_cap`.
/// `cap_row0` = the chunk's first row relative to the call's first capture row (prefill `done`, verify 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_chunk_vis(
    weights: &ModelWeights,
    g4: &Qwen4MoeGlobals,
    kv: &Qwen4MoeKv,
    ids: &[u32],
    pos0: usize,
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    buf: &mut ScratchBuffers,
    s: &mut Qwen4MoePrefillScratch,
    snaps: Option<&Qwen4MoeRowSnaps>,
    cap_row0: usize,
    mut lt_rows: Option<&mut Vec<(usize, usize, f64)>>,
    vis: Option<&ChunkVision<'_>>,
    pos_delta: i64,
) -> Result<()> {
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let ple_layer = g4.ple_params.layer;
    let m = ids.len();
    // D32: a snapshot verify of one row runs the decode-order chain the batch row n_s = 1 runs.
    let one_row_snap = snaps.is_some() && m == 1;
    // C-PF: PLE row ids of the whole chunk are formed here and gathered in the background while the GPU
    // runs layer 0; the PLE layer collects them. Issued before the embedding upload so the gather starts as
    // early as possible. A small chunk (a speculative verify block, m <= PLE_ADVISE_MAX_ROWS) also advises
    // its rows: they are fresh n-grams that are usually not resident, and the advise reads them all at once
    // instead of one page fault after another on the worker (the GPU idles on that wait at the PLE layer).
    let ple_ids = ple_chunk_row_ids(&mut session.ple_history, &mut gc.ple_history, ids, &g4.ple_params);
    crate::spec_decode::dflash2::g_mark(9);
    if let Some(pf) = g4.ple_prefetch.as_ref().filter(|p| p.is_async() && !ple_raw_route(weights, g4, snaps.is_some())) {
        if m <= PLE_ADVISE_MAX_ROWS {
            pf.issue_advised(ple_ids.clone());
        } else {
            pf.issue(ple_ids.clone());
        }
    }

    crate::spec_decode::dflash2::g_mark(10);
    // Embedding of the chunk (host dequant) -> block_out; layer 0 INIT broadcasts it to every stream.
    let lt_e0 = std::time::Instant::now();
    {
        use crate::model::weights::tensor_dtype;
        let embd_dtype = tensor_dtype(&weights.gguf, "token_embd.weight");
        // A chunk that carries a vision splice takes the host f32 arm below (the ViT rows are patched into the host
        // buffer); a chunk without one keeps the device arm, so the text-only path is unchanged.
        if snaps.is_none() && embd_dtype == 13 && hidden % 256 == 0
            && vis.is_none_or(|v| v.rows.is_empty())
            && std::env::var("LAIATH_EMB_DEV").map_or(true, |v| v != "0")
        {
            // Prefill: packed Q5_K rows (176 B per 256 values) gathered on the host, dequantised on the device.
            let rb = hidden / 256 * 176;
            let pin = s.emb_raw_pin.as_ref().filter(|b| b.size() >= m * rb);
            let dst: &mut [u8] = match pin {
                // SAFETY: >= m * rb pinned bytes, no copy reads them now (WAR note on the field).
                Some(b) => unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr(), m * rb) },
                None => &mut s.emb_raw_host[..m * rb],
            };
            // Row gather split over 4 threads for long chunks (pure byte copies; LAIATH_EMB_GATHER_MT=0 = serial).
            let tbl = &weights.token_embd_cpu;
            if let Some(bad) = ids.iter().find(|&&id| (id as usize + 1) * rb > tbl.len()) {
                bail!("token_embd row {bad} outside the table");
            }
            let gather = |d: &mut [u8], ids: &[u32]| {
                for (t, &id) in ids.iter().enumerate() {
                    let lo = id as usize * rb;
                    d[t * rb..(t + 1) * rb].copy_from_slice(&tbl[lo..lo + rb]);
                }
            };
            if m >= 512 && std::env::var("LAIATH_EMB_GATHER_MT").map_or(true, |v| v != "0") {
                let per = m.div_ceil(4);
                std::thread::scope(|sc| {
                    for (d, ii) in dst.chunks_mut(per * rb).zip(ids.chunks(per)) {
                        sc.spawn(move || gather(d, ii));
                    }
                });
            } else {
                gather(dst, ids);
            }
            if let Some(b) = pin {
                b.async_copy_to_device(s.emb_raw.as_mut_ptr(), 0, m * rb)?;
            } else {
                s.emb_raw.copy_from_host(&s.emb_raw_host[..m * rb])?;
            }
            check_rc("embed q5k", unsafe {
                laiath_kernels::elementwise::laiath_q5k_blocks_to_f32(
                    s.emb_raw.as_ptr(), s.block_out.as_mut_ptr(), (m * hidden / 256) as i32)
            })?;
        } else if snaps.is_some() && embd_dtype == 13 && hidden % 256 == 0 && g_verify_emb_dev()
            && vis.is_none_or(|v| v.rows.is_empty()) && verify_pin() && m * (hidden / 256 * 176) <= s.pin_sizes()[PinSlot::Emb as usize]
        {
            // q4m_dec G (LAIATH_G_EMB_DEV=1): the snapshot verify's embedding on the device, as the prefill arm above:
            // packed Q5_K rows gathered straight into the Emb region of the pinned verify staging, one in-queue copy,
            // device dequant (bit-identical to the host f64 reference, see laiath_q5k_blocks_to_f32). Saves the host
            // dequant of m rows (~100 us of serial host time between the draft readback and the first verify launch).
            // Reuse rule as `upload`: the region is rewritten only by the next verify, after its blocking readback.
            let rb = hidden / 256 * 176;
            let tbl = &weights.token_embd_cpu;
            if let Some(bad) = ids.iter().find(|&&id| (id as usize + 1) * rb > tbl.len()) {
                bail!("token_embd row {bad} outside the table");
            }
            let sizes = s.pin_sizes();
            if s.pin.is_none() {
                s.pin = Some(laiath_kernels::gpu::HostBuffer::new(sizes.iter().sum())?);
            }
            let off: usize = sizes[..PinSlot::Emb as usize].iter().sum();
            let p = s.pin.as_ref().expect("pin allocated");
            for (t, &id) in ids.iter().enumerate() {
                let lo = id as usize * rb;
                unsafe { p.write(off + t * rb, &tbl[lo..lo + rb]) };
            }
            p.async_copy_to_device(s.emb_raw.as_mut_ptr(), off, m * rb)?;
            check_rc("embed q5k (verify)", unsafe {
                laiath_kernels::elementwise::laiath_q5k_blocks_to_f32(
                    s.emb_raw.as_ptr(), s.block_out.as_mut_ptr(), (m * hidden / 256) as i32)
            })?;
        } else {
            let mut emb = if snaps.is_some() && embd_dtype == 13 && hidden % 256 == 0 && g_verify_emb_fast()
                && vis.is_none_or(|v| v.rows.is_empty())
            {
                g_emb_fast_check(&weights.token_embd_cpu, hidden)?;
                g_q5k_rows_f32(&weights.token_embd_cpu, ids, hidden)?
            } else {
                crate::model::utils::embed_lookup(&weights.token_embd_cpu, embd_dtype, ids, hidden)?
            };
            if let Some(v) = vis {
                splice_rows_into(&mut emb, hidden, &v.rows)?;
            }
            let sizes = s.pin_sizes();
            upload(&mut s.pin, sizes, PinSlot::Emb, &s.block_out, &emb, snaps.is_some())?;
        }
    }
    crate::spec_decode::dflash2::g_mark(11);

    // Positions [pos0 .. pos0 + m) on the 3 axes.
    {
        let sizes = s.pin_sizes();
        if let Some(v) = vis {
            upload(&mut s.pin, sizes, PinSlot::Pos, &buf.positions, &v.positions.concat(), snaps.is_some())?;
        } else {
            upload(&mut s.pin, sizes, PinSlot::Pos, &buf.positions, &q4m_verify_pos_table(pos0, m, pos_delta), snaps.is_some())?;
        }
    }

    // `p` is the same at layer start and end: the mixer mix writes `inj[1]`, the FFN mix reads it.
    let p = 0usize;
    let p1 = 1 - p;
    // Snapshot verify rows take the AR decode mix per row (needs the AR mix shape and a 260-float `lo`).
    let hc_rows = snaps.is_some()
        && m <= super::qwen4moe_verify::VERIFY_M_MAX
        && verify_perrow_hc()
        && (HC, hidden, s.low_rank) == laiath_kernels::qwen4moe::HC_MIX_DECODE_SHAPE
        && s.lo.len() >= s.low_rank + HC;
    // Prefill (no snapshot verify): the bf16-operand / fused XMX hc chain (hc_a_x / hc_bcde_x); verify keeps the old one.
    let pf = snaps.is_none();
    let mut block_prev: *const f32 = s.block_out.as_ptr();
    // LAIATH_DUMP_HIDDEN (C-DUMP): read once; `None` = no sync, no copy. Rank 0, rows [pos0, pos0 + m).
    let dump = super::qwen4moe_dump::DumpWriter::global();
    let dump_call = dump.map(|d| d.begin_call()).unwrap_or(0);
    // DFlash2 capture (C-CAP): one tap serves prefill and verify; the value is read once per call only when an
    // extract target is installed.
    let cap: Option<CaptureValue> = if super::qwen::phase_state::EXTRACT_LAYERS.with(|e| e.borrow().is_some()) {
        Some(capture_value()?)
    } else {
        None
    };
    // LAIATH_PF_LAYER_TIMING (prefill only): gpu.sync() after every layer, per-layer wall ms into `lt_rows`.
    if lt_rows.is_some() { gpu.sync(); eprintln!("[pf_layer_timing] pre_layers_ms={:.2}", lt_e0.elapsed().as_secs_f64() * 1e3); }
    let mut lt_t = std::time::Instant::now();
    // q4m-dec-H4 LAIATH_H_MOE_DEFER: the previous layer's deferred routed MoE combine (block_out holds S only).
    let mut h_pend: Option<k5::MoeDeferred> = None;
    for il in 0..weights.n_layers {
        if snaps.is_some() && matches!(il, 1 | 2 | 3 | 5 | 10 | 20 | 30) {
            crate::spec_decode::dflash2::g_ts(100 + il as i32);
        }
        let layer = &weights.layers[il];
        let Some(q4) = layer.qwen4moe.as_ref() else {
            bail!("qwen4moe layer {il}: no qwen4moe layer weights");
        };
        let np = std::ptr::null();
        if hc_rows || il == 0 || il == ple_layer {
            h_pend_check(&mut h_pend)?;
        }

        // ---- mixer mix (A-E); the PLE layer combines, runs PLE over all m rows, then norms ----
        if hc_rows {
            if il == 0 {
                crate::spec_decode::dflash2::g_mark(12);
            }
            buf.scratch_bf16_fresh = false;
            // Snapshot verify: each row through the AR decode mix (WP-R1A, LAIATH_Q4M_VERIFY_PERROW_HC).
            let (inj, dn, up, gamma) = (Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up, layer.attn_norm.as_ptr());
            let out = buf.scratch.as_mut_ptr();
            unsafe {
                if il == 0 {
                    hc_mix_rows(s, k5::HC_MODE_INIT, block_prev, p, gamma, inj, dn, up, out, eps, m, il, "mixer")?;
                } else if il == ple_layer {
                    hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, 0, m)?;
                    if let Some(d) = dump {
                        d.write(dump_call, 0, il - 1, "res", pos0, m, s.res.as_ptr(), m * HC * hidden)?;
                    }
                    if let Some(c) = cap {
                        capture_tap_q4m(c, true, il, cap_row0, m, hidden, s.res.as_ptr(), out as *const f32)?;
                    }
                    ple_block(weights, g4, q4, &ple_ids, gc, s, eps, snaps, lt_rows.is_some().then_some(gpu))?;
                    hc_mix_rows(s, k5::HC_MODE_NORM_ONLY, np, p, gamma, inj, dn, up, out, eps, m, il, "mixer")?;
                } else {
                    hc_mix_rows(s, k5::HC_MODE_COMBINE, block_prev, p, gamma, inj, dn, up, out, eps, m, il, "mixer")?;
                    // The fused combine+collapse left the combined residual in `s.res`.
                    if let Some(d) = dump {
                        d.write(dump_call, 0, il - 1, "res", pos0, m, s.res.as_ptr(), m * HC * hidden)?;
                    }
                    if let Some(c) = cap {
                        capture_tap_q4m(c, true, il, cap_row0, m, hidden, s.res.as_ptr(), out as *const f32)?;
                    }
                }
                if let Some(c) = cap {
                    capture_tap_q4m(c, false, il, cap_row0, m, hidden, s.res.as_ptr(), out as *const f32)?;
                }
            }
        } else {
        let (w_inj_attn, w_down_attn, w_up_attn) =
            unsafe { hc_group_bf16(s, Some(&q4.hc_attn_inject), &q4.hc_attn_down, &q4.hc_attn_up)? };
        let gamma = layer.attn_norm.as_ptr();
        unsafe {
            if il == 0 {
                hc_a_x(s, k5::HC_MODE_INIT, block_prev, p, gamma, w_inj_attn, true, true, eps, 0, m, pf)?;
            } else if il == ple_layer {
                hc_a(s, k5::HC_MODE_COMBINE, block_prev, p, np, std::ptr::null(), false, false, eps, 0, m)?;
                if let Some(d) = dump {
                    d.write(dump_call, 0, il - 1, "res", pos0, m, s.res.as_ptr(), m * HC * hidden)?;
                }
                if let Some(c) = cap {
                    capture_tap_q4m(c, true, il, cap_row0, m, hidden, s.res.as_ptr(), std::ptr::null())?;
                }
                ple_block(weights, g4, q4, &ple_ids, gc, s, eps, snaps, lt_rows.is_some().then_some(gpu))?;
                hc_a_x(s, k5::HC_MODE_NORM_ONLY, np, p, gamma, w_inj_attn, true, true, eps, 0, m, pf)?;
            } else {
                match h_pend.take() {
                    Some(d) => hc_a_moe(s, &d, block_prev, p, gamma, w_inj_attn, eps, m)?,
                    None => hc_a_x(s, k5::HC_MODE_COMBINE, block_prev, p, gamma, w_inj_attn, true, true, eps, 0, m, pf)?,
                }
                if let Some(d) = dump {
                    d.write(dump_call, 0, il - 1, "res", pos0, m, s.res.as_ptr(), m * HC * hidden)?;
                }
                if let Some(c) = cap {
                    capture_tap_q4m(c, true, il, cap_row0, m, hidden, s.res.as_ptr(), std::ptr::null())?;
                }
            }
            // GDN layers take the bf16 copy (the FA path reads the f32 rows only)
            let ob = if layer.layer_type == LayerType::Gdn {
                buf.scratch_bf16.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr())
            } else {
                std::ptr::null_mut()
            };
            buf.scratch_bf16_fresh = hc_bcde_x(s, gamma, w_down_attn, w_up_attn, buf.scratch.as_mut_ptr(), ob, 0, m, pf)?;
            if let Some(c) = cap {
                capture_tap_q4m(c, false, il, cap_row0, m, hidden, s.res.as_ptr(), buf.scratch.as_ptr())?;
            }
        }
        }

        // ---- mixer ----
        let mut fa_tier = "fast";
        if layer.layer_type == LayerType::Gdn {
            let gdn = layer
                .gdn
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("qwen4moe layer {il}: GDN layer without GdnWeights"))?;
            let gdn_idx = gc.sub_idx(il);
            gc.flush_gdn_f32_shadow();
            gdn_swap(buf, gc, gdn_idx);
            // f32 path: no bf16 forcing; scratch_bf16_live false. use_conv_history always true: the
            // multi-row conv must read the resident conv tail and write the new one back (zero at pos 0).
            // 1 < m < conv_pad (the K = 1 verify, m = 2), and every m >= 2 of a verify with per-row snapshots:
            // the conv runs on the device (qwen4moe_gdn) instead of the shared path's host conv roundtrip; every
            // other m keeps the shared gdn_forward. A snapshot verify never falls back (the shared path keeps no
            // per-row state).
            let snap = snaps.filter(|_| m >= 2).map(|sn| sn.layer(gdn_idx));
            // D32: one row with snapshots runs the AR decode pair (the step the batch row n_s = 1 equals).
            let r = if one_row_snap {
                match gdn_verify::gdn_decode_fused_inproj(gdn, weights, buf, gpu, il) {
                    Ok(true) => Ok(()),
                    Ok(false) => Err(anyhow::anyhow!(
                        "qwen4moe layer {il}: GDN layer not eligible for the one-row snapshot verify")),
                    Err(e) => Err(e),
                }
            } else {
            // Snapshot verify (m <= VERIFY_M_MAX): each row through the AR fused decode kernels (WP-R1A,
            // LAIATH_Q4M_VERIFY_PERROW_GDN); a layer those kernels do not take keeps gdn_rows_device_conv.
            let fused_rows = match snap {
                Some(sn) if gdn_verify::verify_perrow_gdn() => gdn_verify::gdn_verify_rows_fused(gdn, weights, buf, m, il, sn),
                _ => Ok(false),
            };
            match fused_rows.and_then(|done| {
                if done { Ok(true) } else { gdn_rows_device_conv(gdn, weights, buf, m, gpu, il, snap) }
            }) {
                Ok(true) => Ok(()),
                Ok(false) if snap.is_some() => Err(anyhow::anyhow!(
                    "qwen4moe layer {il}: GDN layer not eligible for the per-row snapshot verify")),
                Ok(false) => gdn_forward(
                    gdn, weights, buf, m, gpu, il, None, true, gdn_conv_use_history(pos0), false,
                ),
                Err(e) => Err(e),
            }
            };
            gdn_swap(buf, gc, gdn_idx);
            r?;
        } else if snaps.is_some() && (m >= 2 || one_row_snap) && buf.scratch_bf16.is_some()
            && ((super::qwen4moe_attn::verify_fa_do()
                && super::qwen4moe_attn::fa_indexer_verify_do(weights, il, pos0, m, session.max_context, kv, buf, gpu, gc)?)
                || (verify_fa_ar() && {
                    fa_tier = perrow_tier("fast");
                    fa_verify_rows_ar(weights, il, pos0, m, session.max_context, kv, buf, gpu, gc, pos_delta).map(|_| true)?
                }))
        {
            // Snapshot verify: every row equals the AR decode FA step. The branch runs the m-row FA-DO launches
            // (LAIATH_Q4M_VERIFY_FA_DO, default on), or m AR decode steps when LAIATH_Q4M_VERIFY_FA_AR=1 (an
            // explicit knob; on the iGPU the AR loop is then counted as a row-loop hit).
            kernel_tier_once("q4m_verify_fa", "bf16", fa_tier);
        } else if one_row_snap {
            return Err(anyhow::anyhow!("qwen4moe layer {il}: FA layer not eligible for the one-row snapshot verify"));
        } else {
            // Hazard: `fa_forward_kv_only` takes the FA_Q_BF16 route (m > 64, bf16 shadow present, Q6_K/Q8_0
            // attn_q) and the gate-apply goes bf16 when `attn_out_bf16` exists; `fa_indexer_prefill` reads the
            // f32 buffers only. Hide both shadows for the call; the f32 buffers stay canonical.
            let sb = buf.scratch_bf16.take();
            let ob = buf.attn_out_bf16.take();
            // Snapshot verify (m = 2..=5): the m-row indexer + sparse FA (LAIATH_Q4M_VERIFY_ATTN_MROW, row t equal to
            // the AR decode indexer at pos0 + t); a shape it does not take keeps fa_indexer_prefill.
            let mrow = snaps.is_some() && m >= 2 && super::qwen4moe_attn::verify_attn_mrow();
            let r = match mrow {
                true => super::qwen4moe_attn::fa_indexer_verify_mrow(
                    weights, il, pos0, m, session.max_context, kv, buf, gpu, gc),
                false => Ok(false),
            }
            .and_then(|done| {
                if done {
                    if snaps.is_some() && m >= 2 {
                        kernel_tier_once("q4m_verify_fa", "bf16", "fast");
                    }
                    Ok(true)
                } else {
                    if snaps.is_some() && m >= 2 {
                        kernel_tier_once("q4m_verify_fa", "bf16", "prefill");
                    }
                    // S12: the prefill-shaped FA leaves the m-row verify route (an explicit FA-DO=0 allows it).
                    igpu_verify_rowloop_refuse("fa_prefill_rows", m, snaps.is_some(), !super::qwen4moe_attn::verify_fa_do())?;
                    fa_indexer_prefill(weights, il, pos0, m, session.max_context, kv, buf, gpu, gc)
                }
            });
            buf.scratch_bf16 = sb;
            buf.attn_out_bf16 = ob;
            r?;
        }
        let mixer_out: *const f32 = buf.attn_out.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, 0, il, "mixer", pos0, m, mixer_out, m * hidden)?;
        }

        // ---- FFN mix (A-E): the collapsed rows go straight to `scratch2`, the MoE input ----
        let moe_in = buf.scratch2.as_mut_ptr();
        unsafe {
            if hc_rows {
                buf.scratch2_bf16_fresh = false;
                hc_mix_rows(
                    s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(),
                    Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up, moe_in, eps, m, il, "ffn",
                )?;
            } else {
                let (w_inj_ffn, w_down_ffn, w_up_ffn) =
                    hc_group_bf16(s, Some(&q4.hc_ffn_inject), &q4.hc_ffn_down, &q4.hc_ffn_up)?;
                hc_a_x(
                    s, k5::HC_MODE_COMBINE, mixer_out, p1, layer.post_attention_norm.as_ptr(),
                    w_inj_ffn, true, true, eps, 0, m, pf,
                )?;
                let ob = buf.scratch2_bf16.as_ref().map_or(std::ptr::null_mut(), |b| b.as_mut_ptr());
                buf.scratch2_bf16_fresh =
                    hc_bcde_x(s, layer.post_attention_norm.as_ptr(), w_down_ffn, w_up_ffn, moe_in, ob, 0, m, pf)?;
            }
        }
        // ---- MoE: result (routed + gated shared expert, no residual) into `block_out`, the next COMBINE's input ----
        // Snapshot verify: each row through the AR fused decode MoE (WP-R1A, LAIATH_Q4M_VERIFY_PERROW_MOE).
        if snaps.is_some() && m <= super::qwen4moe_verify::VERIFY_M_MAX && verify_perrow_moe() {
            moe_verify_rows(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), m, &mut s.moe)?;
        } else {
            if snaps.is_some() {
                kernel_tier_once(
                    "q4m_verify_moe", super::qwen4moe_moe::verify_moe_dtype_name(weights.layers[il].moe.gate_exp_dtype), "fallback");
            }
            // S13: the prefill MoE leaves the m-row verify route (an explicit PERROW_MOE=0 allows it).
            igpu_verify_rowloop_refuse("moe_fallback_rows", m, snaps.is_some(), !verify_perrow_moe())?;
            // q4m-dec-H4 LAIATH_H_MOE_DEFER: defer the routed combine into the next layer's mixer COMBINE when that
            // consumer is the fused prefill hc_a (not the PLE layer, not after the last layer, no dump of "moe").
            let h_defer = super::qwen4moe_moe::h_moe_defer_on() && pf && !hc_rows && m > 1 && hc_fused()
                && dump.is_none() && il + 1 < weights.n_layers && il + 1 != ple_layer;
            super::qwen4moe_moe::h_moe_defer_request(h_defer);
            moe_prefill(weights, il, moe_in as *const f32, s.block_out.as_mut_ptr(), m, &mut s.moe, buf, gpu)?;
            h_pend = if h_defer { super::qwen4moe_moe::h_moe_defer_take() } else { None };
        }
        block_prev = s.block_out.as_ptr();
        if let Some(d) = dump {
            d.write(dump_call, 0, il, "moe", pos0, m, block_prev, m * hidden)?;
        }
        if let Some(rows) = lt_rows.as_deref_mut() {
            gpu.sync();
            let now = std::time::Instant::now();
            rows.push((m, il, now.duration_since(lt_t).as_secs_f64() * 1e3));
            lt_t = now;
        }
    }
    h_pend_check(&mut h_pend)?;
    Ok(())
}

/// Rows per hook call of [`prefill_qwen4moe_with`]: the oneDNN Q8_0 arm of the shared expert fires only at
/// m > 64 (`qwen4moe_moe.rs`), so a slice never takes it (DA-21), and it bounds the MTP prefill scratch (RA-2).
pub(crate) const Q4M_MTP_PREFILL_SLICE: usize = 64;

/// One hook slice of a prefill chunk: `m` rows at `[pos0, pos0 + m)` with tokens `ids` and the post-head 8192-wide
/// stream rows `hc_rows` (device pointer, `[m, HC, hidden]` f32, row 0 = position `pos0`).
pub(crate) struct ChunkRows<'a> {
    pub(crate) pos0: usize,
    pub(crate) ids: &'a [u32],
    pub(crate) m: usize,
    pub(crate) hc_rows: *const f32,
    /// The trunk's own per-row positions of these rows (`table[axis][pos0..pos0 + m)` of the vision prefill), `None`
    /// for a text prefill (flat positions).
    pub(crate) pos_rows: Option<[&'a [i32]; 3]>,
}

/// Hook of [`prefill_qwen4moe_with`], called once per slice of at most [`Q4M_MTP_PREFILL_SLICE`] rows.
pub(crate) type PrefillHook<'h> = &'h mut dyn FnMut(&ChunkRows<'_>) -> Result<()>;

/// Prefill `input_ids` at `start_pos` (== `session.pos`) and return the last-row logits / hidden.
pub fn prefill_qwen4moe(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
) -> Result<ForwardResult, anyhow::Error> {
    // cb_spec (WP5b): a scheduler slot of the MTP route has a tap installed that fills its MTP KV per slice.
    if crate::model::mtp_qwen4moe::q4m_prefill_tap_active() {
        let mut hook = |c: &ChunkRows<'_>| -> Result<()> { crate::model::mtp_qwen4moe::q4m_prefill_tap_run(weights, gpu, c) };
        return prefill_qwen4moe_with(weights, input_ids, session, gpu, gpu_cache, start_pos, Some(&mut hook));
    }
    prefill_qwen4moe_with(weights, input_ids, session, gpu, gpu_cache, start_pos, None)
}

/// [`prefill_qwen4moe`] with a per-chunk hook (C-VERIFY hook). The hook runs after the layer loop of each chunk
/// (and, on the last chunk, after the head), before `session.pos += m`, over the chunk's post-head stream in slices
/// of at most 64 rows. With a hook the chunk gets one batched head COMBINE over all its rows first (the last
/// chunk's head then skips its own COMBINE for the last row: a second one would add `block_out` twice) and a
/// one-row prompt at `start_pos > 0` runs the M-row body instead of the decode step. `hook = None` is the S1 path.
pub fn prefill_qwen4moe_with(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    hook: Option<PrefillHook<'_>>,
) -> Result<ForwardResult, anyhow::Error> {
    prefill_qwen4moe_with_mcap(weights, input_ids, session, gpu, gpu_cache, start_pos, q4m_prefill_m(), hook)
}

/// Chunk rows chosen by the load-time C-POOL sizing (offload arm only; unset = `DEFAULT_PREFILL_M`).
static Q4M_PREFILL_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Install the chunk rows chosen at load (first install wins; called only by the offload sizing block).
pub(crate) fn install_q4m_prefill_m(m: usize) {
    let _ = Q4M_PREFILL_M.set(m);
}

fn q4m_prefill_m() -> usize {
    Q4M_PREFILL_M.get().copied().unwrap_or(DEFAULT_PREFILL_M)
}

/// [`prefill_qwen4moe_with`] with an explicit chunk-row limit (`m_cap_limit`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_qwen4moe_with_mcap(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    m_cap_limit: usize,
    hook: Option<PrefillHook<'_>>,
) -> Result<ForwardResult, anyhow::Error> {
    prefill_qwen4moe_impl(weights, input_ids, session, gpu, gpu_cache, start_pos, m_cap_limit, hook, None, &[])
}

/// Rows of the chunk starting at `done` when the caller forces chunk ends at `cuts` (ascending row indices of this
/// call): the scheduler's rule (`vision_boundary_after` + `group_leader_chunk_end`), so a one-call prefill of a
/// visual prompt runs the chunk shapes the AR route runs. A cut within 64 rows of `done` is dropped; a cut with
/// at most 64 rows left after the chunk end pulls the end back to `cut - 65` when that is past `done + 64`.
pub fn cut_chunk_rows(done: usize, total: usize, m_cap: usize, cuts: &[usize]) -> usize {
    let mut end = (done + m_cap).min(total);
    if let Some(b) = cuts.iter().copied().find(|&b| b > done + 64) {
        if b <= total {
            let e = end.min(b);
            let rem = b - e;
            end = if rem == 0 || rem > 64 {
                e
            } else if b > done + 129 {
                b - 65
            } else {
                b
            };
        }
    }
    end - done
}

/// Body of [`prefill_qwen4moe_with_mcap`]; `vision` carries the ViT splices and the position table of an image or
/// video request (None = text only, positions `pos0..`).
#[allow(clippy::too_many_arguments)]
fn prefill_qwen4moe_impl(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    m_cap_limit: usize,
    mut hook: Option<PrefillHook<'_>>,
    vision: Option<&PrefillVision>,
    cuts: &[usize],
) -> Result<ForwardResult, anyhow::Error> {
    let Some(gc) = gpu_cache else {
        bail!("qwen4moe prefill needs a GpuSessionCache");
    };
    let lt_entry = std::time::Instant::now();
    let lt_entry_unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    let total = input_ids.len();
    anyhow::ensure!(total > 0, "qwen4moe prefill: input_ids must not be empty");
    anyhow::ensure!(session.pos == start_pos, "qwen4moe prefill: session.pos {} != start_pos {start_pos}", session.pos);
    anyhow::ensure!(
        start_pos + total <= session.max_context,
        "context overflow: {} + {total} > {}", start_pos, session.max_context
    );

    // m == 1 at pos > 0 is the decode step (no second 1-row path).
    if total == 1 && start_pos > 0 && hook.is_none() && vision.is_none() {
        let r = decode_step_qwen4moe(weights, input_ids[0], session, gpu, Some(gc), DecodeOpts::default())?;
        return Ok(ForwardResult { next_token: None, logprobs: None, ..r });
    }

    let Some(g4) = weights.qwen4moe.as_ref() else {
        bail!("qwen4moe prefill: model has no qwen4moe globals");
    };
    let hidden = weights.hidden_size;
    let eps = weights.config.rms_eps;
    let vocab = weights.vocab_size;
    let low_rank = hc_low_rank(weights)?;
    let kv = Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config).map_err(|e| anyhow::anyhow!(e))?;
    let lt_a = lt_entry.elapsed().as_secs_f64() * 1e3;
    // Chunk rows of one pass; the MoE and every batched kernel see at most this many rows.
    // LAIATH_Q4M_PF_M overrides the chunk rows (A/B of one chunk vs several; the routed MoE splits rows itself);
    // otherwise `m_cap_limit` (the load-time C-POOL choice on the offload arm, `DEFAULT_PREFILL_M` elsewhere).
    static PF_M_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let pf_m = PF_M_ENV
        .get_or_init(|| std::env::var("LAIATH_Q4M_PF_M").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v >= 64))
        .unwrap_or(m_cap_limit);
    let m_cap = total.min(pf_m);
    // Allocate the chunk scratch for the chunk limit, not for this prompt: the spare is then reused by every later
    // request (a scratch sized to the exact m is re-allocated whenever a longer prompt arrives, ~130 ms + a slow layer 0).
    // The offload budget's work term is sized for this limit, so the allocation never exceeds it.
    let alloc_cap = pf_m.max(m_cap);

    // RT-108: the first request of the process measures its working set (tracker delta of the prefill).
    let ws_entry = (!REQ_WS_CLAIMED.swap(true, Ordering::Relaxed)).then(|| {
        REQ_WS_POOL_BYTES.store(0, Ordering::Relaxed);
        REQ_WS_WINDOW.store(true, Ordering::Relaxed);
        tracked_now()
    });

    // Restore -> session history before the first row-id formation.
    ple_history_sync(&gc.ple_history, &mut session.ple_history);

    // Generic chunked scratch (prefill.rs `gc.chunked_scratch` pattern); the row count covers every MoE call.
    let reuse = gc.chunked_scratch.is_some() && gc.chunked_scratch_seq_len >= m_cap;
    let spare = if reuse { None } else { pf_spare_take(m_cap) };
    let spare_hit = spare.is_some();
    let mut buf_cap = if reuse { gc.chunked_scratch_seq_len } else { alloc_cap };
    let mut buf = if reuse {
        gc.chunked_scratch.take().expect("checked is_some")
    } else if let Some((b, cap)) = spare {
        buf_cap = cap;
        gc.chunked_scratch = None;
        b
    } else {
        gc.chunked_scratch = None;
        // RT-97: the first request-path allocation prints its tracker delta once per process.
        let before = tracked_now();
        let b = alloc_prefill_chunk_scratch(gpu, weights, low_rank, g4, alloc_cap)?;
        if !PF_SCRATCH_LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "[q4m_offload] pf_scratch_live m_cap={alloc_cap} bytes={}",
                tracked_now().saturating_sub(before)
            );
        }
        b
    };
    let lt_b = lt_entry.elapsed().as_secs_f64() * 1e3;
    let lt_reuse = if reuse { "session" } else if spare_hit { "spare" } else { "alloc" };
    Qwen4MoePrefillScratch::ensure(&mut buf.qwen4moe_pf, gpu, weights, low_rank, &g4.ple_params, alloc_cap)?;
    let lt_c = lt_entry.elapsed().as_secs_f64() * 1e3;
    let mut s = buf.qwen4moe_pf.take().expect("qwen4moe_pf ensured");
    eprintln!("[qwen4moe_prefill] mode=chunk_major m={total} m_cap={m_cap} low_rank={low_rank}");

    let mut last_logits: Vec<f32> = Vec::new();
    let mut last_hidden: Vec<f32> = Vec::new();
    let mut done = 0usize;
    // LAIATH_PF_LAYER_TIMING=1: gpu.sync() after every layer, per-layer wall ms on stderr (diagnostic only).
    let lt = laiath_diag::diag_env!("LAIATH_PF_LAYER_TIMING").is_ok_and(|v| v == "1");
    let mut lt_rows: Vec<(usize, usize, f64)> = Vec::new();
    let lt_t00 = std::time::Instant::now();
    while done < total {
        let m = cut_chunk_rows(done, total, m_cap, cuts);
        let pos0 = start_pos + done;
        let ids = &input_ids[done..done + m];
        let is_last = done + m == total;

        let cv = vision.map(|v| v.chunk(done, m, hidden)).transpose()?;
        if let (Some(v), Some(c)) = (vision, cv.as_ref()) {
            if super::qwen::prefill::splice_rows_trace_on() {
                trace_chunk_splices(v, c, done, m, hidden, start_pos);
            }
        }
        {
            // Small-m prefill chunk: the m > 64 oneDNN arms serve this chunk's dense linears, shared expert and FA
            // glue from LAIATH_QWEN4_SMALLM_ONEDNN rows (default 10) instead of the per-row loop. Prefill chunks only
            // (verify / decode never enter); the MTP / DFlash hook below runs outside the scope.
            let _smallm = crate::model::utils::Qwen4SmallmPrefill::enter();
            run_chunk_vis(weights, g4, &kv, ids, pos0, session, gpu, gc, &mut buf, &mut s, None, done, lt.then_some(&mut lt_rows), cv.as_ref(), 0)?;
        }
        let block_prev: *const f32 = s.block_out.as_ptr();
        let p = 0usize;
        // With a hook: ONE batched COMBINE brings every chunk row's stream to post-last-layer (the head COMBINE).
        // The dump needs the head COMBINE of every row (layer n-1 `res`) too, so it takes the same batched path.
        let dump = super::qwen4moe_dump::DumpWriter::global();
        let batched_head = hook.is_some() || dump.is_some();
        if batched_head {
            unsafe {
                hc_a(&s, k5::HC_MODE_COMBINE, block_prev, p, weights.output_norm.as_ptr(), std::ptr::null(), true, false, eps, 0, m)?;
            }
            if let Some(d) = dump {
                // The call id of the chunk just run (its run_chunk drew `calls - 1`).
                d.write(d.last_call(), 0, weights.n_layers - 1, "res", pos0, m, s.res.as_ptr(), m * HC * hidden)?;
            }
        }

        if is_last {
            // ---- head on the last row only (decode tail, m = 1) ----
            let r = m - 1;
            unsafe {
                if !batched_head {
                    hc_a(
                        &s, k5::HC_MODE_COMBINE, block_prev.add(r * hidden), p, weights.output_norm.as_ptr(),
                        std::ptr::null(), true, false, eps, r, 1,
                    )?;
                }
                let (_, w_down_head, w_up_head) = hc_group_bf16(&s, None, &g4.output_hc_down, &g4.output_hc_up)?;
                hc_bcde(&s, w_down_head, w_up_head, s.mixed.as_mut_ptr().add(r * hidden), r, 1)?;
            }
            let last_row = unsafe { s.mixed.as_ptr().add(r * hidden) };
            // LM head on the weight's own dtype: no dtype literal.
            let rc = unsafe {
                crate::model::utils::quant_matvec_batched_soa_kq(
                    weights.output_dtype, weights.output.as_ptr(), &weights.output_soa, &weights.output_kq_soa,
                    last_row, buf.logits.as_mut_ptr(), 1, vocab as i32, hidden as i32, gpu,
                )
            };
            check_rc("LM head", rc)?;
            last_logits = vec![0.0f32; vocab];
            buf.logits.copy_to_host(&mut last_logits)?;
            last_hidden = vec![0.0f32; hidden];
            unsafe {
                laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(
                    last_hidden.as_mut_ptr() as *mut u8,
                    last_row as *const u8,
                    (hidden * std::mem::size_of::<f32>()) as i64,
                );
            }
        }

        if let Some(h) = hook.as_mut() {
            let mut off = 0usize;
            // A chunk loop counts its trip count: one slice at m <= 8 counts nothing (RT-276).
            note_scoped_rowloop("prefill_hook_slices", m.div_ceil(Q4M_MTP_PREFILL_SLICE));
            while off < m {
                let n = (m - off).min(Q4M_MTP_PREFILL_SLICE);
                let rows = ChunkRows {
                    pos0: pos0 + off,
                    ids: &ids[off..off + n],
                    m: n,
                    hc_rows: unsafe { s.res.as_ptr().add(off * HC * hidden) },
                    pos_rows: vision.map(|v| {
                        let lo = done + off;
                        [&v.table[0][lo..lo + n], &v.table[1][lo..lo + n], &v.table[2][lo..lo + n]]
                    }),
                };
                h(&rows)?;
                off += n;
            }
        }

        session.pos += m;
        done += m;
    }

    if lt {
        gpu.sync();
        let tot_ms = lt_t00.elapsed().as_secs_f64() * 1e3;
        let lay: f64 = lt_rows.iter().map(|r| r.2).sum();
        let row = |m: usize| lt_rows.iter().filter(|r| r.0 == m).map(|r| format!("{:.2}", r.2)).collect::<Vec<_>>().join(",");
        let mut ms: Vec<usize> = lt_rows.iter().map(|r| r.0).collect();
        ms.dedup();
        eprintln!("[pf_layer_timing] total={total} wall_ms={tot_ms:.2} layers_ms={lay:.2} outside_layers_ms={:.2} entry_to_loop_ms={:.2} entry_unix={lt_entry_unix:.3} fn_ms={:.2} kv={lt_a:.2} scratch={lt_b:.2} reuse={lt_reuse} pf_scratch={lt_c:.2}",
                  tot_ms - lay, lt_t00.duration_since(lt_entry).as_secs_f64() * 1e3, lt_entry.elapsed().as_secs_f64() * 1e3);
        for m in ms {
            eprintln!("[pf_layer_timing] m={m} per_layer_ms=[{}]", row(m));
        }
    }
    buf.qwen4moe_pf = Some(s);
    // Keep the chunk scratch process-wide (not in this session's cache): every request gets a new session cache,
    // and re-allocating ScratchBuffers + the qwen4moe prefill scratch cost ~100 ms per 4K prefill on B70.
    pf_spare_put(buf, buf_cap.max(m_cap));
    gc.chunked_scratch = None;
    gc.chunked_scratch_seq_len = 0;
    if let Some(entry) = ws_entry {
        REQ_WS_WINDOW.store(false, Ordering::Relaxed);
        let raw = tracked_now().saturating_sub(entry);
        let pool = REQ_WS_POOL_BYTES.load(Ordering::Relaxed);
        let stage = Q4M_STAGE_BYTES.load(Ordering::Relaxed);
        eprintln!(
            "[q4m_offload] req_ws_live m_cap={m_cap} bytes={} raw_delta={raw} stage_bytes={stage} pool_bytes={pool}",
            raw.saturating_sub(pool).saturating_sub(stage)
        );
    }
    Ok(ForwardResult {
        logits: last_logits,
        all_logits: None,
        hidden_state: Some(last_hidden),
        all_hidden_states: None,
        next_token: None,
        logprobs: None,
    })
}

/// Prefill of an image / video request (C-A): [`prefill_qwen4moe`] with the ViT rows spliced into the host f32
/// embedding of each chunk BEFORE the HC INIT broadcast, the 3-axis M-RoPE table built once and sliced per chunk,
/// and `session.mrope_position_delta` set for decode (C-B). The PLE row ids stay keyed on the raw pad token ids
/// (`run_chunk_vis` forms them from `ids` before the embedding, as HF does). `pending_vits` splice offsets are
/// relative to `input_ids`, as the Qwen3.6 splice reads them (`qwen/prefill.rs` vit splice). A window without
/// splices of a request that carries a table (`session.mrope_positions`) takes the same path, so its text rows get
/// the shifted positions.
#[allow(clippy::too_many_arguments)]
pub fn prefill_qwen4moe_vit(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    pending_vits: &[super::qwen::mrope::PendingVitSplice<'_>],
    computed_embeddings: &mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
) -> Result<ForwardResult, anyhow::Error> {
    prefill_qwen4moe_vit_cut(weights, input_ids, session, gpu, gpu_cache, start_pos, pending_vits, computed_embeddings, &[])
}

/// [`prefill_qwen4moe_vit`] with forced chunk ends at `cuts` (row indices of this call, ascending; see
/// [`cut_chunk_rows`]). The speculative route passes the image / video block ends the scheduler cuts the AR
/// prefill at, so its one call computes the same chunk shapes and the same greedy logits as the AR reference.
#[allow(clippy::too_many_arguments)]
pub fn prefill_qwen4moe_vit_cut(
    weights: &ModelWeights,
    input_ids: &[u32],
    session: &mut crate::cache::Session,
    gpu: &GpuDevice,
    gpu_cache: Option<&mut GpuSessionCache>,
    start_pos: usize,
    pending_vits: &[super::qwen::mrope::PendingVitSplice<'_>],
    computed_embeddings: &mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
    cuts: &[usize],
) -> Result<ForwardResult, anyhow::Error> {
    use super::qwen::mrope;
    let total = input_ids.len();
    let hidden = weights.hidden_size;
    anyhow::ensure!(total > 0, "qwen4moe vit prefill: input_ids must not be empty");

    // Position table of the rows of this call (built once; the chunks slice it).
    let table: [Vec<i32>; 3] = if let Some(full) = session.mrope_positions.as_ref() {
        anyhow::ensure!(
            start_pos + total <= full[0].len(),
            "qwen4moe vit prefill: positions [{start_pos}, {}) outside the {}-row table", start_pos + total, full[0].len()
        );
        [
            full[0][start_pos..start_pos + total].to_vec(),
            full[1][start_pos..start_pos + total].to_vec(),
            full[2][start_pos..start_pos + total].to_vec(),
        ]
    } else {
        anyhow::ensure!(start_pos == 0, "qwen4moe vit prefill: start_pos {start_pos} > 0 needs session.mrope_positions");
        let grids: Vec<(u32, u32, u32)> = pending_vits
            .iter()
            .map(|i| (i.image_grid_thw[0] as u32, i.image_grid_thw[1] as u32, i.image_grid_thw[2] as u32))
            .collect();
        mrope::compute_mrope_position_ids_vision(
            input_ids,
            (!grids.is_empty()).then_some(grids.as_slice()),
            &[crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID, crate::model::config::QWEN35_VL_VIDEO_TOKEN_ID],
            crate::model::config::QWEN35_VL_SPATIAL_MERGE_SIZE,
        )
        .map_err(anyhow::Error::msg)?
    };
    // Decode reads `pos + delta` on the 3 axes (`mrope_position_delta_from_full_table`, as the Qwen3.6 path).
    session.mrope_position_delta =
        vit_prefill_delta(session.mrope_positions.as_ref(), start_pos, session.mrope_position_delta, &table, total);
    tracing::info!("{}", mrope_delta_log_line(session.mrope_position_delta));

    // ViT output of each image (once per `image_index`), then the splice spans.
    let mut memo: Vec<(usize, std::sync::Arc<Vec<f32>>)> = Vec::new();
    let mut spans = Vec::with_capacity(pending_vits.len());
    let mut meta = Vec::with_capacity(pending_vits.len());
    for img in pending_vits {
        let out = if let Some(c) = img.cached_embedding.as_ref() {
            c.clone()
        } else if let Some((_, m)) = memo.iter().find(|(i, _)| *i == img.image_index) {
            m.clone()
        } else {
            let o = std::sync::Arc::new(crate::model::vit_forward::vit_forward_one_image_at(
                img.vit_weights,
                gpu,
                &crate::model::vit_forward::VitImageInput { pixel_values: img.pixel_values, grid_thw: img.image_grid_thw },
                img.image_index,
            )?);
            computed_embeddings.push((img.image_index, o.clone()));
            memo.push((img.image_index, o.clone()));
            o
        };
        anyhow::ensure!(
            img.vit_weights.config.out_hidden_size == hidden,
            "qwen4moe vit prefill: ViT output hidden size {} != model hidden_size {hidden}", img.vit_weights.config.out_hidden_size
        );
        anyhow::ensure!(
            out.len() == img.full_splice_len * hidden,
            "qwen4moe vit prefill: ViT output rows {} != full_splice_len {}", out.len() / hidden, img.full_splice_len
        );
        anyhow::ensure!(
            img.splice_start + img.splice_len <= total,
            "qwen4moe vit prefill: splice range [{}, {}) out of bounds for {total} rows", img.splice_start, img.splice_start + img.splice_len
        );
        spans.push((img.splice_start, img.splice_len, out, img.embedding_row_offset));
        meta.push((img.image_index, img.image_hash));
    }
    let vision = PrefillVision { table, spans, meta };

    if crate::model::mtp_qwen4moe::q4m_prefill_tap_active() {
        let mut hook = |c: &ChunkRows<'_>| -> Result<()> { crate::model::mtp_qwen4moe::q4m_prefill_tap_run(weights, gpu, c) };
        return prefill_qwen4moe_impl(weights, input_ids, session, gpu, gpu_cache, start_pos, q4m_prefill_m(), Some(&mut hook), Some(&vision), cuts);
    }
    prefill_qwen4moe_impl(weights, input_ids, session, gpu, gpu_cache, start_pos, q4m_prefill_m(), None, Some(&vision), cuts)
}

/// `GpuDevice` drop calls `laiath_gpu_shutdown()` unconditionally (process-global queue, no refcount): under the
/// parallel libtest runner the first qwen4moe GPU test to finish tears the queue down under another (seen as
/// `memcpy failed` in the weight upload). Every qwen4moe GPU test takes this guard before `GpuDevice::init`.
#[cfg(test)]
pub(crate) static QWEN4MOE_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    /// The verify position builder (the one `run_chunk_vis` and the AR FA rows upload): `pos0 + delta + t` on all
    /// 3 axes, delta 0 equals the old flat table.
    #[test]
    fn q4m_verify_builder_uses_delta() {
        let flat: Vec<i32> = (20..25).collect();
        assert_eq!(q4m_verify_pos_table(20, 5, 0), [flat.clone(), flat.clone(), flat].concat());
        let sh: Vec<i32> = (17..22).collect();
        assert_eq!(q4m_verify_pos_table(20, 5, -3), [sh.clone(), sh.clone(), sh].concat());
        let up: Vec<i32> = (27..32).collect();
        assert_eq!(q4m_verify_pos_table(20, 5, 7), [up.clone(), up.clone(), up].concat());
    }
    /// The forced-cut chunk rows equal the scheduler's rule (`vision_boundary_after` + `group_leader_chunk_end`):
    /// a video prompt of 468 rows with its block end at 449 runs 449 + 19 rows, as the AR route does.
    #[test]
    fn cut_chunk_rows_follows_scheduler_rule() {
        assert_eq!(cut_chunk_rows(0, 468, 4096, &[]), 468);
        assert_eq!(cut_chunk_rows(0, 468, 4096, &[449]), 449);
        assert_eq!(cut_chunk_rows(449, 468, 4096, &[449]), 19);
        // A cut within 64 rows of `done` is dropped.
        assert_eq!(cut_chunk_rows(400, 468, 4096, &[449]), 68);
        // m_cap smaller than the cut: the cap wins while more than 64 rows remain to the cut.
        assert_eq!(cut_chunk_rows(0, 1000, 256, &[449]), 256);
        // 64 or fewer rows left to the cut after a capped chunk: the end moves back to cut - 65.
        assert_eq!(cut_chunk_rows(0, 1000, 420, &[449]), 384);
        // A cut past `total` is ignored.
        assert_eq!(cut_chunk_rows(0, 300, 4096, &[449]), 300);
    }

    use crate::model::gguf::GgufFile;

    fn params() -> PleParams {
        let mut offs = [0u64; PLE_N_HEADS];
        let mut vocab = [0u64; PLE_N_HEADS];
        for h in 0..PLE_N_HEADS {
            vocab[h] = 997 + h as u64;
            offs[h] = 1000 * h as u64;
        }
        PleParams {
            ngram_size: 3, heads_per_ngram: 8, conv_kernel: 4, eos_token_id: 2, image_token_id: 3,
            layer_multipliers: [3, 5, 7], head_offsets: offs, head_vocab_sizes: vocab,
            head_dim: 128, emb_len: 2048, conv_channels: 8192, layer: 1,
        }
    }

    /// The GDN conv1d over ascending chunks with the resident state (zero at pos 0, `use_conv_history` always
    /// true, as `prefill_qwen4moe` calls it) equals the one-shot zero-pad conv over all rows, and the state ends
    /// as the last `k-1` input columns (the decode history). Negative control: the old call pattern (zero-pad,
    /// no writeback, on the chunk at pos 0) leaves the state zero and the next chunk differs.
    /// Dims re-derived for qwen4moe: conv kernel 4 (`ssm_conv1d` [4, C]), 64 channels as a stand-in for C.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-prefill", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_conv_tiles_carry_tail_from_pos0() {
        use laiath_kernels::elementwise as ew;
        const C: usize = 64;
        const K: usize = 4;
        const T: usize = 10;
        const T0: usize = 4; // first chunk rows; second chunk T - T0
        let _g = super::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("gdn_conv_tiles_carry_tail_from_pos0: GPU init failed");
        let mut st = 12345u64;
        let mut rnd = || {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((st >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let x: Vec<f32> = (0..C * T).map(|_| rnd()).collect(); // channels-first [C, T]
        let w: Vec<f32> = (0..C * K).map(|_| rnd()).collect();
        let tile = |r0: usize, n: usize| -> Vec<f32> {
            (0..C).flat_map(|c| x[c * T + r0..c * T + r0 + n].to_vec()).collect()
        };
        let wd = gpu.alloc::<f32>(C * K).unwrap();
        wd.copy_from_host(&w).unwrap();
        // Reference: one-shot zero-pad conv over all T rows.
        let xd = gpu.alloc::<f32>(C * T).unwrap();
        xd.copy_from_host(&x).unwrap();
        let yd = gpu.alloc::<f32>(C * T).unwrap();
        let rc = unsafe { ew::laiath_conv1d_depthwise(xd.as_ptr(), wd.as_ptr(), yd.as_mut_ptr(), C as i32, T as i32, K as i32) };
        assert_eq!(rc, 0);
        gpu.sync();
        let mut want = vec![0f32; C * T];
        yd.copy_to_host(&mut want).unwrap();
        // Runs the two chunks; `pos0_with_state` selects the fixed (true) or the old (false) call at chunk 0.
        let run = |pos0_with_state: bool| -> (Vec<f32>, Vec<f32>) {
            let sd = gpu.alloc::<f32>(C * (K - 1)).unwrap();
            sd.copy_from_host(&vec![0f32; C * (K - 1)]).unwrap();
            let mut out = vec![0f32; C * T];
            for (r0, n) in [(0usize, T0), (T0, T - T0)] {
                let xt = gpu.alloc::<f32>(C * n).unwrap();
                xt.copy_from_host(&tile(r0, n)).unwrap();
                let yt = gpu.alloc::<f32>(C * n).unwrap();
                let rc = unsafe {
                    if r0 == 0 && !pos0_with_state {
                        ew::laiath_conv1d_depthwise(xt.as_ptr(), wd.as_ptr(), yt.as_mut_ptr(), C as i32, n as i32, K as i32)
                    } else {
                        ew::laiath_conv1d_depthwise_with_state(
                            xt.as_ptr(), wd.as_ptr(), yt.as_mut_ptr(), C as i32, n as i32, K as i32, sd.as_mut_ptr(), 1,
                        )
                    }
                };
                assert_eq!(rc, 0);
                gpu.sync();
                let mut y = vec![0f32; C * n];
                yt.copy_to_host(&mut y).unwrap();
                for c in 0..C {
                    out[c * T + r0..c * T + r0 + n].copy_from_slice(&y[c * n..(c + 1) * n]);
                }
            }
            let mut s = vec![0f32; C * (K - 1)];
            sd.copy_to_host(&mut s).unwrap();
            (out, s)
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| (p - q).abs() <= 1e-6);
        // The call site's decision (a revert to `tpos > 0` makes the pos-0 chunk fail here).
        assert!(super::gdn_conv_use_history(0) && super::gdn_conv_use_history(T0), "call site must keep the history at tpos 0");
        let (got, tail) = run(super::gdn_conv_use_history(0));
        assert!(close(&got, &want), "chunked conv with the resident state differs from the one-shot conv");
        let want_tail: Vec<f32> = (0..C).flat_map(|c| x[c * T + T - (K - 1)..c * T + T].to_vec()).collect();
        assert_eq!(tail, want_tail, "conv state is not the last k-1 input columns");
        let (old, _) = run(false);
        assert!(!close(&old, &want), "negative control: the old pos-0 zero-pad call must break the next chunk");
    }

    /// A 7-token chunk from a 2-token restored history gives the row ids and both carriers of 7 calls of the
    /// decode order (`ple_row_ids(hist ++ tok)` then push). Positive control: the wrong order (push, then ids
    /// over `hist ++ tok`) must differ.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="qwen4moe-ple", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_chunk_row_ids_match_per_token() {
        let p = params();
        let keep = p.ngram_size - 1;
        let restored = vec![11u32, 12];
        let toks = [21u32, 22, 23, 24, 25, 26, 27];

        // Reference: decode order, one token at a time.
        let (mut rs, mut rg) = (restored.clone(), restored.clone());
        let mut want = Vec::new();
        for &t in &toks {
            let mut h = rs.clone();
            h.push(t);
            want.push(ple_row_ids(&h, &p));
            push_keep(&mut rs, t, keep);
            push_keep(&mut rg, t, keep);
        }

        let (mut cs, mut cg) = (restored.clone(), restored.clone());
        let got = ple_chunk_row_ids(&mut cs, &mut cg, &toks, &p);
        assert_eq!(got.len(), 7);
        assert_eq!(got, want);
        assert_eq!(cs, rs);
        assert_eq!(cg, rg);
        assert_eq!(cs, vec![26, 27]);

        // Positive control: push before forming the ids.
        let mut ws = restored.clone();
        let mut wrong = Vec::new();
        for &t in &toks {
            push_keep(&mut ws, t, keep);
            let mut h = ws.clone();
            h.push(t);
            wrong.push(ple_row_ids(&h, &p));
        }
        assert_ne!(wrong, want, "the check must fail under the wrong push order");
    }

    /// R5 / R19 (U1): the logits of a 32-token prefill (one chunk) equal 32 single steps (token 0 through the
    /// 1-row prefill, tokens 1..31 through `decode_step_qwen4moe`). The prompt is a 16-token block repeated twice,
    /// so the decisive next token is ids[0]. Asserts: (a) prefill logits not all zero; (b) decode-vs-prefill max
    /// abs diff < the max abs diff of the different-last-token control; (c) KL(decode||prefill) < the control KL;
    /// (d) prefill argmax == ids[0]; (e) decode argmax == ids[0]; (f) chained 16+16 prefill bit-identical to the
    /// 32-row prefill with the small-m oneDNN route off (`LAIATH_QWEN4_SMALLM_ONEDNN=0`); with the route on at m=16
    /// (default) both chunks take the m-dependent oneDNN arms, so (f) then asserts the same argmax and a max abs
    /// diff below the one-token control. Bit equality is for the current m dispatch (measured exact, debug-graph-6 exp-5; exp-5 chunk 2 differs, so
    /// this is a property of the m=16/m=32 kernel choice, not a law; plan.md §36.2, §38.2). KL_MAX and MARGIN_MIN were dropped (plan.md §26):
    /// the decode-drift quality bound is V11's (thresholds.json 2b1), not this guard's. Decode rounds the FA input
    /// and the m=1 K-quant MoE I/O to bf16 while prefill keeps f32 (plan.md §24), so logits drift; the guard only
    /// requires the two paths to differ less than a different input does.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-prefill", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn prefill_logits_equal_single_decode_steps() {
        use crate::cache::Session;
        const N: usize = 32;
        // KL(P||Q) over the full vocabulary from logits, f64, max-subtracted log-softmax (me_metrics.py:50-53).
        let kl = |p: &[f32], q: &[f32]| -> f64 {
            let lsm = |x: &[f32]| -> Vec<f64> {
                let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let s: f64 = x.iter().map(|v| (*v as f64 - m).exp()).sum();
                let ln_s = s.ln();
                x.iter().map(|v| *v as f64 - m - ln_s).collect()
            };
            let (lp, lq) = (lsm(p), lsm(q));
            lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
        };
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = super::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        // Same post-load step as the engine (lib.rs `convert_layers_q8_to_soa` after `load`): the fused
        // K-quant MoE needs the Q5_K expert SOA views (no AOS Q5_K fused variant).
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        // repeated block: in-context copy makes the next token (ids[0]) decisive, so argmax equality is a real
        // check (plan.md §25)
        const BLOCK: usize = 16;
        let ids: Vec<u32> = (0..N as u32).map(|i| 1000 + ((i % BLOCK as u32) * 131) % 5000).collect();

        let fresh = || {
            let session = Session::new(
                &weights.layer_types, weights.n_kv_heads, weights.head_dim, 256, weights.config.gdn_geometry(),
            );
            let gc = GpuSessionCache::from_session_standalone(&session, &weights, &gpu).expect("gpu cache");
            (session, gc)
        };
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();

        // One 32-row prefill.
        let batched = |prompt: &[u32]| -> Vec<f32> {
            let (mut session, mut gc) = fresh();
            gc.ensure_paged_block_capacity_self(prompt.len() - 1).expect("paged blocks");
            let r = prefill_qwen4moe(&weights, prompt, &mut session, &gpu, Some(&mut gc), 0).expect("prefill");
            assert_eq!(session.pos, prompt.len());
            r.logits
        };
        // Token 0 through the 1-row prefill, the rest through decode.
        let stepwise = |prompt: &[u32]| -> Vec<f32> {
            let (mut session, mut gc) = fresh();
            gc.ensure_paged_block_capacity_self(0).expect("paged blocks");
            let mut logits = prefill_qwen4moe(&weights, &prompt[..1], &mut session, &gpu, Some(&mut gc), 0)
                .expect("1-row prefill")
                .logits;
            for (i, &t) in prompt.iter().enumerate().skip(1) {
                gc.ensure_paged_block_capacity_self(i).expect("paged blocks (decode)");
                logits = decode_step_qwen4moe(&weights, t, &mut session, &gpu, Some(&mut gc), DecodeOpts::default())
                    .expect("decode step")
                    .logits;
            }
            assert_eq!(session.pos, prompt.len());
            logits
        };
        // Consecutive `chunk`-row prefills on one session; start_pos = slice offset = session.pos before the call.
        let chained = |prompt: &[u32], chunk: usize| -> Vec<f32> {
            let (mut session, mut gc) = fresh();
            let mut logits = Vec::new();
            let mut start_pos = 0usize;
            for slice in prompt.chunks(chunk) {
                gc.ensure_paged_block_capacity_self(start_pos + slice.len() - 1).expect("paged blocks (chunk)");
                logits = prefill_qwen4moe(&weights, slice, &mut session, &gpu, Some(&mut gc), start_pos)
                    .expect("chunk prefill")
                    .logits;
                start_pos += slice.len();
            }
            assert_eq!(session.pos, prompt.len());
            logits
        };
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);

        let want = stepwise(&ids);
        let got = batched(&ids);
        assert_eq!(got.len(), want.len());
        // Control input: another last token (prefill runs before any assertion so the numbers always print).
        let mut other = ids.clone();
        other[N - 1] = ids[N - 1] + 7;
        let ctl = batched(&other);

        let ch = chained(&ids, 16);
        let chunk_eq = ch.len() == got.len() && ch.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits());
        let chunk_max_abs = ch
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, |m, d| if d.is_nan() || d > m { d } else { m });

        let kl_v = kl(&want, &got);
        let kl_rev = kl(&got, &want);
        let max_abs = max_diff(&got, &want);
        let (a_dec, a_pf) = (argmax(&want), argmax(&got));
        let mut sorted = want.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let margin_dec = sorted[0] - sorted[1];
        let mut sorted_pf = got.clone();
        sorted_pf.sort_by(|a, b| b.total_cmp(a));
        let margin_pf = sorted_pf[0] - sorted_pf[1];
        let kl_ctl = kl(&want, &ctl);
        let max_abs_ctl = max_diff(&ctl, &want);
        let expect = ids[0];
        println!(
            "U12-METRICS n={N} kl={kl_v:.6e} kl_rev={kl_rev:.6e} max_abs={max_abs:.6e} argmax_dec={a_dec} \
             argmax_pf={a_pf} margin_dec={margin_dec:.6e} margin_pf={margin_pf:.6e} expect={expect} \
             kl_ctl={kl_ctl:.6e} max_abs_ctl={max_abs_ctl:.6e}"
        );
        let top5 = |v: &[f32]| -> String {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            idx.iter().take(5).map(|&i| format!("{i}:{:.4}", v[i])).collect::<Vec<_>>().join(",")
        };
        println!("U12-TOP dec=[{}] pf=[{}]", top5(&want), top5(&got));
        println!("U12-CHAIN chunk=16 chunk_eq={} max_abs={chunk_max_abs:.6e}", chunk_eq as u8);
        assert!(got.iter().any(|v| *v != 0.0), "prefill logits are all zero");
        // The small-m oneDNN prefill route (LAIATH_QWEN4_SMALLM_ONEDNN, default min m 10) takes the oneDNN /
        // bf16-staged arms, whose sums depend on m (the m > 64 tolerance class). With min m n <= 32 at least one
        // of the 16-row and 32-row chunk sizes is on that m-dependent arm (both for n <= 16, only the 32-row
        // prefill for 17..=32), so bit equality is not expected; the chain must keep the argmax and differ from
        // the 32-row prefill less than the one-token control does. Bit equality holds only when neither chunk
        // size takes the route: route off (None) or n > 32.
        if crate::model::utils::qwen4_smallm_onednn_min_m().is_some_and(|n| n <= 32) {
            assert_eq!(argmax(&ch), a_pf, "chained 16+16 prefill argmax differs from the 32-row prefill");
            assert!(
                chunk_max_abs < max_abs_ctl,
                "chained 16+16 vs 32-row prefill max abs {chunk_max_abs} >= one-token control {max_abs_ctl}"
            );
        } else {
            assert!(
                chunk_eq,
                "chained 16+16 prefill differs from the 32-row prefill (max abs {chunk_max_abs}, chunk_eq false): \
                 carry defect or an m-dependent kernel choice between m=16 and m=32"
            );
        }
        // Relative to the one-token control measured in this run, so no tuned bound: the zero-MoE defect gave
        // max_abs 12.107 vs control 9.451 on the same prompt; healthy runs 0.20x / 0.07x (plan.md §26).
        assert!(
            max_abs < max_abs_ctl,
            "decode vs prefill max abs {max_abs} >= one-token control {max_abs_ctl}: paths disagree more than a different input"
        );
        assert!(kl_v < kl_ctl, "KL(decode||prefill) {kl_v} >= control KL {kl_ctl}");
        assert!(
            a_pf == ids[0] as usize,
            "prefill path did not continue the repeated block (expected {}, got {a_pf})", ids[0]
        );
        assert!(
            a_dec == ids[0] as usize,
            "decode path did not continue the repeated block (expected {}, got {a_dec})", ids[0]
        );
    }

    /// RT-107 (behavioral-guidelines rule 9): the prefill chunk limit (`m_cap`) chosen by the
    /// load-time fallback changes only the kernel row tiling, not the function. N = 2560 rows (two chunks at 2048,
    /// three at 1024, five at 512); the full-vocabulary last-row logits of m 1024 and 512 must have the same argmax as
    /// m 2048 and KL(m2048 || m) below the control KL (the 2048 run vs a prompt whose last token differs; the
    /// control of `prefill_logits_equal_single_decode_steps`).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-prefill", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn prefill_logits_mcap_tolerance() {
        use crate::cache::Session;
        const N: usize = 2560;
        let kl = |p: &[f32], q: &[f32]| -> f64 {
            let lsm = |x: &[f32]| -> Vec<f64> {
                let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let s: f64 = x.iter().map(|v| (*v as f64 - m).exp()).sum();
                let ln_s = s.ln();
                x.iter().map(|v| *v as f64 - m - ln_s).collect()
            };
            let (lp, lq) = (lsm(p), lsm(q));
            lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
        };
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let _g = super::QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let weights = weights;
        const BLOCK: usize = 16;
        let ids: Vec<u32> = (0..N as u32).map(|i| 1000 + ((i % BLOCK as u32) * 131) % 5000).collect();
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
        // A fresh session per run; one prefill at the given chunk limit.
        let run = |prompt: &[u32], m_cap_limit: usize| -> Vec<f32> {
            let session = Session::new(
                &weights.layer_types, weights.n_kv_heads, weights.head_dim, N + 64, weights.config.gdn_geometry(),
            );
            let mut session = session;
            let mut gc = GpuSessionCache::from_session_standalone(&session, &weights, &gpu).expect("gpu cache");
            gc.ensure_paged_block_capacity_self(prompt.len() - 1).expect("paged blocks");
            let r = prefill_qwen4moe_with_mcap(&weights, prompt, &mut session, &gpu, Some(&mut gc), 0, m_cap_limit, None)
                .expect("prefill");
            assert_eq!(session.pos, prompt.len());
            r.logits
        };
        let base = run(&ids, 2048);
        assert!(base.iter().any(|v| *v != 0.0), "m 2048 logits are all zero");
        let mut other = ids.clone();
        other[N - 1] = ids[N - 1] + 7;
        let ctl = run(&other, 2048);
        let kl_ctl = kl(&base, &ctl);
        for m in [1024usize, 512] {
            let got = run(&ids, m);
            assert_eq!(got.len(), base.len());
            let kl_m = kl(&base, &got);
            let argmax_eq = argmax(&got) == argmax(&base);
            println!("U3-MCAP m={m} kl={kl_m:.6e} kl_ctl={kl_ctl:.6e} argmax_eq={}", argmax_eq as u8);
            assert!(argmax_eq, "argmax at m {m} differs from m 2048");
            assert!(kl_m < kl_ctl, "KL(m2048||m{m}) {kl_m} >= control KL {kl_ctl}");
        }
    }

    /// The ViT rows are patched into the HOST f32 embedding (the buffer uploaded to `block_out` before layer 0
    /// `HC_MODE_INIT` replicates it into the HC streams); a span straddling a chunk edge contributes only the rows
    /// inside each chunk, from the right source offset. Positive control: a wrong destination row differs.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn vit_splice_rows_before_hc() {
        const H: usize = 4;
        // Prompt of 10 rows; an image span at rows [3, 7) whose ViT output is 4 rows of value 100 + row.
        let out: Vec<f32> = (0..4).flat_map(|r| vec![100.0 + r as f32; H]).collect();
        let pv = PrefillVision {
            table: [(0..10).collect(), (0..10).collect(), (0..10).collect()],
            spans: vec![(3, 4, std::sync::Arc::new(out), 0)],
            meta: vec![],
        };
        let mut full = vec![0.0f32; 10 * H];
        for (done, m) in [(0usize, 4usize), (4, 4), (8, 2)] {
            let cv = pv.chunk(done, m, H).unwrap();
            let mut emb = vec![0.0f32; m * H];
            splice_rows_into(&mut emb, H, &cv.rows).unwrap();
            full[done * H..(done + m) * H].copy_from_slice(&emb);
        }
        for row in 0..10 {
            let want = if (3..7).contains(&row) { 100.0 + (row - 3) as f32 } else { 0.0 };
            assert!(full[row * H..(row + 1) * H].iter().all(|v| *v == want), "row {row}");
        }
        // Control: a source one row off lands on different values.
        let mut wrong = vec![0.0f32; 4 * H];
        splice_rows_into(&mut wrong, H, &[(1, &[7.0; H])]).unwrap();
        assert_ne!(&wrong[3 * H..], &full[3 * H..7 * H]);
        assert!(splice_rows_into(&mut vec![0.0; H], H, &[(1, &[1.0; H])]).is_err());
    }

    /// The 3-axis table is built once over the call and sliced per chunk: the concatenation of the chunk slices is
    /// the table, also when the image span straddles a chunk edge. Control: recomputing a chunk from its own ids
    /// (the per-chunk rebuild) cannot see the straddling image and differs or fails.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn mrope_table_slice_per_chunk() {
        use super::super::qwen::mrope;
        let img = crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID;
        // 3 text rows, a 2x2-merged image (grid 1x4x4 -> 4 rows) at rows [3, 7), 3 text rows.
        let mut ids = vec![11u32, 12, 13];
        ids.extend([img; 4]);
        ids.extend([21u32, 22, 23]);
        let table = mrope::compute_mrope_position_ids(&ids, Some(&[(1, 4, 4)]), img, 2).unwrap();
        assert_ne!(table[1], table[0], "the image rows must move the H axis");
        let mut cat: [Vec<i32>; 3] = Default::default();
        for (lo, hi) in [(0usize, 4usize), (4, 8), (8, 10)] {
            let sl = mrope::mrope_chunk_slice(&table, lo, hi).unwrap();
            for a in 0..3 {
                cat[a].extend_from_slice(sl[a]);
            }
        }
        assert_eq!(cat, table);
        assert!(mrope::mrope_chunk_slice(&table, 8, 11).is_err());
        // Control: the chunk [4, 8) rebuilt from its own ids.
        let own = mrope::compute_mrope_position_ids(&ids[4..8], Some(&[(1, 4, 4)]), img, 2);
        let sl = mrope::mrope_chunk_slice(&table, 4, 8).unwrap();
        assert!(own.map_or(true, |o| o[1].as_slice() != sl[1]));
        // The text rows after the image continue past the image extent (delta != 0 for decode).
        assert_ne!(mrope::mrope_position_delta_from_full_table(&table), 0);
    }

    /// The Q4M vit path emits what the driver reads: per chunk and per splice piece the trace inputs (chunk-relative
    /// start, source row, absolute start, image identity) and the `mrope_position_delta=<n>` line with the delta the
    /// decode uses. Controls: a straddling span splits into two pieces with a shifted source row; the delta line
    /// parses back to the table's delta and a wrong delta does not equal it.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn q4m_vit_trace_and_delta() {
        use super::super::qwen::mrope;
        const H: usize = 2;
        let img_id = crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID;
        let mut ids = vec![11u32, 12, 13];
        ids.extend([img_id; 4]);
        ids.extend([21u32, 22, 23]);
        let table = mrope::compute_mrope_position_ids(&ids, Some(&[(1, 4, 4)]), img_id, 2).unwrap();
        let out: Vec<f32> = (0..4).flat_map(|r| vec![1.0 + r as f32; H]).collect();
        let pv = PrefillVision {
            table: table.clone(),
            spans: vec![(3, 4, std::sync::Arc::new(out), 0)],
            meta: vec![(5, 0xabcd)],
        };
        // Chunks [0,4) [4,8) [8,10): the span splits in two pieces, none in the last chunk.
        assert_eq!(pv.pieces(0, 4), vec![ChunkPiece { rel: 3, src_row: 0, n: 1, image_index: 5, image_hash: 0xabcd }]);
        assert_eq!(pv.pieces(4, 4), vec![ChunkPiece { rel: 0, src_row: 1, n: 3, image_index: 5, image_hash: 0xabcd }]);
        assert!(pv.pieces(8, 2).is_empty());
        // The pieces line up with the spliced rows and the chunk-relative axes of the trace.
        let cv = pv.chunk(4, 4, H).unwrap();
        assert_eq!(cv.rows.len(), 1);
        assert_eq!(cv.rows[0].1.len(), 3 * H);
        assert_eq!(cv.positions[1], &table[1][4..8]);
        // Trace must not panic on a piece (axes slices cover rel..rel+n).
        trace_chunk_splices(&pv, &cv, 4, 4, H, 0);
        // Delta line: the number decode adds equals the table's delta, and it is non-zero for an image.
        let want = mrope::mrope_position_delta_from_full_table(&table);
        assert_ne!(want, 0);
        let got = vit_prefill_delta(Some(&table), 0, 99, &table, ids.len());
        assert_eq!(got, want);
        let line = mrope_delta_log_line(got);
        let n: i64 = line.strip_prefix("mrope_position_delta=").expect("prefix").parse().expect("integer");
        assert_eq!(n, want);
        assert_ne!(n, want + 1);
        // Without a session table the delta comes from the call's own table.
        assert_eq!(vit_prefill_delta(None, 0, 99, &table, ids.len()), table.iter().flat_map(|a| a.iter().copied()).max().unwrap() as i64 + 1 - ids.len() as i64);
    }

    /// PLE row ids are formed from the RAW token ids: an image/video pad id keeps its own row, it is not replaced
    /// by another id. Control: the same call over ids with the pad replaced by 0 differs.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="VIT", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn ple_ids_raw_at_pad() {
        let p = params();
        let pad = crate::model::config::QWEN35_VL_IMAGE_TOKEN_ID;
        let toks = [5u32, 6, pad, pad, pad, 7, 8];
        let (mut s, mut g) = (Vec::new(), Vec::new());
        let got = ple_chunk_row_ids(&mut s, &mut g, &toks, &p);
        let mut want = Vec::new();
        for i in 0..toks.len() {
            want.push(ple_row_ids(&toks[..=i], &p));
        }
        assert_eq!(got, want);
        let masked: Vec<u32> = toks.iter().map(|&t| if t == pad { 0 } else { t }).collect();
        let (mut s2, mut g2) = (Vec::new(), Vec::new());
        assert_ne!(ple_chunk_row_ids(&mut s2, &mut g2, &masked, &p), got);
    }
}
