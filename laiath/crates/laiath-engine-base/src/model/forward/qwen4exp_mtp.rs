// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! qwen4exp MTP draft forward at Flash-Next dims (WP-S1q3; plan C-DRAFT, 11b H5-H9, H12).
//!
//! Per chunk of <= 8 rows (every C-ROWS call is chunked, 11e D-CHUNK):
//! 1. input branches (H5): `E = fc_embedding(rms(e) * pre_fc_norm_embedding)`; per hc stream
//!    `R[s] = fc_hidden(pooled_rms(h) * pre_fc_norm_hidden)[s] + E` (no concatenated eh_proj);
//! 2. attention hyper-connection read (`hc_a_rows` NORM_ONLY + `hc_bcde_rows`), ONE FA layer through
//!    `fa_indexer_rows` on a head `Q4eFaTarget` (head-owned paged KV, head indexer; m = 1..=VERIFY_M_MAX runs the
//!    m-row pass `fa_indexer_rows_m` on the BF16 head weights, its positions ring gives each drafted row its own
//!    RoPE position);
//! 3. KvOnly rows stop here (V8). Draft rows: ffn hc read (COMBINE) -> head MoE (own route on the KD1 kernels,
//!    never `moe_decode` / `moe_rows`) -> final mixer COMBINE + `hc_bcde_rows` (no inject) -> trunk LM head
//!    (`proj_rows(IQ4_XS)`) -> argmax (H12 rule for drafts).
//!
//! Every launch is an existing fast kernel or a KD1/KD2 variant; draft tokens never reach the client directly.

#![cfg(feature = "sycl")]

use anyhow::{bail, Result};
use laiath_kernels::dequant_iq2 as k2;
use laiath_kernels::dequant_q2_0 as k1;
use laiath_kernels::elementwise as ew;
use laiath_kernels::elementwise_q4_0 as elementwise;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice, HostBuffer};
use laiath_kernels::hc_mix as k5;

use super::qwen4exp_attn::{fa_indexer_prefill_on, fa_indexer_rows, idx_scratch_budget_bytes, Q4eFaTarget};
use super::qwen4exp_prefill::{hc_a, hc_bcde, prefill_m_body, Qwen4ExpPrefillScratch};
#[cfg(test)]
use super::qwen4exp_moe::route_top_k;
use super::qwen4exp_moe::Qwen4ExpMoeRowsScratch;
use super::qwen4exp_verify::{moe_rows_scratch_bytes, rows_scratch_bytes};
use super::qwen4exp_rows::{hc_a_rows, hc_bcde_rows, proj_rows, Qwen4ExpRowsScratch};
use crate::model::arch::qwen4exp_kv::{idx_pool_elems, idx_prefill_rows, KPOOL};
use crate::model::mtp_qwen4exp_check::{fill_guard, fill_tiles, FillGuard};
use crate::model::arch::qwen4exp_mtp::{Qwen4ExpMtpHead, Q4E_EXPERT_UP_OFFSET};
use crate::model::mtp_qwen4moe_policy::K_MAX;
use crate::model::scratch::ScratchBuffers;
use crate::model::session_cache::GpuSessionCache;
use crate::model::weights::{FaWeights, ModelWeights};

/// Largest row chunk of one C-ROWS call (`laiath_dequant_matvec_iq_m` / `bf16w` bound).
const M_CHUNK: usize = 8;
/// hc streams of the residual and the pooled hidden width factor.
const HC: usize = 4;
/// Rows a verify can carry (`VERIFY_M_MAX`): `k + 1` with `k <= K_MAX`; the residual ping-pong slots hold this many.
const FEED_ROWS_MAX: usize = K_MAX + 1;
/// BF16 / IQ4_XS (LM head) / Q2_0 GGUF dtype ids.
const DTYPE_BF16: u32 = 30;
const DTYPE_IQ4_XS: u32 = 23;
const Q2_0_DTYPE: i32 = 42;
/// Head expert / shared-expert ffn width: the trunk's expert ffn (what `HeadDims::from_trunk` / `check_head`
/// enforce). The head MoE scratch assumes one ffn for the experts and the shared expert, so a trunk whose
/// `shared_intermediate` differs is refused.
fn head_ffn(weights: &ModelWeights) -> Result<usize> {
    let moe = weights.config.moe.ok_or_else(|| anyhow::anyhow!("qwen4exp mtp: trunk config has no moe block"))?;
    if moe.shared_intermediate != moe.intermediate_size {
        bail!(
            "qwen4exp mtp: shared_intermediate {} != expert intermediate_size {} (head MoE scratch assumes one ffn)",
            moe.shared_intermediate, moe.intermediate_size
        );
    }
    Ok(moe.intermediate_size)
}
/// RMSNorm eps of the two pre-fc norms (the head's own `EPS`).
const HEAD_EPS: f32 = 1e-6;

fn check_rc(op: &str, rc: i32) -> Result<()> {
    if rc != 0 {
        bail!("qwen4exp mtp {op} failed rc={rc}");
    }
    Ok(())
}

/// Queue-ordered device copy (no host wait): the next reader is a kernel launched through `get_queue()`, which
/// flushes the lazy anchor (RT-101b, RT-110). Twin of `qwen4exp_verify::d2d_q`.
fn d2d_q(op: &str, dst: *mut f32, src: *const f32, n: usize) -> Result<()> {
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
            dst as *mut u8, src as *const u8, (n * std::mem::size_of::<f32>()) as i64)
    };
    check_rc(op, rc)
}

/// Test-only: residual-slot allocations (H1; first use included; U3).
#[cfg(test)]
pub(crate) static DRAFT_HC_GROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only: `Qwen4ExpMtpKv::read_tok` calls (the d2h of draft ids; U2 of WP-S1q26b).
#[cfg(test)]
pub(crate) static DRAFT_READBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only: rows per K/V draft pass tile, 0 = the trunk body chunk rows. Set only through [`KvFillTileOverride`].
#[cfg(test)]
static KV_FILL_TILE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test-only guard: forces the K/V draft pass tile rows until dropped.
#[cfg(test)]
pub(crate) struct KvFillTileOverride;

#[cfg(test)]
impl KvFillTileOverride {
    pub(crate) fn new(rows: usize) -> Self {
        KV_FILL_TILE.store(rows, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

#[cfg(test)]
impl Drop for KvFillTileOverride {
    fn drop(&mut self) {
        KV_FILL_TILE.store(0, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Test-only counters of [`drain_all_queues`]: every call, and the calls whose copy-queue wait returned 0.
#[cfg(test)]
pub(crate) static DRAIN_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static DRAIN_COPYQ_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Test-only: a non-zero value is returned by `drain_all_queues` after its three real calls (0 = off).
#[cfg(test)]
pub(crate) static DRAIN_FORCE_RC: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
/// Test-only probes of the K/V draft pass invariants: a non-zero limit lowers the reported row capacity `cap` /
/// the trunk `pf` scratch `m_cap` (0 = off).
#[cfg(test)]
pub(crate) static KV_FILL_CAP_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static KV_FILL_PF_M_CAP_LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Test-only oracle switch (WP-S1q26a U3): a draft call's head FA runs the per-row arm instead of the m-row pass.
#[cfg(test)]
pub(crate) static HEAD_FA_ROWWISE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Test-only oracle (WP-S1q26c U1): the Draft tail (ffn hc, head MoE, mix hc, hc_out, LM head, argmax) runs on all m
/// rows of a chunk, as before the last-row change; `MtpOutE::draft` holds one id per row and the residual slot one
/// row per input row.
#[cfg(test)]
pub(crate) static DRAFT_ALL_ROWS_TAIL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Test-only fault mode of the pass at its first tile: 1 = Err after the tile, 2 = panic after the first tile's FA call.
#[cfg(test)]
pub(crate) static KV_FILL_FAULT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Test-only host copy of the inputs of one `kv_draft_pass` call (U1 replays it through [`kv_rowwise_oracle`]).
#[cfg(test)]
pub(crate) struct KvPassCall {
    pub ids: Vec<u32>,
    pub rows: Vec<f32>,
    pub h_prev: Vec<f32>,
    pub call_start: usize,
}

/// Test-only: when `Some`, `hooked_prefill` pushes the inputs of each K/V draft pass just before the pass.
#[cfg(test)]
pub(crate) static KV_PASS_CAPTURE: std::sync::Mutex<Option<Vec<KvPassCall>>> = std::sync::Mutex::new(None);

/// Rows of one K/V draft pass tile: the trunk's body chunk rows (never the scratch `m_cap`, G1).
pub(crate) fn fill_tile_rows() -> usize {
    #[cfg(test)]
    {
        let t = KV_FILL_TILE.load(std::sync::atomic::Ordering::SeqCst);
        if t > 0 {
            return t;
        }
    }
    prefill_m_body()
}

/// Drain every queue the pass or the trunk may have work on (RT-275): the copy queue, the compute queue's wait on
/// the copy events, then the full sync (which reports a device fault, -1). All three always run; returns the first
/// non-zero rc.
pub(crate) fn drain_all_queues() -> i32 {
    let (a, b, c) = unsafe {
        (
            laiath_kernels::gpu::laiath_gpu_copy_queue_wait(),
            laiath_kernels::gpu::laiath_gpu_depend_on_copies(),
            laiath_kernels::gpu::laiath_gpu_sync_all(),
        )
    };
    #[cfg(test)]
    {
        use std::sync::atomic::Ordering::SeqCst;
        DRAIN_COUNT.fetch_add(1, SeqCst);
        if a == 0 {
            DRAIN_COPYQ_COUNT.fetch_add(1, SeqCst);
        }
        let f = DRAIN_FORCE_RC.load(SeqCst);
        if f != 0 {
            return f;
        }
    }
    [a, b, c].into_iter().find(|&r| r != 0).unwrap_or(0)
}

/// The trunk's just-used prefill scratch, borrowed out of `gc.chunked_scratch` for one K/V draft pass. `pf` and the
/// two hidden bf16 shadows live in their own fields (the shadows are hidden so the f32 buffers stay canonical). `Drop`
/// drains every queue FIRST, then puts pf / shadows back into the buffer, then the buffer back into `gc`: on Ok, on Err
/// and on unwind alike (state.rs:7067-7070).
pub(crate) struct FillBorrow<'a> {
    gc: &'a mut GpuSessionCache,
    buf: Option<ScratchBuffers>,
    pf: Option<Qwen4ExpPrefillScratch>,
    sbf16: Option<DeviceBuffer<u16>>,
    abf16: Option<DeviceBuffer<u16>>,
    sync_rc: i32,
    drained: bool,
}

impl<'a> FillBorrow<'a> {
    fn take(gc: &'a mut GpuSessionCache) -> Result<Self> {
        let Some(mut buf) = gc.chunked_scratch.take() else {
            bail!("kv draft pass: gc.chunked_scratch is None (no trunk prefill scratch to borrow)");
        };
        let Some(pf) = buf.qwen4exp_pf.take() else {
            gc.chunked_scratch = Some(buf);
            bail!("kv draft pass: chunked_scratch.qwen4exp_pf is None (pf scratch missing)");
        };
        let (sbf16, abf16) = (buf.scratch_bf16.take(), buf.attn_out_bf16.take());
        Ok(Self { gc, buf: Some(buf), pf: Some(pf), sbf16, abf16, sync_rc: 0, drained: false })
    }

    /// The success path's checked drain; the scratch, pf and shadows are put back (same order as `Drop`) before the
    /// rc is returned.
    fn finish(mut self) -> i32 {
        self.sync_rc = drain_all_queues();
        self.drained = true;
        self.sync_rc
    }
}

impl Drop for FillBorrow<'_> {
    fn drop(&mut self) {
        if !self.drained {
            self.sync_rc = drain_all_queues();
            if self.sync_rc != 0 {
                crate::eprint_line(&format!("[q4e_mtp] kv draft pass: drain rc={} on the error path", self.sync_rc));
            }
        }
        if let Some(mut buf) = self.buf.take() {
            buf.qwen4exp_pf = self.pf.take();
            buf.scratch_bf16 = self.sbf16.take();
            buf.attn_out_bf16 = self.abf16.take();
            self.gc.chunked_scratch = Some(buf);
        }
    }
}

/// What a call needs (C-DRAFT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpNeedE {
    /// Only the head KV / indexer rows (prefill hook): stops after the FA layer.
    KvOnly,
    /// Draft tokens (+ the final residual rows). `eos_mask` excludes `eos` from the argmax (H12).
    Draft { eos_mask: bool, eos: u32 },
}

/// Result of one call. `draft` holds ONE id per `Draft` call (the last input row's draft, C-HEAD2). `hc_slot` = the
/// ping-pong slot of `Qwen4ExpMtpKv` holding the head residual of that last row after the final COMBINE, ONE row
/// `[4 * hidden]` at index 0 (H9 / H11; read it with `Qwen4ExpMtpKv::hc_rows_ptr`), `Some` for `Draft`, `None` for
/// `KvOnly`. The row stays valid until the second later `Draft` call on the same kv.
pub struct MtpOutE {
    pub draft: Vec<u32>,
    pub hc_slot: Option<usize>,
}

/// Head-owned paged KV + indexer pool (identity block table, page = trunk page size) and the head's work scratch.
pub struct Qwen4ExpMtpKv {
    k: DeviceBuffer<u16>,
    v: DeviceBuffer<u16>,
    idx: DeviceBuffer<u16>,
    bt: DeviceBuffer<i32>,
    pub max_ctx: usize,
    pub page: usize,
    /// Blocks of the head pools (`>=` every trunk block id a head call reads, DA-44).
    pub n_blocks: usize,
    rows: Option<Qwen4ExpRowsScratch>,
    moe: Option<Qwen4ExpMoeRowsScratch>,
    /// `[8, hidden]` raw embedding rows, normed rows, fc_embedding output.
    pub(crate) e_raw: DeviceBuffer<f32>,
    e_n: DeviceBuffer<f32>,
    e_out: DeviceBuffer<f32>,
    /// `[8, 4 * hidden]` pooled-normed hidden rows.
    hn: DeviceBuffer<f32>,
    /// `[8, vocab]` LM-head logits (a Draft call writes row 0; the test oracle rows 0..m),
    /// `[8]` argmax ids, `[8]` shared-expert gate logits.
    lm: DeviceBuffer<f32>,
    tok: DeviceBuffer<i32>,
    gate_logit: DeviceBuffer<f32>,
    /// H1: residual rows of the last two `Draft` calls (grow-only, capacity in rows, never shrunk); a `Draft` call
    /// writes slot `hc_next`, then flips it.
    hc_pp: [Option<DeviceBuffer<f32>>; 2],
    hc_next: usize,
    /// H2: device tables `tab_gu[e] = head.expert_gate(e)`, `tab_dn[e] = head.expert_down(e)`, built at the first
    /// `Draft` call of this kv.
    head_tab: Option<(DeviceBuffer<u64>, DeviceBuffer<u64>)>,
    /// H3 / WP-S1q26e: pinned staging of the token ids of `Draft` calls (`M_CHUNK` i32) and their device copy; written
    /// only at the start of a chunk that ends with the blocking `tok` readback.
    pub(crate) ids_stage: HostBuffer,
    pub(crate) ids_dev: DeviceBuffer<i32>,
}

impl Qwen4ExpMtpKv {
    /// Device bytes of the KV / index pools for `max_ctx` rows (page rounding slack of 256 rows included); the
    /// work scratch (`<= ~12 MB`) is not counted.
    pub fn bytes_for(max_ctx: usize) -> u64 {
        let rows = (max_ctx + 256) as u64;
        rows * (2 * 512 * 2 + 256 * 2)
    }

    /// Device bytes of the KV / index pools for `n_blocks` blocks of `page` rows.
    pub fn bytes_for_blocks(n_blocks: usize, page: usize) -> u64 {
        (n_blocks as u64) * (page as u64) * (2 * 512 * 2 + 256 * 2)
    }

    /// Head pool block count (DA-44): the head KV is indexed by the trunk's block ids, so it needs the engine pool's
    /// block count; `ceil(max_ctx/page) + 8` covers a standalone / test cache, whose private pool holds
    /// `ceil(max_ctx/64) + 8` blocks (ids up to `ceil(max_ctx/page) + 7`) when `pool_blocks = 0`.
    pub fn head_blocks(pool_blocks: usize, max_ctx: usize, page: usize) -> usize {
        pool_blocks.max(max_ctx.div_ceil(page) + 8)
    }

    pub fn alloc(gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize, page: usize, n_blocks: usize) -> Result<Self> {
        if page == 0 || page % KPOOL != 0 {
            bail!("qwen4exp mtp kv: page {page} must be a nonzero multiple of {KPOOL}");
        }
        let kv_elems = n_blocks * page * 512;
        let idx_elems = idx_pool_elems(n_blocks, page);
        let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
        let zero = |n: usize| -> Result<DeviceBuffer<u16>> {
            let b = gpu.alloc::<u16>(n)?;
            b.copy_from_host(&vec![0u16; n])?;
            Ok(b)
        };
        let bt = gpu.alloc::<i32>(n_blocks)?;
        bt.copy_from_host(&(0..n_blocks as i32).collect::<Vec<_>>())?;
        let lm = gpu.alloc::<f32>(M_CHUNK * vocab)?;
        Ok(Self {
            k: zero(kv_elems)?,
            v: zero(kv_elems)?,
            idx: zero(idx_elems)?,
            bt,
            max_ctx,
            page,
            n_blocks,
            rows: None,
            moe: None,
            e_raw: gpu.alloc::<f32>(M_CHUNK * hidden)?,
            e_n: gpu.alloc::<f32>(M_CHUNK * hidden)?,
            e_out: gpu.alloc::<f32>(M_CHUNK * hidden)?,
            hn: gpu.alloc::<f32>(M_CHUNK * HC * hidden)?,
            lm,
            tok: gpu.alloc::<i32>(M_CHUNK)?,
            gate_logit: gpu.alloc::<f32>(M_CHUNK)?,
            hc_pp: [None, None],
            hc_next: 0,
            head_tab: None,
            ids_stage: HostBuffer::new(M_CHUNK * std::mem::size_of::<i32>())?,
            ids_dev: gpu.alloc::<i32>(M_CHUNK)?,
        })
    }

    /// The one blocking readback of a round's draft ids: `kv.tok[0..n]` (the batch call wrote slot 0, chain call `j`
    /// slot `j`). Drains the queue, so it also retires the pinned ids staging (WP-S1q26b).
    pub fn read_tok(&self, n: usize) -> Result<Vec<u32>> {
        anyhow::ensure!(n >= 1 && n <= M_CHUNK, "qwen4exp mtp: read_tok({n}) outside 1..={M_CHUNK}");
        let mut t = vec![0i32; n];
        self.tok.copy_to_host(&mut t)?;
        #[cfg(test)]
        DRAFT_READBACKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(t.iter().map(|&x| x as u32).collect())
    }

    /// Device pointer of the residual row `[4 * hidden]` a `Draft` call left in `slot` (`MtpOutE::hc_slot`).
    pub fn hc_rows_ptr(&self, slot: usize) -> *const f32 {
        self.hc_pp[slot].as_ref().expect("hc slot written by a Draft call").as_ptr()
    }

    /// Capacity of both residual slots in rows of `wide` f32 (0 = never used).
    pub fn hc_cap_rows(&self, wide: usize) -> [usize; 2] {
        [0, 1].map(|i| self.hc_pp[i].as_ref().map_or(0, |b| b.len() / wide))
    }

    /// Bytes of every buffer this kv holds except the head KV pools (`k`, `v`, `idx`): the work scratch the
    /// reserve term `Q4E_MTP_WORK_BYTES` covers, with the residual slots, expert tables and pinned staging (U9).
    pub fn work_bytes(&self) -> usize {
        let f = std::mem::size_of::<f32>();
        let mut b = self.e_raw.len() * f
            + self.e_n.len() * f
            + self.e_out.len() * f
            + self.hn.len() * f
            + self.lm.len() * f
            + self.tok.len() * std::mem::size_of::<i32>()
            + self.gate_logit.len() * f
            + self.bt.len() * std::mem::size_of::<i32>()
            + self.ids_dev.len() * std::mem::size_of::<i32>()
            + self.ids_stage.size();
        b += self.hc_pp.iter().flatten().map(|x| x.len() * f).sum::<usize>();
        if let Some((g, d)) = &self.head_tab {
            b += (g.len() + d.len()) * std::mem::size_of::<u64>();
        }
        if let Some(r) = &self.rows {
            b += rows_scratch_bytes(r);
        }
        if let Some(m) = &self.moe {
            b += moe_rows_scratch_bytes(m);
        }
        b
    }

    /// Allocate on first use; re-allocate when `max_ctx` or `page` differ or `n_blocks` grows. Returns `true` on
    /// an (re-)allocation: the head rows of earlier requests are gone.
    pub fn ensure(
        slot: &mut Option<Self>, gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize, page: usize, n_blocks: usize,
    ) -> Result<bool> {
        if slot.as_ref().is_some_and(|s| s.max_ctx == max_ctx && s.page == page && s.n_blocks >= n_blocks) {
            return Ok(false);
        }
        *slot = Some(Self::alloc(gpu, weights, max_ctx, page, n_blocks)?);
        Ok(true)
    }

    /// Block table the head's FA / indexer calls read: the trunk's first FA-rank device table on a paged cache
    /// (every id of its host table covering `rows` positions must be `< n_blocks`, else Err), else the identity
    /// table of this kv (standalone).
    fn bt_for(&self, gc: &GpuSessionCache, pos0: usize, rows: usize) -> Result<*const i32> {
        let (Some(dev), Some(host)) = (gc.fa_block_tables_dev.as_ref(), gc.fa_block_tables.as_ref()) else {
            return Ok(self.bt.as_ptr());
        };
        let fa = gc.first_fa_rank();
        let table = host.get(fa).ok_or_else(|| anyhow::anyhow!("qwen4exp mtp: no host block table for fa rank {fa}"))?;
        let (b0, b1) = (pos0 / self.page, (pos0 + rows).div_ceil(self.page));
        let ids = table
            .get(b0..b1)
            .ok_or_else(|| anyhow::anyhow!("qwen4exp mtp: host block table holds {} ids, rows need blocks {b0}..{b1}", table.len()))?;
        if let Some(bad) = ids.iter().find(|&&id| id < 0 || id as usize >= self.n_blocks) {
            bail!("qwen4exp mtp: trunk block id {bad} outside the head pool (n_blocks {})", self.n_blocks);
        }
        let d = dev.get(fa).ok_or_else(|| anyhow::anyhow!("qwen4exp mtp: no device block table for fa rank {fa}"))?;
        Ok(d.as_ptr())
    }
}

/// `FaWeights` view of the head FA layer (BF16 q/k/v/o, +1 norms already applied by the loader). Non-owning.
fn head_fa_weights(head: &Qwen4ExpMtpHead) -> FaWeights {
    FaWeights {
        attn_q: head.fa.q.borrow_raw(),
        attn_q_dtype: DTYPE_BF16,
        attn_k: head.fa.k.borrow_raw(),
        attn_k_dtype: DTYPE_BF16,
        attn_v: head.fa.v.borrow_raw(),
        attn_v_dtype: DTYPE_BF16,
        attn_output: head.fa.o.borrow_raw(),
        attn_output_dtype: DTYPE_BF16,
        attn_q_norm: head.fa.q_norm.borrow_raw(),
        attn_k_norm: head.fa.k_norm.borrow_raw(),
        attn_q_soa: None,
        attn_k_soa: None,
        attn_v_soa: None,
        attn_output_soa: None,
        _soa_arenas: Vec::new(),
        attn_q_kq_soa: None,
        attn_k_kq_soa: None,
        attn_v_kq_soa: None,
        attn_output_kq_soa: None,
        _kq_soa_arenas: Vec::new(),
        attn_gate: None,
        attn_gate_dtype: 0,
        attn_gate_soa: None,
        attn_gate_kq_soa: None,
    }
}

/// Head MoE over `m` (1..=8) rows (H8, KD1 option b): router `proj_rows(BF16)` + device `laiath_top_k_softmax`
/// (H2: no readback, no host route) and two `raw_moe_resolve_expert_ptrs` calls into the packed pointer array, KD1
/// gate/up (dtype 42, chunks `{p, t, p, 1}`) and Q2_0 down on the head's resident experts, per-row combine, and
/// the BF16 shared expert scaled by `sigmoid(shexp_g . x)`. `out` is overwritten. The routing weights may differ
/// from the host `route_top_k` in the last ulp: that changes drafts only, never the verified output.
///
/// # Safety
/// `x` / `out` device `[m, hidden]` f32.
unsafe fn head_moe_rows(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    x: *const f32,
    out: *mut f32,
    m: usize,
    s: &mut Qwen4ExpMoeRowsScratch,
    gate_logit: &DeviceBuffer<f32>,
    tab: &(DeviceBuffer<u64>, DeviceBuffer<u64>),
    gpu: &GpuDevice,
) -> Result<()> {
    let (ne, k, hid, ffn) = (head.n_experts, weights.n_experts_used, weights.hidden_size, head_ffn(weights)?);
    if m == 0 || m > M_CHUNK || m > s.m_cap || s.n_experts != ne || s.k != k || s.hidden != hid || s.ffn != ffn {
        bail!("qwen4exp mtp head moe: scratch / m={m} does not match (experts {ne}, k {k}, hidden {hid})");
    }
    let (mk, m_i, k_i, h_i, f_i) = ((m * k) as i32, m as i32, k as i32, hid as i32, ffn as i32);
    // Router + shared-expert gate logit (BF16, KD2 m-row matvec).
    unsafe {
        proj_rows(gpu, DTYPE_BF16, head.router.as_ptr(), &None, &None, x, s.logits.as_mut_ptr(), m_i, ne as i32, h_i)?;
        proj_rows(gpu, DTYPE_BF16, head.shexp_g.as_ptr(), &None, &None, x, gate_logit.as_mut_ptr(), m_i, 1, h_i)?;
    }
    // H2: top-k + softmax on the device (the trunk table-arm call form), per row of the `[m, ne]` logits.
    for r in 0..m {
        check_rc("head top_k_softmax", unsafe {
            ew::laiath_top_k_softmax(
                s.logits.as_ptr().add(r * ne), s.topk_idx.as_mut_ptr().add(r * k), s.topk_w.as_mut_ptr().add(r * k),
                ne as i32, k_i)
        })?;
    }
    // Packed `[gate ptrs | up ptrs | down ptrs]` (8 * mk bytes each): gate/up from one table with two plane
    // offsets, down from the down table; `n_total = cap_total = mk`, no hit counters.
    let pk = s.packed.as_mut_ptr();
    check_rc("head resolve gate/up", laiath_kernels::gpu::raw_moe_resolve_expert_ptrs(
        tab.0.as_ptr(), s.topk_idx.as_ptr(), m * k, &[0, Q4E_EXPERT_UP_OFFSET as u64], pk as *mut u64, m * k,
        std::ptr::null_mut()))?;
    check_rc("head resolve down", laiath_kernels::gpu::raw_moe_resolve_expert_ptrs(
        tab.1.as_ptr(), s.topk_idx.as_ptr(), m * k, &[0], unsafe { pk.add(16 * m * k) } as *mut u64, m * k,
        std::ptr::null_mut()))?;
    let (gate_d, up_d, down_d, w_d) = unsafe {
        (
            pk as *const *const u8,
            pk.add(8 * m * k) as *const *const u8,
            pk.add(16 * m * k) as *const *const u8,
            s.topk_w.as_ptr(),
        )
    };
    check_rc("head gate_up_swiglu", unsafe {
        k2::laiath_esimd_moe_gate_up_swiglu_iq_grouped(
            Q2_0_DTYPE, gate_d, up_d, s.chunks.as_ptr(), mk, x, s.gu.as_mut_ptr(), f_i, h_i)
    })?;
    check_rc("head down q2_0", unsafe {
        k1::laiath_esimd_dequant_matvec_q2_0_scattered_m(down_d, s.gu.as_ptr(), s.down.as_mut_ptr(), h_i, f_i, mk, 1)
    })?;
    for r in 0..m {
        check_rc("head combine", unsafe {
            ew::laiath_weighted_sum_rows(
                out.add(r * hid), s.down.as_ptr().add(r * k * hid), w_d.add(r * k), k_i, h_i)
        })?;
    }
    // Shared expert (BF16) with the sigmoid gate, added into `out`.
    unsafe {
        proj_rows(gpu, DTYPE_BF16, head.shexp_gate.as_ptr(), &None, &None, x, s.sh_g.as_mut_ptr(), m_i, f_i, h_i)?;
        proj_rows(gpu, DTYPE_BF16, head.shexp_up.as_ptr(), &None, &None, x, s.sh_u.as_mut_ptr(), m_i, f_i, h_i)?;
        check_rc("head shexp swiglu", elementwise::laiath_esimd_swiglu(
            s.sh_g.as_ptr(), s.sh_u.as_ptr(), s.sh_g.as_mut_ptr(), m_i * f_i))?;
        proj_rows(gpu, DTYPE_BF16, head.shexp_down.as_ptr(), &None, &None, s.sh_g.as_ptr(), s.sh_o.as_mut_ptr(), m_i, h_i, f_i)?;
        check_rc("head shexp gate", elementwise::laiath_sigmoid(gate_logit.as_ptr(), s.sh_s.as_mut_ptr(), m_i))?;
        check_rc("head shexp scaled_add", elementwise::laiath_scaled_add_ptr_m(
            out, s.sh_o.as_ptr(), s.sh_s.as_ptr(), m_i, h_i))?;
    }
    Ok(())
}

/// WP-S1q19d: the head K/V / indexer rows of one whole prefill call by ONE batched K/V-only draft pass, on the
/// trunk's just-used prefill scratch (`gc.chunked_scratch`): per tile, head embed + fc + hyper-connection read +
/// K/V / index-key writes through [`fa_indexer_prefill_on`] with `out = false` (no attention output, FFN or LM head).
/// Row r of the call pairs `ids[r]` with `h_prev` (r = 0) or `rows[r - 1]`; `rows` is the call's trunk residual rows
/// `[n, 4 * hidden]` (device), `h_prev` the residual row before the call. The only fill route: no knob, no fallback;
/// every broken invariant is an `Err` before the first launch, and a device fault found by the closing drain is an
/// `Err` too. Allocates nothing (DA-66).
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_draft_pass(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &mut Qwen4ExpMtpKv,
    gc: &mut GpuSessionCache,
    ids: &[u32],
    h_prev: *const f32,
    rows: *const f32,
    call_start: usize,
    max_ctx_trunk: usize,
    gpu: &GpuDevice,
) -> Result<()> {
    let n = ids.len();
    anyhow::ensure!(n >= 1, "kv draft pass: n == 0 (empty call)");
    anyhow::ensure!(
        kv.max_ctx == max_ctx_trunk,
        "kv draft pass: kv.max_ctx {} != trunk max_ctx {max_ctx_trunk}", kv.max_ctx
    );
    anyhow::ensure!(
        call_start + n <= kv.max_ctx,
        "kv draft pass: rows {call_start}..{} exceed max_ctx {}", call_start + n, kv.max_ctx
    );
    anyhow::ensure!(gc.page_size == kv.page, "kv draft pass: gc.page_size {} != head kv page {}", gc.page_size, kv.page);
    let tiles = fill_tiles(n, fill_tile_rows());
    let max_tile = tiles.iter().copied().max().unwrap_or(0);
    // G4: the head target reads the trunk's block table, which must cover the call's rows.
    gc.ensure_paged_block_capacity_self(call_start + n - 1)?;
    let bt = kv.bt_for(gc, call_start, n)?;
    let mut fb = FillBorrow::take(gc)?;
    let run = kv_fill_tiles(weights, head, kv, &mut fb, ids, h_prev, rows, call_start, &tiles, max_tile, bt, gpu);
    let rc = fb.finish();
    match run {
        Err(e) if rc != 0 => Err(e.context(format!("kv draft pass: drain rc={rc} on the error path"))),
        Err(e) => Err(e),
        Ok(()) => {
            anyhow::ensure!(rc == 0, "kv draft pass: drain rc={rc}");
            Ok(())
        }
    }
}

/// The body of [`kv_draft_pass`] on the borrowed scratch: invariants (G2, G3), then the tiles.
#[allow(clippy::too_many_arguments)]
fn kv_fill_tiles(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &Qwen4ExpMtpKv,
    fb: &mut FillBorrow<'_>,
    ids: &[u32],
    h_prev: *const f32,
    rows: *const f32,
    call_start: usize,
    tiles: &[usize],
    max_tile: usize,
    bt: *const i32,
    gpu: &GpuDevice,
) -> Result<()> {
    let n = ids.len();
    let (hidden, wide) = (weights.hidden_size, HC * weights.hidden_size);
    let eps = weights.config.rms_eps;
    let kv_row = weights.n_kv_heads * weights.head_dim;
    let q_row = weights.n_heads * weights.head_dim;
    let buf = fb.buf.as_mut().expect("borrowed scratch");
    let s = fb.pf.as_ref().expect("borrowed pf");
    // G2: the rows the borrowed scratch really holds (f32 widths: the pass hides `scratch_bf16`).
    #[allow(unused_mut)]
    let mut cap = [
        s.m_cap,
        buf.positions.len() / 3,
        buf.fa_k.len() / kv_row,
        buf.fa_v.len() / kv_row,
        buf.scratch.len() / hidden,
        buf.fa_q_gate.len() / (2 * q_row),
        buf.fa_q.len() / q_row,
        buf.fa_gate.len() / q_row,
    ]
    .into_iter()
    .min()
    .unwrap_or(0);
    // G3: the attn base and its m-row `pf` scratch must already hold the pass (it never allocates).
    let need_sub_rows = idx_prefill_rows(kv.max_ctx, idx_scratch_budget_bytes()).min(max_tile);
    let base = buf.qwen4exp_attn.as_ref();
    let base_ok = base.is_some_and(|b| b.max_ctx >= kv.max_ctx);
    let apf = base.and_then(|b| b.pf.as_ref());
    #[allow(unused_mut)]
    let mut pf_m_cap = apf.map(|p| p.m_cap);
    let pf_sub_rows = apf.map_or(0, |p| p.sub_rows);
    #[cfg(test)]
    {
        use std::sync::atomic::Ordering::SeqCst;
        let l = KV_FILL_CAP_LIMIT.load(SeqCst);
        if l > 0 {
            cap = cap.min(l);
        }
        let l = KV_FILL_PF_M_CAP_LIMIT.load(SeqCst);
        if l > 0 {
            pf_m_cap = pf_m_cap.map(|m| m.min(l));
        }
    }
    if let FillGuard::Invariant(msg) = fill_guard(n, max_tile, cap, base_ok, pf_m_cap, pf_sub_rows, need_sub_rows) {
        bail!("{msg}");
    }

    let fa_w = head_fa_weights(head);
    let target = Q4eFaTarget {
        weights,
        layer_idx: weights.n_layers,
        fa: &fa_w,
        iq_w: &head.idx_q,
        ik_w: &head.idx_k,
        iq_norm: &head.idx_q_norm,
        ik_norm: &head.idx_k_norm,
        bt,
        k_mut: kv.k.as_mut_ptr(),
        v_mut: kv.v.as_mut_ptr(),
        k_ro: kv.k.as_ptr(),
        v_ro: kv.v.as_ptr(),
        pool_rows: (kv.k.len().min(kv.v.len()) / 512) as i32,
        idx_mut: kv.idx.as_mut_ptr(),
        idx_ro: kv.idx.as_ptr(),
    };
    let w16 = |v: &laiath_kernels::gpu::DeviceView<u8>| v.as_ptr() as *const u16;
    let grain = crate::model::utils::IQ_GEMM_GRAIN;
    let mut t0 = 0usize;
    for (ti, &nt) in tiles.iter().enumerate() {
        let (nt_i, hid_i) = (nt as i32, hidden as i32);
        // Head input branch (H5) on the trunk pf buffers: e_raw = block_out, e_n = mixed, e_out = val, pooled hn = xn.
        // WP-S1q26e: device gather into block_out; the ids go by a blocking 4 B/row copy into the trunk scratch's
        // `ids_dev` (this call's own upload; the trunk call has returned and `kv_draft_pass` ends in `fb.finish()`).
        let mut staged = false;
        super::qwen4exp_verify::embed_gather_rows(
            weights, &ids[t0..t0 + nt], &s.ids_dev, None, &mut staged, s.block_out.as_mut_ptr())?;
        unsafe {
            check_rc("kvpass rms e", ew::laiath_esimd_rms_norm_mt(
                s.block_out.as_ptr(), head.pre_norm_e.as_ptr(), s.mixed.as_mut_ptr(), nt_i, hid_i, HEAD_EPS))?;
            check_rc("kvpass fc_e", crate::model::utils::quant_matvec_batched_gq(
                DTYPE_BF16, head.fc_e.as_ptr(), &None, s.mixed.as_ptr(), s.val.as_mut_ptr(), nt_i, hid_i, hid_i, grain))?;
            // Pooled RMS of the paired rows: pair of call row r is `h_prev` (r = 0) or `rows[r - 1]`.
            let first = if t0 == 0 { h_prev } else { rows.add((t0 - 1) * wide) };
            check_rc("kvpass rms h0", ew::laiath_esimd_rms_norm_mt(
                first, head.pre_norm_h.as_ptr(), s.xn.as_mut_ptr(), 1, wide as i32, HEAD_EPS))?;
            if nt > 1 {
                check_rc("kvpass rms h", ew::laiath_esimd_rms_norm_mt(
                    rows.add(t0 * wide), head.pre_norm_h.as_ptr(), s.xn.as_mut_ptr().add(wide), nt_i - 1, wide as i32,
                    HEAD_EPS))?;
            }
            check_rc("kvpass fc_h", crate::model::utils::quant_matvec_batched_gq(
                DTYPE_BF16, head.fc_h.as_ptr(), &None, s.xn.as_ptr(), s.res.as_mut_ptr(), (HC * nt) as i32, hid_i, hid_i,
                grain))?;
            check_rc("kvpass e bcast", laiath_kernels::qwen4moe_mtp_rows::laiath_qwen4moe_rows_bcast_f32(
                s.gate.as_mut_ptr(), s.val.as_ptr(), (HC * nt) as i32, HC as i32, hid_i))?;
            check_rc("kvpass e add", elementwise::laiath_add(
                s.res.as_ptr(), s.gate.as_ptr(), s.res.as_mut_ptr(), (nt * wide) as i32))?;
            // Attention hyper-connection read -> `buf.scratch` (the FA input), as the trunk does.
            hc_a(
                s, k5::HC_MODE_NORM_ONLY, std::ptr::null(), 0, head.attn_hc.norm.as_ptr(),
                head.attn_hc.inject.as_ref().map_or(std::ptr::null(), |v| v.as_ptr() as *const u16), true, true, eps, 0, nt)?;
            hc_bcde(s, w16(&head.attn_hc.down), w16(&head.attn_hc.up), buf.scratch.as_mut_ptr(), 0, nt)?;
        }
        let flat: Vec<i32> = ((call_start + t0) as i32..(call_start + t0 + nt) as i32).collect();
        buf.positions.copy_from_host(&[flat.clone(), flat.clone(), flat].concat())?;
        let _ = ti;
        fa_indexer_prefill_on(&target, call_start + t0, nt, kv.max_ctx, buf, gpu, &*fb.gc, false)?;
        #[cfg(test)]
        match KV_FILL_FAULT.load(std::sync::atomic::Ordering::SeqCst) {
            1 if ti == 0 => bail!("kv draft pass: test fault after the first tile"),
            2 if ti == 0 => panic!("kv draft pass: test panic after the first FA call"),
            _ => {}
        }
        t0 += nt;
    }
    Ok(())
}

/// Test-only oracle of [`kv_draft_pass`]: the pre-S1q19d slice loop for ONE call, verbatim. Row 0 of the call pairs
/// `h_prev`, row r pairs `rows[r - 1]`; `mtp_forward_qwen4exp(.., MtpNeedE::KvOnly, ..)` per <= 64 rows. `call_start`
/// and `h_prev` come from the caller (never derived here, RT-289).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_rowwise_oracle(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &mut Qwen4ExpMtpKv,
    gc: &mut GpuSessionCache,
    ids: &[u32],
    rows: *const f32,
    h_prev: *const f32,
    call_start: usize,
    gpu: &GpuDevice,
) -> Result<()> {
    const SLICE: usize = 64;
    let wide = HC * weights.hidden_size;
    let n = ids.len();
    let hbuf = gpu.alloc::<f32>(SLICE * wide)?;
    let mut s0 = 0usize;
    while s0 < n {
        let ns = (n - s0).min(SLICE);
        let first_src = if s0 == 0 { h_prev } else { unsafe { rows.add((s0 - 1) * wide) } };
        d2d_q("oracle pair row 0", hbuf.as_mut_ptr(), first_src, wide)?;
        if ns > 1 {
            d2d_q("oracle pair rows", unsafe { hbuf.as_mut_ptr().add(wide) }, unsafe { rows.add(s0 * wide) }, (ns - 1) * wide)?;
        }
        mtp_forward_qwen4exp(weights, head, kv, gc, &ids[s0..s0 + ns], hbuf.as_ptr(), call_start + s0, MtpNeedE::KvOnly, gpu)?;
        s0 += ns;
    }
    check_rc("oracle sync", unsafe { laiath_kernels::gpu::laiath_gpu_sync() })
}

/// MTP draft forward (C-DRAFT) over `ids.len()` rows of any size; row i pairs token `ids[i]` (position
/// `pos0 + i`) with the trunk residual row `h_rows[i]` (device `[n, 4 * hidden]` f32, H9 pairing is the caller's).
/// `gc` supplies the trunk scratch (`gc.scratch`, taken and restored as decode does) and the page size, which
/// must equal `kv.page`. Every C-ROWS call is issued in chunks of <= 8 rows.
#[allow(clippy::too_many_arguments)]
pub fn mtp_forward_qwen4exp(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &mut Qwen4ExpMtpKv,
    gc: &mut GpuSessionCache,
    ids: &[u32],
    h_rows: *const f32,
    pos0: usize,
    need: MtpNeedE,
    gpu: &GpuDevice,
) -> Result<MtpOutE> {
    let mut out = mtp_forward_dev(weights, head, kv, gc, DraftIn::Host(ids), h_rows, pos0, need, 0, gpu)?;
    // One blocking readback of the call's argmax slot (it also retires the pinned ids staging); the oracle rows
    // path of the tests returns its drafts per chunk already.
    if matches!(need, MtpNeedE::Draft { .. }) && out.draft.is_empty() {
        out.draft = kv.read_tok(1)?;
    }
    Ok(out)
}

/// Input token source of a [`mtp_forward_dev`] call.
#[derive(Clone, Copy)]
pub enum DraftIn<'a> {
    /// Host ids: gathered on the device through the ids staging.
    Host(&'a [u32]),
    /// One row, whose token is the device id slot `kv.tok[slot]` an earlier call of the same round wrote (C-GATHER:
    /// the KG1 kernel reads the slot, no upload, no host hop). `Draft` only.
    Slot(usize),
}

/// [`mtp_forward_qwen4exp`] without the draft readback (WP-S1q26b): a `Draft` call writes the argmax of its last input
/// row into the device id slot `kv.tok[out_slot]` and returns `MtpOutE::draft` empty (outside the test oracle rows
/// mode). The caller reads the slots of a whole round with one [`Qwen4ExpMtpKv::read_tok`] after its last call.
#[allow(clippy::too_many_arguments)]
pub fn mtp_forward_dev(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &mut Qwen4ExpMtpKv,
    gc: &mut GpuSessionCache,
    input: DraftIn<'_>,
    h_rows: *const f32,
    pos0: usize,
    need: MtpNeedE,
    out_slot: usize,
    gpu: &GpuDevice,
) -> Result<MtpOutE> {
    let n = match input {
        DraftIn::Host(ids) => ids.len(),
        DraftIn::Slot(s) => {
            if !matches!(need, MtpNeedE::Draft { .. }) || s >= M_CHUNK {
                bail!("qwen4exp mtp: device id slot {s} input needs a Draft call and slot < {M_CHUNK}");
            }
            1
        }
    };
    if out_slot >= M_CHUNK {
        bail!("qwen4exp mtp: argmax slot {out_slot} >= {M_CHUNK}");
    }
    if n == 0 {
        bail!("qwen4exp mtp: empty rows");
    }
    if pos0 + n > kv.max_ctx {
        bail!("qwen4exp mtp: rows {pos0}..{} exceed max_ctx {}", pos0 + n, kv.max_ctx);
    }
    if gc.page_size != kv.page {
        bail!("qwen4exp mtp: gc.page_size {} != head kv page {}", gc.page_size, kv.page);
    }
    // The head reads the trunk's block table: the trunk must own the blocks of these rows (a draft row can sit a
    // few positions past the last verify), and every id must fit the head pool.
    gc.ensure_paged_block_capacity_self(pos0 + n - 1)?;
    let bt = kv.bt_for(gc, pos0, n)?;
    let hidden = weights.hidden_size;
    Qwen4ExpRowsScratch::ensure(&mut kv.rows, gpu, hidden, M_CHUNK)?;
    Qwen4ExpMoeRowsScratch::ensure(
        &mut kv.moe, gpu, head.n_experts, weights.n_experts_used, head_ffn(weights)?, hidden, M_CHUNK,
    )?;
    let mut buf = match gc.scratch.take() {
        Some(b) => b,
        None => ScratchBuffers::alloc_soa(gpu, 1, 1, weights)?,
    };
    let hc_slot = match need {
        MtpNeedE::Draft { .. } => match prepare_draft(weights, head, kv, n, gpu) {
            Ok(s) => Some(s),
            Err(e) => {
                gc.scratch = Some(buf);
                return Err(e);
            }
        },
        MtpNeedE::KvOnly => None,
    };
    let rows = kv.rows.take().expect("rows scratch ensured");
    let mut moe = kv.moe.take().expect("moe scratch ensured");
    let mut staged = false;
    let r = run_chunks(
        weights, head, kv, gc, &mut buf, &rows, &mut moe, input, n, h_rows, pos0, need, out_slot, hc_slot, gpu, &mut staged, bt,
    );
    // RT-108: a call that issued a staging copy and then failed before its final readback drains the queue, so a
    // later `HostBuffer` drop (`ensure` re-creating the kv) never frees pinned memory a DMA still reads.
    // A `Draft` call through `mtp_forward_dev` leaves its stage to the caller's round readback; the caller drains
    // on its own error (`Q4eSpec::do_drafts`).
    if r.is_err() && staged {
        let _ = unsafe { laiath_kernels::gpu::laiath_gpu_sync() };
    }
    kv.rows = Some(rows);
    kv.moe = Some(moe);
    gc.scratch = Some(buf);
    Ok(MtpOutE { draft: r?, hc_slot })
}

/// First-use state of a `Draft` call: the head expert tables (once per kv), the residual slot this call writes
/// (allocated at `max(n, FEED_ROWS_MAX)` rows when absent, regrown only when `n` exceeds its capacity), then flips
/// `hc_next`. Returns the slot.
fn prepare_draft(
    weights: &ModelWeights, head: &Qwen4ExpMtpHead, kv: &mut Qwen4ExpMtpKv, n: usize, gpu: &GpuDevice,
) -> Result<usize> {
    if kv.head_tab.is_none() {
        let gu: Vec<u64> = (0..head.n_experts).map(|e| head.expert_gate(e) as u64).collect();
        let dn: Vec<u64> = (0..head.n_experts).map(|e| head.expert_down(e) as u64).collect();
        let (tg, td) = (gpu.alloc::<u64>(gu.len())?, gpu.alloc::<u64>(dn.len())?);
        tg.copy_from_host(&gu)?;
        td.copy_from_host(&dn)?;
        kv.head_tab = Some((tg, td));
    }
    let wide = HC * weights.hidden_size;
    let slot = kv.hc_next;
    if kv.hc_pp[slot].as_ref().map_or(true, |b| b.len() < n * wide) {
        kv.hc_pp[slot] = Some(gpu.alloc::<f32>(n.max(FEED_ROWS_MAX) * wide)?);
        #[cfg(test)]
        DRAFT_HC_GROWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    kv.hc_next = 1 - slot;
    Ok(slot)
}

#[allow(clippy::too_many_arguments)]
fn run_chunks(
    weights: &ModelWeights,
    head: &Qwen4ExpMtpHead,
    kv: &Qwen4ExpMtpKv,
    gc: &GpuSessionCache,
    buf: &mut ScratchBuffers,
    rows: &Qwen4ExpRowsScratch,
    moe: &mut Qwen4ExpMoeRowsScratch,
    input: DraftIn<'_>,
    n: usize,
    h_rows: *const f32,
    pos0: usize,
    need: MtpNeedE,
    out_slot: usize,
    hc_slot: Option<usize>,
    gpu: &GpuDevice,
    staged: &mut bool,
    bt: *const i32,
) -> Result<Vec<u32>> {
    // The slot's device base (H1); `rows.res -> slot` is queue-ordered (`d2d_q`).
    let hc_out: Option<*mut f32> = hc_slot.map(|s| kv.hc_pp[s].as_ref().expect("slot prepared").as_mut_ptr());
    let (hidden, vocab) = (weights.hidden_size, weights.vocab_size);
    let wide = HC * hidden;
    let eps = weights.config.rms_eps;
    let fa_w = head_fa_weights(head);
    let target = Q4eFaTarget {
        weights,
        layer_idx: weights.n_layers,
        fa: &fa_w,
        iq_w: &head.idx_q,
        ik_w: &head.idx_k,
        iq_norm: &head.idx_q_norm,
        ik_norm: &head.idx_k_norm,
        bt,
        k_mut: kv.k.as_mut_ptr(),
        v_mut: kv.v.as_mut_ptr(),
        k_ro: kv.k.as_ptr(),
        v_ro: kv.v.as_ptr(),
        pool_rows: (kv.k.len().min(kv.v.len()) / 512) as i32,
        idx_mut: kv.idx.as_mut_ptr(),
        idx_ro: kv.idx.as_ptr(),
    };
    let w16 = |v: &laiath_kernels::gpu::DeviceView<u8>| v.as_ptr() as *const u16;
    let inj = |hc: &crate::model::arch::qwen4exp_mtp::Q4eHcW| -> *const u16 {
        hc.inject.as_ref().map_or(std::ptr::null(), |v| v.as_ptr() as *const u16)
    };
    let mut draft: Vec<u32> = Vec::with_capacity(n);
    let mut c0 = 0usize;
    while c0 < n {
        let m = (n - c0).min(M_CHUNK);
        let m_i = m as i32;
        let hrow = unsafe { h_rows.add(c0 * wide) };

        // ---- (1) input branches (H5) ----
        // WP-S1q26e: device gather into e_raw.
        let last_chunk = c0 + m == n;
        match input {
            DraftIn::Slot(s) => {
                // C-GATHER from the device token slot an earlier call of this round wrote (in-order queue): no host id.
                check_rc("embed gather slot", unsafe {
                    laiath_kernels::dequant_q4_0::laiath_dequant_gather_rows_iq4_xs(
                        weights.token_embd.as_ptr(), kv.tok.as_ptr().add(s), 1, kv.e_raw.as_mut_ptr(), hidden as i32, vocab as i32)
                })?;
            }
            DraftIn::Host(ids) if matches!(need, MtpNeedE::Draft { .. }) && last_chunk => {
                // H3: pinned ids staging + queue-ordered upload; the host write is the start of the last chunk. The
                // staging is retired by the round's one `kv.tok` readback (WP-S1q26b), and no earlier chunk of this
                // call used it (DA-38).
                super::qwen4exp_verify::embed_gather_rows(
                    weights, &ids[c0..c0 + m], &kv.ids_dev, Some(&kv.ids_stage), staged, kv.e_raw.as_mut_ptr())?;
            }
            DraftIn::Host(ids) => {
                // KvOnly / earlier chunks: blocking 4 B/row copy into `ids_dev` (in-order queue, as the e_raw copy it replaces).
                let mut unused = false;
                super::qwen4exp_verify::embed_gather_rows(
                    weights, &ids[c0..c0 + m], &kv.ids_dev, None, &mut unused, kv.e_raw.as_mut_ptr())?;
            }
        }
        unsafe {
            check_rc("rms e", ew::laiath_esimd_rms_norm_mt(
                kv.e_raw.as_ptr(), head.pre_norm_e.as_ptr(), kv.e_n.as_mut_ptr(), m_i, hidden as i32, HEAD_EPS))?;
            proj_rows(
                gpu, DTYPE_BF16, head.fc_e.as_ptr(), &None, &None, kv.e_n.as_ptr(), kv.e_out.as_mut_ptr(),
                m_i, hidden as i32, hidden as i32)?;
            // pooled RMS over the full 4 * hidden hidden row (one statistic per row).
            check_rc("rms h", ew::laiath_esimd_rms_norm_mt(
                hrow, head.pre_norm_h.as_ptr(), kv.hn.as_mut_ptr(), m_i, wide as i32, HEAD_EPS))?;
            // fc_hidden per stream: 4m stream rows in groups of <= 8 (the row layout equals the residual layout).
            let mut g = 0usize;
            while g < HC * m {
                let cnt = (HC * m - g).min(M_CHUNK);
                proj_rows(
                    gpu, DTYPE_BF16, head.fc_h.as_ptr(), &None, &None, kv.hn.as_ptr().add(g * hidden),
                    rows.res.as_mut_ptr().add(g * hidden), cnt as i32, hidden as i32, hidden as i32)?;
                g += cnt;
            }
            for r in 0..m {
                for st in 0..HC {
                    let dst = rows.res.as_mut_ptr().add((r * HC + st) * hidden);
                    check_rc("broadcast add", elementwise::laiath_add(dst, kv.e_out.as_ptr().add(r * hidden), dst, hidden as i32))?;
                }
            }

            // ---- (2) attention hc read + the FA layer on the head KV ----
            hc_a_rows(rows, k5::HC_MODE_NORM_ONLY, std::ptr::null(), 0, head.attn_hc.norm.as_ptr(), inj(&head.attn_hc), true, true, m, eps, 0)?;
            hc_bcde_rows(rows, w16(&head.attn_hc.down), w16(&head.attn_hc.up), rows.mixed.as_mut_ptr(), m, 0)?;
        }
        #[cfg(test)]
        if HEAD_FA_ROWWISE.load(std::sync::atomic::Ordering::SeqCst) {
            super::qwen4exp_attn::fa_indexer_rows_rowwise(
                &target, pos0 + c0, m, rows.mixed.as_ptr(), rows.block_out.as_mut_ptr(), kv.max_ctx, buf, gpu, gc,
                &mut |_, _, _| Ok(()),
            )?;
        } else {
            fa_indexer_rows(&target, pos0 + c0, m, rows.mixed.as_ptr(), rows.block_out.as_mut_ptr(), kv.max_ctx, buf, gpu, gc)?;
        }
        #[cfg(not(test))]
        fa_indexer_rows(
            &target, pos0 + c0, m, rows.mixed.as_ptr(), rows.block_out.as_mut_ptr(), kv.max_ctx, buf, gpu, gc,
        )?;
        let MtpNeedE::Draft { eos_mask, eos } = need else {
            c0 += m;
            continue;
        };
        #[cfg(test)]
        let all_rows = DRAFT_ALL_ROWS_TAIL.load(std::sync::atomic::Ordering::SeqCst);
        #[cfg(not(test))]
        let all_rows = false;
        if !last_chunk && !all_rows {
            // Only the call's last input row drafts (C-HEAD2): earlier chunks stop after the FA layer.
            c0 += m;
            continue;
        }

        // ---- (3) ffn hc read -> head MoE -> final mixer -> LM head, on row `row0` only (tm = 1) ----
        // The test oracle runs all m rows of the chunk (tm = m, row0 = 0); production runs row m-1 only (tm = 1).
        let (tm, row0) = if all_rows { (m, 0) } else { (1, m - 1) };
        let tm_i = tm as i32;
        // The all-rows readback below reads `kv.tok[0..tm]`.
        anyhow::ensure!(!all_rows || out_slot == 0, "qwen4exp mtp: oracle all-rows mode needs out_slot 0");
        unsafe {
            let blk = rows.block_out.as_ptr().add(row0 * hidden);
            hc_a_rows(rows, k5::HC_MODE_COMBINE, blk, 1, head.ffn_hc.norm.as_ptr(), inj(&head.ffn_hc), true, true, tm, eps, row0)?;
            hc_bcde_rows(rows, w16(&head.ffn_hc.down), w16(&head.ffn_hc.up), rows.mixed.as_mut_ptr(), tm, row0)?;
            let tab = kv.head_tab.as_ref().expect("head tables built by prepare_draft");
            head_moe_rows(weights, head, rows.mixed.as_ptr(), rows.block_out.as_mut_ptr(), tm, moe, &kv.gate_logit, tab, gpu)?;
            hc_a_rows(rows, k5::HC_MODE_COMBINE, rows.block_out.as_ptr(), 0, head.mix_hc.norm.as_ptr(), std::ptr::null(), true, false, tm, eps, row0)?;
            if let Some(out) = hc_out {
                let dst = if all_rows { out.add(c0 * wide) } else { out };
                d2d_q("hc_out rows", dst, rows.res.as_ptr().add(row0 * wide), tm * wide)?;
            }
            hc_bcde_rows(rows, w16(&head.mix_hc.down), w16(&head.mix_hc.up), rows.mixed.as_mut_ptr(), tm, row0)?;
            proj_rows(
                gpu, DTYPE_IQ4_XS, weights.output.as_ptr(), &None, &None, rows.mixed.as_ptr(), kv.lm.as_mut_ptr(),
                tm_i, vocab as i32, hidden as i32)?;
            // The argmax stays on the device in slot `out_slot..out_slot + tm` (RD4); the round's one readback is the caller's.
            anyhow::ensure!(out_slot + tm <= M_CHUNK, "qwen4exp mtp: argmax slots {out_slot}..{} exceed {M_CHUNK}", out_slot + tm);
            check_rc("argmax", elementwise::laiath_argmax_f32_m(
                kv.lm.as_ptr(), vocab as i32, eos as i32, eos_mask as i32, kv.tok.as_mut_ptr().add(out_slot), tm_i))?;
        }
        if all_rows {
            // Test oracle rows mode: every chunk reuses the slots, so it reads each chunk's rows here.
            draft.extend(kv.read_tok(tm)?);
        }
        c0 += m;
    }
    Ok(draft)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::Session;
    use crate::model::arch::qwen4exp_mtp::Qwen4ExpMtpHead;
    use crate::model::gguf::GgufFile;
    use crate::model::mtp_qwen4exp_check::{Role, Q4E_MTP_ROLES};
    use crate::model::weight_util::tensor_byte_size;
    use crate::model::weights::read_tensor_into;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::Path;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn rand_f32(n: usize, scale: f32, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| ((lcg(&mut s) % 20001) as f32 / 10000.0 - 1.0) * scale).collect()
    }

    fn up(gpu: &GpuDevice, v: &[f32]) -> DeviceBuffer<f32> {
        let b = gpu.alloc::<f32>(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }

    /// Residual rows a `Draft` call left in its slot (`MtpOutE::hc_slot`), read back from the device pointer.
    fn hc_rows(kv: &Qwen4ExpMtpKv, out: &MtpOutE, n: usize) -> Vec<f32> {
        let p = kv.hc_rows_ptr(out.hc_slot.expect("Draft returns hc_slot"));
        let mut v = vec![0f32; n];
        unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, p as *const u8, (n * 4) as i64) };
        v
    }

    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 + ((i % 16) * 131 + i / 16) % 5000).collect()
    }

    struct Fx {
        gpu: GpuDevice,
        weights: ModelWeights,
        head: Qwen4ExpMtpHead,
        head_path: String,
    }

    fn fixture() -> Option<Fx> {
        let Ok(trunk) = std::env::var("LAIATH_Q4E_GGUF") else {
            println!("SKIP: LAIATH_Q4E_GGUF unset");
            return None;
        };
        let Ok(head_path) = std::env::var("LAIATH_Q4E_MTP_GGUF") else {
            println!("SKIP: LAIATH_Q4E_MTP_GGUF unset");
            return None;
        };
        let gguf = GgufFile::open(Path::new(&trunk)).expect("open trunk gguf");
        let gpu = GpuDevice::init().unwrap_or_else(|e| panic!("GpuDevice::init failed: {e:?}"));
        crate::model::forward::qwen4exp_rows::tests::install_offload(&gguf, &gpu);
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        let head = Qwen4ExpMtpHead::load(&head_path, &gpu, &weights.config).expect("head load");
        // Server order: head load (lib.rs MTP head) before the tiered pool, so the budget counts the head's VRAM.
        crate::model::forward::qwen4exp_rows::tests::init_tiers(&weights, &gpu);
        Some(Fx { gpu, weights, head, head_path })
    }

    fn fresh(fx: &Fx, max_ctx: usize) -> (Session, GpuSessionCache) {
        let w = &fx.weights;
        let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, max_ctx, w.config.gdn_geometry());
        let mut gc = GpuSessionCache::from_session_standalone(&session, w, &fx.gpu).expect("gpu cache");
        gc.ensure_paged_block_capacity_self(max_ctx - 1).expect("paged blocks");
        (session, gc)
    }

    fn kv_state(kv: &Qwen4ExpMtpKv, rows: usize) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let take = |b: &DeviceBuffer<u16>, n: usize| {
            let mut v = vec![0u16; n];
            b.copy_to_host(&mut v).unwrap();
            v
        };
        (
            take(&kv.k, rows * 512),
            take(&kv.v, rows * 512),
            take(&kv.idx, rows * laiath_kernels::qwen4exp_indexer::IDX_ROW),
        )
    }

    fn ndiff_u16(a: &[u16], b: &[u16]) -> usize {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    }

    /// RAII switch of [`DRAFT_ALL_ROWS_TAIL`] (the all-rows full-vocab oracle tail).
    struct AllRowsTail;
    impl AllRowsTail {
        fn on() -> Self {
            DRAFT_ALL_ROWS_TAIL.store(true, std::sync::atomic::Ordering::SeqCst);
            Self
        }
    }
    impl Drop for AllRowsTail {
        fn drop(&mut self) {
            DRAFT_ALL_ROWS_TAIL.store(false, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// WP-S1q26c U1: a Draft call at m = 3 (last-row tail) equals the same inputs
    /// through the all-rows tail oracle: the last draft token and the last residual row, bitwise. Positive control:
    /// perturbed feed rows change the residual row; the oracle returns one draft per row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_tail_last_row() {
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let wide = HC * w.hidden_size;
        let (n, max_ctx) = (3usize, 256usize);
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let page = gc.page_size;
        let ids = prompt(n);
        let need = MtpNeedE::Draft { eos_mask: false, eos: 0 };
        let mut run = |seed: u64, oracle: bool| -> (Vec<u32>, Vec<u32>) {
            let h = up(gpu, &rand_f32(n * wide, 1.0, seed));
            let mut kv = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv");
            let _all = if oracle { Some(AllRowsTail::on()) } else { None };
            let out = mtp_forward_qwen4exp(w, head, &mut kv, &mut gc, &ids, h.as_ptr(), 0, need, gpu).expect("draft");
            let rows = if oracle { n } else { 1 };
            assert_eq!(out.draft.len(), rows, "oracle={oracle}: draft count");
            let hc = hc_rows(&kv, &out, rows * wide);
            (out.draft.clone(), hc[(rows - 1) * wide..].iter().map(|v| v.to_bits()).collect())
        };
        let (d_new, h_new) = run(0x26c1, false);
        let (d_old, h_old) = run(0x26c1, true);
        assert_eq!(d_new[0], d_old[n - 1], "last draft token: last-row tail != all-rows tail");
        assert_eq!(h_new, h_old, "last hc_out row: last-row tail != all-rows tail");
        let (_, h_pert) = run(0x26c2, false);
        assert_ne!(h_new, h_pert, "control: perturbed feed rows left the last hc row unchanged");
        assert!(h_new.iter().any(|&b| f32::from_bits(b) != 0.0), "control: hc row is all zero");
        println!("RAN draft_tail_last_row");
    }

    /// WP-S1q26d U2: the production draft (one full-vocab m = 1 LM-head launch on the last row) == host argmax of an
    /// independent full-vocab launch over the same row; 32 m = 1 cases and 4 m = 3 cases (row0 = m - 1), eos mask off
    /// and on (mask on with eos = the unmasked winner must move the draft to the runner-up).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn full_lm_head_argmax() {
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let (hidden, vocab) = (w.hidden_size, w.vocab_size);
        let wide = HC * hidden;
        let (cases, max_ctx) = (32usize, 256usize);
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let page = gc.page_size;
        let mut kv = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv");
        let lm_full = gpu.alloc::<f32>(vocab).expect("lm_full");
        let host_argmax = |l: &[f32], skip: Option<usize>| -> usize {
            let (mut best, mut bi) = (f32::NEG_INFINITY, usize::MAX);
            for (i, &v) in l.iter().enumerate() {
                if Some(i) != skip && v > best {
                    best = v;
                    bi = i;
                }
            }
            bi
        };
        let m3_cases = 4usize;
        for i in 0..cases + m3_cases {
            // cases 0..32: m = 1 at position i; cases 32..36: m = 3 (the last-row offset row0 = 2) at position 40 + 4 j.
            let (m, pos0) = if i < cases { (1usize, i) } else { (3usize, 40 + 4 * (i - cases)) };
            let h = up(gpu, &rand_f32(m * wide, 1.0, 0x2602 + i as u64));
            let ids: Vec<u32> = if m == 1 { vec![1000 + (i as u32 * 37) % 5000] } else { prompt(m) };
            let call = |kv: &mut Qwen4ExpMtpKv, gc: &mut GpuSessionCache, need| {
                mtp_forward_qwen4exp(w, head, kv, gc, &ids, h.as_ptr(), pos0, need, gpu).expect("draft").draft[0]
            };
            let d = call(&mut kv, &mut gc, MtpNeedE::Draft { eos_mask: false, eos: 0 });
            // Full-vocab logits of the same collapsed row (`rows.mixed` row 0 of the last call, the row the production head reads).
            let mut l = vec![0f32; vocab];
            unsafe {
                let mixed = kv.rows.as_ref().expect("rows").mixed.as_ptr();
                proj_rows(gpu, DTYPE_IQ4_XS, w.output.as_ptr(), &None, &None, mixed, lm_full.as_mut_ptr(), 1, vocab as i32, hidden as i32)
                    .expect("full lm head");
            }
            lm_full.copy_to_host(&mut l).expect("logits d2h");
            assert!(l.iter().all(|v| v.is_finite()), "case {i}: full logits finite");
            let want = host_argmax(&l, None);
            assert_eq!(d as usize, want, "case {i}: draft != host argmax of the full-vocab head");
            // eos mask arms: eos = the winner, mask on -> runner-up; mask off -> the winner again.
            let dm = call(&mut kv, &mut gc, MtpNeedE::Draft { eos_mask: true, eos: d });
            assert_eq!(dm as usize, host_argmax(&l, Some(want)), "case {i}: masked draft != host runner-up");
            assert_ne!(dm, d, "control: case {i}: the mask did not move the draft");
            let du = call(&mut kv, &mut gc, MtpNeedE::Draft { eos_mask: false, eos: d });
            assert_eq!(du, d, "case {i}: unmasked redraw differs");
        }
        println!("RAN full_lm_head cases={cases} m3={m3_cases}");
    }

    /// U1: shapes + finiteness of the head forward over 1 and 3 rows; KvOnly over 64 rows (8 chunks of 8) equals
    /// 64 one-row KvOnly calls from the same start state, with a perturbed-input positive control.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_shapes() {
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let (hidden, vocab) = (w.hidden_size, w.vocab_size);
        let wide = HC * hidden;
        let max_ctx = 256;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let page = gc.page_size;

        // 1 row at position 0, then 3 rows at positions 1..4.
        let mut kv = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv");
        for (n, pos0) in [(1usize, 0usize), (3, 1)] {
            let h = up(gpu, &rand_f32(n * wide, 1.0, 0x51 + n as u64));
            let out = mtp_forward_qwen4exp(
                w, head, &mut kv, &mut gc, &prompt(n), h.as_ptr(), pos0, MtpNeedE::Draft { eos_mask: false, eos: 0 }, gpu,
            )
            .expect("draft forward");
            assert_eq!(out.draft.len(), 1, "one draft per Draft call (C-HEAD2)");
            assert!(out.draft.iter().all(|&t| (t as usize) < vocab), "draft ids below vocab");
            let hc = hc_rows(&kv, &out, wide);
            assert!(hc.iter().all(|v| v.is_finite()), "hc_out row finite (n={n})");
            assert!(hc.iter().any(|&v| v != 0.0), "control: hc_out is all zero (n={n})");
        }

        // KvOnly over 64 rows = 64 one-row calls.
        let n = 64usize;
        let ids = prompt(n);
        let h = up(gpu, &rand_f32(n * wide, 1.0, 0x64));
        let mut kv_a = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv a");
        let o = mtp_forward_qwen4exp(w, head, &mut kv_a, &mut gc, &ids, h.as_ptr(), 0, MtpNeedE::KvOnly, gpu).expect("kvonly 64");
        assert!(o.draft.is_empty() && o.hc_slot.is_none(), "KvOnly returns no draft and no hc rows");
        let mut kv_b = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv b");
        for i in 0..n {
            mtp_forward_qwen4exp(
                w, head, &mut kv_b, &mut gc, &ids[i..i + 1], unsafe { h.as_ptr().add(i * wide) }, i, MtpNeedE::KvOnly, gpu,
            )
            .expect("kvonly one row");
        }
        let (a, b) = (kv_state(&kv_a, n), kv_state(&kv_b, n));
        let nd = ndiff_u16(&a.0, &b.0) + ndiff_u16(&a.1, &b.1) + ndiff_u16(&a.2, &b.2);
        assert_eq!(nd, 0, "KvOnly 64 rows != 64 one-row calls ({nd} u16 differ)");
        assert!(a.0.iter().any(|&v| v != 0) && a.2.iter().any(|&v| v != 0), "control: written K / index rows are zero");

        // Positive control: other hidden rows give different KV rows.
        let h2 = up(gpu, &rand_f32(8 * wide, 1.0, 0x65));
        let mut kv_c = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, Qwen4ExpMtpKv::head_blocks(0, max_ctx, page)).expect("kv c");
        mtp_forward_qwen4exp(w, head, &mut kv_c, &mut gc, &ids[..8], h2.as_ptr(), 0, MtpNeedE::KvOnly, gpu).expect("kvonly ctrl");
        let c = kv_state(&kv_c, 8);
        assert!(ndiff_u16(&a.0[..8 * 512], &c.0) > 0, "control: perturbed hidden rows left the K rows unchanged");
        println!("RAN q4e_draft_shapes kvonly={n} ndiff=0");
    }

    /// WP-S1q16 U3 (DA-44, RT-123, RT-143): the head reads the trunk's block table. KvOnly over 200 rows through a
    /// permuted table (no fixed point) leaves, per logical row, the same K / V / index bytes as through the identity
    /// table, while the physical layout differs; an id `>= n_blocks` is an Err; `ensure` keeps the buffer on the same
    /// `n_blocks` and re-allocates when it grows.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn head_bt_follows_trunk_table() {
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let wide = HC * w.hidden_size;
        let max_ctx = 256;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let page = gc.page_size;
        let n_blocks = Qwen4ExpMtpKv::head_blocks(0, max_ctx, page);
        let rows = 200usize;
        let n = rows.div_ceil(page);
        assert!(n_blocks >= n + 4, "control: the permutation needs {} spare ids, n_blocks {n_blocks}", n + 4);
        let ids = prompt(rows);
        let h = up(gpu, &rand_f32(rows * wide, 1.0, 0x71));
        let first = gc.first_fa_rank();
        // Overwrite the first `n` entries of the host table and mirror the table to the device.
        let set_table = |gc: &mut GpuSessionCache, ent: &[i32]| {
            let host = &mut gc.fa_block_tables.as_mut().expect("paged cache: host tables")[first];
            host[..ent.len()].copy_from_slice(ent);
            gc.fa_block_tables_dev.as_ref().expect("paged cache: device tables")[first]
                .copy_from_host(host)
                .expect("table upload");
        };
        let run = |gc: &mut GpuSessionCache, ent: &[i32]| -> Qwen4ExpMtpKv {
            set_table(gc, ent);
            let mut kv = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, n_blocks).expect("kv");
            mtp_forward_qwen4exp(w, head, &mut kv, gc, &ids, h.as_ptr(), 0, MtpNeedE::KvOnly, gpu).expect("kvonly 200");
            kv
        };
        // Row-wise read through a table: logical row r lives at block `ent[r / page]`, offset `r % page`.
        let gather = |kv: &Qwen4ExpMtpKv, ent: &[i32]| -> (Vec<u16>, Vec<u16>, Vec<u16>) {
            let all = kv_state(kv, n_blocks * page);
            let idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
            let (mut k, mut v, mut ix) = (Vec::new(), Vec::new(), Vec::new());
            for r in 0..rows {
                let p = ent[r / page] as usize * page + r % page;
                k.extend_from_slice(&all.0[p * 512..(p + 1) * 512]);
                v.extend_from_slice(&all.1[p * 512..(p + 1) * 512]);
                ix.extend_from_slice(&all.2[p * idx_row..(p + 1) * idx_row]);
            }
            (k, v, ix)
        };
        let ident: Vec<i32> = (0..n as i32).collect();
        let perm: Vec<i32> = (0..n as i32).map(|i| n_blocks as i32 - 1 - i).collect();
        assert!(perm.iter().zip(&ident).all(|(a, b)| a != b), "control: the permutation has a fixed point");
        let kv_i = run(&mut gc, &ident);
        let kv_p = run(&mut gc, &perm);
        let (gi, gp) = (gather(&kv_i, &ident), gather(&kv_p, &perm));
        let nd = ndiff_u16(&gi.0, &gp.0) + ndiff_u16(&gi.1, &gp.1) + ndiff_u16(&gi.2, &gp.2);
        assert_eq!(nd, 0, "(a) rows read through the permuted table != the identity run's rows ({nd} u16 differ)");
        assert!(gi.0.iter().any(|&v| v != 0) && gi.2.iter().any(|&v| v != 0), "control: the identity run wrote nothing");
        // (b) the physical layout moved: reading the permuted run at the identity offsets differs.
        let (si, sp) = (kv_state(&kv_i, rows), kv_state(&kv_p, rows));
        let phys = ndiff_u16(&si.0, &sp.0) + ndiff_u16(&si.1, &sp.1) + ndiff_u16(&si.2, &sp.2);
        assert!(phys > 0, "(b) the permuted run wrote at the identity offsets: the head ignored the trunk table");

        // An id outside the head pool is an Err (not an out-of-bounds write).
        let mut bad = ident.clone();
        bad[0] = n_blocks as i32;
        set_table(&mut gc, &bad);
        let mut kv_b = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, page, n_blocks).expect("kv bad");
        let r = mtp_forward_qwen4exp(w, head, &mut kv_b, &mut gc, &ids[..1], h.as_ptr(), 0, MtpNeedE::KvOnly, gpu);
        assert!(r.is_err(), "an id >= n_blocks must be an Err");
        set_table(&mut gc, &ident);

        // ensure: same n_blocks keeps the buffer, a larger one re-allocates.
        let mut slot: Option<Qwen4ExpMtpKv> = None;
        assert!(Qwen4ExpMtpKv::ensure(&mut slot, gpu, w, max_ctx, page, n_blocks).expect("ensure 1"), "first ensure allocates");
        let p0 = slot.as_ref().expect("kv").k.as_ptr() as usize;
        assert!(!Qwen4ExpMtpKv::ensure(&mut slot, gpu, w, max_ctx, page, n_blocks).expect("ensure 2"), "same n_blocks must not re-alloc");
        assert_eq!(slot.as_ref().expect("kv").k.as_ptr() as usize, p0, "same n_blocks must keep the buffer");
        assert!(!Qwen4ExpMtpKv::ensure(&mut slot, gpu, w, max_ctx, page, n_blocks - 1).expect("ensure 3"), "a smaller n_blocks keeps the pool");
        assert!(Qwen4ExpMtpKv::ensure(&mut slot, gpu, w, max_ctx, page, n_blocks + 1).expect("ensure 4"), "a larger n_blocks re-allocates");
        assert_eq!(slot.as_ref().expect("kv").n_blocks, n_blocks + 1);
        println!("RAN q4e_head_bt_follows_trunk_table rows={rows} n_blocks={n_blocks} ndiff=0 phys_diff={phys}");
    }

    // ---------------- U2 host reference (H5-H9, f32 / f64) ----------------

    fn role_name(r: Role) -> &'static str {
        Q4E_MTP_ROLES.iter().find(|x| x.0 == r).map(|x| x.1).expect("role")
    }

    fn bf16f(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn f16_to_f32(h: u16) -> f32 {
        let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as u32);
        let v = if e == 0 {
            (m as f32) * 2f32.powi(-24)
        } else if e == 31 {
            if m == 0 { f32::INFINITY } else { f32::NAN }
        } else {
            (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15)
        };
        if s == 1 { -v } else { v }
    }

    /// Q2_0 dequant: 64-element blocks of `{f16 d, 16 code bytes}`, value `(code - 1) * d`.
    fn dq_q2_0(b: &[u8]) -> Vec<f32> {
        let mut out = Vec::with_capacity(b.len() / 18 * 64);
        for blk in b.chunks_exact(18) {
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..64 {
                let code = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
                out.push((code as f32 - 1.0) * d);
            }
        }
        out
    }

    struct Host {
        g: GgufFile,
        file: File,
    }

    impl Host {
        fn tensor(&mut self, r: Role) -> Vec<u8> {
            let n = role_name(r);
            let info = self.g.tensor_info(n).unwrap_or_else(|| panic!("tensor {n}"));
            let mut buf = vec![0u8; tensor_byte_size(info)];
            read_tensor_into(&self.g, info, &mut self.file, &mut buf).expect("read tensor");
            buf
        }
        fn bf16(&mut self, r: Role) -> Vec<f32> {
            bf16f(&self.tensor(r))
        }
        fn norm1(&mut self, r: Role) -> Vec<f32> {
            f32s(&self.tensor(r)).iter().map(|v| v + 1.0).collect()
        }
        fn slice(&mut self, r: Role, rel: u64, len: usize) -> Vec<u8> {
            let name = role_name(r);
            let ti = self.g.tensor_info(name).expect(name);
            let (path, base) = self.g.tensor_location(ti);
            let mut f = File::open(path).unwrap();
            f.seek(SeekFrom::Start(base + rel)).unwrap();
            let mut b = vec![0u8; len];
            f.read_exact(&mut b).unwrap();
            b
        }
    }

    fn matvec(w: &[f32], x: &[f32], out: usize, inn: usize) -> Vec<f32> {
        (0..out)
            .map(|o| w[o * inn..(o + 1) * inn].iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32)
            .collect()
    }

    fn sigm(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn rms_scale(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ms + eps as f64).sqrt();
        x.iter().zip(gamma).map(|(v, g)| (*v as f64 * inv) as f32 * g).collect()
    }

    /// Grouped (per stream) RMS norm of `[4, n]` times gamma `[4n]`.
    fn grouped(res: &[f32], gamma: &[f32], n: usize, eps: f32) -> Vec<f32> {
        (0..HC).flat_map(|s| rms_scale(&res[s * n..(s + 1) * n], &gamma[s * n..(s + 1) * n], eps)).collect()
    }

    /// hc_bcde: down (320 x 4n) -> act (x/4 * sigmoid(x/4)) -> up (4n x 320) -> collapse.
    fn hc_collapse(xn: &[f32], down: &[f32], up: &[f32], n: usize) -> Vec<f32> {
        let lo = matvec(down, xn, 320, HC * n);
        let act: Vec<f32> = lo.iter().map(|v| { let x = v / HC as f32; x * sigm(x) }).collect();
        let gate = matvec(up, &act, HC * n, 320);
        (0..n).map(|j| (0..HC).map(|s| xn[s * n + j] * sigm(gate[s * n + j])).sum::<f32>() / HC as f32).collect()
    }

    fn inject_w(xn: &[f32], inj: &[f32], n: usize) -> Vec<f32> {
        matvec(inj, xn, HC, HC * n).iter().map(|v| 2.0 * sigm(v / HC as f32)).collect()
    }

    fn silu(x: f32) -> f32 {
        x * sigm(x)
    }

    /// f32 -> BF16 (round to nearest even) -> f32, the device K/V pool and projection-input storage.
    fn bf16r(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits(b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            ab += *x as f64 * *y as f64;
            aa += *x as f64 * *x as f64;
            bb += *y as f64 * *y as f64;
        }
        ab / (aa.sqrt() * bb.sqrt() + 1e-30)
    }

    /// NEOX rope on the first `n_rot` dims of one head, position `pos`.
    fn rope(x: &mut [f32], pos: usize, n_rot: usize, theta: f32) {
        let half = n_rot / 2;
        for i in 0..half {
            let ang = pos as f32 * theta.powf(-(2.0 * i as f32) / n_rot as f32);
            let (s, c) = ang.sin_cos();
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }

    /// U2: the head block per H5-H9 on the host (dequantised file tensors, +1 norms, dense causal attention over
    /// the call's rows, MoE top-10) vs the device draft: LM-head top-1 of the reference vs the device draft and the
    /// cosine of the output hc row. Not the independence proof (WP-S1q1a U4, WP-S1q1b U2 and the V04 floor are).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn draft_matches_host_reference() {
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let (hidden, vocab) = (w.hidden_size, w.vocab_size);
        let wide = HC * hidden;
        let n = 3usize;
        let max_ctx = 256;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let ids = prompt(n);
        let h_host = rand_f32(n * wide, 1.0, 0x77);
        let h_dev = up(gpu, &h_host);
        let mut kv = Qwen4ExpMtpKv::alloc(gpu, w, max_ctx, gc.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc.page_size)).expect("kv");
        // The oracle tail: every row of the call drafts (this test judges all n rows against the host reference).
        let _all_rows = AllRowsTail::on();
        let out = mtp_forward_qwen4exp(
            w, head, &mut kv, &mut gc, &ids, h_dev.as_ptr(), 0, MtpNeedE::Draft { eos_mask: false, eos: 0 }, gpu,
        )
        .expect("device draft");
        drop(_all_rows);
        let dev_hc = hc_rows(&kv, &out, n * wide);

        // ---- host reference ----
        let g = GgufFile::open(Path::new(&fx.head_path)).expect("open head");
        let file = File::open(&g.path).expect("head file");
        let mut hw = Host { g, file };
        let eps = w.config.rms_eps;
        let (fc_e, fc_h) = (hw.bf16(Role::FcEmbedding), hw.bf16(Role::FcHidden));
        let (pn_e, pn_h) = (hw.norm1(Role::PreFcNormEmbedding), hw.norm1(Role::PreFcNormHidden));
        let emb = crate::model::utils::embed_lookup(
            &w.token_embd_cpu, crate::model::weights::tensor_dtype(&w.gguf, "token_embd.weight"), &ids, hidden,
        )
        .expect("embed");
        // R rows `[n, 4 * hidden]`.
        let mut res: Vec<Vec<f32>> = Vec::new();
        for r in 0..n {
            let e_n = rms_scale(&emb[r * hidden..(r + 1) * hidden], &pn_e, HEAD_EPS);
            let e_out = matvec(&fc_e, &e_n, hidden, hidden);
            let h_n = rms_scale(&h_host[r * wide..(r + 1) * wide], &pn_h, HEAD_EPS);
            let mut row = Vec::with_capacity(wide);
            for s in 0..HC {
                let hs = matvec(&fc_h, &h_n[s * hidden..(s + 1) * hidden], hidden, hidden);
                row.extend(hs.iter().zip(&e_out).map(|(a, b)| a + b));
            }
            res.push(row);
        }
        // attention hc read (NORM_ONLY).
        let (a_norm, a_down, a_up, a_inj) =
            (hw.norm1(Role::AttnHcNorm), hw.bf16(Role::AttnDown), hw.bf16(Role::AttnUp), hw.bf16(Role::AttnInject));
        let mut mixed_a = Vec::new();
        let mut a_w = Vec::new();
        for r in 0..n {
            let xn = grouped(&res[r], &a_norm, hidden, eps);
            a_w.push(inject_w(&xn, &a_inj, hidden));
            mixed_a.push(hc_collapse(&xn, &a_down, &a_up, hidden));
        }
        // FA layer: q/k/v, per-head norms, rope, dense causal attention (<= TOP_K positions: the indexer selects all).
        let (wq, wk, wv, wo) = (hw.bf16(Role::QProj), hw.bf16(Role::KProj), hw.bf16(Role::VProj), hw.bf16(Role::OProj));
        let (qn, kn) = (hw.norm1(Role::QNorm), hw.norm1(Role::KNorm));
        let (nh, nkv, hd) = (w.n_heads, w.n_kv_heads, w.head_dim);
        let rope_fa = w.config.rope.fa;
        let (n_rot, theta) = (rope_fa.dim_count as usize, rope_fa.theta_base);
        // ffn hc read (COMBINE with the attention output), head MoE, final mixer.
        let (f_norm, f_down, f_up, f_inj) =
            (hw.norm1(Role::MlpHcNorm), hw.bf16(Role::MlpDown), hw.bf16(Role::MlpUp), hw.bf16(Role::MlpInject));
        let (m_norm, m_down, m_up) = (hw.norm1(Role::MixerHcNorm), hw.bf16(Role::MixerDown), hw.bf16(Role::MixerUp));
        let (router, sg, su, sd, sgs) = (
            hw.bf16(Role::Router), hw.bf16(Role::ShexpGate), hw.bf16(Role::ShexpUp), hw.bf16(Role::ShexpDown),
            hw.bf16(Role::ShexpGateScalar),
        );
        let mut experts: std::collections::HashMap<usize, (Vec<f32>, Vec<f32>, Vec<f32>)> = Default::default();
        // `bf16_kv`: round the FA input row and the stored K / V to BF16 as the device does (bf16 projection input,
        // bf16 paged K/V pool). With large score spreads (|s| ~ 600, spread ~ 25 on this fixture) that storage
        // rounding alone moves a multi-key attention row by ~2e-3 cosine (debug t47 exp-2), so the floor is judged
        // against the rounded reference and the f32 one is kept as a control.
        let mut run_ref = |bf16_kv: bool| -> (Vec<Vec<f32>>, Vec<f32>) {
            let rb = |v: &[f32]| -> Vec<f32> { if bf16_kv { v.iter().map(|x| bf16r(*x)).collect() } else { v.to_vec() } };
            let (mut qs, mut gs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for r in 0..n {
                let xin = rb(&mixed_a[r][..]);
                let qg = matvec(&wq, &xin, nh * hd * 2, hidden);
                let mut q = Vec::new();
                let mut gate = Vec::new();
                for h in 0..nh {
                    let mut qh = rms_scale(&qg[h * 2 * hd..h * 2 * hd + hd], &qn, 1e-6);
                    rope(&mut qh, r, n_rot, theta);
                    q.push(qh);
                    gate.push(qg[h * 2 * hd + hd..(h + 1) * 2 * hd].to_vec());
                }
                let kk = matvec(&wk, &xin, nkv * hd, hidden);
                let vv = matvec(&wv, &xin, nkv * hd, hidden);
                let mut k = Vec::new();
                for h in 0..nkv {
                    let mut kh = rms_scale(&kk[h * hd..(h + 1) * hd], &kn, 1e-6);
                    rope(&mut kh, r, n_rot, theta);
                    k.push(rb(&kh[..]));
                }
                qs.push(q);
                gs.push(gate);
                ks.push(k);
                vs.push((0..nkv).map(|h| rb(&vv[h * hd..(h + 1) * hd])).collect::<Vec<_>>());
            }
            let mut attn_out = Vec::new();
            for r in 0..n {
                let mut cat = Vec::with_capacity(nh * hd);
                for h in 0..nh {
                    let kvh = h / (nh / nkv);
                    let sc: Vec<f32> = (0..=r)
                        .map(|j| qs[r][h].iter().zip(&ks[j][kvh]).map(|(a, b)| a * b).sum::<f32>() / 16.0)
                        .collect();
                    let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    for d in 0..hd {
                        let o: f32 = (0..=r).map(|j| ex[j] / sum * vs[j][kvh][d]).sum();
                        cat.push(o * sigm(gs[r][h][d]));
                    }
                }
                attn_out.push(matvec(&wo, &cat, hidden, nh * hd));
            }
            let hffn = head_ffn(w).expect("head ffn");
            let (mut ref_hc, mut ref_mixed) = (Vec::new(), Vec::new());
            for r in 0..n {
                let mut r2 = res[r].clone();
                for s in 0..HC {
                    for j in 0..hidden {
                        r2[s * hidden + j] += attn_out[r][j] * a_w[r][s];
                    }
                }
                let xn = grouped(&r2, &f_norm, hidden, eps);
                let f_w = inject_w(&xn, &f_inj, hidden);
                let x = hc_collapse(&xn, &f_down, &f_up, hidden);
                // routed experts
                let logits = matvec(&router, &x, head.n_experts, hidden);
                let (sel, wts) = route_top_k(&logits, w.n_experts_used);
                let mut blk = vec![0f32; hidden];
                for (&e, &wt) in sel.iter().zip(&wts) {
                    if !experts.contains_key(&e) {
                        let gu = hw.slice(Role::ExpertsGateUp, (e * 921_600) as u64, 921_600);
                        let dn = hw.slice(Role::ExpertsDown, (e * 460_800) as u64, 460_800);
                        experts.insert(e, (dq_q2_0(&gu[..460_800]), dq_q2_0(&gu[460_800..]), dq_q2_0(&dn)));
                    }
                    let (eg, eu, ed) = &experts[&e];
                    let act: Vec<f32> = matvec(eg, &x, hffn, hidden)
                        .iter()
                        .zip(matvec(eu, &x, hffn, hidden))
                        .map(|(g, u)| silu(*g) * u)
                        .collect();
                    for (b, y) in blk.iter_mut().zip(matvec(ed, &act, hidden, hffn)) {
                        *b += wt * y;
                    }
                }
                let act: Vec<f32> = matvec(&sg, &x, hffn, hidden)
                    .iter()
                    .zip(matvec(&su, &x, hffn, hidden))
                    .map(|(g, u)| silu(*g) * u)
                    .collect();
                let gate = sigm(matvec(&sgs, &x, 1, hidden)[0]);
                for (b, y) in blk.iter_mut().zip(matvec(&sd, &act, hidden, hffn)) {
                    *b += gate * y;
                }
                let mut r3 = r2;
                for s in 0..HC {
                    for j in 0..hidden {
                        r3[s * hidden + j] += blk[j] * f_w[s];
                    }
                }
                let xn3 = grouped(&r3, &m_norm, hidden, eps);
                ref_mixed.extend(hc_collapse(&xn3, &m_down, &m_up, hidden));
                ref_hc.push(r3);
            }
            (ref_hc, ref_mixed)
        };
        let (ref_hc, ref_mixed) = run_ref(true);
        let (ref_hc_f32, _) = run_ref(false);

        // top-1: the device LM head over the reference collapsed rows (no host IQ4_XS dequant).
        let mixed_dev = up(gpu, &ref_mixed);
        let lm = gpu.alloc::<f32>(n * vocab).unwrap();
        let tok = gpu.alloc::<i32>(n).unwrap();
        unsafe {
            proj_rows(gpu, DTYPE_IQ4_XS, w.output.as_ptr(), &None, &None, mixed_dev.as_ptr(), lm.as_mut_ptr(), n as i32, vocab as i32, hidden as i32)
                .expect("lm head");
            assert_eq!(elementwise::laiath_argmax_f32_m(lm.as_ptr(), vocab as i32, 0, 0, tok.as_mut_ptr(), n as i32), 0);
        }
        let mut ref_tok = vec![0i32; n];
        tok.copy_to_host(&mut ref_tok).unwrap();

        for r in 0..n {
            let cos = cosine(&dev_hc[r * wide..(r + 1) * wide], &ref_hc[r]);
            let cos_f32 = cosine(&dev_hc[r * wide..(r + 1) * wide], &ref_hc_f32[r]);
            println!(
                "row {r}: cos(hc_out)={cos:.6} cos(hc_out, f32 kv ref)={cos_f32:.6} device_top1={} ref_top1={}",
                out.draft[r], ref_tok[r]
            );
            assert!(cos >= 0.999, "row {r}: output hc row cosine {cos} < 0.999");
            assert_eq!(out.draft[r] as i32, ref_tok[r], "row {r}: device top-1 != host reference top-1");
            // Control: with context > 1 the BF16 K/V rounding must be what closes the gap, not floor slack.
            if r > 0 {
                assert!(cos_f32 < cos, "row {r}: f32-K/V reference not worse ({cos_f32} >= {cos}): BF16 K/V is not the cause");
            }
        }
        // positive control: an unrelated row must not match.
        assert!(cosine(&dev_hc[..wide], &ref_hc[1]) < 0.999, "control: rows 0 and 1 are indistinguishable");
        println!("RAN q4e_draft_host_ref rows={n}");
    }

    // ---------------- WP-S1q19d: batched K/V draft pass (U1, U4) ----------------

    type Pools = (Vec<u16>, Vec<u16>, Vec<u16>);

    /// bf16 relative L2 `|a - b| / |b|`; equal bits contribute 0 (a non-finite pattern never turns into NaN).
    fn rel_l2_bf16(a: &[u16], b: &[u16]) -> f64 {
        let f = |x: u16| f32::from_bits((x as u32) << 16) as f64;
        let (mut d, mut nb) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let fy = f(*y);
            if fy.is_finite() {
                nb += fy * fy;
            }
            if x != y {
                let fx = f(*x);
                d += (fx - fy) * (fx - fy);
            }
        }
        if !d.is_finite() {
            return f64::INFINITY;
        }
        d.sqrt() / (nb.sqrt() + 1e-30)
    }

    /// Logical rows `0..rows` of a head kv read through the block table `ent` (block of row r = `ent[r / page]`).
    fn gather_rows(kv: &Qwen4ExpMtpKv, ent: &[i32], rows: usize) -> Pools {
        let idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
        let all = kv_state(kv, kv.n_blocks * kv.page);
        let (mut k, mut v, mut ix) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..rows {
            let p = ent[r / kv.page] as usize * kv.page + r % kv.page;
            k.extend_from_slice(&all.0[p * 512..(p + 1) * 512]);
            v.extend_from_slice(&all.1[p * 512..(p + 1) * 512]);
            ix.extend_from_slice(&all.2[p * idx_row..(p + 1) * idx_row]);
        }
        (k, v, ix)
    }

    /// `(max rel K row, max rel V row, max rel index KPOOL group)` of two gathered row sets.
    fn max_rel(a: &Pools, b: &Pools, rows: usize) -> (f64, f64, f64) {
        let idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
        let (mut mk, mut mv, mut mi) = (0f64, 0f64, 0f64);
        for r in 0..rows {
            mk = mk.max(rel_l2_bf16(&a.0[r * 512..(r + 1) * 512], &b.0[r * 512..(r + 1) * 512]));
            mv = mv.max(rel_l2_bf16(&a.1[r * 512..(r + 1) * 512], &b.1[r * 512..(r + 1) * 512]));
        }
        for g in 0..rows.div_ceil(KPOOL) {
            let (r0, r1) = (g * KPOOL, ((g + 1) * KPOOL).min(rows));
            mi = mi.max(rel_l2_bf16(&a.2[r0 * idx_row..r1 * idx_row], &b.2[r0 * idx_row..r1 * idx_row]));
        }
        (mk, mv, mi)
    }

    /// Rotate the trunk cache's block table by 3 blocks (no fixed point), host and device.
    fn rotate_table(gc: &mut GpuSessionCache, rows: usize, n_blocks: usize) -> Vec<i32> {
        let first = gc.first_fa_rank();
        let used = rows.div_ceil(gc.page_size);
        let ent: Vec<i32> = (0..used as i32).map(|i| (i + 3) % n_blocks as i32).collect();
        assert!(ent.iter().enumerate().all(|(i, &e)| e != i as i32), "control: the table has a fixed point");
        let host = &mut gc.fa_block_tables.as_mut().expect("paged cache: host tables")[first];
        host[..used].copy_from_slice(&ent);
        gc.fa_block_tables_dev.as_ref().expect("paged cache: device tables")[first].copy_from_host(host).expect("table upload");
        ent
    }

    /// `hooked_prefill` over `prompt[start..]` with the pass-input capture on; returns the captured calls and the
    /// residual row of the last prompt position (`h_prev` read back).
    fn hooked_capture(
        fx: &Fx, gc: &mut GpuSessionCache, session: &mut Session, kv: &mut Qwen4ExpMtpKv, prompt: &[u32], start: usize,
        chunk: usize, carry: Option<Vec<f32>>,
    ) -> (Vec<KvPassCall>, Vec<f32>) {
        let wide = HC * fx.weights.hidden_size;
        let h_prev = fx.gpu.alloc::<f32>(wide).expect("h_prev");
        let mut hs = crate::model::mtp_qwen4exp::HookState { carry_row: carry, ..crate::model::mtp_qwen4exp::HookState::none() };
        *KV_PASS_CAPTURE.lock().unwrap() = Some(Vec::new());
        let r = crate::model::mtp_qwen4exp::hooked_prefill(
            &fx.weights, &fx.head, &fx.gpu, gc, session, kv, prompt, start, chunk, &h_prev, &mut hs,
        );
        let calls = KV_PASS_CAPTURE.lock().unwrap().take().expect("capture armed");
        r.expect("hooked prefill");
        let mut row = vec![0f32; wide];
        h_prev.copy_to_host(&mut row).expect("h_prev d2h");
        (calls, row)
    }

    /// Replay every captured call through the row-wise oracle on `kv_b`.
    fn replay_oracle(fx: &Fx, gc: &mut GpuSessionCache, kv_b: &mut Qwen4ExpMtpKv, calls: &[KvPassCall], perturb: bool) {
        for c in calls {
            let mut rows = c.rows.clone();
            if perturb {
                for (i, v) in rows.iter_mut().enumerate() {
                    *v += 0.5 * (((i.wrapping_mul(2654435761)) % 2001) as f32 / 1000.0 - 1.0);
                }
            }
            let (rd, hp) = (up(&fx.gpu, &rows), up(&fx.gpu, &c.h_prev));
            kv_rowwise_oracle(&fx.weights, &fx.head, kv_b, gc, &c.ids, rd.as_ptr(), hp.as_ptr(), c.call_start, &fx.gpu)
                .expect("row-wise oracle");
        }
    }

    fn new_kv(fx: &Fx, gc: &GpuSessionCache, max_ctx: usize) -> Qwen4ExpMtpKv {
        Qwen4ExpMtpKv::alloc(&fx.gpu, &fx.weights, max_ctx, gc.page_size, Qwen4ExpMtpKv::head_blocks(0, max_ctx, gc.page_size))
            .expect("kv")
    }

    /// WP-S1q19d U1: the batched pass vs the per-row oracle on a permuted table, over single-call arms with and
    /// without a tile override, a multi-call chunked prefill and a resumed one (RT-289), plus the controls.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn kvfill_matches_rowwise() {
        let Some(fx) = fixture() else { return };
        let tol = 1e-2;
        // (rows, tile override, chunk rows of the prefill calls, resume point)
        let arms: [(usize, Option<usize>, usize, usize); 8] = [
            (200, None, 200, 0),
            (130, None, 130, 0),
            (200, Some(64), 200, 0),
            (200, Some(199), 200, 0),
            (2049, None, 2049, 0),
            (1, None, 1, 0),
            (1300, None, 512, 0),
            (1300, None, 512, 512),
        ];
        for (ai, &(n, tile, chunk, resume)) in arms.iter().enumerate() {
            let _tile = tile.map(KvFillTileOverride::new);
            let max_ctx = n + 8;
            let ids = prompt(n);
            let (mut session, mut gc) = fresh(&fx, max_ctx);
            let mut kv_a = new_kv(&fx, &gc, max_ctx);
            let ent = rotate_table(&mut gc, max_ctx, kv_a.n_blocks);
            let mut calls = Vec::new();
            let mut h_resume: Option<Vec<f32>> = None;
            if resume > 0 {
                // A first run over 0..resume leaves h_{resume-1} in the carry row; the second starts at `resume`.
                let (c0, h0) = hooked_capture(&fx, &mut gc, &mut session, &mut kv_a, &ids[..resume], 0, chunk, None);
                assert_eq!(c0.iter().map(|c| c.call_start).collect::<Vec<_>>(), vec![0], "first run calls");
                h_resume = Some(h0.clone());
                let (c1, _) = hooked_capture(&fx, &mut gc, &mut session, &mut kv_a, &ids, resume, chunk, Some(h0));
                calls.extend(c0);
                calls.extend(c1);
            } else {
                let (c0, _) = hooked_capture(&fx, &mut gc, &mut session, &mut kv_a, &ids, 0, chunk, None);
                calls.extend(c0);
            }
            let covered: usize = calls.iter().map(|c| c.ids.len()).sum();
            assert_eq!(covered, n, "arm {ai}: the captured calls cover {covered} of {n} rows");
            if let Some(h) = &h_resume {
                let c = calls.iter().find(|c| c.call_start == resume).expect("captured call at the resume point");
                assert!(c.h_prev.iter().any(|&v| v != 0.0), "arm {ai}: control: the resumed call's h_prev is all zero");
                assert_eq!(&c.h_prev, h, "arm {ai}: the resumed call's h_prev != the carry row");
            }
            let mut kv_b = new_kv(&fx, &gc, max_ctx);
            replay_oracle(&fx, &mut gc, &mut kv_b, &calls, false);
            let (ga, gb) = (gather_rows(&kv_a, &ent, n), gather_rows(&kv_b, &ent, n));
            let (mk, mv, mi) = max_rel(&ga, &gb, n);
            assert!(ga.0.iter().any(|&v| v != 0) && ga.2.iter().any(|&v| v != 0), "arm {ai}: control: the pass wrote nothing");
            assert!(mk <= tol && mv <= tol && mi <= tol, "arm {ai} n={n}: rel K {mk:.3e} V {mv:.3e} idx {mi:.3e} > {tol}");

            let mut rerun = "na".to_string();
            if ai == 0 {
                // Positive control: perturbed inputs through the oracle land far from the pass rows.
                let mut kv_c = new_kv(&fx, &gc, max_ctx);
                replay_oracle(&fx, &mut gc, &mut kv_c, &calls, true);
                let (ck, cv, _) = max_rel(&ga, &gather_rows(&kv_c, &ent, n), n);
                assert!(
                    ck > 10.0 * mk.max(1e-4) && cv > 10.0 * mv.max(1e-4),
                    "control: perturbed K {ck:.3e} V {cv:.3e} vs {mk:.3e} {mv:.3e}"
                );
                // Deterministic: a second pass over the same prompt is bitwise equal.
                let (mut s2, mut gc2) = fresh(&fx, max_ctx);
                let mut kv_d = new_kv(&fx, &gc2, max_ctx);
                rotate_table(&mut gc2, max_ctx, kv_d.n_blocks);
                hooked_capture(&fx, &mut gc2, &mut s2, &mut kv_d, &ids, 0, chunk, None);
                let (sa, sd) = (kv_state(&kv_a, n), kv_state(&kv_d, n));
                let nd = ndiff_u16(&sa.0, &sd.0) + ndiff_u16(&sa.1, &sd.1) + ndiff_u16(&sa.2, &sd.2);
                assert_eq!(nd, 0, "second pass differs from the first ({nd} u16)");
                rerun = "0".into();
            }
            let tiles: Vec<Vec<usize>> = calls.iter().map(|c| fill_tiles(c.ids.len(), fill_tile_rows())).collect();
            let starts: Vec<usize> = calls.iter().map(|c| c.call_start).collect();
            println!(
                "KVFILL n={n} tiles={tiles:?} calls={} starts={starts:?} max_rel_k={mk:.3e} max_rel_v={mv:.3e} max_rel_idx={mi:.3e} rerun_ndiff={rerun}",
                calls.len()
            );
        }
    }

    /// One head FA call (`rowwise` = the per-row oracle arm, else `fa_indexer_rows`, which must take the m-row pass).
    /// No drain after it unless the caller adds one.
    #[allow(clippy::too_many_arguments)]
    fn head_fa_call(
        fx: &Fx, gc: &mut GpuSessionCache, kv: &Qwen4ExpMtpKv, pos0: usize, m: usize, rows_in: *const f32,
        rows_out: *mut f32, rowwise: bool,
    ) {
        use crate::model::forward::qwen4exp_attn::{fa_indexer_rows_rowwise, fa_rows_m_ok};
        let bt = kv.bt_for(gc, pos0, m).expect("head block table");
        let mut buf = match gc.scratch.take() {
            Some(b) => b,
            None => ScratchBuffers::alloc_soa(&fx.gpu, 1, 1, &fx.weights).expect("scratch"),
        };
        let fa_w = head_fa_weights(&fx.head);
        let target = Q4eFaTarget {
            weights: &fx.weights,
            layer_idx: fx.weights.n_layers,
            fa: &fa_w,
            iq_w: &fx.head.idx_q,
            ik_w: &fx.head.idx_k,
            iq_norm: &fx.head.idx_q_norm,
            ik_norm: &fx.head.idx_k_norm,
            bt,
            k_mut: kv.k.as_mut_ptr(),
            v_mut: kv.v.as_mut_ptr(),
            k_ro: kv.k.as_ptr(),
            v_ro: kv.v.as_ptr(),
            pool_rows: (kv.k.len().min(kv.v.len()) / 512) as i32,
            idx_mut: kv.idx.as_mut_ptr(),
            idx_ro: kv.idx.as_ptr(),
        };
        let r = if rowwise {
            fa_indexer_rows_rowwise(&target, pos0, m, rows_in, rows_out, kv.max_ctx, &mut buf, &fx.gpu, gc, &mut |_, _, _| Ok(()))
        } else {
            assert!(fa_rows_m_ok(&target, m, &buf), "m = {m}: the head must take the m-row pass");
            fa_indexer_rows(&target, pos0, m, rows_in, rows_out, kv.max_ctx, &mut buf, &fx.gpu, gc)
        };
        gc.scratch = Some(buf);
        r.expect("head fa call");
    }

    /// Runs `f` inside a kernel-trace window and returns (blocking-op count, `h2d_async` count) of its trace
    /// events (the `verify_device_vs_wall` pattern). Panics when tracing is off (a count of 0 would be vacuous).
    fn trace_window(f: impl FnOnce()) -> (usize, usize) {
        assert!(laiath_kernels::trace::enabled(), "LAIATH_TRACE_KERNELS=1 is required (the trace window would count nothing)");
        let path = laiath_diag::diag_env!("LAIATH_TRACE_FILE").unwrap_or_else(|_| "kernel-trace.jsonl".to_string());
        laiath_kernels::trace::flush();
        let off = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) as usize;
        f();
        laiath_kernels::trace::flush();
        let all = std::fs::read(&path).unwrap_or_default();
        let tail = String::from_utf8_lossy(&all[off.min(all.len())..]).to_string();
        let count = |name: &str| tail.matches(&format!(r#""name":"{name}""#)).count();
        let blocking = ["laiath_gpu_memcpy_d2h", "laiath_gpu_memcpy_d2h_copy_queue", "laiath_gpu_memcpy_h2d", "laiath_gpu_sync", "laiath_gpu_sync_all"]
            .iter()
            .map(|n| count(n))
            .sum();
        (blocking, count("laiath_gpu_memcpy_h2d_async"))
    }

    fn sync_all(what: &str) {
        check_rc(what, unsafe { laiath_kernels::gpu::laiath_gpu_sync() }).expect("sync");
    }

    fn rel_l2_f32(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut n) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            d += ((*x - *y) as f64).powi(2);
            n += (*y as f64).powi(2);
        }
        d.sqrt() / (n.sqrt() + 1e-30)
    }

    /// WP-S1q26a U1: the head FA as one m-row pass equals the per-row oracle arm (K/V/index rows and outputs).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn head_fa_rows_m_equals_rowwise() {
        let Some(fx) = fixture() else { return };
        let hidden = fx.weights.hidden_size;
        let max_ctx = 4200;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let (mut cases, mut worst, mut all_bits) = (0usize, 0f64, true);
        let (mut blocking, mut h2d_async, mut oracle_blocking) = (0usize, 0usize, 0usize);
        for &pos0 in &[5usize, 2047, 4095] {
            for m in 1..=3usize {
                let (kv_a, kv_b) = (new_kv(&fx, &gc, max_ctx), new_kv(&fx, &gc, max_ctx));
                // Identical context on both heads: 4 rows before pos0 through the per-row arm.
                let ctx = up(&fx.gpu, &rand_f32(4 * hidden, 1.0, 0x2601 + pos0 as u64));
                let ctx_out = fx.gpu.alloc::<f32>(4 * hidden).unwrap();
                for kv in [&kv_a, &kv_b] {
                    head_fa_call(&fx, &mut gc, kv, pos0 - 4, 4, ctx.as_ptr(), ctx_out.as_mut_ptr(), true);
                }
                sync_all("ctx sync");
                let x = up(&fx.gpu, &rand_f32(m * hidden, 1.0, 0x2602 + (pos0 * 8 + m) as u64));
                let (out_a, out_b) = (fx.gpu.alloc::<f32>(m * hidden).unwrap(), fx.gpu.alloc::<f32>(m * hidden).unwrap());
                let (b, h) = trace_window(|| head_fa_call(&fx, &mut gc, &kv_a, pos0, m, x.as_ptr(), out_a.as_mut_ptr(), false));
                assert_eq!(b, 0, "pos0 {pos0} m {m}: the m-row call has {b} blocking ops");
                assert_eq!(h, 1, "pos0 {pos0} m {m}: the m-row call made {h} async h2d submits (one ring write expected)");
                blocking += b;
                h2d_async += h;
                sync_all("a sync");
                // Positive control: the per-row oracle call has blocking ops (its per-row `positions.copy_from_host`).
                let (ob_n, _) = trace_window(|| head_fa_call(&fx, &mut gc, &kv_b, pos0, m, x.as_ptr(), out_b.as_mut_ptr(), true));
                assert!(ob_n >= m, "control: the oracle call counted {ob_n} blocking ops < m = {m} (the trace window sees nothing)");
                oracle_blocking += ob_n;
                sync_all("b sync");
                let (mut oa, mut ob) = (vec![0f32; m * hidden], vec![0f32; m * hidden]);
                out_a.copy_to_host(&mut oa).unwrap();
                out_b.copy_to_host(&mut ob).unwrap();
                assert!(ob.iter().any(|&v| v != 0.0) && ob.iter().all(|v| v.is_finite()), "control: oracle output empty or non-finite");
                let rows = pos0 + m;
                let (sa, sb) = (kv_state(&kv_a, rows), kv_state(&kv_b, rows));
                let nd = ndiff_u16(&sa.0, &sb.0)
                    + ndiff_u16(&sa.1, &sb.1)
                    + ndiff_u16(&sa.2, &sb.2)
                    + oa.iter().zip(&ob).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                if nd != 0 {
                    all_bits = false;
                    let rel = rel_l2_f32(&oa, &ob)
                        .max(rel_l2_bf16(&sa.0, &sb.0))
                        .max(rel_l2_bf16(&sa.1, &sb.1))
                        .max(rel_l2_bf16(&sa.2, &sb.2));
                    worst = worst.max(rel);
                    assert!(rel <= 1e-5, "pos0 {pos0} m {m}: rel L2 {rel:.3e} > 1e-5 ({nd} differing elements)");
                }
                // Positive control: the oracle's rows differ from the m-row rows of a shifted position.
                let x2 = up(&fx.gpu, &rand_f32(m * hidden, 1.0, 0x2699));
                let out_c = fx.gpu.alloc::<f32>(m * hidden).unwrap();
                head_fa_call(&fx, &mut gc, &kv_b, pos0, m, x2.as_ptr(), out_c.as_mut_ptr(), true);
                sync_all("c sync");
                let mut oc = vec![0f32; m * hidden];
                out_c.copy_to_host(&mut oc).unwrap();
                assert!(oa.iter().zip(&oc).any(|(p, q)| p.to_bits() != q.to_bits()), "control: a different input gave the same output");
                cases += 1;
            }
        }
        assert_eq!(blocking, 0, "blocking ops inside the m-row calls");
        println!(
            "RAN head_fa_rows_m cases={cases} mode={} max_rel={worst:.3e} blocking={blocking} h2d_async={h2d_async} oracle_blocking={oracle_blocking}",
            if all_bits { "bits" } else { "tol" }
        );
    }

    /// WP-S1q26a U2 (RT-296): `POS_RING` back-to-back head calls with no drain between them leave the same K/V/index
    /// rows as the same calls with a drain after each.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn pos_ring_back_to_back() {
        let Some(fx) = fixture() else { return };
        let hidden = fx.weights.hidden_size;
        let max_ctx = 512;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let calls = crate::model::forward::qwen4exp_attn::POS_RING;
        assert_eq!(calls, K_MAX + 1, "POS_RING is K_MAX + 1");
        let start = 100usize;
        // (pos0, m): m = 3 first, then single rows.
        let plan: Vec<(usize, usize)> = std::iter::once((start, 3)).chain((0..calls - 1).map(|i| (start + 3 + i, 1))).collect();
        let total = start + 3 + calls - 1;
        let xs: Vec<DeviceBuffer<f32>> =
            plan.iter().enumerate().map(|(i, &(_, m))| up(&fx.gpu, &rand_f32(m * hidden, 1.0, 0x2610 + i as u64))).collect();
        let outs: Vec<DeviceBuffer<f32>> = plan.iter().map(|&(_, m)| fx.gpu.alloc::<f32>(m * hidden).unwrap()).collect();
        let run = |gc: &mut GpuSessionCache, drain_each: bool, shift: usize| -> Qwen4ExpMtpKv {
            let kv = new_kv(&fx, gc, max_ctx);
            for (i, &(p, m)) in plan.iter().enumerate() {
                head_fa_call(&fx, gc, &kv, p + shift, m, xs[i].as_ptr(), outs[i].as_mut_ptr(), false);
                if drain_each {
                    sync_all("drain each");
                }
            }
            sync_all("final drain");
            kv
        };
        use crate::model::forward::qwen4exp_attn::POS_RING_WRITES;
        let w0 = POS_RING_WRITES.load(std::sync::atomic::Ordering::SeqCst);
        let kv_a = run(&mut gc, false, 0);
        let nw = POS_RING_WRITES.load(std::sync::atomic::Ordering::SeqCst) - w0;
        assert_eq!(nw, plan.len(), "the calls have distinct (pos0, m), so every call writes the ring once");
        let kv_b = run(&mut gc, true, 0);
        let (sa, sb) = (kv_state(&kv_a, total + 1), kv_state(&kv_b, total + 1));
        let nd = ndiff_u16(&sa.0, &sb.0) + ndiff_u16(&sa.1, &sb.1) + ndiff_u16(&sa.2, &sb.2);
        assert!(sa.0[start * 512..total * 512].iter().any(|&v| v != 0), "control: the calls wrote no K rows");
        // Positive control: the same calls one position later leave different rows.
        let kv_c = run(&mut gc, true, 1);
        let sc = kv_state(&kv_c, total + 2);
        assert!(ndiff_u16(&sb.0, &sc.0[..sb.0.len()]) > 0, "control: shifted positions left the same K rows");
        assert_eq!(nd, 0, "ring: {nd} differing u16 between the no-drain and the drain-each run");
        println!("RAN pos_ring calls={calls} ndiff={nd}");
    }

    /// FIX9 U5: the positions ring is written once per distinct consecutive `(pos0, m)` key; a key hit reads the
    /// right slot (the 12th of 12 same-key calls equals the 1st and the per-row oracle).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn pos_key_one_write_per_key() {
        use crate::model::forward::qwen4exp_attn::POS_RING_WRITES;
        use std::sync::atomic::Ordering::SeqCst;
        let Some(fx) = fixture() else { return };
        let hidden = fx.weights.hidden_size;
        let max_ctx = 2100;
        let (_session, mut gc) = fresh(&fx, max_ctx);
        let (pos0, m) = (2047usize, 3usize);
        let (kv_a, kv_b) = (new_kv(&fx, &gc, max_ctx), new_kv(&fx, &gc, max_ctx));
        let ctx = up(&fx.gpu, &rand_f32(4 * hidden, 1.0, 0x2651));
        let ctx_out = fx.gpu.alloc::<f32>(4 * hidden).unwrap();
        for kv in [&kv_a, &kv_b] {
            head_fa_call(&fx, &mut gc, kv, pos0 - 4, 4, ctx.as_ptr(), ctx_out.as_mut_ptr(), true);
        }
        sync_all("ctx sync");
        let x = up(&fx.gpu, &rand_f32(m * hidden, 1.0, 0x2652));
        let outs: Vec<DeviceBuffer<f32>> = (0..12).map(|_| fx.gpu.alloc::<f32>(m * hidden).unwrap()).collect();
        let w0 = POS_RING_WRITES.load(SeqCst);
        // 12 FA layers of one verify: same key, no drain.
        for o in &outs {
            head_fa_call(&fx, &mut gc, &kv_a, pos0, m, x.as_ptr(), o.as_mut_ptr(), false);
        }
        let w1 = POS_RING_WRITES.load(SeqCst);
        assert_eq!(w1 - w0, 1, "12 same-key calls must write the ring once");
        let x1 = up(&fx.gpu, &rand_f32(hidden, 1.0, 0x2653));
        let o1 = fx.gpu.alloc::<f32>(hidden).unwrap();
        head_fa_call(&fx, &mut gc, &kv_a, 2050, 1, x1.as_ptr(), o1.as_mut_ptr(), false);
        let w2 = POS_RING_WRITES.load(SeqCst);
        assert_eq!(w2 - w1, 1, "a new key writes the ring once");
        let o3 = fx.gpu.alloc::<f32>(m * hidden).unwrap();
        head_fa_call(&fx, &mut gc, &kv_a, pos0, m, x.as_ptr(), o3.as_mut_ptr(), false);
        let w3 = POS_RING_WRITES.load(SeqCst);
        assert_eq!(w3 - w2, 1, "A-B-A rewrites the ring for the second A");
        sync_all("a sync");
        let ob = fx.gpu.alloc::<f32>(m * hidden).unwrap();
        head_fa_call(&fx, &mut gc, &kv_b, pos0, m, x.as_ptr(), ob.as_mut_ptr(), true);
        sync_all("b sync");
        let rd = |b: &DeviceBuffer<f32>| {
            let mut v = vec![0f32; m * hidden];
            b.copy_to_host(&mut v).unwrap();
            v
        };
        let (first, last, oracle) = (rd(&outs[0]), rd(&outs[11]), rd(&ob));
        assert!(oracle.iter().any(|&v| v != 0.0) && oracle.iter().all(|v| v.is_finite()), "control: oracle output empty or non-finite");
        let nd = first.iter().zip(&last).filter(|(p, q)| p.to_bits() != q.to_bits()).count()
            + last.iter().zip(&oracle).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
        assert_eq!(nd, 0, "12th same-key call differs from the 1st / the per-row oracle ({nd} elements)");
        println!("RAN pos_key writes={} ndiff={nd}", w3 - w0);
    }

    /// Stores 0 into an atomic test hook when dropped.
    struct UsizeReset(&'static std::sync::atomic::AtomicUsize);
    struct U8Reset;
    struct RcReset;
    impl Drop for UsizeReset {
        fn drop(&mut self) {
            self.0.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl Drop for U8Reset {
        fn drop(&mut self) {
            KV_FILL_FAULT.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl Drop for RcReset {
        fn drop(&mut self) {
            DRAIN_FORCE_RC.store(0, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Pointers that must survive a failed pass: the borrowed pf scratch and both hidden bf16 shadows.
    fn scratch_ptrs(gc: &GpuSessionCache) -> (usize, Option<usize>, Option<usize>) {
        let b = gc.chunked_scratch.as_ref().expect("chunked scratch back in gc");
        (
            b.qwen4exp_pf.as_ref().expect("pf back in the scratch").res.as_ptr() as usize,
            b.scratch_bf16.as_ref().map(|x| x.as_ptr() as usize),
            b.attn_out_bf16.as_ref().map(|x| x.as_ptr() as usize),
        )
    }

    /// WP-S1q19d U4: miss == hit, the invariants, no allocation, the drain over every queue and the fault report.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="qwen3.8", feature="M5-spec-decode", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore = "needs LAIATH_Q4E_GGUF, LAIATH_Q4E_MTP_GGUF and a GPU"]
    fn kvfill_partition_and_guards() {
        use std::sync::atomic::Ordering::SeqCst;
        let Some(fx) = fixture() else { return };
        let (w, gpu, head) = (&fx.weights, &fx.gpu, &fx.head);
        let (n, chunk, rung) = (600usize, 256usize, 256usize);
        let max_ctx = n + 8;
        let ids = prompt(n);
        let idx_row = laiath_kernels::qwen4exp_indexer::IDX_ROW;
        let mut tiles_hit: Vec<Vec<usize>> = Vec::new();
        let mut tiles_miss: Vec<Vec<usize>> = Vec::new();
        let mut keep: Option<(Session, GpuSessionCache, Qwen4ExpMtpKv, Vec<KvPassCall>)> = None;
        for tile in [None, Some(64usize)] {
            let _t = tile.map(KvFillTileOverride::new);
            // (a)/(b) miss: all calls from 0.
            let (mut s_m, mut gc_m) = fresh(&fx, max_ctx);
            let mut kv_m = new_kv(&fx, &gc_m, max_ctx);
            let (calls_m, _) = hooked_capture(&fx, &mut gc_m, &mut s_m, &mut kv_m, &ids, 0, chunk, None);
            // hit: a first run to the rung, then resumed from it with the carry row.
            let (mut s_h, mut gc_h) = fresh(&fx, max_ctx);
            let mut kv_h = new_kv(&fx, &gc_h, max_ctx);
            let (_c0, h_rung) = hooked_capture(&fx, &mut gc_h, &mut s_h, &mut kv_h, &ids[..rung], 0, chunk, None);
            let (c1, _) = hooked_capture(&fx, &mut gc_h, &mut s_h, &mut kv_h, &ids, rung, chunk, Some(h_rung));
            let (sm, sh) = (kv_state(&kv_m, n), kv_state(&kv_h, n));
            let nd = ndiff_u16(&sm.0[rung * 512..], &sh.0[rung * 512..])
                + ndiff_u16(&sm.1[rung * 512..], &sh.1[rung * 512..])
                + ndiff_u16(&sm.2[rung * idx_row..], &sh.2[rung * idx_row..]);
            assert_eq!(nd, 0, "tile {tile:?}: head rows {rung}..{n} differ between miss and hit ({nd} u16)");
            assert!(sm.0[rung * 512..].iter().any(|&v| v != 0), "control: the miss run wrote no K rows past the rung");
            if tile.is_none() {
                tiles_miss = calls_m.iter().map(|c| fill_tiles(c.ids.len(), fill_tile_rows())).collect();
                tiles_hit = c1.iter().map(|c| fill_tiles(c.ids.len(), fill_tile_rows())).collect();
                keep = Some((s_m, gc_m, kv_m, calls_m));
            }
        }
        let (_session, mut gc, mut kv, calls) = keep.expect("miss run kept");
        let big = calls.iter().find(|c| c.ids.len() == chunk).expect("a 256-row call");
        let small = calls.last().expect("calls");
        let dev = |c: &KvPassCall| (up(gpu, &c.rows), up(gpu, &c.h_prev));
        let pass = |gc: &mut GpuSessionCache, kv: &mut Qwen4ExpMtpKv, c: &KvPassCall, r: &DeviceBuffer<f32>, h: &DeviceBuffer<f32>| {
            kv_draft_pass(w, head, kv, gc, &c.ids, h.as_ptr(), r.as_ptr(), c.call_start, max_ctx, gpu)
        };
        let (rs, hs_) = dev(small);
        let (rb, hb) = dev(big);

        // (c) no allocation inside a pass: the tracker snapshot is unchanged around a warm pass.
        pass(&mut gc, &mut kv, small, &rs, &hs_).expect("warm pass");
        let before = laiath_kernels::vram_tracker::snapshot();
        let ev_before = laiath_kernels::vram_tracker::event_counts();
        pass(&mut gc, &mut kv, small, &rs, &hs_).expect("measured pass");
        let after = laiath_kernels::vram_tracker::snapshot();
        let ev_after = laiath_kernels::vram_tracker::event_counts();
        assert_eq!(before, after, "(c) the pass allocated or freed device memory ({before:?} -> {after:?})");
        assert_eq!(ev_before, ev_after, "(c) the pass made alloc/free events ((alloc, free) {ev_before:?} -> {ev_after:?})");

        // (d) a shrunk row capacity is an Err naming the borrowed rows; the scratch is back.
        let ptrs = scratch_ptrs(&gc);
        {
            let _g = UsizeReset(&KV_FILL_CAP_LIMIT);
            KV_FILL_CAP_LIMIT.store(2, SeqCst);
            let e = pass(&mut gc, &mut kv, small, &rs, &hs_).expect_err("(d) shrunk cap");
            assert!(format!("{e:#}").contains("borrowed rows"), "(d) {e:#}");
        }
        assert_eq!(scratch_ptrs(&gc), ptrs, "(d) scratch not put back");
        // (e) a pf smaller than the tile is an Err naming pf.
        {
            let _g = UsizeReset(&KV_FILL_PF_M_CAP_LIMIT);
            KV_FILL_PF_M_CAP_LIMIT.store(2, SeqCst);
            let e = pass(&mut gc, &mut kv, small, &rs, &hs_).expect_err("(e) small pf");
            assert!(format!("{e:#}").contains("pf"), "(e) {e:#}");
        }
        assert_eq!(scratch_ptrs(&gc), ptrs, "(e) scratch not put back");
        // (f) a forced error after the first tile drains once and puts everything back; so does a panic.
        {
            let _g = U8Reset;
            let d0 = DRAIN_COUNT.load(SeqCst);
            KV_FILL_FAULT.store(1, SeqCst);
            pass(&mut gc, &mut kv, small, &rs, &hs_).expect_err("(f) forced error");
            assert_eq!(DRAIN_COUNT.load(SeqCst) - d0, 1, "(f) drain count after a forced error");
            assert_eq!(scratch_ptrs(&gc), ptrs, "(f) scratch not put back after the error");
            let d1 = DRAIN_COUNT.load(SeqCst);
            KV_FILL_FAULT.store(2, SeqCst);
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pass(&mut gc, &mut kv, small, &rs, &hs_)));
            assert!(r.is_err(), "(f) the panic mode did not panic");
            assert_eq!(DRAIN_COUNT.load(SeqCst) - d1, 1, "(f) drain count after a panic");
            assert_eq!(scratch_ptrs(&gc), ptrs, "(f) scratch / pf / shadows not put back after the panic");
        }
        // (f2) a copy-queue upload with no consumer kernel is drained by the pass.
        let dst = gpu.alloc::<f32>(4096).expect("dst");
        let src = vec![1.0f32; 4096];
        assert_eq!(
            laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, 4096 * 4), 0
        );
        assert!(laiath_kernels::gpu::copy_events_pending(false) >= 1, "(f2) control: no copy event pending before the pass");
        let c0 = DRAIN_COPYQ_COUNT.load(SeqCst);
        pass(&mut gc, &mut kv, small, &rs, &hs_).expect("(f2) pass");
        assert_eq!(DRAIN_COPYQ_COUNT.load(SeqCst) - c0, 1, "(f2) copy-queue drain count");
        assert_eq!(laiath_kernels::gpu::copy_events_pending(false), 0, "(f2) copy events still pending after the pass");

        // (g) 256 rows: the pass is at least 4x faster than the row-wise oracle.
        let t0 = std::time::Instant::now();
        pass(&mut gc, &mut kv, big, &rb, &hb).expect("(g) pass");
        let t_pass_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut kv_o = new_kv(&fx, &gc, max_ctx);
        let t1 = std::time::Instant::now();
        kv_rowwise_oracle(w, head, &mut kv_o, &mut gc, &big.ids, rb.as_ptr(), hb.as_ptr(), big.call_start, gpu).expect("(g) oracle");
        let t_oracle_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert!(t_pass_ms * 4.0 < t_oracle_ms, "(g) pass {t_pass_ms:.1} ms vs oracle {t_oracle_ms:.1} ms");

        // (h) a drain that reports a device fault is an Err with the scratch, pf and shadows back; the next pass is Ok.
        {
            let _g = RcReset;
            let d0 = DRAIN_COUNT.load(SeqCst);
            DRAIN_FORCE_RC.store(-1, SeqCst);
            let e = pass(&mut gc, &mut kv, small, &rs, &hs_).expect_err("(h) drain fault");
            assert!(format!("{e:#}").contains("drain rc=-1"), "(h) {e:#}");
            assert_eq!(DRAIN_COUNT.load(SeqCst) - d0, 1, "(h) drain count");
            assert_eq!(scratch_ptrs(&gc), ptrs, "(h) scratch not put back");
            DRAIN_FORCE_RC.store(0, SeqCst);
        }
        pass(&mut gc, &mut kv, small, &rs, &hs_).expect("(h) the pass after the fault");
        println!(
            "KVFILL partition_ndiff=0 tiles_hit={tiles_hit:?} tiles_miss={tiles_miss:?} alloc_delta=0 guards=ok copyq=1 drain_err=1 t_pass_ms={t_pass_ms:.1} t_oracle_ms={t_oracle_ms:.1}"
        );
    }
}
