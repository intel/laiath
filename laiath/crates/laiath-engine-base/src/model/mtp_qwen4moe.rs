// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Qwen4-35B-A3B (`ModelArch::Qwen4Moe`) MTP state: the Qwen4Moe-owned MTP KV (block 40's raw K/V + indexer pool,
//! contiguous backing with an identity block table) and the MTP scratch skeleton
//! (`Qwen4MoeMtpScratch`: KV + the helper `ScratchBuffers` + MTP row buffers, all sized for m <= 64).
//! WP5 / WP6 / WP7 add the snapshot, the round loop and the engine field to this file later.
//!
//! The paged FA kernels address the pools through `KvSlot`; position `p` lives at row `p` of the pool
//! (`block = p / page`, identity table, `page * KV_STRIDE` words per block), so a position-indexed write by
//! `pos0..pos0 + m` is the whole truncate-on-reject mechanism (plan section 3 step 1).

#![cfg(feature = "sycl")]

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

use crate::model::arch::qwen4moe_kv::idx_pool_elems;
use crate::model::forward::qwen4moe_attn::KvSlot;
use crate::model::forward::qwen4moe_prefill::{hc_low_rank, Qwen4MoePrefillScratch, HC};
use crate::model::scratch::ScratchBuffers;
use crate::model::shared_kv_backing::SharedKvBacking;
use crate::model::weights::ModelWeights;

/// Largest row count of one MTP call (m <= 64 keeps every GEMM / MoE call off the oneDNN arms, DA-21).
pub const MTP_M_MAX: usize = 64;
/// Page size of the MTP KV (a multiple of `KPOOL`).
pub const MTP_PAGE: usize = 64;
/// bf16 words per K / V row (`n_kv * head_dim` = 2 * 256).
pub const KV_STRIDE: usize = 512;

/// DA-23: print each allocation size once (first allocation only).
fn print_alloc_once(flag: &AtomicBool, name: &str, bytes: usize) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("[q4m_mtp] alloc {name} bytes={bytes}");
    }
}

/// MTP KV of block 40: raw K / V (bf16, `KV_STRIDE` words per position) and the indexer pool, with an identity
/// block table (logical block b = physical block b).
pub struct Qwen4MoeMtpKv {
    b: std::sync::Arc<MtpKvBacking>,
    /// Which set's block table this view uses (pages `[set * n_blocks, (set + 1) * n_blocks)`).
    set: usize,
    pub max_ctx: usize,
    pub page: usize,
    /// Paged mode: the head rows live in the engine MTP sub-pool (set by `generate_mtp_qwen4moe` from
    /// `Q4mResume::shared`); `slot()` then returns that slot. `None`: this view's set of the private backing.
    shared: Option<SharedView>,
}

/// The one shared backing of all sets: `n_sets * n_blocks` pages of K / V / indexer
/// rows and one block table per set. Set 0 of a one-set backing is the identity table.
struct MtpKvBacking {
    k: DeviceBuffer<u16>,
    v: DeviceBuffer<u16>,
    idx: DeviceBuffer<u16>,
    /// `n_sets * table_stride` entries; set i's table starts at entry `i * table_stride` (16 B aligned, see
    /// [`mtp_set_tables`]), entry b = page i * n_blocks + b.
    table: DeviceBuffer<i32>,
    n_sets: usize,
    n_blocks: usize,
    table_stride: usize,
}

/// Raw pointers of the shared MTP sub-pool slot (the backing and the cache's `mtp_block_table_dev` outlive the
/// `generate_mtp_qwen4moe` call that sets it and are cleared on its return).
#[derive(Clone, Copy)]
struct SharedView {
    k: *mut u16,
    v: *mut u16,
    idx: *mut u16,
    table: *const i32,
    page: usize,
    rows: i32,
}

// SAFETY: device pointers only; the owning backing and table outlive every use (see `SharedView`).
unsafe impl Send for SharedView {}
unsafe impl Sync for SharedView {}

/// The paged head slot in the engine MTP sub-pool (layer 0) addressed by `table` (the cache's
/// `mtp_block_table_dev`, index-aliased with the trunk blocks).
pub(crate) fn shared_slot<'a>(backing: &'a SharedKvBacking, table: &'a DeviceBuffer<i32>) -> KvSlot<'a> {
    KvSlot::new(
        backing.k_mut_ptr(0), backing.v_mut_ptr(0), backing.k_ptr(0), backing.v_ptr(0),
        backing.idx_mut_ptr(0), backing.idx_ptr(0), table.as_ptr(), backing.page_size,
        (backing.total_blocks * backing.page_size) as i32,
    )
}

/// Host block tables of an `n_sets`-set backing of `n_blocks` pages per set: (per-set table stride in entries,
/// the `n_sets * stride` entries). Set i's table starts at entry `i * stride` and maps logical block b to page
/// `i * n_blocks + b`; the stride is `n_blocks` rounded up to 4 entries so every set's table pointer is 16 B
/// aligned (`laiath_q4m_idx_attn_rows` / `laiath_q4m_kv_idx_write_rows` return -4 on a misaligned session block
/// table). Padding entries repeat the set's last page (never read: positions stay below n_blocks * page).
fn mtp_set_tables(n_blocks: usize, n_sets: usize) -> (usize, Vec<i32>) {
    let stride = n_blocks.div_ceil(4) * 4;
    let mut t = Vec::with_capacity(stride * n_sets);
    for set in 0..n_sets {
        let base = (set * n_blocks) as i32;
        t.extend((0..n_blocks as i32).map(|b| base + b));
        t.extend(std::iter::repeat_n(base + n_blocks as i32 - 1, stride - n_blocks));
    }
    (stride, t)
}

// SAFETY: the buffers are device allocations addressed through raw pointers; only the single driver thread
// touches the MTP state (same invariant as the engine's other scratch), so sharing the Arc is sound.
unsafe impl Sync for MtpKvBacking {}
// SAFETY: same invariant; the draft head shadow is read-only after its build and shared by the sets of a pool.
unsafe impl Sync for crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow {}
unsafe impl Send for crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow {}

impl Qwen4MoeMtpKv {
    /// Device bytes of the KV pools for `max_ctx` (single source for `alloc` and the `kv_fit` gate).
    pub fn bytes_for(max_ctx: usize) -> u64 {
        let n_blocks = max_ctx.div_ceil(MTP_PAGE) as u64;
        2 * n_blocks * (MTP_PAGE * KV_STRIDE) as u64 * 2
            + idx_pool_elems(n_blocks as usize, MTP_PAGE) as u64 * 2
            + n_blocks.div_ceil(4) * 4 * 4
    }

    /// `kv_fit` MTP term: `bytes_for(max_ctx)` of the MTP KV (only when the scratch holding it is allocated
    /// AFTER `weights_live` is read; `lib.rs` allocates it before, so `kv_in_weights_live` is true there and K is
    /// already counted) plus one rollback-snapshot set (`gdn_set_bytes` = one GDN state set, `shadow_bytes` = its
    /// bf16 shadows when the cache holds them, `ple_conv_elems` f32 PLE conv state).
    pub fn gate_bytes(
        max_ctx: usize, kv_in_weights_live: bool, gdn_set_bytes: u64, shadow_bytes: u64, ple_conv_elems: usize,
    ) -> u64 {
        let k = if kv_in_weights_live { 0 } else { Self::bytes_for(max_ctx) };
        k + gdn_set_bytes + shadow_bytes + ple_conv_elems as u64 * 4
    }

    pub fn alloc(gpu: &GpuDevice, max_ctx: usize) -> Result<Self> {
        Ok(Self::alloc_sets(gpu, max_ctx, 1)?.remove(0))
    }

    /// One shared backing of `n_sets` sets; returns one view per set.
    pub fn alloc_sets(gpu: &GpuDevice, max_ctx: usize, n_sets: usize) -> Result<Vec<Self>> {
        anyhow::ensure!(max_ctx > 0, "qwen4moe MTP KV: max_ctx must be > 0");
        anyhow::ensure!(n_sets > 0, "qwen4moe MTP KV: n_sets must be > 0");
        let n_blocks = max_ctx.div_ceil(MTP_PAGE);
        let total_blocks = n_blocks * n_sets;
        let words = total_blocks * MTP_PAGE * KV_STRIDE;
        let idx_words = idx_pool_elems(total_blocks, MTP_PAGE);
        let (table_stride, tables) = mtp_set_tables(n_blocks, n_sets);
        let b = MtpKvBacking {
            k: gpu.alloc::<u16>(words)?,
            v: gpu.alloc::<u16>(words)?,
            idx: gpu.alloc::<u16>(idx_words)?,
            table: gpu.alloc::<i32>(tables.len())?,
            n_sets,
            n_blocks,
            table_stride,
        };
        b.table.copy_from_host(&tables)?;
        let b = std::sync::Arc::new(b);
        let views: Vec<Self> = (0..n_sets)
            .map(|set| Self { b: b.clone(), set, max_ctx, page: MTP_PAGE, shared: None })
            .collect();
        static PRINTED: AtomicBool = AtomicBool::new(false);
        debug_assert!(n_sets > 1 || views[0].bytes() as u64 == Self::bytes_for(max_ctx));
        print_alloc_once(&PRINTED, "mtp_kv", views[0].bytes());
        Ok(views)
    }

    /// RT-181: the backing is sized once at boot. A request the boot size covers is a no-op; a larger one
    /// re-allocates only a one-set backing (old contents dropped, the caller re-prefills) and bails when the
    /// backing is shared by more than one set, so live sets are never re-allocated under.
    pub fn ensure(&mut self, gpu: &GpuDevice, max_ctx: usize) -> Result<()> {
        if self.max_ctx >= max_ctx {
            return Ok(());
        }
        anyhow::ensure!(
            self.b.n_sets == 1,
            "qwen4moe MTP KV: shared backing of {} sets sized for max_ctx {} cannot grow to {max_ctx}",
            self.b.n_sets, self.max_ctx
        );
        gpu.sync();
        *self = Self::alloc(gpu, max_ctx)?;
        Ok(())
    }

    /// A session head KV of the batch engine: no private pools (one-word placeholders), the head rows live in the
    /// engine MTP sub-pool bound later by [`Self::bind_shared_view`].
    pub fn new_shared_only(gpu: &GpuDevice) -> Result<Self> {
        let b = MtpKvBacking {
            k: gpu.alloc::<u16>(1)?,
            v: gpu.alloc::<u16>(1)?,
            idx: gpu.alloc::<u16>(1)?,
            table: gpu.alloc::<i32>(4)?,
            n_sets: 1,
            n_blocks: 0,
            table_stride: 4,
        };
        Ok(Self { b: std::sync::Arc::new(b), set: 0, max_ctx: 0, page: MTP_PAGE, shared: None })
    }

    /// Point this KV at the engine MTP sub-pool slot addressed by `table` (the session cache's
    /// `mtp_block_table_dev`); `max_ctx` = positions the session can hold. Both outlive every use until
    /// [`Self::unbind_shared`] or the next bind.
    pub fn bind_shared_view(&mut self, backing: &SharedKvBacking, table: &DeviceBuffer<i32>, max_ctx: usize) -> Result<()> {
        anyhow::ensure!(
            backing.num_layers >= 1 && backing.kv_stride == KV_STRIDE && !backing.idx.is_empty(),
            "qwen4moe MTP generate: shared MTP pool layers={} stride={} idx={} is not a Qwen4Moe head pool",
            backing.num_layers, backing.kv_stride, backing.idx.len()
        );
        let sl = shared_slot(backing, table);
        self.shared = Some(SharedView {
            k: sl.k_mut, v: sl.v_mut, idx: sl.idx_mut, table: sl.block_table, page: sl.page, rows: sl.pool_rows,
        });
        self.max_ctx = max_ctx;
        Ok(())
    }

    /// Drop the sub-pool binding (the slot is borrowed from one session's cache).
    pub fn unbind_shared(&mut self) {
        self.shared = None;
    }

    /// Device bytes of the three pools and all block tables (the whole shared backing, counted once).
    pub fn bytes(&self) -> usize {
        (self.b.k.len() + self.b.v.len() + self.b.idx.len()) * std::mem::size_of::<u16>()
            + self.b.table.len() * std::mem::size_of::<i32>()
    }

    /// Device pointer of this set's block table.
    pub(crate) fn table_ptr(&self) -> *const i32 {
        // SAFETY: `set < n_sets`, so the offset stays inside the `n_sets * table_stride` table.
        unsafe { self.b.table.as_ptr().add(self.set * self.b.table_stride) }
    }

    /// The FA slot of this KV (WP2 `KvSlot`): raw pointers into the three pools plus this set's block table.
    pub(crate) fn slot(&self) -> KvSlot<'_> {
        if let Some(v) = self.shared {
            return KvSlot::new(v.k, v.v, v.k, v.v, v.idx, v.idx, v.table, v.page, v.rows);
        }
        KvSlot::new(
            self.b.k.as_mut_ptr(), self.b.v.as_mut_ptr(), self.b.k.as_ptr(), self.b.v.as_ptr(),
            self.b.idx.as_mut_ptr(), self.b.idx.as_ptr(), self.table_ptr(), self.page,
            (self.b.k.len().min(self.b.v.len()) / KV_STRIDE) as i32,
        )
    }

    /// Test only: zero the three pools (so unwritten rows compare equal).
    #[cfg(test)]
    pub(crate) fn zero_for_test(&self) -> Result<()> {
        self.b.k.copy_from_host(&vec![0u16; self.b.k.len()])?;
        self.b.v.copy_from_host(&vec![0u16; self.b.v.len()])?;
        self.b.idx.copy_from_host(&vec![0u16; self.b.idx.len()])?;
        Ok(())
    }

    /// Test only: the three pools on the host (K, V, idx).
    #[cfg(test)]
    pub(crate) fn read_back_for_test(&self) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>)> {
        let mut k = vec![0u16; self.b.k.len()];
        let mut v = vec![0u16; self.b.v.len()];
        let mut i = vec![0u16; self.b.idx.len()];
        self.b.k.copy_to_host(&mut k)?;
        self.b.v.copy_to_host(&mut v)?;
        self.b.idx.copy_to_host(&mut i)?;
        Ok((k, v, i))
    }
}

/// MoE scratch of the MTP layer's all-Q5_K route (`forward::qwen4moe_mtp::mtp_moe_q5k`), sized for `MTP_M_MAX`
/// rows: router logits, top-k ids / weights and the per-(token, slot) rows (`MTP_M_MAX * k`), shared-expert rows.
pub struct Qwen4MoeMtpMoeScratch {
    pub(crate) logits: DeviceBuffer<f32>,
    pub(crate) topk_idx: DeviceBuffer<i32>,
    pub(crate) topk_wgt: DeviceBuffer<f32>,
    pub(crate) xrep: DeviceBuffer<f32>,
    pub(crate) gate: DeviceBuffer<f32>,
    pub(crate) up: DeviceBuffer<f32>,
    pub(crate) act: DeviceBuffer<f32>,
    pub(crate) down: DeviceBuffer<f32>,
    pub(crate) sh_gate: DeviceBuffer<f32>,
    pub(crate) sh_up: DeviceBuffer<f32>,
    pub(crate) sh_act: DeviceBuffer<f32>,
    pub(crate) sh_down: DeviceBuffer<f32>,
    pub(crate) sh_scalar: DeviceBuffer<f32>,
    /// Arrival tickets of `laiath_qwen4moe_mtp_moe_q5k` (one u32 per row, zero; every call leaves them zero).
    pub(crate) ctr: DeviceBuffer<u32>,
    dims: (usize, usize, usize, usize),
    /// Row capacity (`MTP_M_MAX` for the solo scratch, `Q4M_BATCH_ROWS_MAX` for [`Q4mShared`]).
    m_rows: usize,
}

impl Qwen4MoeMtpMoeScratch {
    pub fn alloc(gpu: &GpuDevice, n_experts: usize, k: usize, ffn: usize, hidden: usize, m_rows: usize) -> Result<Self> {
        let rows = m_rows * k;
        Ok(Self {
            logits: gpu.alloc::<f32>(m_rows * n_experts)?,
            topk_idx: gpu.alloc::<i32>(rows)?,
            topk_wgt: gpu.alloc::<f32>(rows)?,
            xrep: gpu.alloc::<f32>(rows * hidden)?,
            gate: gpu.alloc::<f32>(rows * ffn)?,
            up: gpu.alloc::<f32>(rows * ffn)?,
            act: gpu.alloc::<f32>(rows * ffn)?,
            down: gpu.alloc::<f32>(rows * hidden)?,
            sh_gate: gpu.alloc::<f32>(m_rows * ffn)?,
            sh_up: gpu.alloc::<f32>(m_rows * ffn)?,
            sh_act: gpu.alloc::<f32>(m_rows * ffn)?,
            sh_down: gpu.alloc::<f32>(m_rows * hidden)?,
            sh_scalar: gpu.alloc::<f32>(m_rows)?,
            ctr: {
                // One arrival ticket per row of laiath_qwen4moe_mtp_moe_q5k (up to MTP_MOE_M_MAX = 80 rows).
                let words = laiath_kernels::qwen4moe::Q4M_MOE_CTR_WORDS.max(m_rows);
                let c = gpu.alloc::<u32>(words)?;
                c.copy_from_host(&vec![0u32; words])?;
                anyhow::ensure!(c.len() == words, "qwen4moe MTP moe scratch: ticket buffer holds {} words, want {words}", c.len());
                c
            },
            dims: (n_experts, k, ffn, hidden),
            m_rows,
        })
    }

    pub fn matches(&self, n_experts: usize, k: usize, ffn: usize, hidden: usize) -> bool {
        self.dims == (n_experts, k, ffn, hidden)
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        let (n_experts, k, ffn, hidden) = self.dims;
        let m = self.m_rows;
        let rows = m * k;
        (m * n_experts + 2 * rows + rows * (2 * hidden + 3 * ffn) + m * (3 * ffn + hidden + 1)
            + self.ctr.len())
            * std::mem::size_of::<f32>()
    }
}

/// Scratch of the MTP forward: the MTP KV, the helper `ScratchBuffers` (every FA / MoE helper takes one; its
/// `qwen4moe_pf` slot holds the hc / MoE row scratch of the MTP layer) and the row buffers of the head input.
/// Everything is sized for `MTP_M_MAX` rows. Separate from the main model's scratch: the prefill hook runs while
/// the main scratch is borrowed.
pub struct Qwen4MoeMtpScratch {
    pub kv: Qwen4MoeMtpKv,
    pub(crate) buf: ScratchBuffers,
    /// `[MTP_M_MAX, hidden]` token embedding rows, then their `enorm` rows.
    pub(crate) emb: DeviceBuffer<f32>,
    pub(crate) en: DeviceBuffer<f32>,
    /// `[4 * MTP_M_MAX, 2 * hidden]` `eh_proj` input rows (RA uses the first `MTP_M_MAX`).
    pub(crate) cat: DeviceBuffer<f32>,
    /// MoE scratch of the MTP layer's all-Q5_K route.
    pub(crate) moe: Qwen4MoeMtpMoeScratch,
    /// Rollback snapshot of the main model's recurrent state (WP5); allocated by `snapshot.ensure`.
    pub snapshot: Qwen4MoeSnapshot,
    /// Per-row verify snapshots (no-replay rollback, the default; `LAIATH_Q4M_MTP_REPLAY=1` keeps `snapshot` +
    /// replay); slots grown by the first verify that needs them.
    pub row_snaps: Qwen4MoeRowSnaps,
    /// Trunk hc rows h_{p-1} at the prefill chunk ends (D4): lets a radix hit make the head rows below its
    /// snapshot exact.
    pub carry: Q4mCarry,
    /// Pinned staging of the draft-call positions + embedding rows (`LAIATH_Q4M_MTP_BATCHED2` upload part),
    /// allocated by the first draft call that takes it.
    pub(crate) pin: Option<laiath_kernels::gpu::HostBuffer>,
    /// Row-scratch bytes computed in `new_with_kv` (the KV backing is counted once by the pool).
    own_bytes: usize,
    /// K-M18: 4-bit shadow of the draft vocabulary subset rows (`None`: Q8_0 subset or full draft head); one
    /// shadow shared by every set of a pool (read-only after the build).
    pub(crate) draft_q4: Option<std::sync::Arc<crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow>>,
    /// `[HC * hidden]` f32: this set's last-row draft stream, written in-queue by a batched draft call with
    /// `DraftStream::Device` and read by the next chain step as `HcIn::Device` (no host round trip).
    pub(crate) draft_stream: DeviceBuffer<f32>,
}

/// Host-only slot-index allocator of the pool: lowest free index first, stable for a request's life.
pub struct SlotAllocator {
    in_use: Vec<bool>,
}

impl SlotAllocator {
    pub fn new(n: usize) -> Self {
        Self { in_use: vec![false; n] }
    }

    pub fn acquire(&mut self) -> Option<usize> {
        let i = self.in_use.iter().position(|u| !*u)?;
        self.in_use[i] = true;
        Some(i)
    }

    /// Releasing a free or out-of-range index is a no-op.
    pub fn release(&mut self, idx: usize) {
        if let Some(u) = self.in_use.get_mut(idx) {
            *u = false;
        }
    }
}

/// `max_concurrent` MTP sets keyed by a stable slot index (D19); the block-40 KV of all sets is one backing.
pub struct Qwen4MoeMtpScratchPool {
    sets: Vec<Qwen4MoeMtpScratch>,
    alloc: SlotAllocator,
}

impl Qwen4MoeMtpScratchPool {
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize, n_sets: usize) -> Result<Self> {
        anyhow::ensure!(n_sets > 0, "qwen4moe MTP scratch pool: n_sets must be > 0");
        let kvs = Qwen4MoeMtpKv::alloc_sets(gpu, max_ctx, n_sets)?;
        let mut sets: Vec<Qwen4MoeMtpScratch> = Vec::with_capacity(n_sets);
        for kv in kvs {
            // The draft head 4-bit shadow is built once (set 0) and shared by every set.
            let q4 = sets.first().map(|s0| s0.draft_q4.clone());
            sets.push(Qwen4MoeMtpScratch::new_with_kv_q4(gpu, weights, kv, q4)?);
        }
        let pool = Self { sets, alloc: SlotAllocator::new(n_sets) };
        eprintln!("[mtp] qwen4moe scratch_pool sets={} bytes={}", pool.n_sets(), pool.bytes());
        Ok(pool)
    }

    pub fn acquire(&mut self) -> Option<usize> {
        self.alloc.acquire()
    }

    pub fn release(&mut self, idx: usize) {
        self.alloc.release(idx);
    }

    pub fn get(&mut self, idx: usize) -> &mut Qwen4MoeMtpScratch {
        &mut self.sets[idx]
    }

    pub fn n_sets(&self) -> usize {
        self.sets.len()
    }

    /// Per-set device pointers of the block tables (set i's pages are `[i * n_blocks, (i + 1) * n_blocks)`).
    pub fn block_tables(&self) -> Vec<*const i32> {
        self.sets.iter().map(|s| s.kv.table_ptr()).collect()
    }

    /// The one KV backing counted once, plus each set's row scratch; lazily grown snapshot / row-snap slots
    /// are excluded (they hold no bytes until the first verify).
    pub fn bytes(&self) -> usize {
        self.sets.first().map_or(0, |s| s.kv.bytes()) + self.sets.iter().map(|s| s.own_bytes).sum::<usize>()
    }
}

/// Borrow of what one MTP-block forward needs: a head KV and the row scratch. The solo path takes it from
/// [`Qwen4MoeMtpScratch::parts`], the batch path from [`Q4mShared::parts`] with the session's own KV.
pub(crate) struct MtpParts<'a> {
    pub(crate) kv: &'a mut Qwen4MoeMtpKv,
    pub(crate) buf: &'a mut ScratchBuffers,
    pub(crate) emb: &'a mut DeviceBuffer<f32>,
    pub(crate) en: &'a mut DeviceBuffer<f32>,
    pub(crate) cat: &'a mut DeviceBuffer<f32>,
    pub(crate) moe: &'a mut Qwen4MoeMtpMoeScratch,
    pub(crate) pin: &'a mut Option<laiath_kernels::gpu::HostBuffer>,
    pub(crate) draft_q4: &'a mut Option<std::sync::Arc<crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow>>,
}

impl MtpParts<'_> {
    /// A shorter-lived borrow of the same parts (for repeated calls).
    pub(crate) fn reborrow(&mut self) -> MtpParts<'_> {
        MtpParts {
            kv: &mut *self.kv, buf: &mut *self.buf, emb: &mut *self.emb, en: &mut *self.en, cat: &mut *self.cat,
            moe: &mut *self.moe, pin: &mut *self.pin, draft_q4: &mut *self.draft_q4,
        }
    }
}

impl Qwen4MoeMtpScratch {
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize) -> Result<Self> {
        let kv = Qwen4MoeMtpKv::alloc(gpu, max_ctx)?;
        Self::new_with_kv(gpu, weights, kv)
    }

    /// One set on an already allocated KV view (the pool allocates one shared backing, then one set per view).
    pub fn new_with_kv(gpu: &GpuDevice, weights: &ModelWeights, kv: Qwen4MoeMtpKv) -> Result<Self> {
        Self::new_with_kv_q4(gpu, weights, kv, None)
    }

    /// [`Self::new_with_kv`] with the draft head shadow of another set (`Some`: shared, not rebuilt; `None`: built).
    fn new_with_kv_q4(
        gpu: &GpuDevice, weights: &ModelWeights, kv: Qwen4MoeMtpKv,
        draft_q4: Option<Option<std::sync::Arc<crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow>>>,
    ) -> Result<Self> {
        let Some(g4) = weights.qwen4moe.as_ref() else {
            anyhow::bail!("qwen4moe MTP scratch: model has no qwen4moe globals");
        };
        let hidden = weights.hidden_size;
        let low_rank = hc_low_rank(weights)?;
        let mut buf = ScratchBuffers::alloc_soa_opt(gpu, MTP_M_MAX, 1, weights, /*allow_fadonor=*/ false, 0)?;
        Qwen4MoePrefillScratch::ensure(&mut buf.qwen4moe_pf, gpu, weights, low_rank, &g4.ple_params, MTP_M_MAX)?;
        let draft_q4 = match draft_q4 {
            Some(shared) => shared,
            None => match g4.mtp.as_ref() {
                Some(head) => crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow::build(gpu, weights, head.special_tail_lo)?
                    .map(std::sync::Arc::new),
                None => None,
            },
        };
        let mut s = Self {
            kv,
            buf,
            emb: gpu.alloc::<f32>(MTP_M_MAX * hidden)?,
            en: gpu.alloc::<f32>(MTP_M_MAX * hidden)?,
            cat: gpu.alloc::<f32>(4 * MTP_M_MAX * 2 * hidden)?,
            moe: Qwen4MoeMtpMoeScratch::alloc(
                gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden, MTP_M_MAX,
            )?,
            snapshot: Qwen4MoeSnapshot::new(),
            row_snaps: Qwen4MoeRowSnaps::new(),
            carry: Q4mCarry::new(),
            pin: None,
            own_bytes: 0,
            draft_q4,
            draft_stream: gpu.alloc::<f32>(HC * hidden)?,
        };
        static PRINTED: AtomicBool = AtomicBool::new(false);
        // Row-proportional part (the hc / MoE scratch formula of the verify print, plus the row buffers);
        // the helper `ScratchBuffers` (64 rows) is not itemised.
        let ps = s.buf.qwen4moe_pf.as_ref().expect("qwen4moe_pf ensured above");
        let per_row = 3 * HC * ps.hidden + 2 * HC + ps.low_rank + 3 * ps.hidden + ps.emb_len + ps.conv_channels + HC;
        let own = (ps.m_cap * per_row + 2 * MTP_M_MAX * hidden + 4 * MTP_M_MAX * 2 * hidden) * std::mem::size_of::<f32>()
            + s.moe.bytes()
            + HC * hidden * std::mem::size_of::<f32>();
        print_alloc_once(&PRINTED, "mtp_scratch", own);
        s.own_bytes = own;
        Ok(s)
    }

    /// The fields `mtp_forward_*` reads and writes, as one borrow (the head KV, the row scratch and the draft head).
    pub(crate) fn parts(&mut self) -> MtpParts<'_> {
        MtpParts {
            kv: &mut self.kv, buf: &mut self.buf, emb: &mut self.emb, en: &mut self.en, cat: &mut self.cat,
            moe: &mut self.moe, pin: &mut self.pin, draft_q4: &mut self.draft_q4,
        }
    }

    /// Allocate on first use; grow the KV when `max_ctx` grows.
    pub fn ensure(slot: &mut Option<Self>, gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize) -> Result<()> {
        match slot {
            Some(s) => s.kv.ensure(gpu, max_ctx),
            None => {
                *slot = Some(Self::new(gpu, weights, max_ctx)?);
                Ok(())
            }
        }
    }
}

use crate::cache::Session;
use crate::model::session_cache::GpuSessionCache;

fn d2d_buf<T: Copy>(op: &str, dst: &DeviceBuffer<T>, src: &DeviceBuffer<T>) -> Result<()> {
    anyhow::ensure!(dst.len() == src.len(), "qwen4moe snapshot {op}: len {} != {}", dst.len(), src.len());
    let rc = unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2d(
            dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, (src.len() * std::mem::size_of::<T>()) as i64,
        )
    };
    anyhow::ensure!(rc == 0, "qwen4moe snapshot {op}: d2d copy rc={rc}");
    Ok(())
}

fn alloc_like<T: Copy>(gpu: &GpuDevice, src: &[DeviceBuffer<T>]) -> Result<Vec<DeviceBuffer<T>>> {
    src.iter().map(|b| Ok(gpu.alloc::<T>(b.len())?)).collect()
}

fn bytes_of<T: Copy>(v: &[DeviceBuffer<T>]) -> usize {
    v.iter().map(|b| b.len() * std::mem::size_of::<T>()).sum()
}

/// Rollback snapshot of every recurrent qwen4moe state (plan section 4 C-SNAP, F-ROLLBACK): the per-GDN-layer state
/// and conv state (f32, plus the bf16 copies when the cache holds them), the PLE conv state, the PLE token history
/// (device-cache carrier and `Session` mirror) and `session.pos`. FA K/V, the indexer pool and the MTP KV are
/// positional (every row a later call reads is rewritten by the replay of the accepted tokens, F-IDX), so they have
/// no snapshot. Buffers are allocated once in `ensure`; `restore` copies into the existing arena-borrowed cache
/// buffers and never frees or reallocates.
pub struct Qwen4MoeSnapshot {
    gdn: Vec<DeviceBuffer<f32>>,
    conv: Vec<DeviceBuffer<f32>>,
    gdn_bf16: Vec<DeviceBuffer<u16>>,
    conv_bf16: Vec<DeviceBuffer<u16>>,
    ple_conv: Option<DeviceBuffer<f32>>,
    ready: bool,
    gc_ple_history: Vec<u32>,
    sess_ple_history: Vec<u32>,
    pos: usize,
    taken: bool,
}

impl Default for Qwen4MoeSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen4MoeSnapshot {
    /// Empty snapshot; `ensure` allocates the buffers on first use.
    pub fn new() -> Self {
        Self {
            gdn: Vec::new(), conv: Vec::new(), gdn_bf16: Vec::new(), conv_bf16: Vec::new(), ple_conv: None,
            ready: false, gc_ple_history: Vec::new(), sess_ple_history: Vec::new(), pos: 0, taken: false,
        }
    }

    /// Device bytes held (0 before `ensure`).
    pub fn bytes(&self) -> usize {
        bytes_of(&self.gdn) + bytes_of(&self.conv) + bytes_of(&self.gdn_bf16) + bytes_of(&self.conv_bf16)
            + self.ple_conv.as_ref().map_or(0, |b| b.len() * std::mem::size_of::<f32>())
    }

    /// Allocate buffers shaped like `gc`'s state (once; a later call checks the shapes still match).
    pub fn ensure(&mut self, gpu: &GpuDevice, gc: &GpuSessionCache) -> Result<()> {
        if self.ready {
            anyhow::ensure!(
                self.gdn.len() == gc.gdn_states.len() && self.conv.len() == gc.gdn_conv_states.len()
                    && self.gdn_bf16.len() == gc.gdn_states_bf16.len() && self.conv_bf16.len() == gc.gdn_conv_states_bf16.len()
                    && self.ple_conv.as_ref().map(|b| b.len()) == gc.ple_conv_state.as_ref().map(|b| b.len()),
                "qwen4moe snapshot: the session cache shape changed after the first ensure"
            );
            return Ok(());
        }
        self.gdn = alloc_like(gpu, &gc.gdn_states)?;
        self.conv = alloc_like(gpu, &gc.gdn_conv_states)?;
        self.gdn_bf16 = alloc_like(gpu, &gc.gdn_states_bf16)?;
        self.conv_bf16 = alloc_like(gpu, &gc.gdn_conv_states_bf16)?;
        self.ple_conv = match gc.ple_conv_state.as_ref() {
            Some(b) => Some(gpu.alloc::<f32>(b.len())?),
            None => None,
        };
        self.ready = true;
        static PRINTED: AtomicBool = AtomicBool::new(false);
        print_alloc_once(&PRINTED, "snapshot", self.bytes());
        Ok(())
    }

    /// Copy the recurrent state and `session.pos` out. Call before the verify that may be rolled back.
    pub fn take(&mut self, gc: &mut GpuSessionCache, session: &Session) -> Result<()> {
        anyhow::ensure!(self.ready, "qwen4moe snapshot: take before ensure");
        gc.flush_gdn_f32_shadow();
        for (d, s) in self.gdn.iter().zip(&gc.gdn_states) { d2d_buf("gdn", d, s)?; }
        for (d, s) in self.conv.iter().zip(&gc.gdn_conv_states) { d2d_buf("gdn conv", d, s)?; }
        for (d, s) in self.gdn_bf16.iter().zip(&gc.gdn_states_bf16) { d2d_buf("gdn bf16", d, s)?; }
        for (d, s) in self.conv_bf16.iter().zip(&gc.gdn_conv_states_bf16) { d2d_buf("gdn conv bf16", d, s)?; }
        if let (Some(d), Some(s)) = (self.ple_conv.as_ref(), gc.ple_conv_state.as_ref()) {
            d2d_buf("ple conv", d, s)?;
        }
        self.gc_ple_history.clear();
        self.gc_ple_history.extend_from_slice(&gc.ple_history);
        self.sess_ple_history.clear();
        self.sess_ple_history.extend_from_slice(&session.ple_history);
        self.pos = session.pos;
        self.taken = true;
        Ok(())
    }

    /// Copy the snapshot back into the live buffers and reset `session.pos` / the PLE histories. The caller then
    /// replays the accepted tokens.
    pub fn restore(&self, gc: &mut GpuSessionCache, session: &mut Session) -> Result<()> {
        anyhow::ensure!(self.taken, "qwen4moe snapshot: restore before take");
        anyhow::ensure!(
            self.gdn.len() == gc.gdn_states.len() && self.conv.len() == gc.gdn_conv_states.len()
                && self.gdn_bf16.len() == gc.gdn_states_bf16.len() && self.conv_bf16.len() == gc.gdn_conv_states_bf16.len(),
            "qwen4moe snapshot: restore into a cache of a different shape"
        );
        for (d, s) in gc.gdn_states.iter().zip(&self.gdn) { d2d_buf("gdn", d, s)?; }
        for (d, s) in gc.gdn_conv_states.iter().zip(&self.conv) { d2d_buf("gdn conv", d, s)?; }
        for (d, s) in gc.gdn_states_bf16.iter().zip(&self.gdn_bf16) { d2d_buf("gdn bf16", d, s)?; }
        for (d, s) in gc.gdn_conv_states_bf16.iter().zip(&self.conv_bf16) { d2d_buf("gdn conv bf16", d, s)?; }
        if let (Some(d), Some(s)) = (gc.ple_conv_state.as_ref(), self.ple_conv.as_ref()) {
            d2d_buf("ple conv", d, s)?;
        }
        gc.ple_history.clear();
        gc.ple_history.extend_from_slice(&self.gc_ple_history);
        session.ple_history.clear();
        session.ple_history.extend_from_slice(&self.sess_ple_history);
        session.pos = self.pos;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------------------------
// WP6: the speculative round loop (C-LOOP). The host logic is `mtp_qwen4moe_policy::run_rounds`; this is its GPU
// model (C-MTPFWD + C-VERIFY + C-SNAP) and the MTP-hooked prefill.
// ---------------------------------------------------------------------------------------------------------------

use crate::model::arch::qwen4moe_mtp::Qwen4MoeMtpHead;
use crate::model::arch::qwen4moe_ple::PLE_N_HEADS;
use crate::model::forward::qwen4moe_mtp::{mtp_forward_qwen4moe_at, mtp_forward_qwen4moe_parts, HcIn, HeadPos, MtpNeed, B2};
use crate::model::forward::qwen4moe_prefill::{prefill_qwen4moe_with, ChunkRows};
use crate::model::forward::qwen4moe_verify::{verify_qwen4moe_snap_rows, Qwen4MoeRowSnaps, VERIFY_M_MAX};
use crate::model::logits_dump::{LogitsDump, Phase};
pub use crate::model::mtp_qwen4moe_policy::{MtpRunStats, Q4mCarry};
use crate::model::mtp_qwen4moe_policy::prefix_hash;
use crate::model::mtp_qwen4moe_policy::{
    emit_one, host_chain_drafts, run_rounds, Emit, Finish, HostDraftChain, Q4mSpecModel, SampledPicker, K_MAX,
};

const WIDE_F32: usize = std::mem::size_of::<f32>();

/// Device f32 rows to host.
fn d2h_rows(ptr: *const f32, n: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n];
    unsafe {
        laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * WIDE_F32) as i64);
    }
    v
}

/// `LAIATH_Q4M_MTP_REPLAY=1`: roll a reject back by snapshot + replay of the accepted tokens (the pre-round-2
/// route) instead of the per-row verify snapshots.
fn replay_forced() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LAIATH_Q4M_MTP_REPLAY").ok().as_deref() == Some("1"))
}

/// M-3 request counters read by the engine at request end (`take_mtp_ple_counters`): PLE collect wait inside the
/// round loop, rows replayed after a reject and the SSD cache misses those replay calls caused.
static MTP_PLE_WAIT_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MTP_REPLAY_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MTP_REPLAY_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(ple_wait_us, replay_rows, replay_misses)` of the last MTP request; resets them.
pub fn take_mtp_ple_counters() -> (u64, u64, u64) {
    (
        MTP_PLE_WAIT_US.swap(0, Ordering::Relaxed),
        MTP_REPLAY_ROWS.swap(0, Ordering::Relaxed),
        MTP_REPLAY_MISSES.swap(0, Ordering::Relaxed),
    )
}

/// D32 path counter: 1-id verify rounds that took the snapshot (decode-order) path in the last MTP request.
static MTP_SNAP1_ROUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 1-id snapshot verify rounds of the last MTP request; resets it.
pub fn take_mtp_snap1_rounds() -> u64 {
    MTP_SNAP1_ROUNDS.swap(0, Ordering::Relaxed)
}

/// Push `tok` and keep the last `keep` tokens (same rule as `Session::ple_history_push`).
fn warm_push_keep(hist: &mut Vec<u32>, tok: u32, keep: usize) {
    hist.push(tok);
    if hist.len() > keep {
        let drop = hist.len() - keep;
        hist.drain(..drop);
    }
}

/// GPU implementation of the round loop's model: trunk (verify + snapshot / replay) and the MTP head.
struct GpuSpec<'a> {
    weights: &'a ModelWeights,
    head: &'a Qwen4MoeMtpHead,
    gpu: &'a GpuDevice,
    gc: &'a mut GpuSessionCache,
    session: &'a mut Session,
    sc: &'a mut Qwen4MoeMtpScratch,
    wide: usize,
    vocab: usize,
    /// Positions available to the trunk and the MTP KV.
    max_ctx: usize,
    /// Host `h` rows of the last verify / replay (`[rows, wide]`); the next catch-up batch uses the first
    /// `feed.len()` of them. After the prefill: the single row `h_{P-1}`.
    hc_rows: Vec<f32>,
    /// MTP layer output stream of the last row of the last draft call, and the position the next chained token sits at.
    chain_stream: Vec<f32>,
    chain_pos: usize,
    /// `session.pos` before the last verify (the replay target).
    pre_pos: usize,
    /// Rollback without replay: the last verify filled `sc.row_snaps`; the PLE histories before it (device-cache
    /// carrier, `Session` mirror) are kept here and rebuilt with the accepted tokens on a reject.
    no_replay: bool,
    pre_gc_ple: Vec<u32>,
    pre_sess_ple: Vec<u32>,
    want_logits: bool,
    verify_logits: Option<Vec<f32>>,
    dump: Option<&'a LogitsDump>,
    prompt_len: usize,
    committed: usize,
    /// Ids of the last verify (`[pending, drafts..]`) and how many of them are in the trunk now (`ids.len()` after
    /// the verify, `accepted.len()` after a rollback).
    last_ids: Vec<u32>,
    kept: usize,
    err: Option<anyhow::Error>,
    /// Sampled request: draws the verify targets on the device; `None` = greedy (the device argmax).
    picker: Option<SampledPicker>,
    /// Sampled request without host logits: the device logits rows of the last verify (`VERIFY_M_MAX` rows of
    /// `vocab`, allocated at the first sampled verify), which the picker draws from in place.
    rows_dev: Option<laiath_kernels::gpu::DeviceBuffer<f32>>,
    /// `LAIATH_Q4M_MTP_BATCHED2` parts (`dev`, `ple` used here).
    b2: B2,
    /// b2.dev: device `h` rows of the last verify / replay (the verify scratch's stream, valid until the next
    /// verify); `None` = use the host `hc_rows` (after the prefill).
    hc_dev: Option<*const f32>,
    /// b2.dev: device stream row of the last draft call's last row (the MTP scratch, valid until the next call).
    chain_dev: Option<*const f32>,
    /// b2.ple: row-id sender of the PLE warm worker, and the PLE history the next verify's next token follows.
    warm: Option<std::sync::mpsc::Sender<Vec<[i32; PLE_N_HEADS]>>>,
    /// Host PLE history the next draft's verify row will see (local copy for warm ids; never written back).
    warm_hist: Vec<u32>,
}

impl GpuSpec<'_> {
    /// The SSD PLE prefetcher and params when a warm is useful (SSD source + async worker).
    fn warm_target(&self) -> Option<(&crate::model::arch::qwen4moe_ple::PlePrefetcher, &crate::model::arch::qwen4moe_ple::PleParams)> {
        let g4 = self.weights.qwen4moe.as_ref()?;
        let pf = g4.ple_prefetch.as_ref().filter(|p| p.is_async() && p.is_ssd())?;
        Some((pf, &g4.ple_params))
    }

    /// Warm the rows of `tok` seen after `hist` (same id rule as `ple_chunk_row_ids`).
    fn warm_tok(&self, hist: &[u32], tok: u32) {
        if let Some((pf, pp)) = self.warm_target() {
            let mut h = hist.to_vec();
            h.push(tok);
            pf.warm(vec![crate::model::arch::qwen4moe_ple::ple_row_ids(&h, pp)]);
        }
    }

    /// Start a round's draft history: the session history plus the pending token (verify row 0's predecessor).
    fn warm_begin(&mut self, pending: u32) {
        let Some(keep) = self.warm_target().map(|(_, pp)| pp.ngram_size - 1) else { return };
        self.warm_hist.clear();
        self.warm_hist.extend_from_slice(&self.session.ple_history);
        warm_push_keep(&mut self.warm_hist, pending, keep);
    }

    /// Warm a fresh draft token's rows, then extend the draft history by it.
    fn warm_draft(&mut self, d: u32) {
        let Some(keep) = self.warm_target().map(|(_, pp)| pp.ngram_size - 1) else { return };
        let hist = std::mem::take(&mut self.warm_hist);
        self.warm_tok(&hist, d);
        self.warm_hist = hist;
        warm_push_keep(&mut self.warm_hist, d, keep);
    }

    fn fail(&mut self, e: anyhow::Error) {
        if self.err.is_none() {
            self.err = Some(e);
        }
    }

    fn draft_call(&mut self, h: HcIn<'_>, ids: &[u32], pos0: usize) -> Result<u32> {
        // Shared head pool: the head rows ride the trunk block table, which must already cover the rows
        // (the first draft row of a round can sit past the last verified position).
        let last = pos0 + ids.len() - 1;
        if self.sc.kv.shared.is_some() && last < self.max_ctx {
            self.gc.ensure_paged_block_capacity_self(last)?;
        }
        let head_pos = HeadPos::Flat { delta: self.session.mrope_position_delta };
        let out = mtp_forward_qwen4moe_at(self.weights, self.head, self.sc, h, ids, pos0, head_pos, MtpNeed::Draft { logits: false }, self.gpu)?;
        let m = ids.len();
        let last = unsafe { out.hc_out.add((m - 1) * self.wide) };
        if self.b2.dev {
            // The next (chained) call copies this row in-queue before it writes the scratch.
            self.chain_dev = Some(last);
        } else {
            // Copy the last row's stream out: the next call writes the scratch the pointer addresses.
            self.chain_stream = d2h_rows(last, self.wide);
        }
        let d = out.argmax.ok_or_else(|| anyhow::anyhow!("qwen4moe MTP draft call returned no argmax"))?;
        self.warm_token(d);
        Ok(d)
    }

    /// b2.ple: post the PLE row ids of `tok` (the next token of the coming verify) to the warm worker and advance
    /// the warm history.
    fn warm_token(&mut self, tok: u32) {
        let (Some(tx), Some(g4)) = (self.warm.as_ref(), self.weights.qwen4moe.as_ref()) else { return };
        let p = &g4.ple_params;
        let mut h = self.warm_hist.clone();
        h.push(tok);
        let ids = crate::model::arch::qwen4moe_ple::ple_row_ids(&h, p);
        crate::model::forward::qwen4moe_prefill::push_keep(&mut self.warm_hist, tok, p.ngram_size.saturating_sub(1));
        let _ = tx.send(vec![ids]);
    }

    /// Head KV rows of `ids` at `pos0..` from the trunk hc rows `h` (no draft read).
    fn kv_only(&mut self, h: HcIn<'_>, ids: &[u32], pos0: usize) -> Result<()> {
        let last = pos0 + ids.len() - 1;
        if self.sc.kv.shared.is_some() && last < self.max_ctx {
            self.gc.ensure_paged_block_capacity_self(last)?;
        }
        let head_pos = HeadPos::Flat { delta: self.session.mrope_position_delta };
        mtp_forward_qwen4moe_at(self.weights, self.head, self.sc, h, ids, pos0, head_pos, MtpNeed::KvOnly, self.gpu)?;
        Ok(())
    }

    /// Head KV rows of `ids` at `pos0..` from the first `ids.len()` trunk hc rows of the last verify (the device
    /// stream with b2.dev, else the host `hc_rows`).
    fn kv_only_rows(&mut self, ids: &[u32], pos0: usize) -> Result<()> {
        match self.hc_dev {
            Some(p) => self.kv_only(HcIn::Device(p), ids, pos0),
            None => {
                let h = self.hc_rows[..ids.len() * self.wide].to_vec();
                self.kv_only(HcIn::Host(&h), ids, pos0)
            }
        }
    }

    /// Trunk hc row `i` of the last verify (device stream with b2.dev, else the host `hc_rows`).
    fn hc_row(&self, i: usize) -> Vec<f32> {
        match self.hc_dev {
            Some(p) => d2h_rows(unsafe { p.add(i * self.wide) }, self.wide),
            None => self.hc_rows[i * self.wide..(i + 1) * self.wide].to_vec(),
        }
    }

    /// Decode end: the trunk holds exactly F = session.pos tokens (the last round settled it). Flush the head rows
    /// of the tokens the last round committed (the next round's catch-up would have written them) and put the
    /// carry row h_{F-1}. Returns F.
    fn decode_end(
        &mut self, rounds: usize, prompt: &[u32], emitted: &[u32], is_stop: &dyn Fn(u32) -> bool, carry_puts: bool,
    ) -> Result<usize> {
        let p = prompt.len();
        let f = self.session.pos;
        anyhow::ensure!(f >= p && f - p <= emitted.len(), "qwen4moe MTP decode end: F={f} P={p} emitted={}", emitted.len());
        let committed_gen = &emitted[..f - p];
        anyhow::ensure!(!committed_gen.iter().any(|&t| is_stop(t)), "qwen4moe MTP decode end: a stop id is inside the committed key");
        if rounds > 0 {
            let (kept, pre) = (self.kept, self.pre_pos);
            anyhow::ensure!(pre + kept == f, "qwen4moe MTP decode end: pre {pre} + kept {kept} != F {f}");
            if kept > 1 && self.sc.kv.shared.is_some() {
                let ids = self.last_ids[1..kept].to_vec();
                self.kv_only_rows(&ids, pre + 1)?;
            }
            if carry_puts {
                let row = self.hc_row(kept - 1);
                let mut key: Vec<u32> = Vec::with_capacity(f);
                key.extend_from_slice(prompt);
                key.extend_from_slice(committed_gen);
                self.sc.carry.put(prefix_hash(&key), f, row);
            }
        }
        Ok(f)
    }

    fn verify_call(&mut self, ids: &[u32], want_logits: bool, snaps: bool) -> Result<Vec<u32>> {
        let end = self.session.pos + ids.len();
        anyhow::ensure!(end <= self.max_ctx, "qwen4moe verify: {end} positions exceed max_ctx {}", self.max_ctx);
        self.gc.ensure_paged_block_capacity_self(end - 1)?;
        let sn = if snaps { Some(&self.sc.row_snaps) } else { None };
        let dev = self.b2.dev;
        // A sampled verify without host logits leaves its logits rows on the device for the picker.
        if self.picker.is_some() && !want_logits && self.rows_dev.is_none() {
            self.rows_dev = Some(self.gpu.alloc::<f32>(VERIFY_M_MAX * self.vocab)?);
        }
        let rows = if self.picker.is_some() && !want_logits { self.rows_dev.as_ref() } else { None };
        let out = verify_qwen4moe_snap_rows(self.weights, ids, self.session, self.gpu, self.gc, want_logits, !dev, sn, rows)?;
        if dev {
            // The verify's stream rows stay in its scratch (`gc.chunked_scratch`) until the next verify.
            let p = self.gc.chunked_scratch.as_ref().and_then(|b| b.qwen4moe_pf.as_ref()).map(|s| s.res.as_ptr());
            self.hc_dev = Some(p.ok_or_else(|| anyhow::anyhow!("qwen4moe verify left no chunked scratch stream"))?);
        } else {
            self.hc_rows = out.hc_rows.ok_or_else(|| anyhow::anyhow!("qwen4moe verify returned no hc rows"))?;
        }
        if want_logits {
            self.verify_logits = out.logits;
        }
        Ok(out.argmax)
    }

    fn do_verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        // D32: a 1-id round takes the snapshot (decode-order) path the batch row n_s = 1 takes, when an FA one-row arm is on.
        let snap1_on = (crate::model::forward::qwen4moe_attn::verify_fa_do()
            && crate::model::forward::qwen4moe_attn::fa_glue_fused_on())
            || crate::model::forward::qwen4moe_prefill::verify_fa_ar();
        self.no_replay = !replay_forced() && (ids.len() > 1 || snap1_on);
        // K-M14 lazy GDN commit: a previous verify with every row kept takes its final state now; a verify that is
        // not a snapshot verify reads the live states directly, so the pending log rows are applied first.
        self.sc.row_snaps.resolve_open(self.gc)?;
        if !self.no_replay || ids.len() == 1 {
            // A 1-id snapshot round opens no lazy verify (the GDN arm runs the AR decode pair): materialize first.
            self.sc.row_snaps.materialize(self.gc)?;
        }
        if self.no_replay {
            // The verify keeps the state after every row but the last (rows 0..m-1 are the rollback targets).
            self.sc.row_snaps.ensure(self.gpu, self.gc, (ids.len() - 1).max(1))?;
            crate::model::forward::qwen4moe::ple_history_sync(&self.gc.ple_history, &mut self.session.ple_history);
            self.pre_gc_ple.clone_from(&self.gc.ple_history);
            self.pre_sess_ple.clone_from(&self.session.ple_history);
        } else if ids.len() > 1 {
            // A reject is possible only when drafts ride along: snapshot first (`ensure` is lazy, WP5).
            self.sc.snapshot.ensure(self.gpu, self.gc)?;
            self.sc.snapshot.take(self.gc, self.session)?;
        }
        self.pre_pos = self.session.pos;
        self.last_ids.clear();
        self.last_ids.extend_from_slice(ids);
        self.kept = ids.len();
        let keep = self.warm_target().map(|(_, pp)| pp.ngram_size - 1);
        let pre_hist = if keep.is_some() { self.session.ple_history.clone() } else { Vec::new() };
        let argmax = self.verify_call(ids, self.want_logits, self.no_replay)?;
        if ids.len() == 1 && self.no_replay {
            MTP_SNAP1_ROUNDS.fetch_add(1, Ordering::Relaxed);
        }
        // Sampled request: the targets are device draws from the verify rows, not the argmax.
        let targets = self.sampled_targets(ids)?.unwrap_or(argmax);
        // The accept is known from the target rows (leading draft matches); warm the bonus token's rows now so the
        // next round's verify (and a replay) find them cached. Advisory: stop / length truncation is ignored.
        if let Some(keep) = keep {
            let a = (0..ids.len() - 1).take_while(|&j| ids[j + 1] == targets[j]).count();
            let mut hist = pre_hist;
            for &t in &ids[..=a] {
                warm_push_keep(&mut hist, t, keep);
            }
            self.warm_tok(&hist, targets[a]);
        }
        Ok(targets)
    }

    /// The verify targets of a sampled request: the picker draws them on the device from the `ids.len()` logits rows
    /// of the verify just run, in place in `rows_dev`, or from a device copy of the host rows when the verify also
    /// returned them (logits dump). `None` for a greedy request.
    fn sampled_targets(&mut self, ids: &[u32]) -> Result<Option<Vec<u32>>> {
        let Some(picker) = self.picker.as_mut() else { return Ok(None) };
        let (m, vocab) = (ids.len(), self.vocab);
        // `committed` = tokens emitted so far, the pending one included: the generated index of row 0.
        let emitted = self.committed;
        if let Some(rows) = self.verify_logits.as_deref() {
            let rows = rows
                .get(..m * vocab)
                .ok_or_else(|| anyhow::anyhow!("qwen4moe sampled verify: the verify returned no {m} rows of {vocab}"))?;
            let dev = crate::spec_decode::verify_rows::upload_rows(self.gpu, rows)?;
            return picker.pick_device(self.gpu, dev.as_ptr(), vocab, &ids[1..], emitted).map(Some);
        }
        let rows = self
            .rows_dev
            .as_ref()
            .filter(|r| r.len() >= m * vocab)
            .ok_or_else(|| anyhow::anyhow!("qwen4moe sampled verify: the verify left no {m} device rows of {vocab}"))?;
        picker.pick_device(self.gpu, rows.as_ptr(), vocab, &ids[1..], emitted).map(Some)
    }

    fn do_replay(&mut self, accepted: &[u32]) -> Result<()> {
        if self.no_replay {
            // Keep rows 0..a (a = accepted.len() - 1): copy the state after row a back, rewind the position and
            // rebuild the PLE histories from the pre-verify ones. The `hc_rows` of the verify stay; the next
            // catch-up batch reads its first `accepted.len()` rows (the same positions a replay would recompute).
            let a = accepted.len() - 1;
            self.sc.row_snaps.restore(a, self.gc)?;
            let keep = self.weights.qwen4moe.as_ref().map_or(0, |g| g.ple_params.ngram_size.saturating_sub(1));
            let (mut gh, mut sh) = (self.pre_gc_ple.clone(), self.pre_sess_ple.clone());
            for &t in accepted {
                crate::model::forward::qwen4moe_prefill::push_keep(&mut gh, t, keep);
                crate::model::forward::qwen4moe_prefill::push_keep(&mut sh, t, keep);
            }
            self.gc.ple_history = gh;
            self.session.ple_history = sh;
            self.session.pos = self.pre_pos + accepted.len();
            self.kept = accepted.len();
            return Ok(());
        }
        self.sc.snapshot.restore(self.gc, self.session)?;
        anyhow::ensure!(self.session.pos == self.pre_pos, "qwen4moe restore left session.pos {} != {}", self.session.pos, self.pre_pos);
        let miss0 = self.weights.qwen4moe.as_ref().and_then(|g| g.ple_prefetch.as_ref()).map(|p| p.ssd_miss_count());
        self.verify_call(accepted, false, false)?;
        MTP_REPLAY_ROWS.fetch_add(accepted.len() as u64, Ordering::Relaxed);
        if let (Some(m0), Some(pf)) = (miss0, self.weights.qwen4moe.as_ref().and_then(|g| g.ple_prefetch.as_ref())) {
            MTP_REPLAY_MISSES.fetch_add(pf.ssd_miss_count().saturating_sub(m0), Ordering::Relaxed);
        }
        self.kept = accepted.len();
        Ok(())
    }
}

impl HostDraftChain for GpuSpec<'_> {
    fn mtp_batch(&mut self, toks: &[u32]) -> u32 {
        let (q, len) = (self.session.pos, toks.len());
        if self.warm.is_some() {
            // The coming verify starts with the last token of the batch, after the (synced) session PLE history.
            self.warm_hist.clone_from(&self.session.ple_history);
            crate::model::forward::qwen4moe::ple_history_sync(&self.gc.ple_history, &mut self.warm_hist);
            if let Some(&t) = toks.last() {
                self.warm_token(t);
            }
        }
        self.chain_pos = q + 1;
        let host;
        let h = match self.hc_dev {
            Some(p) => HcIn::Device(p),
            None => {
                host = self.hc_rows[..len * self.wide].to_vec();
                HcIn::Host(&host)
            }
        };
        if let Some(&pending) = toks.last() {
            self.warm_begin(pending);
        }
        match self.draft_call(h, toks, q + 1 - len) {
            Ok(d) => {
                self.warm_draft(d);
                d
            }
            Err(e) => {
                self.fail(e);
                0
            }
        }
    }

    fn mtp_chain(&mut self, tok: u32) -> u32 {
        let host = std::mem::take(&mut self.chain_stream);
        let h = match self.chain_dev.take() {
            Some(p) => HcIn::Device(p),
            None => HcIn::Host(&host),
        };
        let pos = self.chain_pos;
        self.chain_pos += 1;
        match self.draft_call(h, &[tok], pos) {
            Ok(d) => {
                self.warm_draft(d);
                d
            }
            Err(e) => {
                self.fail(e);
                0
            }
        }
    }
}

impl Q4mSpecModel for GpuSpec<'_> {
    fn room(&self) -> usize {
        if self.err.is_some() {
            return 0;
        }
        self.max_ctx.saturating_sub(self.session.pos)
    }

    fn mtp_drafts(&mut self, feed: &[u32], k: usize) -> Vec<u32> {
        host_chain_drafts(self, feed, k)
    }

    fn verify(&mut self, ids: &[u32]) -> Vec<u32> {
        match self.do_verify(ids) {
            Ok(a) => a,
            Err(e) => {
                self.fail(e);
                vec![0; ids.len()]
            }
        }
    }

    fn rollback_replay(&mut self, accepted: &[u32]) {
        if let Err(e) = self.do_replay(accepted) {
            self.fail(e);
        }
    }

    /// C-LOGITS: one Decode row per committed token from its verify row (`pos` = the last consumed position).
    fn on_emit(&mut self, row: usize, tok: u32) {
        if let Some(d) = self.dump {
            let pos = (self.prompt_len + self.committed).saturating_sub(1);
            let r: &[f32] = match self.verify_logits.as_deref() {
                Some(l) if (row + 1) * self.vocab <= l.len() => &l[row * self.vocab..(row + 1) * self.vocab],
                _ => &[],
            };
            d.write_row(Phase::Decode, 0, pos, r, tok);
        }
        if let Some(p) = self.picker.as_mut() {
            p.push(tok);
        }
        self.committed += 1;
    }

    fn catch_up(&mut self, toks: &[u32]) {
        let (q, len) = (self.session.pos, toks.len());
        if let Err(e) = self.kv_only_rows(toks, q + 1 - len) {
            self.fail(e);
        }
    }

    /// Decode end: keep the first `keep` ids of the last verify; the rest is rolled back (the existing rollback).
    fn settle(&mut self, keep: usize) {
        if self.err.is_some() || keep >= self.last_ids.len() {
            return;
        }
        let ids = self.last_ids[..keep].to_vec();
        if let Err(e) = self.do_replay(&ids) {
            self.fail(e);
        }
    }

    fn failed(&self) -> bool {
        self.err.is_some()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// cb_spec (WP5b): the scheduler-driven MTP route. Helpers the engine's step functions call: the pre-verify capture
// and the no-replay rollback of ONE session (the solo `do_verify` / `do_replay` recipe), and the prompt-time MTP KV
// tap of the scheduler prefill (the solo prefill hook of `generate_mtp_qwen4moe`, installed per chunk by the driver).
// ---------------------------------------------------------------------------------------------------------------

/// PLE token histories and position of one session before a verify; the rollback rebuilds the histories from them.
pub struct Q4mPreVerify {
    gc_ple: Vec<u32>,
    sess_ple: Vec<u32>,
    pos: usize,
}

/// Capture [`Q4mPreVerify`] (call right before the verify; syncs the session PLE history with the cache carrier).
pub fn q4m_pre_verify(gc: &GpuSessionCache, session: &mut Session) -> Q4mPreVerify {
    crate::model::forward::qwen4moe::ple_history_sync(&gc.ple_history, &mut session.ple_history);
    Q4mPreVerify { gc_ple: gc.ple_history.clone(), sess_ple: session.ple_history.clone(), pos: session.pos }
}

/// No-replay rollback of one session after a verify of `[pending, drafts..]` that kept `accepted` = pending plus the
/// accepted drafts (`accepted.len() = a + 1`): slot `a` of the per-row snapshots becomes the live recurrent state
/// (`Qwen4MoeRowSnaps::restore`, one multi-copy launch in flip mode), the PLE histories are rebuilt from the
/// pre-verify ones and `session.pos = pre.pos + accepted.len()`. The verify's `hc_rows` stay valid for the next catch-up.
pub fn q4m_rollback_session(
    weights: &ModelWeights,
    snaps: &mut Qwen4MoeRowSnaps,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    pre: &Q4mPreVerify,
    accepted: &[u32],
) -> Result<()> {
    anyhow::ensure!(!accepted.is_empty(), "qwen4moe rollback: no accepted rows");
    snaps.restore(accepted.len() - 1, gc)?;
    let keep = weights.qwen4moe.as_ref().map_or(0, |g| g.ple_params.ngram_size.saturating_sub(1));
    let (mut gh, mut sh) = (pre.gc_ple.clone(), pre.sess_ple.clone());
    for &t in accepted {
        crate::model::forward::qwen4moe_prefill::push_keep(&mut gh, t, keep);
        crate::model::forward::qwen4moe_prefill::push_keep(&mut sh, t, keep);
    }
    gc.ple_history = gh;
    session.ple_history = sh;
    session.pos = pre.pos + accepted.len();
    Ok(())
}

/// Per-chunk MTP KV fill of a scheduler prefill: `prefill_qwen4moe` runs its hook through this tap while one is
/// installed on the thread. Row `r` of a slice pairs `h_{pos0 + r - 1}` with `e(t_{pos0 + r})`; position 0 pairs zeros.
struct Q4mPrefillTap {
    sc: *mut Qwen4MoeMtpScratch,
    next_pos: usize,
    h_prev: Vec<f32>,
}

thread_local! {
    static Q4M_PREFILL_TAP: std::cell::RefCell<Option<Q4mPrefillTap>> = const { std::cell::RefCell::new(None) };
}

/// Install the tap for the next prefill chunk(s) of one slot: `sc` = the slot's MTP set, `next_pos` = the first
/// position the MTP KV still lacks (a chunk that starts elsewhere fails), `h_prev` = `h_{next_pos - 1}` (empty = zeros).
///
/// # Safety
/// `sc` must stay valid and unaliased until [`q4m_prefill_tap_clear`] (the driver thread owns the pool).
pub unsafe fn q4m_prefill_tap_install(sc: *mut Qwen4MoeMtpScratch, next_pos: usize, h_prev: Vec<f32>) {
    Q4M_PREFILL_TAP.with(|t| *t.borrow_mut() = Some(Q4mPrefillTap { sc, next_pos, h_prev }));
}

/// Remove the tap (idempotent).
pub fn q4m_prefill_tap_clear() {
    Q4M_PREFILL_TAP.with(|t| *t.borrow_mut() = None);
}

/// `(next_pos, h_prev)` of the installed tap: the MTP KV is filled up to `next_pos` and `h_prev` is the last row's stream.
pub fn q4m_prefill_tap_state() -> Option<(usize, Vec<f32>)> {
    Q4M_PREFILL_TAP.with(|t| t.borrow().as_ref().map(|x| (x.next_pos, x.h_prev.clone())))
}

pub(crate) fn q4m_prefill_tap_active() -> bool {
    Q4M_PREFILL_TAP.with(|t| t.borrow().is_some())
}

/// A tap slice must start where the head KV ends: a resumed (radix) or skipped chunk is an error. A visual prompt
/// therefore prefills cold (`start_pos` 0, tap `next_pos` 0).
pub(crate) fn tap_chunk_start_ok(c_pos0: usize, next_pos: usize) -> Result<()> {
    anyhow::ensure!(
        c_pos0 == next_pos,
        "qwen4moe MTP prefill tap: slice at {} but the MTP KV is filled to {} (a skipped chunk)", c_pos0, next_pos
    );
    Ok(())
}

/// The tap's hook body for one prefill slice.
pub(crate) fn q4m_prefill_tap_run(weights: &ModelWeights, gpu: &GpuDevice, c: &ChunkRows<'_>) -> Result<()> {
    Q4M_PREFILL_TAP.with(|t| {
        let mut g = t.borrow_mut();
        let Some(tap) = g.as_mut() else { return Ok(()) };
        tap_chunk_start_ok(c.pos0, tap.next_pos)?;
        let head = weights
            .qwen4moe
            .as_ref()
            .and_then(|g4| g4.mtp.as_ref())
            .ok_or_else(|| anyhow::anyhow!("qwen4moe MTP prefill tap: no MTP head loaded"))?;
        let wide = crate::model::forward::qwen4moe_prefill::HC * weights.hidden_size;
        if tap.h_prev.len() != wide {
            tap.h_prev = vec![0.0f32; wide];
        }
        let rows = d2h_rows(c.hc_rows, c.m * wide);
        let mut h = Vec::with_capacity(c.m * wide);
        h.extend_from_slice(&tap.h_prev);
        h.extend_from_slice(&rows[..(c.m - 1) * wide]);
        // SAFETY: `q4m_prefill_tap_install` contract (driver thread, one set per slot).
        let sc = unsafe { &mut *tap.sc };
        let head_pos = c.pos_rows.map_or(HeadPos::Flat { delta: 0 }, HeadPos::Rows);
        mtp_forward_qwen4moe_at(weights, head, sc, HcIn::Host(&h), c.ids, c.pos0, head_pos, MtpNeed::KvOnly, gpu)?;
        tap.h_prev.copy_from_slice(&rows[(c.m - 1) * wide..]);
        tap.next_pos += c.m;
        Ok(())
    })
}

/// Radix resume of `generate_mtp_qwen4moe`. `start == 0` is the cold path; `start = s > 0` resumes the prefill at
/// `s` (the caller sets `session.pos = s`). `carry` is the trunk hc row h_{s-1} when the head rows below `s` are
/// exact (None: zeros, the Qwen3.6 E6 rule). `shared` is the engine MTP sub-pool (the head K/V/idx then live
/// there, addressed by `gc.mtp_block_table_dev`); None keeps the private unpaged head KV.
/// `on_chunk_end(gc, pos_after_call, pos_before_call)` runs after each prefill call.
pub struct Q4mResume<'a> {
    pub start: usize,
    pub carry: Option<Vec<f32>>,
    pub shared: Option<&'a SharedKvBacking>,
    pub on_chunk_end: Option<&'a mut dyn FnMut(&mut GpuSessionCache, usize, usize)>,
    /// Put the carry rows (prefill chunk ends and the decode end); false on an opt-out request or with radix off.
    pub carry_puts: bool,
    /// `(F, P)` after the decode end settled the trunk to `F` tokens (`F > P`): the caller captures the decode-end rung.
    pub on_decode_end: Option<&'a mut dyn FnMut(&mut GpuSessionCache, usize, usize)>,
    /// Filled with the generated tokens of the publish key (length `F - P`).
    pub committed: Option<&'a mut Vec<u32>>,
    /// Sampled request: draws the first token and every verify row; `None` = greedy.
    pub sampler: Option<SampledPicker>,
    /// The prompt-end rung r(P): the solo prefill cuts once there so the chunk-end hooks capture it (`None`: no extra cut).
    pub prompt_end_rung: Option<usize>,
}

/// MTP-speculative generation (C-LOOP), greedy or with `resume.sampler`: MTP-hooked prefill (the MTP KV is filled per hook slice of at most
/// `Q4M_MTP_PREFILL_SLICE` = 64 rows), the first token, then rounds of MTP batch + chain -> verify -> accept ->
/// rollback / replay -> emit. Every emitted token (first token, accepted drafts, bonus) goes `is_stop` -> `on_token`;
/// a stop id is emitted and ends the request, `on_token` false cancels. `session` must be fresh (`pos == 0`: the MTP
/// KV is positional and this is a cold single-session path). `chunk` = prompt tokens per prefill call. `dump` rows
/// carry seq 0 (the signature has no request id).
#[allow(clippy::too_many_arguments)]
pub fn generate_mtp_qwen4moe(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    prompt: &[u32],
    chunk: usize,
    max_new: usize,
    k: usize,
    scratch: &mut Qwen4MoeMtpScratch,
    resume: Q4mResume<'_>,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
    bonus_hook: &mut dyn FnMut(u32) -> u32,
    draft_cap: &mut dyn FnMut() -> usize,
    dump: Option<&LogitsDump>,
) -> Result<MtpRunStats> {
    generate_mtp_qwen4moe_vit(
        weights, gpu, gc, session, prompt, chunk, max_new, k, scratch, resume, is_stop, on_token, bonus_hook, draft_cap, dump, None,
    )
}

/// The vision inputs of a visual MTP request: the splices of the whole (placeholder-expanded) prompt and the sink of
/// the ViT outputs computed by the prefill (the caller writes them back to its caches).
pub struct Q4mVisionPrefill<'a, 'b> {
    pub pending_vits: &'a [crate::model::forward::qwen::mrope::PendingVitSplice<'b>],
    pub computed_embeddings: &'a mut Vec<(usize, std::sync::Arc<Vec<f32>>)>,
    /// Forced prefill chunk ends (the image / video block ends the AR scheduler cuts at), ascending.
    pub cuts: &'a [usize],
}

/// [`generate_mtp_qwen4moe`] with an optional vision prefill. With `vision = Some`, the prompt is prefilled as one
/// cold call of `prefill_qwen4moe_vit` (`start == 0`, no radix resume) with the head-KV tap installed at `next_pos`
/// 0, so the head rows of the image span come from the placeholder-token embeddings; `session.mrope_positions` (set
/// by the caller) drives the trunk positions and `session.mrope_position_delta` is set by that prefill for the
/// decode/verify/draft rows. Output stays exact: the verify is the trunk.
#[allow(clippy::too_many_arguments)]
pub fn generate_mtp_qwen4moe_vit(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    prompt: &[u32],
    chunk: usize,
    max_new: usize,
    k: usize,
    scratch: &mut Qwen4MoeMtpScratch,
    resume: Q4mResume<'_>,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
    bonus_hook: &mut dyn FnMut(u32) -> u32,
    draft_cap: &mut dyn FnMut() -> usize,
    dump: Option<&LogitsDump>,
    vision: Option<Q4mVisionPrefill<'_, '_>>,
) -> Result<MtpRunStats> {
    anyhow::ensure!(!prompt.is_empty(), "qwen4moe MTP generate: empty prompt");
    anyhow::ensure!((1..=K_MAX).contains(&k), "qwen4moe MTP generate: k={k} not in 1..={K_MAX}");
    let resume_at = resume.start;
    anyhow::ensure!(
        session.pos == resume_at,
        "qwen4moe MTP generate: session.pos {} != resume start {resume_at}",
        session.pos
    );
    anyhow::ensure!(resume_at < prompt.len(), "qwen4moe MTP generate: resume start {resume_at} >= prompt len {}", prompt.len());
    anyhow::ensure!(
        weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()),
        "qwen4moe MTP generate: no MTP head loaded"
    );
    scratch.kv.ensure(gpu, session.max_context)?;
    scratch.kv.shared = None;
    if let Some(backing) = resume.shared {
        let table = gc
            .mtp_block_table_dev
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("qwen4moe MTP generate: shared head pool without gc.mtp_block_table_dev"))?;
        anyhow::ensure!(
            backing.num_layers >= 1 && backing.kv_stride == KV_STRIDE && !backing.idx.is_empty(),
            "qwen4moe MTP generate: shared MTP pool layers={} stride={} idx={} is not a Qwen4Moe head pool",
            backing.num_layers, backing.kv_stride, backing.idx.len()
        );
        let sl = shared_slot(backing, table);
        scratch.kv.shared = Some(SharedView {
            k: sl.k_mut, v: sl.v_mut, idx: sl.idx_mut, table: sl.block_table, page: sl.page, rows: sl.pool_rows,
        });
        static PRINTED: AtomicBool = AtomicBool::new(false);
        if !PRINTED.swap(true, Ordering::Relaxed) {
            let bytes = (backing.k[0].len() + backing.v[0].len() + backing.idx[0].len()) * std::mem::size_of::<u16>();
            crate::eprint_line(&format!(
                "[q4m_mtp] head_pool shared layers=1 stride={KV_STRIDE} idx=1 total_blocks={} bytes={bytes}",
                backing.total_blocks
            ));
        }
    }
    let r = generate_mtp_qwen4moe_body(weights, gpu, gc, session, prompt, chunk, max_new, k, scratch, resume, is_stop, on_token, bonus_hook, draft_cap, dump, vision);
    // The shared slot is borrowed from the cache of this call only.
    scratch.kv.shared = None;
    r
}

/// The MTP-prefill hook of one slice (shared by the solo body and [`q4m_slot_prefill`]): row `r` of the slice pairs
/// (h_{pos0 + r - 1}, e(t_{pos0 + r})); `h_prev` is h_{pos0 - 1} on entry and the slice's last row on return. The
/// head KV rows of the slice are written through `parts` (`MtpNeed::KvOnly`).
pub(crate) fn q4m_prefill_hook(
    weights: &ModelWeights, head: &Qwen4MoeMtpHead, parts: MtpParts<'_>, gpu: &GpuDevice, wide: usize,
    h_prev: &mut [f32], c: &ChunkRows<'_>,
) -> Result<()> {
    let rows = d2h_rows(c.hc_rows, c.m * wide);
    let mut h = Vec::with_capacity(c.m * wide);
    h.extend_from_slice(h_prev);
    h.extend_from_slice(&rows[..(c.m - 1) * wide]);
    let head_pos = c.pos_rows.map_or(HeadPos::Flat { delta: 0 }, HeadPos::Rows);
    mtp_forward_qwen4moe_parts(weights, head, parts, HcIn::Host(&h), c.ids, c.pos0, head_pos, MtpNeed::KvOnly, gpu)?;
    h_prev.copy_from_slice(&rows[(c.m - 1) * wide..]);
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------
// Concurrent batch engine state (plan C-SESS, WP-S1q1): one `Q4mSessState` per session slot, one `Q4mShared` for
// the weight-derived and row scratch of every round. The mc=1 solo path keeps `Qwen4MoeMtpScratch`.
// ---------------------------------------------------------------------------------------------------------------

use crate::model::forward::qwen4moe_verify::CopyList;
use crate::model::forward_result::ForwardResult;

/// Most sessions in one batched round (the kernel session-pointer tables are sized for it).
pub const Q4M_BATCH_SESS_MAX: usize = 16;
/// Most rows (sessions x N) in one batched round; every row-capped kernel entry is checked against it in
/// [`Q4mShared::new`]. Engine-owned (the engine never references the kernels' `BATCH_ROWS_MAX`).
pub const Q4M_BATCH_ROWS_MAX: usize = 80;

/// Where a session's last trunk hc row h_{p-1} (the next draft's first input) is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4mHcSrc {
    /// No row yet.
    Unset,
    /// Row `r` of the shared batch stream written by the last batched verify or draft step; valid until the next
    /// batched forward or prefill hook on `Q4mShared` (the round driver consumes it in the same tick).
    Batch(usize),
    /// The session's own `[1, wide]` prefill tail buffer (`Q4mSessState::hc_tail`).
    Tail,
}

/// Per-session MTP state of the batch engine (one per slot, from [`Q4mSessPool`]).
pub struct Q4mSessState {
    /// Slot 0 GDN set, conv / PLE slots and the two lazy logs + `LazyCell` per GDN layer of this session.
    pub row_snaps: Qwen4MoeRowSnaps,
    /// One twin per GDN conv state (same lengths as `gc.gdn_conv_states`): the last row of a batched verify writes
    /// it, then the host swaps it with the live buffer (`Bundle::apply_conv_swaps`). Empty until the first verify.
    pub(crate) conv_twin: Vec<DeviceBuffer<f32>>,
    /// Per GDN layer: true while `gc.gdn_conv_states[g]` holds this state's twin and `conv_twin[g]` the cache's own
    /// arena alias (an odd number of swaps). [`Self::release`] swaps those back so the state never keeps an alias
    /// into a cache arena that is freed or recycled with the cache.
    pub(crate) conv_swapped: Vec<bool>,
    /// This session's head KV: its slot of the engine MTP sub-pool (bound by `kv.bind_shared_view`).
    pub kv: Qwen4MoeMtpKv,
    /// PLE histories (device-cache carrier, `Session` mirror) before the last verify (rebuilt on a reject).
    pub pre_gc_ple: Vec<u32>,
    pub pre_sess_ple: Vec<u32>,
    /// The pending token (the next round's first verify id).
    pub pending: u32,
    /// Ids of the last verify and how many of them are in the trunk now.
    pub last_ids: Vec<u32>,
    pub kept: usize,
    /// `session.pos` before the last verify.
    pub pre_pos: usize,
    pub hc_src: Q4mHcSrc,
    /// Next head KV position.
    pub mtp_pos: usize,
    /// `[wide]` device row h_{P-1} after the prefill (`Q4mHcSrc::Tail`).
    pub hc_tail: Option<DeviceBuffer<f32>>,
    /// Prefill hook state: h_{pos - 1} of the next slice, the prompt prefix prefilled so far, carry puts on/off.
    pub h_prev: Vec<f32>,
    pub pf_tokens: Vec<u32>,
    pub carry_puts: bool,
}

impl Q4mSessState {
    pub fn new(gpu: &GpuDevice) -> Result<Self> {
        Ok(Self {
            row_snaps: Qwen4MoeRowSnaps::new(), conv_twin: Vec::new(), conv_swapped: Vec::new(), kv: Qwen4MoeMtpKv::new_shared_only(gpu)?,
            pre_gc_ple: Vec::new(), pre_sess_ple: Vec::new(), pending: 0, last_ids: Vec::new(), kept: 0, pre_pos: 0,
            hc_src: Q4mHcSrc::Unset, mtp_pos: 0, hc_tail: None, h_prev: Vec::new(), pf_tokens: Vec::new(),
            carry_puts: false,
        })
    }

    /// Allocate the conv twins shaped like `gc.gdn_conv_states` (once; a later call checks the shapes still match).
    pub(crate) fn ensure_conv_twin(&mut self, gpu: &GpuDevice, gc: &GpuSessionCache) -> Result<()> {
        if self.conv_twin.is_empty() {
            self.conv_twin = alloc_like(gpu, &gc.gdn_conv_states)?;
            self.conv_swapped = vec![false; self.conv_twin.len()];
        }
        anyhow::ensure!(
            self.conv_twin.len() == gc.gdn_conv_states.len()
                && self.conv_twin.iter().zip(&gc.gdn_conv_states).all(|(a, b)| a.len() == b.len()),
            "qwen4moe batch: the session cache conv shape changed after the twins were allocated"
        );
        Ok(())
    }

    /// Start a request's prefill: `carry` = h_{start-1} when the head rows below `start` are exact (None: zeros,
    /// the E6 rule), `prefix` = the prompt tokens below `start` (the carry key), `carry_puts` as `Q4mResume`.
    pub fn begin_prefill(&mut self, wide: usize, carry: Option<Vec<f32>>, prefix: &[u32], carry_puts: bool) -> Result<()> {
        self.h_prev = match carry {
            Some(row) => {
                anyhow::ensure!(row.len() == wide, "qwen4moe batch prefill: carry row len {} != {wide}", row.len());
                row
            }
            None => vec![0.0f32; wide],
        };
        self.pf_tokens.clear();
        self.pf_tokens.extend_from_slice(prefix);
        self.carry_puts = carry_puts;
        self.hc_src = Q4mHcSrc::Unset;
        self.pre_gc_ple.clear();
        self.pre_sess_ple.clear();
        self.last_ids.clear();
        self.kept = 0;
        self.pre_pos = 0;
        self.mtp_pos = 0;
        Ok(())
    }

    /// Give the session cache its own GDN buffers back (pending lazy log rows are materialized first, open
    /// verifies resolved) and drop the sub-pool binding. Call before the cache is used outside the round loop,
    /// freed, or the state goes back to the pool.
    pub fn release(&mut self, gc: &mut GpuSessionCache) -> Result<()> {
        let mut r = self.row_snaps.settle(gc);
        // Conv twins: give every swapped layer its arena alias back with the live content (one ordered device copy
        // per such layer); the twin gets its own allocation back.
        for g in 0..self.conv_swapped.len() {
            if !self.conv_swapped[g] {
                continue;
            }
            self.conv_swapped[g] = false;
            if g >= gc.gdn_conv_states.len() || g >= self.conv_twin.len() {
                continue;
            }
            std::mem::swap(&mut gc.gdn_conv_states[g], &mut self.conv_twin[g]);
            let c = crate::model::forward::qwen4moe_verify::d2d_async("conv twin settle", &gc.gdn_conv_states[g], &self.conv_twin[g]);
            if r.is_ok() {
                r = c;
            }
        }
        self.kv.unbind_shared();
        self.hc_src = Q4mHcSrc::Unset;
        self.last_ids.clear();
        self.kept = 0;
        self.pending = 0;
        r
    }
}

/// Fixed pool of session states, sized `max_concurrent` at boot.
pub struct Q4mSessPool {
    free: Vec<Q4mSessState>,
    cap: usize,
}

impl Q4mSessPool {
    pub fn new(gpu: &GpuDevice, cap: usize) -> Result<Self> {
        anyhow::ensure!((1..=Q4M_BATCH_SESS_MAX).contains(&cap), "qwen4moe batch pool: {cap} not in 1..={Q4M_BATCH_SESS_MAX} (Q4M_BATCH_SESS_MAX)");
        let free = (0..cap).map(|_| Q4mSessState::new(gpu)).collect::<Result<Vec<_>>>()?;
        Ok(Self { free, cap })
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// A free state, `None` when every slot is in use.
    pub fn acquire(&mut self) -> Option<Q4mSessState> {
        self.free.pop()
    }

    /// Return a state after [`Q4mSessState::release`].
    pub fn release(&mut self, st: Q4mSessState) {
        debug_assert!(self.free.len() < self.cap);
        self.free.push(st);
    }
}

/// Target layers the DFlash2 capture staging holds per row (the DFlash2 drafter's `target_layer_ids` count).
pub const DF2_CAP_LAYERS_MAX: usize = 5;

/// C-S2-CAPTURE v2 staging (t439 RT-S2D-4): one bf16 buffer `[R_SERVE_MAX rows][n_extract][hidden]` the ragged verify
/// casts the tapped rows into (one `laiath_f32_to_bf16_strided` launch per target layer over all R rows, destination row
/// stride `n_extract * hidden`, exactly the solo tap's layout), and the pinned copy table of the ONE
/// `multi_copy_tab_f32` launch that scatters each session's rows to its own `thc_gpu`. Allocated once at the DFlash2
/// boot (`rows_max == R_SERVE_MAX`); its table is private, so the next round's `commit_many` cannot overwrite it.
pub(crate) struct Df2CapStage {
    stage: DeviceBuffer<u16>,
    tab: laiath_kernels::gpu::HostBuffer,
}

impl Df2CapStage {
    fn new(gpu: &GpuDevice, rows_max: usize, hidden: usize) -> Result<Self> {
        Ok(Self {
            stage: gpu.alloc::<u16>(rows_max * DF2_CAP_LAYERS_MAX * hidden)?,
            tab: laiath_kernels::gpu::HostBuffer::new(TAB_BYTES)?,
        })
    }

    /// Device bytes of the staging buffer (the pinned table is host memory).
    fn bytes(&self) -> usize {
        self.stage.len() * std::mem::size_of::<u16>()
    }

    /// Base of the staging buffer (row 0, column block 0).
    pub(crate) fn stage_ptr(&self) -> *mut u16 {
        self.stage.as_mut_ptr()
    }

    /// Elements the staging buffer holds.
    pub(crate) fn stage_len(&self) -> usize {
        self.stage.len()
    }

    /// ONE `multi_copy_tab_f32` launch: for each `(row0, n, dst_base, dst_row0)` the `n` staged rows from `row0`
    /// (`n_extract * hidden` bf16 each) land in `dst_base` at row `dst_row0` (the session's `thc_gpu`, same row
    /// stride). A row is `n_extract * hidden * 2` bytes = whole f32 words, so the copy is a bit copy. Call before
    /// the round's blocking readback (the in-order queue runs it before the readback returns).
    pub(crate) fn scatter(&mut self, items: &[(usize, usize, *mut u16, usize)], n_extract: usize, hidden: usize) -> Result<()> {
        let row = n_extract * hidden;
        anyhow::ensure!(row % 2 == 0 && (1..=DF2_CAP_LAYERS_MAX).contains(&n_extract), "qwen4moe df2 capture scatter: row of {n_extract} x {hidden} bf16");
        anyhow::ensure!(
            (1..=TAB_CAP).contains(&items.len()),
            "qwen4moe df2 capture scatter: {} copies not in 1..=MULTI_COPY_TAB_MAX {TAB_CAP}", items.len()
        );
        let mut list = CopyList::default();
        for &(row0, n, dst_base, dst_row0) in items {
            anyhow::ensure!(
                n >= 1 && (row0 + n) * row <= self.stage.len(),
                "qwen4moe df2 capture scatter: staged rows [{row0}, {}) exceed the staging buffer", row0 + n
            );
            list.src.push(unsafe { self.stage.as_ptr().add(row0 * row) } as *const f32);
            list.dst.push(unsafe { dst_base.add(dst_row0 * row) } as *mut f32);
            list.n.push((n * row / 2) as i32);
        }
        let cnt = list.src.len();
        let rc = unsafe {
            self.tab.write(TAB_SRC_OFF, std::slice::from_raw_parts(list.src.as_ptr() as *const u8, cnt * std::mem::size_of::<usize>()));
            self.tab.write(TAB_DST_OFF, std::slice::from_raw_parts(list.dst.as_ptr() as *const u8, cnt * std::mem::size_of::<usize>()));
            self.tab.write(TAB_N_OFF, std::slice::from_raw_parts(list.n.as_ptr() as *const u8, cnt * std::mem::size_of::<i32>()));
            let base = self.tab.as_mut_ptr();
            laiath_kernels::qwen4moe_verify_commit::laiath_qwen4moe_multi_copy_tab_f32(
                base.add(TAB_SRC_OFF) as *const *const f32, base.add(TAB_DST_OFF) as *const *mut f32,
                base.add(TAB_N_OFF) as *const i32, cnt as i32,
            )
        };
        anyhow::ensure!(rc == 0, "qwen4moe df2 capture scatter: multi_copy_tab rc={rc} cnt={cnt}");
        Ok(())
    }
}

/// Weight-derived and row scratch shared by every session of a batched round (built once at boot).
pub struct Q4mShared {
    /// DFlash2 capture staging + scatter table (`Some` only for the DFlash2 boot, `rows_max == R_SERVE_MAX`).
    pub(crate) df2_cap: Option<Df2CapStage>,
    /// `[R_SERVE_MAX, vocab]` f32 logits rows of a ragged verify that asked for them (allocated on the first such
    /// verify, once, never per round; `Q4mVerifyOut.logits_rows` names it).
    pub(crate) df2_logits: Option<DeviceBuffer<f32>>,
    /// Batch scratch: `qwen4moe_pf` (`Q4M_BATCH_ROWS_MAX` rows) + the helper `ScratchBuffers`.
    pub(crate) buf: ScratchBuffers,
    /// Draft scratch sized `Q4M_BATCH_ROWS_MAX` rows.
    pub(crate) emb: DeviceBuffer<f32>,
    pub(crate) en: DeviceBuffer<f32>,
    pub(crate) cat: DeviceBuffer<f32>,
    pub(crate) moe: Qwen4MoeMtpMoeScratch,
    pub(crate) pin: Option<laiath_kernels::gpu::HostBuffer>,
    /// The batched draft's descriptor arrays (pinned, device-visible; `qwen4moe_mtp_batch::Desc`).
    pub(crate) desc: laiath_kernels::gpu::HostBuffer,
    pub(crate) draft_q4: Option<std::sync::Arc<crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow>>,
    /// Engine-wide carry LRU (all sessions).
    pub carry: Q4mCarry,
    /// Pinned (device-visible) copy table of `multi_copy_tab_f32`: src ptrs, dst ptrs, n.
    tab: laiath_kernels::gpu::HostBuffer,
    /// PLE history length kept (`ngram_size - 1`).
    ple_keep: usize,
    wide: usize,
    /// Rows the scratch above holds: `Q4M_BATCH_ROWS_MAX` for the iGPU MTP batch engine, `R_SERVE_MAX` for the B70
    /// DFlash2 boot (the `rows_max` of [`Q4mShared::with_rows_max`]).
    rows_max: usize,
}

const TAB_CAP: usize = laiath_kernels::qwen4moe_verify_commit::MULTI_COPY_TAB_MAX;
const TAB_SRC_OFF: usize = 0;
const TAB_DST_OFF: usize = TAB_CAP * std::mem::size_of::<usize>();
const TAB_N_OFF: usize = 2 * TAB_CAP * std::mem::size_of::<usize>();
const TAB_BYTES: usize = TAB_N_OFF + TAB_CAP * std::mem::size_of::<i32>();

/// One kernel row cap the batch forward or draft checks: the iGPU value (the MTP batch route's kernel), and the B70
/// value of the kernel the ragged DFlash2 route calls instead (`None`: the dGPU ragged route does not call this
/// kernel, so it adds no row to the dGPU table). `q4m_cap(igpu, dgpu)` picks the one of the device in use.
struct RowCap {
    name: &'static str,
    igpu: usize,
    dgpu: Option<usize>,
}

/// Every kernel row cap the batch forward and draft call on THIS device, to compare with the scratch's `rows_max`
/// (`q4m_cap`, KS/qwen4moe.rs: the PTL iGPU takes `igpu`, every other device the R-row / dGPU value). On the B70 the
/// ragged route calls the R-row entries (`*_rrow*`, cap 32 = R_SERVE_MAX) and the non-dGPU-split session kernels, which
/// keep one symbol and their own caps: `gdn_core1_rows_lazy_sess`, `idx_attn_mrow2_sess` / `fa_verify_glue_sess`
/// (`BATCH_ATTN_ROWS_MAX`), the PLE key / value `bf16w` matvec, and `multi_copy_tab_f32` (entry count, not rows).
/// `GDN_ROWS_M_MAX` (the GDN core kernels, stays 5) is not here: the batch GDN core is the `_sess` entry (KB4).
fn batch_row_caps() -> Vec<(&'static str, usize)> {
    use laiath_kernels::{
        bf16w, qwen4moe as q, qwen4moe_batch_attn, qwen4moe_batch_gdn, qwen4moe_df2b_rrow, qwen4moe_lm_head,
        qwen4moe_moe_rrow, qwen4moe_mtp_moe, qwen4moe_mtp_rows, qwen4moe_q8_mrow, qwen4moe_verify_commit, ple,
    };
    let t = [
        // R-row / m-row entries (the iGPU m-row kernel vs the B70 R-row one)
        RowCap { name: "GDN_INPROJ_ROWS_M_MAX", igpu: q::GDN_INPROJ_ROWS_M_MAX, dgpu: Some(qwen4moe_df2b_rrow::DF2B_RROW_R_MAX) },
        RowCap { name: "HC_MIX_RROW_ROWS_MAX", igpu: q::HC_MIX_MROW_MAX, dgpu: Some(q::HC_MIX_RROW_ROWS_MAX) },
        RowCap { name: "HC_MIX_DECODE_Q8_M_MAX", igpu: q::HC_MIX_DECODE_Q8_M_MAX, dgpu: None },
        RowCap { name: "MOE_Q4K_DECODE_ROWS_M_MAX", igpu: q::MOE_Q4K_DECODE_ROWS_M_MAX, dgpu: Some(qwen4moe_moe_rrow::MOE_RROW_R_MAX) },
        RowCap { name: "LM_HEAD_ROWS_M_MAX", igpu: qwen4moe_lm_head::LM_HEAD_ROWS_M_MAX, dgpu: Some(qwen4moe_df2b_rrow::DF2B_RROW_R_MAX) },
        RowCap { name: "PLE_MIX_RROW_ROWS_MAX", igpu: ple::PLE_MIX_SESS_ROWS_MAX, dgpu: Some(ple::PLE_MIX_RROW_ROWS_MAX) },
        // MTP draft head kernels: the iGPU batch draft only (the DFlash2 verify runs no MTP block)
        RowCap { name: "MTP_ROWS_M_MAX", igpu: qwen4moe_mtp_rows::MTP_ROWS_M_MAX, dgpu: None },
        RowCap { name: "Q8_MROW_M_MAX", igpu: qwen4moe_q8_mrow::Q8_MROW_M_MAX, dgpu: None },
        RowCap { name: "Q5K_MROW_M_MAX", igpu: qwen4moe_mtp_rows::Q5K_MROW_M_MAX, dgpu: None },
        RowCap { name: "MTP_MOE_M_MAX", igpu: qwen4moe_mtp_moe::MTP_MOE_M_MAX, dgpu: None },
        // non-dGPU-split kernels the ragged route calls on B70 (one symbol on every device)
        RowCap { name: "GDN_CORE_SESS_ROWS_M_MAX", igpu: qwen4moe_batch_gdn::GDN_CORE_SESS_ROWS_M_MAX, dgpu: Some(qwen4moe_batch_gdn::GDN_CORE_SESS_ROWS_M_MAX) },
        RowCap { name: "BATCH_ATTN_ROWS_MAX", igpu: qwen4moe_batch_attn::BATCH_ATTN_ROWS_MAX, dgpu: Some(qwen4moe_batch_attn::BATCH_ATTN_ROWS_MAX) },
        RowCap { name: "BF16W_MATVEC_ROWS_MAX", igpu: bf16w::BF16W_MATVEC_ROWS_MAX, dgpu: Some(bf16w::BF16W_MATVEC_ROWS_MAX) },
        RowCap { name: "MULTI_COPY_TAB_MAX", igpu: qwen4moe_verify_commit::MULTI_COPY_TAB_MAX, dgpu: Some(qwen4moe_verify_commit::MULTI_COPY_TAB_MAX) },
    ];
    // `q4m_cap(1, 0) == 1` only on the PTL iGPU: there every row counts (iGPU-only rows included).
    let on_igpu = q::q4m_cap(1, 0) == 1;
    t.iter()
        .filter_map(|c| match c.dgpu {
            Some(d) => Some((c.name, q::q4m_cap(c.igpu, d))),
            None if on_igpu => Some((c.name, c.igpu)),
            None => None,
        })
        .collect()
}

/// Per-session row caps of the session kernels (rows of ONE session in a `_sess` call), against `VERIFY_M_MAX` (8).
fn batch_sess_row_caps() -> [(&'static str, usize); 3] {
    use laiath_kernels::{ple, qwen4moe_batch_attn, qwen4moe_batch_gdn};
    [
        ("GDN_CORE_SESS_ROWS_PER_SESS_MAX", qwen4moe_batch_gdn::GDN_CORE_SESS_ROWS_PER_SESS_MAX),
        ("BATCH_ATTN_SESS_ROWS_MAX", qwen4moe_batch_attn::BATCH_ATTN_SESS_ROWS_MAX),
        ("PLE_MIX_RROW_SESS_ROWS_MAX", ple::PLE_MIX_RROW_SESS_ROWS_MAX),
    ]
}

impl Q4mShared {
    /// Build the iGPU MTP batch scratch (`Q4M_BATCH_ROWS_MAX` rows): [`Self::with_rows_max`].
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize) -> Result<Self> {
        Self::with_rows_max(gpu, weights, max_ctx, Q4M_BATCH_ROWS_MAX)
    }

    /// Build the shared scratch for `rows_max` rows (the iGPU caller passes `Q4M_BATCH_ROWS_MAX`, the DFlash2 boot
    /// `R_SERVE_MAX`). Errs naming the constant when a kernel row cap of THIS device ([`batch_row_caps`], `q4m_cap`) or a
    /// per-session cap is below the need, or when the lazy GDN commit is off (the `_sess` GDN entry is lazy-only); the
    /// engine prints C-REFUSE `reason=config` and exits.
    pub fn with_rows_max(gpu: &GpuDevice, weights: &ModelWeights, max_ctx: usize, rows_max: usize) -> Result<Self> {
        let Some(g4) = weights.qwen4moe.as_ref() else {
            anyhow::bail!("qwen4moe batch scratch: model has no qwen4moe globals");
        };
        anyhow::ensure!(
            (1..=Q4M_BATCH_ROWS_MAX).contains(&rows_max),
            "qwen4moe batch scratch: rows_max {rows_max} not in 1..={Q4M_BATCH_ROWS_MAX} (Q4M_BATCH_ROWS_MAX)"
        );
        for (name, cap) in batch_row_caps() {
            anyhow::ensure!(
                cap >= rows_max,
                "qwen4moe batch scratch: kernel row cap {name}={cap} < rows_max={rows_max}"
            );
        }
        for (name, cap) in batch_sess_row_caps() {
            anyhow::ensure!(
                cap >= crate::model::forward::qwen4moe_verify::VERIFY_M_MAX,
                "qwen4moe batch scratch: per-session kernel row cap {name}={cap} < VERIFY_M_MAX"
            );
        }
        anyhow::ensure!(
            crate::model::forward::qwen4moe_verify::verify_gdn_lazy(),
            "qwen4moe batch scratch: the lazy GDN commit is off (LAIATH_Q4M_GDN_LAZY / LAIATH_Q4M_VERIFY_GDN_COMMIT); the _sess GDN entry needs it"
        );
        let hidden = weights.hidden_size;
        let low_rank = hc_low_rank(weights)?;
        let mut buf = ScratchBuffers::alloc_soa_opt(gpu, rows_max, 1, weights, /*allow_fadonor=*/ false, 0)?;
        Qwen4MoePrefillScratch::ensure(&mut buf.qwen4moe_pf, gpu, weights, low_rank, &g4.ple_params, rows_max)?;
        // Batch attention / indexer scratch, once, before the weights-live budget is read (plan section 6): the
        // forwards only check the sizes and never regrow it on the hot path.
        let kvcfg = crate::model::arch::qwen4moe_kv::Qwen4MoeKv::from_gguf(&weights.gguf, &weights.config)
            .map_err(|e| anyhow::anyhow!(e))?;
        crate::model::forward::qwen4moe_attn::Qwen4MoeAttnScratch::ensure(&mut buf.qwen4moe_attn, gpu, max_ctx, kvcfg)?;
        let attn = buf.qwen4moe_attn.as_mut().expect("qwen4moe_attn ensured above");
        let (nf, nu) = laiath_kernels::qwen4moe_batch_attn::idx_attn_mrow2_sess_scratch(attn.max_ctx, rows_max);
        let ctr = gpu.alloc::<u32>(nu)?;
        ctr.copy_from_host(&vec![0u32; nu])?;
        attn.mrow = Some((gpu.alloc::<f32>(nf)?, ctr));
        let mrow_bytes = (nf + nu) * std::mem::size_of::<f32>();
        anyhow::ensure!(
            crate::model::forward::qwen4moe_draft_head::batch_draft_head_available(weights),
            "qwen4moe batch scratch: the batch draft head needs the SOA Q8_0 output weight view (Q8_0 output, \
             LAIATH_PREFILL_SOA_KQ / LAIATH_PREFILL_SOA_KQ_Q8_0 / LAIATH_Q4M_DRAFT_HEAD_ROWS on)"
        );
        let draft_q4 = match g4.mtp.as_ref() {
            Some(head) => crate::model::forward::qwen4moe_draft_head::DraftQ4Shadow::build(gpu, weights, head.special_tail_lo)?
                .map(std::sync::Arc::new),
            None => None,
        };
        // C-S2-CAPTURE v2 staging: once, at the DFlash2 boot only (5 x 32 x 2048 x 2 B = 655,360 B); the iGPU caller none.
        let df2_cap = if rows_max == crate::model::forward::qwen4moe_batch::R_SERVE_MAX {
            Some(Df2CapStage::new(gpu, rows_max, hidden)?)
        } else {
            None
        };
        let s = Self {
            df2_cap,
            df2_logits: None,
            buf,
            emb: gpu.alloc::<f32>(rows_max * hidden)?,
            en: gpu.alloc::<f32>(rows_max * hidden)?,
            cat: gpu.alloc::<f32>(4 * rows_max * 2 * hidden)?,
            moe: Qwen4MoeMtpMoeScratch::alloc(
                gpu, weights.n_experts, weights.n_experts_used, weights.intermediate_size, hidden, rows_max,
            )?,
            pin: None,
            desc: laiath_kernels::gpu::HostBuffer::new(crate::model::forward::qwen4moe_mtp_batch::DESC_BYTES)?,
            draft_q4,
            carry: Q4mCarry::new(),
            tab: laiath_kernels::gpu::HostBuffer::new(TAB_BYTES)?,
            ple_keep: g4.ple_params.ngram_size.saturating_sub(1),
            wide: HC * hidden,
            rows_max,
        };
        static PRINTED: AtomicBool = AtomicBool::new(false);
        let ps = s.buf.qwen4moe_pf.as_ref().expect("qwen4moe_pf ensured above");
        let per_row = 3 * HC * ps.hidden + 2 * HC + ps.low_rank + 3 * ps.hidden + ps.emb_len + ps.conv_channels + HC;
        let own = (ps.m_cap * per_row + 2 * rows_max * hidden + 4 * rows_max * 2 * hidden)
            * std::mem::size_of::<f32>()
            + s.moe.bytes()
            + mrow_bytes;
        print_alloc_once(&PRINTED, "q4m_batch_shared", own);
        Ok(s)
    }

    /// Rows the scratch holds (`Q4M_BATCH_ROWS_MAX` for the iGPU engine, `R_SERVE_MAX` for the DFlash2 boot).
    pub fn rows_max(&self) -> usize {
        self.rows_max
    }

    /// Device bytes of the buffers `Q4mShared` owns that this type can size: the hc / MoE / PLE row scratch of
    /// `qwen4moe_pf` (zero while a verify has it taken out), the draft scratch `emb` / `en` / `cat`, the MoE scratch
    /// and the indexer scratch of `buf.qwen4moe_attn`, the DFlash2 capture staging (`df2_cap`), the lazily allocated
    /// ragged logits buffer (`df2_logits`, 0 until the first verify that asks for logits) and the helper
    /// `ScratchBuffers`' exact owned-byte tally (`buf.scratch_tagged_bytes`: the owning arena once, every owning
    /// base buffer and every later `ensure_tagged` growth). The one buffer set not summed is the base
    /// `Qwen4MoeAttnScratch` buffers other than the indexer mrow scratch (no size accessor). The boot line's
    /// `q4m_shared_bytes` prints this.
    pub fn bytes(&self) -> usize {
        let cap = self.df2_cap.as_ref().map_or(0, |c| c.bytes());
        let logits = self.df2_logits.as_ref().map_or(0, |l| l.len() * std::mem::size_of::<f32>());
        self.bytes_core() + self.buf.scratch_tagged_bytes + cap + logits
    }

    fn bytes_core(&self) -> usize {
        let f = std::mem::size_of::<f32>();
        let pf = self.buf.qwen4moe_pf.as_ref().map_or(0, |ps| {
            let per_row = 3 * HC * ps.hidden + 2 * HC + ps.low_rank + 3 * ps.hidden + ps.emb_len + ps.conv_channels + HC;
            ps.m_cap * per_row * f
        });
        let mrow = self
            .buf
            .qwen4moe_attn
            .as_ref()
            .and_then(|a| a.mrow.as_ref())
            .map_or(0, |(scr, ctr)| scr.len() * f + ctr.len() * std::mem::size_of::<u32>());
        pf + (self.emb.len() + self.en.len() + self.cat.len()) * f + self.moe.bytes() + mrow
    }

    /// Host copy of `n` rows (`[n, vocab]` f32) from row `r0` of the ragged verify's logits buffer (tests): row `r` of
    /// session `s` at `sess_row0[s] + t`. Errs when no verify has asked for logits.
    pub fn df2_logits_host(&self, r0: usize, n: usize, vocab: usize) -> Result<Vec<f32>> {
        let l = self.df2_logits.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4moe ragged logits: no verify asked for logits"))?;
        anyhow::ensure!((r0 + n) * vocab <= l.len(), "qwen4moe ragged logits: rows [{r0}, {}) x {vocab} > buffer {}", r0 + n, l.len());
        Ok(d2h_rows(unsafe { l.as_ptr().add(r0 * vocab) }, n * vocab))
    }

    /// Device pointer of row `r0` of the ragged verify's logits buffer, which holds at least `n` rows of `vocab` from
    /// there (valid until the next verify that asks for logits). Errs when no verify has asked for logits.
    pub fn df2_logits_dev(&self, r0: usize, n: usize, vocab: usize) -> Result<*const f32> {
        let l = self.df2_logits.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4moe ragged logits: no verify asked for logits"))?;
        anyhow::ensure!((r0 + n) * vocab <= l.len(), "qwen4moe ragged logits: rows [{r0}, {}) x {vocab} > buffer {}", r0 + n, l.len());
        // SAFETY: checked above: the offset is within the buffer.
        Ok(unsafe { l.as_ptr().add(r0 * vocab) })
    }

    /// The prefill-hook / draft borrow of the shared scratch with one session's head KV.
    pub(crate) fn parts<'a>(&'a mut self, kv: &'a mut Qwen4MoeMtpKv) -> MtpParts<'a> {
        MtpParts {
            kv, buf: &mut self.buf, emb: &mut self.emb, en: &mut self.en, cat: &mut self.cat, moe: &mut self.moe,
            pin: &mut self.pin, draft_q4: &mut self.draft_q4,
        }
    }

    /// Host copy of `n` stream rows (`[n, wide]` f32) starting at batch row `r0` of the batch scratch (the h rows
    /// of the last batched verify; tests).
    pub fn h_rows_host(&self, r0: usize, n: usize) -> Result<Vec<f32>> {
        let ps = self.buf.qwen4moe_pf.as_ref().ok_or_else(|| anyhow::anyhow!("qwen4moe batch scratch: no qwen4moe_pf"))?;
        anyhow::ensure!(r0 + n <= self.rows_max, "qwen4moe batch scratch: h rows [{r0}, {}) > {}", r0 + n, self.rows_max);
        Ok(d2h_rows(unsafe { ps.res.as_ptr().add(r0 * self.wide) }, n * self.wide))
    }

    /// Issue `list` as ONE `laiath_qwen4moe_multi_copy_tab_f32` launch (no serial alternative: an over-long list or a
    /// kernel refusal is an error). The tables go through the pinned device-visible buffer; the previous round's
    /// copy has long finished (every round ends in a blocking argmax readback).
    fn issue_copies(&mut self, list: &CopyList) -> Result<()> {
        let cnt = list.src.len();
        anyhow::ensure!(cnt == list.dst.len() && cnt == list.n.len(), "qwen4moe batch restore: copy list lengths differ");
        if cnt == 0 {
            return Ok(());
        }
        anyhow::ensure!(cnt <= TAB_CAP, "qwen4moe batch restore: {cnt} copies > MULTI_COPY_TAB_MAX {TAB_CAP}");
        let rc = unsafe {
            self.tab.write(TAB_SRC_OFF, std::slice::from_raw_parts(list.src.as_ptr() as *const u8, cnt * std::mem::size_of::<usize>()));
            self.tab.write(TAB_DST_OFF, std::slice::from_raw_parts(list.dst.as_ptr() as *const u8, cnt * std::mem::size_of::<usize>()));
            self.tab.write(TAB_N_OFF, std::slice::from_raw_parts(list.n.as_ptr() as *const u8, cnt * std::mem::size_of::<i32>()));
            let base = self.tab.as_mut_ptr();
            laiath_kernels::qwen4moe_verify_commit::laiath_qwen4moe_multi_copy_tab_f32(
                base.add(TAB_SRC_OFF) as *const *const f32, base.add(TAB_DST_OFF) as *const *mut f32,
                base.add(TAB_N_OFF) as *const i32, cnt as i32,
            )
        };
        anyhow::ensure!(rc == 0, "qwen4moe batch restore: multi_copy_tab rc={rc} cnt={cnt}");
        Ok(())
    }
}

/// The batch engine: shared scratch + session pool (`EngineState.q4m_batch`, WP-S1q6).
pub struct Q4mBatch {
    pub shared: Q4mShared,
    pub pool: Q4mSessPool,
}

impl Q4mBatch {
    /// `rows_max`: `Q4M_BATCH_ROWS_MAX` (iGPU MTP batch) or `R_SERVE_MAX` (the B70 DFlash2 boot, `max_sessions` <= 4).
    pub fn new(gpu: &GpuDevice, weights: &ModelWeights, max_sessions: usize, max_ctx: usize, rows_max: usize) -> Result<Self> {
        Ok(Self {
            shared: Q4mShared::with_rows_max(gpu, weights, max_ctx, rows_max)?,
            pool: Q4mSessPool::new(gpu, max_sessions)?,
        })
    }
}

/// Roll M sessions back to their kept rows `a` (slot `a` of each `st.row_snaps`) with ONE kernel launch: the
/// per-session host bookkeeping (lazy `pending`, handle swaps, `home`) of `restore` for each, then one
/// `multi_copy_tab_f32` over the concatenated conv / PLE copy lists (31 per session; M <= 16 -> <= 496 <= 1024).
/// No kernel call inside the per-session loop.
pub fn restore_many(items: &mut [(&mut Q4mSessState, &mut GpuSessionCache, usize)], sh: &mut Q4mShared) -> Result<()> {
    anyhow::ensure!(items.len() <= Q4M_BATCH_SESS_MAX, "qwen4moe batch restore: {} sessions > Q4M_BATCH_SESS_MAX", items.len());
    let mut list = CopyList::default();
    for (st, gc, a) in items.iter_mut() {
        st.row_snaps.restore_collect(*a, gc, &mut list)?;
    }
    sh.issue_copies(&list)
}

/// One session of [`commit_many`]: `a` accepted drafts of the last verify, `kept` ids of it staying in the trunk.
pub struct Q4mCommitEntry<'a> {
    pub session: &'a mut Session,
    pub gc: &'a mut GpuSessionCache,
    pub st: &'a mut Q4mSessState,
    pub a: usize,
    pub kept: usize,
}

/// The no-replay commit of a batched verify (`do_verify` / `do_replay`, no-replay arm) for every entry: a full
/// accept (`kept == last_ids.len()`) resolves its open lazy verify on the host; a reject rebuilds the PLE histories
/// from the pre-verify ones plus the kept ids, rewinds `session.pos` to `pre_pos + kept`, and its conv / PLE
/// rollback joins ONE `multi_copy_tab_f32` for all rejecting sessions.
pub fn commit_many(entries: &mut [Q4mCommitEntry<'_>], sh: &mut Q4mShared) -> Result<()> {
    anyhow::ensure!(entries.len() <= Q4M_BATCH_SESS_MAX, "qwen4moe batch commit: {} sessions > Q4M_BATCH_SESS_MAX", entries.len());
    let mut list = CopyList::default();
    for e in entries.iter_mut() {
        let n = e.st.last_ids.len();
        anyhow::ensure!(
            e.kept >= 1 && e.kept <= n && e.a + 1 >= e.kept,
            "qwen4moe batch commit: kept {} a {} of {n} verified ids", e.kept, e.a
        );
        anyhow::ensure!(
            e.session.pos == e.st.pre_pos + n,
            "qwen4moe batch commit: session.pos {} != pre_pos {} + {n}", e.session.pos, e.st.pre_pos
        );
        if e.kept == n {
            e.st.row_snaps.resolve_open(e.gc)?;
            e.st.kept = e.kept;
            continue;
        }
        e.st.row_snaps.restore_collect(e.kept - 1, e.gc, &mut list)?;
        let (mut gh, mut sh_hist) = (e.st.pre_gc_ple.clone(), e.st.pre_sess_ple.clone());
        for &t in &e.st.last_ids[..e.kept] {
            crate::model::forward::qwen4moe_prefill::push_keep(&mut gh, t, sh.ple_keep);
            crate::model::forward::qwen4moe_prefill::push_keep(&mut sh_hist, t, sh.ple_keep);
        }
        e.gc.ple_history = gh;
        e.session.ple_history = sh_hist;
        e.session.pos = e.st.pre_pos + e.kept;
        e.st.kept = e.kept;
    }
    sh.issue_copies(&list)
}

/// Prefill `ids` (a slice of the prompt starting at position `start`) into one session slot: the trunk prefill
/// with the MTP hook ([`q4m_prefill_hook`], the solo body's hook) writing the head KV rows into the session's own
/// KV, the last row h into `st.hc_tail`, and the carry row into `sh.carry` when `st.carry_puts`.
/// `st.begin_prefill` runs once per request before the first slice; `st.kv` is bound to the session's sub-pool slot.
#[allow(clippy::too_many_arguments)]
pub fn q4m_slot_prefill(
    weights: &ModelWeights,
    head: &Qwen4MoeMtpHead,
    gpu: &GpuDevice,
    sh: &mut Q4mShared,
    st: &mut Q4mSessState,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    ids: &[u32],
    start: usize,
) -> Result<ForwardResult> {
    anyhow::ensure!(!ids.is_empty(), "qwen4moe batch prefill: empty slice");
    let wide = HC * weights.hidden_size;
    anyhow::ensure!(st.h_prev.len() == wide, "qwen4moe batch prefill: begin_prefill was not called");
    anyhow::ensure!(st.pf_tokens.len() == start, "qwen4moe batch prefill: prefix {} != start {start}", st.pf_tokens.len());
    gc.ensure_paged_block_capacity_self(start + ids.len() - 1)?;
    let r = {
        let mut parts = sh.parts(&mut st.kv);
        let h_prev = &mut st.h_prev;
        let mut hook = |c: &ChunkRows<'_>| -> Result<()> {
            q4m_prefill_hook(weights, head, parts.reborrow(), gpu, wide, &mut h_prev[..], c)
        };
        prefill_qwen4moe_with(weights, ids, session, gpu, Some(&mut *gc), start, Some(&mut hook))?
    };
    let end = start + ids.len();
    st.pf_tokens.extend_from_slice(ids);
    if st.carry_puts {
        sh.carry.put(prefix_hash(&st.pf_tokens), end, st.h_prev.clone());
    }
    if st.hc_tail.is_none() {
        st.hc_tail = Some(gpu.alloc::<f32>(wide)?);
    }
    if let Some(t) = st.hc_tail.as_ref() {
        t.copy_from_host(&st.h_prev)?;
    }
    st.hc_src = Q4mHcSrc::Tail;
    st.mtp_pos = end;
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
fn generate_mtp_qwen4moe_body(
    weights: &ModelWeights,
    gpu: &GpuDevice,
    gc: &mut GpuSessionCache,
    session: &mut Session,
    prompt: &[u32],
    chunk: usize,
    max_new: usize,
    k: usize,
    scratch: &mut Qwen4MoeMtpScratch,
    mut resume: Q4mResume<'_>,
    is_stop: &dyn Fn(u32) -> bool,
    on_token: &mut dyn FnMut(u32) -> bool,
    bonus_hook: &mut dyn FnMut(u32) -> u32,
    draft_cap: &mut dyn FnMut() -> usize,
    dump: Option<&LogitsDump>,
    vision: Option<Q4mVisionPrefill<'_, '_>>,
) -> Result<MtpRunStats> {
    let resume_at = resume.start;
    let hidden = weights.hidden_size;
    let wide = crate::model::forward::qwen4moe_prefill::HC * hidden;
    let head = weights
        .qwen4moe
        .as_ref()
        .and_then(|g| g.mtp.as_ref())
        .ok_or_else(|| anyhow::anyhow!("qwen4moe MTP generate: no MTP head loaded"))?;
    let max_ctx = session.max_context;
    let mut stats = MtpRunStats { rounds: 0, drafted: 0, accepted: 0, max_run: 0, accept_hist: [0; K_MAX + 1], finish: Finish::Length };
    if max_new == 0 {
        return Ok(stats);
    }

    // MTP-hooked prefill. Row `r` of a slice pairs (h_{pos0 + r - 1}, e(t_{pos0 + r})); position 0 pairs a zero hidden.
    // On a resume the carry row h_{s-1} pairs the first suffix row; without it (head rows below `s` not exact)
    // that row pairs zeros (the Qwen3.6 E6 rule).
    let mut h_prev = vec![0.0f32; wide];
    if resume_at > 0 {
        if let Some(row) = resume.carry.take() {
            anyhow::ensure!(row.len() == wide, "qwen4moe MTP generate: carry row len {} != {wide}", row.len());
            h_prev.copy_from_slice(&row);
        }
    }
    let step = chunk.max(1);
    let mut logits: Vec<f32> = Vec::new();
    let mut start = resume_at;
    if let Some(v) = vision {
        // Visual prompt: one cold call, the tap writes the head rows of every slice (placeholder embeddings on the
        // image span). The tap starts at `next_pos` 0 and refuses a resumed slice, so a visual prompt never resumes.
        anyhow::ensure!(resume_at == 0, "qwen4moe MTP generate: a visual prompt prefills cold (resume start {resume_at})");
        gc.ensure_paged_block_capacity_self(prompt.len() - 1)?;
        // SAFETY: `scratch` outlives the call and is cleared below; the driver thread is its only user.
        unsafe { q4m_prefill_tap_install(&mut *scratch as *mut Qwen4MoeMtpScratch, 0, Vec::new()) };
        let r = crate::model::forward::qwen4moe_prefill::prefill_qwen4moe_vit_cut(
            weights, prompt, session, gpu, Some(&mut *gc), 0, v.pending_vits, v.computed_embeddings, v.cuts,
        );
        let tapped = q4m_prefill_tap_state();
        q4m_prefill_tap_clear();
        let r = r?;
        let (next_pos, row) = tapped.ok_or_else(|| anyhow::anyhow!("qwen4moe MTP generate: the prefill tap was lost"))?;
        anyhow::ensure!(
            next_pos == prompt.len(),
            "qwen4moe MTP generate: the head KV is filled to {next_pos} of {} prompt rows", prompt.len()
        );
        if row.len() == wide {
            h_prev.copy_from_slice(&row);
        }
        logits = r.logits;
        start = prompt.len();
    }
    while start < prompt.len() {
        let end = crate::model::mtp_qwen4moe_policy::q4m_prefill_chunk_end(start, step, prompt.len(), resume.prompt_end_rung);
        let ids = &prompt[start..end];
        gc.ensure_paged_block_capacity_self(start + ids.len() - 1)?;
        let mut hook = |c: &ChunkRows<'_>| -> Result<()> {
            q4m_prefill_hook(weights, head, scratch.parts(), gpu, wide, &mut h_prev, c)
        };
        let r = prefill_qwen4moe_with(weights, ids, session, gpu, Some(&mut *gc), start, Some(&mut hook))?;
        logits = r.logits;
        let before = start;
        start += ids.len();
        if resume.carry_puts {
            scratch.carry.put(prefix_hash(&prompt[..start]), start, h_prev.clone());
        }
        if let Some(cb) = resume.on_chunk_end.as_mut() {
            cb(&mut *gc, start, before);
        }
    }
    anyhow::ensure!(session.pos == prompt.len(), "qwen4moe MTP prefill ended at pos {} != {}", session.pos, prompt.len());

    // First token: greedy argmax of the last prefill row (the AR path's first-token rule), through the stop path.
    // Lowest index of the maximum, NaN never chosen (strict `>`, as the GPU argmax and `laiath-sampling`).
    // Sampled request: the picker draws it from that row (one draw, as AR).
    let mut picker = resume.sampler.take();
    let first = if let Some(p) = picker.as_mut() {
        p.first(&mut logits)
    } else {
        let (mut best, mut best_v) = (0u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best = i as u32;
                best_v = v;
            }
        }
        best
    };
    if let Some(d) = dump {
        let row: &[f32] = if d.writes_rows() { &logits } else { &[] };
        d.write_row(Phase::Prefill, 0, prompt.len() - 1, row, first);
    }
    let mut emitted: Vec<u32> = Vec::new();
    let first_emit = {
        let mut wrapped = |t: u32| -> bool {
            emitted.push(t);
            on_token(t)
        };
        emit_one(first, is_stop, &mut wrapped)
    };
    match first_emit {
        Emit::Continue => {}
        Emit::Stop => {
            stats.finish = Finish::Stop;
            return Ok(stats);
        }
        Emit::Cancel => {
            stats.finish = Finish::Cancel;
            return Ok(stats);
        }
    }
    if let Some(p) = picker.as_mut() {
        p.push(first);
    }

    let b2 = B2::get();
    // b2.ple: the PLE table rows (host mmap) of each next-verify token are faulted in by a helper thread while the
    // GPU runs the draft calls, so the verify's own gather (`ple_block`) finds them resident. Mmap source only.
    let ple_table: Option<(&[u8], usize)> = match weights.qwen4moe.as_ref() {
        Some(g4) if b2.ple && g4.ple_source == crate::model::arch::qwen4moe_ple::PleSourceKind::Mmap => {
            weights.weight_cache().map(|wc| (wc.slice_tensor(&g4.ple.info, g4.ple.table_bytes()), g4.ple.row_bytes))
        }
        _ => None,
    };
    std::thread::scope(|scope| {
        let warm = ple_table.map(|(table, row_bytes)| {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<[i32; PLE_N_HEADS]>>();
            scope.spawn(move || ple_warm_worker(rx, table, row_bytes));
            tx
        });
        let mut model = GpuSpec {
            weights, head, gpu, gc, session, sc: scratch, wide, vocab: weights.vocab_size, max_ctx,
            hc_rows: h_prev, chain_stream: Vec::new(), chain_pos: 0, pre_pos: 0,
            no_replay: false, pre_gc_ple: Vec::new(), pre_sess_ple: Vec::new(),
            want_logits: dump.map_or(false, |d| d.writes_rows()), verify_logits: None, dump,
            prompt_len: prompt.len(), committed: 1, last_ids: Vec::new(), kept: 0, err: None, picker, rows_dev: None,
            b2, hc_dev: None, chain_dev: None, warm, warm_hist: Vec::new(),
        };
        MTP_REPLAY_ROWS.store(0, Ordering::Relaxed);
        MTP_REPLAY_MISSES.store(0, Ordering::Relaxed);
        let wait0 = weights.qwen4moe.as_ref().and_then(|g| g.ple_prefetch.as_ref()).map(|p| p.stats().wait_us_total);
        let mut wrapped = |t: u32| -> bool {
            emitted.push(t);
            on_token(t)
        };
        let stats = run_rounds(&mut model, first, k, max_new - 1, is_stop, &mut wrapped, bonus_hook, draft_cap);
        if let (Some(w0), Some(pf)) = (wait0, weights.qwen4moe.as_ref().and_then(|g| g.ple_prefetch.as_ref())) {
            MTP_PLE_WAIT_US.store(pf.stats().wait_us_total.saturating_sub(w0), Ordering::Relaxed);
        }
        // Decode end (head rows of the last round's commits, carry row h_{F-1}): before the GDN settle below,
        // while the last verify's stream rows are still valid.
        let end = if model.err.is_none() && stats.finish != Finish::Cancel {
            Some(model.decode_end(stats.rounds, prompt, &emitted, is_stop, resume.carry_puts))
        } else {
            None
        };
        // LAIATH_Q4M_VERIFY_GDN_COMMIT: give the cache its own GDN state buffers back before anyone else uses it
        // (the decode-end rung capture below reads them).
        let settled = model.sc.row_snaps.settle(model.gc);
        // Dropping the model drops the sender: the worker drains and exits, the scope joins it.
        if let Some(e) = model.err.take() {
            return Err(e);
        }
        settled?;
        let Some(end) = end else {
            return Ok(stats);
        };
        let f = end?;
        let p = prompt.len();
        if let Some(out) = resume.committed.as_mut() {
            out.clear();
            out.extend_from_slice(&emitted[..f - p]);
        }
        if f > p {
            if let Some(cb) = resume.on_decode_end.as_mut() {
                cb(&mut *model.gc, f, p);
            }
        }
        Ok(stats)
    })
}

/// b2.ple worker: for every posted token, read the first and last byte of each of its PLE table rows (a page
/// fault brings the row in from the mapped file); exits when the sender is dropped.
fn ple_warm_worker(rx: std::sync::mpsc::Receiver<Vec<[i32; PLE_N_HEADS]>>, table: &[u8], row_bytes: usize) {
    for ids in rx {
        for &id in ids.iter().flatten() {
            let lo = (id.max(0) as usize).saturating_mul(row_bytes);
            if row_bytes == 0 || lo.saturating_add(row_bytes) > table.len() {
                continue;
            }
            // SAFETY: lo .. lo + row_bytes lies inside `table`.
            unsafe {
                std::ptr::read_volatile(table.as_ptr().add(lo));
                std::ptr::read_volatile(table.as_ptr().add(lo + row_bytes - 1));
            }
        }
    }
}

/// Copies rows `[0, rows)` of head-pool block `src_block` into block `dst_block` (layer 0 of the Qwen4Moe MTP
/// backing: K, V and the indexer rows): the copy-on-write tail of a radix hit whose rung is not page-aligned.
pub fn copy_head_tail_rows(backing: &SharedKvBacking, src_block: usize, dst_block: usize, rows: usize) -> Result<()> {
    if src_block == dst_block || rows == 0 {
        return Ok(());
    }
    anyhow::ensure!(rows <= backing.page_size, "copy_head_tail_rows: rows {rows} > page {}", backing.page_size);
    anyhow::ensure!(
        src_block < backing.total_blocks && dst_block < backing.total_blocks,
        "copy_head_tail_rows: block {src_block}->{dst_block} outside {}",
        backing.total_blocks
    );
    anyhow::ensure!(!backing.idx.is_empty() && backing.kv_stride == KV_STRIDE, "copy_head_tail_rows: not a Qwen4Moe head pool");
    let page = backing.page_size;
    let copy = |base: *mut u16, stride: usize| -> Result<()> {
        let n = (rows * stride * std::mem::size_of::<u16>()) as i64;
        let (src, dst) = unsafe { (base.add(src_block * page * stride), base.add(dst_block * page * stride)) };
        let rc = unsafe { laiath_kernels::gpu::laiath_gpu_memcpy_d2d(dst as *mut u8, src as *const u8, n) };
        anyhow::ensure!(rc == 0, "copy_head_tail_rows: d2d copy failed rc={rc}");
        Ok(())
    };
    copy(backing.k_mut_ptr(0), KV_STRIDE)?;
    copy(backing.v_mut_ptr(0), KV_STRIDE)?;
    copy(backing.idx_mut_ptr(0), backing.idx_row)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::forward::qwen4moe::decode_step_qwen4moe;
    use crate::model::forward::qwen4moe_mtp::{mtp_forward_qwen4moe, HcIn, MtpNeed};
    use crate::model::forward::qwen4moe_prefill::{
        prefill_qwen4moe_with, ChunkRows, QWEN4MOE_GPU_TEST_LOCK,
    };
    use crate::model::forward::qwen4moe_verify::verify_qwen4moe;
    use crate::model::forward_result::DecodeOpts;
    use crate::model::gguf::GgufFile;

    /// The tap refuses a slice that does not start at its `next_pos` (a radix resume or a skipped chunk), so a visual
    /// prompt prefills cold; the equal case is accepted (positive control).
    #[test]
    fn q4m_tap_rejects_resumed_chunk() {
        assert!(tap_chunk_start_ok(0, 0).is_ok());
        assert!(tap_chunk_start_ok(512, 512).is_ok());
        let e = tap_chunk_start_ok(256, 0).unwrap_err().to_string();
        assert!(e.contains("slice at 256") && e.contains("filled to 0"), "{e}");
        assert!(tap_chunk_start_ok(0, 256).is_err());
    }

    /// U1 (D19): acquire / release hand out the lowest free index, an index is stable until released.
    #[test]
    fn scratch_pool_slot_index_stable() {
        let mut a = SlotAllocator::new(4);
        assert_eq!((a.acquire(), a.acquire(), a.acquire()), (Some(0), Some(1), Some(2)));
        a.release(1);
        assert_eq!(a.acquire(), Some(1), "a released index is reused first");
        assert_eq!(a.acquire(), Some(3));
        assert_eq!(a.acquire(), None, "n_sets exhausted");
        a.release(0);
        a.release(0); // double release is a no-op
        a.release(99); // out of range is a no-op
        assert_eq!(a.acquire(), Some(0));
        assert_eq!(a.acquire(), None);
    }

    /// Per-set block tables of the shared MTP backing start 16 B aligned for any max_ctx (max_ctx 10000:
    /// 157 blocks, the unpadded set-1 table sat at 628 B and `laiath_q4m_idx_attn_rows` returned -4) and map
    /// set i, block b to page i * n_blocks + b.
    #[test]
    fn mtp_set_tables_aligned_and_identity_per_set() {
        for max_ctx in [512usize, 8192, 10000, 10049, 65536] {
            let nb = max_ctx.div_ceil(MTP_PAGE);
            let (stride, t) = mtp_set_tables(nb, 4);
            assert!(stride >= nb && (stride * std::mem::size_of::<i32>()) % 16 == 0, "max_ctx {max_ctx}");
            assert_eq!(t.len(), 4 * stride);
            for set in 0..4 {
                for b in 0..nb {
                    assert_eq!(t[set * stride + b] as usize, set * nb + b, "max_ctx {max_ctx} set {set} b {b}");
                }
            }
        }
    }

    const CTX: usize = 512;
    const IDX_ROW: usize = laiath_kernels::qwen4exp_indexer::IDX_ROW;
    const KPOOL: usize = laiath_kernels::qwen4exp_indexer::KPOOL;

    /// Field order = drop order: the weights go before the device.
    struct Fx {
        weights: ModelWeights,
        gpu: GpuDevice,
    }

    fn fixture() -> Fx {
        let path = std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF must name the first GGUF shard");
        let gguf = GgufFile::open(&path).expect("open gguf");
        let gpu = GpuDevice::init().expect("GPU init");
        let mut weights = ModelWeights::load(&gguf, &gpu).expect("load weights");
        weights.convert_layers_q8_to_soa(&gpu).expect("convert_layers_q8_to_soa");
        assert!(weights.qwen4moe.as_ref().is_some_and(|g| g.mtp.is_some()), "MTP head not loaded (LAIATH_NO_MTP set?)");
        Fx { weights, gpu }
    }

    fn fresh(fx: &Fx) -> (Session, GpuSessionCache) {
        let w = &fx.weights;
        let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, CTX, w.config.gdn_geometry());
        let gc = GpuSessionCache::from_session_standalone(&session, w, &fx.gpu).expect("gpu cache");
        (session, gc)
    }

    /// Repeated-block prompt (the in-context copy makes the continuation decisive).
    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 + ((i % 16) * 131 + i / 16) % 5000).collect()
    }

    fn argmax_of(v: &[f32]) -> usize {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap()
    }

    fn d2h_f32(ptr: *const f32, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        unsafe {
            laiath_kernels::gpu::laiath_gpu_memcpy_d2h_raw(v.as_mut_ptr() as *mut u8, ptr as *const u8, (n * 4) as i64);
        }
        v
    }

    /// Prefill with the hook on, in calls of at most `MTP_M_MAX` (64) prompt rows; returns the first greedy token
    /// and `h_{P-1}` (the last row's 8192 stream). A single P > 64 chunk takes the m > 64 oneDNN arms, which are
    /// not bit-stable run to run (utils.rs `quant_matvec_batched_soa_kq_no_onednn` doc; DA-21 bounds determinism to
    /// passes of <= 64 rows), so two such twins already differ before any snapshot; 64-row calls are bit-equal.
    fn prefill(fx: &Fx, ids: &[u32], session: &mut Session, gc: &mut GpuSessionCache) -> (u32, Vec<f32>) {
        prefill_steps(fx, ids, session, gc, MTP_M_MAX)
    }

    /// `prefill` in calls of at most `step` prompt tokens (each call's chunk is <= `step` rows).
    fn prefill_steps(fx: &Fx, ids: &[u32], session: &mut Session, gc: &mut GpuSessionCache, step: usize) -> (u32, Vec<f32>) {
        let wide = crate::model::forward::qwen4moe_prefill::HC * fx.weights.hidden_size;
        let mut h_last = Vec::new();
        let mut logits = Vec::new();
        let mut start = 0usize;
        while start < ids.len() {
            let n = step.min(ids.len() - start);
            gc.ensure_paged_block_capacity_self(start + n - 1).expect("paged blocks");
            let mut hook = |c: &ChunkRows<'_>| -> Result<()> {
                h_last = d2h_f32(unsafe { c.hc_rows.add((c.m - 1) * wide) }, wide);
                Ok(())
            };
            let r = prefill_qwen4moe_with(&fx.weights, &ids[start..start + n], session, &fx.gpu, Some(&mut *gc), start, Some(&mut hook))
                .expect("prefill step");
            logits = r.logits;
            start += n;
        }
        (argmax_of(&logits) as u32, h_last)
    }

    /// Every snapshotted buffer (and, with `main_kv`, the positional rows below `pos`) as f32 values, named.
    /// u16 / u32 entries are widened exactly. FA / index rows: K / V rows `< pos`, the raw index half `< pos` and the
    /// pooled index half of the groups complete at `pos` (rows `< 4 * (pos / 4)`).
    struct Dump(Vec<(String, Vec<f32>)>);

    fn u16s(v: &[u16]) -> Vec<f32> {
        v.iter().map(|x| *x as f32).collect()
    }

    fn rd<T: Copy + Default>(b: &DeviceBuffer<T>) -> Vec<T> {
        let mut v = vec![T::default(); b.len()];
        b.copy_to_host(&mut v).expect("readback");
        v
    }

    /// Row `t` of a paged pool of `stride` words per row: (offset of the row in the buffer).
    fn row_off(table: &[i32], page: usize, t: usize, stride: usize) -> usize {
        (table[t / page] as usize * page + t % page) * stride
    }

    fn push_rows(
        d: &mut Vec<(String, Vec<f32>)>, tag: &str, k: &[u16], v: &[u16], idx: &[u16], off: &dyn Fn(usize, usize) -> usize,
        kv_stride: usize, pos: usize,
    ) {
        let (mut kk, mut vv, mut raw, mut pooled) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for t in 0..pos {
            let o = off(t, kv_stride);
            kk.extend_from_slice(&k[o..o + kv_stride]);
            vv.extend_from_slice(&v[o..o + kv_stride]);
            let oi = off(t, IDX_ROW);
            raw.extend_from_slice(&idx[oi..oi + IDX_ROW / 2]);
            if t < KPOOL * (pos / KPOOL) {
                pooled.extend_from_slice(&idx[oi + IDX_ROW / 2..oi + IDX_ROW]);
            }
        }
        d.push((format!("{tag}.k"), u16s(&kk)));
        d.push((format!("{tag}.v"), u16s(&vv)));
        d.push((format!("{tag}.idx_raw"), u16s(&raw)));
        d.push((format!("{tag}.idx_pooled"), u16s(&pooled)));
    }

    fn dump(gc: &GpuSessionCache, session: &Session, sc: Option<&Qwen4MoeMtpScratch>) -> Dump {
        let cat = |v: &[DeviceBuffer<f32>]| v.iter().flat_map(|b| rd(b)).collect::<Vec<f32>>();
        let cat16 = |v: &[DeviceBuffer<u16>]| v.iter().flat_map(|b| u16s(&rd(b))).collect::<Vec<f32>>();
        let mut d: Vec<(String, Vec<f32>)> = vec![
            ("gdn_states".into(), cat(&gc.gdn_states)),
            ("gdn_conv_states".into(), cat(&gc.gdn_conv_states)),
            ("gdn_states_bf16".into(), cat16(&gc.gdn_states_bf16)),
            ("gdn_conv_states_bf16".into(), cat16(&gc.gdn_conv_states_bf16)),
            ("ple_conv_state".into(), gc.ple_conv_state.as_ref().map(rd).unwrap_or_default()),
            ("gc.ple_history".into(), gc.ple_history.iter().map(|x| *x as f32).collect()),
            ("session.ple_history".into(), session.ple_history.iter().map(|x| *x as f32).collect()),
            ("session.pos".into(), vec![session.pos as f32]),
        ];
        let backing = gc.fa_backing.as_ref().expect("fa_backing");
        let tables = gc.fa_block_tables.as_ref().expect("fa_block_tables");
        for rank in 0..backing.k.len() {
            let (k, v, idx) = (rd(&backing.k[rank]), rd(&backing.v[rank]), rd(&backing.idx[rank]));
            let stride = backing.kv_stride_for(rank);
            let (table, page) = (&tables[rank], gc.page_size);
            push_rows(
                &mut d, &format!("fa{rank}"), &k, &v, &idx, &|t, s| row_off(table, page, t, s), stride, session.pos,
            );
        }
        if let Some(sc) = sc {
            let (k, v, idx) = sc.kv.read_back_for_test().expect("mtp kv");
            // identity block table: row t sits at t * stride
            push_rows(&mut d, "mtp", &k, &v, &idx, &|t, s| t * s, KV_STRIDE, session.pos);
        }
        Dump(d)
    }

    /// Prints `max_abs_diff <buffer>=<v>` per buffer and returns the names that differ.
    fn compare(tag: &str, a: &Dump, b: &Dump) -> Vec<String> {
        let mut bad = Vec::new();
        assert_eq!(a.0.len(), b.0.len());
        for ((na, va), (nb, vb)) in a.0.iter().zip(&b.0) {
            assert_eq!(na, nb);
            assert_eq!(va.len(), vb.len(), "{tag} {na}: length {} != {}", va.len(), vb.len());
            let m = va.iter().zip(vb).fold(0.0f32, |m, (x, y)| {
                if x.to_bits() == y.to_bits() { m } else if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) }
            });
            println!("{tag} max_abs_diff {na}={m:e} (n={})", va.len());
            if m != 0.0 {
                bad.push(na.clone());
            }
        }
        bad
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0.0f32, |m, (x, y)| {
            if x.to_bits() == y.to_bits() { m } else if (x - y).is_nan() { f32::INFINITY } else { m.max((x - y).abs()) }
        })
    }

    fn decode(fx: &Fx, tok: u32, s: &mut Session, gc: &mut GpuSessionCache) -> Vec<f32> {
        gc.ensure_paged_block_capacity_self(s.pos).expect("paged blocks (decode)");
        decode_step_qwen4moe(&fx.weights, tok, s, &fx.gpu, Some(gc), DecodeOpts::default()).expect("decode").logits
    }

    fn verify(fx: &Fx, ids: &[u32], s: &mut Session, gc: &mut GpuSessionCache) -> crate::model::forward::qwen4moe_verify::VerifyOut {
        gc.ensure_paged_block_capacity_self(s.pos + ids.len() - 1).expect("paged blocks (verify)");
        verify_qwen4moe(&fx.weights, ids, s, &fx.gpu, gc, true, true).expect("verify")
    }

    /// U1 (R7): take -> verify 3 tokens -> restore: every snapshotted device buffer byte-equal, `session.pos` equal.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn restore_is_exact() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let ids = prompt(200);
        let (mut s, mut gc) = fresh(&fx);
        let (x0, _) = prefill(&fx, &ids, &mut s, &mut gc);
        let mut snap = Qwen4MoeSnapshot::new();
        snap.ensure(&fx.gpu, &gc).expect("ensure");
        gc.flush_gdn_f32_shadow();
        let before = dump(&gc, &s, None);
        snap.take(&mut gc, &s).expect("take");
        verify(&fx, &[x0, 1111, 2222], &mut s, &mut gc);
        assert_eq!(s.pos, ids.len() + 3);
        let moved = dump(&gc, &s, None);
        // positive control: the verify did move the recurrent state, so the restore below has something to undo.
        // Only the snapshotted (non-positional) entries: the FA rows are dumped up to `session.pos`, which the
        // verify moved by 3, so their lengths differ.
        let recurrent = |d: &Dump| Dump(d.0.iter().filter(|(n, _)| !n.starts_with("fa")).cloned().collect());
        let moved_bad = compare("U1 moved", &recurrent(&before), &recurrent(&moved));
        assert!(moved_bad.iter().any(|n| n == "gdn_states"), "verify left gdn_states unchanged (vacuous test)");
        snap.restore(&mut gc, &mut s).expect("restore");
        gc.flush_gdn_f32_shadow();
        let after = dump(&gc, &s, None);
        let bad = compare("U1", &before, &after);
        assert_eq!(s.pos, ids.len());
        // the positional rows below the restored pos are untouched by the verify (rows >= pos are not compared)
        assert!(bad.is_empty(), "restore is not exact for {bad:?}");
    }

    /// U2 (R7): after restore a decode of t gives the same logits (max abs diff 0) as a session that never verified.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn restore_then_decode_equals_clean() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let ids = prompt(200);
        let (mut a, mut ga) = fresh(&fx);
        let (x0, _) = prefill(&fx, &ids, &mut a, &mut ga);
        let (mut b, mut gb) = fresh(&fx);
        prefill(&fx, &ids, &mut b, &mut gb);
        let mut snap = Qwen4MoeSnapshot::new();
        snap.ensure(&fx.gpu, &ga).expect("ensure");
        snap.take(&mut ga, &a).expect("take");
        verify(&fx, &[x0, 1111, 2222], &mut a, &mut ga);
        snap.restore(&mut ga, &mut a).expect("restore");
        let la = decode(&fx, x0, &mut a, &mut ga);
        let lb = decode(&fx, x0, &mut b, &mut gb);
        let d = max_abs(&la, &lb);
        println!("U2 argmax a={} b={} logits max_abs_diff={d:e}", argmax_of(&la), argmax_of(&lb));
        assert_eq!(argmax_of(&la), argmax_of(&lb));
        assert_eq!(d, 0.0, "decode after restore differs from the clean session");
        assert_eq!(a.pos, b.pos);
    }

    /// U3 (R7/R5, RT-1/RT-19/RT-20/RT-35): rollback + replay equals a clean twin at P = 200 / 62 / 61, over the
    /// whole snapshotted state, FA K/V + index rows, MTP KV rows and the next decode logits.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn rollback_replay_equals_clean_twin() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = crate::model::forward::qwen4moe_prefill::HC * w.hidden_size;
        let head = w.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head");
        let mut failures: Vec<String> = Vec::new();
        for p in [200usize, 62, 61] {
            let ids = prompt(p);
            let (mut a, mut ga) = fresh(&fx);
            let (x0, h_prev) = prefill(&fx, &ids, &mut a, &mut ga);
            let (mut b, mut gb) = fresh(&fx);
            prefill(&fx, &ids, &mut b, &mut gb);
            let mut sca = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch a");
            let mut scb = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch b");
            sca.kv.zero_for_test().expect("zero");
            scb.kv.zero_for_test().expect("zero");
            // arbitrary drafts: the state equality does not depend on their being the greedy continuation
            let spec = [x0, ids[3], ids[7], ids[11], ids[15]];
            let mtp = |sc: &mut Qwen4MoeMtpScratch, h: Vec<f32>, toks: &[u32]| {
                mtp_forward_qwen4moe(w, head, sc, HcIn::Host(&h), toks, p, MtpNeed::KvOnly, &fx.gpu).expect("mtp call");
            };

            // Session A: take, verify the 5-row window, speculative MTP rows, restore, replay [x0, d1].
            sca.snapshot.ensure(&fx.gpu, &ga).expect("snapshot ensure");
            sca.snapshot.take(&mut ga, &a).expect("take");
            let va = verify(&fx, &spec, &mut a, &mut ga);
            let h5 = va.hc_rows.expect("hc rows");
            mtp(&mut sca, [h_prev.clone(), h5[..4 * wide].to_vec()].concat(), &spec);
            sca.snapshot.restore(&mut ga, &mut a).expect("restore");
            assert_eq!(a.pos, p);
            let va2 = verify(&fx, &spec[..2], &mut a, &mut ga);
            mtp(&mut sca, [h_prev.clone(), va2.hc_rows.clone().expect("hc rows")[..wide].to_vec()].concat(), &spec[..2]);

            // Session B: clean twin.
            let vb = verify(&fx, &spec[..2], &mut b, &mut gb);
            mtp(&mut scb, [h_prev.clone(), vb.hc_rows.clone().expect("hc rows")[..wide].to_vec()].concat(), &spec[..2]);

            assert_eq!((a.pos, b.pos), (p + 2, p + 2));
            let tag = format!("U3 P={p}");
            let bad = compare(&tag, &dump(&ga, &a, Some(&sca)), &dump(&gb, &b, Some(&scb)));
            failures.extend(bad.into_iter().map(|n| format!("P={p} {n}")));

            // Next two decodes: logits byte-equal; for P=61 the first one completes group 60..63, so the pooled
            // row of that group is compared afterwards (the dump covers every group complete at pos).
            let n1 = vb.argmax[1];
            let (l1a, l1b) = (decode(&fx, n1, &mut a, &mut ga), decode(&fx, n1, &mut b, &mut gb));
            let d1 = max_abs(&l1a, &l1b);
            println!("{tag} max_abs_diff decode1_logits={d1:e}");
            if d1 != 0.0 { failures.push(format!("P={p} decode1_logits")); }
            let bad = compare(&format!("{tag} after decode1"), &dump(&ga, &a, None), &dump(&gb, &b, None));
            failures.extend(bad.into_iter().map(|n| format!("P={p} after-decode1 {n}")));
            let n2 = argmax_of(&l1b) as u32;
            let (l2a, l2b) = (decode(&fx, n2, &mut a, &mut ga), decode(&fx, n2, &mut b, &mut gb));
            let d2 = max_abs(&l2a, &l2b);
            println!("{tag} max_abs_diff decode2_logits={d2:e}");
            if d2 != 0.0 { failures.push(format!("P={p} decode2_logits")); }
        }
        assert!(failures.is_empty(), "rollback + replay differs from the clean twin: {failures:?}");
    }

    /// Perf round 2: no-replay rollback (per-row verify snapshots, restore slot a) against a clean twin that
    /// verifies only the accepted rows. Bit equality is not expected (the kept rows come from an m = 5 batch);
    /// asserted: session.pos and PLE histories exact, every buffer finite, next two greedy decodes agree.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn row_snap_rollback_matches_clean_twin() {
        use crate::model::forward::qwen4moe_verify::verify_qwen4moe_snap;
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let keep = w.qwen4moe.as_ref().map_or(0, |g| g.ple_params.ngram_size.saturating_sub(1));
        let mut failures: Vec<String> = Vec::new();
        for p in [200usize, 61] {
            let ids = prompt(p);
            let (mut a, mut ga) = fresh(&fx);
            let (x0, _h) = prefill(&fx, &ids, &mut a, &mut ga);
            let (mut b, mut gb) = fresh(&fx);
            prefill(&fx, &ids, &mut b, &mut gb);
            let mut sca = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch a");
            let spec = [x0, ids[3], ids[7], ids[11], ids[15]];

            // Session A: verify 5 rows with row snapshots, keep rows 0..=1.
            sca.row_snaps.ensure(&fx.gpu, &ga, spec.len() - 1).expect("row snaps ensure");
            crate::model::forward::qwen4moe::ple_history_sync(&ga.ple_history, &mut a.ple_history);
            let (pre_g, pre_s) = (ga.ple_history.clone(), a.ple_history.clone());
            ga.ensure_paged_block_capacity_self(a.pos + spec.len() - 1).expect("paged blocks");
            verify_qwen4moe_snap(w, &spec, &mut a, &fx.gpu, &mut ga, true, true, Some(&sca.row_snaps)).expect("verify snap");
            sca.row_snaps.restore(1, &mut ga).expect("restore");
            // K-M14 lazy commit: apply the kept rows to the live states before they are read.
            sca.row_snaps.settle(&mut ga).expect("settle");
            let (mut gh, mut sh) = (pre_g, pre_s);
            for &t in &spec[..2] {
                crate::model::forward::qwen4moe_prefill::push_keep(&mut gh, t, keep);
                crate::model::forward::qwen4moe_prefill::push_keep(&mut sh, t, keep);
            }
            ga.ple_history = gh;
            a.ple_history = sh;
            a.pos = p + 2;
            fx.gpu.sync();

            // Session B: clean twin.
            let vb = verify(&fx, &spec[..2], &mut b, &mut gb);
            fx.gpu.sync();
            assert_eq!((a.pos, b.pos), (p + 2, p + 2));
            let tag = format!("U-RS P={p}");
            let (da, db) = (dump(&ga, &a, None), dump(&gb, &b, None));
            compare(&tag, &da, &db);
            for ((n, va), (_, vb2)) in da.0.iter().zip(&db.0) {
                if n.contains("ple_history") && va != vb2 { failures.push(format!("P={p} {n} differs")); }
                if va.iter().any(|x| !x.is_finite()) { failures.push(format!("P={p} {n} non-finite")); }
            }
            let n1 = vb.argmax[1];
            let (l1a, l1b) = (decode(&fx, n1, &mut a, &mut ga), decode(&fx, n1, &mut b, &mut gb));
            println!("{tag} max_abs_diff decode1_logits={:e}", max_abs(&l1a, &l1b));
            let (g1a, g1b) = (argmax_of(&l1a), argmax_of(&l1b));
            if g1a != g1b { failures.push(format!("P={p} decode1 argmax {g1a} != {g1b}")); }
            let n2 = g1b as u32;
            let (l2a, l2b) = (decode(&fx, n2, &mut a, &mut ga), decode(&fx, n2, &mut b, &mut gb));
            println!("{tag} max_abs_diff decode2_logits={:e}", max_abs(&l2a, &l2b));
            let (g2a, g2b) = (argmax_of(&l2a), argmax_of(&l2b));
            if g2a != g2b { failures.push(format!("P={p} decode2 argmax {g2a} != {g2b}")); }
        }
        assert!(failures.is_empty(), "row-snapshot rollback differs from the clean twin: {failures:?}");
    }

    /// 2b1.kl_mean.decode_pair (thresholds.json:2), pair v-q, plan.md 11b-r6.
    const U2_KL_MEAN_MAX: f64 = 0.01;
    const U2_KL_MAX: f64 = 0.1; // 2b1.kl_max (thresholds.json:6-7), PROXY row; plan.md 11b-r7

    /// `KL(p || q)` over the full vocab, f64 log-softmax (the `me_metrics.kl(ref, cand)` direction);
    /// a term with p = 0 adds 0 (0 * log 0 = 0).
    fn kl_rows(p: &[f32], q: &[f32]) -> f64 {
        fn lse(v: &[f32]) -> f64 {
            let m = v.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x as f64));
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        }
        let (lp, lq) = (lse(p), lse(q));
        p.iter().zip(q).map(|(&a, &b)| {
            let la = a as f64 - lp;
            if la.exp() == 0.0 {
                return 0.0;
            }
            la.exp() * (la - (b as f64 - lq))
        }).sum()
    }

    fn jsonl_field(line: &str, key: &str) -> u64 {
        let pat = format!("\"{key}\":");
        let at = line.find(&pat).unwrap_or_else(|| panic!("no {key} in {line}")) + pat.len();
        let digits: String = line[at..].chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().unwrap_or_else(|_| panic!("bad {key} in {line}"))
    }

    /// A sampled loop with `top_k = 1` draws the argmax of every row, so it emits the greedy loop's tokens while
    /// running the device draw, the first-token draw and the picker history.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn q4m_mtp_sampled_top1_equals_greedy() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let ids = prompt(32);
        const N: usize = 48;

        let run = |sampler: Option<SampledPicker>| -> (Vec<u32>, MtpRunStats) {
            let (mut s, mut gc) = fresh(&fx);
            let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch");
            let mut got: Vec<u32> = Vec::new();
            let resume = Q4mResume {
                start: 0, carry: None, shared: None, on_chunk_end: None, carry_puts: true, on_decode_end: None,
                committed: None, sampler, prompt_end_rung: None,
            };
            let st = generate_mtp_qwen4moe(
                w, &fx.gpu, &mut gc, &mut s, &ids, 2048, N, 3, &mut sc, resume, &|_| false,
                &mut |t| {
                    got.push(t);
                    true
                },
                &mut |t| t,
                &mut || usize::MAX,
                None,
            )
            .expect("generate_mtp_qwen4moe");
            (got, st)
        };
        let params = laiath_sampling::SamplingParams {
            temperature: 1.0, top_p: 1.0, top_k: 1, presence_penalty: 0.0, frequency_penalty: 0.0,
        };
        let stop = crate::model::mtp_qwen4moe_policy::StopMask {
            arch: crate::model::config::ModelArch::Qwen4Moe,
            model_name: String::new(),
            eos: u32::MAX,
            extra: Vec::new(),
        };
        let (greedy, _) = run(None);
        let (sampled, st) = run(Some(SampledPicker::new(params, Vec::new(), 7, stop)));
        assert_eq!(greedy.len(), N);
        assert_eq!(sampled, greedy, "top_k 1 draws must be the greedy tokens");
        assert!(st.drafted > 0 && st.accepted > 0, "no speculative round ran: drafted={} accepted={}", st.drafted, st.accepted);
    }

    /// WP6 U2 (R1), reference rule plan.md 11b-r6: `generate_mtp_qwen4moe` (32-token prompt, 48 new tokens,
    /// K = 1 and 3) dumps its logits rows; (1) every emitted id is the argmax of the row it was emitted from (exact),
    /// (2) the teacher-forced AR decode row p_i (fresh session, S1 prefill, then `decode_step_qwen4moe` of
    /// `got[i-1]`) has KL(p_i || q_i) mean <= U2_KL_MEAN_MAX and max <= U2_KL_MAX (the snapshot verify runs the AR
    /// decode order, so the MTP loop == AR is the contract, WP-S1q12 C-SOLO1); the non-snapshot verify(m=1) row v_i
    /// KL is printed only (diagnostic; that chain is the prefill kernel order), (3) per K accepted >= 1 and drafted >
    /// accepted (accept and rollback + replay both ran).
    /// Plan.md 11b-r7/11b-r8 add: (4) K=3 accepts a run of >= 2 drafts in one round (`max_run >= 2`; per K `max_run`
    /// and `accept_hist` are printed); (5) the max bound is 0.1 (`2b1.kl_max`, a PROXY row); (6) NaN-safe: KL terms
    /// with p = 0 add 0, every KL is finite, every bound is written `!(x <= bound)`; (7) p-v KL is printed next to
    /// p-q; (8) four same-gate fault controls (`stale_draft`, `dropped_id`, `stale_state`, `substituted_id`) built
    /// from the K=1 chain must be rejected, else the gate lacks power (a missing K=1 reference is a failure).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn loop_matches_ar() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let ids = prompt(32);
        const N: usize = 48;

        let mut failures: Vec<String> = Vec::new();
        let vocab = w.vocab_size;
        let mut got_k1: Option<Vec<u32>> = None;
        let mut v_k1: Option<Vec<Vec<f32>>> = None;
        for k in [1usize, 3] {
            let dir = format!("{}_k{k}", concat!(env!("CARGO_MANIFEST_DIR"), "/../../../.laiath/tmp/q4m_u2_dump"));
            let (mut s, mut gc) = fresh(&fx);
            let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch");
            let mut got: Vec<u32> = Vec::new();
            let dump = LogitsDump::open(std::path::Path::new(&dir), false).expect("open dump");
            let st = generate_mtp_qwen4moe(
                w, &fx.gpu, &mut gc, &mut s, &ids, 2048, N, k, &mut sc, Q4mResume { start: 0, carry: None, shared: None, on_chunk_end: None, carry_puts: true, on_decode_end: None, committed: None, sampler: None, prompt_end_rung: None }, &|_| false,
                &mut |t| {
                    got.push(t);
                    true
                },
                &mut |t| t,
                &mut || usize::MAX,
                Some(&dump),
            )
            .expect("generate_mtp_qwen4moe");
            drop(dump);
            println!("K={k} rounds={} drafted={} accepted={} finish={:?}", st.rounds, st.drafted, st.accepted, st.finish);
            if got.len() != N {
                failures.push(format!("K={k}: emitted {} tokens, want {N}", got.len()));
                continue;
            }
            if st.accepted < 1 || st.drafted <= st.accepted {
                failures.push(format!("K={k}: coverage drafted={} accepted={}", st.drafted, st.accepted));
            }
            if k == 3 && st.max_run < 2 {
                failures.push(format!("K=3: no deep accept, max_run={} accept_hist={:?} (plan.md 11b-r7: a round must accept >= 2 drafts)", st.max_run, st.accept_hist));
            }

            // Dumped rows q_i and their chosen ids.
            let idx = std::fs::read_to_string(format!("{dir}/logits.jsonl")).expect("read logits.jsonl");
            let lines: Vec<&str> = idx.lines().collect();
            let bin = std::fs::read(format!("{dir}/logits.bin")).expect("read logits.bin");
            if lines.len() != N || bin.len() != N * vocab * 4 {
                failures.push(format!("K={k}: dump has {} lines / {} bytes, want {N} / {}", lines.len(), bin.len(), N * vocab * 4));
                continue;
            }
            let row = |i: usize| -> Vec<f32> {
                bin[i * vocab * 4..(i + 1) * vocab * 4].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
            };
            for (i, l) in lines.iter().enumerate() {
                if jsonl_field(l, "n_vocab") as usize != vocab || jsonl_field(l, "chosen") != got[i] as u64 {
                    failures.push(format!("K={k}: dump line {i} n_vocab/chosen mismatch: {l}"));
                }
            }

            // Teacher-forced AR reference on a fresh session: p_0 from the S1 prefill, p_i after feeding got[i-1].
            let (mut s2, mut gc2) = fresh(&fx);
            gc2.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
            let mut p = crate::model::forward::qwen4moe_prefill::prefill_qwen4moe(w, &ids, &mut s2, &fx.gpu, Some(&mut gc2), 0)
                .expect("ar prefill")
                .logits;
            // Clean teacher-forced verify(m=1) chain (plan.md 11b-r6): v_0 from the S1 prefill, v_i = verify of [got[i-1]].
            let (mut s3, mut gc3) = fresh(&fx);
            gc3.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
            let mut v = crate::model::forward::qwen4moe_prefill::prefill_qwen4moe(w, &ids, &mut s3, &fx.gpu, Some(&mut gc3), 0)
                .expect("verify-ref prefill")
                .logits;
            let (mut vq_sum, mut vq_max, mut vq_worst) = (0.0f64, 0.0f64, 0usize);
            let (mut pq_sum, mut pq_max, mut pq_worst) = (0.0f64, 0.0f64, 0usize);
            let (mut pv_sum, mut pv_max) = (0.0f64, 0.0f64);
            let mut v_rows: Vec<Vec<f32>> = Vec::with_capacity(N);
            let mut agree = 0usize;
            for i in 0..N {
                if i > 0 {
                    gc2.ensure_paged_block_capacity_self(ids.len() + i - 1).expect("paged blocks");
                    p = decode(&fx, got[i - 1], &mut s2, &mut gc2);
                    v = verify(&fx, &[got[i - 1]], &mut s3, &mut gc3).logits.expect("verify logits");
                }
                v_rows.push(v.clone());
                let q = row(i);
                if argmax_of(&q) as u32 != got[i] {
                    failures.push(format!("K={k}: emitted id {} at {i} is not the argmax of its row ({})", got[i], argmax_of(&q)));
                }
                if argmax_of(&p) as u32 == got[i] {
                    agree += 1;
                }
                let kl = kl_rows(&v, &q);
                let kl_p = kl_rows(&p, &q);
                let kl_pv = kl_rows(&p, &v);
                if !kl.is_finite() || !kl_p.is_finite() || !kl_pv.is_finite() {
                    failures.push(format!("K={k}: non-finite KL at {i}"));
                }
                vq_sum += kl;
                if !(kl <= vq_max) {
                    vq_max = kl;
                    vq_worst = i;
                }
                pq_sum += kl_p;
                if !(kl_p <= pq_max) {
                    pq_max = kl_p;
                    pq_worst = i;
                }
                pv_sum += kl_pv;
                if !(kl_pv <= pv_max) {
                    pv_max = kl_pv;
                }
            }
            let vq_mean = vq_sum / N as f64;
            let pq_mean = pq_sum / N as f64;
            let pv_mean = pv_sum / N as f64;
            println!(
                "U2 K={k} positions={N} kl_mean={pq_mean:e} kl_max={pq_max:e} worst_pos={pq_worst} ref=ar_decode diag_verify_m1_kl_mean={vq_mean:e} diag_verify_m1_kl_max={vq_max:e} diag_verify_m1_worst_pos={vq_worst} top1_agree={agree}/{N} drafted={} accepted={} max_run={} accept_hist={:?} diag_decode_vs_verifyref_kl_mean={pv_mean:e} diag_decode_vs_verifyref_kl_max={pv_max:e}",
                st.drafted, st.accepted, st.max_run, st.accept_hist
            );
            if !(pq_mean <= U2_KL_MEAN_MAX) || !(pq_max <= U2_KL_MAX) {
                failures.push(format!("K={k}: KL vs AR decode reference mean {pq_mean} (max allowed {U2_KL_MEAN_MAX}) or max {pq_max} at {pq_worst} (max allowed {U2_KL_MAX})"));
            }
            if k == 1 {
                got_k1 = Some(got.clone());
                v_k1 = Some(v_rows);
            }
        }

        // Fault controls (plan.md 11b-r8): four hand-built defect chains against the K=1 clean rows; the same gate
        // (mean 0.01, max 0.1) must reject each, or the gate lacks power.
        if let (Some(got), Some(v_rows)) = (got_k1.as_ref(), v_k1.as_ref()) {
            let bad = (got[1] + 1) % vocab as u32;
            for arm in ["stale_draft", "dropped_id", "stale_state", "substituted_id"] {
                let (mut s, mut gc) = fresh(&fx);
                gc.ensure_paged_block_capacity_self(ids.len() - 1).expect("paged blocks");
                crate::model::forward::qwen4moe_prefill::prefill_qwen4moe(w, &ids, &mut s, &fx.gpu, Some(&mut gc), 0)
                    .expect("fault prefill");
                let mut series: Vec<f64> = Vec::new();
                let feed = |s: &mut Session, gc: &mut GpuSessionCache, tok: u32| -> Vec<f32> {
                    verify(&fx, &[tok], s, gc).logits.expect("verify logits")
                };
                match arm {
                    "stale_draft" => {
                        verify(&fx, &[got[0], bad], &mut s, &mut gc);
                        for i in 2..N {
                            let f = feed(&mut s, &mut gc, got[i - 1]);
                            series.push(kl_rows(&v_rows[i], &f));
                        }
                    }
                    "dropped_id" => {
                        verify(&fx, &[got[0]], &mut s, &mut gc);
                        for i in 3..N {
                            let f = feed(&mut s, &mut gc, got[i - 1]);
                            series.push(kl_rows(&v_rows[i], &f));
                        }
                    }
                    "stale_state" => {
                        verify(&fx, &[got[0], bad], &mut s, &mut gc);
                        s.pos -= 1; // no restore: attention KV at P+1 is overwritten, GDN / conv / PLE keep `bad`
                        for i in 2..N {
                            let f = feed(&mut s, &mut gc, got[i - 1]);
                            series.push(kl_rows(&v_rows[i], &f));
                        }
                    }
                    _ => {
                        verify(&fx, &[got[0]], &mut s, &mut gc);
                        let f = feed(&mut s, &mut gc, bad);
                        series.push(kl_rows(&v_rows[2], &f));
                        for i in 3..N {
                            let f = feed(&mut s, &mut gc, got[i - 1]);
                            series.push(kl_rows(&v_rows[i], &f));
                        }
                    }
                }
                if series.iter().any(|x| !x.is_finite()) {
                    failures.push(format!("{arm}: non-finite KL"));
                    continue;
                }
                let mean = series.iter().sum::<f64>() / series.len() as f64;
                let max = series.iter().fold(0.0f64, |m, &x| if !(x <= m) { x } else { m });
                let mean_rejects = !(mean <= U2_KL_MEAN_MAX);
                let max_rejects = !(max <= U2_KL_MAX);
                println!(
                    "U2 FAULT arm={arm} positions={} kl_mean={mean:e} kl_max={max:e} mean_rejects={mean_rejects} max_rejects={max_rejects}",
                    series.len()
                );
                let need_mean = arm != "substituted_id";
                if !max_rejects || (need_mean && !mean_rejects) {
                    failures.push(format!("gate lacks power on {arm}: mean_rejects={mean_rejects} max_rejects={max_rejects}"));
                }
            }
        } else {
            failures.push("fault controls skipped: no K=1 reference".to_string());
        }
        assert!(failures.is_empty(), "MTP loop differs from the clean verify reference: {failures:?}");
    }

    // -----------------------------------------------------------------------------------------------------------
    // RT-54 (WP-S1q14): a session restored from its decode-end rung equals the same session continuing in place.
    // -----------------------------------------------------------------------------------------------------------

    /// Positions of the suffix after the decode-end rung (the pending token, then 39 fixed ids).
    const RT54_SUFFIX: usize = 40;
    /// Rows per `q4m_slot_prefill` call of the suffix (each call's last h row is one compared `h` row).
    const RT54_SLICE: usize = 10;

    /// The shared paged rig: one FA + one MTP head backing for A, B and C, a radix tree in the coordinator backend and
    /// the GDN state pool (construction as `batch_tests::rig` and `session_cache.rs:1810-1830`).
    struct Rt54Rig {
        coord: std::sync::Arc<std::sync::Mutex<laiath_cache::cache::KVCacheCoordinator>>,
        fa: std::sync::Arc<SharedKvBacking>,
        mtp: std::sync::Arc<SharedKvBacking>,
        pool: std::sync::Arc<crate::model::gdn_state_pool::GdnStatePool>,
    }

    fn rt54_rig(fx: &Fx) -> Rt54Rig {
        use std::sync::{Arc, Mutex};
        let w = &fx.weights;
        let n_fa = w.layer_types.iter().filter(|lt| matches!(lt, laiath_cache::LayerType::FullAttention)).count();
        let page = MTP_PAGE;
        let kv_stride = w.n_kv_heads * w.head_dim;
        // three sessions (A, B, C) with the headroom page of each table
        let total = 3 * CTX.div_ceil(page) * 2 + 8;
        let shared_fa = Arc::new(laiath_cache::SharedBlockPool::new(0, n_fa, total, page, kv_stride));
        let shared_mtp = Arc::new(laiath_cache::SharedBlockPool::new(1, 1, total, page, KV_STRIDE));
        let backend = laiath_cache::KvCacheBackend::new(shared_fa, Some(shared_mtp), Arc::new(laiath_cache::radix::RadixTree::new()));
        let bp = laiath_cache::memory::BlockPool::with_blocks(total.max(64), page, page);
        let coord = Arc::new(Mutex::new(
            laiath_cache::cache::KVCacheCoordinator::new(bp, w.layer_types.clone()).with_backend(backend),
        ));
        let fa = Arc::new(
            SharedKvBacking::alloc(&fx.gpu, n_fa, total, page, kv_stride)
                .and_then(|b| b.with_qwen4moe_idx(&fx.gpu))
                .expect("alloc fa backing"),
        );
        let mtp = Arc::new(
            SharedKvBacking::alloc(&fx.gpu, 1, total, page, KV_STRIDE)
                .and_then(|b| b.with_qwen4moe_idx(&fx.gpu))
                .expect("alloc mtp backing"),
        );
        // A: prompt-end and decode-end rungs; B, C: one live fork each
        let pool = Arc::new(crate::model::gdn_state_pool::GdnStatePool::new(&fx.gpu, w, 8).expect("gdn state pool"));
        Rt54Rig { coord, fa, mtp, pool }
    }

    fn rt54_session(fx: &Fx) -> Session {
        let w = &fx.weights;
        Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, CTX, w.config.gdn_geometry())
    }

    fn rt54_assert_bits(tag: &str, a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{tag}: length {} != {}", a.len(), b.len());
        if let Some(i) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
            panic!("{tag}: first bitwise difference at {i}: {:e} vs {:e} (n={})", a[i], b[i], a.len());
        }
    }

    /// FA K / V / index rows `0..end` of every FA layer, gathered through the cache's own block tables.
    fn rt54_fa_rows(gc: &GpuSessionCache, end: usize) -> Dump {
        let backing = gc.fa_backing.as_ref().expect("fa_backing");
        let tables = gc.fa_block_tables.as_ref().expect("fa_block_tables");
        let mut d: Vec<(String, Vec<f32>)> = Vec::new();
        for rank in 0..tables.len() {
            let (k, v, idx) = (rd(&backing.k[rank]), rd(&backing.v[rank]), rd(&backing.idx[rank]));
            let stride = backing.kv_stride_for(rank);
            let (table, page) = (&tables[rank], gc.page_size);
            push_rows(&mut d, &format!("fa{rank}"), &k, &v, &idx, &|t, s| row_off(table, page, t, s), stride, end);
        }
        Dump(d)
    }

    /// Head K / V / index rows `0..end` of the shared MTP sub-pool (layer 0), gathered through the cache's own host
    /// `mtp_block_table`, as `mtp_shared` entries (RT-68 (a)).
    fn rt54_head_rows(backing: &SharedKvBacking, gc: &GpuSessionCache, end: usize, tag: &str) -> Dump {
        assert_eq!(backing.idx_row, IDX_ROW, "MTP sub-pool index row width");
        let (k, v, idx) = (rd(&backing.k[0]), rd(&backing.v[0]), rd(&backing.idx[0]));
        let table = gc.mtp_block_table.as_ref().expect("mtp_block_table");
        let page = backing.page_size;
        let mut d: Vec<(String, Vec<f32>)> = Vec::new();
        push_rows(&mut d, tag, &k, &v, &idx, &|t, s| row_off(table, page, t, s), KV_STRIDE, end);
        Dump(d)
    }

    /// One draft step from the h row `h_last` with the head KV bound to `gc`'s shared MTP block table
    /// (`qwen4moe_batch_tests.rs:227` bind, `:480-510` call): the head argmax; writes head row `pos`.
    fn rt54_draft(fx: &Fx, backing: &SharedKvBacking, gc: &mut GpuSessionCache, h_last: &[f32], tok: u32, pos: usize) -> u32 {
        let head = fx.weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head");
        gc.ensure_paged_block_capacity_self(pos).expect("paged blocks (draft)");
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, &fx.weights, CTX).expect("draft scratch");
        sc.kv
            .bind_shared_view(backing, gc.mtp_block_table_dev.as_ref().expect("mtp_block_table_dev"), CTX)
            .expect("bind head KV");
        let o = mtp_forward_qwen4moe(
            &fx.weights, head, &mut sc, HcIn::Host(h_last), &[tok], pos, MtpNeed::Draft { logits: false }, &fx.gpu,
        )
        .expect("draft step");
        o.argmax.expect("draft argmax")
    }

    /// What one side shows after the suffix.
    struct Rt54Side {
        /// Last h row of each `RT54_SLICE`-row suffix call.
        h: Vec<Vec<f32>>,
        argmax: u32,
        dump: Dump,
        /// Head KV rows `0..F + 40`.
        head: Dump,
        draft: u32,
        /// Head KV rows `0..F + 41` (after the draft step wrote row `F + 40`).
        head_draft: Dump,
    }

    /// The suffix `ids` from position `f` through `q4m_slot_prefill` (hook on; `state.rs:12417-12419` call), then the
    /// evidence of the side: last-row argmax, h rows, `dump(.., None)`, head rows, one draft step.
    fn rt54_suffix(
        fx: &Fx, rig: &Rt54Rig, sh: &mut Q4mShared, st: &mut Q4mSessState, gc: &mut GpuSessionCache, session: &mut Session,
        ids: &[u32], f: usize,
    ) -> Rt54Side {
        let head = fx.weights.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head");
        let mut h: Vec<Vec<f32>> = Vec::new();
        let mut logits: Vec<f32> = Vec::new();
        for (j, sl) in ids.chunks(RT54_SLICE).enumerate() {
            let r = q4m_slot_prefill(&fx.weights, head, &fx.gpu, sh, st, gc, session, sl, f + RT54_SLICE * j)
                .expect("suffix q4m_slot_prefill");
            h.push(st.h_prev.clone());
            logits = r.logits;
        }
        let end = f + ids.len();
        assert_eq!(session.pos, end, "session.pos after the suffix");
        let argmax = argmax_of(&logits) as u32;
        gc.flush_gdn_f32_shadow();
        let dmp = dump(gc, session, None);
        let head_rows = rt54_head_rows(&rig.mtp, gc, end, "mtp_shared");
        let draft = rt54_draft(fx, &rig.mtp, gc, h.last().expect("suffix h rows"), argmax, end);
        let head_draft = rt54_head_rows(&rig.mtp, gc, end + 1, "mtp_draft");
        Rt54Side { h, argmax, dump: dmp, head: head_rows, draft, head_draft }
    }

    /// Side B / C: a fresh cache restored from the entry of A at rung `f` with the GDN slot `slot`, in the order of the
    /// batch front end (`state.rs:12290-12395`), then `begin_prefill` with the carry row. Returns the session, cache and
    /// session state, ready for the suffix.
    #[allow(clippy::too_many_arguments)]
    fn rt54_restore(
        fx: &Fx, rig: &Rt54Rig, refs: &[Vec<laiath_cache::memory::BlockId>], slot: laiath_cache::GdnSlotId, f: usize,
        carry: &[f32], key: &[u32],
    ) -> (Session, GpuSessionCache, Q4mSessState) {
        let w = &fx.weights;
        let mut session = rt54_session(fx);
        // state.rs:12297-12312: `GpuSessionCache::from_radix_hit(.., &entry.block_refs, snap_pos, reuse, slot, own_live_slot)`
        // (shares the full FA blocks, copies the FA / index tail page, forks the GDN rung into the live state, copies
        // the PLE conv state and history, aliases the MTP block table with the FA table).
        let mut gc = GpuSessionCache::from_radix_hit(
            &session, w, &fx.gpu, Some(rig.pool.clone()), Some(rig.fa.clone()), None, None, Some(rig.mtp.clone()),
            &rig.coord, refs, f, f, Some(slot), false,
        )
        .expect("from_radix_hit");
        // state.rs:12336
        gc.mtp_bp_reserve_cap = 0;
        // state.rs:12337-12339
        session.pos = f;
        // state.rs:12343-12371: head tail rows `[floor64(f), f)` of the rung's block into the new tail block
        let page = MTP_PAGE;
        let first_fa = gc.first_fa_rank();
        let src = refs[0][f / page] as usize;
        let dst = gc.fa_block_tables.as_ref().expect("fa_block_tables")[first_fa][f / page] as usize;
        copy_head_tail_rows(&rig.mtp, src, dst, f % page).expect("copy_head_tail_rows");
        // state.rs:12373-12379: the carry row h_{f-1} and `begin_prefill`
        let wide = crate::model::forward::qwen4moe_prefill::HC * w.hidden_size;
        let mut st = Q4mSessState::new(&fx.gpu).expect("session state");
        st.begin_prefill(wide, Some(carry.to_vec()), &key[..f], true).expect("begin_prefill");
        // state.rs:12380-12389: bind the head KV to the session's MTP block table
        st.kv
            .bind_shared_view(&rig.mtp, gc.mtp_block_table_dev.as_ref().expect("mtp_block_table_dev"), CTX)
            .expect("bind head KV");
        (session, gc, st)
    }

    /// RT-54 (DA-19 (d)): the session restored from the decode-end rung (B) equals the same
    /// session continuing in place (A) over a 40-row suffix: last-row argmax, suffix h rows, the whole state of
    /// `dump(.., None)`, the head KV rows of the shared sub-pool, the carry row and one draft step, all bitwise. A
    /// session restored from the PROMPT-END rung (C, same everything else) must be flagged by `compare` as a
    /// `gdn_states` difference (RT-69 (b)). FA / head rows below the tail page are the same physical pages on A, B and
    /// C by design (shared from the entry), so their equality is by construction; the discriminating rows are the
    /// tail page and the suffix. The `state.rs` glue (which rung, the tail flag) stays covered by V07 `START` / `HIST`
    /// / `ADMIT head_exact`; this test composes the engine-base calls the front end makes, in its order.
    /// The radix tree is attached to the coordinator for the captures (eviction only); the entry A publishes is not
    /// inserted: B and C take its block refs and rung slots directly.
    // ---- WP-VDEV: verify-vs-decode gap swing on the golden chain (plan.md 20.4; P01 vdev row, V35) ----

    /// Qwen3.6 near-tie margin: the top1-top2 gap swing the C-EQ / C-EQ-SOLO rules excuse is valid only below it
    /// (`laiath-core/tests/cb_batch_n_m_verify_paged_equiv_test.rs:56-63`, reference measurement, not this box).
    const QWEN36_NEAR_TIE_MARGIN: f32 = 2.0;
    /// Context of the vdev sessions: longest rendered prompt + `VDEV_GOLDEN_STEPS` must fit (asserted per prompt).
    const VDEV_CTX: usize = 1024;
    /// Compared rows per arm and prompt.
    const VDEV_ROWS: usize = 64;
    /// Golden decode steps: the last round starts at row 63 and feeds up to 3 ids.
    const VDEV_GOLDEN_STEPS: usize = VDEV_ROWS + 3;

    /// Kernel names the served snap verify (`want_logits = false`) launches once per row (trace names of the FFI
    /// wrappers), after PR 297: only the PLE block's per-row loops remain. The PLE key / value projections
    /// (`LAIATH_Q4M_VERIFY_PLE_ROWS`, `qwen4moe_prefill.rs:506-518`, `quant_matvec(DTYPE_BF16, ..)` ->
    /// `kernels.rs:555` `laiath_bf16w_matvec_f32io_m`) and the PLE mix (`qwen4moe_prefill.rs:538-540`). The GDN
    /// conv / recurrence no longer run per row: `gdn_verify_rows_mrow` (`qwen4moe_gdn.rs:255-326`) launches
    /// `laiath_qwen4moe_gdn_inproj_rows` + `laiath_qwen4moe_gdn_core1_rows` once per GDN layer for all m rows, and
    /// the served head is the one-pass `laiath_qwen4moe_lm_head_rows_q8_0` (`qwen4moe_verify.rs:437-455`).
    const BASE_PER_ROW_KERNELS: [&str; 2] = ["laiath_bf16w_matvec_f32io_m", "laiath_ple_mix_f32"];

    /// Layer kind a per-row call site sits in.
    #[derive(Clone, Copy)]
    enum SiteKind {
        /// the one layer `ple_params.layer` (`il == ple_layer`, `ple_block` is called once there)
        PleLayer,
    }

    /// `BASE_PER_ROW_SLOPE`, delta4 RT-73: per name (same order as `BASE_PER_ROW_KERNELS`) the layer kind of its
    /// call site and the call sites per row, read from the code, not measured: the slope of the launch count per
    /// extra row is `layers(kind) x sites`. BF16 matvec: two sites per row, key and value (`qwen4moe_prefill.rs:508`,
    /// `:514`, `for t in 0..m`); PLE mix: one site (`qwen4moe_prefill.rs:540`, `for t in 0..m`).
    const BASE_PER_ROW_SLOPE: [(SiteKind, usize); 2] = [(SiteKind::PleLayer, 2), (SiteKind::PleLayer, 1)];

    fn fresh_ctx(fx: &Fx, ctx: usize) -> (Session, GpuSessionCache) {
        let w = &fx.weights;
        let session = Session::new(&w.layer_types, w.n_kv_heads, w.head_dim, ctx, w.config.gdn_geometry());
        let gc = GpuSessionCache::from_session_standalone(&session, w, &fx.gpu).expect("gpu cache");
        (session, gc)
    }

    /// The served trunk model over a prefilled session: head and scratch as `generate_mtp_qwen4moe` builds them,
    /// `want_logits = true`. `$h` is the prefill's `h_{P-1}`.
    macro_rules! vdev_spec {
        ($fx:expr, $s:expr, $gc:expr, $sc:expr, $h:expr, $plen:expr) => {{
            let w = &$fx.weights;
            let head = w.qwen4moe.as_ref().and_then(|g| g.mtp.as_ref()).expect("MTP head");
            GpuSpec {
                weights: w, head, gpu: &$fx.gpu, gc: &mut $gc, session: &mut $s, sc: &mut $sc,
                wide: crate::model::forward::qwen4moe_prefill::HC * w.hidden_size, vocab: w.vocab_size,
                max_ctx: VDEV_CTX, hc_rows: $h, chain_stream: Vec::new(), chain_pos: 0, pre_pos: 0,
                no_replay: false, pre_gc_ple: Vec::new(), pre_sess_ple: Vec::new(),
                want_logits: true, verify_logits: None, dump: None, prompt_len: $plen, committed: 1, last_ids: Vec::new(), kept: 0, err: None, picker: None, rows_dev: None,
                b2: B2::get(), hc_dev: None, chain_dev: None, warm: None, warm_hist: Vec::new(),
            }
        }};
    }

    /// Golden AR chain of a prompt: tokens `g[0..=STEPS]` (`g[0]` = first greedy token) and the decode logits
    /// `a[i]` of feeding `g[i]` (its argmax is `g[i + 1]`).
    struct Golden {
        g: Vec<u32>,
        a: Vec<Vec<f32>>,
    }

    fn vdev_golden(fx: &Fx, ids: &[u32]) -> Golden {
        let (mut s, mut gc) = fresh_ctx(fx, VDEV_CTX);
        let (x0, _) = prefill(fx, ids, &mut s, &mut gc);
        let mut g = vec![x0];
        let mut a = Vec::with_capacity(VDEV_GOLDEN_STEPS);
        for i in 0..VDEV_GOLDEN_STEPS {
            let l = decode(fx, g[i], &mut s, &mut gc);
            g.push(argmax_of(&l) as u32);
            a.push(l);
        }
        Golden { g, a }
    }

    /// NaN-safe max: a NaN becomes +inf so a finite assert catches it.
    fn fin_max(m: f32, x: f32) -> f32 {
        if x.is_nan() { f32::INFINITY } else { m.max(x) }
    }

    /// (swing, dev, argmax_flip_clear) of verify row `v` against decode row `a` (decode top-2 ids t1, t2).
    fn vdev_metrics(v: &[f32], a: &[f32]) -> (f32, f32, bool) {
        let t1 = argmax_of(a);
        let t2 = (0..a.len()).filter(|&i| i != t1).max_by(|&x, &y| a[x].total_cmp(&a[y])).expect("vocab > 1");
        let swing = ((v[t1] - v[t2]) - (a[t1] - a[t2])).abs();
        let swing = if swing.is_nan() { f32::INFINITY } else { swing };
        let dev = fin_max(fin_max(0.0, (v[t1] - a[t1]).abs()), (v[t2] - a[t2]).abs());
        let flip = argmax_of(v) != t1 && a[t1] - a[t2] >= QWEN36_NEAR_TIE_MARGIN;
        (swing, dev, flip)
    }

    #[derive(Default)]
    struct ArmOut {
        rows: usize,
        swing_max: f32,
        dev_max: f32,
        flips: usize,
        worst_row: usize,
        control_max: f32,
    }

    /// One arm: fresh prefilled state, `GpuSpec` over it, rounds of `do_verify` on the golden ids. `partial`: every
    /// other round the last id is wrong and the served `do_replay(&golden[..m - 1])` follows (`skip_restore`: the
    /// mutation control sets `pos` instead and keeps the wrong row's state). Returns per-arm metrics over 64 rows.
    fn vdev_arm(fx: &Fx, ids: &[u32], gold: &Golden, m: usize, partial: bool, skip_restore: bool) -> ArmOut {
        let w = &fx.weights;
        let (mut s, mut gc) = fresh_ctx(fx, VDEV_CTX);
        let (x0, h) = prefill(fx, ids, &mut s, &mut gc);
        assert_eq!(x0, gold.g[0], "arm prefill differs from the golden prefill (non-deterministic prefill)");
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, VDEV_CTX).expect("mtp scratch");
        let mut spec = vdev_spec!(fx, s, gc, sc, h, ids.len());
        let vocab = w.vocab_size;
        let mut out = ArmOut::default();
        let (mut j, mut round) = (0usize, 0usize);
        while j < VDEV_ROWS {
            let wrong = partial && round % 2 == 1;
            let mut vids: Vec<u32> = gold.g[j..j + m].to_vec();
            if wrong {
                vids[m - 1] = (vids[m - 1] + 1) % vocab as u32;
            }
            spec.do_verify(&vids).expect("do_verify");
            let vl = spec.verify_logits.take().expect("verify logits");
            assert_eq!(vl.len(), m * vocab, "verify logits shape");
            let compared = if wrong { m - 1 } else { m };
            for r in 0..compared {
                let k = j + r;
                if k >= VDEV_ROWS {
                    break;
                }
                let v = &vl[r * vocab..(r + 1) * vocab];
                let (swing, dev, flip) = vdev_metrics(v, &gold.a[k]);
                if out.rows == 0 || !(swing <= out.swing_max) {
                    out.swing_max = fin_max(0.0, swing);
                    out.worst_row = k;
                }
                out.dev_max = fin_max(out.dev_max, dev);
                out.flips += flip as usize;
                // negative control: the same verify row against the next golden decode row
                out.control_max = fin_max(out.control_max, vdev_metrics(v, &gold.a[k + 1]).0);
                out.rows += 1;
            }
            if wrong {
                if skip_restore {
                    spec.session.pos = spec.pre_pos + m - 1;
                } else {
                    spec.do_replay(&gold.g[j..j + m - 1]).expect("do_replay");
                }
                j += m - 1;
            } else {
                j += m;
            }
            round += 1;
        }
        assert_eq!(out.rows, VDEV_ROWS);
        out
    }

    /// Kernel launch counts by name from the `LAIATH_TRACE_KERNELS` host trace written since byte offset `from`
    /// (`laiath_gpu_*` runtime events are not launches). The trace is `laiath_kernels::trace`, linked into this
    /// lib test, so the host trace reaches it (no FFI counter needed); needs `LAIATH_TRACE_KERNELS=1`.
    fn trace_counts_since(path: &str, from: u64) -> std::collections::BTreeMap<String, usize> {
        use std::io::{Read, Seek, SeekFrom};
        laiath_kernels::trace::flush();
        let mut out = std::collections::BTreeMap::new();
        let Ok(mut f) = std::fs::File::open(path) else { return out };
        if f.seek(SeekFrom::Start(from)).is_err() {
            return out;
        }
        let mut buf = String::new();
        let _ = f.read_to_string(&mut buf);
        for line in buf.lines() {
            if !line.contains("\"ph\":\"X\"") {
                continue;
            }
            let pat = "\"name\":\"";
            let Some(i) = line.find(pat) else { continue };
            let rest = &line[i + pat.len()..];
            let Some(j) = rest.find('"') else { continue };
            let name = &rest[..j];
            if name.starts_with("laiath_gpu_") {
                continue;
            }
            *out.entry(name.to_string()).or_insert(0) += 1;
        }
        out
    }

    fn trace_len(path: &str) -> u64 {
        laiath_kernels::trace::flush();
        std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)
    }

    /// Tally mode: the kernel counts of ONE `do_verify` call of `m` rows (after one unmeasured warm-up call), with
    /// `want_logits = false` as `generate_mtp_qwen4moe` serves it (no logits dump), so the served head runs.
    fn vdev_tally(fx: &Fx, ids: &[u32], gold: &Golden, m: usize, path: &str) -> std::collections::BTreeMap<String, usize> {
        let w = &fx.weights;
        let (mut s, mut gc) = fresh_ctx(fx, VDEV_CTX);
        let (_, h) = prefill(fx, ids, &mut s, &mut gc);
        let mut sc = Qwen4MoeMtpScratch::new(&fx.gpu, w, VDEV_CTX).expect("mtp scratch");
        let mut spec = vdev_spec!(fx, s, gc, sc, h, ids.len());
        spec.want_logits = false;
        spec.do_verify(&gold.g[..m]).expect("warm-up do_verify");
        let from = trace_len(path);
        spec.do_verify(&gold.g[m..2 * m]).expect("measured do_verify");
        fx.gpu.sync();
        trace_counts_since(path, from)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn decode_end_rung_restore_equals_in_place() {
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let w = &fx.weights;
        let wide = crate::model::forward::qwen4moe_prefill::HC * w.hidden_size;
        let rig = rt54_rig(&fx);
        let mut sh = Q4mShared::new(&fx.gpu, w, CTX).expect("Q4mShared::new");
        let page = MTP_PAGE;

        // ---- session A: P = 200, K = 2, max_new = 2 -> first token + one zero-draft 1-row round (D32, RT-63) ----
        let ids = prompt(200);
        let p = ids.len();
        let mut sa = rt54_session(&fx);
        let mut ga = {
            let g = rig.coord.lock().expect("coord poisoned");
            let backend = g.backend().expect("backend");
            GpuSessionCache::from_session_with_paged(
                &sa, w, &fx.gpu, backend, Some(rig.pool.clone()), Some(rig.fa.clone()), None, None, Some(rig.mtp.clone()),
                rig.coord.clone(),
            )
            .expect("from_session_with_paged")
        };
        ga.mtp_bp_reserve_cap = 0;
        let tree = rig.coord.lock().expect("coord poisoned").radix_tree().cloned().expect("radix tree");
        let policy = crate::model::session_cache::GdnSnapshotPolicy::Geometric;
        // k_eff = 2: both rungs (prompt end P, decode end F) stay in A's entry
        let k_eff = Some(2usize);
        // state.rs:13017-13019 (chunk-end rung)
        let mut chunk_cb = |gc: &mut GpuSessionCache, pos: usize, prev: usize| {
            gc.capture_snapshot_at_chunk_end(pos, prev, Some(&*tree), policy, Some(p), k_eff);
        };
        // state.rs:13023-13025 (decode-end rung at F, `persist_cap = F`)
        let mut decode_cb = |gc: &mut GpuSessionCache, f: usize, prev: usize| {
            gc.capture_snapshot_at_chunk_end(f, prev, Some(&*tree), policy, Some(f), k_eff);
        };
        let chunk_opt: Option<&mut dyn FnMut(&mut GpuSessionCache, usize, usize)> = Some(&mut chunk_cb);
        let decode_opt: Option<&mut dyn FnMut(&mut GpuSessionCache, usize, usize)> = Some(&mut decode_cb);
        let mut sca = Qwen4MoeMtpScratch::new(&fx.gpu, w, CTX).expect("mtp scratch a");
        // state.rs:12889: the carry LRU is sized from the GDN pool (capacity 0 drops every put)
        sca.carry.set_cap(4 * rig.pool.num_slots() as usize);
        let mut got: Vec<u32> = Vec::new();
        let mut committed: Vec<u32> = Vec::new();
        // state.rs:13066-13073: one chunk of 2048 -> one prompt-end rung
        let stats = generate_mtp_qwen4moe(
            w, &fx.gpu, &mut ga, &mut sa, &ids, 2048, 2, 2, &mut sca,
            Q4mResume {
                start: 0, carry: None, shared: Some(rig.mtp.as_ref()), on_chunk_end: chunk_opt, carry_puts: true,
                on_decode_end: decode_opt, committed: Some(&mut committed), sampler: None, prompt_end_rung: None,
            },
            &|_| false,
            &mut |t| {
                got.push(t);
                true
            },
            &mut |t| t,
            &mut || usize::MAX,
            None,
        )
        .expect("generate_mtp_qwen4moe (A)");
        let f = sa.pos;
        assert_eq!(f, p + 1, "A decode end F = P + 1 (off-grid, inside a {page}-row page); stats rounds={}", stats.rounds);
        assert_eq!(stats.rounds, 1, "one 1-row round");
        assert_eq!(got.len(), 2, "first token + the round's bonus token");
        assert_eq!(committed.len(), 1, "committed generated tokens F - P");
        assert!(f % page != 0 && (f - 1) / page == f / page, "F={f} must be off-grid inside its page");
        // key of the decode-end rung = prompt + committed (state.rs:12517-12519), the pending token = the bonus token
        let mut key: Vec<u32> = ids.clone();
        key.extend_from_slice(&committed);
        assert_eq!(key.len(), f);
        let pending = got[1];

        // h_{F-1} of A from the TRUNK (the device stream row `decode_end` reads: `hc_row(kept - 1)`, row 0 of the
        // last 1-row verify), not from the carry cache, so the carry compare below is not self-referential.
        let h_a: Vec<f32> = {
            let pf = ga.chunked_scratch.as_ref().and_then(|c| c.qwen4moe_pf.as_ref()).expect("A verify stream scratch");
            d2h_f32(pf.res.as_ptr(), wide)
        };
        // the rungs of A's entry
        assert_eq!(ga.pending_snapshots.len(), 2, "A holds the prompt-end and the decode-end rung: {:?}", ga.pending_snapshots);
        let slot_at = |pos: usize| -> laiath_cache::GdnSlotId {
            ga.pending_snapshots.iter().find(|(q, _)| *q == pos).map(|(_, s)| *s).unwrap_or_else(|| panic!("no rung at {pos}"))
        };
        let (slot_f, slot_p) = (slot_at(f), slot_at(p));
        // the entry's FA block refs (publish: the first FA rank's ids per block, state.rs:12735-12743)
        let n_blk = f.div_ceil(page);
        let refs: Vec<Vec<laiath_cache::memory::BlockId>> = ga
            .fa_block_tables
            .as_ref()
            .expect("A fa_block_tables")
            .iter()
            .map(|t| {
                assert!(t.len() >= n_blk && t[..n_blk].iter().all(|&b| b >= 0), "A table covers {n_blk} blocks: {t:?}");
                t.iter().take(n_blk).map(|&b| b as laiath_cache::memory::BlockId).collect()
            })
            .collect();
        // the carry row of the rung from A's carry cache (state.rs:12374-12378)
        let carry_b = sca.carry.get(prefix_hash(&key[..f]), f).expect("carry row of the decode-end rung");
        // B's carry row is h_{F-1} of A's trunk (RT-68 (b))
        rt54_assert_bits("carry row vs A trunk h_{F-1}", &carry_b, &h_a);
        // suffix S: the pending token then 39 fixed ids, positions F..F+40
        let mut suffix: Vec<u32> = vec![pending];
        suffix.extend((1..RT54_SUFFIX as u32).map(|j| 2000 + 17 * j));
        assert_eq!(suffix.len(), RT54_SUFFIX);
        // A's FA rows 0..F before side B (RT-69 (c))
        let fa_before = rt54_fa_rows(&ga, f);

        // ---- side B (FIRST): restored from the decode-end rung ----
        let (mut sb, mut gb, mut stb) = rt54_restore(&fx, &rig, &refs, slot_f, f, &carry_b, &key);
        let b = rt54_suffix(&fx, &rig, &mut sh, &mut stb, &mut gb, &mut sb, &suffix, f);

        // ---- side C: negative control, B's procedure with the PROMPT-END rung's GDN state (pos F kept) ----
        let (mut sc_, mut gc_, mut stc) = rt54_restore(&fx, &rig, &refs, slot_p, f, &carry_b, &key);
        let c = rt54_suffix(&fx, &rig, &mut sh, &mut stc, &mut gc_, &mut sc_, &suffix, f);

        // (d) tail copy took place and did not write A's page
        let first_fa = ga.first_fa_rank();
        let tail_idx = (f - 1) / page;
        for (name, ta, tb) in [
            (
                "FA",
                &ga.fa_block_tables.as_ref().expect("A tables")[first_fa],
                &gb.fa_block_tables.as_ref().expect("B tables")[first_fa],
            ),
            ("MTP", ga.mtp_block_table.as_ref().expect("A mtp table"), gb.mtp_block_table.as_ref().expect("B mtp table")),
        ] {
            assert_eq!(ta[..tail_idx], tb[..tail_idx], "{name} block tables equal below the tail page");
            assert_ne!(ta[tail_idx], tb[tail_idx], "{name} tail page index {tail_idx} must differ between A and B");
        }
        let fa_after = rt54_fa_rows(&ga, f);
        assert!(compare("RT-54 A FA rows before/after B and C", &fa_before, &fa_after).is_empty(), "B or C wrote A's pages");

        // ---- side A (LAST): the same suffix in place, h_{F-1} from the trunk as the carry (no restore) ----
        let mut sta = Q4mSessState::new(&fx.gpu).expect("session state a");
        // state.rs:12379-12389 minus the restore: A's own cache, its own trunk row as the carry
        sta.begin_prefill(wide, Some(h_a.clone()), &key[..f], true).expect("begin_prefill (A)");
        sta.kv
            .bind_shared_view(&rig.mtp, ga.mtp_block_table_dev.as_ref().expect("A mtp_block_table_dev"), CTX)
            .expect("bind head KV (A)");
        let a = rt54_suffix(&fx, &rig, &mut sh, &mut sta, &mut ga, &mut sa, &suffix, f);

        // (a) argmax, suffix h rows, the whole dump
        println!("RT-54 argmax a={} b={} c={} draft a={} b={} c={}", a.argmax, b.argmax, c.argmax, a.draft, b.draft, c.draft);
        assert_eq!(a.argmax, b.argmax, "last-row argmax A vs B");
        assert_eq!(a.h.len(), b.h.len());
        for (i, (x, y)) in a.h.iter().zip(&b.h).enumerate() {
            rt54_assert_bits(&format!("suffix h row of slice {i} A vs B"), x, y);
        }
        // The bf16 GDN shadows are printed, not asserted: on the qwen4moe route the f32 buffers are the state (the
        // qwen4moe GDN kernels read and write f32; `gdn_f32_shadow_dirty` is set only on the generic Qwen route,
        // qwen/verify.rs:1019, qwen/batched_decode.rs:668), `from_radix_hit` refreshes B's shadow from the rung's f32
        // state (session_cache.rs:3876-3890) while A keeps its earlier shadow, so the shadows differ by construction.
        let bad: Vec<String> = compare("RT-54 dump A vs B", &a.dump, &b.dump)
            .into_iter()
            .filter(|n| n != "gdn_states_bf16" && n != "gdn_conv_states_bf16")
            .collect();
        assert!(bad.is_empty(), "restored from the decode-end rung differs from in place for {bad:?}");
        // (b) head KV rows 0..F+40 of the shared sub-pool through each cache's MTP block table
        let bad = compare("RT-54 head KV A vs B", &a.head, &b.head);
        assert!(bad.is_empty(), "head KV rows differ between in place and restored for {bad:?}");
        // (c) one draft step after the suffix: head argmax and the head rows through F+40
        assert_eq!(a.draft, b.draft, "draft argmax A vs B");
        let bad = compare("RT-54 head KV after draft A vs B", &a.head_draft, &b.head_draft);
        assert!(bad.is_empty(), "head KV rows after the draft step differ for {bad:?}");
        // (e) negative control: the wrong rung is flagged
        let bad_c = compare("RT-54 dump A vs C (negative control)", &a.dump, &c.dump);
        assert!(bad_c.iter().any(|n| n == "gdn_states"), "compare did not flag the wrong-rung GDN state: {bad_c:?}");
        let (lc, la) = (c.h.last().expect("C h rows"), a.h.last().expect("A h rows"));
        assert!(lc.iter().zip(la).any(|(x, y)| x.to_bits() != y.to_bits()), "C's last suffix h row equals A's (vacuous control)");
    }

    /// Plan 20.4 (P01 vdev row, V35): the served verify (`GpuSpec::do_verify` with row snapshots, rolled back by the
    /// served `do_replay`) teacher-forced on the AR golden chain keeps the top1-top2 gap swing vs the golden
    /// `decode_step_qwen4moe` logits below the Qwen3.6 margin at every row, in four arms (m = 2, 3 x all-accept,
    /// partial), with a row-shift negative control and a skip-restore mutation control.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Nightly", tier="T1", status="ignored", needs_gpu="inference",
        model="model-agnostic", feature="qwen4moe-mtp-snapshot", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[ignore]
    fn verify_chain_gap_swing_qwen36_margin() {
        use crate::model::tokenizer::{ChatMessage, Tokenizer};
        let _g = QWEN4MOE_GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let fx = fixture();
        let gguf = GgufFile::open(&std::env::var("LAIATH_Q4M_GGUF").expect("LAIATH_Q4M_GGUF")).expect("open gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");

        // Prompts: the non-tool `solo` prompts of the fixture, orchard first.
        let fpath = std::env::var("LAIATH_Q4M_VDEV_FIXTURE").expect("LAIATH_Q4M_VDEV_FIXTURE (relative to the crate dir)");
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&fpath).unwrap_or_else(|e| panic!("read {fpath}: {e}"))).expect("fixture json");
        let mut entries: Vec<(String, Vec<ChatMessage>)> = doc["solo"]
            .as_array()
            .expect("solo array")
            .iter()
            .filter(|e| e.get("tools").is_none())
            .map(|e| {
                let msgs = e["messages"]
                    .as_array()
                    .expect("messages")
                    .iter()
                    .map(|m| {
                        let c = m["content"].as_str().expect("content").to_string();
                        match m["role"].as_str().expect("role") {
                            "user" => ChatMessage::user(c),
                            "system" => ChatMessage::system(c),
                            r => panic!("unsupported role {r}"),
                        }
                    })
                    .collect();
                (e["id"].as_str().expect("id").to_string(), msgs)
            })
            .collect();
        entries.sort_by_key(|(id, _)| id != "orchard");
        assert_eq!(entries.len(), 5, "expected the 5 non-tool solo prompts");
        assert_eq!(entries[0].0, "orchard");

        // Render as a chat request is rendered: `laiath-engine/src/state.rs:8683` calls
        // `render_chat_template_with_tools_effort_checked(msgs, true, thinking_opt, tools, effort)` (thinking off =
        // `Some(false)`, no tools, no effort, as spec-solo sends) and `laiath-engine/src/qwen4moe_encode.rs:12-20`
        // (`encode_prompt`, crate laiath-engine, not reachable from here) encodes it with `encode_qwen4moe_segments`,
        // falling back to `encode`; this test makes the same two calls.
        let mut prompts: Vec<(String, Vec<u32>)> = Vec::new();
        for (id, msgs) in &entries {
            let rendered = tok
                .render_chat_template_with_tools_effort_checked(msgs, true, Some(false), &[], None)
                .expect("render chat template");
            let ids = match tok.encode_qwen4moe_segments(&rendered, msgs, true, Some(false), &[], None) {
                Ok(sg) => sg.ids,
                Err(_) => tok.encode(&rendered),
            };
            println!("[q4m_vdev] render prompt={id} n_prompt={}", ids.len());
            assert!(ids.len() + VDEV_GOLDEN_STEPS <= VDEV_CTX, "prompt {id}: {} tokens + {VDEV_GOLDEN_STEPS} exceed VDEV_CTX", ids.len());
            prompts.push((id.clone(), ids));
        }

        let (mut all_swing, mut all_dev, mut all_flips) = (0.0f32, 0.0f32, 0usize);
        let (mut control_max_any, mut skipctl_ok) = (0.0f32, false);
        let mut first_gold: Option<Golden> = None;
        for (pi, (id, ids)) in prompts.iter().enumerate() {
            let gold = vdev_golden(&fx, ids);
            for (m, partial) in [(2usize, false), (3, false), (2, true), (3, true)] {
                let arm = if partial { "partial" } else { "allaccept" };
                let o = vdev_arm(&fx, ids, &gold, m, partial, false);
                println!(
                    "[q4m_vdev] path=snap rollback=served m={m} arm={arm} prompt={id} rows={} gap_swing_max={} logit_dev_max={} argmax_flip_clear={} worst_row={}",
                    o.rows, o.swing_max, o.dev_max, o.flips, o.worst_row
                );
                all_swing = fin_max(all_swing, o.swing_max);
                all_dev = fin_max(all_dev, o.dev_max);
                all_flips += o.flips;
                if m == 2 && !partial {
                    control_max_any = fin_max(control_max_any, o.control_max);
                }
            }
            if pi == 0 {
                // mutation control (orchard, m = 2 partial): restore skipped
                let o = vdev_arm(&fx, ids, &gold, 2, true, true);
                skipctl_ok = o.swing_max > QWEN36_NEAR_TIE_MARGIN;
                println!(
                    "[q4m_vdev] skipctl prompt={id} gap_swing_max={} skipctl_ok={}",
                    o.swing_max, skipctl_ok as u8
                );
                first_gold = Some(gold);
            }
        }
        let control_ok = control_max_any > QWEN36_NEAR_TIE_MARGIN;
        println!(
            "[q4m_vdev] all gap_swing_max={all_swing} logit_dev_max={all_dev} argmax_flip_clear={all_flips} control_ok={} skipctl_ok={} arms=4",
            control_ok as u8, skipctl_ok as u8
        );

        // Tally mode (KD-0 U5, RT-65 / RT-73): the M-growing kernel set of one do_verify at m = 2, 3, 5 must be
        // the base per-row set and each name's slope the code-derived one.
        let mut tally_failure: Option<String> = None;
        if std::env::var("LAIATH_Q4M_VDEV_TALLY").ok().as_deref() == Some("1") {
            assert!(laiath_kernels::trace::enabled(), "tally mode needs LAIATH_TRACE_KERNELS=1 (and LAIATH_TRACE_FILE)");
            let path = laiath_diag::diag_env!("LAIATH_TRACE_FILE").unwrap_or_else(|_| "kernel-trace.jsonl".to_string());
            let gold = first_gold.as_ref().expect("orchard golden");
            let counts: Vec<std::collections::BTreeMap<String, usize>> =
                [2usize, 3, 5].iter().map(|&m| vdev_tally(&fx, &prompts[0].1, gold, m, &path)).collect();
            for (m, c) in [2usize, 3, 5].iter().zip(&counts) {
                let s: Vec<String> = c.iter().map(|(k, v)| format!("{k}={v}")).collect();
                println!("[q4m_vdev] tally m={m} {}", s.join(" "));
            }
            let n = |i: usize, k: &str| counts[i].get(k).copied().unwrap_or(0) as i64;
            let names: std::collections::BTreeSet<&String> = counts.iter().flat_map(|c| c.keys()).collect();
            let mdep: std::collections::BTreeSet<String> =
                names.iter().filter(|k| n(0, k) != n(2, k)).map(|k| k.to_string()).collect();
            let expect: std::collections::BTreeSet<String> = BASE_PER_ROW_KERNELS.iter().map(|k| k.to_string()).collect();
            let gdn_layers = fx.weights.layer_types.iter().filter(|t| **t == crate::model::weights::LayerType::Gdn).count();
            let ple_layers = fx
                .weights
                .qwen4moe
                .as_ref()
                .map_or(0, |g| (0..fx.weights.n_layers).filter(|&il| il == g.ple_params.layer).count());
            let mut ok = mdep == expect;
            let mut slopes: Vec<String> = Vec::new();
            for (name, (kind, sites)) in BASE_PER_ROW_KERNELS.iter().zip(BASE_PER_ROW_SLOPE.iter()) {
                let want = (match kind { SiteKind::PleLayer => ple_layers } * sites) as i64;
                let slope = n(1, name) - n(0, name);
                slopes.push(format!("{name}:{slope}"));
                ok &= n(2, name) - n(0, name) == 3 * slope && slope == want;
            }
            println!(
                "[q4m_vdev] tally_ok={} mdep={} slope={}",
                ok as u8,
                mdep.iter().cloned().collect::<Vec<_>>().join(","),
                slopes.join(",")
            );
            if !ok {
                tally_failure = Some(format!("mdep={mdep:?} expected={expect:?} slopes={slopes:?} gdn_layers={gdn_layers} ple_layers={ple_layers}"));
            }
        }

        assert!(all_swing.is_finite() && all_dev.is_finite(), "non-finite swing or deviation");
        assert!(
            all_swing < QWEN36_NEAR_TIE_MARGIN,
            "verify gap swing {all_swing} >= {QWEN36_NEAR_TIE_MARGIN} (Qwen3.6 margin)"
        );
        assert_eq!(all_flips, 0, "verify argmax flips against a decode margin >= {QWEN36_NEAR_TIE_MARGIN}");
        assert!(control_ok, "negative control (verify row r vs decode row r + 1) never exceeded {QWEN36_NEAR_TIE_MARGIN}: the metric is blind");
        assert!(skipctl_ok, "skip-restore mutation control did not exceed {QWEN36_NEAR_TIE_MARGIN}: the partial arm does not exercise the restore");
        if let Some(f) = tally_failure {
            panic!("tally mode: {f}");
        }
    }
}

/// 12-11 S2 WP-S2q3a: device-correct row cap table of the ragged DFlash2 route (DA-2, RT-S2-17).
#[cfg(test)]
mod df2b_tests {
    use super::*;
    use crate::model::forward::qwen4moe_batch::R_SERVE_MAX;

    /// U2: on a dGPU the table names every kernel the ragged route calls with its `q4m_cap` dGPU value (the four
    /// non-dGPU-split kernels included) and no MTP-draft-only kernel; on the iGPU it is the MTP batch table (all >= 80).
    /// Positive control: on a dGPU the table is NOT the old top-level iGPU table (some cap is below
    /// `Q4M_BATCH_ROWS_MAX`, so the pre-change check passed vacuously) and a `rows_max` one above `R_SERVE_MAX` is
    /// refused by the same comparison `Q4mShared::with_rows_max` runs.
    #[test]
    fn q4m_df2_caps() {
        use laiath_kernels::{
            bf16w, qwen4moe as q, qwen4moe_batch_attn, qwen4moe_batch_gdn, qwen4moe_df2b_rrow, qwen4moe_moe_rrow, ple,
            qwen4moe_verify_commit,
        };
        let caps = batch_row_caps();
        let get = |n: &str| caps.iter().find(|(name, _)| *name == n).map(|&(_, c)| c);
        if q::q4m_cap(1, 0) == 1 {
            // iGPU (PTL): the MTP batch table, every cap holds 80 rows
            assert!(caps.iter().all(|&(_, c)| c >= Q4M_BATCH_ROWS_MAX), "{caps:?}");
            assert!(get("MTP_MOE_M_MAX").is_some() && get("Q8_MROW_M_MAX").is_some(), "{caps:?}");
            return;
        }
        // dGPU: the R-row entries
        assert_eq!(get("GDN_INPROJ_ROWS_M_MAX"), Some(qwen4moe_df2b_rrow::DF2B_RROW_R_MAX));
        assert_eq!(get("LM_HEAD_ROWS_M_MAX"), Some(qwen4moe_df2b_rrow::DF2B_RROW_R_MAX));
        assert_eq!(get("HC_MIX_RROW_ROWS_MAX"), Some(q::HC_MIX_RROW_ROWS_MAX));
        assert_eq!(get("MOE_Q4K_DECODE_ROWS_M_MAX"), Some(qwen4moe_moe_rrow::MOE_RROW_R_MAX));
        assert_eq!(get("PLE_MIX_RROW_ROWS_MAX"), Some(ple::PLE_MIX_RROW_ROWS_MAX));
        // the four non-dGPU-split kernels keep their one symbol's cap
        assert_eq!(get("GDN_CORE_SESS_ROWS_M_MAX"), Some(qwen4moe_batch_gdn::GDN_CORE_SESS_ROWS_M_MAX));
        assert_eq!(get("BATCH_ATTN_ROWS_MAX"), Some(qwen4moe_batch_attn::BATCH_ATTN_ROWS_MAX));
        assert_eq!(get("BF16W_MATVEC_ROWS_MAX"), Some(bf16w::BF16W_MATVEC_ROWS_MAX));
        assert_eq!(get("MULTI_COPY_TAB_MAX"), Some(qwen4moe_verify_commit::MULTI_COPY_TAB_MAX));
        // no MTP-draft-only kernel on the dGPU ragged route
        for n in ["MTP_ROWS_M_MAX", "Q8_MROW_M_MAX", "Q5K_MROW_M_MAX", "MTP_MOE_M_MAX", "HC_MIX_DECODE_Q8_M_MAX"] {
            assert!(get(n).is_none(), "{n} must not gate the dGPU ragged route: {caps:?}");
        }
        // every listed cap serves R_SERVE_MAX rows; the per-session caps serve n_s 8
        assert!(caps.iter().all(|&(_, c)| c >= R_SERVE_MAX), "{caps:?}");
        for (n, c) in batch_sess_row_caps() {
            assert!(c >= crate::model::forward::qwen4moe_verify::VERIFY_M_MAX, "{n}={c}");
        }
        // controls: the table is the dGPU one (below the iGPU 80), and one row above R_SERVE_MAX is refused
        let min = caps.iter().map(|&(_, c)| c).min().expect("non-empty");
        assert!(min < Q4M_BATCH_ROWS_MAX, "dGPU table equals the iGPU table: {caps:?}");
        assert!(caps.iter().any(|&(_, c)| c < R_SERVE_MAX + 1), "rows_max {} would pass: {caps:?}", R_SERVE_MAX + 1);
    }
}
