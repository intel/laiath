// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 per-slot KV / conv-state layout (C-SLOT, KV formula, plan.md section 5).
//!
//! Host-only sizing and block-table math (testable without a GPU), plus the sycl-gated device
//! state allocation. 48 application slots: 8 global (`G` rows through lazily allocated pool block ids)
//! and 40 SWA (ring of `R` rows through the backing slot ring).

use anyhow::{bail, Result};

/// KV page size of the KD2 paged entry.
pub const PAGE: usize = 64;
/// SWA window of the model (`attention.sliding_window`).
pub const WINDOW: usize = 1024;
/// Bytes per token per slot: 8 kv heads x 128 x (K+V) x bf16.
pub const BYTES_PER_TOKEN_SLOT: usize = 4096;
/// Conv state per slot: `[3][6656]` f32 (KD3 host contract).
pub const CONV_ROWS: usize = 3;
pub const CONV_STRIDE: usize = 6656;
pub const CONV_BYTES_PER_SLOT: usize = CONV_ROWS * CONV_STRIDE * 4;
/// Channel offsets inside a conv-state row.
pub const CONV_OFF_K: usize = 0;
pub const CONV_OFF_V: usize = 1024;
pub const CONV_OFF_ATTN_POST: usize = 2048;
pub const CONV_OFF_FFN_POST: usize = 4352;
/// Verify-history rows per application (S3 perf round 3): `[state before verify | verify x]`, `3 + 8` rows
/// of `CONV_STRIDE` f32; the conv state after keeping the first `k` verify rows is rows `k..k+3`.
pub const CONV_HIST_MAX_ROWS: usize = 8;
pub const CONV_HIST_ROWS: usize = CONV_ROWS + CONV_HIST_MAX_ROWS;

pub fn roundup_page(n: usize) -> usize {
    n.div_ceil(PAGE) * PAGE
}

/// Pool cushion in blocks; the one definition is the engine constant.
pub(crate) use crate::INKLING2_POOL_CUSHION_BLOCKS as GLOBAL_CUSHION_BLOCKS;

/// SWA ring rows for a prefill chunk: `roundup_page(WINDOW - 1 + chunk)` (before the `max_ctx` clamp of `KvLayout::r`).
pub fn ring_rows_for_chunk(chunk: usize) -> usize {
    roundup_page(WINDOW - 1 + chunk)
}
/// Bytes of one global block id across the 8 global ranks (`8 * 64 * 4096`).
pub const GLOBAL_BLOCK_BYTES: usize = N_GLOBAL * PAGE * BYTES_PER_TOKEN_SLOT;

/// C-BYTES `restored_bytes` of a radix hit at `snap_pos` tokens (wp/WP7.md Contract 9, me_radix_hit.py `cbytes`):
/// `4096 * (8 * S + 40 * min(S, WINDOW - 1)) + 48 * conv slot`; `S` is in tokens, never blocks.
pub fn hit_restored_bytes(snap_pos: usize) -> u64 {
    (BYTES_PER_TOKEN_SLOT * (N_GLOBAL * snap_pos + N_SWA * snap_pos.min(WINDOW - 1)) + N_SLOTS * CONV_BYTES_PER_SLOT)
        as u64
}

/// C-BYTES `copied_bytes` of a radix hit: the SWA window rows plus the conv slot (global rows are shared blocks):
/// `4096 * 40 * min(S, WINDOW - 1) + 48 * conv slot`.
pub fn hit_copied_bytes(snap_pos: usize) -> u64 {
    (BYTES_PER_TOKEN_SLOT * N_SWA * snap_pos.min(WINDOW - 1) + N_SLOTS * CONV_BYTES_PER_SLOT) as u64
}

/// SWA ring bytes of one session line at the default chunk 512: `4096 * 40 * 1536` (24 ring blocks x 64 rows).
pub const SWA_SLOT_BYTES: usize = 251_658_240;
/// Conv bytes of one conv slot across the 48 application ranks (`48 * 3 * 6656 * 4`).
pub const CONV_SLOT_BYTES: usize = N_SLOTS * CONV_BYTES_PER_SLOT;
/// Draft KV bytes per global pool block (S3 draft cache; plan.md C-DRIVER SLOTS-FORMULA).
pub const DRAFT_KV_BLOCK_BYTES: usize = 786_432;
/// Radix snapshot conv slots beside the live ones (engine default).
pub const RADIX_SNAPSHOT_CONV_SLOTS: usize = 16;

/// C-SLOT: resources for `mc` concurrent Inkling-2 sessions (pure; plan.md section 8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2SlotPlan {
    pub kv_blocks: usize,
    pub swa_slots: usize,
    pub conv_slots: usize,
    pub bytes: u64,
}

/// `kv_blocks = mc*ceil(max_ctx/64)+8`; SWA ring lines `mc` (conv is the only snapshotted state, no SWA snapshot
/// line); conv slots `16 + mc (+ mc with a draft)`; `bytes` = SLOTS-FORMULA sum.
pub fn inkling2_slot_plan(mc: usize, max_ctx: usize, draft: bool) -> Inkling2SlotPlan {
    let mc = mc.max(1);
    let kv_blocks = mc * max_ctx.div_ceil(PAGE) + GLOBAL_CUSHION_BLOCKS;
    let swa_slots = mc;
    let conv_slots = RADIX_SNAPSHOT_CONV_SLOTS + mc + if draft { mc } else { 0 };
    let mut bytes = kv_blocks * GLOBAL_BLOCK_BYTES + swa_slots * SWA_SLOT_BYTES + conv_slots * CONV_SLOT_BYTES;
    if draft {
        bytes += kv_blocks * DRAFT_KV_BLOCK_BYTES;
    }
    Inkling2SlotPlan { kv_blocks, swa_slots, conv_slots, bytes: bytes as u64 }
}

impl Inkling2SlotPlan {
    /// Coarse fit against the device ceiling; an unreadable ceiling (`None`) does not refuse.
    pub fn fits(&self, ceiling: Option<u64>) -> bool {
        ceiling.is_none_or(|c| self.bytes <= c)
    }

    /// C-LOG `INKLING2-SLOTS` line (ceiling `unknown` when unreadable).
    pub fn log_line(&self, mc: usize, ceiling: Option<u64>) -> String {
        let ceil = ceiling.map_or_else(|| "unknown".to_string(), |c| c.to_string());
        format!(
            "INKLING2-SLOTS mc={mc} kv_blocks={} swa_slots={} conv_slots={} bytes={} ceiling={ceil} fit={}",
            self.kv_blocks,
            self.swa_slots,
            self.conv_slots,
            self.bytes,
            self.fits(ceiling) as u8
        )
    }
}

/// Effective prefill chunk, resolved as the engine does (`lib.rs:3483-3506`): env
/// `LAIATH_PREFILL_CHUNK_SIZE` parsed > 0, else the arch default.
pub fn resolve_chunk(env_value: Option<&str>, arch_default: usize) -> usize {
    match env_value.and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if n > 0 => n,
        _ => arch_default,
    }
}

/// `resolve_chunk` over the process environment and `default_prefill_chunk_size("inkling2_loop")`.
pub fn effective_chunk() -> usize {
    let env = std::env::var("LAIATH_PREFILL_CHUNK_SIZE").ok();
    resolve_chunk(env.as_deref(), laiath_model::arches::default_prefill_chunk_size("inkling2_loop"))
}

/// Number of application slots (24 physical + 2 extra passes x 12 loop layers).
pub const N_SLOTS: usize = 48;
pub const N_GLOBAL: usize = 8;
pub const N_SWA: usize = 40;

/// KV pool geometry for one `(max_ctx, chunk)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvLayout {
    pub max_ctx: usize,
    pub chunk: usize,
    /// Global slot rows, `roundup_page(max_ctx)`.
    pub g: usize,
    /// `roundup_page(window - 1 + chunk)`.
    pub ring_rows: usize,
    /// SWA slot rows, `roundup_page(min(max_ctx, ring_rows))`.
    pub r: usize,
}

impl KvLayout {
    pub fn new(max_ctx: usize, chunk: usize) -> Result<Self> {
        if max_ctx == 0 || chunk == 0 {
            bail!("inkling2_loop: KvLayout needs max_ctx > 0 and chunk > 0 (got {max_ctx}, {chunk})");
        }
        let ring_rows = ring_rows_for_chunk(chunk);
        let g = roundup_page(max_ctx);
        Ok(Self {
            max_ctx,
            chunk,
            g,
            ring_rows,
            r: roundup_page(max_ctx.min(ring_rows)),
        })
    }

    /// `4096 * (8*G + 40*R)`.
    pub fn bytes(&self) -> usize {
        BYTES_PER_TOKEN_SLOT * (N_GLOBAL * self.g + N_SWA * self.r)
    }

    /// Bytes of one global slot pool (K plus V).
    pub fn global_slot_bytes(&self) -> usize {
        BYTES_PER_TOKEN_SLOT * self.g
    }

    /// Bytes of one SWA slot pool (K plus V).
    pub fn swa_slot_bytes(&self) -> usize {
        BYTES_PER_TOKEN_SLOT * self.r
    }

    /// The V06 log line (printed once at load by `weights::init_inkling2_pool`).
    pub fn log_line(&self) -> String {
        format!(
            "INKLING2-KV slots={N_SLOTS} global={N_GLOBAL} swa={N_SWA} ring_rows={} chunk={} bytes={}",
            self.r,
            self.chunk,
            self.bytes()
        )
    }

    /// Largest SWA q_len per attention call (RT-106). When `max_ctx <= window` the ring holds every
    /// position, so a scheduler chunk goes through unsplit; otherwise `min(chunk, R - min(R, 1023))`.
    pub fn swa_sub_chunk(&self) -> usize {
        swa_sub_chunk(self.max_ctx, self.chunk)
    }
}

/// See [`KvLayout::swa_sub_chunk`]; usize arithmetic never underflows.
pub fn swa_sub_chunk(max_ctx: usize, chunk: usize) -> usize {
    if max_ctx <= WINDOW {
        return chunk;
    }
    let ring_rows = roundup_page(WINDOW - 1 + chunk);
    let r = roundup_page(max_ctx.min(ring_rows));
    chunk.min(r - r.min(WINDOW - 1))
}

/// Split `n_tokens` into consecutive sub-chunks of at most `sub` tokens.
pub fn split_sub_chunks(n_tokens: usize, sub: usize) -> Vec<usize> {
    let sub = sub.max(1);
    let mut out = Vec::with_capacity(n_tokens.div_ceil(sub));
    let mut left = n_tokens;
    while left > 0 {
        let n = left.min(sub);
        out.push(n);
        left -= n;
    }
    out
}

/// Layer types of the 48 application ranks in application order: global ranks full attention,
/// SWA ranks sliding window (the coordinator and `SharedBlockPool` layer table).
pub fn rank_layer_types(slot_is_global: &[bool]) -> Vec<laiath_cache::LayerType> {
    slot_is_global
        .iter()
        .map(|&g| if g { laiath_cache::LayerType::FullAttention } else { laiath_cache::LayerType::SlidingWindow })
        .collect()
}

/// The load-time `INKLING2-KV-BACKING` line; `bytes` is `inkling2_backing_bytes` (engine helper).
pub fn backing_log_line(total_blocks: usize, ring_blocks: usize, bytes: usize) -> String {
    format!(
        "INKLING2-KV-BACKING ranks={N_SLOTS} page={PAGE} global_blocks={total_blocks} swa_blocks={ring_blocks} bytes={bytes}"
    )
}

/// The load-time `INKLING2-KV-POOL` line; `override_raw` is the parsed `LAIATH_POOL_BLOCKS` override (I11 K3).
pub fn pool_log_line(total_blocks: usize, max_ctx: usize, max_concurrent: usize, override_raw: Option<usize>) -> String {
    let source = match override_raw {
        Some(n) => format!("override(LAIATH_POOL_BLOCKS={n})"),
        None => "formula".to_string(),
    };
    format!(
        "INKLING2-KV-POOL blocks={total_blocks} logical={} cushion={GLOBAL_CUSHION_BLOCKS} block_bytes={GLOBAL_BLOCK_BYTES} max_concurrent={max_concurrent} source={source}",
        max_ctx.div_ceil(PAGE)
    )
}

#[cfg(feature = "sycl")]
pub use device::*;

#[cfg(feature = "sycl")]
mod device {
    use anyhow::{anyhow, Result};
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    use super::*;
    use crate::model::shared_kv_backing::SharedKvBacking;

    /// The engine `SharedKvBacking` of the 48 application ranks (page 64): `total_blocks` blocks per
    /// global rank, `ring_blocks * mc` blocks per SWA rank. Shared by the engine arm and the standalone cache.
    pub fn alloc_backing(gpu: &GpuDevice, slot_is_global: &[bool], total_blocks: usize, ring_blocks: usize, mc: usize) -> Result<SharedKvBacking> {
        if slot_is_global.len() != N_SLOTS {
            return Err(anyhow!("inkling2_loop: expected {N_SLOTS} slots, got {}", slot_is_global.len()));
        }
        let mc = mc.max(1);
        let per_rank: Vec<usize> = slot_is_global.iter().map(|&g| if g { total_blocks } else { ring_blocks * mc }).collect();
        Ok(SharedKvBacking::alloc_per_layer(gpu, &vec![8 * 128; N_SLOTS], &per_rank, PAGE)?
            .with_total_blocks(total_blocks)
            .with_pool_block_bytes(GLOBAL_BLOCK_BYTES)
            .with_swa_layer_flags(slot_is_global.iter().map(|g| !g).collect())?
            .with_swa_max_concurrent(mc)
            // N4: a window in blocks disables the host tier (`supports_host_tier`).
            .with_swa_window_blocks(Some(WINDOW / PAGE)))
    }

    /// Read view of one session's K/V: the engine backing plus the session cache's device block tables.
    pub struct KvView<'a> {
        pub backing: &'a SharedKvBacking,
        pub tables: &'a [DeviceBuffer<i32>],
        /// Length of every table (`paged_table_blocks`).
        pub n_blocks: usize,
        /// The session's live conv slot in the engine `GdnStatePool` (#369 WP7).
        pub conv_pool: &'a crate::model::gdn_state_pool::GdnStatePool,
        pub conv_slot: laiath_cache::GdnSlotId,
    }

    impl<'a> KvView<'a> {
        /// Base pointer of application layer `l`'s `[3][6656]` conv state (`gdn_conv_states[l] + live_slot * 19968`).
        pub fn conv_layer_ptr(&self, l: usize) -> *mut f32 {
            debug_assert!(l < N_SLOTS);
            self.conv_pool.gdn_conv_state_ptr(l, self.conv_slot)
        }

        /// Zero the live slot's conv state (sequence start / slot reuse).
        pub fn reset_conv(&self) -> Result<()> {
            self.conv_pool.zero_conv_slot(self.conv_slot)
        }

        pub fn k_pool(&self, slot: usize) -> &DeviceBuffer<u16> {
            &self.backing.k[slot]
        }

        pub fn v_pool(&self, slot: usize) -> &DeviceBuffer<u16> {
            &self.backing.v[slot]
        }

        pub fn pool_blocks(&self, slot: usize) -> usize {
            self.backing.blocks_for(slot)
        }

        pub fn table(&self, slot: usize) -> &DeviceBuffer<i32> {
            &self.tables[slot]
        }
    }

    /// Per-session Inkling-2 layout. The conv state is a live slot of the engine `GdnStatePool`
    /// (`KvView::conv_layer_ptr`); K/V rows live in the engine backing, tables in the session cache.
    pub struct Inkling2State {
        pub layout: KvLayout,
    }

    impl Inkling2State {
        pub fn alloc(_gpu: &GpuDevice, layout: KvLayout) -> Result<Self> {
            // The INKLING2-KV line is printed once at load (`init_inkling2_pool`); this is per session.
            tracing::debug!("{}", layout.log_line());
            Ok(Self { layout })
        }
    }

    /// Make sure the cache owns a live conv slot in a `GdnStatePool` (N3).
    /// The engine pool (`gc.gdn_state_pool`) is used when present; a cache without one (a standalone
    /// test or bench cache) gets a private 1-slot conv-only pool. A fresh slot is zeroed.
    pub fn ensure_live_conv(gc: &mut crate::model::session_cache::GpuSessionCache, gpu: &GpuDevice) -> Result<()> {
        ensure_live_conv_slots(gc, gpu, 1)
    }

    /// `ensure_live_conv` for a session that also takes a rollback snapshot slot (a draft is loaded): the
    /// private standalone pool gets 2 slots (live + snapshot). The engine pool is sized in `lib.rs`.
    pub fn ensure_live_conv_with_snapshot(gc: &mut crate::model::session_cache::GpuSessionCache, gpu: &GpuDevice) -> Result<()> {
        ensure_live_conv_slots(gc, gpu, 2)
    }

    fn ensure_live_conv_slots(gc: &mut crate::model::session_cache::GpuSessionCache, gpu: &GpuDevice, slots: u32) -> Result<()> {
        use crate::model::gdn_state_pool::{AllocKind, GdnStatePool};
        if gc.live_gdn_slot.is_some() && gc.gdn_state_pool.is_some() {
            return Ok(());
        }
        if gc.gdn_state_pool.is_none() {
            let pool = GdnStatePool::with_geometry(gpu, N_SLOTS, 0, CONV_ROWS * CONV_STRIDE, slots, 0)
                .map_err(|e| anyhow!("inkling2_loop private conv pool: {e:?}"))?;
            gc.gdn_state_pool = Some(std::sync::Arc::new(pool));
        }
        let pool = gc.gdn_state_pool.as_ref().ok_or_else(|| anyhow!("inkling2_loop: no conv pool"))?;
        let slot = pool.alloc_kind(AllocKind::Live).ok_or_else(|| anyhow!("inkling2_loop: conv pool exhausted (no live slot)"))?;
        if let Err(e) = pool.zero_conv_slot(slot) {
            let _ = pool.dec_ref(slot);
            return Err(e);
        }
        gc.live_gdn_slot = Some(slot);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pool_log_line_source_fields() {
        let f = pool_log_line(4104, 65536, 4, None);
        assert!(
            f.starts_with("INKLING2-KV-POOL blocks=4104 logical=1024 cushion=8 block_bytes=2097152"),
            "{f}"
        );
        assert!(f.ends_with("max_concurrent=4 source=formula"), "{f}");
        let o = pool_log_line(40, 2048, 4, Some(40));
        assert!(o.ends_with("source=override(LAIATH_POOL_BLOCKS=40)"), "{o}");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn slot_plan_sizes_for_mc() {
        let p = inkling2_slot_plan(4, 8192, false);
        assert_eq!((p.kv_blocks, p.swa_slots, p.conv_slots), (520, 4, 20));
        assert_eq!(p.bytes, 520u64 * 2_097_152 + 4 * 251_658_240 + 20 * 3_833_856);
        let q = inkling2_slot_plan(2, 65536, true);
        assert_eq!((q.kv_blocks, q.swa_slots, q.conv_slots), (2056, 2, 20));
        assert_eq!(q.bytes, 2056u64 * 2_097_152 + 2 * 251_658_240 + 20 * 3_833_856 + 2056 * 786_432);
        assert_eq!(inkling2_slot_plan(4, 8192, false).kv_blocks, 4 * 128 + 8);
        assert!(p.log_line(4, Some(u64::MAX)).starts_with("INKLING2-SLOTS mc=4 kv_blocks=520 swa_slots=4 conv_slots=20 bytes="));
        assert!(p.log_line(4, Some(u64::MAX)).ends_with("fit=1"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn slot_plan_refuses_over_ceiling() {
        let p = inkling2_slot_plan(4, 8192, false);
        assert!(!p.fits(Some(p.bytes - 1)));
        assert!(p.fits(Some(p.bytes)));
        assert!(p.fits(None));
        assert!(p.log_line(4, Some(p.bytes - 1)).ends_with("fit=0"));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_bytes_formula_matrix() {
        for (ctx, want) in [(512, 100_663_296usize), (1024, 201_326_592), (8192, 520_093_696), (65536, 2_399_141_888)] {
            let l = KvLayout::new(ctx, 512).unwrap();
            assert_eq!(l.ring_rows, 1536);
            assert_eq!(l.bytes(), want, "max_ctx {ctx}");
        }
        let l = KvLayout::new(8192, 64).unwrap();
        assert_eq!((l.ring_rows, l.r, l.bytes()), (1088, 1088, 446_693_376));
        let l = KvLayout::new(1000, 512).unwrap();
        assert_eq!((l.g, l.r, l.bytes()), (1024, 1024, 201_326_592));
        assert_eq!((l.g % 64, l.r % 64), (0, 0));
        // Negative control: a formula without the roundup would not give the 1000 row figure.
        assert_ne!(4096 * (8 * 1000 + 40 * 1000), l.bytes());
        assert!(KvLayout::new(0, 512).is_err());
        let line = KvLayout::new(512, 512).unwrap().log_line();
        assert_eq!(line, "INKLING2-KV slots=48 global=8 swa=40 ring_rows=512 chunk=512 bytes=100663296");
        assert_eq!(KvLayout::new(4608, 512).unwrap().bytes(), 402_653_184);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn chunk_resolution_matches_engine() {
        assert_eq!(resolve_chunk(None, 512), 512);
        assert_eq!(resolve_chunk(Some("64"), 512), 64);
        assert_eq!(resolve_chunk(Some("0"), 512), 512);
        assert_eq!(resolve_chunk(Some("abc"), 512), 512);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_ring_block_table_and_subchunks() {
        // 2048-token input at chunk 512 -> 4 sub-chunks of 512, each fits the ring.
        let l = KvLayout::new(8192, 512).unwrap();
        let sub = l.swa_sub_chunk();
        assert_eq!(sub, 512);
        let parts = split_sub_chunks(2048, sub);
        assert_eq!(parts, vec![512; 4]);
        assert!(parts.iter().all(|&q| WINDOW - 1 + q <= l.r));
        // max_ctx 1024, 600-token input: unsplit, no ring wrap.
        let l = KvLayout::new(1024, 512).unwrap();
        assert_eq!(l.swa_sub_chunk(), 512);
        assert_eq!(split_sub_chunks(512, l.swa_sub_chunk()), vec![512]);
        // max_ctx 1030: R 1088, sub-chunk 65.
        let l = KvLayout::new(1030, 512).unwrap();
        assert_eq!((l.r, l.swa_sub_chunk()), (1088, 65));
        // chunk 64 default-ring bound.
        assert_eq!(KvLayout::new(8192, 64).unwrap().swa_sub_chunk(), 64);
        // Positive control: a mutated bound (no min) would exceed the ring for max_ctx 1030.
        let l = KvLayout::new(1030, 512).unwrap();
        assert!(WINDOW - 1 + 512 > l.r && WINDOW - 1 + l.swa_sub_chunk() <= l.r);
        assert_eq!(split_sub_chunks(0, 8), Vec::<usize>::new());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hit_route_bytes_c_bytes() {
        // C-BYTES (wp/WP7.md Contract 9, me_radix_hit.py cbytes / side_cbytes), S in tokens.
        assert_eq!(hit_restored_bytes(512), 104_497_152);
        assert_eq!(hit_restored_bytes(1024), 204_996_608);
        assert_eq!(hit_copied_bytes(512), 87_719_936);
        assert_eq!(hit_copied_bytes(1024), 171_442_176);
        // Negative control: the E1 defect (S passed in blocks, 512/64 = 8) gave 5,406,720.
        assert_eq!(hit_restored_bytes(512 / PAGE), 5_406_720);
        assert_ne!(hit_restored_bytes(512 / PAGE), hit_restored_bytes(512));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn conv_state_layout() {
        assert_eq!(CONV_BYTES_PER_SLOT, 79_872);
        assert_eq!(N_SLOTS * CONV_BYTES_PER_SLOT, 3_833_856);
        assert_eq!(CONV_OFF_FFN_POST + 2304, CONV_STRIDE);
    }
}
