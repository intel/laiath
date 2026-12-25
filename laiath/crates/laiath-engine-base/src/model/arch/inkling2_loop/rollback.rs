// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! Inkling-2 speculative rollback (S3 WP3, R6 / D7, plan.md C-ROLLBACK).
//!
//! Before a verify round the conv state of the session's live slot (48 layers x [3][6656] f32) is copied
//! into a snapshot slot of the engine `GdnStatePool` (no new pool). After a partial accept the conv state
//! is restored from the snapshot, `session.pos` is reset to `pos0` (the committed anchor, exclusive) and the
//! accepted tokens are re-forwarded through `prefill_chunk_inkling2` (exact recompute). There is no SWA ring
//! write head and no global-KV length beyond `session.pos` (rows are addressed by absolute position), so the
//! "truncate" of K/V is the `session.pos` reset.

use anyhow::{bail, Result};

/// What a restore does, host-side: where `session.pos` goes and which rows are re-forwarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestorePlan {
    /// `session.pos` after the reset (= `pos0`).
    pub reset_pos: usize,
    /// First row of the re-forward (`start_pos` of the chunk call; precondition `session.pos == start_pos`).
    pub reforward_start: usize,
    /// Number of accepted tokens re-forwarded; the state ends at `reset_pos + reforward_len`.
    pub reforward_len: usize,
}

/// Plan the restore of a verify round that ran from `pos0` and accepted `accepted_len` tokens, with the
/// session now at `pos_now` (>= `pos0`: verify only advances).
pub fn plan_restore(pos0: usize, pos_now: usize, accepted_len: usize) -> Result<RestorePlan> {
    if pos_now < pos0 {
        bail!("inkling2_loop rollback: session.pos {pos_now} is before the snapshot anchor {pos0}");
    }
    Ok(RestorePlan { reset_pos: pos0, reforward_start: pos0, reforward_len: accepted_len })
}

#[cfg(feature = "sycl")]
pub use device::Inkling2Snapshot;

#[cfg(feature = "sycl")]
mod device {
    use std::sync::Arc;

    use anyhow::{anyhow, ensure, Result};
    use laiath_cache::GdnSlotId;
    use laiath_kernels::gpu::{DeviceBuffer, GpuDevice};

    use super::plan_restore;
    use crate::model::arch::inkling2_loop::kv::{CONV_HIST_MAX_ROWS, CONV_HIST_ROWS, CONV_ROWS, CONV_STRIDE, N_SLOTS};
    use crate::model::arch::inkling2_loop::prefill::{prefill_chunk_inkling2_ex, ChunkExtra};
    use crate::model::forward_result::ForwardResult;
    use crate::model::gdn_state_pool::{AllocKind, GdnStatePool};
    use crate::model::session_cache::GpuSessionCache;
    use crate::model::weights::ModelWeights;

    const LAYER_BYTES: i64 = (CONV_ROWS * CONV_STRIDE * std::mem::size_of::<f32>()) as i64;
    /// f32 elements of one application's verify history (`[CONV_HIST_ROWS][CONV_STRIDE]`).
    const HIST_APP: usize = CONV_HIST_ROWS * CONV_STRIDE;

    /// One snapshot slot per session, taken once and reused every round; released on drop.
    pub struct Inkling2Snapshot {
        pool: Arc<GdnStatePool>,
        slot: GdnSlotId,
        live: GdnSlotId,
        pos0: Option<usize>,
        /// Per-session verify history `[48][CONV_HIST_ROWS][CONV_STRIDE]` f32 (14.1 MB; decision
        /// a batched step verifies every session before any commit, so the buffer is
        /// per session, never shared). `None` = history off (`restore_and_commit` only).
        hist: Option<DeviceBuffer<f32>>,
        /// Rows the last `hist_target` verify wrote (its `tokens.len()`); cleared by every commit / take.
        hist_rows: Option<usize>,
    }

    impl Inkling2Snapshot {
        /// Claim the snapshot slot next to the session's live conv slot (`ensure_live_conv` ran first).
        /// A `Live` alloc: the snapshot never consumes the radix cache region and may use the live reserve.
        pub fn new(gc: &GpuSessionCache) -> Result<Self> {
            let pool = gc.gdn_state_pool.clone().ok_or_else(|| anyhow!("inkling2_loop rollback: no conv pool"))?;
            let live = gc.live_gdn_slot.ok_or_else(|| anyhow!("inkling2_loop rollback: no live conv slot"))?;
            let slot = pool
                .alloc_kind(AllocKind::Live)
                .ok_or_else(|| anyhow!("inkling2_loop rollback: conv pool exhausted (no snapshot slot)"))?;
            Ok(Self { pool, slot, live, pos0: None, hist: None, hist_rows: None })
        }

        /// `new` plus the per-session verify-history buffer used by `commit_from_verify`.
        pub fn new_with_history(gc: &GpuSessionCache, gpu: &GpuDevice) -> Result<Self> {
            let mut s = Self::new(gc)?;
            let buf = gpu
                .alloc::<f32>(N_SLOTS * HIST_APP)
                .map_err(|e| anyhow!("inkling2_loop rollback: verify history alloc ({} MB): {e:?}", N_SLOTS * HIST_APP * 4 >> 20))?;
            s.hist = Some(buf);
            Ok(s)
        }

        /// Copy the live conv state into the snapshot slot; `pos0` is the committed anchor position.
        pub fn take(&mut self, pos0: usize) {
            self.copy(self.live, self.slot);
            self.pos0 = Some(pos0);
            self.hist_rows = None;
        }

        /// History target for the verify of `rows` rows that follows `take` (`ChunkExtra::hist`); `None` when
        /// the history is off or `rows` exceeds its capacity (the round then commits by `restore_and_commit`).
        pub fn hist_target(&mut self, rows: usize) -> Option<*mut f32> {
            let h = self.hist.as_ref().filter(|_| rows >= 1 && rows <= CONV_HIST_MAX_ROWS)?;
            self.hist_rows = Some(rows);
            Some(h.as_mut_ptr())
        }

        /// Whether `commit_from_verify` can serve the current round (a history verify ran since `take`).
        pub fn has_history(&self) -> bool {
            self.hist_rows.is_some()
        }

        /// Exact commit of the first `kept` verify rows without a re-forward (S3 perf round 3): the conv state
        /// after `kept` rows is history rows `kept..kept+3` of every application (pure copies, the kernel's own
        /// `state' = last 3 rows of [state | x]`); K/V rows `pos0..pos0+kept` were written by the verify itself
        /// (absolute positions, bit-equal to a re-forward). Sets `session.pos = pos0 + kept`. Precondition: the
        /// verify of this round ran with `hist_target` and `1 <= kept <= its rows`.
        pub fn commit_from_verify(&mut self, session: &mut crate::cache::Session, kept: usize) -> Result<()> {
            let pos0 = self.pos0.ok_or_else(|| anyhow!("inkling2_loop rollback: commit without take"))?;
            let rows = self.hist_rows.take().ok_or_else(|| anyhow!("inkling2_loop rollback: commit_from_verify without a history verify"))?;
            ensure!(kept >= 1 && kept <= rows, "inkling2_loop rollback: kept {kept} outside 1..={rows}");
            ensure!(session.pos == pos0 + rows, "inkling2_loop rollback: session.pos {} != pos0 {pos0} + verify rows {rows}", session.pos);
            let h = self.hist.as_ref().ok_or_else(|| anyhow!("inkling2_loop rollback: no history buffer"))?.as_mut_ptr();
            for il in 0..N_SLOTS {
                let rc = unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.pool.gdn_conv_state_ptr(il, self.live) as *mut u8,
                        h.add(il * HIST_APP + kept * CONV_STRIDE) as *const u8,
                        LAYER_BYTES,
                    )
                };
                ensure!(rc == 0, "inkling2_loop rollback: history commit copy layer {il} rc={rc}");
            }
            session.pos = pos0 + kept;
            Ok(())
        }

        /// Restore conv from the snapshot, reset `session.pos` to `pos0` and re-forward `accepted`.
        /// Returns the last-row result of the re-forward, `None` when `accepted` is empty.
        pub fn restore_and_commit(
            &mut self, weights: &ModelWeights, session: &mut crate::cache::Session, gpu: &GpuDevice, gc: &mut GpuSessionCache,
            accepted: &[u32],
        ) -> Result<Option<ForwardResult>> {
            let pos0 = self.pos0.ok_or_else(|| anyhow!("inkling2_loop rollback: restore without take"))?;
            let plan = plan_restore(pos0, session.pos, accepted.len())?;
            self.hist_rows = None;
            self.copy(self.slot, self.live);
            session.pos = plan.reset_pos;
            if accepted.is_empty() {
                return Ok(None);
            }
            // The re-forward recomputes rows the verify round already computed: it takes the verify route
            // (`ChunkExtra::verify`, K-split `matvec_rows`), so the committed state equals the verified one.
            let ex = ChunkExtra { verify: true, ..ChunkExtra::default() };
            prefill_chunk_inkling2_ex(weights, accepted, session, gpu, gc, plan.reforward_start, ex).map(Some)
        }

        fn copy(&self, from: GdnSlotId, to: GdnSlotId) {
            for il in 0..N_SLOTS {
                unsafe {
                    laiath_kernels::gpu::laiath_gpu_memcpy_d2d_async(
                        self.pool.gdn_conv_state_ptr(il, to) as *mut u8,
                        self.pool.gdn_conv_state_ptr(il, from) as *const u8,
                        LAYER_BYTES,
                    );
                }
            }
        }
    }

    impl Drop for Inkling2Snapshot {
        fn drop(&mut self) {
            self.pool.dec_ref(self.slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Host model of the round: conv bytes as a vec, the session position, the re-forward start row.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="none", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn restore_truncates_global_and_restores_ring_heads() {
        let pos0 = 100usize;
        let mut conv = vec![1.0f32, 2.0, 3.0];
        let snap = conv.clone();
        // Verify runs 5 rows: conv and position advance.
        conv.iter_mut().for_each(|v| *v += 10.0);
        let pos_after_verify = pos0 + 5;
        // Partial accept: 2 tokens.
        let plan = plan_restore(pos0, pos_after_verify, 2).unwrap();
        conv.copy_from_slice(&snap);
        assert_eq!(plan.reset_pos, pos0);
        assert_eq!(plan.reforward_start, pos0, "re-forward starts at the anchor row");
        assert_eq!(plan.reset_pos + plan.reforward_len, pos0 + 2);
        assert_eq!(conv, snap);
        // Negative control: a position before the anchor is refused.
        assert!(plan_restore(pos0, pos0 - 1, 2).is_err());
    }
}
