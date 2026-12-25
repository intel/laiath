// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

//! SMOE (SSD expert-offload) prefill pipelining — Step 1 of
//! `docs/features/moe-expert-ssd-offload.md` follow-up perf work
//! (task `smoe-pruned-v2-wl14-gaps`).
//!
//! Today's per-layer prefill path (`weights::convert_routed_soa_from_prefetched`,
//! called via `ModelWeights::load_layer_prefill`'s resident-layer alias fast
//! path) allocates a fresh `DeviceArena` per routed-expert tensor (gate/up/
//! down) EVERY layer, immediately frees the previous one, and issues one
//! SYNCHRONOUS `copy_from_host` H2D call per SOA plane (4-5 planes per
//! tensor x up to 3 tensors = 12-14 small blocking H2D copies/layer). This
//! module replaces that with:
//!
//! - **Lever A**: a reusable pinned `HostBuffer` + reusable `DeviceArena`
//!   "slot", double-buffered so layer N+1's staging can begin while layer
//!   N's arena is still being read by the kernel, sized ONCE at
//!   construction (no grow-on-overflow). Gather writes land DIRECTLY in the
//!   pinned buffer's per-plane sub-slices (no intermediate `Vec<u8>` +
//!   extra host-to-host copy — see `gather_*_into` below).
//! - **Lever B**: ONE bulk `raw_memcpy_h2d_copy_queue` H2D copy per layer
//!   (instead of 12-14 small sync copies), submitted on the out-of-order
//!   copy queue with `depend_on_copies()` making the next compute-queue
//!   submission wait non-blockingly instead of a blocking sync — see
//!   `expert_cache.rs`'s `sync_prefetch`/upload pattern for production
//!   precedent of this exact primitive pair. The caller (`prefill.rs`)
//!   issues `prepare(N+1)` right after enqueuing layer N's compute kernels
//!   (not after a `gpu.sync()`), so layer N's GPU compute genuinely overlaps
//!   the host-side gather + H2D-issue for layer N+1.
//!
//! Gated behind `LAIATH_SMOE_PREFILL_ARENA` (implied on by `--ssd-moe-enable`
//! as of the flag consolidation; `=0` opts back out): when off, callers must
//! keep using the existing `convert_routed_soa_from_prefetched` path
//! unchanged (see `ModelWeights::load_layer_prefill_pipelined` in
//! `weights.rs`, which delegates to `load_layer_prefill` byte-identically
//! when this flag is off).
//!
//! # Slot-reuse safety fence (was: unmitigated risk — now closed)
//!
//! With only 2 slots, `prepare(N+2)` reuses the SAME slot `prepare(N)` used.
//! `g_copy_queue` (the queue `raw_memcpy_h2d_copy_queue` submits on) is
//! **out-of-order** with NO automatic dependency on the **separate**
//! in-order compute queue's kernels — USM has no implicit hazard tracking
//! the way SYCL buffers/accessors do — and `depend_on_copies()` only makes
//! the COMPUTE queue wait on pending COPY events (one direction; there is no
//! existing primitive to make the COPY queue wait on a specific prior
//! COMPUTE kernel's completion). Without a fence, `prepare(N+2)`'s copy-queue
//! write could race a still-in-flight compute-queue read of the same device
//! memory from layer N — a real, silent memory-corruption risk, not a
//! cosmetic one.
//!
//! `PrefillSoaPipeline` closes this with a per-slot `pending` flag (see
//! `Slot`/`prepare()`'s doc comment): a slot picked up by `prepare()` that
//! is still `pending` (its previous H2D copy was issued but no
//! `GpuDevice::sync()` — the only "wait for compute" primitive the current
//! FFI exposes — has since proven the reader retired) is drained via a full
//! `gpu.sync()` before being overwritten. This is a *targeted*, per-slot
//! fence, not a blanket per-layer sync: it fires only when the specific
//! slot about to be reused hasn't been proven idle yet, so roughly every
//! OTHER layer transition in steady state still gets genuine overlap (the
//! N/N+1 pair — convert(N+1) truly runs behind compute(N)); the alternating
//! transition pays one full drain instead. See the task report for the
//! exact call-by-call trace across both `prefill_with_cache_qwen` and
//! `prefill_from_pos_qwen`, including the case where a fallback (non-
//! pipelined) layer is interleaved and never touches a slot at all — the
//! `pending` flag is tracked per-slot, not per-layer-index, so that case is
//! handled correctly without any special-casing in the caller loop.
//!
//! Closing this with ZERO drains at all (100% of transitions overlapping)
//! would need a new SYCL-side primitive (e.g. record an event after a
//! layer's last compute kernel, make the copy-queue write for that layer's
//! slot-reuse `depends_on()` it) — that is kernel-design-impl scope (SYCL
//! `.cpp` changes), explicitly out of bounds for this task (see the
//! `[kernel-routing:override]` note routing this work as pure-Rust glue).
//! The per-slot-`pending` fence above is the safe, Rust-only mitigation used
//! instead — no accepted memory-safety risk remains gated behind
//! `LAIATH_SMOE_PREFILL_ARENA=1`.
//!
//! Byte-layout note: `DeviceArena::alloc::<u8>` uses `align_of::<u8>() == 1`
//! (no inter-plane padding), so a sequence of `arena.alloc::<u8>(n)` calls
//! issued right after `rewind()` produces views whose device addresses are
//! *exactly* the cumulative sum of the preceding plane sizes — i.e. bit-for-
//! bit the same layout a single contiguous host buffer written in the same
//! order would need. This lets `prepare()` do all of a layer's small
//! (CPU-only, free) `arena.alloc()` calls up front, then issue exactly ONE
//! bulk device copy from a host buffer that was filled in the identical
//! plane order, and end up with per-plane `DeviceView`s that are
//! byte-identical to what N separate `copy_from_host` calls would have
//! produced.
//!
//! Deliberate duplication note: the per-dtype plane gather (transpose from
//! per-expert-record layout into plane-major layout) below is a byte-for-
//! byte copy of the loop bodies already proven in `weights.rs`'s
//! `Q4kSoaExperts::from_prefetched_soa` / `Q5kSoaExperts::from_prefetched_soa`
//! / `Q6kSoaExperts::from_prefetched_soa` / `Q8SoaExperts::from_prefetched_soa`
//! — except writing straight into pinned-buffer sub-slices instead of a
//! fresh `Vec<u8>` (see `gather_*_into`). It is intentionally NOT refactored
//! to share code with those GPU-owning constructors — see the task report's
//! "Trade-offs" section for why (short version: touching those four proven
//! constructors carries real regression risk to the default flag-off path,
//! which this task cannot re-verify with a GPU build in this environment;
//! duplicating ~15 lines of well-understood, mechanical transpose math per
//! dtype is the lower-risk choice). `#[cfg(test)]` below cross-checks each
//! `gather_*_into` against an independently-written expected-byte-placement
//! computation (pure host code, no GPU dependency).

use laiath_kernels::gpu::{DeviceArena, GatherPlane, GpuDevice, HostBuffer};

use super::expert_host_pool::ExpertSource;
use super::expert_prefill_pool::PrefillLayerSoa;
use super::expert_table::{plan_prefill_sources, GatherSrc};
use super::weights::{MoeWeights, Q4kSoaExperts, Q5kSoaExperts, Q6kSoaExperts, Q8SoaExperts};

const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const Q6_K: u32 = 14;
const Q8_0: u32 = 8;

/// dGPU device-gather prefill: staged expert H2D of the next layer may be in flight on the copy queue
/// during a layer (every blocking memcpy of the main queue then waits for it).
pub fn staged_h2d_in_flight() -> bool {
    use super::expert_ssd_store::{device_gather_enabled, dgpu_tiers_active, prefill_from_tiers_enabled};
    dgpu_tiers_active() && prefill_from_tiers_enabled() && device_gather_enabled()
}

/// `LAIATH_PREFILL_POOL_PROFILE` (diagnostic): per-stage host timers of the dGPU prefill
/// layer preparation, one `[prefill-prof]` line per layer and stage.
pub fn prefill_profile_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| laiath_diag::diag_env!("LAIATH_PREFILL_POOL_PROFILE").is_ok())
}

/// `LAIATH_SMOE_PREFILL_ARENA=1` turns the reusable-arena pipelined prefill
/// path on (implied by `--ssd-moe-enable`/`LAIATH_MOE_SSD_ENABLE=1` as of the
/// flag consolidation); `=0` (or SMOE offload itself off) keeps the per-layer
/// fresh-arena + per-plane-sync-copy behavior byte-identical to before this
/// path existed.
pub fn prefill_arena_enabled() -> bool {
    super::expert_ssd_store::resolved_offload().prefill_arena
}

/// `LAIATH_SMOE_PREFILL_ZERO_COPY=1` (UMA iGPU, legacy `prepare()` path only): each slot's
/// arena is CPU-writable shared USM and the host gather writes straight into it, so the
/// slot needs no pinned staging buffer and no bulk H2D copy. Halves the pipeline's
/// per-request footprint (2 x layer bytes instead of 4 x).
pub fn prefill_zero_copy_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("LAIATH_SMOE_PREFILL_ZERO_COPY").as_deref() == Ok("1"))
}

/// Conservative (never-under-allocates) upper bound on the combined
/// gate+up+down SOA byte footprint for one layer, computed once from the
/// model's fixed dimensions (`n_experts`/`intermediate`/`hidden`) — no
/// per-file header scan. Uses the Q8_0 bytes-per-element ratio (34 bytes /
/// 32 elements = 1.0625) as the worst case across all four supported
/// routed-expert dtypes (Q4_K 144/256=0.5625, Q5_K 176/256=0.6875, Q6_K
/// 210/256=0.8203, Q8_0 34/32=1.0625), applied uniformly to gate/up/down.
///
/// Superseded as the DEFAULT sizing path by `exact_capacity_bytes_for_layers`
/// (which uses each resident layer's ACTUAL dtype instead of the Q8_0 worst
/// case) — kept as the fallback for the degenerate case where no layer is
/// resident yet (so no real dtype sample exists). See that function's doc
/// comment for the exact-vs-conservative rationale.
pub fn conservative_capacity_bytes(n_experts: usize, intermediate: usize, hidden: usize) -> usize {
    let worst_case_bytes = |rows: usize, cols: usize| -> usize {
        let elems = n_experts * rows * cols;
        // ceil(elems * 34 / 32)
        (elems * 34 + 31) / 32
    };
    let gate_up = worst_case_bytes(intermediate, hidden) * 2;
    let down = worst_case_bytes(hidden, intermediate);
    // Slack for the arena's alloc-alignment headroom (mirrors the existing
    // per-tensor "+256"/"+128" constants in weights.rs's `from_prefetched_soa`
    // family, scaled up slightly since this is now a single combined arena).
    gate_up + down + 4096
}

/// Exact (not worst-case) byte footprint for ONE layer's combined
/// gate+up+down SOA planes, given that layer's ACTUAL routed-expert dtypes.
/// Used by `weights.rs`'s pipeline accessor to take the max over every
/// resident layer's real dtype instead of `conservative_capacity_bytes`'s
/// closed-form Q8_0-ratio bound — exact and zero-dependency (no file/header
/// scan; `gate_exp_dtype`/`up_exp_dtype`/`down_exp_dtype` are already-loaded
/// metadata fields), and typically substantially tighter since pruned-v2
/// layers are NOT all worst-case Q8_0 on every tensor.
pub fn exact_layer_capacity_bytes(
    gate_dtype: u32,
    up_dtype: u32,
    down_dtype: u32,
    n_experts: usize,
    intermediate: usize,
    hidden: usize,
) -> Result<usize, anyhow::Error> {
    let gate = dtype_total_bytes(gate_dtype, n_experts, intermediate, hidden, "gate_exps")?;
    let up = dtype_total_bytes(up_dtype, n_experts, intermediate, hidden, "up_exps")?;
    // Down: shape is [n_experts, hidden, intermediate] (reversed vs gate/up).
    let down = dtype_total_bytes(down_dtype, n_experts, hidden, intermediate, "down_exps")?;
    Ok(gate + up + down)
}

fn dtype_total_bytes(
    dtype: u32,
    n_experts: usize,
    nrows: usize,
    ncols: usize,
    field_name: &str,
) -> Result<usize, anyhow::Error> {
    let blocks_per_row_qk_k = ncols / 256;
    let blocks_per_expert_qk_k = nrows * blocks_per_row_qk_k;
    let blocks_per_row_qk8 = ncols / 32;
    let blocks_per_expert_qk8 = nrows * blocks_per_row_qk8;
    match dtype {
        Q4_K => Ok(n_experts * blocks_per_expert_qk_k * (2 + 2 + 12 + 128)),
        Q5_K => Ok(n_experts * blocks_per_expert_qk_k * (2 + 2 + 12 + 32 + 128)),
        Q6_K => Ok(n_experts * blocks_per_expert_qk_k * (128 + 64 + 16 + 2)),
        Q8_0 => Ok(n_experts * blocks_per_expert_qk8 * (2 + 32)),
        other => Err(anyhow::anyhow!(
            "prefill-arena: unsupported {field_name} dtype {other} (no SOA-only kernel path)"
        )),
    }
}

/// One double-buffer slot: a reusable pinned host staging buffer + reusable
/// device arena, reset (not reallocated) every `prepare()` call via
/// `DeviceArena::rewind()`.
struct Slot {
    pinned: HostBuffer,
    arena: DeviceArena,
    /// `true` from the moment this slot's H2D copy is issued until a
    /// `GpuDevice::sync()` has PROVEN every compute kernel enqueued so far
    /// (including whichever layer reads this slot) has retired. See
    /// `prepare()`'s slot-reuse fence for how this is used/cleared —
    /// this is the mechanism that closes the reuse-hazard the module doc
    /// used to flag as an unmitigated risk.
    pending: bool,
    /// Device-gather state of this slot used as ring `r` (plan 10-10 §3.3); idle on the
    /// legacy `prepare()` path.
    ring: Ring,
}

/// SSD-read blocks retained for host-tier insertion, per layer (same bound as the legacy
/// assembly, `expert_prefill_pool::SSD_RETAIN_MAX`).
const SSD_RETAIN_MAX: usize = 128;

/// Pins + SSD-read blocks a ring still owes the host pool (RT-05): handed back by
/// `take_ring` so the caller can `release_prefill_pins(layer, ring, ssd_read)`.
/// Pointers are kept as addresses (the pipeline lives in a `Mutex` inside `ModelWeights`).
#[derive(Debug)]
pub struct RingHold {
    pub layer: usize,
    ssd_read: Vec<(usize, usize)>,
}

impl RingHold {
    /// `(expert_idx, block ptr)` of the retained SSD reads, for `release_prefill_pins`.
    pub fn ssd_read(&self) -> Vec<(usize, *const u8)> {
        self.ssd_read.iter().map(|&(e, a)| (e, a as *const u8)).collect()
    }
}

/// Per-ring gather state. `event` is the runtime handle of the ring's last gather kernel
/// (0 = none in flight): the ring's staging, `src_tab`, SSD-read block and the pins of the
/// sources it reads stay owned until `event` is waited.
#[derive(Default)]
struct Ring {
    event: u64,
    hold: Option<RingHold>,
    /// Pinned host `n_experts x 8 B` source-pointer table read by the gather kernel.
    src_tab: Option<HostBuffer>,
    staging: Option<DevStaging>,
    /// `stage_from_tiers` ran for this ring (staged H2D possibly in flight), `gather_staged`
    /// not yet: `take_ring` waits the copy queue before handing the pins back.
    staged: Option<StagedGather>,
}

/// Stage-phase result carried to the gather phase of the same ring.
struct StagedGather {
    layer: usize,
    descs: Vec<GatherPlane>,
    total_bytes: usize,
    planes: usize,
    n_vram: usize,
    n_staged: usize,
    n_zc: usize,
    n_ssd: usize,
    h2d_bytes: u64,
    /// For `LAIATH_MOE_TIERS_VERIFY` only.
    sources: Vec<ExpertSource>,
    slot_bytes: usize,
    host_us: u64,
    n_host: usize,
    inserted: usize,
}

/// Device-only per-ring staging (`slots x stride`). Freed only after the ring's gather
/// event was waited (`PrefillSoaPipeline::drop`): never an address-keyed cache, never freed
/// under an in-flight kernel.
struct DevStaging {
    ptr: usize,
    bytes: usize,
    stride: usize,
    slots: usize,
}

impl Drop for DevStaging {
    fn drop(&mut self) {
        laiath_kernels::gpu::raw_free_tracked(self.ptr as *mut u8, self.bytes);
    }
}

/// What one `prepare_from_tiers` did (log line `[moe_tiers] prefill_gather`, plan §3.7).
#[derive(Debug, Clone, Copy)]
pub struct GatherReport {
    pub ring: usize,
    pub vram: usize,
    pub staged: usize,
    pub zerocopy: usize,
    pub ssd: usize,
    pub h2d_bytes: u64,
    pub gather_bytes: u64,
    pub planes_bytes: u64,
    pub host_us: u64,
    /// Host-tier sources of the layer / SSD reads inserted into the host tier when the ring's
    /// previous pins were released (set by the caller via `note_staged_inserted`).
    pub host: usize,
    pub inserted: usize,
    /// Device arena base / bytes of the gathered image (test introspection).
    pub arena_base: usize,
    pub total_bytes: usize,
}

/// Double-buffered reusable pinned-buffer + device-arena pipeline for
/// prefill's per-layer routed-expert SOA upload. See module doc for the
/// full Lever A/B rationale (and the accepted 2-slot-reuse risk).
pub struct PrefillSoaPipeline {
    slots: [Slot; 2],
    next_slot: usize,
    /// Staging device-alloc failure already logged: later layers gather zero-copy only.
    staging_failed: bool,
    /// Test hook: fail the gather submit of this ring with rc -1 (RT-05 error path).
    #[cfg(test)]
    inject_gather_err: Option<usize>,
    /// Test hook: staging slots per ring instead of `LAIATH_MOE_PREFILL_STAGING_SLOTS`.
    #[cfg(test)]
    stg_override: Option<usize>,
    /// Test observable: error exits of `prepare_from_tiers` that drained in-flight staged H2D.
    #[cfg(test)]
    err_copy_drains: usize,
}

impl PrefillSoaPipeline {
    /// `capacity_bytes` must be an upper bound on any single layer's
    /// combined gate+up+down SOA byte footprint — see
    /// `exact_layer_capacity_bytes` (preferred) / `conservative_capacity_bytes`
    /// (fallback). No grow-on-overflow: `prepare()` returns an error rather
    /// than silently reallocating if a layer exceeds this bound.
    pub fn new(gpu: &GpuDevice, capacity_bytes: usize) -> Result<Self, anyhow::Error> {
        Self::new_with_ssd_slack(gpu, capacity_bytes, 0)
    }

    /// `new` plus `ssd_slack` extra pinned bytes per slot: the device-gather path reads SSD
    /// misses (one sector-aligned block each) into the slot's otherwise unused pinned buffer.
    pub fn new_with_ssd_slack(gpu: &GpuDevice, capacity_bytes: usize, ssd_slack: usize) -> Result<Self, anyhow::Error> {
        // Zero-copy only where the gather source is host memory and the device reads system
        // RAM (UMA); the device-gather path (`ssd_slack > 0`) needs the pinned buffer.
        let zero_copy = ssd_slack == 0
            && prefill_zero_copy_enabled()
            && gpu.platform_kind() != laiath_kernels::gpu::PlatformKind::DiscreteVRAM;
        let make_slot = |gpu: &GpuDevice| -> Result<Slot, anyhow::Error> {
            Ok(Slot {
                pinned: HostBuffer::new(if zero_copy { 4096 } else { capacity_bytes + ssd_slack })?,
                arena: if zero_copy {
                    DeviceArena::new_shared(capacity_bytes)?
                } else {
                    DeviceArena::new(gpu, capacity_bytes)?
                },
                pending: false,
                ring: Ring::default(),
            })
        };
        Ok(Self {
            slots: [make_slot(gpu)?, make_slot(gpu)?],
            next_slot: 0,
            staging_failed: false,
            #[cfg(test)]
            inject_gather_err: None,
            #[cfg(test)]
            stg_override: None,
            #[cfg(test)]
            err_copy_drains: 0,
        })
    }

    /// Ring (= arena slot) the next `prepare` / `prepare_from_tiers` will use.
    pub fn peek_ring(&self) -> usize {
        self.next_slot
    }

    /// Plan §3.3 step 1 / step 5 / step 6: wait the ring's in-flight gather event (if any),
    /// release it, and hand back the pins + SSD-read blocks the ring still owes the host pool
    /// (`None` if it holds nothing). After this the ring's staging, `src_tab`, SSD block and
    /// pinned sources may be reused / unpinned. Never `gpu.sync()`.
    pub fn take_ring(&mut self, ring: usize) -> Option<RingHold> {
        let r = &mut self.slots[ring].ring;
        if let Some(st) = r.staged.take() {
            // staged but never gathered (error / abort exit, or a lookahead the loop did not
            // consume): its H2D copies may still read the pinned sources.
            if st.n_staged > 0 {
                let _ = laiath_kernels::gpu::raw_copy_queue_wait();
            }
        }
        if r.event != 0 {
            let rc = laiath_kernels::gpu::raw_gpu_event_wait_release(r.event);
            if rc != 0 {
                eprintln!("[moe_tiers] WARN gather event wait failed ring={ring} rc={rc}");
            }
            r.event = 0;
        }
        r.hold.take()
    }

    /// `take_ring` for both rings (end of prefill / pipeline release).
    pub fn take_all_rings(&mut self) -> Vec<(usize, RingHold)> {
        (0..self.slots.len())
            .filter_map(|r| self.take_ring(r).map(|h| (r, h)))
            .collect()
    }

    #[cfg(test)]
    pub fn inject_gather_error(&mut self, ring: Option<usize>) {
        self.inject_gather_err = ring;
    }

    #[cfg(test)]
    pub fn err_copy_drains_for_test(&self) -> usize {
        self.err_copy_drains
    }

    /// FIX-A (plan §9): an `Err` exit of `prepare_from_tiers` after staged H2D copies were
    /// submitted must wait the (legacy) copy queue: otherwise an in-flight copy into this
    /// ring's staging races the next staging write / a staging realloc free, and reads a
    /// pinned host slot whose pin the caller releases right after the error.
    fn drain_staged_copies_on_err(&mut self) {
        let _ = laiath_kernels::gpu::raw_copy_queue_wait();
        #[cfg(test)]
        {
            self.err_copy_drains += 1;
        }
    }

    #[cfg(test)]
    pub fn set_staging_slots_for_test(&mut self, n: Option<usize>) {
        self.stg_override = n;
    }

    fn staging_slots(&self) -> usize {
        #[cfg(test)]
        if let Some(n) = self.stg_override {
            return n;
        }
        super::expert_ssd_store::prefill_staging_slots()
    }

    /// Gather layer `layer`'s routed-expert SOA planes from `pf` DIRECTLY
    /// into the next slot's pinned buffer (no intermediate `Vec<u8>`), issue
    /// ONE bulk `raw_memcpy_h2d_copy_queue` H2D copy into that slot's
    /// (rewound) arena, and attach the resulting non-owning `*SoaExperts`
    /// views onto `moe`'s routed-expert fields — mirroring
    /// `weights::convert_routed_soa_from_prefetched`'s field-selection logic
    /// and dtype coverage exactly (same "unsupported dtype" error arms, and
    /// the SAME ordering: the dtype match happens before any gather work is
    /// done, so an unsupported dtype fails fast without transposing bytes
    /// that will just be discarded).
    ///
    /// # Slot-reuse safety fence
    ///
    /// Before touching the target slot, if it is still `pending` (its
    /// PREVIOUS occupant's H2D copy was issued but no `GpuDevice::sync()`
    /// has since PROVEN that occupant's consuming compute kernels have
    /// retired), this calls `gpu.sync()` — a full queue drain — and clears
    /// `pending` on BOTH slots (a drain proves every kernel enqueued so far
    /// across the whole device has finished, not just this one slot's
    /// reader). Only then does it rewind/overwrite the slot. This closes the
    /// data race a naive "always skip the sync" 2-slot round-robin would
    /// have (copy-queue write racing a still-in-flight compute-queue read of
    /// the same device memory — see git history for the prior, now-fixed,
    /// "Known accepted risk" writeup).
    ///
    /// This still delivers genuine overlap for roughly every OTHER layer
    /// transition in steady state (N/N+1 overlaps for free — the slot being
    /// written was proven idle by an earlier sync or was never used; N+1/N+2
    /// pays the drain) rather than every transition, because a full-queue
    /// drain is the only "wait for prior compute" primitive the current FFI
    /// exposes (no way to wait on a single prior kernel selectively) — see
    /// the task report for the exact call-by-call trace. The `pending` flag
    /// is tracked per-slot (not "every Nth call"), so this is correct
    /// regardless of how many layers between two `prepare()` calls took a
    /// non-pipelined fallback path and never touched a slot at all.
    ///
    /// The H2D copy itself remains async (copy queue) and is not waited on
    /// directly — `depend_on_copies()` is what makes the NEXT compute-queue
    /// submission wait on it, non-blockingly.
    pub fn prepare(
        &mut self,
        layer: usize,
        moe: &mut MoeWeights,
        gpu: &GpuDevice,
        n_experts: usize,
        intermediate: usize,
        hidden: usize,
        is_gemma_fused_q4k: bool,
        pf: &PrefillLayerSoa,
    ) -> Result<(), anyhow::Error> {
        let idx = self.next_slot;
        self.next_slot = (self.next_slot + 1) % self.slots.len();
        let prof = prefill_profile_enabled();
        let t_sync = std::time::Instant::now();
        let synced = self.slots[idx].pending;
        if self.slots[idx].pending {
            // The slot we're about to overwrite might still be read by an
            // earlier layer's not-yet-retired compute kernels. A full drain
            // is the only "wait for prior compute" primitive available (see
            // the doc comment above) — proves EVERY slot's reader has
            // retired, so clear `pending` on both, not just `idx`.
            gpu.sync();
            self.note_device_idle();
        }
        let sync_us = t_sync.elapsed().as_micros();
        let t_gather = std::time::Instant::now();
        let slot = &mut self.slots[idx];
        slot.arena.rewind();

        // --- Dtype validation BEFORE any gather work (matches
        // `convert_routed_soa_from_prefetched`'s ordering — fail fast on an
        // unsupported dtype instead of wastefully transposing ~100+MB first). ---
        if !is_gemma_fused_q4k {
            require_gate_up_dtype(moe.gate_exp_dtype, "gate_exps")?;
            require_gate_up_dtype(moe.up_exp_dtype, "up_exps")?;
        }
        require_down_dtype(moe.down_exp_dtype)?;

        // --- Host-side gather, written DIRECTLY into the pinned buffer at
        // sequential offsets (no intermediate Vec<u8>, no extra host-to-host
        // copy of the full ~350MB layer). The write callback + `capacity`
        // (rather than passing `&HostBuffer` directly) let the transpose
        // math be unit-tested against a plain `Vec<u8>` with zero GPU
        // dependency — see the `#[cfg(test)]` module below.
        // Zero-copy slot (`prefill_zero_copy_enabled`): the arena itself is host-writable
        // shared USM — gather into it at the same offsets the bump allocs below produce.
        let zero_copy = prefill_zero_copy_enabled() && slot.arena.is_shared();
        let capacity = if zero_copy { slot.arena.capacity() } else { slot.pinned.size() };
        let pinned = &slot.pinned;
        let arena_base = slot.arena.base_ptr();
        let mut write = |off: usize, data: &[u8]| unsafe {
            if zero_copy {
                debug_assert!(off + data.len() <= capacity);
                std::ptr::copy_nonoverlapping(data.as_ptr(), arena_base.add(off), data.len());
            } else {
                pinned.write(off, data)
            }
        };

        let mut offset = 0usize;
        let mut plane_sizes: Vec<PlaneSizes> = Vec::with_capacity(3);

        if is_gemma_fused_q4k {
            let fused_nrows = 2 * intermediate;
            let sizes = gather_q4k_into(&mut write, capacity, offset, &pf.gate, n_experts, fused_nrows, hidden)?;
            offset += sizes.total();
            plane_sizes.push(sizes);
        } else {
            let gate_sizes = gather_by_dtype_into(moe.gate_exp_dtype, &mut write, capacity, offset, &pf.gate, n_experts, intermediate, hidden)?;
            offset += gate_sizes.total();
            plane_sizes.push(gate_sizes);
            let up_sizes = gather_by_dtype_into(moe.up_exp_dtype, &mut write, capacity, offset, &pf.up, n_experts, intermediate, hidden)?;
            offset += up_sizes.total();
            plane_sizes.push(up_sizes);
        }
        // Down: shape is [n_experts, hidden, intermediate] (reversed vs
        // gate/up) — matches `convert_routed_soa_from_prefetched`.
        let down_sizes = gather_by_dtype_into(moe.down_exp_dtype, &mut write, capacity, offset, &pf.down, n_experts, hidden, intermediate)?;
        offset += down_sizes.total();
        plane_sizes.push(down_sizes);
        let _ = write;
        let gather_us = t_gather.elapsed().as_micros();

        let total_bytes = offset;
        if total_bytes > capacity {
            return Err(anyhow::anyhow!(
                "prefill-arena: layer {layer} needs {total_bytes} bytes, exceeds pipeline \
                 capacity {capacity} (see exact_layer_capacity_bytes/conservative_capacity_bytes) — \
                 no grow-on-overflow"
            ));
        }

        // --- Device-side: allocate all plane views up front (pure bump
        // allocator, no device I/O), in the SAME order the pinned buffer
        // was written, then attach them onto `moe`. ---
        let mut base_ptr: Option<*mut u8> = None;
        let mut sizes_iter = plane_sizes.into_iter();

        if is_gemma_fused_q4k {
            let fused_nrows = 2 * intermediate;
            let sizes = sizes_iter.next().expect("fused gate plane sizes missing");
            let v = alloc_q4k_view(&mut slot.arena, n_experts, fused_nrows, hidden, &sizes)?;
            base_ptr.get_or_insert(v.d.as_mut_ptr());
            moe.gate_up_exps_q4k_soa = Some(v);
        } else {
            let gate_sizes = sizes_iter.next().expect("gate plane sizes missing");
            attach_gate_up(&mut slot.arena, n_experts, intermediate, hidden, &gate_sizes, &mut base_ptr, GateOrUp::Gate, moe)?;
            let up_sizes = sizes_iter.next().expect("up plane sizes missing");
            attach_gate_up(&mut slot.arena, n_experts, intermediate, hidden, &up_sizes, &mut base_ptr, GateOrUp::Up, moe)?;
        }
        let down_sizes = sizes_iter.next().expect("down plane sizes missing");
        attach_down(&mut slot.arena, n_experts, hidden, intermediate, &down_sizes, &mut base_ptr, moe)?;

        // The sum of every plane alloc above must exactly equal the bytes we
        // wrote into the pinned buffer — otherwise the bulk copy below would
        // either under- or over-cover the arena, silently corrupting the
        // upload. Machine-check the "sequence of allocs mirrors the pinned
        // write layout" invariant the module doc's byte-layout note asserts.
        debug_assert_eq!(
            slot.arena.used(),
            total_bytes,
            "prefill-arena: arena.used() ({}) != total_bytes gathered ({}) for layer {layer} — \
             plane alloc order/sizes drifted from the pinned-buffer write order",
            slot.arena.used(),
            total_bytes,
        );

        // --- ONE bulk async H2D copy covering everything allocated above. ---
        let base_ptr = base_ptr
            .ok_or_else(|| anyhow::anyhow!("prefill-arena: layer {layer} produced no SOA planes"))?;
        let t_h2d = std::time::Instant::now();
        if zero_copy {
            // Planes were written in place; same thread + in-order queue, so the host writes
            // happen-before the consuming kernel's submission (HostSoaPool precedent).
            debug_assert_eq!(base_ptr, slot.arena.base_ptr());
        } else {
            let rc = laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(base_ptr, slot.pinned.as_ptr(), total_bytes);
            if rc != 0 {
                return Err(anyhow::anyhow!("prefill-arena: bulk H2D copy failed (rc={rc}) for layer {layer}"));
            }
            laiath_kernels::gpu::depend_on_copies();
        }
        if prof {
            eprintln!(
                "[prefill-prof] stage=prepare layer={layer} slot={idx} fence_sync={} sync_us={sync_us} host_gather_us={gather_us} \
                 h2d_submit_us={} bytes={total_bytes}",
                synced as u8, t_h2d.elapsed().as_micros()
            );
        }

        // This slot's data will be read by a compute kernel that has not
        // yet been proven to retire (the caller enqueues that kernel AFTER
        // this call returns) — mark it so the NEXT `prepare()` call that
        // wants this same slot knows to drain first. See the slot-reuse
        // safety fence doc comment above.
        slot.pending = true;

        Ok(())
    }

    /// dGPU device gather (plan 10-10 §3.3 steps 3-4/7): build layer `layer`'s plane-major
    /// arena ON DEVICE from `sources` (pinned by the caller under ring `peek_ring()`): VRAM
    /// experts are read in place, the first `LAIATH_MOE_PREFILL_STAGING_SLOTS` non-VRAM
    /// experts are staged by ONE whole-record H2D each (copy queue), the rest are read
    /// zero-copy from pinned host memory by the gather kernel; SSD misses are first read into
    /// the slot's pinned buffer. No D2H, no host image, no `gpu.sync()`: the arena overwrite
    /// is ordered after the previous occupant's readers by the in-order compute queue, and
    /// the ring's own staging / `src_tab` / SSD block are protected by the ring event
    /// (`take_ring`, which the caller runs before the ring's pins are re-snapshotted).
    ///
    /// = `stage_from_tiers` + `gather_staged`. On `Err` the ring may hold an event /
    /// `RingHold` / staged copies: the caller MUST `take_ring` and release the pins (RT-05).
    /// Attaches the same non-owning views as `prepare`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_from_tiers(
        &mut self,
        layer: usize,
        moe: &mut MoeWeights,
        n_experts: usize,
        intermediate: usize,
        hidden: usize,
        store_dir: &std::path::Path,
        sources: &[ExpertSource],
        slot_bytes: usize,
    ) -> Result<GatherReport, anyhow::Error> {
        self.stage_from_tiers(layer, moe, n_experts, intermediate, hidden, store_dir, sources, slot_bytes)?;
        self.gather_staged(layer, moe, n_experts, intermediate, hidden, store_dir)
    }

    /// Record the SSD-read insertions of the release that preceded the pending stage (log only).
    pub fn note_staged_inserted(&mut self, n: usize) {
        if let Some(st) = self.slots[self.next_slot].ring.staged.as_mut() {
            st.inserted = n;
        }
    }

    /// Layer whose sources are staged (H2D submitted, gather not yet launched) on the ring
    /// the next `gather_staged` / `prepare_from_tiers` will use.
    pub fn staged_layer(&self) -> Option<usize> {
        self.slots[self.next_slot].ring.staged.as_ref().map(|s| s.layer)
    }

    /// Stage phase of the device gather (plan §3.3 step 3, everything that does not touch the
    /// arena): classify `sources`, read SSD misses into the ring's pinned buffer, write the
    /// ring's `src_tab` and SUBMIT the staged whole-record H2D copies (copy queue). Does not
    /// advance the ring. prefill.rs issues it one layer ahead of `gather_staged`, so the
    /// copies overlap a whole layer of compute: the gather kernel that waits on them (its
    /// `depend_on_copies` barrier sits on the in-order compute queue) is enqueued a layer
    /// later instead of right in front of the next layer's attention.
    /// Precondition: the ring was `take_ring`-ed (its previous gather retired).
    #[allow(clippy::too_many_arguments)]
    pub fn stage_from_tiers(
        &mut self,
        layer: usize,
        moe: &MoeWeights,
        n_experts: usize,
        intermediate: usize,
        hidden: usize,
        store_dir: &std::path::Path,
        sources: &[ExpertSource],
        slot_bytes: usize,
    ) -> Result<(), anyhow::Error> {
        let t0 = std::time::Instant::now();
        let want_stg = self.staging_slots();
        anyhow::ensure!(sources.len() == n_experts, "gather: {} sources for {n_experts} experts", sources.len());
        let ring = self.next_slot;
        anyhow::ensure!(
            self.slots[ring].ring.event == 0 && self.slots[ring].ring.hold.is_none() && self.slots[ring].ring.staged.is_none(),
            "gather: ring {ring} not released before reuse (take_ring)"
        );
        require_gate_up_dtype(moe.gate_exp_dtype, "gate_exps")?;
        require_gate_up_dtype(moe.up_exp_dtype, "up_exps")?;
        require_down_dtype(moe.down_exp_dtype)?;

        let (mut f, hdr) = super::expert_ssd_store::open_combined(store_dir, layer)?;
        anyhow::ensure!(
            hdr.n_experts as usize == n_experts,
            "gather: layer {layer} store has {} experts, expected {n_experts}", hdr.n_experts
        );
        let (gl, ul, dl) = (hdr.gate_record_len as usize, hdr.up_record_len as usize, hdr.down_record_len as usize);
        let planes = gl + ul + dl;
        let padded = hdr.padded_block_len as usize;
        anyhow::ensure!(planes <= padded && planes <= slot_bytes, "gather: layer {layer} planes {planes} > padded {padded} / slot {slot_bytes}");

        // ONE descriptor list per layer (<= 13 planes): gate | up | down images are
        // consecutive, the records are `[gate|up|down]`.
        let (gd, ud, dd) = (moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype);
        let gate_lens = plane_lens_per_expert(gd, intermediate, hidden)?;
        let up_lens = plane_lens_per_expert(ud, intermediate, hidden)?;
        let down_lens = plane_lens_per_expert(dd, hidden, intermediate)?;
        for (name, lens, want) in [("gate", &gate_lens, gl), ("up", &up_lens, ul), ("down", &down_lens, dl)] {
            let got: usize = lens.iter().sum();
            anyhow::ensure!(got == want, "gather: layer {layer} {name} record {got} B per dims != store {want} B");
        }
        let (gate_total, up_total) = (n_experts * gl, n_experts * ul);
        let total_bytes = gate_total + up_total + n_experts * dl;
        let mut descs = plane_descs(gd, n_experts, intermediate, hidden, 0, 0)?;
        descs.extend(plane_descs(ud, n_experts, intermediate, hidden, gl, gate_total)?);
        descs.extend(plane_descs(dd, n_experts, hidden, intermediate, gl + ul, gate_total + up_total)?);

        let slot = &mut self.slots[ring];
        // From here the caller's pins are owed back: record them on the ring.
        slot.ring.hold = Some(RingHold { layer, ssd_read: Vec::new() });

        // --- classify (plan §3.3 step 3) ---
        let stride = (planes + 63) / 64 * 64;
        if want_stg > 0 && slot.ring.staging.as_ref().map_or(true, |s| s.stride < stride || s.slots < want_stg) && !self.staging_failed {
            // (re)allocate only while no kernel reads the old one (ring event == 0 here).
            slot.ring.staging = None;
            let bytes = want_stg * stride;
            let p = laiath_kernels::gpu::raw_malloc_device_only(bytes);
            if p.is_null() {
                self.staging_failed = true;
                eprintln!("[moe_tiers] WARN prefill staging alloc {bytes} B failed: gather runs zero-copy only");
            } else {
                slot.ring.staging = Some(DevStaging { ptr: p as usize, bytes, stride, slots: want_stg });
            }
        }
        let stg = slot.ring.staging.as_ref().map_or(0, |s| s.slots.min(want_stg));
        let is_vram: Vec<bool> = sources.iter().map(|s| matches!(s, ExpertSource::Vram(_))).collect();
        let plan = plan_prefill_sources(&is_vram, stg);

        // --- SSD misses -> this slot's pinned buffer (sector-aligned blocks) ---
        let n_ssd = sources.iter().filter(|s| matches!(s, ExpertSource::Ssd)).count();
        let ssd_stride = (padded.max(slot_bytes) + 4095) / 4096 * 4096;
        let pbase = slot.pinned.as_mut_ptr();
        let ssd_off = (4096 - pbase as usize % 4096) % 4096;
        anyhow::ensure!(
            ssd_off + n_ssd * ssd_stride <= slot.pinned.size(),
            "gather: {n_ssd} SSD misses x {ssd_stride} B exceed the pinned buffer ({} B); raise the pipeline ssd slack",
            slot.pinned.size()
        );
        let mut host_src: Vec<usize> = vec![0; n_experts];
        let mut ssd_read: Vec<(usize, usize)> = Vec::new();
        let mut j = 0usize;
        for (e, s) in sources.iter().enumerate() {
            match s {
                ExpertSource::Ssd => {
                    let off = ssd_off + j * ssd_stride;
                    // SAFETY: bounds checked above; the block is exclusively this ring's.
                    let dst = unsafe { std::slice::from_raw_parts_mut(pbase.add(off), ssd_stride) };
                    super::expert_ssd_store::read_expert_combined_into(&mut f, &hdr, e, 0..padded, dst)?;
                    host_src[e] = pbase as usize + off;
                    if j < SSD_RETAIN_MAX {
                        ssd_read.push((e, pbase as usize + off));
                    }
                    j += 1;
                }
                ExpertSource::Host(p) => host_src[e] = *p as usize,
                ExpertSource::Vram(_) => {}
            }
        }
        if let Some(h) = slot.ring.hold.as_mut() {
            h.ssd_read = ssd_read;
        }

        // --- src_tab + staged whole-record H2D (copy queue) ---
        let t_stage = std::time::Instant::now();
        if slot.ring.src_tab.as_ref().map_or(true, |t| t.size() < n_experts * 8) {
            slot.ring.src_tab = Some(HostBuffer::new(n_experts * 8)?);
        }
        let tab = slot.ring.src_tab.as_ref().unwrap().as_mut_ptr() as *mut usize;
        let (mut n_vram, mut n_staged, mut n_zc, mut h2d_bytes) = (0usize, 0usize, 0usize, 0u64);
        for (e, g) in plan.iter().enumerate() {
            let addr = match g {
                GatherSrc::Vram => {
                    n_vram += 1;
                    match &sources[e] {
                        ExpertSource::Vram(p) => *p as usize,
                        _ => unreachable!("plan VRAM for a non-VRAM source"),
                    }
                }
                GatherSrc::Staged(k) => {
                    let st = slot.ring.staging.as_ref().expect("staged slot without staging");
                    let dst = st.ptr + k * st.stride;
                    let rc = laiath_kernels::gpu::raw_memcpy_h2d_copy_queue(dst as *mut u8, host_src[e] as *const u8, planes);
                    if rc != 0 {
                        // earlier staged copies (and possibly part of this one) may be in flight
                        self.drain_staged_copies_on_err();
                        return Err(anyhow::anyhow!("gather: staged H2D failed (rc={rc}) layer {layer} expert {e}"));
                    }
                    n_staged += 1;
                    h2d_bytes += planes as u64;
                    dst
                }
                GatherSrc::ZeroCopy => {
                    n_zc += 1;
                    host_src[e]
                }
            };
            // SAFETY: tab holds >= n_experts usize entries (pinned host buffer).
            unsafe { *tab.add(e) = addr };
        }
        if prefill_profile_enabled() {
            eprintln!(
                "[prefill-prof] stage=stage layer={layer} ring={ring} pre_us={} ssd={n_ssd} stage_submit_us={} staged={n_staged} zerocopy={n_zc}",
                (t_stage - t0).as_micros(),
                t_stage.elapsed().as_micros()
            );
        }
        self.slots[ring].ring.staged = Some(StagedGather {
            layer,
            descs,
            total_bytes,
            planes,
            n_vram,
            n_staged,
            n_zc,
            n_ssd,
            h2d_bytes,
            sources: sources.to_vec(),
            slot_bytes,
            host_us: t0.elapsed().as_micros() as u64,
            n_host: sources.iter().filter(|s| matches!(s, ExpertSource::Host(_))).count(),
            inserted: 0,
        });
        Ok(())
    }

    /// Gather phase (plan §3.3 step 4): attach the arena views of the ring staged for `layer`
    /// by `stage_from_tiers`, make the compute queue wait the staged copies and launch the
    /// gather kernel (compute queue); keeps its event on the ring and advances the ring.
    pub fn gather_staged(
        &mut self,
        layer: usize,
        moe: &mut MoeWeights,
        n_experts: usize,
        intermediate: usize,
        hidden: usize,
        store_dir: &std::path::Path,
    ) -> Result<GatherReport, anyhow::Error> {
        let t0 = std::time::Instant::now();
        let ring = self.next_slot;
        let st = match self.slots[ring].ring.staged.take() {
            Some(st) if st.layer == layer => st,
            other => {
                let got = other.as_ref().map(|s| s.layer);
                // keep it for take_ring (which waits its copies)
                self.slots[ring].ring.staged = other;
                return Err(anyhow::anyhow!("gather: ring {ring} staged for layer {got:?}, not {layer}"));
            }
        };
        self.next_slot = (self.next_slot + 1) % self.slots.len();
        let (gd, ud, dd) = (moe.gate_exp_dtype, moe.up_exp_dtype, moe.down_exp_dtype);
        let gate_lens = plane_lens_per_expert(gd, intermediate, hidden)?;
        let up_lens = plane_lens_per_expert(ud, intermediate, hidden)?;
        let down_lens = plane_lens_per_expert(dd, hidden, intermediate)?;

        // --- views over the (rewound) arena, exactly as `prepare` attaches them ---
        let slot = &mut self.slots[ring];
        slot.arena.rewind();
        let mut base_ptr: Option<*mut u8> = None;
        let gate_sizes = plane_sizes_for(gd, n_experts, &gate_lens);
        attach_gate_up(&mut slot.arena, n_experts, intermediate, hidden, &gate_sizes, &mut base_ptr, GateOrUp::Gate, moe)?;
        let up_sizes = plane_sizes_for(ud, n_experts, &up_lens);
        attach_gate_up(&mut slot.arena, n_experts, intermediate, hidden, &up_sizes, &mut base_ptr, GateOrUp::Up, moe)?;
        let down_sizes = plane_sizes_for(dd, n_experts, &down_lens);
        attach_down(&mut slot.arena, n_experts, hidden, intermediate, &down_sizes, &mut base_ptr, moe)?;
        debug_assert_eq!(slot.arena.used(), st.total_bytes, "gather: arena layout drifted from plane_descs");
        let base = base_ptr.ok_or_else(|| anyhow::anyhow!("gather: layer {layer} produced no SOA planes"))?;
        let tab = slot
            .ring
            .src_tab
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("gather: ring {ring} has no src_tab"))?
            .as_mut_ptr() as *const *const u8;
        if st.n_staged > 0 {
            laiath_kernels::gpu::depend_on_copies();
        }

        // --- device gather (compute queue) ---
        #[cfg(test)]
        if self.inject_gather_err == Some(ring) {
            if st.n_staged > 0 {
                self.drain_staged_copies_on_err();
            }
            return Err(anyhow::anyhow!("gather: injected rc=-1 (ring {ring}, layer {layer})"));
        }
        match laiath_kernels::gpu::raw_moe_prefill_gather_soa(tab, n_experts, &st.descs, base) {
            Ok(ev) => self.slots[ring].ring.event = ev,
            Err(rc) => {
                if st.n_staged > 0 {
                    self.drain_staged_copies_on_err();
                }
                return Err(anyhow::anyhow!("gather: kernel submit failed (rc={rc}) layer {layer}"));
            }
        }
        // Readers (this layer's MoE kernels) are enqueued after we return: a later legacy
        // `prepare` of this slot must drain first.
        self.slots[ring].pending = true;

        if super::expert_host_pool::tiers_verify_enabled() && layer % 8 == 0 {
            self.verify_against_legacy(
                ring, layer, base, st.total_bytes, store_dir, &st.sources, st.slot_bytes, n_experts, intermediate,
                hidden, (gd, ud, dd),
            );
        }

        Ok(GatherReport {
            ring,
            vram: st.n_vram,
            staged: st.n_staged,
            zerocopy: st.n_zc,
            ssd: st.n_ssd,
            h2d_bytes: st.h2d_bytes,
            gather_bytes: (n_experts * st.planes) as u64,
            planes_bytes: st.planes as u64,
            host_us: st.host_us + t0.elapsed().as_micros() as u64,
            host: st.n_host,
            inserted: st.inserted,
            arena_base: base as usize,
            total_bytes: st.total_bytes,
        })
    }

    /// RT-29 (`LAIATH_MOE_TIERS_VERIFY=1`, every 8th layer): D2H the device arena and compare
    /// it with the legacy host-assembled image of the same sources (independent of the byte
    /// accounting above). Waits the ring's event first (verify-only cost).
    #[allow(clippy::too_many_arguments)]
    fn verify_against_legacy(
        &mut self, ring: usize, layer: usize, base: *mut u8, total_bytes: usize,
        store_dir: &std::path::Path, sources: &[ExpertSource], slot_bytes: usize,
        n_experts: usize, intermediate: usize, hidden: usize, dt: (u32, u32, u32),
    ) {
        let ev = std::mem::take(&mut self.slots[ring].ring.event);
        let _ = laiath_kernels::gpu::raw_gpu_event_wait_release(ev);
        let mismatch = (|| -> Result<bool, anyhow::Error> {
            let mut dev = vec![0u8; total_bytes];
            let rc = laiath_kernels::gpu::raw_memcpy_d2h(dev.as_mut_ptr(), base, total_bytes);
            anyhow::ensure!(rc == 0, "verify D2H rc={rc}");
            let asm = super::expert_prefill_pool::assemble_layer_from_tiers_gpu(
                store_dir, layer, n_experts, sources, slot_bytes,
            )?;
            let mut want = vec![0u8; total_bytes];
            let mut write = |off: usize, data: &[u8]| want[off..off + data.len()].copy_from_slice(data);
            let mut off = 0usize;
            off += gather_by_dtype_into(dt.0, &mut write, total_bytes, off, &asm.soa.gate, n_experts, intermediate, hidden)?.total();
            off += gather_by_dtype_into(dt.1, &mut write, total_bytes, off, &asm.soa.up, n_experts, intermediate, hidden)?.total();
            off += gather_by_dtype_into(dt.2, &mut write, total_bytes, off, &asm.soa.down, n_experts, hidden, intermediate)?.total();
            anyhow::ensure!(off == total_bytes, "verify image {off} != arena {total_bytes}");
            Ok(dev != want)
        })();
        let bad = match mismatch {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[moe_tiers] WARN gather_verify layer={layer} error: {e}");
                true
            }
        };
        eprintln!("[moe_tiers] gather_verify layers=1 mismatch={}", bad as u8);
    }

    /// Tell the pipeline the device is now fully idle — every kernel
    /// enqueued so far, including any not-yet-proven-retired reader of
    /// EITHER slot, has retired. Callers use this after they already did a
    /// `gpu.sync()` for an unrelated reason (e.g. the unconditional
    /// end-of-loop fence in `prefill_from_pos_qwen`) so the NEXT
    /// `prepare()` call can skip its own redundant per-slot drain — same
    /// `pending` clear `prepare()` already does after its own drain,
    /// factored out here so both call sites share one implementation.
    ///
    /// # Caller precondition (safety-critical)
    ///
    /// A drain only proves a slot's reader retired if that reader was
    /// already ENQUEUED when the drain ran. Callers MUST therefore only
    /// call this at a point where every slot filled by a preceding
    /// `prepare()` has since had its consuming layer's compute kernels
    /// submitted. Calling it right after a `gpu.sync()` that itself sits
    /// after a lookahead `prepare(N+1)` (whose reader is submitted only in
    /// the NEXT loop iteration) is UNSOUND: it clears `pending` on a slot
    /// whose reader has not run, so the `prepare(N+3)` that reuses that
    /// slot skips its fence and the copy queue can overwrite device memory
    /// layer N+1's kernels are still reading.
    pub fn note_device_idle(&mut self) {
        for s in self.slots.iter_mut() {
            s.pending = false;
        }
    }
}

impl Drop for PrefillSoaPipeline {
    /// Device frees (staging) must not race an in-flight gather: wait every ring's event and
    /// the copy queue first. Ring pins are NOT released here (no pool access): callers that
    /// drop a pipeline mid-prefill call `take_all_rings` first (weights.rs).
    fn drop(&mut self) {
        let mut any_staging = false;
        for s in self.slots.iter_mut() {
            if s.ring.event != 0 {
                let _ = laiath_kernels::gpu::raw_gpu_event_wait_release(s.ring.event);
                s.ring.event = 0;
            }
            any_staging |= s.ring.staging.is_some();
        }
        if any_staging {
            let _ = laiath_kernels::gpu::raw_copy_queue_wait();
        }
    }
}

/// gate/up dtype gate: only Q4_K and Q5_K have a gate/up SOA-only kernel
/// path, matching `weights::convert_routed_soa_from_prefetched`'s gate/up
/// match arms exactly. Checked BEFORE any gather work.
fn require_gate_up_dtype(dtype: u32, field_name: &str) -> Result<(), anyhow::Error> {
    match dtype {
        Q4_K | Q5_K => Ok(()),
        other => Err(anyhow::anyhow!(
            "prefill-arena: unsupported {field_name} dtype {other} (no SOA-only kernel path)"
        )),
    }
}

/// down dtype gate: Q4_K/Q5_K/Q6_K/Q8_0 all have a SOA-only kernel path for
/// routed down-experts, matching `convert_routed_soa_from_prefetched`'s down
/// match arm exactly (Q5_1 has no `from_prefetched_soa` equivalent, same gap
/// documented there). Checked BEFORE any gather work.
fn require_down_dtype(dtype: u32) -> Result<(), anyhow::Error> {
    match dtype {
        Q4_K | Q5_K | Q6_K | Q8_0 => Ok(()),
        other => Err(anyhow::anyhow!(
            "prefill-arena: unsupported down_exps dtype {other} (no SOA-only kernel path)"
        )),
    }
}

enum GateOrUp { Gate, Up }

fn attach_gate_up(
    arena: &mut DeviceArena,
    n_experts: usize,
    intermediate: usize,
    hidden: usize,
    sizes: &PlaneSizes,
    base_ptr: &mut Option<*mut u8>,
    which: GateOrUp,
    moe: &mut MoeWeights,
) -> Result<(), anyhow::Error> {
    match sizes {
        PlaneSizes::Q4K { .. } => {
            let v = alloc_q4k_view(arena, n_experts, intermediate, hidden, sizes)?;
            base_ptr.get_or_insert(v.d.as_mut_ptr());
            match which {
                GateOrUp::Gate => moe.gate_exps_q4k_soa = Some(v),
                GateOrUp::Up => moe.up_exps_q4k_soa = Some(v),
            }
        }
        PlaneSizes::Q5K { .. } => {
            let v = alloc_q5k_view(arena, n_experts, intermediate, hidden, sizes)?;
            base_ptr.get_or_insert(v.d.as_mut_ptr());
            match which {
                GateOrUp::Gate => moe.gate_exps_q5k_soa = Some(v),
                GateOrUp::Up => moe.up_exps_q5k_soa = Some(v),
            }
        }
        // `require_gate_up_dtype` already rejected Q6K/Q8 before gathering,
        // so this arm is unreachable in practice; kept as a defensive error
        // (not `unreachable!()`) since `attach_*` doesn't re-check the dtype.
        _ => return Err(anyhow::anyhow!("prefill-arena: internal error — gate/up plane sizes not Q4K/Q5K")),
    }
    Ok(())
}

fn attach_down(
    arena: &mut DeviceArena,
    n_experts: usize,
    hidden: usize,
    intermediate: usize,
    sizes: &PlaneSizes,
    base_ptr: &mut Option<*mut u8>,
    moe: &mut MoeWeights,
) -> Result<(), anyhow::Error> {
    match sizes {
        PlaneSizes::Q4K { .. } => {
            let v = alloc_q4k_view(arena, n_experts, hidden, intermediate, sizes)?;
            base_ptr.get_or_insert(v.d.as_mut_ptr());
            moe.down_exps_q4k_soa = Some(v);
        }
        PlaneSizes::Q5K { .. } => {
            let v = alloc_q5k_view(arena, n_experts, hidden, intermediate, sizes)?;
            base_ptr.get_or_insert(v.d.as_mut_ptr());
            moe.down_exps_q5k_soa = Some(v);
        }
        PlaneSizes::Q6K { .. } => {
            let v = alloc_q6k_view(arena, n_experts, hidden, intermediate, sizes)?;
            base_ptr.get_or_insert(v.ql.as_mut_ptr());
            moe.down_exps_q6k_soa = Some(v);
        }
        PlaneSizes::Q8 { .. } => {
            let v = alloc_q8_view(arena, n_experts, hidden, intermediate, sizes)?;
            base_ptr.get_or_insert(v.scales.as_mut_ptr());
            moe.down_exps_q8_0_soa = Some(v);
        }
    }
    Ok(())
}

/// Plane byte sizes for one gathered routed-expert tensor, tagged by dtype
/// so `prepare()` knows which `alloc_*_view` / `moe.*` field to route to.
/// Carries ONLY sizes (no bytes) — the bytes were already written directly
/// into the pinned buffer by `gather_*_into`.
enum PlaneSizes {
    Q4K { d: usize, dmin: usize, scales: usize, qs: usize },
    Q5K { d: usize, dmin: usize, scales: usize, qh: usize, qs: usize },
    Q6K { ql: usize, qh: usize, scales: usize, d: usize },
    Q8 { scales: usize, values: usize },
}

impl PlaneSizes {
    fn total(&self) -> usize {
        match self {
            PlaneSizes::Q4K { d, dmin, scales, qs } => d + dmin + scales + qs,
            PlaneSizes::Q5K { d, dmin, scales, qh, qs } => d + dmin + scales + qh + qs,
            PlaneSizes::Q6K { ql, qh, scales, d } => ql + qh + scales + d,
            PlaneSizes::Q8 { scales, values } => scales + values,
        }
    }
}

fn gather_by_dtype_into(
    dtype: u32,
    write: &mut dyn FnMut(usize, &[u8]),
    capacity: usize,
    offset: usize,
    soa_concat: &[u8],
    n_experts: usize,
    nrows: usize,
    ncols: usize,
) -> Result<PlaneSizes, anyhow::Error> {
    match dtype {
        Q4_K => gather_q4k_into(write, capacity, offset, soa_concat, n_experts, nrows, ncols),
        Q5_K => gather_q5k_into(write, capacity, offset, soa_concat, n_experts, nrows, ncols),
        Q6_K => gather_q6k_into(write, capacity, offset, soa_concat, n_experts, nrows, ncols),
        Q8_0 => gather_q8_into(write, capacity, offset, soa_concat, n_experts, nrows, ncols),
        other => Err(anyhow::anyhow!(
            "prefill-arena: unsupported dtype {other} (no SOA-only kernel path)"
        )),
    }
}

/// Per-expert byte length of every plane of one routed-expert tensor, in plane
/// (record and image) order: Q4_K `[d, dmin, scales, qs]`, Q5_K
/// `[d, dmin, scales, qh, qs]`, Q6_K `[ql, qh, scales, d]`, Q8_0 `[scales, values]`.
fn plane_lens_per_expert(dtype: u32, nrows: usize, ncols: usize) -> Result<Vec<usize>, anyhow::Error> {
    let qk_k = nrows * (ncols / 256);
    let qk8 = nrows * (ncols / 32);
    match dtype {
        Q4_K => Ok(vec![qk_k * 2, qk_k * 2, qk_k * 12, qk_k * 128]),
        Q5_K => Ok(vec![qk_k * 2, qk_k * 2, qk_k * 12, qk_k * 32, qk_k * 128]),
        Q6_K => Ok(vec![qk_k * 128, qk_k * 64, qk_k * 16, qk_k * 2]),
        Q8_0 => Ok(vec![qk8 * 2, qk8 * 32]),
        other => Err(anyhow::anyhow!(
            "prefill-arena: unsupported dtype {other} (no SOA-only kernel path)"
        )),
    }
}

/// Aggregate per-plane totals (`n_experts` x per-expert length) as `PlaneSizes`.
fn plane_sizes_for(dtype: u32, n_experts: usize, lens: &[usize]) -> PlaneSizes {
    let t = |i: usize| n_experts * lens[i];
    match dtype {
        Q4_K => PlaneSizes::Q4K { d: t(0), dmin: t(1), scales: t(2), qs: t(3) },
        Q5_K => PlaneSizes::Q5K { d: t(0), dmin: t(1), scales: t(2), qh: t(3), qs: t(4) },
        Q6_K => PlaneSizes::Q6K { ql: t(0), qh: t(1), scales: t(2), d: t(3) },
        _ => PlaneSizes::Q8 { scales: t(0), values: t(1) },
    }
}

/// THE (expert, plane) scatter of one routed-expert tensor (plan 10-10 §3.3/§4): for
/// plane `p` (per-expert length `len_p`), expert `e`'s bytes live at
/// `rec_off + prefix_p` inside its record and land at `img_off + n_experts * prefix_p +
/// e * len_p` of the plane-major image (the layout `gather_*_into` writes and the
/// `alloc_*_view` attachments assume). Used by both the host `gather_*_into` and the
/// device gather kernel, so the two cannot drift. `rec_off` is the tensor's offset inside
/// the combined `[gate|up|down]` record, `img_off` its offset inside the layer image.
pub fn plane_descs(
    dtype: u32, n_experts: usize, nrows: usize, ncols: usize, rec_off: usize, img_off: usize,
) -> Result<Vec<GatherPlane>, anyhow::Error> {
    let lens = plane_lens_per_expert(dtype, nrows, ncols)?;
    let mut prefix = 0usize;
    let mut out = Vec::with_capacity(lens.len());
    for &len in &lens {
        out.push(GatherPlane {
            src_off: (rec_off + prefix) as u64,
            len: len as u64,
            dst_off: (img_off + n_experts * prefix) as u64,
        });
        prefix += len;
    }
    Ok(out)
}

/// Shared body of the four `gather_*_into`: validate sizes (same errors as before), then
/// scatter every expert record through `plane_descs`.
fn gather_via_descs(
    name: &str, dtype: u32, write: &mut dyn FnMut(usize, &[u8]), capacity: usize, offset: usize,
    soa_concat: &[u8], n_experts: usize, nrows: usize, ncols: usize,
) -> Result<PlaneSizes, anyhow::Error> {
    let lens = plane_lens_per_expert(dtype, nrows, ncols)?;
    let record_len: usize = lens.iter().sum();
    if soa_concat.len() != n_experts * record_len {
        return Err(anyhow::anyhow!(
            "prefill-arena {name}: byte size mismatch (record_len={record_len}, n_experts={n_experts}, got={})",
            soa_concat.len()
        ));
    }
    let total = n_experts * record_len;
    if offset + total > capacity {
        return Err(anyhow::anyhow!(
            "prefill-arena: pinned buffer overflow at offset {offset} (+{total} > {capacity})"
        ));
    }
    let descs = plane_descs(dtype, n_experts, nrows, ncols, 0, offset)?;
    for e in 0..n_experts {
        let rec = &soa_concat[e * record_len..(e + 1) * record_len];
        for d in &descs {
            let (so, len) = (d.src_off as usize, d.len as usize);
            write(d.dst_off as usize + e * len, &rec[so..so + len]);
        }
    }
    Ok(plane_sizes_for(dtype, n_experts, &lens))
}

/// Transpose one Q4_K prefetched-SOA `soa_concat` (per-expert record layout)
/// into plane-major order `[d][dmin][scales][qs]`, writing DIRECTLY via
/// `write(byte_offset, data)` at `[offset, offset + total)` — byte-for-byte
/// the same transform as `weights::Q4kSoaExperts::from_prefetched_soa`,
/// minus the intermediate `Vec<u8>` (Blocker 2 fix: no extra full-layer
/// host-to-host copy). `write` is a generic callback (not `&HostBuffer`
/// directly) so this transpose math is unit-testable against a plain
/// `Vec<u8>` with zero GPU dependency — see `#[cfg(test)]` below. The scatter itself
/// is `plane_descs` (shared with the device gather).
fn gather_q4k_into(write: &mut dyn FnMut(usize, &[u8]), capacity: usize, offset: usize, soa_concat: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Result<PlaneSizes, anyhow::Error> {
    gather_via_descs("Q4K", Q4_K, write, capacity, offset, soa_concat, n_experts, nrows, ncols)
}

/// Q5_K equivalent of `gather_q4k_into` — matches
/// `weights::Q5kSoaExperts::from_prefetched_soa` (verbatim-qh layout).
fn gather_q5k_into(write: &mut dyn FnMut(usize, &[u8]), capacity: usize, offset: usize, soa_concat: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Result<PlaneSizes, anyhow::Error> {
    gather_via_descs("Q5K", Q5_K, write, capacity, offset, soa_concat, n_experts, nrows, ncols)
}

/// Q6_K equivalent — matches `weights::Q6kSoaExperts::from_prefetched_soa`
/// (record layout `[ql_e][qh_e][sc_e][d_e]`).
fn gather_q6k_into(write: &mut dyn FnMut(usize, &[u8]), capacity: usize, offset: usize, soa_concat: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Result<PlaneSizes, anyhow::Error> {
    gather_via_descs("Q6K", Q6_K, write, capacity, offset, soa_concat, n_experts, nrows, ncols)
}

/// Q8_0 equivalent — matches `weights::Q8SoaExperts::from_prefetched_soa`
/// (record layout `[scales_e][values_e]`).
fn gather_q8_into(write: &mut dyn FnMut(usize, &[u8]), capacity: usize, offset: usize, soa_concat: &[u8], n_experts: usize, nrows: usize, ncols: usize) -> Result<PlaneSizes, anyhow::Error> {
    gather_via_descs("Q8_0", Q8_0, write, capacity, offset, soa_concat, n_experts, nrows, ncols)
}

/// Allocate (bump-pointer only, no device I/O) a non-owning `Q4kSoaExperts`
/// view into `arena` — the "attach" helper: matches the `alias()` pattern
/// (`_arena: DeviceArena::empty()`) since ownership of the backing memory
/// stays with the `PrefillSoaPipeline` slot, not this view.
fn alloc_q4k_view(arena: &mut DeviceArena, n_experts: usize, nrows: usize, ncols: usize, sizes: &PlaneSizes) -> Result<Q4kSoaExperts, anyhow::Error> {
    let (d_total, dmin_total, sc_total, qs_total) = match sizes {
        PlaneSizes::Q4K { d, dmin, scales, qs } => (*d, *dmin, *scales, *qs),
        _ => unreachable!("alloc_q4k_view called with non-Q4K PlaneSizes"),
    };
    let d = arena.alloc::<u8>(d_total)?;
    let dmin = arena.alloc::<u8>(dmin_total)?;
    let scales = arena.alloc::<u8>(sc_total)?;
    let qs = arena.alloc::<u8>(qs_total)?;
    Ok(Q4kSoaExperts { d, dmin, scales, qs, nrows, ncols, n_experts, _arena: DeviceArena::empty() })
}

fn alloc_q5k_view(arena: &mut DeviceArena, n_experts: usize, nrows: usize, ncols: usize, sizes: &PlaneSizes) -> Result<Q5kSoaExperts, anyhow::Error> {
    let (d_total, dmin_total, sc_total, qh_total, qs_total) = match sizes {
        PlaneSizes::Q5K { d, dmin, scales, qh, qs } => (*d, *dmin, *scales, *qh, *qs),
        _ => unreachable!("alloc_q5k_view called with non-Q5K PlaneSizes"),
    };
    let d = arena.alloc::<u8>(d_total)?;
    let dmin = arena.alloc::<u8>(dmin_total)?;
    let scales = arena.alloc::<u8>(sc_total)?;
    let qh = arena.alloc::<u8>(qh_total)?;
    let qs = arena.alloc::<u8>(qs_total)?;
    Ok(Q5kSoaExperts { d, dmin, scales, qh, qs, nrows, ncols, n_experts, _arena: DeviceArena::empty() })
}

fn alloc_q6k_view(arena: &mut DeviceArena, n_experts: usize, nrows: usize, ncols: usize, sizes: &PlaneSizes) -> Result<Q6kSoaExperts, anyhow::Error> {
    let (ql_total, qh_total, sc_total, d_total) = match sizes {
        PlaneSizes::Q6K { ql, qh, scales, d } => (*ql, *qh, *scales, *d),
        _ => unreachable!("alloc_q6k_view called with non-Q6K PlaneSizes"),
    };
    let ql = arena.alloc::<u8>(ql_total)?;
    let qh = arena.alloc::<u8>(qh_total)?;
    let scales = arena.alloc::<u8>(sc_total)?;
    let d = arena.alloc::<u8>(d_total)?;
    Ok(Q6kSoaExperts { ql, qh, scales, d, nrows, ncols, n_experts, _arena: DeviceArena::empty() })
}

fn alloc_q8_view(arena: &mut DeviceArena, n_experts: usize, nrows: usize, ncols: usize, sizes: &PlaneSizes) -> Result<Q8SoaExperts, anyhow::Error> {
    let (sc_total, val_total) = match sizes {
        PlaneSizes::Q8 { scales, values } => (*scales, *values),
        _ => unreachable!("alloc_q8_view called with non-Q8_0 PlaneSizes"),
    };
    let scales = arena.alloc::<u8>(sc_total)?;
    let values = arena.alloc::<u8>(val_total)?;
    Ok(Q8SoaExperts { scales, values, nrows, ncols, n_experts, _arena: DeviceArena::empty() })
}


/// Test helper: the legacy host image (`gather_*_into` of gate | up | down, consecutive).
#[cfg(test)]
pub(crate) fn host_image_for_test(
    dts: (u32, u32, u32), n_experts: usize, inter: usize, hidden: usize, g: &[u8], u: &[u8], d: &[u8],
) -> Vec<u8> {
    let total = g.len() + u.len() + d.len();
    let mut img = vec![0u8; total];
    let mut write = |off: usize, data: &[u8]| img[off..off + data.len()].copy_from_slice(data);
    let mut off = 0usize;
    off += gather_by_dtype_into(dts.0, &mut write, total, off, g, n_experts, inter, hidden).unwrap().total();
    off += gather_by_dtype_into(dts.1, &mut write, total, off, u, n_experts, inter, hidden).unwrap().total();
    off += gather_by_dtype_into(dts.2, &mut write, total, off, d, n_experts, hidden, inter).unwrap().total();
    assert_eq!(off, total);
    img
}

/// Test helper: a `MoeWeights` with only the routed-expert dtypes set (views empty).
#[cfg(test)]
pub(crate) fn test_moe(dts: (u32, u32, u32)) -> MoeWeights {
    use laiath_kernels::gpu::DeviceView;
    MoeWeights {
        gate_inp: DeviceView::empty(), gate_inp_bf16: None,
        gate_exps: DeviceView::empty(), up_exps: DeviceView::empty(), down_exps: DeviceView::empty(),
        gate_exp_dtype: dts.0, up_exp_dtype: dts.1, down_exp_dtype: dts.2,
        gate_shexp: DeviceView::empty(), up_shexp: DeviceView::empty(), down_shexp: DeviceView::empty(),
        shexp_dtype: 0, up_shexp_dtype: 0, down_shexp_dtype: 0, gate_inp_shexp: DeviceView::empty(),
        gate_shexp_soa: None, up_shexp_soa: None, down_shexp_soa: None,
        _shexp_soa_arenas: Vec::new(),
        gate_shexp_kq_soa: None, up_shexp_kq_soa: None, down_shexp_kq_soa: None,
        _shexp_kq_soa_arenas: Vec::new(),
        gate_exps_soa: None, up_exps_soa: None, down_exps_soa: None,
        _exps_soa_arenas: Vec::new(),
        gate_exps_q4k_soa: None, up_exps_q4k_soa: None,
        down_exps_q4k_soa: None, down_exps_q6k_soa: None,
        gate_exps_q5k_soa: None, up_exps_q5k_soa: None,
        down_exps_q5k_soa: None,
        down_exps_q8_0_soa: None,
        gate_up_exps_q4k_soa: None,
        down_exps_q5_1_soa: None,
        down_exps_per_expert_scale: None,
        exp_probs_b: None,
    }
}

#[cfg(test)]
mod tests {
    //! Pure host-side equivalence tests for the `gather_*_into` transpose
    //! functions — no GPU/SYCL dependency at all (unlike `prepare()`, which
    //! needs a real `GpuDevice` for `DeviceArena`/`HostBuffer`). Each test
    //! builds a synthetic per-expert-record `soa_concat` buffer, computes
    //! the EXPECTED plane-major byte placement independently (directly
    //! indexing into `soa_concat` per the documented record layout, NOT by
    //! calling the function under test), writes into a plain `Vec<u8>`
    //! standing in for the pinned buffer (via the same generic `write`
    //! closure `prepare()` uses in production, just backed by a `Vec`
    //! instead of a real `HostBuffer`), then asserts byte-for-byte equality.
    use super::*;

    /// Deterministic pseudo-random byte generator (no external crate dep) —
    /// avoids all-zero synthetic data, which would trivially pass tests
    /// even with an indexing bug that just zeroes everything.
    fn synth_bytes(seed: u32, n: usize) -> Vec<u8> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n).map(|_| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        }).collect()
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_q4k_into_matches_expected_transpose() {
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QS_BYTES: usize = 128;
        const QK_K: usize = 256;

        let n_experts = 3;
        let nrows = 4;
        let ncols = QK_K * 2; // blocks_per_row = 2
        let blocks_per_row = ncols / QK_K;
        let blocks_per_expert = nrows * blocks_per_row;
        let d_len_e = blocks_per_expert * D_BYTES;
        let dmin_len_e = blocks_per_expert * DMIN_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let qs_len_e = blocks_per_expert * QS_BYTES;
        let record_len = d_len_e + dmin_len_e + sc_len_e + qs_len_e;

        let soa_concat = synth_bytes(0xA5, n_experts * record_len);
        let cap = record_len * n_experts + 4096;
        let mut buf = vec![0u8; cap];
        let sizes = {
            let mut write = |off: usize, data: &[u8]| buf[off..off + data.len()].copy_from_slice(data);
            gather_q4k_into(&mut write, cap, 0, &soa_concat, n_experts, nrows, ncols)
                .expect("gather_q4k_into failed")
        };
        let (d_total, dmin_total, sc_total, qs_total) = match sizes {
            PlaneSizes::Q4K { d, dmin, scales, qs } => (d, dmin, scales, qs),
            _ => panic!("expected Q4K plane sizes"),
        };
        assert_eq!(d_total, n_experts * d_len_e);
        assert_eq!(dmin_total, n_experts * dmin_len_e);
        assert_eq!(sc_total, n_experts * sc_len_e);
        assert_eq!(qs_total, n_experts * qs_len_e);

        // Independently-computed expected plane-major buffers.
        let mut expect_d = vec![0u8; d_total];
        let mut expect_dmin = vec![0u8; dmin_total];
        let mut expect_sc = vec![0u8; sc_total];
        let mut expect_qs = vec![0u8; qs_total];
        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            expect_d[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(&rec[0..d_len_e]);
            expect_dmin[e * dmin_len_e..(e + 1) * dmin_len_e]
                .copy_from_slice(&rec[d_len_e..d_len_e + dmin_len_e]);
            expect_sc[e * sc_len_e..(e + 1) * sc_len_e]
                .copy_from_slice(&rec[d_len_e + dmin_len_e..d_len_e + dmin_len_e + sc_len_e]);
            expect_qs[e * qs_len_e..(e + 1) * qs_len_e]
                .copy_from_slice(&rec[d_len_e + dmin_len_e + sc_len_e..]);
        }

        assert_eq!(&buf[0..d_total], &expect_d[..], "d plane mismatch");
        assert_eq!(&buf[d_total..d_total + dmin_total], &expect_dmin[..], "dmin plane mismatch");
        assert_eq!(&buf[d_total + dmin_total..d_total + dmin_total + sc_total], &expect_sc[..], "scales plane mismatch");
        assert_eq!(&buf[d_total + dmin_total + sc_total..d_total + dmin_total + sc_total + qs_total], &expect_qs[..], "qs plane mismatch");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_q5k_into_matches_expected_transpose() {
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QH_BYTES: usize = 32;
        const QS_BYTES: usize = 128;
        const QK_K: usize = 256;

        let n_experts = 2;
        let nrows = 3;
        let ncols = QK_K;
        let blocks_per_expert = nrows;
        let d_len_e = blocks_per_expert * D_BYTES;
        let dmin_len_e = blocks_per_expert * DMIN_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let qh_len_e = blocks_per_expert * QH_BYTES;
        let qs_len_e = blocks_per_expert * QS_BYTES;
        let record_len = d_len_e + dmin_len_e + sc_len_e + qh_len_e + qs_len_e;

        let soa_concat = synth_bytes(0x51, n_experts * record_len);
        let cap = record_len * n_experts + 4096;
        let mut buf = vec![0u8; cap];
        let sizes = {
            let mut write = |off: usize, data: &[u8]| buf[off..off + data.len()].copy_from_slice(data);
            gather_q5k_into(&mut write, cap, 0, &soa_concat, n_experts, nrows, ncols)
                .expect("gather_q5k_into failed")
        };
        let (d_total, dmin_total, sc_total, qh_total, qs_total) = match sizes {
            PlaneSizes::Q5K { d, dmin, scales, qh, qs } => (d, dmin, scales, qh, qs),
            _ => panic!("expected Q5K plane sizes"),
        };

        let mut expect_d = vec![0u8; d_total];
        let mut expect_dmin = vec![0u8; dmin_total];
        let mut expect_sc = vec![0u8; sc_total];
        let mut expect_qh = vec![0u8; qh_total];
        let mut expect_qs = vec![0u8; qs_total];
        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let mut off = 0;
            expect_d[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(&rec[off..off + d_len_e]); off += d_len_e;
            expect_dmin[e * dmin_len_e..(e + 1) * dmin_len_e].copy_from_slice(&rec[off..off + dmin_len_e]); off += dmin_len_e;
            expect_sc[e * sc_len_e..(e + 1) * sc_len_e].copy_from_slice(&rec[off..off + sc_len_e]); off += sc_len_e;
            expect_qh[e * qh_len_e..(e + 1) * qh_len_e].copy_from_slice(&rec[off..off + qh_len_e]); off += qh_len_e;
            expect_qs[e * qs_len_e..(e + 1) * qs_len_e].copy_from_slice(&rec[off..]);
        }

        assert_eq!(&buf[0..d_total], &expect_d[..]);
        assert_eq!(&buf[d_total..d_total + dmin_total], &expect_dmin[..]);
        assert_eq!(&buf[d_total + dmin_total..d_total + dmin_total + sc_total], &expect_sc[..]);
        assert_eq!(&buf[d_total + dmin_total + sc_total..d_total + dmin_total + sc_total + qh_total], &expect_qh[..]);
        assert_eq!(&buf[d_total + dmin_total + sc_total + qh_total..d_total + dmin_total + sc_total + qh_total + qs_total], &expect_qs[..]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_q6k_into_matches_expected_transpose() {
        const QL_BYTES: usize = 128;
        const QH_BYTES: usize = 64;
        const SCALES_BYTES: usize = 16;
        const D_BYTES: usize = 2;
        const QK_K: usize = 256;

        let n_experts = 2;
        let nrows = 2;
        let ncols = QK_K;
        let blocks_per_expert = nrows;
        let ql_len_e = blocks_per_expert * QL_BYTES;
        let qh_len_e = blocks_per_expert * QH_BYTES;
        let sc_len_e = blocks_per_expert * SCALES_BYTES;
        let d_len_e = blocks_per_expert * D_BYTES;
        let record_len = ql_len_e + qh_len_e + sc_len_e + d_len_e;

        let soa_concat = synth_bytes(0x6B, n_experts * record_len);
        let cap = record_len * n_experts + 4096;
        let mut buf = vec![0u8; cap];
        let sizes = {
            let mut write = |off: usize, data: &[u8]| buf[off..off + data.len()].copy_from_slice(data);
            gather_q6k_into(&mut write, cap, 0, &soa_concat, n_experts, nrows, ncols)
                .expect("gather_q6k_into failed")
        };
        let (ql_total, qh_total, sc_total, d_total) = match sizes {
            PlaneSizes::Q6K { ql, qh, scales, d } => (ql, qh, scales, d),
            _ => panic!("expected Q6K plane sizes"),
        };

        let mut expect_ql = vec![0u8; ql_total];
        let mut expect_qh = vec![0u8; qh_total];
        let mut expect_sc = vec![0u8; sc_total];
        let mut expect_d = vec![0u8; d_total];
        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            let mut off = 0;
            expect_ql[e * ql_len_e..(e + 1) * ql_len_e].copy_from_slice(&rec[off..off + ql_len_e]); off += ql_len_e;
            expect_qh[e * qh_len_e..(e + 1) * qh_len_e].copy_from_slice(&rec[off..off + qh_len_e]); off += qh_len_e;
            expect_sc[e * sc_len_e..(e + 1) * sc_len_e].copy_from_slice(&rec[off..off + sc_len_e]); off += sc_len_e;
            expect_d[e * d_len_e..(e + 1) * d_len_e].copy_from_slice(&rec[off..]);
        }

        assert_eq!(&buf[0..ql_total], &expect_ql[..]);
        assert_eq!(&buf[ql_total..ql_total + qh_total], &expect_qh[..]);
        assert_eq!(&buf[ql_total + qh_total..ql_total + qh_total + sc_total], &expect_sc[..]);
        assert_eq!(&buf[ql_total + qh_total + sc_total..ql_total + qh_total + sc_total + d_total], &expect_d[..]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_q8_into_matches_expected_transpose() {
        const QK8_0: usize = 32;
        const SCALE_BYTES: usize = 2;
        const VALUE_BYTES: usize = 32;

        let n_experts = 4;
        let nrows = 2;
        let ncols = QK8_0 * 3;
        let blocks_per_expert = nrows * 3;
        let scales_len_e = blocks_per_expert * SCALE_BYTES;
        let values_len_e = blocks_per_expert * VALUE_BYTES;
        let record_len = scales_len_e + values_len_e;

        let soa_concat = synth_bytes(0x80, n_experts * record_len);
        let cap = record_len * n_experts + 4096;
        let mut buf = vec![0u8; cap];
        let sizes = {
            let mut write = |off: usize, data: &[u8]| buf[off..off + data.len()].copy_from_slice(data);
            gather_q8_into(&mut write, cap, 0, &soa_concat, n_experts, nrows, ncols)
                .expect("gather_q8_into failed")
        };
        let (scales_total, values_total) = match sizes {
            PlaneSizes::Q8 { scales, values } => (scales, values),
            _ => panic!("expected Q8 plane sizes"),
        };

        let mut expect_sc = vec![0u8; scales_total];
        let mut expect_val = vec![0u8; values_total];
        for e in 0..n_experts {
            let rec = &soa_concat[e * record_len..(e + 1) * record_len];
            expect_sc[e * scales_len_e..(e + 1) * scales_len_e].copy_from_slice(&rec[..scales_len_e]);
            expect_val[e * values_len_e..(e + 1) * values_len_e].copy_from_slice(&rec[scales_len_e..]);
        }

        assert_eq!(&buf[0..scales_total], &expect_sc[..]);
        assert_eq!(&buf[scales_total..scales_total + values_total], &expect_val[..]);
    }

    /// Non-zero `offset` case (exercises the exact call pattern `prepare()`
    /// uses for the 2nd/3rd tensor in a layer — gate at offset 0, up at
    /// offset gate.total(), down at offset gate.total()+up.total()).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gather_q4k_into_respects_nonzero_offset() {
        const D_BYTES: usize = 2;
        const DMIN_BYTES: usize = 2;
        const SCALES_BYTES: usize = 12;
        const QS_BYTES: usize = 128;
        const QK_K: usize = 256;

        let n_experts = 2;
        let nrows = 1;
        let ncols = QK_K;
        let blocks_per_expert = nrows;
        let record_len = blocks_per_expert * (D_BYTES + DMIN_BYTES + SCALES_BYTES + QS_BYTES);

        let soa_concat = synth_bytes(0x77, n_experts * record_len);
        let preamble = 123usize; // simulates bytes already written by a prior tensor
        let cap = preamble + record_len * n_experts + 4096;
        let mut buf = vec![0xFFu8; cap]; // sentinel so untouched bytes are visible
        let sizes = {
            let mut write = |off: usize, data: &[u8]| buf[off..off + data.len()].copy_from_slice(data);
            gather_q4k_into(&mut write, cap, preamble, &soa_concat, n_experts, nrows, ncols)
                .expect("gather_q4k_into failed")
        };
        // Bytes before `preamble` must be untouched (still the sentinel).
        assert!(buf[..preamble].iter().all(|&b| b == 0xFF), "wrote before the given offset");
        assert_eq!(sizes.total(), record_len * n_experts);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn require_gate_up_dtype_rejects_q6k_and_q8() {
        assert!(require_gate_up_dtype(Q4_K, "gate_exps").is_ok());
        assert!(require_gate_up_dtype(Q5_K, "gate_exps").is_ok());
        assert!(require_gate_up_dtype(Q6_K, "gate_exps").is_err());
        assert!(require_gate_up_dtype(Q8_0, "gate_exps").is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn require_down_dtype_accepts_all_four_soa_only_dtypes() {
        assert!(require_down_dtype(Q4_K).is_ok());
        assert!(require_down_dtype(Q5_K).is_ok());
        assert!(require_down_dtype(Q6_K).is_ok());
        assert!(require_down_dtype(Q8_0).is_ok());
        assert!(require_down_dtype(999).is_err());
    }

    /// `plane_descs` is THE scatter: applying it to random per-expert records reproduces the
    /// legacy `gather_*_into` image byte for byte, for all four dtypes and non-zero offsets.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="CI", tier="T2", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn expert_gather_plane_descs_match() {
        for (dtype, nrows, ncols) in [(Q4_K, 3usize, 512usize), (Q5_K, 2, 256), (Q6_K, 4, 256), (Q8_0, 3, 96)] {
            let n_experts = 5usize;
            let lens = plane_lens_per_expert(dtype, nrows, ncols).unwrap();
            let record_len: usize = lens.iter().sum();
            let records = synth_bytes(0xC0 + dtype, n_experts * record_len);
            // legacy image at a non-zero offset (as the 2nd/3rd tensor of a layer)
            let (img_off, rec_off, rec_pad) = (123usize, 7usize, 11usize);
            let cap = img_off + n_experts * record_len + 64;
            let mut legacy = vec![0xEEu8; cap];
            {
                let mut write = |off: usize, data: &[u8]| legacy[off..off + data.len()].copy_from_slice(data);
                gather_by_dtype_into(dtype, &mut write, cap, img_off, &records, n_experts, nrows, ncols).unwrap();
            }
            // device-style scatter over padded records `[rec_off pad | record | tail pad]`
            let stride = rec_off + record_len + rec_pad;
            let mut padded = synth_bytes(0x99, n_experts * stride);
            for e in 0..n_experts {
                padded[e * stride + rec_off..e * stride + rec_off + record_len]
                    .copy_from_slice(&records[e * record_len..(e + 1) * record_len]);
            }
            let descs = plane_descs(dtype, n_experts, nrows, ncols, rec_off, img_off).unwrap();
            assert!(descs.len() <= 13 && descs.iter().all(|d| d.len > 0));
            let mut dev = vec![0xEEu8; cap];
            for e in 0..n_experts {
                for d in &descs {
                    let (so, len) = (d.src_off as usize, d.len as usize);
                    let dst = d.dst_off as usize + e * len;
                    dev[dst..dst + len].copy_from_slice(&padded[e * stride + so..e * stride + so + len]);
                }
            }
            assert!(dev == legacy, "dtype {dtype}: descriptor scatter != legacy gather image");
            // views and descriptors agree on the sizes
            let sizes = plane_sizes_for(dtype, n_experts, &lens);
            assert_eq!(sizes.total(), n_experts * record_len);
            let mut prev_end = img_off;
            for d in &descs {
                assert_eq!(d.dst_off as usize, prev_end, "planes must be consecutive");
                prev_end += n_experts * d.len as usize;
            }
            assert_eq!(prev_end, img_off + sizes.total());
        }
        assert!(plane_descs(999, 1, 1, 256, 0, 0).is_err());
    }
}

#[cfg(test)]
mod cov_tests {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn arena_alloc_reuse_reset() {
        let (n_experts, nrows, ncols) = (3usize, 2usize, 512usize);

        // Sizing: conservative bound is never below the exact size of any supported dtype.
        let cons = conservative_capacity_bytes(n_experts, nrows, ncols);
        assert!(cons >= 4096);
        for dt in [Q4_K, Q5_K, Q6_K, Q8_0] {
            let exact = exact_layer_capacity_bytes(dt, dt, dt, n_experts, nrows, ncols).unwrap();
            assert!(exact > 0);
            assert!(exact <= cons, "dtype {dt}: exact {exact} > conservative {cons}");
            // gate + up + down are summed per tensor.
            let one = dtype_total_bytes(dt, n_experts, nrows, ncols, "gate_exps").unwrap();
            let down = dtype_total_bytes(dt, n_experts, ncols, nrows, "down_exps").unwrap();
            assert_eq!(exact, one * 2 + down);
        }
        let e = exact_layer_capacity_bytes(999, Q4_K, Q4_K, 1, 1, 256).unwrap_err().to_string();
        assert!(e.contains("gate_exps"));
        assert!(exact_layer_capacity_bytes(Q4_K, 999, Q4_K, 1, 1, 256).unwrap_err().to_string().contains("up_exps"));
        assert!(exact_layer_capacity_bytes(Q4_K, Q4_K, 999, 1, 1, 256).unwrap_err().to_string().contains("down_exps"));

        // Per-dtype gather into a plain Vec (reuse the same buffer, rewind = refill from offset 0).
        let mut buf = vec![0u8; 1 << 16];
        for dt in [Q4_K, Q5_K, Q6_K, Q8_0] {
            let lens = plane_lens_per_expert(dt, nrows, ncols).unwrap();
            let record_len: usize = lens.iter().sum();
            let soa: Vec<u8> = (0..n_experts * record_len).map(|i| (i % 251) as u8 ^ dt as u8).collect();
            let cap = buf.len();
            for offset in [0usize, 64] {
                let sizes = {
                    let mut w = |off: usize, d: &[u8]| buf[off..off + d.len()].copy_from_slice(d);
                    gather_by_dtype_into(dt, &mut w, cap, offset, &soa, n_experts, nrows, ncols).unwrap()
                };
                assert_eq!(sizes.total(), soa.len());
                // Expert 1, plane 0 lands at offset + n_experts*0 + 1*len0.
                let descs = plane_descs(dt, n_experts, nrows, ncols, 0, offset).unwrap();
                assert_eq!(descs.len(), lens.len());
                let d0 = &descs[0];
                let dst = d0.dst_off as usize + lens[0];
                assert_eq!(&buf[dst..dst + lens[0]], &soa[record_len..record_len + lens[0]]);
            }
            // Error paths: wrong input size, overflow past capacity.
            let mut sink = |_: usize, _: &[u8]| {};
            assert!(gather_by_dtype_into(dt, &mut sink, cap, 0, &soa[1..], n_experts, nrows, ncols).is_err());
            assert!(gather_by_dtype_into(dt, &mut sink, soa.len() - 1, 0, &soa, n_experts, nrows, ncols).is_err());
        }
        let mut sink = |_: usize, _: &[u8]| {};
        assert!(gather_by_dtype_into(999, &mut sink, 10, 0, &[], 1, 1, 256).is_err());
        assert!(plane_lens_per_expert(999, 1, 256).is_err());

        // RingHold accessor and env flag getters (host only).
        let hold = RingHold { layer: 3, ssd_read: vec![(1, 0x1000), (2, 0x2000)] };
        let r = hold.ssd_read();
        assert_eq!(r.iter().map(|&(e, p)| (e, p as usize)).collect::<Vec<_>>(), vec![(1, 0x1000), (2, 0x2000)]);
        assert_eq!(hold.layer, 3);
        let _ = (prefill_profile_enabled(), prefill_zero_copy_enabled());
    }
}

#[cfg(test)]
mod cov_tests_w2 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21b_pipeline_new_and_q8_view() {
        let gpu = GpuDevice::init()
            .unwrap_or_else(|_| panic!("wp21b_pipeline_new_and_q8_view: GPU init failed; cov tests never skip"));
        // `new` = `new_with_ssd_slack(.., 0)`: ring 0 is next, nothing drained.
        let pipe = PrefillSoaPipeline::new(&gpu, 4096).expect("pipeline new");
        assert_eq!(pipe.peek_ring(), 0);
        assert_eq!(pipe.err_copy_drains_for_test(), 0);

        // Bump-pointer Q8 view: scales then values, contiguous (align 1).
        let mut arena = DeviceArena::new(&gpu, 1024).expect("arena");
        let sizes = PlaneSizes::Q8 { scales: 64, values: 256 };
        let v = alloc_q8_view(&mut arena, 2, 4, 64, &sizes).expect("q8 view");
        assert_eq!((v.n_experts, v.nrows, v.ncols), (2, 4, 64));
        assert!(!v.scales.as_ptr().is_null());
        assert_eq!(v.values.as_ptr() as usize - v.scales.as_ptr() as usize, 64);
        // Overflow past the arena is an error (remaining 704 B < 1024).
        let big = PlaneSizes::Q8 { scales: 1024, values: 1024 };
        assert!(alloc_q8_view(&mut arena, 2, 4, 64, &big).is_err());
        // Wrong PlaneSizes variant hits the unreachable arm.
        let wrong = PlaneSizes::Q4K { d: 1, dmin: 1, scales: 1, qs: 1 };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = alloc_q8_view(&mut arena, 1, 1, 32, &wrong);
        }));
        assert!(r.is_err());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp21b_verify_against_legacy_store_error() {
        let gpu = GpuDevice::init()
            .unwrap_or_else(|_| panic!("wp21b_verify_against_legacy_store_error: GPU init failed; cov tests never skip"));
        let mut pipe = PrefillSoaPipeline::new(&gpu, 4096).expect("pipeline new");
        let arena = DeviceArena::new(&gpu, 64).expect("arena");
        // A missing store dir makes the legacy assembly fail: the closure returns Err, which
        // verify_against_legacy reports as a mismatch (logged) after taking the ring event.
        let missing = std::env::temp_dir().join("wp21b_no_such_expert_store_dir");
        pipe.verify_against_legacy(0, 8, arena.base_ptr(), 64, &missing, &[], 0, 1, 1, 1, (Q4_K, Q4_K, Q4_K));
        assert_eq!(pipe.slots[0].ring.event, 0, "ring event is taken (reset to 0)");
    }
}

#[cfg(test)]
mod cov_tests_w3 {
    use super::*;

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="inference",
        model="model-agnostic", feature="moe-ssd-offload", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28h3_new_with_ssd_slack_and_take_ring_staged() {
        let gpu = GpuDevice::init()
            .unwrap_or_else(|_| panic!("wp28h3_new_with_ssd_slack_and_take_ring_staged: GPU init failed; cov tests never skip"));
        // ssd_slack > 0 forces the pinned (non zero-copy) slot path.
        let mut pipe = PrefillSoaPipeline::new_with_ssd_slack(&gpu, 4096, 512).expect("pipeline with slack");
        assert_eq!(pipe.peek_ring(), 0);
        assert!(!pipe.staging_failed);

        let mk = |layer: usize, n_staged: usize| StagedGather {
            layer, descs: Vec::new(), total_bytes: 0, planes: 0, n_vram: 0, n_staged,
            n_zc: 0, n_ssd: 0, h2d_bytes: 0, sources: Vec::new(), slot_bytes: 0, host_us: 0,
            n_host: 0, inserted: 0,
        };
        // Ring 0: staged with copies in flight (waits the copy queue) plus a hold.
        pipe.slots[0].ring.staged = Some(mk(5, 2));
        pipe.slots[0].ring.hold = Some(RingHold { layer: 5, ssd_read: vec![(7, 0x3000)] });
        // Ring 1: staged with nothing staged (no queue wait), no hold.
        pipe.slots[1].ring.staged = Some(mk(6, 0));

        let all = pipe.take_all_rings();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0, 0);
        assert_eq!(all[0].1.layer, 5);
        assert!(pipe.slots[0].ring.staged.is_none());
        assert!(pipe.slots[1].ring.staged.is_none());
        assert!(pipe.take_ring(0).is_none());
    }
}
