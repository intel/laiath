// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::memory::BlockId;
use crate::GdnSlotId;

/// Root-to-node chain of locked-on-demand radix nodes.
type NodeChain = Vec<Arc<RwLock<RadixNode>>>;
/// A node chain plus the donor entry found at its end.
type DonorChain = (NodeChain, Arc<PrefixEntry>);

/// Node-read bound of the tombstone KV donor search (`find_kv_descendant`).
/// A miss after the bound is a cold prefill of the suffix (correct, only the
/// reuse is lost), so the bound trades rare deep-donor reuse for a constant
/// per-miss cost under the match path (the unbounded walk read the whole
/// subtree under the tombstone on every miss when no descendant was
/// Resident/Backed, check-findings RV-11). 1024 is a chosen default, not a
/// measured optimum: it keeps the per-miss read count constant on a large
/// offloaded tree while leaving room for many sibling sessions per prefix.
pub(crate) const FA_TOMBSTONE_DONOR_MAX_VISITS: usize = 1024;

/// `(host-blob ids, disk ids)` per GDN position after a spill attempt.
type SpillIds = (Vec<(usize, HostBlobId)>, Vec<(usize, DiskId)>);
/// Outcome of the GDN host-then-disk spill: fresh host ids, disk ids, freshly
/// spilled disk ids, stale disk ids.
type GdnSpillOutcome = (Vec<(usize, HostBlobId)>, Vec<(usize, DiskId)>, Vec<DiskId>, Vec<DiskId>);
/// `(position, node)` pairs plus a completeness flag.
type IndexedNodes = (Vec<(usize, Arc<RwLock<RadixNode>>)>, bool);
/// Test-only step hook (`tree`, step index).
#[cfg(test)]
type StepHook = fn(&RadixTree, usize);

pub type TokenId = u32;

/// Opaque handle to an NVMe-spilled object (pool-redesign §2.1 / §C7). The
/// cache (leaf layer, `docs/architecture/authoritative-architecture.md` §2.0) treats this as a pure token — all real
/// NVMe I/O + unlink lives in an L4 (engine-base) closure installed via the
/// release-hook pattern, never in `laiath-cache`. Task 1 only lays the field;
/// the producer/consumer of `DiskId`s lands in Task 2 (GDN) / Task 3 (KV).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash, Default)]
pub struct DiskId(pub u64);

/// Opaque handle to a host-RAM-resident spilled object (ADR
/// `docs/architecture/adr-host-kv-tier.md` §3.2). Same doc contract as
/// `DiskId`: the cache (leaf layer) treats this as a pure token — all real
/// allocation/copy/free lives in an L4 (`laiath-engine-base`) closure
/// installed via the release-hook pattern, never in `laiath-cache`. Wave 1
/// only lays the type; nothing produces or consumes it yet (Waves 3-5).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash, Default)]
pub struct HostBlobId(pub u64);

/// Locator (D15a) for a `DiskKind::KvSwaWindow` object: the value is the
/// `DiskId.0` of the disk object holding this boundary's SWA window. Host-RAM
/// `SwaWindowStager` windows are NOT indexed here — that stager already has
/// its own position-keyed `HashMap` (see
/// `laiath-engine-base/src/model/swa_snapshot.rs`); only the disk branch,
/// which previously had no independent index, is indexed by this type. This
/// is a LOCATOR, not an OWNER — releasing the underlying disk object remains
/// `kv_disk_id`'s job entirely.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub struct SwaWindowId(pub u64);

impl SwaWindowId {
    #[inline]
    pub fn disk_id(self) -> DiskId {
        DiskId(self.0)
    }
}

impl From<DiskId> for SwaWindowId {
    #[inline]
    fn from(id: DiskId) -> Self {
        SwaWindowId(id.0)
    }
}

/// KV residency tier for a radix entry (pool-redesign §2.1 / §7.1). Task 1
/// constructs every entry as `Resident`; the `OnDisk`/`Restoring` transitions
/// are wired by Task 3 (KV NVMe spill/restore). Present now so the
/// 35-dependency `PrefixEntry` schema is laid once, in this behavior-neutral
/// task, rather than mutated under Task 3.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Tier {
    /// KV blocks live in the GPU `BlockPool` (the only state Task 1 produces).
    /// GPU-only, NOT backed to disk.
    #[default]
    Resident,
    /// W2 — proactively backed up: GPU copies are STILL resident (block_refs +
    /// gdn_slot_ids populated) AND a disk copy exists (`kv_disk_id` +
    /// `gdn_disk_ids`). A hit reuses the GPU copy (no restore); an eviction is
    /// a cheap GPU-free to `OnDisk` (no re-spill — the disk copy is already
    /// written). This is the SGLang "backuped" state: the proactive backup
    /// fires on hit (off the prefill-busy path), so the later eviction's spill
    /// cost is already paid. INV-SYNC: an entry in this tier still has
    /// `gdn_slot_ids` (the GPU GDN copy), so it remains a `mamba_lru` member —
    /// identical chain treatment to `Resident`.
    Backed,
    /// KV blocks spilled to NVMe; `kv_disk_id` names the object (Task 3).
    /// GPU copies freed (block_refs + gdn_slot_ids empty).
    OnDisk,
    /// Restore in flight; concurrent peers defer (pool-redesign §4.4).
    ///
    /// **Reserved — not driven in the current single-driver-thread engine.**
    /// The driver loop (`state.rs::driver_loop`) serializes all restores on one
    /// thread, and `restore_kv_entry` gates on `tier == OnDisk` + does an atomic
    /// entry swap under the node write lock, so a second restore of the same
    /// entry sees `Resident` and no-ops (returns `None`) — there is no
    /// concurrent double-restore window to fence. `Restoring` becomes
    /// load-bearing only if the engine moves to a multi-threaded restore model
    /// (then: OnDisk→Restoring before alloc, Restoring→Resident after, peers
    /// seeing Restoring defer). Kept as a typed extension point so that change
    /// is drop-in, not a schema migration.
    Restoring,
    /// KV blocks spilled to pinned host RAM (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §3.1, dGPU only). Wave 1 lays
    /// the variant with no producer/consumer; Waves 3-4 wire the T1/T2/T3
    /// transitions. Invariants (stated in the style of `OnDisk` above):
    ///
    /// **INV-H1** `tier == HostResident` ⇒ `block_refs` is empty (device
    /// blocks freed, exactly like `OnDisk`) **and** `kv_host_id.is_some()`.
    /// `mtp_block_refs` is NOT required to be empty: like the `OnDisk`
    /// swap (`radix.rs:3965-3969`), an `mtp_filled` entry retains it as the
    /// FA block-count/layout record the object was gathered with, needed
    /// by restore to allocate the right block count and rebuild the MTP/FA
    /// index-alias (§7.3) — a stale-but-informative record, not a live
    /// block reference. `block_refs` (live device ids) and `mtp_block_refs`
    /// (retained layout) have different lifecycles despite the similar
    /// name; do not conflate them.
    /// **INV-H2** `HostResident` says nothing about `kv_disk_id` — a `Backed`
    /// entry demoted to host keeps its durable disk copy, making a later
    /// host→SSD demote a free metadata flip rather than a write.
    /// **INV-H3** `HostResident` is process-local and non-durable: never
    /// reported to `ManifestNodeCallback`; `reinsert_ondisk` never produces
    /// it. A restart sees only `OnDisk` or nothing.
    /// **INV-H4** No partial residency: an entry is never part-device /
    /// part-host.
    /// **INV-H5** `HostResident` is pin-compatible with the SOFT pin only: a
    /// `PIN_GPU_RESIDENT` entry may legitimately be `HostResident`; what
    /// that pin forbids is the `HostResident → OnDisk` transition (T3). The
    /// HARD pin (`PIN_DEVICE_ONLY`, docs/architecture/adr-pin-device-only.md)
    /// is the opposite: it is never compatible with `HostResident` at all —
    /// `pin_with_ttl_mode(.., PinMode::DeviceOnly)` refuses outright
    /// (`NotResident`) on a `HostResident` entry, and the T1 cores veto the
    /// `Resident`/`Backed -> HostResident` transition for it, so a
    /// `PIN_DEVICE_ONLY` entry is never observed in this tier.
    HostResident,
}

/// LRU / pin / tier bookkeeping for a `PrefixEntry` (D7). Split out so a
/// future metadata field is a one-site edit instead of touching all 48
/// `PrefixEntry` construction sites. Holds NO resource handles — every
/// BlockId/GdnSlotId/DiskId stays on `PrefixEntry` itself.
#[derive(Default)]
pub struct PrefixMeta {
    pub ref_count: AtomicU32,
    pub last_access: AtomicU64,
    pub kv_bytes: usize,
    pub gdn_bytes: usize,
    /// Host-RAM-resident KV byte footprint (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §3.2 — this field split is a
    /// CORRECTION to the ADR's original single-scalar `host_bytes` spec, see
    /// the doc comment on `gdn_host_bytes` below for why). Required, not
    /// cosmetic: once `HostResident` entries are pinnable, `byte_size()`
    /// must count host bytes or non-device-resident entries sneak past the
    /// pin budget at zero accounted cost.
    pub kv_host_bytes: usize,
    /// Host-RAM-resident GDN byte footprint. Split from KV's `kv_host_bytes`
    /// (post-Wave-5 correction to ADR §3.2, which originally specified a
    /// single shared `host_bytes` scalar for both dimensions, mirroring the
    /// same reasoning that already keeps device-resident `kv_bytes` and
    /// `gdn_bytes` separate above). A single shared scalar made any entry
    /// with BOTH a live `kv_host_id` AND non-empty `gdn_host_ids` ambiguous:
    /// code touching only one dimension's byte accounting had no way to
    /// know which portion of the shared scalar belonged to it, and silently
    /// corrupted the other dimension's charge. This cost two confirmed bugs
    /// and forced "decline mixed-charge candidates" band-aids in
    /// `demote_coldest_host_gdn_to_disk` before the fields were split.
    pub gdn_host_bytes: usize,
    /// Pin state (D1): 0=None, 1=NoDelete (metadata survives, GPU residency
    /// may be given up), 2=GpuResident (eviction vetoed).
    pub pinned: AtomicU32,
    pub tier: Tier,
    /// D12: session-set priority (`PRIO_NORMAL`/`PRIO_HIGH`), max-high-water
    /// across concurrently-held session refs (OQ-1). Reset to `PRIO_NORMAL`
    /// when `session_ref` drops back to 0 via `release_session_ref`.
    pub priority: AtomicU32,
    /// D12: count of live session references acquired via
    /// `acquire_session_ref`/`release_session_ref`.
    pub session_ref: AtomicU32,
    /// placement_hints: count of live p2 (waiting tool/confirm) plan references
    /// on this node (`acquire_path_refs(.., 2)`). A node's effective hint tier
    /// is derived (p3 if `hint_p3_refs > 0`, else p2 if `hint_p2_refs > 0`),
    /// never stored.
    pub hint_p2_refs: AtomicU32,
    /// placement_hints: count of live p3 (pin, no TTL) plan references on this
    /// node (`acquire_path_refs(.., 3)`).
    pub hint_p3_refs: AtomicU32,
    /// placement_hints: hold generation stamped by
    /// `acquire_path_refs_held` (0 = never held by a plan). A plan's release
    /// touches the node only while this still equals the generation it recorded.
    pub hint_gen: AtomicU64,
    /// Issue #1468: set when `insert`'s same-path overwrite detached this
    /// entry from the tree while `ref_count > 0` (in-flight matchers still
    /// hold it). The pool refs the entry names are then released by the LAST
    /// holder's `unlock` instead of by the overwrite — see
    /// `release_detached_entry_refs`. `swap(false)` is the release claim, so
    /// exactly one side ever fires the hooks.
    pub orphaned: AtomicBool,
}

impl PrefixMeta {
    pub const PIN_NONE: u32 = 0;
    pub const PIN_NO_DELETE: u32 = 1;
    /// Historically "GPU-residency guarantee"; ADR
    /// `docs/architecture/adr-host-kv-tier.md` §5.3(c) (Wave 4) widens the
    /// meaning to "fast-hierarchy-resident" now that `Tier::HostResident`
    /// exists: `pin_with_ttl`'s F3 gate admits `Resident` OR `HostResident`,
    /// and `is_evictable()` below still vetoes T3
    /// (`HostResident -> OnDisk`, `demote_coldest_host_kv_to_disk`) and every
    /// delete path — but does NOT veto T1 (`Resident`/`Backed ->
    /// HostResident`, `demote_leaf_kv_to_host_core`), which deliberately
    /// bypasses `is_evictable()` and re-implements only the non-pin half of
    /// its predicate (host RAM still satisfies "somewhere in the fast
    /// hierarchy"). Kept unrenamed per the ADR's OQ-B recommendation
    /// (rename buys clarity only, touches every pin site) — read this
    /// comment, not the identifier, for the current semantics.
    pub const PIN_GPU_RESIDENT: u32 = 2;
    /// Hard pin (`docs/architecture/adr-pin-device-only.md`): the entry must
    /// stay `Tier::Resident` — vetoes T1 (`demote_leaf_kv_to_host_core` /
    /// `demote_internal_kv_to_host_core`) IN ADDITION to T3/delete (which
    /// `PIN_GPU_RESIDENT` already vetoes via `is_evictable()`/
    /// `is_pinned_at_all()`). Never allowed on a `HostResident` entry
    /// (`pin_with_ttl`'s `PinMode::DeviceOnly` F3 gate rejects it with
    /// `NotResident`) — a caller must let the entry restore to `Resident`
    /// first, then pin. Written only by `pin_with_ttl(.., PinMode::DeviceOnly)`.
    pub const PIN_DEVICE_ONLY: u32 = 3;

    // Invariant relied on by `priority_immune`'s `>= PRIO_HIGH` check and by
    // `fetch_max` in `acquire_session_ref`: PRIO_* buckets must stay
    // numerically ordered by protection strength (higher = more protected).
    // Any future bucket (e.g. PRIO_MEDIUM) MUST be inserted at the correct
    // numeric rank, never appended above PRIO_HIGH's current value.
    pub const PRIO_NORMAL: u32 = 0;
    pub const PRIO_HIGH: u32 = 1;

    /// D12/OQ-3 PLACEHOLDER — TODO: tune via A/B.
    /// Absolute token depth, NOT normalised: max_ctx is unavailable at the
    /// cache layer (same constraint that forces `depth: 0.0` into
    /// `EvictCandidate`).
    pub const PRIORITY_IMMUNITY_MIN_TOKENS: usize = 1024;

    #[inline]
    pub fn is_gpu_pinned(&self) -> bool {
        self.pinned.load(Ordering::Relaxed) == Self::PIN_GPU_RESIDENT
    }

    /// True for a hard, device-only pin (`PIN_DEVICE_ONLY`) only — NOT for a
    /// soft `PIN_GPU_RESIDENT` pin. Consulted only by T1 (host-demote) cores,
    /// which must veto this and only this pin flavor (§5.3(c) still lets a
    /// soft pin through to host RAM).
    #[inline]
    pub fn is_device_only_pinned(&self) -> bool {
        self.pinned.load(Ordering::Relaxed) == Self::PIN_DEVICE_ONLY
    }

    /// True for either pin flavor — "protected from SSD eviction, resident
    /// somewhere in the fast hierarchy" per ADR `adr-host-kv-tier.md` §5.3(a).
    /// Every T3/delete-path veto that doesn't care WHICH kind of pin is
    /// active must call this, not `is_gpu_pinned()` (which now names only
    /// the soft-pin flavor specifically).
    #[inline]
    pub fn is_pinned_at_all(&self) -> bool {
        matches!(
            self.pinned.load(Ordering::Relaxed),
            Self::PIN_GPU_RESIDENT | Self::PIN_DEVICE_ONLY
        )
    }

    /// placement_hints: the `pinned` value an entry rewrite that used to
    /// force `PIN_NONE` (GDN strip, disk demote) must install: a live p3 hint
    /// ref keeps the soft pin (D16/D20), otherwise `PIN_NONE` as before.
    #[inline]
    pub fn pinned_after_rewrite(&self) -> u32 {
        if self.hint_p3_refs.load(Ordering::Relaxed) > 0 {
            Self::PIN_GPU_RESIDENT
        } else {
            Self::PIN_NONE
        }
    }

    /// Value-copy (atomics loaded Relaxed, matching every existing copy
    /// site). `PrefixEntry` can't derive Clone (holds atomics), so
    /// copy-construct sites use `..PrefixMeta::copy_of(&old.meta)` plus
    /// explicit overrides.
    ///
    /// `ref_count` is NOT copied: it starts at 0. A matcher's `unlock`
    /// decrements the `Arc` it captured at match time, never a replacement
    /// installed after it, so a copied count is a hold no unlock ever
    /// releases (the replacement never evicts, and an `insert` overwrite of
    /// it defers its block/GDN release to a holder that does not exist: the
    /// refs leak). The in-flight matcher stays protected by its node
    /// `lock_ref`, as at the restore sites that already start at 0.
    pub fn copy_of(src: &PrefixMeta) -> PrefixMeta {
        PrefixMeta {
            ref_count: AtomicU32::new(0),
            last_access: AtomicU64::new(src.last_access.load(Ordering::Relaxed)),
            kv_bytes: src.kv_bytes,
            gdn_bytes: src.gdn_bytes,
            kv_host_bytes: src.kv_host_bytes,
            gdn_host_bytes: src.gdn_host_bytes,
            pinned: AtomicU32::new(src.pinned.load(Ordering::Relaxed)),
            tier: src.tier,
            priority: AtomicU32::new(src.priority.load(Ordering::Relaxed)),
            session_ref: AtomicU32::new(src.session_ref.load(Ordering::Relaxed)),
            hint_p2_refs: AtomicU32::new(src.hint_p2_refs.load(Ordering::Relaxed)),
            hint_p3_refs: AtomicU32::new(src.hint_p3_refs.load(Ordering::Relaxed)),
            hint_gen: AtomicU64::new(src.hint_gen.load(Ordering::Relaxed)),
            // Issue #1468: deliberately NOT copied — `orphaned` is a property
            // of one detached entry instance's pending release duty, never of
            // a freshly constructed replacement entry.
            orphaned: AtomicBool::new(false),
        }
    }
}

/// D4/OQ-6: fixed constant, default 1 — the only value behaviour-neutral
/// against today's head-of-chain-only pick. Larger values are a tuning
/// exercise under OQ-3.
pub const GDN_PRIORITY_SAMPLE_WINDOW: usize = 1;

/// D4: the in-window eviction winner tracked by `evict_one_gdn_from_chain` —
/// `(node_uid, node, full token path, is_leaf, priority)`. Named to keep the
/// selection loop readable (and clippy's `type_complexity` quiet).
type GdnEvictWinner = (
    crate::mamba_lru::NodeId,
    Arc<RwLock<RadixNode>>,
    Vec<TokenId>,
    bool,
    u32,
    // WP4a: the entry holds a pinned GDN position (leaf: strip, never remove).
    bool,
);

/// D12: a candidate is immune from selection only when BOTH its priority is
/// `PRIO_HIGH` (or above) AND its token depth clears the (currently fixed,
/// OQ-3) threshold. Depth-gating means priority alone on a shallow node is a
/// no-op (D9 neutrality for the common case). A candidate with no entry
/// (a tombstone) is never immune.
#[inline]
fn priority_immune(priority: u32, token_len: usize) -> bool {
    priority >= PrefixMeta::PRIO_HIGH && token_len >= PrefixMeta::PRIORITY_IMMUNITY_MIN_TOKENS
}

/// Outcome of `release_session_ref`. Only `ReleasedLast` authorizes a
/// caller to unpin or demote the path — any other outcome means another
/// session may still be relying on this path's pin/tier state, and a
/// caller that unpins/demotes anyway violates the "shared prefix nodes are
/// only unreferenced, never force-freed" contract (session-aware-cache-
/// lifecycle.md's `release_session` verb).
///
/// CAVEAT (red-team F1, not fixed by this type, must be understood by any
/// caller): `ReleasedLast` is a POINT-IN-TIME OBSERVATION, not a durable
/// proof of sole ownership. The insert-overwrite re-finalize drift
/// documented on `NoRefHeld` below can zero a shared prefix node's
/// `session_ref` while OTHER sessions' registry-side bookkeeping still
/// lists the path as theirs; if one of those sessions later re-acquires
/// and then releases, that release can observe a 1->0 transition and
/// report `ReleasedLast` even though a different session still believes
/// it holds this path. A caller that unpins/demotes on `ReleasedLast`
/// alone is therefore not fully protected against the drift — only
/// against ordinary concurrent acquire/release traffic that never hits
/// this drift. This is a known, pre-existing consequence of `session_ref`
/// being reset by entry-overwrite (see the `NoRefHeld` note and
/// `pin_with_ttl`'s own drift note), not a new race introduced here;
/// closing it fully would require the pin/tier dimension to carry its own
/// refcount independent of `session_ref`. Not attempted in this commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseRefOutcome {
    /// No exact-match entry at `tokens` (the former bare `false`).
    NotFound,
    /// An entry exists but `session_ref` was already 0 — nothing was
    /// decremented, and priority is deliberately NOT reset (the reset is
    /// gated on an ACTUAL decrement observing 1->0, not merely "count is
    /// now 0"). Reachable via the documented insert-overwrite re-finalize
    /// drift (see `pin_with_ttl`'s own doc note on the same drift pattern) —
    /// a fresh `PrefixEntry` installed at the same path zeroes `PrefixMeta`
    /// while a session's registry-side bookkeeping still lists the path.
    NoRefHeld,
    /// Decremented; at least one other session's ref remains live.
    /// Priority is NOT reset.
    Released,
    /// Decremented the LAST ref (count went 1->0); priority reset to
    /// `PRIO_NORMAL`, matching the existing OQ-1 semantics.
    ReleasedLast,
}

/// placement_hints (C-RADIX): outcome of `RadixTree::acquire_path_refs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathRefOutcome {
    /// Refs taken on `nodes` entry-bearing nodes of the path.
    Applied { nodes: usize },
    /// p3 only: a path node's pin was refused by the pin budget. Every ref
    /// this call took was rolled back; nothing changed.
    OverBudget {
        requested: usize,
        pinned: usize,
        budget: usize,
    },
    /// The token path does not resolve to an entry-bearing node (or the
    /// path-end entry cannot be pinned). Nothing changed.
    NotFound,
    /// p3 only: a path node (any position) whose entry exists could not be
    /// pinned (e.g. not resident); every ref this call took was rolled back.
    NotPinnable,
}

/// placement_hints (C-RADIX): what `RadixTree::release_path_refs` did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReleasePathReport {
    /// Entry-bearing path nodes visited.
    pub nodes: usize,
    /// Nodes (leaves) whose KV and GDN were released now.
    pub freed: usize,
    /// Internal nodes whose GDN snapshot was stripped now (KV kept).
    pub gdn_stripped: usize,
    /// Internal nodes whose GDN strip was queued for the device-op thread
    /// instead of run now (issue 507: the strip copies the snapshot to host,
    /// and a GPU copy must not be issued off that thread). Not counted in
    /// `gdn_stripped`: the strip happens at the driver's next drain, and it
    /// re-checks eligibility there and skips the node when a hint holder
    /// (session ref or tier-2 hint), a running request's ref or a pin holds it
    /// again, or when it is now a leaf or has no slots.
    pub gdn_strip_deferred: usize,
    /// Nodes kept because another holder (ref, pin, running request) or a
    /// failed removal remains.
    pub shared_kept: usize,
}

/// SGLang-aligned radix entry (C.3b rewrite, 2026-05-07).
///
/// The entry holds references into engine-owned pools — **never serialized
/// bytes of live KV state**. Two pools contribute:
///
/// - `block_refs`: per-FA-layer `Vec<BlockId>` into `laiath-cache::BlockPool`,
///   covering the first `page_size * block_refs[l].len()` tokens of the
///   prefix. Inner lengths are equal across layers. Matches SGLang
///   `TreeNode.value: torch.Tensor` semantics (pool indices, not tensors).
///
/// - `gdn_slot_ids`: per-GDN-layer `GdnSlotId` into the engine-side
///   `GdnStatePool` (SGLang `MambaPool` equivalent). One slot per GDN
///   layer holds the recurrent + conv1d state at the prefix boundary.
///   Empty iff the model has no GDN layers.
///
/// On insert, the creator is responsible for having called `inc_ref` /
/// `alloc` / `fork_from` on the referenced pools so this entry owns its
/// refcount contributions. On eviction, `RadixTree` drops the entry and
/// the pools' `dec_ref` paths reclaim the slots / blocks.
///
/// Supersedes the prior `session_snapshot: Vec<u8>` donor-copy design.
pub struct PrefixEntry {
    pub token_len: usize,
    pub meta: PrefixMeta,

    /// Per-FA-layer block ids into `BlockPool`. `block_refs[fa_layer_rank]`
    /// is the ordered block sequence covering tokens
    /// `[0, page_size * block_refs[fa_layer_rank].len())`.
    /// Inner `Vec` lengths MUST be equal across layers. Empty outer `Vec`
    /// is only valid for FA-free models (no FA layers), otherwise an
    /// invariant violation.
    pub block_refs: Vec<Vec<BlockId>>,

    /// Sparse GDN-state snapshots taken during the session that produced
    /// this entry. Each `(pos, slot)` pair means "slot holds a snapshot
    /// of all GDN layer states AFTER processing tokens[0..pos]". `pos` is
    /// always a multiple of `snapshot_interval` (typically 256) and
    /// strictly increasing. Empty iff the model has no GDN layers OR the
    /// session terminated before any snapshot boundary was crossed.
    ///
    /// On radix hit at aligned_matched_len M, the caller picks the
    /// largest `pos <= M` snapshot, d2d-copies its state into a fresh
    /// live-session slot, sets `session.pos = pos`, and runs
    /// `prefill_from_pos(tokens[pos..prompt_len])` — the replay window
    /// `[pos, M)` regenerates FA KV bytes that match what's already in
    /// block_refs (deterministic overwrite) and GDN advances correctly
    /// from the loaded snapshot.
    pub gdn_slot_ids: Vec<(usize, GdnSlotId)>,

    /// Tokens per block. MUST equal `BlockPool.tokens_per_block`.
    pub page_size: u32,

    /// Phase 2.7-a (ADR-12 Q2) — `true` iff the session that produced
    /// this entry was MTP-enabled and wrote KV into BOTH pools
    /// (`shared_fa_pool` + `shared_mtp_pool`). ADR-12 Q1 dual-pool is
    /// index-aliased on `BlockId` — the same id is allocated once in
    /// the shared `BlockPool` but may have TWO pool-side references
    /// (one FA, one MTP) when `mtp_filled=true`. Eviction MUST release
    /// both (via the `BlockReleaseCallback`'s `mtp_filled` param).
    ///
    /// DSpark radix (opt-in `LAIATH_DSPARK_RADIX=1`): pool id 1 holds the DSpark DRAFT
    /// KV (draft layers, draft stride) instead of an MTP head's KV, and `true` means the
    /// session filled both pools; the two uses are exclusive (MTP present refuses the switch).
    ///
    /// Pre-MTP construction sites (AR-only finalize, bench paths, unit
    /// tests) pass `false` — preserves byte-identicality with the
    /// pre-P2.7-a schema (single-pool release).
    ///
    /// `handle_open` uses the pair `(caller_is_mtp, entry.mtp_filled)`
    /// to pick the radix-hit routing (full reuse / MTP-replay fallback
    /// / AR-only). See PRD Row 3 and parent synthesis Round-4 Q1-Q5.
    pub mtp_filled: bool,

    // ===== Offload interface sockets (pool-redesign §2.1) =====
    // Task 1 lays these fields with inert defaults (no logic reads or writes
    // them yet); Task 2 (GDN spill) / Task 3 (KV spill) fill them. Laid here,
    // in this behavior-neutral rewrite, so the 35-dependency `PrefixEntry`
    // schema is extended ONCE rather than mutated under each offload task.
    /// GDN snapshots spilled to NVMe: `(snap_pos, DiskId)`. Empty in Task 1.
    /// Task 2 records a pair here when `evict_one_gdn_from_chain` spills a
    /// cold snapshot; `match_prefix` restores from it (pool-redesign §7.2).
    pub gdn_disk_ids: Vec<(usize, DiskId)>,
    /// Host-RAM-spilled GDN snapshots (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §3.4): `(snap_pos, HostBlobId)`.
    /// A third parallel vec, NOT a `Tier` — GDN has no `Tier` field at all;
    /// per-position residency is sparse presence across `gdn_slot_ids` /
    /// `gdn_host_ids` / `gdn_disk_ids` (mutually exclusive with
    /// `gdn_slot_ids` per-position; may coexist with `gdn_disk_ids`, mirroring
    /// INV-H2). Empty always in Wave 1 (no producer yet).
    pub gdn_host_ids: Vec<(usize, HostBlobId)>,
    /// NVMe object id for this entry's spilled KV blocks (Task 3). `None` in
    /// Task 1 (KV is always resident).
    pub kv_disk_id: Option<DiskId>,
    /// Host-RAM object id for this entry's spilled KV blocks (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §3.2, INV-H1). `None` in
    /// Wave 1 (no producer yet); Wave 3 populates it on host spill.
    pub kv_host_id: Option<HostBlobId>,
    /// D15a — SWA window locator index (INV-SW-1): for any entry `e`,
    /// `e.swa_window_ids` non-empty IMPLIES `e.kv_disk_id` names a
    /// `DiskKind::KvSwaWindow` object — one direction only, not a
    /// biconditional. The reverse does NOT hold: `reinsert_ondisk` (the
    /// restore-from-disk-manifest path) always sets `swa_window_ids` to
    /// empty regardless of the rehydrated `kv_disk_id`'s real `DiskKind`,
    /// because a restored manifest entry has no cheap way to know that kind
    /// without a new `DiskBackingStore::object_kind(id)` accessor (D15b,
    /// deferred — see the design doc's D15 section). So an empty
    /// `swa_window_ids` does NOT prove `kv_disk_id` is not a window object;
    /// it may simply be a post-restart entry D15a hasn't re-indexed yet.
    /// When non-empty it contains exactly one
    /// pair `(boundary_token_count, SwaWindowId(kv_disk_id.0))`. The `usize`
    /// key is the full root-to-node path length (== the boundary a reuse
    /// would replay from), NOT necessarily `entry.token_len` (they coincide
    /// for every path that publishes a window today, but the object is
    /// content-addressed on the full path while `token_len` can be capped
    /// independently). Kept as a `Vec` (not `Option`) per the design doc's
    /// D10 commitment to the shape, even though under this invariant it is
    /// always length 0 or 1 today — do not write code that assumes more than
    /// one element is reachable. No dedup logic is needed here (unlike
    /// `gdn_disk_ids`' dedup): this field is non-owning, so duplicate/stale
    /// entries can't cause an over-release the way GDN's slot-id forwarding
    /// can.
    pub swa_window_ids: Vec<(usize, SwaWindowId)>,
    /// Per-block MTP-pool BlockIds (ADR-12 index-aliased to FA's layout). Task
    /// 1 leaves this empty; Task 3 populates it so MTP KV spills/restores
    /// alongside FA in the same `.kv` object (pool-redesign §1.3 / §7.3).
    pub mtp_block_refs: Vec<BlockId>,
}

impl PrefixEntry {
    /// Total footprint for radix total-budget accounting.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.meta.kv_bytes + self.meta.gdn_bytes + self.meta.kv_host_bytes + self.meta.gdn_host_bytes
    }
}

/// Every `HostBlobId` a `PrefixEntry` currently owns (KV + all GDN
/// positions), for release at any reclaim path. Single choke point so a
/// newly-added `*_host_ids` field can never be missed at a release site
/// again — this is the third consecutive audit round to find exactly that
/// miss (see `docs/architecture/adr-host-kv-tier.md`).
fn host_ids_of_entry(entry: &PrefixEntry) -> Vec<HostBlobId> {
    let mut ids: Vec<HostBlobId> = entry.gdn_host_ids.iter().map(|(_, h)| *h).collect();
    if let Some(kv) = entry.kv_host_id {
        ids.push(kv);
    }
    ids
}

pub struct RadixNode {
    pub tokens: Vec<TokenId>,
    pub entry: Option<Arc<PrefixEntry>>,
    pub children: HashMap<TokenId, Arc<RwLock<RadixNode>>>,
    pub lock_ref: AtomicU32,
    pub last_access: AtomicU64,
    pub hit_count: AtomicU64,
    /// Wave 5 (ADR `docs/architecture/adr-host-kv-tier.md` §7.3) — logical
    /// clock tick at which this node's GDN ladder last had a snapshot
    /// restored onto it (host or disk sourced), 0 if never. Node-granular
    /// (not per-position) because GDN eviction candidates in
    /// `evict_one_gdn_from_chain` / `demote_coldest_host_gdn_to_disk` are
    /// scored per-NODE, not per-snapshot-position. Feeds
    /// `EvictCandidate::restored_at` so `DefaultSlruPolicy`'s
    /// `min_residency_ticks` anti-thrash can actually fire for GDN (it was
    /// previously always-0/inert — every caller synthesized `restored_at:
    /// 0`). Set only by `record_restored_gdn_slot` (the recorded restore
    /// path); the mc=1 `..._unrecorded` restore variant never touches the
    /// tree at all, so it has no node to mark.
    pub gdn_restored_at: AtomicU64,
    /// INV-SYNC flag (pool-redesign §2.1 / §5.5 / D-5): `true` iff this node
    /// is currently linked in `RadixTree.mamba_lru`. Maintained == (entry
    /// present with non-empty `gdn_slot_ids`). The doubly-linked pointers
    /// themselves live in the tree's single `Mutex<MambaLruList>` (D-5: keeps
    /// INV-ORDER node→chain, no neighbour-node locking); this node-local flag
    /// only drives the push-vs-move decision and the debug-assert check.
    pub in_mamba_lru: bool,
    /// Monotonic unique identity for `mamba_lru` chain membership (D-5 fix,
    /// 2026-06-06). REPLACES the original `Arc::as_ptr` address scheme, which
    /// had an ABA bug: a freed node's address is reused by a fresh `Arc`, so a
    /// stale chain entry could collide with a new node's id under concurrent
    /// insert/evict (caught by the A-V8 concurrency test). A never-reused
    /// monotonic id eliminates the collision.
    pub node_uid: u64,
}

/// Global monotonic source for `RadixNode.node_uid` (D-5 ABA fix). Never wraps
/// in practice (u64 at any realistic node-creation rate).
static NODE_UID_COUNTER: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_node_uid() -> u64 {
    NODE_UID_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Global source for `PrefixMeta.hint_gen` (starts at 1; 0 = never held).
static NEXT_HINT_GEN: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
thread_local! {
    /// test-only: forces a rewrite into the window between an acquire's stamp and its
    /// increments (called in
    /// `acquire_path_refs_held` after a node's guarded block, before the p3 pin).
    static ACQUIRE_STEP_HOOK: std::cell::Cell<Option<StepHook>> =
        const { std::cell::Cell::new(None) };
    /// test-only: forces a rewrite into the window between a release's gen check and its
    /// decrements (called in
    /// `release_path_refs_held` after a matched node's guarded block, before
    /// `release_hint_pin`).
    static RELEASE_STEP_HOOK: std::cell::Cell<Option<StepHook>> =
        const { std::cell::Cell::new(None) };
}

#[inline]
fn next_hint_gen() -> u64 {
    NEXT_HINT_GEN.fetch_add(1, Ordering::Relaxed)
}

/// Per entry-bearing path node a plan took refs on, root first:
/// `(prefix token length, hint_gen)`.
pub type PathHold = Vec<(usize, u64)>;

impl RadixNode {
    fn new_root() -> Self {
        Self {
            tokens: Vec::new(),
            entry: None,
            children: HashMap::new(),
            lock_ref: AtomicU32::new(0),
            last_access: AtomicU64::new(0),
            hit_count: AtomicU64::new(0),
            gdn_restored_at: AtomicU64::new(0),
            in_mamba_lru: false,
            node_uid: next_node_uid(),
        }
    }

    fn new_leaf(tokens: Vec<TokenId>, entry: Option<Arc<PrefixEntry>>, clock: u64) -> Self {
        Self {
            tokens,
            entry,
            children: HashMap::new(),
            lock_ref: AtomicU32::new(0),
            last_access: AtomicU64::new(clock),
            hit_count: AtomicU64::new(0),
            gdn_restored_at: AtomicU64::new(0),
            in_mamba_lru: false,
            node_uid: next_node_uid(),
        }
    }

    /// Test-only bare leaf for `mamba_lru` chain unit tests (no entry).
    #[cfg(test)]
    pub fn new_leaf_for_test() -> Self {
        Self::new_leaf(Vec::new(), None, 0)
    }

    fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// D1: the pin half of this gate vetoes `PIN_GPU_RESIDENT` AND
    /// `PIN_DEVICE_ONLY` (`!e.meta.is_pinned_at_all()`,
    /// docs/architecture/adr-pin-device-only.md §2 — this function WAS
    /// edited by that ADR, switching from the soft-pin-only
    /// `is_gpu_pinned()`). `PIN_NO_DELETE` is deliberately evictable here,
    /// because every *demote* outcome (`strip_gdn_from_node`,
    /// `demote_leaf_kv_to_disk`, `demote_internal_kv_to_disk`) keeps the
    /// node and its KV while giving up GPU residency — exactly what
    /// `NoDelete` permits.
    ///
    /// **Host tier T1 divergence (ADR `docs/architecture/adr-host-kv-tier.md`
    /// §5.3(c), Wave 4):** `demote_leaf_kv_to_host_core` (T1,
    /// `Resident`/`Backed -> HostResident`) does NOT call `is_evictable()` —
    /// it re-implements only the non-pin half (`lock_ref == 0 && ref_count ==
    /// 0`) so that a `PIN_GPU_RESIDENT` entry CAN be host-demoted (host RAM
    /// still satisfies the pin's "somewhere in the fast hierarchy" contract),
    /// while separately, explicitly vetoing `PIN_DEVICE_ONLY` (which must
    /// NOT be let through T1 — `adr-pin-device-only.md` §3). `is_evictable()`
    /// itself still vetoes BOTH pin flavors for every path that calls it,
    /// including T3 (`demote_coldest_host_kv_to_disk`, `HostResident ->
    /// OnDisk`) and every delete path — T1 is the one deliberate,
    /// single-transition, single-pin-flavor exception, not a change to this
    /// function's own veto scope.
    ///
    /// TODO(D2) — this wave's D2 commit (`RadixTree::pin_with_ttl`/`unpin`/
    /// `expire_pins`) has now landed, but it only ever writes
    /// `PIN_GPU_RESIDENT` (never `PIN_NO_DELETE`) — same as `set_pinned`.
    /// So the two consequences below are still NOT handled, and remain
    /// unreachable today because nothing writes `PIN_NO_DELETE` at all.
    /// Whoever adds the first writer of `1` owns both:
    ///  1. **Delete paths are not vetoed.** A `NoDelete` leaf is collected
    ///     by `collect_evictable_leaves` (or its inline sibling) and can
    ///     reach a delete with no `EvictCandidate`/policy check in between:
    ///     `evict_one_gdn_from_chain`'s demote-else-`remove_leaf` fallback;
    ///     `evict_one_lru` (`FaBlocks`/`AnyEvictable`) → `remove_leaf`, gated
    ///     only on `is_evictable()`; and `evict_one_lru_inline` →
    ///     `remove_leaf_inline`, **the production KV-pressure eviction
    ///     path** (`cache.rs:668,722`), also gated only on `is_evictable()`.
    ///     With no KV spill hook installed (offload off) demote always
    ///     declines, so on the latter two paths delete is the *only*
    ///     outcome — they have no policy hook to hang a guard on today, so
    ///     D2 likely needs the guard in `is_evictable()`/`remove_leaf`/
    ///     `remove_leaf_inline` directly, not just at the one `EvictCandidate`
    ///     site below.
    ///  2. **The pin state does not survive a demote.** The entry-rewrite
    ///     sites in `strip_gdn_from_node` / `demote_*_kv_to_disk` reset
    ///     `meta.pinned` to `PIN_NONE` (pre-existing behaviour, preserved
    ///     by D7), so one demote silently downgrades `NoDelete` → `None`
    ///     and the node becomes freely deletable afterwards. Either carry
    ///     the pin through those copies or make D2's pin registry the
    ///     source of truth.
    fn is_evictable(&self) -> bool {
        self.lock_ref.load(Ordering::Relaxed) == 0
            && self.entry.as_ref().is_none_or(|e| {
                e.meta.ref_count.load(Ordering::Relaxed) == 0
                    && !e.meta.is_pinned_at_all()
                    && e.meta.hint_p3_refs.load(Ordering::Relaxed) == 0
            })
    }

    /// R17 (D3) strip scope: GDN snapshot strip may take an internal node's
    /// GDN slots even while `lock_ref > 0` (an on-path ancestor of a matched
    /// entry), but never the matched entry itself (`ref_count > 0`), a pinned
    /// node, or a leaf. Strip keeps KV and never writes `lock_ref`.
    fn is_gdn_strippable(&self) -> bool {
        !self.children.is_empty()
            && self.entry.as_ref().is_some_and(|e| {
                e.meta.ref_count.load(Ordering::Relaxed) == 0
                    && !e.meta.is_pinned_at_all()
                    && e.meta.hint_p3_refs.load(Ordering::Relaxed) == 0
            })
    }
}

pub struct RadixTree {
    root: Arc<RwLock<RadixNode>>,
    /// Byte accounting — kept for observability (`RadixMetrics`,
    /// `laiath_radix_tree_memory_bytes`). FR-4 2026-05-13: these gauges
    /// no longer drive eviction decisions. Pool capacity (BlockPool /
    /// GdnStatePool free-list ceiling) is the real constraint; reactive
    /// `evict_one_lru` fires on pool-alloc failure.
    pub total_bytes: AtomicUsize,
    pub kv_bytes: AtomicUsize,
    pub gdn_bytes: AtomicUsize,
    clock: AtomicU64,
    pub prefix_hits: AtomicU64,
    pub prefix_misses: AtomicU64,
    pub donor_copies: AtomicU64,
    /// Issue #520 (caliber A — count by ACTUAL KV reuse). These four
    /// atomics back the `/v1/stats` `radix_cache` block. They are
    /// DELIBERATELY distinct from the raw `prefix_hits`/`prefix_misses`
    /// above (which count a "hollow hit" — `best_entry==Some` but
    /// `aligned_matched_len==0`, zero blocks reused — as a hit). The
    /// caliber-A counters route a hollow hit to `prefix_match_misses`.
    ///
    /// - `prefix_match_hits`: the ENTIRE query prompt was found in the tree
    ///   (`best_matched_len == prompt_len`) and ≥1 aligned block reused. The
    ///   inherent sub-page tail (`aligned_matched_len < prompt_len`) does NOT
    ///   demote a full match — else `hit_rate` reads ~0 during real reuse.
    /// - `prefix_match_partial`: a shared prefix matched then the prompt
    ///   diverged (`0 < best_matched_len < prompt_len`), ≥1 block reused.
    /// - `prefix_match_misses`: no tree match OR hollow hit (0 blocks).
    ///
    /// #hits and #partial are mutually exclusive ⇒ `hit_rate ≤ 1`.
    pub prefix_match_hits: AtomicU64,
    pub prefix_match_partial: AtomicU64,
    pub prefix_match_misses: AtomicU64,
    /// Issue #520 metric #8 — cumulative KV-cache bytes saved by prefix
    /// reuse. Derived from the count of ACTUALLY-reused aligned blocks ×
    /// bytes-per-block at the hit site (NOT `donor_copies`, which counts
    /// hollow hits as saves). A hollow hit adds 0.
    pub kv_memory_saved: AtomicU64,
    /// Issue #520 metric #9 — cumulative resource-bearing leaf evictions.
    /// Bumped in BOTH `remove_leaf` and `remove_leaf_inline` (the
    /// pool-pressure path), only when `freed_bytes > 0`; NEVER on
    /// tombstone reclaim (which frees no pool resource).
    pub evictions: AtomicU64,
    /// Issue #520 metric #10 — a DEFENSIVE always-0 counter that proves
    /// the lock-ref eviction invariant. `evict_one_lru` returns false on
    /// a locked leaf and no path proceeds past a lock, so this is
    /// structurally 0; a non-zero value signals a correctness violation.
    pub lock_ref_violations: AtomicU64,
    /// S6 (2026-05-07): called on eviction with the evicted entry's
    /// deduped block ids so the caller can `BlockPool.free` them.
    /// `None` disables block release (leaks refcounts — dev default;
    /// production engines MUST install this hook).
    block_release: std::sync::Mutex<Option<BlockReleaseCallback>>,
    /// S6: paired GDN slot release hook. See `block_release`.
    gdn_release: std::sync::Mutex<Option<GdnReleaseCallback>>,
    /// NVMe offload — spill a GDN snapshot to disk (pool-redesign §5.3/§C7).
    /// `None` disables spill (cold snapshots just drop). Installed by L4.
    /// F-1 fix (same rationale as `kv_spill` below): stored as `Arc<..>` so
    /// `maybe_spill_gdn` can clone the callback out and drop the guard before
    /// invoking it — the hook does a per-slot GPU→host copy, and it is
    /// reachable both from the demote-worker thread and from the driver
    /// thread's inline eviction path (which holds `coord`).
    gdn_spill: std::sync::Mutex<Option<std::sync::Arc<GdnSpillCallback>>>,
    /// NVMe offload — spill a KV object (a non-active leaf's FA blocks) to disk
    /// (pool-redesign §5.2/§C7). `None` disables KV spill (leaves just delete on
    /// FA pressure, today's behaviour). Installed by L4.
    /// F-1 fix: stored as `Arc<..>` (not bare `Box<..>`) so the invocation
    /// sites below can clone the callback out from under the lock and drop
    /// the guard BEFORE calling it — the demote-worker thread and the driver
    /// thread's own inline eviction path both take this lock, and the driver
    /// holds `coord` while doing so, so the callback (blocking NVMe I/O) must
    /// never run while this mutex is held.
    kv_spill: std::sync::Mutex<Option<std::sync::Arc<KvSpillCallback>>>,
    /// Host-RAM tier (ADR §3.3/§8 Wave 3) — spill a KV object (or KV
    /// SWA-window object) to pinned host RAM. `None` disables T1 host-spill
    /// entirely (the single most important byte-identicality lever: every
    /// host path is inert when this is unset, and every existing caller falls
    /// through to the unchanged direct disk-demote edge). Installed by L4.
    /// Same `Arc<..>`-clone-out-then-drop-lock discipline as `kv_spill` — the
    /// host copy can be a multi-GB pinned d2h and must never run while this
    /// mutex is held.
    kv_host_spill: std::sync::Mutex<Option<std::sync::Arc<KvHostSpillCallback>>>,
    /// True when the KV pool is an SWA pool (ring slabs per SWA layer): the
    /// plain-FA host demote gathers by FA block id and is invalid there, so
    /// it declines (caller falls to the SWA-aware disk demote). The
    /// window-only flavor stays allowed.
    kv_host_demote_swa_pool: AtomicBool,
    /// Host-RAM tier — release a host-resident blob (see `HostReleaseCallback`).
    /// MUST be installed whenever `kv_host_spill` is, or reclaimed entries leak
    /// their host blobs (mirrors `disk_release`'s contract).
    host_release: std::sync::Mutex<Option<std::sync::Arc<HostReleaseCallback>>>,
    /// Host-RAM tier T3 (ADR §5.2/§8 Wave 4) — migrate a host-resident KV
    /// blob's bytes to disk when `demote_coldest_host_kv_to_disk` picks a
    /// victim with no surviving `kv_disk_id`. `None` disables the real-write
    /// half of T3 (the free-metadata-flip case, `kv_disk_id.is_some()`,
    /// needs no hook and still works). Installed by L4 alongside
    /// `kv_host_spill`/`host_release`. Same `Arc<..>`-clone-out-then-drop-
    /// lock discipline as the other slow-I/O hooks — the write can be a
    /// multi-GB NVMe write and must never run while this mutex is held.
    host_kv_to_disk: std::sync::Mutex<Option<std::sync::Arc<HostKvToDiskCallback>>>,
    /// Declined internal path and the host bytes freed for it by
    /// `reclaim_lru_host_router_inline` since the last eviction that freed
    /// GPU blocks (caps the reclaim at twice the node's `kv_bytes`).
    host_reclaim_credit: std::sync::Mutex<Option<(Vec<TokenId>, usize)>>,
    /// G-2 fix side-table: which `HostKvBlobKind` each currently-live
    /// `kv_host_id.0` names. Populated in `demote_leaf_kv_to_host_core` right
    /// after a successful T1 spill (from the `swa_window_only` flag that
    /// call already carries); consulted by `demote_coldest_host_kv_to_disk`
    /// (T3) so it can tell `HostKvToDiskCallback` the correct kind instead of
    /// guessing; entries removed in `fire_host_release` (the single choke
    /// point every reclaim path already routes through), so this table can
    /// never outlive the `kv_host_id` it describes. Deliberately NOT a new
    /// `PrefixEntry` field — only T3 needs this fact, so a side-table avoids
    /// widening the ~18-site `PrefixEntry` schema for it.
    host_kv_blob_kind: std::sync::Mutex<HashMap<u64, HostKvBlobKind>>,
    /// Host-RAM tier (ADR §3.4/§6.6/§8 Wave 5) — spill a GDN snapshot to
    /// pinned host RAM (sibling of `gdn_spill`, the disk hook). `None`
    /// disables T1 GDN host-spill entirely — every caller falls through to
    /// the unchanged direct disk-spill edge (`maybe_spill_gdn`). Installed by
    /// L4. Same `Arc<..>`-clone-out-then-drop-lock discipline as `gdn_spill`.
    gdn_host_spill: std::sync::Mutex<Option<std::sync::Arc<GdnHostSpillCallback>>>,
    /// Host-RAM tier T3 (ADR §5.2/§8 Wave 5) — migrate a host-resident GDN
    /// snapshot's bytes to disk when `demote_coldest_host_gdn_to_disk` picks
    /// a victim position with no surviving `gdn_disk_ids` entry. `None`
    /// disables the real-write half of T3 (the free-metadata-flip case,
    /// `gdn_disk_ids` already covering the position, needs no hook and still
    /// works). Installed by L4 alongside `gdn_host_spill`/`host_release`.
    host_gdn_to_disk: std::sync::Mutex<Option<std::sync::Arc<HostGdnToDiskCallback>>>,
    /// NVMe offload — event-gated free (REVISED DESIGN principle 3). Fired in
    /// the `Backed→OnDisk` demote path right before the blocks are freed, to
    /// block until any in-flight zero-copy spill READING those blocks finishes.
    /// `None` disables (no wait — safe only when no zero-copy spill is active).
    /// Installed by L4 alongside `kv_spill`.
    /// F-1 fix: same `Arc<..>`-for-clone-out-then-drop-lock rationale as
    /// `kv_spill` above.
    kv_spill_wait: std::sync::Mutex<Option<std::sync::Arc<KvSpillWaitCallback>>>,
    /// NVMe offload — unlink on-disk objects when their entry is reclaimed
    /// (pool-redesign §7.5). `None` disables (no-op; only safe when no spill
    /// hook is installed). Installed by L4 alongside `gdn_spill`.
    /// F-1 fix (same rationale as `kv_spill`): stored as `Arc<..>` so
    /// `fire_disk_release` can clone the callback out and drop the guard
    /// before invoking it — the L4 closure runs `enqueue_unlink`, which
    /// appends a manifest record and `sync_data`s it (an fsync), and this is
    /// reachable both from the demote-worker thread and from the driver
    /// thread's inline eviction path (which holds `coord`).
    disk_release: std::sync::Mutex<Option<std::sync::Arc<DiskReleaseCallback>>>,
    /// Cross-restart persistence — record a node's disk membership into the L4
    /// durable manifest whenever an entry becomes `tier=OnDisk` (KV demote). The
    /// L4 closure appends a `NODR` record so a fresh process can reinsert the
    /// node on rehydrate. `None` disables (no manifest). Installed by L4.
    /// F-1 fix (same rationale as `kv_spill`): stored as `Arc<..>` so
    /// `fire_manifest_node` can clone the callback out and drop the guard
    /// before invoking it — the L4 closure appends a `NODR` record and
    /// `sync_data`s it (an fsync).
    manifest_node: std::sync::Mutex<Option<std::sync::Arc<ManifestNodeCallback>>>,
    /// W4 — GDN spill trigger policy. `LAIATH_GDN_SPILL_POLICY`. Default
    /// `WriteThrough` (hit≥1): GDN snapshots are sparse (≤BOUNDARY_CAP=4 of a
    /// 32K context) and their loss costs a multi-layer recurrent REPLAY (can be
    /// seconds), so back them up aggressively.
    gdn_spill_policy: SpillPolicy,
    /// W4 — KV spill trigger policy. `LAIATH_KV_SPILL_POLICY`. Default
    /// `WriteThroughSelective{2}`: KV is dense; its loss only costs one missed
    /// zero-copy restore (no recompute), so spill selectively to save I/O.
    kv_spill_policy: SpillPolicy,
    /// 2026-05-25 — In-flight prefix reservations. Maps a monotonic seq id
    /// to its prompt-token key (the exact key a session would `insert` at
    /// finalize). Keyed by seq so byte-identical prompts each hold their own
    /// reservation (CL14: an identical concurrent follower must defer too). A session that took a cold/shallow lookup at
    /// `handle_open` registers itself here so concurrent peers with
    /// substantial prefix-overlap can detect them and defer their own
    /// prefill until the leader's `insert` lands. Single-driver-thread
    /// engines do NOT need a Condvar — the driver loop's tick rate is
    /// the natural pacing and a peer simply skips its prefill action
    /// for one tick when a smaller-seq leader is still pending.
    pending: Mutex<HashMap<u64, Vec<TokenId>>>,
    /// Monotonic sequence counter for `reserve_for_insert`. The slot
    /// with the SMALLEST seq among any overlapping-prefix peer group
    /// is the leader (never sees a smaller-seq peer → never defers →
    /// runs cold prefill → inserts → wakes followers via the natural
    /// re-lookup on the next driver tick).
    pending_next_seq: AtomicU64,
    /// Independent GDN-eviction LRU (pool-redesign §2.1 / §5.3 / D-5). Links a
    /// node iff its entry has non-empty `gdn_slot_ids`. GDN-pressure eviction
    /// pops the coldest live node from the head in O(1). Single `Mutex` holds
    /// the whole list (prev/next/head/tail) so splicing never locks neighbour
    /// nodes — preserves INV-ORDER (node lock → this chain lock, never
    /// reverse). The per-node `in_mamba_lru` flag mirrors membership.
    mamba_lru: Mutex<crate::mamba_lru::MambaLruList>,
    /// GDN eviction scoring strategy (pool-redesign §5.1, injectable). KV pool
    /// gets its own instance in Task 3; only GDN is wired in Task 1.
    gdn_evict_policy: Box<dyn crate::eviction_policy::EvictionPolicy>,
    /// KV eviction scoring strategy (pool-redesign §5.1 / D5, injectable).
    /// Defaults to `RawLruPolicy` (pure LRU, never protects) — deliberately
    /// NOT read from `LAIATH_EVICT_PROTECT_THRESHOLD` or any other env var:
    /// that var is for `gdn_evict_policy` only, and letting it also affect
    /// KV would silently change KV eviction behavior for any deployment that
    /// already sets it, breaking the D9 bit-for-bit regression gate.
    kv_evict_policy: Box<dyn crate::eviction_policy::EvictionPolicy>,
    /// KV/GDN eviction coupling mode (pool-redesign §5.0). `Independent`
    /// default; the flow branches on it (BundledLeaf reserved, §C8).
    evict_coupling: crate::eviction_policy::EvictCoupling,
    /// D4: number of in-window candidates `evict_one_gdn_from_chain` inspects
    /// per retry round before picking a winner by priority (see
    /// `GDN_PRIORITY_SAMPLE_WINDOW` doc). Defaults to the constant; test-only
    /// override via `set_gdn_sample_window_for_test`.
    gdn_sample_window: usize,
    /// D2: TTL-mandatory, budget-capped pin registry. Keyed by the EXACT
    /// token path (no session type crosses this boundary — D9 layering).
    /// Uses wall-clock `std::time::Instant`, deliberately NOT the tree's
    /// internal logical `clock` (which only advances on match/insert — a
    /// tick-based TTL would never expire on an idle engine). Lazily swept
    /// by `expire_pins`, called at the top of the two eviction entry points
    /// (`pick_lru_path`, `evict_one_gdn_from_chain`) AND at the top of
    /// `pin_with_ttl` itself (F1 self-sweep — an idle system with no
    /// eviction pressure must not permanently strand budget on expired
    /// pins). No background thread in Wave B (that is Wave C's
    /// `SessionRegistry` job).
    ///
    /// **Lock ordering invariant:** this mutex is never held while acquiring
    /// a `RadixNode` lock. `expire_pins` is the one call site that holds
    /// `pins` across node reads (via `find_exact_entry_no_touch`), so if
    /// `pins` and a node lock are ever both needed, `pins` goes first.
    /// `pin_with_ttl`/`unpin` avoid the question entirely — they resolve the
    /// entry (which internally takes and releases node read locks) BEFORE
    /// taking `pins`, so `pins` is never nested inside a node lock. No other
    /// call site in this file takes a node lock and then tries to lock
    /// `pins` — keep it that way, or this deadlocks against `expire_pins`.
    pins: std::sync::Mutex<std::collections::HashMap<Vec<TokenId>, PinRecord>>,
    /// Running total of bytes currently charged against `pin_budget_bytes`.
    pinned_bytes: AtomicUsize,
    /// D9 fast-path guard: `expire_pins` checks this BEFORE locking `pins`,
    /// so calling it from the hot eviction path costs one relaxed atomic
    /// load when nothing has ever been pinned (the only case reachable in
    /// Wave B, since no caller pins anything yet).
    pin_count: AtomicUsize,
    /// Eviction picks that skipped a pinned candidate (observability only).
    evict_pinned_skips: AtomicU64,
    /// D2/OQ-3 PLACEHOLDER — TODO: tune via A/B. `0` (the default) means
    /// "unconfigured" and is fail-closed: every `pin_with_ttl` call is
    /// rejected with `OverBudget` until an owner calls
    /// `set_pin_budget_bytes`. Deliberately a byte-absolute value, not the
    /// design doc's suggested "X% of pool capacity" — `RadixTree` has no
    /// access to pool capacity, and deriving one here would either guess a
    /// constant or add a D9-risking cross-crate dependency. Wave C's
    /// `SessionRegistry` (the only place pool capacity and this budget can
    /// both be known) is the intended owner of computing and calling
    /// `set_pin_budget_bytes` with a real percentage.
    pin_budget_bytes: AtomicUsize,
    /// Host KV store budget (bytes); `0` = unknown. Set by
    /// `set_kv_host_budget_bytes`; read only by the host-router reclaim guard.
    host_kv_budget_bytes: AtomicUsize,
    /// Running total of bytes currently charged against
    /// `device_pin_budget_bytes` — the subset of `pinned_bytes` that is
    /// `PinMode::DeviceOnly` (docs/architecture/adr-pin-device-only.md §4).
    /// Tracked separately because a device-only pin is strictly more
    /// dangerous than a soft pin: it can never be relieved by T1, only by
    /// TTL expiry or explicit `unpin`, so it needs its own, smaller cap on
    /// top of the combined `pin_budget_bytes` cap every pin already pays
    /// into.
    device_pinned_bytes: AtomicUsize,
    /// `0` (the default) is fail-closed: every `PinMode::DeviceOnly`
    /// `pin_with_ttl_mode` call is rejected with `OverBudget` until an
    /// operator explicitly opts in via `set_device_pin_budget_bytes` (wired
    /// from `--device-pin-budget-bytes` / `LAIATH_DEVICE_PIN_BUDGET_BYTES`).
    /// Unlike `pin_budget_bytes` (auto-derived as a percentage of pool
    /// size), this is never auto-derived — walling off VRAM from
    /// `alloc_n_with_evict`'s reclaimable pool for an entry's entire pin TTL
    /// is an operator decision, not something to default into.
    device_pin_budget_bytes: AtomicUsize,
    /// Prompt-offset hint pin registry (plan §K4, WP4a): content-keyed
    /// per-position GDN pins, `hint_prefix_key(tokens[..pos])` -> records
    /// (hash + full compare). A leaf mutex (INV-PIN-LEAF): no node,
    /// `mamba_lru`, pool or coord lock is taken while it is held.
    gdn_pins: std::sync::Mutex<HashMap<u64, Vec<GdnPinRecord>>>,
    /// Registered pins (stale ones included until swept). Count 0 is the
    /// fast path of every pin check (one relaxed load).
    gdn_pin_n: AtomicUsize,
    /// Max registered pins; 0 = pinning disabled.
    gdn_pin_cap: AtomicUsize,
    /// KV-block budget of the registered pins (WP4b); `usize::MAX` = unset.
    gdn_pin_kv_budget: AtomicUsize,
    /// Prompt-offset hint save lock table (plan §K6, WP7): live
    /// `HintSaveGuard` keys, `hint_prefix_key(tokens[..P])` -> prefixes (hash
    /// + full compare). A leaf mutex (INV-PIN-LEAF): no node, `mamba_lru`,
    ///   pool or coord lock is taken while it is held.
    hint_saves: std::sync::Mutex<HashMap<u64, Vec<Vec<TokenId>>>>,
    /// GDN-free KV donor on a tombstone miss (Gemma 4, default on for
    /// Gemma 4 without GDN, env 0/false/off disables): when a match ends on an entry-less routing node, borrow the KV
    /// of any descendant entry (its first blocks hold the shared prefix)
    /// instead of returning a miss. Set once at engine init.
    fa_tombstone_donor: AtomicBool,
    /// Issue 507: when true, a spill (GPU to host copy through a spill hook)
    /// asked for by a thread other than `device_op_thread` is queued in
    /// `deferred_device_ops` instead of run. Set once at engine init, only on
    /// a discrete GPU (see `set_defer_offthread_device_ops`).
    defer_offthread_device_ops: AtomicBool,
    /// The engine driver thread, bound by `bind_device_op_thread` when the
    /// driver loop starts. Unbound: every spill runs inline.
    device_op_thread: OnceLock<std::thread::ThreadId>,
    /// Spills queued for `device_op_thread`, de-duplicated, at most
    /// `DEFERRED_DEVICE_OPS_CAP`. A leaf mutex: nothing else is locked under it.
    deferred_device_ops: Mutex<VecDeque<DeferredDeviceOp>>,
    /// Pushes dropped at the cap.
    deferred_device_ops_dropped: AtomicU64,
    /// Entries into a spill site (a function that can call a copying spill
    /// hook) from a thread other than `device_op_thread` while deferral is on.
    /// Stays 0 when every off-thread caller goes through the deferral.
    offthread_device_op_entries: AtomicU64,
}

/// One content-keyed GDN pin: the snapshot at `prefix.len()` of any entry
/// under `prefix` is protected from eviction/strip/spill.
struct GdnPinRecord {
    prefix: Vec<TokenId>,
    /// KV blocks the pinned prefix needs (WP4b enforces the KV budget).
    kv_blocks: usize,
    /// Set by WP4b's KV retain step while the pinned pair is between the
    /// taken entry and the retained entry; counts as live.
    retaining: bool,
}

/// WP4b: the pinned prefix carved out of a taken leaf entry.
struct PinnedCarve {
    /// Entry for `tokens[..prefix_len]` owning the carved refs.
    retained: PrefixEntry,
    prefix_len: usize,
    /// Pinned positions of the taken entry (all `<= prefix_len`).
    positions: Vec<usize>,
    kept_ids: std::collections::HashSet<BlockId>,
    kept_slots: std::collections::HashSet<u32>,
    kept_slot_list: Vec<GdnSlotId>,
}

/// Outcome of `RadixTree::pin_gdn_position`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnPinOutcome {
    Pinned,
    Refreshed,
    CapFull,
    /// Only returned once WP4b's KV budget is set.
    KvBudget,
    Disabled,
}

/// Outcome of `RadixTree::attach_gdn_snapshot` (plan §K6-a).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnAttach {
    Attached,
    Present,
    NoEntry,
}

/// Content key of a hint prefix (deterministic hash; callers also compare
/// the full token slice).
pub fn hint_prefix_key(tokens: &[TokenId]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    tokens.hash(&mut h);
    h.finish()
}

/// Which memory tier(s) a pin is allowed to occupy
/// (docs/architecture/adr-pin-device-only.md §2). `FastHierarchy` is today's
/// only historical behavior — `Tier::Resident` or `Tier::HostResident`, T1
/// unvetoed, T3 vetoed. `DeviceOnly` additionally vetoes T1: the entry may
/// never leave `Tier::Resident` while pinned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PinMode {
    #[default]
    FastHierarchy,
    DeviceOnly,
}

/// D2: one active pin record in `RadixTree::pins`, keyed by the pinned
/// entry's exact token path.
struct PinRecord {
    /// `None` = no TTL (a hint p3 pin with no live admin pin): `expire_pins`
    /// never drops it.
    expires_at: Option<std::time::Instant>,
    bytes: usize,
    /// An admin pin (`pin_with_ttl*`) holds this record. Cleared by `unpin`
    /// / TTL expiry; the record survives while `hint_held`.
    admin_held: bool,
    /// A placement-hint p3 ref holds this record (`acquire_path_refs(.., 3)`).
    /// Cleared by `release_hint_pin`; the record survives while `admin_held`.
    hint_held: bool,
    /// Which `PinMode` this record was created with — needed so `pin_with_ttl`'s
    /// F2 self-healing re-assert (a re-finalize install a fresh `PrefixEntry`
    /// whose `meta.pinned` defaults to `PIN_NONE`) re-stores the SAME pin
    /// flavor, not unconditionally the soft one.
    mode: PinMode,
}

/// Result of one `demote_coldest_host_kv_to_disk_pass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum T3Pass {
    /// A host-resident KV object was demoted to disk; carries the host KV
    /// bytes it moved.
    Done(usize),
    /// No candidate existed in this pass (only then may the p3 pass run).
    NoCandidate,
    /// A candidate existed but was protected, raced or its disk write declined.
    Declined,
}

/// T3 pin veto: any pin vetoes, except that the last-resort pass (`allow_p3`)
/// lets a soft p3 hint pin (never a DeviceOnly pin) through.
#[inline]
fn t3_pin_ok(m: &PrefixMeta, allow_p3: bool) -> bool {
    !m.is_pinned_at_all()
        || (allow_p3 && m.hint_p3_refs.load(Ordering::Relaxed) > 0 && !m.is_device_only_pinned())
}

/// D2: outcome of `RadixTree::pin_with_ttl`.
#[derive(Debug, PartialEq, Eq)]
pub enum PinOutcome {
    /// A new pin was registered and charged against the budget.
    Pinned,
    /// An existing pin's TTL was refreshed; not re-charged.
    Refreshed,
    /// Rejected: charging this pin would exceed `pin_budget_bytes` (this
    /// includes the unconfigured case, budget == 0). Nothing was mutated.
    OverBudget {
        requested: usize,
        pinned: usize,
        budget: usize,
    },
    /// No entry exists at exactly `tokens`.
    NotFound,
    /// Rejected: the entry at exactly `tokens` is not `Tier::Resident` (a
    /// pin is a GPU-residency guarantee — see design doc §3.2/§1.1 — so a
    /// non-Resident entry, which is reachable with `byte_size() == 0`, can
    /// never be pinned; closes the zero-byte-entry free-pin gap). Nothing
    /// was mutated.
    NotResident,
}

/// Outcome of `demote_path_kv_to_disk` (D2/Wave-C control-plane demote).
#[derive(Debug, PartialEq, Eq)]
pub enum DemoteOutcome {
    /// KV blocks were spilled (or an existing disk copy reused) and freed;
    /// the node survives as a `tier=OnDisk` router.
    Demoted,
    /// No KV spill hook installed — offload is not configured on this
    /// process (no `--nvme-offload-dir`). Nothing was mutated.
    NoOffload,
    /// The node is pinned (`PIN_GPU_RESIDENT`) — demote refused to
    /// silently override an explicit pin. Call `unpin` first. NOTE: an
    /// elapsed TTL is NOT sufficient on its own — `demote_path_kv_to_disk`
    /// deliberately does not sweep (`expire_pins` is lazy, see its doc), so
    /// an expired-but-unswept pin still reports `Pinned` until some other
    /// sweep-triggering call (`pin_with_ttl` / an eviction attempt) runs.
    /// NOTE: this variant reports only a pin observed by the wrapper's
    /// entry pre-check. A pin that lands DURING the call (inside the spill
    /// hook) is caught by the cores' write-lock re-check and surfaces as
    /// `Declined`, not `Pinned` — so `!= Pinned` does not mean "was not
    /// pinned", only "was not already pinned on entry".
    Pinned,
    /// Refused for any other reason: no node resolves at `full_path`, or a
    /// node resolves but is ineligible (already OnDisk/Restoring, no KV
    /// blocks, not evictable, lost the write-lock TOCTOU re-check, or the
    /// spill hook declined). The radix tree is left unmutated; a TOCTOU
    /// loss releases any disk object it had freshly written, so no orphan
    /// is leaked either.
    ///
    /// "Not evictable" is asymmetric between the two cores and that is
    /// deliberate (see each core's write-lock re-check comment): a LEAF
    /// needs full `is_evictable()` (so `lock_ref != 0` declines), while an
    /// INTERNAL node whose tier is already `Backed` is admitted through the
    /// §6.2 `locked_backed` carve-out despite `lock_ref != 0` — freeing its
    /// GPU copy is safe because the disk copy is already there. So a locked
    /// node may still report `Demoted` when it is an internal `Backed`
    /// node.
    Declined,
    /// Issue 507: the caller is not the device-op thread (see
    /// `RadixTree::bind_device_op_thread`), so the demote, which copies KV
    /// (and GDN) from the GPU, was queued for that thread instead of run.
    /// Nothing was mutated yet; the queued demote runs at the driver's next
    /// drain with the same eligibility checks as an inline call.
    Deferred,
}

/// Issue 507: a spill that a thread other than the device-op thread asked
/// for. It is queued by token path and run later by the device-op thread in
/// `RadixTree::drain_deferred_device_ops`, through the same public entry the
/// caller used, so every eligibility and write-lock re-check applies at that
/// time (a stale item is a no-op).
#[derive(Debug, Clone, PartialEq, Eq)]
enum DeferredDeviceOp {
    /// `strip_gdn_from_node(prefix)`.
    StripGdn(Vec<TokenId>),
    /// `demote_path_kv_to_host(path, swa_window_only)`.
    DemoteKvToHost(Vec<TokenId>, bool),
    /// `demote_path_kv_to_disk(path)`.
    DemoteKvToDisk(Vec<TokenId>),
    /// `request_backup_impl(path, force, swa_window_only)`.
    Backup(Vec<TokenId>, bool, bool),
}

/// Max queued deferred device ops. A push past it is dropped (counted and
/// logged): the node keeps its GPU copy, which is data-safe, and the
/// driver-side pressure eviction can still spill it.
const DEFERRED_DEVICE_OPS_CAP: usize = 4096;

/// FR-4 (2026-05-13): result of `RadixTree::evict_one_lru_inline`.
///
/// Returned synchronously to the caller instead of via the hook path,
/// so callers that already hold a pool lock can free the ids without
/// re-entering the outer `Mutex<KVCacheCoordinator>`. See the deadlock
/// BLOCKER discussion in `.laiath/tasks/05-13-radix-fr4-reactive-eviction/design.md`
/// AD-1 / AD-3.
///
/// # Asymmetric hook dispatch (2026-05-14)
///
/// `evict_one_lru_inline` fires `gdn_release_hook` but deliberately
/// **suppresses** `block_release_hook`:
/// - `block_release_hook` re-enters `Mutex<KVCacheCoordinator>` (see
///   `lib.rs:656`), which deadlocks if the caller already holds the
///   coord guard. Callers own `block_ids` and must free them manually.
/// - `gdn_release_hook` only calls `GdnStatePool::dec_ref` (no coord
///   lock); firing it is always safe and avoids a silent slot leak
///   when a mixed-resource leaf is evicted via the FA-pressure path.
///   `gdn_slots` is therefore an **observability-only** field — the
///   slots have already been released by the hook. Callers MUST NOT
///   call `dec_ref` on them.
#[derive(Debug, Clone, Default)]
pub struct EvictedEntry {
    /// Deduplicated BlockIds the evicted entry held a +1 pool refcount
    /// on. The caller MUST free once per id if `!mtp_filled`, twice
    /// per id if `mtp_filled` (ADR-12 Q1 index-aliased dual-pool).
    pub block_ids: Vec<BlockId>,
    /// GdnStatePool slots the evicted entry held, **deduplicated** by
    /// raw slot id (a single logical slot can appear at multiple
    /// snapshot positions; we emit each unique id once). **Already
    /// released** via `gdn_release_hook` — observability-only.
    /// Callers MUST NOT `dec_ref` these.
    pub gdn_slots: Vec<GdnSlotId>,
    /// MTP-filled marker — see block_ids field.
    pub mtp_filled: bool,
}

/// S6 (2026-05-07): hook invoked when an evicted entry's block_refs
/// need to be released back to `BlockPool`. Receives the deduplicated
/// set of BlockIds (flattened across FA layers) that the entry owned a
/// +1 refcount on, plus `mtp_filled` — Phase 2.7-a (ADR-12 Q1) double-
/// release marker. Implementations MUST call `BlockPool.free(id)` once
/// per id supplied; when `mtp_filled=true` the implementation MUST call
/// `BlockPool.free(id)` TWICE per id to release the MTP-pool share
/// acquired at MTP-finalize time. The hook is called under the
/// RadixTree's eviction path, BEFORE the entry's Arc<PrefixEntry> is
/// dropped. Without this hook, eviction leaks block refs and the global
/// BlockPool never reclaims them — hard blocker for AC19 peak-KV gate.
///
/// Phase 2.7-a changes the callback signature from `Fn(&HashSet<BlockId>)`
/// to `Fn(&HashSet<BlockId>, bool)` — adding the `mtp_filled` bool. The
/// new bool is set from `PrefixEntry.mtp_filled` at the call site. Hook
/// implementers should branch on it to drive the P2.7-b double-release
/// path (MTP sessions call `BlockPool.inc_ref` twice per id at finalize
/// time — once for FA pool, once for MTP pool; eviction must symmetric-
/// release).
pub type BlockReleaseCallback =
    Box<dyn Fn(&std::collections::HashSet<BlockId>, bool) + Send + Sync + 'static>;

/// S6: paired with `BlockReleaseCallback` for GDN slots. Called with the
/// evicted entry's `gdn_slot_ids`; impl MUST call `GdnStatePool.dec_ref`
/// once per slot.
pub type GdnReleaseCallback = Box<dyn Fn(&[GdnSlotId]) + Send + Sync + 'static>;

/// NVMe offload — request to spill a GDN snapshot to disk (pool-redesign
/// §5.3/§6.2/§C7). The cache (leaf layer) does NOT touch NVMe: it forwards the
/// slots being evicted, the node's full token path (for the content-addressed
/// filename + on-disk full-token verify), and each snapshot's `pos`, and gets
/// back the `DiskId`s the L4 closure assigned. The closure enqueues the spill
/// onto its async writer and returns immediately; an empty return means L4
/// declined (writer backpressure / disabled) and the cache falls back to drop.
///
/// Args: `(slots, full_path, positions)` where `positions[i]` is the snapshot
/// `pos` paired with `slots[i]` (deduped, one entry per logical slot). The
/// returned vec pairs `(pos, DiskId)` for every snapshot the closure accepted —
/// the cache records these into the surviving entry's `gdn_disk_ids`.
pub type GdnSpillCallback =
    Box<dyn Fn(&[GdnSlotId], &[TokenId], &[usize]) -> Vec<(usize, DiskId)> + Send + Sync + 'static>;

/// NVMe offload — release (unlink) on-disk objects when the entry that named
/// them is reclaimed (pool-redesign §7.5, the orphan-prevention hook). The
/// cache holds only opaque `DiskId`s; the L4 closure enqueues the unlink. MUST
/// cover every reclaim path that drops a `gdn_disk_ids`/`kv_disk_id`-bearing
/// entry, including `reclaim_empty_tombstones` (which fires no hook today).
pub type DiskReleaseCallback = Box<dyn Fn(&[DiskId]) + Send + Sync + 'static>;

/// NVMe offload — request to spill a KV object (the FA-layer KV blocks of a
/// non-active leaf) to disk (pool-redesign §5.2/§6.2/§7.1). Symmetric to
/// `GdnSpillCallback` but for the KV pool: the cache forwards the deduped block
/// ids being demoted + the node's full token path; the L4 closure gathers the
/// blocks into one contiguous object, enqueues the async write, and returns the
/// assigned `DiskId` (or `None` = declined → cache falls back to drop). Unlike
/// GDN there is one object per entry (not per snapshot pos), so a single
/// `DiskId` is returned.
///
/// Args: `(blocks, full_path, mtp_filled, swa_window_only)`. The cache records the returned
/// `DiskId` into the surviving entry's `kv_disk_id` and sets `tier = OnDisk`.
/// `mtp_filled` tells L4 whether to ALSO gather the index-aliased MTP draft KV
/// layer into the same object (§7.3 MTP-KV co-spill) — symmetric with restore,
/// which appends the MTP layer iff `entry.mtp_filled`.
///
/// G-NEW-O fix (2026-09-16): `swa_window_only` is the 4th argument and is
/// PER-INVOCATION. It was previously a process-global `AtomicBool` on the tree
/// (`kv_spill_swa_window_only`) that `request_backup_swa_window_forced` set for
/// the duration of its call — so ANY concurrent hook invocation (the
/// `laiath-standalone-backup-drain` detached thread, the Wave-C demote worker,
/// an inline eviction demote) that fired inside that window read `true` and
/// produced a `DiskKind::KvSwaWindow` blob where the FA-full
/// `gather_window_slices` blob was intended (and vice versa on the trailing
/// edge). Carrying it as an argument makes the kind a property of the CALL, so
/// no other thread can observe it; the flag is deleted.
///
/// `true` (only `request_backup_swa_window_forced`, the P7 Gemma4
/// per-chunk-boundary publish) → gather ONLY the SWA-class layers' window pages
/// into a `DiskKind::KvSwaWindow` object. `false` (every other path: eviction /
/// leaf+internal demote / `request_backup` / `request_backup_forced`, incl. the
/// terminal finalize) → the FA-full blob, byte-identical to pre-P7 behavior.
pub type KvSpillCallback =
    Box<dyn Fn(&[BlockId], &[TokenId], bool, bool) -> Option<DiskId> + Send + Sync + 'static>;

/// Host-RAM tier (ADR `docs/architecture/adr-host-kv-tier.md` §3.3/§8 Wave 3) —
/// request to spill a KV object (or a KV SWA-window object) to pinned host RAM
/// instead of NVMe. Sibling of [`KvSpillCallback`], identical shape and
/// identical G-NEW-O rationale for the per-invocation `swa_window_only` flag
/// (a concurrent spill could otherwise mis-tag its object — see
/// `KvSpillCallback`'s doc above). Args: `(blocks, full_path, mtp_filled,
/// swa_window_only)`. Returns the assigned `HostBlobId`, or `None` when the
/// L4 host store declines (budget refused, or the host tier is off on
/// `IntegratedUMA`) — the cache falls back to the EXISTING direct disk-demote
/// edge on `None`, exactly like `KvSpillCallback`'s decline semantics.
pub type KvHostSpillCallback =
    Box<dyn Fn(&[BlockId], &[TokenId], bool, bool) -> Option<HostBlobId> + Send + Sync + 'static>;

/// Host-RAM tier — release a host-resident blob (KV object, KV SWA-window
/// object, or later a GDN snapshot — the store itself knows each id's kind,
/// so this hook doesn't need to). Sibling of [`DiskReleaseCallback`]; same
/// "MUST cover every reclaim path" contract.
pub type HostReleaseCallback = Box<dyn Fn(&[HostBlobId]) + Send + Sync + 'static>;

/// Which shape a `kv_host_id` names (G-2 audit fix, ADR §6.5(1)/(5)). Sibling
/// of `laiath-engine-base`'s `HostBlobKind` (which additionally has
/// `GdnSnapshot` — irrelevant here, T3-KV never touches GDN), kept as its own
/// tiny enum HERE rather than importing the L4 type, because `laiath-cache`
/// must gain no knowledge of `HostBlobStore` (`authoritative-architecture.md`
/// layering invariant, restated in the ADR's Wave 3 gate). `RadixTree` tracks
/// this itself in a small internal side-table (`host_kv_blob_kind`), keyed by
/// `HostBlobId`, populated at T1 spill time (`demote_leaf_kv_to_host_core`
/// already knows `swa_window_only` there) and cleared in `fire_host_release`
/// — so T3 can tell the L4 closure the CORRECT kind directly instead of the
/// closure trying one kind then falling back to the other.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum HostKvBlobKind {
    KvObject,
    KvSwaWindow,
}

/// Host-RAM tier T3 (ADR `docs/architecture/adr-host-kv-tier.md` §5.2/§8
/// Wave 4) — migrate a host-resident KV blob's BYTES to durable NVMe when
/// `RadixTree::demote_coldest_host_kv_to_disk` picks a victim that has no
/// surviving `kv_disk_id` (INV-H2 free-metadata-flip case does not need this
/// hook at all — see that function's doc). The cache holds only the opaque
/// `HostBlobId`, but now also resolves and forwards its `HostKvBlobKind` (see
/// that enum's doc — G-2 fix) so the L4 closure fetches from `HostBlobStore`
/// with the CORRECT kind directly, never by trying `KvObject` then falling
/// back to `KvSwaWindow`. `None` = no hook installed, or the fetch/write
/// failed — the caller's T3 attempt declines for this candidate (never
/// partially applied: the radix entry is left untouched on `None`).
///
/// Args: `(host_id, kind, full_path)`. `full_path` (the victim's node path)
/// MUST be forwarded to the disk store's content-addressed write (mirrors
/// every other KV disk-write callback in this file, e.g. `KvSpillCallback`) —
/// a constant/empty path would collide every T3-written object onto the SAME
/// content-addressed disk path, silently aliasing unrelated KV blobs.
pub type HostKvToDiskCallback =
    Box<dyn Fn(HostBlobId, HostKvBlobKind, &[TokenId]) -> Option<DiskId> + Send + Sync + 'static>;

/// Host-RAM tier (ADR `docs/architecture/adr-host-kv-tier.md` §3.4/§6.6/§8
/// Wave 5) — sibling of [`GdnSpillCallback`], same shape and same
/// partial-acceptance decline semantics ("an empty return means L4 declined
/// and the cache falls back to disk for those positions"; a non-empty
/// return that omits some of the offered positions means THOSE specific
/// positions were declined while the rest were accepted — the caller must
/// disk-spill exactly the declined subset, never assume all-or-nothing).
///
/// Args: `(slots, full_path, positions)`, identical to `GdnSpillCallback`.
/// Returns `(pos, HostBlobId)` pairs for every snapshot the L4 host store
/// accepted — the cache records these into the surviving entry's
/// `gdn_host_ids` (INV-G1/G3).
pub type GdnHostSpillCallback =
    Box<dyn Fn(&[GdnSlotId], &[TokenId], &[usize]) -> Vec<(usize, HostBlobId)> + Send + Sync + 'static>;

/// Host-RAM tier T3 (ADR §5.2/§7.2/§8 Wave 5) — migrate a host-resident GDN
/// snapshot's BYTES to durable NVMe when `RadixTree::demote_coldest_host_gdn_to_disk`
/// picks a victim position that has no surviving `gdn_disk_ids` entry (INV-G1's
/// "host and disk may coexist" free-metadata-flip case does not need this hook
/// at all — mirrors `HostKvToDiskCallback`'s doc). Unlike the KV sibling, no
/// kind needs forwarding — a `gdn_host_ids`-named blob is always
/// `HostBlobKind::GdnSnapshot` (GDN has no window/full-object kind split).
/// `None` = no hook installed, or the fetch/write failed — the caller's T3
/// attempt declines for this candidate (never partially applied).
///
/// Args: `(host_id, full_path, snap_pos)`. `full_path` + `snap_pos` MUST be
/// forwarded to the disk store's content-addressed write (mirrors
/// `GdnSpillCallback`'s existing disk-write shape) — a constant/empty path or
/// a wrong `snap_pos` would collide T3-written objects onto the SAME
/// content-addressed disk path, silently aliasing unrelated GDN snapshots.
pub type HostGdnToDiskCallback =
    Box<dyn Fn(HostBlobId, &[TokenId], usize) -> Option<DiskId> + Send + Sync + 'static>;

/// NVMe offload — event-gated free (REVISED DESIGN principle 3). The zero-copy
/// KV spill hands the async writer the LIVE block USM pointers, so those blocks
/// MUST NOT return to the pool free-list until the writer has finished reading
/// them. Fired in the `Backed→OnDisk` demote path with the freshly-assigned
/// `DiskId`, IMMEDIATELY BEFORE the blocks are released — the L4 closure blocks
/// on the store's per-id completion condvar (`wait_spill_complete`). Only fired
/// when the KV was FRESHLY spilled by this demote (a reused Backed disk object
/// was written at backup time and is already durable, so no wait is needed).
/// `None` (no offload) makes the gate a no-op — byte-identical to the pre-gate
/// free path.
pub type KvSpillWaitCallback = Box<dyn Fn(DiskId) + Send + Sync + 'static>;

/// Cross-restart persistence — record a radix node's disk membership into the
/// L4 durable manifest. Fired whenever an entry becomes `tier=OnDisk` (KV
/// demote) or is finalized carrying a spilled GDN ladder, so a fresh process
/// can reinsert it as a `tier=OnDisk` entry on rehydrate and drive the existing
/// restore-from-disk path on a radix hit.
///
/// Args: `(tokens, entry_token_len, mtp_filled, kv_disk_id, gdn_disk_ids)` — the
/// membership tuple needed to rebuild the entry. The object files themselves are
/// persisted by the store's own `OBJR` records.
pub type ManifestNodeCallback =
    Box<dyn Fn(&[TokenId], usize, bool, Option<DiskId>, &[(usize, DiskId)]) + Send + Sync + 'static>;

/// G-NEW-Q: the `(entry_token_len, mtp_filled, kv_disk_id, gdn_disk_ids)` slice
/// of [`ManifestNodeCallback`]'s args, captured from the freshly-built entry
/// INSIDE a node's write-lock block so `fire_manifest_node` can be invoked
/// AFTER that lock is dropped (the hook lands in an unconditional fsync, which
/// must not run under a radix node lock). `None` from such a block means "lost
/// the write-lock re-check race" — the caller then runs its release path,
/// also outside the lock.
type ManifestNodeArgs = (usize, bool, Option<DiskId>, Vec<(usize, DiskId)>);

/// Spill trigger policy (pool-redesign §C8, SGLang `--hicache-write-policy`).
/// Orthogonal to *execution* (always async via the L4 writer) — this only
/// decides WHEN a cold snapshot is offered to the spill hook. Default
/// `WriteThroughSelective` mirrors SGLang's default. Selectable via
/// `LAIATH_GDN_SPILL_POLICY` (`write_back` | `selective` | `write_through`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SpillPolicy {
    /// Spill only when the snapshot is actually evicted (lowest write
    /// amplification; eviction may pay the enqueue latency).
    WriteBack,
    /// Proactively spill once a node's `hit_count` reaches `threshold` while it
    /// is still resident — eviction then just drops the GPU copy (the on-disk
    /// copy already exists). The "copy now / free later" decoupling.
    WriteThroughSelective { threshold: u32 },
    /// Spill on every publish/touch (strongest hit rate, highest write
    /// amplification). Rarely optimal on a shared NVMe; offered for parity.
    WriteThrough,
}

impl Default for SpillPolicy {
    fn default() -> Self {
        SpillPolicy::WriteThroughSelective { threshold: 2 }
    }
}

/// W4 — which pool's spill policy a decision applies to. GDN and KV have
/// independent policies (GDN aggressive, KV selective) because their loss
/// costs differ (recurrent replay vs one missed zero-copy).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SpillPool {
    /// GDN recurrent-state snapshots.
    Gdn,
    /// KV (FA + aliased MTP) blocks.
    Kv,
}

impl SpillPolicy {
    /// Parse `LAIATH_GDN_SPILL_POLICY`. Unknown → default (selective).
    pub fn from_env_str(s: &str) -> Self {
        let s = s.trim().to_ascii_lowercase();
        // Accept "selective:N" or "wts:N" to set threshold explicitly.
        if let Some(rest) = s.strip_prefix("selective:").or_else(|| s.strip_prefix("wts:")) {
            if let Ok(n) = rest.parse::<u32>() {
                return SpillPolicy::WriteThroughSelective { threshold: n };
            }
        }
        match s.as_str() {
            "write_back" | "writeback" | "wb" => SpillPolicy::WriteBack,
            "write_through" | "writethrough" | "wt" => SpillPolicy::WriteThrough,
            "selective" | "write_through_selective" | "wts" => {
                SpillPolicy::WriteThroughSelective { threshold: 2 }
            }
            _ => SpillPolicy::default(),
        }
    }
}

pub struct MatchResult {
    /// Number of token-level matches against the query. Always ≤ entry.token_len
    /// when `entry` is Some. May be ≥ `aligned_matched_len` when the entry's
    /// trailing tokens are matched but don't form a full page.
    pub matched_len: usize,
    /// S3 (2026-05-07): token-level matched prefix rounded down to the
    /// entry's `page_size` — the suffix the caller can ACTUALLY reuse.
    /// Equal to `floor(matched_len / page_size) * page_size` when the
    /// entry has a positive `page_size`; equal to `matched_len` when the
    /// entry is page_size=0 (token-only entry, no paged KV). Zero when
    /// `entry` is None.
    ///
    /// Invariant: `aligned_matched_len <= matched_len <= entry.token_len`.
    pub aligned_matched_len: usize,
    /// S3: per-FA-layer block id sequence corresponding to the first
    /// `aligned_matched_len / page_size` blocks of `entry.block_refs`.
    /// Empty when `aligned_matched_len == 0` or `entry.block_refs` is
    /// empty (token-only entry). Caller must `BlockPool.inc_ref` these
    /// ids to take ownership of the reuse share.
    pub matched_blocks: Vec<Vec<BlockId>>,
    pub entry: Option<Arc<PrefixEntry>>,
    path: Vec<Arc<RwLock<RadixNode>>>,
}

impl MatchResult {
    /// W2 — the FULL token path of the matched (entry-bearing) node,
    /// reconstructed by concatenating each walked node's edge tokens. This is
    /// the node's TRUE path (== `entry.token_len` tokens), which can be LONGER
    /// than the query's `matched_len`: a finalized entry's path includes the
    /// tokens generated after the prompt (turn-1 finalized prompt++generated),
    /// so the query that reused only the prompt prefix does NOT contain the
    /// full path. Backing up by the query prefix would walk to the wrong depth
    /// and miss the entry (the W1-class path-reconstruction bug). Use THIS to
    /// drive a deferred `request_backup` from the matched node's real path.
    /// Empty when there was no hit.
    pub fn matched_node_token_path(&self) -> Vec<TokenId> {
        let mut path = Vec::new();
        for node in &self.path {
            let n = node.read().unwrap();
            path.extend_from_slice(&n.tokens);
        }
        path
    }

    /// DSpark radix (VR2 arfirst): the deepest entry on the locked path that
    /// is `mtp_filled` and whose whole edge lies inside the query match, as
    /// `(depth, entry)`. A deeper AR entry (prompt + generated) claimed on a
    /// partial edge shadows a shallower draft-filled entry; the path lock
    /// already covers that ancestor, so its blocks stay protected.
    pub fn deepest_mtp_filled_on_path(&self) -> Option<(usize, Arc<PrefixEntry>)> {
        let mut depth = 0usize;
        let mut best = None;
        for node in &self.path {
            let n = node.read().unwrap();
            depth += n.tokens.len();
            if depth > self.matched_len {
                break;
            }
            if let Some(e) = n.entry.as_ref().filter(|e| e.mtp_filled) {
                best = Some((depth, Arc::clone(e)));
            }
        }
        best
    }

    /// The entries of the locked path nodes, root to leaf (nodes without an entry are skipped).
    /// WP-S1q33a: the q4e pool line counts the blocks the matched chain holds.
    pub fn path_entries(&self) -> Vec<Arc<PrefixEntry>> {
        self.path
            .iter()
            .filter_map(|n| n.read().unwrap().entry.as_ref().map(Arc::clone))
            .collect()
    }

    /// A placeholder "miss" result with no pool side effects. Used by
    /// callers that gate on their own "radix enabled" flag and need to
    /// feed the rest of their pipeline an empty lookup result without
    /// touching the tree. Passing this to `unlock()` is safe (the path
    /// is empty so lock_ref decrement loop is a no-op).
    pub fn empty_miss() -> Self {
        Self {
            matched_len: 0,
            aligned_matched_len: 0,
            matched_blocks: Vec::new(),
            entry: None,
            path: Vec::new(),
        }
    }
}

/// Phase 2.6-c caller-contract assertion — elevated from red-team C4.
///
/// At `from_radix_hit` time, the caller MUST have picked a GDN snapshot
/// whose `pos <= aligned_matched_len`; otherwise the replay window
/// `[snap_pos, aligned_matched_len)` can't be expressed as a simple
/// forward prefill and the subsequent matrix-copy of K/V from the
/// radix block_refs would land on top of stale GDN state.
///
/// This helper is a pure precondition check: it panics (not `Result`) on
/// violation because the alternative is silent coherence corruption
/// which is worse than a crash. Callers pass the `aligned_matched_len`
/// from `MatchResult` and the picked snapshot's `pos`.
///
/// On a radix miss, callers never reach this function — there's no
/// snapshot to pick.
#[inline]
pub fn assert_radix_hit_snapshot_contract(
    picked_snapshot_pos: usize,
    aligned_matched_len: usize,
) {
    assert!(
        picked_snapshot_pos <= aligned_matched_len,
        "radix eligibility contract violated: no GDN snapshot at or before aligned match point \
         (picked snapshot_pos={picked_snapshot_pos}, aligned_matched_len={aligned_matched_len})"
    );
}

/// FR-4 resource-kind filter for reactive eviction.
///
/// `evict_one_lru(kind)` prefers the oldest evictable leaf whose entry
/// actually holds resources of the requested kind — so a BlockPool-
/// exhaustion trigger evicts a leaf that will release FA blocks, while
/// a GdnStatePool-exhaustion trigger evicts a leaf that will release
/// GDN slots. Falls back to any evictable leaf if no candidate matches
/// the filter (ensures forward progress).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ResourceKind {
    /// Prefer leaves with non-empty `block_refs` (FA BlockPool pressure).
    FaBlocks,
    /// Prefer leaves with non-empty `gdn_slot_ids` (GdnStatePool pressure).
    GdnSlots,
    /// Any evictable leaf, plain LRU.
    AnyEvictable,
}

/// Internal eviction-candidate record. `has_blocks` / `has_slots` are
/// the FR-4 resource-kind filter predicates; `ts` is the LRU tiebreak.
///
/// Issue #494 (2026-06-01): `is_leaf` distinguishes leaf candidates
/// (whole-node eviction via `remove_leaf`) from internal-node candidates
/// (GDN-only strip via `strip_gdn_from_node`). Internal nodes are
/// candidates ONLY for `GdnSlots` pressure — their `has_blocks` is forced
/// to `false` so FA/Any eviction stays leaf-only (KV is prefix-shared and
/// deleting an internal node would orphan its descendants).
struct Candidate {
    ts: u64,
    path: Vec<TokenId>,
    has_blocks: bool,
    has_slots: bool,
    is_leaf: bool,
    /// D5: reuse count, fed into `kv_evict_policy` via `EvictCandidate::hit_count`.
    hits: u64,
    /// D5: GPU-pin state, fed into `kv_evict_policy` via `EvictCandidate::pinned`.
    pinned: bool,
    /// D12: entry token depth, used only for `priority_immune` gating (NOT
    /// fed into `EvictCandidate` — `depth` there stays the pre-existing 0.0
    /// placeholder; immunity is a selection-loop concern, not a policy score
    /// input).
    token_len: usize,
    /// D12: session-set priority (`PrefixMeta::PRIO_*`). 0 for tombstones.
    priority: u32,
    /// D12: live session-ref count, used as the selection loop's tiebreak.
    session_ref: u32,
    /// placement_hints: `hint_p2_refs > 0`. Leading class key of the victim
    /// order (last-resort class, no depth gate).
    protected: bool,
    /// WP4b: a leaf whose path IS a live pinned prefix (P == N), or an
    /// internal node whose entry holds a live pinned `(pos, slot)` pair.
    /// `pick_lru_path` skips it before the policy call.
    gdn_pin_held: bool,
}

/// Host-RAM tier T3, GDN dimension (ADR §5.2/§7.2/§8 Wave 5) — a candidate
/// for [`RadixTree::demote_coldest_host_gdn_to_disk`]. Per-POSITION (not
/// per-entry/leaf like [`Candidate`]) because GDN residency is sparse
/// per-position presence across `gdn_slot_ids`/`gdn_host_ids`/`gdn_disk_ids`
/// (§3.4) — a single entry can have multiple host-resident positions, each
/// independently evictable to disk.
struct GdnHostCandidate {
    path: Vec<TokenId>,
    pos: usize,
    ts: u64,
    hits: u64,
    pinned: bool,
    /// Wave 5: the owning node's `gdn_restored_at` tick, feeding
    /// `EvictCandidate::restored_at` so `DefaultSlruPolicy`'s min-residency
    /// anti-thrash can protect a just-restored snapshot.
    restored_at: u64,
}

// FR-4 2026-05-13: `pick_with_bias` removed. The byte-budget era used
// a "match with fallback to any" selector so the eviction loop always
// made progress even when no candidate matched the stressed tier.
// Reactive eviction is stricter: if no leaf can release the requested
// `ResourceKind`, `evict_one_lru` returns `false` and the caller
// surfaces `PoolExhausted` instead of evicting an irrelevant leaf.
// Selection logic now lives in `RadixTree::pick_lru_path`.

impl RadixTree {
    /// Construct a new radix tree.
    ///
    /// FR-4 (2026-05-13): no byte budget. Eviction is driven by pool
    /// pressure: when `BlockPool::alloc_n` or `GdnStatePool::alloc`
    /// fails, the coordinator-layer wrapper calls `evict_one_lru(kind)`
    /// and retries. Byte accounting (`total_bytes`, `kv_bytes`,
    /// `gdn_bytes`) remains as observability counters but does not
    /// drive decisions.
    pub fn new() -> Self {
        Self {
            root: Arc::new(RwLock::new(RadixNode::new_root())),
            total_bytes: AtomicUsize::new(0),
            clock: AtomicU64::new(1),
            prefix_hits: AtomicU64::new(0),
            prefix_misses: AtomicU64::new(0),
            donor_copies: AtomicU64::new(0),
            prefix_match_hits: AtomicU64::new(0),
            prefix_match_partial: AtomicU64::new(0),
            prefix_match_misses: AtomicU64::new(0),
            kv_memory_saved: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            lock_ref_violations: AtomicU64::new(0),
            kv_bytes: AtomicUsize::new(0),
            gdn_bytes: AtomicUsize::new(0),
            block_release: std::sync::Mutex::new(None),
            gdn_release: std::sync::Mutex::new(None),
            gdn_spill: std::sync::Mutex::new(None),
            kv_spill: std::sync::Mutex::new(None),
            kv_host_spill: std::sync::Mutex::new(None),
            kv_host_demote_swa_pool: AtomicBool::new(false),
            host_release: std::sync::Mutex::new(None),
            host_kv_to_disk: std::sync::Mutex::new(None),
            host_reclaim_credit: std::sync::Mutex::new(None),
            host_kv_blob_kind: std::sync::Mutex::new(HashMap::new()),
            gdn_host_spill: std::sync::Mutex::new(None),
            host_gdn_to_disk: std::sync::Mutex::new(None),
            kv_spill_wait: std::sync::Mutex::new(None),
            disk_release: std::sync::Mutex::new(None),
            manifest_node: std::sync::Mutex::new(None),
            gdn_spill_policy: Self::gdn_spill_policy_from_env(),
            kv_spill_policy: Self::kv_spill_policy_from_env(),
            pending: Mutex::new(HashMap::new()),
            pending_next_seq: AtomicU64::new(1),
            mamba_lru: Mutex::new(crate::mamba_lru::MambaLruList::new()),
            gdn_evict_policy: Self::gdn_policy_from_env(),
            kv_evict_policy: Box::new(crate::eviction_policy::RawLruPolicy),
            evict_coupling: Self::coupling_from_env(),
            gdn_sample_window: GDN_PRIORITY_SAMPLE_WINDOW,
            pins: std::sync::Mutex::new(HashMap::new()),
            pinned_bytes: AtomicUsize::new(0),
            pin_count: AtomicUsize::new(0),
            evict_pinned_skips: AtomicU64::new(0),
            pin_budget_bytes: AtomicUsize::new(0),
            host_kv_budget_bytes: AtomicUsize::new(0),
            device_pinned_bytes: AtomicUsize::new(0),
            device_pin_budget_bytes: AtomicUsize::new(0),
            gdn_pins: std::sync::Mutex::new(HashMap::new()),
            gdn_pin_n: AtomicUsize::new(0),
            gdn_pin_cap: AtomicUsize::new(0),
            gdn_pin_kv_budget: AtomicUsize::new(usize::MAX),
            hint_saves: std::sync::Mutex::new(HashMap::new()),
            fa_tombstone_donor: AtomicBool::new(false),
            defer_offthread_device_ops: AtomicBool::new(false),
            device_op_thread: OnceLock::new(),
            deferred_device_ops: Mutex::new(VecDeque::new()),
            deferred_device_ops_dropped: AtomicU64::new(0),
            offthread_device_op_entries: AtomicU64::new(0),
        }
    }

    /// Build the GDN eviction policy from `LAIATH_EVICT_POLICY` (§5.1 / §8).
    /// Only `slru` (DefaultSlruPolicy) is implemented; unknown → default.
    fn gdn_policy_from_env() -> Box<dyn crate::eviction_policy::EvictionPolicy> {
        use crate::eviction_policy::{DefaultSlruPolicy, SlruConfig};
        let cfg = SlruConfig {
            protect_threshold: std::env::var("LAIATH_EVICT_PROTECT_THRESHOLD")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2),
            // Wave-5-audit-round-4 Fix 6: `min_residency_ticks` had no env
            // override anywhere despite `SlruConfig`'s own doc comment
            // claiming "all env-overridable" — mirrors `protect_threshold`'s
            // exact pattern above. Default stays 0 (unchanged) unless
            // explicitly overridden.
            min_residency_ticks: std::env::var("LAIATH_EVICT_MIN_RESIDENCY_TICKS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            ..Default::default()
        };
        // Reserved extension point (§C8): match on LAIATH_EVICT_POLICY here
        // when a second impl lands. Today only `slru` exists.
        Box::new(DefaultSlruPolicy::new(cfg))
    }

    /// Read the eviction coupling mode from `LAIATH_EVICT_COUPLING` (§5.0/§8).
    fn coupling_from_env() -> crate::eviction_policy::EvictCoupling {
        std::env::var("LAIATH_EVICT_COUPLING")
            .ok()
            .map(|s| crate::eviction_policy::EvictCoupling::from_env_str(&s))
            .unwrap_or_default()
    }

    /// W4 — GDN spill policy from `LAIATH_GDN_SPILL_POLICY`. Default
    /// `WriteThrough` (spill every evicted/backed GDN snapshot): sparse +
    /// loss = expensive recurrent replay (see field doc).
    fn gdn_spill_policy_from_env() -> SpillPolicy {
        std::env::var("LAIATH_GDN_SPILL_POLICY")
            .ok()
            .map(|s| SpillPolicy::from_env_str(&s))
            .unwrap_or(SpillPolicy::WriteThrough)
    }

    /// W4 — KV spill policy from `LAIATH_KV_SPILL_POLICY`. Default
    /// `WriteThroughSelective{2}`: dense + loss = one missed zero-copy
    /// (no recompute), so spill selectively to save I/O.
    fn kv_spill_policy_from_env() -> SpillPolicy {
        std::env::var("LAIATH_KV_SPILL_POLICY")
            .ok()
            .map(|s| SpillPolicy::from_env_str(&s))
            .unwrap_or_default()
    }

    /// Current GDN spill trigger policy (observability / tests).
    pub fn gdn_spill_policy(&self) -> SpillPolicy {
        self.gdn_spill_policy
    }

    /// Current KV spill trigger policy (observability / tests).
    pub fn kv_spill_policy(&self) -> SpillPolicy {
        self.kv_spill_policy
    }

    /// Decide whether a snapshot/entry should be spilled to disk, given its
    /// `hit_count` and which `pool` it belongs to (pool-redesign §5.3 step 4 /
    /// §C8; W4 per-pool split). The three policies differ HERE:
    /// - `WriteBack`: spill iff it was ever reused (`hit_count > 0`); a
    ///   never-reused snapshot is dropped (the §5.3 "hit_count==0 -> drop directly" gate,
    ///   avoids write-amplification on one-shot prefixes).
    /// - `WriteThroughSelective { threshold }`: spill iff `hit_count >=
    ///   threshold` — stricter, only spill snapshots hot enough to likely be
    ///   re-hit (default threshold 2).
    /// - `WriteThrough`: always spill (no hit gate; highest hit-rate, highest
    ///   write-amplification).
    ///
    /// W4: GDN reads `gdn_spill_policy` (default `WriteThrough` — sparse, loss
    /// = replay), KV reads `kv_spill_policy` (default selective{2} — dense,
    /// loss = one missed zero-copy).
    fn should_spill_on_evict(&self, pool: SpillPool, hit_count: u64) -> bool {
        let policy = match pool {
            SpillPool::Gdn => self.gdn_spill_policy,
            SpillPool::Kv => self.kv_spill_policy,
        };
        match policy {
            SpillPolicy::WriteBack => hit_count > 0,
            SpillPolicy::WriteThroughSelective { threshold } => {
                hit_count >= threshold as u64
            }
            SpillPolicy::WriteThrough => true,
        }
    }

    /// Test-only override of BOTH spill policies (production reads env at
    /// `new`). Sets gdn + kv to the same policy — most tests don't care about
    /// the per-pool distinction; W4 tests use the per-pool setters below.
    pub fn set_spill_policy_for_test(&mut self, p: SpillPolicy) {
        self.gdn_spill_policy = p;
        self.kv_spill_policy = p;
    }

    /// W4 test-only — override just the GDN spill policy.
    pub fn set_gdn_spill_policy_for_test(&mut self, p: SpillPolicy) {
        self.gdn_spill_policy = p;
    }

    /// W4 test-only — override just the KV spill policy.
    pub fn set_kv_spill_policy_for_test(&mut self, p: SpillPolicy) {
        self.kv_spill_policy = p;
    }

    /// D5 test-only — override the KV eviction scoring policy (production
    /// always uses `RawLruPolicy`, see field doc).
    pub fn set_kv_evict_policy_for_test(
        &mut self,
        p: Box<dyn crate::eviction_policy::EvictionPolicy>,
    ) {
        self.kv_evict_policy = p;
    }

    /// D4 test-only — override the GDN in-window sample size (production
    /// always uses `GDN_PRIORITY_SAMPLE_WINDOW`, see field doc).
    pub fn set_gdn_sample_window_for_test(&mut self, w: usize) {
        self.gdn_sample_window = w;
    }

    /// S6: install block-release hook (see `BlockReleaseCallback` docs).
    /// Engines pass a closure over their `Arc<Mutex<KVCacheCoordinator>>`
    /// that walks the supplied HashSet<BlockId> and issues `pool.free(id)`
    /// for each. Must be installed BEFORE the first eviction to avoid
    /// leaking refcounts.
    pub fn set_block_release_hook(&self, hook: Option<BlockReleaseCallback>) {
        *self.block_release.lock().unwrap() = hook;
    }

    // ===== mamba_lru INV-SYNC helpers (pool-redesign §5.5 / D-5) =====
    //
    // INV-SYNC: `node.in_mamba_lru == (entry present && gdn_slot_ids non-empty)`.
    // INV-ORDER: every caller already holds the node WRITE lock; these helpers
    // then take the chain `Mutex` (node → chain, never reverse) and return.
    // The node-local flag is set/cleared by the caller under the write lock it
    // already holds (the `&mut RadixNode` it passes proves that).
    //
    // INV-NODE-ORDER (G-NEW-Y): separately from the above, whenever TWO node
    // locks are held simultaneously, they are acquired root→leaf (ancestor
    // before descendant) — with NO exception — everywhere in this file; see
    // `split_node`'s doc comment for the fix history. The two-node-hold sites
    // are `split_node` (write/write), `detach_child_if_still_reclaimable`
    // (write + non-blocking `try_write`), and the four read-only recursive
    // scanners (`collect_evictable_leaves`, `walk_node_stats` via `metrics`,
    // `eviction_debug_stats`, `gdn_node_dump`, all read/read). Every other
    // node-locking site in this file holds exactly ONE node lock at a time
    // (`insert`'s new-leaf path locks the fresh, not-yet-published leaf and
    // drops that guard BEFORE taking the parent's — not a simultaneous hold),
    // so they cannot participate in a node-lock cycle at all.

    /// Link a node at the tail (push if absent, touch-to-tail if present).
    /// Called when a node GAINS GDN slots (insert with GDN entry) or is hit.
    /// `node` must be the write-locked guard's `&mut`; `arc` is its handle;
    /// `path` is the node's full root-to-node token sequence (stored for
    /// root-walking eviction).
    fn mamba_lru_link_tail(
        &self,
        node: &mut RadixNode,
        arc: &Arc<RwLock<RadixNode>>,
        path: Vec<TokenId>,
    ) {
        let id = node.node_uid;
        let mut chain = self.mamba_lru.lock().unwrap();
        if node.in_mamba_lru {
            chain.move_to_tail(id);
        } else {
            chain.push_tail(id, arc, path);
            node.in_mamba_lru = true;
        }
    }

    /// Detach a node from the chain (strip / remove / reclaim). Clears the flag.
    fn mamba_lru_detach(&self, node: &mut RadixNode, _arc: &Arc<RwLock<RadixNode>>) {
        if !node.in_mamba_lru {
            return;
        }
        self.mamba_lru.lock().unwrap().remove(node.node_uid);
        node.in_mamba_lru = false;
    }

    /// G-NEW-U: detach `key` from `parent` iff the child there is still the
    /// exact node we examined AND still reclaimable (entry-less, childless,
    /// evictable). `remove_leaf` / `remove_leaf_inline` /
    /// `reclaim_empty_tombstones` each decide, from an earlier
    /// read/write-lock snapshot, that a child node is a stale tombstone and
    /// should be unlinked. Between that decision and an unconditional keyed
    /// `parent.children.remove(&key)`, a concurrent `insert` can land a fresh
    /// entry on the SAME node (in place — the node's `entry` field is
    /// mutated, the `Arc` in the parent's map is never replaced), so a pure
    /// `Arc::ptr_eq` identity check is insufficient (same `Arc`, entry now
    /// `Some`): the guard must re-check state, not just identity.
    ///
    /// Uses `try_write` (never blocking `write()`) on the child while holding
    /// the parent's write lock. The ACQUISITION ORDER here (parent, then
    /// child) already conforms to INV-NODE-ORDER (G-NEW-Y) — it is not an
    /// exception to it — so the `try_write` is not what makes this site
    /// deadlock-free; the ordering is. The `try_write` is kept for a
    /// SEPARATE reason: this is an opportunistic reclaim, so a contended
    /// child must make it decline rather than park the whole parent subtree
    /// behind someone else's child-lock hold (and it is belt-and-braces
    /// against any future out-of-order child acquisition, since a
    /// non-blocking acquire can never be the waiting edge of a cycle).
    /// Declining (returning `false`, no detach) on a state/identity
    /// mismatch is always safe on the RESOURCE side — the fresh entry a
    /// racing `insert` landed is never touched, so nothing over-releases —
    /// but it is NOT fully self-healing on the STRUCTURE side: the node
    /// just stays attached as a permanently-empty, entry-less tombstone.
    /// `reclaim_empty_tombstones` gets exactly one automatic retry at the
    /// two leaf call sites (it cascades from the same `(parent, key)`
    /// immediately after), but a decline reached from
    /// `reclaim_empty_tombstones` ITSELF has no further retry —
    /// `pick_lru_path`'s leaf scan filters out entry-less/resource-less
    /// nodes, so it can never re-surface one. Cost is bounded to one
    /// `RadixNode` allocation (no pool/GDN/disk resources — the entry was
    /// already `None`), reclaimed only if a later `insert` reuses the same
    /// key or the tree itself is dropped. `sweep_dangling` does NOT apply
    /// here — it only reaps chain links whose `Weak` upgrade already
    /// failed, not still-attached tree nodes.
    ///
    /// `mamba_lru_detach` here is a DEFENSIVE NO-OP for every current
    /// caller: chain membership is cleared unconditionally at `entry.take()`
    /// time in `remove_leaf`/`remove_leaf_inline` (see the INV-SYNC comments
    /// there), independent of whether this function's later parent-detach
    /// succeeds — chain membership is a function of `entry` presence alone
    /// (INV-SYNC), not of tree attachment, so it must not wait on this
    /// function's (possibly declined) detach decision.
    fn detach_child_if_still_reclaimable(
        &self,
        parent: &Arc<RwLock<RadixNode>>,
        key: TokenId,
        expect: &Arc<RwLock<RadixNode>>,
    ) -> bool {
        let mut parent = parent.write().unwrap();
        let cur = match parent.children.get(&key) {
            Some(c) => c.clone(),
            None => return false,
        };
        if !Arc::ptr_eq(&cur, expect) {
            return false;
        }
        let mut child = match cur.try_write() {
            Ok(guard) => guard,
            Err(_) => return false,
        };
        if child.entry.is_some() || !child.children.is_empty() || !child.is_evictable() {
            return false;
        }
        self.mamba_lru_detach(&mut child, &cur);
        drop(child);
        parent.children.remove(&key);
        true
    }

    /// Test/observability: current chain length (incl. not-yet-reaped danglers).
    pub fn mamba_lru_len(&self) -> usize {
        self.mamba_lru.lock().unwrap().len()
    }

    /// Background/test full dangling sweep. Returns count reaped.
    pub fn mamba_lru_sweep(&self) -> usize {
        self.mamba_lru.lock().unwrap().sweep_dangling()
    }

    /// DIAGNOSTIC (W1 wedge investigation): walk the whole tree and classify
    /// node KV-block ownership. Returns
    /// `(resident_leaf_blocks, resident_leaf_evictable_blocks, internal_blocks,
    ///   ondisk_routers, n_nodes)`:
    /// - `resident_leaf_blocks`: unique blocks held by Resident leaves
    /// - `resident_leaf_evictable_blocks`: subset on leaves that are evictable
    ///   (lock_ref==0, ref_count==0, not pinned) — these are what FaBlocks
    ///   pressure CAN reclaim. If this is ~0 while the pool is full, eviction
    ///   correctly returns None and the pool is genuinely out of reclaimable KV.
    /// - `internal_blocks`: unique blocks on internal (non-leaf) nodes
    /// - `ondisk_routers`: count of OnDisk router nodes (empty block_refs)
    /// - `n_nodes`: total nodes walked
    /// O(N) — diagnostic only.
    ///
    /// `#[doc(hidden)]`: NOT a stable API — `pub` only so the offload wedge
    /// integration tests (`tests/`) and the `LAIATH_OFFLOAD_TIMING` wedge_diag
    /// in the engine can reach it. Do not depend on the tuple shape.
    #[doc(hidden)]
    pub fn debug_block_ownership(&self) -> (usize, usize, usize, usize, usize) {
        fn recurse(
            node_ref: &Arc<RwLock<RadixNode>>,
            res_leaf: &mut std::collections::HashSet<BlockId>,
            res_leaf_evictable: &mut std::collections::HashSet<BlockId>,
            internal: &mut std::collections::HashSet<BlockId>,
            ondisk_routers: &mut usize,
            n_nodes: &mut usize,
        ) {
            let (children, is_leaf, evictable, entry, tier) = {
                let n = node_ref.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                (
                    n.children.values().cloned().collect::<Vec<_>>(),
                    n.is_leaf(),
                    n.is_evictable(),
                    n.entry.clone(),
                    n.entry.as_ref().map(|e| e.meta.tier),
                )
            };
            *n_nodes += 1;
            if let Some(e) = entry.as_ref() {
                if matches!(tier, Some(Tier::OnDisk)) {
                    *ondisk_routers += 1;
                }
                for layer in e.block_refs.iter() {
                    for &b in layer.iter() {
                        if is_leaf {
                            res_leaf.insert(b);
                            if evictable {
                                res_leaf_evictable.insert(b);
                            }
                        } else {
                            internal.insert(b);
                        }
                    }
                }
            }
            for c in &children {
                recurse(c, res_leaf, res_leaf_evictable, internal, ondisk_routers, n_nodes);
            }
        }
        let mut res_leaf = std::collections::HashSet::new();
        let mut res_leaf_evictable = std::collections::HashSet::new();
        let mut internal = std::collections::HashSet::new();
        let mut ondisk_routers = 0usize;
        let mut n_nodes = 0usize;
        recurse(
            &self.root,
            &mut res_leaf,
            &mut res_leaf_evictable,
            &mut internal,
            &mut ondisk_routers,
            &mut n_nodes,
        );
        (
            res_leaf.len(),
            res_leaf_evictable.len(),
            internal.len(),
            ondisk_routers,
            n_nodes,
        )
    }

    /// INV-SYNC whole-tree verifier (pool-redesign §5.5 / prd A-V4). Walks the
    /// entire tree and checks, for every node, that
    /// `node.in_mamba_lru == (entry present && gdn_slot_ids non-empty)`, AND
    /// that membership agrees with the chain: a node flagged `in_mamba_lru`
    /// must be present in the chain's link set, and vice-versa.
    ///
    /// Returns `Ok(node_count_checked)` or `Err(description)` on the first
    /// violation found. Tests call this after each mutation path
    /// (insert / match / strip / split / remove / reclaim) to assert the
    /// invariant survives. O(N) — test/diagnostics only, never on the hot path.
    ///
    /// LOCK ORDER WARNING (G-NEW-X, documented not fixed): this function
    /// holds `self.mamba_lru`'s chain mutex across the ENTIRE recursive walk
    /// while also taking each node's read lock — i.e. chain-then-node, the
    /// REVERSE of this file's mandated node-then-chain order (see the
    /// INV-ORDER comment near `mamba_lru_link_tail`/`mamba_lru_detach`).
    /// Currently safe only because every caller is test-only and always
    /// invoked from a quiescent point after all worker threads have joined
    /// (verified 2026-09-10 — zero non-test callers in the repo). Do NOT
    /// call this from production code or from a test before joining its
    /// threads without first fixing the lock order.
    pub fn verify_inv_sync(&self) -> Result<usize, String> {
        fn recurse(
            node_ref: &Arc<RwLock<RadixNode>>,
            chain: &crate::mamba_lru::MambaLruList,
            count: &mut usize,
        ) -> Result<(), String> {
            // Snapshot this node under its read lock, then recurse on
            // children (clone the child Arcs out so we don't hold a PARENT
            // node's lock while descending into children). This does NOT
            // preserve node→chain order overall — the chain lock is already
            // held by the caller for the whole walk; see the LOCK ORDER
            // WARNING on `verify_inv_sync` above (G-NEW-X).
            let (flag, has_slots, id, children) = {
                let n = node_ref.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let has_slots = n
                    .entry
                    .as_ref()
                    .is_some_and(|e| !e.gdn_slot_ids.is_empty());
                (
                    n.in_mamba_lru,
                    has_slots,
                    n.node_uid,
                    n.children.values().cloned().collect::<Vec<_>>(),
                )
            };
            *count += 1;
            if flag != has_slots {
                return Err(format!(
                    "INV-SYNC violation at node id={id:#x}: in_mamba_lru={flag} \
                     but gdn_slot_ids-non-empty={has_slots}"
                ));
            }
            if flag != chain.contains(id) {
                return Err(format!(
                    "INV-SYNC chain mismatch at node id={id:#x}: in_mamba_lru={flag} \
                     but chain.contains={}",
                    chain.contains(id)
                ));
            }
            for c in &children {
                recurse(c, chain, count)?;
            }
            Ok(())
        }
        let chain = self.mamba_lru.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut count = 0usize;
        recurse(&self.root, &chain, &mut count)?;
        Ok(count)
    }

    /// S6: install GDN-slot release hook (see `GdnReleaseCallback` docs).
    pub fn set_gdn_release_hook(&self, hook: Option<GdnReleaseCallback>) {
        *self.gdn_release.lock().unwrap() = hook;
    }

    /// NVMe offload: install the GDN spill hook (see `GdnSpillCallback`). The
    /// L4 closure enqueues a snapshot spill and returns the assigned `DiskId`s.
    pub fn set_gdn_spill_hook(&self, hook: Option<GdnSpillCallback>) {
        *self.gdn_spill.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// NVMe offload: install the KV spill hook (see `KvSpillCallback`). The L4
    /// closure gathers a leaf's FA blocks and enqueues an async write, returning
    /// the assigned `DiskId`. Enables KV demote-to-disk on FA pressure.
    pub fn set_kv_spill_hook(&self, hook: Option<KvSpillCallback>) {
        *self.kv_spill.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// True iff a KV spill hook is installed (offload active). Gates whether
    /// internal-node KV is exposed to FA-pressure eviction (W1-wedge fix): with
    /// no hook there is no demote path, so internal KV stays leaf-cascade-only.
    fn has_kv_spill_hook(&self) -> bool {
        self.kv_spill.lock().map(|h| h.is_some()).unwrap_or(false)
    }

    /// Host-RAM tier (ADR §3.3/§8 Wave 3): install the KV host-spill hook (see
    /// `KvHostSpillCallback`). The L4 closure gathers a leaf's FA blocks (or
    /// its SWA window only, per the per-invocation flag) into a pinned host
    /// buffer and returns the assigned `HostBlobId`. Enables T1 (host demote)
    /// on FA pressure / explicit `demote_path_kv_to_host`.
    pub fn set_kv_host_spill_hook(&self, hook: Option<KvHostSpillCallback>) {
        *self.kv_host_spill.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Mark the pool as an SWA pool: plain-FA host demotes decline (the
    /// window-only flavor stays allowed). Default false.
    pub fn set_kv_host_demote_swa_pool(&self, on: bool) {
        self.kv_host_demote_swa_pool.store(on, Ordering::Relaxed);
    }

    /// True iff a KV host-spill hook is installed (host tier active). Every
    /// T1 host-demote path MUST be a no-op when this is `false` — the single
    /// most important byte-identicality lever for this wave (mirrors
    /// `has_kv_spill_hook` for the disk tier).
    fn has_kv_host_spill_hook(&self) -> bool {
        self.kv_host_spill
            .lock()
            .map(|h| h.is_some())
            .unwrap_or(false)
    }

    /// Host-RAM tier: install the host-blob release hook (see
    /// `HostReleaseCallback`). MUST be installed whenever `kv_host_spill` is,
    /// or reclaimed entries leak their host blobs (mirrors
    /// `set_disk_release_hook`'s contract).
    pub fn set_host_release_hook(&self, hook: Option<HostReleaseCallback>) {
        *self.host_release.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Fire the host-release hook for a set of `HostBlobId`s (internal helper,
    /// mirrors `fire_disk_release`). No-op when no hook is installed or the
    /// slice is empty.
    fn fire_host_release(&self, ids: &[HostBlobId]) {
        if ids.is_empty() {
            return;
        }
        // G-2 fix: this is the single choke point every reclaim path already
        // routes a released `HostBlobId` through, so it is also the single
        // choke point for retiring that id's `host_kv_blob_kind` entry —
        // never leaving a stale mapping for an id that could later be
        // reissued by the L4 store.
        if let Ok(mut kinds) = self.host_kv_blob_kind.lock() {
            for id in ids {
                kinds.remove(&id.0);
            }
        }
        let cb = self.host_release.lock().ok().and_then(|hook| hook.clone());
        if let Some(cb) = cb {
            cb(ids);
            tracing::trace!(event = "radix_host_release", count = ids.len());
        }
    }

    /// Host-RAM tier T3 (ADR §5.2/§8 Wave 4): install the host-to-disk
    /// migration hook (see `HostKvToDiskCallback`). The L4 closure fetches a
    /// host blob's bytes and writes them to the disk store, returning the
    /// assigned `DiskId`. Only needed for the "no surviving `kv_disk_id`"
    /// half of T3 — the free-metadata-flip case works with no hook at all.
    pub fn set_host_kv_to_disk_hook(&self, hook: Option<HostKvToDiskCallback>) {
        *self.host_kv_to_disk.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Host-RAM tier (ADR §3.4/§6.6/§8 Wave 5): install the GDN host-spill
    /// hook (see `GdnHostSpillCallback`). Mirrors `set_gdn_spill_hook`'s
    /// pattern exactly (no `has_*` companion — the disk-tier GDN hook has
    /// none either; unlike the KV host hooks, which DO have a `has_*`
    /// companion because `demote_path_kv_to_host` needs to decide up front
    /// whether to skip straight to the disk-demote path — no GDN caller
    /// needs that same up-front branch, since `maybe_spill_gdn_host_then_disk`
    /// already tries host then falls through to disk internally).
    pub fn set_gdn_host_spill_hook(&self, hook: Option<GdnHostSpillCallback>) {
        *self.gdn_host_spill.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Host-RAM tier T3 (ADR §5.2/§8 Wave 5): install the GDN host-to-disk
    /// migration hook (see `HostGdnToDiskCallback`). Only needed for the "no
    /// surviving `gdn_disk_ids` entry" half of T3 — the free-metadata-flip
    /// case (WriteThrough already having a disk copy, §7.2) works with no
    /// hook at all.
    pub fn set_host_gdn_to_disk_hook(&self, hook: Option<HostGdnToDiskCallback>) {
        *self.host_gdn_to_disk.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// NVMe offload: install the event-gated-free hook (REVISED DESIGN principle
    /// 3, see `KvSpillWaitCallback`). MUST be installed whenever the zero-copy KV
    /// spill path is active, or a block could be freed + reused while the async
    /// writer is still reading its live USM → corrupt blob.
    pub fn set_kv_spill_wait_hook(&self, hook: Option<KvSpillWaitCallback>) {
        *self.kv_spill_wait.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Fire the event-gated-free hook for a `DiskId`: block until the async
    /// writer has finished reading the live blocks the caller is about to free
    /// (principle 3). No-op when no hook is installed (offload off) or when the
    /// id is no longer in the store's `writing_ids` (already landed, or an
    /// owned-payload spill that never registered) — so it is cheap to call
    /// defensively. G-NEW-P: call this on EVERY path that returns a
    /// disk-id-bearing entry's KV blocks to the pool, not just fresh spills —
    /// a `request_backup_node` write can still be in flight for a reused id.
    fn fire_kv_spill_wait(&self, disk_id: DiskId) {
        // F-1 fix: clone the `Arc` out and drop the lock guard BEFORE
        // invoking the callback — it blocks on `wait_spill_complete`, and
        // this must not run while the mutex is held (see field doc).
        let cb = self.kv_spill_wait.lock().ok().and_then(|hook| hook.clone());
        if let Some(cb) = cb {
            cb(disk_id);
        }
    }

    /// NVMe offload: install the disk-object release hook (see
    /// `DiskReleaseCallback`). MUST be installed whenever a spill hook is, or
    /// reclaimed entries leak their on-disk objects (pool-redesign §7.5).
    pub fn set_disk_release_hook(&self, hook: Option<DiskReleaseCallback>) {
        *self.disk_release.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Public: release on-disk objects by id (the L4 restore path calls this
    /// to unlink an object once it has been brought resident). Thin wrapper
    /// over the internal `fire_disk_release`.
    pub fn release_disk_objects(&self, ids: &[DiskId]) {
        self.fire_disk_release(ids);
    }

    /// Public: release host-RAM-resident blobs by id (the L4 T2 restore path,
    /// `state.rs::restore_kv_entry_from_host`, calls this to free a host
    /// blob's pinned allocation + budget reservation once its bytes have been
    /// brought device-resident). Thin wrapper over the internal
    /// `fire_host_release`, sibling of [`Self::release_disk_objects`].
    pub fn release_host_objects(&self, ids: &[HostBlobId]) {
        self.fire_host_release(ids);
    }

    /// Fire the disk-release hook for a set of `DiskId`s (internal helper used
    /// by every reclaim path that drops a disk-id-bearing entry). No-op when no
    /// hook is installed or the slice is empty.
    fn fire_disk_release(&self, ids: &[DiskId]) {
        if ids.is_empty() {
            return;
        }
        // F-1 fix: clone the `Arc` out and drop the lock guard BEFORE invoking
        // the callback — it runs `enqueue_unlink`, which fsyncs a manifest
        // record, and this must not run while the mutex is held (see field doc).
        let cb = self.disk_release.lock().ok().and_then(|hook| hook.clone());
        if let Some(cb) = cb {
            cb(ids);
            tracing::trace!(event = "radix_disk_release", count = ids.len());
        }
    }

    /// Cross-restart persistence: install the manifest-node hook (see
    /// `ManifestNodeCallback`). The L4 closure appends a `NODR` record so a
    /// fresh process can reinsert this node on rehydrate.
    pub fn set_manifest_node_hook(&self, hook: Option<ManifestNodeCallback>) {
        *self.manifest_node.lock().unwrap() = hook.map(std::sync::Arc::new);
    }

    /// Fire the manifest-node hook for an entry that has disk membership (KV
    /// on-disk and/or a spilled GDN ladder). No-op when no hook is installed or
    /// the entry has nothing on disk.
    fn fire_manifest_node(
        &self,
        tokens: &[TokenId],
        entry_token_len: usize,
        mtp_filled: bool,
        kv_disk_id: Option<DiskId>,
        gdn_disk_ids: &[(usize, DiskId)],
    ) {
        if kv_disk_id.is_none() && gdn_disk_ids.is_empty() {
            return;
        }
        // F-1 fix: clone the `Arc` out and drop the lock guard BEFORE invoking
        // the callback — it appends + fsyncs a manifest record, and this must
        // not run while the mutex is held (see field doc).
        let cb = self.manifest_node.lock().ok().and_then(|hook| hook.clone());
        if let Some(cb) = cb {
            cb(tokens, entry_token_len, mtp_filled, kv_disk_id, gdn_disk_ids);
            tracing::trace!(
                event = "radix_manifest_node",
                token_len = entry_token_len,
                has_kv = kv_disk_id.is_some(),
                n_gdn = gdn_disk_ids.len(),
            );
        }
    }

    /// Public: record a node's disk membership into the durable manifest. Called
    /// by the engine's finalize path when an entry is inserted carrying a spilled
    /// GDN ladder (the KV-demote path fires this internally). Thin wrapper over
    /// `fire_manifest_node`.
    pub fn record_manifest_node(
        &self,
        tokens: &[TokenId],
        entry_token_len: usize,
        mtp_filled: bool,
        kv_disk_id: Option<DiskId>,
        gdn_disk_ids: &[(usize, DiskId)],
    ) {
        self.fire_manifest_node(tokens, entry_token_len, mtp_filled, kv_disk_id, gdn_disk_ids);
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    /// Fix 2 (task 09-09, tombstone reachability). Search `node`'s subtree
    /// (its children and below — NOT `node` itself, which the caller already
    /// knows is entry-less) for the first descendant carrying an entry with
    /// a GDN snapshot at or below `matched_len`. Returns the chain of nodes
    /// from `node`'s child down to the donor (for the caller to push onto
    /// `path`, preserving `lock_ref`/unlock symmetry) plus the donor's entry.
    ///
    /// MVP = first qualifying descendant found, in deterministic (sorted by
    /// `TokenId`, NOT `HashMap` iteration) order; any qualifying descendant
    /// is correct because every node below `node` shares the exact
    /// `[0, matched_len)` prefix — see the design doc "Why any qualifying
    /// descendant is correct". Sorting makes cold-turn-recovery numbers
    /// reproducible across runs and pre-stages the S6 "deepest checkpoint
    /// across descendants" upgrade.
    fn find_snapshot_descendant(
        node: &Arc<RwLock<RadixNode>>,
        matched_len: usize,
    ) -> Option<DonorChain> {
        let mut children: Vec<(TokenId, Arc<RwLock<RadixNode>>)> = {
            let n = node.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            n.children.iter().map(|(k, v)| (*k, v.clone())).collect()
        };
        children.sort_by_key(|(k, _)| *k);
        for (_, child) in children {
            let entry_opt = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).entry.clone() };
            if let Some(entry) = entry_opt {
                if entry.gdn_slot_ids.iter().any(|(pos, _)| *pos <= matched_len) {
                    return Some((vec![child], entry));
                }
            }
            if let Some((mut sub_path, donor)) = Self::find_snapshot_descendant(&child, matched_len) {
                sub_path.insert(0, child);
                return Some((sub_path, donor));
            }
        }
        None
    }

    /// GDN-free tombstone KV donor: the nearest descendant of `node` (children
    /// in sorted `TokenId` order, a child's own entry before its subtree)
    /// whose entry is device-resident and holds blocks. Returns the chain from
    /// `node`'s child down to it plus the entry. The search reads at most
    /// [`FA_TOMBSTONE_DONOR_MAX_VISITS`] nodes (RV-11): a subtree with no
    /// Resident/Backed entry (e.g. an NVMe-offloaded tree) is not walked whole on
    /// every miss inside `match_prefix_and_lock`; an exhausted budget is a miss.
    fn find_kv_descendant(
        node: &Arc<RwLock<RadixNode>>,
    ) -> Option<DonorChain> {
        let mut budget = FA_TOMBSTONE_DONOR_MAX_VISITS;
        Self::find_kv_descendant_bounded(node, &mut budget)
    }

    fn find_kv_descendant_bounded(
        node: &Arc<RwLock<RadixNode>>,
        budget: &mut usize,
    ) -> Option<DonorChain> {
        let mut children: Vec<(TokenId, Arc<RwLock<RadixNode>>)> = {
            let n = node.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            n.children.iter().map(|(k, v)| (*k, v.clone())).collect()
        };
        children.sort_by_key(|(k, _)| *k);
        for (_, child) in &children {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let entry_opt = {
                child
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entry
                    .clone()
            };
            if let Some(entry) = entry_opt {
                if matches!(entry.meta.tier, Tier::Resident | Tier::Backed)
                    && entry.block_refs.iter().any(|l| !l.is_empty())
                {
                    return Some((vec![child.clone()], entry));
                }
            }
        }
        for (_, child) in children {
            if *budget == 0 {
                return None;
            }
            if let Some((mut sub_path, donor)) = Self::find_kv_descendant_bounded(&child, budget) {
                sub_path.insert(0, child);
                return Some((sub_path, donor));
            }
        }
        None
    }

    /// P7 (task 09-09 rev8, ancestor-walk residual-cold recovery). Search
    /// for a bit-identical donor starting at the matched/tombstone node `M`
    /// (`path[start_idx]`) and, failing that, walk UP `path` toward the
    /// root searching each on-path ancestor's OTHER child subtrees. Returns
    /// the chosen ancestor's index `k` in `path` (== `start_idx` when the
    /// donor is found in `M`'s own subtree — the unmodified Fix 2/P2
    /// behavior, so this is a strict extension, not a replacement), the
    /// donor chain (from `path[k]`'s child down to the donor, for the
    /// caller to splice onto `path`), and the donor entry. Deepest-first:
    /// the first (deepest) hit wins, for maximal reuse. Reaching the root
    /// (`path[0]`) with no hit returns `None` — cold, harmless (see design
    /// doc "Cost / risk").
    ///
    /// Verified status (2026-09): this cross-branch GDN-snapshot borrow was
    /// reverted by #1436 on the hypothesis it caused a live "OpenClaw
    /// tool-call loss". That hypothesis was REFUTED (see #1438): the loss
    /// is a backend-independent model/prompt/temperature adherence issue
    /// at temp=0.5 (builds 1169/1191/1192/1197 all drop ~0.6-0.75 of
    /// risk-frame `exec` calls; the OVMS reference backend sits at ~0.83
    /// too), not a laiath build regression — the 1191-good/1192-bad bisect
    /// was sampling variance. This function is a perf optimization only
    /// (recovers ~4 residual-cold turns/replay).
    ///
    /// State fidelity of the borrow is GPU-verified bit-exact: the borrowed
    /// `pos` is triple-floored to `<= d_k` (indexing a token-identical
    /// shared prefix), and a direct L0-V2 GPU dump of the borrowed forked
    /// GDN state vs. a cold prefill of the identical `tokens[0:snap_pos)`
    /// gave 0.0 max-abs diff across all 40 layers; temp=0 replay is
    /// byte-identical radix-on vs. radix-off. This clears the prior
    /// red-team CONDITIONAL for the measured adoption path.
    ///
    /// Scope note: the `k < start_idx` excluding sub-walk in
    /// `find_snapshot_descendant_excluding` was not directly GPU-measured
    /// (that would need a nested-prefix + eviction topology); it differs
    /// from the measured path only by a state-neutral child-skip and
    /// applies the same `pos <= d_k` cap in the same measured adoption
    /// block, so it is covered by composition.
    fn find_ancestor_snapshot_donor(
        path: &[Arc<RwLock<RadixNode>>],
        path_depths: &[usize],
        start_idx: usize,
    ) -> Option<(usize, NodeChain, Arc<PrefixEntry>)> {
        // Deepest iteration: M's own subtree — identical to Fix 2/P2.
        if let Some((chain, donor)) =
            Self::find_snapshot_descendant(&path[start_idx], path_depths[start_idx])
        {
            return Some((start_idx, chain, donor));
        }
        // Shallower ancestors: each A_i's children EXCEPT the already-
        // covered child `path[i + 1]` (its subtree was already searched, at
        // a cap >= d_i, so re-visiting it here would be redundant).
        let mut i = start_idx;
        while i > 0 {
            i -= 1;
            let covered = &path[i + 1];
            if let Some((chain, donor)) =
                Self::find_snapshot_descendant_excluding(&path[i], path_depths[i], covered)
            {
                return Some((i, chain, donor));
            }
        }
        None
    }

    /// Per-subtree DFS identical in shape to `find_snapshot_descendant`,
    /// except it skips one already-covered child (the branch toward the
    /// deeper node the ancestor walk started from) — see
    /// `find_ancestor_snapshot_donor`. `find_snapshot_descendant` itself is
    /// left unchanged, as its own doc comment promises.
    fn find_snapshot_descendant_excluding(
        node: &Arc<RwLock<RadixNode>>,
        matched_len: usize,
        excluded_child: &Arc<RwLock<RadixNode>>,
    ) -> Option<DonorChain> {
        let mut children: Vec<(TokenId, Arc<RwLock<RadixNode>>)> = {
            let n = node.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            n.children.iter().map(|(k, v)| (*k, v.clone())).collect()
        };
        children.sort_by_key(|(k, _)| *k);
        for (_, child) in children {
            if Arc::ptr_eq(&child, excluded_child) {
                continue;
            }
            let entry_opt = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).entry.clone() };
            if let Some(entry) = entry_opt {
                if entry.gdn_slot_ids.iter().any(|(pos, _)| *pos <= matched_len) {
                    return Some((vec![child], entry));
                }
            }
            if let Some((mut sub_path, donor)) = Self::find_snapshot_descendant(&child, matched_len) {
                sub_path.insert(0, child);
                return Some((sub_path, donor));
            }
        }
        None
    }

    /// Number of leading `tokens` that the tree's path structure still holds
    /// (edge tokens compared, entries and tiers ignored). Read locks only, one
    /// node at a time; no lock_ref, no LRU stamp, no pin expiry.
    pub fn path_present_len(&self, tokens: &[TokenId]) -> usize {
        let mut current = self.root.clone();
        let mut matched = 0usize;
        while matched < tokens.len() {
            let first = tokens[matched];
            let child = {
                let node = current
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let Some(child) = child else { break };
            let (common, full_edge) = {
                let n = child
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let rest = &tokens[matched..];
                let common = n
                    .tokens
                    .iter()
                    .zip(rest.iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                (common, common == n.tokens.len())
            };
            matched += common;
            if !full_edge {
                break;
            }
            current = child;
        }
        matched
    }

    /// Find the longest prefix match and atomically lock the path.
    /// On success, all nodes on the path have lock_ref incremented.
    /// Caller MUST call `unlock_path` or `unlock` when done.
    ///
    /// Pure lookup: this has NO issue-#520 caliber-A classification side
    /// effect (a single client request calls it several times internally —
    /// scheduler relookup, KV-tier restore re-match, mid-flight per-chunk
    /// share, `set_pinned`). Exactly one admission site per request calls
    /// `record_match_classification` on the final result instead. The
    /// legacy raw `prefix_hits`/`prefix_misses`/`donor_copies` atoms ARE
    /// still bumped here unconditionally (pre-#520 semantics).
    ///
    /// Fix 2 (task 09-09) caveat: when the match descended past a routing
    /// tombstone to borrow a donor entry (see the terminal-case handler
    /// below), the locked path includes the donor's
    /// descent chain, which is NOT reachable by re-walking `tokens` from the
    /// root (the tombstone's edge diverges from `tokens` before the donor).
    /// `unlock_path` CANNOT reconstruct this path — see its doc comment.
    /// Always prefer `unlock(&result)` (path-based, from the `MatchResult`
    /// this function returned) over `unlock_path` for any result that may
    /// have taken the tombstone-descend branch.
    ///
    /// S3 (2026-05-07) SGLang-aligned partial-match semantics:
    ///
    /// The returned `MatchResult` carries two length fields:
    ///   - `matched_len`     — token-level prefix shared between query and
    ///     the best entry reached. Bounded by
    ///     `entry.token_len` (we never walk past the
    ///     entry's stored prefix).
    ///   - `aligned_matched_len` — `matched_len` rounded DOWN to the
    ///     entry's `page_size`. This is the prefix
    ///     the caller can actually reuse: a full page
    ///     of KV is stored; a partial page at the
    ///     tail is NOT reusable (SGLang P2 boundary
    ///     rule — `floor(len/page) * page` cached).
    ///
    /// And `matched_blocks`: the first `aligned_matched_len / page_size`
    /// blocks from every FA layer of the entry. Caller takes ownership
    /// via `BlockPool.inc_ref`.
    ///
    /// Partial-edge matches (query diverges mid-edge) are now USABLE —
    /// we advance `matched_len` by the partially-matched prefix of the
    /// edge, and if the PARENT node carries a valid entry we back off
    /// to it and then attempt page-alignment on the parent's entry's
    /// `token_len`. This enables "Turn 2 query [SYS,U1,A1,U2] matches
    /// Turn 1 entry [SYS,U1,A1]" via the aligned prefix of the matched
    /// tokens even when the edges diverge mid-chat-template-boundary.
    pub fn match_prefix_and_lock(&self, tokens: &[TokenId]) -> MatchResult {
        let mut path: Vec<Arc<RwLock<RadixNode>>> = Vec::new();
        let mut matched_len: usize = 0;
        let mut best_entry: Option<Arc<PrefixEntry>> = None;
        let mut best_matched_len: usize = 0;
        let mut best_path_len: usize = 0;

        let mut current = self.root.clone();
        let mut remaining = tokens;
        // P7 (task 09-09 rev8, ancestor-walk): parallel to `path`, records
        // the cumulative `matched_len` AT the node pushed to the same index
        // — i.e. each on-path node/ancestor's shared-prefix depth. Needed by
        // the terminal-case ancestor walk below to cap reuse at the correct
        // ancestor depth (see design doc "Key correctness insight").
        let mut path_depths: Vec<usize> = Vec::new();

        while !remaining.is_empty() {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&remaining[0]).cloned()
            };

            let child = match child {
                Some(c) => c,
                None => break,
            };

            let (match_len, is_partial) = {
                let child_node = child.read().unwrap();
                let edge_len = child_node.tokens.len();
                let cmp_len = edge_len.min(remaining.len());
                let mut m = 0;
                while m < cmp_len && child_node.tokens[m] == remaining[m] {
                    m += 1;
                }
                (m, m < edge_len)
            };

            if is_partial {
                // Partial edge match — query and child's edge share
                // `match_len` tokens then diverge. SGLang S3 semantics:
                // the child's entry DOES cover the matched prefix (its
                // KV is paged, so block_refs[..match_len/page] is
                // reusable regardless of the full edge_len). We claim
                // the child's entry as best_entry with
                // best_matched_len = matched_len + match_len, and the
                // caller-side `aligned_matched_len` computation will
                // floor it to page_size before handing out matched_blocks.
                //
                // This is the fix for the WL-02 multi-turn bug: Turn 1
                // inserts an entry with edge_len=391; Turn 2 query
                // diverges mid-edge at ~263 tokens. Pre-fix code break'd
                // without claiming the entry → matched_len stayed 0 →
                // no hit → radix appeared broken on every multi-turn
                // workload.
                //
                // GDN state safety: GdnStatePool snapshot corresponds
                // to entry.token_len (the full edge end), NOT
                // partial-match position. So we deliberately DO NOT
                // set best_path_len here (no lock acquired on child),
                // and the lookup's `from_radix_hit` caller should
                // check whether its aligned_matched_len == entry.token_len
                // before assuming GDN state is usable — if not,
                // GDN must recompute. For FA-only reuse (the common
                // wl-02 case) partial match is sound.
                let child_entry_opt = {
                    let child_node = child.read().unwrap();
                    let entry_opt = child_node.entry.clone();
                    child_node.hit_count.fetch_add(1, Ordering::Relaxed);
                    child_node.last_access.store(self.tick(), Ordering::Relaxed);
                    entry_opt
                };
                if let Some(entry) = child_entry_opt {
                    // Push the partial-match child onto path so its
                    // lock_ref is bumped; caller's unlock walks the
                    // same path.
                    path.push(child.clone());
                    best_entry = Some(entry);
                    best_matched_len = matched_len + match_len;
                    best_path_len = path.len();
                    path_depths.push(best_matched_len);
                } else {
                    // Fix 2 (task 09-09): the partial match landed on a
                    // routing tombstone (post-split mid-node, entry=None).
                    // Push it onto path (lock symmetry with unlock) and
                    // fold its shared depth into `matched_len` so the
                    // terminal-case handler below can attempt a
                    // descend-past-tombstone donor borrow — `path.last()`
                    // (== this tombstone) is the walk's starting point.
                    path.push(child.clone());
                    matched_len += match_len;
                    path_depths.push(matched_len);
                }
                break;
            }

            // Full edge match — descend.
            path.push(child.clone());
            matched_len += match_len;
            path_depths.push(matched_len);
            remaining = &remaining[match_len..];

            // Check if this node has a valid entry (not tombstone).
            {
                let child_node = child.read().unwrap();
                if child_node.entry.is_some() {
                    best_entry = child_node.entry.clone();
                    best_matched_len = matched_len;
                    best_path_len = path.len();
                }
                child_node.hit_count.fetch_add(1, Ordering::Relaxed);
                child_node.last_access.store(self.tick(), Ordering::Relaxed);
            }

            current = child;
        }

        // Fix 2 (task 09-09) + P7 (ancestor-walk, rev8): terminal-case
        // donor-borrow handling. The walk can finish in states worth a
        // donor search:
        //
        //   (a) `best_entry.is_none()` (tombstone miss) — the walk stopped
        //       at a routing tombstone via one of two break paths: (1)
        //       full-edge match down to a tombstone, then no matching child
        //       (`matched_len` advanced onto it above), or (2) a
        //       partial-edge match against the tombstone's OWN merged edge
        //       (`matched_len` folded above). Either way the tombstone `M`
        //       is `path.last()` and every descendant below it shares the
        //       exact `[0, matched_len)` prefix.
        //
        //   (b) `best_entry.is_some()` but the matched entry's own
        //       `gdn_slot_ids` carries no snapshot at or below
        //       `best_matched_len` (P7 rev8): GDN is non-truncatable, so a
        //       deep KV match with no shallow-enough fork point is wasted —
        //       the picker returns `snap_pos=None` and BOTH FA and GDN
        //       recompute from 0. A sibling-ancestor donor that DOES carry a
        //       shallow snapshot is strictly better and never a regression
        //       (this case is fully cold today without one). Require
        //       `gdn_slot_ids` non-empty so an FA-only entry ("empty
        //       ladder") never fires this — this codebase has no separate
        //       boolean feature flag for the reachability mechanism (Fix
        //       2/P2 is unconditional), so the non-empty-ladder check IS
        //       the gate.
        //
        // `find_ancestor_snapshot_donor` searches the matched/tombstone
        // node `M`'s OWN subtree first — this reduces EXACTLY to Fix 2's
        // shipped in-subtree search (case (a)'s deepest iteration) — then
        // walks `path` UP toward the root, at each on-path ancestor `A_i`
        // (depth `d_i` from `path_depths`) searching `A_i`'s OTHER children
        // (excluding the already-covered branch toward `M`) for a donor
        // whose GDN snapshot sits at or below `d_i`. This is safe without a
        // token comparison: any descendant of an on-path ancestor `A_i`
        // shares `A_i`'s prefix `query[0, d_i)` by construction (radix
        // children are keyed by first token, so two distinct children of
        // `A_i` diverge exactly at `d_i`) — see design doc "Key correctness
        // insight".
        //
        // red-team F2 (task 09-09): the search reads a candidate donor's
        // `entry`/`gdn_slot_ids` here, but `ref_count`/`lock_ref` aren't
        // bumped until the tail below (~15 lines down) — a window where the
        // donor looks evictable (ref_count==0, lock_ref==0) to a concurrent
        // eviction call. NON-ISSUE: `laiath-engine::state.rs` runs a SINGLE
        // "laiath-engine-driver" OS thread (`driver()` spawns it once,
        // `driver_loop` is the sole consumer of its `Receiver`) that
        // processes one request end-to-end at a time — this is the same
        // documented invariant the pre-existing entry-bearing hot path
        // already relies on (its own clone-then-bump window, `:1354`-ish
        // above this comment vs. the ref_count bump ~15 lines below, has
        // identical shape and has always been safe under this invariant).
        // `evict_one_lru`/`evict_one_gdn_from_chain` are only invoked from
        // that same driver thread (e.g. `gdn_state_pool.rs::alloc_with_evict_kind`,
        // called from the prefill/generate path, which is itself inline on
        // the driver thread — see `state.rs` call sites and its many
        // "driver thread is the sole consumer" SAFETY comments), so no
        // concurrent match↔evict race exists. Do not add a concurrent pin
        // here without re-deriving this invariant no longer holds.
        let ancestor_walk_start: Option<usize> = if best_entry.is_none() && matched_len > 0 {
            Some(path.len() - 1)
        } else if let Some(ref entry) = best_entry {
            let has_ladder = !entry.gdn_slot_ids.is_empty();
            let has_shallow_snap = entry
                .gdn_slot_ids
                .iter()
                .any(|(pos, _)| *pos <= best_matched_len);
            (has_ladder && !has_shallow_snap).then(|| best_path_len - 1)
        } else {
            None
        };

        if let Some(start_idx) = ancestor_walk_start {
            if let Some((k, donor_chain, donor_entry)) =
                Self::find_ancestor_snapshot_donor(&path, &path_depths, start_idx)
            {
                let d_k = path_depths[k];
                // Drop the M-ward tail (`path[k+1..]`, never locked or
                // unlocked) and splice in the ancestor's donor chain
                // (`A_k`'s child .. donor). `A_k` itself is kept exactly
                // once by `truncate` — the chain starts at its child, so no
                // double-push and no gap for `lock_ref`/unlock symmetry.
                path.truncate(k + 1);
                path.extend(donor_chain);
                best_entry = Some(donor_entry);
                best_matched_len = d_k;
                best_path_len = path.len();
            }
        }

        // GDN-free tombstone KV donor (switch `fa_tombstone_donor`, Gemma 4
        // only, default on for Gemma 4 (no GDN), env 0/false/off disables): every descendant of the tombstone `path.last()`
        // shares `[0, matched_len)` and an entry's first blocks hold that
        // prefix's KV, so the nearest device-resident descendant entry serves
        // the shared prefix (no GDN state involved).
        if best_entry.is_none()
            && matched_len > 0
            && self.fa_tombstone_donor.load(Ordering::Relaxed)
        {
            if let Some(m) = path.last().cloned() {
                if let Some((chain, donor)) = Self::find_kv_descendant(&m) {
                    path.extend(chain);
                    best_entry = Some(donor);
                    best_matched_len = matched_len;
                    best_path_len = path.len();
                }
            }
        }

        // Backtrack to best entry position (handles tombstones from splits
        // + aligns to the entry whose `token_len` ≤ matched_len).
        if let Some(ref entry) = best_entry {
            path.truncate(best_path_len);
            // Lock the path (increment lock_ref on each node).
            for node_ref in &path {
                let node = node_ref.read().unwrap();
                node.lock_ref.fetch_add(1, Ordering::Relaxed);
            }
            entry.meta.ref_count.fetch_add(1, Ordering::Relaxed);
            self.prefix_hits.fetch_add(1, Ordering::Relaxed);
            self.donor_copies.fetch_add(1, Ordering::Relaxed);

            // INV-SYNC mount #2 (match-touch): the matched entry node, if it
            // carries GDN slots, is touched to the chain tail (hottest) so the
            // GDN LRU reflects reuse (§5.5). A touch doesn't change membership
            // (`in_mamba_lru` stays true), so a read lock + chain lock suffice
            // — no node write lock, INV-ORDER preserved.
            if let Some(entry_node_ref) = path.last() {
                // Read membership flag AND uid together under one read lock, so
                // the id can't drift from the flag. `move_to_tail` is a no-op if
                // the uid was concurrently removed — never re-adds (D-5 fix:
                // monotonic uid means no ABA re-add of a recycled address).
                let member_id = {
                    let n = entry_node_ref.read().unwrap();
                    if n.in_mamba_lru { Some(n.node_uid) } else { None }
                };
                if let Some(id) = member_id {
                    self.mamba_lru.lock().unwrap().move_to_tail(id);
                }
            }

            // S3: compute aligned_matched_len and matched_blocks.
            // The entry's snapshot covers exactly `entry.token_len`
            // tokens. Our matched_len ≤ entry.token_len (we walked to
            // the entry node). aligned_matched_len = floor(
            // min(matched_len, entry.token_len) / page_size ) * page_size.
            //
            // Edge case: page_size == 0 (token-only entry, no paged KV).
            // In that mode the entry is a "metric record" with empty
            // block_refs; aligned_matched_len degenerates to matched_len
            // (we expose the full match) and matched_blocks stays empty.
            let effective_match = best_matched_len.min(entry.token_len);
            let aligned_matched_len = if entry.page_size == 0 {
                effective_match
            } else {
                (effective_match / entry.page_size as usize) * entry.page_size as usize
            };
            let matched_blocks: Vec<Vec<BlockId>> = if aligned_matched_len == 0
                || entry.block_refs.is_empty()
            {
                Vec::new()
            } else {
                let n_blocks = aligned_matched_len / entry.page_size as usize;
                entry.block_refs.iter()
                    .map(|layer| {
                        let take = n_blocks.min(layer.len());
                        layer[..take].to_vec()
                    })
                    .collect()
            };

            MatchResult {
                matched_len: best_matched_len,
                aligned_matched_len,
                matched_blocks,
                entry: best_entry,
                path,
            }
        } else {
            self.prefix_misses.fetch_add(1, Ordering::Relaxed);
            MatchResult {
                matched_len: 0,
                aligned_matched_len: 0,
                matched_blocks: Vec::new(),
                entry: None,
                path: Vec::new(),
            }
        }
    }

    /// Release the lock on a previously matched path.
    pub fn unlock(&self, result: &MatchResult) {
        if let Some(ref entry) = result.entry {
            let prev = entry.meta.ref_count.fetch_sub(1, Ordering::AcqRel);
            // Issue #1468: last holder of an entry that `insert` detached
            // mid-flight owes it its pool-ref release.
            if prev == 1 {
                self.release_detached_entry_refs(entry);
            }
        }
        for node_ref in &result.path {
            let node = node_ref.read().unwrap();
            node.lock_ref.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Issue #520 caliber-A counters (`prefix_match_hits` /
    /// `prefix_match_partial` / `prefix_match_misses` / `kv_memory_saved`).
    /// Caliber: count by ACTUAL KV reuse.
    ///   - hollow hit (`result.aligned_matched_len == 0`, zero blocks
    ///     reused) or no tree match at all (`result.entry.is_none()`) →
    ///     counts as a MISS (no prefill saved).
    ///   - hit (`result.matched_len == prompt_len`): the ENTIRE query
    ///     prompt was found in the tree and ≥1 aligned block was reused →
    ///     full prefix reuse. The unavoidable sub-page tail remainder
    ///     (`result.aligned_matched_len < prompt_len` because KV is
    ///     page-blocked) does NOT demote a full match — otherwise
    ///     `hit_rate` reads ~0 even while radix actively reuses KV.
    ///   - partial (`result.matched_len < prompt_len`): a shared prefix
    ///     matched, then the prompt diverged from the cached content.
    ///
    /// #hits and #partial are mutually exclusive ⇒ `hit_rate ≤ 1`.
    ///
    /// MUST be called EXACTLY ONCE per radix-eligible client request, at
    /// the request's admission site, on the final (post-KV-restore)
    /// `MatchResult` — never from a plain lookup. `match_prefix_and_lock`
    /// itself never classifies; internal re-matches (scheduler relookup,
    /// mid-flight per-chunk share, `set_pinned`) must never call this.
    pub fn record_match_classification(&self, result: &MatchResult, prompt_len: usize) {
        let Some(ref entry) = result.entry else {
            self.prefix_match_misses.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if result.aligned_matched_len == 0 {
            // Hollow hit — no blocks reused; treated as miss.
            self.prefix_match_misses.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let is_partial = result.matched_len < prompt_len;
        if is_partial {
            self.prefix_match_partial.fetch_add(1, Ordering::Relaxed);
        } else {
            self.prefix_match_hits.fetch_add(1, Ordering::Relaxed);
        }
        // #8: bytes saved = ACTUALLY reused aligned blocks × bytes/block.
        // One contribution per unique reused BlockId across FA layers
        // (matches the dedup the entry's `kv_bytes` accounting uses). Use
        // the first layer's reused-block count × the entry's per-block
        // byte share. A hollow hit is already handled above, so
        // `result.aligned_matched_len > 0` here.
        let reused_blocks: usize = result
            .matched_blocks
            .first()
            .map(|l| l.len())
            .unwrap_or(0);
        if reused_blocks > 0 && entry.page_size > 0 {
            // entry.kv_bytes covers all blocks across all FA layers for
            // token_len tokens. Per reused-block byte share = kv_bytes /
            // total_blocks. total_blocks = sum over layers of block
            // count. Approximate the saved share by the fraction of the
            // entry's blocks we actually reused.
            let total_blocks: usize = entry
                .block_refs
                .iter()
                .map(|l| l.len())
                .sum::<usize>()
                .max(1);
            let reused_total: usize = result
                .matched_blocks
                .iter()
                .map(|l| l.len())
                .sum();
            let saved = (entry.meta.kv_bytes as u128)
                .saturating_mul(reused_total as u128)
                / (total_blocks as u128);
            self.kv_memory_saved
                .fetch_add(saved as u64, Ordering::Relaxed);
        }
    }

    /// Issue #1468 — release the pool refs of an entry that `insert`'s
    /// same-path overwrite detached from the tree while in-flight matchers
    /// still held it (`meta.orphaned`). Called by the LAST holder's unlock, so
    /// the GDN slots / KV blocks the entry names stay alive for as long as
    /// anyone can still fork or install them. `orphaned.swap(false)` is the
    /// claim: a no-op for every normal (still-installed) entry, and fires the
    /// hooks exactly once for a detached one.
    ///
    /// The release SETS are re-derived here from the entry itself, deduped
    /// identically to the overwrite site (one logical slot/block may appear at
    /// several snapshot positions / layers; the hooks `dec_ref` once per id
    /// forwarded, so duplicates would over-release).
    fn release_detached_entry_refs(&self, entry: &Arc<PrefixEntry>) {
        if !entry.meta.orphaned.swap(false, Ordering::AcqRel) {
            return;
        }
        if !entry.block_refs.is_empty() {
            let unique_ids: std::collections::HashSet<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .collect();
            if !unique_ids.is_empty() {
                if let Ok(hook) = self.block_release.lock() {
                    if let Some(ref cb) = *hook {
                        cb(&unique_ids, entry.mtp_filled);
                    }
                }
            }
        }
        if !entry.gdn_slot_ids.is_empty() {
            let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
            let mut ids: Vec<GdnSlotId> = Vec::new();
            for (_, s) in entry.gdn_slot_ids.iter() {
                if seen.insert(s.0) {
                    ids.push(*s);
                }
            }
            if let Ok(hook) = self.gdn_release.lock() {
                if let Some(ref cb) = *hook {
                    cb(&ids);
                }
            }
        }
        tracing::debug!(
            event = "radix_detached_entry_released",
            token_len = entry.token_len,
            gdn_slots = entry.gdn_slot_ids.len(),
        );
    }

    /// Unlock a path by walking the tree from root to `matched_len` tokens deep.
    /// Used when the original MatchResult is no longer available (deferred unlock).
    ///
    /// INCOMPATIBLE with a Fix 2 (task 09-09) tombstone-descend result: this
    /// re-walk follows `tokens` from the root and can only reach nodes on
    /// the query's own edge path, but a tombstone-descend result's locked
    /// path additionally includes the donor's descent chain (a DIFFERENT
    /// branch than `tokens` takes past the tombstone — that's the whole
    /// point of borrowing a donor below a divergence). Re-walking `tokens`
    /// would decrement `lock_ref` on the wrong nodes (or none, if the
    /// donor's branch is never reached) and leave the donor chain's
    /// `lock_ref` stuck. Always use `unlock(&result)` (the path-based
    /// variant, from the original `MatchResult`) for any result that may
    /// have taken the tombstone-descend branch. (No current callers in this
    /// workspace as of task 09-09 — kept as documented dead code rather than
    /// deleted since it is a `pub fn` on the crate's public API surface.)
    pub fn unlock_path(&self, tokens: &[TokenId], matched_len: usize) {
        let query = &tokens[..matched_len];
        let mut current = self.root.clone();
        let mut remaining = query;

        while !remaining.is_empty() {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&remaining[0]).cloned()
            };
            let child = match child {
                Some(c) => c,
                None => break,
            };

            let edge_len = {
                let child_node = child.read().unwrap();
                child_node.lock_ref.fetch_sub(1, Ordering::Relaxed);
                if remaining.len() <= child_node.tokens.len() {
                    // This is the last node — also decrement entry ref_count.
                    if let Some(ref entry) = child_node.entry {
                        let prev = entry.meta.ref_count.fetch_sub(1, Ordering::AcqRel);
                        // Issue #1468 — same last-holder duty as `unlock`.
                        if prev == 1 {
                            self.release_detached_entry_refs(entry);
                        }
                    }
                }
                child_node.tokens.len()
            };

            remaining = &remaining[edge_len.min(remaining.len())..];
            current = child;
        }
    }

    /// Insert a prefix entry for the given token sequence.
    pub fn insert(&self, tokens: &[TokenId], entry: PrefixEntry) {
        let entry_bytes = entry.byte_size();
        let entry_kv = entry.meta.kv_bytes;
        let entry_gdn = entry.meta.gdn_bytes;
        let mut entry = Arc::new(entry);
        let mut current = self.root.clone();
        let mut remaining = tokens;

        while !remaining.is_empty() {
            let first_token = remaining[0];

            let child = {
                let node = current.read().unwrap();
                node.children.get(&first_token).cloned()
            };

            match child {
                None => {
                    // No child with this first token — create a new leaf.
                    let leaf = RadixNode::new_leaf(remaining.to_vec(), Some(entry.clone()), self.tick());
                    let leaf_arc = Arc::new(RwLock::new(leaf));
                    // INV-SYNC mount #1 (insert): link the new leaf into
                    // mamba_lru iff it carries GDN slots (§5.5). Done under
                    // the leaf's own write lock (node → chain order).
                    if !entry.gdn_slot_ids.is_empty() {
                        let mut leaf_node = leaf_arc.write().unwrap();
                        self.mamba_lru_link_tail(&mut leaf_node, &leaf_arc, tokens.to_vec());
                    }
                    let mut node = current.write().unwrap();
                    node.children.insert(first_token, leaf_arc);
                    self.total_bytes.fetch_add(entry_bytes, Ordering::Relaxed);
                    self.kv_bytes.fetch_add(entry_kv, Ordering::Relaxed);
                    self.gdn_bytes.fetch_add(entry_gdn, Ordering::Relaxed);
                    tracing::trace!(
                        event = "radix_insert",
                        token_len = tokens.len(),
                        byte_size = entry_bytes,
                        kv_bytes = entry_kv,
                        gdn_bytes = entry_gdn,
                    );
                    return;
                }
                Some(child_ref) => {
                    let (edge_match_len, edge_len) = {
                        let child_node = child_ref.read().unwrap();
                        let edge = &child_node.tokens;
                        let cmp_len = edge.len().min(remaining.len());
                        let mut m = 0;
                        while m < cmp_len && edge[m] == remaining[m] {
                            m += 1;
                        }
                        (m, edge.len())
                    };

                    if edge_match_len < edge_len {
                        // Partial match — need to split.
                        self.split_node(&current, first_token, &child_ref, edge_match_len);
                        // After split, retry from current (the mid-node is now a child).
                        continue;
                    }

                    // Full edge match — descend.
                    remaining = &remaining[edge_match_len..];
                    if remaining.is_empty() {
                        // We've consumed all tokens. Update this node's entry.
                        // S6: if there was an OLD entry, release its pool
                        // refs before overwriting — otherwise same-prefix
                        // double-insert (SGLang "Turn 1 then Turn 1 again")
                        // leaks the old entry's block/gdn refs forever.
                        // G-NEW-Q refinement (2026-09-10): the identity
                        // snapshot (`old_entry_clone`) and the new-entry
                        // install still happen under ONE continuous
                        // write-lock hold (no read lock, no unlock/relock in
                        // between) — that is what closes the original TOCTOU
                        // (nothing else can observe or mutate this node
                        // between the snapshot and the swap). The *expensive*
                        // release-set derivation (building the deduped
                        // `old_block_release`/`old_gdn_release` from
                        // `old_entry_clone`), however, does NOT need lock
                        // protection: `old_entry_clone` is an independent
                        // `Arc<PrefixEntry>` clone, and the only fields it
                        // reads (`block_refs`, `gdn_slot_ids`, `mtp_filled`)
                        // are plain owned data with no interior mutability
                        // (only `meta` holds atomics, and the derivation never
                        // touches `meta`), so reading them after the lock
                        // drops yields the exact same result as reading them
                        // under the lock — only
                        // slower for other threads if done inside. Measured
                        // (release build, 80 layers x 8192 blocks = 655k ids,
                        // i.e. 128k tokens at page_size 16): with the dedup
                        // INSIDE the lock a concurrent reader of this node
                        // stalled up to 4.16 ms; with it moved below
                        // `drop(child_node)` the max stall is 57 µs and no
                        // longer grows with prefix length (the total `insert`
                        // wall time is unchanged — the compute moved off the
                        // lock, it did not get cheaper). Absolute figures are
                        // machine-dependent; the shape-independence is the
                        // point. See G-NEW-T in the authoritative architecture
                        // doc for the full before/after measurements.
                        // FIX E (TOCTOU close, C1) still applies: the old
                        // entry's GDN slots/disk
                        // objects/KV blocks must NOT be released until AFTER
                        // the write lock has swapped the NEW entry in and
                        // been dropped — the disk-carry decision below (which
                        // depends on and rewrites the NEW `entry` about to be
                        // installed) stays under the lock; only the pure
                        // old-side dedup is deferred — matching the
                        // swap-then-release ordering already used at sites
                        // A/B/C/D in this file.
                        let mut child_node = child_ref.write().unwrap();
                        let old_entry_clone = child_node.entry.clone();
                        let mut old_disk: Vec<DiskId> = Vec::new();
                        // Wave-3-audit Gap 1: the host tier's sibling of
                        // `old_disk` — the fresh overwrite entry never
                        // inherits a `HostResident` old entry's `kv_host_id`
                        // (a `HostResident` old entry always fails
                        // `old_has_gpu_copy` below, so it can never reach the
                        // `can_inherit` branch), so it must be released here
                        // or it orphans, mirroring `fire_disk_release`'s
                        // exact discipline for `old_disk` below.
                        let mut old_host: Vec<HostBlobId> = Vec::new();
                        if let Some(ref old) = old_entry_clone {
                            if let Some(host_id) = old.kv_host_id {
                                old_host.push(host_id);
                            }
                            // G-3 fix (defensive; currently INERT — `gdn_host_ids`
                            // has no producer until Wave 5, so this is always
                            // empty today): mirror the `kv_host_id` release
                            // immediately above for GDN's host-spilled snapshot
                            // ids too, so this overwrite site doesn't silently
                            // become a live leak the moment Wave 5 starts
                            // populating `gdn_host_ids`. This entry-overwrite
                            // never carries the old node's `gdn_host_ids`
                            // forward (see `gdn_host_ids: Vec::new()` below), so
                            // every one of them must be released here exactly
                            // like `old_disk`'s GDN handling further down.
                            old_host.extend(old.gdn_host_ids.iter().map(|(_, h)| *h));
                            // NVMe offload (pool-redesign §7.5): the old entry's
                            // on-disk objects are NOT carried by the fresh
                            // overwrite entry → release them or they orphan. The
                            // new entry, if it spilled, holds its own fresh ids.
                            //
                            // WRITE-AMPLIFICATION FIX (2026-06-07): a same-prefix
                            // re-finalize (temp=0, "Turn 1 then Turn 1 again") at
                            // the SAME path overwrites a `Backed` node with a fresh
                            // `Resident`/no-disk entry. Blindly releasing the old
                            // disk objects then forced the next hit to re-spill the
                            // SAME 62.8 MB GDN + KV — measured 3× re-spill of
                            // byte-identical content across 4 identical requests,
                            // defeating W2's whole "back up once" guarantee. Disk
                            // objects are CONTENT-ADDRESSED by (tokens, pos, kind)
                            // (disk_backing.rs `object_path`), and the path +
                            // token_len are identical here, so the prior objects
                            // are still valid for the new entry. CARRY them onto
                            // `entry` instead of dropping, when the new entry is the
                            // fresh-finalize shape (no disk ids of its own) and the
                            // content length matches. Only carry a GDN disk id whose
                            // `pos` the new entry also holds a GPU slot for (so an
                            // eviction/restore stays coherent); release the rest.
                            // Carry ONLY when the old node still holds its GPU copy
                            // (Resident/Backed) — that is the same-prefix re-finalize
                            // (temp=0) write-amplification case. An OnDisk node was
                            // EVICTED (GPU gone): a fresh insert genuinely supersedes
                            // it and its disk object may hold stale content, so it
                            // MUST be released (orphan-free) — never carried.
                            let old_has_gpu_copy =
                                old.meta.tier == Tier::Resident || old.meta.tier == Tier::Backed;
                            // §6.2: under the offload disk-ladder design the
                            // new (fresh-finalize) entry ALREADY carries its own
                            // `gdn_disk_ids` (spilled at finalize + inherited),
                            // so the legacy `entry.gdn_disk_ids.is_empty()` gate
                            // would refuse to inherit and the `else` branch would
                            // release the old node's ladder — but the MERGE below
                            // is what preserves a complete ladder across a
                            // same-prefix re-finalize. Allow inherit as long as
                            // the content length matches and KV isn't already
                            // self-supplied; the GDN merge is union-based and
                            // idempotent (dedup by pos), so a non-empty new
                            // ladder is fine.
                            let can_inherit = old_has_gpu_copy
                                && old.token_len == entry.token_len
                                && entry.kv_disk_id.is_none()
                                // RT-28: a target-only disk copy of an AR-filled
                                // entry is never carried into a draft-filled one.
                                && (old.mtp_filled || !entry.mtp_filled);
                            if can_inherit {
                                // KV: carry if the new entry has GPU KV blocks the
                                // disk object can mirror; else release (orphan-safe).
                                let new_has_kv = entry
                                    .block_refs
                                    .iter()
                                    .any(|l| !l.is_empty());
                                let carry_kv = if new_has_kv { old.kv_disk_id } else { None };
                                if old.kv_disk_id.is_some() && carry_kv.is_none() {
                                    old_disk.push(old.kv_disk_id.unwrap());
                                }
                                // GDN: MERGE the old node's on-disk ladder with
                                // the new entry's own disk ids (union by pos).
                                // §6.2: the snapshot ladder lives ON DISK (keep=0
                                // / finalize-spill), so an old disk position is
                                // valid for the new entry REGARDLESS of whether
                                // the new entry holds a resident slot there — both
                                // name the same content-addressed (tokens,pos)
                                // object (identical shared prefix). Carrying only
                                // positions with a NEW RESIDENT slot (the prior
                                // logic) dropped the entire ladder under keep=0
                                // (no resident slots) → surviving entry had an
                                // EMPTY ladder → next-turn sel_pos=-1 → cold
                                // prefill → KV pool exhaustion (NodeBB turn
                                // 10/12). A position the new entry ALSO supplies
                                // (resident or its own disk id) is already
                                // covered → skip the old (release it); otherwise
                                // carry the old disk id forward.
                                // Decide, per old on-disk GDN position, whether to
                                // CARRY it onto the new entry or RELEASE it:
                                //   - new entry has a RESIDENT slot at this pos
                                //     → carry (dual-state: resident + disk copy of
                                //       the same content; dropping the disk id
                                //       would lose the backup). [refinalize test]
                                //   - new entry already has its OWN disk id at this
                                //     pos → release the old (duplicate referent of
                                //     the same content-addressed object).
                                //   - pos NOT covered AND the new entry HAS a GDN
                                //     dimension (some slot/disk) → carry: it is a
                                //     real finalize entry CONTINUING the ladder, and
                                //     the deep disk position is byte-identical
                                //     shared prefix. [NodeBB multi-turn: keep=0
                                //     leaves no resident slots, so the ladder lives
                                //     only on disk and must survive re-finalize]
                                //   - new entry has NO GDN at all (pure KV-only
                                //     supersede) → release the whole old ladder.
                                //     [overwrite_releases_old_disk_objects contract]
                                let new_has_gdn = !entry.gdn_slot_ids.is_empty()
                                    || !entry.gdn_disk_ids.is_empty();
                                let new_resident_pos: std::collections::HashSet<usize> =
                                    entry.gdn_slot_ids.iter().map(|(p, _)| *p).collect();
                                let new_disk_pos: std::collections::HashSet<usize> =
                                    entry.gdn_disk_ids.iter().map(|(p, _)| *p).collect();
                                let mut carried_gdn: Vec<(usize, DiskId)> =
                                    entry.gdn_disk_ids.clone();
                                for (p, d) in old.gdn_disk_ids.iter() {
                                    if new_disk_pos.contains(p) {
                                        // New entry already supplies its OWN disk id
                                        // at this pos (already in carried_gdn) →
                                        // release the old duplicate referent.
                                        old_disk.push(*d);
                                        continue;
                                    }
                                    let carry = new_resident_pos.contains(p) || new_has_gdn;
                                    if carry {
                                        carried_gdn.push((*p, *d));
                                    } else {
                                        // Pure KV-only supersede (no GDN dimension)
                                        // → release the whole old ladder.
                                        old_disk.push(*d);
                                    }
                                }
                                carried_gdn.sort_by_key(|(p, _)| *p);
                                // Rebuild the stored entry with the carried disk
                                // state (the `entry` Arc is immutable). HONEST TIER
                                // (mirror of request_backup_node): `Backed` only when
                                // KV is actually on disk + GPU-mirrored; else stay
                                // `Resident` (dual-state GDN-on-disk is the
                                // `restore_gdn_snapshot_from_disk` shape, still
                                // Resident). A later eviction of a carried-Backed
                                // node reuses kv_disk_id (no re-spill — the W2
                                // guarantee, now preserved across re-finalize).
                                if carry_kv.is_some() || !carried_gdn.is_empty() {
                                    let new_tier = if carry_kv.is_some() {
                                        Tier::Backed
                                    } else {
                                        Tier::Resident
                                    };
                                    // PrefixEntry holds atomics → no derive(Clone);
                                    // rebuild field-by-field (mirrors
                                    // request_backup_node's swap) reading the fresh
                                    // entry's fields and substituting disk state.
                                    // D15a: the fresh insert never has a window of
                                    // its own, so carry the OLD entry's window index
                                    // iff the resulting kv_disk_id (`carry_kv`) is
                                    // unchanged from the old entry's kv_disk_id.
                                    let swa_window_ids = if carry_kv == old.kv_disk_id {
                                        old.swa_window_ids.clone()
                                    } else {
                                        Vec::new()
                                    };
                                    entry = Arc::new(PrefixEntry {
                                        token_len: entry.token_len,
                                        meta: PrefixMeta {
                                            tier: new_tier,
                                            ..PrefixMeta::copy_of(&entry.meta)
                                        },
                                        block_refs: entry.block_refs.clone(),
                                        gdn_slot_ids: entry.gdn_slot_ids.clone(),
                                        page_size: entry.page_size,
                                        mtp_filled: entry.mtp_filled,
                                        gdn_disk_ids: carried_gdn,
                                        gdn_host_ids: Vec::new(),
                                        kv_disk_id: carry_kv,
                                        kv_host_id: None,
                                        swa_window_ids,
                                        mtp_block_refs: entry.mtp_block_refs.clone(),
                                    });
                                }
                            } else {
                                // Cannot inherit (content changed or the new entry
                                // already carries its own disk ids) → release all
                                // old disk objects as before.
                                old_disk.extend(old.gdn_disk_ids.iter().map(|(_, d)| *d));
                                if let Some(kv_d) = old.kv_disk_id {
                                    if entry.kv_disk_id != Some(kv_d) {
                                        old_disk.push(kv_d);
                                    }
                                }
                            }
                        }
                        let (old_bytes, old_kv, old_gdn) = child_node
                            .entry
                            .as_ref()
                            .map(|e| (e.byte_size(), e.meta.kv_bytes, e.meta.gdn_bytes))
                            .unwrap_or((0, 0, 0));
                        // placement_hints overwrite carry: the
                        // replacement keeps the old entry's hint holders so a
                        // re-finalized p2/p3 path stays protected and a later p0
                        // release cannot underflow.
                        if let Some(old_e) = child_node.entry.as_ref() {
                            let m = &entry.meta;
                            m.session_ref.fetch_add(
                                old_e.meta.session_ref.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            m.hint_p2_refs.fetch_add(
                                old_e.meta.hint_p2_refs.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            m.hint_p3_refs.fetch_add(
                                old_e.meta.hint_p3_refs.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            m.priority.fetch_max(
                                old_e.meta.priority.load(Ordering::Relaxed),
                                Ordering::Relaxed,
                            );
                            // The hold generation travels with the refs it guards.
                            let old_gen = old_e.meta.hint_gen.load(Ordering::Relaxed);
                            if old_gen != 0 {
                                m.hint_gen.store(old_gen, Ordering::Relaxed);
                            }
                            // A p3 node stays pinned across the
                            // overwrite. Its PinRecord (keyed by path) and charge
                            // are untouched, so the pin is carried by value here
                            // (no `pins` lock under the node write lock).
                            if old_e.meta.hint_p3_refs.load(Ordering::Relaxed) > 0 {
                                m.pinned.store(
                                    old_e.meta.pinned.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                            }
                        }
                        child_node.entry = Some(entry.clone());
                        child_node.last_access.store(self.tick(), Ordering::Relaxed);
                        // INV-SYNC mount #1 (insert-overwrite): the old entry's
                        // GDN slots are released below (after this write lock
                        // drops, FIX E); re-sync the node's chain membership to
                        // the NEW entry now, under this same write lock (§5.5).
                        if !entry.gdn_slot_ids.is_empty() {
                            self.mamba_lru_link_tail(&mut child_node, &child_ref, tokens.to_vec());
                        } else {
                            self.mamba_lru_detach(&mut child_node, &child_ref);
                        }
                        // Adjust counters.
                        if old_bytes > 0 {
                            self.total_bytes.fetch_sub(old_bytes, Ordering::Relaxed);
                            self.kv_bytes.fetch_sub(old_kv, Ordering::Relaxed);
                            self.gdn_bytes.fetch_sub(old_gdn, Ordering::Relaxed);
                        }
                        self.total_bytes.fetch_add(entry_bytes, Ordering::Relaxed);
                        self.kv_bytes.fetch_add(entry_kv, Ordering::Relaxed);
                        self.gdn_bytes.fetch_add(entry_gdn, Ordering::Relaxed);
                        // FIX E: the new entry is now installed and the write lock
                        // dropped here — only NOW release the OLD entry's blocks/
                        // GDN slots/disk objects. The disk-release set (`old_disk`)
                        // was computed above under the lock (it depends on/rewrites
                        // the new `entry`); the block/GDN release sets are derived
                        // below, purely from `old_entry_clone` (see the comment at
                        // the top of this arm for why that derivation is safe and
                        // deliberately deferred past the lock drop).
                        drop(child_node);
                        let mut old_block_release: Option<(std::collections::HashSet<BlockId>, bool)> = None;
                        let mut old_gdn_release: Option<Vec<GdnSlotId>> = None;
                        if let Some(ref old) = old_entry_clone {
                            if !old.block_refs.is_empty() {
                                let unique_ids: std::collections::HashSet<BlockId> = old
                                    .block_refs
                                    .iter()
                                    .flat_map(|layer| layer.iter().copied())
                                    .collect();
                                if !unique_ids.is_empty() {
                                    old_block_release = Some((unique_ids, old.mtp_filled));
                                }
                            }
                            if !old.gdn_slot_ids.is_empty() {
                                // Dedupe — one logical slot may appear at multiple
                                // snapshot positions; the hook dec_refs once per id
                                // forwarded, so duplicates would over-release a
                                // still-live slot. Symmetric with `remove_leaf` /
                                // `strip_gdn_from_node`.
                                let mut seen: std::collections::HashSet<u32> =
                                    std::collections::HashSet::new();
                                let mut ids: Vec<GdnSlotId> = Vec::new();
                                for (_, s) in old.gdn_slot_ids.iter() {
                                    if seen.insert(s.0) {
                                        ids.push(*s);
                                    }
                                }
                                old_gdn_release = Some(ids);
                            }
                        }
                        // G-NEW-P FIX (2026-09-16): event-gated free (REVISED
                        // DESIGN principle 3) on the overwrite path. The OLD
                        // entry's `kv_disk_id` may name a zero-copy backup
                        // object whose async writer is STILL reading these very
                        // blocks' live USM (`request_backup_node` spills and
                        // returns without waiting, leaving the node `Backed`
                        // with the GPU copy resident). Returning the blocks to
                        // the pool here would let the writer stream a REUSED
                        // block into that object. Critical on THIS path
                        // specifically: the `carry_kv` branch above hands
                        // `old.kv_disk_id` to the NEW entry, so the object is
                        // NOT unlinked — it survives as the new entry's
                        // restorable backup with the wrong bytes in it (and this
                        // is exactly the same-prefix re-finalize case that
                        // branch exists for). Fired only when we actually
                        // release blocks, and a no-op once the id has left the
                        // store's `writing_ids`. Placed AFTER `drop(child_node)`
                        // — this blocks on I/O and must never run under the node
                        // write lock (INV-ORDER).
                        if old_block_release.is_some() {
                            if let Some(kv_d) =
                                old_entry_clone.as_ref().and_then(|o| o.kv_disk_id)
                            {
                                self.fire_kv_spill_wait(kv_d);
                            }
                        }
                        // Issue #1468: `match_prefix_and_lock` hands callers an
                        // `Arc<PrefixEntry>` clone and counts them in
                        // `meta.ref_count`; that count is the ONLY thing
                        // protecting the pool refs the entry names, and every
                        // eviction path honours it (`is_evictable`). This
                        // overwrite used to release them regardless, so a
                        // concurrent same-prefix finalize freed GDN slots /KV
                        // blocks still being forked by an in-flight matcher
                        // (`from_radix_hit` → `fork_from` on a refcount-0 slot:
                        // panic in debug, silent slot resurrection in release).
                        // Hand the release duty to the last holder's `unlock`
                        // instead; `orphaned` is set BEFORE re-reading
                        // `ref_count` so a holder unlocking concurrently either
                        // sees the flag (and releases) or is already gone (and we
                        // release) — never neither, never both.
                        let defer_to_last_holder = if let Some(ref old) = old_entry_clone {
                            old.meta.orphaned.store(true, Ordering::Release);
                            if old.meta.ref_count.load(Ordering::Acquire) == 0 {
                                // No in-flight holder: claim the duty back and
                                // release inline (pre-#1468 behaviour).
                                !old.meta.orphaned.swap(false, Ordering::AcqRel)
                            } else {
                                true
                            }
                        } else {
                            false
                        };
                        if !defer_to_last_holder {
                            if let Some((ref ids, mtp_filled)) = old_block_release {
                                if let Ok(hook) = self.block_release.lock() {
                                    if let Some(ref cb) = *hook {
                                        cb(ids, mtp_filled);
                                    }
                                }
                            }
                            if let Some(ref ids) = old_gdn_release {
                                if let Ok(hook) = self.gdn_release.lock() {
                                    if let Some(ref cb) = *hook {
                                        cb(ids);
                                    }
                                }
                            }
                        } else {
                            tracing::debug!(
                                event = "radix_overwrite_release_deferred",
                                token_len = tokens.len(),
                                gdn_slots = old_gdn_release.as_ref().map(|v| v.len()).unwrap_or(0),
                                holders = old_entry_clone
                                    .as_ref()
                                    .map(|o| o.meta.ref_count.load(Ordering::Relaxed))
                                    .unwrap_or(0),
                            );
                        }
                        self.fire_disk_release(&old_disk);
                        self.fire_host_release(&old_host);
                        tracing::trace!(
                            event = "radix_insert",
                            token_len = tokens.len(),
                            byte_size = entry_bytes,
                            kv_bytes = entry_kv,
                            gdn_bytes = entry_gdn,
                        );
                        return;
                    }
                    current = child_ref;
                }
            }
        }
    }

    /// Insert `entry` at `tokens` only when no entry exists there (WP4b).
    /// Never overwrites, so it never releases an old entry's refs and is safe
    /// under the coordinator guard. Returns `Err(entry)` untouched when the
    /// node at `tokens` already holds an entry. An empty `tokens` is `Err`.
    #[allow(clippy::result_large_err)] // `Err` hands the rejected entry back untouched (API contract)
    pub fn insert_if_absent(
        &self,
        tokens: &[TokenId],
        entry: PrefixEntry,
    ) -> Result<(), PrefixEntry> {
        if tokens.is_empty() {
            return Err(entry);
        }
        let entry_bytes = entry.byte_size();
        let entry_kv = entry.meta.kv_bytes;
        let entry_gdn = entry.meta.gdn_bytes;
        let entry = Arc::new(entry);
        let mut current = self.root.clone();
        let mut remaining = tokens;

        // Unique `Arc` -> `PrefixEntry` again (never installed on `Err`).
        fn unwrap_entry(entry: Arc<PrefixEntry>) -> PrefixEntry {
            match Arc::try_unwrap(entry) {
                Ok(e) => e,
                Err(_) => unreachable!("insert_if_absent holds the only Arc"),
            }
        }

        while !remaining.is_empty() {
            let first_token = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first_token).cloned()
            };
            match child {
                None => {
                    let leaf =
                        RadixNode::new_leaf(remaining.to_vec(), Some(entry.clone()), self.tick());
                    let leaf_arc = Arc::new(RwLock::new(leaf));
                    let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                    if node.children.contains_key(&first_token) {
                        // A concurrent insert created this edge: re-descend.
                        drop(node);
                        continue;
                    }
                    if !entry.gdn_slot_ids.is_empty() {
                        let mut leaf_node = leaf_arc.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                        self.mamba_lru_link_tail(&mut leaf_node, &leaf_arc, tokens.to_vec());
                    }
                    node.children.insert(first_token, leaf_arc);
                    self.total_bytes.fetch_add(entry_bytes, Ordering::Relaxed);
                    self.kv_bytes.fetch_add(entry_kv, Ordering::Relaxed);
                    self.gdn_bytes.fetch_add(entry_gdn, Ordering::Relaxed);
                    tracing::trace!(
                        event = "radix_insert_if_absent",
                        token_len = tokens.len(),
                        byte_size = entry_bytes,
                    );
                    return Ok(());
                }
                Some(child_ref) => {
                    let (edge_match_len, edge_len) = {
                        let child_node = child_ref.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                        let edge = &child_node.tokens;
                        let cmp_len = edge.len().min(remaining.len());
                        let mut m = 0;
                        while m < cmp_len && edge[m] == remaining[m] {
                            m += 1;
                        }
                        (m, edge.len())
                    };
                    if edge_match_len < edge_len {
                        self.split_node(&current, first_token, &child_ref, edge_match_len);
                        continue;
                    }
                    remaining = &remaining[edge_match_len..];
                    if remaining.is_empty() {
                        let mut child_node = child_ref.write().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if child_node.entry.is_some() {
                            drop(child_node);
                            return Err(unwrap_entry(entry));
                        }
                        child_node.entry = Some(entry.clone());
                        child_node.last_access.store(self.tick(), Ordering::Relaxed);
                        if !entry.gdn_slot_ids.is_empty() {
                            self.mamba_lru_link_tail(&mut child_node, &child_ref, tokens.to_vec());
                        }
                        self.total_bytes.fetch_add(entry_bytes, Ordering::Relaxed);
                        self.kv_bytes.fetch_add(entry_kv, Ordering::Relaxed);
                        self.gdn_bytes.fetch_add(entry_gdn, Ordering::Relaxed);
                        tracing::trace!(
                            event = "radix_insert_if_absent",
                            token_len = tokens.len(),
                            byte_size = entry_bytes,
                        );
                        return Ok(());
                    }
                    current = child_ref;
                }
            }
        }
        // Unreachable for a non-empty `tokens`; keep the entry intact.
        Err(unwrap_entry(entry))
    }

    /// Plan §K6-a: attach the GDN snapshot `(pos, slot)` to the entry stored at
    /// exactly `prefix` (the prompt-offset hint leader's publish found an entry
    /// there without a snapshot at `pos`). Takes the write lock of that one
    /// node only; no leaf mutex, no coordinator guard, no `inc_ref`, no `free`
    /// and no release hook. The entry is replaced by a copy (same tier, block
    /// refs and ids), so it is attached only when nothing can hold the old Arc:
    /// `ref_count == 0`, `lock_ref == 0` and `Tier::Resident`; anything else is
    /// `NoEntry`. Byte counters are unchanged (the publish entry carries
    /// `gdn_bytes` 0 too).
    pub fn attach_gdn_snapshot(&self, prefix: &[TokenId], pos: usize, slot: GdnSlotId) -> GdnAttach {
        if prefix.is_empty() {
            return GdnAttach::NoEntry;
        }
        let mut current = self.root.clone();
        let mut remaining = prefix;
        let node_arc = loop {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&remaining[0]).cloned()
            };
            let Some(child) = child else { return GdnAttach::NoEntry };
            let edge_len = {
                let c = child.read().unwrap();
                let l = c.tokens.len();
                if l == 0 || l > remaining.len() || c.tokens[..] != remaining[..l] {
                    return GdnAttach::NoEntry;
                }
                l
            };
            remaining = &remaining[edge_len..];
            if remaining.is_empty() {
                break child;
            }
            current = child;
        };
        let mut node = node_arc.write().unwrap();
        let Some(old) = node.entry.clone() else { return GdnAttach::NoEntry };
        if old.token_len != prefix.len() {
            return GdnAttach::NoEntry;
        }
        if old.gdn_slot_ids.iter().any(|(p, _)| *p == pos) {
            return GdnAttach::Present;
        }
        if old.meta.ref_count.load(Ordering::Relaxed) != 0
            || node.lock_ref.load(Ordering::Relaxed) != 0
            || old.meta.tier != Tier::Resident
        {
            return GdnAttach::NoEntry;
        }
        let mut gdn_slot_ids = old.gdn_slot_ids.clone();
        let was_empty = gdn_slot_ids.is_empty();
        let at = gdn_slot_ids.partition_point(|(p, _)| *p < pos);
        gdn_slot_ids.insert(at, (pos, slot));
        node.entry = Some(Arc::new(PrefixEntry {
            token_len: old.token_len,
            meta: PrefixMeta::copy_of(&old.meta),
            block_refs: old.block_refs.clone(),
            gdn_slot_ids,
            page_size: old.page_size,
            mtp_filled: old.mtp_filled,
            gdn_disk_ids: old.gdn_disk_ids.clone(),
            gdn_host_ids: old.gdn_host_ids.clone(),
            kv_disk_id: old.kv_disk_id,
            kv_host_id: old.kv_host_id,
            swa_window_ids: old.swa_window_ids.clone(),
            mtp_block_refs: old.mtp_block_refs.clone(),
        }));
        if was_empty {
            self.mamba_lru_link_tail(&mut node, &node_arc, prefix.to_vec());
        }
        GdnAttach::Attached
    }

    /// Cross-restart persistence: reinsert a node recovered from the durable
    /// manifest as a `tier=OnDisk` entry (no GPU residency — `block_refs`,
    /// `gdn_slot_ids`, `mtp_block_refs` are all empty). On a fresh process this
    /// rebuilds the radix tree so `match_prefix_and_lock` finds the prefix and
    /// the engine's existing restore-from-disk path (KV + GDN) fires on the hit.
    ///
    /// `tokens` is the full insert key; `entry_token_len` the persisted boundary;
    /// `kv_disk_id`/`gdn_disk_ids` the recovered disk membership. The caller
    /// (engine adapter) is responsible for issuing one `retain_disk_object` per
    /// referenced disk id on the store, so `path_refs` matches a fresh run (the
    /// store seeds `path_refs=0` on rehydrate). Inserts the entry with the same
    /// machinery as `insert` (so split/merge stays correct for nested prefixes).
    pub fn reinsert_ondisk(
        &self,
        tokens: &[TokenId],
        entry_token_len: usize,
        page_size: u32,
        mtp_filled: bool,
        kv_disk_id: Option<DiskId>,
        gdn_disk_ids: Vec<(usize, DiskId)>,
    ) {
        let entry = PrefixEntry {
            token_len: entry_token_len,
            meta: PrefixMeta { tier: Tier::OnDisk, ..Default::default() },
            block_refs: Vec::new(),
            gdn_slot_ids: Vec::new(),
            page_size,
            mtp_filled,
            gdn_disk_ids,
            gdn_host_ids: Vec::new(),
            kv_disk_id,
            kv_host_id: None,
            // D15a: post-restart SWA window reuse via this index is not yet
            // implemented (D15b, deferred) — so a rehydrated node's window is
            // always treated as absent even if the manifest's disk object is
            // in fact a KvSwaWindow; this is fail-closed (a cold prefill on
            // the affected boundary after a restart), not a correctness bug.
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        };
        self.insert(tokens, entry);
    }

    /// Split a node at `split_pos`. Creates a new mid-node with the prefix,
    /// and the original node becomes the suffix child.
    /// If the original node has an entry, the mid-node inherits it (with
    /// truncated token_len) so that prefix sharing works immediately after
    /// the first divergent insert.
    ///
    /// G-NEW-Y: acquires `parent.write()` BEFORE `child_ref.write()`
    /// (ancestor-before-descendant), matching every read-only tree scanner
    /// in this file (`collect_evictable_leaves`, `walk_node_stats`,
    /// `eviction_debug_stats`, `gdn_node_dump`), which all take a parent's
    /// read lock and hold it across a recursive descent into child read
    /// locks. Previously this was the ONLY child-then-parent site in the
    /// file, which formed a lock-order inversion against those scanners:
    /// this fn parked on `write(parent)` while holding `write(child)`, a
    /// scanner parked on `read(child)` while holding `read(parent)` —
    /// deadlock, no third thread required. The whole file now uses one
    /// consistent root->leaf node-lock order with NO exceptions (see
    /// INV-NODE-ORDER above `mamba_lru_link_tail` for the full site list;
    /// `detach_child_if_still_reclaimable` also acquires parent-then-child,
    /// its `try_write` is an opportunistic-decline device, not an
    /// order exception).
    ///
    /// Both locks are re-validated after acquisition (identity under the
    /// parent lock, `split_pos` bounds under the child lock) since another
    /// thread may have raced a concurrent split of the same edge between
    /// `insert` computing `split_pos` under a since-dropped child READ lock
    /// and each of this fn's locks landing; on a mismatch this fn silently
    /// declines (drops guards, returns) and relies on `insert`'s
    /// unconditional `continue` after calling `split_node` to re-descend
    /// and converge naturally. The decline is total — it happens strictly
    /// BEFORE any mutation, so a declined split leaves zero partial state.
    /// The bounds half is not merely defensive: pre-fix it was a live
    /// panic, reproduced by `tests/radix_lock_order_test.rs` against the
    /// old code ("index out of bounds: the len is 0 but the index is 0" at
    /// `suffix_tokens[0]`, when a racing split had already shortened the
    /// edge to exactly `split_pos`).
    fn split_node(
        &self,
        parent: &Arc<RwLock<RadixNode>>,
        child_key: TokenId,
        child_ref: &Arc<RwLock<RadixNode>>,
        split_pos: usize,
    ) {
        // G-NEW-Y: parent lock FIRST (INV-NODE-ORDER), and held unbroken
        // through the `children.insert` at the end of this fn — do not
        // drop/relock it in between (that was the pre-fix shape and it is
        // what reopens both the inversion and the TOCTOU below).
        let mut parent_node = parent.write().unwrap();
        // Identity revalidation (same pattern as
        // `detach_child_if_still_reclaimable`): a racing split of this same
        // edge may already have swapped a mid-node in under `child_key`, in
        // which case `child_ref` is now detached and splitting it would
        // mutate a node that is no longer in the tree AND overwrite the
        // winner's mid-node. Decline; `insert` re-descends.
        match parent_node.children.get(&child_key) {
            Some(cur) if Arc::ptr_eq(cur, child_ref) => {}
            _ => return,
        }

        let mut child_node = child_ref.write().unwrap();
        // `split_pos` was computed by `insert` under a child READ lock that
        // has since been dropped, so it can be stale even when the identity
        // check above passes (a racing split shortens this node's `tokens`
        // IN PLACE, keeping the same `Arc`). Revalidate before ANY use:
        //   * `split_pos > tokens.len()` → slicing panic below;
        //   * `split_pos == tokens.len()` → empty suffix → `suffix_tokens[0]`
        //     panics (observed pre-fix: "len is 0 but the index is 0");
        //   * `split_pos == 0` → degenerate empty-token mid-node.
        // All three are declines, not panics — `insert`'s unconditional
        // `continue` re-reads the edge and converges.
        if split_pos == 0 || split_pos >= child_node.tokens.len() {
            return;
        }

        let prefix_tokens = child_node.tokens[..split_pos].to_vec();
        let suffix_tokens = child_node.tokens[split_pos..].to_vec();
        let suffix_first = suffix_tokens[0];

        // Mid-node is a TOMBSTONE (entry=None). GDN state in the child's entry
        // corresponds to processing all of child.tokens (before split), which
        // doesn't match the mid-node's prefix-length position. Since GDN state
        // is non-truncatable (sequential recurrence), the mid-node cannot
        // inherit a valid entry. It becomes a routing-only node.
        // The ORIGINAL entry stays with the suffix child (at its original
        // token_len = parent.prefix_tokens.len() + suffix_tokens.len()).

        // Child becomes the suffix.
        child_node.tokens = suffix_tokens;

        // INV-SYNC mount #5 (split): NO-OP for mamba_lru (D-2). The mid-node is
        // a fresh tombstone (entry=None ⇒ in_mamba_lru=false, set by new_leaf)
        // and the suffix keeps the ORIGINAL child `Arc` (same allocation
        // address = same chain identity), so its membership and links are
        // preserved automatically. There is NOTHING to migrate — design §5.5's
        // "migrate gdn_slot_ids on split" is over-spec for the post-#494 split
        // where mid is always a tombstone. Do not add migration code.
        // Create mid-node as tombstone (no entry).
        let mut mid = RadixNode::new_leaf(prefix_tokens, None, 0);
        // #494 fix (2026-06-02): do NOT copy lock_ref onto the mid node.
        //
        // The previous code COPIED the child's lock_ref onto the new mid node
        // while ALSO leaving it on the (now-suffix) child. A lock taken by
        // `match_prefix_and_lock` is released by `unlock`, which decrements
        // lock_ref on the exact `Arc<RwLock<RadixNode>>` handles captured in
        // `MatchResult.path` — i.e. the ORIGINAL child node. The copied count
        // on the mid node was never in any MatchResult.path, so it was NEVER
        // decremented → a permanent phantom lock on the internal mid node.
        // Under concurrent multi-session forking (each fork splits a node a
        // peer holds locked) these phantom locks accumulated (observed 56-65
        // stuck-locked internal nodes with only max_concurrent=2 in flight),
        // pinning ~1000 FA blocks the eviction path could never reclaim →
        // BlockPool exhaustion → spurious 503s (#494 root cause #3).
        //
        // Correct semantics: the child keeps its lock_ref (the locking request
        // still holds that exact node via its MatchResult.path; the split only
        // reassigned the child's `tokens`, not its identity). The mid node is a
        // tombstone (entry=None) that always has the suffix child, so it is
        // never a leaf and the leaf-based eviction never removes it while a
        // descendant is live. It therefore needs no lock_ref of its own.
        mid.hit_count = AtomicU64::new(child_node.hit_count.load(Ordering::Relaxed));
        mid.last_access = AtomicU64::new(child_node.last_access.load(Ordering::Relaxed));
        // Mid's child is the original (now suffix) node.
        mid.children.insert(suffix_first, child_ref.clone());

        let mid_ref = Arc::new(RwLock::new(mid));

        // Replace parent's child entry (parent lock already held — acquired
        // FIRST, per G-NEW-Y, at the top of this fn).
        parent_node.children.insert(child_key, mid_ref);

        tracing::trace!(event = "radix_split", split_pos = split_pos);
    }

    /// FR-4 reactive eviction primitive (spec §FR-4 step 1-4).
    ///
    /// Evicts at most one LRU leaf whose entry holds the requested
    /// `kind` of pool resource. Returns `true` iff a leaf was removed
    /// AND it released at least one unit of the requested resource
    /// kind (AD-5 in design doc: tombstone-only removals return `false`
    /// so the caller retries to find a resource-bearing leaf).
    ///
    /// After removing the leaf, `remove_leaf` walks the parent chain
    /// dropping any `children.is_empty() && entry.is_none()` ancestor
    /// (cascade-to-parent, spec §FR-4 step 3-4). Tombstone ancestors
    /// are released in the same call but do not contribute to the
    /// return-`true` signal because they free no pool resource.
    ///
    /// Called by `KVCacheCoordinator::alloc_n_with_evict` and the GDN
    /// pool's symmetric wrapper on pool-alloc failure. MUST NOT be
    /// called with the coordinator's own mutex held on the calling
    /// thread — the release hooks installed by the engine re-acquire
    /// it, which would deadlock on `std::sync::Mutex`.
    pub fn evict_one_lru(&self, kind: ResourceKind) -> bool {
        // pool-redesign §5.3 / §5.0: GdnSlots pressure pops the coldest node
        // from the independent `mamba_lru` chain head in O(1) (the old
        // full-tree O(N) `collect_evictable_leaves` GdnSlots scan is GONE).
        // FaBlocks / AnyEvictable still use the leaf scan (`pick_lru_path`) —
        // KV-pool eviction rewrite is Task 3. Coupling is `Independent`
        // (default, §5.0): GDN-pressure touches only the GDN chain.
        if kind == ResourceKind::GdnSlots {
            return match self.evict_coupling {
                crate::eviction_policy::EvictCoupling::Independent => {
                    self.evict_one_gdn_from_chain()
                }
                crate::eviction_policy::EvictCoupling::BundledLeaf => {
                    // Reserved (§C8): bundle the GDN victim's KV too. Not
                    // implemented in Task 1 — the default is Independent and
                    // the flow branches here so a future impl is drop-in.
                    unimplemented!(
                        "EvictCoupling::BundledLeaf is a reserved A/B knob \
                         (pool-redesign §5.0/§C8); only Independent is \
                         implemented in Task 1"
                    )
                }
            };
        }

        // No internal host-demote here: without a disk hook stay leaf-only,
        // as before internal KV became a candidate on host-only boxes.
        let Some((path_tokens, is_leaf)) =
            self.pick_lru_path_opts(kind, !self.has_kv_spill_hook(), &|_, _| true)
        else {
            return false;
        };

        // W1-wedge fix: FaBlocks/AnyEvictable may now select an INTERNAL node
        // holding KV blocks (multi-turn, descendant leaves demoted). Demote its
        // KV to disk (non-inline: fires block_release — this path does NOT hold
        // the coord lock). On decline, fall back to GDN strip (the node may
        // carry GDN slots instead/too) so we still make progress where possible.
        if !is_leaf {
            if self
                .demote_internal_kv_to_disk_core(&path_tokens, true)
                .is_some()
            {
                self.evictions.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            let stripped = self.strip_gdn_from_node(&path_tokens);
            if stripped > 0 {
                self.evictions.fetch_add(1, Ordering::Relaxed);
            }
            return stripped > 0;
        }

        // NVMe offload (pool-redesign §5.2): try to DEMOTE this leaf's KV to
        // disk instead of deleting it — the node survives as a `tier=OnDisk`
        // router so a future hit restores (90ms) rather than cold-prefilling
        // (42.1s). Returns true iff the demote spilled + freed the blocks; on
        // decline (no hook / policy / spill failed) fall through to delete.
        // WP4b: a leaf holding a live GDN-pinned pair skips the demote (see
        // `evict_one_lru_inline`); `remove_leaf` retains the pinned prefix.
        if !self.leaf_holds_gdn_pin(&path_tokens) && self.demote_leaf_kv_to_disk(&path_tokens) {
            self.evictions.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(event = "radix_evict_one_lru", kind = ?kind, path = "kv_demote");
            return true;
        }

        let freed_bytes = self.remove_leaf(&path_tokens);

        if freed_bytes > 0 {
            // Issue #520 metric #9 — only resource-bearing evictions
            // count; tombstone reclaims (freed_bytes == 0) never reach
            // here (T-02).
            self.evictions.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(
                event = "radix_evict_one_lru",
                kind = ?kind,
                bytes_freed = freed_bytes,
            );
        }
        // freed_bytes > 0 iff a resource-bearing leaf was chosen. The
        // `pick_lru_path` filter guarantees we only reach here when
        // the picked leaf satisfies the requested ResourceKind, so
        // returning `freed_bytes > 0` is the correct "did we free the
        // requested kind" signal.
        freed_bytes > 0
    }

    /// Spill a SINGLE live GDN snapshot slot to NVMe and return its assigned
    /// `DiskId` (pool-redesign §6.2, the session-side decode-start trim path).
    ///
    /// Unlike `maybe_spill_gdn` (which fires on TREE eviction of an inserted
    /// entry's snapshots), this is the producer for snapshots that never made
    /// it onto the tree: during prefill the session accumulates a geometric
    /// snapshot ladder in `GpuSessionCache.pending_snapshots`; at decode start
    /// the resident ladder is trimmed (e.g. 12→6) and the trimmed slots are
    /// spilled here so their recurrent state survives on disk and the
    /// finalized entry can carry them in `gdn_disk_ids` for a future-turn
    /// restore. The L4 closure does the GPU→host copy (synchronous, lands in
    /// the store's `pending` map → restorable immediately) and enqueues the
    /// async disk write; it returns the assigned `DiskId`.
    ///
    /// `full_path` is the session's root prefix `[0..pos]` (content-addressed
    /// filename + on-disk verify). Returns `None` if no spill hook is installed
    /// or the hook declined (copy failure). Forces the spill regardless of
    /// `spill_policy` — the caller has already decided to trim this slot, so
    /// dropping it on a policy that says "don't spill" would silently lose the
    /// snapshot the next turn needs.
    pub fn spill_gdn_slot(
        &self,
        slot: GdnSlotId,
        full_path: &[TokenId],
        pos: usize,
    ) -> Option<DiskId> {
        let out = self.maybe_spill_gdn(&[slot], full_path, &[pos], 0, /*force=*/ true);
        out.into_iter().next().map(|(_, id)| id)
    }

    /// GDN-pressure eviction via the independent `mamba_lru` chain head
    /// (pool-redesign §5.3, O(1) vs the old O(N) tree scan). Picks the coldest
    /// live node; skips danglers (≤ `DANGLING_SCAN_CAP`); gives `lock_ref>0` /
    /// pinned / policy-`Protected` nodes another chance (move to tail); strips
    /// internal nodes (KV kept) or removes leaves. Returns true iff a GDN slot
    /// was released. Scoring goes through the injectable `gdn_evict_policy`.
    /// NVMe offload (pool-redesign §5.3): offer the GDN snapshots being evicted
    /// to the L4 spill hook. Returns the `(pos, DiskId)`s the hook accepted
    /// (empty = no hook, hook declined, or nothing to spill). The cache stays
    /// model-agnostic — the closure does the GPU→host→NVMe enqueue. `slots`
    /// and `positions` are index-aligned (deduped to one entry per logical
    /// slot); `full_path` is the node's root-to-node token sequence used for
    /// the content-addressed filename + on-disk full-token verify.
    ///
    /// Spill *trigger* is gated by `spill_policy` via `should_spill_on_evict`
    /// (§5.3 step 4 / §C8): the caller passes the node's `hit_count`, and a
    /// snapshot that the policy says not to spill (e.g. never-reused under
    /// `WriteBack`) is dropped — the hook is not offered, avoiding
    /// write-amplification. Execution is always-async in the L4 hook closure.
    fn maybe_spill_gdn(
        &self,
        slots: &[GdnSlotId],
        full_path: &[TokenId],
        positions: &[usize],
        hit_count: u64,
        force: bool,
    ) -> Vec<(usize, DiskId)> {
        self.note_device_op_site("maybe_spill_gdn");
        // Prompt-offset pins: a pinned position is never offered to the hook.
        let offer = self.unpinned_spill_offer(slots, full_path, positions);
        let (slots, positions) = match &offer {
            Some((s, p)) => (&s[..], &p[..]),
            None => (slots, positions),
        };
        if slots.is_empty() {
            return Vec::new();
        }
        if !force && !self.should_spill_on_evict(SpillPool::Gdn, hit_count) {
            return Vec::new(); // policy: drop this snapshot (don't spill)
        }
        // F-1 fix: clone the `Arc` out and drop the lock guard BEFORE
        // invoking (per-slot GPU→host copy + async enqueue) — see field doc.
        let cb = self.gdn_spill.lock().ok().and_then(|hook| hook.clone());
        match cb {
            Some(cb) => cb(slots, full_path, positions),
            None => Vec::new(),
        }
    }

    /// Host-RAM tier (ADR §3.4/§7.1/§8 Wave 5) ladder step for the GDN
    /// dimension: try the host-spill hook first, then fall through to
    /// `maybe_spill_gdn` (disk) for whatever positions the host tier declined
    /// (partial acceptance is a first-class outcome — see `GdnHostSpillCallback`'s
    /// doc). Callers pass exactly the "needs fresh handling" subset (positions
    /// NOT already covered by an existing `gdn_disk_ids` entry) — by INV-G1
    /// (per-position exclusivity), a position that is currently GPU-resident
    /// (i.e. a candidate for THIS spill) can never already be host-resident,
    /// so there is no "already on host" carve-out symmetric to the disk
    /// tier's `already_on_disk` map.
    ///
    /// Wave-5-audit-round-4 Fix 4 correction: this exclusivity is NOT free —
    /// it is maintained by construction, not by accident. The one place a
    /// position could otherwise land in BOTH `gdn_slot_ids` (resident) and
    /// `gdn_host_ids` (host) simultaneously was a host-sourced GDN restore
    /// (`record_restored_gdn_slot`, called after a host-tier hit): it used to
    /// carry `gdn_host_ids` forward unchanged while adding the restored
    /// position to `gdn_slot_ids`, landing the position in both. It now
    /// explicitly strips the restored `snap_pos` out of `gdn_host_ids` (and
    /// releases the now-redundant host blob) in the same swap that adds it to
    /// `gdn_slot_ids`, so INV-G1 holds at every observation point, including
    /// immediately after a host restore — not just at spill time, which is
    /// all the pre-fix comment here actually established.
    ///
    /// Wired into the two actual GDN-eviction production call sites
    /// (`strip_gdn_from_node`'s internal-node strip, and
    /// `demote_leaf_kv_to_disk_core`'s GDN half — the latter is what
    /// `evict_one_gdn_from_chain`'s LEAF branch reaches via
    /// `demote_leaf_kv_to_disk`) — see each call site's own comment for why
    /// this counts as "production", per the ADR §8 Wave 5 caution against
    /// building a mechanism nothing calls (the same gap Wave 3 had to fix
    /// after the fact).
    fn maybe_spill_gdn_host_then_disk(
        &self,
        slots: &[GdnSlotId],
        full_path: &[TokenId],
        positions: &[usize],
        hit_count: u64,
        force: bool,
    ) -> SpillIds {
        self.note_device_op_site("maybe_spill_gdn_host_then_disk");
        // Prompt-offset pins: a pinned position is never offered to a hook.
        let offer = self.unpinned_spill_offer(slots, full_path, positions);
        let (slots, positions) = match &offer {
            Some((s, p)) => (&s[..], &p[..]),
            None => (slots, positions),
        };
        if slots.is_empty() {
            return (Vec::new(), Vec::new());
        }
        self.spill_gdn_host_then_disk_inner(slots, full_path, positions, hit_count, force)
    }

    /// Body of `maybe_spill_gdn_host_then_disk` after the pin filter.
    fn spill_gdn_host_then_disk_inner(
        &self,
        slots: &[GdnSlotId],
        full_path: &[TokenId],
        positions: &[usize],
        hit_count: u64,
        force: bool,
    ) -> SpillIds {
        // Host-spill first (ADR §7.1 ladder: `gdn_slot_ids -G1-> gdn_host_ids
        // -G3-> gdn_disk_ids`, direct disk edge retained for decline/off).
        // Deliberately NOT gated on `should_spill_on_evict`/`force` — that
        // policy is a DISK-write-amplification guard (cold, never-reused
        // snapshots shouldn't pay an NVMe write); host is not a durable
        // write, so every eviction is worth trying to keep in the fast
        // hierarchy regardless of the disk spill policy's verdict.
        let host_cb = self.gdn_host_spill.lock().ok().and_then(|hook| hook.clone());
        let host_accepted: Vec<(usize, HostBlobId)> = match host_cb {
            Some(cb) => cb(slots, full_path, positions),
            None => Vec::new(),
        };
        if host_accepted.len() == slots.len() {
            // Every offered position was accepted by the host tier —
            // nothing left for the direct disk edge.
            return (host_accepted, Vec::new());
        }
        let accepted_pos: std::collections::HashSet<usize> =
            host_accepted.iter().map(|(p, _)| *p).collect();
        let mut remaining_slots: Vec<GdnSlotId> = Vec::new();
        let mut remaining_pos: Vec<usize> = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            if !accepted_pos.contains(p) {
                remaining_slots.push(slots[i]);
                remaining_pos.push(*p);
            }
        }
        let disk_spilled =
            self.maybe_spill_gdn(&remaining_slots, full_path, &remaining_pos, hit_count, force);
        (host_accepted, disk_spilled)
    }

    /// NVMe offload unified leaf demote (pool-redesign §5.2/§7.1, W1). Spill a
    /// non-active leaf's FA blocks AND its GDN snapshots to disk and KEEP the
    /// node as a `tier=OnDisk` router so a future hit restores instead of
    /// cold-prefilling. Returns true iff the demote happened. Falls back to
    /// `false` (→ caller deletes the leaf) when: no KV spill hook, the leaf is
    /// already OnDisk / not evictable, it carries no blocks, the spill policy
    /// declines on hit_count, or the KV spill hook declines.
    ///
    /// Unlike `strip_gdn_from_node` (which keeps KV, drops GDN from an INTERNAL
    /// node), this drops BOTH dimensions of a LEAF: the swap entry has empty
    /// `block_refs` + empty `gdn_slot_ids`, `tier = OnDisk`, `kv_disk_id` +
    /// `gdn_disk_ids` set. This is what makes KV offload reachable on hybrid
    /// models (every leaf carries GDN snapshots → the old `!gdn_slot_ids` gate
    /// declined every leaf → KV was deleted, never spilled).
    /// The MTP blocks (index-aliased, ADR-12) ride the same FA block ids, so
    /// `block_release` with `mtp_filled` symmetric-frees both pools' refs; the
    /// restore path rebuilds the MTP/FA alias (§7.3).
    /// Non-inline demote: fires `block_release` to return blocks to the pool.
    /// For the `evict_one_gdn_from_chain` (GDN-pressure leaf) path, which does
    /// NOT hold the coord lock. Returns true if demoted.
    fn demote_leaf_kv_to_disk(&self, full_path: &[TokenId]) -> bool {
        self.demote_leaf_kv_to_disk_core(full_path, true, false).is_some()
    }

    /// Inline demote (pool-redesign §5.2): the production KV-pressure path.
    /// Called from `evict_one_lru_inline` while the caller holds the coord lock,
    /// so it MUST NOT fire `block_release` (which re-enters coord → deadlock).
    /// Instead it returns the freed blocks in an `EvictedEntry` for the caller
    /// to free against its own pool — identical accounting to `remove_leaf_inline`,
    /// the difference being the node SURVIVES as a `tier=OnDisk` router (warm
    /// restore on a future hit) instead of being deleted. Returns `None` if the
    /// leaf isn't demotable (no spill hook / not eligible / hook declined), so
    /// the caller falls back to `remove_leaf_inline` (delete).
    fn demote_leaf_kv_to_disk_inline(&self, full_path: &[TokenId]) -> Option<EvictedEntry> {
        self.demote_leaf_kv_to_disk_core(full_path, false, false)
    }

    /// Inline host-demote (ADR F-3 fix): the production KV-pressure path's
    /// host-tier attempt. Called from `evict_one_lru_inline` while the caller
    /// holds the coord lock, so it MUST NOT fire `block_release` — passes
    /// `fire_block_release=false` to `demote_leaf_kv_to_host_core`, which
    /// returns the freed blocks in an `EvictedEntry` for the caller to free
    /// against its own pool, exactly like `demote_leaf_kv_to_disk_inline`.
    /// Returns `None` if the host hook is unset / the entry doesn't qualify /
    /// the L4 store declines, so the caller falls through to the disk attempt
    /// (ADR §7.1's retained direct edge) — this makes every caller that never
    /// wires the host hook byte-identical to pre-this-fix behavior.
    fn demote_leaf_kv_to_host_inline(&self, full_path: &[TokenId]) -> Option<EvictedEntry> {
        self.demote_leaf_kv_to_host_core(full_path, false, /* swa_window_only */ false)
    }

    /// Inline internal-node KV demote (W1-wedge fix): the production FA-pressure
    /// path under coord lock. Returns the freed blocks in the `EvictedEntry`
    /// (no block_release re-entry). See `demote_internal_kv_to_disk_core`.
    fn demote_internal_kv_to_disk_inline(&self, full_path: &[TokenId]) -> Option<EvictedEntry> {
        self.demote_internal_kv_to_disk_core(full_path, false)
    }

    /// Inline internal-node host-demote (closes the "internal-node case
    /// remains open" gap the ADR's F-3 fix deferred): the production
    /// FA-pressure path's host-tier attempt for an INTERNAL node. Called
    /// from `evict_one_lru_inline` while the caller holds the coord lock, so
    /// it MUST NOT fire `block_release` — passes `fire_block_release=false`
    /// to `demote_internal_kv_to_host_core`, which returns the freed blocks
    /// in an `EvictedEntry` for the caller to free against its own pool,
    /// exactly like `demote_leaf_kv_to_host_inline`. Returns `None` if the
    /// host hook is unset / the node doesn't qualify / the L4 store
    /// declines, so the caller falls through to the internal disk attempt
    /// (ADR §7.1's retained direct edge).
    fn demote_internal_kv_to_host_inline(&self, full_path: &[TokenId]) -> Option<EvictedEntry> {
        self.demote_internal_kv_to_host_core(full_path, false)
    }

    /// Read-only walk resolving the NODE (not the entry) at exactly
    /// `full_path`, using the same node-granular, leaf-vs-internal-agnostic
    /// resolution as `demote_leaf_kv_to_disk_core` /
    /// `demote_internal_kv_to_disk_core`. Deliberately NOT
    /// `find_exact_entry_no_touch`: that returns an `Arc<PrefixEntry>` (so it
    /// cannot answer `is_leaf`, which the two cores branch on) and additionally
    /// demands `entry.token_len == tokens.len()`, a stricter condition the
    /// cores do not apply.
    ///
    /// EDGE-LABEL VERIFICATION (deliberate, and the one place this is stricter
    /// than the cores): `children` is keyed by the edge's FIRST token only, so
    /// the cores' `remaining = &remaining[edge_len..]` skip-without-compare is
    /// enough for THEIR callers — `pick_lru_path` / `evict_one_gdn_from_chain`
    /// only ever hand them paths they just read out of the tree. This function
    /// backs a PUBLIC verb that accepts caller-supplied token paths, where that
    /// shortcut is unsound: with `[1,2,3]` in the tree, `[1,9,9]` shares only
    /// the map key, yet the loose walk resolves it to the `[1,2,3]` node — the
    /// verb would then spill an unrelated prefix's KV, free its GPU blocks, and
    /// (worse) key the on-disk object + `fire_manifest_node` record by the
    /// BOGUS path, so a cross-restart rehydrate would reinstate that KV under
    /// the wrong prefix. Comparing the full edge label makes a non-existent
    /// path resolve to `None` -> `DemoteOutcome::Declined`.
    ///
    /// This does not weaken the pin gate's "same node the core will act on"
    /// property: whenever this returns `Some(n)`, `full_path` is a genuine
    /// in-tree path, and the cores' looser walk over that same path lands on
    /// exactly `n`.
    ///
    /// Takes only per-node read locks, releases each before advancing, and
    /// never touches `hit_count`/`last_access`/`lock_ref`/ref counts or the
    /// GDN LRU — a pure control-plane lookup, same no-touch contract as
    /// `find_exact_entry_no_touch`.
    fn find_node_at_path_no_touch(&self, full_path: &[TokenId]) -> Option<Arc<RwLock<RadixNode>>> {
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = {
                let c = child.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                let edge_len = c.tokens.len();
                // A zero-length edge would spin forever; no insert path
                // produces one, but this walk is reachable from a public verb.
                if edge_len == 0 || edge_len > remaining.len() {
                    return None;
                }
                if c.tokens[..] != remaining[..edge_len] {
                    return None;
                }
                edge_len
            };
            remaining = &remaining[edge_len..];
            current = child;
        }
        Some(current)
    }

    /// Public, path-targeted, on-demand KV demote to `Tier::OnDisk`. Unlike
    /// the reactive eviction path (`demote_leaf_kv_to_disk`/
    /// `demote_internal_kv_to_disk_core`, force=false), this bypasses the
    /// spill-policy gate (`should_spill_on_evict`) so a session that hasn't
    /// accumulated enough hits to trigger a normal spill can still be
    /// demoted on explicit command.
    ///
    /// SAFETY / CALLER CONTRACT: like `evict_one_lru`, this MUST NOT be
    /// called with the coordinator's own mutex held on the calling thread —
    /// the `block_release` hook installed by the engine re-acquires it,
    /// which would deadlock on `std::sync::Mutex`. It is also SYNCHRONOUS
    /// and can BLOCK for the duration of an NVMe write (it waits on
    /// `kv_spill_wait` when a fresh spill occurs) — callers must not hold
    /// any lock across this call and must not assume it returns quickly.
    pub fn demote_path_kv_to_disk(&self, full_path: &[TokenId]) -> DemoteOutcome {
        if !self.has_kv_spill_hook() {
            return DemoteOutcome::NoOffload;
        }
        let node = match self.find_node_at_path_no_touch(full_path) {
            Some(n) => n,
            None => return DemoteOutcome::Declined,
        };
        // D1 3-state pin semantics: `is_gpu_pinned()` is `== PIN_GPU_RESIDENT`,
        // so a `PIN_NO_DELETE` node is NOT vetoed here — a demote keeps the node
        // and its KV (on disk) while giving up GPU residency, exactly what
        // NoDelete permits (same rationale as `RadixNode::is_evictable`).
        //
        // This is a CHEAP FAST-PATH advisory check, not the only guard: it runs
        // BEFORE either core so an already-pinned node is rejected with the
        // specific `Pinned` outcome (vs. a generic `Declined`) and never pays
        // for a wasted spill-hook call. It is deliberately racy against a pin
        // landing AFTER this read lock is dropped and BEFORE either core's
        // write-lock swap — that TOCTOU window (which can span an entire NVMe
        // write) is closed by the real guard: both cores re-check under their
        // OWN write lock immediately before swapping the entry (F-2 fix), and
        // a pin landing in that window makes the call return `Declined`
        // (not `Pinned`) with the freshly-written disk object released.
        //
        // The two re-check predicates DIFFER, deliberately (F-4; each core's
        // re-check carries the full rationale):
        //  * `demote_leaf_kv_to_disk_core` re-runs the FULL `is_evictable()`
        //    (lock_ref / ref_count / pin) — its gather stage already required
        //    full `is_evictable()`, so re-asserting it is symmetric.
        //  * `demote_internal_kv_to_disk_core` re-checks ONLY the pin bit. Its
        //    gather stage deliberately admits a `!is_evictable()` node via the
        //    §6.2 `locked_backed` carve-out (the W1-wedge fix), so re-imposing
        //    `lock_ref == 0` here would disable that carve-out outright rather
        //    than close a race. The pin bit is the only state whose change
        //    under-foot must veto the swap (G-NEW-L / F-4).
        let is_pinned = {
            let n = node.read().unwrap();
            // WP4b (RT-59): a live GDN pin is not `is_pinned_at_all()`
            // (that tests only `PIN_GPU_RESIDENT | PIN_DEVICE_ONLY`); probe
            // the GDN pin registry for the entry's resident positions.
            n.entry.as_ref().is_some_and(|e| {
                e.meta.is_pinned_at_all() || self.entry_holds_gdn_pin(full_path, e)
            })
        };
        if is_pinned {
            return DemoteOutcome::Pinned;
        }
        // Issue 507: the cores copy KV/GDN from the GPU; off the device-op
        // thread the demote is queued (the checks above read metadata only).
        if self.must_defer_device_op() {
            return if self.push_deferred_device_op(DeferredDeviceOp::DemoteKvToDisk(full_path.to_vec())) {
                DemoteOutcome::Deferred
            } else {
                DemoteOutcome::Declined
            };
        }
        // The read guard above is dropped; `node` is only an Arc from here on.
        // No wrapper lock is held into the cores — each takes its own locks on
        // this same node, and holding ours across their write-lock acquisition
        // would self-deadlock the `RwLock`.
        drop(node);
        if self
            .demote_leaf_kv_to_disk_core(full_path, /* fire_block_release */ true, /* force */ true)
            .is_some()
        {
            return DemoteOutcome::Demoted;
        }
        if self
            .demote_internal_kv_to_disk_core(full_path, /* fire_block_release */ true)
            .is_some()
        {
            return DemoteOutcome::Demoted;
        }
        DemoteOutcome::Declined
    }

    /// Host-RAM tier T1 (ADR `docs/architecture/adr-host-kv-tier.md` §3.3/§8
    /// Wave 3): public, path-targeted, on-demand KV demote to
    /// `Tier::HostResident`. Sibling of [`demote_path_kv_to_disk`], mirroring
    /// its caller contract EXACTLY:
    ///
    /// SAFETY / CALLER CONTRACT: like `demote_path_kv_to_disk`, this MUST NOT
    /// be called with the coordinator's own mutex held on the calling thread
    /// — the `block_release` hook installed by the engine re-acquires it,
    /// which would deadlock on `std::sync::Mutex`. It is also SYNCHRONOUS and
    /// can BLOCK for the duration of a host copy (a multi-GB pinned d2h,
    /// §6.4/R2) — callers must not hold any lock across this call and must
    /// not assume it returns quickly.
    ///
    /// **Deliberately NOT vetoed by `PIN_GPU_RESIDENT`** (ADR §5.3(c)): a pin
    /// means "keep this somewhere in the fast hierarchy, protected from SSD
    /// eviction" — host RAM still satisfies that. This extends
    /// `RadixNode::is_evictable`'s existing `PIN_NO_DELETE` reasoning
    /// (`radix.rs:454-459`, *"every demote outcome keeps the node and its KV
    /// while giving up GPU residency"*) to `PIN_GPU_RESIDENT` for T1
    /// SPECIFICALLY. T3 (`HostResident -> OnDisk`, Wave 4) and every delete
    /// path keep the veto unchanged — this is a divergence for THIS
    /// transition only, not a change to `is_evictable`'s existing behavior.
    ///
    /// `swa_window_only` is forwarded per-invocation to `KvHostSpillCallback`
    /// (mirrors `KvSpillCallback`'s G-NEW-O per-invocation flag, same
    /// concurrency rationale: a process-global flag could let a concurrent
    /// spill mis-tag its object).
    ///
    /// On decline — no host hook installed, the L4 store refuses the budget,
    /// or the entry doesn't qualify for a host spill (see the core's doc) —
    /// this falls through UNCHANGED to the existing direct disk-demote path
    /// (`demote_path_kv_to_disk`), per ADR §7.1's "direct edge must be
    /// retained." This is what makes every caller that never wires the host
    /// hook byte-identical to pre-Wave-3 behavior.
    pub fn demote_path_kv_to_host(
        &self,
        full_path: &[TokenId],
        swa_window_only: bool,
    ) -> DemoteOutcome {
        if !self.has_kv_host_spill_hook() {
            return self.demote_path_kv_to_disk(full_path);
        }
        // Issue 507: the host cores copy KV from the GPU; off the device-op
        // thread the whole host-then-disk demote is queued.
        if self.must_defer_device_op() {
            return if self.push_deferred_device_op(DeferredDeviceOp::DemoteKvToHost(
                full_path.to_vec(),
                swa_window_only,
            )) {
                DemoteOutcome::Deferred
            } else {
                DemoteOutcome::Declined
            };
        }
        if self
            .demote_leaf_kv_to_host_core(full_path, /* fire_block_release */ true, swa_window_only)
            .is_some()
        {
            return DemoteOutcome::Demoted;
        }
        // Leaf core declined (most commonly: the node isn't a leaf at all) —
        // mirror `demote_path_kv_to_disk`'s leaf-then-internal dispatch and
        // try the internal-node host core before falling through to disk.
        // `demote_internal_kv_to_host_core` has no `swa_window_only`
        // parameter (an internal-node host-demote always requests the
        // FA-full blob, same as its disk sibling).
        if self
            .demote_internal_kv_to_host_core(full_path, /* fire_block_release */ true)
            .is_some()
        {
            return DemoteOutcome::Demoted;
        }
        self.demote_path_kv_to_disk(full_path)
    }

    /// Core T1 host-demote logic (Wave 3). Sibling of
    /// [`demote_leaf_kv_to_disk_core`], KV-object/KV-SWA-window-object ONLY —
    /// GDN is Wave 5: `gdn_slot_ids` / `gdn_disk_ids` / `gdn_host_ids` and
    /// `mamba_lru` chain membership are carried through UNCHANGED by this
    /// path (no GDN spill attempted, no chain detach). `fire_block_release`
    /// mirrors the disk core's non-inline (`true`, fires `block_release`) /
    /// inline (`false`, returns blocks via `EvictedEntry`) switch — Wave 3
    /// only wires the non-inline (`demote_path_kv_to_host`) caller, but the
    /// switch is kept so a Wave 4 inline caller (pressure-triggered T1) is a
    /// drop-in addition. `swa_window_only` is forwarded per-invocation to
    /// `KvHostSpillCallback` (see `demote_path_kv_to_host`'s doc).
    ///
    /// Only spills entries where `swa_window_ids` is empty OR the caller is
    /// explicitly requesting the window-only blob via `swa_window_only=true`
    /// (ADR §8 Wave 3) — a full-KV spill of an entry that's already a
    /// recorded SWA-window locator would produce a mismatched blob.
    ///
    /// Returns `Some(EvictedEntry)` on a successful host demote (`block_ids`
    /// populated only when `!fire_block_release`); `None` when the host hook
    /// is unset, the L4 store declines (budget), or the entry doesn't
    /// qualify — every `None` caller MUST fall through to the disk-demote
    /// path (ADR §7.1's "direct edge").
    fn demote_leaf_kv_to_host_core(
        &self,
        full_path: &[TokenId],
        fire_block_release: bool,
        swa_window_only: bool,
    ) -> Option<EvictedEntry> {
        self.note_device_op_site("demote_leaf_kv_to_host_core");
        // Only attempt if a KV host-spill hook is installed.
        {
            let h = self.kv_host_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if h.is_none() {
                return None;
            }
        }
        // Walk to the leaf — identical resolution to `demote_leaf_kv_to_disk_core`.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        let (unique_blocks, mtp_filled, old_kv_bytes, gathered_entry) = {
            let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            // §5.3(c): deliberately NOT `node.is_evictable()` — that vetoes
            // `PIN_GPU_RESIDENT`, and T1 must not. Re-implement the non-pin
            // half of the same predicate: no in-flight matcher holding this
            // node (`lock_ref == 0`) and no live session ref
            // (`ref_count == 0`). Pin state is intentionally never consulted
            // here EXCEPT for a hard `PIN_DEVICE_ONLY` pin (below), which
            // must veto T1 too (docs/architecture/adr-pin-device-only.md §3).
            if !node.is_leaf() || node.lock_ref.load(Ordering::Relaxed) != 0 {
                return None;
            }
            let entry = node.entry.as_ref()?;
            if entry.meta.ref_count.load(Ordering::Relaxed) != 0 {
                return None;
            }
            // Hard device-only pin: unlike `PIN_GPU_RESIDENT`, this flavor
            // must decline T1 so the entry never leaves `Tier::Resident`.
            if entry.meta.is_device_only_pinned() {
                return None;
            }
            // WP4b (RT-59): decline for a live GDN-pinned pair (the caller
            // falls through to the disk demote, which reports `Pinned`).
            if self.entry_holds_gdn_pin(full_path, entry) {
                return None;
            }
            // Accept Resident (fresh spill) or Backed (still has a live GPU
            // copy to demote); OnDisk/Restoring/HostResident have no GPU
            // copy left to move.
            if (entry.meta.tier != Tier::Resident && entry.meta.tier != Tier::Backed)
                || entry.block_refs.is_empty()
            {
                return None;
            }
            if !entry.swa_window_ids.is_empty() && !swa_window_only {
                return None;
            }
            if self.kv_host_demote_swa_pool.load(Ordering::Relaxed) && !swa_window_only {
                return None;
            }
            // CRITICAL (mirrors demote_leaf_kv_to_disk_core): gather in
            // LOGICAL block order, not HashSet order — restore scatters
            // segment `bi` into the bi-th block in this same order.
            let mut seen: std::collections::HashSet<BlockId> = std::collections::HashSet::new();
            let unique: Vec<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .filter(|id| seen.insert(*id))
                .collect();
            if unique.is_empty() {
                return None;
            }
            (unique, entry.mtp_filled, entry.meta.kv_bytes, entry.clone())
        };

        // F-1 style: clone the Arc out and drop the lock guard BEFORE
        // invoking — the host copy can be a multi-GB pinned d2h (§6.4/R2).
        let cb = self.kv_host_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        let host_id = cb
            .as_deref()
            .and_then(|f| f(&unique_blocks, full_path, mtp_filled, swa_window_only))?;
        // G-2 fix: record which kind this freshly-spilled `host_id` names —
        // exactly the `swa_window_only` flag this call was invoked with,
        // since that is what determined the kind of blob the L4 closure just
        // wrote (`lib.rs`'s `set_kv_host_spill_hook` body branches on this
        // same flag). Recorded unconditionally here (even if the entry swap
        // below loses its race and the id is released again) — the release
        // path (`fire_host_release`) is the single symmetric cleanup point.
        {
            let kind = if swa_window_only {
                HostKvBlobKind::KvSwaWindow
            } else {
                HostKvBlobKind::KvObject
            };
            self.host_kv_blob_kind.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(host_id.0, kind);
        }

        // F-2 style re-check under the WRITE lock, immediately before the
        // swap: re-verify leaf/lock_ref/ref_count/tier/entry-identity — NOT
        // the SOFT pin (§5.3(c)) — against the gather-stage snapshot. A hard
        // `PIN_DEVICE_ONLY` pin landing in the TOCTOU window between the
        // gather-stage decline check and here MUST still be re-checked, for
        // the same reason the gather-stage check alone cannot be trusted.
        // NARROWS, does not fully CLOSE, the window (docs/architecture/
        // adr-pin-device-only.md §3, G-3): `pin_with_ttl_mode` stores
        // `meta.pinned` on the `Arc<PrefixEntry>` it resolved via
        // `find_exact_entry_no_touch`, WITHOUT taking this node's write
        // lock — mirrors the pre-existing, already-documented T3 F-2/F-4
        // pattern elsewhere in this file ("deliberately racy against a pin
        // landing in that window"), not a stronger guarantee. If that store
        // lands on the OLD `Arc` after this recheck reads it but before the
        // swap below replaces `node.entry` with a freshly `copy_of`'d
        // entry, the store is lost on the orphaned old `Arc` and the swap
        // proceeds as if unpinned.
        let ok = {
            let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            let still_ok = node.is_leaf()
                && node.lock_ref.load(Ordering::Relaxed) == 0
                && node.entry.as_ref().is_some_and(|e| {
                    e.meta.ref_count.load(Ordering::Relaxed) == 0
                        && !e.meta.is_device_only_pinned()
                        && !self.entry_holds_gdn_pin(full_path, e)
                        && (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                        && !e.block_refs.is_empty()
                        && Arc::ptr_eq(e, &gathered_entry)
                });
            if still_ok {
                let entry = node.entry.as_ref()?;
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        // ref_count MUST reset (R4) — the opposite discipline
                        // from `pinned` below; see `radix.rs:4735-4746`'s
                        // documented incident for why a copied ref_count is
                        // a production bug, not a style choice.
                        ref_count: AtomicU32::new(0),
                        kv_bytes: 0,
                        // The device KV bytes move to the host tier — track
                        // them on `kv_host_bytes` so the pin budget
                        // (§3.2/§5.3(a), Wave 4) charges the entry correctly
                        // once host entries become pinnable. `gdn_bytes` and
                        // `gdn_host_bytes` are untouched (this is a KV-only
                        // transition; this entry's GDN state, if any, stays
                        // exactly where it was — carried forward verbatim via
                        // `..PrefixMeta::copy_of` below, which is now safe by
                        // construction since `kv_host_bytes`/`gdn_host_bytes`
                        // are separate fields and this literal only overrides
                        // `kv_host_bytes`).
                        kv_host_bytes: old_kv_bytes,
                        tier: Tier::HostResident,
                        // `pinned` is carried through verbatim via
                        // `..PrefixMeta::copy_of` below — R4's OTHER half:
                        // getting `ref_count`/`pinned` backwards in this
                        // literal is the ADR's flagged most-likely bug.
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: Vec::new(),
                    // GDN is untouched by this T1 KV-only path (Wave 5 owns
                    // the GDN host tier) — carry every GDN-side field forward
                    // unchanged, and do NOT touch `mamba_lru` membership
                    // (INV-SYNC still holds: membership tracks
                    // `gdn_slot_ids`, which hasn't changed).
                    gdn_slot_ids: entry.gdn_slot_ids.clone(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids: entry.gdn_disk_ids.clone(),
                    gdn_host_ids: entry.gdn_host_ids.clone(),
                    // INV-H2: keep `kv_disk_id` — a `Backed` entry's durable
                    // disk copy survives the host demote, making a later T3
                    // a free metadata flip rather than a fresh write.
                    kv_disk_id: entry.kv_disk_id,
                    kv_host_id: Some(host_id),
                    // Unrelated to `kv_host_id` (it locates a `kv_disk_id`
                    // object, INV-SW-1) — carry forward unchanged since
                    // `kv_disk_id` itself is unchanged.
                    swa_window_ids: entry.swa_window_ids.clone(),
                    // NOT emptied — mirrors the disk core's identical
                    // conditional verbatim (`radix.rs:3965-3969` /
                    // demote_leaf_kv_to_disk_core`'s swap): this is the FA
                    // block-count/layout record the object was gathered
                    // with, load-bearing for restore to allocate the right
                    // block count and rebuild the MTP/FA index-alias (§7.3),
                    // NOT leftover live block ids. INV-H1 ("block_refs and
                    // mtp_block_refs are empty") is about `block_refs` — the
                    // LIVE device block ids, correctly emptied above because
                    // the blocks are freed — and does NOT extend to this
                    // retained layout record; the disk tier's `OnDisk`
                    // entries already prove the two fields have different
                    // lifecycles despite the similar name. Do not "fix" this
                    // back to `Vec::new()`.
                    mtp_block_refs: if entry.mtp_filled {
                        entry.mtp_block_refs.clone()
                    } else {
                        Vec::new()
                    },
                };
                node.entry = Some(Arc::new(new_entry));
                true
            } else {
                false
            }
        };
        if !ok {
            // Lost the race — release the just-written host blob (mirrors
            // the disk core's "lost the race -> fire_disk_release" cleanup).
            self.fire_host_release(&[host_id]);
            return None;
        }

        let mut out = EvictedEntry {
            block_ids: Vec::new(),
            gdn_slots: Vec::new(),
            mtp_filled,
        };
        if fire_block_release {
            if let Ok(hook) = self.block_release.lock() {
                if let Some(ref cb) = *hook {
                    let set: std::collections::HashSet<BlockId> =
                        unique_blocks.iter().copied().collect();
                    cb(&set, mtp_filled);
                }
            }
        } else {
            out.block_ids = unique_blocks.clone();
        }
        if old_kv_bytes > 0 {
            // Wave-3-audit Gap 2: do NOT decrement `total_bytes` here. This
            // is a tier MOVE, not a free — the device KV bytes reappear as
            // `kv_host_bytes` on the very same entry (set to `old_kv_bytes`
            // above), so `byte_size()` (`kv_bytes + gdn_bytes + kv_host_bytes
            // + gdn_host_bytes`) is unchanged and `total_bytes` (which tracks
            // the sum of every live entry's `byte_size()`, see
            // `used_bytes()`) must stay unchanged too — it is budget-neutral
            // at the tree level. Decrementing it here (the pre-fix behavior)
            // undercounted `total_bytes` for the entire host-resident
            // window, and then double-subtracted (usize-underflow risk) when
            // the entry was later reclaimed via
            // `remove_leaf`/`remove_leaf_inline`, whose
            // `freed = entry.byte_size()` already includes this same
            // `kv_host_bytes` charge. `kv_bytes` (the device-KV-specific
            // counter, disjoint from `total_bytes`) DOES decrease — the
            // device-resident bytes genuinely go to zero.
            self.kv_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
        }
        tracing::trace!(
            event = "radix_kv_host_demote",
            blocks = unique_blocks.len(),
            kv_bytes_freed = old_kv_bytes,
            host_blob_id = host_id.0,
            swa_window_only,
            inline = !fire_block_release,
        );
        Some(out)
    }

    /// Host-RAM tier T3 (ADR `docs/architecture/adr-host-kv-tier.md` §5.2/§8
    /// Wave 4) — host budget pressure trigger. Walks host-resident KV LEAF
    /// candidates (internal-node host-demote is deferred from Wave 3, so
    /// there is nothing else to walk), scores them through the SAME injected
    /// `kv_evict_policy` KV disk-tier eviction already uses (`pick_lru_path`,
    /// §5.2: "One policy object keeps owning all eviction decisions"), skips
    /// any candidate that is GPU-pinned (§5.3(b) — the OPPOSITE of T1, which
    /// deliberately does not veto on pin), and for the coldest evictable
    /// candidate performs the `HostResident -> OnDisk` transition:
    ///
    /// - If `kv_disk_id.is_some()` (INV-H2: a `Backed`-then-host-demoted
    ///   entry kept its disk copy): a pure metadata flip — release the host
    ///   blob, flip `tier`, no disk write, no `HostKvToDiskCallback` call.
    /// - Otherwise: calls the `HostKvToDiskCallback` hook (fetches the
    ///   still-in-host-RAM bytes and writes them to disk) BEFORE taking the
    ///   node's write lock (mirrors every other slow-I/O demote core in this
    ///   file — never hold a lock across a multi-GB copy/write). `None` (no
    ///   hook installed, or the write failed) declines this candidate: the
    ///   selector gives up (does NOT try a second candidate — see the
    ///   caller-facing doc for why one attempt is sufficient here) and
    ///   returns `false`.
    ///
    /// Two-stage pin veto, inherited from `demote_path_kv_to_disk` verbatim
    /// (§5.3(b)): a cheap advisory pre-check (this fn's own gather stage,
    /// via the SAME `is_evictable()` predicate `collect_evictable_leaves`
    /// uses, which already excludes `PIN_GPU_RESIDENT`) plus a re-check under
    /// the node's OWN write lock immediately before the swap, closing the
    /// TOCTOU window a pin landing mid-write could otherwise exploit.
    ///
    /// SAFETY / CALLER CONTRACT: like `demote_path_kv_to_disk`, this MUST NOT
    /// be called with the coordinator's own mutex held — the disk-release /
    /// host-release hooks may re-enter it. SYNCHRONOUS; can BLOCK for the
    /// duration of an NVMe write.
    ///
    /// Returns `true` iff a host-resident KV object was demoted to disk
    /// (freeing host budget for the caller's retry), `false` if there was no
    /// evictable host-resident candidate, the winner was pinned, or the
    /// disk-write hook declined.
    ///
    /// placement_hints (D20): a p3 hint-pinned leaf is a candidate only as a
    /// last resort, in a second pass that runs only when the first (unpinned)
    /// pass found NO candidate at all (a declined disk write does not fall
    /// through to p3). The pin is carried by the swap (`copy_of`).
    pub fn demote_coldest_host_kv_to_disk(&self) -> bool {
        self.demote_coldest_host_kv_to_disk_freed().is_some()
    }

    /// `demote_coldest_host_kv_to_disk`, returning the host KV bytes it moved.
    fn demote_coldest_host_kv_to_disk_freed(&self) -> Option<usize> {
        match self.demote_coldest_host_kv_to_disk_pass(false) {
            T3Pass::Done(b) => Some(b),
            T3Pass::Declined => None,
            T3Pass::NoCandidate => match self.demote_coldest_host_kv_to_disk_pass(true) {
                T3Pass::Done(b) => Some(b),
                _ => None,
            },
        }
    }

    fn demote_coldest_host_kv_to_disk_pass(&self, allow_p3: bool) -> T3Pass {
        self.expire_pins();
        let mut candidates: Vec<Candidate> = Vec::new();
        self.collect_host_resident_kv_leaves(&self.root, &[], &mut candidates, allow_p3);
        if candidates.is_empty() {
            return T3Pass::NoCandidate;
        }
        let now = self.clock.load(Ordering::Relaxed);
        let mut best: Option<(&Candidate, f64)> = None;
        for c in &candidates {
            let ec = crate::eviction_policy::EvictCandidate {
                now,
                last_access: c.ts,
                hit_count: c.hits,
                depth: 0.0,
                restored_at: 0,
                // p3 last-resort pass: the soft hint pin is not a veto here.
                pinned: c.pinned && !allow_p3,
                tier: Tier::HostResident,
            };
            let score = match self.kv_evict_policy.decide(&ec) {
                crate::eviction_policy::EvictDecision::Protected => continue,
                crate::eviction_policy::EvictDecision::Evict(s) => s,
            };
            match &best {
                None => best = Some((c, score)),
                Some((_, best_score)) if score > *best_score => best = Some((c, score)),
                _ => {}
            }
        }
        let full_path = match best {
            Some((c, _)) => c.path.clone(),
            None => return T3Pass::Declined, // every candidate policy-Protected
        };
        let node = match self.find_node_at_path_no_touch(&full_path) {
            Some(n) => n,
            None => return T3Pass::Declined,
        };
        // Advisory pre-check (§5.3(b), cheap fast path): reject an
        // already-pinned candidate before doing any I/O. Deliberately racy
        // against a pin landing after this read lock drops — closed by the
        // write-lock re-check below (F-2 style).
        let gathered_entry = {
            let n = node.read().unwrap();
            match n.entry.as_ref() {
                Some(e)
                    if e.meta.tier == Tier::HostResident
                        && t3_pin_ok(&e.meta, allow_p3) =>
                {
                    Arc::clone(e)
                }
                _ => return T3Pass::Declined,
            }
        };
        let host_id = match gathered_entry.kv_host_id {
            Some(id) => id,
            None => return T3Pass::Declined, // INV-H1 violation — defensive, should be unreachable
        };
        // G-2 fix: resolve which kind this `host_id` actually names via the
        // `host_kv_blob_kind` side-table `demote_leaf_kv_to_host_core`
        // populated at spill time, so the disk-write hook below is told the
        // CORRECT kind directly instead of guessing. Defaults to `KvObject`
        // only as a defensive fallback for an id that was somehow never
        // recorded (should be unreachable — every producer of `kv_host_id`
        // records it in the same call that creates the id) — this preserves
        // the OLD "try KvObject first" behavior for that pathological case
        // only, not as the normal-path mechanism anymore.
        let host_kind = self
            .host_kv_blob_kind
            .lock()
            .unwrap()
            .get(&host_id.0)
            .copied()
            .unwrap_or(HostKvBlobKind::KvObject);
        // Wave-3-audit Gap 2 (same `total_bytes` invariant, T3 leg): this
        // transition sets `kv_host_bytes: 0` below (byte_size() drops the
        // `kv_host_bytes` term to 0 — `OnDisk` entries are always
        // zero-charged for the KV dimension against `total_bytes`, see
        // `restore_kv_entry_node_common`'s doc) — unlike T1/T2 this is NOT a
        // tier move that stays budget-neutral, it is the point the KV bytes
        // actually leave `total_bytes`'s domain. Captured from
        // `gathered_entry` (stable under the later `Arc::ptr_eq` re-check)
        // rather than the post-swap entry, whose `kv_host_bytes` field has
        // already been zeroed. `gdn_host_bytes` is a separate field and is
        // completely unaffected by this KV-only transition (post-split
        // fix — the old shared `host_bytes` scalar made this ambiguous and
        // required a "decline mixed-charge" band-aid; that's no longer
        // needed since the two dimensions can no longer collide).
        let old_kv_host_bytes = gathered_entry.meta.kv_host_bytes;
        let existing_disk_id = gathered_entry.kv_disk_id;
        // INV-H2 free-metadata-flip vs real write — decided BEFORE the write
        // lock, since the real-write branch calls out to a (possibly slow)
        // L4 hook and must not hold any lock while doing so.
        let fresh_disk_id: Option<DiskId> = if existing_disk_id.is_some() {
            None // free flip — no write needed
        } else {
            let cb = self.host_kv_to_disk.lock().unwrap().clone();
            match cb.as_deref().and_then(|f| f(host_id, host_kind, &full_path)) {
                Some(id) => Some(id),
                None => return T3Pass::Declined, // no hook installed, or the write failed
            }
        };
        let final_disk_id = existing_disk_id.or(fresh_disk_id);
        // F-2 style re-check under the WRITE lock, immediately before the
        // swap: re-verify leaf/lock_ref/ref_count/tier/pin/entry-identity.
        let ok = {
            let mut n = node.write().unwrap();
            let still_ok = n.is_leaf()
                && n.lock_ref.load(Ordering::Relaxed) == 0
                && n.entry.as_ref().is_some_and(|e| {
                    e.meta.ref_count.load(Ordering::Relaxed) == 0
                        && t3_pin_ok(&e.meta, allow_p3)
                        && e.meta.tier == Tier::HostResident
                        && Arc::ptr_eq(e, &gathered_entry)
                });
            if still_ok {
                let entry = n.entry.as_ref().unwrap();
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        // Only the KV-attributable host charge zeroes here —
                        // `gdn_host_bytes` carries forward untouched via
                        // `..PrefixMeta::copy_of` below, since this is a
                        // KV-only (T3) transition.
                        kv_host_bytes: 0,
                        tier: Tier::OnDisk,
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: Vec::new(),
                    gdn_slot_ids: entry.gdn_slot_ids.clone(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids: entry.gdn_disk_ids.clone(),
                    gdn_host_ids: entry.gdn_host_ids.clone(),
                    kv_disk_id: final_disk_id,
                    kv_host_id: None,
                    // G-2 fix: the old comment here claimed "this selector
                    // never requests a window-only write" — that was true
                    // pre-Wave-3 wiring (T1 host-spill wasn't reachable in
                    // production, so a window-only `HostResident` entry could
                    // never reach T3), but is now FALSE the moment a real
                    // caller drives a window-only host spill (G-1 fix): a
                    // window-only host-resident entry genuinely CAN reach
                    // this disk-write-back path. Three cases, using the
                    // resolved `host_kind` (G-2, from the `host_kv_blob_kind`
                    // side-table):
                    //  - disk id unchanged (INV-H2 free-metadata-flip, or the
                    //    entry already had a surviving `kv_disk_id`): carry
                    //    the old window index forward unchanged, same
                    //    carry-iff-kv_disk_id-unchanged rule as every other
                    //    KV-tier swap in this file.
                    //  - disk id changed AND `host_kind == KvSwaWindow`: a
                    //    FRESH disk write of a window-only blob — mirror the
                    //    disk tier's own precedent for a fresh window spill
                    //    (`request_backup_swa_window_forced`'s swap, this
                    //    file, `swa_window_ids = vec![(full_path.len(),
                    //    SwaWindowId(new_id))]`) rather than silently
                    //    dropping INV-SW-1's index for a freshly-written
                    //    window object.
                    //  - disk id changed AND `host_kind == KvObject`: a fresh
                    //    FA-full write — no window locator to record.
                    swa_window_ids: if final_disk_id == entry.kv_disk_id {
                        entry.swa_window_ids.clone()
                    } else if host_kind == HostKvBlobKind::KvSwaWindow {
                        vec![(full_path.len(), SwaWindowId(final_disk_id.unwrap().0))]
                    } else {
                        Vec::new()
                    },
                    mtp_block_refs: entry.mtp_block_refs.clone(),
                };
                let mn_args = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                n.entry = Some(Arc::new(new_entry));
                Some(mn_args)
            } else {
                None
            }
        };
        match ok {
            Some((mn_token_len, mn_mtp, mn_kv, mn_gdn)) => {
                // The host blob is superseded either way (flip or real
                // write) — release it now that the swap is durable.
                self.fire_host_release(&[host_id]);
                self.fire_manifest_node(&full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);
                // Wave-3-audit Gap 2 (T3 leg, see `old_kv_host_bytes`'s doc
                // above): the swap just zeroed this entry's `kv_host_bytes`,
                // and `OnDisk` entries carry a permanent zero KV-host charge
                // — this is the one point in the T1/T2/T3 chain where the KV
                // bytes actually leave `total_bytes`'s domain (not a budget-
                // neutral tier move), so it must be decremented here.
                // `gdn_host_bytes` (and its `total_bytes` contribution, if
                // any) is completely unaffected by this KV-only transition.
                if old_kv_host_bytes > 0 {
                    self.total_bytes.fetch_sub(old_kv_host_bytes, Ordering::Relaxed);
                }
                tracing::trace!(
                    event = "radix_host_to_disk_demote",
                    free_flip = fresh_disk_id.is_none(),
                    p3_last_resort = allow_p3,
                );
                T3Pass::Done(old_kv_host_bytes)
            }
            None => {
                // Lost the race — release anything we just wrote fresh (the
                // free-flip case wrote nothing, so nothing to release there).
                if let Some(d) = fresh_disk_id {
                    self.fire_disk_release(&[d]);
                }
                T3Pass::Declined
            }
        }
    }

    /// Read-only walk collecting `Tier::HostResident` LEAF candidates for
    /// [`Self::demote_coldest_host_kv_to_disk`] (T3). Mirrors
    /// `collect_evictable_leaves`'s leaf branch (same `Candidate` shape, same
    /// `is_evictable()` gate — which already excludes locked/ref'd/pinned
    /// nodes, giving T3's pin veto for free at collection time; the
    /// write-lock re-check in the caller closes the remaining TOCTOU). Unlike
    /// `collect_evictable_leaves`, this does NOT collect internal nodes
    /// (Wave 3/4 scope: internal-node host-demote is deferred) and does NOT
    /// apply the D12 priority-immunity class logic `pick_lru_path` layers on
    /// top of the policy score — the ADR's T3 spec is "score via the existing
    /// policy, skip pinned candidates," with no mention of immunity classes;
    /// kept as a deliberate simplification (flagged in the Wave 4
    /// implementation report) rather than silently importing `pick_lru_path`'s
    /// full selection logic.
    #[allow(clippy::only_used_in_recursion)] // kept a method for symmetry with `collect_evictable_leaves`
    fn collect_host_resident_kv_leaves(
        &self,
        node_ref: &Arc<RwLock<RadixNode>>,
        path: &[TokenId],
        out: &mut Vec<Candidate>,
        allow_p3: bool,
    ) {
        let node = node_ref.read().unwrap();
        for child_ref in node.children.values() {
            let child = child_ref.read().unwrap();
            let mut child_path = path.to_vec();
            child_path.extend_from_slice(&child.tokens);
            // `allow_p3` (T3 last-resort pass): also take an idle leaf held
            // only by a soft p3 hint pin.
            let p3_idle = allow_p3
                && child.lock_ref.load(Ordering::Relaxed) == 0
                && child.entry.as_ref().is_some_and(|e| {
                    e.meta.ref_count.load(Ordering::Relaxed) == 0 && t3_pin_ok(&e.meta, true)
                });
            if child.is_leaf() && (child.is_evictable() || p3_idle) {
                if let Some(e) = child.entry.as_ref() {
                    if e.meta.tier == Tier::HostResident {
                        out.push(Candidate {
                            ts: child.last_access.load(Ordering::Relaxed),
                            path: child_path.clone(),
                            has_blocks: false,
                            has_slots: false,
                            is_leaf: true,
                            hits: child.hit_count.load(Ordering::Relaxed),
                            pinned: e.meta.is_pinned_at_all(),
                            token_len: e.token_len,
                            priority: e.meta.priority.load(Ordering::Relaxed),
                            session_ref: e.meta.session_ref.load(Ordering::Relaxed),
                            protected: e.meta.hint_p2_refs.load(Ordering::Relaxed) > 0,
                            // T3 candidates are never offered to `pick_lru_path`.
                            gdn_pin_held: false,
                        });
                    }
                }
            }
            let recurse = !child.is_leaf();
            let sub_path = child_path;
            // Drop the child's read guard BEFORE recursing (mirrors
            // `collect_evictable_leaves`'s identical `drop(child);` — recursing
            // while still holding this thread's own read lock on `child_ref`
            // is the reentrant-lock hazard that pattern exists to avoid).
            drop(child);
            if recurse {
                self.collect_host_resident_kv_leaves(child_ref, &sub_path, out, allow_p3);
            }
        }
    }

    /// Host-RAM tier T3, GDN dimension (ADR §5.2/§7.2/§8 Wave 5) — host
    /// budget pressure trigger for a host-resident GDN snapshot. Sibling of
    /// [`Self::demote_coldest_host_kv_to_disk`], adapted for GDN's
    /// per-POSITION residency (§3.4: GDN has no `Tier` field; a candidate is
    /// a `(path, pos)` pair, not a whole entry/node). Walks EVERY node (leaf
    /// or internal — GDN host residency is not leaf-restricted, unlike KV's
    /// T3) collecting `gdn_host_ids` positions, scores them through the
    /// injected `gdn_evict_policy` (the SAME policy object
    /// `evict_one_gdn_from_chain` already consults — never the KV
    /// `kv_evict_policy`), skips any candidate whose owning entry is
    /// GPU-pinned (mirrors `is_evictable()`'s veto, via `is_evictable()`
    /// itself at collection time), and for the coldest evictable candidate
    /// performs the `gdn_host_ids -> gdn_disk_ids` transition for that ONE
    /// position:
    ///
    /// - If that position already has a `gdn_disk_ids` entry (INV-G1/§7.2:
    ///   WriteThrough already wrote a disk copy before the host spill): a
    ///   pure metadata flip — release the host blob, drop the
    ///   `gdn_host_ids` pair, no disk write, no `HostGdnToDiskCallback` call.
    /// - Otherwise: calls `HostGdnToDiskCallback` (fetches the still-in-host
    ///   -RAM bytes and writes them to disk) BEFORE taking the node's write
    ///   lock (mirrors every other slow-I/O demote core in this file).
    ///   `None` declines this candidate: the selector gives up (does NOT
    ///   try a second candidate, same one-attempt-per-call contract as the
    ///   KV sibling) and returns `false`.
    ///
    /// Two-stage pin veto, inherited from `demote_coldest_host_kv_to_disk`
    /// verbatim: a cheap advisory pre-check at collection time
    /// (`is_evictable()`, which excludes `PIN_GPU_RESIDENT`) plus a re-check
    /// under the node's OWN write lock immediately before the swap.
    ///
    /// SAFETY / CALLER CONTRACT: like `demote_coldest_host_kv_to_disk`, this
    /// MUST NOT be called with the coordinator's own mutex held. SYNCHRONOUS;
    /// can BLOCK for the duration of an NVMe write.
    ///
    /// Returns `true` iff a host-resident GDN snapshot was demoted to disk
    /// (freeing host budget for the caller's retry), `false` if there was no
    /// evictable host-resident candidate, the winner was pinned, or the
    /// disk-write hook declined.
    pub fn demote_coldest_host_gdn_to_disk(&self) -> bool {
        self.expire_pins();
        let mut candidates: Vec<GdnHostCandidate> = Vec::new();
        self.collect_host_resident_gdn_positions(&self.root, &[], &mut candidates);
        if candidates.is_empty() {
            return false;
        }
        let now = self.clock.load(Ordering::Relaxed);
        let mut best: Option<(&GdnHostCandidate, f64)> = None;
        for c in &candidates {
            let ec = crate::eviction_policy::EvictCandidate {
                now,
                last_access: c.ts,
                hit_count: c.hits,
                depth: 0.0,
                restored_at: c.restored_at,
                pinned: c.pinned,
                tier: Tier::HostResident,
            };
            let score = match self.gdn_evict_policy.decide(&ec) {
                crate::eviction_policy::EvictDecision::Protected => continue,
                crate::eviction_policy::EvictDecision::Evict(s) => s,
            };
            match &best {
                None => best = Some((c, score)),
                Some((_, best_score)) if score > *best_score => best = Some((c, score)),
                _ => {}
            }
        }
        let (full_path, pos) = match best {
            Some((c, _)) => (c.path.clone(), c.pos),
            None => return false, // every candidate policy-Protected
        };
        let node = match self.find_node_at_path_no_touch(&full_path) {
            Some(n) => n,
            None => return false,
        };
        // Advisory pre-check (cheap fast path): reject an already-pinned
        // candidate, or one whose (pos, host_id) has already raced away,
        // before doing any I/O. Deliberately racy against a concurrent
        // change landing after this read lock drops — closed by the
        // write-lock re-check below.
        let (gathered_entry, host_id) = {
            let n = node.read().unwrap();
            match n.entry.as_ref() {
                Some(e) if !e.meta.is_pinned_at_all() => {
                    match e.gdn_host_ids.iter().find(|(p, _)| *p == pos) {
                        Some((_, h)) => (Arc::clone(e), *h),
                        None => return false,
                    }
                }
                _ => return false,
            }
        };
        // INV-G1/§7.2: a position that already has a `gdn_disk_ids` entry
        // (WriteThrough wrote it before the host spill) needs no fresh
        // write — pure metadata flip.
        let existing_disk_id = gathered_entry
            .gdn_disk_ids
            .iter()
            .find(|(p, _)| *p == pos)
            .map(|(_, d)| *d);
        let fresh_disk_id: Option<DiskId> = if existing_disk_id.is_some() {
            None // free flip — no write needed
        } else {
            let cb = self.host_gdn_to_disk.lock().unwrap().clone();
            match cb.as_deref().and_then(|f| f(host_id, &full_path, pos)) {
                Some(id) => Some(id),
                None => return false, // no hook installed, or the write failed
            }
        };
        let final_disk_id = existing_disk_id.or(fresh_disk_id);
        // Byte accounting: GDN snapshots are fixed-size (ADR §3.4), so
        // `gdn_host_bytes / len(gdn_host_ids)` is an exact per-position
        // share. Post-split fix: `gdn_host_bytes` is now exclusively
        // GDN-attributable by construction (no more shared scalar with the
        // KV dimension), so this is exact even when the same entry also has
        // a live `kv_host_id` — the "decline mixed-charge candidates"
        // band-aid that used to guard this (Wave-5-audit-round-4 Fix 5) has
        // been removed as no longer necessary.
        let ok = {
            let mut n = node.write().unwrap();
            let still_ok = n.entry.as_ref().is_some_and(|e| {
                !e.meta.is_pinned_at_all()
                    && Arc::ptr_eq(e, &gathered_entry)
                    && e.gdn_host_ids.iter().any(|(p, h)| *p == pos && *h == host_id)
            });
            if still_ok {
                let entry = n.entry.as_ref().unwrap();
                let per_pos_share = entry.meta.gdn_host_bytes / entry.gdn_host_ids.len().max(1);
                let new_host_ids: Vec<(usize, HostBlobId)> = entry
                    .gdn_host_ids
                    .iter()
                    .filter(|(p, _)| *p != pos)
                    .copied()
                    .collect();
                let mut new_disk_ids = entry.gdn_disk_ids.clone();
                if existing_disk_id.is_none() {
                    if let Some(d) = final_disk_id {
                        new_disk_ids.push((pos, d));
                    }
                }
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        gdn_host_bytes: entry.meta.gdn_host_bytes.saturating_sub(per_pos_share),
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: entry.block_refs.clone(),
                    gdn_slot_ids: entry.gdn_slot_ids.clone(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids: new_disk_ids,
                    gdn_host_ids: new_host_ids,
                    kv_disk_id: entry.kv_disk_id,
                    kv_host_id: entry.kv_host_id,
                    swa_window_ids: entry.swa_window_ids.clone(),
                    mtp_block_refs: entry.mtp_block_refs.clone(),
                };
                let mn_args = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                n.entry = Some(Arc::new(new_entry));
                Some((mn_args, per_pos_share))
            } else {
                None
            }
        };
        match ok {
            Some(((mn_token_len, mn_mtp, mn_kv, mn_gdn), per_pos_share)) => {
                self.fire_host_release(&[host_id]);
                self.fire_manifest_node(&full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);
                if per_pos_share > 0 {
                    // Budget-neutral (free flip) or a real write — either
                    // way the host charge leaves `total_bytes`' domain
                    // exactly like the KV T3 sibling's `old_kv_host_bytes`.
                    // Saturating (not raw `fetch_sub`) as a defensive
                    // belt-and-suspenders measure against any future
                    // accounting mistake, matching the sibling
                    // `saturating_sub` already used on `gdn_host_bytes`
                    // above for the exact same value.
                    self.total_bytes
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                            Some(v.saturating_sub(per_pos_share))
                        })
                        .ok();
                }
                tracing::trace!(
                    event = "radix_gdn_host_to_disk_demote",
                    pos,
                    free_flip = fresh_disk_id.is_none(),
                );
                true
            }
            None => {
                if let Some(d) = fresh_disk_id {
                    self.fire_disk_release(&[d]);
                }
                false
            }
        }
    }

    /// Read-only walk collecting `gdn_host_ids` `(path, pos)` candidates for
    /// [`Self::demote_coldest_host_gdn_to_disk`] (T3). Unlike
    /// `collect_host_resident_kv_leaves`, this is NOT leaf-restricted — GDN
    /// host residency is a per-position property that can live on internal
    /// nodes too (mirrors `evict_one_gdn_from_chain`, which evicts both leaf
    /// and internal GDN candidates). `is_evictable()` gives the pin veto for
    /// free at collection time (same discipline as the KV sibling); the
    /// write-lock re-check in the caller closes the remaining TOCTOU.
    #[allow(clippy::only_used_in_recursion)] // kept a method for symmetry with `collect_evictable_leaves`
    fn collect_host_resident_gdn_positions(
        &self,
        node_ref: &Arc<RwLock<RadixNode>>,
        path: &[TokenId],
        out: &mut Vec<GdnHostCandidate>,
    ) {
        let node = node_ref.read().unwrap();
        for child_ref in node.children.values() {
            let child = child_ref.read().unwrap();
            let mut child_path = path.to_vec();
            child_path.extend_from_slice(&child.tokens);
            if child.is_evictable() {
                if let Some(e) = child.entry.as_ref() {
                    for (pos, _hid) in e.gdn_host_ids.iter() {
                        out.push(GdnHostCandidate {
                            path: child_path.clone(),
                            pos: *pos,
                            ts: child.last_access.load(Ordering::Relaxed),
                            hits: child.hit_count.load(Ordering::Relaxed),
                            pinned: e.meta.is_pinned_at_all(),
                            restored_at: child.gdn_restored_at.load(Ordering::Relaxed),
                        });
                    }
                }
            }
            let sub_path = child_path;
            // Drop the child's read guard BEFORE recursing (mirrors
            // `collect_host_resident_kv_leaves`'s identical discipline).
            drop(child);
            self.collect_host_resident_gdn_positions(child_ref, &sub_path, out);
        }
    }

    /// Core demote logic. `fire_block_release=true` returns the blocks via the
    /// block_release hook (non-inline); `false` returns them in the
    /// `EvictedEntry` for the caller to free (inline, under coord lock).
    /// `force=true` bypasses the `should_spill_on_evict(SpillPool::Kv, hit)`
    /// spill-policy gate below (D2 control-plane demote, `force=false` for
    /// both reactive eviction call sites — see `demote_leaf_kv_to_disk`/
    /// `demote_leaf_kv_to_disk_inline`), mirroring `request_backup_impl`'s
    /// `force` parameter. Returns `Some(EvictedEntry)` on a successful demote
    /// (block_ids populated only when `!fire_block_release`), `None`
    /// otherwise.
    fn demote_leaf_kv_to_disk_core(
        &self,
        full_path: &[TokenId],
        fire_block_release: bool,
        force: bool,
    ) -> Option<EvictedEntry> {
        self.note_device_op_site("demote_leaf_kv_to_disk_core");
        // Only attempt if a KV spill hook is installed.
        {
            let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if h.is_none() {
                return None;
            }
        }
        // Walk to the leaf.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        // Gather block ids + GDN slots + spill-eligibility under the node read
        // lock, build the spill requests, then call the hooks OUTSIDE the lock.
        // W1 (unified leaf demote): a GDN-bearing leaf spills BOTH its KV blocks
        // and its GDN snapshots, surviving as a `tier=OnDisk` router with
        // `kv_disk_id` + `gdn_disk_ids` (was: declined → deleted, which made KV
        // offload structurally dead on hybrid models where every leaf has GDN).
        let (unique_blocks, mtp_filled, old_kv_bytes, gdn_slots, gdn_positions, gdn_on_disk, old_gdn_bytes, was_backed, existing_kv_disk_id, gathered_entry) = {
            let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            // Eligible only if: a leaf, evictable (lock_ref==0/unpinned), has an
            // entry with KV blocks, and is NOT already OnDisk. GDN slots no
            // longer disqualify — they are spilled alongside the KV (W1).
            if !node.is_leaf() || !node.is_evictable() {
                return None;
            }
            let entry = node.entry.as_ref()?;
            // W2: a `Backed` node already has a disk copy — evicting it just
            // frees the GPU copy (no re-spill), so the spill policy gate does
            // NOT apply (the spill already happened at backup time). Only a
            // `Resident` node's eviction is a fresh spill decision.
            let was_backed = entry.meta.tier == Tier::Backed;
            if !force && !was_backed {
                // §5.3 step 4 / §C8: the spill policy decides whether this leaf
                // is worth spilling given its reuse count. A never-reused leaf
                // under WriteBack is dropped (delete), avoiding write-
                // amplification. W4: the leaf-demote gate is the KV decision
                // (the gating resource); the GDN portion is independently gated
                // inside `maybe_spill_gdn`.
                //
                // Exception: a freshly-finalized leaf (hit_count=0) that holds
                // BOTH KV blocks AND GDN snapshots is a multi-turn session
                // finalize node. The NEXT request will hit it (it has hit_count=0
                // only because no subsequent request has arrived yet). Spill
                // rather than delete so the radix hit can restore from NVMe;
                // deletion forecloses the hit forever and breaks multi-turn reuse.
                //
                // Without this, a multi-turn agentic session whose working set
                // outgrows the KV pool loses every finalize node > the spill-
                // survivor boundary: the longest node (e.g. 41839 tok, hit=0)
                // is evicted before the next turn hits it, `selective:N`
                // declines (hit < N), and it's DELETED — so the next turn's
                // radix match caps at the last *spilled* node (e.g. 32768) and
                // actual_prefill never shrinks (NodeBB replay: matched frozen
                // at 32768 from turn 7+). A fresh leaf carrying GDN snapshots is
                // unambiguously a conversation-turn finalize node (cold disjoint
                // prompts don't retain GDN past finalize), so spilling it is the
                // correct multi-turn-reuse design, not write-amplification.
                //
                // Gated on LAIATH_SPILL_FRESH_FINALIZE (default off): spilling
                // fresh finalize nodes keeps more disk-backed routers alive,
                // which deepens multi-turn reuse BUT raises resident pool
                // pressure (each Backed node holds its GPU copy until evicted).
                // On a pool too small for the turn's restore+prefill working
                // set this can tip into PoolExhausted. Opt-in so deployments
                // with adequate pool headroom benefit while the default stays
                // safe for tight pools (e.g. e2e suite at 1728 blocks).
                let hit = node.hit_count.load(Ordering::Relaxed);
                let spill_fresh = std::env::var("LAIATH_SPILL_FRESH_FINALIZE")
                    .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    .unwrap_or(false);
                let fresh_multiturn_finalize =
                    spill_fresh && hit == 0 && !entry.gdn_slot_ids.is_empty();
                if !fresh_multiturn_finalize
                    && !self.should_spill_on_evict(SpillPool::Kv, hit)
                {
                    return None;
                }
            }
            // Accept Resident (fresh spill) or Backed (cheap GPU-free, reuse
            // disk copy). OnDisk/Restoring have no GPU copy to demote.
            if (entry.meta.tier != Tier::Resident && entry.meta.tier != Tier::Backed)
                || entry.block_refs.is_empty()
            {
                return None;
            }
            let existing_kv_disk_id = entry.kv_disk_id;
            // CRITICAL (audit): gather in LOGICAL block order, NOT HashSet order.
            // The on-disk object stores K/V per block in this order, and restore
            // scatters segment `bi` into the bi-th freshly-allocated block, then
            // labels block_refs in that same order. If we gathered in arbitrary
            // HashSet order, restore would map logical position p to the wrong
            // physical block → scrambled KV → silently wrong tokens (the
            // byte-count check can't catch a same-size reorder). ADR-12 index-
            // alias: every FA layer references the same BlockId sequence, so
            // layer 0's order IS the canonical logical order. Dedup is
            // order-preserving (a block id repeats across layers, never within
            // a single layer's logical sequence).
            let mut seen: std::collections::HashSet<BlockId> =
                std::collections::HashSet::new();
            let unique: Vec<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .filter(|id| seen.insert(*id))
                .collect();
            if unique.is_empty() {
                return None;
            }
            // Dedupe the GDN slots paired with their snapshot positions (one
            // logical slot may appear at multiple positions; the gdn_release
            // hook dec_refs once per id, so duplicates would over-release —
            // symmetric with `strip_gdn_from_node` / `remove_leaf`).
            let mut seen_slot: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut slots: Vec<GdnSlotId> = Vec::new();
            let mut positions: Vec<usize> = Vec::new();
            for (p, s) in entry.gdn_slot_ids.iter() {
                if seen_slot.insert(s.0) {
                    slots.push(*s);
                    positions.push(*p);
                }
            }
            // DUAL-STATE (audit #3): a restored leaf holds a snap BOTH resident
            // (gdn_slot_ids) AND on-disk (gdn_disk_ids) for the same pos. Reuse
            // the existing disk_id for already-spilled positions rather than
            // re-spilling to the same content-addressed path (which would unlink
            // the live object + drift accounting). Mirrors `strip_gdn_from_node`.
            let on_disk: std::collections::HashMap<usize, DiskId> =
                entry.gdn_disk_ids.iter().map(|(p, d)| (*p, *d)).collect();
            (
                unique,
                entry.mtp_filled,
                entry.meta.kv_bytes,
                slots,
                positions,
                on_disk,
                entry.meta.gdn_bytes,
                was_backed,
                existing_kv_disk_id,
                entry.clone(),
            )
        };

        // W2: if already Backed, REUSE the existing KV disk object — do NOT
        // re-spill (this is the whole point: the spill cost was paid at backup
        // time, so eviction is cheap). Otherwise spill fresh. KV before GDN so
        // an early KV decline leaves nothing to clean up.
        let (disk_id, kv_freshly_spilled) = if was_backed {
            match existing_kv_disk_id {
                Some(d) => (d, false),
                // Backed but no kv_disk_id (GDN-only backup) — treat the KV as
                // a fresh spill on eviction.
                None => {
                    // F-1 fix: clone the `Arc` out and drop the lock guard
                    // BEFORE invoking (blocking NVMe I/O) — see field doc.
                    let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                    // G-NEW-O: demote/eviction always wants the FA-full blob.
                    match h
                        .as_deref()
                        .and_then(|cb| cb(&unique_blocks, full_path, mtp_filled, false))
                    {
                        Some(d) => (d, true),
                        None => return None,
                    }
                }
            }
        } else {
            // F-1 fix: same clone-then-drop-lock rationale as above.
            let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            // G-NEW-O: demote/eviction always wants the FA-full blob.
            match h
                .as_deref()
                .and_then(|cb| cb(&unique_blocks, full_path, mtp_filled, false))
            {
                Some(d) => (d, true),
                None => return None, // hook declined → caller deletes the leaf
            }
        };

        // Spill the GDN snapshots (only positions not already on disk); combine
        // with the reused already-on-disk ids. Wave 5 (ADR §7.1/§8): try the
        // host tier FIRST via `maybe_spill_gdn_host_then_disk`, which itself
        // falls through to `maybe_spill_gdn` (disk) for whatever positions
        // the host tier declined — both calls happen OUTSIDE any node lock
        // (GPU→host copy + async enqueue).
        let (gdn_host_ids_fresh, gdn_disk_ids, gdn_freshly_spilled, gdn_stale): GdnSpillOutcome = {
            let hit_count = {
                // Re-read for the GDN policy gate (same value the top gate used).
                let n = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                n.hit_count.load(Ordering::Relaxed)
            };
            let mut to_spill_slots: Vec<GdnSlotId> = Vec::new();
            let mut to_spill_pos: Vec<usize> = Vec::new();
            let mut kept: Vec<(usize, DiskId)> = Vec::new();
            for (i, p) in gdn_positions.iter().enumerate() {
                if let Some(d) = gdn_on_disk.get(p) {
                    kept.push((*p, *d)); // reuse existing on-disk object
                } else {
                    to_spill_slots.push(gdn_slots[i]);
                    to_spill_pos.push(*p);
                }
            }
            // F-3 fix: thread the outer `force` through instead of hardcoding
            // `false` — a forced (control-plane) KV demote must force the GDN
            // spill too, same rationale as `spill_gdn_slot`'s `force=true`:
            // dropping a GDN snapshot on a policy that says "don't spill"
            // would silently lose the snapshot the next turn needs. `force`
            // only gates the DISK half (see `maybe_spill_gdn_host_then_disk`'s
            // doc — host-spill is never gated by the disk write-amplification
            // policy).
            let (host_fresh, disk_fresh) = self.maybe_spill_gdn_host_then_disk(
                &to_spill_slots, full_path, &to_spill_pos, hit_count, force,
            );
            let mut combined = kept.clone();
            combined.extend(disk_fresh.iter().copied());
            // Release any pre-existing on-disk id whose pos is NOT carried
            // forward (none here normally — we carry every gathered pos — but
            // keep the schema honest against partial-spill policy declines).
            let carried: std::collections::HashSet<usize> =
                combined.iter().map(|(p, _)| *p).collect();
            let stale: Vec<DiskId> = gdn_on_disk
                .iter()
                .filter(|(p, _)| !carried.contains(p))
                .map(|(_, d)| *d)
                .collect();
            let freshly: Vec<DiskId> = disk_fresh.iter().map(|(_, d)| *d).collect();
            (host_fresh, combined, freshly, stale)
        };

        // Swap the entry to a fully-OnDisk router: empty block_refs AND empty
        // gdn_slot_ids, tier=OnDisk, kv_disk_id + gdn_disk_ids set. The MTP
        // block_refs (index-aliased) are recorded so restore can rebuild the
        // alias (§7.3). INV-SYNC: gdn_slot_ids becomes empty → detach from
        // mamba_lru under this same node write lock (node → chain order).
        // G-NEW-Q: the hook calls below (`fire_manifest_node`, race-loser
        // `fire_disk_release`) run AFTER this block closes and the node write
        // lock is dropped — they used to run while the lock was held, which
        // stacked an unconditional fsync (via `DiskBackingStore::record_node`/
        // `enqueue_unlink`) under the radix node's write lock. The block below
        // only prepares/captures the values each hook needs; the manifest NODR
        // append order is therefore no longer guaranteed to match entry-swap
        // order under concurrent same-node swaps. Safety of a reordered/stale
        // NODR tuple does NOT rest on `replay_manifest`'s end-of-replay
        // `nodes.retain` (that drops a node tuple naming any id which is not
        // live in `seed.objects` at end-of-replay — i.e. it catches DELR'd or
        // never-written ids, NOT stale-but-still-live ones, which is exactly
        // what a reordered tuple names) — it rests on `DiskId`s being monotonically
        // allocated and NEVER reused (`DiskBackingStore::next_id: AtomicU64`,
        // replay resumes at `max_id + 1`), so a reordered/stale tuple can only
        // ever reference ids that were validly this node's own history, never
        // another node's or a recycled id.
        //
        // Residual NOT covered: a truncated NODR ladder — e.g. two concurrent
        // same-node swaps where the "loser" tuple omits an id the "winner"
        // tuple included — can leave that omitted disk object with zero
        // referents on replay (`path_refs` reseeded to 0, then driven only by
        // the engine's rehydrate calling `reinsert_ondisk` →
        // `DiskBackingStore::retain_disk_object`) and no future DELR to
        // reclaim it. This is NOT self-healing: a permanent orphan under
        // `budget_bytes == 0` (unbounded budget), reclaimable only via LRU
        // budget eviction if a budget is actually configured. Tracked as
        // G-NEW-S in the architecture doc's §7 gaps table.
        //
        // SCOPE UPDATE (2026-09-16): G-NEW-S had TWO sources, only one of
        // which is the concurrency residual described above.
        //  (a) FIXED — `strip_gdn_from_node` mutated `gdn_disk_ids` (adopting
        //      freshly spilled objects, dropping stale ones) while firing NO
        //      `fire_manifest_node` at all, so it truncated the node's NODR
        //      tuple DETERMINISTICALLY, no race needed. It now records the
        //      post-strip membership; see the G-NEW-S fix comment in that fn
        //      and `tests/radix_strip_gdn_manifest_test.rs`.
        //  (b) STILL OPEN — the append-order race above, which the G-NEW-Q
        //      hoist created: the losing emitter's NODR can land AFTER the
        //      winner's even though its entry was installed FIRST. Closing it
        //      needs per-path NODR serialization or a replay-time on-disk
        //      liveness sweep; neither is in scope here.
        // G-3 fix (defensive; currently INERT — `gdn_host_ids` has no
        // producer until Wave 5, so always empty today): this demote fully
        // spills GDN to disk (`gdn_slot_ids: Vec::new()` below, `OnDisk`
        // ladder becomes the sole GDN residency), dropping — not carrying —
        // any of the OLD entry's host-resident GDN snapshots. Captured under
        // the write lock below and released AFTER it drops (mirroring every
        // other host/disk release in this file), so this doesn't silently
        // become a live leak the moment Wave 5 starts populating
        // `gdn_host_ids`.
        let mut old_gdn_host_ids: Vec<HostBlobId> = Vec::new();
        // Wave 5 byte accounting (see the write-lock block below for the
        // derivation): `old_gdn_host_bytes_for_total` is whatever
        // `gdn_host_bytes` this entry had BEFORE the swap (this path never
        // host-spills KV, so `kv_host_bytes` is always 0 here and is left
        // untouched), which is being replaced wholesale — it must leave
        // `total_bytes`' domain. `gdn_bytes_left_domain` is the portion of
        // `old_gdn_bytes` that went to disk (NOT host) — only that portion
        // leaves `total_bytes`' domain; the host-bound portion is a
        // budget-neutral tier move (mirrors the T1 KV host-demote's
        // documented "do NOT decrement total_bytes for a tier move" rule).
        let mut old_gdn_host_bytes_for_total: usize = 0;
        let mut gdn_bytes_left_domain: usize = 0;
        let manifest_node_args: Option<ManifestNodeArgs> = {
            let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            // Re-check eligibility under the write lock (TOCTOU vs a concurrent
            // match that may have locked/restored the node). W2: accept
            // Resident OR Backed (both have a live GPU copy to demote).
            // F-2 fix: also re-run the `is_evictable()` gate here — the wrapper
            // (`demote_path_kv_to_disk`) only checked the pin under a READ lock
            // BEFORE the (potentially hundreds-of-ms) spill hook ran above; a
            // concurrent `pin_with_ttl` or lock-ref bump landing during that
            // window must still be caught here, under the write lock, right
            // before the entry is swapped.
            //
            // ASYMMETRY (F-4, intentional — not an inconsistency with
            // `demote_internal_kv_to_disk_core`, which re-checks the PIN BIT
            // ONLY): the FULL `is_evictable()` is correct *here* because the
            // leaf gather stage above already required full `is_evictable()`
            // — a leaf is never admitted while locked, so re-asserting the
            // same predicate can only reject state that genuinely changed
            // under-foot. The internal core cannot do that: its gather stage
            // deliberately admits `!is_evictable()` `Tier::Backed` nodes via
            // the §6.2 `locked_backed` carve-out, so re-imposing
            // `lock_ref == 0` there would disable the W1-wedge fix on every
            // call rather than close a race.
            // The entry check is `Arc::ptr_eq` against the entry the gather
            // stage above actually read (mirrors `strip_gdn_from_node`'s
            // write-lock re-check): entries are immutable and always replaced
            // wholesale, so identity is the only check that makes the stale
            // gather-stage snapshot (`unique_blocks`, `gdn_positions`,
            // `gdn_on_disk`, `existing_kv_disk_id`, and the objects the spill
            // hooks already wrote above) provably still describe THIS entry.
            let still_ok = node.is_evictable()
                && node.entry.as_ref().is_some_and(|e| {
                    (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                        && !e.block_refs.is_empty()
                        && Arc::ptr_eq(e, &gathered_entry)
                });
            if !still_ok {
                None
            } else {
                let entry = node.entry.as_ref()?;
                old_gdn_host_ids = entry.gdn_host_ids.iter().map(|(_, h)| *h).collect();
                // Wave 5 byte accounting: this function never host-spills
                // KV (that is the separate `demote_leaf_kv_to_host_core` T1
                // path, and a Resident/Backed entry admitted by the
                // gather-stage gate above cannot simultaneously be
                // `tier=HostResident`, which is the only tier
                // `kv_host_id.is_some()` implies), so `kv_host_bytes` is
                // always 0 on this path and is left untouched (carried
                // forward via `..PrefixMeta::copy_of` below). Split the
                // device-resident `old_gdn_bytes` proportionally across the
                // freshly host-accepted vs disk-spilled position counts (GDN
                // snapshots are fixed-size, ADR §3.4, so a count-proportional
                // split is a reasonable approximation — flagged as a
                // trade-off, the ADR does not specify an exact per-position
                // split formula for partial host/disk spill).
                let gdn_host_bytes_new = if gdn_positions.is_empty() {
                    0
                } else {
                    old_gdn_bytes * gdn_host_ids_fresh.len() / gdn_positions.len()
                };
                let gdn_bytes_to_disk = old_gdn_bytes.saturating_sub(gdn_host_bytes_new);
                old_gdn_host_bytes_for_total = entry.meta.gdn_host_bytes;
                gdn_bytes_left_domain = gdn_bytes_to_disk;
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        ref_count: AtomicU32::new(0),
                        kv_bytes: 0,
                        gdn_bytes: 0,
                        // Replaces whatever `gdn_host_bytes` this entry had
                        // before with the freshly host-spilled share — the
                        // OLD share is released via `old_gdn_host_ids` below
                        // and untracked from `total_bytes` via
                        // `old_gdn_host_bytes_for_total`. `kv_host_bytes`
                        // is untouched (see comment above).
                        gdn_host_bytes: gdn_host_bytes_new,
                        pinned: AtomicU32::new(entry.meta.pinned_after_rewrite()),
                        tier: Tier::OnDisk,
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: Vec::new(),
                    gdn_slot_ids: Vec::new(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    // W1: the leaf's GDN snapshots are now on disk (reused +
                    // freshly spilled). A future hit restores them via the same
                    // path as a stripped internal node.
                    gdn_disk_ids: gdn_disk_ids.clone(),
                    // Wave 5: the freshly host-accepted positions (INV-G1: by
                    // construction disjoint from `gdn_disk_ids`'s freshly
                    // spilled positions — the host/disk split above is a
                    // partition of `to_spill_pos`, never both for the same
                    // pos). Any host ids the OLD entry carried are dropped
                    // here (released via `old_gdn_host_ids` below) — this
                    // function always fully replaces the GDN dimension,
                    // mirroring its existing full-wipe treatment of
                    // `gdn_slot_ids`/`gdn_bytes`.
                    gdn_host_ids: gdn_host_ids_fresh.clone(),
                    kv_disk_id: Some(disk_id),
                    kv_host_id: None,
                    // D15a: `disk_id` is always the FA-full blob here
                    // (G-NEW-O: demote/eviction always requests
                    // `swa_window_only=false`), so carry the old window index
                    // only when it happens to be unchanged (the W2 "reuse
                    // existing Backed kv_disk_id" branch above); a fresh spill
                    // clears it per the carry-iff-kv_disk_id-unchanged rule.
                    swa_window_ids: if Some(disk_id) == entry.kv_disk_id {
                        entry.swa_window_ids.clone()
                    } else {
                        Vec::new()
                    },
                    // Record the FA block layout (per-layer counts) the object was
                    // gathered with, so restore allocates the right block count and
                    // rebuilds the MTP/FA index-alias (§7.3). We keep the unique
                    // block ids; restore re-allocates fresh ids and scatters in
                    // gather order.
                    mtp_block_refs: if entry.mtp_filled {
                        entry.mtp_block_refs.clone()
                    } else {
                        Vec::new()
                    },
                };
                // Cross-restart persistence: this entry just became `tier=OnDisk`
                // (KV object + GDN ladder on disk). Record its membership so a fresh
                // process reinserts it on rehydrate. Capture before the Arc move.
                let mn_args = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                node.entry = Some(Arc::new(new_entry));
                // INV-SYNC mount (demote): the node no longer holds GDN slots →
                // detach from the chain, under the same node write lock.
                self.mamba_lru_detach(&mut node, &current);
                Some(mn_args)
            }
        };
        let (mn_token_len, mn_mtp, mn_kv, mn_gdn) = match manifest_node_args {
            Some(args) => args,
            None => {
                // Lost the race — the objects we FRESHLY wrote are now orphaned;
                // release them. Reused already-on-disk ids (the Backed node's
                // existing kv_disk_id, and reused GDN positions) still belong to
                // the (now changed) live entry, so we must NOT release those.
                if kv_freshly_spilled {
                    self.fire_disk_release(&[disk_id]);
                }
                self.fire_disk_release(&gdn_freshly_spilled);
                // Wave-5-audit-round-4 Fix 2: symmetric host-tier release —
                // `gdn_host_ids_fresh` is the freshly-host-spilled batch from
                // `maybe_spill_gdn_host_then_disk` above; on a lost race it
                // was never adopted by any entry either and must be released
                // or it orphans (mirrors `demote_leaf_kv_to_host_core`'s own
                // race-loss `fire_host_release` at its single fresh `host_id`).
                let gdn_host_ids_fresh_ids: Vec<HostBlobId> =
                    gdn_host_ids_fresh.iter().map(|(_, h)| *h).collect();
                self.fire_host_release(&gdn_host_ids_fresh_ids);
                return None;
            }
        };
        // G-3 fix: release the OLD entry's host-spilled GDN snapshots (see
        // `old_gdn_host_ids`'s doc above) now that the swap is durable —
        // no-op today (always empty pre-Wave-5), matching every other
        // release call's cheap-when-empty contract.
        self.fire_host_release(&old_gdn_host_ids);
        self.fire_manifest_node(full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);

        // REVISED DESIGN principle 3 (event-gated free): the async writer may
        // still be reading these blocks' live USM. Block until it finishes
        // BEFORE the blocks are returned to the pool (here for non-inline; for
        // the inline path the same gate covers the caller's `pool.free` because
        // the gate returns only once the writer is done). No-op when offload is
        // off (no wait hook installed) or the id is no longer in flight — the
        // store's `writing_ids` gate is the source of truth, so an
        // already-landed object costs one map lookup.
        //
        // G-NEW-P FIX (2026-09-16): this used to be gated on
        // `kv_freshly_spilled`, with the rationale "a reused Backed disk object
        // was written at backup time (already durable) → no wait". That
        // rationale is FALSE. `request_backup_node` spills via the SAME
        // zero-copy path (`enqueue_spill_descriptor` → id in `writing_ids`) and
        // deliberately does NOT wait — it leaves the node `Backed` with the GPU
        // copy resident and the write still queued. So the reused id is exactly
        // the one that can still be in flight, and this is the demote that frees
        // the blocks it is reading, while the surviving `tier=OnDisk` entry keeps
        // that id as its ONLY copy of the KV → the writer streams reused block
        // contents into the entry's own restore source (crc computed over what
        // was read, so it verifies) → silently wrong KV on the next restore.
        // Wait unconditionally; `disk_id` is either freshly spilled (wait needed)
        // or the backup's possibly-in-flight id (wait needed).
        self.fire_kv_spill_wait(disk_id);
        // Return the FA (and aliased MTP) blocks to the pool. Non-inline: fire
        // block_release (returns them to the pool directly). Inline: the caller
        // holds the coord lock, so block_release would deadlock — instead hand
        // the blocks back in the EvictedEntry for the caller to free.
        let mut out = EvictedEntry {
            block_ids: Vec::new(),
            gdn_slots: Vec::new(),
            mtp_filled,
        };
        if fire_block_release {
            if let Ok(hook) = self.block_release.lock() {
                if let Some(ref cb) = *hook {
                    let set: std::collections::HashSet<BlockId> =
                        unique_blocks.iter().copied().collect();
                    cb(&set, mtp_filled);
                }
            }
        } else {
            out.block_ids = unique_blocks.clone();
        }
        // Release the GDN slots back to the pool. The gdn_release hook only
        // calls `GdnStatePool::dec_ref` and never re-enters the coordinator, so
        // it is lock-safe on BOTH the inline (coord-locked) and non-inline
        // paths (verified at lib.rs:1114 — the closure only dec_refs). The
        // returned `gdn_slots` are observability-only (already released).
        if !gdn_slots.is_empty() {
            if let Ok(hook) = self.gdn_release.lock() {
                if let Some(ref cb) = *hook {
                    cb(&gdn_slots);
                }
            }
            out.gdn_slots = gdn_slots.clone();
        }
        // Release any superseded/dropped on-disk GDN objects (§7.5). Normally
        // empty (we carry every gathered pos forward).
        self.fire_disk_release(&gdn_stale);
        if old_kv_bytes > 0 {
            self.total_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
            self.kv_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
        }
        if old_gdn_bytes > 0 {
            // Wave 5: `gdn_bytes` (the device-GDN-resident tree counter)
            // still drops by the FULL `old_gdn_bytes` — every position
            // leaves device residency regardless of destination. `total_bytes`
            // only drops by the portion that left `total_bytes`' domain
            // entirely (spilled to disk); the host-bound portion is a
            // budget-neutral tier move, now tracked on the swapped entry's
            // `gdn_host_bytes` instead (see the write-lock block above).
            self.total_bytes.fetch_sub(gdn_bytes_left_domain, Ordering::Relaxed);
            self.gdn_bytes.fetch_sub(old_gdn_bytes, Ordering::Relaxed);
        }
        if old_gdn_host_bytes_for_total > 0 {
            // Wave 5: the entry's PRE-EXISTING `gdn_host_bytes` is being
            // replaced wholesale by the fresh split above, and its
            // underlying blob(s) were just released via
            // `fire_host_release(&old_gdn_host_ids)` — so the old charge
            // must leave `total_bytes`' domain too.
            self.total_bytes
                .fetch_sub(old_gdn_host_bytes_for_total, Ordering::Relaxed);
        }
        tracing::trace!(
            event = "radix_kv_demote",
            blocks = unique_blocks.len(),
            kv_bytes_freed = old_kv_bytes,
            gdn_slots_freed = gdn_slots.len(),
            gdn_disk_ids = gdn_disk_ids.len(),
            kv_disk_id = disk_id.0,
            inline = !fire_block_release,
        );
        Some(out)
    }

    /// W1-wedge fix (2026-06-07): demote the KV dimension of an INTERNAL node
    /// to disk, keeping the node alive as a KV-on-disk router that STILL has
    /// children and (if any) GDN slots. The KV-side mirror of
    /// `strip_gdn_from_node` (which strips GDN from an internal node, keeps KV).
    ///
    /// WHY this is needed: multi-turn conversations turn a finalized leaf into
    /// an entry-bearing internal node (turn-2 extends the prefix) that still
    /// holds KV blocks. `pick_lru_path(FaBlocks)` historically only reached
    /// leaves, so once the descendant leaves are demoted to OnDisk routers (W1
    /// leaf demote), the internal node's KV was unreachable by FA pressure and
    /// the pool wedged (observed: internal_blocks=105, evictable_leaf_blocks=0).
    ///
    /// SAFETY under refcount sharing: a descendant entry that shares the prefix
    /// holds its OWN +1 on these BlockIds (`from_radix_hit` inc_refs the shared
    /// head). `block_release`/the returned `block_ids` only dec_ref, so a block
    /// still referenced by a Resident descendant survives; only blocks the
    /// internal node uniquely holds return to the pool. The node keeps its
    /// children + GDN; a future hit on this prefix restores its KV.
    ///
    /// `fire_block_release=true` returns blocks via the hook (non-inline);
    /// `false` returns them in the `EvictedEntry` (inline, under coord lock).
    /// Returns `Some(EvictedEntry)` on success, `None` if ineligible/declined.
    fn demote_internal_kv_to_disk_core(
        &self,
        full_path: &[TokenId],
        fire_block_release: bool,
    ) -> Option<EvictedEntry> {
        self.note_device_op_site("demote_internal_kv_to_disk_core");
        // Need a KV spill hook.
        {
            let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if h.is_none() {
                return None;
            }
        }
        // Walk to the node.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        // Gather KV blocks under the read lock. Eligible only if: INTERNAL
        // (has children), evictable, entry present, tier==Resident with KV
        // blocks. GDN slots are PRESERVED (this strips only the KV dimension).
        let (unique_blocks, mtp_filled, old_kv_bytes, was_backed, existing_kv_disk_id, gathered_entry) = {
            let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            // §6.2 option B: normally require `is_evictable()` (lock_ref==0). But
            // a LOCKED node whose KV is `Tier::Backed` (already on disk) may free
            // its GPU copy — the lock only marks it on the active match path, and
            // its disk copy serves any restore. This breaks the multi-turn
            // locked-chain wedge (whole history locked → pool can't free for the
            // current restore). Refcount-shared blocks survive `block_release`,
            // so a block the lock-holder actually forked stays live.
            let entry_tier = node.entry.as_ref().map(|e| e.meta.tier);
            let locked_backed = !node.is_evictable()
                && entry_tier == Some(Tier::Backed);
            if node.is_leaf() || (!node.is_evictable() && !locked_backed) {
                return None;
            }
            let entry = node.entry.as_ref()?;
            let was_backed = entry.meta.tier == Tier::Backed;
            // NOTE: NO spill-policy gate here (unlike leaf demote). This is a
            // FORCED reclaim under FA pressure, and an internal node has NO
            // delete fallback — its KV blocks are prefix-shared with children,
            // so it can't be removed like a leaf. If we declined here (e.g.
            // because the KV policy is selective{2} and this shared-prefix node
            // has hit_count<2), the eviction loop would DEAD-END on this
            // LRU-head internal node and wedge the pool even with evictable
            // leaves present (observed 503 under W4's selective KV default).
            // Spilling-to-disk always reclaims and is always safe; the policy's
            // write-amplification concern (drop vs spill) only applies where a
            // drop is actually possible — leaves and proactive backup, not here.
            if (entry.meta.tier != Tier::Resident && entry.meta.tier != Tier::Backed)
                || entry.block_refs.is_empty()
            {
                return None;
            }
            // Gather in LOGICAL block order (audit P0 — restore scatters in this
            // order; HashSet order would scramble KV). Order-preserving dedup.
            let mut seen: std::collections::HashSet<BlockId> =
                std::collections::HashSet::new();
            let unique: Vec<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .filter(|id| seen.insert(*id))
                .collect();
            if unique.is_empty() {
                return None;
            }
            (unique, entry.mtp_filled, entry.meta.kv_bytes, was_backed, entry.kv_disk_id, entry.clone())
        };

        // W2: reuse the existing KV disk object if Backed (no re-spill);
        // otherwise spill fresh.
        let (disk_id, kv_freshly_spilled) = if was_backed {
            match existing_kv_disk_id {
                Some(d) => (d, false),
                None => {
                    // F-1 fix: clone the `Arc` out and drop the lock guard
                    // BEFORE invoking (blocking NVMe I/O) — see field doc.
                    let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
                    // G-NEW-O: demote/eviction always wants the FA-full blob.
                    match h
                        .as_deref()
                        .and_then(|cb| cb(&unique_blocks, full_path, mtp_filled, false))
                    {
                        Some(d) => (d, true),
                        None => return None,
                    }
                }
            }
        } else {
            // F-1 fix: same clone-then-drop-lock rationale as above.
            let h = self.kv_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
            // G-NEW-O: demote/eviction always wants the FA-full blob.
            match h
                .as_deref()
                .and_then(|cb| cb(&unique_blocks, full_path, mtp_filled, false))
            {
                Some(d) => (d, true),
                None => return None, // hook declined → caller keeps KV resident
            }
        };

        // Swap to a KV-on-disk router: empty block_refs, tier=OnDisk,
        // kv_disk_id set, but KEEP gdn_slot_ids + gdn_disk_ids (GDN dimension
        // untouched) and the node KEEPS its children (it stays internal).
        let manifest_node_args: Option<ManifestNodeArgs> = {
            let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            // F-2/F-4 fix: re-check PIN state here, deliberately NOT full
            // `is_evictable()`. The gather stage above admits a node via the
            // `locked_backed` carve-out whenever `!is_evictable()` AND
            // `tier==Backed` — which fires for BOTH a merely-locked node (the
            // §6.2 option B intended case: `lock_ref>0` from an in-flight
            // request, tolerated because refcount-shared blocks survive
            // `block_release`) AND a PINNED-and-Backed node (the bug this
            // closes: the carve-out's condition can't tell the two apart).
            // Re-checking full `is_evictable()` here would ALSO re-impose
            // `lock_ref==0`, which defeats option B's actual purpose on every
            // call (a locked-chain node is normally still locked for the
            // whole request, not just a race window) — that would silently
            // disable the W1-wedge fix, not just close a race. Only the pin
            // bit is what changed underfoot in the race this closes, so only
            // the pin bit is re-verified.
            //
            // ASYMMETRY (intentional): `demote_leaf_kv_to_disk_core`'s
            // equivalent re-check DOES use full `is_evictable()`. That is
            // correct there and wrong here for exactly the reason above — the
            // leaf gather stage requires full `is_evictable()` up front, so
            // it has no carve-out to defeat. Do not "unify" the two.
            //
            // Also re-verify `!is_leaf()` (the gather stage above requires
            // it) and `Arc::ptr_eq` against the gather-stage entry (mirrors
            // `strip_gdn_from_node`'s write-lock re-check): entries are
            // immutable and always replaced wholesale, so identity is the
            // only check that makes the stale gather-stage snapshot
            // (`unique_blocks`, `existing_kv_disk_id`, and the KV object the
            // spill hook already wrote above) provably still describe THIS
            // entry.
            let still_ok = !node.is_leaf()
                && !node
                .entry
                .as_ref()
                .is_some_and(|e| e.meta.is_pinned_at_all())
                && node.entry.as_ref().is_some_and(|e| {
                    (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                        && !e.block_refs.is_empty()
                        && Arc::ptr_eq(e, &gathered_entry)
                });
            if !still_ok {
                None
            } else {
                let entry = node.entry.as_ref()?;
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        ref_count: AtomicU32::new(0),
                        kv_bytes: 0,
                        pinned: AtomicU32::new(entry.meta.pinned_after_rewrite()),
                        tier: Tier::OnDisk,
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: Vec::new(),
                    gdn_slot_ids: entry.gdn_slot_ids.clone(), // GDN dimension kept
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids: entry.gdn_disk_ids.clone(),
                    gdn_host_ids: entry.gdn_host_ids.clone(),
                    kv_disk_id: Some(disk_id),
                    kv_host_id: None,
                    // D15a: `disk_id` is always the FA-full blob here
                    // (G-NEW-O: demote/eviction always requests
                    // `swa_window_only=false`); carry the old window index
                    // only when it happens to be unchanged (the W2 "reuse
                    // existing Backed kv_disk_id" branch above).
                    swa_window_ids: if Some(disk_id) == entry.kv_disk_id {
                        entry.swa_window_ids.clone()
                    } else {
                        Vec::new()
                    },
                    mtp_block_refs: if entry.mtp_filled {
                        entry.mtp_block_refs.clone()
                    } else {
                        Vec::new()
                    },
                };
                // Cross-restart persistence: capture membership before the Arc move.
                let mn_args = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                node.entry = Some(Arc::new(new_entry));
                // INV-SYNC: gdn_slot_ids is UNCHANGED, so mamba_lru membership must
                // NOT change — do NOT detach here (unlike leaf demote / GDN strip).
                Some(mn_args)
            }
        };
        let (mn_token_len, mn_mtp, mn_kv, mn_gdn) = match manifest_node_args {
            Some(args) => args,
            None => {
                // Lost the race — release the KV object only if WE wrote it
                // fresh (a reused Backed disk_id still belongs to the live entry).
                if kv_freshly_spilled {
                    self.fire_disk_release(&[disk_id]);
                }
                return None;
            }
        };
        self.fire_manifest_node(full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);

        // REVISED DESIGN principle 3 (event-gated free): wait for the zero-copy
        // writer to finish reading these live blocks before freeing them —
        // UNCONDITIONALLY, including for a reused `Backed` id (G-NEW-P fix; see
        // the full rationale at the sibling call in
        // `demote_leaf_kv_to_disk_core`: a backup's zero-copy write can still be
        // in flight, and this demote's surviving OnDisk entry keeps that id as
        // its only copy of the KV).
        self.fire_kv_spill_wait(disk_id);
        // Return / release the KV blocks. dec_ref only — shared blocks held by
        // a Resident descendant survive (refcount safety).
        let mut out = EvictedEntry {
            block_ids: Vec::new(),
            gdn_slots: Vec::new(),
            mtp_filled,
        };
        if fire_block_release {
            if let Ok(hook) = self.block_release.lock() {
                if let Some(ref cb) = *hook {
                    let set: std::collections::HashSet<BlockId> =
                        unique_blocks.iter().copied().collect();
                    cb(&set, mtp_filled);
                }
            }
        } else {
            out.block_ids = unique_blocks.clone();
        }
        if old_kv_bytes > 0 {
            self.total_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
            self.kv_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
        }
        tracing::trace!(
            event = "radix_kv_demote_internal",
            blocks = unique_blocks.len(),
            kv_bytes_freed = old_kv_bytes,
            kv_disk_id = disk_id.0,
            inline = !fire_block_release,
        );
        Some(out)
    }

    /// Host-RAM tier T1 for INTERNAL nodes (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §8 Wave 3's F-3 fix explicitly
    /// deferred this — "the internal-node case remains open... building one
    /// is separate, larger work"). Sibling of
    /// [`demote_internal_kv_to_disk_core`], mirroring its exact
    /// eligibility/gather/swap structure but targeting the host tier: the
    /// KV-side W1-wedge fix, extended to `Tier::HostResident`. The node
    /// SURVIVES as a host-KV router — children AND GDN state (`gdn_slot_ids`
    /// / `gdn_disk_ids` / `gdn_host_ids` / `mamba_lru` membership) are
    /// carried through completely UNCHANGED; only this node's OWN entry's KV
    /// moves to host RAM. GDN is Wave 5 territory and orthogonal to this
    /// transition, exactly as it is for `demote_internal_kv_to_disk_core`.
    ///
    /// **Pin divergence from the disk sibling (ADR §5.3(c)), confirmed by
    /// reading rather than assumed:** `demote_internal_kv_to_disk_core` DOES
    /// end up vetoing a pinned candidate for real — not via its gather-stage
    /// `locked_backed` carve-out (that carve-out only concerns
    /// `lock_ref`/`Backed`, not pin state, and in fact lets a
    /// pinned-AND-Backed node THROUGH that stage), but via its write-lock
    /// re-check immediately before the swap (`!node.entry.as_ref()
    /// .is_some_and(|e| e.meta.is_gpu_pinned())`, a few dozen lines above
    /// this one), which declines the swap and releases any freshly-spilled
    /// disk object. **This core deliberately does NOT reproduce that pin
    /// check, at either stage** — a genuine divergence from the disk
    /// sibling, mirroring `demote_leaf_kv_to_host_core`'s already-established
    /// T1 divergence (`RadixNode::is_evictable`'s doc, `radix.rs:516-532`):
    /// a pin means "keep this somewhere in the fast hierarchy," and host RAM
    /// satisfies that just as much as device residency does, so
    /// `PIN_GPU_RESIDENT` must not veto a T1 host-demote of an internal node
    /// any more than it vetoes a leaf's. T3 (`HostResident -> OnDisk`) and
    /// every delete path are UNCHANGED by this function and still veto pin.
    ///
    /// `fire_block_release=true` returns blocks via the hook (non-inline);
    /// `false` returns them in the `EvictedEntry` (inline, under coord lock).
    /// Returns `Some(EvictedEntry)` on success, `None` if ineligible / no
    /// host hook / the L4 store declines (budget) — every `None` caller MUST
    /// fall through to the disk-demote path (ADR §7.1's "direct edge"), same
    /// contract as `demote_leaf_kv_to_host_core`.
    fn demote_internal_kv_to_host_core(
        &self,
        full_path: &[TokenId],
        fire_block_release: bool,
    ) -> Option<EvictedEntry> {
        self.note_device_op_site("demote_internal_kv_to_host_core");
        // Need a KV host-spill hook.
        {
            let h = self.kv_host_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if h.is_none() {
                return None;
            }
        }
        // Walk to the node — identical resolution to
        // `demote_internal_kv_to_disk_core`.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        // Gather KV blocks under the read lock. Eligible only if: INTERNAL
        // (has children), entry present, tier==Resident/Backed with KV
        // blocks, ref_count==0, and (lock_ref==0 OR the `locked_backed`
        // carve-out — same W1-wedge concession as the disk sibling, §6.2
        // option B, unrelated to pin). Pin state is INTENTIONALLY never
        // consulted here (§5.3(c), see the doc comment above). GDN is
        // PRESERVED (this strips only the KV dimension).
        let (unique_blocks, mtp_filled, old_kv_bytes, gathered_entry) = {
            let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry_tier = node.entry.as_ref().map(|e| e.meta.tier);
            let lock_ok = node.lock_ref.load(Ordering::Relaxed) == 0;
            let ref_ok = node
                .entry
                .as_ref()
                .is_none_or(|e| e.meta.ref_count.load(Ordering::Relaxed) == 0);
            let locked_backed = !lock_ok && entry_tier == Some(Tier::Backed);
            if node.is_leaf() || !ref_ok || (!lock_ok && !locked_backed) {
                return None;
            }
            let entry = node.entry.as_ref()?;
            // Hard device-only pin: unlike `PIN_GPU_RESIDENT`, this flavor
            // must decline T1 so the entry never leaves `Tier::Resident`
            // (docs/architecture/adr-pin-device-only.md §3).
            if entry.meta.is_device_only_pinned() {
                return None;
            }
            // WP4b (RT-59): decline for a live GDN-pinned pair.
            if self.entry_holds_gdn_pin(full_path, entry) {
                return None;
            }
            if (entry.meta.tier != Tier::Resident && entry.meta.tier != Tier::Backed)
                || entry.block_refs.is_empty()
            {
                return None;
            }
            if self.kv_host_demote_swa_pool.load(Ordering::Relaxed) {
                return None;
            }
            // Gather in LOGICAL block order (mirrors the disk sibling's
            // audit P0 fix) — restore scatters in this order.
            let mut seen: std::collections::HashSet<BlockId> =
                std::collections::HashSet::new();
            let unique: Vec<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .filter(|id| seen.insert(*id))
                .collect();
            if unique.is_empty() {
                return None;
            }
            (unique, entry.mtp_filled, entry.meta.kv_bytes, entry.clone())
        };

        // Unlike the disk sibling's Backed/`kv_disk_id` reuse short-circuit
        // (which can skip a fresh disk write), this core always spills
        // fresh to host: its whole job is to PRODUCE a fresh `kv_host_id`,
        // there is no "already host-resident" case to reuse (a Resident or
        // Backed entry never already has one — INV-H1).
        //
        // F-1 style: clone the Arc out and drop the lock guard BEFORE
        // invoking — the host copy can be a multi-GB pinned d2h (§6.4/R2).
        let cb = self.kv_host_spill.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        // G-NEW-O: demote/eviction always wants the FA-full blob (mirrors
        // the disk internal core, which never requests a window-only spill).
        let host_id = cb
            .as_deref()
            .and_then(|f| f(&unique_blocks, full_path, mtp_filled, /* swa_window_only */ false))?;
        // G-2 fix (mirrors `demote_leaf_kv_to_host_core`): record which kind
        // this freshly-spilled `host_id` names. An internal-node host-demote
        // always requests the FA-full blob (swa_window_only=false above), so
        // it is always `KvObject` — never `KvSwaWindow`.
        self.host_kv_blob_kind
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(host_id.0, HostKvBlobKind::KvObject);

        // Swap to a host-KV router: empty block_refs, tier=HostResident,
        // kv_host_id set, but KEEP gdn_slot_ids + gdn_disk_ids + gdn_host_ids
        // (GDN dimension untouched) and the node KEEPS its children (it
        // stays internal). F-2/F-4 style re-check under the WRITE lock,
        // immediately before the swap — re-verify `!is_leaf()`,
        // `ref_count==0`, tier, and entry-identity. Deliberately NO SOFT-pin
        // re-check (§5.3(c) divergence documented above) — this is the ONE
        // structural difference from `demote_internal_kv_to_disk_core`'s
        // equivalent re-check. A hard `PIN_DEVICE_ONLY` pin landing in the
        // TOCTOU window since the gather-stage decline check IS re-checked
        // here — same NARROWS-not-CLOSES caveat as the leaf core's
        // identical re-check (docs/architecture/adr-pin-device-only.md §3,
        // G-3): `pin_with_ttl_mode` stores `meta.pinned` without taking
        // this node's write lock, so a store racing the swap below can
        // still land on the soon-to-be-orphaned old `Arc` and be lost.
        let ok = {
            let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            let still_ok = !node.is_leaf()
                && node.entry.as_ref().is_some_and(|e| {
                    e.meta.ref_count.load(Ordering::Relaxed) == 0
                        && !e.meta.is_device_only_pinned()
                        && !self.entry_holds_gdn_pin(full_path, e)
                        && (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                        && !e.block_refs.is_empty()
                        && Arc::ptr_eq(e, &gathered_entry)
                });
            if still_ok {
                let entry = node.entry.as_ref()?;
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        // R4: ref_count MUST reset — opposite discipline from
                        // `pinned` below (see the leaf host core's identical
                        // comment and the disk core's documented incident,
                        // `radix.rs:4735-4746`).
                        ref_count: AtomicU32::new(0),
                        kv_bytes: 0,
                        // Device KV bytes move to the host tier's KV-only
                        // counter; `gdn_bytes`/`gdn_host_bytes` are untouched
                        // (KV-only transition) via `..PrefixMeta::copy_of`.
                        kv_host_bytes: old_kv_bytes,
                        tier: Tier::HostResident,
                        // `pinned` carried through verbatim via
                        // `..PrefixMeta::copy_of` below — R4's other half.
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: Vec::new(),
                    // GDN dimension kept, exactly like the disk sibling —
                    // this is a KV-only transition; no chain-membership
                    // change (INV-SYNC still holds, gdn_slot_ids unchanged).
                    gdn_slot_ids: entry.gdn_slot_ids.clone(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids: entry.gdn_disk_ids.clone(),
                    gdn_host_ids: entry.gdn_host_ids.clone(),
                    // INV-H2: keep `kv_disk_id` — a `Backed` entry's durable
                    // disk copy survives the host demote, making a later T3
                    // a free metadata flip rather than a fresh write.
                    kv_disk_id: entry.kv_disk_id,
                    kv_host_id: Some(host_id),
                    // Unrelated to `kv_host_id` (INV-SW-1: `kv_disk_id`'s own
                    // locator) — carry forward unchanged since `kv_disk_id`
                    // itself is unchanged. Internal-node host-demote never
                    // produces a window blob (swa_window_only=false above),
                    // so this can never need to be cleared/rewritten here.
                    swa_window_ids: entry.swa_window_ids.clone(),
                    mtp_block_refs: if entry.mtp_filled {
                        entry.mtp_block_refs.clone()
                    } else {
                        Vec::new()
                    },
                };
                node.entry = Some(Arc::new(new_entry));
                // INV-SYNC: gdn_slot_ids is UNCHANGED, so mamba_lru
                // membership must NOT change — do NOT detach here (mirrors
                // the disk sibling verbatim).
                true
            } else {
                false
            }
        };
        if !ok {
            // Lost the race — release the just-written host blob (mirrors
            // the leaf host core's identical cleanup).
            self.fire_host_release(&[host_id]);
            return None;
        }

        let mut out = EvictedEntry {
            block_ids: Vec::new(),
            gdn_slots: Vec::new(),
            mtp_filled,
        };
        if fire_block_release {
            if let Ok(hook) = self.block_release.lock() {
                if let Some(ref cb) = *hook {
                    let set: std::collections::HashSet<BlockId> =
                        unique_blocks.iter().copied().collect();
                    cb(&set, mtp_filled);
                }
            }
        } else {
            out.block_ids = unique_blocks.clone();
        }
        if old_kv_bytes > 0 {
            // Wave-3-audit Gap 2 style: do NOT decrement `total_bytes` —
            // this is a tier MOVE (device KV -> `kv_host_bytes` on the SAME
            // entry), budget-neutral at the tree level (mirrors
            // `demote_leaf_kv_to_host_core`'s identical comment). Only the
            // device-KV-specific `kv_bytes` counter drops.
            self.kv_bytes.fetch_sub(old_kv_bytes, Ordering::Relaxed);
        }
        tracing::trace!(
            event = "radix_kv_host_demote_internal",
            blocks = unique_blocks.len(),
            kv_bytes_freed = old_kv_bytes,
            host_blob_id = host_id.0,
            inline = !fire_block_release,
        );
        Some(out)
    }

    /// W2/W3 — proactively BACK UP a node's KV (and any resident GDN
    /// snapshots) to disk WITHOUT freeing the GPU copies. The node stays
    /// fully resident (`block_refs` + `gdn_slot_ids` intact) but gains a disk
    /// copy (`kv_disk_id` + `gdn_disk_ids`) and transitions `Resident →
    /// Backed`. A later eviction of a `Backed` node is then a cheap GPU-free
    /// (no re-spill — the disk copy already exists), moving the spill cost OFF
    /// the prefill-busy eviction path and onto this hit-time call (which the
    /// engine fires asynchronously, off the latency-critical path).
    ///
    /// This is the SGLang `write_backup` equivalent (`hi_mamba:200/362`),
    /// UMA-simplified: GPU→host→disk via the same spill hooks demote uses, but
    /// the GPU copy is retained instead of dropped.
    ///
    /// WORKS FOR BOTH leaf AND internal nodes (W3): a LAIATH `PrefixEntry`
    /// stores the FULL self-contained prefix KV `[0, token_len)` + full GDN
    /// state — it is NOT delta-encoded against its parent. So backing up an
    /// internal node needs no "parent backed first" (contiguous-prefix) guard:
    /// the object is independently restorable. (SGLang needs that guard only
    /// because its node values are deltas; see W3 notes in OFFLOAD-REDESIGN.)
    ///
    /// Eligibility: entry present, `tier == Resident` (not already Backed/
    /// OnDisk), and has KV blocks OR resident GDN slots to back up. Gated by
    /// the per-pool spill policy (W4): KV via `SpillPool::Kv`, GDN via
    /// `maybe_spill_gdn`'s `SpillPool::Gdn`. Returns `true` iff the node
    /// transitioned to `Backed`.
    ///
    /// Lock-safe on the hit path: the spill hooks (`kv_spill` / `gdn_spill`)
    /// only enqueue an async write — they do NOT re-enter the coordinator. No
    /// blocks/slots are released, so neither `block_release` nor `gdn_release`
    /// fires. Safe to call whether or not the caller holds the coord lock.
    pub fn request_backup(&self, full_path: &[TokenId]) -> bool {
        self.request_backup_impl(full_path, false, false)
    }

    /// `always`-trigger variant of [`request_backup`]: back the node up
    /// REGARDLESS of the per-pool `SpillPolicy` hit-count gate (treat both KV
    /// and GDN as `WriteThrough` for THIS call only). Everything else is
    /// identical to `request_backup` — same node walk, same eligibility
    /// (Resident|Backed), same already-on-disk reuse, same TOCTOU re-check,
    /// same idempotent no-op when nothing fresh is written.
    ///
    /// Used by the engine's `LAIATH_BACKUP_TRIGGER=always` queue-drain path so
    /// a cold, never-hit node (hit_count=0) still reaches disk in the next
    /// request's decode slack. In the default `on_hit` mode this is never
    /// called and behavior is byte-identical to before.
    pub fn request_backup_forced(&self, full_path: &[TokenId]) -> bool {
        self.request_backup_impl(full_path, true, false)
    }

    /// P7 (Gemma4 in-flight SWA spill): `forced` backup that produces a
    /// SWA-WINDOW-ONLY disk object. Passes `swa_window_only = true` to the
    /// installed KV spill hook for THIS call only, so it gathers ONLY the
    /// SWA-class layers' window pages (`DiskKind::KvSwaWindow`) — FA is real-id /
    /// radix-prefix-shared and never overwritten by the modulo ring, so it is NOT
    /// re-spilled per boundary (SPILL SCOPE DECISION; per-boundary FA-full would
    /// be O(ctx²)).
    ///
    /// Concurrency (G-NEW-O, FIXED 2026-09-16): the SWA-window-only selector is
    /// now a PER-INVOCATION argument threaded down to the `KvSpillCallback`
    /// (`swa_window_only = true` only on this path), NOT a process-global
    /// `AtomicBool` set around the call. Previously any other thread whose KV
    /// spill hook fired inside this call's window — the
    /// `standalone_backup_async` detached thread
    /// (`laiath-engine/src/state.rs` ~9621-9640), the Wave-C
    /// `cache_session_verbs::ensure_demote_worker` demote-queue thread, or an
    /// inline eviction demote — read the flag as `true` and produced a
    /// `DiskKind::KvSwaWindow` object where FA-full was intended (a wasted
    /// spill + a restore miss via the `want_kind` check). With the kind carried
    /// on the call there is no shared state to observe. The terminal finalize
    /// still uses plain `request_backup_forced` (`swa_window_only = false`),
    /// keeping the FA-full path for full-ctx recovery.
    pub fn request_backup_swa_window_forced(&self, full_path: &[TokenId]) -> bool {
        self.request_backup_impl(full_path, true, true)
    }

    /// Shared walk + dispatch for [`request_backup`] / [`request_backup_forced`].
    /// `force` only flips the SpillPolicy hit gate inside `request_backup_node`;
    /// `swa_window_only` (G-NEW-O) is forwarded verbatim to the KV spill hook to
    /// select the `DiskKind` for THIS invocation. Nothing else differs.
    fn request_backup_impl(
        &self,
        full_path: &[TokenId],
        force: bool,
        swa_window_only: bool,
    ) -> bool {
        // Need a KV spill hook (the KV object is the primary backup target).
        {
            let h = self.kv_spill.lock().unwrap();
            if h.is_none() {
                return false;
            }
        }
        // Issue 507: the backup copies KV/GDN from the GPU; off the
        // device-op thread it is queued and reports false (nothing backed yet).
        if self.must_defer_device_op() {
            let queued = self.push_deferred_device_op(DeferredDeviceOp::Backup(
                full_path.to_vec(),
                force,
                swa_window_only,
            ));
            tracing::debug!(event = "radix_backup_deferred", path_len = full_path.len(), queued);
            return false;
        }
        // Walk to the node.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                node.children.get(&first).cloned()
            };
            let Some(child) = child else { return false };
            let edge_len = { child.read().unwrap().tokens.len() };
            if edge_len > remaining.len() {
                return false;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        self.request_backup_node(&current, full_path, force, swa_window_only)
    }

    /// Shared backup core: spill the node's KV (+ resident GDN) to disk and
    /// transition `Resident → Backed`, keeping the GPU copies. `full_path` is
    /// the content-addressed key the spill hooks use.
    fn request_backup_node(
        &self,
        current: &Arc<RwLock<RadixNode>>,
        full_path: &[TokenId],
        force: bool,
        swa_window_only: bool,
    ) -> bool {
        self.note_device_op_site("request_backup_node");
        let current = current.clone();
        // Gather KV blocks + resident GDN slots under the read lock. Eligible
        // only if Resident with something to back up. KV order is LOGICAL
        // (audit P0 — restore scatters in this order).
        let (unique_blocks, gdn_slots, gdn_positions, gdn_on_disk, hit_count, kv_already_on_disk, mtp_filled, gathered_entry) = {
            let node = current.read().unwrap();
            let entry = match node.entry.as_ref() {
                Some(e) => e,
                None => return false,
            };
            // Eligible iff the node still has GPU copies (Resident OR Backed)
            // AND something is NOT yet on disk. A node can be `Backed` with only
            // its GDN on disk (hit=1: GDN WriteThrough spilled, KV selective{2}
            // declined) — on a later hit (hit>=2) KV now qualifies, so we must
            // RE-ENTER to back up KV. Gating on `tier == Resident` alone
            // permanently blocked KV backup for every GDN-bearing node (the
            // hybrid model's every node), making W2-KV dead in production.
            // OnDisk has no GPU copy to back up → excluded.
            if entry.meta.tier != Tier::Resident && entry.meta.tier != Tier::Backed {
                return false; // OnDisk/Restoring — no GPU copy to back up
            }
            // Already fully on disk (KV + every GDN pos)? Nothing left to do.
            let kv_needs_backup = !entry.block_refs.is_empty()
                && entry.block_refs.iter().any(|l| !l.is_empty())
                && entry.kv_disk_id.is_none();
            let gdn_on_disk_pos: std::collections::HashSet<usize> =
                entry.gdn_disk_ids.iter().map(|(p, _)| *p).collect();
            let gdn_needs_backup = entry
                .gdn_slot_ids
                .iter()
                .any(|(p, _)| !gdn_on_disk_pos.contains(p));
            if !kv_needs_backup && !gdn_needs_backup {
                return false; // fully backed up already — idempotent no-op
            }
            let mut seen: std::collections::HashSet<BlockId> =
                std::collections::HashSet::new();
            let unique: Vec<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .filter(|id| seen.insert(*id))
                .collect();
            // Dedup GDN slots paired with positions (one slot may span
            // positions; spill hook keys on id).
            let mut seen_slot: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut slots: Vec<GdnSlotId> = Vec::new();
            let mut positions: Vec<usize> = Vec::new();
            for (p, s) in entry.gdn_slot_ids.iter() {
                if seen_slot.insert(s.0) {
                    slots.push(*s);
                    positions.push(*p);
                }
            }
            if unique.is_empty() && slots.is_empty() {
                return false; // nothing resident to back up
            }
            let on_disk: std::collections::HashMap<usize, DiskId> =
                entry.gdn_disk_ids.iter().map(|(p, d)| (*p, *d)).collect();
            (
                unique,
                slots,
                positions,
                on_disk,
                node.hit_count.load(Ordering::Relaxed),
                entry.kv_disk_id.is_some(),
                entry.mtp_filled,
                entry.clone(),
            )
        };

        // KV spill (gated by KV policy). Skip if no KV blocks (GDN-only node),
        // if KV is ALREADY on disk (re-entry to back up GDN only — must not
        // re-spill the same content-addressed object), or if policy declines.
        // (KV policy declining the spill still allows the GDN backup below.)
        let kv_disk_id = if unique_blocks.is_empty()
            || kv_already_on_disk
            || (!force && !self.should_spill_on_evict(SpillPool::Kv, hit_count))
        {
            None
        } else {
            // F-1 fix: clone the `Arc` out and drop the lock guard BEFORE
            // invoking (blocking NVMe I/O) — see field doc.
            let h = self.kv_spill.lock().unwrap().clone();
            h.as_deref()
                .and_then(|cb| cb(&unique_blocks, full_path, mtp_filled, swa_window_only))
        };

        // GDN spill (gated inside maybe_spill_gdn by GDN policy); reuse
        // already-on-disk ids for positions already spilled (dual-state).
        //
        // §6.2 CRITICAL: seed the result with the entry's EXISTING on-disk
        // ladder (`gdn_on_disk` = entry.gdn_disk_ids), NOT just the positions
        // re-derived from `gdn_slot_ids` (resident). Under keep=0 / disk-ladder
        // the entry's GDN lives ENTIRELY on disk (gdn_slot_ids empty), so a
        // backup that rebuilt gdn_disk_ids only from resident positions produced
        // an EMPTY ladder and CLOBBERED the entry's disk ladder → next-turn
        // match on this node saw n_disk_snaps=0 → sel_pos=-1 → cold prefill →
        // KV pool exhaustion (NodeBB turn 10/12 crash). Preserve every existing
        // disk position; add any resident positions not yet on disk.
        let (gdn_disk_ids, gdn_freshly): (Vec<(usize, DiskId)>, Vec<DiskId>) = {
            let mut to_spill_slots: Vec<GdnSlotId> = Vec::new();
            let mut to_spill_pos: Vec<usize> = Vec::new();
            // Start from ALL existing on-disk positions (the persistent ladder).
            let kept: Vec<(usize, DiskId)> =
                gdn_on_disk.iter().map(|(p, d)| (*p, *d)).collect();
            for (i, p) in gdn_positions.iter().enumerate() {
                if gdn_on_disk.contains_key(p) {
                    // already on disk (seeded above) — don't re-spill.
                } else {
                    to_spill_slots.push(gdn_slots[i]);
                    to_spill_pos.push(*p);
                }
            }
            let fresh = self.maybe_spill_gdn(&to_spill_slots, full_path, &to_spill_pos, hit_count, force);
            let mut combined = kept;
            combined.extend(fresh.iter().copied());
            combined.sort_by_key(|(p, _)| *p);
            let freshly: Vec<DiskId> = fresh.iter().map(|(_, d)| *d).collect();
            (combined, freshly)
        };

        // Nothing NEWLY written to disk this round → no-op (return false WITHOUT
        // rebuilding the entry). `kv_disk_id` is the fresh-this-round KV object
        // (None if KV policy declined, KV already on disk, or no KV blocks);
        // `gdn_freshly` is the GDN positions spilled fresh THIS round (excludes
        // reused already-on-disk positions). If both are empty nothing changed:
        // e.g. a Resident node whose GDN is already fully on disk and whose KV
        // policy keeps declining (hit < threshold, fork-only reuse) — re-entering
        // each hit would otherwise rebuild an IDENTICAL entry and falsely report
        // a Resident->Backed transition. Gating on the COMBINED `gdn_disk_ids`
        // (kept + fresh) was the bug: `kept` is non-empty on such a re-entry, so
        // the old check never fired. (Idempotent + log-honest; audit 2026-06-07.)
        if kv_disk_id.is_none() && gdn_freshly.is_empty() {
            return false;
        }

        // Swap to a Backed entry: KEEP block_refs + gdn_slot_ids (GPU copies
        // stay), set kv_disk_id + gdn_disk_ids (disk copies), tier=Backed.
        // INV-SYNC: gdn_slot_ids is UNCHANGED → mamba_lru membership must NOT
        // change (do not detach). Re-check Resident under the write lock to
        // close the TOCTOU window against a concurrent demote/evict.
        let manifest_node_args: Option<ManifestNodeArgs> = {
            let mut node = current.write().unwrap();
            // Accept Resident OR Backed (re-entry to back up KV on a later hit;
            // see eligibility gate). OnDisk has no GPU copy → bail. Also
            // re-verify `Arc::ptr_eq` against the gather-stage entry (mirrors
            // `strip_gdn_from_node`'s write-lock re-check): entries are
            // immutable and always replaced wholesale, so identity is the
            // only check that makes the stale gather-stage snapshot
            // (`unique_blocks`, `gdn_on_disk`, `kv_already_on_disk`, and the
            // disk objects the spill hooks already wrote above) provably
            // still describe THIS entry. Without it, a stale snapshot's
            // `gdn_disk_ids`/`kv_disk_id` ladder would be installed wholesale
            // onto whatever entry is actually live at swap time, silently
            // dropping any referents the live entry gained in the meantime.
            let still_gpu_resident = node.entry.as_ref().is_some_and(|e| {
                (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                    && Arc::ptr_eq(e, &gathered_entry)
            });
            if !still_gpu_resident {
                None
            } else {
                let entry = node.entry.as_ref().unwrap();
                // HONEST TIER (fix): `Backed` means "GPU + disk both hold the KV"
                // so an eviction is a cheap GPU-free with NO re-spill. That is only
                // true when KV is ACTUALLY on disk — either backed this round
                // (`kv_disk_id.is_some()`) or already on disk from a prior round
                // (`entry.kv_disk_id.is_some()`). If only GDN got backed up (KV
                // policy declined), the node STAYS `Resident`: it is GPU-resident
                // with dual-state GDN (the same shape `restore_gdn_snapshot_from_disk`
                // produces), and its eventual eviction correctly pays the KV spill
                // then. Mislabeling it `Backed` (the old bug) both lied about the
                // eviction cost AND — via the `tier != Resident` gate — permanently
                // blocked KV backup on the next hit.
                let final_kv_disk_id = kv_disk_id.or(entry.kv_disk_id);
                let new_tier = if final_kv_disk_id.is_some() {
                    Tier::Backed
                } else {
                    Tier::Resident
                };
                // D15a (INV-SW-1): a fresh swa-window-only spill this round
                // publishes exactly one (full_path.len(), window) pair; if
                // kv_disk_id is unchanged from the old entry (either no fresh
                // KV spill happened, or the fresh spill was declined/absent),
                // carry the old entry's window index forward; any other
                // change to kv_disk_id (e.g. a fresh non-window FA-full spill)
                // drops the index — kv_disk_id alone can't distinguish
                // window-vs-FA-full, so the index must be cleared whenever we
                // can't prove it still points at a window.
                let swa_window_ids = if swa_window_only && kv_disk_id.is_some() {
                    vec![(full_path.len(), SwaWindowId(final_kv_disk_id.unwrap().0))]
                } else if final_kv_disk_id == entry.kv_disk_id {
                    entry.swa_window_ids.clone()
                } else {
                    Vec::new()
                };
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        tier: new_tier,
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: entry.block_refs.clone(),     // GPU copy kept
                    gdn_slot_ids: entry.gdn_slot_ids.clone(), // GPU copy kept
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    gdn_disk_ids,
                    gdn_host_ids: entry.gdn_host_ids.clone(),
                    kv_disk_id: final_kv_disk_id,
                    kv_host_id: None,
                    swa_window_ids,
                    mtp_block_refs: entry.mtp_block_refs.clone(),
                };
                // Cross-restart persistence: a Backed/Resident-with-disk-ladder entry
                // is restorable from disk on a fresh process. Record its membership.
                let mn_args = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                node.entry = Some(Arc::new(new_entry));
                // INV-SYNC: gdn_slot_ids unchanged → no mamba_lru change.
                Some(mn_args)
            }
        };
        let (mn_token_len, mn_mtp, mn_kv, mn_gdn) = match manifest_node_args {
            Some(args) => args,
            None => {
                // Lost the race — release the objects we just wrote so they
                // don't orphan (the live entry didn't adopt them).
                if let Some(d) = kv_disk_id {
                    self.fire_disk_release(&[d]);
                }
                self.fire_disk_release(&gdn_freshly);
                return false;
            }
        };
        self.fire_manifest_node(full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);
        tracing::trace!(
            event = "radix_backup",
            blocks = unique_blocks.len(),
            gdn_slots = gdn_slots.len(),
            kv_backed = kv_disk_id.is_some(),
        );
        true
    }

    /// NVMe offload GDN restore bookkeeping (pool-redesign §7.2). After the L4
    /// restore allocates a fresh GDN slot (refcount 1) from the disk object,
    /// record `(snap_pos, slot)` into the matched node's `entry.gdn_slot_ids`
    /// so the **tree owns that refcount** — exactly like a resident snapshot.
    /// Without this the restored slot is forked-from by `from_radix_hit` but
    /// owned by nobody → a permanent pool-slot leak (16-slot pool exhausts).
    ///
    /// Keeps `gdn_disk_ids` intact (dual-state: resident + on-disk), so a later
    /// eviction releases BOTH the slot (gdn_release) and the disk object
    /// (disk_release), and an intervening hit finds the slot resident (no
    /// re-restore). Re-links the node into `mamba_lru` (INV-SYNC: an entry with
    /// non-empty `gdn_slot_ids` must be a chain member). `full_path` is the
    /// matched node's full token path; `node_path` (== full_path) is the chain
    /// key. Returns true iff recorded (node found, was missing this snap_pos).
    /// Look up the resident GDN slot recorded at `snap_pos` on the entry at
    /// `full_path`, if any. Used to recover from a restore-from-disk RACE: when
    /// N concurrent sessions all match the same disk-only GDN snapshot, exactly
    /// one wins `record_restored_gdn_slot` and the losers' `restore_*` returns
    /// None — the losers call this to FORK the winner's now-resident slot
    /// instead of decoding on a zeroed GDN state (the s1==s2 identical-output
    /// bug) or paying a full cold GDN replay.
    pub fn resident_gdn_slot_at(&self, full_path: &[TokenId], snap_pos: usize) -> Option<GdnSlotId> {
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = node.entry.as_ref()?;
        entry.gdn_slot_ids.iter().find(|(p, _)| *p == snap_pos).map(|(_, s)| *s)
    }

    /// Look up the KV `DiskId` recorded on the entry at the EXACT node
    /// `full_path`, if any. Sibling of [`resident_gdn_slot_at`] for the P7
    /// Gemma4 SWA-window objects, which are published PER CHUNK BOUNDARY: the
    /// window for boundary `B` is spilled onto the node whose path is the first
    /// `B` tokens, so a reuse at `snap_pos = B` must resolve its window object
    /// from THAT node — not from the (usually deeper) matched entry, whose own
    /// `kv_disk_id` is a different boundary's window of the SAME byte size.
    /// Returns `None` when the path does not land exactly on a node, the node
    /// has no entry, or the entry has no KV disk object.
    pub fn kv_disk_id_at(&self, full_path: &[TokenId]) -> Option<DiskId> {
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        node.entry.as_ref()?.kv_disk_id
    }

    /// Look up the KV `HostBlobId` recorded on the entry at the EXACT node
    /// `full_path`, if any (ADR `docs/architecture/adr-host-kv-tier.md`
    /// §6.5(4)). Sibling of [`kv_disk_id_at`] for the same reason: the host
    /// tier's SWA-window boundary keying needs a per-node lookup, NOT the
    /// matched (usually deeper) entry's own `kv_host_id` — same-size
    /// same-kind window blobs at different boundaries are otherwise
    /// indistinguishable (the documented wrong-boundary corruption class).
    /// Returns `None` when the path does not land exactly on a node, the node
    /// has no entry, or the entry has no host KV object.
    pub fn kv_host_id_at(&self, full_path: &[TokenId]) -> Option<HostBlobId> {
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        node.entry.as_ref()?.kv_host_id
    }

    /// Look up the `SwaWindowId` recorded on the entry at the EXACT node
    /// `full_path`, if any (D15a). Same node-walk as [`kv_disk_id_at`], but
    /// resolves through the position-keyed `swa_window_ids` index instead of
    /// the single `kv_disk_id` slot. Returns `None` in exactly three cases:
    /// the path does not land exactly on a node, the node has no entry, or
    /// the entry has no window recorded at that exact position.
    pub fn swa_window_id_at(&self, full_path: &[TokenId]) -> Option<SwaWindowId> {
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        node.entry
            .as_ref()?
            .swa_window_ids
            .iter()
            .find(|(p, _)| *p == full_path.len())
            .map(|(_, w)| *w)
    }

    /// Collect every `(pos, SwaWindowId)` pair recorded on ANY node along the
    /// root-to-`full_path` descent (D15a), not just the deepest node reached.
    /// Sorted ascending by `pos`; deduped by `pos` keeping the DEEPEST
    /// occurrence on a collision (a deep node's persisted length can be capped
    /// independently of a shallower node's, so a position collision is
    /// theoretically constructible even though rare in practice). Returns raw
    /// candidates only — this does NOT apply reuse-eligibility filtering
    /// (`derive_fa_snap_pos` / `pick_replay_snap_pos` /
    /// `gemma4_swa_reuse_eligible` stay in `laiath-engine`, out of
    /// `laiath-cache`, per the D9 layering gate); the caller filters.
    pub fn swa_window_boundaries(&self, full_path: &[TokenId]) -> Vec<(usize, SwaWindowId)> {
        let mut out: Vec<(usize, SwaWindowId)> = Vec::new();
        let mut current = self.root.clone();
        let mut remaining = full_path;
        loop {
            {
                let node = current.read().unwrap();
                if let Some(entry) = node.entry.as_ref() {
                    for (p, w) in entry.swa_window_ids.iter() {
                        out.push((*p, *w));
                    }
                }
            }
            if remaining.is_empty() {
                break;
            }
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                node.children.get(&first).cloned()
            };
            let child = match child {
                Some(c) => c,
                None => break,
            };
            let edge_len = { child.read().unwrap().tokens.len() };
            if edge_len > remaining.len() {
                break;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        // Deepest-occurrence-wins dedup by pos, then sort ascending. Since we
        // walk root-to-leaf, later pushes are deeper; a stable sort by `pos`
        // followed by keeping the LAST entry per key achieves "deepest wins".
        out.sort_by_key(|(p, _)| *p);
        let mut deduped: Vec<(usize, SwaWindowId)> = Vec::new();
        for pair in out {
            if let Some(last) = deduped.last_mut() {
                if last.0 == pair.0 {
                    *last = pair;
                    continue;
                }
            }
            deduped.push(pair);
        }
        deduped
    }

    pub fn record_restored_gdn_slot(
        &self,
        full_path: &[TokenId],
        snap_pos: usize,
        slot: GdnSlotId,
    ) -> bool {
        let trace = laiath_diag::diag_env!("LAIATH_GDN_TRACE").ok().as_deref() == Some("1");
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                node.children.get(&first).cloned()
            };
            let child = match child {
                Some(c) => c,
                None => {
                    if trace {
                        eprintln!(
                            "[laiath/gdn] record_restored_gdn_slot_fail reason=no_child \
                             snap_pos={snap_pos} full_path_len={} remaining_len={}",
                            full_path.len(), remaining.len(),
                        );
                    }
                    return false;
                }
            };
            let edge_len = { child.read().unwrap().tokens.len() };
            if edge_len > remaining.len() {
                if trace {
                    eprintln!(
                        "[laiath/gdn] record_restored_gdn_slot_fail reason=edge_overrun \
                         snap_pos={snap_pos} edge_len={edge_len} remaining_len={}",
                        remaining.len(),
                    );
                }
                return false;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        let mut node = current.write().unwrap();
        let entry = match node.entry.as_ref() {
            Some(e) => e,
            None => {
                if trace {
                    eprintln!(
                        "[laiath/gdn] record_restored_gdn_slot_fail reason=no_entry snap_pos={snap_pos}",
                    );
                }
                return false;
            }
        };
        // Already resident at this pos? Then the caller raced / double-restored;
        // signal false so the caller releases its just-allocated slot.
        if entry.gdn_slot_ids.iter().any(|(p, _)| *p == snap_pos) {
            if trace {
                eprintln!(
                    "[laiath/gdn] record_restored_gdn_slot_fail reason=already_resident \
                     snap_pos={snap_pos} entry_gdn_slot_ids={:?}",
                    entry.gdn_slot_ids,
                );
            }
            return false;
        }
        let mut new_slots = entry.gdn_slot_ids.clone();
        new_slots.push((snap_pos, slot));
        // Wave-5-audit-round-4 Fix 4 (INV-G1 per-position exclusivity): a
        // host-sourced restore is landing `snap_pos` back into `gdn_slot_ids`
        // (device-resident) — if that SAME position also still names a host
        // blob in `gdn_host_ids` (from the host-restore producer that fed
        // this call), drop it from `gdn_host_ids` here so the position isn't
        // simultaneously resident AND host-resident, and release the now-
        // redundant host blob (its bytes are back on-device; the L3 copy is
        // no longer needed). Restores literal exclusivity rather than adding
        // an `already_on_host` carve-out (option (a) over (b) — see this
        // fn's audit fix note).
        let mut new_gdn_host_ids = entry.gdn_host_ids.clone();
        let redundant_host_ids: Vec<HostBlobId> = new_gdn_host_ids
            .iter()
            .filter(|(p, _)| *p == snap_pos)
            .map(|(_, h)| *h)
            .collect();
        // Post-split (field-split refactor, ADR §3.2): now that GDN host
        // bytes are tracked separately from KV's, this redundant-release
        // path can ALSO correctly decrement `gdn_host_bytes` for the
        // released blob's share — closing a gap the prior fix round
        // (Wave-5-audit-round-4 Fix 4) explicitly left open because a
        // shared `host_bytes` scalar couldn't attribute the byte count
        // safely. GDN snapshots are fixed-size (ADR §3.4), so the
        // per-position share is exact.
        let gdn_host_bytes_released = if entry.gdn_host_ids.is_empty() {
            0
        } else {
            entry.meta.gdn_host_bytes / entry.gdn_host_ids.len() * redundant_host_ids.len()
        };
        new_gdn_host_ids.retain(|(p, _)| *p != snap_pos);
        let new_entry = PrefixEntry {
            token_len: entry.token_len,
            meta: PrefixMeta {
                // ref_count MUST start at 0 — NOT copied (twin of the restore_kv_entry
                // fix). Both GDN-restore callers swap this entry Arc into a node whose
                // lock_ref (set by the in-flight match) protects it for the rest of the
                // turn; finalize's `unlock` decrements the ORIGINAL (pre-swap) Arc it
                // captured at match time, never this new one. Copying the old count
                // therefore stranded the pre-restore lock on the new entry forever →
                // ref_count stuck ≥1 → is_evictable() false → the restored GDN slot's
                // owning entry never evicts → its GDN slot never returns to the pool →
                // GDN pool exhaustion (GDN=0/12) → snaps unavailable → oversized replay
                // windows → BlockPool 503 on long offload replays (NodeBB turn ~49).
                ref_count: AtomicU32::new(0),
                gdn_bytes: entry.meta.gdn_bytes.max(1),
                gdn_host_bytes: entry.meta.gdn_host_bytes.saturating_sub(gdn_host_bytes_released),
                ..PrefixMeta::copy_of(&entry.meta)
            },
            block_refs: entry.block_refs.clone(),
            gdn_slot_ids: new_slots,
            page_size: entry.page_size,
            mtp_filled: entry.mtp_filled,
            gdn_disk_ids: entry.gdn_disk_ids.clone(),
            gdn_host_ids: new_gdn_host_ids,
            kv_disk_id: entry.kv_disk_id,
            kv_host_id: entry.kv_host_id,
            // D15a: kv_disk_id is unchanged (this fn only touches the GDN
            // dimension) → carry the window index unconditionally.
            swa_window_ids: entry.swa_window_ids.clone(),
            mtp_block_refs: entry.mtp_block_refs.clone(),
        };
        node.entry = Some(Arc::new(new_entry));
        // INV-SYNC: the node now holds GDN slots → must be a chain member.
        self.mamba_lru_link_tail(&mut node, &current, full_path.to_vec());
        // Wave 5 (ADR §7.3): mark the node as just-restored so
        // `DefaultSlruPolicy`'s min-residency anti-thrash can protect it —
        // previously always-0/inert (see `gdn_restored_at`'s field doc).
        node.gdn_restored_at
            .store(self.clock.load(Ordering::Relaxed), Ordering::Relaxed);
        // G-NEW-Q discipline (never fire a release hook under the node write
        // lock): drop the guard before releasing the now-redundant host blob
        // (Fix 4).
        drop(node);
        self.fire_host_release(&redundant_host_ids);
        if gdn_host_bytes_released > 0 {
            self.total_bytes
                .fetch_sub(gdn_host_bytes_released, Ordering::Relaxed);
        }
        tracing::trace!(event = "radix_gdn_restore_recorded", snap_pos, slot = slot.0);
        true
    }

    /// NVMe offload KV restore — swap an `OnDisk` entry back to `Resident`
    /// (pool-redesign §7.1). The engine (L4) has already allocated fresh blocks
    /// and scattered the disk object's K+V into them; this records the rebuilt
    /// `block_refs` on the node's entry and flips `tier` to `Resident`, clearing
    /// `kv_disk_id`. Called with the FULL token path of the matched node.
    ///
    /// Returns `Some(old_disk_id)` (the now-superseded on-disk object the caller
    /// should release once the restore is durable) on success, or `None` if the
    /// node is gone / not OnDisk / lost a race. The cache stays model-agnostic:
    /// it does not touch the blocks, only swaps the entry record.
    ///
    /// `restored_block_refs` is the per-FA-layer block id layout (same shape the
    /// entry was spilled with). `kv_bytes` is the restored KV byte size (for the
    /// observability counter). The node's other fields (token_len, page_size,
    /// gdn_slot_ids, gdn_disk_ids, mtp_block_refs, mtp_filled) are preserved.
    pub fn restore_kv_entry(
        &self,
        full_path: &[TokenId],
        restored_block_refs: Vec<Vec<BlockId>>,
        kv_bytes: usize,
    ) -> Option<DiskId> {
        // Walk to the node.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = { child.read().unwrap_or_else(std::sync::PoisonError::into_inner).tokens.len() };
            if edge_len > remaining.len() {
                return None;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }
        self.restore_kv_entry_node(&current, restored_block_refs, kv_bytes)
    }

    /// W1-wedge-fix companion (2026-06-07): restore an `OnDisk` entry using the
    /// EXACT matched node from a `MatchResult`, instead of reconstructing the
    /// node path from `entry.token_len`. The path reconstruction
    /// (`restore_kv_entry`) is WRONG when the matched node's token path includes
    /// GENERATED tokens not present in the re-send query: e.g. turn-1 finalized
    /// `[doc,R1]` at token_len=2243 (prompt 2226 + 17 generated), but turn-2's
    /// query is only 2226 tokens → `tokens[..2243]` can't be formed → the walk
    /// lands on the wrong node → `restore_kv_entry` returns None → restore never
    /// completes (observed: `restore_read ok` but `kv_restore_ok` never fires).
    /// Using the locked node handle the match already resolved avoids this.
    /// Returns `Some(old_disk_id)` on success, `None` if the matched node isn't
    /// OnDisk / lost a race.
    pub fn restore_kv_entry_on_match(
        &self,
        result: &MatchResult,
        restored_block_refs: Vec<Vec<BlockId>>,
        kv_bytes: usize,
    ) -> Option<DiskId> {
        let node = result.path.last()?;
        self.restore_kv_entry_node(node, restored_block_refs, kv_bytes)
    }

    /// Shared node-swap for KV restore: flip the node's `OnDisk` entry back to
    /// `Resident` with the freshly-scattered `restored_block_refs`. Returns the
    /// superseded `kv_disk_id` to release once durable, or `None` if not OnDisk.
    /// Per-layer length heterogeneity (FA full / SWA window-tail under step 3)
    /// is encoded directly in `restored_block_refs[layer].len()`; downstream
    /// consumers (`from_radix_hit`) read those lengths per-layer.
    ///
    /// Thin wrapper over [`Self::restore_kv_entry_node_common`] (ADR
    /// `docs/architecture/adr-host-kv-tier.md` §6.1 Wave 4): this disk-source
    /// call is BYTE-IDENTICAL to pre-Wave-4 behavior — same tier gate
    /// (`Tier::OnDisk`), same unconditional `kv_disk_id: None` /
    /// `kv_host_id: None` / `tier: Resident` / `swa_window_ids: Vec::new()`
    /// swap. Only the host-source sibling
    /// ([`Self::restore_kv_entry_on_match_from_host`]) exercises the new
    /// branch.
    fn restore_kv_entry_node(
        &self,
        current: &Arc<RwLock<RadixNode>>,
        restored_block_refs: Vec<Vec<BlockId>>,
        kv_bytes: usize,
    ) -> Option<DiskId> {
        self.restore_kv_entry_node_common(current, restored_block_refs, kv_bytes, false)
            .0
    }

    /// Host-RAM tier T2 (ADR §6.1/§6.4 Wave 4): swap a `HostResident` entry
    /// back to a device-resident tier using the FULL token path of the
    /// matched node — sibling of [`Self::restore_kv_entry_on_match`], KV
    /// object / KV SWA-window object ONLY (GDN is Wave 5, untouched here).
    ///
    /// Returns `Some(old_host_id)` (the now-superseded host blob the caller
    /// MUST release, e.g. via [`Self::fire_host_release`] or an equivalent
    /// hook call) on success, or `None` if the node is gone / not
    /// `HostResident` / lost a race — caller must treat `None` exactly like a
    /// failed disk restore (fall through to cold prefill, never a wrong feed).
    ///
    /// **Design decision (flagged for review):** unlike the disk-source path,
    /// which always clears `kv_disk_id` (the disk copy consumed by that
    /// restore) and lands the entry as plain `Tier::Resident`, this host-
    /// source path PRESERVES `entry.kv_disk_id` unchanged (INV-H2: a
    /// `Backed`-then-host-demoted entry's durable disk copy says nothing
    /// about the host demote and is untouched by it) and lands the entry as
    /// `Tier::Backed` when that disk copy survived, `Tier::Resident`
    /// otherwise — mirroring the existing `Backed` invariant ("GPU + disk
    /// both hold the KV") rather than silently orphaning-then-leaking a live
    /// disk object or introducing a new "Resident-with-a-disk-copy" state no
    /// other code path expects. The ADR does not spell out this specific
    /// sub-case; this is the implementer's resolution — see the Wave 4
    /// implementation report's trade-offs section.
    pub fn restore_kv_entry_on_match_from_host(
        &self,
        result: &MatchResult,
        restored_block_refs: Vec<Vec<BlockId>>,
        kv_bytes: usize,
    ) -> Option<HostBlobId> {
        let node = result.path.last()?;
        self.restore_kv_entry_node_common(node, restored_block_refs, kv_bytes, true)
            .1
    }

    /// Shared tail for T2 KV restore (ADR §6.1: "extract the shared payload
    /// -> resident tail... do NOT copy-paste — a divergent second copy of
    /// that size-solve is a corruption vector"). `from_host` selects the
    /// source tier gate (`Tier::HostResident` vs `Tier::OnDisk`) and the
    /// post-swap `kv_disk_id`/`kv_host_id`/`tier` handling documented on
    /// [`Self::restore_kv_entry_on_match_from_host`]. Returns
    /// `(released_disk_id, released_host_id)` — exactly one of which can be
    /// `Some` depending on `from_host`, mirroring the pre-existing
    /// `Option<DiskId>`-as-success-signal convention (both `OnDisk` and
    /// `HostResident` entries are invariant-guaranteed to carry a non-`None`
    /// id in the field this restore consumes, so a `None` there — like the
    /// pre-existing disk path — can only mean "not this tier / lost the
    /// race", never "succeeded with nothing to release").
    fn restore_kv_entry_node_common(
        &self,
        current: &Arc<RwLock<RadixNode>>,
        restored_block_refs: Vec<Vec<BlockId>>,
        kv_bytes: usize,
        from_host: bool,
    ) -> (Option<DiskId>, Option<HostBlobId>) {
        // Heterogeneous block_refs invariant (Gemma 4 SWA radix-offload):
        // every BlockId that appears in any layer's block_refs MUST also
        // appear in the longest (FA-superset) layer's list. The producer
        // in `state.rs::restore_kv_entry_from_disk` (and its host sibling)
        // slices SWA layers as a tail of the FA-allocated `blocks` vec, so
        // the invariant holds by construction; this `debug_assert` defends
        // against future refactors silently breaking refcount conservation
        // (FA layers hold one ref per id, SWA layers reuse those same ids —
        // if an SWA layer ever names an id NOT in the FA superset, the
        // per-id refcount will under-count on drop and leak / use-after-free).
        // O(L * sum_block_ids) — debug-only, free in release.
        debug_assert!(
            {
                let superset_idx = restored_block_refs
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, v)| v.len())
                    .map(|(i, _)| i);
                match superset_idx {
                    None => true, // empty refs (e.g. mtp-only path) — vacuous
                    Some(si) => {
                        let superset = &restored_block_refs[si];
                        restored_block_refs.iter().enumerate().all(|(li, layer)| {
                            li == si || layer.iter().all(|id| superset.contains(id))
                        })
                    }
                }
            },
            "restore_kv_entry: block_refs[SWA] ⊄ block_refs[FA-superset] — \
             refcount conservation invariant violated (see state.rs::restore_kv_entry_from_disk)"
        );
        let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = match node.entry.as_ref() {
            Some(e) => e,
            None => return (None, None),
        };
        let required_tier = if from_host { Tier::HostResident } else { Tier::OnDisk };
        if entry.meta.tier != required_tier {
            return (None, None); // already resident / restoring elsewhere — caller no-ops
        }
        let old_disk_id = entry.kv_disk_id;
        let old_host_id = entry.kv_host_id;
        // ADR-12 §7.3: MTP is index-aliased to FA layer 0 — its block ids ARE
        // FA[0]'s. The OLD `mtp_block_refs` named the now-freed pre-demote
        // blocks; rebuild it from the FRESH FA[0] blocks so it isn't dangling
        // (audit: stale mtp_block_refs hazard). Empty when not mtp_filled.
        let rebuilt_mtp_refs: Vec<BlockId> = if entry.mtp_filled {
            restored_block_refs.first().cloned().unwrap_or_default()
        } else {
            Vec::new()
        };
        // See this function's (and the host wrapper's) doc for the
        // disk-vs-host divergence rationale.
        let (new_kv_disk_id, new_kv_host_id, new_tier, released_disk, released_host) = if from_host
        {
            let disk_id = old_disk_id; // INV-H2: unrelated to this transition, carried as-is.
            let tier = if disk_id.is_some() { Tier::Backed } else { Tier::Resident };
            (disk_id, None, tier, None, old_host_id)
        } else {
            // Disk restore: BYTE-IDENTICAL to pre-Wave-4 — always clears
            // kv_disk_id (the just-restored copy is consumed) and never
            // touches kv_host_id (an OnDisk entry never carries one).
            (None, None, Tier::Resident, old_disk_id, None)
        };
        let new_entry = PrefixEntry {
            token_len: entry.token_len,
            meta: PrefixMeta {
                // ref_count MUST start at 0 — NOT copied from the old
                // (OnDisk/HostResident) entry. The sole callers
                // (`state.rs::restore_kv_on_hit_and_rematch`'s two arms)
                // reach here AFTER `match_prefix_and_lock` bumped the OLD
                // entry's ref_count, and immediately AFTER the swap do
                // `unlock(old_result)` (which decrements the now-detached
                // OLD Arc, not this new one) then `match_prefix_and_lock`
                // again (re-adding the live ref onto THIS new entry).
                // Copying the old count baked the pre-restore lock into the
                // new entry where no unlock ever reaches it → ref_count
                // stuck ≥1 → is_evictable() forever false → restored blocks
                // never reclaimable → BlockPool exhaustion → 503 on long
                // multi-turn offload replays (NodeBB turn ~44/57:
                // tree_evictable=0, kv_blocks_held monotonic). A concurrent
                // peer's ref lives on the OLD Arc and is released there, so
                // starting fresh at 0 is correct for max-concurrent≥2 too.
                ref_count: AtomicU32::new(0),
                kv_bytes,
                // This restore is KV-specific — KV is back on-device, so
                // `kv_host_bytes` unconditionally zeroes. `gdn_host_bytes`
                // is left COMPLETELY UNTOUCHED (carried forward via
                // `..PrefixMeta::copy_of` below, no conditional logic
                // needed): post-split, `gdn_host_bytes` is exclusively
                // GDN-attributable by construction, so there is no longer
                // any ambiguity about whether a pre-restore host charge
                // belonged to KV or GDN (previously, with a single shared
                // `host_bytes` scalar, this required preserving the ENTIRE
                // scalar whenever `gdn_host_ids` was non-empty to avoid
                // silently dropping a live GDN host-byte charge — see git
                // history for that band-aid; the split field makes it
                // unnecessary).
                kv_host_bytes: 0,
                tier: new_tier,
                ..PrefixMeta::copy_of(&entry.meta)
            },
            block_refs: restored_block_refs,
            gdn_slot_ids: entry.gdn_slot_ids.clone(),
            page_size: entry.page_size,
            mtp_filled: entry.mtp_filled,
            gdn_disk_ids: entry.gdn_disk_ids.clone(),
            gdn_host_ids: entry.gdn_host_ids.clone(),
            kv_disk_id: new_kv_disk_id,
            kv_host_id: new_kv_host_id,
            // D15a: the disk-source path clears kv_disk_id too (KV is back
            // GPU-resident) → the window index goes with it. The host-source
            // path leaves kv_disk_id UNCHANGED, so the existing window index
            // (if any) still correctly names it — carry it forward.
            swa_window_ids: if from_host {
                entry.swa_window_ids.clone()
            } else {
                Vec::new()
            },
            mtp_block_refs: rebuilt_mtp_refs,
        };
        node.entry = Some(Arc::new(new_entry));
        self.kv_bytes.fetch_add(kv_bytes, Ordering::Relaxed);
        // Wave-3-audit Gap 2, restore-side symmetry: for the HOST source,
        // `total_bytes` must NOT change here — the demote side (see
        // `demote_leaf_kv_to_host_core`) no longer decrements it either
        // (tier move, budget-neutral), so restoring `kv_host_bytes` back to
        // `kv_bytes` is likewise a no-op for the tree-wide sum (`byte_size()`
        // was already `kv_bytes + gdn_bytes + kv_host_bytes + gdn_host_bytes`
        // and stays that way — only which field carries the charge
        // changes). For the DISK source `total_bytes` legitimately
        // increases by `kv_bytes` only: a KV-only `OnDisk` entry's
        // `byte_size()` is 0 (disk KV objects are NOT counted against
        // `total_bytes`/`used_bytes()`, see `set_pinned`'s doc), so bringing
        // it back to `Resident` adds `kv_bytes` to the tree-wide sum for the
        // first time. Post-split, `gdn_host_bytes` (untouched by this KV-only
        // restore, see the swap literal above) needs no extra reasoning
        // here: whatever GDN-host-spill charge the pre-restore `OnDisk`
        // entry carried in `gdn_host_bytes` was never removed from
        // `total_bytes`' domain and is simply carried forward unchanged —
        // only the newly-restored `kv_bytes` is new.
        if !from_host {
            self.total_bytes.fetch_add(kv_bytes, Ordering::Relaxed);
        }
        tracing::trace!(event = "radix_kv_restore", kv_bytes, from_host);
        (released_disk, released_host)
    }

    fn evict_one_gdn_from_chain(&self) -> bool {
        // D2: lazy pin-expiry sweep. Fast-path guarded (one relaxed atomic
        // load) when nothing has ever been pinned — behavior-neutral for
        // D9 in Wave B, where no production caller pins anything yet. Once
        // Wave C adds callers, this becomes a real (small, O(map size))
        // per-eviction-attempt cost, which is expected and acceptable.
        self.expire_pins();
        // Bounded retries so transient skip-and-retry (locked/protected nodes
        // moved to tail) can't spin forever. Each successful strip/remove
        // shrinks the chain; the cap is a regression backstop (cf. #494).
        // D4: `cap` bounds the number of RETRY ROUNDS below; `gdn_sample_window`
        // (used inside the loop) bounds how many CANDIDATES ARE INSPECTED PER
        // ROUND — two independent concepts a reviewer must not conflate. `cap`
        // itself is unchanged by D4.
        let cap = self.mamba_lru.lock().unwrap().len().saturating_mul(2).max(64);
        let now = self.clock.load(Ordering::Relaxed);
        // Diagnostic counters (LAIATH_GDN_TRACE): distinguish "pool full because
        // every GDN node is locked/pinned" (skipped_locked) from a genuinely
        // empty chain — the single-session multi-turn exhaustion fingerprint.
        let mut skipped_locked = 0usize;
        let mut skipped_noslots = 0usize;
        // placement_hints two-phase sweep: rounds `0..cap` are
        // phase 1 (a node with `hint_p2_refs > 0` is given a chance, counted in
        // `protected_seen`); rounds `cap..2*cap` are phase 2 (protection off,
        // lowest-LRU p2 goes) and run only when phase 1 skipped a p2 node.
        let mut protected_seen = 0usize;
        // Phase-1 p2 skips in first-sighting order (head→tail = coldest
        // first). Phase 1 moves every skipped node to the tail, so after
        // `cap` rounds the head is rotated by `cap % len` and is no longer
        // the lowest-LRU p2 node; phase 2 tries this list first.
        let mut p2_lru: Vec<(crate::mamba_lru::NodeId, Arc<RwLock<RadixNode>>, Vec<TokenId>)> =
            Vec::new();
        for round in 0..cap.saturating_mul(2) {
            let protect_p2 = round < cap;
            if round == cap {
                if protected_seen == 0 {
                    break;
                }
                // Internal p2 nodes first (a strip keeps their KV), then p2
                // leaves (a removal loses KV and GDN); coldest first in each.
                let p2 = std::mem::take(&mut p2_lru);
                // Undo the phase-1 rotation for the p2 nodes: re-append them
                // in first-sighting order so the chain keeps their LRU order
                // for later calls (a missing id is a no-op).
                {
                    let mut chain = self.mamba_lru.lock().unwrap();
                    for (id, _, _) in &p2 {
                        chain.move_to_tail(*id);
                    }
                }
                for want_leaf in [false, true] {
                    for (id, arc, path_tokens) in &p2 {
                        {
                            let n = arc.read().unwrap();
                            let ok = (n.is_evictable() || n.is_gdn_strippable())
                                && n.entry.as_ref().is_some_and(|e| !e.gdn_slot_ids.is_empty());
                            if !ok || n.is_leaf() != want_leaf {
                                continue;
                            }
                        }
                        if self.evict_gdn_chain_victim(*id, arc, path_tokens, want_leaf) {
                            return true;
                        }
                    }
                }
            }
            // Peek up to `gdn_sample_window` LIVE candidates, head→tail, under
            // the chain lock, then drop the chain lock before touching node
            // locks (INV-ORDER: we must not hold the chain lock while
            // acquiring node locks). At the shipped default W=1 this is
            // exactly the old single-candidate pop.
            let window = {
                let mut chain = self.mamba_lru.lock().unwrap();
                // R3: clamp to a minimum of 1 — `peek_window_live(0)` returns an
                // empty Vec, which would be mis-diagnosed below as "chain empty"
                // and silently disable GDN eviction entirely for W=0.
                chain.peek_window_live(self.gdn_sample_window.max(1))
            };
            if window.is_empty() {
                return false; // empty / only danglers within budget
            }

            // Inspect every in-window candidate (read lock) — is it
            // evictable, and what does the policy decide? `lock_ref>0` /
            // pinned / Protected → give another chance (move to tail /
            // detach), applied immediately to EVERY such candidate, not just
            // one. Among the remaining evictable candidates, select a winner:
            // D4/OQ-6 — lowest `priority` wins, tie-broken by chain position
            // (strict `<` only replaces the current best, so the first
            // encountered / head-most candidate wins ties — this is what
            // makes W=1 byte-identical, since there's only ever one evictable
            // candidate to consider). Non-selected in-window evictable
            // candidates are left COMPLETELY untouched (no move_to_tail, no
            // re-sync) — chain order stays unperturbed for them.
            //
            // Flagged asymmetry (design doc): a high-priority GDN entry at
            // the very head with no lower-priority candidate in the window
            // WILL be evicted — immunity here is WITHIN-WINDOW ORDERING ONLY,
            // no last-resort class, no veto (deliberately unlike D12's KV
            // immunity).
            let mut winner: Option<GdnEvictWinner> = None;
            for (id, arc, path_tokens) in window {
                let (give_chance, is_leaf, has_slots, priority, p2_skip, policy_protected, pin_skip, has_pin) = {
                    let n = arc.read().unwrap();
                    // R17 (D3): a locked, unmatched internal node's GDN slots
                    // may be stripped (KV and `lock_ref` untouched).
                    let evictable = n.is_evictable() || n.is_gdn_strippable();
                    let is_leaf = n.is_leaf();
                    let has_slots = n
                        .entry
                        .as_ref()
                        .is_some_and(|e| !e.gdn_slot_ids.is_empty());
                    if !evictable || !has_slots {
                        (true, is_leaf, has_slots, 0u32, false, false, false, false)
                    } else {
                        let entry = n.entry.as_ref().unwrap();
                        // WP4a: prompt-offset pins. A node whose every slot
                        // position is pinned is given a chance (counted); a
                        // node with some pinned pairs is evicted by strip.
                        let pinned_pairs = if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
                            0
                        } else {
                            entry
                                .gdn_slot_ids
                                .iter()
                                .filter(|(p, _)| self.is_gdn_pinned(&path_tokens, *p))
                                .count()
                        };
                        let all_pinned = pinned_pairs == entry.gdn_slot_ids.len();
                        let cand = crate::eviction_policy::EvictCandidate {
                            now,
                            last_access: n.last_access.load(Ordering::Relaxed),
                            hit_count: n.hit_count.load(Ordering::Relaxed),
                            depth: 0.0, // token_len/max_ctx unavailable at cache layer; 0 = neutral
                            // Wave 5 (ADR §7.3): previously hardcoded 0
                            // ("Resident-only in Task 1"); now reads the
                            // node's real last-GDN-restore tick so
                            // `DefaultSlruPolicy`'s min-residency anti-thrash
                            // can actually protect a just-restored snapshot.
                            restored_at: n.gdn_restored_at.load(Ordering::Relaxed),
                            // D1: only GpuResident(2) is the hard "never evict" pin.
                            // NoDelete(1) does NOT protect from GDN-chain eviction —
                            // this chain's own non-delete outcomes (strip_gdn_from_node,
                            // demote_leaf_kv_to_disk) already free/spill GPU state while
                            // keeping the node + KV, which is exactly what NoDelete
                            // permits ("GPU residency may be given up").
                            // TODO(D2): once a future wave writes NoDelete(1), the
                            // leaf branch below (`demote … else remove_leaf`) needs
                            // a guard so a NoDelete leaf demotes but is never
                            // deleted. Not fixed here — no writer of 1 exists yet.
                            // The full deferral (this fallback, the KV/FaBlocks
                            // delete path, and pin state not surviving a demote) is
                            // written up once at `RadixNode::is_evictable`.
                            //
                            // NOTE: this field is defensive redundancy, not the
                            // live veto — `is_evictable()` above already rejected
                            // every pinned node (either flavor) under the same
                            // read lock, so `is_pinned_at_all()` is always false
                            // here. Kept so the candidate record stays a
                            // faithful description of the entry for any future
                            // policy that reads it.
                            pinned: entry.meta.is_pinned_at_all(),
                            // Wave 1: no host tier producer yet — every caller
                            // passes Resident (byte-identical scoring, ADR §7.3).
                            tier: Tier::Resident,
                        };
                        let protected = matches!(
                            self.gdn_evict_policy.decide(&cand),
                            crate::eviction_policy::EvictDecision::Protected
                        );
                        let priority = entry.meta.priority.load(Ordering::Relaxed);
                        let p2_skip = protect_p2
                            && entry.meta.hint_p2_refs.load(Ordering::Relaxed) > 0;
                        (
                            protected || p2_skip || all_pinned,
                            is_leaf,
                            has_slots,
                            priority,
                            p2_skip,
                            protected,
                            all_pinned,
                            pinned_pairs > 0,
                        )
                    }
                };
                if p2_skip {
                    protected_seen += 1;
                    if !policy_protected && !pin_skip && !p2_lru.iter().any(|(pid, _, _)| *pid == id) {
                        p2_lru.push((id, arc.clone(), path_tokens.clone()));
                    }
                }
                if pin_skip {
                    tracing::trace!(
                        event = "gdn_pin_skip",
                        pos = path_tokens.len(),
                        count = self.gdn_pin_n.load(Ordering::Relaxed),
                        cap = self.gdn_pin_cap.load(Ordering::Relaxed),
                    );
                }

                if give_chance {
                    if has_slots {
                        // Locked / pinned / protected but still a valid GDN node →
                        // move to tail, give it another chance next round.
                        skipped_locked += 1;
                        self.mamba_lru.lock().unwrap().move_to_tail(id);
                    } else {
                        skipped_noslots += 1;
                        // No slots = INV-SYNC straggler (another thread stripped its
                        // GDN entry between our chain-pop and this read, but cleared
                        // the chain link under its own node write lock while we held
                        // a stale `arc`). Detach AND clear the node flag together,
                        // under the node write lock (INV-ORDER: node → chain), so we
                        // never leave `in_mamba_lru=true` with the node off-chain.
                        //
                        // R2 fix: `has_slots` above was read under a READ lock that
                        // has since been dropped — between that read and taking the
                        // write lock here, another thread could have re-linked this
                        // exact node onto the chain with a fresh GDN entry (via
                        // `mamba_lru_link_tail`). Re-check under the write lock
                        // (same pattern as the winner's raced-strip fallback below):
                        // if it now has slots, move it to the tail instead of
                        // detaching (never lose a valid node / leak its slots); only
                        // detach if it is genuinely still empty. The
                        // `skipped_noslots` counter above reflects the AT-INSPECTION
                        // read and is left as-is (a point-in-time trace statistic);
                        // the detach-vs-move decision itself uses this fresh check.
                        let mut n = arc.write().unwrap();
                        let has_slots_now = n
                            .entry
                            .as_ref()
                            .is_some_and(|e| !e.gdn_slot_ids.is_empty());
                        if has_slots_now {
                            if n.in_mamba_lru {
                                self.mamba_lru.lock().unwrap().move_to_tail(id);
                            }
                        } else {
                            self.mamba_lru_detach(&mut n, &arc);
                        }
                    }
                    continue;
                }

                let is_new_best = match &winner {
                    None => true,
                    Some((_, _, _, _, best_priority, _)) => priority < *best_priority,
                };
                if is_new_best {
                    winner = Some((id, arc, path_tokens, is_leaf, priority, has_pin));
                }
            }

            let Some((id, arc, path_tokens, is_leaf, _priority, _has_pin)) = winner else {
                continue; // every in-window candidate gave_chance this round
            };

            if self.evict_gdn_chain_victim(id, &arc, &path_tokens, is_leaf) {
                return true;
            }
        }
        // Returned false: pool could not reclaim a GDN slot. When
        // `skipped_locked > 0` the chain was non-empty but every GDN-bearing
        // node was locked/pinned — the single-session multi-turn drain (the
        // active turn locks its whole matched ancestor chain, pinning all
        // prior turns' retained snapshots). Surface it under LAIATH_GDN_TRACE.
        if laiath_diag::diag_env!("LAIATH_GDN_TRACE").ok().as_deref() == Some("1") {
            let chain_len = self.mamba_lru.lock().unwrap().len();
            eprintln!(
                "[laiath/gdn] chain_evict_stalled chain_nodes={chain_len} \
                 skipped_locked={skipped_locked} skipped_noslots={skipped_noslots} \
                 (no reclaimable GDN slot — likely all nodes pinned by the active turn)"
            );
        }
        false
    }

    /// Evicts one GDN-chain victim chosen by `evict_one_gdn_from_chain`.
    /// Returns `true` iff it released GDN state; on `false` the node's chain
    /// membership is re-synced to its current slot state.
    fn evict_gdn_chain_victim(
        &self,
        id: crate::mamba_lru::NodeId,
        arc: &Arc<RwLock<RadixNode>>,
        path_tokens: &[TokenId],
        is_leaf: bool,
    ) -> bool {
        // Evict: internal node → strip GDN (keep KV); leaf → unified demote
        // (KV+GDN spilled, node survives OnDisk) with delete as fallback.
        // Both paths detach from the chain at their own INV-SYNC mount. This
        // path does NOT hold the coord lock, so the non-inline demote (which
        // fires block_release → re-enters coord) is safe here.
        let has_pin = is_leaf && {
            let n = arc.read().unwrap();
            self.gdn_pin_n.load(Ordering::Relaxed) > 0
                && n.entry.as_ref().is_some_and(|e| {
                    e.gdn_slot_ids.iter().any(|(p, _)| self.is_gdn_pinned(path_tokens, *p))
                })
        };
        let (released, leaf_path) = if is_leaf && has_pin {
            // WP4a: a leaf holding a pinned GDN position is stripped
            // (pinned pairs kept, KV kept), never demoted or removed.
            (
                self.strip_gdn_impl(path_tokens, true) > 0,
                "chain_leaf_strip_pinned",
            )
        } else if is_leaf {
            // W1: try demote first (keep the leaf reusable as OnDisk router);
            // fall back to remove_leaf (delete) if no spill hook / policy
            // declines / spill fails.
            if self.demote_leaf_kv_to_disk(path_tokens) {
                (true, "chain_leaf_demote")
            } else {
                (self.remove_leaf(path_tokens) > 0, "chain_leaf_remove")
            }
        } else {
            (self.strip_gdn_from_node(path_tokens) > 0, "chain_internal_strip")
        };
        if released {
            self.evictions.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(
                event = "radix_evict_one_lru",
                kind = "GdnSlots",
                path = leaf_path,
            );
            return true;
        }
        // strip/remove raced and freed nothing — e.g. the node became a
        // leaf (its only child was concurrently removed) so
        // `strip_gdn_from_node` early-returned WITHOUT detaching, or it got
        // locked between our peek and the write lock. Re-sync chain
        // membership to the node's CURRENT slot state under its write lock
        // (INV-SYNC): if it still carries GDN slots, move it to the tail
        // (don't lose a valid node); if not, detach + clear the flag (the
        // A-V8 leak was leaving `in_mamba_lru=true` off-chain here).
        {
            let mut n = arc.write().unwrap();
            let still_has_slots = n
                .entry
                .as_ref()
                .is_some_and(|e| !e.gdn_slot_ids.is_empty());
            if still_has_slots {
                if n.in_mamba_lru {
                    self.mamba_lru.lock().unwrap().move_to_tail(id);
                }
            } else {
                self.mamba_lru_detach(&mut n, arc);
            }
        }
        false
    }

    /// Issue #494: strip the GDN dimension from an INTERNAL node, keeping
    /// its KV blocks intact (SGLang `_tombstone_internal_node` equivalent).
    ///
    /// Multi-turn conversations stack `inc_ref`'d GDN snapshot slots onto
    /// shared-prefix internal nodes (state.rs C2-fix). Leaf-only eviction
    /// can never release those slots — when the pool fills, the only slots
    /// left are pinned inside internal nodes and `alloc_with_evict`
    /// livelocks (O(N^2) scan that frees nothing). Stripping releases the
    /// slot refcounts those internal nodes hold so the shared physical slot
    /// can reach refcount 0 and return to the free list.
    ///
    /// Because `PrefixEntry` lives behind an `Arc` and `gdn_slot_ids` is
    /// immutable once inserted, we cannot clear it in place — doing so would
    /// leave a record that a later `remove_leaf`/overwrite would `dec_ref` a
    /// SECOND time, double-releasing a still-live slot. Instead we swap the
    /// node's entry for a fresh `Arc<PrefixEntry>` that is byte-identical
    /// except `gdn_slot_ids` is empty and `gdn_bytes` is 0. The node stays a
    /// KV router: future `match_prefix` still reuses its `block_refs`, and a
    /// future finalize re-`insert` over this prefix re-populates GDN
    /// snapshots (the overwrite path releases this empty entry as a no-op).
    ///
    /// `PrefixEntry` has no `Drop`, so dropping the old `Arc` releases no
    /// slots — the only `dec_ref` is the deduplicated `gdn_release_hook`
    /// call here, exactly once per logical slot.
    ///
    /// Returns the number of unique GDN slots released (0 if the node is no
    /// longer eligible: now a leaf, no entry, no slots, or became
    /// locked/referenced between selection and the write lock).
    fn strip_gdn_from_node(&self, full_path: &[TokenId]) -> usize {
        self.strip_gdn_impl(full_path, false)
    }

    /// `strip_gdn_from_node` body. `leaf_ok` (WP4a) additionally lets a LEAF
    /// that holds pinned GDN pairs be stripped: only its unpinned slots are
    /// released, the pinned pairs and the KV stay, and the node stays on the
    /// `mamba_lru` chain. A leaf with no pinned pair returns 0 (untouched).
    fn strip_gdn_impl(&self, full_path: &[TokenId], leaf_ok: bool) -> usize {
        // Walk to the node.
        let mut current = self.root.clone();
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                node.children.get(&first).cloned()
            };
            let child = match child {
                Some(c) => c,
                None => return 0,
            };
            let edge_len = {
                let child_node = child.read().unwrap();
                child_node.tokens.len()
            };
            if edge_len > remaining.len() {
                return 0;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        // Build the KV-only replacement and the dedup'd slot list. Eligibility
        // is checked twice — once under a READ lock (to decide what needs
        // spilling) and again under the WRITE lock immediately before the
        // swap (closes the TOCTOU window opened by dropping the read lock
        // across `maybe_spill_gdn`) — mirroring the read-then-write shape
        // already used by `demote_leaf_kv_to_disk_core`.
        //
        // G-NEW-Q (4th site): `maybe_spill_gdn` may invoke the GDN spill
        // hook, which can block on NVMe I/O / take the `DiskBackingStore`
        // mutex. It must run OUTSIDE the node write lock — it used to run
        // while this node's write lock was held, stacking a radix node lock
        // under (potentially blocking) disk I/O, same hazard as the other
        // three sites.
        let (
            node_hits,
            gathered_entry,
            ids,
            positions,
            old_gdn_bytes,
            already_on_disk,
            kept_pairs,
            kept_bytes,
        ) = {
            let node = current.read().unwrap();
            let eligible = if leaf_ok {
                node.is_leaf() && node.is_evictable()
            } else {
                !node.is_leaf() && node.is_gdn_strippable()
            };
            if !eligible {
                return 0;
            }
            let node_hits = node.hit_count.load(Ordering::Relaxed);
            let entry = match node.entry.as_ref() {
                Some(e) => e,
                None => return 0,
            };
            if entry.gdn_slot_ids.is_empty() {
                return 0;
            }
            // Dedupe — one logical slot may appear at multiple snapshot
            // positions; the hook `dec_ref`s once per id, so duplicates
            // would over-release. Symmetric with `remove_leaf`.
            //
            // WP4a: slots held at a pinned position are KEPT (never released,
            // never offered to a spill hook); `ids`/`positions` below cover
            // only the slots being released.
            let pinned_slots = self.pinned_slot_set(full_path, entry);
            let kept_pairs: Vec<(usize, GdnSlotId)> = entry
                .gdn_slot_ids
                .iter()
                .filter(|(_, s)| pinned_slots.contains(&s.0))
                .copied()
                .collect();
            if leaf_ok && kept_pairs.is_empty() {
                return 0;
            }
            let mut seen: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut ids: Vec<GdnSlotId> = Vec::new();
            for (_, s) in entry.gdn_slot_ids.iter() {
                if !pinned_slots.contains(&s.0) && seen.insert(s.0) {
                    ids.push(*s);
                }
            }
            if ids.is_empty() {
                return 0; // every slot is pinned: nothing to release
            }
            let old_gdn_bytes = entry.meta.gdn_bytes;
            let kept_bytes =
                old_gdn_bytes * pinned_slots.len() / (pinned_slots.len() + ids.len());
            // DUAL-STATE re-strip (audit #3): a restored entry holds the snap
            // BOTH resident (gdn_slot_ids) AND on-disk (gdn_disk_ids) for the
            // same pos. On re-strip we must NOT spill a fresh object for a pos
            // that is ALREADY on disk — the filename is content-addressed on
            // (tokens,pos), so a new write + the old release collide on the same
            // path (the unlink deletes the just-written file + drifts byte
            // accounting). Instead: KEEP the existing disk_id for already-spilled
            // positions, only spill positions NOT yet on disk, and release only
            // disk_ids whose pos is being dropped entirely (not carried forward).
            let positions: Vec<usize> = {
                // pos paired with each UNIQUE slot id, in `ids` order.
                let mut seen2: std::collections::HashSet<u32> =
                    std::collections::HashSet::new();
                let mut ps: Vec<usize> = Vec::new();
                for (p, s) in entry.gdn_slot_ids.iter() {
                    if !pinned_slots.contains(&s.0) && seen2.insert(s.0) {
                        ps.push(*p);
                    }
                }
                ps
            };
            // Positions already on disk → keep their disk_id, don't re-spill.
            let already_on_disk: std::collections::HashMap<usize, DiskId> =
                entry.gdn_disk_ids.iter().map(|(p, d)| (*p, *d)).collect();
            (
                node_hits,
                entry.clone(),
                ids,
                positions,
                old_gdn_bytes,
                already_on_disk,
                kept_pairs,
                kept_bytes,
            )
        };
        // NVMe offload (pool-redesign §5.3): decide whether to spill the
        // GDN snapshots being stripped. If the spill hook accepts, the
        // node SURVIVES as a KV-only router that ALSO names on-disk GDN
        // objects → a future hit restores them.
        //
        // Spill only slots whose pos is NOT already on disk.
        let mut to_spill_slots: Vec<GdnSlotId> = Vec::new();
        let mut to_spill_pos: Vec<usize> = Vec::new();
        let mut kept: Vec<(usize, DiskId)> = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            if let Some(d) = already_on_disk.get(p) {
                kept.push((*p, *d)); // reuse existing on-disk object
            } else {
                to_spill_slots.push(ids[i]);
                to_spill_pos.push(*p);
            }
        }
        // Wave 5 (ADR §7.1/§8): try the host tier FIRST via
        // `maybe_spill_gdn_host_then_disk`, which falls through to
        // `maybe_spill_gdn` (disk) for whatever positions the host tier
        // declined.
        let (host_freshly_spilled, freshly_spilled) = self.maybe_spill_gdn_host_then_disk(
            &to_spill_slots, full_path, &to_spill_pos, node_hits, false,
        );

        // Wave 5: this strip always clears `gdn_host_ids` on the surviving
        // entry (full-wipe, mirrored from the pre-existing `gdn_disk_ids`
        // full-wipe-then-`spilled`-rebuild pattern above), dropping — not
        // carrying — any of the OLD entry's host-resident GDN snapshots.
        // Captured under the write lock below and released AFTER it drops
        // (mirrors every other host/disk release in this file, e.g.
        // `demote_leaf_kv_to_disk_core`'s `old_gdn_host_ids`).
        let mut old_gdn_host_ids: Vec<HostBlobId> = Vec::new();
        // Byte accounting (mirrors `demote_leaf_kv_to_disk_core`'s identical
        // derivation): this strip does NOT touch the KV dimension
        // (`kv_host_id`/`tier` carried forward unchanged), so `kv_host_bytes`
        // is left untouched (carried via `..PrefixMeta::copy_of` below) and
        // only `gdn_host_bytes` is recomputed here. Post-split this is exact,
        // not an approximation — `gdn_host_bytes` is exclusively
        // GDN-attributable by construction regardless of whether
        // `kv_host_id` is also set on this same entry.
        // NOTE: unlike `demote_leaf_kv_to_disk_core`, this function does not
        // (pre-existing behavior, unrelated to Wave 5) maintain `total_bytes`
        // symmetry with `gdn_bytes` at all — only `self.gdn_bytes` is
        // adjusted below. `gdn_host_bytes` tracking here is therefore
        // consistent with that existing (if imperfect) pattern: it is not
        // reconciled against `total_bytes` either, so no new divergence is
        // introduced relative to the disk-only pre-Wave-5 behavior.
        // `Option<(spilled: Vec<(pos, DiskId)>, stale: Vec<DiskId>)>`; `None`
        // means the write-lock re-check below lost the race.
        let swapped = {
            let mut node = current.write().unwrap();
            // Re-check eligibility under the write lock — a concurrent op
            // may have evicted/re-locked/re-stripped the node while the read
            // lock above was dropped across `maybe_spill_gdn`.
            //
            // The entry check is `Arc::ptr_eq` against the entry the gather
            // stage above actually read, NOT just "still non-empty": entries
            // are immutable and always replaced wholesale
            // (`node.entry = Some(Arc::new(..))`), so identity is the only
            // check that makes the stale snapshot below (`ids`, `positions`,
            // `kept`, `old_gdn_bytes`, and the objects `maybe_spill_gdn`
            // already wrote for those positions) provably still describe THIS
            // entry. Without it, a concurrent overwrite/restore that swapped
            // in a different entry between the two locks would make us
            // `dec_ref` the OLD slot ids (double-release — the overwrite path
            // already released them), leak the new entry's slots, and stamp
            // `gdn_disk_ids` from the old positions. A lost race declines the
            // strip (caller falls back / retries), same safer-direction shape
            // as the leaf core's write-lock re-check.
            let still_ok = (if leaf_ok {
                node.is_leaf() && node.is_evictable()
            } else {
                !node.is_leaf() && node.is_gdn_strippable()
            }) && node.entry.as_ref().is_some_and(|e| Arc::ptr_eq(e, &gathered_entry))
                // A pin registered since the gather must not lose its slot.
                && !gathered_entry
                    .gdn_slot_ids
                    .iter()
                    .any(|(p, s)| {
                        !kept_pairs.iter().any(|(_, k)| k.0 == s.0)
                            && self.is_gdn_pinned(full_path, *p)
                    });
            if !still_ok {
                None
            } else {
                let entry = node.entry.as_ref().unwrap();
                // G-3 fix: capture the OLD entry's host-spilled GDN snapshots
                // before the swap below overwrites them (see
                // `old_gdn_host_ids`'s doc above).
                old_gdn_host_ids = entry.gdn_host_ids.iter().map(|(_, h)| *h).collect();
                // Surviving entry's gdn_disk_ids = kept (already-on-disk, reused) +
                // freshly spilled. Combine.
                let mut spilled = kept.clone();
                spilled.extend(freshly_spilled.iter().copied());
                // Release ONLY disk_ids whose pos is NOT carried forward (dropped).
                let carried: std::collections::HashSet<usize> =
                    spilled.iter().map(|(p, _)| *p).collect();
                let stale: Vec<DiskId> = entry
                    .gdn_disk_ids
                    .iter()
                    .filter(|(p, _)| !carried.contains(p))
                    .map(|(_, d)| *d)
                    .collect();
                // Wave 5 byte-accounting split (see this fn's doc above for
                // the "which dimension owns `host_bytes`" approximation).
                let gdn_host_bytes_new = if positions.is_empty() {
                    0
                } else {
                    (old_gdn_bytes - kept_bytes) * host_freshly_spilled.len() / positions.len()
                };
                // Swap in a KV-only clone. `ref_count` is 0 here (guaranteed by
                // `is_evictable()` above). `pinned` is NOT guaranteed 0 by that
                // check under D1 — a `PIN_NO_DELETE` node also passes
                // `is_evictable()` — so this explicitly forces it to `PIN_NONE`,
                // which is the pin-erasure-on-demote gap tracked at
                // `RadixNode::is_evictable`. Preserve `last_access` so the node
                // keeps its LRU position as a KV router.
                let new_entry = PrefixEntry {
                    token_len: entry.token_len,
                    meta: PrefixMeta {
                        ref_count: AtomicU32::new(0),
                        gdn_bytes: kept_bytes,
                        // Full-wipe (mirrors `gdn_host_ids: host_freshly_spilled`
                        // below, and `old_gdn_host_ids` release): the OLD
                        // GDN-host charge is entirely replaced by the fresh
                        // host-spill share, not added to it. `kv_host_bytes`
                        // is untouched (this fn doesn't touch the KV
                        // dimension) — carried forward via
                        // `..PrefixMeta::copy_of` below.
                        gdn_host_bytes: gdn_host_bytes_new,
                        pinned: AtomicU32::new(entry.meta.pinned_after_rewrite()),
                        ..PrefixMeta::copy_of(&entry.meta)
                    },
                    block_refs: entry.block_refs.clone(),
                    gdn_slot_ids: kept_pairs.clone(),
                    page_size: entry.page_size,
                    mtp_filled: entry.mtp_filled,
                    // Offload sockets: stripping removes the GDN slots (returned to
                    // the pool). If we spilled, the snapshots now live on NVMe →
                    // record the fresh `(pos, DiskId)`s so a future hit restores
                    // them. If we did NOT spill, `gdn_disk_ids` is empty (dropped).
                    // The KV-side fields (tier / kv_disk_id / mtp_block_refs)
                    // describe the KV that STAYS — preserve them.
                    gdn_disk_ids: spilled.clone(),
                    // Wave 5: freshly host-spilled pairs (INV-G1: disjoint
                    // from `spilled`'s freshly-disk-spilled positions — a
                    // partition of `to_spill_pos`). Any host ids the OLD
                    // entry carried are dropped here (released via
                    // `old_gdn_host_ids` below) — full-wipe, mirroring this
                    // fn's existing `gdn_slot_ids: Vec::new()` treatment.
                    gdn_host_ids: host_freshly_spilled.clone(),
                    kv_disk_id: entry.kv_disk_id,
                    kv_host_id: entry.kv_host_id,
                    // D15a: kv_disk_id is unchanged (this fn only touches the
                    // GDN dimension) → carry the window index unconditionally.
                    swa_window_ids: entry.swa_window_ids.clone(),
                    mtp_block_refs: entry.mtp_block_refs.clone(),
                };
                // G-NEW-S: capture the POST-STRIP disk membership before the
                // `new_entry` move, so `fire_manifest_node` can be fired after
                // this write-lock block closes (same discipline as sites A/B/C
                // — never under the node lock, see the G-NEW-Q note below).
                let mn_args: ManifestNodeArgs = (
                    new_entry.token_len,
                    new_entry.mtp_filled,
                    new_entry.kv_disk_id,
                    new_entry.gdn_disk_ids.clone(),
                );
                node.entry = Some(Arc::new(new_entry));
                // INV-SYNC mount #3 (strip): the node no longer holds GDN slots
                // (new entry has empty gdn_slot_ids) → detach from chain (§5.5).
                // Held under the same node write lock (node → chain order).
                // WP4a: kept pinned pairs keep the node on the chain.
                if kept_pairs.is_empty() {
                    self.mamba_lru_detach(&mut node, &current);
                }
                Some((spilled, stale, mn_args))
            }
        };
        // G-NEW-Q: both the race-loser release and the success path's stale-id
        // release run OUTSIDE the node write lock (the guard above is dropped
        // by now) — `fire_disk_release` lands in `enqueue_unlink` →
        // `append_manifest`'s unconditional fsync, which is exactly what must
        // not be stacked under a radix node lock.
        let (spilled_disk_ids, stale_disk_ids, mn_args) = match swapped {
            Some(v) => v,
            None => {
                // Lost the race — the objects we FRESHLY spilled are now
                // orphaned (nothing adopted them); release them. `kept` ids
                // are NOT released: they are already-on-disk objects still
                // owned by the live entry.
                let fresh_ids: Vec<DiskId> = freshly_spilled.iter().map(|(_, d)| *d).collect();
                self.fire_disk_release(&fresh_ids);
                // Wave-5-audit-round-4 Fix 2: symmetric host-tier release —
                // `host_freshly_spilled` is the analogous freshly-host-spilled
                // batch from `maybe_spill_gdn_host_then_disk` above; on a lost
                // race it was never adopted by any entry either and must be
                // released or it orphans (same leak shape as `fresh_ids`).
                let fresh_host_ids: Vec<HostBlobId> =
                    host_freshly_spilled.iter().map(|(_, h)| *h).collect();
                self.fire_host_release(&fresh_host_ids);
                return 0;
            }
        };
        // Release the OLD entry's host-spilled GDN snapshots (see
        // `old_gdn_host_ids`'s doc above) now that the swap is durable.
        self.fire_host_release(&old_gdn_host_ids);
        let unique_ids = ids;

        // G-NEW-S fix: record the node's POST-STRIP disk membership. This was
        // the ONE entry-rewriting site in this file that mutates a node's
        // `gdn_disk_ids` — it ADOPTS the objects `maybe_spill_gdn` just wrote
        // AND DROPS the `stale` ones — yet fired no `manifest_node` hook, so
        // the durable manifest's last `NODR` tuple for this path described a
        // membership the live entry no longer has, in both directions:
        //   * ADOPT: `spilled`'s fresh ids were named by no `NODR`. On the next
        //     process start `replay_manifest` reseeds `path_refs` to 0 and only
        //     `reinsert_ondisk` re-raises it, so they got zero referents and no
        //     future `DELR` — a permanent orphan (bounded in practice only by
        //     NVMe budget eviction; `LAIATH_NVME_OFFLOAD_BUDGET_GB=0` makes it
        //     truly permanent).
        //   * DROP: `stale`'s ids get a `DELR` below, but a surviving `NODR`
        //     still named them, so `replay_manifest`'s end-of-replay
        //     `nodes.retain` dropped the WHOLE node — orphaning every OTHER id
        //     it referenced too. (The sub-case where the strip leaves the node
        //     with NO disk membership at all needs no record and gets none:
        //     `fire_manifest_node` early-returns on an all-empty tuple, and
        //     dropping such a node on replay is the CORRECT outcome — it
        //     references nothing, so nothing is orphaned.)
        // Fired BEFORE `fire_disk_release(&stale_disk_ids)` on purpose: a crash
        // between the two then leaves a valid tuple plus a still-present object
        // (a benign orphan) rather than a tuple naming a deleted object (which
        // costs the whole node on replay).
        // Gated on something having actually changed on disk, so the `NODR`
        // append's fsync only rides calls that already paid disk I/O — a strip
        // that neither spilled nor dropped anything leaves the manifest correct
        // as-is and must not pay an fsync on the GDN-pressure eviction path.
        // Runs OUTSIDE the node write lock (dropped when the block above
        // closed), same G-NEW-Q discipline as sites A/B/C. `mn_kv` may be
        // `None` here (a Resident, KV-in-GPU node with only a GDN ladder on
        // disk) — that is the same tuple shape `request_backup_node` already
        // emits on its "STAYS Resident" branch, not a new one.
        if !freshly_spilled.is_empty() || !stale_disk_ids.is_empty() {
            let (mn_token_len, mn_mtp, mn_kv, mn_gdn) = mn_args;
            self.fire_manifest_node(full_path, mn_token_len, mn_mtp, mn_kv, &mn_gdn);
        }

        // Release the slot refcounts via the hook (outside the node write
        // lock). The hook only calls `GdnStatePool::dec_ref` and never
        // re-enters the coordinator, so this is lock-safe on every path.
        if let Ok(hook) = self.gdn_release.lock() {
            if let Some(ref cb) = *hook {
                cb(&unique_ids);
            }
        }
        // Release superseded/dropped on-disk objects (pool-redesign §7.5).
        self.fire_disk_release(&stale_disk_ids);
        if old_gdn_bytes > kept_bytes {
            self.gdn_bytes
                .fetch_sub(old_gdn_bytes - kept_bytes, Ordering::Relaxed);
        }
        tracing::trace!(
            event = "radix_gdn_strip_internal",
            unique_slots = unique_ids.len(),
            gdn_bytes_freed = old_gdn_bytes - kept_bytes,
            spilled = spilled_disk_ids.len(),
            stale_released = stale_disk_ids.len(),
        );
        unique_ids.len()
    }

    /// FIX9 C5: does evicting the block-holding entry at `path` free at least
    /// one block per `frees(unique_block_ids, mtp_filled)`? A path whose entry
    /// cannot be found is kept (the evict step decides), so the filter never
    /// hides a candidate for a reason other than live-held blocks.
    fn victim_frees_a_block(
        &self,
        path: &[TokenId],
        frees: &dyn Fn(&[BlockId], bool) -> bool,
    ) -> bool {
        let Some(node) = self.find_node_at_path_no_touch(path) else {
            return true;
        };
        let node = node.read().unwrap();
        let Some(entry) = node.entry.as_ref() else {
            return true;
        };
        let mut ids: Vec<BlockId> = entry.block_refs.iter().flatten().copied().collect();
        ids.sort_unstable();
        ids.dedup();
        if ids.is_empty() || frees(&ids, entry.mtp_filled) {
            return true;
        }
        tracing::trace!(
            event = "radix_evict_skip_live_held",
            path_len = path.len(),
            n_blocks = ids.len()
        );
        false
    }

    /// Pick the LRU path that (strictly) matches the requested
    /// ResourceKind. Returns `None` when no matching candidate exists
    /// — the caller surfaces `PoolExhausted` (AD-5 fail-fast).
    ///
    /// For `AnyEvictable` the filter is "has any pool resource" (blocks
    /// or slots). A tombstone-only leaf (no entry) carries no pool
    /// resource so it is not selected by `AnyEvictable`; tombstones
    /// are reclaimed inline after the child they anchored is removed
    /// (see `reclaim_empty_tombstones`).
    ///
    /// Issue #494: the returned `bool` is `is_leaf`. `GdnSlots` may select
    /// an internal node (→ `false`), which the caller strips via
    /// `strip_gdn_from_node` instead of `remove_leaf`. `FaBlocks` and
    /// `AnyEvictable` are restricted to leaves (KV is prefix-shared), so
    /// they only ever return `true`.
    #[cfg(test)]
    fn pick_lru_path(&self, kind: ResourceKind) -> Option<(Vec<TokenId>, bool)> {
        self.pick_lru_path_opts(kind, false, &|_, _| true)
    }

    /// `pick_lru_path` with `leaf_only`: drop internal candidates. Used by the
    /// non-inline `evict_one_lru` without a disk hook and by the leaf retry in
    /// `evict_one_lru_inline` after an internal-node demote declined.
    ///
    /// `frees(unique_block_ids, mtp_filled)` is the FIX9 victim rule: an FA
    /// candidate that holds blocks is kept only if evicting it frees at least
    /// one block. Block-less candidates (host routers) are not filtered.
    fn pick_lru_path_opts(
        &self,
        kind: ResourceKind,
        leaf_only: bool,
        frees: &dyn Fn(&[BlockId], bool) -> bool,
    ) -> Option<(Vec<TokenId>, bool)> {
        // D2: lazy pin-expiry sweep. Fast-path guarded (one relaxed atomic
        // load) when nothing has ever been pinned — behavior-neutral for
        // D9 in Wave B, where no production caller pins anything yet. Once
        // Wave C adds callers, this becomes a real (small, O(map size))
        // per-eviction-attempt cost, which is expected and acceptable.
        self.expire_pins();
        let mut candidates: Vec<Candidate> = Vec::new();
        // (count, max token_len) of pinned leaves the collector passed over:
        // a pinned leaf fails `is_evictable()` and is never a candidate, so
        // the policy loop's `Protected` branch below does not see it.
        let mut pinned_leaf_skips = (0u64, 0usize);
        self.collect_evictable_leaves(&self.root, &[], &mut candidates, &mut pinned_leaf_skips);
        if candidates.is_empty() {
            if pinned_leaf_skips.0 > 0 {
                self.note_evict_pinned_skips(kind, pinned_leaf_skips.0, pinned_leaf_skips.1, false);
            }
            return None;
        }
        // Filter to matching candidates by kind. Internal-node candidates
        // (is_leaf=false) carry only GDN slots, so they are reachable only
        // through the GdnSlots filter — FaBlocks/AnyEvictable require a leaf.
        let disk_hook = self.has_kv_spill_hook();
        let matching: Vec<&Candidate> = candidates
            .iter()
            .filter(|c| !c.gdn_pin_held)
            .filter(|c| !leaf_only || c.is_leaf)
            .filter(|c| match kind {
                // W1-wedge fix: FaBlocks may now select an INTERNAL node that
                // holds KV blocks — demoted via `demote_internal_kv_to_disk`
                // (node survives as a KV-on-disk router). `collect_evictable_
                // leaves` only sets an INTERNAL candidate's `has_blocks=true`
                // when a KV spill hook (disk or host) is installed, so with
                // neither hook internal nodes still have `has_blocks=false` and
                // this stays leaf-only (old behavior, cascade-reclaim intact).
                // Leaves are still preferred by LRU age; internal KV is reached
                // only when it's the remaining reclaimable KV (multi-turn after
                // descendant leaves demoted).
                ResourceKind::FaBlocks => {
                    c.has_blocks && self.victim_frees_a_block(&c.path, frees)
                }
                ResourceKind::GdnSlots => c.has_slots,
                // AnyEvictable keeps its leaf-only contract for GDN slots
                // (internal GDN strip is GdnSlots-pressure's job, #494), and
                // only additionally reaches internal KV via the hook-gated
                // `has_blocks` (same wedge fix as FaBlocks). Disk hook only:
                // the host-hook widening of `has_blocks` is for FaBlocks.
                ResourceKind::AnyEvictable => {
                    (c.has_blocks && (c.is_leaf || disk_hook)) || (c.is_leaf && c.has_slots)
                }
            })
            .collect();
        if matching.is_empty() {
            if pinned_leaf_skips.0 > 0 {
                self.note_evict_pinned_skips(
                    kind,
                    pinned_leaf_skips.0,
                    pinned_leaf_skips.1,
                    false,
                );
            }
            return None;
        }
        // Pick the winner via the injectable KV eviction policy (D5), then
        // D12 lexicographic ordering on top of the policy's per-candidate
        // score:
        //   1. class      — a non-immune candidate always displaces a
        //                    currently-held immune "best", regardless of
        //                    score. Immunity (D12/§3.4 of the design doc)
        //                    is a LAST-RESORT class, not a per-comparison
        //                    score modifier or an absolute veto: if every
        //                    evictable candidate is immune, the best immune
        //                    one is still selected so the eviction loop
        //                    always makes forward progress.
        //   2. score       — higher wins (strict `>`), matching D5.
        //   3. session_ref — lower wins ties on score (strict `<`). This is
        //      WEAKER than §6 OQ-1's resolution text, which describes
        //      session_ref mirroring SGLang's `(ref>0, ref, base_priority)`
        //      ordering (ref hoisted ABOVE score). As landed, session_ref
        //      only breaks EXACT score ties, so it is inert whenever ages
        //      differ. Deliberate: user-confirmed choice (lower blast radius
        //      if wrong; score-first matches the doc's literal wording) over
        //      re-deriving SGLang's stronger ordering. Both are D9-neutral
        //      at all-zero `session_ref`, so no test distinguishes them.
        //   4. first-encountered wins ties on both score and session_ref
        //      (pre-existing tie-break, preserved).
        let now = self.clock.load(Ordering::Relaxed);
        let mut best: Option<(&Candidate, f64, bool)> = None; // (candidate, score, immune)
        let (mut skipped_pinned, mut skipped_tokens_max) = pinned_leaf_skips;
        for c in matching.iter().copied() {
            let ec = crate::eviction_policy::EvictCandidate {
                now,
                last_access: c.ts,
                hit_count: c.hits,
                depth: 0.0,
                restored_at: 0,
                pinned: c.pinned,
                // Wave 1: no host tier producer yet — every caller passes
                // Resident (byte-identical scoring, ADR §7.3).
                tier: Tier::Resident,
            };
            let score = match self.kv_evict_policy.decide(&ec) {
                crate::eviction_policy::EvictDecision::Protected => {
                    if c.pinned {
                        skipped_pinned += 1;
                        skipped_tokens_max = skipped_tokens_max.max(c.token_len);
                    }
                    continue;
                }
                crate::eviction_policy::EvictDecision::Evict(s) => s,
            };
            let immune = priority_immune(c.priority, c.token_len);
            match &best {
                None => best = Some((c, score, immune)),
                // placement_hints: p2-protected candidates are a leading
                // last-resort class, ahead of immunity and score.
                Some((best_c, _, _)) if best_c.protected && !c.protected => {
                    best = Some((c, score, immune));
                }
                Some((best_c, _, _)) if !best_c.protected && c.protected => {}
                // A non-immune candidate always displaces a held immune
                // best, regardless of score (class beats score).
                Some((_, _, best_immune)) if *best_immune && !immune => {
                    best = Some((c, score, immune));
                }
                // Never let an immune candidate displace a non-immune best.
                Some((_, _, best_immune)) if !*best_immune && immune => {}
                // Same class: fall back to score, then session_ref.
                Some((_, best_score, _)) if score > *best_score => {
                    best = Some((c, score, immune));
                }
                Some((best_c, best_score, _))
                    if score == *best_score && c.session_ref < best_c.session_ref =>
                {
                    best = Some((c, score, immune));
                }
                _ => {}
            }
        }
        if skipped_pinned > 0 {
            self.note_evict_pinned_skips(kind, skipped_pinned, skipped_tokens_max, best.is_some());
        }
        let best = best?.0;
        Some((best.path.clone(), best.is_leaf))
    }

    /// Log-only: count pinned candidates an eviction pick passed over and
    /// emit one `radix_evict_skip_pinned` TRACE line. Changes no decision.
    fn note_evict_pinned_skips(
        &self,
        kind: ResourceKind,
        skipped: u64,
        skipped_tokens_max: usize,
        picked: bool,
    ) {
        self.evict_pinned_skips.fetch_add(skipped, Ordering::Relaxed);
        tracing::trace!(
            event = "radix_evict_skip_pinned",
            kind = ?kind,
            skipped,
            skipped_tokens_max,
            picked,
            pinned_bytes = self.pinned_bytes(),
            budget = self.pin_budget(),
        );
    }

    /// FR-4 reactive eviction — in-line variant for callers holding a
    /// pool lock (the coordinator-layer retry wrapper).
    ///
    /// Unlike `evict_one_lru`, this variant suppresses
    /// `block_release_hook` (which re-enters `coord.lock()` and would
    /// deadlock when the caller already holds the coord guard — see
    /// `.laiath/tasks/05-13-radix-fr4-reactive-eviction/design.md` AD-1).
    /// Instead it returns the evicted entry's BlockIds in an
    /// `EvictedEntry`, which the caller frees against its own pool
    /// under its already-held lock.
    ///
    /// `gdn_release_hook` **is** fired here (2026-05-14 fix): it only
    /// calls `GdnStatePool::dec_ref` and does not touch coord locks,
    /// so it is safe to invoke on the inline path. Without this the
    /// FA-pressure eviction of a mixed-resource leaf would silently
    /// leak its GDN slots. The returned `EvictedEntry.gdn_slots` is
    /// therefore observability-only — callers MUST NOT release them
    /// a second time.
    ///
    /// Tombstone cascade-to-parent is preserved.
    ///
    /// Returns `None` iff no victim remains (empty tree, all candidates
    /// locked/pinned, or every demote and fallback declined) — the caller should surface
    /// `PoolExhausted`.
    ///
    /// ADR `docs/architecture/adr-host-kv-tier.md` F-3 fix (RESOLVED): the
    /// leaf branch below now tries the host tier
    /// (`demote_leaf_kv_to_host_inline`) BEFORE the disk tier
    /// (`demote_leaf_kv_to_disk_inline`) via an `or_else` chain — this is
    /// THE production KV-pressure path (`alloc_n_with_evict` → here), so
    /// wiring the host attempt here is what makes T1 host-RAM offload
    /// actually fire under real serving pressure (previously only the
    /// explicit `demote_session`/`drain_pending_cleanup` verbs in
    /// `cache_session_verbs.rs` reached the host tier). Falls straight
    /// through to disk when the host hook is unset / the entry doesn't
    /// qualify / the L4 store declines — every caller that never wires the
    /// host hook is byte-identical to pre-fix behavior.
    ///
    /// The internal-node branch (`!is_leaf`, below) tries the host tier
    /// (`demote_internal_kv_to_host_inline`) then disk. Internal KV is an FA
    /// candidate when either hook is installed. On a decline, FA pressure
    /// falls back, in order, to: host demote, disk demote, the capped
    /// `reclaim_lru_host_router_inline` (frees host budget so the next pick
    /// can demote this node; skipped when the node can never fit the host
    /// store), the LRU leaf, and last the node's own entry (drop: the node
    /// stays as an entry-less router), so a declined internal node does not
    /// end the caller's loop while it holds GPU blocks. The reclaim demotes a
    /// host leaf to disk (T3, keeping it) before it deletes one, and is capped
    /// per declined node: the host bytes it freed for that node since the last
    /// GPU-freeing eviction stay below twice the node's `kv_bytes`
    /// (`host_reclaim_credit`). A host router is reclaimed
    /// only there, while a GPU-resident internal victim exists: with no
    /// candidate left this returns `None` and drops no host cache, because a
    /// router holds no pool blocks (`enforce_kv_reserve` must not drain the
    /// host tier for nothing).
    pub fn evict_one_lru_inline(&self, kind: ResourceKind) -> Option<EvictedEntry> {
        self.evict_one_lru_inline_freeing(kind, &|_, _| true)
    }

    /// FIX9 C5 victim rule: `frees(unique_block_ids, mtp_filled)` must hold
    /// for an FA-block candidate to be picked (both the first pick and the
    /// declined-fallback leaf retry). A candidate that fails it is skipped,
    /// so it is neither demoted nor flipped to HostResident.
    pub fn evict_one_lru_inline_freeing(
        &self,
        kind: ResourceKind,
        frees: &dyn Fn(&[BlockId], bool) -> bool,
    ) -> Option<EvictedEntry> {
        let (path_tokens, is_leaf) = self.pick_lru_path_opts(kind, false, frees)?;
        // W1-wedge fix: an INTERNAL node may be selected for FA pressure when it
        // holds KV blocks unreachable via leaves (multi-turn, descendant leaves
        // already demoted). Demote its KV to host, else disk (the node survives
        // as a KV-offloaded router with children + GDN intact). It must NOT go
        // through remove_leaf_inline (it has children). On decline, see the
        // fallback below.
        if !is_leaf {
            // Host-then-disk (ADR `docs/architecture/adr-host-kv-tier.md`
            // §8 Wave 3's F-3 fix deferred this "internal-node case remains
            // open" — now closed): mirror the leaf branch's `.or_else(...)`
            // chain below, trying the host-tier internal-node core first
            // and falling through to the disk-tier internal-node core
            // unchanged when the host hook is unset / the node doesn't
            // qualify / the L4 store declines.
            let demote = self
                .demote_internal_kv_to_host_inline(&path_tokens)
                .or_else(|| self.demote_internal_kv_to_disk_inline(&path_tokens));
            if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
                eprintln!(
                    "[laiath/offload] kv_evict_inline_INTERNAL path_len={} demoted={}",
                    path_tokens.len(),
                    demote.is_some(),
                );
            }
            if demote.is_some() {
                self.evictions.fetch_add(1, Ordering::Relaxed);
                tracing::trace!(
                    event = "radix_evict_one_lru",
                    kind = ?kind,
                    path = "inline_internal_demote",
                    len = path_tokens.len(),
                    pin_held = false,
                );
                self.reset_host_reclaim_credit(&demote);
                return demote;
            }
            // Declined (host budget full, disk store declined, ...): returning
            // None here would end the caller's loop while other victims
            // remain. Free host budget by reclaiming a KV-less host router
            // (the next pick retries this node), else evict the LRU leaf
            // (disk-only boxes too: the leaf is demoted or deleted). FaBlocks
            // only: other kinds keep the old decline -> None.
            if !matches!(kind, ResourceKind::FaBlocks) {
                return None;
            }
            // Cap: host bytes freed for this declined node since the last
            // GPU-freeing eviction stay below twice its `kv_bytes`.
            // A node whose KV cannot fit the empty host store (`kv_bytes` is a
            // lower bound of its blob) gets no reclaim: need = 0.
            let budget = self.host_kv_budget_bytes.load(Ordering::Relaxed);
            let need = self.find_node_at_path_no_touch(&path_tokens).map_or(0, |n| {
                let n = n.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                n.entry.as_ref().map_or(0, |e| {
                    if budget != 0 && e.meta.kv_bytes > budget {
                        0
                    } else {
                        2 * e.meta.kv_bytes
                    }
                })
            });
            let spent = {
                let mut c = self.host_reclaim_credit.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                match &*c {
                    Some((p, b)) if *p == path_tokens => *b,
                    _ => {
                        *c = Some((path_tokens.clone(), 0));
                        0
                    }
                }
            };
            if spent < need {
                if let Some((e, freed)) = self.reclaim_lru_host_router_inline(kind) {
                    if let Some((_, b)) = self.host_reclaim_credit.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_mut() {
                        *b += freed.max(1);
                    }
                    return Some(e);
                }
            }
            let mut out = self
                .pick_lru_path_opts(kind, true, frees)
                .and_then(|(leaf_path, _)| self.evict_leaf_path_inline(kind, &leaf_path));
            if out.is_none() {
                // Host and disk declined and no leaf is left: the tier rule's
                // last step, delete this node's own entry (frees its GPU
                // blocks; the node stays as an entry-less router). A locked
                // or pinned node is not dropped.
                out = self.remove_entry_inline(&path_tokens, true);
                if out.is_some() {
                    if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
                        eprintln!(
                            "[laiath/offload] kv_evict_inline_INTERNAL_DROP path_len={}",
                            path_tokens.len(),
                        );
                    }
                    tracing::trace!(event = "radix_internal_kv_drop", path_len = path_tokens.len());
                }
            }
            self.reset_host_reclaim_credit(&out);
            return out;
        }
        let out = self.evict_leaf_path_inline(kind, &path_tokens);
        self.reset_host_reclaim_credit(&out);
        out
    }

    /// Clear the host-reclaim credit after an eviction that freed GPU blocks;
    /// a `None` or block-less result leaves it unchanged.
    fn reset_host_reclaim_credit(&self, out: &Option<EvictedEntry>) {
        if out.as_ref().is_some_and(|e| !e.block_ids.is_empty()) {
            *self.host_reclaim_credit.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        }
    }

    /// FA-pressure fallback for the host tier: free host budget from an
    /// evictable, unpinned `HostResident` leaf (no GPU blocks). It first tries
    /// the HostResident->OnDisk demote (T3, `demote_coldest_host_kv_to_disk`);
    /// only when that declines does it delete the leaf chosen by
    /// `kv_evict_policy`, in the D12 order of `pick_lru_path_opts` (non-protected
    /// before protected, non-immune before immune, higher score, lower
    /// `session_ref`). The delete lets a parent holding resident KV become a
    /// leaf; the T3 branch keeps the OnDisk child and only frees host budget.
    /// Returns the entry (empty `block_ids`; the caller's loop continues)
    /// and the host bytes freed, or `None` for other kinds, without a host
    /// hook, or when no such leaf exists.
    fn reclaim_lru_host_router_inline(
        &self,
        kind: ResourceKind,
    ) -> Option<(EvictedEntry, usize)> {
        if !matches!(kind, ResourceKind::FaBlocks) || !self.has_kv_host_spill_hook() {
            return None;
        }
        // The collector drops each child guard before recursing (no reentrant
        // read lock on one node).
        let mut cands: Vec<Candidate> = Vec::new();
        self.collect_host_resident_kv_leaves(&self.root, &[], &mut cands, false);
        let now = self.clock.load(Ordering::Relaxed);
        // D12 order as `pick_lru_path_opts`: non-protected before protected,
        // non-immune before immune, then higher policy score, then lower
        // `session_ref` on equal score, then first encountered.
        let mut best: Option<(&Candidate, bool, f64)> = None; // (candidate, immune, score)
        for c in &cands {
            if c.pinned {
                continue;
            }
            let ec = crate::eviction_policy::EvictCandidate {
                now,
                last_access: c.ts,
                hit_count: c.hits,
                depth: 0.0,
                restored_at: 0,
                pinned: c.pinned,
                tier: Tier::HostResident,
            };
            let score = match self.kv_evict_policy.decide(&ec) {
                crate::eviction_policy::EvictDecision::Protected => continue,
                crate::eviction_policy::EvictDecision::Evict(s) => s,
            };
            let immune = priority_immune(c.priority, c.token_len);
            let better = match &best {
                None => true,
                Some((bc, bi, bs)) => {
                    (bc.protected && !c.protected)
                        || (bc.protected == c.protected
                            && ((*bi && !immune)
                                || (*bi == immune
                                    && (score > *bs
                                        || (score == *bs && c.session_ref < bc.session_ref)))))
                }
            };
            if better {
                best = Some((c, immune, score));
            }
        }
        let path = best?.0.path.clone();
        // Demote before delete: host -> disk (T3) when it can absorb the blob.
        if let Some(moved) = self.demote_coldest_host_kv_to_disk_freed() {
            if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
                eprintln!("[laiath/offload] kv_evict_inline_HOST_ROUTER_T3 moved_bytes={moved}");
            }
            tracing::trace!(event = "radix_host_router_reclaim_t3", moved_bytes = moved);
            self.evictions.fetch_add(1, Ordering::Relaxed);
            let out = EvictedEntry {
                block_ids: Vec::new(),
                gdn_slots: Vec::new(),
                mtp_filled: false,
            };
            return Some((out, moved));
        }
        if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
            eprintln!("[laiath/offload] kv_evict_inline_HOST_ROUTER path_len={}", path.len());
        }
        tracing::trace!(event = "radix_host_router_reclaim", path_len = path.len());
        // Host bytes this delete frees, read before the entry is taken.
        let host_bytes = self.find_node_at_path_no_touch(&path).map_or(0, |n| {
            let n = n.read().unwrap();
            n.entry
                .as_ref()
                .map_or(0, |e| e.meta.kv_host_bytes + e.meta.gdn_host_bytes)
        });
        self.remove_leaf_inline(&path).map(|e| (e, host_bytes))
    }

    /// Leaf branch of `evict_one_lru_inline`: demote to host, else disk,
    /// else delete.
    fn evict_leaf_path_inline(
        &self,
        kind: ResourceKind,
        path_tokens: &[TokenId],
    ) -> Option<EvictedEntry> {
        // NVMe offload (pool-redesign §5.2): try to DEMOTE this leaf's KV to
        // disk first (keep the node as a tier=OnDisk router → future hit
        // restores in 90ms vs cold 42.1s). The inline variant returns the freed
        // blocks for the caller to free under its own coord lock (no
        // block_release re-entry). On decline (no hook / ineligible / spill
        // failed) fall through to delete. This is THE production KV-pressure
        // path (alloc_n_with_evict → here), so wiring demote here is what makes
        // KV offload actually fire in serving.
        //
        // WP4b: a leaf holding a live GDN-pinned pair is NEVER offered to a
        // demote (a disk demote rewrites the entry and drops the pinned
        // slot); it goes to `remove_leaf_inline`, which retains the pinned
        // prefix and frees the rest.
        let pin_held = self.leaf_holds_gdn_pin(path_tokens);
        let demote = if pin_held {
            None
        } else {
            self.demote_leaf_kv_to_host_inline(path_tokens)
                .or_else(|| self.demote_leaf_kv_to_disk_inline(path_tokens))
        };
        if laiath_diag::diag_env!("LAIATH_OFFLOAD_TIMING").is_ok() {
            eprintln!(
                "[laiath/offload] kv_evict_inline_host_or_disk path_len={} demoted={} (else delete)",
                path_tokens.len(),
                demote.is_some(),
            );
        }
        if let Some(demoted) = demote {
            self.evictions.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(
                event = "radix_evict_one_lru",
                kind = ?kind,
                path = "inline_demote",
                len = path_tokens.len(),
                pin_held,
            );
            return Some(demoted);
        }
        let removed = self.remove_leaf_inline(path_tokens);
        if removed.is_some() {
            tracing::trace!(
                event = "radix_evict_one_lru",
                kind = ?kind,
                path = "inline_remove",
                len = path_tokens.len(),
                pin_held,
            );
        }
        removed
    }

    /// Variant of `remove_leaf` that returns the evicted data for the
    /// caller to release against its own pool (no hook invocation).
    /// Still cascades tombstone reclamation.
    fn remove_leaf_inline(&self, full_path: &[TokenId]) -> Option<EvictedEntry> {
        self.remove_entry_inline(full_path, false)
    }

    /// Body of `remove_leaf_inline`; with `allow_internal` an internal node's
    /// own entry is taken too (the node stays attached while it has children,
    /// see `detach_child_if_still_reclaimable`).
    fn remove_entry_inline(
        &self,
        full_path: &[TokenId],
        allow_internal: bool,
    ) -> Option<EvictedEntry> {
        let mut current = self.root.clone();
        let mut parent_ref: Option<Arc<RwLock<RadixNode>>> = None;
        let mut parent_child_key: TokenId = 0;
        let mut remaining = full_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                node.children.get(&first).cloned()
            };
            let child = child?;
            let edge_len = {
                let child_node = child.read().unwrap_or_else(std::sync::PoisonError::into_inner);
                child_node.tokens.len()
            };
            parent_ref = Some(current.clone());
            parent_child_key = first;
            remaining = &remaining[edge_len..];
            current = child;
        }
        // G-NEW-Q ROUND 6 fix: promote this to a WRITE lock and `take()`
        // the entry out from under it — eliminating (not guarding) the
        // window, same pattern as round 5's `insert` fix. The read-lock
        // snapshot this replaced left `node.entry` published (untouched)
        // while the gdn/disk release hooks ran unlocked below, so a
        // concurrent reader could observe and act on an entry whose
        // resources were already back in their pools — and because
        // `node.entry` was never cleared, the round 3-4 `Arc::ptr_eq`
        // guards at sites A-D never fire here (the entry never gets
        // swapped, only released, so it never fails an identity check).
        // Only the eligibility check + take are cheap/O(1) and belong
        // under the lock; the expensive dedup + hook fires below must
        // stay outside it (as at every other site in this file — they
        // can re-enter the coord mutex / fsync).
        let (freed, kv, gdn, entry_for_demote, pinned_pos) = {
            let mut node = current.write().unwrap_or_else(std::sync::PoisonError::into_inner);
            if (!allow_internal && !node.is_leaf()) || !node.is_evictable() {
                return None;
            }
            // WP4b: pinned positions of the entry being taken. P == N (the
            // path is itself a live pinned prefix) is never removed; else
            // the pins are marked `retaining` in the SAME write-lock hold as
            // the take (node -> leaf order), so a concurrent count never
            // sees them vanish mid-carve.
            let pinned_pos = match node.entry.as_ref() {
                Some(e) => self.pinned_positions_of_entry(full_path, e),
                None => Vec::new(),
            };
            if pinned_pos.last().is_some_and(|p| *p >= full_path.len()) {
                return None;
            }
            for p in &pinned_pos {
                self.gdn_pin_mark_retaining(&full_path[..*p], true);
            }
            let e = node.entry.as_ref();
            let freed = e.map_or(0, |e| e.byte_size());
            let kv = e.map_or(0, |e| e.meta.kv_bytes);
            let gdn = e.map_or(0, |e| e.meta.gdn_bytes);
            let entry_for_demote = node.entry.take();
            // INV-SYNC (G-NEW-U follow-up): chain membership is a function
            // of `entry` alone (`in_mamba_lru == entry present && gdn
            // non-empty`), independent of whether the node stays attached
            // to the tree. Clear it here, unconditionally, in the same
            // write-lock hold as the `take()` — do NOT defer this to
            // `detach_child_if_still_reclaimable`, which only runs (and
            // only clears the chain) when the LATER parent-detach also
            // succeeds. Deferring it left a window where a declined detach
            // (identity mismatch / try_write contention) kept
            // `in_mamba_lru == true` on an entry-less node, a real
            // INV-SYNC violation independent of tree attachment.
            self.mamba_lru_detach(&mut node, &current);
            drop(node);
            (freed, kv, gdn, entry_for_demote, pinned_pos)
        };
        // WP4b: carve the pinned prefix (owned by the retained entry from
        // here) out of the released set. `None` = nothing pinned.
        let carve = match entry_for_demote.as_ref() {
            Some(entry) if !pinned_pos.is_empty() => {
                self.carve_pinned_prefix(full_path, entry, &pinned_pos)
            }
            _ => None,
        };
        // Collect released resources from the entry. `block_release_hook`
        // is suppressed (deadlock-avoidance — caller frees block_ids
        // manually). `gdn_release_hook` IS fired: it does not acquire
        // coord locks, so it is safe on this path, and without it
        // mixed-resource leaves silently leak their GDN slots.
        let mut out = EvictedEntry {
            block_ids: Vec::new(),
            gdn_slots: Vec::new(),
            mtp_filled: false,
        };
        if let Some(ref entry) = entry_for_demote {
            let mut unique_ids: std::collections::HashSet<BlockId> = entry
                .block_refs
                .iter()
                .flat_map(|layer| layer.iter().copied())
                .collect();
            if let Some(c) = carve.as_ref() {
                unique_ids.retain(|id| !c.kept_ids.contains(id));
            }
            out.block_ids = unique_ids.into_iter().collect();
            // G-NEW-P FIX (2026-09-16): event-gated free (REVISED DESIGN
            // principle 3), same rationale as `remove_leaf` — but note the
            // free happens in the CALLER (these ids are handed back for it
            // to free under its own coord lock), so the wait must complete
            // before this function returns them. Waiting here is exactly
            // what `demote_leaf_kv_to_disk_core`'s inline path already does
            // for a fresh spill ("the gate returns only once the writer is
            // done"), so the coord-held caller already tolerates it.
            if !out.block_ids.is_empty() {
                if let Some(kv_d) = entry.kv_disk_id {
                    self.fire_kv_spill_wait(kv_d);
                }
            }
            // Dedupe gdn_slot_ids. One logical slot may appear at
            // multiple snapshot positions; hook callers dec_ref once
            // per id forwarded, so duplicates would prematurely
            // release a still-live slot. Symmetric with `remove_leaf`.
            {
                let mut seen: std::collections::HashSet<u32> =
                    std::collections::HashSet::new();
                let mut ids: Vec<GdnSlotId> = Vec::new();
                for (_, s) in entry.gdn_slot_ids.iter() {
                    if carve.as_ref().is_some_and(|c| c.kept_slots.contains(&s.0)) {
                        continue;
                    }
                    if seen.insert(s.0) {
                        ids.push(*s);
                    }
                }
                out.gdn_slots = ids;
            }
            out.mtp_filled = entry.mtp_filled;

            // Fire gdn_release_hook (symmetric with the hook-firing
            // `remove_leaf` path). Observability-only from the caller's
            // perspective — the hook has decremented refcounts already.
            if !out.gdn_slots.is_empty() {
                if let Ok(hook) = self.gdn_release.lock() {
                    if let Some(ref cb) = *hook {
                        cb(&out.gdn_slots);
                        tracing::trace!(
                            event = "radix_gdn_release",
                            unique_slots = out.gdn_slots.len(),
                            raw_slot_count = entry.gdn_slot_ids.len(),
                            path = "inline",
                        );
                    }
                }
            }
            // NVMe offload (pool-redesign §7.5): release on-disk objects the
            // dropping entry named (GDN snapshots + KV) or they orphan.
            let mut disk_ids: Vec<DiskId> =
                entry.gdn_disk_ids.iter().map(|(_, d)| *d).collect();
            if let Some(kv_d) = entry.kv_disk_id {
                disk_ids.push(kv_d);
            }
            self.fire_disk_release(&disk_ids);
            // Wave-3-audit Gap 1 / Wave-5-audit-round-4 Fix 1: host tier
            // sibling of the disk release just above — a `HostResident`
            // entry's `kv_host_id` AND any `gdn_host_ids` are dropping
            // wholesale here too; both must be released on this path via the
            // `host_ids_of_entry` choke point.
            self.fire_host_release(&host_ids_of_entry(entry));
        }
        // INV-SYNC mount #4 (remove_leaf_inline): chain-detach already
        // happened unconditionally above, in the same write-lock hold as
        // `entry.take()` — it does NOT wait on the parent-detach below,
        // which can decline (G-NEW-U follow-up).
        //
        // Detach from parent, but only if the child there is STILL the exact
        // node we just examined AND still reclaimable — a concurrent
        // `insert` may have re-finalized it in place between the `take()`
        // above and here (G-NEW-U).
        if let Some(p) = parent_ref {
            self.detach_child_if_still_reclaimable(&p, parent_child_key, &current);
        }
        if freed > 0 {
            // Issue #520 metric #9 (T-02) — the pool-pressure inline
            // path is the production-regime evict path; counting only
            // `remove_leaf` would undercount here. Tombstone reclaim
            // (freed == 0) is excluded.
            self.evictions.fetch_add(1, Ordering::Relaxed);
            self.total_bytes.fetch_sub(freed, Ordering::Relaxed);
            self.kv_bytes.fetch_sub(kv, Ordering::Relaxed);
            self.gdn_bytes.fetch_sub(gdn, Ordering::Relaxed);
        }
        self.reclaim_empty_tombstones(full_path);
        // WP4b (RT-54): re-insert the retained pinned prefix AFTER the parent
        // detach + tombstone reclaim (so its edge split cannot make the
        // detach decline). `insert_if_absent` never overwrites, so it is
        // safe under the coord guard.
        if let Some(c) = carve {
            let positions = c.positions.clone();
            let kept_slots: Vec<GdnSlotId> = c.kept_slot_list.clone();
            let kept_block_list: Vec<BlockId> = c.kept_ids.iter().copied().collect();
            let pos = c.prefix_len;
            let freed_blocks = out.block_ids.len();
            match self.insert_if_absent(&full_path[..pos], c.retained) {
                Ok(()) => {
                    self.gdn_pin_finish_retain(full_path, &positions, |_| true);
                    tracing::debug!(
                        event = "gdn_pin_kv_retain",
                        pos,
                        freed_blocks,
                        outcome = "retained",
                    );
                }
                Err(_existing) => {
                    // An entry already holds tokens[..P]: the retained refs go
                    // back to the released set (same call).
                    if !kept_slots.is_empty() {
                        if let Ok(hook) = self.gdn_release.lock() {
                            if let Some(ref cb) = *hook {
                                cb(&kept_slots);
                            }
                        }
                    }
                    out.gdn_slots.extend(kept_slots.iter().copied());
                    out.block_ids.extend(kept_block_list);
                    self.gdn_pin_finish_retain(full_path, &positions, |prefix| {
                        self.gdn_pin_live_in_tree(prefix)
                    });
                    tracing::debug!(
                        event = "gdn_pin_kv_retain",
                        pos,
                        freed_blocks = out.block_ids.len(),
                        outcome = "exists",
                    );
                }
            }
        } else if !pinned_pos.is_empty() {
            self.gdn_pin_finish_retain(full_path, &pinned_pos, |prefix| {
                self.gdn_pin_live_in_tree(prefix)
            });
        }
        Some(out)
    }

    fn collect_evictable_leaves(
        &self,
        node_ref: &Arc<RwLock<RadixNode>>,
        path: &[TokenId],
        out: &mut Vec<Candidate>,
        pinned_leaf_skips: &mut (u64, usize),
    ) {
        // Holding the parent's read lock across this recursive descent into
        // child read locks is a SANCTIONED, latency-only cost under the
        // INV-NODE-ORDER invariant (G-NEW-Y, see `split_node`'s doc comment)
        // — not a correctness issue. Do not "fix" this by dropping the
        // parent lock before descending; that would just reintroduce a
        // different race, and flipping `split_node` back to child-then-
        // parent to "match" would reopen the deadlock this fn's ordering
        // now avoids.
        let node = node_ref.read().unwrap();
        for child_ref in node.children.values() {
            let child = child_ref.read().unwrap();
            let mut child_path = path.to_vec();
            child_path.extend_from_slice(&child.tokens);

            if child.is_leaf() && !child.is_evictable() {
                // Log-only: a pinned leaf is never a candidate; record it so
                // the caller can report the skip (no effect on `out`).
                if let Some(e) = child.entry.as_ref().filter(|e| e.meta.is_pinned_at_all()) {
                    pinned_leaf_skips.0 += 1;
                    pinned_leaf_skips.1 = pinned_leaf_skips.1.max(e.token_len);
                }
            }
            if child.is_leaf() && child.is_evictable() {
                let ts = child.last_access.load(Ordering::Relaxed);
                let (has_blocks, has_slots) = match child.entry.as_ref() {
                    Some(e) => (
                        !e.block_refs.is_empty()
                            && e.block_refs.iter().any(|l| !l.is_empty()),
                        !e.gdn_slot_ids.is_empty(),
                    ),
                    // Tombstone leaf: no entry, no pool resource. Still a
                    // candidate so remove_leaf can reclaim the tree slot,
                    // but signals false for both resource filters so
                    // evict_one_lru returns false (AD-5).
                    None => (false, false),
                };
                let leaf_pin_held = child
                    .entry
                    .as_ref()
                    .is_some_and(|e| self.entry_pinned_at_len(&child_path, e));
                out.push(Candidate {
                    ts,
                    path: child_path,
                    has_blocks,
                    has_slots,
                    is_leaf: true,
                    hits: child.hit_count.load(Ordering::Relaxed),
                    pinned: child
                        .entry
                        .as_ref()
                        .is_some_and(|e| e.meta.is_pinned_at_all()),
                    token_len: child.entry.as_ref().map(|e| e.token_len).unwrap_or(0),
                    priority: child
                        .entry
                        .as_ref()
                        .map(|e| e.meta.priority.load(Ordering::Relaxed))
                        .unwrap_or(0),
                    session_ref: child
                        .entry
                        .as_ref()
                        .map(|e| e.meta.session_ref.load(Ordering::Relaxed))
                        .unwrap_or(0),
                    protected: child.entry.as_ref().is_some_and(|e| {
                        e.meta.hint_p2_refs.load(Ordering::Relaxed) > 0
                    }),
                    // P == N: the leaf is the pinned prefix itself.
                    gdn_pin_held: leaf_pin_held,
                });
            } else if !child.is_leaf() {
                // Issue #494: an INTERNAL node (has children) that itself
                // holds GDN snapshots is a candidate for GDN-only stripping.
                // Multi-turn conversations stack inc_ref'd GDN slots on
                // shared-prefix internal nodes (state.rs C2-fix); leaf-only
                // eviction can never release those, so a full pool livelocks.
                // We expose such a node as a `has_slots`-only, `is_leaf=false`
                // candidate. `has_blocks=false` keeps FA/Any eviction strictly
                // leaf-based (KV is prefix-shared; the node stays as a KV
                // router after its GDN dimension is stripped). The node must
                // be evictable (lock_ref==0, entry ref_count==0, not
                // GPU-pinned — D1: `PIN_NO_DELETE` does not veto a strip)
                // — never strip a slot an in-flight request may fork.
                // §6.2 locked-but-Backed GPU-free (option B): a node LOCKED by
                // the current match (lock_ref>0 — it is an ancestor on the
                // active match path) normally can't be evicted. But under a
                // small KV pool a long multi-turn nested chain locks the WHOLE
                // history (tree_evictable=0), so the current turn's KV restore
                // can't find free blocks → PoolExhausted (NodeBB turn 7). When
                // such a locked node is `Tier::Backed` its KV is ALREADY on disk,
                // so freeing its GPU copy is the cheap Backed→OnDisk demote with
                // NO re-spill and NO data loss: the lock only marks "on the match
                // path", and the lock-holder forks from ITS OWN (restored) entry,
                // not these ancestors' resident KV. `demote_internal_kv_to_disk`
                // refcount-frees, so any block actually shared into the active
                // session survives; only uniquely-held GPU copies free. Gated on
                // the spill hook (offload) + Backed tier (disk copy exists).
                // A pinned node is not offered: the demote core refuses it
                // (`still_ok`), and a declined internal winner ends the
                // caller's alloc loop before the other victims are tried.
                let locked_backed_kv = !child.is_evictable()
                    && self.has_kv_spill_hook()
                    && child.entry.as_ref().is_some_and(|e| {
                        e.meta.tier == Tier::Backed
                            && !e.meta.is_pinned_at_all()
                            && e.kv_disk_id.is_some()
                            && !e.block_refs.is_empty()
                            && e.block_refs.iter().any(|l| !l.is_empty())
                    });
                if locked_backed_kv {
                    let ts = child.last_access.load(Ordering::Relaxed);
                    out.push(Candidate {
                        ts,
                        path: child_path.clone(),
                        has_blocks: true,
                        has_slots: false, // GDN slots stay (lock-holder may fork)
                        is_leaf: false,
                        hits: child.hit_count.load(Ordering::Relaxed),
                        pinned: child
                            .entry
                            .as_ref()
                            .is_some_and(|e| e.meta.is_pinned_at_all()),
                        token_len: child.entry.as_ref().map(|e| e.token_len).unwrap_or(0),
                        priority: child
                            .entry
                            .as_ref()
                            .map(|e| e.meta.priority.load(Ordering::Relaxed))
                            .unwrap_or(0),
                        session_ref: child
                            .entry
                            .as_ref()
                            .map(|e| e.meta.session_ref.load(Ordering::Relaxed))
                            .unwrap_or(0),
                        protected: child.entry.as_ref().is_some_and(|e| {
                            e.meta.hint_p2_refs.load(Ordering::Relaxed) > 0
                        }),
                        gdn_pin_held: child.entry.as_ref().is_some_and(|e| {
                            self.entry_holds_gdn_pin(&child_path, e)
                        }),
                    });
                }
                if child.is_evictable() {
                    if let Some(e) = child.entry.as_ref() {
                        let has_slots = !e.gdn_slot_ids.is_empty();
                        // W1-wedge fix (2026-06-07): an INTERNAL node also
                        // exposes its KV blocks as an FA-evictable candidate —
                        // but ONLY when a KV spill hook is installed (offload
                        // active). Multi-turn conversations turn a finalized leaf
                        // into an entry-bearing internal node (turn-2 extends the
                        // prefix) that still holds KV blocks. Leaf-only FA
                        // eviction can NEVER reach those blocks, so once the
                        // descendant leaves are demoted to OnDisk routers (W1),
                        // the internal node's KV is pinned forever → the pool
                        // wedges (resident_leaf_evictable=0, internal_blocks>0).
                        // Demoting the internal node's KV to disk is SAFE under
                        // refcount sharing: `block_release` only dec_refs, so
                        // blocks still referenced by a Resident descendant
                        // survive; only blocks the internal node uniquely holds
                        // free. The node SURVIVES as a KV-on-disk router (keeps
                        // children + GDN), restorable on a future hit.
                        //
                        // WITHOUT a spill hook (offload off) we must NOT expose
                        // internal KV: there's no demote path, and selecting an
                        // internal node that can't be evicted would dead-end the
                        // eviction loop before it reaches the leaf children,
                        // breaking the cascade-reclaim of internal blocks (the
                        // pre-offload contract). When offload is off, internal
                        // KV is reclaimed exactly as before: leaves removed →
                        // subtree empties → `reclaim_empty_tombstones` cascades.
                        // W2: a Backed internal node ALSO has GPU KV blocks
                        // (Backed = GPU+disk) → it is FA-evictable too (the
                        // eviction is the cheap Backed→OnDisk GPU-free, no
                        // re-spill). Accept Resident OR Backed; OnDisk has no
                        // GPU copy to free.
                        // Host-only boxes (no disk hook) need this too: a
                        // host-demoted child stays as a KV-less router, so the
                        // parent never becomes a leaf; `demote_internal_kv_to_
                        // host_inline` is the demote path there.
                        let has_blocks = (self.has_kv_spill_hook()
                            || self.has_kv_host_spill_hook())
                            && (e.meta.tier == Tier::Resident || e.meta.tier == Tier::Backed)
                            && !e.block_refs.is_empty()
                            && e.block_refs.iter().any(|l| !l.is_empty());
                        if has_slots || has_blocks {
                            let ts = child.last_access.load(Ordering::Relaxed);
                            out.push(Candidate {
                                ts,
                                path: child_path.clone(),
                                has_blocks,
                                has_slots,
                                is_leaf: false,
                                hits: child.hit_count.load(Ordering::Relaxed),
                                pinned: child
                                    .entry
                                    .as_ref()
                                    .is_some_and(|e| e.meta.is_pinned_at_all()),
                                token_len: child.entry.as_ref().map(|e| e.token_len).unwrap_or(0),
                                priority: child
                                    .entry
                                    .as_ref()
                                    .map(|e| e.meta.priority.load(Ordering::Relaxed))
                                    .unwrap_or(0),
                                session_ref: child
                                    .entry
                                    .as_ref()
                                    .map(|e| e.meta.session_ref.load(Ordering::Relaxed))
                                    .unwrap_or(0),
                                protected: child.entry.as_ref().is_some_and(|e| {
                                    e.meta.hint_p2_refs.load(Ordering::Relaxed) > 0
                                }),
                                gdn_pin_held: child.entry.as_ref().is_some_and(|e| {
                                    self.entry_holds_gdn_pin(&child_path, e)
                                }),
                            });
                        }
                    }
                }
                drop(child);
                self.collect_evictable_leaves(child_ref, &child_path, out, pinned_leaf_skips);
            }
        }
    }

    /// Remove a leaf node identified by its full token path. Returns bytes freed.
    fn remove_leaf(&self, full_path: &[TokenId]) -> usize {
        let mut current = self.root.clone();
        let mut parent_ref: Option<Arc<RwLock<RadixNode>>> = None;
        let mut parent_child_key: TokenId = 0;
        let mut remaining = full_path;

        // Walk down to find the leaf.
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                node.children.get(&first).cloned()
            };
            let child = match child {
                Some(c) => c,
                None => return 0,
            };

            let edge_len = {
                let child_node = child.read().unwrap();
                child_node.tokens.len()
            };

            parent_ref = Some(current.clone());
            parent_child_key = first;
            remaining = &remaining[edge_len..];
            current = child;
        }

        // `current` is the leaf to remove. Snapshot its bytes + entry for
        // the demote callback, then detach.
        //
        // G-NEW-Q ROUND 6 fix: promote this to a WRITE lock and `take()`
        // the entry out from under it — eliminating (not guarding) the
        // window, same pattern as round 5's `insert` fix. The read-lock
        // snapshot this replaced left `node.entry` published (untouched)
        // while the block/gdn/disk release hooks ran unlocked below, so a
        // concurrent reader could observe and act on an entry whose
        // resources were already back in their pools — and because
        // `node.entry` was never cleared, the round 3-4 `Arc::ptr_eq`
        // guards at sites A-D never fire here (the entry never gets
        // swapped, only released, so it never fails an identity check).
        // Only the eligibility check + take are cheap/O(1) and belong
        // under the lock; the expensive dedup + hook fires below must
        // stay outside it (as at every other site in this file — they
        // can re-enter the coord mutex / fsync).
        let (freed, kv, gdn, entry_for_demote, pinned_pos) = {
            let mut node = current.write().unwrap();
            if !node.is_leaf() || !node.is_evictable() {
                return 0;
            }
            // WP4b: same pinned-position handling as `remove_leaf_inline`.
            let pinned_pos = match node.entry.as_ref() {
                Some(e) => self.pinned_positions_of_entry(full_path, e),
                None => Vec::new(),
            };
            if pinned_pos.last().is_some_and(|p| *p >= full_path.len()) {
                return 0;
            }
            for p in &pinned_pos {
                self.gdn_pin_mark_retaining(&full_path[..*p], true);
            }
            let e = node.entry.as_ref();
            let freed = e.map_or(0, |e| e.byte_size());
            let kv = e.map_or(0, |e| e.meta.kv_bytes);
            let gdn = e.map_or(0, |e| e.meta.gdn_bytes);
            let entry_for_demote = node.entry.take();
            // INV-SYNC (G-NEW-U follow-up): see the identical comment in
            // `remove_leaf_inline` — chain membership tracks `entry`
            // presence alone, so clear it unconditionally here rather than
            // deferring to `detach_child_if_still_reclaimable`'s (possibly
            // declined) parent-detach.
            self.mamba_lru_detach(&mut node, &current);
            drop(node);
            (freed, kv, gdn, entry_for_demote, pinned_pos)
        };
        // WP4b: carve the pinned prefix out of the released set (the hooks
        // below release the remaining part only).
        let carve = match entry_for_demote.as_ref() {
            Some(entry) if !pinned_pos.is_empty() => {
                self.carve_pinned_prefix(full_path, entry, &pinned_pos)
            }
            _ => None,
        };

        // S6 (2026-05-07): release pool references BEFORE dropping
        // the entry Arc. Dedupe block ids across FA layers (one entry
        // holds +1 per unique BlockId, regardless of how many layers
        // reference it — matches the dedupe in state.rs radix insert).
        if let Some(ref entry) = entry_for_demote {
            if !entry.block_refs.is_empty() {
                let mut unique_ids: std::collections::HashSet<BlockId> = entry
                    .block_refs
                    .iter()
                    .flat_map(|layer| layer.iter().copied())
                    .collect();
                if let Some(c) = carve.as_ref() {
                    unique_ids.retain(|id| !c.kept_ids.contains(id));
                }
                if !unique_ids.is_empty() {
                    // G-NEW-P FIX (2026-09-16): event-gated free (REVISED
                    // DESIGN principle 3). A `Backed` entry keeps its GPU
                    // blocks resident while its zero-copy backup write is
                    // still in the writer queue (`request_backup_node`
                    // deliberately does not wait), so THIS is the path that
                    // must wait before the blocks go back to the pool — the
                    // writer holds raw USM pointers into them. The disk
                    // object is unlinked just below, but the unlink is
                    // FIFO-behind the write (so the writer still reads pool
                    // blocks another session may already own) and is DECLINED
                    // outright whenever the content-addressed path is still
                    // referenced (`enqueue_unlink`'s `path_refs`), leaving a
                    // live object with the wrong bytes. No-op once the id has
                    // left the store's `writing_ids`. Outside the node write
                    // lock (taken/dropped above) — this blocks on I/O
                    // (INV-ORDER).
                    if let Some(kv_d) = entry.kv_disk_id {
                        self.fire_kv_spill_wait(kv_d);
                    }
                    if let Ok(hook) = self.block_release.lock() {
                        if let Some(ref cb) = *hook {
                            cb(&unique_ids, entry.mtp_filled);
                            tracing::trace!(
                                event = "radix_block_release",
                                unique_blocks = unique_ids.len(),
                                mtp_filled = entry.mtp_filled,
                            );
                        }
                    }
                }
            }
            if !entry.gdn_slot_ids.is_empty() {
                if let Ok(hook) = self.gdn_release.lock() {
                    if let Some(ref cb) = *hook {
                        // Dedupe slot ids — one logical slot may appear
                        // at multiple snapshot positions (e.g.,
                        // `[(0, slot_7), (256, slot_7)]` when chunked
                        // prefill captured the same live slot twice
                        // before fork). Hook callers `dec_ref` once per
                        // forwarded id; if we passed duplicates, a
                        // single logical slot would be released >1×,
                        // returning it to the free_list while another
                        // owner still holds it. Symmetric with the FA
                        // block-id dedupe just above.
                        let mut seen: std::collections::HashSet<u32> =
                            std::collections::HashSet::new();
                        let mut ids: Vec<GdnSlotId> = Vec::new();
                        for (_, s) in entry.gdn_slot_ids.iter() {
                            if carve.as_ref().is_some_and(|c| c.kept_slots.contains(&s.0)) {
                                continue;
                            }
                            if seen.insert(s.0) {
                                ids.push(*s);
                            }
                        }
                        if !ids.is_empty() {
                            cb(&ids);
                        }
                        tracing::trace!(
                            event = "radix_gdn_release",
                            unique_slots = ids.len(),
                            raw_slot_count = entry.gdn_slot_ids.len(),
                        );
                    }
                }
            }
            // NVMe offload (pool-redesign §7.5): the whole entry is dropping →
            // release every on-disk object it named (GDN snapshots + KV), or
            // they orphan. A leaf is removed wholesale (KV goes too), so there
            // is no surviving entry to keep the disk ids — release all.
            let mut disk_ids: Vec<DiskId> =
                entry.gdn_disk_ids.iter().map(|(_, d)| *d).collect();
            if let Some(kv_d) = entry.kv_disk_id {
                disk_ids.push(kv_d);
            }
            self.fire_disk_release(&disk_ids);
            // Wave-3-audit Gap 1 / Wave-5-audit-round-4 Fix 1: host tier
            // sibling of the disk release just above — the whole entry is
            // dropping, so its `kv_host_id` AND any `gdn_host_ids` (if
            // `HostResident`) must be released too, or they orphan. Routed
            // through the `host_ids_of_entry` choke point so a future
            // *_host_ids field addition can't be missed here again.
            self.fire_host_release(&host_ids_of_entry(entry));
        }

        // INV-SYNC mount #4 (remove_leaf): chain-detach already happened
        // unconditionally above, in the same write-lock hold as
        // `entry.take()` — it does NOT wait on the parent-detach below,
        // which can decline (G-NEW-U follow-up).
        //
        // Remove from parent, but only if the child there is STILL the exact
        // node we just examined AND still reclaimable — a concurrent
        // `insert` may have re-finalized it in place between the `take()`
        // above and here (G-NEW-U).
        if let Some(p) = parent_ref {
            self.detach_child_if_still_reclaimable(&p, parent_child_key, &current);
        }

        if freed > 0 {
            self.total_bytes.fetch_sub(freed, Ordering::Relaxed);
            self.kv_bytes.fetch_sub(kv, Ordering::Relaxed);
            self.gdn_bytes.fetch_sub(gdn, Ordering::Relaxed);
        }

        // FR-4 AD-6: cascade-to-parent for orphaned tombstones. The
        // leaf we just removed may have been the last child of a
        // tombstone internal node — if so, reclaim the tombstone and
        // repeat up the chain. Spec §FR-4 step 3-4.
        //
        // `full_path` no longer resolves (we just detached it), so we
        // walk from root accumulating visited node handles along the
        // way. After the walk completes we revisit each ancestor in
        // reverse and drop any that now qualify.
        self.reclaim_empty_tombstones(full_path);

        // WP4b (RT-54): re-insert the retained pinned prefix after the detach
        // and tombstone reclaim. On `Err` the carved refs are released by
        // the hooks here (this path does not hold the coord guard).
        let mut retained_bytes = 0usize;
        if let Some(c) = carve {
            let positions = c.positions.clone();
            let kept_slots: Vec<GdnSlotId> = c.kept_slot_list.clone();
            let kept_ids: std::collections::HashSet<BlockId> = c.kept_ids.clone();
            let pos = c.prefix_len;
            let mtp_filled = c.retained.mtp_filled;
            let r_bytes = c.retained.byte_size();
            match self.insert_if_absent(&full_path[..pos], c.retained) {
                Ok(()) => {
                    retained_bytes = r_bytes;
                    self.gdn_pin_finish_retain(full_path, &positions, |_| true);
                    tracing::debug!(
                        event = "gdn_pin_kv_retain",
                        pos,
                        freed_blocks = 0usize,
                        outcome = "retained",
                    );
                }
                Err(_existing) => {
                    if !kept_ids.is_empty() {
                        if let Ok(hook) = self.block_release.lock() {
                            if let Some(ref cb) = *hook {
                                cb(&kept_ids, mtp_filled);
                            }
                        }
                    }
                    if !kept_slots.is_empty() {
                        if let Ok(hook) = self.gdn_release.lock() {
                            if let Some(ref cb) = *hook {
                                cb(&kept_slots);
                            }
                        }
                    }
                    self.gdn_pin_finish_retain(full_path, &positions, |prefix| {
                        self.gdn_pin_live_in_tree(prefix)
                    });
                    tracing::debug!(
                        event = "gdn_pin_kv_retain",
                        pos,
                        freed_blocks = kept_ids.len(),
                        outcome = "exists",
                    );
                }
            }
        } else if !pinned_pos.is_empty() {
            self.gdn_pin_finish_retain(full_path, &pinned_pos, |prefix| {
                self.gdn_pin_live_in_tree(prefix)
            });
        }

        freed.saturating_sub(retained_bytes)
    }

    /// Walk the `original_leaf_path` from root, collecting the chain of
    /// ancestor node handles that led to the (now-detached) leaf. In a
    /// second reverse pass, remove any ancestor that has become an
    /// orphaned tombstone (children empty, entry none, lock_ref zero).
    /// Root is never removed.
    fn reclaim_empty_tombstones(&self, original_leaf_path: &[TokenId]) {
        // Step 1: collect ancestor chain. Each entry is
        // `(parent_arc, child_key_in_parent, edge_len)`.
        let mut chain: Vec<(Arc<RwLock<RadixNode>>, TokenId, usize)> = Vec::new();
        let mut current = self.root.clone();
        let mut remaining = original_leaf_path;
        while !remaining.is_empty() {
            let first = remaining[0];
            let child = {
                let node = current.read().unwrap();
                match node.children.get(&first).cloned() {
                    Some(c) => c,
                    None => break, // path diverges; leaf already detached at this level
                }
            };
            let edge_len = {
                let child_node = child.read().unwrap();
                child_node.tokens.len()
            };
            chain.push((current.clone(), first, edge_len));
            if edge_len > remaining.len() {
                break;
            }
            remaining = &remaining[edge_len..];
            current = child;
        }

        // Step 2: reverse walk — for each visited parent, check whether
        // its descent key now points at an orphaned tombstone and, if
        // so, remove it. Stop at the first parent whose descent is a
        // live node.
        for (parent_arc, key, _edge_len) in chain.iter().rev() {
            // Is there still a child at `key`? (Deepest level may have
            // been just-detached by remove_leaf — skip if absent.)
            let child_arc = {
                let p = parent_arc.read().unwrap();
                p.children.get(key).cloned()
            };
            let Some(child_arc) = child_arc else { continue };
            // NVMe offload (pool-redesign §7.5): disk-release is correctly a
            // NO-OP here — the helper's reclaimability check requires
            // `entry.is_none()`, and on-disk object ids (`gdn_disk_ids` /
            // `kv_disk_id`) live on `PrefixEntry`. A tombstone has no entry ⇒
            // no disk objects to orphan. Any entry-bearing node's disk ids
            // are released on its own strip / remove_leaf / overwrite path
            // before it becomes a tombstone. (Documented per §7.5's explicit
            // call-out that this path must be considered; it is, and needs
            // no hook fire.)
            //
            // G-NEW-U: `detach_child_if_still_reclaimable` re-checks state
            // (not just identity) under the parent write lock + a
            // `try_write` on the child, so a concurrent `insert` re-
            // finalizing this exact node between the read-lock snapshot
            // above and here cannot be silently detached-and-leaked. On
            // decline (state changed OR the child lock was contended) we
            // treat it the same as a genuinely live descent and stop the
            // cascade — always safe on the RESOURCE side (a tombstone has
            // no entry, so nothing over-releases) and simpler than
            // retrying. NOT self-healing, though: unlike the two leaf call
            // sites (which get exactly one retry from the
            // `reclaim_empty_tombstones(full_path)` that runs right after
            // them), a decline reached from HERE has no further retry —
            // `pick_lru_path`'s kind filter requires `has_blocks ||
            // has_slots`, which an entry-less tombstone never has, so it
            // can never resurface as an eviction candidate. Cost is one
            // leaked `RadixNode` struct, no pool/GDN/disk resources.
            if self.detach_child_if_still_reclaimable(parent_arc, *key, &child_arc) {
                tracing::trace!(event = "radix_tombstone_reclaimed");
                // Continue the loop to check the next ancestor up.
            } else {
                // Live descent (or lock contention) — no further cascading
                // possible above.
                break;
            }
        }
    }

    /// Pin / unpin the longest-match entry for the given tokens. When
    /// `pinned=true`, the entry is hard-pinned as `PIN_GPU_RESIDENT` (D1) —
    /// excluded from eviction regardless of LRU age, with one pre-existing
    /// exception this call does not close: the §6.2 locked-but-Backed path
    /// (`demote_internal_kv_to_disk_core`) is gated on `!is_evictable()`,
    /// which is also true for a `GpuResident`-pinned internal node (not just
    /// a lock-holder's ancestor chain). If that node's KV is already
    /// `Tier::Backed`, its GPU copy can still be freed even though it is
    /// pinned — its disk copy is untouched, so this is a residency demote,
    /// not data loss, but `GpuResident` is not an absolute veto against
    /// *that specific* path. See the gap noted in
    /// `authoritative-architecture.md` §7.
    /// `pinned=false` resets to `PIN_NONE`. Used by P2.4 Priority/SLRU to
    /// protect the system prompt. Returns true if an entry was found and
    /// updated.
    pub fn set_pinned(&self, tokens: &[TokenId], pinned: bool) -> bool {
        // `match_prefix_and_lock` no longer has any classification side
        // effect (see `record_match_classification`), so pin/unpin lookups
        // never move the issue-#520 caliber-A match counters (item #11).
        let result = self.match_prefix_and_lock(tokens);
        let found = result.entry.is_some();
        if let Some(ref entry) = result.entry {
            entry.meta.pinned.store(
                if pinned {
                    PrefixMeta::PIN_GPU_RESIDENT
                } else {
                    PrefixMeta::PIN_NONE
                },
                Ordering::Relaxed,
            );
        }
        self.unlock(&result);
        found
    }

    /// D2: configure the pin budget in bytes. `0` (the default) means
    /// unconfigured and makes every `pin_with_ttl` call fail closed with
    /// `OverBudget` until an owner sets a real budget.
    pub fn set_pin_budget_bytes(&self, budget: usize) {
        self.pin_budget_bytes.store(budget, Ordering::Relaxed);
    }

    /// Host KV store budget in bytes (`0` = unknown, no never-fits guard).
    /// `evict_one_lru_inline` skips the host-router reclaim for a declined
    /// internal node whose `kv_bytes` exceed it.
    pub fn set_kv_host_budget_bytes(&self, bytes: usize) {
        self.host_kv_budget_bytes.store(bytes, Ordering::Relaxed);
    }

    /// docs/architecture/adr-pin-device-only.md §4: configure the SEPARATE
    /// budget for `PinMode::DeviceOnly` pins. `0` (the default) means
    /// unconfigured and fail-closed — every device-only `pin_with_ttl_mode`
    /// call is rejected with `OverBudget` until an operator opts in
    /// explicitly. Unlike `set_pin_budget_bytes` (auto-derived as a
    /// percentage of pool size by `cache_session_verbs::ensure_pin_budget`),
    /// this is never auto-derived — see the field's own doc for why.
    pub fn set_device_pin_budget_bytes(&self, budget: usize) {
        self.device_pin_budget_bytes.store(budget, Ordering::Relaxed);
    }

    /// D2: pin the entry located at EXACTLY `tokens` (see
    /// `find_exact_entry_no_touch`) as `PIN_GPU_RESIDENT` for `ttl`, charging
    /// its byte size against `pin_budget_bytes`. Re-pinning an already-pinned
    /// path (before its TTL expires) refreshes `expires_at`, re-asserts
    /// `PIN_GPU_RESIDENT` (self-healing — see the `Refreshed` branch), and
    /// reconciles (but does not re-charge against the budget) the byte
    /// accounting. Rejection (`NotFound`/`OverBudget`/`NotResident`) is
    /// never partially applied: `meta.pinned`, `pinned_bytes`, and the
    /// `pins` map are all left untouched, including the unconfigured case
    /// (`pin_budget_bytes == 0`), which always rejects (fail-closed), and
    /// the neither-`Resident`-nor-`HostResident` case (F3 — a pin means
    /// "protected from SSD eviction, resident somewhere in the fast
    /// hierarchy," per ADR `docs/architecture/adr-host-kv-tier.md` §5.3(a);
    /// `Resident` and `HostResident` both satisfy it, NOT a GPU-residency-
    /// specifically guarantee — that framing is stale, see F3's own inline
    /// comment below for the full rationale). Also self-sweeps expired pins
    /// first (F1) so budget held by expired pins is reclaimed even with no
    /// eviction pressure. No
    /// `laiath-engine` caller exists in Wave B — this is a standalone
    /// `laiath-cache` primitive (Wave C wires session verbs on top of it
    /// once a handle→token-path mapping exists).
    pub fn pin_with_ttl(&self, tokens: &[TokenId], ttl: std::time::Duration) -> PinOutcome {
        self.pin_with_ttl_mode(tokens, ttl, PinMode::FastHierarchy)
    }

    /// docs/architecture/adr-pin-device-only.md §3: like [`Self::pin_with_ttl`]
    /// (whose doc comment above still describes the `PinMode::FastHierarchy`
    /// behavior in full), but lets the caller additionally request
    /// `PinMode::DeviceOnly` — a hard pin that must never let the entry leave
    /// `Tier::Resident`, checked in ADDITION to (not instead of) the combined
    /// `pin_budget_bytes` cap every pin pays into: a `DeviceOnly` request also
    /// charges the separate `device_pin_budget_bytes` cap (§4), which
    /// defaults to `0` (fail-closed) unless an operator opts in via
    /// `set_device_pin_budget_bytes`.
    pub fn pin_with_ttl_mode(
        &self,
        tokens: &[TokenId],
        ttl: std::time::Duration,
        mode: PinMode,
    ) -> PinOutcome {
        // F1: self-sweep BEFORE resolving the entry or locking `pins`, so an
        // idle system (no eviction pressure, hence no other `expire_pins`
        // caller) still reclaims budget from expired pins on every call.
        // MUST run before `self.pins.lock()` below: `pins` is a
        // non-reentrant `std::sync::Mutex` and `expire_pins` takes the same
        // lock internally, so calling it after locking here would deadlock.
        self.expire_pins();
        let entry = match self.find_exact_entry_no_touch(tokens) {
            Some(e) => e,
            None => return PinOutcome::NotFound,
        };
        // F3 (ADR `docs/architecture/adr-host-kv-tier.md` §5.3(a), Wave 4):
        // a pin is a "keep this somewhere in the fast hierarchy, protected
        // from SSD eviction" guarantee — NOT specifically a GPU-residency
        // guarantee (that framing is now stale; withdrawn per the ADR's
        // OQ-4 resolution). `Resident` AND `HostResident` both satisfy it;
        // what a pin forbids is T3 (`HostResident -> OnDisk`), enforced at
        // `demote_coldest_host_kv_to_disk`'s two-stage pin veto, not here.
        // This still closes the zero-byte-entry free-pin gap: `OnDisk`/
        // `Restoring`/absent entries have `byte_size() == 0` (host-resident
        // entries do NOT — `PrefixMeta.kv_host_bytes`/`gdn_host_bytes` are
        // counted in `byte_size()`, ADR §3.2 — so this admits them without
        // reopening that gap), which would otherwise sneak past any
        // configured budget at zero accounted cost.
        //
        // `PinMode::DeviceOnly` narrows this further
        // (docs/architecture/adr-pin-device-only.md §3): `HostResident` is
        // refused outright with `NotResident`, not silently accepted — a
        // hard pin request on an entry that's currently in host RAM must
        // not succeed and leave it stuck there; the caller has to trigger a
        // restore (an ordinary cache hit moves it back to `Resident`) first,
        // then re-pin.
        let tier_ok = match mode {
            PinMode::FastHierarchy => matches!(entry.meta.tier, Tier::Resident | Tier::HostResident),
            // `Backed` is device-resident too (GPU copy still live, plus a
            // durable disk copy) — the T1 cores already treat
            // `Resident`/`Backed` as the same "has a GPU copy to keep"
            // class (`demote_leaf_kv_to_host_core`/
            // `demote_internal_kv_to_host_core`'s gather-stage tier check).
            // Restricting this to `Resident` only would reject a hard pin
            // on an entry that is, in fact, still fully device-resident —
            // found by audit (docs/architecture/adr-pin-device-only.md G-2).
            PinMode::DeviceOnly => matches!(entry.meta.tier, Tier::Resident | Tier::Backed),
        };
        if !tier_ok {
            return PinOutcome::NotResident;
        }
        let bytes = entry.byte_size();
        let mut pins = self.pins.lock().unwrap();
        if let Some(record) = pins.get_mut(tokens) {
            // Mode transition (docs/architecture/adr-pin-device-only.md
            // G-1 fix): an explicit `pin_with_ttl_mode` call always asserts
            // the REQUESTED `mode`, never silently keeps whatever mode the
            // record already had — a caller asking for `DeviceOnly` on a
            // path that's already soft-pinned must either see it upgraded
            // to a hard pin (charged against `device_pin_budget_bytes`) or
            // see `OverBudget`, never a silent `Refreshed` that leaves the
            // entry only soft-pinned while a caller upstream believes it
            // asked for (and got) a hard pin.
            //
            // Computed as one before/after delta against
            // `device_pinned_bytes`, NOT as two independent adjustments (one
            // for the mode transition, one for the byte-size reconciliation
            // below) — those would double-count whenever both happen in the
            // same call (e.g. upgrading mode AND the entry's `byte_size()`
            // changed since the original pin). `old_device_bytes`/
            // `new_device_bytes` are each "0 if this mode isn't DeviceOnly,
            // else the bytes charged in that state" — the single delta
            // between them is the only adjustment this call ever makes.
            let old_mode = record.mode;
            let old_bytes = record.bytes;
            // A hint-held record keeps its incremental per-node charge (an
            // admin pin on it adds 0 and never reconciles to `byte_size()`).
            let current_bytes = if record.hint_held { old_bytes } else { bytes };
            let old_device_bytes = if old_mode == PinMode::DeviceOnly { old_bytes } else { 0 };
            let new_device_bytes = if mode == PinMode::DeviceOnly { current_bytes } else { 0 };
            if new_device_bytes > old_device_bytes {
                let delta = new_device_bytes - old_device_bytes;
                let device_pinned = self.device_pinned_bytes.load(Ordering::Relaxed);
                let device_budget = self.device_pin_budget_bytes.load(Ordering::Relaxed);
                // Only a genuine MODE upgrade (this entry's bytes were never
                // charged against `device_pin_budget_bytes` before) is
                // gated on the budget. A same-mode size GROWTH on an
                // already-approved device-only pin is accepted
                // unconditionally, exactly like the combined-budget
                // reconciliation a few lines below (documented trade-off,
                // not an oversight — see that reconciliation's own comment).
                if old_mode != PinMode::DeviceOnly
                    && (device_budget == 0 || device_pinned.saturating_add(delta) > device_budget)
                {
                    return PinOutcome::OverBudget {
                        requested: delta,
                        pinned: device_pinned,
                        budget: device_budget,
                    };
                }
                self.device_pinned_bytes.fetch_add(delta, Ordering::Relaxed);
            } else if new_device_bytes < old_device_bytes {
                self.device_pinned_bytes
                    .fetch_sub(old_device_bytes - new_device_bytes, Ordering::Relaxed);
            }
            record.expires_at = Some(std::time::Instant::now() + ttl);
            record.admin_held = true;
            // F2 self-healing re-assert: an insert-overwrite re-finalize
            // (e.g. multi-turn re-finalize at the same token path, see the
            // `child_node.entry = Some(entry.clone())` site in the insert
            // path) installs a brand-new `PrefixEntry` whose `meta.pinned`
            // defaults to `PIN_NONE`, silently dropping pin protection even
            // though this `PinRecord` still exists and still charges
            // budget. The only way a caller can discover/repair that drift
            // is by calling `pin_with_ttl`/`pin_with_ttl_mode` again, so
            // unconditionally re-asserting `mode` (now also `record.mode`,
            // kept in sync just above) here is both safe (idempotent) and
            // sufficient to self-heal it.
            entry.meta.pinned.store(
                match mode {
                    PinMode::FastHierarchy => PrefixMeta::PIN_GPU_RESIDENT,
                    PinMode::DeviceOnly => PrefixMeta::PIN_DEVICE_ONLY,
                },
                Ordering::Relaxed,
            );
            record.mode = mode;
            // Reconcile the COMBINED byte charge to the entry's CURRENT
            // size (the re-finalize above may also have changed
            // `byte_size()`). This is deliberately NOT re-checked against
            // `pin_budget_bytes` — a refresh growing past budget is
            // accepted; reconciling to reality takes priority over strict
            // budget enforcement on an already-approved pin. Documented
            // trade-off, not an oversight. (Mode-agnostic — every pin,
            // soft or hard, charges `pinned_bytes`; the device-specific
            // delta was already applied above, against `old_bytes`/
            // `current_bytes`, not against this reconciliation's own
            // delta — so there is no overlap between the two.)
            if current_bytes > old_bytes {
                self.pinned_bytes
                    .fetch_add(current_bytes - old_bytes, Ordering::Relaxed);
            } else if current_bytes < old_bytes {
                self.pinned_bytes
                    .fetch_sub(old_bytes - current_bytes, Ordering::Relaxed);
            }
            record.bytes = current_bytes;
            return PinOutcome::Refreshed;
        }
        self.insert_new_pin(
            &mut pins,
            tokens,
            &entry,
            bytes,
            Some(std::time::Instant::now() + ttl),
            mode,
            true,
        )
    }

    /// New-pin branch of `pin_with_ttl_mode`, factored out (placement_hints)
    /// so a hint p3 pin can pass its own incremental `bytes` and a
    /// `None` expiry. Caller holds the `pins` lock and has verified no record
    /// exists for `tokens`. `admin` = the record is held by an admin pin
    /// (else by a hint p3 ref).
    #[allow(clippy::too_many_arguments)]
    fn insert_new_pin(
        &self,
        pins: &mut std::collections::HashMap<Vec<TokenId>, PinRecord>,
        tokens: &[TokenId],
        entry: &Arc<PrefixEntry>,
        bytes: usize,
        expires_at: Option<std::time::Instant>,
        mode: PinMode,
        admin: bool,
    ) -> PinOutcome {
        let pinned = self.pinned_bytes.load(Ordering::Relaxed);
        let budget = self.pin_budget_bytes.load(Ordering::Relaxed);
        // Fail-closed on `budget == 0` EXPLICITLY, not as a side effect of
        // the comparison: a zero-byte entry (`kv_bytes == gdn_bytes == 0`)
        // would make `0 + 0 > 0` false and sneak past an unconfigured
        // budget. `saturating_add` keeps a pathological `bytes` from
        // wrapping the sum back under `budget`.
        if budget == 0 || pinned.saturating_add(bytes) > budget {
            return PinOutcome::OverBudget {
                requested: bytes,
                pinned,
                budget,
            };
        }
        // §4: a `DeviceOnly` request pays into a SECOND, separate budget on
        // top of the combined one just checked above — walling off VRAM
        // from `alloc_n_with_evict`'s reclaimable pool for the pin's entire
        // TTL is strictly more dangerous than a soft pin (which T1 can still
        // relieve under pressure), so it gets its own, smaller, fail-closed
        // cap. Checked AFTER the combined-budget check so a `DeviceOnly`
        // rejection here never partially charges `pinned_bytes` either.
        if mode == PinMode::DeviceOnly {
            let device_pinned = self.device_pinned_bytes.load(Ordering::Relaxed);
            let device_budget = self.device_pin_budget_bytes.load(Ordering::Relaxed);
            if device_budget == 0 || device_pinned.saturating_add(bytes) > device_budget {
                return PinOutcome::OverBudget {
                    requested: bytes,
                    pinned: device_pinned,
                    budget: device_budget,
                };
            }
        }
        self.pinned_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.pin_count.fetch_add(1, Ordering::Relaxed);
        if mode == PinMode::DeviceOnly {
            self.device_pinned_bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        entry.meta.pinned.store(
            match mode {
                PinMode::FastHierarchy => PrefixMeta::PIN_GPU_RESIDENT,
                PinMode::DeviceOnly => PrefixMeta::PIN_DEVICE_ONLY,
            },
            Ordering::Relaxed,
        );
        pins.insert(
            tokens.to_vec(),
            PinRecord {
                expires_at,
                bytes,
                admin_held: admin,
                hint_held: !admin,
                mode,
            },
        );
        PinOutcome::Pinned
    }

    /// D2: unpin the entry located at EXACTLY `tokens`, downgrading it back
    /// to `PIN_NONE` (best-effort — see below) and uncharging its bytes from
    /// `pin_budget_bytes`. Returns `true` iff a `PinRecord` was found and
    /// removed from the `pins` registry — this is the correct definition of
    /// "unpin succeeded"; it is about the pin's bookkeeping, not whether the
    /// underlying entry still exists in the tree.
    ///
    /// F4: the `pins` map is checked/removed FIRST, regardless of whether
    /// the entry still exists, so a `PinRecord` for an entry that was
    /// concurrently evicted (a race between `pin_with_ttl` returning
    /// `Pinned` and an eviction path removing the entry) can still be
    /// uncharged by its owner instead of leaking budget until the next
    /// `expire_pins` sweep.
    pub fn unpin(&self, tokens: &[TokenId]) -> bool {
        let mut pins = self.pins.lock().unwrap();
        // placement_hints: an admin unpin never drops a hint p3 pin that
        // shares the record. It releases only the admin hold (and, for a
        // hard DeviceOnly record, its device charge: the surviving hint pin
        // is a soft FastHierarchy pin) and keeps the charge and the pin.
        match pins.get_mut(tokens) {
            Some(record) if record.hint_held => {
                if !record.admin_held {
                    return false;
                }
                record.admin_held = false;
                record.expires_at = None;
                if record.mode == PinMode::DeviceOnly {
                    self.device_pinned_bytes
                        .fetch_sub(record.bytes, Ordering::Relaxed);
                    record.mode = PinMode::FastHierarchy;
                    drop(pins);
                    if let Some(entry) = self.find_exact_entry_no_touch(tokens) {
                        entry
                            .meta
                            .pinned
                            .store(PrefixMeta::PIN_GPU_RESIDENT, Ordering::Relaxed);
                    }
                }
                return true;
            }
            _ => {}
        }
        match pins.remove(tokens) {
            Some(record) => {
                self.pinned_bytes.fetch_sub(record.bytes, Ordering::Relaxed);
                self.pin_count.fetch_sub(1, Ordering::Relaxed);
                if record.mode == PinMode::DeviceOnly {
                    self.device_pinned_bytes
                        .fetch_sub(record.bytes, Ordering::Relaxed);
                }
                drop(pins);
                // Best-effort downgrade: skip silently if the entry is
                // gone (nothing to downgrade — see F4 above).
                if let Some(entry) = self.find_exact_entry_no_touch(tokens) {
                    entry
                        .meta
                        .pinned
                        .store(PrefixMeta::PIN_NONE, Ordering::Relaxed);
                }
                true
            }
            None => false,
        }
    }

    /// D2: lazily sweep expired pins, downgrading each to `PIN_NONE`
    /// (never evicts — just makes the entry eligible for normal eviction
    /// again) and uncharging its bytes. Called at the top of the two
    /// eviction entry points (`pick_lru_path`, `evict_one_gdn_from_chain`)
    /// and (F1) at the top of `pin_with_ttl` itself. The `pin_count == 0`
    /// fast path (checked BEFORE locking `self.pins`) keeps this a single
    /// relaxed atomic load when nothing has ever been pinned — provably
    /// behavior-neutral for D9 in Wave B, since no `laiath-engine` caller
    /// pins anything yet. Returns the number of pins expired.
    ///
    /// Note the "expired ⇒ evictable" property this provides is eventual,
    /// not instantaneous: an expired pin only actually downgrades to
    /// `PIN_NONE` the next time something calls a sweep-triggering entry
    /// point (`pin_with_ttl`, or an eviction attempt) — there is no timer,
    /// so a pin can sit expired-but-still-`PIN_GPU_RESIDENT` indefinitely
    /// if nothing calls one of those in the meantime.
    pub fn expire_pins(&self) -> usize {
        if self.pin_count.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let now = std::time::Instant::now();
        let mut pins = self.pins.lock().unwrap();
        let expired: Vec<Vec<TokenId>> = pins
            .iter()
            .filter(|(_, record)| record.expires_at.is_some_and(|t| now >= t))
            .map(|(tokens, _)| tokens.clone())
            .collect();
        let mut count = 0;
        for tokens in expired {
            // placement_hints: a record a hint p3 ref also holds loses only
            // its admin hold (and device charge); the hint pin is no-TTL.
            if let Some(record) = pins.get_mut(&tokens) {
                if record.hint_held {
                    record.admin_held = false;
                    record.expires_at = None;
                    if record.mode == PinMode::DeviceOnly {
                        self.device_pinned_bytes
                            .fetch_sub(record.bytes, Ordering::Relaxed);
                        record.mode = PinMode::FastHierarchy;
                        if let Some(entry) = self.find_exact_entry_no_touch(&tokens) {
                            entry
                                .meta
                                .pinned
                                .store(PrefixMeta::PIN_GPU_RESIDENT, Ordering::Relaxed);
                        }
                    }
                    count += 1;
                    continue;
                }
            }
            if let Some(record) = pins.remove(&tokens) {
                if let Some(entry) = self.find_exact_entry_no_touch(&tokens) {
                    entry
                        .meta
                        .pinned
                        .store(PrefixMeta::PIN_NONE, Ordering::Relaxed);
                }
                self.pinned_bytes.fetch_sub(record.bytes, Ordering::Relaxed);
                self.pin_count.fetch_sub(1, Ordering::Relaxed);
                if record.mode == PinMode::DeviceOnly {
                    self.device_pinned_bytes
                        .fetch_sub(record.bytes, Ordering::Relaxed);
                }
                count += 1;
            }
        }
        count
    }

    // ---- Prompt-offset hint GDN pins (plan §K4, WP4a) ----------------------

    /// Maximum number of registered GDN pins (0 disables pinning).
    pub fn set_gdn_pin_cap(&self, cap: usize) {
        self.gdn_pin_cap.store(cap, Ordering::Relaxed);
    }

    /// GDN-free tombstone KV donor (see the field doc). Only a model with no
    /// GDN layer may turn it on: the donor's GDN state is not the query's.
    pub fn set_fa_tombstone_donor(&self, on: bool) {
        self.fa_tombstone_donor.store(on, Ordering::Relaxed);
    }

    pub fn fa_tombstone_donor(&self) -> bool {
        self.fa_tombstone_donor.load(Ordering::Relaxed)
    }

    /// Issue 507: turn on the deferral of off-thread spills. The engine sets
    /// it at init on a discrete GPU, where a GPU copy issued from a second
    /// thread while the driver thread takes a shared-USM page fault deadlocks
    /// inside the Level Zero driver. Off by default (and on integrated GPUs):
    /// every spill then runs inline on the calling thread, as before.
    pub fn set_defer_offthread_device_ops(&self, on: bool) {
        self.defer_offthread_device_ops.store(on, Ordering::Relaxed);
    }

    /// Issue 507: bind the calling thread as the device-op thread (the engine
    /// driver thread calls it when its loop starts). Only the first call
    /// binds; returns whether the caller is the bound thread.
    pub fn bind_device_op_thread(&self) -> bool {
        let me = std::thread::current().id();
        *self.device_op_thread.get_or_init(|| me) == me
    }

    /// True when deferral is on and a device-op thread is bound.
    pub fn defers_offthread_device_ops(&self) -> bool {
        self.defer_offthread_device_ops.load(Ordering::Relaxed) && self.device_op_thread.get().is_some()
    }

    /// True when a spill asked for on this thread must be queued for the
    /// device-op thread: deferral is on, a device-op thread is bound and this
    /// is another thread.
    fn must_defer_device_op(&self) -> bool {
        self.defer_offthread_device_ops.load(Ordering::Relaxed)
            && self
                .device_op_thread
                .get()
                .is_some_and(|t| *t != std::thread::current().id())
    }

    /// Queue `op` for the device-op thread. Returns false when it was dropped
    /// at the cap (nothing queued); an identical op already queued counts as
    /// queued.
    fn push_deferred_device_op(&self, op: DeferredDeviceOp) -> bool {
        let mut q = self
            .deferred_device_ops
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if q.contains(&op) {
            return true;
        }
        if q.len() >= DEFERRED_DEVICE_OPS_CAP {
            drop(q);
            let n = self.deferred_device_ops_dropped.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(
                event = "radix_deferred_device_op_dropped",
                dropped_total = n,
                cap = DEFERRED_DEVICE_OPS_CAP,
                "deferred spill queue full; the node keeps its GPU copy"
            );
            return false;
        }
        q.push_back(op);
        true
    }

    /// Count (and log) an entry into a spill site from a thread other than
    /// the device-op thread while deferral is on. Every public off-thread
    /// entry defers before it reaches a site, so this stays 0 unless a
    /// caller bypasses the deferral.
    fn note_device_op_site(&self, site: &'static str) {
        if self.must_defer_device_op() {
            let n = self.offthread_device_op_entries.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::warn!(
                event = "radix_offthread_device_op",
                site,
                thread = std::thread::current().name().unwrap_or("?"),
                total = n,
                "spill site entered off the device-op thread"
            );
        }
    }

    /// Number of spills queued for the device-op thread.
    pub fn deferred_device_ops_len(&self) -> usize {
        self.deferred_device_ops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Pushes dropped at the queue cap since the tree was built.
    pub fn deferred_device_ops_dropped(&self) -> u64 {
        self.deferred_device_ops_dropped.load(Ordering::Relaxed)
    }

    /// Entries into a spill site off the device-op thread (see
    /// `note_device_op_site`).
    pub fn offthread_device_op_entries(&self) -> u64 {
        self.offthread_device_op_entries.load(Ordering::Relaxed)
    }

    /// Issue 507: run every queued spill on the calling thread, which must be
    /// the device-op thread (the engine driver loop calls it between ticks,
    /// with no coordinator lock held: the block release hook takes it). Each
    /// op goes through the same public entry the off-thread caller used, so
    /// a node that was re-referenced, pinned, evicted or already spilled
    /// since the push is left alone. Returns the number of ops run.
    pub fn drain_deferred_device_ops(&self) -> usize {
        debug_assert!(
            !self.must_defer_device_op(),
            "drain_deferred_device_ops called off the device-op thread"
        );
        let batch: Vec<DeferredDeviceOp> = {
            let mut q = self
                .deferred_device_ops
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            q.drain(..).collect()
        };
        let n = batch.len();
        let (mut stripped, mut demoted, mut backed) = (0usize, 0usize, 0usize);
        for op in batch {
            match op {
                DeferredDeviceOp::StripGdn(p) => {
                    // The release freed this node only because no hint holder
                    // remained; a plan may have acquired it again since (tier
                    // 1 or 2 take a session ref, tier 2 also a p2 hint). The
                    // counters are read from the entry handle, with no node
                    // lock held across the strip (it takes the write lock).
                    let hint_held = self.find_exact_entry_no_touch(&p).map_or(true, |e| {
                        e.meta.session_ref.load(Ordering::Relaxed) != 0
                            || e.meta.hint_p2_refs.load(Ordering::Relaxed) != 0
                    });
                    if !hint_held && self.strip_gdn_from_node(&p) > 0 {
                        stripped += 1;
                    }
                }
                DeferredDeviceOp::DemoteKvToHost(p, swa) => {
                    if self.demote_path_kv_to_host(&p, swa) == DemoteOutcome::Demoted {
                        demoted += 1;
                    }
                }
                DeferredDeviceOp::DemoteKvToDisk(p) => {
                    if self.demote_path_kv_to_disk(&p) == DemoteOutcome::Demoted {
                        demoted += 1;
                    }
                }
                DeferredDeviceOp::Backup(p, force, swa) => {
                    if self.request_backup_impl(&p, force, swa) {
                        backed += 1;
                    }
                }
            }
        }
        if n > 0 {
            tracing::info!(
                event = "radix_deferred_device_ops_drained",
                thread = std::thread::current().name().unwrap_or("?"),
                ops = n,
                gdn_stripped = stripped,
                demoted,
                backed,
            );
        }
        n
    }

    /// Pin the GDN snapshot at position `prefix.len()` of every entry under
    /// `prefix` (content-keyed, per position; never a whole-entry pin).
    /// `kv_blocks` is recorded for WP4b's KV budget. Cap full: stale pins are
    /// swept first, then the new pin is refused (`CapFull`); a live pin is
    /// never displaced. Takes the registry mutex only (no node lock held).
    pub fn pin_gdn_position(&self, prefix: &[TokenId], kv_blocks: usize) -> GdnPinOutcome {
        let cap = self.gdn_pin_cap.load(Ordering::Relaxed);
        if cap == 0 || prefix.is_empty() {
            return GdnPinOutcome::Disabled;
        }
        let key = hint_prefix_key(prefix);
        let budget = self.gdn_pin_kv_budget.load(Ordering::Relaxed);
        let mut refusal = GdnPinOutcome::CapFull;
        for attempt in 0..2 {
            {
                let mut pins = self.gdn_pins.lock().unwrap();
                // KV budget (WP4b): the sum over the registered pins (the
                // refreshed record counted at its new size).
                let sum: usize = if budget == usize::MAX {
                    0
                } else {
                    pins.values()
                        .flatten()
                        .map(|r| r.kv_blocks)
                        .fold(0usize, |a, b| a.saturating_add(b))
                };
                let existing_kv = pins
                    .get(&key)
                    .and_then(|v| v.iter().find(|r| r.prefix == prefix))
                    .map(|r| r.kv_blocks);
                if let Some(old_kv) = existing_kv {
                    if sum.saturating_sub(old_kv).saturating_add(kv_blocks) > budget {
                        refusal = GdnPinOutcome::KvBudget;
                    } else {
                        if let Some(rec) = pins
                            .get_mut(&key)
                            .and_then(|v| v.iter_mut().find(|r| r.prefix == prefix))
                        {
                            rec.kv_blocks = kv_blocks;
                        }
                        return GdnPinOutcome::Refreshed;
                    }
                } else if self.gdn_pin_n.load(Ordering::Relaxed) < cap {
                    if sum.saturating_add(kv_blocks) > budget {
                        refusal = GdnPinOutcome::KvBudget;
                    } else {
                        pins.entry(key).or_default().push(GdnPinRecord {
                            prefix: prefix.to_vec(),
                            kv_blocks,
                            retaining: false,
                        });
                        let count = self.gdn_pin_n.fetch_add(1, Ordering::Relaxed) + 1;
                        tracing::debug!(
                            event = "gdn_pin_registered",
                            pos = prefix.len(),
                            kv_blocks,
                            count,
                            cap,
                        );
                        return GdnPinOutcome::Pinned;
                    }
                } else {
                    refusal = GdnPinOutcome::CapFull;
                }
            }
            if attempt == 0 {
                self.sweep_stale_gdn_pins();
            }
        }
        tracing::debug!(
            event = "gdn_pin_refused",
            pos = prefix.len(),
            count = self.gdn_pin_n.load(Ordering::Relaxed),
            cap,
            kv_budget = refusal == GdnPinOutcome::KvBudget,
        );
        refusal
    }

    /// KV-block budget of the registered pins (WP4b; formula owner WP2
    /// `pin_kv_budget_blocks`, WP5 calls this setter). Unset = `usize::MAX`.
    pub fn set_gdn_pin_kv_budget(&self, blocks: usize) {
        self.gdn_pin_kv_budget.store(blocks, Ordering::Relaxed);
    }

    /// Would a new pin of `kv_blocks` fit the KV budget next to the
    /// registered pins?
    pub fn gdn_pin_kv_fits(&self, kv_blocks: usize) -> bool {
        let budget = self.gdn_pin_kv_budget.load(Ordering::Relaxed);
        self.gdn_pin_kv_blocks().saturating_add(kv_blocks) <= budget
    }

    /// Positions of `entry`'s resident snapshots that are GDN-pinned
    /// (ascending, deduplicated). Count 0 = one relaxed load.
    fn pinned_positions_of_entry(&self, full_path: &[TokenId], entry: &PrefixEntry) -> Vec<usize> {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return Vec::new();
        }
        let mut v: Vec<usize> = entry
            .gdn_slot_ids
            .iter()
            .map(|(p, _)| *p)
            .filter(|p| self.is_gdn_pinned(full_path, *p))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Does `entry` (stored at `full_path`) hold a live GDN-pinned pair?
    fn entry_holds_gdn_pin(&self, full_path: &[TokenId], entry: &PrefixEntry) -> bool {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return false;
        }
        entry
            .gdn_slot_ids
            .iter()
            .any(|(p, _)| self.is_gdn_pinned(full_path, *p))
    }

    /// Is `full_path` itself a live pinned prefix (a pinned pair at P == N)?
    fn entry_pinned_at_len(&self, full_path: &[TokenId], entry: &PrefixEntry) -> bool {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let n = full_path.len();
        entry.gdn_slot_ids.iter().any(|(p, _)| *p == n)
            && self.is_gdn_pinned(full_path, n)
    }

    /// Does the leaf at `full_path` hold a live GDN-pinned pair?
    fn leaf_holds_gdn_pin(&self, full_path: &[TokenId]) -> bool {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let Some(node) = self.find_node_at_path_no_touch(full_path) else {
            return false;
        };
        let n = node.read().unwrap();
        n.entry
            .as_ref()
            .is_some_and(|e| self.entry_holds_gdn_pin(full_path, e))
    }

    /// Set / clear the `retaining` mark of the pin at `prefix` (registry
    /// mutex only; called under the taking node's write lock, node -> leaf).
    fn gdn_pin_mark_retaining(&self, prefix: &[TokenId], on: bool) {
        let mut pins = self.gdn_pins.lock().unwrap();
        if let Some(rec) = pins
            .get_mut(&hint_prefix_key(prefix))
            .and_then(|v| v.iter_mut().find(|r| r.prefix == prefix))
        {
            rec.retaining = on;
        }
    }

    /// Clear the `retaining` mark of the pins at `positions` along
    /// `full_path`; a pin for which `live(prefix)` is false is dropped.
    /// `live` runs before the registry mutex is taken (it may walk the tree).
    fn gdn_pin_finish_retain<F: Fn(&[TokenId]) -> bool>(
        &self,
        full_path: &[TokenId],
        positions: &[usize],
        live: F,
    ) {
        for p in positions {
            let prefix = &full_path[..*p];
            let alive = live(prefix);
            let key = hint_prefix_key(prefix);
            let mut pins = self.gdn_pins.lock().unwrap();
            let mut empty = false;
            let mut dropped = false;
            if let Some(v) = pins.get_mut(&key) {
                if let Some(i) = v.iter().position(|r| r.prefix == prefix) {
                    if alive {
                        v[i].retaining = false;
                    } else {
                        v.swap_remove(i);
                        dropped = true;
                    }
                }
                empty = v.is_empty();
            }
            if empty {
                pins.remove(&key);
            }
            if dropped {
                self.gdn_pin_n.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    /// Carve the pinned prefix `tokens[..P]` (P = the deepest pinned
    /// position) out of a taken leaf entry: the retained entry takes E's OWN
    /// refs of `block_refs[l][..P / page_size]` and every pinned
    /// `(pos, slot)` pair (ownership transfer, never `inc_ref`). The caller
    /// removes `kept_ids` / `kept_slots` from its released set.
    fn carve_pinned_prefix(
        &self,
        full_path: &[TokenId],
        entry: &PrefixEntry,
        pinned_pos: &[usize],
    ) -> Option<PinnedCarve> {
        let prefix_len = *pinned_pos.last()?;
        if prefix_len == 0 || prefix_len > full_path.len() {
            return None;
        }
        let pairs: Vec<(usize, GdnSlotId)> = entry
            .gdn_slot_ids
            .iter()
            .filter(|(p, _)| pinned_pos.contains(p))
            .copied()
            .collect();
        if pairs.is_empty() {
            return None;
        }
        let page = entry.page_size as usize;
        let total_blocks = entry.block_refs.first().map_or(0, |l| l.len());
        let kept_blocks = if page == 0 {
            0
        } else {
            (prefix_len / page).min(total_blocks)
        };
        let block_refs: Vec<Vec<BlockId>> = entry
            .block_refs
            .iter()
            .map(|l| l[..kept_blocks.min(l.len())].to_vec())
            .collect();
        let kept_ids: std::collections::HashSet<BlockId> =
            block_refs.iter().flat_map(|l| l.iter().copied()).collect();
        let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let kept_slot_list: Vec<GdnSlotId> = pairs
            .iter()
            .filter(|(_, s)| seen.insert(s.0))
            .map(|(_, s)| *s)
            .collect();
        let kept_slots: std::collections::HashSet<u32> =
            kept_slot_list.iter().map(|s| s.0).collect();
        let total_slots = entry
            .gdn_slot_ids
            .iter()
            .map(|(_, s)| s.0)
            .collect::<std::collections::HashSet<u32>>()
            .len()
            .max(1);
        let kv_bytes = if total_blocks > 0 {
            (entry.meta.kv_bytes as u128 * kept_blocks as u128 / total_blocks as u128) as usize
        } else {
            0
        };
        let gdn_bytes =
            (entry.meta.gdn_bytes as u128 * kept_slots.len() as u128 / total_slots as u128) as usize;
        // F2: a snapshot at P is only usable with the device KV of
        // tokens[..P]. Retain only a Resident/Backed entry whose every layer
        // holds >= P / page real blocks; anything else is released whole.
        let tier_ok = matches!(entry.meta.tier, Tier::Resident | Tier::Backed);
        let covered = page > 0
            && kept_blocks > 0
            && kept_blocks * page >= prefix_len
            && !entry.block_refs.is_empty()
            && entry.block_refs.iter().all(|l| l.len() >= kept_blocks);
        if !tier_ok || !covered {
            return None;
        }
        let token_len = prefix_len;
        // Field-by-field, mirroring how `remove_leaf_inline` treats each:
        // block ids + slots are owned (carved); disk / host ids are released
        // wholesale by the caller (not carried); `mtp_block_refs` and
        // `swa_window_ids` are never released by it (non-owning) -> the
        // former is carved by length, the latter dropped with `kv_disk_id`.
        let retained = PrefixEntry {
            token_len,
            meta: PrefixMeta {
                ref_count: AtomicU32::new(0),
                kv_bytes,
                gdn_bytes,
                kv_host_bytes: 0,
                gdn_host_bytes: 0,
                pinned: AtomicU32::new(entry.meta.pinned_after_rewrite()),
                tier: Tier::Resident,
                ..PrefixMeta::copy_of(&entry.meta)
            },
            block_refs,
            gdn_slot_ids: pairs,
            page_size: entry.page_size,
            mtp_filled: entry.mtp_filled,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: entry
                .mtp_block_refs
                .iter()
                .take(kept_blocks)
                .copied()
                .collect(),
        };
        Some(PinnedCarve {
            retained,
            prefix_len,
            positions: pinned_pos.to_vec(),
            kept_ids,
            kept_slots,
            kept_slot_list,
        })
    }

    /// Is the snapshot at `pos` of an entry whose path is `full_path` pinned?
    /// Leaf-mutex only: safe under node / `mamba_lru` locks. Count 0 = one
    /// relaxed load.
    pub fn is_gdn_pinned(&self, full_path: &[TokenId], pos: usize) -> bool {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return false;
        }
        if pos == 0 || pos > full_path.len() {
            return false;
        }
        let prefix = &full_path[..pos];
        let pins = self.gdn_pins.lock().unwrap();
        pins.get(&hint_prefix_key(prefix))
            .is_some_and(|v| v.iter().any(|r| r.prefix == prefix))
    }

    /// Pinned snapshot positions along `full_path` (ascending). Leaf-mutex
    /// only.
    pub fn gdn_pinned_positions(&self, full_path: &[TokenId]) -> Vec<usize> {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return Vec::new();
        }
        let pins = self.gdn_pins.lock().unwrap();
        let mut out: Vec<usize> = pins
            .values()
            .flatten()
            .filter(|r| full_path.starts_with(&r.prefix))
            .map(|r| r.prefix.len())
            .collect();
        out.sort_unstable();
        out
    }

    /// Number of LIVE pins (a resident `(pos, slot)` exists under the
    /// prefix); stale pins are dropped here. Walks the tree under node read
    /// locks without the registry mutex held.
    pub fn gdn_pin_count(&self) -> usize {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        self.sweep_stale_gdn_pins();
        self.gdn_pin_n.load(Ordering::Relaxed)
    }

    /// Sum of `kv_blocks` over the registered pins (WP4b's KV budget input).
    pub fn gdn_pin_kv_blocks(&self) -> usize {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let pins = self.gdn_pins.lock().unwrap();
        pins.values().flatten().map(|r| r.kv_blocks).sum()
    }

    /// Drop every registered pin that has no resident `(pos, slot)` under its
    /// prefix (and is not mid-retain). Returns the number dropped.
    fn sweep_stale_gdn_pins(&self) -> usize {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return 0;
        }
        let candidates: Vec<Vec<TokenId>> = {
            let pins = self.gdn_pins.lock().unwrap();
            pins.values()
                .flatten()
                .filter(|r| !r.retaining)
                .map(|r| r.prefix.clone())
                .collect()
        };
        let dead: Vec<Vec<TokenId>> = candidates
            .into_iter()
            .filter(|p| !self.gdn_pin_live_in_tree(p))
            .collect();
        if dead.is_empty() {
            return 0;
        }
        let mut dropped = 0usize;
        let mut pins = self.gdn_pins.lock().unwrap();
        for prefix in dead {
            let key = hint_prefix_key(&prefix);
            let mut empty = false;
            if let Some(v) = pins.get_mut(&key) {
                if let Some(i) = v.iter().position(|r| r.prefix == prefix && !r.retaining) {
                    v.swap_remove(i);
                    dropped += 1;
                }
                empty = v.is_empty();
            }
            if empty {
                pins.remove(&key);
            }
        }
        if dropped > 0 {
            self.gdn_pin_n.fetch_sub(dropped, Ordering::Relaxed);
        }
        dropped
    }

    /// Is there an entry whose path starts with `prefix` and that holds a
    /// resident GDN snapshot at `prefix.len()`? Per-node read locks only, one
    /// at a time; no registry mutex.
    fn gdn_pin_live_in_tree(&self, prefix: &[TokenId]) -> bool {
        let pos = prefix.len();
        let mut current = self.root.clone();
        let mut remaining = prefix;
        while !remaining.is_empty() {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&remaining[0]).cloned()
            };
            let Some(child) = child else { return false };
            let edge_len = {
                let c = child.read().unwrap();
                let l = c.tokens.len();
                let m = l.min(remaining.len());
                if l == 0 || c.tokens[..m] != remaining[..m] {
                    return false;
                }
                l
            };
            current = child;
            if edge_len >= remaining.len() {
                break;
            }
            remaining = &remaining[edge_len..];
        }
        let mut stack = vec![current];
        while let Some(arc) = stack.pop() {
            let node = arc.read().unwrap();
            if node
                .entry
                .as_ref()
                .is_some_and(|e| e.gdn_slot_ids.iter().any(|(p, _)| *p == pos))
            {
                return true;
            }
            stack.extend(node.children.values().cloned());
        }
        false
    }

    /// Slot ids of `entry` (the entry stored at `full_path`) that hold a
    /// pinned position. A slot kept at any pinned position is kept whole.
    fn pinned_slot_set(
        &self,
        full_path: &[TokenId],
        entry: &PrefixEntry,
    ) -> std::collections::HashSet<u32> {
        let mut out = std::collections::HashSet::new();
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return out;
        }
        for (p, s) in entry.gdn_slot_ids.iter() {
            if self.is_gdn_pinned(full_path, *p) {
                out.insert(s.0);
            }
        }
        out
    }

    /// Drop pinned positions from a spill offer (a pinned position is never
    /// offered to a spill hook, plan §K4). `None` = nothing pinned, use the
    /// input unchanged.
    fn unpinned_spill_offer(
        &self,
        slots: &[GdnSlotId],
        full_path: &[TokenId],
        positions: &[usize],
    ) -> Option<(Vec<GdnSlotId>, Vec<usize>)> {
        if self.gdn_pin_n.load(Ordering::Relaxed) == 0 {
            return None;
        }
        if !positions.iter().any(|p| self.is_gdn_pinned(full_path, *p)) {
            return None;
        }
        let mut s_out = Vec::new();
        let mut p_out = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            if self.is_gdn_pinned(full_path, *p) {
                tracing::trace!(
                    event = "gdn_pin_skip",
                    pos = *p,
                    count = self.gdn_pin_n.load(Ordering::Relaxed),
                    cap = self.gdn_pin_cap.load(Ordering::Relaxed),
                );
            } else {
                s_out.push(slots[i]);
                p_out.push(*p);
            }
        }
        Some((s_out, p_out))
    }

    /// placement_hints: currently charged pin bytes (admin + hint pins).
    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes.load(Ordering::Relaxed) as u64
    }

    /// Eviction picks that skipped a pinned candidate since creation.
    pub fn evict_pinned_skips(&self) -> u64 {
        self.evict_pinned_skips.load(Ordering::Relaxed)
    }

    /// placement_hints: the configured pin budget in bytes (0 = unconfigured).
    pub fn pin_budget(&self) -> u64 {
        self.pin_budget_bytes.load(Ordering::Relaxed) as u64
    }

    /// placement_hints (p3): take the no-TTL
    /// `FastHierarchy` hint pin on the entry at exactly `tokens`, charging
    /// `charge` bytes (the node's incremental share, computed by the caller)
    /// only when the node has no `PinRecord` yet; a node already pinned (by
    /// another plan or an admin pin) adds 0 and just gains the hint hold.
    fn pin_hint_node(&self, tokens: &[TokenId], charge: usize) -> PinOutcome {
        self.expire_pins();
        let Some(entry) = self.find_exact_entry_no_touch(tokens) else {
            return PinOutcome::NotFound;
        };
        let mut pins = self.pins.lock().unwrap();
        if let Some(record) = pins.get_mut(tokens) {
            record.hint_held = true;
            // Self-healing re-assert (an overwrite installs a PIN_NONE entry).
            entry.meta.pinned.store(
                match record.mode {
                    PinMode::FastHierarchy => PrefixMeta::PIN_GPU_RESIDENT,
                    PinMode::DeviceOnly => PrefixMeta::PIN_DEVICE_ONLY,
                },
                Ordering::Relaxed,
            );
            return PinOutcome::Refreshed;
        }
        if !matches!(entry.meta.tier, Tier::Resident | Tier::HostResident) {
            return PinOutcome::NotResident;
        }
        self.insert_new_pin(
            &mut pins,
            tokens,
            &entry,
            charge,
            None,
            PinMode::FastHierarchy,
            false,
        )
    }

    /// placement_hints: drop the hint hold on the pin at `tokens` (the last
    /// p3 ref on the node went). The record is removed (budget uncharged,
    /// entry back to `PIN_NONE`) unless an admin pin still holds it, in which
    /// case the admin pin keeps the record and its charge.
    fn release_hint_pin(&self, tokens: &[TokenId]) {
        let mut pins = self.pins.lock().unwrap();
        let Some(record) = pins.get_mut(tokens) else {
            return;
        };
        if !record.hint_held {
            return;
        }
        // A concurrent p3 acquire may have re-taken the node between our
        // 1 -> 0 and this lock (its increment precedes its `pin_hint_node`,
        // which needs `pins`): keep the record, its charge and `hint_held`.
        let live = self.find_exact_entry_no_touch(tokens);
        if live
            .as_ref()
            .is_some_and(|e| e.meta.hint_p3_refs.load(Ordering::Relaxed) > 0)
        {
            return;
        }
        record.hint_held = false;
        if record.admin_held {
            return;
        }
        let record = pins.remove(tokens).unwrap();
        self.pinned_bytes.fetch_sub(record.bytes, Ordering::Relaxed);
        self.pin_count.fetch_sub(1, Ordering::Relaxed);
        if record.mode == PinMode::DeviceOnly {
            self.device_pinned_bytes
                .fetch_sub(record.bytes, Ordering::Relaxed);
        }
        // PIN_NONE store stays under `pins` so a concurrent `pin_hint_node` ->
        // `insert_new_pin` right after the unlock cannot be clobbered.
        if let Some(entry) = live {
            entry
                .meta
                .pinned
                .store(PrefixMeta::PIN_NONE, Ordering::Relaxed);
        }
        drop(pins);
    }

    /// D12: walk the tree along `tokens` looking for an entry whose full
    /// path is EXACTLY `tokens` (not a shorter or longer ancestor/descendant
    /// match). Unlike `match_prefix_and_lock`, this never touches
    /// `hit_count`/`last_access` on any node it visits, never bumps
    /// `lock_ref`/`ref_count`/the issue-#520 counters, and never moves the
    /// GDN LRU — it is a pure read-only lookup for the `acquire_session_ref`/
    /// `release_session_ref` control-plane verbs, which must have zero
    /// lookup side effects (an exact match is required so those verbs can
    /// never accidentally mutate priority/session_ref on an unrelated
    /// ancestor or descendant node — see D12 red-team R1/R3).
    fn find_exact_entry_no_touch(&self, tokens: &[TokenId]) -> Option<Arc<PrefixEntry>> {
        if tokens.is_empty() {
            return None;
        }
        let mut current = self.root.clone();
        let mut remaining = tokens;
        loop {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&remaining[0]).cloned()
            };
            let child = child?;
            let (match_len, is_partial, entry_opt) = {
                let child_node = child.read().unwrap();
                let edge_len = child_node.tokens.len();
                let cmp_len = edge_len.min(remaining.len());
                let mut m = 0;
                while m < cmp_len && child_node.tokens[m] == remaining[m] {
                    m += 1;
                }
                (m, m < edge_len, child_node.entry.clone())
            };
            if is_partial {
                // Query diverges from, or ends inside, this edge before it
                // reaches the next entry node — can't be an exact match.
                return None;
            }
            remaining = &remaining[match_len..];
            if remaining.is_empty() {
                return match entry_opt {
                    Some(entry) if entry.token_len == tokens.len() => Some(entry),
                    _ => None,
                };
            }
            current = child;
        }
    }

    /// D12: acquire a session reference on the entry located at EXACTLY
    /// `tokens` (not a shorter or longer prefix/descendant match — see
    /// `find_exact_entry_no_touch`), raising its priority to
    /// `max(current, priority)` (OQ-1 max-high-water — concurrent sessions
    /// of differing priority never lower each other's protection).
    /// `priority` is a plain `u32` (`PrefixMeta::PRIO_*`); no `SessionId`
    /// type crosses this boundary (D9 layering). This is a genuinely
    /// non-touching lookup: it never perturbs `hit_count`/`last_access` or
    /// any other match-counter on any node (§3.4 shallow-immunity must not
    /// be undermined via the back door). Returns `true` if an exact-match
    /// entry was found and updated.
    ///
    /// **Known, accepted race (red-team R2):** `session_ref.fetch_add` and
    /// `priority.fetch_max` are two independent relaxed ops, not one atomic
    /// transaction. A `release_session_ref` racing between them can observe
    /// a transient refcount and reset priority to `PRIO_NORMAL` while this
    /// acquire's ref is still logically live, or a concurrent acquire/release
    /// pair can otherwise briefly desynchronize the two fields. This is
    /// fail-open (loses/gains protection early, never corrupts the
    /// refcount — `session_ref` itself never over/underflows) and matches
    /// OQ-1's own "lazy" characterization. Not fixed with a per-entry lock:
    /// D11 explicitly forbids adding locks to new component slot state
    /// (locking stays solely at `RadixNode.lock_ref`). Acceptable for a
    /// priority *hint* (§1.1); revisit only if a future caller needs a hard
    /// guarantee.
    ///
    /// No longer the recommended way to raise priority *alone* — use
    /// `raise_path_priority` for that (it takes and releases no session
    /// reference). This remains correct for a session that genuinely wants
    /// to hold a reference alongside raising priority.
    pub fn acquire_session_ref(&self, tokens: &[TokenId], priority: u32) -> bool {
        match self.find_exact_entry_no_touch(tokens) {
            Some(entry) => {
                entry.meta.session_ref.fetch_add(1, Ordering::Relaxed);
                entry.meta.priority.fetch_max(priority, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// Raise ONLY `priority` on the entry located at EXACTLY `tokens` (same
    /// non-touching exact-match lookup as `acquire_session_ref`/
    /// `pin_with_ttl` — `find_exact_entry_no_touch`), to
    /// `max(current, priority)`. Takes and releases NO session reference and
    /// never reads or writes `session_ref`. Returns `true` iff an
    /// exact-match entry was found.
    ///
    /// Deliberately NOT paired with acquire/release: acquire_session_ref +
    /// release_session_ref is for a session that wants to both hold a
    /// reference AND set a priority floor; this is for raising priority
    /// alone without taking on refcount bookkeeping (needed because
    /// acquire-then-immediately-release as a priority-only trick has its own
    /// bug — if `session_ref` is already 0 at acquire time, the paired
    /// release observes 1->0 and RESETS priority to `PRIO_NORMAL`, undoing
    /// the raise it was supposed to perform).
    ///
    /// Race note (corrected by red-team F3 — do NOT re-simplify this to "a
    /// strict subset of `acquire_session_ref`'s R2 note"; that framing does
    /// not survive re-derivation): the lookup inherits exactly the
    /// already-accepted R1/R3 exact-match races, nothing new there. But the
    /// CONSEQUENCE of losing a race against a concurrent last-release is
    /// worse here than for R2, not merely identical: `acquire_session_ref`'s
    /// R2 loser still holds `session_ref > 0`, so it can re-raise on its
    /// next acquire, keeps the refcount tie-break, and still blocks a
    /// `ReleasedLast` for other holders — fail-open and self-healing. A
    /// `raise_path_priority` caller holds no ref at all, so a concurrent
    /// unrelated session's last release can silently wipe this call's
    /// effect with no path to detect or retry it, and this is NOT limited
    /// to a race window — it is DETERMINISTIC and reachable single-threaded
    /// any time another session holds the actual last ref on a shared
    /// prefix node (the common case this function exists for, not an edge
    /// case): raise here, then that session's ordinary `release_session`
    /// resets priority to `PRIO_NORMAL` via the `ReleasedLast` arm below,
    /// unconditionally, regardless of this call's raise. `raise_path_priority`
    /// returns only "was an entry found", not "priority is now >= what was
    /// requested" — a caller cannot even detect this happened.
    ///
    /// Residual, empirically the DOMINANT risk (corrected direction, not
    /// "priority persists too long with no reset" as an earlier draft of
    /// this note claimed — the observed problem is the raise not persisting
    /// long enough): a raise on an entry with a genuine live ref is
    /// clobbered by that ref's own last release, per the paragraph above.
    /// The opposite case (raise on `session_ref == 0`, no paired reset ever
    /// fires, priority persists until something else touches the entry) is
    /// bounded and accepted: priority is a hint (not correctness-affecting),
    /// immunity from it is depth-gated (`priority_immune`, requires
    /// `token_len >= PRIORITY_IMMUNITY_MIN_TOKENS`) and last-resort (never a
    /// hard veto — forward progress is proven elsewhere), and
    /// `session_ref == 0` also loses the tertiary eviction tie-break,
    /// biasing such an entry back toward eviction rather than away from it.
    /// Fixing the dominant risk needs either a way to report the post-call
    /// priority so a caller can retry, or a CAS-guarded reset in
    /// `release_session_ref` that only clears priority it can attribute to
    /// itself — neither attempted in this commit.
    pub fn raise_path_priority(&self, tokens: &[TokenId], priority: u32) -> bool {
        debug_assert!(
            priority <= PrefixMeta::PRIO_HIGH,
            "raise_path_priority: {priority} exceeds the known PRIO_* range; \
             nothing can ever lower a ref-free raise, so an out-of-range \
             value permanently parks this entry in the immune class"
        );
        match self.find_exact_entry_no_touch(tokens) {
            Some(entry) => {
                entry.meta.priority.fetch_max(priority, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// D12: release a session reference acquired via `acquire_session_ref`.
    /// Requires an EXACT match on `tokens` (see `find_exact_entry_no_touch`);
    /// this is what makes acquire/release a correctly paired operation —
    /// they always resolve to the same node. Saturates at 0 (never
    /// underflows). When the release brings `session_ref` back to 0,
    /// priority resets to `PRIO_NORMAL` (OQ-1) — there is deliberately no
    /// bare `set_priority`: acquire/release is the only way to raise
    /// priority via a ref, so it always has a paired reset. This is a
    /// genuinely non-touching lookup: it never perturbs `hit_count`/
    /// `last_access` or any other match-counter on any node.
    ///
    /// Returns a `ReleaseRefOutcome`. Only `ReleaseRefOutcome::ReleasedLast`
    /// authorizes a caller to unpin or demote the path — any other outcome
    /// means another session may still be relying on this path's pin/tier
    /// state, and a caller that unpins/demotes anyway violates the "shared
    /// prefix nodes are only unreferenced, never force-freed" contract
    /// (session-aware-cache-lifecycle.md's `release_session` verb).
    /// `ReleaseRefOutcome::NoRefHeld` deliberately does NOT reset priority —
    /// contrast with `ReleaseRefOutcome::ReleasedLast`, which does.
    pub fn release_session_ref(&self, tokens: &[TokenId]) -> ReleaseRefOutcome {
        match self.find_exact_entry_no_touch(tokens) {
            Some(entry) => {
                let prev = entry
                    .meta
                    .session_ref
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                        if v == 0 { None } else { Some(v - 1) }
                    });
                match prev {
                    Ok(1) => {
                        entry.meta.priority.store(PrefixMeta::PRIO_NORMAL, Ordering::Relaxed);
                        ReleaseRefOutcome::ReleasedLast
                    }
                    Ok(_) => ReleaseRefOutcome::Released,
                    Err(_) => ReleaseRefOutcome::NoRefHeld,
                }
            }
            None => ReleaseRefOutcome::NotFound,
        }
    }

    /// placement_hints path-walk helper: walk `tokens` from the root and
    /// return, per path node, `(prefix token length, node)`. Match-only: no
    /// insert, no LRU touch, no counter touch. `None` when the path does not
    /// consume whole edges down to its end (diverges or ends inside an edge).
    fn walk_path_nodes_no_touch(
        &self,
        tokens: &[TokenId],
    ) -> Option<Vec<(usize, Arc<RwLock<RadixNode>>)>> {
        let (out, complete) = self.walk_path_prefix_no_touch(tokens);
        complete.then_some(out)
    }

    /// Longest resolvable prefix of `tokens` (whole edges), root first, and
    /// whether the whole path was consumed (`false` for empty `tokens`).
    fn walk_path_prefix_no_touch(
        &self,
        tokens: &[TokenId],
    ) -> IndexedNodes {
        let mut out = Vec::new();
        if tokens.is_empty() {
            return (out, false);
        }
        let mut current = self.root.clone();
        let mut consumed = 0usize;
        while consumed < tokens.len() {
            let child = {
                let node = current.read().unwrap();
                node.children.get(&tokens[consumed]).cloned()
            };
            let Some(child) = child else {
                return (out, false);
            };
            let edge_len = {
                let n = child.read().unwrap();
                let rest = &tokens[consumed..];
                if n.tokens.len() > rest.len() || n.tokens[..] != rest[..n.tokens.len()] {
                    return (out, false);
                }
                n.tokens.len()
            };
            consumed += edge_len;
            out.push((consumed, child.clone()));
            current = child;
        }
        (out, true)
    }

    /// placement_hints (C-RADIX): take this plan's references on every
    /// entry-bearing node of the root-to-`tokens` path.
    ///
    /// - tier 1: `session_ref` +1 only (plain LRU, `PRIO_NORMAL`).
    /// - tier 2: `session_ref` +1, `hint_p2_refs` +1 and `PRIO_HIGH` on every
    ///   path node (last-resort eviction class, no depth gate).
    /// - tier 3: `session_ref` +1, `hint_p3_refs` +1 and, on the node's first
    ///   p3 ref, a no-TTL `PinMode::FastHierarchy` pin. All-or-nothing: the
    ///   first `OverBudget` rolls back every ref (and new pin) this call took.
    ///   A node whose first p3 ref cannot be pinned also rolls everything
    ///   back: `NotPinnable` when its entry exists but is not resident (any
    ///   position, path end included); `NotFound` for the path-end node with
    ///   no exact entry, `NotPinnable` for a mid-path one.
    ///
    /// A tier above 3 is treated as 3, 0 as 1. Non-touching (no hit/LRU bump).
    ///
    /// Unchecked wrapper: production plan-hint code calls the `_held` forms only.
    pub fn acquire_path_refs(&self, tokens: &[TokenId], tier: u8) -> PathRefOutcome {
        self.acquire_path_refs_held(tokens, tier).0
    }

    /// `acquire_path_refs` that also returns the hold it took: per node it took
    /// refs on, `(prefix len, hint_gen)` (the node's `hint_gen` is stamped
    /// CAS 0 -> fresh). Empty unless the outcome is `Applied`. Release with
    /// `release_path_refs_held` so only these exact entries are touched.
    pub fn acquire_path_refs_held(
        &self,
        tokens: &[TokenId],
        tier: u8,
    ) -> (PathRefOutcome, PathHold) {
        let Some(path) = self.walk_path_nodes_no_touch(tokens) else {
            return (PathRefOutcome::NotFound, Vec::new());
        };
        let last = path.len().saturating_sub(1);
        let end_has_entry = path
            .last()
            .is_some_and(|(_, n)| n.read().unwrap().entry.is_some());
        if !end_has_entry {
            return (PathRefOutcome::NotFound, Vec::new());
        }
        let tier = tier.clamp(1, 3);
        let mut nodes = 0usize;
        let mut hold: PathHold = Vec::new();
        // (prefix len, node, hint_gen, pin newly created by this call): rollback
        // record. Resolved to the node's CURRENT entry at undo time.
        let mut acquired: Vec<(usize, Arc<RwLock<RadixNode>>, u64, bool)> = Vec::new();
        // KV bytes of the nearest entry-bearing ancestor: a node's `kv_bytes`
        // cover its whole prefix, so its incremental p3 charge subtracts them.
        let mut prev_kv = 0usize;
        for (i, (plen, node)) in path.iter().enumerate() {
            // Stamp and increments happen under the node READ lock. An
            // entry rewrite (`copy_of`: GDN strip, demote, tier flip) needs the
            // node WRITE lock, so it either precedes this block (we read the new
            // entry) or follows it (the copy carries the gen and every ref).
            // The p3 pin call below runs after the guard is dropped: it takes
            // node read locks itself (recursive read + waiting writer can
            // deadlock on Windows SRWLock).
            let (hgen, p3_first, charge) = {
                let g = node.read().unwrap();
                let Some(entry) = g.entry.as_ref() else {
                    continue;
                };
                let m = &entry.meta;
                let node_kv = m.kv_bytes + m.kv_host_bytes;
                let charge = m.gdn_bytes + m.gdn_host_bytes + node_kv.saturating_sub(prev_kv);
                prev_kv = node_kv;
                let fresh = next_hint_gen();
                let hgen = match m.hint_gen.compare_exchange(
                    0,
                    fresh,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => fresh,
                    Err(winner) => winner,
                };
                m.session_ref.fetch_add(1, Ordering::Relaxed);
                let mut p3_first = false;
                match tier {
                    2 => {
                        m.hint_p2_refs.fetch_add(1, Ordering::Relaxed);
                        m.priority
                            .fetch_max(PrefixMeta::PRIO_HIGH, Ordering::Relaxed);
                    }
                    3 => {
                        p3_first = m.hint_p3_refs.fetch_add(1, Ordering::Relaxed) == 0;
                    }
                    _ => {}
                }
                (hgen, p3_first, charge)
            };
            #[cfg(test)]
            if let Some(h) = ACQUIRE_STEP_HOOK.with(|c| c.get()) {
                h(self, *plen);
            }
            let mut pinned_new = false;
            if p3_first {
                match self.pin_hint_node(&tokens[..*plen], charge) {
                    PinOutcome::Pinned | PinOutcome::Refreshed => pinned_new = true,
                    PinOutcome::OverBudget {
                        requested,
                        pinned,
                        budget,
                    } => {
                        acquired.push((*plen, node.clone(), hgen, false));
                        self.rollback_path_refs(tokens, tier, &acquired);
                        return (
                            PathRefOutcome::OverBudget {
                                requested,
                                pinned,
                                budget,
                            },
                            Vec::new(),
                        );
                    }
                    outcome @ (PinOutcome::NotFound | PinOutcome::NotResident) => {
                        acquired.push((*plen, node.clone(), hgen, false));
                        self.rollback_path_refs(tokens, tier, &acquired);
                        // An entry exists but cannot take the pin
                        // (e.g. demoted to disk): NotPinnable at any
                        // position, so the caller degrades instead of
                        // skipping a path it then releases.
                        return (
                            if i == last && matches!(outcome, PinOutcome::NotFound) {
                                PathRefOutcome::NotFound
                            } else {
                                PathRefOutcome::NotPinnable
                            },
                            Vec::new(),
                        );
                    }
                }
            }
            hold.push((*plen, hgen));
            nodes += 1;
            acquired.push((*plen, node.clone(), hgen, pinned_new));
        }
        (PathRefOutcome::Applied { nodes }, hold)
    }

    /// Undo the refs `acquire_path_refs` took so far (p3 failure path). Each
    /// record is resolved to the node's current entry and skipped when its
    /// `hint_gen` no longer matches (evicted and re-inserted meanwhile).
    fn rollback_path_refs(
        &self,
        tokens: &[TokenId],
        tier: u8,
        acquired: &[(usize, Arc<RwLock<RadixNode>>, u64, bool)],
    ) {
        for (plen, node, hgen, pinned_new) in acquired.iter().rev() {
            if let Some(entry) = node.read().unwrap().entry.as_ref() {
                let m = &entry.meta;
                if m.hint_gen.load(Ordering::Relaxed) == *hgen {
                    m.session_ref
                        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1))
                        .ok();
                    match tier {
                        2 => {
                            m.hint_p2_refs
                                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                    v.checked_sub(1)
                                })
                                .ok();
                        }
                        3 => {
                            m.hint_p3_refs
                                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                                    v.checked_sub(1)
                                })
                                .ok();
                        }
                        _ => {}
                    }
                }
            }
            if *pinned_new {
                self.release_hint_pin(&tokens[..*plen]);
            }
        }
    }

    /// placement_hints (C-RADIX): drop this plan's `session_ref` and tier ref
    /// (`tier` = the tier being released; 0 is treated as 1) on every
    /// entry-bearing node of the path, leaf first. The last p3 ref on a node
    /// unpins it. After the decrement a node is released NOW only when no
    /// other holder remains (`session_ref`, both tier refs all 0, and the
    /// existing `is_evictable` / `is_gdn_strippable` predicate holds, which
    /// also covers an admin pin and a running request's `ref_count` /
    /// `lock_ref`): a childless node is freed (KV + GDN), a node with children
    /// has its GDN snapshot stripped (KV stays, children need the prefix).
    /// Every other node is left to ordinary LRU and counted in `shared_kept`.
    /// Leaf-first order means a parent that became childless in this call is
    /// judged as a leaf. Must not be called while holding the coordinator
    /// lock (`remove_leaf` fires the block release hook).
    ///
    /// Unchecked wrapper: releases whatever generation each node carries now;
    /// production plan-hint code calls `release_path_refs_held` only.
    pub fn release_path_refs(&self, tokens: &[TokenId], tier: u8) -> ReleasePathReport {
        self.release_path_refs_held(tokens, tier, &self.path_hold(tokens))
    }

    /// Current `(prefix len, hint_gen)` of every entry-bearing node with a
    /// non-zero generation on the longest resolvable prefix of `tokens`.
    fn path_hold(&self, tokens: &[TokenId]) -> PathHold {
        let (path, _) = self.walk_path_prefix_no_touch(tokens);
        path.iter()
            .filter_map(|(plen, n)| {
                let g = n
                    .read()
                    .unwrap()
                    .entry
                    .as_ref()?
                    .meta
                    .hint_gen
                    .load(Ordering::Relaxed);
                (g != 0).then_some((*plen, g))
            })
            .collect()
    }

    /// True when the exact entry at `tokens` exists and its `hint_gen` equals
    /// the hold's `(tokens.len(), gen)` element (gen 0 never matches).
    pub fn hold_is_current(&self, tokens: &[TokenId], hold: &[(usize, u64)]) -> bool {
        let Some(entry) = self.find_exact_entry_no_touch(tokens) else {
            return false;
        };
        let g = entry.meta.hint_gen.load(Ordering::Relaxed);
        g != 0 && hold.iter().any(|&(l, hg)| l == tokens.len() && hg == g)
    }

    /// `release_path_refs` restricted to the entries `hold` recorded: walks the
    /// longest resolvable prefix of `tokens` (leaf first) and touches a node only
    /// when it carries an entry whose prefix length is in `hold` and whose
    /// `hint_gen` equals the recorded generation. Any other node (evicted and
    /// re-inserted, never held) is neither decremented, unpinned nor freed.
    pub fn release_path_refs_held(
        &self,
        tokens: &[TokenId],
        tier: u8,
        hold: &[(usize, u64)],
    ) -> ReleasePathReport {
        let mut report = ReleasePathReport::default();
        let (path, _) = self.walk_path_prefix_no_touch(tokens);
        let dec = |a: &AtomicU32| {
            a.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1))
        };
        for (plen, node) in path.iter().rev() {
            // Mirror of the acquire: gen check, decrements and the priority
            // reset all happen under the node READ lock on the entry read under
            // it. An entry rewrite (`copy_of`, insert-overwrite) needs the node
            // WRITE lock, so it either precedes this block (we hit the new
            // entry) or follows it (the copy carries the decremented counts).
            // `release_hint_pin` runs after the guard is dropped: it takes the
            // `pins` mutex and node read locks itself (recursive read + waiting
            // writer can deadlock on Windows SRWLock).
            let (p3_last, sref, p2, p3) = {
                let g = node.read().unwrap();
                let Some(entry) = g.entry.as_ref() else {
                    continue;
                };
                let m = &entry.meta;
                let hg = m.hint_gen.load(Ordering::Relaxed);
                if hg == 0 || !hold.iter().any(|&(l, h)| l == *plen && h == hg) {
                    continue;
                }
                let _ = dec(&m.session_ref);
                let mut p3_last = false;
                match tier {
                    2 => {
                        let _ = dec(&m.hint_p2_refs);
                    }
                    3 => {
                        p3_last = dec(&m.hint_p3_refs) == Ok(1);
                    }
                    _ => {}
                }
                let sref = m.session_ref.load(Ordering::Relaxed);
                let p2 = m.hint_p2_refs.load(Ordering::Relaxed);
                let p3 = m.hint_p3_refs.load(Ordering::Relaxed);
                if sref == 0 && p2 == 0 {
                    m.priority
                        .store(PrefixMeta::PRIO_NORMAL, Ordering::Relaxed);
                }
                (p3_last, sref, p2, p3)
            };
            report.nodes += 1;
            #[cfg(test)]
            if let Some(h) = RELEASE_STEP_HOOK.with(|c| c.get()) {
                h(self, *plen);
            }
            if p3_last {
                self.release_hint_pin(&tokens[..*plen]);
            }
            if sref > 0 || p2 > 0 || p3 > 0 {
                report.shared_kept += 1;
                continue;
            }
            let prefix = &tokens[..*plen];
            let (is_leaf, evictable, strippable, has_slots) = {
                let n = node.read().unwrap();
                (
                    n.is_leaf(),
                    n.is_evictable(),
                    n.is_gdn_strippable(),
                    n.entry.as_ref().is_some_and(|e| !e.gdn_slot_ids.is_empty()),
                )
            };
            if is_leaf {
                if evictable {
                    self.remove_leaf(prefix);
                    if node.read().unwrap().entry.is_none() {
                        report.freed += 1;
                    } else {
                        report.shared_kept += 1;
                    }
                } else {
                    report.shared_kept += 1;
                }
            } else if strippable {
                if has_slots && self.must_defer_device_op() {
                    // Issue 507: the strip copies the snapshot to host; off
                    // the device-op thread it is queued, and the node keeps
                    // its slots and refs until the driver runs it.
                    if self.push_deferred_device_op(DeferredDeviceOp::StripGdn(prefix.to_vec())) {
                        report.gdn_strip_deferred += 1;
                    } else {
                        report.shared_kept += 1;
                    }
                } else if has_slots && self.strip_gdn_from_node(prefix) > 0 {
                    report.gdn_stripped += 1;
                }
            } else {
                report.shared_kept += 1;
            }
        }
        report
    }

    /// placement_hints test-only accessor (C-RADIX): per entry-bearing node
    /// of the path, root first, `(hint_p2_refs, hint_p3_refs, pinned)`
    /// (`pinned` = `is_pinned_at_all`). Empty when the path does not resolve.
    pub fn hint_refs_for_test(&self, tokens: &[TokenId]) -> Vec<(u32, u32, bool)> {
        let Some(path) = self.walk_path_nodes_no_touch(tokens) else {
            return Vec::new();
        };
        path.iter()
            .filter_map(|(_, n)| n.read().unwrap().entry.clone())
            .map(|e| {
                (
                    e.meta.hint_p2_refs.load(Ordering::Relaxed),
                    e.meta.hint_p3_refs.load(Ordering::Relaxed),
                    e.meta.is_pinned_at_all(),
                )
            })
            .collect()
    }

    /// D12/R5 test-only accessor: returns `(priority, session_ref)` for the
    /// entry located at EXACTLY `tokens`, or `None` if no exact-match entry
    /// exists. Read-only, non-touching (uses the same lookup as
    /// `acquire_session_ref`/`release_session_ref`).
    pub fn session_ref_for_test(&self, tokens: &[TokenId]) -> Option<(u32, u32)> {
        self.find_exact_entry_no_touch(tokens).map(|entry| {
            (
                entry.meta.priority.load(Ordering::Relaxed),
                entry.meta.session_ref.load(Ordering::Relaxed),
            )
        })
    }

    /// D2 test-only accessor: `meta.pinned` for the entry located at EXACTLY
    /// `tokens`, or `None` if no exact-match entry exists.
    pub fn pin_state_for_test(&self, tokens: &[TokenId]) -> Option<u32> {
        self.find_exact_entry_no_touch(tokens)
            .map(|entry| entry.meta.pinned.load(Ordering::Relaxed))
    }

    /// D2 test-only accessor: current `pinned_bytes` charged against
    /// `pin_budget_bytes`.
    pub fn pinned_bytes_for_test(&self) -> usize {
        self.pinned_bytes.load(Ordering::Relaxed)
    }

    /// docs/architecture/adr-pin-device-only.md §4 test-only accessor:
    /// current `device_pinned_bytes` charged against
    /// `device_pin_budget_bytes`.
    pub fn device_pinned_bytes_for_test(&self) -> usize {
        self.device_pinned_bytes.load(Ordering::Relaxed)
    }

    /// D2 test-only accessor: current number of live `PinRecord`s.
    pub fn pin_count_for_test(&self) -> usize {
        self.pin_count.load(Ordering::Relaxed)
    }

    /// Current number of bytes stored.
    pub fn used_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    /// Number of prefix hits so far.
    pub fn hits(&self) -> u64 {
        self.prefix_hits.load(Ordering::Relaxed)
    }

    /// Number of prefix misses so far.
    pub fn misses(&self) -> u64 {
        self.prefix_misses.load(Ordering::Relaxed)
    }

    /// Number of donor copy operations performed.
    pub fn copies(&self) -> u64 {
        self.donor_copies.load(Ordering::Relaxed)
    }

    /// Issue #520 metric #10 — cumulative lock-ref eviction violations.
    /// Structurally always 0 (the invariant is enforced); a non-zero
    /// value indicates a correctness bug in the eviction path.
    pub fn lock_ref_violations(&self) -> u64 {
        self.lock_ref_violations.load(Ordering::Relaxed)
    }

    /// Issue #520 read-time tree walk for the structural gauges
    /// (#6 `tree_nodes`, #11 `active_references`, #12 `pinned_nodes`).
    /// Returns `(node_count, active_references, pinned_nodes)`.
    ///
    /// This walks the whole tree taking a per-node read lock; it is
    /// invoked ONLY at `/v1/stats` read time, never on the inference hot
    /// path. The three returned values are sampled across the walk under
    /// independent per-node locks, so the result is EVENTUALLY-CONSISTENT
    /// — NOT a coherent atomic point-in-time view (T-05). Under concurrent
    /// insert/evict/split a torn count is possible and acceptable for an
    /// observability gauge.
    pub fn walk_node_stats(&self) -> (u64, u64, u64) {
        fn recurse(
            node_ref: &Arc<RwLock<RadixNode>>,
            nodes: &mut u64,
            active_refs: &mut u64,
            pinned: &mut u64,
        ) {
            // Holding the parent's read lock across this recursive descent
            // is a SANCTIONED, latency-only cost under INV-NODE-ORDER
            // (G-NEW-Y, see `split_node`'s doc comment) — not a correctness
            // issue; do not "fix" this later by symmetry with `split_node`.
            let node = node_ref.read().unwrap_or_else(std::sync::PoisonError::into_inner);
            *nodes += 1;
            *active_refs += node.lock_ref.load(Ordering::Relaxed) as u64;
            if let Some(ref entry) = node.entry {
                // D1: `!= 0` is intentional for this gauge — it counts
                // entries carrying ANY pin state (`PIN_NO_DELETE` or
                // `PIN_GPU_RESIDENT`), which is what "pinned_nodes" means to
                // an operator. It is NOT the "un-evictable" count; only
                // `PIN_GPU_RESIDENT` vetoes eviction (see `is_evictable`).
                if entry.meta.pinned.load(Ordering::Relaxed) != PrefixMeta::PIN_NONE {
                    *pinned += 1;
                }
            }
            for child in node.children.values() {
                recurse(child, nodes, active_refs, pinned);
            }
        }
        let mut nodes = 0u64;
        let mut active_refs = 0u64;
        let mut pinned = 0u64;
        // Count the root as a node (consistent with the recursive walk).
        recurse(&self.root, &mut nodes, &mut active_refs, &mut pinned);
        (nodes, active_refs, pinned)
    }
}

/// Snapshot of RadixTree metrics for Prometheus export.
///
/// FR-4 (2026-05-13): byte accounting is observe-but-don't-drive; the
/// `max_*` budget fields are removed because eviction is pool-pressure-
/// driven. `used_bytes`, `kv_bytes`, `gdn_bytes` remain as observability
/// gauges. Consumers that want a utilization ratio must compute it from
/// the relevant pool's `total_blocks` / `free_count` instead.
#[derive(Debug, Clone)]
pub struct RadixMetrics {
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub donor_copies: u64,
    pub used_bytes: usize,
    pub kv_bytes: usize,
    pub gdn_bytes: usize,
    // Issue #520 caliber-A match counters + derived observability fields.
    // `prefix_match_*` are distinct from the raw `prefix_hits/misses`
    // above (caliber A — count by ACTUAL KV reuse; hollow hit = miss).
    pub prefix_match_hits: u64,
    pub prefix_match_partial: u64,
    pub prefix_match_misses: u64,
    pub kv_memory_saved: u64,
    pub evictions: u64,
    pub lock_ref_violations: u64,
    // Read-time tree-walk gauges (#6/#11/#12). Independently sampled
    // (T-05) — not an atomic point-in-time view.
    pub tree_nodes: u64,
    pub active_references: u64,
    pub pinned_nodes: u64,
}

// K-084 (cache-observability — deleted, no replacement, issue #1177) CacheStats / PagedStats implementation so RadixTree plugs into
// the unified cache observability surface alongside TieredCacheManager
// and BlockPool (task 05-04 AC7).
impl crate::stats::CacheStats for RadixTree {
    fn hits(&self) -> u64 {
        self.prefix_hits.load(Ordering::Relaxed)
    }
    fn misses(&self) -> u64 {
        self.prefix_misses.load(Ordering::Relaxed)
    }
    fn evictions(&self) -> u64 {
        // Issue #520 metric #9 — live resource-bearing eviction count,
        // bumped in both `evict_one_lru` and `remove_leaf_inline`
        // (T-02). Retires the prior hardcoded-0 stub.
        self.evictions.load(Ordering::Relaxed)
    }
}

impl crate::stats::PagedStats for RadixTree {
    fn total_blocks(&self) -> u64 {
        // RadixTree stores whole session snapshots, not blocks, so
        // total_blocks is a meaningful lower-bound: number of bytes /
        // BLOCK_SIZE_ROUGH (16 tokens * typical stride). Since we don't
        // know the stride without iterating entries, return used_bytes
        // in KiB as a gauge-equivalent. Better than the default 0.
        (self.total_bytes.load(Ordering::Relaxed) / 1024) as u64
    }
    fn allocated_blocks(&self) -> u64 {
        (self.total_bytes.load(Ordering::Relaxed) / 1024) as u64
    }
    fn shared_blocks(&self) -> u64 {
        // AC7: live count of RadixTree hits (each hit represents a shared
        // prefix reuse across sessions).
        self.prefix_hits.load(Ordering::Relaxed)
    }
    fn cow_copies(&self) -> u64 {
        // AC7: donor-restore count (each prefix hit copies a donor
        // snapshot into the requesting session). Block-level CoW is
        // deferred to task 05-05 Phase B/C as documented in `docs/architecture/authoritative-architecture.md` G-4.
        self.donor_copies.load(Ordering::Relaxed)
    }
}

impl RadixTree {
    pub fn metrics(&self) -> RadixMetrics {
        // Read-time gauges (#6/#11/#12): walk the tree once here. Sampled
        // independently of the atomic counters above (T-05); the result
        // is eventually-consistent, not a coherent point-in-time view.
        let (tree_nodes, active_references, pinned_nodes) = self.walk_node_stats();
        RadixMetrics {
            prefix_hits: self.prefix_hits.load(Ordering::Relaxed),
            prefix_misses: self.prefix_misses.load(Ordering::Relaxed),
            donor_copies: self.donor_copies.load(Ordering::Relaxed),
            used_bytes: self.total_bytes.load(Ordering::Relaxed),
            kv_bytes: self.kv_bytes.load(Ordering::Relaxed),
            gdn_bytes: self.gdn_bytes.load(Ordering::Relaxed),
            prefix_match_hits: self.prefix_match_hits.load(Ordering::Relaxed),
            prefix_match_partial: self.prefix_match_partial.load(Ordering::Relaxed),
            prefix_match_misses: self.prefix_match_misses.load(Ordering::Relaxed),
            kv_memory_saved: self.kv_memory_saved.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            lock_ref_violations: self.lock_ref_violations.load(Ordering::Relaxed),
            tree_nodes,
            active_references,
            pinned_nodes,
        }
    }

    /// 2026-05-25 — In-flight prefix reservation. Register `tokens`
    /// (the **prompt-only** token slice) as pending so concurrent peers
    /// with high prefix-LCP can detect us and defer their own prefill
    /// until our `insert` lands.
    ///
    /// Note: this differs from the eventual `insert` key, which is
    /// `prompt + generated_history`. Reservation keying on the prompt
    /// is intentional so peers can detect us before any tokens are
    /// generated. Followers' relookup also queries the prompt against
    /// the tree, which hits the longer entry as a prefix match.
    ///
    /// Returns `None` only for an empty key. A byte-identical key that is
    /// already pending gets its own reservation with a larger seq, so the
    /// duplicate defers behind the earlier one and harvests its published
    /// prefix (it used to get `None` and cold-prefill the whole prompt
    /// concurrently, CL14).
    ///
    /// The returned `PrefixReservation` MUST be `.complete()`d after
    /// `insert(tokens, _)` lands; otherwise its Drop fires the same
    /// cleanup so peers don't wait forever on a cancelled session.
    pub fn reserve_for_insert(self: &Arc<Self>, tokens: &[TokenId]) -> Option<PrefixReservation> {
        if tokens.is_empty() {
            return None;
        }
        let seq = self.pending_next_seq.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(seq, tokens.to_vec());
        Some(PrefixReservation {
            tree: Arc::clone(self),
            seq,
            completed: false,
        })
    }

    /// 2026-05-25 — Probe pending reservations for the largest-LCP
    /// peer with `seq < self_seq`. Returns `Some(lcp)` only when that
    /// LCP meets `min_shared`. The strict `<` on seq implements
    /// leader-election: the slot with the smallest seq in any
    /// overlapping-prefix group never sees a smaller-seq peer → never
    /// defers → becomes the leader.
    ///
    /// `_self_key` is the caller's own pending key. The caller's own entry is
    /// excluded by its seq (`peer_seq >= self_seq`), never by key equality: a
    /// byte-identical peer with a smaller seq is a real leader to defer on.
    pub fn peer_pending_lcp(
        &self,
        prompt: &[TokenId],
        _self_key: &[TokenId],
        self_seq: u64,
        min_shared: usize,
    ) -> Option<usize> {
        if prompt.is_empty() || min_shared == 0 {
            return None;
        }
        let guard = self.pending.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut best_lcp: usize = 0;
        for (peer_seq, peer_key) in guard.iter() {
            if *peer_seq >= self_seq {
                continue;
            }
            let n = prompt.len().min(peer_key.len());
            let mut lcp = 0usize;
            while lcp < n && prompt[lcp] == peer_key[lcp] {
                lcp += 1;
            }
            if lcp > best_lcp {
                best_lcp = lcp;
            }
        }
        if best_lcp >= min_shared {
            Some(best_lcp)
        } else {
            None
        }
    }

    /// Prompt-offset hint save lock (plan §K6): one save per `prefix`
    /// (= tokens[..P]). `Present` = a resident snapshot at exactly
    /// `prefix.len()` already exists under that path (nothing to save);
    /// `Follow` = a live guard holds the same key (wait for its publish or
    /// drop); `Lead` = this caller saves, and releases on `publish_done` or
    /// `Drop`. Order (INV-PIN-LEAF): table mutex (live key -> Follow), drop
    /// it, walk the path under node read locks (Present), re-take it,
    /// re-check, insert. The table mutex is never held across a node lock.
    pub fn begin_hint_save(self: &Arc<Self>, prefix: &[TokenId]) -> HintSaveDecision {
        if prefix.is_empty() {
            return HintSaveDecision::Present;
        }
        let key = hint_prefix_key(prefix);
        let live = |t: &HashMap<u64, Vec<Vec<TokenId>>>| {
            t.get(&key).is_some_and(|v| v.iter().any(|p| p == prefix))
        };
        if live(&self.hint_saves.lock().unwrap()) {
            return HintSaveDecision::Follow;
        }
        if self.gdn_pin_live_in_tree(prefix) {
            return HintSaveDecision::Present;
        }
        let mut table = self.hint_saves.lock().unwrap();
        if live(&table) {
            return HintSaveDecision::Follow;
        }
        table.entry(key).or_default().push(prefix.to_vec());
        drop(table);
        HintSaveDecision::Lead(HintSaveGuard {
            tree: Arc::clone(self),
            prefix: prefix.to_vec(),
            released: false,
        })
    }

    /// Is a `HintSaveGuard` for `prefix` live? Leaf mutex only.
    pub fn hint_save_in_flight(&self, prefix: &[TokenId]) -> bool {
        let key = hint_prefix_key(prefix);
        let table = self.hint_saves.lock().unwrap();
        table
            .get(&key)
            .is_some_and(|v| v.iter().any(|p| p == prefix))
    }

    fn release_hint_save(&self, prefix: &[TokenId]) {
        let key = hint_prefix_key(prefix);
        let mut table = self.hint_saves.lock().unwrap();
        let mut empty = false;
        if let Some(v) = table.get_mut(&key) {
            if let Some(i) = v.iter().position(|p| p == prefix) {
                v.swap_remove(i);
            }
            empty = v.is_empty();
        }
        if empty {
            table.remove(&key);
        }
    }

    fn finish_reservation(&self, seq: u64) {
        let mut guard = self.pending.lock().expect("pending poisoned");
        guard.remove(&seq);
    }

    /// #494-diag — read-only snapshot of the in-flight reservation table.
    /// Returns `(prefix_len, first_8_tokens, seq)` per pending entry so the
    /// driver-loop deadlock detector can dump who is still holding a
    /// reservation when followers spin. Diagnostic only.
    pub fn pending_snapshot(&self) -> Vec<(usize, Vec<TokenId>, u64)> {
        let guard = self.pending.lock().expect("pending poisoned");
        guard
            .iter()
            .map(|(seq, k)| (k.len(), k.iter().take(8).copied().collect(), *seq))
            .collect()
    }

    /// Walk the whole tree and tally
    /// `(entry_bearing_nodes, evictable_nodes, locked_nodes, total_fa_blocks_held)`.
    /// Distinguishes legitimate pool exhaustion (all blocks live/locked by
    /// in-flight requests) from a lock/refcount leak (nodes stuck `lock_ref > 0`
    /// after their request finalized — see the #494 `split_node` lock-leak fix
    /// and `test_split_node_does_not_leak_lock_on_mid`). Read-only; `locked`
    /// counts EVERY node with `lock_ref > 0`, including entry-less tombstones
    /// (the split leak stranded tombstone internal nodes specifically).
    pub fn eviction_debug_stats(&self) -> (usize, usize, usize, usize) {
        fn walk(
            node_ref: &Arc<RwLock<RadixNode>>,
            entries: &mut usize,
            evictable: &mut usize,
            locked: &mut usize,
            fa_blocks: &mut usize,
        ) {
            // Holding the parent's read lock across this recursive descent
            // is a SANCTIONED, latency-only cost under INV-NODE-ORDER
            // (G-NEW-Y, see `split_node`'s doc comment) — not a correctness
            // issue; do not "fix" this later by symmetry with `split_node`.
            let node = node_ref.read().unwrap();
            // Count locked nodes REGARDLESS of entry — the split-node lock leak
            // strands tombstone (entry=None) internal nodes, so gating the
            // locked tally on `entry.is_some()` would miss exactly the leak we
            // are hunting.
            let is_locked = node.lock_ref.load(Ordering::Relaxed) > 0;
            if is_locked {
                *locked += 1;
            }
            if let Some(ref e) = node.entry {
                *entries += 1;
                let unique: std::collections::HashSet<BlockId> = e
                    .block_refs
                    .iter()
                    .flat_map(|l| l.iter().copied())
                    .collect();
                *fa_blocks += unique.len();
                if !is_locked && node.is_evictable() {
                    *evictable += 1;
                }
            }
            for child in node.children.values() {
                walk(child, entries, evictable, locked, fa_blocks);
            }
        }
        let (mut e, mut ev, mut lk, mut fb) = (0, 0, 0, 0);
        walk(&self.root, &mut e, &mut ev, &mut lk, &mut fb);
        (e, ev, lk, fb)
    }

    /// Admission budget: the pool refs FA-pressure eviction
    /// (`alloc_n_with_evict` -> `evict_one_lru_inline`) would hand back per
    /// `BlockId` if it ran to exhaustion now, counted only over nodes it is
    /// certain to reach. A node counts iff it `is_evictable()` (no lock_ref,
    /// no entry ref_count, not pinned, no p3 hint), holds no live GDN pin,
    /// every child counts too (leaf-only eviction peels bottom-up), it is not
    /// entered by `exclude_prefix` (the path a queued request's own match will
    /// lock and reuse), and it can become an FA candidate: an entry with KV
    /// blocks, or a tombstone with children (reclaimed with its last child).
    /// Refs per entry mirror `remove_leaf_inline`: unique ids across layers,
    /// x2 when `mtp_filled`. A lower bound, never an over-count. A KV demote
    /// hook (disk or host offload) does not change the count: a demote frees
    /// the node's GPU blocks like a delete, and an internal node whose demote
    /// declines is still reclaimed by `evict_one_lru_inline_freeing` (host
    /// router reclaim, then the LRU leaf, last `remove_entry_inline` of the
    /// node's own entry), so the drain does not stop there. Read-only.
    pub fn fa_reclaimable_block_refs(&self, exclude_prefix: &[TokenId]) -> HashMap<BlockId, u32> {
        fn walk(
            tree: &RadixTree,
            node_ref: &Arc<RwLock<RadixNode>>,
            path: &mut Vec<TokenId>,
            on_prefix: Option<&[TokenId]>,
            out: &mut HashMap<BlockId, u32>,
        ) -> bool {
            // Same sanctioned parent-then-child read-lock descent as
            // `eviction_debug_stats` (INV-NODE-ORDER, G-NEW-Y).
            let node = node_ref.read().unwrap();
            let base = path.len();
            path.extend_from_slice(&node.tokens);
            // `on_prefix` is the part of `exclude_prefix` left when entering
            // this node; the node is on the match path iff it shares a token.
            let matched = on_prefix.map_or(0, |p| {
                p.iter().zip(node.tokens.iter()).take_while(|(a, b)| a == b).count()
            });
            let rest = on_prefix
                .filter(|_| matched == node.tokens.len())
                .map(|p| &p[matched..]);
            let mut children_ok = true;
            for child in node.children.values() {
                if !walk(tree, child, path, rest, out) {
                    children_ok = false;
                }
            }
            let reachable = match node.entry.as_ref() {
                Some(e) => {
                    e.block_refs.iter().any(|l| !l.is_empty())
                        && !tree.entry_holds_gdn_pin(path, e)
                }
                None => !node.children.is_empty(),
            };
            let ok = children_ok && matched == 0 && node.is_evictable() && reachable;
            if ok {
                if let Some(e) = node.entry.as_ref() {
                    let unique: std::collections::HashSet<BlockId> =
                        e.block_refs.iter().flat_map(|l| l.iter().copied()).collect();
                    let refs = if e.mtp_filled { 2 } else { 1 };
                    for id in unique {
                        *out.entry(id).or_insert(0) += refs;
                    }
                }
            }
            path.truncate(base);
            ok
        }
        let mut out = HashMap::new();
        let root = self.root.read().unwrap();
        let prefix = (!exclude_prefix.is_empty()).then_some(exclude_prefix);
        let mut path = Vec::new();
        for child in root.children.values() {
            walk(self, child, &mut path, prefix, &mut out);
        }
        out
    }

    /// Diagnostic (LAIATH_GDN_TRACE investigation): per-node dump of every
    /// entry-bearing node that holds GDN slots — `(token_len, is_leaf,
    /// n_gdn_slots, gdn_positions, in_mamba_lru)`. Lets a caller see whether
    /// a single session's insert scattered its GDN references across many
    /// distinct tree nodes (the per-chunk continuous-batching "publish"
    /// nodes) rather than concentrating them on one terminal entry. Read-only,
    /// no eviction/lock side effects.
    pub fn gdn_node_dump(&self) -> Vec<(usize, bool, usize, Vec<usize>, bool)> {
        fn walk(node_ref: &Arc<RwLock<RadixNode>>, out: &mut Vec<(usize, bool, usize, Vec<usize>, bool)>) {
            // Holding the parent's read lock across this recursive descent
            // is a SANCTIONED, latency-only cost under INV-NODE-ORDER
            // (G-NEW-Y, see `split_node`'s doc comment) — not a correctness
            // issue; do not "fix" this later by symmetry with `split_node`.
            let node = node_ref.read().unwrap();
            if let Some(ref e) = node.entry {
                if !e.gdn_slot_ids.is_empty() {
                    let positions: Vec<usize> = e.gdn_slot_ids.iter().map(|(p, _)| *p).collect();
                    out.push((e.token_len, node.is_leaf(), e.gdn_slot_ids.len(), positions, node.in_mamba_lru));
                }
            }
            for child in node.children.values() {
                walk(child, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
}

/// 2026-05-25 — RAII guard for an in-flight prefix reservation.
/// Created via `RadixTree::reserve_for_insert`; the holder calls
/// `.complete()` after `insert(tokens, _)` lands. Drop also clears
/// the reservation (cancellation / error path) so peers don't wait
/// forever on an aborted leader.
pub struct PrefixReservation {
    tree: Arc<RadixTree>,
    seq: u64,
    completed: bool,
}

impl PrefixReservation {
    pub fn seq(&self) -> u64 {
        self.seq
    }

    pub fn complete(mut self) {
        self.tree.finish_reservation(self.seq);
        self.completed = true;
    }
}

impl Drop for PrefixReservation {
    fn drop(&mut self) {
        if !self.completed {
            self.tree.finish_reservation(self.seq);
        }
    }
}

/// Result of `RadixTree::begin_hint_save` (plan §K6).
pub enum HintSaveDecision {
    /// A resident snapshot at `prefix.len()` already exists: skip the save.
    Present,
    /// This caller saves; hold the guard until the publish.
    Lead(HintSaveGuard),
    /// A live guard holds the same key: wait for its publish or drop.
    Follow,
}

/// RAII lock of one hint save key. Released by `publish_done` (after the
/// publish landed in the tree) or by `Drop` (cancel / failure), so a
/// follower never waits on an aborted leader.
pub struct HintSaveGuard {
    tree: Arc<RadixTree>,
    prefix: Vec<TokenId>,
    released: bool,
}

impl HintSaveGuard {
    pub fn prefix(&self) -> &[TokenId] {
        &self.prefix
    }

    /// The publish landed (or was found already present): release the key.
    pub fn publish_done(mut self) {
        self.tree.release_hint_save(&self.prefix);
        self.released = true;
    }
}

impl Drop for HintSaveGuard {
    fn drop(&mut self) {
        if !self.released {
            self.tree.release_hint_save(&self.prefix);
        }
    }
}

impl Default for RadixTree {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a bytes-free test entry. `byte_size` is stashed in kv_bytes
    /// for observability sanity checks; FR-4 no longer uses it to drive
    /// eviction (pool-pressure reactive model, 2026-05-13).
    ///
    /// `tag` is a single `BlockId` stashed into `block_refs[0]` so tests
    /// can assert which entry they matched — replaces the old snapshot
    /// byte-equality checks (the radix no longer carries bytes after the
    /// P3/SGLang rewrite, 2026-05-07).
    fn make_entry_tagged(token_len: usize, byte_size: usize, tag: BlockId) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta { kv_bytes: byte_size, ..Default::default() },
            block_refs: vec![vec![tag]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    /// Convenience wrapper for the many tests that don't need the tag —
    /// they only care about match / budget behaviour. Tag defaults to 0.
    fn make_entry(token_len: usize, data: &[u8]) -> PrefixEntry {
        make_entry_tagged(token_len, data.len(), 0)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn path_present_len_rows() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 100, 1));
        tree.insert(&[1, 2, 5], make_entry_tagged(3, 100, 2));
        assert_eq!(tree.path_present_len(&[1, 2, 3, 4, 9]), 4);
        assert_eq!(tree.path_present_len(&[1, 2, 5]), 3);
        assert_eq!(tree.path_present_len(&[1, 2, 7]), 2);
        assert_eq!(tree.path_present_len(&[1, 9]), 1);
        assert_eq!(tree.path_present_len(&[7]), 0);
        assert_eq!(tree.path_present_len(&[]), 0);
        assert!(tree.remove_leaf(&[1, 2, 3, 4]) > 0);
        assert!(tree.path_present_len(&[1, 2, 3, 4]) < 4);
    }

    /// GDN-free FA entry with `n_blocks` block ids `base..base+n_blocks`.
    fn make_entry_blocks(token_len: usize, base: BlockId, n_blocks: u32) -> PrefixEntry {
        let mut e = make_entry_tagged(token_len, 100, base);
        e.block_refs = vec![(base..base + n_blocks).collect()];
        e
    }

    /// Shared-prefix family on a GDN-free model (Gemma 4 lark trace, class A):
    /// two sessions P+a, P+b split the tree at |P| into an entry-less routing
    /// node; a third session P+c (full edge to the tombstone) or a query that
    /// diverges inside the tombstone's edge used to miss (the Fix 2 donor
    /// search needs a GDN snapshot). With `fa_tombstone_donor` on, a
    /// descendant entry's first blocks serve the shared prefix.
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_free_tombstone_kv_donor() {
        let p: Vec<u32> = (1u32..=300).collect();
        let t1: Vec<u32> = [p.clone(), (1000u32..1100).collect()].concat();
        let t2: Vec<u32> = [p.clone(), (2000u32..2100).collect()].concat();
        let c: Vec<u32> = [p.clone(), (3000u32..3100).collect()].concat();
        let inside: Vec<u32> = [p[..200].to_vec(), (4000u32..4100).collect()].concat();
        for on in [false, true] {
            let tree = RadixTree::new();
            tree.set_fa_tombstone_donor(on);
            assert_eq!(tree.fa_tombstone_donor(), on);
            tree.insert(&t1, make_entry_blocks(t1.len(), 10, 7));
            tree.insert(&t2, make_entry_blocks(t2.len(), 20, 7));
            for (q, matched, aligned) in [(&c, 300usize, 256usize), (&inside, 200, 192)] {
                let m = tree.match_prefix_and_lock(q);
                if on {
                    let e = m.entry.as_ref().expect("descendant donor");
                    assert!(e.token_len > matched);
                    assert_eq!(m.matched_len, matched);
                    assert_eq!(m.aligned_matched_len, aligned);
                    assert_eq!(m.matched_blocks[0].len(), aligned / 64);
                    // The first blocks of the donor (t1 sorts first) are P's KV.
                    assert_eq!(m.matched_blocks[0][0], 10);
                } else {
                    assert!(m.entry.is_none(), "switch off keeps today's miss");
                    assert_eq!(m.matched_len, 0);
                }
                tree.unlock(&m);
            }
            // The donor path's lock_ref is released: both leaves stay evictable.
            assert!(tree.remove_leaf(&t1) > 0);
            assert!(tree.remove_leaf(&t2) > 0);
        }
    }

    /// The donor is never taken while the switch is off, and a non-resident
    /// descendant is never a donor (its blocks are not on the device).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_free_tombstone_kv_donor_skips_non_resident() {
        let p: Vec<u32> = (1u32..=300).collect();
        let t1: Vec<u32> = [p.clone(), (1000u32..1100).collect()].concat();
        let t2: Vec<u32> = [p.clone(), (2000u32..2100).collect()].concat();
        let c: Vec<u32> = [p.clone(), (3000u32..3100).collect()].concat();
        let tree = RadixTree::new();
        tree.set_fa_tombstone_donor(true);
        let mut e1 = make_entry_blocks(t1.len(), 10, 7);
        e1.meta.tier = Tier::OnDisk;
        let mut e2 = make_entry_blocks(t2.len(), 20, 7);
        e2.meta.tier = Tier::OnDisk;
        tree.insert(&t1, e1);
        tree.insert(&t2, e2);
        let m = tree.match_prefix_and_lock(&c);
        assert!(m.entry.is_none());
        tree.unlock(&m);
    }

    /// RV-11: the donor search reads a bounded number of nodes. Under a tombstone
    /// with many OnDisk leaves (an offloaded tree) a miss stops after
    /// `FA_TOMBSTONE_DONOR_MAX_VISITS` reads; a Resident donor within the bound is
    /// still found, one past it is not (a cold miss, never a wrong donor).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_free_tombstone_kv_donor_search_is_bounded() {
        let p: Vec<u32> = (1u32..=300).collect();
        let n_cold = FA_TOMBSTONE_DONOR_MAX_VISITS as u32 + 8;
        let build = |resident_at: u32| {
            let tree = RadixTree::new();
            tree.set_fa_tombstone_donor(true);
            // Children of the tombstone in sorted order: leaf i has first token 10_000 + i.
            for i in 0..n_cold {
                let t: Vec<u32> = [p.clone(), vec![10_000 + i, 1, 2]].concat();
                let mut e = make_entry_blocks(t.len(), 10 + i, 5);
                if i != resident_at {
                    e.meta.tier = Tier::OnDisk;
                }
                tree.insert(&t, e);
            }
            tree
        };
        let q: Vec<u32> = [p.clone(), vec![5]].concat();
        // Resident donor inside the bound: found.
        let tree = build(FA_TOMBSTONE_DONOR_MAX_VISITS as u32 - 1);
        let m = tree.match_prefix_and_lock(&q);
        assert!(m.entry.is_some(), "donor within the bound");
        assert_eq!(m.matched_len, 300);
        tree.unlock(&m);
        // Resident donor past the bound: the search stops, a cold miss.
        let tree = build(FA_TOMBSTONE_DONOR_MAX_VISITS as u32 + 4);
        let m = tree.match_prefix_and_lock(&q);
        assert!(m.entry.is_none(), "search bounded");
        tree.unlock(&m);
        // No resident donor at all: a miss.
        let tree = build(u32::MAX);
        let m = tree.match_prefix_and_lock(&q);
        assert!(m.entry.is_none());
        tree.unlock(&m);
    }

    /// P7 Gemma4 SWA-window objects are published PER CHUNK BOUNDARY, so a
    /// reuse at `snap_pos = B` must resolve its window object from the node at
    /// the first `B` tokens — NOT from the (deeper) matched entry, whose own
    /// `kv_disk_id` is a DIFFERENT boundary's window of the SAME payload size
    /// (so no size/kind/crc check downstream can catch the mix-up).
    #[test]
    fn kv_disk_id_at_resolves_the_boundary_node_not_the_deeper_entry() {
        let tree = RadixTree::new();
        let tokens: Vec<TokenId> = (0..352u32).collect();
        // Chunk-boundary publishes, shallow → deep (as a chunked prefill does).
        for (boundary, disk) in [(128usize, 1u64), (256, 2), (352, 3)] {
            let mut e = make_entry(boundary, b"");
            e.kv_disk_id = Some(DiskId(disk));
            tree.insert(&tokens[..boundary], e);
        }
        // The deepest node is the one a full-prompt match returns...
        let m = tree.match_prefix_and_lock(&tokens);
        assert_eq!(m.entry.as_ref().unwrap().kv_disk_id, Some(DiskId(3)));
        // ...but each boundary resolves to its OWN window object.
        assert_eq!(tree.kv_disk_id_at(&tokens[..128]), Some(DiskId(1)));
        assert_eq!(tree.kv_disk_id_at(&tokens[..256]), Some(DiskId(2)));
        assert_eq!(tree.kv_disk_id_at(&tokens[..352]), Some(DiskId(3)));
        // A depth that is not a node boundary has no window object of its own
        // (the caller must refuse the reuse rather than feed a foreign one).
        assert_eq!(tree.kv_disk_id_at(&tokens[..200]), None);
        tree.unlock(&m);
    }

    /// Entry with explicit per-tier byte splits for P2.1 dual-LRU tests.
    /// Bytes are purely accounting numbers — no payload is stored. The
    /// `block_refs` vec is left empty so the eviction path never tries to
    /// chase real block ids.
    fn make_entry_split(
        token_len: usize,
        kv: &[u8],
        gdn: &[u8],
    ) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes: kv.len(),
                gdn_bytes: gdn.len(),
                ..Default::default()
            },
            block_refs: Vec::new(),
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    #[test]
    fn test_insert_and_exact_match() {
        let tree = RadixTree::new();
        let tokens: Vec<TokenId> = vec![1, 2, 3, 4, 5];
        let entry = make_entry(5, b"snapshot_a");
        tree.insert(&tokens, entry);

        let result = tree.match_prefix_and_lock(&tokens);
        assert_eq!(result.matched_len, 5);
        assert!(result.entry.is_some());
        assert_eq!(result.entry.as_ref().unwrap().token_len, 5);
        tree.unlock(&result);
    }

    #[test]
    fn test_partial_match() {
        let tree = RadixTree::new();
        let tokens: Vec<TokenId> = vec![1, 2, 3, 4, 5];
        tree.insert(&tokens, make_entry(5, b"snap_5"));

        // Query with longer sequence — should match first 5.
        let query: Vec<TokenId> = vec![1, 2, 3, 4, 5, 6, 7];
        let result = tree.match_prefix_and_lock(&query);
        assert_eq!(result.matched_len, 5);
        assert!(result.entry.is_some());
        tree.unlock(&result);
    }

    #[test]
    fn test_no_match() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3], make_entry(3, b"snap"));

        let result = tree.match_prefix_and_lock(&[4, 5, 6]);
        assert_eq!(result.matched_len, 0);
        assert!(result.entry.is_none());
    }

    /// Read the entry's block_refs[0][0] tag — identity check replacing
    /// the old `session_snapshot` byte comparisons.
    fn entry_tag(entry: &std::sync::Arc<PrefixEntry>) -> BlockId {
        entry.block_refs[0][0]
    }

    #[test]
    fn test_split_on_insert() {
        let tree = RadixTree::new();
        const TAG_ABCDE: BlockId = 1;
        const TAG_ABCFG: BlockId = 2;
        // Insert "ABCDE"
        tree.insert(&[1, 2, 3, 4, 5], make_entry_tagged(5, 10, TAG_ABCDE));
        // Insert "ABCFG" — forces split at position 3 ("ABC" shared, "DE" vs "FG")
        tree.insert(&[1, 2, 3, 6, 7], make_entry_tagged(5, 10, TAG_ABCFG));

        // Match "ABCDE" — should still work.
        let r1 = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
        assert_eq!(r1.matched_len, 5);
        assert_eq!(entry_tag(r1.entry.as_ref().unwrap()), TAG_ABCDE);
        tree.unlock(&r1);

        // Match "ABCFG"
        let r2 = tree.match_prefix_and_lock(&[1, 2, 3, 6, 7]);
        assert_eq!(r2.matched_len, 5);
        assert_eq!(entry_tag(r2.entry.as_ref().unwrap()), TAG_ABCFG);
        tree.unlock(&r2);

        // Match "ABC" — mid-node is a TOMBSTONE after split (GDN state
        // non-truncatable). No valid entry at this prefix length.
        let r3 = tree.match_prefix_and_lock(&[1, 2, 3]);
        assert_eq!(r3.matched_len, 0);
        assert!(r3.entry.is_none());
    }

    #[test]
    fn test_partial_match_uses_entry() {
        let tree = RadixTree::new();
        const TAG_AB: BlockId = 1;
        const TAG_ABCD: BlockId = 2;
        const TAG_ABEF: BlockId = 3;
        // Insert "AB" with entry at checkpoint pos=2.
        tree.insert(&[1, 2], make_entry_tagged(2, 7, TAG_AB));
        // Insert "ABCD" with entry at checkpoint pos=4.
        tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 9, TAG_ABCD));

        // Now insert "ABEF" — adds "EF" as sibling.
        tree.insert(&[1, 2, 5, 6], make_entry_tagged(4, 9, TAG_ABEF));

        // Match "ABCX" — "AB" is at checkpoint (valid entry), then
        // partial match on "CD" edge at pos=3 (1 token in). S3 fix
        // (commit 732ca4c6): partial-edge CLAIMS the longer entry with
        // best_matched_len = matched_len + match_len. Subsequent sparse-
        // snapshot work will make the caller gate this on actual
        // snapshot availability, but at the tree-level API the partial
        // claim still wins. best_entry is now ABCD (the longer one),
        // matched_len = 3 (AB edge + 1 tok of CD edge).
        let r = tree.match_prefix_and_lock(&[1, 2, 3, 99]);
        assert_eq!(r.matched_len, 3);
        assert_eq!(entry_tag(r.entry.as_ref().unwrap()), TAG_ABCD);
        tree.unlock(&r);

        // Match "ABX" — "AB" fully matched, then no child for token 99.
        // Best entry is "AB" at matched_len=2.
        let r2 = tree.match_prefix_and_lock(&[1, 2, 99]);
        assert_eq!(r2.matched_len, 2);
        assert_eq!(entry_tag(r2.entry.as_ref().unwrap()), TAG_AB);
        tree.unlock(&r2);
    }

    #[test]
    fn test_lock_ref_prevents_eviction() {
        // FR-4 2026-05-13: eviction is triggered by direct
        // `evict_one_lru(..)` calls (pool-pressure model). A locked
        // entry must NOT be selected regardless of resource kind.
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3], make_entry(3, &[0u8; 80]));
        assert_eq!(tree.used_bytes(), 80);

        // Lock the entry.
        let result = tree.match_prefix_and_lock(&[1, 2, 3]);
        assert!(result.entry.is_some());

        // Try to evict — MUST NOT pick the locked leaf.
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.used_bytes(), 80);

        // Unlock.
        tree.unlock(&result);

        // Now eviction succeeds.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.used_bytes(), 0);
    }

    #[test]
    fn test_eviction_lru_order() {
        // FR-4 reactive model: the caller (coordinator) drives eviction
        // directly when pool pressure is observed. This test asserts
        // that `evict_one_lru` picks the oldest evictable leaf first.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry(2, &[0u8; 80]));
        tree.insert(&[3, 4], make_entry(2, &[1u8; 80]));
        assert_eq!(tree.used_bytes(), 160);

        // Access [3, 4] to make it more recent.
        let r = tree.match_prefix_and_lock(&[3, 4]);
        tree.unlock(&r);

        tree.insert(&[5, 6], make_entry(2, &[2u8; 80]));
        assert_eq!(tree.used_bytes(), 240);

        // Evict one leaf — LRU picks [1, 2] (oldest).
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));

        let r1 = tree.match_prefix_and_lock(&[1, 2]);
        assert_eq!(r1.matched_len, 0, "LRU victim evicted");
        assert!(r1.entry.is_none());

        let r2 = tree.match_prefix_and_lock(&[3, 4]);
        assert!(r2.entry.is_some(), "more-recent entry retained");
        tree.unlock(&r2);

        let r3 = tree.match_prefix_and_lock(&[5, 6]);
        assert!(r3.entry.is_some(), "most recent insert retained");
        tree.unlock(&r3);
    }

    #[test]
    fn test_metrics() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3], make_entry(3, b"snap"));

        assert_eq!(tree.hits(), 0);
        assert_eq!(tree.misses(), 0);

        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        tree.unlock(&r);
        assert_eq!(tree.hits(), 1);

        let _r = tree.match_prefix_and_lock(&[9, 9, 9]);
        assert_eq!(tree.misses(), 1);
    }

    // -------- Byte accounting (observability; no longer drives eviction) --

    #[test]
    fn test_per_tier_bytes_accounted_on_insert() {
        // FR-4: kv_bytes/gdn_bytes remain as observability gauges. No
        // byte budget — they don't drive eviction.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_split(2, &[0u8; 200], &[0u8; 100]));
        assert_eq!(tree.used_bytes(), 300);
        assert_eq!(tree.kv_bytes.load(Ordering::Relaxed), 200);
        assert_eq!(tree.gdn_bytes.load(Ordering::Relaxed), 100);

        tree.insert(&[3, 4], make_entry_split(2, &[0u8; 200], &[0u8; 100]));
        assert_eq!(tree.kv_bytes.load(Ordering::Relaxed), 400);
        assert_eq!(tree.gdn_bytes.load(Ordering::Relaxed), 200);
    }

    // -------- FR-4 ResourceKind filter ---------------------------------

    #[test]
    fn test_evict_one_lru_filters_by_resource_kind() {
        // Under FaBlocks pressure, pick a leaf that actually holds
        // blocks — NOT a pure-GDN leaf, even if the pure-GDN leaf is
        // older.
        let tree = RadixTree::new();
        // [1,2] — pure-GDN (no block_refs); oldest.
        tree.insert(&[1, 2], make_entry_split(2, &[], &[0u8; 100]));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        tree.unlock(&r);
        // [3,4] — has FA blocks; newer.
        tree.insert(&[3, 4], make_entry_tagged(2, 100, 42));
        let r = tree.match_prefix_and_lock(&[3, 4]);
        tree.unlock(&r);

        // FaBlocks filter picks [3,4] (the only block-holding leaf)
        // and returns true (resource released).
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        let check_34 = tree.match_prefix_and_lock(&[3, 4]);
        assert!(check_34.entry.is_none(), "FaBlocks leaf evicted");
        let check_12 = tree.match_prefix_and_lock(&[1, 2]);
        assert!(check_12.entry.is_some(), "pure-GDN leaf preserved");
        tree.unlock(&check_12);
    }

    #[test]
    fn test_evict_one_lru_returns_false_when_all_leaves_locked() {
        // Fail-fast: all-locked returns false, caller surfaces
        // PoolExhausted instead of looping.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry(2, &[0u8; 80]));
        tree.insert(&[3, 4], make_entry(2, &[1u8; 80]));
        let r1 = tree.match_prefix_and_lock(&[1, 2]);
        let r2 = tree.match_prefix_and_lock(&[3, 4]);
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable));
        tree.unlock(&r1);
        tree.unlock(&r2);
        // After unlock, eviction succeeds.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
    }

    #[test]
    fn test_evict_one_lru_returns_false_on_empty_tree() {
        let tree = RadixTree::new();
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(!tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable));
    }

    /// Build an entry carrying GDN slots (and optionally FA blocks) so the
    /// GDN-dimension eviction tests can stack slots on internal nodes.
    pub(super) fn make_entry_gdn(
        token_len: usize,
        block_tag: Option<BlockId>,
        gdn_slots: &[(usize, u32)],
    ) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes: if block_tag.is_some() { 100 } else { 0 },
                gdn_bytes: gdn_slots.len() * 90,
                ..Default::default()
            },
            block_refs: match block_tag {
                Some(t) => vec![vec![t]],
                None => Vec::new(),
            },
            gdn_slot_ids: gdn_slots.iter().map(|(p, s)| (*p, GdnSlotId(*s))).collect(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    /// Issue #494 root-cause #3 REGRESSION GUARD — `split_node` must NOT leak a
    /// phantom lock onto the new mid node.
    ///
    /// Repro of the lock leak that caused FA BlockPool exhaustion under
    /// concurrent multi-session forking: a request locks a node via
    /// `match_prefix_and_lock`; a concurrent insert of a diverging prefix
    /// `split_node`s that locked node. Pre-fix, split COPIED the lock_ref onto
    /// the new (internal/tombstone) mid node while the original child kept its
    /// lock_ref — so the locker's single `unlock` could only decrement the
    /// child, leaving the mid node permanently locked (un-evictable, pinning
    /// its FA blocks forever). This test asserts that after unlock, NOTHING in
    /// the tree remains locked — i.e. the split conserved the lock count.
    #[test]
    fn test_split_node_does_not_leak_lock_on_mid() {
        let tree = RadixTree::new();
        // Insert "ABCDE"; a request matches+locks it (holds the path lock).
        tree.insert(&[1, 2, 3, 4, 5], make_entry_tagged(5, 100, 10));
        let held = tree.match_prefix_and_lock(&[1, 2, 3, 4, 5]);
        assert!(held.entry.is_some());

        // A concurrent insert of "ABCFG" forces split_node at "ABC" — splitting
        // the node the request currently holds locked.
        tree.insert(&[1, 2, 3, 6, 7], make_entry_tagged(5, 100, 20));

        // The locker releases its single lock.
        tree.unlock(&held);

        // INVARIANT: no node anywhere in the tree may remain locked. A phantom
        // lock on the split mid node would show up here as locked > 0.
        let (_entries, _evictable, locked, _fa) = tree.eviction_debug_stats();
        assert_eq!(
            locked, 0,
            "after the sole locker unlocked, no node may remain locked; \
             {locked} stuck-locked node(s) = split_node lock leak"
        );
    }

    /// G-NEW-Y REGRESSION GUARD — `split_node` (child-then-parent, pre-fix)
    /// vs. `collect_evictable_leaves` (parent-then-child, reached via
    /// `evict_one_lru`) formed a two-thread lock-order-inversion deadlock:
    /// no third thread required. Thread A (`insert` -> `split_node`) took
    /// `write(child)` then blocked on `write(parent)`; thread B
    /// (`evict_one_lru` -> `collect_evictable_leaves`) took `read(parent)`
    /// then blocked on `read(child)` (queued behind A's pending writer).
    /// Neither backs off -> deadlock.
    ///
    /// The fix inverts `split_node` to take `parent.write()` FIRST, matching
    /// every scanner's ancestor-first order (see `split_node`'s doc comment,
    /// INV-NODE-ORDER).
    ///
    /// Construction: main thread holds `read(child)` to force both racing
    /// threads to park; then drops it and expects both to complete promptly
    /// via a watchdog counter (never a blocking `join()`, since a hang must
    /// fail the test cleanly rather than wedge the test process itself).
    /// Wrapped in a retry loop across fresh trees because "a `RwLock` reader
    /// queued behind a pending writer does not barge past it" is real
    /// scheduling behavior on the platforms this test runs on, but is not a
    /// documented cross-platform guarantee of `std::sync::RwLock`.
    #[test]
    fn split_node_does_not_deadlock_against_eviction_scan() {
        use std::sync::atomic::AtomicUsize;
        use std::thread;
        use std::time::{Duration, Instant};

        const ROUNDS: usize = 20;
        const DEADLINE: Duration = Duration::from_secs(10);

        for round in 0..ROUNDS {
            let tree = Arc::new(RadixTree::new());
            tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 100, 10));

            let child = tree
                .root
                .read()
                .unwrap()
                .children
                .get(&1)
                .cloned()
                .unwrap();

            // Hold the child's read lock to force both racing threads to
            // park before either can make progress.
            let hold = child.read().unwrap();

            let done = Arc::new(AtomicUsize::new(0));

            let tree_a = tree.clone();
            let done_a = done.clone();
            let handle_a = thread::spawn(move || {
                tree_a.insert(&[1, 2, 9, 9], make_entry_tagged(4, 100, 20));
                done_a.fetch_add(1, Ordering::SeqCst);
            });
            thread::sleep(Duration::from_millis(50));

            let tree_b = tree.clone();
            let done_b = done.clone();
            let handle_b = thread::spawn(move || {
                tree_b.evict_one_lru(ResourceKind::FaBlocks);
                done_b.fetch_add(1, Ordering::SeqCst);
            });
            thread::sleep(Duration::from_millis(50));

            drop(hold);

            let start = Instant::now();
            loop {
                if done.load(Ordering::SeqCst) == 2 {
                    break;
                }
                if start.elapsed() > DEADLINE {
                    panic!(
                        "G-NEW-Y regression: split_node deadlocked against \
                         the eviction scanner on round {round} — \
                         {}/2 threads finished within {DEADLINE:?} \
                         (thread A = insert->split_node, \
                         thread B = evict_one_lru->collect_evictable_leaves)",
                        done.load(Ordering::SeqCst)
                    );
                }
                thread::sleep(Duration::from_millis(10));
            }

            // Both threads reported done — safe to join (near-instant).
            assert!(handle_a.join().is_ok(), "joined thread panicked");
            assert!(handle_b.join().is_ok(), "joined thread panicked");
        }
    }

    /// VISION PREFIX-CACHE ROOT-CAUSE CONFIRMATION + FIX 2 REGRESSION (task
    /// 09-09) — a post-split routing TOMBSTONE used to hide a bit-identical
    /// shared-prefix GDN snapshot that lives on a DESCENDANT entry, forcing a
    /// COLD prefill even though the snapshot sits BELOW the divergence and is
    /// reusable in principle. This is the independent radix-layer
    /// confirmation of hypothesis (a); with the Fix 2 read-side
    /// tombstone-descend in place, it now locks in the FIXED behavior: the
    /// walk descends past the tombstone to a snapshot-bearing descendant
    /// instead of returning a cold miss.
    ///
    /// Shape (scaled; positions illustrative of the live 4096-snapshot /
    /// 4310-shared-prefix case):
    ///   * P   = shared text prefix, tokens [0..300)
    ///   * IMG = 3 synthetic image ids (>= IMAGE_HASH_TOKEN_ID_BASE) at [300..303)
    ///   * turn-1 finalized: P + IMG + suffix1, with a GDN snapshot at pos 256
    ///     (page-aligned, strictly inside P, BELOW the image at 300)
    ///   * turn-2 finalized: P + IMG + suffix2 (diverges AFTER the image) ->
    ///     forces `split_node` at 303 -> creates tombstone mid-node M (tokens =
    ///     P+IMG, entry = None per radix.rs:1874-1891) whose descendants carry
    ///     the real entries.
    ///   * turn-3 QUERY: P + STUB... (diverges AT the image position 300) ->
    ///     partial-edge match lands on tombstone M, whose entry is None ->
    ///     the Fix 2 terminal-case handler (`radix.rs` post-while-loop,
    ///     `find_snapshot_descendant`) descends past M to a descendant
    ///     carrying the pos-256 GDN snapshot (256 < 300, below the
    ///     divergence) and adopts it, capped to the shared-prefix depth
    ///     (`matched_len == 300`).
    #[test]
    fn post_split_tombstone_hides_shared_prefix_snapshot() {
        const IMAGE_HASH_TOKEN_ID_BASE: u32 = 1u32 << 31;

        // P: 300 shared text tokens (ids 1..=300).
        let p: Vec<u32> = (1u32..=300).collect();
        // IMG: 3 image ids at positions [300..303).
        let img: Vec<u32> = vec![
            IMAGE_HASH_TOKEN_ID_BASE + 1,
            IMAGE_HASH_TOKEN_ID_BASE + 2,
            IMAGE_HASH_TOKEN_ID_BASE + 3,
        ];
        // Divergent suffixes (disjoint first tokens so turn-2 splits AFTER IMG).
        let suffix1: Vec<u32> = (1000u32..1020).collect(); // 20 tokens
        let suffix2: Vec<u32> = (2000u32..2020).collect();

        let t1: Vec<u32> = [p.clone(), img.clone(), suffix1.clone()].concat();
        let t2: Vec<u32> = [p.clone(), img.clone(), suffix2.clone()].concat();

        let tree = RadixTree::new();

        // Turn 1: finalize with a GDN snapshot at pos 256 (mirror the engine
        // attaching gdn_slot_ids to the finalized entry).
        const SNAP_POS: usize = 256;
        const SNAP_SLOT: u32 = 777;
        tree.insert(&t1, make_entry_gdn(t1.len(), Some(10), &[(SNAP_POS, SNAP_SLOT)]));

        // Turn 2: shares P+IMG then diverges -> split -> tombstone M (P+IMG).
        tree.insert(&t2, make_entry_gdn(t2.len(), Some(20), &[(SNAP_POS, 888)]));

        // ---- Control A: a query that reaches the descendant entry DOES see the
        // pos-256 snapshot (proves it exists and is reachable when no tombstone
        // sits on the divergence path). ----
        let full = tree.match_prefix_and_lock(&t1);
        assert!(full.entry.is_some(), "full turn-1 replay must reach entry E1");
        let e1 = full.entry.clone().unwrap();
        let snap_present = e1.gdn_slot_ids.iter().any(|(pos, _)| *pos == SNAP_POS);
        assert!(snap_present, "the pos-256 GDN snapshot must live on descendant E1");
        tree.unlock(&full);

        // ---- Control B: a partial-edge divergence BELOW an entry-bearing node
        // (mid-suffix1) still yields the entry (partial-edge reuse works when the
        // matched node carries an entry — contrast with the tombstone below). ----
        let mut mid_suffix = [p.clone(), img.clone()].concat();
        mid_suffix.extend_from_slice(&suffix1[..10]); // diverge mid-suffix1
        let below = tree.match_prefix_and_lock(&mid_suffix);
        assert!(
            below.entry.is_some(),
            "partial-edge match below an entry-bearing leaf must claim the entry"
        );
        tree.unlock(&below);

        // ---- THE BUG (turn-3): diverge AT the image position (300) against the
        // tombstone M. STUB is an ordinary text token, not an image id. ----
        const STUB: u32 = 5000;
        let mut q3 = p.clone();          // shares [0,300)
        q3.push(STUB);                   // diverges AT pos 300 (image position)
        q3.extend_from_slice(&suffix1);  // rest is irrelevant; walk stops at M

        let miss = tree.match_prefix_and_lock(&q3);

        // RAW assertion surface (printed verbatim for the report; run with
        // `cargo test -p laiath-cache post_split_tombstone_hides_shared_prefix_snapshot -- --nocapture`).
        eprintln!(
            "[tombstone-repro] turn-3 query shares P[0..300), diverges at image pos 300\n\
             [tombstone-repro]   entry.is_some       = {}\n\
             [tombstone-repro]   matched_len         = {}\n\
             [tombstone-repro]   aligned_matched_len = {}\n\
             [tombstone-repro]   matched_blocks.len  = {}\n\
             [tombstone-repro]   pos-256 snapshot exists on descendant E1 = {} (256 < 300, below divergence)",
            miss.entry.is_some(),
            miss.matched_len,
            miss.aligned_matched_len,
            miss.matched_blocks.len(),
            snap_present,
        );

        // VERDICT (Fix 2 applied): the query matches the full 300-token shared
        // prefix; the walk lands on the entry-less tombstone M, descends past
        // it to a snapshot-bearing descendant, and adopts it capped to the
        // shared-prefix depth — no longer a cold miss.
        assert!(
            miss.entry.is_some(),
            "FIX 2 REGRESSION: expected the walk to descend past the tombstone \
             to a snapshot-bearing descendant, got entry=None (cold)"
        );
        assert_eq!(
            miss.matched_len, 300,
            "matched_len must be capped to the tombstone (shared-prefix) depth, \
             not the donor's deeper token_len"
        );
        assert_eq!(
            miss.aligned_matched_len, 256,
            "aligned_matched_len = floor(300/64)*64 (page_size=64 in make_entry_gdn)"
        );
        let donor = miss.entry.clone().unwrap();
        assert!(
            donor.gdn_slot_ids.iter().any(|(pos, _)| *pos == SNAP_POS),
            "the pos-256 GDN snapshot must be reachable/selected on the borrowed donor entry"
        );
        tree.unlock(&miss);
    }

    /// P7 (task 09-09 rev8) REGRESSION — the residual-cold case Fix 2/P2
    /// does NOT recover: the query's OWN tombstone subtree has no valid
    /// donor, but a bit-identical, reachable GDN snapshot lives on a
    /// SIBLING branch under a HIGHER on-path ancestor `A`.
    ///
    /// Shape:
    ///   * `S`  = shared prefix, 50 tokens — this becomes ancestor `A`
    ///     (a routing tombstone) once both branches below are inserted.
    ///   * donor branch: `S + [9001] + donor_suffix`, finalized with a GDN
    ///     snapshot at pos 40 (<= `A`'s depth 50).
    ///   * query branch: `S + [9002] + T` (`T` = 5 more shared tokens,
    ///     depth 56) then diverges into two turns (`suffix_q1`/`suffix_q2`,
    ///     neither carrying a snapshot) — this second split creates the
    ///     query's OWN immediate tombstone `M` at depth 56, entry-less
    ///     children with EMPTY `gdn_slot_ids`.
    ///   * turn-3 QUERY: `S + [9002] + T + [STUB]` — diverges AT `M`
    ///     (depth 56), matching Fix 2 break path 1 (full-edge to a
    ///     tombstone, then no matching child). `find_snapshot_descendant`
    ///     on M's OWN subtree (P2's search) finds nothing (both children
    ///     have empty ladders) — this is the "residual-cold" gap. The P7
    ///     ancestor walk must then step up to `A` (depth 50) and find the
    ///     donor on the SIBLING `[9001]` branch, capping reuse to `A`'s
    ///     depth (50) — NOT `M`'s deeper divergence (56).
    #[test]
    fn ancestor_sibling_descend_recovers_cross_branch_snapshot() {
        let s: Vec<u32> = (1u32..=50).collect(); // shared prefix, depth 50 (= ancestor A)

        // Donor branch: S + [9001] + donor_suffix, snapshot at pos 40 (<= 50).
        let donor_suffix: Vec<u32> = vec![601, 602, 603];
        let donor_full: Vec<u32> = [s.clone(), vec![9001], donor_suffix].concat();
        const DONOR_SNAP_POS: usize = 40;
        const DONOR_SNAP_SLOT: u32 = 4001;

        // Query branch: S + [9002] + T, then diverges (creates M at depth 56).
        let t_mid: Vec<u32> = vec![700, 701, 702, 703, 704];
        let qbase: Vec<u32> = [s.clone(), vec![9002], t_mid.clone()].concat();
        assert_eq!(qbase.len(), 56, "qbase depth must be > A's depth (50)");
        let suffix_q1: Vec<u32> = vec![800, 801, 802];
        let suffix_q2: Vec<u32> = vec![900, 901, 902];
        let turn_q1: Vec<u32> = [qbase.clone(), suffix_q1].concat();
        let turn_q2: Vec<u32> = [qbase.clone(), suffix_q2].concat();

        let tree = RadixTree::new();
        tree.insert(
            &donor_full,
            make_entry_gdn(donor_full.len(), Some(10), &[(DONOR_SNAP_POS, DONOR_SNAP_SLOT)]),
        );
        // turn_q1 shares S with donor_full then diverges at [9001]/[9002] ->
        // split creates tombstone A (depth 50).
        tree.insert(&turn_q1, make_entry_gdn(turn_q1.len(), Some(20), &[]));
        // turn_q2 shares qbase with turn_q1 then diverges -> split creates
        // the query's OWN tombstone M (depth 56), both children empty-ladder.
        tree.insert(&turn_q2, make_entry_gdn(turn_q2.len(), Some(30), &[]));

        // Query: diverges AT M (depth 56) with a STUB no child matches.
        const STUB: u32 = 999;
        let mut q3 = qbase.clone();
        q3.push(STUB);
        q3.extend_from_slice(&[1, 2, 3]); // irrelevant tail; walk stops at M

        let hit = tree.match_prefix_and_lock(&q3);

        eprintln!(
            "[ancestor-descend] entry.is_some={} matched_len={} aligned_matched_len={}",
            hit.entry.is_some(),
            hit.matched_len,
            hit.aligned_matched_len,
        );

        assert!(
            hit.entry.is_some(),
            "P7 REGRESSION: expected the ancestor walk to find the sibling \
             donor under A, got entry=None (residual-cold)"
        );
        assert_eq!(
            hit.matched_len, 50,
            "matched_len must be capped to ANCESTOR A's depth (50), not M's \
             deeper divergence (56) — adopting a sibling donor beyond its \
             shared prefix would hand out non-identical KV"
        );
        let donor = hit.entry.clone().unwrap();
        assert!(
            donor.gdn_slot_ids.iter().any(|(pos, _)| *pos == DONOR_SNAP_POS),
            "the pos-40 GDN snapshot must be reachable/selected on the \
             borrowed sibling donor entry"
        );

        tree.unlock(&hit);
        let (_entries, _evictable, locked, _fa) = tree.eviction_debug_stats();
        assert_eq!(
            locked, 0,
            "after unlock, no node may remain locked — the ancestor-walk's \
             truncate+extend must keep path/lock symmetry; {locked} \
             stuck-locked node(s) = lock leak"
        );
    }

    /// P7 (task 09-09 rev8) GUARD — no valid donor exists ANYWHERE up the
    /// ancestor chain (donor branch's own snapshot is ALSO empty): the walk
    /// must still return a clean cold miss (`entry=None`) with no locks
    /// taken (`unlock` on a `None`-entry result is a no-op — `path` is
    /// returned empty in that case), never a partial/incorrect adoption.
    #[test]
    fn ancestor_walk_no_donor_stays_cold_with_balanced_locks() {
        let s: Vec<u32> = (1u32..=50).collect();

        // Donor branch: same shape as above, but NO snapshot at all.
        let donor_suffix: Vec<u32> = vec![601, 602, 603];
        let donor_full: Vec<u32> = [s.clone(), vec![9001], donor_suffix].concat();

        let t_mid: Vec<u32> = vec![700, 701, 702, 703, 704];
        let qbase: Vec<u32> = [s.clone(), vec![9002], t_mid].concat();
        let turn_q1: Vec<u32> = [qbase.clone(), vec![800, 801, 802]].concat();
        let turn_q2: Vec<u32> = [qbase.clone(), vec![900, 901, 902]].concat();

        let tree = RadixTree::new();
        tree.insert(&donor_full, make_entry_gdn(donor_full.len(), Some(10), &[]));
        tree.insert(&turn_q1, make_entry_gdn(turn_q1.len(), Some(20), &[]));
        tree.insert(&turn_q2, make_entry_gdn(turn_q2.len(), Some(30), &[]));

        const STUB: u32 = 999;
        let mut q3 = qbase.clone();
        q3.push(STUB);
        q3.extend_from_slice(&[1, 2, 3]);

        let miss = tree.match_prefix_and_lock(&q3);
        assert!(
            miss.entry.is_none(),
            "no donor exists anywhere up the ancestor chain — must stay cold"
        );
        assert!(miss.path.is_empty(), "cold miss must not carry a lock path");

        tree.unlock(&miss);
        let (_entries, _evictable, locked, _fa) = tree.eviction_debug_stats();
        assert_eq!(locked, 0, "no lock may be taken on a clean cold miss");
    }

    /// Issue #494 follow-up — REGRESSION GUARD: GDN slots stacked on an
    /// entry-bearing INTERNAL node (the multi-turn C2-fix scenario) are fully
    /// reclaimable by `evict_one_lru(GdnSlots)` via internal-strip + leaf
    /// cascade. Empirically verified; locks the #494-fix behaviour in.
    #[test]
    fn test_internal_node_gdn_slots_fully_reclaimed() {
        use std::sync::{Arc, Mutex};
        let tree = RadixTree::new();
        let released: Arc<Mutex<std::collections::HashSet<u32>>> =
            Arc::new(Mutex::new(std::collections::HashSet::new()));
        let sink = released.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |ids| {
            let mut s = sink.lock().unwrap();
            for id in ids {
                s.insert(id.0);
            }
        })));

        // [1,2] internal node holds GDN slot 100 (chunk-boundary snapshot
        // inc_ref'd onto the shared prefix); two forked leaves hold 200/300.
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        tree.insert(&[1, 2, 5, 6], make_entry_gdn(4, Some(30), &[(4, 300)]));

        while tree.evict_one_lru(ResourceKind::GdnSlots) {}

        let s = released.lock().unwrap();
        assert!(s.contains(&100), "internal-node GDN slot 100 reclaimed (strip)");
        assert!(s.contains(&200), "leaf GDN slot 200 reclaimed");
        assert!(s.contains(&300), "leaf GDN slot 300 reclaimed");
    }

    /// Issue #494 follow-up — REGRESSION GUARD for the cascade + lock-safety
    /// invariants that govern FA-block reclamation on entry-bearing INTERNAL
    /// nodes under forked multi-session prefixes.
    ///
    /// Context: `block_refs` is cumulative-from-root and inc_ref'd once per
    /// insert, so an entry-bearing node that later gains children (an internal
    /// node) holds its OWN +1 pool refcount on its prefix blocks. A naive fear
    /// is that leaf-only `evict_one_lru(FaBlocks)` can never reach those blocks
    /// (because `collect_evictable_leaves` exposes entry-bearing internal nodes
    /// for GDN-strip only, `has_blocks=false`). This test EMPIRICALLY documents
    /// that the leaf-cascade DOES reclaim them: evicting the descendant leaves
    /// turns the internal node back into a leaf, which the next eviction round
    /// reclaims. So no dedicated "subtree eviction" is required for FA blocks —
    /// the cascade is sufficient. This test locks that behaviour in.
    ///
    /// It also pins INV-1 (lock safety): while a forked child is locked, the
    /// ancestor's block must NOT be released; after unlock it must be.
    #[test]
    fn test_internal_node_fa_blocks_reclaimed_by_cascade_and_lock_safe() {
        use std::sync::{Arc, Mutex};

        let tree = RadixTree::new();
        let released: Arc<Mutex<std::collections::HashSet<BlockId>>> =
            Arc::new(Mutex::new(std::collections::HashSet::new()));
        let sink = released.clone();
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
            let mut s = sink.lock().unwrap();
            for &id in ids {
                s.insert(id);
            }
        })));

        // [1,2] becomes an entry-bearing INTERNAL node (block b10); two forked
        // children:
        //   [1,2,3,4] leaf (b20) — left UNLOCKED
        //   [1,2,5,6] leaf (b30) — held LOCKED (in-flight reuse)
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 100, 20));
        tree.insert(&[1, 2, 5, 6], make_entry_tagged(4, 100, 30));

        // Hold [1,2,5,6] locked. INV-1: this also locks ancestor [1,2]
        // (lock_ref bumped on the whole path by match_prefix_and_lock).
        let held = tree.match_prefix_and_lock(&[1, 2, 5, 6]);

        // While the forked child is locked, FA eviction may reclaim the OTHER
        // unlocked leaf (b20) but must NEVER release the locked ancestor's b10
        // nor the locked leaf's b30.
        while tree.evict_one_lru(ResourceKind::FaBlocks) {}
        {
            let s = released.lock().unwrap();
            assert!(
                !s.contains(&10),
                "INV-1: ancestor block b10 must NOT be released while a forked child is locked"
            );
            assert!(
                !s.contains(&30),
                "INV-1: locked leaf block b30 must NOT be released"
            );
        }

        // Release the in-flight lock; the whole [1,2] subtree is now
        // unreferenced and the cascade must reclaim every block.
        tree.unlock(&held);
        while tree.evict_one_lru(ResourceKind::FaBlocks) {}

        let s = released.lock().unwrap();
        assert!(s.contains(&10), "cascade reclaims internal-node block b10 after unlock");
        assert!(s.contains(&20), "leaf block b20 reclaimed");
        assert!(s.contains(&30), "formerly-locked leaf block b30 reclaimed");
    }

    // -------- P2.4 SLRU / pin -------------------------------------------

    #[test]
    fn test_pinned_entry_survives_eviction() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry(2, &[0u8; 80])); // pin target
        tree.insert(&[3, 4], make_entry(2, &[1u8; 80])); // evictable

        assert!(tree.set_pinned(&[1, 2], true), "pin target exists");
        tree.insert(&[5, 6], make_entry(2, &[2u8; 80]));

        // Evict until no more candidates — pinned must survive.
        while tree.evict_one_lru(ResourceKind::AnyEvictable) {}

        let r1 = tree.match_prefix_and_lock(&[1, 2]);
        assert!(r1.entry.is_some(), "pinned entry must not be evicted");
        tree.unlock(&r1);

        // Unpin — now it becomes evictable.
        tree.set_pinned(&[1, 2], false);
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        assert!(r.entry.is_none(), "unpinned entry now evictable");
    }

    // -------- AC7 PagedStats impl ---------------------------------------

    #[test]
    fn test_radix_paged_stats_surfaces_real_values() {
        use crate::stats::{CacheStats, PagedStats};
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3], make_entry(3, b"snap"));

        // Initial state
        assert_eq!(tree.hits(), 0);
        assert_eq!(tree.misses(), 0);
        assert_eq!(tree.shared_blocks(), 0);
        assert_eq!(tree.cow_copies(), 0);

        // A successful match bumps shared_blocks + cow_copies (both
        // increment together under the current donor-copy semantics).
        let r = tree.match_prefix_and_lock(&[1, 2, 3]);
        tree.unlock(&r);
        assert_eq!(<RadixTree as CacheStats>::hits(&tree), 1);
        assert_eq!(<RadixTree as PagedStats>::shared_blocks(&tree), 1);
        assert_eq!(<RadixTree as PagedStats>::cow_copies(&tree), 1);

        // A miss bumps misses only.
        let _r = tree.match_prefix_and_lock(&[9, 9, 9]);
        assert_eq!(<RadixTree as CacheStats>::misses(&tree), 1);
    }

    // -------- Phase 2.7-a — mtp_filled schema + release-hook wiring ----

    /// Build an entry that is tagged as MTP-filled. The entry stores
    /// one BlockId in block_refs[0] so the release-hook path (S6) has
    /// something to hand to the callback; tests use the received
    /// `mtp_filled` bool to verify the plumb.
    fn make_entry_mtp(token_len: usize, byte_size: usize, tag: BlockId, mtp_filled: bool) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta { kv_bytes: byte_size, ..Default::default() },
            block_refs: vec![vec![tag]],
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    /// RT-28: an overwrite by a draft-filled entry (`mtp_filled=true`) never
    /// inherits the target-only `kv_disk_id` of an AR-filled old entry; an old
    /// draft-filled entry still inherits (the same-prefix re-finalize case).
    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M2-cache-l2", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn inherit_skips_draft_filled() {
        let resident = |filled: bool, disk: Option<u64>| {
            let mut e = make_entry_mtp(128, 4096, 3, filled);
            e.meta.tier = Tier::Resident;
            e.kv_disk_id = disk.map(DiskId);
            e
        };
        let toks: Vec<u32> = (0..128u32).collect();

        // Old AR-filled with a disk copy + GPU copy, new draft-filled: no inherit.
        let tree = RadixTree::new();
        tree.insert(&toks, resident(false, Some(7)));
        tree.insert(&toks, resident(true, None));
        let r = tree.match_prefix_and_lock(&toks);
        let e = r.entry.as_ref().expect("entry present");
        assert!(e.mtp_filled);
        assert!(e.kv_disk_id.is_none(), "AR disk copy must not carry into a draft-filled entry");
        tree.unlock(&r);

        // Old draft-filled with a disk copy, new draft-filled: inherits.
        let tree = RadixTree::new();
        tree.insert(&toks, resident(true, Some(9)));
        tree.insert(&toks, resident(true, None));
        let r = tree.match_prefix_and_lock(&toks);
        let e = r.entry.as_ref().expect("entry present");
        assert_eq!(e.kv_disk_id, Some(DiskId(9)), "draft-filled old entry still inherits");
        tree.unlock(&r);

        // Old AR-filled, new AR-filled: unchanged behaviour (inherits).
        let tree = RadixTree::new();
        tree.insert(&toks, resident(false, Some(5)));
        tree.insert(&toks, resident(false, None));
        let r = tree.match_prefix_and_lock(&toks);
        let e = r.entry.as_ref().expect("entry present");
        assert_eq!(e.kv_disk_id, Some(DiskId(5)), "AR over AR keeps inheriting");
        tree.unlock(&r);
    }

    #[test]
    fn test_mtp_filled_default_false_construction() {
        // The default helpers (make_entry/make_entry_tagged/make_entry_split)
        // all pass mtp_filled=false. Confirm the default plumbs through
        // the insert -> match path unchanged.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry(2, &[0u8; 80]));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        let e = r.entry.as_ref().unwrap();
        assert!(!e.mtp_filled, "default construction must be mtp_filled=false");
        tree.unlock(&r);
    }

    #[test]
    fn test_mtp_filled_true_construction_roundtrip() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_mtp(2, 80, 42, true));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        let e = r.entry.as_ref().unwrap();
        assert!(e.mtp_filled, "mtp_filled=true must round-trip through insert");
        tree.unlock(&r);
    }

    #[test]
    fn test_release_hook_receives_false_for_ar_only_entry() {
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        let tree = RadixTree::new();
        let got: StdArc<StdMutex<Vec<bool>>> = StdArc::new(StdMutex::new(Vec::new()));
        let got_hook = got.clone();
        tree.set_block_release_hook(Some(Box::new(move |_ids, mtp_filled| {
            got_hook.lock().unwrap().push(mtp_filled);
        })));
        tree.insert(&[1, 2], make_entry_mtp(2, 80, 10, false));
        tree.insert(&[3, 4], make_entry_mtp(2, 80, 20, false));
        tree.insert(&[5, 6], make_entry_mtp(2, 80, 30, false));
        // Drain all three via reactive eviction.
        while tree.evict_one_lru(ResourceKind::FaBlocks) {}
        let recorded = got.lock().unwrap();
        assert_eq!(recorded.len(), 3, "release hook fires once per leaf");
        for &f in recorded.iter() {
            assert!(!f, "AR-only entries must yield mtp_filled=false to hook");
        }
    }

    #[test]
    fn test_release_hook_receives_true_for_mtp_entry() {
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        let tree = RadixTree::new();
        let got: StdArc<StdMutex<Vec<bool>>> = StdArc::new(StdMutex::new(Vec::new()));
        let got_hook = got.clone();
        tree.set_block_release_hook(Some(Box::new(move |_ids, mtp_filled| {
            got_hook.lock().unwrap().push(mtp_filled);
        })));
        tree.insert(&[1, 2], make_entry_mtp(2, 80, 10, true));
        tree.insert(&[3, 4], make_entry_mtp(2, 80, 20, true));
        tree.insert(&[5, 6], make_entry_mtp(2, 80, 30, true));
        while tree.evict_one_lru(ResourceKind::FaBlocks) {}
        let recorded = got.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        for &f in recorded.iter() {
            assert!(f, "MTP-filled entries must yield mtp_filled=true to hook");
        }
    }

    // -------- FR-4 AD-6 tombstone cascade ------------------------------

    #[test]
    fn test_tombstone_reclaimed_inline_after_last_child_eviction() {
        // Insert two entries sharing a prefix "[1,2]". This forces a
        // split at insert time — the mid-node "[1,2]" is a tombstone
        // (GDN state non-truncatable). Evicting the two children leaves
        // the tombstone orphaned; AD-6 reclaims it inline.
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 10, 1));
        tree.insert(&[1, 2, 5, 6], make_entry_tagged(4, 10, 2));
        // Evict both leaves.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        // AD-6: the tombstone at "[1,2]" should now be gone. Walking
        // from root: root.children should no longer have key=1 because
        // the tombstone was reclaimed cascading upward.
        let root = tree.root.read().unwrap();
        assert!(
            root.children.is_empty(),
            "root should have no children after tombstone reclaimed (root.children.len={})",
            root.children.len()
        );
    }

    #[test]
    fn test_overwrite_release_passes_old_mtp_filled() {
        // Insert MTP-filled entry first, then overwrite with AR-only
        // entry at same prefix. The release hook for the OLD entry
        // must see mtp_filled=true; the new entry is not yet evicted.
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        let tree = RadixTree::new();
        let got: StdArc<StdMutex<Vec<bool>>> = StdArc::new(StdMutex::new(Vec::new()));
        let got_hook = got.clone();
        tree.set_block_release_hook(Some(Box::new(move |_ids, mtp_filled| {
            got_hook.lock().unwrap().push(mtp_filled);
        })));
        tree.insert(&[1, 2], make_entry_mtp(2, 80, 100, true));
        tree.insert(&[1, 2], make_entry_mtp(2, 80, 200, false));
        let recorded = got.lock().unwrap();
        assert_eq!(recorded.len(), 1, "exactly one overwrite-release fires");
        assert!(recorded[0], "overwrite-released OLD entry was mtp_filled=true");
    }

    // -------- Issue #520 — caliber-A radix metrics ----------------------

    /// Page-aligned entry with `page_size=4`, `n_blocks` block ids, and
    /// `token_len = n_blocks * 4`. Lets tests exercise full / partial /
    /// hollow caliber-A classification with small token sequences.
    fn make_entry_paged(n_blocks: usize, kv_bytes: usize) -> PrefixEntry {
        let blocks: Vec<BlockId> = (0..n_blocks as BlockId).collect();
        PrefixEntry {
            token_len: n_blocks * 4,
            meta: PrefixMeta { kv_bytes, ..Default::default() },
            block_refs: vec![blocks],
            gdn_slot_ids: Vec::new(),
            page_size: 4,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    fn full_tokens(n_blocks: usize) -> Vec<TokenId> {
        (0..(n_blocks * 4) as TokenId).map(|t| t + 1).collect()
    }

    #[test]
    fn test_caliber_a_full_hit() {
        let tree = RadixTree::new();
        // 2 blocks ⇒ token_len = 8, page_size = 4.
        let toks = full_tokens(2);
        tree.insert(&toks, make_entry_paged(2, 800));
        // Exact-match query ⇒ aligned_matched_len == prompt_len == 8 ⇒ full.
        let r = tree.match_prefix_and_lock(&toks);
        tree.record_match_classification(&r, toks.len());
        tree.unlock(&r);
        let m = tree.metrics();
        assert_eq!(m.prefix_match_hits, 1, "full hit counted");
        assert_eq!(m.prefix_match_partial, 0, "not partial");
        assert_eq!(m.prefix_match_misses, 0, "not a miss");
        // hit_rate invariant.
        let denom = m.prefix_match_hits + m.prefix_match_misses;
        assert!(m.prefix_match_hits as f64 / denom as f64 <= 1.0);
        // #8: 2 blocks of an 800-byte / 2-block entry ⇒ all 800 saved.
        assert_eq!(m.kv_memory_saved, 800);
    }

    #[test]
    fn test_caliber_a_non_page_aligned_full_descend_is_hit() {
        // The whole-prefix-reuse caliber: an entry whose token_len is NOT a
        // page multiple, queried by its EXACT tokens. The ENTIRE prompt is
        // found in the tree (best_matched_len == prompt_len), and ≥1 aligned
        // block is reused, so this is a HIT — the unavoidable sub-page tail
        // (aligned_matched_len = 4 < prompt_len = 6, because KV is page-
        // blocked) must NOT demote it to partial. This is exactly the live
        // /v1/stats scenario (identical repeat request): without this rule
        // `hit_rate` reads ~0 even while radix actively reuses KV.
        let tree = RadixTree::new();
        let toks: Vec<TokenId> = (1..=6).collect(); // token_len = 6
        let entry = PrefixEntry {
            token_len: 6,
            meta: PrefixMeta { kv_bytes: 400, ..Default::default() },
            block_refs: vec![vec![10, 11]], // 2 blocks (8 token slots, last partial)
            gdn_slot_ids: Vec::new(),
            page_size: 4,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        };
        tree.insert(&toks, entry);
        let r = tree.match_prefix_and_lock(&toks);
        tree.record_match_classification(&r, toks.len());
        tree.unlock(&r);
        let m = tree.metrics();
        // Exactly one of hits/partial/misses is bumped (mutual exclusivity).
        assert_eq!(
            m.prefix_match_hits + m.prefix_match_partial + m.prefix_match_misses,
            1,
        );
        // best_matched_len = 6 == prompt_len = 6 ⇒ HIT (whole prompt cached),
        // despite aligned_matched_len = 4 < 6 (inherent sub-page tail).
        assert_eq!(m.prefix_match_hits, 1, "whole prompt reused ⇒ hit");
        assert_eq!(m.prefix_match_partial, 0, "not demoted by sub-page tail");
        assert_eq!(m.prefix_match_misses, 0);
    }

    #[test]
    fn test_caliber_a_partial_hit() {
        let tree = RadixTree::new();
        // Insert a 3-block entry (token_len=12), then a divergent
        // sibling sharing the first ~6 tokens to force a partial-edge
        // match. Simplest: query a prompt LONGER than the entry — the
        // entry covers only part of the prompt ⇒ partial.
        let entry_toks = full_tokens(2); // token_len=8
        tree.insert(&entry_toks, make_entry_paged(2, 800));
        // Query 12 tokens sharing the first 8 ⇒ matched_len=8,
        // aligned=8, prompt_len=12 ⇒ 0 < 8 < 12 ⇒ partial.
        let mut query = entry_toks.clone();
        query.extend_from_slice(&[99, 100, 101, 102]);
        let r = tree.match_prefix_and_lock(&query);
        tree.record_match_classification(&r, query.len());
        tree.unlock(&r);
        let m = tree.metrics();
        assert_eq!(m.prefix_match_partial, 1, "partial reuse counted");
        assert_eq!(m.prefix_match_hits, 0, "not a full hit");
        assert_eq!(m.prefix_match_misses, 0, "not a miss");
    }

    #[test]
    fn test_caliber_a_hollow_hit_counts_as_miss() {
        let tree = RadixTree::new();
        // token_len=2 with page_size=64 ⇒ any match yields
        // aligned_matched_len=0 (no full page) ⇒ hollow hit ⇒ miss.
        tree.insert(&[1, 2], make_entry_tagged(2, 10, 7));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        tree.record_match_classification(&r, 2);
        tree.unlock(&r);
        let m = tree.metrics();
        assert_eq!(m.prefix_match_misses, 1, "hollow hit ⇒ caliber-A miss");
        assert_eq!(m.prefix_match_hits, 0);
        assert_eq!(m.prefix_match_partial, 0);
        // #8: a hollow hit reuses no blocks ⇒ 0 saved.
        assert_eq!(m.kv_memory_saved, 0);
        // The legacy raw atom still counts it as a hit (deliberate divergence).
        assert_eq!(tree.hits(), 1);
    }

    #[test]
    fn test_caliber_a_true_miss() {
        let tree = RadixTree::new();
        tree.insert(&full_tokens(2), make_entry_paged(2, 800));
        let r = tree.match_prefix_and_lock(&[900, 901, 902]);
        assert!(r.entry.is_none());
        tree.record_match_classification(&r, 3);
        let m = tree.metrics();
        assert_eq!(m.prefix_match_misses, 1);
        assert_eq!(m.prefix_match_hits, 0);
        assert_eq!(m.prefix_match_partial, 0);
    }

    #[test]
    fn test_lookup_alone_never_classifies() {
        // Regression guard for the fix that separated classification
        // (`record_match_classification`) from lookup
        // (`match_prefix_and_lock`) — a single client request used to
        // call `match_prefix_and_lock` multiple times internally, which
        // (before the fix) double-counted the caliber-A counters.
        let tree = RadixTree::new();
        let toks = full_tokens(2); // token_len=8, page_size=4
        tree.insert(&toks, make_entry_paged(2, 800));

        let hit_query = toks.clone();
        let mut partial_query = toks.clone();
        partial_query.extend_from_slice(&[99, 100]);
        let miss_query = vec![900, 901, 902];

        // A mix of hit / partial / miss lookups, none of which should
        // move any caliber-A counter on their own.
        for query in [&hit_query, &partial_query, &miss_query, &hit_query, &partial_query] {
            let r = tree.match_prefix_and_lock(query);
            tree.unlock(&r);
        }

        let before = tree.metrics();
        assert_eq!(before.prefix_match_hits, 0, "lookup alone must not classify");
        assert_eq!(before.prefix_match_partial, 0, "lookup alone must not classify");
        assert_eq!(before.prefix_match_misses, 0, "lookup alone must not classify");
        assert_eq!(before.kv_memory_saved, 0, "lookup alone must not classify");

        // Explicitly classify exactly one of the lookups (the exact-match
        // hit) — exactly one counter should move by exactly 1.
        let r = tree.match_prefix_and_lock(&hit_query);
        tree.record_match_classification(&r, hit_query.len());
        tree.unlock(&r);

        let after = tree.metrics();
        assert_eq!(after.prefix_match_hits, 1, "exactly one classification recorded");
        assert_eq!(after.prefix_match_partial, 0);
        assert_eq!(after.prefix_match_misses, 0);
    }

    #[test]
    fn test_set_pinned_does_not_move_caliber_counters() {
        let tree = RadixTree::new();
        let toks = full_tokens(2);
        tree.insert(&toks, make_entry_paged(2, 800));
        let before = tree.metrics();
        // Pin + unpin — must not bump any caliber-A counter.
        assert!(tree.set_pinned(&toks, true));
        assert!(tree.set_pinned(&toks, false));
        let after = tree.metrics();
        assert_eq!(before.prefix_match_hits, after.prefix_match_hits);
        assert_eq!(before.prefix_match_partial, after.prefix_match_partial);
        assert_eq!(before.prefix_match_misses, after.prefix_match_misses);
        assert_eq!(before.kv_memory_saved, after.kv_memory_saved);
    }

    #[test]
    fn test_evictions_counter_and_cachestats() {
        use crate::stats::CacheStats;
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 80, 1));
        tree.insert(&[3, 4], make_entry_tagged(2, 80, 2));
        assert_eq!(tree.metrics().evictions, 0);
        // Evict a resource-bearing leaf ⇒ counter +1.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.metrics().evictions, 1);
        // CacheStats::evictions() now returns the live counter (not 0).
        assert_eq!(<RadixTree as CacheStats>::evictions(&tree), 1);
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(<RadixTree as CacheStats>::evictions(&tree), 2);
    }

    #[test]
    fn test_evictions_not_counted_for_tombstone_reclaim() {
        let tree = RadixTree::new();
        // Shared prefix forces a tombstone mid-node at insert split.
        tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 10, 1));
        tree.insert(&[1, 2, 5, 6], make_entry_tagged(4, 10, 2));
        // Evicting the two resource-bearing leaves counts +2; the
        // tombstone reclaim that cascades up frees no pool resource and
        // must NOT increment the counter.
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(
            tree.metrics().evictions,
            2,
            "only the two resource-bearing leaf evictions count; tombstone reclaim adds 0",
        );
    }

    #[test]
    fn test_evictions_counted_on_inline_path() {
        // T-02: the pool-pressure inline path (`evict_one_lru_inline` →
        // `remove_leaf_inline`) is the production evict regime; it must
        // also bump the #9 counter (only when freed_bytes > 0).
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 80, 1));
        tree.insert(&[3, 4], make_entry_tagged(2, 80, 2));
        assert_eq!(tree.metrics().evictions, 0);
        // Evict a resource-bearing leaf via the inline path ⇒ counter +1.
        let evicted = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
        assert!(evicted.is_some(), "a resource-bearing leaf was evicted");
        assert_eq!(
            tree.metrics().evictions,
            1,
            "inline-path eviction bumps the #9 counter (T-02)",
        );
        let evicted2 = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
        assert!(evicted2.is_some());
        assert_eq!(tree.metrics().evictions, 2);
    }

    fn live_held_tier(tree: &RadixTree, path: &[TokenId]) -> Option<Tier> {
        let node = tree.find_node_at_path_no_touch(path)?;
        let n = node.read().unwrap();
        n.entry.as_ref().map(|e| e.meta.tier)
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_skip_live_held_a() {
        // FIX9 C5: A (older) is live-held (predicate false for its id), B is
        // freeable: B is returned, A stays Resident and is never demoted.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 80, 1)); // A
        tree.insert(&[3, 4], make_entry_tagged(2, 80, 2)); // B
        let frees = |ids: &[BlockId], _mtp: bool| !ids.contains(&1);
        let first = tree
            .evict_one_lru_inline_freeing(ResourceKind::FaBlocks, &frees)
            .expect("B is freeable");
        assert_eq!(first.block_ids, vec![2], "B is picked, not the older A");
        assert_eq!(live_held_tier(&tree, &[1, 2]), Some(Tier::Resident));
        assert!(tree
            .evict_one_lru_inline_freeing(ResourceKind::FaBlocks, &frees)
            .is_none());
        assert_eq!(live_held_tier(&tree, &[1, 2]), Some(Tier::Resident));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_skip_live_held_b() {
        // One freeable block keeps the entry eligible.
        let tree = RadixTree::new();
        let mut a = make_entry_tagged(2, 80, 1);
        a.block_refs = vec![vec![1, 5]];
        tree.insert(&[1, 2], a); // A
        tree.insert(&[3, 4], make_entry_tagged(2, 80, 2)); // B
        let frees = |ids: &[BlockId], _mtp: bool| ids.contains(&5) || !ids.contains(&1);
        let first = tree
            .evict_one_lru_inline_freeing(ResourceKind::FaBlocks, &frees)
            .expect("A has one freeable block");
        assert!(first.block_ids.contains(&1), "older A is the victim");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_skip_live_held_c() {
        // The default path is unchanged: the older entry goes first.
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 80, 1)); // A
        tree.insert(&[3, 4], make_entry_tagged(2, 80, 2)); // B
        let first = tree
            .evict_one_lru_inline(ResourceKind::FaBlocks)
            .expect("a victim");
        assert_eq!(first.block_ids, vec![1], "A first on the default path");
    }

    #[test]
    fn test_walk_node_stats_quiescent() {
        let tree = RadixTree::new();
        // Two sibling leaves under root ⇒ root + 2 leaves = 3 nodes.
        tree.insert(&full_tokens(2), make_entry_paged(2, 800));
        let other: Vec<TokenId> = (100..108).collect();
        tree.insert(&other, make_entry_paged(2, 800));
        let (nodes, active_refs, pinned) = tree.walk_node_stats();
        assert_eq!(nodes, 3, "root + 2 leaves");
        assert_eq!(active_refs, 0, "no held locks in quiescent state");
        assert_eq!(pinned, 0, "nothing pinned");
        // Pin one entry ⇒ pinned == 1.
        assert!(tree.set_pinned(&full_tokens(2), true));
        let (_, _, pinned2) = tree.walk_node_stats();
        assert_eq!(pinned2, 1);
        // Lock a path ⇒ active_references reflects the held lock_ref.
        let r = tree.match_prefix_and_lock(&full_tokens(2));
        let (_, active_refs2, _) = tree.walk_node_stats();
        assert!(active_refs2 >= 1, "held lock_ref reflected in walk");
        tree.unlock(&r);
    }

    #[test]
    fn test_lock_ref_violations_stays_zero() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 80, 1));
        let r = tree.match_prefix_and_lock(&[1, 2]);
        // Locked leaf — evict must fail and the violation counter stays 0.
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.lock_ref_violations(), 0);
        tree.unlock(&r);
    }

    // ===== Cross-restart reinsert + manifest-node hook tests =====

    // reinsert_ondisk rebuilds a tier=OnDisk entry that match_prefix_and_lock
    // finds with the recovered disk membership — the radix half of rehydrate.
    #[test]
    fn reinsert_ondisk_rebuilds_matchable_on_disk_entry() {
        let tree = RadixTree::new();
        let tokens: Vec<TokenId> = vec![10, 20, 30, 40, 50];
        tree.reinsert_ondisk(
            &tokens,
            5,
            64,
            true,
            Some(DiskId(7)),
            vec![(128usize, DiskId(8)), (256usize, DiskId(9))],
        );
        let r = tree.match_prefix_and_lock(&tokens);
        assert_eq!(r.matched_len, 5);
        let e = r.entry.as_ref().expect("reinserted entry must match");
        assert_eq!(e.meta.tier, Tier::OnDisk, "reinserted entry must be OnDisk");
        assert_eq!(e.kv_disk_id, Some(DiskId(7)));
        assert_eq!(e.gdn_disk_ids, vec![(128, DiskId(8)), (256, DiskId(9))]);
        assert!(e.mtp_filled);
        assert!(e.block_refs.is_empty(), "no GPU residency after reinsert");
        assert!(e.gdn_slot_ids.is_empty());
        tree.unlock(&r);
    }

    // The manifest-node hook fires (with the right membership tuple) when a
    // leaf is demoted to OnDisk — the capture side of cross-restart persistence.
    #[test]
    fn manifest_node_hook_fires_on_kv_demote() {
        use std::sync::{Arc, Mutex};
        let mut tree = RadixTree::new();
        // WriteThrough so a fresh (hit=0) leaf is eligible to spill in the test.
        tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThrough);
        // Capture every manifest-node call.
        type Captured = (Vec<TokenId>, usize, bool, Option<DiskId>, Vec<(usize, DiskId)>);
        let captured: Arc<Mutex<Vec<Captured>>> = Arc::new(Mutex::new(Vec::new()));
        let cap2 = Arc::clone(&captured);
        tree.set_manifest_node_hook(Some(Box::new(move |toks, tl, mtp, kv, gdn| {
            cap2.lock().unwrap().push((toks.to_vec(), tl, mtp, kv, gdn.to_vec()));
        })));
        // Install a KV spill hook that always accepts (returns a fixed DiskId).
        tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| Some(DiskId(42)))));
        tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
        // Insert a leaf with KV blocks (Resident), then demote it to disk.
        let tokens: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&tokens, make_entry_tagged(4, 100, 5));
        assert!(tree.demote_leaf_kv_to_disk(&tokens), "demote should spill+succeed");
        let recs = captured.lock().unwrap();
        assert_eq!(recs.len(), 1, "exactly one manifest-node record on demote");
        let (toks, tl, _mtp, kv, _gdn) = &recs[0];
        assert_eq!(toks, &tokens);
        assert_eq!(*tl, 4);
        assert_eq!(*kv, Some(DiskId(42)), "recorded the spilled KV disk id");
    }

    // G-NEW-U: `detach_child_if_still_reclaimable` unit tests. These build
    // the parent/child structure by hand (no tree walk needed) since the
    // helper takes the parent `Arc` + key + expected-child `Arc` directly.

    /// (a) A clean tombstone (no entry, no children, evictable) at the
    /// expected identity detaches and returns `true`.
    #[test]
    fn detach_child_if_still_reclaimable_detaches_clean_tombstone() {
        let tree = RadixTree::new();
        let child = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, child.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        assert!(tree.detach_child_if_still_reclaimable(&parent, 1, &child));
        assert!(!parent.read().unwrap().children.contains_key(&1));
    }

    /// (b) A concurrent `insert` re-finalized the node in place (`entry` is
    /// now `Some`) — same `Arc`, but no longer reclaimable. Must decline.
    #[test]
    fn detach_child_if_still_reclaimable_declines_when_entry_present() {
        let tree = RadixTree::new();
        let mut c = RadixNode::new_leaf_for_test();
        c.entry = Some(Arc::new(make_entry(4, b"x")));
        let child = Arc::new(RwLock::new(c));
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, child.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        assert!(!tree.detach_child_if_still_reclaimable(&parent, 1, &child));
        assert!(
            parent.read().unwrap().children.contains_key(&1),
            "must not detach a node that now carries an entry"
        );
    }

    /// (c) The node gained a live child of its own — no longer a leaf tombstone.
    #[test]
    fn detach_child_if_still_reclaimable_declines_when_child_has_children() {
        let tree = RadixTree::new();
        let mut c = RadixNode::new_leaf_for_test();
        c.children
            .insert(99, Arc::new(RwLock::new(RadixNode::new_leaf_for_test())));
        let child = Arc::new(RwLock::new(c));
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, child.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        assert!(!tree.detach_child_if_still_reclaimable(&parent, 1, &child));
        assert!(
            parent.read().unwrap().children.contains_key(&1),
            "must not detach a node that gained children"
        );
    }

    /// (d) `split_node` interposed a DIFFERENT `Arc` at `key` between the
    /// decision and the detach attempt — identity check must catch this even
    /// though the examined (stale) `Arc` is itself still a clean tombstone.
    #[test]
    fn detach_child_if_still_reclaimable_declines_on_identity_mismatch() {
        let tree = RadixTree::new();
        let examined = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        let different = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, different.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        assert!(!tree.detach_child_if_still_reclaimable(&parent, 1, &examined));
        assert!(
            parent.read().unwrap().children.contains_key(&1),
            "the different node at the key must survive untouched"
        );
    }

    /// (e) `try_write` CONTENTION decline. The helper deliberately never
    /// blocks on the child — a blocking `write()` under the parent lock,
    /// while safe against `split_node` post-G-NEW-Y (both now acquire
    /// parent-then-child), would still park this reclaim behind any
    /// long-lived reader of the child (e.g. an in-flight `match_prefix_
    /// and_lock`) — so a merely-contended child lock is an outcome the
    /// helper must handle, not just a state mismatch. Held read guard here
    /// = the cheapest deterministic stand-in for a concurrent reader; no
    /// threads needed.
    #[test]
    fn detach_child_if_still_reclaimable_declines_when_child_lock_contended() {
        let tree = RadixTree::new();
        let child = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, child.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        // The child is a clean tombstone — it would detach if the lock were
        // free (proved by test (a) on the identical setup). The ONLY reason
        // this must decline is the contended `try_write`.
        let held = child.read().unwrap();
        assert!(!tree.detach_child_if_still_reclaimable(&parent, 1, &child));
        drop(held);
        assert!(
            parent.read().unwrap().children.contains_key(&1),
            "a contended child lock must decline, never block or force-detach"
        );
        // And the decline is transient, not sticky: with the lock free the
        // same call now succeeds (the one automatic retry the two leaf call
        // sites get from `reclaim_empty_tombstones` relies on exactly this).
        assert!(tree.detach_child_if_still_reclaimable(&parent, 1, &child));
    }

    /// (f) `lock_ref > 0` decline — the child became non-evictable (an
    /// in-flight `match_prefix_and_lock` landed on it) after the caller's
    /// snapshot. This is the decline path `remove_leaf`'s post-`take()`
    /// window can actually reach in production, and it is the one that used
    /// to strand `in_mamba_lru == true` on an entry-less node (see
    /// `remove_leaf_clears_chain_membership_even_when_parent_detach_declines`).
    #[test]
    fn detach_child_if_still_reclaimable_declines_when_child_is_lock_held() {
        let tree = RadixTree::new();
        let child = Arc::new(RwLock::new(RadixNode::new_leaf_for_test()));
        child
            .read()
            .unwrap()
            .lock_ref
            .fetch_add(1, Ordering::Relaxed);
        let mut parent_node = RadixNode::new_leaf_for_test();
        parent_node.children.insert(1, child.clone());
        let parent = Arc::new(RwLock::new(parent_node));

        assert!(!tree.detach_child_if_still_reclaimable(&parent, 1, &child));
        assert!(
            parent.read().unwrap().children.contains_key(&1),
            "must not detach a node an in-flight match holds locked"
        );
    }

    /// G-NEW-U follow-up (INV-SYNC): the chain-detach must happen at the
    /// `entry.take()` site, in the same write-lock hold, NOT be deferred to
    /// `detach_child_if_still_reclaimable`'s later parent-detach — which can
    /// DECLINE. INV-SYNC (`in_mamba_lru == entry present && gdn_slot_ids
    /// non-empty`) is a function of `entry` alone; tree attachment is
    /// irrelevant to it. Folding the chain-detach into the guarded
    /// parent-detach therefore left a real violation window: a declined
    /// detach kept `in_mamba_lru == true` on a node whose `entry` was already
    /// `None`.
    ///
    /// Forcing the decline: bump the doomed leaf's `lock_ref` from inside the
    /// `gdn_release` hook, which fires after the write guard is dropped but
    /// before the parent-detach — so the helper sees `!is_evictable()` and
    /// declines, leaving the node attached to the tree (asserted below, since
    /// that is what makes this a decline case and not a plain removal).
    ///
    /// NOTE a hook-injected concurrent *re-finalize* (the shape
    /// `tests/radix_detach_identity_test.rs` uses) canNOT falsify this: the
    /// racer's own `insert` re-syncs `in_mamba_lru` to its new entry under
    /// the insert-overwrite mount, masking the stranded flag. The
    /// contention/lock-ref declines are the only observable path.
    #[test]
    fn remove_leaf_clears_chain_membership_even_when_parent_detach_declines() {
        let tree = Arc::new(RadixTree::new());
        let path: Vec<TokenId> = vec![7, 8, 9];
        let mut e = make_entry(3, b"xyz");
        e.gdn_slot_ids = vec![(0, GdnSlotId(5))];
        e.meta.gdn_bytes = 8;
        tree.insert(&path, e);
        assert_eq!(
            tree.mamba_lru_len(),
            1,
            "precondition: leaf is on the chain"
        );

        let child = tree
            .root
            .read()
            .unwrap()
            .children
            .get(&7)
            .cloned()
            .expect("precondition: leaf hangs off the root at key 7");

        let victim = child.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |_ids| {
            // Post-`take()`, pre-parent-detach: make the node non-evictable
            // so the parent-detach must decline.
            victim
                .read()
                .unwrap()
                .lock_ref
                .fetch_add(1, Ordering::Relaxed);
        })));

        assert!(
            tree.remove_leaf(&path) > 0,
            "precondition: the leaf was removed"
        );

        // The decline actually happened (this is what the test is about).
        assert!(
            tree.root.read().unwrap().children.contains_key(&7),
            "setup check: the parent-detach must have DECLINED, leaving the \
             node attached — otherwise this test proves nothing"
        );
        let n = child.read().unwrap();
        assert!(n.entry.is_none(), "the entry was taken");
        assert!(
            !n.in_mamba_lru,
            "INV-SYNC: an entry-less node must never stay flagged \
             in_mamba_lru, even when its parent-detach declined"
        );
        drop(n);
        assert_eq!(
            tree.mamba_lru_len(),
            0,
            "the chain link must be gone too, not just the node-local flag"
        );
    }

    /// Sibling of `remove_leaf_clears_chain_membership_even_when_parent_
    /// detach_declines` for `remove_leaf_inline` — flagged by red-team as a
    /// coverage gap: the two hook-based integration tests in
    /// `radix_detach_identity_test.rs` only cover the HELPER's decline (a
    /// racing `insert`), which cannot observe a stranded `in_mamba_lru` flag
    /// (the racer's own insert re-syncs it, masking the bug this guards).
    /// This test instead drives the SAME contention/lock_ref decline as the
    /// `remove_leaf` version above, but through `evict_one_lru_inline` (the
    /// production KV-pressure path), so `remove_leaf_inline`'s own
    /// unconditional `mamba_lru_detach` (at its `entry.take()` site) has a
    /// falsifying guard too.
    #[test]
    fn remove_leaf_inline_clears_chain_membership_even_when_parent_detach_declines() {
        let tree = Arc::new(RadixTree::new());
        let path: Vec<TokenId> = vec![17, 18, 19];
        let mut e = make_entry(3, b"xyz");
        e.gdn_slot_ids = vec![(0, GdnSlotId(6))];
        e.meta.gdn_bytes = 8;
        tree.insert(&path, e);
        assert_eq!(
            tree.mamba_lru_len(),
            1,
            "precondition: leaf is on the chain"
        );

        let child = tree
            .root
            .read()
            .unwrap()
            .children
            .get(&17)
            .cloned()
            .expect("precondition: leaf hangs off the root at key 17");

        let victim = child.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |_ids| {
            // Post-`take()`, pre-parent-detach: make the node non-evictable
            // so the parent-detach must decline.
            victim
                .read()
                .unwrap()
                .lock_ref
                .fetch_add(1, Ordering::Relaxed);
        })));

        assert!(
            tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_some(),
            "precondition: the leaf was removed via remove_leaf_inline"
        );

        assert!(
            tree.root.read().unwrap().children.contains_key(&17),
            "setup check: the parent-detach must have DECLINED, leaving the \
             node attached — otherwise this test proves nothing"
        );
        let n = child.read().unwrap();
        assert!(n.entry.is_none(), "the entry was taken");
        assert!(
            !n.in_mamba_lru,
            "INV-SYNC: an entry-less node must never stay flagged \
             in_mamba_lru, even when remove_leaf_inline's parent-detach \
             declined"
        );
        drop(n);
        assert_eq!(
            tree.mamba_lru_len(),
            0,
            "the chain link must be gone too, not just the node-local flag"
        );
    }

    // -------- placement_hints: path refs, p2 class, release -------

    pub(super) type ReleasedGdn = std::sync::Arc<std::sync::Mutex<std::collections::HashSet<u32>>>;
    pub(super) type ReleasedBlocks = std::sync::Arc<std::sync::Mutex<std::collections::HashSet<BlockId>>>;

    pub(super) fn hook_gdn(tree: &RadixTree) -> ReleasedGdn {
        let released: ReleasedGdn = Default::default();
        let sink = released.clone();
        tree.set_gdn_release_hook(Some(Box::new(move |ids| {
            let mut s = sink.lock().unwrap();
            for id in ids {
                s.insert(id.0);
            }
        })));
        released
    }

    pub(super) fn hook_blocks(tree: &RadixTree) -> ReleasedBlocks {
        let released: ReleasedBlocks = Default::default();
        let sink = released.clone();
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
            let mut s = sink.lock().unwrap();
            for &id in ids {
                s.insert(id);
            }
        })));
        released
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_p2_last_resort_class() {
        let tree = RadixTree::new();
        // p2 path: [1,2] (internal) -> [1,2,3,4] (leaf). Oldest, shallow
        // (depth 4 < the 1024-token immunity gate): protection must not
        // depend on depth.
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&a, make_entry_tagged(4, 100, 11));
        tree.insert(&[5, 6], make_entry_tagged(2, 100, 20));
        tree.insert(&[7, 8], make_entry_tagged(2, 100, 30));
        assert_eq!(
            tree.acquire_path_refs(&a, 2),
            PathRefOutcome::Applied { nodes: 2 }
        );
        // Whole path protected, PRIO_HIGH on every node.
        assert_eq!(tree.hint_refs_for_test(&a), vec![(1, 0, false), (1, 0, false)]);
        assert_eq!(tree.session_ref_for_test(&a), Some((PrefixMeta::PRIO_HIGH, 1)));
        assert_eq!(
            tree.session_ref_for_test(&[1, 2]),
            Some((PrefixMeta::PRIO_HIGH, 1))
        );

        // The two unhinted leaves go first even though the p2 leaf is older.
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.hint_refs_for_test(&[5, 6]).is_empty(), "unhinted leaf evicted");
        assert!(tree.hint_refs_for_test(&[7, 8]).is_empty(), "unhinted leaf evicted");
        assert_eq!(tree.hint_refs_for_test(&a).len(), 2, "p2 path still intact");

        // Last resort: with nothing else left the p2 leaf is taken (forward
        // progress).
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.hint_refs_for_test(&a).len() < 2, "p2 leaf evicted last");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_chain_p2_last_resort() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        // Chain order (head = coldest): X (p2), Y, Z.
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[3, 4], make_entry_gdn(2, Some(20), &[(2, 200)]));
        tree.insert(&[5, 6], make_entry_gdn(2, Some(30), &[(2, 300)]));
        assert_eq!(
            tree.acquire_path_refs(&[1, 2], 2),
            PathRefOutcome::Applied { nodes: 1 }
        );

        // Phase 1 skips the p2 head and takes Y, then Z.
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(released.lock().unwrap().contains(&200));
        assert!(!released.lock().unwrap().contains(&100));
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(released.lock().unwrap().contains(&300));
        assert!(!released.lock().unwrap().contains(&100));
        // Phase 2: only p2 left -> it goes (lowest LRU p2).
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(released.lock().unwrap().contains(&100));

        // Matched-entry refusal intact: a locked p2 node is never taken in
        // phase 2 either.
        let tree2 = RadixTree::new();
        let released2 = hook_gdn(&tree2);
        tree2.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        assert_eq!(
            tree2.acquire_path_refs(&[1, 2], 2),
            PathRefOutcome::Applied { nodes: 1 }
        );
        let held = tree2.match_prefix_and_lock(&[1, 2]);
        assert!(!tree2.evict_one_lru(ResourceKind::GdnSlots));
        assert!(released2.lock().unwrap().is_empty());
        tree2.unlock(&held);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_chain_p2_phase2_takes_coldest() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        // Chain order (head = coldest): X, Y, Z, all p2. Phase 1 moves each
        // skipped node to the tail for `cap` (64) rounds, rotating the chain
        // 64 % 3 = 1 place; phase 2 must still take X first, then Y.
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[3, 4], make_entry_gdn(2, Some(20), &[(2, 200)]));
        tree.insert(&[5, 6], make_entry_gdn(2, Some(30), &[(2, 300)]));
        for p in [[1, 2], [3, 4], [5, 6]] {
            assert_eq!(
                tree.acquire_path_refs(&p, 2),
                PathRefOutcome::Applied { nodes: 1 }
            );
        }
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        {
            let r = released.lock().unwrap();
            assert!(r.contains(&100), "coldest p2 goes first: {r:?}");
            assert!(!r.contains(&200) && !r.contains(&300), "{r:?}");
        }
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        {
            let r = released.lock().unwrap();
            assert!(r.contains(&200), "next-coldest p2 second: {r:?}");
            assert!(!r.contains(&300), "hottest p2 kept: {r:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_chain_p2_phase2_strips_internal_before_leaf() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        // Internal I = [1,2] with leaves A = [1,2,3,4] and B = [1,2,5,6], all
        // p2. A match on I touches it to the chain tail: chain A, B, I.
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        tree.insert(&[1, 2, 5, 6], make_entry_gdn(4, Some(30), &[(4, 300)]));
        for p in [[1, 2, 3, 4], [1, 2, 5, 6]] {
            assert!(matches!(
                tree.acquire_path_refs(&p, 2),
                PathRefOutcome::Applied { .. }
            ));
        }
        let held = tree.match_prefix_and_lock(&[1, 2]);
        tree.unlock(&held);
        // Phase 2 strips I first (its KV stays) although it is the hottest.
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        {
            let r = released.lock().unwrap();
            assert!(r.contains(&100), "internal p2 stripped first: {r:?}");
            assert!(!r.contains(&200) && !r.contains(&300), "{r:?}");
        }
        let held = tree.match_prefix_and_lock(&[1, 2]);
        assert_eq!(held.matched_len, 2, "I keeps its KV");
        tree.unlock(&held);
        // Then the coldest p2 leaf; the newest leaf is kept.
        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        {
            let r = released.lock().unwrap();
            assert!(r.contains(&200), "coldest p2 leaf second: {r:?}");
            assert!(!r.contains(&300), "newest p2 leaf kept: {r:?}");
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_chain_p2_phase2_keeps_order_five_nodes() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        // Five p2 leaves: phase 1 rotates the chain 64 % 5 = 4 places per
        // call. Without the order restore the second call would take the
        // hottest (500); with it the evictions go 100, 200, 300 in order.
        let paths: [[TokenId; 2]; 5] = [[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]];
        for (i, p) in paths.iter().enumerate() {
            let slot = 100 * (i as u32 + 1);
            tree.insert(p, make_entry_gdn(2, Some(10 * (i as BlockId + 1)), &[(2, slot)]));
        }
        for p in &paths {
            assert_eq!(
                tree.acquire_path_refs(p, 2),
                PathRefOutcome::Applied { nodes: 1 }
            );
        }
        for (step, want) in [100u32, 200, 300].into_iter().enumerate() {
            assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
            let r = released.lock().unwrap();
            assert_eq!(r.len(), step + 1, "one slot per call: {r:?}");
            assert!(r.contains(&want), "call {} takes {want}: {r:?}", step + 1);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_shared_keeps_other_tier() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let path: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&path, make_entry_gdn(4, Some(20), &[(4, 200)]));

        // Leader p3, follower p1 on the same path.
        assert_eq!(
            tree.acquire_path_refs(&path, 3),
            PathRefOutcome::Applied { nodes: 2 }
        );
        assert_eq!(
            tree.acquire_path_refs(&path, 1),
            PathRefOutcome::Applied { nodes: 2 }
        );
        assert_eq!(tree.hint_refs_for_test(&path), vec![(0, 1, true), (0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 2);

        // Follower p0: its own refs drop, the leader's p3 refs and pin stay.
        let r = tree.release_path_refs(&path, 1);
        assert_eq!((r.nodes, r.freed, r.gdn_stripped, r.shared_kept), (2, 0, 0, 2));
        assert_eq!(tree.hint_refs_for_test(&path), vec![(0, 1, true), (0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 2);

        // Leader p0 afterwards: last p3 ref -> unpin, unheld path freed now.
        let r = tree.release_path_refs(&path, 3);
        assert_eq!(r.nodes, 2);
        assert_eq!(r.shared_kept, 0);
        assert_eq!(r.freed, 2, "leaf freed, then its now-childless parent");
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_frees_unheld_now() {
        let tree = RadixTree::new();
        let gdn = hook_gdn(&tree);
        let blocks = hook_blocks(&tree);
        // [1,2] internal (two children); [1,2,3,4] is the plan's leaf.
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        tree.insert(&[1, 2, 5, 6], make_entry_gdn(4, Some(30), &[(4, 300)]));
        let path: Vec<TokenId> = vec![1, 2, 3, 4];
        assert_eq!(
            tree.acquire_path_refs(&path, 1),
            PathRefOutcome::Applied { nodes: 2 }
        );

        let r = tree.release_path_refs(&path, 1);
        assert_eq!((r.nodes, r.freed, r.gdn_stripped, r.shared_kept), (2, 1, 1, 0));
        // Leaf: KV + GDN released now.
        assert!(gdn.lock().unwrap().contains(&200));
        assert!(blocks.lock().unwrap().contains(&20));
        // Internal node: GDN snapshot stripped, KV kept; sibling untouched.
        assert!(gdn.lock().unwrap().contains(&100));
        assert!(!blocks.lock().unwrap().contains(&10));
        assert!(!gdn.lock().unwrap().contains(&300));
        assert!(!blocks.lock().unwrap().contains(&30));
        assert_eq!(tree.hint_refs_for_test(&[1, 2]).len(), 1, "KV node kept");
        assert_eq!(tree.session_ref_for_test(&[1, 2]).map(|p| p.1), Some(0));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn release_keeps_running_request_node() {
        // (a) A running request matched the internal node itself: after the
        // plan's leaf is freed the node (now childless) and its GDN snapshot
        // are kept and counted in shared_kept.
        let tree = RadixTree::new();
        let gdn = hook_gdn(&tree);
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        let path: Vec<TokenId> = vec![1, 2, 3, 4];
        assert_eq!(
            tree.acquire_path_refs(&path, 1),
            PathRefOutcome::Applied { nodes: 2 }
        );
        let held = tree.match_prefix_and_lock(&[1, 2]);
        assert_eq!(held.matched_len, 2);
        let r = tree.release_path_refs(&path, 1);
        assert_eq!((r.nodes, r.freed, r.shared_kept), (2, 1, 1));
        assert!(gdn.lock().unwrap().contains(&200));
        assert!(!gdn.lock().unwrap().contains(&100), "held node's GDN kept");
        assert_eq!(tree.hint_refs_for_test(&[1, 2]).len(), 1);
        tree.unlock(&held);

        // (b) A running request holds the plan's leaf: nothing is freed.
        let tree = RadixTree::new();
        let gdn = hook_gdn(&tree);
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        assert_eq!(
            tree.acquire_path_refs(&path, 1),
            PathRefOutcome::Applied { nodes: 2 }
        );
        let held = tree.match_prefix_and_lock(&path);
        assert_eq!(held.matched_len, 4);
        let r = tree.release_path_refs(&path, 1);
        assert_eq!(r.freed, 0);
        assert!(r.shared_kept >= 1);
        assert!(!gdn.lock().unwrap().contains(&200), "held leaf's GDN kept");
        assert_eq!(tree.hint_refs_for_test(&path).len(), 2);
        tree.unlock(&held);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hint_refs_survive_overwrite_and_split() {
        let tree = RadixTree::new();
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        assert_eq!(
            tree.acquire_path_refs(&a, 2),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.hint_refs_for_test(&a), vec![(1, 0, false)]);

        // Insert-overwrite of the same key: the replacement keeps the holder.
        tree.insert(&a, make_entry_tagged(4, 100, 11));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(1, 0, false)]);
        assert_eq!(tree.session_ref_for_test(&a), Some((PrefixMeta::PRIO_HIGH, 1)));

        // A split below/above the node (diverging insert) keeps them on the
        // node that holds the path end.
        tree.insert(&[1, 2, 9, 9], make_entry_tagged(4, 100, 12));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(1, 0, false)]);
        assert_eq!(tree.session_ref_for_test(&a), Some((PrefixMeta::PRIO_HIGH, 1)));

        // And the p2 class still protects it against the unhinted sibling.
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.hint_refs_for_test(&[1, 2, 9, 9]).is_empty());
        assert_eq!(tree.hint_refs_for_test(&a), vec![(1, 0, false)]);

        // Release drops the ref without underflow.
        let r = tree.release_path_refs(&a, 2);
        assert_eq!(r.nodes, 1);
    }

    // -------- placement_hints: hold generations -------

    fn held(tree: &RadixTree, path: &[TokenId], tier: u8) -> PathHold {
        let (out, hold) = tree.acquire_path_refs_held(path, tier);
        assert!(matches!(out, PathRefOutcome::Applied { .. }), "{out:?}");
        hold
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_release_after_leaf_evicted_reaches_ancestors() {
        let tree = RadixTree::new();
        tree.insert(&[1], make_entry_tagged(1, 100, 10));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 11));
        tree.insert(&[1, 3], make_entry_tagged(2, 100, 12));
        let hold = held(&tree, &[1, 2], 2);
        assert_eq!(hold.len(), 2);
        assert!(tree.remove_leaf(&[1, 2]) > 0);
        assert!(tree.session_ref_for_test(&[1, 2]).is_none());

        let r = tree.release_path_refs_held(&[1, 2], 2, &hold);
        assert_eq!(r.nodes, 1, "only the surviving ancestor is touched");
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(0, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_release_skips_reinserted_entry() {
        let tree = RadixTree::new();
        tree.insert(&[1], make_entry_tagged(1, 100, 10));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 11));
        let hold_a = held(&tree, &[1, 2], 2);
        assert!(tree.remove_leaf(&[1, 2]) > 0);
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 13));
        let hold_b = held(&tree, &[1, 2], 2);
        assert_ne!(hold_a, hold_b);
        assert!(!tree.hold_is_current(&[1, 2], &hold_a));
        assert!(tree.hold_is_current(&[1, 2], &hold_b));

        let r = tree.release_path_refs_held(&[1, 2], 2, &hold_a);
        assert_eq!(r.nodes, 1, "only the shared ancestor carries A's generation");
        assert_eq!(tree.hint_refs_for_test(&[1, 2]), vec![(1, 0, false), (1, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1, 2]),
            Some((PrefixMeta::PRIO_HIGH, 1))
        );
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_HIGH, 1)),
            "keeps exactly B's ref"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_gen_survives_overwrite_and_rewrite() {
        let tree = RadixTree::new();
        let _gdn = hook_gdn(&tree);
        tree.insert(&[1], make_entry_gdn(1, Some(10), &[(1, 100)]));
        tree.insert(&[1, 2], make_entry_gdn(2, Some(11), &[(2, 200)]));
        tree.insert(&[1, 3], make_entry_gdn(2, Some(12), &[(2, 300)]));
        let hold = held(&tree, &[1, 2], 2);
        assert!(tree.hold_is_current(&[1, 2], &hold));

        // Insert-overwrite of the leaf, then a copy_of rewrite of the internal
        // node (GDN strip).
        tree.insert(&[1, 2], make_entry_gdn(2, Some(14), &[(2, 400)]));
        assert!(tree.hold_is_current(&[1, 2], &hold));
        assert!(tree.strip_gdn_from_node(&[1]) > 0);
        assert!(tree.hold_is_current(&[1], &hold));
        assert!(tree.hold_is_current(&[1, 2], &hold));

        let r = tree.release_path_refs_held(&[1, 2], 2, &hold);
        assert_eq!(r.nodes, 2);
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(0, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    fn hook_strip_at_1(tree: &RadixTree, plen: usize) {
        if plen == 1 {
            assert!(tree.strip_gdn_from_node(&[1]) > 0);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_survives_rewrite_during_acquire() {
        let tree = RadixTree::new();
        let _gdn = hook_gdn(&tree);
        tree.insert(&[1], make_entry_gdn(1, Some(10), &[(1, 100)]));
        tree.insert(&[1, 2], make_entry_gdn(2, Some(11), &[(2, 200)]));
        tree.insert(&[1, 3], make_entry_gdn(2, Some(12), &[(2, 300)]));
        // A copy_of rewrite (GDN strip) of [1] lands right after its
        // guarded stamp/increment block.
        ACQUIRE_STEP_HOOK.with(|c| c.set(Some(hook_strip_at_1)));
        let (out, hold) = tree.acquire_path_refs_held(&[1, 2], 2);
        ACQUIRE_STEP_HOOK.with(|c| c.set(None));
        assert_eq!(out, PathRefOutcome::Applied { nodes: 2 });
        assert!(tree.hold_is_current(&[1], &hold));
        assert!(tree.hold_is_current(&[1, 2], &hold));
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(1, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_HIGH, 1))
        );
        let r = tree.release_path_refs_held(&[1, 2], 2, &hold);
        assert_eq!(r.nodes, 2);
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(0, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
    }

    fn hook_overwrite_at_1(tree: &RadixTree, plen: usize) {
        if plen == 1 {
            // Insert-overwrite replaces the entry (carrying refs and gen).
            tree.insert(&[1], make_entry_tagged(1, 100, 13));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_rollback_after_rewrite_during_p3_acquire() {
        let mut tree = RadixTree::new();
        tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThrough);
        tree.set_pin_budget_bytes(1 << 20);
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| Some(DiskId(42)))));
        tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
        let l2: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&[1], make_entry_tagged(1, 100, 10));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 11));
        tree.insert(&l2, make_entry_tagged(4, 200, 12));
        assert_eq!(tree.demote_path_kv_to_disk(&l2), DemoteOutcome::Demoted);
        // The p3 ref of [1] is already taken when its entry is replaced, so a
        // GDN strip (needs p3 == 0) cannot be the rewrite here; an
        // insert-overwrite swaps the entry in the same window.
        ACQUIRE_STEP_HOOK.with(|c| c.set(Some(hook_overwrite_at_1)));
        let (out, hold) = tree.acquire_path_refs_held(&l2, 3);
        ACQUIRE_STEP_HOOK.with(|c| c.set(None));
        assert_eq!(out, PathRefOutcome::NotPinnable);
        assert!(hold.is_empty());
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(0, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&[1]).map(|(_, s)| s),
            Some(0),
            "the replaced entry survives and its refs were undone"
        );
        assert_eq!(tree.pin_state_for_test(&[1]), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        assert_eq!(tree.pin_count_for_test(), 0);
    }

    // -------- placement_hints: p3 pin -------

    fn host_leaf(token_len: usize, host_id: u64) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes: 0,
                kv_host_bytes: 10,
                tier: Tier::HostResident,
                ..Default::default()
            },
            block_refs: Vec::new(),
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: Some(HostBlobId(host_id)),
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    fn tier_at(tree: &RadixTree, path: &[TokenId]) -> Tier {
        tree.find_exact_entry_no_touch(path).unwrap().meta.tier
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_never_candidate_no_ttl() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        tree.insert(&[5, 6], make_entry_tagged(2, 100, 20));
        tree.insert(&[9, 9], make_entry_tagged(2, 100, 30));
        assert_eq!(
            tree.acquire_path_refs(&a, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        // An admin pin with a tiny TTL on another node proves the sweep runs
        // while the p3 pin (no TTL) is untouched.
        assert_eq!(
            tree.pin_with_ttl(&[9, 9], std::time::Duration::from_millis(1)),
            PinOutcome::Pinned
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(tree.expire_pins(), 1, "only the TTL pin expires");
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 1);
        assert_eq!(tree.pinned_bytes_for_test(), 100);

        // Pressure takes both unpinned leaves, then no victim: p3 is never a
        // candidate.
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_pinned_skip_counts() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[5, 6], make_entry_tagged(2, 100, 20));
        assert_eq!(
            tree.pin_with_ttl(&[1, 2], std::time::Duration::from_secs(60)),
            PinOutcome::Pinned
        );
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert!(tree.find_exact_entry_no_touch(&[1, 2]).is_some(), "pinned leaf survives");
        assert!(tree.find_exact_entry_no_touch(&[5, 6]).is_none(), "unpinned leaf is the victim");
        assert!(tree.evict_pinned_skips() >= 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn evict_pinned_skip_zero_without_pin() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[5, 6], make_entry_tagged(2, 100, 20));
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert_eq!(tree.evict_pinned_skips(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_pin_reasserted_after_demote() {
        // T1 GPU -> host demote keeps the pin.
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        tree.set_kv_host_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| {
            Some(HostBlobId(7))
        })));
        let a: Vec<TokenId> = vec![1, 2, 3];
        tree.insert(&a, make_entry_tagged(3, 100, 10));
        assert_eq!(
            tree.acquire_path_refs(&a, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.demote_path_kv_to_host(&a, false), DemoteOutcome::Demoted);
        assert_eq!(tier_at(&tree, &a), Tier::HostResident);
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(
            tree.pin_state_for_test(&a),
            Some(PrefixMeta::PIN_GPU_RESIDENT)
        );
        assert_eq!(tree.pin_count_for_test(), 1);

        // GDN strip is refused for a p3 node and leaves the pin set.
        let tree2 = RadixTree::new();
        tree2.set_pin_budget_bytes(1 << 20);
        let _g = hook_gdn(&tree2);
        tree2.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        tree2.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(20), &[(4, 200)]));
        assert_eq!(
            tree2.acquire_path_refs(&[1, 2], 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree2.strip_gdn_from_node(&[1, 2]), 0);
        assert_eq!(tree2.hint_refs_for_test(&[1, 2]), vec![(0, 1, true)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_demote_declined_for_swa_pool() {
        let mk = |swa_pool: bool| {
            let tree = RadixTree::new();
            let _blocks = hook_blocks(&tree);
            let _gdn = hook_gdn(&tree);
            tree.set_kv_host_spill_hook(Some(Box::new(|_b, _p, _mtp, _swa_only| {
                Some(HostBlobId(7))
            })));
            tree.set_kv_host_demote_swa_pool(swa_pool);
            tree.insert(&[1, 2, 3], make_entry_tagged(3, 100, 10));
            (tree, _blocks, _gdn)
        };
        let a: Vec<TokenId> = vec![1, 2, 3];
        // Control: flag false, plain-FA flavor demotes.
        let (tree, _b, _g) = mk(false);
        assert_eq!(tree.demote_path_kv_to_host(&a, false), DemoteOutcome::Demoted);
        assert_eq!(tier_at(&tree, &a), Tier::HostResident);
        // Flag true: plain-FA flavor declines, tier stays Resident.
        let (tree, _b, _g) = mk(true);
        assert_ne!(tree.demote_path_kv_to_host(&a, false), DemoteOutcome::Demoted);
        assert_eq!(tier_at(&tree, &a), Tier::Resident);
        // Flag true: window-only flavor still demotes.
        let (tree, _b, _g) = mk(true);
        assert_eq!(tree.demote_path_kv_to_host(&a, true), DemoteOutcome::Demoted);
        assert_eq!(tier_at(&tree, &a), Tier::HostResident);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_takes_window_only_router() {
        // Wedge conditions: no other evictable GPU-resident leaf (the child is
        // the only leaf) and the disk demote is absent; the host spill budget
        // (1 blob) is full after the child's window-only spill.
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
                let mut u = used.lock().unwrap();
                if *u >= 1 {
                    return None;
                }
                *u += 1;
                Some(HostBlobId(1))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[1, 2, 3], make_entry_tagged(3, 100, 20));
        assert_eq!(
            tree.demote_path_kv_to_host(&[1, 2, 3], true),
            DemoteOutcome::Demoted
        );
        assert_eq!(*used.lock().unwrap(), 1, "budget full: child is a window-only router");
        assert_eq!(tier_at(&tree, &[1, 2, 3]), Tier::HostResident);

        let first = tree
            .evict_one_lru_inline(ResourceKind::FaBlocks)
            .expect("window-only host router is reclaimable");
        assert!(first.block_ids.is_empty());
        assert!(tree.find_node_at_path_no_touch(&[1, 2, 3]).is_none());
        assert_eq!(*used.lock().unwrap(), 0, "blob released");

        assert!(tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_some());
        assert_eq!(tier_at(&tree, &[1, 2]), Tier::HostResident);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_prefers_unprotected_router() {
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        let next = Arc::new(Mutex::new(0u64));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
                let mut u = used.lock().unwrap();
                if *u >= 2 {
                    return None;
                }
                *u += 1;
                let mut n = next.lock().unwrap();
                *n += 1;
                Some(HostBlobId(*n))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[1, 2, 3], make_entry_tagged(3, 100, 20));
        tree.insert(&[1, 2, 4], make_entry_tagged(3, 100, 30));
        assert_eq!(
            tree.demote_path_kv_to_host(&[1, 2, 3], false),
            DemoteOutcome::Demoted
        );
        assert_eq!(
            tree.demote_path_kv_to_host(&[1, 2, 4], false),
            DemoteOutcome::Demoted
        );
        assert_eq!(*used.lock().unwrap(), 2, "budget full");
        // Protect the older router with a p2 hint ref.
        let older = tree.find_node_at_path_no_touch(&[1, 2, 3]).unwrap();
        older
            .read()
            .unwrap()
            .entry
            .as_ref()
            .unwrap()
            .meta
            .hint_p2_refs
            .fetch_add(1, Ordering::Relaxed);

        assert!(tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_some());
        assert!(
            tree.find_node_at_path_no_touch(&[1, 2, 4]).is_none(),
            "newer unprotected router removed"
        );
        assert!(
            tree.find_node_at_path_no_touch(&[1, 2, 3]).is_some(),
            "older p2-hinted router kept"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_demotes_to_disk_first() {
        // Budget-1 host tier full with the child's blob; a T3 hook exists, so
        // the reclaim demotes the host router to disk instead of deleting it.
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
                let mut u = used.lock().unwrap();
                if *u >= 1 {
                    return None;
                }
                *u += 1;
                Some(HostBlobId(1))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        tree.set_host_kv_to_disk_hook(Some(Box::new(|host_id, _kind, _path| {
            Some(DiskId(1000 + host_id.0))
        })));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&[1, 2, 3], make_entry_tagged(3, 100, 20));
        assert_eq!(
            tree.demote_path_kv_to_host(&[1, 2, 3], false),
            DemoteOutcome::Demoted
        );
        assert!(tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_some());
        assert!(
            tree.find_node_at_path_no_touch(&[1, 2, 3]).is_some(),
            "router demoted, not deleted"
        );
        assert_eq!(tier_at(&tree, &[1, 2, 3]), Tier::OnDisk);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_bounded_when_internal_never_fits() {
        // The host hook declines every offer for the internal node [1,2], so
        // each call would free one more host router; the cap (2 * kv_bytes of
        // [1,2], each router holds kv_bytes) stops it after two.
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        let next = Arc::new(Mutex::new(0u64));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, p, _mtp, _swa| {
                if p == [1, 2] {
                    return None;
                }
                let mut u = used.lock().unwrap();
                if *u >= 3 {
                    return None;
                }
                *u += 1;
                let mut n = next.lock().unwrap();
                *n += 1;
                Some(HostBlobId(*n))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        for (i, last) in [3u32, 4, 5].into_iter().enumerate() {
            let p = [1, 2, last];
            tree.insert(&p, make_entry_tagged(3, 100, 20 + i as BlockId));
            assert_eq!(tree.demote_path_kv_to_host(&p, false), DemoteOutcome::Demoted);
        }
        let mut results = Vec::new();
        while let Some(e) = tree.evict_one_lru_inline(ResourceKind::FaBlocks) {
            results.push(e);
            assert!(results.len() <= 3, "reclaim must stop");
        }
        assert_eq!(results.len(), 3, "two reclaims, then the drop");
        assert!(results[0].block_ids.is_empty() && results[1].block_ids.is_empty());
        assert!(!results[2].block_ids.is_empty(), "call 3 drops [1,2]");
        let left = [3u32, 4, 5]
            .iter()
            .filter(|l| tree.find_node_at_path_no_touch(&[1, 2, **l]).is_some())
            .count();
        assert_eq!(left, 1, "at most two routers removed");
        let n = tree.find_node_at_path_no_touch(&[1, 2]).expect("[1,2] stays as a router");
        assert!(n.read().unwrap().entry.is_none(), "[1,2] entry dropped");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn internal_kv_drop_skips_pinned_internal_node() {
        // [1,2] is an internal node with host-router children. The host hook
        // declines [1,2] and, during that offer, pins it (the node was an
        // unpinned candidate when picked). With the budget below its kv_bytes
        // no router is reclaimed and no GPU leaf exists, so the last step
        // (drop the node's own KV) must see the pin and decline.
        let tree = Arc::new(RadixTree::new());
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        tree.set_pin_budget_bytes(1 << 20);
        tree.set_kv_host_budget_bytes(50);
        let next = Arc::new(Mutex::new(0u64));
        {
            let t = tree.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, p, _mtp, _swa| {
                if p == [1, 2] {
                    let ttl = std::time::Duration::from_secs(60);
                    assert_eq!(t.pin_with_ttl(&[1, 2], ttl), PinOutcome::Pinned);
                    return None;
                }
                let mut n = next.lock().unwrap();
                *n += 1;
                Some(HostBlobId(*n))
            })));
        }
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        for (i, last) in [3u32, 4].into_iter().enumerate() {
            let p = [1, 2, last];
            tree.insert(&p, make_entry_tagged(3, 100, 20 + i as BlockId));
            assert_eq!(tree.demote_path_kv_to_host(&p, false), DemoteOutcome::Demoted);
        }
        let out = tree.evict_one_lru_inline(ResourceKind::FaBlocks);
        assert!(out.is_none_or(|e| e.block_ids.is_empty()), "pinned [1,2] must not be dropped");
        let n = tree.find_node_at_path_no_touch(&[1, 2]).expect("[1,2] stays");
        let g = n.read().unwrap();
        let e = g.entry.as_ref().expect("[1,2] entry kept");
        assert!(!e.block_refs.is_empty(), "GPU blocks kept");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_credit_resets_after_gpu_eviction() {
        // As the bounded test, plus a newer GPU leaf [7,8] the host hook
        // accepts: after the cap, the LRU leaf is evicted (GPU blocks freed),
        // which resets the credit, so the next call reclaims again.
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        let next = Arc::new(Mutex::new(0u64));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, p, _mtp, _swa| {
                if p == [1, 2] {
                    return None;
                }
                let mut u = used.lock().unwrap();
                if *u >= 3 {
                    return None;
                }
                *u += 1;
                let mut n = next.lock().unwrap();
                *n += 1;
                Some(HostBlobId(*n))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        for (i, last) in [3u32, 4, 5].into_iter().enumerate() {
            let p = [1, 2, last];
            tree.insert(&p, make_entry_tagged(3, 100, 20 + i as BlockId));
            assert_eq!(tree.demote_path_kv_to_host(&p, false), DemoteOutcome::Demoted);
        }
        tree.insert(&[7, 8], make_entry_tagged(2, 100, 30));
        let r1 = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("call 1");
        let r2 = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("call 2");
        let r3 = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("call 3");
        assert!(r1.block_ids.is_empty() && r2.block_ids.is_empty(), "calls 1-2 reclaim");
        assert!(!r3.block_ids.is_empty(), "call 3 evicts the GPU leaf [7,8]");
        let r4 = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("call 4");
        assert!(r4.block_ids.is_empty(), "call 4: reclaim ran again after the reset");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_skipped_when_internal_exceeds_host_budget() {
        // [1,2] holds more KV than the whole host store: no router is
        // reclaimed for it; the call drops its own entry instead.
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let next = Arc::new(Mutex::new(0u64));
        tree.set_kv_host_budget_bytes(100 - 1);
        tree.set_kv_host_spill_hook(Some(Box::new(move |_b, p, _mtp, _swa| {
            if p == [1, 2] {
                return None;
            }
            let mut n = next.lock().unwrap();
            *n += 1;
            Some(HostBlobId(*n))
        })));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        for (i, last) in [3u32, 4].into_iter().enumerate() {
            let p = [1, 2, last];
            tree.insert(&p, make_entry_tagged(3, 10, 20 + i as BlockId));
            assert_eq!(tree.demote_path_kv_to_host(&p, false), DemoteOutcome::Demoted);
        }
        let r = tree.evict_one_lru_inline(ResourceKind::FaBlocks).expect("drop");
        assert!(!r.block_ids.is_empty(), "the drop frees [1,2]'s blocks");
        for last in [3u32, 4] {
            assert!(
                tree.find_node_at_path_no_touch(&[1, 2, last]).is_some(),
                "router {last} kept"
            );
        }
        let n = tree.find_node_at_path_no_touch(&[1, 2]).expect("[1,2] stays");
        assert!(n.read().unwrap().entry.is_none(), "[1,2] entry dropped");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn host_router_reclaim_respects_priority_immunity() {
        let tree = RadixTree::new();
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        let used = Arc::new(Mutex::new(0usize));
        let next = Arc::new(Mutex::new(0u64));
        {
            let used = used.clone();
            tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _mtp, _swa| {
                let mut u = used.lock().unwrap();
                if *u >= 2 {
                    return None;
                }
                *u += 1;
                let mut n = next.lock().unwrap();
                *n += 1;
                Some(HostBlobId(*n))
            })));
        }
        {
            let used = used.clone();
            tree.set_host_release_hook(Some(Box::new(move |ids| {
                let mut u = used.lock().unwrap();
                *u = u.saturating_sub(ids.len());
            })));
        }
        let long = PrefixMeta::PRIORITY_IMMUNITY_MIN_TOKENS;
        let mut older: Vec<TokenId> = vec![1, 2, 3];
        older.extend(std::iter::repeat_n(7, long));
        let mut newer: Vec<TokenId> = vec![1, 2, 4];
        newer.extend(std::iter::repeat_n(7, long));
        tree.insert(&[1, 2], make_entry_tagged(2, 100, 10));
        tree.insert(&older, make_entry_tagged(older.len(), 100, 20));
        tree.insert(&newer, make_entry_tagged(newer.len(), 100, 30));
        assert_eq!(tree.demote_path_kv_to_host(&older, false), DemoteOutcome::Demoted);
        assert_eq!(tree.demote_path_kv_to_host(&newer, false), DemoteOutcome::Demoted);
        tree.find_node_at_path_no_touch(&older)
            .unwrap()
            .read()
            .unwrap()
            .entry
            .as_ref()
            .unwrap()
            .meta
            .priority
            .store(PrefixMeta::PRIO_HIGH, Ordering::Relaxed);

        assert!(tree.evict_one_lru_inline(ResourceKind::FaBlocks).is_some());
        assert!(
            tree.find_node_at_path_no_touch(&newer).is_none(),
            "non-immune router removed"
        );
        assert!(
            tree.find_node_at_path_no_touch(&older).is_some(),
            "older PRIO_HIGH router kept"
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_t3_last_resort_and_no_delete() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        tree.set_host_kv_to_disk_hook(Some(Box::new(|host_id, _kind, _path| {
            Some(DiskId(1000 + host_id.0))
        })));
        let u: Vec<TokenId> = vec![1, 2, 3];
        let p: Vec<TokenId> = vec![4, 5, 6];
        tree.insert(&u, host_leaf(3, 1));
        tree.insert(&p, host_leaf(3, 2));
        assert_eq!(
            tree.acquire_path_refs(&p, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.pinned_bytes_for_test(), 10);

        // Unpinned host entry goes to disk first.
        assert!(tree.demote_coldest_host_kv_to_disk());
        assert_eq!(tier_at(&tree, &u), Tier::OnDisk);
        assert_eq!(tier_at(&tree, &p), Tier::HostResident);

        // Delete paths veto the p3 node.
        assert_eq!(tree.remove_leaf(&p), 0);
        assert!(tree.remove_leaf_inline(&p).is_none());
        assert!(tree.hint_refs_for_test(&p).len() == 1);

        // No unpinned host victim remains: the p3 leaf goes to SSD, pin kept.
        assert!(tree.demote_coldest_host_kv_to_disk());
        assert_eq!(tier_at(&tree, &p), Tier::OnDisk);
        assert_eq!(tree.hint_refs_for_test(&p), vec![(0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 1);
        assert_eq!(tree.pinned_bytes_for_test(), 10);

        // Still never deleted.
        assert_eq!(tree.remove_leaf(&p), 0);
        assert!(tree.remove_leaf_inline(&p).is_none());
        assert_eq!(tree.hint_refs_for_test(&p).len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn alloc_blocked_by_pins_error() {
        use crate::cache::KVCacheCoordinator;
        use crate::memory::{BlockPool, MemoryError};
        use crate::LayerType;

        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        assert_eq!(
            tree.acquire_path_refs(&a, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.pinned_bytes(), 100);
        assert_eq!(tree.pin_budget(), 1 << 20);

        let pool = BlockPool::with_blocks(4, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let _held = coord.alloc_n_with_evict(4, None).unwrap();
        // Pool exhausted; the only tree entry is p3 -> no victim, existing error.
        let err = coord.alloc_n_with_evict(1, Some(&tree)).unwrap_err();
        assert!(matches!(err, MemoryError::PoolExhausted { total: 4 }));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn admin_unpin_keeps_hint_pin() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2];
        let b: Vec<TokenId> = vec![3, 4];
        tree.insert(&a, make_entry_tagged(2, 100, 10));
        tree.insert(&b, make_entry_tagged(2, 100, 20));
        let ttl = std::time::Duration::from_secs(60);

        // hint first, then admin pin + admin unpin: the hint pin and charge stay.
        assert_eq!(
            tree.acquire_path_refs(&a, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.pin_with_ttl(&a, ttl), PinOutcome::Refreshed);
        assert!(tree.unpin(&a));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(tree.pin_count_for_test(), 1);
        assert_eq!(tree.pinned_bytes_for_test(), 100);
        assert!(!tree.unpin(&a), "hint-only record: nothing for admin to drop");
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);

        // admin first, then hint + hint release: the admin pin and charge stay.
        assert_eq!(tree.pin_with_ttl(&b, ttl), PinOutcome::Pinned);
        assert_eq!(
            tree.acquire_path_refs(&b, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.pinned_bytes_for_test(), 200);
        let r = tree.release_path_refs(&b, 3);
        assert_eq!((r.freed, r.shared_kept), (0, 1));
        assert_eq!(tree.hint_refs_for_test(&b), vec![(0, 0, true)]);
        assert_eq!(tree.pin_count_for_test(), 2);
        assert_eq!(tree.pinned_bytes_for_test(), 200);
        assert!(tree.unpin(&b));
        assert_eq!(tree.pinned_bytes_for_test(), 100);

        // Last hint release finally uncharges.
        tree.release_path_refs(&a, 3);
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_charge_counts_shared_prefix_once() {
        // Entries' kv_bytes cover the whole prefix (L / 2L / 3L).
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let l: Vec<TokenId> = vec![1, 2];
        let l2: Vec<TokenId> = vec![1, 2, 3, 4];
        let l3: Vec<TokenId> = vec![1, 2, 3, 4, 5, 6];
        tree.insert(&l, make_entry_tagged(2, 100, 10));
        tree.insert(&l2, make_entry_tagged(4, 200, 11));
        tree.insert(&l3, make_entry_tagged(6, 300, 12));
        assert_eq!(
            tree.acquire_path_refs(&l3, 3),
            PathRefOutcome::Applied { nodes: 3 }
        );
        assert_eq!(tree.pinned_bytes_for_test(), 300, "L each, prefix once");
        assert_eq!(tree.pin_count_for_test(), 3);
        // A second plan on the same path, and a third on a shorter one, add 0.
        assert_eq!(
            tree.acquire_path_refs(&l3, 3),
            PathRefOutcome::Applied { nodes: 3 }
        );
        assert_eq!(
            tree.acquire_path_refs(&l2, 3),
            PathRefOutcome::Applied { nodes: 2 }
        );
        assert_eq!(tree.pinned_bytes_for_test(), 300);
        assert_eq!(tree.pin_count_for_test(), 3);
        // p0 of both 3L plans: the 3L node uncharges, L / 2L stay for the third.
        tree.release_path_refs(&l3, 3);
        tree.release_path_refs(&l3, 3);
        assert_eq!(tree.pinned_bytes_for_test(), 200);
        tree.release_path_refs(&l2, 3);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        assert_eq!(tree.pin_count_for_test(), 0);

        // Over budget: the first refused node rolls back this call's pins.
        let small = RadixTree::new();
        small.set_pin_budget_bytes(250);
        small.insert(&l, make_entry_tagged(2, 100, 10));
        small.insert(&l2, make_entry_tagged(4, 200, 11));
        small.insert(&l3, make_entry_tagged(6, 300, 12));
        assert_eq!(
            small.acquire_path_refs(&l3, 3),
            PathRefOutcome::OverBudget {
                requested: 100,
                pinned: 200,
                budget: 250
            }
        );
        assert_eq!(small.pinned_bytes_for_test(), 0);
        assert_eq!(small.pin_count_for_test(), 0);
        assert_eq!(
            small.hint_refs_for_test(&l3),
            vec![(0, 0, false), (0, 0, false), (0, 0, false)]
        );

        // b01 shape (1 token = 1 byte unit): base 1550 blocks x 64, pct 30.
        // Leader: 16K shared prefix + tail ~17K at 4096-token entries; main
        // agent: one 4096 + 60 entry. Both apply, no degrade.
        let b01 = RadixTree::new();
        b01.set_pin_budget_bytes(1550 * 64 * 30 / 100);
        let leader: Vec<TokenId> = (0..17_000u32).collect();
        for n in [4096usize, 8192, 12288, 16384, 17_000] {
            b01.insert(&leader[..n], make_entry_tagged(n, n, 1));
        }
        let main_agent: Vec<TokenId> = (100_000..100_000 + 4156u32).collect();
        b01.insert(&main_agent, make_entry_tagged(4156, 4156, 2));
        assert_eq!(
            b01.acquire_path_refs(&main_agent, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(
            b01.acquire_path_refs(&leader, 3),
            PathRefOutcome::Applied { nodes: 5 }
        );
        assert_eq!(b01.pinned_bytes_for_test(), 17_000 + 4156);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_not_resident_not_pinnable_rolls_back() {
        let mut tree = RadixTree::new();
        tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThrough);
        tree.set_pin_budget_bytes(1 << 20);
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        tree.set_kv_spill_hook(Some(Box::new(|_blocks, _path, _mtp, _swa_only| Some(DiskId(42)))));
        tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
        let l: Vec<TokenId> = vec![1, 2];
        let l2: Vec<TokenId> = vec![1, 2, 3, 4];
        let l3: Vec<TokenId> = vec![1, 2, 3, 4, 5, 6];
        tree.insert(&l, make_entry_tagged(2, 100, 10));
        tree.insert(&l2, make_entry_tagged(4, 200, 11));
        tree.insert(&l3, make_entry_tagged(6, 300, 12));
        // Demote the middle node to disk: its entry exists but is not pinnable.
        assert_eq!(tree.demote_path_kv_to_disk(&l2), DemoteOutcome::Demoted);
        // Path-end case.
        assert_eq!(tree.acquire_path_refs(&l2, 3), PathRefOutcome::NotPinnable);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        assert_eq!(tree.pin_count_for_test(), 0);
        // Mid-path case: the walk rolls back what it took before the bad node.
        assert_eq!(tree.acquire_path_refs(&l3, 3), PathRefOutcome::NotPinnable);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(
            tree.hint_refs_for_test(&l3),
            vec![(0, 0, false), (0, 0, false), (0, 0, false)]
        );
        for p in [&l, &l2, &l3] {
            assert_eq!(tree.session_ref_for_test(p).map(|(_, s)| s), Some(0));
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn p3_pin_survives_overwrite() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        assert_eq!(
            tree.acquire_path_refs(&a, 3),
            PathRefOutcome::Applied { nodes: 1 }
        );
        assert_eq!(tree.pinned_bytes_for_test(), 100);

        tree.insert(&a, make_entry_tagged(4, 100, 11));
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(
            tree.pin_state_for_test(&a),
            Some(PrefixMeta::PIN_GPU_RESIDENT)
        );
        assert_eq!(tree.pin_count_for_test(), 1);
        assert_eq!(tree.pinned_bytes_for_test(), 100, "charged once");
        // Still never a candidate after the overwrite.
        assert!(!tree.evict_one_lru(ResourceKind::AnyEvictable));

        tree.release_path_refs(&a, 3);
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }

    fn hook_overwrite_release_at_4(tree: &RadixTree, plen: usize) {
        if plen == 4 {
            tree.insert(&[1, 2, 3, 4], make_entry_tagged(4, 100, 11));
        }
    }

    fn hook_reacquire_p3_at_4(tree: &RadixTree, plen: usize) {
        if plen == 4 {
            assert_eq!(
                tree.acquire_path_refs_held(&[1, 2, 3, 4], 3).0,
                PathRefOutcome::Applied { nodes: 1 }
            );
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_release_survives_rewrite_p3() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        tree.insert(&[1, 2, 3, 4, 5], make_entry_tagged(5, 100, 12));
        let (out, hold) = tree.acquire_path_refs_held(&a, 3);
        assert_eq!(out, PathRefOutcome::Applied { nodes: 1 });
        assert_eq!(tree.pinned_bytes_for_test(), 100);
        // An insert-overwrite lands right after the guarded decrements.
        RELEASE_STEP_HOOK.with(|c| c.set(Some(hook_overwrite_release_at_4)));
        let r = tree.release_path_refs_held(&a, 3, &hold);
        RELEASE_STEP_HOOK.with(|c| c.set(None));
        assert_eq!(r.nodes, 1);
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 0, false)]);
        assert_eq!(
            tree.session_ref_for_test(&a),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
        assert_eq!(tree.pin_state_for_test(&a), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_release_survives_rewrite_p2() {
        let tree = RadixTree::new();
        let _gdn = hook_gdn(&tree);
        tree.insert(&[1], make_entry_gdn(1, Some(10), &[(1, 100)]));
        tree.insert(&[1, 2], make_entry_gdn(2, Some(11), &[(2, 200)]));
        tree.insert(&[1, 3], make_entry_gdn(2, Some(12), &[(2, 300)]));
        let (out, hold) = tree.acquire_path_refs_held(&[1, 2], 2);
        assert_eq!(out, PathRefOutcome::Applied { nodes: 2 });
        RELEASE_STEP_HOOK.with(|c| c.set(Some(hook_strip_at_1)));
        let r = tree.release_path_refs_held(&[1, 2], 2, &hold);
        RELEASE_STEP_HOOK.with(|c| c.set(None));
        assert_eq!(r.nodes, 2);
        assert_eq!(
            tree.session_ref_for_test(&[1]),
            Some((PrefixMeta::PRIO_NORMAL, 0))
        );
        assert_eq!(tree.hint_refs_for_test(&[1]), vec![(0, 0, false)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn hold_release_keeps_pin_reacquired_p3() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(1 << 20);
        let a: Vec<TokenId> = vec![1, 2, 3, 4];
        tree.insert(&a, make_entry_tagged(4, 100, 10));
        tree.insert(&[1, 2, 3, 4, 5], make_entry_tagged(5, 100, 12));
        let (out, hold) = tree.acquire_path_refs_held(&a, 3);
        assert_eq!(out, PathRefOutcome::Applied { nodes: 1 });
        // A concurrent acquire re-takes p3 0 -> 1 between the release's
        // guarded decrement and its pin release.
        RELEASE_STEP_HOOK.with(|c| c.set(Some(hook_reacquire_p3_at_4)));
        let r = tree.release_path_refs_held(&a, 3, &hold);
        RELEASE_STEP_HOOK.with(|c| c.set(None));
        assert_eq!(r.nodes, 1);
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 1, true)]);
        assert_eq!(
            tree.pin_state_for_test(&a),
            Some(PrefixMeta::PIN_GPU_RESIDENT)
        );
        assert_eq!(tree.pin_count_for_test(), 1);
        assert_eq!(tree.pinned_bytes_for_test(), 100);

        tree.release_path_refs_held(&a, 3, &hold);
        assert_eq!(tree.hint_refs_for_test(&a), vec![(0, 0, false)]);
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
    }
}

/// Prompt-offset hint GDN pin registry tests (plan §K4, WP4a). A direct child
/// of `radix` (U1 path `radix::gdn_pin_tests::..`).
#[cfg(test)]
mod gdn_pin_tests {
    use super::tests::{hook_blocks, hook_gdn, make_entry_gdn};
    use super::*;

    /// Insert `[tokens]` with one GDN snapshot per `(pos, slot)`.
    fn put(tree: &RadixTree, tokens: &[TokenId], block: BlockId, snaps: &[(usize, u32)]) {
        tree.insert(tokens, make_entry_gdn(tokens.len(), Some(block), snaps));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_registry_cap_and_refresh() {
        let tree = RadixTree::new();
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        put(&tree, &[5, 6], 30, &[(2, 300)]);
        // Cap 0 = disabled; count 0 fast path answers false.
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Disabled);
        assert!(!tree.is_gdn_pinned(&[1, 2], 2));
        assert_eq!(tree.gdn_pin_count(), 0);

        tree.set_gdn_pin_cap(2);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 2), GdnPinOutcome::Refreshed);
        assert_eq!(tree.pin_gdn_position(&[3, 4], 1), GdnPinOutcome::Pinned);
        assert!(tree.is_gdn_pinned(&[1, 2], 2));
        assert!(tree.is_gdn_pinned(&[1, 2, 9], 2));
        assert!(!tree.is_gdn_pinned(&[1, 2], 1));
        assert!(!tree.is_gdn_pinned(&[1, 7], 2));
        assert_eq!(tree.gdn_pinned_positions(&[1, 2, 5]), vec![2]);
        assert_eq!(tree.gdn_pin_count(), 2);
        // Both live: a third prefix is refused, never displacing a live pin.
        assert_eq!(tree.pin_gdn_position(&[5, 6], 1), GdnPinOutcome::CapFull);
        assert!(tree.is_gdn_pinned(&[1, 2], 2));
        assert!(!tree.is_gdn_pinned(&[5, 6], 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_cap_full_sweeps_stale_then_refuses() {
        let tree = RadixTree::new();
        tree.set_gdn_pin_cap(1);
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        put(&tree, &[5, 6], 30, &[(2, 300)]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
        // Overwrite drops (2, slot): the pin is stale.
        put(&tree, &[1, 2], 11, &[]);
        // Cap full, but the stale pin is swept and the new one registers.
        assert_eq!(tree.pin_gdn_position(&[3, 4], 1), GdnPinOutcome::Pinned);
        assert!(!tree.is_gdn_pinned(&[1, 2], 2));
        assert!(tree.is_gdn_pinned(&[3, 4], 2));
        // Now the one pin is live: refused.
        assert_eq!(tree.pin_gdn_position(&[5, 6], 1), GdnPinOutcome::CapFull);
        assert!(tree.is_gdn_pinned(&[3, 4], 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn gdn_chain_eviction_skips_pinned_position() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        tree.set_gdn_pin_cap(4);
        // Chain order (head = coldest): pinned node first.
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);

        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(released.lock().unwrap().contains(&200));
        // Only the pinned node is left: it is skipped, nothing is evicted.
        assert!(!tree.evict_one_lru(ResourceKind::GdnSlots));
        assert!(!released.lock().unwrap().contains(&100));
        assert_eq!(tree.resident_gdn_slot_at(&[1, 2], 2), Some(GdnSlotId(100)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn strip_keeps_pinned_pairs() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        tree.set_gdn_pin_cap(4);
        // Internal node [1,2] (snapshots at 1 and 2) with a leaf child.
        put(&tree, &[1, 2], 10, &[(1, 100), (2, 101)]);
        put(&tree, &[1, 2, 3, 4], 20, &[(4, 300)]);
        assert_eq!(tree.pin_gdn_position(&[1], 1), GdnPinOutcome::Pinned);
        let gdn_before = tree.gdn_bytes.load(Ordering::Relaxed);

        assert_eq!(tree.strip_gdn_from_node(&[1, 2]), 1);
        let got = released.lock().unwrap().clone();
        assert!(got.contains(&101), "unpinned slot released: {got:?}");
        assert!(!got.contains(&100), "pinned slot kept: {got:?}");
        assert_eq!(tree.resident_gdn_slot_at(&[1, 2], 1), Some(GdnSlotId(100)));
        assert_eq!(tree.resident_gdn_slot_at(&[1, 2], 2), None);
        // KV stays; one of the two slots' bytes was freed.
        let entry = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        assert!(!entry.block_refs.is_empty());
        assert_eq!(entry.meta.gdn_bytes, 90);
        assert_eq!(tree.gdn_bytes.load(Ordering::Relaxed), gdn_before - 90);
        // Every slot pinned: a second strip releases nothing.
        assert_eq!(tree.strip_gdn_from_node(&[1, 2]), 0);
        assert_eq!(released.lock().unwrap().len(), got.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn leaf_with_pin_stripped_not_removed() {
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        tree.set_gdn_pin_cap(4);
        put(&tree, &[1, 2], 10, &[(1, 100), (2, 101)]);
        assert_eq!(tree.pin_gdn_position(&[1], 1), GdnPinOutcome::Pinned);

        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        let got = released.lock().unwrap().clone();
        assert!(got.contains(&101) && !got.contains(&100), "released {got:?}");
        // The leaf survives with its KV and the pinned snapshot.
        let entry = tree.find_exact_entry_no_touch(&[1, 2]).expect("leaf kept");
        assert!(!entry.block_refs.is_empty());
        assert_eq!(tree.resident_gdn_slot_at(&[1, 2], 1), Some(GdnSlotId(100)));
        // Still on the chain, but now all-pinned: skipped.
        assert!(!tree.evict_one_lru(ResourceKind::GdnSlots));
        assert_eq!(released.lock().unwrap().len(), got.len());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn spill_never_offered_pinned() {
        let mut tree = RadixTree::new();
        tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
        let offered: std::sync::Arc<std::sync::Mutex<Vec<usize>>> = Default::default();
        let sink = offered.clone();
        tree.set_gdn_spill_hook(Some(Box::new(move |_slots, _path, positions| {
            sink.lock().unwrap().extend_from_slice(positions);
            Vec::new() // decline: the hook only records what it is offered
        })));
        let _released = hook_gdn(&tree);
        tree.set_gdn_pin_cap(4);
        put(&tree, &[1, 2], 10, &[(1, 100), (2, 101)]);
        assert_eq!(tree.pin_gdn_position(&[1], 1), GdnPinOutcome::Pinned);

        assert!(tree.evict_one_lru(ResourceKind::GdnSlots));
        let got = offered.lock().unwrap().clone();
        assert_eq!(got, vec![2], "only the unpinned position is offered");

        // The forced single-slot spill refuses a pinned position as well.
        assert!(tree.spill_gdn_slot(GdnSlotId(100), &[1, 2], 1).is_none());
        assert_eq!(offered.lock().unwrap().clone(), vec![2]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_less_pinned_leaf_not_retained() {
        let tokens: Vec<TokenId> = (1..=64).collect();
        let p = &tokens[..32];
        let counted = |tree: &RadixTree| {
            let calls: std::sync::Arc<std::sync::Mutex<Vec<u32>>> = Default::default();
            let sink = calls.clone();
            tree.set_gdn_release_hook(Some(Box::new(move |ids| {
                sink.lock().unwrap().extend(ids.iter().map(|i| i.0));
            })));
            calls
        };

        // Leg 1: host-resident leaf, no device blocks. Nothing may remain
        // at tokens[..P]; the pinned slot is released exactly once.
        let tree = RadixTree::new();
        let calls = counted(&tree);
        let _blocks = hook_blocks(&tree);
        tree.set_gdn_pin_cap(4);
        let mut e = make_entry_gdn(64, None, &[(32, 100)]);
        e.meta.tier = Tier::HostResident;
        e.kv_host_id = Some(HostBlobId(1));
        tree.insert(&tokens, e);
        assert_eq!(tree.pin_gdn_position(p, 2), GdnPinOutcome::Pinned);
        assert!(tree.remove_leaf(&tokens) > 0);
        assert!(tree.find_exact_entry_no_touch(p).is_none(), "KV-less retain");
        assert_eq!(calls.lock().unwrap().clone(), vec![100], "slot released once");
        assert_eq!(tree.gdn_pin_count(), 0);

        // Leg 2: a sibling entry at tokens[..P] already holds a resident
        // (P, slot): the pin stays live.
        let tree = RadixTree::new();
        let calls = counted(&tree);
        let _blocks = hook_blocks(&tree);
        tree.set_gdn_pin_cap(4);
        let mut e = make_entry_gdn(64, None, &[(32, 100)]);
        e.meta.tier = Tier::HostResident;
        e.kv_host_id = Some(HostBlobId(1));
        tree.insert(&tokens, e);
        tree.insert(p, make_entry_gdn(32, Some(500), &[(32, 7)]));
        assert_eq!(tree.pin_gdn_position(p, 2), GdnPinOutcome::Pinned);
        assert!(tree.remove_leaf(&tokens) > 0);
        assert_eq!(calls.lock().unwrap().clone(), vec![100]);
        let s = tree.find_exact_entry_no_touch(p).expect("sibling kept");
        assert_eq!(s.gdn_slot_ids, vec![(32, GdnSlotId(7))]);
        assert_eq!(tree.gdn_pin_count(), 1);
        assert!(tree.is_gdn_pinned(p, 32));

        // Leg 3: Resident entry whose device blocks cover 16 of 32 tokens.
        let tree = RadixTree::new();
        let calls = counted(&tree);
        let blocks = hook_blocks(&tree);
        tree.set_gdn_pin_cap(4);
        let mut e = make_entry_gdn(64, Some(1), &[(32, 100)]);
        e.page_size = 16;
        tree.insert(&tokens, e);
        assert_eq!(tree.pin_gdn_position(p, 2), GdnPinOutcome::Pinned);
        assert!(tree.remove_leaf(&tokens) > 0);
        assert!(tree.find_exact_entry_no_touch(p).is_none(), "partial KV retain");
        assert_eq!(calls.lock().unwrap().clone(), vec![100]);
        assert!(blocks.lock().unwrap().contains(&1), "block released");
        assert_eq!(tree.gdn_pin_count(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_stale_swept_when_last_holder_removed() {
        // plan §K4 (2): a leaf that IS the live pinned prefix (P == N) is never
        // removed; the pin stays live and keeps its cap seat.
        {
            let tree = RadixTree::new();
            let released = hook_gdn(&tree);
            tree.set_gdn_pin_cap(1);
            put(&tree, &[1, 2], 10, &[(2, 100)]);
            put(&tree, &[3, 4], 20, &[(2, 200)]);
            assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
            assert_eq!(tree.remove_leaf(&[1, 2]), 0);
            assert!(!released.lock().unwrap().contains(&100));
            assert!(tree.is_gdn_pinned(&[1, 2], 2));
            assert_eq!(tree.pin_gdn_position(&[3, 4], 1), GdnPinOutcome::CapFull);
        }
        // The last holder of (2, slot) is a leaf past P ([1,2,3,4]); the [1,2]
        // node already has an entry without a snapshot at 2, so the retain
        // re-insert returns Err (plan §K4 (2) "exists"): the carved slot is
        // released and the pin is no longer live, freeing its cap seat.
        let tree = RadixTree::new();
        let released = hook_gdn(&tree);
        tree.set_gdn_pin_cap(1);
        put(&tree, &[1, 2], 10, &[]);
        put(&tree, &[1, 2, 3, 4], 11, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
        assert!(tree.is_gdn_pinned(&[1, 2], 2));
        assert!(tree.remove_leaf(&[1, 2, 3, 4]) > 0);
        assert!(released.lock().unwrap().contains(&100));
        assert_eq!(tree.resident_gdn_slot_at(&[1, 2], 2), None);
        // The pin is gone: the next prefix registers under cap 1.
        assert_eq!(tree.pin_gdn_position(&[3, 4], 1), GdnPinOutcome::Pinned);
        assert!(!tree.is_gdn_pinned(&[1, 2], 2));
        assert!(tree.is_gdn_pinned(&[3, 4], 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_survives_same_path_overwrite() {
        let tree = RadixTree::new();
        tree.set_gdn_pin_cap(2);
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
        // An overwrite that keeps (2, slot): the pin stays live.
        put(&tree, &[1, 2], 11, &[(2, 100)]);
        assert_eq!(tree.gdn_pin_count(), 1);
        assert!(tree.is_gdn_pinned(&[1, 2], 2));
        // An overwrite that drops it: stale, never live on a released slot.
        put(&tree, &[1, 2], 12, &[]);
        assert_eq!(tree.gdn_pin_count(), 0);
        assert!(!tree.is_gdn_pinned(&[1, 2], 2));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_count_live_only() {
        let tree = RadixTree::new();
        tree.set_gdn_pin_cap(4);
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
        assert_eq!(tree.pin_gdn_position(&[3, 4], 1), GdnPinOutcome::Pinned);
        assert_eq!(tree.gdn_pin_count(), 2);
        // [3,4] loses its snapshot: the count drops it.
        put(&tree, &[3, 4], 21, &[]);
        assert_eq!(tree.gdn_pin_count(), 1);
        // Dropped, not merely uncounted: it no longer protects anything.
        assert!(!tree.is_gdn_pinned(&[3, 4], 2));
        assert_eq!(tree.gdn_pin_count(), 1);
        // A pin on a prefix that has no entry at all is stale too.
        assert_eq!(tree.pin_gdn_position(&[9, 9], 1), GdnPinOutcome::Pinned);
        assert_eq!(tree.gdn_pin_count(), 1);
    }

    // ---- WP4b: KV-pressure veto, ownership-transfer retain, session demotes ----

    use crate::cache::KVCacheCoordinator;
    use crate::memory::{BlockPool, MemoryError};
    use crate::LayerType;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc as StdArc, Mutex as StdMutex};

    /// Entry over `ids` (one FA layer) with GDN snapshots `snaps`.
    fn kv_entry(
        ids: &[BlockId],
        page: u32,
        tokens: usize,
        snaps: &[(usize, u32)],
        mtp: bool,
    ) -> PrefixEntry {
        PrefixEntry {
            token_len: tokens,
            meta: PrefixMeta {
                kv_bytes: ids.len() * 100,
                gdn_bytes: snaps.len() * 90,
                ..Default::default()
            },
            block_refs: vec![ids.to_vec()],
            gdn_slot_ids: snaps.iter().map(|(p, s)| (*p, GdnSlotId(*s))).collect(),
            page_size: page,
            mtp_filled: mtp,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    struct Kv {
        coord: KVCacheCoordinator,
        tree: StdArc<RadixTree>,
        tokens: Vec<TokenId>,
        ids: Vec<BlockId>,
        live: Vec<BlockId>,
    }

    /// Pool of 6 blocks, all used: leaf E (64 tokens, page 16 -> 4 blocks)
    /// with snapshots (32, slot 100) [pinned] and (64, slot 101), plus 2 live
    /// blocks. `mtp` gives every E block a second pool ref.
    fn kv_setup(mtp: bool) -> Kv {
        let pool = BlockPool::with_blocks(6, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let ids = coord.alloc_n_with_evict(4, None).unwrap();
        let live = coord.alloc_n_with_evict(2, None).unwrap();
        if mtp {
            for id in &ids {
                coord.pool().inc_ref(*id).unwrap();
            }
        }
        let tree = StdArc::new(RadixTree::new());
        let tokens: Vec<TokenId> = (1..=64).collect();
        tree.insert(&tokens, kv_entry(&ids, 16, 64, &[(32, 100), (64, 101)], mtp));
        tree.set_gdn_pin_cap(4);
        assert_eq!(tree.pin_gdn_position(&tokens[..32], 2), GdnPinOutcome::Pinned);
        Kv { coord, tree, tokens, ids, live }
    }

    /// Run `f` on a thread joined with a 10 s deadline (no deadlock).
    fn with_deadline<R, F>(
        coord: KVCacheCoordinator,
        tree: StdArc<RadixTree>,
        f: F,
    ) -> (KVCacheCoordinator, R)
    where
        R: Send + 'static,
        F: FnOnce(&mut KVCacheCoordinator, &RadixTree) -> R + Send + 'static,
    {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut coord = coord;
            let r = f(&mut coord, &tree);
            let _ = tx.send((coord, r));
        });
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(v) => v,
            Err(e) => std::panic::panic_any(format!("eviction call did not return within 10 s (deadlock): {e}")),
        }
    }

    /// The retained-prefix state after E was evicted under KV pressure.
    fn assert_retained(kv: &Kv, ref_each: u32) {
        let p = &kv.tokens[..32];
        let e = kv
            .tree
            .find_exact_entry_no_touch(p)
            .expect("retained entry at tokens[..P]");
        assert_eq!(e.gdn_slot_ids, vec![(32, GdnSlotId(100))]);
        assert_eq!(e.block_refs, vec![kv.ids[..2].to_vec()]);
        assert_eq!(e.mtp_filled, ref_each == 2);
        for id in &kv.ids[..2] {
            assert_eq!(kv.coord.pool().ref_count(*id).unwrap(), ref_each);
        }
        let node = kv.tree.find_node_at_path_no_touch(p).unwrap();
        assert!(
            node.read().unwrap().children.is_empty(),
            "[..P] node is a leaf with no entry-less child"
        );
        assert!(kv.tree.find_exact_entry_no_touch(&kv.tokens).is_none());
        assert!(kv.tree.is_gdn_pinned(&kv.tokens, 32));
        assert_eq!(kv.tree.gdn_pin_count(), 1);
        assert_eq!(kv.tree.debug_block_ownership().0, 2);
        assert_eq!(kv.tree.total_bytes.load(Ordering::Relaxed), e.byte_size());
        assert_eq!(kv.tree.kv_bytes.load(Ordering::Relaxed), e.meta.kv_bytes);
        assert_eq!(kv.tree.gdn_bytes.load(Ordering::Relaxed), e.meta.gdn_bytes);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_retain_on_inline_path() {
        for mtp in [false, true] {
            let ref_each = if mtp { 2 } else { 1 };

            // (a)/(b) alloc_n_with_evict with the coordinator held.
            let kv = kv_setup(mtp);
            let gdn = hook_gdn(&kv.tree);
            let Kv { coord, tree, tokens, ids, live } = kv;
            let (coord, got) = with_deadline(coord, tree.clone(), |c, t| {
                c.alloc_n_with_evict(1, Some(t))
            });
            let got = got.expect("alloc after retain-evict");
            let kv = Kv { coord, tree, tokens, ids, live };
            assert_eq!(kv.coord.pool().free_count(), 1, "freed 2 past P, took 1");
            assert_eq!(
                kv.coord.pool().allocated_count(),
                2 + kv.live.len() + got.len()
            );
            let g = gdn.lock().unwrap().clone();
            assert!(g.contains(&101) && !g.contains(&100), "gdn released: {g:?}");
            assert_retained(&kv, ref_each);

            // (c) tokens[..P] already present: the retained refs go back.
            let kv = kv_setup(mtp);
            kv.tree
                .insert(&kv.tokens[..32], make_entry_gdn(32, Some(500), &[(32, 7)]));
            let calls: StdArc<StdMutex<Vec<u32>>> = Default::default();
            let sink = calls.clone();
            kv.tree.set_gdn_release_hook(Some(Box::new(move |ids| {
                sink.lock().unwrap().extend(ids.iter().map(|i| i.0));
            })));
            let Kv { coord, tree, tokens, ids, live } = kv;
            let (coord, got) = with_deadline(coord, tree.clone(), |c, t| {
                c.alloc_n_with_evict(1, Some(t))
            });
            got.expect("alloc after retain-evict");
            let kv = Kv { coord, tree, tokens, ids, live };
            let mut c = calls.lock().unwrap().clone();
            c.sort_unstable();
            assert_eq!(c, vec![100, 101], "P slot released exactly once: {c:?}");
            assert_eq!(kv.coord.pool().free_count(), 3, "E's whole block set freed");
            let s = kv.tree.find_exact_entry_no_touch(&kv.tokens[..32]).unwrap();
            assert_eq!(s.block_refs, vec![vec![500]]);
            assert_eq!(s.gdn_slot_ids, vec![(32, GdnSlotId(7))]);
            assert_eq!(kv.tree.gdn_pin_count(), 1, "existing entry holds (P, slot)");

            // (d) enforce_kv_reserve.
            let mut kv = kv_setup(mtp);
            kv.coord.pool_mut().set_reserved_live(2);
            let Kv { coord, tree, tokens, ids, live } = kv;
            let (coord, ()) = with_deadline(coord, tree.clone(), |c, t| {
                c.enforce_kv_reserve(Some(t))
            });
            let kv = Kv { coord, tree, tokens, ids, live };
            assert_eq!(kv.coord.pool().free_count(), 2);
            assert_retained(&kv, ref_each);
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn kv_retain_offload_hooks_not_offered_and_hook_path() {
        // (e) offload demote hooks installed: E is never offered to them.
        let kv = kv_setup(false);
        let offered = StdArc::new(AtomicUsize::new(0));
        let (o1, o2) = (offered.clone(), offered.clone());
        kv.tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
            o1.fetch_add(1, Ordering::Relaxed);
            Some(DiskId(42))
        })));
        kv.tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
            o2.fetch_add(1, Ordering::Relaxed);
            Some(HostBlobId(7))
        })));
        kv.tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
        let _gdn = hook_gdn(&kv.tree);
        let Kv { coord, tree, tokens, ids, live } = kv;
        let (coord, got) = with_deadline(coord, tree.clone(), |c, t| {
            c.alloc_n_with_evict(1, Some(t))
        });
        got.expect("alloc after retain-evict");
        let kv = Kv { coord, tree, tokens, ids, live };
        assert_eq!(offered.load(Ordering::Relaxed), 0, "hooks were offered E");
        assert_eq!(kv.coord.pool().free_count(), 1);
        assert_retained(&kv, 1);

        // (f) hook path: only ids past P reach the block release hook.
        let kv = kv_setup(false);
        let blocks = hook_blocks(&kv.tree);
        let gdn = hook_gdn(&kv.tree);
        assert!(kv.tree.evict_one_lru(ResourceKind::FaBlocks));
        let b = blocks.lock().unwrap().clone();
        let want: std::collections::HashSet<BlockId> = kv.ids[2..].iter().copied().collect();
        assert_eq!(b, want, "only the blocks past P are released");
        let g = gdn.lock().unwrap().clone();
        assert!(g.contains(&101) && !g.contains(&100), "gdn released: {g:?}");
        let e = kv.tree.find_exact_entry_no_touch(&kv.tokens[..32]).unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(32, GdnSlotId(100))]);
        assert_eq!(e.block_refs, vec![kv.ids[..2].to_vec()]);
        assert!(kv.tree.is_gdn_pinned(&kv.tokens, 32));
        assert_eq!(kv.tree.gdn_pin_count(), 1);
        // The retained leaf is now the pinned prefix itself: never a victim.
        assert!(!kv.tree.evict_one_lru(ResourceKind::FaBlocks));
        assert!(kv.tree.find_exact_entry_no_touch(&kv.tokens[..32]).is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pinned_candidate_vetoed() {
        fn build(pin: bool) -> RadixTree {
            let tree = RadixTree::new();
            tree.set_gdn_pin_cap(4);
            put(&tree, &[8, 8], 12, &[(2, 22)]);
            put(&tree, &[1, 2], 10, &[(2, 20)]);
            put(&tree, &[1, 2, 3, 4], 11, &[(4, 21)]);
            put(&tree, &[9, 9], 13, &[(2, 23)]);
            if pin {
                // Spill hook installed: internal nodes expose their KV as a
                // candidate, so the internal veto is exercised.
                tree.set_kv_spill_hook(Some(Box::new(|_b, _p, _m, _s| Some(DiskId(42)))));
                // Internal node [1,2] holds a pinned pair; leaf [1,2,3,4] IS a
                // pinned prefix (P == N).
                assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);
                assert_eq!(tree.pin_gdn_position(&[1, 2, 3, 4], 1), GdnPinOutcome::Pinned);
            }
            tree
        }
        fn drain(tree: &RadixTree) -> Vec<Vec<TokenId>> {
            let mut order = Vec::new();
            while let Some((path, is_leaf)) = tree.pick_lru_path(ResourceKind::FaBlocks) {
                order.push(path.clone());
                if !is_leaf || tree.remove_leaf_inline(&path).is_none() {
                    break;
                }
            }
            order
        }
        let pinned = build(true);
        let plain = build(false);
        let got = drain(&pinned);
        // Only the unpinned leaves were picked; the vetoed leaf / internal node never.
        assert_eq!(got.len(), 2, "picked: {got:?}");
        assert!(!got.contains(&vec![1, 2, 3, 4]) && !got.contains(&vec![1, 2]));
        // Unpinned candidate order is identical to the unpinned tree's.
        let want: Vec<Vec<TokenId>> = drain(&plain)
            .into_iter()
            .filter(|p| *p == vec![8, 8] || *p == vec![9, 9])
            .collect();
        assert_eq!(got, want);
        // Only-vetoed -> None.
        assert!(pinned.pick_lru_path(ResourceKind::FaBlocks).is_none());
        assert!(pinned.find_exact_entry_no_touch(&[1, 2, 3, 4]).is_some());
        assert!(pinned.find_exact_entry_no_touch(&[1, 2]).is_some());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_kv_budget_refuses() {
        let tree = RadixTree::new();
        tree.set_gdn_pin_cap(4);
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        put(&tree, &[3, 4], 20, &[(2, 200)]);
        // Unset budget: everything fits.
        assert!(tree.gdn_pin_kv_fits(usize::MAX / 2));
        tree.set_gdn_pin_kv_budget(5);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 3), GdnPinOutcome::Pinned);
        assert!(tree.gdn_pin_kv_fits(2));
        assert!(!tree.gdn_pin_kv_fits(3));
        // Past the budget: refused, nothing else changes.
        assert_eq!(tree.pin_gdn_position(&[3, 4], 3), GdnPinOutcome::KvBudget);
        assert_eq!(tree.gdn_pin_count(), 1);
        assert_eq!(tree.gdn_pin_kv_blocks(), 3);
        assert!(!tree.is_gdn_pinned(&[3, 4], 2));
        // A refresh past the budget is refused too and keeps the old size.
        assert_eq!(tree.pin_gdn_position(&[1, 2], 6), GdnPinOutcome::KvBudget);
        assert_eq!(tree.gdn_pin_kv_blocks(), 3);
        assert_eq!(tree.pin_gdn_position(&[3, 4], 2), GdnPinOutcome::Pinned);
        assert_eq!(tree.gdn_pin_kv_blocks(), 5);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn insert_if_absent_never_overwrites() {
        let tree = RadixTree::new();
        let gdn = hook_gdn(&tree);
        let blocks = hook_blocks(&tree);
        put(&tree, &[1, 2], 10, &[(2, 100)]);
        let total = tree.total_bytes.load(Ordering::Relaxed);
        let r = tree.insert_if_absent(&[1, 2], make_entry_gdn(2, Some(20), &[(2, 200)]));
        let back = r.expect_err("entry present: Err");
        assert_eq!(back.block_refs, vec![vec![20]]);
        assert_eq!(back.gdn_slot_ids, vec![(2, GdnSlotId(200))]);
        let kept = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        assert_eq!(kept.block_refs, vec![vec![10]]);
        assert_eq!(kept.gdn_slot_ids, vec![(2, GdnSlotId(100))]);
        assert_eq!(tree.total_bytes.load(Ordering::Relaxed), total);
        assert!(gdn.lock().unwrap().is_empty() && blocks.lock().unwrap().is_empty());

        // New leaf / a split tombstone: installed.
        put(&tree, &[1, 2, 3, 4], 11, &[(4, 101)]);
        assert!(tree
            .insert_if_absent(&[5, 6], make_entry_gdn(2, Some(30), &[]))
            .is_ok());
        assert!(tree
            .insert_if_absent(&[1, 2, 3], make_entry_gdn(3, Some(31), &[]))
            .is_ok());
        assert_eq!(
            tree.find_exact_entry_no_touch(&[1, 2, 3]).unwrap().block_refs,
            vec![vec![31]]
        );
        // The empty path never installs.
        assert!(tree
            .insert_if_absent(&[], make_entry_gdn(0, None, &[]))
            .is_err());
        assert!(gdn.lock().unwrap().is_empty() && blocks.lock().unwrap().is_empty());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attach_gdn_snapshot_rows() {
        // Entry without a snapshot at P: Attached, slot appended sorted, lru linked.
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], make_entry_gdn(4, Some(10), &[]));
        tree.insert(&[1, 2, 3, 4, 5, 6], make_entry_gdn(6, Some(11), &[(6, 100)]));
        let before = (
            tree.total_bytes.load(Ordering::Relaxed),
            tree.kv_bytes.load(Ordering::Relaxed),
            tree.gdn_bytes.load(Ordering::Relaxed),
        );
        let dump = tree.gdn_node_dump();
        assert!(!dump.iter().any(|d| d.0 == 4), "no lru link before attach");
        assert_eq!(tree.attach_gdn_snapshot(&[1, 2, 3, 4], 4, GdnSlotId(200)), GdnAttach::Attached);
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(4, GdnSlotId(200))]);
        assert_eq!(e.block_refs, vec![vec![10]]);
        assert_eq!(e.meta.tier, Tier::Resident);
        assert_eq!(
            (
                tree.total_bytes.load(Ordering::Relaxed),
                tree.kv_bytes.load(Ordering::Relaxed),
                tree.gdn_bytes.load(Ordering::Relaxed),
            ),
            before
        );
        assert!(tree.gdn_node_dump().iter().any(|d| d.0 == 4 && d.4), "lru linked when list was empty");
        assert_eq!(tree.verify_inv_sync().map(|_| ()), Ok(()));
        // (P, _) already there: Present, nothing changes.
        assert_eq!(tree.attach_gdn_snapshot(&[1, 2, 3, 4], 4, GdnSlotId(201)), GdnAttach::Present);
        assert_eq!(
            tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap().gdn_slot_ids,
            vec![(4, GdnSlotId(200))]
        );
        // Non-empty list below P: appended sorted.
        tree.insert(&[7, 8, 9, 10], make_entry_gdn(4, Some(12), &[(2, 300)]));
        assert_eq!(tree.attach_gdn_snapshot(&[7, 8, 9, 10], 4, GdnSlotId(301)), GdnAttach::Attached);
        assert_eq!(
            tree.find_exact_entry_no_touch(&[7, 8, 9, 10]).unwrap().gdn_slot_ids,
            vec![(2, GdnSlotId(300)), (4, GdnSlotId(301))]
        );
        assert_eq!(tree.verify_inv_sync().map(|_| ()), Ok(()));
        // No entry at the path (absent, mid-edge, or interior node without entry).
        assert_eq!(tree.attach_gdn_snapshot(&[9, 9], 2, GdnSlotId(1)), GdnAttach::NoEntry);
        assert_eq!(tree.attach_gdn_snapshot(&[7, 8, 9], 3, GdnSlotId(1)), GdnAttach::NoEntry);
        assert_eq!(tree.attach_gdn_snapshot(&[], 0, GdnSlotId(1)), GdnAttach::NoEntry);
        // Not Resident (host / disk): NoEntry, entry untouched.
        for (path, tier) in [([21, 22], Tier::HostResident), ([23, 24], Tier::OnDisk)] {
            let mut ent = make_entry_gdn(2, Some(13), &[]);
            ent.meta.tier = tier;
            tree.insert(&path, ent);
            assert_eq!(tree.attach_gdn_snapshot(&path, 2, GdnSlotId(5)), GdnAttach::NoEntry, "{tier:?}");
            assert!(tree.find_exact_entry_no_touch(&path).unwrap().gdn_slot_ids.is_empty());
        }
        // ref_count > 0 (set directly) -> NoEntry.
        let ent = make_entry_gdn(2, Some(14), &[]);
        ent.meta.ref_count.store(1, Ordering::Relaxed);
        tree.insert(&[31, 32], ent);
        assert_eq!(tree.attach_gdn_snapshot(&[31, 32], 2, GdnSlotId(6)), GdnAttach::NoEntry);
        // Held by a match (lock_ref / ref_count > 0) -> NoEntry; after unlock -> Attached.
        tree.insert(&[41, 42], make_entry_gdn(2, Some(15), &[]));
        let m = tree.match_prefix_and_lock(&[41, 42]);
        assert_eq!(tree.attach_gdn_snapshot(&[41, 42], 2, GdnSlotId(7)), GdnAttach::NoEntry);
        tree.unlock(&m);
        assert_eq!(tree.attach_gdn_snapshot(&[41, 42], 2, GdnSlotId(7)), GdnAttach::Attached);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn pin_registry_lock_order() {
        let kv = kv_setup(false);
        let Kv { coord, tree, tokens, ids: _, live: _ } = kv;
        let prefix: Vec<TokenId> = tokens[..32].to_vec();
        let (tx, rx) = std::sync::mpsc::channel::<&'static str>();

        let mut handles = Vec::new();
        {
            let (tree, tx) = (tree.clone(), tx.clone());
            handles.push(std::thread::spawn(move || {
                let mut coord = coord;
                for _ in 0..100 {
                    let r: Result<Vec<BlockId>, MemoryError> =
                        coord.alloc_n_with_evict(1, Some(&*tree));
                    drop(r);
                }
                assert!(tx.send("evict").is_ok(), "send failed: receiver dropped");
            }));
        }
        for name in ["pin", "probe"] {
            let (tree, tx, prefix, tokens) =
                (tree.clone(), tx.clone(), prefix.clone(), tokens.clone());
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    if name == "pin" {
                        let _ = tree.pin_gdn_position(&prefix, 2);
                    } else {
                        let _ = tree.gdn_pin_count();
                        let _ = tree.is_gdn_pinned(&tokens[..32], 32);
                    }
                }
                assert!(tx.send(name).is_ok(), "send failed: receiver dropped");
            }));
        }
        drop(tx);
        for _ in 0..3 {
            rx.recv_timeout(std::time::Duration::from_secs(10))
                .expect("a pin-registry thread did not finish within 10 s (deadlock)");
        }
        for h in handles {
            assert!(h.join().is_ok(), "joined thread panicked");
        }
        assert!(tree.is_gdn_pinned(&tokens[..32], 32));
        assert_eq!(tree.gdn_pin_count(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_refuses_live_gdn_pin() {
        let mut tree = RadixTree::new();
        tree.set_kv_spill_policy_for_test(SpillPolicy::WriteThrough);
        let spilled = StdArc::new(AtomicUsize::new(0));
        let (s1, s2) = (spilled.clone(), spilled.clone());
        tree.set_kv_host_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
            s1.fetch_add(1, Ordering::Relaxed);
            Some(HostBlobId(7))
        })));
        tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
            s2.fetch_add(1, Ordering::Relaxed);
            Some(DiskId(42))
        })));
        tree.set_disk_release_hook(Some(Box::new(|_ids| {})));
        let _blocks = hook_blocks(&tree);
        let _gdn = hook_gdn(&tree);
        tree.set_gdn_pin_cap(4);
        let pinned: Vec<TokenId> = vec![1, 2, 3, 4];
        put(&tree, &pinned, 10, &[(2, 100), (4, 101)]);
        // Unpinned siblings (no GDN dimension) still demote.
        put(&tree, &[5, 6], 20, &[]);
        put(&tree, &[7, 8], 30, &[]);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);

        let untouched = |tree: &RadixTree| {
            let e = tree.find_exact_entry_no_touch(&pinned).unwrap();
            assert_eq!(e.meta.tier, Tier::Resident);
            assert_eq!(e.block_refs, vec![vec![10]]);
            assert_eq!(tree.resident_gdn_slot_at(&pinned, 2), Some(GdnSlotId(100)));
        };

        // Host hook leg: the host cores decline, the disk fall-through says Pinned.
        assert_eq!(tree.demote_path_kv_to_host(&pinned, false), DemoteOutcome::Pinned);
        untouched(&tree);
        // Disk hook leg.
        assert_eq!(tree.demote_path_kv_to_disk(&pinned), DemoteOutcome::Pinned);
        untouched(&tree);
        assert_eq!(spilled.load(Ordering::Relaxed), 0, "no spill hook was called");

        // An unpinned sibling path demotes as today (host, then disk).
        assert_eq!(tree.demote_path_kv_to_host(&[5, 6], false), DemoteOutcome::Demoted);
        assert_eq!(
            tree.find_exact_entry_no_touch(&[5, 6]).unwrap().meta.tier,
            Tier::HostResident
        );
        assert_eq!(tree.demote_path_kv_to_disk(&[7, 8]), DemoteOutcome::Demoted);
        assert_eq!(
            tree.find_exact_entry_no_touch(&[7, 8]).unwrap().meta.tier,
            Tier::OnDisk
        );
    }
}

/// Prompt-offset hint save lock tests (plan §K6, WP7). A direct child of
/// `radix` (U1 path `radix::hint_save_tests::..`).
#[cfg(test)]
mod hint_save_tests {
    use super::tests::make_entry_gdn;
    use super::*;
    use crate::cache::KVCacheCoordinator;
    use crate::memory::BlockPool;
    use crate::LayerType;

    fn lead(tree: &Arc<RadixTree>, prefix: &[TokenId]) -> HintSaveGuard {
        match tree.begin_hint_save(prefix) {
            HintSaveDecision::Lead(g) => g,
            HintSaveDecision::Present => panic!("expected Lead, got Present"),
            HintSaveDecision::Follow => panic!("expected Lead, got Follow"),
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn present_skips_save() {
        let tree = Arc::new(RadixTree::new());
        tree.insert(&[1, 2], make_entry_gdn(2, Some(10), &[(2, 100)]));
        assert!(matches!(tree.begin_hint_save(&[1, 2]), HintSaveDecision::Present));
        assert!(!tree.hint_save_in_flight(&[1, 2]));
        // A longer entry holding a snapshot at exactly P also counts.
        tree.insert(&[5, 6, 7, 8], make_entry_gdn(4, Some(20), &[(2, 200), (4, 201)]));
        assert!(matches!(tree.begin_hint_save(&[5, 6]), HintSaveDecision::Present));
        // A snapshot at another position does not.
        let g = lead(&tree, &[5, 6, 7]);
        drop(g);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn lead_then_follow_same_key() {
        let tree = Arc::new(RadixTree::new());
        let g = lead(&tree, &[1, 2, 3]);
        assert!(tree.hint_save_in_flight(&[1, 2, 3]));
        assert!(matches!(tree.begin_hint_save(&[1, 2, 3]), HintSaveDecision::Follow));
        // Another key is independent.
        let g2 = lead(&tree, &[1, 2, 4]);
        assert!(tree.hint_save_in_flight(&[1, 2, 4]));
        g.publish_done();
        assert!(!tree.hint_save_in_flight(&[1, 2, 3]));
        assert!(tree.hint_save_in_flight(&[1, 2, 4]));
        drop(g2);
        assert!(!tree.hint_save_in_flight(&[1, 2, 4]));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn guard_drop_releases_and_follower_leads() {
        let tree = Arc::new(RadixTree::new());
        let g = lead(&tree, &[7, 8]);
        assert!(matches!(tree.begin_hint_save(&[7, 8]), HintSaveDecision::Follow));
        // Cancel / failure: the guard drops without a publish.
        drop(g);
        assert!(!tree.hint_save_in_flight(&[7, 8]));
        // The follower takes over as Lead.
        let g2 = lead(&tree, &[7, 8]);
        assert_eq!(g2.prefix(), &[7, 8]);
        // Publish lands, then the key is released: a later caller sees Present.
        tree.insert(&[7, 8], make_entry_gdn(2, Some(30), &[(2, 300)]));
        g2.publish_done();
        assert!(matches!(tree.begin_hint_save(&[7, 8]), HintSaveDecision::Present));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn attach_then_begin_hint_save_present() {
        let tree = Arc::new(RadixTree::new());
        let p: [TokenId; 4] = [1, 2, 3, 4];
        tree.insert(&p, make_entry_gdn(4, Some(10), &[]));
        let g = lead(&tree, &p);
        // The leader's finalize hit an existing entry without (P, _): insert_if_absent
        // refuses, the snapshot is attached instead.
        assert!(tree
            .insert_if_absent(&p, make_entry_gdn(4, Some(11), &[(4, 200)]))
            .is_err());
        assert_eq!(tree.attach_gdn_snapshot(&p, 4, GdnSlotId(200)), GdnAttach::Attached);
        g.publish_done();
        assert!(matches!(tree.begin_hint_save(&p), HintSaveDecision::Present));
        assert!(matches!(tree.begin_hint_save(&p), HintSaveDecision::Present));
        assert!(!tree.hint_save_in_flight(&p));
        // Positive control: entry without (P, _) and no attach -> Lead again after
        // the first guard drops, so the Present rows above come from the attach.
        let q: [TokenId; 4] = [5, 6, 7, 8];
        tree.insert(&q, make_entry_gdn(4, Some(20), &[]));
        drop(lead(&tree, &q));
        assert!(matches!(tree.begin_hint_save(&q), HintSaveDecision::Lead(_)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn three_threads_one_lead() {
        let tree = Arc::new(RadixTree::new());
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let tree = Arc::clone(&tree);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    tree.begin_hint_save(&[4, 5, 6, 7])
                })
            })
            .collect();
        // Guards stay alive until every thread has decided.
        let decisions: Vec<HintSaveDecision> =
            handles.into_iter().map(|h| match h.join() { Ok(v) => v, Err(_) => panic!("worker thread panicked") }).collect();
        let leads = decisions
            .iter()
            .filter(|d| matches!(d, HintSaveDecision::Lead(_)))
            .count();
        let follows = decisions
            .iter()
            .filter(|d| matches!(d, HintSaveDecision::Follow))
            .count();
        assert_eq!(leads, 1, "exactly one Lead");
        assert_eq!(follows, 2, "the other two Follow");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn begin_hint_save_lock_order() {
        // RT-04 / RT-47: eviction over a pinned leaf (coord guard -> node
        // locks -> registry) while two threads loop the save lock on the
        // same key. Every thread is bounded by an iteration count, and the
        // whole run is joined with a 10 s deadline.
        let pool = BlockPool::with_blocks(2, 4096, 16);
        let mut coord = KVCacheCoordinator::new(pool, vec![LayerType::FullAttention]);
        let ids = coord.alloc_n_with_evict(2, None).unwrap();
        let tree = Arc::new(RadixTree::new());
        tree.insert(&[1, 2], make_entry_gdn(2, Some(ids[0]), &[(2, 100)]));
        tree.set_gdn_pin_cap(4);
        assert_eq!(tree.pin_gdn_position(&[1, 2], 1), GdnPinOutcome::Pinned);

        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let mut handles = Vec::new();
        for _ in 0..2 {
            let tree = Arc::clone(&tree);
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..2000 {
                    if let HintSaveDecision::Lead(g) = tree.begin_hint_save(&[9, 9, 9]) {
                        let _ = tree.hint_save_in_flight(&[9, 9, 9]);
                        drop(g);
                    }
                    let _ = tree.hint_save_in_flight(&[9, 9, 9]);
                }
                let _ = tx.send(());
            }));
        }
        {
            let tree = Arc::clone(&tree);
            let tx = tx.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..200 {
                    let _ = coord.alloc_n_with_evict(1, Some(&tree));
                    let _ = tree.gdn_pin_count();
                }
                let _ = tx.send(());
            }));
        }
        drop(tx);
        for _ in 0..3 {
            rx.recv_timeout(std::time::Duration::from_secs(10))
                .expect("lock-order stress did not finish within 10 s (deadlock)");
        }
        for h in handles {
            assert!(h.join().is_ok(), "joined thread panicked");
        }
        assert!(!tree.hint_save_in_flight(&[9, 9, 9]));
    }
}

/// Coverage tests for the host-tier / GDN-restore / SWA-window paths of
/// `RadixTree` (task 11-22-qwen-path-ult-coverage, WP5). Test-only.
#[cfg(test)]
mod cov_tests {
    use super::*;
    use std::sync::Mutex;

    fn entry(
        token_len: usize,
        block_tag: Option<BlockId>,
        gdn_slots: &[(usize, u32)],
        gdn_host: &[(usize, u64)],
        gdn_host_bytes: usize,
        swa: &[(usize, u64)],
    ) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes: if block_tag.is_some() { 100 } else { 0 },
                gdn_host_bytes,
                ..Default::default()
            },
            block_refs: match block_tag {
                Some(t) => vec![vec![t]],
                None => Vec::new(),
            },
            gdn_slot_ids: gdn_slots.iter().map(|(p, s)| (*p, GdnSlotId(*s))).collect(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: gdn_host.iter().map(|(p, h)| (*p, HostBlobId(*h))).collect(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: swa.iter().map(|(p, w)| (*p, SwaWindowId(*w))).collect(),
            mtp_block_refs: Vec::new(),
        }
    }

    fn host_release_log(tree: &RadixTree) -> Arc<Mutex<Vec<HostBlobId>>> {
        let log: Arc<Mutex<Vec<HostBlobId>>> = Arc::new(Mutex::new(Vec::new()));
        let l = Arc::clone(&log);
        tree.set_host_release_hook(Some(Box::new(move |ids| {
            l.lock().unwrap().extend_from_slice(ids);
        })));
        log
    }

    fn tier_of(tree: &RadixTree, path: &[TokenId]) -> Tier {
        tree.find_exact_entry_no_touch(path).unwrap().meta.tier
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_internal_kv_to_host() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2], entry(2, Some(10), &[], &[], 0, &[]));
        tree.insert(&[1, 2, 3, 4], entry(4, Some(20), &[], &[], 0, &[]));
        tree.insert(&[5, 6], entry(2, Some(30), &[], &[], 0, &[]));
        tree.insert(&[5, 6, 7, 8], entry(4, Some(40), &[], &[], 0, &[]));
        tree.insert(&[7, 7], entry(2, None, &[], &[], 0, &[]));
        tree.insert(&[7, 7, 8, 8], entry(4, Some(50), &[], &[], 0, &[]));

        // No hook installed.
        assert!(tree.demote_internal_kv_to_host_core(&[1, 2], false).is_none());

        let spill_calls = Arc::new(Mutex::new(Vec::<Vec<BlockId>>::new()));
        let accept = Arc::new(Mutex::new(true));
        {
            let calls = Arc::clone(&spill_calls);
            let acc = Arc::clone(&accept);
            tree.set_kv_host_spill_hook(Some(Box::new(move |blocks, _path, _mtp, swa_only| {
                assert!(!swa_only, "internal demote asks for the FA-full blob");
                calls.lock().unwrap().push(blocks.to_vec());
                if *acc.lock().unwrap() { Some(HostBlobId(7)) } else { None }
            })));
        }

        // Unresolved path, edge overrun, leaf, no KV blocks: hook untouched.
        assert!(tree.demote_internal_kv_to_host_core(&[9, 9], false).is_none());
        assert!(tree.demote_internal_kv_to_host_core(&[1], false).is_none());
        assert!(tree.demote_internal_kv_to_host_core(&[1, 2, 3, 4], false).is_none());
        assert!(tree.demote_internal_kv_to_host_core(&[7, 7], false).is_none());
        assert!(spill_calls.lock().unwrap().is_empty());

        // Locked internal node (match locks the whole path).
        let m = tree.match_prefix_and_lock(&[5, 6, 7, 8]);
        assert!(tree.demote_internal_kv_to_host_core(&[5, 6], false).is_none());
        tree.unlock(&m);
        assert!(spill_calls.lock().unwrap().is_empty());

        // Store declines: None, entry untouched.
        *accept.lock().unwrap() = false;
        assert!(tree.demote_internal_kv_to_host_core(&[1, 2], false).is_none());
        assert_eq!(spill_calls.lock().unwrap().len(), 1);
        let e = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        assert_eq!(e.meta.tier, Tier::Resident);
        assert_eq!(e.block_refs, vec![vec![10]]);
        *accept.lock().unwrap() = true;

        // Success, inline (blocks returned to the caller).
        let out = tree
            .demote_internal_kv_to_host_core(&[1, 2], false)
            .expect("internal demote succeeds");
        assert_eq!(out.block_ids, vec![10]);
        assert!(out.gdn_slots.is_empty());
        let e = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        assert_eq!(e.meta.tier, Tier::HostResident);
        assert_eq!(e.kv_host_id, Some(HostBlobId(7)));
        assert!(e.block_refs.is_empty());
        assert_eq!(e.meta.kv_host_bytes, 100);
        assert_eq!(e.meta.kv_bytes, 0);
        // Children survive.
        let child = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(child.block_refs, vec![vec![20]]);
        // Already host-resident: ineligible now.
        assert!(tree.demote_internal_kv_to_host_core(&[1, 2], false).is_none());

        // Success with the block-release hook (non-inline).
        let released = Arc::new(Mutex::new(Vec::<BlockId>::new()));
        {
            let r = Arc::clone(&released);
            tree.set_block_release_hook(Some(Box::new(move |set, _mtp| {
                r.lock().unwrap().extend(set.iter().copied());
            })));
        }
        let out = tree
            .demote_internal_kv_to_host_core(&[5, 6], true)
            .expect("internal demote succeeds");
        assert!(out.block_ids.is_empty());
        assert_eq!(*released.lock().unwrap(), vec![30]);
        assert_eq!(tier_of(&tree, &[5, 6]), Tier::HostResident);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn restored_gdn_slots_recorded() {
        let tree = RadixTree::new();
        let released = host_release_log(&tree);
        // Missing path.
        assert!(!tree.record_restored_gdn_slot(&[1, 2, 3, 4], 4, GdnSlotId(1)));

        tree.insert(&[1, 2, 3, 4], entry(4, Some(10), &[(4, 100)], &[], 0, &[]));
        tree.insert(&[1, 2, 7, 8], entry(4, Some(20), &[], &[(2, 5)], 90, &[]));
        // Edge overrun: node edge is 2 tokens ([3,4]) but only 1 remains.
        assert!(!tree.record_restored_gdn_slot(&[1, 2, 3], 3, GdnSlotId(1)));
        // Split mid node [1,2] exists without an entry.
        assert!(tree.find_exact_entry_no_touch(&[1, 2]).is_none());
        assert!(!tree.record_restored_gdn_slot(&[1, 2], 2, GdnSlotId(1)));
        // Already resident at this position.
        assert!(!tree.record_restored_gdn_slot(&[1, 2, 3, 4], 4, GdnSlotId(200)));
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(4, GdnSlotId(100))]);

        // New position on the same entry, no host blob at that position.
        assert!(tree.record_restored_gdn_slot(&[1, 2, 3, 4], 2, GdnSlotId(300)));
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(4, GdnSlotId(100)), (2, GdnSlotId(300))]);
        assert!(released.lock().unwrap().is_empty());

        // Host-sourced restore: the position leaves gdn_host_ids and the
        // redundant host blob is released.
        assert!(tree.record_restored_gdn_slot(&[1, 2, 7, 8], 2, GdnSlotId(400)));
        let e = tree.find_exact_entry_no_touch(&[1, 2, 7, 8]).unwrap();
        assert_eq!(e.gdn_slot_ids, vec![(2, GdnSlotId(400))]);
        assert!(e.gdn_host_ids.is_empty());
        assert_eq!(e.meta.gdn_host_bytes, 0);
        assert_eq!(*released.lock().unwrap(), vec![HostBlobId(5)]);
        assert_eq!(e.meta.ref_count.load(Ordering::Relaxed), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1,host-kv-tier", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn demote_coldest_host_gdn_to_disk() {
        // Empty tree: no candidates.
        let empty = RadixTree::new();
        assert!(!empty.demote_coldest_host_gdn_to_disk());

        let tree = RadixTree::new();
        let released = host_release_log(&tree);
        tree.insert(&[1, 2], entry(2, Some(10), &[], &[(2, 5)], 64, &[]));
        tree.insert(&[1, 2, 3, 4], entry(4, Some(20), &[], &[(4, 6)], 64, &[]));

        // No disk hook: declined, state unchanged.
        assert!(!tree.demote_coldest_host_gdn_to_disk());
        assert_eq!(tree.find_exact_entry_no_touch(&[1, 2]).unwrap().gdn_host_ids.len(), 1);

        // Hook declines.
        let calls = Arc::new(Mutex::new(Vec::<(HostBlobId, Vec<TokenId>, usize)>::new()));
        let accept = Arc::new(Mutex::new(false));
        {
            let c = Arc::clone(&calls);
            let a = Arc::clone(&accept);
            tree.set_host_gdn_to_disk_hook(Some(Box::new(move |h, path, pos| {
                c.lock().unwrap().push((h, path.to_vec(), pos));
                if *a.lock().unwrap() { Some(DiskId(90 + pos as u64)) } else { None }
            })));
        }
        assert!(!tree.demote_coldest_host_gdn_to_disk());
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert!(released.lock().unwrap().is_empty());

        // Hook accepts: both internal and leaf candidates drain, one per call.
        *accept.lock().unwrap() = true;
        assert!(tree.demote_coldest_host_gdn_to_disk());
        assert!(tree.demote_coldest_host_gdn_to_disk());
        assert!(!tree.demote_coldest_host_gdn_to_disk(), "no candidates left");
        let a = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        let b = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert!(a.gdn_host_ids.is_empty() && b.gdn_host_ids.is_empty());
        assert_eq!(a.gdn_disk_ids, vec![(2, DiskId(92))]);
        assert_eq!(b.gdn_disk_ids, vec![(4, DiskId(94))]);
        assert_eq!(a.meta.gdn_host_bytes, 0);
        let mut rel = released.lock().unwrap().clone();
        rel.sort_by_key(|h| h.0);
        assert_eq!(rel, vec![HostBlobId(5), HostBlobId(6)]);

        // Free flip: a disk copy already exists, hook is never consulted.
        let flip = RadixTree::new();
        let flip_rel = host_release_log(&flip);
        let mut fe = entry(2, Some(10), &[], &[(2, 8)], 64, &[]);
        fe.gdn_disk_ids = vec![(2, DiskId(3))];
        flip.insert(&[3, 4], fe);
        let flip_calls = Arc::new(Mutex::new(0usize));
        {
            let c = Arc::clone(&flip_calls);
            flip.set_host_gdn_to_disk_hook(Some(Box::new(move |_, _, _| {
                *c.lock().unwrap() += 1;
                None
            })));
        }
        assert!(flip.demote_coldest_host_gdn_to_disk());
        assert_eq!(*flip_calls.lock().unwrap(), 0);
        let e = flip.find_exact_entry_no_touch(&[3, 4]).unwrap();
        assert!(e.gdn_host_ids.is_empty());
        assert_eq!(e.gdn_disk_ids, vec![(2, DiskId(3))]);
        assert_eq!(*flip_rel.lock().unwrap(), vec![HostBlobId(8)]);

        // A pinned node is not a candidate.
        let pinned = RadixTree::new();
        pinned.set_pin_budget_bytes(1 << 20);
        pinned.set_host_gdn_to_disk_hook(Some(Box::new(|_, _, _| Some(DiskId(1)))));
        pinned.insert(&[5, 6], entry(2, Some(10), &[], &[(2, 9)], 64, &[]));
        assert_eq!(
            pinned.pin_with_ttl(&[5, 6], std::time::Duration::from_secs(3600)),
            PinOutcome::Pinned
        );
        assert!(!pinned.demote_coldest_host_gdn_to_disk());
        assert_eq!(pinned.find_exact_entry_no_touch(&[5, 6]).unwrap().gdn_host_ids.len(), 1);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn swa_window_boundaries_cases() {
        let tree = RadixTree::new();
        // Empty tree, empty path, no match.
        assert!(tree.swa_window_boundaries(&[]).is_empty());
        assert!(tree.swa_window_boundaries(&[1, 2]).is_empty());

        tree.insert(&[1, 2], entry(2, Some(10), &[], &[], 0, &[(2, 10)]));
        tree.insert(&[1, 2, 3, 4], entry(4, Some(20), &[], &[], 0, &[(4, 20), (2, 99)]));
        assert!(tree.swa_window_boundaries(&[9, 9]).is_empty());

        // Multi-node ascending; position collision: deepest wins.
        assert_eq!(
            tree.swa_window_boundaries(&[1, 2, 3, 4]),
            vec![(2, SwaWindowId(99)), (4, SwaWindowId(20))]
        );
        // Missing child beyond the last node: full descent result kept.
        assert_eq!(
            tree.swa_window_boundaries(&[1, 2, 3, 4, 5]),
            vec![(2, SwaWindowId(99)), (4, SwaWindowId(20))]
        );
        // Partial edge: the [3,4] node is not entered.
        assert_eq!(tree.swa_window_boundaries(&[1, 2, 3]), vec![(2, SwaWindowId(10))]);
        // Empty path: root has no entry.
        assert!(tree.swa_window_boundaries(&[]).is_empty());
    }
}

/// Wave-2 coverage tests for `RadixTree` (task 11-22-qwen-path-ult-coverage,
/// WP23a, plan.md 19.10 W2-MOD). Test-only; never edits `cov_tests` above.
#[cfg(test)]
mod cov_tests_w2 {
    use super::*;
    use crate::eviction_policy::{EvictCandidate, EvictDecision, EvictionPolicy};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering as AtOrd};

    /// Serialises the tests of this module that set a process env var; every
    /// var is restored before the lock is released (W2-GLOBAL).
    static W2_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_env<R>(vars: &[(&str, &str)], f: impl FnOnce() -> R) -> R {
        let _g = W2_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved: Vec<(String, Option<String>)> = vars
            .iter()
            .map(|(k, _)| (k.to_string(), std::env::var(k).ok()))
            .collect();
        for (k, v) in vars {
            unsafe { std::env::set_var(k, v) };
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        for (k, old) in &saved {
            match old {
                Some(o) => unsafe { std::env::set_var(k, o) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        match r {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        }
    }

    fn w2_entry(token_len: usize, blocks: &[BlockId]) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta {
                kv_bytes: 100,
                ..Default::default()
            },
            block_refs: if blocks.is_empty() {
                Vec::new()
            } else {
                vec![blocks.to_vec()]
            },
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    fn w2_with_tier(mut e: PrefixEntry, tier: Tier) -> PrefixEntry {
        e.meta.tier = tier;
        e
    }

    fn w2_node(tree: &RadixTree, first: TokenId) -> Arc<RwLock<RadixNode>> {
        tree.root.read().unwrap().children.get(&first).cloned().unwrap()
    }

    struct W2CountPolicy(Arc<AtomicUsize>);
    impl EvictionPolicy for W2CountPolicy {
        fn decide(&self, c: &EvictCandidate) -> EvictDecision {
            self.0.fetch_add(1, AtOrd::Relaxed);
            EvictDecision::Evict(c.now.saturating_sub(c.last_access) as f64)
        }
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_id_conversions_and_gpu_pin_flag() {
        // disk_id@40 / From@47: SwaWindowId <-> DiskId share the raw u64.
        assert_eq!(SwaWindowId(5).disk_id(), DiskId(5));
        assert_eq!(SwaWindowId::from(DiskId(6)), SwaWindowId(6));
        // is_gpu_pinned@228: true only for PIN_GPU_RESIDENT.
        let meta = PrefixMeta::default();
        assert!(!meta.is_gpu_pinned());
        meta.pinned.store(PrefixMeta::PIN_GPU_RESIDENT, Ordering::Relaxed);
        assert!(meta.is_gpu_pinned());
        meta.pinned.store(PrefixMeta::PIN_NO_DELETE, Ordering::Relaxed);
        assert!(!meta.is_gpu_pinned());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_spill_policy_from_env_str_prefixes() {
        // {closure}@1380 (`or_else(|| strip_prefix("wts:"))`) runs whenever the
        // `selective:` prefix does not match.
        assert_eq!(
            SpillPolicy::from_env_str("wts:5"),
            SpillPolicy::WriteThroughSelective { threshold: 5 }
        );
        assert_eq!(
            SpillPolicy::from_env_str("  Selective:7 "),
            SpillPolicy::WriteThroughSelective { threshold: 7 }
        );
        // Unparsable threshold falls through to the keyword match -> default.
        assert_eq!(SpillPolicy::from_env_str("wts:x"), SpillPolicy::default());
        assert_eq!(SpillPolicy::from_env_str("write_back"), SpillPolicy::WriteBack);
        assert_eq!(SpillPolicy::from_env_str("WT"), SpillPolicy::WriteThrough);
        assert_eq!(
            SpillPolicy::from_env_str("selective"),
            SpillPolicy::WriteThroughSelective { threshold: 2 }
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_match_result_miss_and_snapshot_contract() {
        // empty_miss@1445
        let miss = MatchResult::empty_miss();
        assert_eq!(miss.matched_len, 0);
        assert_eq!(miss.aligned_matched_len, 0);
        assert!(miss.matched_blocks.is_empty());
        assert!(miss.entry.is_none());
        assert!(miss.matched_node_token_path().is_empty());
        // assert_radix_hit_snapshot_contract@1472: holds when pos <= aligned.
        assert_radix_hit_snapshot_contract(0, 0);
        assert_radix_hit_snapshot_contract(64, 128);
        // ... and panics (not Result) on violation.
        let r = std::panic::catch_unwind(|| assert_radix_hit_snapshot_contract(129, 128));
        assert!(r.is_err(), "snapshot_pos > aligned_matched_len must panic");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_policy_env_builders() {
        // {closure}@1623/@1632 (protect_threshold / min_residency parse),
        // @1645 (coupling), @1655 (gdn spill policy), kv spill sibling.
        with_env(
            &[
                ("LAIATH_EVICT_PROTECT_THRESHOLD", "1"),
                ("LAIATH_EVICT_MIN_RESIDENCY_TICKS", "50"),
                ("LAIATH_EVICT_COUPLING", "bundled_leaf"),
                ("LAIATH_GDN_SPILL_POLICY", "write_back"),
                ("LAIATH_KV_SPILL_POLICY", "write_through"),
            ],
            || {
                let policy = RadixTree::gdn_policy_from_env();
                let mut cand = EvictCandidate {
                    now: 5_000_000,
                    last_access: 0,
                    hit_count: 1,
                    depth: 0.0,
                    restored_at: 0,
                    pinned: false,
                    tier: Tier::Resident,
                };
                assert!(matches!(policy.decide(&cand), EvictDecision::Evict(_)));
                // min residency 50 ticks (env-parsed): restored 10 ticks ago
                // => protected (the default of 0 would never protect).
                cand.restored_at = cand.now - 10;
                assert_eq!(policy.decide(&cand), EvictDecision::Protected);

                // bundled_leaf is reserved -> falls back to Independent.
                assert_eq!(
                    RadixTree::coupling_from_env(),
                    crate::eviction_policy::EvictCoupling::Independent
                );

                let tree = RadixTree::new();
                assert_eq!(tree.gdn_spill_policy(), SpillPolicy::WriteBack);
                assert_eq!(tree.kv_spill_policy(), SpillPolicy::WriteThrough);
                assert_eq!(RadixTree::gdn_spill_policy_from_env(), SpillPolicy::WriteBack);
                assert_eq!(RadixTree::kv_spill_policy_from_env(), SpillPolicy::WriteThrough);
            },
        );
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_for_test_setters() {
        let mut tree = RadixTree::new();
        // set_spill_policy_for_test@1711 sets both pools.
        tree.set_spill_policy_for_test(SpillPolicy::WriteBack);
        assert_eq!(tree.gdn_spill_policy(), SpillPolicy::WriteBack);
        assert_eq!(tree.kv_spill_policy(), SpillPolicy::WriteBack);
        // set_gdn_spill_policy_for_test@1717 leaves the KV pool alone.
        tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
        assert_eq!(tree.gdn_spill_policy(), SpillPolicy::WriteThrough);
        assert_eq!(tree.kv_spill_policy(), SpillPolicy::WriteBack);
        // set_gdn_sample_window_for_test@1737
        tree.set_gdn_sample_window_for_test(5);
        assert_eq!(tree.gdn_sample_window, 5);
        // set_kv_evict_policy_for_test@1728: the injected policy scores the
        // single KV leaf the eviction picks.
        let calls = Arc::new(AtomicUsize::new(0));
        tree.set_kv_evict_policy_for_test(Box::new(W2CountPolicy(Arc::clone(&calls))));
        tree.insert(&[1, 2, 3, 4], w2_entry(4, &[10]));
        let ev = tree
            .evict_one_lru_inline(ResourceKind::FaBlocks)
            .expect("the only KV leaf is evicted");
        assert_eq!(ev.block_ids, vec![10]);
        assert!(calls.load(AtOrd::Relaxed) >= 1, "custom KV policy was consulted");
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_sweep_manifest_and_unlock_path() {
        // mamba_lru_sweep@1880: reaps a chain link whose node was dropped.
        let tree = RadixTree::new();
        let mut e = w2_entry(2, &[10]);
        e.gdn_slot_ids = vec![(2, GdnSlotId(1))];
        tree.insert(&[1, 2], e);
        assert_eq!(tree.mamba_lru_len(), 1);
        tree.root.write().unwrap().children.clear();
        assert_eq!(tree.mamba_lru_sweep(), 1);
        assert_eq!(tree.mamba_lru_len(), 0);
        assert_eq!(tree.mamba_lru_sweep(), 0);

        // record_manifest_node@2249 forwards its args to the manifest hook.
        type Seen = (Vec<TokenId>, usize, bool, Option<DiskId>, Vec<(usize, DiskId)>);
        let seen: Arc<Mutex<Vec<Seen>>> = Arc::new(Mutex::new(Vec::new()));
        let s = Arc::clone(&seen);
        tree.set_manifest_node_hook(Some(Box::new(move |toks, tl, mtp, kv, gdn| {
            s.lock().unwrap().push((toks.to_vec(), tl, mtp, kv, gdn.to_vec()));
        })));
        tree.record_manifest_node(&[7, 8], 2, true, Some(DiskId(3)), &[(2, DiskId(4))]);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![(vec![7, 8], 2, true, Some(DiskId(3)), vec![(2, DiskId(4))])]
        );

        // unlock_path@2891 drops the lock taken by match_prefix_and_lock.
        let t2 = RadixTree::new();
        t2.insert(&[1, 2, 3, 4], w2_entry(4, &[20]));
        let m = t2.match_prefix_and_lock(&[1, 2, 3, 4]);
        assert_eq!(m.matched_len, 4);
        let ent = t2.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        let before = ent.meta.ref_count.load(Ordering::Relaxed);
        t2.unlock_path(&[1, 2, 3, 4], m.matched_len);
        assert_eq!(
            w2_node(&t2, 1).read().unwrap().lock_ref.load(Ordering::Relaxed),
            0
        );
        assert!(ent.meta.ref_count.load(Ordering::Relaxed) <= before);
        // A walk that falls off the tree stops without panicking.
        t2.unlock_path(&[9, 9], 2);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_leaf_demote_fresh_finalize_env_spills_gdn() {
        let mut tree = RadixTree::new();
        // KV policy declines a never-hit leaf; GDN spills on every demote.
        tree.set_kv_spill_policy_for_test(SpillPolicy::WriteBack);
        tree.set_gdn_spill_policy_for_test(SpillPolicy::WriteThrough);
        tree.set_kv_spill_hook(Some(Box::new(|_b, _p, _m, _s| Some(DiskId(42)))));
        tree.set_gdn_spill_hook(Some(Box::new(|slots, _p, pos| {
            slots
                .iter()
                .zip(pos.iter())
                .map(|(_, p)| (*p, DiskId(70 + *p as u64)))
                .collect()
        })));
        let mut e = w2_entry(4, &[10]);
        e.gdn_slot_ids = vec![(4, GdnSlotId(1))];
        tree.insert(&[1, 2, 3, 4], e);

        // Control: env unset (`{closure}@5110` not run) => policy declines.
        let declined = with_env(&[], || {
            tree.demote_leaf_kv_to_disk_core(&[1, 2, 3, 4], false, false)
        });
        assert!(declined.is_none());
        assert_eq!(
            tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap().meta.tier,
            Tier::Resident
        );

        // LAIATH_SPILL_FRESH_FINALIZE=1 keeps a hit-0 leaf carrying GDN.
        let out = with_env(&[("LAIATH_SPILL_FRESH_FINALIZE", "1")], || {
            tree.demote_leaf_kv_to_disk_core(&[1, 2, 3, 4], false, false)
        })
        .expect("fresh finalize leaf is spilled");
        assert_eq!(out.block_ids, vec![10]);
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.meta.tier, Tier::OnDisk);
        assert_eq!(e.kv_disk_id, Some(DiskId(42)));
        // {closure}@5269: the freshly spilled GDN id is carried into the ladder.
        assert_eq!(e.gdn_disk_ids, vec![(4, DiskId(74))]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_leaf_demote_dual_state_and_backed_without_kv_disk() {
        let mut tree = RadixTree::new();
        tree.set_spill_policy_for_test(SpillPolicy::WriteThrough);
        let kv_calls = Arc::new(AtomicUsize::new(0));
        let gdn_calls = Arc::new(AtomicUsize::new(0));
        {
            let k = Arc::clone(&kv_calls);
            tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
                k.fetch_add(1, AtOrd::Relaxed);
                Some(DiskId(42))
            })));
            let g = Arc::clone(&gdn_calls);
            tree.set_gdn_spill_hook(Some(Box::new(move |_s, _p, _pos| {
                g.fetch_add(1, AtOrd::Relaxed);
                Vec::new()
            })));
        }
        // Dual state: pos 4 resident AND already on disk => reused, not
        // re-spilled ({closure}@5170 builds the on-disk map).
        let mut dual = w2_entry(4, &[10]);
        dual.gdn_slot_ids = vec![(4, GdnSlotId(1))];
        dual.gdn_disk_ids = vec![(4, DiskId(5))];
        tree.insert(&[1, 2, 3, 4], dual);
        let out = tree
            .demote_leaf_kv_to_disk_core(&[1, 2, 3, 4], false, true)
            .expect("forced demote succeeds");
        assert_eq!(out.block_ids, vec![10]);
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.meta.tier, Tier::OnDisk);
        assert!(e.gdn_disk_ids.contains(&(4, DiskId(5))));
        assert_eq!(kv_calls.load(AtOrd::Relaxed), 1);

        // Backed but no kv_disk_id (GDN-only backup): KV is spilled fresh on
        // eviction ({closure}@5201).
        tree.insert(&[5, 6], w2_with_tier(w2_entry(2, &[20]), Tier::Backed));
        let out = tree
            .demote_leaf_kv_to_disk_core(&[5, 6], false, false)
            .expect("backed leaf without kv disk id spills fresh");
        assert_eq!(out.block_ids, vec![20]);
        assert_eq!(kv_calls.load(AtOrd::Relaxed), 2);
        let e = tree.find_exact_entry_no_touch(&[5, 6]).unwrap();
        assert_eq!(e.meta.tier, Tier::OnDisk);
        assert_eq!(e.kv_disk_id, Some(DiskId(42)));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_internal_demote_backed_without_kv_disk() {
        let tree = RadixTree::new();
        let kv_calls = Arc::new(AtomicUsize::new(0));
        {
            let k = Arc::clone(&kv_calls);
            tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, _s| {
                k.fetch_add(1, AtOrd::Relaxed);
                Some(DiskId(44))
            })));
        }
        tree.insert(&[1, 2], w2_with_tier(w2_entry(2, &[30]), Tier::Backed));
        tree.insert(&[1, 2, 3, 4], w2_entry(4, &[31]));
        // {closure}@5725: a Backed internal node that lost its kv_disk_id is
        // re-spilled fresh.
        let out = tree
            .demote_internal_kv_to_disk_core(&[1, 2], false)
            .expect("internal backed node demotes");
        assert_eq!(out.block_ids, vec![30]);
        assert_eq!(kv_calls.load(AtOrd::Relaxed), 1);
        let e = tree.find_exact_entry_no_touch(&[1, 2]).unwrap();
        assert_eq!(e.meta.tier, Tier::OnDisk);
        assert_eq!(e.kv_disk_id, Some(DiskId(44)));
        // The child leaf is untouched.
        let c = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(c.block_refs, vec![vec![31]]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_collect_evictable_internal_kv_blocks() {
        let tree = RadixTree::new();
        tree.set_kv_spill_hook(Some(Box::new(|_b, _p, _m, _s| Some(DiskId(1)))));
        tree.insert(&[1, 2], w2_entry(2, &[10]));
        tree.insert(&[1, 2, 3, 4], w2_entry(4, &[20]));
        let mut out: Vec<Candidate> = Vec::new();
        tree.collect_evictable_leaves(&tree.root, &[], &mut out, &mut (0, 0));
        // {closure}@8401: with a KV spill hook the Resident internal node
        // with blocks is itself a FaBlocks candidate.
        assert!(out.iter().any(|c| !c.is_leaf && c.has_blocks && c.path == vec![1, 2]));
        assert!(out.iter().any(|c| c.is_leaf && c.has_blocks && c.path == vec![1, 2, 3, 4]));

        // Control: no hook => the internal node is not a candidate.
        let bare = RadixTree::new();
        bare.insert(&[1, 2], w2_entry(2, &[10]));
        bare.insert(&[1, 2, 3, 4], w2_entry(4, &[20]));
        let mut out2: Vec<Candidate> = Vec::new();
        bare.collect_evictable_leaves(&bare.root, &[], &mut out2, &mut (0, 0));
        assert!(out2.iter().all(|c| c.is_leaf));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_gdn_chain_resync_for_slotless_and_raced_nodes() {
        // {closure}@7362: a live chain node whose entry lost its GDN slots is
        // detached by the sweep, which then reports nothing evictable.
        let tree = RadixTree::new();
        let mut e = w2_entry(2, &[10]);
        e.gdn_slot_ids = vec![(2, GdnSlotId(1))];
        tree.insert(&[1, 2], e);
        let arc = w2_node(&tree, 1);
        arc.write().unwrap().entry = Some(Arc::new(w2_entry(2, &[10])));
        assert_eq!(tree.mamba_lru_len(), 1);
        assert!(!tree.evict_one_gdn_from_chain());
        assert_eq!(tree.mamba_lru_len(), 0);
        assert!(!arc.read().unwrap().in_mamba_lru);

        // {closure}@7456: a victim whose strip frees nothing keeps its slots
        // and is moved to the chain tail; slots gone under the write lock =>
        // detached instead.
        let t2 = RadixTree::new();
        let mut e2 = w2_entry(2, &[10]);
        e2.gdn_slot_ids = vec![(2, GdnSlotId(2))];
        t2.insert(&[1, 2], e2);
        let a2 = w2_node(&t2, 1);
        let id = a2.read().unwrap().node_uid;
        a2.write().unwrap().entry = Some(Arc::new(w2_entry(2, &[10])));
        assert!(!t2.evict_gdn_chain_victim(id, &a2, &[1, 2], false));
        assert_eq!(t2.mamba_lru_len(), 0);
        assert!(!a2.read().unwrap().in_mamba_lru);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_exact_node_lookups() {
        let tree = RadixTree::new();
        let mut e = w2_entry(4, &[10]);
        e.gdn_slot_ids = vec![(4, GdnSlotId(9))];
        e.kv_host_id = Some(HostBlobId(3));
        e.kv_disk_id = Some(DiskId(5));
        e.swa_window_ids = vec![(4, SwaWindowId(8))];
        tree.insert(&[1, 2, 3, 4], e);
        let p = [1, 2, 3, 4];
        // resident_gdn_slot_at: {closure}@6566 finds and maps the slot.
        assert_eq!(tree.resident_gdn_slot_at(&p, 4), Some(GdnSlotId(9)));
        assert_eq!(tree.resident_gdn_slot_at(&p, 2), None);
        // kv_disk_id_at / kv_host_id_at@6608
        assert_eq!(tree.kv_disk_id_at(&p), Some(DiskId(5)));
        assert_eq!(tree.kv_host_id_at(&p), Some(HostBlobId(3)));
        assert_eq!(tree.kv_host_id_at(&[9, 9]), None);
        // swa_window_id_at@6635: {closure}@6657 matches on the path length.
        assert_eq!(tree.swa_window_id_at(&p), Some(SwaWindowId(8)));
        assert_eq!(tree.swa_window_id_at(&[9, 9]), None);
        // Entry-less split node: no host id, no window.
        tree.insert(&[1, 2, 7, 8], w2_entry(4, &[11]));
        assert_eq!(tree.kv_host_id_at(&[1, 2]), None);
        assert_eq!(tree.swa_window_id_at(&[1, 2]), None);
        assert_eq!(tree.kv_host_id_at(&[1, 2, 7, 8]), None);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_forced_backups() {
        let mut tree = RadixTree::new();
        // Policy that would decline a hit-0 node; the forced variants ignore it.
        tree.set_spill_policy_for_test(SpillPolicy::WriteBack);
        let swa_flags = Arc::new(Mutex::new(Vec::<bool>::new()));
        {
            let f = Arc::clone(&swa_flags);
            tree.set_kv_spill_hook(Some(Box::new(move |_b, _p, _m, swa_only| {
                f.lock().unwrap().push(swa_only);
                Some(DiskId(60))
            })));
        }
        tree.insert(&[1, 2, 3, 4], w2_entry(4, &[10]));
        tree.insert(&[5, 6], w2_entry(2, &[20]));
        // request_backup_forced@6202: FA-full blob.
        assert!(tree.request_backup_forced(&[1, 2, 3, 4]));
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.meta.tier, Tier::Backed);
        assert_eq!(e.kv_disk_id, Some(DiskId(60)));
        // request_backup_swa_window_forced@6228: window-only blob.
        assert!(tree.request_backup_swa_window_forced(&[5, 6]));
        let w = tree.find_exact_entry_no_touch(&[5, 6]).unwrap();
        assert_eq!(w.kv_disk_id, Some(DiskId(60)));
        assert_eq!(*swa_flags.lock().unwrap(), vec![false, true]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_restore_kv_entry_from_disk() {
        let ondisk = |tl: usize, disk: u64| {
            let mut e = w2_with_tier(w2_entry(tl, &[]), Tier::OnDisk);
            e.kv_disk_id = Some(DiskId(disk));
            e
        };
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], ondisk(4, 7));
        // Missing path / empty hit are no-ops.
        assert!(tree.restore_kv_entry(&[9, 9], vec![vec![1]], 10).is_none());
        assert!(
            tree.restore_kv_entry_on_match(&MatchResult::empty_miss(), vec![vec![1]], 10)
                .is_none()
        );
        // restore_kv_entry@6885 -> restore_kv_entry_node@6948 -> common: two
        // layers exercise the FA-superset debug_assert closures
        // ({closure}@7029/@7035/@7036).
        let old = tree.restore_kv_entry(&[1, 2, 3, 4], vec![vec![10, 11, 12], vec![11, 12]], 300);
        assert_eq!(old, Some(DiskId(7)));
        let e = tree.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.meta.tier, Tier::Resident);
        assert_eq!(e.kv_disk_id, None);
        assert_eq!(e.block_refs, vec![vec![10, 11, 12], vec![11, 12]]);
        assert_eq!(e.meta.kv_bytes, 300);
        // No longer OnDisk: a second restore is a no-op.
        assert!(tree.restore_kv_entry(&[1, 2, 3, 4], vec![vec![1]], 10).is_none());

        // restore_kv_entry_on_match@6923 uses the matched node handle.
        let t2 = RadixTree::new();
        t2.insert(&[1, 2, 3, 4], ondisk(4, 9));
        let m = t2.match_prefix_and_lock(&[1, 2, 3, 4]);
        let old = t2.restore_kv_entry_on_match(&m, vec![vec![20, 21]], 200);
        assert_eq!(old, Some(DiskId(9)));
        t2.unlock(&m);
        let e = t2.find_exact_entry_no_touch(&[1, 2, 3, 4]).unwrap();
        assert_eq!(e.meta.tier, Tier::Resident);
        assert_eq!(e.block_refs, vec![vec![20, 21]]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_rollback_path_refs_tier2() {
        let tree = RadixTree::new();
        tree.insert(&[1, 2, 3, 4], w2_entry(4, &[10]));
        let tokens = [1, 2, 3, 4];
        let (out, hold) = tree.acquire_path_refs_held(&tokens, 2);
        assert_eq!(out, PathRefOutcome::Applied { nodes: 1 });
        assert_eq!(tree.hint_refs_for_test(&tokens), vec![(1, 0, false)]);
        let path = tree.walk_path_nodes_no_touch(&tokens).unwrap();
        let acquired: Vec<(usize, Arc<RwLock<RadixNode>>, u64, bool)> = path
            .iter()
            .zip(hold.iter())
            .map(|((plen, node), (_, hgen))| (*plen, node.clone(), *hgen, false))
            .collect();
        // {closure}@9667 (tier-2 arm of the rollback): undoes hint_p2_refs.
        tree.rollback_path_refs(&tokens, 2, &acquired);
        assert_eq!(tree.hint_refs_for_test(&tokens), vec![(0, 0, false)]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp23a_stats_and_default_accessors() {
        use crate::stats::PagedStats;
        // Default@10272
        let tree = RadixTree::default();
        assert_eq!(tree.used_bytes(), 0);
        assert_eq!(PagedStats::total_blocks(&tree), 0);
        // device_pinned_bytes_for_test@9885, copies@9910
        assert_eq!(tree.device_pinned_bytes_for_test(), 0);
        assert_eq!(tree.copies(), 0);
        // total_blocks@10019 / allocated_blocks@10027: used bytes in KiB.
        let mut e = w2_entry(4, &[10]);
        e.meta.kv_bytes = 4096 * 3;
        tree.insert(&[1, 2, 3, 4], e);
        let kib = (tree.used_bytes() / 1024) as u64;
        assert!(kib >= 12, "12 KiB of KV charged, got {kib}");
        assert_eq!(PagedStats::total_blocks(&tree), kib);
        assert_eq!(PagedStats::allocated_blocks(&tree), kib);
    }
}
#[cfg(test)]
mod cov_tests_w3 {
    // Wave-3 coverage tests for `RadixTree` (WP28b, plan.md 20.5 W3-MOD).
    use super::*;
    use std::time::Duration;

    const HOUR: Duration = Duration::from_secs(3600);

    fn wp28b_entry(token_len: usize, blocks: &[BlockId]) -> PrefixEntry {
        PrefixEntry {
            token_len,
            meta: PrefixMeta { kv_bytes: 100, ..Default::default() },
            block_refs: if blocks.is_empty() { Vec::new() } else { vec![blocks.to_vec()] },
            gdn_slot_ids: Vec::new(),
            page_size: 64,
            mtp_filled: false,
            gdn_disk_ids: Vec::new(),
            gdn_host_ids: Vec::new(),
            kv_disk_id: None,
            kv_host_id: None,
            swa_window_ids: Vec::new(),
            mtp_block_refs: Vec::new(),
        }
    }

    fn wp28b_tiered(mut e: PrefixEntry, tier: Tier) -> PrefixEntry {
        e.meta.tier = tier;
        e
    }

    fn wp28b_disk_log(tree: &RadixTree) -> Arc<Mutex<Vec<u64>>> {
        let log = Arc::new(Mutex::new(Vec::new()));
        let l2 = log.clone();
        tree.set_disk_release_hook(Some(Box::new(move |ids| {
            l2.lock().unwrap().extend(ids.iter().map(|d| d.0));
        })));
        log
    }

    fn wp28b_sorted(log: &Arc<Mutex<Vec<u64>>>) -> Vec<u64> {
        let mut v = log.lock().unwrap().clone();
        v.sort();
        v
    }

    // Marks the pin record of `path` as expired right now (no sleeping).
    fn wp28b_expire_now(tree: &RadixTree, path: &[TokenId]) {
        let mut pins = tree.pins.lock().unwrap();
        pins.get_mut(path).unwrap().expires_at = Some(std::time::Instant::now());
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_inherits_disk_copies_as_backed() {
        let tree = RadixTree::new();
        let log = wp28b_disk_log(&tree);
        let toks = [1u32, 2, 3, 4];
        let mut old = wp28b_entry(4, &[1]);
        old.kv_disk_id = Some(DiskId(7));
        old.gdn_disk_ids = vec![(2, DiskId(8)), (4, DiskId(9))];
        tree.insert(&toks, old);
        let mut new = wp28b_entry(4, &[2]);
        new.gdn_slot_ids = vec![(4, GdnSlotId(1))];
        tree.insert(&toks, new);
        let m = tree.match_prefix_and_lock(&toks);
        let e = m.entry.as_ref().unwrap().clone();
        assert_eq!(e.meta.tier, Tier::Backed);
        assert_eq!(e.kv_disk_id, Some(DiskId(7)));
        assert_eq!(e.gdn_disk_ids, vec![(2, DiskId(8)), (4, DiskId(9))]);
        assert!(log.lock().unwrap().is_empty(), "inherited copies are not released");
        tree.unlock(&m);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_releases_uninherited_disk_copies() {
        let tree = RadixTree::new();
        let log = wp28b_disk_log(&tree);
        let toks = [1u32, 2, 3, 4];
        let mut old = wp28b_entry(4, &[1]);
        old.kv_disk_id = Some(DiskId(7));
        old.gdn_disk_ids = vec![(2, DiskId(8)), (4, DiskId(9))];
        tree.insert(&toks, old);
        // New entry carries neither KV blocks nor GDN: nothing to inherit.
        tree.insert(&toks, wp28b_entry(4, &[]));
        assert_eq!(wp28b_sorted(&log), vec![7, 8, 9]);
        let m = tree.match_prefix_and_lock(&toks);
        let e = m.entry.as_ref().unwrap().clone();
        assert_eq!(e.meta.tier, Tier::Resident);
        assert_eq!(e.kv_disk_id, None);
        assert!(e.gdn_disk_ids.is_empty());
        tree.unlock(&m);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_gdn_disk_position_overlap() {
        let tree = RadixTree::new();
        let log = wp28b_disk_log(&tree);
        let toks = [1u32, 2, 3, 4];
        let mut old = wp28b_entry(4, &[]);
        old.gdn_disk_ids = vec![(2, DiskId(8)), (4, DiskId(9))];
        tree.insert(&toks, old);
        // The new entry re-spilled position 2 itself: the old object of that
        // position is released, position 4 is carried over.
        let mut new = wp28b_entry(4, &[]);
        new.gdn_disk_ids = vec![(2, DiskId(10))];
        tree.insert(&toks, new);
        assert_eq!(wp28b_sorted(&log), vec![8]);
        let m = tree.match_prefix_and_lock(&toks);
        let e = m.entry.as_ref().unwrap().clone();
        assert_eq!(e.gdn_disk_ids, vec![(2, DiskId(10)), (4, DiskId(9))]);
        assert_eq!(e.kv_disk_id, None);
        assert_eq!(e.meta.tier, Tier::Resident);
        tree.unlock(&m);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_without_gpu_copy_releases_everything() {
        let tree = RadixTree::new();
        let log = wp28b_disk_log(&tree);
        let host = Arc::new(Mutex::new(Vec::<u64>::new()));
        let h2 = host.clone();
        tree.set_host_release_hook(Some(Box::new(move |ids| {
            h2.lock().unwrap().extend(ids.iter().map(|h| h.0));
        })));
        let toks = [1u32, 2, 3, 4];
        // Old entry: HostResident, so it can never be inherited from.
        let mut old = wp28b_tiered(wp28b_entry(4, &[]), Tier::HostResident);
        old.kv_host_id = Some(HostBlobId(40));
        old.gdn_host_ids = vec![(2, HostBlobId(41))];
        old.kv_disk_id = Some(DiskId(7));
        old.gdn_disk_ids = vec![(2, DiskId(8))];
        tree.insert(&toks, old);
        // New entry keeps the same kv disk object: that id is not released.
        let mut new = wp28b_entry(4, &[3]);
        new.kv_disk_id = Some(DiskId(7));
        tree.insert(&toks, new);
        assert_eq!(wp28b_sorted(&log), vec![8]);
        let mut hv = host.lock().unwrap().clone();
        hv.sort();
        assert_eq!(hv, vec![40, 41]);
        // A third overwrite with a different kv disk id releases the old one.
        let mut third = wp28b_entry(4, &[4]);
        third.kv_disk_id = Some(DiskId(11));
        tree.insert(&toks, third);
        assert_eq!(wp28b_sorted(&log), vec![7, 8]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_carries_ref_and_hint_state() {
        let tree = RadixTree::new();
        let toks = [1u32, 2, 3];
        let old = wp28b_entry(3, &[1]);
        old.meta.session_ref.store(2, Ordering::Relaxed);
        old.meta.hint_p2_refs.store(1, Ordering::Relaxed);
        old.meta.hint_p3_refs.store(1, Ordering::Relaxed);
        old.meta.priority.store(5, Ordering::Relaxed);
        old.meta.hint_gen.store(9, Ordering::Relaxed);
        old.meta.pinned.store(PrefixMeta::PIN_GPU_RESIDENT, Ordering::Relaxed);
        tree.insert(&toks, old);
        tree.insert(&toks, wp28b_entry(3, &[2]));
        assert_eq!(tree.session_ref_for_test(&toks), Some((5, 2)));
        assert_eq!(tree.hint_refs_for_test(&toks), vec![(1, 1, true)]);
        assert_eq!(tree.pin_state_for_test(&toks), Some(PrefixMeta::PIN_GPU_RESIDENT));
        let m = tree.match_prefix_and_lock(&toks);
        assert_eq!(m.entry.as_ref().unwrap().meta.hint_gen.load(Ordering::Relaxed), 9);
        tree.unlock(&m);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_insert_overwrite_release_deferred_to_last_holder() {
        let tree = RadixTree::new();
        let released = Arc::new(Mutex::new(Vec::<BlockId>::new()));
        let r2 = released.clone();
        tree.set_block_release_hook(Some(Box::new(move |ids, _mtp| {
            r2.lock().unwrap().extend(ids.iter().copied());
        })));
        let toks = [1u32, 2, 3];
        tree.insert(&toks, wp28b_entry(3, &[5]));
        // An in-flight matcher holds the old entry across the overwrite.
        let m = tree.match_prefix_and_lock(&toks);
        tree.insert(&toks, wp28b_entry(3, &[6]));
        assert!(released.lock().unwrap().is_empty(), "release waits for the holder");
        tree.unlock(&m);
        assert_eq!(*released.lock().unwrap(), vec![5]);
        // Without a holder the overwrite releases at once.
        tree.insert(&toks, wp28b_entry(3, &[7]));
        let mut got = released.lock().unwrap().clone();
        got.sort();
        assert_eq!(got, vec![5, 6]);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_pin_with_ttl_mode_outcomes() {
        let tree = RadixTree::new();
        let a = [1u32, 2, 3];
        let b = [4u32, 5];
        let c = [6u32, 7];
        tree.insert(&a, wp28b_entry(3, &[1]));
        tree.insert(&b, wp28b_tiered(wp28b_entry(2, &[2]), Tier::HostResident));
        tree.insert(&c, wp28b_tiered(wp28b_entry(2, &[]), Tier::OnDisk));
        assert_eq!(
            tree.pin_with_ttl_mode(&a, HOUR, PinMode::FastHierarchy),
            PinOutcome::OverBudget { requested: 100, pinned: 0, budget: 0 }
        );
        assert_eq!(tree.pin_with_ttl_mode(&[9, 9], HOUR, PinMode::FastHierarchy), PinOutcome::NotFound);
        tree.set_pin_budget_bytes(10_000);
        assert_eq!(tree.pin_with_ttl_mode(&c, HOUR, PinMode::FastHierarchy), PinOutcome::NotResident);
        // DeviceOnly refuses a HostResident entry, FastHierarchy accepts it.
        assert_eq!(tree.pin_with_ttl_mode(&b, HOUR, PinMode::DeviceOnly), PinOutcome::NotResident);
        assert_eq!(tree.pin_with_ttl_mode(&b, HOUR, PinMode::FastHierarchy), PinOutcome::Pinned);
        // DeviceOnly on a Resident entry needs the separate device budget.
        assert_eq!(
            tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly),
            PinOutcome::OverBudget { requested: 100, pinned: 0, budget: 0 }
        );
        tree.set_device_pin_budget_bytes(10_000);
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly), PinOutcome::Pinned);
        assert_eq!(tree.device_pinned_bytes_for_test(), 100);
        assert_eq!(tree.pin_state_for_test(&a), Some(PrefixMeta::PIN_DEVICE_ONLY));
        assert_eq!(tree.pinned_bytes_for_test(), 200);
        // Same-mode re-pin refreshes without a second charge.
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly), PinOutcome::Refreshed);
        assert_eq!(tree.device_pinned_bytes_for_test(), 100);
        assert_eq!(tree.pinned_bytes_for_test(), 200);
        // Downgrade to FastHierarchy uncharges the device budget.
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::FastHierarchy), PinOutcome::Refreshed);
        assert_eq!(tree.device_pinned_bytes_for_test(), 0);
        assert_eq!(tree.pin_state_for_test(&a), Some(PrefixMeta::PIN_GPU_RESIDENT));
        // Upgrade is refused when the device budget does not cover it.
        tree.set_device_pin_budget_bytes(0);
        assert_eq!(
            tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly),
            PinOutcome::OverBudget { requested: 100, pinned: 0, budget: 0 }
        );
        assert_eq!(tree.pin_state_for_test(&a), Some(PrefixMeta::PIN_GPU_RESIDENT));
        assert!(tree.unpin(&a));
        assert!(tree.unpin(&b));
        assert_eq!(tree.pin_count_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 0);
        // Combined budget exhausted for a second pin.
        tree.set_pin_budget_bytes(150);
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::FastHierarchy), PinOutcome::Pinned);
        assert_eq!(
            tree.pin_with_ttl_mode(&b, HOUR, PinMode::FastHierarchy),
            PinOutcome::OverBudget { requested: 100, pinned: 100, budget: 150 }
        );
        assert!(tree.unpin(&a));
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_pin_refresh_reconciles_bytes_with_hint_hold() {
        let tree = RadixTree::new();
        tree.set_pin_budget_bytes(10_000);
        tree.set_device_pin_budget_bytes(10_000);
        let a = [1u32, 2, 3];
        let b = [4u32, 5];
        tree.insert(&a, wp28b_entry(3, &[1]));
        tree.insert(&b, wp28b_entry(2, &[2]));
        // A hint-held record keeps its own incremental charge (30), not the
        // entry's byte_size (100), when an admin pin refreshes it.
        assert_eq!(tree.pin_hint_node(&a, 30), PinOutcome::Pinned);
        assert_eq!(tree.pinned_bytes_for_test(), 30);
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly), PinOutcome::Refreshed);
        assert_eq!(tree.pinned_bytes_for_test(), 30);
        assert_eq!(tree.device_pinned_bytes_for_test(), 30);
        // A plain record whose entry shrinks is reconciled downwards.
        assert_eq!(tree.pin_with_ttl(&b, HOUR), PinOutcome::Pinned);
        assert_eq!(tree.pinned_bytes_for_test(), 130);
        let mut shrunk = wp28b_entry(2, &[3]);
        shrunk.meta.kv_bytes = 40;
        tree.insert(&b, shrunk);
        assert_eq!(tree.pin_with_ttl(&b, HOUR), PinOutcome::Refreshed);
        assert_eq!(tree.pinned_bytes_for_test(), 70);
        // And upwards when it grows.
        let mut grown = wp28b_entry(2, &[4]);
        grown.meta.kv_bytes = 90;
        tree.insert(&b, grown);
        assert_eq!(tree.pin_with_ttl(&b, HOUR), PinOutcome::Refreshed);
        assert_eq!(tree.pinned_bytes_for_test(), 120);
        // A hint pin on an already pinned node adds no charge; a hint pin on a
        // missing node or a non-resident entry is rejected.
        assert_eq!(tree.pin_hint_node(&b, 50), PinOutcome::Refreshed);
        assert_eq!(tree.pinned_bytes_for_test(), 120);
        assert_eq!(tree.pin_hint_node(&[9, 9], 1), PinOutcome::NotFound);
        let c = [6u32, 7];
        tree.insert(&c, wp28b_tiered(wp28b_entry(2, &[]), Tier::OnDisk));
        assert_eq!(tree.pin_hint_node(&c, 1), PinOutcome::NotResident);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_expire_pins_drops_expired_and_keeps_hint_pins() {
        let tree = RadixTree::new();
        // Fast path: nothing pinned yet.
        assert_eq!(tree.expire_pins(), 0);
        tree.set_pin_budget_bytes(10_000);
        tree.set_device_pin_budget_bytes(10_000);
        let a = [1u32, 2];
        let b = [3u32, 4];
        let c = [5u32, 6];
        let d = [7u32, 8];
        for (p, blk) in [(&a, 1u32), (&b, 2), (&c, 3), (&d, 4)] {
            tree.insert(p, wp28b_entry(2, &[blk]));
        }
        assert_eq!(tree.pin_with_ttl_mode(&a, HOUR, PinMode::DeviceOnly), PinOutcome::Pinned);
        assert_eq!(tree.pin_with_ttl_mode(&b, HOUR, PinMode::FastHierarchy), PinOutcome::Pinned);
        // c: hint pin refreshed by a hard admin pin.
        assert_eq!(tree.pin_hint_node(&c, 30), PinOutcome::Pinned);
        assert_eq!(tree.pin_with_ttl_mode(&c, HOUR, PinMode::DeviceOnly), PinOutcome::Refreshed);
        // d: hint pin refreshed by a soft admin pin.
        assert_eq!(tree.pin_hint_node(&d, 30), PinOutcome::Pinned);
        assert_eq!(tree.pin_with_ttl_mode(&d, HOUR, PinMode::FastHierarchy), PinOutcome::Refreshed);
        assert_eq!(tree.pin_count_for_test(), 4);
        assert_eq!(tree.device_pinned_bytes_for_test(), 130);
        // a, c and d expire; b does not.
        wp28b_expire_now(&tree, &a);
        wp28b_expire_now(&tree, &c);
        wp28b_expire_now(&tree, &d);
        assert_eq!(tree.expire_pins(), 3);
        // a: record removed, entry unpinned, bytes uncharged.
        assert_eq!(tree.pin_state_for_test(&a), Some(PrefixMeta::PIN_NONE));
        assert_eq!(tree.pin_count_for_test(), 3);
        // b untouched.
        assert_eq!(tree.pin_state_for_test(&b), Some(PrefixMeta::PIN_GPU_RESIDENT));
        // c and d keep their hint pins (soft); c lost its device charge.
        assert_eq!(tree.pin_state_for_test(&c), Some(PrefixMeta::PIN_GPU_RESIDENT));
        assert_eq!(tree.pin_state_for_test(&d), Some(PrefixMeta::PIN_GPU_RESIDENT));
        assert_eq!(tree.device_pinned_bytes_for_test(), 0);
        assert_eq!(tree.pinned_bytes_for_test(), 100 + 30 + 30);
        // A second sweep has nothing left to expire.
        assert_eq!(tree.expire_pins(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    fn wp28b_evict_one_lru_kinds_and_pin_expiry() {
        let tree = RadixTree::new();
        for k in [ResourceKind::FaBlocks, ResourceKind::GdnSlots, ResourceKind::AnyEvictable] {
            assert!(!tree.evict_one_lru(k), "empty tree has nothing to evict");
        }
        // A leaf holding only GDN slots is invisible to FaBlocks pressure.
        let g = [1u32, 2];
        let mut ge = wp28b_entry(2, &[]);
        ge.meta.kv_bytes = 0;
        ge.meta.gdn_bytes = 90;
        ge.gdn_slot_ids = vec![(2, GdnSlotId(3))];
        tree.insert(&g, ge);
        assert!(!tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.used_bytes(), 90);
        // A pinned KV leaf whose pin has expired is swept, then evicted.
        let k = [5u32, 6, 7];
        tree.set_pin_budget_bytes(10_000);
        tree.insert(&k, wp28b_entry(3, &[1]));
        assert_eq!(tree.pin_with_ttl(&k, HOUR), PinOutcome::Pinned);
        wp28b_expire_now(&tree, &k);
        assert!(tree.evict_one_lru(ResourceKind::FaBlocks));
        assert_eq!(tree.pin_count_for_test(), 0);
        assert!(tree.hint_refs_for_test(&k).is_empty(), "kv leaf evicted");
        assert_eq!(tree.used_bytes(), 90);
        // AnyEvictable reaches the remaining GDN-only leaf.
        assert!(tree.evict_one_lru(ResourceKind::AnyEvictable));
        assert_eq!(tree.used_bytes(), 0);
    }

    #[laiath_test_macros::laiath_test(
        wl="ALL", suite="Pre-Checkin,CI", tier="T1", status="active", needs_gpu="no",
        model="model-agnostic", feature="M1-cache-l1", exe="none", api="none",
        judgment="deterministic-assert",
    )]
    #[test]
    #[should_panic(expected = "BundledLeaf")]
    fn wp28b_evict_one_lru_bundled_leaf_coupling_is_reserved() {
        let mut tree = RadixTree::new();
        tree.evict_coupling = crate::eviction_policy::EvictCoupling::BundledLeaf;
        tree.evict_one_lru(ResourceKind::GdnSlots);
    }
}
