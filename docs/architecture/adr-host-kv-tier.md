---
type: arch_decision
---
# ADR: Host-RAM Tier for the Radix Prefix Cache (`Tier::HostResident` + host GDN snapshots)

**Status:** DESIGN — approved to proceed to implementation (§0). Read-only pass; no code written.
**Date:** 2026-09-17 · **Baseline:** `main` @ `e93a3644b`
**Rev 2 (this revision):** folds in four binding user decisions — roadmap de-gated, OQ-1 resolved (win is real), OQ-4 resolved (pin ≠ device-resident), OQ-5 resolved (support SWA-window entries), OQ-6 resolved (include GDN), OQ-7 resolved (single-device).
**Prerequisite (DONE):** the KV-pool dGPU allocation change — KV pool allocates real device VRAM on dGPU
**Constrained by:** `docs/architecture/authoritative-architecture.md` §3.3 (the NVMe offload paragraph), §6 · `docs/architecture/session-aware-cache-lifecycle.md` §2.1, §2.5, §2.6, §3.5 · `docs/features/moe-expert-ssd-offload.md`

> **Rev 2 changelog** (what moved, so a reader of Rev 1 doesn't re-litigate):
> - **§0 rewritten.** Roadmap/issue state is FYI, not a gate. The Wave-0 go/no-go measurement is **deleted**; the win is established.
> - **Rev 1's "recompute may beat both" claim is WITHDRAWN as wrong** — see §0.2.
> - **§3.4 NEW.** GDN has no `Tier` field at all; its host tier is a third parallel `Vec<(pos, id)>`, not a `Tier` variant. This was missed in Rev 1 and is the single biggest structural correction.
> - **§3.2 gains `PrefixMeta.host_bytes`** — required by the pin budget once host-resident entries are pinnable (§5.3).
> - **§4 store renamed `HostKvStore` → `HostBlobStore`, gains a `HostBlobKind` tag** (three kinds, mirroring `DiskKind`).
> - **§5.3 NEW** (pin semantics), **§6.5 NEW** (SWA-window host handling), **§6.6 NEW** (GDN host restore).
> - **§7.3** now extends `DefaultSlruPolicy` (the GDN policy), not only `RawLruPolicy`.
> - **§8** wave plan expanded from 4 to 6 waves; the "decline SWA entries" and "KV-only" simplifications are **removed**.
> - **§10** shrinks from 7 OQs + 3 risks to 2 OQs + 4 risks; §11 adds an implementation-readiness verdict.

---

## 0. Scope, and what is settled

### 0.1 Issue tracking is FYI, not a gate

This work does **not** require an open issue to proceed. Wave 1 (§8) can start immediately. Recorded here purely so the next reader isn't confused by the tracker:

- **The earlier "3-Tiered Cache Support" tracker item was closed** as superseded by the agent-lifecycle and identity-aware eviction foundation rather than built as a standalone tier.
- Neither destination actually builds a physical host tier: the agent-lifecycle item self-scopes as *"only needs to replace the current pure LRU/SLRU eviction scoring… not build the offload subsystem from scratch"* and carries a stale dependency link on the closed tier item. The multi-tier strategy item is a lifecycle-aware eviction *score* over the existing pool.
- Two architecture docs still say host tier is out of scope — `session-aware-cache-lifecycle.md` §1.2 (*"Host tier (on-box RAM as a formal 3rd tier)"* listed OUT) and §2.5 (*"The Host tier (as a formal 3rd radix tier) remains out of scope and unconstructed"*).

**Consequence for the implementer:** those two doc statements are now stale and must be updated as part of Wave 6 (§8), along with a §3.3 crate-entry amendment and a §7 gap-table entry in `authoritative-architecture.md` — same bookkeeping the NVMe tier did when it was re-introduced (the NVMe paragraph of `authoritative-architecture.md` §3.3).

### 0.2 The win is established; Rev 1's recompute framing was wrong

Rev 1 argued the host tier should be gated on a measurement because *"the true competitor is recompute, which may beat both."* **That is withdrawn.** Recompute is not a comparable alternative to a restore:

- A cold prefill re-runs the **entire prefill** over thousands of KV positions across every FA/SWA layer, and
- on the hybrid models it must additionally **replay the full GDN recurrence from scratch** (the whole point of `gdn_slot_ids`' snapshot ladder, `radix.rs:271-282`).

That is categorically more expensive than a bulk PCIe copy of already-computed bytes, not a peer of it. Recompute is the *safe fallback when a restore fails* (`state.rs:2020-2023`), which is a different role entirely.

Additionally, the user has already test-validated that **host-RAM restore is definitively faster than SSD restore.** So the ordering `host restore < SSD restore < recompute` is settled, and:

- Rev 1's Wave-0 go/no-go measurement is **deleted**.
- The B70 bandwidth measurement remains in §9, demoted to **normal verification + cost-model calibration** (it still supplies the constant §7.3 needs).
- The one thing that remains true from Rev 1's analysis: the specific **70× ratio** in the original request is not the right constant for this rung. It is `1.5 GB/s SSD` vs `105 GB/s host DRAM` (`docs/features/moe-expert-ssd-offload.md:170-173`), i.e. SSD-vs-DRAM, whereas a dGPU restore is PCIe-bound. The direction of the preference is right; only the magnitude must come from measurement, not from that line.

### 0.3 Settled scope decisions

| | Decision |
|---|---|
| Topology | **dGPU (`PlatformKind::DiscreteVRAM`) only**, hard-gated. Off on `IntegratedUMA` (§5.1). |
| Devices | **Single active device.** The B70 box has two cards but only one is ever used; no multi-dGPU parallelism is attempted, so cross-device blob affinity is simply not part of the design. |
| Pin semantics | Pin = *"protected from SSD eviction, resident somewhere in the fast hierarchy"* — `Resident` **or** `HostResident` both satisfy it (§5.3). |
| SWA-window entries | **Supported**, not declined (§6.5). This makes the feature Gemma4-relevant, not Qwen-mostly. |
| GDN snapshots | **Included** alongside KV (§3.4, §6.6, §7.3). |

---

## 1. Problem statement

`laiath-cache`'s radix prefix cache is 2-tier: GPU `BlockPool` ↔ NVMe (`Tier ∈ {Resident, Backed, OnDisk, Restoring}`, `laiath/crates/laiath-cache/src/radix.rs:49-79`). On a discrete GPU, evicting a warm prefix sends it straight from VRAM to SSD and a later hit pays an SSD read.

The prerequisite that makes a host rung meaningful has landed: `kv_alloc()` (`laiath/crates/laiath-engine-base/src/model/shared_kv_backing.rs:201-206`) dispatches on `GpuDevice::platform_kind()` (`laiath/crates/laiath-kernels/src/gpu.rs:843-846`) — `gpu.alloc()` (`malloc_shared`) on `IntegratedUMA`, `gpu.alloc_device_only()` (`gpu.rs:917-939` → `laiath_gpu_malloc_device_only`, `laiath/crates/laiath-kernels/sycl/gpu_runtime.cpp:390-398`) on `DiscreteVRAM` — with `SharedKvBacking::is_shared` (`shared_kv_backing.rs:150`) published so host-read sites gate correctly. Before the KV-pool allocation change, tier 1 and the would-be tier 2 were the same physical shared-USM pool.

**Intended outcome:** on dGPU, an evicted radix KV entry *and* an evicted GDN snapshot land in host RAM and are restored over PCIe on a later hit, falling through to NVMe only under host-budget pressure — with zero behavior change on `IntegratedUMA` and zero change to any code downstream of `PrefixEntry.block_refs`.

---

## 2. Recommended approach (one sentence)

**Model the host tier as a second `DiskBackingStore` that happens to live in pinned host RAM — kind-tagged, opaque-handle, entry-granular for KV / snapshot-granular for GDN, restored eagerly at radix-match time through the *existing* restore seams — and gate the whole feature off on `IntegratedUMA`.**

Its decisive property: **it needs no "copy before use" concept in the forward pass or scheduler** (§6), which is the item the original request correctly identifies as the only real correctness risk. Every restore seam it needs already exists and already runs before the forward pass.

**Rejected alternatives:**

| Alternative | Why rejected |
|---|---|
| **Per-block lazy resolution** — host-resident blocks faulted to a pointer inside the forward pass / block-table build | The design the original request fears, and the fear is justified: per-block partial residency, a fault-in path inside the decode hot loop, a new pointer-validity invariant across `laiath-runtime`. Unnecessary — restore is already entry-granular and already pre-forward (§6.1). |
| **A fixed-slot byte pool copied structurally from `expert_host_pool.rs`** | Its fixed-size-slot + `(layer, expert)` keying does not fit variable-size per-entry KV blobs, and its allocator is outright wrong here (§4.1). It *does* fit fixed-size GDN snapshots — see §4.5 for why we still don't take it. |
| **Host tier on UMA too** | Same DRAM as the device budget (`session-aware-cache-lifecycle.md` §2.5 table) for **zero** bandwidth benefit (no PCIe hop to avoid), while importing the silent-corruption over-commit hazard. All cost, no win. |
| **Reuse `SwaWindowStager` as the host tier** | Gemma4-only, constructed mutually-exclusively with offload (`swa_snapshot.rs:52-92`), private LRU invisible to `EvictionPolicy`; its merge into radix was already deliberately rejected (`session-aware-cache-lifecycle.md` §1.2 D6, §3.7). We *extend* its resolver instead (§6.5). |

---

## 3. State-machine extension

### 3.1 `Tier::HostResident` (KV only)

```rust
// radix.rs:49-79 — 5th variant
pub enum Tier { Resident, Backed, OnDisk, Restoring, HostResident }
```

Invariants, stated in the style of the existing `OnDisk` spec (`radix.rs:66-67`):

> **INV-H1** `tier == HostResident` ⇒ `block_refs` and `mtp_block_refs` are **empty** (device blocks freed, exactly like `OnDisk`) **and** `kv_host_id.is_some()`.
> **INV-H2** `HostResident` says nothing about `kv_disk_id`. A `Backed` entry demoted to host keeps its durable disk copy, making the later host→SSD rung a **free metadata flip** rather than a write (§7.2).
> **INV-H3** `HostResident` is **process-local and non-durable.** Never reported to `ManifestNodeCallback` (`radix.rs:846-852`); `reinsert_ondisk` (`radix.rs:2691`) never produces it. A restart sees only `OnDisk` or nothing.
> **INV-H4** No partial residency: an entry is never part-device / part-host.
> **INV-H5** `HostResident` is **pin-compatible.** A `PIN_GPU_RESIDENT` entry may legitimately be `HostResident`; what the pin forbids is T3 (→`OnDisk`). See §5.3.

### 3.2 Field placement — correction to the original request

The original request says the new field lands *"in the `PrefixMeta` substructure per the existing D7 pattern."* **That is wrong for the handle** and would violate D7's own contract. `PrefixMeta`'s doc is explicit (`radix.rs:81-85`):

> *"Holds NO resource handles — every BlockId/GdnSlotId/DiskId stays on `PrefixEntry` itself."*

Correct split:

**On `PrefixMeta`** (bookkeeping — one-site edits):
- `tier` — already present (`radix.rs:95`); gains the variant for free. `PrefixMeta::copy_of` (`radix.rs:127-144`) needs no change (`tier` is `Copy`).
- **`host_bytes: usize`** — NEW, beside `kv_bytes`/`gdn_bytes` (`radix.rs:91-92`). **Required, not cosmetic:** `byte_size()` is `kv_bytes + gdn_bytes` (`radix.rs:330-333`) and is what the pin budget charges against. `pin_with_ttl`'s F3 comment (`radix.rs:6186-6191`) documents exactly this trap — *"non-Resident entries … have `byte_size() == 0`, which would otherwise sneak past any configured budget at zero accounted cost."* Once host-resident entries are pinnable (§5.3), that gap opens unless `byte_size()` counts host bytes. Add `host_bytes` to `byte_size()` and to `copy_of`.

**On `PrefixEntry`** (resource handles — the wide edit):
- **`kv_host_id: Option<HostBlobId>`** beside `kv_disk_id` (`radix.rs:293`).
- **`gdn_host_ids: Vec<(usize, HostBlobId)>`** beside `gdn_disk_ids` (`radix.rs:285-289`) — see §3.4.
- **`HostBlobId(pub u64)`** — new opaque token beside `DiskId` (`radix.rs:16`), with the identical doc contract: *the cache treats it as a pure token; all allocation/copy/free lives in an L4 closure.*

This IS a ~48-site edit (production sites per `session-aware-cache-lifecycle.md` §2.2: `radix.rs:1743, 1837, 2404, 2658, 3011, 3159, 3313, 3628`; `laiath-bench/src/int4_pure.rs:432, 721, 944, 1722, 2284`; plus test helpers). That is the cost D7 deliberately does *not* avoid for handles. Budget for it; do not smuggle handles into `PrefixMeta` to dodge it.

### 3.3 KV transitions

```
                     T1: host_spill (d2h copy, free blocks)
   Resident ─────────────────────────────────────────────┐
   Backed   ─────────────────────────────────────────────┤
      ▲                                                  ▼
      │  T2: restore_from_host (h2d scatter into fresh blocks)
      └──────────────────────────────  HostResident ──────┐
                                            │             │ T3: host_demote
                    (host blob dropped,     │             │     (SKIPPED if pinned)
                     kv_disk_id survives)   └────────► OnDisk
                                                          │
                     T5: restore_from_disk (existing)      ▼
                                                       Resident
```

| # | Transition | Trigger | Cost |
|---|---|---|---|
| T1 | `Resident`/`Backed` → `HostResident` | device-pool pressure (`alloc_n_with_evict`, `laiath/crates/laiath-cache/src/cache.rs:649-691`) or explicit `demote_session` | d2h + `BlockPool` free |
| T2 | `HostResident` → `Resident` | radix hit (§6), **independent of pin state** | h2d + block alloc |
| T3 | `HostResident` → `OnDisk` | **host** budget pressure (§5.2); **vetoed while pinned** (§5.3) | SSD write, or **free** if INV-H2 holds |
| T4 | `HostResident` → gone | entry reclaim / tombstone | host release hook |
| T5 | `OnDisk` → `Resident` | existing (`state.rs:1267`) | unchanged |

**Deliberately excluded:** `OnDisk → HostResident` (SSD→host promotion with no hit). Pure speculation with no demand signal; would double miss-path I/O. Noted in §10.

### 3.4 GDN has no `Tier` field — its host tier is a third parallel vec (NEW in Rev 2)

This is the structural correction OQ-6 forces. **`PrefixMeta.tier` is the KV tier only.** GDN residency is not a tier at all — it is expressed by *presence in two sparse parallel vectors*:

- `gdn_slot_ids: Vec<(pos, GdnSlotId)>` (`radix.rs:271-282`) — resident snapshots, one entry per `snapshot_interval`-aligned position.
- `gdn_disk_ids: Vec<(pos, DiskId)>` (`radix.rs:285-289`) — snapshots spilled to NVMe, *"Task 2 records a pair here when `evict_one_gdn_from_chain` spills a cold snapshot; `match_prefix` restores from it."*

So the GDN host tier is **`gdn_host_ids: Vec<(pos, HostBlobId)>`** — a third parallel vec, per-position, with **no new `Tier` variant and no change to `PrefixMeta.tier`.** Consequences the implementer must hold:

> **INV-G1** Per-position exclusivity: for a given `pos`, the snapshot is resident (`gdn_slot_ids`) **or** host (`gdn_host_ids`) **or** disk (`gdn_disk_ids`) — never simultaneously resident and host. (Host and disk may coexist, mirroring INV-H2: a host-spilled snapshot whose disk copy already exists is a free metadata flip on host→SSD.)
> **INV-G2** `mamba_lru` membership is unaffected in mechanism. The `in_chain` flag is maintained as *"entry present with non-empty `gdn_slot_ids`"* (`radix.rs:344-348`). A host spill removes the `(pos, slot)` pair exactly as a disk spill does, so chain membership follows automatically — **do not add a separate unlink path.**
> **INV-G3** `gdn_host_ids` needs the **same dedup discipline** `gdn_disk_ids` has. The `swa_window_ids` doc contrasts itself against this explicitly (`radix.rs:313-320`: *"No dedup logic is needed here (unlike `gdn_disk_ids`' dedup): this field is non-owning, so duplicate/stale entries can't cause an over-release the way GDN's slot-id forwarding can"*). `gdn_host_ids` **is** owning → it needs the dedup.
> **INV-G4** Non-durable, like INV-H3: `gdn_host_ids` must never reach `ManifestNodeCallback`, whose signature already carries `gdn_disk_ids` (`radix.rs:846-852`).

**Why GDN is the *easier* half, despite doubling the surface:** GDN snapshots are **fixed-size** (`DiskKind::GdnSnapshot` — *"GDN recurrent + conv snapshot (30-layer f32, fixed 62.8 MB)"*, `laiath/crates/laiath-engine-base/src/model/disk_backing.rs:57-58`), and the restore is a pure host→slot copy with **no block allocation at all**: `store.restore(id, GdnSnapshot)` → `pool.write_host_into_slot(&bytes, Some(tree))` → fresh `GdnSlotId` (`state.rs:1060-1100`, plus the unrecorded variant at `:1158-1200`). Swapping the byte source for a host blob is a ~3-line change per variant. No size-solve, no scatter geometry, no MTP aliasing, no SWA windowing.

---

## 4. `HostBlobStore` — host-RAM store design

### 4.1 The `expert_host_pool.rs` allocator is NOT reusable — and this is load-bearing

`HostSoaPool` (`laiath/crates/laiath-engine-base/src/model/expert_host_pool.rs:522-594`) allocates each slot with `laiath_kernels::gpu::raw_malloc_device` (import at `expert_host_pool.rs:9`; slot-size rationale at `:531-540`). Following that through: `raw_malloc_device` (`laiath/crates/laiath-kernels/src/gpu.rs:1481-1505`) → `laiath_gpu_malloc_device` → **`sycl::malloc_shared`** (`laiath/crates/laiath-kernels/sycl/gpu_runtime.cpp:367-379`, whose own comment reads *"Default allocator: malloc_shared on UMA iGPUs"*). `HostSoaPool`'s `unsafe impl Send` comment confirms the intent (`expert_host_pool.rs:586-594`): *"raw USM pointers (`sycl::malloc_shared` on this UMA iGPU)"*, and the module header's *"GPU kernel reads USM pointers directly — zero H2D copy"* is only true because of that.

**Consequence:** the shipped MoE "host tier" is a **shared-USM tier on a UMA box**, not a host-DRAM tier on a dGPU. On `DiscreteVRAM`, shared USM is migratable — first device touch can migrate the page into VRAM, which is exactly what the KV-pool allocation change just eliminated. **Copying that allocator would re-introduce that bug one layer up.** This is the single most important "don't just copy the precedent" finding in this document.

Use the already-existing pinned-host primitive: **`HostBuffer`** (`laiath/crates/laiath-kernels/src/gpu.rs:1538-1592`) → `laiath_gpu_malloc_host` → `sycl::malloc_host` (`gpu_runtime.cpp:846-850`) — host-resident, GPU-DMA-addressable, non-migrating, already segregated in accounting via `vram_tracker::record_host_pinned_alloc` (`gpu.rs:1560`, deliberately outside the 6 device-USM tag buckets), already carrying `async_copy_to_device` (`gpu.rs:1578-1588`) for T2. For T1, `raw_memcpy_h2d_copy_queue` (used by `expert_cache.rs:738`, `:823`) is the existing dedicated-copy-queue precedent; `laiath_gpu_memcpy_d2h` is the d2h side already used by `slices_to_owned_host` (`shared_kv_backing.rs:243-265`).

### 4.2 What IS reusable from the precedent

| From `expert_host_pool.rs` / `expert_cache.rs` | Verdict |
|---|---|
| Byte budget computed once at construction and **logged** (`expert_host_pool.rs:645-651`) | **Reuse the pattern.** One up-front "this is the cap and what it costs" line is the cheapest operability win available. |
| Fixed-size slot recycling + `free_list: Mutex<VecDeque>` (`:545-552`) | **Drop** (§4.5). |
| `key_to_slot: HashMap<(layer, expert), idx>` (`:544`) | **Reshape** to `HashMap<u64, HostBlob>` — keyed by radix-issued id, not a finite static coordinate space. |
| Private LRU / LFRU scoring inside the pool (`score_occupied_for_evict`) | **Drop.** Radix owns eviction policy (`eviction_policy.rs`); a second private LRU invisible to that policy is precisely the defect `session-aware-cache-lifecycle.md` §3.7 indicts `SwaWindowStager` for (*"its own private LRU that no policy in this document can see"*). The host store is a **dumb byte bucket**; radix picks victims. |
| Background evict thread + backpressure skip (`:1430-1440`) | **Defer** until T3 is measured on a latency-critical path. |
| Predictive prefetch + reserve slots (`:553-563`) | **Out of scope** — that is the rejected `OnDisk → HostResident` speculation. |
| `ExpertCache`'s async H2D on the copy queue (`expert_cache.rs:738`, `:823`) | **Reuse directly** for T2. |

### 4.3 What is KV/GDN-shaped different

1. **Three blob kinds, one store.** Now that GDN and SWA windows are in scope, the store holds three payload shapes with different size laws and different restore targets. It needs a **kind tag**, mirroring `DiskKind` (`disk_backing.rs:56-95`) — and for the same reason `DiskBackingStore::restore(id, want_kind)` takes a wanted kind (`disk_backing.rs:1523`): **cross-kind feed must be impossible.** Hence the rename `HostKvStore` → **`HostBlobStore`**.
2. **Variable size (KV) vs fixed (GDN).** A KV blob is `Σ_layers n_blocks × page_size × kv_stride × 2 × sizeof(u16)` with per-layer geometry (`shared_kv_backing.rs`'s `block_words_for(r)`, `is_swa_layer(r)`; per-layer block counts at `state.rs:1360-1375`) — Q3.8-27B is **4 MiB/block** vs Gemma4 **1.25 MiB/block** (`session-aware-cache-lifecycle.md` §2.6), so a 32K Q3.8 entry is ~2 GB in one blob. GDN is a flat fixed 62.8 MB. **Consequence: the store budgets in BYTES, never in slots.**
3. **Payload bytes identical to the disk tier — the highest-leverage reuse decision in the design.** Each host blob must be **byte-identical to the corresponding `DiskKind` payload** already produced by `gather_blocks_to_host_with_mtp` / `gather_blocks_to_host_window` / `gather_window_slices_swa_only` (`laiath/crates/laiath-engine-base/src/lib.rs:2568-2650`) and by the GDN spill closure (`lib.rs:2502-2520`). Then: (a) T1 reuses the existing gather verbatim, (b) T2 reuses the existing scatter verbatim, (c) T3 is a straight `enqueue_spill` of bytes already in hand, (d) the `blocks_in_payload_window` / `combined_blocks_in_payload` size-solve that makes KV restore corruption-proof (`state.rs:1319-1341`) applies unchanged.
4. **No content-address dedup in v1.** `DiskBackingStore` dedups by content-addressed path with refcounts (`disk_backing.rs:1272-1278`). Skip it (radix entries are prefix-deduped upstream), but keep the `HostBlobId → blob` indirection so it can be added later without touching radix.
5. **Single-owner ownership.** `kv_host_id` / each `gdn_host_ids` pair is owned by exactly one `PrefixEntry`; release must fire on **every** reclaim path including `reclaim_empty_tombstones` — the path `DiskReleaseCallback`'s own doc flags as historically missed (`radix.rs:788-791`).

### 4.4 Proposed shape (L4, `laiath-engine-base`)

```
laiath-engine-base/src/model/host_blob_store.rs   (NEW)

/// Mirrors `DiskKind` (disk_backing.rs:56-95) one-for-one so a host blob can
/// never be fed to a restore expecting a different shape.
pub enum HostBlobKind { KvObject, KvSwaWindow, GdnSnapshot }

pub struct HostBlobStore {
    budget_bytes: usize,                     // pre-flight cap, §5
    used_bytes: AtomicUsize,
    blobs: Mutex<HashMap<u64, HostBlob>>,    // id -> { kind, pinned buf, len }
    next_id: AtomicU64,
}
// store(kind, &[u8]) -> Option<u64>   // None = budget refused (§5.1); never allocate-and-hope
// fetch(id, want_kind) -> Option<&[u8]>          // kind mismatch => None (mirrors DiskBackingStore::restore)
// copy_to_device(id, want_kind, dst, ..)         // optional: skips the host bounce for T2
// release(id)
// used_bytes() / budget_bytes()                  // read by the host-pressure trigger, §5.2
```

Deliberately mirrors `DiskBackingStore`'s public surface (`disk_backing.rs:1265`, `:1490`, `:1523`) so the two tiers are interchangeable from the hook bodies' point of view.

### 4.5 Why not a fixed-slot pool for GDN, given it would fit

GDN's fixed 62.8 MB blobs *would* suit `expert_host_pool.rs`'s slot recycling. We still use one byte-budgeted map for all three kinds, because two stores would mean **two budgets, two pressure signals, and two release-hook wirings** for one feature — and the shared budget is precisely what lets KV and GDN compete for host RAM under a single policy (§7.3). Slot recycling exists in the MoE pool to dodge malloc churn at dtype boundaries (`expert_host_pool.rs:531-540`); with pinned allocations sized per blob and a fixed GDN size, that churn is a non-issue. Revisit only if pinned-alloc churn shows up in a profile (§10 R2).

---

## 5. Pre-flight host budget, pressure signal, and pin semantics

### 5.1 Refuse-to-allocate, and gate on topology

`session-aware-cache-lifecycle.md` §2.5 point 2 is the governing hazard:

> *"On UMA the over-commit failure mode is silent corruption, not `OOM`. The backend does NOT fail an over-commit: it succeeds the alloc then corrupts adjacent allocations via bad page migration"* (`weights.rs:4797-4801`, issue #579 item 3).

Rules, in priority order:

1. **`PlatformKind::IntegratedUMA` ⇒ host tier OFF, unconditionally, non-overridable.** Same physical DRAM as the device budget, zero PCIe hop to amortize, plus the corruption hazard. Read via the *same* `gpu.platform_kind()` call `kv_alloc` uses (`shared_kv_backing.rs:201-206`); construct `HostBlobStore` as `None` otherwise. This removes the largest landmine of the original request rather than defending against it, and matches `session-aware-cache-lifecycle.md` §1.2's original *"gated behind discrete-GPU hardware detection"* framing.
2. **Fixed byte budget set at construction; never grown at runtime.** `store()` returns `None` when `used + len > budget`. `None` means the T1 hook **declines** — already a first-class, tested outcome on the spill path (`KvSpillCallback` returning `None` ⇒ *"cache falls back to drop"*, `radix.rs:822-826`; `GdnSpillCallback` returning fewer pairs than offered ⇒ same, `radix.rs:772-786`). **No new failure mode is introduced.**
3. **Also pre-flight against real free host RAM at startup.** **Gap: no such probe exists** — `grep` for `available_memory` / `MemAvailable` / `GlobalMemoryStatusEx` / `sysinfo` across `laiath/crates` returns nothing. Needs a small new platform primitive (`/proc/meminfo:MemAvailable` on Linux, `GlobalMemoryStatusEx` on Windows) sited beside the existing device-memory queries in `laiath-kernels/src/gpu.rs`. Refuse to construct the store (log + run 2-tier) if `budget > k × available`; `k` is a documented placeholder (§10 OQ-A).
4. **Never allocate the full budget up front.** Grow blob-by-blob under the cap so the pinned footprint tracks real occupancy.

### 5.2 A separate pressure signal

§2.5 point 1: *"On no configuration does a host-RAM cache create device-pool pressure… folding a host-resident cache into radix's pressure-driven eviction — which is triggered by `PoolExhausted` on the device `BlockPool` — would be reacting to the wrong signal."*

The device ladder is driven by `MemoryError::PoolExhausted` in `alloc_n_with_evict` (`cache.rs:655-691`) and by the proactive `enforce_kv_reserve` (`cache.rs:713+`); the GDN ladder by `GdnStatePool` pressure inside `write_host_into_slot` and `evict_one_gdn_from_chain` (`radix.rs:4766+`). A host-resident KV entry holds **zero** device blocks (INV-H1) and a host-spilled GDN snapshot holds **zero** GDN slots (INV-G1/G2), so neither can ever surface as a victim of those signals, and neither may be scored against them.

**Design:** T3 (and its GDN analogue) triggers **at host-store admission time**. `store()` returning `None` is the signal; the L4 closure asks radix to demote the coldest *host-resident* object to disk and retries once. Radix needs **two new selectors**, not a new eviction engine:

```
RadixTree::demote_coldest_host_kv_to_disk()  -> bool
RadixTree::demote_coldest_host_gdn_to_disk() -> bool
```

Each walks host-resident candidates, scores them through the **existing** injected policy (`kv_evict_policy` at `radix.rs:1044`, consulted at `:5069`; the GDN policy consulted from `evict_one_gdn_from_chain`), and performs the demote. One policy object keeps owning all eviction decisions (the D5 principle) while the two *triggers* stay strictly separate. **`enforce_kv_reserve` must keep using only the device signal** — a proactive host-side reserve is out of scope for v1.

### 5.3 Pin semantics (RESOLVED — pin ≠ device-resident)

A pin means *"keep this somewhere in the fast hierarchy, protected from SSD eviction."* It does **not** mean "specifically device-resident." A pinned entry may be `Resident` or `HostResident`, and T1/T2 movement between those two does not violate the pin. What the pin forbids is **T3** (`HostResident → OnDisk`) while pinned.

Three edits, and each has an exact existing counterpart to mirror:

**(a) `pin_with_ttl`'s F3 gate must become tier-agnostic across `{Resident, HostResident}`.** Today (`radix.rs:6189-6191`):

```rust
// F3: a pin is a GPU-residency guarantee (design doc §3.2/§1.1) —
// reject non-Resident entries before touching any pin state. ...
if entry.meta.tier != Tier::Resident { return PinOutcome::NotResident; }
```

Becomes `if !matches!(entry.meta.tier, Tier::Resident | Tier::HostResident)`. **The comment must be rewritten too** — the stated rationale ("a pin is a GPU-residency guarantee") is now false and would mislead the next reader. Note the *second* half of that comment is a real constraint that survives: F3 also *"closes the zero-byte-entry free-pin gap: non-Resident entries … have `byte_size() == 0`, which would otherwise sneak past any configured budget."* Admitting `HostResident` re-opens that gap **unless `PrefixMeta.host_bytes` exists and is counted in `byte_size()`** — which is exactly why §3.2 adds it. These two edits ship together or not at all.

`PinOutcome::NotResident` keeps its name and now means "neither device- nor host-resident" (i.e. `OnDisk`/`Restoring`/absent). Also note `pin_with_ttl`'s F2 self-healing re-assert (`radix.rs:6203-6217`): entry-rewrite sites reset `meta.pinned` to `PIN_NONE`, so **T1 and T2 both rewrite the entry and will silently drop the pin bit.** This is the same pre-existing defect `is_evictable`'s TODO(D2) item 2 describes (`radix.rs:433-438`: *"The pin state does not survive a demote… one demote silently downgrades"*). For a *pinned-then-T1'd* entry this now matters in production, not just in theory. **Minimum fix: carry `meta.pinned` through the T1/T2 entry rewrites** (a one-line `..PrefixMeta::copy_of` override choice at each new construction site) — do not rely on the caller re-pinning.

**(b) T3 must veto pinned candidates.** The pattern to match is `demote_path_kv_to_disk` (`radix.rs:3141-3175`), which does a cheap advisory pre-check:

```rust
let is_pinned = { let n = node.read().unwrap();
    n.entry.as_ref().is_some_and(|e| e.meta.is_gpu_pinned()) };
if is_pinned { return DemoteOutcome::Pinned; }
```

…and then relies on each core **re-checking the pin bit under its own write lock** immediately before the entry swap, because the advisory check is deliberately racy across a window that *"can span an entire NVMe write"* (F-2/F-4, `radix.rs:3147-3170`; the internal-node core re-checks only the pin bit, at `radix.rs:3867`). **T3 inherits both halves verbatim**: advisory pre-check for the specific `Pinned` outcome, plus an under-write-lock re-check before the swap. For the passive path, `is_evictable()` (`radix.rs:438-443`, `ref_count == 0 && !is_gpu_pinned()`) already vetoes `PIN_GPU_RESIDENT`, so a T3 selector built on the existing candidate-collection helpers inherits the veto for free — **confirm by reading, don't assume**, since `is_evictable`'s TODO(D2) documents specific paths (`remove_leaf_inline`, `evict_one_gdn_from_chain`'s fallback) that reach a **delete** with no policy check in between.

**(c) T1 is explicitly NOT vetoed by a pin.** `is_evictable()`'s doc already establishes the principle for demotes (`radix.rs:405-409`): *"`PIN_NO_DELETE` is deliberately evictable here, because every demote outcome … keeps the node and its KV while giving up GPU residency."* Under the new pin semantics, `PIN_GPU_RESIDENT` gets the same treatment **for T1 specifically** (host is still the fast hierarchy), while remaining an absolute veto on T3 and on all delete paths. **This is a genuine semantic change to `PIN_GPU_RESIDENT`, not just a new tier**, and it must be written into the `is_evictable` doc block and the constant's own comment (`radix.rs:106-108`) — otherwise the next reader will read `PIN_GPU_RESIDENT` literally and treat T1-on-a-pinned-entry as a bug. Consider whether the constant deserves renaming; §10 OQ-B.

---

## 6. Copy-before-use — the highest-risk item, and why it collapses

Original request: *"everything downstream of `PrefixEntry.block_refs` assumes a KV block is reachable via ONE GPU-visible pointer space… there is currently no 'this block needs a PCIe copy first' concept anywhere."*

**The first half is true; the conclusion does not follow.** The codebase already solves this for the SSD tier, three separate times (KV objects, SWA windows, GDN snapshots), and it solves it *without* any such concept — by restoring **eagerly at match time, before the forward pass.** The host tier adds a byte source to each of those three seams and nothing else.

### 6.1 Seam 1 — KV objects

`restore_kv_on_hit_and_rematch` (`laiath/crates/laiath-engine/src/state.rs:2025-2056`):

```rust
let needs = result.entry.as_ref()
    .is_some_and(|e| e.meta.tier == laiath_cache::radix::Tier::OnDisk);
if !needs { return result; }
...
if restore_kv_entry_from_disk(state, tree, &result, &entry) {
    tree.unlock(&result);
    tree.match_prefix_and_lock(tokens)   // re-match: caller sees a RESIDENT entry
} else { result }
```

Four properties make this the right seam, all already holding:

1. **Entry-granular.** `restore_kv_entry_from_disk` (`state.rs:1267`) restores the whole entry: solves `n_blocks` from payload size (`:1319-1341`), allocates fresh blocks via `alloc_n_with_evict` (`:1421-1425`), scatters, then atomically swaps in a new `PrefixEntry` with `tier: Tier::Resident` under the node write lock (`radix.rs:4714-4765`).
2. **Strictly before the forward pass** — upstream of block-table construction, so nothing in `laiath-runtime` or `forward.rs` ever observes a non-device-resident block.
3. **`match_prefix_and_lock` re-runs after restore**, so the caller's `MatchResult` is post-restore by construction. No caller learns about tiers.
4. **Failure degrades to cold prefill, already documented:** *"On restore failure the OnDisk entry stays → reuse sees empty `block_refs` → cold prefill (safe fallback)"* (`state.rs:2020-2023`). This is INV-H1's payoff — a host entry that fails to restore behaves exactly like a failed disk restore.

**The change:**

```rust
let needs = matches!(tier, Tier::OnDisk | Tier::HostResident);
...
let restored = match tier {
    Tier::OnDisk       => restore_kv_entry_from_disk(state, tree, &result, &entry),
    Tier::HostResident => restore_kv_entry_from_host(state, tree, &result, &entry),
    _ => false,
};
```

`restore_kv_entry_from_host` differs from `restore_kv_entry_from_disk` in **one line**: the payload source becomes `HostBlobStore::fetch(id, HostBlobKind::KvObject)` instead of `store.restore(disk_id.0, DiskKind::KvObject)` (`state.rs:1298`). Because §4.3(3) mandates byte-identical payloads, the whole size-solve + SWA slicing + block-alloc + scatter + tier-swap body is shared. **Implementation directive: extract the shared tail into one helper taking `payload: &[u8]` and a source-tier discriminant; do NOT copy-paste** — a divergent second copy of that size-solve is a corruption vector.

### 6.2 T2 is pin-independent — confirmed, not assumed

The user asked whether the new pin semantics change the T2 seam. **They do not, and here is the positive evidence rather than an assertion:**

- The `needs` predicate above reads **only `meta.tier`**; `meta.pinned` is never consulted on this path. Restore fires for any host-resident entry that is matched, pinned or not.
- Restore **allocates** device blocks (`alloc_n_with_evict`, `state.rs:1421`) rather than reclaiming them, so it never consults `is_evictable()` on the entry being restored and cannot be vetoed by its pin bit.
- The pin is a protection against *demotion*, and T2 moves in the *promotion* direction, so there is no pin check to add.
- One real interaction, already covered by §5.3(a): the entry-swap at `radix.rs:4714-4765` builds a fresh `PrefixEntry`, and the F2 note (`radix.rs:6203-6217`) says such rewrites reset `meta.pinned` to `PIN_NONE`. So T2 on a **pinned** host entry would silently unpin it — fixed by carrying `meta.pinned` through the rewrite. That is a pin-lifetime bug, not a seam-design change.

Net: the "restore-then-serve, no pin required" model needs **zero** structural change to §6.1; it adds exactly one field to preserve across two entry rewrites.

### 6.3 Audit list — sites that may carry a tier assumption

The risk is not a mis-dereferenced pointer; it is **a site testing `tier == OnDisk` as a proxy for "not device-resident", or `tier == Resident` as a proxy for "pinnable/usable", that silently mishandles the 5th variant.** From `grep -n "Tier::" radix.rs`:

| Site | Current test | Required treatment |
|---|---|---|
| `radix.rs:1407` | `matches!(tier, Some(Tier::OnDisk))` → `ondisk_routers` | Count host-resident **separately** (observability; must not be lumped in). |
| `radix.rs:2403`, `:3311`, `:3775`, `:4114`, `:4251` | `tier == Resident \|\| tier == Backed` (spill/demote/backup eligibility) | **Correct as-is** — host-resident holds no device blocks, so it must stay excluded. Verify each by reading. |
| `radix.rs:3750-3763`, `:5736-5747` | `Tier::Backed` ⇒ "KV already on disk, blocks freeable without spill" | Must **NOT** be extended to `HostResident` — host RAM is not durable (INV-H3). |
| `radix.rs:4716` | `if entry.meta.tier != Tier::OnDisk { return None }` in the restore tier-swap | Needs a host sibling, or parameterize the accepted source tier. |
| **`radix.rs:6189-6191`** | `if entry.meta.tier != Tier::Resident` in `pin_with_ttl` | **§5.3(a)** — admit `HostResident`, rewrite the stale rationale comment, and land `host_bytes` in the same commit. |
| `radix.rs:3170`, `:3867`, `:438-443` | pin veto (advisory + under-write-lock re-check + `is_evictable`) | **§5.3(b)/(c)** — T3 inherits the veto; T1 deliberately does not; document the `PIN_GPU_RESIDENT` semantic change. |
| `radix.rs:2691`, `:8269` | `reinsert_ondisk` sets `Tier::OnDisk` | Unchanged; must never emit `HostResident` (INV-H3). |
| `radix.rs:1428+`, `:846-852` | `ManifestNodeCallback` fires on "becomes `tier=OnDisk`" | Must **not** fire for T1, and must not carry `gdn_host_ids` (INV-G4). A manifest claiming host membership rehydrates a dangling entry after restart. |
| `state.rs:2052`, `:11766` | The two KV restore call sites | §6.1. |
| `state.rs:1060-1100`, `:1158-1200` | The two GDN restore variants | §6.6. |
| `state.rs:1660-1700`, `:1770-1812` | SWA eligibility gate + window-bytes resolver | §6.5. |

### 6.4 Traps carried over from the disk tier (each already cost someone a bug)

- **`ref_count` must start at 0** in the swapped-in entry, NOT be copied from the old — `radix.rs:4735-4746` documents the resulting BlockPool-exhaustion/503 incident in full (*"ref_count stuck ≥1 → `is_evictable()` forever false → restored blocks never reclaimable → 503 on long multi-turn offload replays"*). The host path inherits this verbatim. The GDN restore has the same note at `radix.rs:4582`.
- **`meta.pinned` must be carried through** the T1/T2 rewrites (§5.3(a)) — the opposite discipline from `ref_count`. Getting these two backwards in the same struct literal is the most likely single implementation error in this change.
- **`mtp_block_refs` rebuilt from the FRESH `block_refs[0]`** (ADR-12 index-aliasing), `radix.rs:4723-4728`.
- **`swa_window_ids` handling on restore** — cleared today (`radix.rs:4757-4759`) because a device-resident entry has no window object. See §6.5 for the host case.
- **Byte accounting symmetric** (`radix.rs:4762-4764`), and **host bytes tracked separately** from device `kv_bytes` (§3.2) — otherwise §5's host budget and the device budget silently merge.
- **Lock discipline:** `demote_path_kv_to_disk`'s caller contract (`radix.rs:3119-3133`) — MUST NOT be called with the coordinator mutex held (the `block_release` hook re-enters it → deadlock on `std::sync::Mutex`) and MAY BLOCK for the duration of a write. Every host-tier verb that frees blocks inherits **both** clauses; a multi-GB d2h is not fast.
- **`gdn_host_ids` dedup** (INV-G3) — `gdn_disk_ids` has dedup logic precisely because slot-id forwarding can over-release; the host vec is owning and needs the same.

### 6.5 Seam 2 — SWA-window entries (OQ-5 RESOLVED: supported)

Rev 1 proposed declining host spill for entries with non-empty `swa_window_ids`. **Removed.** Here is the real handling, and the shape of the code makes it easier than Rev 1 assumed — **because a host-RAM SWA window tier already exists.**

**What the code actually does today.** The SWA window is *not* restored through the KV-object seam at all. It has its own two-source resolver, `swa_window_bytes_for_entry` (`state.rs:1770-1812`), returning a `SwaWindowBytes` enum (`state.rs:1694-1700`) with two arms:

- **`Resident(Arc<Vec<u8>>)`** — from the host-RAM `SwaWindowStager` (`state.rs:1666-1670`, `stager.get_for_reuse(node_path)`). **This is already a host-RAM tier for SWA windows**, just a private, fixed-`cap`, non-offload-config-only one (constructed mutually exclusively with offload, `swa_snapshot.rs:52-92`).
- **`Disk(Vec<u8>)`** — `store.restore(disk_id.0, DiskKind::KvSwaWindow)` (`state.rs:1804`).

Both feed `scatter_swa_window` (`state.rs:1840+`), which scatters into the session's **SWA ring slots**, not into `BlockPool` blocks. There is a matching presence-only eligibility gate, `gemma4_swa_reuse_eligible` (`state.rs:1647-1692`), that checks both sources *before* a `snap_pos` is accepted, so a hit with no usable window source falls to cold prefill instead of replaying over wrong ring residue (the Gemma4 SWA reuse-eligibility change).

**Design — add a third arm, don't invent a mechanism:**

1. **`HostBlobKind::KvSwaWindow`** is a distinct kind in the store (§4.4), exactly as `DiskKind::KvSwaWindow = 2` is distinct from `KvObject = 1` (`disk_backing.rs:63-71`). `fetch(id, want_kind)` rejects a mismatch, mirroring `store.restore(id, want_kind)`. **Answering the question directly: yes, `HostBlobId` needs a kind tag — and it must live on the blob in the store (checked at fetch), not only in the field that names it**, because the three restore seams are physically different (BlockPool scatter vs SWA ring scatter vs GDN slot write) and a cross-fed blob would be a well-formed restore of the wrong bytes.
2. **`SwaWindowBytes` gains a `Host` arm**, and `swa_window_bytes_for_entry` gains a lookup between the stager and the disk arms. The enum exists precisely to let the caller borrow either ownership shape as `&[u8]` without cloning up to 200 MiB (`state.rs:1694-1700`) — the host arm fits that contract unchanged.
3. **`gemma4_swa_reuse_eligible` gains the matching presence check.** This is a **hard requirement, not symmetry for its own sake**: the gate and the resolver must agree on which sources exist, or a hit passes eligibility and then fails to find bytes (or vice versa — silently refusing reusable prefixes).
4. **Boundary keying must be preserved exactly.** This is the trap. The window object is resolved at the **boundary node path** via `swa_window_disk_id_at_boundary(state, node_path)` → `tree.kv_disk_id_at(node_path)` (`state.rs:1816-1830`), **not** via the matched entry's `kv_disk_id`. The comment at `state.rs:1776-1793` documents a real corruption incident from getting this wrong: every boundary's object has the **same payload size**, so *"`scatter_swa_window`'s size guard cannot discriminate, and the kind/model-tag/token/crc verification all pass on that legitimately-written-but-WRONG-boundary object: a well-formed restore of the wrong KV, i.e. silently corrupted output from the first generated token."* ⇒ the host path needs a **`tree.kv_host_id_at(node_path)`** sibling of `kv_disk_id_at`, and must resolve at the boundary. **A kind tag cannot save you here** — both candidates are the right kind. Boundary keying is the only defense.
5. **INV-SW-1 extends by analogy, not by reuse.** Today (`radix.rs:296-320`): non-empty `swa_window_ids` ⇒ `kv_disk_id` names a `KvSwaWindow` object, one direction only, and `swa_window_ids` is explicitly a **non-owning LOCATOR** (*"releasing the underlying disk object remains `kv_disk_id`'s job entirely"*). So for the host tier: a host-spilled window entry has `kv_host_id` naming a `HostBlobKind::KvSwaWindow` blob, and **`swa_window_ids` (a `Vec<(pos, SwaWindowId)>` whose value is a `DiskId.0`) must NOT be overloaded to carry a `HostBlobId`** — the two id spaces are unrelated and `SwaWindowId::disk_id()` (`radix.rs:29-33`) would hand a host id to the disk store. Either add a parallel non-owning `swa_host_window_ids`, or — **preferred, simpler** — rely on `kv_host_id` + the blob's kind tag and derive window-ness from the kind, since INV-SW-1's index exists only because the disk branch *"previously had no independent index"* (`radix.rs:20-27`) and the host store's kind tag supplies that index natively. **This is the one place where "mirror the disk tier" is the wrong instinct.**
6. **T1 for a window entry spills the window payload, not an FA-full blob.** The producer already exists and is already kind-tagged per-invocation: `gather_window_slices_swa_only` under the `swa_window_only` argument of `KvSpillCallback` (`radix.rs:812-826`, closure body at `lib.rs:2594-2650`) — the argument that G-NEW-O converted *from* a process-global `AtomicBool` precisely because a concurrent spill could mis-tag its object. The host spill hook must carry the same per-invocation flag for the same reason.
7. **`is_shared` still matters on the T1 gather.** The zero-copy window path hands live ring USM to a writer; on dGPU it must go through `slices_to_owned_host` first (`lib.rs:2604-2612`, `shared_kv_backing.rs:243-265`). Since the host tier is dGPU-only (§5.1), **the host spill path always takes the owned-copy branch** — a simplification, and one the implementer should assert rather than discover.

**Scope correction:** with SWA windows supported, this is **not** a "mostly Qwen-family" feature. Gemma4's radix-governed FA bytes are only ~9% of its KV (`session-aware-cache-lifecycle.md` §2.6), but the SWA window blobs are exactly what its reuse path depends on, and giving them a *policy-visible, budgeted* host tier also addresses the §3.7 complaint that `SwaWindowStager`'s private fixed-`cap` LRU is invisible to every eviction policy. **Non-goal to state explicitly:** this does not merge or replace `SwaWindowStager`; D6 stands. The host tier is a third source for the offload config, not a rewrite of the non-offload config.

### 6.6 Seam 3 — GDN snapshots (OQ-6 RESOLVED: included)

The simplest of the three. Today, `restore_gdn_snapshot_from_disk` (`state.rs:1060-1100`) and its sibling `restore_gdn_snapshot_from_disk_unrecorded` (`state.rs:1158-1200`) both do:

```rust
let disk_id = entry.gdn_disk_ids.iter().find(|(p, _)| *p == snap_pos).map(|(_, d)| *d)?;
let bytes = store.restore(disk_id.0, DiskKind::GdnSnapshot)?;
let slot  = pool.write_host_into_slot(&bytes, Some(tree))?;   // or None, unrecorded
```

**The change:** look in `gdn_host_ids` first (host is faster), fall back to `gdn_disk_ids`; the byte source becomes `HostBlobStore::fetch(id, HostBlobKind::GdnSnapshot)`. Everything downstream — `write_host_into_slot`, the caller's `fork_from`, the returned-slot ownership contract (*"the returned slot is owned by the caller; `from_radix_hit` installs it into `gc.live_gdn_slot`; `GpuSessionCache::Drop` `dec_ref`s it exactly once"*, `state.rs:1150-1157`) — is **unchanged**, because the restore already goes through a host byte buffer. There is no size-solve, no scatter geometry, no block allocation, no MTP aliasing. Both variants need the edit; **the unrecorded variant is easy to miss.**

On the spill side, `GdnSpillCallback` (`radix.rs:772-786`) already has exactly the right shape — `Fn(&[GdnSlotId], &[TokenId], &[usize]) -> Vec<(usize, DiskId)>`, where *"an empty return means L4 declined (writer backpressure / disabled) and the cache falls back to drop."* The host sibling returns `Vec<(usize, HostBlobId)>` with identical decline semantics, and the partial-acceptance property is a free budget mechanism: **under host pressure the closure can accept some positions and decline others**, and the cache already handles that.

Also note: the L4 GDN spill closure (`lib.rs:2502-2520`) already produces host-side bytes before calling `enqueue_spill` — so the T1 GDN path has *no* new gather code at all, just a different sink.

---

## 7. Three-rung eviction ladder + cost model

### 7.1 Ladder

KV today: `Resident → Backed → OnDisk` (passive via `evict_one_lru_inline`, `radix.rs:5451`; explicit via `demote_path_kv_to_disk`, `radix.rs:3133`; `Backed` produced at `radix.rs:2503`, `:4271`). GDN today: resident slot → `gdn_disk_ids` (via `evict_one_gdn_from_chain` / `strip_gdn_from_node`).

Proposed, dGPU only:

```
KV :  Resident/Backed ──T1──► HostResident ──T3──► OnDisk ──► reclaim
             │                                        ▲
             └──────── existing direct demote ────────┘   (host declined / off)

GDN:  gdn_slot_ids ──G1──► gdn_host_ids ──G3──► gdn_disk_ids ──► reclaim
             │                                        ▲
             └──────── existing direct spill ─────────┘
```

**Both direct edges must be retained, not replaced.** They are taken when the host store declines (budget full), when the host tier is off (UMA), and when a kind-specific rule declines. Keeping them makes the change strictly additive and keeps every existing test meaningful.

### 7.2 The `Backed` / co-existence interaction — a free win worth naming

A `Backed` KV entry already has a durable disk copy (`radix.rs:57-65`). Demoting it to `HostResident` while keeping `kv_disk_id` (INV-H2) makes the later T3 a **pure metadata flip with no SSD write** — the "copy now / free later" decoupling that `SpillPolicy::WriteThroughSelective` (`radix.rs:868-878`, KV default `{threshold: 2}`) exists to exploit. **Prefer `Backed` entries as T1 candidates.** The same applies per-position on the GDN side under INV-G1 (host and disk may coexist), and GDN's default policy is already `WriteThrough` (`session-aware-cache-lifecycle.md` §2.1: *"GDN `WriteThrough`"*), so **most GDN snapshots already have a disk copy and G3 is nearly always free.**

### 7.3 Cost-model changes to `eviction_policy.rs`

`EvictCandidate` (`laiath/crates/laiath-cache/src/eviction_policy.rs:30-49`) is pool-agnostic and tier-blind: `{now, last_access, hit_count, depth, restored_at, pinned}`. Impls: `RawLruPolicy` (KV default, `:144-149`) and `DefaultSlruPolicy` (GDN default, `:163+`).

**One new field:**

```rust
pub struct EvictCandidate {
    ...
    /// Which tier this candidate currently occupies (KV: `PrefixMeta.tier`;
    /// GDN: synthesized from which of slot/host/disk holds `snap_pos`). Lets a
    /// policy score a device->host demote differently from a host->SSD demote.
    /// Pre-host-tier callers pass `Resident` => byte-identical scoring.
    pub tier: Tier,
}
```

Rationale for keeping it to one field: **the ladder decides the destination; the policy only ranks victims.** A bandwidth table or restore-cost estimator inside the policy would be speculative flexibility (`.claude/rules/behavioral-guidelines.md` section 2).

**Both impls now change (Rev 2):**

- **`RawLruPolicy`** — ignores `tier`, stays byte-identical. Its doc is emphatic that this is the point (`eviction_policy.rs:131-143`: *"wiring it into `pick_lru_path` doesn't change KV eviction behavior by default"*). Preserve that property; the KV-side host preference comes from the *selector* (`demote_coldest_host_kv_to_disk` only ever inspects host candidates), not from the scorer.
- **`DefaultSlruPolicy`** — now genuinely uses `tier`, because it is the **GDN pool's default** and GDN is in scope. A **demote-cost multiplier**: a host-resident candidate's onward demote is a cheap (often free, §7.2) disk write, whereas a resident candidate's is a d2h + PCIe copy, so **under equal age, prefer evicting from the host rung.** Keep it as a single named constant with the placeholder discipline the codebase already uses for untuned knobs (`radix.rs:120-122`: *"PLACEHOLDER — TODO: tune via A/B"*; `SlruConfig` fields are all env-overridable, `eviction_policy.rs:106-129`). **Do not bake 70× in** — §0.2; the constant comes from §9's measurement.
- **`restored_at` becomes genuinely load-bearing.** Its doc says *"Forward-looking field for the offload phases; `Resident`-only callers pass 0"* (`eviction_policy.rs:41-44`) and `min_residency_ticks` defaults to **0**, i.e. inert (`:121`). A third rung makes thrash materially more likely (§10 R1), so the T2/G-restore paths **must** populate `restored_at`, and `min_residency_ticks` should get a non-zero default for the GDN policy. Note `RawLruPolicy` ignores it, so **KV keeps no anti-thrash guard** — a pre-existing gap this feature makes more visible, called out in §10 R1 rather than silently fixed.

**Do not disturb** the accepted KV-exact vs GDN-windowed asymmetry (`GDN_PRIORITY_SAMPLE_WINDOW = 1`, `radix.rs:151`; rationale in `session-aware-cache-lifecycle.md` §3.5). Host-tier GDN selection inherits the windowed approximation; it does not get a new global ordering.

---

## 8. Changes — wave plan

**Wave 1 — schema, behavior-neutral, own commit.** (Mirrors how `PrefixMeta`/`swa_window_ids` landed: schema first, inert. Precedent: `radix.rs:20-22`, `session-aware-cache-lifecycle.md` §2.2.)
- `laiath-cache/src/radix.rs` — `HostBlobId` beside `DiskId:16`; `Tier::HostResident` at `:49-79`; `PrefixMeta.host_bytes` beside `:91-92` + into `byte_size():330-333` + into `copy_of():127-144`; `PrefixEntry.kv_host_id` beside `:293`; `PrefixEntry.gdn_host_ids` beside `:285-289`; the ~48 construction sites get `None` / `Vec::new()` / `0`.
- `laiath-cache/src/eviction_policy.rs` — `EvictCandidate.tier`; all mapping sites pass `Resident`.
- **Gate:** full `laiath-cache` test suite unchanged, including `pool_conservation_test.rs` and `pool_pressure_reactive_evict_test.rs`. Zero behavior delta.

**Wave 2 — `HostBlobStore` (L4), standalone and unit-testable.**
- `laiath-engine-base/src/model/host_blob_store.rs` (NEW, §4.4) on `HostBuffer` (`gpu.rs:1538-1592`), three `HostBlobKind`s, kind-checked `fetch`.
- `laiath-kernels/src/gpu.rs` — host-available-memory probe (§5.1 rule 3).
- **Gate:** unit tests for budget refusal (`store` → `None`, `used_bytes` unchanged), byte-exact round trip per kind, and **kind-mismatch rejection**.

**Wave 3 — hooks + KV spill (T1), respecting §3.3 layering.**
- `laiath-cache/src/radix.rs` — new callback types beside their disk siblings (`KvSpillCallback:826`, `GdnSpillCallback:772`, `DiskReleaseCallback:791`):
  - `KvHostSpillCallback: Box<dyn Fn(&[BlockId], &[TokenId], bool /*mtp*/, bool /*swa_window_only*/) -> Option<HostBlobId>>` — **keep the 4-arg shape**, including the per-invocation `swa_window_only` flag, for the G-NEW-O reason (`radix.rs:812-826`).
  - `HostReleaseCallback: Box<dyn Fn(&[HostBlobId])>` — covers KV, window, and GDN ids uniformly (the store knows each id's kind).
  - `set_kv_host_spill_hook` / `set_host_release_hook` beside `:1534`/`:1574`, plus **`has_kv_host_spill_hook()` mirroring `:1541`** — the single most important byte-identicality lever: every host path inert when unwired.
  - No `HostFetchCallback`: restore is driven from L5 `state.rs` (§6), same as disk restore.
  - `RadixTree::kv_host_id_at(path)` — sibling of `kv_disk_id_at`, required by §6.5(4).
- `laiath-engine-base/src/lib.rs` — closure bodies beside the existing block at `:2502-2760`. Reuse `gather_blocks_to_host_with_mtp` / `gather_blocks_to_host_window` / `gather_window_slices_swa_only` verbatim (§4.3(3)); always take the `slices_to_owned_host` branch (§6.5(7)).
- T1 demote path in radix (sibling of `demote_leaf_kv_to_disk` / `demote_internal_kv_to_disk_core`), inheriting `radix.rs:3119-3133`'s caller contract verbatim, **and not vetoed by `PIN_GPU_RESIDENT`** (§5.3(c)).
- **Layering invariant:** `laiath-cache` gains no import of `HostBlobStore` and no knowledge of pinned memory — only `HostBlobId` (`authoritative-architecture.md:234-241`).
- **SCOPING GAP (found by post-Wave-3 audit, fixed same session, 2026-09-17):**
  this wave built `demote_path_kv_to_host`/`demote_leaf_kv_to_host_core` as a
  standalone, unit-tested primitive, but never explicitly said "and make the
  REAL production eviction call sites use it" — so the mechanism landed as
  dead code from production's perspective: `cache_session_verbs.rs`'s
  `demote_session` / `drain_pending_cleanup` / `run_demote_queue_once` (the
  actual explicit-demote call sites) kept calling `demote_path_kv_to_disk`
  directly. Fixed by swapping those three call sites to
  `demote_path_kv_to_host(path, false)`, which is a safe drop-in replacement
  (falls through to the unchanged disk path when no host hook is installed —
  see that function's own doc). The passive, pressure-triggered path
  (`evict_one_lru_inline`) was deliberately left disk-only for now — see its
  doc comment for the reasoning (no inline, no-`block_release`-firing host
  core exists yet, and there is no internal-node host core at all; wiring it
  is real Wave 4/5 work, not a "wire up an existing caller" fix). **Lesson for
  Wave 5:** when GDN's host spill lands, its wave bullet below must explicitly
  say which of `evict_one_gdn_from_chain` / `strip_gdn_from_node` / any
  explicit GDN-demote verb actually gets called from production, not just that
  the hook/core exists — this is exactly the gap that recurred here.
- **F-2 (found by 3rd task-done-audit round, 2026-09-17): no production
  producer of window-only host blobs.** All current real callers of
  `demote_path_kv_to_host` pass `swa_window_only=false`; the disk tier's
  window producer (`request_backup_swa_window_forced`) has no host sibling.
  Consequence: `HostBlobKind::KvSwaWindow` is never actually stored in
  production today, so the SWA-window restore/eligibility/T3 code paths built
  in Wave 4 are all correct but currently unreachable from real traffic. This
  explicitly contradicts this ADR's own §6.5 framing that SWA-window support
  makes the host tier "not a mostly-Qwen-family feature" — that claim is
  aspirational until a host window producer exists. Wave 5 (or a Wave 5b)
  should either wire a host sibling of `request_backup_swa_window_forced`, or
  explicitly re-scope the "not Qwen-only" claim.
- **F-3 (found by 3rd task-done-audit round, 2026-09-17; RESOLVED 2026-09-18
  after a live B70 e2e run confirmed the host tier never fires under real
  serving traffic): the primary T1 trigger named in §3.3 is still unwired.**
  §3.3 names "device-pool pressure (`alloc_n_with_evict`)" as the primary T1
  trigger, but only the explicit `demote_session`-triggered path (the Wave-3
  scoping-gap fix above) was wired. The passive/pressure-triggered path
  (`evict_one_lru_inline`) was deliberately left disk-only, for a documented
  reason (calling the current non-inline host-demote function from inside
  that caller's lock would deadlock; there is also no internal-node
  host-demote core yet).
  **Fix**: added `demote_leaf_kv_to_host_inline` (`radix.rs`), a thin
  `fire_block_release=false` wrapper around the existing
  `demote_leaf_kv_to_host_core` — mirroring `demote_leaf_kv_to_disk_inline`'s
  established pattern, and exactly the drop-in addition the core's own Wave-3
  doc comment anticipated. `evict_one_lru_inline`'s leaf branch now tries it
  BEFORE the disk-tier inline demote (`.or_else(...)` chain), so real
  device-pool pressure reaches the host tier first, falling through to disk
  unchanged when the host hook is unset / the entry doesn't qualify. Verified
  by a new integration test
  (`laiath-cache/tests/radix_host_tier_pressure_test.rs`) that drives REAL
  pool pressure through `alloc_n_with_evict` (not a direct core call) and
  asserts a `Tier::HostResident` result, plus a fall-through guard proving
  disk-only behavior is unchanged when no host hook is installed.
  **The internal-node case remains open**: `evict_one_lru_inline`'s
  internal-node branch (`demote_internal_kv_to_disk_inline`) is still
  disk-only, because no internal-node host-demote core exists (only
  `demote_leaf_kv_to_host_core` does) — building one is separate, larger work
  and was explicitly out of scope for this fix.
  **RESOLVED (2026-09-18):** `demote_internal_kv_to_host_core` (`radix.rs`)
  was added as the sibling of `demote_internal_kv_to_disk_core`, mirroring
  its exact walk/eligibility/gather/write-lock-swap structure but targeting
  `Tier::HostResident`: the node SURVIVES as a host-KV router with children
  AND all GDN state (`gdn_slot_ids`/`gdn_disk_ids`/`gdn_host_ids`/`mamba_lru`
  membership) carried through completely unchanged — only the node's OWN
  entry's KV moves to host RAM. Two wrappers were added mirroring the leaf
  host core's existing switch: `demote_internal_kv_to_host_core(..,
  fire_block_release=true)` is reached (non-inline) from
  `demote_path_kv_to_host`, which now dispatches leaf-then-internal exactly
  like `demote_path_kv_to_disk` already does; `demote_internal_kv_to_host_inline`
  (`fire_block_release=false`) was wired into `evict_one_lru_inline`'s
  internal-node branch via the same `.or_else(...)` host-then-disk chain the
  leaf branch already uses, closing this gap for the real pressure path too.
  **One deliberate divergence from the disk-tier internal core, confirmed by
  reading rather than assumed (per §5.3(c)):** `demote_internal_kv_to_disk_core`
  DOES end up vetoing a pinned candidate in production — not at its
  gather-stage `locked_backed` carve-out (which lets a pinned-AND-Backed node
  through, since that carve-out only inspects `lock_ref`/tier), but at its
  write-lock re-check immediately before the swap
  (`!node.entry.as_ref().is_some_and(|e| e.meta.is_gpu_pinned())`).
  `demote_internal_kv_to_host_core` deliberately does NOT reproduce that pin
  check at either stage, mirroring `demote_leaf_kv_to_host_core`'s
  already-established T1 pin non-veto — a pin means "keep this somewhere in
  the fast hierarchy," and host RAM satisfies that as much as device
  residency does, for internal nodes exactly as for leaves. T3 and every
  delete path remain unchanged and still veto pin. Verified by a new
  integration test, `radix_host_tier_internal_node_test.rs`, covering: (a)
  the W1-wedge internal-node shape host-demotes to `Tier::HostResident` with
  children/GDN intact; (b) a `PIN_GPU_RESIDENT`-pinned, `Backed` internal
  node's T1 host-demote SUCCEEDS (proving the pin-non-veto divergence,
  including that `meta.pinned` and INV-H2's `kv_disk_id` both survive the
  swap); (c) with no host hook installed, an internal-node demote still
  falls through byte-identically to the disk tier. The pre-existing
  disk-tier internal-node tests (`radix_demote_path_test.rs`) were confirmed
  to still pass unchanged.
  **Known gap found while fixing F-3, deliberately left as-is (user
  decision, 2026-09-18): `demote_leaf_kv_to_host_core` has no spill-policy
  gate.** The disk core's `should_spill_on_evict` (`radix.rs:1469-1481`)
  declines a spill for a never-reused (`hit_count=0`) entry under
  `WriteThroughSelective`, to avoid write-amplifying cold, likely-dead
  prefixes to NVMe. The host core has no equivalent check — it attempts a
  host spill on every eligible eviction regardless of `hit_count`. Left
  intentionally: host spills are RAM-to-RAM (cheap, no disk I/O), so the
  write-amplification concern that motivates the disk-side gate doesn't
  directly apply, and a cold entry sitting in host RAM briefly before T3
  demotes it further is low-cost. Revisit if host-budget churn from cold
  entries becomes an observed problem (e.g. via `HostBlobStore::used_bytes()`
  metrics showing high turnover) — at that point, mirroring
  `should_spill_on_evict`'s gate onto the host core is the fix.

**Wave 4 — KV restore (T2) + SWA-window host source + host pressure (T3) + pin semantics.**
- `laiath-engine/src/state.rs` — extend `needs` at `:2033`; extract the shared payload→resident tail from `restore_kv_entry_from_disk:1267` and add the host entry point (§6.1); audit `:11766`; add the `SwaWindowBytes::Host` arm to `swa_window_bytes_for_entry:1770` **and** the matching arm in `gemma4_swa_reuse_eligible:1647` (§6.5).
- `laiath-cache/src/radix.rs` — host-source tier-swap (sibling of `:4714-4765`), carrying `meta.pinned` through; `demote_coldest_host_kv_to_disk` (§5.2) with the two-stage pin veto (§5.3(b)); `pin_with_ttl` F3 admits `HostResident` + comment rewrite (§5.3(a)); §6.3 audit-list edits; `PIN_GPU_RESIDENT` doc + `is_evictable` doc updated for the semantic change (§5.3(c)).
- `laiath-engine-base/src/lib.rs` — host-budget-full retry wiring.

**Wave 5 — GDN host tier.**
- `laiath-cache/src/radix.rs` — `GdnHostSpillCallback` + setter; host spill in `evict_one_gdn_from_chain` / `strip_gdn_from_node` before the disk fallback, maintaining INV-G1/G2/G3; `demote_coldest_host_gdn_to_disk`; `gdn_host_ids` excluded from `ManifestNodeCallback` (INV-G4).
- `laiath-engine/src/state.rs` — host arm in **both** `restore_gdn_snapshot_from_disk:1060` and `..._unrecorded:1158` (§6.6).
- `laiath-engine-base/src/lib.rs` — GDN host spill closure beside `set_gdn_spill_hook:2502` (no new gather needed).
- `laiath-cache/src/eviction_policy.rs` — `DefaultSlruPolicy` demote-cost multiplier + `restored_at` population + non-zero `min_residency_ticks` default (§7.3).

**IMPLEMENTATION STATUS (2026-09-18): Waves 1-5 are implemented and have passed 5 rounds of
independent `task-done-audit`, each round fixing what the prior round found:**
- Round 1 (Wave 3 alone): 3 bugs found and fixed (host-blob leak on reclaim, `total_bytes`
  double-subtract, SWA `swa_window_only` kind-safety gap).
- Round 2 (Wave 3+4 combined): 5 gaps found and fixed (G-1 through G-5) — most serious was
  G-1, a fully-implemented, unit-tested KV host-demote path with **zero production callers**
  (the mechanism existed, nothing in `cache_session_verbs.rs` called it).
- Round 3: found F-1 (a third `gdn_host_ids` leak site in `strip_gdn_from_node`, missed by
  round 2's fix) — fixed; F-2/F-3 above recorded as known, deferred gaps.
- Round 4 (Wave 5 alone): FAIL — found 2 more live host-RAM leaks (`remove_leaf`/
  `remove_leaf_inline` never releasing `gdn_host_ids`; both lost-race branches leaking
  freshly-host-spilled GDN blobs), a `total_bytes` drift bug in KV restore, a genuine INV-G1
  violation (a host-restored GDN position could end up simultaneously resident AND
  host-resident), and identified `PrefixMeta.host_bytes` as a single scalar wrongly shared
  between KV and GDN charges — all fixed. The auditor explicitly recommended consolidating
  release logic into one choke-point function (`host_ids_of_entry`) rather than continuing to
  patch leak sites piecemeal; this was done as part of the round-4 fix.
- Structural fix (post-round-4, user-directed): `PrefixMeta.host_bytes` split into
  `kv_host_bytes`/`gdn_host_bytes`, mirroring the pre-existing `kv_bytes`/`gdn_bytes` split,
  eliminating the "mixed KV+GDN charge on one entry" bug class at the root rather than
  continuing to patch individual call sites (two more instances of the same bug class had been
  found — in `demote_leaf_kv_to_host_core` and `demote_coldest_host_kv_to_disk` — and were
  fixed by this same refactor rather than with additional band-aids).
- Round 5 (the `host_bytes` split refactor alone): **PASS**. All 9 refactor claims verified
  independently with file:line evidence; both mixed-charge band-aid guards confirmed safe to
  remove; a direct mixed-charge regression test (distinct `kv_host_bytes`/`gdn_host_bytes`
  values on one entry, both T3 selectors run, `total_bytes` ends exactly at 0) passes.

**Gap-register entries carried forward from round 5 (both pre-existing, not introduced by any
round of this work, both doc-only follow-ups — not blockers):**
- `strip_gdn_from_node` has a pre-existing `total_bytes`/`gdn_bytes` reconciliation asymmetry
  (`radix.rs:6836-6842`) — proven safe-direction (produces a non-negative overcount, underflow
  is not reachable) but not exactly reconciled. Low priority; note if touching this function
  again.
- The host-source KV restore path carries an unstated assumption that `kv_bytes ==
  kv_host_bytes` on the pre-restore entry (`radix.rs:6417-6437` ↔ `state.rs:1662`) — same
  exposure that existed before the `host_bytes` split, not newly introduced by it.
- Optional/deferrable: a *concurrent* mixed-charge stress test (multi-threaded T1-KV /
  T3-GDN / GDN-restore racing against one entry, asserting `used_bytes()` monotonicity and
  zero host-blob leaks) was suggested by round 5 as the next scrutiny target if more auditing
  is wanted, but is not a completeness condition.

Build/test state as of round 5: `cargo test -p laiath-cache` 339/339, `cargo test -p
laiath-engine --features sycl --lib` 140/140, both run twice with identical results, zero
regressions across all 5 rounds combined. Wave 6 (below) has not yet been started.

**F-3 was RESOLVED (2026-09-18) and then organically confirmed live on the real B70 box** (commit
`8117441c7`, then a follow-up multi-turn concurrent-workload validation): the fix was proven not
just by a direct integration test but by a purpose-built multi-turn workload generator that
created genuine concurrent pool pressure (10 concurrent sessions, growing prefixes, real
`PoolExhausted`-adjacent pressure per `/v1/admin/debug/dump`, available only with `--enable-admin`) — 30 real T1 host-demotes and 14
real T2 host-restores fired through the actual `evict_one_lru_inline` production path, with a
correctness check (session-specific secret recall after eviction+restore) passing.

**New gap found during that validation — production observability:** the `tracing::trace!`
events this feature emits (`radix_kv_host_demote`, `radix_kv_restore`, etc.) are NOT actually
captured by whatever log subscriber the real server's `RUST_LOG` configuration wires up in
practice — confirming the T1/T2 activity above required adding temporary `eprintln!`
instrumentation directly to the functions, not just raising `RUST_LOG` to `trace`. This means an
operator running this feature in production today has **no visibility** into whether/how often
the host tier is firing without a code change. Not a correctness bug — the feature works — but a
real operability gap. Fix direction: either the trace-level events need to be promoted to a level
the default subscriber actually captures (e.g. `debug` or gated `info` behind a feature flag/env
var), or whatever is silently dropping `trace`-level spans in the real binary (a filter, a
subscriber configuration, a `tracing_subscriber::EnvFilter` default) needs to be identified and
fixed. Recommended before this feature is considered production-ready for on-call use, though not
blocking for correctness.

**That observability gap is now RESOLVED (2026-09-18) — root cause was the FFI log bridge's
target rewrite, not the event level.** Engine-side events reach the host process through
`laiath_engine::log_bridge` → `laiath-api::log_sink::engine_log_sink`, which re-emits every
forwarded event under a FIXED target `laiath_engine_bridge` with the real module path carried on
a `real_target` **field** (`log_sink.rs:53`, `:171` — deliberate design, see that module's docs).
`EnvFilter` cannot match on a field, so:
- `RUST_LOG=laiath_cache=trace` matched **nothing** (the filter only ever sees
  `laiath_engine_bridge`) — every engine-side `trace!` event was dropped, which is why
  `eprintln!` was needed;
- `RUST_LOG=…,laiath_engine=info` *prefix*-matched `laiath_engine_bridge` and clamped it to
  INFO — which is why the feature's `info!`/`warn!` events were visible all along and only the
  `trace!` ones vanished.

Fix (host-side glue only, no functional/kernel change): the filtering decision moved to where the
real target is still known. `log_sink` re-parses `RUST_LOG` into a `tracing_subscriber::filter::
Targets` matcher and drops forwarded events whose **real** target/level the operator did not ask
for; `logging::build_env_filter` opens `laiath_engine_bridge=trace` in the global `EnvFilter` so
there is exactly one filtering point. Event levels were left at `trace!`, matching the
surrounding radix convention (`radix_disk_release`, `radix_split`, … are all `trace!` and were
invisible for the same reason).

Operator recipe (now works): `RUST_LOG=laiath_cache::radix=trace` for host-tier
demote/restore only, or `RUST_LOG=laiath_cache=trace` for the whole crate (that one also opens
the K-086 hot-path `laiath_cache::memory` block_alloc/block_free flood). Events appear under
target `laiath_engine_bridge` with `real_target=laiath_cache::radix`.

Regression tests: `log_sink::tests::{host_tier_trace_events_visible_with_crate_scoped_rust_log,
module_path_scoped_directive_selects_only_that_module, unrequested_engine_trace_events_stay_filtered,
bridged_info_events_remain_visible}`. Verified locally only (no B70 access in that session) — but
against the production subscriber-construction code path itself, not a hand-built imitation.

**Wave 6 — docs (not optional; §0.1).**
- `docs/architecture/authoritative-architecture.md` §3.3 crate entry (extend the "Re-introduced (2026-06, NVMe KV/GDN offload)" paragraph at `:215-241` with the host rung + the layering statement) and a §7 gap-table entry.
- `docs/architecture/session-aware-cache-lifecycle.md` §1.2 and §2.5 — mark the "Host tier out of scope / unconstructed" statements superseded by this ADR.
- File this document under `docs/architecture/` or `docs/features/` (the naming question that doc's own header raises as OQ-8).

---

## 9. Verification

**Environment:** a box with 2×Arc Pro B70 (**one card used**, §0.3), the project's oneAPI+Rust build container, `--offline` cargo from a pre-seeded cargo home, `LAIATH_MARKERS_PATH=/work/test_markers.yaml` on **every** invocation, `docker exec … bash -lc 'export LD_LIBRARY_PATH=…:$LD_LIBRARY_PATH'` (never `docker exec -e`, which *replaces* it).

1. **`LAIATH_TEST_GPU=1` on the real dGPU box, every gate.** The GPU-touching tests **silently report `ok` without it** — green CI on the iGPU dev box proves nothing here. This is exactly how the KV-pool allocation change's genuine SIGSEGV (`step4_gather_window_scatter_v2_byte_exact`, a helper carrying the stale `malloc_shared` assumption) surfaced, and a host tier is the same bug class waiting to happen.
2. **Byte-exact round trip per kind — the core correctness gate.** For each of `KvObject`, `KvSwaWindow`, `GdnSnapshot`: spill → host → restore, then assert the device-side bytes are **byte-identical** to pre-spill via `laiath_gpu_memcpy_d2h`. Model on `--test offload_roundtrip_test` (needs `LAIATH_TEST_GGUF_PATH` set non-empty). GDN's disk path claims bit-exactness (*"a pure f32 host→slot copy (no replay) so the restored slot is byte-identical to the spilled one (§7.2, bit-exact)"*, `state.rs:1057-1059`) — the host path must hold the same bar.
3. **Kind-mismatch rejection test:** `fetch(kv_object_id, GdnSnapshot)` → `None`, no scatter attempted.
4. **Boundary-keying test (§6.5(4)):** two boundaries with host windows of *identical size*; assert the shallower reuse gets its **own** boundary's bytes. This is the documented silent-corruption case (`state.rs:1776-1793`) and the one failure a kind tag cannot catch.
5. **Budget-refusal test:** budget below one blob; assert `store` → `None`, `used_bytes` unchanged, the object takes the direct disk edge, nothing corrupted. Direct gate on §5.1's landmine.
6. **Pin tests (§5.3):** (a) `pin_with_ttl` succeeds on a `HostResident` entry and charges non-zero bytes (proves `host_bytes` is wired — a zero charge is the free-pin gap); (b) T3 declines a pinned host entry with the `Pinned` outcome; (c) T1 **succeeds** on a pinned entry; (d) the pin **survives** T1 and T2 round-trip (the `meta.pinned`-carry fix).
7. **UMA no-op test:** on the iGPU dev box, assert `HostBlobStore` is never constructed and every radix/offload test is byte-identical to `main`.
8. **Ladder tests:** force device pressure → assert T1 (not T3); force host pressure → assert T3 **and** that the device pool was not consulted (§5.2's wrong-signal defect, tested directly). Same pair for GDN (G1/G3).
9. **E2E quality:** the 16K needle-in-haystack retrieval check (exact retrieval, `finish_reason="stop"`) with the host tier on, **≥2×** per `.claude/rules/behavioral-guidelines.md` section 5. Include a Gemma4 run now that SWA windows are in scope, not Qwen only.
10. **Cost-model calibration (not a gate, §0.2):** measure per-GiB d2h+h2d PCIe round trip vs NVMe spill+restore on the B70. Output = the §7.3 multiplier constant.

---

## 10. Open questions and risks

**Genuinely open (both are tuning placeholders, neither blocks Wave 1):**

- **OQ-A — budget numbers.** The host budget (absolute bytes vs fraction-of-free-RAM), the `k` safety factor in §5.1(3), the §7.3 demote-cost multiplier, and the GDN `min_residency_ticks` default. Ship conservative placeholders with the codebase's existing "TODO: tune via A/B" discipline (`radix.rs:120-122`; `session-aware-cache-lifecycle.md` §1.2 already lists exact tunable values as out of scope for a scoping doc). §9(10) supplies the multiplier.
- **OQ-B — naming.** Does `PrefixMeta::PIN_GPU_RESIDENT` (`radix.rs:108`) deserve a rename now that it means "fast-hierarchy-resident" (§5.3(c))? A rename touches every pin site and buys clarity only. **Recommendation: keep the name, fix the docs** — but it is a judgment call an owner may take differently.

**Risks:**

- **R1 — three-rung thrash.** `DefaultSlruPolicy`'s `min_residency_ticks` anti-thrash exists for exactly this but defaults to 0 (`eviction_policy.rs:121`), and the KV default `RawLruPolicy` **never protects** (`:131-149`). A third rung makes this pre-existing gap materially more likely to bite. §7.3 populates `restored_at` and raises the GDN default; **KV is left without an anti-thrash guard on purpose** (changing `RawLruPolicy` would break its documented byte-identicality contract). Flagged, not silently fixed.
- **R2 — blob size / pinned-memory pressure.** A 32K Qwen3.8 entry is ~2 GB in one pinned allocation (§4.3(2)). Allocation failure, fragmentation, and multi-second copy latency are all realistic, and the blocking-caller contract of §6.4 applies. If pinned proves unacceptable, the fallback is a pageable `Vec<u8>` blob staged through a small reusable pinned bounce buffer — the pattern `gpu_runtime.cpp:1224` already uses for `g_h2d_pinned`. This is an implementation-time measurement, not a design fork.
- **R3 — the ~48-site `PrefixEntry`/`PrefixMeta` edit** (§3.2). Mechanical but wide; must be its own behavior-neutral Wave-1 commit before any behavioral work (D7 precedent, `radix.rs:20-22`).
- **R4 — the `ref_count`-vs-`pinned` inversion** in the new entry-rewrite sites (§6.4): `ref_count` must **reset**, `meta.pinned` must **carry**. Getting these backwards in the same struct literal is the most likely single implementation error in this change, and the `ref_count` half has a documented production incident behind it (`radix.rs:4735-4746`).

**Explicitly closed, do not re-open:** recompute-vs-restore comparison (§0.2); go/no-go measurement (§0.2); multi-device blob affinity (§0.3 — single active device, not attempted, therefore not a risk); "decline SWA-window entries" (§6.5); "KV-only" (§6.6); "pin requires device residency" (§5.3).

---

## 11. Implementation readiness verdict

**Verdict: YES for Waves 1-4 — `implement` can start Wave 1 with no further design decisions. Wave 5 is specified but should be re-read against Wave 3's as-built hook shapes before starting. Wave 6 is clerical.**

**What changed in this revision, and why it mattered:**

1. **§0 de-gated.** Wave 1 no longer waits on anyone. The Wave-0 go/no-go measurement is gone; §9(10) keeps the same measurement as calibration. Rev 1's recompute argument is withdrawn with the reason stated (full prefill + full GDN replay is not a peer of a bulk PCIe copy), so it does not get rediscovered as a "concern."
2. **GDN forced the biggest correction (§3.4).** GDN has **no `Tier` field at all** — residency is sparse per-position presence across `gdn_slot_ids` / `gdn_disk_ids`. Rev 1's implicit "`Tier::HostResident` covers everything" model was wrong; the GDN host tier is a third parallel `Vec<(pos, HostBlobId)>` with four new invariants (INV-G1..G4). Offsetting good news: GDN restore is a pure `write_host_into_slot` byte swap (`state.rs:1060-1100`, `:1158-1200`), so it is the *cheapest* of the three seams despite doubling the surface.
3. **Pin semantics rippled further than the one line the user named.** Beyond `radix.rs:6191`, the resolution requires: `PrefixMeta.host_bytes` (or `pin_with_ttl`'s documented free-pin gap re-opens at `radix.rs:6186-6191`), carrying `meta.pinned` through the T1/T2 entry rewrites (the F2 drift at `:6203-6217` would silently unpin), a two-stage T3 veto mirroring `demote_path_kv_to_disk`'s advisory-plus-under-write-lock pattern (`:3141-3175`, `:3867`), and an explicit doc change to `PIN_GPU_RESIDENT`/`is_evictable` because T1-on-a-pinned-entry is now *correct* and reads as a bug otherwise. **T2's pin-independence is confirmed positively** (§6.2), not asserted: the `needs` predicate reads only `meta.tier`, and restore allocates rather than reclaims, so no `is_evictable()` check exists to be vetoed by.
4. **SWA windows turned out easier than declining them (§6.5)** — a host-RAM SWA tier already exists (`SwaWindowStager`), the resolver is already a two-arm enum built for exactly this (`SwaWindowBytes`, `state.rs:1694-1700`), and the answer to the kind-tag question is **yes**, mirroring `DiskKind`, checked at `fetch`. Two non-obvious findings: the eligibility gate (`gemma4_swa_reuse_eligible:1647`) must gain the same arm as the resolver or hits and bytes disagree; and **boundary keying is the only defense against the documented wrong-boundary corruption** (`state.rs:1776-1793`) because same-size same-kind blobs defeat every other guard — hence `kv_host_id_at`. One place where "mirror the disk tier" is the *wrong* instinct: do not overload `swa_window_ids` (a non-owning `DiskId`-valued locator whose `disk_id()` would hand a host id to the disk store) — use `kv_host_id` + the kind tag.
5. **`HostKvStore` → `HostBlobStore` with three kinds** (§4.4), one shared byte budget so KV and GDN compete under one policy (§4.5 explains why not two stores).
6. **§7.3 now touches `DefaultSlruPolicy`**, and surfaced that `restored_at`/`min_residency_ticks` stop being inert once a third rung exists.

**What is NOT blocking, and why:** OQ-A is placeholder constants (the codebase has an established convention for exactly this, and §9(10) supplies the one that matters); OQ-B is a naming judgment with a stated default.

**Two honest caveats the implementer must not read past:**

- **Wave 5's hook signatures are specified by analogy, not by transcription.** `GdnSpillCallback`'s shape (`radix.rs:772-786`) and the partial-acceptance semantics are confirmed, but the design agent did not read the *bodies* of `evict_one_gdn_from_chain`'s spill call site or `strip_gdn_from_node` line-by-line. INV-G2 (chain membership follows automatically from `gdn_slot_ids` emptiness) is inferred from the documented `in_chain` invariant at `radix.rs:344-348`, not verified against the maintenance code. **Wave 5 should begin with a 30-minute read of those two functions**, and if chain membership turns out to be maintained explicitly rather than derived, INV-G2 needs restating (not redesigning).
- **The §6.3 audit list is derived from `grep -n "Tier::" radix.rs` plus the restore/pin paths.** Each row says what treatment is required, and several say "verify by reading" deliberately — that verification is implementation work, not something completed in this read-only pass. A tier-assumption hiding in `laiath-bench` or a test helper (the class of thing that produced that SIGSEGV) will not appear in that list; §9(1)'s real-hardware gate is the net that catches it.

**Recommended routing:** Waves 1-2 are mechanical → `implement`. Wave 4 is the correctness-dense one (three interacting rewrites in `state.rs` + `radix.rs`, plus the R4 inversion) → `implement` with a `check`/`red-team` gate, and per the `plan` close-out duty, re-spawn `plan` to audit the Wave-4 diff against §5.3/§6 before the `check` gate. No SYCL-ESIMD kernel design or implementation is required — all device↔host movement reuses existing FFI copy primitives (`laiath_gpu_memcpy_h2d`/`_d2h`/`_h2d_async`, `raw_memcpy_h2d_copy_queue`). If that changes (e.g. someone proposes a fused scatter kernel for the restore path), that work routes to `kernel-design-impl`, not here.
