---
type: arch_decision
---
# Session-Aware KV/GDN Cache Lifecycle — Baseline Scoping Design

**Status:** Baseline scoping design, kept as design reference (not an ADR). Scope was signed off and the refactor waves were delivered (Wave C close-out).
**Date:** 2026-09-04 · **Rev 2:** 2026-09-07
**Supersedes:** nothing. **Constrained by:** `docs/architecture/authoritative-architecture.md`
§3.3, §6, §7
**Provenance:** four design rounds + one `arch-conflict` review + cross-engine
research (SGLang / vLLM / llama.cpp / OpenVINO). This document *writes up* those
resolutions; it does not re-derive them. Resolution items are cited as
**D1**…**D14**.

> **Naming note:** per-feature designs conventionally live in `docs/features/`; this one stays in
> `docs/architecture/` by user decision (OQ-8 RESOLVED, see
> `docs/architecture/modules/session-aware-cache-questions-and-tests.md`).

> **Rev 2 (2026-09-07) changelog.** A cost-structure analysis of the two
> supported hybrid models (new §2.6) and a platform-memory-topology check (§2.5,
> rewritten) changed several Rev 1 positions:
>
> - **D10 (`LayerType::COUNT`) is OBSOLETE** — no per-layer-kind array is needed.
> - **D6 ("no change to `SwaWindowStager`") is PARTIALLY SUPERSEDED** by the
>   §3.7 verdict: the stager's *index* moves into radix; its *storage* and
>   *eviction* do not. Non-goal #9 amended accordingly.
> - **OQ-1, OQ-4, OQ-6 are RESOLVED** (see §6).
> - **New: §3.7** (SWA's position relative to the GDN precedent — the load-
>   bearing new section), **§2.6** (per-model cost structure), **D15/D16**,
>   **OQ-9/10/11**.
> - The Rev 1 framing "radix governs the KV working set" is quantitatively
>   **wrong on Gemma 4**, where radix governs ~9% of the KV bytes. §2.6 gives the
>   numbers; §3.7 gives the consequence.

---

## 1. Feature scope

### 1.1 What this delivers (IN scope)

When this refactor is done, an application driving LAIATH can:

1. **Register a cache session** — call `open_cache_session` and receive an
   **opaque handle**. The handle, not a client-supplied string, is the
   capability for every verb below (**D3**). No handle ⇒ no management plane;
   behavior is exactly today's.
2. **Mark a session high-priority** — `set_session_priority(handle, prio)`.
   That session's *deep* prefix nodes survive eviction pressure longer than
   equally-aged normal-priority nodes. Priority is a **hint that biases future
   eviction decisions**; it never moves or copies data.
3. **Pin a session's cache with a mandatory TTL** — `pin_session(handle, ttl)`.
   Pinned entries are GPU-resident and eviction-immune until the TTL expires,
   subject to a **global pin budget** (**D2**). There is no unbounded pin.
4. **Release a session's cache immediately** — `release_session(handle)` on
   agent-session close. Frees/downgrades that session's exclusively-owned
   entries *now* rather than waiting for passive LRU to notice they went cold.
5. **Deliberately demote a session's cache tier** — `demote_session(handle)`
   pushes the session's entries toward a colder tier (Resident → Backed →
   OnDisk) ahead of eviction pressure, e.g. for a paused agent expected back
   later.

Delivered as a by-product, and required by the above:

6. **KV eviction actually consults `EvictionPolicy`** (**D5**) — closes a
   pre-existing architectural gap where `pick_lru_path`
   (`laiath-cache/src/radix.rs:3698-3743`) compares raw timestamps and never
   calls the injected policy. Registered as a new §7 gap-closure entry.
7. **`PrefixEntry` field-add stops being a 19-site edit** (**D7**) — a
   `PrefixMeta` substructure absorbs the metadata fields.
8. **`pinned` becomes a correct 3-state value** (**D1**), fixing the
   lossy `!= 0` → `bool` mapping at `radix.rs:3393`.

### 1.2 What this explicitly does NOT deliver (OUT of scope, verbatim from the resolution)

- **Host tier** (on-box RAM as a formal 3rd tier) — gated behind discrete-GPU
  hardware detection, not present on current production hardware (B390 iGPU).
  Only the topology detection hook (`platform_kind()`) needs to exist now;
  actual Host-tier storage backend is future work.
  > **SUPERSEDED (2026-09-18) by `docs/architecture/adr-host-kv-tier.md`.**
  > Once a discrete-GPU box (2×Arc Pro B70) was available, the host-RAM tier
  > this bullet deferred was designed and built: `Tier::HostResident` (KV) +
  > `gdn_host_ids` (GDN, a third parallel vec, not a `Tier` variant) + a
  > byte-budgeted `HostBlobStore` (L4, `laiath-engine-base`), gated on
  > `PlatformKind::DiscreteVRAM` exactly as this bullet anticipated and a
  > no-op on `IntegratedUMA`. Waves 1-5 are implemented and audited (5 rounds
  > of `task-done-audit`); see the ADR for the full design and current status.
- **Exact tunable values**: global pin budget %, priority-immunity depth
  threshold, `min_residency_ticks` default, `session_ref_age_bonus` weights for
  KV/GDN — all need real workload tuning post-implementation, ship with
  conservative placeholder defaults + document as "TODO: tune via A/B".
- **Cross-instance/multi-process session affinity** — if LAIATH runs multiple
  engine processes behind a load balancer, `SessionRegistry` being
  per-process/in-memory means a session's later requests routed to a different
  instance lose priority/pin state. Explicit known limitation, not solved here.
- **The exact wire protocol for `open_cache_session`** (HTTP request/response
  shape, handle generation algorithm) — needs a follow-up interface design pass,
  not blocking this scoping doc.
- **Shared-prefix priority resolution strategy** — "max high-water + reset-to-
  Normal on release" (lazy) vs "precise per-session refcounted buckets".
  STILL UNRESOLVED; both options presented in §6 (OQ-1). This is the single
  biggest open question blocking D12's exact implementation.
- **`demote_session` reversibility** — "degrade to at least X" (idempotent, no
  reverse `promote_session`) vs needing a reverse promote. Open; default
  recommendation is *no promote*, unconfirmed (OQ-2).

Also out of scope, for the avoidance of doubt:

- **No new storage path.** Anything resembling the ABI-v0.7-deleted
  session-level `TieredCacheManager` is forbidden (§3.3 invariant: "Radix
  prefix cache is the only KV reuse mechanism"). Session-awareness is a thin
  **control layer on top of** radix — priority hints + explicit release —
  never a second storage mechanism.
- **No `SwaWindowStager` *storage* merge** (**D6**, amended in Rev 2). The stager
  remains the storage backend, still constructed mutually-exclusively with SSD
  offload (`is_gemma4() && swa_window_blocks.is_some() && offload_store.is_none()`,
  `laiath-engine-base/src/model/swa_snapshot.rs:52-92`). **Rev 2 amendment:** its
  *index* does move into radix (§3.7 Stage 1 / D15), and its fixed `cap` is
  replaced by a platform-aware byte budget (Stage 2). Rev 1's blanket "no code
  change to `SwaWindowStager`" no longer holds; what holds is "no merge into
  `BlockPool`, and no shared eviction policy with radix."
- **No scheduler change** (**D13**). `laiath-runtime/src/scheduler.rs`'s
  decode-over-prefill priority (`scheduler.rs:277`, `:416`, `:434`) is
  *conceptually orthogonal*; the only deliverable is a one-line clarifying note
  in §4 of the authoritative architecture.
- **No SGLang-style per-component redistribute-on-split hooks.**
  `PrefixEntry.block_refs` is **prefix-complete** storage (not edge-local), and
  SWA blocks are asserted to be a subset of the FA superset
  (`radix.rs:3294-3295`), so the split path needs no per-component
  redistribution.
- **No `cache_salt`** (vLLM). Rejected: `cache_salt` addresses
  content-guessing side-channels via block-hash mixing, not control-plane
  capability misuse; mixing a salt into radix block-hash keys would break
  cross-session prefix reuse and thus conflict with §3.3.

---

## 2. Storage model

### 2.1 Radix remains the sole storage

No new store is introduced. All KV/GDN state continues to live exactly where it
lives today:

| Where | What | Unchanged? |
|---|---|---|
| `RadixTree` (`laiath-cache/src/radix.rs`) | prefix-complete `PrefixEntry.block_refs`, `gdn_slot_ids`, `kv_disk_id`, `gdn_disk_ids` | yes |
| GPU `BlockPool` / `GdnStatePool` | the actual KV/GDN bytes | yes |
| `DiskBackingStore` (`disk_backing.rs`) | SSD tier objects | yes |
| `mamba_lru` (`radix.rs:367`) | single GDN LRU chain | **structure unchanged** (D4) |
| Host RAM | *no formal tier* — absent on current HW | n/a |

`Tier` (`radix.rs:24-55`) keeps its four variants with unchanged semantics:
`Resident` (GPU only), `Backed` (GPU + SSD copy, hit reuses GPU, eviction is a
cheap free), `OnDisk` (GPU freed), `Restoring` (reserved). `SpillPolicy`
defaults are unchanged: GDN `WriteThrough`, KV `WriteThroughSelective{2}`.
The system stays **2-tier (GPU + SSD)**.

### 2.2 `PrefixMeta` consolidation (D7)

Today, adding one field to `PrefixEntry` (`radix.rs:78`) means editing every
struct-literal construction site. Verified production sites in `radix.rs`:
**1743, 1837, 2404, 2658, 3011, 3159, 3313, 3628** (3011 / 3159 / 3313 are the
copy paths), plus `laiath-bench/src/int4_pure.rs`:
**432, 721, 944, 1722, 2284**, plus test helpers (`radix.rs:4683`, `:4704`,
`:4716`, `:4992`, `:5212`, `:5344`, `:5400`;
`laiath-cache/tests/pool_conservation_test.rs:76`;
`laiath-cache/tests/pool_pressure_reactive_evict_test.rs:32`).

The refactor extracts the *metadata* fields (the LRU/priority/pin/tier
bookkeeping, **not** the resource-handle fields) into a `PrefixMeta`
substructure with a `Default` impl, so the two new fields — `priority` and
`session_ref` — plus any future field land in one place. This is a
**behavior-neutral** mechanical refactor and should be its own commit,
landing *before* the behavioral work, mirroring how the original 35-field
schema was laid down behaviour-neutrally (see the comment at `radix.rs:20-22`).

New `PrefixMeta` fields introduced by this feature:

- `priority` — the session-priority bucket influencing eviction ordering.
- `session_ref` — the *token-path-keyed* linkage back to sessions. **Not** a
  `SessionId`; `laiath-cache` must not learn what a session is (**D9**).

### 2.3 `SessionRegistry` (D8) — token-path mapping, lives in `laiath-engine`

`SessionRegistry` is new code in **`laiath-engine`**, deliberately *not* in
`laiath-cache`:

- **Bounded LRU + TTL sweep.** Never unbounded.
- **Only explicit `open_cache_session` calls create entries.** The per-request
  UUID fallback at `laiath-api/src/protocol/openai/handler.rs:194-196`
  (`req.user.clone().unwrap_or_else(|| Uuid::new_v4()…)`) is
  **request-log-only** and must NEVER be inserted into this registry. Likewise
  the ABI's `session_id: RString` (`laiath-engine-abi/src/lib.rs:692-694`) is a
  dead field, always written empty (`laiath-api/src/engine.rs:1011`), and is
  **not** revived as an identity by this work.
- `SessionEntry` maps **opaque handle → token path(s)**, never resource
  handles. Hard gate (**D9**): `SessionEntry` must not contain any `BlockId`,
  `GdnSlotId`, or `DiskId`. Session-to-cache mapping is *token-path-keyed*, so
  the registry can never dangle against pool reallocation, and radix stays the
  single owner of resource identity.

### 2.4 Who owns what

| Concern | `laiath-cache` | `laiath-engine` | `laiath-api` |
|---|---|---|---|
| KV/GDN bytes, radix tree, tiers | **owns** | — | — |
| Eviction decision-making (`EvictionPolicy`) | **owns** | injects config | — |
| `priority` / `session_ref` on `PrefixMeta` | **owns the field** | sets the value | — |
| TTL-bounded pin primitive + pin budget accounting | **owns** | requests pin | — |
| Concept of "a session" | **must not know** | **owns** (`SessionRegistry`) | passes handle through |
| Opaque handle issue / validation | — | **owns** | forwards |
| Handle→token-path mapping | — | **owns** | — |
| Translating the 5 verbs into cache primitives | — | **owns** | — |
| HTTP admin endpoints, localhost-trust posture | — | — | **owns** |

**Layering guard is a hard acceptance gate, not a guideline (D9):**
`laiath-cache`'s public API must expose **no** `SessionId` type; `SessionEntry`
must contain **no** `BlockId`/`GdnSlotId`/`DiskId`.

### 2.5 Hardware topology — host RAM is NOT a free tier, and not uniformly costed

`PlatformKind::{IntegratedUMA, DiscreteVRAM}` and `GpuDevice::platform_kind()`
already exist (`laiath-kernels/src/gpu.rs:639-644`, `:740-744`, backed by the
SYCL `host_unified_memory` query). Rev 1 said this feature "only reads it, if at
all". That is now **load-bearing**, because §3.7's verdict forks on it.

The Rev 1 premise "current production hardware is iGPU/UMA only" is **stale**.
Both topologies ship today:

| Config | `global_mem_size` is… | Does a host-RAM cache draw on the device budget? | Evidence |
|---|---|---|---|
| **Discrete VRAM** (Arc Pro B70, 32 GB VRAM + 32 GB separate system RAM) | a real, physically separate pool | **No** — two distinct physical pools | `profiles/qwen38-27b-dflash2-32gb-b70.json` `_comment` |
| **UMA iGPU + Windows** (PTL, B390) | a *budget* over shared DRAM (~16.4 GB reported on a 31.5 GB box) | **Not in accounting** — WDDM isolates the GFX budget from the system budget. **Yes physically** — same DRAM | `gpu.rs:1585-1596` |
| **UMA iGPU + Linux** | same, but no budget isolation. The Linux `global_mem_size` of the PTL / B390 box is not yet recorded here: the ~16.4 GB figure above is a Windows reading and does not carry over. Record it from the `memory_reading` machine-facts fact (`size_bytes`) on a Linux box, with the date and box RAM | **Yes, both ways** | `PlatformKind` in `laiath-kernels/src/gpu.rs:1013-1021`; arena default by platform in `DeviceArena::new`, `gpu.rs:1585-1614` |

Two consequences that matter more than the table:

1. **On no configuration does a host-RAM cache create *device-pool* pressure.**
   So folding a host-resident cache into radix's pressure-driven eviction — which
   is triggered by `PoolExhausted` on the device `BlockPool` — would be reacting
   to the **wrong signal** on all three. This is what settles §3.7 Stage 2.
2. **On UMA the over-commit failure mode is silent corruption, not `OOM`.** The
   backend "does NOT fail an over-commit: it succeeds the alloc then corrupts
   adjacent allocations via bad page migration, surfacing as nondeterministic
   garbage tokens" (`weights.rs:4797-4801`, issue #579 item 3). Any host-side
   cache budget on UMA must therefore be **pre-flight checked**, never
   allocate-and-hope.

The Host *tier* (as a formal 3rd radix tier) remains out of scope and
unconstructed. What §3.7 Stage 1 adds is an **index**, not a tier.

> **SUPERSEDED (2026-09-18) by `docs/architecture/adr-host-kv-tier.md`.** The
> Host tier is now constructed, as `Tier::HostResident` + `gdn_host_ids` +
> `HostBlobStore`, on `DiscreteVRAM` only — respecting exactly the table and
> the two consequences above: it is gated off entirely on both UMA rows (no
> device-pool pressure to react to that isn't already covered, and no PCIe
> hop to amortise on shared DRAM), and its own pressure/eviction signal is
> deliberately kept separate from the device `BlockPool`'s `PoolExhausted`
> signal per consequence 1. §3.7's index/tier distinction still holds for the
> pre-existing `SwaWindowStager` index; the new host tier is additive to it
> (see the ADR §6.5 for how the two interact).

### 2.6 Per-model cost structure — why radix governs only a minority of KV bytes

Both supported hybrids use the same architectural strategy: **a minority of
full-attention layers carry all context-linear growth; the majority of layers run
on a context-independent mechanism.** They differ in which mechanism and in the
ratio. All figures below are derived from config constants + the allocation
formulas at `laiath-engine-base/src/lib.rs:1442-1478`; none are measured.

| | Gemma 4 26B-A4B | Qwen3.8-27B |
|---|---|---|
| Layers | 30 | 64 (`block_count=65`, 1 = NextN/MTP) |
| Context-linear | **5 FA** (17%) | **16 FA** (25%) |
| Context-constant | **25 SWA** (83%) | **48 GDN** (75%) |
| FA geometry | `kv_heads=2`, `head_dim=512` → stride 1024 | `kv_heads=4`, `head_dim=256` → stride 1024 |
| SWA layers | 25 | **0** |
| Paged KV / token | **20 KiB** | **64 KiB** |
| Paged KV / block (page=64) | **1.25 MiB** | **4 MiB** |
| Constant term | SWA ring, **812.5 MiB per concurrency slot** | GDN state pool per slot |

Sources: `laiath-engine-base/tests/gemma4_config_test.rs:71-78` (Gemma 4 shapes);
`009-dflash2-qwen38-27b-speculative-decoding.md` (removed)
(Qwen3.8 shapes, read from the target GGUF's own KVs).

**Qwen3.8-27B has zero SWA layers.** `LayerType::SlidingWindow` is constructed at
exactly one site (`model/config.rs:587-603`), inside the Gemma 4 branch; the
`qwen35` path can only emit `FullAttention`/`Gdn`. The
`attention.sliding_window=2048` cited in the B70 release profile's `_comment`
belongs to the **DFlash2 draft model** (`dflash.attention.sliding_window`, ADR-009
A6), whose 5 layers are all windowed — not to the target.

> ⚠️ **Unverified claim carried in a shipped profile.** That same `_comment`
> asserts "a shared prefix under ~2050 tokens gets ZERO radix benefit" and
> attributes it to the sliding window. The window belongs to the draft, so the
> stated mechanism does not obviously follow. Flagged, not resolved — see OQ-11.

Gemma 4 SWA ring sizing (`lib.rs:1344-1362`):
`S = Wp + 1 + ceil(C_eff/page) + 16` = `16 + 1 + 32 + 16` = **65 blocks** at
`C_eff=2048`; slab = `max_concurrent × S × 12.5 MiB` = **812.5 MiB per slot**.
`S` is chunk-dependent — at `C_eff=4096`, `S=97` → **1.21 GiB/slot**
(the figure in the comment at `lib.rs:1475`).

**The consequence that reshapes this document:** on Gemma 4 the SWA ring is
**91% of the per-block KV bytes**, and it is invisible to every mechanism this
design describes. It is allocated once at init, never enters `BlockPool`, never
enters radix, never spills, and is reclaimed only on session `Drop`. Worse, the
KV-budget clamp at `lib.rs:1510-1515` steps *cushion* down under pressure, and
cushion multiplies **only** the FA term (`fa_blocks_for`, `:1490-1492`) — so the
engine's one adaptive memory lever **cannot touch the dominant term**.

Below ~13.5K context (cushion=3, mc=1) the fixed ring exceeds the entire paged FA
pool. Cost of the two things this feature actually trades:

- one **concurrent** slot: **812.5 MiB**, fixed, unschedulable
- one **retained** 8K session: 128 blocks × 1.25 MiB = **160 MiB**, fully
  radix-governed

Stale comment noted in passing: `lib.rs:1378-1379` quotes "cushion=3 → KV 5390 MB
/ 392 blocks" for Gemma 4 at `max_ctx=8192`. The block count is still right; the
byte figure is **pre-P2** (5390/392 = 13.75 MB/block = all 30 layers). Post-ring
it is ~1.27 GiB. Comment-only; no code defect.

---

## 3. Eviction model

### 3.1 `pinned` becomes 3-state (D1)

> **Status: LANDED 2026-09-07** (commit `74a2866cd`; `PrefixMeta` carrier landed
> in `6818069af`). The line numbers and "currently"/"today" framing below are
> the *pre-fix* state, kept as the defect description. The as-built state, and
> the one part deliberately carried to D2 (`NoDelete` is not yet protected from
> the *delete* outcomes), are recorded in §5 D1.

Value domain expands from `{0,1}` to:

| Value | Meaning |
|---|---|
| `0` | `None` — normal eviction eligibility |
| `1` | `NoDelete` — entry metadata must not be deleted, but GPU residency may be given up (demote to `Backed`/`OnDisk` allowed) |
| `2` | `GpuResident` — must stay GPU-resident; eviction vetoed |

- `set_pinned(true)` (`radix.rs:4287`, currently `store(if pinned {1} else {0})`)
  now writes **2**.
- `is_evictable()` (`radix.rs:239-246`, currently `pinned.load(..) == 0`) vetoes
  **only when `== 2`**.
- This fixes the lossy mapping bug at `radix.rs:3393`
  (`pinned: entry.pinned.load(Ordering::Relaxed) != 0`), which today collapses
  three states into a bool and would treat `NoDelete` as a hard GPU pin.

`EvictCandidate.pinned` (`eviction_policy.rs:28-45`) needs its type/meaning
adjusted accordingly, or the mapping site must translate the 3-state value
correctly — see checklist §5, D1.

### 3.2 Pin is TTL-mandatory and budget-capped (D2)

- `pin_session` **requires** a TTL. There is no unbounded-pin API.
- Pinning is capped by a **global pin budget**: total pinned bytes ≤ **X%** of
  pool capacity. `X` is **TBD/tunable** — ship a conservative placeholder and
  document as "TODO: tune via A/B" (OQ-3). A pin request that would exceed the
  budget is **rejected** (not silently partially applied).
- **Pin budget update (placement hints):** admin pins now
  share one budget with `execution_plan.placement_hints` p=3 pins (one `pins`
  map). The cap is `LAIATH_PIN_BUDGET_PCT` (integer 1-90, default **30**) of the fast hierarchy: GPU KV pool bytes + GPU GDN
  snapshot pool bytes + host KV store capacity bytes (SSD excluded). It was a
  fixed 10 % of the GPU KV pool. The budget is configured before the first
  hint pin, not only from the admin verb path. Details:
  `docs/features/kv-lifecycle-placement-hints.md`.
- TTL expiry **auto-downgrades** the pin back to normal eviction eligibility
  (`2` → `0`), it does not evict.

### 3.3 KV eviction now goes through `EvictionPolicy` (D5)

Today `pick_lru_path` (`radix.rs:3698-3743`) collects evictable leaves and picks
`min(ts)` by raw timestamp comparison — the injected `EvictionPolicy` is never
consulted on the KV path. Only the GDN path
(`evict_one_gdn_from_chain`, `radix.rs:3349`) calls
`EvictionPolicy::decide` (`eviction_policy.rs:59-61`). This is a confirmed
pre-existing architectural gap, independent of this feature, but the priority
mechanism is unimplementable without closing it.

Change: `pick_lru_path` builds an `EvictCandidate` per matching candidate and
selects via `EvictionPolicy::decide`, honouring `EvictDecision::Protected`
(skip) and ordering by the returned `Evict(score)`.

- `depth` is passed as **`0.0` (neutral)** for now — matching the existing GDN
  call site's own comment at `radix.rs:3393` area
  (`depth: 0.0, // token_len/max_ctx unavailable at cache layer`). Depth-based
  priority *immunity* is a separate mechanism (D12) and is **not** conflated
  with the policy's `depth` scoring input.
- Consequence: `DefaultSlruPolicy` (`eviction_policy.rs:141-162`) protections
  (`protect_threshold`/`protect_age_cap`/`min_residency_ticks`) begin applying
  to KV. `min_residency_ticks` defaults to `0` (`eviction_policy.rs:121`), i.e.
  inert, so this is behaviour-preserving-by-default modulo the SLRU age cap —
  see the regression gate in §5/D9 and OQ-4.
- Register as a new **§7 gap-closure entry** in
  `docs/architecture/authoritative-architecture.md` (gap table).

### 3.4 Priority immunity applies only below a depth threshold (D12)

Priority-based eviction protection applies **only to nodes deeper than a
matching-depth threshold**. Shallow, widely-shared prefix nodes (system
prompts, common tool preambles, the tree's root path) are **immune to priority
effects**, so one high-priority session cannot pin the whole tree's shared
spine. The exact threshold is **TBD/tunable** (OQ-3).

**Acceptance requirement:** a test must prove priority is *not a no-op* — i.e.
some node's eviction outcome actually changes when priority is set.

### 3.5 KV exact vs GDN windowed — an accepted asymmetry (D4)

- **KV: exact ordering.** Via D5, `pick_lru_path` scores *all* matching
  candidates through the policy, so priority ordering is globally exact.
- **GDN: windowed approximation.** `mamba_lru` (`radix.rs:367`) stays a
  **single** LRU chain. It is *not* split into priority-bucketed chains — the
  chain carries ABA-fix history (`node_uid`, `radix.rs:184-190`, replacing an
  `Arc::as_ptr` scheme that had a real ABA bug caught by the A-V8 concurrency
  test), and restructuring it into multiple chains is judged too risky for the
  value. Instead, bucketing happens **only at candidate-sampling time**:
  `evict_one_gdn_from_chain` scans a **bounded window** of the chain from the
  head and picks the lowest-priority-bucket candidate within that window.

> **Flagged asymmetry:** GDN priority ordering is a *windowed approximation*,
> not a global strict order. A high-priority GDN entry sitting at the very head
> of the chain with no lower-priority candidate inside the window **will** be
> evicted. KV does not have this property. This is deliberate, and any future
> "why didn't my GDN priority hold?" report should be checked against the
> window size before being treated as a bug.

> **Second flagged asymmetry (as-built, Wave B):** D12's depth-threshold
> priority immunity applies to KV only. A GDN candidate with `PRIO_HIGH` gets
> no depth gate and no last-resort-class protection — it participates purely
> in within-window lowest-priority-bucket ordering (`radix.rs`,
> `evict_one_gdn_from_chain` selection comment). A shallow, widely-shared GDN
> node (exactly the "system prompt / tool preamble" case D12's depth gate
> exists to protect on KV) has no equivalent protection on the GDN side. Not
> a defect — GDN priority was never specified to carry D12's immunity
> mechanism, only §3.5's within-window ordering above — but it is a second,
> distinct divergence from KV beyond the windowing one, and is recorded here
> so it isn't rediscovered as a surprise.

The existing bounded-retry cap in `evict_one_gdn_from_chain`
(`len()*2 max 64`, a regression backstop for #494) must remain intact and must
not be conflated with the new sampling window.

### 3.6 Locking and per-layer cardinality (D10, D11)

- **D11:** any new per-component slot state stays **out** of per-slot
  structures with respect to locking. Locking remains solely at
  `RadixNode.lock_ref` (`radix.rs:174`), node-level. New component slots hold
  only residency/tier state — **never their own lock**. This preserves
  INV-ORDER (node lock → chain lock, never reverse).
- **D10 — OBSOLETE (Rev 2).** D10 presupposed a per-layer-kind slot *array* on
  nodes, sized from a new `LayerType::COUNT`. No such array is needed: §3.7's
  Stage 1 adds a sparse `Vec<(pos, id)>` field shaped exactly like the existing
  `gdn_disk_ids`, which is not indexed by layer kind. **Do not add `COUNT`.**
  The negative half of D10 survives and is retained as non-goal #6: still no new
  `ComponentType` enum, still no hardcoded `3`. `LayerType`
  (`laiath-cache/src/lib.rs:24-28`, `{Gdn, FullAttention, SlidingWindow}`)
  remains the narrow waist.

### 3.7 SWA's position: align with GDN on **indexing**, not on storage or eviction (Rev 2)

**Question.** GDN's per-position state is a first-class radix citizen —
`PrefixEntry.gdn_slot_ids: Vec<(pos, GdnSlotId)>`, `ResourceKind::GdnSlots`,
`evict_one_gdn_from_chain`, and a defined cascade order
(`FaBlocks(1) > GdnSlots(0)`). SWA's per-position window is not: it lives in an
out-of-band `SwaWindowStager` (host RAM, `HashMap<Vec<TokenId>, (Arc<Vec<u8>>,
tick)>`, fixed `cap`) or as an NVMe `DiskKind::KvSwaWindow` blob, with its own
private LRU that no policy in this document can see. Should SWA be brought into
line with GDN?

**Verdict: yes for indexing; no for storage; no for eviction.** The line is drawn
by the fact that a `GdnSlotId` names a *device-pool* object while an SWA window
names a *host-or-NVMe blob* (§2.5) — so they respond to different pressure
signals and must not share an eviction policy.

#### Stage 1 — index into radix (unconditional; do this)

Add to `PrefixEntry` a sparse, position-keyed list shaped exactly like
`gdn_disk_ids`:

```rust
swa_window_ids: Vec<(usize /* pos */, SwaWindowId)>,
```

The stager and the NVMe store remain the storage backends. Only the **index**
moves. Rationale — two independently-derived defects converge on this same
structure, which is the strongest available signal that it is the right shape:

- **F-1** (§3.7.1 below) needs candidate reuse boundaries to be *enumerable and
  individually testable* by position.
- **F-2** needs the SWA disk object to be *keyed by position* rather than by the
  matched entry.

GDN has already solved this family's hardest sub-problem — **granularity
mismatch**. GDN snapshots only at `snapshot_interval` multiples; on a hit at
position M it forks the nearest snapshot ≤ M and replays `tokens[pos..M]`. SWA
faces the structurally identical problem (windows are captured only at
`boundary_step`-aligned prefill-chunk boundaries, `state.rs:9829/8623/8656/9073/16374`,
**never during decode**). The existing GDN answer transfers directly.

Stage 1 touches neither the ring, nor `BlockPool`, nor the correctness gate's
contract.

#### Stage 2 — capacity governance (do NOT merge into radix eviction)

Rev 2's §2.5 finding settles what Rev 1 left open: on **all three** platform
configurations, a host-resident window cache creates **no device-pool pressure**.
Radix eviction is driven by `PoolExhausted` on the device `BlockPool`. Wiring
window capacity into that policy would therefore evict on a signal that its own
eviction cannot relieve.

So SWA window capacity gets an **independent, platform-aware byte budget**, not a
radix policy:

| Platform | Budget posture |
|---|---|
| Discrete VRAM (B70) | host RAM is genuinely free w.r.t. device; a generous budget is safe |
| UMA (PTL / B390) | shares physical DRAM with weights + KV; budget must be **pre-flight checked** (§2.5 consequence 2 — over-commit corrupts silently rather than failing) |

This replaces the fixed `cap` constant (`LAIATH_GEMMA4_SWA_SNAPSHOT_CAP`,
default 2) with a byte budget. `per_snapshot_bytes` is already computed at
`lib.rs:2325-2333`, so the input exists.

#### Never

**Do not merge SWA into `BlockPool`.** The modulo ring is the sole reason the
91%-of-bytes term in §2.6 is context-bounded at all, and it obtains that bound
*by construction* where SGLang needs several hundred lines of runtime invariants
(tombstone-on-evict, `free_swa_out_of_window_slots`, three-phase eviction, UUID
window locks, `_maybe_split_leaf_for_swa_lock`) to reach a comparable floor. This
supersedes nothing in Rev 1 — it is the same conclusion, now with §2.6's numbers
behind it.

**Also note what Stage 1 does not buy:** radix membership yields *policy and
addressability*, **not** zero-copy reuse. A hit still costs a 200 MiB
`scatter_swa_window` into the ring. Where SGLang re-points a block table at
already-resident pages, LAIATH materialises the window. That is the deliberate
price of the ring's memory floor, and §2.6 says it is worth paying on Gemma 4:
device-caching windows would spend bytes at 10× the FA unit price.

#### 3.7.1 Findings backing Stage 1 (SWA reuse track)

Five findings from a read of the Gemma 4 SWA reuse path against SGLang's
`swa_component.py` / `swa_radix_cache.py`. **All are independent of the
session-aware work**: none touches the ring, the eviction model, or the §5
checklist above. Tracked here because F-1/F-2 are what motivate Stage 1.

| ID | Class | Summary |
|---|---|---|
| **F-1** | **Defect** | Candidate reuse boundaries are computed, then all but the deepest discarded before SWA availability is tested |
| **F-2** | **Defect (latent)** | NVMe SWA-window restore is keyed on the matched entry, not on `snap_pos` — a wrong-window feed of the Gemma4 SWA reuse class |
| **F-3** | Waste | 200 MiB host clone on every hit, immediately discarded |
| **F-4** | Waste | Window capture is unconditional; ~75% of captured bytes can never serve a hit |
| **F-5** | Waste | `cap=2` serves exactly one workload shape |
| **F-6** | **Defect, CONFIRMED and FIXED 2026-09-07** | SWA-window disk id resolved from the matched (deep) entry instead of the reuse boundary node — same underlying defect as F-2, more severe than F-2's original text predicted (wrong output, not a safe miss). Fixed via `radix.rs:3091` boundary-keyed lookup; verified 2/2 |

**F-1 — the deepest-only refusal.** `derive_fa_snap_pos` (`state.rs:164-182`)
builds the full candidate set `{step, 2·step, …, aligned_matched_len}`, then
`pick_replay_snap_pos` (`:124-130`) collapses it with `.max()`. Only that single
winner is tested by `gemma4_swa_reuse_eligible` (`:1598-1635`); on failure
`snap_pos = None` (AR `:5964-5982`, MTP `:8377-8386`) → `reuse_info = None` →
cold prefill from token 0. **The refusal is not forced by the ring:**
`scatter_swa_window` (`:1674-1739`) derives everything from `snap_pos`
(`n_blocks = snap_pos/page_size`, `win_start = n_blocks - w`, ring slot
`slot_base + ((win_start+i) % s)`), and FA blocks exist for every page ≤
`aligned_matched_len`. The correctness precondition at
`session_cache.rs:2281-2295` requires only that *a* window restore landed, not
*which* boundary.

SGLang's contract is the opposite and is the thing worth copying: a tombstone
**bounds match depth, never zeroes the match**. `swa_radix_cache.py:911-966`
commits the previous node as `best_last_node` and keeps walking;
`swa_component.py:276-301` resets `state["len"]` to 0 and revalidates if a full
window re-accumulates; `unified_tree_core.py:765-803` only *overwrites*
`best_match_node` on success.

Multi-turn is a total loss under F-1: captures never happen during decode, so
turn 2's `snap_pos` lands in the generated region where no snapshot exists —
while turn 1's prompt boundary sits unused in the stager. Rev 1 §3.4 attributed
absent cross-turn reuse to `cap=2`; the actual blocker is F-1.

Fix (~10 lines, pre-Stage-1): give `derive_fa_snap_pos`/`pick_replay_snap_pos` a
predicate parameter and `.filter(...)` with `gemma4_swa_reuse_eligible` **before**
`.max()`; delete the post-hoc `snap_pos = None` blocks. Stage 1 then makes the
search a tree walk rather than a list filter.

**F-2 — the one not to defer.** Both admission sites comment that lookup is
"keyed by snap_pos … not entry.token_len" (`state.rs:8378-8380`, `:10531-10536`).
That holds for the stager branch and is **false for the disk branch**:
`swa_window_bytes_for_entry` (`:1642-1665`) uses `node_path` only for the stager;
the disk branch takes `entry.kv_disk_id?` → `store.restore(disk_id.0,
DiskKind::KvSwaWindow)`, dropping `node_path`. `gemma4_swa_reuse_eligible:1621`
only tests `kv_disk_id.is_some()`. `DiskBackingStore::restore`
(`disk_backing.rs:1436-1468`) verifies against the object's *own* `meta.tokens` —
self-consistency, not identity. The size guard (`state.rs:1697-1704`) cannot
discriminate: `seg_blocks_for = min(W, n)` makes the blob a constant 200 MiB for
any n ≥ W, so boundary 8192 and boundary 6144 are byte-identical in length.

Since `snap_pos != entry.token_len` is the normal case, a deeper boundary's window
can be scattered into ring slots computed for `snap_pos` — **the Gemma4 SWA wrong-feed
class, through the disk door**. Under `--nvme-offload-dir` the disk branch is the
only branch (stager and disk are mutually exclusive, `swa_snapshot.rs:47-51`).

**Not established as live.** It depends on which write wins the matched node's
`kv_disk_id` — the per-boundary `KvSwaWindow` (`state.rs:9812`) or the terminal
FA-full `KvObject`; if `KvObject` wins, the `want_kind` check downgrades it to a
safe miss. Static reading cannot decide it, and there is **no CI coverage**:
`gate_1063.py` is the right byte-level harness and is dev-only. See OQ-10.

**F-3.** `gemma4_swa_reuse_eligible` calls `stager.get_for_reuse(node_path)`
(`:1616`) and discards the `Arc`; `swa_window_bytes_for_entry` calls it again and
does `Some((*bytes).clone())` (`:1651`) — a full 200 MiB heap clone for a value
consumed read-only by `scatter_swa_window(&bytes, …)`. Fix: return
`Option<Arc<Vec<u8>>>`, pass `&bytes[..]`.

**F-4.** Snapshot size is exactly `25 × 2 × 16 × 64 × 2048 × 2 B` = 209,715,200 B
= **200 MiB**, constant for any boundary ≥ 1024. Capture is filtered only by
`boundary_step` alignment and key idempotence — nothing is gated on likely reuse.
D2H is off the critical path (depth-1 `sync_channel` + `try_send`, background
thread, `swa_snapshot.rs:67, 76-81, 188-194`). At CI 8K with chunk 2048: 4
captures = **800 MiB USM→host per cold request**; `cap=2` keeps {6144, 8192}; 8192
can never be selected (`pick_replay_snap_pos` requires `p < prompt_len`); so **1
capture of 4 — 200 MiB of 800 — can ever serve a hit.** Cheapest fix: skip
`boundary == prompt_len`, which removes 25% and stops the terminal boundary
evicting a reachable one.

**F-5.** `cap=2` serves precisely "immediately re-run the same prompt" — the
perf-sweep shape. It loses on interleaved prompts, shared-prefix fan-out (which
**F-1's fix does not rescue** — only a larger cap does), multi-turn (broken by
F-1), and `max_concurrent ≥ 2`. A single 8K request does not evict its own useful
boundary; the *second* request does. Superseded by Stage 2's byte budget.

**F-6 — CONFIRMED and FIXED 2026-09-07 (turned out to BE the F-2 mechanism,
just more precisely characterized than F-2's original text — see below).**
Running `gate_1063.py`-style repeat-prompt probe on real Gemma4 26B-A4B weights
(`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`) under `--nvme-offload-dir` +
`--radix-midflight-share` (required for the P7 mid-prefill SWA disk-spill path
at `state.rs:9791-9819` to fire at all — without it, `try_publish_mid_prefill_
radix_entry` early-returns at `state.rs:9564`, so no mid-prefill SWA windows
ever reach disk and every partial-depth reuse fails closed on
`no_disk_kv_id`, `state.rs:9553`). Config: `--no-mtp --max-concurrent 1
--max-ctx 10240 --kv-cache-dtype bf16`, 8K prompt (`workloads/perf-sweep/
prompts.json`), temperature 0.0, cold then byte-identical repeat, **2
independent server restarts** (not just 2 requests on one process).

**Root cause (confirmed by instrumentation, not just theory):** P7 publishes
**one `DiskKind::KvSwaWindow` object per prefill-chunk boundary**
(`state.rs:9812`), each stored as `kv_disk_id` on the radix node *at that
boundary's own path* (`radix.rs:2792`). But the restore path resolved the
object from **`entry.kv_disk_id` on the matched entry** (`state.rs:1655`,
pre-fix) — the *deepest* node reached by the match — while the reuse boundary
(`snap_pos`, from `derive_fa_snap_pos`) is the *last chunk boundary below
`prompt_len`*. These are two different nodes whenever the match goes deeper
than the reuse boundary (exactly the case under `radix_fullprompt_hit`, used by
this probe and by `gate_1063.py`). Nothing downstream can catch the mismatch:
every boundary's window object has the **same payload size**
(`w = min(window_blocks, n_blocks) = 16` pages/layer for any N ≥ 16), so
`scatter_swa_window`'s size guard (`:1698`) and `DiskBackingStore::restore`'s
kind/token/CRC checks all pass — the restored object is a genuine, intact
`KvSwaWindow`, just of the **wrong boundary**. Directly observed via an
instrumented build: `swa_window_disk_id boundary_len=4096 boundary_id=Some(2)
entry_token_len=5616 entry_id=Some(3)` — the old code used disk id **3** (the
5616-boundary's window) where boundary 4096 needed id **2**.

Four hypotheses were tested; three were refuted by hand-tracing the ring
arithmetic and by the fact that fixing *only* object selection made the output
byte-identical (ruling out a scatter/layer-ordering/staleness bug in the same
stroke): ring arithmetic for a partial-depth boundary (page_size=64, W=16,
S=65 — capture and restore compute identical slots, depth-independent);
SWA/FA layer-ordering mismatch (both capture and restore filter
`fa.is_swa_layer(r)` identically over `0..num_layers`); and stale
ring-margin-doesn't-hold-at-mid-prefill (boundary 4096's own object, once
correctly selected, reproduces cold output exactly, so what was captured was
always correct).

**Fix:** `radix.rs:3091` — new `kv_disk_id_at(&self, full_path: &[TokenId])`
(sibling of the existing `resident_gdn_slot_at`, same node-walk pattern).
`state.rs:1654-1712` — `swa_window_bytes_for_entry` and
`gemma4_swa_reuse_eligible`'s admission check both switched to resolve the disk
id via this **boundary-keyed** lookup instead of `entry.kv_disk_id`, so the
eligibility gate and the restore agree on which object a boundary's window
lives in. **No fallback to `entry.kv_disk_id`** — that fallback *is* the bug;
a boundary with no window object now correctly refuses reuse and falls to cold
prefill (worth naming as a deliberate trade-off: a small class of boundaries
that never published a window loses reuse it might otherwise have
opportunistically — but incorrectly — gotten).

**Regression test:** `radix.rs:4738`,
`kv_disk_id_at_resolves_the_boundary_node_not_the_deeper_entry` — CPU-only, no
GPU/weights needed, asserts a full-prompt match returns the deep node's id
while each boundary resolves to its own. `cargo test -p laiath-cache`: 84
passed.

**Verification (2/2, exact required config, independent server restarts
both times):** Run 1 and Run 2 both: `radix_hit=True matched=4096` (reuse
still genuinely active — hit-path latency ~half of cold, ~5.0s vs ~9.5s) and
**`SAME=True`** (byte-identical to cold), with
`swa_window_disk_id boundary_id=Some(2) entry_id=Some(3)` confirming the fix
is resolving the *correct*, previously-mismatched id both times.

**Deferred, not part of this fix:**
- The `slot.radix_snap_pos.is_some()` early return (`state.rs:9553`) that
  silently disables the *entire* mid-prefill publish path once any prior
  request left even a shallow shared-template match in radix — real, is why
  this bug's repro requires "fresh server, first request." Not this defect's
  root cause; not touched.
- Wiring `oq10_repeat_probe.py`'s exact assertion (partial-depth NVMe-offload
  SWA reuse, `SAME=True`) into a CI profile as `gate_1063.py`'s analogue — the
  assertion is right, it isn't in CI yet, needs real GPU+weights.
- Defense-in-depth not implemented: have the offload store record each
  object's own token-path length so `scatter_swa_window` can assert
  `object_tokens == snap_pos` and turn any *future* boundary mismatch into a
  loud failure instead of a silent wrong-feed. The size guard structurally
  cannot do this today (every boundary shares one payload size).

**Relationship to F-2:** F-2's original text predicted a fail-open to a *safe
miss* (`no_disk_kv_id` cold refusal) when the bookkeeping disagreed. What
actually reproduces is worse — a fail-open to *wrong output* — because the
"bookkeeping" that looked self-consistent (`n_blocks` matching `snap_pos`) was
computed from the wrong node's `kv_disk_id`, not a stale/absent one. F-2's
underlying mechanism (disk id resolved from the wrong place) and F-6 are now
understood to be **the same defect**; the D16 checklist item for F-2 is closed
by this fix rather than needing a separate change.

**Where LAIATH is better, for balance.** The ring's device-memory floor is
equivalent-or-better than SGLang's, not worse: session `Drop` returns a band
index rather than memory because nothing beyond `W` was ever allocated.
**Note on a since-fixed counterexample (2026-09-07):** for a window between
this doc's Rev 2 write-up and F-6's fix landing, the claim that every SWA
failure mode degrades to cold prefill rather than wrong output did **not**
hold — F-6/F-2 was a live, reproducible counterexample under
`--nvme-offload-dir` + `--radix-midflight-share`. With the fix in
(`radix.rs:3091`, `state.rs:1654-1712`, verified 2/2), the claim is restored:
the remaining known failure modes (F-1's deepest-only refusal, a boundary with
no published window) both fail closed to cold prefill, never to wrong output.

**Correction to an earlier claim recorded in Rev 1 discussion:** "SGLang refuses
to tier SWA to host" is too strong. Only the opt-in unified byte-pool
(`--enable-unified-memory`, default off) refuses; the general HiCache path **does**
tier SWA to host (`unified_radix_cache.py:437` `has_swa_host_pool`,
`swa_component.py:291-297, 303-335, 556-571, 604-619`). LAIATH's genuinely
distinctive asset is the **NVMe** tier for the window, which SGLang has no
counterpart for.

---

## 4. Trigger timing

| Mechanism | Fires when | Synchronous? | Touches data? |
|---|---|---|---|
| **Match / lock** | request-time prefix match; existing `match_prefix_and_lock` path. Reads `priority`; may refresh `session_ref` recency. | yes, on request path | no |
| **`open_cache_session`** | explicit client call. Inserts a bounded-LRU `SessionEntry`, returns opaque handle. | yes | no |
| **`set_session_priority`** | explicit control-plane call. Writes `priority` into the session's mapped `PrefixMeta`s. **No immediate re-sort, no data movement** — it changes only *future* eviction decisions. | yes (fast) | no |
| **`demote_session`** | explicit control-plane call. Marks/queues the session's entries for tier demotion (`Resident` → `Backed`/`OnDisk`). | call returns fast; the actual spill rides the existing spill path | yes (tier change) |
| **`pin_session`** | explicit control-plane call. Budget check → set `pinned=2` → arm TTL. Rejected if over budget. | yes | no (residency guarantee only) |
| **`release_session`** | explicit call on agent-session close. **Immediate** — frees/downgrades the session's exclusively-owned entries now, does **not** wait for passive LRU to notice they went cold. Shared prefix nodes are only unreferenced, never force-freed. | yes | yes |
| **Eviction sweep** | existing pressure-driven paths (`pick_lru_path` for KV, `evict_one_gdn_from_chain` for GDN). This is where `priority`, the depth threshold, and `pinned` are actually *read*. | on pressure | yes |
| **TTL expiry sweep** | the `SessionRegistry` TTL sweep (D8) also expires pins: `pinned` `2` → `0`. Downgrade only — never an eviction trigger by itself. | background | no |

Key invariant for reviewers: **priority and demote are control-plane writes;
only the eviction sweep and `release_session` move or free anything.** There is
no re-sort, no eager migration, and no background priority reconciliation pass.

---


## Module Index

- **§5 Required changes:** the scope checklist was completed and has been removed (the delivered work is described in the sections above).
- **§6 Open questions, §7 Non-goals restated, §8 Acceptance test matrix:** [modules/session-aware-cache-questions-and-tests.md](modules/session-aware-cache-questions-and-tests.md)
