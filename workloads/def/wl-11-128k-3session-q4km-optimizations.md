---
wl_id: WL-11
doc_type: optimization-log
subject: mc=3 concurrent decode-batching buffer optimizations (UMA fit)
related: workloads/def/wl-11-128k-3session-q4km.md, workloads/ci-profiles/Q4_K_M-RADIX-MTP-TQ-WL11.json
last_reviewed: 2026-06-12
---

# WL-11 — mc=3 Decode-Batching Buffer Optimizations

> Engineering record of the buffer **scheduling + sizing** changes that let WL-11
> run 3-way concurrent GPU-batched decode (the goal) while fitting the **27.6 GB
> UMA** ceiling, with MTP speculative decode (spec_k=2) intact and **zero engine
> code change**. Every number below is from a measured fit-probe, not an estimate.

This log records the **actual landed engine configuration**. At the time this
log was written (2026-06-12), it deliberately differed from the roofline ideal
in the sibling spec, which — under its since-superseded Q5_K_M revision —
assumed `draft_tokens_N=1` and mandatory TurboQuant; the shipped engine instead
ran **spec_k=2** and **TurboQuant OFF** (bf16 KV) for quality. The spec
(`wl-11-128k-3session-q4km.md`) was rewritten on 2026-06-15 to the UD-Q4_K_M
canonical operating point (MTP k=2, bf16 KV, TurboQuant optional), which now
matches this log's landed configuration — the divergence described above is
historical, not current. TurboQuant is **not** re-enabled here — it is a known
quality regression for this model and is out of scope.

---

## 1. Workload shape & goal

- **Shape:** one ~102K shared leading prefix, prefilled once by a radix warm-seed
  ("leader"); then **3 follower sessions** share that prefix and each emit up to
  **28K output tokens**.
- **Goal:** run the 3 followers **concurrently** (`--max-concurrent 3`) so the
  engine's multi-sequence **GPU-batched decode** path engages. At `mc=1` the
  followers ran sequentially and batched decode never activated.
- **Hard constraints (unchanged):** 28K I/O per session is fixed; MTP on,
  spec_k=2; kernels untouched; no TurboQuant; must fit the **28262 MB** (27.6 GB)
  physical UMA commit ceiling and must not regress TPS.

The binding gate is a **UMA physical-commit OOM at the FIRST batched-verify
cycle**. The KV slab is preallocated at init and the 3×28K tails fill *into* it
without growing it, so **first-verify peak = steady-state peak = length-invariant**.
A short fit-probe is therefore decisive — no full 28K run is needed to test fit.

---

## 2. The landed optimizations

| # | Optimization | Knob | Effect |
|---|---|---|---|
| 1 | Enable concurrent batched decode | `--max-concurrent 3` | 3 followers decode together → GPU batched-decode path engages (the goal) |
| 2 | Pin FA KV pool at the no-offload floor | `--pool-blocks 2969` | stops mc from ballooning the KV slab to 3× (`3*2969`≈12 GB); pins it at `ceil(190000/64)=2969`≈4.08 GB — one shared-prefix copy (radix) + 3 suffixes |
| 3 | Shrink the GDN snapshot slab | `LAIATH_GDN_SNAPSHOT_SLOTS=7` | init-time slab 753.6 MB (default 12) → 439.7 MB = **−314 MB resident** (the reclaim that closes the fit gap) |
| 4 | Keep the reuse boundary resident in the small pool | `LAIATH_GDN_RESERVED_LIVE=4` | raises GDN `cache_region` to 3 so the ~102K prefix snapshot stays **resident** → all 3 followers reuse it from memory (no disk, no re-prefill) |

Opts 1–2 are `server_args` in the CI profile
(`Q4_K_M-RADIX-MTP-TQ-WL11.json`, PR #698). Opts 3–4 are **process env** set by
the WL-11 run (the engine profile only emits `server_args`). Offload is
**OFF** (`LAIATH_NVME_OFFLOAD_DIR` unset).

---

## 3. The `RESERVED_LIVE` change — reason & impact (focus)

### 3.1 Why a smaller pool alone breaks, and why this knob fixes it

The GDN snapshot pool is **one fixed `malloc_shared` slab** sized for `num_slots`
at init; runtime spilling never `free`s a slot, so the only way to shrink the
**resident** slab is to allocate fewer slots (Opt 3). The risk of fewer slots is
**prefix-reuse collapse**: if the geometric-ladder eviction loses the ~102K
boundary snapshot, every follower must re-prefill the full 100K → FA-pool
exhaustion at 0 decoded tokens → TPS catastrophe.

The variable that governs whether the boundary survives is **not `num_slots`** but
the **cache region**:

```
cache_region   = num_slots − reserved_live          (gdn_state_pool.rs cache_capacity)
reserved_live  = clamp(value, max = num_slots − 1)   (gdn_reserve.rs:23-28)
max_boundary_snaps = min(pool_cap, BOUNDARY_CAP=4, cache_region)   (session_cache.rs:1886)
```

> Source paths: the three files above are under
> `laiath/crates/laiath-engine-base/src/model/`; `lib.rs` is at the crate root
> `laiath/crates/laiath-engine-base/src/lib.rs`; `state.rs` is in the sibling
> crate `laiath/crates/laiath-engine/src/state.rs`.

The default `reserved_live = mc+4`. Substituting it gives the **old** rule
"`num_slots ≥ mc+8`" — i.e. the old rule baked in the default `reserved_live` and
presented a two-knob invariant as a one-knob slot floor. Lowering `reserved_live`
**raises** `cache_region` directly (`lib.rs:1163` "explicit RESERVED_LIVE wins"),
which is the memory-cheap way to keep the ladder deep in a small pool.

At `SLOTS=7`:
- **Default** `reserved_live = mc+4 = 7` → clamps to `num_slots−1 = 6` →
  `cache_region = 1` (thin; the single cache slot can be taken under Live
  admission pressure, evicting the boundary).
- **`RESERVED_LIVE=4`** (`=mc+1`) → `cache_region = 7−4 = 3` → a **3-deep resident
  ladder including the ~102K tip**. Decode needs 3 live + 1 restore-scratch ≈ 4
  slots; `3 (ladder) + 4 (reserved) = 7` — tight but sufficient (proven below).

Follower restore **prefers a resident slot over disk** (`state.rs:5307`
resident-first, `.or_else`→disk). With offload OFF the disk-id set is empty, so a
full-prefix follower is always served from a **resident** slot → **zero disk I/O,
zero re-prefill**.

### 3.2 Relationship to PR #696 (why `SLOTS=7` is reachable at all)

The "`≥ mc+8`" floor was also a **pre-#696** artifact. Before PR #696 the geometric
ladder only fired when `pending_snapshots ≥ BOUNDARY_CAP(4)`, so any
`cache_region < 4` froze the ladder and capped reuse at `cache_region × chunk`.
**PR #696** bounds `max_boundary_snaps = min(4, cache_region)`, so the ladder now
fires at **any `cache_region ≥ 1`**. The binding invariant became `cache_region ≥ 1`
(robustly ≥ the boundary depth WL-11 needs), which is what makes dropping to
`SLOTS=7` viable. This change builds on #696; it does not replace it.

### 3.3 Impact summary

- **Memory:** enables the −314 MB slab reclaim (Opt 3) **without** prefix-reuse
  collapse → the fit (next section).
- **TPS:** none lost. The boundary stays resident, so reuse is full and decode
  batching is unaffected. `spec_k=2` and the kernels are untouched.
- **Supersedes:** the "`LAIATH_GDN_SNAPSHOT_SLOTS ≥ mc+8`" rule of thumb. The
  correct, minimal invariant is `cache_region = num_slots − reserved_live ≥ 1`
  (post-#696); trade slot count for `reserved_live` when memory is tight.

---

## 4. Memory analysis

Verify-peak resident inventory (MB), default-12 FAIL vs landed-7 PASS:

| Tag | SLOTS=12 (FAIL) | **SLOTS=7 (PASS)** | Note |
|---|---|---|---|
| weights | 21153.9 | 21153.9 | fixed (21 GB Q4_K_M) |
| kv | 4082.6 | 4082.6 | `pool_blocks` preallocated; **independent of max_ctx & output length** |
| **gdn** | **753.6** | **439.7** | ← the only changed buffer; **−314 MB** |
| mtp | 455.9 | 455.9 | fixed arena |
| scratch | ~305 | ~305 | verify SoA, scales with m=3, not ctx |
| other | ~243 | ~243 | init reserves + retag residue |
| **device peak** | **27383.6** | **27065** | |
| ceiling | 28262 | 28262 | 27.6 GB UMA physical |
| **margin** | **over/at line** | **+1197 (1.2 GB)** | |

The peak drop (≈318 MB) matches the slab reclaim (314 MB). `weights + kv` ≈ 25.2 GB
is the incompressible floor; GDN was the only buffer that could be safely trimmed.
Every larger lever was rejected: `spec_k=1` / kernel change (TPS, forbidden), bf16
snapshots (precision loss, same class as banned TurboQuant), `pool_blocks` below
2969 (working set already at floor), `FAST_ROLLBACK=0` (batched path has no replay
fallback → aborts).

**Length-invariance:** the peak occurs at the first batched-verify, which all 3
sessions cleared; KV/GDN/MTP/scratch are all fixed-size → the 1500-token probe fit
holds for the full 28K budget.

---

## 5. Performance analysis

Fit-probe: 1500-token budget, warm-seed ~102K, 3 concurrent streaming sessions.

| Metric | Measured | Verdict |
|---|---|---|
| `m3_batched_gpu` | **true**, 526–538 batched steps | 3-way batched GPU decode **engaged** (primary goal) |
| `m2_radix_hit` / `m2_radix_matched_tokens` | true / **101376** | full-prefix resident reuse |
| `actual_prefill` (per follower) | **850–1030** | only own increment — **no 100K re-prefill collapse** |
| `decode_tps_sys` (aggregate) | **~19.9 tok/s** | ~6.7/session ×3 ≈ **3× single-session** |
| MTP (spec_k=2) | drafted ~1052–1076 / accepted ~964–976 (raw) | speculation path intact & unaffected |

- **Batching is the win:** ~3× aggregate TPS confirms the three sessions share one
  batched kernel dispatch rather than serializing.
- **Reuse is free:** `actual_prefill` ≈ 850–1030 proves the 102K prefix is restored
  from a resident slot — direct evidence that `RESERVED_LIVE=4` dodged the collapse.
- **MTP efficiency:** report the authoritative **per-tier real α ≈ 0.67–0.78**; do
  not read the raw accepted/drafted ratio as a >0.9 acceptance rate.

---

## 6. NVMe-offload verdict (recorded)

Offload was explored end-to-end and **NOT used**. It cannot shrink the init slab
(spilling frees 0 physical bytes — only `num_slots` shrinks it), and offload-ON
drove ~200 synchronous d2h spills on the GPU compute queue during prefill
(≈13 GB write burst) plus a decode-start trim before the first token → a multi-minute
**leader stall** (not OOM). Resident reuse achieves the same fit with **zero disk
I/O**, so offload is the wrong tool *for this usage*. It remains the correct
mechanism for the general "small pool that cannot keep the reuse boundary resident"
case, but that needs a scheduling code change (sparse prefill capture + async spill
queue + pin reuse boundary) and is **deferred, not required** for WL-11.

---

## 7. Required process env for the WL-11 run

The CI profile (`workloads/ci-profiles/Q4_K_M-RADIX-MTP-TQ-WL11.json`) emits only
`server_args`; the GDN knobs are **process env** that the WL-11 run
must set. Required process env:

```bash
# WL-11 required process env
LAIATH_USABLE_VRAM_MB=76000      # mc=3 guard over-projects; old 55000 would reject
LAIATH_PREFILL_CHUNK_SIZE=512
LAIATH_GDN_SNAPSHOT_SLOTS=7      # shrink GDN slab to 439.7 MB (-314 MB vs default 12)
LAIATH_GDN_RESERVED_LIVE=4       # cache_region = 7-4 = 3 -> ~102K boundary stays resident
# LAIATH_NVME_OFFLOAD_DIR must remain UNSET (offload OFF)
```

`server_args` (from the profile, do not duplicate as env):
`--mtp-gguf {mtp_gguf} --max-concurrent 3 --max-ctx 190000 --pool-cushion 1 --pool-blocks 2969`.

> Migration note: the prior guidance set `LAIATH_GDN_SNAPSHOT_SLOTS=12` (or 8) with
> no `RESERVED_LIVE`. Replace it with `SLOTS=7` + `RESERVED_LIVE=4`. This is a pure
> env change — no engine rebuild needed.

---

## 8. Verification status & caveats

- ✅ **Memory fit** — proven by fit-probe (`mem_peak_device_mb=27065`, 1.2 GB
  margin). The reclaim is deterministic slab arithmetic (slot count × 62.8 MB), so
  the conclusion is robust.
- ✅ **Batched decode + resident reuse + MTP** — all confirmed in the same probe.
- ⏳ **Concurrent-cold (leader-election, no warm-seed)** — the probe warm-seeded the
  leader (the intended WL-11 shape). The cold-elect path has slightly different
  Live-slot pressure during prefill; confirm there too.
- ⏳ **Full 28K-budget CI run** — exercises length-invariance end-to-end on the
  clean release binary. This is the authoritative TPS/correctness validation;
  memory is already settled by §4.

The full chronological investigation (lever matrix, offload stall root-cause with
file:line, corrected design) is preserved as TEMP commits on the
`wl11-investigation-temp` branch — working log
`wl11-mc3-decode-batching-memory-wall.md` (on that branch only), intentionally NOT merged
to main (reference-only).
