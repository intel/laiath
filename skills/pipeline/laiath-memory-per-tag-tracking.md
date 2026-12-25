# LAIATH Memory Per-Tag Tracking Skill (S-547)

Per-tag VRAM byte accounting at the L1 FFI seam (`laiath-kernels`). The
tracker is **always-on** (no cargo feature flag) and runs under a hard
bench gate of p99 < 100 ns/op per allocation.

---

## Quick start

```rust
use laiath_kernels::vram_tracker::{self, Tag};

// Read the live per-tag breakdown (returns [(Tag, current, peak, live_allocs); 6]):
let snap = vram_tracker::snapshot_by_tag();
for (tag, cur, peak, live) in snap.iter() {
    println!("{}: cur={} peak={} live_allocs={}", tag.as_str(), cur, peak, live);
}

// Pool feedback — is Tag::Kv > 80% of its 8 GB budget?
let p = vram_tracker::tag_pressure(Tag::Kv, 8 * 1024 * 1024 * 1024);
if p.ratio > 0.8 { /* evict */ }
```

From `/v1/metrics` (cross-cdylib pull, see S-549 for the gauge surface).

---

## When to invoke

- **OOM triage** — need per-subsystem breakdown to decide what to evict / shrink.
- **Memory regression review** — comparing per-tag bytes before/after a PR.
- **Pool eviction wiring** — using `tag_pressure()` to feed eviction policy.
- **Bench analysis** — `peak_vram_mb` CSV column in `laiath-bench` reads this.

---

## Tag taxonomy (closed set, 6 members)

```rust
pub enum Tag {
    Weights     = 0,  // model weights arenas (load-time, persistent)
    Kv          = 1,  // KV cache (FA pool blocks, session caches, shared_kv_backing)
    Gdn         = 2,  // GDN state pool, gdn_pertok buffers
    Mtp         = 3,  // MTP scratch (bp_scratch), MTP block tables
    ExpertCache = 4,  // MoE expert weight cache
    Other       = 5,  // everything else; fallback for unmapped scopes
}
```

Tags are intentionally **closed-set**: extending requires a deliberate
PR + `scope_to_tag` map update. This prevents tag-cardinality explosion
in Prometheus gauges.

---

## API surface

### Always-on counters

```rust
use laiath_kernels::vram_tracker;

// Direct tagged write (FFI-seam callsites: gpu.rs DeviceBuffer/Arena/raw_malloc)
vram_tracker::record_alloc_tagged(bytes, vram_tracker::Tag::Kv);
vram_tracker::record_free_tagged(bytes, vram_tracker::Tag::Kv);

// Untagged (back-compat) — routes to Tag::Other
vram_tracker::record_alloc(bytes);
vram_tracker::record_free(bytes);
```

### Snapshot reads

```rust
// Flat global
let (current, peak) = vram_tracker::snapshot();
let live_count = vram_tracker::live_allocs();

// Per-tag breakdown (6 tags × (current_bytes, peak_bytes, live_allocs))
let by_tag: [(Tag, usize, usize, u64); 6] = vram_tracker::snapshot_by_tag();

// Cumulative lifetime totals (monotonic; never decrease) — global derived sums
let (alloc_total, free_total) = vram_tracker::cumulative_byte_totals();
let (alloc_events, free_events) = vram_tracker::event_counts();
let n_events = vram_tracker::total_events();

// Per-tag cumulative breakdown
let by_tag_bytes: [(Tag, usize, usize); 6] = vram_tracker::cumulative_byte_totals_by_tag();
// returns (tag, alloc_bytes_total, free_bytes_total) per tag
let by_tag_events: [(Tag, usize, usize); 6] = vram_tracker::event_counts_by_tag();
// returns (tag, alloc_count, free_count) per tag
```

Cumulative bytes per tag derive `mean_allocation_size` = `alloc_bytes / alloc_count`:
useful for capacity planning (decides page sizes, arena sizes).

### Pool budget-pressure helper

```rust
let pressure = vram_tracker::tag_pressure(Tag::Kv, /* budget_bytes = */ 8 * 1024 * 1024 * 1024);
// pressure.ratio: f32          // current / budget
// pressure.headroom_bytes: usize
// pressure.peak_bytes: usize
// pressure.current_bytes: usize
// pressure.budget_bytes: usize

// Find tags above some threshold (returns sorted descending)
let mut budget_map = [(Tag::Weights, 16_000_000_000), (Tag::Kv, 8_000_000_000), /* ... */];
let hot = vram_tracker::tags_above_pressure(budget_map, /* threshold = */ 0.8);
for p in hot { /* evict / spill logic */ }
```

### Pinned host (segregated from device tags)

```rust
let (cur, peak, live_allocs) = vram_tracker::host_pinned_snapshot();
let (alloc_total, free_total, alloc_cnt, free_cnt) = vram_tracker::host_pinned_cumulative();
```

### External summary sink (cross-cdylib observability)

`dump_summary()`'s output (summary line + per-tag leak events + host_pinned leak)
is mirrored through a registered `SummarySink` callback in addition to
stderr / tracing. This enables the `LAIATH_MEMTRACE_LOG` file sink in
`laiath-engine-base/src/memtrace.rs` to capture full per-tag detail,
even when the events are emitted from inside the engine cdylib (where
`tracing` subscriber state does not propagate across the dlopen boundary).

```rust
// In laiath-kernels::vram_tracker:
pub type SummarySink = fn(std::fmt::Arguments<'_>);
pub fn set_summary_sink(sink: SummarySink);   // first-wins; OnceLock-backed
```

The dependency-inversion seam preserves `docs/architecture/authoritative-architecture.md` §2.0: `laiath-kernels`
exposes the abstraction (function-pointer type + setter); `laiath-engine-base`
injects the concrete sink (`file_log`) at startup. `laiath-kernels` has
no upward LAIATH dep and no file I/O of its own.

Registration is automatic on first `memtrace_alloc!` / `memtrace_free!`
macro invocation (chained off `file_sink()` OnceLock init in
`laiath-engine-base/src/memtrace.rs`), with a belt-and-suspenders
explicit `install_summary_sink()` call at `forward.rs:2293` before
`dump_summary()` runs. Operators don't need to do anything beyond setting
`LAIATH_MEMTRACE_LOG=<path>`.

Sink-line format uses raw bytes (not MB):

```
memtrace.summary events=148 gpu_alloc=20971520 gpu_free=4194304 gpu_live=16777216 gpu_peak=20971520 host_alloc=0 ...
vram_tracker.summary current=16777216 peak=20971520 peak_upper_bound=20971520 | tags weights=16777216 kv=0 gdn=0 mtp=0 expert_cache=0 other=0 | host_pinned cur=0 peak=0 allocs=0
WARNING vram_tracker.leak tag=weights live_bytes=16777216 live_allocs=1
WARNING vram_tracker.leak scope=host_pinned live_bytes=4096 live_allocs=1
```

Stderr lines stay in MB for human readability; sink lines stay in bytes for
log-parsing arithmetic. `peak` vs `peak_upper_bound` semantics: see
"What `peak` actually measures" below.

### Reset semantics

```rust
// Resets `peak` and per-tag peaks to current. Does NOT reset cumulatives.
vram_tracker::reset_peak();
```

The bench harness at `laiath-bench/src/int4_pure.rs:1802` calls
`reset_peak` between runs — extended in PR-1 to cover per-tag peaks too.

---

## Macro auto-tagging

Existing `memtrace_alloc!` / `memtrace_free!` macros at 17 callsites
in `laiath-engine-base/src/model/*.rs` automatically route through
`vram_tracker` via `scope_to_tag`. Callsites use the scope string;
the macro picks the tag:

```rust
memtrace_alloc!(scope = "weights.layer_arena", bytes = total, device = "gpu");
// → vram_tracker::record_alloc_tagged(total, Tag::Weights)
// + tracing::debug!(target: "laiath::memtrace", scope = "...", op = "alloc", ...)
```

Adding a new callsite with an unrecognized scope falls through to
`Tag::Other`. A CI unit test (`memtrace.rs::scope_to_tag_*`) enumerates
all in-tree scope literals; if you add a new prefix, update
`scope_to_tag` and the enumeration test.

Current `scope_to_tag` mapping (alphabetical, longest-prefix-first):

| Scope prefix | Tag |
|---|---|
| `weights.*` | Weights |
| `expert_cache.*` | ExpertCache |
| `shared_kv_backing*` | Kv |
| `session_cache.fa_*` | Kv |
| `session_cache.mtp_*` | Mtp |
| `session_cache.gdn_*` | Gdn |
| `session_cache.*` (catch-all) | Kv |
| `gdn_state_pool.*` | Gdn |
| `mtp.*` | Mtp |
| `scratch.*` | Other |
| (else) | Other |

---

## Cost model

Per-alloc overhead at the FFI seam (`gpu.rs:626/773/977` + their free
counterparts) is ~65 ns/op (uncontended; PR-1 bench measured 23 ns/op
pre-amendment, 65 ns/op post-amendment with cumulative counters).
Budget: 100 ns/op p99 (hard gate). At PRD workload (10²–10⁴ allocs/s),
absolute CPU overhead is < 0.07%.

Atomic shape: `Ordering::Relaxed` for counters + `fetch_max` CAS-loop
for peak updates. Per-thread accumulators were considered but not
needed at the observed allocation frequency.

---

## What `peak` actually measures (read this before using it)

`peak` (and `peak_bytes` per tag) is **FFI byte-bookkeeping**, not
physical memory residency. It tracks `max(Σ alloc_bytes − Σ free_bytes)`
across calls to `record_alloc_tagged()` / `record_free_tagged()` — that's
all.

**`peak` CAN exceed physical GPU/system memory and that is not a bug.**
On a 32 GB UMA host with ~27.7 GB GFX budget the tracker has been
observed at **55 GB** `peak` during WL-02 (35B Q4_K_M load + multi-turn
inference). Three reasons it can exceed physical bound:

1. **Lazy page-backing**. `sycl::malloc_device(N)` returns a pointer
   that reserves virtual address space; physical pages commit on
   first-touch. We record `N` bytes at alloc time regardless of how
   many pages actually get committed.
2. **Transient AOS + SOA double-pin during model load**. K-quant
   transform briefly holds both the AOS source arena and the SOA
   destination on device before the AOS arena is dropped. Steady state
   is single-copy; `peak` captures the transient.
3. **WDDM paging on Windows**. The Windows display driver can spill GPU
   allocations to "shared" GPU memory (system RAM) and from there to
   pagefile (disk). Our live count doesn't drop when this happens — the
   allocation handle is still alive, just not resident.

### Choose the right metric for the question

| Question | Use this | Source |
|---|---|---|
| "Which subsystem holds bytes right now?" | `snapshot_by_tag()` → `current` field | this skill |
| "Cumulative bytes ever allocated by tag (for `rate(...)` queries)?" | `cumulative_byte_totals_by_tag()` | this skill |
| "Highest tracked live total during my run?" | `snapshot().1` (= the `peak` field) | this skill — but **not** a physical bound |
| "Highest physical RAM the process ever held?" | `laiath_peak_host_rss_bytes` (process RSS, host side) | S-549 (`/v1/metrics`) |
| "Is WDDM currently evicting to shared / pagefile?" | Task Manager → GPU → Shared GPU memory; or `perfmon` GPU process counters | external; LAIATH does not surface this today |
| "Which specific allocation just got evicted?" | ETW (`wpr -start GPU`) + offline join on `memtrace.log` by `(timestamp, bytes)` | external + memtrace.log (S-548) |

### Two peak flavors in the file-sink line

`dump_summary()` writes BOTH:

```
vram_tracker.summary current=X peak=G peak_upper_bound=U | tags ...
```

- **`peak`** (G) = global high-water-mark, maintained by a CAS-loop
  `fetch_max` on a single counter. Equals the largest live total that
  **actually occurred at some wall-clock instant**. Matches the
  adjacent `memtrace.summary gpu_peak=` value bit-exactly, and matches
  OS peak-working-set semantics. **Use this as the canonical "peak".**
- **`peak_upper_bound`** (U) = `Σ per_tag_peak`. ≥ G in general,
  because per-tag peaks can land at different instants. Conservative
  upper bound for "if every tag had peaked simultaneously" — useful
  for capacity-planning headroom calculations, but the value itself
  may correspond to no wall-clock instant. **Do not use as the
  canonical peak.**

(History: pre-PR-#449 the sink line emitted only `peak=<peak_upper_bound>`
under the `peak=` label, which was misleading — see #449 for the fix.)

---

## Common pitfalls

1. **Adding a tag without updating `scope_to_tag`**: new callsite will
   silently fall through to `Tag::Other` — operators will see `Other`
   growing and not know why. Always update the map + the enumeration
   test.
2. **Calling `record_alloc` outside the FFI seam**: if you instrument
   a higher-level path that already passes through `gpu.alloc` /
   `DeviceBuffer::new` / `DeviceArena::new` / `raw_malloc_device`, you
   double-count. Either route through the macro (which is fine — it's
   the only path callers should use above L1) or directly call
   `record_alloc_tagged` only at NEW FFI sites.
3. **`reset_peak()` resets the per-tag peaks but NOT the cumulatives**:
   bench harness expectations confirmed (PR-1 amendment). The
   `__reset_for_test` test helper DOES reset everything.
4. **`Tag::Other` swelling**: usually means a new alloc path that the
   `scope_to_tag` map doesn't recognize. Grep for new `memtrace_alloc!`
   callsites; check the scope string against the map; add a prefix.

---

## Reference paths

- Source: `laiath/crates/laiath-kernels/src/vram_tracker.rs`
- Bench: `laiath/crates/laiath-kernels/benches/vram_tracker_bench.rs`
- Macros: `laiath/crates/laiath-engine-base/src/memtrace.rs` (`scope_to_tag`)
- Callsites: `laiath/crates/laiath-engine-base/src/model/{forward,weights,mtp,shared_kv_backing,gdn_state_pool,expert_cache}.rs`
- FFI seam (always tracked): `laiath/crates/laiath-kernels/src/gpu.rs` (`DeviceBuffer`, `DeviceArena`, `raw_malloc_device`/`raw_free_tracked`, `HostBuffer`)
- `docs/architecture/authoritative-architecture.md` §2.0 (kernels-no-deps invariant — vram_tracker stays L1)
- ~~K-084~~ §5 (peak-VRAM tracker spec — deleted, no replacement, see issue #1177)
- Prometheus surface: `laiath/crates/laiath-api/src/handlers/metrics.rs` (`emit_per_tag_vram_gauges`)
