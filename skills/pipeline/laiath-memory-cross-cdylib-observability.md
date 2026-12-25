# LAIATH Memory Cross-cdylib Observability Skill (S-550)

> **⚠️ ABI v0.7 cleanup (2026-05-30).** This skill cites
> `engine_recent_tier2_evicts` (v0.4) as the precedent template for
> any future cross-cdylib observability verb. That verb was REMOVED in
> ABI v0.7 alongside the session-level tier cache. The surviving
> precedent is `engine_vram_snapshot` (v0.5+) — same shape (FFI verb
> returning a `RVec`/struct over the abi_stable boundary), still
> live. Update worked examples accordingly.

How to expose engine-cdylib internal memory state (counters, snapshots,
events) to `laiath-api.exe` across the dlopen boundary. Three mechanisms
exist; this skill is the decision matrix.

---

## Quick start

Pick by **who's reading**:

```text
Reader = Prometheus / HTTP handler          → ABI verb pull (see §"Mechanism 2")
Reader = CI workflow / offline grep         → File sink LAIATH_MEMTRACE_LOG (§"Mechanism 1")
Reader = in-process callback (test/api fmt) → SummarySink (§"Mechanism 3")
```

Latest precedents:
- ABI verb: `engine_vram_snapshot` (ABI v0.5) in `laiath-engine-abi/src/root.rs:144-160`
- File sink: `LAIATH_MEMTRACE_LOG=<path>`; producer = `memtrace::file_log()` in `laiath-engine-base/src/memtrace.rs:116-127`
- SummarySink: `vram_tracker::set_summary_sink(fn(Arguments<'_>))` in `laiath-kernels/src/vram_tracker.rs:38-51`

---

## When to invoke

- **Adding a new engine→api counter / snapshot** for `/v1/metrics` or `/v1/stats`.
- **Designing a new ABI verb** — need the versioning rules + recipe.
- **Debugging "the gauge returns 0"** — almost always cross-cdylib static
  duplication (design trade-off DT-003). Read §"Why this skill exists" first.
- **Producer is in engine cdylib but rendering belongs to api or test** —
  use SummarySink dependency-inversion pattern (`docs/architecture/authoritative-architecture.md` §2.0 layering).

---

## Why this skill exists

`laiath-api.exe` loads `laiath_engine.dll` at runtime via
`abi_stable::RootModule::load_from_file`. The two binaries each carry an
**independent static-data segment** for every rlib they both link
(design trade-off DT-003 — "laiath-engine-base rlib static duplication"). That
means:

- `laiath-kernels::vram_tracker::TRACKER` exists **twice** at runtime —
  once in api-exe's image, once in engine.dll's image.
- The engine cdylib does all real USM allocations, so the engine-side
  `TRACKER` is the one with real numbers; the api-side `TRACKER` is
  permanently zero.
- `laiath_kernels::fallback::*` counters duplicate the same way.

Adjacent pitfall (same root cause):

- `tracing-subscriber`'s registry is also a `static`. The subscriber
  mounted in api-exe's `init_logging` **does not** receive events
  emitted from inside engine.dll. So a `tracing::trace!` /
  `tracing::debug!` event from `laiath_engine_base::memtrace` or
  `laiath_cache::memory` lands in *engine's* (empty) subscriber and is
  dropped. The `MetricsLayer` we mount api-side only captures events
  emitted by api-side code (currently nothing of memory interest).

Direct reads from api-side will return wrong numbers. Surfacing
engine-side state needs one of the three mechanisms below.

---

## Mechanism matrix

| Mechanism | Writer | Reader | Latency | Format owner | Use when |
|---|---|---|---|---|---|
| **File sink** `LAIATH_MEMTRACE_LOG` | engine-side: every macro / dump call appends + `sync_data` | offline parser (CI / debugger) | async; one fsync per line | engine | Forensic / leak hunt; CI evidence capture; debugging cases where api isn't running |
| **ABI verb pull** | engine-side: function-pointer in `EngineRoot` prefix | api-side: synchronous call from request handler | live, microseconds | api (interprets `R*` types) | Operator-facing endpoints (`/v1/metrics`, `/v1/stats`) that need a snapshot **now** |
| **SummarySink callback** | engine-side: calls a registered `fn(Arguments<'_>)` | api-side or test: provides the fn pointer | live, microseconds (single thread) | sink owner (test / api) | When the producer (`dump_summary`) is engine-internal but the **rendering** belongs to api or test, and you want to avoid wiring a new ABI verb |

Pick mechanisms by reader's need first:

```
Is the reader a Prometheus scrape / HTTP handler?
  └─ YES → ABI verb pull
Is the reader a CI workflow / offline parser?
  └─ YES → File sink
Is the reader inside the same process but needs producer-driven push?
  └─ YES → SummarySink (caveat: engine producer must trigger the call)
```

Then sanity-check write-side cost — file sink does I/O, the other two
are pointer-deref-and-call.

---

## Mechanism 1 — File sink

### Where

- Implementation: `laiath-engine-base/src/memtrace.rs::file_log` + lazy
  `file_sink()` (OnceLock-guarded `Mutex<Option<File>>`)
- Activation: env var `LAIATH_MEMTRACE_LOG=<path>` at engine cdylib
  startup; missing or invalid path = silent no-op
- Format: `[timestamp_us] <line>` — line content is producer-defined

### Adding a new event type

1. Pick a line shape — keep it greppable, key=value pairs:
   ```
   alloc gpu scope=<scope> bytes=<N> live=<N>
   summary events=<N> gpu_alloc=<N> gpu_free=<N> ...
   WARNING potential_gpu_leak=<N> bytes
   ```
2. Emit with `crate::memtrace::file_log(format_args!("..."))` from
   engine-base or any crate that depends on `laiath-engine-base`.
3. **Don't** add a separate file handle — share `file_sink()`'s
   `OnceLock` so line order across event sources is preserved.

### When this is the wrong choice

- You need the data **synchronously** in an HTTP response. File reads
  from api-side mid-request are a layering smell + ordering hazard.
- The reader needs to query "current state" with no history — file
  sink is append-only.

---

## Mechanism 2 — ABI verb pull

### Where

- ABI declaration: `laiath-engine-abi/src/root.rs::EngineRoot`
  (Prefix struct, `#[sabi(last_prefix_field)]` on the last verb)
- Type definitions: `laiath-engine-abi/src/lib.rs` (every public type
  must be `#[derive(StableAbi)]`; every public enum must be
  `NonExhaustive`-wrapped per ADR-2)
- Engine implementation: `laiath-engine/src/lib.rs::instantiate_root_module`
  (registers the fn) + `#[sabi_extern_fn]` body
- Api consumer: `laiath-api/src/handlers/metrics.rs` (or wherever the
  reader lives). Always go through `state.engine_root.as_ref()` —
  may be `None` in unit-test / in-process fallback mode.

### Adding a new verb (recipe)

Follow the precedent of `engine_recent_tier2_evicts` (v0.4) and
`engine_vram_snapshot` (v0.5):

1. **Define types** in `laiath-engine-abi/src/lib.rs` — `#[repr(C)]
   #[derive(StableAbi, Debug, Clone, Copy, Default)]` plus a
   `_reserved: [u64; N]` field for forward-compat.
2. **Move `#[sabi(last_prefix_field)]`** from the current last field
   to the new field. Append the new verb declaration after the old
   last field. **Never reorder existing fields** — that's a *major*
   ABI bump. Appending after the marker is a *minor* bump.
3. **Bump `VERSION_STRINGS`** in `EngineRootRef::VERSION_STRINGS` and
   the `ENGINE_ABI_VERSION` constant in `lib.rs`. Add an entry to the
   history docstring.
4. **Register in engine constructor**:
   `EngineRoot { ..., new_verb }.leak_into_prefix()` in
   `laiath-engine/src/lib.rs`.
5. **Implement `#[sabi_extern_fn] fn new_verb(...) -> RResult<T, EngineError>`** —
   MUST wrap body in `flatten(catch_engine_panic(|| ...))`. Return a
   zero-filled / empty value when `engine_init` hasn't completed
   (`state::engine_state()` is `None`).
6. **Consume api-side** via `state.engine_root.as_ref()?.new_verb()();`
   match on `RResult::ROk`/`RErr`; log + degrade gracefully on errors.

### Versioning rules (D-6 / ADR-2)

- Adding a field **after `last_prefix_field`**: minor bump
  (`0.4.0` → `0.5.0`). Older api-exe loading newer engine.dll is OK;
  newer api-exe loading older engine.dll panics via `missing_field`.
- Adding a variant to a `NonExhaustive` enum: minor bump.
- **Reordering**, removing fields, or changing types: major bump
  (`0.x` → `1.0`). Avoid; we have no compat path.

### When this is the wrong choice

- Data is high-volume / streaming. Each scrape pays one FFI call —
  fine for `/v1/metrics` cadence, not fine for per-token data.
- Reader doesn't actually need synchronous freshness — file sink is
  cheaper to add (no ABI bump, no schema migration).

---

## Mechanism 3 — SummarySink callback

### Where

- Type definition: `laiath-kernels/src/vram_tracker.rs::SummarySink`
  (`pub type SummarySink = fn(std::fmt::Arguments<'_>);`)
- Registration: `set_summary_sink(fn_ptr)` — OnceLock, first-wins
- Auto-registration: `laiath-engine-base/src/memtrace.rs::file_sink`
  registers `file_log` as the sink on first `memtrace_alloc!` macro
  invocation, so `vram_tracker::dump_summary()` automatically mirrors
  its output to `LAIATH_MEMTRACE_LOG` without any explicit caller
  wiring
- Manual hook: `laiath-engine-base/src/memtrace.rs::install_summary_sink`
  — called by `GpuSessionCache::Drop` (`forward.rs:2293`) before
  `dump_summary()` to cover cold-start paths where no macro has fired

### Why this exists vs ABI verb

Two scenarios where ABI verb is wrong but SummarySink fits:

- **Producer-driven push**: `dump_summary()` runs at session drop
  (engine-internal trigger), and you want the output to land in the
  same file sink the rest of `memtrace_alloc!` lines go to. Adding an
  ABI verb here would invert the trigger direction.
- **`docs/architecture/authoritative-architecture.md` §2.0 layering — `laiath-kernels` cannot depend on `laiath-engine-base`**:
  `vram_tracker` lives in L1 (kernels). Hardcoding a call to
  `engine-base::file_log` would invert the dependency. The
  `fn(Arguments<'_>)`-based registration is dependency inversion —
  `vram_tracker` knows it has *a* sink, doesn't know who provided it.

### Adding a new sink-consumer

```rust
fn my_sink(args: std::fmt::Arguments<'_>) {
    // Render however you want — write to a Mutex<Vec<String>>,
    // forward to tracing, push to a channel...
    eprintln!("custom: {args}");
}

laiath_kernels::vram_tracker::set_summary_sink(my_sink);
```

OnceLock first-wins: the engine cdylib's `file_sink()` will lose this
race if your sink registers earlier. For production add a sink that
**both** writes to the file AND your custom destination if you need
co-existence — there is no chain-of-sinks design.

### When this is the wrong choice

- Reader is in a different binary that didn't load engine cdylib — the
  fn pointer doesn't cross dlopen the same way as ABI verbs (which is
  the whole point of `abi_stable`).
- You need a return value from the reader — `SummarySink` is
  fire-and-forget.

---

## Existing ABI verbs (registry)

ABI version history at `laiath-engine-abi/src/root.rs::VERSION_STRINGS`
is authoritative. Quick reference:

| Verb | ABI | Returns | Reader |
|---|---|---|---|
| `engine_id` | 0.1 | `RString` | api startup cross-check vs `engines.toml` |
| `engine_open` | 0.1 | `RResult<REngineHandle, _>` | request lifecycle |
| `engine_poll_event` | 0.1 | `RResult<RPollOutcome, _>` | request lifecycle |
| `engine_cancel` | 0.1 | `RResult<(), _>` | request lifecycle |
| `engine_close` | 0.1 | `RResult<EngineCloseStats, _>` | request lifecycle |
| `engine_init` | 0.3 | `RResult<(), _>` | startup |
| `engine_recent_tier2_evicts` | 0.4 | `RResult<RVec<REvictRecord>, _>` | `/v1/stats` WL-06 gate |
| `engine_vram_snapshot` | 0.5 | `RResult<RVramSnapshot, _>` | `/v1/metrics` per-tag VRAM + flat + host_pinned |

Future candidates documented as gaps in S-549 / plan.md:

- `engine_kv_block_counts() -> (live_fa, peak_fa, live_mtp, peak_mtp)`
  for per-pool live/peak block-count gauges (`SharedBlockPool::live_blocks()`
  producer-side is already shipped)
- `engine_fallback_counts()` if we want the api-side ESIMD fallback
  gauges to read from engine cdylib (currently they read api-side
  fallback static, which is structurally also empty)

---

## Common pitfalls

1. **Reading any `laiath_kernels::*` or `laiath_cache::*` static from
   api-side directly returns 0.** Always go through an ABI verb if the
   producer is the engine cdylib.

2. **`tracing::Subscriber` does not cross cdylib.** Mounting a
   `Layer<S>` on the api-side registry only captures events emitted
   from code that statically links to api-exe. ~~K-086~~ events (deleted,
   no replacement, see issue #1177) from
   `laiath_cache::memory` *would* land in the engine's subscriber, not
   api's — which is empty. If you need to surface a tracing event into
   `/v1/metrics`, the producer side needs to write into a shared
   counter and ABI-verb-expose that counter (or use a file sink).

3. **Don't rely on `tracing-attached-only` paths in production**. The
   `RUST_LOG=laiath::memtrace=debug` console path was useful for
   single-binary dev; it's dead-on-arrival once engine.dll is dlopen'd.
   Use file sink or ABI verb instead.

4. **OnceLock first-wins is permanent**. If your sink registered first
   and you wanted the file sink instead, restart the process. There
   is no `unregister_summary_sink`. Tests that need isolation should
   run as separate processes.

5. **Cross-cdylib race at process exit**. The api-exe's runtime drops
   the loaded engine `RootModule` during shutdown. Don't call ABI
   verbs from api-side teardown handlers after that point — you'll
   get a use-after-free. `/v1/metrics` scrapes during graceful
   shutdown should check `state.is_ready()` first.

---

## Reference paths

- ABI surface: `laiath/crates/laiath-engine-abi/src/root.rs`
- ABI types: `laiath/crates/laiath-engine-abi/src/lib.rs`
- Engine constructor: `laiath/crates/laiath-engine/src/lib.rs::instantiate_root_module`
- File sink + SummarySink registration: `laiath/crates/laiath-engine-base/src/memtrace.rs::file_sink`, `install_summary_sink`, `file_log`
- SummarySink type + register: `laiath/crates/laiath-kernels/src/vram_tracker.rs::SummarySink`, `set_summary_sink`, `write_to_sink`
- Api consumer pattern: `laiath/crates/laiath-api/src/handlers/metrics.rs::pull_engine_vram_snapshot`, `json_stats`
- design trade-off DT-003 (static-duplication discussion)
- `docs/architecture/authoritative-architecture.md` §3.8 + §3.10 (api-exe ↔ engine-cdylib boundary)
