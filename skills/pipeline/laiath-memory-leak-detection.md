# LAIATH Memory Leak Detection Skill (S-548)

How to detect and diagnose VRAM / pinned-host memory leaks using the
unified memory tracking infrastructure at session-cache drop.

---

## Quick start

`LAIATH_MEMTRACE_LOG` is read only by a build with the `diagnostics` cargo feature (for example `cargo build --release -p laiath-api --features sycl,http,diagnostics`); a shipped build ignores it.

```bash
# 1. Launch with file sink enabled.
mkdir -p .laiath/tmp
LAIATH_MEMTRACE_LOG=.laiath/tmp/memtrace.log ./laiath-api --gguf <model> ...

# 2. Run your workload; each GpuSessionCache::Drop appends a summary.

# 3. Grep for leaks.
grep "WARNING vram_tracker.leak" .laiath/tmp/memtrace.log
grep "potential_gpu_leak" .laiath/tmp/memtrace.log

# 4. Inspect per-tag breakdown at last session drop.
tail -n 5 .laiath/tmp/memtrace.log | grep "vram_tracker.summary"
```

Cross-check at runtime via `/v1/metrics` (`laiath_vram_live_allocs_tagged{tag=...}`).

---

## When to invoke

- **CI / nightly memory assertion** — `live_bytes == 0` at session teardown.
- **Operator reports growing VRAM** over time (cross-session leak).
- **PR review** — new feature has a suspected leak; need a localized
  signal (which tag) before reaching for a profiler.
- **Bench regression** — `peak_vram_mb` rising over iterations when
  it should be flat.
- **Audit MemTracer↔vram_tracker invariant** — confirm
  `MT.gpu_live == VT.current` at session drop.

---

## Signals available

### 1. Structured leak event at session-cache drop

`vram_tracker::dump_summary()` is called from `GpuSessionCache::Drop`
at `laiath-engine-base/src/model/forward.rs:2293`. For each tag where
`current_bytes > 0` at that moment, it emits:

```rust
tracing::warn!(
    target: "laiath::memtrace",
    event = "leak",
    tag = "kv",                    // or weights, gdn, mtp, expert_cache, other
    live_bytes = 12345678,
    live_allocs = 42,
);
```

Three independent capture paths cover different deployment scenarios:

**Path A — in-binary tracing subscriber.** TRACE-level event captured by
the api binary's tracing subscriber when leak detection runs api-side:
```bash
RUST_LOG=info,laiath::memtrace=warn ./laiath-api ...
```
Limitation: tracing subscriber state does NOT propagate across the cdylib
boundary. Events emitted from inside the engine cdylib (which is where
`forward.rs:2293` actually runs) are silently dropped on this path.

**Path B — `LAIATH_MEMTRACE_LOG` file sink (cross-cdylib).** Bypasses
the tracing subscriber entirely. Catches events from anywhere in the
process, including the engine cdylib:
```bash
LAIATH_MEMTRACE_LOG=.laiath/tmp/memtrace.log ./laiath-api ...
```
File content includes EVERY `memtrace_alloc!`/`free!` event (alloc/free
lines with `live=...`) plus, at session drop, the full per-tag summary
and per-tag leak warnings via the `vram_tracker::SummarySink` callback
(see S-547 § "External summary sink"). Sample:
```
[ts_us] alloc gpu scope=weights.layer_arena bytes=16777216 live=16777216
[ts_us] free  gpu scope=mtp.bp_scratch bytes=4194304 live=12582912
[ts_us] memtrace.summary events=N gpu_alloc=... gpu_live=... ...
[ts_us] vram_tracker.summary current=16777216 peak=... peak_upper_bound=... | tags weights=16777216 kv=0 gdn=0 mtp=0 expert_cache=0 other=0 | host_pinned cur=0 peak=0 allocs=0
[ts_us] WARNING vram_tracker.leak tag=weights live_bytes=16777216 live_allocs=1
```
Use this path for **production / CI leak detection** — it's the only
way to see engine-cdylib events.

**Path C — stderr.** Always-on; human-readable. `dump_summary()` prints
`[memtrace.summary]` + `[vram_tracker.summary]` lines (MB-rendered) plus
per-tag leak `tracing::warn!` events (if a subscriber is installed) at
every session drop. Use for ad-hoc debugging.

### 2. Stderr summary at session-cache drop

`dump_summary()` also prints a single line to stderr:

```
[memtrace.summary] events=N | gpu: alloc=X.X MB freed=Y.Y MB live=Z.Z MB peak=P.P MB | host: alloc=... freed=... live=... peak=...
[vram_tracker.summary] tag={weights:..,kv:..,gdn:..,mtp:..,expert_cache:..,other:..} MB; live_total=L.L MB; peak=P.P MB; peak_upper_bound=U.U MB; host_pinned: live=H.H MB peak=Q.Q MB allocs=A
```

The `live=Z.Z MB` field should be ≈ 0 after a clean session drop. Any
non-zero value indicates outstanding allocations attributable to the
session that just dropped.

### 3. Prometheus history

`/v1/metrics` exposes per-tag, host-RSS, and KV-block counters. For
cross-session leak detection, use Grafana / Prometheus rate / delta
functions:

```promql
# Per-tag VRAM growth over the last hour
increase(laiath_peak_vram_bytes_tagged{tag="kv"}[1h])

# Net KV blocks allocated but not reclaimed (a true leak signal)
laiath_api_kv_block_alloc_total - laiath_api_kv_block_free_total
```

### 4. Cross-validation invariant (CI)

The unit test `memtrace::tests::memtrace_macro_cross_validation_invariant`
in `laiath-engine-base/src/memtrace.rs` asserts that
`vram_tracker.live_total >= instrumented_callsite_live_bytes` at all
times. Run via:

```bash
cargo test -p laiath-engine-base --lib memtrace --features memtrace
```

When this test fails: `vram_tracker` is undercounting some allocation
path — investigate the FFI seam for a new bypass.

---

## Diagnostic flow

### Step 1 — confirm a leak exists

After a known-clean session shutdown, read the `dump_summary` stderr line:

```
[vram_tracker.summary] tag={weights:0,kv:128,gdn:0,mtp:0,expert_cache:0,other:0} MB; live_total=128 MB
```

`kv:128 MB` non-zero after session drop = leak in the KV subsystem.

### Step 2 — narrow to a callsite

Capture the scope-string events via `LAIATH_MEMTRACE_LOG`:

```bash
LAIATH_MEMTRACE_LOG=.laiath/tmp/trace.log RUST_LOG=laiath::memtrace=debug ./laiath-api ...
# Reproduce the leak
grep '"op":"alloc"' .laiath/tmp/trace.log | grep '"tag":"kv"'
grep '"op":"free"' .laiath/tmp/trace.log | grep '"tag":"kv"'
# Tally per-scope:
jq -r 'select(.scope) | .scope + " " + .op + " " + (.bytes|tostring)' .laiath/tmp/trace.log \
  | awk '{ if($2=="alloc") a[$1]+=$3; else f[$1]+=$3 } END {
      for (s in a) if (a[s]!=f[s]) print s, "alloc="a[s], "freed="f[s], "delta="a[s]-f[s]
    }'
```

The scope with `alloc != freed` is the offending callsite.

### Step 3 — confirm vs FFI seam

If `vram_tracker.live_total > sum(callsite delta)`, the leak is at a
non-instrumented FFI site (e.g. a new `gpu.alloc` path not paired with
its free). Cross-reference `laiath-kernels/src/gpu.rs` against the
known seam list (`DeviceBuffer::Drop`, `DeviceArena::Drop`,
`raw_free_tracked`, `HostBuffer::Drop`).

### Step 4 — fix + verify

After the fix, re-run the workload + assert:
- `dump_summary` stderr line shows `tag={...:0}` for the affected tag
- CI cross-validation invariant test passes
- Bench `peak_vram_mb` doesn't grow across iterations

---

## CI gating example

```rust
#[test]
fn session_drop_leaves_no_kv_residue() {
    let _g = laiath_kernels::vram_tracker::__TEST_LOCK.lock().unwrap();
    laiath_kernels::vram_tracker::__reset_for_test();

    // ... drive a session lifecycle through the engine here ...

    let snap = laiath_kernels::vram_tracker::snapshot_by_tag();
    let kv = snap[laiath_kernels::vram_tracker::Tag::Kv as usize];
    assert_eq!(kv.1, 0, "KV tag leaked {} bytes after session drop", kv.1);
}
```

---

## Common pitfalls

1. **Reading `dump_summary` BEFORE all sessions have dropped**: peak
   in-flight sessions still hold their state. `dump_summary` is only
   leak-meaningful at process end / known-clean teardown.
2. **Confusing `peak` with `live`**: `peak` is the high-water-mark
   since process start (or last `reset_peak`). A non-zero `peak` with
   zero `live` is normal — it means "we allocated X MB at some point
   and freed it cleanly".
3. **Pinned-host vs device confusion**: `[vram_tracker.summary]` has
   a separate `host_pinned:` segment. Don't confuse it with a tag's
   `live` for a device-side leak.
4. **Cross-cdylib-reload tracking**: the `TRACKER` is in the cdylib
   bss. If the engine cdylib is unloaded + reloaded, counters reset.
   By design (design trade-off DT-003).

---

## Reference paths

- Implementation: `laiath/crates/laiath-kernels/src/vram_tracker.rs::dump_summary`
- Macro emission: `laiath/crates/laiath-engine-base/src/memtrace.rs`
- Session-drop hook: `laiath/crates/laiath-engine-base/src/model/session_cache.rs` (the session `Drop::drop` impl calling `vram_tracker::dump_summary`)
- CI invariant: `laiath/crates/laiath-engine-base/src/memtrace.rs::tests::memtrace_macro_cross_validation_invariant`
- File sink env var: `LAIATH_MEMTRACE_LOG`
- Prometheus rate metrics: `/v1/metrics` `laiath_api_kv_block_*_total`
- ~~K-086~~ (block alloc/free event schema — deleted, no replacement, see issue #1177)

## Related skills

- **S-550** `laiath-memory-cross-cdylib-observability` — why
  `dump_summary` output reaches `LAIATH_MEMTRACE_LOG` from inside the
  engine cdylib (SummarySink dependency-inversion + file sink
  mechanisms).
