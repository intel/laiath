# LAIATH Memory Prometheus Surface Skill (S-549)

Operator-facing `/v1/metrics` gauges for memory observability. The
api-side handler pulls engine-cdylib VRAM state via the ABI v0.5
`engine_vram_snapshot` verb and surfaces it in Prometheus format
alongside host RSS and KV block rate counters.

---

## Quick start

```bash
# Scrape memory gauges:
curl -s http://127.0.0.1:8080/v1/metrics | grep -E "laiath_(vram|peak_vram|host_rss|peak_host_rss)|kv_block_"

# Sample Grafana query — KV cache as % of 8 GB budget:
# laiath_vram_bytes_tagged{tag="kv"} / (8 * 1024 * 1024 * 1024)

# Sample alert — host RSS growth > 500 MB in 1 h:
# increase(laiath_host_rss_bytes[1h]) > 500e6
```

18 per-tag gauges (6 tags × {current, peak, live_allocs}) + 2 flat VRAM
+ 2 host RSS + 3 KV block rate counters.

---

## When to invoke

- **Grafana dashboard wiring** — VRAM / host memory panels.
- **Alerting rules** — KV pressure, host RSS leak detection.
- **Live OOM triage** — first stop for "what is the engine doing right now".
- **Build-vs-build comparison** — diff `/v1/metrics` across releases.

---

## Gauges exposed (post-PR-6)

### Per-tag VRAM (18 labelled gauges)

```text
# HELP laiath_vram_bytes_tagged Currently allocated USM bytes by tag.
# TYPE laiath_vram_bytes_tagged gauge
laiath_vram_bytes_tagged{tag="weights"} 16234567890
laiath_vram_bytes_tagged{tag="kv"} 8124920832
laiath_vram_bytes_tagged{tag="gdn"} 524288000
laiath_vram_bytes_tagged{tag="mtp"} 67108864
laiath_vram_bytes_tagged{tag="expert_cache"} 268435456
laiath_vram_bytes_tagged{tag="other"} 4194304

# HELP laiath_peak_vram_bytes_tagged Peak USM bytes since process start (or last reset_peak) by tag.
# TYPE laiath_peak_vram_bytes_tagged gauge
laiath_peak_vram_bytes_tagged{tag="weights"} 16234567890
... (6 lines)

# HELP laiath_vram_live_allocs_tagged Live allocations count by tag.
# TYPE laiath_vram_live_allocs_tagged gauge
laiath_vram_live_allocs_tagged{tag="weights"} 256
... (6 lines)
```

Sourced from `vram_tracker::snapshot_by_tag()` via the ABI v0.5
`engine_vram_snapshot` verb (engine cdylib → api). Tag set: `weights`,
`kv`, `gdn`, `mtp`, `expert_cache`, `other`. Available only under
`cargo build --features sycl` (the kernels crate's tracker is sycl-gated).

> **`laiath_peak_vram_bytes_tagged` semantics.** Each per-tag `peak` is
> `max(per_tag_current)` over time, with per-tag CAS-loop. Per-tag
> peaks can land at different wall-clock instants, so
> `sum by () (laiath_peak_vram_bytes_tagged) ≥ laiath_peak_vram_bytes`
> in general — the sum is an upper bound, not a coordinated snapshot.
> **For the canonical "highest live total ever observed" use the flat
> `laiath_peak_vram_bytes`**, which is the global high-water-mark
> (CAS-loop on summed live) — that's the value that matches OS
> peak-working-set semantics and is bit-exact with the file-sink
> `vram_tracker.summary peak=` field. The per-tag peaks remain useful
> for "which tag ever got biggest", attribution, and capacity-planning
> upper-bound headroom calculations. See S-547 §"What `peak` actually
> measures" for the full breakdown including why both values can
> exceed physical memory (lazy alloc + WDDM paging + transient
> AOS+SOA double-pin during model load).

### Host RSS (2 gauges)

```text
# HELP laiath_host_rss_bytes Process resident set size (host memory) in bytes.
# TYPE laiath_host_rss_bytes gauge
laiath_host_rss_bytes 4788224

# HELP laiath_peak_host_rss_bytes Peak process resident set size observed since process start.
# TYPE laiath_peak_host_rss_bytes gauge
laiath_peak_host_rss_bytes 4788224
```

Sourced from `laiath_api::host_rss::read_host_rss_bytes()`:
- **Windows**: `GetProcessMemoryInfo(GetCurrentProcess(), …).WorkingSetSize`
- **Linux**: `/proc/self/statm` field 2 × `sysconf(_SC_PAGESIZE)`
- **Other OS**: `None` → gauges not emitted

The peak is tracked api-side via a `static PEAK_HOST_RSS: AtomicU64`
that updates on every scrape.

### KV block rate counters (from ~~K-086~~ events, deleted, no replacement — see issue #1177)

```text
# HELP kv_block_alloc_total Cumulative KV-pool block alloc events.
# TYPE kv_block_alloc_total counter
kv_block_alloc_total{scope="process"} 145782

# HELP kv_block_free_total Cumulative KV-pool block free events.
# TYPE kv_block_free_total counter
kv_block_free_total{scope="process"} 145780

# HELP kv_block_reclaim_total Cumulative KV blocks freed when ref_count_before == 1 (true reclaim back to free list).
# TYPE kv_block_reclaim_total counter
kv_block_reclaim_total{scope="process"} 73121
```

> Naming note: these three counters omit the `laiath_` prefix used by
> most other gauges on the surface, and instead carry a `{scope="process"}`
> label (matching `laiath_kernel_fallback_events_total{scope="process"}`
> precedent). This is plan-conformant per the task §4 F-09 spec. If a
> future dashboard consolidation requires `laiath_kv_block_*_total`
> naming, both the producer (`handlers/metrics.rs::emit_kv_block_counters`)
> and the tests (`metrics_surface_test.rs::kv_block_counters_*`) need
> the rename.

Sourced from `ServerMetrics::kv_block_*_total`, populated by
`MetricsLayer` (a tracing-subscriber `Layer<S>`) that subscribes to
`tracing::trace!(target="laiath_cache::memory", event="block_alloc"|"block_free", …)`
events emitted by `laiath-cache/src/memory.rs`. The layer applies a
per-layer `Targets` filter overriding the level to TRACE for
`laiath_cache::memory` so default `RUST_LOG=info` doesn't drop them.

The layer is installed at runtime: `bin/laiath-api.rs::main()`
constructs `Arc<ServerMetrics>` before `init_logging` and threads it
into `ServeConfig.metrics`; `init_logging` mounts `MetricsLayer` on the
subscriber registry on all three branches (text / JSON / JSON+file).

Free counter increments on every `block_free`; reclaim counter only
increments when `ref_count_before == 1` (i.e. true reclaim back to
free list, not a refcount decrement).

### Existing legacy gauges (untouched by this surface)

```text
laiath_vram_bytes <bytes>             # flat global; pre-existing
laiath_peak_vram_bytes <bytes>        # flat global; pre-existing
```

These are preserved for back-compat with operator tooling.

---

## Common Grafana queries

```promql
# KV cache memory utilization vs budget (assume 8 GB budget):
laiath_vram_bytes_tagged{tag="kv"} / (8 * 1024 * 1024 * 1024)

# Per-tag VRAM as percentage of total:
sum by (tag) (laiath_vram_bytes_tagged) / ignoring(tag) group_left()
  sum(laiath_vram_bytes_tagged)

# KV block alloc rate (per second, 5 minute window):
rate(kv_block_alloc_total{scope="process"}[5m])

# Outstanding KV blocks not yet reclaimed:
kv_block_alloc_total{scope="process"} - kv_block_reclaim_total{scope="process"}

# Host RSS growth detection (5-minute delta):
increase(laiath_host_rss_bytes[5m])

# Peak KV VRAM growth across deploys:
max_over_time(laiath_peak_vram_bytes_tagged{tag="kv"}[1d])
```

---

## Alerting rule examples

```yaml
groups:
- name: laiath-memory
  rules:
  - alert: KvVramHighPressure
    expr: laiath_vram_bytes_tagged{tag="kv"} / 8e9 > 0.9
    for: 5m
    labels: { severity: warning }
    annotations:
      summary: "KV cache > 90% of 8 GB budget"

  - alert: HostRssLeak
    expr: increase(laiath_host_rss_bytes[1h]) > 500e6
    for: 15m
    labels: { severity: critical }
    annotations:
      summary: "Host RSS grew > 500 MB in 1 hour — possible leak"

  - alert: KvBlockChurnHigh
    expr: rate(kv_block_alloc_total{scope="process"}[5m]) > 1000
    labels: { severity: info }
    annotations:
      summary: "KV block alloc rate > 1000/s — high request churn"
```

---

## Documented gaps (deferred follow-on)

- **Per-pool block live/peak gauges** (`laiath_kv_blocks_{live,peak}{pool="fa"|"mtp"}`):
  The producer-side `SharedBlockPool::live_blocks()` getter is shipped
  (PR-6), but the gauges are not yet emitted because `AppState` does
  not hold references to the FA / MTP `SharedBlockPool` instances
  (they live inside the engine cdylib). Adding an ABI verb
  `engine_kv_block_counts() -> (live_fa, peak_fa, live_mtp, peak_mtp)`
  would close this gap.

---

## Common pitfalls

1. **Per-tag gauges absent in non-SYCL builds**: the `#[cfg(feature =
   "sycl")]` gate on `emit_per_tag_vram_gauges` means non-SYCL builds
   skip the 18 per-tag gauges entirely. Build with `--features sycl`
   for full surface.
1a. **Per-tag gauges read from engine cdylib, not the api-side
   tracker** (ABI v0.5). `laiath-kernels::vram_tracker` is statically
   linked into both binaries and each has its own `static TRACKER`
   (design trade-off DT-003). The api-side TRACKER is never written, so reading
   it directly returns zero. `prometheus_metrics` now pulls the
   engine-side snapshot via the ABI verb
   `EngineRoot::engine_vram_snapshot()` and feeds it to
   `emit_per_tag_vram_gauges` / the flat `laiath_vram_bytes` gauge.
   When `state.engine_root` is `None` (unit tests / in-process
   fallback), a zero-filled snapshot is returned and the gauges read
   as 0 — matches "no data yet" semantics.
2. **Host RSS on macOS / BSD = 0**: `host_rss::read_host_rss_bytes()`
   returns `None` on unsupported platforms; the gauges are simply not
   emitted (no `0`-valued line).
3. **`laiath_api_kv_block_*` is api-process scoped**: only blocks
   allocated/freed via `laiath-cache::BlockPool::alloc/free` (which
   live inside the engine cdylib but emit tracing events that the api
   subscriber receives) are counted. Direct USM allocations that
   don't go through `BlockPool` aren't counted by these gauges (but
   they ARE counted by the per-tag VRAM gauges via the FFI seam).
4. **`reset_peak` does NOT reset `laiath_peak_host_rss_bytes`**: the
   api-side `PEAK_HOST_RSS` is process-lifetime by design. Restart
   the process to reset.

---

## Reference paths

- Handler: `laiath/crates/laiath-api/src/handlers/metrics.rs`
- Per-tag gauge emitter: `emit_per_tag_vram_gauges(out: &mut String, snap: &RVramSnapshot)`
- Engine-side snapshot puller: `pull_engine_vram_snapshot(engine_root: Option<&EngineRootRef>) -> RVramSnapshot`
- ABI verb: `engine_vram_snapshot` (`laiath-engine-abi` v0.5, `last_prefix_field`)
- Host RSS emitter: `emit_host_rss_gauges(out: &mut String)`
- Host RSS FFI: `laiath/crates/laiath-api/src/host_rss.rs`
- Metrics layer: `laiath/crates/laiath-api/src/metrics_layer.rs`
- ServerMetrics counters: `laiath/crates/laiath-api/src/metrics.rs:228-263`
- ~~K-086~~ producer (deleted, no replacement — see issue #1177; unchanged): `laiath/crates/laiath-cache/src/memory.rs:121-126,174-180`
- Integration tests: `laiath/crates/laiath-api/tests/metrics_surface_test.rs`

## Related skills

- **S-550** `laiath-memory-cross-cdylib-observability` — the decision
  matrix for adding new engine→api memory channels (file sink / ABI
  verb / SummarySink). Read this when extending the surface.
