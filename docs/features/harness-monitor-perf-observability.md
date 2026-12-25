---
type: feature_spec
---
# Harness Monitor Perf Observability

```yaml
feature_id: harness-monitor-perf-observability
feature_name: Harness Monitor Perf Observability
status: DONE
last_reviewed: 2026-12-05
```

Read-only views in the harness monitor (`skills/governance/harness-monitor`) over files the perf loop already
writes: the roofline (with penalty), live profiling metrics, loop rounds in the flow graph, and separate prefill and
decode panels. No engine, kernel or harness-writer code changes; no new page or tool (perf section and flow graph
of the existing page).

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.6-35B-A3B
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

The monitor never touches the serving path; it only reads task files (`handoff.json`, `platform-derived.json`,
`perf-targets.yaml`, `validation-status.json`, `runs/**` logs and CSVs) and renders them, so inference speed is
unchanged. What changes is what a person watching a perf-optimization job can see: the gate the job is judged
against (the roofline with penalty, not the raw roofline without penalty; roofline % = measured / roofline, raw roofline % = measured / raw roofline), the clock, throttle and bandwidth the profiling capture produces
while it runs, how far each loop phase has progressed, and the two phases with their own metrics (prefill: TTFT and
prefill tok/s; decode: TPOT and decode tok/s). Every panel degrades to a stated reason when its source file is
missing, so an absent capture is never shown as a zero.

## 2. Exposed Metrics

No `laiath_*` metrics are declared because the feature is a monitor page: it adds no engine counter and no
`/v1/metrics` or `/v1/stats` field. The page reads the snapshot keys below.

- Snapshot key `perf` (`laiath.monitor-perf/v1`, `perf_view.build`): `basis`, `metrics`, `phases`, `rounds`, `loop`, `steps`, `hotspots`, `verdict`, `live`.
- `perf.live` (`perf_live.build_live`): `freq`, `machine`, `bandwidth`, `hw`, `snapshot_at`.
- Flow graph: nodes `perf_basis`, `perf_baseline`, `perf_profile`, `perf_optimize`, `perf_verify`, `perf_exit` (`perf_flow.lane`).

### 2.1 Panels

| Panel (page id) | Shows | Source |
|---|---|---|
| Penalty table (`perf-penalty`) | per point: raw roofline (no penalty) and raw roofline %, roofline (with penalty, the gate; roofline % = measured / roofline), roofline / raw roofline ratio, tier / eta inputs (decode: `eta_ma`, `eta_dense`, `decay`, `T`, `eta_total`, TPOT raw -> with penalty; prefill: chunk, chunk eta, ref clock), target rule (decode: AR / spec % of roofline minus batch step; prefill: % at ref clock), prefill clock scaling | `platform-derived.json` (`roofline_basis.py`), `perf-targets.yaml`, `PERF_CLOCK` log line |
| Phase panels (`perf-phase-prefill`, `perf-phase-decode`) | round k of cap, derived TTFT (prefill) or TPOT (decode) card, measured tok/s, bound / target / measured bar, per-round before -> after % | handoff `perf.metrics` and `perf.followup.rounds`, else `runs/**/*.log` `PERF_POINT ... valid=true` medians |
| Live panel (`perf-live`) | GPU frequency (actual, requested, sparkline of up to 60 samples), throttle chips, temperature, GPU / CPU busy and GPU memory, derived memory bandwidth; each value with source and age; `as of <hh:mm:ss>` | freq CSV (`freq_sampler.py`, header `t,act,cur,<reasons>,temp_mC`) plus `clock.json` skew, `machine-liveness.json`, basis + decode measurement |
| Loop strip (`perf-loop`) | loop state, prefill and decode round k of cap, plateau count of 3, extensions, next point | handoff `perf.followup` (replica of `epic.py` `_loop_state`, `_next_metric`) |
| Flow perf lane | six nodes basis, baseline, profile, optimize, verify, exit; optimize note `P k/cap D k/cap`, verify note `plateau n/3`, exit note loop state; a `return` edge verify -> profile labelled `next round` | `perf_flow.lane` over the perf section |

Derived values are labelled as derived: TTFT = prefill_tokens / prefill_tps x 1000, TPOT = 1000 / decode_tps,
bandwidth = decode_tps x (weight_bytes + kv_bytes[ctx]) / 1e9 when the decode metric at the measured ctx carries
`kv_bytes` (label `weights + kv (ctx <n>)`), else decode_tps x weight_bytes / 1e9 (label `weights only`); activations
are excluded. The hardware memory bandwidth counter is always `not captured` and no bandwidth number is ever shown
for it: with a `runs/**/bw-probe.json` (written by the box job's read-only counter probe) the reason names the box,
the xe PMU event count, the `uncore_imc` PMU state, the absent tools and `perf_event_paranoid`, or, when a counter is
listed, `bandwidth counter <names> listed on <box>, not sampled by this monitor`.

Temperature carries its source: the freq sampler writes `<csv>.temp.json` (`kind`, `label`, `path`, `note` or
`reason`) and the card captions the value from `kind`: `GPU` only for the xe hwmon under the sampled card's own
device dir, `CPU package (not GPU)` for coretemp, `SoC <zone> (proxy, not GPU die)` for a TCPU / x86_pkg_temp
thermal zone, and `source unknown (no .temp.json; may be CPU)` when the sidecar is missing.

### 2.2 Degradation (panel when its file is missing)

| Panel | Shown when absent |
|---|---|
| penalty table | `no platform profile: rooflines pending` |
| phase measured | `-` with `no measurement yet` |
| clock factor | `factor=1 (no clock source)` |
| freq / throttle / temperature | `not captured (no freq sampler CSV)`; stale: the freq card shows `not captured (sampler stopped <age> s ago)`, the temperature card keeps the last value with its caption and `last sample <age> s ago`; a null temperature shows `not captured (temperature: <reason>)` |
| busy / GPU memory | `not captured (no machine-liveness.json)` or the file's stale reason |
| bandwidth | `not captured (<reason>)` |
| loop strip / flow lane | lane hidden when the perf section is absent; `no rounds yet` otherwise |

## 3. Test Log Markers

No markers are declared because the feature emits no engine log line. The monitor consumes existing run-log
markers: `PERF_POINT` (valid prefill and decode points) and `PERF_CLOCK prefill` (clock factor, median and ref MHz).

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `chunked-prefill` (the prefill chunk and chunk eta shown in the penalty table).
- Roofline tier penalty, loop cap and plateau stop (`epic.py` constants mirrored in `perf_view.py`: 5 rounds per phase, 3 plateau rounds, min gain 0.005). The loop-state replica must stay in step with `epic.py`; a drift test is `test_harness_monitor_perfloop.py`.

### 4.2 Impacts

```yaml
impacts: []
# impacts_examined: "Monitor-only read views; no engine, scheduler or kernel behavior and no other feature's guarantee is changed."
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: DONE (registry `claimed_delivery_level: implemented`).
- Covering tests (all under `skills/governance/harness-monitor/tests/`): `test_harness_monitor_perflive.py` (live panel data), `test_harness_monitor_perfloop.py` (loop state parity, flow lane), `test_harness_monitor_perfpage.py` (page rendering), `test_harness_monitor_perfshots.py` (layout at 1600 px); fixtures `perf_fixtures.py`, `perf_layout.py`.
- No covering test under `laiath/crates` because this is a Python monitor feature outside the Rust workspace.
- Known gaps: live hardware memory bandwidth (vtune-lite, formerly unitrace) has no file writer, so it is shown as `not captured`; derived bandwidth is weights-only.

### 5.1 Screenshot verification method

Layout is checked at 1600 px with `tests/perf_layout.py` (shared layout probe: no overlap, no horizontal clipping).

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: loop-state-parity
    type: design_invariant
    claim: "The monitor's loop state, per-phase round count and plateau counter equal the values epic.py computes from the same handoff rounds."
    correctness_axis: api_contract
    code_refs:
      - skills/governance/harness-monitor/scripts/perf_view.py
      - skills/governance/harness-monitor/scripts/perf_flow.py
    expected_tests:
      - skills/governance/harness-monitor/tests/test_harness_monitor_perfloop.py
    negative_tests: []
    counterexample_paths:
      - "A missing perf-targets.yaml makes the monitor guess an open loop instead of reporting undetermined."
    failure_mode: "The page shows a different round count or loop state than the harness enforces."
    metrics_or_markers: []
    owner_lens: observability-contract
# negative_tests_examined: "Degradation cases are covered inside the same test files; no separate negative file."
```
