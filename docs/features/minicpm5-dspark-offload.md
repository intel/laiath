---
feature_id: minicpm5-dspark-offload
feature_name: MiniCPM5 DSpark Expert Offload
status: IN_PROGRESS
last_reviewed: 2026-12-01
type: feature_spec
---

# MiniCPM5 DSpark Expert Offload

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: MiniCPM5-15B-A2.5B
    quant: Q3_K
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

DSpark speculative decoding used to be refused whenever MiniCPM5 expert offload was on. This feature removes that refusal, so the draft head and the m>1 verify forward run while the routed experts live in the offload slot pool. The verify forward goes through the offload arm of `moe_forward_minicpm5`, which splits the m verify rows into chunks that fit the pool and evicts experts as needed, then returns the rows in order. Greedy output must equal DSpark all-resident output and AR output, so the change is a capability change and not a numerics change. Whether it raises or lowers throughput is not known: the DSpark on versus off offload measurement (V13, V14) is run in the performance stage and no number is written in this doc.

### 1.1 How to run

- `--dspark-draft <draft gguf>` on `laiath-api`, together with `LAIATH_MOE_SSD_ENABLE=1`, `LAIATH_MOE_SSD_STORE_DIR=<dir>` and `LAIATH_MOE_SSD_POOL_FRACTION=<f>` (a small fraction forces eviction).
- Verify route through the slot pool: the verify path splits each verify between experts resident in the slot pool and experts that must be fetched (`mc5_offload_split` is sycl-free so a local test drives verify widths m = 1..16 with evictions forced).
- The `MC5-POOL` line (contract C-POOL): one line per finished request when offload is on, `MC5-POOL path=<ar|dspark> blocks=<u> rows=<u> verify_blocks=<u> verify_rows=<u> hit=<.4f> coverage=<.4f> stall_ms=<.1f> issued=<u> useful=<u> wasted=<u> verify_forwards=<u> verify_chunks=<u> evictions=<u> verify_issued=<u> dec_hit=<.4f> dec_coverage=<.4f> vpf_committed=<u> vpf_dropped=<u> moe_layers=<u> tier=host-dram verify_experts=<n>`; `verify_experts` is the last field: distinct routed experts summed over MoE layer calls in verify forwards (every earlier field and its order unchanged).
- Verify-route prefetch (contract C-VPF): opt-in with `LAIATH_MC5_PREFETCH_VERIFY=1`. Verify-route decision: `default=off`. Evidence case V14 (its `VPF-VERDICT` line states whether prefetch on the verify route is output-neutral and helpful); it stays off unless that verdict says so. Rows reach the predictor state only at commit, committed rows only (rejected draft rows are dropped), so rejected tokens leave no prefetch state.
- Measurement cases V13 (DSpark on versus off, forced budget) and V14 (verify-route prefetch off versus on). The measured numbers of the performance stage are in section 5.

## 2. Exposed Metrics

No metrics declared because this feature adds no observation API; the engine prints the `MC5-POOL` line only.

## 3. Test Log Markers

```yaml
markers:
  - name: mc5_pool_summary
    regex: "MC5-POOL path=(ar|dspark) "
    emitted_by: laiath-api (laiath/crates/laiath-engine/src/state.rs) at request completion
    log_artifact: server log of cases V07, V09, V13, V14
  - name: vpf_verdict
    regex: "VPF-VERDICT"
    emitted_by: V14 driver
    log_artifact: validation run log of case V14
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `minicpm5-router-predictor` (expert prefetch hook, slot pool, predictor)
- Feature: `dspark-speculative-decoding` (draft head and verify route)
- Feature: `minicpm5-moe` (target arch and offload arm)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: minicpm5-router-predictor
    kind: co-activates
    reason: "DSpark verify rows now reach the slot pool and optionally the prefetch hook (LAIATH_MC5_PREFETCH_VERIFY=1, default off)"
    coverage_added: "laiath/crates/laiath-engine-base/src/model/expert_prefetch.rs"
  - feature_id: dspark-speculative-decoding
    kind: co-activates
    reason: "DSpark init no longer refused under MiniCPM5 offload; verify forward runs through the offload arm"
    coverage_added: "dspark_accepted_under_mc5_offload"
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: not merged
- Covering tests: `dspark_accepted_under_mc5_offload` (config.rs), `mc5_offload_split_verify_widths` (moe_qwen.rs), `mc5_take_committed_drops_rejected` (expert_prefetch.rs).
- Known gaps: the measured numbers are in the `S1 perf` section below.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Invariants (greedy equality with AR and all-resident DSpark, committed-rows-only prefetch state) are checked by the testset cases listed in section 5; none are declared as audit-walkable claims in this slice."
```

## S1 perf

Every number below is copied from the run log named beside it; nothing is re-measured or rounded beyond the printed value. Direction order is the user order: 1 DSpark-only (resident), 2 offload-only (AR), 3 DSpark + offload.

Prompt note: the 4K/8K labels name the unmodified `workloads/perf-sweep/prompts.json` prompts, 2451 / 5014 MiniCPM5 tokens (one and two chunks at `--prefill-chunk-size 4096`), max_tokens 2048 with at least 1024 completion tokens per measured request (every measured request completed 2048); roofline ctx points 3475 / 6038.

Verdict: the perf target is not met (`PERF-VERDICT met=false`).

### S1 perf.1 Perf sweep per direction (4K and 8K)

| dir | case (log) | label | decode tok/s | decode ratio | prefill tok/s | prefill ratio |
|---|---|---|---|---|---|---|
| 1 DSpark-only | V04 (`V04-20261203T202456Z.log`) | 4K | 72.9583 | 0.7541 | 1533.7922 | 0.2035 |
| 1 DSpark-only | V04 | 8K | 67.6473 | 0.7281 | 1501.1976 | 0.1992 |
| 2 offload-only | V06 (`V06-20261203T203732Z.log`) | 4K | 29.2303 | 0.3975 | 119.4910 | 0.0159 |
| 2 offload-only | V06 | 8K | 28.5292 | 0.4078 | 120.0527 | 0.0159 |
| 3 DSpark + offload | V07 (`V07-20261203T204943Z.log`) | 4K | 51.5546 | 0.5729 | 119.7772 | 0.0159 |
| 3 DSpark + offload | V07 | 8K | 48.9804 | 0.5685 | 120.0498 | 0.0159 |

The values are the `PERF_RATIO roofline.<id>` lines of those logs (`decode`, `decode_8k`, `prefill`, `prefill_8k`, `decode_offload`, `decode_offload_8k`, `prefill_offload`, `prefill_offload_8k`, `decode_dspark_offload`, `decode_dspark_offload_8k`, `prefill_dspark_offload`, `prefill_dspark_offload_8k`). The prefill bound is ctx-free (`roofline_basis.compute`, risk R3-3; base 7535.3622 tok/s), so `prefill_8k`, `prefill_offload_8k` and `prefill_dspark_offload_8k` are held to the same bound as their 4K ids.

Offload legs (pool fraction 0.6, predictor prefetch): offload-only hit 0.9572 (4K) / 0.9556 (8K) in V06; DSpark + offload hit 0.9171 (4K) / 0.9163 (8K) with verify_rows 236844 / 241056 in V07.

### S1 perf.2 Speedups (spec tok/s divided by AR tok/s, same prompts and build)

| dir | case (log) | label | spec tok/s | AR tok/s | ratio |
|---|---|---|---|---|---|
| 1 DSpark-only | V05 (`V05-20261203T212226Z.log`) | 4K | 73.523 | 58.521 | 1.2564 |
| 1 DSpark-only | V05 | 8K | 67.361 | 56.077 | 1.2012 |
| 1 DSpark-only | V12 (`V12-20261203T202914Z.log`, informational) | 4K | 74.176 | 58.466 | 1.2687 |
| 1 DSpark-only | V12 | 8K | 67.856 | 55.754 | 1.2170 |
| 3 DSpark + offload | V08 (`V08-20261203T213054Z.log`) | 4K | 51.579 | 29.364 | 1.7565 |
| 3 DSpark + offload | V08 | 8K | 48.822 | 28.377 | 1.7205 |

Acceptance table across context (V17, `V17-20261203T215948Z.log`, direction 1, `S1P-TABLE` lines, measured E per ctx):

| label | ctx | AR tok/s | DSpark tok/s | DSpark/AR | decode pct (spec bound) | prefill pct |
|---|---|---|---|---|---|---|
| 1K | 1630 | 60.699 | 73.035 | 1.2032 | 78.53 | 19.91 |
| 2K | 2230 | 60.287 | 71.456 | 1.1853 | 76.67 | 22.96 |
| 4K | 3475 | 58.072 | 72.967 | 1.2565 | 75.42 | 21.00 |
| 8K | 6038 | 55.890 | 67.645 | 1.2103 | 72.70 | 20.54 |
| 16K | 11032 | 50.533 | 61.542 | 1.2179 | 70.76 | 20.29 |
| 32K | 21234 | 45.722 | 42.898 | 0.9382 | 64.53 | 18.96 |

At 32K DSpark is slower than AR (ratio 0.9382).

### S1 perf.3 DSpark on versus off under the forced budget (D14, V09)

Log `V09-20261203T205905Z.log`, pool fraction 0.15, 16 requests per leg.

| leg | tok/s | hit | stall_ms | rows | verify_rows | verify_issued | rejected_rounds |
|---|---|---|---|---|---|---|---|
| dspark-off | 25.854 | 0.5305 | 40376.4 | 48627 | 0 | 0 | 0 |
| dspark-on | 22.890 | 0.4164 | 50553.3 | 69255 | 56592 | 0 | 325 |
| vpf-off | 21.520 | 0.4164 | 53706.9 | 69255 | 56592 | 0 | 325 |
| vpf-on | 19.437 | 0.4740 | 45565.5 | 69255 | 56592 | 211328 | 325 |

DSpark on is 22.890 tok/s against 25.854 tok/s with it off. Verify-route prefetch on (vpf_committed 1332, vpf_dropped 764) is 19.437 tok/s against 21.520 tok/s off, so it stays default off. `VPF-CHECK off_issued=0 on_issued=211328 on_committed=1332 on_dropped=764 on_verify_forwards=524 ok=1`.

Final `PERF-VERDICT met=false`: decode 75.4%, decode_8k 72.8%, prefill 20.4%, prefill_8k 19.9%, decode_offload 39.7%, decode_offload_8k 40.8%, prefill_offload 1.6%, prefill_offload_8k 1.6%, decode_dspark_offload 57.3%, decode_dspark_offload_8k 56.9%, prefill_dspark_offload 1.6%, prefill_dspark_offload_8k 1.6%.
