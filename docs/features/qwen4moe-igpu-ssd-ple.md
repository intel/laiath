---
type: feature
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen4Moe iGPU SSD PLE Source and 32 GiB Budget

## Frontmatter

```yaml
feature_id: qwen4moe-igpu-ssd-ple
feature_name: Qwen4Moe iGPU SSD PLE Source and 32 GiB Budget
status: IN_PROGRESS
last_reviewed: 2026-12-07
```

Scope: quality stage of the "Qwen4 35B-A3B Q4_K_M AR path on PTL iGPU (32 GB Linux box), 32 GB budget, n-gram (PLE)
table on SSD", path `ar`. Model contract: `docs/models/qwen4-35b-a3b/qwen4-35b-a3b.requirements.md`. Builds on
`qwen4moe-model-support`.

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-11
    model: Qwen4-35B-A3B
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

The Qwen4Moe per-layer-embedding (PLE, n-gram) table is a large host-side row source: every token gathers a few rows from it
and the rows are dequantized on the CPU before the layer forward. On a UMA iGPU (PTL, Core Ultra X9 388H) that table counted
against the 32 GiB budget when it was an mmap of the GGUF. This feature adds a second row source, `PleRowSource::Ssd`, that
serves the same rows by positioned reads (`read_exact_at`, sector aligned, optionally `O_DIRECT`) through a small row cache,
so the PLE table stays on SSD and only the resident weights (23,422,612,224 B live at V07) occupy memory. The row bytes
are identical in both sources, so the gather output is bit-equal; the work is a source swap under the existing host-side
`PlePrefetcher`, with no layering change (`docs/architecture/authoritative-architecture.md` is not changed).

Selection is by platform: `IntegratedUMA` picks SSD, `DiscreteVRAM` (B70 dGPU) keeps the mmap path unchanged, and the
env knob overrides either. Two load-time gates make the 32 GiB budget real rather than advisory. The fit check refuses a
boot whose resident weights exceed the GPU-visible memory (TTM `pages_limit`). The KV/GDN pool gate refuses a `--max-ctx` whose
pools do not fit `budget - 4 GiB OS reserve - weights_live - headroom`; it never shrinks the pool silently. The budget is an
emulation: a 61.6 GiB test box emulates a 32 GiB total via `LAIATH_MEM_BUDGET_GIB`; firmware/stolen memory of a real 32 GiB
SKU is not emulated. This is a quality stage, so no throughput magnitude is claimed.

### 1.3 Knobs

| env | meaning | default |
|---|---|---|
| `LAIATH_QWEN4MOE_PLE_SOURCE=auto\|ssd\|mmap` | PLE row source; `auto` = SSD on IntegratedUMA, mmap on DiscreteVRAM; other values are a load error | `auto` |
| `LAIATH_QWEN4MOE_PLE_SSD_CACHE_MB` | row cache size of the SSD source | 128 |
| `LAIATH_QWEN4MOE_PLE_SSD_THREADS` | reader threads (1 = inline) | 8 |
| `LAIATH_MEM_BUDGET_GIB` | emulated total memory budget in GiB (UMA only; on DiscreteVRAM prints `[mem_budget] ignored platform=DiscreteVRAM`) | unset |
| `LAIATH_QWEN4MOE_PLE_ROWHASH=1` | debug: hash each accepted PLE row (source-equivalence checks) | off |


### 1.4 Supported maximum context under the 32 GiB budget

With `LAIATH_MEM_BUDGET_GIB=32` on the PTL iGPU, `--max-concurrent 1` and the default 16 GDN snapshot slots, the engine admits
`--max-ctx` up to 33,408 tokens (cushion 1, 530 blocks). The validated value is 32,768 (V07). 40,960 and above are refused
at load with the `[mem_budget] refused ... lower --max-ctx or raise LAIATH_MEM_BUDGET_GIB` line.

Inequality: `kv_pool + gdn_pool <= budget - 4 GiB OS reserve - weights_live - 4,718,592,000 headroom`. At 32,768 (V07):
`520 x 1,638,400 + 1,053,818,880 = 1,905,786,880 <= 1,923,566,848` (kv_budget), with weights_live 23,422,612,224.
The gate does not count the qwen4moe PLE conv-state slab (about 1-2 MB, `gdn_state_pool.rs` ple_elems); the headroom covers it.

With the DFlash2 drafter resident (`--dflash2-draft`), 32,768 is refused (`gdn_slots=1 < reserved+1=3`) and the derived maximum is 29,952 tokens (`DERIVED-CTX max_ctx=29952`; 30,976 is refused), because the drafter's host part (`draft_host=508559360`) is charged to the budget. See `docs/features/dflash-speculative-decoding.md` section 13.

### 1.5 Limits

- No live B70/dGPU boot was run; the dGPU path is covered by the selection-table unit test only.
- Expert offload is out of scope.
- The iGPU fit check needs the TTM `pages_limit` to cover the resident weights (22.04 GiB, 5,777,425 pages); otherwise boot fails with
  `qwen4moe iGPU fit: ... set /sys/module/ttm/parameters/pages_limit >= N pages`.
- The budget emulation does not model firmware/stolen memory of a real 32 GiB SKU.

## 2. Exposed Metrics

No `laiath_*` metric is added by this feature; no metrics declared because the evidence is read from the engine stderr lines below.

## 3. Test Log Markers

```yaml
markers:
  - name: qwen4moe_fit_ok
    regex: "\\[qwen4moe_fit\\] ok visible=\\d+ needed=\\d+"
    emitted_by: validation case V05 (boot on the PTL iGPU)
    log_artifact: validation run logs
  - name: ple_ssd_stats
    regex: "\\[ple_ssd\\] stats reads=\\d+"
    emitted_by: validation cases V06, V13 (ON arm)
    log_artifact: validation run logs
  - name: mem_budget
    regex: "\\[mem_budget\\] budget_bytes=\\d+"
    emitted_by: validation case V07
    log_artifact: validation run logs
    # with --dflash2-draft the line also carries draft_host=<bytes> 
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `qwen4moe-model-support`
- Feature: `split-gguf-loading`

### 4.2 Impacts

```yaml
impacts:
  - feature_id: qwen4moe-model-support
    kind: reshapes
    reason: "PLE row source becomes platform-selected (SSD on iGPU, mmap on dGPU); the dGPU path is unchanged"
    coverage_added: "laiath/crates/laiath-engine-base/src/model/weights_qwen4moe.rs::ple_source_selection_table"
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS (validated at the commit that carried this doc)
- Measured on a PTL iGPU Linux box:
  - V05: `[qwen4moe_fit] ok visible=33096048640 needed=23653322240`, KV pool 264 blocks at max-ctx 8192.
  - V06: PASS; ON arm PLE SSD prefill_reads=7362 decode_reads=807 (earlier run).
  - V13 PASS (610 s).
  - V07: BUDGET footprint=21132124160 of limit=34359738368; PLE-RESIDENT shard2_growth=0 bound=16777216;
    KV-SIZED pool_blocks=520 kv_pool=851968000 gdn_pool=1053818880 kv_budget=1923566848.
- Covering tests: `laiath/crates/laiath-engine-base/src/model/arch/qwen4moe_ple_ssd.rs::ssd_rows_equal_mmap_gather`,
  `...::ssd_rows_sector_crossing_and_eviction`, `laiath/crates/laiath-engine-base/src/model/arch/qwen4moe_ple.rs::prefetcher_ssd_source_equals_mmap`,
  `...::prefetcher_mmap_unchanged`, `laiath/crates/laiath-engine-base/src/model/weights_qwen4moe.rs::ple_source_selection_table`,
  `laiath/crates/laiath-engine-base/src/model/mem_budget.rs::budget_knob_parse_and_cap`, `...::kv_fit_gate`,
  `...::igpu_fit_check_message`, `...::qwen4moe_resident_bytes_excludes_ple`.
- Known gaps: see 1.5.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: ple-ssd-rows-equal-mmap
    type: design_invariant
    claim: "The SSD PLE row source returns bytes and gathered f32 rows bit-equal to the mmap source."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/arch/qwen4moe_ple_ssd.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/model/arch/qwen4moe_ple_ssd.rs::ssd_rows_equal_mmap_gather
    negative_tests:
      - laiath/crates/laiath-engine-base/src/model/arch/qwen4moe_ple_ssd.rs::ssd_rows_direct_open_error
    counterexample_paths:
      - "A row that crosses a 4096-byte sector boundary is read short or misaligned."
    failure_mode: "Wrong PLE rows silently change logits."
    metrics_or_markers:
      - "\\[ple_ssd\\] stats reads=\\d+"
    owner_lens: features
  - id: mem-budget-never-silent
    type: resource_invariant
    claim: "A --max-ctx whose KV+GDN pools exceed the budget is refused at load, never shrunk silently."
    correctness_axis: resource_lifecycle
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/mem_budget.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/model/mem_budget.rs::kv_fit_gate
    negative_tests:
      - laiath/crates/laiath-engine-base/src/model/mem_budget.rs::igpu_fit_check_message
    counterexample_paths:
      - "Boot with --max-ctx 40960 under a 32 GiB budget proceeds with a smaller pool."
    failure_mode: "Memory use exceeds the 32 GiB budget or the context is silently truncated."
    metrics_or_markers:
      - "\\[mem_budget\\] refused"
    owner_lens: features
```
