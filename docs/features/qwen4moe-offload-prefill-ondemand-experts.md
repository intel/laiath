---
feature_id: qwen4moe-offload-prefill-ondemand-experts
feature_name: "Qwen4 MoE Offload On-Demand Experts for Short Prefill Chunks"
status: IN_PROGRESS
last_reviewed: 2026-12-28
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: on-demand routed experts for short offloaded prefill chunks

Paths are under `laiath/crates/laiath-engine-base/src/model/forward/`. The offload machinery itself (expert store,
host pool, tiers) is in `docs/features/moe-expert-ssd-offload.md`.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: Qwen4-35B-A3B
    quant: UD-Q4_K_M
    direction: unknown
    magnitude: null
    confidence: unknown
```

A prefill chunk on an offloaded Qwen4 trunk layer used to stage all experts of the layer from the store, however few
rows it had. A short chunk now fetches only the experts its rows route to, through the same expert pool that decode and
speculative verify use, so a short prompt no longer reads whole layers before its first token. A long chunk keeps the
staged path, because its rows touch most experts and the grouped kernel serves them better. The magnitude is not stated
here; it comes from measurement runs.

## 2. Behaviour

`moe_prefill_layer` (`qwen4moe_moe.rs`) picks the arm per offloaded layer from the chunk's row count `m`:

| Chunk | Arm | Expert source |
|---|---|---|
| `m <= N` | on demand: `moe_offload` (`qwen4moe_moe_offload.rs`), phase `prefill`, in ranges of at most `MOE_OFFLOAD_M_MAX` rows | per-expert pool fetch of the routed experts |
| `m > N`, or `N = 0` | staged: `moe_prefill_staged` (`qwen4moe_moe_stage.rs`), unchanged | whole-layer image from the prefill prefetch pool |

- `N` comes from the knob below. Layers that are not offloaded run the resident prefill and are not affected.
- The on-demand arm never touches the prefill prefetch pool, so it starts no whole-layer background read.
- With CPU expert compute active, the decode arm's CPU split on the Q4_K band also applies to on-demand prefill.
- A long prompt can be chunked so that a staged chunk and an on-demand chunk follow each other in one request.

### Knob

| Env | Default | Meaning |
|---|---|---|
| `LAIATH_Q4M_PREFILL_ONDEMAND_M` | `256` | Largest chunk (rows) that takes the on-demand arm. `0` stages every chunk. An unparsable value is an error at first use that names the variable. |

It is a tuning knob, not an approximation knob: both arms compute the same operation.

## 3. Semantics

Both arms compute the same MoE: the router's own top-8 over all experts plus the gated shared expert, with no expert,
row or layer skipped. They differ in numerics only: the on-demand arm uses the decode kernels, the staged arm the grouped
matrix kernels. The accepted bound between the two is a per-row `rel_l2 <= 2e-2` with all values finite. Across a whole
request the acceptance rule is that no greedy token flips outside a near-tie (`docs/features/model-forward-contract.md`
section 5.6). Rows of the on-demand arm are bit-equal to the resident single-row fused kernel
(`offload_arm_bitequal_resident_per_band`).

## 4. Exposed Metrics

No metrics declared because the arm adds no counter; it is observed through the log lines below and the existing
expert-pool statistics of the offload feature.

## 5. Test Log Markers

```yaml
markers:
  - name: q4m_prefill_moe_ondemand
    regex: "\\[laiath\\] KERNEL-TIER op=q4m_prefill_moe dtype=\\S+ tier=ondemand"
    emitted_by: moe_prefill_layer on the first on-demand chunk of each gate/up dtype
    log_artifact: server log, or the output of the GPU test below
```

The on-demand arm also prints `[q4m_offload] layer=<L> route=<band> phase=prefill` once per (layer, band). The staged
arm prints a line of the same form, so only the `KERNEL-TIER` line shows that the on-demand arm ran.

## 6. Dependencies and Cross-Feature Impact

- Feature: `moe-expert-ssd-offload`

```yaml
impacts:
  - feature_id: moe-expert-ssd-offload
    kind: reshapes
    reason: "short prefill chunks of offloaded Qwen4 layers now use the per-expert pool, which changes pool traffic and store reads during prefill"
    coverage_added: "laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe_stage.rs::ondemand_prefill_matches_staged_per_band"
```

### Triggered by others

_(audit-maintained; will be populated by feature_impact_graph collector)_

## 7. Status and Evidence

- Status: IN_PROGRESS
- Covering tests:
  - `laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe_stage.rs::ondemand_prefill_matches_staged_per_band`
    (GPU, ignored by default; needs `LAIATH_Q4M_GGUF`): on-demand against staged per quantization band, and no
    whole-layer store read on the on-demand arm.
  - `laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe.rs::prefill_ondemand_knob_parse` (CPU): knob parsing.
  - Both need `--features sycl`; without it the filter matches no test.
- Known gaps: the default of 256 rows comes from a cost estimate, not from a measured crossover.

## 8. Correctness Contract

```yaml
correctness_claims:
  - id: ondemand-prefill-same-moe
    type: design_invariant
    claim: "An on-demand prefill chunk must compute the same MoE as the staged path, within per-row rel_l2 <= 2e-2."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe.rs
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe_offload.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe_stage.rs::ondemand_prefill_matches_staged_per_band
    negative_tests:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_moe_stage.rs::ondemand_prefill_matches_staged_per_band
    counterexample_paths:
      - "An on-demand range longer than the offload arm accepts, or an output offset off by a row, leaves rows with another row's MoE output."
    failure_mode: "Short prompts give different greedy output depending on the knob."
    metrics_or_markers:
      - "KERNEL-TIER op=q4m_prefill_moe"
    owner_lens: features
```
