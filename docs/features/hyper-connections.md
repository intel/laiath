---
type: feature_spec
---
# Hyper-Connections Residual Stream

Four-stream (4x2560) residual with low-rank (320) down/up mixing, an inject step and wide RMSNorm per sublayer, collapsed by output_hc before the LM head.

## Frontmatter

```yaml
feature_id: hyper-connections
feature_name: Hyper-Connections Residual Stream
status: IN_PROGRESS
last_reviewed: 2026-11-11
```

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-11
    model: Qwen3.8-Flash-Next
    quant: IQ2_XS
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

The residual stream is four parallel streams instead of one. Each sublayer reads a mixed view and writes back through low-rank mixing; the hc norms replace the plain attn, post-attn and output norms. Prefill applies the same semantics as decode so prefilled and decoded states agree. This is a quality-stage change: it enables serving the model on card0 and records no performance number. A separate performance stage measures its throughput effect.

## 2. Exposed Metrics

no metrics declared because this quality stage adds log markers only, no `laiath_*` metric.

## 3. Test Log Markers

```yaml
markers:
  - name: KERNEL-TIER
    regex: "KERNEL-TIER op="
    emitted_by: laiath-engine-base kernel tier selection at model load
    log_artifact: laiath-api server log
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `quant-iq-family`

### 4.2 Impacts (bidirectional contract)

```yaml
impacts: []
# impacts_examined: "Qwen4Exp is a peer arch; no existing arch arm is edited, so no other feature's guarantee changes."
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: pending
- Covering tests: `laiath-kernels/tests/hc_mix_kernel_test.rs`, `forward/qwen4exp_prefill.rs::layer_major_equals_chunk_major`, `mod tests` of `forward/qwen4exp.rs` (no e2e testset in the port task; no end-to-end test set is recorded for this port)
- Known gaps: no HF oracle exists, so correctness is shown through output quality and internal consistency cases.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: hyper-connections-prefill-decode-agree
    type: loader_invariant
    claim: "Prefill and decode apply identical hc mixing so their states agree."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4exp.rs
    expected_tests:
      - laiath/crates/laiath-kernels/tests/hc_mix_kernel_test.rs
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4exp_prefill.rs::layer_major_equals_chunk_major
    failure_mode: "prefix/decode drift and incoherent output"
    owner_lens: models
```
