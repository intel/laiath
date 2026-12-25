---
type: feature_spec
---
# IQ-Family and Type-42 Weight Loading

Native (no requant) dequant, matvec and MoE grouped GEMM for IQ2_S, IQ2_XXS, IQ1_M, IQ3_S, IQ4_XS, IQ4_NL and GSQ-RCO type 42.

## Frontmatter

```yaml
feature_id: quant-iq-family
feature_name: IQ-Family and Type-42 Weight Loading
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

Routed experts and dense projections keep their on-disk IQ block layouts; the loader names and sizes each dtype and the kernels decode the published block layout directly. Requantising to Q4_K would double expert bytes on a no-fit card, so every format has its own decode path and a `KERNEL-TIER` line records fast versus fallback. This is a quality-stage change: it enables serving the model on card0 and records no performance number. A separate performance stage measures its throughput effect.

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

- Kernel: IQ-family and type-42 matvec and grouped GEMM kernels (kernel-design-impl items K1-K3)

### 4.2 Impacts (bidirectional contract)

```yaml
impacts: []
# impacts_examined: "Qwen4Exp is a peer arch; no existing arch arm is edited, so no other feature's guarantee changes."
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: pending
- Covering tests: `laiath-model/src/dequant_ref.rs::dequant_iq_family_layouts`, `laiath-kernels/tests/{q2_0_kernel_test,gpu_iq2_family_test,gpu_iq4_xs_gemm_test}.rs` (no end-to-end testset covers this port)
- Known gaps: no HF oracle, so correctness is shown through output quality and internal consistency cases.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: quant-iq-family-block-layout
    type: loader_invariant
    claim: "Each IQ-family and type-42 dequant matches the published block layout; no silent CPU fallback."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-model/src/dequant_ref.rs
    expected_tests:
      - laiath/crates/laiath-model/src/dequant_ref.rs::dequant_iq_family_layouts
      - laiath/crates/laiath-kernels/tests/gpu_iq2_family_test.rs
    failure_mode: "a wrong block decode gives garbage logits"
    owner_lens: models
```
