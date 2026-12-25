---
feature_id: quant-nvfp4
feature_name: NVFP4 Weight Loading
status: IN_PROGRESS
last_reviewed: 2026-12-09
type: feature_spec
---

# NVFP4 (ggml type 40) expert weights

Loads and runs ggml type 40 NVFP4 MoE expert tensors, with a nullable per-expert scale. Used by Inkling-2-Mini. No end-to-end validation result is recorded in this document.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: Inkling-2-Mini
    quant: NVFP4
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

NVFP4 stores 4-bit values with block scales, shrinking expert weights relative to wider formats and lowering memory traffic per expert read. The MoE kernel (`esimd_moe_batched.cpp`) dequantizes by expert id and applies the per-expert scale when present. The effect on accuracy is judged by quality case 2b-1 only; the 2b-2 reference level is none, so no KL claim is made.

## 2. Exposed Metrics

No metrics declared because no new `laiath_*` metric is added.

## 3. Test Log Markers

No markers declared because validation uses testset case ids, not new marker vocabulary.

## 4. Dependencies

- Kernel: `laiath/crates/laiath-kernels/sycl/esimd_moe_batched.cpp`
- Feature: `inkling2-loop-model-support`

## 5. Cross-feature impact

```yaml
impacts:
  - feature_id: inkling2-loop-model-support
    kind: enables
    reason: the model's experts use this format
```

## 6. Covering tests

Kernel harness: `laiath/crates/laiath-kernels/tests/moe_fp4_harness.rs`. Its result is not recorded here (UNVERIFIED).

```yaml
correctness_claims: []
```
