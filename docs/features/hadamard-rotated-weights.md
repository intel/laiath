---
feature_id: hadamard-rotated-weights
feature_name: Hadamard-Rotated Weights
status: IN_PROGRESS
last_reviewed: 2026-12-05
type: feature_spec
---

# Hadamard-Rotated Weights

GGUF weights stored in a blockwise Hadamard basis, with runtime rotation of the activations. Component of the Ternary-Bonsai-2.5-27B model enable.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: Ternary-Bonsai-2.5-27B
    quant: PTQ1_0
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

The checkpoint carries `prism.hadamard.*` metadata (version, block size 1024, transform "normalized-sylvester-walsh-hadamard", explicit sign vectors per input width, `gdn_v_grouped`). The listed weights are stored pre-rotated along their input dimension, so the runtime rotates each matmul input (sign vector, then a normalized Walsh-Hadamard transform per 1024-element block) before the matmul. One rotation is computed per distinct matmul input and shared by the matmuls that read it. The gathered `token_embd` row is rotated back with the inverse transform. The whole path is gated on `prism.hadamard.version`, so a GGUF without the key takes the unchanged path. Without the rotation every token is wrong, which is why it ships with the first correct decode.

## 2. Exposed Metrics

No new metrics; existing `laiath_*` request metrics apply.

## 3. Test Log Markers

No new log markers.

```yaml
markers: []
```

## 4. Dependencies and Cross-Feature Impact

- Feature: `quant-ptq1-0` (the rotated weights are PTQ1_0 tensors)
- Kernel: `esimd_hadamard_rotate` (per-1024-block rotation on device); CPU reference in `hadamard.rs`

```yaml
impacts: []
# impacts_examined: "Gated on prism.hadamard.version; models without the key take the unchanged path. The KV-cache FWHT in TurboQuant/OSCAR is a separate 256-point transform and is not touched."
```

## 5. Status and Evidence

- Status: IN_PROGRESS
- Covering tests: no covering test under laiath/crates because validation is by end-to-end cases.
- Known gaps: none recorded for S1.

## 6. Correctness Contract

```yaml
correctness_claims: []
```
