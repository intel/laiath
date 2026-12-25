---
feature_id: quant-q3-k
feature_name: Q3_K Weight Loading
status: DONE
last_reviewed: 2026-11-24
---

# Q3_K Weight Loading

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

Q3_K block-quantized expert weights of the MiniCPM5 MoE checkpoint are loaded and dequantized on the GPU in the matvec path. Experts dominate the weight bytes, so keeping them at roughly three bits per weight is what lets the model fit the target box. The loader maps the Q3_K tensors into the same SoA layout the other K-quant formats use. Correctness is judged against BF16 reference distributions in the 2b tier.

## 2. Exposed Metrics

No metrics declared because this feature adds no new observation surface; existing `laiath_*` request metrics apply unchanged.

## 3. Test Log Markers

No markers declared because validation cases judge generated output text, not log lines.

```yaml
markers: []
```

## 4. Dependencies and Cross-Feature Impact

- Feature: `quant-q4-k-m` (shared K-quant dequant path)
- Kernel: `esimd_dequant_matvec`

```yaml
impacts: []
# impacts_examined: "New path used only by the MiniCPM5 arm / the completions route; no existing feature behaviour changes."
```

## 5. Status and Evidence

- Status: DONE
- Covering tests: no covering test under laiath/crates because validation is by task-level cases.
- Known gaps: measured results are in the validation run logs.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Contract is carried by the validation cases (output quality and conformance); no extra invariants declared yet."
```
