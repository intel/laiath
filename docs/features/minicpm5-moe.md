---
feature_id: minicpm5-moe
feature_name: MiniCPM5 MoE Architecture
status: DONE
last_reviewed: 2026-11-24
type: feature_spec
---

# MiniCPM5 MoE Architecture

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

The minicpm5 architecture was mapped to Other in config.rs and had no engine arm. The new arm adds gated attention, a sigmoid router with top-k expert selection and Q3_K expert weights, with plain rope and full attention on all layers. Thinking tokens and the tool-call template need matching arm entries so supports_thinking and supports_tools report true. Long context depends on the per-token KV size and the box memory ceiling stated in the model doc.

Capabilities: DSpark speculative decoding is admitted for this arch (draft GGUF via `--dspark-draft`, taps at target layers 1,7,13,19,25, width 8 with `--dspark-block-size 7 --dspark-verify-k 7`); see `docs/features/dspark-speculative-decoding.md`. No speed-up or accept rate is recorded here (not measured; left to a performance stage).

## 2. Exposed Metrics

No metrics declared because this feature adds no new observation surface; existing `laiath_*` request metrics apply unchanged.

## 3. Test Log Markers

No markers declared because the validation cases judge generated output text, not log lines.

```yaml
markers: []
```

## 4. Dependencies and Cross-Feature Impact

- Feature: `quant-q3-k`
- Feature: `completions-endpoint` (client API exercised by the enable)

```yaml
impacts: []
# impacts_examined: "New path used only by the MiniCPM5 arm / the completions route; no existing feature behaviour changes."
```

## 5. Status and Evidence

- Status: DONE
- Covering tests: no covering test under laiath/crates because validation is by task-level cases (one case checks the registry rows and model doc).
- Known gaps: measured results are in the validation run logs.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Contract is carried by the validation cases (output quality and conformance); no extra invariants declared yet."
```
