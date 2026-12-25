---
property_id: looped-layers
feature_name: Looped Layers (shared-weight layer reuse)
status: IN_PROGRESS
last_reviewed: 2026-12-09
type: feature_spec
---

# Looped layers

A model property: layers whose weights are applied several times per token. Inkling-2-Mini has 24 layer kinds applied in a 48-application schedule. UNVERIFIED until validated.

Registry: model property in docs/features/platform-properties.json; not a feature-registry row.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: Inkling-2-Mini
    quant: Q4_K_M
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

Because weights are shared across applications, parameter memory stays at the 24-layer size while compute and KV state scale with the 48 applications. Each application owns its own KV slot (8 global and 40 sliding-window applications per token), so context cost grows with the application count, not the layer count. The KV layout and chunking live in `kv.rs` and the schedule in `forward.rs` and `driver.rs`.

## 2. Exposed Metrics

No new metrics.

## 3. Test Log Markers

No new log markers.

## 4. Dependencies

- Feature: `inkling2-loop-model-support`

## 5. Cross-feature impact

```yaml
impacts:
  - feature_id: inkling2-loop-model-support
    kind: part_of
    reason: defines the KV slot layout for the 48-application schedule
```

## 6. Covering tests

Unit tests live next to `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/kv.rs`; their results are not recorded here (UNVERIFIED).

```yaml
correctness_claims: []
```
