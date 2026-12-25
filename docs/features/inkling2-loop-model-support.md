---
feature_id: inkling2-loop-model-support
feature_name: Inkling-2 Loop Model Support
status: IN_PROGRESS
last_reviewed: 2026-12-11
type: feature_spec
---

# Inkling-2 loop model support

Support for the `inkling2_loop` architecture: shared-weight layers applied several times per token (48 applications over 24 layers), relative-position attention, attention residuals, 128-expert MoE with NVFP4 experts and expert-pool offload. Perf is measured at 4k/8k (see §6), status per point in the model doc §4; quality per the quality stage.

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

The loop schedule applies each shared layer more than once per token, so one decoded token costs 48 layer applications (8 global, 40 sliding-window) and KV slots are allocated per application, not per layer. MoE experts exceed the iGPU page limit, so they are served from an expert pool and loaded on demand. Throughput therefore depends on the expert-pool hit rate and the application count; loop-term note: 48 layer applications per token (layers 6-17 x loop count 3), gated on the GGUF `{arch}.loop.start` / `.loop.end` keys; KV per application, SWA applications capped at the 1024 window (8192 ctx: 8 global + 40 SWA applications, 440041472 B per token incl. 3833856 B conv state); the prefill SWA attention term uses the prefix capped at the window; expert-miss traffic is not in the bound. Measured points: model doc §4.

## 2. Exposed Metrics

No new metrics; existing engine metrics apply.

## 3. Test Log Markers

No new log markers.

## 4. Dependencies

- Feature: `quant-nvfp4`
- Property: `looped-layers` (docs/features/platform-properties.json; spec docs/features/looped-layers.md)
- Kernel: `laiath/crates/laiath-kernels/sycl/esimd_moe_batched.cpp`

## 5. Cross-feature impact

```yaml
impacts:
  - feature_id: quant-nvfp4
    kind: depends_on
    reason: expert tensors are ggml type 40
  - property_id: looped-layers
    kind: depends_on
    reason: 48-application schedule and KV slot layout
```

## 6. Covering tests

Perf checks at 4k and 8k context print `PERF_RATIO roofline.decode_4k|prefill_4k|decode_8k|prefill_8k`.

```yaml
correctness_claims: []
# empty: no correctness claim is made
```

Code: `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/` (`driver.rs` decode, `prefill.rs` prefill, `weights.rs` loader and expert pool). Model doc: `docs/models/inkling2-mini/inkling2-mini.requirements.md`.

Draft-model speculative decoding on this architecture: see `docs/features/inkling2-mtp-spec.md`.
