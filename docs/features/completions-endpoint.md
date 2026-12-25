---
feature_id: completions-endpoint
feature_name: Completions Endpoint
status: DONE
last_reviewed: 2026-11-27
---

# Completions Endpoint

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

The /v1/completions route accepts a raw prompt and returns generated text, with streaming, stop strings and logprobs. It shares the generation path with chat completions but skips template rendering, so a client sends the exact token context it wants. The model-enable quality tier uses it for continuation tests where no chat template should interfere.

## 2. Exposed Metrics

No new metrics; existing `laiath_*` request metrics apply.

## 3. Test Log Markers

No new log markers.

```yaml
markers: []
```

## 4. Dependencies and Cross-Feature Impact

- Feature: `sse-streaming`

```yaml
impacts: []
# impacts_examined: "New path used only by the MiniCPM5 arm / the completions route; no existing feature behaviour changes."
```

## 5. Status and Evidence

- Status: DONE (route live in `laiath/crates/laiath-api/src/server.rs`; server-wide raw mode via `--raw-completions` / `LAIATH_RAW_COMPLETIONS=1`, per-request via `raw_prompt`)
- Covering tests: no covering test under laiath/crates because validation is by end-to-end cases.
- Known gaps: no measured results are recorded yet.

## 6. Correctness Contract

```yaml
correctness_claims: []
```
