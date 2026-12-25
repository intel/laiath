---
feature_id: inkling2-vision-support
feature_name: Inkling-2 Vision Support
status: IN_PROGRESS
last_reviewed: 2026-12-20
type: feature_spec
---

# Inkling-2 vision support

Image input for Inkling-2-Mini. A separate mmproj GGUF (projector arch `inkling2v`) holds a 23-layer ViT. The engine loads it with `--mmproj <file>`, runs the ViT on each image, and splices the resulting rows into the text embedding stream at the `<|content_image|>` marker span (token id 200054) during `inkling2_loop` prefill. Without `--mmproj`, a request that carries an image is refused.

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

Each image is resized and patched (patch 20, 2x2 merge, so one merged row per 40x40 pixels), run through the ViT (CLS row, pre-LN, interleaved axial RoPE, bilinear position-embed interpolation), and projected to 2304-wide rows in raster order of merged groups. The chat renderer emits one `<|content_image|>` marker per merged row, and prefill replaces the text embedding at each marker position with the matching image row. Text-only requests do not touch the ViT, so their path is unchanged. No measured numbers are claimed here; throughput belongs to the performance stage.

### Served behaviour

- Flag: `--mmproj <path>` loads the `inkling2v` ViT; a load failure with an explicit flag is a hard error.
- Refusal: an image request on a server started without `--mmproj` is refused, never silently dropped.
- Image URLs are resolved before request translation (handler.rs precondition of the vision capability).
- Token count: per-arch `VisionTokens { image_token_id: 200054, merge: 2, patch: 20 }`; the count of 200054 ids in the prompt equals the number of merged rows (`(H/40)*(W/40)`).
- Embedding rows: `vit_forward_images` returns `[n_merged, 2304]` rows in raster order of merged 2x2 groups after dropping the CLS row; the row count equals that token count.

### Conformance notes

- Served template has a generation tail: the upstream HF Inkling chat template has no generation tail, while the engine's served template (`INKLING2_SERVED_TEMPLATE` in `arches.rs`) appends `<|message_model|>` (id 200001). The test driver strips that one trailing id from the engine side only (`--served-gen-tail 200001`). The conf-renderer goldens are therefore a self-comparison on the tail.
- Vision parity rule: a near-tie divergence ends that prompt's comparison; a confident (non-near-tie) divergence is FAIL; below the comparison floor the result is INCONCLUSIVE (exit 75), never PASS.
- Vision radix reuse: radix snapshots are taken at prefill chunk ends only (chunk 512); a hit stops before the image span; the radix-off twin run must produce equal text.

### Known limits

- The mmproj file is upstream only (BF16/F16/F32); it is not part of the model GGUF.
- Images run solo and not with speculative decoding (spec is greedy text only, see `inkling2-mtp-spec`).
- One image grid_t only (still images); no video.
- Quality bounds beyond the structural checks and the HF parity taps are UNVERIFIED.

## 2. Exposed Metrics

No new metrics; the ViT load logs `[vit] inkling2v ViT loaded`.

## 3. Test Log Markers

```yaml
markers:
  - name: vit_loaded
    regex: "\\[vit\\] inkling2v ViT loaded"
    emitted_by: laiath-api --mmproj
    log_artifact: runs/s5q/head/server.log
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `inkling2-loop-model-support`

### 4.2 Impacts

```yaml
impacts:
  - feature_id: inkling2-mtp-spec
    kind: no-impact-known
    reason: "image requests run autoregressive; the spec route is unchanged for text"
    coverage_added: null
  - feature_id: inkling2-concurrency
    kind: co-activates
    reason: "radix prefix reuse with an image span stops before the image"
    coverage_added: null
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Covering tests: no covering test under `laiath/crates/**/tests/` yet; unit tests live in `laiath/crates/laiath-engine-base/src/model/vit.rs` (`inkling2v_load_permute_ls_fold`).

## 6. Correctness Contract

```yaml
correctness_claims: []
```
