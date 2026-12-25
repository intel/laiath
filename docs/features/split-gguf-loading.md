---
type: feature_spec
---
# Split GGUF Loading

Split-GGUF shards are opened as one tensor namespace through mmap, so a 68 GB model loads on a 30 GiB host without reading a shard into RAM.

## Frontmatter

```yaml
feature_id: split-gguf-loading
feature_name: Split GGUF Loading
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

Opening shard 00001 of a `*-0000k-of-0000n.gguf` set discovers its siblings by name, merges the tensor tables, and returns each tensor as a byte slice of the owning shard's mmap. Weights that fit are uploaded to the device; the cold expert tier reads shard bytes on demand. No shard is ever copied wholesale into host memory. This is a quality-stage change: it enables serving the model on card0 and records no performance number. A separate performance stage measures its throughput effect.

## 2. Exposed Metrics

no metrics declared because this quality stage adds log markers only, no `laiath_*` metric.

## 3. Test Log Markers

```yaml
markers:
  - name: MODEL-LOADED
    regex: "MODEL-LOADED arch=qwen4exp"
    emitted_by: laiath-engine-base model loader
    log_artifact: laiath-api server log
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `moe-expert-ssd-offload`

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
- Covering tests: `laiath-model/tests/gguf_guard.rs` (no end-to-end testset covers this port)
- Known gaps: no HF oracle, so correctness is shown through output quality and internal consistency cases.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: split-gguf-loading-shards-mmap
    type: loader_invariant
    claim: "Every tensor of every shard resolves to a slice of its owning shard mmap; no shard is read whole into RAM."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-model/src/gguf.rs
    expected_tests:
      - laiath/crates/laiath-model/tests/gguf_guard.rs
    failure_mode: "a missing shard or a whole-shard read exhausts host memory"
    owner_lens: models
```
