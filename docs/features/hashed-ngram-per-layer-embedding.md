---
type: feature_spec
---
# Hashed N-gram Per-Layer Embedding

Per-layer embedding at layer 1 looked up from a host-side 28.8 GB hashed 3-gram table (16 heads x 160) with conv1d(4) and key/value projections.

## Frontmatter

```yaml
feature_id: hashed-ngram-per-layer-embedding
feature_name: Hashed N-gram Per-Layer Embedding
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

The PLE table never resides on the card nor fully in RAM: 16 rows per token are read by host mmap lookup. History and conv state are kept per session and snapshotted with the other recurrent state, so prefix reuse stays consistent. This is a quality-stage change: it enables serving the model on card0 and records no performance number. Its throughput effect is not recorded here.

## 2. Exposed Metrics

no metrics declared because this quality stage adds log markers only, no `laiath_*` metric.

## 3. Test Log Markers

```yaml
markers:
  - name: ple_placement
    regex: "\[mem\] ple placement=host"
    emitted_by: laiath-engine-base kernel tier selection at model load
    log_artifact: laiath-api server log
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `split-gguf-loading`
- Feature: `moe-expert-ssd-offload`

### 4.2 Impacts (bidirectional contract)

```yaml
impacts: []
# impacts_examined: "Qwen4Exp is a peer arch; no existing arch arm is edited, so no other feature's guarantee changes."
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: pending
- Covering tests: `arch/qwen4exp_ple.rs::ple_row_ids_golden`, `arch/qwen4exp_ple.rs::ple_params_from_meta`, `forward/qwen4exp_prefill.rs::ple_chunk_row_ids_match_per_token`, `laiath-kernels/tests/gpu_ple_mix_test.rs` (no e2e testset in the port task; no end-to-end test set is recorded for this port)
- Known gaps: no HF oracle exists, so correctness is shown through output quality and internal consistency cases.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: ple-host-placement
    type: loader_invariant
    claim: "The PLE table stays host-side (bytes_device 0) and is read per token."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/arch/qwen4exp_ple.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/model/arch/qwen4exp_ple.rs::ple_row_ids_golden
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4exp_prefill.rs::ple_chunk_row_ids_match_per_token
    failure_mode: "OOM on card0 or wrong embeddings"
    owner_lens: models
```
