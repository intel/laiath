---
feature_id: quant-ptq1-0
feature_name: PTQ1_0 Ternary Weight Loading
status: IN_PROGRESS
last_reviewed: 2026-12-05
type: feature_spec
---

# PTQ1_0 Ternary Weight Loading

PTQ1_0 is ggml tensor type 143 (PrismML, not in upstream ggml): 128 elements per 28-byte block, ternary trits and one fp16 scale, 1.75 bit per element. Component C1 of the Ternary-Bonsai-2.5-27B enable (S1 quality).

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

Every matmul weight of the Ternary-Bonsai-2.5-27B checkpoint is stored as PTQ1_0 blocks. A block holds 24 bytes of packed trits (5 trits per byte, 120 values), 2 bytes of packed trits (4 trits per byte, 8 values) and an fp16 scale; a value is `(trit - 1) * d` with trit in {0,1,2}. The blocks are read natively and packed on-device in their on-disk layout, never repacked on the host. Decode uses a dedicated dequantizing GEMV kernel (K1) and prefill uses a dequantizing GEMM path (K2); a CPU reference dequantizer (`ptq1_0.rs`) defines the expected values. Output text is judged by the quality cases; no speed number is claimed here.

## 2. Exposed Metrics

No metrics declared because this feature adds no new observation surface; existing `laiath_*` request metrics apply unchanged.

## 3. Test Log Markers

No markers declared because the S1 quality cases judge generated output text, not log lines.

```yaml
markers: []
```

## 4. Dependencies and Cross-Feature Impact

- Feature: `hadamard-rotated-weights` (the type-143 weights are stored in the rotated basis; both are needed for correct output)
- Kernel: `esimd_dequant_matvec_ptq1_0` (K1 decode GEMV), prefill dequant in `prefill_gemm_quant.cpp` (K2)

```yaml
impacts: []
# impacts_examined: "New dtype used only by the Ternary-Bonsai arm of the qwen35 dense path; existing quant paths and their tests are unchanged."
```

## 5. Status and Evidence

- Status: IN_PROGRESS
- Covering tests: no covering test under laiath/crates because validation is by task-level cases (S1 quality testset V08, V09, V10; V07 checks the registry rows and docs).
- Known gaps: the small-M path (batched decode, M between 2 and the prefill threshold) is placed in S2.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Contract is carried by the S1 quality cases (2a, 2b-1, fork-logit parity) and the CPU reference ptq1_0.rs; no extra invariants declared yet."
```
