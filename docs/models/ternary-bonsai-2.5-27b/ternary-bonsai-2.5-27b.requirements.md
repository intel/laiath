---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Ternary-Bonsai-2.5-27B - Model Support Record

> Architecture details live upstream; this records only LAIATH's support claims.

```yaml
model_id: ternary-bonsai-2.5-27b
model_name: Ternary-Bonsai-2.5-27B
hf_url: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF   # upstream repo; model card licence tag apache-2.0 (checked 2026-12-25)
last_reviewed: 2026-12-05
```

## 1. Identity

- Architecture: `qwen35` dense (hybrid GDN/FA, 64 layers: 48 GDN + 16 FA + 1 MTP), same shape as `docs/models/qwen3.8-27b/`.
- Pinned artifact: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`
- SHA-256: `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`
- Size: 6,232,818,944 bytes
- Quant: PTQ1_0 (ggml type 143), see `docs/features/quant-ptq1-0.md`; weights are Hadamard-rotated, see `docs/features/hadamard-rotated-weights.md`.
- Text only: no `mmproj` beside the file.

## 2. Loader Path

- Loader and config: `laiath/crates/laiath-engine-base/src/model/weights.rs`, `config.rs` (qwen35 dense; `prism.hadamard.*` parsed into the rotation spec)
- Type 143 sizes: `laiath/crates/laiath-engine-base/src/model/weight_util.rs`; CPU reference `ptq1_0.rs`, `hadamard.rs`
- Kernels: `esimd_dequant_matvec_ptq1_0_lgrf.cpp` (decode, doubleGRF LGRF DLL), `prefill_gemm_quant.cpp` (prefill), `esimd_hadamard_rotate.cpp`

## 3. Supported Quantization Formats

```yaml
formats:
  - format: PTQ1_0
    code_path: laiath/crates/laiath-engine-base/src/model/ptq1_0.rs
    status: IN_PROGRESS
```

## 4. Validated Workloads

- No workload status recorded yet; S1 quality cases (2a, 2b-1, 2c, conformance) judge the enable.

## 5. Features Exercised

- Hybrid GDN + FA layers - exercises existing qwen35 dense path
- PTQ1_0 ternary weights - exercises `quant-ptq1-0`
- Hadamard-rotated weights - exercises `hadamard-rotated-weights`
- Thinking (`<think>` default on) and XML tool calls (`<tool_call>` function/parameter format)

## 6. Status

- Status: Testing
- S1 capabilities: ar_decode, thinking, tool_calling, logprobs, streaming, completions_api
- Stop ids: 248046, 248044
- Thinking default: on
- Tool format: XML
- Excluded in S1: vision, long_context (stage max 32768), turboquant_kv
- 2b-1 (decode / prefill / chunked self-consistency) is judged by case V09.
- 2b-2: NOT_RUN (reference level none)

The BF16 HF reference was not downloaded (a deliberate scope decision), so 2b-2 is never a PASS for this model.

## 7. Known LAIATH-Specific Limitations

- Small-M (batched decode) path for type 143 is placed in S2.
- 2b-2 KL against BF16 HF is NOT_RUN.

## 8. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Sections 1-7 specify the support contract; correctness is judged by the S1 quality cases."
```
