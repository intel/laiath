---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen3.8 Flash Next (GSQ-RCO IQ2_XS) Requirements

## Frontmatter

```yaml
model_id: qwen38-flash-next
model_name: Qwen3.8-Flash-Next (GSQ-RCO IQ2_XS, arch qwen4exp)
hf_url: null
last_reviewed: 2026-11-11
```

## 1. Identity

- Artifact (2 shards): `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf` (39225954592 bytes) and `...-00002-of-00002.gguf` (28800138432 bytes), kept in a local model directory (`$LAIATH_MODEL_DIR`).
- Source: the shards match the `IQ2_XS/` files of the public repo `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (base model `Qwen/Qwen3.8-Flash-Next`), checked 2026-12-25 by file name; the checksum is not compared here.
- Artifact SHA-256: not recorded here (the guard run fills it, see `tools/tok-conformance/models.json`).
- Arch tag `qwen4exp`: 512 routed experts top-10 plus a shared expert, layers (GE GE GE AE) x 12, 4x2560 hyper-connection residual, FA indexer top-2048 over KV compressed by 4, hashed 3-gram per-layer embedding, context 262144.

## 2. Loader Path

- Loader: `laiath/crates/laiath-model/src/gguf.rs` (split shards by mmap), `laiath/crates/laiath-engine-base/src/model/weights.rs`.
- Forward entry: `laiath/crates/laiath-engine-base/src/model/forward/qwen4exp.rs` (decode), `qwen4exp_prefill.rs`, `qwen4exp_attn.rs`, `qwen4exp_moe.rs`.
- Arch module: `laiath/crates/laiath-engine-base/src/model/arch/qwen4exp.rs`, `qwen4exp_kv.rs`, `qwen4exp_ple.rs`; arch tag mapped in `config.rs`.

## 3. Supported Quantization Formats

```yaml
formats:
  - format: GSQ-RCO IQ2_XS mix (IQ2_S, IQ2_XXS, IQ1_M, IQ3_S, IQ4_XS, IQ4_NL, type 42, BF16)
    code_path: laiath/crates/laiath-engine-base/src/model/kernels.rs
    status: IN_PROGRESS
```

## 4. Validated Workloads

- `workloads/ci-profiles/IQ2_XS-QWEN4EXP.json` - single-session smoke and quality cases.
- WL-11 and WL-07 multi-session rows move to S3; WL-13 (vision) is not applicable (no mmproj).

## 5. Features Exercised

- Split GGUF loading - `split-gguf-loading`
- IQ-family and type-42 weights - `quant-iq-family`
- Hyper-connections - `hyper-connections`
- Hashed n-gram PLE - `hashed-ngram-per-layer-embedding`
- MoE expert offload (3 tier, shard-mmap cold tier) - `moe-expert-ssd-offload`
- Model-level thinking, tools, logprobs, streaming, completions, long context - `qwen4exp-model-support`

## 6. Status

- Status: Testing (S1 quality stage)
- Merge PR: pending
- First E2E pass run: pending

## 7. Known LAIATH-Specific Limitations

Gaps from having no Hugging Face reference:

- Tier 2b per-layer cosine vs HF cannot run: the 2b driver prints `SKIP: no HF bf16 oracle` and the case is INCONCLUSIVE (env-skipped), not a PASS.
- Row5 is omitted: no committed baseline for this model.
- Tier B uses a differential against Qwen3.8-27B (same tokenizer and template bytes), not an HF-direct comparison.
- bfcl runs first-run with no baseline.
- Multi-session WL-11 / WL-07 are not covered in S1 (S3); long context is single-session on the AR path.
- Single card0 only; no tensor parallel.

## 7b. MTP speculative decode

- Head file: `strata-mtp/mtp-q2_0.gguf` (a directory name in the local model dir, relative to it), a separate file; the IQ2_XS GGUF holds no MTP head. Profile: `workloads/ci-profiles/IQ2_XS-MTP-QWEN4EXP.json` (the AR profile argv plus `--mtp-gguf`).
- Route: `[q4e_mtp] route=mtp` per request when a head is loaded, `--max-concurrent 1` and the request needs no grammar, logprobs or images; otherwise `route=ar reason=<code>` (`--no-mtp` gives `disable_mtp`). Greedy and sampled requests both take it.
- Knobs: default-on perf switches with rollbacks (`LAIATH_GU2`, `LAIATH_QD3`, `LAIATH_RT2`, `LAIATH_HC_BCDE_FUSED`, `LAIATH_Q4E_GDN_FUSED`, `LAIATH_Q4E_MAINT_OVERLAP`) and opt-ins (`LAIATH_Q4E_SMOE`, `LAIATH_MOE_TABLE_PREFETCH`, `LAIATH_GU2_PIPE`, `LAIATH_GU_Q8`). Table and defaults: `docs/features/qwen4exp-mtp.md` section 6.
- Status: validation of the pull-request tree is not complete; see the feature doc section 7.

## 8. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "The invariants live in the feature docs: split-gguf-loading, quant-iq-family, hyper-connections, hashed-ngram-per-layer-embedding."
```

## 9. S1 Performance Status (UNMET)

S1 performance targets are NOT met:

- Decode: 50.44 tok/s = 35.7% of the 141.41 tok/s bound (target 80%).
- Prefill: 1129.36 tok/s = 10.9% of the 10316 tok/s bound (target 50%).
