---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# MiniCPM5-15B-A2.5B - Model Requirements

> Architecture details live upstream; this doc records LAIATH's support contract only.

## Frontmatter

```yaml
model_id: minicpm5-15b-a25b
model_name: MiniCPM5-15B-A2.5B (Q3_K GGUF)
hf_url: https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B
last_reviewed: 2026-11-24
```

## 1. Identity

- Artifact: Q3_K GGUF of the MiniCPM5 15B-A2.5B MoE checkpoint (weights about 6.75 GB; hash pinned when the enable lands).
- Weight licence: Apache-2.0 per the Hugging Face model card tags of `openbmb/MiniCPM5-15B-A2.5B` (checked 2026-12-25); confirm against the bundle used before redistributing the weights.

## 2. Loader Path

- Arch arm: `laiath/crates/laiath-engine-base/src/model/arch/minicpm5.rs`
- Dispatch and config: `laiath/crates/laiath-engine-base/src/model/arch_dispatch.rs`, `laiath/crates/laiath-engine-base/src/model/config.rs`

## 3. Supported Quantization Formats

```yaml
formats:
  - format: Q3_K
    code_path: laiath/crates/laiath-engine-base/src/model/arch/minicpm5.rs
    status: IN_PROGRESS
```

## 4. Validated Workloads

None yet: quality tiers 2a/2b/2c and conformance run through the stage 1 quality test set on an Intel Arc B390 (Panther Lake) Windows machine.

## 4a. Performance (stage 1 perf, Intel Arc B390 Windows machine, 8K context)

Numbers come from the recorded perf case P01 (roofline decode / prefill ratios). Roofline bounds at 8192 context: decode 66.958 tok/s, prefill 7592.86 tok/s.

Targets: decode >= 80% of roofline (min 53.566 tok/s), then prefill about 50% of roofline (min 3796.43 tok/s). Decode first.

Last committed record (commit 80461c500): decode 54.47 tok/s = 81.3% of roofline; prefill 1591.6 tok/s = 21.0% of roofline. Two earlier records at the same commit: decode 54.74 / 53.09 tok/s (81.7% / 79.3%), prefill 1573.3 / 1562.7 tok/s (20.7% / 20.6%). The decode record at 53.09 is under the 80% line, so decode sits at the target with run-to-run spread, not clearly above it.

Result against targets:
- Decode: 81.3% in the last record, target >= 80%: reached in the last record, within a spread that touches 79.3% at the same commit.
- Prefill: 21.0% in the last record, target about 50%: NOT met. Shortfall about 29 percentage points of roofline (1591.6 vs 3796.4 tok/s min, factor about 2.4). Recorded as a shortfall, not as met.

Progress over the perf rounds: decode moved from 23.5 tok/s (35% of roofline) at the first passing record to 47-55 tok/s (71-83%) and stayed in that band from the later perf rounds on; prefill moved from 40.9 tok/s (0.5%) to 1591.6 tok/s (21.0%). The per-commit history is in the git log.

Latest prefill profile (HEAD 866120868, a profiling run, not a validation record): un-traced locked prefill median 1558.2 tok/s (20.5% of 7592.86), decode median 53.32 tok/s, inside the run spread of the 80461c500 records; no gain from the Q4_K m-grid change is visible un-traced.

The prefill rounds stopped at this point by decision. Levers not yet tried: q3kgg gate_up (about 460 ms estimated headroom of 723.6 ms per 2048-token chunk set), PfAttnPaged (470.3 ms, not measured against roofline), dequant-to-bf16 plus oneDNN GEMM fusion (614.8 ms), and the small ops (moe_weighted_sum, gather_rows, rope, router, elementwise).

### Long context (2c)

Not yet measured: the 32768 and 262144 context cases had no recorded result when this document was last edited, so no number is quoted here.

## 5. Features Exercised

- Gated attention, sigmoid-router MoE - `minicpm5-moe`
- Q3_K expert weights - `quant-q3-k`
- Client API (thinking, tool calls, logprobs, streaming) - `completions-endpoint`

## 6. Status

- Status: Testing
- Context cap: 262144 tokens on the Intel Arc B390 Windows machine (weights plus KV at 28672 B/token bound the usable context; the model's own limit is 524288).

## 7. Known LAIATH-Specific Limitations

- Context on the Intel Arc B390 Windows machine is capped at 262144 by memory, below the model limit.
- Weight licence: Apache-2.0 per the upstream model card (see section 1).
- mtp_spec is served by DSpark, not MTP (the GGUF has no MTP tensors). Enable it with `--dspark-draft <draft gguf> --dspark-block-size 7 --dspark-verify-k 7` (width 8); the CLI default block size 3 gives width 4. See `docs/features/dspark-speculative-decoding.md` (minicpm5 section).
- DSpark limits on this model: single session (`--max-concurrent 1`); tool/grammar and image requests go to AR. Sampled and logprobs requests are served on the DSpark path (issue 375); this has not been run on this model. The speed-up and accept rates are not measured in this document.

## 8. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Sections 1-7 specify the support contract; quality is judged by the S1 quality cases."
```
