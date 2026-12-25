---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen3.8-27B — Model Support Record

> Architecture details live upstream; this records only LAIATH's support claims.
> Facts below were read from the local model directory (`$LAIATH_MODEL_DIR/Qwen3.8-27B-GGUF`,
> 2026-11-13) and the repo; anything not checked says so.

```yaml
model_id: qwen3.8-27b
model_name: Qwen3.8-27B
hf_url: https://huggingface.co/unsloth/Qwen3.8-27B-GGUF
last_reviewed: 2026-11-13
```

## 1. Identity

- Architecture: dense FFN + hybrid GDN/FA, 64 layers (48 GDN + 16 FA) — README supported-models table. GGUF arch string `qwen35` (`laiath/crates/laiath-model/src/arches.rs`).
- Upstream: GGUF repo `unsloth/Qwen3.8-27B-GGUF` (base `Qwen/Qwen3.8-27B`), checked against the Hugging Face listing 2026-11-13. The current repo listing (checked 2026-12-25) has no plain `Qwen3.8-27B-Q4_K_M.gguf`; it lists Q4_0, Q4_1 and `UD-` builds (`UD-Q4_K_M`, `UD-Q4_K_XL`, ...). The file below (17,106,775,008 B) is the plain Q4_K_M that an earlier revision of that repo carried: the README links it at the pinned revision `65ca473c4b541e5be2d509e2407b7d43988dfc90` (that URL resolves), so the file is no longer in the repo's latest listing.
- Pinned artifact: `Qwen3.8-27B-Q4_K_M.gguf`
- SHA-256: `7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`
- Size: 17,106,775,008 bytes
- Verified: 2026-11-13 (SHA-256 of the local file)
- Vision projector: `mmproj-BF16.gguf` (931,146,432 bytes; SHA-256 `83ee4f4f205fa514161778c41df1ea14144faa0f713510893b63c2395f5c2d53`, same file as in the unsloth repo)

Companion weights in the local model directory (served with this base):

| File | Role | Upstream source | Bytes | SHA-256 |
|---|---|---|---|---|
| `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` | DFlash2 draft | `incoai/Qwen3.8-27B-DFlash2` (safetensors only; the GGUF is a local conversion) | 1,143,006,752 | `18a380efc9b7ed8d88677fc895f5c11ae170653434ee378f7348f715c14d0594` |
| `Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf` | DSpine-b16 draft | `aj9o9/Qwen3.8-27B-DSpine-b16-GGUF` (base `tencent/Qwen3.8-27B-DSpine-b16`; same size and SHA-256 as upstream) | 1,257,892,896 | `0c6c984ac18611288d7b8f497bc347c4921e8231b1b6abf28650481eaf35ff55` |
| `dspark.gguf` | DSpark draft | `RadixArk/Qwen3.8-27B-DSpark` (safetensors only; the GGUF is a local conversion; base listed as `RadixArk/Qwen3.8-27B-NVFP4`) | 2,718,574,400 | `1a097f6f842e9afbefdb329d63fa0b1da9ea3a458dcfad8dd9047e0da9c30850` |

(`dspark.safetensors` is also in the local model directory, SHA-256 `9d26d5e637551c244d543c67c790bd0947f360e005c569e5851a185ffe692786`; it is not the same size as upstream `model.safetensors`, 3,714,723,322 B, so it is not a copy of the RadixArk file.) MTP is an embedded head in
the base GGUF (`docs/features/feature-registry.yaml`, DropKV row), not a separate file.

## 2. Loader Path

Source files (a search result; symbols not listed here):
- `laiath/crates/laiath-engine-base/src/model/weights.rs`, `config.rs`, `arches.rs`
- Dense MLP: `.../model/layers/dense_mlp.rs`; forward: `.../model/forward/qwen/layer_dispatch.rs`
- MTP head: `.../model/mtp_qwen.rs`
- Arch policy (tools, logprobs, vision, thinking, prefill chunk 4096, blessed chat-template hash): `laiath/crates/laiath-model/src/arches.rs`
- Config test: `laiath/crates/laiath-engine-base/tests/qwen38_config_test.rs`

## 3. Supported Quantization Formats

```yaml
formats:
  - format: Q4_K_M
    status: DONE          # only quant served; README lists Q4_K_M GGUF
```

## 4. Validated Workloads

CI profiles under `workloads/ci-profiles/`: `Q4_K_M-MTP-QWEN38-27B*.json`,
`Q4_K_M-PERF-QWEN38-27B*.json`, `Q4_K_M-QWEN38-27B-DFLASH2-WL{01..07,11,15-SOAK,16}.json`.
Per-workload status lives in the workload docs (not re-verified here).

## 5. Features Exercised

- MTP speculative decoding (embedded head) — `docs/features/mtp-speculative-decoding.md`
- DFlash2 (8-session continuous batching) — `docs/features/dflash-speculative-decoding.md`
- DSpark — `docs/features/dspark-speculative-decoding.md`
- DropKV (AR, MTP, DFlash2) — `docs/features/dropkv-kv-eviction.md`
- Vision input — `docs/features/qwen3vl-vision-support.md`
- SWA/radix interaction with DFlash2 — `docs/features/swa-ring-radix-interaction.md`

## 6. Status

- Status: Production (README supported-models table).
- Merge PR / first E2E log: not recorded here.

## 7. Known LAIATH-Specific Limitations

From the registry (DropKV row): DropKV covers MTP (embedded head) and DFlash2 on the
scheduler path only; DSpark, DFlash2 with another spec source, external `--mtp-gguf`
and `LAIATH_MTP_SCHEDULER=0` are rejected at startup with DropKV. Qwen3.8-27B +
DFlash2 mid-image chunk-boundary radix replay is unit-tested, not yet live-GPU e2e.

## 8. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Not authored in this record; add when a model-enable pass owns this doc."
```
