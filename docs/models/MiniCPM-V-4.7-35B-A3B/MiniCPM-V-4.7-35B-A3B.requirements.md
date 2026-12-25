---
type: model_requirements
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# MiniCPM-V-4.7-35B-A3B (text-only AR) — Model Requirements Specification

> **Purpose**: Record this model's enablement in LAIATH — what is supported, what code
> path serves it, and the facts that justify its release profile — without duplicating upstream
> model-card content.
>
> **Architecture details**: See https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B for the
> upstream model card.
>
> This document covers **MiniCPM-V-4.7-35B-A3B**, a 35B-parameter sparse MoE model whose
> GGUF reports `general.architecture = qwen35moe`.

---

## Frontmatter

```yaml
model_id: minicpm-v4.7-35b-a3b
model_name: MiniCPM-V-4.7-35B-A3B (text-only AR, Q4_K_M)
hf_url: https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf   # GGUF repo; upstream base: openbmb/MiniCPM-V-4.7-35B-A3B
base_model: https://huggingface.co/Qwen (qwen35moe architecture family)
last_reviewed: 2026-10-09
```

---

## 1. Identity

- HuggingFace page: `https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-gguf` (base: `openbmb/MiniCPM-V-4.7-35B-A3B`). Upstream also publishes a DSpark drafter, `openbmb/MiniCPM-V-4.7-35B-A3B-DSpark-gguf`, which is not in the local model directory.
- Canonical artifact (pinned, in the local model directory):
  `$LAIATH_MODEL_DIR/MiniCPM-V-4.7/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf`
- GGUF `general.name = "MiniCPM-V-4.7-35B-A3B"`, `general.architecture = "qwen35moe"`.
- Size on disk at Q4_K_M: **21.17 GB**, vs about 21 GB for the Qwen3.6-35B-A3B-UD-Q4_K_M
  file. This is the single most important sizing fact for anyone
  choosing `--max-ctx` / `--max-concurrent` for this model.
- The served model id is the GGUF **file stem**, not `general.name`
  (`model_id_for_gguf` in `laiath/crates/laiath-api/src/decisions/config.rs`): the staged filename
  `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` therefore serves as model id
  `MiniCPM-V-4_7-35B-A3B-Q4_K_M` — this is load-bearing for the release profile's
  `model_id` key and for every ci-profile that targets this model.
- **SMOE profile**: ci-profile `Q4_K_M-SMOE-MINICPM-V47` (`--no-mtp --max-concurrent 1 --max-ctx 32768
  --kv-cache-dtype bf16 --ssd-moe-enable --ssd-pool-stats`, report_group SMoE); CI profile `smoe-minicpm-v47` with env
  bundle `LAIATH_BENCH_MTP=off`, `LAIATH_MOE_SSD_ENABLE=1`, `LAIATH_SMOE_ENABLE=1`, `LAIATH_SMOE_PREFILL_ARENA=1`,
  `LAIATH_SSD_POOL_STATS=1`. No measured results (quality or perf) are recorded in this document.
- **BFCL**: profile `smoe-minicpm-v47`, key `laiath-minicpm-v47-FC` (`model_name=MiniCPM-V-4_7-35B-A3B-Q4_K_M`). The CI
  BFCL profile runs at the effective env `LAIATH_POOL_BLOCKS=2000`, THINKING_MODE default `high`.
- **AR profile**: CI profile `minicpm-v47` (resident AR) with env bundle `LAIATH_BENCH_MTP=off`,
  `LAIATH_MODEL_KEY=laiath-minicpm-v47-FC` (a CI-profile variable, not a server knob), no SMOE/SSD keys; inherits max-ctx 32768 / pool 2000 / THINKING_MODE;
  Peak memory and ready time, measured on a 32 GB machine: a 25718-token prompt returned status 200; `vram_peak_mib=24807`
  (`global_mib=26031`), per-request peak summaries `first_peak_mb=24485.5` / `last_peak_mb=24807.3`; process
  `proc_peak_commit_mib=26398`, `proc_peak_ws_mib=23419`; `headroom_mb=2093` against `agent_budget_mb=26900`. System
  free memory dipped to `sys_min_avail_mib=2` (of `sys_total_mib=32381`) during that request, with no OOM. Memory use on other machines was not measured. Ready time `launcher_s=54` / `wall_s=58.6` (limit 120); the AR path has no expert store,
  so no SMOE expert store applies. No SMOE/SSD offload was active (`offload=0`).

## 2. Loader Path

- GGUF `general.architecture = qwen35moe` is served by LAIATH's **existing**
  `qwen35moe` path with **zero engine code changes**.
- `qwen35moe.block_count = 40`, `rope.dimension_count = 64`,
  `attention.head_count = 16`, `rope.dimension_sections = [11,11,10,0]` (accepted
  cleanly: `11+11+10 = 32 == 64/2`, no M-RoPE fallback needed).
- `qwen35moe.full_attention_interval = 4`: a **3:1 GDN:FA layer interleave**, giving
  **10 full-attention (FA) layers at indices 3,7,11,15,19,23,27,31,35,39, and 30
  GatedDeltaNet (GDN) layers**. This is the single most load-bearing
  architecture fact for anyone sizing KV cache for this model: only the 10 FA layers
  carry block-based KV; GDN layers use recurrent state instead.
- `head_dim = attention.key_length = 256` (NOT `embedding_length/head_count = 128`),
  with `head_count_kv = 2`.
- No model-name string special-casing exists anywhere in `laiath/crates/*/src`;
  `general.name` is read only as a human label.

## 3. Supported Quantization Formats

```yaml
formats:
  - format: Q4_K_M
    code_path: laiath/crates/laiath-model (qwen35moe arch path, shared with Qwen3.5/3.6)
    status: DONE
```

Other quantization formats are not covered by this enablement; add a row here if
validated later.

## 4. Validated Workloads

- First ModelEnable 2a/2b/2c baselines for this model: the
  `baselines/*minicpm-v4.7-35b-a3b*` artefacts produced by the enablement. **These are the
  model's FIRST baselines, not a match against a prior number.**
- Perf sweep (1K / 8K / 32K context): `workloads/tests_e2e/test_perf_sweep.py`
  `test_perf_sweep_minicpm_v47`, `CASES_MINICPM = [("1K",1000,2048),("8K",8000,10240),
  ("32K",32000,37888)]`. Throughput/bandwidth numbers are **not recorded in
  this document** (quality and perf cases); none were
  available when it was written.

## 5. Features Exercised

- MoE expert routing (`expert_shared_feed_forward_length = 512`) — same
  `qwen35moe` routing code path as Qwen3.5/3.6.
- Hybrid GDN + FA layers (3:1 interleave, 10 FA / 30 GDN).
- No MTP / speculative decode: the GGUF ships **no `nextn.*` tensors**, so
  `config.rs`'s embedded-NextN exclusion computes `mtp_blocks = 0`, `n_layers = 40`,
  `mtp_block_idx = None` — MTP is off by construction. `--no-mtp` is a
  harmless no-op belt-and-braces flag, not a requirement.
- No vision tower: `--mmproj` is not passed. Absence of a vision tower (an
  `ROption<RString>`, `mmproj_path` in `laiath-api`, whose `ROption::RNone` arm leaves
  `vision_weights = None`) is already the supported text-only default
  (`laiath-engine-base/src/lib.rs`), proven by the test
  `from_config_without_mmproj_path_leaves_vision_weights_none`
  (`laiath-engine-base/src/lib.rs`). Vision enablement for this model is a
  separate, future task.

## 6. Status

- Status: Testing (first enablement task; promote to Production after the full
  validation passes, including the GPU perf sweep).

## 7. Known LAIATH-Specific Limitations

- The 21.17 GB Q4_K_M weights are **never fully resident** on the test machine's device
  (Arc B390, ~16.4 GB global memory). With an
  empirically-safe USM ceiling of `0.78 x global ~= 12.8 GB` (`weights.rs`),
  `cache_all_layers` caches what fits and streams the rest, and the dGPU arena spills
  to shared USM rather than aborting (`gpu.rs`). **This is not
  an OOM risk** — the loader streams by design, the same mode the ~12 GB Qwen3.6
  incumbent already uses, one notch further. The real cost is **decode throughput**,
  not fitting in memory; concrete tok/s numbers are pending (first GPU
  run) rather than projected here.
- KV cache footprint is small regardless of model size, because only the 10 FA
  layers carry block-based KV: `fa_per_block_bytes = (10*2*256)*64*4 = 1_310_720 B`,
  giving roughly 1.0-1.6 GB of KV pool at the configs tested.
- Upstream `tc-mb/llama.cpp`'s `model/support-minicpm-v-4.7` branch requirement is a
  llama.cpp concern and does **not** apply to LAIATH, which has its own GGUF reader
  and its own M-RoPE implementation — no upstream-llama.cpp parity assumption is made
  anywhere in this enablement. Do not assume this LAIATH enablement
  tracks that vendor branch.
- Chat-template fingerprint (7250 bytes,
  sha256 `c4531cacbf2a0ab65170433d7a4f371d11b7599cf96c04b192e6372432636c70`) is
  appended to `QWEN35MOE_BLESSED` in `laiath/crates/laiath-model/src/arches.rs`
  (added with this enablement). `blessed_template_hashes` is
  **advisory-only**: a missing blessed hash produces a misleading
  `tools_unsupported=hash_mismatch` load-time log, not a load failure — the real
  tool-calling admission check is the structural `<tool_call>`-marker guard.

## 8. Correctness Contract

```yaml
correctness_claims:
  - id: no-mtp-tensors-ar-only
    type: loader_invariant
    claim: "The GGUF ships no nextn.* tensors, so this model always loads and serves AR-only; --no-mtp is a no-op, never a requirement."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/config.rs
    expected_tests:
      - the enablement test set asserts mtp_blocks=0
    failure_mode: "If nextn.* tensors were silently present and misread, MTP would activate unexpectedly for a model that was never validated with speculative decode."
    owner_lens: models

  - id: full-attention-interval-present
    type: loader_invariant
    claim: "qwen35moe.full_attention_interval must be present and equal to 4 (10 FA layers at indices 3,7,...,39); its silent absence would make `config.rs` treat all 40 layers as GDN."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/config.rs
    expected_tests:
      - the enablement test set
    failure_mode: "All-GDN degeneration: the model still loads and serves, but silently wrong (no full attention anywhere), with no load-time error."
    owner_lens: models

  - id: text-only-no-mmproj-default
    type: forward_invariant
    claim: "Serving this GGUF with no --mmproj flag is the supported, correct text-only configuration; vision_weights stays None by construction."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/lib.rs
    expected_tests:
      - laiath-engine-base/src/lib.rs::from_config_without_mmproj_path_leaves_vision_weights_none
    failure_mode: "A future vision-enablement change could accidentally require --mmproj for this model's text-only path, breaking the release profile."
    owner_lens: models
```
