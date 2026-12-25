---
type: feature
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen4Moe Model Support

## Frontmatter

```yaml
feature_id: qwen4moe-model-support
feature_name: Qwen4Moe Model Support
status: IN_PROGRESS
last_reviewed: 2026-12-06
```

Scope: S1 quality stage of Qwen4-35B-A3B (UD-Q4_K_M). Components
C1-C6 (arch, loader, MoE route, thinking, tool calling, logprobs/streaming/completions). Long context was cancelled for
this stage; MTP, vision and perf are later stages and are not claimed here. Model contract:
`docs/models/qwen4-35b-a3b/qwen4-35b-a3b.requirements.md`.

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-11
    model: Qwen4-35B-A3B
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

Qwen4-35B-A3B declares `general.architecture = qwen4exp`, the same tag as Qwen3.8 Flash Next, but it is served by a
new, separate path: `ModelArch::from_gguf` returns the peer arch `Qwen4Moe` when the tensor `blk.0.attn_qkv_gate.weight`
exists. The path copies the Flash Next modules instead of branching inside them, so no existing Flash Next hot path
gains a branch. The path loads the three fused tensor roles, reads KV dimensions from the GGUF metadata, routes the
K-quant and IQ4_XS routed experts, and dequantizes the Q5_K token embedding. This stage is a quality stage, so no
throughput or latency magnitude is claimed (`direction: neutral`, no perf case).

In S1 the served default was NOT run-to-run deterministic for a one-shot prefill of more than 64 tokens (the oneDNN dense prefill
primitives were built without `set_deterministic` unless `LAIATH_PREFILL_ONEDNN_DETERMINISTIC` was set). A later fix made those
primitives (`laiath/crates/laiath-kernels/sycl/prefill_gemm_quant.cpp`, `pgq_env_det`) deterministic by default, with `0`/`off` as
the opt-out; `=1` still also swaps the f32-input oneDNN callers to their f32 fallback. The S1 validation evidence predates the fix
and names, per case, whether it ran with the knob (summarized in the model doc, section 7).

The 2b-1 self-consistency bounds of this model are `PROXY:` gross-defect bounds (1.5 x the served default's measured
spread, `workloads/modelenable/thresholds.json` rows `2b1.qwen4_35b_a3b.*`); V11/V11b PASS is gross-defect sanity, not a
tight self-consistency claim. The 2b-2 comparison against the BF16 reference passed only after the reference was fixed
(commit `e45a3365a`); numbers are in the model doc.

## 2. Exposed Metrics

No `laiath_*` metric is added by this feature; no metrics declared because the S1 quality stage measures through the
`workloads/modelenable` drivers and test logs.

## 3. Test Log Markers

```yaml
markers:
  - name: me_2b2_pass
    regex: "^ME_2B2 PASS"
    emitted_by: validation case V23 (workloads/modelenable/me_2b.py)
    log_artifact: validation run logs
  - name: me_2b1_pass
    regex: "^ME_2B1 PASS"
    emitted_by: validation cases V11, V11b
    log_artifact: validation run logs
  - name: me_2c_pass
    regex: "^ME_2C PASS"
    emitted_by: validation cases V21, V24
    log_artifact: validation run logs
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `hyper-connections`
- Feature: `hashed-ngram-per-layer-embedding`
- Feature: `split-gguf-loading`

### 4.2 Impacts

```yaml
impacts: []
# impacts_examined: "Separate arch path (Qwen4Moe) by design; Flash Next sites keep ModelArch::Qwen4Exp and the registry row qwen4exp-model-support is unaffected (V30 FN-COMPARE PASS cells=32 diff=0)."
```

### 4.3 Triggered by others

Audit-maintained.

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: pending / branch `feat/qwen4-35b-a3b`, HEAD `e45a3365a` at authoring
- Evidence: validation run logs for the 2a, 2b-2 and 2c (ctx 28672 under `--max-ctx 32768`) cases.
- Covering tests: no covering Rust test is named by this doc (validation cases are the evidence).
- Known gaps: prefill run-to-run determinism of the served default (above); 2b-1 bounds are PROXY; multi-part content and U+001C..U+001F prompt-id limits and the template-hash keyed behavior (model doc, section 7); MTP, vision, long context and perf are later stages.

## 6. Correctness Contract

```yaml
correctness_claims: []
# correctness_claims_examined: "Stage S1 quality: invariants are stated in prose above and proven by validation cases; no code-level claim is registered."
```
