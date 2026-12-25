---
feature_id: qwen4moe-batched-decode
feature_name: Qwen4Moe Batched Decode
status: IN_PROGRESS
last_reviewed: 2026-12-10
type: feature_spec
---

# Feature: Qwen4Moe Batched Decode (path batch, parts cb_ar and cb_spec)

Concurrent decode of N sessions (N = 1..4, max concurrent 4) for Qwen4-35B-A3B (`ModelArch::Qwen4Moe`): batched
autoregressive decode (cb_ar, N sessions x 1 token) and batched MTP verify (cb_spec, N sessions x M tokens in one
fused forward). This is the quality stage; no throughput or
latency number is claimed here. Paths are under `laiath/crates/`.
See also: `docs/features/continuous-batching.md`, `docs/features/qwen4moe-model-support.md`.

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

Before this feature the scheduler routed every non-Gemma4 batch to the Qwen3.6 host, which lacks the qwen4moe hyper-connection
mix, per-layer embedding (PLE) and indexer paths, so Qwen4Moe sessions could only decode solo. The qwen4moe batched host
(`laiath-engine-base/src/model/forward/qwen4moe_batched.rs`) runs the whole layer body over N x M rows: the row kernels
(MoE row groups, GDN in-projection, LM head, hc mix rows, indexer rows) accept up to 20 rows, with grids split into row groups
so the launch count per layer stays constant in N and M. Each row is bit-equal to the m=1 solo kernel, so a session's output
does not depend on its co-batched neighbours.

For MTP (cb_spec) the draft runs one pass for N sessions, then ONE fused N x M verify covers every layer type for every
session. Gated-delta-net layers keep a per-token state snapshot table so that after a partial accept each session rolls back
to the state after its own last accepted token; PLE also keeps per-token snapshots. Ragged lengths and mixed accept counts are
supported, rows that want logprobs stay co-batched with per-row top-k (and stay off MTP), and the stop decision is checked
at every accepted draft position. Sampled and grammar sessions keep decoding solo. The prefill path is unchanged; the
prefill tap; the row cap of 20 with row-group grids is a design choice.

## 2. Exposed Metrics

No `laiath_*` metrics declared because this stage adds none; the batched path reuses the existing scheduler metrics.
Structured log events: `[q4m_cb] admit`, `[q4m_cb] mixed verify_n=.. decode_n=..`, `[q4m_cb] done`, `[q4m_cb] settle`, `[q4m_cb] release`, `[q4m_cb] draft_err`, `[q4m_cb] verify_err` (`laiath-engine/src/state.rs`);
`[q4m_cb] caps`, `[q4m_cb] decode`, `[q4m_cb] verify`, `[q4m_cb] tally` (`laiath-engine-base/src/model/forward/qwen4moe_batched.rs`); `[q4m_cb] draft`, `[q4m_cb] tally` (`laiath-engine-base/src/model/forward/qwen4moe_mtp.rs`).
Test tunables (read once): `LAIATH_Q4M_CB_ROW_CAP`, `LAIATH_Q4M_CB_TALLY` (per-call-site launch tally for the constant-launch check).

## 3. Test Log Markers

```yaml
markers:
  - name: q4m_cb_done
    regex: "\\[q4m_cb\\] done req="
    emitted_by: laiath-api serving a Qwen4Moe request on the scheduler MTP path
    log_artifact: validation run logs
  - name: q4m_cb_admit
    regex: "\\[q4m_cb\\] admit req="
    emitted_by: laiath-api scheduler admission of a Qwen4Moe request
    log_artifact: validation run logs
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `qwen4moe-model-support`
- Feature: `continuous-batching`
- Feature: `mtp-speculative-decoding`
- Kernel: qwen4moe row kernels (`laiath-kernels/sycl`, KD-MOE, KD-GDNIN, KD-IA-M, KD-2)

### 4.2 Impacts (bidirectional contract)

```yaml
impacts:
  - feature_id: continuous-batching
    kind: reshapes
    reason: "Qwen4Moe batches no longer route to the Qwen3.6 host; a qwen4moe batched-N host and fused N x M verify serve them"
    coverage_added: "laiath/crates/laiath-core/tests/q4m_cb_batch_n_equiv_test.rs"
  - feature_id: mtp-speculative-decoding
    kind: co-activates
    reason: "single-session qwen4moe MTP now also runs across N sessions with per-session rollback"
    coverage_added: "laiath/crates/laiath-core/tests/q4m_cb_batch_n_m_verify_equiv_test.rs"
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS (quality stage; stage exit pending)
- Merge PR / commit: not merged; commits `87d770717`, `beab2df3e`, `700f48eea`, `cec809896` on `feat/qwen4-35b-a3b-concurrency`
- Covering tests: `laiath/crates/laiath-core/tests/q4m_cb_batch_n_equiv_test.rs`,
  `laiath/crates/laiath-core/tests/q4m_cb_batch_n_m_verify_equiv_test.rs`
- Known gaps:
  - Perf numbers are left to s1-perf.
  - Every GPU result of this stage (served cases and the cargo GPU tests) ran with `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`, because the oneDNN prefill GEMM was not run-to-run deterministic above 64 tokens; the knob makes the oneDNN prefill GEMM deterministic.
  - Default-config gaps: (a) no case covers the default prefill on prompts above 63 tokens (the only default-config coverage is the cb_ar cargo tests on prompts of at most 60 tokens); (b) cb_spec (batched verify and draft) has no default-config check; (c) no served case runs with the knob unset.
  - Follow-up: the dense pgq primitives are now deterministic by default, so the knob is removed from the case commands and the box exec string, and the qwen4moe GPU cases re-run at the default.
  - Validation coverage that is not proven at HEAD:

    | dropped case | residual risk |
    |---|---|
    | V12 | admission and solo routing of sampling and grammar rows at max concurrent 4 unproven served |
    | V13 | the mixed MTP plus logprobs step is unproven served; logprobs rows covered only by the cargo test `test_q4m_batch_n_logprobs_rows` |
    | V15 | served cb_ar proven only by the prep case P03 (PASS before the phase-2 commits); at HEAD only the cargo cb_ar tests cover it |
    | V16 | other-arch (Qwen3.8, Gemma4) batch arms not re-run; the new qwen4moe arm is an added branch, other arms unchanged |
    | V21 | served cb_spec above a forced FA row cap unproven; the cargo test `test_q4m_verify_above_fa_cap` covers it |
    | V22 | tool-call terminator under batched MTP untested (tool_call not applicable, user-directed) |
    | V25 | linux-e2e-wl07 shape (4 x 8K, 1024 out, MTP) not run |
    | V26 | WL-11 scaled long ragged rows (48K/24K/8K) not run; long rows only to 6000 tokens |
    | V27 | gpu-smoke / api-test row `test_gemma4_thinking_capability_gate` not run at HEAD (base PASS only) |
    | V29 | unscheduled row `test_omitted_thinking_defers_to_template_default` not run at HEAD (base PASS only) |
    | V30 | unscheduled row `test_perf_sweep_qwen38[32k]` not run at HEAD (base PASS only) |
    | V31 | linux-e2e-wl13 (Qwen3.6 + vision) not run; no Qwen3.6 path touched |
    | V32 | run-to-run R2R of the served N=4 MTP / AR rounds untested (the long-row case compares to lone refs, not run to run) |
    | V35 | spec_solo proven by the prep case P01 only, not at the exit commit |

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: batched-row-equals-solo
    type: state_invariant
    claim: "Every row of an N-session batched AR step equals the same session decoded solo; no cross-session bleed."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_batched.rs
      - laiath/crates/laiath-engine/src/state.rs
    expected_tests:
      - laiath/crates/laiath-core/tests/q4m_cb_batch_n_equiv_test.rs
    negative_tests_examined: "ragged and mixed-accept cases inside the same test files act as the counterexample coverage"
    negative_tests: []
    counterexample_paths:
      - "A row-group boundary at row 20 mixes rows of two sessions."
    failure_mode: "Silent output divergence of a session when another joins or leaves."
    metrics_or_markers: []
    owner_lens: features
  - id: fused-verify-equals-per-session
    type: design_invariant
    claim: "The fused N x M verify equals per-session verify_seq for every (session, position), with per-session rollback after partial accept."
    correctness_axis: state_transition
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_batched.rs
      - laiath/crates/laiath-engine-base/src/model/forward/qwen4moe_verify.rs
    expected_tests:
      - laiath/crates/laiath-core/tests/q4m_cb_batch_n_m_verify_equiv_test.rs
    negative_tests_examined: "the same test covers N in {1,2,4} x M in {2,3}, ragged and mixed accept"
    negative_tests: []
    counterexample_paths:
      - "A GDN or PLE snapshot selects the wrong token index after a partial accept."
    failure_mode: "Drafted tokens corrupt the next round; output diverges from solo AR."
    metrics_or_markers: []
    owner_lens: features
```
