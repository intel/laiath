---
feature_id: qwen4exp-mtp
feature_name: MTP speculative decode on qwen4exp (Qwen3.8-Flash-Next IQ2_XS)
status: IN_PROGRESS
last_reviewed: 2026-12-22
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: MTP speculative decode on qwen4exp

Arch `qwen4exp` = Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (model doc `docs/models/qwen38-flash-next/qwen38-flash-next.requirements.md`).
This is the qwen4exp counterpart of `docs/features/mtp-speculative-decoding.md` (Qwen3.6 family) and `docs/features/gemma4-mtp-speculative-decoding.md`.
Paths are under `laiath/crates/`. Validation of this feature is held (section 7).

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.8-Flash-Next
    quant: IQ2_XS
    direction: raises_throughput
    magnitude: null  # numbers are per commit, see section 5; no single figure is claimed for the pull-request tree
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

The qwen4exp route drafts tokens with a separate MTP head and verifies them with the trunk in one m-row forward. The head is not inside the
IQ2_XS GGUF; it is a second file, `strata-mtp/mtp-q2_0.gguf` relative to the model dir (workload profile `workloads/ci-profiles/IQ2_XS-MTP-QWEN4EXP.json`,
argv: the AR profile plus `--mtp-gguf`). Each round draws up to K draft tokens from the head (a device draft chain per round), the trunk verifies
the K+1 rows through m-row kernels (GDN, MoE gate/up/down, dense IQ GEMV, FA once for all rows), and the accepted prefix is kept. A rejected suffix is undone from
per-row GDN checkpoints taken during the verify, not by replaying the forward. Greedy and sampled requests take the same route (a shared row sampler picks the verify targets).
The route is bypassed with a logged reason (`[q4e_mtp] route=ar reason=<code>`) for a request it cannot serve (codes of `q4m_mtp_route`: `no_head`, `concurrency` (`--max-concurrent` other than 1),
`disable_mtp` (`--no-mtp`), `needs_grammar`, logprobs, images, `eos_mask`); a request that takes it logs `[q4e_mtp] route=mtp`. Radix prefix reuse runs on this route with a prompt-end snapshot rung.

## 2. Exposed Metrics

No new `laiath_*` metric is declared: no metric is declared because the route reports through log lines only. The lines are `[q4e_mtp] route=`, `[q4e_mtp] done`,
`[q4e_mtp] radix route=` and `[q4e_mtp] pool` (emitted by `laiath-engine/src/state.rs`); the shared `laiath_metrics.features.m5_mtp_drafted` / `m5_mtp_accepted`
counters of `mtp-speculative-decoding.md` are not wired to this route here (unverified).

## 3. Test Log Markers

```yaml
markers:
  - name: q4e_mtp_route
    regex: "\\[q4e_mtp\\] route=mtp"
    emitted_by: laiath-api serve on the qwen4exp MTP route (laiath-engine/src/state.rs)
    log_artifact: server stderr of the run
  - name: q4e_mtp_done
    regex: "\\[q4e_mtp\\] done "
    emitted_by: laiath-api serve on the qwen4exp MTP route
    log_artifact: server stderr of the run
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `mtp-speculative-decoding`, `quant-iq-family`, `hyper-connections`, `split-gguf-loading`
- Feature: `dgpu-smoe-3tier-table-mode` (the expert table, the maintenance and its overlap in the draft shadow)
- Kernel: `esimd_q2_0`, `esimd_dequant_iq2`, `dequant_matvec_iq` (m-row bodies), `esimd_hc_mix` (laiath-kernels/sycl)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: dgpu-smoe-3tier-table-mode
    kind: co-activates
    reason: "on qwen4exp MTP the table maintenance overlaps the draft chain (LAIATH_Q4E_MAINT_OVERLAP) and the maintenance interval default follows it"
    coverage_added: "laiath-engine-base/src/model/expert_table.rs (maintenance balance tests)"
  - feature_id: mtp-speculative-decoding
    kind: no-impact-known
    reason: "separate route and head loader (mtp_qwen4exp.rs); the Qwen3.6 MTP code is not edited"
    coverage_added: null
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

Evidence by item, as cited in the development commit messages:

| item | evidence cited |
|--|--|
| m-row verify kernels, GDN IQ projections in one launch | ndiff 0, R2R x2; 43.8 -> 49.2 tok/s |
| per-row GDN checkpoints replace rollback replay | unit tests pass |
| GV2 gate/up + shared-expert rows | bit-equal to K2 |
| GDN fused, RT2 router, dense m-row, hc fusion | bit-equal; 87.8 / 89.8 tok/s |
| sparse-attention indexer SLM idx_select | bit-identical; 77.05 -> 80.9 tok/s |
| fused gate/up+SwiGLU LGRF prefill; 16-row Q2_0 down; fused serial-K bf16w GEMM | bit-identical / R2R bit-exact; ttft 8K 6.18 -> 5.28 s and 5.24 -> 4.92 s |
| IQ4_XS M=4 lean m-row body, ESIMD M=4 verify GEMV | bit-identical, 1.33x; review ACCEPT |
| overlapped table maintenance | unit tests pass |
| predictor top-k fallback, overlay latch | gate passes; validation cases pass |

These numbers were measured on development branch commits (ids omitted, they predate a rebase) on an Arc Pro B70 box. The overlap-default end-to-end figures were measured on a frozen binary built from a development commit, not on the pull-request tree.

## 6. Knobs

Class B = perf change that is default on, with the rollback switch named. Class C = default off (or tuning with a default), opt-in.

| knob | class | default | effect / rollback |
|--|--|--|--|
| `LAIATH_GU2` | B | 1 | 0 restores the K2 grouped IQ gate/up kernel (GV2 is bit-equal) |
| `LAIATH_QD3` | B | 1 | 0 restores the KD-12 Q2_0 MoE down kernel (QD3 is bit-equal) |
| `LAIATH_RT2` | B | 1 | 0 restores the SYCL router matvec and per-row top-k |
| `LAIATH_HC_BCDE_FUSED` | B | 1 | 0 restores the four-launch hc chain |
| `LAIATH_Q4E_GDN_FUSED` | B | on | 0 restores the per-launch F32 GDN chain |
| `LAIATH_Q4E_MAINT_OVERLAP` | B | on | 0 runs table maintenance serially; it also falls back by itself with CPU experts, `LAIATH_Q4E_SMOE=1` or table prefetch on (logged reason) |
| `LAIATH_MOE_TABLE_MAINT_EVERY` | B | 2 on qwen4exp with overlap on, else 4 | an explicit value wins; the qwen4exp ME default is unmeasured on this tree (measured only with overlap 1 on the frozen binary) |
| `LAIATH_GU2_PIPE` (GV3) | C | 0 | opt-in; engine output diverged in testing, do not enable |
| `LAIATH_GU_Q8` (GQ8) | C | 0 | opt-in; numerics differ from GV2/K2 |
| `LAIATH_Q4E_SMOE` | C | unset | SMOE substitution on decode and verify rows; quality-gated; see `dgpu-smoe-3tier-table-mode.md` |
| `LAIATH_MOE_TABLE_PREFETCH` | C | unset | next-layer prefetch; see the same doc |
| `LAIATH_MOE_TABLE_PROFILE`, `_PROFILE_SAVE` | C | unset | boot placement profile of the table |
| `LAIATH_MOE_TABLE_SPARE_HOST` | C (tuning) | 32 | spare host slots of the table (clamp 0..=2048) |

Row source: `laiath-diag/env-registry.md`.

## 7. Not validated

- The full `cargo test --workspace` run and the end-to-end validation sweeps on the pull-request tree are not done.
- The pull-request tree is not byte-identical to the measured frozen binary; the ME default is unmeasured on it.
- Earlier GPU unit-test rows are not re-run on the pull-request tree.

## 8. Tests

- `laiath-kernels/tests/gpu_qwen4exp_mrow_test.rs` (m-row kernels against references).
- `laiath-engine-base/src/model/forward/qwen4exp_quality_tests.rs` (teacher-forced quality, lossy-knob probe).
- `laiath-engine-base/src/model/mtp_qwen4exp_check.rs` (head header and loader checks).

```yaml
correctness_claims: []
# no claim is registered for this doc; the per-commit evidence is in section 5
```
