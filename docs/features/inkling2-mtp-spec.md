---
feature_id: inkling2-mtp-spec
feature_name: Inkling-2 Draft-Model Speculative Decoding
status: IN_PROGRESS
last_reviewed: 2026-12-17
type: feature_spec
---

# Inkling-2 draft-model speculative decoding

Speculative decoding for the `inkling2_loop` architecture with a block-draft model (arch `dflash`, kind `DSparkInkling`). A draft of 7 tokens is proposed from four target taps, the target verifies the K+1 rows in one chunk forward, the greedy accepted prefix is committed, and conv state and SWA ring are rolled back and recomputed for the accepted tokens. This stage covers correctness (quality stage); measured speed belongs to the performance stage.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-01
    model: Inkling-2-Mini
    quant: Q4_K_M
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

Each decode round drafts several tokens with a small block-draft network fed by the target's hidden states at layers 5, 23, 41 and 48. The target then scores the drafted rows in a single multi-row forward, so accepted tokens cost one verify pass instead of one pass each. Acceptance is greedy: the output equals what autoregressive greedy decoding would produce, because verify uses the full vocabulary and a rejected position falls back to the target's own argmax. After a partial accept the conv state and SWA ring are restored from a snapshot and the accepted tokens are re-forwarded, so the model state equals the autoregressive state. No measured numbers are claimed here; they are recorded in the performance stage.

### Served behaviour

- The spec path serves greedy requests only: `dspark_route_eligible` must return true and the request must set no repetition, presence or frequency penalty, no logit_bias and no min_tokens. Logprobs, temperature above 0, grammar, images and `--no-mtp` run autoregressive, and an eligible request that fails the extra check logs `INKLING2-SPEC route=ar reason=<r>`. With no draft loaded no `INKLING2-SPEC` line is printed.
- The draft file must be BF16. A Q8_0 draft is refused at load with one `INKLING2-SPEC draft=refused` line; the server then serves autoregressive.
- Stop ids are checked at every accepted draft position: a stop id inside an accepted run ends the sequence there and nothing after it is emitted, and a stop id on the bonus token after a rejection also ends it.
- Streaming emits the committed prefix of each round as one chunk; the assembled stream equals the non-stream reply.
- Rollback rule: before verify the engine snapshots the conv state and the SWA ring write heads and truncates global KV for free; after accepting `a` tokens it restores them and recomputes the `a` accepted tokens, so the state equals the autoregressive state at `pos0 + a`.

## 2. Exposed Metrics

No new metrics; existing engine metrics apply.

Log lines, read by the test drivers:

- `INKLING2-SPEC round=<k> drafted=<d> accepted=<a>` per spec round.
- `INKLING2-SPEC-STOP pos=<i> run_len=<n> after_reject=<0|1> id=<t>` per stop.
- `INKLING2-SPEC route=ar reason=<r>` per fallback to autoregressive.
- `INKLING2-SPEC fuse=<as-is|softmax>` once at draft load.
- `INKLING2-SPEC draft=refused` when the draft file is refused.
- `INKLING2-CONV-POOL layers=.. slot_bytes=.. slots=.. bytes=.. snapshot=<0|1>` at model load; `snapshot=1` only when a draft is loaded.

Environment: `LAIATH_INKLING2_TAP_DUMP=<dir>` (debug class, off by default, registered in `laiath/crates/laiath-diag/env-registry.md`) runs one diagnostic draft call after the prefill and writes the taps, fuse alpha, draft hidden states and draft argmax as `.npy` files for the oracle case P01. It does not change any served output.

## 3. Test Log Markers

```yaml
markers:
  - name: inkling2_spec_round
    regex: "INKLING2-SPEC round=\\d+ drafted=\\d+ accepted=\\d+"
    emitted_by: spec-on greedy request on the Inkling-2 server with the BF16 draft
    log_artifact: server log of cases T11, T12, T13, T15
  - name: inkling2_spec_stop
    regex: "INKLING2-SPEC-STOP pos=\\d+ run_len=\\d+ after_reject=[01] id=\\d+"
    emitted_by: stop id reached on a spec round
    log_artifact: server log of case T12
  - name: inkling2_spec_route_ar
    regex: "INKLING2-SPEC route=ar reason="
    emitted_by: logprobs, temperature, penalty or logit_bias request with the draft loaded
    log_artifact: server log of case T14
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `inkling2-loop-model-support`
- The spec arm restores a radix prefix hit before spec rounds (case T15).
- Kernel: `laiath_esimd_gqa_nc_native_hd128` (draft attention, no new kernel)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: inkling2-loop-model-support
    kind: co-activates
    reason: the spec arm reuses the loop prefill chunk forward for verify and rollback recompute
    coverage_added: "case T11 (spec output equals AR greedy)"
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Evidence: checks cover draft-forward oracle parity, spec-on output equal to AR greedy, stop ids in an accepted run and after rejection, streaming with spec on, route fallback and Q8_0 refusal, and spec after a radix hit.
- Known gaps: sampled and logprob requests are not accelerated; no measured speedup is recorded in this doc.

## 6. Correctness Contract

```yaml
correctness_claims: []
```

Code: `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/` and `laiath/crates/laiath-engine-base/src/model/drafts/dspark_inkling.rs`.
