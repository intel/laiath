---
feature_id: inkling2-concurrency
feature_name: Inkling-2 Concurrency (Batched Decode, Slots, Batched Spec, Chunk Interleave, Cascade)
status: IN_PROGRESS
last_reviewed: 2026-12-18
type: feature_spec
---

# Inkling-2 concurrency

Concurrent serving for the `inkling2_loop` architecture: several greedy sessions advance together in one decode step, the KV/ring/conv resources are sized per concurrent session, speculative rounds run over several sessions at once, long prompts are prefilled in chunks beside a running decode batch, and rows that share leading global-KV blocks attend that prefix once. This doc covers correctness only; no speed numbers are claimed here.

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

The decode step of an `inkling2_loop` model used to serve one session. With `--max-concurrent N` the engine now keeps up to N sessions alive, and every step advances all eligible greedy sessions by one token. Batch invariance is the design rule: each row runs the same m=1 operations over its own scratch, block table, SWA ring line and conv slot, so a row's logits equal its solo logits bitwise whatever else is in the batch. When two or more rows share leading global-KV blocks (a radix hit), the global-attention SDP of those rows is one cascade call instead of one call per row; the cascade kernel returns the same result per row as the solo kernel. Because the work per row is unchanged, the gain is expected from fewer launches and a shared prefix read, not from changed math, and it is measured in the performance stage.

### Components

- Batched AR step (`batched_decode_n_sessions_inkling2`, `laiath-engine-base/src/model/arch/inkling2_loop/batched.rs`). The generic Qwen N-session host never bails for an inkling2 model: `batch_host_for(true)` routes to this host. Rows are greedy; sampled, grammar and logprobs-with-grammar requests decode solo with S1 behaviour. Solo reasons are `sampled`, `grammar`, `logprobs` (precedence in that order, `inkling2_solo_reason` in `laiath-engine/src/state.rs`).
- Layer-lockstep decode (`decode_step_inkling2_lockstep`, `inkling2_loop/driver.rs`). For 2 to 16 rows with `LAIATH_CASCADE_SDP` on, the rows advance application by application together, so a global application whose rows share leading KV blocks runs one cascade SDP call. With the knob off, or outside 2..=16 rows, the host runs the per-row m=1 loop.
- Slot plan (`inkling2_slot_plan`, `inkling2_loop/kv.rs`). For `mc` concurrent sessions: `kv_blocks = mc * ceil(max_ctx / 64) + cushion`, SWA ring lines `mc`, conv slots `16 + mc` (plus `mc` more when a draft is loaded); `bytes` is the sum of the pools. The engine prints the plan, compares `bytes` with the device ceiling and refuses init when it does not fit; an unreadable ceiling does not refuse. The engine guard `init_inkling2_pool` is the binding fit check.
- Admission (`free_slot_sets` in `laiath-runtime/src/scheduler.rs`, `inkling2_free_slot_sets` in `laiath-engine/src/state.rs`). Each tick the engine sets the number of free slot sets (KV blocks + ring line + conv slot) on the scheduler; `can_admit` refuses at 0 and each admission takes one, so an extra request waits in the queue instead of failing at allocation. Finished or cancelled sessions free their slot set at the next step boundary and a waiting request is admitted.
- Batched speculative decoding. A spec request becomes a thread-local job (`I2SpecJob`, `state.rs`) that owns its session, GPU cache and draft and lives beside the scheduler, not in a scheduler slot. Each driver tick `inkling2_spec_step` advances all live jobs by one round: `spec_batch_round` (`laiath-engine-base/src/spec_decode/inkling2_spec.rs`) drafts each session (the draft of a session runs after the previous one), verifies, then accepts, commits and rolls back per session. Output equals the autoregressive greedy output of the same session; see `docs/features/inkling2-mtp-spec.md` for the single-session rules.
- Chunk interleave. A prompt longer than the scheduler prefill chunk is prefilled in chunks; between chunks the decode batch runs, so running sessions keep emitting tokens. The chunk-end radix capture of a session is keyed by the session id, so two chunking sessions never share one.

## 2. Exposed Metrics

No new metrics; existing engine metrics apply. Behaviour is observed through log lines, all printed to the server log and read by the test drivers:

- `INKLING2-SLOTS mc=<n> kv_blocks=<n> swa_slots=<n> conv_slots=<n> bytes=<n> ceiling=<n|unknown> fit=<0|1>` once at engine init (`kv.rs`, printed from `laiath-engine-base/src/lib.rs`).
- `INKLING2-BATCH step n=<N>` when the row count of a batched step differs from the previous step.
- `INKLING2-BATCH join id=<rid> n=<N> slot=<s>` and `INKLING2-BATCH leave id=<rid> n=<N> slot=<s>` when a row enters or leaves the batch (`N` is the row count after the change).
- `INKLING2-BATCH solo reason=<sampled|grammar|logprobs> id=<rid>` once per request that decodes solo.
- `INKLING2-SPEC-BATCH n=<N> accepted=<a1,..,aN>` for a spec round of two or more live sessions.
- `INKLING2-CHUNK sess=<id> start=<pos> len=<n> interleaved=<0|1>` per prompt chunk of a prompt longer than the scheduler chunk; `interleaved=1` means a decode batch ran beside it.
- `INKLING2-CASCADE prefix_blocks=<k> n=<N>` when the shared prefix of a cascade call changes; printed only when at least one block is shared and N >= 2.

Environment knob (registered in `laiath/crates/laiath-diag/env-registry.md`):

- `LAIATH_CASCADE_SDP` (tuning, default on): `0`, `off`, `false` or `no` disables the cascade SDP and the layer-lockstep host for inkling2; rows then run the per-row loop. The result is the same function either way (bitwise per row), so the knob is not an approximation. It is read at each batched step, not once at startup.

## 3. Test Log Markers

```yaml
markers:
  - name: inkling2_slots
    regex: "INKLING2-SLOTS mc=\\d+ kv_blocks=\\d+ swa_slots=\\d+ conv_slots=\\d+ bytes=\\d+ ceiling=\\S+ fit=[01]"
    emitted_by: server start with --max-concurrent N on the Inkling-2 model
    log_artifact: server log of case T01
  - name: inkling2_batch_step
    regex: "INKLING2-BATCH (step n=\\d+|join id=\\S+ n=\\d+ slot=\\d+|leave id=\\S+ n=\\d+ slot=\\d+|solo reason=\\w+ id=\\S+)"
    emitted_by: concurrent greedy requests (T01, T02), mixed sampled and greedy (T03), join/leave (T09)
    log_artifact: server log of cases T01, T02, T03, T09
  - name: inkling2_spec_batch
    regex: "INKLING2-SPEC-BATCH n=[2-9]\\d* accepted="
    emitted_by: concurrent greedy requests with the draft loaded
    log_artifact: server log of case T05
  - name: inkling2_cascade
    regex: "INKLING2-CASCADE prefix_blocks=[1-9]\\d* n=[2-9]\\d*"
    emitted_by: co-batched sessions sharing a radix prefix with LAIATH_CASCADE_SDP on
    log_artifact: server log of case T07
  - name: inkling2_chunk
    regex: "INKLING2-CHUNK sess=\\S+ start=\\d+ len=\\d+ interleaved=1"
    emitted_by: two long prompts chunked while other sessions decode
    log_artifact: server log of case T08
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `inkling2-loop-model-support`
- Feature: `inkling2-mtp-spec`
- Feature: `cascade-attention`
- Feature: `continuous-batching`
- Feature: `chunked-prefill`
- Kernel: `laiath_sdp_cascade_relbias_sink_paged_hd128` (`laiath-kernels/sycl/sdp_cascade_shared_lgrf.cpp`, hd128 GQA-3 rel-bias and sink shape)

### 4.2 Impacts

```yaml
impacts:
  - feature_id: inkling2-mtp-spec
    kind: reshapes
    reason: spec rounds for several sessions run as thread-local jobs advanced by one batched round per driver tick, instead of one synchronous request
    coverage_added: "case T05 (batched spec output equals the AR solo twin)"
  - feature_id: cascade-attention
    kind: co-activates
    reason: the inkling2 hd128 GQA-3 shape uses the shared-prefix cascade kernel on global applications of co-batched decode rows
    coverage_added: "case T07 (cascade output equals the solo run with LAIATH_CASCADE_SDP=0)"
  - feature_id: continuous-batching
    kind: reshapes
    reason: admission of inkling2 requests is bounded by free slot sets, not only by the scheduler batch size
    coverage_added: "case T09 (join/leave against mc 4)"
  - feature_id: chunked-prefill
    kind: co-activates
    reason: inkling2 prompt chunks interleave with the decode batch and chunk-end captures are keyed by session
    coverage_added: "case T08 (chunk interleave)"
  - feature_id: radix-attention
    kind: co-activates
    reason: sessions share leading global-KV blocks through radix hits; the cascade call reads that prefix once
    coverage_added: "case T06 (radix under concurrency)"
```

### 4.3 Triggered by others

_(none recorded)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Evidence: the concurrency checks cover slot planning and co-batch canary, concurrent rows equal to solo, mixed batches, batched speculation, radix under concurrency, cascade, chunk interleave and join/leave.
- Covering tests: `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/batched.rs::tests::shared_prefix_blocks_detected`, `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/batched.rs::tests::inkling2_routes_to_batched_host`, `laiath/crates/laiath-engine/src/state/batched_tests.rs::inkling2_eligibility_solo_reasons`, `laiath/crates/laiath-engine/src/state/chunk_tests.rs::inkling2_release_frees_slot_set`.
- Known gaps: sampled, grammar and logprobs requests decode solo; spec jobs draft sessions one after another (no batched draft); no measured speedup is recorded in this doc.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: batch-row-equals-solo
    type: design_invariant
    claim: "Each co-batched greedy row produces the same logits and token as the same request decoded alone, whatever else is in the batch."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/batched.rs
      - laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/driver.rs
    expected_tests:
      - workloads/modelenable/me_concurrent_eq.py
    negative_tests: []
    negative_tests_examined: "equality against the solo run (case T02, and T07 with the cascade off) is the counterexample check; no separate negative test."
    counterexample_paths:
      - "A row reads another row's scratch, block table, ring line or conv slot, so its output changes with the batch composition."
    failure_mode: "Concurrent replies differ from the sequential replies of the same prompts."
    metrics_or_markers:
      - "INKLING2-BATCH step n="
    owner_lens: features
```

Code: `laiath/crates/laiath-engine-base/src/model/arch/inkling2_loop/` (`batched.rs`, `driver.rs`, `kv.rs`), `laiath/crates/laiath-engine-base/src/spec_decode/inkling2_spec.rs`, `laiath/crates/laiath-engine/src/state.rs`, `laiath/crates/laiath-runtime/src/scheduler.rs`.
