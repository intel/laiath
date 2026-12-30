---
feature_id: speculative-request-kind-routing
feature_name: Speculative Decoding Request-Kind Routing to AR
status: IN_PROGRESS
last_reviewed: 2026-12-25
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
type: feature_spec
---

# Feature: request kinds served by each speculative path

The MTP, DFlash2, DSpark and DSpine paths, single-session and scheduler arms alike, serve sampled requests, logprobs
requests and stop strings. Where a speculative path cannot serve a request (a kind it refuses, or no free slot for a
scheduler arm), the request is decoded by the plain autoregressive (AR) path, which applies the request's own sampling
and returns its logprobs, and the engine prints one `SPEC-ROUTE` line that names the path and the reason. A request that
a speculative path served prints one `SPEC-DONE` line at its finish. Issue 375.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.8-27B
    quant: Q4_K_M
    direction: unknown
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

On a server started with a draft or an MTP head, sampled and logprobs requests keep the speculative path, with one
session or several sharing a verify forward; the exceptions are listed in section 1.2. A greedy request without logprobs
runs the same accept code as before, plus one cancel-flag read per round; DFlash2 also sends its tokens once per round.
The throughput effect has not been measured.

### 1.1 Greedy and sampled

Two tests exist, one for routing and one inside a serving path:

- **Routing** (`request_kind_ar_reason`, used where a path does not serve the kind): a request is greedy when
  `temperature <= 0` or `top_k == 1`. Any other value, including a NaN temperature, is the `sampling` kind. An omitted
  API temperature reaches the engine as 0 and is greedy.
- **Inside a single-session path**: a request is sampled when `temperature > 0` (`Sampling::from_request` gives the
  top-p sampler). A request with `top_k == 1` and `temperature > 0` therefore takes the sampled branch and draws the
  argmax of the penalised row, consuming one random step, as AR does.

### 1.2 Served kinds per path

`spec_solo_kind_reason` (`laiath-engine-base/src/spec_decode/request_kind.rs`) gives the reason a path still refuses a
request; the request-open code (`handle_open` in `laiath-engine/src/state.rs`) uses it in each path's admission
condition. The single-session arm and the scheduler arm of a path take the same kinds. `SPEC-DONE path=` carries the
same path names.

| `SPEC-DONE path=` | Arms | Served kinds | Not served (decoded by AR or another route) |
|---|---|---|---|
| `qwen_mtp` | Qwen MTP head: blocking single-session bypass and scheduler rounds | `sampling`, `logprobs`, stop strings | no free MTP slot: AR (at MTP pool size 1 with `--priority-scheduling` and a scheduler MTP route the bypass is skipped and the scheduler arm takes every kind) |
| `gemma4_mtp` | Gemma 4 MTP: standalone driver when no slot pool exists (`--max-concurrent 1`), scheduler rounds when one does | `sampling`, `logprobs`, stop strings | no free MTP slot: AR |
| `dflash2` | DFlash2 solo loop and scheduler arm (batched verify on `Qwen4Moe`), `Qwen35` and `Qwen4Moe` targets | `sampling`, `logprobs`, stop strings | a `Qwen4Moe` target with an EOS mask: `eos_mask`; on an integrated GPU (`q4m_igpu_batch_kernels`) a `Qwen4Moe` target routes `sampling` and `logprobs` requests to AR (`dflash2_served_kind` in `laiath-engine/src/state.rs`) |
| `dspark` | DSpark (single session only) | `sampling`, `logprobs`, stop strings | grammar, `engine.disable_mtp` and image requests |
| `dspine` | DSpine, at every `--max-concurrent` | `sampling`, `logprobs`, stop strings | grammar, `engine.disable_mtp`, video, and no free slot |

The DFlash2 solo loop is forced to the scheduler by `LAIATH_DFLASH2_FORCE_SCHEDULER=1`, by DropKV, and on targets other
than `Qwen4Moe` also by `--dflash2-radix` and priority scheduling.

The `SPEC-ROUTE` line is

```text
SPEC-ROUTE req=<id> path=<qwen_mtp|gemma4_mtp|dflash2> route=ar reason=<reason>
```

| `path=` | Printed when | Reasons |
|---|---|---|
| `qwen_mtp` | neither the single-session bypass nor the scheduler arm took the request | `sampling`, `logprobs` |
| `gemma4_mtp` | neither the standalone driver nor the scheduler arm took the request | `sampling`, `logprobs` |
| `dflash2` | the path declines the kind (a `Qwen4Moe` target with an EOS mask, or on an integrated GPU) | `sampling`, `logprobs`, `eos_mask` |

`sampling` is given before `logprobs`. `req=` is the lineage request id when the request carries one, else the engine
request id. The line is printed when the path is loaded, does not serve the request's kind, and the request is not
already excluded from it: a grammar request or one with `engine.disable_mtp` runs on AR with no line, as does video input
on `qwen_mtp` and `dflash2`, and the OSCAR KV format without its MTP opt-in on the MTP paths. A request gets at most one
line, and a request that takes a speculative path gets none. DSpark prints no `SPEC-ROUTE` line: it has no kind that it
refuses.

The DFlash2 context-length admission limit applies to every request DFlash2 serves, sampled and logprobs requests
included. A request sent to AR for its kind is not subject to it. A request that stays off DFlash2 for another reason,
such as video input, is still subject to it; grammar and `engine.disable_mtp` requests are exempt.

Other route lines keep their own names:

- DSpine prints `DSPINE_ROUTE req=<id> route=<spec|ar> reason=<r>`. The AR reasons are `video_unverified`, `grammar`,
  `disable_mtp` and `slot_busy`. A spec-routed request prints `reason=greedy` or
  `reason=sampled`.
- A `Qwen4Moe` DFlash2 target on the scheduler path (`--max-concurrent` above 1 or a forced scheduler) prints
  `DF2-ROUTE`; its reason comes from `df2_route_reason`, whose kind terms are those of `spec_solo_kind_reason` (on an
  integrated GPU, the greedy-only rule `q4m_dflash2_bypass_reason`).
- A `Qwen4Moe` MTP head prints `[q4m_mtp] route=...`.

### 1.3 The `SPEC-DONE` line

Each request that a speculative path served prints one line when it finishes:

```text
SPEC-DONE req=<id> path=<qwen_mtp|gemma4_mtp|dflash2|dspark|dspine> finish=<stop|length|cancelled> tokens=<n> drafted=<d> accepted=<a>
```

`req=` is chosen as for `SPEC-ROUTE`. `tokens` counts the generated tokens kept, and `drafted` / `accepted` are the
values the response reports as `m5_mtp_drafted` / `m5_mtp_accepted`. A request ended by a stop string shows
`finish=cancelled`, because the API layer cancels it (section 1.5).

A request served by a scheduler arm (`qwen_mtp`, `gemma4_mtp` or `dflash2`) appends ` batch=<b>`
(`spec_done_line_batch`): the largest number of sessions of any verify call that included the request, 1 if it never
shared one. A scheduler request that no longer holds its speculative state when it finishes (parked, or continued on AR)
prints no `SPEC-DONE` line.

### 1.4 How a served path handles sampling and logprobs

- **Accept rule.** A sampled request draws from the target's verify logits with AR's own sampler
  (`sample_row` in `laiath-sampling`; `sampled_accept` runs it row by row). Row `i` predicts the token after the first
  `i` drafts. A draw equal to draft `i` is accepted; the first draw that differs is the bonus token and ends the round.
  The stop cut, length clamp and KV/GDN commit are those of the greedy path. The rows get the request's penalties and the
  AR-order stop mask. Each emitted token takes one random step, as on AR, so a seeded request follows the
  AR draw sequence; the text can still differ from AR where the verify logits differ at a near-tie. The first token is
  drawn the same way from the prefill row.
- **Device rows.** `spec_decode/verify_rows.rs` copies the verify rows to the host (`verify_rows_to_host`). A verify route
  that writes no logits rows (the rotated sequential verify, for example) makes the request finish with an error rather
  than read stale rows.
- **Logprobs.** A sampled request takes them from the draw (`row_logprobs`, the block AR uses). A greedy request takes
  them from the kept rows: on device through `greedy_rows_logprobs` (Qwen MTP, DSpark, DFlash2 `Qwen35`), from host rows on
  Gemma 4 and `Qwen4Moe` DFlash2, and from DSpine's own logprob block. A skipped end-of-sequence token carries no entry,
  as on AR.

Added work per round, estimated and not measured:

| Request kind | Added work per round | Estimate |
|---|---|---|
| greedy, no logprobs | one cancel-flag read; DFlash2 per-round emission (the detokenize work it did after the loop) | about 0 |
| greedy with logprobs | one device logprobs launch over the verify rows and three small device-to-host copies | 0.05 to 0.3 ms per round |
| sampled | one device-to-host copy of the verify rows (about 1 MB per row on Qwen) and one host draw per emitted token, AR's per-token cost | about 0.05 ms per row, plus the draw |
| `Qwen4Moe` sampled or logprobs | the per-row LM head instead of the one-pass head, and full-row copies | one extra output-weight read per extra row |

### 1.5 Stop strings

Stop strings are matched by the API layer (`apply_stop_sequences` in `laiath-api/src/engine.rs`), which cancels the
request. Every speculative loop, single-session and scheduler, reads the cancel flag once per round, so the session is
released within a few rounds of the match.

### 1.6 Limits

- A `Qwen4Moe` DFlash2 target refuses a request with an EOS mask and, on an integrated GPU, sampled and logprobs
  requests; those run on AR.
- A session's output in a shared verify call can differ from its run alone where the batched verify kernel and the
  single-session one differ at a near tie.
- On a DFlash2 or DSpark server started without radix, a request routed to AR runs on a private per-request paged cache
  with radix off, so routed multi-turn chats get no prefix cache there.
- Flash-Next (`Qwen4Exp`) has no speculative path; it is reported as not supported.

### 1.7 Scheduler arms

The scheduler arms, where several sessions share one verify forward, serve the three request kinds on each path:
`qwen_mtp` (`--max-concurrent` above 1, or pool size 1 with `--priority-scheduling`; its kind rule is
`qwen_mtp_sched_kind_ok`), `gemma4_mtp` (slot pool) and
`dflash2` (`Qwen35` scheduler path and batched `Qwen4Moe`).

- Each request keeps its own sampling state on its scheduler slot: parameters, one seeded random stream (also used if
  the request continues on AR), generated history, logprobs count and stop mask.
- A sampled session draws from its own rows of the shared verify call (`sampled_round` in
  `spec_decode/verify_rows.rs`); a greedy session with logprobs reads its kept rows (`greedy_round_logprobs`).
- The first token is taken from the prefill row in the same way as on the single-session arms.
- A served request prints `SPEC-DONE ... batch=<b>` (section 1.3).

## 2. Exposed Metrics

No metrics declared because the routing adds no counter. A request served by a speculative path reports
`laiath_metrics.features.m5_mtp_drafted` / `m5_cycles` in its response; the route decision is the `SPEC-ROUTE` line and
the served result the `SPEC-DONE` line.

## 3. Test Log Markers

```yaml
markers:
  - name: spec_route_ar
    regex: "SPEC-ROUTE req=\\S+ path=(qwen_mtp|gemma4_mtp|dflash2) route=ar reason=(sampling|logprobs|eos_mask)"
    emitted_by: a sampled or logprobs request that no arm of a loaded MTP or DFlash2 path takes
    log_artifact: server stderr log
  - name: spec_done
    regex: "SPEC-DONE req=\\S+ path=(qwen_mtp|gemma4_mtp|dflash2|dspark|dspine) finish=(stop|length|cancelled) tokens=\\d+ drafted=\\d+ accepted=\\d+( batch=\\d+)?"
    emitted_by: a request served by a speculative path, at its finish
    log_artifact: server stderr log
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `mtp-speculative-decoding`
- Feature: `gemma4-mtp-speculative-decoding`
- Feature: `dflash-speculative-decoding`
- Feature: `dspark-speculative-decoding`

### 4.2 Impacts

```yaml
impacts:
  - feature_id: mtp-speculative-decoding
    kind: reshapes
    reason: "the single-session bypass and the scheduler rounds serve sampled and logprobs requests"
  - feature_id: gemma4-mtp-speculative-decoding
    kind: reshapes
    reason: "the standalone driver and the scheduler rounds serve sampled and logprobs requests"
  - feature_id: dflash-speculative-decoding
    kind: reshapes
    reason: "the solo loop, the scheduler path and DSpine serve sampled and logprobs requests"
  - feature_id: dspark-speculative-decoding
    kind: reshapes
    reason: "DSpark serves sampled and logprobs requests and checks cancel each round"
```

### 4.3 Triggered by others (audit-maintained)

_(audit-maintained; will be populated by feature_impact_graph collector)_

## 5. Status and Evidence

- Status: IN_PROGRESS
- Merge PR / commit: not merged yet (issue 375)
- Covering tests (no GPU): `laiath/crates/laiath-engine-base/src/spec_decode/request_kind.rs::request_kind_table`,
  `...::spec_route_line_reason_table`, `...::dflash2_kind_reason_table`, `...::spec_solo_kind_reason_table`,
  `...::spec_done_line_format`; `laiath/crates/laiath-engine-base/src/spec_decode/verify_rows.rs::rows_written_guard_table`,
  `...::greedy_row_src_table`; `laiath/crates/laiath-sampling/src/lib.rs::sampled_accept_equals_ar_stream`,
  `...::sampled_accept_first_token_equals_ar_draw`, `...::sample_row_is_ar_top_p_arm`, `...::row_logprobs_is_ar_block`;
  `laiath/crates/laiath-engine-base/src/model/config.rs::dspark_kind_reason_table`;
  `laiath/crates/laiath-engine/src/state.rs::dflash2_line_other_ok_table`.
- Known gaps: the call sites in `handle_open` and the path loops need a SYCL build and are exercised only by served
  requests; the items in section 1.6.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: unserved-kind-never-decoded-greedy
    type: design_invariant
    claim: "A sampled or logprobs request must not be decoded by a speculative path that cannot serve it."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/spec_decode/request_kind.rs
      - laiath/crates/laiath-engine/src/state.rs
    expected_tests:
      - laiath/crates/laiath-engine-base/src/spec_decode/request_kind.rs::request_kind_table
      - laiath/crates/laiath-engine-base/src/spec_decode/request_kind.rs::spec_solo_kind_reason_table
    negative_tests: []
    negative_tests_examined: "The call sites need a SYCL build and a model; served sampled and logprobs requests check them."
    counterexample_paths:
      - "A speculative admission condition omits the request-kind term, so a sampled request is verified by argmax."
    failure_mode: "The client gets greedy output for a sampled request, or no logprobs for a logprobs request."
    metrics_or_markers:
      - SPEC-ROUTE
      - SPEC-DONE
    owner_lens: features
  - id: sampled-spec-uses-the-ar-sampler
    type: design_invariant
    claim: "A sampled request served by a speculative path draws every token with AR's sampler, one random step per emitted token."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-sampling/src/lib.rs
      - laiath/crates/laiath-engine-base/src/spec_decode/verify_rows.rs
    expected_tests:
      - laiath/crates/laiath-sampling/src/lib.rs::sampled_accept_equals_ar_stream
      - laiath/crates/laiath-sampling/src/lib.rs::sampled_accept_first_token_equals_ar_draw
    negative_tests:
      - laiath/crates/laiath-engine-base/src/spec_decode/verify_rows.rs::rows_written_guard_table
    counterexample_paths:
      - "A verify route writes no logits rows and the path draws from the rows of an earlier round."
    failure_mode: "A sampled request returns tokens that AR could not have drawn."
    metrics_or_markers:
      - SPEC-DONE
    owner_lens: features
```
