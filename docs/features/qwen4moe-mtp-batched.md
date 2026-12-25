---
type: feature
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
---

# Qwen4Moe Batched MTP (batch draft + batch verify M x N) on the PTL iGPU

## Frontmatter

```yaml
feature_id: qwen4moe-mtp-batched
feature_name: Qwen4Moe Batched MTP Draft and Verify (M sessions x N rows)
status: IN_PROGRESS
last_reviewed: 2026-12-10
```

Scope: S1 quality. Components: C1 batched MTP draft, C2 batched verify
`batch_verify_m_n` (M sessions x N rows in one launch per kernel), C3 scheduler integration at `--max-concurrent` > 1,
C4 PLE (n-gram) table kept on SSD during batch processing, C5 memory of M MTP sessions inside the 32 GiB budget. Builds on `qwen4moe-model-support`, `qwen4moe-igpu-ssd-ple`
and the single-session Qwen4Moe MTP K=2 path. Modeled on the Qwen3.6 path (`mtp-speculative-decoding`,
`continuous-batching`), which is design input only: the Qwen3.6 GDN host is never called for Qwen4Moe.

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-11
    model: Qwen4-35B-A3B
    quant: Q4_K_M
    direction: raises_throughput
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

At `--max-concurrent` 1 a Qwen4Moe request runs the merged single-session MTP K=2 loop; at `--max-concurrent` > 1 every request
used to be routed to AR (`reason=concurrency`). This feature adds a round driver for the concurrent case: per scheduler tick,
K batched draft steps over all MTP sessions, one batched verify over all rows of all sessions, then a per-session accept and one
batched commit. Every kernel of the draft and of the verify takes the rows of all M sessions in ONE launch (R = sum of the
per-session row counts, up to 80): the dense and expert weights are read once per round for all sessions, and the MoE reads the
union of the experts of all rows once. There is no loop over sessions or over rows around any kernel launch, and no serial
fallback exists in code. Kernels that hold session state (GDN core, FA glue, indexer attention, PLE mix) get `_sess` entries that
take per-session pointer arrays and a row descriptor, so every output row and every state written for a session equals what the
single-session entry computes on that session's rows alone. The verify decides every emitted token, so the greedy text of each
session is byte-identical to an AR run of that prompt alone. No throughput number is claimed here: measured numbers belong to the
later performance stage.

### 1.3 Design

- **Round** (`laiath-engine/src/state/driver/q4m_batch_round.rs`): K_eff,s = min(K, room_s - 1, budget_s - 1) per session; draft
  step 1 over the catch-up rows (<= K+1 per session), steps 2..K one row per session still drafting; verify rows
  [pending, drafts..] per MTP session and [pending] per greedy AR session; accept per session
  (`accept_round`, `mtp_qwen4moe_policy.rs`); one commit (`commit_many`, lazy GDN bookkeeping per session on the host, all conv/PLE
  slot restores of rejecting sessions in ONE `laiath_qwen4moe_multi_copy_tab_f32` launch).
- **Row descriptor** (`Q4mBatchRows`, `forward/qwen4moe_batch.rs`): `sess_row0` prefix sums, `row_sess`, `row_pos`; sessions in
  admission order, rows of a session contiguous. Per-round pointer bundle (`qwen4moe_batch_state.rs`): per GDN layer and session
  the state / log pointers, per row the conv in/out pointers, per FA layer and session the block table.
- **Kernels**: row-only kernels (GDN in-proj, Q8 mrow, MoE rows, hc mixes, lm_head rows, Q5_K draft projections) have their row
  cap raised to 80 with m <= 5 results unchanged; session-state kernels are new `_sess` entries (shared row body, merged solo entries
  untouched). New batched head entry `draft_head_subset_q4r_q8_0_rows` (one shared Q4 shadow).
- **PLE** (C4): the SSD/O_DIRECT row source and its cache are untouched. Per verify, the PLE ids of all sessions' rows go to the
  prefetcher as ONE union `issue`; per draft step one union `warm`; PLE histories stay per session.
- **Sessions**: finished or cancelled sessions leave before the next round (pending log rows materialized, radix published, state
  returned to the pool); new sessions join after their per-session prefill. The Qwen4Moe radix front end runs at admission for
  mc > 1 too.

### 1.4 Caps and memory gate

| item | value |
|---|---|
| `Q4M_BATCH_SESS_MAX` (sessions per round) | 16 |
| `Q4M_BATCH_ROWS_MAX` (rows per launch) | 80 (= 16 x verify row cap 5) |
| draft length K | `LAIATH_Q4M_MTP_K`, default 2, 1..=4 |

The effective maximum M is set by memory, not by the caps. Boot gate (`mem_budget::kv_fit`):
`kv_pool(M, max_ctx) + gdn_pool + M x (S_sess + mtp_kv(max_ctx)) <= kv_budget`, with S_sess = slot-0 GDN set (65,863,680 B) + the
two lazy logs (11,919,360 B) + the conv/PLE slots of `Qwen4MoeRowSnaps`; `mtp_kv` is `Qwen4MoeMtpKv::bytes_for(max_ctx)` when the
head KV is private and 0 when it lives in the shared sub-pool. The shared batch and draft scratch (80 rows, Q4 shadow,
multi-copy table) is allocated before the budget is read, so it sits inside `weights_live`. The GDN snapshot pool needs
`slots >= max_concurrent + 2`. The engine never shrinks a pool or caps sessions silently; the largest M for a given
`--max-ctx` is the one that passes this gate under `LAIATH_MEM_BUDGET_GIB=32`, and the boot line
`[mem_budget] kv ok ... mtp_sessions=<M>` reports it. The planning estimate is M = 4 at max-ctx 4096 and M = 2 at 8192; the
measured bound comes from the validation run and the later performance stage.

### 1.5 Refusals

| situation | line / behaviour |
|---|---|
| `--max-concurrent` > 16, memory gate fails, or a kernel row cap < 80 / lazy GDN off | `[q4m_batch] refuse max_concurrent=<M> reason=<sess_cap\|budget\|config> need=<bytes> kv_budget=<bytes>`, server exits non-zero |
| kernel rc != 0 or forward error in a round | every session of the round finishes with Error, `[q4m_batch] error round=<n> op=<name> rc=<rc> sessions=<M>` |
| a session whose next round would exceed max_ctx | K_eff = room - 1 (ragged round); at room 0 it finishes Length |

### 1.6 Knobs

No new knob. The existing `LAIATH_Q4M_MTP_K` (draft length) and `LAIATH_MEM_BUDGET_GIB` apply; `--max-concurrent` selects the batch
engine (> 1) or the solo loop (1); `--no-mtp` keeps AR rows (n_s = 1) in the same batched forward.

### 1.7 Limits

- Sampling, grammar and logprobs rows (and images) are not batch-eligible: they run on the existing sequential Qwen4Moe decode.
- `--max-concurrent 1` keeps the merged single-session MTP loop and its tuned m-row kernels, with one behaviour change (D32):
  a 1-id verify round (zero drafts, at the budget or room end) now takes the snapshot path with the decode-order chain
  (`mtp_qwen4moe.rs` do_verify `snap1_on`; the solo done line counts it as `snap1=<n>`), so the solo radix state published
  after such a round equals the batched one. The solo radix-hit output of a later turn can therefore differ from the
  pre-D32 solo route: on the twins workload the solo-vs-cold-AR gap (`HIT-GAP`) moved from w2a 85 / w2b 67
  (pre-D32) to 28 / 67 (current). `LAIATH_Q4M_MTP_REPLAY=1`,
  `LAIATH_Q4M_VERIFY_FA_DO=0`, `LAIATH_QWEN4MOE_FA_GLUE_FUSED=0` and `LAIATH_Q4M_VERIFY_FA_AR=1` keep the plain 1-row verify.
- Radix rungs at mc >= 2: a cold batch session keeps `k_share = min(K, region' / max_concurrent)` GDN rungs (region' = GDN
  cache region minus hint pins; `session_cache.rs` `k_share`), also when it is the only live session, so a follow-up that
  shares a prefix shorter than the publisher's decode end can miss where the solo server hits, and with more live cold
  publishers than region' at most region' of them keep a published rung (KSHARE: live=4 region=2 k_eff=1 hits=1).
  A miss is a cold admission and its text equals the solo AR text.
- No serial per-session or per-row path exists, including as a fallback; an unsupported shape is refused at boot.
- Output identity is checked against a `--no-mtp --max-concurrent 1` server with `LAIATH_PREFILL_ONEDNN_DETERMINISTIC=1`.
- Prefill is per session (it already amortizes weights over a chunk of up to 2048 rows).
- No throughput numbers are recorded in this document (S1/perf).

## 2. Exposed Metrics

No `laiath_*` metric is added by this feature; no metrics declared because the evidence is read from the engine stderr lines in
section 3. The existing `m3_batched_decode_steps` counter keeps its meaning.

## 3. Test Log Markers

```yaml
markers:
  - name: q4m_batch_enabled
    regex: "\\[q4m_batch\\] enabled max_sessions=\\d+ rows_max=80 k=\\d+"
    emitted_by: validation case (boot at --max-concurrent 4)
    log_artifact: validation run logs
  - name: q4m_batch_route
    regex: "\\[q4m_mtp\\] route=mtp mode=batch"
    emitted_by: validation cases (per request at mc > 1)
    log_artifact: validation run logs
  - name: q4m_batch_done
    regex: "\\[q4m_batch\\] done req=\\S+ rounds=\\d+ drafted=\\d+ accepted=\\d+ min_sessions=\\d+ max_sessions=\\d+ launches_min=\\d+ launches_max=\\d+"
    emitted_by: validation cases (per request end)
    log_artifact: validation run logs
  - name: q4m_batch_refuse
    regex: "\\[q4m_batch\\] refuse max_concurrent=\\d+ reason=(sess_cap|budget|config)"
    emitted_by: validation case (refusal phase, --max-concurrent 17)
    log_artifact: validation run logs
  - name: mem_budget_mtp_sessions
    regex: "\\[mem_budget\\] kv ok .* mtp_sessions=\\d+"
    emitted_by: validation case (boot)
    log_artifact: validation run logs
```

## 4. Dependencies and Cross-Feature Impact

### 4.1 Depends on

- Feature: `qwen4moe-model-support`
- Feature: `qwen4moe-igpu-ssd-ple`
- Feature: `continuous-batching`
- Feature: `mtp-speculative-decoding`
- Kernel: `laiath_qwen4moe_gdn_core1_rows_lazy_sess`, `laiath_qwen4moe_fa_verify_glue_sess`, `laiath_qwen4moe_idx_attn_mrow2_sess`,
  `laiath_ple_mix_rows_snap_sess_f32`, `laiath_qwen4moe_multi_copy_tab_f32`, `laiath_qwen4moe_draft_head_subset_q4r_q8_0_rows`

### 4.2 Impacts

```yaml
impacts:
  - feature_id: continuous-batching
    kind: co-activates
    reason: "Qwen4Moe greedy rows at mc > 1 leave the Qwen3.6 GDN host and join the Qwen4Moe batch round driver in the scheduler tick"
    coverage_added: "validation cases"
  - feature_id: qwen4moe-igpu-ssd-ple
    kind: co-activates
    reason: "the SSD PLE source serves the union of the rows of all sessions of a round through one issue per verify"
    coverage_added: "validation cases"
```

### 4.3 Triggered by others

None recorded.

## 5. Status and Evidence

- Status: IN_PROGRESS (the batched MTP path is in the engine; measured end-to-end results are not recorded in this document)
- Merge PR / commit: not merged yet
- Covering validation: batched draft/verify equals solo, join/leave with ragged rounds, PLE on SSD with radix, the memory gate, and stop/streaming/tool-call terminators under batch; plus kernel bit-identity, run-to-run (x2) and forward-level equivalence tests.
- Covering tests: kernel and forward test files are listed in the registry row.
- Known gaps: see 1.7 (incl. the D32 solo radix-hit change and the mc >= 2 rung share). Measured throughput is not recorded here.

## 6. Correctness Contract

```yaml
correctness_claims:
  - id: batch-row-equals-solo
    type: design_invariant
    claim: "Every output row and every state written for a session by a batched launch equals the single-session entry run on that session's rows alone."
    correctness_axis: api_contract
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/mtp_qwen4moe.rs
    expected_tests:
      - batched-vs-solo validation cases
    negative_tests: []
    negative_tests_examined: "Identity is checked as equality against the solo run; a mutated row is covered by the kernel bit-identity rows of the unit tests."
    counterexample_paths:
      - "A row of session B is computed with session A's block table or GDN state."
    failure_mode: "A session's text differs from its AR text."
    metrics_or_markers:
      - "\\[q4m_batch\\] done req="
    owner_lens: features
  - id: batch-no-serial-path
    type: design_invariant
    claim: "No loop over sessions or rows wraps a kernel launch in the verify or draft path, and no serial fallback exists."
    correctness_axis: resource_lifecycle
    code_refs:
      - laiath/crates/laiath-engine-base/src/model/mtp_qwen4moe.rs
    expected_tests:
      - batched-vs-solo validation cases
    negative_tests: []
    negative_tests_examined: "The done line reports launches_min/launches_max per verify forward; a loop would make them grow with M."
    counterexample_paths:
      - "Launch count per verify forward grows with the number of sessions."
    failure_mode: "Weights are read once per session instead of once per round; the batching gain is lost."
    metrics_or_markers:
      - "launches_max=\\d+"
    owner_lens: features
```
