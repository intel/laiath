---
feature_id: priority-scheduling
feature_name: Request Priority Scheduling
status: IN_PROGRESS
last_reviewed: 2026-12-18
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
type: feature_spec
---

# Feature: Request Priority Scheduling

Paths are under `laiath/crates/`. Delivery is staged: S1 (AR path), S2 (speculative paths) and S3 (Qwen4Moe `q4m` and the KV trigger driver hook) are delivered. Scheduler background: `docs/features/scheduler.md` section 4.1.1.

## 1. Impact on Inference

### 1.1 Affected workload-model-quant tuples

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.6-35B-A3B
    quant: Q4_K_M
    direction: neutral   # --priority-scheduling=false: unchanged FIFO; on (the default for Qwen3.6-35B-A3B only) without contention: byte-equal output
    magnitude: null      # unmeasured; latency of a high-priority request under contention improves, a low-priority request pauses
    roofline_ref: null
    confidence: unknown
```

### 1.2 Narrative

With `--priority-scheduling=false` the scheduler stays strictly FIFO and nothing about decode or prefill changes. With priority scheduling on (the default for Qwen3.6-35B-A3B; `--priority-scheduling` for any other model) the waiting queue is ordered by the key (priority, arrival order), so a level-0 request is admitted before level-1 and level-2 requests that arrived earlier. When every batch slot is busy and the head of the queue has a strictly higher level than the worst running request, that running request is preempted: its KV block references and a GDN state snapshot at its current position are published into the radix tree, its live slot and locks are released, and it is re-queued under its original arrival key. The client stream of the victim only pauses; already-streamed tokens are never sent again. When it is re-admitted it resumes through the existing radix relookup, replaying only the tokens the best published checkpoint does not cover. Parked checkpoints are ordinary radix entries, so memory pressure is handled by the existing GPU, host and SSD tier ladder and no new SSD I/O path exists.

## 2. Behaviour (S1)

### 2.1 API field

An optional integer `priority` on four surfaces: `/v1/chat/completions`, `/v1/completions`, `/v1/messages` and `/v1/responses` (the last two are a LAIATH extension). Levels: 0 high, 1 normal, 2 low; lower is served first. An absent field or JSON null means level 1 (default; an owner-confirmable assumption). Any other value (a float such as `1.0`, a string, a boolean, -1, 3) answers HTTP 400 `invalid_request_error`, with priority scheduling on or off. Validation runs at body deserialization (`laiath-api/src/protocol/priority.rs`, `de_priority`); the typed value travels in `REngineRequest.priority` (ABI 0.37.0), and a client `engine.priority` extras key is removed.

### 2.2 Flag

Priority scheduling is on by default only when the served model is Qwen3.6-35B-A3B, and off by default for every other model (Gemma 4, Qwen4/Qwen4Moe, Qwen3.8, MiniCPM/DSpark, the pruned-v2 and Vodka-exp3 variants, and any model whose identity cannot be read); it was verified with Qwen3.6-35B-A3B only (section 6.1). `prio_model_default` decides the model default from the main `--gguf` header: `general.architecture` must be `qwen35moe` and `general.basename` (else `general.name`) must equal `Qwen3.6-35B-A3B` after lowercasing and removing spaces and `-` (exact equality, never a prefix). Another GGUF of this model gets the default only when its basename (else name) is `Qwen3.6-35B-A3B`; a GGUF whose basename omits the size label (the stock llama.cpp conversion writes basename `Qwen3.6`) resolves off; the verified file is `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` only. An unreadable header resolves off (`model_unidentified`). `--priority-scheduling` and `--priority-scheduling=true` turn it on for any model and `--priority-scheduling=false` turns it off for any model (an explicit value always wins over the model default; the option takes its value only with `=`, so `--priority-scheduling --max-concurrent 2` still parses the next option as an option). `laiath-api` resolves the effective value in `resolve_priority_scheduling` (with `prio_model_default` as input) before engine init and passes it as `REngineConfig.priority_scheduling`, which calls `Scheduler::set_priority_scheduling`. With priority scheduling off (`--priority-scheduling=false`, or the default of every other model), queue order, admission and non-preemption are exactly as before and no KV growth park happens.

Multicard (unchanged by the model default): with `--multicard-devices` and no priority option, priority scheduling is turned off automatically, whatever the model (no multicard scheduler runs it); an explicit `--priority-scheduling` or `--priority-scheduling=true` together with `--multicard-devices` is refused by `laiath-api` before engine init, with a message that names `--priority-scheduling=false`. The engine keeps its own multicard refusal as defence in depth.

Startup lines (stderr), so every configuration is visible:

- C-LINE1, one per `laiath-api` start, before engine init: `[laiath/prio] priority_scheduling=<on|off> source=<default|flag|auto> reason=<...>` (regex in section 4, marker `prio_startup`). C-LINE1b: with `source=flag` or `source=auto` the line is `... reason=<none|multicard_devices>`; with `source=default` it is `[laiath/prio] priority_scheduling=<on|off> source=default reason=<model_verified|model_not_verified|model_unidentified> arch=<arch|-> model=<model|->` (`model_verified`: Qwen3.6-35B-A3B, on; `model_not_verified`: another model, off; `model_unidentified`: header unreadable or arch or name missing, off; `model` is the picked basename or name with whitespace replaced by `_`), for example `priority_scheduling=on source=default reason=model_verified arch=qwen35moe model=Qwen3.6-35B-A3B`.
- C-LINE2, with priority scheduling on, one per configuration that stays a scheduler bypass: `[laiath/prio] bypass config=<name> priority=not_applied reason=scheduler_bypass` (marker `prio_bypass`). Names: `dspark`, `qwen4moe_dflash2_n1`, `inkling2_spec`, `gemma4_mtp_standalone`, `qwen_mtp_legacy`. Such a request runs as before and is not queued by level. Nothing is printed with priority off.
- C-LINE3, with priority scheduling on and a Qwen MTP pool smaller than `--max-concurrent` (for example `LAIATH_MTP_MODE=single` with `--max-concurrent 2`): `[laiath/prio] mtp_pool_short config=qwen_mtp pool=<n> max_concurrent=<m> take_fail=error`. A concurrent request whose deferred take finds no set ends `Error` (`spec_set_take_failed`); with `--priority-scheduling=false` at pool 1 the same request runs the legacy blocking MTP bypass inside `handle_open` and finishes clean (an outcome change of priority on, not a regression of normal traffic).

### 2.3 Ordering key and strict-higher rule

The waiting queue is ordered by `(priority, ReqId)`; `ReqId` is the arrival key and is never re-issued. A prefill sub-group is never split. A waiting request preempts a running one only when its level is strictly higher (lower number) than the victim's: equal levels never preempt (this is the slot trigger, queued head vs running; the KV growth park of section 2.8 is the exception: its victim level is >= the requester's, the requester included), and the worst level (then latest arrival) is chosen first. A group head preempts all-or-nothing.

### 2.4 Triggers

- Slot pressure (S1, on GPU): all `max_batch_size` slots busy and a strictly higher-level request waiting.
- KV/state-pool exhaustion: with priority scheduling on (the default for Qwen3.6-35B-A3B), a typed `PoolExhausted` growth failure (not an SWA cold retry) at the prefill `Defer` arm (`kv_trigger_fires`) or at one of the decode sites of section 2.8 picks a victim with `pick_kv_growth_victim` (same-or-lower level, the requester allowed when a peer runs); the prefill arm loop-parks and retries in the tick, a decode site marks the victim, holds the requester and parks at the next tick start (section 2.8). A spec slot is a victim on the slot trigger since S2.

### 2.5 Victims and exclusions

Victims: Decoding requests, Prefilling requests at a chunk boundary only (a chunk runs inside one tick, so the boundary rule holds by construction), and, since S2, speculative scheduler slots (Qwen MTP, Gemma 4 MTP, DFlash2, DSpine). Since S3, q4m batch rows (k > 0, label `spec=q4m_batch`; k = 0, label `spec=q4m_batch_ar`) and q4m scheduler-MTP slots (`spec=q4m_sched`) are victims too. Never victims: prefill-group members (they stay excluded: a group is admitted and prefilled as one unit and keeps the open-time acquire of its q4m state), and requests on a scheduler-bypass path. q4m state (S3): with priority scheduling on (the default for Qwen3.6-35B-A3B only; `--priority-scheduling` for other models), a non-group q4m row takes its session state by a deferred acquire at the first prefill action (`q4m_take_deferred`), so a level-0 q4m arrival queues instead of failing at open; prefill-group rows keep the open-time acquire. A park settles the row and checkpoints it through `q4m_mtp_radix_publish` (`q4m_settle_insert`), returns the q4m set, and logs `publish_skip=q4m_row`; the resume is the same deferred acquire. A greedy grammar-free DSpine request does the same: its pool index is taken at the first prefill action, the open route ignores pool occupancy, so `route=ar reason=slot_busy` cannot occur with priority scheduling on. A failed take at resume (or at the first take) finishes the request `Error` (`spec_set_take_failed`); it is never plain AR. A prefix-suffix prefill-group member whose take is still pending (`parked_spec` set) is declined at admit (`prefill_group_declined reason=spec_take_pending`) and runs ungrouped, so the take happens at its first ordinary prefill action. The client sees `finish_reason: error` (Anthropic: `end_turn`) and one `laiath_metrics.warnings[]` entry with code `request_error` whose value is the engine detail (`spec set take failed: <kind> pool empty at <first_take|resume> (pool sizing bug)`); `/v1/responses` reports it as a failed response with that message. A bypass request runs synchronously inside `handle_open` on the driver thread, so while one runs the scheduler does not tick and a higher-priority request waits for it; each bypass that stays carries the trade-off "a higher-level request waits for the whole run". Bypasses that stay with priority scheduling on (`--priority-scheduling`; the default for Qwen3.6-35B-A3B only; section 2.9 lists them per configuration): DSpark (no scheduler route), Qwen4Moe DFlash2 N=1, Inkling2 spec, Gemma 4 MTP standalone at `max_concurrent 1` (no pool), legacy Qwen MTP at pool size <= 1 when the request has no scheduler MTP route (`LAIATH_MTP_SCHEDULER=0` or no scheduler MTP pool). Qwen4Moe MTP Solo (`max_concurrent 1`) is a bypass only with `--priority-scheduling=false`.

Bypasses priority scheduling skips (the request queues by level as a scheduler request): legacy Qwen MTP with a scheduler MTP route; Qwen MTP and Gemma 4 MTP take their draft set at the first prefill action with priority scheduling on (a deferred take, `spec_take_deferred`), so a queued request holds no set and no request runs plain AR for want of a set (vLLM and SGLang have no such fallback either); DFlash2 on a qwen35 target at `max_concurrent 1` takes the scheduler slot (`dflash2_force_scheduler` input); Qwen4Moe MTP at `max_concurrent 1` (a greedy request the q4m MTP route accepts) takes `Q4mRoute::Scheduler` with the one-set `q4m_mtp` pool, the set is taken at the first prefill action (deferred take, `q4m_sched_defer_at_open`) and the request is a `Q4mSched` victim. With `--priority-scheduling=false` every route is the pre-change one; the only difference is the `gemma4_mtp_accept` log line on Gemma 4 scheduler finalize (responses, metrics and routes are unchanged).

Speculative victims (S2): the park commits the tokens already emitted, drops the drafts and releases the pool handle (MTP set, Gemma 4 scratch, DFlash2 handle, DSpine index); the draft state is rebuilt on resume. Cancel in the bypasses: DSpark checks it per emitted token; the Qwen4Moe DFlash2 N=1 bypass ignores it (see Known gaps).

### 2.6 Checkpoint and replay resume

Preempt is a park (`park_preempted`): materialize deferred GDN state, publish the radix entry in `Preempt` mode (KV block refs of prompt ++ generated up to the KV position plus a GDN snapshot there; skipped for a victim that cannot publish, `publish_skip=private_kv|dflash2_thc|uncommitted_kv`: private-KV engines, a DFlash2 victim whose thc rows are not in the radix tree, KV past the committed tokens), release the slot, locks and, for a speculative victim, the pool handle, keep the request object and generated tokens, and `prepare_resume` rewinds the scheduler request to a replay prompt of original prompt ++ generated. Resume re-runs the radix relookup on that prompt (replay divergence is accepted; exact decode resume is not part of this delivery).

- A Prefilling victim resumes through the existing radix-hit open path from its checkpoint at `prefilled`.
- A GDN-model Decoding victim publishes its current-position snapshot but resumes by replay from its best earlier ladder snapshot or cold (D37); it is never resumed by one decode step.
- A pure-attention Decoding victim resumes from the chunk-cadence boundary at or below its published KV length, reusing the KV of its generated tokens (D38).
- A speculative victim resumes through the normal admission path of its spec resource (`reacquire_spec_on_resume`): it acquires the pool handle as a new request does and seeds the draft state after the replay prefill; the resume of a QwenMtp, Gemma4, Q4mSched or DSpine victim never runs AR: a failed take is an `Error` finish (`spec_set_take_failed`, a pool-sizing bug). Only DFlash2 keeps the AR fallback (log event=mtp_not_used_ar_fallback reason=`pool_exhausted_or_concurrent`).
- A DFlash2 victim never publishes and replays cold (with or without `--dflash2-radix`; the preempt line prints `publish_skip=dflash2_thc` when the radix tree is active for it).
- If the GDN snapshot capture is refused, the entry keeps only per-boundary snapshots and the resume replays from the ladder or cold (counted in the refused metric). The debug knob `LAIATH_DEBUG_PRIO_REFUSE_CAPTURE=1` forces this arm.

The preempt and resume counters (section 3) count speculative victims too. The resumed request reports `usage.prompt_tokens` of the original prompt, emits no second role chunk, and counts `max_new_tokens` across the resume; the stop decision at the first post-resume position goes through the shared stop path.

### 2.7 Lowest level runs alone

Rule: with priority scheduling on (the default for Qwen3.6-35B-A3B), level 2 runs only when no level-0/1 request exists. Levels 0 and 1 keep the relationship of 2.3-2.5 and may share a batch. With `--priority-scheduling=false`: unchanged.

- Predicate: `higher_work` is true when any request that is not `Completed` has level 0 or 1 (queued, group-held, parked or running). It is evaluated once per `schedule_step`, after the slot-pressure preempt pass.
- Hold in place: while `higher_work` holds, an ungrouped, preemptible level-2 request in `Decoding` or `Speculating(_)` stays in its slot with its KV and spec set and gets no decode, draft, verify or MTP-head-prefill row (the engine's AwaitMtpPrefill sweep skips it). It resumes in place, with no replay, when the last level-0/1 request leaves. A held request with `cancel` set finishes `Cancelled` in the same tick.
- Prefilling park: a level-2 request that is `Prefilling` when level-0/1 work exists is parked (`slot` label) through the existing `park_preempted`, so it keeps no pending radix reservation that a level-0/1 request could wait on. It resumes through the radix-hit open path.
- Admission: a queued level-2 request is not admitted while `higher_work` holds.
- KV-refusal park: when capacity refuses a level-0/1 queue head and a request is held, one held request (worst level, then latest id) is parked with the `kv` label, which frees its KV and slot. One victim per refused tick. A prefill-group head refused for batch slots parks its held victim with the `slot` label instead.
- Budget charge: each held request charges one batch slot (`budget = max_batch_size - held`), so the number of requests in active states, and so of spec-set holders, stays at most `max_batch_size`; a held request is a preempt candidate of the slot pass.
- No new preemption label or metric: `slot` and `kv` are reused.
- Starvation of level 2 under sustained level-0/1 traffic is accepted. A request without a `priority` field is level 1, so level 2 runs only when no default-level traffic exists.
- No upstream equivalent: this is a LAIATH extension. vLLM and SGLang order the waiting queue by (priority, arrival) and pick victims by priority; neither keeps a running low-priority request out of the batch.
- Not segregated: prefill-group members and non-preemptible requests (not held, not parked: holding them could block a level-0/1 slot forever; a queued level-2 group is not admitted), and the scheduler-bypass paths of 2.5.

### 2.8 KV growth park (V)

Applies only with priority scheduling on (the default for Qwen3.6-35B-A3B). With `--priority-scheduling=false` nothing here runs and the outcome is M's (prefill waits the 5 s budget then 503 with detail; decode `Error` with detail).

- Rule: when a request cannot get KV pages while growing (a prefill chunk, or a decode step; typed pool exhaustion only), the scheduler picks one victim with `Scheduler::pick_kv_growth_victim`: among running requests (`Decoding`, `Prefilling`, `Speculating`) that are ungrouped and preemptible, level >= the requester's level, the worst level first, then the latest arrival (highest `ReqId`). The requester is a candidate (it parks itself when it is the worst), but only when another running request exists; with no peer there is no pick. The victim is marked `mark_preempted(v, Kv, level of the requester)` and parked through the existing `park_preempted`; it resumes by the replay of 2.6 under its original `ReqId`.
- Prefill: the `Defer` arm parks the victim at once (or the requester itself) and retries the chunk in the same tick, looping until the chunk fits or no victim is left; every pass parks a distinct running request, so it terminates.
- Decode: a park inside a decode call is unsafe (batched paths hold raw slot pointers and pre-built id lists). The failing growth marks the victim (`kv_decode_victim`), the requester and the victim are held (`kv_hold`) and skip the rest of the tick without an `Error`, and the park runs at the next tick start through the existing park loop over `output.preempted`; the requester's growth is retried in that tick. Sites: `run_decode_step`, `step_spec_draft`, `step_spec_draft_batched`, `step_spec_verify`, and the q4m batch round (`q4m_batch_round::step`, whole round).
- Pending-park hold: a second growth failure in the same tick, while an earlier victim is marked but not yet parked, picks nothing (the victim still holds its pages); the requester waits one tick and prints `kv-grow-wait`.
- No admission in the next tick: a pick sets a one-shot gate and `schedule_step` skips admission once. The gate also delays by one tick a higher-level head that the S2 slot-preempt pass would admit.
- Re-admission: a request parked by V is re-admitted (the queue head gate opens) only when another request finished since the park (`finish_epoch` advanced) or when nothing is active. A closed gate on the queue head stops admission (FIFO head stop). This avoids the park -> re-admit at once -> fail again loop.
- Metrics: `preempt_count` and `laiath_scheduler_preemptions_total{reason="kv"}` count a mark, including one whose victim finishes before the park runs.
- Log lines, one per chosen victim, prefill and decode alike: `[laiath/prio] kv-grow req=<requester> site=<site> victim=<id> self=<0|1>` (`site` = `prefill`, `run_decode_step`, `step_spec_draft`, `step_spec_draft_batched`, `step_spec_verify` or `q4m_batch`), and `[laiath/prio] kv-grow-wait req=<r> site=<s>` for the pending-park hold. The park itself prints the existing `preempt ... reason=kv` line.
- Terminal outcome: when nothing is parkable, M's outcome stays. A prefill with no victim still waits the 5 s `PREFILL_DEFER_BUDGET` and then gets a 503 with a `kv pool exhausted:` detail; a decode ends `Error` with the `kv pool exhausted during <step>` detail. A parked request that resumes and again cannot grow with nothing parkable takes the same path.
- Paths that keep M's outcome (not audited as safe mark-skip sites): the qwen4moe scheduler-MTP path (`step_spec_*_batched_qwen4moe`), Gemma4 scheduler verify (`gemma4_verify_round_m`), DFlash2 batched verify, the q4m DFlash2 round, the `dropkv_mtp_round` (its growth runs after state mutation, so a retry would replay on evicted state), the batched-AR forward error arm, DSpine, the multicard path and the scheduler-bypass loops. Prefill-group members are never victims.
- qwen4moe scheduler-MTP and the iGPU: on the iGPU (which has the q4m batch kernels) the q4m batch round takes those rows first and V applies at site `q4m_batch`; on a non-iGPU device the qwen4moe scheduler-MTP path (no iGPU q4m batch kernels there) runs with peers at `max_concurrent >= 2` and keeps M's `Error` outcome.
- Coverage limits: the GPU cases run only on an Intel iGPU box with a small pool (`LAIATH_POOL_BLOCKS`); there is no GPU case for Gemma4 or DFlash2 sched verify, the q4m DFlash2 round, DSpine or multicard; those paths are code-audited only. Thrash is bounded only by the re-admission gate (no per-request preemption cap, as in vLLM and SGLang).
- Resume tier by park site: a resume replays from the highest GDN snapshot (rung) of the re-matched radix entry that `pick_replay_snap_pos` accepts (laiath/crates/laiath-engine/src/state.rs). The snapshot published at the park position is never used for a Decoding or Speculating victim: the replay prompt is pos + 1 tokens and the bit-exactness guard refuses a rung one token short of the prompt (`prompt_len - p != 1`, state.rs). Such a victim resumes from an earlier rung when the entry still holds one (a `state=Decoding pos=644` victim logged `radix_relookup_hit matched_len=644 snap_pos=512` then `resume req=1 replay_from=512 replayed_tokens=133 tier=device`) and by recompute otherwise. With a small pool (64 blocks, no host or disk KV tier) the resume can log no `radix_relookup_hit` and be `tier=recompute`: the prompt had no chunk-boundary snapshot (`radix_snapshot_capture_skipped pos=1915 persist_cap=1908 src=chunk_end`), and the parked entry was not reused even with the guard lifted; while it was parked the running peer grew past what the pool holds beside the 2047-token entry, so the entry's KV was most likely reclaimed (inferred from the pool size; no eviction line is logged). A prefill park at a chunk boundary resumes from its checkpoint (`replay_from=1024 tier=device`). The output is correct in every case (`lossless`); on recompute only the reuse is lost. The guard stays for park resume: with it lifted, a decode victim resumed from the snapshot at pos with a 1-token replay (`replay_from=644 replayed_tokens=1 tier=device`) and its first resumed token fell outside the uninterrupted run's top 5 (`first_resume_top5=0`, `FIRST-DIVERGENCE pos=25`), so a 1-token replay is not bit-exact on resume either.

### 2.9 Priority on: per-configuration behaviour

The table describes each configuration with priority scheduling on: the default for Qwen3.6-35B-A3B, and `--priority-scheduling` for every other model (the default of those is off, so they run the previous behaviour until the flag is given). Each row either works as before, takes a scheduler route, or is turned off or refused with a clear message; none changes its outcome silently except the two marked as outcome changes. `--priority-scheduling=false` restores the previous behaviour of every row.

| configuration | with priority on (Qwen3.6-35B-A3B default; `--priority-scheduling` otherwise) | startup line | model on the PTL box  / reachable |
|---|---|---|---|
| multicard (`--multicard-devices`) | priority turned off automatically (`source=auto`); explicit `--priority-scheduling` refused by `laiath-api` | C-LINE1 `priority_scheduling=off source=auto reason=multicard_devices` | startup only: one iGPU and this build has no multicard runtime; serving is not reachable (honest limit) |
| DSpark (`--dspark-draft`) | `dspark` bypass in `handle_open`, runs and answers as before, not queued by level | C-LINE2 `dspark` | MiniCPM-V-4.7-35B-A3B + DSpark draft; reachable |
| DSpine (`--dspine-draft`) | scheduler route, pool index taken at the first prefill | none | no DSpine draft on the box (`dspark.gguf` is a DSpark draft); not reachable (honest limit) |
| Inkling2 spec | `inkling2_spec` bypass | C-LINE2 `inkling2_spec` | no Inkling2 model; not reachable (honest limit) |
| Qwen4Moe DFlash2, `max_concurrent 1` | `qwen4moe_dflash2_n1` bypass | C-LINE2 `qwen4moe_dflash2_n1` | Qwen4-35B-A3B + `dflash-Qwen4-35B-A3B-Q4_K_M.gguf`; reachable |
| Gemma 4 MTP standalone, `max_concurrent 1` (no pool) | `gemma4_mtp_standalone` bypass | C-LINE2 `gemma4_mtp_standalone` | gemma-4-26B-A4B + MTP; reachable |
| legacy Qwen MTP, pool <= 1, no scheduler MTP route (`LAIATH_MTP_SCHEDULER=0`) | `qwen_mtp_legacy` bypass | C-LINE2 `qwen_mtp_legacy` | Qwen3.6 + MTP; reachable |
| Qwen MTP, `max_concurrent 1`, default env (scheduler MTP pool of size 1) | scheduler slot with a deferred take; with `--priority-scheduling=false` the legacy bypass | C-LINE1 only | reachable |
| Qwen4Moe MTP, `max_concurrent 1` | `Q4mRoute::Scheduler` (with `--priority-scheduling=false`: the Solo route); prefix reuse is checked on the scheduler route | C-LINE1 only | Qwen4 + MTP; reachable |
| Qwen MTP and Gemma 4 MTP deferred take | set taken at the first prefill action; a failed take ends `Error` (`spec_set_take_failed`), no AR fallback (outcome change) | C-LINE1 only | reachable |
| Qwen MTP pool smaller than `max_concurrent` (`LAIATH_MTP_MODE=single` at `max_concurrent > 1`) | a concurrent request whose deferred take finds no set ends `Error` where `--priority-scheduling=false` runs it through the legacy blocking MTP bypass (outcome change) | C-LINE3 `mtp_pool_short` | reachable |
| Qwen4Moe DFlash2 batched (df2b, `max_concurrent 2`) | scheduler, never a victim; served under default args | C-LINE1 only | reachable for serving; victim and hold behaviour has no GPU case |
| DFlash2 on qwen35, `max_concurrent 1` | scheduler slot | C-LINE1 only | Qwen3.8-27B + DFlash2; reachable |
| q4m deferred acquire, q4m batch round | deferred acquire; KV growth site `q4m_batch` | C-LINE1 only | reachable |
| paths that keep M's outcome (qwen4moe scheduler-MTP batched, Gemma 4 scheduler verify, DFlash2 batched verify, q4m DFlash2 round, `dropkv_mtp_round`) | start; the exhaustion outcome is M's (section 2.8) | C-LINE1 only | code-audited only (honest limit, as V) |
| NPU engine | not a `laiath-api` path; builds its own config with priority off | none | n/a |

Honest limits on the PTL iGPU box: multicard serving, DSpine, Inkling2 spec, the qwen4moe scheduler-MTP path with peers on a non-iGPU device, the M-outcome paths of the last rows, the df2b victim and hold behaviour (its default-args serve has a case), the deferral of a successful Gemma 4 MTP take (no engine line; it is code-anchored, and shown for Qwen by the take-fail row), and the multicard engine refusal path beyond startup.

## 3. Exposed Metrics

On `/v1/metrics` (`laiath-api/src/handlers/metrics.rs`):

- `laiath_scheduler_preemptions_total{reason="slot"|"kv"}`
- `laiath_scheduler_request_preemptions` (histogram: preemptions per request)
- `laiath_scheduler_resume_replayed_tokens_total`
- `laiath_scheduler_resume_total{tier="device"|"host"|"disk"|"recompute"}`
- `laiath_scheduler_snapshot_capture_refused_total`
- `laiath_scheduler_queue_wait_by_priority_seconds{priority="0"|"1"|"2"}` (histogram)

## 4. Test Log Markers

```yaml
markers:
  - name: prio_preempt
    regex: '\[laiath/prio\] preempt req=\d+ reason=(slot|kv)'
    emitted_by: laiath-engine state.rs park_preempted (fields `spec= drafts_dropped= publish_skip= rounds_before=` appended since S2); exercised by the V01, V04, V05, V06 cases and the S2 spec cases
    log_artifact: validation run logs
  - name: prio_resume
    regex: '\[laiath/prio\] resume req=\d+ replay_from=\d+ replayed_tokens=\d+ tier=(device|host|disk|recompute)'
    emitted_by: laiath-engine state.rs resume path; exercised by the V01, V04, V05, V06 cases
    log_artifact: validation run logs
  - name: prio_hold
    regex: '\[laiath/prio\] hold req=\d+ level=2 on=[01]'
    emitted_by: laiath-engine state.rs after schedule_step, one line per hold transition (section 2.7); exercised by the L1-L4 cases
    log_artifact: validation run logs
  - name: prio_kv_grow
    regex: '\[laiath/prio\] kv-grow req=\d+ site=\w+ victim=\d+ self=[01]'
    emitted_by: laiath-engine state.rs `kv_grow_line`, prefill Defer arm and `kv_decode_victim`; exercised by the V01-V04 cases
    log_artifact: validation run logs
  - name: prio_kv_grow_wait
    regex: '\[laiath/prio\] kv-grow-wait req=\d+ site=\w+'
    emitted_by: laiath-engine state.rs `kv_grow_wait_line`; no case requires it
    log_artifact: validation run logs
  - name: prio_startup
    regex: '\[laiath/prio\] priority_scheduling=(on|off) source=(default|flag|auto) reason=(\w+)'
    emitted_by: laiath-api `resolve_priority_scheduling` result printed once per start, before engine init (C-LINE1)
    log_artifact: validation run logs
  - name: prio_bypass
    regex: '\[laiath/prio\] bypass config=(\w+) priority=not_applied'
    emitted_by: laiath-engine-base engine init, one line per scheduler-bypass configuration when priority scheduling is on (C-LINE2)
    log_artifact: validation run logs
```

## 5. Dependencies and Cross-Feature Impact

### 5.1 Depends on

- Feature: `scheduler`
- Feature: `radix-attention`
- Feature: `chunked-prefill`
- Feature: `radix-nvme-offload` (tier ladder that holds parked checkpoints; no new I/O path)

### 5.2 Impacts

```yaml
impacts:
  - feature_id: scheduler
    kind: reshapes
    reason: "with priority scheduling on (the default for Qwen3.6-35B-A3B only) the queue is ordered by (priority, arrival) and a running request can be preempted; --priority-scheduling=false is unchanged"
    coverage_added: "laiath/crates/laiath-runtime/src/scheduler.rs::prio_queue_orders_by_level_then_arrival"
  - feature_id: radix-attention
    kind: co-activates
    reason: "a preempt publishes a finalize-style radix entry for a request that has not ended, and resume re-looks it up"
    coverage_added: "laiath/crates/laiath-engine/src/state.rs::park_plan_orders_publish_before_release"
  - feature_id: continuous-batching
    kind: no-impact-known
    reason: "batch composition is chosen after the preempt pass; kernels are untouched"
    coverage_added: null
```

## 6. Status and Evidence

- Status: IN_PROGRESS, default on for Qwen3.6-35B-A3B only and off for other models (S1 AR path, S2 speculative paths and S3 q4m / KV trigger delivered; V, the KV growth park, section 2.8; the model default, the explicit switches `--priority-scheduling` and `--priority-scheduling=false`, sections 2.2 and 2.9).
- A multi-session replay failing with 503 on KV pool exhaustion: with priority scheduling on (the default for Qwen3.6-35B-A3B, the model of that replay), a request that cannot grow KV parks a peer instead of failing, which covers the growth failures of that replay while a peer is running. Its problem 1, queued requests locking prefix nodes at `handle_open`, is not addressed here, so this feature does not fix that replay failure as a whole.
- Launchers that boot `laiath-api` themselves and now boot with priority off (their models are not Qwen3.6-35B-A3B, so the default is off): `test_bonsai_mtp_lossless.py`, `test_bonsai_mtp_stop.py`, `workloads/modelenable/me_client.py`. `test_q4m_mtp_radix.py` passes `--priority-scheduling=false` because it checks the Qwen4Moe MTP Solo route.
- Stage status: S1 delivers API, ABI, flag, queue order, slot-trigger preemption of Decoding and Prefilling victims, park and replay resume. S2: speculative scheduler slots (Qwen MTP, Gemma 4 MTP, DFlash2, DSpine) are victims; Gemma 4 and DFlash2 qwen35 N=1 take scheduler routes with priority scheduling on (`--priority-scheduling`; the default only for Qwen3.6-35B-A3B). S3: q4m batch rows and q4m scheduler-MTP slots are victims (labels `q4m_batch`, `q4m_batch_ar`, `q4m_sched`), q4m state is a deferred acquire at the first prefill action, and the KV trigger driver hook is wired at the prefill `Defer` arm (`kv_trigger_fires`).
- Covering tests: `state::preempt_tests::df2b_victim_exempt_rows` (engine), `scheduler::tests::prio_non_preemptible_never_held_and_remove_clears` (runtime), `scheduler.rs::prio_queue_orders_by_level_then_arrival`, `scheduler.rs::prio_slot_pressure_preempts_worst_victim`, `state.rs::park_plan_orders_publish_before_release`, the `state::preempt_tests::s2_*`, `s3_*`, `nsf_*` and `dsf_*` unit tests (spec-slot victims, q4m victims, deferred take), `prefill_group::tests::prefill_group_ps_kind_parse`, `dropkv_gate::tests::dflash2_force_scheduler_priority_input`, the lowest-level hold tests `scheduler.rs::plb_*`, and the KV-exhaustion victim tests `scheduler::tests::kvg_*`, `prio_kv_victim_same_or_lower_level` and `state::preempt_tests::kvg_grow_line_format`. End-to-end GPU cases cover queue order, preemption, park and resume, speculative victims, q4m victims and the lowest-level rule.
- Known gaps:
  - No GPU case drives a prefix-suffix group with a pending take (unit test only). A DSpine slot in a prefix-suffix group gets no draft-context fill from the group forward (no DSpine tap in the group path).
  - A batched Qwen4Moe DFlash2 (df2b) row is never preempted (`park_preempted` has no df2b arm, so the engine calls `set_preemptible(req, false)` at submit), and an excluded level-2 df2b row is not held (`holdable`); no GPU case covers its victim or hold behaviour.
  - Lowest-level rule (2.7): scheduler-bypass paths and running grouped level-2 members still share batches with level 0/1; level 2 starves while level-0/1 traffic never drains. There is no aging, no preemption cap and no minimum run time.
  - Qwen4Moe MTP at max_concurrent 1 is a scheduler route only with priority scheduling on (`--priority-scheduling`; the default is on only for Qwen3.6-35B-A3B); with `--priority-scheduling=false` it stays the Qwen4Moe MTP Solo bypass, byte-identical to before.
  - KV sites without a hook: a decode that cannot grow KV ends `finish_reason: "error"` with a `kv pool exhausted during <step>` detail on every decode path except the DSpark, DSpine, Inkling2 and multicard paths, which keep their own failure outcome (see `decode_error_detail` in `state.rs`). A prompt larger than the whole pool is rejected at open with 400 (`prompt_never_fits`). A prefill that defers on an exhausted pool waits up to `PREFILL_DEFER_BUDGET` (5 s, `state.rs`), then fails with 503 and a `kv pool exhausted:` detail (`prefill_fatal_detail`).
  - `LAIATH_MTP_MODE=single` at max_concurrent > 1 with priority scheduling on makes the second concurrent take fail visibly as an `Error` finish (startup line `mtp_pool_short`).
  - After a resume, a speculative request's `mtp_drafted` / `mtp_accepted` usage and the finalize accept-rate lines count only the post-resume rounds, because the pre-park speculation state is dropped at the park (`rounds_before=` on the preempt line is the pre-park evidence). A Decoding victim resumes by replay only.
  - DSpark has no scheduler route, so a DSpark request is not queued by level and a higher-level request waits for its whole run. The remaining bypasses (Qwen4Moe DFlash2 N=1, Inkling2 spec, Gemma 4 MTP standalone at max_concurrent 1, Qwen4Moe MTP Solo with the flag off) are not preempted; the Qwen4Moe DFlash2 N=1 bypass ignores cancel.
  - The DSpine first-prefill take is unit-tested and code-reviewed only (no DSpine draft was available for an end-to-end run). Priority-aware demotion of a checkpoint to host/SSD and the SSD-versus-recompute break-even are not measured.
  - Every GPU case of this feature ran on an Intel iGPU box only; real discrete-GPU hardware is not validated.

### 6.1 Per-model status of default on

The default is per model: on for Qwen3.6-35B-A3B only (arch `qwen35moe`; GGUF basename else name `Qwen3.6-35B-A3B`; another GGUF of the model gets the default only when its basename (else name) is `Qwen3.6-35B-A3B`, and a GGUF whose basename omits the size label, as the stock llama.cpp conversion writes it (basename `Qwen3.6`), resolves off). It is off for Gemma 4, Qwen4/Qwen4Moe, Qwen3.8, MiniCPM/DSpark, pruned-v2 and every other model, until each is verified; `--priority-scheduling` turns it on explicitly.

Verified for Qwen3.6-35B-A3B on an Intel iGPU, with the flag-off result as baseline: AR with one slot, radix multi-turn, MTP with one scheduler slot (radix, long context, cancel, tools, image, SSD offload, NVMe tier), batched runs with two or more slots (AR, KV parks, prefill park at 4096, groups, spec park, MTP with two or three slots), explicit priorities, the AR regression row, and CLI and config invariants. Not verified: video, the cold prefill-group kind (fails at the forward in both modes, independent of the flag), MTP at the default max_concurrent 4 with the default pool (the gdn pertok pool refuses an allocation on top of the live set, independent of the flag), and every other model above (Gemma 4, Qwen4Moe, Qwen3.8, MiniCPM-V, DSpark, pruned-v2, DropKV).

Findings that are independent of `--priority-scheduling`: the cold prefill-group kind fails on causal Qwen3.6 at the forward; three engine bugs were fixed (radix backup `copy_of` hold leak, batched MTP verify past `max_tokens`, group cold member conv tail); `prefill_from_pos` with `start_pos == 0` conv tail (DFlash2 / non-paged multi-chunk path) is an open sibling; a decode or speculative-site park resumes from an earlier snapshot of its re-matched entry when one exists and by recompute otherwise (the snapshot at the park position is not used, see section 2.8).


## 7. Correctness Contract

```yaml
correctness_claims:
  - id: flag-off-fifo
    type: design_invariant
    statement: "With `--priority-scheduling=false`, queue order, admission and running requests are unchanged FIFO."
  - id: strict-higher-only
    type: design_invariant
    statement: "On the slot trigger, a waiting request preempts only a running request of a strictly higher-numbered level."
  - id: kv-growth-same-or-lower
    type: design_invariant
    statement: "With priority scheduling on (the default for Qwen3.6-35B-A3B only), a KV growth failure parks the worst running request of a level >= the requester's (the requester included only when another request runs); with `--priority-scheduling=false` no KV growth park happens."
  - id: streamed-tokens-never-resent
    type: state_invariant
    statement: "A preempted request keeps its generated tokens; the stream pauses and already-sent tokens are not re-emitted."
```
