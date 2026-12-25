---
feature_id: gdn-snapshot-retention-policy
feature_name: GDN Snapshot Retention Policy (execution_plan evict_policy)
status: DONE
last_reviewed: 2026-10-26
type: feature_spec
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: true
---

# Feature: GDN Snapshot Retention Policy

Code anchors are given as file and symbol names (line numbers are not pinned, as they drift). Paths are under `laiath/crates/`.
`session_cache.rs` = `laiath-engine-base/src/model/session_cache.rs`; `state.rs` = `laiath-engine/src/state.rs`;
`execution_plan.rs` = `laiath-api/src/protocol/openai/execution_plan.rs`.

## 1. Summary

- While a hybrid GDN session prefills, the engine captures one GDN recurrent-state snapshot per prefill chunk end into a
  small per-request list (`GpuSessionCache.pending_snapshots`). When the list is full, each new capture evicts one older
  snapshot. The retention policy decides which one. The survivors become the radix entry's `gdn_slot_ids` at finalize;
  a later request that matches the prefix resumes GDN state from the largest snapshot at or below its match point.
- Three policies exist (`GdnSnapshotPolicy`, `session_cache.rs`): `Geometric` (default, tip-anchored buckets),
  `Recent` (keep the highest positions), `UniformPrefix` (minimise the largest gap over `[0, tip]`).
- The policy is chosen per request through a top-level `execution_plan` object on `/v1/chat/completions`
  (`workload.evict_policy` or `workload.topology`), otherwise by the server default (`LAIATH_GDN_SNAPSHOT_POLICY`,
  Geometric unless `recent`). The server-wide default can never be `UniformPrefix`.
- The policy selects only which GDN snapshots stay resident. It does not change KV block eviction or radix node
  eviction, and nothing is stored between requests (no session-level plan state).
- The applied policy is reported per request in `laiath_metrics.features.gdn_snapshot_policy[_src]`.

## 2. Scope

| Item | In this feature | Site |
|---|---|---|
| Request parsing and validation of `execution_plan` | yes, chat completions only | `execution_plan.rs`, `handler.rs` |
| Per-request policy on the prefill capture ladder (cold and radix-replay chunks) | yes | `state.rs` |
| Per-request policy on the decode-start trim | yes, only when an offload store exists | `state.rs` |
| Per-request policy on the legacy single-user Qwen MTP path | yes | `state.rs`, `generate.rs` |
| Decode-time interval capture (`capture_snapshot_if_decode_crossed_interval`) | no policy parameter; not called from `laiath-engine` | `session_cache.rs` |
| Radix node / KV block / GDN chain eviction | no (unchanged) | `laiath-cache/src/radix.rs` |
| Scheduling, priority, pinning, plan registry, receipts | no (accepted and ignored) | section 3 |

## 3. Request surface

Only `/v1/chat/completions` reads `execution_plan` (`handler.rs`; the field is `ChatCompletionRequest.execution_plan`,
`schema.rs`). Wire values are matched exactly and case-sensitively (`execution_plan.rs`):

| Field | Accepted values | Effect |
|---|---|---|
| `workload.evict_policy` | `LRU` -> RECENT, `uniform` -> UNIFORM_PREFIX | selects policy; source `evict_policy` |
| `workload.topology` | `single_agent` -> RECENT, `multi_agent` -> UNIFORM_PREFIX | selects policy only if `evict_policy` is absent or null; source `topology` |
| `workload.agent_type` | `main_agent`, `subagent_leader`, `subagent_follower`, `subagent_independent` | carried to the engine only (admission log); no behaviour |
| every other key (`plan_id`, `lineage`, `placement_hints`, ...) | any JSON | never read |

Resolution (`execution_plan.rs`): a recognised `evict_policy` wins over `topology` when both are present and
disagree. A present but unrecognised `evict_policy` leaves the policy unresolved (server default) even when `topology`
is valid. Neither present: server default.

`RECENT`, `UNIFORM_PREFIX`, `GEOMETRIC` are backend names and are not valid wire values; `lru`, `Uniform`, `RECENT`
are unrecognised (test `internal_names_rejected`, `execution_plan.rs`).

Errors:
- 400 `invalid_request_error` for structural errors: `execution_plan` not an object (including `null`),
  `workload` not an object, or `topology` / `agent_type` / `evict_policy` present but neither string nor null
  (`execution_plan.rs`, `handler.rs`).
- 400 for a status-only request: a plan present with the client's own `messages` empty (`handler.rs`); nothing is
  dispatched. `messages: []` without a plan is not affected.
- 200 for an unrecognised string value of `evict_policy` / `topology`: ignored, logged as `exec_plan_value_ignored`
  (`handler.rs`) and returned as a `laiath_metrics.warnings[]` entry with code `execution_plan_value_ignored`
  and value `{field, value}` (`handler.rs`). An unrecognised `agent_type` is only a `tracing::warn!`
  (`execution_plan.rs`), with no `warnings[]` entry.

Transport: the resolved plan becomes four engine extras, `engine.evict_policy` (`RECENT` | `UNIFORM_PREFIX`),
`engine.evict_policy_src`, `engine.agent_type`, `engine.topology` (`execution_plan.rs`; merged into
`req.extras` at `handler.rs`). Client-supplied extras with those four keys are dropped at deserialization
(`de_client_extras`, `execution_plan.rs`, wired at `schema.rs`), so only a parsed plan can set them.

Scope: per request. A request without `execution_plan` gets the server default even if an earlier turn carried a plan.

## 4. Mechanism

### 4.1 Per-request resolution in the engine

`resolve_gdn_snapshot_policy` (`state.rs`): `engine.evict_policy` of `RECENT` -> Recent, `UNIFORM_PREFIX` ->
UniformPrefix; any other value logs `exec_plan_value_ignored` and gives the server default; absent gives the server
default. Source is `Topology` when `engine.evict_policy_src == "topology"`, otherwise `EvictPolicy`, and `ServerDefault`
when no policy extra was applied. The server default is `snapshot_policy` (`session_cache.rs`): env
`LAIATH_GDN_SNAPSHOT_POLICY` equal to `recent` or `Recent` gives Recent; anything else (including `uniform_prefix`)
gives Geometric. It is read on every request. The CLI flag `--gdn-snapshot-policy` sets that env var only if the
variable is unset (`bin/laiath-api.rs:gdn_snapshot_policy`); its help text lists `geometric` and `recent`.

`RequestSlot.gdn_snapshot_policy` / `_src` are set once at admission (`state.rs`) and used by every
capture and trim site and by the final trace (`state.rs`). Bypass paths with no slot resolve again from
`request.extras` (`state.rs`). Admission logs `exec_plan_admit` (`state.rs`) when the
source is not server default, or an `agent_type`, `topology` or `evict_policy` extra is present.

### 4.2 Capture ladder (`capture_snapshot_at_chunk_end`, `session_cache.rs`)

Called after each prefill chunk with `snap_pos = cur` (honest label: state after `cur` tokens).
- Cold prefill: every chunk end, `state.rs`.
- Radix-hit replay: only when the chunk crosses a 1024-token multiple or is the final chunk, `state.rs`.
- Skipped when DropKV marks the request as non-publishing (`dropkv_publish_allowed`, `state.rs`).
- No-op when the session has no `gdn_state_pool` (non-GDN models: the policy is still resolved and reported but
  nothing consumes it).

Capacity (`session_cache.rs`): `max_boundary_snaps = min(pool.num_slots - 2, boundary_cap,
pool.cache_capacity).max(1)`, where `boundary_cap` = env `LAIATH_GDN_BOUNDARY_CAP` (unset: min(4, cache region / max_concurrent), at least 1; an explicit value wins; N=1 keeps 4, 4 sessions at --max-concurrent 4 with 16 slots get 2). A capture at an
already-held position, or at `session_pos <= prev_pos`, returns without doing anything. When `pending_snapshots.len >=
max_boundary_snaps` one existing snapshot is evicted (its pool ref dropped, log `radix_snapshot_evicted` with `pos`,
`tip`, `cap`, `policy` as lowercase name) and then the new snapshot is captured with `capture_from_buffers_with_evict`
(a capture failure is logged `radix_snapshot_capture_err`, not fatal). The new candidate (the tip) is never the victim.

| Policy | Victim | Site |
|---|---|---|
| Geometric | classify each held position and the new tip into `k = cap` buckets by distance from the tip (`gdn_bucket_of`; bucket `k-1` = tip, each lower bucket doubles the distance threshold); evict the smallest position in the lowest-index bucket that would hold 2 or more | `session_cache.rs` |
| Recent | the lowest held position | |
| UniformPrefix | over the sequence `0, held..., tip`, the element whose removal gives the smallest resulting maximum gap; ties: smallest merged gap, then lowest position (`uniform_evict_one`) | |

DFlash2 reuse anchor (`session_cache.rs`): on a DFlash2-radix server (`dflash2_radix_active` with a draft
sliding window `w > 1`) and `k >= 2`, the largest held position at or below `tip - (w-1)` is never chosen as victim,
in all three policies.

### 4.3 Decode-start trim (`trim_decode_start_gdn_snapshots`, `state.rs`)

At the prefill-to-decode transition the resident list is trimmed to `keep` = env `LAIATH_GDN_DECODE_RESIDENT_CAP`
(default 6) by `trim_resident_snapshots_to` (`session_cache.rs`), which uses the same policy through
`select_snapshot_evictions` (Geometric batch form `select_ladder_evictions`, Recent `select_recent_evictions`,
UniformPrefix `select_uniform_evictions`). It runs only if `state.offload_store` is set (NVMe offload configured) and
a radix tree exists. Each trimmed snapshot is spilled with `RadixTree::spill_gdn_slot` and its resident slot released;
if the spill is declined the snapshot stays resident. With the default capture cap 4 and `keep` 6 the trim is a no-op
unless `LAIATH_GDN_BOUNDARY_CAP` is raised above 6. Log: `gdn_decode_start_trim`.

### 4.4 Legacy single-user Qwen MTP path

`generate_speculative_soa` receives the policy as a parameter (`generate.rs`) and passes it to its three
`capture_snapshot_at_chunk_end` calls (`generate.rs`); the engine resolves it from `request.extras` at
`state.rs`.

### 4.5 Retained sets

Asserted by unit tests (`session_cache.rs` `ladder_tests`, `uniform_worked_table`, `recent_worked_table`
), chunk 4096, cap 4, captures at every multiple of 4096 below the prompt length plus the prompt length:

| Prompt tokens | Policy | Retained after all captures |
|---|---|---|
| 20800 | UniformPrefix | 8192, 12288, 16384, 20800 |
| 44500 | UniformPrefix | 16384, 24576, 36864, 44500 |
| 44500 | Recent | 32768, 36864, 40960, 44500 |

The effect for a follower that forks at a shared prefix of 16400 tokens: UniformPrefix keeps a snapshot at or below the
fork in both prompts (16384); Recent at 44500 keeps none below 32768, so GDN replays from position 0. UNVERIFIED: the
Geometric rows of the older table (no test asserts them).

### 4a. Retention rules (rev R1)

Revision R1 changes how many GDN snapshots a conversation keeps across
turns and which ones. It applies to every policy, the default GEOMETRIC included: with no plan the selection is
GEOMETRIC under the same rules as every other policy.

- **K.** `K` is the TOTAL number of rungs one session's finalized radix entry keeps (history plus the new rungs of
  the turn), chosen by the request's policy. Excess rungs are `dec_ref`'d. `K = min(slots-2, boundary_cap, cache
  region)` (`max_boundary_snaps_for`; boundary cap `LAIATH_GDN_BOUNDARY_CAP`, unset: min(4, cache region / max_concurrent), at least 1; an explicit value wins; N=1 keeps 4, 4 sessions at --max-concurrent 4 with 16 slots get 2). Under offload the cap is the
  slot count (default 12 slots gives K=10). K is per session entry; the slot pool is shared (Q2).
- **Protected rungs.** The tip (highest rung at or below the persist length) is never dropped. When `K >= 2` and
  DFlash2 radix reuse is active with window `w > 1`, the DFlash2 anchor (highest rung at or below `persist - (w-1)`)
  is protected as well. At `K = 1` only the tip is kept.
- **Fork-time seed (D1).** At a warm fork, while `match_result` still holds the entry's `ref_count`, the new
  session's pending list is seeded from the matched entry: positions `0 < p <= matched_len`, including `snap_pos`,
  selected down to K by the same cap function (tip = `snap_pos`), then `inc_ref` only on the kept slots. A rung above
  `matched_len` is never seeded. The old finalize-time union of the matched entry's rungs is deleted, so history no
  longer accumulates beyond K. A stale disk seed is skipped with `gdn_disk_seed_stale` (debug).
- **Rule P (scheduler path).** A chunk-end capture whose position is above the request's persist length is skipped
  before dedup, eviction and allocation, because every reader on that path drops `pos > persist`. Log
  `radix_snapshot_capture_skipped` with `src=chunk_end`. The finalize final-state capture follows the same rule
  (`src=final`). The legacy MTP bypass path is exempt (its capture sites pass no persist cap; its reader keeps rungs up
  to the full prompt).
- **Rule E.** When a capture evicts a victim that is shared (`ref_count > 1`) the victim's `dec_ref` is deferred past
  the allocation; if the allocation fails and nothing else is pending, the victim is restored with no ref change
  (`radix_snapshot_victim_restored`), so a failed capture never loses the only rung.
- **GDN strip scope.** `PrefixNode::is_gdn_strippable` = has an entry, `ref_count == 0`, not pinned, has children
  (`lock_ref` is not read). GDN chain eviction strips such a node even when its KV is locked, so a locked but
  unmatched ancestor can release its GDN slots. The matched entry (held `ref_count > 0`) is never stripped.
- **Warm clamp.** For a warm request `K_warm = max(1, min(K, region / (2 * active_warm)))`, where `active_warm` is the
  number of warm turns in flight (RAII guard, balanced on cancel and error) and `region` the cache capacity. The
  clamp is used only for non-offload servers (it is off under offload, where K stays 10), and logs `gdn_warm_clamp
  {k, k_warm, region, active_warm}` on the first evaluation and once per change. With 16 slots (region 14) K_warm
  is 4; with 8 slots (region 6) it is 3.
- **Offload.** Under offload K counts resident plus disk rungs together (union of positions; a position in both tiers
  counts once). Resident drops `dec_ref`; disk drops go to `release_disk_objects`; the fork retains seeded disk ids
  while `match_result` is held.
- **Log.** Each finalize that stores GDN emits `gdn_entry_finalized {persist, kept=[p,..], k_eff, evicted,
  protected=[p,..]}`; `scenarios/multiturn_retention.py` parses it. The GPU runs check the 30-turn oracle on it.

**Sizing rule (Q5, documentation only, no code).** With N concurrently retained session entries, K rungs each and
`mc` concurrent decode slots, the GDN slot pool must satisfy `slots >= N*K+mc+1` for all entries to keep K rungs.
Below that, many sequential sessions compete for the shared slots and older entries lose rungs under pressure
(reclaimed by GDN chain eviction); raise `--gdn-snapshot-slots` or lower `LAIATH_GDN_BOUNDARY_CAP`.

**DFlash2 residual (Q6, accepted).** With UNIFORM_PREFIX at chunk 512 on DFlash2, a turn still recomputes about 4403
tokens (the V0 baseline is 14848): the DFlash2 residual is the accepted outcome of protecting only the tip and the
anchor under K. It is covered by the local test `cap_keeps_dflash2_anchor` only; no live DFlash2 case exists.

Markers added: `gdn_entry_finalized`, `gdn_warm_clamp`, `radix_snapshot_capture_skipped`,
`radix_snapshot_victim_restored`, `gdn_disk_seed_stale`.

## 5. Interactions

- Radix (`laiath-cache`): the surviving snapshots are drained into the inserted `PrefixEntry.gdn_slot_ids` at finalize;
  `m2_radix_matched_tokens` of a later request is the restored snapshot position.
- NVMe offload: only the decode-start trim depends on it (section 4.3).
- DropKV: a non-publishing request captures no snapshots, so the policy has no effect on it.
- DFlash2: reuse anchor, section 4.2.
- Non-GDN models (Gemma 4): policy is reported, never consumed.

## 6. Config

| Setting | Default | Read at |
|---|---|---|
| `LAIATH_GDN_SNAPSHOT_POLICY` / `--gdn-snapshot-policy` | Geometric; only `recent` / `Recent` changes it | `session_cache.rs`, `bin/laiath-api.rs:gdn_snapshot_policy` |
| `LAIATH_GDN_BOUNDARY_CAP` | unset: min(4, cache region / max_concurrent), at least 1; an explicit value wins (N=1 keeps 4; 4 sessions at --max-concurrent 4 with 16 slots get 2) | `session_cache.rs` |
| `LAIATH_GDN_DECODE_RESIDENT_CAP` | 6 | `state.rs` |
| request `execution_plan.workload.{evict_policy,topology,agent_type}` | absent | `execution_plan.rs` |

## 7. Observability

- Response (`laiath_metrics.features`): `gdn_snapshot_policy` (`GEOMETRIC` | `RECENT` | `UNIFORM_PREFIX`) and
  `gdn_snapshot_policy_src` (`server_default` | `evict_policy` | `topology`), absent when the engine reports 0
  (`laiath-api/src/engine.rs`). Carried by ABI 0.26.0 fields `RFeatureTrace.m1_gdn_snapshot_policy`,
  `m1_gdn_snapshot_policy_src` (`laiath-engine-abi/src/lib.rs`; codes 1/2/3, 0 = not reported;
  `state.rs`). It is the policy the engine applied, not an API echo.
- No plan echo, admission receipt or cache-feedback object in the response; use `features.m2_radix_matched_tokens`,
  `m2_radix_kv_matched_tokens`, `m1_hit_tier`, `m1_state_tier` (`engine.rs`).
- Warning: `laiath_metrics.warnings[].code == "execution_plan_value_ignored"`.
- Logs: `exec_plan_admit`, `exec_plan_value_ignored`, `exec_plan_status_only_refused` (`handler.rs`),
  `radix_snapshot_evicted`, `radix_snapshot_captured`, `radix_snapshot_capture_err`, `gdn_decode_start_trim`.
- No Prometheus counter exists for this feature.

## 8. Limits

- `placement_hints`, `lifecycle_hooks`, `priority`, pin TTL, `fanout_group`, `tenant`, `deadline`, `route`, `input`,
  `generation_config`, `fallback_policy`, `plan_id`, `idempotency_key` are accepted and ignored; there is no plan
  registry, idempotency dedupe or admission receipt. `agent_type` has no behaviour.
- A status-only plan update is refused (400), not applied.
- The policy changes only GDN snapshot retention. Leader-first scheduling, topology inference and cache-feedback
  events are the caller's job.
- Server default cannot be set to UniformPrefix.
- No GPU measurement of the benefit is committed with this doc; the retained sets above are unit-tested, not measured
  end to end.

## 9. Tests

- `laiath-engine-base/src/model/session_cache.rs` `ladder_tests` (ladder, uniform, recent, mixed-policy, cap rows).
- `laiath-engine/src/state.rs` `gdn_policy_tests`: extras resolution and trace codes.
- `laiath-api/src/protocol/openai/execution_plan.rs` unit tests (parse, resolution, `internal_names_rejected`,
  `client_extras_strip_fn`); `laiath-api/src/protocol/openai/schema.rs` (`execution_plan_null_is_structure_error`,
  `execution_plan_client_keys_stripped`).
- `laiath-api/src/engine.rs` feature-trace mapping test.
- `laiath-api/tests/mock_engine_test.rs`: `exec_plan_status_only_400_no_dispatch`,
  `exec_plan_status_only_plan_with_messages_dispatches`, `exec_plan_spec2_example_no_report_keys`,
  `exec_plan_hints_any_shape_accepted`, `exec_plan_unknown_agent_type_log_only`,
  `exec_plan_empty_messages_without_plan_dispatches`.
- `laiath-engine-abi/tests/feature_trace_v026_policy.rs`: ABI layout (append-only fields).
