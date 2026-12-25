---
feature_id: kv-lifecycle-placement-hints
feature_name: KV Lifecycle Placement Hints (execution_plan.placement_hints)
status: IN_PROGRESS
last_reviewed: 2026-10-28
lifecycle: CANONICAL
authority_policy: GOLDEN_REF
harness_env_candidate: false
type: feature_spec
---

# Feature: KV Lifecycle Placement Hints

The backend consumes `execution_plan.placement_hints` on `/v1/chat/completions` and turns each hint into a
per-plan retention tier on the radix KV and GDN snapshot entries of that plan. The client that produces the hints is out of this repo; this feature is backend only. Paths are under `laiath/crates/`.

Feature: `radix-attention`, Feature: `session-management-api`, Feature: `radix-nvme-offload`,
Feature: `hierarchical-kv`. ADR: `docs/architecture/adr-host-kv-tier.md`. Design rationale:
`docs/architecture/session-aware-cache-lifecycle.md`.

## 1. Impact on Inference

```yaml
impact:
  - wl_id: WL-04
    model: Qwen3.6-35B-A3B
    quant: Q4_K_M
    direction: neutral
    magnitude: null
    roofline_ref: null
    confidence: unknown
```

A request that carries no hint takes exactly today's path (no plan binding, no reference, no pin, no budget
call), so throughput and latency are unchanged; the no-hint path is unchanged. A hinted request changes only
which radix entries survive pool pressure. Higher tiers keep a plan's KV and GDN snapshots matched across
tool waits and sibling-agent fan-in, so a later turn reuses the prefix instead of re-prefilling it. Lower
tiers release a finished plan's entries at once, which frees pool blocks for other requests earlier than LRU
would.

## 2. Exposed Metrics

No `laiath_*` Prometheus metric is declared because the feature surfaces its state in the per-response
`laiath_metrics.features` JSON object instead:

- `hint_tier_requested`, `hint_tier_applied` (0-3; 255 = no hint), `hint_p3_degraded_total` (process-wide
  monotonic counter), `pin_budget_bytes`, `pinned_bytes`. All are always serialized.
  `pin_budget_bytes` / `pinned_bytes` on a request with no plan hint are read best-effort and report 0 when the
  engine coordinator is busy, so judge them only from a hinted request or the `plan_hint` verb report.
- Structured log events: `placement_hint_p3_degraded` (warn), `alloc_blocked_by_pins` (warn),
  `placement_hint_no_plan_id` (warn), `placement_hint_object_class_ignored` (warn),
  `placement_hint_unknown_plan` (info; no longer emitted for amends).
- An amend for an expired or p0-released plan also replies `applied:"pending"`: the hint is parked
  and ends up evicted (harmless).
- Known limitation: if several requests of the same plan are queued concurrently, the pending-hint
  table keeps the last write per `plan_id`, so an older hint can override a newer amend. Not fixed
  in code, since requests per plan are serialized in observed use.

## 3. Tier mapping

Hint fields: `action` (prefetch|retain|pin|share|evict|bypass), `priority` 0-3, `ttl_ms`, `share_scope`
(SESSION|GLOBAL). Priority selects the tier; `action=evict` forces p=0. Defaults: priority 1 (0 when
`action=evict`), `ttl_ms` 0, `share_scope` GLOBAL. An unknown action or out-of-range priority ignores that hint
with a warning and the request is still served. When a plan lists several hints, only `object_class`
`kv_prefix` or absent count and the last valid one applies. `ttl_ms` is parsed and logged only: no tier uses
it. `share_scope` is parsed and logged; GLOBAL and SESSION behave the same because radix is content-addressed.

| tier | hint | KV leaf eviction | GDN chain / strip | delete / SSD | budget |
|---|---|---|---|---|---|
| p0 | evict or priority 0 | plan's references released; a node with no other holder is freed now | snapshot stripped now when the node keeps children | n/a | releases the p3 charge |
| p1 | default | `PRIO_NORMAL`, plain LRU | plain | allowed | none |
| p2 | priority 2 | `PRIO_HIGH` on every path node, last-resort class, no depth gate | last-resort class | allowed only as last resort | none |
| p3 | priority 3 | pinned (`PIN_GPU_RESIDENT`), no TTL, never a candidate | never stripped | delete vetoed; GPU to host allowed; host to SSD only as last resort | charged per node |

## 4. plan_id binding

Hints apply only with `execution_plan.plan_id`; a hint without it is ignored with one warning. Each plan_id
holds one reference on the token path of every request it served (bound at finalize). A later request reusing
the plan_id with new hints re-applies the new tier up or down to every bound path (acquire the new refs first,
then release the old). p3 bindings never expire; p0 ends the binding. p1/p2 bindings expire after the idle
session TTL; the registry holds at most 4096 plans. Extras: `engine.plan_id`, `engine.hint_tier`,
`engine.hint_scope`, stripped from client extras.

## 5. Pin budget, degrade, failure modes

- One budget shared by hint pins and admin pins: `budget = pct x (GPU KV pool bytes + GPU GDN snapshot pool
  bytes + host KV store capacity bytes)`; SSD is excluded. It is configured before the first hint pin.
- Env `LAIATH_PIN_BUDGET_PCT`: integer 1-90, default 30. The default is sized from tc_f5_b01 prompt sizes.
- The charge is incremental per path node (the shared prefix is counted once); a node already pinned adds 0.
- Degrade: an over-budget p3 hint, or a p3 hint on a path with a node that cannot be pinned (for example its
  KV was demoted to disk), rolls back its new refs and applies p2 to the whole path instead, never
  partially. The warn log carries `reason` = `over_budget` or `not_resident`. It is visible:
  `placement_hint_p3_degraded` warn log, `hint_tier_applied` = 2 against
  `hint_tier_requested` = 3, and the `hint_p3_degraded_total` counter. A later p3 update retries.
- Two failure modes stay distinct: budget exceeded (policy cap, degrade to p2, request served) versus
  hierarchy exhausted with only p3 left (no eviction candidate; the allocation fails through its existing
  error path and an `alloc_blocked_by_pins` warn names the cause).

## 6. p2 GDN protection

KV leaf eviction orders candidates `(protected_class, immune, score, session_ref)` with p2 as the protected
class. The GDN chain sweep has two phases: phase 1 skips p2 nodes; if no winner is found, phase 2 repeats
with protection off so the lowest-LRU p2 goes and progress is kept. Internal GDN strips apply the same check.

## 7. p0 release

`release_path_refs` walks the path leaf to root and drops this plan's references. A node is freed now only
when no other holder remains (other session references, p2/p3 references, admin pin, running request). A
follower p0 never touches the leader's p3 references; a node used by a running request is kept and goes
through ordinary LRU later. This frees, it does not demote to host.

## 8. Empty-messages update

`messages: []` with `execution_plan {plan_id, placement_hints}` applies the hints through the `plan_hint`
cache-control verb and answers 200 with one empty assistant message and zero usage; no generation
runs. An unknown plan_id is a logged no-op success. No plan_id keeps today's 400
`exec_plan_status_only_refused`.

## 9. Interaction with 10-19 (evict_policy / GDN snapshot retention)

10-19 chooses which snapshot positions are kept inside one GDN entry; this feature chooses which entries
survive pool pressure. The selector is unchanged. The shared code is `evict_one_gdn_from_chain`, which gains
the p2 class check.

## 10. Dependencies and Cross-Feature Impact

```yaml
impacts:
  - feature_id: session-management-api
    kind: reshapes
    reason: "admin pin_session now shares the hint pin budget: 30 % of GPU KV + GDN pool + host store instead of 10 % of GPU KV pool"
    coverage_added: "laiath/crates/laiath-engine/src/cache_session_verbs.rs::pin_budget_base_and_pct_rows"
  - feature_id: radix-attention
    kind: co-activates
    reason: "hint tiers add a protected class to radix victim selection and a no-depth-gate p2/p3 immunity"
    coverage_added: "laiath/crates/laiath-cache/src/radix.rs::kv_p2_last_resort_class"
```

## 11. Markers and tests

```yaml
markers:
  - name: placement_hint_p3_degraded
    regex: "placement_hint_p3_degraded"
    emitted_by: plan_hints verbs on a p3 degrade (unit test p3_over_budget_degrades_whole_path)
    log_artifact: server log
  - name: alloc_blocked_by_pins
    regex: "alloc_blocked_by_pins"
    emitted_by: radix unit test (only pinned nodes left)
    log_artifact: cargo test output
```

Covering tests: `laiath/crates/laiath-cache/src/radix.rs` `mod tests` (placement-hint rows),
`laiath/crates/laiath-engine/src/plan_hints.rs` tests, `laiath/crates/laiath-engine/src/cache_session_verbs.rs`
`plan_hints_tests`, `laiath/crates/laiath-api/src/protocol/openai/execution_plan.rs` tests, and
`laiath/crates/laiath-engine-abi/tests/feature_trace_v028_hints.rs`.

## 12. Status and follow-ups

- Status: IN_PROGRESS (implementation pending validation).
- Known gaps: `share_scope` SESSION isolation (parsed, behaves as GLOBAL).

```yaml
correctness_claims: []
# no claims declared yet
```
