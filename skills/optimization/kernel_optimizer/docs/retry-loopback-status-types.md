# Fixed status types per agent (input for retry/loop-back design)

**Update: the retry/loop-back script described as a gap below has been
implemented** — the live implementation is the Design Loop in
`workflow/kernel_optimizer.workflow.js` (design/impl/verify edges, see
`docs/design-loop-tree-search.md`). It supersedes the two loop-back edges
this doc originally catalogued (`verify_agent` → `director_agent` /
`benchmark_agent`, from the old "relationships between agents" diagram): the corrected
design routes **all** loop-backs
(`impl_agent`'s build exhaustion, `verify_agent`'s correctness/perf failure)
to **`design_agent` only**, never back to `director_agent` or
`benchmark_agent`. The rest of this document is kept as a historical
snapshot of the gaps as they stood before that redesign; see the "Gaps"
section below for which are now closed.

Snapshot of every schema-forced enum/boolean each agent currently returns
that a fixed retry/loop-back script could branch on, plus what's still
missing before that script can actually be written. Source of truth for the
schemas themselves is `kernel_optimizer.workflow.js` (mirrors
`workflow/contracts/*.schema.json`).

## Per-agent status fields

| Agent | Field | Values | Currently branched on by the driver? |
|---|---|---|---|
| `director_agent` | `verdict` | `accept \| refuse` | Yes — `refuse` returns `final_status: "refused"` immediately (hard stop, no loop-back edge) |
| `director_agent` | `checks.kernel_combination_valid` / `.tolerance_well_formed` / `.io_buffers_present` / `.platform_supported` | `boolean` | No — informational only, folded into `verdict` by the agent itself |
| `director_agent` | `hw_benchmark.matches_declared_platform` | `boolean` | No |
| `benchmark_agent` | `reproduced` | `boolean` | No — passed forward as `reproduced_baseline` to `verify_agent`; nothing gates on it yet |
| `benchmark_agent` | `baseline_kind` | `existing_kernel \| reference_impl \| fallback_slow_path` | No |
| `benchmark_agent` | `functional.ran` / `.output_matches_buffers` | `boolean` | No |
| `impl_agent` | *(none)* | — | N/A — no verdict/status field exists; extraction is assumed to always succeed |
| `impl_agent` | `ult.harness.status` | free-text (currently only ever `"not_designed"`) | No |
| `verify_agent` | `dummy` | `boolean` (not `const` — reserved for a real implementation to flip it) | No |
| `verify_agent` | `verified` | `boolean` | **Yes — the only real gate**: `integration_agent` Step 1 only proceeds to build/wiring if `true`. |
| `verify_agent` | `loop_back.requested` | `boolean` | Yes — driver checks it and would return `final_status: "loop_back_requested"`, but the stub always reports `false`, so this path has never actually fired |
| `verify_agent` | `loop_back.target` | free string or `null` — **not an enum** | No — driver only logs it, does not jump anywhere |
| `verify_agent` | `loop_back.reason` | free string or `null` | No |
| `integration_agent` | `status` | `integrated \| rejected \| flagged` | This is the workflow's terminal return value (`final_status`), but nothing loops back on `rejected`/`flagged` today — the run just ends |
| `integration_agent` | `verification.correctness` | `pass \| fail \| not_run` | No |
| `integration_agent` | `verification.ab_test` | `pass \| fail \| n/a` | No |

## Documented (but unimplemented) loop-back edges

Per the original design plan's agent-relationship diagram (the plan doc itself is retired; the agents are described in `README.md` § Agents):

```
verify agent ──── environment-state issue ────► input check agent
verify agent ──── A/B test ────────► input reproducer agent
```

Both edges are wired at the driver level (`kernel_optimizer.workflow.js`
checks `verify.meta.loop_back.requested` and logs the target) but never
actually re-enters an earlier phase — the driver has no loop construct
around Director / Benchmark / Design Track today, and
`loop_back.target` is a free string, not a fixed enum of valid jump
targets.

## Gaps to resolve before designing the retry/loop-back script

1. **CLOSED.** `loop_back.target` is now a closed enum,
   `"design_agent" | null` — narrower than originally proposed. The
   corrected design (see the note at the top of this doc) never routes back
   to `director_agent` or `benchmark_agent`; both `impl_agent`'s
   build-exhaustion loop-back and `verify_agent`'s correctness/perf
   loop-back target `design_agent` only.
2. **CLOSED.** The attempt/retry counter is now driver-enforced: a
   `while (attempt < budget.attempts)` loop in
   `workflow/kernel_optimizer.workflow.js` around
   `design_agent -> impl_agent -> verify_agent`, reading
   `INPUT_CONTRACT.meta.budget.attempts` (default 5). `impl_agent` also
   enforces its own internal, separate 10-attempt build-retry budget nested
   inside each outer attempt. (Since superseded: the driver's default budget
   is 10, and impl's internal budget is the driver-passed
   `impl_internal_budget` — 40 normally, 10 in lite mode; see
   `docs/design-loop-tree-search.md`.)
3. **STILL OPEN, deprioritized.** `director_agent`'s `refuse` has no
   loop-back path — still a hard stop (`final_status: "refused"`). Not
   addressed this pass.
4. **CLOSED.** `impl_agent` now has a `build` block
   (`status: "pass" | "fail_compile" | "fail_grf_spill" | "fail_other"`,
   `attempts`, `loop_back: {requested, target, reason}`) — it signals build
   failure and routes back to `design_agent` after exhausting its internal
   attempt budget (then 10; now `impl_internal_budget`, 40 / 10 in lite
   mode), rather than assuming extraction/build always succeeds.
5. **STILL OPEN, deprioritized.** `integration_agent`'s `rejected`/`flagged`
   are still dead ends — no edge sends a rejected/flagged candidate back to
   `design_agent`/`impl_agent` for another attempt. Not addressed this pass.

## Current milestone (ahead of retry/loop-back work)

Before building the retry/loop-back script, the goal is one clean,
zero-failure pass through every phase with the pass-by-default
`verify_agent` stub, ending in a **real** `integration_agent` build +
`run-case-local` pass and an actual `git commit` inside the LAIATH tree
(`status: "integrated"`, `pipeline.applied: true`, a real `pipeline.commit`).
Retry/loop-back logic is designed against that already-working straight-
line path, not before it exists.
