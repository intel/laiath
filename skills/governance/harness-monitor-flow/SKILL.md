---
name: harness-monitor-flow
description: Regenerate and verify the harness monitor's flow model (skills/governance/harness-monitor/scripts/flow.json) after CLAUDE.md, AGENTS.md, .laiath/workflow.md or .claude/agents/*.md change, or when the monitor page shows a flow drift banner. NOT for run cost analysis (use harness-run-analysis).
---

# Harness monitor flow (S-593)

The monitor page draws the harness workflow (phases, agent spawns, loops) from a data file,
`skills/governance/harness-monitor/scripts/flow.json`. That file is derived from LAIATH markdown; this skill keeps it in sync.
`flow.json` is the single source for nodes, edges and detectors; this skill never copies its tables.
To open the monitor page itself (local server + link), use S-594 `harness-monitor`.
Related: S-591 validation-testset.

## 0. When to use

- A diff touches any source file in section 1.
- The monitor page's drift banner is shown (`flow_verify.py` exits 3).

## 1. Inputs (source files hashed in `flow.json` `sources`)

- `CLAUDE.md`
- `AGENTS.md`
- `.laiath/workflow.md`
- `.claude/agents/*.md`

Paths are relative to the LAIATH checkout (`--laiath`; use `.` from the repo root).

## 2. Procedure

Run from the LAIATH repo root. `HM` = `skills/governance/harness-monitor`.

1. `python HM/scripts/flow_verify.py --laiath .`. Exit 0 = in sync, stop. Exit 3 = drift; it prints
   `MISSING-FILE <file>`, `MISSING-ANCHOR <file>: <quote>` and `CHANGED <file>` lines.
2. For `MISSING-FILE` (the md was moved, renamed or deleted; printed once per file instead of its MISSING-ANCHOR / CHANGED
   lines), find where the md moved (or confirm it was removed) and re-point or drop every anchor whose `file` is that
   path; step 3 then refreshes `sources`. For each `MISSING-ANCHOR` / `CHANGED`, re-read the changed md section and update the node, edge or detector in `flow.json`.
   Rules: one node per agent spawn kind or main-run tool step named by the md; loops are groups; detectors are ordered
   most-specific-first; every node and edge keeps >= 1 verbatim anchor (`{file, quote}` copied from the md).
3. `python HM/scripts/flow_verify.py --laiath . --write-hashes` (refreshes `sources`).
4. `python -m pytest HM/tests/test_harness_monitor_flow.py -q` must be green.

Act on a drift banner only when `drift_kind` is `stale`. For `skew` / `undecided` do not re-sync from an older tree.

## 3. Schema summary (`harness-monitor-flow/v1`, plan section 4.2)

Top level: `schema`, `sources{path: sha256}`, `nodes[]`, `edges[]`, `counters`.
`flows.<name>` holds an alternative flow (nodes/edges, same schema) selected per task by `task.json meta.workflow`; its anchors are not drift-verified at runtime (a test checks them); their files are in `flow_verify.SOURCES`, so they are hashed. `flows.lite` is a subset view: `keep` (main node ids), `pos` (`{id: [x, y]}`), `relabel`, and its own `edges`; the view's edges are its own plus the main edges between kept nodes, selected for a `feature-lite` task or a `debug` task with a DL testset (`collect.task_flow_view`).
Node: `id, label, group, optional, x, y, detect[], pass_re?, anchors[]` (`pass_re: "exit 0"`, used by the `smoke`, `full` and `tier2` nodes (labels Tier 0 / Tier 1 / Tier 2; the ids are internal keys): the act failed when its matched Bash call is_error or prints a `<case> FAIL exit=<n>` line, or, for a runner, when that call or a later call of the same runner before its next chained stage prints a sweep-table FAIL row `<case> tier0|tier1|tier2 <machine> FAIL <secs> ` (a legacy row says `smoke|full`) (a `sleep; tail` poll of a nohup sweep); a later poll's own exit status never fails the act; a Bash call that never executed (permission or hook denial, user rejection, tool error: an is_error result not starting with "Exit code ") is no failed run; the act is judged on the first matching call that ran), `also?` (node ids: a non-MAIN act on this node also yields one act on each listed node whose runner/MAIN `bash_re` matches a later Bash call of the same agent; the chained search skips never-executed calls; t = that call's time).
Detector: `agent` (type or `MAIN`), `order`, `prompt_re?`, `exclude_re?`, `bash_re?`, `after?`, `unless_later?`, `unless_bash_re?` (regex, `re.M`: the detector does not match when an executed (not `is_error`) MAIN Bash call matching it lies strictly between the `after` node's latest act and the call; requires `after`; used for `git commit` on the fix_plan_review copies and the fix_implement review window, D47e)
(node ids; no match when one of them last started after the `after` node's last start; dbg_code_gate is the code gate on the uncommitted fix: it needs Fix-verify evidence (`evidence: {any: [dbg_fix_verify], since: dbg_debug | fix_implement}`), comes before the regression sweep (`dbg_rerun_stale`) and the commit, and lists `smoke` so a check review sent with smoke after a debug is the Code review, not the code gate), `evidence?` (`{"any": [node ids], "since": node id}`: the call maps only when a listed node has an act after the `since` node's latest act (session start when none) and before the call). `pinned?` (`{"bash_re", "reset_re"}`: the call maps only while the newest MAIN Bash call before it (that ran, any exit status) matching either regex matched `bash_re` last; dbg_code_gate's pin detector: a `git commit-tree` pin not yet followed by a `git commit` makes a `CHECK-MODE: review` the code gate without Fix-verify evidence, e.g. when debug ran the fix proof itself). The order-9 `code_review` detector (`after: build_ult`, `unless_later` a review, tier run, fix-verify, fix brief or promote) takes the first `CHECK-MODE: review` after a main-line Build+ULT as the Code review, ahead of the order-10 `dbg_code_gate` detectors (a gate prompt or a working-tree review is excluded).
Node also: `fail_re?` (regex, `re.M`: the act failed when it matches the act's final report; used by `dbg_debug`, whose regex never matches a report that names `TESTSET-WRONG`: that report is a hand-off to Re-plan, not a failure), `needs_testset?` (bool, D32: with no test set and no acts the node is `unobserved`), `external?` (`"user"` / `"main"`: an outside node; no detectors, never acts). Detector also: `replan?` (FIX27 Contract 7: a `plan` agent whose plan.md write hits a task an earlier `plan` agent of the run designed, or whose first plan.md touch is an Edit / `>>` append).
Detector also: `loop_origin_not?` (list of node ids: no match when the newest act of the `after` node carries one of them as its loop origin; keeps a stage re-dispatched after a debug that left from the main-row Build+ULT on `build_ult`, not `dbg_build_ult`). Node `also_after.or_after?` (list of node ids: a spawn that made no code edit still chains its `also` stages from its first call when one of those nodes has a finished act after this node's previous act and before the spawn; a fresh `debug` spawn after the loop Build+ULT).
`x`, `y` are integer grid units (the page scales them by GX=156, GY=95).
The main row (grid x 0..11) has Build+ULT (optional, shown skipped when a run has no stage) between Implement and Code review, and the sweep tiers Tier 0 / Tier 1 / Tier 2 at x 7 / 8 / 9 before Result review (x 10) and Finish (x 11). The debug loop is ONE row (group `debug`, y=2, x=2..10: Debug, Re-plan, Re-plan review, Implement Fix, Build+ULT (`dbg_build_ult`, the loop stage after a fix), Fix-verify, Code gate, Regression sweep, Promote + commit) under the main row; the empty row between them is the lane band. `renderFlow` routes edges by geometry only, not by kind: (1) a down edge (source row above target row) goes orthogonally through one lane per target in the band, the lowest lane 12 px above the Main entry lane, edges with a shared source or target merge into one bus; (2) an up edge (the seven `dbg_promote_commit` returns, one visual line) leaves the source's right side, rises on one riser right of every box and runs left on a lane above the top row (caption "back to origin") into its target (the two re-plan returns `fix_plan` / `fix_plan_review` -> `implement` start at the source's bottom centre, run on an under-lane 12 px below the loop row's arc room, then up a riser just outside the return bus and over the top into Implement's top); (3) a same-row edge spanning more than 1.5 grid units is a quadratic arc whose depth grows with the span, forward above the row, backward below. Idle edges are drawn first, lit ones last. `test_harness_monitor_loopdraw.py` measures crossings and box entries on the static flow.
Edge: `from, to, kind, label, from_re?, anchors[]` (`from_re`: the edge carries only source runs whose handback matches it, e.g. `NOT-MINE: FAIL`). Edge also: `from_verdict?` (list of verdict strings the source act's verdict must be one of), `same_re?` (regex: the edge carries source act y only when a `same_re` match in `final(y)` also occurs in the target act's prompt), `immediate?` (bool: the edge carries y only when no act of a node other than y's own started between y's start and x's start; no flow.json edge uses it since Round 5d, still supported by flow_state `carries()`), `no_bypass?` (bool: `compute`'s synthetic bypass never runs through this in-edge; the edge still counts by its `kind`; used on fix_plan_review -> fix_implement, D47a'). `parallel_s?` (int seconds, `next` edges only: a source act that started up to that many seconds AFTER the target act still carries it, as when Main dispatches both in one turn; used on code_review -> smoke, the check review sent in parallel with the tier0 sweep). `same_re` and `immediate` are checked only on the edge into x's own node, never on bypass hops. Edge `kind` in flow.json: `next`, `fail`, `return`, `talk`; `bypass` and `entry` are synthesised by flow_state and never written in flow.json.
Counters: `plan_review_fail` (genuine plan-review failures, not L2-RT spawns), `code_review_fail`, `result_review_fail`.

## 4. Pitfalls

- First-match order: all detectors are sorted globally by their `order` key (not node list order; flow_state.py), and each
  agent/Bash call goes to the first detector that matches. Give specific detectors (e.g. a `prompt_re` for a review mode)
  a lower `order` than generic ones of the same agent type.
- Loop-only nodes (a re-spawn of the same agent type) need `after: <node id>` or they steal the first spawn.
- MAIN steps have no transcript agent; detect them with `bash_re` on main's Bash calls.
- `bash_re` is searched with `re.M` in the command after flow_state `_cmd_text` (continuations joined, quoted
  newlines folded, heredoc bodies dropped); anchor it to a command start (`(?:^|[;&|(])\s*`) so a flag named in a
  `cat <<EOF` brief or an `echo '...'` does not count as a run.
- Do not edit anchors to make verify pass; the quote must exist verbatim in the md.
- Known gap: an `executor` spawn is not credited by the monitor's runner attribution.
- Base-commit runs (`--at-base`, `probe`) belong to plan_review (fix_plan_review after a fix_plan re-plan); never let a debug-group detector match them,
  with one exception: a runner after a debug whose prompt names a debug-graph file (`debug-graph(-N).json`) runs that debug's
  experiments, so its `run <task> <id> --at-base` is dbg_fix_verify. The plan_review / fix_plan_review runner detectors
  `exclude_re` such prompts and sweep prompts (`--tier tier0|tier1|tier2`, legacy `--tier` smoke|full, `--remaining`, `--stale`: a probe-then-tier0 runner is
  Tier 0 once its sweep runs; a probe-only one maps to no node) (external run #60).
  The probe alternative counts a line only when no probe refusal token (a stale probe key, `no-probe-record`)
  comes before the probe command on that line, so a single-case runner's `stale-probe-key` fallback sentence is not
  Plan review, while a line that starts with the probe command always is (external run #67).
- Scope review (red-team `scope` DEMAND ids, plan items vs prd.md) lives in plan_review (fix_plan_review after a fix_plan re-plan); a HIGH `scope` DEMAND counts as a plan-review failure.
