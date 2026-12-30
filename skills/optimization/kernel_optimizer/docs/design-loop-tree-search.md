# Design Loop tree-search memory + configurable strategy

This documents the rework of the Design Loop's search memory from a flat
attempts log to a **tree**, plus a configurable stop condition and free-text
hints — replacing the earlier flat-attempts-log design for
`workflow/.memory/<kernel.name>/`. The old flat `attempts.jsonl` format is
superseded by everything below; the retry-loop *edges*
(`impl_agent`/`verify_agent` → `design_agent` only) are unchanged.

## Why

The first RMSNorm pilot stopped at the very first attempt that cleared
`>=1.1x`
(1.26x, attempt 2/2) — the only strategy the workflow had. Manual roofline
analysis showed that 1.26x is only ~15% of this box's peak memory bandwidth
for a kernel that's purely memory-bound with large, row-aligned block
access — there was no reason to believe 1.26x was anywhere near the ceiling.
This rework lets a run spend a real attempt budget (e.g. 16) hunting for a
much better candidate instead of stopping at the floor, while keeping the
same fixed-workflow, schema-forced-JSON architecture as the rest of this
project.

## The search is a tree, not a flat list

Every Design Loop attempt builds on top of one specific earlier attempt —
its **base node** — not necessarily the most recent one. `design_agent`
picks the base node itself each attempt, normally the current best
`accepted` node, but may backtrack to an ancestor when a direction keeps
failing. There is deliberately **no fixed numeric rule** for when to
backtrack (e.g. "3 failures → back off") — this is left entirely to
`design_agent`'s own judgment:

- A small tweak that already showed improvement (bigger tile, one more
  fused op, a modest thread-count change) usually does **not** warrant
  backtracking — keep refining that branch.
- A large structural/architectural choice that failed (whether to use DPAS,
  which grouping/tiling architecture, a sweep that came back with no config
  clearing the bar) is a much stronger signal to try a genuinely different
  direction, possibly from further back than the immediate parent.

An attempt is only **accepted** into the tree (i.e. other attempts may
branch from it going forward) if it measurably improves on its own base's
performance. A rejected/no-improvement attempt is still recorded as a node,
but as a **leaf** — nothing branches from it.

## Two distinct speedup numbers per node

- `speedup_over_original_baseline` — always `REPRODUCED_BASELINE.perf.latency_ms
  / optimized_ms`, computed directly, never a compounded chain of ratios.
  Drives `target_speedup`/`verified` and the driver's final best-of-budget
  pick. This is the number that matters to the outside world.
- `speedup_over_base` — `parent_node.optimized_ms / this_node.optimized_ms`,
  purely local. Drives `accepted` (tree-growth) only:
  `accepted = correctness.passed && speedup_over_base >= 1.01` (at least a
  real 1% improvement over the base node — GPU clock is locked for
  measurement stability, so 1% is a real signal, not timing jitter).

## Two node types

- `"fixed"` — one concrete kernel. The default, and most attempts.
- `"sweep"` — `design_agent` names which parameters are worth tuning (e.g.
  workgroup size, elements-per-workgroup) via `tunable_params`, but never
  the actual value grid. `impl_agent` writes a genuinely parameterized
  kernel exposing those knobs (`tunable_interface`). `verify_agent` alone
  decides the grid, builds+tests every config for correctness and perf, and
  reports every config in `sweep_results` plus the best correctness-passing
  config as `best_config` — the node's own `correctness`/`perf`/`accepted`/
  `workflow_target_met`/`verified` are always derived from `best_config`
  alone, so downstream logic treats a sweep node exactly like a fixed one.
  A sweep costs 2x a fixed attempt's budget (below).

## Design/verify are fully decoupled

`design_agent` only ever reasons about design/architecture/direction and the
*outcome numbers* other nodes already measured (`accepted`,
`speedup_over_original_baseline`). It never reads or reasons about *how*
`verify_agent` measures anything — timing method, iteration counts, which
sweep grid to use. That is entirely `verify_agent`'s own decision every
time, connected to `design_agent` only through the schema (`tunable_params`
in, `sweep_results`/`best_config` out).

## Roofline ROI (report + design selection strategy; never effort reduction)

`workflow/tools/roofline_calc.py` (see `skills/roofline/SKILL.md`) now also
emits a `kernel_roofline_roi: {category, low_min_pct, mid_min_pct}` object into
`<TRACE_DIR>/roofline.json`, classifying how much realistic headroom this
kernel/run has left from two ratios: how mem-bound-vs-compute-bound the
roofline itself is, and (when compute-bound) how imbalanced the XMX/XVE
compute paths are relative to each other. Separately, `verify_agent` computes
a dynamic per-node `verify.perf.roofline_pct = roofline_ms / optimized_ms *
100`, then derives this node's own `verify.perf.kernel_roofline_roi =
{category, low_min_pct, mid_min_pct, tier}` (`tier` is `"low"`/`"mid"`/`"high"`
from that `roofline_pct` against `roofline.json`'s thresholds, the rest copied
verbatim) — both persisted into the node's own file so its ROI standing is
self-contained without re-reading `roofline.json` later. Named
`kernel_roofline_roi` (not just `roi`) to keep it distinct from the unrelated,
per-run `search_phase` concept (`early`/`mid`/`late`, driven by
`budget_used`/`max_budget`) that `design_agent` self-reports on every
`design_result` — `kernel_roofline_roi` is a static fact about this kernel's
own roofline headroom, `search_phase` is about how far into its budget the run
currently is. Note `tier` encodes ROI *potential*, not achievement: `"low"`
means the node is already near the roofline ceiling (little further ROI
available); `"high"` means lots of realistic headroom remains. This tells a
human reading `report.html` whether a given node's measured performance is
already "low ROI" (near the ceiling, more effort here is unlikely to pay off),
"mid," or "high" (real headroom left).

**This ROI signal is now surfaced to `design_agent` for base-node selection
strategy — never for effort reduction.** `generate_report.py` reads a node's
own persisted `verify.perf.kernel_roofline_roi.tier` when present (falling
back to recomputing from `roofline.json` + `roofline_pct` for older runs
predating this field) for a human. `design_agent` MAY read
`<TRACE_DIR>/roofline.json` and the per-node
`verify.perf.roofline_pct`/`kernel_roofline_roi` fields (the driver hands it
the best node's `tier` every attempt as `roi_guard.best_tier`), for the
tiered base-selection strategy and the dead-on-best cap — see the "Dead-on-best
cap" section below and `workflow/roles/design_agent.md`'s "Roofline access +
the dead-on-best hard guard". The full-effort rule is unchanged and
unconditional: the attempt budget is the only thing that should make the
search less aggressive, never the model's own sense of diminishing returns —
roofline data steers *where* attempts are spent, never *how hard* each one
is. `impl_agent` gets `bound`/`roofline_ms` only (never the ROI
classification, never raw `hw_profile` — its only profile window is
`DESIGN_RESULT.profiling_summary`). Separately, `tier` also drives a
deterministic, driver-side proportional cap on ledger follow-up budget —
see the ledger section below.

### Latency floor (5 us per serialized grid-wide sync)

The ROI table alone mislabels tiny kernels: a 0.25 us roofline run at 5 us
reads 5% and lands in "high ROI" although launch and drain are all that is
left. `roofline_calc.py` therefore applies a latency floor
(`LATENCY_FLOOR_US_PER_SYNC = 5`, every platform so far):
`floor_ms = 5 us x serialized grid-wide syncs` (launches on the critical path
plus all-work-group barriers). director_agent estimates the syncs of the
contract (`--sync-stages N`: 1 for a single op, the dependency levels needing a
grid-wide sync for a module; default `len(kernel.stages)` or 1), and
`kernel_roofline_roi` keeps the table values (`table_category`,
`table_low_min_pct`, `table_mid_min_pct`) while `low_min_pct` / `mid_min_pct`
drop to the floor when the floor is above the table's low-ROI latency
(equivalently: low iff `optimized_ms <= max(roofline_ms x 100 / table_low,
floor_ms)`). A roofline under the floor gets `category: "latency_floor"`.
verify_agent computes each node's tier with `roofline_calc.py --tier ...
--sync-count S` (S = that node's real syncs) and the floor uses
`min(estimate, S)`: a math-equivalent restructuring that removes a sync lowers
its own floor, so the floor never caps design innovation, and extra syncs never
make the target easier. Everything downstream of `tier` (design's tiered base
choice, `roi_guard`, the ledger cap) is unchanged; nothing stops on it.

## Backtrack nudge (`MAX_NO_IMPROVE`, default 6)

Additive to the judgment-based backtracking design above, **not a
contradiction of it** — there is still no *hard* numeric rule forcing a
backtrack. The driver now tracks `consecutiveNoImprove`: a plain counter of
Design Loop iterations since the last node that was `verify.accepted ===
true`, incremented on every other outcome (including 0-cost build/harness
failures), reset to 0 on any accepted node. This is passed to `design_agent`
every iteration as `search_progress: {consecutive_no_improve,
max_no_improve}` (`max_no_improve` defaults to 6, overridable via
`INPUT_CONTRACT.meta.max_no_improve`).

Once `consecutive_no_improve >= max_no_improve`, `design_agent` is nudged
(not forced) to explicitly weigh whether the current branch's *shape* is
wrong rather than just under-tuned, and to consider backtracking to a much
earlier ancestor — especially one right before a major structural decision —
using its own knowledge of the matching kernel skills. It remains entirely
`design_agent`'s call; a long non-improving streak on a branch it still
believes in is a valid reason to keep refining it, if it says so. **How the
nudge composes with the dead-on-best cap:** the nudge counts *global*
no-accepted rounds; the cap counts *consecutive* attempts on the best node —
two different counters that can be out of sync (e.g. streak=2 while
`consecutive_no_improve`=7). When the cap binds (streak >= 3), the best node
is off-limits and the nudge's backtrack pressure has full freedom; below the
cap, the nudge tells `design_agent` what to change in its attack on the best
node (a `macro` attack after failed micro tweaks), never forcing a departure
— below the cap, sticking with the best node is a preference, never a
mandate.

## Dead-on-best cap (driver-enforced — a cap, not a floor)

A deterministic, driver-side anti-stagnation rule (same trust boundary as
`envDriftCheck`/`checkRooflineCeiling`; never agent judgment): the current
best accepted node (highest `speedup_over_original_baseline` among
`accepted: true` nodes in `attemptsHistory`) may be used as `base_node_id`
for at most `BEST_DEAD_ATTEMPTS` (3) **consecutive** attempts. Once the
streak reaches the cap, `base_node_id` MUST be a different node — an earlier
ancestor, the best node's own child, or a ledger entry. The streak counts
backwards from the end of `attemptsHistory` and breaks the moment any attempt
picks a different base, so returning to the best node resets the count (up to
3 fresh attempts before the cap re-binds). There is no minimum: below the
cap, staying on the best node is `design_agent`'s tiered preference (ROI
`high` leans that way; `mid`/`low` lean toward diversifying earlier) — never
a requirement.

**Enforcement model (design selects, driver audits):** `design_agent` picks
`base_node_id` itself every attempt, informed by the `roi_guard` context the
driver passes in its inputs (`best_node_id`, `best_tier`,
`best_base_attempts`, `gate_attempts`, `rule`). The driver then validates:
a violation of the cap (base == best at streak >= 3) is rejected and
`design_agent` re-invoked with the violation spelled out (up to 2 retries; a
persistent violation after that is logged and accepted rather than
deadlocking the run). The driver never overwrites `base_node_id` — a pattern
is a delta relative to its base, so a substituted base would invalidate the
proposal; only design can re-propose against a different base. The ROI tier
steers what design does while free; it never extends or shortens the cap.
`attemptsHistory` is restored from `resumeState.history` on a resumed pass,
so the streak survives relaunches.

## Attempt-budget cost model

Not every Design Loop iteration costs the same against the attempt budget.
The multiplier is driven by `design.meta.direction_class` (**not**
`node_type` — a `"sweep"` node no longer costs extra just for being a sweep;
sweeping a value grid is cheap machine time, not a distinct structural bet):

| Outcome | `micro` cost | `macro` cost |
|---|---|---|
| `impl_agent` exhausts its whole `impl_internal_budget` (40; 10 in lite mode) | 0 | 0 |
| `verify_agent`'s own ULT harness fails to compile | 0 | 0 |
| Measured, correctness failed | 0.5 | 1.0 |
| Measured, correctness passed | 1.0 | 2.0 |

Tracked as a float `budgetUsed`, separate from the integer `nodeCounter`
that allocates `node_id`s (a 0-cost failure still gets a fresh `node_id`
next iteration). The loop runs while `budgetUsed < MAX_ATTEMPTS`, bounded by
a hard safety cap `MAX_NODE_CREATIONS = MAX_ATTEMPTS * 5` on total node
creations, purely to prevent a pathological always-fails-to-build infinite
loop. `MAX_ATTEMPTS` defaults to **10** (`INPUT_CONTRACT.meta.budget.attempts`
overrides it) — design_agent should still design every one of those attempts
at full effort, per the "Roofline ROI" section above. In a lite-mode pass
(see "Lite mode" below) `MAX_ATTEMPTS` is 2 and the `macro` column above costs
the same as `micro` (1.0 / 0.5).

## Preserving regressed-but-promising MACRO directions (`direction_class`, `search_phase`, ledger)

Inspired by GEAK v3's insight-blackboard/hypothesis-ledger + `deep_explore`
mechanism, adapted to this codebase's own tree-search shape (see
`skills/kernel/kernel-developing/kernel_basic_skills/structural-direction-management/SKILL.md`
for the full agent-facing rubric/procedure — this section is the driver-side
mechanics summary).

- **`direction_class`** (`"macro"`/`"micro"`, required on every
  `design_result`): a direction is `macro` if it changes DPAS on/off,
  workgroup-vs-thread work partitioning (or a materially different tiling
  axis), SLM on/off, or single-vs-multi-stage kernel decomposition —
  everything else is `micro`. Drives the cost multiplier above.
- **`search_phase`** (`"early"`/`"mid"`/`"late"`, required on every
  `design_result`): `design_agent`'s own self-classification of
  `budget_used`/`max_budget` (early <40%, mid 40-75%, late >75%) — a
  different, orthogonal axis from `kernel_roofline_roi` (a static per-kernel
  headroom fact vs. a per-run progress stage).
- **`ledger_action`** (structured object on `design_result`): when the base
  node's last verify was a regression on a `macro` node, `design_agent` runs
  its own Reflect→Route judgment (diagnosing `hw_profile` shifts, no separate
  Reflector agent — mirrors GEAK v3's Reflector-merged-into-TechLead pattern)
  and proposes `{action: "none"|"create"|"follow_up"|"park"|"graft_comeback",
  ledger_node_id, status, direction_summary, hardware_signal_diff,
  next_action_hint, follow_up_budget_cap}`. `status`'s enum deliberately
  excludes `"validated"` — `design_agent` can never set that transition; the
  driver overrides `status` to `"validated"` automatically whenever a later
  follow-up on that entry hits `verify.meta.workflow_target_met === true`.
  All other `status` values are `design_agent`'s own qualitative judgment.

**Ledger mechanics (driver-side, `kernel_optimizer.workflow.js`)**: the
ledger is kept as an **in-memory JS array** across the whole run, not read/
written via `fs` per iteration — this script has no filesystem access of its
own (see `runStep`'s own comment in the source), so `design_agent` receives
the ledger directly in its input envelope every attempt (as `ledger`, a plain
JSON array) rather than reading `MEMORY_DIR/ledger.json` from disk mid-run.
The array is persisted to `MEMORY_DIR/ledger.json` exactly once, via
`persistLedger()`, right before each of the three points the run can end
(`halted_environment_drift`, `design_loop_exhausted`, and the final
integrated/`stopped_roofline_ceiling` return) — the same "delegate raw disk
I/O to a small Bash-capable agent" pattern `generateReport()` already uses
for `report.html`.

On `ledger_action.action === "create"`, the driver computes a **tier-derived
proportional cap**: `follow_up_budget_cap = TIER_PCT[anchorTier] *
MAX_ATTEMPTS`, with `TIER_PCT = {high: 0.6, mid: 0.4, low: 0.2}` (note:
`kernel_roofline_roi.tier` encodes ROI *potential*, not achievement — `"low"`
means already near the roofline ceiling, so it gets the smallest share;
`"high"` means lots of headroom, so it gets the largest — see
`roofline_calc.py`'s own comments). `anchorTier` is looked up from the
**current best-accepted node** (highest `speedup_over_baseline` among
`accepted: true` nodes in `attemptsHistory` so far) — deliberately **not**
the regressed macro node's own tier, which would read artificially
"high-headroom" merely because a fresh regression is slow by definition; the
best-known node's tier answers the real question (how much realistic
headroom is left in this kernel overall). The driver takes
`min(design_agent's proposed cap, tier-derived ceiling)` — `design_agent`
never sees the ceiling itself, only that its own honest proposal will be
clamped (see the skill's "Tier-derived cap, explained but not exposed"
section). No secondary cross-entry global cap exists — resolving competing
`promising_unfinished` entries is left entirely to `design_agent`'s own
judgment.

## Roofline-ceiling universal early stop

A third stop condition, independent of `optimization_strategy.mode`
(alongside `stop_at_threshold`'s target-hit break and
`exhaust_budget_pick_best`'s full-budget completion): once a node's
`roofline_pct >= optimization_strategy.roofline_ceiling_pct` (default **97**),
the driver reruns the same already-compiled ULT **3 independent times** via
`verify_agent`'s existing driver-only Recheck mode (`checkRooflineCeiling`,
reusing the exact same `recheck_request`/`RECHECK_SCHEMA` mechanism built for
`envDriftCheck`'s Tier 1 — no rebuild, no node-file touch), and takes the
**median** of the 3 fresh `roofline_pct` readings (robust to a single lucky/
unlucky outlier, unlike "all 3" or "any 1"). If the median still clears the
threshold, the loop breaks immediately with this node pre-selected as the
winner (`rooflineCeilingWinner`), **bypassing the normal best-of-budget
selection entirely** — this node becomes the winner regardless of whether its
own `workflow_target_met` is true, since being at 97%+ of the hardware
ceiling is treated as a stronger success criterion than an arbitrary
configured `target_speedup`. The run's `final_status` becomes
`"stopped_roofline_ceiling"`, distinguishing this exit from a normal
`stop_at_threshold` hit or a `design_loop_exhausted`/`halted_environment_drift`
exit. `design_agent` is never told this check ran or its outcome — it may
read `roofline_pct` for base-selection strategy (see the ROI section above),
but it never learns whether the ceiling stop itself fired; this is a purely
driver-side, deterministic signal, the same trust boundary as `envDriftCheck`.

## Caller control: budget change or stop between rounds (`<RUN_DIR>/control.json`)

A softer alternative to killing a run (`workflow/user_discipline.md` Rule 16).
The upstream caller may write `{"budget": N}` or `{"stop": true}` (plus
optional `by` / `reason`) to `<RUN_DIR>/control.json` at any time. At the top
of every Design Loop round the driver calls a small read-only agent
(`readCallerControl`, label `caller_control`) that cats the file and returns
its fields; the driver has no file access of its own, so this is the only
way to see it. Consequences:

- **The round in flight always finishes.** The check runs before the next
  round's design step, i.e. after design -> impl -> verify -> env-drift /
  ceiling checks of the previous node, so that node is measured and takes part
  in the best-node pick.
- **Budget:** `MAX_ATTEMPTS` (now `let`) takes the new value, `run_mode.max_budget`
  follows, `MAX_NODE_CREATIONS` is widened if needed. If `budgetUsed >=` the
  new value the loop ends at once through the normal end (best node per
  `optimization_strategy`, integration). Raising it works the same way.
- **Stop:** no new round; the normal winner selection runs on the nodes so
  far; a qualifying node is integrated (final status = the integration
  status, `caller_control.stopped_by_caller: true`), otherwise
  `final_status: "stopped_by_caller"` with `best_partial_attempt`.
- **Record:** each applied change goes to `RUN_CHECKS.caller_control`
  (report.html measurement-trust card) and every post-loop result carries
  `caller_control {applied[], stopped_by_caller, initial_budget, final_budget}`.
- The read is epoch-tagged (Rule 3), so a resume re-reads the file live; a
  stale `"stop": true` left in the run dir stops a resumed pass at its first
  round (the caller removes it first).
- Cost: one short agent call per round.

## Configurable stop condition (`optimization_strategy`)

`INPUT_CONTRACT.meta.optimization_strategy` (optional; absent ⇒ today's
original behavior, `{mode: "stop_at_threshold", target_speedup: 1.1,
partial_credit_speedup: 1.03}`):

- `"stop_at_threshold"` — break as soon as one node clears `target_speedup`
  (the original behavior).
- `"exhaust_budget_pick_best"` — keep growing the tree for the whole
  budget, then integrate whichever `verified: true` node ended up with the
  highest `speedup_over_original_baseline`.

## Lite mode (`meta.lite_mode`, opt-in, first pass only)

A shorter search for simple kernels; the caller-facing rules are
`workflow/user_discipline.md` Rule 11. Driver mechanics
(`kernel_optimizer.workflow.js`, "Lite-mode resolution"):

- **Resolution.** `LITE = meta.lite_mode === true && !budget.attempts &&
  !IS_RESUME`, computed right after `resume_state_scan`. `IS_RESUME` is true
  when `resume_epoch` is set, the epoch-tagged node scan found attempt nodes,
  or the reconstructed `budget_used > 0`. So lite applies to a run's first
  pass only, and an explicit `budget.attempts` always wins.
- **Effect.** `MAX_ATTEMPTS` 10 → 2; `IMPL_INTERNAL_BUDGET` 40 → 10;
  `MACRO_COST` 2 → 1 (the cost multiplier in the table above). Everything
  else — the golden ULT, correctness gate, timing, env-drift check,
  roofline-ceiling early stop, dead-on-best guard, ledger — is unchanged.
- **One source for impl's budget.** `IMPL_INTERNAL_BUDGET` is interpolated
  into the impl prompt and passed as the `impl_internal_budget` input;
  `impl_agent.md` (steps 3/4/5/5b) and `verify_agent.md` defer to that
  input instead of naming a number. `IMPL_SCHEMA`'s `attempts`/
  `internal_attempts_used` maximums stay at the full value (40) in every
  mode, so a lite node can never fail schema validation.
- **Flag hygiene.** `meta.lite_mode` is stripped from `INPUT_CONTRACT` before
  anything else reads it: agents only see the resolved `run_mode` (design
  gets it as an input, director gets `lite_mode_requested`), and the
  resume fingerprint excludes the flag — a contract without the field is
  passed through unchanged, so existing runs' fingerprints are unaffected.
- **Resume = escalation.** A resumed pass runs in full mode; the
  `resume_state_scan` cost walk re-costs the lite pass's macro nodes at 2x
  (it has no lite branch on purpose). A lite pass that ends
  `design_loop_exhausted` returns `lite_mode_escalation` saying so.
- **"Simple".** `roofline_calc.py`'s `classify_lite_fit()` →
  `roofline.json`'s `lite_mode_fit`: simple iff the dominant roofline side is
  >= 100x the other (ROI table rows 1-2 / 12-15, computed from the ratio
  because `compute_bound_a` spans both rows 10 and 15). `director_agent`
  copies it into `input_check.lite_mode_fit` with a warning when not simple;
  never a refusal.
- **Visibility.** Every final return carries `run_mode`; `report.html`'s
  summary line starts with the mode (`generate_report.py --run-mode`).

## Free-text hints (`meta.hints`)

An optional array of free-text strings read by `design_agent`/`impl_agent`
only — HW/algorithmic guidance (e.g. "this kernel is memory-bandwidth-bound,"
"peak HW bandwidth is ~105 GB/s") to steer the search toward a realistic
ceiling. Never pipeline-specific; both roles stay pipeline-unaware
regardless of what a hint says.

## Where the tree lives

One JSON file per node, `workflow/.memory/<kernel.name>/nodes/<node_id>.json`
(gitignored, ephemeral — same status as the old flat log), incrementally
filled in by three separate agent calls in the same attempt:
`design_agent` creates it (`design` section, `status: "designed"`),
`impl_agent` updates it (`impl` section, `status: "implemented" |
"build_failed"`), `verify_agent` updates it again (`verify` section,
`status: "verified" | "correctness_failed"`). Node `0` is always the
untouched original baseline, bootstrapped by `benchmark_agent`.
`verify_agent` also copies each finished node to
`<TRACE_DIR>/memory_tree/<node_id>.json` so a run's trace directory carries
the whole tree's history even though `.memory/` itself doesn't get
committed. Full per-node JSON shapes (root/fixed/sweep examples) are in each
role file's "Return JSON"/tree-bookkeeping sections
(`workflow/roles/{design,impl,verify}_agent.md`).

(Paths above predate the unified run sandbox: read `<node_id>.json`/
`.cpp` under `MEMORY_DIR/nodes/`, not `workflow/.memory/<kernel.name>/nodes/`
— `MEMORY_DIR` is `<RUN_DIR>/memory`, passed to every agent as an input.)

## Report generation (automatic, last step of every run)

Once every trace/memory file for a run exists — after Integrate on a
successful run, or right after the Design Loop exhausts its budget with no
qualifying node — the driver runs `workflow/tools/generate_report.py
<RUN_DIR> [--winner <node_id>]` (via a small Bash-capable `report_agent`
call, since the workflow script itself has no filesystem access) to render
`<RUN_DIR>/report.html`: a self-contained, dark-themed page with (1) an SVG
of the memory tree, laid out generically from each node's `parent_id` (not
hardcoded coordinates), color-coded by `accepted`/`correctness.passed`/
winner, in a horizontally-scrollable container so wide trees never get
clipped; and (2) the full agent execution flow in order run, pulling each
step's own free-text `description` straight from its trace envelope. This
step is deliberately non-fatal — a report-generation failure is logged but
never changes the run's own `final_status`.

## Infra failures (`halted_infra`)

When `agent()` returns no result for `design_agent`/`impl_agent`/`verify_agent`
after the harness's own retries (gateway 503, quota 429, aborted stream — the
transcript then often ends in a misleading `[Request interrupted by user]`),
`runStep` returns `null` and the loop calls `haltInfra()`: ledger + report are
written and the run ends with `final_status: "halted_infra"`. The node in
flight stays a design-only / impl-only stub, which `resume_state_scan`
already skips or costs 0, so resuming the same `run_id` (new `resume_epoch`)
continues the tree; `impl_agent.md` tells a restarted impl to pick up its own
scratch sources instead of starting over. Failures outside the loop still throw.

## Profiler availability (`profiler_tools`, `hw_profile_status`, `profiling`)

The tree search reacts to measured bottlenecks only when verify_agent can
collect a hardware profile. A run on a host without a working GPU profiler
used to finish with `verified` nodes and no trace of the missing profiles
(KO issue #23: 17 of 17 verify results without `hw_profile`; in one
container VTune was installed but an agent looked for it with `which vtune`
before sourcing oneAPI). The pieces:

- **director_agent step 2.8** runs `tools/profiler_preflight.sh` and probes
  VTune / vtune-lite after sourcing the build's oneAPI env with real
  collections on a probe exe: gpu-hotspots `overview` (`gpu_collection_ok`),
  source-analysis stall sampling (`stall_sampling_ok`), the other metric sets
  (`metric_sets_ok`), ocloc asm (`asm_ok`), vtune-lite as the alternative
  (`metrics_ok`, `stall_ok`), plus `count_launches.py --probe-exe`. The result
  (`profiler_tools`, with `profiler_warnings`) is schema-required, never a
  refusal.
- **Three levels, not a boolean** (P0-3 of the 2026-12 MTP/DFlash review).
  The driver derives `profiler_level`: `full` = per-kernel counters work;
  `stall_asm` = no counters but stall sampling and/or asm; `none` = nothing.
  The old driver flag (`PROFILER_GPU_OK`, removed) looked only at a VTune
  compute-extended collection, so a host where stall sampling and asm worked
  was treated as "no profiler" and verify never collected them (the hc_mix
  run: ten nodes, no stall, no asm). Also on a B70 `full-compute` fails while
  overview, instruction-count and stall sampling work, and on a host with an
  iGPU every collection needs `-knob target-gpu=<dGPU>`; a container also
  needs intel-metrics-discovery (`libigdmd.so`) and `libdrm.so.2` ("neither
  libigdmd.so nor libmd.so was found"). So `full` is now "overview + stall
  sampling succeed on the probe", and the preflight / director report
  exactly which item is missing.
- The driver passes the level to benchmark (node-0 profile), design
  (`profiler_level`, `profiling_available` = not `none`) and verify
  (`profiler_level`: at `stall_asm` it must collect stall + asm for every
  correct node). An `unavailable` on a correct node at `stall_asm` / `full`
  is recorded as `failed` and listed in `profiling_detail.required_profile_missing`;
  a design that writes `designed_without_measurement` on a profiled base is
  listed in `design_profile_violations` (legal only at `none`). It stops
  before the baseline with `stopped_profiler_unavailable` only when the
  caller set `optimization_strategy.require_profiler: true` and the level is
  below `full`.
- **Warnings travel to the user.** Every result after the director carries
  `profiler_level`, `profiler_warnings` (director's + the standard fixes:
  `dev.xe.observation_paranoid=0`, metrics-discovery + libdrm in the image,
  target-gpu, `docker exec --privileged` / `--cap-add PERFMON --device
  /dev/dri`, a vtune-lite build, `ptrace_scope` only if still needed) and
  `profiling_report_required` (level used, conclusions that are therefore
  inferred, user commands, nodes to re-profile). The calling pipeline must
  end its optimisation report with a "Profiling 工具缺失 / profiling tools
  missing" section built from it (`user_discipline.md` Rule 15). Most fixes
  need a user with sudo or docker rights; KO never applies them.
- verify_agent reports `hw_profile_status` (`collected | unavailable |
  failed | skipped`) + `hw_profile_reason` on every node (schema-required);
  the driver corrects a status that contradicts the presence of
  `hw_profile`. design_agent sets
  `profiling_summary.designed_without_measurement`.
- Every result after the director carries `profiling: full | partial |
  none` + `profiling_detail` (over this pass's correctness-passing nodes,
  `skipped` excluded); report.html shows the same as a banner with the probe
  result and the per-node reasons.
- `count_launches.py` reads the TP rank logs when the merged output has no
  launches, accepts `--trace-file` logs of a multi-process run, accepts both
  UR trace arrows, and fails with a `COUNT_LAUNCHES_FAILED` line; a hand
  count is then `fusion_check.evidence_source: "manual_count"`.

## Golden ULT: the touched slice must be cold (P0-1)

The rule "an input of >= 4 x L3 is shared, it is cold anyway" assumed the
whole buffer is read. An expert pool or KV cache is read one slice per call:
in the MoE q4k run every call selected the same 21 experts (~40 MB), part of
which stayed in the ~26 MB LLC; the golden ULT read 118 us against 130 us
with every copy cold, reported 72.9% of roofline, and serving saw ~56%. KO
profiling stays pure -- one isolated kernel, no serving-like timing modes
(out of scope by decision; serving behaviour is the pipeline's to check) --
but its inputs must be really cold:

- benchmark_agent computes the bytes one call touches per shared input and
  passes them to `gen_ult_config.py --touched`. Below 4 x L3 it makes the
  slice cold with (a) per-copy variants of a small swept input that select
  other experts / positions, (b) per-copy offset variants, or (c)
  `--l3-flush` (a 4 x L3 read before every timed call; flush-only calls are
  timed and subtracted, `ULT_L3_FLUSH` line; `count_launches.py` subtracts
  the flush launch). Variants need floor(L3 / touched) + 2 distinct slices
  (the `ULT_SWEEP_COPIES` rule) and SWEEP is rounded to a multiple of each
  variant count so consecutive calls never repeat one. Correctness always
  uses the contract file.
- `gen_ult_config.py` reports `cache_state` (cold by size / variants /
  l3_flush, warm, unknown, *_justified) and `cache_lint_ok`; benchmark copies
  it into `perf.cache_state` and `timing_basis`. The driver rejects the
  baseline (`rejected_baseline_incorrect`) when a shared input is warm or
  unknown without a `sweep_justification`; a justified one is a warning in
  the result and report.html. director step 1.8 lints the contract up front
  (advisory). Support and boundary cases use the same flags. At
  `profiler_level` full benchmark also records the L3 hit rate of the timed
  loop (`cache_state.counter_check`).

## In-tree A/B after a new best node (P0-2)

The hc_mix run found only at integration, after all ten attempts, that its
1.10x golden-ULT node was 3.3% slower (31% at m=8) in the pipeline's own cold
bench. Now, when verify accepts a node that beats every accepted node so far
(and is at least `partial_credit_speedup`), the driver asks integration_agent
("In-tree A/B mode", `AB_SCHEMA`) to time the production kernel and the
candidate with the pipeline's isolated cold bench (`pipeline.cold_bench` or
one it finds), interleaved, same isolation, no commit. The driver decides:
the bench must show at least half of the golden-ULT gain
(`AB_REPRO_FRACTION`); a bench too noisy to resolve the gain is
inconclusive. Not reproduced: by default a warning only (recorded in the
node, the log and report.html; the node stays accepted), because the
pipeline's data (expert routing, cache state) may legitimately differ from the
contract's and KO's result is the gain on the contract's data. With
`optimization_strategy.in_tree_ab: "gate"` the node is un-accepted /
un-verified instead, and a ledger entry with `source: "in_tree_ab"` tells
design to change direction. Cost: about 5-10 minutes per new best;
`optimization_strategy.in_tree_ab: "off"` disables it, `in_tree_ab_max_runs`
(default 4) caps it, and a pipeline without a bench (`bench_available:
false`) turns it off for the pass. It checks reproduction, never serving.

## Noise gate without a clock lock (P1-1)

With the clock unlocked one timing is not a verdict (the hc_mix run's m=5
ULT read 28.7-40.5 us). When director could not lock (`freq_lock.locked`
false), verify runs base and candidate interleaved (>= 5 pairs) and reports
`noise_check`; the driver accepts a node only when `gain_pct > 2 x
noise_pct`, else it is `noise_bound` (not accepted, not verified, listed in
`noise_bound_nodes`). Locked runs are unchanged.

## Boundary cases for grid-geometry changes (P1-2)

The hc_mix m=8 support case passed in the ULT while the pipeline was 31%
slower there, and m=2 / 16 / 20 were never checked. benchmark now generates
up to four boundary cases (`ult_cases/boundary_<axis><value>/`) from
`kernel.serving_range` or the support-case range plus the baseline's dispatch
thresholds +-1, with references from the contract's reference path and the
same cold-slice flags. A design that sets `grid_geometry_change` makes verify
run them (otherwise `run_shape_cases.py --exclude-prefix boundary_`), and the
driver gates them like support cases (correct, <= 1.5x baseline). A grid
change with no boundary case available is a warning in the result.

## Agent transcript collection (NOT automatic — mandatory caller responsibility)

Unlike `report.html`, the raw per-agent JSONL reasoning transcripts (every
`design_agent`/`impl_agent`/`verify_agent` call's full conversation, not just
its trace envelope) can **never** be collected by this workflow itself, for
any caller, in the current harness. The reason is a one-way information
channel, not a permissions gap: the harness only reveals where those
transcripts live
(`<claude-projects-dir>/<session-id>/subagents/workflows/<harness_run_id>`)
as the **synchronous return value of the `Workflow()` tool call that starts
a run** — that `harness_run_id` doesn't exist yet when `args` are
constructed, and nothing threads it back into the script's own execution
afterward (no argument or global exposes it inside
`kernel_optimizer.workflow.js`). So the script cannot pass it to
`generateReport()`'s pattern (spawn a Bash-capable agent with a known path)
the way it does for `report.html`, which only ever needed `RUN_DIR` —
something already known before the call.

**Every caller of this workflow — this session, another agent, or any
future orchestrator invoking `kernel_optimizer` — is responsible for
running `workflow/copy_agent_transcripts.sh <transcript_dir> <run_id>`
themselves**, immediately after their own `Workflow()` call returns, using
the "Transcript dir" path printed in that same call's result. To make this
hard to miss even for a caller who never reads this doc, every one of this
workflow's own final return values (`design_loop_exhausted` and the
integrated/success path) carries a `post_run_required_step` field
restating this — but a caller still has to act on it; nothing in this repo
can force that from the harness side.

## Modules, megakernels and tensor parallel (fusion-scope / TP pass)

**module_plan.** After director the driver builds `MODULE_PLAN` from the
contract and director's result: `fusion_scope`, `stages`, `mega_candidate`,
`tp`, `capture_safe`, `mega_mode`; after benchmark it adds `baseline_stages`
(per-stage device time, `gap_ms`, `kernels_per_call`, per-rank / comm times).
Both design_agent calls receive it as `module_plan`. For a single-kernel
contract it is all null / `free` and nothing changes.

**Deterministic enforcement after verify.** `fusion_scope` other than `free`
(`mega` = at most `kernel.max_kernels_per_call` launches per call per rank,
default 8; `one_kernel` = exactly 1; the driver re-checks the reported count
against that limit and also counts launches on side queues, see
"Megakernel launch limit" below):
a node whose `verify.fusion_check` is missing or not `compliant` gets
`accepted`/`verified`/`workflow_target_met`/`attempt_improved` set to false,
whatever its speed (the count is measured by `count_launches.py`, never
assumed). `capture_safe: true`: the same for a missing or non-compliant
`verify.capture_check`. The workflow does not replay graphs; capture ranges
and metadata refresh are the caller's integration.

**Deterministic enforcement after benchmark** (both end in
`rejected_baseline_incorrect` before the Design Loop):
- a `stage_chain` baseline whose `perf.chain_check` is missing or failed
  (the chain's outputs, every output on every rank, must reproduce the
  reference);
- `baseline.ref_source: "stage_chain_dump"` when the run is not MEGA_MODE,
  or without a passing `perf.ref_provenance.crosscheck` (the chain is then
  both reference and baseline; an independent eager reference must confirm
  it).

**Model per role.** director, benchmark, design and integration run on
opus; impl_agent runs on opus when MEGA_MODE is set (a module with
`fusion_scope: "mega"` / `"one_kernel"` and at least two stages, or director's
`mega_candidate.flag`); verify inherits the session default (`modelFor()`
in the driver).

**No integration -> design loop.** A failure integration finds (multi-process
wiring, dispatch, graph capture) ends the run as `rejected` with evidence;
the caller decides on a new run.

**Golden ULT changes.**
- Every `output_bins` entry is gated (one comparator per output in
  `ult_compare.h`: own dtype, own tolerance), from two dedicated calls on
  fresh inputs after the timed loop (inputs restored from the host, outputs
  pre-filled with 0xFF so an unwritten float element is NaN). Determinism
  compares all outputs of the two calls.
- `inplace_of` outputs alias their input's buffer; the gate compares the
  input's post-call state (KV-cache writes are checked).
- Inputs of >= 4 x L3 (or `sweep: false`) are allocated once and shared by
  the sweep copies; `device_bytes_per_rank` is reported. Shared is not cold:
  see "Golden ULT: the touched slice must be cold" below (the old text said
  such inputs "cannot be cache-resident anyway", which is false when every
  call reads the same slice).
- `ULT_TIMED_BEGIN` / `ULT_TIMED_END` bracket the timed loop;
  `count_launches.py` counts only there (one window per rank under TP).
- `run_ult.sh` kills every run after `ULT_TIMEOUT_S` (default 900 s, 0 =
  off) and prints `RUN_ULT_TIMEOUT`.
- TP golden ULT = one process per rank (fork; each child sees one card),
  cross-rank buffers from `ult_tp_alloc_symmetric(bytes, peers)` (Level Zero
  IPC, fds over a Unix socket), start-up peer store/load check by device
  kernels (`ULT_TP_IPC`), latency = the slowest rank, rank identity checked
  by rank 0 from the other ranks' output files; a rank that dies kills the
  group.

Validated on the 2x B70 test host (driver 25.48, oneAPI 2025.3, 2026-12-02):
single-GPU multi-output + in-place test (correct slot PASS; skipped in-place
write FAIL on that output; half-written output FAIL via NaN; host-side hang
killed by the timeout); TP2 row-parallel GEMV + in-kernel all-reduce: worst
err 4.4e-5, ranks byte-identical, deterministic, 0.217 ms per call (rank_ms
0.2171/0.2171), peer stores OK, peer loads read 0 under IPC as well;
`count_launches.py` 1 kernel per call per rank, a negative slot with an
extra `single_task` per call counted 2.

### Files touched by this pass

- `workflow/contracts/input_contract.schema.json` (kernel.fusion_scope,
  stages, capture_safe; baseline.stage_chain, no_chain_reason, ref_source,
  ref_crosscheck; platform.tp; io_buffers rank_paths, shard_axis,
  full_path, sweep, inplace_of, per-output tolerance),
  `benchmark_result.schema.json`, `verify_result.schema.json`,
  `director_result.schema.json`.
- `workflow/kernel_optimizer.workflow.js` (schema mirrors, MODULE_PLAN,
  MEGA_MODE + `modelFor()`, chain_check / ref_source / fusion / capture
  enforcement, extra clock locks restored).
- `workflow/knowledge/templates/kernel_ult_cpp/` (`ult_framework.cpp.template`,
  new `ult_framework_tp.cpp.template` and `kernel_slot_tp_stub.cpp`,
  `run_ult.sh`, `README.md`).
- `workflow/tools/gen_ult_config.py`, `roofline_calc.py` (TP comm term), new
  `count_launches.py`, `check_tp_shards.py`, `topk_margin.py`.
- `tools/p2p_probe/` (new).
- `workflow/roles/{director,benchmark,design,impl,verify,integration}_agent.md`.
- `skills/kernel/kernel-developing/kernel_toolchain_skills/multi-gpu-tp-kernel-testing/` (new).
- `docs/mega-mono-applicability.md` (new), `docs/contracts.md`, `README.md`.

### Megakernel launch limit (`fusion_scope: "mega"`, `max_kernels_per_call`)

`kernel.mega` / `kernel.mono` used to mean exactly one kernel launch per call
per rank. A measured case broke that rule: in the Qwen4 QSA decode layer (2 x
B70, TP2, 32K) the best megakernel is two launches per layer -- a
WG-specialized front kernel (hC + projection in one role, the latency-bound
indexer chain in the other) and a back-half kernel -- 147.4 us against 179.8
us for the single kernel (`skills/.../megakernel-decode/references/case-qwen4-indexer-tp2-b70.md`).
Under the old rule that design could not be accepted. Now:

- mega / mono map to the new scope `mega`: at most
  `kernel.max_kernels_per_call` launches per call per rank (integer 1..8,
  default 8). `one_kernel` keeps its meaning (exactly 1) for a caller who
  wants it.
- `count_launches.py` reports `kernels_per_call_per_rank` (all queues of one
  rank / window summed). The old `kernels_per_call` was the maximum over
  queues, so a design that forked a second kernel onto a side queue passed a
  `one_kernel` check with 1; verify now reports the per-rank sum, and
  `--max-kernels N` prints `limit` / `within_limit`.
- The driver computes the limit (`MAX_KERNELS_PER_CALL`, also in
  `module_plan.max_kernels_per_call`) and un-accepts a node whose reported
  count is missing or above it, even when verify wrote `compliant: true`.
- director refuses `max_kernels_per_call` without `mega` or outside 1..8.
- design_agent: fewer launches is still the default direction; a split is
  justified with the stage numbers and an assumed boundary cost.

### Start kernel: continuing from an existing kernel (`baseline.start_kernel`)

A module run that continues from an already-optimized kernel (an existing
mega kernel, an earlier KO delivery) used to know that kernel only from
`hints`: every gate stayed relative to the stage chain, so a node 1.1x
faster than the chain was `verified` even when it was 2.4x slower than the
kernel the run started from, and `stop_at_threshold` stopped at the first
correct node. Now the start kernel is the comparison object:

- **Measured:** benchmark_agent builds `start_kernel.source_path` into the
  golden ULT, gates it on every output and times it at the canonical count.
  That latency is `REPRODUCED_BASELINE.perf.latency_ms` and node 0 is the
  start kernel, so `speedup_over_original_baseline`, `target_speedup`,
  partial credit, the exhaust ranking, the baseline pin on resume and the
  env-drift Tier-1 rerun all refer to it with no other change. The chain
  keeps `chain_check` (correctness oracle) and gives the second number,
  `speedup_over_chain` (driver-computed, `perf.chain_latency_ms /
  optimized_ms`).
- **Needs a port** (a compile-time limit, a different layout): benchmark
  reports `start_kernel.needs_port` and the chain stays the baseline for
  one node. The driver forces node 1 (`start_kernel_port`, base 0, only the
  port changes); when it passes correctness its latency becomes the
  reference (`applyStartPortRebase`), the node itself is never `verified`.
  Two failed ports, or a budget spent before one passes, end the run as
  `start_kernel_port_failed`. On resume the port outcome is replayed from
  the reconstructed history (the first correct node in id order). The
  env-drift rerun of node 0 then compares against the chain latency, the
  thing a benchmark rerun measures.
- **No gain:** no correct node faster than the start kernel (or a
  roofline-ceiling stop on a node that does not beat it, e.g. the start
  kernel itself already at the ceiling) ends as `no_gain_over_start`:
  nothing is integrated.
- **Reporting:** final results carry `start_reference` (start / chain
  latency, port node); `MEMORY_DIR/start_reference.json` feeds
  `report.html` ("x start" / "x chain" per node); integration reports
  `speedup_over_start` and `speedup_over_chain`.

Absent `start_kernel`, every prompt, gate and return value is unchanged.

## Files touched by this rework

- `workflow/contracts/input_contract.schema.json` — `optimization_strategy`,
  `hints`.
- `workflow/contracts/design_result.schema.json` /
  `verify_result.schema.json` — `base_node_id`, `node_type`,
  `tunable_params` / `accepted`, `speedup_over_base`, `sweep_results`,
  `best_config`.
- `workflow/roles/{input_reproducer,design,impl,verify,integration}_agent.md`
  — tree bootstrap/read/write responsibilities, sweep handling, judgment-
  based backtracking guidance, division-of-concerns notes.

## Files touched by the ROI / backtrack-nudge rework (later pass)

- `workflow/tools/roofline_calc.py` — XMX M>=4 gate, per-op_kind XVE
  op-counting model, precision calibration, intermediate-buffer byte
  exclusion, `kernel_roofline_roi` classification (`classify_roi`/
  `_classify_compute_bound`).
- `skills/roofline/SKILL.md` — documents the refined model and the
  never-told-to-design_agent rule.
- `workflow/contracts/verify_result.schema.json` /
  `workflow/roles/verify_agent.md` — `perf.roofline_pct` + `perf.kernel_roofline_roi`
  (dynamic, read-only from `<TRACE_DIR>/roofline.json`, persisted onto the
  node itself).
- `workflow/tools/generate_report.py` — renders `roofline_pct` + a node's own
  `kernel_roofline_roi.tier` (falling back to a recompute for older runs), report-only.
- `workflow/roles/design_agent.md` — (SUPERSEDED by the later "Dead-on-best
  cap" pass: the "never read the roofline" rule is replaced by roofline
  access for base-node selection strategy, with the full-effort rule
  unchanged) — the earlier pass introduced "Always propose at full effort —
  never read the roofline" (naming `verify.perf.roofline_pct`/
  `verify.perf.kernel_roofline_roi.tier`/`low_min_pct`/`mid_min_pct` as fields
  to skip even while reading the rest of `verify.perf`, with the narrow
  `category`-only Reflect exception — see the structural-direction-management
  section below); `search_progress.consecutive_no_improve`/`max_no_improve`
  backtrack nudge.
- `workflow/kernel_optimizer.workflow.js` — `MAX_ATTEMPTS` default 5→10,
  `MAX_NO_IMPROVE` (default 6), `consecutiveNoImprove` tracking wired into
  every `design_agent` call's `search_progress` input.
- `workflow/kernel_optimizer.workflow.js` — `STRATEGY`/`HINTS` computation,
  schema mirrors, the node/budget-based Design Loop replacing the old
  `attempt`-indexed `while` loop, best-of-budget pick before Integrate.

## Files touched by the measurement-trust pass (P0-1 .. P1-2)

- `workflow/tools/gen_ult_config.py` (`--touched`, `--variants`, `--l3-flush`,
  `--justify`, `cache_state`), `workflow/knowledge/templates/kernel_ult_cpp/ult_framework{,_tp}.cpp.template`
  (per-copy input variants, L3 flush), `workflow/tools/count_launches.py`
  (flush launches), `workflow/tools/run_shape_cases.py` (`--exclude-prefix`),
  `workflow/tools/generate_report.py` (measurement-trust card,
  `MEMORY_DIR/run_checks.json`).
- `tools/profiler_preflight.sh` (new).
- `workflow/kernel_optimizer.workflow.js` (profiler levels + warnings,
  cache-state gate, boundary cases, noise gate, in-tree A/B, verdict
  write-back, `RUN_CHECKS`).
- `workflow/contracts/{input_contract,director_result,benchmark_result,design_result,verify_result}.schema.json`.
- `workflow/roles/{director,benchmark,design,verify,integration}_agent.md`,
  `workflow/user_discipline.md` (Rule 15), `docs/contracts.md`, `README.md`,
  `skills/.../intel-gpu-vtune-profiling/SKILL.md`.

## Files touched by the lite-mode pass

- `workflow/kernel_optimizer.workflow.js` — `meta.lite_mode` read + stripped,
  lite-mode resolution after `resume_state_scan` (`MAX_ATTEMPTS`,
  `IMPL_INTERNAL_BUDGET`, `MACRO_COST`, `RUN_MODE`), `impl_internal_budget`
  input + prompt, `run_mode` on every final return, `lite_mode_escalation`,
  director `lite_mode_requested`, report `--run-mode`.
- `workflow/tools/roofline_calc.py` — `classify_lite_fit()` / `lite_mode_fit`.
- `workflow/tools/generate_report.py` — `--run-mode`.
- `workflow/contracts/input_contract.schema.json` (`lite_mode`),
  `director_result.schema.json` (`lite_mode_fit`).
- `workflow/roles/impl_agent.md` / `verify_agent.md` — the internal budget is
  the `impl_internal_budget` input (also fixes step 3's stale "10 attempts").
- `workflow/roles/design_agent.md` — "Lite mode" section, `run_mode` input.
- `workflow/roles/director_agent.md` — step 2.6 lite applicability.
- `workflow/user_discipline.md` — Rule 11; Rule 3 / Rule 8 cross-references.

## Files touched by the caller-control / latency-floor pass

- `workflow/kernel_optimizer.workflow.js` -- `readCallerControl` at the top of
  every round, `MAX_ATTEMPTS` / `MAX_NODE_CREATIONS` as `let`, `callerStop`,
  `controlFields()` on every post-loop exit, `stopped_by_caller` status,
  `RUN_CHECKS.caller_control`; verify schema gains `perf.sync_count`,
  `perf.sync_count_basis` and the floor fields of `kernel_roofline_roi`.
- `workflow/tools/roofline_calc.py` -- `LATENCY_FLOOR_US_PER_SYNC`,
  `apply_latency_floor`, `--sync-stages`, `--tier`.
- `workflow/tools/generate_report.py` -- caller-control rows, floor text on
  the roofline card.
- `workflow/roles/{director,verify,design}_agent.md`,
  `workflow/contracts/verify_result.schema.json`,
  `skills/roofline/SKILL.md`, `skills/optimization-strategy/SKILL.md`,
  `workflow/user_discipline.md` (Rule 16, `stopped_by_caller`, latency floor note).
