---
name: structural-direction-management
description: >
  Mandatory reading for design_agent on every Design Loop attempt. Defines the
  MACRO/MICRO direction rubric (direction_class), the per-run search_phase
  self-classification, and the Reflect->Route procedure design_agent runs
  whenever the base node's last verify was a regression on a macro node --
  diagnosing hw_profile shifts (in this repo's Xe2/Xe3 SYCL-ESIMD vocabulary),
  deciding the next base_node_id, and proposing ledger_action to flag/protect/
  revive a regressed-but-structurally-promising direction via
  MEMORY_DIR/ledger.json (driver-applied, never design_agent-written). Also
  documents the "comeback" mechanic, the roofline-ROI access rules for
  base-node selection strategy (the dead-on-best gate, the tiered selection
  strategy, and category's Reflect-step role), and how the ROI axis composes
  with the search_phase axis. Inspired by GEAK v3's
  Reflector-merged-into-TechLead pattern and its deep_explore track for
  reviving stalled-but-promising directions.
---

# Structural Direction Management (for design_agent)

Every regressed attempt in the tree is one of two things: a **poorly-tuned
version of a genuinely correct idea**, or **an idea that's actually wrong for
this kernel**. A hard attempt-cost budget (this codebase has no soft/
probabilistic "belief" mechanism -- a slow attempt is just a slow attempt) will
otherwise treat both identically and let the tree's day-to-day pressure crowd
out the first kind before it ever gets a second, better-tuned try. This skill
is how you avoid that without ever making yourself more conservative about
trying MACRO ideas in the first place -- see the existing "Always propose at
full effort" anti-conservatism rule in `design_agent.md`, unchanged by
anything here.

---

## 1. MACRO vs MICRO — `direction_class`, required every attempt

A direction is **`macro`** if it changes any of:

- **DPAS on/off** (a DPAS-using tiling vs. a plain-ALU/XVE-only formulation)
- **Workgroup-level vs. thread-level work partitioning**, or a materially
  different tiling axis (e.g. splitting by row vs. by column vs. by a
  completely different reduction axis)
- **SLM used vs. not used**
- **Single-stage vs. multi-stage kernel decomposition** (splitting one kernel
  into a producer/consumer pair, or fusing two stages into one)

General test, when a candidate doesn't obviously match one of the four above:
*would implementing this typically require rewriting most of the kernel body/
dispatch shape, rather than editing the existing one in place?* If yes,
`macro`. Everything else -- tile size, unroll factor, prefetch depth,
vectorization width, thread count within an existing partition scheme, a
different intrinsic for the same memory-access shape -- is **`micro`**.

`direction_class` is a required field on every `design_result` regardless of
whether this attempt turns out to regress. It drives the attempt's budget
cost multiplier in the driver (`macro` = 2x, `micro` = 1x; in a lite-mode
run `macro` = 1x, see `run_mode.macro_cost`) -- deliberately
replacing the old `node_type`-based multiplier (a `"sweep"` node no longer
costs extra on its own; sweeping a value grid is cheap machine time, not a
distinct structural bet).

## 2. `search_phase` — required every attempt, self-reported

Classify how far into this run's own budget you currently are, from
`budget_used`/`max_budget` (both already given to you every attempt):

| `search_phase` | Threshold |
|---|---|
| `early` | `budget_used / max_budget < 0.40` |
| `mid` | `0.40 <= budget_used / max_budget <= 0.75` |
| `late` | `budget_used / max_budget > 0.75` |

**This is a different axis from `kernel_roofline_roi`.** `search_phase` is
about how far into *this run's own budget* you are; `kernel_roofline_roi` (see
section 5) is a static fact about *this kernel's* own roofline headroom.
Never conflate the two -- a run can be `late` in its budget on a kernel with a
`high` (lots-of-headroom) `kernel_roofline_roi.tier`, or `early` in its budget
on a kernel already near its ceiling. **The two axes compose into one
selection rule**: the ROI tier (the best node's, from `roi_guard.best_tier`)
decides *how strongly to prefer the best node while free to leave* (the
dead-on-best cap and the tiered strategy below — below the cap, sticking
with best is a preference; at the cap it is forbidden); `search_phase`
decides *what a diversification should look like* when you are not attacking
the best node (new `macro` bets in `early`, ledger clearing in `mid`,
`micro` lock-in in `late`).

## 3. Reflect -> Route

Run this two-phase judgment (no separate agent -- you are both TechLead and
Reflector, mirroring GEAK v3's merge of the two) whenever the base node you're
about to build on had its **last verify be a regression on a `macro` node**
(i.e. `speedup_over_base < 1.0` on a node whose own `design.direction_class ===
"macro"`).

### Reflect: poorly-tuned, or structurally wrong?

Diff `verify.hw_profile` between the regressed node and its own base (you
already read this data every attempt per `hw-profile-and-asm-analysis` --
this is the same data, used for a different question). Translate GEAK's
AMD-oriented signal vocabulary into this repo's actual fields:

| GEAK/AMD term | This repo's field | What a shift means here |
|---|---|---|
| VALU utilization | `hw_profile.xve.active_pct` / `alu0_active_pct` / `alu1_active_pct` | Dropped after a macro change with occupancy unchanged → the new structure isn't feeding the ALU pipes as well; may be fixable with tiling/prefetch tuning (poorly-tuned) rather than the structure itself (structurally wrong) |
| LDS (shared memory) | `hw_profile.memory.slm_bandwidth_gbs` | A macro change that added SLM but shows near-zero `slm_bandwidth_gbs` means the SLM staging isn't wired the way you intended -- likely poorly-tuned (a real bug/gap in the implementation), not evidence against the SLM idea itself |
| MFMA (matrix core) | `hw_profile.xve.xmx_active_pct`, `asm.dpas_count` | A macro change that added DPAS but shows low `xmx_active_pct` alongside a high `sbid_pct`/`send_pct` stall → DPAS is present but starved (poorly-tuned: prefetch/double-buffering gap), a genuinely different signal from `xmx_active_pct` staying at zero (DPAS not actually reached, or gated out by the M>=4 rule -- see `dpas-operand-patterns`) |
| Wavefront occupancy | `hw_profile.xve.occupancy_pct`, `idle_pct` | A macro repartition that dropped occupancy (higher `idle_pct`) is a classic "right idea, wrong launch shape" signal -- poorly-tuned, re-tune workgroup/thread counts before abandoning |
| Register pressure story | `asm.spill_fill_detected`, `mov_count` | New spill/fill after a macro change (e.g. a bigger per-thread tile) is the single strongest "poorly-tuned, not wrong" signal -- shrink the tile or split the stage, don't reject the direction |

If the curated fields in the table above leave the shift ambiguous (e.g. you can't tell
whether a memory-bound signal is DRAM saturation vs. L3 queue-saturation upstream of it),
`hw_profile.full_profile_path` links to the complete VTune column set for that node — see
`hw-profile-and-asm-analysis/SKILL.md`'s own section on it for what's in there and when
it's worth the extra read.

Sanity-check whether a shift is even *relevant* using
`verify.meta.kernel_roofline_roi.category` — the static bottleneck-type
classification (`mem_bound`, `extreme_mem_bound_*`, `*_compute_bound_*`,
etc., which doesn't move between attempts). Example: an ALU-utilization drop
only matters if `category` isn't a `mem_bound*`/`extreme_mem_bound*` value --
on an extremely memory-bound kernel, ALU-pipe signals are mostly noise
regardless of direction. (`tier`/`low_min_pct`/`mid_min_pct`/`roofline_pct`
are no longer hidden from you in general — section 5 — but `category` is the
only sub-field with a *bottleneck-relevance* meaning; `tier` means
headroom-remaining, not bottleneck type, so it does not serve this check.)

**Verdict**: "poorly-tuned" (the hw signal points at a fixable
implementation/tuning gap -- prefetch, tile size, launch shape, a wiring bug)
vs. "structurally wrong" (the hw signal shows the new structure fighting the
kernel's actual bottleneck with no fixable gap in sight, e.g. adding DPAS to a
kernel whose `category` is `extreme_mem_bound_1000x`).

### Route: what to do next, given `search_phase` — with the dead-on-best cap in mind

The Route steps below are your guide **whenever you are not attacking the
best node** — voluntarily below the cap, or mandatorily once the cap binds
(3 consecutive attempts built on the best node; see `design_agent.md`'s
"Roofline access + the dead-on-best hard guard" — it is a CAP, not a floor:
below it, sticking with the best node is a preference; at it, leaving is
mandatory). While you keep the best node as your base (allowed below the
cap), the ROI-tiered strategy steers *what pattern* you attack it with
(`high` = keep refining it; `mid`/`low` = a fresh `macro` attack on the best
node itself is a legitimate response to the backtrack nudge). When
diversifying:

- **`early`** (<40% budget used): if no `promising_unfinished` ledger entries
  exist yet, prefer proposing 2-3 orthogonal `macro` directions before
  micro-tuning any single one (mirrors GEAK's "several MACRO bets in round
  1" -- cast a wide net while it's cheap to).
- **`mid`** (40-75%): prioritize clearing outstanding `promising_unfinished`
  ledger entries -- especially **grafting** an insight validated on a
  different branch onto a parked one (see the comeback mechanic below) --
  before starting a brand-new `macro` bet.
- **`late`** (>75%): stop starting new `macro` directions. Allow at most one
  last "comeback" attempt on a ledger entry if a strong new insight just
  landed elsewhere; otherwise switch fully to `micro` tuning of the current
  best accepted node to lock in what's already been found.

**ROI tier composes with `search_phase` (two axes, one rule):** the best
node's `tier` (from `roi_guard.best_tier`) sets the *diversification
appetite* — `high` = keep the best node as the default base even when
unlocked (leave only on a strong measured signal or a graft with a genuinely
new insight); `mid` = you may now revisit prior `macro` fork points (ledger
entries with remaining follow-up budget, historical structural forks), but
keep at least half your picks on the best branch; `low` = deliberately
diversify — the best node is near the ceiling, so favor the ledger's
outstanding `macro` entries and earlier forks (shallow-but-wide beats another
best-node tweak). `search_phase` then decides *what kind* of diversification
(above). And remember the **round-trip rule**: if the diversification
attempts produce no progress and the ledger has nothing actionable left,
return to the best node — the cap resets on your return (the streak is
broken by your departure), so you get up to 3 fresh attempts on it again
before it re-binds; that is fine, the best branch is where effort belongs
when nothing else is paying.

## 4. `ledger_action` — your proposal, driver applies it

Set on every `design_result` (required field, but `action: "none"` with
nothing else is the correct value on most attempts -- only set the rest when
you actually reflected on a regressed `macro` node this attempt):

- **`create`**: the regressed node you just diagnosed is structurally
  promising ("poorly-tuned" verdict) and worth protecting from being crowded
  out by unrelated leaves. Fill `direction_summary`, `hardware_signal_diff`,
  `next_action_hint`, and (optionally) your own honest `follow_up_budget_cap`
  guess -- see "Tier-derived cap" below for what happens to that number.
- **`follow_up`**: you're spending another attempt against an existing
  `promising_unfinished` entry.
- **`park`**: you're voluntarily deprioritizing an entry (not rejecting the
  idea, just not spending more budget on it right now) -- typically because a
  more promising direction opened up elsewhere.
- **`graft_comeback`**: reviving a `parked`/`promising_unfinished` entry using
  an insight gained on a *different, unrelated* branch since it was last
  touched (see the comeback mechanic below).

`status` is your own qualitative judgment (`promising_unfinished` / `parked` /
`rejected`) -- **you can never set it to `"validated"`; the schema itself
excludes that value.** Validation is objective (`verify.meta.workflow_target_met
=== true` on a later follow-up of this same entry) and is applied by the
driver automatically, overriding whatever `status` you propose that attempt.

You never propose a secondary, cross-entry global budget ceiling. If several
`promising_unfinished` entries compete for your attention in the same attempt,
resolving that is your own judgment call, same as every other backtracking
decision you already make.

### Tier-derived follow-up cap, explained but not exposed

Whatever `follow_up_budget_cap` you propose on `create` will be **silently
clamped** by the driver to a ceiling computed from calibrated,
category-specific thresholds you never see (derived from the current best
accepted node's `kernel_roofline_roi.tier` -- not the regressed node's own
tier, which reads artificially "high-headroom" merely because a fresh
regression is slow by definition). So propose a number reflecting your own
honest read of how many follow-up variations are genuinely worth trying on
this direction -- don't try to reverse-engineer or game a ceiling you can't
observe; a conservative low guess costs you real budget for no benefit if the
actual ceiling is generous, and an inflated guess is simply clamped down.

### Comeback mechanic

When `search_progress.consecutive_no_improve` is nudging toward
`max_no_improve` (see `design_agent.md`'s existing backtrack-nudge section)
and a `parked`/`promising_unfinished` ledger entry's `next_action_hint` could
plausibly now be satisfied by an insight validated on a *different* branch
since it was parked -- prefer `graft_comeback` on that entry over proposing an
unrelated brand-new direction. (This is always legal: the dead-on-best cap
only forbids base == the best node at streak >= 3 — it never restricts
spending attempts on ledger entries, and below the cap even that restriction
doesn't exist.) Example shape: a `macro` DPAS-rewrite entry was
parked with `next_action_hint: "revisit once register pressure is
resolved"`; a later, unrelated `micro` attempt elsewhere in the tree
independently discovers a tile-size/SLM-staging trick that resolves register
pressure -- graft that trick onto the parked DPAS entry's next follow-up
instead of starting over. This is soft guidance, not a hard rule -- your own
judgment about whether the insight actually transfers still governs.

## 5. Roofline-ROI access: what you may read, what it means

The old roofline-ROI blackout is lifted for **base-node selection strategy**:
you may read `<TRACE_DIR>/roofline.json` and the per-node
`verify.meta.perf.roofline_pct` / `verify.meta.perf.kernel_roofline_roi`
(`tier`/`low_min_pct`/`mid_min_pct` included) — but ONLY to steer *where*
attempts are spent (the dead-on-best gate context `roi_guard` and the tiered
selection strategy in section 3's Route, plus `design_agent.md`'s step 2a-2c).
**The "full effort" rule is untouched and unconditional**: no roofline number
may ever make you propose a lower-effort attempt — the attempt budget is the
only thing that should make the search less aggressive, never your sense of
"close enough to the ceiling". `category` additionally keeps its
Reflect-step role (section 3): a static bottleneck-type relevance filter for
`hw_profile` shifts — it means bottleneck type, unlike `tier`, which means
headroom-remaining and drives selection, not relevance. `impl_agent` never
sees any of this: its roofline access is limited to `bound`/`roofline_ms`,
and its only profile data is `DESIGN_RESULT.profiling_summary` (see
`impl_agent.md`).
