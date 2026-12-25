# Finding patterns across nodes, runs and conversations

## 1. Normalize every attempt to one row

`(dimension changed, base it was applied on, context/conditions, effect, evidence)`.
Name the dimension by *what actually changed in the code* (diff parent vs child source),
not by the attempt's title; take the dimension vocabulary from the sources themselves
(design rationale, tunable parameter names) rather than from a preset list.

## 2. Compare siblings before comparing to the root

Children of the same parent share everything except the change → their accept/reject,
`speedup_over_base`, `hw_profile` and ISA differences are causal evidence. A comparison
against node 0 mixes many changes. In a chain (each node accepted on top of the previous),
use consecutive pairs.

## 3. Sign consistency = rule; size/sign drift = noise or interaction

For one dimension, collect its effect under different parents / shapes / runs:
- same sign everywhere, size roughly stable → candidate **rule** (state the context range);
- same sign, size varies a lot → rule with a **condition** (find the variable that predicts size);
- sign flips → **interaction**: find the condition that flips it, record both sides;
- ±small with no pattern → **noise band**; record the band itself (a large noise band is a
  lesson about how to measure, e.g. that grids beat single A/B steps there).

## 4. Always look for the counter-example

A lesson without its failure condition gets over-applied. Search the sources (other
branches, other runs, existing skill text) for a case where the same change had the
opposite sign, and write it next to the rule. If an existing skill states a rule that the
new evidence contradicts, that is a counter-example for that skill (mark, don't overwrite).

## 5. Separate method lessons from kernel lessons

- *Method*: how the cause was found (ablation ladder, L2-resident run, `%tsc`, SWSB slack,
  knob grids, cross-check against an independent kernel). Kernel-independent → method skills.
- *Kernel*: what the cause was and what fixed it → the kernel/format skill.
- *HW fact*: a number about the machine (latency, rate, size, limit) → HW skill.
- *Tool/driver fact*: a tooling failure or workaround → toolchain skill.

## 5b. Order of attack: what was left on the table

For each step of the best chain, note the time the measured profile said was removable at that
point (per phase / per stage) and which direction was taken. A late big step that the earlier
profile already pointed at is a **process lesson** (ranking of directions), separate from the
kernel lesson itself.

## 6. Aggregate across runs before promoting

Keep a per-update scratch table (in the report to the user, not in the skills) of every
candidate with "seen in: run/node, run/node, conversation X". Promote a lesson one level up
only when it appears in ≥2 different kernels/families; until then it stays in the specific
skill, possibly with a note "candidate for <upper skill> if seen elsewhere".

## 7. What the workflow itself already distills

Design nodes already carry `prior_attempts_considered` and `reflect_route`, and
`structural-direction-management` governs in-run reflection. This skill is the *cross-run,
offline* layer: it turns those per-run judgments into durable skill text. Do not duplicate
in-run rules here; do not change how agents reflect (roles are out of scope).

## 8. Local optima in the tree

Read the tree shape before reading results (`run_digest.py` prints sibling groups, branch
bests and plateaus):
- a node whose children all lost = plateau for those changes at that base;
- branches from the same ancestor: compare their bests; the losing branch's late steps are
  only "no gain from that base";
- a branch stopped after one or two attempts is *unexplored*, not *worse*.
Apply the "Local optima" rules in evidence-rules.md before turning any of this into text.
