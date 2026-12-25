# Evidence grading and how to state a lesson

## Levels

| level | bar | how to write it |
|---|---|---|
| **observation** | seen once (1 node / 1 A/B) | "observed once: X (node 3, run R) — unconfirmed"; keep it in the most specific attempt log |
| **rule** | reproduced in ≥2 nodes, runs, shapes or kernels with the same sign | imperative + conditions + evidence + counter-example |
| **HW/tool fact** | measured by a probe with the method stated (clock locked, binary verified) | table row: quantity, value, probe, conditions |
| **trap** | a silent wrong result or a wasted-time mechanism, reproduced or root-caused | "symptom → cause → fix"; one occurrence is enough if the root cause is shown |

## Count independent reproductions only

Resumed or copied runs (`resumeFromRunId`, a run dir copied as `<name>_v2`, `_v3` ...) repeat
the parent run's nodes byte-for-byte: the same node id, parent, pattern and result appearing
in 3 runs is **one** observation. `run_digest.py` marks such rows `= <first run>`. A
reproduction is a *new* measurement: different node / run / shape / kernel reaching the same
sign. Chains of resumed runs repeat every earlier node downstream — count each node once.

## Every number needs its conditions

State the conditions the source recorded for the measurement (hardware, software stack,
build/config mode, problem shape, data state, timing method, correctness gate, reference
used for any percentage) — copy them from the source, do not assume them. If the source does
not record a condition that could plausibly change the result, say "condition unknown"
instead of filling it in.

## Distrust impossible or too-good numbers

A result above its own stated ceiling, a reference/probe that reads below an already-validated
result, or an ablation that is faster than its own floor: treat it as a **measurement
problem** first and look for the cause in the source (what was actually measured, whether
work was skipped, whether the setup matched). Record the cause as a trap once found; never
record the number as a result.

## Superseded, not deleted

When new evidence contradicts skill text: keep the old statement, mark it
`**Superseded (date, by what)**:` with the new value and a forward pointer, or move it into a
"kept for the record" note. Readers of old runs/memories must still be able to reconcile.

**A wrong "fact" is usually copied.** Numbers from a HW skill get repeated in summary tables
and budget notes of other skills. When one is corrected (by a measurement, or by an
architecture statement from the user — a valid source; record it as such), grep the whole tree
for the old value and fix every copy, keeping the superseded marker in the canonical place.

## Infra noise is not evidence

- A transcript ending in `[Request interrupted by user]` is normally an aborted API call
  (gateway 5xx, quota, dropped stream), not a human decision. Check the timeline: the next
  attempt's API errors, and whether any human message or keypress happened at that moment.
- A node with a design but no verify (crashed or killed impl) is **unmeasured**, not negative.
  Check whether a later node re-issued it before drawing any conclusion about the direction.
- Node files can be inconsistent (self-parented, missing sections); report them as tool/driver
  findings, not as search results.

## Negative results are first-class

"Tried X, it lost by Y under Z" is as valuable as a win — it prevents re-trying. Put them in
the specific skill's attempt log (table: idea, result, base it was tried on, note). A negative
result is only as general as the bases it was tried from (see Local optima).

## Local optima

Every attempt is measured relative to its parent, so every conclusion is conditional on the
path that led there.
- **"No gain" is "no gain from this base".** If all children of a node lost, that node is
  a local optimum for those changes — it does not show the changes are useless. Write it as
  "tried on base X: no gain", never as "X does not help".
- **Negative rules need ≥2 structurally different bases** (different branches of the tree,
  different runs or kernels). One plateaued subtree is one observation.
- **Compare branches, not only parent→child.** A branch that improved step by step can still
  be dominated by a sibling branch from an earlier node; report the best of each branch and
  which branch won, and note when a branch was abandoned early (it may not have been
  explored enough to be called worse).
- **Positive chains are path-dependent.** A step that helped late in a chain may not help
  first, and vice versa; record the base each step was applied on.
- **Do not freeze the current best.** Phrase results as "best found so far under these
  conditions" and list unexplored or abandoned directions next to them, so later work does
  not treat the plateau as a ceiling.
- **Noise vs signal.** Effects inside the run's own repeat-to-repeat spread are not lessons;
  when the source shows such a band, record the band, not the sign.

## Attribution

Say who/what measured it (probe, node, conversation date). No user names or personal fork
URLs in skill text; perf numbers are fine inside this internal repo.
