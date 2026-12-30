# Kernel reuse levels G0–G7 and the per-round re-visit

Used by `kernel-perf-optimization` Step 0b for every perf point, decode **and prefill**. It decides how
much new kernel work an op gets; it never designs kernel internals (that is kernel_optimizer (KO), or
`kernel-design-impl` reading KO skills). The decision may decline the lower levels, with a reason.
The candidates of a perf-followup round are the open **mandatory items** (`laiath-optimization-mandatory-items.md`)
plus the profiled hotspots; §5 sets their order, §6 the round's optimization batch (cost budget), §3 the item ledger
that keeps G per item.

## 1. Scan (one candidate table per op)

Scan both trees, not only LAIATH:

- **LAIATH kernels**: `laiath/crates/laiath-kernels/sycl/` and the call sites in `laiath-engine-base`
  (entry symbol, formats, shape guards / dispatch conditions, GRF mode and DLL: main or LGRF).
- **KO skills and assets**: the KO index `skills/optimization/kernel_optimizer/skills/kernel/kernel-developing/
  kernel_specific_skills/SKILL.md` and, for prefill, its `references/prefill-routing-by-op.md` (op → skill →
  main lever); each routed skill's `assets/` kernels; pilot winners under
  `skills/optimization/kernel_optimizer/workflow/pilot_cases/`. Search the tree (`grep -rl <op> ...`), do not
  rely on `.harness/INDEX-kernel.md` alone (it is a fixed manifest and lags the tree).

Candidate table columns: candidate (path + entry or skill + asset), op / format / shape class it covers, what
keeps it from this shape (guard, interface, paging, layout, format), its measured % of own roofline if known.

## 2. Levels (pick one per op, record why)

| level | what | who | when |
|---|---|---|---|
| **G0 route** | an existing kernel covers the shape; only a guard or dispatch keeps it off | `kernel-design-impl` (routing change only) | the candidate's measured % already meets the target |
| **G1 small update** | a template parameter or shape case; other instantiations stay bit-identical | `kernel-design-impl` | right design, missing only a case |
| **G2 port a KO asset** | adapt an asset kernel or pilot winner: interface, paging, layout glue; core design unchanged | `kernel-design-impl`, reading the asset's KO skill | op and shape class match; only integration differs |
| **G3 write in LAIATH with KO skills** | a new kernel from the routed KO skills, keeping each skill's main lever; no KO workflow run | `kernel-design-impl` | no candidate fits, but a KO skill covers the op well enough |
| **G4 KO run, lite** | `meta.lite_mode: true`, **no** `budget.attempts` (an explicit budget turns lite off) | main runs `Workflow()` from this agent's contract | simple kernel (one roofline side dominates) and a small gap, or G3 is not expected to reach the target |
| **G5 KO run, budget 6** | `budget.attempts: 6` | same | moderate gap; known skill family with a clear lever |
| **G6 KO run, budget 10** | `budget.attempts: 10` (the default) | same | large gap or a new structure |
| **G7 KO run, budget > 10** | the number stated in the contract and the report | same | G6 ended below target, the e2e gap is still large, and CEILING says the target is reachable |

Skipping levels needs a reason (e.g. G3 → G6 for a structural gap). The record names the candidates checked,
the level, the KO skills to read (for G2–G3) or the contract (G4–G7).

### KO entry rule (binding)

- **"KO asset" gates G2 only.** A KO asset is a kernel file under a KO skill's `assets/` or a pilot winner. "No
  KO asset" rules out G2 and nothing else: it is never a reason against G4–G7. A KO run designs and implements a
  new kernel from the hotspot contract; its baseline is the existing LAIATH kernel (`baseline.kind:
  existing_kernel`), so no asset is needed. The scan also lists the nearest KO skill for the shape class (e.g. a
  small-M fp4 GEMV skill for an fp4 MoE at decode / verify rows), not only exact op matches.
- **Kernel-bound ops escalate to KO when lightweight levels stall.** An op whose time is one GEMM / GEMV / MoE /
  SDP kernel (not glue, launch count, copies or host work) and whose measured % of own roofline is at least 10
  points below its target starts at G5 (gap up to 20 points) or G6 (larger gap, or a new structure) directly only
  when (a) the ledger already holds a lightweight round (G0–G3 or a retune) on that op that ended below target, or
  (b) the profiling CEILING or a recorded decision names the gap structural (a new structure is needed).
  Otherwise it starts at the lowest level that can reach the target (G0–G3). Picking G3 despite (a) or (b) needs
  a named KO skill whose main lever is expected to reach the target, stated in the record.
- **One G3 per op** (the §3 step 3 escalation made explicit for G3: the next level skips G4). After a G3 or a retune of the same
  kernel that ended below target (integrated or not), the
  next round on that op is G5 or higher (§3 step 3; §4: "G3 twice ... → G6, not a third G3"). A fallback written
  into a G3 brief ("report back for a G4 KO run") is that next round.
- **Glue, launch-count, copy and host tracks** stay G0–G3 (Step 0c of `kernel-perf-optimization`); a decode
  host-submit bound that graph replay and small-op fusion did not close goes to a KO megakernel run (G5+).
- **Who runs it.** A `run` round goes through `kernel-perf-optimization`, which writes the level record and the
  KO launch args (G4–G7) or the `kernel-design-impl` brief (G0–G3). Main does not dispatch `kernel-design-impl`
  directly for a perf round. In a perf session the recorded `run` answer is the request for `Workflow()`
  (AGENTS.md hand-off duty (a)); no separate confirmation is asked.

## 3. The ledger and the re-visit (every perf-followup round)

Keep `perf-reuse-ledger.md` in the task directory, one row per **item**: an op, a mandatory item id (`PF-n`,
`DC-n`, `SD-n`), or a new item found later (give it an id). It is the persistent ledger across rounds:

| op | item | phase | level | G history | kernel / commit | measured % own roofline | target % | e2e ms left | round | reason | next level | contract |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

`level` is the item's current (highest) G, or `non-kernel`, or `n/a: <reason>`; `G history` lists the level per
round, e.g. `r1 G1, r3 G5`. The first two columns keep the old reader working: `op` = what the round touched,
`item` = the item id (same as `op` for a plain hotspot). Rules checked against this ledger (binding):

- **First round: every mandatory item has a row** with a decision (G, `non-kernel` or `n/a` + reason), implemented
  or not.
- **Monotonic G**: an item's level never goes down. An item that was done at some G and still has headroom later is
  re-opened **above** that G; the same or a lower G is refused. `non-kernel` items re-open as a kernel level or as a
  second non-kernel change with a new reason. Exception, a bisect-revert (§6 step 5): an item reverted only as
  part of a half that was later cleared, or whose failure did not reproduce, comes back at its previous G; an item the
  bisect names as the cause re-opens above it.
- **Combined items** (one change spanning several items or ops): every part's row gets the change's G = the highest
  G among the parts.
- **New items** (not on the mandatory list) get a row and a G when they are first chosen.

Write or update the row when a round's result is known (integrated or not): the level tried, the result and the
next level. `next level` is filled then: the level the op takes if it comes back. `contract` is the
repo-relative path of the saved KO input contract / launch-args file for G4–G7 rows, `-` otherwise. At the start
of each round,
before taking the round's perf point:

1. Re-read the ledger.
2. An op is **re-opened one level up** when all three hold: it is below its target; its remaining e2e gap is
   ≥ the round's threshold; the profiling CEILING lines do not say "target out of reach".
3. A re-opened op competes with the new perf points by remaining e2e ms (binding). A re-opened op whose
   remaining e2e ms outranks the round's named point is a candidate of this round's OFFER. The OFFER record
   (`decide.py record`) names the re-opened ops and either chooses one (level = ledger level + 1, not the level
   that already failed) or states why not. The offer record id is written into the ledger row's `reason` column.
4. Stop escalating at G7, at "target out of reach", or when the gap falls below the threshold.

### Contract and launch-args files are kept

For G4–G7 the Input Contract and the launch-args JSON are saved under `<task>/scratch/ko-r<round>/` (not
`.laiath/tmp/`, which is swept after 24 h), with the run id in the file name. The ledger `contract` column and
the report cite that path; the KO run directory pulled back by `ko_exec.sh get` goes next to it. A file is never
rewritten after launch: a changed contract is a new run id.

## 4. Worked mapping (Qwen4-35B-A3B 4K prefill, B70; the run did not use these levels)

- dense Q8_0: G0 / G1 (dequant + oneDNN, pair GEMM), 146–167 TF → done.
- single chunk: G0 (routing / chunk size) → done.
- QSA FA prefill: G3 (a copy of a dense HD 256 kernel), ~48% of peak → re-visit at G5 / G6 with the KO skill's
  main lever (GQA group on M), not another G3.
- IQ4_XS MoE gate_up: G3 twice, 34%, second try negative → G6, not a third G3.
- Q4_K / Q5_K MoE gate_up: G3 + tuning, 50–54% → G5 if the gap stays above the threshold.
- HC up_collapse / combine_norm: G3, 70–90% → done.
- A colleague's IQ4 kernel: G3, accepted on its harness number; the in-engine acceptance
  (`skills/kernel/kernel_validation_skill.md`) would have caught the 256-GRF loss in the same round.

## 5. Order: mandatory items first, then together with the profile

`laiath-optimization-mandatory-items.md` §2 (binding): open mandatory items may be taken first, without waiting
for a profile (the symptom check and the gap check pick the G); otherwise open mandatory items and profiled hotspots
compete by remaining e2e ms and the gap decides the G (§2 KO entry rule). Round 1 scans every mandatory item (§3).

## 6. Optimization batch: cost budget 1.0, mini-tests, one full test

An **optimization batch** is the set of items one `perf-followup` round implements; it ends with one full test.
Terms: an *epic* is the whole task (`docs/architecture/epic-summary.md`: stages, each with a quality and a perf
session); a perf session ends with the `perf-followup` loop of at most 5 prefill + 5 decode *rounds* (plateau 3,
unchanged); each round has one optimization batch. Each batch has budget **1.0**:

| item | cost |
|---|---|
| G0, G1 | 0.1 |
| G2, G3 | 0.2 |
| G4 | 0.5 |
| G5, G6, G7 | 1.0 |
| non-kernel work (pure host change, pipeline adjustment, host-side fusion, policy) | 0.5 |

1. **Pack** items into the batch by the §5 order until the total would exceed 1.0 (a G5-G7 run fills a batch alone;
   one G4 + up to five G0-G3 items; two non-kernel items; ...). A combined item costs the cost of its highest G.
   **A KO item (G4-G7) is charged by what the run actually spent, not by its plan.** When the KO run ends, re-charge
   it from its result's `budget_used` (KO attempt units): at most 2 (a lite-sized run) -> the G4 cost 0.5; more than
   2 -> 1.0. The plan table keeps both (`planned G6 1.0 -> spent 2.0 units -> charged 0.5`), and the freed balance
   goes back to this round's batch for the next items by the same packing rule. Example: a G6 run planned at budget
   10 that ends at 2 (stopped, or its budget lowered) costs 0.5, leaving 0.5 for one G4 or up to five G0-G3 items.
   **Changing a running KO run** (KO `workflow/user_discipline.md` Rule 16), softest first: (a) lower or raise its
   budget by writing `{"budget": N, "by": ..., "reason": ...}` to `<RUN_DIR>/control.json` -- the round in flight
   finishes, the run ends at `budget_used >= N` with the usual best-node pick and integration; (b) `{"stop": true}`
   -- the round in flight finishes, then the best node is integrated and the run ends; (c) kill the workflow only
   when it is truly urgent -- no wrap-up, the caller restores the clock and decides what to keep. Record which one
   was used, and why, in the plan table and the ledger row.
2. **Plan table** `<task>/perf-batch-r<round>.md`, written before the first item starts and filled as items finish:

   | item | op / point | G | cost | mini-test | mini result | integrated | full-test result |
   |---|---|---|---|---|---|---|---|

   with a last line `total cost <sum> / 1.0`, the full test planned and, at the end, its result and any revert.
   The OFFER record of the round (`decide.py record`) names the items and the total; ledger rows (§3) cite the
   plan file.
3. **Mini-test between items** (as light as possible, never the full e2e): kernel items - the ULT / bitwise or
   tolerance contract of the changed op (rows test, R2R where it applies); host / pipeline items - one short-request
   smoke plus the greedy-text md5 against the previous build (bitwise changes must keep it); policy items - unit
   tests plus one forced-setting run. A failed mini-test drops or fixes that item before the next starts.
4. **One full test at the end of the batch**: the perf points of the session, the per-round accuracy gate
   (`.claude/agents/references/plan-epic-and-stage-modes.md`, perf session: md5 + equivalence tests for bitwise
   batches, the near-tie logit flip check of `docs/features/model-forward-contract.md` §5.6 otherwise; no BFCL inside
   a round) and the Step 4 review gate of `kernel-perf-optimization` (R2R >= 2x, full-domain check). Then
   `epic.py perf-followup <child> --run-result ...` once for the round.
5. **Full test failed: bisect-revert.** Revert half of the batch's items, rerun only the failing part of the full
   test (perf points for a perf miss, the flip check for an accuracy miss; never BFCL), keep halving, then test the
   remaining suspects one by one. Items sit behind default-off switches, so a bisect step flips switches on one
   binary, no rebuild; a batch holds at most about six items, so two or three steps find the cause. Record each
   revert in the plan table and the ledger (the reverted item keeps its G history; when it comes back it is
   re-opened under the §3 rules, including the bisect exception).
