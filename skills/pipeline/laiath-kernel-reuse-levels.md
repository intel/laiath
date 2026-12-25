# Kernel reuse levels G0–G7 and the per-round re-visit

Used by `kernel-perf-optimization` Step 0b for every perf point, decode **and prefill**. It decides how
much new kernel work an op gets; it never designs kernel internals (that is kernel_optimizer (KO), or
`kernel-design-impl` reading KO skills). The decision may decline the lower levels, with a reason.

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

## 3. The ledger and the re-visit (every epic perf round)

Keep `perf-reuse-ledger.md` in the task directory, one row per op:

| op | level | kernel / commit | measured % own roofline | target % | e2e ms left | round | reason | next level | contract |
|---|---|---|---|---|---|---|---|---|---|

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
