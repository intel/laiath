# Runtime assumptions (RA) - measured cost

Design: `.laiath/tasks/10-30-harness-plan-runtime-assumptions/plan.md` §6 (RA table, `validation_status.py ra`,
RA verify/dispositions, implement gate). This file holds only the cost table that the PR body copies.

## Measured cost

Dollar cost is not recorded per spawn by the subtask ledger (it holds tool calls and start/end times), so each
row states what was measured: bytes, calls, seconds. Measured at HEAD 925e148bf.

| change | value | how measured |
|---|---|---|
| plan RA table (every task) | this task's plan.md `## 5. Runtime assumptions` = 3987 bytes over 68 lines (of 42433 bytes total); the no-RA form (heading + `none: <reason>`) is 42 bytes, so the table adds 3945 bytes (9% of this plan) | `sed -n 82,149p plan.md \| wc -c` and `wc -c plan.md` in the task dir |
| red-team RA duty (testset mode) | new-duty replay on the b75 plan r11: 32 calls, ledger interval 7 min 30 s (20:42:54Z to 20:50:24Z), 427 s agent-reported duration (scratch task ledger `.laiath/tasks/10-30-b75-replay-control/subtasks.json` item t2; report `runs/replay-b75/testset-redteam.md`, 12353 bytes, 16 non-empty lines, written 04:50:24 local); control replay (old duty, same plan): ledger t23 ran 15 min 29 s (19:24:05Z to 19:39:34Z), report 20089 bytes, 28 non-empty lines; the earlier control spawn t21 made 40 calls in 74 s (its output dir is kept as `replay-b75-control_invalid-headtree`) | `python .laiath/scripts/subtasks.py show t21 t23` fields (this task) and item t2 of the scratch ledger; fields `actual_calls`, `created_at`, `ended_at`; `wc -c runs/replay-b75*/testset-redteam.md` |
| `ra` step in the pre-implement runner (this task's RA-1..4, machine local) | RA-1 under 1 s, RA-2 1 s, RA-3 17 s, RA-4 43 s: 62 s from first start (20:13:58Z) to last log write (20:14:59Z); the dispatching runner (t32) took 3 calls, 1 min 55 s end to end; suite `ra-record` alone (V01) ran 9 s | `ra-results.json` `ts` fields and `runs/ra/RA-<n>-*.log` file names; ledger t32; `runs/job-20261029T202246Z.log` V01 secs |
| base boot for a GPU task's `ra` step | not measured: no GPU task this round (this task's RA rows are all `machine: local`) | n/a |
| L2-RT RA dispositions (only when an RA fails) | not measured: all four RA rows of this task returned `ok`, so no RA disposition spawn ran | `ra-results.json` outcomes (RA-1..4 `ok`) |
| task with no RA command | no `ra` runner call: `ra` prints `RA none`; plan carries only the heading plus the one-line `none: <reason>` (42 bytes) | `plan.md` section 6.1 contract (`none:` form); not run this round |
