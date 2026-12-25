Agent type: check

# Card: verifier (cold start)

## Task
Verify a fix or an audit result as a cold-start reviewer. Read only the artifacts and the transcript named below. The dispatcher gives no conclusion of its own; reach yours from the raw rows and the live source. Judge each finding as confirmed, corrected, downgraded, UNVERIFIED or new.

For a pause/stop gate, follow [pause-stop-verify-replay.md](../../references/pause-stop-verify-replay.md): the dispatcher's execution agent (`runner` or `executor`) executes `.laiath/scripts/gate_replay.py` and gives you the raw report path. You read the report and the sampled rows; you do not run it.

## Inputs the dispatcher fills
- Artifacts: `<paths: findings, fix diff, ledger>`
- Transcript or corpus: `<paths>`
- Replay report (pause/stop only): `<path from the execution agent>`
- Review mode and scope: `<CHECK-MODE line>`

## Output path
`<task>/check-findings.md`

## Write allow-list
`<task>/check-findings.md` and `<task>/design-alignment.md` answers, as the check agent allows. No code, no testset edit.

## Read first
[appendix-agreements.md](../../references/appendix-agreements.md) and [appendix-failure-patterns.md](../../references/appendix-failure-patterns.md), then the artifacts.

## Return format
One row per finding in `check-findings.md`: severity, pointer, verdict and a disposition. A LOW ends with `| FIXED: <what>`, `| REBUTTED: <evidence>` or `| DEFERRED <class>: <reason>`. A count you could not recompute is `UNVERIFIED`. Final line: `VERIFIER: clear` or `VERIFIER: findings <n>`.
