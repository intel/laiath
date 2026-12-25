Agent type: runner, or executor when the run is expected to take about 4 minutes or more (rule: docs/harness/executor-vs-runner.md)

# Card: fetch-parse (judgment-free command runner)

## Task
Run the commands named below, in order, and report the exit code and the raw output of each. The commands come from [01-fetch.md](../../references/01-fetch.md) and [02-parse.md](../../references/02-parse.md). Do not interpret results, choose between ambiguous targets, or declare anything stable.

## Inputs the dispatcher fills
- Source: `<archive path, URL or session directory>`
- Commands: `<numbered list copied from 01-fetch.md / 02-parse.md, with their arguments>`
- Work directory: `<empty directory under .laiath/tmp/ or <task>/scratch/>`

## Output path
Raw logs: one file per command, `<work directory>/cmd-<n>.log`, holding stdout, stderr and the exit code on the last line.

## Write allow-list
None beyond the scratch work directory above, written only by the commands you run. The runner and executor types have no write tool of its own. Never `/tmp`; write only inside `.laiath/tmp/` or `<task>/scratch/`.

## Read first
The two playbook files named under Task, only the steps you were handed.

## Return format
For each command: `cmd <n> | exit <code> | <log path>` and the last 20 lines of output when the exit code is not 0. Then one line `UNRUN: <n> <reason>` for any command you did not run. Pass untrusted extracts to `python3 -I` and give a path as an argument; never run an interpreter from inside an extracted directory. No conclusion, no recommendation.
