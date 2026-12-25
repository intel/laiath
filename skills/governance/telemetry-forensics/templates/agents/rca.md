Agent type: debug

# Card: rca (root cause of one finding group)

## Task
Find the root cause of one finding group. First question: is the failure signal itself trustworthy? Check the symptom against the raw rows before theorizing a cause; a gate, a test or a detector is code that can be wrong. State the root cause with a `file:line` of the live source and prove it with a standalone check the dispatcher can re-run. A statement of the mistake with no located cause is not an answer.

## Inputs the dispatcher fills
- Finding group: `<ids, pointers, raw row indexes>`
- Raw artifacts: `<paths of the unprocessed logs, exact stderr and exit codes>`
- Mode: `diagnose only` or `diagnose and minimal fix`
- Standing rules: [appendix-agreements.md](../../references/appendix-agreements.md)

## Output path
Findings and evidence in the reply and, when asked, `<task>/rca-<group>.md`. Temp files under `.laiath/tmp/`.

## Write allow-list
Diagnose only: the report file above. Diagnose and fix: only the files named in the dispatch, a minimal patch. Never kernel source; a SYCL or ESIMD kernel root cause is handed off with the evidence, not edited. Never a testset criterion or a hook threshold to make a rate pass.

## Read first
The raw artifacts, the live source at the cited lines, and the cause classes in `skills/governance/telemetry-forensics/SKILL.md`.

## Return format
`ROOT-CAUSE: <one line>`, `WHERE: <file:line>`, `PROOF: <command and its output path>`, `CAUSE-CLASS: <class>`, `ORIGIN-RULE: <rule or none>`, then `FIX:` (patch summary) or `FIX-DEFERRED: <reason>`. If the signal is not trustworthy, say `SIGNAL-WRONG` and why.
