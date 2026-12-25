Agent type: research

# Card: auditor (one lane of a telemetry audit)

## Task
Audit one lane of the telemetry source and write findings. Read the lane charter first ([lane-charter.md](../lane-charter.md), filled by the dispatcher). Run the detector scripts before reading raw rows. Rebuild findings from the raw rows before opening any earlier report.

## Inputs the dispatcher fills
- Lane: `<nn>-<lane name>`
- Charter: `<path of the filled lane charter>`
- Digest or source slice: `<paths, byte budget>`
- Orchestrator clarifications: `<pasted block, may be empty>`

## Output path
`<task>/scope/research-<nn>-<lane>.md`

## Write allow-list
Only `<task>/scope/research-<nn>-<lane>.md` (the research agent's allow-list: `scope/research-*.md`). No code, no hook, no other task file.

## Read first
The charter, then the detector scripts named in it, then the raw rows. Open [appendix-agreements.md](../../references/appendix-agreements.md) for standing rules and [appendix-failure-patterns.md](../../references/appendix-failure-patterns.md) for method defects to avoid.

## Finding fields
Each finding has: category, pointer (file and row indexes), count, lens, layer, cause class, origin rule, siblings, fix, test idea, state. A finding without event indexes is not a finding.

Any count you did not compute from the rows is written `UNVERIFIED: <what is missing>`. A summary or an earlier report is not a source for a count.

## Return format
Return JSON of at most 16384 bytes: `schema_version` "1.1.0", `background_work` "none", `loaded_references`, `lane`, `events_read`, `not_read`, `detectors`, `findings`. Untrusted extracts run with `python3 -I`.
