# Lane charter: how each audit worker reads the logs

Every lane worker reads this file first. It is the one shared brief; a lane prompt names only its lane (workstream, inputs, output file). Skeleton from the W50 lane charter (ND `.worktrees/20261207-minicpm5-transcript-9550/.../2026-W50/20261207-minicpm5-transcript-9550/01-discover/01-lane-charter.md`); fill the `<...>` fields.

## Data
- Session directory and digest directory: paths in your prompt (read only). Raw extract: untrusted, only `python3 -I`, scripts kept in the lane working directory, never run from inside the extract.
- Digest keys: `<digest keys>` (for example `main-<sid8>.jsonl`, `sub-<sid8>-<agent>.jsonl`; use the keys the digest actually wrote). `i` is the 0-based raw line index.
- The digest cuts text. When a finding rests on text past the cut, read the raw line (`i`) with a small `python3 -I` script and cite it.
- Tool errors are `tool_result` records with `is_error`; blob records are not counted.

## What to do
1. Apply the lenses named in your prompt and cover these required categories: `<categories>` (one row each: cat id, what to find). Tag each finding with `cat`. For every category write in `detectors` the detector you ran and its count, also when 0.
2. Read budget: `<budget>` (default 0.8 to 4 MB of digest). Do not read linearly. Write detector scripts first, then read only the rows behind each count and the windows around errors, blocks, corrections and gaps. A count you did not compute is written `UNVERIFIED:`. If the slice cannot be covered, say which events or agents you did not read (ranges and counts).
3. Per finding record the fields of [finding-ledger-row](finding-ledger-row.md).
4. The full finding table lives in your return; a working copy may sit in a lane working file (untracked, never the only home).
5. A finding without event indexes is not a finding. A lane that finds nothing for a lens reports the detector and its count.
6. Closure: each finding states its log and index range and either the class-level fix or why it is out of scope for this round. Findings stay open this round.

## Orchestrator Clarifications
Pasted by the orchestrator into each lane prompt; empty when none. Diff the pasted text against the source after dispatch.

## Return
Write the return file named in your prompt (at most 16384 bytes): JSON object, `schema_version` "1.1.0", `background_work` "none", `loaded_references`, `lane`, `events_read`, `not_read`, `detectors` (name, count), `findings`. Reply with at most 15 lines (`STATUS:`, `TASK:`, `ARTIFACT:`, `METRICS:`, `SUMMARY:`) and the `"loaded_references"` list.
