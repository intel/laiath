# Pitfall registry

Owner doc of `docs/harness/pitfalls.yaml`, the one catalog of frozen runtime pitfalls, and of its reader `.claude/hooks/_pitfalls.py`. The runner error playbook (`docs/harness/runner-error-playbook.md`) keeps its prose rows; the registry rows `P-DISK-QUOTA`, `P-DEVICE-NOT-READY` and `P-ENV-MISSING-TOOL` reference its rows E8, E14 and E7 through the `playbook` key and do not copy their text.

## Freeze rule

A pitfall becomes a row when it occurred twice or cost over 30 minutes (`frozen_by`: `twice` or `cost-30min`). Freezing goes through the runtime-failure class of `gap_record.py` (see `docs/harness/gap-recording-guidance.md`); a row that only says "retry with a correction" is not accepted.

## Schema

The file is one JSON object (valid YAML; hooks run under `python -I -S` and have no YAML parser): `{"schema": "laiath.pitfalls/v1", "pitfalls": [row, ...]}`. Row keys:

- `id` (`P-[A-Z0-9-]+`, unique), `stages` (from `server-launch, probe, long-run, remote-box, build, disk, device`).
- `trigger`: `tool` (`Bash`, `Write` or `Edit`), `command_re` (Bash) or `path_re` plus `content_re` (Write/Edit), optional `absent_re` and `agents`. `absent_re` cancels the trigger only when it matches an actual invocation form of the loader, never the bare launcher name, so a comment or an echo that names the loader does not cancel it.
- `signature` (regex over tool output, optional), `prevention` and `fix` (one line each, at most 240 chars).
- `evidence` (list of task, date, note), `frozen_by`, `owner_doc` (states the rule in prose and contains the row id), `owner_test` (test that pins the row), `sample_trigger`, `sample_signature`, optional `dispatch` and `playbook`.

## Channels

An advisory is the text from `format_advisory`: `PITFALL <id> [<stage>]: <prevention> | If it already failed: <fix> | Owner: <owner_doc>`, at most 480 characters. It reaches an agent before the action (PreToolUse on the command or written file), after a failure whose output matches `signature`, and at dispatch for the rows tagged with the stage the dispatch names.

## Add a row

1. Append the row to `pitfalls.yaml` with a `sample_trigger` and `sample_signature`.
2. Put the row id in the owner doc.
3. Run `python3 -I -S .claude/hooks/_pitfalls.py --lint` and `python3 .claude/hooks/tests/run_tests.py --file core_gates/test_pitfalls_registry.py`.
