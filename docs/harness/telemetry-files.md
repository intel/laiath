---
type: reference
---
# Harness telemetry files: which hook writes which file, and how to keep a run

Version 0.2. This page is the owner of the file map below. The row schema of a harness-gap row is owned by
`docs/harness/gap-recording-guidance.md`; the claim ledger row shape is owned by `.claude/hooks/_claim_ledger.py`; the
option-pipeline event and ledger shapes are owned by `.claude/hooks/_option_pipeline.py` and
`docs/harness/option-pipeline-v2.md`. This page does not restate them.

Every statement below was read in the current hook sources named in each row.

## 1. Which hook writes which file

All paths are under the repository root (`CLAUDE_PROJECT_DIR`, else the current directory).

| File | Written by | What a line is |
| :--- | :--------- | :------------- |
| `.laiath/.claim-ledger/<session>.jsonl` | the claim hooks, through `_claim_ledger.append` and the batch writer in the same file | one claim row (`seq`, hash chain, `kind`, `claim_id`, `owner`, `data`) |
| `.laiath/.claim-ledger/gaps.jsonl` | `_claim_ledger` | an event that could not be written to the ledger |
| `.laiath/telemetry/events.ndjson` (or `telemetry_local/events.ndjson` when that folder exists) | `_claim_ledger._emit_telemetry`, after every written claim row; `_hook_errors.record_hook_error`; and `_hook_errors.record_deny`, called at every deny or block decision of a gate hook | the `claim.<kind>` mirror of a claim row; a `hook.error` line for a hook-internal error; a `hook.deny` line for one deny or block (the platform's own `sleep` guard is not a repo hook and writes nothing, see the notes) |
| `.laiath/.option-pipeline/events.jsonl` | `option-pipeline-auq.py`, `stop-gate.py`, `option-pipeline-conduct.py` and `claim-bypass-approval.py`, through `write_event` | one hook decision (the Stop hook writes `hook: stop-gate` since the Stop hook rename; older rows carry `option-pipeline-stop`, readers accept both) |
| `.laiath/.option-pipeline/ledger.jsonl` | `stop-gate.py`, through `append_ledger` | one recorded decision of a session |
| `.laiath/.hook-errors.jsonl`, or `<session-bound task>/hook-errors.jsonl` | `_hook_errors.record_hook_error` | one hook-internal error record |
| `.laiath/telemetry/gate-denies.jsonl` | `protected-path-gate.py` | one deny of that gate |

Notes on the rows above.

- The mirror is complete: `_claim_ledger._emit_telemetry` is called from both the single-row writer and the batch writer
  (`read:.claude/hooks/_claim_ledger.py`, the single-row and batch writers), and it writes an `events.ndjson`
  event for each row (`read:.claude/hooks/_claim_ledger.py`, function `_emit_telemetry`). It writes to every telemetry folder that exists and
  creates `.laiath/telemetry` when none exists, so a line lands twice when both `telemetry_local` and
  `.laiath/telemetry` exist. A failure to write the mirror is only noted; the ledger is the record.
- `option-pipeline-*` events need a valid session id: `write_event` returns without writing when it is missing
  (`read:.claude/hooks/_option_pipeline.py:2311-2329`). The ledger line is written by `append_ledger`
  (`read:.claude/hooks/_option_pipeline.py:2332-2349`), called from the stop hook
  (`read:.claude/hooks/stop-gate.py:168`). The pipeline folder is `.laiath/.option-pipeline`
  (`read:.claude/hooks/_option_pipeline.py:1825-1826` and the `STATE_DIR` constant).
- Gate denies: the path is `LAIATH_GATE_DENY_LOG` when set,
  a temp file under pytest, else `.laiath/telemetry/gate-denies.jsonl`; the file stops growing at 16 MiB
  (`read:.claude/hooks/protected-path-gate.py`, `DENY_LOG_MAX` and `_deny_log_path`).
- Hook errors: the path is `LAIATH_HOOK_ERROR_LOG`, else a temp file under pytest, else the session-bound task's
  `hook-errors.jsonl`, else `.laiath/.hook-errors.jsonl` (`read:.claude/hooks/_hook_errors.py:39-87`).
  `record_hook_error` also appends one `hook.error` line to `events.ndjson`, with the keys `event_name`, `timestamp`,
  `session_id` (empty when the payload has none), `hook`, `mode`, `key` and `count`
  (`read:.claude/hooks/_hook_errors.py:115-142`). Under pytest the line is written only when `CLAUDE_PROJECT_DIR` is set
  and `LAIATH_HOOK_ERROR_LOG` is not. A failure writing it changes neither the hook-error record nor the hook's exit code.
- Valid pauses: each gate that honours a pause (`stop-gate.py`, `stop-audit-enforcer.py`, `phase-audit-enforcer.py`,
  `check-gate-enforcer.py`, `audit-loop-enforcer.py`) appends one `valid_pause.hit` line with the keys `event_name`,
  `timestamp`, `session_id`, `hook`, `role`, `kind`, `open_work` (the count of open ledger work items at the closing, or
  null when unknown) and `user_msg` (16 hex characters keying the typed user message a `user-pause` release is bound to,
  else an empty string), so a release can be attributed later (`docs/harness/failure-attribution.md`).
- Hook denies: `_hook_errors.record_deny(hook, kind, payload, reason)` appends one `hook.deny` line with the keys
  `event_name`, `timestamp`, `session_id`, `agent_id`, `agent_type`, `tool_name`, `hook`, `kind` (`deny` for a
  PreToolUse deny, `block` for a Stop or SubagentStop block) and `reason` (its first 160 characters). It never writes the
  command, the file content or any other tool input. It writes only when `CLAUDE_PROJECT_DIR` names an existing folder
  that has `.laiath/` or a telemetry folder, never raises, and under pytest writes nothing when `LAIATH_HOOK_ERROR_LOG`
  is set. The O gate hooks call it at each deny or block site. Claude Code's own denial of a foreground
  `sleep N; <cmd>` poll ("Blocked: sleep ...", `docs/harness/long-validation-runs.md`) is a platform guard, not a repo
  hook: no repo file can log it, so it stays a reported event (agent report or transcript) for SIG-7 of
  `docs/harness/pause-rule-policy.md`.

## 2. Why `claim_id` is null for some rows

`claim_id` is null on a `child_launched` row and on an `agent_write_attempt` row by design, not by a lost value. The
observer hook writes both kinds with the claim id argument `None` (`read:.claude/hooks/claim-write-observer.py:55-67` and
`:103`: `L.append(root, session, hit[0], None, L.owner_key(...), hit[1])`), and the writer assigns an automatic id only
to the `declared` kind: `claim_id or (f"c{seq}" if kind == "declared" else None)`
(`read:.claude/hooks/_claim_ledger.py:541`). A `child_launched` row (an Agent or Task launch) and an
`agent_write_attempt` row (a write that touches a claim path) belong to no claim; join them to other rows by the `owner`
field, which every row carries.

## 3. What joins the claim log and the option-pipeline log

The only key the two logs have in common is the session id. A claim row has `claim_id`, `owner`, `seq` and a session
named by the file (`<session>.jsonl`) and by the mirror's `session_id`; an option-pipeline event or ledger line has
`session_id` and its own decision fields (`read:.claude/hooks/_option_pipeline.py:2338`: `v`, `ts`, `session_id`,
`lineage`, `decision`). There is no claim id in an option-pipeline line and no decision id in a claim row among the shapes
read, so a join on anything but the session id is a guess.

## 4. Which of these paths git ignores

`.gitignore` lists `.laiath/.hook-errors.jsonl`, `.laiath/.option-pipeline/`, `.option-pipeline/`, `.claim-ledger/`,
`.laiath/.claim-ledger/` and `.laiath/telemetry/` (`read:.gitignore`; `.laiath/telemetry/` was added to `.gitignore`
with `telemetry/` in `.laiath/.gitignore`). `.laiath/.gitignore` ignores `tasks/`
(`read:.laiath/.gitignore`), so a task folder and a task's `hook-errors.jsonl` are outside git. A write by a hook error
or by a hook deny (`record_deny` creates the folder when a project has `.laiath/`) therefore does not show as an
untracked folder.

Test runs. A hook test never points `CLAUDE_PROJECT_DIR` at the real checkout: a deny line written there would be
counted as a real event by SIG-3 and SIG-7 of `docs/harness/pause-rule-policy.md`. `smoke_plan_write_gate.py` (a script
test, not pytest, so `record_deny`'s pytest guard does not apply) runs the gate against a temp project root and checks
that the real `.laiath/telemetry/events.ndjson` did not grow. For every other test file, `run_tests.py` sets
`LAIATH_HOOK_TEST_CHECKOUT` to the checkout under test, and `_hook_errors` (`record_hook_error`, `record_deny`) writes no
telemetry line when the project root it resolves is that checkout (a hook run with no `CLAUDE_PROJECT_DIR` resolves to
the current directory, which is the checkout). A test that needs the line points `CLAUDE_PROJECT_DIR` at a temp folder.

Ignored means the files are not in a commit and are lost with the checkout. Keep a run you want to read later.

## 5. Keep a run with `archive_run.py`

`python3 .laiath/scripts/archive_run.py --task <task folder name> --dest <folder> [--root <repo root>]` copies the task
folder, `.laiath/.option-pipeline/`, `.laiath/.claim-ledger/` and `.laiath/telemetry/` to the same relative paths under
the destination, which is the layout `option_pipeline_audit.py --run <folder>` reads (`<folder>/.laiath/.option-pipeline`).

- It only copies; no source is moved, changed or deleted.
- It prints the byte size of every source before it copies, and reports and skips a source that does not exist.
- It refuses a destination that exists and is not empty, or that lies inside a source (exit 3).
- It does not copy the Claude Code transcripts. The audit also wants `<folder>/transcripts/`: copy them yourself.
- Transcripts and `history.jsonl` hold the user's prompts, including anything the user pasted (a credential too):
  review them before sharing. A credential, password or token the user pasted is never written into a task file,
  brief, prompt, command line or commit; refer to it by role ("sudo credential supplied by the user in chat").
- `--scan` checks every file under the destination after the copy (or, with `--dest <folder> --scan` and no `--task`,
  an existing folder such as an archive a collector outside this repo built) with the patterns of
  `.claude/hooks/secret-literal-gate.py`. It prints `secret-scan: <path>:<line>: <kind>` per finding, never the value,
  and exits 6 when any is found. It is a pattern check: a collector outside this repo needs its own redaction step,
  and a clean scan does not prove a transcript holds no credential.
- Exit codes: 0 written (with `--scan`: and no finding), 2 usage error, 3 destination refused, 4 every source missing,
  5 a copy failed part way, 6 `--scan` found a credential-looking literal. `--help` prints the same list.
