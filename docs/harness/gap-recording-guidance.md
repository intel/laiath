---
type: reference
---
# Harness-gap recording guidance for LAIATH

Version 0.9. Owner map: `.laiath/workflow.md` (section "Harness gaps and pausing") makes gap recording a standing rule of
every task and owns when a gap is recorded, the file path and who writes the rows. This file owns the row schema, the
evidence tags, the hook-error table, the self-audit and the README form. `docs/harness/pause-rule-policy.md` owns when a
run pauses. `.laiath/scripts/gap_record.py` writes rows (`add`) and checks a gap file (`check`) against Part B.
`gap_record.py scan-denies --events <events.ndjson> --task <task dir> [--session <id>] [--write]` reads the `hook.deny` lines of the
telemetry file and, for each hook and kind with at least 3 denials in the task and no gap row tagged `telemetry:hook.deny:<hook>:<kind>`
in its `Evidence` cell, prints a proposal; with `--write` it appends one open row marked unreviewed. It never blocks. A row it wrote is
reviewed like any other: a correct denial is closed with `gap_record.py close`, a defect gets its cause and proposal.
`docs/harness/telemetry-files.md` owns which hook writes which log file, why `claim_id` is null on some rows, and how to keep a run.

`gap_record.py close|block|plan` update the Status cell of a row in place, `carry` appends a row, `fold` converts an older file, `status` reads the state (B2 item 7); `hook --retract` retracts a test-artefact hook-error row (B6); `hook-scan` and `check --coverage` compare the hook-error log with the table (B6).

## Part A. No paste block

Nothing is pasted into a task prompt: `.laiath/workflow.md` makes the rule standing for every task. Anyone who still
pastes a block pastes only this line: `Record harness gaps as .laiath/workflow.md (Harness gaps and pausing) says.`

## Part B. Formal guidance

### B1. What a gap is, and what it is not

A gap is an instruction (a rule, a step, a tool or agent description, a hook message) that is absent, false, contradicts another instruction, or cannot be reached from where the agent works, and you had to decide, guess or work around it. Record it even when the workaround succeeded: the next run hits it again. A denial becomes a pause trigger (SIG-3) only after its own remedy was tried or shown inapplicable; it is still recorded as a row.

Not a gap: a model mistake that the instruction covers correctly; a user decision; tool output noise with no effect on the work. Put a doubtful item in the file with severity `cosmetic` and the reason, so the fix session can reject it. Silence is the worse error.

### B2. Where and how rows are written

1. Canonical path: one file per task, `.laiath/tasks/<task>/harness-gaps.md`. The folder is outside git; the fix session reads it from the archive. `gap_record.py add` creates the file at the first gap, with the row table and the hook-error table headed as in B3 and B6. Subagent replies that carry gaps are saved under `.laiath/tasks/<task>/gap-sources/`.
2. Facts are never edited. The Id, Stage, Area, Severity, Instruction, Observed, Evidence, Cause, Workaround and Proposal of a row are written once by `gap_record.py` and never rewritten or deleted. A wrong or superseded fact stays, and a new row whose Observed field starts with `Corrects: <id>` states the right fact (`add --corrects <id>` writes that prefix). A fully valid `Corrects: <id>` row clears the row-level problems `check` reports for the earlier row it names (the earlier row stays in the file; `check` prints it as `corrected`); a `Corrects` row that has a problem of its own clears nothing. The Status cell is the one mutable cell, and only `gap_record.py close|block|plan` changes it (item 7). A Write, Edit or MultiEdit tool call on `harness-gaps.md` is denied; facts are written by `gap_record.py add`, `hook` or `scan-denies --write`. (Example from a first run: one row said a paper was unreadable and a later row corrected it; two rows said there was no cargo and no GPU and a later row corrected them because the probe ran on a non-login PATH.)
3. Who writes a row is owned by `.laiath/workflow.md` (section Harness gaps and pausing). When a subagent's reply carries a gap, main saves that reply verbatim in the task folder (`gap-sources/<NN>-<agent>.md`), verifies it against the ledger or the file (tag `A` until then) and writes the row citing the saved file. A subagent report that contradicts the ledger is itself a row, with both statements quoted.
4. A row written later than the moment the workflow text names, from memory, takes tag `A` for its own memory and says so.
5. A report that consolidates rows is not a row: list it in the README (Part C), not under an `HG` id. (Example from a first run: a consolidating report took an id and counted as a row.)
6. A repeat is appended as a new row of kind `Seen again` because it records a recurrence, and the facts of the first row are never edited: the new row has its own id, the field Instruction reads `Seen again: HG-<NNN> at <stage>` naming the first row, and the other fields hold only what differs (stage, evidence locator, workaround; an empty field reads `-`). `add --seen-again HG-<NNN>` writes such a row. A reader finds every stage a gap bit by searching the file for `Seen again: HG-<NNN>`. The pause policy and the self-audit count a `Seen again` row with its first row as one root cause. A new full row is for a different instruction or a different cause.

7. The Status cell holds the true state of the row. Grammar (one line): `open`, `blocked: <trigger>`, `closed: <evidence>` or `closed by <token>: <evidence>` (token: one HG id or commit sha, no spaces), each optionally followed by ` [entry E<n>]`, the plan entry; the older values `corrected-by HG-<NNN>`, `superseded-by HG-<NNN>` and `folded` stay valid. `check` rejects a `closed` cell with no evidence, a `blocked:` cell with no trigger and any other text. A row is CLOSED, BLOCKED(trigger) or OPEN by its Status cell; CLOSED is final and BLOCKED beats OPEN. Each command below changes only the Status cell of the named row: it appends no row, first copies the file to `harness-gaps.md.bak`, and writes the new text through a temporary file and `os.replace`, so a failure leaves the file as it was. Each prints the id and the new Status text.
   - `close HG-<NNN> --evidence E [--by HG-<MMM>|<commit>] [--stage S]`: sets `closed[ by X]: <evidence>` (the cell keeps the first 200 characters). Refused for an id not in this file, for a row already closed, and for a `--by` that is not one token or names an unknown HG id. A later `close` on a blocked row replaces the blocked state. A `Corrects: HG-<NNN>` row also reads as closure of its target.
   - `block HG-<NNN> --trigger T --evidence E --depends-on D [--stage S]`: sets `blocked: <T>`; the trigger is the revisit condition; `D` names what the row waits for (another open HG id, an existing path or task dir, a commit, or `external: <condition of at least three words>`; a generic word such as `later` is refused: a fixable row is closed, not blocked). Refused for a closed row.
   - `plan HG-<NNN> --entry E<n>`: appends ` [entry E<n>]` to the cell; a row that already has that entry (cell suffix, or `Entry: E<n>.` at the start of Observed from `add --entry E<n>`) is left as it is, and a different entry is refused.
   - The evidence of `close` and `block` is never written into the Evidence cell of the row. Both append one line (time, id, new state, full evidence, stage) to `harness-gap-status.log` beside the file; the log is for audit and nothing reads it for state.
   - `carry HG-<NNN> --from <other task dir|file>`: appends a row of this file, Instruction `Carries: HG-<NNN> from <file>`, that references a row of another task without the same-file id error; it copies area and severity and notes `Source state:`, and a carried BLOCKED row stays BLOCKED(trigger) here. Close or block the carried row by its own id in this file.
   - `Seen again` and `Corrects` rows are administrative: they carry no state of their own and are not counted as gaps.
   - A file written before the Status cell held the state has `Closes: HG-<NNN> [by X]`, `Blocked: HG-<NNN> trigger: <T>` and `Planned: HG-<NNN> entry: E<n>` rows, and every Status cell reads `open`. `status` and `check` read such a file as before: a later `Closes:` or `Corrects:` row (or a `corrected-by`/`superseded-by` Status) makes the target CLOSED, a later `Blocked:` row makes it BLOCKED(trigger) when nothing closed it, and a plan entry comes from the cell suffix, then the `Entry:` prefix of Observed, then a `Planned:` row. These rows are administrative and not counted as gaps.
   - `fold [--task T] [--dry-run]`: copies the derived state of every row of such a file into its Status cell, marks each `Closes:`, `Blocked:` and `Planned:` row `folded`, changes no other cell and deletes no row, and prints `<N> rows folded` with the counts by state. It first writes `harness-gaps.pre-fold.md` beside the file (and refuses when that file exists), and a second run changes nothing and prints `0 rows folded`. `--dry-run` prints the counts and writes nothing. `check` and `status` print the same counts before and after.
   - `status [--task T] [--unplanned] [--json]` prints each row as OPEN, CLOSED or BLOCKED(trigger) and a coverage line. `--unplanned` lists only the OPEN rows with no entry id and exits 1 when there are any: this is the pause readiness gate (no gap row without an entry id, a closure or a blocked trigger), run before every pause and before the final task-done-audit.
   - `check` validates these forms (the named target is an earlier row of the file, a Status cell fits the grammar, an `Entry:` is `E<n>`) and prints `coverage: rows R, with entry X, closed C, blocked B, unplanned U`. Unplanned rows do not fail `check`; they fail `status --unplanned`. `check` prints `rows in no RC- line` only when the file has at least one `RC-` line.
8. When a gap is investigated, root-caused, fixed or found blocked, update its own row in the same turn with `gap_record.py close` or `block`; a row left `open` after its fix is a defect of the work. A subagent that fixed a gap names the row id and the commit or evidence in its reply so main closes it; main runs the command before the next dispatch.

### B3. Row schema

| Field       | Content                                                                                                                                                                              | Rule                                                                                                      |
| :---------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| Id          | `HG-<NNN>`, rising, never reused                                                                                                                                                     |                                                                                                           |
| Stage       | the workflow stage and step the agent was in (for example scope, gguf, plan, build)                                                                                                  | name the step, not "early"                                                                                |
| Area        | one value from B4                                                                                                                                                                    | route key for the fix session; a row with a second area names it in Observed                              |
| Severity    | `blocker` stopped the work; `workaround` work continued after a deviation or guess; `misleading` the text led to a wrong action or claim; `cosmetic` wording only                    | one value                                                                                                 |
| Instruction | the text that is missing or wrong, quoted, with its file and line range; for a missing rule, "none exists" plus the search command and the files searched; for a repeat, `Seen again: HG-<NNN> at <stage>` | a locator found by grep is only a locator; read the lines before you cite them                            |
| Observed    | what happened, in one or two sentences, with the tool and arguments                                                                                                                  | no interpretation here                                                                                    |
| Evidence    | tag D, L or A (B5) and a locator the fix agent can re-read: ledger sequence, log file and line, transcript position, or the command; for tag A the saved subagent reply of B2 item 3 | no locator, no row; "scope report" is not a locator                                                       |
| Cause       | `read` (you read the owner file lines, cite them) or `guess` (say so)                                                                                                                | a stated cause without a read of the owner lines is a guess; an agent compliance failure uses `add --compliance --code <F1-F8,H1,E1,M1,U> --evidence-tags "OBSERVED: ..."` (see `docs/harness/failure-attribution.md`) |
| Workaround  | what you did instead; whether it departed from an instruction, and which                                                                                                             | `none` is allowed                                                                                         |
| Proposal    | the fix you suggest, prefixed `proposal:`                                                                                                                                            | the fix session decides; an unverified proposal is never a decision                                       |
| Status      | `open`, `blocked: <trigger>`, `closed: <evidence>`, `closed by <HG-NNN or commit>: <evidence>` (each may end with ` [entry E<n>]`); older files also `corrected-by HG-<NNN>`, `superseded-by HG-<NNN>`, `folded` | the only cell that changes later, and only through `gap_record.py close`, `block` or `plan` (item 7 of B2)  |

File form. Each row is one line of a markdown table under the header `| Id | Stage | Area | Severity | Instruction | Observed | Evidence | Cause | Workaround | Proposal | Status |`, one cell per field in this order; a `|` inside a cell is written `\|`. Every field of a full row is filled. A `Seen again` row fills Id, Stage, Instruction, Evidence and Status and writes `-` in a field it leaves empty. `gap_record.py add` writes the line, gives it the next id and puts it under the last row of the table; the fact cells of the rows already in the file stay as they are. `gap_record.py check <file>` reports the header, rising and unique ids, required fields, Severity and Status values, and `Seen again`, `Corrects` and Status references that name no row. The row problems of a row named by a later valid `Corrects` row are not reported.

### B4. Area values

One of: `session-start` (identity and startup text); `claim-audit`; `option-pipeline`; `other-hook:<name>`; `script:<name>` (a harness script such as a task, scope or machine-facts script); `agent-definition:<name>`; `workflow-text`; `owner-text-conflict` (two files say different things; name both); `platform-shell` (OS and shell conventions, PATH); `tool-availability`; `task-start-text` (text printed by the task or start commands); `dispatch-template`; `domain-rule:<topic>` (for example gguf, scope, plan, hardware); `hardware-facts`; `runtime-failure:<topic>` (a failure of an agent's own run: launch, probe, build, sweep; extra rules in B10); `other:<name>`.

Area `claim-audit`: read docs/harness/claim-audit-hook-gate-mechanism.md (Consult rule) before writing the row.

### B5. Evidence rules

1. Tags. `D`: you observed it in this conversation. `L`: you read it from the ledger, an event log or specific file lines (cite them). `A`: a subagent or an earlier note stated it and you have not checked. A finding keeps its tag until you upgrade it by a check, and the check is recorded in a new row or note.
2. Negative claims ("no document says", "tool not available", "no cargo", "no GPU", "paper unread") need: the exact command or tool call, the shell or tool context (login or non-login shell, PATH shown), and the scope searched. Without these the claim is a guess and is written as one. Before writing "unread" or "unavailable", try the other plain route once (a `Read` without options, a `curl` of the host, a login shell) and record both tries.
3. Counts of rows, hook events or denials come from the file or the log, not from your context window; write `count from context, lower bound` when you cannot count from a file. Never state a total that you did not recount.
4. A quote is a read. Quote the instruction text from the file lines you read, not from a grep line and not from memory.
5. A claim about a hook's behaviour needs its owner lines (the script or the config rule) read, and the row cites them; otherwise `Cause: guess`.
6. Do not trust a README, an earlier gap report or a summary as evidence for a row; they are leads.

### B6. Hook-error table

A second table in the same file, one row per hook denial, block, error or unexpected context injection:

| Seq | Time | Hook | Tool and target | Message (verbatim) | Decision | Effect on the work | Logged at | Gap row |
| :-- | :--- | :--- | :-------------- | :----------------- | :------- | :----------------- | :-------- | :------ |

`Logged at` names the log file and line, the ledger sequence, or `logged nowhere (transcript only)`. A hook that logs nowhere is itself a gap row (area `other-hook:<name>`, severity `workaround`). A denial that was correct is still listed, with `Gap row: none` and the reason. Write each row with `python .laiath/scripts/gap_record.py hook --task <task dir> --time <t> --hook <name> --target <tool and target> --message <verbatim> --decision <d> --effect <e> --logged-at <where> [--gap-row HG-NNN]` (it prints the Seq), never by hand.

A hook-error row that is a test artefact (a repro left it in the table or in the task's hook-error log, which an agent cannot edit) is retracted, not deleted: `gap_record.py hook --task <task dir> --retract <Seq|key> --reason <why>` appends a marker row (Hook `gap_record.retract`, Tool and target `retract Seq <n>` or `retract key <key>`, Decision `retracted`, Gap row `none`) and prints its Seq. A numeric key must be a Seq of this table; any other text names a log key the table never held. `--time`, `--hook` and the other fields are not needed with `--retract`.

Every key of the hook-error jsonl log (`.claude/hooks/_hook_errors.py` records; field `key`, shape `hook:<hook>:<tb sha>`; the log is `<task>/hook-errors.jsonl` or `.laiath/.hook-errors.jsonl`, read only, never written by hand) needs a row of this table. `gap_record.py hook-scan --log <hook-errors.jsonl> --task <task dir> [--write]` lists each key that no row of the `## Hook errors` table names (exit 1; a `--retract` marker names its key, so it covers it; a key mentioned only in the row table does not); with `--write` it appends one row per such key through the `hook` route (Message ends `[key=<key> n=<records>]`, Decision is the record's mode, Effect `unreviewed: auto-filled ...`, Gap row `none`), prints `wrote Seq <n> for <key>` and exits 0. A row it wrote is reviewed like any other: give it a gap row, or retract a test artefact; until then `gap_record.py status` lists it as an open unreviewed hook-error row and `gap_record.py check` reports the count (`unreviewed_hook_rows`). Run it again and it writes nothing. An absent log is clean; an unreadable one exits 2. `gap_record.py check --coverage --log <hook-errors.jsonl> <file>|--task <dir>` runs the same test inside `check`: a key with no table row is a problem (exit 1); `--coverage` and `--log` go together (exit 2 otherwise).

### B7. Self-audit

Run it at every stage boundary, at every fifth new row, and before any pause, and write one line `Audit <time>: <rows> rows, <causes> root causes, <open> open, <unverified> tag A` at the end of the file. Take the rows and root-cause counts from `gap_record.py check <file>`, which also lists the rows that are in no `RC-` line:

1. Every row has an area, a severity, a locator and a cause field (`check` exits 1 when one is missing).
2. Rows with the same root cause (including every `Seen again` row and its first row) are grouped under one letter in a line below the table, of the form `RC-A: HG-<NNN>, HG-<MMM>`; the pause policy counts root causes, not rows.
3. Every row tagged `A` is checked now or stays `A` with the reason.
4. Every negative claim has its command and shell (B5.2).
5. No area is empty only because the agent did not look: name each area (B4) you touched and write `none found` for those you did.
6. Write the number of new root causes since the previous audit; two audits in a row with zero are the saturation trigger P6 of the pause policy.

### B8. Pause policy

When a run pauses and what main does then are owned by `docs/harness/pause-rule-policy.md`. At a pause, write or rewrite the README of Part C and increase its `Version` line; the message to the user is at most five lines.

### B9. What the recording task must not do

- Fix hooks, standing instructions, agent definitions or the workflow text, unless that fix is the task's own goal. Record the gap; another session fixes it.
- Put secrets, tokens or personal data in a row; name the variable or file instead.
- Edit an earlier row, drop a gap because it was embarrassing or because the workaround worked, or merge distinct causes to lower a count.
- Treat the proposal field as a decision.

### B10. Runtime-failure rows

A runtime failure is a failure of an agent's own run (a server launch, a probe, a build, a sweep), not a gap in a harness text. Recording it only as "retry with a correction" fixes one operation and leaves the next agent to meet the same failure, so such a row names a generic fix and the point where an agent meets that fix.

1. Area `runtime-failure:<topic>`. `add` then requires `--generic-fix <kind>:<ref>` (kind `code`, `lint`, `helper` or `pitfall`; for `pitfall` the ref is an id of `docs/harness/pitfalls.yaml`, otherwise a tracked repo path) and `--reach <point>:<ref>` (point `hook`, `dispatch` or `card`; the ref is the tracked file that carries it). Both are stored at the start of Proposal as `proposal: generic-fix=<kind>:<ref>; reach=<point>:<ref>; <text>`; no column is added.
2. Refusals (exit 2, the message names the missing token and the accepted kinds): a missing token; a generic-fix or proposal text that is only a retry or a reworded correction (`retry`, `re-run`, `reword`, `rephrase`, `try again`, `use the right/correct ...`, `fix the command/call`, `correct the command/call/argument/request`); a `fix` or `reach` path that does not exist or is not tracked by git; a fix path equal to the reach path; a `pitfall:<id>` that is not in the registry.
3. Closing such a row needs evidence holding `fix: <path>` and `reach: <path>` (tracked, different files; a `pitfall` id must exist in the registry), for example `close HG-NNN --evidence "fix: docs/harness/pitfalls.yaml reach: .claude/hooks/pitfall-advisor.py"`.
4. The area is no bypass. `add` also tests the row text, whatever the area, for runtime-failure signals (`error while loading shared libraries`, `cannot open shared object`, `not found` after `ldd`, `model_not_found`, 403 or 404 on a served endpoint, `exit code 127`, `out of memory`, `device lost`, `quota`, `No space left`, `Permission denied`). A match under another area is refused unless the call passes `--not-runtime <reason>` (15 characters or more; stored in Proposal as `not-runtime=<reason>;`).
5. `gap_record.py check` fails (exit 1, one `PROBLEM` line per row) for a runtime-failure row without its tokens or whose refs no longer exist or are untracked, and for an existing row that matches a signal and has neither the class nor a `not-runtime` reason.

## Part C. README written at a pause (warm-up for the fix agent)

Path: `.laiath/tasks/<task>/README.md`. It is the only file the fix agent is told to read first, and it must be written so the fix agent can start without the conversation. Keep it under about 200 lines; point to files for detail. Required sections, in this order:

01. **Header.** `Version <n>`, time, the task name, the session id of the conversation, the base commit of the repository, and the pause trigger that fired (policy id, the score or count, the root causes behind it).
02. **Situation.** What the task was, which stage it stopped at, and what is left undone. Three to six lines.
03. **Files in reading order.** Each file the fix agent reads, with one line on what it holds and whether it is complete: `harness-gaps.md`, the gap report if one exists, the hook-error table, the ledger or event log, the conversation transcript, the policy file.
04. **Findings at a glance.** One table: root cause letter, area, severity, rows, one-line gap, evidence tag (the weakest tag among its rows), and the owner file the fix touches if known.
05. **Source map.** For each finding, the source lines and how you know them: `R` you read the lines, `L` located by search only. The fix agent re-reads every `L` before relying on it.
06. **Corrections to carry.** Every row or statement that was wrong and later corrected, with the right fact. Do not leave a stale claim in the findings table.
07. **Suggested work order.** Ordered fixes. Each has an acceptance check: a command or an observable behaviour that fails before the fix and passes after. Say which fix depends on which.
08. **Evidence locations.** Persistent paths and ephemeral ones (a transcript that is cleaned, a temporary directory), and for subagents their id and role, so the fix agent can find who said what.
09. **Provenance and blind spots.** How the findings were produced (what you read, what a subagent reported), and what you did not look at: the areas B7 item 5 lists as `none found` and the logs you could not read.
10. **Pitfalls.** What misled you in this run, so the fix agent does not repeat it (for example: a probe on a non-login PATH; a README claim that the ledger contradicts).
11. **Open questions and not verified.** Items for the user, kept to facts only the user holds; and every claim still tagged `A`.
12. **Resume condition.** What must be true for the paused task to continue (for example: the fix landed and the harness was reloaded, or the user said continue), and what the conversation does first on resume. If the task folder is untracked by git, say that this README and the gap file are lost unless the user archives them.

A README is not a place for new findings: write the row first, then summarize it here.

## Revision log

| version | date | change |
|---|---|---|
| 0.2 | 2026-11-05 | first full draft: paste block, rules, schema, README |
| 0.3 | 2026-11-06 | committed to the repository with the canonical gap-file path; a repeat is appended as a `Seen again` row so the first row stays unedited; the pause policy applies to every run and every area |
| 0.4 | 2026-11-07 | recording is a standing rule of every task (`.laiath/workflow.md` owns when, the path and the writer); Part A paste block replaced by a pointer; B2 item 3: main writes every row with `gap_record.py add`, subagents report gaps in their reply; B3 file form and the `gap_record.py` script; B7 `RC-` line form and `check` counts; B8 reduced to a pointer to the pause policy; B9 scoped to tasks whose goal is not the harness fix |
| 0.5 | 2026-11-08 | B1: a hook denial becomes a pause trigger only after its own remedy was tried or shown inapplicable, and is still recorded as a row |
| 0.6 | 2026-11-14 | B2 item 2 and B3: a fully valid `Corrects: <id>` row clears the earlier row's `check` problems (the no-rewrite rule and `check` no longer contradict); the harness-gaps file is written only by `gap_record.py` (a Write or Edit of it is denied by `.claude/hooks/gap-file-write-gate.py`) |
| 0.8 | 2026-11-22 | `hook-scan --log [--write]` and `check --coverage --log` tie every hook-error log key to a table row |
| 0.7 | 2026-11-22 | derived row state (`close`, `block`, `plan`, `carry`, `status [--unplanned]`, `add --entry`), `check` coverage line and new-kind validation, `hook --retract` |
| 1.0 | 2026-12-28 | runtime-failure area and B10: generic-fix and reach tokens, retry refusal, evidence path checks, no area bypass |
| 0.9 | 2026-11-28 | the Status cell of a row holds its true state (`open`, `blocked: <trigger>`, `closed[ by X]: <evidence>`, optional ` [entry E<n>]`) and `close`, `block` and `plan` update it in place with a `.bak` copy and an atomic write instead of appending rows; evidence of `close` and `block` goes to `harness-gap-status.log`; `fold` converts an older file; B2 items 2, 6, 7 reworded and item 8 added (update the row in the same turn the gap is fixed) |
