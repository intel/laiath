---
type: reference
---
# Subtask Ledger

Schema: `laiath.subtasks/v1`

## Purpose

Persistent JSON tracking of subtasks within a Laiath task, so long agent
sessions don't lose track of in-flight work across context-compaction.
Every subagent dispatch carries a `SUBTASK: t<N>` line for a ledger item, and
implement dispatches carry a `WP-BRIEF:` line (see `CLAUDE.md`); the ledger is
the work tracker, not a `TodoWrite` list.

## CLI usage

`.laiath/scripts/subtasks.py`:

```
python3 subtasks.py add --title T [--parent P] [--depends-on a,b]
    [--input I ...] [--output O ...] [--criteria C ...] [--owner OWNER]
    [--brief PATH] [--est-calls N] [--split-from ID] [--kind K]
python3 subtasks.py set <id> --status S [--evidence E] [--note N]
python3 subtasks.py edit <id> [--add-depends-on a,b] [--add-output O]
    [--add-input I] [--title T] [--parent P] [--brief PATH] [--est-calls N] [--kind K]
python3 subtasks.py summary [--all]
python3 subtasks.py show <id> [--tree]
python3 subtasks.py progress
```

`kind` is one of `design, implement, validate, debug, check, audit, other`. `add`
without `--kind` stores the owner's default (plan/research -> design;
implement/kernel-implement/kernel-design-impl -> implement; runner -> validate;
debug -> debug; check/red-team -> check; task-done-audit -> audit; else other).
Legacy items without `kind` are read through the same owner default. A `plan` re-spawn on `contract-wrong` is registered `--owner plan --kind audit`.

`progress` (read-only) prints exactly one line `SUBTASKS_PROGRESS {compact json}`
with `total, done, cancelled, design_ended, kinds, items`. The counted unit is
top-level items only (`parent` null); cancelled items are excluded from `total`
and counted in `cancelled`. `design_ended` = at least one top-level design item,
all top-level design items completed/cancelled, and at least one non-design,
non-cancelled top-level item. A missing ledger yields zeros and `items: []`
(exit 0). External consumers parse this line; keep the format stable.

Work-package fields (all optional; `null`/`{}` on legacy items):

| field | meaning |
|---|---|
| `brief` | Repo-relative posix path of the WP brief (`<task>/wp/WP<n>.md`). Must exist; normalized from absolute/`./` forms; unique per owner among non-cancelled items (a research item and the implement item of the same WP may share a brief; a second item of the same owner is refused). |
| `est_calls` | Planned tool-call budget (int >= 1). |
| `actual_calls` | Sum of `agent_calls`; written by `implement-tests-gate.py` at implement SubagentStop. |
| `agent_calls` | `{agent_id: tool_use count}`; per-agent overwrite, so repeat stops are safe. |
| `split_from` | Id of the item this one was split from (must exist). |

Rule: register every WP brief (`add --brief ... --est-calls N`) before its
implement dispatch; `implement-dispatch-gate.py` denies unregistered briefs.
`summary` shows `est=N act=M split<-tX` when set.

File resolution order:

1. `$LAIATH_SUBTASKS_FILE` env var, if set.
2. `.laiath/tasks/<current-task>/subtasks.json`, resolved via
   `common.paths.get_current_task_abs()` (reads the session pointer `.sessions/<sid>.task`, legacy `.current-task` only without a sid).
3. Otherwise: exit non-zero with an error naming both options.

Never read/write `subtasks.json` directly — always go through this CLI so
locking, id allocation, and status-transition gates are respected.

`show <id> --tree` prints the item and all its descendants as plain text,
one line per item (`<indent>tN [status] title`, indentation proportional to
depth relative to the given root id), with an indented follow-up line for
each non-empty `criteria`/`evidence`/`note` field. This is the recommended
way for a subagent to recover its full delegated spec after context
compaction (see `## Delegation` below); plain `show <id>` (no `--tree`)
keeps printing the single item's full JSON record.

## Delegation

**Record before dispatch.** Before dispatching a subagent to do multi-part
work (e.g. implement N named tests/functions/files), the orchestrator must
first `add` one parent item for the delegated work, then `add --parent
<parent-id>` one child item per named deliverable, with the deliverable's
exact name as `--title` and any distinguishing detail (e.g. "this is the key
acceptance-grade regression test") as `--criteria`. Give the subagent the
parent id in its dispatch prompt, not just prose describing the
deliverables — the durable record lives on disk before risky work starts, so
a later context compaction can't erase it.

Example:

```
python3 subtasks.py add --title "Implement 3 regression tests for feature X"
# -> t10
python3 subtasks.py add --parent t10 --title "test_feature_x_rejects_invalid_input" \
    --criteria "this is the key acceptance-grade regression test"
python3 subtasks.py add --parent t10 --title "test_feature_x_handles_empty_input"
python3 subtasks.py add --parent t10 --title "test_feature_x_round_trips"
```

The subagent dispatch prompt should say: "Your delegated work is tracked as
ledger item t10; run `subtasks.py show t10 --tree` to see your full spec,
especially after any context compaction."

**Completion ownership.** The delegated subagent marks its own child items
`completed --evidence <...>`. It must not cancel a delegated child — if it
can't complete one, leave it `pending`/`in_progress` with a `--note`
explaining why, so the orchestrator (which owns closing the parent item) can
see the blocker instead of a silently-cancelled deliverable.

**On return.** When the subagent's turn ends, the orchestrator runs
`subtasks.py summary` (or `show <parent-id> --tree`) and treats any child
still `pending`/`in_progress`/`cancelled` as work not done — it must not
close the parent (the CLI will refuse `set <parent> --status completed`
while any child is still `pending`/`in_progress`, per the existing
open-children gate; a `cancelled` child does NOT block this, so the
orchestrator must check for cancelled children itself) and should
re-dispatch a follow-up subagent referencing the same parent id ("resume
<parent-id>") rather than re-typing the original spec from memory.

Note that cancelling a *parent* item is itself not gated on its children's
status at all — only `set <parent> --status completed` is blocked by open
children (the open-children check in `cmd_set` in `subtasks.py`); nothing
stops `set <parent> --status cancelled` while children are still
`pending`/`in_progress` (the only gate on cancelling is that `--note` is
required, also enforced in `cmd_set`).
The backstop for this is an external report surfacing open and cancelled
items to the acceptance judge, not the CLI itself.

## Hooks

- **`.claude/hooks/implement-dispatch-gate.py`** (`PreToolUse` Task/Agent) —
  denies an `implement` dispatch whose `WP-BRIEF:` line does not cite exactly
  one brief registered in the ledger (fails open; legacy tasks allowed).
- **`.claude/hooks/implement-tests-gate.py`** (`SubagentStop`, implement) —
  besides gating on cited test cases, records the agent's tool_use count via
  `subtasks.record_agent_calls` (`agent_calls` / `actual_calls`); never creates
  a ledger or item.
- **`.claude/hooks/subtask-autoclose.py`** (`SubagentStop`) — completes the
  item named by the returning agent's `SUBTASK:` line (for `implement`, the
  item whose brief equals its `WP-BRIEF:` line). When the final report starts
  with `BLOCKED` or `INCOMPLETE`, a transcript tool result is a hook denial, or
  a `check` agent wrote no verdict record, it holds the item (status unchanged,
  evidence `auto-held: ...`). It prints nothing: held and skipped states
  (no ledger, not in the ledger, cancelled) are read with `subtasks.py summary`,
  and each is recorded as one `hook.note` telemetry line (`record_note`, key
  `held:<signal>` or `skipped`). It never blocks.
- **`.claude/hooks/subtask-run-bind.py`** (`PostToolUse`, matcher `Agent`) — binds
  an async agent launch to the item named by the dispatch's `SUBTASK:` line:
  one `runs` entry (`kind: "agent"`, `state: "live"`) that `subtask-autoclose.py`
  marks done on return and the Stop hook reads to judge a wait line. No ledger,
  item or `SUBTASK:` line: no write. It prints nothing and fails open.
- **`.claude/hooks/inject-subtasks-ledger.py`** (`SessionStart`, matcher
  `compact`) — after a `/compact`, re-injects the ledger's current
  `subtasks.py summary` output as `additionalContext`, reminding the agent to
  keep tracking work via `subtasks.py` rather than starting a fresh
  `TodoWrite` list (this reaches subagents too, since `SessionStart:compact`
  also fires after their own internal compactions — observed in an archived
  harness-test run that predates this fix, where it fired for all 7
  subagent-internal compactions). No-op if no
  ledger file exists for the active task, or it
  is empty/malformed/has zero items. This is a best-effort convenience
  (re-injecting the ledger summary after compaction); the durable
  enforcement now lives in the CLI's parent/child status gate (§Delegation)
  plus an external report's ledger-visibility block, not
  in any Stop-event hook. There is deliberately no `SubagentStop` guard
  that blocks on the ledger (the autoclose hook above never blocks)
  because the ledger file is shared across the whole run and per-subagent
  ownership isn't distinguishable at the hook level.
