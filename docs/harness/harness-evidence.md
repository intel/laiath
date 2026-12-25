---
type: reference
---
# Durable Harness Evidence

Where evidence about the harness itself (instruction defects, missing rules,
tool problems found while running a task) is kept so that it survives the task.

## Why a tracked path is needed

`.laiath/.gitignore` ignores `tasks/`. Everything under a task directory
(`.laiath/tasks/<task>/`) is therefore never committed and never shared. A
list of harness defects collected during a task, kept only in the task
directory, is lost when the task directory is cleaned or the checkout is
replaced.

## Durable location

Harness-improvement evidence that must outlive its task goes under
`docs/harness/evidence/` (created by the first promote; the folder does not exist until then), one Markdown file per task, named
`<task-name>.md` (the task directory name under `.laiath/tasks/`). The file
is a normal tracked document: it is reviewed and committed with the rest of
the repository. `docs/harness/` is already a Knowledge Base area (see the
root `AGENTS.md`).

Each file keeps one section per finding:

- a short title,
- where it was found (round, step, file and line),
- the instruction or rule that is missing or wrong,
- the suggested change.

## Promote step at task finish

At task finish, before the task is closed:

1. Copy the findings file kept in the task directory to
   `docs/harness/evidence/<task-name>.md`.
2. Commit it together with the task's other documentation changes.
3. Keep the task-directory copy as the working file; the tracked copy is the
   record.

Findings that already led to a rule change in an agent card, a skill or a
spec file stay in the evidence file as history; the rule text itself lives in
its normal owner file, not here.

## Not covered

- `.laiath/workflow.md` lists this promote step as item 5 of its Pre-end
  Checklist; no hook or script enforces it.
- No script creates or checks the evidence file; it is written by hand.
