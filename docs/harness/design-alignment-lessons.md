# Design-Alignment Lessons (user corrections, pitfalls, harness mechanics)

Source: the first design-alignment session (a worktree task-isolation change): the errors and denials met and what each cost. Read with `docs/harness/design-alignment-playbook.md`. Each item ends with the rule it gives.

## A. User corrections, direct and indirect

an internal-only file

## B. Pitfalls met, with the guard

| # | Pitfall | Cost | Guard |
|---|---|---|---|
| P1 | Searched one name (`.current-task`) and called the repo aligned | Flow, conduct and principle statements stayed stale | Search by behaviour and by every statement kind |
| P2 | Tests asserted the old behaviour (monitor binding: 3 pre-existing failures; a gate test that copied scripts into a temp repo without the new `task_base.py` import) | A hook failed open and returned empty output | Decide TEST-WRONG or CODE-WRONG per test; add the triage comment; give temp repos the new imports |
| P3 | Hook modules run as `python -I -S` | A non-stdlib import would break every hook | Hook helpers stay stdlib-only |
| P4 | Provenance lint reads committed diffs only, window of 10 lines | The fix could not be proven before a commit | Commit the cluster, then run the lint at the new HEAD |
| P5 | Runner used a Python without pytest | 18 false failures | Run harness tests with the venv python; say which interpreter ran |
| P6 | `--changed` failures mixed branch-caused, flaky and pre-existing | A wrong "my change broke 29 files" | Re-run alone, then compare with a clean worktree of the base; list pre-existing failures by name |
| P7 | A brief named a test glob that matched no file | A U1 row passed vacuously | Check briefs as you check code: run the named command once |
| P8 | A relative `git worktree add` path nested a worktree in the task worktree | Cleanup surprise | Scratch worktrees use absolute paths under the primary's `.laiath/tmp/worktrees/` |
| P9 | Read a large agent output file inline | Context overflow (80k tokens) | Never read agent output files with the shell tool; read the hand-back message |
| P10 | A research agent could not write to the path main named | Report returned only in chat | Name `scope/research-<name>.md` in the dispatch; main saves a returned report |
| P11 | Entry triage used a form the tool rejects | Retries | Valid `--no-entry` forms: question (a `?` or at most 200 characters), ack, duplicate (names an entry), auto (a prompt captured with auto:true); otherwise `add` an entry then `triage --entry` |
| P12 | A rebase changed SHAs | Records keyed by SHA went stale | Re-run `task.py set-base-commit`, re-point or re-run evidence, record an old-to-new map |
| P13 | Edited upstream-owned files (memprof tests) to clear a lint | Touches code the branch does not own | Keep such edits minimal, name them in the report |
| P14 | Paused to ask a question on in-scope work | User objected | Decide, record, continue |
| P15 | Bare `git stash` in a shared stash stack | Could pop another session's work | WIP commit instead |
| P16 | `rm -rf` through a tasks symlink | Would delete the primary's artifacts | Unlink the symlink (no trailing slash); use `worktree_finish.py --remove` |
| P17 | Caps: `CLAUDE.md` under 200 lines, entry files under the content cap | A correct edit failed a lint | Run the context-cap tests after every edit of a startup file |
| P18 | Line endings (CRLF in some files) | Noisy diffs, failed matches | Keep each file's endings |
| P19 | A doc-contract test quotes workflow sentences | A reworded sentence breaks the test | Search tests and flow definitions for the old sentence before rewording |

## C. Harness mechanics that shape the work

- Main may edit `docs/**` and task documents only; code, scripts, hooks and tests go to `implement` or `debug`; `check` writes findings and FIX briefs; no one but main commits.
- Every dispatch carries `SUBTASK: t<N>` registered with `subtasks.py add --owner <agent> --kind <kind>`; `implement` also `WP-BRIEF:`; `check` also `CHECK-MODE: review <sha>`, where `<sha>` is a pin from `git add -A` then `git commit-tree`.
- Decisions: T0 recorded directly with `decide.py record`; T1 and T2 through the option pipeline first. Questions to the user are limited to credential, secret, resource access and authorization, each with an escalation record.
- Entries (`entries.py`) capture each user prompt; the Stop hook holds the turn while an entry is open unless a live agent or task id is named.
- Gaps are recorded with `gap_record.py add`; closed with `close` or `block`; never edit `harness-gaps.md` by hand.
- Worktrees: `worktree_create.py`, `worktree_merge.py` (`--no-ff`), `worktree_finish.py --remove` (keeps branch, tasks, archive); purge needs an approved `decide.py` record. The primary checkout stays on `main`, untouched.
- Scratch is `.laiath/tmp/` only; never `/tmp`.
- Session pointers: `.laiath/.sessions/<sid>.task`; a known sid reads only its own file; no sid (headless) uses the legacy file; `task.py resume` is the safe fallback.

## D. Checklist for a new run

1. Triage the request into entries; write the goal and pass criterion in the PRD.
2. Write the design bullets with compatibility matrix, lifecycle and rollout mode; decide and record the open decisions.
3. Dispatch one research agent per bullet (output path allowed by its gate); build the ledger.
4. Plan disjoint WPs; correct by kind; commit by cluster; update pinned tests and flow definitions in the same change.
5. Verify mechanically (manifest, targeted tests, base comparison, lints); review each pin; sweep again with fresh agents.
6. Close the exit gate; report with evidence; leave nothing pushed without a recorded authorization.
