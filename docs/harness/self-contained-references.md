# Self-contained references (durable text must not cite task-local ids)

> Text that outlives a task session (source, comments, instructions, docs, commit messages, PR and issue text) must be understandable from the repository and the page alone. A term whose definition lives only in a task directory is a dangling reference.

## 1. Problem

Task artifacts (`.laiath/tasks/<task>/`) are not tracked by git: they live in the primary checkout and are gone for another developer, a fresh clone, a CI job and a reader years later. Yet durable text cites ids that are defined only there, for example `HG-112`, `d-ti-commit-provenance`, `DA-4`, `RT-3`, `WP26`, `FIX2`, entry `I8`, subtask `t101`, claim `c7`, or a design decision `D10` of a task document nobody names.
Measured on the task-isolation branch (source and config files outside task dirs, 2026-12-22): `HG-<n>` 346 lines in 78 files, `d-*` decision ids 900 lines in 149 files, `WP<n>` 981 lines in 243 files, `RT-<n>` 934 lines in 263 files, `DA-<n>` 427 lines in 171 files, `FIX<n>` 566 lines in 107 files, `RC<n>` 219 lines in 58 files. Commit messages of the branch cite `D9`, `D10`, `D10.5` and a `d-` id.
Effect: when the task is archived or the developer changes, the term has no meaning, the reason for a rule or a guard cannot be recovered, and a maintainer cannot tell whether it is safe to change.

## 2. Rule

A reference in durable text is one of three kinds:

| Kind | Examples | In durable text |
|---|---|---|
| Resolvable from the repo or the tracker | a repo path, a function or test name, `S-<n>` (`.harness/INDEX.md`), a rule-card id `RC<n>` (`AGENTS.md`), an issue or PR number, a commit SHA | allowed |
| Defined in the same file | a heading, a numbered decision of the design document that lists it | allowed inside that file |
| Task-local | a `d-` decision id, `HG-<n>`, `DA-<n>`, `RT-<n>`, `WP<n>`, `FIX<n>`, entry `I<n>`, subtask `t<n>`, claim `c<n>`, a decision number of an untracked document | forbidden bare |

Fix for a task-local term, in order of preference:
1. **Say the thing.** Write the rule or the reason in a sentence. `(D10)` becomes "an own-branch push and PR create are free; merge, release, force-push stay with a person".
2. **Promote and cite.** When the content is long-lived (a design decision, a gap with a lasting lesson), put it in a tracked doc under `docs/` with a stable heading and cite `docs/<path>.md#<heading>`; the id may follow in parentheses as a search key, never alone.
3. **Drop it.** A reference that only says "per the task" carries no information.

Commit messages and PR text follow the same rule and are also checked as such: the subject says what and why in words; a task-local id may appear only after the words, never instead of them. History is never rewritten to fix an old message (provenance by SHA stays); the rule is forward-only for messages, and PR title and body are editable, so they are fixed in place.
Task artifacts themselves (`.laiath/tasks/**`) may use their own ids freely; the rule starts where text leaves the task directory.

## 3. Enforcement design

1. **Checker** `.laiath/scripts/ref_lint.py`: reads a pattern table (the task-local id grammar of section 2) and reports hits in (a) the added lines of a diff against a base, (b) commit messages of a range, (c) a PR title and body. Exemptions: files under `.laiath/tasks/`, test fixtures, a term defined by a heading of the same file, and `S-<n>` / `RC<n>` / issue numbers.
2. **Ratchet, not mass rewrite.** Existing hits are recorded in a baseline file with a count per file; the check fails only when a file gains hits or a new file has any. The baseline shrinks when a file is cleaned; it never grows.
3. **Hook.** `.claude/hooks/pre-push-harness-check.py` already intercepts `git push` and `gh pr create`: it also runs the checker on the commit range (commits already on the branch's remote ref are skipped: pushed history is not rewritten), and on `gh pr create|edit` on the `--title`, `--body` or `--body-file`. A hit denies once with the offending lines and the three fixes of section 2.
4. **Instruction.** One numbered section in `.claude/rules/behavioral-guidelines.md` states the rule; `CLAUDE.md` points to it in the commit bullet; dispatch prompts for writer agents cite it (as for the license header rule).
5. **Remediation order.** (A) text this branch added; (B) instruction files and hook texts an agent reads at session start; (C) source comments, by area, hottest files first; the baseline shrinks per area commit. Each area is one cluster commit.

## 4. Pass criteria

- The checker reports no new hit on the diff of the pull request, in its commits' messages and in its body.
- Instructions and hook texts visible to an agent contain no bare task-local id.
- The baseline file exists, lists every remaining hit, and a test proves that a new hit fails.
- A cold reader given only the PR page can state what changed and why.
