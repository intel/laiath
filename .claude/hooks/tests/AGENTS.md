---
directory: .claude/hooks/tests/
role: hook-test-suite-gateway
---

# .claude/hooks/tests/ — Agent Warm-up Brief

> [!IMPORTANT]
> **CRITICAL-GATE — Scoped Parallel Test Run Invariant (P0).** When running or adding hook tests in `.claude/hooks/tests/`, select by scope with `python3 .claude/hooks/tests/run_tests.py` flags (`--hook`, `--file`, `--changed`, `--since`) so files run in parallel; exit 3 means unstable source, not failure.

> [!NOTE]
> **Verification Annex — Scoped Parallel Test Run Invariant.** **Satisfied state:** the selected files exit 0 under the runner, every test file has exactly one `MANIFEST` entry (`covers`, `est_s`, `kind`) and passes the manifest drift guard, and no `xfail` marker is stale. **Scope:** all test files and runner infrastructure under `.claude/hooks/tests/`. **Exceptions:** none.

> [!NOTE]
> This folder brief is self-sufficient for an execution pass. Do NOT load `CHANGELOG.md`,
> `changelog-archive/`, or `provenance/` during normal execution. Load them only when:
> (a) explicitly asked to explain why a rule exists, or
> (b) performing a meta-review of the file's own amendment history.
> See companion governance contract `AGENTS.yaml` before modifying or auditing this file.

______________________________________________________________________

## § 0 — Directory Index

| Section                              | What it covers                                                 | Read when                          |
| :----------------------------------- | :------------------------------------------------------------- | :--------------------------------- |
| **§ 1 — Directory Role & Authority** | What the suite is and how its folders are organized            | Entering this folder               |
| **§ 2 — Operational Invariants**     | Runner commands by scope, exit codes, manifest and budget rules | Running, adding or fixing tests    |
| **§ 3 — Self-Containment & Links**   | Link and reference rules for this brief                        | Editing this brief                 |
| **§ 4 — Detail Routing & Task Map**  | Where the layout, writing guide and runner internals live      | Navigating to detail               |
| **§Z — Closing Gate Digest**         | Verbatim restatement of opening Critical-Gate Core (EOF)       | Turn-0 recency check               |

______________________________________________________________________

## § 1 — Directory Role & Authority

`.claude/hooks/tests/` is the stdlib-only test suite for the hooks in `.claude/hooks/` and for a few task-lifecycle scripts. `run_tests.py` runs each test file in its own subprocess on a thread pool, against one hashed snapshot of the hooks tree, so a concurrent edit cannot change what a running test loads.

- **Scope Boundary:** tests, fixtures and the runner live here; the hooks under test live one level up.
- **Authority Level:** the `MANIFEST` in `run_tests.py` is the single source of truth for which file covers which hook; `python3 .claude/hooks/tests/run_tests.py --list` prints the live mapping.
- **Subfolders carry no brief of their own** (few uniform files each); they are described here:

| Folder             | Contents                                                                 |
| :----------------- | :----------------------------------------------------------------------- |
| `audit_loop/`      | smoke scripts for the audit-loop and stop-audit enforcers                |
| `core_gates/`      | tests for the test-suite, kernel-validation and subagent-context hooks   |
| `post_merge/`      | tests for the post-merge follow-up check                                 |
| `laiath_scripts/` | smoke scripts for `task.py` and the other task-lifecycle scripts         |
| `meta/`            | drift guards for the manifest and the snapshot logic (not hook tests)    |
| `fixtures/`        | static test data; never edit to make a test pass                         |
| top level          | older flat tests that read the live hooks tree; shrink-only list in `meta/test_runner_manifest.py` |

______________________________________________________________________

## § 2 — Operational Invariants

1. **Run from the repository root** and select by scope; never run the whole suite when a narrower flag covers the change, and never loop over files by hand.

| Scope                                             | Command                                                                                  |
| :------------------------------------------------ | :--------------------------------------------------------------------------------------- |
| Everything (default: one worker per CPU)          | `python3 .claude/hooks/tests/run_tests.py`                                               |
| One hook or script (by basename)                  | `python3 .claude/hooks/tests/run_tests.py --hook <hook>.py` (repeatable)                 |
| One test file (path relative to `tests/`)         | `python3 .claude/hooks/tests/run_tests.py --file <area>/<file>.py` (repeatable)          |
| One test of one file                              | `python3 .claude/hooks/tests/run_tests.py --file <area>/<file>.py --test <Class>::<test>` (or `--k <expr>`; exactly one `--file`) |
| A folder of tests, or a bare unique file name     | `python3 .claude/hooks/tests/run_tests.py --file <area>` or `--file <file>.py` (also a `.claude/hooks/tests/...` path) |
| Uncommitted changes                               | `python3 .claude/hooks/tests/run_tests.py --changed`                                     |
| Changes since a ref, plus the working tree        | `python3 .claude/hooks/tests/run_tests.py --since <worktree.yaml base, <base-remote>/<base-branch>>`                           |
| Preview selection and estimated time, no run      | add `--list`                                                                             |
| Worker count or per-file timeout                  | `-j <N>`, `--timeout <seconds>`                                                          |
| Serial fallback over the whole directory          | `python3 .claude/hooks/tests/run_tests.py --pytest` (needs pytest or the repo `.venv`)   |

2. **What the selectors do:** `--hook`, `--changed` and `--since` map paths through `MANIFEST["covers"]`; a changed path no entry covers triggers a full run with a printed warning (`--hook` instead exits 2, see 8). `--changed` and `--since` look only at `.claude/hooks/` and `.laiath/scripts/` paths, so a `settings.json`-only change selects nothing: run the full suite for it. Changing `_hookharness.py` or `_hooksnapshot.py` selects every file.
3. **Exit codes:** `0` all selected files passed; `1` a file failed or timed out (output and the kept snapshot path are printed); `3` the hooks tree kept changing, so the verdict is withheld. Exit 3 is not a test failure: do not edit tests for it, re-run once the tree is quiet.
4. **Single-file debugging:** `python3 .claude/hooks/tests/<area>/<file>.py -v` shows full output but skips the snapshot, the scrubbed environment and the manifest check; confirm with a `--file` run before finishing. Files with `kind: "pytest"` need pytest importable or the repo `.venv`.
5. **Manifest rules:** every test file has one `MANIFEST` entry; a basename is unique across the tree (no `__init__.py` exists); new tests go in an area folder, not next to the runner. `meta/test_runner_manifest.py` fails on drift, a nonexistent `covers` path, an uncovered hook that is not in `UNTESTED_HOOKS`, or a wrong `kind`.
6. **Budget:** aim for 30 s per file; `est_s` is capped at `FILE_BUDGET_S` (60 s). `BUDGET_EXCEPTIONS` and the legacy live-tree list only shrink.
7. **Expected failures:** an `xfail` entry still runs; its failure is `XFAIL`, and a pass is `XPASS`, which fails the run until the marker is removed. Currently no file is marked `xfail`; fix or update a stale test instead of adding a marker.
8. **`--hook` with no `covers` row** prints `NO-HOOK-MAPPING`, runs nothing and exits 2: select with `--file <folder>`. `--show-findings` also prints the `FINDING` lines of passing files.
9. **Source-order checks:** `_source_order.def_body(source, name)` returns one top-level function's text; assert a call site on that text, not on the whole file.

______________________________________________________________________

## § 3 — Self-Containment & Links

1. **Self-Contained Rules:** every rule needed to run or extend the suite is summarized here or in the files named in § 4; this brief never depends on files outside the repository.
2. **Relative Internal Links:** internal file links use folder-relative paths; absolute filesystem paths and file URIs are prohibited.

______________________________________________________________________

## § 4 — Detail Routing & Task Map

| If your task is...                       | Consult this file                      | Purpose                                              |
| :--------------------------------------- | :------------------------------------- | :--------------------------------------------------- |
| Quick commands and the suite layout      | [README.md](README.md)                 | Commands, area layout, timings                       |
| Write a new test                         | [WRITING_TESTS.md](WRITING_TESTS.md)   | Placement, naming, boilerplate, manifest entry       |
| Change coverage, budgets or selection    | `run_tests.py`                         | `MANIFEST`, `UNTESTED_HOOKS`, budgets, selectors     |
| Hook conventions and registration        | [../AGENTS.md](../AGENTS.md)           | Parent brief for the hooks themselves                |

______________________________________________________________________

## §Z — Closing Gate Digest

> [!IMPORTANT]
> **CRITICAL-GATE — Scoped Parallel Test Run Invariant (P0).** When running or adding hook tests in `.claude/hooks/tests/`, select by scope with `python3 .claude/hooks/tests/run_tests.py` flags (`--hook`, `--file`, `--changed`, `--since`) so files run in parallel; exit 3 means unstable source, not failure.
