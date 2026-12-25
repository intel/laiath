# `.claude/hooks/tests/` — how to run

Stdlib-only, parallel, selective test runner for the hook/harness test suite.
Each test file runs in its own subprocess, so files schedule onto a thread
pool with no shared-process state. All files share one hashed snapshot of
`.claude/hooks/` (see `_hooksnapshot.py`), so a concurrent edit of the live
tree cannot change what a running test loads.

## Quick commands

```bash
# Full run (parallel, default -j = os.cpu_count())
python3 .claude/hooks/tests/run_tests.py

# Only the files covering one hook (by basename)
python3 .claude/hooks/tests/run_tests.py --hook protected-path-gate.py

# Only files covering sources changed since a ref (+ working tree)
python3 .claude/hooks/tests/run_tests.py --since main

# Only files covering uncommitted working-tree changes
python3 .claude/hooks/tests/run_tests.py --changed

# Same, but fall back to the full run on any unmapped changed file (old behaviour; by default only an
# unmapped .claude/hooks file does, and unmapped .laiath/scripts files are listed with a by-name pytest line)
python3 .claude/hooks/tests/run_tests.py --changed --strict-unmapped

# One specific file (path relative to tests/)
python3 .claude/hooks/tests/run_tests.py --file core_gates/test_core_gates.py

# Dry run: show what would be selected + est. time, without running
python3 .claude/hooks/tests/run_tests.py --list

# Serial fallback: one pytest invocation over the whole directory
python3 .claude/hooks/tests/run_tests.py --pytest
```

`--hook`, `--file` can be repeated. `--hook`/`--since`/`--changed` fall back to
a **full run with a printed warning** if a changed path is not in any
`MANIFEST["covers"]` entry (under-selecting silently would be worse than
over-running). Exit codes: `0` pass, `1` genuine failure, `3` source unstable
(the hooks tree kept changing; verdict withheld).

Files marked `kind: "pytest"` in `MANIFEST` run as `python3 -m pytest <file>`;
the runner uses the current interpreter if it can import pytest, else
`.venv/bin/python`. All other files run as `python3 <file>`. Children get a
scrubbed environment (`LAIATH_HOOK_*` overrides dropped, no bytecode writes).

## Layout

Tests live in area folders; the `MANIFEST` in `run_tests.py` is the single
source of truth (per-file `covers`, `est_s`, `kind`, optional `xfail`) and
`meta/test_runner_manifest.py` fails if it drifts from the files on disk.

- `audit_loop/` — `audit-loop-enforcer.py`, `stop-audit-enforcer.py` (smoke scripts)
- `core_gates/` — `test-suite-gate.py`, `inject-subagent-context.py`,
  `kernel-validation-gate.py`
- `post_merge/` — `post-merge-followup-check.py`
- `laiath_scripts/` — `.laiath/scripts/task.py` (smoke scripts)
- `meta/` — drift guard for the manifest and the snapshot-settle logic (not
  hook tests)
- top level (flat) — tests that predate the area layout and still read the
  live hooks tree directly; they are grandfathered in
  `meta/test_runner_manifest.py`'s `LEGACY_LIVE_TREE_TESTS` and should be moved
  into an area folder and onto `_hookharness` when next touched
- `_hookharness.py`, `_hooksnapshot.py`, `run_tests.py` — shared infrastructure
- `fixtures/` — static test data

See `python3 .claude/hooks/tests/run_tests.py --list` for the live mapping; do
not duplicate it in prose elsewhere.

Hooks with no runnable test are listed in `UNTESTED_HOOKS` in `run_tests.py`;
three of them (`inject-subtasks-ledger.py`, `inject-validation-status.py`,
`plan-write-gate.py`) have underscore-prefixed `_test_*.py` scripts that the
runner does not discover.

## Expected failures (`xfail`)

A `MANIFEST` entry with `xfail: "<reason>"` still runs but its failure is
reported as `XFAIL` and does not fail the run; if it starts passing the run
fails with `XPASS` until the marker is removed. No file is currently marked.

## Runtime budget and timing

Per file: aim <=30s, hard cap `FILE_BUDGET_S` (60s) on `est_s`, enforced by
`meta/test_runner_manifest.py`. `BUDGET_EXCEPTIONS` (one file today: `test_protected_path_gate.py`, ceiling 120s; the dict in
`run_tests.py` is the source) is the shrink-only escape hatch. The runner warns when a file runs >1.5x its `est_s`
and prints a non-failing summary of files that exceeded their budget.

Measured on a 6-core box (`est_s` in `MANIFEST` is the serial, uncontended
time): full parallel run ~18s wall, ~71s summed serial. Slowest files:
`test_plan_explore_budget.py` ~13s, `meta/test_snapshot_settle.py` ~9s,
`test_implement_dispatch_gate.py` ~9s, `test_verdict_corpus.py` ~5s,
`test_hook_errors.py` ~4s, `test_implement_tests_gate.py` ~4s; everything else
is <=2s.
