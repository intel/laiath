# `.claude/hooks/tests/` — how to write a new test

## Placement

Put a new test file in the area folder of the hook it tests (see `README.md`'s
layout). If no folder fits, create one — don't add files at the top level next
to `_hookharness.py`/`run_tests.py`.

Every file must:

- Have a **globally-unique basename** (`test_<area>_<thing>.py` for
  unittest/pytest files, `smoke_<thing>.py` for self-checking scripts). There
  is no `__init__.py` anywhere in this tree, so pytest's duplicate-basename
  collection error is real.
- Get a `MANIFEST` entry in `run_tests.py` with `covers` (tuple of
  repo-relative hook/source paths it exercises), `est_s` (measured standalone
  seconds, integer >= 1) and, unless it is a plain `unittest` file, `kind`
  (`"script"` for `smoke_*`, `"pytest"` for a file without a
  `unittest.main()` entry point). `meta/test_runner_manifest.py` fails the
  build if a discovered file has no entry, an entry's `covers` path does not
  exist, a hook is covered by neither an entry nor `UNTESTED_HOOKS`, or `kind`
  disagrees with the file.

**Filenames must describe what is tested, not an arbitrary label.** Never name
a file after a bare sequence/round/batch number — a reader must be able to tell
what a file covers from its name alone.

## Required boilerplate

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
<one-line description of what this file covers>.

Run with:
    python3 .claude/hooks/tests/<dir>/<file>.py -v
    python3 .claude/hooks/tests/run_tests.py --file <dir>/<file>.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import load_hook, run_main, HOOKS_DIR  # noqa: E402

...

if __name__ == "__main__":
    unittest.main(verbosity=2)
```

The old `python -m unittest .claude/hooks/tests/<path>` invocation is
broken on Python 3.13 (`ValueError: Empty module name`, caused by the
leading dot in `.claude`) — don't document it. `python3 <file>.py` and
`run_tests.py --file <path>` are the supported invocations; `pytest` also
works for anyone with `.venv` active.

## Never subclass a `TestCase` that already has `test_*` methods

A subclass inherits (and re-runs) every `test_*` method of its parent, so a
chain of test classes each extending the previous one multiplies executions.
If two test classes need shared `setUp`/helpers/class attributes, put them in
a **test-less harness base class** (no `test_*` methods) and have both test
classes inherit from that, not from each other.

## Runtime budgets

- Per file: aim ≤30s, **hard cap ≤60s** (`FILE_BUDGET_S` in `run_tests.py`),
  **enforced** by `meta/test_runner_manifest.py`'s
  `test_every_file_est_s_within_its_budget` — that test fails the build if
  any MANIFEST file's `est_s` exceeds its budget. Split into multiple files
  along real behavioral boundaries before exceeding this (not by bare
  round-number ranges — see the filename rule above).
- Per test: ≤5s.
- Update `est_s` in `MANIFEST` whenever a file's timing changes materially —
  `run_tests.py` warns when an actual run exceeds 1.5x `est_s`, which is
  the practical signal that `est_s` (or the file's split boundary) has
  drifted. `run_tests.py` also prints a non-failing end-of-run summary
  listing any file whose actual measured time exceeded its budget (ceiling
  if excepted below, else `FILE_BUDGET_S`) — a warning, not a failure.
- **Enforcement is T-only** (wall-clock runtime), never test-count: a file's
  number of `test_*`/`subTest` cases is unrelated to its runtime in this
  tree (a 1-test file has been observed taking 149s while a 63-test file
  takes 1.1s), so there is no N-based exemption or trigger anywhere in this
  policy — don't add one.
- **Exceptions**: a file already over budget when this cap was added is
  grandfathered in `run_tests.py`'s `BUDGET_EXCEPTIONS` dict (path ->
  `(ceiling_s, reason)`), checked by
  `test_budget_exceptions_are_live_and_justified`. An exception's ceiling
  may only **shrink** in a future edit, never grow, and it must always have
  `est_s > FILE_BUDGET_S` and a non-empty reason (a fixed/split file must be
  removed from the dict, not left in with a now-stale ceiling). **New tests
  on an excepted file must go into a new file instead** of growing the
  excepted one further.

`BUDGET_EXCEPTIONS` currently holds one file, `test_protected_path_gate.py` (ceiling 120 s, one gate subprocess per case); every other file is under the cap. Read the dict in `run_tests.py` for the live list: this sentence is not the source.

## Splitting a slow cross-product/corpus-sweep test

If a corpus-sweep/cross-product test method would push its file over the
<=30s aim (or the <=60s cap), don't widen the budget — split one named loop
axis of the cross-product into separate files:

1. Put the shared fixtures/constants (the loop axes, any shared helper) in a
   test-less mixin, plus a dict mapping split-name -> the subset of one axis's
   keys that split covers, and a parameterized helper that runs the full
   cross-product restricted to that split.
2. Give each split its own file with one class/one test method calling the
   helper with its split name.
3. Add a cheap **partition-completeness test** (no corpus loop) asserting the
   splits are disjoint and their union equals the full original axis — this
   proves the split did not silently drop coverage.

## Rules for CPU-bound fuzz/timing/DoS tests

- Bounded iterations and fixed seeds — no open-ended or system-time-seeded
  randomness; a flaky/slow fuzz test is worse than a smaller deterministic
  one.
- Input sizes no larger than needed to demonstrate the property under test.
- Timing-bound assertions need real margin over measured cost, not the
  tightest bound that happens to pass once: parallel execution (this very
  runner) increases CPU contention and makes tight timing assertions flakier.
- Filename convention: include `_fuzz_` or `_timing_` in the name so these
  files are easy to spot as CPU-heavy.
- `subTest` is fine for small table-driven cases but avoid large or
  cross-product corpora — every case costs real wall time in this suite,
  unlike a mocked/instant unit test.

## Prefer in-process over subprocess-per-test

Prefer `run_main` (calls the hook's `main()` in-process, capturing
stdout/stderr) over spawning a real `subprocess.run([...])` per test —
Python startup cost adds up across hundreds of test cases. Reserve genuine
subprocess/real-git tests for cases that specifically need to exercise the
real entry point (e.g. argv parsing, real git plumbing). Use `setUpClass`
for read-only fixtures shared across a class's test methods.

## Isolation rules

- Use temp dirs only (`tempfile.mkdtemp()` / `TemporaryDirectory`) — never
  write under `REPO_ROOT`.
  Importing `_hookharness` gives the process a self-cleaning temp scope: every
  such directory is removed at exit, even when a test forgot its own cleanup.
- Restore `os.environ` via `try/finally` or `mock.patch.dict` — don't leak
  env var changes across tests.
- No cross-class or cross-file ordering dependence. Files now run in
  separate subprocesses under `run_tests.py` (and in a single process, but
  still independently collected, under `pytest`) — a test that silently
  relies on another file/class having already run first is a latent bug to
  flag, not something to depend on by habit.
- **Read hook source only through `_hookharness.HOOKS_DIR` / `load_hook`.**
  Every process in a run gets one fixed, hashed snapshot of `.claude/hooks/`
  (`_hooksnapshot.py`) instead of the live tree, so a test loading a hook
  mid-edit by another concurrent agent can't see a half-written file.
  Never redefine your own `HOOKS_DIR =` / `def load_hook`, never build a
  `.claude/hooks` path from `REPO_ROOT`, and never reach a hook via a
  `__file__`-relative `".."` path — all silently read the LIVE tree and opt
  your file out of this isolation (`meta/test_runner_manifest.py`'s
  `test_no_test_file_bypasses_the_hook_snapshot_harness` fails the build if
  you do). Use `_hookharness.LIVE_HOOKS_DIR` for the rare case where a test
  genuinely needs live-tree truth (e.g. an existence check), not the
  snapshot — and add the file to that test's `_LIVE_HOOKS_DIR_ALLOWLIST`
  with a reason. The snapshot/drift mechanism also covers `.claude/settings.json`
  and the `.laiath/scripts/{task,scope_validate,validation_status}.py`
  files it tracks (`_hooksnapshot.TRACKED_SETTINGS`/
  `TRACKED_SCRIPTS`), not just `.claude/hooks/`. `run_tests.py` detects
  drift between two already-taken snapshots (never a live re-read, to avoid
  a TOCTOU gap) after a run and, on any drift, re-runs the FULL current-run
  selection (not a `covers`-based subset -- the hand-maintained `covers`
  lists are known-incomplete) against a fresh snapshot; if the source
  drifts AGAIN during that re-run at all, it exits **3** ("source unstable,
  verdict withheld") rather than reporting a pass or fail against unreliable
  source. The standalone `python3 <file>.py` invocation path has its own,
  independent backstop: `_hookharness.py`'s atexit cleanup hook detects
  drift against the live tree and force-exits the process with code **3**
  (overriding whatever exit code the test run itself produced) when it
  finds any -- there's no re-run machinery available at that scope, so it
  fails closed instead. Before trusting a no-drift failure as genuine (a
  snapshot can be taken mid-way through a multi-step edit, so even the
  second drift-check snapshot can land before the edit finishes), `run_tests.py`
  first waits (`_settle_after_failure`/`_hooksnapshot.wait_quiet`) for the
  source tree to go fully quiet for `SETTLE_QUIET_S` seconds (capped at
  `SETTLE_MAX_WAIT_S` total) and re-snapshots before re-checking for drift;
  if the tree never goes quiet within that bound, the verdict is withheld
  with exit 3 instead.
- Flat top-level tests that predate the snapshot harness are grandfathered
  in `meta/test_runner_manifest.py`'s `LEGACY_LIVE_TREE_TESTS`. The list may
  only shrink: when you touch one, move it into an area folder, switch it to
  `HOOKS_DIR`/`load_hook`, and delete its entry. Never add a new entry.
- Child environment: `run_tests.py` drops `LAIATH_HOOK_*` variables (other than
  its own snapshot hand-off) and sets `PYTHONDONTWRITEBYTECODE=1`. A test that
  needs one of those set must set it itself.
- Known-failing files: set `xfail: "<reason>"` on the MANIFEST entry rather
  than leaving the run red or deleting coverage; see `README.md`.

## HOOK-CHANGE-TRIAGE

A test that fails after a hook change gets one verdict (`SID-009` `§8` M7): HOOK-WRONG (the hook output violates M1-M6, the rule card or the spec: fix the hook, keep the test), TEST-WRONG (the test pins wording no standard requires: change the test), or BOTH (undecidable: record it with `decide.py record` first and cite the `d-` id). A fourth word, ADDED, is for a commit that adds an assertion with new coverage and changes or removes no old assertion: no test failed, so write `failure was "none (new coverage)"`.
Put this comment next to the changed or kept assertion (`C-HK22`):

```
# HOOK-CHANGE-TRIAGE <YYYY-MM-DD> <task-or-commit>: <hook.py> <what changed, one clause>;
# failure was "<assertion or message, <= 80 chars>"; verdict: HOOK-WRONG | TEST-WRONG | BOTH | ADDED;
# evidence: <SID-009 M# | RC<n> | path:line | d-<id>>; action: <test edited | hook fixed | both>.
```

- A changed assertion carries TEST-WRONG or BOTH; HOOK-WRONG goes on the kept assertion.
- ADDED goes only on an assertion that is new; an old assertion that changed carries TEST-WRONG or BOTH, never ADDED.
- The evidence must be checkable.
- Loosening an assertion (`assertEqual` to `assertIn`, dropping a text check, `xfail`) requires the comment.
- The task or commit field names the work (see the filename rule above).
- No retro-fit of old tests.

## Temp paths in tests

A test never writes a literal `/tmp`; the rule is in `.claude/rules/environment-and-shell.md` bullet "Temp & scratch (canonical rule; all OS)".
Use `tempfile` (the runner sets `TMPDIR` to `.laiath/tmp/run/`) or `pytest` `tmp_path`.
A test that builds a pseudo project in a temp dir makes its own `.laiath/` there (`cwd_project_root` stops at it; the run root and the checkout both hold one above), and a test that copies the real `.laiath` ignores `tmp` (pinned by `meta/test_tmp_root.py`).
A hook that must not import `laiath_tmp` in a snapshot inlines `<root>/.laiath/tmp/<name>`.
The lint `core_gates/test_tmp_location_lint.py` and the `TMP-ROOT-VIOLATION` check enforce it.

## Before finishing a change

```bash
python3 .claude/hooks/tests/run_tests.py --changed   # fast, targeted
python3 .claude/hooks/tests/run_tests.py             # full run, once
```

Don't re-run the full suite repeatedly hoping for a different result absent
a specific flakiness concern — a single clean full run is the normal bar
before finishing/committing; a second run is warranted to confirm a fix
after a real failure.
