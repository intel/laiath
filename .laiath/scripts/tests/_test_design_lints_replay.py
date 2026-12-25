#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Replay of the design-time validation lints over historical testsets (task 10-29-harness-validation-design-lints, D37).

Suites (argv; none = all): `historical-r1r2` (R1 `perf-sweep-runner`, R2 `cargo-evidence-per-test`),
`historical-r3` (R3 `drivers-missing-file` run.cmd / replay --output paths), `inflight` (no new-rule error on a task
created before DESIGN_LINTS_SINCE).
Run: python _test_design_lints_replay.py historical-r1r2 historical-r3 inflight

Fixtures: fixtures/design_lints/<ntN>/ = the archived validation-testset.yaml of the issue-1662 runs (post-fix text,
copied unedited) + a task.json whose createdTs is AFTER DESIGN_LINTS_SINCE (the archive holds no task.json; the
original run date is the task dir name, recorded in task.json) so the C-CUT sink makes findings errors. The pre-fix
text of a failed case is `<ntN>/<id>-prefix.yaml`, restored verbatim from the run's validation-runs.jsonl `case_def`
(the source file:line is the first comment of each file).
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import scope_validate  # noqa: E402
from validation_lint import lint_testset  # noqa: E402

FIX = HERE / "fixtures" / "design_lints"

# (rule id, run, fixture file, case id, source evidence path in the raw dump)
R1R2_FLAGGED = [
    ("perf-sweep-runner", "nt0", "validation-testset.yaml", "V14",
     "newtest0/.../10-23-issue-1662/validation-runs.jsonl (V14 at_base INCONCLUSIVE 03:23, FAIL 03:40; runs/V14-at-base.log)"),
    ("perf-sweep-runner", "nt1", "validation-testset.yaml", "V13",
     "newtest1/.../10-25-issue-1662/validation-runs.jsonl (V13 at_base FAIL 2026-10-26T00:21)"),
    ("perf-sweep-runner", "nt2", "validation-testset.yaml", "V26",
     "newtest2/.../10-26-issue-1662/validation-runs.jsonl (V26 at_base FAIL 14:42, 14:45)"),
    ("perf-sweep-runner", "nt3", "validation-testset.yaml", "V25",
     "newtest3/.../10-28-issue-1662/validation-runs.jsonl (V25 at_base FAIL 07:39)"),
    ("cargo-evidence-per-test", "nt3", "V06-prefix.yaml", "V06",
     "newtest3/.../10-28-issue-1662/validation-runs.jsonl:29 and check-findings.md:420 (serial libtest, split `... ok` line, runs/V06-20261028T133750Z.log:149-167)"),
    ("cargo-evidence-per-test", "nt0", "V06-prefix.yaml", "V06",
     "newtest0/.../10-23-issue-1662/validation-runs.jsonl:11 (V06 INCONCLUSIVE, --nocapture --test-threads=1)"),
    ("cargo-evidence-per-test", "nt2", "V05-prefix.yaml", "V05",
     "newtest2/.../10-26-issue-1662/validation-runs.jsonl:26 (V05 FAIL, `--test-threads=1` in the kgpu cmd)"),
]

# Later-passing cases on an unchanged definition (validation-runs.jsonl def_hash): (run, case id, rules to check clean)
R1R2_CLEAN = [
    ("nt3", "V01", ("perf-sweep-runner", "cargo-evidence-per-test"),
     "newtest3 validation-runs.jsonl:7,8,13,17 (PASS x4, def c2ce0bf9fa)"),
    ("nt2", "V01", ("perf-sweep-runner", "cargo-evidence-per-test"),
     "newtest2 validation-runs.jsonl:16,48,58 (PASS x3, def e86e46e0e1)"),
    ("nt0", "V06", ("perf-sweep-runner",),
     "newtest0 validation-runs.jsonl:14,31 (PASS x2, def 31e89b593e); R2 not pinned: its post-fix tolerant per-test "
     "patterns under --nocapture --test-threads=1 are an R2 error (scope-change SC1)"),
]


# R3 (message prefixes `run.cmd path` / `replay --output`; rule id drivers-missing-file is shared with older checks).
# Stub files (empty) under a fixture dir stand for the repo/task paths that existed at the run; the one absent path is
# the pinned cause. (run, fixture file, case id, substring every pinned finding set must contain, source evidence)
R3_PREFIXES = ("run.cmd path", "replay --output")
R3_FLAGGED = [
    ("nt0", "V03-prefix.yaml", "V03", "scenarios/cpu_live.py",
     "newtest0 validation-runs.jsonl:2 (V03 FAIL) and runs/V03-20261023T031228Z.log:50 `can't open file .../scenarios/cpu_live.py`; "
     "stubs = the scenario/tool files that ran before it (prereq selftest passed at log :49); paths after it in the cmd are stubbed too "
     "(existence then unknown) so cpu_live.py is the only missing path"),
    ("nt0", "V04-prefix.yaml", "V04", "fixtures/V09.server.log",
     "newtest0 validation-runs.jsonl:5 (V04 FAIL, replay loop without cp) and runs/V04-20261023T034924Z.log:1 "
     "`cannot read --output: ... fixtures/V09.server.log`"),
    ("nt3", "V04-prefix.yaml", "V04", "fixtures/V10.log",
     "newtest3 validation-runs.jsonl:24 (V04 FAIL, exit 1 in 0.1 s) and runs/V04-20261028T125152Z.log "
     "`cannot read --output: ... fixtures/V10.log`"),
]
# Clean: no finding of any severity with an R3 prefix for the case
R3_CLEAN = [
    ("nt0", "validation-testset.yaml", "V04",
     "newtest0 validation-runs.jsonl:56 (V04 PASS, def b81154d9d8b4): `cp \"$f\" $T/fixtures/$c.server.log` then replay --output of that path "
     "in the same cmd (testset line 131): produced in cmd, no finding"),
    ("nt3", "validation-testset.yaml", "V04",
     "newtest3 validation-runs.jsonl:25 (V04 PASS, def c9dd4f04e9fc): cmd runs replay/replay_latest_pass.py (stub), no fixture path"),
    ("nt3", "V25-prefix.yaml", "V25",
     "newtest3 validation-runs.jsonl:1 (V25 at_base FAIL): the missing path was in the BASE tree (R1 territory); R3 is head-only "
     "(D24), the head path workloads/tests_e2e/test_perf_sweep.py exists"),
]


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"{msg} ... ok")


def _lint(run: str, name: str) -> tuple[list, list]:
    d = FIX / run
    ts = yaml.safe_load((d / name).read_text(encoding="utf-8"))
    return lint_testset(ts, task_dir=d)


def suite_historical_r1r2() -> None:
    for run in sorted({r for _rule, r, *_ in R1R2_FLAGGED} | {c[0] for c in R1R2_CLEAN}):
        expect(scope_validate.created_after_design_lints(FIX / run),
               f"fixture {run}/task.json createdTs is after DESIGN_LINTS_SINCE (findings are errors)")

    for rule, run, name, cid, src in R1R2_FLAGGED:
        errors, _warnings = _lint(run, name)
        hit = [m for r, c, m in errors if r == rule and c == cid]
        expect(bool(hit), f"{run}/{name} {cid}: {rule} is an ERROR (source {src})")
    print("replay r1r2-flagged ok")

    for run, cid, rules, src in R1R2_CLEAN:
        errors, warnings = _lint(run, "validation-testset.yaml")
        for rule in rules:
            if rule == "perf-sweep-runner":
                hit = [1 for r, c, _m in errors + warnings if r == rule and c == cid]
            else:
                hit = [1 for r, c, _m in errors if r == rule and c == cid]
            expect(not hit, f"{run} {cid}: no {rule} {'finding' if rule == 'perf-sweep-runner' else 'error'} (source {src})")
    print("replay r1r2-clean ok")


def _r3(items: list) -> list[tuple[str, str]]:
    return [(c, m) for _r, c, m in items if m.startswith(R3_PREFIXES)]


def suite_historical_r3() -> None:
    for run in sorted({r for r, *_ in R3_FLAGGED} | {c[0] for c in R3_CLEAN}):
        expect(scope_validate.created_after_design_lints(FIX / run),
               f"fixture {run}/task.json createdTs is after DESIGN_LINTS_SINCE (findings are errors)")

    for run, name, cid, needle, src in R3_FLAGGED:
        errors, _warnings = _lint(run, name)
        hit = [m for r, c, m in errors if r == "drivers-missing-file" and c == cid and m.startswith(R3_PREFIXES)]
        expect(bool(hit), f"{run}/{name} {cid}: drivers-missing-file R3 finding is an ERROR (source {src})")
        expect(any(needle in m for m in hit), f"{run}/{name} {cid}: a finding names `{needle}`: {hit[:2]}")
        if cid == "V03":
            stubbed = ("ensure_build.sh", "run_case.sh", "prereq.py", "old_tests_unchanged.py", "rung_table.py", "gsm8k.py")
            expect(not any(s in m for m in hit for s in stubbed), f"{run}/{name} {cid}: no finding for a path that existed: {hit}")
    print("replay r3-flagged ok")

    for run, name, cid, src in R3_CLEAN:
        errors, warnings = _lint(run, name)
        hit = [m for c, m in _r3(errors + warnings) if c == cid]
        expect(not hit, f"{run}/{name} {cid}: no run.cmd path / replay --output finding (source {src}): {hit[:2]}")
    print("replay r3-clean ok")


# Rule ids / message prefixes this task introduced (a finding of one of these is `new`)
NEW_RULE_IDS = ("perf-sweep-runner", "cargo-evidence-per-test")


def suite_inflight() -> None:
    tasks_root = HERE / ".." / ".." / "tasks"
    tasks_root = tasks_root.resolve()
    scanned = 0
    for ts_path in sorted(tasks_root.glob("*/validation-testset.yaml")):
        task_dir = ts_path.parent
        if scope_validate.created_after_design_lints(task_dir):
            continue
        try:
            ts = yaml.safe_load(ts_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            print(f"skip {task_dir.name}: unparseable testset ({str(e).splitlines()[0]})")
            continue
        if not isinstance(ts, dict):
            continue
        errors, _warnings = lint_testset(ts, task_dir=task_dir)
        new = [(r, c, m[:120]) for r, c, m in errors
               if r in NEW_RULE_IDS or (r == "drivers-missing-file" and m.startswith(R3_PREFIXES))]
        expect(not new, f"in-flight {task_dir.name}: no new-rule error: {new[:3]}")
        scanned += 1
    print(f"in-flight testsets scanned: {scanned}")
    print("replay inflight-no-new-error ok")


SUITES = {
    "historical-r1r2": suite_historical_r1r2,
    "historical-r3": suite_historical_r3,
    "inflight": suite_inflight,
}


def main(argv: list[str]) -> None:
    names = argv or list(SUITES)
    for n in names:
        if n not in SUITES:
            print(f"FAIL: unknown suite {n} (known: {', '.join(SUITES)})", file=sys.stderr)
            sys.exit(2)
    for n in names:
        SUITES[n]()
    print(f"ALL SUITES OK: {' '.join(names)}")


if __name__ == "__main__":
    main(sys.argv[1:])
