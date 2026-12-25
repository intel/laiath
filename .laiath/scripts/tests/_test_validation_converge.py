#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the R12 converging-validation semantics of validation_status.py.

Suites (argv; default `core`):
  core     committed-only status, tree-keyed run records, pending routing (WP15)
  promote  impact / promote (WP16)
  rates    summary reads validation-status.json and reports pass rates (R13, WP16)

Run:  python .laiath/scripts/tests/_test_validation_converge.py core
Final line: `CORE OK n=<checks>` / `PROMOTE OK n=<checks>` / `RATES OK n=<checks>`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _test_validation_status import (  # noqa: E402
    _GPU_CASE_TMPL,
    _CASE_WITH_CMD_TMPL,
    SCRIPT,
    _find_entry,
    _git,
    _init_repo,
    _run,
    _testset_with_cases,
    _write_script,
    expect,
)

EMPTY_FP = hashlib.sha256(b"").hexdigest()
_COUNT = 0


def check(suite: str, name: str, cond: bool, detail: object = "") -> None:
    """One named check -> one `PASS: <suite>: <name>` line (details only on failure)."""
    global _COUNT
    if not cond:
        print(f"DETAIL: {detail}", file=sys.stderr)
    expect(bool(cond), f"{suite}: {name}")
    _COUNT += 1


def _jl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _setup(deps: str = '["src/**"]', cases: str | None = None) -> tuple[Path, Path]:
    """Repo with a committed src/a.txt and a task whose testset scopes to `deps`."""
    repo = _init_repo()
    (repo / "src").mkdir()
    (repo / "src" / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "src baseline")
    task = repo / ".laiath" / "tasks" / "conv-task"
    _testset_with_cases(
        task, cases or _CASE_WITH_CMD_TMPL.format(cid="C01", cmd="echo ok; exit 0", evidence="")
    )
    ts = task / "validation-testset.yaml"
    ts.write_text(
        ts.read_text(encoding="utf-8").replace('["nope-this-path-does-not-exist/**"]', deps),
        encoding="utf-8",
    )
    return repo, task


def _edit(repo: Path, text: str) -> None:
    (repo / "src" / "a.txt").write_text(text, encoding="utf-8")


def _build(repo: Path, task: Path) -> dict:
    rc, _out, err = _run(repo, "build", str(task))
    assert rc == 0, err
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))


def _head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def test_core() -> None:
    S = "core"

    # 1. clean-run-committed
    repo, task = _setup()
    rc, out, err = _run(repo, "run", str(task), "C01")
    runs = _jl(task / "validation-runs.jsonl")
    st = _build(repo, task)
    c01 = _find_entry(st, "C01")
    check(S, "clean-run-committed",
          rc == 0 and "pending" not in out and len(runs) == 1 and runs[0].get("tree")
          and c01["state"] == "fresh" and not (task / "validation-pending.jsonl").exists(),
          (rc, out, err, runs, c01))

    # 2. dirty-edit-no-flip
    _edit(repo, "v2\n")
    st = _build(repo, task)
    c01 = _find_entry(st, "C01")
    check(S, "dirty-edit-no-flip", c01["state"] == "fresh", c01)

    # 3. dirty-run-pending
    runs_before = (task / "validation-runs.jsonl").read_bytes()
    status_before = (task / "validation-status.json").read_bytes()
    rc, out, err = _run(repo, "run", str(task), "C01")
    pend = _jl(task / "validation-pending.jsonl")
    verify_p = task / "validation-status.verify.json"
    verify = json.loads(verify_p.read_text(encoding="utf-8")) if verify_p.is_file() else {}
    check(S, "dirty-run-pending",
          rc == 0 and "(uncommitted: pending)" in out and len(pend) == 1
          and verify.get("view") == "working-tree"
          and _find_entry(verify, "C01")["state"] == "fresh"
          and (task / "validation-runs.jsonl").read_bytes() == runs_before
          and (task / "validation-status.json").read_bytes() == status_before,
          (rc, out, err, pend))

    # 4. commit-keeps-fresh: commit exactly the verified tree, move the pending
    #    records into the runs file by hand, build -> fresh at the new HEAD.
    old_head = _head(repo)
    _git(repo, "add", "src")
    _git(repo, "commit", "-q", "-m", "commit verified tree")
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        for r in pend:
            f.write(json.dumps(r) + "\n")
    st = _build(repo, task)
    c01 = _find_entry(st, "C01")
    check(S, "commit-keeps-fresh",
          _head(repo) != old_head and st["head_commit"] == _head(repo) and c01["state"] == "fresh"
          and c01.get("verified_tree") == pend[0]["tree"], c01)

    # 5. commit-other-content-stale
    repo, task = _setup()
    _edit(repo, "verified\n")
    rc, out, err = _run(repo, "run", str(task), "C01")
    pend = _jl(task / "validation-pending.jsonl")
    _edit(repo, "different\n")
    _git(repo, "add", "src")
    _git(repo, "commit", "-q", "-m", "commit other content")
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        for r in pend:
            f.write(json.dumps(r) + "\n")
    c01 = _find_entry(_build(repo, task), "C01")
    check(S, "commit-other-content-stale",
          len(pend) == 1 and c01["state"] == "stale" and "code" in c01["stale_reasons"], (pend, c01))

    # 6. streak-by-tree
    repo, task = _setup()
    _run(repo, "run", str(task), "C01")
    _run(repo, "run", str(task), "C01")
    (repo / "README.md").write_text("unrelated change\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-q", "-m", "unrelated")
    c01 = _find_entry(_build(repo, task), "C01")
    check(S, "streak-by-tree", c01["state"] == "fresh" and c01["fresh_pass_count"] == 2, c01)

    # 7. legacy-dirty-stale
    repo, task = _setup()
    head = _head(repo)
    legacy = {"case": "C01", "outcome": "PASS", "commit": head, "tier": "smoke",
              "timestamp": "2026-01-01T00:00:00+00:00"}
    runs_p = task / "validation-runs.jsonl"
    runs_p.write_text(json.dumps({**legacy, "fingerprint": "deadbeef" * 8}) + "\n", encoding="utf-8")
    dirty_entry = _find_entry(_build(repo, task), "C01")
    runs_p.write_text(json.dumps({**legacy, "fingerprint": EMPTY_FP}) + "\n", encoding="utf-8")
    clean_entry = _find_entry(_build(repo, task), "C01")
    check(S, "legacy-dirty-stale",
          dirty_entry["state"] == "stale" and "code" in dirty_entry["stale_reasons"]
          and clean_entry["state"] == "fresh", (dirty_entry, clean_entry))

    # 8. nonmatching-spec
    repo, task = _setup(deps='["src/**", "nope-nothing/**"]')
    rc, out, err = _run(repo, "run", str(task), "C01")
    runs = _jl(task / "validation-runs.jsonl")
    check(S, "nonmatching-spec", rc == 0 and "C01 PASS" in out and runs and runs[0].get("tree"),
          (rc, out, err, runs))

    # 9/10 need a gpu case with a fake EXEC/PROBE/SYNC.
    gpu_cases = _GPU_CASE_TMPL.format(cid="G01", cmd="echo hi; exit 0", evidence="")
    repo, task = _setup(cases=gpu_cases)
    scripts = repo / "scripts"
    scripts.mkdir()
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe.sh", "#!/bin/bash\necho level_zero:gpu:0:fake\n")
    out_file = repo / "sync_commits.txt"
    sync_old = _write_script(
        scripts / "sync_old.sh", '#!/bin/bash\necho "SYNCED $LAIATH_TEST_SHA"\n'
    )
    sync_new = _write_script(
        scripts / "sync_new.sh",
        '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_OUT"\n'
        'echo "SYNCED $LAIATH_SYNC_COMMIT"\n',
    )
    env = {"LAIATH_GPU_MACHINE": "testgpu", "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
           "LAIATH_TEST_SHA": _head(repo), "LAIATH_TEST_OUT": str(out_file)}

    _edit(repo, "gpu-dirty\n")
    rc, out, err = _run(repo, "run", str(task), "G01", env_extra={**env, "LAIATH_GPU_SYNC": sync_old})
    pend = _jl(task / "validation-pending.jsonl")
    check(S, "old-sync-fails-closed",
          rc == 0 and "INCONCLUSIVE" in out and pend
          and pend[-1].get("inconclusive_reason") == "remote-stale", (rc, out, err, pend))

    env["LAIATH_GPU_SYNC"] = sync_new
    _run(repo, "run", str(task), "G01", env_extra=env)
    _run(repo, "run", str(task), "G01", env_extra=env)
    _edit(repo, "gpu-dirty-2\n")
    _run(repo, "run", str(task), "G01", env_extra=env)
    shas = out_file.read_text(encoding="utf-8").split() if out_file.is_file() else []
    check(S, "sync-commit-deterministic",
          len(shas) == 3 and shas[0] == shas[1] and shas[2] != shas[0] and shas[0] != _head(repo),
          shas)

    # 11. snapshot-commit-fail-closed: no snapshot commit -> never sync HEAD for a dirty scope.
    n_synced = len(shas)
    stub = (
        "import sys; sys.path.insert(0, sys.argv[1]); import validation_status as v; "
        "v._snapshot_commit = lambda *a: ''; sys.argv = ['validation_status.py'] + sys.argv[2:]; "
        "sys.exit(v.main())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", stub, str(SCRIPT.parent), "run", str(task), "G01"],
        cwd=repo, capture_output=True, text=True, encoding="utf-8", env={**os.environ, **env},
    )
    pend = _jl(task / "validation-pending.jsonl")
    shas = out_file.read_text(encoding="utf-8").split() if out_file.is_file() else []
    check(S, "snapshot-commit-fail-closed",
          proc.returncode == 0 and "INCONCLUSIVE" in proc.stdout and len(shas) == n_synced
          and pend[-1].get("inconclusive_reason") == "remote-stale",
          (proc.returncode, proc.stdout, proc.stderr, shas))

    print(f"CORE OK n={_COUNT}")


def _promote_setup(extra_case: str = "", a_cmd: str = "echo ok; exit 0") -> tuple[Path, Path]:
    """Repo with committed src/a/f.txt + src/b/f.txt; case A scoped to src/a, B to src/b.

    A and B each get one clean committed run; src/a/f.txt is then edited (uncommitted)."""
    def case(cid: str, cmd: str, scope: str) -> str:
        return _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=f'    deps: ["{scope}"]')
    cases = case("A", a_cmd, "src/a/**") + case("B", "echo ok; exit 0", "src/b/**") + extra_case
    repo, task = _setup(cases=cases)
    for d in ("a", "b"):
        (repo / "src" / d).mkdir()
        (repo / "src" / d / "f.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "scoped files")
    _run(repo, "run", str(task), "A")
    _run(repo, "run", str(task), "B")
    (repo / "src" / "a" / "f.txt").write_text("v2\n", encoding="utf-8")
    return repo, task


def _impact_of(repo: Path, task: Path, *extra: str) -> tuple[int, dict]:
    rc, out, err = _run(repo, "impact", str(task), *extra)
    lines = [ln for ln in out.splitlines() if ln.startswith("IMPACT ")]
    return rc, (json.loads(lines[0][len("IMPACT "):]) if lines else {"_out": out, "_err": err})


def _task_bytes(task: Path) -> dict:
    names = ("validation-runs.jsonl", "validation-status.json",
             "validation-pending.jsonl", "validation-status.verify.json")
    return {n: (task / n).read_bytes() if (task / n).is_file() else None for n in names}


def test_promote() -> None:
    S = "promote"

    # 1. impact-affected-equals-stale
    repo, task = _promote_setup()
    rc, imp = _impact_of(repo, task)
    check(S, "impact-affected-equals-stale",
          rc == 0 and imp.get("affected") == ["A"] and imp.get("regressions") == [], imp)

    # 2. impact-target-listed
    rc, imp = _impact_of(repo, task, "--target", "A")
    _run(repo, "run", str(task), "A")
    rc2, imp2 = _impact_of(repo, task, "--target", "A")
    check(S, "impact-target-listed",
          imp.get("to_run") == ["A"] and imp.get("targeted") == ["A"] and imp2.get("to_run") == []
          and imp2.get("failing_targets") == [], (imp, imp2))

    # 3. promote-refuses-unrun
    repo, task = _promote_setup()
    files = _task_bytes(task)
    rc, out, err = _run(repo, "promote", str(task))
    check(S, "promote-refuses-unrun", rc == 3 and "to_run: A" in out and _task_bytes(task) == files,
          (rc, out, err))

    # 4. promote-refuses-target-fail
    fail_case = _CASE_WITH_CMD_TMPL.format(cid="F", cmd="exit 1", evidence='    deps: ["src/a/**"]')
    repo, task = _promote_setup(extra_case=fail_case)
    _run(repo, "run", str(task), "A")
    _run(repo, "run", str(task), "F")
    files = _task_bytes(task)
    rc, out, err = _run(repo, "promote", str(task), "--target", "A,F")
    check(S, "promote-refuses-target-fail",
          rc == 3 and "failing_targets: F" in out and _task_bytes(task) == files, (rc, out, err))

    # 5. promote-refuses-regression
    repo, task = _promote_setup(a_cmd="grep -q v1 src/a/f.txt")
    ran = _run(repo, "run", str(task), "A")[1]
    imp = _impact_of(repo, task)[1]
    rc, out, err = _run(repo, "promote", str(task))
    check(S, "promote-refuses-regression",
          "A FAIL" in ran and rc == 3 and "regressions: A" in out and imp.get("regressions") == ["A"],
          (ran, rc, out, err, imp))

    # 6. promote-ok-then-commit-fresh
    repo, task = _promote_setup()
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    st = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    gone = (not (task / "validation-pending.jsonl").exists()
            and not (task / "validation-status.verify.json").exists())
    fresh_now = _find_entry(st, "A")["state"] == "fresh"
    _git(repo, "commit", "-q", "-am", "verified change")
    st2 = _build(repo, task)
    check(S, "promote-ok-then-commit-fresh",
          rc == 0 and out.startswith("PROMOTED ") and gone and fresh_now
          and _find_entry(st2, "A")["state"] == "fresh" and _find_entry(st2, "B")["state"] == "fresh"
          and st2["summary"]["gate_ready"] == st["summary"]["gate_ready"]
          and st2["head_commit"] == _head(repo),
          (rc, out, err, _find_entry(st2, "A")))

    # 7. post-commit-promote: committing the verified tree without promote keeps the pass
    #    (R15 pending carry: fresh, from_pending); promote then moves it into the runs file.
    repo, task = _promote_setup()
    _run(repo, "run", str(task), "A")
    _git(repo, "commit", "-q", "-am", "commit first")
    carried = _find_entry(_build(repo, task), "A")
    rc, out, err = _run(repo, "promote", str(task))
    fresh = _find_entry(json.loads((task / "validation-status.json").read_text(encoding="utf-8")), "A")
    check(S, "post-commit-promote",
          carried["state"] == "fresh" and carried.get("from_pending") is True
          and rc == 0 and out.startswith("PROMOTED 1 ")
          and fresh["state"] == "fresh" and not fresh.get("from_pending"),
          (carried, rc, out, err, fresh))

    # 8. summary-pending-block
    repo, task = _promote_setup()
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "summary", str(task))
    with_pending = json.loads(out.split("VALIDATION_SUMMARY ", 1)[1]) if rc == 0 else {}
    _run(repo, "promote", str(task))
    rc, out, err = _run(repo, "summary", str(task))
    without = json.loads(out.split("VALIDATION_SUMMARY ", 1)[1]) if rc == 0 else {"pending": 1}
    check(S, "summary-pending-block",
          with_pending.get("pending") == {"runs": 1, "pass": 1, "fail": 0} and "pending" not in without,
          (with_pending, without))

    # 9. impact-unscoped-case: no testset deps + a case without own deps = whole
    #    repo; an edit outside every scoped case's deps must still affect it.
    scoped = _CASE_WITH_CMD_TMPL.format(cid="A", cmd="echo ok; exit 0", evidence='    deps: ["src/**"]')
    whole = _CASE_WITH_CMD_TMPL.format(cid="W", cmd="echo ok; exit 0", evidence="")
    repo, task = _setup(deps="[]", cases=scoped + whole)
    ts = task / "validation-testset.yaml"  # keep the task's own artifacts out of W's scope
    ts.write_text(ts.read_text(encoding="utf-8").replace(
        "deps_exclude: []", 'deps_exclude: [".laiath/**"]'), encoding="utf-8")
    (repo / "other.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-q", "-m", "other")
    _run(repo, "run", str(task), "A")
    _run(repo, "run", str(task), "W")
    (repo / "other.txt").write_text("v2\n", encoding="utf-8")
    rc, imp = _impact_of(repo, task)
    check(S, "impact-unscoped-case", rc == 0 and imp.get("affected") == ["W"], imp)

    # 10. append-committed-summary: a committed (non-pending) append shows in `summary`
    #     with no explicit `build`.
    extra = _CASE_WITH_CMD_TMPL.format(cid="C", cmd="echo ok; exit 0", evidence='    deps: ["src/**"]')
    repo, task = _promote_setup(extra_case=extra)
    _git(repo, "checkout", "--", "src")  # clean tree: the append is not pending
    _build(repo, task)

    def _smoke_pass() -> int:
        rc, out, err = _run(repo, "summary", str(task))
        return json.loads(out.split("VALIDATION_SUMMARY ", 1)[1])["tier0"]["pass"] if rc == 0 else -1

    before = _smoke_pass()
    rc, out, err = _run(repo, "append", str(task), json.dumps(
        {"case": "C", "outcome": "PASS", "commit": _head(repo),
         "tree": _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()}))
    after = _smoke_pass()
    check(S, "append-committed-summary", rc == 0 and "pending" not in out and after == before + 1,
          (rc, out, err, before, after))

    print(f"PROMOTE OK n={_COUNT}")


def _rates_entry(cid: str, smoke: bool, state: str, outcome: str | None, blocked: bool = False) -> dict:
    e = {"id": cid, "title": "t", "tier": "smoke" if smoke else "full", "smoke": smoke,
         "machine_required": "any", "state": state, "stale_reasons": [], "changed_paths": [],
         "fresh_pass_count": 2 if state == "fresh" and outcome == "PASS" else 0}
    if outcome:
        e["last_outcome"] = outcome
    if blocked:
        e["blocked_by"] = ["X:stale"]
    return e


FIXTURE_HEAD = "f00dfeed" * 5


def _write_rates_fixture(task: Path) -> None:
    """validation-status.json that deliberately disagrees with the testset/runs."""
    gpu = ([_rates_entry("G-s1", True, "fresh", "PASS"), _rates_entry("G-s2", True, "not_run", None)]
           + [_rates_entry(f"G-f{i}", False, "not_run", None) for i in range(3)])
    harness = ([_rates_entry(f"H-s{i}", True, "fresh", "PASS") for i in range(7)]
               + [_rates_entry("H-s7", True, "not_run", None)]
               + [_rates_entry(f"H-f{i}", False, "fresh", "PASS") for i in range(4)]
               + [_rates_entry("H-f4", False, "fresh", "FAIL"),
                  _rates_entry("H-f5", False, "stale", "PASS"),
                  _rates_entry("H-f6", False, "fresh", "PASS", blocked=True)])
    status = {
        "schema": "validation-status/v1", "task": "fixture", "head_commit": FIXTURE_HEAD,
        "taxonomy": {"GPU E2E (with API)": {"ci/api-test": gpu}, "harness": {"harness/unit": harness}},
        "lint_errors": [], "lint_warnings": [], "unclassified_case_ids": [], "machine_errors": [],
        "summary": {"total_cases": 20, "fresh": 0, "stale": 0, "not_run": 0, "gate_ready": False},
    }
    (task / "validation-status.json").write_text(json.dumps(status), encoding="utf-8")


def _rates_summary(repo: Path, task: Path) -> dict:
    rc, out, err = _run(repo, "summary", str(task))
    assert rc == 0, err
    return json.loads(out.split("VALIDATION_SUMMARY ", 1)[1])


def _fmt_rates(r: dict) -> str:
    return " | ".join(
        f"{k} {r[k]['pass']}/{r[k]['total']} (gpu {r[k]['gpu_e2e']['pass']}/{r[k]['gpu_e2e']['total']})"
        for k in ("all", "tier0", "tier1", "tier2"))


def test_rates() -> None:
    S = "rates"
    repo, task = _setup()
    _write_rates_fixture(task)
    summ = _rates_summary(repo, task)
    rates = summ.get("rates", {})

    check(S, "rates-gpu-e2e-split",
          _fmt_rates(rates) == "all 12/20 (gpu 1/5) | tier0 8/10 (gpu 1/2) | tier1 4/10 (gpu 0/3) | tier2 0/0 (gpu 0/0)",
          rates)
    check(S, "rates-from-file",
          summ.get("source") == "file" and summ.get("status_head") == FIXTURE_HEAD
          and summ.get("head") == _head(repo) and rates["all"]["total"] == 20, summ)
    check(S, "rates-additive",
          all(rates["all"][k] == rates["tier0"][k] + rates["tier1"][k] + rates["tier2"][k] for k in ("pass", "total"))
          and all(rates["all"]["gpu_e2e"][k] == sum(rates[t]["gpu_e2e"][k] for t in ("tier0", "tier1", "tier2"))
                  for k in ("pass", "total")), rates)
    print("converge-tiers rates-split ok")

    (task / "validation-status.json").unlink()
    check(S, "summary-missing-file-computed", _rates_summary(repo, task).get("source") == "computed")

    print(f"RATES OK n={_COUNT}")


def main() -> int:
    suites = sys.argv[1:] or ["core"]
    fns = {"core": test_core, "promote": test_promote, "rates": test_rates}
    for s in suites:
        if s not in fns:
            print(f"FAIL: unknown or unavailable suite {s!r}", file=sys.stderr)
            return 2
        fns[s]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
