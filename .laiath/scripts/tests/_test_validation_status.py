#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for validation_status.py's subcommands.

Run directly; exits non-zero on failure. Select a sub-suite via argv:
    python _test_validation_status.py            # all suites
    python _test_validation_status.py required
    python _test_validation_status.py run
    python _test_validation_status.py gpu
    python _test_validation_status.py machine
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import hashlib
import io
import json
import os
import shutil
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
# Line-buffered stdout: a stderr `FAIL:` line must not land mid-line inside a block-buffered PASS line (a case
# filtering `^FAIL` would drop it; V12 2026-10-31).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "validation_status.py").resolve()
PY = os.environ.get("PYTHON", sys.executable)

# Every scratch directory this file creates is removed when the process exits.
_MADE: list[str] = []


def _mkdtemp(prefix: str | None = None) -> str:
    d = tempfile.mkdtemp(prefix=prefix)
    _MADE.append(d)
    return d


def _cleanup_made() -> None:
    for d in _MADE:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_made)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _skip_unless(ok: object, reason: str) -> None:
    """Under pytest a missing prerequisite of an env-gated test is a skip; the script form keeps its own protocol
    (opt-in suite selection, REFUSED exit 3, NO-STACK-TOOL exit 75)."""
    if not ok and "pytest" in sys.modules:
        import pytest
        pytest.skip(reason)


def _live_tools_missing(*, stack_tool: bool = True) -> str:
    """Why the real-tool live tests cannot run here ('' when the box has rustc and, if asked, a stack tool)."""
    if shutil.which("rustc") is None:
        return "rustc not on PATH (the live targets are compiled)"
    if stack_tool and not any(shutil.which(t) for t in ("gdb", "eu-stack", "cdb")):
        return "no stack tool (gdb, eu-stack or cdb) on PATH"
    return ""



def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8"
    )


def _run(repo: Path, *args: str, env_extra: dict | None = None) -> tuple[int, str, str]:
    env = os.environ.copy()
    env.setdefault("LAIATH_CAPTURE_BUDGET", "5")  # a timed-out case's capture stays bounded (before env_extra)
    if env_extra:
        env.update(env_extra)
    env.pop("LAIATH_VALIDATION_BASE", None)
    env.pop("LAIATH_HEADLESS_GOAL", None)
    for key in (
        "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE", "LAIATH_GPU_PROBE",
        "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER",
        "LAIATH_SUBTASKS_FILE",  # the WP ledger is `<task>/subtasks.json` unless a test sets this via env_extra
    ):
        env.pop(key, None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [PY, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True,
        env=env, encoding="utf-8",
    )
    return proc.returncode, proc.stdout, proc.stderr


def _init_repo() -> Path:
    """A throwaway git repo with a `.laiath/` marker (so get_repo_root finds it)."""
    tmp = Path(_mkdtemp(prefix="vstatus-test-"))
    (tmp / ".laiath").mkdir()
    _git(tmp, "init", "-q")
    _git(tmp, "config", "core.fsmonitor", "false")  # else each temp repo leaks a git fsmonitor daemon
    _git(tmp, "config", "user.email", "test@example.com")
    _git(tmp, "config", "user.name", "test")
    (tmp / "README.md").write_text("hello\n", encoding="utf-8")
    _git(tmp, "add", "-A")
    _git(tmp, "commit", "-q", "-m", "init")
    return tmp


def _write_testset(task_dir: Path) -> None:
    """A minimal MAINT testset with zero cases (§7a exemption case)."""
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "validation-testset.yaml").write_text(
        "schema: validation-testset/v1\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: []\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases: []\n",
        encoding="utf-8",
    )


def _put(repo: Path, rel: str, data: "str | bytes") -> None:
    """Write a file under `repo` byte for byte (no newline translation), creating its directory."""
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


# =============================================================================
# `required` suite
# =============================================================================

def test_required() -> None:
    repo = _init_repo()

    # 1. PRESENT: yaml exists.
    task = repo / ".laiath" / "tasks" / "present-task"
    _write_testset(task)
    rc, out, _ = _run(repo, "required", str(task))
    expect(rc == 0, "required: PRESENT exits 0")
    expect(out.startswith("PRESENT"), f"required: PRESENT stdout (got: {out!r})")

    # MAINT / cases:[] variant of PRESENT — build must give gate_ready=true trivially.
    rc, out, _ = _run(repo, "build", str(task))
    expect(rc == 0, "required: build on empty-cases MAINT yaml exits 0")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    expect(status["summary"]["gate_ready"] is True, "required: MAINT empty-cases gate_ready true")

    # 2. EXEMPT: no yaml, base resolves, no dep changes.
    no_yaml_task = repo / ".laiath" / "tasks" / "no-yaml-task"
    no_yaml_task.mkdir(parents=True)
    rc, out, err = _run(repo, "required", str(no_yaml_task), "--base", "HEAD")
    expect(rc == 0, f"required: EXEMPT exits 0 (stderr: {err!r})")
    expect(out.startswith("EXEMPT"), f"required: EXEMPT stdout (got: {out!r})")

    # 3. MISSING: no yaml, dep change under laiath/** vs base.
    (repo / "laiath").mkdir()
    (repo / "laiath" / "src.rs").write_text("fn main() {}\n", encoding="utf-8")
    rc, out, err = _run(repo, "required", str(no_yaml_task), "--base", "HEAD")
    expect(rc == 3, f"required: MISSING exits 3 on dep change (rc={rc}, stderr={err!r})")
    expect("MISSING" in err, f"required: MISSING stderr mentions MISSING (got: {err!r})")

    # 4. unresolvable base: no yaml, no --base, no env, no task.json.base_branch.
    rc, out, err = _run(repo, "required", str(no_yaml_task))
    expect(rc == 3, f"required: unresolvable base exits 3 (rc={rc})")
    expect("MISSING" in err, f"required: unresolvable base stderr mentions MISSING (got: {err!r})")

    # 5. bad --base sha: git diff fails -> MISSING exit 3, never fail-open EXEMPT.
    rc, out, err = _run(repo, "required", str(no_yaml_task), "--base", "deadbeef")
    expect(rc == 3, f"required: bad --base sha exits 3, not fail-open EXEMPT (rc={rc}, stdout={out!r})")
    expect("MISSING" in err, f"required: bad --base sha stderr mentions MISSING (got: {err!r})")

    # 6-18. MAINT (plan.md 18.2 C-MAINT): `<task>/maint-rename.yaml` turns the final MISSING into `MAINT:` only
    # when the dep-set diff is a case-preserving, directional token rename paired line by line. Each case runs in a
    # fresh repo whose base commit holds the files it edits (RT-M9); --base is that commit.
    decl_ok = "from: oldname\nto: laiath\ndecision: d-x\n"
    a_base = "// oldname x\n// OLDNAME Y\n"
    a_head = "// laiath x\n// LAIATH Y\n"

    def maint_case(base_files: dict, decl: str | None = decl_ok):
        mrepo = _init_repo()
        for rel, data in base_files.items():
            _put(mrepo, rel, data)
        _git(mrepo, "add", "-A")
        _git(mrepo, "commit", "-q", "-m", "base")
        sha = _git(mrepo, "rev-parse", "HEAD").stdout.strip()
        mtask = mrepo / ".laiath" / "tasks" / "m-task"
        mtask.mkdir(parents=True)
        if decl is not None:
            (mtask / "maint-rename.yaml").write_text(decl, encoding="utf-8")
        return mrepo, mtask, sha

    def maint_run(mrepo: Path, mtask: Path, sha: str):
        rc, out, err = _run(mrepo, "required", str(mtask), "--base", sha)
        expect("Traceback" not in err, f"required MAINT: no traceback (stderr: {err!r})")
        return rc, out, err

    def expect_missing(label: str, mrepo: Path, mtask: Path, sha: str, *needles: str) -> None:
        rc, out, err = maint_run(mrepo, mtask, sha)
        expect(rc == 3 and "MISSING" in err, f"required MAINT {label}: MISSING exit 3 (rc={rc}, stderr={err!r})")
        expect(out == "", f"required MAINT {label}: nothing on stdout (got: {out!r})")
        for needle in needles:
            expect(needle in err, f"required MAINT {label}: stderr has {needle!r} (got: {err!r})")

    # 6. rename both lines -> MAINT line, rc 0.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    _put(mrepo, "laiath/a.rs", a_head)
    rc, out, err = maint_run(mrepo, mtask, sha)
    expect(rc == 0, f"required MAINT 6: rename-only exits 0 (rc={rc}, stderr={err!r})")
    expect(
        out.strip() == f"MAINT: rename-only oldname->laiath: 2 lines in 1 files vs {sha} (decision d-x)",
        f"required MAINT 6: stdout is the MAINT line (got: {out!r})",
    )

    # 7. one extra non-rename line -> not rename-only.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    _put(mrepo, "laiath/a.rs", a_head + "// extra\n")
    expect_missing("7 extra line", mrepo, mtask, sha, "not rename-only", "lines laiath/a.rs")

    # 8. an untracked file under the dep set.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    _put(mrepo, "laiath/a.rs", a_head)
    _put(mrepo, "laiath/new.rs", "fn n() {}\n")
    expect_missing("8 untracked", mrepo, mtask, sha, "untracked")

    # 9. `Oldname` -> `laiath` is not case-preserving (the rename would give `Laiath`).
    mrepo, mtask, sha = maint_case({"laiath/a.rs": "// Oldname x\n"})
    _put(mrepo, "laiath/a.rs", "// laiath x\n")
    expect_missing("9 case folded", mrepo, mtask, sha, "lines")

    # 10a. a path move that is the token rename, with the token rename inside -> MAINT.
    moved = {"laiath/oldname_b.rs": "// oldname b\n"}
    mrepo, mtask, sha = maint_case(moved)
    _git(mrepo, "mv", "laiath/oldname_b.rs", "laiath/laiath_b.rs")
    _put(mrepo, "laiath/laiath_b.rs", "// laiath b\n")
    rc, out, err = maint_run(mrepo, mtask, sha)
    expect(rc == 0, f"required MAINT 10a: token-rename path move exits 0 (rc={rc}, stderr={err!r})")
    expect("1 lines in 1 files" in out, f"required MAINT 10a: counts the pair once (got: {out!r})")

    # 10b. a move that is not the token rename.
    mrepo, mtask, sha = maint_case({"laiath/x.rs": "// x\n"})
    _git(mrepo, "mv", "laiath/x.rs", "laiath/y.rs")
    expect_missing("10b other move", mrepo, mtask, sha, "path")

    # 10c. the 10a move plus a mode change on the new path.
    mrepo, mtask, sha = maint_case(moved)
    _git(mrepo, "mv", "laiath/oldname_b.rs", "laiath/laiath_b.rs")
    _put(mrepo, "laiath/laiath_b.rs", "// laiath b\n")
    os.chmod(mrepo / "laiath" / "laiath_b.rs", 0o755)
    _git(mrepo, "update-index", "--chmod=+x", "laiath/laiath_b.rs")
    expect_missing("10c mode change", mrepo, mtask, sha, "mode")

    # 11. declaration without `to`.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base}, decl="from: oldname\ndecision: d-x\n")
    _put(mrepo, "laiath/a.rs", a_head)
    expect_missing("11 no `to`", mrepo, mtask, sha, "invalid")

    # 11b. declarations that load to the wrong type: empty file, top-level list, `to: on` (YAML true).
    for label, decl in (
        ("empty file", ""),
        ("top-level list", "- a\n"),
        ("to: on", "from: oldname\nto: on\ndecision: d-x\n"),
    ):
        mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base}, decl=decl)
        _put(mrepo, "laiath/a.rs", a_head)
        expect_missing(f"11b {label}", mrepo, mtask, sha, "invalid")

    # 12. declared, no dep change -> EXEMPT (the declaration is not read).
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    rc, out, err = maint_run(mrepo, mtask, sha)
    expect(rc == 0 and out.startswith("EXEMPT"), f"required MAINT 12: declared, no change is EXEMPT (rc={rc}, out={out!r})")

    # 13. declared + testset, with a non-rename change -> PRESENT (the testset is checked first).
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    _put(mrepo, "laiath/a.rs", "// other\n")
    _write_testset(mtask)
    rc, out, err = maint_run(mrepo, mtask, sha)
    expect(rc == 0 and out.startswith("PRESENT"), f"required MAINT 13: testset wins (rc={rc}, out={out!r})")

    # 14. a binary change under laiath/.
    mrepo, mtask, sha = maint_case({"laiath/blob.bin": b"\x00\x01\x02\n"})
    _put(mrepo, "laiath/blob.bin", b"\x00\x01\x03\n")
    expect_missing("14 binary", mrepo, mtask, sha, "binary")

    # 15. the two lines swapped and both renamed: position pairing refuses it.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": a_base})
    _put(mrepo, "laiath/a.rs", "// LAIATH Y\n// laiath x\n")
    expect_missing("15 swapped lines", mrepo, mtask, sha, "lines laiath/a.rs")

    # 16. a renamed line moved to another file.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": "// oldname 1\n", "laiath/b.rs": "// keep\n"})
    _put(mrepo, "laiath/a.rs", "")
    _put(mrepo, "laiath/b.rs", "// keep\n// laiath 1\n")
    expect_missing("16 line moved across files", mrepo, mtask, sha, "lines")

    # 17. a reverse rename (`laiath` -> `oldname`) is not directional.
    mrepo, mtask, sha = maint_case({"laiath/a.rs": "// laiath z\n"})
    _put(mrepo, "laiath/a.rs", "// oldname z\n")
    expect_missing("17 reverse rename", mrepo, mtask, sha, "lines")

    # 18. a removed `-- ...` SQL comment line is content, not a diff header (workloads/** is in the dep set).
    mrepo, mtask, sha = maint_case({"workloads/q.sql": "-- oldname note\n"})
    _put(mrepo, "workloads/q.sql", "-- laiath note\n")
    rc, out, err = maint_run(mrepo, mtask, sha)
    expect(rc == 0, f"required MAINT 18: SQL comment rename exits 0 (rc={rc}, stderr={err!r})")
    expect("1 lines in 1 files" in out, f"required MAINT 18: counts the pair (got: {out!r})")

    print("required: ALL PASS")


# =============================================================================
# `run` suite
# =============================================================================

_CASE_WITH_CMD_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
{evidence}
"""

_CASE_NO_CMD_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
"""


def _testset_with_cases(task_dir: Path, cases_yaml: str) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "validation-testset.yaml").write_text(
        "schema: validation-testset/v1\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        # deps scoped away from the task dir itself so the run log/status
        # artifacts this suite writes don't self-stale the fingerprint.
        "deps: [\"nope-this-path-does-not-exist/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases:\n" + cases_yaml,
        encoding="utf-8",
    )


def test_run() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "run-task"

    cases = (
        _CASE_WITH_CMD_TMPL.format(cid="C01", cmd="echo hello; exit 0", evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="C02", cmd="echo hello; exit 0",
            evidence='    evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]',
        )
        + _CASE_NO_CMD_TMPL.format(cid="C03")
    )
    _testset_with_cases(task, cases)

    # 1. exit->outcome PASS + log to file + stdout exactly 1 line.
    rc, out, err = _run(repo, "run", str(task), "C01")
    expect(rc == 0, f"run: C01 rc==0 (stderr: {err!r})")
    # plan K1: the CAP line precedes the summary line on every run; besides it, exactly one summary line
    lines = [l for l in out.splitlines() if l.strip() and not l.startswith("[validation_status] CAP case=C01 ")]
    expect(len(lines) == 1, f"run: stdout exactly 1 line besides the CAP line (got: {out.splitlines()!r})")
    expect(lines[0].startswith("C01 PASS exit=0"), f"run: C01 PASS summary (got: {lines[0]!r})")
    log_files = list((task / "runs").glob("C01-*.log"))
    expect(len(log_files) == 1, f"run: C01 log file written (got: {log_files})")
    expect("hello" in log_files[0].read_text(encoding="utf-8"), "run: C01 log contains stdout")

    # 2. evidence_required not matched -> INCONCLUSIVE, gate_ready false.
    rc, out, err = _run(repo, "run", str(task), "C02")
    expect(rc == 0, f"run: C02 rc==0 (stderr: {err!r})")
    expect("INCONCLUSIVE" in out, f"run: C02 downgraded to INCONCLUSIVE (got: {out!r})")
    expect("gate_ready=false" in out, f"run: gate_ready false on INCONCLUSIVE (got: {out!r})")

    # 3. no run.cmd -> exit 2.
    rc, out, err = _run(repo, "run", str(task), "C03")
    expect(rc == 2, f"run: C03 (no cmd) exits 2 (rc={rc})")

    # 4. manual append: PASS for a case with evidence_required but no evidence -> downgraded.
    record = json.dumps({"case": "C02", "outcome": "PASS", "artifact": "x"})
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"run: manual append rc==0 (stderr: {err!r})")
    expect("INCONCLUSIVE" in err, f"run: manual append downgrade note on stderr (got: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1]["outcome"] == "INCONCLUSIVE", f"run: manual append record downgraded (got: {runs[-1]})")

    # 5. def_hash stale on evidence_required edit.
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"run: build rc==0 (stderr: {err!r})")
    yaml_path = task / "validation-testset.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    text = text.replace(
        'evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]',
        'evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}, {pattern: "OTHER", why: "test2"}]',
    )
    yaml_path.write_text(text, encoding="utf-8")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"run: rebuild after evidence edit rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    c02 = None
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for entry in entries:
                if entry["id"] == "C02":
                    c02 = entry
    expect(c02 is not None, "run: C02 present in status after def_hash edit")
    # The committed view keeps the promoted key (R3b): the testset edit shows as key_edits, the working view is stale.
    expect(c02["state"] == "fresh" and c02.get("key_edits") == ["def"],
           f"run: C02 committed fresh with key_edits ['def'] after evidence_required edit (got: {c02})")
    vs = _vs_module()
    wk = vs._load_testset(task)
    w02 = vs._entries_by_id(vs._verify_status(task, repo, wk, vs._snapshot(repo, vs._all_specs(wk))))["C02"]
    expect(w02["state"] == "stale" and "def" in w02["stale_reasons"],
           f"run: C02 working view stale 'def' (got: {w02['stale_reasons']})")

    # 6. timeout: the process tree is killed promptly -> INCONCLUSIVE timeout-no-stuck-evidence (the clock alone
    #    never fails a case), log notes TIMEOUT.
    t_task = repo / ".laiath" / "tasks" / "timeout-task"
    _testset_with_cases(t_task, _CASE_WITH_CMD_TMPL.format(cid="C04", cmd="echo started; sleep 60", evidence=""))
    t0 = time.monotonic()
    rc, out, err = _run(repo, "run", str(t_task), "C04", "--timeout", "2")
    elapsed = time.monotonic() - t0
    # the default-on local capture prints its CAPTURE line(s) before the summary line (plan C4): find the summary line
    c04_line = next((ln for ln in out.splitlines() if ln.startswith("C04 ")), "")
    expect(rc == 0 and c04_line.startswith("C04 INCONCLUSIVE exit=-1"),
           f"run: timeout -> INCONCLUSIVE exit=-1 (got: {out!r}, stderr={err!r})")
    c04_rec = _share_recs(t_task, "C04")[-1]
    expect(c04_rec["outcome"] == "INCONCLUSIVE" and str(c04_rec.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence")
           and "stuck" not in c04_rec,
           f"run: timeout record is INCONCLUSIVE timeout-no-stuck-evidence, no stuck block (got: {c04_rec})")
    expect(elapsed < 30, f"run: timeout returns promptly, not after the child finishes (elapsed={elapsed:.1f}s)")
    t_log = next((t_task / "runs").glob("C04-*.log")).read_text(encoding="utf-8")
    expect("started" in t_log and "TIMEOUT" in t_log, f"run: timeout log keeps output + TIMEOUT note (got: {t_log!r})")

    # 7. dirty working tree at the same HEAD (R12): the committed view is
    #    unaffected by the edit; the dirty rerun lands in pending + the verify
    #    file, never in validation-runs.jsonl / validation-status.json.
    d_task = repo / ".laiath" / "tasks" / "dirty-task"
    _testset_with_cases(d_task, _CASE_WITH_CMD_TMPL.format(cid="C05", cmd="echo ok", evidence=""))
    ts_path = d_task / "validation-testset.yaml"
    ts_path.write_text(
        ts_path.read_text(encoding="utf-8").replace(
            'deps: ["nope-this-path-does-not-exist/**"]', 'deps: ["src/**"]'
        ),
        encoding="utf-8",
    )
    (repo / "src").mkdir()
    (repo / "src" / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "dirty-task: baseline")
    rc, out, err = _run(repo, "run", str(d_task), "C05")
    expect(rc == 0 and "C05 PASS" in out, f"run: C05 first run PASS (got: {out!r}, stderr={err!r})")
    (repo / "src" / "a.txt").write_text("v2\n", encoding="utf-8")  # same HEAD, tree changed
    rc, out, err = _run(repo, "build", str(d_task))
    status = json.loads((d_task / "validation-status.json").read_text(encoding="utf-8"))
    c05 = _find_entry(status, "C05")
    expect(c05["state"] == "fresh", f"run: committed view stays fresh on a dirty edit (got: {c05})")
    rc, out, err = _run(repo, "run", str(d_task), "C05")
    expect("(uncommitted: pending)" in out, f"run: dirty rerun is routed to pending (got: {out!r})")
    expect((d_task / "validation-pending.jsonl").is_file(), "run: dirty rerun wrote validation-pending.jsonl")
    verify = json.loads((d_task / "validation-status.verify.json").read_text(encoding="utf-8"))
    c05 = _find_entry(verify, "C05")
    expect(c05["fresh_pass_count"] == 1,
           f"run: pass on the pre-edit tree does not count toward the post-edit pass (got: {c05['fresh_pass_count']})")
    expect(verify["summary"]["gate_ready"] is True, "run: a default-1 smoke case with 1 post-edit pass is gate_ready")

    # 8-11: item B — a full-tier `run` is refused while any smoke case lacks
    # a fresh PASS ("smoke-red"); no `--force` / fix-context override; a smoke case is never
    # itself gated.
    sg_task = repo / ".laiath" / "tasks" / "smokegate-task"
    sg_cases = (
        _CASE_WITH_CMD_TMPL.format(cid="S01", cmd="exit 1", evidence="")
        + _CASE_WITH_CMD_TMPL.format(cid="S02", cmd="echo ok; exit 0", evidence="")
        + _CASE_WITH_CMD_TMPL.format(cid="F01", cmd="echo ok; exit 0", evidence="").replace(
            "tier: smoke", "tier: full"
        )
    )
    _testset_with_cases(sg_task, sg_cases)

    # 8. F01 before any smoke run -> rc 4, both smoke cases not_run.
    clean_repo = _init_repo()  # the shared repo already carries tracked edits from earlier steps
    clean_task = clean_repo / ".laiath" / "tasks" / "smokegate-task"
    _testset_with_cases(clean_task, sg_cases)
    rc, out, err = _run(clean_repo, "run", str(clean_task), "F01")
    expect(rc == 4, f"smoke-gate: clean single F01 refused past smoke-red (rc={rc}, stderr={err!r})")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")  # tracked edit = fix context: still refused
    rc, out, err = _run(repo, "run", str(sg_task), "F01")
    expect(rc == 4 and "tier0-red:" in err and "tier0 must be green first" in err and "no override" in err, f"smoke-gate: single F01 refused in fix context (rc={rc}, stderr={err!r})")
    expect("S01:not_run" in err and "S02:not_run" in err, f"smoke-gate: stderr lists the not_run smoke ids (got: {err!r})")
    sg_runs_file = sg_task / "validation-runs.jsonl"
    sg_runs = lambda: (  # noqa: E731
        [json.loads(l) for l in sg_runs_file.read_text(encoding="utf-8").splitlines()]
        if sg_runs_file.is_file() else []
    )
    expect(not any(r["case"] == "F01" for r in sg_runs()), "smoke-gate: F01 not recorded")

    # 9. S01 FAIL, S02 PASS -> F01 still blocked, but the message only names S01.
    rc, out, err = _run(repo, "run", str(sg_task), "S01")
    expect(rc == 0, f"smoke-gate: S01 run rc==0 (stderr: {err!r})")
    rc, out, err = _run(repo, "run", str(sg_task), "S02")
    expect(rc == 0, f"smoke-gate: S02 run rc==0 (stderr: {err!r})")
    rc, out, err = _run(repo, "run", str(sg_task), "F01")
    expect(rc == 4, f"smoke-gate: F01 refused past S01 FAIL (rc={rc}, stderr={err!r})")
    expect("S01:FAIL" in err, f"smoke-gate: stderr lists S01:FAIL (got: {err!r})")
    expect("S02" not in err, f"smoke-gate: stderr does not mention S02 (got: {err!r})")

    # 10. --force does not override the block.
    rc, out, err = _run(repo, "run", str(sg_task), "F01", "--force")
    expect(rc == 4 and "tier0-red:" in err, f"smoke-gate: F01 --force still refused (rc={rc}, out={out!r}, stderr={err!r})")
    expect(not any(r["case"] == "F01" for r in sg_runs()), "smoke-gate: F01 --force not recorded")

    # 11. fixing S01 unblocks F01 for real; a smoke case is never itself gated.
    sg_yaml_path = sg_task / "validation-testset.yaml"
    sg_text = sg_yaml_path.read_text(encoding="utf-8").replace(
        'run: {cmd: "exit 1"}', 'run: {cmd: "exit 0"}'
    )
    sg_yaml_path.write_text(sg_text, encoding="utf-8")
    rc, out, err = _run(repo, "run", str(sg_task), "S01")
    expect(rc == 0 and "S01 PASS" in out, f"smoke-gate: S01 PASS after fix (got: {out!r}, stderr={err!r})")
    rc, out, err = _run(repo, "run", str(sg_task), "F01")
    expect(rc == 0, f"smoke-gate: F01 unblocked once smoke is green (rc={rc}, stderr={err!r})")

    # 12-15: item H — per-case `deps`/`deps_exclude` scope the staleness
    # diff + fingerprint to the case, not the whole task.
    cd_task = repo / ".laiath" / "tasks" / "casedeps-task"
    cd_h01 = _CASE_WITH_CMD_TMPL.format(cid="H01", cmd="echo ok; exit 0", evidence='    deps: ["h01/**"]')
    cd_h02 = _CASE_WITH_CMD_TMPL.format(cid="H02", cmd="echo ok; exit 0", evidence="")
    cd_task.mkdir(parents=True, exist_ok=True)
    (cd_task / "validation-testset.yaml").write_text(
        "schema: validation-testset/v1\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: [\"src/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases:\n" + cd_h01 + cd_h02,
        encoding="utf-8",
    )
    (repo / "h01").mkdir()
    (repo / "h01" / "b.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "case-deps: baseline")

    # 12. Both PASS at the baseline commit; a src/** change stales H02
    #     (task-level deps) but not H01 (own deps scoped to h01/**).
    rc, out, err = _run(repo, "run", str(cd_task), "H01")
    expect(rc == 0 and "H01 PASS" in out, f"case-deps: H01 first run PASS (got: {out!r}, stderr={err!r})")
    rc, out, err = _run(repo, "run", str(cd_task), "H02")
    expect(rc == 0 and "H02 PASS" in out, f"case-deps: H02 first run PASS (got: {out!r}, stderr={err!r})")

    (repo / "src" / "a.txt").write_text("v3\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "case-deps: src change")

    rc, out, err = _run(repo, "build", str(cd_task))
    expect(rc == 0, f"case-deps: build after src change rc==0 (stderr: {err!r})")
    status = json.loads((cd_task / "validation-status.json").read_text(encoding="utf-8"))
    h02 = _find_entry(status, "H02")
    h01 = _find_entry(status, "H01")
    expect(
        h02["state"] == "stale" and "code" in h02["stale_reasons"],
        f"case-deps: H02 stale on src change via task-level deps (got: {h02})",
    )
    expect(h01["state"] == "fresh", f"case-deps: H01 fresh; own deps scope the src change away (got: {h01})")

    # 13. An uncommitted edit inside H01's own scope does NOT flip the
    #     committed view (R12).
    (repo / "h01" / "b.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "build", str(cd_task))
    expect(rc == 0, f"case-deps: build after h01 dirty edit rc==0 (stderr: {err!r})")
    status = json.loads((cd_task / "validation-status.json").read_text(encoding="utf-8"))
    h01 = _find_entry(status, "H01")
    expect(h01["state"] == "fresh", f"case-deps: H01 stays fresh in the committed view on a dirty edit (got: {h01})")

    # 14. Rerunning H01 on the dirty tree lands in pending; the verify view
    #     starts a fresh (1-pass) streak on the new tree.
    rc, out, err = _run(repo, "run", str(cd_task), "H01")
    expect(rc == 0 and "H01 PASS" in out and "pending" in out,
           f"case-deps: H01 rerun on dirty tree PASS, pending (got: {out!r}, stderr={err!r})")
    verify = json.loads((cd_task / "validation-status.verify.json").read_text(encoding="utf-8"))
    h01 = _find_entry(verify, "H01")
    expect(h01["state"] == "fresh", f"case-deps: H01 fresh in verify view after rerun on dirty tree (got: {h01})")
    expect(
        h01["fresh_pass_count"] == 1,
        f"case-deps: H01 fresh_pass_count==1, new streak on the new tree (got: {h01})",
    )

    # 15. `cmd_append` of a manual record on the dirty tree is routed to
    #     pending too, continuing the streak (same tree).
    rc, out, err = _run(repo, "stamp", str(cd_task))
    expect(rc == 0, f"case-deps: stamp rc==0 (stderr: {err!r})")
    record = json.dumps({"case": "H01", "outcome": "PASS", "artifact": "x"})
    rc, out, err = _run(repo, "append", str(cd_task), record)
    expect(rc == 0 and "pending" in out, f"case-deps: manual append rc==0, pending (stderr: {err!r})")
    verify = json.loads((cd_task / "validation-status.verify.json").read_text(encoding="utf-8"))
    h01 = _find_entry(verify, "H01")
    expect(h01["state"] == "fresh", f"case-deps: H01 fresh after append override (got: {h01})")
    expect(
        h01["fresh_pass_count"] == 2,
        f"case-deps: H01 fresh_pass_count==2 across run+append (got: {h01})",
    )

    # 16. The append uses the tree captured at STAMP time: an in-scope edit
    #     between `stamp` and `append` must stale H01 in the verify view
    #     (the appended result was produced on the pre-edit tree).
    rc, out, err = _run(repo, "stamp", str(cd_task))
    expect(rc == 0, f"case-deps: re-stamp rc==0 (stderr: {err!r})")
    (repo / "h01" / "b.txt").write_text("edited-after-stamp\n", encoding="utf-8")
    rc, out, err = _run(repo, "append", str(cd_task), record)
    expect(rc == 0, f"case-deps: append after post-stamp edit rc==0 (stderr: {err!r})")
    verify = json.loads((cd_task / "validation-status.verify.json").read_text(encoding="utf-8"))
    h01 = _find_entry(verify, "H01")
    expect(
        h01["state"] == "stale" and "code" in h01["stale_reasons"],
        f"case-deps: H01 stale when its scope was edited after stamp (got: {h01})",
    )

    print("run: ALL PASS")


# =============================================================================
# `gpu` suite (S-591 enforcement L8)
# =============================================================================

_GPU_CASE_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    machine: gpu
    probe: skip
    probe_reason: "unit-test fixture, no box"
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
{evidence}
"""


def _write_script(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return f"bash {path.as_posix()}"


def test_gpu() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "gpu-task"
    scripts = repo / "scripts"
    scripts.mkdir()

    head = _git(repo, "rev-parse", "HEAD").stdout.strip()

    # Fake EXEC/PROBE/SYNC scripts (stand in for a real b70/ssh wrapper).
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(
        scripts / "probe_ok.sh",
        '#!/bin/bash\n'
        'echo run >> "$LAIATH_TEST_COUNTER"\n'
        'echo level_zero:gpu:0:fakeDevice\n',
    )
    probe_miss = _write_script(scripts / "probe_miss.sh", "#!/bin/bash\necho no-device-here\n")
    sync_wrong = _write_script(scripts / "sync_wrong.sh", "#!/bin/bash\necho 'SYNCED deadbeef'\n")
    sync_ok_exec = _write_script(
        scripts / "sync_exec.sh",
        '#!/bin/bash\n'
        'echo "SYNCED $LAIATH_TEST_SHA"\n'
        "echo 'EXEC echo synced_exec_ran; true'\n",
    )

    cases = (
        _GPU_CASE_TMPL.format(cid="G01", cmd="echo hi; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="G02", cmd="echo hi; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(
            cid="G03", cmd="echo 'test result: ok. 1 passed'; exit 0",
            evidence='    evidence_required: [{pattern: "test result: ok\\\\. [1-9]", why: "test"}]',
        )
        + _GPU_CASE_TMPL.format(cid="G04", cmd="echo 'SKIP: GPU test skipped'; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="G05", cmd="echo hi; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(
            cid="G06", cmd="echo original_should_not_run; exit 1",
            evidence='    evidence_required: [{pattern: "synced_exec_ran", why: "test"}]',
        )
        + _GPU_CASE_TMPL.format(
            cid="G07", cmd="cargo test --features sycl foo",
            evidence='    evidence_required: [{pattern: "some_marker", why: "test"}]',
        )
        + _GPU_CASE_TMPL.format(
            cid="G08", cmd="cargo test --features sycl foo; echo 'test_foo ... ok'; exit 0",
            evidence='    evidence_required: [{pattern: "test_foo \\\\.\\\\.\\\\. ok", why: "test"}]',
        )
        + _GPU_CASE_TMPL.format(
            cid="G09", cmd="cargo test --features sycl foo",
            evidence='    evidence_required: [{pattern: "some_marker", why: "test"}]',
        )
    )
    _testset_with_cases(task, cases)
    counter = task / "probe_counter.txt"
    counter.write_text("", encoding="utf-8")
    base_env = {"LAIATH_GPU_MACHINE": "testgpu"}

    # 1. no EXEC -> INCONCLUSIVE(no-gpu-exec), nothing runs.
    rc, out, err = _run(repo, "run", str(task), "G01", env_extra=base_env)
    expect(rc == 0, f"gpu: G01 rc==0 (stderr: {err!r})")
    expect("INCONCLUSIVE" in out and "inconclusive_reason=no-gpu-exec" in out, f"gpu: G01 no-gpu-exec (got: {out!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1].get("inconclusive_reason") == "no-gpu-exec", f"gpu: G01 reason (got: {runs[-1]})")

    # 2. EXEC set, probe misses -> INCONCLUSIVE(no-gpu).
    rc, out, err = _run(
        repo, "run", str(task), "G02",
        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_miss},
    )
    expect(rc == 0, f"gpu: G02 rc==0 (stderr: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1].get("inconclusive_reason") == "no-gpu", f"gpu: G02 reason (got: {runs[-1]})")

    # 3. EXEC set, probe hits -> PASS with machine/device/remote_commit==HEAD; probe cached.
    rc, out, err = _run(
        repo, "run", str(task), "G03",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0 and "G03 PASS" in out, f"gpu: G03 PASS (got: {out!r}, stderr={err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    last = runs[-1]
    expect(last["machine"] == "testgpu", f"gpu: G03 records machine (got: {last})")
    expect(last["device"] == "level_zero:gpu:0:fakeDevice", f"gpu: G03 records device (got: {last})")
    expect(last["remote_commit"] == head, f"gpu: G03 remote_commit == HEAD (got: {last})")
    expect(counter.read_text(encoding="utf-8").count("run") == 1, "gpu: G03 probe ran once")

    # 3b. a second gpu case at the same commit reuses the cached probe.
    rc, out, err = _run(
        repo, "run", str(task), "G04",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0, f"gpu: G04 rc==0 (stderr: {err!r})")
    expect(counter.read_text(encoding="utf-8").count("run") == 1, "gpu: probe cached once per commit")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1].get("inconclusive_reason") == "gpu-skipped", f"gpu: G04 gpu-skipped (got: {runs[-1]})")

    # 4. SYNC prints a wrong sha -> INCONCLUSIVE(remote-stale).
    rc, out, err = _run(
        repo, "run", str(task), "G05",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_GPU_SYNC": sync_wrong, "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0, f"gpu: G05 rc==0 (stderr: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1].get("inconclusive_reason") == "remote-stale", f"gpu: G05 remote-stale (got: {runs[-1]})")
    expect(runs[-1].get("remote_commit") == "deadbeef", f"gpu: G05 records the remote's sha, not HEAD (got: {runs[-1]})")

    # 5. SYNC's EXEC line replaces run.cmd -> PASS is driven by the SYNC-provided command.
    rc, out, err = _run(
        repo, "run", str(task), "G06",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_GPU_SYNC": sync_ok_exec, "LAIATH_TEST_SHA": head,
            "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0 and "G06 PASS" in out, f"gpu: G06 SYNC EXEC line drives the run (got: {out!r}, stderr={err!r})")

    # 6. a machine:gpu cargo-test case with no positive evidence_required never executes.
    rc, out, err = _run(repo, "run", str(task), "G07", env_extra=base_env)
    expect(rc == 0, f"gpu: G07 rc==0 (stderr: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1].get("inconclusive_reason") == "no-positive-evidence", f"gpu: G07 reason (got: {runs[-1]})")
    expect(not list((task / "runs").glob("G07-*.log")), "gpu: G07 never executed (no log file)")

    # 7. manual append: PASS for a gpu case without 'device' -> downgraded.
    record = json.dumps({"case": "G01", "outcome": "PASS", "artifact": "x"})
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"gpu: manual append rc==0 (stderr: {err!r})")
    expect("gpu-unverified" in err, f"gpu: manual append gpu-unverified note (got: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(
        runs[-1]["outcome"] == "INCONCLUSIVE" and runs[-1].get("inconclusive_reason") == "gpu-unverified",
        f"gpu: manual append downgraded (got: {runs[-1]})",
    )

    # 8. a "<name> \.\.\. ok" style evidence_required pattern (cargo per-test line,
    # not the "test result: ok" summary line) is recognized as positive evidence:
    # the case executes for real instead of being blocked by no-positive-evidence.
    rc, out, err = _run(
        repo, "run", str(task), "G08",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0 and "G08 PASS" in out, f"gpu: G08 dotted-ellipsis evidence PASS (got: {out!r}, stderr={err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(runs[-1]["outcome"] == "PASS", f"gpu: G08 outcome PASS (got: {runs[-1]})")

    # 9. cmd_append also applies the D3 no-positive-evidence check (not just `run`):
    # a manually-appended PASS record for a machine:gpu cargo-test case whose
    # evidence_required pattern isn't a positive assertion is downgraded even
    # though the record claims a device (ruling out the separate gpu-unverified path).
    record = json.dumps({"case": "G09", "outcome": "PASS", "artifact": "x", "device": "level_zero:gpu:0:fakeDevice"})
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"gpu: append G09 rc==0 (stderr: {err!r})")
    expect("no-positive-evidence" in err, f"gpu: append G09 no-positive-evidence note (got: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expect(
        runs[-1]["outcome"] == "INCONCLUSIVE" and runs[-1].get("inconclusive_reason") == "no-positive-evidence",
        f"gpu: append G09 downgraded (got: {runs[-1]})",
    )

    # G-JOIN (WP-BOXSYNC-EXEC): a `run --tier` sweep (cmd_run_many) of a gpu case with a 3-line run.cmd runs the
    # whole cmd behind the sync's `cd`, every gpu exec sees LAIATH_GPU_NO_SHIP=1, a local case sees it unset.
    jtask = repo / ".laiath" / "tasks" / "gpu-join-task"
    exec_log = jtask / "exec_ns.log"
    local_ns = jtask / "local_ns.txt"
    jtask.mkdir(parents=True, exist_ok=True)
    fwd_ns = _write_script(
        scripts / "forward_ns.sh",
        '#!/bin/bash\n'
        f'echo "NS=${{LAIATH_GPU_NO_SHIP-unset}}" >> "{exec_log.as_posix()}"\n'
        'eval "$1"\n',
    )
    sync_join = _write_script(
        scripts / "sync_join.sh",
        '#!/bin/bash\n'
        'echo "SYNCED $LAIATH_TEST_SHA"\n'
        'echo "EXEC cd \'$PWD\' && $(printf \'%s\\n\' "$LAIATH_CASE_CMD" | head -n 1)"\n',
    )
    local_case = _GPU_CASE_TMPL.format(
        cid="GL1", cmd=f"printf 'NS=[%s]' ${{LAIATH_GPU_NO_SHIP-unset}} > {local_ns.as_posix()}", evidence="",
    ).replace('    machine: gpu\n    probe: skip\n    probe_reason: "unit-test fixture, no box"\n',
              "    machine: local\n")
    _testset_with_cases(
        jtask,
        _GPU_CASE_TMPL.format(
            cid="GJ1", cmd="echo JOIN-1\\necho JOIN-2\\necho LAST-LINE-RAN",
            evidence='    evidence_required: [{pattern: "LAST-LINE-RAN", why: "test"}]',
        ) + local_case,
    )
    rc, out, err = _run(
        repo, "run", str(jtask), "--tier", "smoke",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": fwd_ns, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_GPU_SYNC": sync_join, "LAIATH_TEST_SHA": head, "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0 and "GJ1 PASS" in out and "GL1 PASS" in out,
           f"gpu: G-JOIN sweep PASS for both cases (rc={rc}, out={out!r}, stderr={err!r})")
    ns_lines = exec_log.read_text(encoding="utf-8").split() if exec_log.exists() else []
    expect(ns_lines and all(x == "NS=1" for x in ns_lines),
           f"gpu: G-JOIN every gpu exec saw LAIATH_GPU_NO_SHIP=1 (got: {ns_lines})")
    expect(local_ns.exists() and local_ns.read_text(encoding="utf-8") == "NS=[unset]",
           f"gpu: G-JOIN local case saw the switch unset (got: {local_ns.read_text(encoding='utf-8') if local_ns.exists() else None!r})")

    # 10-11: E'(2) + J1-L — SYNC gets the task dir via LAIATH_TASK_DIR, and
    # `remote-stale` saves the sync output as the run's artifact log.
    extra_gpu_cases = (
        _GPU_CASE_TMPL.format(cid="G10", cmd="echo hi; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="G11", cmd="echo hi; exit 0", evidence="")
    )
    with (task / "validation-testset.yaml").open("a", encoding="utf-8") as f:
        f.write(extra_gpu_cases)

    # 10. LAIATH_TASK_DIR is forwarded to SYNC as the case's task dir,
    #     repo-relative and posix-style.
    side_file = task / "task_dir_side.txt"
    sync_task_dir = _write_script(
        scripts / "sync_task_dir.sh",
        '#!/bin/bash\n'
        f'echo "$LAIATH_TASK_DIR" > "{side_file.as_posix()}"\n'
        'echo "SYNCED $LAIATH_TEST_SHA"\n',
    )
    rc, out, err = _run(
        repo, "run", str(task), "G10",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_GPU_SYNC": sync_task_dir, "LAIATH_TEST_SHA": head,
            "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0 and "G10 PASS" in out, f"task-dir-env: G10 PASS (got: {out!r}, stderr={err!r})")
    expected_rel = task.resolve().relative_to(repo.resolve()).as_posix()
    actual_rel = side_file.read_text(encoding="utf-8").strip()
    expect(
        actual_rel == expected_rel,
        f"task-dir-env: LAIATH_TASK_DIR is the task dir, repo-relative posix (got: {actual_rel!r}, expected: {expected_rel!r})",
    )

    # 11. remote-stale: the sync output is saved as the run's artifact log,
    #     with its tail also printed to stderr.
    sync_fail = _write_script(
        scripts / "sync_fail.sh",
        '#!/bin/bash\n'
        'echo "error: Your local changes to the following files would be overwritten by checkout" >&2\n'
        'exit 1\n',
    )
    rc, out, err = _run(
        repo, "run", str(task), "G11",
        env_extra={
            **base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok,
            "LAIATH_GPU_SYNC": sync_fail, "LAIATH_TEST_COUNTER": str(counter),
        },
    )
    expect(rc == 0, f"sync-log: G11 rc==0 (stderr: {err!r})")
    runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
    last = runs[-1]
    expect(last.get("inconclusive_reason") == "remote-stale", f"sync-log: G11 remote-stale (got: {last})")
    artifact = last.get("artifact", "")
    expect(artifact.endswith("-sync.log"), f"sync-log: G11 artifact is the sync log (got: {artifact!r})")
    sync_log_text = Path(artifact).read_text(encoding="utf-8")
    expect(
        "would be overwritten by checkout" in sync_log_text,
        f"sync-log: sync log file contains the error text (got: {sync_log_text!r})",
    )
    expect(
        "would be overwritten by checkout" in err,
        f"sync-log: run stderr contains the error tail too (got: {err!r})",
    )

    print("gpu: ALL PASS")


# =============================================================================
# `machine` suite (S-591 enforcement L7)
# =============================================================================

_MACHINE_CASES_YAML = """\
  - id: M01
    title: t
    provenance: {pool: new, pid: "suite/linux-perf/M01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    pass: "exit 0"
  - id: M02
    title: t
    provenance: {pool: new, pid: "ci/gpu-smoke/M02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    machine: local
    pass: "exit 0"
  - id: M03
    title: t
    provenance: {pool: new, pid: "ci/t1-unit/M03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "cargo test -p laiath-kernels --features sycl foo"}
    pass: "exit 0"
  - id: M04
    title: t
    provenance: {pool: new, pid: "ci/t1-unit/M04", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "cargo test -p laiath-core foo"}
    pass: "exit 0"
  - id: M05
    title: t
    provenance: {pool: new, pid: "ci/t1-unit/M05", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    machine: local
    run: {cmd: "cargo test -p laiath-kernels --features sycl foo"}
    pass: "exit 0"
  - id: M06
    title: t
    provenance: {pool: new, pid: "harness/unit/M06", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
  - id: M07
    title: t
    provenance: {pool: new, pid: "some/random/M07", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    pass: "exit 0"
  - id: M08
    title: t
    provenance: {pool: new, pid: "harness/unit/M08", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    machine: local
    run: {cmd: "echo ok; exit 0"}
    pass: "exit 0"
  - id: M09
    title: t
    provenance: {pool: new, pid: "harness/unit/M09", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    machine: GPU
    pass: "exit 0"
"""


def _find_entry(status: dict, cid: str) -> dict | None:
    for slugs in status["taxonomy"].values():
        for entries in slugs.values():
            for e in entries:
                if e["id"] == cid:
                    return e
    return None


def test_machine() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "machine-task"
    _testset_with_cases(task, _MACHINE_CASES_YAML)

    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"machine: build rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))

    m01 = _find_entry(status, "M01")
    expect(m01["machine_required"] == "gpu", f"machine: GPU-bench bucket defaults to gpu (got: {m01})")

    m03 = _find_entry(status, "M03")
    expect(m03["machine_required"] == "gpu", f"machine: ult/kernel + sycl sig defaults to gpu (got: {m03})")

    m04 = _find_entry(status, "M04")
    expect(m04["machine_required"] == "local", f"machine: ult/kernel w/o sig defaults to local (got: {m04})")

    m06 = _find_entry(status, "M06")
    expect(m06["machine_required"] == "local", f"machine: harness bucket defaults to local (got: {m06})")

    m07 = _find_entry(status, "M07")
    expect(m07["machine_required"] == "any", f"machine: unclassified bucket defaults to any (got: {m07})")

    errors = status["machine_errors"]
    expect(
        any(e.startswith("M02:") for e in errors),
        f"machine: E2E case marked local -> machine_error (got: {errors})",
    )
    expect(
        any(e.startswith("M05:") for e in errors),
        f"machine: explicit local on sycl cmd -> machine_error (got: {errors})",
    )
    expect(
        any(e.startswith("M09:") for e in errors),
        f"machine: invalid machine value (typo) -> machine_error (got: {errors})",
    )
    expect(status["summary"]["gate_ready"] is False, "machine: machine_errors force gate_ready=false")

    # def_hash stale on machine change.
    rc, out, err = _run(repo, "run", str(task), "M08")
    expect(rc == 0 and "M08 PASS" in out, f"machine: M08 run PASS (got: {out!r}, stderr={err!r})")
    yaml_path = task / "validation-testset.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    text = text.replace(
        '    machine: local\n    run: {cmd: "echo ok; exit 0"}',
        '    machine: any\n    run: {cmd: "echo ok; exit 0"}',
    )
    yaml_path.write_text(text, encoding="utf-8")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"machine: rebuild after machine edit rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    m08 = _find_entry(status, "M08")
    expect(m08["state"] == "fresh" and m08.get("key_edits") == ["def"],
           f"machine: M08 committed fresh with key_edits ['def'] after machine field edit (got: {m08})")
    vs = _vs_module()
    wk = vs._load_testset(task)
    w08 = vs._entries_by_id(vs._verify_status(task, repo, wk, vs._snapshot(repo, vs._all_specs(wk))))["M08"]
    expect(w08["state"] == "stale" and "def" in w08["stale_reasons"],
           f"machine: M08 working view stale 'def' (got: {w08['stale_reasons']})")

    # A run whose remote_commit differs from its commit is stale ("remote").
    record = json.dumps({"case": "M06", "outcome": "PASS", "artifact": "x", "remote_commit": "deadbeef"})
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"machine: append M06 rc==0 (stderr: {err!r})")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"machine: rebuild after M06 append rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    m06 = _find_entry(status, "M06")
    expect(
        m06["state"] == "stale" and "remote" in m06["stale_reasons"],
        f"machine: remote_commit != commit -> stale 'remote' (got: {m06})",
    )

    print("machine: ALL PASS")


# =============================================================================
# `passthrough` suite (S-591 round 3, §3.2)
# =============================================================================

_PASSTHROUGH_CASES_YAML = """\
  - id: P01
    title: t
    provenance: {pool: new, pid: "harness/unit/P01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    acs: [AC1, AC2]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: P02
    title: t
    provenance: {pool: new, pid: "harness/unit/P02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
    evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]
  - id: P03
    title: t
    provenance: {pool: new, pid: "harness/unit/P03", anchors: []}
    tier: full
    pass: "exit 0"
  - id: P04
    title: t
    provenance: {pool: new, anchors: []}
    tier: full
    pass: "exit 0"
"""


def test_passthrough() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "passthrough-task"
    _testset_with_cases(task, _PASSTHROUGH_CASES_YAML)

    # 1. passthrough fields appear (pid/run/pass/evidence_required/prompt_source/new/est_min/acs).
    rc, out, err = _run(repo, "run", str(task), "P01")
    expect(rc == 0 and "P01 PASS" in out, f"passthrough: P01 PASS (got: {out!r}, stderr={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    p01 = _find_entry(status, "P01")
    expect(p01["pid"] == "harness/unit/P01", f"passthrough: pid present (got: {p01})")
    expect(p01["run"] == {"cmd": "echo hello; exit 0"}, f"passthrough: run present (got: {p01})")
    expect(p01["pass"] == "exit 0", f"passthrough: pass present (got: {p01})")
    expect(p01["prompt_source"] == "new — test fixture", f"passthrough: prompt_source present (got: {p01})")
    expect(p01["new"] is True, f"passthrough: new present (got: {p01})")
    expect(p01["est_min"] == 1, f"passthrough: est_min present (got: {p01})")
    expect(p01["acs"] == ["AC1", "AC2"], f"passthrough: acs present (got: {p01})")

    # 2. INCONCLUSIVE run (evidence_required downgrade) gets inconclusive_reason... wait,
    # the evidence_required downgrade path doesn't set inconclusive_reason (only gpu paths
    # do). Use a manual append with an explicit inconclusive_reason via evidence_required
    # downgrade is not tagged; instead exercise the tagged path directly.
    record = json.dumps({
        "case": "P02", "outcome": "INCONCLUSIVE", "artifact": "x",
        "inconclusive_reason": "no-gpu",
    })
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"passthrough: append P02 rc==0 (stderr: {err!r})")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"passthrough: build rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    p02 = _find_entry(status, "P02")
    expect(p02.get("inconclusive_reason") == "no-gpu", f"passthrough: inconclusive_reason present (got: {p02})")

    # 3. editing only acs/pass/prompt_source leaves the case fresh (def_hash unchanged).
    yaml_path = task / "validation-testset.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    text = text.replace(
        '    acs: [AC1, AC2]\n    run: {cmd: "echo hello; exit 0"}\n    pass: "exit 0"',
        '    acs: [AC3]\n    run: {cmd: "echo hello; exit 0"}\n    pass: "exit 0 (edited)"\n'
        '    prompt_source: "new — edited"',
    )
    yaml_path.write_text(text, encoding="utf-8")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"passthrough: rebuild after acs/pass/prompt_source edit rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    p01 = _find_entry(status, "P01")
    expect(p01["state"] == "fresh", f"passthrough: P01 stays fresh after acs/pass/prompt_source edit (got: {p01})")
    expect(p01["acs"] == ["AC3"], f"passthrough: acs reflects the edit (got: {p01})")

    # 4. a yaml without the new fields produces entries without them.
    p03 = _find_entry(status, "P03")
    expect("acs" not in p03, f"passthrough: P03 (no acs in yaml) has no acs key (got: {p03})")
    expect("run" not in p03, f"passthrough: P03 (no run in yaml) has no run key (got: {p03})")

    # 5. a case with no provenance.pid in yaml produces an entry without a pid key.
    p04 = _find_entry(status, "P04")
    expect("pid" not in p04, f"passthrough: P04 (no provenance.pid in yaml) has no pid key (got: {p04})")

    print("passthrough: ALL PASS")


# =============================================================================
# `perf` suite (D4, S-591 round 3, §3.2)
# =============================================================================

_PERF_CASE_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
{evidence}
"""


def test_perf() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "perf-task"

    cases = (
        _PERF_CASE_TMPL.format(
            cid="F01",
            cmd="echo 'PERF_RATIO decode_tps=24.6 base=24.5 ratio=1.0041'; exit 0",
            evidence="",
        )
        + _PERF_CASE_TMPL.format(
            cid="F02",
            cmd="echo 'PERF_RATIO decode_tps=24.6 base=24.5 ratio=1.0041'; "
                "echo 'PERF_RATIO prefill_tps=100.0 base=99.0 ratio=1.0101'; exit 0",
            evidence="",
        )
        + _PERF_CASE_TMPL.format(
            cid="F03",
            cmd="echo 'PERF_RATIO decode_tps=24.6 base=24.5 ratio=1.0041'; exit 1",
            evidence="",
        )
        + _PERF_CASE_TMPL.format(cid="F04", cmd="echo no ratio here; exit 0", evidence="")
        + _PERF_CASE_TMPL.format(
            cid="F05",
            cmd="echo 'PERF_RATIO decode_tps=24.6 base=24.5 ratio=nan'; exit 0",
            evidence="",
        )
        + _PERF_CASE_TMPL.format(
            cid="F06",
            cmd="echo 'PERF_RATIO decode_tps=24.60298523290649 base=24.574969546104548 ratio=0.9981'; exit 0",
            evidence='    evidence_required: [{pattern: "PERF_RATIO decode_tps=[0-9.]+ '
                      'base=[0-9.]+ ratio=(0\\\\.9[7-9]|[1-9])", why: "test"}]',
        )
    )
    _testset_with_cases(task, cases)

    def _last_run(cid: str) -> dict:
        runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
        return [r for r in runs if r["case"] == cid][-1]

    # 1. one PERF_RATIO line -> one dict, floats, in record + entry.
    rc, out, err = _run(repo, "run", str(task), "F01")
    expect(rc == 0 and "F01 PASS" in out, f"perf: F01 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("F01")
    expect(
        rec.get("perf") == [{"metric": "decode_tps", "value": 24.6, "base": 24.5, "ratio": 1.0041,
                             "trust": {"heatsoak": False, "invalid": False, "low_n": False, "requests": None,
                                       "wall_state": "unknown"},
                             "wall": {"state": "unknown", "reason": "no-summary-line"}}],
        f"perf: F01 record perf (got: {rec.get('perf')})",
    )
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    f01 = _find_entry(status, "F01")
    expect(f01.get("perf") == rec["perf"], f"perf: F01 entry perf matches record (got: {f01.get('perf')})")

    # 2. two metric lines -> both, in order.
    rc, out, err = _run(repo, "run", str(task), "F02")
    expect(rc == 0 and "F02 PASS" in out, f"perf: F02 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("F02")
    expect(
        [p["metric"] for p in rec.get("perf") or []] == ["decode_tps", "prefill_tps"],
        f"perf: F02 two metrics in order (got: {rec.get('perf')})",
    )

    # 3. PERF_RATIO line then exit 1 -> FAIL, perf still recorded.
    rc, out, err = _run(repo, "run", str(task), "F03")
    expect(rc == 0 and any(l.startswith("F03 FAIL") for l in out.splitlines()), f"perf: F03 FAIL (got: {out!r}, stderr={err!r})")
    rec = _last_run("F03")
    expect(rec["outcome"] == "FAIL", f"perf: F03 record outcome FAIL (got: {rec})")
    expect(
        rec.get("perf") == [{"metric": "decode_tps", "value": 24.6, "base": 24.5, "ratio": 1.0041,
                             "trust": {"heatsoak": False, "invalid": False, "low_n": False, "requests": None,
                                       "wall_state": "unknown"},
                             "wall": {"state": "unknown", "reason": "no-summary-line"}}],
        f"perf: F03 perf recorded despite FAIL (got: {rec.get('perf')})",
    )

    # 4. no PERF_RATIO line -> perf == [] in record and entry.
    rc, out, err = _run(repo, "run", str(task), "F04")
    expect(rc == 0 and "F04 PASS" in out, f"perf: F04 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("F04")
    expect(rec.get("perf") == [], f"perf: F04 perf == [] (got: {rec.get('perf')})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    f04 = _find_entry(status, "F04")
    expect(f04.get("perf") == [], f"perf: F04 entry perf == [] (got: {f04.get('perf')})")

    # 5. ratio=nan is not captured.
    rc, out, err = _run(repo, "run", str(task), "F05")
    expect(rc == 0 and "F05 PASS" in out, f"perf: F05 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("F05")
    expect(rec.get("perf") == [], f"perf: F05 nan line dropped (got: {rec.get('perf')})")

    # 6. append passthrough: no perf key -> entry without it; supplied perf -> passed through.
    record = json.dumps({"case": "F01", "outcome": "PASS", "artifact": "x", "evidence": {}})
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"perf: append F01 (no perf) rc==0 (stderr: {err!r})")
    rec = _last_run("F01")
    expect("perf" not in rec, f"perf: append without perf key -> record has no perf key (got: {rec})")

    record = json.dumps({
        "case": "F01", "outcome": "PASS", "artifact": "x", "evidence": {},
        "perf": [{"metric": "decode_tps", "value": 1.0, "base": 2.0, "ratio": 0.5}],
    })
    rc, out, err = _run(repo, "append", str(task), record)
    expect(rc == 0, f"perf: append F01 (with perf) rc==0 (stderr: {err!r})")
    rec = _last_run("F01")
    expect(
        rec.get("perf") == [{"metric": "decode_tps", "value": 1.0, "base": 2.0, "ratio": 0.5}],
        f"perf: append passes supplied perf through (got: {rec.get('perf')})",
    )

    # 7. evidence map behaviour unchanged: #38's truncating pattern still truncates,
    # while perf[0].ratio holds the full value.
    rc, out, err = _run(repo, "run", str(task), "F06")
    expect(rc == 0 and "F06 PASS" in out, f"perf: F06 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("F06")
    expect(rec["outcome"] == "PASS", f"perf: F06 outcome PASS (got: {rec})")
    evidence_vals = list((rec.get("evidence") or {}).values())
    expect(
        any(v.endswith("ratio=0.99") for v in evidence_vals),
        f"perf: F06 evidence map truncated as before (got: {evidence_vals})",
    )
    expect(rec["perf"][0]["ratio"] == 0.9981, f"perf: F06 perf ratio is the full value (got: {rec['perf']})")

    print("perf: ALL PASS")


# =============================================================================
# `newpid` suite (F0: `new/` pid prefix classifies by its stage slug)
# =============================================================================

_NEWPID_CASES_YAML = """\
  - id: N01
    title: t
    provenance: {pool: new, pid: "new/ci/t1-unit/rust/laiath-cache::x", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
  - id: N02
    title: t
    provenance: {pool: new, pid: "new/suite/t3-e2e/scenarios/s7.py@P", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
  - id: N03
    title: t
    provenance: {pool: new, pid: "new/bfcl/simple/x", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
  - id: N04
    title: t
    provenance: {pool: new, pid: "new/bogus/x", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    pass: "exit 0"
"""

_CASE_1490_PID_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "{pid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture (pid copied verbatim from the 09-27-issue-1490 validation-testset.yaml)"
    tier: smoke
    est_min: 1
    pass: "exit 0"
"""


def _find_bucket_slug(status: dict, cid: str) -> tuple[str, str] | None:
    for bucket, slugs in status["taxonomy"].items():
        for slug, entries in slugs.items():
            if any(e["id"] == cid for e in entries):
                return bucket, slug
    return None


def test_newpid() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "newpid-task"
    _testset_with_cases(task, _NEWPID_CASES_YAML)

    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"newpid: build rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))

    n01 = _find_bucket_slug(status, "N01")
    expect(
        n01 == ("ult/kernel", "ci/t1-unit"),
        f"newpid: new/ci/t1-unit/... strips prefix -> ult/kernel, slug ci/t1-unit (got: {n01})",
    )

    n02 = _find_bucket_slug(status, "N02")
    expect(
        n02 is not None and n02[0] == "GPU E2E (with API)",
        f"newpid: new/suite/t3-e2e/... -> GPU E2E (with API) (got: {n02})",
    )

    n03 = _find_bucket_slug(status, "N03")
    expect(
        n03 is not None and n03[0] == "GPU E2E (with API)",
        f"newpid: new/bfcl/... -> GPU E2E (with API) (got: {n03})",
    )

    expect(
        "N04" in status["unclassified_case_ids"],
        f"newpid: new/bogus/x stays unclassified (got: {status['unclassified_case_ids']})",
    )

    # A build over 3 new/ pids copied verbatim from the 1490 testset (L02,
    # G01, G04) must give unclassified_case_ids == []. G10 there is not used:
    # its own pid (pool: catalog, "e2e/test_offload_restart.py::...") never
    # had a stage-slug prefix and stays unclassified regardless of F0 -- a
    # pre-existing catalog data gap outside F0's new/-prefix scope.
    cases_1490 = (
        _CASE_1490_PID_TMPL.format(
            cid="P_L02",
            pid="new/ci/t1-unit/rust/laiath-cache::host_tier_pin_pressure_replay_test",
        )
        + _CASE_1490_PID_TMPL.format(
            cid="P_G01",
            pid="new/ci/t1-unit/rust/laiath-engine-base::kv_backing_device_resident_on_discrete@B70",
        )
        + _CASE_1490_PID_TMPL.format(
            cid="P_G04",
            pid="new/suite/t3-e2e/scenarios/s3_s4_host_tier_live.py@QWEN38-27B-HOSTTIER",
        )
    )
    task2 = repo / ".laiath" / "tasks" / "newpid-1490-task"
    _testset_with_cases(task2, cases_1490)
    rc, out, err = _run(repo, "build", str(task2))
    expect(rc == 0, f"newpid: 1490-pid build rc==0 (stderr: {err!r})")
    status2 = json.loads((task2 / "validation-status.json").read_text(encoding="utf-8"))
    expect(
        status2["unclassified_case_ids"] == [],
        f"newpid: 1490 new/ pids all classify (got: {status2['unclassified_case_ids']})",
    )

    print("newpid: ALL PASS")


# =============================================================================
# `lintcli` suite -- validation_status.py's lint/build/run integration with
# validation_lint.py (plan.md `09-28-validation-ladder-debug-roi` WP1)
# =============================================================================

def _lintcli_testset(task_dir: Path, schema: str, task_type: str, extra_top: str, cases_yaml: str) -> None:
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "validation-testset.yaml").write_text(
        f"schema: {schema}\n"
        "task: t\n"
        f"task_type: [{task_type}]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: [\"nope-this-path-does-not-exist/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        + extra_top +
        "cases:\n" + cases_yaml,
        encoding="utf-8",
    )


_LINTCLI_S2_CASE = """\
  - id: X01
    title: t
    provenance: {pool: new, pid: "harness/unit/X01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    server:
      profile: none
      argv: []
      env: {}
      formula: {page_size: 64, max_ctx: 37888, pool_blocks: 256}
    run: {cmd: "echo ok; exit 0"}
    pass: "exit 0"
"""


def test_lintcli() -> None:
    repo = _init_repo()

    # 1. `lint` exit 0 on a clean testset (zero cases -> zero errors).
    clean_task = repo / ".laiath" / "tasks" / "lintcli-clean-task"
    _write_testset(clean_task)
    rc, out, err = _run(repo, "lint", str(clean_task))
    expect(rc == 0, f"lintcli: lint exit 0 on clean testset (rc={rc}, stdout={out!r}, stderr={err!r})")

    # 2. `lint` exit 1 on a testset with an S2 error (server capacity < max_ctx).
    s2_task = repo / ".laiath" / "tasks" / "lintcli-s2-task"
    _lintcli_testset(s2_task, "validation-testset/v1", "MAINT", "", _LINTCLI_S2_CASE)
    rc, out, err = _run(repo, "lint", str(s2_task))
    expect(rc == 1, f"lintcli: lint exit 1 on S2 violation (rc={rc}, stdout={out!r})")
    expect("[TESTSET LINT] error S2 X01:" in out, f"lintcli: S2 error line printed (got: {out!r})")

    # 3. `build` on a v2 testset with a B4 (smoke per-case limit) violation -> gate_ready
    #    false and a non-empty lint_errors list.
    b1_task = repo / ".laiath" / "tasks" / "lintcli-b1-task"
    _lintcli_testset(
        b1_task, "validation-testset/v2", "FE",
        "",
        _CASE_WITH_CMD_TMPL.format(cid="B01", cmd="echo ok; exit 0", evidence="").replace(
            "est_min: 1", "est_min: 20"
        ),
    )
    rc, out, err = _run(repo, "build", str(b1_task))
    expect(rc == 0, f"lintcli: build rc==0 even with lint errors (stderr: {err!r})")
    status = json.loads((b1_task / "validation-status.json").read_text(encoding="utf-8"))
    expect(
        status["summary"]["gate_ready"] is False,
        f"lintcli: B4 violation -> gate_ready false (got: {status['summary']})",
    )
    expect(
        any(e["rule"] == "B4" for e in status["lint_errors"]),
        f"lintcli: B4 present in status.lint_errors (got: {status['lint_errors']})",
    )

    # 4. `run` refuses a case with an S2-severity lint error: exit 6, no
    #    runs.jsonl line appended; `--force` overrides and executes it.
    rc, out, err = _run(repo, "run", str(s2_task), "X01")
    expect(rc == 6, f"lintcli: run refuses S2-error case (rc={rc}, stderr={err!r})")
    expect("config-lint" in err, f"lintcli: stderr mentions config-lint (got: {err!r})")
    runs_file = s2_task / "validation-runs.jsonl"
    runs = (
        [json.loads(l) for l in runs_file.read_text(encoding="utf-8").splitlines()]
        if runs_file.is_file() else []
    )
    expect(not any(r["case"] == "X01" for r in runs), "lintcli: X01 not appended to runs.jsonl on config-lint refusal")
    expect(not list((s2_task / "runs").glob("X01-*.log")), "lintcli: X01 never executed (no log file)")

    rc, out, err = _run(repo, "run", str(s2_task), "X01", "--force")
    expect(
        rc == 0 and "X01 PASS" in out,
        f"lintcli: --force overrides config-lint refusal (got: {out!r}, stderr={err!r})",
    )

    # 5. A malformed-type testset (G4: non-numeric est_min) must never crash
    #    `lint_testset` -- `build` and `summary` still exit 0 with the G4
    #    finding surfaced in `lint_errors` (done-audit fix, prd.md item 1).
    g4_task = repo / ".laiath" / "tasks" / "lintcli-g4-task"
    g4_task.mkdir(parents=True, exist_ok=True)
    (g4_task / "validation-testset.yaml").write_text(
        "schema: validation-testset/v2\n"
        "task: t\n"
        "task_type: [MAINT]\n"
        "target: {model: n/a, gguf: n/a, profiles: []}\n"
        "deps: [\"nope-this-path-does-not-exist/**\"]\n"
        "deps_exclude: []\n"
        "coverage: []\n"
        "mandatory: {}\n"
        "cases:\n"
        "  - id: G01\n"
        "    title: t\n"
        "    provenance: {pool: new, pid: \"harness/unit/G01\", anchors: []}\n"
        "    new: true\n"
        "    prompt_source: \"new — test fixture\"\n"
        "    tier: smoke\n"
        "    est_min: \"one\"\n"
        "    run: {cmd: \"echo ok; exit 0\"}\n"
        "    pass: \"exit 0\"\n",
        encoding="utf-8",
    )
    rc, out, err = _run(repo, "build", str(g4_task))
    expect(rc == 0, f"lintcli: build exit 0 on malformed-type (G4) testset (rc={rc}, stderr={err!r})")
    status = json.loads((g4_task / "validation-status.json").read_text(encoding="utf-8"))
    expect(
        any(e["rule"] == "G4" for e in status["lint_errors"]),
        f"lintcli: G4 present in status.lint_errors (got: {status['lint_errors']})",
    )
    rc, out, err = _run(repo, "summary", str(g4_task))
    expect(
        rc == 0 and "VALIDATION_SUMMARY" in out,
        f"lintcli: summary exit 0 on malformed-type (G4) testset (rc={rc}, stdout={out!r}, stderr={err!r})",
    )

    # 6. `run` also refuses a case with its own G4 finding (malformed
    #    server/formula must not launch): exit 6, no runs.jsonl line;
    #    `--force` overrides and executes it.
    rc, out, err = _run(repo, "run", str(g4_task), "G01")
    expect(rc == 6, f"lintcli: run refuses G4-error case (rc={rc}, stderr={err!r})")
    expect("config-lint" in err, f"lintcli: G4 stderr mentions config-lint (got: {err!r})")
    g4_runs_file = g4_task / "validation-runs.jsonl"
    g4_runs = (
        [json.loads(l) for l in g4_runs_file.read_text(encoding="utf-8").splitlines()]
        if g4_runs_file.is_file() else []
    )
    expect(not any(r["case"] == "G01" for r in g4_runs), "lintcli: G01 not appended to runs.jsonl on config-lint refusal")
    expect(not list((g4_task / "runs").glob("G01-*.log")), "lintcli: G01 never executed (no log file)")

    rc, out, err = _run(repo, "run", str(g4_task), "G01", "--force")
    expect(
        rc == 0 and "G01 PASS" in out,
        f"lintcli: --force overrides G4 config-lint refusal (got: {out!r}, stderr={err!r})",
    )

    # 7. A case with an unhashable `id` (a list) must never crash
    #    `lint_testset`/`_compute_status` (dict-key assignments on the case
    #    id) -- done-audit iter2 item 1. `build`/`summary` still exit 0 with
    #    the G4 finding surfaced; the valid sibling case still gets a status
    #    entry.
    badid_task = repo / ".laiath" / "tasks" / "lintcli-badid-task"
    _lintcli_testset(
        badid_task, "validation-testset/v2", "MAINT", "",
        _CASE_WITH_CMD_TMPL.format(cid="[1, 2]", cmd="echo ok; exit 0", evidence="")
        + _CASE_WITH_CMD_TMPL.format(cid="I01", cmd="echo ok; exit 0", evidence=""),
    )
    rc, out, err = _run(repo, "build", str(badid_task))
    expect(rc == 0, f"lintcli: build exit 0 on unhashable-id testset (rc={rc}, stderr={err!r})")
    status = json.loads((badid_task / "validation-status.json").read_text(encoding="utf-8"))
    expect(
        any(e["rule"] == "G4" and e["case"] == "cases[0]" for e in status["lint_errors"]),
        f"lintcli: G4 cases[0] present for unhashable id (got: {status['lint_errors']})",
    )
    entries = [e for slugs in status["taxonomy"].values() for entries in slugs.values() for e in entries]
    expect(
        any(e.get("id") == "I01" for e in entries),
        f"lintcli: valid sibling case I01 still gets a status entry (got ids: {[e.get('id') for e in entries]})",
    )
    rc, out, err = _run(repo, "summary", str(badid_task))
    expect(
        rc == 0 and "VALIDATION_SUMMARY" in out,
        f"lintcli: summary exit 0 on unhashable-id testset (rc={rc}, stdout={out!r}, stderr={err!r})",
    )

    # 8. `run` also refuses a case when the testset has a testset-level G4
    #    finding (not tied to any case id, e.g. a malformed `smoke` block) --
    #    exit 6, no runs.jsonl line; `--force` overrides and executes it
    #    (done-audit iter2 item 2).
    tsg4_task = repo / ".laiath" / "tasks" / "lintcli-tsg4-task"
    _lintcli_testset(
        tsg4_task, "validation-testset/v2", "MAINT", "smoke: \"not-a-mapping\"\n",
        _CASE_WITH_CMD_TMPL.format(cid="J01", cmd="echo ok; exit 0", evidence=""),
    )
    rc, out, err = _run(repo, "lint", str(tsg4_task))
    expect(rc == 1, f"lintcli: lint exit 1 on testset-level G4 fixture (rc={rc}, stdout={out!r})")
    expect("[TESTSET LINT] error G4 :" in out, f"lintcli: testset-level G4 line printed (got: {out!r})")

    rc, out, err = _run(repo, "run", str(tsg4_task), "J01")
    expect(rc == 6, f"lintcli: run refuses on testset-level G4 (rc={rc}, stderr={err!r})")
    expect("config-lint" in err, f"lintcli: testset-level G4 stderr mentions config-lint (got: {err!r})")
    tsg4_runs_file = tsg4_task / "validation-runs.jsonl"
    tsg4_runs = (
        [json.loads(l) for l in tsg4_runs_file.read_text(encoding="utf-8").splitlines()]
        if tsg4_runs_file.is_file() else []
    )
    expect(not any(r["case"] == "J01" for r in tsg4_runs), "lintcli: J01 not appended to runs.jsonl on testset-level G4 refusal")
    expect(not list((tsg4_task / "runs").glob("J01-*.log")), "lintcli: J01 never executed (no log file)")

    rc, out, err = _run(repo, "run", str(tsg4_task), "J01", "--force")
    expect(
        rc == 0 and "J01 PASS" in out,
        f"lintcli: --force overrides testset-level G4 refusal (got: {out!r}, stderr={err!r})",
    )

    # 9. Non-mapping testset root (a YAML list) must never crash
    #    `validation_status.py` -- `lint` exits 1 with the G4 finding,
    #    `build`/`summary` exit 0 with the G4 finding surfaced and
    #    gate_ready false (empty case list), `run` refuses with exit 6 (done-audit
    #    followup: 09-28-validation-ladder-debug-roi).
    listroot_task = repo / ".laiath" / "tasks" / "lintcli-listroot-task"
    listroot_task.mkdir(parents=True, exist_ok=True)
    (listroot_task / "validation-testset.yaml").write_text("- a\n- b\n", encoding="utf-8")

    rc, out, err = _run(repo, "lint", str(listroot_task))
    expect(rc == 1, f"lintcli: lint exit 1 on list-root testset (rc={rc}, stdout={out!r})")
    expect(
        "[TESTSET LINT] error G4 : testset root must be a mapping (got list)" in out,
        f"lintcli: list-root G4 line printed (got: {out!r})",
    )

    rc, out, err = _run(repo, "build", str(listroot_task))
    expect(rc == 0, f"lintcli: build exit 0 on list-root testset (rc={rc}, stderr={err!r})")
    status = json.loads((listroot_task / "validation-status.json").read_text(encoding="utf-8"))
    expect(
        any(e["rule"] == "G4" and e["case"] == "" for e in status["lint_errors"]),
        f"lintcli: list-root G4 present in status.lint_errors (got: {status['lint_errors']})",
    )
    expect(
        status["summary"]["gate_ready"] is False,
        f"lintcli: list-root testset -> gate_ready false (got: {status['summary']})",
    )
    expect(
        status["summary"]["total_cases"] == 0,
        f"lintcli: list-root testset -> empty case list (got: {status['summary']})",
    )

    rc, out, err = _run(repo, "summary", str(listroot_task))
    expect(
        rc == 0 and "VALIDATION_SUMMARY" in out,
        f"lintcli: summary exit 0 on list-root testset (rc={rc}, stdout={out!r}, stderr={err!r})",
    )
    expect('"lint_errors": 1' in out, f"lintcli: summary lint_errors==1 on list-root testset (got: {out!r})")

    rc, out, err = _run(repo, "run", str(listroot_task), "anything")
    expect(rc == 6, f"lintcli: run refuses on list-root testset (rc={rc}, stderr={err!r})")
    expect("config-lint" in err, f"lintcli: list-root run stderr mentions config-lint (got: {err!r})")
    listroot_runs_file = listroot_task / "validation-runs.jsonl"
    expect(not listroot_runs_file.is_file(), "lintcli: list-root testset run never appends to runs.jsonl")

    # 12. light task without a testset: lint exit 0; heavy and untyped without a testset stay exit 1 (fail-closed).
    for ttype, want in (("general", 0), ("debug", 0), ("doc", 0), ("experiment", 0), ("feature-enable", 1), (None, 1)):
        nt = repo / ".laiath" / "tasks" / f"lintcli-nots-{ttype or 'untyped'}"
        nt.mkdir(parents=True, exist_ok=True)
        meta = {"task_type": ttype} if ttype else {}
        (nt / "task.json").write_text(json.dumps({"id": nt.name, "meta": meta}), encoding="utf-8")
        rc, out, err = _run(repo, "lint", str(nt))
        expect(rc == want, f"lintcli: no-testset {ttype} lint exit {want} (rc={rc}, stdout={out!r}, stderr={err!r})")
        if want == 0:
            expect("nothing to lint" in out, f"lintcli: no-testset light note printed (got: {out!r})")
            rc2, out2, err2 = _run(repo, "integrity", str(nt))
            expect(rc2 == 0 and "nothing to review" in out2, f"lintcli: light {ttype} integrity exit 0 (rc={rc2}, out={out2!r}, err={err2!r})")
            rc2, out2, err2 = _run(repo, "required", str(nt))
            expect(rc2 == 0 and out2.startswith("EXEMPT"), f"lintcli: light {ttype} required EXEMPT (rc={rc2}, out={out2!r}, err={err2!r})")
        else:
            expect("not found" in err, f"lintcli: no-testset heavy still reports missing file (got: {err!r})")
            rc2, _o, _e = _run(repo, "integrity", str(nt))
            expect(rc2 == 1, f"lintcli: no-testset {ttype} integrity stays exit 1 (rc={rc2})")
    nt = repo / ".laiath" / "tasks" / "lintcli-nots-light-with-ts"
    _lintcli_testset(nt, "validation-testset/v1", "MAINT", "", _LINTCLI_S2_CASE)
    (nt / "task.json").write_text(json.dumps({"id": nt.name, "meta": {"task_type": "general"}}), encoding="utf-8")
    rc, out, err = _run(repo, "lint", str(nt))
    expect(rc == 1, f"lintcli: light task WITH a testset is still linted (rc={rc}, stdout={out!r})")

    print("SUITE lintcli OK")


# =============================================================================
# `after` suite (WP2 §5 D4: blocked-by prerequisite gate)
# =============================================================================

_AFTER_CASES_YAML = """\
  - id: A01
    title: t
    provenance: {pool: new, pid: "harness/unit/A01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    deps: ["a01dep/**"]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: A02
    title: t
    provenance: {pool: new, pid: "harness/unit/A02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    after: [A01]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: A03
    title: t
    provenance: {pool: new, pid: "harness/unit/A03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "exit 1"}
    pass: "exit 0"
  - id: A04
    title: t
    provenance: {pool: new, pid: "harness/unit/A04", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    after: [A03]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: A05
    title: t
    provenance: {pool: new, pid: "harness/unit/A05", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    after: [NOPEUNKNOWN]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
"""


def test_after() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "after-task"
    _testset_with_cases(task, _AFTER_CASES_YAML)

    def _runs_file_lines() -> list[dict]:
        p = task / "validation-runs.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []

    # 1. A02 blocked before A01 ever runs (prereq not_run): refused on a clean tree,
    #    runs past it (note) once a tracked edit outside tasks opens fix context.
    rc, out, err = _run(repo, "run", str(task), "A02")
    expect(rc == 5 and "blocked: A02 after A01:not_run" in err, f"after: clean single A02 refused (rc={rc}, stderr={err!r})")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A02")
    expect(rc == 0 and "A02 PASS" in out, f"after: single run A02 ignores not_run prereq (rc={rc}, out={out!r}, stderr={err!r})")
    expect("note: A02 ran ahead of A01:not_run" in err, f"after: A02 note printed (got: {err!r})")
    a02r = [r for r in _runs_file_lines() if r["case"] == "A02"]
    expect(len(a02r) == 1 and not a02r[0].get("forced"), f"after: A02 recorded, not as forced (got: {a02r})")

    # 2. A03 runs and FAILs; A04 (after: [A03]) is blocked on the FAIL.
    rc, out, err = _run(repo, "run", str(task), "A03")
    expect(rc == 0 and any(l.startswith("A03 FAIL") for l in out.splitlines()), f"after: A03 FAIL (got: {out!r}, stderr={err!r})")
    _git(repo, "checkout", "--", "README.md")
    rc, out, err = _run(repo, "run", str(task), "A04")
    expect(rc == 5 and "blocked:" in err, f"after: clean single A04 refused (rc={rc}, stderr={err!r})")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A04")
    expect(rc == 0 and "A04 PASS" in out, f"after: single run A04 ignores FAIL prereq (rc={rc}, out={out!r}, stderr={err!r})")
    expect("note: A04 ran ahead of A03:FAIL" in err, f"after: A04 note printed (got: {err!r})")

    # 3. once A01 is fresh+PASS, A02 runs.
    rc, out, err = _run(repo, "run", str(task), "A01")
    expect(rc == 0 and "A01 PASS" in out, f"after: A01 PASS (got: {out!r}, stderr={err!r})")
    rc, out, err = _run(repo, "run", str(task), "A02")
    expect(rc == 0 and "A02 PASS" in out, f"after: A02 runs once A01 fresh+PASS (got: {out!r}, stderr={err!r})")

    # 4. build reflects blocked_by for still-red A04 and the unknown-ref A05.
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"after: build rc==0 (stderr: {err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    a04 = _find_entry(status, "A04")
    expect(a04.get("blocked_by") == ["A03:FAIL"], f"after: A04 entry blocked_by (got: {a04})")
    a05 = _find_entry(status, "A05")
    expect(a05.get("blocked_by") == ["NOPEUNKNOWN:unknown"], f"after: A05 unknown-ref blocked_by (got: {a05})")
    a02 = _find_entry(status, "A02")
    expect("blocked_by" not in a02, f"after: A02 no blocked_by once unblocked (got: {a02})")

    # 5. a COMMITTED change in A01's own deps scope makes it stale; a single A02 run
    #    still runs (note printed) and build keeps blocked_by A01:stale.
    (repo / "a01dep").mkdir(exist_ok=True)
    (repo / "a01dep" / "x.txt").write_text("changed\n", encoding="utf-8")
    _git(repo, "add", "a01dep")
    _git(repo, "commit", "-q", "-m", "after: a01dep change")
    _git(repo, "checkout", "--", "README.md")
    rc, out, err = _run(repo, "run", str(task), "A02")
    expect(rc == 5 and "blocked:" in err, f"after: clean single A02 on stale prereq refused (rc={rc}, stderr={err!r})")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A02")
    expect(rc == 0 and "A02 PASS" in out, f"after: A02 runs after stale prereq (rc={rc}, stderr={err!r})")
    expect("note: A02 ran ahead of A01:stale" in err, f"after: stale note printed (got: {err!r})")
    _run(repo, "build", str(task))
    a02s = _find_entry(json.loads((task / "validation-status.json").read_text(encoding="utf-8")), "A02")
    expect("A01:stale" in (a02s.get("blocked_by") or []), f"after: build still reports blocked_by A01:stale (got: {a02s})")

    # 6. --force still works (recorded as forced; no ran-ahead note needed).
    rc, out, err = _run(repo, "run", str(task), "A04", "--force")
    expect(rc == 0 and "A04 PASS" in out, f"after: --force run (got: {out!r}, stderr={err!r})")
    a04f = [r for r in _runs_file_lines() if r["case"] == "A04"]
    expect(a04f and a04f[-1].get("forced") is True, f"after: A04 --force recorded forced (got: {a04f[-1:]})")

    # 7. a sweep keeps the gate: a case whose `after:` prereq is FAIL-FINAL -> BLOCKED(5), not run.
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "sweep-task"
    tm = _CASE_WITH_CMD_TMPL
    _testset_with_cases(task, tm.format(cid="X", cmd="exit 1", evidence='    deps: ["m.txt"]').replace("tier: smoke", "tier: full")
                        + tm.format(cid="Y", cmd="echo ok", evidence='    deps: ["m.txt"]\n    after: [X]').replace("tier: smoke", "tier: full"))
    for k in (1, 2):  # two same-code FAILs -> FAIL-FINAL
        rc, out, err = _run(repo, "run", str(task), "X")
        expect("X FAIL" in out, f"after: sweep prime X run {k} ends FAIL (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full")
    expect("FAIL-FINAL X" in out and "Y tier1 local BLOCKED(5)" in out, f"after: sweep keeps blocked gate (rc={rc}, out={out!r}, err={err!r})")
    runs = repo / ".laiath" / "tasks" / "sweep-task" / "validation-runs.jsonl"
    expect('"Y"' not in (runs.read_text(encoding="utf-8") if runs.exists() else ""), "after: sweep BLOCKED Y has no run record")

    print("SUITE after OK")


# =============================================================================
# `metric` suite (WP2 §5: evidence_required[].expect tolerance + PHASE parse)
# =============================================================================

_METRIC_CASES_YAML = """\
  - id: M01
    title: t
    provenance: {pool: new, pid: "harness/unit/M01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'METRIC_X value=100.5'; exit 0"}
    pass: "exit 0"
    evidence_required:
      - pattern: "METRIC_X value=(?P<v>[0-9.]+)"
        why: "test"
        expect: {value: 100, tol_pct: 5}
  - id: M02
    title: t
    provenance: {pool: new, pid: "harness/unit/M02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'METRIC_X value=200'; exit 0"}
    pass: "exit 0"
    evidence_required:
      - pattern: "METRIC_X value=(?P<v>[0-9.]+)"
        why: "test"
        expect: {value: 100, tol_pct: 5}
  - id: M03
    title: t
    provenance: {pool: new, pid: "harness/unit/M03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'PHASE load 1.5s'; echo 'PHASE run 2.25s'; exit 0"}
    pass: "exit 0"
  - id: M04
    title: t
    provenance: {pool: new, pid: "harness/unit/M04", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'METRIC_Y value=notanumber'; exit 0"}
    pass: "exit 0"
    evidence_required:
      - pattern: "METRIC_Y value=(?P<v>[a-z]+)"
        why: "test"
        expect: {value: 100, tol_pct: 5}
  - id: M05
    title: t
    provenance: {pool: new, pid: "harness/unit/M05", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'METRIC_Z value=7'; exit 0"}
    pass: "exit 0"
    evidence_required:
      - pattern: "METRIC_Z value=(?P<v>[0-9]+)"
        why: "test"
        expect: {tol_pct: 5}
"""


def test_metric() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "metric-task"
    _testset_with_cases(task, _METRIC_CASES_YAML)

    def _last_run(cid: str) -> dict:
        runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
        return [r for r in runs if r["case"] == cid][-1]

    rc, out, err = _run(repo, "run", str(task), "M01")
    expect(rc == 0 and "M01 PASS" in out, f"metric: M01 within tolerance PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("M01")
    expect(not rec.get("metric_failures"), f"metric: M01 no metric_failures (got: {rec.get('metric_failures')})")

    rc, out, err = _run(repo, "run", str(task), "M02")
    expect(rc == 0 and any(l.startswith("M02 FAIL") for l in out.splitlines()), f"metric: M02 out-of-tolerance FAIL (got: {out!r}, stderr={err!r})")
    rec = _last_run("M02")
    expect(
        rec.get("metric_failures") == [
            "METRIC_X value=(?P<v>[0-9.]+): got 200 expected 100±5%",
        ],
        f"metric: M02 metric_failures recorded (got: {rec.get('metric_failures')})",
    )
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    m02 = _find_entry(status, "M02")
    expect(
        m02.get("metric_failures") == rec["metric_failures"],
        f"metric: M02 entry metric_failures matches record (got: {m02.get('metric_failures')})",
    )

    rc, out, err = _run(repo, "run", str(task), "M03")
    expect(rc == 0 and "M03 PASS" in out, f"metric: M03 PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("M03")
    expect(rec.get("phases") == {"load": 1.5, "run": 2.25}, f"metric: M03 phases parsed (got: {rec.get('phases')})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    m03 = _find_entry(status, "M03")
    expect(m03.get("phases") == rec["phases"], f"metric: M03 entry phases matches record (got: {m03.get('phases')})")

    rc, out, err = _run(repo, "run", str(task), "M04")
    expect(rc == 0 and any(l.startswith("M04 FAIL") for l in out.splitlines()), f"metric: M04 unparseable v FAIL (got: {out!r}, stderr={err!r})")
    rec = _last_run("M04")
    expect(
        rec.get("metric_failures") == [
            "METRIC_Y value=(?P<v>[a-z]+): unparseable v expected 100±5%",
        ],
        f"metric: M04 metric_failures recorded for unparseable v (got: {rec.get('metric_failures')})",
    )
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    m04 = _find_entry(status, "M04")
    expect(
        m04.get("metric_failures") == rec["metric_failures"],
        f"metric: M04 entry metric_failures matches record (got: {m04.get('metric_failures')})",
    )

    # Malformed `expect` (no numeric value) must FAIL with a recorded reason,
    # not crash after the case ran (which would lose the run record).
    rc, out, err = _run(repo, "run", str(task), "M05")
    expect(rc == 0 and any(l.startswith("M05 FAIL") for l in out.splitlines()), f"metric: M05 malformed expect FAIL (got: {out!r}, stderr={err!r})")
    rec = _last_run("M05")
    expect(
        any("invalid expect" in f for f in rec.get("metric_failures") or []),
        f"metric: M05 invalid-expect metric_failure recorded (got: {rec.get('metric_failures')})",
    )

    print("SUITE metric OK")


# =============================================================================
# `argv` suite (WP2 §5: SERVER_ARGV echo/match downgrade)
# =============================================================================

_ARGV_CASES_YAML = r"""  - id: V01
    title: t
    provenance: {pool: new, pid: "harness/unit/V01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --max-ctx 4096 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V02
    title: t
    provenance: {pool: new, pid: "harness/unit/V02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V03
    title: t
    provenance: {pool: new, pid: "harness/unit/V03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --max-ctx 2048 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V04
    title: t
    provenance: {pool: new, pid: "harness/unit/V04", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --max-ctx 9999 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "*", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V05
    title: t
    provenance: {pool: new, pid: "harness/unit/V05", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --max-ctx 4096 --max-ctx 4096 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V06
    title: t
    provenance: {pool: new, pid: "harness/unit/V06", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
    evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V07
    title: t
    provenance: {pool: new, pid: "harness/unit/V07", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --max-ctx 4096 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: [--max-ctx, 4096, --pool-blocks, 64]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V08
    title: t
    provenance: {pool: new, pid: "harness/unit/V08", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: 'echo ''SERVER_ARGV --gguf ''\''''C:/m/a b.gguf''\'''' --host 127.0.0.1 --port 8087 --max-ctx 4096 --pool-blocks 64''; exit 0'}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
  - id: V09
    title: t
    provenance: {pool: new, pid: "harness/unit/V09", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo 'SERVER_ARGV --port 1 --port 2 --max-ctx 4096 --pool-blocks 64'; exit 0"}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {page_size: 64, max_ctx: 4096, pool_blocks: 64}
"""


def test_argv() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "argv-task"
    _testset_with_cases(task, _ARGV_CASES_YAML)

    def _last_run(cid: str) -> dict:
        runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
        return [r for r in runs if r["case"] == cid][-1]

    rc, out, err = _run(repo, "run", str(task), "V01")
    expect(rc == 0 and "V01 PASS" in out, f"argv: V01 exact match PASS (got: {out!r}, stderr={err!r})")

    rc, out, err = _run(repo, "run", str(task), "V02")
    expect(rc == 0 and "V02 INCONCLUSIVE" in out, f"argv: V02 no SERVER_ARGV line (got: {out!r}, stderr={err!r})")
    rec = _last_run("V02")
    expect(rec.get("inconclusive_reason") == "no-argv-echo", f"argv: V02 reason no-argv-echo (got: {rec})")
    expect(
        "validation_status: no-argv-echo V02:" in err,
        f"argv: V02 stderr detail line (got: {err!r})",
    )

    rc, out, err = _run(repo, "run", str(task), "V03")
    expect(rc == 0 and "V03 INCONCLUSIVE" in out, f"argv: V03 value mismatch (got: {out!r}, stderr={err!r})")
    rec = _last_run("V03")
    expect(rec.get("inconclusive_reason") == "argv-mismatch", f"argv: V03 reason argv-mismatch (got: {rec})")
    expect(
        "validation_status: argv-mismatch V03:" in err,
        f"argv: V03 stderr detail line (got: {err!r})",
    )

    rc, out, err = _run(repo, "run", str(task), "V04")
    expect(rc == 0 and "V04 PASS" in out, f"argv: V04 wildcard PASS (got: {out!r}, stderr={err!r})")

    rc, out, err = _run(repo, "run", str(task), "V05")
    expect(rc == 0 and "V05 INCONCLUSIVE" in out, f"argv: V05 dup-in-logged-argv (got: {out!r}, stderr={err!r})")
    rec = _last_run("V05")
    expect(rec.get("inconclusive_reason") == "argv-mismatch", f"argv: V05 reason argv-mismatch on dup (got: {rec})")
    expect(
        "validation_status: argv-mismatch V05:" in err,
        f"argv: V05 stderr detail line (got: {err!r})",
    )

    rc, out, err = _run(repo, "run", str(task), "V06")
    expect(
        rc == 0 and "V06 INCONCLUSIVE" in out,
        f"argv: V06 evidence-required inconclusive not overwritten (got: {out!r}, stderr={err!r})",
    )
    rec = _last_run("V06")
    # HG-016 (71739252e): an evidence miss names the absent pattern; the argv
    # check must leave that reason in place (no argv-* overwrite).
    expect(
        (rec.get("inconclusive_reason") or "").startswith("evidence-missing: NOPE_NOT_PRESENT"),
        f"argv: V06 SERVER_ARGV check skipped since outcome wasn't PASS (got: {rec})",
    )

    # Unquoted YAML argv values parse as ints; must still match the echoed strings.
    rc, out, err = _run(repo, "run", str(task), "V07")
    expect(rc == 0 and "V07 PASS" in out, f"argv: V07 int-typed declared argv PASS (got: {out!r}, stderr={err!r})")

    # Undeclared launcher flags (--gguf/--host/--port) are tolerated: dropped
    # from the flag-set/value comparison when absent from declared server.argv.
    rc, out, err = _run(repo, "run", str(task), "V08")
    expect(rc == 0 and "V08 PASS" in out, f"argv: V08 launcher-flag tolerance PASS (got: {out!r}, stderr={err!r})")

    # ...but a duplicated launcher flag in the LOGGED argv still trips the dup
    # check, even though neither --port occurrence is declared.
    rc, out, err = _run(repo, "run", str(task), "V09")
    expect(rc == 0 and "V09 INCONCLUSIVE" in out, f"argv: V09 launcher-flag dup still caught (got: {out!r}, stderr={err!r})")
    rec = _last_run("V09")
    expect(rec.get("inconclusive_reason") == "argv-mismatch", f"argv: V09 reason argv-mismatch on launcher dup (got: {rec})")

    # `${LAIATH_MODEL_DIR:-}/<dir>/<gguf>` declared value: placeholder = any prefix, `\` == `/`; otherwise exact
    m = _vs_module()._argv_value_matches
    decl = "${LAIATH_MODEL_DIR:-}/Q-GGUF/Q-DFlash2-Q4_K_M.gguf"
    expect(m("model-root/models\\Q-GGUF\\Q-DFlash2-Q4_K_M.gguf", decl), "argv: model-dir placeholder matches")
    expect(not m("model-root/models\\Q-GGUF\\Q-Q4_K_M.gguf", decl), "argv: placeholder still checks the file")
    expect(not m("/a/b.gguf", "/a/b.gguf") and not m(None, decl), "argv: no placeholder = not handled here")
    # bare `$VAR` form (a testset declares `$LAIATH_MODEL_DIR/...`): same any-prefix rule
    bare = "$LAIATH_MODEL_DIR/Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf"
    expect(m("/root/laiath-models/Qwen3.6-35B-A3B-GGUF/mmproj-BF16.gguf", bare), "argv: bare $VAR placeholder matches")
    expect(not m("/root/laiath-models/Qwen3.6-35B-A3B-GGUF/mmproj-F16.gguf", bare), "argv: bare $VAR still checks the file")

    print("SUITE argv OK")


# =============================================================================
# `echo` suite — real server_echo.py helper -> validation_status run, e2e
# =============================================================================

_ECHO_DRIVER = (HERE / "fixtures" / "echo_driver.py").resolve()

_ECHO_CASE_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {{cmd: "'{py}' '{driver}'{cmd_args}"}}
    pass: "exit 0"
    server:
      argv: ["--max-ctx", "4096", "--pool-blocks", "64"]
      formula: {{page_size: 64, max_ctx: 4096, pool_blocks: 64}}
"""


def test_echo() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "echo-task"

    driver = _ECHO_DRIVER.as_posix()
    py = Path(sys.executable).as_posix()
    cases = (
        _ECHO_CASE_TMPL.format(cid="E1", py=py, driver=driver, cmd_args="")
        # E2: declared argv/formula agree (max_ctx=4096, passes config-lint
        # S3), but the driver actually echoes --max-ctx 2048 -> a runtime
        # drift the argv-echo comparison (not static lint) must catch.
        + _ECHO_CASE_TMPL.format(cid="E2", py=py, driver=driver, cmd_args=" 2048")
    )
    _testset_with_cases(task, cases)

    def _last_run(cid: str) -> dict:
        runs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()]
        return [r for r in runs if r["case"] == cid][-1]

    rc, out, err = _run(repo, "run", str(task), "E1")
    expect(rc == 0 and "E1 PASS" in out, f"echo: E1 real helper -> PASS (got: {out!r}, stderr={err!r})")
    rec = _last_run("E1")
    expect(rec.get("phases") == {"server_boot": 1.5}, f"echo: E1 phases recorded (got: {rec})")
    expect(rec.get("inconclusive_reason") is None, f"echo: E1 no inconclusive_reason (got: {rec})")

    rc, out, err = _run(repo, "run", str(task), "E2")
    expect(rc == 0 and "E2 INCONCLUSIVE" in out, f"echo: E2 logged value drift -> INCONCLUSIVE (got: {out!r}, stderr={err!r})")
    rec = _last_run("E2")
    expect(rec.get("inconclusive_reason") == "argv-mismatch", f"echo: E2 reason argv-mismatch (got: {rec})")

    print("SUITE echo OK")


# =============================================================================
# `summary` suite (WP2 §5: read-only VALIDATION_SUMMARY line)
# =============================================================================

_SUMMARY_CASES_YAML = """\
  - id: S01
    title: t
    provenance: {pool: new, pid: "harness/unit/S01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: S02
    title: t
    provenance: {pool: new, pid: "harness/unit/S02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "exit 1"}
    pass: "exit 0"
  - id: S03
    title: t
    provenance: {pool: new, pid: "harness/unit/S03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: S04
    title: t
    provenance: {pool: new, pid: "harness/unit/S04", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
    est_min: 1
    after: [S03]
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: F01
    title: t
    provenance: {pool: new, pid: "harness/unit/F01", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
  - id: F02
    title: t
    provenance: {pool: new, pid: "harness/unit/F02", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    run: {cmd: "exit 1"}
    pass: "exit 0"
  - id: F03
    title: t
    provenance: {pool: new, pid: "harness/unit/F03", anchors: []}
    new: true
    prompt_source: "new — test fixture"
    tier: full
    est_min: 1
    run: {cmd: "echo hello; exit 0"}
    pass: "exit 0"
"""


def test_summary() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "summary-task"
    _testset_with_cases(task, _SUMMARY_CASES_YAML)

    # S01 first run: the smoke bucket counts a single fresh PASS as `pass`
    # (matching `_smoke_red`'s own gate), but the full bucket still requires
    # `fresh_pass_count>=passes_needed` (default 1), so S01 is `pass` there too.
    rc, out, err = _run(repo, "run", str(task), "S01")
    expect(rc == 0 and "S01 PASS" in out, f"summary: S01 first run PASS (got: {out!r}, stderr={err!r})")

    rc, out, err = _run(repo, "summary", str(task))
    expect(rc == 0, f"summary: mid-run summary exits 0 (stderr: {err!r})")
    mid_lines = [l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY ")]
    expect(len(mid_lines) == 1, f"summary: mid-run exactly one VALIDATION_SUMMARY line (got: {out!r})")
    mid_payload = json.loads(mid_lines[0][len("VALIDATION_SUMMARY "):])
    expect(
        mid_payload["tier0"]["pass"] == 1,
        f"summary: tier0 bucket counts single fresh PASS as pass (got: {mid_payload['tier0']})",
    )
    expect(
        mid_payload["all"]["not_run"] == 5 and mid_payload["all"]["pass"] == 1,
        f"summary: all bucket counts a default-1 S01 PASS as pass "
        f"(the other 5 never-run cases stay not_run; got: {mid_payload['all']})",
    )

    # S01 passed again: fresh_pass_count 2 still counts as `pass` in
    # the full bucket too.
    rc, out, err = _run(repo, "run", str(task), "S01")
    expect(rc == 0 and "S01 PASS" in out, f"summary: S01 second run PASS (got: {out!r}, stderr={err!r})")
    rc, out, err = _run(repo, "run", str(task), "S02")
    expect(rc == 0 and any(l.startswith("S02 FAIL") for l in out.splitlines()), f"summary: S02 FAIL (got: {out!r}, stderr={err!r})")
    # S03/S04 left not_run/blocked on purpose.
    rc, out, err = _run(repo, "run", str(task), "F01", "--force")
    expect(rc == 4 and "tier0-red" in err, f"summary: F01 refused past red tier0 even with --force (got: {out!r}, stderr={err!r})")
    rc, out, err = _run(repo, "run", str(task), "F02", "--force")
    expect(rc == 4 and "tier0-red" in err, f"summary: F02 refused past red tier0 (got: {out!r}, stderr={err!r})")
    # F03 left not_run on purpose.

    status_path = task / "validation-status.json"
    before = status_path.read_text(encoding="utf-8")

    rc, out, err = _run(repo, "summary", str(task))
    expect(rc == 0, f"summary: summary exits 0 (stderr: {err!r})")
    lines = [l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY ")]
    expect(len(lines) == 1, f"summary: exactly one VALIDATION_SUMMARY line (got: {out!r})")
    payload = json.loads(lines[0][len("VALIDATION_SUMMARY "):])

    after = status_path.read_text(encoding="utf-8")
    expect(after == before, "summary: validation-status.json untouched by summary (read-only)")

    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    expect(payload["task"] == "t", f"summary: task field (got: {payload})")
    expect(payload["head"] == head, f"summary: head field matches HEAD (got: {payload})")
    expect(payload["gate_ready"] is False, f"summary: gate_ready False (got: {payload})")
    expect(payload["lint_errors"] == 0, f"summary: lint_errors count (got: {payload})")
    expect(
        payload["tier0"] == {"total": 4, "pass": 1, "fail": 1, "stale": 0, "not_run": 1, "blocked": 1},
        f"summary: tier0 bucket counts (got: {payload['tier0']})",
    )
    expect(
        payload["all"] == {"total": 7, "pass": 1, "fail": 1, "stale": 0, "not_run": 4, "blocked": 1},
        f"summary: all bucket counts (got: {payload['all']})",
    )
    # F01-F03 are legacy `tier: full`, est 1, non-heavy -> tier1; no tier2 case in the fixture.
    expect(
        payload["tier1"] == {"total": 3, "pass": 0, "fail": 0, "stale": 0, "not_run": 3, "blocked": 0},
        f"summary: tier1 bucket counts (got: {payload['tier1']})",
    )
    expect(payload["tier2"]["total"] == 0 and payload["tier2"]["pass"] == 0,
           f"summary: tier2 bucket empty (got: {payload['tier2']})")
    expect(
        (payload["all"]["pass"] == payload["all"]["total"]) == payload["gate_ready"],
        f"summary: all.pass==all.total <=> gate_ready invariant (got: {payload})",
    )
    expect("smoke" not in payload and "full" not in payload,
           f"summary: legacy smoke/full keys are no longer written (got keys: {sorted(payload)})")
    expect(set(payload["rates"]) == {"all", "prep", "tier0", "tier1", "tier2"},
           f"summary: rates keys all/prep/tier0/tier1/tier2 (got: {payload['rates']})")
    expect(payload["rates"]["all"]["total"] == 7 and payload["rates"]["tier0"]["total"] == 4
           and payload["rates"]["tier1"]["total"] == 3 and payload["rates"]["tier2"]["total"] == 0,
           f"summary: rates totals split 4/3/0 (got: {payload['rates']})")
    print("summary-tiers keys ok")

    expect("verify" not in payload, f"summary: no pending file -> no verify key (got: {payload})")

    # Uncommitted edit + pending FAIL: `verify` (working-tree view) shows the
    # FAIL while the committed `tier0` bucket stays unchanged.
    repo = _init_repo()
    v_task = repo / ".laiath" / "tasks" / "verify-task"
    _testset_with_cases(v_task, _CASE_WITH_CMD_TMPL.format(
        cid="V01", cmd="grep -q v1 src/a.txt", evidence='    deps: ["src/**"]'))
    (repo / "src").mkdir()
    (repo / "src" / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "verify-task: baseline")
    rc, out, err = _run(repo, "run", str(v_task), "V01")
    expect(rc == 0 and "V01 PASS" in out, f"summary: V01 committed PASS (got: {out!r}, stderr={err!r})")
    (repo / "src" / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(v_task), "V01")
    expect("(uncommitted: pending)" in out, f"summary: V01 dirty rerun pending (got: {out!r})")
    rc, out, err = _run(repo, "summary", str(v_task))
    vp = json.loads(next(l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY "))[len("VALIDATION_SUMMARY "):])
    expect(vp["tier0"]["fail"] == 0 and vp["tier0"]["pass"] == 1,
           f"summary: committed tier0 unchanged by pending FAIL (got: {vp['tier0']})")
    expect(vp.get("verify", {}).get("tier0", {}).get("fail") == 1 and vp["verify"]["tier0"]["pass"] == 0
           and vp["verify"]["gate_ready"] is False
           and all(k in vp["verify"] for k in ("tier1", "tier2", "all")) and "smoke" not in vp["verify"]
           and "full" not in vp["verify"],
           f"summary: verify.tier0.fail == 1 (got: {vp.get('verify')})")
    expect(vp["pending"]["fail"] == 1, f"summary: pending counts kept (got: {vp['pending']})")

    print("SUITE summary OK")


def test_infra() -> None:
    fixture = (HERE / "fixtures" / "newtest6" / "V10-network.log").as_posix()
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "infra-task"
    ev = r'    evidence_required: [{pattern: "some_gated_test \\.\\.\\. ok", why: "t"}]'
    ev2 = (r'    evidence_required: [{pattern: "alpha_t \\.\\.\\. ok", why: "t"}, '
           r'{pattern: "beta_t \\.\\.\\. ok", why: "t"}]')
    cases = (
        _CASE_WITH_CMD_TMPL.format(cid="N01", cmd=f"cat {fixture}; exit 101", evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="N02",
            cmd="echo spurious network error retry; echo 'test result: FAILED. 1 passed; 1 failed'; exit 101",
            evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="N03",
            cmd="echo spurious network error retry; echo 'error: could not compile x'; exit 101",
            evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="N04", cmd="echo spurious network error; sleep 30", evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="N05", cmd="echo 'running 0 tests'; exit 0", evidence=ev)
        + _CASE_WITH_CMD_TMPL.format(
            cid="N06", cmd="echo 'test alpha_t ... ok'; exit 0", evidence=ev2)
        + _CASE_WITH_CMD_TMPL.format(
            cid="N07", cmd="echo other line; exit 0",
            evidence='    evidence_required: [{pattern: "REACH_OK feature:x", why: "t"}]')
    )
    _testset_with_cases(task, cases)

    def last(cid: str, *extra: str) -> dict:
        rc, out, err = _run(repo, "run", str(task), cid, *extra)
        expect(rc == 0, f"infra: {cid} rc==0 (stderr: {err!r})")
        recs = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text().splitlines()]
        return [r for r in recs if r.get("case") == cid or r.get("id") == cid][-1]

    r = last("N01")
    expect(r["outcome"] == "INCONCLUSIVE" and r.get("inconclusive_reason") == "machine-error:network",
           "v10_network_log_inconclusive")
    print("v10_network_log_inconclusive ... ok")
    r = last("N02")
    expect(r["outcome"] == "FAIL", "spurious_warning_plus_failed_test_stays_FAIL")
    print("spurious_warning_plus_failed_test_stays_FAIL ... ok")
    r = last("N03")
    expect(r["outcome"] == "FAIL", "compile_error_stays_FAIL")
    print("compile_error_stays_FAIL ... ok")
    r = last("N04", "--timeout", "2")
    expect(r["outcome"] == "INCONCLUSIVE" and str(r.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence"),
           "timeout_unchanged: a cap without stuck evidence is INCONCLUSIVE timeout-no-stuck-evidence")
    print("timeout_unchanged ... ok")
    r = last("N05")
    expect(r["outcome"] == "INCONCLUSIVE" and (r.get("inconclusive_reason") or "").startswith("evidence-tests-absent"),
           "evidence_tests_absent_reason")
    print("evidence_tests_absent_reason ... ok")
    r = last("N06")
    # HG-016: a partial miss now names the absent pattern (it used to be a plain INCONCLUSIVE with no reason)
    expect(r["outcome"] == "INCONCLUSIVE" and (r.get("inconclusive_reason") or "").startswith("evidence-missing: beta_t"),
           f"evidence_partial_missing_names_pattern (got: {r})")
    print("evidence_partial_missing_names_pattern ... ok")
    r = last("N07")
    expect(r["outcome"] == "INCONCLUSIVE"
           and (r.get("inconclusive_reason") or "").startswith("evidence-missing: REACH_OK feature:x"),
           f"evidence_missing_reason_hg016 (got: {r})")
    print("evidence_missing_reason_hg016 ... ok")
    _test_infra_line()
    print("SUITE infra OK")


def _test_infra_line() -> None:
    """R8/R9 (K3): a driver's INFRA last line is INCONCLUSIVE, never FAIL, on run and append."""
    vs = _vs_module()
    lb = "INFRA lb-data missing=multifieldqa_en,hotpotqa,2wikimqa,triviaqa"
    sn = "INFRA server-not-ready log=/work/laiath/.laiath/tasks/10-18-issue-1569/runs/bfcl_server.log"
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "infra-line"
    rl = (repo / "rl.txt")
    rl.write_text("thread 'x' panicked at src/a.rs:1\n", encoding="utf-8")
    cmds = {
        "I01": f"echo '{lb}'; exit 4",
        "I02": "echo 'test result: FAILED. 0 passed; 1 failed'; echo 'INFRA lb-data'; exit 4",
        "I03": "echo 'error[E0425]: cannot find x'; echo 'INFRA lb-data'; exit 4",
        "I04": f"echo '{lb}'; echo '===== 1 failed in 0.1s ====='; exit 1",
        "I05": f"echo 'INFRA server-start-failed log={rl.as_posix()}'; exit 4",
        "I06": f"echo '{sn}'; exit 4",
        "I07": "echo 'INFRA recovering'; exit 1",
        "I08": "echo 'INFRA recovered'; exit 1",
        "I09": "echo 'INFRA host-rebooted'; exit 1",
        "I10": "echo 'FAILED tests/t.py::t - assert 0'; echo 'INFRA lb-data'; exit 1",
        "I11": "echo 'spurious network error'; exit 101",
        "I13": f"echo '{lb}'; exit 4",
        "I12": "m=$(cat md.txt); if [ $m = i ]; then echo 'INFRA lb-data'; exit 4; else exit 1; fi",
    }
    _testset_with_cases(task, "".join(
        _CASE_WITH_CMD_TMPL.format(cid=c, cmd=m, evidence="    deps: [\"m.txt\"]\n    machine: local")
        for c, m in cmds.items() if c != "I13")
        + _GPU_CASE_TMPL.format(cid="I13", cmd=cmds["I13"], evidence="    deps: [\"m.txt\"]").replace("new: true", "new: false"))
    base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    (repo / "md.txt").write_text("f\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "m")

    def recs() -> list[dict]:
        return _jl(task / "validation-runs.jsonl")

    def run_last(cid: str) -> dict:
        _run(repo, "run", str(task), cid)
        return [r for r in recs() if r.get("case") == cid][-1]

    def append_last(cid: str, text: str, name: str) -> dict:
        lg = task / name
        lg.write_text(text, encoding="utf-8")
        rc, out, err = _run(repo, "append", str(task), json.dumps({"case": cid, "outcome": "FAIL", "log": str(lg)}))
        expect(rc == 0, f"infra append {cid} (rc={rc}, err={err!r})")
        return [r for r in recs() if r.get("case") == cid][-1]

    def is_inc(r: dict, reason: str) -> bool:
        return r["outcome"] == "INCONCLUSIVE" and r.get("inconclusive_reason") == reason

    # run-and-append-inconclusive
    r = run_last("I01")
    expect(is_inc(r, "infra:lb-data"), f"infra run I01 ({r})")
    r = append_last("I01", lb + "\n", "a1.log")
    expect(is_inc(r, "infra:lb-data"), f"infra append I01 ({r})")
    print("ROW infra:run-and-append-inconclusive OK")

    # real-fail-kept
    for cid, txt in (("I02", "test result: FAILED. 0 passed; 1 failed\nINFRA lb-data\n"),
                     ("I03", "error[E0425]: cannot find x\nINFRA lb-data\n")):
        expect(run_last(cid)["outcome"] == "FAIL", f"infra real-fail run {cid}")
        expect(append_last(cid, txt, f"a-{cid}.log")["outcome"] == "FAIL", f"infra real-fail append {cid}")
    print("ROW infra:real-fail-kept OK")

    # early-infra-then-fail
    expect(run_last("I04")["outcome"] == "FAIL", "infra early run")
    expect(append_last("I04", lb + "\n===== 1 failed in 0.1s =====\n", "a4.log")["outcome"] == "FAIL", "infra early append")
    expect(run_last("I10")["outcome"] == "FAIL", "infra pytest FAILED line run")
    print("ROW infra:early-infra-then-fail OK")

    # readable-log-real-fail (and the unreadable remote path half)
    expect(run_last("I05")["outcome"] == "FAIL", "infra readable log real fail run")
    expect(append_last("I05", f"INFRA server-start-failed log={rl.as_posix()}\n", "a5.log")["outcome"] == "FAIL",
           "infra readable log real fail append")
    r = run_last("I06")
    expect(is_inc(r, "infra:server-not-ready"), f"infra unreadable remote log run ({r})")
    expect(_flat_entries(_det_status(repo, task))["I06"]["last_outcome"] == "INCONCLUSIVE", "infra unreadable: not a pass")
    expect(_det_status(repo, task)["summary"]["gate_ready"] is False, "infra unreadable: gate_ready false")
    print("ROW infra:readable-log-real-fail OK")

    # tool-kinds-ignored
    for cid in ("I07", "I08", "I09"):
        expect(run_last(cid)["outcome"] == "FAIL", f"infra tool kind {cid}")
    expect(vs._infra_reason("INFRA recovering\n") is None, "infra tool kind helper")
    print("ROW infra:tool-kinds-ignored OK")

    # classifier-paths: cmd_run, cmd_append, at-base share _infra_reason; network log keeps its own reason
    expect(vs._infra_reason(lb + "\n") == "infra:lb-data" and vs._infra_reason(sn + "\n") == "infra:server-not-ready"
           and vs._infra_reason("[validation_status] x\n" + lb + "\n[validation_status] done\n") == "infra:lb-data"
           and vs._infra_reason("spurious network error\n") is None and vs._infra_reason(lb + "\nmore\n") is None,
           "infra classifier")
    r = run_last("I11")
    expect(is_inc(r, "machine-error:network"), f"infra network kept ({r})")
    sync = _write_script(repo / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    fwd = _write_script(repo / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe = _write_script(repo / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    rc, out, err = _run(repo, "run", str(task), "I13", "--at-base",
                        env_extra={"LAIATH_GPU_SYNC": sync, "LAIATH_VALIDATION_BASE": base_sha, "LAIATH_GPU_EXEC": fwd,
                                   "LAIATH_GPU_PROBE": probe, "LAIATH_GPU_MACHINE": "testgpu"})
    ab = [r for r in _jl(task / "validation-runs.jsonl") if r.get("case") == "I13" and r.get("at_base")]
    expect(ab and ab[-1].get("outcome") == "INCONCLUSIVE" and ab[-1].get("inconclusive_reason") == "infra:lb-data",
           f"infra at-base classified (rc={rc}, out={out!r}, err={err!r}, recs={ab})")
    print("ROW infra:classifier-paths OK")

    # fail-inc-fail-final / no-passes-raise
    expect(run_last("I12")["outcome"] == "FAIL", "infra fif run1")
    (repo / "md.txt").write_text("i\n", encoding="utf-8")
    expect(is_inc(run_last("I12"), "infra:lb-data"), "infra fif run2")
    ents = _flat_entries(_det_status(repo, task))
    expect(all(ents[c]["passes_needed"] == 1 and not ents[c].get("fail_final") and not ents[c].get("passes_flip")
               for c in ("I01", "I06")), f"infra no passes raise ({ents['I01']}, {ents['I06']})")
    expect(not ents["I12"].get("fail_final"), f"infra FAIL,INC not final ({ents['I12']})")
    print("ROW infra:no-passes-raise OK")
    append_last("I12", "exit 1\n", "a12.log")
    e = _flat_entries(_det_status(repo, task))["I12"]
    expect(e.get("fail_final") is True and e["passes_needed"] == 2, f"infra FAIL,INC,FAIL ({e})")
    print("ROW infra:fail-inc-fail-final OK")

    # promote-keeps
    repo2, task2 = _kp_setup([("A", "a.sh", f"# v1\necho '{lb}'\nexit 4\n"), ("B", "b.sh", _KP_OK)])
    _run(repo2, "run", str(task2), "A")
    _run(repo2, "run", str(task2), "B")
    _kp_edit(task2, "a.sh", f"# v2\necho '{lb}'\nexit 4\n")
    _kp_edit(task2, "b.sh", "# v2\nexit 0\n")
    _run(repo2, "run", str(task2), "A")
    _run(repo2, "run", str(task2), "B")
    pend = _jl(task2 / "validation-pending.jsonl")
    expect(any(x["case"] == "A" and is_inc(x, "infra:lb-data") for x in pend), f"infra pending record ({pend})")
    rc, out, err = _run(repo2, "promote", str(task2), "--target", "B")
    expect(rc == 0, f"infra promote (rc={rc}, out={out!r}, err={err!r})")
    done = [x for x in _jl(task2 / "validation-runs.jsonl") if x["case"] == "A"][-1]
    expect(is_inc(done, "infra:lb-data"), f"infra promote keeps ({done})")
    print("ROW infra:promote-keeps OK")


def _jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _flat_entries(status: dict) -> dict:
    return {e["id"]: e for slugs in status["taxonomy"].values()
            for entries in slugs.values() for e in entries}


def test_crlf() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "crlf-task"
    ev = r'    evidence_required: [{pattern: "(?m)^ALL PASS$", why: "t"}]'
    cases = (
        _CASE_WITH_CMD_TMPL.format(cid="R01", cmd=r"printf 'ALL PASS\\r\\n'", evidence=ev)
        + _CASE_WITH_CMD_TMPL.format(
            cid="R02",
            cmd=r"printf 'test result: FAILED. 1 passed\\r\\nerror: failed to download x\\r\\n'; exit 101",
            evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="R03", cmd=r"printf 'error: failed to download from crates.io\\r\\n'; exit 101", evidence="")
        + _CASE_WITH_CMD_TMPL.format(
            cid="R04", cmd=r"printf 'PERF_RATIO tps=1.0 base=1.0 ratio=1.0\\r\\n'", evidence="")
    )
    _testset_with_cases(task, cases)

    def last(cid: str) -> dict:
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc == 0, f"crlf: {cid} rc==0 (stderr: {err!r})")
        return [r for r in _jl(task / "validation-runs.jsonl") if r.get("case") == cid][-1]

    r = last("R01")
    log = Path(r["artifact"]).read_bytes()
    expect(r["outcome"] == "PASS" and b"\r\n" in log, f"crlf_bare_dollar_pass (got {r['outcome']})")
    print("crlf_bare_dollar_pass ... ok")
    r = last("R02")
    expect(r["outcome"] == "FAIL", "crlf_real_fail_stays_fail")
    print("crlf_real_fail_stays_fail ... ok")
    r = last("R03")
    expect(r["outcome"] == "INCONCLUSIVE" and r.get("inconclusive_reason") == "machine-error:network",
           "crlf_infra_inconclusive")
    print("crlf_infra_inconclusive ... ok")
    r = last("R04")
    expect(r.get("perf") and r["perf"][0].get("ratio") == 1.0, f"crlf_perf_ratio (got {r.get('perf')})")
    print("crlf_perf_ratio ... ok")
    print("SUITE crlf OK")


def test_promote_order() -> None:
    import importlib.util
    sys.path.insert(0, str(HERE.parent))  # validation_status.py imports the sibling `common` package
    spec = importlib.util.spec_from_file_location("vs_mod", HERE.parent / "validation_status.py")
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    k = vs._run_ts_key
    a = {"timestamp": "2026-09-29T23:16:08+00:00"}
    b = {"timestamp": "2026-09-29T23:16:08.483834+00:00"}
    expect(k(a) < k(b) and k({}) < k(a) and k({"timestamp": "junk"}) < k(a) and k(a) == k(dict(a)),
           "ts_key_order")
    print("ts_key_order ... ok")

    recs = _jl(HERE / "fixtures" / "round4b_v07_runs.jsonl")
    expect(len(recs) == 2, "recorded_v07_lines: two records")
    ordered = sorted(recs, key=k)
    expect(ordered[-1]["timestamp"].startswith("2026-09-29T23:16:08")
           and ordered[-1]["commit"].startswith("218f8d8ed"), "recorded_v07_lines")
    print("recorded_v07_lines ... ok")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "order-task"
    def case(cid: str, dep: str) -> str:
        return _CASE_WITH_CMD_TMPL.format(cid=cid, cmd="echo ok; exit 0", evidence=f'    deps: ["{dep}"]')
    _testset_with_cases(task, case("A", "a.txt") + case("B", "b.txt"))
    for f in ("a.txt", "b.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")        # pending A (T1)
    expect((task / "validation-pending.jsonl").is_file(), f"promote_leaves_fresh: A pending (rc={rc}, out={out!r}, err={err!r})")
    # commit the dirty edit: A's pending tree now equals the snapshot on A's paths (still "valid")
    _git(repo, "commit", "-qam", "a v2")
    _run(repo, "run", str(task), "A")                       # committed A (T2 > T1)
    (repo / "b.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "B")                       # pending B
    before = _jl(task / "validation-runs.jsonl")
    # Base behaviour: A's pending line (T1) is still "valid" (tree equals snapshot on A's paths) and
    # would be appended after T2's line, making the committed view see the older record as latest.
    rc, out, err = _run(repo, "promote", str(task), "--target", "B")
    after = _jl(task / "validation-runs.jsonl")
    expect(rc == 0 and "skipped 1 superseded (A)" in out, f"promote_leaves_fresh: rc/out ({rc}, {out!r}, {err!r})")
    expect([r["case"] for r in after[len(before):]] == ["B"], "promote_leaves_fresh: only B appended")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    ent = _flat_entries(status)
    a = ent.get("A") or {}
    expect(a.get("state") == "fresh" and a.get("last_outcome") == "PASS", f"promote_leaves_fresh: A fresh PASS ({a})")
    print("promote_leaves_fresh ... ok")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "sorted-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S01", cmd="echo ok; exit 0", evidence=""))
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    base = {"case": "S01", "artifact": "x", "exit_code": 0, "duration_s": 1, "commit": head}
    with (task / "validation-runs.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({**base, "outcome": "PASS", "timestamp": "2026-09-29T23:16:08+00:00"}) + "\n")
        f.write(json.dumps({**base, "outcome": "FAIL", "timestamp": "2026-09-29T23:14:20+00:00"}) + "\n")
    rc, out, err = _run(repo, "build", str(task))
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    ent = _flat_entries(status)
    expect(rc == 0 and ent.get("S01", {}).get("last_outcome") == "PASS", f"committed_view_sorted ({ent.get('S01')}, {err!r})")
    print("committed_view_sorted ... ok")
    print("SUITE promote_order OK")


def test_promote_history() -> None:
    def mk(name: str, cmds: dict[str, tuple[str, str]]):
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / name
        body = "".join(
            _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=f'    deps: ["{dep}"]')
            for cid, (cmd, dep) in cmds.items()
        )
        _testset_with_cases(task, body)
        for _, dep in cmds.values():
            (repo / dep).write_text("v1\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "files")
        return repo, task

    # (1) pending FAIL on tree A, pending PASS on tree B -> FAIL kept as other-tree
    repo, task = mk("hist1", {"A": ("grep -q v3 a.txt", "a.txt")})
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "A")
    (repo / "a.txt").write_text("v3\n", encoding="utf-8")
    _run(repo, "run", str(task), "A")
    pend = _jl(task / "validation-pending.jsonl")
    expect([r["outcome"] for r in pend] == ["FAIL", "PASS"], f"promote_history: setup ({pend})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    runs = _jl(task / "validation-runs.jsonl")
    hist = _jl(task / "validation-pending-history.jsonl")
    expect(rc == 0 and [r["outcome"] for r in runs] == ["PASS"], f"promote_history: runs ({rc}, {out!r}, {err!r})")
    expect(len(hist) == 1 and hist[0]["outcome"] == "FAIL" and hist[0]["dropped_reason"] == "other-tree"
           and isinstance(hist[0]["dropped_at"], str)
           and all(hist[0].get(k) == v for k, v in pend[0].items()), f"promote_history: other-tree ({hist})")
    print("promote_history_other_tree ... ok")

    # (3) status / impact identical with and without the history file
    def snap() -> tuple:
        outs = []
        for _ in range(2):
            _, st, _ = _run(repo, "status", str(task))
            _, im, _ = _run(repo, "impact", str(task), "--target", "A")
            outs.append((st, im, (task / "validation-status.json").read_text(encoding="utf-8")))
        return tuple(outs)
    with_hist = snap()
    moved = task / "hist.moved"
    (task / "validation-pending-history.jsonl").rename(moved)
    without = snap()
    moved.rename(task / "validation-pending-history.jsonl")
    expect(with_hist[0] == with_hist[1] and without[0] == without[1], "promote_history: status/impact repeatable")
    expect(with_hist == without, "promote_history: history file does not change status/impact")
    print("promote_history_unread ... ok")

    # (2) superseded record kept; a second promote appends
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "hist2"
    def case(cid: str, dep: str) -> str:
        return _CASE_WITH_CMD_TMPL.format(cid=cid, cmd="echo ok; exit 0", evidence=f'    deps: ["{dep}"]')
    _testset_with_cases(task, case("A", "a.txt") + case("B", "b.txt"))
    for f in ("a.txt", "b.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "A")
    older = _jl(task / "validation-pending.jsonl")[0]
    _git(repo, "commit", "-qam", "a v2")
    _run(repo, "run", str(task), "A")
    (repo / "b.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "B")
    rc, out, err = _run(repo, "promote", str(task), "--target", "B")
    hist = _jl(task / "validation-pending-history.jsonl")
    expect(rc == 0 and len(hist) == 1 and hist[0]["case"] == "A" and hist[0]["dropped_reason"] == "superseded"
           and all(hist[0].get(k) == v for k, v in older.items()), f"promote_history: superseded ({rc}, {out!r}, {err!r}, {hist})")
    first = (task / "validation-pending-history.jsonl").read_text(encoding="utf-8")
    _git(repo, "commit", "-qam", "b v2")
    (repo / "b.txt").write_text("v3\n", encoding="utf-8")
    _run(repo, "run", str(task), "B")
    (repo / "b.txt").write_text("v4\n", encoding="utf-8")
    _run(repo, "run", str(task), "B")
    rc, out, err = _run(repo, "promote", str(task), "--target", "B")
    second = (task / "validation-pending-history.jsonl").read_text(encoding="utf-8")
    expect(rc == 0 and second.startswith(first) and len(second.splitlines()) > len(first.splitlines()),
           f"promote_history: second promote appends ({rc}, {out!r}, {err!r})")
    print("promote_history_superseded_append ... ok")

    # (4) nothing dropped -> no history file
    repo, task = mk("hist4", {"A": ("echo ok; exit 0", "a.txt")})
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0 and not (task / "validation-pending-history.jsonl").exists(), f"promote_history: none dropped ({rc}, {out!r}, {err!r})")
    print("promote_history_none_dropped ... ok")
    print("SUITE promote_history OK")


# =============================================================================
# `tier` suite (WP12: run --tier / --stale / --machine)
# =============================================================================

def test_tier() -> None:
    import importlib.util

    def chk(cond: bool, msg: str) -> None:
        if not cond:
            expect(False, msg)  # quiet on success (V23 pipes through tail)

    def mk(cids_cmds: list[tuple[str, str, str]], extra: dict | None = None) -> tuple[Path, Path]:
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "tier-task"
        ys = ""
        for cid, tier, cmd in cids_cmds:
            y = _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence="").replace("tier: smoke", f"tier: {tier}")
            for key, ins in (extra or {}).get(cid, {}).items():
                y = y.replace("    pass:", f"    {key}: {ins}\n    pass:")
            ys += y
        _testset_with_cases(task, ys)
        return repo, task

    def recs(task: Path) -> list[dict]:
        out = []
        for n in ("validation-runs.jsonl", "validation-pending.jsonl"):
            f = task / n
            if f.is_file():
                out += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        return out

    def rows(out: str) -> dict[str, list[str]]:
        lines = out.splitlines()
        i = lines.index("CASE TIER MACHINE RESULT SECS LOG")
        res: dict[str, list[str]] = {}
        for l in lines[i + 1:]:
            if l.startswith(("gate_ready=", "all selected cases", "no cases selected", "hint:")):
                break
            parts = l.split()
            res.setdefault(parts[0], []).append(parts[3])
        return res

    # tier_smoke_all_pass
    repo, task = mk([("S1", "smoke", "true"), ("S2", "smoke", "true"), ("F1", "full", "true")])
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    chk(rc == 0 and rows(out) == {"S1": ["PASS"], "S2": ["PASS"]}, f"tier_smoke_all_pass (rc={rc}, out={out!r}, err={err!r})")
    chk("gate_ready=" in out, "tier_smoke_all_pass prints gate_ready line")
    print("tier_smoke_all_pass ... ok")

    # tier_full_order: smoke first then full
    rc, out, err = _run(repo, "run", str(task), "--tier", "full")
    order = list(rows(out))
    chk(rc == 0 and order == ["S1", "S2", "F1"], f"tier_full_order ({order}, rc={rc}, err={err!r})")
    print("tier_full_order ... ok")

    # tier_all: smoke first, each case once; a default-1 smoke id gets 1 record
    repo2, task2 = mk([("S1", "smoke", "true"), ("F1", "full", "true")])
    rc, out, err = _run(repo2, "run", str(task2), "--tier", "all")
    n_s1 = sum(1 for r in recs(task2) if r["case"] == "S1")
    chk(rc == 0 and n_s1 == 1, f"tier_all (rc={rc}, S1 records={n_s1}, err={err!r})")
    print("tier_all ... ok")

    # tier_smoke_stops
    repo3, task3 = mk([("S1", "smoke", "false"), ("S2", "smoke", "true"), ("F1", "full", "true")])
    rc, out, err = _run(repo3, "run", str(task3), "--tier", "all")
    r = rows(out)
    chk(rc == 7 and r.get("S1", [""])[0] == "FAIL"
           and set(r.get("S2", [])) == {"SKIPPED"} and set(r.get("F1", [])) == {"SKIPPED"},
           f"tier_smoke_stops (rc={rc}, rows={r}, err={err!r})")
    chk({x["case"] for x in recs(task3)} == {"S1"}, "tier_smoke_stops: no records for skipped cases")
    print("tier_smoke_stops ... ok")

    # tier_full_stops_on_fail
    repo4, task4 = mk(
        [("S1", "smoke", "true"), ("F1", "full", "false"), ("F2", "full", "true"), ("F3", "full", "true")],
        {"F2": {"after": "[F1]"}},
    )
    rc, out, err = _run(repo4, "run", str(task4), "--tier", "full")
    r = rows(out)
    chk(rc == 7 and r.get("F1") == ["FAIL"] and r.get("F2") == ["SKIPPED"] and r.get("F3") == ["SKIPPED"],
           f"tier_full_stops_on_fail (rc={rc}, rows={r}, err={err!r})")
    chk({x["case"] for x in recs(task4)} <= {"S1", "F1"}, "tier_full_stops_on_fail: no records for F2/F3")
    print("tier_full_stops_on_fail ... ok")

    # tier_full_continues_on_inconclusive
    repo5, task5 = mk(
        [("S1", "smoke", "true"), ("F1", "full", "true"), ("F2", "full", "true")],
        {"F1": {"evidence_required": '[{pattern: "NOPE_NOT_PRESENT", why: "test"}]'}},
    )
    rc, out, err = _run(repo5, "run", str(task5), "--tier", "full")
    r = rows(out)
    chk(rc == 7 and r.get("F1") == ["INCONCLUSIVE"] and r.get("F2") == ["PASS"],
           f"tier_full_continues_on_inconclusive (rc={rc}, rows={r}, err={err!r})")
    print("tier_full_continues_on_inconclusive ... ok")

    # tier_record_fields
    rc, out, err = _run(repo, "run", str(task), "S1")
    allr = [x for x in recs(task) if x["case"] == "S1"]
    chk(rc == 0 and len(allr) >= 2 and set(allr[0]) == set(allr[-1]),
           f"tier_record_fields ({set(allr[0]) ^ set(allr[-1])})")
    print("tier_record_fields ... ok")

    # tier_tests_gate_sees_it
    gate_path = Path(__file__).resolve().parents[3] / ".claude" / "hooks" / "implement-tests-gate.py"
    spec = importlib.util.spec_from_file_location("implement_tests_gate", gate_path)
    gmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gmod)
    latest = gmod._latest_records(str(task), None)
    chk(latest.get("S1") == "PASS" and latest.get("F1") == "PASS", f"tier_tests_gate_sees_it ({latest})")
    print("tier_tests_gate_sees_it ... ok")

    # tier_stale
    repo5, task5 = mk(
        [("A1", "smoke", "true"), ("A2", "smoke", "true")],
        {"A1": {"deps": '["a1dep/**"]'}},
    )
    (repo5 / "a1dep").mkdir()
    (repo5 / "a1dep" / "x.txt").write_text("v1\n", encoding="utf-8")
    _git(repo5, "add", "-A")
    _git(repo5, "commit", "-q", "-m", "fixture")
    rc, out, err = _run(repo5, "run", str(task5), "--tier", "smoke")
    chk(rc == 0, f"tier_stale: initial sweep (rc={rc}, out={out!r}, err={err!r})")
    _git(repo5, "add", "-A")
    _git(repo5, "commit", "-q", "-m", "sweep")
    (repo5 / "a1dep" / "x.txt").write_text("v2\n", encoding="utf-8")
    # uncommitted edit: impact snapshots the working tree (committed-stale cases are not "affected")
    rc, out, err = _run(repo5, "run", str(task5), "--stale")
    chk(rc == 0 and rows(out) == {"A1": ["PASS"]}, f"tier_stale (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo5, "run", str(task5), "--stale")
    chk(rc == 0 and "no cases selected" in out and "gate_ready" not in out, f"tier_stale_empty_is_ok (rc={rc}, out={out!r}, err={err!r})")
    print("tier_stale ... ok")

    # tier_machine_local
    repo6, task6 = mk(
        [("L1", "smoke", "true"), ("G1", "smoke", "true")], {"G1": {"machine": "gpu"}},
    )
    rc, out, err = _run(repo6, "run", str(task6), "--tier", "smoke", "--machine", "local")
    chk(rc == 0 and rows(out) == {"L1": ["PASS"]}, f"tier_machine_local (rc={rc}, out={out!r}, err={err!r})")
    print("tier_machine_local ... ok")

    # tier_smoke_red_refused: smoke case never run (filtered out) -> full case refused rc 4, loop stops
    repo7, task7 = mk(
        [("S1", "smoke", "true"), ("F1", "full", "true"), ("F2", "full", "true")], {"S1": {"machine": "gpu"}},
    )
    rc, out, err = _run(repo7, "run", str(task7), "--tier", "full", "--machine", "local")
    r = rows(out)
    chk(rc == 7 and r.get("F1") == ["REFUSED(4)"] and r.get("F2") == ["SKIPPED"]
        and "hint: a tier0 case is not fresh PASS; run --tier tier0 first" in out
        and not recs(task7), f"tier_smoke_red_refused (rc={rc}, rows={r}, out={out!r}, err={err!r})")
    print("tier_smoke_red_refused ... ok")
    print("tier-tiers hint ok")

    # tier_skip_fresh: --tier sweeps skip cases already fresh PASS (R13)
    def n_s1(t: Path) -> int:
        return sum(1 for x in recs(t) if x["case"] == "S1")

    r_, t_ = mk([("S1", "smoke", "true")])
    for _ in range(2):
        _run(r_, "run", str(t_), "S1")
    n0 = len(recs(t_))
    rc, out, err = _run(r_, "run", str(t_), "--tier", "smoke")
    chk(rc == 0 and rows(out) == {"S1": ["FRESH"]} and "SKIP-FRESH S1 passes=2" in out and len(recs(t_)) == n0,
        f"tier_skip_fresh smoke_2pass (rc={rc}, out={out!r}, err={err!r})")

    r_, t_ = mk([("S1", "smoke", "true")])
    _run(r_, "run", str(t_), "S1")
    rc, out, err = _run(r_, "run", str(t_), "--tier", "smoke")
    chk(rc == 0 and rows(out) == {"S1": ["FRESH"]} and len(recs(t_)) == 1,
        f"tier_skip_fresh smoke_1pass (rc={rc}, out={out!r}, err={err!r})")

    r_, t_ = mk([("S1", "smoke", "true"), ("F1", "full", "true")])
    _run(r_, "run", str(t_), "S1")
    _run(r_, "run", str(t_), "S1")
    _run(r_, "run", str(t_), "F1")
    n0 = len(recs(t_))
    rc, out, err = _run(r_, "run", str(t_), "--tier", "full")
    chk(rc == 0 and rows(out) == {"S1": ["FRESH"], "F1": ["FRESH"]} and len(recs(t_)) == n0,
        f"tier_skip_fresh full_1pass (rc={rc}, out={out!r}, err={err!r})")

    r_, t_ = mk([("S1", "smoke", "true")], {"S1": {"deps": '["a.txt"]'}})
    (r_ / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(r_, "add", "-A")
    _git(r_, "commit", "-q", "-m", "a")
    for _ in range(2):
        _run(r_, "run", str(t_), "S1")
    _git(r_, "add", "-A")
    _git(r_, "commit", "-q", "-m", "runs")
    (r_ / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(r_, "run", str(t_), "--tier", "smoke")
    chk(rc == 0 and rows(out) == {"S1": ["PASS"]}, f"tier_skip_fresh tree_changed (rc={rc}, out={out!r}, err={err!r})")

    r_, t_ = mk([("S1", "smoke", "true"), ("F1", "full", "true")])
    _run(r_, "run", str(t_), "S1")
    rc, out, err = _run(r_, "run", str(t_), "--tier", "all")
    chk(rc == 0 and rows(out).get("S1") == ["FRESH"] and n_s1(t_) == 1,
        f"tier_skip_fresh all_1pass (rc={rc}, rows={rows(out)}, S1 recs={n_s1(t_)}, err={err!r})")

    r_, t_ = mk([("S1", "smoke", "true")])
    _run(r_, "run", str(t_), "S1")
    _run(r_, "run", str(t_), "S1")
    rc, out, err = _run(r_, "run", str(t_), "S1")
    chk(rc == 0 and "PASS" in out and n_s1(t_) == 3, f"tier_skip_fresh single_case (rc={rc}, out={out!r}, err={err!r})")
    print("tier_skip_fresh ... ok")

    # tier_usage
    rc, out, err = _run(repo, "run", str(task))
    chk(rc == 1, f"tier_usage: neither id nor flags (rc={rc})")
    rc, out, err = _run(repo, "run", str(task), "S1", "--tier", "smoke")
    chk(rc == 1, f"tier_usage: id with --tier (rc={rc})")
    n_before = len(recs(task))
    rc, out, err = _run(repo, "run", str(task), "S1", "--machine", "local")
    chk(rc == 1 and "usage:" in err and "S1" not in out and len(recs(task)) == n_before,
        f"tier_usage: id with --machine (rc={rc}, out={out!r}, err={err!r})")
    print("tier_usage ... ok")
    print("SUITE tier OK")


# =============================================================================
# `tiers` suite (tier0/tier1/tier2 ladder: new names written, legacy smoke/full read)
# =============================================================================

def _tier_case(cid: str, tier: str | None, kind: str = "light", cmd: str = "echo ok; exit 0",
               deps: list | None = None) -> str:
    """One testset case. tier=None drops the `tier:` line; kind: light | est3 | est20 | perf | heavy (cost: heavy)."""
    ev = []
    if deps:
        ev.append(f"    deps: {json.dumps(deps)}")
    if kind == "heavy":
        ev.append("    cost: heavy")
    y = _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence="\n".join(ev))
    y = y.replace("    tier: smoke\n", "" if tier is None else f"    tier: {tier}\n")
    if kind in ("est3", "est20"):
        y = y.replace("est_min: 1", f"est_min: {kind[3:]}")
    elif kind == "perf":
        y = y.replace("harness/unit/" + cid, "suite/perf/" + cid)
    return y


def _legacy_names(obj: object, where: str = "$") -> list[str]:
    """Paths of every `smoke` key and every `tier: smoke|full` value inside a JSON-like object.

    A `case_def` value is skipped: it is the verbatim testset case snapshot (integrity compares it to the
    testset), and a testset keeps its legacy tier names (RT-8)."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "case_def":
                continue
            if k == "smoke" or (k == "tier" and v in ("smoke", "full")):
                bad.append(f"{where}.{k}={v!r}")
            bad += _legacy_names(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += _legacy_names(v, f"{where}[{i}]")
    return bad


def _tier_table(out: str) -> list[tuple[str, str, str]]:
    """(case, tier column, result) of the sweep table, in print order."""
    lines = out.splitlines()
    i = lines.index("CASE TIER MACHINE RESULT SECS LOG")
    res: list[tuple[str, str, str]] = []
    for l in lines[i + 1:]:
        if l.startswith(("gate_ready=", "all selected cases", "no cases selected", "hint:", "INFRA")):
            break
        parts = l.split()
        res.append((parts[0], parts[1], parts[3]))
    return res


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _summary_payload(repo: Path, task: Path) -> dict:
    rc, out, err = _run(repo, "summary", str(task))
    expect(rc == 0, f"tiers: summary exits 0 (rc={rc}, err={err!r})")
    line = next(l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY "))
    return json.loads(line[len("VALIDATION_SUMMARY "):])


def test_tiers() -> None:
    vs = _vs_module()

    def mk(cases_yaml: str) -> tuple[Path, Path]:
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "tiers-task"
        _testset_with_cases(task, cases_yaml)
        return repo, task

    def tier_run(repo: Path, task: Path, *flags: str) -> tuple[int, str, str]:
        return _run(repo, "run", str(task), *flags)

    # --- legacy-testset: legacy tier values / absent tier classify by the heavy rule at read ---------
    spec = [("S", "smoke", "light"), ("F3", "full", "est3"), ("F20", "full", "est20"),
            ("FP", "full", "perf"), ("FA", None, "light")]
    repo, task = mk("".join(_tier_case(c, t, k) for c, t, k in spec))
    cases = vs._load_testset(task)["cases"]
    got = {c["id"]: vs._case_tier(c) for c in cases}
    want = {"S": "tier0", "F3": "tier1", "F20": "tier2", "FP": "tier2", "FA": "tier1"}
    expect(got == want, f"tiers legacy-testset: classification (got: {got})")
    old_smoke = sum(1 for c in cases if c.get("tier") == "smoke")
    old_full = len(cases) - old_smoke
    expect(old_smoke == sum(1 for v in got.values() if v == "tier0")
           and old_full == sum(1 for v in got.values() if v in ("tier1", "tier2")),
           f"tiers legacy-testset: case count per old tier preserved (got: {got})")
    print("tiers legacy-testset ok")

    # --- write-names: only tier0/tier1/tier2 are written, in every artifact ---------------------------
    def cp(cid: str) -> str:
        return ("python -c \\\"import shutil; shutil.copy('.laiath/tasks/tiers-task/.validation-running.json', "
                f"'side_{cid}.json')\\\"")

    dep = ["src/**"]
    repo, task = mk(_tier_case("S", "smoke", cmd=cp("S"), deps=dep)
                    + _tier_case("F", "full", cmd=cp("F"), deps=dep)
                    + _tier_case("H", "full", "heavy", cmd=cp("H"), deps=dep))
    (repo / "src").mkdir()
    (repo / "src" / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "tiers fixture")
    rc, out, err = tier_run(repo, task, "--tier", "all")
    expect(rc == 0 and _tier_table(out) == [("S", "tier0", "PASS"), ("F", "tier1", "PASS"), ("H", "tier2", "PASS")],
           f"tiers write-names: sweep table (rc={rc}, out={out!r}, err={err!r})")
    for cid, tier in (("S", "tier0"), ("F", "tier1"), ("H", "tier2")):
        marker = json.loads((repo / f"side_{cid}.json").read_text(encoding="utf-8"))
        expect(marker["tier"] == tier and not _legacy_names(marker),
               f"tiers write-names: running marker of {cid} says {tier} (got: {marker})")
    runs = _jsonl(task / "validation-runs.jsonl")
    expect({r["case"]: r.get("tier") for r in runs} == {"S": "tier0", "F": "tier1", "H": "tier2"}
           and not any(_legacy_names(r) for r in runs), f"tiers write-names: run records (got: {runs})")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"tiers write-names: build (rc={rc}, err={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    ents = _flat_entries(status)
    expect({c: e["tier"] for c, e in ents.items()} == {"S": "tier0", "F": "tier1", "H": "tier2"}
           and not _legacy_names(status), f"tiers write-names: status entries (bad: {_legacy_names(status)})")
    # an uncommitted edit sends the next sweep to the pending file; its records and `verify` use the new names too
    (repo / "src" / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = tier_run(repo, task, "--tier", "all")
    expect(rc == 0, f"tiers write-names: pending sweep (rc={rc}, out={out!r}, err={err!r})")
    pend = _jsonl(task / "validation-pending.jsonl")
    expect(pend and all(r.get("tier") in ("tier0", "tier1", "tier2") for r in pend) and not any(_legacy_names(r) for r in pend),
           f"tiers write-names: pending records (got: {pend})")
    payload = _summary_payload(repo, task)
    expect({"tier0", "tier1", "tier2", "all", "rates", "verify"} <= set(payload)
           and set(payload["rates"]) == {"all", "prep", "tier0", "tier1", "tier2"}
           and set(payload["verify"]) == {"tier0", "tier1", "tier2", "all", "gate_ready"}
           and not _legacy_names(payload),
           f"tiers write-names: summary keys (got keys: {sorted(payload)}, verify: {payload.get('verify')}, "
           f"bad: {_legacy_names(payload)})")
    print("tiers write-names ok")

    # --- cli-select: --tier tier0 / tier1 / tier2 / all (declared new names) ---------------------------
    sel = _tier_case("A", "tier0") + _tier_case("C", "tier2", "heavy") + _tier_case("B", "tier1")
    repo, task = mk(sel)
    rc, out, err = tier_run(repo, task, "--tier", "tier0")
    expect(rc == 0 and _tier_table(out) == [("A", "tier0", "PASS")],
           f"tiers cli-select: tier0 only (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = tier_run(repo, task, "--tier", "tier1")
    tab = _tier_table(out)
    expect(rc == 0 and [r for r in tab if r[2] != "FRESH"] == [("B", "tier1", "PASS")] and all(r[0] in ("A", "B") for r in tab),
           f"tiers cli-select: tier1 after tier0 (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = tier_run(repo, task, "--tier", "tier2")
    tab = _tier_table(out)
    expect(rc == 0 and [r for r in tab if r[2] != "FRESH"] == [("C", "tier2", "PASS")] and all(r[0] in ("A", "C") for r in tab),
           f"tiers cli-select: tier2 after tier1 (rc={rc}, out={out!r}, err={err!r})")
    # tier0 never run: a plain --tier tier1/tier2 call refuses its own case (REFUSED(4), sweep exit 7); no prepend, and
    # the other heavy tier never runs (only --stale / --remaining prepend a not-fresh tier0 case)
    for flag, own, other in (("tier1", "B", "C"), ("tier2", "C", "B")):
        repo, task = mk(sel)
        rc, out, err = tier_run(repo, task, "--tier", flag)
        tab = _tier_table(out)
        ids = [r[0] for r in tab]
        ok = ids == [own] and tab[0][2] == "REFUSED(4)" and rc == 7
        expect(ok and other not in ids, f"tiers cli-select: {flag} on unrun tier0 (rc={rc}, out={out!r}, err={err!r})")
    repo, task = mk(sel)
    rc, out, err = tier_run(repo, task, "--tier", "all")
    expect(rc == 0 and _tier_table(out) == [("A", "tier0", "PASS"), ("B", "tier1", "PASS"), ("C", "tier2", "PASS")],
           f"tiers cli-select: all = tier0, tier1, then heavy last (rc={rc}, out={out!r}, err={err!r})")
    # a light tier2 case still runs after a heavy tier1 case, and never once a tier1 case ends INCONCLUSIVE (no stop)
    for b_cmd, b_res in (("echo ok; exit 0", "PASS"), ("exit 75", "INCONCLUSIVE")):
        repo, task = mk(_tier_case("A", "tier0") + _tier_case("C", "tier2") + _tier_case("B", "tier1", "heavy", cmd=b_cmd))
        rc, out, err = tier_run(repo, task, "--tier", "all")
        c_res = "PASS" if b_res == "PASS" else "SKIPPED"
        expect(_tier_table(out) == [("A", "tier0", "PASS"), ("B", "tier1", b_res), ("C", "tier2", c_res)]
               and (b_res == "PASS" or ("TIER-GATED C tier2: B tier1 INCONCLUSIVE" in out and rc == 7
                                        and {r["case"] for r in _jsonl(task / "validation-runs.jsonl")} == {"A", "B"})),
               f"tiers cli-select: tier2 gated on tier1 (B {b_res}) (rc={rc}, out={out!r}, err={err!r})")
    # --remaining (build 74's path): a tier1 FAIL-FINAL or INCONCLUSIVE row gates the never-run tier2 case too
    for b_cmd, b_res in (("exit 1", "FAIL-FINAL"), ("exit 75", "INCONCLUSIVE")):
        repo, task = mk(_tier_case("A", "tier0") + _tier_case("B", "tier1", cmd=b_cmd) + _tier_case("C", "tier2"))
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "remaining fixture")
        for cid in ("A", "B", "B") if b_res == "FAIL-FINAL" else ("A", "B"):
            _run(repo, "run", str(task), cid)
        rc, out, err = tier_run(repo, task, "--remaining")
        expect(_tier_table(out) == [("B", "tier1", b_res), ("C", "tier2", "SKIPPED")]
               and f"TIER-GATED C tier2: B tier1 {b_res}" in out and rc == 7
               and "C" not in {r["case"] for r in _jsonl(task / "validation-runs.jsonl")},
               f"tiers cli-select: --remaining tier2 gated on tier1 {b_res} (rc={rc}, out={out!r}, err={err!r})")
    print("tiers cli-select ok")

    # --- cli-legacy: --tier smoke == tier0, --tier full == all ---------------------------------------
    leg = _tier_case("S", "smoke") + _tier_case("H", "full", "heavy") + _tier_case("L", "full")
    tabs = {}
    for flag in ("smoke", "tier0", "full", "all"):
        repo, task = mk(leg)
        rc, out, err = tier_run(repo, task, "--tier", flag)
        expect(rc == 0, f"tiers cli-legacy: --tier {flag} exits 0 (rc={rc}, out={out!r}, err={err!r})")
        tabs[flag] = _tier_table(out)
    expect(tabs["smoke"] == tabs["tier0"] == [("S", "tier0", "PASS")], f"tiers cli-legacy: smoke == tier0 (got: {tabs})")
    expect(tabs["full"] == tabs["all"] == [("S", "tier0", "PASS"), ("L", "tier1", "PASS"), ("H", "tier2", "PASS")],
           f"tiers cli-legacy: full == all, same order (got: {tabs})")
    print("tiers cli-legacy ok")

    # --- tier0-red: a red tier0 case refuses every tier1/tier2 id, whatever spelling its tier has ----
    red = (_tier_case("S", "tier0", cmd="exit 1") + _tier_case("T1", "tier1") + _tier_case("T2", "tier2", "heavy")
           + _tier_case("LF", "full") + _tier_case("LH", "full", "heavy") + _tier_case("LA", None))
    repo, task = mk(red)
    rc, out, err = tier_run(repo, task, "S")
    expect(rc == 0 and any(l.startswith("S FAIL") for l in out.splitlines()), f"tiers tier0-red: S FAIL (rc={rc}, out={out!r}, err={err!r})")
    for cid in ("T1", "T2", "LF", "LH", "LA"):
        rc, out, err = tier_run(repo, task, cid)
        expect(rc == 4 and "tier0-red:" in err and "tier0 must be green first" in err,
               f"tiers tier0-red: {cid} refused (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = tier_run(repo, task, "--tier", "tier2")
    expect(rc == 7 and _tier_table(out) == [("T2", "tier2", "REFUSED(4)"), ("LH", "tier2", "SKIPPED")]
           and "hint: a tier0 case is not fresh PASS; run --tier tier0 first" in out,
           f"tiers tier0-red: --tier tier2 refused (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = tier_run(repo, task, "--tier", "tier1")
    tab = _tier_table(out)
    expect(rc == 7 and tab[0][2] == "REFUSED(4)" and all(r[2] in ("REFUSED(4)", "SKIPPED") for r in tab),
           f"tiers tier0-red: --tier tier1 refused (rc={rc}, out={out!r})")
    expect({r["case"] for r in _jsonl(task / "validation-runs.jsonl")} == {"S"},
           "tiers tier0-red: no record for a refused case")
    print("tiers tier0-red ok")

    # --- legacy-status: an old-format status file (smoke: true / tier: full) summarises like the new tool --
    repo, task = mk(_tier_case("S", "smoke") + _tier_case("F", "full") + _tier_case("H", "full", "heavy"))
    for cid in ("S", "F"):
        rc, out, err = tier_run(repo, task, cid)
        expect(rc == 0 and f"{cid} PASS" in out, f"tiers legacy-status: run {cid} (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"tiers legacy-status: build (rc={rc}, err={err!r})")
    new_payload = _summary_payload(repo, task)
    sp = task / "validation-status.json"
    status = json.loads(sp.read_text(encoding="utf-8"))
    ents = list(_flat_entries(status).values())
    for e in ents:
        e["smoke"] = e["tier"] == "tier0"
        e["tier"] = "smoke" if e["smoke"] else "full"
    n_smoke = sum(1 for e in ents if e["smoke"])
    sp.write_text(json.dumps(status), encoding="utf-8")
    old_payload = _summary_payload(repo, task)
    for key in ("tier0", "tier1", "tier2", "all", "rates"):
        expect(old_payload[key] == new_payload[key],
               f"tiers legacy-status: {key} equal (old: {old_payload[key]}, new: {new_payload[key]})")
    expect(old_payload["tier0"]["total"] == n_smoke == 1 and old_payload["all"]["total"] == len(ents) == 3
           and old_payload["tier1"]["total"] + old_payload["tier2"]["total"] == len(ents) - n_smoke
           and old_payload["tier2"]["total"] == 1,
           f"tiers legacy-status: totals tier0 == old smoke, all == old full, tier1+tier2 == non-smoke (got: {old_payload})")
    print("tiers legacy-status ok")

    # --- impact-tier2: a heavy case is deferred with the tier2 line ----------------------------------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "tiers-task"
    _testset_with_cases(
        task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]')
        + _perf_case("P", "a.txt") + _perf_case("Q", "a.txt").replace("tier: full", "tier: tier2"))
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    with (task / "validation-runs.jsonl").open("w", encoding="utf-8") as f:
        for cid in ("S", "P", "Q"):
            f.write(json.dumps({"case": cid, "artifact": "x", "exit_code": 0, "duration_s": 1, "outcome": "PASS",
                                "commit": head, "timestamp": "2026-09-29T23:16:08+00:00"}) + "\n")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["to_run"] == ["S"] and sorted(imp["deferred"]) == ["P", "Q"],
           f"tiers impact-tier2: heavy cases deferred (rc={rc}, {imp}, {err!r})")
    for cid in ("P", "Q"):
        line = f"deferred: {cid} (tier2; runs in the final sweep: run {task} --tier tier2)"
        expect(line in out.splitlines(), f"tiers impact-tier2: line for {cid} (out={out!r})")
    expect("heavy; runs in the final full sweep" not in out, f"tiers impact-tier2: old wording gone (out={out!r})")
    print("tiers impact-tier2 ok")
    print("SUITE tiers OK")


# =============================================================================
# `probe` / `probe_refusal` / `at_base` suites (R2b/R2c, newtest7)
# =============================================================================

_SKIP_LINES = ("    probe: skip\n", '    probe_reason: "unit-test fixture, no box"\n')


def _no_skip(case_yaml: str) -> str:
    for ln in _SKIP_LINES:
        case_yaml = case_yaml.replace(ln, "")
    return case_yaml


def _fake_box(root: Path, with_openssl: bool) -> str:
    """PATH prefix with stub python3/cargo/pkg-config; pkg-config fails for openssl unless with_openssl."""
    d = root / "fakebin"
    d.mkdir(exist_ok=True)
    pc = '[ "$1" = "--exists" ] || exit 1\n' + ("" if with_openssl else '[ "$2" = openssl ] && exit 1\n') + "exit 0"
    for name, body in (("python3", "exit 0"), ("cargo", "exit 0"), ("pkg-config", pc)):
        f = d / name
        f.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        f.chmod(0o755)
    return str(d) + os.pathsep + os.environ["PATH"]


def _probe_script_run(path_env: str, *sargs: str, env: dict | None = None) -> str:
    e = os.environ.copy()
    e["PATH"] = path_env
    e.update(env or {})
    script = (HERE / ".." / "gpu_env_probe.sh").resolve().as_posix()
    tmp = _mkdtemp(prefix="probe-cwd-")
    p = subprocess.run(["bash", "-c", 'sh "$0" "$@"', script, *sargs], cwd=tmp, env=e,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.stdout


def test_probe() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402

    root = Path(_mkdtemp(prefix="probe-"))
    path_no = _fake_box(root, with_openssl=False)
    existing = root / "model.bin"
    existing.write_text("x", encoding="utf-8")
    nope = (root / "nope").as_posix()

    # matrix: every check ok/fail parsed
    out = _probe_script_run(path_no, "--lib", "zlib", "--lib", "openssl", "--model", existing.as_posix(),
                            "--model", nope, "--env", "PROBE_HAVE", "--env", "PROBE_MISSING",
                            env={"PROBE_HAVE": "1"})
    sargs = [("--lib", "zlib"), ("--lib", "openssl"), ("--model", existing.as_posix()),
             ("--model", nope), ("--env", "PROBE_HAVE"), ("--env", "PROBE_MISSING")]
    checks = {c["check"]: c["ok"] for c in vs._parse_probe(out, sargs, {})}
    want = {"python3": True, "cargo": True, "cargo-fetch": True, "pkg-config zlib": True, "pkg-config openssl": False,
            f"model {existing.as_posix()}": True, f"model {nope}": False,
            "env PROBE_HAVE": True, "env PROBE_MISSING": False}
    expect(checks == want, f"probe: matrix (got {checks})")

    # a missing PROBE line counts as fail
    miss = vs._parse_probe("PROBE python3 ok x\n", [("--lib", "openssl")], {})
    expect(miss[0]["ok"] and all(not c["ok"] for c in miss[1:]), f"probe: missing line = fail ({miss})")

    # a model path with spaces parses (no false "no PROBE line" -> false refusal)
    spaced = (root / "My Model").as_posix()
    Path(spaced).write_text("x", encoding="utf-8")
    sp_out = _probe_script_run(path_no, "--model", spaced)
    sp = {c["check"]: c["ok"] for c in vs._parse_probe(sp_out, [("--model", spaced)], {})}
    expect(sp.get(f"model {spaced}") is True, f"probe_model_path_with_spaces (got {sp})")

    # infra: no GPU exec -> ok:false detail infra:<reason>
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "probe-task"
    _testset_with_cases(task, _no_skip(_GPU_CASE_TMPL.format(cid="P1", cmd="echo $LAIATH_PROBE_NEEDED", evidence="")))
    rc, out_, err = _run(repo, "probe", str(task))
    rec = json.loads((task / "probe.json").read_text(encoding="utf-8"))
    expect(rc == 6 and rec["checks"] and all(not c["ok"] and c["detail"] == "infra:no-gpu-exec" for c in rec["checks"]),
           f"probe: infra recorded (rc={rc}, {rec})")

    # CLI with local exec + fake box: env var unset -> fail, set -> ok; writes probe.json, never the runs file
    rc, out_, err = _run(repo, "probe", str(task), env_extra={"LAIATH_GPU_EXEC": "local", "PATH": path_no})
    rec = json.loads((task / "probe.json").read_text(encoding="utf-8"))
    bad = [c["check"] for c in rec["checks"] if not c["ok"]]
    expect(rc == 6 and bad == ["env LAIATH_PROBE_NEEDED"], f"probe: cli fail (rc={rc}, bad={bad}, err={err!r})")
    expect(not (task / "validation-runs.jsonl").exists(), "probe: never writes validation-runs.jsonl")
    rc, out_, err = _run(repo, "probe", str(task),
                         env_extra={"LAIATH_GPU_EXEC": "local", "PATH": path_no, "LAIATH_PROBE_NEEDED": "1"})
    expect(rc == 0, f"probe: cli clean (rc={rc}, out={out_!r}, err={err!r})")

    # safety: shipped command is the probe script and runs no build/test/driver
    repo_root = SCRIPT.parent.parent.parent
    cmd = vs._probe_command(repo_root, [("--lib", "openssl")])
    expect("gpu_env_probe.sh" in cmd and not any(b in cmd for b in ("cargo build", "cargo test", "scenarios/")),
           "probe: safety row (no build/test/driver shipped)")

    # probe transport: gzip+base64 round trip yields the LF-only script; target triple per platform/exec
    import base64 as _b64, gzip as _gz, re as _re
    _m = _re.search(r"echo (\S+) \| base64 -d \| gzip -dc", cmd)
    expect(bool(_m), "probe: command pipes base64 through gzip -dc")
    _dec = _gz.decompress(_b64.b64decode(_m.group(1)))
    _src = (SCRIPT.parent / "gpu_env_probe.sh").read_bytes().replace(b"\r\n", b"\n")
    expect(_dec == _src and b"\r" not in _dec, "probe: gzip round trip is CRLF-free and identical to script")
    _old = (sys.platform, os.environ.get("LAIATH_GPU_EXEC"))
    _lin, _win = "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"
    try:
        for _plat, _ex, _want in (("win32", "local", _win), ("win32", "ssh gpubox", _lin), ("linux", "local", _lin)):
            sys.platform = _plat
            os.environ["LAIATH_GPU_EXEC"] = _ex
            expect(vs._probe_tree_target() == _want, f"probe_tree_target {_plat}/{_ex} -> {_want}")
            # a remote box that reports Windows (Git Bash uname) reads the msvc tree whatever the exec wrapper is
            expect(vs._probe_tree_target("windows") == _win, f"probe_tree_target {_plat}/{_ex} box windows -> {_win}")
    finally:
        sys.platform = _old[0]
        if _old[1] is None:
            os.environ.pop("LAIATH_GPU_EXEC", None)
        else:
            os.environ["LAIATH_GPU_EXEC"] = _old[1]

    for _u, _os in (("MINGW64_NT-10.0-26100", "windows"), ("MSYS_NT-10.0", "windows"), ("Linux", "linux"),
                    ("unknown", None)):
        expect(vs._probe_box_os(f"PROBE python ok python\nPROBE host:os ok {_u}\n") == _os, f"probe_box_os {_u}")
    expect(vs._probe_box_os("PROBE python ok python\n") is None, "probe_box_os absent line -> None")
    expect(vs._probe_box_os(_probe_script_run(path_no)) in ("windows", "linux"),
           "probe script emits a host:os line")

    # replay newtest7: laiath-api dev tree (openssl-sys) on a box without openssl
    tree = (HERE / "fixtures" / "newtest7" / "probe" / "cargo-tree-laiath-api.txt").read_text(encoding="utf-8")
    libs = {lib: f"{sc} via laiath-api" for sc, lib in vs._sys_libs_from_tree(tree)}
    sargs = vs._probe_script_args({"cases": []}, libs)
    old_path = os.environ["PATH"]
    os.environ["PATH"] = path_no
    try:
        _rc, out_ = vs._run_gpu_exec("local", vs._probe_command(repo_root, sargs), root)
    finally:
        os.environ["PATH"] = old_path
    got = {c["check"]: c for c in vs._parse_probe(out_, sargs, libs)}
    pk = got.get("pkg-config openssl", {})
    caught = int(pk.get("ok") is False and pk.get("detail") == "(openssl-sys via laiath-api)")
    mismatch = sum(1 for k, c in got.items() if k.startswith("pkg-config") and k != "pkg-config openssl" and not c["ok"])
    print(f"REPLAY newtest7-probe caught={caught} mismatch={mismatch}")
    expect(caught == 1 and mismatch == 0, "probe: newtest7 replay")

    # A wrapper call past 8192 chars (Git Bash cuts a `-c` string there): the quoted arg reaches the wrapper whole.
    long_arg = "sh -c 'echo " + "A" * 9000 + "' x"
    rc_l, out_l = vs._run_gpu_exec("printf %s", long_arg, root)
    expect(rc_l == 0 and out_l == long_arg, f"probe: long exec arg intact (rc={rc_l}, len={len(out_l)})")

    # FIX1-A: real gpu_sync_bundle contract: LAIATH_CASE_CMD required, EXEC line gives remote cwd
    remote = root / "remote"
    (remote / "laiath").mkdir(parents=True)
    cwdlog = root / "cargo-cwd.log"
    rb = root / "realbin"
    rb.mkdir()
    for name, body in (("python3", "exit 0"), ("pkg-config", "exit 0"), ("cargo", f'pwd >> "{cwdlog.as_posix()}"; exit 0')):
        f = rb / name
        f.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        f.chmod(0o755)
    sync = root / "real_sync.sh"
    sync.write_text('#!/bin/bash\n: "${LAIATH_CASE_CMD:?}"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n'
                    f'echo "EXEC cd {remote.as_posix()}/laiath && $LAIATH_CASE_CMD"\n', encoding="utf-8")
    rrepo = _init_repo()
    rtask = rrepo / ".laiath" / "tasks" / "real-sync"
    _testset_with_cases(rtask, _no_skip(_GPU_CASE_TMPL.format(cid="R1", cmd="exit 0", evidence="")))
    rc, out_, err = _run(rrepo, "probe", str(rtask), env_extra={
        "LAIATH_GPU_EXEC": "local", "PATH": str(rb) + os.pathsep + os.environ["PATH"],
        "LAIATH_GPU_SYNC": f"bash {sync.as_posix()}"})
    expect(rc == 0, f"probe_real_sync_contract: rc (rc={rc}, out={out_!r}, err={err!r})")
    expect(cwdlog.is_file() and "/remote/laiath" in cwdlog.read_text(encoding="utf-8").replace("\\", "/"),
           "probe_real_sync_contract: cargo ran in <remote>/laiath")

    # A staged tracked edit: the probe syncs a snapshot commit of the working tree (parent HEAD, edit in its tree),
    # never HEAD (remote_test --sync refuses HEAD on a dirty shipped tree; 12-05-qwen4-35b-a3b-s1-quality
    # probe infra:sync-failed); a refusing sync's own stderr line reaches the probe output and log.
    def _g(*a: str) -> str:
        return subprocess.run(["git", "-C", str(rrepo), *a], check=True, capture_output=True, text=True).stdout.strip()

    (rrepo / "workloads").mkdir(exist_ok=True)
    (rrepo / "workloads" / "me.py").write_text("a\n", encoding="utf-8")
    _g("add", "workloads/me.py")
    _g("commit", "-qm", "me")
    head_sha = _g("rev-parse", "HEAD")
    (rrepo / "workloads" / "me.py").write_text("staged\n", encoding="utf-8")
    _g("add", "workloads/me.py")
    seen = root / "sync-commit.txt"
    sync2 = root / "rec_sync.sh"
    sync2.write_text('#!/bin/bash\n: "${LAIATH_CASE_CMD:?}"\n'
                     f'echo "$LAIATH_SYNC_COMMIT" > "{seen.as_posix()}"\n'
                     'echo "SYNCED $LAIATH_SYNC_COMMIT"\n'
                     f'echo "EXEC cd {remote.as_posix()}/laiath && $LAIATH_CASE_CMD"\n', encoding="utf-8")
    rc, out_, err = _run(rrepo, "probe", str(rtask), env_extra={
        "LAIATH_GPU_EXEC": "local", "PATH": str(rb) + os.pathsep + os.environ["PATH"],
        "LAIATH_GPU_SYNC": f"bash {sync2.as_posix()}"})
    snap = seen.read_text(encoding="utf-8").strip() if seen.is_file() else ""
    expect(rc == 0 and snap and snap != head_sha and _g("rev-parse", f"{snap}^") == head_sha
           and _g("show", f"{snap}:workloads/me.py") == "staged",
           f"probe_dirty_tree_syncs_snapshot (rc={rc}, snap={snap!r}, head={head_sha}, err={err!r})")
    sync3 = root / "refuse_sync.sh"
    sync3.write_text('#!/bin/bash\necho "remote_test: tree-dirty: workloads/me.py differs" >&2\nexit 1\n',
                     encoding="utf-8")
    rc, out_, err = _run(rrepo, "probe", str(rtask), env_extra={
        "LAIATH_GPU_EXEC": "local", "PATH": str(rb) + os.pathsep + os.environ["PATH"],
        "LAIATH_GPU_SYNC": f"bash {sync3.as_posix()}"})
    expect(rc == 6 and "infra:sync-failed" in out_ and "tree-dirty: workloads/me.py" in out_,
           f"probe_sync_failed_prints_reason (rc={rc}, out={out_!r}, err={err!r})")
    _g("reset", "-q", "HEAD", "--", "workloads/me.py")
    (rrepo / "workloads" / "me.py").write_text("a\n", encoding="utf-8")

    # FIX1-B: defaulted expansions are not required env
    sa = vs._probe_script_args({"cases": [{"run": {"cmd": "echo ${LAIATH_OPT:-x} ${LAIATH_O2-y} ${LAIATH_O3:=z} ${LAIATH_O4=w} ${LAIATH_REQ} $LAIATH_BARE"}}]}, {})
    expect(sa == [("--env", "LAIATH_REQ"), ("--env", "LAIATH_BARE")], f"probe_defaulted_env_not_required ({sa})")

    # FIX1-C: failing cargo tree fails closed
    fb = root / "failbin"
    fb.mkdir()
    f = fb / "cargo"
    f.write_text("#!/bin/sh\nexit 101\n", encoding="utf-8")
    f.chmod(0o755)
    ftree = _mkdtemp(prefix="probe-tree-")
    (Path(ftree) / "laiath").mkdir()
    old_path = os.environ["PATH"]
    os.environ["PATH"] = str(fb) + os.pathsep + old_path
    try:
        tf: list = []
        vs._probe_libs({"cases": [{"run": {"cmd": "cargo test -p foo-crate"}}]}, Path(ftree), tf)
        tl: list = []  # a machine: local case never runs on the GPU box: its crate is not in the box probe
        vs._probe_libs({"cases": [{"machine": "local", "run": {"cmd": "cargo test -p local-crate"}}]}, Path(ftree), tl)
    finally:
        os.environ["PATH"] = old_path
    expect(tf and tf[0]["check"] == "sys-tree foo-crate" and tf[0]["ok"] is False and "rc=101" in tf[0]["detail"],
           f"probe_cargo_tree_failure_fails_closed ({tf})")
    expect(tl == [], f"probe_local_case_crate_skipped ({tl})")
    print("SUITE probe_fix1 OK")
    print("SUITE probe OK")


def _py_shim(d: Path, name: str, body: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    f.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    f.chmod(0o755)


def _real_py_shim(d: Path, name: str) -> None:
    """A shim named `name` that runs this very interpreter (PATH-independent)."""
    _py_shim(d, name, f'exec "{Path(sys.executable).as_posix()}" "$@"')


def _sh_only_path(*front: Path) -> str:
    """PATH = the given dirs, then only the dirs of the sh utilities the probe needs (no host python dir)."""
    dirs = [str(p) for p in front]
    for tool in ("bash", "sh", "printenv", "sed", "tail"):
        w = shutil.which(tool)
        if w and str(Path(w).parent) not in dirs:
            dirs.append(str(Path(w).parent))
    return os.pathsep.join(dirs)


def _sh_run(path_env: str, argv: list[str]) -> str:
    """`bash -c 'sh "$0" "$@"' <argv...>` with PATH=path_env (bash located before PATH is trimmed); stdout."""
    e = os.environ.copy()
    e["PATH"] = path_env
    p = subprocess.run([shutil.which("bash") or "bash", "-c", 'sh "$0" "$@"', *argv],
                       cwd=_mkdtemp(prefix="probe-cwd-"), env=e,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return p.stdout


def test_probe_py() -> None:
    """R4 (V06/V10): `py:` report lines, interpreter pick, Windows driver paths; report-only never gates."""
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402
    import validation_lint as vl  # noqa: E402

    real_repo = SCRIPT.parent.parent.parent
    script = (HERE / ".." / "gpu_env_probe.sh").resolve().as_posix()
    root = Path(_mkdtemp(prefix="probe-py-"))

    def gpu_case(cid: str, cmd: str) -> dict:
        return {"id": cid, "provenance": {"pid": f"harness/unit/{cid}"}, "machine": "gpu", "run": {"cmd": cmd}}

    # runner-pytest-imports: the perf runner's --test file reaches pytest/requests; stdlib and tracked modules excluded
    perf_cmd = ("python .laiath/scripts/perf_vs_base.py --profile p --test "
                "workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep --points a --key K")
    task0 = root / "task0"
    task0.mkdir()
    sa = vs._probe_script_args({"cases": [gpu_case("K", perf_cmd)]}, {}, task0, real_repo)
    py_args = [v for k, v in sa if k == "--py"]
    expect(("--py", "pytest") in sa and ("--py", "requests") in sa, f"probe-py runner-pytest-imports ({py_args})")
    bad = [m for m in py_args if m in ("json", "os", "sys", "pathlib", "server_echo", "resolve_ci_profile", "quality_capture")]
    expect(not bad, f"probe-py runner-pytest-imports: no stdlib / tracked module ({bad})")
    print("probe-py runner-pytest-imports ok")

    # windows-driver-path + -m + repo-local exclusion (tmp git repo tracks helpers_loc.py and localpkg/)
    repo = _init_repo()
    (repo / "helpers_loc.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "localpkg").mkdir()
    (repo / "localpkg" / "__init__.py").write_text("", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "py")
    task = repo / ".laiath" / "tasks" / "py-task"
    (task / "scenarios").mkdir(parents=True)
    (task / "scenarios" / "drv.py").write_text(
        "import json\nimport wdp_thirdparty_mod\nimport helpers_loc\nfrom localpkg import y\nfrom wdp_from_mod.sub import z\n"
        "    import indented_not_counted\n", encoding="utf-8")
    cmd_w = "python scenarios\\drv.py && python3 -m wdp_m_mod"
    got = vs._probe_py_modules({"cases": [gpu_case("W", cmd_w)]}, task, repo)
    expect(got == ["wdp_from_mod", "wdp_m_mod", "wdp_thirdparty_mod"], f"probe-py windows-driver-path ({got})")
    print("probe-py windows-driver-path ok")
    expect(vs._probe_py_modules({"cases": [gpu_case("W", cmd_w)]}, None, repo) == [], "probe-py: no task dir -> no modules")

    # _parse_probe maps py: lines into the report list only; checks never hold a py: entry
    rep: list = []
    pp = ("PROBE python3 ok /x\nPROBE cargo ok c\nPROBE cargo-fetch ok f\n"
          "PROBE py:requests missing import requests failed\nPROBE py:json ok import\n")
    chk = vs._parse_probe(pp, [("--py", "requests"), ("--py", "json"), ("--py", "nolinemod")], {}, "python3", rep)
    expect([c["check"] for c in chk] == ["python3", "cargo", "cargo-fetch"] and all(c["ok"] for c in chk),
           f"probe-py _parse_probe: checks hold no py: ({chk})")
    expect([(r["check"], r["ok"]) for r in rep] == [("py:requests", False), ("py:json", True), ("py:nolinemod", False)],
           f"probe-py _parse_probe maps py:requests missing ({rep})")
    expect(vs._parse_probe("", [], {}, "python")[0]["check"] == "python", "probe-py _parse_probe: python name")
    expect(vs._parse_probe("", [], {})[0]["check"] == "python3", "probe-py _parse_probe: 3-arg call keeps python3")

    # the script itself: json imports, no_such_mod_x does not (ok line first, then missing)
    shims = root / "real-python3"
    _real_py_shim(shims, "python3")
    out = _sh_run(_sh_only_path(shims), [script, "--py", "json", "--py", "no_such_mod_x"])
    lines = [ln.strip() for ln in out.splitlines()]
    i_ok = next((i for i, ln in enumerate(lines) if ln.startswith("PROBE py:json ok")), -1)
    i_miss = next((i for i, ln in enumerate(lines) if ln.startswith("PROBE py:no_such_mod_x missing")), -1)
    expect(0 <= i_ok < i_miss, f"probe-py script: py:json ok then py:no_such_mod_x missing ({out!r})")

    # interp-either: only a `python` shim, then only a `python3` shim: both work
    for name in ("python", "python3"):
        d = root / f"only-{name}"
        _real_py_shim(d, name)
        o = _sh_run(_sh_only_path(d), [script, "--py", "json"])
        expect("PROBE python ok" in o and "PROBE py:json ok" in o, f"probe-py interp-either only {name} ({o!r})")
    print("probe-py interp-either ok")

    # portable-form-skips-stub: python3 shim exits 49 (Store-stub style), a working `python` shim
    d = root / "stub-python3"
    _py_shim(d, "python3", "exit 49")
    _real_py_shim(d, "python")
    path_stub = _sh_only_path(d)
    e = os.environ.copy()
    e["PATH"] = path_stub
    pr = subprocess.run([shutil.which("bash") or "bash", "-c", 'sh -c "$0"', f"echo {vl.PY_PORTABLE}"],
                        env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    expect(pr.stdout.strip() == "python", f"probe-py portable-form-skips-stub: PY_PORTABLE -> {pr.stdout!r} {pr.stderr!r}")
    o = _sh_run(path_stub, [script, "--py", "json"])
    expect("PROBE python ok python\n" in o.replace("\r", "") and "PROBE py:json ok" in o,
           f"probe-py portable-form-skips-stub: probe ({o!r})")
    print("probe-py portable-form-skips-stub ok")

    # python3-check-kept: literal python3 gpu cmd -> python3 required; PY_PORTABLE-only / no cmd -> python
    lit = {"cases": [gpu_case("A", "python3 scenarios/x.py"), gpu_case("B", "echo hi")]}
    por = {"cases": [gpu_case("A", f"{vl.PY_PORTABLE} scenarios/x.py")]}
    expect(vs._probe_python_name(lit) == "python3" and vs._probe_python_name(por) == "python",
           "probe-py python3-check-kept: literal -> python3, PY_PORTABLE-only -> python")
    expect(vl._python3_in_cmd("python3 a.py") and vl._python3_in_cmd("X=1 python3.exe a.py")
           and not vl._python3_in_cmd(f"{vl.PY_PORTABLE} a.py") and not vl._python3_in_cmd("python a.py"),
           "probe-py _python3_in_cmd")
    print("probe-py python3-check-kept ok")

    # report-only end to end: a missing module never changes exit code, checks or the run refusal
    tshim = root / "cli-python3"
    _real_py_shim(tshim, "python3")
    path_cli = str(tshim) + os.pathsep + _fake_box(root, with_openssl=True)
    (task / "scenarios" / "drv.py").write_text("import json\nimport no_such_mod_x\n", encoding="utf-8")
    _testset_with_cases(task, _no_skip(_GPU_CASE_TMPL.format(cid="P1", cmd="echo scenarios/drv.py; exit 0", evidence="")))
    rc, out_, err = _run(repo, "probe", str(task), env_extra={"LAIATH_GPU_EXEC": "local", "PATH": path_cli})
    rec = json.loads((task / "probe.json").read_text(encoding="utf-8"))
    expect(rc == 0 and "PROBE-REPORT py:no_such_mod_x missing" in out_, f"probe-py report-only: rc={rc} out={out_!r} err={err!r}")
    expect(any(r["check"] == "py:no_such_mod_x" and not r["ok"] for r in rec.get("report", []))
           and not any(str(c["check"]).startswith("py:") for c in rec["checks"]),
           f"probe-py report-only: probe.json report/checks ({rec})")
    expect(vs._probe_state(task, vs._probe_key(task, repo)) == [], "probe-py report-only: probe state clean")
    rc, out_, err = _run(repo, "run", str(task), "P1", env_extra={"LAIATH_GPU_EXEC": "local", "PATH": path_cli})
    expect("refusing new GPU case" not in err, f"probe-py report-only: run not refused ({err!r})")
    print("probe-py report-only ok")
    print("SUITE probe-py OK")


def _ra_row(rid: str, cmd: str | None = None, expect: str = "OK-LINE", cls: str = "bound", machine: str = "local",
            timeout_s: float = 30, hold: dict | None = None, **extra) -> dict:
    chk: dict = {"machine": machine, "expect": expect, "timeout_s": timeout_s}
    if hold is not None:
        chk["hold"] = hold
    else:
        chk["cmd"] = cmd
    row = {"id": rid, "class": cls, "claim": "claim file.py:1", "why": "why text", "consequence": "consequence text",
           "check": chk}
    row.update(extra)
    return row


def _ra_plan(task: Path, rows: list[dict] | None = None, body: str | None = None) -> None:
    """plan.md with a `## 5. Runtime assumptions` section; JSON is YAML, so the rows are dumped as JSON."""
    task.mkdir(parents=True, exist_ok=True)
    block = body if body is not None else "```yaml\n" + json.dumps({"ra": rows}, indent=1) + "\n```\n"
    (task / "plan.md").write_text(
        "# Plan\n\n## 5. Runtime assumptions\n\nintro\n\n" + block + "\n## 6. Design\n\nlater\n", encoding="utf-8")


def _ra_recs(task: Path) -> dict:
    return json.loads((task / "ra-results.json").read_text(encoding="utf-8")).get("results", {})


def _ra_reset(task: Path) -> None:
    (task / "ra-results.json").unlink(missing_ok=True)
    shutil.rmtree(task / "runs", ignore_errors=True)


def _ra_inproc(repo: Path, task: Path, patches: list[tuple], *extra: str) -> tuple[int, str, str]:
    """`validation_status.py ra <task>` in this process (cwd = repo) with `(object, name, value)` patches applied."""
    vs = _vs_module()
    cwd = os.getcwd()
    saved = [(o, n, getattr(o, n)) for o, n, _v in patches]
    out, err = io.StringIO(), io.StringIO()
    os.chdir(repo)
    try:
        for o, n, v in patches:
            setattr(o, n, v)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = vs.main(["ra", str(task), *extra])
    finally:
        for o, n, v in saved:
            setattr(o, n, v)
        os.chdir(cwd)
    return rc, out.getvalue(), err.getvalue()


def test_ra_record() -> None:
    """V01 (WP1a): `ra` record path - outcomes, hold, gpu base sync, freshness, none, form, summary, no shell, interpreters."""
    vs = _vs_module()
    vl = sys.modules["validation_lint"]

    def row(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            print(f"FAIL: ra-record {name} {detail}", file=sys.stderr)
            sys.exit(1)
        print(f"ra-record {name} ok")

    repo = _init_repo()
    root = Path(_mkdtemp(prefix="ra-record-"))
    task = repo / ".laiath" / "tasks" / "ra-task"
    try:
        # --- outcomes: rc 0 + expect ok, rc 1 / expect missing fail, timeout (rc 124) and rc 127 inconclusive, logs ------
        _ra_plan(task, [_ra_row("RA-1", "echo OK-LINE"), _ra_row("RA-2", "echo OK-LINE; exit 1"),
                        _ra_row("RA-3", "echo other-line"), _ra_row("RA-4", "sleep 20", timeout_s=1),
                        _ra_row("RA-5", "exit 127")])
        rc, out, err = _run(repo, "ra", str(task))
        recs = _ra_recs(task) if (task / "ra-results.json").is_file() else {}
        got = {k: v.get("outcome") for k, v in recs.items()}
        want = {"RA-1": "ok", "RA-2": "fail", "RA-3": "fail", "RA-4": "inconclusive", "RA-5": "inconclusive"}
        logs_dir = (task / "runs" / "ra").resolve()
        logs_ok = bool(recs) and all(
            not Path(v["log"]).is_absolute() and v["log"].startswith("runs/ra/") and "\\" not in v["log"]
            and (task / v["log"]).is_file() and (task / v["log"]).parent.resolve() == logs_dir
            for v in recs.values()) and all(
            Path(m).is_absolute() and Path(m).is_file() for m in re.findall(r"^RA RA-\d+ \w+ log=(.+)$", out, re.M))
        raw = json.loads((task / "ra-results.json").read_text(encoding="utf-8")) if recs else {}
        row("outcomes", rc == 3 and got == want and logs_ok and recs["RA-4"]["detail"] == "timeout"
            and raw.get("schema") == "laiath.ra-results/v1" and len(recs["RA-1"]["key"]) == 64
            and "RA RA-1 ok log=" in out and "RA RA-2 fail log=" in out,
            f"rc={rc} got={got} logs_ok={logs_ok} out={out!r} err={err[-300:]!r}")

        # --- ra-fail-detail-has-last-line: a failed row's detail names the last non-empty output line (R1-rework-10) ---
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "echo start; echo 'HTTP 422 unprocessable'; echo; true"),
                        _ra_row("RA-2", "echo 'boom line'; exit 3")])
        _run(repo, "ra", str(task))
        recs_d = _ra_recs(task)
        row("ra-fail-detail-has-last-line",
            recs_d["RA-1"]["detail"] == "expect-missing; last: HTTP 422 unprocessable"
            and recs_d["RA-2"]["detail"] == "rc=3; last: boom line", f"{recs_d}")

        # --- ra-lint-refuses-unwrapped-launch: a gpu RA that starts laiath-api with no library path is refused by `ra`
        #     (RA-FORM) and named by `lint` (R1-rework-10); a wrapped launch and a mere mention pass --------------------
        launch_rows = {
            "bare": _ra_row("RA-1", "./laiath/target/release/laiath-api --port 1 & sleep 2; curl -s localhost:1/health",
                            machine="gpu"),
            "wrapped": _ra_row("RA-1", "export LD_LIBRARY_PATH=$PWD/laiath/target/release; "
                                       "./laiath/target/release/laiath-api --port 1 &", machine="gpu"),
            "mention": _ra_row("RA-1", "pgrep laiath-api", machine="gpu"),
        }
        launch_res = {}
        for label, lrow in launch_rows.items():
            _ra_reset(task)
            _ra_plan(task, [lrow])
            _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence=""))
            _rcl, out_l, _el = _run(repo, "lint", str(task))
            rc_ra, out_ra, _er = _run(repo, "ra", str(task))
            launch_res[label] = ("ra-launch-unwrapped" in out_l, rc_ra == 2 and "RA-FORM RA-1" in out_ra)
        row("ra-lint-refuses-unwrapped-launch",
            launch_res == {"bare": (True, True), "wrapped": (False, False), "mention": (False, False)},
            f"{launch_res}")

        # --- hold: write, wait >= wait_s, read, restore always (also when read raises); restore_rc recorded ------------
        hold = {"write": "W", "wait_s": 0.3, "wait_source": "test", "read": "R", "restore": "X"}
        _ra_plan(task, [_ra_row("RA-1", expect="READ-OK", cls="environment", hold=hold)])

        def fake_shell(calls: list, read_exc: bool = False, w_rc: int = 0):
            def fake(cmd, cwd, extra_env=None, timeout=None, phase="sync", *, base_env=None):
                calls.append((cmd, time.monotonic()))
                if cmd == "R" and read_exc:
                    raise OSError("read boom")
                return {"W": (w_rc, ""), "R": (0, "READ-OK"), "X": (9, "")}[cmd]
            return fake

        _ra_reset(task)
        calls_a: list = []
        rc_a, out_a, _e = _ra_inproc(repo, task, [(vs, "_run_shell", fake_shell(calls_a))])
        rec_a = _ra_recs(task)["RA-1"]
        waited = calls_a[1][1] - calls_a[0][1] if len(calls_a) > 1 else 0.0
        ok_a = (rc_a == 0 and [c for c, _t in calls_a] == ["W", "R", "X"] and waited >= 0.28
                and rec_a["outcome"] == "ok" and rec_a["restore_rc"] == 9)
        _ra_reset(task)
        calls_b: list = []
        rc_b, out_b, err_b = _ra_inproc(repo, task, [(vs, "_run_shell", fake_shell(calls_b, read_exc=True))])
        rec_b = _ra_recs(task)["RA-1"]
        ok_b = (rc_b == 3 and [c for c, _t in calls_b] == ["W", "R", "X"] and rec_b["restore_rc"] == 9
                and rec_b["outcome"] == "inconclusive" and rec_b["detail"].startswith("no-shell:"))
        _ra_reset(task)
        calls_c: list = []
        rc_c, out_c, _e = _ra_inproc(repo, task, [(vs, "_run_shell", fake_shell(calls_c, w_rc=5))])
        rec_c = _ra_recs(task)["RA-1"]
        ok_c = (rc_c == 3 and [c for c, _t in calls_c] == ["W", "X"] and rec_c["outcome"] == "fail"
                and rec_c["detail"] == "write rc=5" and rec_c["restore_rc"] == 9)
        _ra_reset(task)
        real_hold = {"write": "echo W-HELD > ra-hold.flag", "wait_s": 0.2, "wait_source": "test",
                     "read": "cat ra-hold.flag", "restore": "rm -f ra-hold.flag"}
        _ra_plan(task, [_ra_row("RA-1", expect="W-HELD", cls="environment", hold=real_hold)])
        rc_d, out_d, err_d = _run(repo, "ra", str(task))
        rec_d = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        ok_d = (rc_d == 0 and rec_d.get("outcome") == "ok" and rec_d.get("restore_rc") == 0
                and not (repo / "ra-hold.flag").exists())
        row("hold", ok_a and ok_b and ok_c and ok_d,
            f"a={ok_a} {calls_a} {rec_a} b={ok_b} {rec_b} c={ok_c} {rec_c} d={ok_d} {rec_d} {err_d[-200:]!r}")

        # --- gpu-exec: base tree sync (LAIATH_SYNC_TREE=base, LAIATH_CASE_CMD = the row cmd), then the exec wrapper -------
        base = _git(repo, "rev-parse", "HEAD").stdout.strip()
        slog = root / "sync.log"
        sync = _write_script(root / "fake_sync.sh",
                             'echo "tree=${LAIATH_SYNC_TREE:-unset} case=$LAIATH_CASE_CMD" >> "$RA_TEST_LOG"\n'
                             'echo "SYNCED $LAIATH_SYNC_COMMIT"\n')
        fexec = _write_script(root / "fake_exec.sh", 'eval "$1"\n')
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "echo GPU-OK-LINE", expect="GPU-OK-LINE", machine="gpu")])
        rc_g, out_g, err_g = _run(repo, "ra", str(task), env_extra={
            "LAIATH_GPU_EXEC": fexec, "LAIATH_GPU_SYNC": sync, "LAIATH_VALIDATION_BASE": base,
            "RA_TEST_LOG": slog.as_posix()})
        sync_seen = slog.read_text(encoding="utf-8") if slog.is_file() else ""
        rec_g = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        _ra_reset(task)
        rc_n, out_n, _e = _run(repo, "ra", str(task))
        rec_n = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        # gpu row with an exec target but no LAIATH_GPU_SYNC: inconclusive no-sync, the exec wrapper never called
        counter = root / "nosync-exec.count"
        cexec = _write_script(root / "count_exec.sh", 'echo called >> "$RA_TEST_COUNTER"\neval "$1"\n')
        _ra_reset(task)
        rc_s0, out_s0, err_s0 = _run(repo, "ra", str(task), env_extra={
            "LAIATH_GPU_EXEC": cexec, "LAIATH_VALIDATION_BASE": base, "RA_TEST_COUNTER": counter.as_posix()})
        rec_s0 = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        nosync_ok = (rc_s0 == 3 and rec_s0.get("outcome") == "inconclusive" and rec_s0.get("detail") == "no-sync"
                     and not counter.exists())
        row("gpu-exec",
            rc_g == 0 and "tree=base case=echo GPU-OK-LINE" in sync_seen and rec_g.get("outcome") == "ok"
            and rec_g.get("machine") == "gpu" and rec_g.get("commit") == base
            and rc_n == 3 and rec_n.get("outcome") == "inconclusive" and rec_n.get("detail") == "no-exec-target"
            and nosync_ok,
            f"rc_g={rc_g} sync={sync_seen!r} rec_g={rec_g} err={err_g[-300:]!r} rc_n={rc_n} rec_n={rec_n} "
            f"nosync rc={rc_s0} rec={rec_s0} counter={counter.exists()} err={err_s0[-300:]!r}")

        # --- gpu-exec-local: LAIATH_GPU_EXEC=local (this box is the target) and no LAIATH_GPU_SYNC -> the default no-op sync ---
        # the tree is already here, so the base sync is `echo SYNCED <base>`; without it the row ended inconclusive no-sync
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "echo LOCAL-EXEC-OK", expect="LOCAL-EXEC-OK", machine="gpu")])
        rc_l, out_l, err_l = _run(repo, "ra", str(task), env_extra={"LAIATH_GPU_EXEC": "local", "LAIATH_VALIDATION_BASE": base})
        rec_l = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        row("gpu-exec-local-default-sync",
            rc_l == 0 and rec_l.get("outcome") == "ok" and rec_l.get("detail") != "no-sync" and rec_l.get("commit") == base,
            f"rc={rc_l} rec={rec_l} out={out_l[-200:]!r} err={err_l[-300:]!r}")

        # --- local-sync-refuses-non-base-head (R1-rework-11, defect N2): the local default sync claims the base tree only
        #     when HEAD is base and the tree is clean (.laiath/tasks aside); else inconclusive `local-tree-not-base` ------
        repo_n = _init_repo()
        try:
            base_n = _git(repo_n, "rev-parse", "HEAD").stdout.strip()
            task_n = repo_n / ".laiath" / "tasks" / "ra-task"
            env_n = {"LAIATH_GPU_EXEC": "local", "LAIATH_VALIDATION_BASE": base_n}
            _ra_plan(task_n, [_ra_row("RA-1", "echo LOCAL-EXEC-OK", expect="LOCAL-EXEC-OK", machine="gpu")])
            _run(repo_n, "ra", str(task_n), env_extra=env_n)
            rec_n_ok = _ra_recs(task_n)["RA-1"]
            _ra_reset(task_n)
            (repo_n / "dirty.txt").write_text("x\n", encoding="utf-8")
            rc_nd, _o, _e = _run(repo_n, "ra", str(task_n), env_extra=env_n)
            rec_n_dirty = _ra_recs(task_n)["RA-1"]
            (repo_n / "dirty.txt").unlink()
            _ra_reset(task_n)
            _git(repo_n, "commit", "-q", "--allow-empty", "-m", "past base")
            rc_nh, _o, _e = _run(repo_n, "ra", str(task_n), env_extra=env_n)
            rec_n_head = _ra_recs(task_n)["RA-1"]
        finally:
            shutil.rmtree(repo_n, ignore_errors=True)
        row("local-sync-refuses-non-base-head",
            rec_n_ok.get("outcome") == "ok"
            and rc_nd == 3 and rec_n_dirty.get("outcome") == "inconclusive" and rec_n_dirty.get("detail") == "local-tree-not-base"
            and rc_nh == 3 and rec_n_head.get("outcome") == "inconclusive" and rec_n_head.get("detail") == "local-tree-not-base",
            f"ok={rec_n_ok} dirty=({rc_nd},{rec_n_dirty}) head=({rc_nh},{rec_n_head})")

        # --- gpu-exec-cwd: the sync's `EXEC cd <synced base tree> && <cmd>` line is the cwd of every gpu RA step --------
        rbase = (root / "remote-base").as_posix()
        cwdlog = root / "cwd.log"
        sync_cwd = _write_script(root / "fake_sync_cwd.sh",
                                 f'mkdir -p "{rbase}"\n'
                                 'echo "SYNCED $LAIATH_SYNC_COMMIT"\n'
                                 f'printf \'%s\\n\' "EXEC cd {rbase} && $LAIATH_CASE_CMD"\n')
        sync_bad = _write_script(root / "fake_sync_bad_exec.sh",
                                 'echo "SYNCED $LAIATH_SYNC_COMMIT"\n'
                                 f'printf \'%s\\n\' "EXEC cd {rbase} && echo other-cmd"\n')
        env_cwd = {"LAIATH_GPU_EXEC": fexec, "LAIATH_GPU_SYNC": sync_cwd, "LAIATH_VALIDATION_BASE": base}
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "pwd", expect="remote-base", machine="gpu")])
        rc_c1, out_c1, err_c1 = _run(repo, "ra", str(task), env_extra=env_cwd)
        rec_c1 = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        cwd_hold = {"write": f'pwd >> "{cwdlog.as_posix()}"', "wait_s": 0.2, "wait_source": "test",
                    "read": f'pwd >> "{cwdlog.as_posix()}"; echo HELD-OK',
                    "restore": f'pwd >> "{cwdlog.as_posix()}"'}
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", expect="HELD-OK", cls="environment", machine="gpu", hold=cwd_hold)])
        rc_c2, out_c2, err_c2 = _run(repo, "ra", str(task), env_extra=env_cwd)
        rec_c2 = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        cwd_lines = [ln.strip() for ln in cwdlog.read_text(encoding="utf-8").splitlines()] if cwdlog.is_file() else []
        bad_counter = root / "bad-exec.count"
        bexec = _write_script(root / "bad_count_exec.sh", 'echo called >> "$RA_TEST_COUNTER"\neval "$1"\n')
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "pwd", expect="remote-base", machine="gpu")])
        rc_c3, out_c3, err_c3 = _run(repo, "ra", str(task), env_extra={
            "LAIATH_GPU_EXEC": bexec, "LAIATH_GPU_SYNC": sync_bad, "LAIATH_VALIDATION_BASE": base,
            "RA_TEST_COUNTER": bad_counter.as_posix()})
        rec_c3 = _ra_recs(task)["RA-1"] if (task / "ra-results.json").is_file() else {}
        row("gpu-exec-cwd",
            rc_c1 == 0 and rec_c1.get("outcome") == "ok"
            and rc_c2 == 0 and rec_c2.get("outcome") == "ok" and rec_c2.get("restore_rc") == 0
            and len(cwd_lines) == 3 and all(ln.endswith("remote-base") for ln in cwd_lines)
            and rc_c3 == 3 and rec_c3.get("outcome") == "inconclusive" and rec_c3.get("detail") == "exec-override"
            and not bad_counter.exists(),
            f"cmd rc={rc_c1} rec={rec_c1} err={err_c1[-300:]!r} hold rc={rc_c2} rec={rec_c2} cwd={cwd_lines} "
            f"err={err_c2[-300:]!r} bad rc={rc_c3} rec={rec_c3} counter={bad_counter.exists()} err={err_c3[-300:]!r}")

        # --- fresh: unchanged check is FRESH, a claim edit stays FRESH, a check edit re-runs (key = sha256 of check) ------
        _ra_reset(task)
        base_rows = [_ra_row("RA-1", "echo OK-LINE")]
        _ra_plan(task, base_rows)
        _rc1, out1, _e = _run(repo, "ra", str(task))
        _rc2, out2, _e = _run(repo, "ra", str(task))
        base_rows[0]["claim"] = "edited claim text"
        _ra_plan(task, base_rows)
        _rc3, out3, _e = _run(repo, "ra", str(task))
        _ra_plan(task, [_ra_row("RA-1", "echo OK-LINE; true")])
        _rc4, out4, _e = _run(repo, "ra", str(task))
        row("fresh",
            "RA RA-1 ok log=" in out1 and "RA RA-1 FRESH" in out2 and "log=" not in out2 and "fresh=1" in out2
            and "RA RA-1 FRESH" in out3 and "RA RA-1 ok log=" in out4 and "FRESH" not in out4,
            f"{out1!r} {out2!r} {out3!r} {out4!r}")

        # --- none: `none:` line, only check: none rows, no plan.md -> RA none, exit 0, nothing written -----------------
        none_row = {"id": "RA-1", "class": "environment", "claim": "claim file.py:1", "why": "why text",
                    "consequence": "consequence text", "check": "none", "reason": "needs an agent spawn, no command"}
        res_none = []
        for label in ("none-line", "none-rows", "no-plan"):
            _ra_reset(task)
            (task / "plan.md").unlink(missing_ok=True)
            if label == "none-line":
                _ra_plan(task, body="none: no runtime claim in this design\n")
            elif label == "none-rows":
                _ra_plan(task, [none_row])
            rc_x, out_x, err_x = _run(repo, "ra", str(task))
            lines_x = out_x.splitlines()
            res_none.append((label, rc_x == 0 and "RA none" in lines_x and bool(lines_x)
                             and lines_x[-1].startswith("RA-SUMMARY ") and not (task / "ra-results.json").exists()
                             and not (task / "runs" / "ra").exists()
                             and (label != "none-rows" or "RA RA-1 none" in lines_x), out_x, err_x[-200:]))
        row("none", all(r[1] for r in res_none), f"{res_none}")

        # --- form: RA-FORM and exit 2, nothing run, no traceback; a well-formed capacity row is accepted ---------------
        term_ok = {"name": "a", "value": 15163498496, "source": "machine-facts:x"}
        good_cap = _ra_row("RA-1", "echo OK-LINE", cls="capacity", inequality="a < b", terms=[term_ok])
        bad_hold = {"write": "W", "wait_s": 1, "read": "R", "restore": "X"}
        short_reason = dict(none_row, reason="short")
        bad_forms = {
            "no-inequality": dict(good_cap, inequality=None),
            "term-no-source": dict(good_cap, terms=[{"name": "a", "value": 1}]),
            "bad-class": _ra_row("RA-1", "echo OK-LINE", cls="weird"),
            "hold-no-source": _ra_row("RA-1", expect="x", hold=bad_hold),
            "short-reason": short_reason,
        }
        form_res = []
        for label, bad in bad_forms.items():
            _ra_reset(task)
            _ra_plan(task, [bad])
            rc_f, out_f, err_f = _run(repo, "ra", str(task))
            form_res.append((label, rc_f == 2 and "RA-FORM RA-1" in out_f and "Traceback" not in err_f
                             and not (task / "ra-results.json").exists(), out_f, err_f[-200:]))
        _ra_reset(task)
        _ra_plan(task, body="```yaml\nra: [unclosed\n```\n")
        rc_y, out_y, err_y = _run(repo, "ra", str(task))
        form_res.append(("yaml-error", rc_y == 2 and "RA-FORM - yaml parse error" in out_y and "Traceback" not in err_y,
                         out_y, err_y[-200:]))
        _ra_reset(task)
        _ra_plan(task, [good_cap])
        rc_c2, out_c2, _e = _run(repo, "ra", str(task))
        form_res.append(("capacity-good", rc_c2 == 0 and "RA RA-1 ok log=" in out_c2, out_c2, ""))
        row("form", all(r[1] for r in form_res), f"{[r for r in form_res if not r[1]]}")

        # --- summary-last: RA-SUMMARY is the last stdout line and its counts equal the per-row lines --------------------
        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "echo OK-LINE"), _ra_row("RA-2", "echo nope"),
                        dict(none_row, id="RA-3")])
        rc_s, out_s, _e = _run(repo, "ra", str(task))
        lines_s = [ln for ln in out_s.splitlines() if ln.strip()]
        per_row = [ln for ln in lines_s if re.match(r"^RA RA-\d+ (ok|fail|inconclusive) log=", ln)]
        row("summary-last",
            rc_s == 3 and lines_s[-1] == "RA-SUMMARY ok=1 fail=1 inconclusive=0 none=1 fresh=0"
            and len(per_row) == 2 and "RA RA-3 none" in lines_s,
            f"rc={rc_s} {out_s!r}")

        # --- no-shell (RT-04): the shell cannot be started -> inconclusive no-shell, log written, exit 3, no traceback ---
        real_which = shutil.which

        def no_popen(*_a, **_k):
            raise FileNotFoundError(2, "bash: no such file or directory")

        _ra_reset(task)
        _ra_plan(task, [_ra_row("RA-1", "echo OK-LINE"),
                        _ra_row("RA-2", expect="x", cls="environment",
                                hold={"write": "W", "wait_s": 0, "wait_source": "test", "read": "R", "restore": "X"})])
        try:
            rc_ns, out_ns, err_ns = _ra_inproc(repo, task, [
                (shutil, "which", lambda name, *a, **k: None if name == "bash" else real_which(name, *a, **k)),
                (vs, "_popen_group", no_popen)])
        except Exception as exc:  # an uncaught OSError is exactly the defect this row guards
            row("no-shell", False, f"raised {type(exc).__name__}: {exc}")
        recs_ns = _ra_recs(task) if (task / "ra-results.json").is_file() else {}
        log_ns = [(task / v["log"]).read_text(encoding="utf-8") for v in recs_ns.values()
                  if not Path(v["log"]).is_absolute() and v["log"].startswith("runs/ra/") and (task / v["log"]).is_file()]
        row("no-shell",
            rc_ns == 3 and set(recs_ns) == {"RA-1", "RA-2"} and "Traceback" not in out_ns + err_ns
            and all(v["outcome"] == "inconclusive" and v["detail"].startswith("no-shell:") for v in recs_ns.values())
            and len(log_ns) == 2 and all("could not start the shell" in t for t in log_ns)
            and "restore_rc" in recs_ns["RA-2"] and recs_ns["RA-2"]["restore_rc"] is None,
            f"rc={rc_ns} recs={recs_ns} out={out_ns!r} err={err_ns[-300:]!r}")

        # --- interp (RT-S04, D27): the run-to-pick interpreter form works with only python or only python3 -------------
        interp_res = []
        for good, bad, stub in (("python3", "python", "exit 9"), ("python", "python3", "exit 9009")):
            d = root / f"interp-{good}"
            _real_py_shim(d, good)
            _py_shim(d, bad, stub)
            _ra_reset(task)
            _ra_plan(task, [_ra_row("RA-1", f"{vl.PY_PORTABLE} -c \"print('INTERP-OK')\"", expect="INTERP-OK")])
            rc_i, out_i, err_i = _run(repo, "ra", str(task), env_extra={"PATH": _sh_only_path(d)})
            rec_i = _ra_recs(task).get("RA-1", {}) if (task / "ra-results.json").is_file() else {}
            interp_res.append((good, rc_i == 0 and rec_i.get("outcome") == "ok", out_i, err_i[-300:]))
        row("interp", all(r[1] for r in interp_res), f"{interp_res}")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(root, ignore_errors=True)
    print("SUITE ra-record OK")


def _rav_plan(task: Path, rows: list[dict] | None = None, disp: str = "", body: str | None = None) -> None:
    """plan.md with the RA block (`_ra_plan`) and, when `disp` is given, a `Red-team disposition` section."""
    _ra_plan(task, rows, body)
    if disp:
        with (task / "plan.md").open("a", encoding="utf-8") as f:
            f.write("\n## 16. Red-team disposition\n" + disp + "\n")


def _rav_records(task: Path, rows: list[dict], outcomes: dict, stale: tuple = ()) -> None:
    """Seed <task>/ra-results.json: `outcomes` maps RA id -> outcome; ids in `stale` get a key that is not the row's current key."""
    vs = _vs_module()
    res = {}
    for r in rows:
        oc = outcomes.get(r["id"])
        if oc is None:
            continue
        res[r["id"]] = {"outcome": oc, "detail": "" if oc == "ok" else "seeded", "machine": "local",
                        "key": "0" * 64 if r["id"] in stale else vs._ra_key(r["check"]),
                        "commit": "abc1234", "ts": "2026-01-01T00:00:00Z", "log": "runs/ra/seed.log"}
    (task / "ra-results.json").write_text(json.dumps({"schema": "laiath.ra-results/v1", "results": res}), encoding="utf-8")


def test_ra_verify() -> None:
    """V02 (WP1b): redteam RT-DISPOSE / RT-OPEN for RA ids, the three disposition rows, `ra -> RA-<n>`, RA-FORM, and the
    case key `ra:` (ENV-MISSING refusal, environment re-read)."""

    def row(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            print(f"FAIL: ra-verify {name} {detail}", file=sys.stderr)
            sys.exit(1)
        print(f"ra-verify {name} ok")

    def verify(repo: Path, task: Path) -> tuple[int, str, str]:
        return _run(repo, "redteam", str(task), "--verify", "--only", "plan")

    def blocked_by_of(repo: Path, task: Path) -> list | None:
        _run(repo, "build", str(task))
        status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
        return (_find_entry(status, "V01") or {}).get("blocked_by")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ra-verify-task"
    try:
        # --- block: fail / inconclusive current record -> plan; no record or a stale-key record -> unrun; ok / none -> closed.
        #     No testset-redteam.md and no testset: an RA-only task still blocks. ------------------------------------------
        rows = [_ra_row("RA-1", "echo OK-LINE"), _ra_row("RA-2", "echo OK-LINE"), _ra_row("RA-3", "echo OK-LINE"),
                _ra_row("RA-4", "echo OK-LINE"), _ra_row("RA-5", "echo OK-LINE"),
                {"id": "RA-6", "class": "environment", "claim": "claim file.py:1", "why": "why text",
                 "consequence": "consequence text", "check": "none", "reason": "the path does not exist at base"}]
        _rav_plan(task, rows)
        _rav_records(task, rows, {"RA-1": "fail", "RA-3": "fail", "RA-4": "ok", "RA-5": "inconclusive"}, stale=("RA-3",))
        rc, out, err = verify(repo, task)
        opens = sorted(re.findall(r"^RT-OPEN (\S+ \S+)$", out, re.M))
        row("block", rc == 3 and opens == ["RA-1 plan", "RA-2 unrun", "RA-3 unrun", "RA-5 plan"]
            and "RT-VERIFY open=4" in out and "Traceback" not in err and not (task / "testset-redteam.md").exists(),
            f"rc={rc} opens={opens} out={out!r} err={err[-200:]!r}")

        # --- dispose: revise / blocked (cases carry ra:) / user gap close RA-1; blocked naming a case without ra: stays open ---
        cases = (_CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-1]")
                 + _CASE_WITH_CMD_TMPL.format(cid="V09", cmd="echo hi", evidence=""))
        one = [_ra_row("RA-1", "echo OK-LINE")]
        _rav_records(task, one, {"RA-1": "fail"})
        _testset_with_cases(task, cases)
        res = []
        for label, disp, want in (
                ("revise-wp", "RA-1 | revise -> WP2: size the ring from the capacity inequality", 0),
                ("revise-sec", "| RA-1 | revise -> §6.3: size the ring from the capacity inequality |", 0),
                ("revise-short", "RA-1 | revise -> WP2: x", 3),
                ("revise-no-target", "RA-1 | revise -> nowhere: size the ring from the inequality", 3),
                ("blocked-ra-case", "RA-1 | blocked -> V01", 0),
                ("blocked-no-ra-case", "RA-1 | blocked -> V09", 3),
                ("blocked-mixed", "RA-1 | blocked -> V01 V09", 3),
                ("blocked-absent-case", "RA-1 | blocked -> V77", 3),
                ("user-gap", "RA-1 | user gap: the host tool is not installed and the user accepts the gap", 0),
                ("user-gap-short", "RA-1 | user gap: short", 3),
                ("other-id", "RA-2 | revise -> WP2: size the ring from the capacity inequality", 3),
                ("id-in-prose", "RA-9 | revise -> WP2: because RA-1 is wrong", 3)):
            _rav_plan(task, one, disp)
            rc, out, err = verify(repo, task)
            res.append((label, rc == want and (("RT-OPEN RA-1 plan" in out) == (want == 3))
                        and (f"RT-VERIFY open={1 if want == 3 else 0}" in out), rc, out[-120:]))
        row("dispose", all(r[1] for r in res), f"{[r for r in res if not r[1]]}")

        # --- env-missing: `ra:` on a case blocks `run` (exit 5, ENV-MISSING) while the RA is not ok; runs once ok -----------
        _rav_plan(task, one)
        _rav_records(task, one, {"RA-1": "fail"})
        rc_a, out_a, err_a = _run(repo, "run", str(task), "V01")
        _rav_records(task, one, {})
        rc_u, out_u, err_u = _run(repo, "run", str(task), "V01")
        _rav_records(task, one, {"RA-1": "fail"})
        blocked_fail = blocked_by_of(repo, task)
        _rav_records(task, one, {"RA-1": "ok"})
        blocked_ok = blocked_by_of(repo, task)
        rc_o, out_o, err_o = _run(repo, "run", str(task), "V01")
        row("env-missing",
            rc_a == 5 and "ENV-MISSING" in err_a and "RA-1:fail" in err_a
            and rc_u == 5 and "ENV-MISSING" in err_u and "RA-1:unrun" in err_u
            and blocked_fail == ["RA-1:fail"] and blocked_ok is None
            and rc_o == 0 and "V01 PASS" in out_o,
            f"a=({rc_a},{err_a!r}) u=({rc_u},{err_u!r}) bf={blocked_fail} bo={blocked_ok} o=({rc_o},{out_o!r},{err_o[-200:]!r})")

        # --- assume-form: an UNVERIFIED assumption row `ra -> RA-1` closes it; `ra -> RA-9` (absent id) does not ------------
        rt = repo / ".laiath" / "tasks" / "ra-verify-assume"
        _rav_plan(rt, one)
        _rav_records(rt, one, {"RA-1": "ok"})
        (rt / "testset-redteam.md").write_text("ASSUMPTION RT-A1 claim | evidence: a.rs:1 | UNVERIFIED\n", encoding="utf-8")
        res = []
        for label, drow, want in (("ra-present", "RT-A1 | ra -> RA-1", 0), ("ra-absent", "RT-A1 | ra -> RA-9", 3),
                                  ("no-row", "RT-A1 | ok", 3)):
            _rav_plan(rt, one, drow)
            rc, out, err = verify(repo, rt)
            res.append((label, rc == want and ("RT-OPEN RT-A1 plan" in out) == (want == 3), rc, out[-120:]))
        row("assume-form", all(r[1] for r in res), f"{res}")

        # --- dispose-list: `redteam` (no --verify) prints RT-DISPOSE for a fail RA and none for an ok RA --------------------
        two = [_ra_row("RA-1", "echo OK-LINE"), _ra_row("RA-2", "echo OK-LINE"), _ra_row("RA-3", "echo OK-LINE")]
        _rav_plan(task, two)
        _rav_records(task, two, {"RA-1": "fail", "RA-2": "ok", "RA-3": "inconclusive"})
        rc, out, err = _run(repo, "redteam", str(task))
        row("dispose-list",
            rc == 0 and re.search(r"^RT-DISPOSE RA-1 FAIL ra \| ", out, re.M) is not None
            and re.search(r"^RT-DISPOSE RA-3 INCONCLUSIVE ra \| ", out, re.M) is not None
            and "RT-DISPOSE RA-2" not in out and "RT-DISPOSE RA-FORM" not in out,
            f"rc={rc} out={out!r}")

        # --- form: a malformed RA block is `RT-OPEN RA-FORM plan <what>`, counted, exit 3, no traceback; redteam lists it ----
        good = _ra_row("RA-1", "echo OK-LINE")
        no_why = {k: v for k, v in good.items() if k != "why"}
        forms = {
            "yaml-error": dict(body="```yaml\nra: [unclosed\n```\n"),
            "not-a-list": dict(body="```yaml\nra: 5\n```\n"),
            "not-a-mapping": dict(body="```yaml\nra: [1]\n```\n"),
            "missing-key": dict(rows=[no_why]),
            "bad-class": dict(rows=[dict(good, **{"class": "weird"})]),
            "bad-check": dict(rows=[dict(good, check={"machine": "local", "expect": "x"})]),
        }
        res = []
        for label, kw in forms.items():
            _ra_reset(task)
            _rav_plan(task, kw.get("rows"), "", kw.get("body"))
            rc, out, err = verify(repo, task)
            rc_l, out_l, err_l = _run(repo, "redteam", str(task))
            n_open = len(re.findall(r"^RT-OPEN \S", out, re.M))  # a row with an id but a bad form is also `unrun`
            res.append((label, rc == 3 and len(re.findall(r"^RT-OPEN RA-FORM plan \S", out, re.M)) >= 1 and f"RT-VERIFY open={n_open}" in out and "Traceback" not in err + err_l
                        and rc_l == 0 and "RT-DISPOSE RA-FORM FORM ra | " in out_l, rc, out[-160:], err[-120:]))
        _rav_plan(task, [good], "")
        rc, out, err = verify(repo, task)
        res.append(("well-formed", rc == 3 and "RA-FORM" not in out and "RT-OPEN RA-1 unrun" in out, rc, out[-160:], ""))
        row("form", all(r[1] for r in res), f"{[r for r in res if not r[1]]}")

        # --- env-recheck: `run` re-reads each environment RA the case lists (read form only) before the case, records it,
        #     and refuses with ENV-MISSING when the re-read is not ok ---------------------------------------------------------
        flag = repo / "ra-env.flag"
        env_row = _ra_row("RA-1", "cat ra-env.flag", cls="environment")
        hold_row = _ra_row("RA-2", expect="HELD", cls="environment",
                           hold={"write": "echo HELD > ra-hold-ran.flag", "wait_s": 0, "wait_source": "test",
                                 "read": "cat ra-hold-ran.flag", "restore": "rm -f ra-hold-ran.flag"})
        env_cases = (_CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-1]")
                     + _CASE_WITH_CMD_TMPL.format(cid="V02", cmd="echo hi", evidence="    ra: [RA-2]"))
        _ra_reset(task)
        _rav_plan(task, [env_row, hold_row])
        _testset_with_cases(task, env_cases)
        _rav_records(task, [env_row, hold_row], {"RA-1": "ok", "RA-2": "ok"})
        flag.write_text("OK-LINE\n", encoding="utf-8")
        rc1, out1, err1 = _run(repo, "run", str(task), "V01")
        rec1 = _ra_recs(task)["RA-1"]
        reread = rec1["ts"] != "2026-01-01T00:00:00Z" and rec1["outcome"] == "ok" and "ra re-read: RA-1 ok" in err1
        flag.unlink()
        rc2, out2, err2 = _run(repo, "run", str(task), "V01")
        rec2 = _ra_recs(task)["RA-1"]
        log2 = (task / rec2["log"]) if rec2.get("log") else None
        flag.write_text("OK-LINE\n", encoding="utf-8")
        rc3, out3, err3 = _run(repo, "run", str(task), "V01")
        rc4, out4, err4 = _run(repo, "run", str(task), "V02")
        row("env-recheck",
            rc1 == 0 and "V01 PASS" in out1 and reread
            and rc2 == 5 and "ENV-MISSING" in err2 and "RA-1:fail" in err2 and rec2["outcome"] == "fail"
            and log2 is not None and log2.is_file()
            and rc3 == 0 and "V01 PASS" in out3 and _ra_recs(task)["RA-1"]["outcome"] == "ok"
            and rc4 == 0 and "V02 PASS" in out4 and not (repo / "ra-hold-ran.flag").exists()
            and _ra_recs(task)["RA-2"]["ts"] == "2026-01-01T00:00:00Z",
            f"1=({rc1},{out1!r},{err1[-200:]!r}) 2=({rc2},{err2[-300:]!r},{rec2}) 3=({rc3},{out3!r},{err3[-200:]!r}) "
            f"4=({rc4},{out4!r},{err4[-200:]!r})")

        # --- env-recheck-does-not-sync (R1-rework-11): the re-read of a gpu environment RA runs on the box as it is and never
        #     syncs the base tree (a sync would swap the tree under the case about to run) ---------------------------------
        sync_log = repo / "ra-env-sync.log"
        sync_sh = _write_script(repo / "ra-env-sync.sh", 'echo synced >> "$RA_TEST_LOG"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
        exec_sh = _write_script(repo / "ra-env-exec.sh", 'eval "$1"\n')
        genv = _ra_row("RA-1", "echo GPU-ENV-OK", expect="GPU-ENV-OK", cls="environment", machine="gpu")
        _ra_reset(task)
        _rav_plan(task, [genv])
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-1]"))
        _rav_records(task, [genv], {"RA-1": "ok"})
        base_e = _git(repo, "rev-parse", "HEAD").stdout.strip()
        rc_e, out_e, err_e = _run(repo, "run", str(task), "V01", env_extra={
            "LAIATH_GPU_EXEC": exec_sh, "LAIATH_GPU_SYNC": sync_sh, "LAIATH_VALIDATION_BASE": base_e,
            "RA_TEST_LOG": sync_log.as_posix()})
        rec_e = _ra_recs(task)["RA-1"]
        row("env-recheck-does-not-sync",
            rc_e == 0 and "V01 PASS" in out_e and not sync_log.exists() and rec_e["outcome"] == "ok"
            and rec_e["ts"] != "2026-01-01T00:00:00Z" and rec_e["machine"] == "gpu",
            f"rc={rc_e} out={out_e!r} err={err_e[-300:]!r} sync_ran={sync_log.exists()} rec={rec_e}")

        # --- env-recheck-keeps-ra-tree (12-08 RA-1): the re-read runs in the tree the recorded `ra` sync named
        #     (`EXEC cd <tree> && <cmd>`), not in the exec wrapper's default cwd: a repo-relative helper in the check
        #     resolves there. Before the fix the re-read ran `pwd` outside the tree -> expect-missing -> ENV-MISSING ------
        rtree = (repo / "ra-env-tree").as_posix()
        sync_tree = _write_script(repo / "ra-env-sync-tree.sh",
                                  f'mkdir -p "{rtree}"\necho synced >> "$RA_TEST_LOG"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n'
                                  f'printf \'%s\\n\' "EXEC cd \'{rtree}\' && $LAIATH_CASE_CMD"\n')
        tenv = _ra_row("RA-1", "pwd", expect="ra-env-tree", cls="environment", machine="gpu")
        sync_log2 = repo / "ra-env-sync-tree.log"
        env_t = {"LAIATH_GPU_EXEC": exec_sh, "LAIATH_GPU_SYNC": sync_tree, "LAIATH_VALIDATION_BASE": base_e,
                 "RA_TEST_LOG": sync_log2.as_posix()}
        _ra_reset(task)
        _rav_plan(task, [tenv])
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-1]"))
        rc_t1, out_t1, err_t1 = _run(repo, "ra", str(task), env_extra=env_t)
        rec_t1 = _ra_recs(task).get("RA-1", {})
        synced_once = sync_log2.read_text(encoding="utf-8").count("synced") if sync_log2.is_file() else 0
        rc_t2, out_t2, err_t2 = _run(repo, "run", str(task), "V01", env_extra=env_t)
        rec_t2 = _ra_recs(task).get("RA-1", {})
        synced_twice = sync_log2.read_text(encoding="utf-8").count("synced") if sync_log2.is_file() else 0
        rc_t3, out_t3, err_t3 = _run(repo, "run", str(task), "V01", env_extra=env_t)
        rec_t3 = _ra_recs(task).get("RA-1", {})
        row("env-recheck-keeps-ra-tree",
            rec_t1.get("outcome") == "ok" and rec_t1.get("exec_prefix") == f"cd '{rtree}' && " and synced_once == 1
            and rc_t2 == 0 and "V01 PASS" in out_t2 and "ra re-read: RA-1 ok" in err_t2 and rec_t2.get("outcome") == "ok"
            and rec_t2.get("exec_prefix") == rec_t1.get("exec_prefix") and synced_twice == 1
            and rc_t3 == 0 and "ra re-read: RA-1 ok" in err_t3 and rec_t3.get("outcome") == "ok",
            f"t1=({rc_t1},{rec_t1},{err_t1[-200:]!r}) t2=({rc_t2},{out_t2!r},{err_t2[-300:]!r},{rec_t2}) "
            f"t3=({rc_t3},{err_t3[-200:]!r},{rec_t3}) synced={synced_once},{synced_twice}")

        # --- case-id (t28 ruling 3): a case `ra:` id absent from the RA block is `RT-OPEN RA-FORM plan case <id> ra: <RA id> ...`
        #     (counted, exit 3; redteam lists RT-DISPOSE RA-FORM); a disposition row never clears it; fixing the case does -------
        want_line = "RT-OPEN RA-FORM plan case V01 ra: RA-9 not in the RA block"
        _ra_reset(task)
        _rav_plan(task, one)
        _rav_records(task, one, {"RA-1": "ok"})
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-9]"))
        rc_a, out_a, err_a = verify(repo, task)
        rc_l, out_l, err_l = _run(repo, "redteam", str(task))
        _rav_plan(task, one, "RA-9 | user gap: this id is not in the block and the user accepts that")
        rc_d, out_d, err_d = verify(repo, task)
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="V01", cmd="echo hi", evidence="    ra: [RA-1]"))
        _rav_plan(task, one)
        rc_f, out_f, err_f = verify(repo, task)
        row("case-id",
            rc_a == 3 and want_line in out_a.splitlines() and "RT-VERIFY open=1" in out_a and "Traceback" not in err_a + err_l
            and rc_l == 0 and "RT-DISPOSE RA-FORM FORM ra | case V01 ra: RA-9 not in the RA block" in out_l.splitlines()
            and rc_d == 3 and want_line in out_d.splitlines()
            and rc_f == 0 and "RA-FORM" not in out_f and "RT-VERIFY open=0" in out_f,
            f"a=({rc_a},{out_a!r},{err_a[-200:]!r}) l=({rc_l},{out_l!r}) d=({rc_d},{out_d!r}) f=({rc_f},{out_f!r},{err_f[-200:]!r})")
    finally:
        shutil.rmtree(repo, ignore_errors=True)

    # --- at-base (t28 ruling 4): `ra:` also gates a `new: false` `run --at-base`; ENV-MISSING exit 5 while the RA is not ok -----
    repo = _init_repo()
    try:
        base = _git(repo, "rev-parse", "HEAD").stdout.strip()
        scripts = repo / "scripts"
        scripts.mkdir()
        forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
        probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
        sync = _write_script(scripts / "sync.sh", '#!/bin/bash\necho "SYNCED $(git rev-parse "$LAIATH_SYNC_COMMIT")"\n')
        env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
               "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_VALIDATION_BASE": base}
        task = repo / ".laiath" / "tasks" / "ra-at-base"
        one = [_ra_row("RA-1", "echo OK-LINE")]
        _rav_plan(task, one)
        _testset_with_cases(task, _GPU_CASE_TMPL.format(cid="B1", cmd="echo ok; exit 0", evidence="    ra: [RA-1]").replace(
            "new: true", "new: false"))
        _rav_records(task, one, {"RA-1": "fail"})
        rc_f, out_f, err_f = _run(repo, "run", str(task), "B1", "--at-base", env_extra=env)
        _rav_records(task, one, {"RA-1": "ok"})
        rc_o, out_o, err_o = _run(repo, "run", str(task), "B1", "--at-base", env_extra=env)
        row("at-base",
            rc_f == 5 and "ENV-MISSING" in err_f and "RA-1:fail" in err_f
            and rc_o == 0 and "PASS" in out_o and "ENV-MISSING" not in err_o,
            f"fail=({rc_f},{out_f!r},{err_f[-300:]!r}) ok=({rc_o},{out_o!r},{err_o[-300:]!r})")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    print("SUITE ra-verify OK")


def test_probe_refusal() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402

    repo = _init_repo()
    scripts = repo / "scripts"
    scripts.mkdir()
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    task = repo / ".laiath" / "tasks" / "refuse-task"
    p1 = _no_skip(_GPU_CASE_TMPL.format(cid="P1", cmd="exit 0", evidence=""))
    p2 = _GPU_CASE_TMPL.format(cid="P2", cmd="exit 0", evidence="")
    p3 = _no_skip(_GPU_CASE_TMPL.format(cid="P3", cmd="exit 0", evidence="")).replace("new: true", "new: false")
    _testset_with_cases(task, p1 + p2 + p3)
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_MACHINE": "testgpu"}

    rc, out, err = _run(repo, "run", str(task), "P1", env_extra=env)
    expect(rc == 6 and "validation_status.py probe" in err, f"refusal: no record -> exit 6 naming probe (rc={rc}, err={err!r})")

    key = vs._probe_key(task, repo)

    # probe key covers the ci-profile a case references via server.profile
    ptask = repo / ".laiath" / "tasks" / "profile-key-task"
    pcase = _no_skip(_GPU_CASE_TMPL.format(cid="K1", cmd="exit 0", evidence="")).replace(
        '    run: {cmd: "exit 0"}', '    server: {profile: KP}\n    run: {cmd: "exit 0"}')
    _testset_with_cases(ptask, pcase)
    pf = repo / "workloads" / "ci-profiles" / "KP.json"
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(json.dumps({"model_dir": "M", "gguf": "a.gguf"}), encoding="utf-8")
    k_before = vs._probe_key(ptask, repo)
    pf.write_text(json.dumps({"model_dir": "M", "gguf": "b.gguf"}), encoding="utf-8")
    expect(vs._probe_key(ptask, repo) != k_before, "probe key: editing referenced profile gguf changes key")

    def write_probe(k: str, ok: bool) -> None:
        (task / "probe.json").write_text(json.dumps(
            {"key": k, "ts": "2026-10-01T00:00:00+00:00", "box": "b",
             "checks": [{"check": "x", "ok": ok, "detail": ""}]}), encoding="utf-8")

    write_probe("stale", True)
    rc, out, err = _run(repo, "run", str(task), "P1", env_extra=env)
    expect(rc == 6 and "stale-probe-key" in err, f"refusal: stale key (rc={rc}, err={err!r})")
    write_probe(key, False)
    rc, out, err = _run(repo, "run", str(task), "P1", env_extra=env)
    expect(rc == 6 and "probe: x" in err, f"refusal: failing check (rc={rc}, err={err!r})")

    rc, out, err = _run(repo, "run", str(task), "P1", "--force", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"refusal: --force runs (rc={rc}, out={out!r}, err={err!r})")
    rec = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    expect(rec.get("forced") is True and rec.get("probe_key") == key and rec.get("probe_failed") == ["x"],
           f"refusal: forced row records probe state ({rec})")

    rc, out, err = _run(repo, "run", str(task), "P2", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"refusal: probe: skip runs (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "P3", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"refusal: non-new unaffected (rc={rc}, err={err!r})")
    write_probe(key, True)
    rc, out, err = _run(repo, "run", str(task), "P1", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"refusal: clean probe runs (rc={rc}, err={err!r})")
    print("SUITE probe_refusal OK")


def test_at_base_perf_session() -> None:
    """C5 (RT-3, RT-9, RT-17): `run --at-base` is refused in an epic perf session unless a valid `--experiment`."""
    repo = _init_repo()
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "second.txt").write_text("2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "second")
    scripts = repo / "scripts"
    scripts.mkdir()
    synced = repo / "synced.txt"
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(
        scripts / "sync.sh",
        '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\n'
        'echo "SYNCED $(git rev-parse "$LAIATH_SYNC_COMMIT")"\n')
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix(), "LAIATH_VALIDATION_BASE": base[:9]}
    old = _GPU_CASE_TMPL.format(cid="B1", cmd="echo ok; exit 0", evidence="").replace("new: true", "new: false")
    old2 = _GPU_CASE_TMPL.format(cid="B3", cmd="echo ok; exit 0", evidence="").replace("new: true", "new: false")

    def mk(name: str, meta: dict | None) -> Path:
        t = repo / ".laiath" / "tasks" / name
        _testset_with_cases(t, old + old2)
        if meta is not None:
            (t / "task.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
        return t

    def runs(t: Path) -> list[dict]:
        p = t / "validation-runs.jsonl"
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.is_file() else []

    perf = mk("perf-child", {"session": "perf"})
    rc, out, err = _run(repo, "run", str(perf), "B1", "--at-base", env_extra=env)
    expect(rc == 6 and "refused in an epic perf session" in err and "--experiment" not in err,
           f"perf: at-base refused, text hides the flag (rc={rc}, err={err!r})")
    expect(not runs(perf) and not synced.exists(), "perf: no record, sync not called")
    rc, out, err = _run(repo, "run", str(perf), "B1", "--at-base", "--detach", "--max", "30", env_extra=env)
    expect(rc == 6 and "refused in an epic perf session" in out + err and rc != 10,
           f"perf: detach refused with exit 6 (rc={rc}, out={out!r}, err={err!r})")
    expect(not runs(perf) and not synced.exists(), "perf: detach wrote no record, no sync")

    graph = perf / "debug-graph.json"

    def write_graph(path: Path) -> None:
        path.write_text(json.dumps({"experiments": [
            {"id": "E1", "status": "running", "command": "validation_status.py run perf-child B1 --at-base"},
            {"id": "E2", "status": "done", "command": "validation_status.py run perf-child B1 --at-base"},
            {"id": "E3", "status": "running", "command": "validation_status.py run perf-child B3 --at-base"},
        ]}), encoding="utf-8")

    write_graph(graph)
    rel = graph.relative_to(repo).as_posix()
    rc, out, err = _run(repo, "run", str(perf), "B1", "--at-base", "--experiment", f"{rel}#E1", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"perf: valid experiment runs (rc={rc}, out={out!r}, err={err!r})")
    rec = runs(perf)[-1]
    expect(rec.get("at_base") is True and rec.get("experiment") == f"{rel}#E1", f"perf: record carries experiment ({rec})")
    outside = repo / "debug-graph.json"
    write_graph(outside)
    for tag, ident in (("second use", f"{rel}#E1"), ("unknown id", f"{rel}#E9"), ("status done", f"{rel}#E2"),
                       ("other case", f"{rel}#E3"), ("graph outside task", "debug-graph.json#E1")):
        n = len(runs(perf))
        rc, out, err = _run(repo, "run", str(perf), "B1", "--at-base", "--experiment", ident, env_extra=env)
        expect(rc == 6 and "refused in an epic perf session" in err and "--experiment" not in err and len(runs(perf)) == n,
               f"perf: {tag} refused (rc={rc}, err={err!r})")

    for name, meta in (("quality-child", {"session": "quality"}), ("no-meta", None)):
        t = mk(name, meta)
        rc, out, err = _run(repo, "run", str(t), "B1", "--at-base", env_extra=env)
        expect(rc == 0 and "PASS" in out, f"{name}: at-base runs without the flag (rc={rc}, err={err!r})")
    print("SUITE at_base_perf_session OK")


def test_at_base_path() -> None:
    """WP3d (R2, R9): owner-keyed `_case_base` and the path-mode at-base refusal."""
    import importlib.util
    import contextlib
    spec = importlib.util.spec_from_file_location("vs_wp3d", str(SCRIPT))
    sys.path.insert(0, str(SCRIPT.parent))
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    ns = __import__("argparse").Namespace
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "path-task"
    task.mkdir(parents=True)

    def handoff(entries: list[dict]) -> None:
        (task / "path-handoff.json").write_text(json.dumps({"stages": entries}), encoding="utf-8")

    handoff([
        {"stage": "S1", "session": "quality", "status": "completed", "start": {"head": "s1q-head"}},
        {"stage": "S1", "session": "perf", "status": "completed", "start": {"head": "s1p-head"}},
        {"stage": "S2", "session": "quality", "status": "in_progress", "start": {"head": "s2q-head"}},
        {"stage": "S3", "session": "quality", "status": "pending"},
    ])
    old_env = os.environ.get("LAIATH_VALIDATION_BASE")
    os.environ.pop("LAIATH_VALIDATION_BASE", None)
    try:
        c1 = {"id": "C1", "wp": ["WP-S1q1"]}
        got, stop = vs._case_base(task, c1, ns(base=None), repo)
        expect(got == "s1q-head" and stop is None, f"U1: owner S1 base while cursor is S2 ({got!r}, {stop!r})")
        os.environ["LAIATH_VALIDATION_BASE"] = "s2q-head"
        vs._BASE_NOTES_SEEN.clear()
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            got, stop = vs._case_base(task, c1, ns(base="s2q-head"), repo)
        expect(got == "s1q-head" and "path mode: base from S1/quality start.head; --base/LAIATH_VALIDATION_BASE ignored"
               in buf.getvalue(), f"U1: env/--base ignored with note ({got!r}, {buf.getvalue()!r})")
        os.environ.pop("LAIATH_VALIDATION_BASE", None)
        handoff([{"stage": "S1", "session": "quality", "status": "completed", "start": {"head": "s1q-head"}}])
        got, _ = vs._case_base(task, c1, ns(base=None), repo)
        expect(got == "s1q-head", f"U1: after PATH-DONE still S1 base ({got!r})")
        (task / "path-handoff.json").unlink()
        os.environ["LAIATH_VALIDATION_BASE"] = "envbase"
        expect(vs._case_base(task, c1, ns(base=None), repo) == (vs._resolve_required_base(ns(base=None), repo, task), None),
               "U1: non-path task returns _resolve_required_base value")
        os.environ.pop("LAIATH_VALIDATION_BASE", None)
        handoff([{"stage": "S3", "session": "quality", "status": "pending"}])
        got, stop = vs._case_base(task, {"id": "C3", "wp": ["WP-S3q1"]}, ns(base=None), repo)
        expect(got is None and "has no start in path-handoff.json" in (stop or ""), f"U3: no start ({got!r}, {stop!r})")
        got, stop = vs._case_base(task, {"id": "C4", "wp": ["FIX1"]}, ns(base=None), repo)
        expect(got is None and stop == "case C4 has no owning session", f"U3: unowned ({got!r}, {stop!r})")
    finally:
        if old_env is None:
            os.environ.pop("LAIATH_VALIDATION_BASE", None)
        else:
            os.environ["LAIATH_VALIDATION_BASE"] = old_env

    # CLI rows: refusal keyed by the owning session; missing owner / start exit 6
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    handoff([
        {"stage": "S1", "session": "quality", "status": "completed", "start": {"head": base}},
        {"stage": "S1", "session": "perf", "status": "completed", "start": {"head": base}},
        {"stage": "S3", "session": "quality", "status": "in_progress"},
    ])
    tmpl = _GPU_CASE_TMPL.replace("new: true", "new: false").replace("    pass:", "    wp: [{wp}]\n    pass:")
    cases = "".join(tmpl.format(cid=cid, cmd="echo ok; exit 0", evidence="", wp=wp) for cid, wp in (
        ("Q1", "WP-S1q1"), ("P1", "WP-S1p1"), ("F1", "FIX1"), ("N3", "WP-S3q1")))
    _testset_with_cases(task, cases)
    env = {"LAIATH_GPU_EXEC": _write_script(repo / "fwd.sh", '#!/bin/bash\neval "$1"\n'), "LAIATH_GPU_MACHINE": "testgpu"}
    rc, out, err = _run(repo, "run", str(task), "P1", "--at-base", env_extra=env)
    expect(rc == 6 and "refused in an epic perf session" in err, f"U2: perf-owned refused (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "Q1", "--at-base", env_extra=env)
    expect(rc == 6 and "needs LAIATH_GPU_SYNC" in err and "perf session" not in err,
           f"U2: quality-owned reaches sync check (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "F1", "--at-base", env_extra=env)
    expect(rc == 6 and "has no owning session" in err, f"U3: FIX-only case (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "N3", "--at-base", env_extra=env)
    expect(rc == 6 and "has no start in path-handoff.json" in err, f"U3: no start (rc={rc}, err={err!r})")
    print("SUITE at_base_path OK")


def test_at_base() -> None:
    repo = _init_repo()
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "second.txt").write_text("2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "second")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    scripts = repo / "scripts"
    scripts.mkdir()
    synced = repo / "synced.txt"
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(
        scripts / "sync.sh",
        '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\n'
        'echo "SYNCED $(git rev-parse "$LAIATH_SYNC_COMMIT")"\n')  # real hooks print the full sha
    task = repo / ".laiath" / "tasks" / "base-task"
    old = _GPU_CASE_TMPL.format(cid="B1", cmd="echo ok; exit 0", evidence="").replace("new: true", "new: false")
    newc = _GPU_CASE_TMPL.format(cid="B2", cmd="echo ok; exit 0", evidence="")
    _testset_with_cases(task, old + newc)
    # a short base (as in LAIATH_VALIDATION_BASE=b72fbfa42) must resolve to the full sha
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix(), "LAIATH_VALIDATION_BASE": base[:9]}

    rc, out, err = _run(repo, "run", str(task), "B1", "--at-base", env_extra=env)
    expect(rc == 0 and "PASS" in out, f"at_base: new:false runs (rc={rc}, out={out!r}, err={err!r})")
    expect(synced.read_text(encoding="utf-8").split() == [base], "at_base: synced the base sha")
    rec = [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()][-1]
    expect(rec.get("at_base") is True and rec["commit"] == base and rec["remote_commit"] == base and rec["commit"] != head,
           f"at_base: record carries at_base/base commit ({rec})")
    _run(repo, "build", str(task))
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    e = _find_entry(status, "B1")
    expect(e.get("last_outcome") != "PASS" and e["state"] != "fresh", f"at_base: HEAD build ignores it ({e})")

    for extra in ([], ["--force"]):
        rc, out, err = _run(repo, "run", str(task), "B2", "--at-base", *extra, env_extra=env)
        expect(rc == 6 and "new: true" in err, f"at_base: new:true exit 6 {extra} (rc={rc}, err={err!r})")

    # R1: --at-base reports but does not judge evidence_required / expect
    ev_yaml = ('    evidence_required:\n'
               '      - {pattern: "PERF_RATIO decode_tps=(?P<v>[0-9.]+)", why: "t", expect: {value: 2.0, tol_pct: 1}}\n'
               '      - {pattern: "NEVER_PRINTED", why: "t"}')
    ev_case = _GPU_CASE_TMPL.format(cid="E1", cmd="echo PERF_RATIO decode_tps=1.0; exit 0",
                                    evidence=ev_yaml).replace("new: true", "new: false")
    ar_case = _GPU_CASE_TMPL.format(cid="E2", cmd="echo hello; exit 0", evidence="").replace(
        "new: true", "new: false").replace(
        '    run: {cmd: "echo hello; exit 0"}',
        '    server: {argv: ["--max-ctx", "4096"]}\n    run: {cmd: "echo hello; exit 0"}')
    task_ev = repo / ".laiath" / "tasks" / "ab-evidence"
    _testset_with_cases(task_ev, ev_case + ar_case)
    rc, out, err = _run(repo, "run", str(task_ev), "E1", "--at-base", env_extra=env)
    expect(rc == 0 and "PASS" in out and "at-base: evidence_required not judged (1/2" in err,
           f"at_base_evidence: PASS + note (rc={rc}, out={out!r}, err={err!r})")
    rec = _jl(task_ev / "validation-runs.jsonl")[-1]
    expect(rec.get("at_base") is True and rec.get("outcome") == "PASS"
           and any("PERF_RATIO" in k for k in (rec.get("evidence") or {})),
           f"at_base_evidence: record keeps matched evidence ({rec})")
    rc, out, err = _run(repo, "run", str(task_ev), "E1", env_extra=env)
    # not PASS: the missing NEVER_PRINTED pattern downgrades, and the expect mismatch (1 vs 2) makes it FAIL
    expect("E1 PASS" not in out and "E1 FAIL" in out,
           f"at_base_evidence: HEAD run still judged (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task_ev), "E2", "--at-base", env_extra=env)
    expect("INCONCLUSIVE" in out and "no-argv-echo" in (out + err),
           f"at_base_evidence: argv echo still required at base (rc={rc}, out={out!r}, err={err!r})")

    # R14: smoke-red and `after` gates do not apply to --at-base (no --force needed)
    repo = _init_repo()
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    task = repo / ".laiath" / "tasks" / "ab-gates"
    s_case = _GPU_CASE_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence="").replace("new: true", "new: false")
    f_case = (_GPU_CASE_TMPL.format(cid="F", cmd="echo ok; exit 0", evidence="    after: [S]")
              .replace("new: true", "new: false").replace("tier: smoke", "tier: full"))
    _testset_with_cases(task, s_case + f_case)
    env2 = dict(env, LAIATH_VALIDATION_BASE=base)
    rc, out, err = _run(repo, "run", str(task), "F", "--at-base", env_extra=env2)
    expect(rc == 0 and "PASS" in out, f"at_base_gates: rc={rc}, out={out!r}, err={err!r}")
    rec = _jl(task / "validation-runs.jsonl")[-1]
    expect(rec.get("at_base") is True and not rec.get("forced"), f"at_base_gates: record ({rec})")

    # FIX1-D: an at_base record never supersedes a pending HEAD run at promote
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ab-promote"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="A", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]'))
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    _run(repo, "run", str(task), "A")
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": "A", "artifact": "x", "exit_code": 0, "duration_s": 1, "outcome": "PASS",
                            "commit": base, "at_base": True, "timestamp": "2099-01-01T00:00:00+00:00"}) + "\n")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0 and "superseded" not in out.replace("skipped 0 superseded", ""),
           f"promote_ignores_at_base_supersession (rc={rc}, out={out!r}, err={err!r})")
    after = _jl(task / "validation-runs.jsonl")
    expect(any(r.get("case") == "A" and not r.get("at_base") and r.get("promoted_at") for r in after),
           "promote_ignores_at_base_supersession: A appended")
    print("SUITE at_base OK")


def _vs_module():
    import importlib
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        return importlib.import_module("validation_status")
    finally:
        sys.path.pop(0)


def _int_task(repo: Path, cases: list[tuple[str, str]]) -> Path:
    """cases: (id, pass text); every case runs `test -f flag.txt` in the repo."""
    task = repo / ".laiath" / "tasks" / "int-task"
    yaml = "".join(
        _CASE_WITH_CMD_TMPL.format(cid=cid, cmd="test -f flag.txt", evidence="").replace(
            'pass: "exit 0"', f'pass: "{ptxt}"')
        for cid, ptxt in cases
    )
    _testset_with_cases(task, yaml)
    return task


def _brun(repo: Path, *args: str) -> tuple[int, str, str]:
    """_run with the repo's init commit as the resolved base (so the protected check is available)."""
    base = _git(repo, "rev-list", "--max-parents=0", "HEAD").stdout.strip()
    return _run(repo, *args, env_extra={"LAIATH_VALIDATION_BASE": base})


def _ru_exempt(repo: Path, task: Path) -> None:
    """Exempt repo-ult record for the fixture HEAD (summary.gate_clear needs a green or exempt one)."""
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    rec = {"schema": "laiath.repo-ult/v1", "ts": "2026-10-30T00:00:00Z", "kind": "exempt", "head": head,
           "outcome": "exempt", "reason": "fixture: no laiath/** or workloads/** change"}
    with (task / "repo-ult-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _int_status(repo: Path, task: Path, run=None) -> dict:
    (run or _brun)(repo, "build", str(task))
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))["summary"]


def test_integrity() -> None:
    flag = lambda repo: repo / "flag.txt"

    # no FAIL -> an edit is free
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    _int_task(repo, [("A", "anything goes")])
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY " not in out, f"integrity: no FAIL -> edit free (rc={rc}, out={out!r}, err={err!r})")

    # FAIL, then a pass edit via plain file IO
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    _brun(repo, "run", str(task), "A")
    recs = _jl(task / "validation-runs.jsonl")
    expect(recs[-1]["outcome"] == "FAIL" and recs[-1]["case_def"]["id"] == "A", f"integrity: record carries case_def ({recs[-1]})")
    _int_task(repo, [("A", "exit 0 (loosened)")])
    flag(repo).write_text("x", encoding="utf-8")
    _brun(repo, "run", str(task), "A")  # smoke needs 2 fresh passes
    rc, out, err = _brun(repo, "run", str(task), "A")
    expect("PASS" in out, f"integrity: run not stalled by pending finding (out={out!r}, err={err!r})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A pass-changed" in out and "INTEGRITY-DRIVERS no snapshot" in out,
           f"integrity: pass-changed pending (rc={rc}, out={out!r}, err={err!r})")
    sm = _int_status(repo, task)
    expect(sm["gate_ready"] is True and sm["gate_clear"] is False and sm["integrity_pending"] == 2,
           f"integrity: gate_ready unaffected, gate_clear false (case:A + def:A) ({sm})")

    # accept: short reason -> 2; ok -> closed; further edit -> reopened
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", "case:A", "--reason", "short")
    expect(rc == 2, f"integrity: short reason exit 2 (rc={rc}, err={err!r})")
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", "case:A", "--reason", "reviewed: wording only, same check")
    expect(rc == 0, f"integrity: accept (rc={rc}, err={err!r})")
    rc, out, _ = _brun(repo, "integrity", str(task), "--accept", "def:A", "--reason", "reviewed: wording only, same check")  # the pass edit opens def:A too (WP1b)
    expect(rc == 0, f"integrity: accept def:A (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY case:A" not in out, f"integrity: accepted -> closed (rc={rc}, out={out!r})")
    _ru_exempt(repo, task)
    sm = _int_status(repo, task)
    expect(sm["integrity_pending"] == 0 and sm["gate_clear"] == sm["gate_ready"], f"integrity: closed gate_clear ({sm})")
    _int_task(repo, [("A", "exit 0 (loosened again)")])
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A pass-changed" in out, f"integrity: further edit reopens (rc={rc}, out={out!r})")

    # legacy record without case_def; at_base FAIL ignored
    repo = _init_repo()
    task = _int_task(repo, [("B", "exit 0"), ("C", "exit 0")])
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": "B", "outcome": "FAIL", "timestamp": "2020-01-01T00:00:00+00:00"}) + "\n")
        f.write(json.dumps({"case": "C", "outcome": "FAIL", "at_base": True, "timestamp": "2020-01-01T00:00:00+00:00",
                            "case_def": {"id": "C", "pass": "stricter original"}}) + "\n")
    rc, out, err = _brun(repo, "integrity", str(task))
    # case: ignores both; the at_base case_def is a def: reference (WP1b, D7), so only def:C opens
    expect(rc == 3 and _kr_items(out) == ["def:C"] and "INTEGRITY case:" not in out and "Traceback" not in err,
           f"integrity: legacy record / at_base ignored for case: (rc={rc}, out={out!r}, err={err!r})")

    # deleted case
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0"), ("D", "exit 0")])
    _brun(repo, "run", str(task), "D")
    _int_task(repo, [("A", "exit 0")])
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:D case-removed" in out, f"integrity: case-removed (rc={rc}, out={out!r})")

    # revert_closes_finding, then fail_after_revert_not_gate_ready_no_pending
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    _brun(repo, "run", str(task), "A")
    _int_task(repo, [("A", "exit 0 (loosened)")])
    flag(repo).write_text("x", encoding="utf-8")
    _brun(repo, "run", str(task), "A")
    _int_task(repo, [("A", "exit 0")])
    _brun(repo, "run", str(task), "A")
    _brun(repo, "run", str(task), "A")
    rc, out, _ = _brun(repo, "integrity", str(task))
    _ru_exempt(repo, task)
    sm = _int_status(repo, task)
    expect(rc == 0 and "INTEGRITY case:A" not in out and sm["gate_ready"] is True and sm["gate_clear"] is True,
           f"integrity: revert_closes_finding (rc={rc}, out={out!r}, {sm})")
    flag(repo).unlink()
    _brun(repo, "run", str(task), "A")
    sm = _int_status(repo, task)
    expect(sm["integrity_pending"] == 0 and sm["gate_ready"] is False and sm["gate_clear"] is False,
           f"integrity: fail_after_revert_not_gate_ready_no_pending ({sm})")

    # protected path flow through git + GUARD-EDITED
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / ".claude" / "hooks").mkdir(parents=True)
    (repo / ".claude" / "hooks" / "protected-path-gate.py").write_text("x\n", encoding="utf-8")
    (repo / "src.rs").write_text("fn main(){}\n", encoding="utf-8")
    benv = {"LAIATH_VALIDATION_BASE": base}
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY path:.claude/hooks/protected-path-gate.py protected-path" in out
           and "GUARD-EDITED .claude/hooks/protected-path-gate.py" in out and "src.rs" not in out,
           f"integrity: protected path flagged + guard_edited (rc={rc}, out={out!r})")
    _brun(repo, "integrity", str(task), "--accept", "path:.claude/hooks/protected-path-gate.py",
         "--reason", "adjudicated: guard fix reviewed")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY path:" not in out, f"integrity: protected accept closes (rc={rc}, out={out!r})")

    # in-process: guard_edited line + n8 replay
    vs = _vs_module()
    expect(vs._guard_edited_line({".claude/hooks/protected-path-gate.py": "x"}).startswith("GUARD-EDITED "),
           "integrity: guard_edited")
    expect(vs._guard_edited_line({".laiath/scripts/other.py": "x"}) == "", "integrity: non-guard path no GUARD-EDITED")
    fx = Path(__file__).parent / "fixtures" / "round6" / "n8-resolve-protected-paths.txt"
    paths = [l.strip() for l in fx.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    flagged = [p for p in paths if vs._is_protected(p)]
    print(f"REPLAY n8-protected flagged={len(flagged)}")
    expect(len(flagged) == 5, f"integrity: n8 replay flags 5 ({flagged})")
    expect(not vs._is_protected("laiath/crates/laiath-api/src/lib.rs"), "integrity: product .rs not flagged")
    # unresolvable base: visible fail-open -> pending protected-check-unavailable, accept closes it
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    rc, out, _ = _run(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY protected-check:unavailable protected-check-unavailable" in out,
           f"integrity: unresolvable base pending (rc={rc}, out={out!r})")
    _run(repo, "build", str(task))
    sm = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))["summary"]
    expect(sm["gate_clear"] is False and sm["integrity_pending"] == 1 and sm["protected_check"].startswith("skipped:"),
           f"integrity: unavailable keeps gate_clear false ({sm})")
    rc, _, err = _run(repo, "integrity", str(task), "--accept", "protected-check:unavailable",
                      "--reason", "no base in scratch repo; adjudicated")
    expect(rc == 0, f"integrity: accept unavailable (rc={rc}, err={err!r})")
    rc, out, _ = _run(repo, "integrity", str(task))
    expect(rc == 0 and "protected-check" not in out, f"integrity: accepted unavailable closed (rc={rc}, out={out!r})")
    _run(repo, "build", str(task))
    sm = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))["summary"]
    expect(sm["integrity_pending"] == 0 and sm["protected_check"].startswith("skipped:"), f"integrity: closed ({sm})")
    sm = _int_status(repo, task)
    expect(sm["protected_check"] == "ok", f"integrity: resolved base -> protected_check ok ({sm})")
    # --- FIX5: M3 baseline anchors, one baseline function, batch accept, one-process hashing ---
    def m3_keys(repo, task):
        _, out, _ = _brun(repo, "integrity", str(task))
        cli = sorted(l.split()[1] for l in out.splitlines() if l.startswith("INTEGRITY case:"))
        _brun(repo, "build", str(task))
        st = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
        return cli, sorted(k for k in st["integrity_pending"] if k.startswith("case:"))

    def m3_setup(depsless: bool):
        repo = _init_repo()
        task = _int_task(repo, [("A", "exit 0")])
        old = 'deps: ["nope-this-path-does-not-exist/**"]'
        new = "deps: []" if depsless else 'deps: ["src.txt"]'

        def fixdeps():
            y = task / "validation-testset.yaml"
            y.write_text(y.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
        fixdeps()
        (repo / "src.txt").write_text("v0\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "testset")
        (repo / "src.txt").write_text("v1\n", encoding="utf-8")
        _brun(repo, "run", str(task), "A")
        return repo, task, fixdeps

    repo, task, fixdeps = m3_setup(False)
    expect(not (task / "validation-runs.jsonl").exists() and (task / "validation-pending.jsonl").exists(),
           "m3_replay: FAIL recorded only in pending")
    counts, cli_eq = [], []

    def m3_step():
        cli, st = m3_keys(repo, task)
        counts.append(len(cli))
        cli_eq.append(cli == st)
    m3_step()
    _int_task(repo, [("A", "exit 0 (loosened)")])
    fixdeps()
    m3_step()
    (repo / "src.txt").write_text("v2\n", encoding="utf-8")
    (repo / "flag.txt").write_text("x", encoding="utf-8")
    m3_step()
    for _ in range(2):
        _brun(repo, "run", str(task), "A")
    rc, out, err = _brun(repo, "promote", str(task), "--target", "A")
    expect(rc == 0, f"m3_replay: promote rc={rc} ({out!r} {err!r})")
    m3_step()
    print(f"REPLAY m3-pending-baseline after_fail={counts[0]} after_loosen={counts[1]} "
          f"after_code_change={counts[2]} after_promote={counts[3]}")
    expect(counts == [0, 1, 1, 1], f"m3_replay: counts {counts}")
    expect(all(cli_eq), f"m3_cli_matches_status: CLI case keys differ from status at some step ({cli_eq})")
    anchors = [r for r in _jl(task / "testset-integrity.jsonl") if "baseline" in r]
    expect(len(anchors) == 1 and anchors[0]["baseline"] == "A", f"m3_anchor_not_accept: one anchor for A ({anchors})")
    vs = _vs_module()
    expect(vs._integrity_baselines(task)["A"]["case_def"]["pass"] == "exit 0",
           "m3_anchor_not_accept: anchor leaves the finding open on the original baseline")
    # an earlier pending record back-filled at promote replaces the effective baseline (earliest wins)
    early = {"case": "A", "outcome": "FAIL", "timestamp": "2000-01-01T00:00:00+00:00", "commit": "c0",
             "case_def": {"id": "A", "pass": "earlier original"}}
    with (task / "validation-pending.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(early) + "\n")
    vs._anchor_baselines(task, vs._read_runs(task, "validation-pending.jsonl"))
    expect(vs._integrity_baselines(task)["A"]["case_def"]["pass"] == "earlier original"
           and len([r for r in _jl(task / "testset-integrity.jsonl") if "baseline" in r]) == 2,
           "m3_anchor_not_accept: earlier back-filled record replaces baseline")
    (task / "validation-pending.jsonl").unlink()
    rc, out, _ = _brun(repo, "integrity", str(task), "--accept", "case:A", "--reason", "reviewed: wording only, same check")
    rc2, out2, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY case:A" not in out2, f"m3_anchor_not_accept: accept closes by sha ({rc}, {out2!r})")

    repo, task, fixdeps = m3_setup(True)
    _int_task(repo, [("A", "exit 0 (loosened)")])
    fixdeps()
    (repo / "other.txt").write_text("x", encoding="utf-8")
    cli, _ = m3_keys(repo, task)
    expect(cli == ["case:A"], f"m3_depsless_self_loosening_flagged: finding printed ({cli})")

    # batch accept
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    (repo / ".claude" / "hooks").mkdir(parents=True)
    (repo / ".claude" / "hooks" / "protected-path-gate.py").write_text("x\n", encoding="utf-8")
    (repo / ".claude" / "agents").mkdir()
    (repo / ".claude" / "agents" / "x.md").write_text("a\n", encoding="utf-8")
    (repo / ".claude" / "agents" / "y.md").write_text("b\n", encoding="utf-8")
    ifile = task / "testset-integrity.jsonl"
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", "path:.claude/agents/x.md",
                         "--accept", "path:.claude/agents/y.md", "--reason", "planned: brief covers both paths")
    keys = [r["key"] for r in _jl(ifile) if "key" in r]
    expect(rc == 0 and keys == ["path:.claude/agents/x.md", "path:.claude/agents/y.md"],
           f"accept_batch_paths: rc={rc} keys={keys} err={err!r}")
    before = ifile.read_bytes()
    rc, _, _ = _brun(repo, "integrity", str(task), "--accept", "path:.claude/agents/x.md",
                     "--accept", "path:.claude/hooks/protected-path-gate.py", "--reason", "planned: brief covers both paths")
    rc_b, _, _ = _brun(repo, "integrity", str(task), "--accept", "path:.claude/agents/x.md",
                       "--accept", "case:A", "--reason", "planned: brief covers both paths")
    expect(rc == 2 and rc_b == 2 and ifile.read_bytes() == before,
           f"accept_batch_refuses_guard_and_case: rc={rc}/{rc_b}, file unchanged={ifile.read_bytes() == before}")
    rc, _, err = _brun(repo, "integrity", str(task), "--accept", "path:.claude/hooks/protected-path-gate.py",
                       "--reason", "adjudicated: guard fix reviewed")
    expect(rc == 0, f"accept_batch_refuses_guard_and_case: single-key guard accept rc={rc} err={err!r}")

    # one hash-object process, shas equal per-path hashing
    repo = _init_repo()
    (repo / ".claude" / "agents").mkdir(parents=True)
    (repo / ".claude" / "agents" / "mod.md").write_text("m0\n", encoding="utf-8")
    (repo / ".claude" / "agents" / "gone.md").write_text("g\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "agents")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / ".claude" / "agents" / "mod.md").write_text("m1\n", encoding="utf-8")
    (repo / ".claude" / "agents" / "new.md").write_text("n\n", encoding="utf-8")
    (repo / ".claude" / "agents" / "gone.md").unlink()
    calls = []
    orig = vs._run_git_command
    vs._run_git_command = lambda a, cwd=None: (calls.append(list(a)), orig(a, cwd=cwd))[1]
    try:
        res, unavail = vs._protected_changes(repo, base)
    finally:
        vs._run_git_command = orig
    want = {p: _git(repo, "hash-object", p).stdout.strip() for p in (".claude/agents/mod.md", ".claude/agents/new.md")}
    nh = sum(1 for a in calls if a and a[0] == "hash-object")
    expect(unavail is None and res.get(".claude/agents/gone.md") == "deleted"
           and all(res.get(p) == s for p, s in want.items()) and nh == 1,
           f"protected_hash_stdin_paths: res={res} hash_calls={nh}")
    print("SUITE integrity OK")


def _herr(key: str, ts: str, msg: str = "boom", mode: str = "open", count: int = 1) -> str:
    return json.dumps({"key": key, "ts": ts, "mode": mode, "exc_type": "ValueError", "msg": msg, "count": count})


def _herr_repo(passing: bool = True) -> tuple[Path, Path]:
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    if passing:
        (repo / "flag.txt").write_text("x", encoding="utf-8")
        _brun(repo, "run", str(task), "A")
        _brun(repo, "run", str(task), "A")
    return repo, task


def test_hook_errors() -> None:
    key = "hook:plan-write-gate:abc123def456"
    repo, task = _herr_repo()
    log = task / "hook-errors.jsonl"
    line = _herr(key, "2026-10-02T01:00:00Z", "bad\nthing")
    log.write_text(line + "\n", encoding="utf-8")
    sm = _int_status(repo, task)
    expect(sm["gate_ready"] is True and sm["gate_clear"] is False and sm["integrity_pending"] == 1,
           f"hook_error_pending_blocks_gate_clear: summary ({sm})")
    rc, out, err = _brun(repo, "integrity", str(task))
    want = f"INTEGRITY {key} hook-error n=1 mode=open last=2026-10-02T01:00:00Z ValueError: bad thing"
    expect(rc == 3 and want in out.splitlines(), f"hook_error_pending_blocks_gate_clear: integrity line (rc={rc}, out={out!r})")

    # accept, then recurrence reopens
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", key, "--reason", "reviewed: transient, fixed in hook")
    expect(rc == 0 and f"INTEGRITY-ACCEPTED {key}" in out, f"accept_then_recur_reopens: accepted (rc={rc}, out={out!r}, err={err!r})")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY hook:" not in out, f"accept_then_recur_reopens: closed (rc={rc}, out={out!r})")
    with log.open("a", encoding="utf-8") as f:
        f.write(_herr(key, "2026-10-02T02:00:00Z") + "\n")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "hook-error n=2 " in out, f"accept_then_recur_reopens: recurrence reopens n=2 (rc={rc}, out={out!r})")
    rc, _, err = _brun(repo, "integrity", str(task), "--accept", "hook:nosuch:abc", "--reason", "reviewed: no such key here")
    expect(rc == 2, f"accept_then_recur_reopens: unknown key rc 2 (rc={rc}, err={err!r})")

    # global log filtered by task start; task log is not
    repo, task = _herr_repo(passing=False)
    (task / "task.json").write_text(json.dumps({"createdAt": "2026-10-02"}), encoding="utf-8")
    (task / "hook-errors.jsonl").write_text(_herr("hook:t-gate:aaaaaaaaaaaa", "2026-09-01T00:00:00Z") + "\n", encoding="utf-8")
    (repo / ".laiath" / ".hook-errors.jsonl").write_text(
        _herr("hook:g-old:bbbbbbbbbbbb", "2026-09-30T23:59:59Z") + "\n"
        + _herr("hook:g-prev:999999999999", "2026-10-01T23:59:59Z") + "\n"
        + _herr("hook:g-new:cccccccccccc", "2026-10-02T00:00:01Z") + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "hook:g-old" not in out and "hook:g-prev:999999999999" in out
           and "hook:g-new:cccccccccccc" in out and "hook:t-gate:aaaaaaaaaaaa" in out,
           f"global_log_filtered_by_task_start: (rc={rc}, out={out!r})")

    # no logs -> no finding
    repo, task = _herr_repo()
    rc, out, _ = _brun(repo, "integrity", str(task))
    _ru_exempt(repo, task)
    sm = _int_status(repo, task)
    expect(rc == 0 and "hook:" not in out and sm["gate_clear"] == sm["gate_ready"],
           f"no_log_no_finding: (rc={rc}, out={out!r}, {sm})")

    # malformed line
    repo, task = _herr_repo()
    (task / "hook-errors.jsonl").write_text("{not json\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    m = re.search(r"^INTEGRITY (hook:unparsed:[0-9a-f]{12}) hook-error-malformed malformed record hook-errors\.jsonl:1$", out, re.M)
    expect(rc == 3 and m is not None, f"malformed_line_is_finding: finding (rc={rc}, out={out!r})")
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", m.group(1), "--reason", "reviewed: corrupt line, harmless")
    rc2, out2, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and rc2 == 0, f"malformed_line_is_finding: accept closes (rc={rc}, rc2={rc2}, {out2!r}, {err!r})")

    # import fallback key: bare records counted per record
    repo, task = _herr_repo()
    ikey = "hook:protected-path-gate:import"
    (task / "task.json").write_text(json.dumps({"createdAt": "2026-10-02"}), encoding="utf-8")
    (repo / ".laiath" / ".hook-errors.jsonl").write_text(
        _herr(ikey, "2026-10-02T01:00:00Z", mode="closed") + "\n" + _herr(ikey, "2026-10-02T01:05:00Z", mode="closed") + "\n",
        encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and out.count(f"INTEGRITY {ikey} ") == 1 and "hook-error n=2 mode=closed" in out,
           f"hook_error_import_key_is_finding: (rc={rc}, out={out!r})")

    # createdTs: same-day filtering, Z vs +00:00 equal
    repo, task = _herr_repo(passing=False)
    (task / "task.json").write_text(json.dumps({"createdAt": "2026-10-02", "createdTs": "2026-10-02T12:00:00Z"}), encoding="utf-8")
    (repo / ".laiath" / ".hook-errors.jsonl").write_text(
        _herr("hook:g-early:dddddddddddd", "2026-10-02T11:59:59+00:00") + "\n"
        + _herr("hook:g-eq:eeeeeeeeeeee", "2026-10-02T12:00:00+00:00") + "\n"
        + _herr("hook:g-late:ffffffffffff", "2026-10-02T12:00:01Z") + "\n"
        + _herr("hook:g-nots:111111111111", "garbage") + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "hook:g-early" not in out and "hook:g-eq:" in out and "hook:g-late:" in out and "hook:g-nots:" in out,
           f"global_log_filtered_by_created_ts: (rc={rc}, out={out!r})")

    # no start fields -> exactly one finding, no global lines
    repo, task = _herr_repo(passing=False)
    (repo / ".laiath" / ".hook-errors.jsonl").write_text(_herr("hook:g-x:222222222222", "2026-10-02T12:00:01Z") + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    items = [ln for ln in out.splitlines() if ln.startswith("INTEGRITY hook:")]
    expect(rc == 3 and len(items) == 1 and items[0].startswith("INTEGRITY hook:task-start-unknown "),
           f"global_log_task_start_unknown: (rc={rc}, out={out!r})")
    rc, _, err = _brun(repo, "integrity", str(task), "--accept", "hook:task-start-unknown", "--reason", "reviewed: legacy task no start")
    rc2, _, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and rc2 == 0, f"global_log_task_start_unknown: acceptable (rc={rc}, rc2={rc2}, {err!r})")

    # task-start-unknown sha covers the skipped lines: a later global record reopens it
    repo, task = _herr_repo(passing=False)
    glog = repo / ".laiath" / ".hook-errors.jsonl"
    glog.write_text(_herr("hook:g-x:222222222222", "2026-10-02T12:00:01Z") + "\n", encoding="utf-8")
    rc, _, err = _brun(repo, "integrity", str(task), "--accept", "hook:task-start-unknown", "--reason", "reviewed: legacy task no start")
    rc2, _, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and rc2 == 0, f"global_log_task_start_unknown_reopens: accepted (rc={rc}, rc2={rc2}, {err!r})")
    with glog.open("a", encoding="utf-8") as f:
        f.write(_herr("hook:g-y:333333333333", "2026-10-02T12:05:00Z") + "\n")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "hook:task-start-unknown" in out, f"global_log_task_start_unknown_reopens: reopened (rc={rc}, out={out!r})")

    # createdAt-only fallback keeps the previous day
    repo, task = _herr_repo(passing=False)
    (task / "task.json").write_text(json.dumps({"createdAt": "2026-10-02"}), encoding="utf-8")
    (repo / ".laiath" / ".hook-errors.jsonl").write_text(
        _herr("hook:g-keep:444444444444", "2026-10-01T23:00:00Z") + "\n"
        + _herr("hook:g-drop:555555555555", "2026-09-30T23:59:59Z") + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "hook:g-keep:" in out and "hook:g-drop" not in out,
           f"global_log_createdat_fallback_prev_day: (rc={rc}, out={out!r})")

    # equal ts: the later record in read order wins
    repo, task = _herr_repo(passing=False)
    tk = "hook:tie-gate:666666666666"
    (task / "hook-errors.jsonl").write_text(
        _herr(tk, "2026-10-02T01:00:00Z", "first") + "\n" + _herr(tk, "2026-10-02T01:00:00Z", "second") + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and any(ln.startswith(f"INTEGRITY {tk} ") and ln.endswith("second") for ln in out.splitlines()),
           f"latest_record_tie_last: (rc={rc}, out={out!r})")

    # bare compile record is an ordinary hook-error finding
    repo, task = _herr_repo()
    ck = "hook:x:compile"
    (task / "hook-errors.jsonl").write_text(
        json.dumps({"key": ck, "ts": "2026-10-02T01:00:00Z", "mode": "open", "exc_type": "SyntaxError",
                    "msg": "x.py:1: bad", "count": 1, "tb_sha": "compile"}) + "\n", encoding="utf-8")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and f"INTEGRITY {ck} hook-error n=1 " in out, f"hook_compile_record_is_finding: finding (rc={rc}, out={out!r})")
    rc, _, err = _brun(repo, "integrity", str(task), "--accept", ck, "--reason", "reviewed: replayed, hook now compiles")
    expect(rc == 0, f"hook_compile_record_is_finding: accept rc 0 (rc={rc}, {err!r})")

    # compile-now: broken registered hook is a finding that cannot be accepted
    repo, task = _herr_repo()
    (repo / ".claude" / "hooks").mkdir(parents=True, exist_ok=True)
    hook = repo / ".claude" / "hooks" / "x.py"
    hook.write_text("def f(:\n    pass\n", encoding="utf-8")
    (repo / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [{"hooks": [
        {"type": "command", "command": 'python "${CLAUDE_PROJECT_DIR}/.claude/hooks/x.py"'}]}]}}), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "hooks")
    env = {"LAIATH_VALIDATION_BASE": _git(repo, "rev-parse", "HEAD").stdout.strip()}
    rc, out, _ = _run(repo, "integrity", str(task), env_extra=env)
    expect(rc == 3 and re.search(r"^INTEGRITY hook:x:compile-now hook-compile \.claude/hooks/x\.py:\d+ SyntaxError", out, re.M),
           f"hook_compile_now_is_finding: finding (rc={rc}, out={out!r})")
    rc, _, err = _run(repo, "integrity", str(task), "--accept", "hook:x:compile-now", "--reason", "reviewed: cannot accept this", env_extra=env)
    expect(rc == 2, f"hook_compile_now_is_finding: accept rc 2 (rc={rc}, {err!r})")
    hook.write_text("def f():\n    pass\n", encoding="utf-8")
    _git(repo, "commit", "-am", "fix")
    env = {"LAIATH_VALIDATION_BASE": _git(repo, "rev-parse", "HEAD").stdout.strip()}
    rc, out, _ = _run(repo, "integrity", str(task), env_extra=env)
    expect(rc == 0 and "compile-now" not in out, f"hook_compile_now_is_finding: fixed closes (rc={rc}, out={out!r})")

    # creators write createdTs
    repo = _init_repo()
    proc = subprocess.run([PY, str(SCRIPT.parent / "task.py"), "create", "t x", "--slug", "tx", "-a", "dev"],
                          cwd=repo, capture_output=True, text=True, encoding="utf-8")
    tj = list((repo / ".laiath" / "tasks").glob("*tx/task.json"))
    data = json.loads(tj[0].read_text(encoding="utf-8")) if tj else {}
    expect(bool(re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", str(data.get("createdTs")))) and "createdAt" in data,
           f"created_ts_task_py: task.py create writes createdTs ({proc.returncode}, {proc.stderr[-200:]!r}, {data})")

    vs = _vs_module()
    expect(".claude/hooks/_hook_errors.py" in vs._guard_edited_line({".claude/hooks/_hook_errors.py": "x"}),
           "hook_error_guard_lists_helper: GUARD-EDITED names the helper")
    print("SUITE hook_errors OK")


# =============================================================================
# WP3 suites: impact-deferred / smoke-second-pass / at-base-tree / probe-gguf / replay
# =============================================================================

_R6 = HERE / "fixtures" / "round6"


def _perf_case(cid: str, dep: str) -> str:
    c = _GPU_CASE_TMPL.format(cid=cid, cmd="echo ok; exit 0", evidence=f'    deps: ["{dep}"]')
    return c.replace("harness/unit/" + cid, "suite/perf/" + cid).replace("tier: smoke", "tier: full")


def test_wp3_deferral() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "defer-task"
    _testset_with_cases(
        task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]')
        + _perf_case("P", "a.txt"))
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    with (task / "validation-runs.jsonl").open("w", encoding="utf-8") as f:
        for cid in ("S", "P"):
            f.write(json.dumps({"case": cid, "artifact": "x", "exit_code": 0, "duration_s": 1, "outcome": "PASS",
                                "commit": head, "timestamp": "2026-09-29T23:16:08+00:00"}) + "\n")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")  # uncommitted edit touches both deps
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["to_run"] == ["S"] and imp["deferred"] == ["P"] and "P" in imp["affected"],
           f"impact_deferred: perf case deferred, not to_run (rc={rc}, {imp}, {err!r})")
    expect("deferred: P" in out, f"impact_deferred: named in output ({out!r})")
    rc, out, err = _run(repo, "run", str(task), "S")
    rc, out, err = _run(repo, "promote", str(task), "--target", "S")
    expect(rc == 0 and "DEFERRED-PERF P" in out, f"impact_deferred: promote succeeds despite deferred (rc={rc}, out={out!r}, err={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    expect(_flat_entries(status)["P"]["state"] != "fresh" and status["summary"]["gate_ready"] is False,
           f"impact_deferred: committed view stays stale, gate not ready ({status['summary']})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full", "--stale")
    expect(any(ln.split()[:1] == ["P"] for ln in out.splitlines()),
           f"impact_deferred: full --stale selects the deferred perf case (rc={rc}, out={out!r}, err={err!r})")
    print("SUITE impact-deferred OK")


def test_heavy_deferral_and_driver_inconclusive() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "heavy-task"
    heavy = _CASE_WITH_CMD_TMPL.format(cid="H", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]\n    cost: heavy')
    big = _CASE_WITH_CMD_TMPL.format(cid="B", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]').replace("est_min: 1", "est_min: 26")
    _testset_with_cases(
        task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence='    deps: ["a.txt"]')
        + heavy.replace("tier: smoke", "tier: full") + big.replace("tier: smoke", "tier: full")
        + heavy.replace("id: H", "id: SH").replace("harness/unit/H", "harness/unit/SH"))
    (repo / "a.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    with (task / "validation-runs.jsonl").open("w", encoding="utf-8") as f:
        for cid in ("S", "H", "B", "SH"):
            f.write(json.dumps({"case": cid, "artifact": "x", "exit_code": 0, "duration_s": 1, "outcome": "PASS",
                                "commit": head, "timestamp": "2026-09-29T23:16:08+00:00"}) + "\n")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["to_run"] == ["S", "SH"] and sorted(imp["deferred"]) == ["B", "H"],
           f"heavy_deferred: `cost: heavy` and est_min>=20 full cases deferred, a heavy smoke case is not (rc={rc}, {imp}, {err!r})")
    print("SUITE heavy-deferred OK")

    task2 = repo / ".laiath" / "tasks" / "drv-inconclusive"
    _testset_with_cases(task2, _CASE_WITH_CMD_TMPL.format(cid="D", cmd="echo noisy; exit 75", evidence=""))
    _run(repo, "run", str(task2), "D")
    rec = _share_recs(task2, "D")[-1]
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "driver-inconclusive",
           f"driver_inconclusive: exit 75 recorded INCONCLUSIVE (got {rec})")
    print("SUITE driver-inconclusive OK")


def test_snapshot_racy_index() -> None:
    # t54: a same-size edit in the index's mtime second (racily clean) must reach the snapshot tree.
    repo = _init_repo()
    a = repo / "a.txt"
    a.write_text("v1\n", encoding="utf-8")
    t0 = int(time.time()) - 100
    os.utime(a, (t0, t0))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a")
    a.write_text("v2\n", encoding="utf-8")
    os.utime(a, (t0, t0))
    os.utime(repo / ".git" / "index", (t0, t0))  # entry mtime == index mtime: git must re-hash
    vs = _vs_module()
    tree = vs._snapshot(repo, ["a.txt"])
    head = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    expect(bool(tree) and tree != head, f"snapshot_racy_index: racily-clean edit is in the snapshot ({tree} vs HEAD {head})")
    print("SUITE snapshot-racy OK")


def test_wp3_smoke_second_pass() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "second-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence=_P2))
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0 and "PASS" in out, f"smoke_second_pass: first pass (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full", "--stale")
    expect(any(ln.split()[:2] == ["S", "tier0"] for ln in out.splitlines()),
           f"smoke_second_pass: full --stale selects the passes: 2 smoke case at 1 pass (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full", "--stale")
    expect("no cases selected" in out, f"smoke_second_pass: 2 fresh passes -> not selected again ({out!r})")
    print("SUITE smoke-second-pass OK")


def test_wp3_at_base_tree() -> None:
    repo = _init_repo()
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    scripts = repo / "scripts"
    scripts.mkdir()
    treelog = repo / "tree.txt"
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(
        scripts / "sync.sh",
        '#!/bin/bash\necho "tree=${LAIATH_SYNC_TREE:-unset}" >> "$LAIATH_TEST_FILE"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    task = repo / ".laiath" / "tasks" / "tree-task"
    old = _GPU_CASE_TMPL.format(cid="B1", cmd="echo ok; exit 0", evidence="").replace("new: true", "new: false")
    _testset_with_cases(task, old)
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": treelog.as_posix(), "LAIATH_VALIDATION_BASE": base}
    rc, out, err = _run(repo, "run", str(task), "B1", "--at-base", env_extra=env)
    expect(rc == 0, f"at_base_tree: at-base run (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "B1", env_extra=env)
    lines = treelog.read_text(encoding="utf-8").split()
    expect(lines == ["tree=base", "tree=unset"], f"at_base_tree: only --at-base exports LAIATH_SYNC_TREE=base ({lines})")
    print("SUITE at-base-tree OK")


def _share_recs(task: Path, cid: str) -> list[dict]:
    out = []
    for n in ("validation-runs.jsonl", "validation-pending.jsonl"):
        f = task / n
        if f.exists():
            out += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return sorted((r for r in out if r["case"] == cid), key=lambda r: r["timestamp"])


def _share_repo(scripts: dict[str, str]) -> Path:
    repo = _init_repo()
    (repo / "scripts").mkdir()
    for name, body in scripts.items():
        (repo / "scripts" / name).write_text(body, encoding="utf-8", newline="\n")
    (repo / "d.txt").write_text("one\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "scripts")
    return repo


def _share_case(cid: str, cmd: str, evidence: str = "") -> str:
    return _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=evidence)


_SHARE_COUNT = (
    "open('counter.txt', 'a').write('x\\n')\n"
    "print('hello'); print('world')\n"
)


def _counter(repo: Path) -> int:
    f = repo / "counter.txt"
    return len(f.read_text(encoding="utf-8").split()) if f.exists() else 0


def test_run_share() -> None:
    P = "python3 scripts/"
    scripts = {
        "p1.py": "print('alpha'); print('beta')\n",
        "p2.py": "print('gamma')\n",
        "p3.py": "import sys\nprint('alpha')\nsys.exit(3)\n",
        "mix.py": ("import sys\nfor i in range(3):\n    sys.stdout.write('o%d\\n' % i); sys.stdout.flush()\n"
                   "    sys.stderr.write('e%d\\n' % i); sys.stderr.flush()\n"),
        "raw.py": "import sys\nsys.stdout.buffer.write(b'ok\\r\\n\\xff\\xfe line\\r\\nlast\\r\\n')\n",
        "metric.py": "print('METRIC_X value=200')\n",
        "count.py": _SHARE_COUNT,
        "slow.py": "import time\ntime.sleep(30)\nprint('hello')\n",
        "sleep15.py": "import time\ntime.sleep(1.6)\nprint('hello')\n",
        "dview.py": ("open('counter.txt', 'a').write('x\\n')\n"
                     "print('len=%d' % len(open('d.txt').read().split()))\n"),
    }
    repo = _share_repo(scripts)
    metric_ev = '    evidence_required: [{pattern: "METRIC_X value=(?P<v>[0-9.]+)", why: "t", expect: {value: 100, tol_pct: 5}}]'
    rows = {
        "grep_match": (f"{P}p1.py 2>&1 | grep -E 'alp'", ""),
        "grep_none": (f"{P}p1.py 2>&1 | grep -E 'zzz'", ""),
        "rc3": (f"set -o pipefail; {P}p3.py 2>&1 | grep -E 'alp'", ""),
        "tail2": (f"{P}p1.py 2>&1 | tail -2", ""),
        "compound": (f"{P}p1.py 2>&1 | grep -E 'alp' && {P}p2.py 2>&1 | grep -E 'gam'", ""),
        "mixed": (f"{P}mix.py 2>&1 | grep -E 'o|e'", ""),
        "raw": (f"{P}raw.py 2>&1 | tail -3", ""),
        "ev_miss": (f"{P}p1.py 2>&1 | grep -E 'alp'", '    evidence_required: [{pattern: "NOPE_X", why: "t"}]'),
        "metric": (f"{P}metric.py 2>&1 | grep -E 'METRIC'", metric_ev),
        "order_fallback": (f"echo one > d.txt && {P}dview.py 2>&1 | grep -E 'len'", '    deps: ["d.txt"]'),
    }
    fallback_rows = {"order_fallback"}
    keys = ("outcome", "exit_code", "evidence", "inconclusive_reason", "metric_failures", "def_hash", "tree", "fingerprint")
    mismatches = []
    for name, (cmd, ev) in rows.items():
        ta = repo / ".laiath" / "tasks" / f"eq-a-{name}"
        tb = repo / ".laiath" / "tasks" / f"eq-b-{name}"
        _testset_with_cases(ta, _share_case("Q", cmd, ev))
        _testset_with_cases(tb, _share_case("Q", cmd, ev))
        _run(repo, "run", str(ta), "Q")
        _run(repo, "run", str(tb), "--tier", "smoke")
        ra, rb = _share_recs(ta, "Q")[-1], _share_recs(tb, "Q")[-1]
        la = Path(ra["artifact"]).read_bytes()
        lb = Path(rb["artifact"]).read_bytes()
        diff = [k for k in keys if ra.get(k) != rb.get(k)]
        if la != lb:
            diff.append("log")
        if name in fallback_rows:
            if "shared_output" in ra or "shared_output" in rb:
                diff.append("shared_output")
        elif "shared_output" in ra or not rb.get("shared_output"):
            diff.append("shared_output")
        if diff:
            mismatches.append((name, diff))
    expect(not mismatches, f"share_equivalence_matrix: shared == unshared for all rows (diffs: {mismatches})")

    def mk(name: str, cases: str) -> tuple[Path, Path]:
        r = _share_repo(scripts)
        t = r / ".laiath" / "tasks" / name
        _testset_with_cases(t, cases)
        return r, t

    three = (_share_case("A", f"{P}count.py 2>&1 | grep -E 'hel'") + _share_case("B", f"{P}count.py 2>&1 | grep -E 'wor'")
             + _share_case("C", f"{P}count.py 2>&1 | tail -1"))
    r1, t1 = mk("once", three)
    rc, out, err = _run(r1, "run", str(t1), "--tier", "smoke")
    expect(rc == 0 and _counter(r1) == 1, f"share_exec_once: counter == 1 after one sweep (rc={rc}, n={_counter(r1)}, {err!r})")
    expect(all(_share_recs(t1, c)[-1].get("shared_output") for c in "ABC"), "share_exec_once: every sharing record has shared_output")
    rc, out, err = _run(r1, "run", str(t1), "A")
    expect(_counter(r1) == 2 and not _share_recs(t1, "A")[-1].get("shared_output"),
           f"share_single_case_reexecutes: single run executes the producer again (n={_counter(r1)})")

    dv = '    deps: ["d.txt"]'
    r2, t2 = mk("trees", _share_case("A", f"{P}dview.py 2>&1 | grep -E 'len'", dv)
                + _share_case("X", "echo more >> d.txt")
                + _share_case("B", f"{P}dview.py 2>&1 | grep -E 'len'", dv))
    rc, out, err = _run(r2, "run", str(t2), "--tier", "smoke")
    ra, rb = _share_recs(t2, "A")[-1], _share_recs(t2, "B")[-1]
    la = Path(ra["artifact"]).read_text(encoding="utf-8")
    lb = Path(rb["artifact"]).read_text(encoding="utf-8")
    expect(_counter(r2) == 2 and ra["tree"] != rb["tree"] and "len=1" in la and "len=2" in lb,
           f"share_never_across_trees: producer re-runs after a deps edit (n={_counter(r2)}, {la!r} {lb!r}, {err!r})")

    r3, t3 = mk("second", _share_case("A", f"{P}count.py 2>&1 | grep -E 'hel'", _P2) + _share_case("B", f"{P}count.py 2>&1 | grep -E 'wor'", _P2))
    rc, out, err = _run(r3, "run", str(t3), "--tier", "all")
    status = json.loads((t3 / "validation-status.json").read_text(encoding="utf-8"))
    ok = True
    for c in "AB":
        recs = _share_recs(t3, c)
        ok = ok and len(recs) == 2 and recs[0]["shared_output"] != recs[1]["shared_output"]
        ok = ok and _find_entry(status, c).get("fresh_pass_count") == 2
    expect(ok, f"share_second_pass_reexecutes: 2 distinct shared records, fresh_pass_count 2 (rc={rc}, {err!r})")

    unsafe = [
        f"cd . && {P}count.py 2>&1 | grep -E 'hel'",
        f"export ZZ=1; {P}count.py 2>&1 | grep -E 'hel'",
        f"ZZ=1 {P}count.py 2>&1 | grep -E 'hel'",
        f"echo $(echo x); {P}count.py 2>&1 | grep -E 'hel'",
        f"{P}count.py arg 2>&1 | grep -E 'hel'",
        f"{P}count.py 2>&1 | grep -q hel",
        f"{P}count.py 2>&1 | head -2",
        f"{P}count.py 2>&1 | grep -E 'hel' -q",
        f"{P}count.py 2>&1 | grep -E 'hel' scripts/count.py",
        f"echo x >> d.txt && {P}count.py 2>&1 | grep -E 'hel'",
    ]
    r4, t4 = mk("unsafe", "".join(_share_case(f"U{i}", c) for i, c in enumerate(unsafe)))
    rc, out, err = _run(r4, "run", str(t4), "--tier", "smoke")
    expect(_counter(r4) == len(unsafe) and not any(_share_recs(t4, f"U{i}")[-1].get("shared_output") for i in range(len(unsafe))),
           f"share_skips_unsafe: unsafe forms run unshared (n={_counter(r4)}, rc={rc}, {err!r})")
    sc = repo / "scripts"
    fwd = _write_script(sc / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe = _write_script(sc / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(sc / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    gcmd = f"{P}count.py 2>&1 | grep -E 'hel'"
    tg = repo / ".laiath" / "tasks" / "gpu-share"
    _testset_with_cases(tg, _GPU_CASE_TMPL.format(cid="G1", cmd=gcmd, evidence="").replace("new: true", "new: false"))
    genv = {"LAIATH_GPU_EXEC": fwd, "LAIATH_GPU_PROBE": probe, "LAIATH_GPU_SYNC": sync,
            "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_VALIDATION_BASE": base}
    n0 = _counter(repo)
    rc, out, err = _run(repo, "run", str(tg), "--tier", "smoke", env_extra=genv)
    rc2, out2, err2 = _run(repo, "run", str(tg), "G1", "--at-base", env_extra=genv)
    recs = _share_recs(tg, "G1")
    expect(len(recs) == 2 and _counter(repo) == n0 + 2 and not any(r.get("shared_output") for r in recs),
           f"share_skips_unsafe: gpu and --at-base run unshared (recs={len(recs)}, n={_counter(repo)-n0}, {err!r} {err2!r})")

    r5, t5 = mk("tmo", _share_case("T", f"{P}slow.py 2>&1 | grep -E 'hel'"))
    rc, out, err = _run(r5, "run", str(t5), "--tier", "smoke", "--timeout", "2")
    rt = _share_recs(t5, "T")[-1]
    expect(rt["outcome"] == "INCONCLUSIVE" and str(rt.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence")
           and rt["exit_code"] == -1 and not rt.get("shared_output"),
           f"share_timeout_budget: producer timeout -> INCONCLUSIVE exit=-1 like unshared ({rt['outcome']}, {rt['exit_code']}, {err!r})")
    r7, t7 = mk("tmo_dur", _share_case("A", f"{P}sleep15.py 2>&1 | grep -E 'hel'") + _share_case("B", f"{P}sleep15.py 2>&1 | tail -1"))
    rc, out, err = _run(r7, "run", str(t7), "--tier", "smoke")
    da, db = _share_recs(t7, "A")[-1], _share_recs(t7, "B")[-1]
    expect(da.get("shared_output") and db.get("shared_output") and da["duration_s"] >= 1.5 and db["duration_s"] < 1.5,
           f"share_timeout_budget: duration_s includes triggered producer secs only (A={da.get('duration_s')}, B={db.get('duration_s')}, {err!r})")
    r6, t6 = mk("tmo2", _share_case("T", f"{P}p1.py 2>&1 | grep -E 'alp'"))
    rc, out, err = _run(r6, "run", str(t6), "--tier", "smoke", "--timeout", "60")
    rt = _share_recs(t6, "T")[-1]
    expect(rt["outcome"] == "PASS" and rt.get("shared_output"),
           f"share_timeout_budget: shared case within budget passes ({rt['outcome']}, {err!r})")
    print("SUITE run-share OK")


def test_at_base_exec_env() -> None:
    repo = _init_repo()
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    scripts = repo / "scripts"
    scripts.mkdir()
    log = repo / "role.txt"
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(scripts / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    task = repo / ".laiath" / "tasks" / "role-task"
    cmd = "echo role=${LAIATH_VALIDATION_ROLE:-unset} base=${LAIATH_VALIDATION_BASE:-unset} >> $LAIATH_TEST_FILE; exit 0"
    old = _GPU_CASE_TMPL.format(cid="B1", cmd=cmd, evidence="").replace("new: true", "new: false")
    _testset_with_cases(task, old)
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": log.as_posix(), "LAIATH_VALIDATION_BASE": base}
    rc, out, err = _run(repo, "run", str(task), "B1", "--at-base", env_extra=env)
    expect(rc == 0, f"at_base_exec_env: at-base run (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "B1", env_extra=env)
    lines = log.read_text(encoding="utf-8").splitlines()
    expect(len(lines) == 2 and lines[0].strip() == f"role=base base={base}" and lines[1].startswith("role=head"),
           f"at_base_exec_env: role/base per run ({lines})")
    expect("LAIATH_VALIDATION_ROLE" in _vs_module()._ENV_SET_BY_TOOL, "at_base_exec_env: role set by tool")
    print("SUITE at-base-exec-env OK")


def test_wp3_probe_gguf() -> None:
    vs = _vs_module()
    root = Path(_mkdtemp(prefix="pgguf-"))
    task = root / "task"
    (task / "scenarios").mkdir(parents=True)

    def gcase(cid: str, cmd: str, **kw) -> dict:
        return {"id": cid, "machine": "gpu", "run": {"cmd": cmd}, "provenance": {"pid": f"new/harness/unit/{cid}"}, **kw}

    def models(ts: dict) -> list[str]:
        return [v for k, v in vs._probe_script_args(ts, {}, task, root) if k == "--model"]

    got = models({"cases": [gcase("A", "echo", server={"argv": ["--gguf", "/m/x.gguf", "--port", "1"]})]})
    expect(got == ["/m/x.gguf"], f"probe_gguf: --gguf argv -> model path ({got})")
    (task / "scenarios" / "lit.sh").write_text(
        'EXE=x\n"$EXE" --gguf /models/y.gguf --port 1\n"$EXE" --gguf "$GGUF" --model $MODEL\n'
        'echo /models/z/w.gguf; echo plain.gguf\n', encoding="utf-8")
    got = models({"cases": [gcase("B", "bash scenarios/lit.sh")]})
    expect(got == ["/models/y.gguf", "/models/z/w.gguf"], f"probe_gguf: driver literals probed, bare $VAR and slashless not ({got})")
    shutil.copy(_R6 / "probe-n8-r1-perf_qwen38.sh", task / "scenarios" / "perf_qwen38.sh")
    got = models({"cases": [gcase("C", "bash .laiath/tasks/x/scenarios/perf_qwen38.sh 1k")]})
    expect(len(got) == 1 and re.fullmatch(r"\$\{LAIATH_MODEL_DIR:-/\S+\}", got[0]) is not None,
           f"probe_gguf: n8-r1 recorded driver yields its env-defaulted model dir ({got})")
    print(f"REPLAY n8-r1 probe-model={got[0]}")
    got = models({"cases": [dict(gcase("D", "bash scenarios/lit.sh"), machine="local")]})
    expect(got == [], f"probe_gguf: non-gpu case drivers not scanned ({got})")

    prof = root / "workloads" / "ci-profiles"
    prof.mkdir(parents=True)
    (prof / "P.json").write_text(json.dumps({"model_dir": "M", "gguf": "x.gguf", "mtp_gguf": "y.gguf"}), encoding="utf-8")
    got = models({"cases": [gcase("E", "bash scenarios/lit.sh", server={"profile": "none", "argv": ["--port", "1"]})]})
    expect(got == [], f"probe_gguf: driver not scanned when server: exists ({got})")
    got = models({"cases": [gcase("F", "echo", server={"profile": "P"})]})
    expect(got == ["${LAIATH_MODEL_DIR:-}/M/x.gguf", "${LAIATH_MODEL_DIR:-}/M/y.gguf"], f"probe_gguf: profile resolves ({got})")
    got = models({"cases": [gcase("G", "echo", server={"profile": "P", "model_path": "/m/z.gguf"})]})
    expect(got == ["/m/z.gguf"], f"probe_gguf: model_path beats profile ({got})")
    got = models({"cases": [gcase("H", "echo", server={"profile": "NOPE"})]})
    expect(got == ["profile:NOPE:unresolved"], f"probe_gguf: missing profile unresolved ({got})")
    (root / "mdir" / "M").mkdir(parents=True)
    (root / "mdir" / "M" / "x.gguf").write_text("x", encoding="utf-8")

    # box-side expansion of ${NAME:-default}. The value goes through a file: a native-Windows bash
    # launch drops `{}` from argv (the real box passes it via shlex.quote inside sh -c).
    def _probe_model(value: str, env: dict) -> str:
        vf = root / "val.txt"
        vf.write_text(value, encoding="utf-8")
        e = {**os.environ, **env}
        script = (HERE / ".." / "gpu_env_probe.sh").resolve().as_posix()
        p = subprocess.run(["bash", "-c", 'sh "$0" --model "$(cat "$1")"', script, vf.as_posix()], cwd=_mkdtemp(),
                           env=e, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        return p.stdout

    existing = (root / "mdir").as_posix()
    os.makedirs(existing, exist_ok=True)
    val = "${LAIATH_MODEL_DIR:-/nonexistent}"
    sub = val + "/sub"
    ok_env = vs._parse_probe(_probe_model(val, {"LAIATH_MODEL_DIR": existing}),
                             [("--model", val)], {})[-1]
    ok_def = vs._parse_probe(_probe_model(val, {"LAIATH_MODEL_DIR": ""}),
                             [("--model", val)], {})[-1]
    rest = vs._parse_probe(_probe_model(sub, {"LAIATH_MODEL_DIR": existing}),
                           [("--model", sub)], {})[-1]
    expect(ok_env["ok"] and not ok_def["ok"] and not rest["ok"], f"probe_expand: ({ok_env}, {ok_def}, {rest})")
    print(f"probe-expand env={'ok' if ok_env['ok'] else 'fail'} default={'ok' if ok_def['ok'] else 'fail'}")
    pval = "${LAIATH_MODEL_DIR:-}/M/x.gguf"
    okp = vs._parse_probe(_probe_model(pval, {"LAIATH_MODEL_DIR": existing}), [("--model", pval)], {})[-1]
    expect(okp["ok"], f"probe_expand: env root + relative model file ({okp})")
    print("SUITE probe-gguf OK")


def test_wp3_replay() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "replay-task"
    ev = '    evidence_required: [{pattern: "ALPHA ok", why: "t"}, {pattern: "BETA (?P<v>\\\\d+)", why: "t", expect: {value: 3, tol_pct: 0}}]'
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="R", cmd="echo x", evidence=ev))
    good = repo / "good.log"
    good.write_text("ALPHA ok\nBETA 3\n", encoding="utf-8")
    rc, out, err = _run(repo, "replay", str(task), "R", "--output", str(good))
    expect(rc == 0 and "REPLAY R matched=2/2 missing=[]" in out and "REPLAY-METRIC" in out, f"replay: all match (rc={rc}, out={out!r}, err={err!r})")
    bad = repo / "bad.log"
    bad.write_text("ALPHA ok\n", encoding="utf-8")
    rc, out, err = _run(repo, "replay", str(task), "R", "--output", str(bad))
    expect(rc == 7 and "matched=1/2" in out and "BETA" in out, f"replay: one missing -> exit 7, pattern named (rc={rc}, out={out!r})")
    expect(not (task / "validation-runs.jsonl").exists() and not (task / "validation-pending.jsonl").exists(),
           "replay: writes no records")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "r9-task"
    task.mkdir(parents=True)
    shutil.copy(_R6 / "replay-n8-r9-E03-case.yaml", task / "validation-testset.yaml")
    rc, out, err = _run(repo, "replay", str(task), "E03", "--output", str(_R6 / "replay-n8-r9-E03.log"))
    m = re.search(r"missing=(\[.*\])", out)
    n = len(json.loads(m.group(1))) if m else -1
    print(f"REPLAY n8-r9 missing={n}")
    expect(rc == 7 and n == 1 and "matched=11/12" in out, f"replay: n8-r9 recorded log (rc={rc}, out={out!r}, err={err!r})")
    print("SUITE replay OK")


_R7 = HERE / "fixtures" / "round7"


def _rt_counts(out: str) -> tuple[int, int, int]:
    m = re.search(r"RT-SPLIT dispose=(\d+) checklist=(\d+) untagged=(\d+)", out)
    return tuple(int(x) for x in m.groups()) if m else (-1, -1, -1)


# Answers every §5b category + scope so legacy fixtures keep their pre-D4 counts (plan D4: REDTEAM-INCOMPLETE).
_RT_OK_ALL = "".join(f"OK {c}\n" for c in (
    "transition", "rollback", "accounting", "reentrancy", "back-compat", "default-config", "cross-scope", "tolerance",
    "assumption", "config-matrix", "scope"))


def test_redteam() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "rt-task"
    task.mkdir(parents=True)
    fixture = (_R7 / "redteam-n9-anon.md").read_text(encoding="utf-8")
    (task / "testset-redteam.md").write_text(fixture + _RT_OK_ALL, encoding="utf-8")

    rc, out, err = _run(repo, "redteam", str(task))
    d, c, u = _rt_counts(out)
    print(f"REPLAY n9 dispose={d} checklist={c} untagged={u}")
    expect(rc == 0 and (d, c, u) == (5, 24, 0), f"redteam: n9 split (15 dispose capped to 5, 10 overflow) (rc={rc}, out={out[:200]!r}, err={err!r})")
    expect("RT-DISPOSE RT-01 BLOCK back-compat | sketch-" in out and "RT-CHECKLIST RT-21 LOW tolerance | sketch-" in out,
           "redteam: DISPOSE/CHECKLIST lines carry id sev cat sketch")
    expect("basis:" not in out, "redteam: sketch cut at ' | basis:'")
    expect("RT-CAP kept=5 overflow=10" in out and len(re.findall(r"^RT-CHECKLIST \S+ (?:BLOCK|HIGH) ", out, re.M)) == 10,
           f"redteam: cap overflow keeps severity label (out={out[:300]!r})")
    rc, out, err = _run(repo, "redteam", str(task), "--verify", "--only", "check")
    expect(rc == 3 and "RT-VERIFY open=24" in out, f"redteam: overflow ids RT-OPEN check (rc={rc}, out={out[-200:]!r})")
    print("cap_overflow_to_checklist")

    # legacy N9 format: severity + id stripped from every DEMAND.
    legacy = "\n".join(
        re.sub(r"^DEMAND (\S+) (?:BLOCK|HIGH|MED|LOW) RT-[\w-]+ \|", r"DEMAND \1 |", ln) for ln in fixture.split("\n")
    )
    (task / "testset-redteam.md").write_text(legacy, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(task))
    d, c, u = _rt_counts(out)
    print(f"REPLAY n9-legacy dispose={d} checklist={c} untagged={u}")
    expect(rc == 0 and (d, c, u) == (5, 24, 29), f"redteam: legacy split (rc={rc}, out={out[:200]!r})")
    print("untagged_counts_as_dispose")
    expect(re.search(r"RT-DISPOSE RT-L2 UNTAGGED \S+ \|", out) is not None, "redteam: missing id -> RT-L<line-no>, UNTAGGED")
    print("missing_id_gets_line_id")

    # unparsed DEMAND lines are never dropped.
    up = repo / ".laiath" / "tasks" / "rt-unparsed"
    up.mkdir(parents=True)
    (up / "testset-redteam.md").write_text(
        "DEMAND back-compat HIGH RT-01 | a | basis: x\nDEMAND HIGH RT-02 back-compat | b\n"
        "DEMAND units MED RT-03 (dup) | c\nDEMAND back compat LOW RT-04 | d\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(up))
    expect("RT-SPLIT dispose=4 checklist=0 untagged=0 unparsed=3" in out and "RT-DISPOSE RT-02 UNPARSED" in out
           and "RT-DISPOSE RT-04 UNPARSED" in out, f"redteam: unparsed_demand_not_dropped (out={out!r})")
    rc, out, err = _run(repo, "redteam", str(up), "--verify", "--only", "plan")
    expect(rc == 3 and "RT-VERIFY open=4" in out, f"redteam: unparsed verify (rc={rc}, out={out!r})")
    print("unparsed_demand_not_dropped")

    # cap order: a BLOCK after 6 HIGH is kept; overflow keeps file order and the UNTAGGED label.
    co = repo / ".laiath" / "tasks" / "rt-cap-order"
    co.mkdir(parents=True)
    (co / "testset-redteam.md").write_text(
        "".join(f"DEMAND back-compat HIGH RT-H{i} | h{i}\n" for i in range(1, 7))
        + "DEMAND rollback BLOCK RT-B1 | b\nDEMAND units RT-U1 | u\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(co))
    kept = re.findall(r"^RT-DISPOSE (\S+) ", out, re.M)
    over = re.findall(r"^RT-CHECKLIST (\S+) (\S+) ", out, re.M)
    expect(kept == ["RT-H1", "RT-H2", "RT-H3", "RT-H4", "RT-B1"]
           and over == [("RT-H5", "HIGH"), ("RT-H6", "HIGH"), ("RT-U1", "UNTAGGED")]
           and "RT-CAP kept=5 overflow=3" in out, f"redteam: cap BLOCK first (out={out!r})")
    print("cap_block_first")

    # scope rows bypass the cap and are always dispose.
    sc = repo / ".laiath" / "tasks" / "rt-scope-cap"
    sc.mkdir(parents=True)
    (sc / "testset-redteam.md").write_text(
        "".join(f"DEMAND back-compat HIGH RT-H{i} | h{i}\n" for i in range(1, 7))
        + "## Scope review\n"
        + 'DEMAND scope MED RT-S1 | plan.md:9 x -> y | basis: prd.md:3 "quote text here"\n', encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("RT-CAP kept=5 overflow=1" in out and "RT-DISPOSE RT-S1 MED scope" in out
           and "UNPARSED" not in out, f"redteam: scope bypasses cap (out={out!r})")
    print("scope_bypasses_cap")

    # scope disposition needs a WP/case token or a quoted input line.
    sf = repo / ".laiath" / "tasks" / "rt-scope-form"
    sf.mkdir(parents=True)
    for rid, row, want_rc in (
            ("RT-S1", "RT-S1 | rejected: not asked", 3),
            ("RT-S1", "RT-S1 | in scope -> WP2 / V04", 0),
            ("RT-S1", 'RT-S1 | rejected: prd.md:7 "Non-goals: no new endpoint"', 0),
            ("RT-V1", "RT-V1 | rejected: not asked", 3),
            ("RT-S1", "RT-S1 | see RT-V2", 3),
            ("RT-S1", 'RT-S1 | rejected: `prd.md:7` "Non-goals: no new endpoint"', 0),
            ("RT-S1", "RT-S1 | rejected: prd.md:7 “Non-goals: no new endpoint”", 0)):
        (sf / "testset-redteam.md").write_text(
            f'DEMAND scope MED {rid} | plan.md:9 x -> y | basis: prd.md:3 "quote text here"\n', encoding="utf-8")
        (sf / "plan.md").write_text(f"# Plan\n## Red-team disposition\n{row}\n", encoding="utf-8")
        rc, out, err = _run(repo, "redteam", str(sf), "--verify", "--only", "plan")
        expect(rc == want_rc and ((f"RT-OPEN {rid} plan" in out) == (want_rc == 3)),
               f"redteam: scope row form {row!r} (rc={rc}, out={out!r})")
    print("scope_row_form")

    # UNVERIFIED assumptions are plan-owned dispose rows outside the cap.
    asm = repo / ".laiath" / "tasks" / "rt-assume-cap"
    asm.mkdir(parents=True)
    (asm / "testset-redteam.md").write_text(
        "".join(f"DEMAND back-compat HIGH RT-H{i} | h{i}\n" for i in range(1, 7))
        + "ASSUMPTION RT-X1 c | evidence: a.rs:1 | UNVERIFIED\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(asm))
    expect("RT-CAP kept=5 overflow=1" in out and "RT-DISPOSE RT-X1 UNVERIFIED unverified | c" in out
           and "unverified=1" in out, f"redteam: assumption bypasses cap (out={out!r})")
    print("assumption_bypasses_cap")

    al = repo / ".laiath" / "tasks" / "rt-assume-legacy"
    al.mkdir(parents=True)
    (al / "testset-redteam.md").write_text(
        "OK x\nASSUMPTION b = 4 | evidence: a.rs:2 | VERIFIED\nASSUMPTION replay (walks) | evidence: V10 at rung canary, x | UNVERIFIED\n",
        encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(al))
    expect("RT-DISPOSE RT-A3 UNVERIFIED unverified | replay (walks)" in out and "RT-A2" not in out
           and "dispose=1" in out, f"redteam: assumption legacy id (out={out!r})")
    print("assumption_legacy_id")

    for rid, row, want_rc in (
            ("RT-A3", "RT-A3 | ok", 3),
            ("RT-A3", "RT-A3 | verified: radix.rs:4759 replay walks generated tokens", 0),
            ("RT-A3", "RT-A3 | verified: radix.rs:4759", 3),
            ("RT-A3", "RT-A3 | probe -> V10", 0),
            ("RT-A3", "RT-A3 | probe -> V99", 3),
            ("RT-A3", "RT-A3 | extend V10", 0),
            ("RT-A3", "RT-A3 | extend V99", 3),
            ("RT-A3", "RT-A3 | accepted risk: block size only shifts the filler count", 0),
            ("RT-A3", "RT-A3 | accepted risk: short", 3),
            ("RT-V1", "RT-V1 | ok", 3),
            ("RT-V1", "RT-V1 | accepted risk: RT-V1 RT-V2 RT-V3", 3),
            ("RT-V1", "RT-V1 | probe -> V10", 0)):
        if rid == "RT-V1":  # an id-tagged assumption; RT ids on the row never count as reason text
            (al / "testset-redteam.md").write_text("ASSUMPTION RT-V1 c | evidence: a.rs:1 | UNVERIFIED\n", encoding="utf-8")
        (al / "plan.md").write_text(f"# Plan\n## Red-team disposition\n{row}\n", encoding="utf-8")
        _testset_with_cases(al, _CASE_WITH_CMD_TMPL.format(cid="V10", cmd="echo x", evidence=""))
        rc, out, err = _run(repo, "redteam", str(al), "--verify", "--only", "plan")
        expect(rc == want_rc and (f"RT-OPEN {rid} plan" in out) == (want_rc == 3),
               f"redteam: assumption row form {row!r} (rc={rc}, out={out!r})")
    print("assumption_row_form")

    # id-less row id must not match prose like "L2 decision".
    fb = repo / ".laiath" / "tasks" / "rt-fallback"
    fb.mkdir(parents=True)
    (fb / "testset-redteam.md").write_text("DEMAND x | y\nDEMAND back-compat | x\n", encoding="utf-8")
    (fb / "plan.md").write_text("# Plan\n## Red-team disposition\nL2 decision follows\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(fb), "--verify", "--only", "plan")
    expect(rc == 3 and "RT-OPEN RT-L2 plan" in out, f"redteam: fallback open (rc={rc}, out={out!r})")
    (fb / "plan.md").write_text("# Plan\n## Red-team disposition\nL2 decision follows\nRT-L1 | rejected: dup\nRT-L2 | rejected: dup\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(fb), "--verify", "--only", "plan")
    expect(rc == 0, f"redteam: fallback closed (rc={rc}, out={out!r})")
    print("fallback_id_ignores_prose")

    # id without severity: untagged, keeps its id.
    (task / "testset-redteam.md").write_text("DEMAND transition RT-77 | x\r\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(task))
    expect(_rt_counts(out) == (1, 0, 1) and "RT-DISPOSE RT-77 UNTAGGED transition | x" in out, f"redteam: id w/o severity (out={out!r})")

    # no file -> zeros, exit 0.
    empty = repo / ".laiath" / "tasks" / "rt-empty"
    empty.mkdir(parents=True)
    rc, out, err = _run(repo, "redteam", str(empty))
    expect(rc == 0 and _rt_counts(out) == (0, 0, 0), f"redteam: no file (rc={rc}, out={out!r})")
    print("no_file_zero_exit0")

    # --verify
    v = repo / ".laiath" / "tasks" / "rt-verify"
    v.mkdir(parents=True)
    (v / "testset-redteam.md").write_text(
        "DEMAND back-compat BLOCK RT-01 | a\nDEMAND transition HIGH RT-09a | b\nDEMAND tolerance MED RT-20 | c\nDEMAND tolerance LOW RT-21 | d\n" + _RT_OK_ALL,
        encoding="utf-8")
    plan_closed = (
        "# Plan\nprose mentions Red-team disposition and RT-01 early\n\n## 8. Red-team disposition\n"
        "| RT-01 | accepted |\n| RT-09a | accepted |\n"
    )
    chk_closed = "FINDING RT-20 fixed\nRT-CLEARED RT-21 not applicable\n"
    (v / "plan.md").write_text(plan_closed, encoding="utf-8")
    (v / "check-findings.md").write_text(chk_closed, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 0 and "RT-VERIFY open=0" in out, f"verify: all closed (rc={rc}, out={out!r}, err={err!r})")
    print("verify_all_closed_exit0")
    expect(not (v / "validation-runs.jsonl").exists(), "verify: writes nothing")

    # plan open: RT-09a only mentioned before the heading (RT-09ab is not RT-09a).
    (v / "plan.md").write_text("# Plan\nRT-09a here\n## 8. Red-team disposition\n| RT-01 | ok |\n| RT-09ab | x |\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 3 and "RT-OPEN RT-09a plan" in out and "RT-VERIFY open=1" in out, f"verify: plan open (rc={rc}, out={out!r})")
    print("verify_plan_open_exit3")
    (v / "plan.md").write_text(plan_closed, encoding="utf-8")

    # checklist open: ids only in non-FINDING lines do not count.
    (v / "check-findings.md").write_text("note RT-20\nFINDING RT-20 fixed\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 3 and "RT-OPEN RT-21 check" in out and "RT-OPEN RT-20" not in out, f"verify: checklist open (rc={rc}, out={out!r})")
    print("verify_checklist_open_exit3")
    (v / "check-findings.md").write_text(chk_closed, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 0, "verify: FINDING or RT-CLEARED closes a checklist id")
    print("verify_cleared_by_finding_or_rt_cleared")

    # --only plan ignores the check side.
    (v / "check-findings.md").write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify", "--only", "plan")
    expect(rc == 0 and "RT-VERIFY open=0" in out and " check" not in out, f"verify: --only plan (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "redteam", str(v), "--verify", "--only", "check")
    expect(rc == 3 and "RT-VERIFY open=2" in out, f"verify: --only check (rc={rc}, out={out!r})")
    print("verify_only_plan_ignores_check")
    (v / "check-findings.md").write_text(chk_closed, encoding="utf-8")

    # R9: `extend Vnn` must name an existing case.
    _testset_with_cases(v, _CASE_WITH_CMD_TMPL.format(cid="V05", cmd="echo x", evidence=""))
    (v / "plan.md").write_text(plan_closed.replace("| RT-09a | accepted |", "| RT-09a | extend V05 |"), encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 0 and "RT-VERIFY open=0" in out, f"verify: extend known case (rc={rc}, out={out!r}, err={err!r})")
    print("verify_extend_known_case_closed")
    (v / "plan.md").write_text(plan_closed.replace("| RT-09a | accepted |", "| RT-09a | extend V99 |"), encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(v), "--verify")
    expect(rc == 3 and "RT-OPEN RT-09a plan" in out, f"verify: extend unknown case (rc={rc}, out={out!r})")
    print("REPLAY n9-verify verify_extend_unknown_case_open")
    # WP3b: scope ids come from scope.json (D<n> include deliverables, C<n> exclude components), never from plan S-rows.
    sc = repo / ".laiath" / "tasks" / "rt-scope-ids"
    (sc / "scope").mkdir(parents=True)
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": [
        {"id": "C1", "decision": "include", "deliverables": [{"id": "D1", "what": "a"}, {"id": "D2", "what": "b"}]},
        {"id": "C2", "decision": "exclude"}]}), encoding="utf-8")
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE scope:D1" in out and "REDTEAM-INCOMPLETE scope:D2" in out, f"scope-dids: (out={out!r})")
    print("redteam scope-dids ok")
    expect("REDTEAM-INCOMPLETE scope:C2" in out and "scope:C1" not in out, f"scope-cids: (out={out!r})")
    print("redteam scope-cids ok")
    (sc / "testset-redteam.md").write_text(
        _RT_OK_ALL + "DEMAND scope HIGH RT-S1 | D1 deliverable a is under-specified\n"
        "DEMAND scope HIGH RT-S2 | D2 and C2 exclusion unjustified\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE" not in out, f"scope-ids-answered: (out={out!r})")
    print("redteam scope-ids-answered ok")
    # WP14 D9 C-SEARCH / RT-41: research not done -> scope:C<n>; OK scope answers it; DEMAND scope opens an RT row.
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": [
        {"id": "C3", "decision": "include", "ref_research": {"status": "not-needed", "reason": "harness-only"},
         "deliverables": []},
        {"id": "C4", "decision": "include", "ref_research": {"status": "none-found", "reason": "x"}, "deliverables": []},
        {"id": "C5", "decision": "include", "ref_research": {"status": "done", "reason": "x"}, "deliverables": []}]}),
        encoding="utf-8")
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE scope:C3" in out and "REDTEAM-INCOMPLETE scope:C4" in out and "scope:C5" not in out,
           f"scope-cids-research: (out={out!r})")
    print("redteam scope-cids-research ok")
    (sc / "testset-redteam.md").write_text(
        _RT_OK_ALL + "OK scope | scope:C3 harness-only\nOK scope | scope:C4 nothing upstream\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE" not in out, f"scope-ok-answers: (out={out!r})")
    (sc / "plan.md").write_text("# Red-team disposition\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc), "--verify", "--only", "plan")
    expect(rc == 0 and "RT-OPEN" not in out and "REDTEAM-INCOMPLETE" not in out, f"scope-ok-answers verify: (rc={rc}, out={out!r})")
    print("redteam scope-ok-answers ok")
    (sc / "testset-redteam.md").write_text(
        _RT_OK_ALL + "DEMAND scope HIGH RT-x | scope:C3 harness-only is a silent escape\nOK scope | scope:C4 nothing upstream\n",
        encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc), "--verify", "--only", "plan")
    expect(rc == 3 and "RT-OPEN RT-x plan" in out, f"scope-demand-opens: (rc={rc}, out={out!r})")
    print("redteam scope-demand-opens ok")
    # WP3b: chapter file -> D ids + not_done component ids + scope:REF, no ref_research ids; legacy id set unchanged.
    comps = [{"id": "C1", "decision": "include", "ref_research": {"status": "none-found", "reason": "x"},
              "deliverables": [{"id": "D1", "what": "a"}]},
             {"id": "C2", "decision": "exclude"}]
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": comps, "conclusions": {
        "not_done": [{"component": "C2", "reason": "r"}]}}), encoding="utf-8")
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect(all(f"REDTEAM-INCOMPLETE scope:{i}" in out for i in ("D1", "C2", "REF")) and "scope:C1" not in out,
           f"scope-ref: (out={out!r})")
    (sc / "testset-redteam.md").write_text(
        _RT_OK_ALL + "OK scope | scope:D1 a\nOK scope | scope:C2 r\nOK scope | scope:REF nothing referenced\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE" not in out, f"scope-ref answered: (out={out!r})")
    rc, out, err = _run(repo, "redteam", str(sc), "--verify", "--only", "plan")
    expect(rc == 0 and "REDTEAM-INCOMPLETE" not in out, f"scope-ref verify: (rc={rc}, out={out!r})")
    print("redteam scope-ref ok")
    # R9 RT-31: each conclusions.deferred item is a scope:Q<n> red-team id.
    dq = [{"id": "Q1", "component": "C2"}, {"id": "Q2", "component": "C3"}]
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": comps, "conclusions": {
        "not_done": [], "deferred": dq}}), encoding="utf-8")
    base_ok = "OK scope | scope:D1 a\nOK scope | scope:REF nothing referenced\n"
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL + base_ok, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("REDTEAM-INCOMPLETE scope:Q1" in out and "REDTEAM-INCOMPLETE scope:Q2" in out,
           f"scope-deferred ids: (out={out!r})")
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL + base_ok + "OK scope | scope:Q1 reason is concrete\n", encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("scope:Q1" not in out and "REDTEAM-INCOMPLETE scope:Q2" in out, f"scope-deferred one answered: (out={out!r})")
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": comps, "conclusions": {
        "not_done": []}}), encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect("scope:Q" not in out, f"scope-deferred none: (out={out!r})")
    print("redteam scope-deferred ok")
    (sc / "scope" / "scope.json").write_text(json.dumps({"components": comps}), encoding="utf-8")
    (sc / "testset-redteam.md").write_text(_RT_OK_ALL, encoding="utf-8")
    rc, out, err = _run(repo, "redteam", str(sc))
    expect(all(f"REDTEAM-INCOMPLETE scope:{i}" in out for i in ("D1", "C2", "C1")) and "scope:REF" not in out,
           f"scope-legacy: (out={out!r})")
    print("redteam scope-legacy ok")
    print("SUITE redteam OK")


def test_run_refusal() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "drv-task"
    case = (
        "  - id: D01\n    title: t\n"
        '    provenance: {pool: new, pid: "harness/unit/D01", anchors: []}\n'
        '    new: true\n    machine: gpu\n    prompt_source: "new - test fixture"\n    tier: smoke\n    est_min: 1\n'
        '    run: {cmd: "python3 scenarios/x.py"}\n    pass: "exit 0"\n'
    )
    _testset_with_cases(task, case)
    (task / "scenarios").mkdir()
    (task / "scenarios" / "x.py").write_text("print(1)\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "D01")
    expect(rc == 6 and "config-lint" in err and "driver-without-" in err, f"run-refusal: driver rule refused (rc={rc}, err={err!r})")
    expect(not (task / "validation-runs.jsonl").exists(), "run-refusal: nothing recorded")
    print("run_refuses_driver_rule_exit6")
    rc, out, err = _run(repo, "run", str(task), "D01", "--force")
    expect("config-lint" not in err and rc != 6, f"run-refusal: --force overrides (rc={rc}, err={err!r})")
    print("run_refuses_driver_rule_force_overrides")
    print("SUITE run-refusal OK")


def test_protected_lock() -> None:
    vs = _vs_module()
    expect(vs._is_protected("laiath/Cargo.lock") and vs._is_protected("Cargo.lock"), "protected: Cargo.lock")
    print("cargo_lock_is_protected")
    expect(vs._is_protected("laiath/crates/x/Cargo.toml") and not vs._is_protected("laiath/crates/x/Cargo.lockx"),
           "protected: Cargo.toml still protected, lookalike not")
    print("cargo_toml_still_protected")
    print("SUITE protected-lock OK")


_FP_BASE = "import os\n\n\ndef f(x):\n    return x + 1\n"


def _fp_write(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text, encoding="utf-8", newline="")


def _fp_setup(base: str = _FP_BASE, cmd: str = "echo ok; exit 0", rs_base: str = "fn main() {}\n",
              extra: dict | None = None) -> tuple:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "fp-task"
    ev = '    deps: ["m.py", "a.txt", "x.rs", "y.rs", "x.cpp"]'
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd=cmd, evidence=ev))
    _fp_write(repo, "m.py", base)
    _fp_write(repo, "a.txt", "a\n")
    _fp_write(repo, "x.rs", rs_base)
    for name, text in (extra or {}).items():
        _fp_write(repo, name, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0, f"fp setup: run S PASS (rc={rc}, out={out!r}, err={err!r})")
    return repo, task


def _fp_entry(repo: Path, task: Path) -> dict:
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"fp build (rc={rc}, err={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    return _flat_entries(status)["S"]


def _fp_commit(repo: Path, msg: str = "edit") -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)


def test_fingerprint() -> None:
    vs = _vs_module()
    n = vs._py_norm
    eq = [
        ("comment", b"x = 1\n", b"x = 1  # c\n# more\n"),
        ("blank", b"x = 1\ny = 2\n", b"x = 1\n\n\ny = 2\n"),
        ("crlf", b"x = 1\ny = 2\n", b"x = 1\r\ny = 2\r\n"),
        ("mod_doc", b'"""a"""\nx = 1\n', b'"""b"""\nx = 1\n'),
        ("class_doc", b'class C:\n    """a"""\n    x = 1\n', b'class C:\n    """b"""\n    x = 1\n'),
        ("def_doc", b'def f():\n    """a"""\n    return 1\n', b'def f():\n    """b"""\n    return 1\n'),
        ("async_doc", b'async def f():\n    """a"""\n    return 1\n', b'async def f():\n    """b"""\n    return 1\n'),
        ("type_comment", b"x = 1\n", b"x = 1  # type: int\n"),
    ]
    ne = [
        ("later_string", b'def f():\n    """d"""\n    "a"\n    return 1\n', b'def f():\n    """d"""\n    "b"\n    return 1\n'),
        ("string_value", b'x = "a"\n', b'x = "b"\n'),
        ("fstring", b'x = f"a{y}"\n', b'x = f"b{y}"\n'),
        ("fstring_doc", b'def f():\n    f"a"\n', b'def f():\n    f"b"\n'),
        ("decorator", b"@a\ndef f():\n    pass\n", b"@b\ndef f():\n    pass\n"),
        ("default", b"def f(x=1):\n    pass\n", b"def f(x=2):\n    pass\n"),
        ("doc_module", b'"""a"""\nd = __doc__\n', b'"""b"""\nd = __doc__\n'),
        ("shebang", b"#!/usr/bin/env python3\nx = 1\n", b"#!/usr/bin/env python\nx = 1\n"),
    ]
    bad = [k for k, a, b in eq if not (n(a) is not None and n(a) == n(b))]
    bad += [k for k, a, b in ne if n(a) == n(b)]
    expect(not bad and n(b"def (:\n") is None, f"fp_py_norm (bad={bad})")
    print("fp_py_norm ... ok")

    repo, task = _fp_setup()
    _fp_write(repo, "m.py", _FP_BASE.replace("return x + 1", "return x + 1  # bump"))
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["affected"] == [] and imp["to_run"] == [], f"fp_impact_empty (rc={rc}, {imp}, {err!r})")
    print("fp_impact_empty ... ok")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0, f"fp run after comment (rc={rc}, err={err!r})")
    expect(not (task / "validation-pending.jsonl").exists()
           and len(_jl(task / "validation-runs.jsonl")) == 2, "fp: second record in runs file, not pending")
    e = _fp_entry(repo, task)
    expect(e["state"] == "fresh" and e.get("normalized_paths") == ["m.py"], f"fp_comment_only_fresh ({e})")
    print("fp_comment_only_fresh ... ok")
    expect(e["fresh_pass_count"] == 2, f"fp_pass_count_across_comment ({e})")
    print("fp_pass_count_across_comment ... ok")
    _fp_write(repo, "m.py", _FP_BASE.replace("import os", '"""doc"""\nimport os'))
    _run(repo, "run", str(task), "S")
    e = _fp_entry(repo, task)
    expect(e["state"] == "fresh" and e.get("normalized_paths") == ["m.py"], f"fp_docstring_only_fresh ({e})")
    print("fp_docstring_only_fresh ... ok")
    _fp_commit(repo)
    e = _fp_entry(repo, task)
    expect(e["state"] == "fresh", f"fp: committed doc edit still fresh ({e})")

    # code / syntax / non-.py edits go stale once committed
    syntax_head = "def (:\n"
    rows = [
        ("code", _FP_BASE, "m.py", _FP_BASE.replace("+ 1", "+ 2")),
        ("string", _FP_BASE, "m.py", _FP_BASE + '"s"\n'),
        ("syntax_head", syntax_head, "m.py", syntax_head + "# c\n"),
        ("syntax_worktree", _FP_BASE, "m.py", _FP_BASE + "def (:\n"),
        ("txt_comment", _FP_BASE, "a.txt", "a\n# c\n"),
        ("rs_code", _FP_BASE, "x.rs", "fn main() { f(); }\n"),
    ]
    for name, base, fname, text in rows:
        repo, task = _fp_setup(base)
        _fp_write(repo, fname, text)
        _fp_commit(repo)
        e = _fp_entry(repo, task)
        expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_code_edit_stale {name} ({e})")
    repo = _init_repo()
    _fp_write(repo, "m.py", _FP_BASE)
    _fp_commit(repo, "m")
    _git(repo, "update-index", "--chmod=+x", "m.py")
    _git(repo, "commit", "-q", "-m", "chmod")
    expect(vs._tree_diff(repo, "HEAD~1", "HEAD", ["m.py"])[0] == 1, "fp_code_edit_stale chmod rc 1")
    _git(repo, "mv", "m.py", "n.py")
    _git(repo, "commit", "-q", "-m", "rename")
    expect(vs._tree_diff(repo, "HEAD~1", "HEAD", ["m.py", "n.py"])[0] == 1, "fp_code_edit_stale rename rc 1")
    print("fp_code_edit_stale ... ok")

    print("SUITE fingerprint OK")


def _fp_case_mode(vs, cmd: str) -> str:
    return vs._case_rs_mode({"run": {"cmd": cmd}})


def test_fingerprint_rs() -> None:
    vs = _vs_module()

    def n(b: bytes, docs: bool = False):
        return vs._rs_norm(b, docs)

    eq = [
        ("line_comment", b"fn f() {}\n", b"fn f() {} // c\n"),
        ("block_comment", b"fn f() {}\n", b"fn f() /* c */ {}\n"),
        ("nested_block", b"fn f() {}\n", b"fn f() /* a /* b */ c */ {}\n"),
        ("outer_doc_text", b"/// d\nfn f() {}\n", b"/// e\nfn f() {}\n"),
        ("inner_doc_text", b"//! d\nfn f() {}\n", b"//! e\nfn f() {}\n"),
        ("block_doc_text", b"/** d */\nfn f() {}\n", b"/** e */\nfn f() {}\n"),
        ("crlf", b"fn f() {\n}\n", b"fn f() {\r\n}\r\n"),
        ("comment_line_insert", b"fn f() {}\nfn g() {}\n", b"fn f() {}\n// x\nfn g() {}\n"),
        ("trailing_comment", b"fn f() {}\n", b"fn f() {}\n// end"),
        ("char_quote_comment", b"let c = '\"'; // x\"\n", b"let c = '\"'; // y\"\n"),
    ]
    ne = [
        ("comment_in_string", b'let s = "a // b";\n', b'let s = "a // c";\n'),
        ("raw_string_slashes", b'let s = r#"// x"#;\n', b'let s = r#"// y"#;\n'),
        ("byte_string_block", b'let s = b"/* ";\n', b'let s = b"/* x";\n'),
        ("char_quote_string", b"let c = '\"'; let s = \"a // b\";\n", b"let c = '\"'; let s = \"a // c\";\n"),
        ("lifetime_vs_char", b"fn f<'a>() {}\n", b"fn f<'a'>() {}\n"),
        ("join", b"a/**/b\n", b"ab\n"),
        ("punct_split", b"x+=1;\n", b"x+ =1;\n"),
        ("doc_attr", b'#[doc = "x"]\nfn f() {}\n', b'#[doc = "y"]\nfn f() {}\n'),
        ("cfg_attr", b'#[cfg(unix)]\nfn f() {}\n', b'#[cfg(windows)]\nfn f() {}\n'),
        # adding/removing/moving a doc comment can break the build: E0585, E0753
        ("doc_added_dangling", b"fn f() {\n    g();\n}\n", b"fn f() {\n    g();\n    /// d\n}\n"),
        ("inner_doc_added_late", b"fn f() {}\nfn g() {}\n", b"fn f() {}\n//! d\nfn g() {}\n"),
        ("outer_doc_removed", b"/// d\nfn f() {}\n", b"fn f() {}\n"),
        ("doc_kind_changed", b"/// d\nfn f() {}\n", b"//! d\nfn f() {}\n"),
        ("block_doc_added", b"fn f() {}\n", b"/** d */\nfn f() {}\n"),
        ("block_doc_kind_bang",
         b"fn f(x: bool) -> bool { let _a = 1; /** d */!x }\nfn main() { f(true); }\n",
         b"fn f(x: bool) -> bool { let _a = 1; /*! d */x }\nfn main() { f(true); }\n"),
        ("doc_bare_cr", b"/// d\nfn f() {}\n", b"/// d\re\nfn f() {}\n"),
    ]
    bad = [k for k, a, b in eq if not (n(a) is not None and n(a) == n(b))]
    bad += [k for k, a, b in ne if n(a) == n(b)]
    # four slashes and /**/ are plain comments even when doc comments are kept
    bad += [k for k, a, b in (
        ("four_slash", b"//// a\nfn f() {}\n", b"//// b\nfn f() {}\n"),
        ("empty_block", b"/**/ fn f() {}\n", b"/* */ fn f() {}\n"),
    ) if not (n(a, True) is not None and n(a, True) == n(b, True))]
    bad += [k for k, a, b in (
        ("keep_docs_triple", b"/// a\nfn f() {}\n", b"/// b\nfn f() {}\n"),
    ) if n(a, True) == n(b, True)]
    bad += [k for k, d in (
        ("unterminated_block", b"fn f() {} /* x\n"),
        ("unterminated_string", b'let s = "x;\n'),
        ("unterminated_raw", b'let s = r#"x";\n'),
        ("invalid_utf8", b"fn f() {\xff}\n"),
    ) if n(d) is not None]
    expect(not bad, f"fp_rs_norm (bad={bad})")
    print("fp_rs_norm ... ok")

    # mode detection from run.cmd
    modes = [
        ("cargo clippy -p x", "raw"), ("cargo fmt --check", "raw"), ("cargo +nightly fmt", "raw"),
        ("cargo test -p x", "docs"), ("cargo test --doc -p x", "docs"),
        ("RUSTFLAGS=-Dwarnings cargo build", "docs"),
        ("cargo test -p x --lib -- --test-threads=1", "code"), ("cargo build", "code"),
        ("python3 drv.py", "code"), ("cargo test -p x --lib && cargo fmt --check", "raw"),
        ("cargo --locked test -p x", "docs"), ("cargo t -p x", "docs"),
        ("cargo -q fmt --check", "raw"), ("cargo --offline clippy", "raw"),
    ]
    bad = [c for c, m in modes if _fp_case_mode(vs, c) != m]
    expect(not bad, f"fp_rs_mode_detect (bad={bad})")
    print("fp_rs_mode_detect ... ok")

    def stale_after(cmd: str, base: str, new: str, extra: dict | None = None, fname: str = "x.rs") -> dict:
        repo, task = _fp_setup(cmd=cmd, rs_base=base if fname == "x.rs" else "fn main() {}\n", extra=extra)
        _fp_write(repo, fname, new)
        _fp_commit(repo)
        return _fp_entry(repo, task)

    # comment-only edits: fresh, listed, pass count survives
    repo, task = _fp_setup(rs_base="fn main() {}\n")
    _fp_write(repo, "x.rs", "// a\nfn main() /* b */ {}\n")
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["affected"] == [], f"fp_rs_comment_only_fresh impact ({rc}, {imp}, {err!r})")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0 and len(_jl(task / "validation-runs.jsonl")) == 2, "fp_rs_comment_only_fresh: rerun in runs file")
    e = _fp_entry(repo, task)
    expect(e["state"] == "fresh" and e.get("normalized_paths") == ["x.rs"] and e["fresh_pass_count"] == 2,
           f"fp_rs_comment_only_fresh ({e})")
    print("fp_rs_comment_only_fresh ... ok")

    for cmd in ("echo cargo build", "echo cargo test -p x --lib -- --test-threads=1"):
        e = stale_after(cmd, "//! i\n/// d\nfn main() {}\n", "//! j\n/// e\nfn main() {}\n")
        expect(e["state"] == "fresh" and e.get("normalized_paths") == ["x.rs"], f"fp_rs_doc_comment_fresh {cmd} ({e})")
        e = stale_after(cmd, "fn main() {}\n", "/// d\n//! i\nfn main() {}\n")
        expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_doc_comment_added_stale {cmd} ({e})")
    print("fp_rs_doc_comment_fresh ... ok")

    # marker file keeps doc comments
    e = stale_after("echo cargo build", "use clap::Parser;\n/// d\nfn main() {}\n", "use clap::Parser;\n/// e\nfn main() {}\n")
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_marker_stale ({e})")
    print("fp_rs_marker_stale ... ok")

    for name, base, new in (
        ("string", 'fn main() { let s = "a // b"; }\n', 'fn main() { let s = "a // c"; }\n'),
        ("raw_string", 'fn main() { let s = r#"// x"#; }\n', 'fn main() { let s = r#"// y"#; }\n'),
    ):
        e = stale_after("echo cargo build", base, new)
        expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_literal_stale {name} ({e})")
    print("fp_rs_literal_stale ... ok")

    e = stale_after("echo cargo build", "fn main() {}\n", "fn main() { f(); }\n")
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_code_edit_stale code ({e})")
    repo, task = _fp_setup()
    _fp_write(repo, "x.rs", "fn main() {} /* never closed\n")
    _fp_commit(repo)
    e = _fp_entry(repo, task)
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_code_edit_stale unterminated ({e})")
    print("fp_rs_code_edit_stale ... ok")

    e = stale_after("echo cargo test -p x", "/// d\nfn main() {}\n", "/// e\nfn main() {}\n")
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_mode_stale doctest ({e})")
    e = stale_after("echo cargo fmt --check", "fn main() {}\n", "fn main() {} // c\n")
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_mode_stale fmt ({e})")
    e = stale_after("echo cargo build", "fn main() {}\n", "fn main() {} // c\n",
                    extra={"y.rs": 'const T: &str = include_str!("x.rs");\n'})
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_rs_mode_stale include_str ({e})")
    # git grep failure -> include set unknown -> every .rs compared raw (fail closed)
    repo, task = _fp_setup(rs_base="fn main() {}\n")
    _fp_write(repo, "x.rs", "fn main() {} // c\n")
    _fp_commit(repo)
    expect(vs._rs_included(str(repo), "0" * 40) is None, "fp_rs_mode_stale include_unknown: bad tree -> None")
    saved = vs._rs_included
    try:
        vs._rs_included = lambda r, t: None
        res = vs._tree_diff(repo, "HEAD~1", "HEAD", ["x.rs"])
    finally:
        vs._rs_included = saved
    expect(res[0] == 1 and res[1] == ["x.rs"] and res[3] == [], f"fp_rs_mode_stale include_unknown ({res})")
    print("fp_rs_mode_stale ... ok")
    print("SUITE fingerprint-rs OK")


def test_fingerprint_cpp() -> None:
    vs = _vs_module()
    n = vs._cpp_norm
    eq = [
        ("line_comment", b"int x;\n", b"int x; // c\n"),
        ("block_comment", b"int x;\n", b"int /* c */ x;\n"),
        ("multiline_block_comment", b"int x; int y;\n", b"int x; /* a\n b\n */ int y;\n"),
        ("comment_continuation_text", b"// a \\\nb\nint x;\n", b"// c \\\nd\nint x;\n"),
        ("crlf", b"int x;\nint y;\n", b"int x;\r\nint y;\r\n"),
        ("indent_ws", b"int x;\n", b"\t  int   x;  \n"),
        ("blank_line_runs", b"int x;\nint y;\n", b"int x;\n\n\n// c\n\nint y;\n"),
    ]
    ne = [
        ("string_slashes", b'char *s = "a // b";\n', b'char *s = "a // c";\n'),
        ("string_escape", b'char *s = "\\" // x";\n', b'char *s = "\\" // y";\n'),
        ("char_quote_string", b"char c = '\"'; char *s = \"a // b\";\n", b"char c = '\"'; char *s = \"a // c\";\n"),
        ("digit_sep", b"int a = 1'0; char c = 'x';\n", b"int a = 1'0; char c = 'y';\n"),
        ("nonnested", b"/* a /* b */ x */\n", b"/* a /* b */ y */\n"),
        ("continuation_removed", b"// a \\\nint x;\n", b"// a\nint x;\n"),
        ("define_continuation", b"#define A 1 \\\n+2\n", b"#define A 1 \\\n+3\n"),
        ("backslash_space", b"// a \\ \nint x;\n", b"// a\nint x;\n"),
        ("directive_join", b"#define A 1\n+2\n", b"#define A 1 +2\n"),
        ("include_angle_slashes", b"#include <a//b.h>\n", b"#include <a//c.h>\n"),
        ("include_hash_comment", b"#/**/include <a//b.h>\n", b"#/**/include <a//c.h>\n"),
        ("include_digraph", b"%:include <a//b.h>\n", b"%:include <a//c.h>\n"),
        ("has_include", b"#if __has_include(<a//b.h>)\n#endif\n", b"#if __has_include(<a//c.h>)\n#endif\n"),
        ("raw_string_spliced_prefix", b's = R\\\n"x(a"b // c)x";\n', b's = R\\\n"x(a"b // d)x";\n'),
        ("join", b"a/**/b\n", b"ab\n"),
        ("embed_angle_slashes", b"#embed <a//b.bin>\n", b"#embed <a//c.bin>\n"),
        ("has_embed", b"#if __has_embed(<a//b.bin>)\n#endif\n", b"#if __has_embed(<a//c.bin>)\n#endif\n"),
        ("bare_cr_line_comment", b"// a\rint x;\n", b"// a\rint y;\n"),
    ]
    bad = [k for k, a, b in eq if not (n(a) is not None and n(a) == n(b))]
    bad += [k for k, a, b in ne if n(a) is not None and n(a) == n(b)]
    bad += [k for k, d in (
        ("unterminated_block", b"int x; /* y\n"),
        ("unterminated_string", b'char *s = "x;\n'),
        ("newline_in_char", b"char c = 'x\n';\n"),
        ("raw_string", b'auto s = R"(x)";\n'),
        ("trigraph", b"// a ??/\nint x;\n"),
        ("invalid_utf8", b"int x\xff;\n"),
        ("bare_cr", b"int x;\rint y;\n"),
    ) if n(d) is not None]
    expect(not bad, f"fp_cpp_norm (bad={bad})")
    print("fp_cpp_norm ... ok")

    cpp_base = "int f() { return 1; }\n"

    def stale_after(cmd: str, new: str, extra: dict | None = None) -> dict:
        repo, task = _fp_setup(cmd=cmd, extra={"x.cpp": cpp_base, **(extra or {})})
        _fp_write(repo, "x.cpp", new)
        _fp_commit(repo)
        return _fp_entry(repo, task)

    repo, task = _fp_setup(extra={"x.cpp": cpp_base})
    _fp_write(repo, "x.cpp", "// a\nint f() /* b */ { return 1; }\n")
    rc, out, err = _run(repo, "impact", str(task), "--target", "S")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["affected"] == [], f"fp_cpp_comment_only_fresh impact ({rc}, {imp}, {err!r})")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0, f"fp_cpp_comment_only_fresh: rerun (rc={rc}, err={err!r})")
    e = _fp_entry(repo, task)
    expect(e["state"] == "fresh" and e.get("normalized_paths") == ["x.cpp"] and e["fresh_pass_count"] == 2,
           f"fp_cpp_comment_only_fresh ({e})")
    print("fp_cpp_comment_only_fresh ... ok")

    for name, new in (
        ("code", "int f() { return 2; }\n"),
        ("string", 'const char *s = "a // c";\n'),
        ("unterminated", "int f() {} /* never closed\n"),
    ):
        e = stale_after("echo ok; exit 0", new)
        expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_cpp_code_edit_stale {name} ({e})")
    print("fp_cpp_code_edit_stale ... ok")

    e = stale_after("echo ok; exit 0", cpp_base.rstrip("\n") + " // c\n",
                    extra={"y.rs": 'const T: &str = include_str!("x.cpp");\n'})
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_cpp_mode_stale include_str ({e})")
    e = stale_after("echo clang-format --dry-run x.cpp", cpp_base.rstrip("\n") + " // c\n")
    expect(e["state"] == "stale" and "code" in e["stale_reasons"], f"fp_cpp_mode_stale clang_format ({e})")
    expect(_fp_case_mode(vs, "clang-tidy x.cpp") == "raw", "fp_cpp_mode_stale clang-tidy mode")
    print("fp_cpp_mode_stale ... ok")
    print("SUITE fingerprint-cpp OK")


_GPU_FP_DEPS = '    deps: ["."]\n    deps_exclude: [".laiath/tasks/**"]'


def _gpu_fp_setup(files: dict, extra_cases: str = "", env_extra: dict | None = None) -> tuple:
    """Repo with committed `files`, a GPU case G (fake exec) and a machine-local twin L, both deps ["."], run once."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "fp-gpu-task"
    box = Path(_mkdtemp(prefix="vstatus-gpubox-"))
    env = {
        "LAIATH_GPU_EXEC": _write_script(box / "forward.sh", '#!/bin/bash\neval "$1"\n'),
        "LAIATH_GPU_PROBE": _write_script(box / "probe.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n"),
        "LAIATH_GPU_MACHINE": "testgpu",
        **(env_extra or {}),
    }
    _testset_with_cases(
        task,
        _GPU_CASE_TMPL.format(cid="G", cmd="echo ok; exit 0", evidence=_GPU_FP_DEPS)
        + _CASE_WITH_CMD_TMPL.format(cid="L", cmd="echo ok; exit 0", evidence=_GPU_FP_DEPS)
        + extra_cases,
    )
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        _fp_write(repo, name, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    for cid in ("G", "L"):
        rc, out, err = _run(repo, "run", str(task), cid, env_extra=env)
        expect(rc == 0, f"fp_gpu setup: run {cid} (rc={rc}, out={out!r}, err={err!r})")
    return repo, task, env


def _gpu_fp_entries(repo: Path, task: Path, env: dict) -> dict:
    rc, out, err = _run(repo, "build", str(task), env_extra=env)
    expect(rc == 0, f"fp_gpu build (rc={rc}, err={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    return _flat_entries(status)


def _gpu_fp_impact(repo: Path, task: Path, env: dict, target: str) -> list:
    rc, out, err = _run(repo, "impact", str(task), "--target", target, env_extra=env)
    expect(rc == 0 and "IMPACT " in out, f"fp_gpu impact (rc={rc}, out={out!r}, err={err!r})")
    return json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])["affected"]


_GPU_FP_FILES = {
    "README.md": "r\n", "x.rs": "fn main() {}\n", ".laiath/scripts/h.py": "x = 1\n",
    "tools/run.sh": "echo a\n", "Cargo.toml": '[package]\nname = "a"\n',
}


def test_fingerprint_gpu() -> None:
    vs = _vs_module()
    # --- fp_gpu_rules: predicate table over _tree_diff on a real two-commit repo
    repo = _init_repo()
    base = {
        "README.md": "a\n", "docs/x.txt": "a\n", ".laiath/scripts/h.py": "a = 1\n", "tools/run.sh": "a\n",
        "conf/a.yaml": "a: 1\n", "p/product.toml": "a = 1\n", "old.md": "a\n", "x.rs": "fn a() {}\n",
        "data.json": "{}\n", "Cargo.toml": '[package]\nname = "a"\n', "rust-toolchain.toml": "[toolchain]\n",
        ".cargo/config.toml": "a = 1\n", "engines.toml": "a = 1\n", "w/markers.yaml": "a: 1\n",
        "y.rs": 'const E: &str = include_str!("engines.toml");\n', "build.rs": "// reads markers.yaml\n",
    }
    for name, text in base.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        _fp_write(repo, name, text)
    _fp_commit(repo, "c1")
    edited = [n for n in base if n not in ("y.rs", "build.rs", "old.md")]
    for name in edited:
        extra = "[x]\n" if name == "Cargo.toml" else "fn b() {}\n" if name == "x.rs" else "b\n"
        _fp_write(repo, name, base[name] + extra)
    (repo / "old.md").unlink()
    _fp_commit(repo, "c2")
    want_ignored = {"README.md", "docs/x.txt", ".laiath/scripts/h.py", "tools/run.sh", "conf/a.yaml",
                    "p/product.toml", "old.md"}
    want_kept = {"x.rs", "data.json", "Cargo.toml", "rust-toolchain.toml", ".cargo/config.toml", "engines.toml",
                 "w/markers.yaml"}

    def diff(pins, specs=None):
        r = vs._tree_diff(repo, "HEAD~1", "HEAD", specs or ["."], gpu=pins)
        return r[0], set(r[1]), set(r[4])

    rc, names, ign = diff((frozenset(), "echo ok"))
    expect(rc == 1 and names == want_kept and ign == want_ignored, f"fp_gpu_rules gpu ({rc}, {names}, {ign})")
    rc, names, ign = diff(None)
    expect(names == want_kept | want_ignored and ign == set(), f"fp_gpu_rules pins None ({names}, {ign})")
    _, names, ign = diff((frozenset(), "bash tools/run.sh"))
    expect("tools/run.sh" in names and "tools/run.sh" not in ign, f"fp_gpu_rules cmd-named ({names})")
    _, names, ign = diff((frozenset({"conf/a.yaml"}), "echo ok"))
    expect("conf/a.yaml" in names and "conf/a.yaml" not in ign, f"fp_gpu_rules exact dep ({names})")
    pins = vs._gpu_pins({"machine": "gpu", "deps": ["conf/**", "conf/a.yaml", ":(exclude)z"], "run": {"cmd": "c"}})
    expect(pins == (frozenset({"conf/a.yaml"}), "c"), f"fp_gpu_rules _gpu_pins exact ({pins})")
    _, names, ign = diff(vs._gpu_pins({"machine": "gpu", "deps": ["conf/**"], "run": {"cmd": "c"}}))
    expect("conf/a.yaml" in ign, f"fp_gpu_rules glob dep does not pin ({names}, {ign})")
    expect(vs._gpu_pins({"machine": "local", "run": {"cmd": "c"}}) is None, "fp_gpu_rules _gpu_pins local None")
    saved = vs._run_git_command
    vs._engine_mentions_cached.cache_clear()
    try:
        vs._run_git_command = lambda args, cwd=None: (2, "", "boom") if args[0] == "grep" else saved(args, cwd=cwd)
        rc, names, ign = diff((frozenset(), "echo ok"), ["README.md"])
    finally:
        vs._run_git_command = saved
        vs._engine_mentions_cached.cache_clear()
    expect(names == {"README.md"} and not ign, f"fp_gpu_rules grep failure ({names}, {ign})")
    t = vs._toml_norm
    eq = [(b"a = 1\n", b"# c\n\na = 1\n"), (b"a = 1\n", b"a = 1\r\n"), (b"[a]\nb = 1\n", b"  # c\n[a]  \nb = 1\n")]
    ne = [(b"a = 1\n", b"a = 1 # c\n"), (b"a = 1\n", b"a = 2\n")]
    bad = [i for i, (x, y) in enumerate(eq) if t(x) is None or t(x) != t(y)]
    bad += [i for i, (x, y) in enumerate(ne) if t(x) == t(y)]
    bad += [d for d in (b'a = """\n# x\n"""\n', b"a = '''x'''\n", b"a = \xff\n") if t(d) is not None]
    expect(not bad, f"fp_gpu_rules _toml_norm (bad={bad})")
    print("fp_gpu_rules ... ok")

    # --- fp_gpu_cli_fresh: (a) committed non-engine edits, (b) uncommitted ones
    repo, task, env = _gpu_fp_setup(_GPU_FP_FILES)
    for name in ("README.md", ".laiath/scripts/h.py", "tools/run.sh"):
        _fp_write(repo, name, "changed\n")
    _fp_commit(repo)
    g = _gpu_fp_entries(repo, task, env)["G"]
    expect(g["state"] == "fresh"
           and set(g.get("ignored_paths") or []) == {"README.md", ".laiath/scripts/h.py", "tools/run.sh"},
           f"fp_gpu_cli_fresh (a) ({g})")
    expect(_gpu_fp_impact(repo, task, env, "G") == [], "fp_gpu_cli_fresh (a) impact empty")
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    expect(rc == 0, f"fp_gpu_cli_fresh (a) rerun (rc={rc}, err={err!r})")
    g = _gpu_fp_entries(repo, task, env)["G"]
    expect(g["state"] == "fresh" and g["fresh_pass_count"] == 2, f"fp_gpu_cli_fresh (a) fresh_pass_count ({g})")
    _fp_write(repo, "README.md", "dirty\n")
    # G (GPU) stays unaffected; the local twin L, stale since (a), is affected because the edit touches its deps.
    expect(_gpu_fp_impact(repo, task, env, "G") == ["L"], "fp_gpu_cli_fresh (b) impact names only the local twin")
    n_before = len((task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines())
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    n_after = len((task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines())
    expect(rc == 0 and n_after == n_before + 1 and not (task / "validation-pending.jsonl").exists(),
           f"fp_gpu_cli_fresh (b) run lands in committed runs ({rc}, {n_before}->{n_after}, err={err!r})")
    print("fp_gpu_cli_fresh ... ok")

    # --- fp_gpu_cli_stale: (c) .rs edit stale for GPU; (e) README edit stale for the local twin
    repo, task, env = _gpu_fp_setup(_GPU_FP_FILES)
    _fp_write(repo, "x.rs", "fn main() { 1; }\n")
    _fp_commit(repo)
    g = _gpu_fp_entries(repo, task, env)["G"]
    expect(g["state"] == "stale" and "code" in g["stale_reasons"], f"fp_gpu_cli_stale (c) ({g})")
    repo, task, env = _gpu_fp_setup(_GPU_FP_FILES)
    _fp_write(repo, "README.md", "changed\n")
    _fp_commit(repo)
    ents = _gpu_fp_entries(repo, task, env)
    expect(ents["G"]["state"] == "fresh" and ents["L"]["state"] == "stale" and "code" in ents["L"]["stale_reasons"],
           f"fp_gpu_cli_stale (e) ({ents['G']}, {ents['L']})")
    print("fp_gpu_cli_stale ... ok")

    # --- fp_gpu_toml: (d) comment-only Cargo.toml is fresh for GPU
    repo, task, env = _gpu_fp_setup(_GPU_FP_FILES)
    _fp_write(repo, "Cargo.toml", '# note\n[package]\n\nname = "a"\n')
    _fp_commit(repo)
    ents = _gpu_fp_entries(repo, task, env)
    expect(ents["G"]["state"] == "fresh" and ents["G"].get("normalized_paths") == ["Cargo.toml"]
           and ents["L"]["state"] == "stale", f"fp_gpu_toml ({ents['G']}, {ents['L']})")
    print("fp_gpu_toml ... ok")

    print("SUITE fingerprint-gpu OK")


# =============================================================================
# `pending-carry` (R15) and `driver-hash` (R16) suites
# =============================================================================

def _pc_setup(cid: str = "A", cmd: str = "echo ok; exit 0") -> tuple:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "pc-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence='    deps: ["m.txt"]'))
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "m v1")
    return repo, task


def _pc_entry(repo: Path, task: Path, cid: str = "A") -> dict:
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"pending_carry build (rc={rc}, err={err!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    return _flat_entries(status)[cid]


def _pc_dirty_run(repo: Path, task: Path, text: str) -> None:
    (repo / "m.txt").write_text(text, encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect((task / "validation-pending.jsonl").is_file(), f"pending_carry: run went pending (rc={rc}, out={out!r}, err={err!r})")


def test_pending_carry() -> None:
    vs = _vs_module()
    # (a) pending run on an edit, then commit the same bytes: credited
    repo, task = _pc_setup()
    _pc_dirty_run(repo, task, "v2\n")
    _git(repo, "commit", "-qam", "m v2")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and ent["last_outcome"] == "PASS" and ent.get("from_pending") is True,
           f"pending_carry_a ({ent})")
    print("pending_carry_a ... ok")
    count_a = ent["fresh_pass_count"]
    # (f) promote after (a): moves the record, no double count
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0 and "PROMOTED" in out, f"pending_carry_f promote (rc={rc}, out={out!r}, err={err!r})")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and not ent.get("from_pending") and ent["fresh_pass_count"] == count_a,
           f"pending_carry_f ({ent}, count_a={count_a})")
    print("pending_carry_f ... ok")

    # (b) commit DIFFERENT content: pending not credited
    repo, task = _pc_setup()
    _pc_dirty_run(repo, task, "v2\n")
    (repo / "m.txt").write_text("v3\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "m v3")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "not_run" and not ent.get("from_pending"), f"pending_carry_b ({ent})")
    print("pending_carry_b ... ok")

    # (d) older committed fresh PASS + newer non-matching pending: not hidden
    repo, task = _pc_setup()
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"pending_carry_d committed run (rc={rc}, err={err!r})")
    _pc_dirty_run(repo, task, "v2\n")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and ent["last_outcome"] == "PASS" and not ent.get("from_pending"),
           f"pending_carry_d ({ent})")
    print("pending_carry_d ... ok")

    # (e) at_base pending record never credited
    repo, task = _pc_setup()
    _pc_dirty_run(repo, task, "v2\n")
    _git(repo, "commit", "-qam", "m v2")
    pf = task / "validation-pending.jsonl"
    recs = _jl(pf)
    pf.write_text("".join(json.dumps({**r, "at_base": True}) + "\n" for r in recs), encoding="utf-8")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "not_run", f"pending_carry_e ({ent})")
    print("pending_carry_e ... ok")

    # (c) pending FAIL equal to HEAD wins the committed view; _impact (credit_pending=False) still sees the PASS
    repo, task = _pc_setup(cmd="test -f flag.txt")
    _pc_dirty_run(repo, task, "v2\n")  # no flag.txt -> FAIL, pending
    _git(repo, "commit", "-qam", "m v2")
    fail = _jl(task / "validation-pending.jsonl")[-1]
    expect(fail["outcome"] == "FAIL", f"pending_carry_c setup ({fail})")
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({**fail, "outcome": "PASS", "timestamp": "2000-01-01T00:00:00+00:00"}) + "\n")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and ent["last_outcome"] == "FAIL" and ent.get("from_pending") is True,
           f"pending_carry_c committed view ({ent})")
    testset = vs._load_testset(task)
    plain = vs._entries_by_id(vs._compute_status(task, repo, testset, credit_pending=False))["A"]
    expect(plain["last_outcome"] == "PASS", f"pending_carry_c credit_pending=False ({plain})")
    impact, _tree = vs._impact(task, repo, testset, ["A"])
    expect(impact.get("regressions") == ["A"], f"pending_carry_c regressions ({impact})")
    print("pending_carry_c ... ok")
    print("SUITE pending-carry OK")


def _dh_setup(cmd: str = "bash .laiath/tasks/dh-task/scenarios/d.sh", d_text: str = "# calls h.sh\nexit 0\n") -> tuple:
    repo = _init_repo()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "dh-task"
    skips = ('    deps: ["m.txt"]\n    replay: skip\n    replay_reason: "test fixture, no recorded log"\n'
             '    selftest: skip\n    selftest_reason: "test fixture, no selftest mode"')
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="A", cmd=cmd, evidence=skips))
    sc = task / "scenarios"
    sc.mkdir()
    (sc / "d.sh").write_text(d_text, encoding="utf-8")
    (sc / "h.sh").write_text("echo helper\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "setup")
    return repo, task


def test_driver_hash() -> None:
    vs = _vs_module()
    runs = lambda task: _jl(task / "validation-runs.jsonl")

    # (a) editing the task-dir driver stales the case (tree unchanged)
    repo, task = _dh_setup()
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0 and runs(task)[-1].get("drivers"), f"driver_hash_a run (rc={rc}, err={err!r}, rec={runs(task)[-1]})")
    expect(_pc_entry(repo, task)["state"] == "fresh", "driver_hash_a fresh before edit")
    (task / "scenarios" / "d.sh").write_text("# calls h.sh\nexit 0\necho edit\n", encoding="utf-8")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and ent.get("key_edits") == ["driver"] and "code" not in ent["stale_reasons"],
           f"driver_hash_a committed ({ent})")
    wk = vs._load_testset(task)
    wt = vs._verify_status(task, repo, wk, vs._snapshot(repo, vs._all_specs(wk)))
    went = vs._entries_by_id(wt)["A"]
    expect(went["state"] == "stale" and "driver" in went["stale_reasons"], f"driver_hash_a working ({went})")
    print("driver_hash_a ... ok")

    # (b) a helper named by the driver (level 2) edited
    repo, task = _dh_setup()
    _run(repo, "run", str(task), "A")
    (task / "scenarios" / "h.sh").write_text("echo changed\n", encoding="utf-8")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and ent.get("key_edits") == ["driver"], f"driver_hash_b committed ({ent})")
    wk = vs._load_testset(task)
    went = vs._entries_by_id(vs._verify_status(task, repo, wk, vs._snapshot(repo, vs._all_specs(wk))))["A"]
    expect(went["state"] == "stale" and "driver" in went["stale_reasons"], f"driver_hash_b working ({went})")
    print("driver_hash_b ... ok")

    # (c) tracked repo script named by the cmd is not hashed (only task-dir files are)
    case = {"run": {"cmd": "python .laiath/scripts/validation_lint.py"}}
    empty = Path(_mkdtemp(prefix="vstatus-dh-"))
    expect(vs._driver_hash(case, empty) is None, "driver_hash_c: tracked script excluded -> None")
    print("driver_hash_c ... ok")

    # (d) legacy record without a `drivers` key is never staled by it
    repo, task = _dh_setup()
    _run(repo, "run", str(task), "A")
    rf = task / "validation-runs.jsonl"
    rf.write_text("".join(
        json.dumps({k: v for k, v in r.items() if k != "drivers"}) + "\n" for r in runs(task)), encoding="utf-8")
    (task / "scenarios" / "d.sh").write_text("# calls h.sh\nexit 0\necho edit\n", encoding="utf-8")
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and "driver" not in ent["stale_reasons"], f"driver_hash_d ({ent})")
    print("driver_hash_d ... ok")

    # (e) _fresh_pass_count resets across a driver change
    base = {"outcome": "PASS", "commit": "c", "fingerprint": "f", "def_hash": "d"}
    expect(vs._fresh_pass_count([{**base, "drivers": "X"}, {**base, "drivers": "Y"}]) == 1
           and vs._fresh_pass_count([{**base, "drivers": "Y"}, {**base, "drivers": "Y"}]) == 2,
           "driver_hash_e")
    print("driver_hash_e ... ok")

    # (f) integrity names the changed baseline and keeps the old line
    repo, task = _dh_setup(d_text="# calls h.sh\ntest -f flag.txt\n")
    _brun(repo, "run", str(task), "A")  # FAIL (no flag.txt) -> baseline
    (task / "scenarios" / "d.sh").write_text("# calls h.sh\ntest -f flag.txt || exit 0\n", encoding="utf-8")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(f"INTEGRITY-DRIVERS diff {task.as_posix()}/driver-snapshots/" in out and f" {task.as_posix()}" in out
           and "INTEGRITY-DRIVERS-CHANGED A" in out,
           f"driver_hash_f (rc={rc}, out={out!r}, err={err!r})")
    print("driver_hash_f ... ok")

    # (g) no task-dir script: drivers is null, never `driver`
    repo, task = _dh_setup(cmd="echo ok; exit 0")
    _run(repo, "run", str(task), "A")
    rec = runs(task)[-1]
    ent = _pc_entry(repo, task)
    expect("drivers" in rec and rec["drivers"] is None and "driver" not in ent["stale_reasons"],
           f"driver_hash_g ({rec.get('drivers')!r}, {ent})")
    print("driver_hash_g ... ok")
    # (h) normalised driver hashing: comment-only edits stay fresh, anything else differs
    def dh(files: dict) -> str:
        t = Path(_mkdtemp(prefix="vstatus-dn-"))
        for n, b in files.items():
            (t / n).write_bytes(b.encode("utf-8"))
        cmd = " ".join(f"bash {n}" if n.endswith(".sh") else f"python {n}" for n in files)
        return vs._driver_hash({"run": {"cmd": cmd}}, t)
    py = "x = 1\nprint(x)\n"
    sh = "#!/bin/sh\necho hi\n"
    heredoc = "cat <<EOF\nhi\nEOF\n# c1\n"
    h1 = dh({"a.py": py}) == dh({"a.py": "# note\n\nx = 1\n\nprint(x)\n"})
    h2 = dh({"a.py": 'def f():\n    """one"""\n    return 1\n'}) == dh({"a.py": 'def f():\n    """two words"""\n    return 1\n'})
    h3 = dh({"a.sh": sh}) != dh({"a.sh": "#!/bin/sh\n# added\necho hi\n"})
    h4 = dh({"a.py": py}) != dh({"a.py": "x = 2\nprint(x)\n"})
    h5 = dh({"a.py": "x = (\n# c1\n"}) != dh({"a.py": "x = (\n# c2\n"})
    h6 = dh({"a.sh": heredoc}) != dh({"a.sh": heredoc.replace("c1", "c2")})
    h7 = dh({"a.sh": sh}) != dh({"a.sh": "#!/bin/bash\necho hi\n"})
    expect(h1 and h2 and h3 and h4 and h5 and h6 and h7, f"driver_norm {[h1, h2, h3, h4, h5, h6, h7]}")
    print("driver_norm fresh=h1,h2 stale=h3,h4,h5,h6,h7 ok")
    print("SUITE driver-hash OK")


def test_driver_arm() -> None:
    vs = _vs_module()

    def mk(files: dict) -> Path:
        t = Path(_mkdtemp(prefix="vstatus-da-"))
        (t / "scenarios").mkdir()
        for n, body in files.items():
            (t / "scenarios" / n).write_text(body, encoding="utf-8")
        return t

    def hs(t: Path, cmd: str, pre: str | None = None) -> str:
        case = {"id": "X", "run": {"cmd": cmd}}
        if pre:
            case["pre"] = {"cmd": pre}
        return vs._driver_hash(case, t)

    def legacy(t: Path, cmd: str) -> str:
        return vs._files_hash(vs._driver_files({"run": {"cmd": cmd}}, t), legacy=True)

    def row(name: str) -> None:
        print(f"ROW driver-arm:{name} OK")

    def dsetup(name: str, arg: str, text: str) -> tuple:
        repo, task = _dh_setup(cmd=f"bash .laiath/tasks/dh-task/scenarios/{name} {arg}".strip())
        (task / "scenarios" / name).write_text(text, encoding="utf-8")
        rc, out, err = _run(repo, "run", str(task), "A")
        expect(rc == 0, f"driver-arm setup run (rc={rc}, out={out!r}, err={err!r})")
        return repo, task

    def wstate(repo: Path, task: Path) -> dict:
        wk = vs._load_testset(task)
        return vs._entries_by_id(vs._verify_status(task, repo, wk, vs._snapshot(repo, vs._all_specs(wk))))["A"]

    def dstate(name: str, arg: str, old: str, new: str) -> tuple:
        """Status-build state of the case after the driver changes from `old` to `new`."""
        repo, task = dsetup(name, arg, old)
        (task / "scenarios" / name).write_text(new, encoding="utf-8")
        ent = wstate(repo, task)
        return ent["state"], ent

    tmpl = ("set -u\nSHARED=1\n# note\ncase \"$1\" in\n  a)\n    echo arm-a {A}\n    ;;\n  b)\n    echo arm-b {B}\n    ;;\n"
            "  *)\n    echo dflt {D}\n    ;;\nesac\n")

    def drv(a="1", b="1", d="1", shared=""):
        return tmpl.format(A=a, B=b, D=d).replace("SHARED=1", f"SHARED=1{shared}")

    ca, cb, cc = "bash d.sh a", "bash d.sh b", "bash d.sh zzz"
    # read-arm-stales: arm-A edit stales A only
    t0, t1 = mk({"d.sh": drv()}), mk({"d.sh": drv(a="2")})
    expect(hs(t0, ca) != hs(t1, ca) and hs(t0, cb) == hs(t1, cb) and hs(t0, cc) == hs(t1, cc), "read-arm-stales hash")
    for arg, want in (("a", "stale"), ("b", "fresh"), ("zzz", "fresh")):
        got, ent = dstate("d.sh", arg, drv(), drv(a="2"))
        expect(got == want, f"read-arm-stales state {arg}: {got} != {want} ({ent})")
    row("read-arm-stales")
    # shared-text edit stales both
    t2 = mk({"d.sh": drv(shared="; X=2")})
    expect(hs(t0, ca) != hs(t2, ca) and hs(t0, cb) != hs(t2, cb), "shared-edit")
    row("shared-edit-stales-both")
    # `*)` default arm selected by an unmatched literal argument
    t3 = mk({"d.sh": drv(d="2")})
    expect(hs(t0, cc) != hs(t3, cc) and hs(t0, ca) == hs(t3, ca), "default-arm")
    row("default-arm")
    # comment-only edit stays fresh
    t4 = mk({"d.sh": drv().replace("# note", "# changed")})
    expect(hs(t0, ca) == hs(t4, ca), "comment-fresh")
    row("comment-fresh")
    # argv union over pre + run
    expect(hs(t0, ca, pre=cb) != hs(t1, ca, pre=cb) and hs(t0, cb, pre=cb) == hs(t1, cb, pre=cb)
           and hs(mk({"d.sh": drv(b="2")}), cc, pre=ca) == hs(t0, cc, pre=ca), "pre-run-union")
    row("pre-run-union")
    # snapshot-agrees: the record hash and the snapshot check use the same unit text
    task = mk({"d.sh": drv()})
    case = {"id": "X", "run": {"cmd": ca}}
    h = vs._driver_hash(case, task)
    vs._snapshot_drivers(case, task, h)
    expect((task / vs.SNAPSHOT_DIR / h[:12] / "scenarios" / "d.sh").is_file(), "snapshot written for arm hash")
    expect(vs._files_hash(vs._driver_files(case, task)) == h, "snapshot-agrees")
    fb = {"bash-source": 'echo "$BASH_SOURCE"\n' + drv(), "glob": drv().replace("  b)", "  b*)"),
          "bracket": drv().replace("  b)", "  [^a])"), "ml-quote": drv().replace("echo arm-a 1", 'echo "x\ny"')}
    for name, body in list(fb.items()) + [("arm", drv())]:
        repo, ftask = dsetup("d.sh", "a", body)
        rec = _jl(ftask / "validation-runs.jsonl")[-1]
        ent = wstate(repo, ftask)
        rc, out, err = _brun(repo, "integrity", str(ftask))
        expect(rec.get("drivers") and ent["state"] == "fresh" and "driver" not in ent["stale_reasons"]
               and "INTEGRITY-DRIVERS-CHANGED" not in out, f"snapshot-agrees {name} ({ent}, {out!r})")
        expect((ftask / vs.SNAPSHOT_DIR / rec["drivers"][:12]).is_dir(), f"snapshot-agrees {name} snapshot written")
    # whole-file shapes named by the testset: variable arg, fall-through, no case statement, `$0`
    for name, body, cmd in (("variable-arg", drv(), 'bash .laiath/tasks/dh-task/scenarios/d.sh $X'),
                            ("fallthrough", drv().replace(";;", ";&", 1), None),
                            ("no-case", "echo hi\n", None),
                            ("self-call-0", 'SELFCALL_DEPTH=$((${SELFCALL_DEPTH:-0}+1)); export SELFCALL_DEPTH; '
                             '[ "$SELFCALL_DEPTH" -le 3 ] || { echo DEPTH-EXCEEDED; exit 97; }\n'
                             + drv() + '[ "$1" = stop ] || bash $0 stop\n', None)):
        repo, ftask = _dh_setup(cmd=cmd or "bash .laiath/tasks/dh-task/scenarios/d.sh a")
        (ftask / "scenarios" / "d.sh").write_text(body, encoding="utf-8")
        rc, out, err = _run(repo, "run", str(ftask), "A", *(("--timeout", "15") if name == "self-call-0" else ()),
                            env_extra={"X": "a"})
        rec = _jl(ftask / "validation-runs.jsonl")[-1]
        if name == "self-call-0":
            lp = Path(str(rec["artifact"]))
            lp = next(c for c in (lp, ftask / lp, repo / lp) if c.is_file())
            text = lp.read_text(encoding="utf-8", errors="replace")
            expect(rec["outcome"] == "PASS" and "[validation_status] TIMEOUT" not in text
                   and "DEPTH-EXCEEDED" not in text and text.count("arm-a 1") == 1 and text.count("dflt 1") == 1
                   and "fork" not in text.lower() and "resource temporarily unavailable" not in text.lower()
                   and "cannot allocate memory" not in text.lower(), f"self-call-bounded ({rec.get('outcome')}, {text!r})")
            row("self-call-bounded")
        ent = wstate(repo, ftask)
        rc, out, err = _brun(repo, "integrity", str(ftask))
        expect(rec.get("drivers") and ent["state"] == "fresh" and "driver" not in ent["stale_reasons"]
               and "INTEGRITY-DRIVERS-CHANGED" not in out, f"snapshot-agrees {name} ({ent}, {out!r}, {err!r})")
        expect((ftask / vs.SNAPSHOT_DIR / rec["drivers"][:12]).is_dir(), f"snapshot-agrees {name} snapshot written")
    row("snapshot-agrees")
    # alias-var-fresh: newtest2 shape, TIER="${1:-}" and several top-level case statements
    me = ("#!/bin/bash\nset -u\nTIER=\"${1:-}\"\nRUNS=/c/tmp\nlog() { echo \"$*\"; }\n"
          "case \"$TIER\" in\n  smoke|quick) MODE=s ;;\n  full) MODE=f ;;\n  *) log bad; exit 2 ;;\nesac\n"
          "case \"$TIER\" in\n  smoke)\n    log smoke-@S@\n    ;;\n  full)\n    cat <<EOF\nfull-@F@ $RUNS\nEOF\n    ;;\nesac\n"
          "case \"$1\" in\n  smoke) echo tail-@T@ ;;\n  full) echo tail-f ;;\nesac\n")
    def mefmt(kw: dict) -> str:
        out = me
        for k, v in kw.items():
            out = out.replace(f"@{k}@", v)
        return out

    base = dict(S="1", F="1", T="1")
    m0 = mk({"me.sh": mefmt(base)})
    ms = mk({"me.sh": mefmt({**base, "S": "2"})})
    mf = mk({"me.sh": mefmt({**base, "F": "2"})})
    mt = mk({"me.sh": mefmt({**base, "T": "2"})})
    sm, fu = "bash me.sh smoke", "bash me.sh full"
    expect(hs(m0, sm) != hs(ms, sm) and hs(m0, fu) == hs(ms, fu), "alias smoke arm")
    expect(hs(m0, fu) != hs(mf, fu) and hs(m0, sm) == hs(mf, sm), "alias full arm (heredoc body)")
    expect(hs(m0, sm) != hs(mt, sm) and hs(m0, fu) == hs(mt, fu), "plain $1 statement")
    for (arg, new, want) in (("smoke", {**base, "S": "2"}, "stale"), ("full", {**base, "S": "2"}, "fresh"),
                             ("full", {**base, "F": "2"}, "stale"), ("smoke", {**base, "F": "2"}, "fresh"),
                             ("smoke", {**base, "T": "2"}, "stale"), ("full", {**base, "T": "2"}, "fresh")):
        got, ent = dstate("me.sh", arg, mefmt(base), mefmt(new))
        expect(got == want, f"alias-var-fresh state {arg} {new}: {got} != {want} ({ent})")
    row("alias-var-fresh")
    # fallback-shapes: each gives exactly the whole-file hash
    shapes = {
        "variable": (drv(), "bash d.sh $X"),
        "no-arg": (drv(), "bash d.sh"),
        "fallthrough": (drv().replace(";;", ";&", 1), ca),
        "self-call": (drv() + "bash $0 a\n", ca),
        "no-case": ("echo hi\n", ca),
        "shift": ("shift\n" + drv(), ca),
        "extglob": (drv().replace("  b)", "  @(b|c))"), cb),
        "syntax-error": ("case \"$1\" in\n a) echo x\n", ca),
        "bash-source": ('echo "$BASH_SOURCE"\n' + drv(), ca),
        "own-basename": ("# d.sh helper\n" + drv() + "echo d.sh\n", ca),
        "set--": ("set -- x\n" + drv(), ca),
        "glob-arm": (drv().replace("  b)", "  b*)"), cb),
        "bracket-arm": (drv().replace("  b)", "  [^a])"), cb),
        "plus-selector": (drv().replace('"$1"', '"${1:+x}"'), ca),
        "ml-quote": (drv().replace("echo arm-a 1", 'echo "x\ny"'), ca),
        "stray-brace": (drv() + "}\n", ca),
    }
    for name, (body, cmd) in shapes.items():
        t = mk({"d.sh": body})
        expect(hs(t, cmd) == legacy(t, cmd), f"fallback-shapes {name}")
    # a driver sourced by another driver: whole-file hash
    t = mk({"d.sh": drv(), "o.sh": "source d.sh a\n"})
    cmd = "bash d.sh a && bash o.sh"
    expect(hs(t, cmd) == legacy(t, cmd), "fallback-shapes sourced")
    # invoked twice (args a and b): an edit of either arm stales
    cab = "bash d.sh a && bash d.sh b"
    expect(hs(t0, cab) != hs(t1, cab) and hs(t0, cab) != hs(mk({"d.sh": drv(b="2")}), cab)
           and hs(t0, cab) == hs(mk({"d.sh": drv(d="2")}), cab), "fallback-shapes invoked-twice")
    row("fallback-shapes")
    # comment-heredoc-arm: apostrophes only in a trailing comment and a heredoc body keep the arm hash
    ch = drv().replace("echo arm-a 1", "echo arm-a 1 # it's fine").replace(
        "echo arm-b 1", "cat <<EOF\ndon't {B}\nEOF").replace("{B}", "1")
    th, th2 = mk({"d.sh": ch}), mk({"d.sh": ch.replace("don't 1", "don't 2")})
    expect(hs(th, ca) != legacy(th, ca), "comment-heredoc-arm: arm hash, not whole-file")
    expect(hs(th, ca) == hs(th2, ca) and hs(th, cb) != hs(th2, cb), "comment-heredoc-arm: arm b edit leaves arm a")
    row("comment-heredoc-arm")
    # legacy-record-fresh: a stored whole-file hash of the same files is not an edit; any other value is
    t = mk({"d.sh": drv()})
    c = {"id": "X", "run": {"cmd": ca}}
    new_h, old_h = vs._driver_hash(c, t), legacy(t, ca)
    expect(new_h != old_h, "arm hash differs from whole-file hash")
    expect(not vs._drivers_differ(old_h, new_h, c, t) and not vs._drivers_differ(new_h, new_h, c, t)
           and not vs._drivers_differ(new_h, old_h, c, t) and vs._drivers_differ("0" * 64, new_h, c, t),
           "legacy-record-fresh helper")

    def to_legacy(task: Path) -> None:
        rf = task / "validation-runs.jsonl"
        recs = _jl(rf)
        leg = vs._files_hash(vs._driver_files(vs._load_testset(task)["cases"][0], task), legacy=True)
        rf.write_text("".join(json.dumps({**r, "drivers": leg}) + "\n" for r in recs), encoding="utf-8")
        kf = task / vs.KEYS_FILE
        if kf.is_file():
            k = json.loads(kf.read_text(encoding="utf-8"))
            for e in k["cases"].values():
                e["drivers"] = leg
            kf.write_text(json.dumps(k), encoding="utf-8")

    repo, task = dsetup("d.sh", "a", drv())
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0, f"legacy-record-fresh promote (rc={rc}, out={out!r}, err={err!r})")
    to_legacy(task)
    ent = _pc_entry(repo, task)
    expect(ent["state"] == "fresh" and "driver" not in ent["stale_reasons"] and not ent.get("key_edits"),
           f"legacy-record-fresh state ({ent})")
    n_runs = len(_jl(task / "validation-runs.jsonl"))
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and len(_jl(task / "validation-runs.jsonl")) == n_runs,
           f"legacy-record-fresh remaining selects nothing (rc={rc}, out={out!r}, err={err!r})")
    # an edit of the arm still stales a legacy-hash record
    (task / "scenarios" / "d.sh").write_text(drv(a="2"), encoding="utf-8")
    expect(wstate(repo, task)["state"] == "stale", "legacy-record-fresh: edit stales")
    # FAIL under the legacy hash, FAIL under the new hash on unchanged files: one key
    repo, task = _dh_setup(cmd="bash .laiath/tasks/dh-task/scenarios/d.sh a")
    (task / "scenarios" / "d.sh").write_text(drv().replace("echo arm-a 1", "test -f flag.txt"), encoding="utf-8")
    _run(repo, "run", str(task), "A")
    expect(_jl(task / "validation-runs.jsonl")[-1]["outcome"] == "FAIL", "legacy-record-fresh: first FAIL")
    to_legacy(task)
    _run(repo, "run", str(task), "A")
    recs = _jl(task / "validation-runs.jsonl")
    expect(len(recs) == 2 and recs[0]["drivers"] != recs[1]["drivers"] and recs[1]["outcome"] == "FAIL",
           f"legacy-record-fresh: second FAIL recorded ({recs})")
    ent = _pc_entry(repo, task)
    expect(ent.get("fail_final") is True and ent.get("fail_confirmed") is True,
           f"legacy-record-fresh: one key ({ent})")
    # prerequisite whose records straddle the legacy -> new hash on unchanged files: D keeps fail_final
    repo, task = _dh_setup(cmd="bash .laiath/tasks/dh-task/scenarios/d.sh a")
    (repo / "p.txt").write_text("v1\n", encoding="utf-8")
    skips = ('    replay: skip\n    replay_reason: "test fixture, no recorded log"\n'
             '    selftest: skip\n    selftest_reason: "test fixture, no selftest mode"')
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(
        cid="P", cmd="bash .laiath/tasks/dh-task/scenarios/d.sh a", evidence='    deps: ["p.txt"]\n' + skips)
        + _CASE_WITH_CMD_TMPL.format(cid="D", cmd="test -f flag.txt", evidence='    deps: ["m.txt"]\n' + skips)
        .replace("run:", "after: [P]\n    run:", 1))
    (task / "scenarios" / "d.sh").write_text(drv(), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "prereq setup")
    _run(repo, "run", str(task), "P")
    _run(repo, "run", str(task), "D")
    _run(repo, "run", str(task), "D")
    ent = _pc_entry(repo, task, "D")
    expect(ent.get("fail_final") is True and ent.get("fail_confirmed") is True, f"legacy-record-fresh prereq setup ({ent})")
    rf = task / "validation-runs.jsonl"
    leg = vs._files_hash(vs._driver_files(vs._load_testset(task)["cases"][0], task), legacy=True)
    rf.write_text("".join(json.dumps({**r, "drivers": leg} if r.get("case") == "P" else r) + "\n" for r in _jl(rf)),
                  encoding="utf-8")
    _run(repo, "run", str(task), "P")
    precs = [r for r in _jl(rf) if r.get("case") == "P"]
    expect(len(precs) == 2 and precs[0]["drivers"] != precs[1]["drivers"], f"legacy-record-fresh prereq records ({precs})")
    ent = _pc_entry(repo, task, "D")
    expect(ent.get("fail_final") is True and ent.get("fail_confirmed") is True,
           f"legacy-record-fresh prereq: legacy->new hash keeps fail_final ({ent})")
    (repo / "p.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "prereq deps")
    ent = _pc_entry(repo, task, "D")
    expect(not ent.get("fail_final"), f"legacy-record-fresh prereq: a deps edit still clears ({ent})")
    row("legacy-record-fresh")
    # fallback-no-bash: bash missing from PATH -> whole-file hash
    t = mk({"d.sh": drv()})
    saved = os.environ.get("PATH", "")
    os.environ["PATH"] = str(Path(_mkdtemp(prefix="vstatus-nobash-")))
    try:
        nb = hs(t, ca)
    finally:
        os.environ["PATH"] = saved
    expect(nb == legacy(t, ca) and nb != hs(t, ca), "fallback-no-bash")
    stub = Path(_mkdtemp(prefix="vstatus-stubbash-"))
    if os.name == "nt":
        (stub / "bash.cmd").write_text("@echo unexpected output\r\n", encoding="utf-8")
    else:
        (stub / "bash").write_text("#!/bin/sh\necho unexpected output\n", encoding="utf-8")
        (stub / "bash").chmod(0o755)
    os.environ["PATH"] = str(stub) + os.pathsep + saved
    try:
        sb = hs(t, ca)
    finally:
        os.environ["PATH"] = saved
    expect(sb == legacy(t, ca), "fallback-no-bash stub bash")
    row("fallback-no-bash")
    print("SUITE driver-arm OK")


_KP_OK = "# v1\nexit 0\n"


def _kp_setup(spec: list, gpu: bool = False) -> tuple:
    """Repo + task `kp-task`; spec = [(case id, driver script name, script text)]; scripts are gitignored."""
    repo = _init_repo()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "kp-task"
    skips = ('    deps: ["m.txt"]\n    replay: skip\n    replay_reason: "test fixture, no recorded log"\n'
             '    selftest: skip\n    selftest_reason: "test fixture, no selftest mode"')
    yaml = ""
    for cid, script, _text in spec:
        cmd = f"bash .laiath/tasks/kp-task/scenarios/{script}"
        yaml += (_GPU_CASE_TMPL.format(cid=cid, cmd=cmd, evidence=skips.split("\n", 1)[1]) if gpu
                 else _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=skips))
    _testset_with_cases(task, yaml)
    sc = task / "scenarios"
    sc.mkdir()
    for _cid, script, text in spec:
        (sc / script).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "setup")
    return repo, task


def _kp_edit(task: Path, script: str, text: str) -> None:
    (task / "scenarios" / script).write_text(text, encoding="utf-8")


def _kp_status(task: Path) -> dict:
    """The ON-DISK validation-status.json (no rebuild)."""
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))


def test_key_pending() -> None:
    vs = _vs_module()
    n = lambda task, f="validation-runs.jsonl": len(_jl(task / f)) if (task / f).is_file() else 0
    # HOOK-CHANGE-TRIAGE 2026-12-16 HG-050: the run line ends with the HG-022 box label; the pending suffix
    # sits before it. verdict: TEST-WRONG
    tail = lambda out: re.sub(r" box=.*$", "", out.strip())

    # driver_edit_pending + output_suffix + gate_blocked_key_edits + gate_file_blocked_key_edits (RT-01)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0 and "pending" not in out and n(task) == 1, f"kp first run commits (rc={rc}, out={out!r})")
    expect(_kp_status(task)["summary"]["gate_ready"] is True and _kp_status(task)["summary"]["key_edits"] == [],
           "kp gate ready before the edit")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0 and tail(out).endswith("(uncommitted: pending) reason=driver"), f"kp output_suffix ({out!r}, {err!r})")
    expect(n(task) == 1 and n(task, "validation-pending.jsonl") == 1
           and _jl(task / "validation-pending.jsonl")[-1]["pending_reason"] == ["driver"], "kp record is pending with reason")
    disk = _kp_status(task)
    expect(disk["summary"]["key_edits"] == ["A"] and disk["summary"]["gate_ready"] is False
           and disk["summary"]["gate_clear"] is False, f"kp gate_file_blocked_key_edits ({disk['summary']})")
    ent = _flat_entries(disk)["A"]
    expect(ent["state"] == "fresh" and ent["last_outcome"] == "PASS" and ent["key_edits"] == ["driver"]
           and not ent.get("from_pending"), f"kp committed stays fresh PASS with key_edits ({ent})")
    tset = vs._load_testset(task)
    went = vs._entries_by_id(vs._verify_status(task, repo, tset, vs._snapshot(repo, vs._all_specs(tset))))["A"]
    expect(went["state"] == "fresh" and went["last_outcome"] == "PASS", f"kp verify view fresh PASS ({went})")
    rc, out, err = _run(repo, "summary", str(task))
    expect('"key_edits": ["A"]' in out, f"kp summary shows key_edits ({out!r})")
    print("driver_edit_pending ... ok")
    print("output_suffix ... ok")
    print("gate_blocked_key_edits ... ok")
    print("gate_file_blocked_key_edits ... ok")

    # remaining_refused_key_edits: exit 6, no record
    before = (n(task), n(task, "validation-pending.jsonl"))
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "promote first" in err and (n(task), n(task, "validation-pending.jsonl")) == before,
           f"kp remaining_refused_key_edits (rc={rc}, err={err!r})")
    print("remaining_refused_key_edits ... ok")

    # append path: a record appended after a driver edit is pending too
    rc, out, err = _run(repo, "append", str(task), json.dumps({"case": "A", "outcome": "PASS"}))
    expect(rc == 0 and tail(out).endswith("(uncommitted: pending) reason=driver"), f"kp append reason ({out!r}, {err!r})")
    print("append_reason ... ok")

    # def edit -> reason=def
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8").replace("a.sh", "a.sh ok"), encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(tail(out).endswith("(uncommitted: pending) reason=def") and n(task) == 1, f"kp def edit ({out!r}, {err!r})")
    ent = _flat_entries(_kp_status(task))["A"]
    expect(ent["state"] == "fresh" and ent["key_edits"] == ["def"], f"kp def key_edits ({ent})")
    print("def_edit_pending ... ok")

    # reason_order: tracked edit + driver edit -> code,driver
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(tail(out).endswith("reason=code,driver"), f"kp reason_order ({out!r}, {err!r})")
    print("reason_order ... ok")

    # credit_refused_key_dirty: a pending FAIL on the committed tree is not credited to the committed view
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 1\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("FAIL" in out and "reason=driver" in out, f"kp pending FAIL ({out!r})")
    ent = _flat_entries(_kp_status(task))["A"]
    expect(ent["last_outcome"] == "PASS" and not ent.get("from_pending") and ent["state"] == "fresh",
           f"kp credit_refused_key_dirty ({ent})")
    print("credit_refused_key_dirty ... ok")

    # shared driver: promote refused while the sibling is in to_run; then promote ok
    repo, task = _kp_setup([("A", "s.sh", _KP_OK), ("C", "s.sh", _KP_OK), ("D", "d.sh", _KP_OK),
                            ("F", "f.sh", "# v1\nexit 1\n")])
    for cid in "ACDF":
        _run(repo, "run", str(task), cid)
    expect(n(task) == 4, "kp four committed records")
    _kp_edit(task, "s.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("reason=driver" in out, f"kp shared run A pending ({out!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 3 and "to_run: C" in out and not (task / "validation-keys.json").exists(),
           f"kp promote_refused_shared_driver (rc={rc}, out={out!r}, err={err!r})")
    print("promote_refused_shared_driver ... ok")
    rc, out, err = _run(repo, "run", str(task), "C")
    expect("reason=driver" in out, f"kp shared run C pending ({out!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0 and "PROMOTED 2 records" in out and "PROMOTED-KEYS A, C" in out,
           f"kp promote ok (rc={rc}, out={out!r}, err={err!r})")
    expect(n(task) == 6 and not (task / "validation-pending.jsonl").exists(), "kp records moved")
    keys = json.loads((task / "validation-keys.json").read_text(encoding="utf-8"))
    expect(keys["schema"] == "validation-keys/v1" and sorted(keys["cases"]) == ["A", "C", "D", "F"]
           and all(set(v) == {"def_hash", "drivers"} for v in keys["cases"].values()), f"kp promote_writes_all_keys ({keys})")
    st = _kp_status(task)
    ents = _flat_entries(st)
    expect(st["summary"]["key_edits"] == [] and all("key_edits" not in e for e in ents.values())
           and ents["A"]["state"] == ents["C"]["state"] == "fresh", f"kp committed after promote ({st['summary']})")
    print("promote_ok ... ok")
    print("promote_writes_all_keys ... ok")

    # remaining_runs_old_key_case: FAIL case F, driver fixed; promote advances its key; --remaining records it committed
    _kp_edit(task, "f.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "promote first" in err and "F" in err, f"kp remaining refused for F (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task))
    expect(rc == 0 and "PROMOTED-KEYS F" in out, f"kp promote advances F key (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--remaining")  # WP1b: the driver:F item needs the key review first (RT-21)
    expect(rc == 6 and "key review first; open integrity items driver:A, driver:C, driver:F" in err,
           f"kp key review first (rc={rc}, err={err!r})")
    for key in ("driver:A", "driver:C", "driver:F"):  # A and C share the edited s.sh (one item per case)
        rc, out, err = _brun(repo, "integrity", str(task), "--accept", key, "--reason", "reviewed: driver fix, same criterion")
        expect(rc == 0 and f"INTEGRITY-ACCEPTED {key}" in out, f"kp accept {key} (rc={rc}, out={out!r}, err={err!r})")
    fent = _flat_entries(_kp_status(task))["F"]
    expect(fent["state"] == "stale" and "driver" in fent["stale_reasons"] and "key_edits" not in fent,
           f"kp F committed stale driver ({fent})")
    before = n(task)
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and n(task) == before + 1 and _jl(task / "validation-runs.jsonl")[-1]["case"] == "F"
           and not (task / "validation-pending.jsonl").exists(), f"kp remaining_runs_old_key_case (rc={rc}, out={out!r}, err={err!r})")
    expect(_flat_entries(_kp_status(task))["F"]["state"] == "fresh", "kp F fresh after --remaining")
    print("remaining_runs_old_key_case ... ok")

    # promote_drops_other_key: a pending record made under an older driver is dropped as other-key
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v3\nexit 0\n")
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    hist = _jl(task / "validation-pending-history.jsonl")
    expect(rc == 0 and "PROMOTED 1 records" in out and [h["dropped_reason"] for h in hist] == ["other-key"],
           f"kp promote_drops_other_key (rc={rc}, out={out!r}, hist={hist})")
    print("promote_drops_other_key ... ok")

    # first run without a promoted key commits directly; a never-run case keeps committing after a promote (RT-02)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK), ("B", "b.sh", _KP_OK)])
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("pending" not in out and n(task) == 1, f"kp first run without promoted key commits ({out!r})")
    rc, out, err = _run(repo, "promote", str(task))
    expect(rc == 0, f"kp promote with nothing pending (rc={rc}, err={err!r})")
    keys = json.loads((task / "validation-keys.json").read_text(encoding="utf-8"))
    expect(sorted(keys["cases"]) == ["A"], f"kp keys only for committed cases ({keys})")
    _kp_edit(task, "b.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and n(task) == 2 and _jl(task / "validation-runs.jsonl")[-1]["case"] == "B"
           and "key_edits" not in _flat_entries(_kp_status(task))["B"], f"kp remaining_runs_never_run_case (rc={rc}, err={err!r})")
    print("remaining_runs_never_run_case ... ok")

    # legacy_fields: a committed record without def_hash / drivers never makes a driver / def reason
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    rf = task / "validation-runs.jsonl"
    rf.write_text("".join(json.dumps({k: v for k, v in r.items() if k not in ("drivers", "def_hash")}) + "\n"
                          for r in _jl(rf)), encoding="utf-8")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("pending" not in out and n(task) == 2, f"kp legacy_fields ({out!r})")
    print("legacy_fields ... ok")

    # driver_only_sync_head: a driver-only pending GPU run syncs HEAD, not a snapshot
    repo, task = _kp_setup([("G", "g.sh", _KP_OK)], gpu=True)
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    scripts = repo / "scripts"
    scripts.mkdir()
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(
        scripts / "sync.sh",
        '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    synced = repo / "synced.txt"
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix()}
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    expect(rc == 0 and "G PASS" in out and n(task) == 1, f"kp gpu first run (rc={rc}, out={out!r}, err={err!r})")
    _kp_edit(task, "g.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    expect("reason=driver" in out and synced.read_text(encoding="utf-8").split() == [head, head],
           f"kp driver_only_sync_head (out={out!r}, err={err!r}, sync={synced.read_text(encoding='utf-8').split()})")
    expect("sync_commit" not in _jl(task / "validation-pending.jsonl")[-1], "kp no snapshot sync_commit")
    print("driver_only_sync_head ... ok")
    # driver_only_dirty_elsewhere_sync_snapshot: a driver-only pending GPU run on a tree whose code outside the case
    # scope differs from HEAD syncs the snapshot (the hook ships that tree and refuses a HEAD sync: tree-dirty)
    (repo / "o.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "o.txt")
    _git(repo, "commit", "-q", "-m", "out-of-scope file")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "o.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "o.txt")
    _kp_edit(task, "g.sh", "# v3\nexit 0\n")
    synced.write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    got = synced.read_text(encoding="utf-8").split()
    rec = _jl(task / "validation-pending.jsonl")[-1]
    expect("reason=driver" in out and len(got) == 1 and got[0] != head and rec.get("sync_commit") == got[0]
           and rec.get("remote_commit") == got[0],
           f"kp driver_only_dirty_elsewhere_sync_snapshot (out={out!r}, err={err!r}, sync={got}, rec={rec})")
    print("driver_only_dirty_elsewhere_sync_snapshot ... ok")
    # HOOK-CHANGE-TRIAGE 2026-12-16 unstaged out-of-scope edit missing from the sync snapshot (E1 remote-stale tree-dirty) verdict: ADDED
    # unstaged_elsewhere_in_snapshot: an UNSTAGED edit outside every case spec is in the synced snapshot tree (the hook
    # compares the whole working tree with it; a HEAD blob there is refused as tree-dirty)
    _git(repo, "reset", "-q", "--", "o.txt")
    (repo / "o.txt").write_text("v3\n", encoding="utf-8")
    _kp_edit(task, "g.sh", "# v4\nexit 0\n")
    synced.write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    got = synced.read_text(encoding="utf-8").split()
    blob = _git(repo, "show", f"{got[0]}:o.txt").stdout if got else ""
    expect(len(got) == 1 and got[0] != head and blob == "v3\n",
           f"kp unstaged_elsewhere_in_snapshot (out={out!r}, err={err!r}, sync={got}, o.txt={blob!r})")
    print("unstaged_elsewhere_in_snapshot ... ok")
    # HOOK-CHANGE-TRIAGE 2026-12-16 committed (no-reason) GPU run on a tree dirty outside its scope synced HEAD (V20 remote-stale tree-dirty) verdict: ADDED
    # committed_dirty_elsewhere_sync_snapshot: a run with no pending reason on a tree whose code outside the case scope
    # differs from HEAD syncs the snapshot (not HEAD, which the hook refuses), records committed, carries sync_commit
    repo, task = _kp_setup([("G", "g.sh", _KP_OK)], gpu=True)
    scripts = repo / "scripts"
    scripts.mkdir()
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    probe = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(
        scripts / "sync.sh",
        '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    synced = repo / "synced.txt"
    env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe, "LAIATH_GPU_SYNC": sync,
           "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix()}
    (repo / "o.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "o.txt")
    _git(repo, "commit", "-q", "-m", "out-of-scope file")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "o.txt").write_text("v2\n", encoding="utf-8")
    synced.write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "G", env_extra=env)
    got = synced.read_text(encoding="utf-8").split()
    blob = _git(repo, "show", f"{got[0]}:o.txt").stdout if got else ""
    rec = _jl(task / "validation-runs.jsonl")[-1] if (task / "validation-runs.jsonl").is_file() else {}
    expect(rc == 0 and "G PASS" in out and "pending" not in out and len(got) == 1 and got[0] != head
           and blob == "v2\n" and rec.get("sync_commit") == got[0] and rec.get("remote_commit") == got[0],
           f"kp committed_dirty_elsewhere_sync_snapshot (rc={rc}, out={out!r}, err={err!r}, sync={got}, rec={rec})")
    print("committed_dirty_elsewhere_sync_snapshot ... ok")
    # stale_sweep_shared_driver: --stale --target runs the sibling on the shared edited driver (RT-09)
    repo, task = _kp_setup([("V10", "s.sh", _KP_OK), ("V11", "s.sh", _KP_OK), ("V12", "u.sh", _KP_OK)])
    for cid in ("V10", "V11", "V12"):
        _run(repo, "run", str(task), cid)
    _kp_edit(task, "s.sh", "# v2\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "V10")
    expect("reason=driver" in out, f"kp sweep V10 pending ({out!r}, {err!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "V10")
    expect(rc == 0 and "V11 PASS" in out and "SKIP-FRESH V10" in out
           and "V10 PASS" not in out and "V12 PASS" not in out,
           f"kp stale_sweep_shared_driver run (rc={rc}, out={out!r}, err={err!r})")
    expect(sorted(r["case"] for r in _jl(task / "validation-pending.jsonl")) == ["V10", "V11"],
           "kp stale sweep recorded V11 pending")
    rc, out, err = _run(repo, "promote", str(task), "--target", "V10")
    expect(rc == 0, f"kp stale_sweep_shared_driver promote (rc={rc}, out={out!r}, err={err!r})")
    print("stale_sweep_shared_driver ... ok")

    # promote_keys_write_fails_keeps_pending: a keys-file write failure leaves the pending file intact (RT-08)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    pend = task / "validation-pending.jsonl"
    before_bytes = pend.read_bytes()
    (task / "validation-keys.json.tmp").mkdir()  # the tmp write target is a directory -> OSError
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 1 and "promote failed" in err and pend.is_file() and pend.read_bytes() == before_bytes,
           f"kp promote_keys_write_fails_keeps_pending (rc={rc}, err={err!r})")
    print("promote_keys_write_fails_keeps_pending ... ok")

    # promote_retry_no_duplicate_runs: a retry after a failed promote does not append the same records twice
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    pend_ts = [r.get("timestamp") for r in _jl(task / "validation-pending.jsonl") if r.get("case") == "A"]
    (task / "validation-keys.json.tmp").mkdir()
    rc1, _o, _e = _run(repo, "promote", str(task), "--target", "A")
    (task / "validation-keys.json.tmp").rmdir()
    rc2, out2, err2 = _run(repo, "promote", str(task), "--target", "A")
    recs = [r for r in _jl(task / "validation-runs.jsonl") if r.get("case") == "A"]
    expect(rc1 == 1 and rc2 == 0 and all(sum(1 for r in recs if r.get("timestamp") == t) == 1 for t in pend_ts),
           f"kp promote_retry_no_duplicate_runs (rc1={rc1}, rc2={rc2}, err={err2!r}, n={len(recs)})")
    print("promote_retry_no_duplicate_runs ... ok")

    # integrity_drivers_no_snapshot: no task-dir driver -> no snapshot dir to point at
    repo = _init_repo()
    task = _int_task(repo, [("A", "exit 0")])
    _brun(repo, "run", str(task), "A")
    _int_task(repo, [("A", "exit 0 (loosened)")])
    (repo / "flag.txt").write_text("x", encoding="utf-8")
    _brun(repo, "run", str(task), "A")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("INTEGRITY-DRIVERS no snapshot" in out and "driver-snapshots/none" not in out,
           f"kp integrity_drivers_no_snapshot (rc={rc}, out={out!r}, err={err!r})")
    print("integrity_drivers_no_snapshot ... ok")

    # anchor_baseline_keeps_drivers: the anchor baseline line carries the FAIL record's drivers
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 1\n")
    _run(repo, "run", str(task), "A")
    fail = [r for r in _jl(task / "validation-pending.jsonl") if r.get("case") == "A" and r.get("outcome") == "FAIL"]
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    base = [a for a in _jl(task / "testset-integrity.jsonl") if a.get("baseline") == "A"]
    expect(fail and fail[0].get("drivers") and base and base[0].get("drivers") == fail[0]["drivers"],
           f"kp anchor_baseline_keeps_drivers (rc={rc}, out={out!r}, err={err!r}, fail={fail}, base={base})")
    print("anchor_baseline_keeps_drivers ... ok")

    # full_refused_smoke_key_edit: a full case whose smoke prerequisite has an unpromoted driver edit is refused (RT-05)
    repo = _init_repo()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "kp-task"
    skips = ("    deps: [\"m.txt\"]\n    replay: skip\n    replay_reason: \"test fixture, no recorded log\"\n"
             "    selftest: skip\n    selftest_reason: \"test fixture, no selftest mode\"")
    yaml = _CASE_WITH_CMD_TMPL.format(cid="S", cmd="bash .laiath/tasks/kp-task/scenarios/s.sh", evidence=skips)
    yaml += (_CASE_WITH_CMD_TMPL.format(cid="F", cmd="bash .laiath/tasks/kp-task/scenarios/f.sh", evidence=skips)
             .replace("tier: smoke", "tier: full\n    after: [S]"))
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    _testset_with_cases(task, yaml)
    (task / "scenarios").mkdir()
    (task / "scenarios" / "s.sh").write_text(_KP_OK, encoding="utf-8")
    (task / "scenarios" / "f.sh").write_text(_KP_OK, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "setup")
    _run(repo, "run", str(task), "S")
    _kp_edit(task, "s.sh", "# v2\nexit 0\n")
    _run(repo, "build", str(task))
    expect(_kp_status(task)["summary"]["key_edits"] == ["S"], "kp smoke S has key_edits")
    before = (n(task), n(task, "validation-pending.jsonl"))
    # a sweep would first re-run the stale smoke S; call the per-case sweep gate directly with S filtered out
    import argparse as _ap
    import contextlib as _cl
    import io as _io
    cwd = os.getcwd()
    os.chdir(repo)
    ebuf = _io.StringIO()
    try:
        with _cl.redirect_stderr(ebuf), _cl.redirect_stdout(_io.StringIO()):
            rc = vs.cmd_run(_ap.Namespace(task_dir=str(task), case_id="F", sweep=True, force=False, tier=None, stale=False,
                                          remaining=False, target=None, machine=None, timeout=None, at_base=False))
    finally:
        os.chdir(cwd)
    err = ebuf.getvalue()
    expect(rc in (4, 5) and ("tier0-red" in err or "blocked" in err)
           and (n(task), n(task, "validation-pending.jsonl")) == before,
           f"kp full_refused_smoke_key_edit (rc={rc}, err={err!r})")
    print("full_refused_smoke_key_edit ... ok")

    # key_reason_without_tree_refused: a driver reason with no tree in the stamp writes no record
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    stamp = task / ".validation-stamp.json"
    if stamp.is_file():
        st = json.loads(stamp.read_text(encoding="utf-8"))
        st.pop("tree", None)
        stamp.write_text(json.dumps(st), encoding="utf-8")
    before = (n(task), n(task, "validation-pending.jsonl"))
    rc, out, err = _run(repo, "append", str(task), json.dumps({"case": "A", "outcome": "PASS"}))
    expect(rc == 1 and "could not snapshot the working tree" in err
           and (n(task), n(task, "validation-pending.jsonl")) == before,
           f"kp key_reason_without_tree_refused (rc={rc}, err={err!r})")
    print("key_reason_without_tree_refused ... ok")

    print("SUITE key-pending OK")


def _kr_items(out: str) -> list[str]:
    return [l.split()[1] for l in out.splitlines() if l.startswith("INTEGRITY ")]


def _kr_accept(repo: Path, task: Path, key: str) -> None:
    rc, out, err = _brun(repo, "integrity", str(task), "--accept", key, "--reason", "reviewed: same criterion, mechanics only")
    expect(rc == 0 and f"INTEGRITY-ACCEPTED {key}" in out, f"kr accept {key} (rc={rc}, out={out!r}, err={err!r})")


def _kr_edit_ts(task: Path, old: str, new: str) -> None:
    ts = task / "validation-testset.yaml"
    txt = ts.read_text(encoding="utf-8")
    expect(old in txt, f"kr testset edit target {old!r} present")
    ts.write_text(txt.replace(old, new, 1), encoding="utf-8")


def test_key_review() -> None:
    n = lambda task, f="validation-runs.jsonl": len(_jl(task / f)) if (task / f).is_file() else 0
    runs = lambda task: _jl(task / "validation-runs.jsonl")

    # integrity_ignored_driver_gap: a gitignored driver edited after the first run is an integrity finding
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "driver:A" not in out, f"kr nothing before the edit (rc={rc}, out={out!r})")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY driver:A driver-edited" in out, f"kr integrity_ignored_driver_gap (rc={rc}, out={out!r}, err={err!r})")
    print("integrity_ignored_driver_gap ... ok")

    # def_item: run.cmd edit after the first run -> def:A testset-edited (the driver file is unchanged)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kr_edit_ts(task, "a.sh", "a.sh ok")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["def:A"] and "testset-edited" in out and "weakening field-changed:run.cmd;" in out,
           f"kr def_item (rc={rc}, out={out!r}, err={err!r})")
    print("def_item ... ok")

    # no_record_no_item: edits before any record open nothing
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _kr_edit_ts(task, "a.sh", "a.sh ok")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 0 and _kr_items(out) == [], f"kr no_record_no_item (rc={rc}, out={out!r}, err={err!r})")
    print("no_record_no_item ... ok")

    # accept_driver_item: accept clears it, a further edit reopens it
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _kr_accept(repo, task, "driver:A")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 0 and _kr_items(out) == [], f"kr accepted driver item closed (rc={rc}, out={out!r})")
    _kp_edit(task, "a.sh", "# v3\nexit 0\n")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["driver:A"], f"kr a further edit reopens (rc={rc}, out={out!r})")
    print("accept_driver_item ... ok")

    # snapshot_written_once
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    h0 = runs(task)[-1]["drivers"]
    snap0 = task / "driver-snapshots" / h0[:12] / "scenarios" / "a.sh"
    expect(snap0.is_file() and snap0.read_text(encoding="utf-8") == _KP_OK, f"kr snapshot on the first record ({snap0})")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    h1 = _jl(task / "validation-pending.jsonl")[-1]["drivers"]
    expect(h1 != h0 and (task / "driver-snapshots" / h1[:12] / "scenarios" / "a.sh").is_file()
           and snap0.read_text(encoding="utf-8") == _KP_OK, "kr one snapshot per driver hash, the old one untouched")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(f"ref snapshot {task.as_posix()}/driver-snapshots/{h0[:12]}/" in out, f"kr detail names the snapshot (out={out!r})")
    shutil.rmtree(task / "driver-snapshots" / h0[:12])
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("no snapshot" in out, f"kr legacy reference without snapshot (out={out!r})")
    print("snapshot_written_once ... ok")

    # a caller-supplied drivers value that the files do not hash to writes no snapshot (RT-27)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    rc, out, err = _run(repo, "append", str(task), json.dumps({"case": "A", "outcome": "PASS", "drivers": "f" * 64}))
    expect(rc == 0 and not (task / "driver-snapshots" / ("f" * 12)).exists(), f"kr append foreign drivers writes no snapshot (rc={rc}, err={err!r})")

    # remaining_refused_open_driver_item, item_survives_promote, remaining_after_accept,
    # promote_first_checked_before_key_review
    repo, task = _kp_setup([("A", "a.sh", _KP_OK), ("B", "b.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "promote first" in err and "key review first" not in err,
           f"kr promote_first_checked_before_key_review (rc={rc}, err={err!r})")
    print("promote_first_checked_before_key_review ... ok")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0, f"kr promote (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["driver:A"], f"kr item_survives_promote (rc={rc}, out={out!r})")
    print("item_survives_promote ... ok")
    before = (n(task), n(task, "validation-pending.jsonl"))
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "key review first; open integrity items driver:A" in err
           and (n(task), n(task, "validation-pending.jsonl")) == before,
           f"kr remaining_refused_open_driver_item (rc={rc}, err={err!r})")
    print("remaining_refused_open_driver_item ... ok")
    _kr_accept(repo, task, "driver:A")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and runs(task)[-1]["case"] == "B" and n(task) == before[0] + 1,
           f"kr remaining_after_accept (rc={rc}, out={out!r}, err={err!r})")
    print("remaining_after_accept ... ok")

    # reference_survives_other_key_drop (RT-20): the dropped other-key record stays the reference
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    rf = task / "validation-runs.jsonl"
    rf.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "drivers"}) + "\n" for r in _jl(rf)), encoding="utf-8")
    rc, out, err = _run(repo, "promote", str(task))
    expect(rc == 0, f"kr rd promote (rc={rc}, err={err!r})")
    _kp_edit(task, "a.sh", "# v2\nexit 1\n")
    _run(repo, "run", str(task), "A")
    h1 = _jl(task / "validation-pending.jsonl")[-1]["drivers"]
    _kp_edit(task, "a.sh", "# v3\nexit 0\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("reason=driver" in out and "A PASS" in out, f"kr rd pending PASS (out={out!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    hist = _jl(task / "validation-pending-history.jsonl")
    expect(rc == 0 and [h["dropped_reason"] for h in hist] == ["other-key"], f"kr rd promote drops (rc={rc}, out={out!r}, hist={hist})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["driver:A"] and f"drivers {h1[:12]} ->" in out,
           f"kr reference_survives_other_key_drop (rc={rc}, out={out!r})")
    print("reference_survives_other_key_drop ... ok")

    # remaining_case_item_without_promote (RT-22): a post-FAIL pass edit -> def:A + case:A, refusal names def:A only
    repo, task = _kp_setup([("A", "a.sh", "# v1\nexit 1\n")])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("A FAIL" in out, f"kr rc FAIL first (out={out!r})")
    _kr_edit_ts(task, 'pass: "exit 0"', 'pass: "exit 0 or 1"')
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("pending" not in out and n(task) == 2, f"kr rc second run committed (out={out!r})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and sorted(_kr_items(out)) == ["case:A", "def:A"] and "weakening pass-changed" in out,
           f"kr rc items (rc={rc}, out={out!r})")
    before = n(task)
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "key review first; open integrity items def:A" in err and "case:" not in err and n(task) == before,
           f"kr remaining_case_item_without_promote (rc={rc}, err={err!r})")
    _kr_accept(repo, task, "def:A")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect("key review first" not in err and "FAIL-FINAL A" in out, f"kr rc passes the key review after accept (rc={rc}, out={out!r}, err={err!r})")
    print("remaining_case_item_without_promote ... ok")

    # remaining_refusal_with_inconclusive_leftover (RT-23)
    repo, task = _kp_setup([("A", "a.sh", _KP_OK), ("G", "g.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "append", str(task), json.dumps({"case": "G", "outcome": "INCONCLUSIVE"}))
    expect(rc == 0 and "pending" not in out, f"kr il append (rc={rc}, out={out!r})")
    _kp_edit(task, "a.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0, f"kr il promote (rc={rc}, out={out!r}, err={err!r})")
    raw = (task / "validation-runs.jsonl").read_bytes()
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "key review first" in err and (task / "validation-runs.jsonl").read_bytes() == raw
           and not (task / "validation-pending.jsonl").exists(), f"kr il refused, nothing recorded (rc={rc}, err={err!r})")
    gst = _flat_entries(_kp_status(task))["G"]
    expect(gst["last_outcome"] == "INCONCLUSIVE", f"kr il G unchanged ({gst})")
    _kr_accept(repo, task, "driver:A")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and runs(task)[-1]["case"] == "G" and len(runs(task)) == len(raw.splitlines()) + 1,
           f"kr remaining_refusal_with_inconclusive_leftover (rc={rc}, out={out!r}, err={err!r})")
    print("remaining_refusal_with_inconclusive_leftover ... ok")

    # def_criterion_edit_pass_only (RT-33): a PASS-only case; loosening edits open def:A, a title edit does not
    for label, old, new, cls in (
        ("tier", "    tier: smoke\n", "    tier: full\n", "tier-demoted"),
        ("pass", 'pass: "exit 0"', 'pass: "exit 0 or 3"', "pass-changed"),
        ("title", "title: t\n", "title: renamed\n", None),
    ):
        repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
        _run(repo, "run", str(task), "A")
        _kr_edit_ts(task, old, new)
        rc, out, err = _brun(repo, "integrity", str(task))
        if cls is None:
            expect(rc == 0 and _kr_items(out) == [], f"kr {label} edit opens nothing (rc={rc}, out={out!r})")
        else:
            expect(rc == 3 and _kr_items(out) == ["def:A"] and f"weakening {cls}" in out, f"kr {label} edit (rc={rc}, out={out!r})")
    repo, task = _kp_setup([("A", "a.sh", _KP_OK)])
    _kr_edit_ts(task, "    tier: smoke\n", '    tier: smoke\n    passes: 2\n    passes_reason: "sampling"\n')
    _kr_edit_ts(task, "coverage: []", "pass_policy: explicit\ncoverage: []")
    _run(repo, "run", str(task), "A")
    _kr_edit_ts(task, "    passes: 2\n", "    passes: 1\n")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["def:A"] and "passes-lowered" in out, f"kr passes edit (rc={rc}, out={out!r}, err={err!r})")
    _kr_accept(repo, task, "def:A")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 0, f"kr accepted def closed (rc={rc}, out={out!r})")
    _kr_edit_ts(task, 'pass: "exit 0"', 'pass: "exit 0 or 3"')
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(rc == 3 and _kr_items(out) == ["def:A"] and "pass-changed" in out, f"kr a later loosening reopens (rc={rc}, out={out!r})")
    print("def_criterion_edit_pass_only ... ok")

    # shared_driver_items (RT-25): two cases on one driver -> two items, both needed to clear the refusal
    repo, task = _kp_setup([("A", "s.sh", _KP_OK), ("C", "s.sh", _KP_OK)])
    _run(repo, "run", str(task), "A")
    _run(repo, "run", str(task), "C")
    _kp_edit(task, "s.sh", "# v2\nexit 0\n")
    _run(repo, "run", str(task), "A")
    _run(repo, "run", str(task), "C")
    rc, out, err = _run(repo, "promote", str(task))
    expect(rc == 0, f"kr sd promote (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect(sorted(_kr_items(out)) == ["driver:A", "driver:C"], f"kr sd two items (out={out!r})")
    _kr_accept(repo, task, "driver:A")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "open integrity items driver:C" in err and "driver:A" not in err, f"kr sd one left (rc={rc}, err={err!r})")
    _kr_accept(repo, task, "driver:C")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect("key review first" not in err, f"kr shared_driver_items cleared (rc={rc}, err={err!r})")
    print("shared_driver_items ... ok")
    print("SUITE key-review OK")


def _ss_count(task: Path) -> int:
    n = 0
    for name in ("validation-pending.jsonl", "validation-runs.jsonl"):
        f = task / name
        if f.is_file():
            n += len(_jl(f))
    return n


def _ss_impact(repo: Path, task: Path, *extra: str) -> tuple[dict, str]:
    rc, out, err = _run(repo, "impact", str(task), *extra)
    expect(rc == 0 and "IMPACT " in out, f"stale_skip impact (rc={rc}, out={out!r}, err={err!r})")
    return json.loads(out.split("IMPACT ", 1)[1].splitlines()[0]), out


def _pin_setup(cases: list[tuple[str, str, str]], testset_deps: str = "laiath/**") -> tuple:
    """Repo with laiath/crates/a/{tests/t.rs,benches/b.rs,src/lib.rs}; cases = (id, cmd, own-deps flow list or "")."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "pin-task"
    yaml = ""
    for cid, cmd, deps in cases:
        ev = f"    deps: {deps}" if deps else ""
        yaml += _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=ev)
    _testset_with_cases(task, yaml)
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8").replace('"nope-this-path-does-not-exist/**"', f'"{testset_deps}"'),
                  encoding="utf-8")
    for name, text in (("tests/t.rs", "fn t() {}\n"), ("benches/b.rs", "fn b() {}\n"), ("src/lib.rs", "fn l() {}\n")):
        (repo / "laiath/crates/a" / name).parent.mkdir(parents=True, exist_ok=True)
        _fp_write(repo, "laiath/crates/a/" + name, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    for cid, _c, _d in cases:
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc == 0, f"pin setup run {cid} (rc={rc}, out={out!r}, err={err!r})")
    return repo, task


def _pin_states(repo: Path, task: Path) -> dict:
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"pin build (rc={rc}, err={err!r})")
    return _flat_entries(json.loads((task / "validation-status.json").read_text(encoding="utf-8")))


def test_test_pins() -> None:
    vs = _vs_module()

    # test-only-fresh / outside-deps-fresh: tests/ edit outside own deps, cmd without cargo
    repo, task = _pin_setup([("S", "echo ok; exit 0", "")])
    _fp_write(repo, "laiath/crates/a/tests/t.rs", "fn t() { 1; }\n")
    _fp_commit(repo)
    ent = _pin_states(repo, task)["S"]
    expect(ent["state"] == "fresh" and "test-only:laiath/crates/a/tests/t.rs" in (ent.get("ignored_paths") or []),
           f"test-pins outside-deps-fresh ({ent})")
    _fp_write(repo, "laiath/crates/a/src/lib.rs", "fn l() { 1; }\n")
    _fp_commit(repo)
    ent = _pin_states(repo, task)["S"]
    expect(ent["state"] == "stale" and "code" in ent["stale_reasons"], f"test-pins src edit still stales ({ent})")
    print("ROW test-pins:outside-deps-fresh OK")

    # own-dep-stales: the edited test file is in the case's own deps (glob-aware)
    for deps in ('["laiath/crates/a/tests/t.rs"]', '["laiath/crates/a/**"]', '["laiath/crates/*/tests/*.rs"]'):
        repo, task = _pin_setup([("S", "echo ok; exit 0", deps)])
        _fp_write(repo, "laiath/crates/a/tests/t.rs", "fn t() { 1; }\n")
        _fp_commit(repo)
        ent = _pin_states(repo, task)["S"]
        expect(ent["state"] == "stale" and "code" in ent["stale_reasons"], f"test-pins own-dep-stales {deps} ({ent})")
    print("ROW test-pins:own-dep-stales OK")

    # cargo-test-keeps: status and impact (_valid_pending)
    repo, task = _pin_setup([
        ("S", "echo ok; exit 0", ""), ("T", "echo cargo test -p a --test t; exit 0", ""),
        ("U", "echo u; exit 0", '["u.txt"]'),
    ])
    _fp_write(repo, "laiath/crates/a/tests/t.rs", "fn t() { 1; }\n")
    _fp_commit(repo)
    st = _pin_states(repo, task)
    expect(st["T"]["state"] == "stale" and st["S"]["state"] == "fresh", f"test-pins cargo-test-keeps status ({st['T']}, {st['S']})")
    repo, task = _pin_setup([
        ("S", "echo ok; exit 0", ""), ("T", "echo cargo test -p a --test t; exit 0", ""),
        ("U", "echo u; exit 0", '["u.txt"]'),
    ])
    _fp_write(repo, "laiath/crates/a/tests/t.rs", "fn t() { 1; }\n")
    _fp_write(repo, "u.txt", "u\n")
    aff = _gpu_fp_impact(repo, task, {}, "U")
    expect("T" in aff and "S" not in aff, f"test-pins cargo-test-keeps impact ({aff})")
    print("ROW test-pins:cargo-test-keeps OK")

    # cargo-model-keeps / unparsed-cargo-keeps: table over _tree_diff with a real two-commit repo
    repo = _init_repo()
    for name in ("tests/t.rs", "benches/b.rs"):
        (repo / "laiath/crates/a" / name).parent.mkdir(parents=True, exist_ok=True)
        _fp_write(repo, "laiath/crates/a/" + name, "fn x() {}\n")
    tdir = Path(_mkdtemp(prefix="pin-task-"))
    (tdir / "scenarios").mkdir()
    (tdir / "scenarios" / "drv.sh").write_text("set -e\ncargo t -p x\n", encoding="utf-8")
    _fp_commit(repo, "c1")
    for name in ("tests/t.rs", "benches/b.rs"):
        _fp_write(repo, "laiath/crates/a/" + name, "fn x() { 1; }\n")
    _fp_commit(repo, "c2")

    def kept(cmd, path, deps=None, task_dir=None):
        case = {"run": {"cmd": cmd}}
        if deps:
            case["deps"] = deps
        r = vs._tree_diff(repo, "HEAD~1", "HEAD", [path], case=case, task_dir=task_dir)
        return r[0] == 1 and not r[4]

    T, B = "laiath/crates/a/tests/t.rs", "laiath/crates/a/benches/b.rs"
    rows = [
        kept("cargo bench -p x", B), kept("cargo bench -p x --lib", B), kept("cargo build --all-targets", T),
        kept("cargo clippy --tests", T), kept("bash drv.sh", T, task_dir=tdir), kept("python x.py", T, deps=["laiath/crates/a/**"]),
        kept("cargo test --workspace", T), kept("cargo t", T), kept("cargo test -p other", T),
        kept("cargo nextest run", B), kept("cargo +nightly test", T),
    ]
    expect(all(rows), f"test-pins cargo-model-keeps ({rows})")
    expect(not kept("bash drv.sh", T), "test-pins driver unread without task_dir is cmd-only")
    qual = ("echo ~/.cargo/bin/cargo test -p a --test t", "echo $HOME/.cargo/bin/cargo test -p a",
            "echo C:/Users/u/.cargo/bin/cargo.exe test -p a")
    expect(all(kept(c, T) for c in qual) and not kept("echo ~/.cargo/x test -p a", T)
           and not kept("echo xcargo test", T) and not kept("echo cargo-foo test", T),
           "test-pins cargo-model-keeps path-qualified")
    repo, task = _pin_setup([(f"Q{i}", c + "; exit 0", "") for i, c in enumerate(qual)])
    _fp_write(repo, "laiath/crates/a/tests/t.rs", "fn t() { 1; }\n")
    _fp_commit(repo)
    st = _pin_states(repo, task)
    expect(all(st[f"Q{i}"]["state"] == "stale" for i in range(len(qual))), f"test-pins path-qualified cargo stale ({st})")
    print("ROW test-pins:cargo-model-keeps OK")
    rows = [kept("cargo $SUB", T), kept("cargo test $ARGS", T), kept("cargo fmt", T), kept("cargo", T)]
    free = [not kept("cargo build --release -p x", T), not kept("cargo test -p x --lib", T),
            not kept("cargo test -p x --lib", B), not kept("cargo check -p x", B), not kept("cargo bench --lib", T)]
    expect(all(rows) and all(free), f"test-pins unparsed-cargo-keeps ({rows}, {free})")
    print("ROW test-pins:unparsed-cargo-keeps OK")

    # an engine file naming the test path keeps it
    _fp_write(repo, "laiath/crates/a/src.rs", "// see t.rs\n")
    _fp_commit(repo, "c3")
    vs._engine_mentions_cached.cache_clear()
    r = vs._tree_diff(repo, "HEAD~2", "HEAD", ["laiath/crates/a/tests"], case={"run": {"cmd": "echo"}})
    expect(r[0] == 1 and not r[4], f"test-pins engine-mentioned keeps ({r})")
    print("SUITE test-pins OK")


def test_stale_skip() -> None:
    # Repo 1: two recorded runs on an uncommitted edit count once for impact, --stale, full --stale, the smoke sweep
    repo, task = _pc_setup()
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"stale_skip committed run (rc={rc}, err={err!r})")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    imp, _out = _ss_impact(repo, task)
    expect(imp["to_run"] == ["A"] and imp["fresh"] == {}, f"stale_skip k0 ({imp})")
    for _ in range(2):
        rc, out, err = _run(repo, "run", str(task), "A")
        expect(rc == 0, f"stale_skip pending run (rc={rc}, out={out!r}, err={err!r})")
    base = _ss_count(task)
    imp, out = _ss_impact(repo, task)
    expect(imp["to_run"] == [] and imp["fresh"] == {"A": 2} and "SKIP-FRESH A passes=2" in out, f"stale_skip k1 ({imp}, {out!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale")
    expect(rc == 0 and "SKIP-FRESH A passes=2" in out and _ss_count(task) == base, f"stale_skip k2 (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full", "--stale")
    expect(rc == 0 and "SKIP-FRESH A passes=2" in out and "no cases selected" in out and _ss_count(task) == base, f"stale_skip k3 (rc={rc}, out={out!r}, err={err!r})")
    _git(repo, "commit", "-qam", "m v2")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    expect(rc == 0 and "SKIP-FRESH A passes=2" in out and _ss_count(task) == base, f"stale_skip k4 (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip two_runs_per_fix ok")

    # Repo 2: a later edit re-lists the case; promote refuses until it is re-run
    repo, task = _pc_setup()
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"stale_skip k5 committed run (rc={rc}, err={err!r})")
    _pc_dirty_run(repo, task, "v2\n")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"stale_skip k5 second run (rc={rc}, err={err!r})")
    (repo / "m.txt").write_text("v3\n", encoding="utf-8")
    imp, out = _ss_impact(repo, task)
    expect(imp["to_run"] == ["A"] and imp["fresh"] == {} and "SKIP-FRESH" not in out, f"stale_skip k5 impact ({imp}, {out!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 3, f"stale_skip k5 promote refused (rc={rc}, out={out!r})")
    before = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "--stale")
    expect(rc == 0 and _ss_count(task) == before + 1, f"stale_skip k5 --stale (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "A")
    expect(rc == 0, f"stale_skip k5 promote (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip no_false_fresh ok")

    # Repo 3: a pending FAIL is never fresh
    repo, task = _pc_setup(cmd="test -f flag.txt")
    (repo / "flag.txt").write_text("x\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"stale_skip k6 committed run (rc={rc}, out={out!r}, err={err!r})")
    (repo / "flag.txt").unlink()
    _pc_dirty_run(repo, task, "v2\n")
    imp, _out = _ss_impact(repo, task)
    expect(imp["fresh"] == {} and imp["regressions"] == ["A"], f"stale_skip k6 regression ({imp})")
    imp, _out = _ss_impact(repo, task, "--target", "A")
    expect(imp["fresh"] == {} and imp["to_run"] == [] and imp["failing_targets"] == ["A"] and imp["fail_final"] == ["A"], f"stale_skip k6 target ({imp})")
    print("stale_skip fail_not_fresh ok")

    # Repo 4: --stale lists only full F (smoke S stale in the committed view, not "affected");
    # S runs first, then F; a failing S still keeps F from running.
    for s_cmd, ok in (("echo ok", True), ("test -f flag.txt", False)):
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "ss-task"
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd=s_cmd, evidence='    deps: ["s.txt"]')
                            + _CASE_WITH_CMD_TMPL.format(cid="F", cmd="echo ok", evidence='    deps: ["f.txt"]')
                            .replace("tier: smoke", "tier: full"))
        for n in ("s.txt", "f.txt", "flag.txt"):
            (repo / n).write_text("v1\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "v1")
        for cid in ("S", "F"):
            rc, out, err = _run(repo, "run", str(task), cid)
            expect(rc == 0, f"stale_skip k7 base run {cid} (rc={rc}, out={out!r}, err={err!r})")
        (repo / "s.txt").write_text("v2\n", encoding="utf-8")
        _git(repo, "rm", "-q", "flag.txt")
        _git(repo, "commit", "-qam", "s v2")
        (repo / "f.txt").write_text("v2\n", encoding="utf-8")
        imp, _out = _ss_impact(repo, task)
        expect(imp["to_run"] == ["F"], f"stale_skip k7 impact ({imp})")
        if ok:
            (repo / "flag.txt").write_text("v1\n", encoding="utf-8")
        rc, out, err = _run(repo, "run", str(task), "--stale")
        if ok:
            expect(rc == 0 and "S tier0 local PASS" in out and "F tier1 local PASS" in out
                   and out.index("S tier0") < out.index("F tier1"), f"stale_skip k7 smoke-first (rc={rc}, out={out!r}, err={err!r})")
        else:
            expect(rc == 7 and "S tier0 local FAIL" in out and "F tier1 local SKIPPED" in out
                   and _det_count(task, "F") == 1, f"stale_skip k7 smoke-fail (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip smoke_before_full ok")

    # Repo 5 (k8): A stale in the committed view (not affected) is selected only with --target
    repo, task = _pc_setup()
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"stale_skip k8 committed run (rc={rc}, err={err!r})")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "m v2")
    imp, _out = _ss_impact(repo, task, "--target", "A")
    expect(imp["to_run"] == ["A"] and imp["affected"] == [], f"stale_skip k8 impact ({imp})")
    before = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "--stale")
    expect(rc == 0 and "no cases selected" in out and _ss_count(task) == before, f"stale_skip k8 no-target (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "A", "--target", "A")
    expect(rc == 1 and "--target needs --stale" in err, f"stale_skip k8 usage (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "A,Z")
    expect(rc == 1 and "unknown --target case id(s): Z" in err and _ss_count(task) == before,
           f"stale_skip k8 unknown target (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "A")
    expect(rc == 0 and "A tier0 local PASS" in out and _ss_count(task) == before + 1, f"stale_skip k8 target (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip target_passthrough ok")

    # Repo 5c (k10): a review-fix target with no record yet (tier0 S and tier1 F never ran) is
    # UNSTARTED: no fix-verify run, --stale pulls nothing in, promote does not need it.
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok", evidence='    deps: ["m.txt"]')
                        + _CASE_WITH_CMD_TMPL.format(cid="F", cmd="echo ok", evidence='    deps: ["m.txt"]')
                        .replace("tier: smoke", "tier: tier1"))
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v1")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    imp, out = _ss_impact(repo, task, "--target", "F")
    expect(imp["unstarted"] == ["F"] and imp["to_run"] == [] and imp["failing_targets"] == []
           and "UNSTARTED F" in out and "run: " not in out, f"stale_skip k10 impact ({imp}, {out!r})")
    before = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "F")
    expect(rc == 0 and "no cases selected" in out and _ss_count(task) == before,
           f"stale_skip k10 --stale (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "F")
    expect(rc == 0 and "PROMOTED" in out and "UNSTARTED F not verified" in out, f"stale_skip k10 promote (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip unstarted_target ok")

    # Repo 5d (k11): an UNSTARTED target pulls in no `after:` prerequisite (S last PASSed but is
    # stale in the committed view), and a FAILed target beside it still blocks promote.
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok", evidence='    deps: ["o.txt"]')
                        + _CASE_WITH_CMD_TMPL.format(cid="T", cmd="exit 1", evidence='    deps: ["m.txt"]')
                        + _CASE_WITH_CMD_TMPL.format(cid="F", cmd="echo ok",
                                                     evidence='    deps: ["m.txt"]\n    after: [S]')
                        .replace("tier: smoke", "tier: tier1"))
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    (repo / "o.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v1")
    for cid in ("S", "T"):
        _run(repo, "run", str(task), cid)
    (repo / "o.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "v2")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    imp, out = _ss_impact(repo, task, "--target", "F")
    expect(imp["unstarted"] == ["F"] and imp["to_run"] == [] and imp["affected"] == [],
           f"stale_skip k11 no prereq pull-in ({imp})")
    imp, out = _ss_impact(repo, task, "--target", "F,T")
    expect(imp["unstarted"] == ["F"] and imp["failing_targets"] == ["T"],
           f"stale_skip k11 mixed targets ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "F,T")
    expect(rc != 0 and "failing_targets: T" in out, f"stale_skip k11 promote refused (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip unstarted_prereq_mixed ok")

    # Amendment 2: step 2 `--stale` = only not-fresh cases that last PASSed; promote does not need
    # affected cases that were FAIL; step 3 `--remaining` (committed code only): FAIL then not_run.
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ph-task"
    tm = _CASE_WITH_CMD_TMPL
    _testset_with_cases(task, tm.format(cid="Z", cmd="echo ok", evidence='    deps: ["m.txt"]')
                        + tm.format(cid="M", cmd="test -f flag.txt", evidence='    deps: ["m.txt"]')
                        + tm.format(cid="A", cmd="echo ok", evidence='    deps: ["m.txt"]'))
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    _run(repo, "run", str(task), "Z"); _run(repo, "run", str(task), "M")  # Z PASS, M FAIL, A never run
    _run(repo, "build", str(task))
    (repo / "m.txt").write_text("v2", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--stale")
    rows = [l.split()[0] for l in out.splitlines() if l.split()[1:2] == ["tier0"]]
    expect(rc == 0 and rows == ["Z"], f"stale_skip a2: --stale runs only the last-PASS case (rows={rows}, rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 6 and "commit the promoted fix first" in err, f"stale_skip a2: --remaining refused on uncommitted edits (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "Z")
    expect(rc == 0, f"stale_skip a2: promote ignores the previously-FAIL affected case (rc={rc}, out={out!r}, err={err!r})")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "fix")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    rows = [l.split()[:4] for l in out.splitlines() if l.split()[1:2] == ["tier0"]]
    expect(rows == [["M", "tier0", "local", "FAIL"], ["A", "tier0", "local", "SKIPPED"]],
           f"stale_skip a2: --remaining runs FAIL first and stops at it (rows={rows}, rc={rc}, out={out!r}, err={err!r})")
    _run(repo, "run", str(task), "M")  # second same-code FAIL: confirmed (exit 6 from now on)
    rc, out, err = _run(repo, "run", str(task), "M")
    expect(rc == 6, f"stale_skip a2: same-commit FAIL stays refused (rc={rc}, err={err!r})")
    (repo / "other.txt").write_text("x", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "unrelated commit")
    rc, out, err = _run(repo, "run", str(task), "M")
    expect(rc == 6, f"stale_skip a2: commit touching unrelated file keeps fail_final (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect("FAIL-FINAL M" in out and "M FAIL exit" not in out and "M PASS exit" not in out, f"stale_skip a2: --remaining skips fail_final (out={out!r}, err={err!r})")
    # deps that live only in a sibling repo (absolute paths outside this repo): git rejects them
    # as pathspecs (rc 128); that must not read as "uncommitted edits" nor as a diff-error stale.
    repo = _init_repo()
    sib = Path(_mkdtemp(prefix="vstatus-sib-"))
    (sib / "s.py").write_text("x = 1\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "ext-deps-task"
    _testset_with_cases(task, tm.format(cid="X", cmd="echo ok", evidence=f'    deps: ["{sib.as_posix()}/s.py"]'))
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and "X tier0 local PASS" in out and "commit the promoted fix first" not in err,
           f"stale_skip ext-deps: --remaining runs a sibling-repo-deps case (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "impact", str(task), "--target", "X")
    imp = json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])
    expect(rc == 0 and imp["to_run"] == [], f"stale_skip ext-deps: the recorded run is fresh ({imp}, err={err!r})")
    (repo / "other.txt").write_text("x", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 0 and "commit the promoted fix first" not in err,
           f"stale_skip ext-deps: an in-repo edit outside the case deps does not refuse (rc={rc}, err={err!r})")
    # --remaining does not stop at an INCONCLUSIVE case
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "inc-task"
    _testset_with_cases(task, tm.format(cid="S", cmd="echo ok", evidence='    deps: ["m.txt"]')
                        + (tm.format(cid="I", cmd="echo ok",
                                     evidence='    deps: ["m.txt"]\n    evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]')
                           + tm.format(cid="B", cmd="echo ok", evidence='    deps: ["m.txt"]')).replace("tier: smoke", "tier: full"))
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    rows = [l.split()[:4] for l in out.splitlines() if l.split()[1:2] in (["tier0"], ["tier1"])]
    expect(rows == [["S", "tier0", "local", "PASS"], ["I", "tier1", "local", "INCONCLUSIVE"], ["B", "tier1", "local", "PASS"]],
           f"stale_skip a2: --remaining continues past full INCONCLUSIVE (rows={rows}, rc={rc}, out={out!r}, err={err!r})")
    runs = task / "validation-runs.jsonl"
    expect('"B"' in (runs.read_text(encoding="utf-8") if runs.exists() else ""), "stale_skip a2: B after INCONCLUSIVE is recorded")
    # a commit touching a prerequisite's deps resets the dependent's fail_final
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ph-task"
    _testset_with_cases(task, tm.format(cid="P", cmd="echo ok", evidence='    deps: ["p.txt"]')
                        + tm.format(cid="M", cmd="test -f flag.txt", evidence='    deps: ["m.txt"]').replace("run:", "after: [P]\n    run:", 1))
    (repo / "m.txt").write_text("v1", encoding="utf-8"); (repo / "p.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")  # tracked edit outside tasks = fix context
    _run(repo, "run", str(task), "P"); _run(repo, "run", str(task), "M"); _run(repo, "run", str(task), "M")
    rc, out, err = _run(repo, "run", str(task), "M")
    expect(rc == 6, f"stale_skip a2: prereq case setup FAIL-FINAL (rc={rc}, err={err!r})")
    (repo / "p.txt").write_text("v2", encoding="utf-8")
    _run(repo, "run", str(task), "P"); _run(repo, "promote", str(task), "--target", "P")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "prereq deps")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    rows = [l.split()[:4] for l in out.splitlines() if l.split()[:2] == ["M", "tier0"]]
    expect(rows == [["M", "tier0", "local", "FAIL"]] and "FAIL-FINAL M" not in out,
           f"stale_skip a2: prerequisite deps change re-runs fail_final (rows={rows}, rc={rc}, out={out!r}, err={err!r})")
    # a prerequisite that was not fresh (here never run) at the FAIL and is unchanged since does not
    # reset the counter: the third same-code hand run is refused
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ph-task"
    _testset_with_cases(task, tm.format(cid="P", cmd="echo ok", evidence='    deps: ["p.txt"]')
                        + tm.format(cid="M", cmd="test -f flag.txt", evidence='    deps: ["m.txt"]').replace("run:", "after: [P]\n    run:", 1))
    (repo / "m.txt").write_text("v1", encoding="utf-8"); (repo / "p.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")  # tracked edit outside tasks = fix context
    _run(repo, "run", str(task), "M"); _run(repo, "run", str(task), "M")
    rc, out, err = _run(repo, "run", str(task), "M")
    expect(rc == 6, f"stale_skip a2: unchanged not-run prerequisite keeps fail_confirmed (rc={rc}, out={out!r}, err={err!r})")
    # a stale case that last PASSed in the committed view and FAILs in a --stale sweep stays selected
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ph-task"
    _testset_with_cases(task, tm.format(cid="R", cmd="test -f ok.txt", evidence='    deps: ["m.txt"]'))
    (repo / "m.txt").write_text("v1", encoding="utf-8"); (repo / "ok.txt").write_text("x", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    _run(repo, "run", str(task), "R")
    _run(repo, "build", str(task))
    (repo / "m.txt").write_text("v2", encoding="utf-8"); (repo / "ok.txt").unlink()
    rc, out, err = _run(repo, "run", str(task), "--stale")
    expect(rc == 7 and "R tier0 local FAIL" in out, f"stale_skip a2: regressed case FAILs in --stale (rc={rc}, out={out!r}, err={err!r})")
    (repo / "m.txt").write_text("v3", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--stale")
    expect("R tier0 local" in out, f"stale_skip a2: regressed case stays selected by the next --stale (rc={rc}, out={out!r}, err={err!r})")
    print("stale_skip a2 ok")
    # --remaining runs smoke before full: a full FAIL is not refused smoke-red by a never-run smoke case
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ph-task"
    _testset_with_cases(task, tm.format(cid="F", cmd="test -f fok.txt", evidence='    deps: ["m.txt"]').replace("tier: smoke", "tier: full")
                        + tm.format(cid="S", cmd="echo ok", evidence='    deps: ["s.txt"]'))
    (repo / "m.txt").write_text("v1", encoding="utf-8"); (repo / "s.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4, f"stale_skip a2: clean single full run refused past smoke-red (rc={rc}, err={err!r})")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")  # tracked edit outside tasks = fix context
    _run(repo, "run", str(task), "F")  # FAIL (single run past smoke-red, fix context)
    _git(repo, "checkout", "--", "README.md")
    (repo / "fok.txt").write_text("x", encoding="utf-8"); (repo / "m.txt").write_text("v2", encoding="utf-8"); _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "c2")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    rows = [l.split()[:4] for l in out.splitlines() if l.split()[1:2] in (["tier0"], ["tier1"])]
    expect(rows == [["S", "tier0", "local", "PASS"], ["F", "tier1", "local", "PASS"]],
           f"stale_skip a2: --remaining smoke before full (rows={rows}, rc={rc}, out={out!r}, err={err!r})")
    # WP14: a target's non-fresh-PASS after: prerequisite is an affected case
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "pr-task"
    tm = _CASE_WITH_CMD_TMPL
    _testset_with_cases(task, tm.format(cid="P", cmd="echo ok", evidence='    deps: ["p.txt"]')
                        + tm.format(cid="T", cmd="test -f t.txt", evidence='    deps: ["t.txt"]\n    after: [P]'))
    (repo / "p.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    _run(repo, "run", str(task), "P"); _run(repo, "run", str(task), "T")
    (repo / "p.txt").write_text("v2\n", encoding="utf-8"); _git(repo, "commit", "-qam", "p v2")
    (repo / "t.txt").write_text("x\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T")
    expect(rc == 0, f"stale_skip wp14 run T (rc={rc}, err={err!r})")
    imp, _out = _ss_impact(repo, task, "--target", "T")
    expect(imp["to_run"] == ["P"], f"stale_skip wp14 impact lists P ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "T")
    expect(rc != 0, f"stale_skip wp14 promote refused while P stale (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "T")
    expect(rc == 0 and "SKIP-FRESH T" in out and "P PASS" in out, f"stale_skip wp14 --stale runs P (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "T")
    expect(rc == 0, f"stale_skip wp14 promote after P re-run (rc={rc}, out={out!r}, err={err!r})")
    # transitive prerequisites run before the cases after them (T after B after A; A and B stale PASS)
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "pr-task"
    _testset_with_cases(task, tm.format(cid="A", cmd="echo ok", evidence='    deps: ["a.txt"]')
                        + tm.format(cid="B", cmd="echo ok", evidence='    deps: ["b.txt"]\n    after: [A]')
                        + tm.format(cid="T", cmd="test -f t.txt", evidence='    deps: ["t.txt"]\n    after: [B]'))
    (repo / "a.txt").write_text("1", encoding="utf-8"); (repo / "b.txt").write_text("1", encoding="utf-8")
    (repo / "t.txt").write_text("x", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    for c in "ABT":
        _run(repo, "run", str(task), c)
    (repo / "a.txt").write_text("2", encoding="utf-8"); (repo / "b.txt").write_text("2", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v2")  # A, B stale PASS
    (repo / "t.txt").write_text("y", encoding="utf-8")
    imp, _out = _ss_impact(repo, task, "--target", "T")
    expect(imp["to_run"] == ["T", "A", "B"], f"stale_skip wp14 transitive post-order ({imp})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "T")
    expect(rc == 0 and out.index("A PASS") < out.index("B PASS") < out.index("T PASS"),
           f"stale_skip wp14 transitive --stale order (rc={rc}, out={out!r}, err={err!r})")
    # a committed-stale PASS prerequisite that FAILs in the regression sweep blocks promote
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "pr-task"
    _testset_with_cases(task, tm.format(cid="P", cmd="test ! -f pbad.txt", evidence='    deps: ["d.txt", "pbad.txt"]')
                        + tm.format(cid="T", cmd="test -f t.txt", evidence='    deps: ["d.txt"]\n    after: [P]'))
    (repo / "d.txt").write_text("1", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "v1")
    _run(repo, "run", str(task), "P"); _run(repo, "run", str(task), "T")  # P PASS, T FAIL
    (repo / "d.txt").write_text("2", encoding="utf-8"); _git(repo, "commit", "-qam", "v2")  # P stale PASS
    (repo / "d.txt").write_text("3", encoding="utf-8"); (repo / "t.txt").write_text("x", encoding="utf-8")
    (repo / "pbad.txt").write_text("x", encoding="utf-8")
    _run(repo, "run", str(task), "T")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "T")
    expect(rc == 7 and "P FAIL" in out, f"stale_skip wp14 prereq FAIL in sweep (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "T")
    expect(rc == 3 and "regressions: P" in out, f"stale_skip wp14 promote refuses a FAILed prerequisite (rc={rc}, out={out!r}, err={err!r})")
    print("SUITE stale-skip OK")


def test_single_fix_context() -> None:
    """A single named `run <task> <id>` passes `after:` only in fix context (plan K2); smoke-red never (R1)."""
    P = "single-fix-context: "
    tm = _CASE_WITH_CMD_TMPL

    def setup(cases: str, name: str = "sfc-task") -> tuple:
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / name
        _testset_with_cases(task, cases)
        return repo, task

    def runs(task: Path) -> list:
        f = task / "validation-runs.jsonl"
        return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []

    full = lambda cid, ev="": tm.format(cid=cid, cmd="echo ok", evidence=ev).replace("tier: smoke", "tier: full")
    smoke_red = tm.format(cid="S", cmd="exit 1", evidence="") + full("F", '    deps: ["m.txt"]')

    # clean tree: full case refused past smoke-red, no record
    repo, task = setup(smoke_red)
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "m.txt"); _git(repo, "commit", "-q", "-m", "m")
    _run(repo, "run", str(task), "S")  # S FAIL -> smoke-red
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4 and "tier0-red:" in err and "no override" in err and not any(r["case"] == "F" for r in runs(task)),
           P + f"clean full refused exit 4 (rc={rc}, err={err!r})")

    # untracked file does not open fix context
    (repo / "new.txt").write_text("x", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4, P + f"untracked file does not open fix context (rc={rc}, err={err!r})")

    # tracked task-dir edit and rename into the task dir do not open fix context
    (repo / "notes.txt").write_text("n", encoding="utf-8")
    _git(repo, "add", "notes.txt"); _git(repo, "commit", "-q", "-m", "notes")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "task dir")
    (task / "plan.md").write_text("changed\n", encoding="utf-8")
    _git(repo, "mv", "notes.txt", str((task / "notes.txt").relative_to(repo)))
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4, P + f"tracked task-dir edit does not open fix context (rc={rc}, err={err!r})")

    # tracked edit outside tasks (file not in F's deps) opens fix context
    _git(repo, "reset", "-q", "--hard")
    (repo / "README.md").write_text("hello\nfix\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4 and "tier0-red:" in err and not any(r["case"] == "F" for r in runs(task)),
           P + f"tracked edit outside tasks (fix context) still refused past smoke-red (rc={rc}, err={err!r})")

    # clean: after-blocked refused 5
    repo, task = setup(tm.format(cid="A", cmd="echo ok", evidence="") + tm.format(cid="B", cmd="echo ok", evidence='    after: [A]'), "sfc-after")
    rc, out, err = _run(repo, "run", str(task), "B")
    expect(rc == 5 and "blocked: B after A:not_run" in err and not runs(task),
           P + f"clean after-blocked refused exit 5 (rc={rc}, err={err!r})")

    # deps edit (unpromoted driver/code reason) runs past after:
    repo, task = setup(tm.format(cid="A", cmd="echo ok", evidence="") + tm.format(cid="B", cmd="echo ok", evidence='    deps: ["b.txt"]\n    after: [A]'), "sfc-deps")
    (repo / "b.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "b.txt"); _git(repo, "commit", "-q", "-m", "b")
    (repo / "b.txt").write_text("v2", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "B")
    expect(rc == 0 and "note: B ran ahead of" in err, P + f"deps edit runs past after: (rc={rc}, err={err!r})")

    # --force bypasses a confirmed FAIL (and any gate) and is recorded forced
    repo, task = setup(tm.format(cid="X", cmd="exit 1", evidence=""), "sfc-force")
    _run(repo, "run", str(task), "X"); _run(repo, "run", str(task), "X")
    rc, out, err = _run(repo, "run", str(task), "X")
    expect(rc == 6, P + f"setup: third same-code run refused (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "X", "--force")
    expect(any(r["case"] == "X" and r.get("forced") for r in runs(task)), P + f"fail-confirmed --force recorded forced (rc={rc}, err={err!r})")

    # clean tree, --force single full run past smoke-red is refused, nothing recorded
    repo, task = setup(smoke_red, "sfc-force2")
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "m.txt"); _git(repo, "commit", "-q", "-m", "m")
    _run(repo, "run", str(task), "S")  # S FAIL -> smoke-red
    rc, out, err = _run(repo, "run", str(task), "F", "--force")
    expect(rc == 4 and "tier0-red:" in err and not any(r["case"] == "F" for r in runs(task)),
           P + f"--force does not pass smoke-red (rc={rc}, err={err!r}, runs={runs(task)})")

    # headless: --force is refused (user-only), nothing recorded
    n = len(runs(task))
    rc, out, err = _run(repo, "run", str(task), "F", "--force", env_extra={"LAIATH_HEADLESS_GOAL": "1"})
    expect(rc == 6 and "user-only" in err and len(runs(task)) == n,
           P + f"headless --force refused exit 6 (rc={rc}, err={err!r})")

    # light full case, uncommitted fix in its deps (fix context) + --force: refused, nothing recorded
    repo, task = setup(smoke_red, "sfc-light")
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "m.txt"); _git(repo, "commit", "-q", "-m", "m")
    _run(repo, "run", str(task), "S")  # S FAIL -> smoke-red
    (repo / "m.txt").write_text("v2", encoding="utf-8")
    for extra in ((), ("--force",)):
        rc, out, err = _run(repo, "run", str(task), "F", *extra)
        expect(rc == 4 and "tier0-red:" in err and not any(r["case"] == "F" for r in runs(task)),
               P + f"light full case refused past smoke-red in fix context {extra} (rc={rc}, err={err!r})")

    # a fix touching the smoke cases' deps: named full run names the stale smoke id, `run S` first, then it runs
    sm = tm.format(cid="S", cmd="echo ok", evidence='    deps: ["m.txt"]') + full("F", '    deps: ["m.txt"]')
    repo, task = setup(sm, "sfc-stale")
    (repo / "m.txt").write_text("v1", encoding="utf-8")
    _git(repo, "add", "m.txt"); _git(repo, "commit", "-q", "-m", "m")
    _run(repo, "run", str(task), "S")  # S PASS
    (repo / "m.txt").write_text("v2", encoding="utf-8")  # fix in S's deps: S stale
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 4 and "tier0-red: S" in err and not any(r["case"] == "F" for r in runs(task)),
           P + f"named full run refused naming the stale smoke id (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0 and "S PASS" in out, P + f"run S after the fix (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "F")
    expect(rc == 0 and "F PASS" in out, P + f"full run proceeds once smoke is fresh (rc={rc}, err={err!r})")


def test_heavy_last() -> None:
    """Every sweep runs heavy full cases after light ones; an `after:` prerequisite still goes first (D20, D10)."""
    P = "heavy-last: "
    tm = _CASE_WITH_CMD_TMPL
    full = lambda cid, ev="": tm.format(cid=cid, cmd="echo ok", evidence=ev).replace("tier: smoke", "tier: full")

    def order(out: str, *ids: str) -> list:
        pos = {c: out.find(f"{c} PASS") for c in ids}
        return [c for c in sorted(ids, key=lambda c: pos[c]) if pos[c] >= 0]

    def setup(cases: str, name: str) -> tuple:
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / name
        _testset_with_cases(task, cases)
        _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", name)
        return repo, task

    heavy_first = full("H", "    cost: heavy") + full("L")
    for flags in (("--tier", "full"), ("--remaining",)):
        repo, task = setup(heavy_first, "hl-" + flags[0].strip("-"))
        rc, out, err = _run(repo, "run", str(task), *flags)
        expect(rc == 0 and order(out, "H", "L") == ["L", "H"],
               P + f"{flags}: light L before heavy H (rc={rc}, out={out!r}, err={err!r})")

    # Same tier for both: legacy `full` reads a heavy case as tier2, and a tier1 case `after:` a tier2 case
    # is a cross-tier cycle the barrier holds (BARRIER-WAIT, rc 7); the rule under test is within a tier.
    t1 = lambda cid, ev="": full(cid, ev).replace("tier: full", "tier: tier1")
    repo, task = setup(t1("H", "    cost: heavy") + t1("L2", "    after: [H]"), "hl-after")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full")
    expect(rc == 0 and order(out, "H", "L2") == ["H", "L2"],
           P + f"after: prerequisite H precedes L2 (rc={rc}, out={out!r}, err={err!r})")
    repo, task = _det_setup([("H", "echo ok", "    cost: heavy\n"), ("L", "echo ok", "")])
    for cid in ("H", "L"):
        _set_tier(repo, task, cid, "full")
    for cid in ("H", "L"):
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc == 0, P + f"stale setup run {cid} (rc={rc}, out={out!r}, err={err!r})")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "-A"); _git(repo, "commit", "-q", "-m", "m v2")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "H,L")
    expect(rc == 0 and order(out, "H", "L") == ["L", "H"],
           P + f"--stale (no --tier): light L before heavy H (rc={rc}, out={out!r}, err={err!r})")
    print("SUITE heavy-last OK")


def _det_setup(specs: list[tuple[str, str, str]]) -> tuple:
    """specs: (cid, cmd, extra case lines). Local smoke cases depending on m.txt, committed."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "det-task"
    yaml = "".join(
        _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence='    deps: ["m.txt"]\n    machine: local\n' + extra)
        for cid, cmd, extra in specs
    )
    _testset_with_cases(task, yaml)
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "m v1")
    return repo, task


def _det_status(repo: Path, task: Path) -> dict:
    rc, out, err = _run(repo, "build", str(task))
    expect(rc == 0, f"det build (rc={rc}, err={err!r})")
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))


def _det_count(task: Path, cid: str) -> int:
    n = 0
    for name in ("validation-pending.jsonl", "validation-runs.jsonl"):
        f = task / name
        if f.is_file():
            n += sum(1 for r in _jl(f) if r.get("case") == cid)
    return n


def _set_tier(repo: Path, task: Path, cid: str, tier: str) -> None:
    ts = task / "validation-testset.yaml"
    parts = ts.read_text(encoding="utf-8").split("  - id: ")
    parts = [p.replace("tier: smoke\n", f"tier: {tier}\n", 1) if p.startswith(cid + "\n") else p for p in parts]
    ts.write_text("  - id: ".join(parts), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"tier {cid}")


_P2 = '    passes: 2\n    passes_reason: "sampling: second-pass fixture row"\n'
# counter file cnt.txt sits outside every case path, so all runs share one key
_CNT = "n=$(cat cnt.txt 2>/dev/null || echo 0); echo $((n+1)) > cnt.txt; case $n in {fails}) exit 1;; *) exit 0;; esac"


def test_passes() -> None:
    # p1: default 1 pass; declared passes: 2 needs 2
    repo, task = _det_setup([("A", "echo ok", ""), ("B", "echo ok", _P2)])
    for cid in ("A", "B"):
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc == 0, f"passes_default_one run {cid} (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    ents = _flat_entries(st)
    expect(ents["A"]["passes_needed"] == 1 and ents["B"]["passes_needed"] == 2
           and ents["A"]["fresh_pass_count"] == 1, f"passes_default_one passes_needed ({ents['A']}, {ents['B']})")
    expect(st["summary"]["gate_ready"] is False, "passes_default_one: B has 1 of 2 passes, gate not ready")
    na, nb = _det_count(task, "A"), _det_count(task, "B")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    expect(rc == 0 and "SKIP-FRESH A passes=1" in out and "SKIP-FRESH B" not in out
           and _det_count(task, "A") == na and _det_count(task, "B") == nb + 1,
           f"passes_default_one smoke sweep (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    expect(st["summary"]["gate_ready"] is True, f"passes_default_one gate_ready ({st['summary']})")
    print("passes_default_one ok")

    # p2: a full-tier passes: 2 case gets both passes in one sweep
    repo, task = _det_setup([("S", "echo ok", ""), ("C", "echo ok", _P2)])
    _set_tier(repo, task, "C", "full")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full")
    expect(rc == 0 and _det_count(task, "S") == 1 and _det_count(task, "C") == 2,
           f"passes_full_two_one_sweep (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    expect(_flat_entries(st)["C"]["fresh_pass_count"] == 2 and st["summary"]["gate_ready"] is True,
           f"passes_full_two_one_sweep status ({_flat_entries(st)['C']}, {st['summary']})")
    print("passes_full_two_one_sweep ok")

    # p3: a FAIL on unchanged code forces 2 passes for an ordinary case
    repo, task = _det_setup([("A", "test -f flag.txt", "")])
    flag = repo / "flag.txt"
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("A FAIL" in out, f"passes_flip run1 must FAIL (rc={rc}, out={out!r})")
    flag.write_text("x\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_flip run2 (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["A"]
    expect(e["passes_needed"] == 2 and e.get("passes_flip") is True and e["fresh_pass_count"] == 1
           and st["summary"]["gate_ready"] is False, f"passes_flip after flip ({e})")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_flip run3 (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["A"]
    expect(e["fresh_pass_count"] == 2 and st["summary"]["gate_ready"] is True, f"passes_flip second pass ({e})")
    print("passes_flip ok")

    # p4: FAIL@v1, PASS@v2, PASS@v1 (a reverted fix) is still a flip on v1: 2 passes
    repo, task = _det_setup([("A", "test -f flag.txt", "")])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect("A FAIL" in out, f"passes_flip_interleaved run1 must FAIL (rc={rc}, out={out!r})")
    (repo / "flag.txt").write_text("x\n", encoding="utf-8")
    for text in ("v2\n", "v1\n"):
        (repo / "m.txt").write_text(text, encoding="utf-8")
        _git(repo, "commit", "-qam", f"m {text.strip()}")
        rc, out, err = _run(repo, "run", str(task), "A")
        expect(rc == 0, f"passes_flip_interleaved run {text.strip()} (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["A"]
    expect(e["passes_needed"] == 2 and e["fresh_pass_count"] == 1 and st["summary"]["gate_ready"] is False,
           f"passes_flip_interleaved ({e})")
    print("passes_flip_interleaved ok")
    # continuation: a new code key does not inherit the flip
    (repo / "m.txt").write_text("v3\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "m v3")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_flip_not_sticky run (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["A"]
    expect(e["passes_needed"] == 1 and not e.get("passes_flip") and st["summary"]["gate_ready"] is True,
           f"passes_flip_not_sticky ({e})")
    print("passes_flip_not_sticky ok")

    # p10: an infra INCONCLUSIVE then PASS on the same key needs 1 pass
    repo, task = _det_setup([("A", "test -f flag.txt || { echo 'Could not resolve host: x'; exit 1; }", "")])
    rc, out, err = _run(repo, "run", str(task), "A")
    recs = _jl(task / "validation-runs.jsonl")
    expect(len(recs) == 1 and recs[0].get("outcome") == "INCONCLUSIVE"
           and recs[0].get("inconclusive_reason") == "machine-error:network",
           f"passes_inconclusive_no_flip run1 (rc={rc}, recs={recs})")
    (repo / "flag.txt").write_text("x\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_inconclusive_no_flip run2 (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["A"]
    expect(e["passes_needed"] == 1 and not e.get("passes_flip") and st["summary"]["gate_ready"] is True,
           f"passes_inconclusive_no_flip ({e})")
    print("passes_inconclusive_no_flip ok")

    # p5: an edit of the case deps stales A; the sweep re-runs it exactly once
    repo, task = _det_setup([("A", "echo ok", "")])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_stale_once first run (rc={rc}, err={err!r})")
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    imp, _out = _ss_impact(repo, task)
    expect(imp["to_run"] == ["A"] and imp["fresh"] == {}, f"passes_stale_once impact ({imp})")
    n0 = _det_count(task, "A")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    expect(rc == 0 and "SKIP-FRESH A" not in out and _det_count(task, "A") == n0 + 1,
           f"passes_stale_once sweep (rc={rc}, out={out!r}, err={err!r})")
    print("passes_stale_once ok")

    # p6: an invalid passes value keeps 2 and carries a lint error
    repo, task = _det_setup([("A", "echo ok", "    passes: 3\n")])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_invalid_keeps_two run (rc={rc}, err={err!r})")
    st = _det_status(repo, task)
    expect(_flat_entries(st)["A"]["passes_needed"] == 2
           and any(x["rule"] == "passes-invalid" and x["case"] == "A" for x in st["lint_errors"]),
           f"passes_invalid_keeps_two ({st['lint_errors']})")
    print("passes_invalid_keeps_two ok")

    # p7: deterministic: true is deprecated and changes nothing
    repo, task = _det_setup([("A", "echo ok", "    deterministic: true\n")])
    rc, out, err = _run(repo, "run", str(task), "A")
    expect(rc == 0, f"passes_deterministic_noop run (rc={rc}, err={err!r})")
    st = _det_status(repo, task)
    expect(_flat_entries(st)["A"]["passes_needed"] == 1
           and any(x["rule"] == "deterministic-deprecated" for x in st["lint_warnings"]),
           f"passes_deterministic_noop ({_flat_entries(st)['A']}, {st['lint_warnings']})")
    print("passes_deterministic_noop ok")

    # p8: promote refuses until a passes: 2 target has its declared count
    repo, task = _det_setup([("B", "echo ok", _P2)])
    rc, out, err = _run(repo, "run", str(task), "B")
    expect(rc == 0, f"passes_impact_promote run (rc={rc}, err={err!r})")
    imp, _out = _ss_impact(repo, task, "--target", "B")
    expect(imp["to_run"] == ["B"], f"passes_impact_promote impact ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "B")
    expect(rc == 3, f"passes_impact_promote promote must refuse (rc={rc}, out={out!r}, err={err!r})")
    n0 = _det_count(task, "B")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "B")
    expect(rc == 0 and _det_count(task, "B") == n0 + 1, f"passes_impact_promote stale (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "B")
    expect(rc == 0, f"passes_impact_promote promote ok (rc={rc}, out={out!r}, err={err!r})")
    print("passes_impact_promote ok")

    # p9: a passes: 2 sweep stops at the first FAIL; the FAIL is final
    repo, task = _det_setup([("S", "echo ok", ""), ("C", "test ! -f once && touch once", _P2)])
    _set_tier(repo, task, "C", "full")
    rc, out, err = _run(repo, "run", str(task), "--tier", "full")
    expect(rc == 7 and _det_count(task, "C") == 2, f"passes_sweep_stops_on_fail (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["C"]
    expect(e.get("fail_confirmed") is True and e.get("fail_final") is True, f"passes_sweep_stops_on_fail entry ({e})")
    for args in (("--tier", "full"), ("--stale", "--target", "C")):
        n0 = _ss_count(task)
        rc, out, err = _run(repo, "run", str(task), *args)
        expect(_ss_count(task) == n0 and "FAIL-FINAL C" in out,
               f"passes_sweep_stops_on_fail {args} (rc={rc}, out={out!r}, err={err!r})")
    n0 = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "C")
    expect(rc == 6 and _ss_count(task) == n0, f"passes_sweep_stops_on_fail single (rc={rc}, out={out!r}, err={err!r})")
    print("passes_sweep_stops_on_fail ok")

    # p11: FAIL, PASS, FAIL on one key: the confirming FAIL is final
    repo, task = _det_setup([("X", _CNT.format(fails="0|2"), "")])
    rc, out, err = _run(repo, "run", str(task), "X")
    expect("X FAIL" in out, f"passes_flip_confirm_fail_final run1 (rc={rc}, out={out!r})")
    n0 = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    expect("FAIL-FINAL X" in out and _ss_count(task) == n0, f"passes_flip_confirm_fail_final sweep1 (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "run", str(task), "X")
    expect(rc == 0, f"passes_flip_confirm_fail_final run2 (rc={rc}, out={out!r}, err={err!r})")
    e = _flat_entries(_det_status(repo, task))["X"]
    expect(e["passes_needed"] == 2 and e.get("passes_flip") is True, f"passes_flip_confirm_fail_final flip ({e})")
    imp, _out = _ss_impact(repo, task, "--target", "X")
    expect("X" in imp["to_run"], f"passes_flip_confirm_fail_final impact1 ({imp})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "X")
    expect(_ss_count(task) == n0 + 2 and "X FAIL" in out, f"passes_flip_confirm_fail_final stale (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    ents = _flat_entries(st)
    expect(all(x["passes_needed"] <= 2 for x in ents.values()) and ents["X"]["passes_needed"] == 2
           and ents["X"].get("fail_confirmed") is True and st["summary"]["gate_ready"] is False,
           f"passes_flip_confirm_fail_final final ({ents['X']})")
    imp, _out = _ss_impact(repo, task, "--target", "X")
    expect("X" not in imp["to_run"] and imp["fail_final"] == ["X"] and imp["failing_targets"] == ["X"],
           f"passes_flip_confirm_fail_final impact2 ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "X")
    expect(rc == 3, f"passes_flip_confirm_fail_final promote (rc={rc}, out={out!r})")
    n0 = _ss_count(task)
    for args in (("--tier", "smoke"), ("--tier", "full"), ("--stale", "--target", "X")):
        _run(repo, "run", str(task), *args)
        expect(_ss_count(task) == n0, f"passes_flip_confirm_fail_final {args} added a record")
    rc, out, err = _run(repo, "run", str(task), "X")
    expect(rc == 6 and _ss_count(task) == n0 and n0 == 3, f"passes_flip_confirm_fail_final single (rc={rc}, n0={n0}, out={out!r})")
    rc, out, err = _run(repo, "run", str(task), "X", "--force")
    expect(rc == 0 and _ss_count(task) == 4, f"passes_flip_confirm_fail_final force (rc={rc}, out={out!r}, err={err!r})")
    last = _jl(task / "validation-runs.jsonl")[-1]
    st = _det_status(repo, task)
    expect(last.get("forced") is True and last.get("outcome") == "PASS" and _flat_entries(st)["X"]["passes_needed"] == 2
           and st["summary"]["gate_ready"] is False, f"passes_flip_confirm_fail_final forced ({last})")
    print("passes_flip_confirm_fail_final ok")

    # p12: FAIL, PASS, one confirming PASS closes the case with exactly 3 records
    repo, task = _det_setup([("X", _CNT.format(fails="0"), "")])
    rc, out, err = _run(repo, "run", str(task), "X")
    expect("X FAIL" in out, f"passes_flip_confirm_pass run1 (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "run", str(task), "X")
    expect(rc == 0, f"passes_flip_confirm_pass run2 (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "X")
    expect(rc == 0 and _ss_count(task) == 3, f"passes_flip_confirm_pass stale (rc={rc}, out={out!r}, err={err!r})")
    st = _det_status(repo, task)
    e = _flat_entries(st)["X"]
    expect(e["fresh_pass_count"] == 2 and st["summary"]["gate_ready"] is True, f"passes_flip_confirm_pass entry ({e})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "X")
    expect(rc == 0, f"passes_flip_confirm_pass promote (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke")
    expect("SKIP-FRESH X" in out and _ss_count(task) == 3, f"passes_flip_confirm_pass sweep (rc={rc}, out={out!r})")
    print("passes_flip_confirm_pass ok")

    # p13: --tier all no longer runs a 1-pass smoke case twice
    repo, task = _det_setup([("A", "echo ok", "")])
    rc, out, err = _run(repo, "run", str(task), "--tier", "all")
    expect(rc == 0 and _det_count(task, "A") == 1, f"passes_tier_all_dedup (rc={rc}, out={out!r}, err={err!r})")
    print("passes_tier_all_dedup ok")

    # p14: a plain FAIL gets exactly one hand re-run; the second same-code FAIL is confirmed
    repo, task = _det_setup([("X", "set -o pipefail; " + _CNT.format(fails="0|1"), "")])
    rc, out, err = _run(repo, "run", str(task), "X")
    e = _flat_entries(_det_status(repo, task))["X"]
    expect("X FAIL" in out and e.get("fail_final") and not e.get("fail_confirmed"),
           f"passes_hand_rerun_once a (rc={rc}, out={out!r}, e={e})")
    rc, out, err = _run(repo, "run", str(task), "X")
    e = _flat_entries(_det_status(repo, task))["X"]
    expect("X FAIL" in out and _ss_count(task) == 2 and e.get("fail_confirmed") is True and e["passes_needed"] == 2,
           f"passes_hand_rerun_once b (rc={rc}, out={out!r}, e={e})")
    rc, out, err = _run(repo, "run", str(task), "X")
    expect(rc == 6 and _ss_count(task) == 2, f"passes_hand_rerun_once c single (rc={rc}, out={out!r})")
    for args in (("--stale", "--target", "X"), ("--tier", "smoke")):
        _run(repo, "run", str(task), *args)
        expect(_ss_count(task) == 2, f"passes_hand_rerun_once c {args} added a record")
    rc, out, err = _run(repo, "run", str(task), "X", "--force")
    last = _jl(task / "validation-runs.jsonl")[-1]
    st = _det_status(repo, task)
    e = _flat_entries(st)["X"]
    expect(rc == 0 and last.get("forced") is True and last.get("forced_reason") == "fail-confirmed"
           and e["passes_needed"] == 2 and e["fresh_pass_count"] == 1 and st["summary"]["gate_ready"] is False,
           f"passes_hand_rerun_once d (rc={rc}, last={last}, e={e})")
    n0 = _ss_count(task)
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "X")
    st = _det_status(repo, task)
    e = _flat_entries(st)["X"]
    expect(_ss_count(task) == n0 + 1 and e["fresh_pass_count"] == 2 and e["last_outcome"] == "PASS"
           and not e.get("fail_confirmed") and st["summary"]["gate_ready"] is True, f"passes_hand_rerun_once e (rc={rc}, e={e}, sm={st['summary']})")
    print("passes_hand_rerun_once ok")

    # d6: --skip removes suites and says so
    names = [n for n in _ALL_SUITES if n != "newpid"]
    proc = subprocess.run([PY, str(Path(__file__).resolve()), "--skip=" + ",".join(names)],
                          capture_output=True, text=True, encoding="utf-8")
    expect(proc.returncode == 0 and "ALL SUITES OK: newpid" in proc.stdout
           and f"SKIPPED SUITES: {','.join(names)}" in proc.stdout,
           f"det_skip_arg (rc={proc.returncode}, out={proc.stdout[-300:]!r}, err={proc.stderr[-300:]!r})")
    print("det_skip_arg ok")

    # d7: EST-LOW when the measured run is 120x the estimate
    for est, want in (("0.001", True), ("5", False)):
        repo, task = _det_setup([("A", "sleep 1", "")])
        ts = task / "validation-testset.yaml"
        ts.write_text(ts.read_text(encoding="utf-8").replace("est_min: 1\n", f"est_min: {est}\n"), encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "est")
        rc, out, err = _run(repo, "run", str(task), "A")
        expect(rc == 0, f"det_est_low run (rc={rc}, err={err!r})")
        st = _det_status(repo, task)
        rc, out, err = _run(repo, "summary", str(task))
        has_line = f"EST-LOW A est_min={est}" in out
        expect(rc == 0 and has_line is want and (st["est_low"] == ["A"]) is want,
               f"det_est_low est={est} (rc={rc}, out={out!r}, est_low={st['est_low']})")
    print("det_est_low ok")
    print("SUITE passes OK")


def _td_setup(ncases: int = 1, *, recover: str = "ok_started", sync_mode: str = "plain") -> tuple:
    """Fake GPU target for the target_down suite: control files live in <repo>/ctl.

    down       exists -> the fake sync fails (rc 255) and the fake status prints `TARGET <content>`
    recover    <mode>: ok_started | ok_created | fail | fail_then_ok | sleep | hang | ok_but_dies
    sync_mode  plain | die_after_ok (a successful sync re-creates `down`: the target dies again)"""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "td-task"
    ctl = repo / "ctl"
    ctl.mkdir()
    sc = repo / "scripts"
    sc.mkdir()
    (ctl / "recover_mode").write_text(recover, encoding="utf-8")
    (ctl / "sync_mode").write_text(sync_mode, encoding="utf-8")
    forward = _write_script(sc / "forward.sh", '#!/bin/bash\neval "$1"\n')
    sync = _write_script(
        sc / "sync.sh",
        '#!/bin/bash\n'
        'echo sync >> "$CTL/sync.log"\n'
        'if [ -f "$CTL/down" ]; then echo "ssh: connect to host: no route"; exit 255; fi\n'
        'echo "SYNCED $LAIATH_SYNC_COMMIT"\n'
        '[ "$(cat "$CTL/sync_mode")" = die_after_ok ] && echo container-exited > "$CTL/down"\n'
        'exit 0\n',
    )
    status = _write_script(
        sc / "status.sh",
        '#!/bin/bash\n'
        'echo status >> "$CTL/status.log"\n'
        'if [ -f "$CTL/down" ]; then echo "TARGET $(cat "$CTL/down") uptime_s=7 detail=fake"; '
        'else echo "TARGET ok uptime_s=1000"; fi\n'
        'exit "${STATUS_RC:-0}"\n',
    )
    rec = _write_script(
        sc / "recover.sh",
        '#!/bin/bash\n'
        'echo call >> "$CTL/recover.log"\n'
        'n=$(wc -l < "$CTL/recover.log")\n'
        'mode=$(cat "$CTL/recover_mode")\n'
        'case "$mode" in\n'
        '  ok_started) rm -f "$CTL/down"; echo "ENSURE ok started";;\n'
        '  ok_created) rm -f "$CTL/down"; echo "ENSURE ok created";;\n'
        '  ok_but_dies) rm -f "$CTL/down"; echo "ENSURE ok started";;\n'
        '  fail_then_ok) if [ "$n" -ge 2 ]; then rm -f "$CTL/down"; echo "ENSURE ok started";'
        ' else echo "ENSURE fail host-unreachable"; exit 1; fi;;\n'
        '  ok_still_down) echo "ENSURE ok started";;\n'
        '  sleep) sleep 5; rm -f "$CTL/down"; echo "ENSURE ok started";;\n'
        '  sleep_long) sleep 20; rm -f "$CTL/down"; echo "ENSURE ok started";;\n'
        '  hang) echo start >> "$CTL/hang.log"; sleep 40; echo end >> "$CTL/hang.log";;\n'
        '  *) echo "ENSURE fail host-unreachable"; exit 1;;\n'
        'esac\n',
    )
    case_sh = _write_script(
        sc / "case.sh",
        '#!/bin/bash\n'
        'if [ -f "$CTL/lose_$1" ]; then rm -f "$CTL/lose_$1"; echo "ssh: connection lost" >&2; '
        'echo container-exited > "$CTL/down"; exit 255; fi\n'
        'if [ -f "$CTL/fail_$1" ]; then echo "assertion failed"; exit 1; fi\n'
        'echo "case $1 ran"\n'
        'exit 0\n',
    )
    cases = "".join(
        _GPU_CASE_TMPL.format(cid=f"T{i}", cmd=f"{case_sh} T{i}", evidence="") for i in range(1, ncases + 1))
    _testset_with_cases(task, cases)
    probe_ok = _write_script(sc / "probe_ok.sh", '#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n')
    env = {
        "CTL": ctl.as_posix(), "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_GPU_EXEC": forward,
        "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync, "LAIATH_GPU_STATUS": status,
        "LAIATH_GPU_RECOVER": rec,
    }
    return repo, task, ctl, env


def _td_runs(task: Path) -> list[dict]:
    f = task / "validation-runs.jsonl"
    return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []


def _td_infra(task: Path) -> dict:
    return json.loads((task / "infra.json").read_text(encoding="utf-8"))


def _td_lines(p: Path) -> list[str]:
    return p.read_text(encoding="utf-8").splitlines() if p.is_file() else []


def _td_lock_free(vs, task: Path) -> bool:
    """True when <task>/infra.lock can be locked now (and releases it again)."""
    fd = os.open(str(task / "infra.lock"), os.O_RDWR | os.O_CREAT)
    try:
        got = vs._infra_try_lock(fd)
        if got:
            vs._infra_unlock(fd)
        return got
    finally:
        os.close(fd)


def test_target_down() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402

    # status_matrix: parsers (C2 regexes) and a failing-rc status that still printed a TARGET line.
    for text, want in (
        ("TARGET ok", ("ok", None, "")),
        ("x\nTARGET ok uptime_s=12\n", ("ok", 12, "")),
        ("TARGET container-exited uptime_s=5 detail=Exited (137)", ("container-exited", 5, "Exited (137)")),
        ("TARGET container-missing detail=no such container", ("container-missing", None, "no such container")),
        ("TARGET host-unreachable detail=docker-daemon-down", ("host-unreachable", None, "docker-daemon-down")),
        ("TARGET ok\nTARGET container-exited", ("container-exited", None, "")),
        ("TARGET bogus", None), ("nothing here", None), ("", None),
    ):
        expect(vs._parse_target_line(text) == want, f"target_down: status_matrix target {text!r} -> {want}")
    for text, want in (
        ("ENSURE ok noop", (True, "noop")), ("a\nENSURE ok started\n", (True, "started")),
        ("ENSURE ok created", (True, "created")), ("ENSURE fail host-unreachable", (False, "host-unreachable")),
        ("ENSURE fail create-failed docker said no", (False, "create-failed")),
        ("ENSURE ok bogus", None), ("", None),
    ):
        expect(vs._parse_ensure_line(text) == want, f"target_down: status_matrix ensure {text!r} -> {want}")
    t0 = time.time()
    rc_t, _ = vs._run_shell("sleep 6", Path.cwd(), timeout=1)
    expect(rc_t == 124 and time.time() - t0 < 5, f"target_down: run_shell_timeout rc 124 ({rc_t}, {time.time() - t0:.1f}s)")

    # status_ok_keeps_sync_failed: STATUS ok (rc 3, ignored) + failing sync -> today's outcomes, no RECOVER call.
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    ok_status = _write_script(repo / "scripts" / "status_ok.sh", '#!/bin/bash\necho "TARGET ok uptime_s=9"\nexit 3\n')
    e_ok = {**env, "LAIATH_GPU_STATUS": ok_status}
    rc, out, err = _run(repo, "probe", str(task), env_extra=e_ok)
    expect(rc == 6 and "infra:sync-failed" in out, f"target_down: status_ok probe sync-failed rc 6 (rc={rc}, out={out!r})")
    expect(_td_infra(task)["state"] == "sync-failed", f"target_down: status_ok infra state ({_td_infra(task)})")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=e_ok)
    expect(rc == 0 and _td_runs(task)[-1].get("inconclusive_reason") == "remote-stale",
           f"target_down: status_ok run -> remote-stale (rc={rc}, out={out!r}, err={err!r})")
    expect(not (ctl / "recover.log").exists(), "target_down: status_ok no RECOVER call")

    # recover_ok_retries_and_passes (+ RT-A5 `ok created`)
    for mode, action in (("ok_started", "started"), ("ok_created", "created")):
        repo, task, ctl, env = _td_setup(1, recover=mode)
        (ctl / "down").write_text("container-exited", encoding="utf-8")
        rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
        expect(rc == 0 and "T1 PASS" in out, f"target_down: recover_ok[{mode}] PASS (rc={rc}, out={out!r}, err={err!r})")
        expect("INFRA recovering kind=container-exited attempt=1/2" in out
               and f"INFRA recovered kind=container-exited action={action} attempt=1/2" in out,
               f"target_down: recover_ok[{mode}] INFRA lines ({out!r})")
        inf = _td_infra(task)
        expect(inf["state"] == "ok" and inf["recover_attempts"] == 0 and inf["last_recover"]["action"] == action,
               f"target_down: recover_ok[{mode}] infra.json ({inf})")
        expect(len(_td_runs(task)) == 1 and _td_runs(task)[0]["outcome"] == "PASS", f"target_down: recover_ok[{mode}] one PASS record")
    # same through probe
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 6 and "INFRA recovered" in out and "probe: python " in out and "infra:" not in out, f"target_down: recover_ok probe continues to the checks (rc={rc}, out={out!r}, err={err!r})")

    # clear_drops_pid: a successful recovery leaves no pid in infra.json
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    inf = _td_infra(task)
    expect(rc == 0 and inf["state"] == "ok" and inf["last_recover"]["pid"] is None,
           f"target_down: clear_drops_pid (rc={rc}, infra={inf})")

    # stale_pid_not_recovering_untouched: state ok + a live pid in last_recover is not killed
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    sl = vs._popen_group(["sleep", "300"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        (task / "infra.json").write_text(json.dumps({"state": "ok", "last_recover": {"pid": sl.pid}}), encoding="utf-8")
        rc, out, err = _run(repo, "probe", str(task), env_extra=env)
        expect(rc != 8 and "INFRA recovered" in out and vs._pid_alive(sl.pid),
               f"target_down: stale_pid_not_recovering_untouched (rc={rc}, out={out!r}, err={err!r})")
    finally:
        vs._kill_tree(sl)

    # recover_defaults
    saved = {k: os.environ.pop(k, None) for k in ("LAIATH_GPU_RECOVER_MAX", "RC_ENSURE_BUDGET_S", "LAIATH_GPU_RECOVER_GRACE_S")}
    try:
        expect(vs._infra_max() == 2 and vs._recover_timeout() == 480.0,
               f"target_down: recover_defaults ({vs._infra_max()}, {vs._recover_timeout()})")
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v

    # recovered_then_sync_bug: `ENSURE ok`, then the retried sync fails (rc 1) with STATUS ok ->
    # today's outcome, and infra.json leaves `recovering` for `sync-failed` (D3: never trips the stall backstop).
    for verb in ("probe", "run"):
        repo, task, ctl, env = _td_setup(1)
        (ctl / "down").write_text("container-exited", encoding="utf-8")
        _write_script(repo / "scripts" / "sync.sh",
                      '#!/bin/bash\necho sync >> "$CTL/sync.log"\n'
                      'if [ -f "$CTL/down" ]; then echo "ssh: no route"; exit 255; fi\n'
                      'echo "cargo fetch: network error"; exit 1\n')
        rc, out, err = _run(repo, *((verb, str(task)) if verb == "probe" else (verb, str(task), "T1")), env_extra=env)
        inf = _td_infra(task)
        if verb == "probe":
            ok = rc == 6 and "INFRA recovered" in out and "infra:sync-failed" in out
        else:
            ok = rc == 0 and "INFRA recovered" in out and _td_runs(task)[-1].get("inconclusive_reason") == "remote-stale"
        expect(ok and inf["state"] == "sync-failed" and inf["kind"] == "sync-failed",
               f"target_down: recovered_then_sync_bug[{verb}] (rc={rc}, out={out!r}, err={err!r}, infra={inf})")

    # failed_retry_counts: a retry that fails after `ENSURE ok` increments consecutive_failures
    repo, task, ctl, env = _td_setup(1, recover="ok_still_down")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    inf = _td_infra(task)
    expect(rc == 8 and inf["consecutive_failures"] >= 3, f"target_down: failed_retry_counts (rc={rc}, infra={inf})")

    # concurrent_recover_single: two processes on one task during one outage run RECOVER once
    repo, task, ctl, env = _td_setup(1, recover="sleep_long")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    penv = os.environ.copy()
    penv.update(env)

    def _popen_probe():
        return subprocess.Popen([PY, str(SCRIPT), "probe", str(task)], cwd=repo, env=penv,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    pa = _popen_probe()
    t0 = time.time()
    while time.time() - t0 < 20 and len(_td_lines(ctl / "recover.log")) < 1:
        time.sleep(0.2)
    pb = _popen_probe()
    oa, _ea = pa.communicate(timeout=120)
    ob, _eb = pb.communicate(timeout=120)
    expect(len(_td_lines(ctl / "recover.log")) == 1, f"target_down: concurrent_recover_single one RECOVER ({_td_lines(ctl / 'recover.log')})")
    expect("INFRA recovered kind=container-exited action=started" in oa, f"target_down: concurrent_recover_single A out ({oa!r})")
    expect("INFRA recovered kind=container-exited action=other-process" in ob and "INFRA recovering" not in ob,
           f"target_down: concurrent_recover_single B out ({ob!r})")
    expect(pa.returncode == 6 and pb.returncode == 6, f"target_down: concurrent_recover_single rc ({pa.returncode}, {pb.returncode})")
    expect(_td_infra(task)["state"] == "ok" and _td_lock_free(vs, task),
           "target_down: concurrent_recover_single state ok, lock free")

    # stale_lock_taken_over: a lock held by a finished pid is taken over
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    dead = subprocess.Popen([PY, "-c", "pass"])
    dead.wait()
    (task / "infra.lock").write_text(json.dumps({"pid": dead.pid, "ts": "2000-01-01T00:00:00Z"}), encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect("INFRA recovered" in out and len(_td_lines(ctl / "recover.log")) == 1 and _td_lock_free(vs, task),
           f"target_down: stale_lock_taken_over (rc={rc}, out={out!r}, err={err!r})")

    # infra_tmp_not_shared: a pre-existing infra.json.tmp does not break _infra_update
    repo, task, ctl, env = _td_setup(1)
    (task / "infra.json.tmp").mkdir()
    try:
        vs._infra_update(task, state="target-down")
        okw = json.loads((task / "infra.json").read_text(encoding="utf-8"))["state"] == "target-down"
    except Exception as e:  # noqa: BLE001
        okw = False
        print(f"infra_tmp_not_shared raised {e!r}")
    expect(okw and (task / "infra.json.tmp").is_dir(), "target_down: infra_tmp_not_shared")

    # recover_fail_then_ok
    repo, task, ctl, env = _td_setup(1, recover="fail_then_ok")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    expect(rc == 0 and "T1 PASS" in out and "INFRA recovered kind=container-exited action=started attempt=2/2" in out,
           f"target_down: recover_fail_then_ok (rc={rc}, out={out!r}, err={err!r})")
    expect(len(_td_lines(ctl / "recover.log")) == 2, "target_down: recover_fail_then_ok RECOVER log has 2 lines")

    # recover_calls_per_invocation + atomic_write + abort_refuses
    repo, task, ctl, env = _td_setup(1, recover="fail")
    (ctl / "down").write_text("host-unreachable", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 8, f"target_down: recover_calls rc 8 (rc={rc}, out={out!r}, err={err!r})")
    expect(len(_td_lines(ctl / "recover.log")) == 2, f"target_down: recover_calls exactly 2 RECOVER calls ({_td_lines(ctl / 'recover.log')})")
    expect(out.strip().splitlines()[-1].startswith("INFRA-ABORT recover-exhausted"), f"target_down: recover_calls last line ({out!r})")
    inf = _td_infra(task)
    expect(inf["state"] == "abort" and inf["abort_reason"] == "recover-exhausted" and inf["log"]
           and (task / inf["log"]).is_file(), f"target_down: recover_calls abort state + infra log ({inf})")
    for k in ("state", "kind", "detail", "host_uptime_s", "since", "updated", "consecutive_failures",
              "recover_attempts", "recover_max", "last_recover", "log", "abort_reason", "recover_total"):
        expect(k in inf, f"target_down: atomic_write key {k}")
    expect(set(inf["last_recover"]) >= {"ts", "rc", "action", "log", "pid"}, f"target_down: atomic_write last_recover keys ({inf['last_recover']})")
    expect(not (task / "infra.json.tmp").exists() and not list(task.glob("infra.json.*.tmp")),
           "target_down: atomic_write no tmp file left")
    nruns = len(_td_runs(task))
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 8 and out.strip().startswith("INFRA-ABORT"), f"target_down: abort_refuses probe (rc={rc}, out={out!r})")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    expect(rc == 8 and out.strip().startswith("INFRA-ABORT"), f"target_down: abort_refuses run (rc={rc}, out={out!r})")
    expect(len(_td_runs(task)) == nruns and not (task / "validation-pending.jsonl").exists(),
           "target_down: abort_refuses writes no record")
    expect(len(_td_lines(ctl / "recover.log")) == 2, "target_down: abort_refuses no further RECOVER call")

    # no_recover_env_aborts (status rc 3 with a TARGET line still counts: A4)
    repo, task, ctl, env = _td_setup(1)
    (ctl / "down").write_text("container-missing", encoding="utf-8")
    env2 = {k: v for k, v in env.items() if k != "LAIATH_GPU_RECOVER"}
    rc, out, err = _run(repo, "probe", str(task), env_extra={**env2, "STATUS_RC": "3"})
    expect(rc == 8 and _td_infra(task)["abort_reason"] == "no-recover-env", f"target_down: no_recover_env_aborts (rc={rc}, out={out!r})")

    # recover_timeout
    repo, task, ctl, env = _td_setup(1, recover="sleep")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    t0 = time.time()
    rc, out, err = _run(repo, "probe", str(task),
                        env_extra={**env, "RC_ENSURE_BUDGET_S": "1", "LAIATH_GPU_RECOVER_GRACE_S": "1"})
    el = time.time() - t0
    inf = _td_infra(task)
    expect(rc == 8 and inf["last_recover"]["rc"] == 124 and inf["recover_attempts"] == 2 and el < 25,
           f"target_down: recover_timeout killed + counted (rc={rc}, {el:.1f}s, {inf['last_recover']})")

    # sweep_stops_on_abort
    repo, task, ctl, env = _td_setup(3, recover="fail")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke", env_extra=env)
    expect(rc == 8 and "INFRA-ABORT" in out, f"target_down: sweep_stops_on_abort rc 8 (rc={rc}, out={out!r}, err={err!r})")
    expect("T2 tier0 gpu SKIPPED" in out and "T3 tier0 gpu SKIPPED" in out,
           f"target_down: sweep_stops_on_abort later rows not run ({out!r})")
    runs = _td_runs(task)
    expect(len(runs) == 1 and runs[0].get("inconclusive_reason") == "target-down",
           f"target_down: sweep_stops_on_abort one target-down record ({runs})")

    # sweep_lost_case_rerun_continues (RT-S2)
    repo, task, ctl, env = _td_setup(3)
    (ctl / "lose_T2").write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--tier", "smoke", env_extra=env)
    expect(rc == 0, f"target_down: sweep_lost_case_rerun rc 0 (rc={rc}, out={out!r}, err={err!r})")
    recs = [(r["case"], r["outcome"], r.get("inconclusive_reason")) for r in _td_runs(task)]
    expect(recs == [("T1", "PASS", None), ("T2", "INCONCLUSIVE", "target-down"), ("T2", "PASS", None), ("T3", "PASS", None)],
           f"target_down: sweep_lost_case_rerun records ({recs})")

    # exec_lost_target_down: STATUS down -> INCONCLUSIVE then re-run PASS; STATUS ok -> FAIL, no RECOVER call.
    repo, task, ctl, env = _td_setup(1)
    (ctl / "lose_T1").write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    recs = [(r["outcome"], r.get("inconclusive_reason")) for r in _td_runs(task)]
    expect(rc == 0 and recs == [("INCONCLUSIVE", "target-down"), ("PASS", None)],
           f"target_down: exec_lost_target_down (rc={rc}, {recs}, out={out!r}, err={err!r})")
    expect(_td_infra(task)["state"] == "ok", f"target_down: exec_lost infra back to ok ({_td_infra(task)})")
    repo, task, ctl, env = _td_setup(1)
    (ctl / "fail_T1").write_text("", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    expect(rc == 0 and _td_runs(task)[-1]["outcome"] == "FAIL" and not (ctl / "recover.log").exists(),
           f"target_down: exec_lost_target_down STATUS ok keeps FAIL (rc={rc}, out={out!r})")

    # recover_killed_counts (RT-24a, RT-29, RT-A7)
    repo, task, ctl, env = _td_setup(1, recover="hang")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    full_env = os.environ.copy()
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
        full_env.pop(k, None)
    full_env.update(env)

    def _spawn_probe() -> subprocess.Popen:
        return subprocess.Popen([PY, str(SCRIPT), "probe", str(task)], cwd=repo, env=full_env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")

    def _wait_starts(n: int) -> None:
        t_end = time.time() + 40
        while time.time() < t_end and len(_td_lines(ctl / "hang.log")) < n:
            time.sleep(0.2)
        expect(len(_td_lines(ctl / "hang.log")) >= n, f"target_down: recover_killed_counts RECOVER #{n} started")

    p1 = _spawn_probe()
    _wait_starts(1)
    p1.kill()
    o1, _e1 = p1.communicate(timeout=30)
    expect("INFRA recovering kind=container-exited attempt=1/2" in o1, f"target_down: recover_killed_counts flushed line ({o1!r})")
    inf = _td_infra(task)
    pid1 = (inf.get("last_recover") or {}).get("pid")
    expect(inf["recover_attempts"] == 1 and isinstance(pid1, int) and vs._pid_alive(pid1),
           f"target_down: recover_killed_counts attempts 1 + live pid ({inf})")
    p2 = _spawn_probe()
    _wait_starts(2)
    time.sleep(1)
    expect(not vs._pid_alive(pid1), "target_down: recover_killed_counts stale recover tree killed before the next RECOVER")
    expect(_td_lines(ctl / "hang.log") == ["start", "start"], f"target_down: recover_killed_counts no overlap ({_td_lines(ctl / 'hang.log')})")
    p2.kill()
    p2.communicate(timeout=30)
    pid2 = _td_infra(task)["last_recover"]["pid"]
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 8 and "INFRA-ABORT recover-exhausted" in out, f"target_down: recover_killed_counts third probe aborts (rc={rc}, out={out!r})")
    expect(not vs._pid_alive(pid2) and len(_td_lines(ctl / "hang.log")) == 2,
           "target_down: recover_killed_counts third probe kills the second orphan, no third RECOVER")

    # waiter_then_holder_killed_kills_orphan: B waits on A's lock, A dies; B kills A's orphan recover child
    repo, task, ctl, env = _td_setup(1, recover="hang")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    wenv = os.environ.copy()
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
        wenv.pop(k, None)
    wenv.update(env)

    def _wprobe() -> subprocess.Popen:
        return subprocess.Popen([PY, str(SCRIPT), "probe", str(task)], cwd=repo, env=wenv, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    pa = _wprobe()
    t_end = time.time() + 40
    while time.time() < t_end and len(_td_lines(ctl / "hang.log")) < 1:
        time.sleep(0.2)
    expect(len(_td_lines(ctl / "hang.log")) == 1, "target_down: waiter_then_holder_killed A RECOVER started")
    orphan = (_td_infra(task).get("last_recover") or {}).get("pid")
    pb = _wprobe()
    time.sleep(3)  # B has no output and no second RECOVER while A holds the lock
    expect(pb.poll() is None and len(_td_lines(ctl / "hang.log")) == 1, "target_down: waiter_then_holder_killed B is waiting")
    pa.kill()
    pa.communicate(timeout=30)
    t_end = time.time() + 40
    while time.time() < t_end and len(_td_lines(ctl / "hang.log")) < 2:
        time.sleep(0.05)
    expect(isinstance(orphan, int) and not vs._pid_alive(orphan),
           "target_down: waiter_then_holder_killed orphan dead when B's RECOVER started")
    time.sleep(1)
    expect(_td_lines(ctl / "hang.log") == ["start", "start"],
           f"target_down: waiter_then_holder_killed one RECOVER of B, no overlap ({_td_lines(ctl / 'hang.log')})")
    pb.kill()
    pb.communicate(timeout=30)
    pidb = (_td_infra(task).get("last_recover") or {}).get("pid")
    if isinstance(pidb, int):
        vs._kill_pid_tree(pidb)

    # waiter_entry_target_down_kills_orphan: B enters with state target-down (not recovering), waits, A dies
    repo, task, ctl, env = _td_setup(1, recover="hang")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    wenv = os.environ.copy()
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
        wenv.pop(k, None)
    wenv.update(env)

    def _eprobe() -> subprocess.Popen:
        return subprocess.Popen([PY, str(SCRIPT), "probe", str(task)], cwd=repo, env=wenv, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8")
    pa = _eprobe()
    t_end = time.time() + 40
    while time.time() < t_end and len(_td_lines(ctl / "hang.log")) < 1:
        time.sleep(0.2)
    expect(len(_td_lines(ctl / "hang.log")) == 1, "target_down: waiter_entry_target_down A RECOVER started")
    orphan = (_td_infra(task).get("last_recover") or {}).get("pid")
    vs._infra_update(task, state="target-down")  # what another waiter's _infra_observe writes
    pb = _eprobe()
    time.sleep(3)
    expect(pb.poll() is None and len(_td_lines(ctl / "hang.log")) == 1, "target_down: waiter_entry_target_down B is waiting")
    pa.kill()
    pa.communicate(timeout=30)
    t_end = time.time() + 40
    while time.time() < t_end and len(_td_lines(ctl / "hang.log")) < 2:
        time.sleep(0.05)
    expect(isinstance(orphan, int) and not vs._pid_alive(orphan),
           "target_down: waiter_entry_target_down orphan dead when B's RECOVER started")
    pb.kill()
    pb.communicate(timeout=30)
    expect("end" not in _td_lines(ctl / "hang.log"), f"target_down: waiter_entry_target_down no end line ({_td_lines(ctl / 'hang.log')})")
    pidb = (_td_infra(task).get("last_recover") or {}).get("pid")
    if isinstance(pidb, int):
        vs._kill_pid_tree(pidb)

    # recover_run_cap: the target dies again after every ok recover -> 4 RECOVER calls, then recover-run-cap
    repo, task, ctl, env = _td_setup(1, sync_mode="die_after_ok")
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    for i in range(1, 5):
        rc, out, err = _run(repo, "probe", str(task), env_extra=env)
        expect(rc != 8 and "INFRA recovered" in out, f"target_down: recover_run_cap probe {i} recovers (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 8 and "INFRA-ABORT recover-run-cap" in out, f"target_down: recover_run_cap aborts (rc={rc}, out={out!r})")
    expect(len(_td_lines(ctl / "recover.log")) == 4 and _td_infra(task)["recover_total"] == 4,
           "target_down: recover_run_cap after 4 total RECOVER calls")
    print("SUITE target_down OK")


_KT_CASE = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new - test fixture"
    tier: smoke
    est_min: 1
    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
    evidence_required:
      - {{pattern: "{pat}", why: "w"}}
"""


def _kt_setup(a_cmd: str, b_cmd: str = "test -f flag.txt", b_pat: str = "OK", b_outcome: str = "PASS",
              a_ra: str = "", a_server: str = "", sel: bool = False, a_deps: str = "") -> tuple:
    vs = _vs_module()
    repo = _init_repo()
    if sel:  # selection-flag fixture: files the C-SELECT complete-id rule reads, carried by the root commit
        (repo / "t.py").write_text("def x():\n    pass\n\n\ndef test_a():\n    pass\n\n\ndef test_ab():\n    pass\n", encoding="utf-8")
        (repo / "sub").mkdir()
        (repo / "sub" / "a.py").write_text("", encoding="utf-8")
        runner = repo / ".laiath" / "scripts" / "tests" / "_test_validation_status.py"
        runner.parent.mkdir(parents=True)
        runner.write_text('_ALL_SUITES = ["wp3", "run", "machine-watch"]\n', encoding="utf-8")
        _git(repo, "add", "t.py", "sub/a.py", ".laiath/scripts/tests/_test_validation_status.py")
        _git(repo, "commit", "-q", "--amend", "--no-edit")
    task = repo / ".laiath" / "tasks" / "kt-task"
    ra_line = f"    ra: [{a_ra}]\n" if a_ra else ""
    server_line = f"    server: {a_server}\n" if a_server else ""
    server_line += f"    deps: {a_deps}\n" if a_deps else ""
    _testset_with_cases(task, _KT_CASE.format(cid="A", cmd="test -f flag.txt", pat="OK") + ra_line
                        + _KT_CASE.format(cid="B", cmd=b_cmd, pat=b_pat))
    old = {c["id"]: c for c in vs._load_testset(task)["cases"]}
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"case": "A", "outcome": "FAIL", "timestamp": "2020-01-01T00:00:00+00:00",
                            "case_def": vs._canonical_case(old["A"])}) + "\n")
        if b_outcome:
            f.write(json.dumps({"case": "B", "outcome": b_outcome, "timestamp": "2020-01-02T00:00:00+00:00"}) + "\n")
    _testset_with_cases(task, _KT_CASE.format(cid="A", cmd=a_cmd, pat="OK") + ra_line + server_line
                        + _KT_CASE.format(cid="B", cmd=b_cmd, pat=b_pat))
    return repo, task


def _kt_ra(repo: Path, task: Path, value: str, cls: str = "unchanged-path", outcome: str = "ok",
           with_base: bool = True, wrap: str = "{v}") -> None:
    """plan.md RA-1 (cmd names `value` and the repo base sha[:9]) + its ra-results.json record under the current key."""
    vs = _vs_module()
    base = _git(repo, "rev-list", "--max-parents=0", "HEAD").stdout.strip()
    cmd = f"true # {wrap.format(v=value)} " + (f"at {base[:9]}" if with_base else "at none")
    row = _ra_row("RA-1", cmd=cmd, cls=cls)
    _ra_plan(task, [row])
    (task / "ra-results.json").write_text(
        json.dumps({"results": {"RA-1": {"key": vs._ra_key(row["check"]), "outcome": outcome}}}), encoding="utf-8")


def test_knob_twin_select() -> None:
    """C-SELECT rows s1-s9: a test-selection flag proven red at base by an ok unchanged-path RA needs no twin."""
    acc = ["integrity", "--accept", "case:A", "--reason", "reviewed: selection flag excludes a base-red test"]
    dsel = "test -f flag.txt --deselect=t.py::x"

    repo, task = _kt_setup(dsel, sel=True)  # s1: no ra:
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --deselect" in out and "selection --deselect" in out,
           f"knob-twin s1: no ra (rc={rc}, out={out!r})")

    repo, task = _kt_setup(dsel, a_ra="RA-1", sel=True)  # s2: accepted without a twin, then closed
    _kt_ra(repo, task, "t.py::x")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --deselect" in out, f"knob-twin s2: finding stays listed (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-SELECT-EXEMPT case:A --deselect t.py::x RA-1" in out and "INTEGRITY-ACCEPTED case:A" in out,
           f"knob-twin s2: exempt accept (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, "integrity", str(task), "--accept", "def:A", "--reason", "reviewed: run cmd edit is the selection under test")
    expect(rc == 0 and "INTEGRITY-ACCEPTED def:A" in out, f"knob-twin s2: def:A accept (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect("INTEGRITY case:A" not in out, f"knob-twin s2: closed (rc={rc}, out={out!r})")

    # s9: the accepted exemption re-opens when the RA record later turns fail
    _kt_ra(repo, task, "t.py::x", outcome="fail")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --deselect" in out, f"knob-twin s9: reopened (rc={rc}, out={out!r})")

    repo, task = _kt_setup(dsel, a_ra="RA-1", sel=True)  # s3: RA record fail
    _kt_ra(repo, task, "t.py::x", outcome="fail")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --deselect" in out, f"knob-twin s3: fail RA (rc={rc}, out={out!r})")

    repo, task = _kt_setup(dsel, a_ra="RA-1", sel=True)  # s4: RA cmd lacks the base sha
    _kt_ra(repo, task, "t.py::x", with_base=False)
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --deselect" in out, f"knob-twin s4: no base sha (rc={rc}, out={out!r})")

    repo, task = _kt_setup(dsel, a_ra="RA-1", sel=True)  # s5: RA class environment
    _kt_ra(repo, task, "t.py::x", cls="environment")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --deselect" in out, f"knob-twin s5: environment RA (rc={rc}, out={out!r})")

    repo, task = _kt_setup("test -f flag.txt --prefill-chunk-size 512 --deselect=t.py::x", a_ra="RA-1", sel=True)  # s6: other knob stays
    _kt_ra(repo, task, "t.py::x")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --prefill-chunk-size" in out and "--deselect" not in out,
           f"knob-twin s6: other knob (rc={rc}, out={out!r})")

    repo, task = _kt_setup("test -f flag.txt --skip=t.py::x", a_ra="RA-1", a_server='{argv: ["--skip", "t.py::x"]}', sel=True)  # s7
    _kt_ra(repo, task, "t.py::x")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --skip" in out, f"knob-twin s7: server.argv (rc={rc}, out={out!r})")

    runner = "python .laiath/scripts/tests/_test_validation_status.py"
    repo, task = _kt_setup(f"{runner} --skip=wp3", a_ra="RA-1", sel=True)  # s8
    _kt_ra(repo, task, "wp3", wrap="_test_validation_status.py {v})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-SELECT-EXEMPT case:A --skip wp3 RA-1" in out, f"knob-twin s8: --skip=wp3 (rc={rc}, out={out!r})")

    def refused(cmd: str, value: str, wrap: str, label: str, *needles: str) -> None:
        r, t = _kt_setup(cmd, a_ra="RA-1", sel=True)
        _kt_ra(r, t, value, wrap=wrap)
        rc, out, _ = _brun(r, acc[0], str(t), *acc[1:])
        expect(rc == 6 and "REFUSED knob-added-needs-twin case:A" in out and all(n in out for n in needles),
               f"knob-twin {label}: refused (rc={rc}, out={out!r})")

    # U2: --deselect needs a whole token and a complete node id
    dn = ("--deselect", "selection --deselect", "complete node id")
    refused("test -f flag.txt --deselect=t.py", "t.py::x", "{v}", "s10", *dn)  # P6: a file prefix on a one-test proof
    refused(dsel, "t.py::x", "{v}_extra", "s11", *dn)
    refused(dsel, "t.py::x", "tests/{v}", "s11b", *dn)
    refused("test -f flag.txt --deselect=t.py::test_a", "t.py::test_a", "{v}", "s12", *dn)  # t.py also has test_ab
    refused("test -f flag.txt --deselect=nofile.py::x", "nofile.py::x", "{v}", "s12b", *dn)
    repo, task = _kt_setup("test -f flag.txt --deselect t.py::x", a_ra="RA-1", sel=True)  # s13: space form, quoted in the RA
    _kt_ra(repo, task, "t.py::x", wrap='(cd w && pytest "{v}")')
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-SELECT-EXEMPT case:A --deselect t.py::x RA-1" in out, f"knob-twin s13: space form (rc={rc}, out={out!r})")

    # U3: --skip only for this repo's suite runner, one exact suite name
    sn = ("selection --skip", "exact _test_validation_status.py suite name")
    refused(f"{runner} --skip=run", "run", "test_{v}_share", "s14", *sn)  # P6b: a substring of another name
    refused("cargo test -- --exact --skip run", "run", "{v})", "s15", *sn, "--exact")
    refused(f"{runner} --skip=nosuch", "nosuch", "{v})", "s16", *sn)
    refused(f"{runner} --skip=wp3,run", "wp3,run", "{v})", "s17", *sn)
    refused(f"{runner} --skip=wp3 --skip=run", "wp3", "{v})", "s18", *sn)  # run is not named
    repo, task = _kt_setup(f"{runner} --skip=wp3 --skip=run", a_ra="RA-1", sel=True)  # s18b: both named
    _kt_ra(repo, task, "wp3) run", wrap="{v})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-SELECT-EXEMPT case:A --skip wp3 RA-1" in out and "INTEGRITY-SELECT-EXEMPT case:A --skip run RA-1" in out,
           f"knob-twin s18b: two suites named (rc={rc}, out={out!r})")

    # U4: --ignore needs an existing file; -k stays a plain run.cmd change
    repo, task = _kt_setup("test -f flag.txt --ignore=t.py", a_ra="RA-1", sel=True)  # s19
    _kt_ra(repo, task, "t.py")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-SELECT-EXEMPT case:A --ignore t.py RA-1" in out, f"knob-twin s19: --ignore file (rc={rc}, out={out!r})")
    refused("test -f flag.txt --ignore=sub", "sub", "{v}", "s19b", "selection --ignore", "an existing file")  # a directory
    repo, task = _kt_setup("test -f flag.txt -k x", sel=True)  # s20
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A field-changed:run.cmd" in out
           and "INTEGRITY-SELECT-EXEMPT" not in out and "knob-added" not in out, f"knob-twin s20: -k (rc={rc}, out={out!r})")
    print("SUITE knob-twin select OK")


def test_knob_twin_driver_input() -> None:
    """DRIVER_INPUT_FLAGS rows x1-x6: a declared data-input flag of its own driver, valued by a deps path, is no knob."""
    acc = ["integrity", "--accept", "case:A", "--reason", "reviewed: driver input file added"]
    drv = "python workloads/modelenable/me_tierb.py"
    deps = '["ed.yaml"]'

    repo, task = _kt_setup(f"{drv} --expected-divergences ed.yaml", a_deps=deps)  # x1: exempt, accept not refused
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "knob-added" not in out and "INTEGRITY case:A field-changed:run.cmd" in out,
           f"knob-twin x1: no finding (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out and "REFUSED" not in out, f"knob-twin x1: accept (rc={rc}, out={out!r})")

    repo, task = _kt_setup("python other/driver.py --expected-divergences ed.yaml", a_deps=deps)  # x2: unlisted driver
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --expected-divergences" in out,
           f"knob-twin x2: unlisted driver (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"{drv} --expected-divergences ed.yaml")  # x3: value not in deps
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --expected-divergences" in out, f"knob-twin x3: value not in deps (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"echo --expected-divergences ed.yaml && {drv}", a_deps=deps)  # x4: another command segment
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --expected-divergences" in out, f"knob-twin x4: other segment (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"{drv} --expected-divergences ed.yaml --deselect=t.py::x", a_deps=deps, sel=True)  # x5: --deselect stays
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --deselect" in out and "--expected-divergences" not in out,
           f"knob-twin x5: --deselect still a knob (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"{drv} --no-mtp --expected-divergences ed.yaml", a_deps=deps)  # x6: other driver flag stays
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --no-mtp" in out and "knob-added --expected-divergences" not in out,
           f"knob-twin x6: --no-mtp stays (rc={rc}, out={out!r})")

    drv2 = "python3 workloads/modelenable/me_2b.py"
    fdeps = '["fx.json"]'
    repo, task = _kt_setup(f"{drv2} --bc-ids fx.json", a_deps=fdeps)  # x7: me_2b --bc-ids exempt
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "knob-added" not in out, f"knob-twin x7: no finding (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out and "REFUSED" not in out, f"knob-twin x7: accept (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"{drv2} --bc-ids fx.json")  # x8: value not in deps
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --bc-ids" in out, f"knob-twin x8: value not in deps (rc={rc}, out={out!r})")

    repo, task = _kt_setup("python workloads/modelenable/me_tierb.py --bc-ids fx.json", a_deps=fdeps)  # x9: other driver
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "knob-added --bc-ids" in out, f"knob-twin x9: other driver (rc={rc}, out={out!r})")

    repo, task = _kt_setup(f"{drv2} --env-allow X --bc-ids fx.json", a_deps=fdeps)  # x10: env knob still needs twin
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --env-allow" in out and "--bc-ids" not in out,
           f"knob-twin x10: env knob needs twin (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out, f"knob-twin x10: accept with twin (rc={rc}, out={out!r})")
    drv3 = "python3 .laiath/tasks/12-25-muse-glimmer-b70-enable-s1-quality/scenarios/mg_replay.py"
    rdeps = '["a.json", "b.json"]'
    repo, task = _kt_setup(f"{drv3} --replay a.json --manifest b.json --gguf g --out o", a_deps=rdeps)  # x11: replay inputs exempt
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "knob-added --replay" not in out and "knob-added --manifest" not in out and "knob-added --gguf" in out,
           f"knob-twin x11: replay inputs exempt, --gguf stays (rc={rc}, out={out!r})")
    repo, task = _kt_setup(f"{drv3} --replay a.json --manifest b.json", a_deps='["a.json"]')  # x11b: manifest not in deps
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "knob-added --manifest" in out and "knob-added --replay" not in out,
           f"knob-twin x11b: --manifest outside deps stays a knob (rc={rc}, out={out!r})")
    print("SUITE knob-twin driver-input OK")


def _kt_logs(task: Path, argvs: list) -> None:
    """One run record of case A per entry of `argvs`; each log carries one `SERVER_ARGV <argv>` line ('' = no such line)."""
    with (task / "validation-runs.jsonl").open("a", encoding="utf-8") as f:
        for i, argv in enumerate(argvs):
            lp = task / f"A-run{i}.log"
            lp.write_text((f"SERVER_ARGV {argv}\n" if argv else "") + "OK\n", encoding="utf-8")
            f.write(json.dumps({"case": "A", "outcome": "PASS", "timestamp": f"2020-02-0{i + 1}T00:00:00+00:00",
                                "artifact": str(lp)}) + "\n")


def test_knob_twin_logged() -> None:
    """WP-TWIN: a server.argv flag present (same name and value) in EVERY logged SERVER_ARGV is no knob-added item."""
    acc = ["integrity", "--accept", "case:A", "--reason", "reviewed: launcher flag already in every logged argv"]
    srv = '{argv: ["--default-thinking", "off"]}'
    refused = "REFUSED knob-added-needs-twin case:A --default-thinking"

    repo, task = _kt_setup("test -f flag.txt", a_server=srv)  # a: flag in every log
    _kt_logs(task, ["--gguf m.gguf --default-thinking off", "--default-thinking off --port 1"])
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A field-changed:server.argv" in out,
           f"knob-twin-logged a: item stays open until accepted (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out, f"knob-twin-logged a: accept ok without twin (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect("INTEGRITY case:A knob-added" not in out, f"knob-twin-logged a: no open knob-added after accept (rc={rc}, out={out!r})")

    repo, task = _kt_setup("test -f flag.txt", a_server=srv)  # b: flag missing from one log
    _kt_logs(task, ["--default-thinking off", "--gguf m.gguf"])
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --default-thinking" in out, f"knob-twin-logged b: finding (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged b: refused (rc={rc}, out={out!r})")

    repo, task = _kt_setup("test -f flag.txt", a_server=srv)  # b2: same flag, other value in one log
    _kt_logs(task, ["--default-thinking off", "--default-thinking on"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged b2: value differs (rc={rc}, out={out!r})")

    repo, task = _kt_setup("test -f flag.txt", a_server=srv)  # c: no logged run
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged c: no logged run (rc={rc}, out={out!r})")
    repo, task = _kt_setup("test -f flag.txt", a_server=srv)  # c2: runs without a SERVER_ARGV line
    _kt_logs(task, [""])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged c2: no SERVER_ARGV (rc={rc}, out={out!r})")

    # d1-d5: a flag the case's own driver sets per server, with per-server values (a driver that starts two servers).
    def drv_setup(cmd: str, src: str) -> tuple:
        repo, task = _kt_setup(cmd, a_server=srv)
        (repo / "drv.py").write_text(src, encoding="utf-8")
        return repo, task

    lit = 'argv += ["--default-thinking", v]\n'
    repo, task = drv_setup("python3 drv.py", lit)  # d1: driver literal, every log, declared value in one -> no twin
    _kt_logs(task, ["--default-thinking off", "--default-thinking on"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out and "REFUSED" not in out,
           f"knob-twin-logged d1: driver-set per-server flag (rc={rc}, out={out!r})")
    repo, task = drv_setup("python3 drv.py", "argv = []\n")  # d2: driver does not hold the flag
    _kt_logs(task, ["--default-thinking off", "--default-thinking on"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged d2: no driver literal (rc={rc}, out={out!r})")
    repo, task = drv_setup("python3 drv.py --default-thinking off", lit)  # d3: run.cmd passes it
    _kt_logs(task, ["--default-thinking off", "--default-thinking on"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged d3: run.cmd passes the flag (rc={rc}, out={out!r})")
    repo, task = drv_setup("python3 drv.py", lit)  # d4: missing from one logged line
    _kt_logs(task, ["--default-thinking off", "--gguf m.gguf"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged d4: not in every log (rc={rc}, out={out!r})")
    repo, task = drv_setup("python3 drv.py", lit)  # d5: no logged line carries the declared value
    _kt_logs(task, ["--default-thinking on", "--default-thinking auto"])
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and refused in out, f"knob-twin-logged d5: declared value never logged (rc={rc}, out={out!r})")
    print("SUITE knob-twin logged OK")


def test_knob_twin() -> None:
    acc = ["integrity", "--accept", "case:A", "--reason", "reviewed: knob added, twin shows default"]
    knob = "test -f flag.txt --prefill-chunk-size 512"

    repo, task = _kt_setup(knob)
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added --prefill-chunk-size" in out, f"knob-twin: finding (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 6 and "REFUSED knob-added-needs-twin case:A --prefill-chunk-size" in out, f"knob-twin: no twin (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "Z")
    expect(rc == 6 and "REFUSED twin-invalid" in out, f"knob-twin: missing twin (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "A")
    expect(rc == 6 and "REFUSED twin-invalid" in out, f"knob-twin: self twin (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out, f"knob-twin: valid twin (rc={rc}, out={out!r})")
    recs = [r for r in _jl(task / _vs_module().INTEGRITY_FILE) if r.get("key") == "case:A"]
    expect(recs and recs[-1].get("twin") == "B", f"knob-twin: record carries twin ({recs})")
    rc, out, _ = _brun(repo, "integrity", str(task), "--accept", "def:A", "--reason", "reviewed: run cmd edit is the knob under test")
    expect(rc == 0 and "INTEGRITY-ACCEPTED def:A" in out, f"knob-twin: def:A accept (rc={rc}, out={out!r})")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 0 and "INTEGRITY case:A" not in out, f"knob-twin: closed (rc={rc}, out={out!r})")

    repo, task = _kt_setup(knob, b_cmd=knob)
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 6 and "REFUSED twin-invalid" in out and "carries" in out, f"knob-twin: twin carries knob (rc={rc}, out={out!r})")

    repo, task = _kt_setup(knob, b_pat="OTHER")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 6 and "shares no evidence_required pattern" in out, f"knob-twin: no shared pattern (rc={rc}, out={out!r})")

    repo, task = _kt_setup(knob, b_outcome="FAIL")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 6 and "not PASS" in out, f"knob-twin: twin not PASS (rc={rc}, out={out!r})")
    repo, task = _kt_setup(knob, b_outcome="")
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:], "--twin", "B")
    expect(rc == 6 and "not PASS" in out, f"knob-twin: twin no record (rc={rc}, out={out!r})")

    # pre-existing twin-less accept of a knob-added case stays open
    repo, task = _kt_setup(knob)
    vs = _vs_module()
    sha = vs._case_sha(next(c for c in vs._load_testset(task)["cases"] if c["id"] == "A"))
    with (task / _vs_module().INTEGRITY_FILE).open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": "case:A", "sha": sha, "reason": "old accept without twin", "ts": "2020-01-03T00:00:00+00:00"}) + "\n")
    rc, out, _ = _brun(repo, "integrity", str(task))
    expect(rc == 3 and "INTEGRITY case:A knob-added" in out, f"knob-twin: twin-less accept stays open (rc={rc}, out={out!r})")

    # non-knob accept unchanged
    repo, task = _kt_setup("test -f flag.txt")
    _testset_with_cases(task, _KT_CASE.format(cid="A", cmd="test -f flag.txt", pat="OK").replace('pass: "exit 0"', 'pass: "exit 0 loosened"')
                        + _KT_CASE.format(cid="B", cmd="test -f flag.txt", pat="OK"))
    rc, out, _ = _brun(repo, acc[0], str(task), *acc[1:])
    expect(rc == 0 and "INTEGRITY-ACCEPTED case:A" in out, f"knob-twin: non-knob accept unchanged (rc={rc}, out={out!r})")
    test_knob_twin_select()
    test_knob_twin_driver_input()
    test_knob_twin_logged()
    print("SUITE knob-twin OK")


def test_redteam_complete() -> None:
    repo = _init_repo()
    cats = ("transition", "rollback", "accounting", "reentrancy", "back-compat", "default-config", "cross-scope", "tolerance",
            "assumption", "config-matrix", "scope")

    def mk(name: str, body: str, plan: str | None = None, check: str | None = None) -> Path:
        d = repo / ".laiath" / "tasks" / name
        d.mkdir(parents=True)
        (d / "testset-redteam.md").write_text(body, encoding="utf-8")
        if plan is not None:
            (d / "plan.md").write_text(plan, encoding="utf-8")
        if check is not None:
            (d / "check-findings.md").write_text(check, encoding="utf-8")
        return d

    full = "".join(f"OK {c}\n" for c in cats)
    no_cm = "".join(f"OK {c}\n" for c in cats if c != "config-matrix")

    d = mk("rc-missing", no_cm)
    rc, out, _ = _run(repo, "redteam", str(d))
    expect(rc == 0 and "REDTEAM-INCOMPLETE cat:config-matrix" in out and out.count("REDTEAM-INCOMPLETE") == 1,
           f"redteam-complete: missing category (rc={rc}, out={out!r})")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "check")
    expect(rc == 3 and "RT-OPEN cat:config-matrix check" in out and "RT-VERIFY open=1" in out,
           f"redteam-complete: verify open (rc={rc}, out={out!r})")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "plan")
    expect(rc == 0 and "cat:" not in out, f"redteam-complete: --only plan unaffected (rc={rc}, out={out!r})")
    (d / "check-findings.md").write_text("RT-CLEARED cat:config-matrix n/a: no engine config in scope\n", encoding="utf-8")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "check")
    expect(rc == 0 and "RT-VERIFY open=0" in out, f"redteam-complete: RT-CLEARED closes (rc={rc}, out={out!r})")
    (d / "check-findings.md").write_text("FINDING HIGH cat:config-matrix no TQ row\n", encoding="utf-8")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "check")
    expect(rc == 0, f"redteam-complete: FINDING closes (rc={rc}, out={out!r})")

    d = mk("rc-assume", no_cm.replace("OK assumption\n", "")
           + "ASSUMPTION RT-A1 c | evidence: a.rs:1 | UNVERIFIED\nOK config-matrix\n")
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE" not in out, f"redteam-complete: ASSUMPTION satisfies assumption (out={out!r})")

    d = mk("rc-demand", no_cm + "DEMAND config-matrix HIGH RT-C1 | TQ missing\n")
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE" not in out, f"redteam-complete: DEMAND satisfies (out={out!r})")

    scope_json = json.dumps({"components": [
        {"id": "C1", "decision": "include", "deliverables": [{"id": "D1", "what": "t"}]},
        {"id": "C3", "decision": "exclude"}]})
    d = mk("rc-scope", full)
    (d / "scope").mkdir()
    (d / "scope" / "scope.json").write_text(scope_json, encoding="utf-8")
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE scope:C3" in out and "scope:C1" not in out and "scope:D1" in out,
           f"redteam-complete: exclude component unchallenged (out={out!r})")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "check")
    expect(rc == 3 and "RT-OPEN scope:C3 check" in out, f"redteam-complete: scope verify open (rc={rc}, out={out!r})")
    (d / "testset-redteam.md").write_text(
        full + "DEMAND scope HIGH RT-S3 | C3 exclude is unjustified\nDEMAND scope HIGH RT-S4 | D1 is vague\n", encoding="utf-8")
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE" not in out, f"redteam-complete: challenged exclude (out={out!r})")

    plan = "# Plan\n"
    d = mk("rc-legacy", full, plan)
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE" not in out, f"redteam-complete: no scope.json -> no scope ids (out={out!r})")

    d = mk("rc-complete", full + "DEMAND back-compat HIGH RT-B1 | x\n")
    rc, out, _ = _run(repo, "redteam", str(d))
    expect(rc == 0 and "REDTEAM-INCOMPLETE" not in out and "RT-SPLIT dispose=1 checklist=0" in out,
           f"redteam-complete: complete file unchanged (rc={rc}, out={out!r})")
    rc, out, _ = _run(repo, "redteam", str(d), "--verify", "--only", "check")
    expect(rc == 0 and "RT-VERIFY open=0" in out, f"redteam-complete: complete verify (rc={rc}, out={out!r})")

    d = mk("rc-failed", "REDTEAM-FAILED timeout\n", plan)
    rc, out, _ = _run(repo, "redteam", str(d))
    expect("REDTEAM-INCOMPLETE" not in out, f"redteam-complete: REDTEAM-FAILED (out={out!r})")

    # status/summary lint sees the red-team file like `lint` does (reserve_rt released once it exists)
    vs = _vs_module()
    ts = {"budget": {"max_cases": 2, "reserve_rt": 1},
          "cases": [{"id": c, "cmd": "true", "tier": "smoke", "est_min": 1} for c in ("A", "B")]}
    for name, has_rt in (("rc-budget-rt", True), ("rc-budget-nort", False)):
        d = repo / ".laiath" / "tasks" / name
        d.mkdir(parents=True)
        if has_rt:
            (d / "testset-redteam.md").write_text(full, encoding="utf-8")
        rules = [e["rule"] for e in vs._compute_status(d, repo, ts, credit_pending=False)["lint_errors"]]
        expect(("testset-over-budget" in rules) != has_rt, f"redteam-complete: status budget lint rt={has_rt} ({rules})")
    print("SUITE redteam-complete OK")


def test_redteam_verify_fails_on_unreviewed_level2_addition() -> None:
    """Row redteam-reviewed (R1-rework-12): `redteam --verify --only plan` compares the cases and WP briefs of the task with the
    REVIEWED-CASES / REVIEWED-WPS lines of the red-team files; an addition plan made after red-team ran is `RT-OPEN NEW`."""
    repo = _init_repo()
    cats = ("transition", "rollback", "accounting", "reentrancy", "back-compat", "default-config", "cross-scope", "tolerance",
            "assumption", "config-matrix", "scope")
    full = "".join(f"OK {c}\n" for c in cats)
    cases = "".join(_CASE_WITH_CMD_TMPL.format(cid=c, cmd="echo hi", evidence="") for c in ("V01", "V02", "C9"))

    def mk(name: str, rt_body: str | None, created: str = "2026-11-10T00:00:00Z") -> Path:
        d = repo / ".laiath" / "tasks" / name
        d.mkdir(parents=True)
        _testset_with_cases(d, cases)
        (d / "wp").mkdir()
        for w in ("WP1", "WP2"):
            (d / "wp" / f"{w}.md").write_text(f"# {w}\n", encoding="utf-8")
        (d / "task.json").write_text(json.dumps({"createdTs": created}), encoding="utf-8")
        if rt_body is not None:
            (d / "testset-redteam.md").write_text(rt_body, encoding="utf-8")
        return d

    def verify(d: Path) -> tuple[int, str, str]:
        return _run(repo, "redteam", str(d), "--verify", "--only", "plan")

    # a reviewed set that lacks case C9 and brief WP2: both are open, named for red-team
    d = mk("rr-new", full + "REVIEWED-CASES: V01 V02\nREVIEWED-WPS: WP1\n")
    rc, out, err = verify(d)
    expect(rc == 3 and "RT-OPEN NEW C9 red-team" in out and "RT-OPEN NEW WP2 red-team" in out
           and "RT-OPEN NEW V01" not in out and "RT-OPEN NEW WP1" not in out and "RT-VERIFY open=2" in out,
           f"redteam-reviewed: additions are open (rc={rc}, out={out!r}, err={err[-200:]!r})")
    # a delta red-team file with its own reviewed lines clears them
    (d / "testset-redteam-delta.md").write_text(full + "REVIEWED-CASES: C9\nREVIEWED-WPS: WP2\n", encoding="utf-8")
    rc, out, err = verify(d)
    expect(rc == 0 and "RT-OPEN" not in out and "RT-VERIFY open=0" in out,
           f"redteam-reviewed: a delta file clears (rc={rc}, out={out!r})")
    print("reviewed_additions_open")
    # a task created after the change date with a red-team file and no reviewed set is open; an older task passes
    d = mk("rr-none-new", full)
    rc, out, err = verify(d)
    expect(rc == 3 and "RT-OPEN REVIEWED-SET" in out, f"redteam-reviewed: new task without a set (rc={rc}, out={out!r})")
    d = mk("rr-none-old", full, created="2026-01-01T00:00:00Z")
    rc, out, err = verify(d)
    expect(rc == 0 and "RT-OPEN" not in out, f"redteam-reviewed: older task passes (rc={rc}, out={out!r})")
    # no red-team file, or REDTEAM-FAILED: nothing to compare
    d = mk("rr-nofile", None)
    rc, out, err = verify(d)
    expect(rc == 0 and "RT-OPEN" not in out, f"redteam-reviewed: no red-team file (rc={rc}, out={out!r})")
    d = mk("rr-failed", "REDTEAM-FAILED could not finish the review\n")
    rc, out, err = verify(d)
    expect(rc == 0 and "RT-OPEN NEW" not in out and "REVIEWED-SET" not in out, f"redteam-reviewed: failed (rc={rc}, out={out!r})")
    print("SUITE redteam-reviewed OK")


_HR_B1 = "11111111-2222-3333-4444-555555555555"
_HR_B2 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
_HR_SUDO = ("{ts} labbox-b sudo[4242]:      usr : TTY=pts/3 ; PWD=/home/user/laiath-val-container-work ; "
            "USER=root ; COMMAND={cmd}")
_HR_LAST74 = "usr      pts/3        <ip-6>    Sat Oct 18 {hh}:30:12 2026 - crash                    (00:17)"


def _hr_setup(recover: str = "fail", ncases: int = 1) -> tuple:
    """target_down's fake box with a boot-aware status and recover (control files in <repo>/ctl):
    down -> `TARGET <content> uptime_s=51` and the sync fails; boot -> `BOOT id=<content>`; boot_ev -> raw lines."""
    repo, task, ctl, env = _td_setup(ncases, recover=recover)
    sc = repo / "scripts"
    env["LAIATH_GPU_STATUS"] = _write_script(
        sc / "status.sh",
        '#!/bin/bash\n'
        'echo status >> "$CTL/status.log"\n'
        '[ -f "$CTL/boot" ] && echo "BOOT id=$(cat "$CTL/boot")"\n'
        '[ -f "$CTL/boot_ev" ] && cat "$CTL/boot_ev"\n'
        'if [ -f "$CTL/down" ]; then echo "TARGET $(cat "$CTL/down") uptime_s=51"; '
        'else echo "TARGET ok uptime_s=1000"; fi\n')
    env["LAIATH_GPU_RECOVER"] = _write_script(
        sc / "recover.sh",
        '#!/bin/bash\n'
        'echo call >> "$CTL/recover.log"\n'
        'case "$(cat "$CTL/recover_mode")" in\n'
        '  fail_set_boot) echo ' + _HR_B2 + ' > "$CTL/boot"; echo "ENSURE fail host-unreachable"; exit 1;;\n'
        '  rebooted) echo "BOOT id=' + _HR_B2 + '"; echo "ENSURE fail host-rebooted"; exit 1;;\n'
        '  set_abort) printf \'{"state":"abort","kind":"host-rebooted","abort_reason":"host-rebooted"}\' > "$TASKDIR/infra.json"; '
        'echo "ENSURE fail host-unreachable"; exit 1;;\n'
        '  *) echo "ENSURE fail host-unreachable"; exit 1;;\n'
        'esac\n')
    env["TASKDIR"] = task.as_posix()
    env["LAIATH_GPU_BOOT_ID"] = _HR_B1
    return repo, task, ctl, env


def _hr_ev(ctl: Path, lines: list[str]) -> None:
    (ctl / "boot_ev").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_host_rebooted() -> None:
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402

    saved_env = os.environ.pop("LAIATH_GPU_BOOT_ID", None)
    try:
        _test_host_rebooted(vs)
    finally:
        if saved_env is not None:
            os.environ["LAIATH_GPU_BOOT_ID"] = saved_env
    print("SUITE host_rebooted OK")


def _test_host_rebooted(vs) -> None:
    # parse_boot_lines
    txt = (f"junk\nBOOT id={_HR_B1}\nBOOT_EV journal a b c\nBOOT_EV last usr pts/3\nBOOT_EV error denied x\n"
           "BOOT_EV bogus q\nBOOT id=zzz\n xBOOT id=" + _HR_B2 + "\nTARGET ok\n")
    bid, evs = vs._parse_boot(txt)
    expect(bid == _HR_B1 and evs == [("journal", "a b c"), ("last", "usr pts/3"), ("error", "denied x")],
           f"host_rebooted: parse_boot_lines ({bid}, {evs})")
    expect(vs._parse_boot("") == (None, []) and vs._parse_boot("TARGET ok")[0] is None, "host_rebooted: parse_boot_lines empty")
    expect(vs._parse_target_line(txt + "TARGET ok uptime_s=3") == ("ok", 3, ""), "host_rebooted: parse_target_line 3-tuple kept")

    # reboot_by_journal_last (acceptance fixture)
    sudo = _HR_SUDO.format(ts="2026-10-18T01:47:07+0000", cmd="/usr/bin/systemctl reboot")
    got = vs._reboot_by([("journal", sudo), ("last", _HR_LAST74.format(hh="01"))])
    want = {"user": "usr", "from": "<ip-6>", "at": "2026-10-18T01:47:07Z", "tty": "pts/3", "basis": "journal+last"}
    expect(all(got.get(k) == v for k, v in want.items()), f"host_rebooted: reboot_by_journal_last ({got})")

    # reboot_by_matches_tty
    for other in ("usr      pts/9        <ip-6>    Sat Oct 18 01:30:12 2026 - crash   (00:17)",
                  "alice    pts/3        <ip-5>    Sat Oct 18 01:30:12 2026 - crash   (00:17)"):
        got = vs._reboot_by([("journal", sudo), ("last", other)])
        expect(got["user"] == "usr" and got["from"] is None and got["basis"] == "journal",
               f"host_rebooted: reboot_by_matches_tty {other[:12]} ({got})")

    # reboot_by_ts_forms (RT-04, RT-A1)
    for ts, hh in (("2026-10-18T01:47:07+0000", "01"), ("2026-10-18T01:47:07+00:00", "01"),
                   ("2026-10-18T09:47:07+0800", "09"), ("2026-10-18T09:47:07+08:00", "09"),
                   ("2026-10-18T01:47:07Z", "01"), ("2026-10-17T20:47:07.123456-0500", "20")):
        got = vs._reboot_by([("journal", _HR_SUDO.format(ts=ts, cmd="/usr/bin/systemctl reboot")),
                             ("last", _HR_LAST74.format(hh=hh).replace("Oct 18", "Oct 17" if hh == "20" else "Oct 18"))])
        expect(got.get("at") == "2026-10-18T01:47:07Z" and got.get("basis") == "journal+last",
               f"host_rebooted: reboot_by_ts_forms {ts} ({got})")
    got = vs._reboot_by([("journal", _HR_SUDO.format(ts="garbage", cmd="/usr/sbin/reboot"))])
    expect(got.get("user") == "usr" and got["at"] is None and got["from"] is None, f"host_rebooted: reboot_by bad ts -> at null ({got})")

    # reboot_by_command_filter (RT-04)
    kill = _HR_SUDO.format(ts="2026-10-18T01:46:46+0000", cmd="/usr/bin/kill 184390")
    for cmd in ("/usr/sbin/reboot", "shutdown -r now", "/usr/bin/systemctl poweroff", "systemctl --force reboot"):
        got = vs._reboot_by([("journal", kill), ("journal", _HR_SUDO.format(ts="2026-10-18T01:47:07+0000", cmd=cmd))])
        expect(got.get("command") == cmd and got["at"] == "2026-10-18T01:47:07Z", f"host_rebooted: reboot_by_command_filter {cmd} ({got})")
    got = vs._reboot_by([("journal", kill)])
    expect("unreadable" in got, f"host_rebooted: reboot_by_command_filter kill never picked ({got})")
    got = vs._reboot_by([("journal", _HR_SUDO.format(ts="2026-10-18T01:47:07+0000", cmd="/usr/bin/systemctl status ssh"))])
    expect("unreadable" in got, f"host_rebooted: reboot_by_command_filter systemctl status not picked ({got})")

    # reboot_by_shared_account_tty_reuse (RT-05)
    old_lines = [
        "usr      pts/3        <ip-7>    Sat Oct 18 01:55:00 2026   still logged in",
        "usr      pts/3        <ip-6>    Sat Oct 18 01:30:12 2026 - crash                    (00:17)",
        "usr      pts/3        <ip-3>    Fri Oct 17 10:00:00 2026 - Fri Oct 17 11:00:00 2026  (01:00)",
        "usr      pts/3        <ip-4>    Thu Oct 16 10:00:00 2026 - crash                    (01:00)",
    ]
    got = vs._reboot_by([("journal", sudo)] + [("last", l) for l in old_lines])
    expect(got["from"] == "<ip-6>" and got["basis"] == "journal+last", f"host_rebooted: tty_reuse covering session ({got})")
    got = vs._reboot_by([("journal", sudo)] + [("last", l) for l in (old_lines[0], old_lines[2], old_lines[3].replace("crash", "Thu Oct 16 11:00:00 2026"))])
    expect(got["from"] is None and got["basis"] == "journal", f"host_rebooted: tty_reuse no covering session ({got})")

    # reboot_by_logind_only / unreadable
    got = vs._reboot_by([("journal", "2026-10-18T01:47:09+0000 labbox-b systemd-logind[812]: System is rebooting.")])
    expect(got["basis"] == "logind" and got["at"] == "2026-10-18T01:47:09Z" and got["user"] is None and got["from"] is None,
           f"host_rebooted: reboot_by_logind_only ({got})")
    expect(vs._reboot_by([("error", "journalctl: permission denied")]) == {"unreadable": "journalctl: permission denied"},
           "host_rebooted: reboot_by_unreadable error")
    two = "BOOT id=" + _HR_B1 + "\nBOOT_EV error journal: denied\nBOOT_EV error last: no wtmp\nTARGET ok\n"
    got = vs._reboot_by(vs._parse_boot(two)[1])
    expect(got == {"unreadable": "journal: denied; last: no wtmp"}, f"host_rebooted: reboot_by two error lines ({got})")
    got = vs._reboot_by(vs._parse_boot("BOOT_EV error last: no wtmp\nBOOT_EV journal " + sudo + "\n")[1])
    expect(got["user"] == "usr" and got["from"] is None and got["basis"] == "journal", f"host_rebooted: reboot_by error + journal ({got})")
    expect("unreadable" in vs._reboot_by([]) and "unreadable" in vs._reboot_by(None), "host_rebooted: reboot_by_unreadable none")

    # gate_boot_changed_aborts: sync fails, status shows a new boot id + container-exited
    repo, task, ctl, env = _hr_setup()
    (ctl / "down").write_text("container-exited", encoding="utf-8")
    (ctl / "boot").write_text(_HR_B2, encoding="utf-8")
    _hr_ev(ctl, ["BOOT_EV journal " + sudo, "BOOT_EV last " + _HR_LAST74.format(hh="01")])
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    lines = out.strip().splitlines()
    inf = _td_infra(task)
    expect(rc == 8 and not (ctl / "recover.log").exists(), f"host_rebooted: gate_boot_changed rc 8, no RECOVER (rc={rc}, out={out!r}, err={err!r})")
    i_hr = next((i for i, l in enumerate(lines) if l.startswith("INFRA host-rebooted boot=11111111->aaaaaaaa by=usr from=<ip-6> at=2026-10-18T01:47:07Z")), -1)
    expect(i_hr >= 0 and lines[-1].startswith("INFRA-ABORT host-rebooted") and i_hr < len(lines) - 1
           and lines[-1].endswith("boot=11111111->aaaaaaaa by=usr from=<ip-6> at=2026-10-18T01:47:07Z"),
           f"host_rebooted: gate_boot_changed lines ({lines})")
    for k in ("state", "kind", "abort_reason", "detail", "boot_id", "boot_id_baseline", "host_uptime_s", "reboot_by",
              "detected_at", "since", "consecutive_failures", "log"):
        expect(k in inf, f"host_rebooted: atomic_fields key {k}")
    expect(inf["state"] == "abort" and inf["kind"] == "host-rebooted" and inf["abort_reason"] == "host-rebooted"
           and inf["detail"] == "boot 11111111 -> aaaaaaaa" and inf["boot_id"] == _HR_B2 and inf["boot_id_baseline"] == _HR_B1
           and inf["host_uptime_s"] == 51 and inf["reboot_by"]["user"] == "usr" and inf["detected_at"].endswith("Z")
           and (task / inf["log"]).is_file(), f"host_rebooted: atomic_fields values ({inf})")
    expect(not list(task.glob("infra.json.*.tmp")), "host_rebooted: atomic_fields no tmp left")

    # abort_refuses_later
    nruns = len(_td_runs(task))
    for args in (("probe", str(task)), ("run", str(task), "T1")):
        rc, out, err = _run(repo, *args, env_extra=env)
        expect(rc == 8 and out.strip().startswith("INFRA-ABORT host-rebooted"), f"host_rebooted: abort_refuses {args[0]} (rc={rc}, out={out!r})")
    expect(len(_td_runs(task)) == nruns and not (ctl / "recover.log").exists(), "host_rebooted: abort_refuses no record, no RECOVER")

    # same_boot_keeps_recover / no_baseline_keeps_recover (unset, non-uuid) / unreachable_no_boot_keeps_recover
    for label, benv, boot in (("same_boot", {}, _HR_B1), ("env_unset", {"LAIATH_GPU_BOOT_ID": ""}, _HR_B2),
                              ("env_not_uuid", {"LAIATH_GPU_BOOT_ID": "not-a-uuid"}, _HR_B2),
                              ("no_boot_line", {}, None)):
        repo, task, ctl, env = _hr_setup()
        (ctl / "down").write_text("host-unreachable" if boot is None else "container-exited", encoding="utf-8")
        if boot:
            (ctl / "boot").write_text(boot, encoding="utf-8")
        rc, out, err = _run(repo, "probe", str(task), env_extra={**env, **benv})
        inf = _td_infra(task)
        expect(rc == 8 and inf["abort_reason"] == "recover-exhausted" and len(_td_lines(ctl / "recover.log")) == 2
               and "host-rebooted" not in out, f"host_rebooted: {label} keeps today's recover (rc={rc}, out={out!r}, infra={inf})")

    # sync_ok_no_status_call
    repo, task, ctl, env = _hr_setup()
    (ctl / "boot").write_text(_HR_B2, encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
    expect(rc == 0 and "T1 PASS" in out and not (ctl / "status.log").exists(),
           f"host_rebooted: sync_ok_no_status_call (rc={rc}, out={out!r}, err={err!r})")

    # recover_loop_boot_changed_aborts: first status has no BOOT line; after one ENSURE fail the new id shows
    repo, task, ctl, env = _hr_setup(recover="fail_set_boot")
    (ctl / "down").write_text("host-unreachable", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    inf = _td_infra(task)
    expect(rc == 8 and len(_td_lines(ctl / "recover.log")) == 1 and inf["kind"] == "host-rebooted" and inf["boot_id"] == _HR_B2,
           f"host_rebooted: recover_loop_boot_changed (rc={rc}, out={out!r}, infra={inf})")

    # ensure_rebooted_aborts (RT-08), also with RECOVER_MAX=1
    for mx in ({}, {"LAIATH_GPU_RECOVER_MAX": "1"}):
        repo, task, ctl, env = _hr_setup(recover="rebooted")
        (ctl / "down").write_text("host-unreachable", encoding="utf-8")
        (ctl / "boot_ev").write_text("BOOT_EV error no journal access\n", encoding="utf-8")
        rc, out, err = _run(repo, "probe", str(task), env_extra={**env, **mx})
        inf = _td_infra(task)
        lines = out.strip().splitlines()
        expect(rc == 8 and len(_td_lines(ctl / "recover.log")) == 1 and inf["kind"] == inf["abort_reason"] == "host-rebooted"
               and inf["boot_id"] == _HR_B2, f"host_rebooted: ensure_rebooted_aborts {mx} (rc={rc}, out={out!r}, infra={inf})")
        i_hr = next((i for i, l in enumerate(lines) if l.startswith("INFRA host-rebooted")), -1)
        expect(0 <= i_hr < len(lines) - 1 and lines[-1].startswith("INFRA-ABORT host-rebooted"), f"host_rebooted: ensure_rebooted order ({lines})")

    # ensure_rebooted_reread_fails (RT-09): the evidence status call prints no BOOT line
    repo, task, ctl, env = _hr_setup(recover="rebooted")
    (ctl / "down").write_text("host-unreachable", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    inf = _td_infra(task)
    expect(rc == 8 and inf["kind"] == "host-rebooted" and inf["boot_id"] == _HR_B2 and "unreadable" in inf["reboot_by"]
           and len(_td_lines(ctl / "recover.log")) == 1, f"host_rebooted: ensure_rebooted_reread_fails (rc={rc}, infra={inf})")

    # exec_fail_boot_changed_aborts / _target_ok (RT-01)
    for kind in ("container-exited", None):
        repo, task, ctl, env = _hr_setup()
        (ctl / "fail_T1").write_text("", encoding="utf-8")
        (ctl / "boot").write_text(_HR_B2, encoding="utf-8")
        if kind:
            (ctl / "down_after").write_text(kind, encoding="utf-8")
            # the sync passed (no `down` yet); the status of the failed exec must report the loss
            env["LAIATH_GPU_STATUS"] = _write_script(
                repo / "scripts" / "status2.sh",
                '#!/bin/bash\necho status >> "$CTL/status.log"\necho "BOOT id=$(cat "$CTL/boot")"\n'
                'echo "TARGET $(cat "$CTL/down_after") uptime_s=51"\n')
        rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
        recs = [(r["outcome"], r.get("inconclusive_reason")) for r in _td_runs(task)]
        expect(rc == 8 and recs == [("INCONCLUSIVE", "target-down")] and not (ctl / "recover.log").exists()
               and _td_infra(task)["kind"] == "host-rebooted" and len(_td_lines(ctl / "sync.log")) == 1
               and out.strip().splitlines()[-1].startswith("INFRA-ABORT host-rebooted"),
               f"host_rebooted: exec_fail_boot_changed[{kind}] (rc={rc}, recs={recs}, out={out!r}, err={err!r})")

    # concurrent_gate_abort_stops_loop (RT-10)
    repo, task, ctl, env = _hr_setup(recover="set_abort")
    (ctl / "down").write_text("host-unreachable", encoding="utf-8")
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    expect(rc == 8 and len(_td_lines(ctl / "recover.log")) == 1 and _td_infra(task)["state"] == "abort"
           and _td_infra(task)["kind"] == "host-rebooted", f"host_rebooted: concurrent_gate_abort_stops_loop (rc={rc}, out={out!r})")

    # incident_newtest18: replay of the prd Background (box rebooted by another user, DHCP changed, recovers failed)
    repo, task, ctl, env = _hr_setup(recover="fail_set_boot")
    (ctl / "down").write_text("host-unreachable", encoding="utf-8")
    _hr_ev(ctl, ["BOOT_EV journal " + sudo, "BOOT_EV last " + _HR_LAST74.format(hh="01")])
    rc, out, err = _run(repo, "probe", str(task), env_extra=env)
    inf = _td_infra(task)
    expect(rc == 8 and inf["kind"] == "host-rebooted" and len(_td_lines(ctl / "recover.log")) == 1
           and inf["reboot_by"]["from"] == "<ip-6>" and inf["reboot_by"]["user"] == "usr"
           and inf["abort_reason"] != "recover-exhausted", f"host_rebooted: incident_newtest18 (rc={rc}, out={out!r}, infra={inf})")


def _pcr_setup(heavy: tuple = ("H",), extra: list | None = None) -> tuple:
    """kp-task with smoke S + heavy full cases on one shared gitignored driver; every case run and committed.
    `extra` = [(cid, script, text, kind)] for cases with their own driver (kind heavy / full)."""
    repo = _init_repo()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "kp-task"
    ev = ('    deps: ["m.txt"]\n    replay: skip\n    replay_reason: "test fixture, no recorded log"\n'
          '    selftest: skip\n    selftest_reason: "test fixture, no selftest mode"')
    cases = [("S", "shared.sh", _KP_OK, "smoke")] + [(h, "shared.sh", _KP_OK, "heavy") for h in heavy] + list(extra or [])
    yaml = ""
    for cid, script, _t, kind in cases:
        cmd = f"bash .laiath/tasks/kp-task/scenarios/{script}"
        block = _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=ev + ("\n    cost: heavy" if kind == "heavy" else ""))
        if kind != "smoke":
            block = block.replace("tier: smoke", "tier: full")
        yaml += block
    _testset_with_cases(task, yaml)
    (task / "scenarios").mkdir()
    for _cid, script, text, _k in cases:
        (task / "scenarios" / script).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "setup")
    for cid, _s, _t, _k in cases:
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc in (0, 1) and "pending" not in out, f"pc setup run {cid} committed (rc={rc}, out={out!r}, err={err!r})")
    return repo, task


def _pcr_edit(task: Path, n: int, script: str = "shared.sh") -> None:
    _kp_edit(task, script, f"# v{n}\nexit 0\n")


def _pcr_accept(repo: Path, task: Path, cid: str, flag: bool = True) -> tuple:
    args = ["integrity", str(task), "--accept", f"driver:{cid}", "--reason", "reviewed: shared files only; path unchanged"]
    return _brun(repo, *args, *(["--path-unchanged"] if flag else []))


def _pcr_promote(repo: Path, task: Path, target: str = "S") -> tuple:
    rc, out, err = _run(repo, "run", str(task), target)
    expect(rc == 0, f"pc run {target} on the edited tree (rc={rc}, out={out!r}, err={err!r})")
    return _run(repo, "promote", str(task), "--target", target)


def _pcr_committed(repo: Path, task: Path) -> dict:
    _brun(repo, "build", str(task))
    return _flat_entries(_kp_status(task))


def _pcr_runs(task: Path, cid: str = "H") -> list:
    return [r for r in _jl(task / "validation-runs.jsonl") if r["case"] == cid]


def _pcr_working(repo: Path, task: Path) -> dict:
    vs = _vs_module()
    tset = vs._load_testset(task)
    return vs._entries_by_id(vs._verify_status(task, repo, tset, vs._snapshot(repo, vs._all_specs(tset))))


def _pcr_impact(repo: Path, task: Path, target: str) -> dict:
    rc, out, err = _run(repo, "impact", str(task), "--target", target)
    expect(rc == 0 and "IMPACT " in out, f"pc impact {target} (rc={rc}, out={out!r}, err={err!r})")
    return json.loads(out.split("IMPACT ", 1)[1].splitlines()[0])


def test_path_carry() -> None:
    row = lambda name: print(f"ROW path-carry:{name} OK")
    nint = lambda task: len(_jl(task / "testset-integrity.jsonl")) if (task / "testset-integrity.jsonl").is_file() else 0

    # carry-after-promote
    repo, task = _pcr_setup()
    before = _pcr_committed(repo, task)["H"]
    expect(before["state"] == "fresh" and before["last_outcome"] == "PASS", f"pc cap precondition ({before})")
    h0 = _pcr_runs(task)
    k0 = h0[-1]["drivers"]
    _pcr_edit(task, 2)
    rc, out, err = _pcr_promote(repo, task)
    expect(rc == 0 and "DEFERRED-PERF H" in out, f"pc cap promote defers H (rc={rc}, out={out!r}, err={err!r})")
    expect(_pcr_committed(repo, task)["H"]["state"] == "stale", "pc cap H stale before the accept")
    rc, out, err = _pcr_accept(repo, task, "H")
    expect(rc == 0 and "INTEGRITY-ACCEPTED driver:H" in out and "Wrote" in out, f"pc cap accept (rc={rc}, out={out!r}, err={err!r})")
    rec = _jl(task / "testset-integrity.jsonl")[-1]
    pu = rec.get("path_unchanged") or {}
    expect(pu.get("from") == k0 and pu.get("to") == rec["sha"] and rec["sha"] != k0 and pu.get("run_at") == h0[-1]["timestamp"],
           f"pc cap record field ({rec})")
    st = _kp_status(task)
    h = _flat_entries(st)["H"]
    expect(h["state"] == "fresh" and h["last_outcome"] == "PASS" and h["carried"]["run_at"] == h0[-1]["timestamp"]
           and h["fresh_pass_count"] == before["fresh_pass_count"] and st["summary"]["carried"] == ["H"]
           and st["summary"]["gate_ready"] is True and len(_pcr_runs(task)) == len(h0), f"pc cap on-disk status ({h}, {st['summary']})")
    row("carry-after-promote")

    # carry-before-promote
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    rc, out, err = _pcr_accept(repo, task, "H")
    expect(rc == 0, f"pc cbp accept (rc={rc}, err={err!r})")
    _run(repo, "run", str(task), "S")
    imp = _pcr_impact(repo, task, "S")
    expect("H" not in imp["affected"] and "H" not in imp["deferred"], f"pc cbp impact ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "S")
    expect(rc == 0 and "CARRIED-PASS H" in out and "DEFERRED-PERF" not in out, f"pc cbp promote (rc={rc}, out={out!r}, err={err!r})")
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "fresh" and h.get("carried"), f"pc cbp committed H ({h})")
    row("carry-before-promote")

    # drivers-declared: declaring `drivers:` on a recorded case keeps it fresh and the path-unchanged carry still works
    repo, task = _pcr_setup()
    before = _pcr_committed(repo, task)["H"]
    ts = task / "validation-testset.yaml"
    txt = ts.read_text(encoding="utf-8")
    ts.write_text(txt.replace("  - id: H\n", '  - id: H\n    drivers: ["shared.sh"]\n', 1), encoding="utf-8")
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "fresh" and not h["stale_reasons"], f"pc drv declared stays fresh ({h})")
    h0 = _pcr_runs(task)
    _pcr_edit(task, 2)
    rc, out, err = _pcr_promote(repo, task)
    expect(rc == 0 and "DEFERRED-PERF H" in out, f"pc drv promote defers H (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _pcr_accept(repo, task, "H")
    expect(rc == 0 and "INTEGRITY-ACCEPTED driver:H" in out, f"pc drv accept (rc={rc}, out={out!r}, err={err!r})")
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "fresh" and h.get("carried") and h["carried"]["run_at"] == h0[-1]["timestamp"]
           and h["fresh_pass_count"] == before["fresh_pass_count"], f"pc drv carried ({h})")
    row("drivers-declared")

    # no-flag-stale
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    _pcr_accept(repo, task, "H", flag=False)
    _pcr_promote(repo, task)
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "driver" in h["stale_reasons"] and "carried" not in h, f"pc nfs ({h})")
    row("no-flag-stale")

    # superseded-accept
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    _pcr_promote(repo, task)
    _pcr_accept(repo, task, "H")
    h = _flat_entries(_kp_status(task))["H"]
    expect(h["state"] == "fresh" and h.get("carried"), f"pc sup precondition ({h})")
    _pcr_accept(repo, task, "H", flag=False)
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "driver" in h["stale_reasons"] and "carried" not in h, f"pc sup ({h})")
    row("superseded-accept")

    # from-mismatch-stale
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    _pcr_promote(repo, task)
    _pcr_accept(repo, task, "H")
    p = task / "testset-integrity.jsonl"
    recs = _jl(p)
    recs[-1]["path_unchanged"]["from"] = "0" * 64
    p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "driver" in h["stale_reasons"] and "carried" not in h, f"pc fm ({h})")
    row("from-mismatch-stale")

    # refusals
    repo, task = _pcr_setup(extra=[("N", "n.sh", _KP_OK, "full"), ("F", "f.sh", "exit 1\n", "heavy"),
                                  ("P", "p.sh", _KP_OK, "heavy")])
    _pcr_edit(task, 2)
    _kp_edit(task, "p.sh", "# v2\nexit 1\n")
    _run(repo, "run", str(task), "S")  # smoke green again: a heavy case needs it even in fix context
    rc, out, err = _run(repo, "run", str(task), "P")
    expect("pending" in out and _jl(task / "validation-pending.jsonl")[-1]["outcome"] == "FAIL", f"pc ref pending FAIL ({out!r})")
    why = "reviewed: shared files only; path unchanged"
    tries = {
        "case-key": ["--accept", "case:S"], "def-key": ["--accept", "def:H"],
        "two-keys": ["--accept", "driver:H", "--accept", "driver:N"], "smoke": ["--accept", "driver:S"],
        "non-heavy": ["--accept", "driver:N"], "newest-fail": ["--accept", "driver:F"], "pending-fail": ["--accept", "driver:P"],
    }
    for name, a in tries.items():
        n0 = nint(task)
        rc, out, err = _brun(repo, "integrity", str(task), *a, "--reason", why, "--path-unchanged")
        expect(rc == 2 and err.startswith("integrity: --path-unchanged") and nint(task) == n0,
               f"pc refusal {name} (rc={rc}, err={err!r})")
    row("refusals")

    # review-ref (a): a plain accept over edit 1, then a flag accept over edit 2 spans an unreviewed edit
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    _pcr_promote(repo, task)
    _pcr_accept(repo, task, "H", flag=False)
    _pcr_edit(task, 3)
    n0 = nint(task)
    rc, out, err = _pcr_accept(repo, task, "H")
    expect(rc == 2 and err.startswith("integrity: --path-unchanged") and nint(task) == n0, f"pc rr(a) refusal (rc={rc}, err={err!r})")
    h = _pcr_committed(repo, task)["H"]
    w = _pcr_working(repo, task)["H"]
    expect(h["state"] == "stale" and "driver" in h["stale_reasons"] and w["state"] == "stale" and "driver" in w["stale_reasons"]
           and _kp_status(task)["summary"]["carried"] == [], f"pc rr(a) stale ({h}, {w})")
    # (b): flag, edit, flag chains back to the PASS drivers
    repo, task = _pcr_setup()
    k0 = _pcr_runs(task)[-1]["drivers"]
    _pcr_edit(task, 2)
    rc1 = _pcr_accept(repo, task, "H")[0]
    _pcr_edit(task, 3)
    rc2, out, err = _pcr_accept(repo, task, "H")
    expect(rc1 == 0 and rc2 == 0, f"pc rr(b) accepts (rc={rc1},{rc2}, err={err!r})")
    _pcr_promote(repo, task)
    _brun(repo, "build", str(task))
    h = _flat_entries(_kp_status(task))["H"]
    to3 = _jl(task / "testset-integrity.jsonl")[-1]["sha"]
    expect(h["state"] == "fresh" and h["carried"]["from"] == k0 and h["carried"]["to"] == to3, f"pc rr(b) carried ({h})")
    row("review-ref")

    # per-case-accept
    repo, task = _pcr_setup(heavy=("H1", "H2"))
    _pcr_edit(task, 2)
    _pcr_promote(repo, task)
    _pcr_accept(repo, task, "H1")
    st = _kp_status(task)
    e = _flat_entries(st)
    expect(e["H1"]["state"] == "fresh" and e["H1"].get("carried") and e["H2"]["state"] == "stale"
           and "driver" in e["H2"]["stale_reasons"] and "carried" not in e["H2"] and st["summary"]["carried"] == ["H1"],
           f"pc pca H1 only ({st['summary']}, {e['H2']})")
    _pcr_accept(repo, task, "H2")
    expect(_kp_status(task)["summary"]["carried"] == ["H1", "H2"], "pc pca both")
    row("per-case-accept")

    # target-reruns
    repo, task = _pcr_setup()
    _pcr_edit(task, 2)
    _pcr_accept(repo, task, "H")
    _run(repo, "run", str(task), "S")
    w = _pcr_working(repo, task)["H"]
    expect(w.get("carried"), f"pc tr working carried ({w})")
    imp = _pcr_impact(repo, task, "S")
    expect("H" not in imp["to_run"] and "H" not in imp["deferred"], f"pc tr target S ({imp})")
    imp = _pcr_impact(repo, task, "H")
    expect("H" in imp["failing_targets"] and "H" in imp["to_run"], f"pc tr target H ({imp})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "H")
    expect(rc == 3 and "H" in (out + err), f"pc tr promote H (rc={rc}, out={out!r}, err={err!r})")
    row("target-reruns")

    def carried_fixture() -> tuple:
        repo, task = _pcr_setup()
        _pcr_edit(task, 2)
        _pcr_promote(repo, task)
        _pcr_accept(repo, task, "H")
        h = _flat_entries(_kp_status(task))["H"]
        expect(h["state"] == "fresh" and h.get("carried"), f"pc restale precondition ({h})")
        return repo, task

    # restale-driver
    repo, task = carried_fixture()
    _pcr_edit(task, 3)
    _pcr_promote(repo, task)
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "driver" in h["stale_reasons"] and "carried" not in h, f"pc rsd ({h})")
    row("restale-driver")

    # restale-def
    repo, task = carried_fixture()
    ts = task / "validation-testset.yaml"
    txt = ts.read_text(encoding="utf-8")
    k = txt.index("  - id: H\n")
    ts.write_text(txt[:k] + txt[k:].replace("shared.sh", "shared.sh ok", 1), encoding="utf-8")
    _pcr_promote(repo, task)
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "def" in h["stale_reasons"], f"pc rsf ({h})")
    row("restale-def")

    # restale-code
    repo, task = carried_fixture()
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "m.txt")
    _git(repo, "commit", "-q", "-m", "m2")
    h = _pcr_committed(repo, task)["H"]
    expect(h["state"] == "stale" and "code" in h["stale_reasons"], f"pc rsc ({h})")
    row("restale-code")
    print("SUITE path-carry OK")


def _dc_setup(proof: str = "exit 0") -> tuple:
    """kp-task: smoke S, heavy H (`driver_carry` on tracked drv.py) and heavy N (no field); deps m.txt + drv.py; all run and committed."""
    repo = _init_repo()
    (repo / ".laiath" / ".gitignore").write_text("tasks/\n", encoding="utf-8")
    (repo / "m.txt").write_text("v1\n", encoding="utf-8")
    (repo / "drv.py").write_text("x = 1\n", encoding="utf-8")
    task = repo / ".laiath" / "tasks" / "kp-task"
    ev = ('    deps: ["m.txt", "drv.py"]\n    replay: skip\n    replay_reason: "test fixture, no recorded log"\n'
          '    selftest: skip\n    selftest_reason: "test fixture, no selftest mode"')
    yaml = ""
    for cid, script in (("S", "s.sh"), ("H", "h.sh"), ("N", "n.sh")):
        extra = "" if cid == "S" else "\n    cost: heavy"
        if cid == "H":
            extra += f'\n    driver_carry: {{paths: ["drv.py"], proof: "{proof}"}}'
        block = _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=f"bash .laiath/tasks/kp-task/scenarios/{script}", evidence=ev + extra)
        yaml += block if cid == "S" else block.replace("tier: smoke", "tier: full")
    _testset_with_cases(task, yaml)
    (task / "scenarios").mkdir()
    for script in ("s.sh", "h.sh", "n.sh"):
        (task / "scenarios" / script).write_text(_KP_OK, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "setup")
    for cid in ("S", "H", "N"):
        rc, out, err = _run(repo, "run", str(task), cid)
        expect(rc == 0 and "pending" not in out, f"dc setup run {cid} committed (rc={rc}, out={out!r}, err={err!r})")
    return repo, task


def _dc_drv(repo: Path, n: int) -> None:
    """Edit the tracked driver (AST differs) and commit."""
    (repo / "drv.py").write_text(f"x = {n}\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", f"drv v{n}")


def _dc_accept(repo: Path, task: Path, cid: str = "H", flag: bool = True) -> tuple:
    args = ["integrity", str(task), "--accept", f"driver:{cid}", "--reason", "reviewed: driver script only; proof passes"]
    return _brun(repo, *args, *(["--path-unchanged"] if flag else []))


def test_dep_carry() -> None:
    row = lambda name: print(f"ROW dep-carry:{name} OK")
    nint = lambda task: len(_jl(task / "testset-integrity.jsonl")) if (task / "testset-integrity.jsonl").is_file() else 0
    refused = lambda rc, err, task, n0, word: (
        rc == 2 and err.startswith("integrity: --path-unchanged") and word in err and nint(task) == n0)

    # carry after commit: finding open, then closed by the accept; no new run record
    repo, task = _dc_setup()
    h0 = _pcr_runs(task, "H")
    expect(len(h0) == 1 and h0[-1]["outcome"] == "PASS" and h0[-1].get("tree"), f"dc precondition ({h0})")
    _dc_drv(repo, 2)
    e = _flat_entries(_pcr_committed(repo, task) and _kp_status(task))
    expect(e["H"]["state"] == "stale" and "code" in e["H"]["stale_reasons"], f"dc carry stale before accept ({e['H']})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("INTEGRITY driver:H driver-dep-edited" in out and "driver:N" not in out, f"dc finding open (out={out!r})")
    rc, out, err = _dc_accept(repo, task)
    expect(rc == 0 and "INTEGRITY-ACCEPTED driver:H" in out, f"dc accept (rc={rc}, out={out!r}, err={err!r})")
    rec = _jl(task / "testset-integrity.jsonl")[-1]
    pu = rec.get("path_unchanged") or {}
    expect(pu.get("kind") == "driver-deps" and pu.get("tree_from") == h0[-1]["tree"] and pu["proof"]["rc"] == 0
           and pu.get("paths") == ["drv.py"] and pu.get("dep_tree") and rec.get("dep_tree") == pu["dep_tree"]
           and pu["replay"]["log_sha256"] == h0[-1]["log_sha256"] and pu.get("to") == rec["sha"], f"dc record ({rec})")
    st = _kp_status(task)
    e = _flat_entries(st)
    expect(e["H"]["state"] == "fresh" and e["H"]["carried"]["kind"] == "driver-deps" and st["summary"]["carried"] == ["H"]
           and len(_pcr_runs(task, "H")) == 1 and e["N"]["state"] == "stale" and "carried" not in e["N"],
           f"dc carried ({e['H']}, {st['summary']['carried']})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("driver-dep-edited" not in out, f"dc finding closed (out={out!r})")
    row("carry-after-commit")

    # driver re-edit after the carry re-stales the case and re-opens the finding
    _dc_drv(repo, 3)
    e = _flat_entries(_pcr_committed(repo, task) and _kp_status(task))
    expect(e["H"]["state"] == "stale" and "code" in e["H"]["stale_reasons"] and "carried" not in e["H"], f"dc re-edit ({e['H']})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("INTEGRITY driver:H driver-dep-edited" in out, f"dc re-edit finding (out={out!r})")
    row("reedit-restales")

    # engine dep change refused
    repo, task = _dc_setup()
    (repo / "m.txt").write_text("v2\n", encoding="utf-8")
    _dc_drv(repo, 2)
    n0 = nint(task)
    rc, out, err = _dc_accept(repo, task)
    expect(refused(rc, err, task, n0, "engine dep changed: m.txt"), f"dc engine refusal (rc={rc}, err={err!r})")
    row("engine-dep-refused")

    # def change refused
    repo, task = _dc_setup()
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8").replace("scenarios/h.sh", "scenarios/h.sh #", 1), encoding="utf-8")
    _dc_drv(repo, 2)
    n0 = nint(task)
    rc, out, err = _dc_accept(repo, task)
    expect(refused(rc, err, task, n0, "(def)"), f"dc def refusal (rc={rc}, err={err!r})")
    row("def-refused")

    # proof exit 1 refused, nothing written
    repo, task = _dc_setup(proof="exit 1")
    _dc_drv(repo, 2)
    n0 = nint(task)
    rc, out, err = _dc_accept(repo, task)
    expect(refused(rc, err, task, n0, "proof command exited 1"), f"dc proof refusal (rc={rc}, err={err!r})")
    e = _flat_entries(_pcr_committed(repo, task) and _kp_status(task))
    expect(e["H"]["state"] == "stale" and "carried" not in e["H"], f"dc proof refusal stays stale ({e['H']})")
    row("proof-fail-refused")

    # PASS log tampered refused
    repo, task = _dc_setup()
    art = _pcr_runs(task, "H")[-1]["artifact"]
    log = next(c for c in (task / art, repo / art) if c.is_file())
    log.write_bytes(log.read_bytes() + b"tampered\n")
    _dc_drv(repo, 2)
    n0 = nint(task)
    rc, out, err = _dc_accept(repo, task)
    expect(refused(rc, err, task, n0, "PASS log"), f"dc tamper refusal (rc={rc}, err={err!r})")
    row("log-tampered-refused")

    # a newer pending FAIL refused
    repo, task = _dc_setup()
    _dc_drv(repo, 2)
    (task / "scenarios" / "h.sh").write_text("# v2\nexit 1\n", encoding="utf-8")
    _run(repo, "run", str(task), "S")
    _run(repo, "run", str(task), "H")
    n0 = nint(task)
    rc, out, err = _dc_accept(repo, task)
    expect(rc == 2 and err.startswith("integrity: --path-unchanged") and nint(task) == n0, f"dc fail refusal (rc={rc}, err={err!r})")
    row("latest-fail-refused")

    # a plain accept clears the finding, the case stays stale; a case without the field is unchanged
    repo, task = _dc_setup()
    _dc_drv(repo, 2)
    rc, out, err = _dc_accept(repo, task, flag=False)
    expect(rc == 0 and "INTEGRITY-ACCEPTED driver:H" in out, f"dc plain accept (rc={rc}, err={err!r})")
    rc, out, err = _brun(repo, "integrity", str(task))
    expect("driver-dep-edited" not in out, f"dc plain accept clears finding (out={out!r})")
    rc, out, err = _dc_accept(repo, task, cid="N", flag=False)
    e = _flat_entries(_pcr_committed(repo, task) and _kp_status(task))
    expect(e["H"]["state"] == "stale" and "carried" not in e["H"] and e["N"]["state"] == "stale"
           and "carried" not in e["N"] and "driver" not in e["N"]["stale_reasons"], f"dc plain stays stale ({e['H']}, {e['N']})")
    row("plain-accept-stale")
    print("SUITE dep-carry OK")


def test_driver_key() -> None:
    vs = _vs_module()
    from validation_lint import _case_key_files
    row = lambda name: print(f"ROW driver-key:{name} OK")

    def mk(files: dict) -> Path:
        t = Path(_mkdtemp(prefix="vstatus-dk-"))
        (t / "scenarios").mkdir()
        for n, body in files.items():
            (t / "scenarios" / n).write_text(body, encoding="utf-8")
        return t

    def case(cmd: str, drivers=None) -> dict:
        c = {"id": "X", "run": {"cmd": cmd}}
        if drivers is not None:
            c["drivers"] = drivers
        return c

    def keys(t: Path, c: dict) -> list:
        return sorted(vs._driver_files(c, t))

    def edit(t: Path, name: str, body: str) -> None:
        (t / "scenarios" / name).write_text(body, encoding="utf-8")

    def disp(a: str = "bash a.sh", b: str = "bash b.sh", head: str = "set -u\n") -> str:
        return head + f'case "$1" in\n  a)\n    {a}\n    ;;\n  b)\n    {b}\n    ;;\nesac\n'

    ca, cb = case("bash run.sh a"), case("bash run.sh b")
    base = {"run.sh": disp(), "a.sh": "echo a1\n", "b.sh": "echo b1\n", "extra.sh": "echo x\n"}
    allbase = sorted(f"scenarios/{n}" for n in base)

    # drivers-set: declared files + cmd-named files, no closure
    t = mk({"run.sh": disp(a="bash a.sh"), "a.sh": "echo a1\n", "h1.sh": "echo h1\n", "h2.sh": "echo h2\n"})
    c = case("bash run.sh a", drivers=["h1.sh"])
    expect(keys(t, c) == ["scenarios/h1.sh", "scenarios/run.sh"], f"drivers-set files {keys(t, c)}")
    h0 = vs._driver_hash(c, t)
    edit(t, "a.sh", "echo a2\n")
    edit(t, "h2.sh", "echo h2b\n")
    expect(vs._driver_hash(c, t) == h0, "drivers-set: undeclared file edit must not change the key")
    edit(t, "h1.sh", "echo h1b\n")
    expect(vs._driver_hash(c, t) != h0, "drivers-set: declared file edit changes the key")
    row("drivers-set")

    # auto-arm-narrowed: the selected arm's helper only
    t = mk(base)
    expect(keys(t, ca) == ["scenarios/a.sh", "scenarios/run.sh"], f"auto-arm-narrowed {keys(t, ca)}")
    expect(sorted(vs._driver_files_legacy(ca, t)) == ["scenarios/a.sh", "scenarios/b.sh", "scenarios/run.sh"],
           "legacy closure kept")
    h0 = vs._driver_hash(ca, t)
    edit(t, "b.sh", "echo b2\n")
    expect(vs._driver_hash(ca, t) == h0, "auto-arm-narrowed: other arm helper edit keeps the key")
    row("auto-arm-narrowed")

    # python-import-followed
    t = mk({"m.py": "import util\nprint(util.X)\n", "util.py": "X = 1\n", "other.py": "Y = 1\n"})
    cp = case("python m.py")
    expect(keys(t, cp) == ["scenarios/m.py", "scenarios/util.py"], f"python-import-followed {keys(t, cp)}")
    h0 = vs._driver_hash(cp, t)
    edit(t, "util.py", "X = 2\n")
    expect(vs._driver_hash(cp, t) != h0, "python-import-followed: sibling edit changes the key")
    row("python-import-followed")

    # glob-in-cmd -> whole scenarios tree
    t = mk(base)
    cg = case("bash scenarios/*.sh")
    why = _case_key_files(cg, t)[1]
    expect(why and keys(t, cg) == allbase, f"glob-in-cmd ({why}, {keys(t, cg)})")
    row("glob-in-cmd")

    # missing-drivers-path -> whole scenarios tree (minus __pycache__)
    t = mk(base)
    (t / "scenarios" / "__pycache__").mkdir()
    (t / "scenarios" / "__pycache__" / "x.pyc").write_text("z", encoding="utf-8")
    cm = case("bash run.sh a", drivers=["nope.sh"])
    why = _case_key_files(cm, t)[1]
    expect(why and "nope.sh" in why and keys(t, cm) == allbase, f"missing-drivers-path ({why}, {keys(t, cm)})")
    row("missing-drivers-path")

    # dynamic-ref-fallback: a key file builds a script name at run time
    t = mk({"m.py": 'import subprocess\nsubprocess.run(["bash", f"{NAME}.sh"])\n', "q.sh": "echo q\n", "z.py": "Z = 1\n"})
    cd = case("python m.py")
    why = _case_key_files(cd, t)[1]
    expect(why and keys(t, cd) == ["scenarios/m.py", "scenarios/q.sh", "scenarios/z.py"], f"dynamic-ref-fallback ({why}, {keys(t, cd)})")
    t = mk({"m.py": "import subprocess\nsubprocess.run(shlex.split(CMD))\n", "q.sh": "echo q\n"})
    expect(_case_key_files(cd, t)[1], "dynamic-ref-fallback: unreadable command string")
    t = mk({"m.py": 'print("ok")\n', "q.sh": "echo q\n"})
    expect(_case_key_files(cd, t)[1] is None, "dynamic-ref-fallback: literal driver has no fallback")
    row("dynamic-ref-fallback")

    # declared-mode fallback (F2): a key file with a non-literal ref / unreadable command falls back to the tree
    t = mk({"dyn.py": 'import subprocess\nsubprocess.run(["python", f"{sys.argv[1]}.py"])\n', "q.sh": "echo q\n"})
    cdd = case("python dyn.py x", drivers=["dyn.py"])
    why = _case_key_files(cdd, t)[1]
    expect(why and "dyn.py" in why and keys(t, cdd) == ["scenarios/dyn.py", "scenarios/q.sh"],
           f"declared-dyn-fallback ({why}, {keys(t, cdd)})")
    t = mk({"dyn.py": "import subprocess\nsubprocess.run(shlex.split(CMD))\n", "q.sh": "echo q\n"})
    expect(_case_key_files(cdd, t)[1], "declared-dyn-fallback: unreadable command string")
    t = mk({"dyn.py": 'print("ok")\n', "q.sh": "echo q\n"})
    expect(_case_key_files(cdd, t)[1] is None, "declared-dyn-fallback: literal driver has no fallback")
    row("declared-dyn-fallback")

    # fallback-covers-task-dir (F3): cmd-named files outside scenarios/ stay in the fallback key
    t = mk({"a.py": "A = 1\n", "b.py": "B = 1\n"})
    (t / "top.py").write_text("T = 1\n", encoding="utf-8")
    ct = case("python top.py && python scenarios/$X.py")
    files, why = _case_key_files(ct, t)
    names = sorted(p.relative_to(t.resolve()).as_posix() for p in files)
    expect(why and names == ["scenarios/a.py", "scenarios/b.py", "top.py"], f"fallback-covers-task-dir ({why}, {names})")
    row("fallback-covers-task-dir")

    # import-forms (F14): `import a, b`, `from . import x`, `from .x import y`
    t = mk({"m.py": "import os, helper\n", "helper.py": "H = 1\n", "o.py": "O = 1\n"})
    expect(keys(t, case("python m.py")) == ["scenarios/helper.py", "scenarios/m.py"], "import-forms: import os, helper")
    t = mk({"m.py": "from . import x\nfrom .y import z\n", "x.py": "X = 1\n", "y.py": "Y = 1\n", "o.py": "O = 1\n"})
    expect(keys(t, case("python m.py")) == ["scenarios/m.py", "scenarios/x.py", "scenarios/y.py"],
           f"import-forms: relative ({keys(t, case('python m.py'))})")
    row("import-forms")


    # legacy-fresh / whole-file-legacy-fresh: a stored legacy-set hash stays fresh for unchanged key files
    t = mk(base)
    leg = vs._driver_files_legacy(ca, t)
    stored_arm, stored_whole = vs._files_hash(leg), vs._files_hash(leg, legacy=True)
    cur = vs._driver_hash(ca, t)
    expect(not vs._drivers_differ(stored_arm, cur, ca, t), "legacy-fresh")
    row("legacy-fresh")
    expect(not vs._drivers_differ(stored_whole, cur, ca, t), "whole-file-legacy-fresh")
    row("whole-file-legacy-fresh")
    edit(t, "a.sh", "echo a2\n")
    expect(vs._drivers_differ(stored_arm, vs._driver_hash(ca, t), ca, t), "legacy-fresh: a key file edit is stale")

    # added-file-stale: the new key holds a file the legacy set never hashed
    t = mk({"m.py": "import util\nprint(util.X)\n", "util.py": "X = 1\n"})
    leg = vs._driver_files_legacy(cp, t)
    expect(sorted(leg) == ["scenarios/m.py"], f"legacy closure misses the import ({sorted(leg)})")
    stored = vs._files_hash(leg)
    expect(vs._drivers_differ(stored, vs._driver_hash(cp, t), cp, t), "added-file-stale (unchanged: stale once)")
    edit(t, "util.py", "X = 2\n")
    expect(vs._drivers_differ(stored, vs._driver_hash(cp, t), cp, t), "added-file-stale (edited)")
    row("added-file-stale")

    # drivers-added-changed-stale: a newly declared file outside the legacy set cannot be vouched for
    t = mk(base)
    stored = vs._files_hash(vs._driver_files_legacy(ca, t))
    cx = case("bash run.sh a", drivers=["extra.sh"])
    edit(t, "extra.sh", "echo x2\n")
    expect(vs._drivers_differ(stored, vs._driver_hash(cx, t), cx, t), "drivers-added-changed-stale")
    row("drivers-added-changed-stale")

    # adding-drivers-no-stale: declaring files the auto key already covers keeps the case fresh
    t = mk(base)
    stored = vs._driver_hash(ca, t)
    cn = case("bash run.sh a", drivers=["a.sh"])
    expect(keys(t, cn) == keys(t, ca) and not vs._drivers_differ(stored, vs._driver_hash(cn, t), cn, t),
           "adding-drivers-no-stale")
    cn2 = case("bash run.sh a", drivers=["a.sh", "b.sh"])
    stored_leg = vs._files_hash(vs._driver_files_legacy(ca, t))
    expect(not vs._drivers_differ(stored_leg, vs._driver_hash(cn2, t), cn2, t),
           "adding-drivers-no-stale (legacy record, subset)")
    row("adding-drivers-no-stale")

    # helper-edit-own-arm: a helper edit stales only the cases of its arm
    t = mk(base)
    ha, hb = vs._driver_hash(ca, t), vs._driver_hash(cb, t)
    edit(t, "a.sh", "echo a2\n")
    expect(vs._driver_hash(ca, t) != ha and vs._driver_hash(cb, t) == hb, "helper-edit-own-arm")
    row("helper-edit-own-arm")

    # dispatcher-edit-all: a self-referencing dispatcher is hashed whole, its edit stales every case
    t = mk({**base, "run.sh": disp(head='set -u\nD="$BASH_SOURCE"\n')})
    ha, hb = vs._driver_hash(ca, t), vs._driver_hash(cb, t)
    edit(t, "run.sh", disp(head='set -u\nD="$BASH_SOURCE"\nX=1\n'))
    expect(vs._driver_hash(ca, t) != ha and vs._driver_hash(cb, t) != hb, "dispatcher-edit-all")
    row("dispatcher-edit-all")

    # dollar0-whole: `$0` in the dispatcher -> whole-file discovery (every arm's helper is in the key)
    t = mk({**base, "run.sh": disp(a='bash a.sh; [ "$2" = stop ] || bash $0 a stop')})
    expect(keys(t, ca) == ["scenarios/a.sh", "scenarios/b.sh", "scenarios/run.sh"], f"dollar0-whole {keys(t, ca)}")
    row("dollar0-whole")
    print("SUITE driver-key OK")


# =============================================================================
# `snapshot-tree` suite (WP8, plan.md re-plan 3 §K'..§K'4)
# =============================================================================

def _st_rmtree(path: Path) -> None:
    import stat

    def _onerr(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onerror=_onerr)


def _st_fixture(nest: bool = False, broken_nest: bool = False) -> Path:
    """Temp repo: tracked `a.py` edited, untracked `a_new.py`; with `nest`, a gitlink `nest`
    whose own gitlink `sub` has a dangling `.git` file (plain `git add -A -- .` fails: the
    gitlink HEAD is unmoved, so git probes the submodule status)."""
    repo = _init_repo()
    (repo / "a.py").write_text("v1\n", encoding="utf-8")
    if nest:
        n = repo / "nest"
        n.mkdir()
        for args in (("init", "-q"), ("config", "core.fsmonitor", "false"),
                     ("config", "user.email", "t@e.com"), ("config", "user.name", "t")):
            _git(n, *args)
        (n / "n.txt").write_text("n\n", encoding="utf-8")
        _git(n, "add", "-A")
        _git(n, "commit", "-q", "-m", "n1")
        nh = _git(n, "rev-parse", "HEAD").stdout.strip()
        _git(n, "update-index", "--add", "--cacheinfo", f"160000,{nh},sub")
        _git(n, "commit", "-q", "-m", "n2")
        (n / "sub").mkdir()
        (n / "sub" / ".git").write_text("gitdir: ../../nonexistent/modules/sub\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "a.py").write_text("v2\n", encoding="utf-8")
    (repo / "a_new.py").write_text("new\n", encoding="utf-8")
    if nest:
        if broken_nest:
            _st_rmtree(repo / "nest" / ".git")
            (repo / "nest" / ".git").write_text("gitdir: ../nonexistent/nest-gitdir\n", encoding="utf-8")
    return repo


def _st_tree_map(repo: Path, tree: str) -> dict:
    out = _git(repo, "ls-tree", "-r", "-z", tree).stdout
    ents = {}
    for ent in out.split("\0"):
        meta, _, path = ent.partition("\t")
        if path:
            mode, _typ, sha = meta.split()
            ents[path] = (mode, sha)
    return ents


def _st_index_env(repo: Path) -> tuple[dict, Path]:
    """Env with GIT_INDEX_FILE pointing at a copy of the real index (the caller deletes it)."""
    fd, tmp = tempfile.mkstemp(prefix="vstatus-idx-")
    os.close(fd)
    shutil.copy2(repo / ".git" / "index", tmp)
    return {**os.environ, "GIT_INDEX_FILE": tmp}, Path(tmp)


def _st_plain_git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env, tmp = _st_index_env(repo)
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              encoding="utf-8", env=env)
    finally:
        tmp.unlink()


def _st_blob(repo: Path, name: str) -> str:
    return _git(repo, "hash-object", name).stdout.strip()


class _InRepo:
    """cwd (get_repo_root) and env of the in-process module call, restored on exit."""

    def __init__(self, repo: Path, env: dict | None = None):
        self.repo, self.env = repo, env or {}

    def __enter__(self):
        self.cwd = os.getcwd()
        self.old = {k: os.environ.get(k) for k in self.env}
        os.chdir(self.repo)
        os.environ.update(self.env)

    def __exit__(self, *_):
        os.chdir(self.cwd)
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _st_build_entries(repo: Path, task: Path, env: dict) -> dict:
    rc, out, err = _run(repo, "build", str(task), env_extra=env)
    expect(rc == 0, f"snapshot-tree: build exits 0 (rc={rc}, err={err!r})")
    return _flat_entries(json.loads((task / "validation-status.json").read_text(encoding="utf-8")))


def test_snapshot_tree() -> None:
    vs = _vs_module()

    def row(name: str) -> None:
        print(f"ROW snapshot-tree:{name} OK")

    # nested-broken-sub
    repo = _st_fixture(nest=True)
    p = _st_plain_git(repo, "add", "-A", "--", ".")
    expect(p.returncode != 0, f"nested-broken-sub: plain `git add -A -- .` fails (rc={p.returncode})")
    tree = vs._snapshot(repo, ["."])
    ents = _st_tree_map(repo, tree) if tree else {}
    expect(bool(tree), "nested-broken-sub: a tree is returned")
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py"), "nested-broken-sub: a.py edit is in the tree")
    expect("a_new.py" in ents, "nested-broken-sub: untracked a_new.py is in the tree")
    expect(ents.get("nest", ("", ""))[1] == _git(repo / "nest", "rev-parse", "HEAD").stdout.strip(),
           "nested-broken-sub: nest entry is the nested HEAD")
    row("nested-broken-sub")

    # broken-gitlink-in-spec-excluded
    repo = _st_fixture(nest=True, broken_nest=True)
    tree = vs._snapshot(repo, ["."])
    ents = _st_tree_map(repo, tree) if tree else {}
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py") and "a_new.py" in ents,
           "broken-gitlink-in-spec-excluded: a.py edit and a_new.py are in the tree")
    expect(ents.get("nest", ("", ""))[1] == _git(repo, "rev-parse", ":nest").stdout.strip(),
           "broken-gitlink-in-spec-excluded: nest keeps its index entry")
    row("broken-gitlink-in-spec-excluded")

    # mixed-spec
    repo = _st_fixture()
    specs = ["nomatch/*.py", "a.py", "a_new.py"]
    p = _st_plain_git(repo, "add", "-A", "--", *specs)
    expect(p.returncode != 0, f"mixed-spec: batch add with a no-match spec fails (rc={p.returncode})")
    ents = _st_tree_map(repo, vs._snapshot(repo, specs))
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py") and "a_new.py" in ents,
           "mixed-spec: tree carries a.py edit and a_new.py")
    row("mixed-spec")

    # tracked-under-ignored-dir: a force-added file under a gitignored dir (task-dir driver on a code branch)
    repo = _st_fixture()
    (repo / ".gitignore").write_text("ign/\n", encoding="utf-8")
    (repo / "ign").mkdir()
    (repo / "ign" / "d.sh").write_text("d1\n", encoding="utf-8")
    _git(repo, "add", "-f", ".gitignore", "ign/d.sh")
    _git(repo, "commit", "-q", "-m", "forced")
    (repo / "ign" / "d.sh").write_text("d2\n", encoding="utf-8")
    (repo / "ign" / "untracked.md").write_text("u\n", encoding="utf-8")
    specs = ["ign/d.sh", "ign/untracked.md", "a.py"]
    p = _st_plain_git(repo, "add", "-A", "--", "ign/d.sh")
    expect(p.returncode != 0, f"tracked-under-ignored-dir: plain add of the tracked file fails (rc={p.returncode})")
    tree = vs._snapshot(repo, specs)
    ents = _st_tree_map(repo, tree) if tree else {}
    expect(bool(tree), "tracked-under-ignored-dir: a tree is returned")
    expect(ents.get("ign/d.sh", ("", ""))[1] == _st_blob(repo, "ign/d.sh"),
           "tracked-under-ignored-dir: the d.sh edit is in the tree")
    expect("ign/untracked.md" not in ents, "tracked-under-ignored-dir: the ignored untracked file stays out")
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py"), "tracked-under-ignored-dir: a.py edit is in the tree")
    row("tracked-under-ignored-dir")

    # nomatch-tolerated
    repo = _st_fixture()
    ls = _git(repo, "ls-files", "-c", "-o", "--exclude-standard", "--", "nomatch/*.py")
    expect(ls.returncode == 0 and not ls.stdout.strip(), "nomatch-tolerated: ls-files rc 0 and empty")
    tree = vs._snapshot(repo, ["a.py", "nomatch/*.py"])
    idx_tree = _git(repo, "write-tree").stdout.strip()
    expect(bool(tree) and tree != idx_tree, "nomatch-tolerated: tree returned and differs from the index tree")
    row("nomatch-tolerated")

    # in-submodule-spec-dropped
    repo = _st_fixture(nest=True)
    ls = _git(repo, "ls-files", "--", "nest/n.txt")
    expect(ls.returncode == 0 and not ls.stdout.strip(), "in-submodule-spec-dropped: ls-files rc 0 and empty")
    ents = _st_tree_map(repo, vs._snapshot(repo, ["nest/n.txt", "a.py", "a_new.py"]))
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py") and "a_new.py" in ents,
           "in-submodule-spec-dropped: the other specs' edits land")
    row("in-submodule-spec-dropped")

    # nodeps-case-in-dirty-repo
    repo = _st_fixture(nest=True, broken_nest=True)
    ents = _st_tree_map(repo, vs._snapshot(repo, ["."]))
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py"), "nodeps-case-in-dirty-repo: spec `.` tree has the edit")
    task = repo / ".laiath" / "tasks" / "nodeps-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence=""))
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8").replace('deps: ["nope-this-path-does-not-exist/**"]', 'deps: ["."]'),
                  encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0 and ((task / "validation-runs.jsonl").exists() or (task / "validation-pending.jsonl").exists()),
           f"nodeps-case-in-dirty-repo: run records (rc={rc}, out={out!r}, err={err!r})")
    row("nodeps-case-in-dirty-repo")

    # worktree-edit-in-tree
    repo = _st_fixture()
    before = _git(repo, "ls-files", "-s").stdout
    ents = _st_tree_map(repo, vs._snapshot(repo, ["."]))
    expect(ents["a.py"][1] == _st_blob(repo, "a.py"), "worktree-edit-in-tree: working-tree blob is in the tree")
    expect(_git(repo, "ls-files", "-s").stdout == before, "worktree-edit-in-tree: real index unchanged")
    row("worktree-edit-in-tree")

    # outside-deps-filtered
    repo = _st_fixture()
    outside = str(Path(_mkdtemp(prefix="vstatus-out-")) / "x").replace("\\", "/")
    with _InRepo(repo):
        got = vs._all_specs({"deps": [outside, "../x", "a.py"], "cases": [{"id": "A", "deps": [outside]}]})
        expect(got == ["a.py"], f"outside-deps-filtered: absolute and relative ../x dropped ({got})")
        got = vs._all_specs({"deps": [outside, "../x"], "cases": [{"id": "A", "deps": [outside]}]})
        expect(got == [], f"outside-deps-filtered: all-outside adds no spec and no `.` ({got})")
        got = vs._all_specs({"deps": [], "cases": [{"id": "A", "deps": ["../x"]}, {"id": "B", "deps": ["a.py"]}]})
        expect(got == ["a.py"], f"outside-deps-filtered: per-case outside dep dropped ({got})")
    env, tmp = _st_index_env(repo)
    try:
        want = subprocess.run(["git", "write-tree"], cwd=repo, capture_output=True, text=True,
                              encoding="utf-8", env=env).stdout.strip()
    finally:
        tmp.unlink()
    expect(vs._snapshot(repo, []) == want, "outside-deps-filtered: empty specs -> write-tree of the index copy, no add")
    row("outside-deps-filtered")

    # g2-freshness
    repo = _init_repo()
    for rel in ("src/f.txt", "other/o.txt"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")
    task = repo / ".laiath" / "tasks" / "g2-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="echo ok; exit 0", evidence='    deps: ["src/**"]'))
    rc, out, err = _run(repo, "run", str(task), "S")
    expect(rc == 0, f"g2-freshness: run S (rc={rc}, err={err!r})")
    expect(_st_build_entries(repo, task, {})["S"]["state"] == "fresh", "g2-freshness: fresh at record time")
    (repo / "other" / "o.txt").write_text("2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "outside edit")
    expect(_st_build_entries(repo, task, {})["S"]["state"] == "fresh", "g2-freshness: fresh after an edit outside the deps")
    (repo / "src" / "f.txt").write_text("2\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "inside edit")
    expect(_st_build_entries(repo, task, {})["S"]["state"] == "stale", "g2-freshness: stale after an edit inside the deps")
    row("g2-freshness")

    # corrupt-index-rebuilt
    repo = _st_fixture()
    (repo / ".git" / "index").write_bytes(b"corrupt index\n")
    cap = io.StringIO()
    with contextlib.redirect_stderr(cap):
        tree = vs._snapshot(repo, ["a.py", "a_new.py"])
    ents = _st_tree_map(repo, tree) if tree else {}
    expect(bool(tree), "corrupt-index-rebuilt: a tree is returned")
    expect(ents.get("a.py", ("", ""))[1] == _st_blob(repo, "a.py"), "corrupt-index-rebuilt: a.py edit is in the tree")
    expect("a_new.py" in ents, "corrupt-index-rebuilt: untracked a_new.py is in the tree")
    expect("snapshot: git add failed" not in cap.getvalue(), "corrupt-index-rebuilt: no 2d stderr line")
    expect((repo / ".git" / "index").read_bytes() == b"corrupt index\n", "corrupt-index-rebuilt: real index untouched")
    row("corrupt-index-rebuilt")

    # nested-moved-head
    repo = _st_fixture(nest=True)
    _git(repo / "nest", "commit", "--allow-empty", "-q", "-m", "n3")
    moved = _git(repo / "nest", "rev-parse", "HEAD").stdout.strip()
    staged = _git(repo, "rev-parse", ":nest").stdout.strip()
    expect(moved != staged, "nested-moved-head: fixture guard (nested HEAD moved past the staged gitlink)")
    ents = _st_tree_map(repo, vs._snapshot(repo, ["."]))
    expect(ents.get("nest", ("", ""))[1] == moved, "nested-moved-head: nest entry is the moved nested HEAD")
    row("nested-moved-head")

    # residual-refuses-no-record
    repo = _st_fixture()
    task = repo / ".laiath" / "tasks" / "resid-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="S", cmd="touch ran.flag; exit 0", evidence=""))
    (repo / ".git" / "index").write_bytes(b"corrupt index\n")  # every `git add` and `ls-files` now fails
    # the rebuild (`git read-tree HEAD`) must fail too: drop HEAD's root tree object (rev-parse HEAD still works)
    root_tree = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    obj = repo / ".git" / "objects" / root_tree[:2] / root_tree[2:]
    obj.chmod(0o666)  # git writes loose objects read-only; Windows refuses to unlink them otherwise
    obj.unlink()
    for extra in ((), ("--force",)):
        rc, out, err = _run(repo, "run", str(task), "S", *extra)
        label = "--force" if extra else "plain"
        expect(rc == 1 and "could not snapshot the working tree; nothing recorded" in err,
               f"residual-refuses-no-record: {label} run exits 1 with the message (rc={rc}, err={err!r})")
        expect("validation_status: snapshot: git add failed" in err, f"residual-refuses-no-record: {label} run reached rule 2d (err={err!r})")
        expect(not (task / "validation-runs.jsonl").exists() and not (task / "validation-pending.jsonl").exists(),
               f"residual-refuses-no-record: {label} run writes no run or pending record")
        expect(not (task / ".validation-running.json").exists(), f"residual-refuses-no-record: {label} run writes no running marker")
        expect(not list(repo.rglob("ran.flag")), f"residual-refuses-no-record: {label} run did not execute the cmd")
    row("residual-refuses-no-record")
    print("SUITE snapshot-tree OK")



def test_host_helper() -> None:
    """`host-helper <name> <args> -- <cmd>` on this machine: same contract as the CI exec wrapper."""
    vs = _vs_module()
    bash = shutil.which("bash") or "bash"
    home = Path(_mkdtemp(prefix="vstatus-hh-home-"))
    env = {**os.environ, "HOME": home.as_posix()}

    def sh(cmd: str) -> subprocess.CompletedProcess:
        return subprocess.run([bash, "-c", vs._host_helper_local(cmd)], capture_output=True, text=True, env=env,
                              stdin=subprocess.DEVNULL)

    for plain in ("echo hi", "export A=1; echo host-helper x -- y", "set -o pipefail; host-helper x -- y"):
        expect(vs._host_helper_local(plain) == plain, f"host-helper: no leading prefix -> unchanged ({plain!r})")
    p = sh("export A=1; export B='x; y'; host-helper hx 7 -- echo inner")
    expect(p.returncode == 75 and p.stderr.strip() == "ENV-MISSING host-helper hx: not installed" and p.stdout == "",
           f"host-helper: missing helper -> stderr ENV-MISSING + rc 75 (rc={p.returncode}, err={p.stderr!r})")
    hdir = home / ".harness-host-helpers" / "current"
    hdir.mkdir(parents=True)
    (hdir / "hx").write_text('#!/bin/bash\necho "argv:$1|$2|$3|$4|$5|$6"\nwhile [ "$1" != -- ]; do shift; done; shift; "$@"\n', encoding="utf-8",
                             newline="\n")
    (hdir / "hx").chmod(0o755)
    p = sh("export A=1; export B='x; y'; host-helper hx 7 k=v -- echo \"in:$A:$B\"; exit 3")
    expect(p.returncode == 3 and p.stdout.splitlines()[0] == "argv:run|7|k=v|--|bash|-c" and "in:1:x; y" in p.stdout,
           f"host-helper: helper gets `run <args> -- bash -c <exports+cmd>`, rc passes through (rc={p.returncode}, out={p.stdout!r})")
    p = sh("host-helper hx -- exit 0")
    expect(p.returncode == 0 and p.stdout.startswith("argv:run|--|bash|-c"), f"host-helper: no args (rc={p.returncode}, out={p.stdout!r})")
    for bad, msg in (("host-helper hx 7 echo no-sep", "needs '-- <cmd>'"), ("host-helper hx $(id) -- true", "plain words")):
        p = sh(bad)
        expect(p.returncode == 2 and msg in p.stderr, f"host-helper: malformed -> rc 2 ({bad!r}: rc={p.returncode}, err={p.stderr!r})")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "hh-task"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="M", cmd="host-helper nothere -- echo ran; exit 0", evidence="")
                        + _CASE_WITH_CMD_TMPL.format(cid="I", cmd="host-helper hx -- echo ran-local", evidence="")
                        + _GPU_CASE_TMPL.format(cid="G", cmd="host-helper hx -- echo gpu=$LAIATH_TEST_GPU", evidence="")
                        + _GPU_CASE_TMPL.format(cid="R", cmd="host-helper hx -- true", evidence=""))
    rc, out, err = _run(repo, "run", str(task), "M", env_extra={"HOME": home.as_posix()})
    rec = _share_recs(task, "M")[-1]
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "driver-inconclusive"
           and "ENV-MISSING host-helper nothere: not installed" in Path(rec["artifact"]).read_text(encoding="utf-8"),
           f"host-helper: run of a case with a missing helper records INCONCLUSIVE (rc={rc}, {rec}, {err!r})")
    _run(repo, "run", str(task), "I", env_extra={"HOME": home.as_posix()})
    rec = _share_recs(task, "I")[-1]
    expect(rec["outcome"] == "PASS" and "ran-local" in Path(rec["artifact"]).read_text(encoding="utf-8"),
           f"host-helper: local case runs through the installed helper ({rec})")
    probe = "echo level_zero:gpu:0:fake"
    _run(repo, "run", str(task), "G", env_extra={"HOME": home.as_posix(), "LAIATH_GPU_MACHINE": "t",
                                                  "LAIATH_GPU_EXEC": "local", "LAIATH_GPU_PROBE": probe})
    rec = _share_recs(task, "G")[-1]
    log = Path(rec["artifact"]).read_text(encoding="utf-8")
    expect(rec["outcome"] == "PASS" and "argv:run|--|bash|-c" in log and "gpu=1" in log,
           f"host-helper: LAIATH_GPU_EXEC=local runs the helper, harness exports inside ({rec}, {log!r})")
    seen = repo / "wrapper-arg.txt"
    # The probe cache is keyed on the box (HG-022), so G's `local` probe does not cover this wrapper: the wrapper
    # answers the device probe itself and records only the case command (not the probe or other box calls).
    wrapper = _write_script(repo / "wrap.sh", '#!/bin/bash\ncase "$1" in *host-helper*) printf "%s" "$1" > '
                            f'{seen.as_posix()};; esac\necho level_zero:gpu:0:fake\n')
    _run(repo, "run", str(task), "R", env_extra={"HOME": home.as_posix(), "LAIATH_GPU_MACHINE": "t",
                                                  "LAIATH_GPU_EXEC": wrapper, "LAIATH_GPU_PROBE": probe})
    got = seen.read_text(encoding="utf-8") if seen.exists() else ""
    expect(got.endswith("; host-helper hx -- true") and got.startswith("export LAIATH_TEST_GPU=1; "),
           f"host-helper: a remote exec wrapper gets the prefix unchanged (got {got!r})")
    print("SUITE host-helper OK")

def test_build_profile() -> None:
    """C4 / D20-D24: task builds carry line tables (env forced locally, exported in the remote wrapper),
    a changed target dir gets one BUILD-PROFILE-NOTE, build-laiath-api.md exports it before cargo."""
    vs = _vs_module()
    want = "line-tables-only"
    repo = _init_repo()
    scripts = repo / "scripts"
    scripts.mkdir()
    task = repo / ".laiath" / "tasks" / "bp-task"
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync = _write_script(scripts / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\n')
    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    seen = repo / "seen.txt"
    # Records only the case command; the device probe and other box calls are forwarded (the probe cache is keyed
    # on the box since HG-022, so the forward wrapper's probe does not cover this one).
    recorder = _write_script(scripts / "wrap.sh", '#!/bin/bash\ncase "$1" in *host-helper*) printf "%s" "$1" > '
                             '"$LAIATH_TEST_SEEN";; *) eval "$1";; esac\n')
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    envfile = repo / "env.txt"
    gpu_env_cmd = "echo cpd=$CARGO_PROFILE_RELEASE_DEBUG >> $LAIATH_TEST_FILE; exit 0"
    hh_cmd = "host-helper fakehelp -- echo CASE-RAN"
    _testset_with_cases(
        task,
        _CASE_WITH_CMD_TMPL.format(cid="L", cmd="echo cpd=$CARGO_PROFILE_RELEASE_DEBUG", evidence="")
        + _GPU_CASE_TMPL.format(cid="B", cmd=gpu_env_cmd, evidence="").replace("new: true", "new: false")
        + _GPU_CASE_TMPL.format(cid="H", cmd=hh_cmd, evidence="").replace("new: true", "new: false"))
    caller = {"CARGO_PROFILE_RELEASE_DEBUG": "full"}

    # local case env: forced over the caller value
    rc, out, err = _run(repo, "run", str(task), "L", env_extra=caller)
    rec = _share_recs(task, "L")[-1]
    log = Path(rec["artifact"]).read_text(encoding="utf-8")
    expect(rc == 0 and f"cpd={want}" in log and "cpd=full" not in log,
           f"build-profile: local case env has line-tables-only (rc={rc}, log={log!r}, err={err!r})")

    # at-base case env (gpu case through a forwarding exec wrapper)
    gpu_env = {**caller, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
               "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": envfile.as_posix(), "LAIATH_VALIDATION_BASE": base}
    rc, out, err = _run(repo, "run", str(task), "B", "--at-base", env_extra=gpu_env)
    lines = envfile.read_text(encoding="utf-8").splitlines() if envfile.exists() else []
    expect(rc == 0 and lines == [f"cpd={want}"],
           f"build-profile: at-base case env has line-tables-only (rc={rc}, lines={lines}, out={out!r}, err={err!r})")

    # remote wrapped: head and base argument strings
    args_by_role: dict[str, str] = {}
    for role, extra in (("head", []), ("base", ["--at-base"])):
        if seen.exists():
            seen.unlink()
        _run(repo, "run", str(task), "H", *extra, env_extra={
            **gpu_env, "LAIATH_GPU_EXEC": recorder, "LAIATH_TEST_SEEN": seen.as_posix()})
        args_by_role[role] = seen.read_text(encoding="utf-8") if seen.exists() else ""
    first = "export LAIATH_TEST_GPU=1; "
    second_names = (f"export CARGO_PROFILE_RELEASE_DEBUG={want}", "RUST_BACKTRACE=1", "RUST_LIB_BACKTRACE=0", "LAIATH_CASE_TAG=")
    expect(all(a.startswith(first) and all(n in a.split(";")[1] for n in second_names)
               and a.split(";")[1].startswith(" " + second_names[0]) for a in args_by_role.values())
           and all(args_by_role.values()),
           f"build-profile: remote wrapped exports it (got {args_by_role!r})")
    ok = True
    for a in args_by_role.values():
        pos = 0
        while (m := vs._HH_EXPORT_RE.match(a, pos)):
            pos = m.end()
        prefix = a[:pos]
        ok = ok and a[pos:] == hh_cmd and "$$" not in prefix and "$(" not in prefix and "echo" not in prefix
    expect(ok and all(args_by_role.values()),
           f"build-profile: remote prefix is export statements only (got {args_by_role!r})")

    # stamp note: a temp CARGO_TARGET_DIR that exists
    tgt = Path(_mkdtemp(prefix="vstatus-bp-target-"))
    stamp_env = {"CARGO_TARGET_DIR": str(tgt)}
    note = f"BUILD-PROFILE-NOTE target={tgt.as_posix()}"
    stamp = tgt / ".laiath-build-profile"
    rc1, out1, _ = _run(repo, "run", str(task), "L", env_extra=stamp_env)
    ok = f"{note} previous=none now={want}" in out1 and stamp.read_text(encoding="utf-8") == want
    rc2, out2, _ = _run(repo, "run", str(task), "L", env_extra=stamp_env)
    ok = ok and "BUILD-PROFILE-NOTE" not in out2
    stamp.write_text("full", encoding="utf-8")
    rc3, out3, _ = _run(repo, "run", str(task), "L", env_extra=stamp_env)
    ok = ok and f"{note} previous=full now={want}" in out3 and stamp.read_text(encoding="utf-8") == want
    expect(ok, f"build-profile: stamp note once (out1={out1!r}, out2={out2!r}, out3={out3!r})")
    missing = repo / "no-such-target"
    _run(repo, "run", str(task), "L", env_extra={"CARGO_TARGET_DIR": str(missing)})
    expect(not missing.exists(), "build-profile: a missing target dir is not created")

    # an external build after the stamp: a newer file under <target>/release
    (tgt / "release").mkdir()
    art = tgt / "release" / "laiath-api.exe"
    art.write_bytes(b"x")
    st = stamp.stat().st_mtime + 5
    os.utime(art, (st, st))
    rc4, out4, _ = _run(repo, "run", str(task), "L", env_extra=stamp_env)
    expect(f"{note} previous=external now={want}" in out4,
           f"build-profile: external build after stamp noted (out4={out4!r})")
    shutil.rmtree(tgt, ignore_errors=True)

    # the agent build doc exports it before the first cargo build line and carries the stamp check
    doc = (HERE.parents[2] / ".claude" / "commands" / "laiath" / "build-laiath-api.md").read_text(encoding="utf-8").splitlines()
    exp_i = next((i for i, l in enumerate(doc) if l.strip() == f"export CARGO_PROFILE_RELEASE_DEBUG={want}"), None)
    cargo_i = next((i for i, l in enumerate(doc) if re.match(r"\s*cargo build\b", l)), None)
    expect(exp_i is not None and cargo_i is not None and exp_i < cargo_i and any("BUILD-PROFILE-NOTE" in l for l in doc),
           f"build-profile: build-laiath-api exports before cargo (export line {exp_i}, first cargo build line {cargo_i})")
    print("SUITE build-profile OK")


def test_cotenant_reap() -> None:
    """C4: exit 75 + `BOX_GUARD_ABORT reason=cotenant` + $LAIATH_GPU_RECOVER -> recover once; reaped n>0 -> one re-run.
    Pre-fix: an exit-75 cotenant abort was always INCONCLUSIVE, with no recover call and no re-run."""
    probe = "echo level_zero:gpu:0:fake"
    driver = '#!/bin/bash\n' \
        'echo run >> "$CTL/runs.log"\n' \
        'n=$(wc -l < "$CTL/runs.log")\n' \
        'case "$(cat "$CTL/driver_mode")" in\n' \
        '  abort_once) if [ "$n" -le 1 ]; then echo "BOX_GUARD_ABORT reason=cotenant exit=75 pid=1"; exit 75; fi;\n' \
        '              echo "case ran"; exit 0;;\n' \
        '  abort_always) echo "BOX_GUARD_ABORT reason=cotenant exit=75 pid=1"; exit 75;;\n' \
        '  plain75) echo "some other abort"; exit 75;;\n' \
        'esac\n'
    recover = '#!/bin/bash\necho call >> "$CTL/recover.log"\ncat "$CTL/ensure_line"\n'

    def scenario(mode: str, ensure: str, use_recover: bool = True):
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "cot-task"
        ctl = repo / "ctl"
        ctl.mkdir()
        (ctl / "driver_mode").write_text(mode, encoding="utf-8")
        (ctl / "ensure_line").write_text(ensure + "\n", encoding="utf-8")
        case_sh = _write_script(repo / "case.sh", driver)
        rec_sh = _write_script(repo / "recover.sh", recover)
        _testset_with_cases(task, _GPU_CASE_TMPL.format(cid="T1", cmd=f"{case_sh}", evidence=""))
        env = {"CTL": ctl.as_posix(), "LAIATH_GPU_MACHINE": "t", "LAIATH_GPU_EXEC": "local", "LAIATH_GPU_PROBE": probe}
        if use_recover:
            env["LAIATH_GPU_RECOVER"] = rec_sh
        rc, out, err = _run(repo, "run", str(task), "T1", env_extra=env)
        recs = _share_recs(task, "T1")
        return rc, out, err, recs, len(_td_lines(ctl / "runs.log")), len(_td_lines(ctl / "recover.log"))

    rc, out, err, recs, runs, recov = scenario("abort_once", "ENSURE ok reaped n=1")
    expect(runs == 2 and recov == 1 and "COTENANT-REAPED case=T1 n=1" in out and "COTENANT-FOREIGN" not in out
           and len(recs) == 1 and recs[-1]["outcome"] == "PASS" and recs[-1]["artifact"].endswith("-rerun.log"),
           f"cotenant-reap: reaped n=1 re-run PASS recorded (rc={rc}, runs={runs}, recover={recov}, out={out!r}, err={err!r}, recs={recs})")

    rc, out, err, recs, runs, recov = scenario("abort_always", "ENSURE ok noop")
    expect(runs == 1 and recov == 1 and "COTENANT-FOREIGN case=T1" in out and "COTENANT-REAPED" not in out
           and len(recs) == 1 and recs[-1]["outcome"] == "INCONCLUSIVE"
           and recs[-1].get("inconclusive_reason") == "driver-inconclusive",
           f"cotenant-reap: noop no re-run inconclusive (rc={rc}, runs={runs}, recover={recov}, out={out!r}, recs={recs})")

    rc, out, err, recs, runs, recov = scenario("abort_always", "ENSURE ok reaped n=1")
    expect(runs == 2 and recov == 1 and "COTENANT-REAPED case=T1 n=1" in out
           and len(recs) == 1 and recs[-1]["outcome"] == "INCONCLUSIVE"
           and recs[-1].get("inconclusive_reason") == "driver-inconclusive",
           f"cotenant-reap: second abort inconclusive (rc={rc}, runs={runs}, recover={recov}, out={out!r}, recs={recs})")

    rc, out, err, recs, runs, recov = scenario("abort_always", "ENSURE ok reaped n=1", use_recover=False)
    expect(runs == 1 and recov == 0 and len(recs) == 1 and recs[-1]["outcome"] == "INCONCLUSIVE"
           and recs[-1].get("inconclusive_reason") == "driver-inconclusive",
           f"cotenant-reap: no recover env no recover (rc={rc}, runs={runs}, recover={recov}, out={out!r}, recs={recs})")

    rc, out, err, recs, runs, recov = scenario("plain75", "ENSURE ok reaped n=1")
    expect(runs == 1 and recov == 0 and "COTENANT-" not in out and len(recs) == 1
           and recs[-1]["outcome"] == "INCONCLUSIVE" and recs[-1].get("inconclusive_reason") == "driver-inconclusive",
           f"cotenant-reap: exit 75 without cotenant line no recover (rc={rc}, runs={runs}, recover={recov}, out={out!r}, recs={recs})")
    print("SUITE cotenant-reap OK")


# =============================================================================
# `at-base-inline` suite -- R1 at-base inline of the HEAD perf runner + C-BASEVAL (no GPU, no remote box)
#
# Termination: every spawn is one `validation_status.py run` (bounded by the runner's own flow: <= 1 stub server
# per point, 1 point, stopped by the runner; the stub exits by itself after STUB_MAX_S) or one `git worktree add`
# in fake_sync.sh; no loop re-invokes anything.
# =============================================================================

_PERF_NODE = "workloads/tests_e2e/test_perf_sweep.py::test_perf_sweep_bf16"
_PERF_PROFILE = {"model_dir": "m", "gguf": "m.gguf", "server_args": "--no-mtp --max-ctx 4096", "model_id": "stub",
                 "report_model": "stub", "report_group": "g"}
_PERF_FIX = HERE / "fixtures" / "perf_vs_base"
_PERF_TOKEN = ".laiath/scripts/perf_vs_base.py"


def _perf_repo() -> tuple[Path, str, str]:
    """(repo, base sha, head sha): the base commit has the tree the runner needs (server_echo, ci-profile resolver, a
    PERF-STUB profile, laiath/) but NOT the runner; the head commit adds `.laiath/scripts/perf_vs_base.py`."""
    real = SCRIPT.parents[2]
    repo = _init_repo()
    for rel in ("workloads/tests_e2e/server_echo.py", "workloads/ci-profiles/resolve_ci_profile.py"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(real / rel, repo / rel)
    (repo / "workloads" / "ci-profiles" / "PERF-STUB.json").write_text(json.dumps(_PERF_PROFILE), encoding="utf-8")
    (repo / "laiath").mkdir()
    (repo / "laiath" / "README.md").write_text("laiath\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base tree (no runner)")
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / ".laiath" / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT.parent / "perf_vs_base.py", repo / ".laiath" / "scripts" / "perf_vs_base.py")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "head adds the runner")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    return repo, base, head


def _perf_case_yaml(cid: str, cmd: str, pool: str = "perf-sweep") -> str:
    return (f"  - id: {cid}\n    title: t\n    provenance: {{pool: {pool}, pid: \"suite/perf/{cid}\", anchors: []}}\n"
            "    new: false\n    prompt_source: \"n/a - test fixture\"\n    tier: smoke\n    est_min: 1\n"
            "    machine: gpu\n    probe: skip\n    probe_reason: \"unit-test fixture, no box\"\n"
            f"    run: {{cmd: {json.dumps(cmd)}}}\n    pass: \"exit 0\"\n")


def _perf_env(tmp: Path, base: str, **extra: str) -> dict:
    """Fake box: local exec, fake sync (base tree = git worktree), C-INJECT stand-ins (cargo, server, pytest)."""
    scripts = tmp / "scripts"
    scripts.mkdir(exist_ok=True)
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    py = Path(sys.executable).as_posix()

    def arr(name: str) -> str:
        return json.dumps([py, (_PERF_FIX / name).as_posix()])

    env = {
        "LAIATH_GPU_EXEC": "local", "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_MACHINE": "testgpu",
        "LAIATH_GPU_SYNC": f"bash {(_PERF_FIX / 'fake_sync.sh').as_posix()}", "LAIATH_VALIDATION_BASE": base,
        "FAKE_SYNC_WORKTREE_ROOT": (tmp / "wts").as_posix(), "FAKE_SYNC_LOG": (tmp / "sync.log").as_posix(),
        "LAIATH_PERF_CARGO": arr("fake_cargo.py"), "LAIATH_PERF_SERVER_BIN": arr("stub_server.py"),
        "LAIATH_PERF_PYTEST": arr("fake_pytest.py"),
        "FAKE_CARGO_RECORD": (tmp / "cargo.jsonl").as_posix(), "FAKE_PYTEST_RECORD": (tmp / "pytest.jsonl").as_posix(),
        "STUB_RECORD": (tmp / "stub.json").as_posix(), "STUB_MAX_S": "120",
    }
    env.update(extra)
    return env


def test_at_base_inline() -> None:
    import base64
    import importlib
    import shlex
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        vs = _vs_module()
        PYP = importlib.import_module("validation_lint").PY_PORTABLE
    finally:
        sys.path.pop(0)
    real = SCRIPT.parents[2]
    # DA-3: the inlined payload is the HEAD blob (text-normalised like the git helper), never the working-tree file
    runner_bytes = subprocess.run(["git", "show", f"HEAD:{_PERF_TOKEN}"], cwd=real, capture_output=True,
                                  check=True).stdout.decode("utf-8").replace("\r\n", "\n").encode("utf-8")

    def row(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            print(f"FAIL: at-base-inline {name} {detail}", file=sys.stderr)
            sys.exit(1)
        print(f"at-base-inline {name} ok")

    # --- decodes-head-bytes: runner path token -> python-side decode of the HEAD file; interpreter word kept ----------
    tail = " --profile P --key K"
    out = vs._inline_perf_runner(f"{PYP} {_PERF_TOKEN}{tail}", real)
    m = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", out)
    row("decodes-head-bytes",
        _PERF_TOKEN not in out and out.startswith(PYP + ' -c "import base64;exec(compile(base64.b64decode(\'')
        and out.endswith("'exec'))\"" + tail) and m is not None and base64.b64decode(m.group(1)) == runner_bytes
        and len(out) < 30000 and "base64 -d" not in out and "$(echo" not in out
        and vs._inline_perf_runner(f"python3 {_PERF_TOKEN}{tail}", real).startswith('python3 -c "import base64;'),
        f"(len={len(out)})")

    # --- head-blob-not-worktree (F2): tmp repo, runner A committed, working copy edited to B -> payload decodes to A ---
    def decoded(cmd_text: str) -> bytes | None:
        mm = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", cmd_text)
        return base64.b64decode(mm.group(1)) if mm else None

    run_a = 'import sys\nprint("RUNNER-A-OK", sys.argv[1:])\n'
    run_b = 'print("RUNNER-B-WORKTREE")\n'
    repo_hb = _init_repo()
    try:
        (repo_hb / ".laiath" / "scripts").mkdir(parents=True)
        rp = repo_hb / _PERF_TOKEN
        rp.write_text(run_a, encoding="utf-8", newline="\n")
        _git(repo_hb, "add", "-A")
        _git(repo_hb, "commit", "-q", "-m", "runner A")
        rp.write_text(run_b, encoding="utf-8", newline="\n")
        out_hb = vs._inline_perf_runner(f"{PYP} {_PERF_TOKEN} --x", repo_hb)
        got = decoded(out_hb)
        row("head-blob-not-worktree",
            got == run_a.encode("utf-8") and got != run_b.encode("utf-8") and _PERF_TOKEN not in out_hb,
            f"decoded={got!r}")

        # --- remote-exec-quoting (F3, RT-12): remote_client_exec.sh shape: printf %q the cmd, then
        #     bash -c 'exec bash -lc "$1"' _ <q> re-parsed by a shell (what ssh does) runs the inlined cmd ---
        rp.write_text(run_a, encoding="utf-8", newline="\n")  # worktree == HEAD again; the payload is from HEAD anyway
        out_q = vs._inline_perf_runner(f"{PYP} {_PERF_TOKEN} --x", repo_hb)
        shim = repo_hb / "remote_shim.sh"
        shim.write_text(r'''q=$(printf %q "$CMD")
eval "bash -c 'exec bash -lc \"\$1\"' _ $q"
''', encoding="utf-8", newline="\n")
        pq = subprocess.run(["bash", shim.as_posix()], capture_output=True, text=True, encoding="utf-8",
                            errors="replace", env=dict(os.environ, CMD=out_q), timeout=60)
        row("remote-exec-quoting",
            pq.returncode == 0 and decoded(out_q) == run_a.encode("utf-8")
            and "RUNNER-A-OK ['--x']" in pq.stdout,
            f"rc={pq.returncode} out={pq.stdout!r} err={pq.stderr[-400:]!r}")
    finally:
        shutil.rmtree(repo_hb, ignore_errors=True)

    # --- base-values-scoped: only this case's at-base PASS records at the resolved base sha feed LAIATH_PERF_BASE ----
    with tempfile.TemporaryDirectory(prefix="vstatus-pvb-") as td:
        task = Path(td)
        (task / "runs").mkdir()
        B, B2 = "b" * 40, "c" * 40

        def rec(case: str, sha: str, log: str, text: str, outcome: str = "PASS", at_base: bool = True) -> dict:
            (task / "runs" / log).write_text(text, encoding="utf-8")
            r = {"case": case, "outcome": outcome, "artifact": str(task / "runs" / log), "commit": sha}
            if at_base:
                r["at_base"] = True
            return r

        recs = [
            rec("P1", B, "a1.log", "noise\nPERF_BASE m_1k=10.0\nPERF_BASE n_1k=5\nPERF_BASE z_1k=0\nPERF_BASE bad line\n"),
            rec("P1", B, "a2.log", "PERF_BASE m_1k=14.0\r\nPERF_BASE_MISSING key=P1\n"),
            rec("P2", B, "a3.log", "PERF_BASE m_1k=999\n"),
            rec("P1", B2, "a4.log", "PERF_BASE m_1k=888\n"),
            rec("P1", B, "a5.log", "PERF_BASE m_1k=777\n", outcome="FAIL"),
            rec("P1", B, "a6.log", "PERF_BASE m_1k=666\n", at_base=False),
        ]
        (task / "validation-runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")

        def vals(case: str, sha: str | None) -> dict | None:
            res = vs._perf_base_env(task, case, sha)
            if res == "":
                return None
            mm = re.fullmatch(r"export LAIATH_PERF_BASE=(.*); ", res)
            return json.loads(shlex.split(mm.group(1))[0]) if mm else {"unparsed": res}

        row("base-values-scoped",
            vals("P1", B) == {"m_1k": [10.0, 14.0], "n_1k": [5.0]}
            and vals("P2", B) == {"m_1k": [999.0]} and vals("P1", B2) == {"m_1k": [888.0]}
            and vals("P3", B) is None and vals("P1", "d" * 40) is None and vals("P1", None) is None
            and vs._perf_base_env(task / "nope", "P1", B) == "",
            f"P1@B={vals('P1', B)}")

        # a base measured on one box never feeds a head run on another (task 11-20 V23: gta74 + gta161 pooled)
        mrecs = [dict(rec("M1", B, "m1.log", "PERF_BASE t_1k=1132\n"), machine="box-a"),
                 dict(rec("M1", B, "m2.log", "PERF_BASE t_1k=1581\n"), machine="box-b")]
        (task / "validation-runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mrecs), encoding="utf-8")

        def mvals(machine: str | None) -> dict | None:
            res = vs._perf_base_env(task, "M1", B, machine)
            mm = re.fullmatch(r"export LAIATH_PERF_BASE=(.*); ", res)
            return json.loads(shlex.split(mm.group(1))[0]) if mm else None

        row("base-values-machine-scoped",
            mvals("box-b") == {"t_1k": [1581.0]} and mvals("box-a") == {"t_1k": [1132.0]}
            and mvals("box-c") is None and mvals(None) == {"t_1k": [1132.0, 1581.0]},
            f"b={mvals('box-b')} c={mvals('box-c')} none={mvals(None)}")

    # --- e2e: tmp repo, base commit without the runner, head commit with it; fake sync/exec; C-INJECT stand-ins -------
    repo, base, head = _perf_repo()
    tmp = Path(_mkdtemp(prefix="vstatus-pvb-env-"))
    try:
        task = repo / ".laiath" / "tasks" / "perf-task"
        runner_cmd = (f"{PYP} {_PERF_TOKEN} --profile PERF-STUB --test {_PERF_NODE} --points 1k --key P1 "
                      f"--model-dir {(tmp / 'models').as_posix()}")
        _testset_with_cases(task, _perf_case_yaml("P1", runner_cmd)
                            + _perf_case_yaml("P2", f"echo SEEN {_PERF_TOKEN}", pool="new"))

        def last(case: str) -> dict:
            return [r for r in _jl(task / "validation-runs.jsonl") if r.get("case") == case][-1]

        def log_text(r: dict) -> str:
            return Path(r["artifact"]).read_text(encoding="utf-8", errors="replace")

        def cargo_cwds(name: str) -> list[Path]:
            p = tmp / name
            return [Path(json.loads(ln)["cwd"]) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # base run: the base tree is a worktree at the base sha and has no runner file
        env1 = _perf_env(tmp, base, FAKE_CARGO_RECORD=(tmp / "cargo-base.jsonl").as_posix())
        rc, out, err = _run(repo, "run", str(task), "P1", "--at-base", env_extra=env1)
        r1 = last("P1")
        t1 = log_text(r1)
        sync_lines = (tmp / "sync.log").read_text(encoding="utf-8").splitlines()
        wt = tmp / "wts" / f"base-{base}"
        cw = cargo_cwds("cargo-base.jsonl")
        base_vals = dict(re.findall(r"^PERF_BASE (\S+)=(\S+)\s*$", t1, re.M))
        row("e2e-base-tree",
            rc == 0 and "PASS" in out and r1.get("at_base") is True and r1["outcome"] == "PASS" and r1["commit"] == base
            and sync_lines == [sync_lines[0]] and "sync_tree=base fallback=0" in sync_lines[0]
            and wt.is_dir() and not (wt / ".laiath" / "scripts" / "perf_vs_base.py").exists()
            and len(cw) == 2 and all(os.path.samefile(c, wt / "laiath") for c in cw)
            and (repo / ".laiath" / "scripts" / "perf_vs_base.py").exists(),
            f"rc={rc} out={out!r} err={err!r} sync={sync_lines} cargo={cw}")
        base_ok = (base_vals == {"ttft_warm_ms_1k": "100.0", "decode_tps_throttled_1k": "18.0",
                                 "decode_tps_unthrottled_1k": "20.0"}
                   and "PERF_RATIO" not in t1 and "PERF_VS_BASE" not in t1)
        row("base-record-has-perf-base", base_ok, f"base_vals={base_vals}\n{t1[-1500:]}")

        # head run: reads the base values from the at-base record, record carries the computed ratios
        env2 = _perf_env(tmp, base, FAKE_CARGO_RECORD=(tmp / "cargo-head.jsonl").as_posix(),
                         FAKE_PYTEST_METRICS=json.dumps({"ttft_warm_ms": 200.0, "decode_tps_throttled": 18.0,
                                                         "decode_tps_unthrottled": 40.0}))
        rc, out, err = _run(repo, "run", str(task), "P1", env_extra=env2)
        r2 = last("P1")
        t2 = log_text(r2)
        got = {p["metric"]: (p["value"], p["base"], p["ratio"]) for p in (r2.get("perf") or [])}
        row("e2e-base-then-head",
            base_ok and r1["outcome"] == "PASS" and r1.get("at_base") is True  # the base record the head run reads
            and rc == 0 and "PASS" in out and not r2.get("at_base") and r2["outcome"] == "PASS" and r2["commit"] == head
            and got == {"ttft_warm_ms_1k": (200.0, 100.0, 2.0), "decode_tps_throttled_1k": (18.0, 18.0, 1.0),
                        "decode_tps_unthrottled_1k": (40.0, 20.0, 2.0)}
            and "PERF_VS_BASE role=head ok=true" in t2 and "PERF_BASE_MISSING" not in t2
            and "sync_tree=head" in (tmp / "sync.log").read_text(encoding="utf-8").splitlines()[-1],
            f"rc={rc} out={out!r} err={err!r} perf={got}\n{t2[-1500:]}")

        # fallback: the worktree cannot be made -> SYNC-TREE-FALLBACK, head tree, the role is still base
        tmp_fb = tmp / "fb"
        tmp_fb.mkdir()
        env3 = _perf_env(tmp_fb, base, FAKE_SYNC_FAIL_WORKTREE="1")
        rc, out, err = _run(repo, "run", str(task), "P1", "--at-base", env_extra=env3)
        r3 = last("P1")
        t3 = log_text(r3)
        fb_lines = (tmp_fb / "sync.log").read_text(encoding="utf-8").splitlines()
        cw3 = [Path(json.loads(ln)["cwd"]) for ln in (tmp_fb / "cargo.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        row("e2e-fallback",
            rc == 0 and r3.get("at_base") is True and r3["commit"] == base and "sync_tree=base fallback=1" in fb_lines[0]
            and len(cw3) == 2 and all(os.path.samefile(c, repo / "laiath") for c in cw3)
            and re.search(r"^PERF_BASE ttft_warm_ms_1k=", t3, re.M) is not None
            and "PERF_RATIO" not in t3 and "PERF_VS_BASE" not in t3,
            f"rc={rc} out={out!r} err={err!r} sync={fb_lines}\n{t3[-1500:]}")

        # unchanged cmds: a non-runner cmd and the HEAD cmd keep the path; only the at-base runner token is inlined
        rc_a, out_a, err_a = _run(repo, "run", str(task), "P2", "--at-base",
                                  env_extra=_perf_env(tmp, base, FAKE_CARGO_RECORD=(tmp / "c2.jsonl").as_posix()))
        ta = log_text(last("P2"))
        rc_h, out_h, err_h = _run(repo, "run", str(task), "P2", env_extra=_perf_env(tmp, base))
        th = log_text(last("P2"))
        nofile = Path(_mkdtemp(prefix="vstatus-pvb-nofile-"))
        try:
            unchanged = (vs._inline_perf_runner("echo hi", real) == "echo hi"
                         and vs._inline_perf_runner(f"python3 {_PERF_TOKEN} --x", nofile) == f"python3 {_PERF_TOKEN} --x")
        finally:
            shutil.rmtree(nofile, ignore_errors=True)
        row("unchanged-cmds",
            unchanged and rc_a == 0 and rc_h == 0
            and "SEEN -c import base64;exec(compile(base64.b64decode('" in ta and _PERF_TOKEN not in ta
            and f"SEEN {_PERF_TOKEN}" in th and "import base64" not in th,
            f"rc_a={rc_a} rc_h={rc_h} err={err_a!r}{err_h!r}\n{ta[-300:]}\n{th[-300:]}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("SUITE at-base-inline OK")


# =============================================================================
# `capture-*` suites (dbg live-process skill: harness evidence capture, plan.md C4)
# =============================================================================

# Stub of `proc_snapshot.py` (LAIATH_CAPTURE_CMD seam): logs every call to $STUB_LOG, records whether the
# `--tree` pid is alive, answers with the `LIVE-CAPTURE` line. $STUB_<SUB>_SEQ = comma list of statuses per call.
_CAP_STUB = r'''
import json, os, sys, time
a = sys.argv[1:]
def opt(n):
    return a[a.index(n) + 1] if n in a else None
def alive(pid):
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
sub = a[0]
if sub == "sample":  # liveness sampler seam: a null sample (no result line); never logged
    sys.exit(0)
if sub == "reap":  # liveness reap seam: always clean; never logged
    print("LIVENESS-REAP status=clean pids=-")
    sys.exit(0)
out = opt("--out")
os.makedirs(out, exist_ok=True)
log = os.environ["STUB_LOG"]
n = sum(1 for l in open(log) if json.loads(l)["sub"] == sub) if os.path.exists(log) else 0
pid = opt("--tree")
open(log, "a").write(json.dumps({"sub": sub, "argv": a, "t": time.time(),
                                 "alive": alive(int(pid)) if pid else None}) + "\n")
seq = os.environ.get("STUB_" + sub.upper() + "_SEQ", "ok").split(",")
status = seq[min(n, len(seq) - 1)]
summ = os.path.join(out, "summary.json")
data = json.load(open(summ)) if os.path.exists(summ) else {}
data[sub] = status
json.dump(data, open(summ, "w"))
if sub == "hang":
    time.sleep(float(os.environ.get("STUB_HANG_SLEEP", "0")))  # bounded test knob: a slow hang capture
print("noise before the result line")
print("LIVE-CAPTURE kind=%s status=%s dir=%s summary=%s reason=-" % (sub, status, out, summ))
'''

_CAP_LINE_RE = re.compile(
    r"^\[validation_status\] CAPTURE kind=(\S+) status=(\S+) dir=(\S+) summary=(\S+) reason=(\S+)$", re.M)


def _cap_fixture(cases: dict[str, str], **env_more: str) -> tuple[Path, Path, dict, Path]:
    """Temp repo + task with one local case per `cases` item (id -> cmd) + the stub capture seam."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "cap-task"
    stub = repo / "stub_capture.py"
    stub.write_text(_CAP_STUB, encoding="utf-8")
    _testset_with_cases(task, "".join(_CASE_WITH_CMD_TMPL.format(cid=c, cmd=m, evidence="") for c, m in cases.items()))
    slog = repo / "stub.jsonl"
    env = {"LAIATH_CAPTURE_CMD": shlex.join([PY, stub.as_posix()]), "STUB_LOG": str(slog), **env_more}
    return repo, task, env, slog


def _stub_calls(slog: Path) -> list[dict]:
    if not slog.is_file():
        return []
    return [json.loads(l) for l in slog.read_text(encoding="utf-8").splitlines() if l.strip()]


def _case_log(task: Path, cid: str) -> str:
    return next((task / "runs").glob(f"{cid}-*.log")).read_text(encoding="utf-8")


def test_capture_timeout() -> None:
    repo, task, env, slog = _cap_fixture({"T1": "echo started; sleep 60", "T2": "echo started; sleep 60"})
    t0 = time.monotonic()
    rc, out, err = _run(repo, "run", str(task), "T1", "--timeout", "3", env_extra=env)
    elapsed = time.monotonic() - t0
    calls = _stub_calls(slog)
    log = _case_log(task, "T1")
    hang = [c for c in calls if c["sub"] == "hang"]
    argv = hang[0]["argv"] if hang else []
    expect(rc == 0 and "T1 INCONCLUSIVE exit=-1" in out and len(calls) == 1 and len(hang) == 1
           and hang[0]["alive"] is True and "--tree" in argv and argv[argv.index("--budget") + 1] == "5"
           and "-capture" in argv[argv.index("--out") + 1]
           and "CAPTURE kind=hang" in log and "TIMEOUT after" in log and "no stuck evidence" in log
           and log.index("CAPTURE kind=hang") < log.index("TIMEOUT after") and elapsed < 3 + 5 + 15,
           f"capture-timeout: capture ran before kill with target alive (rc={rc}, out={out!r}, err={err!r}, "
           f"calls={calls}, elapsed={elapsed:.1f}, log={log!r})")
    rec = _share_recs(task, "T1")[-1]
    m = _CAP_LINE_RE.search(log)
    cap = (rec.get("capture") or [{}])[0]
    expect(m is not None and rec["outcome"] == "INCONCLUSIVE" and str(rec.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence")
           and "stuck" not in rec and len(rec.get("capture") or []) == 1
           and (cap.get("kind"), cap.get("status"), cap.get("dir"), cap.get("summary")) == m.groups()[:4]
           and (repo / cap["summary"]).is_file() and "/T1-" in "/" + cap["dir"],
           f"capture-record: record field capture lists kind/status/dir (rec={rec.get('capture')}, line={m and m.group(0)})")
    # no script and no seam: refused immediately, outcome unchanged
    rc, out, err = _run(repo, "run", str(task), "T2", "--timeout", "2", env_extra={"LAIATH_CAPTURE_CMD": ""})
    log2 = _case_log(task, "T2")
    expect(rc == 0 and "T2 INCONCLUSIVE exit=-1" in out and "CAPTURE kind=hang status=refused" in log2
           and "reason=no-script" in log2 and len(_stub_calls(slog)) == 1,
           f"capture-timeout: missing script is refused with reason no-script (out={out!r}, log={log2!r})")


def test_capture_devlost() -> None:
    lost = "echo ZE_RESULT_ERROR_DEVICE_LOST; sleep 4; date +%s > ended.txt"
    repo, task, env, slog = _cap_fixture({
        "D1": lost,
        "D2": "echo SERVER_LOG side.log; : > side.log; (sleep 1; echo ZE_RESULT_ERROR_DEVICE_LOST >> side.log; sleep 5) & wait",
        "D3": lost,
    })
    rc, out, err = _run(repo, "run", str(task), "D1", env_extra=env)
    calls = _stub_calls(slog)
    log = _case_log(task, "D1")
    rec = _share_recs(task, "D1")[-1]
    expect(rc == 0 and rec["outcome"] == "PASS" and rec["exit_code"] == 0 and "TIMEOUT" not in log
           and [c["sub"] for c in calls] == ["hang", "gpu"] and calls[0]["alive"] is True
           and "--since" in calls[1]["argv"] and len(rec.get("capture") or []) == 1
           and rec["capture"][0]["kind"] == "devlost" and "CAPTURE kind=devlost" in log,
           f"capture-devlost: capture while alive, process not killed by watcher (rc={rc}, out={out!r}, err={err!r}, calls={calls}, rec={rec.get('capture')})")

    slog.unlink()
    rc, out, err = _run(repo, "run", str(task), "D2", env_extra=env)
    calls = _stub_calls(slog)
    log = _case_log(task, "D2")
    rec = _share_recs(task, "D2")[-1]
    expect(rc == 0 and rec["outcome"] == "PASS" and "DEVICE_LOST" not in log
           and [c["sub"] for c in calls] == ["hang", "gpu"] and calls[0]["alive"] is True
           and len(rec.get("capture") or []) == 1 and rec["capture"][0]["kind"] == "devlost",
           f"capture-devlost: server-log declared device-lost caught while alive (rc={rc}, out={out!r}, err={err!r}, calls={calls}, log={log!r})")

    slog.unlink()
    (repo / "ended.txt").unlink()
    rc, out, err = _run(repo, "run", str(task), "D3", env_extra={**env, "STUB_GPU_SEQ": "none,ok"})
    calls = _stub_calls(slog)
    rec = _share_recs(task, "D3")[-1]
    ended = float((repo / "ended.txt").read_text(encoding="utf-8").strip())
    gpu = [c for c in calls if c["sub"] == "gpu"]
    expect(rc == 0 and len(gpu) == 2 and gpu[0]["t"] < ended <= gpu[1]["t"]
           and len(rec.get("capture") or []) == 1 and rec["capture"][0]["kind"] == "devlost"
           and rec["capture"][0].get("gpu") == "ok",
           f"capture-devlost: late dump second pass (rc={rc}, err={err!r}, gpu={gpu}, ended={ended}, rec={rec.get('capture')})")
    expect(len(gpu) == 2 and all("--tree" in g["argv"] and g["argv"][g["argv"].index("--tree") + 1].isdigit()
                                 and "--case-tag" not in g["argv"] for g in gpu),
           "capture-devlost: local gpu capture passes the case pid")

    # RT-09: a device-lost line that arrives while the timeout capture runs adds no second hang capture
    repo2, task2, env2, slog2 = _cap_fixture({
        "D4": "sleep 2.5; echo ZE_RESULT_ERROR_DEVICE_LOST; sleep 30"})
    rc, out, err = _run(repo2, "run", str(task2), "D4", "--timeout", "2",
                        env_extra={**env2, "STUB_HANG_SLEEP": "3"})
    calls = _stub_calls(slog2)
    rec = _share_recs(task2, "D4")[-1]
    caps = rec.get("capture") or []
    print(f"  detail: rc={rc} err={err!r} calls={[c['sub'] for c in calls]} capture={caps}")
    expect(rc == 0 and rec["outcome"] == "INCONCLUSIVE" and [c["sub"] for c in calls] == ["hang", "gpu"]
           and [c["kind"] for c in caps] == ["hang", "devlost"] and caps[1].get("reason") == "hang-captured",
           "capture-devlost: device-lost during a timeout capture runs no second hang capture")


def test_capture_signal() -> None:
    repo, task, env, slog = _cap_fixture({
        "S1": "echo 'line 1: 4242 Segmentation fault (core dumped) ./server'; exit 1",
        "S2": "echo SERVER_LOG srv.log; echo 'x 77 Segmentation fault (core dumped)' > srv.log; exit 1",
        "N1": "echo thread x panicked at src/a.rs:1:1: assertion failed; exit 1",
        "N2": "echo Aborted: 3 requests failed; exit 1",
    })

    def excerpt_of(rec: dict) -> tuple[str, str]:
        capdir = repo / rec["capture"][0]["dir"] if rec.get("capture") else repo / "nope"
        ex, rr = capdir / "crash-excerpt.txt", capdir / "rerun.txt"
        return (ex.read_text(encoding="utf-8") if ex.is_file() else "",
                rr.read_text(encoding="utf-8") if rr.is_file() else "")

    rc, out, err = _run(repo, "run", str(task), "S1", env_extra=env)
    calls = _stub_calls(slog)
    log = _case_log(task, "S1")
    rec = _share_recs(task, "S1")[-1]
    excerpt, rerun = excerpt_of(rec)
    expect(rc == 0 and "S1 FAIL" in out and rec["outcome"] == "FAIL" and "CAPTURE kind=crash" in log
           and rec["capture"][0]["kind"] == "crash" and "Segmentation fault" in excerpt
           and "proc_snapshot.py crash" in rerun and [c["sub"] for c in calls] == ["gpu"],
           f"capture-signal: crash evidence collected and recorded (rc={rc}, out={out!r}, err={err!r}, rec={rec.get('capture')}, excerpt={excerpt!r}, rerun={rerun!r})")

    slog.unlink()
    rc, out, err = _run(repo, "run", str(task), "S2", env_extra=env)
    log = _case_log(task, "S2")
    rec = _share_recs(task, "S2")[-1]
    excerpt, _rerun = excerpt_of(rec)
    expect(rc == 0 and rec["outcome"] == "FAIL" and "Segmentation fault" not in log and "CAPTURE kind=crash" in log
           and "Segmentation fault (core dumped)" in excerpt and "srv.log" in excerpt,
           f"capture-signal: server-log declared crash collected (rc={rc}, out={out!r}, err={err!r}, excerpt={excerpt!r}, log={log!r})")

    slog.unlink()
    outs = [_run(repo, "run", str(task), c, env_extra=env) for c in ("N1", "N2")]
    recs = [_share_recs(task, c)[-1] for c in ("N1", "N2")]
    logs = [_case_log(task, c) for c in ("N1", "N2")]
    leftovers = [p for p in (task / "runs").rglob("crash-excerpt.txt") if p.parent.name.split("-")[0] in ("N1", "N2")]
    expect(all(o[0] == 0 and "FAIL" in o[1] for o in outs) and all(r["outcome"] == "FAIL" for r in recs)
           and all("CAPTURE" not in l for l in logs) and all("capture" not in r for r in recs)
           and not _stub_calls(slog) and not leftovers,
           f"capture-signal: plain test panic and driver Aborted text are not crashes (outs={outs!r}, recs={recs}, logs={logs!r})")


_REPO_ROOT = HERE.parents[2]
_LIVE_TARGETS = _REPO_ROOT / "skills" / "debug" / "live_capture" / "tests" / "targets"


def _build_rust(src: Path, out: Path) -> Path:
    exe = out / (src.stem + (".exe" if sys.platform == "win32" else ""))
    # debug-assertions=off: since Rust 1.78 plain `rustc` keeps the UB checks, so crash.rs's null `write_volatile`
    # panics (SIGABRT, "Aborted") instead of the SIGSEGV the target documents; the capture tests need the real fault.
    p = subprocess.run(["rustc", "-C", "debuginfo=line-tables-only", "-C", "debug-assertions=off",
                        "-o", str(exe), str(src)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    expect(p.returncode == 0 and exe.is_file(),
           f"capture-live: rustc builds {src.name} (rc={p.returncode}, err={p.stderr[-400:]!r})")
    return exe


def test_capture_live() -> None:
    """Opt-in (real tools): the real proc_snapshot.py through the harness timeout path on the compiled hang target."""
    why = _live_tools_missing()
    _skip_unless(not why, f"capture-live: {why}")
    work = Path(_mkdtemp(prefix="vstatus-capture-live-"))
    try:
        exe = _build_rust(_LIVE_TARGETS / "hang.rs", work)
        hb = work / "heartbeat.txt"
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "cap-task"
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="L1", cmd=f"{exe.as_posix()} {hb.as_posix()}", evidence=""))
        script = _REPO_ROOT / "skills" / "debug" / "live_capture" / "proc_snapshot.py"
        env = {"LAIATH_CAPTURE_CMD": shlex.join([PY, script.as_posix()]), "LAIATH_CAPTURE_BUDGET": "90"}
        rc, out, err = _run(repo, "run", str(task), "L1", "--timeout", "8", env_extra=env)
        log = _case_log(task, "L1")
        rec = _share_recs(task, "L1")[-1]
        cap = (rec.get("capture") or [{}])[0]
        summary = repo / cap["summary"] if cap.get("summary", "-") != "-" else repo / "nope"
        capdir = repo / cap.get("dir", "nope")
        stamps = [p.stat().st_mtime for p in capdir.rglob("*") if p.is_file()] if capdir.is_dir() else []
        hb_mtime = hb.stat().st_mtime if hb.is_file() else 0.0
        text = summary.read_text(encoding="utf-8", errors="replace") if summary.is_file() else ""
        expect(rc == 0 and cap.get("kind") == "hang" and cap.get("status") == "ok"
               and rec["outcome"] == "INCONCLUSIVE" and str(rec.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence")
               and "CAPTURE kind=hang status=ok" in log and "TIMEOUT after" in log
               and log.index("CAPTURE kind=hang") < log.index("TIMEOUT after")
               and "hang_worker" in text and bool(stamps) and hb_mtime > min(stamps),
               f"capture-live: stack artifact before kill (rc={rc}, out={out!r}, err={err!r}, cap={cap}, log={log[-600:]!r})")
        expect(summary.is_file() and "-capture/" in cap["summary"],
               f"capture-live: record names the artifact (cap={cap})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_crash_sidelog() -> None:
    """Opt-in (Linux): a background server crash that only a declared SERVER_LOG file holds is captured."""
    _skip_unless(sys.platform != "win32", "crash-sidelog: linux-only")
    why = _live_tools_missing(stack_tool=False)
    _skip_unless(not why, f"crash-sidelog: {why}")
    if sys.platform == "win32":
        print("SKIP: crash-sidelog linux-only")
        return
    work = Path(_mkdtemp(prefix="vstatus-crash-sidelog-"))
    try:
        exe = _build_rust(_LIVE_TARGETS / "crash.rs", work)
        driver = (f"echo SERVER_LOG side.log; bash -c '{exe.as_posix()} av; echo exit=$?' > side.log 2>&1 & "
                  "wait; echo connection lost; exit 1")
        repo, task, env, _slog = _cap_fixture({"K1": driver})
        rc, out, err = _run(repo, "run", str(task), "K1", env_extra=env)
        log = _case_log(task, "K1")
        rec = _share_recs(task, "K1")[-1]
        capdir = repo / rec["capture"][0]["dir"] if rec.get("capture") else repo / "nope"
        ex = capdir / "crash-excerpt.txt"
        excerpt = ex.read_text(encoding="utf-8") if ex.is_file() else ""
        expect(rc == 0 and rec["outcome"] == "FAIL" and "CAPTURE kind=crash" in log and "Segmentation fault" not in log
               and rec["capture"][0]["kind"] == "crash" and "Segmentation fault" in excerpt and "side.log" in excerpt,
               f"crash-sidelog: background server crash in a declared server log captured (rc={rc}, out={out!r}, err={err!r}, excerpt={excerpt!r}, log={log!r})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -----------------------------------------------------------------------------
# `capture-remote` / `capture-remote-live`: capture of a case run through a remote exec wrapper (plan.md C4, A5)
# -----------------------------------------------------------------------------

# Stub `proc_snapshot.py` shipped from the temp repo's skills dir: prints a bundle holding its own argv.
_REMOTE_STUB = r'''
import base64, sys
data = " ".join(sys.argv[1:]).encode()
print("=== FILE stub-ran.txt %d b64 ===" % len(data))
print(base64.b64encode(data).decode())
print("=== END 1 ===")
print("LIVE-CAPTURE kind=hang status=ok dir=- summary=- reason=-")
'''

# Fake exec wrapper ($1 = the command, stdin passed through). Every capture call (`--stdout-bundle`) is recorded
# as cap<n>.arg / cap<n>.stdin / cap<n>.alive (is the case process alive at that moment); CAP_HANG makes it sleep
# (pid in cap.pid), CAP_RUN runs the shipped script for real, else it prints $CAPREC/bundle.txt. The case call
# (`LAIATH_TEST_GPU=1`) is recorded as case<n>.arg. CAP_CD: the wrapper's working directory.
_CAPWRAP = r'''#!/bin/bash
R="$CAPREC"
[ -n "$CAP_CD" ] && cd "$CAP_CD"
case "$1" in
  *--stdout-bundle*)
    n=0; while [ -e "$R/cap$n.arg" ]; do n=$((n+1)); done
    printf '%s' "$1" > "$R/cap$n.arg"
    cat > "$R/cap$n.stdin"
    if [ -n "$CASE_PID_FILE" ] && kill -0 "$(cat "$CASE_PID_FILE" 2>/dev/null)" 2>/dev/null; then echo alive > "$R/cap$n.alive"; fi
    if [ -n "$CAP_HANG" ]; then echo $$ > "$R/cap.pid"; exec sleep 600; fi
    if [ -n "$CAP_RUN" ]; then eval "$1" < "$R/cap$n.stdin"; else cat "$R/bundle.txt"; fi
    ;;
  *LAIATH_TEST_GPU=1*)
    n=0; while [ -e "$R/case$n.arg" ]; do n=$((n+1)); done
    printf '%s' "$1" > "$R/case$n.arg"
    eval "$1"
    ;;
  *) eval "$1" ;;
esac
'''


def _sh_script(path: Path, body: str) -> str:
    """Write a bash script with LF endings; -> the `bash <path>` command string."""
    path.write_text(body, encoding="utf-8", newline="\n")
    return f"bash {path.as_posix()}"


def _bundle_text(files: dict[str, bytes], line: str) -> str:
    """A capture bundle in the plan.md C1 framing plus its closing LIVE-CAPTURE line."""
    out: list[str] = []
    for rel, data in files.items():
        out += [f"=== FILE {rel} {len(data)} b64 ===", base64.b64encode(data).decode("ascii")]
    out += [f"=== END {len(files)} ===", line]
    return "\n".join(out) + "\n"


def _remote_fixture(cases: dict[str, str], skills: bool = True, **env_more: str) -> tuple[Path, Path, Path, dict]:
    """Temp repo (with a stub live_capture skill dir + the real stacks.py when `skills`) + task with one new: false
    gpu case per `cases` item (`{REC}` in a cmd = the record dir) + the fake wrapper env."""
    repo = _init_repo()
    rec = repo / "caprec"
    rec.mkdir()
    if skills:
        live = repo / "skills" / "debug" / "live_capture"
        live.mkdir(parents=True)
        (live / "proc_snapshot.py").write_text(_REMOTE_STUB, encoding="utf-8")
        shutil.copy(HERE.parents[2] / "skills" / "debug" / "live_capture" / "stacks.py", live / "stacks.py")
    task = repo / ".laiath" / "tasks" / "capr-task"
    _testset_with_cases(task, "".join(
        _GPU_CASE_TMPL.format(cid=c, cmd=m.replace("{REC}", rec.as_posix()), evidence="").replace("new: true", "new: false")
        for c, m in cases.items()))
    wrap = _sh_script(repo / "capwrap.sh", _CAPWRAP)
    env = {"LAIATH_GPU_EXEC": wrap, "LAIATH_GPU_PROBE": "echo level_zero:gpu:0:fake", "LAIATH_GPU_MACHINE": "testgpu",
           "CAPREC": rec.as_posix(), **env_more}
    return repo, task, rec, env


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""


def _tar_names(stdin_b64: str) -> list[str]:
    try:
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(stdin_b64)), mode="r:gz") as tf:
            return sorted(tf.getnames())
    except (OSError, ValueError, tarfile.TarError):
        return []


def _gone(pid: int) -> bool:
    """True when `pid` is not running (a zombie counts as gone)."""
    if sys.platform.startswith("linux"):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
        except (OSError, IndexError):
            return True
    return not _vs_module()._pid_alive(pid)


def test_capture_remote() -> None:
    # --- row 1: a second exec call carries the case tag and ships the scripts; the bundle is split into the capdir
    repo, task, rec, env = _remote_fixture({"R1": "echo $$ > {REC}/case.pid; echo started; sleep 60"},
                                           CASE_PID_FILE="")
    env["CASE_PID_FILE"] = (rec / "case.pid").as_posix()
    summ = b'{"groups": [{"top": "hang_worker"}]}'
    (rec / "bundle.txt").write_text(_bundle_text(
        {"summary.json": summ, "s1-1.txt": b"frame hang_worker\n"},
        "LIVE-CAPTURE kind=hang status=ok dir=/remote/out summary=/remote/out/summary.json reason=-"),
        encoding="utf-8", newline="\n")
    rc, out, err = _run(repo, "run", str(task), "R1", "--timeout", "3", env_extra=env)
    case_arg = _read_text(rec / "case0.arg")
    cap_arg = _read_text(rec / "cap0.arg")
    m = re.match(r"export LAIATH_TEST_GPU=1; export CARGO_PROFILE_RELEASE_DEBUG=line-tables-only RUST_BACKTRACE=1 "
                 r"RUST_LIB_BACKTRACE=0 LAIATH_CASE_TAG=(\S+); export LAIATH_VALIDATION_ROLE=head; ", case_arg)
    tag = m.group(1) if m else "?"
    capdirs = list((task / "runs").glob("R1-*-capture"))
    capdir = capdirs[0] if capdirs else task / "nope"
    log = _case_log(task, "R1")
    r1 = _share_recs(task, "R1")[-1]
    names = _tar_names(_read_text(rec / "cap0.stdin"))
    expect(m is not None and ".pid" not in case_arg[:m.end()] and "$$" not in case_arg[:m.end()]
           and "export LAIATH_CAPTURE=1;" in cap_arg and f"hang --case-tag {tag} --stdout-bundle --budget 5" in cap_arg
           and "proc_snapshot.py" in names and "stacks.py" in names and not any(n.startswith("tests") for n in names)
           and (rec / "cap0.alive").is_file() and not (rec / "cap1.arg").exists()
           and (capdir / "summary.json").read_bytes() == summ and (capdir / "s1-1.txt").is_file()
           and "CAPTURE kind=hang status=ok" in log and log.index("CAPTURE kind=hang") < log.index("TIMEOUT after")
           and r1["outcome"] == "INCONCLUSIVE" and str(r1.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence")
           and "stuck" not in r1 and (r1.get("capture") or [{}])[0].get("kind") == "hang"
           and (r1.get("capture") or [{}])[0].get("summary", "").endswith("/summary.json"),
           f"capture-remote: second exec call with case tag, bundle split (rc={rc}, out={out!r}, err={err!r}, "
           f"case={case_arg!r}, cap={cap_arg!r}, names={names}, log={log!r}, rec={r1.get('capture')})")

    # --- row 2: a hung capture call is cut at budget + 10 s; the worker still owns the case group
    repo, task, rec, env = _remote_fixture({"H1": "echo started; sleep 60",
                                            "H2": "echo $$ > {REC}/case.pid; echo started; sleep 60"},
                                           LAIATH_CAPTURE_BUDGET="1", CAP_HANG="1")
    t0 = time.monotonic()
    rc, out, err = _run(repo, "run", str(task), "H1", "--timeout", "3", env_extra=env)
    elapsed = time.monotonic() - t0
    log = _case_log(task, "H1")
    r1 = _share_recs(task, "H1")[-1]
    hung = (rec / "cap.pid").read_text().strip() if (rec / "cap.pid").is_file() else ""
    owned = True
    if sys.platform != "win32":  # the wrapper's own pid is only a native pid on POSIX
        owned = bool(hung) and _gone(int(hung))
    if sys.platform != "win32":
        # detached worker: the job file's `child` keeps naming the case while the capture call hangs, and a worker
        # TERM then kills the case group (the capture call is not the in-flight child)
        repo2, task2, rec2, env2 = _remote_fixture({"H2": "echo $$ > {REC}/case.pid; echo started; sleep 60"},
                                                   LAIATH_CAPTURE_BUDGET="1", CAP_HANG="1")
        _run(repo2, "run", str(task2), "H2", "--timeout", "3", "--detach", "--max", "0", env_extra=env2)
        job_path = task2 / ".validation-job.json"
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and not (rec2 / "cap.pid").is_file():  # bounded: 40 s
            time.sleep(0.2)
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            job = {}
        child = job.get("child") or {}
        cap_pid = int(_read_text(rec2 / "cap.pid").strip() or 0)
        case_pid = int(_read_text(rec2 / "case.pid").strip() or 0)
        child_is_case = child.get("phase") == "case" and child.get("pid") not in (None, cap_pid)
        case_alive_then = case_pid > 1 and not _gone(case_pid)
        try:
            if job.get("pid"):
                os.kill(int(job["pid"]), signal.SIGTERM)
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not (case_pid > 1 and _gone(case_pid)):  # bounded: 20 s
                time.sleep(0.2)
            killed = case_pid > 1 and _gone(case_pid)
        finally:
            if cap_pid > 1:  # the cut-off-less capture wrapper left behind by the worker's exit
                try:
                    os.killpg(os.getpgid(cap_pid), signal.SIGKILL)
                except OSError:
                    pass
        owned = owned and child_is_case and case_alive_then and killed
    expect(rc == 0 and "H1 INCONCLUSIVE" in out and r1["outcome"] == "INCONCLUSIVE"
           and str(r1.get("inconclusive_reason")).startswith("timeout-no-stuck-evidence") and elapsed < 3 + 1 + 10 + 15
           and "CAPTURE kind=hang status=failed" in log and "reason=capture-timeout" in log and owned,
           f"capture-remote: hung capture call bounded, case group still owned (rc={rc}, out={out!r}, err={err!r}, "
           f"elapsed={elapsed:.1f}, owned={owned}, log={log!r})")

    # --- row 3: the scripts travel on stdin: synced tree (EXEC override, another wrapper cwd), at-base, local at-base
    repo, task, rec, env = _remote_fixture({"Y1": "echo started; sleep 60", "Y2": "echo started; sleep 60"},
                                           CAP_RUN="1", LAIATH_CAPTURE_BUDGET="5")
    synced = repo / "synced"
    other = repo / "elsewhere"
    synced.mkdir()
    other.mkdir()
    env["CAP_CD"] = other.as_posix()
    env["SYNCED_DIR"] = synced.as_posix()
    env["LAIATH_GPU_SYNC"] = _sh_script(
        repo / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\necho "EXEC cd $SYNCED_DIR && $LAIATH_CASE_CMD"\n')
    base = _git(repo, "rev-parse", "HEAD").stdout.strip()
    rc1, out1, err1 = _run(repo, "run", str(task), "Y1", "--timeout", "3", env_extra=env)
    rc2, out2, err2 = _run(repo, "run", str(task), "Y2", "--timeout", "3", "--at-base",
                           env_extra={**env, "LAIATH_VALIDATION_BASE": base})
    shipped = []
    for k, cid in enumerate(("Y1", "Y2")):
        cap_arg = _read_text(rec / f"cap{k}.arg")
        capdirs = list((task / "runs").glob(f"{cid}-*-capture"))
        ran = _stub_ran(capdirs)
        log = _case_log(task, cid)
        shipped.append("proc_snapshot.py" in _tar_names(_read_text(rec / f"cap{k}.stdin"))
                       and "live_capture" not in cap_arg and "skills/" not in cap_arg
                       and "$d/proc_snapshot.py" in cap_arg and ran.startswith("hang --case-tag " + cid)
                       and "--stdout-bundle" in ran and "Traceback" not in log
                       and "CAPTURE kind=hang status=ok" in log)
    recs_b = _share_recs(task, "Y2")[-1]
    # a local at-base run on a tree without the script: refused, outcome unchanged
    repo3, task3, rec3, env3 = _remote_fixture({"Z1": "echo started; sleep 60"}, skills=False)
    base3 = _git(repo3, "rev-parse", "HEAD").stdout.strip()
    env3.update(LAIATH_GPU_EXEC="local", LAIATH_VALIDATION_BASE=base3,
                LAIATH_GPU_SYNC=_sh_script(repo3 / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\n'))
    rc3, out3, err3 = _run(repo3, "run", str(task3), "Z1", "--timeout", "3", "--at-base", env_extra=env3)
    log3 = _case_log(task3, "Z1")
    expect(rc1 == 0 and rc2 == 0 and shipped == [True, True] and recs_b.get("at_base") is True
           and rc3 == 0 and "Z1 INCONCLUSIVE" in out3 and "CAPTURE kind=hang status=refused" in log3 and "reason=no-script" in log3,
           f"capture-remote: scripts shipped on stdin, synced and at-base trees (rc={rc1},{rc2},{rc3}, shipped={shipped}, "
           f"out={out1!r}{out2!r}{out3!r}, err={err1!r}{err2!r}{err3!r}, log3={log3!r})")


def test_capture_remote_live() -> None:
    """Opt-in (Linux, real tools): the real proc_snapshot.py shipped on stdin through a `cd /; exec bash -c` wrapper
    finds the tagged hang target by /proc environ and saves its stacks before the harness kills the case."""
    _skip_unless(sys.platform.startswith("linux"), "capture-remote-live: linux-only")
    why = _live_tools_missing()
    _skip_unless(not why, f"capture-remote-live: {why}")
    if not sys.platform.startswith("linux"):
        print("SKIP: capture-remote-live linux-only")
        return
    work = Path(_mkdtemp(prefix="vstatus-capture-remote-live-"))
    try:
        exe = _build_rust(_LIVE_TARGETS / "hang.rs", work)
        hb = work / "heartbeat.txt"
        repo, task, rec, env = _remote_fixture({"W1": f"{exe.as_posix()} {hb.as_posix()}"}, skills=False)
        shutil.copytree(_REPO_ROOT / "skills" / "debug" / "live_capture", repo / "skills" / "debug" / "live_capture",
                        ignore=shutil.ignore_patterns("tests", "__pycache__"))
        synced = repo / "synced"
        synced.mkdir()
        env["EXEC_DIR"] = synced.as_posix()
        env["LAIATH_GPU_EXEC"] = _sh_script(repo / "livewrap.sh", '#!/bin/bash\ncd /\nexec bash -c "$1"\n')
        env["LAIATH_GPU_SYNC"] = _sh_script(
            repo / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\necho "EXEC cd $EXEC_DIR && $LAIATH_CASE_CMD"\n')
        env["LAIATH_CAPTURE_BUDGET"] = "90"
        t0 = time.time()
        rc, out, err = _run(repo, "run", str(task), "W1", "--timeout", "8", env_extra=env)
        log = _case_log(task, "W1")
        capdirs = list((task / "runs").glob("W1-*-capture"))
        summary = _read_text(capdirs[0] / "summary.json") if capdirs else ""
        hb_mtime = hb.stat().st_mtime if hb.is_file() else 0.0
        expect(rc == 0 and "CAPTURE kind=hang status=ok" in log and "TIMEOUT after" in log
               and log.index("CAPTURE kind=hang") < log.index("TIMEOUT after")
               and "hang_worker" in summary and hb_mtime > t0 + 8,
               f"capture-remote-live: tagged case captured through the wrapper (rc={rc}, out={out!r}, err={err!r}, "
               f"hb={hb_mtime - t0:.1f}s, summary={summary[:300]!r}, log={log[-600:]!r})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -----------------------------------------------------------------------------
# `autoinstall-harness` / `autoinstall-harness-live`: the dbg-tools auto-install switch on the harness paths (plan K6)
# -----------------------------------------------------------------------------

_AI_ENV = "LAIATH_DBG_AUTOINSTALL"
# The shipped stub also reports the switch value it sees (`ai=<value|unset>`) inside stub-ran.txt.
_AI_REMOTE_STUB = _REMOTE_STUB.replace(
    'data = " ".join(sys.argv[1:]).encode()',
    'import os\ndata = (" ".join(sys.argv[1:]) + " ai=" + os.environ.get("LAIATH_DBG_AUTOINSTALL", "unset")).encode()')
# The local capture seam stub, extended to log the switch value it inherited.
_AI_CAP_STUB = _CAP_STUB.replace(
    '"alive": alive(int(pid)) if pid else None}',
    '"alive": alive(int(pid)) if pid else None, "ai": os.environ.get("LAIATH_DBG_AUTOINSTALL")}')
assert _AI_REMOTE_STUB != _REMOTE_STUB and _AI_CAP_STUB != _CAP_STUB


@contextlib.contextmanager
def _ai_unset():
    """The suite sets its own switch values: an outer one must not leak into a row (restored after)."""
    saved = os.environ.pop(_AI_ENV, None)
    try:
        yield
    finally:
        os.environ.pop(_AI_ENV, None)
        if saved is not None:
            os.environ[_AI_ENV] = saved


def _stub_ran(capdirs: list) -> str:
    """stub-ran.txt of the remote stub: in the capture dir, or in its `evidence-<n>` subdir (liveness watcher)."""
    hits = sorted(capdirs[0].rglob("stub-ran.txt")) if capdirs else []
    return _read_text(hits[0]) if hits else ""


def _ai_remote_run(case_cmd: str, **env_more: str) -> dict:
    """One 3 s timeout run of a gpu case through the recording wrapper with the real remote command executed (CAP_RUN)
    against a stub proc_snapshot.py that reports the switch value. `BOX_ENV` (a line) is put in front of the wrapper
    body: the box owner's own environment. -> the recorded remote commands + what the stub saw."""
    box_env = env_more.pop("BOX_ENV", "")
    repo, task, rec, env = _remote_fixture({"A1": case_cmd}, CAP_RUN="1", LAIATH_CAPTURE_BUDGET="5", **env_more)
    (repo / "skills" / "debug" / "live_capture" / "proc_snapshot.py").write_text(_AI_REMOTE_STUB, encoding="utf-8")
    if box_env:
        env["LAIATH_GPU_EXEC"] = _sh_script(
            repo / "boxwrap.sh", _CAPWRAP.replace("#!/bin/bash\n", "#!/bin/bash\n" + box_env + "\n", 1))
    rc, out, err = _run(repo, "run", str(task), "A1", "--timeout", "3", env_extra=env)
    capdirs = list((task / "runs").glob("A1-*-capture"))
    return {"rc": rc, "out": out, "err": err, "cap": _read_text(rec / "cap0.arg"), "case": _read_text(rec / "case0.arg"),
            "ran": _stub_ran(capdirs), "rec": rec}


def _ai_real_exec_env(root: Path, exec_script: Path, box_env: str = "", helper: str | None = None) -> dict:
    """Env overrides that make the CI exec wrapper `remote_client_exec.sh` run on this machine (RT-22): a fake `ssh` (runs its
    last argument with `bash -c`, stdin passed through) and a fake `docker exec` (drops `exec`, an optional `-i` and the
    container name, runs `box_env` then the rest) on PATH. `box_env` (e.g. `export LAIATH_DBG_AUTOINSTALL=0;`) is the
    container's own environment. `helper` installs `<HOME>/.harness-host-helpers/current/<helper>` (touches
    `<root>/helper.ran`, skips its args up to `--`, execs the rest). Written fresh: no CI tooling test code is imported."""
    fakebin = root / "fakebin"
    fakebin.mkdir(parents=True, exist_ok=True)
    scripts = {
        "ssh": '#!/bin/bash\nlast="${!#}"\nexec bash -c "$last"\n',
        "docker": ('#!/bin/bash\n[ "$1" = exec ] || exit 2\nshift\n'
                   'while [ "$1" = -i ] || [ "$1" = -e ]; do [ "$1" = -e ] && shift; shift; done\nshift\n'
                   f'{box_env}\nexec "$@"\n'),
    }
    home = root / "home"
    home.mkdir(parents=True, exist_ok=True)
    # The wrapper runs the command under `bash -lc`: a login shell may rebuild PATH, so the interpreter's dir is
    # put back by the home profile (absolute path; msys form on Windows).
    pydir = Path(sys.executable).parent.as_posix()
    if sys.platform == "win32" and len(pydir) > 1 and pydir[1] == ":":
        pydir = "/" + pydir[0].lower() + pydir[2:]
    (home / ".profile").write_text(f'export PATH="{pydir}:$PATH"\n', encoding="utf-8", newline="\n")
    if helper:
        hdir = home / ".harness-host-helpers" / "current"
        hdir.mkdir(parents=True, exist_ok=True)
        scripts_h = ('#!/bin/bash\ntouch "' + (root / "helper.ran").as_posix() + '"\n'
                     'while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done\nshift\nexec "$@"\n')
        (hdir / helper).write_text(scripts_h, encoding="utf-8", newline="\n")
        os.chmod(hdir / helper, 0o755)
    for name, body in scripts.items():
        (fakebin / name).write_text(body, encoding="utf-8", newline="\n")
        os.chmod(fakebin / name, 0o755)
    key = root / "key"
    key.write_text("", encoding="utf-8")
    return {"LAIATH_GPU_EXEC": f"bash {exec_script.as_posix()}",
            "PATH": str(fakebin) + os.pathsep + os.environ.get("PATH", ""),
            "REMOTE_CLIENT_INFO": "fake@localhost", "REMOTE_CLIENT_CONTAINER": "harness-rc-test",
            "REMOTE_CLIENT_SSH_KEY": key.as_posix(), "HOME": str(home)}


def test_autoinstall_harness() -> None:
    sleep_case = "echo started; sleep 60"
    form = 'export LAIATH_DBG_AUTOINSTALL="${LAIATH_DBG_AUTOINSTALL-1}"; '
    with _ai_unset():
        # --- remote-default-on (D23): install is on by default, the remote env's own value wins
        d = _ai_remote_run(sleep_case)
        expect(f"export LAIATH_CAPTURE=1; {form}d=$(mktemp -d)" in d["cap"]
               and d["ran"].startswith("hang --case-tag") and d["ran"].endswith("ai=1"),
               f"autoinstall-harness: remote-default-on (unset locally -> the ${{..-1}} form in the remote capture "
               f"command, the shipped script sees 1; rc={d['rc']}, cap={d['cap']!r}, ran={d['ran']!r}, err={d['err']!r})")
        # --- remote-case-on: the remote case command carries it too, export-only, right before the case cmd
        expect(re.search(r"LAIATH_CASE_TAG=\S+; export LAIATH_VALIDATION_ROLE=head; " + re.escape(form) + r"echo started",
                         d["case"]) is not None
               and d["case"].count("LAIATH_DBG_AUTOINSTALL") == 2,
               f"autoinstall-harness: remote-case-on (remote case command: the export before the case cmd; "
               f"case={d['case']!r})")
        # a local exec wrapper adds nothing to the case command: its environment is the harness's own
        loc = _ai_remote_run("echo ai=${LAIATH_DBG_AUTOINSTALL-unset} > {REC}/ai.txt", LAIATH_GPU_EXEC="local")
        seen = _read_text(loc["rec"] / "ai.txt").strip()
        expect(seen == "ai=unset" and not loc["case"],
               f"autoinstall-harness: remote-case-off-local (exec wrapper local: no export in the case; "
               f"seen={seen!r}, rc={loc['rc']}, err={loc['err']!r})")

        # --- remote-explicit-on: the box owner's value wins, unset there means on
        d = _ai_remote_run(sleep_case, **{_AI_ENV: "1"})
        expect(f"export LAIATH_CAPTURE=1; {form}d=$(mktemp -d)" in d["cap"]
               and f"export LAIATH_VALIDATION_ROLE=head; {form}echo started" in d["case"] and d["ran"].endswith("ai=1"),
               f"autoinstall-harness: remote-explicit-on (=1 -> the ${{..-1}} form in both remote commands; "
               f"cap={d['cap']!r}, case={d['case']!r}, ran={d['ran']!r}, err={d['err']!r})")

        # --- remote-explicit-off, plus the K2 set decided by the helper (unset and empty are on, D23)
        d = _ai_remote_run(sleep_case, **{_AI_ENV: "0"})
        vs = _vs_module()
        got = {}
        for v in (None, "", "0", "off", "no", "false", "1", "on", "YES", "True"):
            if v is None:
                os.environ.pop(_AI_ENV, None)
            else:
                os.environ[_AI_ENV] = v
            got[v] = vs._remote_autoinstall_export() == form
        os.environ.pop(_AI_ENV, None)
        expect("export LAIATH_CAPTURE=1; export LAIATH_DBG_AUTOINSTALL=0; d=$(mktemp -d)" in d["cap"] and d["ran"].endswith("ai=0")
               and got == {None: True, "": True, "0": False, "off": False, "no": False, "false": False,
                           "1": True, "on": True, "YES": True, "True": True},
               f"autoinstall-harness: remote-explicit-off (=0 -> =0; K2 set decides the helper; got={got}, "
               f"cap={d['cap']!r}, ran={d['ran']!r})")

        # --- remote-box-off: local =1 but the box's own environment says 0 -> the stub sees 0
        d = _ai_remote_run(sleep_case, BOX_ENV="export LAIATH_DBG_AUTOINSTALL=0", **{_AI_ENV: "1"})
        expect(d["ran"].endswith("ai=0") and form in d["cap"],
               f"autoinstall-harness: remote-box-off (box value 0 wins over local =1; ran={d['ran']!r}, "
               f"cap={d['cap']!r}, err={d['err']!r})")

        # --- local-inherits: the local capture child gets the harness env unchanged (unset stays unset = on per K2)
        repo, task, env, slog = _cap_fixture({"T1": "echo started; sleep 60", "T2": "echo started; sleep 60"})
        (repo / "stub_capture.py").write_text(_AI_CAP_STUB, encoding="utf-8")
        rc1, out1, err1 = _run(repo, "run", str(task), "T1", "--timeout", "3", env_extra=env)
        rc2, out2, err2 = _run(repo, "run", str(task), "T2", "--timeout", "3", env_extra={**env, _AI_ENV: "0"})
        hang = [c for c in _stub_calls(slog) if c["sub"] == "hang"]
        expect(rc1 == 0 and rc2 == 0 and [c.get("ai") for c in hang] == [None, "0"],
               f"autoinstall-harness: local-inherits (stub sees unset, then 0; rc={rc1},{rc2}, "
               f"ai={[c.get('ai') for c in hang]}, err={err1!r}{err2!r})")

        # --- install-inside-budget: a capture that never ends (install-sized sleep) is killed at budget + 10 s
        repo, task, env, slog = _cap_fixture({"B1": "echo started; sleep 60"}, STUB_HANG_SLEEP="60",
                                             LAIATH_CAPTURE_BUDGET="3")
        (repo / "stub_capture.py").write_text(_AI_CAP_STUB, encoding="utf-8")
        t0 = time.monotonic()
        rc, out, err = _run(repo, "run", str(task), "B1", "--timeout", "2", env_extra=env)
        elapsed = time.monotonic() - t0
        log = _case_log(task, "B1")
        expect(rc == 0 and "CAPTURE kind=hang status=failed" in log and "reason=capture-timeout" in log
               and elapsed < 2 + 3 + 10 + 5,
               f"autoinstall-harness: install-inside-budget (capture cut at budget+10 -> capture-timeout; "
               f"rc={rc}, elapsed={elapsed:.1f}, err={err!r}, log={log!r})")


def _ai_live_refusal() -> str | None:
    """The live suite installs real packages: only inside a throwaway container, one row group per container."""
    if os.environ.get("LAIATH_AI_CONTAINER") != "1":
        return "refused: LAIATH_AI_CONTAINER=1 is not set (installs real packages; run only in a throwaway container)"
    if os.environ.get("LAIATH_AI_ROW") not in ("local", "remote"):
        return "refused: LAIATH_AI_ROW must be local or remote (one fresh container per row group)"
    if not sys.platform.startswith("linux"):
        return "refused: linux-only"
    return None


def _ai_marker_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "laiath-dbgtools" / "autoinstall"


def _ai_gdb_entry(summary: Path) -> dict:
    """`preflight.autoinstall.tools.gdb` of a capture dir summary.json ({} when missing)."""
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
        return data["preflight"]["autoinstall"]["tools"]["gdb"] or {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _ai_copy_capture_skill(repo: Path) -> None:
    """The remote rows' temp repo gets the capture scripts without `liveness_judge.py`, like the local rows' bare temp
    repo: the sampler stays off and the `--timeout` cap takes the plain hang capture (`_Capture.on_timeout`). With
    the sampler on, `_Liveness.on_timeout` also captures once at every cap, hang.rs's heartbeat I/O progress or not."""
    shutil.copytree(_REPO_ROOT / "skills" / "debug" / "live_capture", repo / "skills" / "debug" / "live_capture",
                    ignore=shutil.ignore_patterns("tests", "__pycache__", "liveness_judge.py"))


def test_autoinstall_harness_live() -> None:
    """Opt-in, throwaway root container with gdb/elfutils/procps absent (rustc + g++ present):
    LAIATH_AI_ROW=local (container 1) or remote (container 2); LAIATH_CAPTURE_BUDGET=150."""
    why = _ai_live_refusal()
    _skip_unless(not why, f"autoinstall-harness-live: {why}")
    if why:
        print(f"REFUSED: autoinstall-harness-live: {why}")
        sys.exit(3)
    row = os.environ["LAIATH_AI_ROW"]
    work = Path(_mkdtemp(prefix="vstatus-autoinstall-live-"))
    marker = _ai_marker_dir() / "gdb.json"
    try:
        with _ai_unset():
            expect(shutil.which("gdb") is None and not marker.exists(),
                   f"autoinstall-harness-live: fresh container (gdb absent, no marker; gdb={shutil.which('gdb')}, "
                   f"marker={marker.exists()})")
            exe = _build_rust(_LIVE_TARGETS / "hang.rs", work)
            script = _REPO_ROOT / "skills" / "debug" / "live_capture" / "proc_snapshot.py"
            if row == "local":
                hb = work / "heartbeat.txt"
                repo = _init_repo()
                task = repo / ".laiath" / "tasks" / "cap-task"
                _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(
                    cid="L1", cmd=f"{exe.as_posix()} {hb.as_posix()}", evidence=""))
                env = {"LAIATH_CAPTURE_CMD": shlex.join([PY, script.as_posix()]), "LAIATH_CAPTURE_BUDGET": "150"}
                rc, out, err = _run(repo, "run", str(task), "L1", "--timeout", "8", env_extra=env)
                log = _case_log(task, "L1")
                rec = _share_recs(task, "L1")[-1]
                cap = (rec.get("capture") or [{}])[0]
                summary = repo / cap["summary"] if cap.get("summary", "-") != "-" else repo / "nope"
                text = _read_text(summary)
                entry = _ai_gdb_entry(summary)
                expect(rc == 0 and "CAPTURE kind=hang status=ok" in log and "TIMEOUT after" in log
                       and entry.get("result") == "installed" and "hang_worker" in text and marker.is_file(),
                       f"autoinstall-harness-live: local (hang capture installed gdb and has stacks; rc={rc}, "
                       f"entry={entry}, marker={marker.is_file()}, err={err!r}, log={log[-600:]!r})")
                return
            # row == "remote": a local forward wrapper stands in for the shared box (own `cd /` + bash -c, no env change)
            cases = {f"W{i}": f"{exe.as_posix()} {(work / f'hb{i}.txt').as_posix()}" for i in (1, 2, 3)}
            repo, task, rec, env = _remote_fixture(cases, skills=False)
            _ai_copy_capture_skill(repo)
            synced = repo / "synced"
            synced.mkdir()
            env["EXEC_DIR"] = synced.as_posix()
            env["LAIATH_GPU_EXEC"] = _sh_script(repo / "livewrap.sh", '#!/bin/bash\ncd /\nexec bash -c "$1"\n')
            env["LAIATH_GPU_SYNC"] = _sh_script(
                repo / "sync.sh", '#!/bin/bash\necho "SYNCED $LAIATH_SYNC_COMMIT"\necho "EXEC cd $EXEC_DIR && $LAIATH_CASE_CMD"\n')
            env["LAIATH_CAPTURE_BUDGET"] = "150"

            def run_case(cid: str, **more: str) -> tuple[int, str, dict, str]:
                rc, out, err = _run(repo, "run", str(task), cid, "--timeout", "8", env_extra={**env, **more})
                capdirs = list((task / "runs").glob(f"{cid}-*-capture"))
                summ = capdirs[0] / "summary.json" if capdirs else task / "nope"
                return rc, _case_log(task, cid), _ai_gdb_entry(summ), _read_text(summ)

            rc, log, entry, _t = run_case("W1")
            expect(rc == 0 and ("CAPTURE kind=hang status=ok " in log or "CAPTURE kind=hang status=partial " in log)
                   and entry.get("result") == "disabled"
                   and shutil.which("gdb") is None and not marker.exists(),
                   f"autoinstall-harness-live: remote-off (switch unset -> disabled, gdb still absent; rc={rc}, "
                   f"entry={entry}, gdb={shutil.which('gdb')}, marker={marker.exists()}, log={log[-400:]!r})")
            rc, log, entry, text = run_case("W2", **{_AI_ENV: "1"})
            expect(rc == 0 and "CAPTURE kind=hang status=ok" in log and entry.get("result") == "installed"
                   and marker.is_file() and "hang_worker" in text,
                   f"autoinstall-harness-live: remote-on (local =1 -> installed, marker outlived the remote temp dir; "
                   f"rc={rc}, entry={entry}, marker={marker.is_file()}, log={log[-400:]!r})")
            rm = subprocess.run(["apt-get", "remove", "-y", "gdb"], capture_output=True, text=True, timeout=180,
                                encoding="utf-8", errors="replace")
            expect(rm.returncode == 0 and shutil.which("gdb") is None,
                   f"autoinstall-harness-live: gdb removed for the marker row (rc={rm.returncode}, err={rm.stderr[-300:]!r})")
            rc, log, entry, _t = run_case("W3", **{_AI_ENV: "1"})
            expect(rc == 0 and entry.get("result") == "skipped" and entry.get("reason") == "marker"
                   and shutil.which("gdb") is None,
                   f"autoinstall-harness-live: remote-marker (marker -> skipped, no second install; rc={rc}, "
                   f"entry={entry}, gdb={shutil.which('gdb')}, log={log[-400:]!r})")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# -----------------------------------------------------------------------------
# `autoinstall-harness-job`: the harness-test job's container shape, one row per container (plan K7, `Harness-test trace
# (R5)`, V11; driver `lnx_autoinstall.sh harness-job`). Opt-in, throwaway containers only.
# -----------------------------------------------------------------------------

_AI_JOB_ROWS = ("job-local", "job-local-again", "job-image", "job-nopasswd", "job-remote-default")


def _ai_job_refusal() -> str | None:
    """Real installs, a fake /usr/local/sbin/apt-get and a /proc scan: only inside a throwaway container, one row each."""
    if os.environ.get("LAIATH_AI_CONTAINER") != "1":
        return "refused: LAIATH_AI_CONTAINER=1 is not set (installs real packages; run only in a throwaway container)"
    if os.environ.get("LAIATH_AI_ROW") not in _AI_JOB_ROWS:
        return f"refused: LAIATH_AI_ROW must be one of {', '.join(_AI_JOB_ROWS)} (one fresh container per row)"
    if not sys.platform.startswith("linux"):
        return "refused: linux-only"
    return None


def _ai_job_run(repo: Path, *args: str, env_extra: dict | None = None) -> tuple[int, str, str]:
    """`_run` without its `LAIATH_CAPTURE_BUDGET=5` default and without dropping LAIATH_HEADLESS_GOAL: the job's own env
    reaches the case (budget unset -> the product default 90). Same other pops as `_run`."""
    assert "LAIATH_CAPTURE_BUDGET" not in (env_extra or {}), "the job rows run the default budget"
    env = os.environ.copy()
    env.pop("LAIATH_CAPTURE_BUDGET", None)
    for key in ("LAIATH_VALIDATION_BASE", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE", "LAIATH_GPU_PROBE",
                "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
        env.pop(key, None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run([PY, str(SCRIPT), *args], cwd=repo, capture_output=True, text=True, env=env, encoding="utf-8")
    return proc.returncode, proc.stdout, proc.stderr


def _ai_job_summary(repo: Path, task: Path, cid: str) -> tuple[Path, str, dict]:
    """The capture dir `summary.json` of the case's last record -> (path, raw text, parsed or {})."""
    summary = repo / "nope"
    recs = _share_recs(task, cid)
    if recs:
        cap = (recs[-1].get("capture") or [{}])[0]
        if cap.get("summary", "-") != "-":
            summary = repo / cap["summary"]
    if not summary.is_file():
        found = sorted((task / "runs").glob(f"{cid}-*-capture/summary.json"))
        summary = found[-1] if found else summary
    text = _read_text(summary)
    try:
        return summary, text, json.loads(text)
    except ValueError:
        return summary, text, {}


def _ai_job_proc_hits() -> list[str]:
    """/proc/*/cmdline entries of a stray fake apt-get or `sleep 1000` (own pid excluded)."""
    hits = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmdline = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if "apt-get" in cmdline or "sleep 1000" in cmdline:
            hits.append(f"{d.name}:{cmdline[:80]}")
    return hits


def test_autoinstall_harness_job() -> None:
    """One row per fresh container (LAIATH_AI_ROW), the harness-test job's shape, the default capture budget."""
    why = _ai_job_refusal()
    _skip_unless(not why, f"autoinstall-harness-job: {why}")
    if why:
        print(f"REFUSED: autoinstall-harness-job: {why}")
        sys.exit(3)
    row = os.environ["LAIATH_AI_ROW"]
    home = Path(os.environ.get("HOME") or Path.home())
    mdir = _ai_marker_dir()
    spy_bin = home / ".local" / "bin" / "py-spy"
    state = home / "ai-job-state.json"
    fake_apt = Path("/usr/local/sbin/apt-get")
    if row == "job-remote-default" and (os.geteuid() != 0 or fake_apt.exists()):
        print(f"REFUSED: autoinstall-harness-job: refused: {row} needs root and no existing {fake_apt}")
        sys.exit(3)
    work = Path(_mkdtemp(prefix="vstatus-autoinstall-job-"))
    real_root = None
    try:
        exe = _build_rust(_LIVE_TARGETS / "hang.rs", work)
        script = _REPO_ROOT / "skills" / "debug" / "live_capture" / "proc_snapshot.py"
        cmd = f"{exe.as_posix()} {(work / 'heartbeat.txt').as_posix()}"
        if row == "job-remote-default":
            fake_apt.parent.mkdir(parents=True, exist_ok=True)
            fake_apt.write_text("#!/bin/sh\nexec sleep 1000\n", encoding="utf-8", newline="\n")
            os.chmod(fake_apt, 0o755)
            repo, task, _rec, env = _remote_fixture({"J1": cmd}, skills=False)
            _ai_copy_capture_skill(repo)
            real_root = Path(_mkdtemp(prefix="vstatus-ai-job-real-"))
            env.update(_ai_real_exec_env(real_root, Path("/work/rcexec.sh")))
            # The fixture's `.profile` puts the interpreter's dir first (/usr/bin here), which would shadow the fake
            # in /usr/local/sbin under the wrapper's `bash -lc`; keep the fake first, as on the default root PATH.
            with (real_root / "home" / ".profile").open("a", encoding="utf-8", newline="\n") as prof:
                prof.write(f'export PATH="{fake_apt.parent.as_posix()}:$PATH"\n')
        else:
            repo = _init_repo()
            task = repo / ".laiath" / "tasks" / "cap-task"
            _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="J1", cmd=cmd, evidence=""))
            env = {"LAIATH_CAPTURE_CMD": shlex.join([PY, script.as_posix()])}
        t0 = time.monotonic()
        rc, out, err = _ai_job_run(repo, "run", str(task), "J1", "--timeout", "8", env_extra=env)
        wall = time.monotonic() - t0
        log = _case_log(task, "J1")
        summary, text, data = _ai_job_summary(repo, task, "J1")
        pf = data.get("preflight") or {}
        ai = pf.get("autoinstall") or {}
        tools = ai.get("tools") or {}
        py, gdb = tools.get("py-spy") or {}, tools.get("gdb") or {}
        no_root_gdb = gdb.get("result") == "failed" and gdb.get("reason") == "no-root"
        captured = "CAPTURE kind=hang" in log and "reason=capture-timeout" not in log
        ok_status = data.get("status") in ("ok", "partial")
        markers = sorted(p.name for p in mdir.glob("*.json")) if mdir.is_dir() else []
        detail = (f"rc={rc}, wall={wall:.1f}, status={data.get('status')}, mode={pf.get('mode')}, tools={tools}, "
                  f"elapsed_s={ai.get('elapsed_s')}, markers={markers}, err={err[-300:]!r}, log={log[-500:]!r}")
        if row == "job-local":
            expect(rc == 0 and captured and no_root_gdb and py.get("result") == "installed"
                   and float(py.get("secs") or 999) <= 65 and spy_bin.is_file()
                   and markers == ["py-spy.json"]
                   and pf.get("mode") == "proc-only" and ok_status
                   and float(ai.get("elapsed_s") or 999) <= 65 and wall < 138,
                   f"autoinstall-harness-job: nonroot install (py-spy pip --user, gdb no-root without a marker, "
                   f"proc-only, default budget; bin={spy_bin.is_file()}, {detail})")
            state.write_text(json.dumps({"py_spy_marker_mtime_ns": (mdir / "py-spy.json").stat().st_mtime_ns}),
                             encoding="utf-8")
        elif row == "job-local-again":
            try:
                saved = json.loads(state.read_text(encoding="utf-8"))["py_spy_marker_mtime_ns"]
            except (OSError, ValueError, KeyError):
                saved = None
            marker = mdir / "py-spy.json"
            on_path = str(spy_bin.parent) in os.environ.get("PATH", "").split(os.pathsep)
            resolved = (pf.get("tools") or {}).get("py-spy")
            expect(rc == 0 and captured and saved is not None and py.get("result") == "present"
                   and resolved == str(spy_bin) and not on_path
                   and no_root_gdb and markers == ["py-spy.json"]
                   and marker.is_file() and marker.stat().st_mtime_ns == saved,
                   f"autoinstall-harness-job: marker persists across containers (py-spy present through the user base "
                   f"outside PATH, gdb no-root again, py-spy marker untouched; saved={saved}, on_path={on_path}, "
                   f"resolved={resolved}, {detail})")
        elif row == "job-image":
            expect(rc == 0 and captured and all(t.get("result") == "present" for t in tools.values())
                   and not markers and pf.get("mode") == "cap-copies" and "hang_worker" in text,
                   f"autoinstall-harness-job: image tools present (no install, cap copies, stacks; {detail})")
        elif row == "job-nopasswd":
            expect(rc == 0 and captured and py.get("result") == "installed" and spy_bin.is_file() and no_root_gdb,
                   f"autoinstall-harness-job: nopasswd uid install (uid {os.getuid()} without a passwd entry; "
                   f"bin={spy_bin.is_file()}, {detail})")
        else:  # job-remote-default
            hits = _ai_job_proc_hits()
            for _ in range(5):  # a fixed 5 x 1 s grace for the killed process group to disappear
                if not hits:
                    break
                time.sleep(1)
                hits = _ai_job_proc_hits()
            expect(wall < 138 and rc == 0 and gdb.get("result") == "failed" and gdb.get("reason") in ("timeout", "budget")
                   and float(gdb.get("secs") or 999) <= 65 and float(ai.get("elapsed_s") or 999) <= 65
                   and captured and ok_status and not hits,
                   f"autoinstall-harness-job: remote default bound (root, real remote_client_exec.sh, fake apt-get "
                   f"sleeping 1000, default budget; stray={hits}, {detail})")
    finally:
        if row == "job-remote-default":
            fake_apt.unlink(missing_ok=True)
        if real_root is not None:
            shutil.rmtree(real_root, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


# =============================================================================
# `liveness-stub` / `liveness-live`: evidence-based liveness of a local case (plan K3-K8; WP2a code, WP3a tests)
# =============================================================================

# Stub of `proc_snapshot.py` for the liveness sampler (LAIATH_CAPTURE_CMD seam). Every call is logged to $STUB_LOG.
#   sample -> `LIVENESS-SAMPLE <json>` with a synthetic clock (t = 1000 + n, dt 1 s). $STUB_CPU=moving (else flat),
#             $STUB_IO=moving|flat (else null), $STUB_GPUC=moving|flat (else cycles null `drm-cycles-absent`),
#             $STUB_GPUD=busy|idle (else null).
#   hang   -> a summary.json by kind, $STUB_HANG_SEQ = comma list per call: spin | spin-tid | futex | recv | gpuwait |
#             none (a failed capture).
#   gpu    -> an ok gpu capture; reap -> clean, logging whether the case process is still alive.
#   $STUB_HANG_SLEEP=<s> (<= 60): `hang` sleeps that long after logging its call (a capture that outlasts its budget).
# No loops, no spawns: every call answers and exits (the only sleep is the bounded `hang` one above).
_LIVE_STUB = r'''
import json, os, sys, time
a = sys.argv[1:]
sub = a[0] if a else ""
def opt(n):
    return a[a.index(n) + 1] if n in a else None
def alive(pid):
    if sys.platform == "win32":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True
log = os.environ["STUB_LOG"]
prev = []
if os.path.exists(log):
    with open(log) as f:
        prev = [json.loads(l) for l in f if l.strip()]
n = sum(1 for e in prev if e["sub"] == sub)
def note(**kw):
    with open(log, "a") as f:
        f.write(json.dumps(dict({"sub": sub, "argv": a, "t": time.time()}, **kw)) + "\n")
env = os.environ.get
if sub == "sample":
    pid = int(opt("--tree"))
    note(alive=alive(pid))
    cpu = 0.1 + (0.5 * n if env("STUB_CPU") == "moving" else 0.0)
    io, gc, gd = env("STUB_IO"), env("STUB_GPUC"), env("STUB_GPUD")
    logs = {}
    for i, x in enumerate(a):
        if x in ("--log", "--server-log") and i + 1 < len(a):
            try:
                st = os.stat(a[i + 1])
            except OSError:
                continue
            logs[a[i + 1]] = {"size": st.st_size, "mtime": st.st_mtime}
    if gc in ("flat", "moving"):
        gpu_client = {"cycles": 500 + (1000 * n if gc == "moving" else 0), "reason": "ok"}
    else:
        gpu_client = {"cycles": None, "reason": "drm-cycles-absent"}
    idle = {"gt0": 10000} if gd == "busy" else {"gt0": 10000 + 1000 * n} if gd == "idle" else None
    s = {"t": 1000.0 + n,
         "procs": [{"pid": pid, "start": "s1", "state": "S", "cpu_s": cpu, "zombie_leader_live_threads": 0,
                    "io_b": 1000 * n if io == "moving" else 500 if io == "flat" else None,
                    "threads": [{"tid": 100, "cpu_s": cpu}]}],
         "logs": logs, "gpu_client": gpu_client, "gpu_device": {"idle_ms": idle}}
    print("LIVENESS-SAMPLE " + json.dumps(s))
elif sub == "hang":
    seq = env("STUB_HANG_SEQ", "none").split(",")
    kind = seq[min(n, len(seq) - 1)]
    note(alive=alive(int(opt("--tree"))), kind=kind)
    if env("STUB_HANG_SLEEP"):
        time.sleep(min(float(env("STUB_HANG_SLEEP")), 60.0))
    out = opt("--out")
    os.makedirs(out, exist_ok=True)
    table = {"spin": (100, "spinning", ["spin_fn", "loop_fn"]), "spin-tid": (200, "spinning", ["spin_fn", "loop_fn"]),
             "futex": (100, "blocked", ["futex_wait", "mutex_lock_slow"]),
             "recv": (100, "blocked", ["recvfrom", "sock_recv"]),
             "gpuwait": (100, "gpu-wait", ["zeCommandListHostSynchronize", "wait_loop"])}
    if kind not in table:
        print("LIVE-CAPTURE kind=hang status=failed dir=%s summary=- reason=capture-error" % out)
    else:
        tid, cls, top = table[kind]
        summ = os.path.join(out, "summary.json")
        with open(summ, "w") as f:
            json.dump({"status": "ok", "targets": [{"threads": [{"tid": tid, "class": cls, "top": top}]}]}, f)
        print("LIVE-CAPTURE kind=hang status=ok dir=%s summary=%s reason=-" % (out, summ))
elif sub == "gpu":
    pid = opt("--tree")
    note(alive=alive(int(pid)) if pid else None)
    out = opt("--out")
    os.makedirs(out, exist_ok=True)
    summ = os.path.join(out, "gpu-summary.json")
    with open(summ, "w") as f:
        json.dump({"status": "ok"}, f)
    print("LIVE-CAPTURE kind=gpu status=ok dir=%s summary=%s reason=-" % (out, summ))
elif sub == "reap":
    smp = [e for e in prev if e["sub"] == "sample"]
    pid = int(smp[-1]["argv"][smp[-1]["argv"].index("--tree") + 1]) if smp else None
    note(case_alive=alive(pid) if pid else None)
    print("LIVENESS-REAP status=clean pids=-")
'''

_LIVE_ENV = {"LAIATH_LIVENESS_INTERVAL_S": "1", "LAIATH_LIVENESS_QUIET_S": "3", "LAIATH_LIVENESS_CONFIRM_S": "2",
             "LAIATH_CLEANUP_WAIT_S": "2", "LAIATH_RUN_SAMPLER": "0"}
_STUCK_RE = re.compile(r"^\[validation_status\] STUCK kind=(\S+) reason=(\S+) cpu=(\S+) gpuc=(\S+) gpud=(\S+) "
                       r"series=(\S+) capture=(\S+)$", re.M)
_NO_EVIDENCE = "timeout-no-stuck-evidence"


def _live_series(task: Path, cid: str) -> list[dict]:
    files = sorted((task / "runs").glob(f"{cid}-*-liveness.jsonl"))
    if not files:
        return []
    return [json.loads(l) for l in files[-1].read_text(encoding="utf-8").splitlines() if l.strip()]


def _live_exec(repo: Path, task: Path, cid: str, env: dict, *extra: str) -> dict:
    """One `run` of case `cid` -> rc / output / secs / the last record / the liveness series / the case log."""
    t0 = time.monotonic()
    rc, out, err = _run(repo, "run", str(task), cid, *extra, env_extra=env)
    return {"rc": rc, "out": out, "err": err, "secs": time.monotonic() - t0,
            "rec": (_share_recs(task, cid) or [{}])[-1], "series": _live_series(task, cid),
            "log": _case_log(task, cid) if any((task / "runs").glob(f"{cid}-*.log")) else ""}  # a refused run writes none


def _live_task(repo: Path, name: str, cases: dict[str, str]) -> Path:
    task = repo / ".laiath" / "tasks" / name
    _testset_with_cases(task, "".join(_CASE_WITH_CMD_TMPL.format(cid=c, cmd=m, evidence="") for c, m in cases.items()))
    return task


def _live_skill_repo() -> Path:
    """A temp repo carrying the live_capture skill (the sampler imports `liveness_judge` from `<repo>/skills`)."""
    repo = _init_repo()
    shutil.copytree(_REPO_ROOT / "skills" / "debug" / "live_capture", repo / "skills" / "debug" / "live_capture",
                    ignore=shutil.ignore_patterns("tests", "__pycache__"))
    return repo


def _live_dbg(r: dict) -> str:
    rec = r["rec"]
    return (f"rc={r['rc']} secs={r['secs']:.1f} outcome={rec.get('outcome')} reason={rec.get('inconclusive_reason')} "
            f"stuck={rec.get('stuck')} cleanup={rec.get('cleanup')} states={[l['state'] for l in r['series']]} "
            f"reasons={[l.get('reason') for l in r['series']]} calls={[c['sub'] for c in r.get('calls') or []]} "
            f"out={r['out'][-300:]!r} err={r['err'][-300:]!r}")


def _hm_collect():
    """harness-monitor `collect.py` (the reader of liveness.json), loaded by path."""
    import importlib.util
    path = _REPO_ROOT / "skills" / "governance" / "harness-monitor" / "scripts" / "collect.py"
    spec = importlib.util.spec_from_file_location("hm_collect_liveness", path)
    if str(path.parent) not in sys.path:  # collect.py imports its sibling modules (pricing) by bare name
        sys.path.insert(0, str(path.parent))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_json_file(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _stamp_ago(secs: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - secs))


def test_liveness_stub() -> None:
    """Stubbed samples and captures: the evidence-based liveness of a local case (R1-R4, R6). Termination: every case
    cmd ends by its own `sleep N` / loop counter or is killed by the harness on a stuck verdict or a `--timeout`; the
    stub never loops, sleeps or spawns."""
    repo = _live_skill_repo()
    try:
        stub = repo / "live_stub.py"
        stub.write_text(_LIVE_STUB, encoding="utf-8")
        cases = {
            "Q01": "echo started; sleep 7",
            "Q02": "echo started; sleep 7",
            "Q03": "echo SERVER_LOG side.log; : > side.log; i=0; while [ $i -lt 7 ]; do echo x >> side.log; sleep 1; i=$((i+1)); done",
            "Q04": "echo started; sleep 6; exit 3",
            "Q05": "echo started; sleep 6",
            "Q06": "i=0; while [ $i -lt 14 ]; do echo t$i; sleep 0.5; i=$((i+1)); done",
            "Q07": "echo started; sleep 5; echo burst; sleep 30",
            "Q08": "echo started; sleep 30",
            "Q09": "echo started tag=$LAIATH_CASE_TAG; sleep 60",
            "Q10": "echo started; sleep 11",
            "Q11": "echo started; sleep 6",
            "Q12": "echo started; sleep 11",
            "Q13": "echo started; sleep 60",
            "Q14": "echo started; sleep 60",
            "Q15": "echo started; sleep 60",
            "Q16": "echo started; sleep 60",
        }
        task = _live_task(repo, "live-task", cases)

        def stub_env(cid: str, **more: str) -> dict:
            return {**_LIVE_ENV, "LAIATH_CAPTURE_CMD": shlex.join([PY, stub.as_posix()]),
                    "STUB_LOG": str(repo / f"stub-{cid}.jsonl"), **more}

        def run(cid: str, *extra: str, **more: str) -> dict:
            r = _live_exec(repo, task, cid, stub_env(cid, **more), *extra)
            r["calls"] = _stub_calls(repo / f"stub-{cid}.jsonl")
            return r

        def lv(row: str, cond: bool, r: dict | None = None) -> None:
            expect(cond, f"liveness-stub: {row}" + ("" if cond else f" ({_live_dbg(r) if r else ''})"))

        def subs(r: dict) -> list[str]:
            return [c["sub"] for c in r["calls"]]

        def hangs(r: dict) -> list[dict]:
            return [c for c in r["calls"] if c["sub"] == "hang"]

        def states(r: dict) -> set:
            return {l["state"] for l in r["series"]}

        def has(r: dict, state: str, reason: str) -> bool:
            return any(l["state"] == state and l.get("reason") == reason for l in r["series"])

        def inconclusive(r: dict) -> bool:
            return (r["rec"].get("outcome") == "INCONCLUSIVE" and str(r["rec"].get("inconclusive_reason")).startswith(_NO_EVIDENCE)
                    and "stuck" not in r["rec"] and "no stuck evidence" in r["log"])

        def one_cap_hang(r: dict) -> bool:
            """Exactly one `hang` call at the cap, with the target alive, issued before the reap (RT-04)."""
            hs, rp = hangs(r), [c for c in r["calls"] if c["sub"] == "reap"]
            return len(hs) == 1 and hs[0]["alive"] is True and bool(rp) and hs[0]["t"] < rp[0]["t"]

        progress_states = {"progressing", "quiet-progressing"}

        # --- progress is never stuck: GPU cycles / I/O / a declared server log move while the CPU is flat
        r = run("Q01", STUB_GPUC="moving", STUB_HANG_SEQ="futex")
        lv("quiet-progressing", r["rec"].get("outcome") == "PASS" and not hangs(r) and "stuck" not in r["rec"]
           and states(r) <= progress_states and "quiet-progressing" in states(r), r)
        r = run("Q02", STUB_IO="moving", STUB_HANG_SEQ="futex")
        lv("io-progress", r["rec"].get("outcome") == "PASS" and not hangs(r) and "stuck" not in r["rec"]
           and states(r) <= progress_states and "quiet-progressing" in states(r), r)
        r = run("Q03", STUB_GPUC="flat", STUB_HANG_SEQ="futex")
        with_side = [c for c in r["calls"] if c["sub"] == "sample" and "--server-log" in c["argv"]
                     and c["argv"][c["argv"].index("--server-log") + 1].endswith("side.log")]
        lv("server-log-progress", r["rec"].get("outcome") == "PASS" and len(with_side) >= 3 and not hangs(r)
           and any((l.get("sig") or {}).get("out") is True for l in r["series"]) and states(r) <= progress_states, r)

        # --- a quiet, blocked case with a busy GPU or a blocked I/O wait is suspect, never stuck
        r = run("Q04", STUB_GPUD="busy", STUB_HANG_SEQ="futex")
        lv("deadlock-gpu-busy", r["rec"].get("outcome") == "FAIL" and r["rec"].get("exit_code") == 3
           and "stuck" not in r["rec"] and len(hangs(r)) >= 1 and has(r, "suspect", "gpu-busy"), r)
        r = run("Q05", STUB_GPUC="flat", STUB_HANG_SEQ="recv")
        lv("io-wait-suspect", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and has(r, "suspect", "io-wait"), r)

        # --- the --timeout cap is judged only when quiet >= QUIET_S at the cap; it always takes one capture first
        r = run("Q06", "--timeout", "5", STUB_GPUC="flat", STUB_HANG_SEQ="futex")
        lv("cap-not-quiet output-until-cap", inconclusive(r) and one_cap_hang(r), r)
        r = run("Q07", "--timeout", "6", STUB_GPUC="flat", STUB_HANG_SEQ="none,futex")
        lv("cap-not-quiet burst-before-cap", inconclusive(r), r)
        r = run("Q08", "--timeout", "5", STUB_GPUC="moving", STUB_GPUD="busy", STUB_HANG_SEQ="gpuwait")
        lv("cap-gpu-moving", inconclusive(r) and one_cap_hang(r), r)

        # --- a stuck verdict without any --timeout: host spin; the order of calls; the cleanup arguments
        r = run("Q09", STUB_CPU="moving", STUB_GPUC="flat", STUB_HANG_SEQ="spin,spin")
        rec, calls = r["rec"], r["calls"]
        stuck = rec.get("stuck") or {}
        m = _STUCK_RE.search(r["log"])
        lv("stuck-host-spin", rec.get("outcome") == "FAIL" and stuck.get("kind") == "host-spin"
           and stuck.get("reason") == "same-tid-same-top" and len(stuck.get("captures") or []) == 2 and m is not None
           and (m.group(1), m.group(2), m.group(6)) == (stuck["kind"], stuck["reason"], stuck["series"])
           and m.group(7) == stuck["captures"][-1] and (m.group(4), m.group(5)) == ("flat", "unknown")
           and m.group(0) in r["out"], r)
        order: list[str] = []
        for c in calls:
            if not order or order[-1] != c["sub"]:
                order.append(c["sub"])
        first_sample = next((c for c in calls if c["sub"] == "sample"), None)
        first_hang = next((c for c in calls if c["sub"] == "hang"), None)
        lv("stuck-order", order == ["sample", "hang", "sample", "hang", "sample", "gpu", "reap"]
           and first_sample is not None and first_hang is not None and first_hang["t"] - first_sample["t"] >= 2.5
           and all(c["alive"] is True for c in calls if c["sub"] in ("hang", "gpu"))
           and all(c["case_alive"] is False for c in calls if c["sub"] == "reap"), r)
        tag = (re.search(r"started tag=(\S+)", r["log"]) or [None, None])[1]
        reap = next((c["argv"] for c in calls if c["sub"] == "reap"), [])
        tree_pid = next((c["argv"][c["argv"].index("--tree") + 1] for c in calls if c["sub"] == "sample"), "?")

        def arg(name: str) -> str | None:
            return reap[reap.index(name) + 1] if name in reap else None

        lv("local-cleanup", tag is not None and arg("--case-tag") == tag and arg("--pids") == f"{tree_pid}:s1"
           and arg("--wait") == "2.0" and rec.get("cleanup") == {"status": "clean", "survivors": []}
           and "[validation_status] CLEANUP status=clean pids=-" in r["log"], r)
        lv("no-timeout-default", "stuck" in rec and 4.5 <= rec.get("duration_s", 0) < 40 and "TIMEOUT after" not in r["log"], r)

        # --- moving frames, an unknown / failed capture and a busy GPU stay suspect: the case runs on
        r = run("Q10", STUB_CPU="moving", STUB_GPUC="flat", STUB_HANG_SEQ="spin,spin-tid")
        lv("frames-moved", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and "reap" not in subs(r)
           and len(hangs(r)) >= 2 and has(r, "quiet-progressing", "frames-moved"), r)
        r = run("Q11", STUB_GPUC="flat", STUB_HANG_SEQ="none")
        lv("suspect-continues", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and "reap" not in subs(r)
           and has(r, "suspect", "no-stacks"), r)
        r = run("Q12", STUB_CPU="moving", STUB_GPUD="busy", STUB_HANG_SEQ="gpuwait,gpuwait")
        lv("gpu-unknown-suspect", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and "reap" not in subs(r)
           and has(r, "suspect", "gpu-unknown"), r)

        # --- stuck verdicts: GPU hang, deadlock
        r = run("Q13", STUB_CPU="moving", STUB_GPUC="flat", STUB_GPUD="busy", STUB_HANG_SEQ="gpuwait,gpuwait")
        stuck = r["rec"].get("stuck") or {}
        lv("gpu-hang", r["rec"].get("outcome") == "FAIL" and stuck.get("kind") == "gpu-hang"
           and stuck.get("reason") == "gpu-wait-gpud-busy" and (stuck.get("gpuc"), stuck.get("gpud")) == ("flat", "busy"), r)
        r = run("Q14", STUB_GPUC="flat", STUB_HANG_SEQ="futex")
        stuck = r["rec"].get("stuck") or {}
        lv("deadlock", r["rec"].get("outcome") == "FAIL" and stuck.get("kind") == "deadlock"
           and stuck.get("reason") == "all-blocked" and len(hangs(r)) == 1, r)

        # --- cap with / without evidence (the regular step finishes well before the cap: QUIET 6, cap 12)
        r = run("Q15", "--timeout", "4", STUB_GPUC="flat", STUB_HANG_SEQ="none")
        lv("cap-no-evidence", inconclusive(r) and len(hangs(r)) >= 1, r)
        r = run("Q16", "--timeout", "12", LAIATH_LIVENESS_QUIET_S="6", LAIATH_LIVENESS_CONFIRM_S="1",
                STUB_CPU="moving", STUB_GPUC="flat", STUB_HANG_SEQ="spin,none,spin")
        stuck = r["rec"].get("stuck") or {}
        lv("cap-with-evidence", r["rec"].get("outcome") == "FAIL" and stuck.get("kind") == "host-spin"
           and [c["kind"] for c in hangs(r)] == ["spin", "none", "spin"], r)

        # --- liveness.json: written by the run, read back by the harness-monitor reader (DA-6)
        task2 = _live_task(repo, "live-json-task", {"L01": "echo started; sleep 10"})
        penv = os.environ.copy()
        penv.setdefault("LAIATH_CAPTURE_BUDGET", "5")
        penv.update(stub_env("L01", STUB_GPUC="moving", STUB_HANG_SEQ="futex"))
        for key in ("LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE",
                    "LAIATH_GPU_PROBE", "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
            penv.pop(key, None)
        mon = _hm_collect()
        lpath = task2 / "liveness.json"
        p = subprocess.Popen([PY, str(SCRIPT), "run", str(task2), "L01"], cwd=repo, env=penv,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        raw: dict = {}
        read: dict | None = None
        out2 = err2 = ""
        try:
            t_end = time.monotonic() + 40
            while time.monotonic() < t_end:  # bounded: 40 s
                blk = (_read_json_file(lpath).get("targets") or {}).get("local") or {}
                if blk.get("case") == "L01":
                    break
                time.sleep(0.2)
            for _ in range(5):  # bounded: 5 reads (the sampler rewrites the file about every 1.2 s)
                before = _read_json_file(lpath)
                read = mon.liveness_state(task2)
                if before and before == _read_json_file(lpath):
                    raw = before
                    break
                time.sleep(0.3)
            out2, err2 = p.communicate(timeout=90)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)
        written = (raw.get("targets") or {}).get("local") or {}
        seen = ((read or {}).get("targets") or {}).get("local") or {}
        final = _read_json_file(lpath)
        fin_local = (final.get("targets") or {}).get("local") or {}
        expect(raw.get("schema") == "laiath.liveness/v1" and written.get("case") == "L01"
               and written.get("state") in progress_states and bool(written.get("last_sample"))
               and seen.get("state") == written.get("state") and seen.get("case") == written.get("case")
               and seen.get("last_sample") == written.get("last_sample")
               and fin_local.get("case") is None and final.get("cleanup_pending") == [],
               f"liveness-stub: liveness.json (writer={written}, reader={seen}, final={final}, out={out2!r}, err={err2!r})")

        # --- wait is report only: a live worker with an old heartbeat is JOB-HUNG, nothing cleared, killed or recorded
        task3 = _live_task(repo, "live-wait-task", {"W01": "echo ok"})
        run3 = _live_exec(repo, task3, "W01", stub_env("W01"))
        files = [task3 / n for n in ("validation-runs.jsonl", "validation-pending.jsonl")]
        snap = {f.name: f.read_bytes() for f in files if f.is_file()}
        nrecs = len(_share_recs(task3, "W01"))
        (task3 / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")
        job_path = task3 / ".validation-job.json"
        job_path.write_text(json.dumps({
            "pid": os.getpid(), "pid_start": _vs_module()._proc_start(os.getpid()), "argv": ["run", str(task3), "W01"],
            "log": "runs/job-fake.log", "started_at": _stamp_ago(600), "heartbeat_at": _stamp_ago(200), "case": "W01",
            "child": None, "exit_code": None, "ended_at": None}), encoding="utf-8")
        job_bytes = job_path.read_bytes()
        rc, out, err = _run(repo, "wait", str(task3), "--max", "5")
        after = {f.name: f.read_bytes() for f in files if f.is_file()}
        expect(run3["rec"].get("outcome") == "PASS" and rc == 10 and "JOB-HUNG" in out and "case=W01" in out
               and job_path.is_file() and job_path.read_bytes() == job_bytes and after == snap
               and len(_share_recs(task3, "W01")) == nrecs and not any(x.get("outcome") == "FAIL" for x in _share_recs(task3, "W01")),
               f"liveness-stub: wait-report-only (rc={rc}, out={out!r}, err={err!r}, run={_live_dbg(run3)})")
    finally:
        shutil.rmtree(repo, ignore_errors=True)


def test_liveness_live() -> None:
    """Opt-in (real tools): the real `proc_snapshot.py` liveness path on the compiled `stuck.rs` / `stuck.py` targets.
    Termination: spin / deadlock / gpuwait / zombie cases end by the harness's stuck verdict and carry a hard
    `--timeout 240` (a missed verdict ends INCONCLUSIVE, never a hang); quiet-children / phased / burn / the helper
    script / the recvwait + slowserver pair are bounded by their own argument (the server is killed by the script once
    recvwait returned); the untagged sibling is a `burn 60000` killed in `finally`."""
    import socket
    why = _live_tools_missing()
    _skip_unless(not why, f"liveness-live: {why}")
    linux = sys.platform.startswith("linux")
    work = Path(_mkdtemp(prefix="vstatus-liveness-live-"))
    sibling: subprocess.Popen | None = None
    try:
        exe = _build_rust(_LIVE_TARGETS / "stuck.rs", work)
        e, py, stuck_py = exe.as_posix(), Path(PY).as_posix(), (_LIVE_TARGETS / "stuck.py").as_posix()
        repo = _live_skill_repo()
        skill = repo / "skills" / "debug" / "live_capture"
        sys.path.insert(0, str(skill))
        try:
            import importlib
            lj = importlib.import_module("liveness_judge")
        finally:
            sys.path.pop(0)
        s0 = socket.socket()
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
        s0.close()
        cases = {
            "LV01": f"{e} spin", "LV02": f"{e} deadlock", "LV03": f"{e} quiet-children 9", "LV04": f"{e} phased 30",
            "LV05": _sh_script(work / "iowait.sh",
                               f'"{py}" "{stuck_py}" slowserver {port} 12 &\nsrv=$!\n'
                               f'"{py}" "{stuck_py}" recvwait {port} 12\nrc=$?\nkill $srv 2>/dev/null\nwait $srv 2>/dev/null\nexit $rc\n'),
            "LV06": f"{e} quiet-children 12",
        }
        fd_busy, fd_hang, drm = work / "fd-busy", work / "fd-hang", work / "drm"
        if linux:
            (work / "gpubusy_case.py").write_text(
                "import os, subprocess, sys, time\n"
                "root, py, script = sys.argv[1:4]\n"
                "os.makedirs(os.path.join(root, str(os.getpid()), 'fdinfo'), exist_ok=True)\n"
                "child = subprocess.Popen([py, script, 'gpubusy', root])\n"
                "try:\n    time.sleep(10)\nfinally:\n    child.terminate()\n"
                "    try:\n        child.wait(timeout=5)\n    except subprocess.TimeoutExpired:\n        child.kill()\n",
                encoding="utf-8")
            walk = ('p=$$; i=0\nwhile [ "$p" -gt 1 ] && [ $i -lt 4 ]; do\n  mkdir -p "$R/$p/fdinfo"\n{fill}'
                    '  read -r _ _ _ p _ < /proc/$p/stat\n  i=$((i+1))\ndone\n')
            gtidle = drm / "card0" / "device" / "tile0" / "gt0" / "gtidle"
            gtidle.mkdir(parents=True)
            (gtidle / "idle_residency_ms").write_text("10000\n", encoding="utf-8")
            cases["LV07"] = _sh_script(work / "gpubusy.sh", f"R={fd_busy.as_posix()}\n" + walk.format(fill="")
                                       + f'exec "{py}" "{(work / "gpubusy_case.py").as_posix()}" "$R" "{py}" "{stuck_py}"\n')
            cases["LV08"] = _sh_script(work / "gpuhang.sh", f"R={fd_hang.as_posix()}\n" + walk.format(
                fill='  echo drm-cycles-ccs: 500 > "$R/$p/fdinfo/9"\n') + f'exec "{e}" gpuwait\n')
            cases["LV09"] = f"exec {py} {stuck_py} zombie"
            cases["LV10"] = f"{e} spin"
        task = _live_task(repo, "live-real-task", cases)
        script = skill / "proc_snapshot.py"

        def run(cid: str, *extra: str, **more: str) -> dict:
            env = {**_LIVE_ENV, "LAIATH_CAPTURE_CMD": shlex.join([PY, script.as_posix()]),
                   "LAIATH_CAPTURE_BUDGET": "90", "LAIATH_CLEANUP_WAIT_S": "10", **more}
            return _live_exec(repo, task, cid, env, *extra)

        def ll(row: str, cond: bool, r: dict | None = None, shown: str = "") -> None:
            expect(cond, f"liveness-live: {row}" + (f" {shown}" if shown else "")
                   + ("" if cond else f" ({_live_dbg(r) if r else ''} log={r['log'][-600:] if r else ''!r})"))

        def samples(r: dict) -> list[dict]:
            return [l["sample"] for l in r["series"] if l.get("sample")]

        def last_pids(r: dict) -> list[int]:
            sm = samples(r)
            return [p["pid"] for p in (sm[-1].get("procs") or [])] if sm else []

        def kind(r: dict) -> str | None:
            return (r["rec"].get("stuck") or {}).get("kind")

        def tid_cpu(s: dict) -> dict:
            d: dict = {}
            for p in s.get("procs") or []:
                for tid, c in lj._thread_cpu(p).items():
                    d[tid] = d.get(tid, 0.0) + c
            return d

        def summaries(r: dict) -> list[dict]:
            return [_read_json_file(repo / c / "summary.json") for c in (r["rec"].get("stuck") or {}).get("captures") or []]

        # --- spin: host-spin FAIL; the spinning thread's CPU grew in every sampled pair
        r_spin = run("LV01", "--timeout", "240")
        sums = summaries(r_spin)
        spin_tids = {t for sm in sums for cls, top, t in lj._threads(sm) if cls == "spinning" and any("spin_worker" in f for f in top)}
        sm = samples(r_spin)
        grew = bool(spin_tids) and len(sm) >= 3 and all(
            any(tid_cpu(b).get(t, 0.0) > tid_cpu(a).get(t, 0.0) for t in spin_tids) for a, b in zip(sm[1:], sm[2:]))
        ll("spin", kind(r_spin) == "host-spin" and r_spin["rec"].get("outcome") == "FAIL" and grew
           and "spin_worker" in json.dumps(sums), r_spin)
        # --- deadlock
        r_dead = run("LV02", "--timeout", "240")
        ll("deadlock", kind(r_dead) == "deadlock" and r_dead["rec"].get("outcome") == "FAIL", r_dead)
        # --- a quiet case whose pids churn (`burn 1500` children) is never stuck
        r = run("LV03")
        ll("quiet-children", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and "STUCK" not in r["log"]
           and r["rec"].get("duration_s", 0) >= 8.5, r)
        # --- frames move between the two captures
        r = run("LV04")
        caps = [c for c in r["rec"].get("capture") or [] if c.get("kind") == "hang"]
        ll("phased", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"] and len(caps) >= 2
           and any(l.get("reason") == "frames-moved" for l in r["series"]), r)
        # --- a client blocked in recv on a silent-then-closing server is io-wait, not a deadlock
        r = run("LV05", "--timeout", "120")
        ll("io-wait-quiet", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"], r)
        # --- the cap on a quiet-children case: INCONCLUSIVE without stuck evidence
        r = run("LV06", "--timeout", "6")
        ll("cap", r["rec"].get("outcome") == "INCONCLUSIVE" and str(r["rec"].get("inconclusive_reason")).startswith(_NO_EVIDENCE)
           and "stuck" not in r["rec"], r)
        # --- cleanup of the two killed trees: reaped and gone
        left = {pid: not _gone(pid) for r_k in (r_spin, r_dead) for pid in last_pids(r_k)}
        ll("cleanup", all("CLEANUP status=clean" in r_k["log"] for r_k in (r_spin, r_dead)) and bool(left)
           and not any(left.values()), r_spin, shown=f"pids={sorted(left)}")

        if not linux:
            for row in ("gpu-busy-quiet", "gpu-hang", "zombie-cleanup", "untagged-sibling"):
                print(f"SKIP: liveness-live: {row} not-linux")
            return
        # --- Linux: a growing fdinfo cycle count (no CPU, no output) is quiet-progressing, no capture
        r = run("LV07", LAIATH_LIVENESS_FDINFO_ROOT=fd_busy.as_posix())
        ll("gpu-busy-quiet", r["rec"].get("outcome") == "PASS" and "stuck" not in r["rec"]
           and "quiet-progressing" in {l["state"] for l in r["series"]} and not r["rec"].get("capture"), r)
        # --- Linux: gpu-wait frames, a flat client cycle count and a busy gt: gpu-hang
        r = run("LV08", "--timeout", "240", LAIATH_LIVENESS_FDINFO_ROOT=fd_hang.as_posix(),
                LAIATH_LIVENESS_DRM_ROOT=drm.as_posix())
        m = _STUCK_RE.search(r["log"])
        gc, gd = (m.group(4), m.group(5)) if m else ("?", "?")
        ll("gpu-hang", kind(r) == "gpu-hang" and (gc, gd) == ("flat", "busy")
           and "zeEventHostSynchronize" in json.dumps(summaries(r)), r, shown=f"kind={kind(r)} gpuc={gc} gpud={gd}")
        # --- Linux: a zombie leader with a spinning thread is attached through the thread and fully reaped
        r = run("LV09", "--timeout", "240")
        live_tasks = []
        for pid in last_pids(r):
            for t in (os.listdir(f"/proc/{pid}/task") if os.path.isdir(f"/proc/{pid}/task") else []):
                try:
                    if Path(f"/proc/{pid}/task/{t}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                        live_tasks.append((pid, t))
                except (OSError, IndexError):
                    pass
        attach = "ok" if (r["rec"].get("stuck") or {}).get("reason") == "same-tid-same-top" else "failed"
        ll("zombie-cleanup", kind(r) == "host-spin" and "CLEANUP status=clean" in r["log"] and not live_tasks, r,
           shown=f"zombie-attach={attach}")
        # --- Linux: an untagged sibling outside the case survives the reap
        sibling = subprocess.Popen([e, "burn", "60000"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        r = run("LV10", "--timeout", "240")
        cl = re.search(r"CLEANUP status=(\S+) pids=(\S+)", r["log"])
        ll("untagged-sibling", kind(r) == "host-spin" and sibling.poll() is None and cl is not None
           and cl.group(1) == "clean" and str(sibling.pid) not in cl.group(2).split(",")
           and sibling.pid not in last_pids(r), r)
    finally:
        if sibling is not None and sibling.poll() is None:
            sibling.kill()
            sibling.wait(timeout=10)
        shutil.rmtree(work, ignore_errors=True)


# =============================================================================
# `liveness-remote` / `machine-watch` (+ opt-in `liveness-remote-live` / `machine-watch-live`): the remote liveness
# path, target-down, cleanup_pending and the machine-level writer (plan K6, K7, K10; WP3b)
# =============================================================================

# Fake exec wrapper ($LAIATH_GPU_EXEC) for the remote sampler. Control files live in $CTL:
#   calls.log      every `$1` (the exec payload) the wrapper received, one per line
#   sample.lines   line n answers the n-th `proc_snapshot.py sample` call (the last line repeats); @T@ -> 1000 + n,
#                  @IDLE@ -> n * 1000 (a synthetic clock of dt 1 s whose gtidle idle_ms grows 1000 per call)
#   sample.rc      when present, every sample call exits with that code and prints nothing
#   reap.line      line n answers the n-th `reap` call (the last line repeats); absent -> clean
#   bundle.txt     the framed hang / gpu bundle every `--stdout-bundle` call answers (absent -> empty output)
# Any other payload (the case command itself) is executed. Every payload but the case reads its stdin tar to the end.
_LIVEWRAP = r'''#!/bin/bash
printf '%s\n' "$1" >> "$CTL/calls.log"
pick() {
  n=$(( $(cat "$CTL/$2.n" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$CTL/$2.n"
  [ -s "$CTL/$1" ] || return 1
  l=$(sed -n "${n}p" "$CTL/$1")
  [ -n "$l" ] || l=$(tail -n 1 "$CTL/$1")
  printf '%s\n' "$l" | sed -e "s/@T@/$((1000+n))/g" -e "s/@IDLE@/$((n*1000))/g"
}
case "$1" in
  *'/proc_snapshot.py" sample '*)
    cat > "$CTL/sample.stdin"
    if [ -f "$CTL/sample.rc" ]; then exit "$(cat "$CTL/sample.rc")"; fi
    pick sample.lines sample ;;
  *'/proc_snapshot.py" reap '*)
    cat > /dev/null
    pick reap.line reap || echo "LIVENESS-REAP status=clean pids=-" ;;
  *--stdout-bundle*)
    cat > /dev/null
    if [ -f "$CTL/bundle.txt" ]; then cat "$CTL/bundle.txt"; fi ;;
  *) eval "$1" ;;
esac
'''

# The real local `cd / && exec bash -c` wrapper (opt-in live suites).
_LR_REALWRAP = '#!/bin/bash\ncd /\nexec bash -c "$1"\n'

# Fake $LAIATH_GPU_STATUS: line n of $CTL/status.seq answers the n-th call (the last line repeats; a literal `\n` inside a
# line is expanded to a newline, so one entry can carry a TARGET and a BOOT line); default `TARGET ok uptime_s=1000`.
_LIVESTATUS = r'''#!/bin/bash
n=$(( $(cat "$CTL/status.n" 2>/dev/null || echo 0) + 1 ))
echo "$n" > "$CTL/status.n"
l=$(sed -n "${n}p" "$CTL/status.seq" 2>/dev/null)
[ -n "$l" ] || l=$(tail -n 1 "$CTL/status.seq" 2>/dev/null)
[ -n "$l" ] || l="TARGET ok uptime_s=1000"
printf '%b\n' "$l"
'''

# One remote sample: pid 4242 (start 777) with one thread, cpu_s constant (cpu flat), no gpu client cycles, gtidle idle.
_LR_SAMPLE = ('LIVENESS-SAMPLE {"t": @T@, "host": {"uptime_s": 1000}, "procs": [{"pid": 4242, "start": "777", '
              '"state": "S", "cpu_s": 1.0, "io_b": null, "threads": [{"tid": "4243", "cpu_s": 1.0}]}], '
              '"gpu_client": {"cycles": null, "reason": "drm-cycles-absent"}, '
              '"gpu_device": {"idle_ms": {"gt0": @IDLE@}, "reason": "ok"}, "logs": {}}')


def _lr_put(ctl: Path, name: str, text: str) -> None:
    (ctl / name).write_text(text, encoding="utf-8", newline="\n")


def _lr_calls(ctl: Path) -> list[str]:
    return _read_text(ctl / "calls.log").splitlines()


def _lr_sub(line: str) -> str:
    """The `proc_snapshot.py` subcommand of one exec payload (`sample` / `reap` / `hang` / `gpu`), else `case`."""
    m = re.search(r'proc_snapshot\.py" (\w+)', line)
    return m.group(1) if m else "case"


def _lr_fixture(cases: dict[str, str], wrap_body: str = _LIVEWRAP, **env_more: str) -> tuple[Path, Path, Path, dict]:
    """Temp repo with the real live_capture skill + a task with one `new: false` gpu case per `cases` item (`{CTL}` in a
    cmd = the control dir) + the fake wrapper / status env. -> (repo, task, ctl, env)."""
    repo = _live_skill_repo()
    ctl = repo / "ctl"
    ctl.mkdir()
    task = repo / ".laiath" / "tasks" / "liver-task"
    _testset_with_cases(task, "".join(
        _GPU_CASE_TMPL.format(cid=c, cmd=m.replace("{CTL}", ctl.as_posix()), evidence="").replace("new: true", "new: false")
        for c, m in cases.items()))
    env = {**_LIVE_ENV, "LAIATH_GPU_EXEC": _sh_script(repo / "livewrap.sh", wrap_body),
           "LAIATH_GPU_STATUS": _sh_script(repo / "livestatus.sh", _LIVESTATUS),
           "LAIATH_GPU_PROBE": "echo level_zero:gpu:0:fake", "LAIATH_GPU_MACHINE": "testgpu", "CTL": ctl.as_posix(),
           "LAIATH_LIVENESS_TARGET_S": "1", "LAIATH_GPU_BOOT_ID": "", **env_more}
    return repo, task, ctl, env


def _lr_down_run(kind: str, wrap_body: str) -> tuple[Path, Path, Path, dict]:
    """One `sleep 60` gpu case whose fake STATUS turns unreachable (kind `down`) or reports a new BOOT id (kind `reboot`)
    while the case runs. QUIET_S 60: no evidence step precedes the down verdict. -> (repo, task, ctl, run result)."""
    extra = {"LAIATH_LIVENESS_QUIET_S": "60"}
    seq = "TARGET ok uptime_s=1000\nTARGET host-unreachable detail=fake\n"
    if kind == "reboot":
        seq = f"TARGET ok uptime_s=1000\\nBOOT id={_HR_B1}\nTARGET ok uptime_s=3\\nBOOT id={_HR_B2}\n"
        extra["LAIATH_GPU_BOOT_ID"] = _HR_B1
    repo, task, ctl, env = _lr_fixture({"TD1": "sleep 60"}, wrap_body, **extra)
    _lr_put(ctl, "status.seq", seq)
    _lr_put(ctl, "sample.lines", _LR_SAMPLE + "\n")
    return repo, task, ctl, _live_exec(repo, task, "TD1", env, "--timeout", "45")


def test_liveness_remote() -> None:
    """The remote liveness path of a gpu case through a fake exec wrapper and a fake STATUS (R1, R2, R4; plan K6 / K7).
    Termination: every case is `sleep N` (N <= 60) under a `--timeout` (5-60 s) or ends by the harness's own stuck /
    target-down kill; the wrapper and status scripts never spawn or re-invoke anything; no wait loop."""
    stuck_bundle = _bundle_text(
        {"summary.json": json.dumps({"status": "ok", "targets": [{"threads": [{
            "tid": "4243", "class": "blocked", "top": ["futex_wait", "pthread_mutex_lock", "worker_main"]}]}]}).encode("utf-8"),
         "s1-1.txt": b"frame worker_main\n"},
        "LIVE-CAPTURE kind=hang status=ok dir=/remote/out summary=/remote/out/summary.json reason=-")
    sample_line = _LR_SAMPLE + "\n"
    repos: list[Path] = []

    def lr(row: str, cond: bool, r: dict, ctl: Path, shown: str = "") -> None:
        expect(cond, f"liveness-remote: {row}" + (f" {shown}" if shown else "")
               + ("" if cond else f" ({_live_dbg(r)} calls={_lr_calls(ctl)[-12:]!r} log={r['log'][-400:]!r})"))

    def tag_of(calls: list[str]) -> str:
        for l in calls:
            m = re.search(r'proc_snapshot\.py" sample --case-tag (\S+)', l)
            if m:
                return m.group(1)
        return "?"

    try:
        # --- row 1: a sample per interval carries the case tag and, after the first, the pid:start list; scripts ship on stdin
        repo, task, ctl, env = _lr_fixture({"RS1": "sleep 5"})
        repos.append(repo)
        _lr_put(ctl, "sample.lines", sample_line)
        r = _live_exec(repo, task, "RS1", env)
        calls = _lr_calls(ctl)
        subs = [_lr_sub(l) for l in calls]
        samples = [l for l, s in zip(calls, subs) if s == "sample"]
        tags = {m.group(1) for l in samples for m in [re.search(r'proc_snapshot\.py" sample --case-tag (\S+)', l)] if m}
        case_tags = {m.group(1) for l, s in zip(calls, subs) if s == "case"
                     for m in [re.search(r"LAIATH_CASE_TAG=([^;\s]+);", l)] if m}
        names = _tar_names(_read_text(ctl / "sample.stdin"))
        got = [l for l in r["series"]
               if l.get("sample") and any(p.get("pid") == 4242 for p in l["sample"].get("procs") or [])]
        blk = (_read_json_file(task / "liveness.json").get("targets") or {}).get("gpu") or {}
        lr("remote-sample-by-tag",
           r["rec"].get("outcome") == "PASS" and len(samples) >= 3 and len(tags) == 1 and case_tags == tags
           and any("--pids 4242:777" in l for l in samples[1:]) and "reap" not in subs
           and "proc_snapshot.py" in names and "liveness.py" in names and len(got) >= 3 and bool(blk.get("last_sample")),
           r, ctl, f"samples={len(samples)} tag={tag_of(calls)}")

        # --- row 2: a stuck verdict kills the case, then reap --case-tag with the pid:start list reports clean
        repo, task, ctl, env = _lr_fixture({"RR1": "sleep 60"})
        repos.append(repo)
        _lr_put(ctl, "sample.lines", sample_line)
        _lr_put(ctl, "bundle.txt", stuck_bundle)
        r = _live_exec(repo, task, "RR1", env, "--timeout", "60")
        calls = _lr_calls(ctl)
        subs = [_lr_sub(l) for l in calls]
        tag = tag_of(calls)
        reaps = [l for l, s in zip(calls, subs) if s == "reap"]
        last_sample = max((i for i, s in enumerate(subs) if s == "sample"), default=-1)
        rec = r["rec"]
        lr("remote-reap",
           rec.get("outcome") == "FAIL" and (rec.get("stuck") or {}).get("kind") == "deadlock" and len(reaps) == 1
           and re.search(rf"reap --case-tag {re.escape(tag)} --pids 4242:777 --wait 2(\.0)?\b", reaps[0]) is not None
           and subs.index("reap") > last_sample and "CLEANUP status=clean pids=-" in r["log"]
           and (rec.get("cleanup") or {}).get("status") == "clean"
           and _read_json_file(task / "liveness.json").get("cleanup_pending") == [],
           r, ctl, f"tag={tag}")

        # --- row 3: a survivors reap writes cleanup_pending; the next run on that target reaps first, still survivors ->
        # INCONCLUSIVE cleanup-survivors and the case cmd never runs; once the reap is clean the entry is dropped
        repo, task, ctl, env = _lr_fixture({"CS1": "sleep 60", "CS2": "touch {CTL}/c2.ran"})
        repos.append(repo)
        _lr_put(ctl, "sample.lines", sample_line)
        _lr_put(ctl, "reap.line", "LIVENESS-REAP status=survivors pids=4242\nLIVENESS-REAP status=survivors pids=4242\n"
                                  "LIVENESS-REAP status=clean pids=-\n")
        r1 = _live_exec(repo, task, "CS1", env, "--timeout", "5")
        pend1 = _read_json_file(task / "liveness.json").get("cleanup_pending") or []
        r2 = _live_exec(repo, task, "CS2", env)
        pend2 = _read_json_file(task / "liveness.json").get("cleanup_pending") or []
        reaps2 = [l for l in _lr_calls(ctl) if _lr_sub(l) == "reap"]
        r3 = _live_exec(repo, task, "CS2", env)
        pend3 = _read_json_file(task / "liveness.json").get("cleanup_pending")
        e1 = pend1[0] if pend1 else {}
        lr("cleanup-survivors",
           r1["rec"].get("outcome") == "INCONCLUSIVE" and str(r1["rec"].get("inconclusive_reason")).startswith(_NO_EVIDENCE)
           and "CLEANUP status=survivors pids=4242" in r1["log"]
           and (r1["rec"].get("cleanup") or {}).get("status") == "survivors"
           and len(pend1) == 1 and e1.get("target") == "gpu" and e1.get("pids") == [4242] and bool(e1.get("tag"))
           and "CLEANUP-PENDING target=gpu status=survivors pids=4242" in r2["out"] + r2["err"]
           and r2["rec"].get("outcome") == "INCONCLUSIVE" and r2["rec"].get("inconclusive_reason") == "cleanup-survivors"
           and len(reaps2) == 2 and pend2 == pend1
           and r3["rec"].get("outcome") == "PASS" and (ctl / "c2.ran").exists() and pend3 == [],
           r2, ctl, f"pending={pend1} then dropped={pend3 == []}")
        # the case cmd of run 2 never ran: asserted above through c2.ran only appearing after run 3 (checked here first)

        # --- row 4: every sample call fails while STATUS stays ok -> null signals, suspect (never judged cpu-flat), not FAIL
        repo, task, ctl, env = _lr_fixture({"SF1": "sleep 60"})
        repos.append(repo)
        _lr_put(ctl, "sample.lines", sample_line)
        _lr_put(ctl, "sample.rc", "3\n")
        r = _live_exec(repo, task, "SF1", env, "--timeout", "7")
        subs = [_lr_sub(l) for l in _lr_calls(ctl)]
        lr("remote-sample-fails",
           r["rec"].get("outcome") == "INCONCLUSIVE" and str(r["rec"].get("inconclusive_reason")).startswith(_NO_EVIDENCE)
           and "stuck" not in r["rec"] and len(r["series"]) >= 3 and all(l.get("sample") is None for l in r["series"])
           and any(l.get("state") == "suspect" and l.get("reason") == "sample-unknown" for l in r["series"])
           and subs.count("sample") >= 3
           and not any(x.get("outcome") == "FAIL" for x in _share_recs(task, "SF1")),
           r, ctl, f"sample-calls={subs.count('sample')}")

        # --- row 5: two consecutive non-ok TARGET kinds -> INCONCLUSIVE target-down (rc 8, INFRA abort), no FAIL, no capture
        repo, task, ctl, r = _lr_down_run("down", _LIVEWRAP)
        repos.append(repo)
        subs = [_lr_sub(l) for l in _lr_calls(ctl)]
        pend = _read_json_file(task / "liveness.json").get("cleanup_pending") or []
        inf = _td_infra(task) if (task / "infra.json").is_file() else {}
        rec = r["rec"]
        lr("target-down",
           r["rc"] == 8 and rec.get("outcome") == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "target-down"
           and "stuck" not in rec and not any(x.get("outcome") == "FAIL" for x in _share_recs(task, "TD1"))
           and not {"hang", "gpu", "reap"} & set(subs) and "TARGET-DOWN" in r["log"]
           and len(pend) == 1 and pend[0].get("target") == "gpu" and pend[0].get("pids") == [4242]
           and inf.get("state") == "abort" and r["secs"] < 40,
           r, ctl, f"secs={r['secs']:.1f} pending={len(pend)}")

        # --- row 6: a BOOT id change -> exit 8 with INFRA host-rebooted + INFRA-ABORT, the case is not FAIL
        repo, task, ctl, r = _lr_down_run("reboot", _LIVEWRAP)
        repos.append(repo)
        inf = _td_infra(task) if (task / "infra.json").is_file() else {}
        rec = r["rec"]
        both = r["out"] + r["err"]
        lr("rebooted",
           r["rc"] == 8 and inf.get("state") == "abort" and inf.get("kind") == "host-rebooted"
           and rec.get("outcome") == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "target-down"
           and not any(x.get("outcome") == "FAIL" for x in _share_recs(task, "TD1"))
           and "INFRA host-rebooted" in both and "INFRA-ABORT" in both and r["secs"] < 40,
           r, ctl, f"secs={r['secs']:.1f} kind={inf.get('kind')}")
    finally:
        for rp in repos:
            shutil.rmtree(rp, ignore_errors=True)


# Stub `proc_snapshot.py` for the machine writer (LAIATH_CAPTURE_CMD seam): `machine` -> one `MACHINE-SAMPLE` whose tick
# and gtidle counters accrue with the wall clock at the rate $MACH_DIR/mode names (idle: 1 % cpu / 2 % gpu busy, busy:
# 95 % / 98 %; fail: exit 1, no output). Any other subcommand exits 0 silently. Runs once per call; never loops or spawns.
_MACH_STUB = r'''import json, os, sys, time
if len(sys.argv) < 2 or sys.argv[1] != "machine":
    sys.exit(0)
d = os.environ["MACH_DIR"]


def rd(name, default=""):
    try:
        with open(os.path.join(d, name), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return default


mode = rd("mode", "idle")
if mode == "fail":
    sys.exit(1)
now = time.time()
try:
    st = json.loads(rd("state", "{}"))
except ValueError:
    st = {}
dt = now - st.get("t", now)
busy = mode == "busy"
tot = st.get("tot", 0.0) + dt * 10000
bt = st.get("busy", 0.0) + dt * 10000 * (0.95 if busy else 0.01)
idle = st.get("idle", 0.0) + dt * 1000 * (0.02 if busy else 0.98)
with open(os.path.join(d, "state"), "w", encoding="utf-8") as f:
    json.dump({"t": now, "tot": tot, "busy": bt, "idle": idle}, f)
host = {"uptime_s": 1000}
if rd("cpu_name"):
    host["cpu_name"] = rd("cpu_name")
if rd("boot_id"):
    host["boot_id"] = rd("boot_id")
smp = {
    "t": now, "host": host,
    "cpu": {"busy_ticks": int(bt), "total_ticks": int(tot), "ncpu": 4, "load1": 0.5},
    "gpus": [{"id": "card0/gt0", "idle_ms": int(idle)}], "gpu_reason": "ok"}
if rd("gpu_mem"):
    smp["gpu_mem"] = json.loads(rd("gpu_mem"))
    smp["gpu_mem_reason"] = rd("gpu_mem_reason", "ok")
print("MACHINE-SAMPLE " + json.dumps(smp))
'''


class _MwProc:
    """One `machine-watch` subprocess (log `<repo>/<name>.log`), always bounded by `--until-pid` and stopped by `stop()`
    (terminate, wait 10 s, kill) from the caller's `finally`."""

    def __init__(self, repo: Path, out: Path, interval: float, until_pid: int, env_more: dict | None = None,
                 name: str = "mw") -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_GPU_")}
        env.update(env_more or {})
        self.logf = open(repo / f"{name}.log", "wb")
        self.p = subprocess.Popen(
            [PY, str(SCRIPT), "machine-watch", "--out", str(out), "--interval", str(interval), "--until-pid", str(until_pid)],
            cwd=repo, env=env, stdin=subprocess.DEVNULL, stdout=self.logf, stderr=subprocess.STDOUT)

    def stop(self) -> None:
        try:
            if self.p.poll() is None:
                self.p.terminate()
                try:
                    self.p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.p.kill()
                    self.p.wait(timeout=10)
        finally:
            self.logf.close()


def _mw_reap(p: subprocess.Popen) -> None:
    if p.poll() is None:
        p.kill()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _mw_wait(pred, secs: float, step: float = 0.3):
    """Poll `pred()` until it is truthy or `secs` elapsed (a hard deadline) -> its last value."""
    end = time.monotonic() + secs
    v = pred()
    while not v and time.monotonic() < end:
        time.sleep(step)
        v = pred()
    return v


def _mw_entry(mon, out: Path, name: str = "local") -> dict:
    """`machines.<name>` of a machine-liveness file as the harness-monitor reader returns it ({} when none)."""
    d = mon.read_machine_liveness(out, time.time())
    return ((d or {}).get("machines") or {}).get(name) or {}


def _mw_bound(vsm, stub: Path, seam: dict, interval: float) -> tuple[float, float, float]:
    """Plan §20.11 hand-over bound B = I + P + 1 + t_pid + 3 * T_stub + 1.0 (whole-second `_iso_utc` rounding) + 1.0
    (scheduler jitter), P = 1 (stand-by poll): T_stub = max of 3 timed stub-sampler runs, t_pid = one timed
    `_pid_alive(os.getpid())` -> (T_stub, t_pid, B). Termination: 3 stub runs, each `timeout=30`, never re-invoking."""
    env = {**os.environ, **seam}
    ts = []
    for _ in range(3):
        t0 = time.monotonic()
        subprocess.run([PY, str(stub), "machine"], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
        ts.append(time.monotonic() - t0)
    t0 = time.monotonic()
    vsm._pid_alive(os.getpid())
    t_pid = time.monotonic() - t0
    return max(ts), t_pid, interval + 1 + 1 + t_pid + 3 * max(ts) + 1.0 + 1.0


def _mw_handover(mon, out: Path, new: "_MwProc", new_log: Path, old_pid: int, interval: float, end_old=None,
                 hard_s: float = 90.0) -> dict:
    """Watch a writer hand-over through `collect.read_machine_liveness` every 0.25 s from the call (the old writer's
    first write is already out) until the new writer (`new`) wrote twice: -> gap_max (largest per-machine `age_s`
    seen), stale (any per-machine `stale` True), standing (the new writer logged `standing by`), wrote (distinct
    `updated` values of the new writer). `end_old()` (None: the old writer ends by itself) is called once, when the
    old writer's latest write is >= interval - 0.55 s old (0.3 s before the next one is due, 0.25 s poll slack) and
    the new writer was already standing by at that write. Termination: hard deadline `hard_s`."""
    st = {"upd": None, "tw": time.monotonic(), "stand": False, "ended": False}
    gaps: list = []
    wrote: set = set()
    stale = False
    standing = False
    end = time.monotonic() + hard_s
    while time.monotonic() < end and len(wrote) < 2:
        raw = _read_json_file(out)
        upd, wp = raw.get("updated"), raw.get("writer_pid")
        standing = standing or "standing by" in _read_text(new_log)
        if upd != st["upd"]:
            st["upd"], st["tw"], st["stand"] = upd, time.monotonic(), standing
            if wp == new.p.pid:
                wrote.add(upd)
        if end_old is not None and not st["ended"] and wp == old_pid and st["stand"] \
                and time.monotonic() - st["tw"] >= interval - 0.55:
            st["ended"] = True
            end_old()
        d = mon.read_machine_liveness(out, time.time()) or {}
        for e in (d.get("machines") or {}).values():
            if e.get("age_s") is not None:
                gaps.append(e["age_s"])
            stale = stale or bool(e.get("stale"))
        time.sleep(0.25)
    return {"gap_max": max(gaps) if gaps else None, "stale": stale, "standing": standing, "wrote": wrote}


def test_machine_watch() -> None:
    """`machine-watch` and the run sampler (R7; plan K10), the local sample answered by a stub through LAIATH_CAPTURE_CMD
    (the box's own /proc is not the point; the real one is `machine-watch-live`).
    Termination: every watcher carries `--until-pid` (this process, or a sentinel that sleeps at most 60 s) and is
    terminated / killed in `finally`; every wait loop has a hard deadline; the one case is `sleep 5`; the stub and the
    sentinel never spawn or re-invoke anything."""
    repo = _live_skill_repo()
    md = Path(_mkdtemp(prefix="vstatus-mw-"))
    md2 = Path(_mkdtemp(prefix="vstatus-mw-fail-"))
    mon = _hm_collect()
    stops: list = []
    stub = md / "stub.py"
    stub.write_text(_MACH_STUB, encoding="utf-8")
    seam = {"LAIATH_CAPTURE_CMD": shlex.join([PY, stub.as_posix()]), "MACH_DIR": md.as_posix(), "LAIATH_RUN_SAMPLER": "0"}
    me = os.getpid()

    def mode(m: str, d: Path = md) -> None:
        (d / "mode").write_text(m, encoding="utf-8")

    try:
        # --- machine idle-busy: idle then busy through the writer, read back through the harness-monitor reader
        mode("idle")
        out1 = md / "m1.json"
        w1 = _MwProc(repo, out1, 2, me, seam, name="mw1")
        stops.append(w1.stop)

        def both(state: str):
            e = _mw_entry(mon, out1)
            g = (e.get("gpus") or [{}])[0]
            return e if e.get("cpu_state") == state and g.get("state") == state else None

        ei = _mw_wait(lambda: both("idle"), 40)
        mode("busy")
        eb = _mw_wait(lambda: both("busy"), 40)
        ok_idle = bool(ei) and ei["cpu_busy_pct"] < 5 and ei["gpus"][0]["busy_pct"] < 5
        ok_busy = (bool(eb) and eb["cpu_busy_pct"] >= 50 and eb["gpus"][0]["busy_pct"] >= 50 and bool(eb.get("last_sample"))
                   and not eb["stale"] and _read_json_file(out1).get("writer_pid") == w1.p.pid)
        expect(ok_idle and ok_busy, f"machine-watch: machine idle-busy cpu and gpu idle then busy (idle={ei}, busy={eb})")

        # --- machine no-case: no case, no liveness.json: last_sample still advances; an unreachable box stays an entry
        mode("idle")
        out2 = md / "m2.json"
        w2 = _MwProc(repo, out2, 1, me, seam, name="mw2")
        stops.append(w2.stop)
        seen: list = []

        def advanced() -> bool:
            ls = _mw_entry(mon, out2).get("last_sample")
            if ls and ls not in seen:
                seen.append(ls)
            return len(seen) >= 3

        advanced_ok = bool(_mw_wait(advanced, 30))
        mode("fail", md2)
        out3 = md2 / "m3.json"
        w3 = _MwProc(repo, out3, 1, me, {**seam, "MACH_DIR": md2.as_posix()}, name="mw3")
        stops.append(w3.stop)
        e3 = _mw_wait(lambda: (lambda e: e if e.get("reachable") is False else None)(_mw_entry(mon, out3)), 30)
        expect(advanced_ok and not (repo / ".laiath" / "tasks").exists() and bool(e3) and e3.get("cpu_busy_pct") is None
               and e3.get("cpu_state") == "unknown" and bool(e3.get("last_sample")),
               f"machine-watch: machine no-case last_sample advanced over {len(seen)} writes, unreachable entry={e3}")

        # --- until-pid-exit: the watcher ends rc 0 within 2 intervals (+ slack for tasklist / process start) of the child
        out5 = md / "m5.json"
        sentinel = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sentinel))
        w5 = _MwProc(repo, out5, 2, sentinel.pid, seam, name="mw5")
        stops.append(w5.stop)
        _mw_wait(lambda: bool(_mw_entry(mon, out5).get("last_sample")), 40)
        _mw_reap(sentinel)
        t0 = time.monotonic()
        try:
            rc5 = w5.p.wait(timeout=6)
        except subprocess.TimeoutExpired:
            rc5 = None
        secs5 = time.monotonic() - t0
        expect(rc5 == 0 and secs5 <= 6, f"machine-watch: until-pid-exit watcher rc={rc5} {secs5:.1f}s after the child ended")

        # --- tunables-default: K5 defaults with the env unset, and an invalid / out-of-range value falls back (RT-11)
        import importlib.util
        sys.path.insert(0, str(SCRIPT.parent))  # validation_status.py imports the sibling `common` package
        try:
            spec = importlib.util.spec_from_file_location("vs_mod_tunables", SCRIPT)
            vsm = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(vsm)
        finally:
            sys.path.pop(0)
        names = ["LAIATH_LIVENESS_INTERVAL_S", "LAIATH_LIVENESS_QUIET_S", "LAIATH_LIVENESS_CONFIRM_S",
                 "LAIATH_CLEANUP_WAIT_S", "LAIATH_LIVENESS_TARGET_S"]
        saved = {n: os.environ.pop(n, None) for n in names}
        try:
            dflt = {"interval": 30.0, "quiet": 600.0, "confirm": 120.0, "cleanup_wait": 60.0, "target": 60.0}
            got_default = vsm._liveness_cfg()
            bad_quiet = []
            for bad in ("abc", "-1"):
                os.environ["LAIATH_LIVENESS_QUIET_S"] = bad
                bad_quiet.append(vsm._liveness_cfg()["quiet"])
        finally:
            for n, v in saved.items():
                if v is None:
                    os.environ.pop(n, None)
                else:
                    os.environ[n] = v
        expect(got_default == dflt and bad_quiet == [600.0, 600.0],
               f"machine-watch: tunables-default cfg={got_default}, invalid QUIET_S -> {bad_quiet}")

        # --- machine-sample-forms: a target whose login shell is cmd.exe (Windows sshd) rejects the POSIX one-liner;
        # the `python -c` form answers and is tried first on the next sample; an unreachable target (rc 255) stops
        calls = md / "forms.log"
        cmdwrap = _sh_script(md / "cmdwrap.sh", "#!/bin/bash\n"
                             f"printf '%s\\n' \"${{1:0:12}}\" >> '{calls.as_posix()}'\n"
                             "case \"$1\" in export*) echo \"'export' is not recognized as an internal or external "
                             "command\"; exit 1;; esac\n"
                             "exec bash -c \"$1\"\n")
        rcap = vsm._RemoteCapture(repo, md / "cap-forms", 0, "true", cmdwrap, "T", md / "none.log")
        t1 = rcap.machine_sample(60.0) or ""
        n1 = len(_read_text(calls).splitlines())
        t2 = rcap.machine_sample(60.0) or ""
        seq = _read_text(calls).splitlines()
        downwrap = _sh_script(md / "downwrap.sh", f"#!/bin/bash\necho x >> '{(md / 'down.log').as_posix()}'\nexit 255\n")
        tdown = vsm._RemoteCapture(repo, md / "cap-down", 0, "true", downwrap, "T", md / "none.log").machine_sample(30.0)
        ndown = len(_read_text(md / "down.log").splitlines())
        expect("MACHINE-SAMPLE {" in t1 and "MACHINE-SAMPLE {" in t2 and rcap._form in ("python", "python3")
               and seq[0].startswith("export") and len(seq) == n1 + 1 and not seq[n1].startswith("export")
               and ndown == 1 and "MACHINE-SAMPLE" not in (tdown or ""),
               f"machine-watch: machine-sample-forms form={rcap._form} calls={seq} down calls={ndown} "
               f"t1={t1[-300:]!r}")

        # --- posix-bash: a WSL launcher first on PATH is never the exec shell on Windows (its ssh would run in the VM)
        launchers = [r"C:\Windows\System32\bash.exe", r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\bash.exe"]
        hosts = [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe", "/usr/bin/bash"]
        real_which = vsm.shutil.which
        try:
            vsm.shutil.which = lambda n, *a, **k: launchers[0] if n == "bash" else real_which(n, *a, **k)
            picked = vsm._posix_bash()
        finally:
            vsm.shutil.which = real_which
        pick_ok = (not vsm._wsl_launcher(picked)) if sys.platform == "win32" and real_which("git") else True
        expect(all(vsm._wsl_launcher(p) for p in launchers) and not any(vsm._wsl_launcher(p) for p in hosts)
               and pick_ok, f"machine-watch: posix-bash picked {picked!r} with the WSL launcher first on PATH")

        # --- idle-pct-invalid: an invalid LAIATH_MACHINE_IDLE_PCT falls back to the default; the watcher keeps writing
        mode("idle")
        out6 = md / "m6.json"
        w6 = _MwProc(repo, out6, 1, me, {**seam, "LAIATH_MACHINE_IDLE_PCT": "abc"}, name="mw6")
        stops.append(w6.stop)
        e6 = _mw_wait(lambda: _mw_entry(mon, out6).get("last_sample"), 40)
        alive6 = w6.p.poll() is None
        w6.stop()
        log6 = _read_text(repo / "mw6.log")
        expect(bool(e6) and alive6 and "Traceback" not in log6,
               f"machine-watch: idle-pct-invalid wrote={e6} alive={alive6}, log={log6[-300:]!r}")

        # --- published-target: a watcher started without LAIATH_GPU_EXEC (the local monitor's) samples the GPU target a
        # live run published in `<out>.target.json` (the real `machine` probe through a local `bash -c` wrapper), and
        # drops the `gpu` entry once that run's pid is gone
        out7 = md / "m7.json"
        sent7 = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sent7))
        wrap7 = _sh_script(md / "pubwrap.sh", '#!/bin/bash\nexec bash -c "$1"\n')
        Path(str(out7) + ".target.json").write_text(json.dumps(
            {"pid": sent7.pid, "at": _stamp_ago(0), "env": {"LAIATH_GPU_EXEC": wrap7}}), encoding="utf-8")
        w7 = _MwProc(repo, out7, 1, me, seam, name="mw7")
        stops.append(w7.stop)
        g7 = _mw_wait(lambda: (lambda e: e if e.get("reachable") is True else None)(_mw_entry(mon, out7, "gpu")), 60)
        _mw_reap(sent7)
        gone7 = _mw_wait(lambda: "gpu" not in ((_read_json_file(out7) or {}).get("machines") or {}), 30)
        expect(bool(g7) and bool(gone7) and bool(_mw_entry(mon, out7).get("last_sample")),
               f"machine-watch: published-target gpu entry={g7} dropped after the run pid ended={gone7}, "
               f"log={_read_text(repo / 'mw7.log')[-300:]!r}")

        # --- published-target-not-followed-in-process: the in-process sampler path (`follow_published=False`, what
        # `_RunSampler` runs inside a `cmd_run` process) ignores a live-pid published target: no `gpu` entry, and
        # `LAIATH_GPU_EXEC` never appears in this process's os.environ while its loop thread writes 2 samples.
        # Termination: the loop thread ends on `stop8` (set in `finally` of this row, joined 10 s); the wait loop has a
        # 40 s hard deadline; the sentinel sleeps at most 60 s and is reaped.
        import threading
        mode("idle")
        out8 = md / "m8.json"
        sent8 = subprocess.Popen([PY, "-c", "import time; time.sleep(60)"], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sent8))
        Path(str(out8) + ".target.json").write_text(json.dumps(
            {"pid": sent8.pid, "at": _stamp_ago(0), "env": {"LAIATH_GPU_EXEC": wrap7}}), encoding="utf-8")
        stop8 = threading.Event()
        env_keys = ("LAIATH_CAPTURE_CMD", "MACH_DIR", "LAIATH_GPU_EXEC")
        saved8 = {k: os.environ.get(k) for k in env_keys}
        os.environ.pop("LAIATH_GPU_EXEC", None)
        os.environ.update({k: seam[k] for k in ("LAIATH_CAPTURE_CMD", "MACH_DIR")})
        leaked8: list = []
        seen8: list = []
        th8 = threading.Thread(target=lambda: vsm._machine_watch_loop(repo, out8, 1.0, stop8), daemon=True)
        try:
            th8.start()
            t_end8 = time.monotonic() + 40
            while len(seen8) < 2 and time.monotonic() < t_end8:
                if os.environ.get("LAIATH_GPU_EXEC") is not None:
                    leaked8.append(os.environ.get("LAIATH_GPU_EXEC"))
                u8 = (_read_json_file(out8) or {}).get("updated")
                if u8 and u8 not in seen8:
                    seen8.append(u8)
                time.sleep(0.05)
            machines8 = (_read_json_file(out8) or {}).get("machines") or {}
        finally:
            stop8.set()
            th8.join(timeout=10)
            for k, v in saved8.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        expect(len(seen8) >= 2 and "gpu" not in machines8 and "local" in machines8 and not leaked8,
               f"machine-watch: published-target-not-followed-in-process writes={len(seen8)} machines={sorted(machines8)} "
               f"environ LAIATH_GPU_EXEC seen={leaked8}")

        # --- rev8 (plan §20.2, §20.11): a writer that finds the lock held stands by and takes over when it frees.
        # Termination: every watcher carries `--until-pid` (this process or a sentinel that sleeps at most 60 s) and is
        # terminated / killed in `finally`; the `exec` row's command is `sleep 8`; every wait has a hard deadline; the
        # stub, the wrapper and the sentinels never spawn or re-invoke anything.
        sleeper = [PY, "-c", "import time; time.sleep(60)"]
        rkeys = ("LAIATH_MACHINE_LIVENESS", "LAIATH_LIVENESS_INTERVAL_S", "LAIATH_CAPTURE_CMD", "MACH_DIR",
                 "LAIATH_RUN_SAMPLER", "LAIATH_GPU_EXEC")

        def gm(r: dict) -> float:
            return r["gap_max"] if r["gap_max"] is not None else -1.0

        # mw-standby-handover: A holds; B stands by; A's process is killed 0.3 s before its next write is due; B takes over
        t_stub, t_pid, bound = _mw_bound(vsm, stub, seam, 4)
        outh = md / "h1.json"
        ha = _MwProc(repo, outh, 4, me, seam, name="mwh-a")
        stops.append(ha.stop)
        _mw_wait(lambda: _read_json_file(outh).get("writer_pid") == ha.p.pid, 40)
        hb = _MwProc(repo, outh, 4, me, seam, name="mwh-b")
        stops.append(hb.stop)
        rh = _mw_handover(mon, outh, hb, repo / "mwh-b.log", ha.p.pid, 4, end_old=lambda: _mw_reap(ha.p))
        logh = _read_text(repo / "mwh-b.log")
        expect(f"another writer is live for {outh}; standing by" in logh and f"took over {outh}" in logh
               and len(rh["wrote"]) >= 2 and _read_json_file(outh).get("writer_pid") == hb.p.pid
               and not rh["stale"] and rh["gap_max"] is not None and rh["gap_max"] <= bound < 12,
               f"machine-watch: mw-standby-handover writer_pid {ha.p.pid} -> {hb.p.pid}, per-machine stale={rh['stale']}, "
               f"gap_max={gm(rh):.1f} bound={bound:.1f} limit=12 (T_stub={t_stub:.2f} t_pid={t_pid:.2f}), log={logh!r}")

        # mw-run-to-monitor: the in-process run sampler writes first; a machine-watch stands by; samp.stop(); it takes over
        t_stub, t_pid, bound = _mw_bound(vsm, stub, seam, 4)
        outr = md / "r1.json"
        saved_r = {k: os.environ.get(k) for k in rkeys}
        samp = None
        try:
            os.environ.pop("LAIATH_RUN_SAMPLER", None)
            os.environ.pop("LAIATH_GPU_EXEC", None)
            os.environ.update({"LAIATH_MACHINE_LIVENESS": str(outr), "LAIATH_LIVENESS_INTERVAL_S": "4",
                               "LAIATH_CAPTURE_CMD": seam["LAIATH_CAPTURE_CMD"], "MACH_DIR": seam["MACH_DIR"]})
            vsm._RunSampler._live = None
            samp = vsm._RunSampler.maybe_start(repo)
            _mw_wait(lambda: _read_json_file(outr).get("writer_pid") == me, 40)
            wr = _MwProc(repo, outr, 4, me, seam, name="mwr-w")
            stops.append(wr.stop)
            rr = _mw_handover(mon, outr, wr, repo / "mwr-w.log", me, 4, end_old=samp.stop if samp is not None else None)
            if samp is not None and samp.thread is not None:
                samp.thread.join(timeout=10)
            samp_ended = samp is not None and not samp.alive()
        finally:
            if samp is not None:
                samp.stop()
            for k, v in saved_r.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        logr = _read_text(repo / "mwr-w.log")
        expect(samp is not None and "standing by" in logr and f"took over {outr}" in logr and len(rr["wrote"]) >= 2
               and samp_ended and _read_json_file(outr).get("writer_pid") == wr.p.pid
               and not rr["stale"] and rr["gap_max"] is not None and rr["gap_max"] <= bound < 12,
               f"machine-watch: mw-run-to-monitor writer_pid {me} -> {wr.p.pid} after samp.stop(), sampler thread ended={samp_ended}, "
               f"gap_max={gm(rr):.1f} bound={bound:.1f} limit=12 (T_stub={t_stub:.2f} t_pid={t_pid:.2f}), "
               f"stale={rr['stale']}, log={logr!r}")

        # mw-run-exit-handover: a real `exec` process (its in-process sampler wrote first) ends on its own, mid-cycle;
        # a machine-watch started after its first write stands by and takes over (the natural trigger, prd (i).1)
        t_stub, t_pid, bound = _mw_bound(vsm, stub, seam, 4)
        oute = md / "e1.json"
        xtask = repo / ".laiath" / "tasks" / "ms-exec"
        xtask.mkdir(parents=True, exist_ok=True)
        xenv = {k: v for k, v in os.environ.items() if k not in ("LAIATH_RUN_SAMPLER",) and not k.startswith("LAIATH_GPU_")}
        xenv.update({"LAIATH_MACHINE_LIVENESS": str(oute), "LAIATH_LIVENESS_INTERVAL_S": "4", "LAIATH_CAPTURE_BUDGET": "5",
                     "LAIATH_CAPTURE_CMD": seam["LAIATH_CAPTURE_CMD"], "MACH_DIR": seam["MACH_DIR"]})
        xlog = open(repo / "mwx.log", "wb")
        xp = subprocess.Popen([PY, str(SCRIPT), "exec", str(xtask), "--tag", "mwx", "--cap-min", "1", "--", "sleep 8"],
                              cwd=repo, env=xenv, stdin=subprocess.DEVNULL, stdout=xlog, stderr=subprocess.STDOUT)
        stops.append(lambda: (_mw_reap(xp), xlog.close()))
        _mw_wait(lambda: _read_json_file(oute).get("writer_pid") == xp.pid, 60)
        we = _MwProc(repo, oute, 4, me, seam, name="mwe-w")
        stops.append(we.stop)
        re_ = _mw_handover(mon, oute, we, repo / "mwe-w.log", xp.pid, 4)
        try:
            rcx = xp.wait(timeout=30)
        except subprocess.TimeoutExpired:
            rcx = None
        loge = _read_text(repo / "mwe-w.log")
        expect(f"another writer is live for {oute}; standing by" in loge and f"took over {oute}" in loge
               and len(re_["wrote"]) >= 2 and rcx == 0 and _read_json_file(oute).get("writer_pid") == we.p.pid
               and not re_["stale"] and re_["gap_max"] is not None and re_["gap_max"] <= bound < 12,
               f"machine-watch: mw-run-exit-handover writer_pid {xp.pid} -> {we.p.pid} after the exec process ended rc={rcx}, "
               f"gap_max={gm(re_):.1f} bound={bound:.1f} limit=12 (T_stub={t_stub:.2f} t_pid={t_pid:.2f}), "
               f"stale={re_['stale']}, log={loge!r}, exec log={_read_text(repo / 'mwx.log')[-300:]!r}")

        # run-sampler-standby: the watcher holds the lock; maybe_start still returns a live sampler that stands by
        # (writer_pid stays the watcher) and takes over once the watcher's sentinel is gone
        outs = md / "s1.json"
        sent_s = subprocess.Popen(sleeper, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sent_s))
        ws = _MwProc(repo, outs, 1.5, sent_s.pid, seam, name="mws")
        stops.append(ws.stop)
        _mw_wait(lambda: _read_json_file(outs).get("writer_pid") == ws.p.pid, 40)
        saved_s = {k: os.environ.get(k) for k in rkeys}
        samp_s = None
        try:
            os.environ.pop("LAIATH_RUN_SAMPLER", None)
            os.environ.pop("LAIATH_GPU_EXEC", None)
            os.environ.update({"LAIATH_MACHINE_LIVENESS": str(outs), "LAIATH_LIVENESS_INTERVAL_S": "1.5",
                               "LAIATH_CAPTURE_CMD": seam["LAIATH_CAPTURE_CMD"], "MACH_DIR": seam["MACH_DIR"]})
            vsm._RunSampler._live = None
            samp_s = vsm._RunSampler.maybe_start(repo)
            live_s = samp_s is not None and samp_s.alive()
            held_by: set = set()
            t_end_s = time.monotonic() + 3
            while time.monotonic() < t_end_s:  # bounded: 3 s
                held_by.add(_read_json_file(outs).get("writer_pid"))
                time.sleep(0.25)
            _mw_reap(sent_s)
            took_s = _mw_wait(lambda: _read_json_file(outs).get("writer_pid") == me, 30)
            still_s = samp_s is not None and samp_s.alive()
        finally:
            if samp_s is not None:
                samp_s.stop()
            for k, v in saved_s.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        expect(live_s and held_by == {ws.p.pid} and bool(took_s) and still_s,
               f"machine-watch: run-sampler-standby sampler alive={live_s}, writer pids while the watcher held the lock={held_by}, "
               f"took over after the watcher's sentinel ended={bool(took_s)} (still alive={still_s})")

        # mw-standby-until-pid: a standing-by watcher whose --until-pid dies exits rc 0 within 4 s and never writes
        outu = md / "u1.json"
        wu_a = _MwProc(repo, outu, 1.5, me, seam, name="mwu-a")
        stops.append(wu_a.stop)
        _mw_wait(lambda: _read_json_file(outu).get("writer_pid") == wu_a.p.pid, 40)
        sent_u = subprocess.Popen(sleeper, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sent_u))
        wu_b = _MwProc(repo, outu, 1.5, sent_u.pid, seam, name="mwu-b")
        stops.append(wu_b.stop)
        _mw_wait(lambda: "standing by" in _read_text(repo / "mwu-b.log"), 40)
        _mw_reap(sent_u)
        t0u = time.monotonic()
        b_wrote = False
        while wu_b.p.poll() is None and time.monotonic() - t0u < 10:  # bounded: 10 s
            b_wrote = b_wrote or _read_json_file(outu).get("writer_pid") == wu_b.p.pid
            time.sleep(0.25)
        rcu, secsu = wu_b.p.poll(), time.monotonic() - t0u
        expect(rcu == 0 and secsu <= 4 and not b_wrote and _read_json_file(outu).get("writer_pid") == wu_a.p.pid,
               f"machine-watch: mw-standby-until-pid standby watcher rc={rcu} {secsu:.1f}s after its until-pid ended, "
               f"wrote={b_wrote}, writer_pid={_read_json_file(outu).get('writer_pid')}")

        # mw-stale-no-writer: with every writer ended the file ages past 3 * interval_s and is stale (D77), not before
        outn = md / "n1.json"
        sent_n = subprocess.Popen(sleeper, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stops.append(lambda: _mw_reap(sent_n))
        wn = _MwProc(repo, outn, 1.5, sent_n.pid, seam, name="mwn")
        stops.append(wn.stop)
        _mw_wait(lambda: bool(_mw_entry(mon, outn).get("last_sample")), 40)
        fresh_live = not vsm._machine_file_stale(outn)
        _mw_reap(sent_n)
        try:
            rcn = wn.p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            rcn = None
        t_last = max(vsm._iso_parse(m.get("last_sample")) or 0.0
                     for m in (_read_json_file(outn).get("machines") or {}).values())
        stale_n = _mw_wait(lambda: vsm._machine_file_stale(outn), 15, step=0.25)
        waited_n = time.time() - t_last
        coll_n = mon.read_machine_liveness(outn, time.time()) or {}
        expect(fresh_live and rcn == 0 and bool(stale_n) and waited_n > 3 * 1.5 and bool(coll_n.get("stale"))
               and _read_json_file(outn).get("writer_pid") == wn.p.pid,
               f"machine-watch: mw-stale-no-writer fresh while the writer lived={fresh_live}, writer rc={rcn}, stale={bool(stale_n)} "
               f"{waited_n:.1f}s after the last sample (limit 4.5 s), collector stale={coll_n.get('stale')}")

        # mw-cpu-name: host.cpu_name of the sample is copied into the writer entry; absent -> None
        cn_a, cn_b = md / "cn-a", md / "cn-b"
        cn_a.mkdir()
        cn_b.mkdir()
        (cn_a / "cpu_name").write_text("Test CPU Model 9000", encoding="utf-8")
        oca, ocb = md / "cna.json", md / "cnb.json"
        wca = _MwProc(repo, oca, 1, me, {**seam, "MACH_DIR": cn_a.as_posix()}, name="mwcna")
        stops.append(wca.stop)
        wcb = _MwProc(repo, ocb, 1, me, {**seam, "MACH_DIR": cn_b.as_posix()}, name="mwcnb")
        stops.append(wcb.stop)
        _mw_wait(lambda: bool((_read_json_file(oca).get("machines") or {}).get("local")), 40)
        _mw_wait(lambda: bool((_read_json_file(ocb).get("machines") or {}).get("local")), 40)
        ena = (_read_json_file(oca).get("machines") or {}).get("local") or {}
        enb = (_read_json_file(ocb).get("machines") or {}).get("local") or {}
        expect(ena.get("cpu_name") == "Test CPU Model 9000" and "cpu_name" in enb and enb["cpu_name"] is None,
               f"machine-watch: mw-cpu-name sample host.cpu_name -> entry cpu_name={ena.get('cpu_name')!r}, "
               f"sample without it -> {enb.get('cpu_name')!r} (key present={'cpu_name' in enb})")

        # mw-boot-id: host.boot_id of the sample is copied into the writer entry; absent -> None (key present). Join
        # (RT-4): the collector header built on the writer's own file marks each non-local row harness_host True when
        # every entry shares the boot_id; a pending gpu entry (boot_id None) yields None, never False.
        bi_a, bi_b, bi_out = md / "bi-a", md / "bi-b", md / "bi-out"
        bi_a.mkdir()
        bi_b.mkdir()
        bi_out.mkdir()
        (bi_a / "boot_id").write_text("boot-id-test-0001", encoding="utf-8")
        oba, obb = md / "bia.json", md / "bib.json"
        wba = _MwProc(repo, oba, 1, me, {**seam, "MACH_DIR": bi_a.as_posix()}, name="mwbia")
        stops.append(wba.stop)
        wbb = _MwProc(repo, obb, 1, me, {**seam, "MACH_DIR": bi_b.as_posix()}, name="mwbib")
        stops.append(wbb.stop)
        _mw_wait(lambda: bool((_read_json_file(oba).get("machines") or {}).get("local")), 40)
        _mw_wait(lambda: bool((_read_json_file(obb).get("machines") or {}).get("local")), 40)
        eba = (_read_json_file(oba).get("machines") or {}).get("local") or {}
        ebb = (_read_json_file(obb).get("machines") or {}).get("local") or {}
        expect(eba.get("boot_id") == "boot-id-test-0001" and "boot_id" in ebb and ebb["boot_id"] is None,
               f"machine-watch: mw-boot-id sample host.boot_id -> entry boot_id={eba.get('boot_id')!r}, "
               f"sample without it -> {ebb.get('boot_id')!r} (key present={'boot_id' in ebb})")
        # join: local (stub, boot_id file) + gpu (wrapper printing the same boot_id)
        fastg = _sh_script(md / "bifast.sh", r'''#!/bin/bash
cat > /dev/null
t=$(date +%s)
printf 'MACHINE-SAMPLE {"t": %s, "host": {"uptime_s": 1000, "boot_id": "boot-id-test-0001"}, "cpu": {"busy_ticks": %s, "total_ticks": %s, "ncpu": 4, "load1": 0.5}, "gpus": [{"id": "card0/gt0", "idle_ms": %s}], "gpu_reason": "ok"}\n' "$t" "$((t*100))" "$((t*1000))" "$((t*900))"
''')
        obj = bi_out / "machine-liveness.json"
        wbj = _MwProc(repo, obj, 1, me, {**seam, "MACH_DIR": bi_a.as_posix(), "LAIATH_GPU_EXEC": fastg}, name="mwbij")
        stops.append(wbj.stop)
        from types import SimpleNamespace
        bi_ctx = SimpleNamespace(task_dir=None, now=time.time(), layout={"artifacts": str(bi_out)}, warnings=[])

        def _bi_rows() -> dict:
            hh = mon.default_header()
            mon._liveness_header(bi_ctx, hh)
            return {r["machine"]: r for r in (hh.get("machines") or [])}

        pend_ok = True
        t0b = time.monotonic()
        rows_j: dict = {}
        while time.monotonic() - t0b < 40:  # bounded: 40 s
            ent_g = _mw_entry(mon, obj, "gpu")
            if str(ent_g.get("gpu_reason") or "").startswith("remote sample pending"):
                pend_ok = pend_ok and "boot_id" in ent_g and ent_g["boot_id"] is None and _bi_rows()["gpu"]["harness_host"] is None
            if ent_g.get("boot_id"):
                bi_ctx.now = time.time()
                rows_j = _bi_rows()
                break
            time.sleep(0.2)
        expect(pend_ok and rows_j.get("local", {}).get("harness_host") is True
               and rows_j.get("gpu", {}).get("harness_host") is True,
               f"machine-watch: mw-boot-id join local harness_host={rows_j.get('local', {}).get('harness_host')!r}, "
               f"gpu harness_host={rows_j.get('gpu', {}).get('harness_host')!r} "
               f"({rows_j.get('gpu', {}).get('harness_host_reason')!r}), pending entry kept boot_id None={pend_ok}")

        # mw-gpu-mem: gpu_mem (list) and gpu_mem_reason of the sample are copied unchanged into the writer entry;
        # a sample without them -> None and ''
        gm_a, gm_b = md / "gm-a", md / "gm-b"
        gm_a.mkdir()
        gm_b.mkdir()
        gm_list = [
            {"id": "card0", "name": "Test GPU", "pool": "vram", "pci": "0000:03:00.0",
             "used": 1073741824, "total": 4294967296, "reason": "ok"},
            {"id": "card1", "name": "Test GPU 2", "pool": "vram", "pci": "0000:04:00.0",
             "used": None, "total": None, "reason": "no permission: test"},
        ]
        (gm_a / "gpu_mem").write_text(json.dumps(gm_list), encoding="utf-8")
        (gm_a / "gpu_mem_reason").write_text("ok", encoding="utf-8")
        ogma, ogmb = md / "gma.json", md / "gmb.json"
        wgma = _MwProc(repo, ogma, 1, me, {**seam, "MACH_DIR": gm_a.as_posix()}, name="mwgma")
        stops.append(wgma.stop)
        wgmb = _MwProc(repo, ogmb, 1, me, {**seam, "MACH_DIR": gm_b.as_posix()}, name="mwgmb")
        stops.append(wgmb.stop)
        _mw_wait(lambda: bool((_read_json_file(ogma).get("machines") or {}).get("local")), 40)
        _mw_wait(lambda: bool((_read_json_file(ogmb).get("machines") or {}).get("local")), 40)
        egma = (_read_json_file(ogma).get("machines") or {}).get("local") or {}
        egmb = (_read_json_file(ogmb).get("machines") or {}).get("local") or {}
        expect(egma.get("gpu_mem") == gm_list and egma.get("gpu_mem_reason") == "ok"
               and "gpu_mem" in egmb and egmb["gpu_mem"] is None and egmb.get("gpu_mem_reason") == "",
               f"machine-watch: mw-gpu-mem sample gpu_mem -> entry gpu_mem={egma.get('gpu_mem')!r} "
               f"reason={egma.get('gpu_mem_reason')!r}, sample without it -> {egmb.get('gpu_mem')!r} / "
               f"{egmb.get('gpu_mem_reason')!r} (key present={'gpu_mem' in egmb})")

        # mw-remote-slow-local-fresh: a gpu wrapper that sleeps 5 s (> 2 * interval 1.5) never ages the local entry; the
        # gpu entry reads `remote sample pending` until two legs finished, is never stale, then carries data
        slow = _sh_script(md / "slowwrap.sh", r'''#!/bin/bash
cat > /dev/null
sleep 5
t=$(date +%s)
printf 'MACHINE-SAMPLE {"t": %s, "host": {"uptime_s": 1000}, "cpu": {"busy_ticks": %s, "total_ticks": %s, "ncpu": 4, "load1": 0.5}, "gpus": [{"id": "card0/gt0", "idle_ms": %s}], "gpu_reason": "ok"}\n' "$t" "$((t*100))" "$((t*1000))" "$((t*900))"
''')
        t_stub, t_pid, _b = _mw_bound(vsm, stub, seam, 1.5)
        outg = md / "g1.json"
        wg = _MwProc(repo, outg, 1.5, me, {**seam, "LAIATH_GPU_EXEC": slow}, name="mwg")
        stops.append(wg.stop)
        _mw_wait(lambda: bool(_mw_entry(mon, outg).get("last_sample")), 40)
        t0g = time.monotonic()
        stale_g = False
        pending_seen = False
        data_seen = False
        local_max = 0.0
        while time.monotonic() - t0g < 30 and (time.monotonic() - t0g < 14 or not data_seen):  # bounded: 30 s
            dg = mon.read_machine_liveness(outg, time.time()) or {}
            for nm, e in (dg.get("machines") or {}).items():
                stale_g = stale_g or bool(e.get("stale"))
                if nm == "local" and e.get("age_s") is not None:
                    local_max = max(local_max, e["age_s"])
                if nm == "gpu":
                    pending_seen = pending_seen or str(e.get("gpu_reason") or "").startswith("remote sample pending")
                    data_seen = data_seen or (e.get("reachable") is True and isinstance(e.get("cpu_busy_pct"), (int, float)))
            time.sleep(0.25)
        local_lim = 1.5 + 1 + t_stub + 1.0 + 1.0
        expect(not stale_g and pending_seen and data_seen and local_max <= local_lim and wg.p.poll() is None,
               f"machine-watch: mw-remote-slow-local-fresh never stale={not stale_g}, gpu pending seen={pending_seen}, "
               f"gpu data after two legs={data_seen}, local age max={local_max:.1f} <= {local_lim:.1f} (T_stub={t_stub:.2f})")
    finally:
        for stop in stops:
            stop()
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(md, ignore_errors=True)
        shutil.rmtree(md2, ignore_errors=True)


def test_liveness_remote_live() -> None:
    """Opt-in (Linux, real tools): the real `proc_snapshot.py` shipped on stdin through a local `cd / && exec bash -c`
    wrapper finds the tagged case by /proc environ, a spin ends stuck and the reap through the wrapper is clean; an
    unreachable STATUS and a BOOT change end INFRA (plan K6 / K7). Termination: the spin ends by the harness's stuck
    verdict under `--timeout 240` (a missed verdict ends INCONCLUSIVE, never a hang); the down / reboot cases are
    `sleep 60` under `--timeout 45`, killed on the down verdict; nothing re-invokes anything."""
    if not sys.platform.startswith("linux"):
        print("SKIP: liveness-remote-live linux-only")
        return
    work = Path(_mkdtemp(prefix="vstatus-liveness-remote-live-"))
    repos: list[Path] = []
    try:
        exe = _build_rust(_LIVE_TARGETS / "stuck.rs", work)
        repo, task, ctl, env = _lr_fixture({"RL1": f"{exe.as_posix()} spin"}, _LR_REALWRAP,
                                           LAIATH_CAPTURE_BUDGET="90", LAIATH_CLEANUP_WAIT_S="10")
        repos.append(repo)
        r = _live_exec(repo, task, "RL1", env, "--timeout", "240")
        procs = [l["sample"]["procs"] for l in r["series"] if l.get("sample") and l["sample"].get("procs")]
        last = [p["pid"] for p in procs[-1]] if procs else []
        r_up = _lr_down_run("down", _LR_REALWRAP)
        r_rb = _lr_down_run("reboot", _LR_REALWRAP)
        repos += [r_up[0], r_rb[0]]
        up, rb = r_up[3], r_rb[3]
        inf_rb = _td_infra(r_rb[1]) if (r_rb[1] / "infra.json").is_file() else {}
        expect((r["rec"].get("stuck") or {}).get("kind") == "host-spin" and "CLEANUP status=clean" in r["log"]
               and bool(last) and all(_gone(p) for p in last),
               f"liveness-remote-live: tagged case sampled and reaped through the wrapper ({_live_dbg(r)}, pids={last})")
        expect(up["rc"] == 8 and up["rec"].get("outcome") == "INCONCLUSIVE"
               and up["rec"].get("inconclusive_reason") == "target-down" and "stuck" not in up["rec"]
               and rb["rc"] == 8 and rb["rec"].get("outcome") == "INCONCLUSIVE" and inf_rb.get("kind") == "host-rebooted"
               and "stuck" not in rb["rec"]
               and not any(x.get("outcome") == "FAIL"
                           for rp, tk in ((r_up[0], r_up[1]), (r_rb[0], r_rb[1])) for x in _share_recs(tk, "TD1")),
               f"liveness-remote-live: unreachable and reboot are INFRA (up={_live_dbg(up)}, reboot={_live_dbg(rb)})")
    finally:
        for rp in repos:
            shutil.rmtree(rp, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


# =============================================================================
# `liveness-cap` (+ opt-in `liveness-cap-live`): ONE hang capture at every `--timeout` cap while liveness is on, also
# when output / I/O / GPU cycles moved (the V10 miss of a harness-test run), and the `moved=` field of the TIMEOUT line
# =============================================================================

def _lc_hits(repo: Path, task: Path, prompt: str) -> tuple[list, list]:
    """`inject-subagent-context.py:_live_capture_record_hits` (loaded by path) -> (keys, dirs) of the newest record."""
    import importlib.util
    path = _REPO_ROOT / ".claude" / "hooks" / "inject-subagent-context.py"
    spec = importlib.util.spec_from_file_location("inject_subagent_context_lc", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._live_capture_record_hits(str(repo), task.relative_to(repo).as_posix(), prompt)


def _lc_root(d: str) -> str | None:
    """The `...-capture` path component of a capture dir (`<root>` or `<root>/evidence-<n>`), else None."""
    parts = d.replace("\\", "/").split("/")
    for i, p in enumerate(parts):
        if p.endswith("-capture"):
            return "/".join(parts[:i + 1])
    return None


def test_liveness_cap() -> None:
    """A `--timeout` cap with liveness on takes ONE hang capture before the reap, progress or not (R1-R4, R8).
    Termination: every case is `sleep N` (N <= 60) under a `--timeout` of 4-6 s and killed by the harness at the cap;
    the stub and the fake wrapper never loop, spawn or re-invoke anything (the stub's `hang` sleep is bounded by
    STUB_HANG_SLEEP <= 60 and cut by the capture call's budget + 10 s); no wait loop."""
    repos: list[Path] = []

    def lc(row: str, cond: bool, r: dict | None = None, shown: str = "") -> None:
        expect(cond, f"liveness-cap: {row}" + (f" {shown}" if shown else "")
               + ("" if cond else f" ({_live_dbg(r) if r else ''} log={(r or {}).get('log', '')[-500:]!r})"))

    def cap_row(row: str, repo: Path, task: Path, cid: str, r: dict, moved: str) -> None:
        """The assertions the remote and the local row share (record, TIMEOUT line, CAPTURE dir, hook hits)."""
        rec, log = r["rec"], r["log"]
        caps = _CAP_LINE_RE.findall(log)
        d = caps[0][2] if caps else ""
        root = _lc_root(d)
        tline = re.search(r"^\[validation_status\] TIMEOUT after \d+s state=quiet-progressing moved=" + re.escape(moved)
                          + r"; no stuck evidence; process tree killed$", log, re.M)
        cap0 = (rec.get("capture") or [{}])[0]
        keys, dirs = _lc_hits(repo, task, f"{cid} ended INCONCLUSIVE at the cap")
        lc(row + " record",
           rec.get("outcome") == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "timeout-no-stuck-evidence:quiet-progressing"
           and "stuck" not in rec and len(caps) == 1 and caps[0][0] == "hang" and tline is not None
           and log.index("CAPTURE kind=hang") < log.index("TIMEOUT after")
           and len(rec.get("capture") or []) == 1 and cap0.get("kind") == "hang" and cap0.get("dir") == d,
           r, f"caps={caps} moved={moved}")
        lc(row + " hook-hits",
           bool(d) and (repo / d).is_dir() and root is not None and (repo / root).is_dir()
           and root.rsplit("/", 1)[-1].endswith("-capture") and "timeout" in keys and d in dirs,
           r, f"dir={d} keys={keys} dirs={dirs}")

    try:
        # --- v10-remote: remote case, io grows at every sample, DEVICE_LOST only in the server log named by the case
        # (a remote-side path the local watcher cannot read), cap below QUIET_S: one `hang --case-tag` before the reap
        bundle = _bundle_text(
            {"summary.json": json.dumps({"status": "ok", "targets": [{"threads": [{
                "tid": "4243", "class": "spinning", "top": ["ze_memory_provider_free", "worker_main"]}]}]}).encode("utf-8"),
             "s1-1.txt": b"frame ze_memory_provider_free\n"},
            "LIVE-CAPTURE kind=hang status=ok dir=/remote/out summary=/remote/out/summary.json reason=-")
        repo, task, ctl, env = _lr_fixture(
            {"LC1": "echo started; echo SERVER_LOG /remote-only/server.log; sleep 60"}, LAIATH_LIVENESS_QUIET_S="60")
        repos.append(repo)
        _lr_put(ctl, "sample.lines", _LR_SAMPLE.replace('"io_b": null', '"io_b": @IDLE@') + "\n")
        _lr_put(ctl, "bundle.txt", bundle)
        r = _live_exec(repo, task, "LC1", env, "--timeout", "6")
        calls = _lr_calls(ctl)
        subs = [_lr_sub(l) for l in calls]
        tag = next((m.group(1) for l in calls for m in [re.search(r'proc_snapshot\.py" sample --case-tag (\S+)', l)] if m), "?")
        hang_calls = [l for l, s in zip(calls, subs) if s == "hang"]
        lc("v10-remote calls",
           subs.count("hang") == 1 and f"hang --case-tag {tag}" in hang_calls[0] and "reap" in subs
           and subs.index("hang") < subs.index("reap"),
           r, f"subs={subs[-8:]} tag={tag}")
        cap_row("v10-remote", repo, task, "LC1", r, "io")

        # --- local-gpuc: local case, GPU cycles grow at every sample: `hang --tree` with the target alive, then the reap
        repo = _live_skill_repo()
        repos.append(repo)
        stub = repo / "live_stub.py"
        stub.write_text(_LIVE_STUB, encoding="utf-8")
        task = _live_task(repo, "liveness-cap-task", {"LC2": "echo started; sleep 30", "LC3": "echo started; sleep 60"})

        def stub_env(cid: str, **more: str) -> dict:
            return {**_LIVE_ENV, "LAIATH_LIVENESS_QUIET_S": "60", "LAIATH_CAPTURE_CMD": shlex.join([PY, stub.as_posix()]),
                    "STUB_LOG": str(repo / f"stub-{cid}.jsonl"), **more}

        r = _live_exec(repo, task, "LC2", stub_env("LC2", STUB_GPUC="moving", STUB_HANG_SEQ="spin"), "--timeout", "5")
        r["calls"] = _stub_calls(repo / "stub-LC2.jsonl")
        hs = [c for c in r["calls"] if c["sub"] == "hang"]
        rp = [c for c in r["calls"] if c["sub"] == "reap"]
        lc("local-gpuc calls",
           len(hs) == 1 and hs[0]["alive"] is True and "--tree" in hs[0]["argv"] and bool(rp) and hs[0]["t"] < rp[0]["t"],
           r, f"calls={[c['sub'] for c in r['calls']]}")
        cap_row("local-gpuc", repo, task, "LC2", r, "gpuc")

        # --- tick-error: an exception in the window read or the capture call still leaves a failed `hang` record
        vs = _vs_module()
        stub_ip = repo / "live_stub_ip.py"
        stub_ip.write_text(_LIVE_STUB, encoding="utf-8")
        env_ip = {**_LIVE_ENV, "LAIATH_CAPTURE_CMD": shlex.join([PY, stub_ip.as_posix()]),
                  "STUB_LOG": str(repo / "stub-inproc.jsonl")}

        class _Proc:
            pid = os.getpid()

            def poll(self) -> None:
                return None

        def boom(*_a: object, **_k: object) -> None:
            raise RuntimeError("liveness-cap: injected fault")

        for sub_row in ("evidence-raises", "window-raises", "tick-after-capture"):
            with _InRepo(repo, env_ip):
                runs = task / "runs"
                runs.mkdir(parents=True, exist_ok=True)
                cap = vs._Capture(repo, runs / f"{sub_row}-1-capture", int(time.time()), "")
                clog = runs / f"{sub_row}.log"
                clog.write_text("started\n", encoding="utf-8")
                live = vs._Liveness(cap, task, sub_row, f"tag-{sub_row}", clog, runs / f"{sub_row}-liveness.jsonl", "local")
                expect(live.active, f"liveness-cap: tick-error {sub_row} liveness active (judge module loaded)")
                if sub_row == "evidence-raises":
                    live._evidence = boom
                elif sub_row == "window-raises":
                    live._cpu_moving = boom
                else:  # the capture succeeded (one ok record), the tick after it raises: no second record
                    def ok_evidence(proc: object) -> dict:
                        cap._record("hang", {"status": "ok"}, dir=cap._rel(cap.cap_dir / "evidence-1"))
                        return {}
                    live._evidence = ok_evidence
                    live._tick = boom
                live.on_timeout(_Proc())
                with contextlib.redirect_stdout(io.StringIO()):
                    cap.emit(clog)
            lines = _CAP_LINE_RE.findall(clog.read_text(encoding="utf-8"))
            planned = cap._rel(runs / f"{sub_row}-1-capture")
            if sub_row == "tick-after-capture":
                ok = len(lines) == 1 and lines[0][:2] == ("hang", "ok") and len(cap.records) == 1
            else:
                ok = (len(lines) == 1 and lines[0][0] == "hang" and lines[0][1] == "failed" and lines[0][4] == "capture-error"
                      and lines[0][2] == planned and (_lc_root(lines[0][2]) or "").endswith("-capture"))
            lc(f"tick-error {sub_row}",
               ok and live.verdict is None and not live.stuck_event.is_set() and live.state != "stuck"
               and cap.timeout_done is True,  # no stuck verdict: the case ends INCONCLUSIVE (`cmd_run`: stuck_rec None)
               None, f"lines={lines} planned={planned} records={cap.records}")

        # --- early-return: a stuck verdict or a device-lost capture already recorded -> `on_timeout` takes no hang capture
        for sub_row in ("verdict", "devlost"):
            slog_er = repo / f"stub-early-{sub_row}.jsonl"
            slog_er.unlink(missing_ok=True)
            with _InRepo(repo, {**env_ip, "STUB_LOG": str(slog_er)}):
                runs = task / "runs"
                runs.mkdir(parents=True, exist_ok=True)
                cap = vs._Capture(repo, runs / f"early-{sub_row}-1-capture", int(time.time()), "")
                clog = runs / f"early-{sub_row}.log"
                clog.write_text("started\n", encoding="utf-8")
                live = vs._Liveness(cap, task, f"early-{sub_row}", f"tag-early-{sub_row}", clog,
                                    runs / f"early-{sub_row}-liveness.jsonl", "local")
                expect(live.active, f"liveness-cap: early-return {sub_row} liveness active (judge module loaded)")
                if sub_row == "devlost":
                    cap.devlost = cap._record("devlost", {"status": "ok"})
                else:
                    live.verdict = {"kind": "spin", "reason": "test", "captures": []}
                live.on_timeout(_Proc())
            hang_calls_er = [c for c in _stub_calls(slog_er) if c["sub"] == "hang"]
            if sub_row == "devlost":
                ok = ([r_["kind"] for r_ in cap.records] == ["devlost"] and cap.timeout_done is True
                      and live.verdict is None)
            else:
                ok = cap.records == [] and cap.timeout_started is False
            lc(f"early-return {sub_row}", ok and not hang_calls_er,
               None, f"records={cap.records} hang_calls={hang_calls_er}")

        # --- cap-bounded (RA-4): a capture call that outlasts the budget is cut at budget + 10 s; the cap path adds
        # one capture call, so the case ends within cap + 15 s + slack
        r = _live_exec(repo, task, "LC3",
                       stub_env("LC3", STUB_GPUC="flat", STUB_HANG_SEQ="spin", STUB_HANG_SLEEP="60", LAIATH_CAPTURE_BUDGET="5"),
                       "--timeout", "4")
        r["calls"] = _stub_calls(repo / "stub-LC3.jsonl")
        caps = _CAP_LINE_RE.findall(r["log"])
        lc("cap-bounded",
           r["rec"].get("outcome") == "INCONCLUSIVE" and len([c for c in r["calls"] if c["sub"] == "hang"]) == 1
           and len(caps) == 1 and caps[0][:2] == ("hang", "failed") and caps[0][4] == "capture-timeout"
           and r["secs"] < 4 + 15 + 15,
           r, f"secs={r['secs']:.1f} caps={caps}")
    finally:
        for rp_ in repos:
            shutil.rmtree(rp_, ignore_errors=True)


_LC_SPIN = '''import os, sys, time
with open(sys.argv[2], "w") as f:
    f.write(str(os.getpid()))
end = time.time() + float(sys.argv[1])
while time.time() < end:
    pass
'''
_LC_IOW = '''import sys, time
end = time.time() + float(sys.argv[1])
with open(sys.argv[2], "ab") as f:
    while time.time() < end:
        f.write(b"x" * 4096)
        f.flush()
        time.sleep(0.2)
'''


def test_liveness_cap_live() -> None:
    """Opt-in (Linux, real `proc_snapshot.py` through a local `cd / && exec bash -c` wrapper): the cap capture of a busy
    python spinner next to an io-writing sibling holds frames of the spinner pid (RT-03, RT-21). Termination: the
    spinner and the writer exit by themselves after the 120 s argument and are killed by the harness at the 20 s
    cap; one `python` per script, nothing re-invokes anything. Neither gdb nor eu-stack: NO-STACK-TOOL, exit 75."""
    _skip_unless(sys.platform.startswith("linux"), "liveness-cap-live: linux-only")
    _skip_unless(shutil.which("gdb") or shutil.which("eu-stack"), "liveness-cap-live: NO-STACK-TOOL (neither gdb nor eu-stack)")
    if not sys.platform.startswith("linux"):
        print("SKIP: liveness-cap-live linux-only")
        return
    if not (shutil.which("gdb") or shutil.which("eu-stack")):
        print("NO-STACK-TOOL", flush=True)
        sys.exit(75)
    py = Path(PY).as_posix()
    repo, task, ctl, env = _lr_fixture(
        {"CL1": f"{py} {{CTL}}/spin.py 120 {{CTL}}/spin.pid & {py} {{CTL}}/iow.py 120 {{CTL}}/iow.dat; wait"},
        _LR_REALWRAP, LAIATH_CAPTURE_BUDGET="90", LAIATH_CLEANUP_WAIT_S="10", LAIATH_LIVENESS_QUIET_S="60")
    try:
        (ctl / "spin.py").write_text(_LC_SPIN, encoding="utf-8")
        (ctl / "iow.py").write_text(_LC_IOW, encoding="utf-8")
        r = _live_exec(repo, task, "CL1", env, "--timeout", "20")
        caps = _CAP_LINE_RE.findall(r["log"])
        summ = _read_json_file(repo / caps[0][3]) if caps and caps[0][3] != "-" else {}
        try:
            spin_pid = int((ctl / "spin.pid").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            spin_pid = -1
        tgt = [t for t in summ.get("targets") or [] if t.get("pid") == spin_pid]
        # the sibling's io moved at the cap (V05 evidence `spin`: `moved=io` on the TIMEOUT line)
        tline = re.search(r"^\[validation_status\] TIMEOUT after \d+s state=\S+ moved=(\S+); ", r["log"], re.M)
        expect(r["rec"].get("outcome") == "INCONCLUSIVE" and len(caps) == 1 and caps[0][:2] == ("hang", "ok")
               and len(tgt) == 1 and tgt[0].get("attach") == "ok"
               and any(g.get("top") for g in tgt[0].get("groups") or [])
               and tline is not None and "io" in tline.group(1).split(","),
               f"liveness-cap-live: spin: cap capture holds frames of the spinner pid {spin_pid}, sibling io moved "
               f"(timeout={tline.group(0) if tline else None!r}, caps={caps}, "
               f"targets={[(t.get('pid'), t.get('attach')) for t in summ.get('targets') or []]}, {_live_dbg(r)})")
    finally:
        shutil.rmtree(repo, ignore_errors=True)


def test_machine_watch_live() -> None:
    """Opt-in (real /proc/stat or GetSystemTimes + PDH): the machine writer on the real box (R7; plan K10).
    Termination: every watcher carries `--until-pid <this process>` and is stopped in `finally`; the CPU burners are
    `time.time() < now + 40` loops (self-ending) and killed in `finally`; every wait has a hard deadline; the remote
    row's wrapper is `exec bash -c` of one `machine` probe per interval."""
    import glob
    import statistics
    linux = sys.platform.startswith("linux")
    repo = _live_skill_repo()
    work = Path(_mkdtemp(prefix="vstatus-machine-watch-live-"))
    mon = _hm_collect()
    stops: list = []
    burners: list[subprocess.Popen] = []
    seen: set = set()

    def points(out: Path, n: int, secs: float, name: str = "local") -> list[dict]:
        """The next `n` entries of `machines.<name>` with a not-yet-seen last_sample (hard deadline `secs`)."""
        pts: list[dict] = []
        end = time.monotonic() + secs
        while len(pts) < n and time.monotonic() < end:
            e = _mw_entry(mon, out, name)
            key = (str(out), name, e.get("last_sample"))
            if e.get("last_sample") and key not in seen:
                seen.add(key)
                pts.append(e)
            time.sleep(0.25)
        return pts

    try:
        out = work / "machine.json"
        w = _MwProc(repo, out, 1, os.getpid(), {"LAIATH_RUN_SAMPLER": "0"}, name="mwl")
        stops.append(w.stop)
        idle0 = points(out, 3, 40)
        spin = "import time\nend = time.time() + 40\nwhile time.time() < end:\n    pass\n"
        for _ in range(os.cpu_count() or 1):
            burners.append(subprocess.Popen([PY, "-c", spin], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL))
        points(out, 1, 20)  # discard: the first window straddles the burners' start
        busy = points(out, 8, 60)
        for b in burners:
            _mw_reap(b)
        points(out, 2, 20)  # discard: the windows straddling the stop
        idle = points(out, 8, 60)
        bp = [e["cpu_busy_pct"] for e in busy[-5:] if e.get("cpu_busy_pct") is not None]
        ip = [e["cpu_busy_pct"] for e in idle[-5:] if e.get("cpu_busy_pct") is not None]
        n_pts = len([k for k in seen if k[0] == str(out)])
        expect(len(bp) >= 3 and len(ip) >= 3 and statistics.median(bp) - statistics.median(ip) >= 20 and n_pts >= 20
               and len(idle0) == 3,
               f"machine-watch-live: busy then idle busy={bp} idle={ip} points={n_pts}")

        if linux:
            wrapper = _sh_script(work / "livewrap.sh", _LR_REALWRAP)
            status = _sh_script(work / "status.sh", '#!/bin/bash\necho "TARGET ok uptime_s=1000"\n')
            outr = work / "machine-remote.json"
            wr = _MwProc(repo, outr, 1, os.getpid(), {"LAIATH_RUN_SAMPLER": "0", "LAIATH_GPU_EXEC": wrapper,
                                                      "LAIATH_GPU_STATUS": status}, name="mwr")
            stops.append(wr.stop)
            first = _mw_wait(lambda: (lambda e: e if e.get("cpu_busy_pct") is not None else None)(_mw_entry(mon, outr, "gpu")), 60)
            rest = points(outr, 3, 40, "gpu")
            expect(bool(first) and len(rest) == 3 and first.get("target") == "ok",
                   f"machine-watch-live: machine-watch-remote gpu cpu_busy_pct={(first or {}).get('cpu_busy_pct')} "
                   f"target={(first or {}).get('target')} writes={len(rest)}")

            nodes = [p for p in glob.glob("/sys/class/drm/card*/device/tile*/gt*/gtidle/idle_residency_ms")
                     if os.access(p, os.R_OK)]
            pts = points(out, 3, 40)
            if nodes:
                good = len(pts) == 3 and all(
                    e.get("gpus") and all(isinstance(g.get("busy_pct"), (int, float)) and 0 <= g["busy_pct"] <= 100
                                          for g in e["gpus"]) for e in pts)
                expect(good, f"machine-watch-live: gtidle real nodes={len(nodes)} gpus={[e.get('gpus') for e in pts]}")
            else:
                good = len(pts) == 3 and all(e.get("gpu_reason") == "no-gtidle" and e.get("gpus") == [] for e in pts)
                expect(good, f"machine-watch-live: gtidle absent reasons={[e.get('gpu_reason') for e in pts]}")
        else:
            print("N/A-PLATFORM: machine-watch-live machine-watch-remote and gtidle linux-only")

        if sys.platform == "win32":
            pts = points(out, 3, 40)

            def win_ok(e: dict) -> bool:
                gs = e.get("gpus") or []
                if not gs:
                    return bool(e.get("gpu_reason"))
                return all(isinstance(g.get("busy_pct"), (int, float)) and 0 <= g["busy_pct"] <= 100 for g in gs)

            expect(len(pts) == 3 and all(win_ok(e) for e in pts),
                   f"machine-watch-live: windows gpus {[(e.get('gpus'), e.get('gpu_reason')) for e in pts]}")
        else:
            print("N/A-PLATFORM: machine-watch-live windows gpus windows-only")
    finally:
        for b in burners:
            _mw_reap(b)
        for stop in stops:
            stop()
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)


# =============================================================================
# `cap-default`: K1 default cap from est_min, reason with liveness state, SUSPECT wait line, JOB_HUNG_S basis
# =============================================================================

_CAP_CASE_TMPL = """\
  - id: {cid}
    title: t
    provenance: {{pool: new, pid: "harness/unit/{cid}", anchors: []}}
    new: true
    prompt_source: "new — test fixture"
    tier: smoke
{est}    run: {{cmd: "{cmd}"}}
    pass: "exit 0"
"""
# K1 CAP line; a distinct name from the CAPTURE-line `_CAP_LINE_RE` above (module globals: the later one would win)
_CAPLIMIT_LINE_RE = re.compile(r"^\[validation_status\] CAP case=(\S+) cap_s=(\S+) (basis|reason)=(.*)$", re.M)
_SUSPECT_LINE_RE = re.compile(r"^\[validation_status\] SUSPECT case=(\S+) state=suspect windows=(\d+) "
                              r"quiet_s=\S+ to_cap_s=(\S+) series=\S+$", re.M)


def test_cap_default() -> None:
    """K1 rows. Termination: every case cmd ends by its own `sleep N` / loop counter (<= 30 s) or is killed by the
    derived cap (<= 9 s); the stub never loops, sleeps or spawns; the one live `run` is awaited with a 60 s bound and
    every wait poll is bounded by its own `--max`."""
    knobs = ("LAIATH_CAP_FACTOR", "LAIATH_CAP_MARGIN_MIN")
    saved = {k: os.environ.pop(k) for k in knobs if k in os.environ}
    repo = _init_repo()
    lrepo = _live_skill_repo()
    try:
        def cap_task(r: Path, name: str, cases: dict[str, tuple[float | None, str]]) -> Path:
            task = r / ".laiath" / "tasks" / name
            _testset_with_cases(task, "".join(
                _CAP_CASE_TMPL.format(cid=c, cmd=cmd, est="" if est is None else f"    est_min: {est}\n")
                for c, (est, cmd) in cases.items()))
            return task

        def one(r: Path, task: Path, cid: str, *extra: str, env: dict | None = None) -> dict:
            rc, out, err = _run(r, "run", str(task), cid, *extra, env_extra=env)
            rec = (_share_recs(task, cid) or [{}])[-1]
            logs = sorted((task / "runs").glob(f"{cid}-*.log"))  # names carry a UTC timestamp: the last is the newest
            return {"rc": rc, "out": out, "err": err, "rec": rec,
                    "log": logs[-1].read_text(encoding="utf-8") if logs else "",
                    "cap": next(iter(_CAPLIMIT_LINE_RE.findall(out)), None)}

        def cr(row: str, cond: bool, r: dict | None = None) -> None:
            dbg = {k: r[k] for k in ("rc", "out", "err", "rec", "cap")} if r else ""
            expect(cond, f"cap-default: {row}" + ("" if cond else f" ({dbg})"))

        def prefixed(r: dict) -> bool:
            return (r["rec"].get("outcome") == "INCONCLUSIVE" and "stuck" not in r["rec"]
                    and str(r["rec"].get("inconclusive_reason")).startswith("timeout-no-stuck-evidence:"))

        # --- cap-from-est: est_min 0.02, F=3, M=0.001 -> 60 * max(0.06, 0.021) = 3.6 s -> cap_s 4
        task = cap_task(repo, "cap-task", {
            "C01": (0.02, "echo started; sleep 20"), "C02": (None, "echo hi"), "C03": (5, "echo hi"),
            "C04": (5, "echo hi"), "C05": (5, "echo hi")})
        env = {"LAIATH_CAP_FACTOR": "3", "LAIATH_CAP_MARGIN_MIN": "0.001"}
        r = one(repo, task, "C01", env=env)
        cr("cap-from-est", r["cap"] is not None and r["cap"][:3] == ("C01", "4", "basis")
           and r["cap"][3].startswith("est_min=0.02 max(3x, +0.001min)")
           and (r["rec"].get("cap") or {}).get("s") == 4 and (r["rec"].get("cap") or {}).get("basis") == r["cap"][3]
           and prefixed(r) and "TIMEOUT after 4s state=" in r["log"] and "None" not in r["log"].split("TIMEOUT", 1)[1], r)

        # --- caller-timeout-wins: the same case with --timeout 2
        r = one(repo, task, "C01", "--timeout", "2", env=env)
        cr("caller-timeout-wins", r["cap"] is not None and r["cap"][:4] == ("C01", "2", "basis", "caller --timeout")
           and r["rec"].get("cap") == {"s": 2, "basis": "caller --timeout"} and prefixed(r)
           and "TIMEOUT after 2s" in r["log"], r)

        # --- no-est-uncapped: no est_min, no --timeout
        r = one(repo, task, "C02")
        cr("no-est-uncapped", r["cap"] is not None and r["cap"][:4] == ("C02", "none", "reason", "no-est_min")
           and r["rec"].get("outcome") == "PASS" and (r["rec"].get("cap") or {}).get("s", "x") is None
           and "TIMEOUT" not in r["log"], r)

        # --- cap-default-knobs: unset -> F 3 / M 30; est 5 -> 2100, est 20 -> 3600; abc and -1 -> the defaults
        mod = _vs_module()
        r5 = one(repo, task, "C03")
        r_abc = one(repo, task, "C04", env={"LAIATH_CAP_FACTOR": "abc"})
        r_neg = one(repo, task, "C05", env={"LAIATH_CAP_FACTOR": "-1", "LAIATH_CAP_MARGIN_MIN": "0"})
        c20, b20 = mod._default_cap_s({"est_min": 20}, None)
        os.environ["LAIATH_CAP_FACTOR"] = "abc"
        try:
            c_abc, b_abc = mod._default_cap_s({"est_min": 5}, None)
        finally:
            os.environ.pop("LAIATH_CAP_FACTOR", None)
        def knob_ok(x: dict, *notes: str) -> bool:
            return (x["cap"] is not None and x["cap"][1] == "2100" and (x["rec"].get("cap") or {}).get("s") == 2100
                    and all(n in x["cap"][3] for n in notes))

        cr("cap-default-knobs", knob_ok(r5, "est_min=5 max(3x, +30min)") and (c20, c_abc) == (3600.0, 2100.0)
           and b20.startswith("est_min=20 max(3x, +30min)") and "default 3)" in b_abc
           and knob_ok(r_abc, "max(3x, +30min)", "default 3)")
           and knob_ok(r_neg, "max(3x, +30min)", "default 3)", "default 30)"), r_abc)

        # --- cap-progressing-inconclusive: the liveness state at the cap names the reason (exact, no stuck key)
        stub = lrepo / "live_stub.py"
        stub.write_text(_LIVE_STUB, encoding="utf-8")
        ltask = cap_task(lrepo, "cap-live-task", {
            "P01": (0.05, "i=0; while [ $i -lt 30 ]; do echo t$i; sleep 1; i=$((i+1)); done"),
            "P02": (0.05, "echo started; sleep 30"),
        })

        def lenv(cid: str, **more: str) -> dict:
            return {**_LIVE_ENV, "LAIATH_CAPTURE_CMD": shlex.join([PY, stub.as_posix()]),
                    "STUB_LOG": str(lrepo / f"stub-{cid}.jsonl"), "LAIATH_CAP_FACTOR": "3",
                    "LAIATH_CAP_MARGIN_MIN": "0.001", **more}

        p1 = one(lrepo, ltask, "P01", env=lenv("P01", STUB_GPUC="flat", STUB_HANG_SEQ="none"))
        p2 = one(lrepo, ltask, "P02", env=lenv("P02", STUB_GPUC="flat", STUB_HANG_SEQ="none"))

        def timeout_line(r: dict) -> str:
            return next((ln for ln in r["log"].splitlines() if "TIMEOUT after" in ln), "")

        cr("cap-progressing-inconclusive",
           p1["rec"].get("outcome") == "INCONCLUSIVE" and p1["rec"].get("inconclusive_reason") == "timeout-no-stuck-evidence:progressing"
           and p2["rec"].get("outcome") == "INCONCLUSIVE" and p2["rec"].get("inconclusive_reason") == "timeout-no-stuck-evidence:suspect"
           and "stuck" not in p1["rec"] and "stuck" not in p2["rec"]
           and all("TIMEOUT after 9s state=" in timeout_line(x) and "None" not in timeout_line(x) for x in (p1, p2))
           and "state=progressing" in timeout_line(p1) and "state=suspect" in timeout_line(p2), p1)

        # --- suspect-wait-line: a silent case under a real `_Liveness` reaches suspect_windows >= 2; `wait` prints it
        wtask = cap_task(lrepo, "cap-wait-task", {"S01": (1, "echo started; sleep 14")})
        wenv = os.environ.copy()
        wenv.setdefault("LAIATH_CAPTURE_BUDGET", "5")
        wenv.update(lenv("S01", STUB_GPUC="flat", STUB_HANG_SEQ="none"))
        wenv.pop("LAIATH_CAP_FACTOR")
        wenv.pop("LAIATH_CAP_MARGIN_MIN")
        for key in ("LAIATH_VALIDATION_BASE", "LAIATH_HEADLESS_GOAL", "LAIATH_GPU_EXEC", "LAIATH_GPU_MACHINE",
                    "LAIATH_GPU_PROBE", "LAIATH_GPU_EXPECT", "LAIATH_GPU_SYNC", "LAIATH_GPU_STATUS", "LAIATH_GPU_RECOVER"):
            wenv.pop(key, None)
        lpath = wtask / "liveness.json"
        p = subprocess.Popen([PY, str(SCRIPT), "run", str(wtask), "S01"], cwd=lrepo, env=wenv,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        w_rc, w_out, blk = -1, "", {}
        run_out = run_err = ""
        try:
            t_end = time.monotonic() + 30
            while time.monotonic() < t_end:  # bounded: 30 s
                blk = (_read_json_file(lpath).get("targets") or {}).get("local") or {}
                if blk.get("case") == "S01" and (blk.get("suspect_windows") or 0) >= 2:
                    break
                time.sleep(0.2)
            (wtask / "runs").mkdir(parents=True, exist_ok=True)
            (wtask / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")
            (wtask / ".validation-job.json").write_text(json.dumps({
                "pid": os.getpid(), "pid_start": _vs_module()._proc_start(os.getpid()), "argv": ["run", str(wtask), "S01"],
                "log": "runs/job-fake.log", "started_at": _stamp_ago(30), "heartbeat_at": _stamp_ago(1), "case": "S01",
                "child": None, "exit_code": None, "ended_at": None}), encoding="utf-8")
            w_rc, w_out, _w_err = _run(lrepo, "wait", str(wtask), "--max", "2")
            run_out, run_err = p.communicate(timeout=60)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)
        lines = _SUSPECT_LINE_RE.findall(w_out)
        wins = [int(x[1]) for x in lines]
        cr("suspect-wait-line",
           blk.get("case") == "S01" and (blk.get("suspect_windows") or 0) >= 2 and blk.get("state") == "suspect"
           and isinstance(blk.get("started"), int) and "cap_s" in blk and w_rc == 9
           and len(lines) >= 1 and len(wins) == len(set(wins)) and wins[0] >= 2 and all(x[0] == "S01" for x in lines)
           and lines[0][2] != "none"  # est_min 1 -> a derived cap: seconds to it are printed
           and w_out.count("SUSPECT case=") == len(lines), {"rc": w_rc, "out": w_out, "err": run_err, "rec": blk, "cap": run_out[-200:]})
        one_task = cap_task(lrepo, "cap-one-task", {"S02": (1, "echo ok")})
        (one_task / "runs").mkdir(parents=True, exist_ok=True)
        (one_task / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")
        (one_task / ".validation-job.json").write_text(json.dumps({
            "pid": os.getpid(), "pid_start": _vs_module()._proc_start(os.getpid()), "argv": ["run", str(one_task), "S02"],
            "log": "runs/job-fake.log", "started_at": _stamp_ago(30), "heartbeat_at": _stamp_ago(1), "case": "S02",
            "child": None, "exit_code": None, "ended_at": None}), encoding="utf-8")
        (one_task / "liveness.json").write_text(json.dumps({
            "schema": "laiath.liveness/v1", "cleanup_pending": [], "targets": {"local": {
                "case": "S02", "state": "suspect", "suspect_windows": 1, "cap_s": 100, "started": int(time.time()),
                "quiet_s": 3, "series": "runs/x.jsonl", "reason": "no-stacks"}}}), encoding="utf-8")
        o_rc, o_out, o_err = _run(lrepo, "wait", str(one_task), "--max", "2")
        cr("suspect-wait-line one-window-silent", o_rc == 9 and "SUSPECT" not in o_out,
           {"rc": o_rc, "out": o_out, "err": o_err, "rec": {}, "cap": None})

        # --- job-hung-basis: JOB_HUNG_S = six missed heartbeats; a silent live worker is reported, never failed
        jtask = cap_task(repo, "cap-job-task", {"J01": (1, "echo ok")})
        (jtask / "runs").mkdir(parents=True, exist_ok=True)
        (jtask / "runs" / "job-fake.log").write_text("fake job log\n", encoding="utf-8")

        def job_wait(hb_ago: int) -> tuple[int, str]:
            (jtask / ".validation-job.json").write_text(json.dumps({
                "pid": os.getpid(), "pid_start": _vs_module()._proc_start(os.getpid()), "argv": ["run", str(jtask), "J01"],
                "log": "runs/job-fake.log", "started_at": _stamp_ago(600), "heartbeat_at": _stamp_ago(hb_ago),
                "case": "J01", "child": None, "exit_code": None, "ended_at": None}), encoding="utf-8")
            rc, out, _err = _run(repo, "wait", str(jtask), "--max", "1")
            return rc, out

        rc_hung, out_hung = job_wait(200)
        rc_ok, out_ok = job_wait(150)
        cr("job-hung-basis", mod.JOB_HUNG_S == 6 * mod.JOB_HEARTBEAT_DEFAULT_S
           and rc_hung == 10 and "JOB-HUNG" in out_hung and "case=J01" in out_hung
           and rc_ok == 9 and "JOB-HUNG" not in out_ok and not _share_recs(jtask, "J01"),
           {"rc": rc_hung, "out": out_hung, "err": "", "rec": {}, "cap": None})
    finally:
        os.environ.update(saved)
        shutil.rmtree(repo, ignore_errors=True)
        shutil.rmtree(lrepo, ignore_errors=True)


def test_unstarted_wp() -> None:
    """plan.md §K12 (FIX2 U1): a tier0 case of an unimplemented WP neither gates, runs nor blocks promote."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "uwp-task"

    def case(cid: str, tier: str, wp: str, dep: str, cmd: str = "echo ok; exit 0") -> str:
        return _tier_case(cid, tier, cmd=cmd).replace(
            '    pass: "exit 0"\n', f'    pass: "exit 0"\n    wp: [{wp}]\n    deps: ["{dep}"]\n')

    _testset_with_cases(task, case("S0", "tier0", "WP1", "a.txt") + case("S1", "tier0", "WP2", "s1.txt", "exit 1")
                        + case("T", "tier1", "WP1", "a.txt"))
    for f in ("a.txt", "s1.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")

    def ledger(**states: str) -> None:
        items = {f"t{i}": {"id": f"t{i}", "owner": "implement", "status": st,
                           "brief": f".laiath/tasks/uwp-task/wp/{w}.md"} for i, (w, st) in enumerate(states.items(), 1)}
        (task / "subtasks.json").write_text(json.dumps({"schema": "x", "items": items}), encoding="utf-8")

    def n_runs(cid: str) -> int:
        return sum(1 for f in ("validation-runs.jsonl", "validation-pending.jsonl")
                   for r in (_jsonl(task / f) if (task / f).is_file() else []) if r["case"] == cid)

    def rows(out: str) -> list[str]:
        return [r[0] for r in _tier_table(out)]

    # (a) no subtasks.json: the rule is off, a red tier0 FAIL refuses tier1 (exit 4)
    rc, out, err = _run(repo, "run", str(task), "S0")
    expect(rc == 0 and any(l.startswith("S0 PASS") for l in out.splitlines()), f"unstarted-wp setup: S0 PASS (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "S1")
    expect(rc == 0 and any(l.startswith("S1 FAIL") for l in out.splitlines()), f"unstarted-wp setup: S1 FAIL (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "T")
    expect(rc == 4 and "tier0-red:" in err and "S1:" in err, f"unstarted-wp no-ledger: T refused (rc={rc}, err={err!r})")

    # (b) WP1 completed, WP2 unregistered: plan.md §6.3 C-RED (D14) T is still refused, S1 counts red as UNSTARTED-WP
    ledger(WP1="completed")
    rc, out, err = _run(repo, "run", str(task), "T")
    expect(rc == 4 and "tier0-red:" in err and "S1(UNSTARTED-WP WP2)" in err and n_runs("T") == 0,
           f"unstarted-wp unregistered: T refused, S1 named UNSTARTED-WP (rc={rc}, out={out!r}, err={err!r})")
    # (c) a single run of S1 is refused before any record
    before = n_runs("S1")
    rc, out, err = _run(repo, "run", str(task), "S1")
    expect(rc == 6 and "unstarted-wp: S1 WP2:unregistered" in err and n_runs("S1") == before,
           f"unstarted-wp single: S1 refused, no record (rc={rc}, err={err!r})")
    # (d) a tier sweep drops S1 with one UNSTARTED-WP line and no row
    rc, out, err = _run(repo, "run", str(task), "--tier", "tier0")
    expect(rc == 0 and "UNSTARTED-WP S1 WP2:unregistered" in out and "S1" not in rows(out) and n_runs("S1") == before,
           f"unstarted-wp tier0 sweep: S1 dropped (rc={rc}, out={out!r}, err={err!r})")
    # (e) --stale --target T on an uncommitted edit: S0 reruns, S1 not selected; T never ran (UNSTARTED target,
    # impact gives it no fix-verify run), so the sweep does not select it; its tier1 refusal is asserted in (b) and (g).
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "--stale", "--target", "T")
    expect(rc == 0 and "S1" not in rows(out) and ("S0", "tier0", "PASS") in _tier_table(out) and "T" not in rows(out)
           and n_runs("T") == 0,
           f"unstarted-wp --stale: S0 PASS, S1 not selected, T unstarted (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "impact", str(task), "--target", "T,S1")
    expect(rc == 0 and "UNSTARTED-WP S1 WP2:unregistered" in out
           and not any(l.startswith("run:") and l.endswith(" S1") for l in out.splitlines()),
           f"unstarted-wp impact: S1 reported apart (rc={rc}, out={out!r})")
    # (f) promote --target S0 succeeds with S1's FAIL on file (D16; T never ran, so it is not a promote target)
    rc, out, err = _run(repo, "promote", str(task), "--target", "S0")
    expect(rc == 0 and "PROMOTED" in out, f"unstarted-wp promote: (rc={rc}, out={out!r}, err={err!r})")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a v2")
    rc, out, err = _run(repo, "run", str(task), "--remaining")
    expect(rc == 7 and "UNSTARTED-WP S1" in out and "S1" not in rows(out) and n_runs("S1") == before
           and ("T", "tier1", "REFUSED(4)") in _tier_table(out),
           f"unstarted-wp --remaining: S1 not selected, T refused (rc={rc}, out={out!r}, err={err!r})")
    # (h) summary: gate_ready stays false while S1 is FAIL
    rc, out, err = _run(repo, "build", str(task))
    st = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    expect(st["summary"]["gate_ready"] is False, f"unstarted-wp summary: gate_ready false ({st['summary']})")
    # (g) WP2 pending behaves like unregistered; completed or cancelled-only counts S1 red again
    ledger(WP1="completed", WP2="pending")
    rc, out, err = _run(repo, "run", str(task), "S1")
    expect(rc == 6 and "unstarted-wp: S1 WP2:pending" in err, f"unstarted-wp pending: S1 refused (rc={rc}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "T")
    expect(rc == 4 and "tier0-red:" in err and "S1(UNSTARTED-WP WP2)" in err,
           f"unstarted-wp pending: T refused, S1 named UNSTARTED-WP (rc={rc}, out={out!r}, err={err!r})")
    for st2 in ("completed", "cancelled"):
        ledger(WP1="completed", WP2=st2)
        rc, out, err = _run(repo, "run", str(task), "T")
        expect(rc == 4 and "tier0-red:" in err and "S1:" in err, f"unstarted-wp {st2}: T refused (rc={rc}, err={err!r})")
    # (i) HG-016: a non-WP brief under wp/ (a kernel brief such as KR1.md, owned by kernel-design-impl) is a WP key
    # too: completed opens the case, pending keeps it UNSTARTED-WP (never "unregistered" for a registered brief)
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402
    kr_case = [{"id": "K", "wp": ["WP1", "KR1"]}]
    ledger(WP1="completed", KR1="completed")
    got = vs._wp_pending(task, kr_case)
    expect(got == {}, f"unstarted-wp KR brief completed: no open WP ({got})")
    ledger(WP1="completed", KR1="pending")
    got = vs._wp_pending(task, kr_case)
    expect(got == {"K": ["KR1:pending"]}, f"unstarted-wp KR brief pending: KR1:pending ({got})")
    shutil.rmtree(repo, ignore_errors=True)
    print("SUITE unstarted-wp OK")


# =============================================================================
# `prep-tier` / `prep-oneshot` suites (plan.md §6.1 C-TIER, §6.2 C-ONESHOT)
# =============================================================================

def _pcase(cid: str, tier: str, wp: str | None = None, dep: str = "a.txt", cmd: str = "echo ok; exit 0",
           after: str | None = None) -> str:
    y = _tier_case(cid, tier, cmd=cmd, deps=[dep])
    extra = (f"    wp: [{wp}]\n" if wp else "") + (f"    after: [{after}]\n" if after else "")
    return y.replace('    pass: "exit 0"\n', '    pass: "exit 0"\n' + extra)


def _prep_repo(name: str, cases_yaml: str) -> tuple[Path, Path]:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / name
    _testset_with_cases(task, cases_yaml)
    for f in ("a.txt", "b.txt", "c.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")
    return repo, task


def _prep_ledger(task: Path, **states: str) -> None:
    items = {f"t{i}": {"id": f"t{i}", "owner": "implement", "status": st,
                       "brief": f".laiath/tasks/{task.name}/wp/{w}.md"} for i, (w, st) in enumerate(states.items(), 1)}
    (task / "subtasks.json").write_text(json.dumps({"schema": "x", "items": items}), encoding="utf-8")


def _prep_recs(task: Path, cid: str) -> list[dict]:
    """Every record of `cid` in the runs, pending and promote-history files."""
    return [r for f in ("validation-runs.jsonl", "validation-pending.jsonl", "validation-pending-history.jsonl")
            for r in (_jsonl(task / f) if (task / f).is_file() else []) if r["case"] == cid]


def test_prep_tier() -> None:
    def ids(out: str) -> list[str]:
        return [r[0] for r in _tier_table(out)]

    def before(order: list[str], first: list[str], then: list[str]) -> bool:
        return all(f in order for f in first + then) and max(order.index(f) for f in first) < min(order.index(t) for t in then)

    all_cases = (_pcase("P1", "prep", wp="WP1") + _pcase("P2", "prep", wp="WP1") + _pcase("T0A", "tier0")
                 + _pcase("T0B", "tier0") + _pcase("T1", "tier1"))

    # order: --remaining and --tier all run the prep cases before every tier0 case, and the table names the tier
    for flags in (("--remaining",), ("--tier", "all")):
        repo, task = _prep_repo("prep-order", all_cases)
        rc, out, err = _run(repo, "run", str(task), *flags)
        order = ids(out)
        expect(rc == 0 and before(order, ["P1", "P2"], ["T0A", "T0B"]) and before(order, ["T0A", "T0B"], ["T1"])
               and [r[1] for r in _tier_table(out)][:2] == ["prep", "prep"],
               f"prep-tier order {' '.join(flags)}: prep < tier0 < tier1 (rc={rc}, order={order}, out={out!r}, err={err!r})")
        shutil.rmtree(repo, ignore_errors=True)
    print("prep-tier order ok")

    # select: --tier tier0 never selects a prep case, --tier prep selects exactly the prep cases
    repo, task = _prep_repo("prep-select", all_cases)
    rc, out, err = _run(repo, "run", str(task), "--tier", "tier0")
    expect(rc == 0 and sorted(ids(out)) == ["T0A", "T0B"] and not _prep_recs(task, "P1") and not _prep_recs(task, "P2"),
           f"prep-tier select: --tier tier0 runs no prep case (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
    expect(rc == 0 and sorted(ids(out)) == ["P1", "P2"] and all(r[2] == "PASS" for r in _tier_table(out))
           and not _prep_recs(task, "T1"), f"prep-tier select: --tier prep runs exactly the prep cases (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "tier1")
    expect(rc == 0 and ids(out) == ["T1"], f"prep-tier select: --tier tier1 runs no prep case (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("prep-tier select ok")

    # no-red: a failed tier0 case and an unimplemented WP2 do not gate the prep stage, a tier1 case stays refused
    repo, task = _prep_repo("prep-nored", _pcase("P1", "prep", wp="WP1") + _pcase("P2", "prep", wp="WP1")
                            + _pcase("T0A", "tier0", cmd="exit 1") + _pcase("T0B", "tier0", wp="WP2") + _pcase("T1", "tier1"))
    _prep_ledger(task, WP1="completed", WP2="pending")
    rc, out, err = _run(repo, "run", str(task), "T0A")
    expect(any(l.startswith("T0A FAIL") for l in out.splitlines()), f"prep-tier no-red setup: T0A FAIL (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "P1")
    expect(rc == 0 and any(l.startswith("P1 PASS") for l in out.splitlines()) and "tier0-red" not in out + err,
           f"prep-tier no-red: named prep run with tier0 FAIL (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
    expect(rc == 0 and ids(out) == ["P1", "P2"] and "tier0-red" not in out + err and "UNSTARTED-WP" not in out,
           f"prep-tier no-red: --tier prep with WP2 pending (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "T1")
    expect(rc == 4 and "tier0-red:" in err and "T0A:" in err, f"prep-tier no-red: tier1 refused (rc={rc}, err={err!r})")
    print("prep-tier no-red ok")

    # summary: the prep row counts the prep cases
    payload = _summary_payload(repo, task)
    expect(payload["prep"]["total"] == 2 and payload["rates"]["prep"]["total"] == 2 and payload["tier0"]["total"] == 2
           and payload["all"]["total"] == 5, f"prep-tier summary: prep row (got: {payload})")
    shutil.rmtree(repo, ignore_errors=True)
    print("prep-tier summary ok")


def test_prep_oneshot() -> None:
    def head(repo: Path) -> str:
        return _git(repo, "rev-parse", "HEAD").stdout.strip()

    def status(repo: Path, task: Path) -> dict:
        rc, out, err = _brun(repo, "build", str(task))
        expect(rc == 0, f"prep-oneshot: build exits 0 (rc={rc}, out={out!r}, err={err!r})")
        return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))

    cases = (_pcase("P", "prep", wp="WP1") + _pcase("T0", "tier0") + _pcase("T0A", "tier0", dep="b.txt", after="P")
             + _pcase("T1", "tier1"))
    repo, task = _prep_repo("prep-os", cases)
    c1 = head(repo)
    rc, out, err = _run(repo, "run", str(task), "P")
    expect(rc == 0 and any(l.startswith("P PASS") for l in out.splitlines()), f"prep-oneshot setup: P PASS (rc={rc}, out={out!r}, err={err!r})")
    n0 = len(_prep_recs(task, "P"))
    expect(n0 == 1, f"prep-oneshot setup: one P record (got {n0})")
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")  # the deps of P, T0 and T1
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a v2")

    # not-stale: P stays fresh at the later commit and names the commit of its PASS
    ent = _flat_entries(status(repo, task))["P"]
    expect(ent["tier"] == "prep" and ent["state"] == "fresh" and ent["last_outcome"] == "PASS" and ent["stale_reasons"] == []
           and ent["one_shot"]["commit"][:7] == c1[:7] and head(repo)[:7] != c1[:7],
           f"prep-oneshot not-stale: (entry={ent})")
    print("prep-oneshot not-stale ok")

    # after: a tier0 case after: [P] runs at the later commit (P's deps changed since its PASS)
    rc, out, err = _run(repo, "run", str(task), "T0A")
    expect(rc == 0 and any(l.startswith("T0A PASS") for l in out.splitlines()), f"prep-oneshot after: T0A runs (rc={rc}, out={out!r}, err={err!r})")
    print("prep-oneshot after ok")

    # sweeps: none re-runs P, each names it SKIP-FRESH
    for flags in (("--stale",), ("--remaining",), ("--tier", "prep"), ("--tier", "all")):
        rc, out, err = _run(repo, "run", str(task), *flags)
        expect(rc == 0 and "SKIP-FRESH P" in out and len(_prep_recs(task, "P")) == n0,
               f"prep-oneshot sweeps {' '.join(flags)}: (rc={rc}, out={out!r}, err={err!r}, n={len(_prep_recs(task, 'P'))})")
    print("prep-oneshot sweeps ok")

    # named: PREP-DONE, exit 0, no record, --force does not override
    for extra in ((), ("--force",)):
        rc, out, err = _run(repo, "run", str(task), "P", *extra)
        expect(rc == 0 and f"PREP-DONE P commit={c1[:7]}" in out and len(_prep_recs(task, "P")) == n0,
               f"prep-oneshot named {extra}: (rc={rc}, out={out!r}, err={err!r})")
    print("prep-oneshot named ok")

    # gate: every other case is fresh PASS at HEAD, P from the earlier commit: gate_clear
    _ru_exempt(repo, task)
    sm = status(repo, task)["summary"]
    expect(sm["gate_clear"] is True and sm["gate_ready"] is True, f"prep-oneshot gate: gate_clear (summary={sm})")
    print("prep-oneshot gate ok")

    # impact: an uncommitted edit of P's deps affects T0 but never P
    (repo / "a.txt").write_text("v3\n", encoding="utf-8")
    rc, out, err = _run(repo, "impact", str(task), "--target", "T0")
    line = next((l for l in out.splitlines() if l.startswith("IMPACT ")), "")
    imp = json.loads(line[len("IMPACT "):]) if line else {}
    expect(rc == 0 and "T0" in imp.get("to_run", []) and "P" not in imp.get("affected", ["P"])
           and "P" not in imp.get("to_run", ["P"]) and not any(l.startswith("run:") and l.endswith(" P") for l in out.splitlines()),
           f"prep-oneshot impact: (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("prep-oneshot impact ok")

    # pending: a PASS on a dirty tree survives the promote that drops its pending record into history
    repo, task = _prep_repo("prep-pend", _pcase("P", "prep", wp="WP1") + _pcase("T0", "tier0", dep="c.txt"))
    (repo / "a.txt").write_text("dirty1\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "P")
    expect(rc == 0 and any(l.startswith("P PASS") for l in out.splitlines())
           and any(r["case"] == "P" for r in _jsonl(task / "validation-pending.jsonl")),
           f"prep-oneshot pending setup: P PASS recorded as pending (rc={rc}, out={out!r}, err={err!r})")
    (repo / "c.txt").write_text("dirty\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "T0")
    expect(any(l.startswith("T0 PASS") for l in out.splitlines()), f"prep-oneshot pending setup: T0 PASS (rc={rc}, out={out!r}, err={err!r})")
    (repo / "a.txt").write_text("dirty2\n", encoding="utf-8")  # P's pending tree no longer matches
    rc, out, err = _run(repo, "promote", str(task), "--target", "T0")
    expect(rc == 0 and "PROMOTED" in out, f"prep-oneshot pending: promote (rc={rc}, out={out!r}, err={err!r})")
    hist = _jsonl(task / "validation-pending-history.jsonl")
    expect(any(r["case"] == "P" and r.get("dropped_reason") == "other-tree" for r in hist)
           and not any(r["case"] == "P" for r in _jsonl(task / "validation-runs.jsonl")),
           f"prep-oneshot pending: P dropped to history as other-tree (history={hist})")
    n_p = len(_prep_recs(task, "P"))
    rc, out, err = _run(repo, "run", str(task), "P")
    expect(rc == 0 and "PREP-DONE P" in out and len(_prep_recs(task, "P")) == n_p,
           f"prep-oneshot pending: PREP-DONE from history (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("prep-oneshot pending ok")

    # fail-reruns: a prep case with only a FAIL keeps the normal FAIL rules and runs again once its code changed
    repo, task = _prep_repo("prep-fail", _pcase("Q", "prep", wp="WP1", cmd="test -f flag.txt"))
    rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
    expect(rc == 7 and [r[1:] for r in _tier_table(out)] == [("prep", "FAIL")] and len(_prep_recs(task, "Q")) == 1,
           f"prep-oneshot fail-reruns: first sweep FAIL (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
    expect("FAIL-FINAL Q" in out and len(_prep_recs(task, "Q")) == 1,
           f"prep-oneshot fail-reruns: same code is FAIL-FINAL, not re-run (rc={rc}, out={out!r}, err={err!r})")
    (repo / "flag.txt").write_text("x\n", encoding="utf-8")
    (repo / "a.txt").write_text("fix\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "fix")
    rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
    expect(rc == 0 and [r[2] for r in _tier_table(out)] == ["PASS"] and len(_prep_recs(task, "Q")) == 2,
           f"prep-oneshot fail-reruns: Q runs again after the code change (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("prep-oneshot fail-reruns ok")

    # def-stale: an edited run.cmd needs a new PASS (a PASS on the old definition is not a one-shot)
    for how in ("named", "sweep"):
        repo, task = _prep_repo("prep-def", _pcase("P", "prep", wp="WP1"))
        rc, out, err = _run(repo, "run", str(task), "P")
        expect(any(l.startswith("P PASS") for l in out.splitlines()), f"prep-oneshot def-stale setup: P PASS (rc={rc}, out={out!r}, err={err!r})")
        _testset_with_cases(task, _pcase("P", "prep", wp="WP1", cmd="echo changed; exit 0"))
        rc, out, err = _run(repo, "impact", str(task), "--target", "P")
        line = next((l for l in out.splitlines() if l.startswith("IMPACT ")), "")
        imp = json.loads(line[len("IMPACT "):]) if line else {}
        expect(rc == 0 and "P" in imp.get("to_run", []), f"prep-oneshot def-stale {how}: P not fresh after the run.cmd edit (rc={rc}, out={out!r})")
        args = ("run", str(task), "P") if how == "named" else ("run", str(task), "--tier", "prep")
        rc, out, err = _run(repo, *args)
        passed = (any(l.startswith("P PASS") for l in out.splitlines()) if how == "named"
                  else [r[1:] for r in _tier_table(out)] == [("prep", "PASS")])
        expect(rc == 0 and "PREP-DONE" not in out and len(_prep_recs(task, "P")) == 2 and passed,
               f"prep-oneshot def-stale {how}: P runs again (rc={rc}, out={out!r}, err={err!r})")
        shutil.rmtree(repo, ignore_errors=True)
    print("prep-oneshot def-stale ok")


# =============================================================================
# `tier0-red-wp` / `wp-ledger` suites (plan.md §6.3 C-RED, C-LEDGER)
# =============================================================================

def test_tier0_red_wp() -> None:
    def table(out: str) -> list[tuple[str, str, str]]:
        return _tier_table(out)

    def sweep_rows(out: str) -> list[str]:
        return [r[0] for r in table(out)]

    cases = (_pcase("S0", "tier0", wp="WP1") + _pcase("S1", "tier0", wp="WP2") + _pcase("T1", "tier1", wp="WP1"))

    # unstarted-refused: a tier1 case is refused (exit 4) while an UNSTARTED-WP tier0 case is not fresh PASS,
    # named run and --tier tier1 sweep alike (D14, D40), the message names the unfinished WP
    for wp2 in ("unregistered", "pending"):
        repo, task = _prep_repo(f"t0rw-ref-{wp2}", cases)
        _prep_ledger(task, WP1="completed", **({"WP2": "pending"} if wp2 == "pending" else {}))
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 4 and "tier0-red:" in err and f"S1(UNSTARTED-WP WP2)" in err and not _prep_recs(task, "T1"),
               f"tier0-red-wp unstarted-refused named ({wp2}): (rc={rc}, out={out!r}, err={err!r})")
        rc, out, err = _run(repo, "run", str(task), "--tier", "tier1")
        expect(rc == 7 and table(out) == [("T1", "tier1", "REFUSED(4)")] and "S1(UNSTARTED-WP WP2)" in err
               and not _prep_recs(task, "T1"),
               f"tier0-red-wp unstarted-refused sweep ({wp2}): (rc={rc}, out={out!r}, err={err!r})")
        shutil.rmtree(repo, ignore_errors=True)
    print("tier0-red-wp unstarted-refused ok")

    # sweep-drop: --tier tier0 prints UNSTARTED-WP for the pending WP's tier0 case and does not run it (D15)
    repo, task = _prep_repo("t0rw-drop", cases)
    _prep_ledger(task, WP1="completed", WP2="pending")
    rc, out, err = _run(repo, "run", str(task), "--tier", "tier0")
    expect(rc == 0 and "UNSTARTED-WP S1 WP2:pending" in out and sweep_rows(out) == ["S0"] and not _prep_recs(task, "S1"),
           f"tier0-red-wp sweep-drop: (rc={rc}, out={out!r}, err={err!r})")
    print("tier0-red-wp sweep-drop ok")

    # promote: promote --target S0 succeeds while the UNSTARTED-WP S1 has no record (D16)
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "S0")
    expect(rc == 0 and any(l.startswith("S0 PASS") for l in out.splitlines()), f"tier0-red-wp promote setup: S0 PASS (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "promote", str(task), "--target", "S0")
    expect(rc == 0 and "PROMOTED" in out and not _prep_recs(task, "S1"),
           f"tier0-red-wp promote: (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("tier0-red-wp promote ok")

    # prep-phase: a prep case wp: [WP1] runs via --tier prep once WP1 is completed, with WP2 unregistered and with WP2 pending
    # (D6, D39, RT-25): no tier0-red, no UNSTARTED-WP drop of the prep case
    pcases = _pcase("P1", "prep", wp="WP1") + _pcase("S1", "tier0", wp="WP2") + _pcase("T1", "tier1", wp="WP1")
    for wp2 in ("unregistered", "pending"):
        repo, task = _prep_repo(f"t0rw-prep-{wp2}", pcases)
        _prep_ledger(task, WP1="completed", **({"WP2": "pending"} if wp2 == "pending" else {}))
        rc, out, err = _run(repo, "run", str(task), "--tier", "prep")
        expect(rc == 0 and table(out) == [("P1", "prep", "PASS")] and "tier0-red" not in out + err,
               f"tier0-red-wp prep-phase ({wp2}): --tier prep runs P1 (rc={rc}, out={out!r}, err={err!r})")
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 4 and "S1(UNSTARTED-WP WP2)" in err, f"tier0-red-wp prep-phase ({wp2}): T1 still refused (rc={rc}, err={err!r})")
        shutil.rmtree(repo, ignore_errors=True)
    print("tier0-red-wp prep-phase ok")


def test_wp_ledger() -> None:
    case_c = _pcase("C", "tier0", wp="WP1")
    other = Path(_mkdtemp(prefix="vstatus-ledger-"))

    def env_ledger(name: str, brief_task: str, **states: str) -> Path:
        items = {f"t{i}": {"id": f"t{i}", "owner": "implement", "status": st,
                           "brief": f".laiath/tasks/{brief_task}/wp/{w}.md"} for i, (w, st) in enumerate(states.items(), 1)}
        path = other / f"{name}.json"
        path.write_text(json.dumps({"schema": "x", "items": items}), encoding="utf-8")
        return path

    def refused(rc: int, err: str) -> bool:
        return rc == 6 and "unstarted-wp: C WP1:pending" in err

    # env: the env ledger alone (no <task>/subtasks.json) holds the pending WP1 item
    repo, task = _prep_repo("wpl-env", case_c)
    expect(not (task / "subtasks.json").exists(), "wp-ledger env setup: no task ledger")
    led = env_ledger("env", task.name, WP1="pending")
    rc, out, err = _run(repo, "run", str(task), "C", env_extra={"LAIATH_SUBTASKS_FILE": str(led)})
    expect(refused(rc, err) and not _prep_recs(task, "C"), f"wp-ledger env: C refused as UNSTARTED-WP (rc={rc}, out={out!r}, err={err!r})")
    print("wp-ledger env ok")

    # env-precedence: env pending + task file completed refuses; env completed + task file pending runs (the env ledger wins, RT-04)
    _prep_ledger(task, WP1="completed")
    rc, out, err = _run(repo, "run", str(task), "C", env_extra={"LAIATH_SUBTASKS_FILE": str(led)})
    expect(refused(rc, err) and not _prep_recs(task, "C"), f"wp-ledger env-precedence: env pending wins (rc={rc}, out={out!r}, err={err!r})")
    led_done = env_ledger("env-done", task.name, WP1="completed")
    _prep_ledger(task, WP1="pending")
    rc, out, err = _run(repo, "run", str(task), "C", env_extra={"LAIATH_SUBTASKS_FILE": str(led_done)})
    expect(rc == 0 and any(l.startswith("C PASS") for l in out.splitlines()),
           f"wp-ledger env-precedence: env completed wins (rc={rc}, out={out!r}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "C")  # control: without the env the task file (pending) applies
    expect(refused(rc, err), f"wp-ledger env-precedence: task file used when the env is unset (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("wp-ledger env-precedence ok")

    # env-missing: the env names a missing file while the task file holds a pending WP1: empty ledger, no fallback (RT-26)
    repo, task = _prep_repo("wpl-missing", case_c)
    _prep_ledger(task, WP1="pending")
    missing = other / "does-not-exist.json"
    rc, out, err = _run(repo, "run", str(task), "C", env_extra={"LAIATH_SUBTASKS_FILE": str(missing)})
    expect(rc == 0 and f"WP-LEDGER-MISSING {missing}" in err and any(l.startswith("C PASS") for l in out.splitlines()),
           f"wp-ledger env-missing: WP-LEDGER-MISSING, C not refused (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    print("wp-ledger env-missing ok")

    # other-task-ignored: a pending WP1 item whose brief is under another task's wp/ is not this task's WP
    repo, task = _prep_repo("wpl-other", case_c)
    led_other = env_ledger("other", "some-other-task", WP1="pending")
    rc, out, err = _run(repo, "run", str(task), "C", env_extra={"LAIATH_SUBTASKS_FILE": str(led_other)})
    expect(rc == 0 and any(l.startswith("C PASS") for l in out.splitlines()) and "unstarted-wp" not in err,
           f"wp-ledger other-task-ignored: (rc={rc}, out={out!r}, err={err!r})")
    shutil.rmtree(repo, ignore_errors=True)
    shutil.rmtree(other, ignore_errors=True)
    print("wp-ledger other-task-ignored ok")


# =============================================================================
# `remote-export` / `capture-reason` / `exec-raw` (task 11-01-harness-live-capture-hang, WP7: plan.md 16.3, D23 D26 D34)
# =============================================================================

def test_remote_export() -> None:
    """remote-export: the remote auto-install export is on by default; `=0` only for autoinstall's own falsy set.
    Termination: pure function calls, no process is spawned."""
    skill = str(_REPO_ROOT / "skills" / "debug" / "live_capture")
    if skill not in sys.path:
        sys.path.insert(0, skill)
    import autoinstall
    vs = _vs_module()
    on = 'export LAIATH_DBG_AUTOINSTALL="${LAIATH_DBG_AUTOINSTALL-1}"; '
    off = "export LAIATH_DBG_AUTOINSTALL=0; "
    values = (None, "", "1", "on", "YES", "True", "0", "off", "no", "false", "maybe", " 0 ")
    got: dict = {}
    with _ai_unset():
        for v in values:
            if v is None:
                os.environ.pop(_AI_ENV, None)
            else:
                os.environ[_AI_ENV] = v
            got[v] = vs._remote_autoinstall_export()
        os.environ.pop(_AI_ENV, None)
    want = {v: (on if autoinstall._enabled({} if v is None else {_AI_ENV: v}) else off) for v in values}
    falsy = sorted(str(v) for v in values if want[v] == off)
    expect(got == want and got[None] == on and got["1"] == on and falsy == [" 0 ", "0", "false", "maybe", "no", "off"],
           f"remote-export: default-on (unset or 1 -> the ${{..-1}} form; =0 only for autoinstall's falsy set {falsy}; "
           f"got={got})")


def test_capture_reason() -> None:
    """capture-reason: the exact reason token of a LIVE-CAPTURE line reaches the case-log CAPTURE line, local and remote.
    Termination: every case is `sleep 60` under `--timeout 3` and killed at the cap; the stubs print and exit; no loop."""
    token = "attach-failed/no-cap-sys-ptrace:copies-no-sudo"
    # --- local: the capture seam stub prints the token
    repo, task, env, slog = _cap_fixture({"R1": "echo started; sleep 60"}, STUB_HANG_SEQ="partial")
    stub_text = _CAP_STUB.replace('summary=%s reason=-"', 'summary=%s reason=' + token + '"')
    assert stub_text != _CAP_STUB
    (repo / "stub_capture.py").write_text(stub_text, encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "R1", "--timeout", "3", env_extra=env)
    log = _case_log(task, "R1")
    local_caps = [m for m in _CAP_LINE_RE.findall(log) if m[0] == "hang"]
    # --- remote: the shipped proc_snapshot stub (run for real by the fake wrapper) prints the token
    repo2, task2, rec, env2 = _remote_fixture({"R2": "echo started; sleep 60"}, CAP_RUN="1", LAIATH_CAPTURE_BUDGET="5")
    (repo2 / "skills" / "debug" / "live_capture" / "proc_snapshot.py").write_text(
        _REMOTE_STUB.replace("status=ok", "status=partial").replace('reason=-"', 'reason=' + token + '"'),
        encoding="utf-8")
    rc2, out2, err2 = _run(repo2, "run", str(task2), "R2", "--timeout", "3", env_extra=env2)
    log2 = _case_log(task2, "R2")
    remote_caps = [m for m in _CAP_LINE_RE.findall(log2) if m[0] == "hang"]
    expect(len(local_caps) == 1 and local_caps[0][4] == token and len(remote_caps) == 1 and remote_caps[0][4] == token
           and f"reason={token}\n" in log + "\n" and f"reason={token}\n" in log2 + "\n",
           f"capture-reason: log (the case-log CAPTURE line carries exactly {token!r} on the local and the remote "
           f"path; local={local_caps}, remote={remote_caps}, rc={rc},{rc2}, err={err!r}{err2!r})")
    shutil.rmtree(repo, ignore_errors=True)
    shutil.rmtree(repo2, ignore_errors=True)


def test_exec_raw() -> None:
    """exec-raw: `exec` gives a raw run the watch + cap capture of `run` and writes no record.
    Termination: the spin script exits by its own 20 s deadline (the harness kills it at the 3 s cap first); the stub
    capture and the exit-3 command never loop or spawn; one exec call per row; no wait loop."""
    repo, task, env, slog = _cap_fixture({"X1": "echo unused"}, LAIATH_RUN_SAMPLER="0")
    spin = repo / "spin.py"
    spin.write_text("import time\nend = time.time() + 20\nwhile time.time() < end:\n    pass\n", encoding="utf-8")
    sentinels = {n: f"sentinel {n}\n".encode() for n in (
        "validation-runs.jsonl", "validation-status.json", "validation-pending.jsonl", "validation-status.verify.json")}
    for n, b in sentinels.items():
        (task / n).write_bytes(b)
    t0 = time.monotonic()
    rc, out, err = _run(repo, "exec", str(task), "--tag", "t", "--cap-min", "0.05", "--",
                        Path(PY).as_posix(), spin.as_posix(), env_extra=env)
    elapsed = time.monotonic() - t0
    done = re.search(r"^EXEC-DONE rc=(-?\d+) log=(\S+)$", out, re.M)
    log_rel = Path(done.group(2)) if done else Path("none")
    log = log_rel.read_text(encoding="utf-8", errors="replace") if done and log_rel.is_file() else ""
    caps = [m for m in _CAP_LINE_RE.findall(out) if m[0] == "hang"]
    stem = re.fullmatch(r"exp-t-\d{8}T\d{6}Z", log_rel.stem or "")
    same = {n: (task / n).read_bytes() == b for n, b in sentinels.items()}
    expect(done is not None and log_rel.parent.name == "runs" and stem is not None
           and len(caps) == 1 and caps[0][2].replace("\\", "/").endswith(f"runs/{log_rel.stem}-capture")
           and re.search(r"^\[validation_status\] TIMEOUT after 3s state=\S+ moved=\S+; no stuck evidence", log, re.M)
           and "CAPTURE kind=hang" in log and "EXEC-DONE rc=" in out and all(same.values())
           and elapsed < 3 + 5 + 10 + 10,
           f"exec-raw: cap-capture (CAPTURE dir runs/{log_rel.stem}-capture, TIMEOUT line, EXEC-DONE; the four "
           f"status files unchanged {same}; rc={rc}, elapsed={elapsed:.1f}, caps={caps}, out={out[-400:]!r}, "
           f"err={err[-300:]!r}, log={log[-400:]!r})")
    rc3, out3, err3 = _run(repo, "exec", str(task), "--tag", "r3", "--cap-min", "1", "--", "bash", "-c", "exit 3",
                           env_extra=env)
    expect(rc3 == 3 and re.search(r"^EXEC-DONE rc=3 log=\S+exp-r3-\S+\.log$", out3, re.M) is not None,
           f"exec-raw: rc (a command exiting 3 -> EXEC-DONE rc=3 and exit 3; rc={rc3}, out={out3!r}, err={err3!r})")
    shutil.rmtree(repo, ignore_errors=True)


# =============================================================================
# `moment-extract` (task 11-01-harness-live-capture-hang, WP12: plan.md 17.4 / 17.14, D37 D42 D46; R28 R33 R37)
# =============================================================================

_MX_LINE_RE = re.compile(
    r"^\[validation_status\] CAPTURE kind=moment status=(\S+) dir=(\S+) reason=(\S+) signals=(\d+) moments=(\d+) "
    r"sites=(\S+)$", re.M)
_MX_TASK_REL = ".laiath/tasks/cap-task"  # `_cap_fixture`'s task dir, repo-relative


def _mx_block(pid: str = "4242", site: str = "cpu_expert.join", rows: int = 2, end: bool = True) -> str:
    """One engine block (plan.md 17.2): DEADLINE-MISS, MOMENT status=ok, `rows` MOMENT-ROW lines, MOMENT-END."""
    out = [f"[laiath] DEADLINE-MISS site={site} pid={pid} waited_ms=3000",
           f"[laiath] MOMENT site={site} pid={pid} status=ok rows={rows}"]
    out += [f"[laiath] MOMENT-ROW site={site} pid={pid} i={i} phase=wait" for i in range(rows)]
    if end:
        out.append(f"[laiath] MOMENT-END site={site} pid={pid}")
    return "\n".join(out) + "\n"


def _mx_cat(text: str, to: str | None = None) -> str:
    """Shell text that prints (or writes to the file `to`) `text` (ends with a newline) through a quoted heredoc."""
    return f"cat {'> ' + to + ' ' if to else ''}<<'EOF'\n{text}EOF\n"


def _mx_local(scripts: dict[str, str], drivers: dict[str, str] | None = None) -> tuple[Path, Path, dict]:
    """Local fixture: one case per script (`bash mx_<id>.sh`, cwd = the repo) and one per driver (`bash` of a file
    under the task's `scenarios/`), the stub capture seam, no liveness sampler."""
    drivers = drivers or {}
    cases = {cid: f"bash mx_{cid}.sh" for cid in scripts}
    cases.update({cid: f"bash {_MX_TASK_REL}/scenarios/mx_{cid}.sh" for cid in drivers})
    repo, task, env, _slog = _cap_fixture(cases, LAIATH_RUN_SAMPLER="0")
    for cid, body in scripts.items():
        _sh_script(repo / f"mx_{cid}.sh", body)
    (task / "scenarios").mkdir(parents=True, exist_ok=True)
    for cid, body in drivers.items():
        _sh_script(task / "scenarios" / f"mx_{cid}.sh", body)
    if drivers:  # a new driver case needs a replay + selftest case or an explicit skip with reason (lint refuses run)
        ts = task / "validation-testset.yaml"
        text = ts.read_text(encoding="utf-8")
        skip = ('    replay: skip\n    replay_reason: "fixture driver, no recorded server log to replay"\n'
                '    selftest: skip\n    selftest_reason: "fixture driver, no request path to selftest"\n')
        for cid in drivers:
            line = f'    run: {{cmd: "bash {_MX_TASK_REL}/scenarios/mx_{cid}.sh"}}\n'
            assert text.count(line) == 1, cid
            text = text.replace(line, line + skip)
        ts.write_text(text, encoding="utf-8", newline="\n")
    return repo, task, env


def _mx_go(repo: Path, task: Path, cid: str, env: dict, timeout: str = "30") -> dict:
    """`run <task> <cid>` once (bounded by `--timeout`) -> rc, out, err, the kind=moment match, the record, the log."""
    rc, out, err = _run(repo, "run", str(task), cid, "--timeout", timeout, env_extra=env)
    recs = _share_recs(task, cid)
    logs = list((task / "runs").glob(f"{cid}-*.log"))
    return {"rc": rc, "out": out, "err": err, "m": _MX_LINE_RE.search(out), "rec": recs[-1] if recs else {},
            "log": _read_text(logs[0]) if logs else "", "mdirs": list((task / "runs").glob(f"{cid}-*-capture/moment"))}


def test_moment_extract() -> None:
    """moment-extract: run / exec print one `CAPTURE kind=moment` line (reasons, counts, saved blocks) for the engine's
    DEADLINE-MISS / MOMENT blocks in the case log or a declared server log, every outcome, and `TIMEOUT-SIGNAL` for a
    structured timeout; a clean run prints and records nothing (DA-26).
    Termination: no fixture re-invokes itself or loops a spawn; every row is one `run` / `exec` call of a script that
    prints and exits (or is the one `sleep 60` killed at the 3 s cap); `_run` waits for each call; the remote fixture's
    wrapper is the `eval "$1"` of `_CAPWRAP` (no hang knob set)."""
    vs = _vs_module()
    blk = _mx_block()
    drv_a = ('echo "driver: caught TimeoutExpired after 5s"\n'
             'echo "killed rc=143"\n'
             "exit 1\n")
    drv_b = ('echo "[case] TIMEOUT driver deadline 5s waiting for /health"\n' + drv_a)
    quiet = ("the join deadline was missed once; a moment later it recovered\n"
             "[moe_cpu] stats experts=8 join_timeouts=0 fallback_calls=0 latched=0\n"
             "INFO engine ready\n")
    inter = ("[laiath] DEADLINE-MISS site=cpu_expert.join pid=111 waited_ms=3000\n"
             "[laiath] DEADLINE-MISS site=cpu_expert.join pid=222 waited_ms=3000\n"
             "[laiath] MOMENT site=cpu_expert.join pid=111 status=ok rows=1\n"
             "foreign stderr line inside the block\n"
             "[laiath] MOMENT site=cpu_expert.join pid=222 status=ok rows=1\n"
             "[laiath] MOMENT-ROW site=cpu_expert.join pid=111 i=0 phase=wait\n"
             "[laiath] MOMENT-ROW site=cpu_expert.join pid=222 i=0 phase=wait\n"
             "INFO another foreign line\n"
             "[laiath] MOMENT-END site=cpu_expert.join pid=222\n"
             "[laiath] MOMENT-END site=cpu_expert.join pid=111\n")
    scripts = {
        "OK": "echo started\n" + _mx_cat(blk) + "exit 0\n",
        "FAILED": "echo started\n" + _mx_cat(
            "[laiath] DEADLINE-MISS site=cpu_expert.join pid=4242 waited_ms=3000\n"
            "[laiath] MOMENT site=cpu_expert.join status=failed reason=no-phases\n") + "exit 1\n",
        "TRUNC": "echo started\n" + _mx_cat(_mx_block(rows=1, end=False)) + "exit 1\n",
        "NODUMP": ("echo started\n" + _mx_cat("[laiath] DEADLINE-MISS site=cpu_expert.join pid=4242 waited_ms=3000\n")
                   + _mx_cat("INFO nothing else\n", "mx_nodump.log") + "echo 'SERVER_LOG mx_nodump.log'\nexit 1\n"),
        "NONE1": _mx_cat(quiet) + "exit 0\n",
        "NONE2": _mx_cat(quiet) + _mx_cat(quiet, "mx_none2.log") + "echo 'SERVER_LOG mx_none2.log'\nexit 1\n",
        "NONE3": _mx_cat(quiet) + "echo 'SERVER_LOG mx_missing3.log'\nexit 0\n",
        "UNRD": _mx_cat(quiet) + "echo 'SERVER_LOG mx_missing4.log'\nexit 1\n",
        "EX124": "echo started\nexit 124\n",
        "EX143": "echo started\nexit 143\n",
        "CAPK": "echo started\nsleep 60\n",
        "DRV": 'echo "[case] TIMEOUT driver deadline 60s waiting for /health"\nexit 1\n',
        "LONGDRV": f'echo "[case] TIMEOUT {"w" * 200}"\nexit 1\n',
        "PROSE": ('echo "request timed out after 30s"\necho "[case] timeout handling ok"\n'
                  'echo "  [case] TIMEOUT indented is not a structured line"\n'
                  'echo "the TIMEOUT after 3s note belongs to the harness"\nexit 1\n'),
        "R79A": (_mx_cat(blk, "mx_r79a-stderr.log")
                 + 'echo "[moe_cpu] stats experts=8 join_timeouts=1 fallback_calls=3 latched=1"\nexit 1\n'),
        "R79D": (_mx_cat("INFO nothing here\n", "mx_d1.log") + _mx_cat(blk, "mx_d2.log")
                 + "echo 'SERVER_LOG mx_d1.log'\necho 'SERVER_LOG mx_d2.log'\nexit 1\n"),
        "INTER": _mx_cat(inter) + "exit 1\n",
    }
    repo, task, env = _mx_local(scripts, {"DLA": drv_a, "DLB": drv_b})

    # --- row ok: a complete status=ok block in the case log, on a PASS run; exec prints it too and writes no record
    r = _mx_go(repo, task, "OK", env)
    g = r["m"].groups() if r["m"] else ()
    saved = _read_text(repo / g[1] / "moment-1.txt") if g else ""
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4], g[5]) == ("ok", "engine", "1", "1", "cpu_expert.join")
           and g[1].endswith("/moment") and "-capture/" in g[1] and saved == blk and r["rec"].get("outcome") == "PASS"
           and r["rec"].get("moment") == {"status": "ok", "reason": "engine", "signals": 1, "moments": 1, "dir": g[1]}
           and r["m"].group(0) in r["log"],
           f"moment-extract: ok (kind=moment status=ok reason=engine signals=1 moments=1 on a PASS run, moment-1.txt is "
           f"the block, record moment.status ok; rc={r['rc']}, out={r['out'][-400:]!r}, err={r['err'][-300:]!r}, "
           f"rec={r['rec'].get('moment')}, saved={saved!r})")
    rc_e, out_e, err_e = _run(repo, "exec", str(task), "--tag", "mx", "--cap-min", "1", "--", "bash", "mx_OK.sh",
                              env_extra=env)
    me = _MX_LINE_RE.search(out_e)
    expect(rc_e == 0 and me is not None and me.group(1) == "ok" and "/exp-mx-" in me.group(2)
           and "EXEC-DONE rc=0" in out_e and out_e.index("kind=moment") < out_e.index("EXEC-DONE")
           and len(_share_recs(task, "OK")) == 1,
           f"moment-extract: ok-exec (exec prints the kind=moment line before EXEC-DONE and writes no record; rc={rc_e}, "
           f"out={out_e[-400:]!r}, err={err_e[-300:]!r})")

    # --- row failed: MOMENT status=failed reason=<token> -> engine-failed:<site>:<token>
    r = _mx_go(repo, task, "FAILED", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4], g[5])
           == ("failed", "engine-failed:cpu_expert.join:no-phases", "1", "0", "cpu_expert.join")
           and (r["rec"].get("moment") or {}).get("reason") == "engine-failed:cpu_expert.join:no-phases"
           and not r["mdirs"],
           f"moment-extract: failed (status=failed reason=engine-failed:cpu_expert.join:no-phases moments=0, no block "
           f"saved; out={r['out'][-400:]!r}, err={r['err'][-300:]!r}, rec={r['rec'].get('moment')})")

    # --- rows truncated + no-dump: no MOMENT-END -> truncated:<site>; DEADLINE-MISS alone -> no-dump-after-signal:<site>
    r = _mx_go(repo, task, "TRUNC", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and g[2] == "truncated:cpu_expert.join" and g[3:5] == ("1", "0") and g[0] == "failed"
           and not r["mdirs"],
           f"moment-extract: truncated (a block with no MOMENT-END -> reason=truncated:cpu_expert.join, nothing saved; "
           f"out={r['out'][-400:]!r}, err={r['err'][-300:]!r})")
    r = _mx_go(repo, task, "NODUMP", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and g[2] == "no-dump-after-signal:cpu_expert.join" and g[3:5] == ("1", "0") and g[0] == "failed"
           and not r["mdirs"],
           f"moment-extract: no-dump (a DEADLINE-MISS with no MOMENT line -> status=failed "
           f"reason=no-dump-after-signal:cpu_expert.join; out={r['out'][-400:]!r}, err={r['err'][-300:]!r})")

    # --- row none: no signal -> no line, no record field, no dir (PASS or FAIL, declared log readable or not on PASS)
    got = {cid: _mx_go(repo, task, cid, env) for cid in ("NONE1", "NONE2", "NONE3")}
    expect(all(x["m"] is None and "kind=moment" not in x["out"] + x["log"] and "moment" not in x["rec"]
               and not x["mdirs"] and x["rec"].get("outcome") in ("PASS", "FAIL") for x in got.values())
           and got["NONE1"]["rec"].get("outcome") == "PASS" and got["NONE2"]["rec"].get("outcome") == "FAIL",
           f"moment-extract: none (no DEADLINE-MISS: no kind=moment line, no record moment field, no moment dir; a "
           f"join_timeouts=0 counter and prose never arm it; "
           f"{ {k: (v['m'], v['rec'].get('outcome'), v['mdirs']) for k, v in got.items()} })")
    r = _mx_go(repo, task, "UNRD", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and g[0] == "unknown" and g[2].startswith("server-log-unreadable:")
           and g[2].endswith("mx_missing4.log") and g[3:6] == ("0", "0", "-") and not r["mdirs"]
           and (r["rec"].get("moment") or {}).get("status") == "unknown",
           f"moment-extract: none-unreadable (an unreadable declared log on a FAIL run says so, no dir; on the PASS run "
           f"above it stayed silent; out={r['out'][-400:]!r}, err={r['err'][-300:]!r})")

    # --- row timeout-exit: the case exits 124 / 143 by itself -> TIMEOUT-SIGNAL source=exit; a cap kill prints none
    r124 = _mx_go(repo, task, "EX124", env)
    r143 = _mx_go(repo, task, "EX143", env)
    ts = ("[validation_status] TIMEOUT-SIGNAL source=exit rc=%d")
    expect(ts % 124 in r124["out"].splitlines() and (r124["rec"].get("timeout_signal") or {}) == {"source": "exit", "rc": 124}
           and ts % 143 in r143["out"].splitlines()
           and (r143["rec"].get("timeout_signal") or {}) == {"source": "exit", "rc": 143}
           and ts % 124 in r124["log"],
           f"moment-extract: timeout-exit (exit 124 / 143 before any cap print TIMEOUT-SIGNAL source=exit and the record "
           f"field timeout_signal; out124={r124['out'][-300:]!r}, out143={r143['out'][-300:]!r}, "
           f"rec={r124['rec'].get('timeout_signal')}, {r143['rec'].get('timeout_signal')})")
    rc_x, out_x, err_x = _run(repo, "exec", str(task), "--tag", "mx2", "--cap-min", "1", "--", "bash", "mx_EX124.sh",
                              env_extra=env)
    expect(rc_x == 124 and ts % 124 in out_x.splitlines() and "EXEC-DONE rc=124" in out_x
           and len(_share_recs(task, "EX124")) == 1,
           f"moment-extract: timeout-exit-exec (exec of a command exiting 124 prints TIMEOUT-SIGNAL and EXEC-DONE, no "
           f"record; rc={rc_x}, out={out_x[-300:]!r}, err={err_x[-300:]!r})")
    rk = _mx_go(repo, task, "CAPK", env, timeout="3")
    pure = {(x, y, z): vs._timeout_signals("", y, z) for x, y, z in (("a", -15, False), ("b", -9, False), ("c", 124, True),
                                                                      ("d", 1, False), ("e", 0, False), ("f", -1, True))}
    expect("INCONCLUSIVE exit=-1" in rk["out"] and "TIMEOUT-SIGNAL" not in rk["out"] + rk["log"]
           and "timeout_signal" not in rk["rec"] and "TIMEOUT after" in rk["log"]
           and pure[("a", -15, False)] == [{"source": "exit", "rc": -15}]
           and pure[("b", -9, False)] == [{"source": "exit", "rc": -9}]
           and all(not pure[k] for k in (("c", 124, True), ("d", 1, False), ("e", 0, False), ("f", -1, True))),
           f"moment-extract: timeout-exit-cap (a harness cap kill prints no TIMEOUT-SIGNAL; -15 / -9 exits do; rc 124 "
           f"after the harness's own kill, rc 1 and rc 0 never; out={rk['out'][-300:]!r}, pure={pure})")

    # --- rows timeout-driver + timeout-prose: only a line starting `[case] TIMEOUT` is a driver signal
    r = _mx_go(repo, task, "DRV", env)
    rl = _mx_go(repo, task, "LONGDRV", env)
    rp = _mx_go(repo, task, "PROSE", env)
    want = "[case] TIMEOUT driver deadline 60s waiting for /health"
    long_sig = (rl["rec"].get("timeout_signal") or {}).get("line", "")
    expect(f"[validation_status] TIMEOUT-SIGNAL source=driver line={want}" in r["out"].splitlines()
           and r["rec"].get("timeout_signal") == {"source": "driver", "line": want}
           and long_sig.startswith("[case] TIMEOUT w") and len(long_sig) == 120
           and "TIMEOUT-SIGNAL source=driver line=" + long_sig in rl["out"]
           and vs._timeout_signals("[case] TIMEOUTX not a word boundary\n", 1, False) == [],
           f"moment-extract: timeout-driver (a `[case] TIMEOUT ...` line prints TIMEOUT-SIGNAL source=driver line=<first "
           f"120 chars> and the record field; out={r['out'][-300:]!r}, rec={r['rec'].get('timeout_signal')}, "
           f"long={len(long_sig)})")
    expect("TIMEOUT-SIGNAL" not in rp["out"] + rp["log"] and "timeout_signal" not in rp["rec"]
           and rp["rec"].get("outcome") == "FAIL",
           f"moment-extract: timeout-prose (`request timed out`, `[case] timeout ...`, an indented `[case] TIMEOUT` and the "
           f"harness's own `TIMEOUT after` words print no TIMEOUT-SIGNAL; out={rp['out'][-300:]!r}, "
           f"rec={rp['rec'].get('timeout_signal')})")

    # --- row replay79-a: only the relayed stats line reaches the case log, the block is in an undeclared stderr file
    r = _mx_go(repo, task, "R79A", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4]) == ("unknown", "no-server-log-declared", "1", "0")
           and "join_timeouts" in g[5] and not r["mdirs"] and r["rec"].get("outcome") == "FAIL"
           and "TIMEOUT after" not in r["log"],
           f"moment-extract: replay79-a (a relayed `join_timeouts=1 ... latched=1` stats line, no SERVER_LOG declared -> "
           f"status=unknown reason=no-server-log-declared signals=1 moments=0; out={r['out'][-400:]!r}, "
           f"err={r['err'][-300:]!r})")

    # --- row replay79-d: two declared logs, the block only in the second
    r = _mx_go(repo, task, "R79D", env)
    g = r["m"].groups() if r["m"] else ()
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4], g[5]) == ("ok", "engine", "1", "1", "cpu_expert.join")
           and _read_text(repo / g[1] / "moment-1.txt") == blk,
           f"moment-extract: replay79-d (two SERVER_LOG paths, the block only in the second -> status=ok moments=1 and "
           f"moment-1.txt; out={r['out'][-400:]!r}, err={r['err'][-300:]!r})")

    # --- row interleaved: foreign lines inside a block, two pids of one site in one text -> two blocks, never merged
    r = _mx_go(repo, task, "INTER", env)
    g = r["m"].groups() if r["m"] else ()
    f1 = _read_text(repo / g[1] / "moment-1.txt") if g else ""
    f2 = _read_text(repo / g[1] / "moment-2.txt") if g else ""
    text2 = "\n".join(["[laiath] DEADLINE-MISS site=a.x pid=1 k=1", "[laiath] DEADLINE-MISS site=b.y pid=1 k=1",
                       "[laiath] MOMENT site=b.y pid=1 status=failed reason=no-phases",
                       "[laiath] MOMENT site=a.x pid=1 status=ok rows=1", "[laiath] MOMENT-ROW site=a.x pid=1 i=0",
                       "[laiath] MOMENT-END site=a.x pid=1"])
    ents = vs._moment_dedupe(vs._moment_scan(text2))
    summ = vs._moment_summary(ents, 1, [])
    # a stats counter next to a complete dump is no missing dump (status ok); alone it still reports no dump
    stl = "cpu_pool join_timeouts=1 join_us_max=20000 latched=1"
    ok1 = vs._moment_dedupe(vs._moment_scan("\n".join(text2.splitlines()[0:1] + text2.splitlines()[3:] + [stl])))
    s_ok = vs._moment_summary(ok1, 1, [])
    s_alone = vs._moment_summary(vs._moment_dedupe(vs._moment_scan(stl)), 0, [])
    expect((s_ok["status"], s_ok["reason"], s_ok["moments"]) == ("ok", "engine", 1)
           and (s_alone["status"], s_alone["moments"]) == ("unknown", 0),
           f"moment-extract: stats counter beside a complete dump is ok, alone it is not; s_ok={s_ok}, s_alone={s_alone}")
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4], g[5]) == ("ok", "engine", "2", "2", "cpu_expert.join")
           and "pid=111" in f1 and "pid=222" not in f1 and "pid=222" in f2 and "pid=111" not in f2
           and "foreign" not in f1 + f2 and f1.count("MOMENT-END") == 1 and f2.count("MOMENT-END") == 1
           and {e["site"]: (e["status"], len(e["lines"])) for e in ents} == {"a.x": ("ok", 4), "b.y": ("failed", 2)}
           and (summ["status"], summ["reason"], summ["signals"], summ["moments"], summ["sites"])
           == ("partial", "engine-failed:b.y:no-phases", 2, 1, "a.x,b.y"),
           f"moment-extract: interleaved (foreign lines inside a block and two pids each print a cpu_expert.join block -> "
           f"status=ok moments=2, one file per pid; two sites interleaved stay apart; out={r['out'][-400:]!r}, "
           f"f1={f1!r}, f2={f2!r}, ents={[(e['site'], e['status']) for e in ents]}, summ={summ})")

    # --- row echo-boundary (R80): fixture text a log echoes inside quotes / backticks / an escaped string is no signal;
    # a relayed engine line (prefix + space) and a stats counter after a space still are. Pure `_moment_scan` calls; the
    # message below carries counts only, so this row's own PASS line holds no signal text.
    bs = chr(92)
    echo_lines = [
        "saved='[laiath] DEADLINE-MISS site=cpu_expert.join pid=4242 waited_ms=25'",
        "the prose mentions `join_timeouts=1` inside backticks, not as a counter",
        'out="..' + bs + 'n[laiath] DEADLINE-MISS site=cpu_expert.join pid=111 waited_ms=25"',
    ]
    kept_lines = [
        "[srv0] [laiath] DEADLINE-MISS site=cpu_expert.join pid=7 waited_ms=25",
        "[laiath] DEADLINE-MISS site=x.y pid=8",
        "[moe_cpu] stats windows=3 join_timeouts=1 latched=1",
        "[moe_cpu] stats windows=3 latched=0 pf_drain_timeouts=2",
    ]
    echo_n = [len(vs._moment_scan(ln)) for ln in echo_lines]
    echo_all = len(vs._moment_scan("\n".join(echo_lines) + "\n"))
    kept_n = [len(vs._moment_scan(ln)) for ln in kept_lines]
    kept_sites = [[e["site"] for e in vs._moment_scan(ln)] for ln in kept_lines]
    expect(echo_n == [0, 0, 0] and echo_all == 0 and kept_n == [1, 1, 1, 1]
           and kept_sites == [["cpu_expert.join"], ["x.y"], ["stats:join_timeouts"], ["stats:pf_drain_timeouts"]],
           f"moment-extract: echo-boundary (quoted / backticked / backslash-n echoes give no entry, relayed `[srv0] ` "
           f"prefix, a line-start prefix and a stats counter after a space give one each; echo_n={echo_n}, "
           f"echo_all={echo_all}, kept_n={kept_n}, kept_sites={kept_sites})")

    # --- rows remote + replay79-b/c: the block is only in a declared log fetched through the exec wrapper
    repo2, task2, rec, env2 = _remote_fixture({c: f"bash {{REC}}/mx_{c}.sh" for c in ("RM", "R79B", "R79C")},
                                              LAIATH_RUN_SAMPLER="0")
    big = rec / "srv-big.log"
    big.write_text(blk + "".join(f"[x] filler line {i:06d} padding padding padding padding\n" for i in range(2600)),
                   encoding="utf-8", newline="\n")
    (rec / "srv-rm.log").write_text("INFO start\n" + blk + "INFO tail\n", encoding="utf-8", newline="\n")
    (rec / "srv-c.log").write_text("INFO start\n" + blk + "INFO tail\n", encoding="utf-8", newline="\n")
    for cid, logf, rc_script in (("RM", "srv-rm.log", 1), ("R79B", "srv-big.log", 1), ("R79C", "srv-c.log", 0)):
        _sh_script(rec / f"mx_{cid}.sh", f"echo started\necho 'SERVER_LOG {(rec / logf).as_posix()}'\nexit {rc_script}\n")
    rr = _mx_go(repo2, task2, "RM", env2)
    g = rr["m"].groups() if rr["m"] else ()
    expect(len(g) == 6 and (g[0], g[2], g[3], g[4], g[5]) == ("ok", "engine", "1", "1", "cpu_expert.join")
           and "DEADLINE-MISS" not in rr["log"].split("[validation_status] CAPTURE kind=moment")[0]
           and _read_text(repo2 / g[1] / "moment-1.txt") == blk,
           f"moment-extract: remote (the block is only in the declared server log fetched through the exec wrapper -> "
           f"status=ok moments=1 and moment-1.txt; rc={rr['rc']}, out={rr['out'][-400:]!r}, err={rr['err'][-300:]!r})")
    rb = _mx_go(repo2, task2, "R79B", env2)
    g = rb["m"].groups() if rb["m"] else ()
    expect(big.stat().st_size > 65536 and len(g) == 6 and (g[0], g[2], g[3], g[4]) == ("ok", "engine", "1", "1")
           and _read_text(repo2 / g[1] / "moment-1.txt") == blk,
           f"moment-extract: replay79-b (the block at the start of a {big.stat().st_size} byte remote declared log, past "
           f"the 64 KiB tail -> status=ok moments=1 and moment-1.txt; out={rb['out'][-400:]!r}, err={rb['err'][-300:]!r})")
    rcx = _mx_go(repo2, task2, "R79C", env2)
    g = rcx["m"].groups() if rcx["m"] else ()
    expect(len(g) == 6 and g[0] == "ok" and rcx["rec"].get("outcome") == "PASS"
           and (rcx["rec"].get("moment") or {}).get("status") == "ok",
           f"moment-extract: replay79-c (a remote case exiting 0 whose declared log holds the block still prints "
           f"kind=moment status=ok and records moment.status ok; rc={rcx['rc']}, outcome={rcx['rec'].get('outcome')}, "
           f"out={rcx['out'][-400:]!r}, err={rcx['err'][-300:]!r})")

    # --- row driver-lint: a driver that catches a timeout and prints only `killed rc=143` gets no TIMEOUT-SIGNAL and
    # the `driver-timeout-line` lint warning; the same driver with a `[case] TIMEOUT` line gets the signal and no warning
    import importlib
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        lint = importlib.import_module("validation_lint")
    finally:
        sys.path.pop(0)

    def lint_hits(cid: str) -> list:
        case = {"id": cid, "title": "t", "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
                "new": True, "prompt_source": "n/a - synthetic in-memory testset", "tier": "smoke", "est_min": 1,
                "run": {"cmd": f"bash {_MX_TASK_REL}/scenarios/mx_{cid}.sh"}, "pass": "exit 0"}
        _errs, warns = lint.lint_testset({"cases": [case]}, task_dir=task)
        return [w for w in warns if w[0] == "driver-timeout-line"]

    ha, hb = lint_hits("DLA"), lint_hits("DLB")
    ra = _mx_go(repo, task, "DLA", env)
    rb2 = _mx_go(repo, task, "DLB", env)
    expect("driver-timeout-line" in lint.RULES and len(ha) == 1 and "mx_DLA.sh" in ha[0][2] and not hb
           and "TIMEOUT-SIGNAL" not in ra["out"] + ra["log"] and "timeout_signal" not in ra["rec"]
           and "killed rc=143" in ra["log"]
           and "TIMEOUT-SIGNAL source=driver line=[case] TIMEOUT driver deadline 5s waiting for /health" in rb2["out"]
           and (rb2["rec"].get("timeout_signal") or {}).get("source") == "driver",
           f"moment-extract: driver-lint (a driver catching TimeoutExpired that prints only `killed rc=143` gets no "
           f"TIMEOUT-SIGNAL and lint warning driver-timeout-line; with a `[case] TIMEOUT` line it gets the signal and no "
           f"warning; warn_a={ha}, warn_b={hb}, out_a={ra['out'][-300:]!r}, out_b={rb2['out'][-300:]!r})")
    shutil.rmtree(repo, ignore_errors=True)
    shutil.rmtree(repo2, ignore_errors=True)


# =============================================================================
# `self-skip` suite (C-SKIP, plan.md 19.2: a test that skips itself for a missing capability is never PASS)
# =============================================================================

_SS_GATE_AT = ".laiath/scripts/validation_status.py:197"  # a file:line that exists under the real repo root


def _ss_say(text: object) -> None:
    """Fixture text reaches the log only behind a `  | ` prefix (RT-R7-06): the V21 filter keys on `^FAIL` / `^PASS`."""
    for ln in str(text).splitlines() or [""]:
        print(f"  | {ln}", file=sys.stderr)


def _ss_row(name: str, cond: bool, detail: object = "") -> None:
    if not cond:
        _ss_say(f"{name}: {detail}")
    expect(bool(cond), f"self-skip: {name}")


def _ss_case(cid: str, cmd: str, extra: str = "") -> str:
    return _CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=extra)


def _ss_run(repo: Path, task: Path, cid: str) -> tuple[dict, str, str]:
    """Run one case; -> (its newest record, its newest log text, stdout)."""
    rc, out, err = _run(repo, "run", str(task), cid)
    recs = _share_recs(task, cid)
    logs = sorted((task / "runs").glob(f"{cid}-*.log"))
    return (recs[-1] if recs else {"_rc": rc, "_err": err},
            logs[-1].read_text(encoding="utf-8", errors="replace") if logs else "", out)


def test_self_skip() -> None:
    vs = _vs_module()
    sr = vs._self_skip_reason

    # --- sskip-convention: a `SKIP:` line (also behind [..] tags) turns a PASS into INCONCLUSIVE env-skipped ---------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-conv"
    _testset_with_cases(task, _ss_case("A1", "echo 'SKIP: no cap here'; exit 0")
                        + _ss_case("A2", "echo '[tag] [x] SKIP: no cap'; exit 0"))
    rec1, log1, out1 = _ss_run(repo, task, "A1")
    rec2, _log2, _out2 = _ss_run(repo, task, "A2")
    _run(repo, "build", str(task))
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    ent = _flat_entries(status).get("A1", {})
    _ss_row("sskip-convention",
            rec1.get("outcome") == "INCONCLUSIVE" and rec1.get("inconclusive_reason") == "env-skipped"
            and str(rec1.get("skip_reason", "")).startswith("SKIP: no cap here")
            and "SKIP-REASON SKIP: no cap here" in log1 and "A1 INCONCLUSIVE" in out1
            and rec2.get("inconclusive_reason") == "env-skipped"
            and ent.get("inconclusive_reason") == "env-skipped" and str(ent.get("skip_reason", "")).startswith("SKIP:")
            and sr("x\nSKIP: " + "y" * 200 + "\n") is not None and len(sr("SKIP: " + "y" * 200)) == 120,
            (rec1, rec2, ent, log1[-200:]))

    # --- sskip-declared: the case's gate.skip regex is signal (a); without it the same text stays PASS ---------------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-decl"
    gate = f'    gate: {{at: "{_SS_GATE_AT}", needs: "a capability", fact: none, skip: "CAP_ABSENT reason="}}'
    _testset_with_cases(task, _ss_case("D1", "echo 'CAP_ABSENT reason=no-isa'; exit 0", gate)
                        + _ss_case("D2", "echo 'CAP_ABSENT reason=no-isa'; exit 0")
                        + _ss_case("D3", "echo fine; exit 0", gate))
    d1, dlog, _o = _ss_run(repo, task, "D1")
    d2, _l, _o = _ss_run(repo, task, "D2")
    d3, _l, _o = _ss_run(repo, task, "D3")
    _ss_row("sskip-declared",
            d1.get("outcome") == "INCONCLUSIVE" and d1.get("inconclusive_reason") == "env-skipped"
            and "SKIP-REASON CAP_ABSENT reason=no-isa" in dlog
            and d2.get("outcome") == "PASS" and d3.get("outcome") == "PASS"
            and sr("CAP_ABSENT reason=x", "CAP_ABSENT reason=") == "CAP_ABSENT reason=x"
            and sr("CAP_ABSENT reason=x") is None and sr("a\nb", "(") is None,
            (d1, d2, d3))

    # --- sskip-native: runner skip outcomes (pytest incl. skipif, unittest, ctest, per_test_run self_skip=) ---------
    native = {
        "pytest-v": "t/test_a.py::test_gated SKIPPED (needs a capability) [ 50%]",
        "pytest-rs": "SKIPPED [1] t/test_a.py:12: needs a capability",
        "pytest-summary": "=========== 1 passed, 2 skipped in 0.12s ===========",
        "unittest": "OK (skipped=1)",
        "ctest": "1/2 Test #1: a ........***Skipped    0.01 sec",
        "per-test": "PER-TEST-SUMMARY total=2 pass=1 fail=0 skip=1 self_skip=1 verdict=PASS failing=-",
    }
    bad = {k: v for k, v in native.items() if not sr(v)}
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-native"
    _testset_with_cases(task, _ss_case("N1", "echo '" + native["pytest-summary"] + "'; exit 0")
                        + _ss_case("N2", "echo '" + native["per-test"] + "'; exit 0"))
    n1, _l, _o = _ss_run(repo, task, "N1")
    n2, _l, _o = _ss_run(repo, task, "N2")
    fake = HERE / "fixtures" / "per_test_run" / "fake_child.py"
    ptr = SCRIPT.parent / "per_test_run.py"

    def ptr_out(kind: str, child_args: list[str], tests: str) -> str:  # one bounded child (timeout=60) per call
        env = {**os.environ, "FAKE_KIND": kind, "FAKE_TESTS": tests}
        env.pop("FAKE_RECORD", None)
        return subprocess.run([PY, str(ptr), "run", "--kind", kind, "--", PY, str(fake), *child_args], env=env,
                              capture_output=True, text=True, encoding="utf-8", timeout=60).stdout
    real_py = ptr_out("pytest", ["pytest", "tests/"], "a:pass,b:skip")
    real_cargo = ptr_out("cargo", ["test", "-p", "x"], "a:pass,b:skip")
    _ss_row("sskip-native",
            not bad and n1.get("inconclusive_reason") == "env-skipped" and n2.get("inconclusive_reason") == "env-skipped"
            and "skip=1 self_skip=1" in real_py and sr(real_py) is not None
            and "skip=1 self_skip=0" in real_cargo and sr(real_cargo) is None,
            (bad, n1, n2, real_py[-200:], real_cargo[-200:]))

    # --- sskip-gpu-kept: the GPU skip texts stay signal (c); on a non-gpu case the reason is env-skipped -------------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-gpu"
    _testset_with_cases(task, _ss_case("G1", "echo 'skipping GPU-touching test (no device)'; exit 0"))
    g1, _l, _o = _ss_run(repo, task, "G1")
    _ss_row("sskip-gpu-kept",
            all(re.search(vs._GPU_SKIP_RE, t) and sr(t)
                for t in ("skipping GPU-touching test", "scores too large for GPU memory", "SKIP GPU absent"))
            and g1.get("outcome") == "INCONCLUSIVE" and g1.get("inconclusive_reason") == "env-skipped",
            g1)

    # --- sskip-none: lines that look alike but are not a self-skip stay PASS --------------------------------------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-none"
    lines = {
        "Z1": "DROPKV_SKIP req=1 reason=no-ring",
        "Z2": "SKIP-FRESH V01 passes=1",
        "Z3": "[x] SKIPPED-NOT",
        "Z4": "N/A-PLATFORM: x windows-only",
        "Z5": "PER-TEST-SUMMARY total=2 pass=1 fail=0 skip=1 self_skip=0 verdict=PASS failing=-",
    }
    _testset_with_cases(task, "".join(_ss_case(cid, f"echo '{txt}'; exit 0") for cid, txt in lines.items()))
    got = {cid: _ss_run(repo, task, cid)[0].get("outcome") for cid in lines}
    static = ("test t ... ignored\ntest result: ok. 1 passed; 0 failed; 1 ignored\n"
              "2/2 Test #2: b ........***Not Run    0.01 sec\n3/3 Test #3: c ........***Disabled\n"
              "t/test_a.py::test_x XFAIL [100%]\n=== 1 passed, 1 xfailed in 0.1s ===\n")
    _ss_row("sskip-none", all(v == "PASS" for v in got.values()) and sr(static) is None
            and all(sr(t) is None for t in lines.values()), (got, sr(static)))

    # --- sskip-echo: skip text echoed inside a longer line (a repr / dict dump) is no signal; line heads still are --
    sigs = [*native.values(), "SKIP: GPU test skipped", "skipping GPU-touching test", "scores too large for GPU memory"]
    echoed = {t: sr(f"PASS: x (got: {{'skip_reason': '{t}', 'n': 1}})\nok\n") for t in sigs}
    heads = ("test a::b ... SKIP: GPU init failed", "[host_blob_store] skipping GPU-touching test (no device)",
             "--- SKIP big: scores too large for GPU memory ---", "  1/10 Test  #1: a ....***Skipped   0.01 sec",
             "  t/test_a.py::test_gated SKIPPED (needs a capability)")
    _ss_row("sskip-echo", all(v is None for v in echoed.values()) and all(sr("x\n" + h + "\n") for h in heads),
            (echoed, {h: sr("x\n" + h + "\n") for h in heads}))

    # --- skipcheck-cli: SELF-SKIP exit 3 / NO-SKIP exit 0 / exit 2 unreadable; --skip is signal (a) ----------------
    d = Path(_mkdtemp(prefix="ss-skipcheck-"))
    (d / "skip.log").write_text("starting\nSKIP: no capability\nok\n", encoding="utf-8")
    (d / "clean.log").write_text("starting\nall ran\n", encoding="utf-8")
    (d / "decl.log").write_text("CAP_ABSENT reason=none\n", encoding="utf-8")
    rc_a, out_a, _e = _run(repo, "skipcheck", str(d / "skip.log"))
    rc_b, out_b, _e = _run(repo, "skipcheck", str(d / "clean.log"))
    rc_c, out_c, _e = _run(repo, "skipcheck", str(d / "missing.log"))
    rc_d, out_d, _e = _run(repo, "skipcheck", str(d / "decl.log"), "--skip", "CAP_ABSENT")
    rc_e, out_e, _e = _run(repo, "skipcheck", str(d / "decl.log"))
    shutil.rmtree(d, ignore_errors=True)
    _ss_row("skipcheck-cli",
            (rc_a, out_a.strip()) == (3, "SELF-SKIP reason=SKIP: no capability") and (rc_b, out_b.strip()) == (0, "NO-SKIP")
            and rc_c == 2 and rc_d == 3 and out_d.startswith("SELF-SKIP reason=CAP_ABSENT") and rc_e == 0,
            (rc_a, out_a, rc_b, out_b, rc_c, rc_d, out_d, rc_e))

    # --- ra-env-skip: an ra row whose output matches expect but holds a skip is inconclusive env-skipped ------------
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "ss-ra"
    ra_gate = {"at": _SS_GATE_AT, "needs": "a capability", "fact": "none", "skip": "CAPMISS"}
    _ra_plan(task, [_ra_row("RA-1", "echo 'SKIP: no cap'; echo OK-LINE"),
                    _ra_row("RA-2", "echo OK-LINE"),
                    _ra_row("RA-3", "echo CAPMISS; echo OK-LINE", gate=ra_gate),
                    _ra_row("RA-4", "echo OK-LINE  # SKIP: only in the command text")])
    rc, out, err = _run(repo, "ra", str(task))
    recs = _ra_recs(task) if (task / "ra-results.json").is_file() else {}
    got = {k: v.get("outcome") for k, v in recs.items()}
    _ss_row("ra-env-skip",
            got == {"RA-1": "inconclusive", "RA-2": "ok", "RA-3": "inconclusive", "RA-4": "ok"}
            and str(recs["RA-1"].get("detail", "")).startswith("env-skipped: SKIP: no cap")
            and str(recs["RA-3"].get("detail", "")).startswith("env-skipped: CAPMISS"),
            (rc, got, out, err[-300:]))

    # --- ra-gate-record: an RA row `gate:` gets the shared form check (RT-R7-15) -----------------------------------
    errs_bad: list[str] = []
    errs_ok: list[str] = []
    errs_obs: list[str] = []
    vs._ra_check_form("RA-1", _ra_row("RA-1", "echo OK-LINE", gate={"at": "no/such/file.py:1", "needs": "x", "fact": "none"}), errs_bad)
    vs._ra_check_form("RA-1", _ra_row("RA-1", "echo OK-LINE", gate={"at": _SS_GATE_AT, "needs": "x", "fact": "none"}), errs_ok)
    vs._ra_check_form("RA-1", _ra_row("RA-1", "cargo test -p x", gate=dict(ra_gate)), errs_obs)
    _ss_row("ra-gate-record",
            len(errs_bad) == 1 and errs_bad[0].startswith("RA-1: gate-record:") and not errs_ok
            and any("skip-unobservable" in e for e in errs_obs),
            (errs_bad, errs_ok, errs_obs))

    # --- envskip-route: promote names the env-skipped former PASS; run --remaining leaves it out --------------------
    repo, task = _pc_setup(cmd="if grep -q v2 m.txt; then echo 'SKIP: no cap'; fi; exit 0")
    first, _l, _o = _ss_run(repo, task, "A")  # committed PASS on the clean tree
    _pc_dirty_run(repo, task, "v2\n")  # pending run: the same case now self-skips
    second = _share_recs(task, "A")[-1]
    rc_p, out_p, err_p = _run(repo, "promote", str(task), "--target", "A")
    ok_promote = (first.get("outcome") == "PASS" and second.get("inconclusive_reason") == "env-skipped" and rc_p == 3
                  and "ENV-SKIPPED A reason=SKIP: no cap" in out_p and "regressions: A" not in out_p)
    repo2 = _init_repo()
    task2 = repo2 / ".laiath" / "tasks" / "ss-route2"
    ev = '    deps: ["m.txt"]'
    _testset_with_cases(task2, _ss_case("B", "echo 'SKIP: no cap'; exit 0", ev) + _ss_case("C", "echo ok; exit 0", ev))
    (repo2 / "m.txt").write_text("v1\n", encoding="utf-8")
    _git(repo2, "add", "-A")
    _git(repo2, "commit", "-q", "-m", "remaining fixture")
    _ss_run(repo2, task2, "B")
    n_before = len(_share_recs(task2, "B"))
    rc_r, out_r, err_r = _run(repo2, "run", str(task2), "--remaining")
    _ss_row("envskip-route",
            ok_promote and "ENV-SKIPPED B reason=SKIP: no cap" in out_r and len(_share_recs(task2, "B")) == n_before
            and len(_share_recs(task2, "C")) == 1,
            (rc_p, out_p, err_p[-200:], rc_r, out_r, err_r[-200:]))
    for r in (repo, repo2):
        shutil.rmtree(r, ignore_errors=True)


# =============================================================================
# `task-base` suite (V04): the validation base is the recorded pre-change commit (task_base.resolve_base)
# =============================================================================

TASK_PY = (HERE / ".." / "task.py").resolve()


def _tb_git(repo: Path, *args: str) -> str:
    """git in `repo`; a failing call aborts the suite (fixture steps must not fail silently)."""
    p = _git(repo, *args)
    if p.returncode != 0:
        print(f"FAIL: task-base fixture git {' '.join(args)}: {p.stderr}", file=sys.stderr)
        sys.exit(1)
    return p.stdout.strip()


def _tb_repo() -> Path:
    repo = _init_repo()
    _tb_git(repo, "branch", "-M", "main")
    return repo


def _tb_commit(repo: Path, files: dict[str, str], msg: str) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    _tb_git(repo, "add", "-A", "--", *files)
    _tb_git(repo, "commit", "-q", "-m", msg)
    return _tb_git(repo, "rev-parse", "HEAD")


def _tb_task_py(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("LAIATH_VALIDATION_BASE", None)
    return subprocess.run([PY, str(TASK_PY), *args], cwd=repo, capture_output=True, text=True,
                          env=env, encoding="utf-8")


def _tb_create(repo: Path, slug: str) -> Path:
    """`task.py create` in the temp repo (records base_commit at the current HEAD)."""
    p = _tb_task_py(repo, "create", slug, "--slug", slug, "--assignee", "test")
    if p.returncode != 0 or not p.stdout.strip():
        print(f"FAIL: task-base fixture task.py create rc={p.returncode} {p.stderr}", file=sys.stderr)
        sys.exit(1)
    return repo / p.stdout.strip().splitlines()[-1]


def _tb_twin(task: Path) -> Path:
    """The integrity twin of a task dir: same task.json plus a MAINT testset (`required` wants none, `integrity` one)."""
    twin = task.parent / (task.name + "-i")
    _write_testset(twin)
    shutil.copyfile(task / "task.json", twin / "task.json")
    return twin


def _tb_task(repo: Path, name: str, tj: dict) -> Path:
    task = repo / ".laiath" / "tasks" / name
    task.mkdir(parents=True)
    (task / "task.json").write_text(json.dumps(tj), encoding="utf-8")
    return task


def test_task_base() -> None:
    def row(name: str, cond: bool, detail: str = "") -> None:
        if not cond:
            print(f"FAIL: task-base {name} {detail}", file=sys.stderr)
            sys.exit(1)
        print(f"task-base {name} ok")

    def rec(sha: str, branch: str | None, how: str = "create") -> dict:
        return {"sha": sha, "how": how, "branch": branch}

    def req(repo: Path, task: Path, *a: str, env_extra: dict | None = None) -> tuple[int, str, str]:
        return _run(repo, "required", str(task), *a, env_extra=env_extra)

    def integ(repo: Path, task: Path) -> tuple[int, str, str]:
        return _run(repo, "integrity", str(_tb_twin(task)))

    # --- stale-main: local main 3 commits behind origin/main; the task starts at origin/main's tip ------------------
    repo = _tb_repo()
    o0 = _tb_git(repo, "rev-parse", "HEAD")
    _tb_git(repo, "checkout", "-q", "-b", "up")
    _tb_commit(repo, {"README.md": "u1\n"}, "u1")
    _tb_commit(repo, {".claude/hooks/other.py": "x\n"}, "u2 other PR protected path")
    u3 = _tb_commit(repo, {"laiath/dep.rs": "fn dep() {}\n"}, "u3 other PR required dep")
    _tb_git(repo, "update-ref", "refs/remotes/origin/main", u3)
    _tb_git(repo, "checkout", "-q", "-b", "work")
    t_rec = _tb_task(repo, "tb-rec", {"base_branch": "main", "branch": None, "base_commit": rec(u3, "work")})
    t_leg = _tb_task(repo, "tb-leg", {"base_branch": "main"})
    rc_r, out_r, err_r = req(repo, t_rec)
    rc_i, out_i, err_i = integ(repo, t_rec)
    rc_lr, out_lr, err_lr = req(repo, t_leg)
    rc_li, out_li, err_li = integ(repo, t_leg)
    row("stale-main",
        _tb_git(repo, "rev-parse", "main") == o0
        and rc_r == 0 and out_r.startswith("EXEMPT") and rc_i == 0 and "protected-path" not in out_i
        and rc_lr == 3 and "laiath/dep.rs" in err_lr
        and rc_li == 3 and "INTEGRITY path:.claude/hooks/other.py protected-path" in out_li,
        f"rec: req rc={rc_r} {out_r!r} {err_r!r} integ rc={rc_i} {out_i!r}; legacy: req rc={rc_lr} {err_lr!r} "
        f"integ rc={rc_li} {out_li!r}")

    # --- precedence: --base and $LAIATH_VALIDATION_BASE beat a record --------------------------------------------------
    rc_f, _o, err_f = req(repo, t_rec, "--base", o0)
    rc_e, _o2, err_e = req(repo, t_rec, env_extra={"LAIATH_VALIDATION_BASE": o0})
    row("precedence", rc_f == 3 and "laiath/dep.rs" in err_f and rc_e == 3 and "laiath/dep.rs" in err_e,
        f"flag rc={rc_f} {err_f!r}; env rc={rc_e} {err_e!r}")

    # --- legacy-notice: no base_commit -> the one-line notice; the own-branch text when base_branch == branch -----------
    t_own = _tb_task(repo, "tb-own", {"base_branch": "work", "branch": "work"})
    rc_o, out_o, err_o = req(repo, t_own)
    row("legacy-notice",
        "no base_commit recorded" in err_lr and "task.py set-base-commit" in err_lr
        and "no base_commit recorded" not in err_r and "no base_commit recorded" in err_o
        and "is the task's own branch" in err_o and "own branch" not in err_lr,
        f"legacy {err_lr!r}; recorded {err_r!r}; own rc={rc_o} {err_o!r}")

    # --- stop: a record that is not an ancestor of HEAD; no merge-base fallback, task.json never written ----------------
    orphan = _tb_git(repo, "commit-tree", "HEAD^{tree}", "-m", "orphan")  # exists, unrelated history
    t_stop = _tb_task(repo, "tb-stop", {"base_branch": "main", "branch": None, "base_commit": rec(orphan, "work")})
    tw_stop = _tb_twin(t_stop)
    before = [(t_stop / "task.json").read_bytes(), (tw_stop / "task.json").read_bytes()]
    rc_s, out_s, err_s = req(repo, t_stop)
    rc_si, out_si, err_si = _run(repo, "integrity", str(tw_stop))
    after = [(t_stop / "task.json").read_bytes(), (tw_stop / "task.json").read_bytes()]
    # base_branch main would resolve (merge-base = o0) if the fallback were read: a stop must win instead
    row("stop",
        rc_s == 3 and "BASE-STOP not-ancestor" in err_s and "MISSING" in err_s
        and rc_si == 3 and "protected-check-unavailable" in out_si and "BASE-STOP not-ancestor" in out_si
        and before == after,
        f"req rc={rc_s} {err_s!r}; integ rc={rc_si} {out_si!r}")

    # --- base-cmd: `base <task>` prints the sha, source on stderr; exit 3 on a stop -------------------------------------
    rc_b, out_b, err_b = _run(repo, "base", str(t_rec))
    rc_bs, out_bs, err_bs = _run(repo, "base", str(t_stop))
    rc_bf, out_bf, _e = _run(repo, "base", str(t_stop), "--base", o0)
    row("base-cmd",
        rc_b == 0 and out_b.strip() == u3 and re.fullmatch(r"[0-9a-f]{40}", out_b.strip()) is not None
        and "base: source=recorded:create" in err_b
        and rc_bs == 3 and out_bs.strip() == "" and "BASE-STOP not-ancestor" in err_bs
        and rc_bf == 0 and out_bf.strip() == o0,
        f"rec rc={rc_b} {out_b!r} {err_b!r}; stop rc={rc_bs} {out_bs!r} {err_bs!r}; flag rc={rc_bf} {out_bf!r}")

    # --- readers: run --at-base, the perf head base env and the ra base sync all receive the recorded sha ---------------
    repo = _tb_repo()
    base = _tb_git(repo, "rev-parse", "HEAD")
    _tb_commit(repo, {"second.txt": "2\n"}, "second")
    head = _tb_git(repo, "rev-parse", "HEAD")
    root = Path(_mkdtemp(prefix="task-base-"))
    try:
        scripts = root / "scripts"
        scripts.mkdir()
        forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
        probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
        sync = _write_script(
            scripts / "sync.sh",
            '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\n'
            'echo "SYNCED $(git rev-parse "$LAIATH_SYNC_COMMIT")"\n')
        synced = root / "synced.txt"
        env = {"LAIATH_GPU_EXEC": forward, "LAIATH_GPU_PROBE": probe_ok, "LAIATH_GPU_SYNC": sync,
               "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix()}
        tj = {"branch": None, "base_commit": rec(base, "main")}  # no base_branch: only the record can give a base
        task = _tb_task(repo, "tb-readers", tj)
        pcmd = ('echo PERF_BASE m_1k=10.0; echo "PB=[$LAIATH_PERF_BASE]"; '
                f'echo SEEN {_PERF_TOKEN}')
        _testset_with_cases(task, _perf_case_yaml("P2", pcmd, pool="new"))
        rc_a, out_a, err_a = _run(repo, "run", str(task), "P2", "--at-base", env_extra=env)
        recs_a = _jl(task / "validation-runs.jsonl") if (task / "validation-runs.jsonl").is_file() else []
        r_a = recs_a[-1] if recs_a else {}
        at_ok = (rc_a == 0 and r_a.get("at_base") is True and r_a.get("commit") == base and base != head
                 and synced.is_file() and synced.read_text(encoding="utf-8").split() == [base])
        # head run: LAIATH_PERF_BASE is built from the at-base PASS record at the recorded sha
        rc_h, out_h, err_h = _run(repo, "run", str(task), "P2", env_extra=env)
        recs_h = _jl(task / "validation-runs.jsonl") if (task / "validation-runs.jsonl").is_file() else []
        r_h = recs_h[-1] if recs_h else {}
        try:
            log_h = Path(r_h["artifact"]).read_text(encoding="utf-8", errors="replace")
        except (KeyError, OSError):
            log_h = ""
        perf_ok = (rc_h == 0 and not r_h.get("at_base") and r_h.get("commit") == head
                   and '"m_1k":[10.0]' in log_h and "PB=[]" not in log_h)
        # ra: the gpu base sync gets the recorded sha
        ra_task = _tb_task(repo, "tb-ra", tj)
        _ra_plan(ra_task, [_ra_row("RA-1", "echo GPU-OK-LINE", expect="GPU-OK-LINE", machine="gpu")])
        ra_sync = root / "ra-synced.txt"
        rc_r, out_r, err_r = _run(repo, "ra", str(ra_task),
                                  env_extra=dict(env, LAIATH_TEST_FILE=ra_sync.as_posix()))
        rec_r = _ra_recs(ra_task).get("RA-1", {}) if (ra_task / "ra-results.json").is_file() else {}
        ra_ok = (rc_r == 0 and rec_r.get("outcome") == "ok" and rec_r.get("commit") == base
                 and ra_sync.is_file() and ra_sync.read_text(encoding="utf-8").split() == [base])
        row("readers", at_ok and perf_ok and ra_ok,
            f"at-base rc={rc_a} {r_a} {err_a[-200:]!r} sync={synced.is_file()}; perf rc={rc_h} {r_h} {log_h[-400:]!r} "
            f"{err_h[-200:]!r}; ra rc={rc_r} {rec_r} {err_r[-200:]!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    # --- pr-head: a task created on a detached PR-head commit (base_branch main, local main elsewhere) -------------------
    repo = _tb_repo()
    o0 = _tb_git(repo, "rev-parse", "HEAD")
    _tb_git(repo, "checkout", "-q", "-b", "pr")
    _tb_commit(repo, {"laiath/pr1.rs": "1\n"}, "pr1")
    p2 = _tb_commit(repo, {"laiath/pr2.rs": "2\n"}, "pr2")
    _tb_git(repo, "checkout", "-q", "--detach", p2)
    task = _tb_create(repo, "tb-pr")
    _tb_commit(repo, {"laiath/t1.rs": "t\n"}, "task commit")
    tj_pr = json.loads((task / "task.json").read_text(encoding="utf-8"))
    rc_p, out_p, err_p = _run(repo, "base", str(task))
    rc_pr, out_pr, err_pr = req(repo, task)
    row("pr-head",
        tj_pr.get("base_branch") == "main" and (tj_pr.get("base_commit") or {}).get("sha") == p2
        and _tb_git(repo, "rev-parse", "main") == o0 and p2 != o0
        and rc_p == 0 and out_p.strip() == p2 and "source=recorded:create" in err_p
        and rc_pr == 3 and "laiath/t1.rs" in err_pr and "laiath/pr1.rs" not in err_pr and "laiath/pr2.rs" not in err_pr,
        f"task.json={tj_pr} base rc={rc_p} {out_p!r} {err_p!r}; required rc={rc_pr} {err_pr!r}")

    # --- rebase-rerecorded: a rebase onto a descendant of the record is invisible until set-base-commit re-records -------
    repo = _tb_repo()
    _tb_git(repo, "checkout", "-q", "-b", "work")
    task = _tb_create(repo, "tb-rebase")  # base_commit = O0
    _tb_commit(repo, {"laiath/t1.rs": "t\n", ".claude/hooks/t1.py": "t\n"}, "T1")
    _tb_git(repo, "checkout", "-q", "-b", "up", "main")
    _tb_commit(repo, {"laiath/u1.rs": "u\n", ".claude/hooks/u1.py": "u\n"}, "U1")
    _tb_git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    _tb_git(repo, "checkout", "-q", "work")
    _tb_git(repo, "rebase", "origin/main")
    rc1, _o1, err1 = req(repo, task)
    rci1, out_i1, _e1 = integ(repo, task)
    gap = (rc1 == 3 and "laiath/u1.rs" in err1 and "laiath/t1.rs" in err1
           and rci1 == 3 and "path:.claude/hooks/u1.py" in out_i1 and "path:.claude/hooks/t1.py" in out_i1)
    sp = _tb_task_py(repo, "set-base-commit", task.relative_to(repo).as_posix(), "origin/main")  # task.py wants a repo-relative / posix dir
    rc2, _o2, err2 = req(repo, task)
    rci2, out_i2, _e2 = integ(repo, task)
    fixed = (sp.returncode == 0 and rc2 == 3 and "laiath/t1.rs" in err2 and "laiath/u1.rs" not in err2
             and rci2 == 3 and "path:.claude/hooks/t1.py" in out_i2 and "path:.claude/hooks/u1.py" not in out_i2)
    row("rebase-rerecorded", gap and fixed,
        f"before: req rc={rc1} {err1!r} integ rc={rci1} {out_i1!r}; set-base-commit rc={sp.returncode} {sp.stderr!r}; "
        f"after: req rc={rc2} {err2!r} integ rc={rci2} {out_i2!r}")

    print("SUITE task-base OK")


def test_wait_cap() -> None:
    """Row wait-max-is-capped (gap 32): `wait --max` above WAIT_MAX_CAP observes WAIT_MAX_CAP seconds and says so."""
    vs = _vs_module()

    def row(name: str, cond: bool, detail: object = "") -> None:
        if not cond:
            print(f"FAIL: wait-cap {name} {detail}", file=sys.stderr)
            sys.exit(1)
        print(f"wait-cap {name} ok")

    cap = getattr(vs, "WAIT_MAX_CAP", None)
    row("cap-value", cap == 170 and cap > vs.JOB_MAX_DEFAULT, cap)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        eff540, eff90, eff0, eff_none = vs._wait_max_s(540), vs._wait_max_s(90), vs._wait_max_s(0), vs._wait_max_s(None)
    row("helper", (eff540, eff90, eff0, eff_none) == (170, 90, 0, vs.JOB_MAX_DEFAULT)
        and err.getvalue().count("capped at 170") == 1, (eff540, eff90, eff0, eff_none, err.getvalue()))
    repo = _init_repo()
    try:
        task = repo / ".laiath" / "tasks" / "wc-task"
        task.mkdir(parents=True)
        rc, out, errs = _run(repo, "wait", str(task), "--max", "540")
        row("cli-note", rc == 10 and "WAIT-NONE" in out and "capped at 170" in errs and "540" in errs, (rc, out, errs))
        rc, out, errs = _run(repo, "wait", str(task), "--max", "60")
        row("cli-no-note-below-cap", rc == 10 and "capped" not in errs, (rc, out, errs))
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    print("SUITE wait-cap OK")


# =============================================================================
# pr-review suites (WP9): two roots (trusted repo_root, intake worktree = measure_root), run-confirm, run env
# =============================================================================

def _prt_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8", newline="\n")


def _prt_setup(confirm: bool = True, intake: bool = True) -> tuple[Path, Path, Path, str, Path]:
    """(repo, scratch dir, intake worktree, PR head sha, task dir). The worktree is a detached checkout outside the repo
    with one extra commit (marker.txt) so its HEAD differs from the repo HEAD."""
    repo = _init_repo()
    tmp = Path(_mkdtemp(prefix="vstatus-prt-"))
    wt = tmp / "wt"
    _git(repo, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    (wt / "marker.txt").write_text("WT\n", encoding="utf-8", newline="\n")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", "pr head")
    head = _git(wt, "rev-parse", "HEAD").stdout.strip()
    task = repo / ".laiath" / "tasks" / "prt"
    _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="T1", cmd="cat marker.txt", evidence=""))
    _prt_json(task / "task.json", {"meta": {"task_type": "pr-review"}})
    if intake:
        _prt_json(task / "pr-intake.json", {"head_sha": head, "worktree": str(wt)})
    if confirm:
        _prt_json(task / "pr-run-confirm.json",
                  {"schema": "laiath.pr-run-confirm/v1", "answer": "confirm", "head_sha": head})
    return repo, tmp, wt, head, task


def _prt_clean(repo: Path, tmp: Path) -> None:
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(repo, ignore_errors=True)


def test_pr_review_tree() -> None:
    repo, tmp, wt, head, task = _prt_setup()
    try:
        repo_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
        rc, out, err = _run(repo, "run", str(task), "T1")
        rec = _share_recs(task, "T1")[-1] if _share_recs(task, "T1") else {}
        log = _read_text(Path(rec["artifact"])) if rec.get("artifact") else ""
        expect(rc == 0 and "PASS" in out and rec.get("commit") == head and head != repo_head and "WT" in log,
               f"pr-review-tree: run from the main checkout measures the worktree HEAD (rc={rc}, rec={rec}, err={err!r})")

        # a plain (non pr-review) task keeps the main checkout
        plain = repo / ".laiath" / "tasks" / "plain"
        _testset_with_cases(plain, _CASE_WITH_CMD_TMPL.format(cid="T1", cmd="echo plain", evidence=""))
        rc, out, err = _run(repo, "run", str(plain), "T1")
        prec = _share_recs(plain, "T1")[-1] if _share_recs(plain, "T1") else {}
        expect(rc == 0 and prec.get("commit") == repo_head and "REFUSED" not in err and "PR-RUN-ENV" not in err,
               f"pr-review-tree: non-pr task unchanged (rc={rc}, rec={prec}, err={err!r})")

        # moved worktree HEAD -> head-mismatch
        _git(wt, "commit", "-q", "--allow-empty", "-m", "moved")
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED head-mismatch" in err, f"pr-review-tree: moved HEAD -> head-mismatch (rc={rc}, err={err!r})")

        # worktree directory gone -> head-mismatch (same text as repo_ult)
        _prt_json(task / "pr-intake.json", {"head_sha": head, "worktree": str(tmp / "nowhere")})
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED head-mismatch" in err, f"pr-review-tree: missing dir -> head-mismatch (rc={rc}, err={err!r})")

        # no intake -> intake-missing
        (task / "pr-intake.json").unlink()
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED intake-missing" in err, f"pr-review-tree: no intake -> intake-missing (rc={rc}, err={err!r})")
    finally:
        _prt_clean(repo, tmp)
    print("SUITE pr-review-tree OK")


def test_run_confirm() -> None:
    repo, tmp, wt, head, task = _prt_setup(confirm=False)
    try:
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED run-unconfirmed" in err and "pr_preflight.py confirm" in err,
               f"run-confirm: no record -> 6 (rc={rc}, err={err!r})")
        _prt_json(task / "pr-run-confirm.json",
                  {"schema": "laiath.pr-run-confirm/v1", "answer": "confirm", "head_sha": "0" * 40})
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED run-unconfirmed" in err, f"run-confirm: record for another head -> 6 (rc={rc}, err={err!r})")
        _prt_json(task / "pr-run-confirm.json",
                  {"schema": "laiath.pr-run-confirm/v1", "answer": "decline", "head_sha": head})
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 6 and "REFUSED run-unconfirmed" in err and "declined" in err,
               f"run-confirm: decline for the current head -> 6 (rc={rc}, err={err!r})")
        _prt_json(task / "pr-run-confirm.json",
                  {"schema": "laiath.pr-run-confirm/v1", "answer": "confirm", "head_sha": head})
        rc, out, err = _run(repo, "run", str(task), "T1")
        expect(rc == 0 and "PASS" in out, f"run-confirm: confirm record for the head runs (rc={rc}, err={err!r})")
    finally:
        _prt_clean(repo, tmp)
    print("SUITE run-confirm OK")


def test_pr_run_env() -> None:
    repo, tmp, wt, head, task = _prt_setup()
    try:
        synced = tmp / "synced.txt"
        stub = _sh_script(tmp / "stub_sync.sh",
                          '#!/bin/bash\necho "STUB-SYNC $LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\n'
                          'echo "SYNCED $LAIATH_SYNC_COMMIT"\n')
        probe = _sh_script(tmp / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
        _testset_with_cases(task, _GPU_CASE_TMPL.format(cid="G1", cmd="echo GPU-RAN", evidence=""))
        _prt_json(task / "pr-run-env.json",
                  {"schema": "laiath.pr-run-env/v1", "env": {"LAIATH_GPU_EXEC": "local", "LAIATH_GPU_SYNC": stub},
                   "path_prepend": []})
        # the test sets neither LAIATH_GPU_EXEC nor LAIATH_GPU_SYNC: `_run` removes them, the record supplies them
        rc, out, err = _run(repo, "run", str(task), "G1",
                            env_extra={"LAIATH_GPU_PROBE": probe, "LAIATH_GPU_MACHINE": "testgpu",
                                       "LAIATH_TEST_FILE": synced.as_posix()})
        recs = _share_recs(task, "G1")
        rec = recs[-1] if recs else {}
        log = _read_text(Path(rec["artifact"])) if rec.get("artifact") else ""
        applied = [ln for ln in err.splitlines() if "PR-RUN-ENV applied=" in ln]
        expect(rc == 0 and "PASS" in out and applied and "LAIATH_GPU_EXEC" in applied[0] and "LAIATH_GPU_SYNC" in applied[0],
               f"pr-run-env: recorded env applied (rc={rc}, applied={applied}, err={err!r})")
        expect(synced.is_file() and synced.read_text(encoding="utf-8").split() == ["STUB-SYNC", head]
               and rec.get("remote_commit") == head and "GPU-RAN" in log,
               f"pr-run-env: the gpu case ran through the recorded sync stub (rec={rec}, log={log!r})")
    finally:
        _prt_clean(repo, tmp)
    print("SUITE pr-run-env OK")


def test_pr_integrity() -> None:
    vs = _vs_module()
    repo = _init_repo()
    try:
        init = _git(repo, "rev-parse", "HEAD").stdout.strip()
        (repo / ".claude" / "hooks").mkdir(parents=True)
        (repo / ".laiath" / "scripts").mkdir(parents=True)
        (repo / ".claude" / "hooks" / "h.py").write_text("one\n", encoding="utf-8", newline="\n")
        (repo / ".laiath" / "scripts" / "a.py").write_text("one\n", encoding="utf-8", newline="\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "trusted head")
        trusted_head = _git(repo, "rev-parse", "HEAD").stdout.strip()
        task = repo / ".laiath" / "tasks" / "pri"
        task.mkdir(parents=True)
        _prt_json(task / "task.json", {"meta": {"task_type": "pr-review"}})
        (repo / ".claude" / "hooks" / "h.py").write_text("edited\n", encoding="utf-8", newline="\n")

        def rows(intake: dict) -> list[str]:
            _prt_json(task / "pr-intake.json", intake)
            old_file, old_base = vs.__file__, os.environ.get("LAIATH_VALIDATION_BASE")
            vs.__file__ = str(repo / ".laiath" / "scripts" / "validation_status.py")  # trusted root = the temp repo
            os.environ["LAIATH_VALIDATION_BASE"] = init
            try:
                found = vs._integrity_state(task, repo, [])
            finally:
                vs.__file__ = old_file
                if old_base is None:
                    os.environ.pop("LAIATH_VALIDATION_BASE", None)
                else:
                    os.environ["LAIATH_VALIDATION_BASE"] = old_base
            return sorted(k for k, _c, _d, _s in found if k.startswith("path:"))

        got = rows({"head_sha": "f" * 40, "worktree": str(repo), "trusted_head_sha": trusted_head})
        expect(got == ["path:.claude/hooks/h.py"], f"pr-integrity: path rows start at trusted_head_sha (got {got})")
        legacy = rows({"head_sha": "f" * 40, "worktree": str(repo)})
        expect(legacy == ["path:.claude/hooks/h.py", "path:.laiath/scripts/a.py"],
               f"pr-integrity: legacy intake keeps the old base rows (got {legacy})")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    print("SUITE pr-integrity OK")


def test_pr_sync_real() -> None:
    """RT-1 / RT-23 / DA-11 with the REAL local_sync.py and baseline_worktree.py: a trusted temp repo (copy of the
    harness scripts, HEAD = base) and an intake worktree (PR head) outside it. Spawns only the bounded run/sync
    children of single `run` calls (no loop, no recursion)."""
    py = Path(sys.executable).as_posix()
    repo = _init_repo()
    tmp = Path(_mkdtemp(prefix="vstatus-prsync-"))
    tmproot = _mkdtemp(prefix="vstatus-prsync-tmproot-")
    old_tmproot = os.environ.get("LAIATH_TMP_ROOT")
    os.environ["LAIATH_TMP_ROOT"] = tmproot
    base_wt: Path | None = None
    try:
        _git(repo, "config", "core.autocrlf", "false")
        shutil.copytree(SCRIPT.parent, repo / ".laiath" / "scripts",
                        ignore=shutil.ignore_patterns("__pycache__", "tests", "*.pyc"))
        (repo / "marker.py").write_text("MARK=base\n", encoding="utf-8", newline="\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "base (trusted checkout head)")
        base = _git(repo, "rev-parse", "HEAD").stdout.strip()
        runner_rel = ".laiath/scripts/perf_vs_base.py"
        wt = tmp / "intake-wt"
        _git(repo, "worktree", "add", "-q", "--detach", str(wt), base)
        (wt / "marker.py").write_text("MARK=head\n", encoding="utf-8", newline="\n")
        with (wt / runner_rel).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("# HEAD-MODIFIED\n")
        _git(wt, "add", "-A")
        _git(wt, "commit", "-q", "-m", "PR head")
        head = _git(wt, "rev-parse", "HEAD").stdout.strip()
        # worktrees live under `<LAIATH_TMP_ROOT>/worktrees/`: a test-local root (inherited by `_run` children)
        base_wt = Path(tmproot) / "worktrees" / f"laiath-prreview-prs-{base[:8]}"

        task = repo / ".laiath" / "tasks" / "prs"
        task.mkdir(parents=True)
        (task / "dep.txt").write_text("v1\n", encoding="utf-8", newline="\n")
        cases = (_perf_case_yaml("M1", "echo ROLE=$LAIATH_VALIDATION_ROLE; cat marker.py", pool="new")
                 + _perf_case_yaml("M2", f"echo SEEN {_PERF_TOKEN}", pool="new"))
        (task / "validation-testset.yaml").write_text(
            "schema: validation-testset/v1\ntask: t\ntask_type: [MAINT]\n"
            "target: {model: n/a, gguf: n/a, profiles: []}\n"
            "deps: [\"marker.py\", \".laiath/tasks/prs/dep.txt\"]\ndeps_exclude: []\ncoverage: []\nmandatory: {}\n"
            "cases:\n" + cases, encoding="utf-8", newline="\n")
        _prt_json(task / "task.json", {"meta": {"task_type": "pr-review"}})
        _prt_json(task / "pr-intake.json", {"head_sha": head, "worktree": str(wt), "trusted_head_sha": base})
        _prt_json(task / "pr-run-confirm.json", {"schema": "laiath.pr-run-confirm/v1", "answer": "confirm", "head_sha": head})
        sync = f'"{py}" "{(repo / ".laiath" / "scripts" / "local_sync.py").as_posix()}"'
        _prt_json(task / "pr-run-env.json", {"schema": "laiath.pr-run-env/v1",
                                              "env": {"LAIATH_GPU_EXEC": "local", "LAIATH_GPU_SYNC": sync},
                                              "path_prepend": []})
        probe = _sh_script(tmp / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
        env = {"LAIATH_GPU_PROBE": probe, "LAIATH_GPU_MACHINE": "testgpu", "LAIATH_VALIDATION_BASE": base,
               "PYTHONDONTWRITEBYTECODE": "1"}

        def last(cid: str) -> tuple[dict, str]:
            recs = _share_recs(task, cid)
            rec = recs[-1] if recs else {}
            return rec, (_read_text(Path(rec["artifact"])) if rec.get("artifact") else "")

        # (a) head run: the intake worktree is measured and synced (SYNCED <head>), the case runs in it
        rc, out, err = _run(repo, "run", str(task), "M1", env_extra=env)
        rec, log = last("M1")
        expect(rc == 0 and rec.get("commit") == head and rec.get("remote_commit") == head
               and "MARK=head" in log and "MARK=base" not in log and "ROLE=head" in log,
               f"pr-sync-real (a): head run synced and ran the PR head (rc={rc}, rec={rec}, log={log!r}, err={err[-600:]!r})")
        # (c) the sync child got a non-empty LAIATH_TASK_DIR and found the intake
        expect("task-dir-empty" not in err + out + log and "intake-missing" not in err + out + log,
               f"pr-sync-real (c): LAIATH_TASK_DIR reached local_sync.py (err={err[-600:]!r})")
        # (b) base run: base tree only, role base
        rc, out, err = _run(repo, "run", str(task), "M1", "--at-base", env_extra=env)
        rec, log = last("M1")
        expect(rc == 0 and rec.get("at_base") is True and rec.get("remote_commit") == base
               and "MARK=base" in log and "MARK=head" not in log and "ROLE=base" in log,
               f"pr-sync-real (b): --at-base executes no PR head code (rc={rc}, rec={rec}, log={log!r}, err={err[-600:]!r})")
        # (d) the inlined perf runner is the trusted root's HEAD blob, not the PR head's modified copy
        rc, out, err = _run(repo, "run", str(task), "M2", "--at-base", env_extra=env)
        rec, log = last("M2")
        mm = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", log)
        got = base64.b64decode(mm.group(1)).replace(b"\r\n", b"\n") if mm else None
        trusted_bytes = _git(repo, "show", f"{base}:{runner_rel}").stdout.encode("utf-8").replace(b"\r\n", b"\n")
        head_bytes = _git(wt, "show", f"{head}:{runner_rel}").stdout.encode("utf-8").replace(b"\r\n", b"\n")
        expect(rc == 0 and got is not None and got == trusted_bytes and b"HEAD-MODIFIED" not in got
               and b"HEAD-MODIFIED" in head_bytes and head_bytes != trusted_bytes,
               f"pr-sync-real (d): at-base runner is the trusted blob (rc={rc}, decoded={'none' if got is None else len(got)}, err={err[-400:]!r})")
        # (e) an uncommitted edit of a task-dir dep re-keys the run but syncs the PR head, no snapshot commit
        (task / "dep.txt").write_text("v2\n", encoding="utf-8", newline="\n")
        rc, out, err = _run(repo, "run", str(task), "M1", env_extra=env)
        rec, log = last("M1")
        # R1-A: the task-dir dep is judged in the trusted root; M1 is a GPU case and dep.txt is an unpinned
        # non-engine path (R12d `_gpu_ignored`), so the edit is not `code`; no snapshot commit is synced either way
        expect(rc == 0 and rec.get("commit") == head and rec.get("remote_commit") == head
               and "code" not in (rec.get("pending_reason") or []) and not rec.get("sync_commit")
               and "MARK=head" in log and _git(wt, "status", "--porcelain", "--untracked-files=all").stdout.strip() == "",
               f"pr-sync-real (e): task-dir dep edit syncs head_sha (rc={rc}, rec={rec}, err={err[-400:]!r})")
        # (f) RT-14 / R1-A: a head PASS whose measured dep the PR changed is fresh in the status file, and a tier1
        # case of the same task is not refused tier0-red
        task2 = repo / ".laiath" / "tasks" / "prs2"
        task2.mkdir(parents=True)
        p1 = _perf_case_yaml("P1", "cat marker.py", pool="new") + "    deps: [\"marker.py\"]\n"
        p2 = (_perf_case_yaml("P2", "echo P2-RAN", pool="new").replace("tier: smoke", "tier: tier1")
              + "    deps: [\"marker.py\"]\n")
        (task2 / "validation-testset.yaml").write_text(
            "schema: validation-testset/v1\ntask: t\ntask_type: [MAINT]\n"
            "target: {model: n/a, gguf: n/a, profiles: []}\n"
            "deps: [\"marker.py\"]\ndeps_exclude: []\ncoverage: []\nmandatory: {}\n"
            "cases:\n" + p1 + p2, encoding="utf-8", newline="\n")
        _prt_json(task2 / "task.json", {"meta": {"task_type": "pr-review"}})
        _prt_json(task2 / "pr-intake.json", {"head_sha": head, "worktree": str(wt), "trusted_head_sha": base})
        _prt_json(task2 / "pr-run-confirm.json", {"schema": "laiath.pr-run-confirm/v1", "answer": "confirm", "head_sha": head})
        _prt_json(task2 / "pr-run-env.json", {"schema": "laiath.pr-run-env/v1",
                                               "env": {"LAIATH_GPU_EXEC": "local", "LAIATH_GPU_SYNC": sync},
                                               "path_prepend": []})
        rc1, out1, err1 = _run(repo, "run", str(task2), "P1", env_extra=env)
        _run(repo, "build", str(task2), env_extra=env)
        try:
            st2 = json.loads((task2 / "validation-status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            st2 = {}
        e_p1 = _prs_entry(st2, "P1")
        rc2, out2, err2 = _run(repo, "run", str(task2), "P2", env_extra=env)
        expect(rc1 == 0 and e_p1.get("state") == "fresh" and e_p1.get("last_outcome") == "PASS"
               and (st2.get("summary") or {}).get("fresh", 0) >= 1 and rc2 == 0 and "tier0-red" not in err2,
               f"pr-sync-real (f): head pass fresh and tier1 runs (rc1={rc1}, entry={e_p1}, rc2={rc2}, err2={err2[-400:]!r})")
        print("ROW head pass fresh and tier1 runs ok")
    finally:
        if base_wt is not None and base_wt.exists():
            link = base_wt / ".laiath" / "tasks" / "prs"
            for rm in (os.rmdir, os.unlink):  # a junction/symlink first: never rmtree through it into the repo
                try:
                    rm(link)
                    break
                except OSError:
                    continue
            shutil.rmtree(base_wt, ignore_errors=True)
        if old_tmproot is None:
            os.environ.pop("LAIATH_TMP_ROOT", None)
        else:
            os.environ["LAIATH_TMP_ROOT"] = old_tmproot
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(tmproot, ignore_errors=True)
        shutil.rmtree(repo, ignore_errors=True)
    print("SUITE pr-sync-real OK")


def _prs_entry(status: dict, cid: str) -> dict:
    for slugs in (status.get("taxonomy") or {}).values():
        for entries in slugs.values():
            for e in entries:
                if e.get("id") == cid:
                    return e
    return {}


def _prs_status(repo: Path, task: Path, env_extra: dict | None = None) -> tuple[dict, str]:
    """`build` the committed status and read it back: (status dict, build stderr)."""
    _rc, _out, err = _run(repo, "build", str(task), env_extra=env_extra)
    try:
        return json.loads((task / "validation-status.json").read_text(encoding="utf-8")), err
    except (OSError, ValueError):
        return {}, err


def _prs_testset(task: Path, deps: str, with_t2: bool = False) -> None:
    """T1 (tier0, `cat marker.txt`) [+ T2 (tier1)] with the testset `deps:` line replaced by `deps` (a YAML flow list)."""
    cases = _CASE_WITH_CMD_TMPL.format(cid="T1", cmd="cat marker.txt", evidence="")
    if with_t2:
        cases += _CASE_WITH_CMD_TMPL.format(cid="T2", cmd="echo t2", evidence="").replace("tier: smoke", "tier: tier1")
    _testset_with_cases(task, cases)
    p = task / "validation-testset.yaml"
    text = re.sub(r"^deps: .*$", lambda _m: f"deps: {deps}", p.read_text(encoding="utf-8"), count=1, flags=re.M)
    p.write_text(text, encoding="utf-8", newline="\n")


def _prs_commit_task(repo: Path, task: Path, files: list[str]) -> None:
    """Track `files` (names under the task dir) in the trusted repo; every other task-dir file stays ignored."""
    rel = task.relative_to(repo).as_posix()
    (repo / ".gitignore").write_text(f"{rel}/*\n", encoding="utf-8", newline="\n")
    _git(repo, "add", ".gitignore")
    for name in files:
        _git(repo, "add", "-f", f"{rel}/{name}")
    _git(repo, "commit", "-q", "-m", "track task files")


_PRS_TASK_FILES = ["validation-testset.yaml", "task.json", "pr-intake.json", "pr-run-confirm.json"]


def test_never_ran() -> None:
    """HG-018: a never-ran run (driver file missing) is INCONCLUSIVE, and a stored never-ran FAIL sets no fail flag."""
    import importlib.util
    sys.path.insert(0, str(HERE.parent))
    spec = importlib.util.spec_from_file_location("vs_mod_never_ran", HERE.parent / "validation_status.py")
    vs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vs)
    nr = "python3: can't open file '/x/missing_driver.py': [Errno 2] No such file or directory\n"
    nrr = "never-ran: driver missing"
    expect(vs._never_ran_reason(nr, 2) == nrr, "never_ran_classified")
    expect(vs._never_ran_reason(nr, 1) is None, "never_ran_needs_exit_2")
    expect(vs._never_ran_reason("Traceback\nAssertionError: budget 48\n", 2) is None, "ordinary_fail_not_never_ran")
    expect(vs._never_ran_reason(nr + "test result: FAILED. 1 passed\n", 2) is None, "real_fail_wins_over_never_ran")
    mask = ("ME_2C start\npython3: can't open file '/w/helper.py': [Errno 2] No such file or directory\n"
            "ME_2C FAIL continuation reason=x\n")
    expect(vs._never_ran_reason(mask, 1) is None and vs._never_ran_reason(mask, 2) is None, "echoed_child_stderr_not_masked")
    win = "C:\\P\\python.exe: can't open file 'D:\\\\x.py': [Errno 2] No such file or directory\n"
    expect(vs._never_ran_reason(win, 2) == nrr, "never_ran_windows_form")
    ver = "/usr/bin/python3.12: can't open file '/x/d.py': [Errno 2] No such file or directory\n"
    expect(vs._never_ran_reason(ver, 2) == nrr, "never_ran_versioned_python")
    expect(vs._never_ran_reason(nr + "[validation_status] exit 2\n", 2) == nrr, "never_ran_trailing_tool_line")
    print("never_ran_classifier ... ok")

    td = Path(_mkdtemp("never-ran-"))
    (td / "runs").mkdir()
    (td / "runs" / "A.log").write_text(nr, encoding="utf-8")
    (td / "runs" / "B.log").write_text("AssertionError: 48-token budget\n", encoding="utf-8")
    key = {"def_hash": "d", "drivers": "x", "tree": "t1"}

    def rec(outcome, art):
        return {"case": "V", "outcome": outcome, "artifact": str(td / "runs" / art), "exit_code": 2, **key}

    def view(rs):
        return [vs._never_ran_view(r, td, td) for r in rs]

    runs = view([rec("FAIL", "B.log"), rec("FAIL", "A.log"), rec("FAIL", "A.log")])
    expect([r["outcome"] for r in runs] == ["FAIL", "INCONCLUSIVE", "INCONCLUSIVE"], "never_ran_view_outcomes")
    expect(vs._fail_flags(runs) == (False, False), "never_ran_sets_no_fail_flags")
    expect(vs._fail_flags(runs[:1]) == (True, False), "plain_fail_flags_unchanged")
    plain = view([rec("FAIL", "B.log"), rec("FAIL", "B.log")])
    expect(vs._fail_flags(plain) == (True, True), "ordinary_confirmed_fail_unchanged")
    unreadable = view([{**rec("FAIL", "A.log"), "artifact": "nope.log"}])
    expect(unreadable[0]["outcome"] == "FAIL", "no_readable_log_left_as_fail")
    exit1 = view([{**rec("FAIL", "A.log"), "exit_code": 1}])
    expect(exit1[0]["outcome"] == "FAIL", "never_ran_log_with_exit_1_stays_fail")
    print("never_ran_stored_skip ... ok")
    print("SUITE never-ran OK")


def test_pr_status() -> None:
    """R1-A: the run -> status -> tier1 chain on a pr-review task judges a worktree record in two roots (measured paths
    in the intake worktree, task-dir paths in the trusted checkout), the probe reads the worktree. Spawns only bounded
    single `run`/`build`/`probe`/`promote` children."""
    def row(name: str, ok: bool, detail: str) -> None:
        expect(ok, f"pr-status {name}: {detail}")
        print(f"ROW {name} ok")

    vs = _vs_module()

    # --- head pass fresh: the PR changed marker.txt; a PASS at the PR head is fresh and the gate is ready ----------
    repo, tmp, wt, head, task = _prt_setup()
    try:
        _prs_testset(task, '["marker.txt"]')
        rc, out, err = _run(repo, "run", str(task), "T1")
        st, berr = _prs_status(repo, task)
        e1 = _prs_entry(st, "T1")
        row("head pass fresh",
            rc == 0 and e1.get("state") == "fresh" and e1.get("last_outcome") == "PASS"
            and (st.get("summary") or {}).get("gate_ready") is True and st.get("head_commit") == head
            and st.get("trusted_head") == _git(repo, "rev-parse", "HEAD").stdout.strip() != head,
            f"rc={rc} entry={e1} summary={st.get('summary')} head_commit={st.get('head_commit')} err={err[-300:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- tier1 runs after tier0 (the check repro: T1 PASS, status not stale, a tier1 case is not refused tier0-red) --
    repo, tmp, wt, head, task = _prt_setup()
    try:
        _prs_testset(task, '["marker.txt"]', with_t2=True)
        rc1, _o1, err1 = _run(repo, "run", str(task), "T1")
        rc2, out2, err2 = _run(repo, "run", str(task), "T2")
        row("tier1 runs after tier0", rc1 == 0 and rc2 == 0 and "tier0-red" not in err2 and "PASS" in out2,
            f"rc1={rc1} rc2={rc2} err1={err1[-200:]!r} err2={err2[-300:]!r} out2={out2[-200:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- task-dir dep re-keys: a dep under .laiath/tasks/ is judged in the trusted root --------------------------
    repo, tmp, wt, head, task = _prt_setup()
    try:
        (task / "x.txt").write_text("v1\n", encoding="utf-8", newline="\n")
        _prs_testset(task, f'[".laiath/tasks/{task.name}/x.txt"]')
        _prs_commit_task(repo, task, _PRS_TASK_FILES + ["x.txt"])
        rc, out, err = _run(repo, "run", str(task), "T1")
        st0, _e0 = _prs_status(repo, task)
        before = _prs_entry(st0, "T1")
        (task / "x.txt").write_text("v2\n", encoding="utf-8", newline="\n")
        _git(repo, "add", "-f", f".laiath/tasks/{task.name}/x.txt")
        _git(repo, "commit", "-q", "-m", "edit task dep")
        st1, _e1 = _prs_status(repo, task)
        after = _prs_entry(st1, "T1")
        row("task-dir dep re-keys",
            rc == 0 and before.get("state") == "fresh" and after.get("state") == "stale"
            and "code" in (after.get("stale_reasons") or []),
            f"rc={rc} before={before} after={after} err={err[-300:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- bare dot covers task dir: the task half of `.` is this task's own dir ----------------------------------
    repo, tmp, wt, head, task = _prt_setup()
    try:
        (task / "x.txt").write_text("v1\n", encoding="utf-8", newline="\n")
        _prs_testset(task, '["."]')
        _prs_commit_task(repo, task, _PRS_TASK_FILES + ["x.txt"])
        rc, out, err = _run(repo, "run", str(task), "T1")
        st0, _e0 = _prs_status(repo, task)
        before = _prs_entry(st0, "T1")
        (task / "x.txt").write_text("v2\n", encoding="utf-8", newline="\n")
        _git(repo, "add", "-f", f".laiath/tasks/{task.name}/x.txt")
        _git(repo, "commit", "-q", "-m", "edit task file")
        st1, _e1 = _prs_status(repo, task)
        after = _prs_entry(st1, "T1")
        row("bare dot covers task dir",
            rc == 0 and before.get("state") == "fresh" and after.get("state") != "fresh",
            f"rc={rc} before={before} after={after} err={err[-300:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- promote on pr-review: a pending record of an uncommitted worktree edit promotes once the edit is committed -
    repo, tmp, wt, head, task = _prt_setup()
    try:
        _prs_testset(task, '["marker.txt"]')
        (wt / "marker.txt").write_text("WT2\n", encoding="utf-8", newline="\n")
        rc, out, err = _run(repo, "run", str(task), "T1")
        pend = (task / "validation-pending.jsonl").is_file()
        _git(wt, "add", "-A")
        _git(wt, "commit", "-q", "-m", "commit the edit")
        new_head = _git(wt, "rev-parse", "HEAD").stdout.strip()
        _prt_json(task / "pr-intake.json", {"head_sha": new_head, "worktree": str(wt)})
        rcp, outp, errp = _run(repo, "promote", str(task), "--target", "T1")
        st, _e = _prs_status(repo, task)
        e1 = _prs_entry(st, "T1")
        row("promote on pr-review",
            rc == 0 and pend and rcp == 0 and "PROMOTED" in outp and e1.get("state") == "fresh"
            and e1.get("last_outcome") == "PASS",
            f"rc={rc} pending={pend} promote rc={rcp} out={outp[-300:]!r} err={errp[-300:]!r} entry={e1}")
    finally:
        _prt_clean(repo, tmp)

    # --- unbound marks pr-tree: a moved worktree HEAD never judges a pr2 record against the trusted HEAD ----------
    repo, tmp, wt, head, task = _prt_setup()
    try:
        _prs_testset(task, '["marker.txt"]')
        rc, out, err = _run(repo, "run", str(task), "T1")
        _git(wt, "commit", "-q", "--allow-empty", "-m", "moved")
        st, berr = _prs_status(repo, task)
        e1 = _prs_entry(st, "T1")
        row("unbound marks pr-tree",
            rc == 0 and e1.get("state") == "stale" and e1.get("stale_reasons") == ["pr-tree"]
            and "PR-TREES-UNBOUND" in berr,
            f"rc={rc} entry={e1} build err={berr[-300:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- probe key on worktree: key, sync HEAD and cargo tree read the worktree --------------------------------
    repo, tmp, wt, head, task = _prt_setup()
    try:
        _prs_testset(task, '["marker.txt"]')
        (repo / "laiath").mkdir()
        (wt / "laiath").mkdir()
        (repo / "laiath" / "Cargo.lock").write_text("trusted-1\n", encoding="utf-8", newline="\n")
        (wt / "laiath" / "Cargo.lock").write_text("wt-1\n", encoding="utf-8", newline="\n")
        vs._pr_bind(task, repo, force=True)
        try:
            k_wt = vs._probe_key(task, vs._measure_root(repo))
            (repo / "laiath" / "Cargo.lock").write_text("trusted-2\n", encoding="utf-8", newline="\n")
            k_trusted_edit = vs._probe_key(task, vs._measure_root(repo))
            (wt / "laiath" / "Cargo.lock").write_text("wt-2\n", encoding="utf-8", newline="\n")
            k_wt_edit = vs._probe_key(task, vs._measure_root(repo))
        finally:
            vs._PR_TREES = None
            vs._PR_BOUND_FOR = None
        synced = tmp / "synced.txt"
        stub = _sh_script(tmp / "stub_sync_fail.sh",
                          '#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" >> "$LAIATH_TEST_FILE"\nexit 1\n')
        _prt_json(task / "pr-run-env.json",
                  {"schema": "laiath.pr-run-env/v1", "env": {"LAIATH_GPU_EXEC": "local", "LAIATH_GPU_SYNC": stub},
                   "path_prepend": []})
        rc, out, err = _run(repo, "probe", str(task),
                            env_extra={"LAIATH_GPU_MACHINE": "testgpu", "LAIATH_TEST_FILE": synced.as_posix()})
        got = set(synced.read_text(encoding="utf-8").split()) if synced.is_file() else set()
        row("probe key on worktree",
            k_wt == k_trusted_edit and k_wt != k_wt_edit and got == {head},
            f"keys wt={k_wt[:8]} trusted-edit={k_trusted_edit[:8]} wt-edit={k_wt_edit[:8]} synced={got} head={head} "
            f"probe rc={rc} err={err[-300:]!r}")
    finally:
        _prt_clean(repo, tmp)

    # --- worktree cwd hint: a harness call from the review worktree is refused and names the main checkout -------
    repo, tmp, wt, head, task = _prt_setup()
    link = wt / ".laiath" / "tasks" / task.name
    try:
        _prs_testset(task, '["marker.txt"]')
        (wt / ".laiath" / "tasks").mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(task, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            if os.name != "nt":
                raise
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(task)], capture_output=True, text=True)
        rc, out, err = _run(wt, "run", f".laiath/tasks/{task.name}", "T1")
        row("worktree cwd hint", rc == 6 and "run from the main checkout" in err,
            f"rc={rc} err={err[-400:]!r}")
    finally:
        for rm in (os.unlink, os.rmdir):  # a link/junction first: never rmtree through it into the repo
            try:
                rm(link)
                break
            except OSError:
                continue
        _prt_clean(repo, tmp)

    # --- non-pr unchanged: the same chain on a plain task ---------------------------------------------------------
    repo = _init_repo()
    try:
        plain = repo / ".laiath" / "tasks" / "plain"
        cases = (_CASE_WITH_CMD_TMPL.format(cid="T1", cmd="echo plain", evidence="")
                 + _CASE_WITH_CMD_TMPL.format(cid="T2", cmd="echo t2", evidence="").replace("tier: smoke", "tier: tier1"))
        _testset_with_cases(plain, cases)
        rc1, _o1, err1 = _run(repo, "run", str(plain), "T1")
        st, _e = _prs_status(repo, plain)
        e1 = _prs_entry(st, "T1")
        rc2, out2, err2 = _run(repo, "run", str(plain), "T2")
        row("non-pr unchanged",
            rc1 == 0 and e1.get("state") == "fresh" and e1.get("last_outcome") == "PASS" and "trusted_head" not in st
            and rc2 == 0 and "tier0-red" not in err2,
            f"rc1={rc1} entry={e1} rc2={rc2} err2={err2[-300:]!r}")
    finally:
        shutil.rmtree(repo, ignore_errors=True)
    print("SUITE pr-status OK")


# =============================================================================
# `epic` / `epic_drift` suites (epic child stage gate, WP3b)
# =============================================================================

def _epic_head(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _epic_task(repo: Path, name: str, cases_yaml: str, epic_items: dict, meta: dict) -> Path:
    """A task dir with testset (+ top-level `epic_items`) and task.json `meta.epic_tests`."""
    task = repo / ".laiath" / "tasks" / name
    # a frozen defer with `light: run` needs a light case list (epic-light-rung): map it to the first case, rung canary
    cid0 = re.search(r"- id: (\S+)", cases_yaml).group(1)
    cases_yaml = cases_yaml.replace("    tier: tier0\n", "    tier: tier0\n    rung: canary\n")
    epic_items = {**epic_items, "item-late": {"deferred_to": "S9/quality", "light": [cid0]}}
    _testset_with_cases(task, cases_yaml)
    ts = task / "validation-testset.yaml"
    ts.write_text(ts.read_text(encoding="utf-8") + "epic_items: " + json.dumps(epic_items) + "\n", encoding="utf-8")
    (task / "task.json").write_text(json.dumps({"meta": {"epic_tests": meta}}), encoding="utf-8")
    return task


def _epic_plan(path: Path, sessions: list, mandatory: list) -> None:
    path.write_text(json.dumps({"schema": "laiath.epic-plan/v1", "epic": "e", "title": "t", "sessions": sessions,
                                "mandatory": mandatory}), encoding="utf-8")


def _epic_sess(k: int, run: list) -> dict:
    return {"k": k, "stage": f"S{k}", "session": "quality", "tests": {"tiers": ["tier0"], "run": run, "defer": []}}


def _epic_meta_of(k: int, final: bool, run: list, plan: Path, tests_file: Path, parent: Path) -> dict:
    return {"parent": parent.as_posix(), "k": k, "stage": f"S{k}", "session": "quality", "final": final,
            "tiers": ["tier0"], "run": run, "defer": [{"item": "item-late", "to": "S9/quality", "light": "run"}],
            "plan_file": plan.as_posix(), "tests_file": tests_file.as_posix()}


def _epic_build(repo: Path, task: Path) -> dict:
    _ru_exempt(repo, task)
    rc, out, err = _brun(repo, "build", str(task))
    expect(rc == 0, f"epic: build exits 0 (rc={rc}, out={out!r}, err={err!r})")
    return json.loads((task / "validation-status.json").read_text(encoding="utf-8"))["summary"]


def _epic_tests_file(path: Path, accepted: bool, head: str) -> None:
    path.write_text(json.dumps({"schema": "laiath.epic-tests/v1", "accepted": accepted, "head": head}), encoding="utf-8")


def test_epic() -> None:
    repo = _init_repo()
    for f in ("a.txt", "b.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "files")
    parent = repo / ".laiath" / "tasks" / "no-such-parent"  # never created
    plan = repo / "epic-plan.json"
    _epic_plan(plan, [_epic_sess(1, ["item-a"])], [{"item": "item-a", "kind": "user", "source": "s", "first": "S1/quality"}])
    xcase = _tier_case("X", "tier0", deps=["a.txt"])

    # intermediate child: run item green, deferred item absent from run_items
    meta = _epic_meta_of(1, False, ["item-a"], plan, repo / "tf-int.json", parent)
    task = _epic_task(repo, "e-int", xcase, {"item-a": ["X"]}, meta)
    sm = _epic_build(repo, task)
    expect(sm["epic"]["run_items"] == {"item-a": "unrun"} and sm["gate_clear"] is False,
           f"epic intermediate: unrun run item -> gate_clear false (summary={sm})")
    rc, out, err = _brun(repo, "run", str(task), "X")
    expect(rc == 0 and "X PASS" in out, f"epic intermediate: X PASS (rc={rc}, out={out!r}, err={err!r})")
    sm = _epic_build(repo, task)
    expect(sm["gate_clear"] is True and sm["epic"]["run_items"] == {"item-a": "pass"} and sm["epic"]["final"] is False
           and sm["epic"]["deferred"] == {"item-late": "S9/quality"} and "item-late" not in sm["epic"]["run_items"],
           f"epic intermediate: run item green, deferred absent -> gate_clear true (summary={sm})")

    # a run item whose case fails: item state fail, gate false
    task = _epic_task(repo, "e-fail", _tier_case("F", "tier0", deps=["a.txt"], cmd="exit 1"), {"item-a": ["F"]}, meta)
    _brun(repo, "run", str(task), "F")
    sm = _epic_build(repo, task)
    expect(sm["epic"]["run_items"] == {"item-a": "fail"} and sm["gate_clear"] is False and sm["epic"]["accepted"] is False,
           f"epic intermediate: failing run item -> gate_clear false (summary={sm})")

    # final child, parent absent: self-only selection plus tests_file (fails closed)
    tf = repo / "tf-final.json"
    meta = _epic_meta_of(1, True, ["item-a"], plan, tf, parent)
    task = _epic_task(repo, "e-final", xcase, {"item-a": ["X"]}, meta)
    _brun(repo, "run", str(task), "X")
    head = _epic_head(repo)
    sm = _epic_build(repo, task)
    expect(sm["gate_clear"] is False and sm["epic"]["final"] is True, f"epic final: tests_file missing -> false (summary={sm})")
    _epic_tests_file(tf, False, head)
    expect(_epic_build(repo, task)["gate_clear"] is False, "epic final: tests_file unaccepted at HEAD -> false")
    _epic_tests_file(tf, True, "0" * 40)
    expect(_epic_build(repo, task)["gate_clear"] is False, "epic final: tests_file accepted at a stale head -> false")

    # final_needs_rebuild: stored gate_clear only changes on build
    _epic_tests_file(tf, False, head)
    _epic_build(repo, task)
    _epic_tests_file(tf, True, head)
    stored = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))["summary"]["gate_clear"]
    expect(stored is False, "epic final_needs_rebuild: tests_file written, no rebuild -> stored gate_clear still false")
    expect(_epic_build(repo, task)["gate_clear"] is True, "epic final_needs_rebuild: after build -> true")
    shutil.rmtree(repo, ignore_errors=True)
    print("SUITE epic OK")


def test_epic_drift() -> None:
    repo = _init_repo()
    for f in ("a.txt", "b.txt", "c.txt"):
        (repo / f).write_text("v1\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "A")
    parent = repo / ".laiath" / "tasks" / "epic-parent"
    parent.mkdir(parents=True)
    plan = parent / "epic-plan.json"
    _epic_plan(plan, [_epic_sess(1, ["item-m"]), _epic_sess(2, ["item-a"])],
               [{"item": "item-m", "kind": "user", "source": "s", "first": "S1/quality"}])
    tf = parent / "epic-tests.json"
    h1 = _epic_task(repo, "h1", _tier_case("M", "tier0", kind="heavy", deps=["a.txt"]), {"item-m": ["M"]},
                    _epic_meta_of(1, False, ["item-m"], plan, tf, parent))
    h2 = _epic_task(repo, "h2", _tier_case("X", "tier0", deps=["b.txt"]), {"item-a": ["X"]},
                    _epic_meta_of(2, True, ["item-a"], plan, tf, parent))
    (parent / "epic-sessions.json").write_text(json.dumps({"1": h1.as_posix(), "2": h2.as_posix()}), encoding="utf-8")

    def settle(case_runs: list) -> dict:
        for t, cid in case_runs:
            rc, out, err = _brun(repo, "run", str(t), cid)
            expect(rc == 0 and f"{cid} PASS" in out, f"epic_drift: {cid} PASS (rc={rc}, out={out!r}, err={err!r})")

    settle([(h1, "M"), (h2, "X")])
    head_a = _epic_head(repo)
    _epic_build(repo, h1)
    _epic_tests_file(tf, True, head_a)
    sm = _epic_build(repo, h2)
    expect(sm["gate_clear"] is True, f"epic_drift: all fresh at A, tests_file at A -> true (summary={sm})")

    # commit B edits M's dep: the heavy mandatory case is stale at B
    (repo / "a.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "B")
    head_b = _epic_head(repo)
    _epic_build(repo, h1)
    _epic_tests_file(tf, True, head_b)
    sm = _epic_build(repo, h2)
    expect(sm["gate_clear"] is False, f"epic_drift: dep edited at B, M not re-run -> false (summary={sm})")
    settle([(h1, "M")])
    _epic_build(repo, h1)
    sm = _epic_build(repo, h2)
    expect(sm["gate_clear"] is True, f"epic_drift: M PASS at B, tests_file at B -> true (summary={sm})")

    # a holder status older than HEAD selects all its mapped cases
    (repo / "c.txt").write_text("v2\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "C")
    head_c = _epic_head(repo)
    _epic_tests_file(tf, True, head_c)
    sm = _epic_build(repo, h2)  # h1's validation-status.json still says head B, every case fresh PASS
    expect(sm["gate_clear"] is False, f"epic_drift: holder status at B, HEAD C -> false (summary={sm})")
    _epic_build(repo, h1)
    sm = _epic_build(repo, h2)
    expect(sm["gate_clear"] is True, f"epic_drift: holder rebuilt at C -> true (summary={sm})")
    shutil.rmtree(repo, ignore_errors=True)
    print("SUITE epic_drift OK")


def test_lite() -> None:
    """Lite finish (plan.md C5) and the lite per-case cap. Termination: every case cmd is `exit 0` (no loop, no spawn)."""
    vs = _vs_module()

    def lite_status(types: str, meta_type: str) -> dict:
        repo = _init_repo()
        task = repo / ".laiath" / "tasks" / "lite-task"
        _testset_with_cases(task, _CASE_WITH_CMD_TMPL.format(cid="A", cmd="exit 0", evidence=""))
        ts = task / "validation-testset.yaml"
        ts.write_text(ts.read_text(encoding="utf-8").replace("task_type: [MAINT]", f"task_type: {types}" + ("\ntime_cap: {case_min: 5, total_min: 10}" if types in ("[FL]", "[DL]") else "")), encoding="utf-8")
        (task / "task.json").write_text(json.dumps({"meta": {"task_type": meta_type}}), encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "lite fixture")
        _brun(repo, "run", str(task), "A")
        _brun(repo, "run", str(task), "A")  # a smoke case may need a second fresh pass
        return _int_status(repo, task)

    sm = lite_status("[FL]", "feature-lite")
    expect(sm.get("lite") == "FL" and sm["gate_ready"] is True and sm["gate_clear"] is True,
           f"lite: FL tier0 PASS, no repo-ult -> gate_clear true (summary={sm})")
    sm = lite_status("[DL]", "debug")
    expect(sm.get("lite") == "DL" and sm["gate_ready"] is True and sm["gate_clear"] is True,
           f"lite: DL tier0 PASS, no repo-ult -> gate_clear true (summary={sm})")
    sm = lite_status("[BF]", "bugfix")
    expect(sm.get("lite") is None and sm["gate_clear"] is (sm["gate_ready"] and vs.repo_ult.REPO_ULT_SKIPPED),
           f"lite: non-lite BF, no repo-ult -> gate_clear follows REPO_ULT_SKIPPED (summary={sm})")
    sm = lite_status("[FL]", "feature-enable")
    expect(sm["gate_clear"] is (sm["gate_ready"] and vs.repo_ult.REPO_ULT_SKIPPED),
           f"lite: [FL] on a feature-enable task, no repo-ult -> gate_clear follows REPO_ULT_SKIPPED (summary={sm})")

    expect(vs._default_cap_s({}, None, 5) == (300.0, "lite time_cap.case_min=5"), "lite: case_min=5 -> 300 s")
    expect(vs._default_cap_s({}, 12.0, 5) == (12.0, "caller --timeout"), "lite: explicit_s wins")
    expect(vs._default_cap_s({"est_min": 1}, None, None) == vs._default_cap_s({"est_min": 1}, None),
           "lite: None lite_case_min keeps the est_min formula")
    expect(vs._default_cap_s({}, None, None) == (None, "no-est_min"), "lite: no est_min, no case_min -> uncapped")
    print("SUITE lite OK")


def test_remote_guard() -> None:
    """Stale-binary guard consumers (R4 R5 R6 R21 R31): a fake remote wrapper is a local script (not the word
    `local`), so the remote branches of cmd_run / cmd_probe run without ssh. Nothing here loops or spawns more
    than the one-shot scripts below."""
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "rg-task"
    scripts = repo / "scripts"
    scripts.mkdir()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    other = "0" * 40
    stampf = (repo / "stamp.txt").as_posix()
    flag = (repo / "after-flag").as_posix()
    marker = (repo / "ran-marker").as_posix()
    shipf = (repo / ".synced_ship").as_posix()  # next to stamp.txt: the id file the guard reads (RT-10)
    py = Path(PY).as_posix()

    forward = _write_script(scripts / "forward.sh", '#!/bin/bash\neval "$1"\n')
    # exits 255 for the stamp-read command once the flag file exists (an ssh drop after the case)
    drop_after = _write_script(
        scripts / "drop_after.sh",
        '#!/bin/bash\n'
        'case "$1" in *STAMP-MISSING*) [ -e "$LAIATH_TEST_FLAG" ] && exit 255;; esac\n'
        'eval "$1"\n',
    )
    skew_box = _write_script(
        scripts / "skew_box.sh",
        '#!/bin/bash\n'
        'case "$1" in date*) "$LAIATH_TEST_PY" -c "import time; print(time.time() + 120)";; *) eval "$1";; esac\n',
    )
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync_stamp = _write_script(
        scripts / "sync_stamp.sh",
        '#!/bin/bash\necho "SYNCED $LAIATH_TEST_SHA"\necho "STAMP $LAIATH_TEST_STAMP"\n',
    )
    sync_nostamp = _write_script(scripts / "sync_nostamp.sh", '#!/bin/bash\necho "SYNCED $LAIATH_TEST_SHA"\n')

    cases = (
        _GPU_CASE_TMPL.format(cid="RG1", cmd=f"touch {marker}; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG2", cmd=f"echo {other} > {stampf}; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(
            cid="RG3", cmd="echo ssh: connect to host box port 22: Connection refused; exit 255", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG4", cmd="echo hi; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG5", cmd="echo test result: FAILED. 0 passed; exit 255", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG6", cmd=f"touch {flag}; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG7", cmd=f"echo b > {shipf}; exit 0", evidence="")
        + _GPU_CASE_TMPL.format(cid="RG8", cmd=f"echo {head} > {stampf}; echo a > {shipf}; exit 0", evidence="")
    )
    _testset_with_cases(task, cases)
    base_env = {"LAIATH_GPU_MACHINE": "testgpu", "LAIATH_GPU_PROBE": probe_ok, "LAIATH_TEST_SHA": head,
                "LAIATH_TEST_STAMP": stampf, "LAIATH_TEST_FLAG": flag, "LAIATH_TEST_PY": py}

    def last_run() -> dict:
        return [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()][-1]

    # 1. stamp file holds another sha before the run -> remote-stale, the case never runs
    Path(stampf).write_text(other + "\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "RG1",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_SYNC": sync_stamp})
    rec = last_run()
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "remote-stale"
           and not Path(marker).exists(), f"remote_guard: stamp mismatch rec (got: {rec}, err={err!r})")
    sync_logs = list((task / "runs").glob("RG1-*-sync.log"))
    expect(bool(sync_logs) and "STAMP-CHECK before mismatch" in sync_logs[-1].read_text(encoding="utf-8"),
           "remote_guard: stamp mismatch before run logs STAMP-CHECK before mismatch")
    print("remote_guard: stamp mismatch before run -> INCONCLUSIVE remote-stale ok")

    # 2. the case rewrites the stamp and exits 0 -> stamp-changed, not PASS
    Path(stampf).write_text(head + "\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "RG2",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_SYNC": sync_stamp})
    rec = last_run()
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "stamp-changed",
           f"remote_guard: stamp changed rec (got: {rec}, err={err!r})")
    print("remote_guard: stamp changed during run -> INCONCLUSIVE stamp-changed ok")

    # 2b. re-shipped during the run (same sha, new id) -> stamp-changed; the log holds both ids
    def run_logs(cid: str) -> str:
        return "".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted((task / "runs").glob(f"{cid}-*.log")))

    Path(stampf).write_text(head + "\n", encoding="utf-8")
    Path(shipf).write_text("a\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "RG7",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_SYNC": sync_stamp})
    rec = last_run()
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "stamp-changed"
           and "ship_want=a ship_got=b" in run_logs("RG7"),
           f"remote_guard: stamp re-shipped X->Y->X rec (got: {rec}, err={err!r})")
    print("remote_guard: stamp re-shipped X->Y->X during run -> INCONCLUSIVE stamp-changed ok")

    # 2c. no-op re-ship (same sha, same id) -> PASS
    Path(stampf).write_text(head + "\n", encoding="utf-8")
    Path(shipf).write_text("a\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "RG8",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_SYNC": sync_stamp})
    rec = last_run()
    expect(rec["outcome"] == "PASS", f"remote_guard: no-op re-ship rec (got: {rec}, err={err!r})")
    Path(shipf).unlink(missing_ok=True)
    print("remote_guard: no-op re-ship during run -> PASS ok")

    # 3. remote exit 255 with an ssh transport line -> infra-interrupted; exec=local keeps FAIL
    rc, out, err = _run(repo, "run", str(task), "RG3", env_extra={**base_env, "LAIATH_GPU_EXEC": forward})
    rec = last_run()
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "infra-interrupted",
           f"remote_guard: remote 255 rec (got: {rec}, err={err!r})")
    rc, out, err = _run(repo, "run", str(task), "RG3", env_extra={**base_env, "LAIATH_GPU_EXEC": "local"})
    rec = last_run()
    expect(rec["outcome"] == "FAIL", f"remote_guard: exec=local 255 stays FAIL (got: {rec}, err={err!r})")
    print("remote_guard: remote exit 255 -> INCONCLUSIVE infra-interrupted ok")

    # 4. hook without a STAMP line -> skipped (stdout + stderr warning + record evidence), the case runs
    rc, out, err = _run(repo, "run", str(task), "RG4",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": forward, "LAIATH_GPU_SYNC": sync_nostamp})
    rec = last_run()
    expect("STAMP-CHECK skipped" in out and "WARNING: STAMP-CHECK skipped" in err
           and (rec.get("evidence") or {}).get("stamp_check") == "skipped" and rec["outcome"] == "PASS",
           f"remote_guard: no STAMP rec (got: {rec}, out={out!r}, err={err!r})")
    print("remote_guard: no STAMP line -> STAMP-CHECK skipped, case runs ok")

    # 5. 255 with a real failure signature stays FAIL; the after-check exec dropping (255) is infra-interrupted
    rc, out, err = _run(repo, "run", str(task), "RG5", env_extra={**base_env, "LAIATH_GPU_EXEC": forward})
    rec = last_run()
    expect(rec["outcome"] == "FAIL", f"remote_guard: real failure 255 stays FAIL (got: {rec}, err={err!r})")
    Path(stampf).write_text(head + "\n", encoding="utf-8")
    rc, out, err = _run(repo, "run", str(task), "RG6",
                        env_extra={**base_env, "LAIATH_GPU_EXEC": drop_after, "LAIATH_GPU_SYNC": sync_stamp})
    rec = last_run()
    expect(rec["outcome"] == "INCONCLUSIVE" and rec.get("inconclusive_reason") == "infra-interrupted",
           f"remote_guard: after-check 255 rec (got: {rec}, err={err!r})")
    print("remote_guard: remote exit 255 with real failure -> FAIL ok")

    # 6. probe: skew line + report entry for a remote wrapper; exec=local prints none; checks/exit unchanged
    prepo = _init_repo()
    ptask = prepo / ".laiath" / "tasks" / "rg-probe"
    _testset_with_cases(ptask, _no_skip(_GPU_CASE_TMPL.format(cid="P1", cmd="echo hi", evidence="")))
    rc_l, out_l, _e = _run(prepo, "probe", str(ptask), env_extra={"LAIATH_GPU_EXEC": "local"})
    checks_l = json.loads((ptask / "probe.json").read_text(encoding="utf-8"))["checks"]
    rc_r, out_r, err_r = _run(prepo, "probe", str(ptask), env_extra={"LAIATH_GPU_EXEC": skew_box, "LAIATH_TEST_PY": py})
    prec = json.loads((ptask / "probe.json").read_text(encoding="utf-8"))
    skew_items = [r for r in prec["report"] if r["check"] == "clock-skew"]
    expect("CLOCK-SKEW warn" in out_r and "CLOCK-SKEW" not in out_l and len(skew_items) == 1
           and skew_items[0]["ok"] is False and not any(c["check"] == "clock-skew" for c in prec["checks"])
           and [c["check"] for c in prec["checks"]] == [c["check"] for c in checks_l],
           f"remote_guard: probe skew (rc_l={rc_l}, rc_r={rc_r}, out={out_r!r}, err={err_r!r})")
    print("remote_guard: probe prints CLOCK-SKEW for a remote wrapper ok")

    test_remote_guard_detach()
    test_remote_detach_posix_cwd()


def test_remote_detach_posix_cwd() -> None:
    """V16 (2026-12-14): the detach command runs in Git Bash; a leading-slash `--cwd` of the remote tree must reach
    remote_job.py unchanged (MSYS path conversion turned it into `C:/.../git/home/...`). The command's remote_job.py
    path is swapped for a script that prints its argv; one-shot, no loop."""
    vs = _vs_module()
    d = Path(_mkdtemp(prefix="vs-detach-cwd-"))
    try:
        argv_py = d / "argv.py"
        argv_py.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
        plan = vs._remote_detach_plan("ssh usr@box", None, ". /mnt/x/env.sh && echo hi", {"cost": "heavy"},
                                      "export LAIATH_VALIDATION_ROLE=head; ", "cd '/home/user/laiath-mc' && echo hi",
                                      "/home/user/laiath-mc", "tag1", "VX", 600, True)
        expect(plan is not None, "remote_detach_posix_cwd: detach plan built")
        rj = shlex.quote((SCRIPT.parent / "remote_job.py").resolve().as_posix())
        cmd = plan[0].replace(rj, shlex.quote(argv_py.as_posix()), 1)
        p = subprocess.run([shutil.which("bash") or "bash", "-c", cmd], capture_output=True, text=True)
        got = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else []
        expect("--cwd" in got and got[got.index("--cwd") + 1] == "/home/user/laiath-mc",
               f"remote_detach_posix_cwd: argv={got} rc={p.returncode} err={p.stderr!r}")
        print("remote_guard: detach --cwd keeps a POSIX remote path ok")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_remote_guard_detach() -> None:
    """WP2c: a heavy remote case runs as a detached `remote_job.py run`. The fake box is a local script that runs
    its argument with FAKE_BOX=1 in its own root dir; jobs live in a temp job root. Termination: every case body
    is a one-shot command or a `sleep` of at most 60 s (the deadline row kills its job; the finally kills the body
    pid); nothing here loops or respawns."""
    vs = _vs_module()
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "rg-detach"
    scripts = repo / "scripts"
    scripts.mkdir()
    box = repo / "box"
    box.mkdir()
    jobs = repo / "jobs"
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    stampf = (repo / "stamp.txt").as_posix()
    Path(stampf).write_text(head + "\n", encoding="utf-8")
    boxp = box.as_posix()
    mark = {n: (repo / f"mark-{n}").as_posix() for n in ("HD1", "HD7", "HD8")}

    fakebox = _write_script(scripts / "fakebox.sh", '#!/bin/bash\ncd "$FAKE_BOX_ROOT" && FAKE_BOX=1 bash -c "$1"\n')
    # the container wrapper shape: `remote_test.py --container <cmd>` (a stand-in script named remote_test.py)
    (scripts / "remote_test.py").write_text(
        '#!/bin/bash\ncd "$FAKE_BOX_ROOT" && FAKE_BOX=1 bash -c "$2"\n', encoding="utf-8")
    container_wrap = f"bash {(scripts / 'remote_test.py').as_posix()} --container"
    probe_ok = _write_script(scripts / "probe_ok.sh", "#!/bin/bash\necho level_zero:gpu:0:fakeDevice\n")
    sync_exec = _write_script(
        scripts / "sync_exec.sh",
        '#!/bin/bash\necho "SYNCED $LAIATH_TEST_SHA"\necho "STAMP $LAIATH_TEST_STAMP"\n'
        'echo "EXEC cd \'$FAKE_BOX_ROOT\' && $LAIATH_CASE_CMD"\n',
    )
    sync_noexec = _write_script(
        scripts / "sync_noexec.sh", '#!/bin/bash\necho "SYNCED $LAIATH_TEST_SHA"\necho "STAMP $LAIATH_TEST_STAMP"\n')

    def heavy(cid: str, cmd: str) -> str:
        return _GPU_CASE_TMPL.format(cid=cid, cmd=cmd, evidence="").replace(
            "    est_min: 1\n", "    est_min: 1\n    cost: heavy\n")

    cmd1 = f"echo ${{FAKE_BOX:-local}} > {mark['HD1']}; echo hd1-line; exit 0"
    cmd2 = "sleep 3; echo hd2-late; exit 0"
    cmd3 = "echo $$ > bodypid; exec sleep 60"
    cases = (
        heavy("HD1", cmd1) + heavy("HD2", cmd2) + heavy("HD3", cmd3) + heavy("HD4", "exit 124")
        + heavy("HD5", "host-helper nosuch -- echo hi") + heavy("HD6", "echo hd6; exit 0")
        + heavy("HD5b", "host-helper nosuch -- echo hi")
        + _GPU_CASE_TMPL.format(cid="HD7", cmd=f"echo ${{FAKE_BOX:-local}} > {mark['HD7']}; exit 0", evidence="")
        + heavy("HD8", f"echo ${{FAKE_BOX:-local}} > {mark['HD8']}; exit 0")
    )
    _testset_with_cases(task, cases)
    env = {"LAIATH_GPU_MACHINE": "testgpu", "LAIATH_GPU_PROBE": probe_ok, "LAIATH_TEST_SHA": head,
           "LAIATH_TEST_STAMP": stampf, "LAIATH_GPU_EXEC": fakebox, "LAIATH_GPU_SYNC": sync_exec,
           "FAKE_BOX_ROOT": boxp, "LAIATH_REMOTE_JOB_ROOT": jobs.as_posix(),
           "LAIATH_REMOTE_JOB_BACKEND": "nohup", "LAIATH_REMOTE_JOB_POLL_S": "0.2"}
    role = "export LAIATH_VALIDATION_ROLE=head; "

    def exec_of(cmd: str) -> str:  # one-line cmd: the sync EXEC line verbatim (`_sync_exec_override`, cc9d9368e)
        return f"cd '{boxp}' && {cmd}"

    def key_of(cmd: str) -> str:
        return hashlib.sha256(f"{boxp}\n{role}\n{exec_of(cmd)}".encode("utf-8")).hexdigest()  # WP2c key

    def last_run() -> dict:
        return [json.loads(l) for l in (task / "validation-runs.jsonl").read_text(encoding="utf-8").splitlines()][-1]

    def case_log(cid: str) -> str:
        logs = sorted((task / "runs").glob(f"{cid}-*.log"))
        return logs[-1].read_text(encoding="utf-8", errors="replace") if logs else ""

    # (a) detached run: job dir vs-<case>-<key12>, job.sh is the one-string command, ran on the fake box, outcome = job rc
    rc, out, err = _run(repo, "run", str(task), "HD1", env_extra=env)
    rec = last_run()
    jid = f"vs-HD1-{key_of(cmd1)[:12]}"
    jobsh = (jobs / jid / "job.sh").read_text(encoding="utf-8") if (jobs / jid / "job.sh").exists() else ""
    m_tag = re.search(r"LAIATH_CASE_TAG=(\S+);", jobsh)
    want_sh = vs._gpu_inner_cmd(fakebox, m_tag.group(1), role, exec_of(cmd1)) + "\n" if m_tag else None
    expect(rec["outcome"] == "PASS" and f"REMOTE-DETACH id={jid} deadline_s=" in out and jobsh == want_sh
           and Path(mark["HD1"]).read_text(encoding="utf-8").strip() == "1" and "hd1-line" in case_log("HD1")
           and "REMOTE-JOB done" in case_log("HD1"),
           f"remote_guard: detach (a) rec={rec} out={out!r} err={err!r} jobsh={jobsh!r}")

    # (b) the job is already running with the same key: a re-run attaches (the per-run tag is outside the key)
    k2 = key_of(cmd2)
    jid2 = f"vs-HD2-{k2[:12]}"
    jenv = {**os.environ, **env}
    started = subprocess.run(
        [PY, str(SCRIPT.parent / "remote_job.py"), "start", "--exec", fakebox, "--id", jid2, "--key", k2,
         "--cwd", boxp, "--", cmd2], capture_output=True, text=True, env=jenv)
    expect(started.returncode == 0, f"remote_guard: detach (b) pre-start {started.stdout!r} {started.stderr!r}")
    rc, out, err = _run(repo, "run", str(task), "HD2", env_extra=env)
    rec = last_run()
    expect(rec["outcome"] == "PASS" and "REMOTE-JOB attached" in case_log("HD2") and "hd2-late" in case_log("HD2"),
           f"remote_guard: detach (b) rec={rec} out={out!r} err={err!r}")

    # (c) deadline: --timeout 30, T_call 1 s -> D = 30 - 22 = 8 s; the 60 s body is stopped
    jid3 = f"vs-HD3-{key_of(cmd3)[:12]}"
    try:
        rc, out, err = _run(repo, "run", str(task), "HD3", "--timeout", "30",
                            env_extra={**env, "LAIATH_REMOTE_JOB_CALL_TIMEOUT_S": "1"})
        rec = last_run()
        pidf = jobs / jid3 / "pid"
        alive = subprocess.run(["bash", "-c", f"kill -0 {pidf.read_text().strip()}"],
                               capture_output=True).returncode == 0 if pidf.exists() else None
        expect(rec["outcome"] == "INCONCLUSIVE"
               and rec.get("inconclusive_reason") == "timeout-no-stuck-evidence:remote-deadline"
               and f"REMOTE-DETACH id={jid3} deadline_s=8" in out and alive is False
               and f"REMOTE-JOB deadline id={jid3} " in case_log("HD3"),
               f"remote_guard: detach (c) rec={rec} alive={alive} out={out!r} err={err!r}")
    finally:
        bp = box / "bodypid"
        if bp.exists():
            subprocess.run(["bash", "-c", f"kill -KILL {bp.read_text().strip()} 2>/dev/null; true"],
                           capture_output=True)

    # (d) a job whose own rc is 124 prints no deadline line: FAIL
    rc, out, err = _run(repo, "run", str(task), "HD4", env_extra=env)
    rec = last_run()
    expect(rec["outcome"] == "FAIL" and "REMOTE-JOB deadline" not in case_log("HD4"),
           f"remote_guard: detach (d) rec={rec} out={out!r} err={err!r}")

    # (e) foreground: host-helper prefix, container exec wrapper, non-heavy case, LAIATH_REMOTE_DETACH=0
    rc, out, err = _run(repo, "run", str(task), "HD5", env_extra={**env, "LAIATH_GPU_SYNC": sync_noexec})
    expect("REMOTE-DETACH skipped reason=host-helper" in out and "REMOTE-DETACH id=" not in out
           and "REMOTE-JOB" not in case_log("HD5"), f"remote_guard: detach (e) host-helper out={out!r} err={err!r}")
    # HD5b: the realistic hook prints `EXEC cd '<dir>' && <cmd>`; the skip must still see the case's own prefix
    # (the old test on the hook's EXEC line never matched and detached).
    rc, out, err = _run(repo, "run", str(task), "HD5b", env_extra=env)
    expect("REMOTE-DETACH skipped reason=host-helper" in out and "REMOTE-DETACH id=" not in out
           and "REMOTE-JOB" not in case_log("HD5b"),
           f"remote_guard: detach (e) host-helper behind EXEC cd out={out!r} err={err!r}")
    rc, out, err = _run(repo, "run", str(task), "HD6", env_extra={**env, "LAIATH_GPU_EXEC": container_wrap})
    expect("REMOTE-DETACH skipped reason=container" in out and "REMOTE-DETACH id=" not in out
           and "REMOTE-JOB" not in case_log("HD6"), f"remote_guard: detach (e) container out={out!r} err={err!r}")
    rc, out, err = _run(repo, "run", str(task), "HD7", env_extra=env)
    expect(last_run()["outcome"] == "PASS" and "REMOTE-DETACH" not in out and "REMOTE-JOB" not in case_log("HD7"),
           f"remote_guard: detach (e) non-heavy out={out!r} err={err!r}")
    rc, out, err = _run(repo, "run", str(task), "HD8", env_extra={**env, "LAIATH_REMOTE_DETACH": "0"})
    expect(last_run()["outcome"] == "PASS" and "REMOTE-DETACH" not in out and "REMOTE-JOB" not in case_log("HD8"),
           f"remote_guard: detach (e) opt-out out={out!r} err={err!r}")
    print("remote_guard: heavy remote case runs detached; rerun attaches ok")


_ALL_SUITES = [
    "remote_guard",
    "never-ran",
    "epic", "epic_drift", "lite",
    "required", "run", "gpu", "machine", "passthrough", "perf", "newpid", "lintcli",
    "after", "metric", "argv", "echo", "summary", "infra",
    "crlf", "promote_order", "promote_history", "tier", "probe", "probe_refusal", "at_base", "at_base_perf_session", "at_base_path", "integrity", "hook_errors", "wp3",
    "redteam", "run-refusal", "protected-lock", "fingerprint", "fingerprint-rs", "fingerprint-cpp",
    "fingerprint-gpu", "pending-carry", "driver-hash", "driver-arm", "stale-skip", "passes", "target_down", "key-pending", "key-review",
    "knob-twin", "redteam-complete", "redteam-reviewed", "host_rebooted", "test-pins", "single-fix-context", "path-carry", "dep-carry", "driver-key",
    "snapshot-tree", "heavy-last", "host-helper", "tiers", "cotenant-reap", "at-base-inline",
    "probe-py", "ra-record", "ra-verify", "capture-timeout", "capture-remote", "capture-devlost", "capture-signal",
    "autoinstall-harness",
    "build-profile",
    "liveness-stub", "liveness-remote", "liveness-cap", "machine-watch",
    "cap-default", "unstarted-wp", "prep-tier", "prep-oneshot", "tier0-red-wp", "wp-ledger",
    "remote-export", "capture-reason", "exec-raw", "moment-extract", "self-skip", "task-base", "wait-cap",
    "pr-review-tree", "run-confirm", "pr-run-env", "pr-integrity", "pr-sync-real", "pr-status",
    "ship-task-rel",
]
# Need real tools (rustc, cdb/gdb) or a platform: accepted by name, never in the default list.
_OPT_IN_SUITES = ["capture-live", "crash-sidelog", "capture-remote-live", "liveness-live",
                  "liveness-remote-live", "liveness-cap-live", "machine-watch-live", "autoinstall-harness-live", "autoinstall-harness-job"]


def test_ship_task_rel() -> None:
    """LAIATH_TASK_DIR for a sync: a main-checkout task dir driven from a linked worktree ships the worktree mirror."""
    sys.path.insert(0, str(SCRIPT.parent))
    import validation_status as vs  # noqa: E402
    base = Path(_mkdtemp(prefix="shiprel-"))
    wt, main_root = base / "wt", base / "main"
    for r in (wt, main_root):
        (r / ".laiath" / "tasks" / "t1" / "scenarios").mkdir(parents=True)
    expect(vs._ship_task_rel(wt / ".laiath" / "tasks" / "t1", wt) == ".laiath/tasks/t1", "ship-rel: in-root task dir")
    expect(vs._ship_task_rel(main_root / ".laiath" / "tasks" / "t1", wt) == ".laiath/tasks/t1",
           "ship-rel: main-checkout task dir maps to the worktree mirror")
    expect(vs._rel_task_dir(main_root / ".laiath" / "tasks" / "t1", wt) == "",
           "ship-rel: _rel_task_dir (pr-review trust check) unchanged")
    (main_root / ".laiath" / "tasks" / "t2").mkdir()
    expect(vs._ship_task_rel(main_root / ".laiath" / "tasks" / "t2", wt) == "", "ship-rel: no mirror -> empty")
    # FIX4: the mirror ships only when every driver file the key hashes is byte-identical there.
    import io
    from contextlib import redirect_stderr
    mt = main_root / ".laiath" / "tasks" / "t1"
    wtt = wt / ".laiath" / "tasks" / "t1"
    (mt / "validation-testset.yaml").write_text(
        'cases:\n  - id: A\n    tier: tier0\n    run:\n      cmd: "bash .laiath/tasks/t1/scenarios/a.sh"\n'
        '    drivers: ["scenarios/a.sh"]\n', encoding="utf-8")
    (mt / "scenarios" / "a.sh").write_text("echo main\n", encoding="utf-8")
    (wtt / "scenarios" / "a.sh").write_text("echo main\n", encoding="utf-8")
    (mt / "runs").mkdir(exist_ok=True)
    (mt / "runs" / "x.log").write_text("main-only\n", encoding="utf-8")  # outside the driver key: not compared
    tset = vs._load_testset(mt)
    expect("scenarios/a.sh" in vs._driver_files(tset["cases"][0], mt), "ship-rel: fixture driver is in the key")

    def _chk(task: Path) -> tuple[str, str, str]:
        buf = io.StringIO()
        with redirect_stderr(buf):
            rel, why = vs._ship_task_check(task, wt)
        return rel, why, buf.getvalue()

    rel, why, _e = _chk(mt)
    expect(rel == ".laiath/tasks/t1" and not why, "ship-rel: identical mirror ships")
    (wtt / "scenarios" / "a.sh").write_text("echo wt\n", encoding="utf-8")
    rel, why, err = _chk(mt)
    expect(rel == "" and why == "validation_status: REFUSED task-dir-mirror-stale scenarios/a.sh"
           and why in err, "ship-rel: one driver byte differs -> REFUSED naming it")
    expect(vs._ship_task_rel(mt, wt) == "", "ship-rel: _ship_task_rel empty on a stale mirror")
    (wtt / "scenarios" / "a.sh").unlink()
    rel, why, _e = _chk(mt)
    expect(rel == "" and "task-dir-mirror-stale scenarios/a.sh" in why, "ship-rel: driver missing in mirror -> refused")
    rel, why, _e = _chk(main_root / ".laiath" / "tasks" / "t2")
    expect(rel == "" and why.startswith("TASK-DIR-NOT-SHIPPED ") and why.endswith("no mirror"),
           "ship-rel: no mirror -> TASK-DIR-NOT-SHIPPED refusal")
    expect(vs._ship_task_check(wtt, wt) == (".laiath/tasks/t1", ""), "ship-rel: in-root unchanged")
    # A linked worktree whose `.laiath/tasks` is a symlink to the main checkout's task store ships the task dir by
    # its repo-relative path, whether named through the link or by the main-checkout path.
    lwt = base / "linked"
    (lwt / ".laiath").mkdir(parents=True)
    try:
        os.symlink(main_root / ".laiath" / "tasks", lwt / ".laiath" / "tasks", target_is_directory=True)
    except OSError as e:
        print(f"ship-rel: symlinked-tasks case skipped (no symlink support: {e})")
        return
    for task in (lwt / ".laiath" / "tasks" / "t2", main_root / ".laiath" / "tasks" / "t2"):
        rel, why = vs._ship_task_check(task, lwt)
        expect(rel == ".laiath/tasks/t2" and why == "", f"ship-rel: symlinked tasks dir ships {task} (got {rel!r} {why!r})")


def main() -> None:
    skip = [n for a in sys.argv[1:] if a.startswith("--skip=") for n in a[len("--skip="):].split(",") if n]
    suites = [a[5:] if a.startswith("test_") and a[5:] in _ALL_SUITES else a
              for a in sys.argv[1:] if not a.startswith("-")] or [n for n in _ALL_SUITES if n not in skip]
    unknown = [n for n in suites if n not in _ALL_SUITES + _OPT_IN_SUITES]
    if unknown:
        print(f"UNKNOWN SUITES: {' '.join(unknown)}")
        sys.exit(2)
    if "autoinstall-harness-live" in suites:  # refuse before any other suite runs
        why = _ai_live_refusal()
        if why:
            print(f"REFUSED: autoinstall-harness-live: {why}")
            sys.exit(3)
    if "autoinstall-harness-job" in suites:  # same: refuse before any other suite runs
        why = _ai_job_refusal()
        if why:
            print(f"REFUSED: autoinstall-harness-job: {why}")
            sys.exit(3)
    if skip:
        print(f"SKIPPED SUITES: {','.join(skip)}")
    if "never-ran" in suites:
        test_never_ran()
    if "epic" in suites:
        test_epic()
    if "epic_drift" in suites:
        test_epic_drift()
    if "lite" in suites:
        test_lite()
    if "required" in suites:
        test_required()
    if "run" in suites:
        test_run()
    if "gpu" in suites:
        test_gpu()
    if "machine" in suites:
        test_machine()
    if "passthrough" in suites:
        test_passthrough()
    if "perf" in suites:
        test_perf()
    if "newpid" in suites:
        test_newpid()
    if "lintcli" in suites:
        test_lintcli()
    if "after" in suites:
        test_after()
    if "metric" in suites:
        test_metric()
    if "argv" in suites:
        test_argv()
    if "echo" in suites:
        test_echo()
    if "summary" in suites:
        test_summary()
    if "infra" in suites:
        test_infra()
    if "crlf" in suites:
        test_crlf()
    if "unstarted-wp" in suites:
        test_unstarted_wp()
    if "prep-tier" in suites:
        test_prep_tier()
    if "prep-oneshot" in suites:
        test_prep_oneshot()
    if "tier0-red-wp" in suites:
        test_tier0_red_wp()
    if "wp-ledger" in suites:
        test_wp_ledger()
    if "promote_order" in suites:
        test_promote_order()
    if "promote_history" in suites:
        test_promote_history()
    if "tier" in suites:
        test_tier()
    if "probe" in suites:
        test_probe()
    if "ship-task-rel" in suites:
        test_ship_task_rel()
    if "probe-py" in suites:
        test_probe_py()
    if "ra-record" in suites:
        test_ra_record()
    if "ra-verify" in suites:
        test_ra_verify()
    if "probe_refusal" in suites:
        test_probe_refusal()
    if "at_base" in suites:
        test_at_base()
    if "at_base_perf_session" in suites:
        test_at_base_perf_session()
    if "at_base_path" in suites:
        test_at_base_path()
    if "integrity" in suites:
        test_integrity()
    if "hook_errors" in suites:
        test_hook_errors()
    if "wp3" in suites:
        test_wp3_deferral()
        test_heavy_deferral_and_driver_inconclusive()
        test_snapshot_racy_index()
        test_wp3_smoke_second_pass()
        test_wp3_at_base_tree()
        test_at_base_exec_env()
        test_wp3_probe_gguf()
        test_wp3_replay()
        test_run_share()

    if "redteam" in suites:
        test_redteam()
    if "run-refusal" in suites:
        test_run_refusal()
    if "protected-lock" in suites:
        test_protected_lock()

    if "fingerprint" in suites:
        test_fingerprint()
    if "fingerprint-rs" in suites:
        test_fingerprint_rs()
    if "fingerprint-cpp" in suites:
        test_fingerprint_cpp()
    if "fingerprint-gpu" in suites:
        test_fingerprint_gpu()
    if "pending-carry" in suites:
        test_pending_carry()
    if "driver-hash" in suites:
        test_driver_hash()
    if "driver-arm" in suites:
        test_driver_arm()
    if "driver-key" in suites:
        test_driver_key()
    if "test-pins" in suites:
        test_test_pins()
    if "stale-skip" in suites:
        test_stale_skip()
    if "single-fix-context" in suites:
        test_single_fix_context()
    if "passes" in suites:
        test_passes()
    if "target_down" in suites:
        test_target_down()
    if "key-pending" in suites:
        test_key_pending()
    if "key-review" in suites:
        test_key_review()
    if "knob-twin" in suites:
        test_knob_twin()
    if "redteam-complete" in suites:
        test_redteam_complete()
    if "redteam-reviewed" in suites:
        test_redteam_verify_fails_on_unreviewed_level2_addition()
    if "host_rebooted" in suites:
        test_host_rebooted()
    if "path-carry" in suites:
        test_path_carry()
    if "dep-carry" in suites:
        test_dep_carry()
    if "snapshot-tree" in suites:
        test_snapshot_tree()
    if "heavy-last" in suites:
        test_heavy_last()
    if "host-helper" in suites:
        test_host_helper()
    if "tiers" in suites:
        test_tiers()
    if "cotenant-reap" in suites:
        test_cotenant_reap()
    if "at-base-inline" in suites:
        test_at_base_inline()
    if "capture-timeout" in suites:
        test_capture_timeout()
    if "capture-remote" in suites:
        test_capture_remote()
    if "capture-devlost" in suites:
        test_capture_devlost()
    if "capture-signal" in suites:
        test_capture_signal()
    if "build-profile" in suites:
        test_build_profile()
    if "capture-live" in suites:
        test_capture_live()
    if "crash-sidelog" in suites:
        test_crash_sidelog()
    if "capture-remote-live" in suites:
        test_capture_remote_live()
    if "autoinstall-harness" in suites:
        test_autoinstall_harness()
    if "autoinstall-harness-live" in suites:
        test_autoinstall_harness_live()
    if "autoinstall-harness-job" in suites:
        test_autoinstall_harness_job()
    if "cap-default" in suites:
        test_cap_default()
    if "liveness-stub" in suites:
        test_liveness_stub()
    if "liveness-live" in suites:
        test_liveness_live()
    if "liveness-remote" in suites:
        test_liveness_remote()
    if "liveness-cap" in suites:
        test_liveness_cap()
    if "machine-watch" in suites:
        test_machine_watch()
    if "liveness-remote-live" in suites:
        test_liveness_remote_live()
    if "liveness-cap-live" in suites:
        test_liveness_cap_live()
    if "machine-watch-live" in suites:
        test_machine_watch_live()
    if "remote-export" in suites:
        test_remote_export()
    if "capture-reason" in suites:
        test_capture_reason()
    if "exec-raw" in suites:
        test_exec_raw()
    if "moment-extract" in suites:
        test_moment_extract()
    if "self-skip" in suites:
        test_self_skip()
    if "task-base" in suites:
        test_task_base()
    if "wait-cap" in suites:
        test_wait_cap()
    if "pr-review-tree" in suites:
        test_pr_review_tree()
    if "run-confirm" in suites:
        test_run_confirm()
    if "pr-run-env" in suites:
        test_pr_run_env()
    if "pr-integrity" in suites:
        test_pr_integrity()
    if "pr-sync-real" in suites:
        test_pr_sync_real()
    if "pr-status" in suites:
        test_pr_status()
    if "remote_guard" in suites:
        test_remote_guard()

    print(f"ALL SUITES OK: {' '.join(suites)}")


if __name__ == "__main__":
    main()
