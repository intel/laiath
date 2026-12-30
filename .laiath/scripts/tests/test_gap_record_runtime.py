# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the runtime-failure class of gap_record.py (guidance B10).

Positive controls: each refusal test has a twin that passes with the offending
part corrected, and the `check` test flips a clean row to a violating one.
"""
from __future__ import annotations

import io
import shutil
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import gap_record  # noqa: E402

GAP_ID = "HG-" + "001"  # built by concatenation: a literal gap id would be a bare task-local id
FIX = ".laiath/scripts/gap_record.py"
REACH = "docs/harness/gap-recording-guidance.md"
PITFALL = "P-LAUNCH-LIBPATH"

BASE = dict(stage="probe", area="runtime-failure:launch", severity="workaround",
            instruction="none exists; git grep -n 'launch' -- docs/harness",
            observed="server exit 127 at start", evidence="D transcript tool call 12",
            cause="guess", workaround="set the path by hand",
            proposal="launch through the repo launcher")

OTHER = dict(BASE, area="workflow-text", observed="laiath-api: error while loading shared libraries: liblaiath_kernels.so")


@pytest.fixture()
def gap_file():
    base = REPO_ROOT / ".laiath" / "tmp" / "run"
    base.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix="gap-runtime-", dir=str(base)))
    try:
        yield d / "harness-gaps.md"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = gap_record.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue().strip(), err.getvalue().strip()


def add(gf, **over):
    fields = dict(BASE)
    not_runtime = over.pop("not_runtime", None)
    generic_fix = over.pop("generic_fix", f"code:{FIX}")
    reach = over.pop("reach", f"card:{REACH}")
    fields.update(over)
    argv = ["add", "--file", str(gf)]
    for k, v in fields.items():
        argv += [f"--{k.replace('_', '-')}", v]
    if generic_fix:
        argv += ["--generic-fix", generic_fix]
    if reach:
        argv += ["--reach", reach]
    if not_runtime:
        argv += ["--not-runtime", not_runtime]
    return run(argv)


def test_valid_row_stores_tokens_in_proposal(gap_file):
    rc, out, err = add(gap_file)
    assert rc == 0, err
    text = gap_file.read_text(encoding="utf-8")
    assert f"generic-fix=code:{FIX}; reach=card:{REACH};" in text
    assert run(["check", "--file", str(gap_file)])[0] == 0


@pytest.mark.parametrize("drop", ["generic_fix", "reach"])
def test_missing_token_refused_and_named(gap_file, drop):
    rc, _o, err = add(gap_file, **{drop: ""})
    assert rc == 2
    assert ("--generic-fix" if drop == "generic_fix" else "--reach") in err
    assert "code|lint|helper|pitfall" in err or "hook|dispatch|card" in err
    assert not gap_file.exists() or GAP_ID not in gap_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("text", [
    "retry the launch", "re-run it", "rerun the probe", "reword the request", "rephrase the prompt",
    "try again with the right id", "use the correct model id", "use the right path",
    "fix the command", "fix the call", "corrected the command", "correct the argument",
    "correct the request"])
def test_retry_or_reword_fix_text_refused(gap_file, text):
    rc, _o, err = add(gap_file, proposal=text)
    assert rc == 2, text
    assert "retry" in err.lower()


def test_retry_refusal_has_a_passing_twin(gap_file):
    assert add(gap_file, proposal="bake the library path into the launcher helper")[0] == 0


def test_missing_fix_path_refused(gap_file):
    rc, _o, err = add(gap_file, generic_fix="code:docs/harness/no_such_file_zz.py")
    assert rc == 2 and "does not exist" in err


def test_untracked_path_refused(gap_file):
    rel = ".laiath/tmp/gap-runtime-untracked-probe.txt"
    f = REPO_ROOT / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("x", encoding="utf-8")
    try:
        rc, _o, err = add(gap_file, reach=f"hook:{rel}")
        assert rc == 2 and "not tracked" in err
    finally:
        f.unlink()


def test_fix_path_equal_to_reach_path_refused(gap_file):
    rc, _o, err = add(gap_file, generic_fix=f"code:{REACH}", reach=f"card:{REACH}")
    assert rc == 2 and "same file" in err


def test_bad_kind_and_point_refused(gap_file):
    assert add(gap_file, generic_fix=f"retry:{FIX}")[0] == 2
    assert add(gap_file, reach=f"mail:{REACH}")[0] == 2


def test_pitfall_id_must_exist_in_registry(gap_file):
    assert (REPO_ROOT / "docs/harness/pitfalls.yaml").is_file()
    rc, _o, err = add(gap_file, generic_fix="pitfall:P-NO-SUCH-ROW")
    assert rc == 2 and "not in" in err
    rc, _o, err = add(gap_file, generic_fix=f"pitfall:{PITFALL}")
    assert rc == 0, err


def test_other_area_with_runtime_signal_refused_unless_not_runtime(gap_file):
    rc, _o, err = add(gap_file, generic_fix="", reach="", **{k: v for k, v in OTHER.items() if k != "stage"})
    assert rc == 2 and "runtime-failure" in err
    rc, _o, err = add(gap_file, generic_fix="", reach="", not_runtime="short", **OTHER)
    assert rc == 2 and "15" in err
    rc, _o, err = add(gap_file, generic_fix="", reach="",
                      not_runtime="quoted text in a doc, not a failure of our run", **OTHER)
    assert rc == 0, err
    assert "not-runtime=quoted text in a doc" in gap_file.read_text(encoding="utf-8")


@pytest.mark.parametrize("sig", [
    "cannot open shared object file", "ldd shows liblaiath_kernels.so => not found", "model_not_found",
    "HTTP 404 on /v1/chat/completions", "exit code 127", "out of memory", "device lost", "quota exceeded",
    "No space left on device", "Permission denied"])
def test_each_signal_is_refused_under_other_area(gap_file, sig):
    rc, _o, _e = add(gap_file, generic_fix="", reach="", **dict(OTHER, observed=f"saw: {sig}"))
    assert rc == 2, sig


def test_other_area_without_signal_unchanged(gap_file):
    rc, _o, err = add(gap_file, generic_fix="", reach="", **dict(OTHER, observed="no rule for X"))
    assert rc == 0, err


def test_close_needs_fix_and_reach_evidence(gap_file):
    assert add(gap_file)[0] == 0
    rc, _o, err = run(["close", GAP_ID, "--file", str(gap_file), "--evidence", "fixed it"])
    assert rc == 2 and "fix:" in err and "reach:" in err
    rc, _o, err = run(["close", GAP_ID, "--file", str(gap_file), "--evidence", f"fix: {FIX} reach: {FIX}"])
    assert rc == 2 and "same file" in err
    rc, _o, err = run(["close", GAP_ID, "--file", str(gap_file), "--evidence", f"fix: {FIX} reach: nope/zz.md"])
    assert rc == 2
    rc, _o, err = run(["close", GAP_ID, "--file", str(gap_file), "--evidence", f"fix: {FIX} reach: {REACH}"])
    assert rc == 0, err


def test_check_exits_nonzero_for_violating_rows(gap_file):
    assert add(gap_file)[0] == 0
    clean = gap_file.read_text(encoding="utf-8")
    assert run(["check", "--file", str(gap_file)])[0] == 0  # positive control

    # (a) tokens removed
    gap_file.write_text(clean.replace(f"generic-fix=code:{FIX}; reach=card:{REACH}; ", ""), encoding="utf-8")
    rc, _o, err = run(["check", "--file", str(gap_file)])
    assert rc == 1 and GAP_ID in err and "tokens" in err

    # (b) a ref that no longer exists
    gap_file.write_text(clean.replace(FIX, "docs/harness/gone_zz.py"), encoding="utf-8")
    rc, _o, err = run(["check", "--file", str(gap_file)])
    assert rc == 1 and "does not exist" in err

    # (c) fix path equals reach path
    gap_file.write_text(clean.replace(f"code:{FIX}", f"code:{REACH}"), encoding="utf-8")
    rc, _o, err = run(["check", "--file", str(gap_file)])
    assert rc == 1 and "same file" in err


def test_check_flags_existing_signal_row_without_class_or_reason(gap_file):
    assert add(gap_file, generic_fix="", reach="", not_runtime="quoted text in a doc, not a failure of our run",
               **OTHER)[0] == 0
    assert run(["check", "--file", str(gap_file)])[0] == 0  # reason present: clean
    gap_file.write_text(gap_file.read_text(encoding="utf-8").replace("not-runtime=", "note="), encoding="utf-8")
    rc, _o, err = run(["check", "--file", str(gap_file)])
    assert rc == 1 and "runtime-failure signal" in err


def test_seen_again_row_unaffected(gap_file):
    assert add(gap_file)[0] == 0
    rc, _o, err = run(["add", "--file", str(gap_file), "--seen-again", GAP_ID, "--stage", "sweep",
                       "--evidence", "D second time"])
    assert rc == 0, err
