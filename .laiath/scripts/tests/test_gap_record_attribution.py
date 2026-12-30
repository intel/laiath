# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the compliance attribution flags of gap_record.py add."""
from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import gap_record  # noqa: E402

BASE = dict(stage="stop gate", area="stop-gate", severity="workaround",
            instruction="close a turn only with a live id", observed="closed with a ready item",
            evidence="events.ndjson line 4", workaround="none", proposal="proposal: bind the release")
RUNBOOK = "docs/harness/failure-attribution.md"
GID = "HG" + "-001"   # first row id the command prints


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = gap_record.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue().strip(), err.getvalue().strip()


def add_argv(task, flags=(), **fields):
    Path(task).mkdir(parents=True, exist_ok=True)
    argv = ["add", "--task", str(task)]
    for k, v in fields.items():
        argv += [f"--{k.replace('_', '-')}", v]
    return argv + list(flags)


def comp(task, **kw):
    return run(add_argv(task, ["--compliance"], **{**BASE, **kw}))


def test_accept_code_with_observed(tmp_path):
    task = tmp_path / "t"
    rc, out, err = comp(task, code="F4", also="H1", evidence_tags="OBSERVED: _valid_pause.py:225; INFERRED: stale user text")
    assert rc == 0 and out == GID, err
    assert RUNBOOK in err
    text = (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert "compliance: F4+H1 \\| OBSERVED: _valid_pause.py:225 \\| INFERRED: stale user text" in text
    rc, _o, e = run(["check", "--task", str(task)])
    assert rc == 0, e


def test_u_code_needs_unknown_and_accepts_it(tmp_path):
    rc, _o, err = comp(tmp_path / "a", code="U", evidence_tags="OBSERVED: x")
    assert rc == 2 and RUNBOOK in err
    rc, out, err = comp(tmp_path / "b", code="U", evidence_tags="UNKNOWN: transcript not kept")
    assert rc == 0, err


def test_refusals_name_the_runbook(tmp_path):
    cases = [
        dict(evidence_tags="OBSERVED: x", cause="read"),                      # no code
        dict(cause="my mistake, I forgot the rule"),                          # self-blame, no code
        dict(code="Z9", evidence_tags="OBSERVED: x"),                         # invalid code
        dict(code="F4", evidence_tags="INFERRED: x; UNKNOWN: y"),             # non-U without OBSERVED
        dict(code="F4", evidence_tags="OBSERVED:   "),                        # empty OBSERVED
        dict(code="M1", evidence_tags="OBSERVED: x"),                         # M1 without eliminated
        dict(code="M1", evidence_tags="OBSERVED: x", eliminated="F1,F4"),     # incomplete eliminated
    ]
    for i, kw in enumerate(cases):
        task = tmp_path / f"r{i}"
        rc, out, err = comp(task, **kw)
        assert rc == 2 and RUNBOOK in err, (kw, err)
        assert not (task / "harness-gaps.md").exists()
    rc, _o, err = comp(tmp_path / "sb", cause="agent error")
    assert "self-report, not a finding" in err


def test_m1_accepted_with_eliminated(tmp_path):
    rc, _o, err = comp(tmp_path / "m", code="M1", evidence_tags="OBSERVED: rule text present",
                       eliminated="F1,F4,F6,F8")
    assert rc == 0, err
    assert "no input defect found" in (tmp_path / "m" / "harness-gaps.md").read_text(encoding="utf-8")


def test_plain_add_unchanged_and_check_accepts(tmp_path):
    task = tmp_path / "p"
    rc, out, err = run(add_argv(task, cause="my fault, a guess", **{k: v for k, v in BASE.items()}))
    assert rc == 0 and out == GID and RUNBOOK not in err
    text = (task / "harness-gaps.md").read_text(encoding="utf-8")
    assert "| my fault, a guess |" in text and "compliance:" not in text
    assert run(["check", "--task", str(task)])[0] == 0


def test_check_flags_bad_compliance_cell(tmp_path):
    task = tmp_path / "c"
    assert comp(task, code="F4", evidence_tags="OBSERVED: x")[0] == 0
    f = task / "harness-gaps.md"
    f.write_text(f.read_text(encoding="utf-8").replace("compliance: F4 \\| OBSERVED: x", "compliance: F4 \\| INFERRED: x"),
                 encoding="utf-8")
    rc, _o, err = run(["check", "--task", str(task)])
    assert rc == 1 and "OBSERVED" in err
