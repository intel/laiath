# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for remote_guard.py. No network: `run` is a stub, run_sync uses a local `bash -c` stub hook."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import remote_guard  # noqa: E402

SHA = "a" * 40
OTHER = "b" * 40


def _run_returning(rc, out):
    return lambda cmd: (rc, out)


def test_check_stamp_verdicts():
    assert remote_guard.check_stamp(_run_returning(0, SHA + "\n"), "/w/.synced_commit", SHA) == ("ok", SHA)
    assert remote_guard.check_stamp(_run_returning(0, OTHER + "\n"), "/w/s", SHA) == ("mismatch", OTHER)
    assert remote_guard.check_stamp(_run_returning(0, "STAMP-MISSING\n"), "/w/s", SHA) == ("missing", None)
    assert remote_guard.check_stamp(_run_returning(0, "garbage\n"), "/w/s", SHA) == ("missing", None)
    assert remote_guard.check_stamp(_run_returning(255, "ssh: connect failed\n"), "/w/s", SHA) == ("unreachable", None)


def test_guard_parses_through_banner():
    out = f"REMOTE-TEST box=u@h\nSHIP-DIR /w\n{SHA}\ntrailing\n"
    assert remote_guard.check_stamp(_run_returning(0, out), "/w/s", SHA) == ("ok", SHA)
    out = "REMOTE-TEST box=u@h\nSTAMP-MISSING\n" + OTHER + "\n"
    assert remote_guard.check_stamp(_run_returning(0, out), "/w/s", SHA) == ("missing", None)
    # banner only, rc 0 -> missing
    assert remote_guard.check_stamp(_run_returning(0, "SHIP-DIR /w\n"), "/w/s", SHA)[0] == "missing"
    # clock_skew takes the last float line, ignoring banners
    clocks = iter([100.0, 102.0])
    res = remote_guard.clock_skew(_run_returning(0, "REMOTE-TEST box=x\n1000.0\nSHIP-DIR /w\n161.5\n"),
                                  clock=lambda: next(clocks))
    assert res == (pytest.approx(161.5 - 101.0), pytest.approx(2.0))
    assert remote_guard.clock_skew(_run_returning(0, "no number\n")) is None
    assert remote_guard.clock_skew(_run_returning(255, "x")) is None


def test_skew_line_warn_threshold():
    assert remote_guard.SKEW_WARN_S == 60
    ok = remote_guard.skew_line(60.0, 0.5, "u@h")
    assert ok == "CLOCK-SKEW ok skew_s=+60.0 rtt_s=0.5 threshold_s=60 target=u@h"
    assert remote_guard.skew_line(60.5, 0.3, "u@h").startswith("CLOCK-SKEW warn skew_s=+60.5 ")
    assert remote_guard.skew_line(-61.0, 0.3, "t").startswith("CLOCK-SKEW warn skew_s=-61.0 ")
    assert remote_guard.skew_line(-5.0, 0.3, "t").startswith("CLOCK-SKEW ok ")


def test_parse_sync():
    out = f"REMOTE-TEST box=x\nSYNCED {SHA}\nEXEC cd '/w' && cmd a\nSTAMP /w/.synced_commit\nSHIP-DIR /w\n"
    r = remote_guard.parse_sync(out)
    assert r == {"synced": SHA, "exec": "cd '/w' && cmd a", "stamp": "/w/.synced_commit"}
    assert remote_guard.parse_sync("nothing\n") == {"synced": None, "exec": None, "stamp": None}
    r = remote_guard.parse_sync(f"SYNCED {OTHER}\nSYNCED {SHA}\n")
    assert r["synced"] == SHA


def test_exec_tree():
    assert remote_guard.exec_tree("EXEC cd '/work/tree' && echo hi") == "/work/tree"
    assert remote_guard.exec_tree("cd '/a b' && x") == "/a b"
    assert remote_guard.exec_tree(None) is None
    assert remote_guard.exec_tree("EXEC nothing") is None


def test_stamp_read_cmd_refuses_quote():
    assert remote_guard.stamp_read_cmd("/w/.synced_commit") == \
        "cat '/w/.synced_commit' 2>/dev/null || echo STAMP-MISSING"
    with pytest.raises(ValueError):
        remote_guard.stamp_read_cmd("/w/it's")


def test_run_sync_stub_hook(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("bash not available")
    hook = ('echo "REMOTE-TEST box=stub"; echo "SYNCED $LAIATH_SYNC_COMMIT"; '
            'echo "EXEC cd \'/w\' && $LAIATH_CASE_CMD"; echo "STAMP /w/.synced_commit"; '
            'echo "task=$LAIATH_TASK_DIR tree=$LAIATH_SYNC_TREE"')
    r = remote_guard.run_sync(hook, SHA, "echo case", str(tmp_path), {}, task_rel=".laiath/tasks/t", base=True)
    assert r["rc"] == 0
    assert r["synced"] == SHA
    assert r["exec"] == "cd '/w' && echo case"
    assert remote_guard.exec_tree(r["exec"]) == "/w"
    assert r["stamp"] == "/w/.synced_commit"
    assert "task=.laiath/tasks/t tree=base" in r["out"]
    r2 = remote_guard.run_sync("echo boom >&2; exit 255", SHA, "c", str(tmp_path), {})
    assert r2["rc"] == 255 and r2["synced"] is None and "boom" in r2["out"]


def test_check_stamp_ship_verdicts():
    P = "/w/.synced_commit"
    seen = []

    def mk(rc, out):
        def run(cmd):
            seen.append(cmd)
            return rc, out
        return run

    def chk(out, want_ship=None, compare=False, want=SHA, rc=0):
        return remote_guard.check_stamp_ship(mk(rc, out), P, want, want_ship, compare)

    assert chk(SHA + "\nSHIP-ID 1-abc123\n") == ("ok", SHA, "1-abc123")
    assert chk(OTHER + "\nSHIP-ID 1-abc123\n", "1-abc123", True) == ("mismatch", OTHER, "1-abc123")
    assert chk("STAMP-MISSING\nSHIP-ID \n") == ("missing", None, None)
    assert chk("ssh: failed\n", rc=255) == ("unreachable", None, None)
    assert chk(SHA + "\nSHIP-ID A\n", "A", True)[0] == "ok"
    assert chk(SHA + "\nSHIP-ID B\n", "A", True)[0] == "reshipped"
    assert chk(SHA + "\nSHIP-ID B\n", "A", False)[0] == "ok"
    assert chk(SHA + "\nSHIP-ID \n", "A", True) == ("reshipped", SHA, None)
    assert chk(SHA + "\nSHIP-ID A\n", None, True)[0] == "reshipped"
    assert chk(SHA + "\nSHIP-ID \n", None, True)[0] == "ok"
    assert chk("REMOTE-TEST box=x\n" + SHA + "\nSHIP-ID A\nSHIP-DIR /w\n", "A", True)[0] == "ok"
    cmd = seen[0]
    assert cmd.count("SHIP-ID") == 1 and "/w/.synced_ship" in cmd
    assert cmd.index(remote_guard.stamp_read_cmd(P)) < cmd.index("SHIP-ID")  # RT-48 read order
    assert remote_guard.ship_path(P) == "/w/.synced_ship"
