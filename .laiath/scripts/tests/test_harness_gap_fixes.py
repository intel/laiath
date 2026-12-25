# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for harness gaps HG-012/015 (repo_ult string failures), HG-001 (remote_sync MSYS dest), HG-006
(several SERVER_ARGV lines). Pure functions only: no ssh, no GPU, no server."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import remote_sync  # noqa: E402
import repo_ult  # noqa: E402
import validation_status as vs  # noqa: E402


def test_stage_lines_accept_string_failures(capsys):
    stages = {"t1": {"result": "fail", "exit": 1, "counts": {"failed": 2},
                     "failed_tests": ["crate::a", {"binary": "b", "name": "c"}],
                     "quarantined_tests": ["crate::q"]}}
    repo_ult._stage_lines(stages)
    out = capsys.readouterr().out
    assert "REPO-ULT-FAILED t1 crate::a" in out and "REPO-ULT-FAILED t1 b::c" in out
    assert "REPO-ULT-QUARANTINED t1 crate::q" in out


def test_remote_dest_msys_rewrite_is_undone():
    env = {"EXEPATH": r"C:\Users\x\scoop\apps\git\2.56.1"}
    rewritten = "C:/Users/x/scoop/apps/git/2.56.1/home/user/laiath-batch"
    assert remote_sync._posix_dest(rewritten, env) == "/home/user/laiath-batch"
    assert remote_sync._posix_dest("/home/user/laiath-batch", env) == "/home/user/laiath-batch"
    # a drive path that is not under the MSYS root stays as given (main then refuses it)
    assert remote_sync._posix_dest("D:/elsewhere/x", env) == "D:/elsewhere/x"


def test_remote_dest_drive_path_refused(capsys):
    rc = remote_sync.main(["--box", "u@h", "--dest", "D:/elsewhere/x"], REPO_ROOT, {})
    assert rc == 1
    assert "windows-path-dest" in capsys.readouterr().err


DECL = ["--a", "1", "--b", "x"]


def test_server_argv_any_line_matches():
    assert vs._server_argv_mismatch("--a 1 --b x", DECL) is None
    assert vs._server_argv_mismatch("--a 2 --b x", DECL) is not None  # control: a mutated line mismatches
    lines = ["--a 2 --b x", "--a 1 --b x"]
    assert any(vs._server_argv_mismatch(ln, DECL) is None for ln in lines)
    assert not any(vs._server_argv_mismatch(ln, DECL) is None for ln in ["--a 2 --b x", "--c 1"])


# HOOK-CHANGE-TRIAGE 2026-12-20 HG-009 at-base argv check drops server.head_only_flags; verdict: ADDED
HEAD_DECL = ["--device", "0", "--max-ctx", "8192", "--mmproj", "/m/mmproj.gguf"]
BASE_LINE = "--gguf /g.gguf --port 1 --device 0 --max-ctx 8192"
HEAD_LINE = BASE_LINE + " --mmproj /m/mmproj.gguf"


def test_server_argv_head_only_flags_dropped_at_base():
    assert vs._server_argv_mismatch(BASE_LINE, HEAD_DECL) is not None  # without the drop: flag set mismatch
    assert vs._server_argv_mismatch(BASE_LINE, HEAD_DECL, ["--mmproj"]) is None
    # the other declared values are still compared at base
    assert vs._server_argv_mismatch(BASE_LINE.replace("8192", "4096"), HEAD_DECL, ["--mmproj"]) is not None
    # a base server that still starts with the head-only flag mismatches
    assert vs._server_argv_mismatch(HEAD_LINE, HEAD_DECL, ["--mmproj"]) is not None
    # head runs (no drop) keep the full check
    assert vs._server_argv_mismatch(HEAD_LINE, HEAD_DECL) is None
    assert vs._server_argv_mismatch(BASE_LINE, HEAD_DECL, ()) is not None


def test_lint_head_only_flags_shape():
    import validation_lint as vl
    def case(hof):
        return {"id": "X1", "server": {"argv": list(HEAD_DECL), "head_only_flags": hof}}
    def g4(hof):
        errs, _w = vl.lint_testset({"cases": [case(hof)]})
        return [e for e in errs if e[0] == "G4" and "head_only_flags" in str(e)]
    assert not g4(["--mmproj"])
    assert g4(["--nope"])
    assert g4("--mmproj")
