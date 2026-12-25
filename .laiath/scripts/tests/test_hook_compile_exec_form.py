# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_status._hook_compile_findings finds a hook registered in exec form.

In exec form the hook path is an element of `args`, and `command` is only `python`, so a reader
that looks at `command` alone finds no hook and reports nothing for a hook that does not compile.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import validation_status as vs  # noqa: E402

BROKEN = "def f(:\n    pass\n"


def _repo(tmp_path, entry):
    hooks = tmp_path / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "x.py").write_text(BROKEN, encoding="utf-8")
    settings = {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [entry]}]}}
    (tmp_path / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
    return tmp_path


def test_args_registration_finds_hook(tmp_path):
    repo = _repo(tmp_path, {"type": "command", "command": "python",
                            "args": ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/x.py"]})
    found = vs._hook_compile_findings(repo)
    assert [f[0] for f in found] == ["hook:x:compile-now"]
    assert found[0][1] == "hook-compile"
    assert found[0][2].startswith(".claude/hooks/x.py:") and "SyntaxError" in found[0][2]


def test_args_registration_non_string_args_ignored(tmp_path):
    repo = _repo(tmp_path, {"type": "command", "command": "python", "args": [1, None, {"k": "v"}]})
    assert vs._hook_compile_findings(repo) == []
