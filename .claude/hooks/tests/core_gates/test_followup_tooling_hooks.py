#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Regression coverage for follow-up tooling hooks:
- `plan-explore-budget.py`: `_command_for_prior_art` normalization of leading
  `VAR=val` assignments, wrapper prefixes (`env`, `command`, `exec`), and
  executable basenames; stripping heredocs on non-shell commands and quoted
  strings on non-shell/git/gh/eval commands while keeping wrapped shell/git/gh
  prior-art calls denied.

Run with:
    python3 .claude/hooks/tests/core_gates/test_followup_tooling_hooks.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_followup_tooling_hooks.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402


def _run_bytes_main(mod, payload: dict, env: dict | None = None):
    raw = json.dumps(payload).encode("utf-8")
    stdin = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    old_stdin = sys.stdin
    sys.stdin = stdin
    try:
        with mock.patch.dict(os.environ, env or {}, clear=False), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mod.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.stdin = old_stdin
    out = stdout.getvalue().strip()
    return code, (json.loads(out) if out else None)


class TestPlanExploreBudgetPriorArtGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hook = load_hook("plan-explore-budget.py")
        assert os.path.isdir(HOOKS_DIR)

    def _run_bash(self, cmd: str, agent_id: str | None = None, root: str | None = None):
        payload = {
            "hook_event_name": "PreToolUse",
            "agent_type": "plan",
            "tool_name": "Bash",
            "tool_input": {"command": cmd},
        }
        if agent_id is not None:
            payload["agent_id"] = agent_id
        if root is not None:
            payload["cwd"] = root
        env = {"CLAUDE_PROJECT_DIR": root} if root is not None else {}
        return _run_bytes_main(self.hook, payload, env=env)

    def test_prior_art_denied_matrix_wrappers_basenames_and_shells(self):
        denied_cmds = [
            "git branch --all",
            "git branch -a",
            "git log --all --oneline",
            "git show origin/other-branch:foo.py",
            "gh pr list",
            "gh search issues foo",
            "gh api repos/org/repo/pulls",
            "git fetch",
            "git fetch origin",
            'FOO=1 bash -c "git fetch"',
            "FOO=1 BAR=\"x y\" bash -c 'git branch --all'",
            '/bin/bash -c "git fetch"',
            '/usr/bin/env bash -c "git fetch"',
            'env bash -c "git fetch"',
            'env -i PATH=/usr/bin FOO=1 /bin/sh -c "gh pr list"',
            "command git fetch",
            "command -p git branch --all",
            'exec /bin/bash -c "git fetch"',
            'exec -a mysh zsh -c "gh api repos/o/r/pulls"',
            'dash -c "git fetch"',
            'eval "git fetch"',
            "FOO=1 eval 'git branch --all'",
            'git log --grep="git fetch" --all',
            "bash << 'EOF'\ngit fetch\nEOF",
            "FOO=1 /bin/bash << 'EOF'\ngit fetch\nEOF",
            "env bash << 'EOF'\ngh pr list\nEOF",
            "cat << 'EOF'\nhello\nEOF\ngit fetch",
            "cat << 'EOF' && git fetch\nhello\nEOF",
            'echo "$(git fetch)"',
            "echo \"$(bash -c 'git fetch')\"",
            "python3 -c 'print(1)' && command git fetch",
            "bash -c '\ncat << EOF\ngit fetch\nEOF\n'",
        ]
        for cmd in denied_cmds:
            with self.subTest(cmd=cmd):
                rc, parsed = self._run_bash(cmd)
                self.assertEqual(rc, 0)
                self.assertIsNotNone(parsed, f"expected deny for: {cmd!r}")
                hso = parsed["hookSpecificOutput"]
                self.assertEqual(hso["permissionDecision"], "deny")
                self.assertIn("[PLAN PRIOR-ART]", hso["permissionDecisionReason"])

    def test_prior_art_allowed_matrix_heredocs_and_non_shell_quotes(self):
        allowed_cmds = [
            "cat << 'EOF'\ngit fetch\ngh pr list\ngit branch --all\nEOF",
            'cat << "EOF"\ngit fetch\nEOF',
            "cat << EOF\ngit fetch\nEOF",
            "cat <<- 'EOF'\n\tgit fetch\nEOF",
            "tee /tmp/note.md << 'EOF'\ngit fetch\ngh api repos/a/b/pulls\nEOF",
            "FOO=1 /bin/cat << 'EOF'\ngit fetch\nEOF",
            "env tee -a /tmp/out << 'EOF'\ngit branch --all\nEOF",
            "python3 - << 'EOF'\ns = \"git fetch\"\nEOF",
            "python3 -c 's = \"git branch\"'",
            "python3 -c 's = \"git branch --all\"; t = \"git fetch\"'",
            'python3 -c "s = \'git fetch\'"',
            "FOO=1 /usr/bin/python3 -c 's = \"git branch\"'",
            "env python3 -c 's = \"gh pr list\"'",
            'grep "git fetch" foo.py',
            "echo \"$(python3 -c 's = \"git branch\"')\"",
            "git log -5 --oneline",
            "git diff origin/main -- foo.py",
            "git show HEAD:README.md",
        ]
        for cmd in allowed_cmds:
            with self.subTest(cmd=cmd):
                rc, parsed = self._run_bytes_main_allow(cmd)
                self.assertEqual(rc, 0)
                self.assertIsNone(parsed, f"expected allow for: {cmd!r}")

    def _run_bytes_main_allow(self, cmd: str):
        return self._run_bash(cmd)

    def test_end_to_end_allow_with_agent_id_and_budget_counter(self):
        old_cwd = os.getcwd()
        old_sys_path = list(sys.path)
        self.addCleanup(lambda: os.chdir(old_cwd))
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), old_sys_path))
        aid = "test-fu7a-budget-aid"
        with tempfile.TemporaryDirectory() as root:
            # HOOK-CHANGE-TRIAGE 2026-11-28: plan-explore-budget.py counter moved to <root>/.laiath/tmp/plan-explore;
            # failure was "none (cnt_file named the old system-temp path)"; verdict: TEST-WRONG;
            # evidence: plan-explore-budget.py:592 (d = os.path.join(root, ".laiath", "tmp", "plan-explore")); action: test edited (path under the test root).
            cnt_file = os.path.join(root, ".laiath", "tmp", "plan-explore", aid + ".json")
            self.addCleanup(lambda: os.path.exists(cnt_file) and os.unlink(cnt_file))
            os.makedirs(os.path.join(root, ".laiath", "tasks", "t1"), exist_ok=True)
            os.symlink(os.path.join(REPO_ROOT, ".laiath", "scripts"), os.path.join(root, ".laiath", "scripts"))
            with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
                fh.write(".laiath/tasks/t1\n")
            with open(os.path.join(root, ".laiath", "tasks", "t1", "plan.md"), "w", encoding="utf-8") as fh:
                fh.write("# plan\n")
            rc, parsed = self._run_bash("python3 -c 's = \"git branch\"'", agent_id=aid, root=root)
            self.assertEqual(rc, 0)
            self.assertIsNone(parsed)


# HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: TestSessionStartGrepNoteUnit (2 tests) deleted; was _grep_note unit tests; the grep-note block and _grep_note are removed (grep guidance lives in CLAUDE.md); evidence: session-start.py has no _grep_note, test_session_start_size.py test_ugrep_on_path_adds_no_grep_note asserts absence.


if __name__ == "__main__":
    unittest.main(verbosity=2)
