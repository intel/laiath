# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""session-start.py adds a <reference-repos> block when .laiath/reference-repos.json
is missing (every mode); the ref_repos import is guarded."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parent.parent / "session-start.py"
REPO = HOOK.parents[2]


def _run(root, hook, headless):
    env = os.environ.copy()
    for k in ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(k, None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = str(root)
    r = subprocess.run(
        [sys.executable, str(hook)], input=json.dumps({"source": "startup"}),
        capture_output=True, text=True, env=env, encoding="utf-8", cwd=root,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


class SessionStartRefRepos(unittest.TestCase):
    def test_reminder_when_missing_interactive(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _run(Path(tmp), HOOK, headless=False)
        for s in ("<reference-repos>", "ref_repos.py init", "reference-repos.example.json"):
            self.assertIn(s, ctx)
        self.assertIn("main does not ask the user at intake", ctx)
        self.assertNotIn("ask the user which repos", ctx)

    def test_reminder_when_missing_headless(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _run(Path(tmp), HOOK, headless=True)
        self.assertIn("<reference-repos>", ctx)
        self.assertIn("ref_repos.py init", ctx)
        self.assertIn("the scope stage runs init with no links", ctx)

    def test_no_reminder_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".laiath").mkdir()
            (root / ".laiath" / "reference-repos.json").write_text(
                json.dumps({"schema": "laiath.reference-repos/v1", "repos": []}), encoding="utf-8")
            ctx = _run(root, HOOK, headless=False)
        self.assertNotIn("<reference-repos>", ctx)

    def test_reminder_import_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".claude" / "hooks").mkdir(parents=True)
            (root / ".laiath" / "scripts").mkdir(parents=True)
            hook = root / ".claude" / "hooks" / "session-start.py"
            shutil.copy(HOOK, hook)
            (root / ".laiath" / "scripts" / "ref_repos.py").write_text(
                "raise RuntimeError('boom')\n", encoding="utf-8")
            ctx = _run(root, hook, headless=False)
        self.assertIn("<ready>", ctx)
        self.assertNotIn("<reference-repos>", ctx)


if __name__ == "__main__":
    unittest.main()
