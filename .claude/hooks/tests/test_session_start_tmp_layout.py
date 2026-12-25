#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""session-start.py adds a <tmp-layout> block (<= 4 lines: session and task temp dirs, cache root, sweep result);
the sweep runs on `startup` only; an unimportable `laiath_tmp` omits the block and never breaks the hook."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _hookharness as H  # noqa: E402  (snapshot-backed HOOKS_DIR)

HOOK = Path(H.HOOKS_DIR) / "session-start.py"
SCRIPTS = Path(H.REPO_ROOT) / ".laiath" / "scripts"
SID = "sess-abcd-1234"
_DROP = ("LAIATH_HEADLESS_GOAL", "CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE", "LAIATH_TMP_ROOT", "LAIATH_CACHE_DIR",
         "CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _run_dir() -> str:
    d = Path(H.REPO_ROOT) / ".laiath" / "tmp" / "run"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _mkroot(base: Path, with_tmp_module: bool = True) -> Path:
    root = base / "co"
    (root / ".claude" / "hooks").mkdir(parents=True)
    (root / ".laiath" / "scripts").mkdir(parents=True)
    shutil.copy(HOOK, root / ".claude" / "hooks" / "session-start.py")
    if with_tmp_module:
        shutil.copy(SCRIPTS / "laiath_tmp.py", root / ".laiath" / "scripts" / "laiath_tmp.py")
    else:
        (root / ".laiath" / "scripts" / "laiath_tmp.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    return root


def _run(root: Path, source: str) -> str:
    env = {k: v for k, v in os.environ.items() if k not in _DROP}
    env["CLAUDE_PROJECT_DIR"] = str(root)
    r = subprocess.run([sys.executable, str(root / ".claude" / "hooks" / "session-start.py")],
                       input=json.dumps({"source": source, "session_id": SID}), capture_output=True, text=True,
                       env=env, encoding="utf-8", cwd=root)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def _block(ctx: str) -> str:
    a, b = ctx.index("<tmp-layout>"), ctx.index("</tmp-layout>")
    return ctx[a + len("<tmp-layout>"):b].strip("\n")


def _seed_old_dead_session_dir(root: Path) -> Path:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    d = root / ".laiath" / "tmp" / "s" / "oldsess1"
    d.mkdir(parents=True)
    (d / ".owner").write_text(json.dumps({"v": 1, "pid": p.pid, "sid": None, "start": 0, "pid_start": None}))
    old = time.time() - 30 * 86400
    for x in (d, d / ".owner"):
        os.utime(x, (old, old))
    return d


class SessionStartTmpLayout(unittest.TestCase):
    def test_block_lines_and_paths(self):
        with tempfile.TemporaryDirectory(dir=_run_dir()) as tmp:
            root = _mkroot(Path(tmp))
            body = _block(_run(root, "startup"))
        lines = body.splitlines()
        self.assertLessEqual(len(lines), 4, body)
        self.assertIn(".laiath/tmp/s/sess-abc/", lines[0])
        self.assertIn(".laiath/tmp/t/no-task-sess-abc/", lines[0])
        self.assertIn("laiath_tmp.py --session-dir|--task-dir", lines[0])
        self.assertIn("cache: .laiath/cache/", lines[1])
        self.assertIn("swept: ", lines[1])

    def test_sweep_on_startup_only(self):
        for source, removed in (("startup", True), ("resume", False), ("compact", False)):
            with self.subTest(source=source):
                with tempfile.TemporaryDirectory(dir=_run_dir()) as tmp:
                    root = _mkroot(Path(tmp))
                    old = _seed_old_dead_session_dir(root)
                    body = _block(_run(root, source))
                    self.assertEqual(old.exists(), not removed)          # positive control: startup removes it
                    self.assertIn("swept: " + ("1 removed" if removed else "skipped"), body)

    def test_hook_survives_unimportable_laiath_tmp(self):
        with tempfile.TemporaryDirectory(dir=_run_dir()) as tmp:
            root = _mkroot(Path(tmp), with_tmp_module=False)
            ctx = _run(root, "startup")
        self.assertIn("<ready>", ctx)
        self.assertNotIn("<tmp-layout>", ctx)


if __name__ == "__main__":
    unittest.main()
