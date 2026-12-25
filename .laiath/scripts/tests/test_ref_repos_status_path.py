# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`ref_repos.py status` prints the absolute snapshot path next to the cache-relative one."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ref_repos.py"


def _git(cwd, *a):
    return subprocess.run(["git", "-c", "safe.directory=*", *a], cwd=cwd, capture_output=True,
                          text=True, check=True).stdout.strip()


def _upstream(root):
    d = root / "up-alpha"
    d.mkdir()
    _git(d, "init", "-q", "-b", "main")
    _git(d, "config", "user.email", "t@t")
    _git(d, "config", "user.name", "t")
    (d / "f.txt").write_text("v1\n")
    _git(d, "add", "-A")
    _git(d, "commit", "-q", "-m", "c1")
    return d


def _run(*a):
    return subprocess.run([sys.executable, str(SCRIPT), *a], capture_output=True, text=True)


class StatusAbsolutePath(unittest.TestCase):
    def test_status_prints_absolute_snapshot_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            up = _upstream(root)
            reg = root / "reg.json"
            reg.write_text(json.dumps({"schema": "laiath.reference-repos/v1", "repos": [
                {"id": "alpha", "url": up.as_uri(), "branch": "main", "focus": [], "enabled": True}]}))
            cache = root / "cache"
            lock = root / "lock.json"
            s = _run("sync", "--registry", str(reg), "--cache", str(cache), "--lock", str(lock))
            self.assertEqual(s.returncode, 0, s.stderr)
            r = _run("status", "--registry", str(reg), "--cache", str(cache), "--json")
            self.assertEqual(r.returncode, 0, r.stderr)
            e = json.loads(r.stdout)["repos"][0]
            # the cache-relative path stays the lock contract
            self.assertEqual(e["path"], "alpha/" + e["sha"])
            self.assertIn("abs_path", e)
            self.assertTrue(os.path.isabs(e["abs_path"]), e["abs_path"])
            self.assertEqual(Path(e["abs_path"]), (cache / "alpha" / e["sha"]).resolve())
            self.assertTrue((Path(e["abs_path"]) / "f.txt").is_file())

    def test_status_missing_snapshot_has_no_absolute_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "reg.json"
            reg.write_text(json.dumps({"schema": "laiath.reference-repos/v1", "repos": [
                {"id": "alpha", "url": (root / "nowhere").as_uri(), "branch": "main",
                 "focus": [], "enabled": True}]}))
            r = _run("status", "--registry", str(reg), "--cache", str(root / "cache"), "--json")
            self.assertEqual(r.returncode, 0, r.stderr)
            e = json.loads(r.stdout)["repos"][0]
            self.assertEqual(e["status"], "missing")
            self.assertIn("abs_path", e)
            self.assertIsNone(e["abs_path"])


if __name__ == "__main__":
    unittest.main()
