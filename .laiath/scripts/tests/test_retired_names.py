# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A product name that must not appear in public files stays out of the public tree.

Checks the content and the path of every tracked file outside the internal-only tree.
The pattern is built from parts so that this file does not match itself.
"""

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PATTERN = "agen" + "tic[ _.-]*" + "fab" + "ric"
PATHSPEC = [".", ":(exclude)embargo"]


def _git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
    )


class RetiredNamesTest(unittest.TestCase):
    def setUp(self):
        try:
            inside = _git("rev-parse", "--is-inside-work-tree")
        except FileNotFoundError:
            self.skipTest("git is not available")
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            self.skipTest("not a git checkout")

    def test_no_tracked_content_matches(self):
        # git grep exits 1 when nothing matches; binary files are searched too.
        result = _git("grep", "-n", "-i", "-E", PATTERN, "--", *PATHSPEC)
        self.assertIn(result.returncode, (0, 1), result.stderr)
        hits = [line[:200] for line in result.stdout.splitlines()]
        self.assertEqual(hits, [])

    def test_no_tracked_path_matches(self):
        result = _git("ls-files", "-z", "--", *PATHSPEC)
        self.assertEqual(result.returncode, 0, result.stderr)
        paths = [p for p in result.stdout.split("\0") if p]
        self.assertTrue(paths, "git ls-files listed no tracked file")
        regex = re.compile(PATTERN, re.IGNORECASE)
        self.assertEqual([p for p in paths if regex.search(p)], [])


if __name__ == "__main__":
    unittest.main()
