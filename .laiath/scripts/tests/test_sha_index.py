# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import sha_index  # noqa: E402

ROOT = sha_index.ROOT


class T(unittest.TestCase):
    def setUp(self):
        base = os.path.join(ROOT, ".laiath", "tmp", "run")
        os.makedirs(base, exist_ok=True)
        self.d = tempfile.mkdtemp(dir=base)
        self.addCleanup(shutil.rmtree, self.d, True)
        self.repo = os.path.join(self.d, "repo")
        os.makedirs(os.path.join(self.repo, ".laiath", "tasks", "tk"))
        sha_index.ROOT = self.repo
        self.addCleanup(setattr, sha_index, "ROOT", ROOT)
        self.g("init", "-q", "-b", "main")
        self.c1 = self.commit("a")
        self.g("branch", "other")
        self.c2 = self.commit("b")
        self.g("checkout", "-q", "other")
        self.c3 = self.commit("c")
        self.g("checkout", "-q", "main")

    def g(self, *a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=self.repo,
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, m):
        self.g("commit", "-q", "--allow-empty", "-m", m)
        return self.g("rev-parse", "HEAD")

    def evidence(self, text):
        with open(os.path.join(self.repo, ".laiath", "tasks", "tk", "check-verdicts.jsonl"), "w") as f:
            f.write(json.dumps({"sha": text}) + "\n")

    def test_cited_resolves_short_and_skips_bad(self):
        self.evidence(self.c2[:9] + " deadbeefcafe0")
        notes = []
        got = sha_index.cited("tk", notes)
        self.assertEqual(list(got), [self.c2])
        self.assertTrue(any("deadbeefcafe0" in n for n in notes))

    def test_is_cited_positive_and_negative_control(self):
        self.evidence(self.c2)
        self.assertEqual(sha_index.main(["--is-cited", "main", "--task", "tk"]), 1)
        self.assertEqual(sha_index.main(["--is-cited", "other", "--task", "tk"]), 0)  # control: c2 not in other
        self.assertEqual(sha_index.main(["--is-cited", "nobranch", "--task", "tk"]), 0)  # fail-open

    def test_map_chain(self):
        sha_index.main(["map", "add", "aaaaaaa", "bbbbbbb", "--task", "tk"])
        sha_index.main(["map", "add", "bbbbbbb", "ccccccc", "--task", "tk"])
        self.assertEqual(sha_index.resolve("tk", "aaaaaaa"), "ccccccc")
        self.assertEqual(sha_index.resolve("tk", "zzzzzzz"), "zzzzzzz")


if __name__ == "__main__":
    unittest.main()
