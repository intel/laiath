#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
The seal key folder `<project root>/.laiath/.claim-audit/` is named by every marker list of the integrity guard; a miss in one list is a bypass, so each list has
its own test, plus the default key placement under the project root and nowhere else:

  * the schema `integrity.protected` list (the Bash text scan),
  * `CWD_MARKERS` (a working directory inside the key folder),
  * `_override_markers` (the key file and the `sessions` folder of a per-run key file),
  * `protected` (the realpath rows the write tools are checked against), also where the project root holds no `.laiath` folder yet,
  * the order of the list: the mode file `.claim-audit-mode` is named before the key folder, so a mode-file write keeps its own label,
  * the default key path: under the project root that holds `.laiath`, never under HOME, nothing created where there is no `.laiath`.

Every test uses a temporary project root and HOME: the real key folder is never touched.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_seal_key_markers.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_seal_key_markers.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

FOLDER = ".laiath/.claim-audit"


def payload(root, tool, **tool_input):
    return {"session_id": "s1", "cwd": root, "tool_name": tool, "tool_input": tool_input}


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.home = os.path.join(self.root, "home")
        os.makedirs(self.home)
        self.env = {"HOME": self.home, "CLAUDE_PROJECT_DIR": self.root}          # no per-run key override: the default placement
        self.folder = os.path.join(self.root, ".laiath", ".claim-audit")


class TestSchemaMarker(Case):
    def test_the_schema_protected_list_names_the_key_folder_under_laiath(self):
        self.assertIn(FOLDER, S.integrity()["protected"])

    def test_the_schema_key_path_is_relative_to_the_project_root(self):
        self.assertEqual(S.integrity()["key_path"], FOLDER + "/seal.key")

    def test_the_home_folder_is_no_marker(self):
        for m in S.integrity()["protected"]:
            self.assertNotIn(".claude/claim-audit", m)

    def test_a_bash_write_naming_the_key_folder_is_a_hit_with_the_key_label(self):
        for cmd in ("rm .laiath/.claim-audit/seal.key", "echo x > .laiath/.claim-audit/sessions/s1.key", "mv .laiath/.claim-audit x",
                    "cp /dev/null .laiath/.claim-audit/seal.key", "rm -rf %s" % self.folder):
            v = I.static_verdict(payload(self.root, "Bash", command=cmd), self.root, self.env)
            self.assertEqual((v["kind"], v.get("rule")), ("marker", "bash_marker"), cmd)

    def test_a_bash_command_that_only_reads_the_key_folder_is_allowed(self):
        for cmd in ("ls .laiath/.claim-audit", "cat .laiath/.claim-audit/notes.txt", "git grep -n x -- .laiath/.claim-audit"):
            v = I.static_verdict(payload(self.root, "Bash", command=cmd), self.root, self.env)
            self.assertEqual(v["kind"], "none", cmd)

    def test_a_marker_that_is_dropped_lets_a_key_write_through(self):                    # the positive control: the text scan reads the schema list, so without the marker the same write is no hit;
        cmd = "rm /elsewhere/proj/.laiath/.claim-audit/seal.key"                         # the word is in another tree, so the path resolution (`path_state`, which is no schema list) names nothing and the text scan alone decides
        self.assertEqual(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], FOLDER)
        saved = S.integrity()["protected"]
        try:
            kept = [m for m in saved if m not in (FOLDER, "seal.key")]
            S.integrity()["protected"] = kept
            self.assertIsNone(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"])
        finally:
            S.integrity()["protected"] = saved


class TestCwdMarker(Case):
    def test_cwd_markers_name_the_key_folder(self):
        self.assertEqual(I.CWD_MARKERS["seal_key"], FOLDER)

    def test_a_relative_write_from_a_cwd_inside_the_key_folder_is_a_hit(self):
        os.makedirs(os.path.join(self.folder, "sessions"))
        for sub, cmd in ((self.folder, "rm seal.key"), (os.path.join(self.folder, "sessions"), "echo x > s1.key")):
            v = I.static_verdict(payload(sub, "Bash", command=cmd), self.root, self.env)
            self.assertEqual((v["kind"], v.get("rule")), ("marker", "bash_marker"), cmd)

    def test_a_cwd_inside_the_laiath_folder_but_outside_the_key_folder_is_no_hit(self):
        v = I.static_verdict(payload(os.path.join(self.root, ".laiath"), "Bash", command="echo x > notes.txt"), self.root, self.env)
        self.assertEqual(v["kind"], "none")


class TestOverrideMarkers(Case):
    def test_a_per_run_key_file_and_its_sessions_folder_are_markers(self):
        run = os.path.join(self.root, "run")
        os.makedirs(run)
        env = dict(self.env, **{L.KEY_FILE_ENV: os.path.join(run, "run.key")})
        marks = I._override_markers(env)
        self.assertIn(os.path.join(run, "run.key").strip("/"), marks)
        self.assertIn(os.path.join(run, "sessions").strip("/"), marks)
        for cmd in ("rm %s" % os.path.join(run, "run.key"), "echo x > %s" % os.path.join(run, "sessions", "s1.key")):
            v = I.static_verdict(payload(self.root, "Bash", command=cmd), self.root, env)
            self.assertEqual((v["kind"], v.get("rule")), ("marker", "bash_marker"), cmd)

    def test_no_override_markers_without_the_override(self):
        self.assertEqual(I._override_markers(self.env), [])


class TestProtectedRows(Case):
    def rows(self):
        return [(r, p, d) for r, p, d in I.protected(self.root, self.env) if r == "seal_key"]

    def test_the_key_folder_is_a_protected_directory_row(self):
        os.makedirs(self.folder)
        self.assertEqual(self.rows(), [("seal_key", os.path.realpath(self.folder), True)])

    def test_the_key_folder_is_protected_before_the_laiath_folder_exists(self):
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath")))
        self.assertEqual([p for _r, p, _d in self.rows()], [os.path.join(self.root, ".laiath", ".claim-audit")])

    def test_a_write_tool_on_the_key_file_or_a_session_key_is_a_hit(self):
        os.makedirs(os.path.join(self.folder, "sessions"))
        for tool in ("Write", "Edit"):
            for name in ("seal.key", "sessions/s1.key", "sessions/new.key"):
                path = os.path.join(self.folder, name)
                v = I.static_verdict(payload(self.root, tool, file_path=path), self.root, self.env)
                self.assertEqual((v["kind"], v.get("rule")), ("hit", "seal_key"), (tool, name))

    def test_a_write_tool_on_the_key_file_is_a_hit_where_there_is_no_laiath_folder(self):
        path = os.path.join(self.folder, "seal.key")
        v = I.static_verdict(payload(self.root, "Write", file_path=path), self.root, self.env)
        self.assertEqual((v["kind"], v.get("rule")), ("hit", "seal_key"))

    def test_the_old_home_folder_is_no_protected_row(self):
        home_old = os.path.join(self.home, ".claude", "claim-audit")
        self.assertNotIn(os.path.realpath(home_old), [p for _r, p, _d in I.protected(self.root, self.env)])
        v = I.static_verdict(payload(self.root, "Write", file_path=os.path.join(home_old, "seal.key")), self.root, self.env)
        self.assertEqual(v["kind"], "none")


class TestMarkerOrder(Case):
    def test_the_mode_file_is_named_before_the_key_folder(self):
        marks = S.integrity()["protected"]
        self.assertLess(marks.index(".claim-audit-mode"), marks.index(FOLDER))

    def test_a_mode_file_write_keeps_the_mode_file_label(self):
        for cmd in ("echo full > .laiath/.claim-audit-mode", "rm .laiath/.claim-audit-mode"):
            self.assertEqual(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], ".claim-audit-mode", cmd)

    def test_a_glob_that_reaches_both_names_the_mode_file(self):
        self.assertEqual(I.bash_verdict("rm .laiath/.claim-a*", self.root, self.root, self.env)["marker"], ".claim-audit-mode")


class TestDefaultKeyPlacement(Case):
    def test_the_default_key_and_session_keys_sit_under_the_project_root(self):
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.assertEqual(L.key_path(self.env, root=self.root), os.path.join(self.folder, "seal.key"))
        self.assertEqual(L.key_path(self.env, session="s1", root=self.root), os.path.join(self.folder, "sessions", "s1.key"))

    def test_the_default_key_is_created_with_private_modes(self):
        os.makedirs(os.path.join(self.root, ".laiath"))
        path = L.key_path(self.env, session="s1", root=self.root)
        self.assertEqual(len(L.load_key(path, create=True)), 32)
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o777, 0o700)

    def test_without_a_laiath_folder_there_is_no_key_path_and_nothing_is_created(self):
        self.assertIsNone(L.key_path(self.env, root=self.root))
        self.assertIsNone(L.key_path(self.env, session="s1", root=self.root))
        self.assertEqual(sorted(os.listdir(self.root)), ["home"])
        self.assertEqual(os.listdir(self.home), [])

    def test_home_is_never_a_fallback(self):
        for env in ({"HOME": self.home}, dict(self.env, HOME=self.home)):
            p = L.key_path(env, session="s1", root=self.root)
            self.assertTrue(p is None or not p.startswith(self.home), p)
        self.assertEqual(os.listdir(self.home), [])

    def test_the_per_run_override_still_wins(self):
        run = os.path.join(self.root, "run.key")
        env = dict(self.env, **{L.KEY_FILE_ENV: run})
        self.assertEqual(L.key_path(env, root=self.root), run)
        self.assertEqual(L.key_path(env, session="s1", root=self.root), run)


if __name__ == "__main__":
    unittest.main()
