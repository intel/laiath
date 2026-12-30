#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Replay of the two incident commands and the bypass matrix against the pitfall advisor (cases V09, V02).

The incident fixture is a committed copy (`fixtures/pitfall_incidents.json`) pinned by sha256; a mutated copy fails the
pin (positive control). Each matrix row says whether the advisory must fire or stay silent; a silent twin of every
fire row proves the check is not vacuous.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_pitfall_replay.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from test_pitfall_advisor import context_of, make_root, run_hook  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "pitfall_incidents.json")


def load_fixture():
    with open(FIXTURE, encoding="utf-8") as fh:
        return json.load(fh)


def pin_failures(fx):
    bad = []
    for inc in fx["incidents"]:
        if hashlib.sha256(inc["source_lines"].encode("utf-8")).hexdigest() != inc["sha256"]:
            bad.append(inc["id"])
    return bad


def _pre(tool, **tool_input):
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input, "session_id": "sess-rep-0001"}


# (label, payload, expected row or None for silent)
MATRIX = [
    ("bare laiath-api launch", _pre("Bash", command="cd ~/q4 && ./laiath-api --model m.gguf --port 8080"), "P-LAUNCH-LIBPATH"),
    ("BIN indirection", _pre("Bash", command="BIN=/opt/laiath/target/release/laiath-api; $BIN --port 8080"), "P-LAUNCH-LIBPATH"),
    ("script via Write with another LD_LIBRARY_PATH",
     _pre("Write", file_path="/home/u/q4/run_stage.sh",
          content="#!/bin/bash\nexport LD_LIBRARY_PATH=/somewhere/else\n./laiath-api --model m.gguf\n"), "P-LAUNCH-LIBPATH"),
    ("python -c requests.post model default",
     _pre("Bash", command="python3 -c \"import requests; requests.post('http://h:8080/v1/chat/completions', "
                          "json={'model': 'default', 'messages': []})\""), "P-MODEL-ID-UNSERVED"),
    ("curl -d @body.json with the body in the same command",
     _pre("Bash", command="cat > body.json <<'EOF'\n{\"model\": \"default\", \"messages\": []}\nEOF\n"
                          "curl -s http://h:8080/v1/chat/completions -d @body.json"), "P-MODEL-ID-UNSERVED"),
    ("curl -d @body.json, body written elsewhere (documented silent)",
     _pre("Bash", command="curl -s http://h:8080/v1/chat/completions -d @body.json"), None),
    ("echo mentioning laiath_server.sh plus bare launch",
     _pre("Bash", command="echo \"use laiath_server.sh later\"; ./laiath-api --port 8080"), "P-LAUNCH-LIBPATH"),
    ("comment naming the launcher plus bare launch",
     _pre("Bash", command="# tools/server/laiath_server.sh start\n./laiath-api --port 8080"), "P-LAUNCH-LIBPATH"),
    ("launcher script start", _pre("Bash", command="bash tools/server/laiath_server.sh start --model m.gguf"), None),
    ("library sourced and laiath_start",
     _pre("Bash", command="source tools/server/lib_laiath_server.sh; laiath_start --model m.gguf"), None),
    ("grep for the binary name", _pre("Bash", command="grep laiath-api server.log"), None),
    ("curl /v1/models", _pre("Bash", command="curl -s http://h:8080/v1/models"), None),
    ("probe with the served id",
     _pre("Bash", command="curl -s http://h:8080/v1/chat/completions -d '{\"model\": \"Qwen4-35B\", \"messages\": []}'"), None),
]


class Replay(unittest.TestCase):
    def setUp(self):
        self.root = make_root()
        self.addCleanup(shutil.rmtree, self.root, True)

    def test_incident_fixture_is_pinned(self):
        fx = load_fixture()
        self.assertEqual(pin_failures(fx), [])
        for inc in fx["incidents"]:
            self.assertIn("debug-graph.json", inc["source"])
            self.assertTrue(inc["lines"] in ("39-40", "59-60"))

    def test_mutated_fixture_fails_the_pin(self):
        fx = copy.deepcopy(load_fixture())
        fx["incidents"][0]["source_lines"] += " tampered"
        self.assertEqual(pin_failures(fx), [fx["incidents"][0]["id"]])

    def test_incident_commands_yield_advisory_before_any_run(self):
        for inc in load_fixture()["incidents"]:
            root = make_root()
            self.addCleanup(shutil.rmtree, root, True)
            out = context_of(run_hook(root, _pre("Bash", command=inc["command"])))
            self.assertTrue(out.startswith("PITFALL %s [" % inc["expect_row"]), (inc["id"], out))

    def test_incident_commands_fixed_form_is_silent(self):
        launch = "bash tools/server/laiath_server.sh start --model m.gguf --port 8080"
        probe = "bash tools/server/laiath_server.sh probe --model m.gguf"
        for cmd in (launch, probe):
            self.assertEqual(context_of(run_hook(self.root, _pre("Bash", command=cmd))), "")

    def test_bypass_matrix(self):
        for label, payload, row in MATRIX:
            root = make_root()
            self.addCleanup(shutil.rmtree, root, True)
            out = context_of(run_hook(root, payload))
            if row:
                self.assertTrue(out.startswith("PITFALL %s [" % row), (label, out))
            else:
                self.assertEqual(out, "", label)

    def test_matrix_has_fire_and_silent_rows(self):
        fires = [m for m in MATRIX if m[2]]
        silent = [m for m in MATRIX if not m[2]]
        self.assertGreaterEqual(len(fires), 6)
        self.assertGreaterEqual(len(silent), 6)


if __name__ == "__main__":
    unittest.main()
