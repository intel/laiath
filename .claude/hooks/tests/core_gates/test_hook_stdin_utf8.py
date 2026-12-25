#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Hooks decode the stdin payload as UTF-8, whatever the locale encoding of stdin (gap HG-010).

On a Windows box with a cp936 (GBK) locale, `json.load(sys.stdin)` decodes the UTF-8 payload as GBK:
a non-ASCII character followed by an escaped quote loses its backslash (0x5C is a GBK trail byte) and the
parse fails with `JSONDecodeError: Expecting ',' delimiter`, so the hook fails open and writes a hook-error
record. This file pins (1) the failure of the old read under a cp936 stdin, (2) a clean run of the four hooks
named in HG-010 under a cp936 stdin, and (3) a lint that no hook parses a text-mode stdin read.

Run with:
    python3 .claude/hooks/tests/core_gates/test_hook_stdin_utf8.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_hook_stdin_utf8.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

import _tmpscope  # noqa: E402,F401  (temp files land under .laiath/tmp/run)
from _hookharness import HOOKS_DIR  # noqa: E402

# Runs a hook as __main__ with stdin re-wrapped as cp936 text, the stdin a Windows GBK box gives `python -I`.
_CP936_RUNNER = (
    "import io, runpy, sys\n"
    "sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='cp936')\n"
    "sys.argv = [sys.argv[1]]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)

# A UTF-8 payload whose non-ASCII character is followed by an escaped quote (the HG-010 shape).
_TEXT = "你\"x"   # U+4F60 is E4 BD A0 in UTF-8; GBK pairs A0 with the next byte, the backslash


def _payload(event, **extra):
    p = {"session_id": "hg010-test", "hook_event_name": event, "cwd": os.getcwd(),
         "last_assistant_message": _TEXT, "transcript_path": ""}
    p.update(extra)
    return json.dumps(p, ensure_ascii=False).encode("utf-8")


# The four hooks HG-010 names, each with a payload its parse step reads; none of them needs to act on it.
_CASES = {
    "stop-audit-enforcer.py": _payload("Stop"),
    "phase-audit-enforcer.py": _payload("Stop"),
    "pre-push-harness-check.py": _payload("PreToolUse", tool_name="Bash", tool_input={"command": "echo " + _TEXT}),
    "bash-background-guard.py": _payload("PreToolUse", tool_name="Bash", tool_input={"command": "echo " + _TEXT}),
}

# Hooks that still read a text-mode stdin, each with its reason.
_TEXT_READ_ALLOWED = {
    "post-step-k-skill-reminder.py": "drains stdin and parses nothing; a decode error is caught",
    "claim-seal-key-provision.py": "claim-audit hook (consult rule, hooks-governance section 5); left for its own owner",
}


class Cp936StdinTests(unittest.TestCase):
    def _env(self, log):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("LAIATH_HEADLESS", "SKIP_", "CLAUDE_PROJECT_DIR", "PYTEST_CURRENT_TEST"))}
        env["LAIATH_HOOK_ERROR_LOG"] = log
        env["LAIATH_HOOK_REPEAT_OFF"] = "1"
        return env

    def test_old_text_read_fails_under_cp936(self):
        code = "import io, json, sys\nsys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='cp936')\njson.load(sys.stdin)\n"
        r = subprocess.run([sys.executable, "-I", "-S", "-c", code], input=_payload("Stop"),
                           capture_output=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(b"JSONDecodeError", r.stderr)

    def test_named_hooks_parse_utf8_payload_under_cp936(self):
        for hook, payload in _CASES.items():
            with self.subTest(hook=hook):
                d = tempfile.mkdtemp()
                log = os.path.join(d, "hook-errors.jsonl")
                r = subprocess.run([sys.executable, "-I", "-S", "-c", _CP936_RUNNER, os.path.join(HOOKS_DIR, hook)],
                                   input=payload, capture_output=True, timeout=30, env=self._env(log), cwd=d)
                out = r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")
                self.assertNotIn("JSONDecodeError", out)
                records = open(log, encoding="utf-8").read() if os.path.exists(log) else ""
                self.assertNotIn("JSONDecodeError", records, records)


class NoTextStdinParseLint(unittest.TestCase):
    def test_no_hook_parses_a_text_mode_stdin_read(self):
        bad = []
        for name in sorted(os.listdir(HOOKS_DIR)):
            if not name.endswith(".py") or name in _TEXT_READ_ALLOWED:
                continue
            with open(os.path.join(HOOKS_DIR, name), encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            for n, line in enumerate(lines, 1):
                guarded = any('hasattr(sys.stdin, "buffer")' in prev for prev in lines[max(0, n - 4):n])
                if "json.load(sys.stdin" in line:
                    bad.append("%s:%d" % (name, n))
                elif re.search(r"sys\.stdin\.read\(", line) and not guarded:
                    bad.append("%s:%d" % (name, n))
        self.assertEqual(bad, [], "decode stdin as UTF-8: sys.stdin.buffer.read().decode('utf-8', errors='replace')")


if __name__ == "__main__":
    unittest.main(verbosity=2)
