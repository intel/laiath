#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Every command hook registered in .claude/settings.json treats an empty or blank stdin as "no payload":
exit 0, nothing on stdout, and no new hook_error row. A blank stdin is how a hook is run by hand (`</dev/null`);
logging it as a fault pollutes the hook-error log (the `hook:<name>:<sha>` keys) and the repeat counter.

The hook-error log is sandboxed through LAIATH_HOOK_ERROR_LOG (a file under .laiath/tmp/), so the real log is untouched.
A non-JSON stdin stays a fault and is covered by each hook's own tests, not here.

Run with: python3 .claude/hooks/tests/run_tests.py --file core_gates/test_blank_stdin_noop.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import REPO_ROOT, SNAPSHOT_DIR  # noqa: E402

# Explicit allowlist: hooks whose stdout on blank stdin is their purpose (SessionStart context injectors: they inject
# regardless of the payload). They must still exit 0 and log no hook_error row. stem -> reason.
STDOUT_ALLOWED = {
    "session-start": "SessionStart context injector: prints the task/status context with or without a payload",
    "inject-workflow-context": "SessionStart context injector: prints the workflow context with or without a payload",
    # HOOK-CHANGE-TRIAGE 2026-12-24 inject-workflow-digest.py is a SessionStart injector registered after this table was written; failure was "exit 0 stdout <workflow-digest>";
    # verdict: TEST-WRONG; evidence: its stdout on blank stdin is its purpose, same as inject-workflow-context, and it exits 0 with no hook_error row; action: row added.
    "inject-workflow-digest": "SessionStart context injector: prints the workflow digest with or without a payload",
}

BLANKS = ("", "  \n\t\n")


def _registered_scripts(settings_path):
    with open(settings_path, encoding="utf-8") as fh:
        settings = json.load(fh)
    out = {}
    for groups in settings.get("hooks", {}).values():
        for group in groups:
            for h in group.get("hooks", []):
                args = h.get("args") or []
                if h.get("command") != "python" or not args or not args[-1].endswith(".py"):
                    continue
                out[args[-1]] = args[:-1]
    return out


class BlankStdinIsASilentNoop(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE 2026-12-09 blank-stdin sweep: failure was a `hook:<name>:<sha>` hook-error row (EmptyPayload / JSONDecodeError at stdin parse) for ~40 registered hooks;
    # verdict: BOTH (HOOK-WRONG: blank stdin logged as a fault; TEST-WRONG: no test fed registered hooks a blank payload; this test is ADDED coverage).
    def test_every_registered_hook_ignores_empty_and_blank_stdin(self):
        regs = _registered_scripts(os.path.join(SNAPSHOT_DIR, ".claude", "settings.json"))
        self.assertGreater(len(regs), 40, "settings.json registrations not read")
        scratch_root = os.path.join(REPO_ROOT, ".laiath", "tmp")
        os.makedirs(scratch_root, exist_ok=True)
        offenders, ran = [], 0
        with tempfile.TemporaryDirectory(dir=scratch_root) as scratch:
            os.makedirs(os.path.join(scratch, ".git"))
            os.makedirs(os.path.join(scratch, ".laiath"))
            for tmpl, flags in sorted(regs.items()):
                script = tmpl.replace("${CLAUDE_PROJECT_DIR}", SNAPSHOT_DIR)
                if not os.path.isfile(script):
                    continue                                   # a registration whose file is not in this tree (embargo)
                stem = os.path.basename(script)[:-3]
                for i, blank in enumerate(BLANKS):
                    log = os.path.join(scratch, "hook-errors-%s-%d.jsonl" % (stem, i))
                    env = {"PATH": os.environ.get("PATH", ""), "HOME": scratch, "USERPROFILE": scratch,
                           "CLAUDE_PROJECT_DIR": scratch, "LAIATH_HOOK_ERROR_LOG": log, "PYTHONDONTWRITEBYTECODE": "1"}
                    proc = subprocess.run([sys.executable, *flags, script], input=blank, text=True, capture_output=True,
                                          cwd=scratch, env=env, timeout=60)
                    ran += 1
                    row = ""
                    if os.path.exists(log):
                        with open(log, encoding="utf-8") as fh:
                            row = fh.read()[:160]
                    out = "" if stem in STDOUT_ALLOWED else proc.stdout.strip()[:100]
                    if proc.returncode != 0 or out or row:
                        offenders.append("%s blank=%r: exit %s stdout %r hook_error %r" % (stem, blank, proc.returncode, out, row))
        # HOOK-CHANGE-TRIAGE 2026-12-09 blank-stdin sweep final assertions (floor of runs, no offenders); failure was none (new coverage); verdict: ADDED
        self.assertGreater(ran, 80)
        self.assertEqual(offenders, [], "hooks that fault or print on a blank stdin:\n" + "\n".join(offenders))


if __name__ == "__main__":
    unittest.main()
