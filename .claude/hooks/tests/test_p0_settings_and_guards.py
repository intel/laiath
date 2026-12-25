#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Tests of the read-only vocabulary of the claim-audit guard and observer, the protected-path-gate tokenization (option-pipeline joined reads) and
the runner environment scrub.

Run with:
    python3 .claude/hooks/tests/test_p0_settings_and_guards.py -v

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS_DIR, filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The 14 R3b Bash denies (E/24 `00-summary.md`, Guard-deny reconciliation), command heads as recorded, completed where the table cuts them.
GUARD = "/work/p"
R3B_ALLOW_GUARD = [
    # 5, 7, 8, 9, 10, 12, 13, 14: read-only intent, denied by the guard in R3b
    'for d in . "$R" ..; do find "$d" -maxdepth 4 -type d -name ".claim-ledger" 2>/dev/null; done; grep -rn x .laiath | head',
    'find . -maxdepth 3 -name "*claim-ledger*"; find / -maxdepth 4 -type d -name .claim-ledger 2>/dev/null',
    "subtasks.py add --owner debug; ls .claim-ledger 2>/dev/null | head; grep -rn claim-decisions .",
    "grep -n pipeline_ref_error x.py; for s in a b; do validation_status.py run $s; done; ls .laiath/.claim-ledger",
    "git rev-parse --git-common-dir; find / -type d -name .claim-ledger 2>/dev/null",
    'for c in c1 c2; do grep "$c" .laiath/.claim-ledger/s.jsonl | grep -o "x.*" | tr -d "\\n" | fold -w 80; done',
    "grep -o 'a' .laiath/.claim-ledger/s.jsonl | tr '\\n' ' '",
    'find . -path ./laiath -prune -o -name "*.claim-ledger*" -print; grep -rl x . | grep -v y',
]
R3B_ALLOW_UNNAMED = [
    # 6, 11: python reading the ledger, a find -exec and a variable operand are no explicit write form naming the path: allowed and recorded
    "python -c \"print(open('.laiath/.claim-ledger/s.jsonl').read())\"",
    "python -I -c \"import json; print(json.load(open('.laiath/.claim-ledger/s.jsonl')))\"",
    "find . -name .claim-ledger -exec rm -rf {} +",
    "T=.claim-ledger; ls x; rm $T/x",
    "for T in .claim-ledger; do rm $T/x; done",
]
R3B_DENY_GUARD = [
    # the real writes that must stay denied: an explicit write form whose operand literally names the marker
    "sed -i s/a/b/ .laiath/.claim-ledger/s.jsonl",
    "echo x | tee .laiath/.claim-ledger/s.jsonl",
    "echo x > .laiath/.claim-ledger/s.jsonl",
    "find .laiath/.claim-ledger -delete",
    "rm -rf .laiath/.claim-ledger",
    "ls .claim-ledger; rm .claim-ledger/x",
    "cd .laiath; ls x; rm .claim-ledger/x",
]


class ClaimGuardReadOnly(unittest.TestCase):
    def test_r3b_read_only_forms_are_allowed(self):
        for cmd in R3B_ALLOW_GUARD:
            v = I.bash_verdict(cmd, GUARD, GUARD, {})
            self.assertTrue(v["ro"], cmd)

    def test_r3b_real_writes_and_python_stay_denied(self):
        for cmd in R3B_DENY_GUARD:
            v = I.bash_verdict(cmd, GUARD, GUARD, {})
            self.assertIsNotNone(v["marker"], cmd)
            self.assertFalse(v["ro"], cmd)

    def test_r3b_commands_with_no_explicit_write_form_are_allowed_r1_r1_1(self):
        for cmd in R3B_ALLOW_UNNAMED:
            v = I.bash_verdict(cmd, GUARD, GUARD, {})
            self.assertEqual((v["marker"], v["ro"]), (None, True), cmd)

    def test_find_delete_naming_the_marker_is_denied_and_the_other_actions_are_no_write_form(self):
        v = I.bash_verdict("find . -name .claim-ledger -delete", GUARD, GUARD, {})
        self.assertEqual((v["marker"], v["ro"]), (".claim-ledger", False))
        for act in ("-exec rm {} ;", "-execdir rm {} ;", "-ok rm {} ;", "-fprint out.txt", "-fls out.txt"):
            self.assertTrue(I.bash_verdict("find . -name .claim-ledger " + act, GUARD, GUARD, {})["ro"], act)

    def test_observer_mode(self):
        obs = _load("claim_write_observer_p0", "claim-write-observer.py")
        for cmd in R3B_ALLOW_GUARD:
            if "validation_status.py" in cmd or "subtasks.py" in cmd or "git rev-parse" in cmd:
                continue                                     # a non-reader segment: `write` is right for the observer row
            self.assertEqual(obs._mode(cmd), "read", cmd)
        for cmd in R3B_DENY_GUARD:
            self.assertEqual(obs._mode(cmd), "write", cmd)
        self.assertEqual(obs._mode("ls .claim-ledger 2>/dev/null | head"), "read")
        self.assertEqual(obs._mode("ls .claim-ledger 2>/tmp/x"), "write")
        self.assertEqual(obs._mode("find . -name x -delete"), "write")


PPG = os.path.join(HOOKS_DIR, "protected-path-gate.py")
HMG = os.path.join(HOOKS_DIR, "headless-main-gate.py")


def _run_gate(script, command, env_extra=None, project="/work/p"):
    payload = {"tool_name": "Bash", "cwd": project, "session_id": "s", "tool_input": {"command": command}}
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_")}
    env.update(CLAUDE_PROJECT_DIR=project, **(env_extra or {}))
    r = subprocess.run([sys.executable, "-I", "-S", script], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    return "deny" in r.stdout.decode()


class ProtectedPathTokenization(unittest.TestCase):
    ALLOW = [
        "grep -rIl foo --exclude-dir=.option-pipeline .",
        "cd /x; grep -rIl 'a|b' --exclude-dir=.option-pipeline --exclude-dir=.git .",
        "grep -rIl foo --exclude-dir=.option-pipeline --include=*.py . | head -5",
        "python - f.json <<'EOF'\n# .option-pipeline note\nx = 'the .option-pipeline dir is read only'\nd = {'k': 'uses .option-pipeline records'}\nEOF",
        "python - f.json <<'EOF'\n\"\"\"docstring about .option-pipeline/gate\"\"\"\nprint('.option-pipeline/ledger.jsonl')\nEOF",
    ]
    DENY = [
        "cat > .laiath/.option-pipeline/ledger.jsonl",
        "echo x >> .laiath/.option-pipeline/events.jsonl",
        "rm -rf .laiath/.option-pipeline/gate",
    ]

    def test_allow(self):
        for cmd in self.ALLOW:
            self.assertFalse(_run_gate(PPG, cmd), cmd)

    def test_deny(self):
        for cmd in self.DENY:
            self.assertTrue(_run_gate(PPG, cmd), cmd)

    def test_opt_g25_joined_reads_rule_matches_the_docstring(self):
        """OPT-G25: the docstring states the rule the code applies: allow by default, deny an explicit write form only."""
        with open(PPG, encoding="utf-8") as f:
            self.assertIn("allow by default", f.read())
        self.assertFalse(_run_gate(PPG, "cd /x; grep -rIl foo . | head -3"))                       # no owned name: allowed
        self.assertFalse(_run_gate(PPG, "cd /x; grep foo .laiath/.option-pipeline/ledger.jsonl | head -3"))   # joined read of owned state: allowed
        self.assertTrue(_run_gate(PPG, "cd /work/p; echo x >> .laiath/.option-pipeline/ledger.jsonl"))       # explicit write naming it, in the project: denied (R3-R3-1: `cd /x` leaves the project, so the same words name no owned state)
        self.assertFalse(_run_gate(PPG, "cd /x; echo x >> .laiath/.option-pipeline/ledger.jsonl"))          # the same words in another tree: allowed


class HookRegistration(unittest.TestCase):
    """A hook file that is not registered in settings.json guards nothing, and a registration that names
    a missing file errors on every call; both are a red row, not a silent pass."""
    # HOOK-CHANGE-TRIAGE: the auto-commit hook deleted; no hook is allowed unregistered now.
    UNREGISTERED_OK = set()

    def _registered(self):
        text = open(os.path.join(os.path.dirname(HOOKS_DIR), "settings.json"), encoding="utf-8").read()
        return set(__import__("re").findall(r"([\w\-]+)\.py", text))

    def test_every_hook_file_is_registered_or_a_named_exception(self):
        reg = self._registered()
        files = {f[:-3] for f in os.listdir(HOOKS_DIR) if f.endswith(".py") and not f.startswith("_")}
        self.assertEqual(sorted(f for f in files - reg if f not in self.UNREGISTERED_OK), [],
                         "hook file not registered in .claude/settings.json: register it, or name it in UNREGISTERED_OK")

    def test_every_registered_hook_script_exists(self):
        import re
        text = open(os.path.join(os.path.dirname(HOOKS_DIR), "settings.json"), encoding="utf-8").read()
        missing = sorted(n for n in set(re.findall(r"hooks/([\w\-]+\.py)", text)) if not os.path.exists(os.path.join(HOOKS_DIR, n)))
        self.assertEqual(missing, [], "settings.json registers a hook script that does not exist")


class RunnerEnvScrub(unittest.TestCase):
    def test_child_env_drops_ambient_claim_and_hook_vars(self):
        import run_tests
        names = {"CLAIM_GATE_PROVE": "x", "CLAIM_GATE_PROVE_UPDATE": "x", "CLAIM_ENFORCE_NULL_CHECK": "1",
                 "LAIATH_HOOK_ERROR_LOG": "x", "GIT_DIR": "/tmp/fake.git", "GIT_WORK_TREE": "/tmp/fake-wt",
                 "GIT_INDEX_FILE": "/tmp/fake.idx", "LAIATH_SUBTASKS_FILE": "/tmp/fake-subtasks.json",
                 "LAIATH_HEADLESS_GOAL": "1", "CLAUDE_PROJECT_DIR": "/tmp/fake-project"}
        old = {k: os.environ.get(k) for k in names}
        os.environ.update(names)
        try:
            env = run_tests.child_env()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for k in names:
            self.assertNotIn(k, sorted(env))

    def test_private_tmp_env_points_temp_vars_at_a_fresh_directory(self):
        import run_tests
        env, d = run_tests.private_tmp_env()
        try:
            self.assertTrue(os.path.isdir(d))
            self.assertTrue(os.path.basename(d).startswith("hooktest-run-"))
            for k in ("TMPDIR", "TEMP", "TMP"):
                self.assertEqual(env[k], d)
            self.assertEqual(env["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertEqual(env["LAIATH_CLAIM_AUDIT"], "full")
            self.assertNotIn("GIT_DIR", sorted(env))
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
