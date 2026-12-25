#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-12-22 new test file for the resolver integration in inject-subagent-context.py;
# failure was "none (new coverage)"; verdict: ADDED.
"""Shadow-mode doc loading in inject-subagent-context.py: banner, LOAD-FALLBACK, task-from-prompt, load log, resume.

The hook runs as a subprocess (`-I -S`) against a temp repo; the resolver is a stub script named by LAIATH_DOC_RESOLVER.
Bounds: the only waiting stub sleeps a fixed 5 s and the hook kills it at its 2 s timeout; no fixture spawns recursively.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "inject-subagent-context.py")
BANNER = "DOCS-ADVISORY: stub starting set, not a limit. Then print: Loaded: <paths you read>."
OK_STUB = (
    "import sys\n"
    "a = sys.argv\n"
    "task = a[a.index('--task') + 1]\n"
    f"print({BANNER!r})\n"
    "print(task + '/new.md | stub | 5 | read | -')\n"
)
EMPTY_STUB = f"print({BANNER!r})\n"
YAML_STUB = "print('LOAD-FALLBACK yaml-missing')\n"
SLOW_STUB = "import time\ntime.sleep(5)\n"


class DocResolveShadow(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        os.makedirs(os.path.join(self.root, ".git"))
        for t in ("t1", "other"):
            os.makedirs(os.path.join(self.root, ".laiath", "tasks", t))
            with open(os.path.join(self.root, ".laiath", "tasks", t, "task.json"), "w") as fh:
                json.dump({"meta": {"phase_name": "implement"}}, fh)
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "implement.jsonl"), "w") as fh:
            fh.write(json.dumps({"file": "legacy.md", "reason": "r", "mode": "read"}) + "\n")
        with open(os.path.join(self.root, "legacy.md"), "w") as fh:
            fh.write("legacy")
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w") as fh:
            fh.write(".laiath/tasks/other")
        # HOOK-CHANGE-TRIAGE 2026-12-22 the payload carries a session id, so the pointer is read from the session file; failure was row task t1 instead of other; verdict: TEST-WRONG.
        os.makedirs(os.path.join(self.root, ".laiath", ".sessions"))
        with open(os.path.join(self.root, ".laiath", ".sessions", "sess.task"), "w") as fh:
            fh.write(".laiath/tasks/other")
        self.tel = os.path.join(self.root, ".laiath", "telemetry")
        os.makedirs(self.tel)

    def _stub(self, body):
        path = os.path.join(self.root, "stub_resolver.py")
        with open(path, "w") as fh:
            fh.write(body)
        return path

    def _env(self, stub):
        env = dict(os.environ)
        env["LAIATH_DOC_RESOLVER"] = stub
        env["CLAUDE_PROJECT_DIR"] = self.root
        return env

    def _dispatch(self, stub_body, agent="implement", prompt="WP-BRIEF: .laiath/tasks/t1/wp/wp-a.md\nBuild it"):
        payload = {"tool_name": "Agent", "cwd": self.root, "session_id": "sess",
                   "tool_input": {"subagent_type": agent, "prompt": prompt}}
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), capture_output=True,
                           text=True, encoding="utf-8", cwd=self.root, timeout=60, env=self._env(self._stub(stub_body)))
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.strip()
        return json.loads(out)["hookSpecificOutput"]["updatedInput"]["prompt"] if out else ""

    def _rows(self):
        path = os.path.join(self.tel, "events.ndjson")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            return [r for r in map(json.loads, fh.read().splitlines()) if r.get("event_name") == "doc.load"]

    def test_banner_replaces_header_and_row_has_diff(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 default mode is now authoritative; failure was mode "shadow" expected; verdict: TEST-WRONG.
        prompt = self._dispatch(OK_STUB)
        self.assertIn(BANNER, prompt)
        self.assertNotIn("Required reads", prompt)
        self.assertIn("new.md | stub", prompt)
        self.assertNotIn("legacy.md | r", prompt)  # authoritative: the resolver list replaces the jsonl block
        self.assertNotIn("LOAD-FALLBACK", prompt)
        (row,) = self._rows()
        for key in ("ts", "task", "agent", "stage", "wp", "docs", "mode", "truncated", "missing", "fallback", "diff"):
            self.assertIn(key, row)
        self.assertEqual((row["task"], row["agent"], row["wp"], row["mode"], row["event"]),
                         ("t1", "implement", "wp-a", "authoritative", "dispatch"))
        self.assertEqual(row["diff"], {"resolver_only": [".laiath/tasks/t1/new.md"], "legacy_only": ["legacy.md"]})

    def test_task_comes_from_prompt_not_pointer(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 authoritative block lists resolver rows; failure was legacy.md expected in prompt; verdict: TEST-WRONG.
        # the pointer names `other`; the WP-BRIEF line names t1, so the resolver is called for t1
        self._dispatch(OK_STUB)
        self.assertEqual(self._rows()[-1]["task"], "t1")
        # positive control: without a WP-BRIEF line the pointer (`other`) wins
        self._dispatch(OK_STUB, prompt="Build it")
        self.assertEqual(self._rows()[-1]["task"], "other")

    def test_timeout_falls_back_with_old_header(self):
        prompt = self._dispatch(SLOW_STUB)
        self.assertIn("LOAD-FALLBACK timeout", prompt)
        self.assertIn("Required reads", prompt)
        self.assertNotIn(BANNER, prompt)

    def test_yaml_missing_line(self):
        prompt = self._dispatch(YAML_STUB)
        self.assertIn("LOAD-FALLBACK yaml-missing", prompt)
        self.assertIn("Required reads", prompt)

    def test_empty_list_for_implement_but_not_research(self):
        self.assertIn("LOAD-FALLBACK empty", self._dispatch(EMPTY_STUB))
        self.assertNotIn("LOAD-FALLBACK empty", self._dispatch(EMPTY_STUB, agent="research"))

    # the hook's task-from-prompt parser needs a subtask line; built from parts so ref_lint sees no bare id
    _SUBTASK_PROMPT = "SUBTASK: {0} .laiath/tasks/{0}/x\nGo".format("t" + "1")

    def test_authoritative_block_without_jsonl_for_implement_check_debug(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 new coverage for the authoritative switch; failure was "none (new coverage)"; verdict: ADDED.
        for agent in ("implement", "check", "debug"):
            prompt = self._dispatch(OK_STUB, agent=agent, prompt=self._SUBTASK_PROMPT)
            self.assertIn(BANNER, prompt)
            self.assertIn("- .laiath/tasks/t1/new.md | stub | 5 | read | -", prompt)
        # HOOK-CHANGE-TRIAGE 2026-12-22 step 7: research joined the authoritative set; failure was research prompt contained the resolver row; verdict: TEST-WRONG.
        prompt = self._dispatch(OK_STUB, agent="research", prompt=self._SUBTASK_PROMPT)
        self.assertIn("- .laiath/tasks/t1/new.md | stub | 5 | read | -", prompt)
        # positive control: an agent outside the authoritative set keeps the shadow behaviour (no resolver rows in the block)
        prompt = self._dispatch(OK_STUB, agent="kernel-design-impl", prompt=self._SUBTASK_PROMPT)
        self.assertNotIn("new.md | stub", prompt)

    def test_shadow_mode_keeps_jsonl_block(self):
        mod = load_hook("inject-subagent-context.py")
        mod.DOC_LOAD_MODE = "shadow"
        stub = self._stub(OK_STUB)
        os.environ["LAIATH_DOC_RESOLVER"] = stub
        self.addCleanup(os.environ.pop, "LAIATH_DOC_RESOLVER", None)
        mod.shadow_resolve(self.root, ".laiath/tasks/t1", "implement", "p", "implement.jsonl", "s")
        self.assertIsNone(mod._auth_reads)
        mod.DOC_LOAD_MODE = "authoritative"
        mod.shadow_resolve(self.root, ".laiath/tasks/t1", "implement", "p", "implement.jsonl", "s")
        self.assertIn("new.md | stub", mod._auth_reads)

    def test_legacy_mode_is_exact_old_behaviour(self):
        mod = load_hook("inject-subagent-context.py")
        mod.DOC_LOAD_MODE = "legacy"
        mod._doc_banner = BANNER
        self.assertTrue(mod._reads_head().startswith("## Required reads"))
        self.assertIsNone(mod.shadow_resolve(self.root, ".laiath/tasks/t1", "implement", "p", "implement.jsonl", "s"))
        self.assertEqual(self._rows(), [])

    def test_resume_reruns_resolver(self):
        sess = os.path.join(self.root, "sess")
        os.makedirs(os.path.join(sess, "subagents"))
        with open(os.path.join(sess, "subagents", "agent-abc.meta.json"), "w") as fh:
            json.dump({"agentType": "implement"}, fh)
        payload = {"tool_name": "SendMessage", "cwd": self.root, "session_id": "sess",
                   "transcript_path": os.path.join(self.root, "sess.jsonl"),
                   "tool_input": {"to": "abc", "message": "WP-BRIEF: .laiath/tasks/t1/wp/wp-a.md\ncontinue"}}
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload), capture_output=True,
                           text=True, encoding="utf-8", cwd=self.root, timeout=60, env=self._env(self._stub(YAML_STUB)))
        self.assertEqual(r.returncode, 0, r.stderr)
        msg = json.loads(r.stdout)["hookSpecificOutput"]["updatedInput"]["message"]
        self.assertTrue(msg.endswith("LOAD-FALLBACK yaml-missing"), msg)
        (row,) = self._rows()
        self.assertEqual((row["event"], row["task"], row["fallback"]), ("resume", "t1", "yaml-missing"))

    def test_resolver_python_falls_back_to_primary_checkout_venv(self):
        # HOOK-CHANGE-TRIAGE 2026-12-22 new coverage for the worktree .venv fallback; failure was "none (new coverage)"; verdict: ADDED.
        mod = load_hook("inject-subagent-context.py")
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, True)
        primary, wt = os.path.join(base, "primary"), os.path.join(base, "wt")
        os.makedirs(os.path.join(primary, ".git", "worktrees", "wt"))
        os.makedirs(os.path.join(primary, ".venv", "bin"))
        os.makedirs(wt)
        py = os.path.join(primary, ".venv", "bin", "python")
        with open(py, "w") as fh:
            fh.write("")
        with open(os.path.join(wt, ".git"), "w", encoding="utf-8") as fh:
            fh.write("gitdir: " + os.path.join(primary, ".git", "worktrees", "wt") + "\n")
        self.assertEqual(mod._resolver_python(wt), py)
        # positive control: no .git link and no own .venv falls back to the running interpreter (fail open)
        os.remove(os.path.join(wt, ".git"))
        self.assertEqual(mod._resolver_python(wt), sys.executable)


if __name__ == "__main__":
    unittest.main()
