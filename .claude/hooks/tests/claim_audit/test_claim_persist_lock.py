#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Per-task claims lock (`<task>/claims/.lock`), `CLAIMS-YAML:` caller-prefix checks, absence of retired label-map writes, `claim.author_agent_observed`, and register-gate F11/F12 invariants.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_persist_lock.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_persist_lock.py

No external dependencies -- stdlib only.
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

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_register as CR  # noqa: E402

DISPATCH_HOOK = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
REGISTER_HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")

BATCH_ONE = (
    "claims:\n"
    "  - claim: First cache bound premise holds\n"
    "    label: lbl-a\n"
    "    claim_kind: design_premise\n"
    "    criticality: routine\n"
    "    irreversible_downstream: false\n"
    "    downstream_agent: implement\n"
    "    evidence:\n"
    "      - cmd: pytest -q\n"
)

BATCH_TWO = (
    "claims:\n"
    "  - claim: First cache bound premise holds\n"
    "    label: lbl-a\n"
    "    claim_kind: design_premise\n"
    "    criticality: routine\n"
    "    irreversible_downstream: false\n"
    "    downstream_agent: implement\n"
    "    evidence:\n"
    "      - cmd: pytest -q\n"
    "  - claim: Second eviction premise holds\n"
    "    label: lbl-b\n"
    "    claim_kind: design_premise\n"
    "    criticality: routine\n"
    "    irreversible_downstream: false\n"
    "    downstream_agent: implement\n"
    "    evidence:\n"
    "      - cmd: pytest -q\n"
)


class TestPersistLockAndPrefix(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.task = ".laiath/tasks/t1"
        os.makedirs(os.path.join(self.root, self.task, "claims"))
        open(os.path.join(os.path.join(self.root, self.task), "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))

    def _env(self, with_error_log=False):
        drop = ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE",
                "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_ERROR_LOG", "PYTEST_CURRENT_TEST",
                "LAIATH_HOOK_TEST_CHECKOUT")
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env["CLAUDE_PROJECT_DIR"] = self.root
        if with_error_log:
            env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        return env

    def _run_hook(self, hook_path, payload, with_error_log=False):
        p = subprocess.run(
            [sys.executable, "-I", "-S", hook_path],
            input=json.dumps(payload).encode(),
            capture_output=True,
            env=self._env(with_error_log=with_error_log),
            timeout=30,
        )
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        return p.stdout.decode().strip()

    def _write_claim_file(self, name, content=BATCH_ONE):
        rel = f"{self.task}/claims/{name}"
        full = os.path.join(self.root, rel)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return rel, full

    def test_two_processes_stamp_same_file(self):
        rel, full = self._write_claim_file("plan-shared.yaml", BATCH_TWO)
        child_code = (
            "import sys\n"
            f"sys.path.insert(0, {HOOKS_DIR!r})\n"
            "import _claim_register as CR\n"
            "root, rel, lbl, cid = sys.argv[1:5]\n"
            "ok = CR.persist_batch(root, rel, [(lbl, cid)])\n"
            "sys.exit(0 if ok else 2)\n"
        )
        env = self._env(with_error_log=True)
        p1 = subprocess.Popen([sys.executable, "-I", "-S", "-c", child_code, self.root, rel, "lbl-a", "c1"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        p2 = subprocess.Popen([sys.executable, "-I", "-S", "-c", child_code, self.root, rel, "lbl-b", "c2"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        _, err1 = p1.communicate(timeout=30)
        _, err2 = p2.communicate(timeout=30)
        self.assertEqual(p1.returncode, 0, err1.decode())
        self.assertEqual(p2.returncode, 0, err2.decode())
        with open(full, encoding="utf-8") as f:
            entries, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        self.assertEqual({e["label"]: e.get("claim_id") for e in entries}, {"lbl-a": "c1", "lbl-b": "c2"})
        self.assertTrue(os.path.isfile(os.path.join(self.root, self.task, "claims", ".lock")))

        # Held lock times out cleanly and records to _hook_errors without corrupting the file
        lock_path = os.path.join(self.root, self.task, "claims", ".lock")
        holder = CR._ClaimsLock(lock_path, 1.0)
        holder.__enter__()
        try:
            err_log = os.path.join(self.root, "lock-err.jsonl")
            p3 = subprocess.run(
                [sys.executable, "-I", "-S", "-c",
                 f"import sys; sys.path.insert(0, {HOOKS_DIR!r}); import _claim_register as CR; "
                 f"sys.exit(0 if not CR.persist_batch({self.root!r}, {rel!r}, [('lbl-a', 'c1')], wait=0.1) else 2)"],
                capture_output=True,
                env={**env, "LAIATH_HOOK_ERROR_LOG": err_log},
                timeout=30,
            )
            self.assertEqual(p3.returncode, 0, p3.stderr.decode())
            self.assertTrue(os.path.isfile(err_log))
        finally:
            holder.__exit__(None, None, None)

    def test_only_handed_batch_file_is_stamped_and_no_id_map_written(self):
        rel_a, full_a = self._write_claim_file("main-a.yaml", BATCH_ONE)
        _rel_b, full_b = self._write_claim_file("main-b.yaml", BATCH_ONE)
        payload = {
            "session_id": "s1",
            "tool_use_id": "tu1",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_a}"},
        }
        out = json.loads(self._run_hook(DISPATCH_HOOK, payload, with_error_log=True))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
        with open(full_a, encoding="utf-8") as f:
            self.assertIn("claim_id: c1", f.read())
        with open(full_b, encoding="utf-8") as f:
            b_text = f.read()
        self.assertEqual(b_text, BATCH_ONE)
        self.assertNotIn("claim_id", b_text)
        # No retired label-map files exist anywhere in the task directory
        legacy_map_stem = "id-" + "map"
        self.assertFalse(os.path.exists(os.path.join(self.root, self.task, "cl" + f"aims-{legacy_map_stem}.json")))
        self.assertEqual([fn for fn in os.listdir(os.path.join(self.root, self.task, "claims")) if legacy_map_stem in fn], [])

    def test_claims_yaml_prefix_multi_segment(self):
        rel_main, _ = self._write_claim_file("main-mech-recheck.yaml", BATCH_ONE)
        rel_rt, _ = self._write_claim_file("red-team-v24.yaml", BATCH_ONE)
        rel_for_main, _ = self._write_claim_file("profiling-x.yaml", BATCH_ONE)
        rel_for_rt, _ = self._write_claim_file("plan-x.yaml", BATCH_ONE)
        rel_empty_main, _ = self._write_claim_file("main-.yaml", BATCH_ONE)
        rel_empty_rt, _ = self._write_claim_file("red-team-.yaml", BATCH_ONE)

        # Accepted: multi-segment main and red-team
        out_main = json.loads(self._run_hook(DISPATCH_HOOK, {
            "session_id": "s-ok1", "tool_use_id": "t1", "tool_name": "Agent", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_main}"},
        }, with_error_log=True))
        self.assertEqual(out_main["hookSpecificOutput"]["permissionDecision"], "allow")

        out_rt = json.loads(self._run_hook(DISPATCH_HOOK, {
            "session_id": "s-ok2", "tool_use_id": "t2", "tool_name": "Agent",
            "agent_id": "a1", "agent_type": "red-team", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_rt}"},
        }, with_error_log=True))
        self.assertEqual(out_rt["hookSpecificOutput"]["permissionDecision"], "allow")

        # Refused: foreign prefix and empty slug
        for label, extra_pl, bad_rel, exp_prefix in (
            ("main-foreign", {}, rel_for_main, f"{self.task}/claims/main-<slug>.yaml"),
            ("rt-foreign", {"agent_id": "a1", "agent_type": "red-team"}, rel_for_rt, f"{self.task}/claims/red-team-<slug>.yaml"),
            ("main-empty-slug", {}, rel_empty_main, f"{self.task}/claims/main-<slug>.yaml"),
            ("rt-empty-slug", {"agent_id": "a1", "agent_type": "red-team"}, rel_empty_rt, f"{self.task}/claims/red-team-<slug>.yaml"),
        ):
            with self.subTest(case=label):
                pl = {
                    "session_id": f"s-{label}", "tool_use_id": "t-bad", "tool_name": "Agent", "cwd": self.root,
                    "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {bad_rel}"},
                    **extra_pl,
                }
                out = json.loads(self._run_hook(DISPATCH_HOOK, pl, with_error_log=True))
                hso = out["hookSpecificOutput"]
                self.assertEqual(hso["permissionDecision"], "deny")
                self.assertIn("claims-yaml-prefix", hso["permissionDecisionReason"])
                self.assertIn(exp_prefix, hso["permissionDecisionReason"])

        # Register gate also refuses foreign prefix in unintercepted transcript dispatcher call
        L.append(self.root, "s-rg", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, "s-rg", "child_launched", None, "s-rg:a1", {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "assistant", "message": {"content": [{
                "type": "tool_use", "id": "tu1", "name": "Agent",
                "input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_for_rt}"},
            }]}}) + "\n")
        rg_out = json.loads(self._run_hook(REGISTER_HOOK, {
            "session_id": "s-rg", "agent_id": "a1", "agent_type": "red-team", "cwd": self.root, "agent_transcript_path": tpath,
        }, with_error_log=True))
        self.assertEqual(rg_out["decision"], "block")
        self.assertIn("claims-yaml-prefix", rg_out["reason"])

    def test_claims_yaml_prefix_main_session_with_agent_flag(self):
        """Main session started with `claude --agent plan` carries `agent_type='plan'` without `agent_id` and is treated as `main`."""
        rel_main, _ = self._write_claim_file("main-mech-recheck.yaml", BATCH_ONE)
        rel_plan, _ = self._write_claim_file("plan-x.yaml", BATCH_ONE)

        ok_pl = {
            "session_id": "s-flag-1", "tool_use_id": "t1", "tool_name": "Agent",
            "agent_type": "plan", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_main}"},
        }
        out_ok = json.loads(self._run_hook(DISPATCH_HOOK, ok_pl, with_error_log=True))
        self.assertEqual(out_ok["hookSpecificOutput"]["permissionDecision"], "allow")

        bad_pl = {
            "session_id": "s-flag-2", "tool_use_id": "t2", "tool_name": "Agent",
            "agent_type": "plan", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_plan}"},
        }
        out_bad = json.loads(self._run_hook(DISPATCH_HOOK, bad_pl, with_error_log=True))
        self.assertEqual(out_bad["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn("claims-yaml-prefix", out_bad["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertIn(f"{self.task}/claims/main-<slug>.yaml", out_bad["hookSpecificOutput"]["permissionDecisionReason"])

    def test_author_agent_observed_emitted_once_per_author_type(self):
        rel_rt1, _ = self._write_claim_file("red-team-1.yaml", BATCH_ONE)
        rel_rt2, _ = self._write_claim_file("red-team-2.yaml", BATCH_ONE)
        rel_main, _ = self._write_claim_file("main-1.yaml", BATCH_ONE)

        # Two dispatches by red-team subagent in same session -> only ONE observed event
        self._run_hook(DISPATCH_HOOK, {
            "session_id": "s-obs", "tool_use_id": "t1", "tool_name": "Agent",
            "agent_id": "a1", "agent_type": "red-team", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_rt1}"},
        })
        self._run_hook(DISPATCH_HOOK, {
            "session_id": "s-obs", "tool_use_id": "t2", "tool_name": "Agent",
            "agent_id": "a1", "agent_type": "red-team", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_rt2}"},
        })
        # Main session with --agent plan (no agent_id) -> NOT a subagent author, emits no observed event
        self._run_hook(DISPATCH_HOOK, {
            "session_id": "s-obs", "tool_use_id": "t3", "tool_name": "Agent",
            "agent_type": "plan", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel_main}"},
        })

        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        with open(ep, encoding="utf-8") as f:
            events = [json.loads(ln) for ln in f if ln.strip()]
        obs = [e for e in events if e.get("event_name") == "claim.author_agent_observed"]
        self.assertEqual(len(obs), 1, obs)
        self.assertEqual(obs[0]["agent_type"], "red-team")
        self.assertEqual(obs[0]["data"], {"agent_type": "red-team"})

    def test_register_gate_f11_record_deny_f12_foreign_id_and_ids_hint(self):
        rel, full = self._write_claim_file("red-team-b1.yaml", BATCH_ONE)
        L.append(self.root, "s-f11", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, "s-f11", "child_launched", None, "s-f11:a1", {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "assistant", "message": {"content": [{
                "type": "tool_use", "id": "tu1", "name": "Agent",
                "input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {rel}"},
            }]}}) + "\n")
        out = json.loads(self._run_hook(REGISTER_HOOK, {
            "session_id": "s-f11", "agent_id": "a1", "agent_type": "red-team", "cwd": self.root, "agent_transcript_path": tpath,
        }))
        self.assertEqual(out["decision"], "block")
        self.assertIn("claim_funnel.py ids", out["reason"])
        self.assertNotIn("cl" + "aims-id-" + "map", out["reason"])
        with open(full, encoding="utf-8") as f:
            self.assertIn("claim_id: c1", f.read())

        # F11: `claims-registered` block emitted a `hook.deny` telemetry line with hook=claim-author-register-gate, kind=block
        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        with open(ep, encoding="utf-8") as f:
            denies = [json.loads(ln) for ln in f if ln.strip() and '"hook.deny"' in ln]
        self.assertEqual(len(denies), 1, denies)
        self.assertEqual((denies[0]["hook"], denies[0]["kind"]), ("claim-author-register-gate", "block"))

        # F12: cross-owner claim_id in _pending_entries is reported as `author-foreign-id`, never silently skipped
        rg = load_hook("claim-author-register-gate.py")
        rows = [
            {"kind": "declared", "claim_id": "c1", "owner": "s-f11:main", "data": {
                "text": "First cache bound premise holds", "evidence": ["cmd: pytest -q"],
                "downstream": "implement", "claim_kind": "design_premise", "critical": False, "irrev": False, "label": "lbl-a",
            }},
        ]
        entries, _ = CR.yaml_entries(BATCH_ONE)
        entries[0]["claim_id"] = "c1"
        new, clashes = rg._pending_entries(rows, "s-f11:a1", entries)
        self.assertEqual(new, [])
        self.assertEqual(len(clashes), 1)
        self.assertIn("author-foreign-id", clashes[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
