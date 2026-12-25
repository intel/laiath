#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
the dispatcher id is recorded per dispatcher call. `claim-dispatch-gate.py` appends one hook-written `dispatches:` item per claim per call
(pre), `claim-handback-ledger.py` binds the agent id by `tool_use_id` at PostToolUse(Agent) and appends a `dispatcher_bound` ledger row (post).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_dispatch_bind.py

Positive controls: an item is absent without the dispatch call, a bind with another tool_use_id writes nothing, an author-written key is refused.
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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_register as CR  # noqa: E402
import _claim_schema as S  # noqa: E402

GATE = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
LEDGER_HOOK = os.path.join(HOOKS_DIR, "claim-handback-ledger.py")
REL = ".laiath/tasks/t-cur/claims/main-test.yaml"
TWO = (
    'claims:\n'
    '  - claim: "the cache is bounded"\n'
    '    label: l1\n'
    '    claim_kind: other\n'
    '    criticality: routine\n'
    '    irreversible_downstream: false\n'
    '    downstream_agent: "none"\n'
    '    evidence:\n'
    '      - "cmd:pytest -q"\n'
    '  - claim: "the queue drains in order"\n'
    '    label: l2\n'
    '    claim_kind: other\n'
    '    criticality: routine\n'
    '    irreversible_downstream: false\n'
    '    downstream_agent: "none"\n'
    '    evidence:\n'
    '      - "cmd:pytest -q"\n'
)


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.abs = os.path.join(self.root, REL)
        os.makedirs(os.path.dirname(self.abs))
        open(os.path.join(os.path.dirname(os.path.dirname(self.abs)), "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        with open(self.abs, "w", encoding="utf-8") as f:
            f.write(TWO)

    def run_hook(self, hook, payload):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "CLAIM_GATE_PROVE")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        r = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(payload).encode(), capture_output=True, env=e, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def pre(self, tuid, prompt=None):
        return self.run_hook(GATE, {"session_id": "s1", "tool_use_id": tuid, "tool_name": "Agent",
                                    "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": prompt or f"CLAIMS-YAML: {REL}"}})

    def post(self, tuid, agent_id, status="async_launched"):
        return self.run_hook(LEDGER_HOOK, {"hook_event_name": "PostToolUse", "session_id": "s1", "tool_use_id": tuid, "tool_name": "Agent",
                                           "tool_input": {"subagent_type": "claim-audit-dispatcher"},
                                           "tool_response": {"status": status, "agentId": agent_id}})

    def entries(self):
        with open(self.abs, encoding="utf-8") as f:
            ents, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        return ents

    def items(self, i):
        return json.loads(self.entries()[i]["dispatches"])


class TestDispatchItems(Case):
    def test_one_item_per_claim_per_call_and_a_retry_appends(self):
        self.pre("tu-1")
        ents = self.entries()
        self.assertEqual([e["claim_id"] for e in ents], ["c1", "c2"])
        for i in (0, 1):
            its = self.items(i)
            self.assertEqual(len(its), 1)
            self.assertEqual((its[0]["tool_use_id"], its[0]["dispatcher_agent_id"]), ("tu-1", None))
            self.assertEqual(its[0]["caller"], "s1:main")
            self.assertTrue(its[0]["at"])
        self.pre("tu-2", prompt='```json\n[{"claim_id": "c1"}, {"claim_id": "c2"}]\n```\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1')       # an id-only retry (the hook's own rewritten prompt) appends
        self.assertEqual([i["tool_use_id"] for i in self.items(0)], ["tu-1", "tu-2"])
        self.assertEqual([i["tool_use_id"] for i in self.items(1)], ["tu-1", "tu-2"])
        self.assertEqual(self.entries()[0]["label"], "l1")                          # the other keys are untouched

    def test_a_retry_naming_a_missing_block_dir_is_denied_and_appends_nothing(self):   # the earlier test defect, replayed
        self.pre("tu-1")
        out = self.pre("tu-2", prompt='```json\n[{"claim_id": "c1"}, {"claim_id": "c2"}]\n```\n\nCLAIM-BLOCKS: x')
        self.assertIn("blocks_missing", out)
        self.assertEqual([i["tool_use_id"] for i in self.items(0)], ["tu-1"])

    def test_no_dispatch_call_no_item(self):                                         # positive control
        self.assertNotIn("dispatches", self.entries()[0])

    def test_claim_funnel_ids_and_the_validator_read_a_file_with_dispatches(self):
        self.pre("tu-1")
        ents = self.entries()
        self.assertEqual([p for p in S.validate_claim(dict(ents[0]), root=self.root) if "dispatches" in p], [])
        r = subprocess.run([sys.executable, "-I", os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py"), "ids", ".laiath/tasks/t-cur", "--root", self.root],
                           capture_output=True, env={**os.environ, "CLAUDE_PROJECT_DIR": self.root}, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode() + r.stdout.decode())


class TestAuthorWritten(unittest.TestCase):
    def entry(self, **kw):
        e = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
             "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
        e.update(kw)
        return e

    def test_author_written_dispatches_is_refused(self):
        self.assertTrue(any("dispatches" in p for p in S.validate_claim(self.entry(dispatches='[{"tool_use_id":"x"}]'))))           # no claim_id: refused

    def test_hook_written_shape_is_accepted_and_a_malformed_value_is_refused(self):
        self.assertFalse(any("dispatches" in p for p in S.validate_claim(self.entry(claim_id="c1", dispatches='[{"tool_use_id":"x"}]'))))
        self.assertTrue(any("dispatches" in p for p in S.validate_claim(self.entry(claim_id="c1", dispatches="nope"))))


class TestAuthorStampForgery(Case):
    """FIX-H1a: an agent tool write may not add/change `dispatches:` or `claim_id:` in a claim file (plan-write-gate)."""
    PWG = os.path.join(HOOKS_DIR, "plan-write-gate.py")
    REL_D = ".laiath/tasks/t-cur/claims/debug-test.yaml"

    def setUp(self):
        super().setUp()
        self.dabs = os.path.join(self.root, self.REL_D)
        self.stamped = TWO.replace("    label: l1\n", "    label: l1\n    claim_id: c1\n    dispatches: '[{\"tool_use_id\":\"x\"}]'\n", 1)
        with open(self.dabs, "w", encoding="utf-8") as f:
            f.write(self.stamped)

    def judge(self, tool, **ti):
        out = self.run_hook(self.PWG, {"hook_event_name": "PreToolUse", "session_id": "s1", "agent_id": "sub-1", "agent_type": "debug",
                                       "tool_name": tool, "tool_input": {"file_path": self.dabs, **ti}})
        return "deny" if "claims-stamp-forgery" in out else ("allow" if not out.strip() else out)

    def test_write_changing_dispatches_is_denied(self):
        self.assertEqual(self.judge("Write", content=self.stamped.replace("tool_use_id", "forged")), "deny")

    def test_write_adding_claim_id_or_dispatches_is_denied(self):
        self.assertEqual(self.judge("Write", content=TWO.replace("    label: l1\n", "    label: l1\n    claim_id: c9\n", 1)), "deny")
        self.assertEqual(self.judge("Edit", old_string="    label: l2\n", new_string="    label: l2\n    dispatches: '[]'\n"), "deny")

    def test_edit_altering_claim_id_is_denied(self):
        self.assertEqual(self.judge("Edit", old_string="claim_id: c1", new_string="claim_id: c2"), "deny")

    def test_moving_a_stamp_to_another_entry_is_denied(self):
        moved = self.stamped.replace("    claim_id: c1\n", "", 1).replace("    label: l2\n", "    label: l2\n    claim_id: c1\n", 1)
        self.assertEqual(self.judge("Write", content=moved), "deny")

    def test_byte_identical_stamps_and_other_edits_are_allowed(self):               # positive control
        self.assertEqual(self.judge("Edit", old_string="the cache is bounded", new_string="the cache is bounded by N"), "allow")
        self.assertEqual(self.judge("Write", content=self.stamped), "allow")

    def test_stamp_denial_next_lists_the_amend_and_retry_steps(self):
        out = self.run_hook(self.PWG, {"hook_event_name": "PreToolUse", "session_id": "s1", "agent_id": "sub-1", "agent_type": "debug",
                                       "tool_name": "Edit", "tool_input": {"file_path": self.dabs, "old_string": "claim_id: c1", "new_string": "claim_id: c2"}})
        nxt = next(ln for ln in json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"].splitlines() if ln.startswith("NEXT:"))
        # HOOK-CHANGE-TRIAGE 2026-11-28 S11-B: plan-write-gate.py claims-stamp-forgery NEXT lists the amend-and-retry steps in plan.md order;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: plan.md claim amendment paragraph (FULL entry, existing claim_id, amendment, CLAIMS-YAML resend); action: test added.
        self.assertTrue(nxt.index("restore") < nxt.index("amendment") < nxt.index("CLAIMS-YAML"), nxt)
        self.assertLessEqual(len(nxt.encode("utf-8")), 400)

    def test_hook_stamping_still_works(self):
        self.pre("tu-1")
        self.assertEqual([e["claim_id"] for e in self.entries()], ["c1", "c2"])


class TestBind(Case):
    def test_bind_by_tool_use_id_appends_a_ledger_row(self):
        self.pre("tu-1")
        self.post("tu-1", "agent-abc")
        self.assertEqual([i["dispatcher_agent_id"] for i in self.items(0)], ["agent-abc"])
        self.assertEqual([i["dispatcher_agent_id"] for i in self.items(1)], ["agent-abc"])
        rows = [r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "dispatcher_bound"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["data"]["claim_ids"], rows[0]["data"]["agent_id"], rows[0]["data"]["tool_use_id"]), (["c1", "c2"], "agent-abc", "tu-1"))

    def test_no_match_writes_nothing(self):
        self.pre("tu-1")
        before = open(self.abs, encoding="utf-8").read()
        self.post("tu-other", "agent-abc")
        self.assertEqual(open(self.abs, encoding="utf-8").read(), before)
        self.assertEqual([r for r in L.read_rows(self.root, "s1")[0] if r["kind"] == "dispatcher_bound"], [])

    def test_denied_launch_stays_null(self):
        self.pre("tu-1")
        self.post("tu-1", "", status="denied")                                       # no agent id, not async_launched
        self.assertEqual([i["dispatcher_agent_id"] for i in self.items(0)], [None])


if __name__ == "__main__":
    unittest.main()
