#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-author-register-gate.py when the author's dispatcher call was allowed unenforced (`hook_gap combo_unproved` for `subagent:Agent`, a
`child_launched` row and no `declared` row): the hook registers the claims of the task's claim file (`claims/<agent>-<slug>.yaml`) itself,
stamps each `claim_id` into that file, and blocks the stop once with the label -> id lines and dispatch prompt, so the registration needs
no deny delivery to the subagent. A claim file the hook cannot register is no silent allow: the stop is blocked once with the reason and
the return-block way out.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_register_from_yaml.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_register as CR  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
OWNER = "s1:a1"
ENTRY = ('  - claim: "{text}"\n    label: {label}\n    claim_kind: design_premise\n    criticality: critical\n'
         '    irreversible_downstream: false\n    downstream_agent: "implement"\n    evidence:\n      - "src/a.py:1"\n'
         '      - "cmd: grep -n cap src/a.py"\n')


def yaml_of(*pairs):
    return "claims:\n" + "".join(ENTRY.format(text=t, label=lb) for t, lb in pairs)


TWO = yaml_of(("The cache is bounded by the size cap", "cache-bounded"), ("The eviction order is oldest first", "evict-oldest"))


def feedback_line(reason):
    return json.dumps({"type": "user", "isMeta": True, "message": {"content": "SubagentStop hook feedback:\n" + reason}})


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "a.py"), "w", encoding="utf-8") as f:
            f.write("CAP = 4\n")
        self.yaml_rel = ".laiath/tasks/t1/claims/plan-batch.yaml"
        self.yaml_path = os.path.join(self.root, self.yaml_rel)

    def unintercepted(self, gap=True):
        """The ledger of a recorded plan author: the dispatcher launch went out, the gate wrote the unproved-combination gap and no claim row."""
        if gap:
            L.append(self.root, "s1", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def run_hook(self, claims=TWO, transcript_extra="", **payload):
        if claims is not None:
            with open(self.yaml_path, "w", encoding="utf-8") as f:
                f.write(claims)
        line = {"message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": self.yaml_rel}}]}}
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write((json.dumps(line) + "\n" if claims is not None else "") + transcript_extra)
        body = {"session_id": "s1", "agent_id": "a1", "agent_type": "plan", "cwd": self.root, "agent_transcript_path": tpath, **payload}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=30,
                           env={**os.environ, "CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def declared(self):
        return [r for r in self.rows() if r.get("kind") == "declared"]


class Case(Base):

    def test_unintercepted_dispatch_registers_the_claims_of_claims_yaml(self):
        self.unintercepted()
        out = json.loads(self.run_hook())
        self.assertEqual(out["decision"], "block")
        rows = self.declared()
        self.assertEqual([(r["claim_id"], r["owner"], r["data"]["label"]) for r in rows],
                         [("c1", OWNER, "cache-bounded"), ("c2", OWNER, "evict-oldest")])
        self.assertEqual(rows[0]["data"]["text"], "The cache is bounded by the size cap")
        fold = F.fold(self.rows(), time.time())
        self.assertEqual({c.claim_id: c.state for c in fold.claims.values()}, {"c1": "REGISTERED", "c2": "REGISTERED"})
        self.assertIn("cache-bounded -> c1 (REGISTERED)", out["reason"])
        self.assertIn("evict-oldest -> c2 (REGISTERED)", out["reason"])
        self.assertIn('"claim_id"', out["reason"])
        self.assertIn("hook-assigned", out["reason"])

    def test_r6_2_a_claim_file_registration_names_the_file_and_ids_command(self):
        """entries read from the claim file are named as such, and the reply names the ids command."""
        self.unintercepted()
        out = json.loads(self.run_hook())
        first_line = out["reason"].split("\n", 1)[0]
        self.assertIn("your claim file", first_line)
        self.assertNotIn("your dispatcher calls", first_line)
        self.assertIn("ids .laiath/tasks/t1 --prompt", out["reason"])

    def test_claim_ids_are_stamped_into_the_claim_file_with_no_id_map_file(self):
        self.unintercepted()
        self.run_hook()
        with open(self.yaml_path, encoding="utf-8") as f:
            entries, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        self.assertEqual([(e.get("label"), e.get("claim_id")) for e in entries],
                         [("cache-bounded", "c1"), ("evict-oldest", "c2")])
        task_dir = os.path.join(self.root, ".laiath", "tasks", "t1")
        self.assertEqual([f for f in os.listdir(task_dir) if f.endswith(".json") and f != "task.json"], [])
        self.assertEqual([f for f in os.listdir(os.path.join(task_dir, "claims")) if f.endswith(".json")], [])

    def test_a_label_that_looks_like_an_id_gets_a_plain_label(self):
        """The card example used `label: c1`, which the entry check refuses (`label_is_claim_id`): the hook must not copy it as a label."""
        self.unintercepted()
        out = json.loads(self.run_hook(claims=yaml_of(("The cache is bounded", "c1"), ("Eviction is FIFO", "C2"))))
        labels = [r["data"]["label"] for r in self.declared()]
        self.assertEqual(len(labels), 2)
        self.assertFalse(any(lb.lower().startswith("c") and lb[1:].isdigit() for lb in labels), labels)
        self.assertIn(" -> c1 (REGISTERED)", out["reason"])

    def test_the_second_stop_is_allowed_and_registers_nothing_more(self):
        self.unintercepted()
        first = json.loads(self.run_hook())
        n = len(self.declared())
        self.assertEqual(self.run_hook(transcript_extra=feedback_line(first["reason"]) + "\n"), "")
        self.assertEqual(len(self.declared()), n)

    def test_an_author_that_owns_a_claim_is_not_registered_again(self):
        self.unintercepted()
        L.append(self.root, "s1", "declared", "c1", OWNER, {"text": "t", "claim_kind": "other", "label": "x"})
        self.assertEqual(self.run_hook(), "")
        self.assertEqual(len(self.declared()), 1)

    def test_more_claims_than_the_batch_cap_are_all_registered_and_the_text_says_several_calls(self):
        self.unintercepted()
        out = json.loads(self.run_hook(claims=yaml_of(*[(f"Premise number {i} holds", f"premise-{i}") for i in range(1, 6)])))
        self.assertEqual(len(self.declared()), 5)
        self.assertIn("at most 3", out["reason"])
        self.assertIn("several", out["reason"])

    def stamped_ids(self):
        with open(self.yaml_path, encoding="utf-8") as f:
            entries, probs = CR.yaml_entries(f.read())
        self.assertEqual(probs, [])
        return [e.get("claim_id") for e in entries]

    def reason_prompts(self, reason):
        return re.findall(r"(```json\n.*?\n```\n\nCLAIM-BLOCKS: [^\n]+)", reason, flags=re.DOTALL)

    def test_rcs1a_the_registration_reply_carries_the_hook_built_blocks_not_yaml(self):
        """BD-1 / extra-3 / ( case 2): the block reason holds the hook-built reviewer block of each registered id, never the
        order to paste YAML from the claim file."""
        self.unintercepted()
        out = json.loads(self.run_hook())
        fold = F.fold(self.rows(), time.time())
        self.assertIn("CLAIM-BLOCKS: " + S.blocks_dir_rel("s1"), out["reason"])            # the blocks are hook-written files
        for cid in ("c1", "c2"):
            self.assertEqual(R.block_file_text(self.root, "s1", cid), R.reviewer_block(fold.dossier(cid)))
        self.assertNotIn("copied from your claim file", out["reason"])
        self.assertIn("Dispatch prompt:", out["reason"])

    def test_rcs1a_the_reply_holds_the_dispatch_prompt_the_gate_reads_as_an_id_batch(self):
        self.unintercepted()
        out = json.loads(self.run_hook())
        self.assertEqual(self.stamped_ids(), ["c1", "c2"])
        prompts = self.reason_prompts(out["reason"])
        self.assertEqual(len(prompts), 1)
        prompt = prompts[0]
        entries, bad = S.parse_entries(prompt, self.root)
        self.assertIsNone(bad)
        self.assertEqual((S.batch_kind(entries), [e["claim_id"] for e in entries]), ("ids", ["c1", "c2"]))
        fold = F.fold(self.rows(), time.time())
        self.assertTrue(prompt.endswith("\n\nCLAIM-BLOCKS: " + S.blocks_dir_rel("s1")), prompt)
        self.assertEqual(prompt, G.dispatch_prompt(fold, ["c1", "c2"], "s1"))      # one prompt format: the register gate's equals the gate's deny tail

    def test_rcs1a_more_ids_than_the_batch_cap_get_one_dispatch_prompt_per_call(self):
        self.unintercepted()
        out = json.loads(self.run_hook(claims=yaml_of(*[(f"Premise number {i} holds", f"premise-{i}") for i in range(1, 6)])))
        self.assertEqual(self.stamped_ids(), ["c1", "c2", "c3", "c4", "c5"])
        prompts = self.reason_prompts(out["reason"])
        self.assertEqual([[e["claim_id"] for e in S.parse_entries(p, self.root)[0]] for p in prompts], [["c1", "c2", "c3"], ["c4", "c5"]])

    def test_registered_ids_dispatched_by_id_open_no_round_until_the_first_seat(self):
        """BD-2 + (c) + [T4]: under unproved fallback (`_CLAIM_TEST_UNPROVE`), a subagent's by-id call opens no round until
        the first reviewer seat; on the live proved path (`env={}`), the by-id call with intact block files writes `dispatched`."""
        self.unintercepted()
        out = json.loads(self.run_hook())
        prompt = self.reason_prompts(out["reason"])[0]
        rows = self.rows()
        now = time.time()
        payload = {"hook_event_name": "PreToolUse", "tool_name": "Agent", "session_id": "s1", "agent_id": "a1", "tool_use_id": "tu2",
                   "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": prompt}}
        r_live, specs_live = G.gate_decision(payload, rows, F.fold(rows, now), now, root=self.root, env={})
        self.assertEqual((r_live["decision"], [s[0] for s in specs_live]), ("allow", ["dispatched", "dispatched"]))
        result, specs = G.gate_decision(payload, rows, F.fold(rows, now), now, root=self.root, env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
        self.assertEqual(result["decision"], "allow", result)
        self.assertFalse(any(s[0] == "dispatched" for s in specs), specs)
        rows = L.pseudo_rows(rows, specs, now)
        fold = F.fold(rows, now)
        self.assertEqual({c.claim_id: c.state for c in fold.claims.values()}, {"c1": "REGISTERED", "c2": "REGISTERED"})
        launch = {"hook_event_name": "PreToolUse", "tool_name": "Agent", "session_id": "s1", "agent_id": "d1", "agent_type": "claim-audit-dispatcher",
                  "tool_use_id": "tu3", "tool_input": {"subagent_type": "claim-reviewer",
                                                       "prompt": R.reviewer_prompt([fold.dossier("c1"), fold.dossier("c2")], 1)}}
        result, specs = G.gate_decision(launch, rows, fold, now, root=self.root, env={})
        self.assertEqual(result["decision"], "allow", result)
        self.assertEqual([s[0] for s in specs], ["dispatched", "dispatched", "reviewer_launched", "reviewer_launched"])
        fold = F.fold(L.pseudo_rows(rows, specs, now), now)
        self.assertEqual({c.claim_id: (c.state, c.votes.get(1)) for c in fold.claims.values()}, {"c1": ("PENDING", 1), "c2": ("PENDING", 1)})

    def test_an_unreadable_claims_yaml_is_blocked_once_with_the_return_block_way_out(self):
        """No silent allow while `subagent:Agent` is unproved: the entry has no evidence, so the hook cannot register it."""
        self.unintercepted()
        out = json.loads(self.run_hook(claims='claims:\n  - claim: "The cache is bounded by the size cap"\n    label: cache-bounded\n'))
        self.assertEqual(out["decision"], "block")
        self.assertIn("`claims` array", out["reason"])
        self.assertIn("do not repeat the dispatcher call", out["reason"])
        self.assertIn("missing", out["reason"])
        self.assertEqual(self.declared(), [])
        self.assertTrue(any(r.get("kind") == "hold_block" and (r.get("data") or {}).get("kind") == "register-gate" for r in self.rows()))
        again = self.run_hook(claims='claims:\n  - claim: "The cache is bounded by the size cap"\n    label: cache-bounded\n',
                              transcript_extra=feedback_line(out["reason"]) + "\n")
        self.assertEqual(again, "")

    def test_no_claims_yaml_at_all_after_an_unintercepted_call_is_blocked_once(self):
        self.unintercepted()
        out = json.loads(self.run_hook(claims=None))
        self.assertEqual(out["decision"], "block")
        self.assertIn("`claims` array", out["reason"])

    def test_without_the_unproved_gap_the_unintercepted_launch_still_steps_aside(self):
        """Kept earlier behavior: the launch alone (no `combo_unproved` row) is the return-block path of `claim-author-hold`."""
        self.unintercepted(gap=False)
        self.assertEqual(self.run_hook(), "")
        self.assertEqual(self.declared(), [])

    def test_a_refused_dispatch_is_not_an_unintercepted_launch(self):
        self.unintercepted()
        L.append(self.root, "s1", "reg_denied", None, OWNER, {"kind": "header"})
        self.assertEqual(len(self.declared()), 0)
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")
        self.assertEqual(self.declared(), [])           # REASON (repeat the corrected call), no registration by the hook


class OneDeciderPerStop(Base):
    """RC-S7 (extra-4, BD-3): `claim-author-hold` and `claim-author-register-gate` run in parallel on the same SubagentStop. When the register
    gate registers or blocks in that stop it is the one decider: the hold decision (`_claim_author.author_decision`, view key `register_gate`,
    built by the hold from this gate's own `decide`) gives no block and writes no row. The hold shell's reading of the rows written before
    the stop (either order of the two hooks) is pinned in `test_claim_author_hold_hook.py` (`TestOneDeciderShell`)."""

    def gate_module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("claim_author_register_gate", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def write_stop(self, claims=TWO):
        with open(self.yaml_path, "w", encoding="utf-8") as f:
            f.write(claims)
        line = {"message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": self.yaml_rel}}]}}
        return json.dumps(line) + "\n"

    def hold(self, text, rows=None):
        import _claim_author as A
        rg = self.gate_module()
        payload = {"session_id": "s1", "agent_id": "a1", "agent_type": "plan", "cwd": self.root}
        rows = self.rows() if rows is None else rows
        now = time.time()
        view = {"agent_type": "plan", "agent_id": "a1", "session_id": "s1", "report": "", "fs": None, "background": False, "waited": False,
                "reconcile_now": True, "root": self.root, "subagents_dir": None,
                "register_gate": lambda rs: rg.decide(payload, self.root, rs, text)[0]}
        return A.author_decision(view, rows, F.fold(rows, now), now)

    def test_unintercepted_registration_the_hold_yields(self):
        self.unintercepted()
        res, specs = self.hold(self.write_stop())
        self.assertEqual((res["decision"], res.get("why")), ("allow", "register-gate"))
        self.assertEqual(specs, [])

    def test_claims_yaml_written_and_no_claim_registered_gives_one_block(self):
        """no claims and a valid claim file, no dispatcher call: only the register gate blocks (its REASON)."""
        res, specs = self.hold(self.write_stop())
        self.assertEqual((res["decision"], res.get("why"), specs), ("allow", "register-gate", []))
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_after_the_registration_the_hold_judges_again(self):
        """Once the author owns declared claims the register gate allows (`registered`), so the hold decides the stop itself."""
        self.unintercepted()
        self.run_hook()
        res, specs = self.hold(self.write_stop())
        self.assertNotEqual(res.get("why"), "register-gate")
        self.assertEqual(res["decision"], "block")
        self.assertIn("hold_block", [s[0] for s in specs])


if __name__ == "__main__":
    unittest.main()
