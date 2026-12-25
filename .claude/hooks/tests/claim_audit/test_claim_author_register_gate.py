#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-author-register-gate.py as the harness runs it (`python -I -S`, SubagentStop payload on stdin): an author agent (any agent of
`author_agents`, e.g. plan or red-team) that wrote a claim file (`claims/<agent>-<slug>.yaml`) with a claim and registered none is blocked once; an author that registered, wrote no claims, was
already blocked, is another agent type, or holds `stop_hook_active` is allowed; the hook is registered in settings.json.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_register_gate.py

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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
OWNER = "s1:a1"


def feedback_line(reason):
    """The transcript entry the harness writes for a hook's block feedback (a user entry, `isMeta` true, text `<hook> feedback:` + the reason)."""
    return json.dumps({"type": "user", "isMeta": True, "message": {"content": "SubagentStop hook feedback:\n" + reason}})


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json

    def run_hook(self, agent="plan", claims="- claim: the cache is bounded\n", transcript_extra="", **payload):
        rel = f".laiath/tasks/t1/claims/{agent}-batch.yaml"
        if claims is not None:
            with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
                f.write(claims)
        line = {"message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": rel}}]}}
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write((json.dumps(line) + "\n" if claims is not None else "") + transcript_extra)    # CA-1: no write line when no claim file was written
        body = {"session_id": "s1", "agent_id": "a1", "agent_type": agent, "cwd": self.root,
                "agent_transcript_path": tpath, **payload}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def test_blocks_plan_that_wrote_claims_and_registered_none(self):
        out = json.loads(self.run_hook())
        self.assertEqual(out["decision"], "block")
        self.assertIn("claim-audit-dispatcher", out["reason"])

    def test_a_block_writes_one_hook_deny_telemetry_line(self):
        """fix5-rest: the register-gate block is one `hook.deny` event in `.laiath/telemetry/events.ndjson` (the feed of the Hook errors table)."""
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        saved = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        try:
            out = json.loads(self.run_hook())
        finally:
            if saved is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = saved
        self.assertEqual(out["decision"], "block")
        with open(os.path.join(self.root, ".laiath", "telemetry", "events.ndjson"), encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        deny = [r for r in rows if r.get("event_name") == "hook.deny"]
        self.assertEqual(len(deny), 1)
        self.assertEqual((deny[0]["hook"], deny[0]["kind"]), ("claim-author-register-gate", "block"))

    def test_blocks_red_team_too(self):
        self.assertEqual(json.loads(self.run_hook(agent="red-team"))["decision"], "block")

    def test_allows_author_that_registered(self):
        L.append(self.root, "s1", "declared", "c1", OWNER, {"text": "t", "claim_kind": "other", "label": "c1"})
        self.assertEqual(self.run_hook(), "")

    def test_allows_when_the_dispatcher_call_went_out_unintercepted(self):
        """G1 (CA-10): REASON orders a dispatcher call; once one was launched and left no `declared` row, ordering it again cannot help, so the gate
        steps aside for `claim-author-hold` (the return-block path)."""
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        self.assertEqual(self.run_hook(), "")

    def test_a_refused_or_step_denied_dispatcher_call_does_not_step_aside(self):
        """a call the dispatch gate refused (`reg_denied`) or the step gate denied is no unintercepted launch: the gate still blocks with REASON."""
        L.append(self.root, "s1", "reg_denied", None, OWNER, {"kind": "header"})
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_a_step_denied_launch_does_not_step_aside(self):
        L.append(self.root, "s1", "step_denied", None, OWNER, {"kind": "x", "type": "claim-audit-dispatcher"})
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_a_non_audit_child_or_another_owner_launch_does_not_step_aside(self):
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "research", "tool": "Agent"})
        L.append(self.root, "s1", "child_launched", None, "s1:a2", {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_reason_names_the_way_out_after_an_unregistered_call(self):
        out = json.loads(self.run_hook())
        self.assertIn("do not repeat it", out["reason"])
        self.assertIn("`claims` array", out["reason"])

    def test_registration_by_another_owner_does_not_count(self):
        L.append(self.root, "s1", "declared", "c1", "s1:main", {"text": "t", "claim_kind": "other", "label": "c1"})
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_blocks_an_empty_claims_yaml_with_the_correction_text(self):
        out = self.run_hook(claims="claims: []\n")
        self.assertIn("`claims: []` is invalid", out)
        self.assertIn("ONE claim entry", out)

    def test_blocks_when_no_claims_yaml_was_written(self):
        # CA-1 (G15): a claim is mandatory, so an author that wrote no claims is blocked once with the no-claims text (was: allowed)
        out = json.loads(self.run_hook(claims=None, transcript_extra=""))
        self.assertEqual(out["decision"], "block")
        self.assertIn("registered no claim and wrote no claim file", out["reason"])

    def test_allows_repeat_stop(self):
        self.assertEqual(self.run_hook(stop_hook_active=True), "")
        fb = "claim-author-register-gate: blocked (claims-unregistered) \u2014 you wrote a claim file (`claims/<agent>-<slug>.yaml`) but registered no claim."
        self.assertEqual(json.loads(self.run_hook(transcript_extra=fb + "\n"))["decision"], "block")     # a quoted reason is no block
        self.assertEqual(self.run_hook(transcript_extra=fb + "\n"), "")        # the first block's ledger row allows the repeat

    def test_r2_ca4r2_3_multi_entry_text_states_the_batch_cap_and_several_calls(self):
        # a call holds 1 to `batch_cap` entries, so the text must not say "the one call" for a longer plan
        import _claim_schema as S
        cap = int(S.const("batch_cap"))
        reason = json.loads(self.run_hook())["reason"]
        self.assertIn("1 to %d entries" % cap, reason)
        self.assertIn("at most %d entries" % cap, reason)
        self.assertIn("in several such calls", reason)
        self.assertNotIn("Make the one call", reason)
        with open(HOOK, encoding="utf-8") as f:
            self.assertIn('_S.const("batch_cap")', f.read())                         # read through the module's constant access, not typed in

    def test_bare_gate_name_in_transcript_does_not_disarm_run2_marker_self_match(self):
        # run 2: CLAUDE.md names the gate, so every subagent transcript held the name and the gate never blocked
        out = self.run_hook(transcript_extra="CLAUDE.md: the claim-author-register-gate hook blocks a stop\n")
        self.assertEqual(json.loads(out)["decision"], "block")

    def test_feedback_text_without_a_ledger_row_does_not_end_the_hold(self):
        """a feedback entry in the transcript is no count (the ledger row is): with no `register-gate` row of the owner the stop is blocked."""
        fb = "[claim-author-register-gate] your claim file lists no claim, and `claims: []` is invalid."
        self.assertEqual(json.loads(self.run_hook(claims="claims: []\n", transcript_extra=feedback_line(fb) + "\n"))["decision"], "block")
        self.assertEqual(self.run_hook(claims="claims: []\n", transcript_extra=feedback_line(fb) + "\n"), "")

    def test_register_gate_one_block_per_owner_by_ledger(self):
        """the gate blocks an owner once, counted by its own `hold_block register-gate` rows in the ledger. The platform
        may store the first block as an attachment (`hook_blocking_error`, hand-written shape here) instead of a user hook-feedback entry, so
        the transcript is never the count: with one such row of this owner the next stop is allowed and writes nothing more."""
        L.append(self.root, "s1", "hold_block", None, OWNER, {"n": 1, "kind": "register-gate", "claims": []})
        L.append(self.root, "s1", "handed_to_main", None, OWNER, {"cause": "register-gate", "claims": []})
        att = json.dumps({"type": "attachment", "attachment": {"type": "hook_blocking_error", "hookEvent": "SubagentStop",
                                                              "blockingError": "[claim-author-register-gate] You wrote a claim file"}})
        self.assertEqual(self.run_hook(transcript_extra=att + "\n"), "")
        self.assertEqual(len([r for r in L.read_rows(self.root, "s1")[0] if r.get("kind") == "hold_block"]), 1)

    def test_register_gate_row_of_another_owner_does_not_count(self):
        L.append(self.root, "s1", "hold_block", None, "s1:a2", {"n": 1, "kind": "register-gate", "claims": []})
        L.append(self.root, "s1", "hold_block", None, OWNER, {"n": 1, "kind": "author-no-claim", "claims": []})
        self.assertEqual(json.loads(self.run_hook())["decision"], "block")

    def test_ignores_other_agent_types(self):
        self.assertEqual(self.run_hook(agent="implement"), "")      # CA-1: `check` is an author agent now (it was the "other type" here)

    def test_registered_in_settings(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            stops = json.load(f)["hooks"]["SubagentStop"]
        hit = [g for g in stops if re.fullmatch(g.get("matcher", ""), "plan") and re.fullmatch(g.get("matcher", ""), "red-team")
               and any("claim-author-register-gate.py" in _reg_text(h) for h in g["hooks"])]
        self.assertEqual(len(hit), 1)


INLINE = [
    {"claim": "The first-token logprobs read-out excludes EOS because the sampler masks it before log_softmax_topk", "label": "first-token logprobs exclude EOS",
     "claim_kind": "design_premise", "criticality": "critical", "irreversible_downstream": False, "downstream_agent": "plan",
     "evidence": ["src/state.rs:12", "cmd: grep -n eos src/state.rs"]},
    {"claim": "The ULT rows run cargo test with bare names plus --exact, so a test inside a module is filtered out and zero tests run",
     "label": "bare-name --exact runs zero tests", "claim_kind": "verification_result", "criticality": "critical",
     "irreversible_downstream": False, "downstream_agent": "plan", "evidence": ["src/state.rs:1"]},
]


def dispatcher_call(prompt, name="Agent"):
    """One assistant transcript line with an author's own `claim-audit-dispatcher` call (the shape of the archived red-team call P5: an inline,
    pretty-printed JSON array as the prompt; the entries above are hand-written, not archive text)."""
    return json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "toolu_x1", "name": name,
         "input": {"subagent_type": "claim-audit-dispatcher", "description": "register claims", "prompt": prompt}}]}})


class InlineCall(unittest.TestCase):
    """an author whose own dispatcher call was not intercepted (`hook_gap combo_unproved subagent:Agent`) and who wrote no
    claim file (red-team never does) is registered at its stop from the entries of that call, read with the gate's one parser."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "state.rs"), "w", encoding="utf-8") as f:
            f.write("// eos\n" * 20)
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/t1\n")
        L.append(self.root, "s1", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def run_hook(self, transcript, agent="red-team"):
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(transcript)
        body = {"session_id": "s1", "agent_id": "a1", "agent_type": agent, "cwd": self.root, "agent_transcript_path": tpath}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=30,
                           env={**os.environ, "CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def declared(self):
        return [r for r in L.read_rows(self.root, "s1")[0] if r.get("kind") == "declared"]

    def test_unintercepted_reads_inline_dispatcher_prompt(self):
        out = json.loads(self.run_hook(dispatcher_call(json.dumps(INLINE, indent=2)) + "\n"))
        self.assertEqual(out["decision"], "block")
        rows = self.declared()
        self.assertEqual([(r["claim_id"], r["owner"], r["data"]["label"]) for r in rows],
                         [("c1", OWNER, "first-token logprobs exclude EOS"), ("c2", OWNER, "bare-name --exact runs zero tests")])
        self.assertIn("first-token logprobs exclude EOS -> c1 (REGISTERED)", out["reason"])
        self.assertIn("CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1", out["reason"])
        task_dir = os.path.join(self.root, ".laiath", "tasks", "t1")
        self.assertEqual([f for f in os.listdir(task_dir) if f.endswith(".json") and f != "task.json"], [])

    def test_r6_2_the_reply_names_the_dispatcher_call_and_the_ids_command(self):
        """entries taken from the author's dispatcher call are not called a claim file, and the reply names the ids command."""
        prompt = "Task .laiath/tasks/t1\n\n```json\n" + json.dumps(INLINE) + "\n```"
        out = json.loads(self.run_hook(dispatcher_call(prompt) + "\n"))
        first_line = out["reason"].split("\n", 1)[0]
        self.assertIn("claim-audit-dispatcher call", first_line)
        self.assertNotIn("your claim file", first_line)
        self.assertIn("ids .laiath/tasks/t1 --prompt", out["reason"])
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, ".laiath", "tasks", "t1")) if f.endswith(".json") and f != "task.json"], [])

    def test_r6_2_no_task_uses_placeholder_in_ids_command(self):
        """with no task named, the ids command hint uses `<task>` and no json map file is written."""
        os.remove(os.path.join(self.root, ".laiath", ".current-task"))
        out = json.loads(self.run_hook(dispatcher_call(json.dumps(INLINE)) + "\n"))
        self.assertIn("ids <task> --prompt", out["reason"])
        self.assertIn("c1 (REGISTERED)", out["reason"])
        self.assertNotIn("your claim file", out["reason"].split("\n", 1)[0])
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, ".laiath", "tasks", "t1")) if f.endswith(".json") and f != "task.json"], [])

    def test_a_repeated_inline_call_registers_each_entry_once(self):
        line = dispatcher_call(json.dumps(INLINE)) + "\n"
        self.assertEqual(json.loads(self.run_hook(line + line))["decision"], "block")
        self.assertEqual(len(self.declared()), 2)

    def test_inline_entry_without_label_is_refused(self):
        bad = [dict(INLINE[0])]
        del bad[0]["label"]
        out = json.loads(self.run_hook(dispatcher_call(json.dumps(bad)) + "\n"))
        self.assertEqual(out["decision"], "block")
        self.assertIn("went out but registered no claim and issued you no id", out["reason"])
        self.assertIn("label", out["reason"].split("Problem:", 1)[1])
        self.assertEqual(self.declared(), [])                        # no label is invented

    def test_inline_claims_yaml_path_form(self):
        yaml = ("claims:\n  - claim: \"The cache is bounded by the size cap of the store\"\n    label: cache-bounded\n    claim_kind: design_premise\n"
                "    criticality: routine\n    irreversible_downstream: false\n    downstream_agent: \"none\"\n    evidence:\n      - \"src/state.rs:1\"\n")
        rel = ".laiath/tasks/t1/claims/red-team-batch.yaml"
        ypath = os.path.join(self.root, rel)
        with open(ypath, "w", encoding="utf-8") as f:
            f.write(yaml)
        out = json.loads(self.run_hook(dispatcher_call(f"CLAIMS-YAML: {rel}") + "\n"))
        self.assertIn("cache-bounded -> c1 (REGISTERED)", out["reason"])
        self.assertEqual([r["data"]["label"] for r in self.declared()], ["cache-bounded"])
        with open(ypath, encoding="utf-8") as f:
            self.assertIn("claim_id: c1", f.read())

    def test_an_id_only_dispatch_is_no_registration(self):
        out = json.loads(self.run_hook(dispatcher_call("```json\n[{\"claim_id\": \"c1\"}]\n```\n\nCLAIM-BLOCKS: x") + "\n"))
        self.assertIn("no claim entry found in your dispatcher calls or a claim file", out["reason"])
        self.assertEqual(self.declared(), [])

    def test_claims_yaml_prefix_mismatch_refused(self):
        """Caller `check` sending `claims/red-team-x.yaml` and `main` sending `claims/profiling-x.yaml` are both refused `claims-yaml-prefix`."""
        yaml = ("claims:\n  - claim: \"The cache is bounded by the size cap of the store\"\n    label: cache-bounded\n    claim_kind: design_premise\n"
                "    criticality: routine\n    irreversible_downstream: false\n    downstream_agent: \"none\"\n    evidence:\n      - \"src/state.rs:1\"\n")
        for rel in (".laiath/tasks/t1/claims/red-team-x.yaml", ".laiath/tasks/t1/claims/profiling-x.yaml"):
            with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
                f.write(yaml)
        dispatch_hook = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
        env = {**os.environ, "CLAUDE_PROJECT_DIR": self.root}
        # 1) Subagent `check` sending `claims/red-team-x.yaml` through dispatch gate and register gate
        check_payload = {
            "hook_event_name": "PreToolUse", "tool_name": "Agent", "session_id": "s1",
            "agent_id": "chk1", "agent_type": "check", "tool_use_id": "tu-chk", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": "CLAIMS-YAML: .laiath/tasks/t1/claims/red-team-x.yaml"},
        }
        p1 = subprocess.run([sys.executable, "-I", "-S", dispatch_hook], input=json.dumps(check_payload).encode(),
                            capture_output=True, timeout=30, env=env)
        self.assertEqual(p1.returncode, 0, p1.stderr)
        d1 = json.loads(p1.stdout.decode())["hookSpecificOutput"]
        self.assertEqual(d1["permissionDecision"], "deny")
        self.assertIn("claims-yaml-prefix", d1["permissionDecisionReason"])

        rg_out = json.loads(self.run_hook(dispatcher_call("CLAIMS-YAML: .laiath/tasks/t1/claims/red-team-x.yaml") + "\n", agent="check"))
        self.assertEqual(rg_out["decision"], "block")
        self.assertIn("claims-yaml-prefix", rg_out["reason"])

        # 2) Main sending `claims/profiling-x.yaml` through dispatch gate
        main_payload = {
            "hook_event_name": "PreToolUse", "tool_name": "Agent", "session_id": "s1",
            "tool_use_id": "tu-main", "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": "CLAIMS-YAML: .laiath/tasks/t1/claims/profiling-x.yaml"},
        }
        p2 = subprocess.run([sys.executable, "-I", "-S", dispatch_hook], input=json.dumps(main_payload).encode(),
                            capture_output=True, timeout=30, env=env)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        d2 = json.loads(p2.stdout.decode())["hookSpecificOutput"]
        self.assertEqual(d2["permissionDecision"], "deny")
        self.assertIn("claims-yaml-prefix", d2["permissionDecisionReason"])
        self.assertEqual(self.declared(), [])


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
