#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-dispatch-gate.py as the harness runs it (`python -I -S`, stdin payload, exit 0): silent allow, the deny JSON, the rows
reaching the ledger, crash and kill fail-open, kill switch, canary-only registration.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_dispatch_gate_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_dispatch_gate_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")


def entry(**kw):
    e = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
         "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
    e.update(kw)
    return e


def read(*parts):
    with open(os.path.join(REPO_ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def skill(entries, sid="s1"):
    return {"session_id": sid, "tool_use_id": "t1", "tool_name": "Skill",
            "tool_input": {"skill": "claim-audit", "args": json.dumps(entries)}}


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def fault_recs(self, frag=None, mode="open"):
        """The `claim-dispatch-gate` records of the fault log under the test root (the proof the fault happened, now that open mode prints nothing)."""
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == "claim-dispatch-gate" and r["mode"] == mode and (frag is None or frag in r["msg"] or frag in r["exc_type"])]

    def run_hook(self, payload, env=None, raw=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "CLAIM_GATE_PROVE")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(env or {})
        t = time.time()
        r = subprocess.run([sys.executable, "-I", "-S", HOOK],
                           input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=e, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        self.assertLess(time.time() - t, 15)
        return r.stdout.decode()

    def rows(self, sid="s1"):
        return L.read_rows(self.root, sid)[0]


class TestHook(HookCase):
    def test_a_decide_or_ledger_fault_fails_open_with_a_visible_hook_error(self):      # (B-5)
        os.makedirs(L.ledger_dir(self.root))
        os.mkdir(L.ledger_path(self.root, "s1"))                    # the ledger path is a directory: an I/O fault in transact
        out = self.run_hook(skill([entry()]))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")                                   # failed open: no deny, no text
        self.assertEqual(len(self.fault_recs()), 1)                 # the ledger fault is in the log, not printed

    def test_valid_registration_denies_with_the_message_and_writes_declared(self):
        out = json.loads(self.run_hook(skill([entry()])))
        h = out["hookSpecificOutput"]
        self.assertEqual((h["hookEventName"], h["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertTrue(h["permissionDecisionReason"].startswith("claim-dispatch-gate: denied (registered) \u2014 "))
        self.assertIn("l1 -> c1 (REGISTERED)", h["permissionDecisionReason"])
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-dispatch-gate.py dropped the user-only systemMessage companion of a registered deny;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG (new assertion: no systemMessage; reason carries M1 text and the ids);
        # evidence: SID-009 M3/M4; action: test edited.
        self.assertNotIn("systemMessage", out)
        self.assertEqual([r["kind"] for r in self.rows()], ["declared"])

    def test_second_registered_denial_of_one_session_keeps_the_dispatch_prompt(self):
        """Telemetry 20261113 (RC-2): the second "registered" denial of a lineage was cut to the repeat form, which drops the id array the
        agent is told to resend; a payload-carrying denial keeps its full text."""
        import _claim_fold as F
        import _claim_gate as G
        on = {"LAIATH_HOOK_REPEAT_OFF": "0"}                         # the runner sets it to 1 for every test file; this test needs the repeat form
        self.run_hook(skill([entry()]), env=on)
        out = json.loads(self.run_hook(skill([entry(label="l2", claim="the queue is bounded")]), env=on))
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertTrue(reason.startswith("claim-dispatch-gate: denied (registered) \u2014 "), reason)
        self.assertNotIn(" again (", reason.split("\n")[0])
        self.assertIn(G.dispatch_prompt(F.fold(self.rows(), time.time()), ["c2"], "s1"), reason)

    def test_refusal_denies_and_writes_reg_denied_with_the_call(self):
        out = json.loads(self.run_hook(skill("no array")))
        self.assertIn("claim-dispatch-gate: denied (entry)", out["hookSpecificOutput"]["permissionDecisionReason"])
        r = self.rows()[0]
        self.assertEqual((r["kind"], r["data"]["kind"], r["data"]["call"]), ("reg_denied", "entry", "t1"))

    def test_eligible_second_dispatch_is_silent_and_writes_dispatched(self):
        import _claim_fold as F
        import _claim_gate as G
        self.run_hook(skill([entry()]))
        prompt = G.dispatch_prompt(F.fold(self.rows(), time.time()), ["c1"])     # the id array plus the hook-built block ( (b))
        self.assertEqual(self.run_hook({**skill([]), "tool_input": {"skill": "claim-audit", "args": prompt}}), "")
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched"])

    def test_second_dispatch_without_the_blocks_is_denied_blocks_missing_with_the_prompt(self):
        import _claim_fold as F
        import _claim_gate as G
        self.run_hook(skill([entry()]))
        out = json.loads(self.run_hook(skill([{"claim_id": "c1"}])))
        reason = out["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertTrue(reason.startswith("claim-dispatch-gate: denied (blocks_missing) \u2014 "), reason)
        self.assertIn(G.dispatch_prompt(F.fold(self.rows(), time.time()), ["c1"], "s1"), reason)     # the id-only prompt
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "reg_denied"])

    ID_ONLY = "```json\n[{\"claim_id\": \"c1\"}]\n```\n\nCLAIM-BLOCKS: .laiath/.claim-ledger/blocks/s1"

    def block_path(self, cid="c1"):
        return os.path.join(self.root, ".laiath", ".claim-ledger", "blocks", "s1", cid + ".txt")

    def test_block_files_match_render(self):
        """K1: a registration writes the hook-built block of each registered claim to the hook-owned block directory, and the
        id-only second call that names that directory is a conforming dispatch."""
        import _claim_fold as F
        import _claim_render as R
        self.run_hook(skill([entry()]))
        with open(self.block_path(), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), R.reviewer_block(F.fold(self.rows(), time.time()).dossier("c1")))
        self.assertEqual(self.run_hook({**skill([]), "tool_input": {"skill": "claim-audit", "args": self.ID_ONLY}}), "")
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched"])

    def test_a_changed_block_file_is_no_block(self):
        import _claim_fold as F
        import _claim_render as R
        self.run_hook(skill([entry()]))
        with open(self.block_path(), "w", encoding="utf-8") as fh:
            fh.write("--- claim c1 revision 1 ---\nclaim: something else\nevidence:\n- x\n")
        out = json.loads(self.run_hook({**skill([]), "tool_input": {"skill": "claim-audit", "args": self.ID_ONLY}}))
        self.assertTrue(out["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-dispatch-gate: denied (blocks_missing) \u2014 "))
        with open(self.block_path(), encoding="utf-8") as fh:          # the deny rewrote the file from the ledger: the retry works
            self.assertEqual(fh.read(), R.reviewer_block(F.fold(self.rows(), time.time()).dossier("c1")))
        self.assertEqual(self.run_hook({**skill([]), "tool_input": {"skill": "claim-audit", "args": self.ID_ONLY}}), "")

    def test_undecided_calls_are_silent_and_write_nothing(self):
        for p in ({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}},
                  {"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "research"}}):
            self.assertEqual(self.run_hook(p), "")
        self.assertEqual(self.rows(), [])

    def test_unproved_agent_combination_allows_silently_with_one_gap(self):
        # `subagent:Skill` remains unproved in `deny_delivery_proved`, while `subagent:Agent` is now proved + single-call allow!
        p_unproved = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill", "agent_id": "a1",
                      "tool_input": {"skill": "claim-audit", "args": json.dumps([entry()])}}
        self.assertEqual(self.run_hook(p_unproved), "")
        self.assertEqual(self.run_hook(p_unproved), "")
        rows = self.rows()
        self.assertEqual([(r["kind"], r["data"]["kind"]) for r in rows], [("hook_gap", "combo_unproved")])
        out = self.run_hook(p_unproved, env={"CLAIM_GATE_PROVE": "subagent:Skill"})
        self.assertIn("claim-dispatch-gate: denied (registered)", out)
        # Verify `subagent:Agent` now registers and injects updatedInput in a single call with zero env overrides
        p_sub_agent = {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": "a2",
                       "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([entry(label="l2", claim="subagent claim is bounded")])}}
        hso_sub = json.loads(self.run_hook(p_sub_agent))["hookSpecificOutput"]
        self.assertEqual(hso_sub["permissionDecision"], "allow")
        self.assertIn("c2", hso_sub["updatedInput"]["prompt"])

    def test_kill_switch_allows_and_records_flag_off_once(self):
        env = {"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}
        self.assertEqual(self.run_hook(skill([entry()]), env=env), "")
        self.assertEqual(self.run_hook(skill([entry()]), env=env), "")
        self.assertEqual([r["kind"] for r in self.rows()], ["flag_off"])

    def test_c2_spent_allows_a_would_be_refusal_and_writes_one_bypass_per_call(self):
        outs = [self.run_hook(dict(skill("no array"), tool_use_id=f"t{i}")) for i in range(5)]
        self.assertEqual([bool(o) for o in outs], [True, True, True, False, False])
        kinds = [r["kind"] for r in self.rows()]
        self.assertEqual(kinds, ["reg_denied"] * 3 + ["bypass"] * 2)      # one row per bypassed call (DEF-R3A-9)

    def test_bad_stdin_and_non_dict_payloads_fail_open_silently_or_with_a_signal(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_hook(None, raw="{not json"), "")
        self.assertEqual(len(self.fault_recs()), 1)                 # the malformed payload is recorded (open mode), not printed
        for raw in ("[]", "null", "5", '"x"', ""):
            self.assertNotIn("permissionDecision", self.run_hook(None, raw=raw))

    def test_unreadable_session_id_allows_and_writes_no_ledger(self):
        self.assertEqual(self.run_hook(skill([entry()], sid=None)), "")
        self.assertEqual(self.run_hook(skill([entry()], sid=["x"])), "")
        d = L.ledger_dir(self.root)
        self.assertEqual([f for f in os.listdir(d) if f.endswith(".jsonl") and f != "gaps.jsonl"] if os.path.isdir(d) else [], [])

    def test_internal_crash_fails_open_with_a_signal(self):
        out = self.run_hook(skill([entry()]), env={"LAIATH_HOOK_FAULT": NAME_FAULT})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-dispatch-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("HookFault")), 1)      # the injected fault happened: one open record (a silent pass leaves none)
        self.assertEqual(self.rows(), [])

    def test_non_utf8_payload_bytes_do_not_crash(self):
        raw = json.dumps(skill([entry()])).encode().replace(b"cache", b"ca\xff\xfe")
        e = os.environ.copy()
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=raw, capture_output=True,
                           env={**e, "CLAUDE_PROJECT_DIR": self.root}, timeout=30)
        self.assertEqual(r.returncode, 0)

    def test_chain_break_allows_and_writes_only_the_mirror_gap(self):
        self.run_hook(skill([entry()]))
        path = L.ledger_path(self.root, "s1")
        with open(path, "r+") as f:
            txt = f.read()
            f.seek(0)
            f.write(txt.replace("the cache is bounded", "the cache is unbounded"))
        out = self.run_hook(skill([entry(label="l2", claim="another claim")]))
        self.assertEqual(out, "")
        kinds = [r["kind"] for r in self.rows()]
        self.assertNotIn("reg_denied", kinds)

    def test_updated_input_allows_and_injects_prompt(self):
        import _claim_register as CR
        claims_rel = ".laiath/tasks/t-cur/claims/main-test.yaml"
        claims_abs = os.path.join(self.root, claims_rel)
        os.makedirs(os.path.dirname(claims_abs), exist_ok=True)
        open(os.path.join(os.path.dirname(os.path.dirname(claims_abs)), "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        with open(claims_abs, "w", encoding="utf-8") as fh:
            fh.write(
                'claims:\n'
                '  - claim: "the cache is bounded"\n'
                '    label: l1\n'
                '    claim_kind: other\n'
                '    criticality: routine\n'
                '    irreversible_downstream: false\n'
                '    downstream_agent: "none"\n'
                '    evidence:\n'
                '      - "cmd:pytest -q"\n'
            )
        payload = {
            "session_id": "s1",
            "tool_use_id": "t1",
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": f"CLAIMS-YAML: {claims_rel}"}
        }
        # Live default (zero CLAIM_GATE_PROVE* env vars needed) now performs single-call allow + updatedInput + additionalContext!
        out = self.run_hook(payload)
        obj = json.loads(out)
        hso = obj["hookSpecificOutput"]
        self.assertEqual((hso["hookEventName"], hso["permissionDecision"]), ("PreToolUse", "allow"))
        self.assertIn("updatedInput", hso)
        self.assertEqual(hso["updatedInput"]["prompt"], self.ID_ONLY)
        self.assertIn("l1 -> c1 (REGISTERED)", hso["additionalContext"])
        self.assertEqual([r["kind"] for r in self.rows()], ["declared"])              # no round opens at registration
        self.assertEqual(self.rows()[0]["data"].get("task"), ".laiath/tasks/t-cur")
        self.assertTrue(os.path.isfile(self.block_path()))
        with open(claims_abs, encoding="utf-8") as fh:
            stamped, probs = CR.yaml_entries(fh.read())
        self.assertEqual(probs, [])
        self.assertEqual([(e.get("label"), e.get("claim_id")) for e in stamped], [("l1", "c1")])

    def test_subtask_line_and_claims_yaml_line_register_together(self):
        task_dir = os.path.join(self.root, ".laiath", "tasks", "t-cur")
        os.makedirs(os.path.join(task_dir, "claims"), exist_ok=True)
        open(os.path.join(task_dir, "task.json"), "w", encoding="utf-8").close()   # a real task dir holds task.json
        body = ('claims:\n'
                '  - claim: "the cache is bounded"\n'
                '    label: l1\n'
                '    claim_kind: other\n'
                '    criticality: routine\n'
                '    irreversible_downstream: false\n'
                '    downstream_agent: "none"\n'
                '    evidence:\n'
                '      - "cmd:pytest -q"\n')

        def register(sid, slug, lines):
            rel = f".laiath/tasks/t-cur/claims/main-{slug}.yaml"
            with open(os.path.join(self.root, rel), "w", encoding="utf-8") as fh:
                fh.write(body)
            prompt = "\n".join(lines + [f"CLAIMS-YAML: {rel}"])
            payload = {"session_id": sid, "tool_use_id": "t1", "tool_name": "Agent",
                       "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": prompt}}
            return json.loads(self.run_hook(payload))["hookSpecificOutput"]

        # HOOK-CHANGE-TRIAGE test-gap: a SUBTASK line beside CLAIMS-YAML was never pinned; failure was "no test combined the two lines"; verdict: TEST-WRONG; evidence: the registration call with a SUBTASK line had no test.
        with_subtask = register("s1", "with-subtask", ["SUBTASK: t7"])
        self.assertEqual(with_subtask["permissionDecision"], "allow")                  # the extra line is no deny
        self.assertEqual(with_subtask["updatedInput"]["prompt"], self.ID_ONLY)
        self.assertIn("l1 -> c1 (REGISTERED)", with_subtask["additionalContext"])
        self.assertEqual([r["kind"] for r in self.rows("s1")], ["declared"])
        self.assertEqual(self.rows("s1")[0]["data"].get("task"), ".laiath/tasks/t-cur")
        # HOOK-CHANGE-TRIAGE test-gap: a SUBTASK line beside CLAIMS-YAML was never pinned; failure was "no test combined the two lines"; verdict: TEST-WRONG; evidence: the registration call with a SUBTASK line had no test.
        # control: the same prompt without the SUBTASK line registers identically (own session, so the ids restart at c1)
        control = register("s2", "no-subtask", [])
        self.assertEqual(control["permissionDecision"], "allow")
        self.assertEqual(control["updatedInput"]["prompt"], self.ID_ONLY.replace("blocks/s1", "blocks/s2"))
        self.assertEqual(control["additionalContext"], with_subtask["additionalContext"])
        self.assertEqual([r["kind"] for r in self.rows("s2")], ["declared"])
        self.assertEqual(self.rows("s2")[0]["data"].get("task"), ".laiath/tasks/t-cur")

    def test_hg006_reg_denied_carries_detail_and_dedupe_emits_telemetry_event(self):
        # 1) reg_denied row & telemetry event carry bounded `detail`
        bad_payload = {
            "session_id": "s1",
            "tool_use_id": "t-bad",
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([entry(claim_kind="not_a_kind")])},
        }
        out = self.run_hook(bad_payload)
        self.assertIn("denied", out)
        denied_rows = [r for r in self.rows() if r["kind"] == "reg_denied"]
        self.assertEqual(len(denied_rows), 1)
        self.assertIn("detail", denied_rows[0]["data"])
        self.assertIn("root_cause", denied_rows[0]["data"]["detail"])
        # 2) dedupe hit emits `claim.dedupe_hit` to `.laiath/telemetry/events.ndjson`
        good_payload = {
            "session_id": "s1",
            "tool_use_id": "t-ok1",
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([entry(label="d1")])},
        }
        self.run_hook(good_payload)
        dup_payload = {
            "session_id": "s1",
            "tool_use_id": "t-ok2",
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([entry(label="d1")])},
        }
        self.run_hook(dup_payload)
        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        self.assertTrue(os.path.isfile(ep))
        with open(ep, encoding="utf-8") as fh:
            evts = [json.loads(line) for line in fh if line.strip()]
        dedupes = [e for e in evts if e.get("event_name") == "claim.dedupe_hit"]
        self.assertEqual(len(dedupes), 1, evts)
        self.assertEqual(dedupes[0]["data"]["existing_id"], "c1")
        self.assertEqual(dedupes[0]["data"]["label"], "d1")


class TestRegistration(unittest.TestCase):
    def test_hook_is_registered_in_settings_once(self):
        canary = json.loads(read(".claude", "settings.json"))
        cmds = [(g["matcher"], _reg_text(h), h["timeout"]) for g in canary["hooks"]["PreToolUse"] for h in g["hooks"]]
        mine = [c for c in cmds if "claim-dispatch-gate.py" in c[1]]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0][0], "Agent|Task|Skill")
        self.assertIn("python -I -S", mine[0][1])
        self.assertTrue(mine[0][1].endswith(' -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-dispatch-gate.py'), mine[0][1])
        self.assertEqual(mine[0][2], 15)

    def test_hook_timeout_matches_the_schema_constant(self):
        import _claim_schema as S
        self.assertEqual(S.const("hook_timeouts_s")["claim-dispatch-gate"], 15)

    def test_readme_lists_the_hook(self):
        self.assertIn("claim-dispatch-gate.py", read(".claude", "hooks", "README.md"))


NAME_FAULT = "claim-dispatch-gate"

def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
