#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
W7 batch B3 (rows to ), one test group per row, each of which fails with its fix reverted (`revert-proof.py`):

   (F-5a) a `child_launched` row that answers a `step_denied` row of the same owner and type is no child (`_claim_author.non_audit_child`)
   (F-5d) the write observer classifies Bash `mode` with the guard library's read-only test (read-only commands logged as `write` before)
   (F-15) every author carries the Agent tool, so `claim-author-register-gate` blocks every author in `author_agents`

Run with:
    python3 .claude/hooks/tests/claim_audit/test_w7_b3_observer_author.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_w7_b3_observer_author.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import hashlib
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
import _claim_author as A  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

OBSERVER = os.path.join(HOOKS_DIR, "claim-write-observer.py")
REGISTER_GATE = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
OWNER = "s1:a1"


def row(seq, row_kind, owner=OWNER, **data):
    return {"seq": seq, "at": float(seq), "kind": row_kind, "claim_id": None, "owner": owner, "data": data}


def denied(seq, typ, owner=OWNER):
    return row(seq, "step_denied", owner, type=typ, blockers=[], standing=True, caller="subagent", kind="step_null_claims")


def launched(seq, typ, owner=OWNER):
    return row(seq, "child_launched", owner, tool="Agent", child_type=typ)


class TestPhantomChild(unittest.TestCase):
    """the observer writes `child_launched` for an Agent call that the step gate then denies; a waiting author must not count it."""

    def test_launch_after_a_deny_of_the_same_type_is_no_child(self):
        self.assertFalse(A.non_audit_child([denied(1, "scope"), launched(2, "scope")], OWNER, {}))

    def test_launch_without_a_deny_is_a_child(self):
        self.assertTrue(A.non_audit_child([launched(1, "scope")], OWNER, {}))

    def test_each_deny_cancels_one_launch_row_only(self):
        rows = [denied(1, "plan"), launched(2, "plan"), launched(3, "plan")]       # the second launch row has no deny: a real launch
        self.assertTrue(A.non_audit_child(rows, OWNER, {}))
        rows = [denied(1, "plan"), denied(2, "plan"), launched(3, "plan"), launched(4, "plan")]
        self.assertFalse(A.non_audit_child(rows, OWNER, {}))

    def test_a_deny_of_another_type_or_owner_cancels_nothing(self):
        self.assertTrue(A.non_audit_child([denied(1, "plan"), launched(2, "scope")], OWNER, {}))
        self.assertTrue(A.non_audit_child([denied(1, "scope", owner="s1:other"), launched(2, "scope")], OWNER, {}))

    def test_a_deny_after_the_launch_cancels_that_launch(self):
        """the observer and the step gate are parallel hooks; the launch row may come first."""
        self.assertFalse(A.non_audit_child([launched(1, "scope"), denied(2, "scope")], OWNER, {}))

    def test_the_result_does_not_depend_on_which_hook_wrote_first(self):
        for typ in ("scope", "plan"):
            for pair in ([launched(1, typ), denied(2, typ)], [denied(1, typ), launched(2, typ)]):
                self.assertFalse(A.non_audit_child(pair, OWNER, {}), pair)
            for rows in ([launched(1, typ), denied(2, typ), launched(3, typ)], [denied(1, typ), launched(2, typ), launched(3, typ)],
                         [launched(1, typ), launched(2, typ), denied(3, typ)]):
                self.assertTrue(A.non_audit_child(rows, OWNER, {}), rows)         # one deny, two launches: one real launch is left
        self.assertFalse(A.non_audit_child([launched(1, "plan"), launched(2, "plan"), denied(3, "plan"), denied(4, "plan")], OWNER, {}))

    def test_denied_launches_names_the_cancelled_row_indexes(self):
        self.assertEqual(A.denied_launches([launched(1, "plan"), denied(2, "plan"), launched(3, "plan")]), {0})
        self.assertEqual(A.denied_launches([denied(1, "plan"), launched(2, "plan"), launched(3, "plan")]), {1})
        self.assertEqual(A.denied_launches([launched(1, "plan"), launched(2, "plan"), denied(3, "plan")]), {1})
        self.assertEqual(A.denied_launches([launched(1, "plan"), denied(2, "scope")]), set())

    def test_background_signal_still_wins(self):
        self.assertTrue(A.non_audit_child([denied(1, "scope"), launched(2, "scope")], OWNER, {"background": True}))

    @staticmethod
    def at(r, t):
        r = dict(r)
        r["at"] = t
        return r

    def test_a_deny_pairs_with_the_launch_nearest_in_time_not_the_earlier_one(self):
        """a genuine launch right before the denied call's launch row stays a child (the author hold stays on)."""
        genuine, phantom, gate = self.at(launched(1, "plan"), 100.0), self.at(launched(2, "plan"), 200.0), self.at(denied(3, "plan"), 200.2)
        for rows in ([genuine, phantom, gate], [genuine, gate, phantom], [gate, genuine, phantom]):
            idx = A.denied_launches(rows)
            self.assertEqual({rows[i]["seq"] for i in idx}, {2}, rows)
            self.assertTrue(A.non_audit_child(rows, OWNER, {}), rows)

    def test_a_deny_with_no_launch_in_the_window_is_not_carried_over_to_a_later_launch(self):
        window = S.schema()["launch_pairing"]["DENY_PAIR_SECONDS"]
        self.assertEqual(window, 5)
        rows = [self.at(denied(1, "plan"), 100.0), self.at(launched(2, "plan"), 100.0 + window + 0.5)]
        self.assertEqual(A.denied_launches(rows), set())
        self.assertTrue(A.non_audit_child(rows, OWNER, {}))
        rows = [self.at(denied(1, "plan"), 100.0), self.at(launched(2, "plan"), 100.0 + window)]
        self.assertEqual(A.denied_launches(rows), {1})
        self.assertFalse(A.non_audit_child(rows, OWNER, {}))

    def test_a_tie_goes_to_the_earlier_launch_and_one_launch_row_is_cancelled_once(self):
        rows = [self.at(launched(1, "plan"), 198.0), self.at(launched(2, "plan"), 202.0), self.at(denied(3, "plan"), 200.0)]
        self.assertEqual(A.denied_launches(rows), {0})
        rows = [self.at(launched(1, "plan"), 100.0), self.at(denied(2, "plan"), 100.1), self.at(denied(3, "plan"), 100.2)]
        self.assertEqual(A.denied_launches(rows), {0})
        self.assertFalse(A.non_audit_child(rows, OWNER, {}))

    def test_a_row_without_a_finite_time_pairs_with_nothing(self):
        for bad in ("1", float("nan"), float("inf"), True, None):
            rows = [self.at(launched(1, "plan"), bad), self.at(denied(2, "plan"), 1.0)]
            self.assertEqual(A.denied_launches(rows), set(), bad)
            rows = [self.at(launched(1, "plan"), 1.0), self.at(denied(2, "plan"), bad)]
            self.assertEqual(A.denied_launches(rows), set(), bad)

    def test_fa5_non_audit_child_drops_a_malformed_row(self):
        """FA5: the usable-row filter drops a launch row whose `at` is a string, NaN or infinite, so it counts as no child; only `at: null` stays counted."""
        for bad in ("1", float("nan"), float("inf")):
            self.assertFalse(A.non_audit_child([self.at(launched(1, "plan"), bad)], OWNER, {}), bad)
        self.assertTrue(A.non_audit_child([self.at(launched(1, "plan"), None)], OWNER, {}))
        self.assertNotIn("the launch stays counted", A.denied_launches.__doc__)

    def test_fa6_dispatcher_launched_drops_a_malformed_row(self):
        """FA6: a dispatcher launch row whose `at` is a string, NaN or infinite is dropped by the usable-row filter and never counts as a launch; `at: null` counts."""
        for bad in ("1", float("nan"), float("inf")):
            self.assertFalse(A.dispatcher_launched([self.at(launched(1, "claim-audit-dispatcher"), bad)], OWNER), bad)
        self.assertTrue(A.dispatcher_launched([self.at(launched(1, "claim-audit-dispatcher"), None)], OWNER))
        self.assertIn("never counts as a launch", A.dispatcher_launched.__doc__)


class TestObserverMode(unittest.TestCase):
    """read-only commands of the ledger (the ones the replay logged as `write`) are `read`; real writes stay `write`."""

    SEQ82 = ('cd /home/u/p; ls -la .claim-ledger* 2>&1 | head; '
             'grep -n "ledger\\|LEDGER_DIR\\|by id\\|claim_id" .claude/hooks/claim-author-register-gate.py | head -20')
    SEQ83 = ('cd /home/u/p; sed -n 264,275p .claude/settings.json; ls -la .laiath/.claim-ledger 2>&1 | head; '
             'tail -c 1500 .laiath/.claim-ledger/gaps.jsonl 2>/dev/null')
    SEQ228 = "git rev-parse --show-toplevel && find / -maxdepth 4 -type d -name '.claim-ledger' 2>/dev/null | head"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.calls = 0
        os.makedirs(os.path.join(self.root, ".laiath"))

    def mode_of(self, command):
        self.calls += 1
        sid = "s%d" % self.calls                                   # one ledger per call: rows of earlier calls never mix in
        env = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        payload = {"session_id": sid, "tool_name": "Bash", "tool_input": {"command": command}}
        p = subprocess.run([sys.executable, "-I", "-S", OBSERVER], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        self.assertEqual(p.stdout.decode().strip(), "")
        rows = [r for r in L.read_rows(self.root, sid)[0] if r.get("kind") == "agent_write_attempt"]
        self.assertEqual(len(rows), 1, command)
        return rows[0]["data"]["mode"]

    def test_replayed_read_only_commands_are_read(self):
        for cmd in (self.SEQ82, self.SEQ83, self.SEQ228):
            self.assertEqual(self.mode_of(cmd), "read", cmd)

    def test_sed_n_alone_is_read_and_sed_i_is_write(self):
        self.assertEqual(self.mode_of("sed -n 1,5p .laiath/.claim-ledger/s1.jsonl"), "read")
        self.assertEqual(self.mode_of("sed -i s/a/b/ .laiath/.claim-ledger/s1.jsonl"), "write")

    def test_redirection_and_writers_stay_write(self):
        for cmd in ("echo '{}' >> .laiath/.claim-ledger/s1.jsonl", "ls .laiath/.claim-ledger > out.txt", "rm .laiath/.claim-ledger/s1.jsonl",
                    "cat .laiath/.claim-ledger/s1.jsonl | tee x", "touch .laiath/.claim-gates-off"):
            self.assertEqual(self.mode_of(cmd), "write", cmd)


class TestRcS3LaunchPairingAndCommandText(unittest.TestCase):
    """the observer rows carry the tool-use id and never the command text; a launch row of a call that a sibling hook denied is no launch."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.calls = 0
        os.makedirs(os.path.join(self.root, ".laiath"))

    def observe(self, tool, tool_input, **extra):
        self.calls += 1
        sid = "s%d" % self.calls
        env = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        payload = dict({"session_id": sid, "tool_name": tool, "tool_input": tool_input}, **extra)
        p = subprocess.run([sys.executable, "-I", "-S", OBSERVER], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual((p.returncode, p.stdout.decode().strip()), (0, ""), p.stderr.decode())
        return L.read_rows(self.root, sid)[0]

    def test_nf06_the_observer_rows_carry_the_tool_use_id(self):
        rows = self.observe("Agent", {"subagent_type": "claim-audit-dispatcher"}, tool_use_id="toolu_A1")
        self.assertEqual(rows[0]["data"]["tool_use_id"], "toolu_A1")
        rows = self.observe("Bash", {"command": "ls .laiath/.claim-ledger"}, tool_use_id="toolu_B2")
        self.assertEqual(rows[0]["data"]["tool_use_id"], "toolu_B2")
        rows = self.observe("Agent", {"subagent_type": "plan"})
        self.assertNotIn("tool_use_id", rows[0]["data"])                   # no id in the payload: no key, the fold falls back to adjacency

    @staticmethod
    def launch_row(seq, typ, tuid=None, at=None):
        d = {"tool": "Agent", "child_type": typ}
        if tuid:
            d["tool_use_id"] = tuid
        return {"seq": seq, "at": float(seq if at is None else at), "kind": "child_launched", "claim_id": None, "owner": OWNER, "data": d}

    @staticmethod
    def deny_row(seq, row_kind, call=None, at=None, **data):
        if call:
            data["call"] = call
        return {"seq": seq, "at": float(seq if at is None else at), "kind": row_kind, "claim_id": None, "owner": OWNER, "data": data}

    def test_nf06_a_launch_row_answered_by_a_reg_denied_row_of_the_same_call_is_no_launch(self):
        rows = [self.launch_row(1, "claim-audit-dispatcher", "t1"), self.deny_row(2, "reg_denied", "t1", kind="blocks_missing")]
        self.assertEqual(A.denied_launches(rows), {0})
        rows = [self.deny_row(1, "reg_denied", "t1", kind="blocks_missing"), self.launch_row(2, "claim-audit-dispatcher", "t1")]   # either order of the two hooks
        self.assertEqual(A.denied_launches(rows), {1})
        self.assertEqual(A.denied_launches([self.launch_row(1, "claim-audit-dispatcher", "t1"), self.deny_row(2, "reg_denied", "t9", kind="entry")]), set())

    def test_nf06_the_pairing_goes_by_the_call_id_not_by_time_when_both_rows_carry_one(self):
        """Two concurrent calls: the deny of t2 cancels the launch row of t2 even when the launch row of t1 is nearer in time."""
        rows = [self.launch_row(1, "plan", "t1", at=100.0), self.launch_row(2, "plan", "t2", at=200.0), self.deny_row(3, "step_denied", "t1", at=200.1, type="plan")]
        self.assertEqual({rows[i]["seq"] for i in A.denied_launches(rows)}, {1})
        rows = [self.launch_row(1, "plan", "t1", at=100.0), self.launch_row(2, "plan", "t2", at=100.1), self.deny_row(3, "reg_denied", "t2", at=100.0, kind="entry")]
        self.assertEqual({rows[i]["seq"] for i in A.denied_launches(rows)}, {2})

    def test_nf06_a_denied_dispatcher_launch_is_no_non_audit_child_and_a_second_launch_still_counts(self):
        rows = [self.launch_row(1, "plan", "t1"), self.deny_row(2, "reg_denied", "t1", kind="entry")]
        self.assertFalse(A.non_audit_child(rows, OWNER, {}))
        rows.append(self.launch_row(3, "plan", "t2"))
        self.assertTrue(A.non_audit_child(rows, OWNER, {}))

    def test_nf06_without_an_id_the_adjacency_rule_stays(self):
        rows = [self.launch_row(1, "scope"), self.deny_row(2, "step_denied", type="scope")]
        self.assertEqual(A.denied_launches(rows), {0})
        rows = [self.launch_row(1, "scope", "t1"), self.deny_row(2, "step_denied", type="scope")]          # an id on the launch only: the deny carries none, adjacency
        self.assertEqual(A.denied_launches(rows), {0})

    def test_extra6_a_bash_command_text_is_stored_nowhere_in_the_row(self):
        cmd = "PASSWORD=x ls .laiath/.claim-ledger && echo $PASSWORD"
        rows = self.observe("Bash", {"command": cmd}, tool_use_id="toolu_C3")
        self.assertEqual([r["kind"] for r in rows], ["agent_write_attempt"])
        data = rows[0]["data"]
        self.assertNotIn("PASSWORD", json.dumps(rows[0]))
        self.assertNotIn("echo $", json.dumps(data))
        self.assertEqual(data["sha256"], hashlib.sha256(cmd.encode("utf-8")).hexdigest())
        self.assertEqual(data["length"], len(cmd))
        self.assertEqual(data["programs"], ["ls", "echo"])
        self.assertEqual(data["tool"], "Bash")
        self.assertIn(data["mode"], ("read", "write"))

    def test_extra6_a_here_document_body_gives_no_program_name(self):
        cmd = "python3 - <<EOF\nhunter2secret\nEOF\nls .laiath/.claim-ledger"
        data = self.observe("Bash", {"command": cmd})[0]["data"]
        self.assertNotIn("hunter2secret", json.dumps(data))

    def test_extra6_the_marker_text_alone_leaves_no_command_text(self):
        data = self.observe("Bash", {"command": "CLAIM_GATE_BYPASS=*:9 TOKEN=abc python x.py"})[0]["data"]
        self.assertNotIn("TOKEN", json.dumps(data))
        self.assertNotIn("abc", json.dumps(data))
        self.assertEqual(data["programs"], ["python"])

    def test_r2_sfixclaim_4_a_token_typed_as_a_command_word_is_stored_as_the_placeholder(self):
        """`programs` keeps only a plain program name (at most 32 characters of a safe pattern, few digits); any other command
        word, such as a 40-character token on its own line or after `;`, is stored as the fixed placeholder `?`, never verbatim."""
        tok = "gh" + "p_0123456789abcdefghijABCDEFGHIJ012345"  # built at runtime: no token-shaped literal in the file
        for cmd in ("ls .laiath/.claim-ledger; " + tok, "ls .laiath/.claim-ledger\n" + tok):
            data = self.observe("Bash", {"command": cmd})[0]["data"]
            self.assertNotIn(tok, json.dumps(data))
            self.assertEqual(data["programs"], ["ls", "?"])
        for word in ("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6", "a" * 33):          # a 32-character hex key; a name over 32 characters
            data = self.observe("Bash", {"command": word + " .laiath/.claim-ledger"})[0]["data"]
            self.assertEqual(data["programs"], ["?"], word)
            self.assertNotIn(word, json.dumps(data))
        data = self.observe("Bash", {"command": "x86_64-linux-gnu-gcc-12 .laiath/.claim-ledger && python3.11 -V"})[0]["data"]
        self.assertEqual(data["programs"], ["x86_64-linux-gnu-gcc-12", "python3.11"])

    def test_r2_sfixclaim_4_no_field_of_an_observer_row_holds_a_typed_secret(self):
        """ sweep of the other fields: the one other agent-typed value a row keeps, the `child_type` of an Agent or Task call, is
        kept only as a plain agent name (else the placeholder `?`); the prompt is never stored; a Bash row has only `tool`, `mode`,
        `sha256`, `length` and `programs` (no command text)."""
        tok = "gh" + "p_0123456789abcdefghijABCDEFGHIJ012345"  # built at runtime: no token-shaped literal in the file
        for tool in ("Agent", "Task"):
            rows = self.observe(tool, {"subagent_type": tok, "prompt": tok}, tool_use_id="toolu_X1")
            self.assertNotIn(tok, json.dumps(rows))
            self.assertEqual((rows[0]["data"]["child_type"], rows[0]["data"]["tool_use_id"]), ("?", "toolu_X1"))
        for typ in ("claim-audit-dispatcher", "general-purpose", "Explore", "laiath:check", ""):
            self.assertEqual(self.observe("Agent", {"subagent_type": typ})[0]["data"]["child_type"], typ)
        data = self.observe("Bash", {"command": "echo " + tok + " > .laiath/.claim-ledger/x"})[0]["data"]
        self.assertNotIn(tok, json.dumps(data))
        self.assertEqual(sorted(data), ["length", "mode", "programs", "sha256", "tool"])

    def test_extra6_a_write_target_path_is_still_recorded(self):
        data = self.observe("Write", {"file_path": ".laiath/.claim-gates-off", "content": "PASSWORD=x"})[0]["data"]
        self.assertEqual((data["target"], data["mode"]), (".laiath/.claim-gates-off", "write"))
        self.assertNotIn("PASSWORD", json.dumps(data))


class TestRegisterGateAuthorTools(unittest.TestCase):
    """every author carries the Agent tool and is blocked by this gate with no claim."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def stop(self, agent):
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write("")
        # one owner per agent: the gate blocks an owner once, counted by its own ledger rows
        body = {"session_id": "s1", "agent_id": "a-" + agent, "agent_type": agent, "cwd": self.root, "agent_transcript_path": tpath}
        p = subprocess.run([sys.executable, "-I", "-S", REGISTER_GATE], input=json.dumps(body).encode(), capture_output=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def test_schema_has_no_excluded_authors(self):
        self.assertFalse(any(k.startswith("author_no_") for k in S.schema()))
        self.assertTrue(S.schema()["author_agents"])

    def test_every_author_carries_agent_tool(self):
        agents_dir = os.path.join(REPO_ROOT, ".claude", "agents")
        for agent in S.schema()["author_agents"]:
            with open(os.path.join(agents_dir, f"{agent}.md"), encoding="utf-8") as f:
                text = f.read()
            tools_line = next((ln for ln in text.splitlines() if ln.startswith("tools:")), "")
            tools = [t.strip() for t in tools_line.partition(":")[2].split(",")]
            self.assertIn("Agent", tools, agent)

    def test_an_author_with_the_agent_tool_and_no_claim_is_blocked(self):
        for agent in S.schema()["author_agents"]:
            out = json.loads(self.stop(agent))
            self.assertEqual(out["decision"], "block", agent)
            self.assertIn("claim-audit-dispatcher", out["reason"], agent)


if __name__ == "__main__":
    unittest.main()
