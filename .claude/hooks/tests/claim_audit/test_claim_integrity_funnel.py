#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`claim_funnel.py integrity` (slice S6): the read-only audit. Seeded ledgers for W1 (declared-downstream mismatch), W2 (silent author return),
W5 (lost reviewer launch against a transcript), W22 (lock starvation), a sealed ledger with each kind of seal problem, a chain break, the exit
codes 0, 1 and 2, and no writes (no key created, no ledger file touched, no anchor written).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_funnel.py -v
"""
from __future__ import annotations

import hashlib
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

from _hookharness import HOOKS_DIR, REPO_ROOT, own_seal_key_placement  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_funnel as CF  # noqa: E402

FUNNEL = os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py")
T0 = time.time() - 1000


def tree(root):
    out = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            with open(p, "rb") as h:
                out[p] = hashlib.sha256(h.read()).hexdigest()
    return out


class Case(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.root = os.path.join(base, "proj")
        self.home = os.path.join(base, "home")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.home)
        old = os.environ.get("HOME")
        os.environ["HOME"] = self.home                                              # a test home of its own: the real one is never read or written
        own_seal_key_placement(self)                                                # no harness default key: the per-session keys of this home decide
        self.addCleanup(lambda: os.environ.__setitem__("HOME", old) if old is not None else os.environ.pop("HOME", None))

    def key(self, session="s1"):
        """Provision the per-session seal key of `session` under this test's project root (what the SessionStart provisioner does)."""
        path = L.key_path(session=session, root=self.root)
        self.assertTrue(path.startswith(os.path.join(self.root, ".laiath", ".claim-audit")), path)
        key = L.load_key(path, create=True)
        self.assertEqual(len(key), 32)
        return path

    def add(self, kind, cid, at, data, session="s1", owner="s1:main"):
        L.append(self.root, session, kind, cid, owner, data, at=at)

    def cli(self, *args):
        env = {k: v for k, v in os.environ.items() if k != "HOME"}
        env["HOME"] = self.home
        r = subprocess.run([sys.executable, "-I", "-B", FUNNEL, "integrity", "--root", self.root] + list(args), capture_output=True, env=env, timeout=60)
        return r.returncode, (json.loads(r.stdout) if r.stdout.strip() else None), r.stderr.decode()

    def declare(self, cid="c1", downstream="kernel-design-impl", at=T0, session="s1"):
        self.add("declared", cid, at, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": cid, "downstream": downstream}, session)


class TestIntegrity(Case):
    def test_a_clean_ledger_exits_zero_and_reports_nothing(self):
        self.key()                                                                  # the seal is on (CA-5): a session with its key is sealed and verifies
        self.declare()
        rc, out, _ = self.cli()
        self.assertEqual(rc, 0)
        self.assertEqual((out["sessions"], out["problems"], out["chain"], out["seals"], out["w1"]["count"]), (1, 0, {}, {}, 0))
        self.assertEqual(out["seal"], {"enabled": True, "key_available": True, "sealed_sessions": 1, "status": "verified"})

    def test_a_ledger_of_a_session_with_no_key_is_unverifiable_and_the_audit_creates_no_key(self):
        self.declare()                                                              # no key: the writer records a hook_gap row and writes unsealed
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["seal"]), (0, {"enabled": True, "key_available": False, "sealed_sessions": 0, "status": "unverifiable"}))
        self.assertFalse(os.path.exists(os.path.dirname(L.key_path(session="s1", root=self.root))), "the audit never creates a key or its folder")

    def test_each_session_is_verified_with_its_own_key(self):
        self.key("s1")
        self.key("s2")
        self.declare(session="s1")
        self.declare(session="s2")
        self.assertNotEqual(open(L.key_path(session="s1", root=self.root), "rb").read(), open(L.key_path(session="s2", root=self.root), "rb").read())
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["problems"], out["seals"], out["seal"]), (0, 0, {}, {"enabled": True, "key_available": True, "sealed_sessions": 2, "status": "verified"}))
        os.remove(L.key_path(session="s2", root=self.root))                                         # one session loses its key: that session alone is unverifiable
        rc, out, _ = self.cli()
        self.assertEqual((rc, sorted(out["seals"]), out["seal"]["key_available"], out["seal"]["status"]), (1, ["s2"], False, "unverifiable"))
        self.assertTrue(any(x.startswith("seal_key_unavailable") for x in out["seals"]["s2"]), out["seals"])

    def test_the_run_key_override_names_one_key_for_every_session(self):
        run_key = os.path.join(self.home, "run", "run.key")
        old = os.environ.get(L.KEY_FILE_ENV)
        os.environ[L.KEY_FILE_ENV] = run_key
        self.addCleanup(lambda: os.environ.__setitem__(L.KEY_FILE_ENV, old) if old is not None else os.environ.pop(L.KEY_FILE_ENV, None))
        self.assertEqual(len(L.load_key(run_key, create=True)), 32)
        self.declare(session="s1")
        self.declare(session="s2")
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["problems"], out["seal"]["status"], out["seal"]["sealed_sessions"]), (0, 0, "verified", 2))

    def test_w1_a_downstream_launch_against_an_open_claim_with_another_downstream(self):
        self.declare(downstream="kernel-design-impl")
        self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": "implement"})
        self.add("child_launched", None, T0 + 2, {"tool": "Bash", "child_type": "kernel-design-impl"})
        self.add("child_launched", None, T0 + 3, {"tool": "Bash", "child_type": "not-a-downstream-type"})
        rc, out, _ = self.cli()
        self.assertEqual(rc, 0)                                                     # a measure, not a problem
        self.assertEqual(out["w1"]["count"], 1)
        m = out["w1"]["mismatches"][0]
        self.assertEqual((m["session"], m["child_type"], m["open_claims"], m["declared_downstream"]), ("s1", "implement", ["c1"], ["kernel-design-impl"]))

    def test_w1_no_open_claim_is_no_mismatch(self):
        self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": "implement"})
        self.declare(at=T0 + 2)
        self.assertEqual(self.cli()[1]["w1"]["count"], 0)

    def test_w2_a_silent_author_return(self):
        self.declare()
        sub = os.path.join(self.home, "sub")
        os.makedirs(sub)
        for aid, typ in (("a1", "check"), ("a2", "kernel-design-impl"), ("a3", "implement")):
            open(os.path.join(sub, "agent-%s.jsonl" % aid), "w").close()
            with open(os.path.join(sub, "agent-%s.meta.json" % aid), "w") as f:
                json.dump({"agentType": typ}, f)
        self.add("declared", "c2", T0 + 5, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c2", "downstream": "none"}, owner="s1:a2")
        rc, out, _ = self.cli("--subagents-dir", sub)
        self.assertEqual(rc, 0)
        w2 = out["w2"]["s1"]
        self.assertEqual((w2["checked"], w2["silent"], w2["agents"]), (2, 1, [{"agent_id": "a1", "agent_type": "check"}]))

    def test_w2_an_unlistable_directory_is_not_auditable(self):
        self.declare()
        w2 = self.cli("--subagents-dir", os.path.join(self.home, "nope"))[1]["w2"]["s1"]
        self.assertIn("not_auditable", w2)

    def test_w5_a_lost_reviewer_launch(self):
        self.declare()
        self.add("reviewer_launched", "c1", T0 + 1, {"round": 1, "revision": 1, "launcher": "main", "vote": 1, "call": "tu-seen"})
        tp = os.path.join(self.home, "main.jsonl")
        lines = [{"message": {"content": [{"type": "tool_use", "name": "Agent", "id": i, "input": {"subagent_type": t}}]}}
                 for i, t in (("tu-seen", "claim-reviewer"), ("tu-lost", "claim-reviewer"), ("tu-other", "check"))]
        with open(tp, "w") as f:
            f.write("\n".join(json.dumps(x) for x in lines) + "\nnot json\n[1]\n")
        rc, out, _ = self.cli("--transcript", tp)
        self.assertEqual(rc, 0)
        self.assertEqual({k: out["w5"][k] for k in ("launches", "matched", "lost", "lost_ids")}, {"launches": 2, "matched": 1, "lost": 1, "lost_ids": ["tu-lost"]})
        self.assertEqual((out["w5"]["declared"], out["w5"]["dispatched"]), ("not_auditable", "not_auditable"))

    def test_w5_without_a_transcript_is_not_auditable(self):
        self.declare()
        self.assertEqual(self.cli()[1]["w5"]["not_auditable_reviewer"], "no --transcript")
        self.assertIn("transcript unreadable", self.cli("--transcript", os.path.join(self.home, "none"))[1]["w5"]["not_auditable_reviewer"])

    def test_w22_three_timeouts_is_starved_two_is_not(self):
        self.declare()
        for i in range(2):
            self.add("lock_timeout", None, T0 + 1 + i, {"attempted": "guard"})
        out = self.cli()[1]["w22"]
        self.assertEqual((out["timeouts"], out["starved"]), ({"s1": 2}, []))
        self.add("lock_timeout", None, T0 + 9, {"attempted": "guard"})
        out = self.cli()[1]["w22"]
        self.assertEqual((out["timeouts"], out["starved"], out["threshold"]), ({"s1": 3}, ["s1"], 3))

    def test_a_chain_break_exits_one(self):
        self.declare()
        self.declare("c2", at=T0 + 1)
        p = L.ledger_path(self.root, "s1")
        with open(p, encoding="utf-8") as f:
            text = f.read()
        with open(p, "w", encoding="utf-8") as f:
            f.write(text.replace('"label":"c1"', '"label":"cX"'))
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["problems"]), (1, 1))
        self.assertTrue(any(x.startswith("chain_break") for x in out["chain"]["s1"]))

    def test_a_ledger_with_a_forged_row_and_a_seal_mismatch_exits_one(self):
        self.key()
        self.declare()
        self.declare("c2", at=T0 + 1)
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["seal"]["sealed_sessions"], out["seal"]["key_available"]), (0, 1, True))
        p = L.ledger_path(self.root, "s1")
        rows, _ = L.read_rows(self.root, "s1")
        rows[0]["data"]["label"] = "forged"
        prev = L.ZERO
        with open(p, "w", encoding="utf-8") as f:                                   # an attacker recomputes the hash chain, never the seal
            for r in rows:
                r["prev"] = prev
                r.pop("h", None)
                r["h"] = L._hash(prev, r)
                prev = r["h"]
                f.write(json.dumps(r) + "\n")
        rc, out, _ = self.cli()
        self.assertEqual(rc, 1)
        self.assertEqual(out["chain"], {"s1": ["anchor_mismatch"]})                 # the unrewritten anchor; the seal names the row itself
        self.assertTrue(any(x.startswith("seal_mismatch") for x in out["seals"]["s1"]), out["seals"])

    def test_a_sealed_ledger_without_a_key_reports_the_key_problem(self):
        key_file = self.key()
        self.declare()
        os.remove(key_file)
        rc, out, _ = self.cli()
        self.assertEqual(rc, 1)
        self.assertTrue(any(x.startswith("seal_key_unavailable") for x in out["seals"]["s1"]), out["seals"])
        self.assertFalse(os.path.exists(key_file), "the audit never creates the key")

    def test_no_ledger_exits_two(self):
        rc, out, err = self.cli()
        self.assertEqual((rc, out), (2, None))
        self.assertIn("claim_funnel integrity:", err)
        self.declare()
        rc, _o, err = self.cli("--session", "other")
        self.assertEqual(rc, 2)

    def test_the_audit_writes_nothing(self):
        self.declare()
        self.add("lock_timeout", None, T0 + 1, {"attempted": "x"})
        before = tree(os.path.dirname(self.root))
        self.cli()
        self.cli("--session", "s1")
        self.assertEqual(tree(os.path.dirname(self.root)), before)

    def test_a_directory_as_a_session_file_does_not_crash_the_audit(self):
        self.declare()
        os.makedirs(os.path.join(L.ledger_dir(self.root), "weird.jsonl"))
        rc, out, err = self.cli()
        self.assertEqual((rc, out["chain"], out["errors"]), (1, {"weird": ["read_error:NotRegular"]}, {}), err)      # a chain problem of that name, never a crash

    def test_the_library_function_matches_the_cli(self):
        self.declare()
        self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": "implement"})
        a = CF.integrity(self.root)
        rc, out, _ = self.cli()
        self.assertEqual(json.loads(json.dumps(a, sort_keys=True)), out)


# ---- fix pass 1 (review round 1): forged field types, the closed set, the wall budget, the exit codes, W2 over one directory -------
class FakeClaim:
    def __init__(self, state, downstream):
        self.state, self.downstream = state, downstream


class FakeFold:
    def __init__(self, claims):
        self.claims = claims


class TestIntegrityFixPass1(Case):
    def run_main(self, *args):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = CF.main(["integrity", "--root", self.root] + list(args))
        return rc, out.getvalue(), err.getvalue()

    def test_w1_counts_only_claims_that_are_not_in_the_closed_set(self):
        from unittest import mock
        self.assertEqual(CF.F.CLOSED, {"PASS", "REFUTED", "DEFERRED", "CORRECTED"})
        rows = [{"seq": 1, "kind": "child_launched", "at": 1.0, "data": {"child_type": "implement"}}]
        for state, hits in (("PASS", 0), ("DEFERRED", 0), ("CORRECTED", 0), ("FAIL", 1), ("PENDING", 1), ("AWAITING_MAIN", 1), ("UNRESOLVED", 1)):
            with mock.patch.object(CF.F, "fold", lambda r, at, s=state: FakeFold({"c1": FakeClaim(s, "kernel-design-impl")})):
                found, capped = CF._w1(rows)
            self.assertEqual((len(found), capped), (hits, False), state)

    def test_w1_is_total_over_a_forged_child_type_and_data(self):
        rows = [{"kind": "child_launched", "data": {"child_type": t}} for t in (["implement"], {"a": 1}, 5, None, True, 1.5)]
        rows += [{"kind": "child_launched", "data": d} for d in ([1], None, "x", 7)] + [{"kind": "child_launched"}, {"kind": 5}]
        self.assertEqual(CF._w1(rows), ([], False))

    def test_the_owner_set_holds_only_strings(self):
        rows = [{"kind": "declared", "owner": o} for o in (["s1", "a1"], {"a": 1}, 5, None, "s1:a1")] + [{"kind": "verdict", "owner": "s1:x"}, {"kind": "declared"}]
        self.assertEqual(CF._owners(rows), {"s1:a1"})

    def test_w1_stops_at_the_child_row_cap_and_at_the_wall_budget_and_says_so(self):
        from unittest import mock
        rows = [{"seq": i, "kind": "child_launched", "at": 1.0, "data": {"child_type": "implement"}} for i in range(CF.CHILD_ROWS_CAP + 5)]
        with mock.patch.object(CF.F, "fold", lambda r, at: FakeFold({"c1": FakeClaim("FAIL", "kernel-design-impl")})):
            found, capped = CF._w1(rows)
            self.assertEqual((len(found), capped), (CF.CHILD_ROWS_CAP, True))
            found, capped = CF._w1(rows[:3], time.monotonic() - 1)
            self.assertEqual((found, capped), ([], True))
            found, capped = CF._w1(rows[:3], time.monotonic() + 100)
            self.assertEqual((len(found), capped), (3, False))

    def test_a_forged_child_type_and_owner_do_not_crash_the_audit(self):
        self.declare()
        for t in (["implement"], {"a": 1}, 5):
            self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": t})
        self.add("declared", "c2", T0 + 5, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c2", "downstream": "none"}, owner=["s1", "a1"])
        rc, out, err = self.cli()
        self.assertEqual((rc, out["errors"], out["w1"]["count"], out["incomplete"]), (0, {}, 0, False), err)

    def test_the_wall_budget_cuts_the_measures_and_the_audit_says_incomplete_with_exit_three(self):
        self.declare()
        self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": "implement"})
        old = CF.INTEGRITY_WALL_S
        CF.INTEGRITY_WALL_S = -1.0
        try:
            out = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
            rc, text, _err = self.run_main()
        finally:
            CF.INTEGRITY_WALL_S = old
        self.assertEqual((out["incomplete"], out["sessions"], out["w1"]["count"], out["w2"], out["problems"]), (True, 1, 0, {}, 0))
        self.assertEqual(rc, 3)
        self.assertTrue(json.loads(text)["incomplete"])
        self.assertEqual((CF.INTEGRITY_WALL_S, self.cli()[0]), (20.0, 0))

    def test_an_audit_error_has_its_own_exit_code_and_a_chain_problem_wins_over_it(self):
        from unittest import mock
        self.declare()
        with mock.patch.object(CF.L, "verify_seals", side_effect=RuntimeError("boom")):
            rc, text, _err = self.run_main()
        self.assertEqual((rc, json.loads(text)["errors"], json.loads(text)["problems"]), (3, {"s1": "RuntimeError"}, 0))
        with mock.patch.object(CF.L, "load_key", side_effect=OSError("nokey")):
            rc, text, err = self.run_main()
        self.assertEqual((rc, text), (3, ""))
        self.assertIn("audit error: OSError", err)
        self.declare("c2", at=T0 + 1)
        p = L.ledger_path(self.root, "s1")
        with open(p, encoding="utf-8") as f:
            body = f.read()
        with open(p, "w", encoding="utf-8") as f:
            f.write(body.replace('"label":"c1"', '"label":"cX"'))
        with mock.patch.object(CF.L, "verify_seals", side_effect=RuntimeError("boom")):
            rc, text, _err = self.run_main()
        self.assertEqual((rc, json.loads(text)["problems"], json.loads(text)["errors"]), (1, 1, {"s1": "RuntimeError"}))
        self.assertEqual(self.run_main("--session", "nope")[0], 2)

    def test_one_broken_session_does_not_hide_the_others(self):
        from unittest import mock
        self.declare(session="s1")
        self.declare(session="s2")
        with mock.patch.object(CF.L, "verify_seals", side_effect=[RuntimeError("boom"), []]):
            out = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
        self.assertEqual((out["sessions"], out["errors"], sorted(out["w2"])), (2, {"s1": "RuntimeError"}, ["s2"]))

    def test_w2_over_one_explicit_directory_counts_each_transcript_once_for_all_sessions(self):
        self.add("declared", "c1", T0, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c1", "downstream": "none"}, session="s1", owner="s1:a1")
        self.add("declared", "c9", T0, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c9", "downstream": "none"}, session="s2", owner="s2:a2")
        sub = os.path.join(self.home, "sub")
        os.makedirs(sub)
        for aid in ("a1", "a2", "a3"):
            open(os.path.join(sub, "agent-%s.jsonl" % aid), "w").close()
            with open(os.path.join(sub, "agent-%s.meta.json" % aid), "w") as f:
                json.dump({"agentType": "check"}, f)
        rc, out, err = self.cli("--subagents-dir", sub)
        self.assertEqual(rc, 0, err)
        self.assertEqual(out["w2"], {"*": {"checked": 3, "silent": 1, "agents": [{"agent_id": "a3", "agent_type": "check"}], "capped": False, "scope": "directory"}})
        rc, out, _err = self.cli("--subagents-dir", sub, "--session", "s1")                 # one session: its own transcripts, the per-session shape
        self.assertEqual((rc, sorted(out["w2"]), out["w2"]["s1"]["silent"], "scope" in out["w2"]["s1"]), (0, ["s1"], 2, False))

    def test_the_replay_doc_names_the_integrity_kind(self):
        self.assertIn("`integrity` runs `claim_integrity.guard_decision`", CF._replay_one.__doc__)
        self.assertIn("integrity", CF.REPLAY_KINDS)


    def test_the_audit_keeps_only_the_call_rows_of_a_session_for_w5(self):
        from unittest import mock
        self.declare()
        self.add("child_launched", None, T0 + 1, {"tool": "Bash", "child_type": "implement"})
        self.add("reviewer_launched", "c1", T0 + 2, {"round": 1, "revision": 1, "launcher": "main", "vote": 1, "call": "tu-1"})
        seen = []
        with mock.patch.object(CF, "_w5", side_effect=lambda rows_by_session, transcript: seen.append(rows_by_session) or {}):
            CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
        self.assertEqual({s: [r["kind"] for r in rows] for s, rows in seen[0].items()}, {"s1": ["reviewer_launched"]})


class TestIntegrityMeasureBudget(Case):
    def test_a_wall_budget_reached_while_a_session_is_measured_says_incomplete(self):
        from unittest import mock
        self.declare()
        jump = [0.0]
        real = time.monotonic

        def fake_w1(rows, deadline=None):
            jump[0] = 10000.0                                    # the clock passes the budget during the measure
            return [], False

        with mock.patch.object(CF.time, "monotonic", lambda: real() + jump[0]), mock.patch.object(CF, "_w1", fake_w1):
            out = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
        self.assertEqual((out["incomplete"], out["sessions"], out["errors"]), (True, 1, {}))


if __name__ == "__main__":
    unittest.main()
