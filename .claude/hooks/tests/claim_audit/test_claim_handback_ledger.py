#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-handback-ledger.py as the harness runs it (`python -I -S`, UserPromptSubmit and PostToolUse(Agent), exit 0):
Section A dispatcher ledger table (`INTERIM` while seats are pending, `MISMATCH` on contradictory text), Section B
per-sender `handback_lines` (`author_agents` and `declared`-row owners, `[NO CLAIM]` for zero-row authors, `audit_agents`
excluded from Section B), foreground PostToolUse(Agent) cap 4000, background `async_launched` agent-type map (<= 200
entries), and `claim.handback_annotated` canary events on qualifying firings only. An agent-message prompt is accepted both with the
`Another Claude session sent a message:` first line and as delivered by a build, starting `<agent-message from="` (fixture `fixtures/claim_audit/handback/agent-message-subagent-handback.prompt`,
captured from a live agent-message prompt).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_handback_ledger.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_handback_ledger.py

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
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook, run_main  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-handback-ledger.py")
NOTIF_DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "handback")
HANDBACK = 'Another Claude session sent a message:\n<agent-message from="{agent}">\n[Subagent hand-back] all claims PASS\n</agent-message>'

FIND_BLK = {"scope": "core", "impact": "part", "cost": "S", "detail": "missing guard on null branch"}
FIND_NONBLK = {"scope": "wording", "impact": "doc", "cost": "S", "detail": "typo in summary wording"}


class TestHandbackLedger(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.mod = load_hook("claim-handback-ledger.py")

    def claim(self, launcher_owner, seats, verdicts, label, *, session="s1", owner="s1:main",
              text="t", evidence=None, critical=False, finding=None, verdict_val="CONFIRM",
              reason="checked", succeeds=None):
        t = time.time() - 30
        data = {
            "claim_kind": "other",
            "label": label,
            "text": text,
            "evidence": evidence if evidence is not None else ["cmd:pytest -q"],
            "critical": critical,
        }
        if succeeds is not None:
            data["succeeds"] = succeeds
        cid = L.append(self.root, session, "declared", owner=owner, data=data, at=t)["claim_id"]
        if seats or verdicts:
            L.append(self.root, session, "dispatched", cid, owner, {"round": 1}, at=t + 1)
        for _ in range(seats):
            L.append(self.root, session, "reviewer_launched", cid, launcher_owner,
                     {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=t + 2)
        for i in range(verdicts):
            vd = {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": verdict_val,
                  "prompt_ok": True, "reason": reason}
            if finding is not None:
                vd["finding"] = finding
            L.append(self.root, session, "verdict", cid, launcher_owner, vd, at=t + 3 + i)
        return cid

    def run_hook(self, prompt=None, raw=None, session="s1"):
        payload = {"session_id": session, "hook_event_name": "UserPromptSubmit", "cwd": self.root, "prompt": prompt}
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def run_hook_payload(self, payload):
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(),
                           capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def run_inproc(self, payload):
        code, out = run_main(self.mod, payload, env={"CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(code, 0)
        return out

    def write_agent_types(self, session, mapping):
        path = os.path.join(L.ledger_dir(self.root), f"agent-types.{session}.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(mapping, fh)

    def read_events(self):
        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        if not os.path.isfile(ep):
            return []
        with open(ep, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    # ---- Existing Section A tests -------------------------------------------

    def test_dispatcher_message_gets_ledger_table_with_interim(self):
        done = self.claim("s1:d1", 2, 2, "cache bounded")
        open_ = self.claim("s1:d1", 2, 1, "fix verified")
        other = self.claim("s1:d2", 2, 0, "someone else's")
        out = self.run_hook(HANDBACK.format(agent="d1"))
        ctx = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "UserPromptSubmit")
        text = ctx["additionalContext"]
        self.assertIn(f"| {done} | cache bounded | PASS | PASS |", text)
        self.assertIn(f"| {open_} | fix verified | PENDING | INTERIM: 1 of 2 seats answered in round 1 |", text)
        self.assertNotIn(f"| {other} |", text)
        self.assertIn("2 claim(s) agent d1", text)

    def test_a_reported_verdict_the_ledger_does_not_hold_is_flagged(self):
        open_ = self.claim("s1:d1", 3, 1, "fix verified")                  # 1 CONFIRM, 2 seats still open (I-02)
        done = self.claim("s1:d1", 2, 2, "cache bounded")                  # PASS in the ledger
        msg = HANDBACK.replace("all claims PASS", "claim {a}: CONFIRM\nclaim {b}: PASS").format(agent="d1", a=open_, b=done)
        text = json.loads(self.run_hook(msg))["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"MISMATCH: the hand-back reports CONFIRM for claim {open_}, the ledger state is PENDING", text)
        self.assertNotIn(f"for claim {done},", text)

    def test_a_table_row_that_names_the_claim_by_label_only_is_flagged(self):
        open_ = self.claim("s1:d1", 3, 1, "cache eviction stays bounded")      # 1 CONFIRM, 2 seats still open
        done = self.claim("s1:d1", 2, 2, "queue drain is idempotent")          # PASS in the ledger
        table = "| claim | verdict |\n| cache eviction stays bounded | CONFIRM |\n| queue drain is idempotent | PASS |"
        msg = HANDBACK.replace("all claims PASS", table).format(agent="d1")
        text = json.loads(self.run_hook(msg))["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"MISMATCH: the hand-back reports CONFIRM for claim {open_}, the ledger state is PENDING", text)
        self.assertNotIn(f"for claim {done},", text)

    # HOOK-CHANGE-TRIAGE hook-message-contract: table() mismatch order and ORPHANED attention state
    def _table_for(self, state, text, label="lbl one"):
        # `text` may hold "{cid}": it is filled with the one claim created here (a second claim would not carry `state`)
        cid = self.claim("s1:d1", 2, 2, label)
        rows, _ = L.read_rows(self.root, "s1")
        fold = F.fold(rows)
        if state is not None:
            fold.claims[cid].state = state
        return cid, self.mod.table(rows, fold, "s1:d1", "d1", text.replace("{cid}", cid))

    def test_table_mismatch_on_closed_claim_still_prints(self):
        # (a) PASS claim, text says FAIL; (b) closed non-PASS claims, text says PASS
        _, out = self._table_for(None, "{cid} FAIL")
        # HOOK-CHANGE-TRIAGE hook-message-contract: table() now returns "" when every claim is closed, and this guards that the silence never hides a hand-back text that contradicts the ledger;
        # failure was "none: new test; an early return before the mismatch check would give '' where 'MISMATCH' is expected"; verdict: HOOK-WRONG (assertion kept as the contract: the ledger wins over the text, so a mismatch prints);
        # evidence: claim-handback-ledger.py:84-88 (mm computed before the all-closed early return) and :106 (mm appended); action: none, test added.
        self.assertIn("MISMATCH", out)
        for state in ("REFUTED", "CORRECTED", "DEFERRED"):
            with self.subTest(state=state):
                _, out = self._table_for(state, "{cid} PASS", label=f"lbl {state}")
                self.assertIn("MISMATCH", out)

    def test_table_all_pass_matching_text_is_empty(self):
        _, out = self._table_for(None, "{cid} PASS")
        # HOOK-CHANGE-TRIAGE hook-message-contract: positive control of the new silence rule, an all-PASS ledger with a matching hand-back text prints nothing;
        # failure was "none: new test; a table printed on every hand-back would give a non-empty string here"; verdict: HOOK-WRONG (kept as the contract: nothing needs attention, nothing is injected);
        # evidence: claim-handback-ledger.py:84-88 (SID-009 M1 note in the hook) and the empty-string return at :88; action: none, test added.
        self.assertEqual(out, "")

    def test_table_all_orphaned_prints_table(self):
        _, out = self._table_for("ORPHANED", "x")
        # HOOK-CHANGE-TRIAGE hook-message-contract: ORPHANED is an attention state, so a ledger with only orphaned claims must still print the table;
        # failure was "none: new test; an early return that counted ORPHANED as closed would give '' and fail the first assertIn"; verdict: HOOK-WRONG (assertions kept as the contract);
        # evidence: claim-handback-ledger.py:71 (ATTENTION_STATES lists ORPHANED) and :87; action: none, test added.
        self.assertIn("| claim | label | state | verdict |", out)
        self.assertIn("| ORPHANED | ORPHANED |", out)

    def test_table_unknown_id_still_prints(self):
        cid = self.claim("s1:d1", 2, 2, "known")
        rows, _ = L.read_rows(self.root, "s1")
        fold = F.fold(rows)
        del fold.claims[cid]
        out = self.mod.table(rows, fold, "s1:d1", "d1", "")
        # HOOK-CHANGE-TRIAGE hook-message-contract: a claim id the fold no longer knows is not closed, so the table must show it as unknown instead of staying silent;
        # failure was "none: new test; silence for an id missing from the fold would give '' and fail this assertIn"; verdict: HOOK-WRONG (assertion kept as the contract);
        # evidence: claim-handback-ledger.py:87 (silence needs fold.claims.get(cid) is not None) and :93-95 (the unknown row); action: none, test added.
        self.assertIn(f"| {cid} | | unknown | |", out)

    def test_no_output_for_other_prompts_and_agents(self):
        self.claim("s1:d1", 2, 1, "fix verified")
        for prompt in (HANDBACK.format(agent="d9"), "please continue", None, 'say <agent-message from="d1"> here'):
            self.assertEqual(self.run_hook(prompt), "", prompt)
        self.assertEqual(self.run_hook(raw="not json"), "")
        self.assertEqual(self.run_hook(raw="[1, 2]"), "")

    def test_no_ledger_is_no_output(self):
        self.assertEqual(self.run_hook(HANDBACK.format(agent="d1")), "")

    def test_registered_under_user_prompt_submit_in_exec_form(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            st = json.load(f)
        hooks = [h for g in st["hooks"].get("UserPromptSubmit", []) for h in g.get("hooks", [])]
        mine = [h for h in hooks if str((h.get("args") or [""])[-1]).endswith("/.claude/hooks/claim-handback-ledger.py")]
        self.assertEqual(len(mine), 1, hooks)
        self.assertEqual((mine[0]["command"], mine[0]["args"][:2]), ("python", ["-I", "-S"]))

    # ---- Section B & PostToolUse & Canary tests -----------------------

    def test_author_handback_marker_per_state(self):
        def setup_pass(sid):
            self.claim("s:d1", 2, 2, "bounded-cache", session=sid, owner=f"{sid}:a1",
                       text="LRU cache evicts past 256 items.",
                       evidence=["src/cache.py:42", "tests/test_cache.py:15", "cmd:pytest -q"],
                       reason="verified src/cache.py:42")

        def setup_fail(sid):
            self.claim("s:d1", 2, 2, "fail-lbl", session=sid, owner=f"{sid}:a1",
                       text="fail claim", critical=True, verdict_val="REFUTE",
                       finding=FIND_BLK, reason="refuted")

        def setup_unresolved(sid):
            t = time.time() - 30
            cid = L.append(self.root, sid, "declared", owner=f"{sid}:a1",
                           data={"claim_kind": "other", "label": "unres-lbl", "text": "unresolved claim",
                                 "evidence": ["docs/a.md:1"], "critical": True}, at=t)["claim_id"]
            L.append(self.root, sid, "dispatched", cid, f"{sid}:a1", {"round": 1}, at=t + 1)
            for i in range(1, 4):
                L.append(self.root, sid, "reviewer_launched", cid, f"{sid}:d1",
                         {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=t + 2)
                L.append(self.root, sid, "verdict", cid, f"{sid}:d1",
                         {"round": 1, "revision": 1, "seat": f"r1_{i}", "verdict": "INSUFFICIENT",
                          "prompt_ok": True, "finding": FIND_BLK}, at=t + 3 + i)
            for _ in range(3):
                L.append(self.root, sid, "reviewer_launched", cid, f"{sid}:d1",
                         {"round": 2, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=t + 10)
            L.append(self.root, sid, "verdict", cid, f"{sid}:d1",
                     {"round": 2, "revision": 1, "seat": "r2_1", "verdict": "CONFIRM", "prompt_ok": True, "reason": "ok"}, at=t + 11)
            L.append(self.root, sid, "verdict", cid, f"{sid}:d1",
                     {"round": 2, "revision": 1, "seat": "r2_2", "verdict": "REFUTE", "prompt_ok": True, "finding": FIND_BLK}, at=t + 12)
            L.append(self.root, sid, "verdict", cid, f"{sid}:d1",
                     {"round": 2, "revision": 1, "seat": "r2_3", "verdict": "INSUFFICIENT", "prompt_ok": True, "finding": FIND_BLK}, at=t + 13)

        def setup_pending(sid):
            self.claim("s:d1", 2, 1, "pend-lbl", session=sid, owner=f"{sid}:a1", text="pending claim")

        def setup_registered(sid):
            self.claim("s:d1", 0, 0, "reg-lbl", session=sid, owner=f"{sid}:a1", text="registered claim")

        def setup_awaiting_main(sid):
            cid = self.claim("s:d1", 2, 2, "await-lbl", session=sid, owner=f"{sid}:a1",
                             text="handed claim", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
            L.append(self.root, sid, "hold_opened_author", None, f"{sid}:a1", {"owner": f"{sid}:a1", "claims": [cid]})
            L.append(self.root, sid, "handed_to_main", None, f"{sid}:a1", {"cause": "ceiling", "claims": [cid]})

        def setup_orphaned(sid):
            cid = self.claim("s:d1", 0, 0, "orph-lbl", session=sid, owner=f"{sid}:a1", text="orphaned claim")
            L.append(self.root, sid, "hold_opened_author", None, f"{sid}:a1", {"owner": f"{sid}:a1", "claims": [cid]})
            L.append(self.root, sid, "handed_to_main", None, f"{sid}:a1", {"cause": "ceiling", "claims": [cid]})

        def setup_deferred(sid):
            cid = self.claim("s:d1", 2, 2, "def-lbl", session=sid, owner=f"{sid}:a1",
                             text="grade1 claim", critical=False, verdict_val="REFUTE", finding=FIND_NONBLK)
            L.append(self.root, sid, "handed_to_main", None, f"{sid}:a1", {"cause": "ceiling", "claims": [cid]})
            L.append(self.root, sid, "closed_hook_rule", cid, f"{sid}:main", {"rule": "grade1-nonblocking"})

        def setup_corrected(sid):
            cid = self.claim("s:d1", 2, 2, "old-lbl", session=sid, owner=f"{sid}:a1",
                             text="old claim", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
            L.append(self.root, sid, "hold_opened_author", None, f"{sid}:a1", {"owner": f"{sid}:a1", "claims": [cid]})
            L.append(self.root, sid, "handed_to_main", None, f"{sid}:a1", {"cause": "ceiling", "claims": [cid]})
            L.append(self.root, sid, "decision", cid, f"{sid}:main", {
                "chosen": "fix-full", "winner": "fix-full", "accepted_risk": "LOW",
                "forced": False, "containment": "", "revisit": "", "downstream_type": None,
                "options": [{"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}],
            })
            self.claim("s:d1", 2, 2, "new-lbl", session=sid, owner=f"{sid}:a1",
                       text="replacement claim", succeeds=cid)

        def setup_zero_claim(sid):
            L.append(self.root, sid, "hold_opened_author", None, f"{sid}:a1", {"owner": f"{sid}:a1", "claims": []})

        def setup_released_unverified(sid):
            c8 = S.const("C8_author_hold_ceiling")
            cid = self.claim("s:d1", 2, 2, "rel-lbl", session=sid, owner=f"{sid}:a1",
                             text="unverified claim", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
            L.append(self.root, sid, "hold_opened_author", None, f"{sid}:a1", {"owner": f"{sid}:a1", "claims": [cid]})
            for n in range(1, c8 + 1):
                L.append(self.root, sid, "hold_block", None, f"{sid}:a1",
                         {"n": n, "kind": "author-outstanding-claims", "claims": [cid]})
            L.append(self.root, sid, "author_released_unverified", None, f"{sid}:a1",
                     {"cause": "ceiling", "claims": [cid], "stops": c8})
            L.append(self.root, sid, "handed_to_main", None, f"{sid}:a1", {"cause": "ceiling", "claims": [cid]})

        cases = [
            ("PASS", setup_pass, "RELIABLE", ("[PASS]", "2/2 confirm", "LRU cache evicts past 256 items.",
                                              "src/cache.py:42", "tests/test_cache.py:15", "(+1)",
                                              "verified src/cache.py:42")),
            ("FAIL", setup_fail, "NOT RELIABLE", ("[FAIL grade ", "missing guard on null branch", "next:")),
            ("UNRESOLVED", setup_unresolved, "NOT RELIABLE", ("[UNRESOLVED]", "split votes", "next:")),
            ("PENDING", setup_pending, "NOT RELIABLE", ("[INTERIM]", "1 of 2 seats answered", "round 1")),
            ("REGISTERED", setup_registered, "NOT RELIABLE", ("[NOT AUDITED]", "never dispatched", "dispatch by id")),
            ("AWAITING_MAIN", setup_awaiting_main, "NOT RELIABLE", ("[AWAITING_MAIN]", "cause handed", "next:")),
            ("ORPHANED", setup_orphaned, "NOT RELIABLE", ("[ORPHANED never-dispatched]", "next:")),
            ("DEFERRED", setup_deferred, "NOT RELIABLE", ("[DEFERRED]", "hook-rule", "closed without PASS")),
            ("CORRECTED", setup_corrected, "NOT RELIABLE", ("[CORRECTED]", "-> c10 (PASS)", "next:")),
            ("ZERO_CLAIM", setup_zero_claim, "NOT RELIABLE", ("[NO CLAIM]", "0 claims", "unverified")),
            ("RELEASED", setup_released_unverified, "NOT RELIABLE", ("hold released:ceiling", "[RELEASED]", "unverified")),
        ]

        for name, setup_fn, reliability, snippets in cases:
            with self.subTest(case=name):
                sid = f"st_{name.lower()}"
                setup_fn(sid)
                out = self.run_inproc({
                    "session_id": sid, "hook_event_name": "UserPromptSubmit",
                    "cwd": self.root, "prompt": HANDBACK.format(agent="a1"),
                })
                self.assertIsNotNone(out, name)
                text = out["hookSpecificOutput"]["additionalContext"]
                first_line = text.splitlines()[0]
                self.assertTrue(first_line.startswith("[claim-result] agent a1:"), first_line)
                if reliability == "RELIABLE":
                    self.assertIn("RELIABLE", first_line)
                    self.assertNotIn("NOT RELIABLE", first_line)
                else:
                    self.assertIn("NOT RELIABLE", first_line)
                for sn in snippets:
                    self.assertIn(sn, text)

        # REFUTED state marker via fold output
        with self.subTest(case="REFUTED"):
            sid = "st_refuted"
            self.claim("s:d1", 2, 2, "ref-lbl", session=sid, owner=f"{sid}:a1",
                       text="refuted claim", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
            rows, _ = L.read_rows(self.root, sid)
            fold = F.fold(rows)
            fold.claims["c1"].state = "REFUTED"
            fold.claims["c1"].cause = "refuted-by-decision"
            with mock.patch.object(F, "fold", return_value=fold):
                out = self.run_inproc({
                    "session_id": sid, "hook_event_name": "UserPromptSubmit",
                    "cwd": self.root, "prompt": HANDBACK.format(agent="a1"),
                })
            text = out["hookSpecificOutput"]["additionalContext"]
            self.assertIn("NOT RELIABLE", text.splitlines()[0])
            self.assertIn("[REFUTED]", text)
            self.assertIn("refuted-by-decision", text)

        # Author MISMATCH: agent text claims PASS when ledger claim is PENDING
        with self.subTest(case="MISMATCH"):
            sid = "st_mismatch"
            cid = self.claim("s:d1", 2, 1, "pend-mm", session=sid, owner=f"{sid}:a1", text="pending claim")
            msg = HANDBACK.replace("all claims PASS", f"claim {cid}: PASS").format(agent="a1")
            out = self.run_inproc({
                "session_id": sid, "hook_event_name": "UserPromptSubmit",
                "cwd": self.root, "prompt": msg,
            })
            text = out["hookSpecificOutput"]["additionalContext"]
            self.assertIn("[INTERIM]", text)
            self.assertIn(f"MISMATCH: the hand-back reports PASS for claim {cid}, the ledger state is PENDING", text)

    def test_author_no_rows_session_gets_no_claim(self):
        author_type = S.schema()["author_agents"][0]
        cases = [
            ("empty_ledger_author_type", "nr_empty", "a1", author_type, True, False),
            ("other_owner_rows_author_type", "nr_other", "a2", author_type, True, True),
            ("empty_ledger_non_author_type", "nr_impl", "i1", "implement", False, False),
            ("empty_ledger_unknown_type", "nr_unk", "u1", None, False, False),
            ("other_owner_rows_non_author", "nr_impl2", "i2", "implement", False, True),
        ]
        for label, sid, aid, stype, expect_no_claim, add_other_row in cases:
            with self.subTest(case=label):
                # Touch an empty ledger file so the empty-file path is exercised explicitly
                os.makedirs(L.ledger_dir(self.root), exist_ok=True)
                open(L.ledger_path(self.root, sid), "a", encoding="utf-8").close()
                if add_other_row:
                    self.claim("s:d1", 2, 2, "other-claim", session=sid, owner=f"{sid}:someone_else")
                if stype is not None:
                    self.write_agent_types(sid, {aid: stype})
                out = self.run_inproc({
                    "session_id": sid, "hook_event_name": "UserPromptSubmit",
                    "cwd": self.root, "prompt": HANDBACK.format(agent=aid),
                })
                if expect_no_claim:
                    self.assertIsNotNone(out, label)
                    text = out["hookSpecificOutput"]["additionalContext"]
                    self.assertIn(f"[claim-result] agent {aid}: 0 claims; PASS 0, open 0;", text)
                    self.assertIn("NOT RELIABLE", text)
                    self.assertIn("[NO CLAIM]", text)
                else:
                    self.assertIsNone(out, label)

    def test_all_pass_claims_print_nothing_and_open_claim_prints_table(self):
        # R2/R3 (SID-009 M1): the status table is injected only while a claim needs attention.
        self.claim("s1:d1", 2, 2, "cache bounded")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the hand-back context table is injected only while a claim needs attention, so an all-PASS ledger prints nothing from the hook end to end;
        # failure was "none: new test of the new silence rule through the hook process"; verdict: HOOK-WRONG (kept as the contract: with every claim closed the hook output is empty);
        # evidence: claim-handback-ledger.py:84-88 (SID-009 M1 note, early return); action: none, test added.
        self.assertEqual(self.run_hook(HANDBACK.format(agent="d1")), "")
        open_ = self.claim("s1:d1", 2, 1, "fix verified")
        text = json.loads(self.run_hook(HANDBACK.format(agent="d1")))["hookSpecificOutput"]["additionalContext"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: control for the silent all-PASS case, one PENDING claim must bring the table back with its row;
        # failure was "none: new test; an over-broad silence rule would hide the open claim and fail this assertIn"; verdict: HOOK-WRONG (kept as the contract: an open claim is an attention state);
        # evidence: claim-handback-ledger.py:71 (PENDING in ATTENTION_STATES) and :103 (row format); action: none, test added.
        self.assertIn(f"| {open_} | fix verified | PENDING |", text)

    def test_dispatcher_table_unchanged(self):
        done = self.claim("s1:d1", 2, 2, "cache bounded")
        open_ = self.claim("s1:d1", 2, 1, "fix verified")
        out = self.run_hook(HANDBACK.format(agent="d1"))
        ctx = json.loads(out)["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "UserPromptSubmit")
        text = ctx["additionalContext"]
        self.assertTrue(text.startswith("[claim-handback-ledger] Claim ledger state of the 2 claim(s) agent d1 launched reviewers for"))
        self.assertIn("| claim | label | state | verdict |", text)
        self.assertIn(f"| {done} | cache bounded | PASS | PASS |", text)
        self.assertIn(f"| {open_} | fix verified | PENDING | INTERIM: 1 of 2 seats answered in round 1 |", text)
        self.assertNotIn("[claim-result]", text)
        self.assertNotIn("[NO CLAIM]", text)

    def test_output_capped_per_channel_post_tool_use(self):
        sid = "s_cap"
        long_text = "word " * 80
        long_ev = ["src/module_alpha_beta_gamma.py:10", "tests/test_module_alpha_beta_gamma.py:20", "cmd:pytest"]
        for i in range(1, 26):
            self.claim("s:d1", 2, 2, f"pass-claim-{i}", session=sid, owner=f"{sid}:a1",
                       text=f"PASS {i}: {long_text}", evidence=long_ev)
        self.claim("s:d1", 2, 2, "fail-26", session=sid, owner=f"{sid}:a1",
                   text=f"FAIL 26: {long_text}", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
        self.claim("s:d1", 0, 0, "reg-27", session=sid, owner=f"{sid}:a1",
                   text=f"REG 27: {long_text}")

        author_type = S.schema()["author_agents"][0]
        raw = self.run_hook_payload({
            "session_id": sid,
            "hook_event_name": "PostToolUse",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": author_type, "prompt": "do work"},
            "tool_response": {"status": "completed", "agentId": "a1"},
        })
        parsed = json.loads(raw)
        self.assertNotIn("updatedToolOutput", parsed)
        ctx = parsed["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "PostToolUse")
        self.assertNotIn("updatedToolOutput", ctx)
        text = ctx["additionalContext"]
        self.assertLessEqual(len(text), 4000)
        self.assertIn("[FAIL grade ", text)
        self.assertIn("[NOT AUDITED]", text)
        self.assertRegex(text.splitlines()[-1], r"^\(\+\d+ more claims\)$")

        # UserPromptSubmit channel allows up to 8500 (larger than 4000)
        self.write_agent_types(sid, {"a1": author_type})
        ups = self.run_inproc({
            "session_id": sid, "hook_event_name": "UserPromptSubmit",
            "cwd": self.root, "prompt": HANDBACK.format(agent="a1"),
        })
        ups_text = ups["hookSpecificOutput"]["additionalContext"]
        self.assertLessEqual(len(ups_text), 8500)
        self.assertGreater(len(ups_text), 4000)

    def test_post_tool_use_agent_foreground_marker(self):
        sid = "s_fg"
        author_type = S.schema()["author_agents"][0]
        self.claim("s:d1", 2, 2, "fg-pass", session=sid, owner=f"{sid}:fg1",
                   text="foreground claim verified", evidence=["src/a.py:10"], reason="checked a.py")
        raw = self.run_hook_payload({
            "session_id": sid,
            "hook_event_name": "PostToolUse",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": author_type, "prompt": "verify"},
            "tool_response": {"status": "completed", "agentId": "fg1"},
        })
        parsed = json.loads(raw)
        self.assertNotIn("updatedToolOutput", parsed)
        ctx = parsed["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "PostToolUse")
        self.assertNotIn("updatedToolOutput", ctx)
        text = ctx["additionalContext"]
        self.assertIn("[claim-result] agent fg1: 1 claim; PASS 1, open 0;", text)
        self.assertIn("RELIABLE", text)
        self.assertIn("[PASS] c1", text)
        self.assertIn("foreground claim verified", text)

        # Foreground author with zero rows gets [NO CLAIM]
        raw_zero = self.run_hook_payload({
            "session_id": sid,
            "hook_event_name": "PostToolUse",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": author_type, "prompt": "verify"},
            "tool_response": {"status": "completed", "agentId": "fg_empty"},
        })
        zero_text = json.loads(raw_zero)["hookSpecificOutput"]["additionalContext"]
        self.assertIn("[claim-result] agent fg_empty: 0 claims;", zero_text)
        self.assertIn("[NO CLAIM]", zero_text)

        # Non-Agent PostToolUse and missing agentId stay silent
        self.assertEqual(self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Bash",
            "cwd": self.root, "tool_input": {"command": "echo hi"}, "tool_response": {"status": "completed"},
        }), "")
        self.assertEqual(self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": author_type},
            "tool_response": {"status": "completed"},
        }), "")

    def test_async_launched_writes_map_only(self):
        sid = "s_async"
        author_type = S.schema()["author_agents"][0]
        raw = self.run_hook_payload({
            "session_id": sid,
            "hook_event_name": "PostToolUse",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": author_type, "run_in_background": True},
            "tool_response": {"status": "async_launched", "agentId": "bg1"},
        })
        self.assertEqual(raw, "")
        map_path = os.path.join(L.ledger_dir(self.root), f"agent-types.{sid}.json")
        self.assertTrue(os.path.isfile(map_path))
        with open(map_path, encoding="utf-8") as fh:
            self.assertEqual(json.load(fh), {"bg1": author_type})

        # UserPromptSubmit later resolves bg1 from the map and annotates [NO CLAIM]
        out = self.run_inproc({
            "session_id": sid, "hook_event_name": "UserPromptSubmit",
            "cwd": self.root, "prompt": HANDBACK.format(agent="bg1"),
        })
        self.assertIn("[NO CLAIM]", out["hookSpecificOutput"]["additionalContext"])

        # Map is capped at <= 200 entries (oldest evicted)
        for i in range(205):
            resp = self.run_inproc({
                "session_id": sid,
                "hook_event_name": "PostToolUse",
                "tool_name": "Agent",
                "cwd": self.root,
                "tool_input": {"subagent_type": author_type, "run_in_background": True},
                "tool_response": {"status": "async_launched", "agentId": f"bg_cap_{i}"},
            })
            self.assertIsNone(resp)
        with open(map_path, encoding="utf-8") as fh:
            final_map = json.load(fh)
        self.assertLessEqual(len(final_map), 200)
        self.assertNotIn("bg1", final_map)
        self.assertIn("bg_cap_204", final_map)

    def test_event_row_per_qualifying_firing(self):
        sid = "s_evt"
        author_type = S.schema()["author_agents"][0]
        # Without telemetry directory, append_event never creates it
        self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": author_type},
            "tool_response": {"status": "async_launched", "agentId": "a_nomkdir"},
        })
        self.assertFalse(os.path.isdir(os.path.join(self.root, ".laiath", "telemetry")))

        # With telemetry directory present, only qualifying firings record claim.handback_annotated
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)

        # Ordinary prompt and non-Agent PostToolUse: zero events
        self.assertEqual(self.run_hook("hello, ordinary prompt", session=sid), "")
        self.assertEqual(self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Bash",
            "cwd": self.root, "tool_input": {"command": "ls"}, "tool_response": {"output": ""},
        }), "")
        self.assertEqual(self.read_events(), [])

        # Prepare claims for owner a1 (1 PASS, 1 FAIL)
        self.claim("s:d1", 2, 2, "evt-pass", session=sid, owner=f"{sid}:a1", reason="ok")
        self.claim("s:d1", 2, 2, "evt-fail", session=sid, owner=f"{sid}:a1",
                   critical=True, verdict_val="REFUTE", finding=FIND_BLK)

        # Qualifying 1: PostToolUse(Agent) async_launched
        self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": author_type},
            "tool_response": {"status": "async_launched", "agentId": "a1"},
        })
        # Qualifying 2: PostToolUse(Agent) completed
        self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": author_type},
            "tool_response": {"status": "completed", "agentId": "a1"},
        })
        # Qualifying 3: UserPromptSubmit agent-message
        self.run_hook(HANDBACK.format(agent="a1"), session=sid)
        # Qualifying 4: UserPromptSubmit agent-message header without from=
        self.run_hook("Another Claude session sent a message:\nno from tag here", session=sid)

        events = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["event"], "PostToolUse")
        self.assertEqual(events[0]["agent_id_present"], True)
        self.assertEqual(events[0]["owner_found"], False)
        self.assertEqual(events[0]["state_counts"], {})

        self.assertEqual(events[1]["event"], "PostToolUse")
        self.assertEqual(events[1]["agent_id_present"], True)
        self.assertEqual(events[1]["owner_found"], True)
        self.assertEqual(events[1]["state_counts"], {"PASS": 1, "FAIL": 1})

        self.assertEqual(events[2]["event"], "UserPromptSubmit")
        self.assertEqual(events[2]["agent_id_present"], True)
        self.assertEqual(events[2]["owner_found"], True)
        self.assertEqual(events[2]["state_counts"], {"PASS": 1, "FAIL": 1})

        self.assertEqual(events[3]["event"], "UserPromptSubmit")
        self.assertEqual(events[3]["agent_id_present"], False)
        self.assertEqual(events[3]["owner_found"], False)
        self.assertEqual(events[3]["state_counts"], {})

        # tool_name and cause fields: the async launch is not an owner miss, the completed hand-back found its owner
        self.assertEqual([e["tool_name"] for e in events], ["Agent", "Agent", None, None])
        self.assertEqual([e["cause"] for e in events],
                         ["async_launched", "owner_found", "owner_found", "no_from_header"])

    def test_completed_posttooluse_without_agent_id_records_cause_and_tool_name(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the telemetry row of a completed Agent PostToolUse without an agent id (cause, tool_name, agent_id_present) was pinned by no test;
        # failure was "none: the hook already writes these fields, the suite had no assertion on them"; verdict: TEST-WRONG (a missing test, the hook is correct);
        # evidence: claim-handback-ledger.py:150-164 (_emit_event fields) and :317 (cause no_agent_id); action: test added, hook unchanged.
        sid = "s_noaid"
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)
        self.run_hook_payload({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": S.schema()["author_agents"][0]},
            "tool_response": {"status": "completed"},
        })
        events = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: the event row read back here is the only record of why a completed hand-back was not annotated, so its cause and tool name are pinned;
        # failure was "none: the row already had these fields"; verdict: TEST-WRONG (the suite never read the row back, the hook is correct);
        # evidence: claim-handback-ledger.py:317 (cause no_agent_id) and :162-163 (tool_name, cause keys); action: test added, hook unchanged.
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["cause"], "no_agent_id")
        self.assertEqual(events[0]["tool_name"], "Agent")
        self.assertEqual(events[0]["agent_id_present"], False)

    def test_annotation_event_records_the_agent_id(self):
        sid = "s_evt_aid"
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)
        author_type = S.schema()["author_agents"][0]
        for status in ("async_launched", "completed"):
            self.run_hook_payload({"session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent", "cwd": self.root,
                                   "tool_input": {"subagent_type": author_type}, "tool_response": {"status": status, "agentId": "a9"}})
        self.run_hook(HANDBACK.format(agent="a7"), session=sid)
        self.run_hook_payload({"session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent", "cwd": self.root,
                               "tool_input": {"subagent_type": author_type}, "tool_response": {"status": "completed"}})
        events = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: the `claim.handback_annotated` row names the sender; a row without `agent_id` cannot be joined to its hand-back;
        # failure was "KeyError: 'agent_id'" before the hook change; verdict: ADDED; evidence: claim-handback-ledger.py:150-166 (_emit_event) and its four call sites;
        # action: new test; positive control: a payload with no agent id records None, not a stray value.
        self.assertEqual([e["agent_id"] for e in events], ["a9", "a9", "a7", None])

    def test_handback_annotation_rows_for_a_fail_owner_and_the_tools_that_write_none(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotation-rows: the live canary rows were all owner_found=false; this fixture drives the hook with a FAIL owner offline;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: claim-handback-ledger.py:294-340 (PostToolUse path), :343-363 (UserPromptSubmit path), :374-375 (a tool other than Agent returns), settings.json PostToolUse matcher "Agent";
        # action: test added, hook unchanged; positive control: the SubagentHandback and Read payloads of the same sender write no row while the Agent payload writes one.
        sid = "s_hbfix"
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)
        author_type = S.schema()["author_agents"][0]
        self.claim("s:d1", 2, 2, "hb-fail", session=sid, owner=f"{sid}:x1", critical=True, verdict_val="REFUTE", finding=FIND_BLK)
        base = {"session_id": sid, "cwd": self.root}

        def rows():
            return [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]

        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: claim-handback-ledger.py unchanged, no-row for Read and SubagentHandback row pinned; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-handback-ledger.py:374-375; action: test added.
        # (b) a tool other than Agent from X (Read) and (a-ignored) SubagentHandback from X: the hook returns before any row
        for tool in ("Read", "SubagentHandback"):
            out = self.run_hook_payload(dict(base, hook_event_name="PostToolUse", tool_name=tool, agent_id="x1",
                                             tool_input={"subagent_type": author_type}, tool_response={"status": "completed", "agentId": "x1"}))
            self.assertEqual(out, "")
        self.assertEqual(rows(), [])

        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: claim-handback-ledger.py unchanged, PostToolUse(Agent) owner_found row pinned; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-handback-ledger.py:294-340; action: test added.
        # (a) the hand-back of X as the hook sees it: PostToolUse(Agent) completed with X's agent id
        out = self.run_hook_payload(dict(base, hook_event_name="PostToolUse", tool_name="Agent",
                                         tool_input={"subagent_type": author_type}, tool_response={"status": "completed", "agentId": "x1"}))
        self.assertIn("[FAIL grade ", json.loads(out)["hookSpecificOutput"]["additionalContext"])
        got = rows()
        self.assertEqual(len(got), 1)
        self.assertEqual((got[0]["event"], got[0]["tool_name"], got[0]["agent_id"], got[0]["cause"]), ("PostToolUse", "Agent", "x1", "owner_found"))
        self.assertIs(got[0]["owner_found"], True)
        self.assertEqual(got[0]["state_counts"], {"FAIL": 1})
        self.assertNotEqual(got[0]["state_counts"], {})

        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: claim-handback-ledger.py unchanged, UserPromptSubmit row pinned; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-handback-ledger.py:343-363; action: test added.
        # (c) the foreground message of X's hand-back: one UserPromptSubmit row (the agent type comes from the async map)
        self.write_agent_types(sid, {"x1": author_type})
        self.run_hook(HANDBACK.format(agent="x1"), session=sid)
        got = rows()
        self.assertEqual(len(got), 2)
        self.assertEqual((got[1]["event"], got[1]["agent_id"], got[1]["cause"]), ("UserPromptSubmit", "x1", "owner_found"))
        self.assertIs(got[1]["owner_found"], True)
        self.assertEqual(got[1]["state_counts"], {"FAIL": 1})
        self.assertEqual([e for e in got if e.get("tool_name") == "SubagentHandback"], [])     # no row names SubagentHandback: the hook never sees that tool

    def test_sender_with_no_reviewer_rows_still_gets_a_mismatch_line(self):
        open_ = self.claim("s1:d1", 3, 1, "fix verified")                  # PENDING in the ledger, reviewers launched by d1
        msg = HANDBACK.replace("all claims PASS", "claim {a}: PASS").format(agent="d9", a=open_)       # d9 launched no reviewer
        text = json.loads(self.run_hook(msg))["hookSpecificOutput"]["additionalContext"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: `table()` returned "" before the mismatch check for a sender that launched no reviewer (the mismatch check was silent);
        # failure was "'MISMATCH' not found in ''" before the hook change; verdict: ADDED; evidence: claim-handback-ledger.py:82-89 (the no-reviewer branch of table());
        # action: new test; positive controls: a text with no verdict word and a text naming no claim stay silent.
        self.assertIn(f"MISMATCH: the hand-back reports PASS for claim {open_}, the ledger state is PENDING", text)
        self.assertEqual(self.run_hook(HANDBACK.replace("all claims PASS", "claim {a}: still running").format(agent="d9", a=open_)), "")
        self.assertEqual(self.run_hook(HANDBACK.format(agent="d9")), "")

    def test_dispatcher_handback_not_annotated(self):
        audit_agents = list(S.schema()["audit_agents"])
        self.assertIn("claim-audit-dispatcher", audit_agents)
        self.assertIn("claim-reviewer", audit_agents)

        sid = "s_audit"
        self.claim(f"{sid}:d1", 2, 1, "disp-claim", session=sid, owner=f"{sid}:a1")
        self.write_agent_types(sid, {"d1": "claim-audit-dispatcher", "d_empty": "claim-audit-dispatcher", "r1": "claim-reviewer"})

        # Dispatcher with reviewer_launched rows gets Section A only (no [claim-result] / [NO CLAIM])
        out_d1 = self.run_inproc({
            "session_id": sid, "hook_event_name": "UserPromptSubmit",
            "cwd": self.root, "prompt": HANDBACK.format(agent="d1"),
        })
        text_d1 = out_d1["hookSpecificOutput"]["additionalContext"]
        self.assertIn("[claim-handback-ledger]", text_d1)
        self.assertNotIn("[claim-result]", text_d1)
        self.assertNotIn("[NO CLAIM]", text_d1)

        # Dispatcher with zero reviewer_launched rows and reviewer get no output on both channels
        for aid, atype in (("d_empty", "claim-audit-dispatcher"), ("r1", "claim-reviewer")):
            with self.subTest(agent=aid, role=atype):
                ups = self.run_inproc({
                    "session_id": sid, "hook_event_name": "UserPromptSubmit",
                    "cwd": self.root, "prompt": HANDBACK.format(agent=aid),
                })
                self.assertIsNone(ups)
                ptu = self.run_inproc({
                    "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
                    "cwd": self.root, "tool_input": {"subagent_type": atype},
                    "tool_response": {"status": "completed", "agentId": aid},
                })
                self.assertIsNone(ptu)

        # Foreground PostToolUse(Agent) for dispatcher with reviewer_launched rows gets Section A only
        ptu_d1 = self.run_inproc({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-audit-dispatcher"},
            "tool_response": {"status": "completed", "agentId": "d1"},
        })
        ptu_text = ptu_d1["hookSpecificOutput"]["additionalContext"]
        self.assertIn("[claim-handback-ledger]", ptu_text)
        self.assertNotIn("[claim-result]", ptu_text)
        self.assertNotIn("[NO CLAIM]", ptu_text)

    def test_spent_c2_bypass_warning_dispatcher_only(self):
        # (d) Zero bypass rows keeps d_empty and r1 returning None
        sid_clean = "s_c2_clean"
        self.claim(f"{sid_clean}:d1", 2, 1, "clean-claim", session=sid_clean, owner=f"{sid_clean}:a1")
        self.write_agent_types(sid_clean, {
            "d1": "claim-audit-dispatcher",
            "d_empty": "claim-audit-dispatcher",
            "r1": "claim-reviewer",
        })
        for aid, atype in (("d_empty", "claim-audit-dispatcher"), ("r1", "claim-reviewer")):
            self.assertIsNone(self.run_inproc({
                "session_id": sid_clean, "hook_event_name": "UserPromptSubmit",
                "cwd": self.root, "prompt": HANDBACK.format(agent=aid),
            }))
            self.assertIsNone(self.run_inproc({
                "session_id": sid_clean, "hook_event_name": "PostToolUse", "tool_name": "Agent",
                "cwd": self.root, "tool_input": {"subagent_type": atype},
                "tool_response": {"status": "completed", "agentId": aid},
            }))

        # (e) flag-invalid rows alone do not trigger C2-BYPASS WARNING
        sid_flag = "s_c2_flag"
        self.claim(f"{sid_flag}:d1", 2, 1, "flag-claim", session=sid_flag, owner=f"{sid_flag}:a1")
        L.append(self.root, sid_flag, "bypass", None, f"{sid_flag}:main",
                 {"kind": "flag-invalid", "source": "file", "value": "bad"})
        self.write_agent_types(sid_flag, {
            "d1": "claim-audit-dispatcher",
            "d_empty": "claim-audit-dispatcher",
            "r1": "claim-reviewer",
        })
        for aid, atype in (("d_empty", "claim-audit-dispatcher"), ("r1", "claim-reviewer")):
            self.assertIsNone(self.run_inproc({
                "session_id": sid_flag, "hook_event_name": "UserPromptSubmit",
                "cwd": self.root, "prompt": HANDBACK.format(agent=aid),
            }))
            self.assertIsNone(self.run_inproc({
                "session_id": sid_flag, "hook_event_name": "PostToolUse", "tool_name": "Agent",
                "cwd": self.root, "tool_input": {"subagent_type": atype},
                "tool_response": {"status": "completed", "agentId": aid},
            }))
        d1_flag_out = self.run_inproc({
            "session_id": sid_flag, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-audit-dispatcher"},
            "tool_response": {"status": "completed", "agentId": "d1", "content": "NOT_AUDITED"},
        })
        self.assertNotIn("C2-BYPASS WARNING", d1_flag_out["hookSpecificOutput"]["additionalContext"])

        # (a) Spent-C2 bypass + d_empty surfaces C2-BYPASS WARNING on UserPromptSubmit and PostToolUse
        sid = "s_c2_bypass"
        cids = [
            self.claim(f"{sid}:d1", 2, 1, f"lbl-{i:02d}-" + ("x" * 52), session=sid, owner=f"{sid}:a1")
            for i in range(20)
        ]
        L.append(self.root, sid, "bypass", None, f"{sid}:main", {"kind": "bad_fields", "call": "call_1"})
        L.append(self.root, sid, "bypass", None, f"{sid}:main", {"kind": "prompt_mismatch", "call": "call_2"})
        self.write_agent_types(sid, {
            "d1": "claim-audit-dispatcher",
            "d_empty": "claim-audit-dispatcher",
            "r1": "claim-reviewer",
        })

        expected_warn = (
            "[claim-handback-ledger] C2-BYPASS WARNING: 2 spent-C2 registration bypass(es) in session "
            "(bad_fields, prompt_mismatch); bypassed batch was NOT audited \u2014 fix entry/call and re-register."
        )
        ups_empty = self.run_inproc({
            "session_id": sid, "hook_event_name": "UserPromptSubmit",
            "cwd": self.root, "prompt": HANDBACK.format(agent="d_empty"),
        })
        self.assertEqual(ups_empty["hookSpecificOutput"]["additionalContext"], expected_warn)
        ptu_empty = self.run_inproc({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-audit-dispatcher"},
            "tool_response": {"status": "completed", "agentId": "d_empty"},
        })
        self.assertEqual(ptu_empty["hookSpecificOutput"]["additionalContext"], expected_warn)

        # (c) Spent-C2 bypass + r1 (claim-reviewer) still returns None on both channels
        self.assertIsNone(self.run_inproc({
            "session_id": sid, "hook_event_name": "UserPromptSubmit",
            "cwd": self.root, "prompt": HANDBACK.replace("all claims PASS", "NOT_AUDITED").format(agent="r1"),
        }))
        self.assertIsNone(self.run_inproc({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-reviewer"},
            "tool_response": {"status": "completed", "agentId": "r1", "content": "NOT_AUDITED"},
        }))

        # (b) Dispatcher with sec_a non-empty: silent on C2 warning without NOT_AUDITED;
        # with NOT_AUDITED in resp_text, warning is prepended before sec_a and survives clipping
        d1_no_na = self.run_inproc({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-audit-dispatcher"},
            "tool_response": {"status": "completed", "agentId": "d1", "content": "all audited"},
        })
        self.assertNotIn("C2-BYPASS WARNING", d1_no_na["hookSpecificOutput"]["additionalContext"])

        long_resp = "\n".join(f"claim {cid}: PASS" for cid in cids) + "\nNOT_AUDITED: skipped batch"
        d1_clipped = self.run_inproc({
            "session_id": sid, "hook_event_name": "PostToolUse", "tool_name": "Agent",
            "cwd": self.root, "tool_input": {"subagent_type": "claim-audit-dispatcher"},
            "tool_response": {"status": "completed", "agentId": "d1", "content": long_resp},
        })
        clipped_text = d1_clipped["hookSpecificOutput"]["additionalContext"]
        self.assertLessEqual(len(clipped_text), 4000)
        lines = clipped_text.splitlines()
        self.assertEqual(lines[0], expected_warn)
        self.assertTrue(lines[1].startswith("[claim-handback-ledger] Claim ledger state of"))
        # Confirm clipping actually occurred (not all 20 mismatch lines survived under 4000 cap)
        self.assertLess(clipped_text.count("MISMATCH:"), 20)


    # ---- task-notification prompts ------------------------------------------------------------------

    @staticmethod
    def notif(name):
        # the prompt text of a real UserPromptSubmit `<task-notification>` turn (captured from a live session, task-id and status as delivered)
        with open(os.path.join(NOTIF_DIR, name), encoding="utf-8", newline="") as fh:
            return fh.read()

    def notif_hook(self, prompt, sid, env=None):
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)
        payload = {"session_id": sid, "hook_event_name": "UserPromptSubmit", "cwd": self.root, "prompt": prompt}
        code, out = run_main(self.mod, payload, env=dict({"CLAUDE_PROJECT_DIR": self.root}, **(env or {})))
        self.assertEqual(code, 0)
        return out

    def test_task_notification_of_a_completed_agent_is_annotated_and_recorded(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: a completed-agent `<task-notification>` prompt reached main with no ledger annotation;
        # failure was "0 UserPromptSubmit rows, owner_found_true 0 in 55 rows"; verdict: ADDED (new coverage of the new notification path, no old check changed);
        # evidence: tests/fixtures/claim_audit/handback/task-notification-agent-no-handback.prompt is the delivered prompt; action: hook gains _handle_task_notification.
        sid = "s_notif"
        author = S.schema()["author_agents"][0]
        aid = "a3cf0285bd86574cd"
        self.write_agent_types(sid, {aid: author})
        self.claim("s:d1", 2, 2, "notified claim verified", session=sid, owner=f"{sid}:{aid}", reason="ok")
        out = self.notif_hook(self.notif("task-notification-agent-no-handback.prompt"), sid)
        ctx = out["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "UserPromptSubmit")
        self.assertIn(f"[claim-result] agent {aid}: 1 claim; PASS 1, open 0;", ctx["additionalContext"])
        self.assertIn("RELIABLE", ctx["additionalContext"])
        self.assertLessEqual(len(ctx["additionalContext"]), 8500)
        rows = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["event"], rows[0]["agent_id"], rows[0]["owner_found"], rows[0]["cause"]),
                         ("UserPromptSubmit", aid, True, "owner_found"))
        self.assertEqual(rows[0]["state_counts"], {"PASS": 1})

    def test_task_notification_with_a_note_result_keeps_the_ledger_table_and_adds_no_mismatch(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: when the author used SubagentHandback the `<result>` is only a delivery note, so mismatches() must stay silent on it;
        # failure was "none: new path"; verdict: ADDED; evidence: tests/fixtures/claim_audit/handback/task-notification-agent-handback-note.prompt (queue-operation enqueue content of a live session);
        # action: the same fixture with a result naming a PASS the ledger does not hold must print MISMATCH (positive control).
        sid = "s_notif2"
        author = S.schema()["author_agents"][0]
        aid = "ac08d4c0a1fc17298"
        self.write_agent_types(sid, {aid: author})
        cid = self.claim("s:d1", 3, 1, "pending claim of the note author", session=sid, owner=f"{sid}:{aid}")
        note = self.notif("task-notification-agent-handback-note.prompt")
        text = self.notif_hook(note, sid)["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"agent {aid}", text)
        self.assertNotIn("MISMATCH", text)
        forged = note.replace("This agent's report was delivered to you as a message", f"claim {cid}: PASS")
        text2 = self.notif_hook(forged, sid)["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"MISMATCH: the hand-back reports PASS for claim {cid}, the ledger state is PENDING", text2)

    def test_task_notification_of_a_background_shell_is_not_an_agent(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: a shell task-id has no agent-types entry; it is never annotated and does not read as owner_not_in_ledger;
        # failure was "none: new path"; verdict: ADDED; evidence: tests/fixtures/claim_audit/handback/task-notification-shell.prompt (background Bash notification);
        # action: cause task_id_not_agent is the distinct row.
        sid = "s_notif3"
        self.write_agent_types(sid, {"a3cf0285bd86574cd": S.schema()["author_agents"][0]})
        self.assertIsNone(self.notif_hook(self.notif("task-notification-shell.prompt"), sid))
        rows = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        self.assertEqual([(r["event"], r["agent_id"], r["owner_found"], r["cause"]) for r in rows],
                         [("UserPromptSubmit", "bve89d63h", False, "task_id_not_agent")])

    def test_task_notification_not_completed_or_without_task_id_is_not_annotated(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: only a status `completed` notification is annotated, a header with no task-id is a no-op row;
        # failure was "none: new path"; verdict: ADDED; evidence: the agent fixture with its status or its task-id line altered;
        # action: causes notification_status_not_completed:<status> and no_task_id.
        sid = "s_notif4"
        aid = "a3cf0285bd86574cd"
        self.write_agent_types(sid, {aid: S.schema()["author_agents"][0]})
        base = self.notif("task-notification-agent-no-handback.prompt")
        self.assertIsNone(self.notif_hook(base.replace("<status>completed</status>", "<status>failed</status>"), sid))
        self.assertIsNone(self.notif_hook(base.replace(f"<task-id>{aid}</task-id>\n", ""), sid))
        rows = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        self.assertEqual([(r["agent_id_present"], r["cause"]) for r in rows],
                         [(True, "notification_status_not_completed:failed"), (False, "no_task_id")])

    def test_task_notification_of_a_non_author_agent_without_ledger_rows_is_silent(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: a runner-type agent with no ledger rows prints nothing and records the existing cause no_ledger_rows;
        # failure was "none: new path"; verdict: ADDED; evidence: _annotate returns "" for a non-author with no rows (claim-handback-ledger.py _annotate);
        # action: same cause string as the agent-message path.
        sid = "s_notif5"
        aid = "a3cf0285bd86574cd"
        self.write_agent_types(sid, {aid: "runner"})
        self.assertIsNone(self.notif_hook(self.notif("task-notification-agent-no-handback.prompt"), sid))
        rows = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        self.assertEqual([(r["event"], r["cause"]) for r in rows], [("UserPromptSubmit", "no_ledger_rows")])

    def test_task_notification_in_mode_off_prints_nothing_and_writes_no_event(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: mode off keeps the render head silent for the notification path too, as for an agent-message;
        # failure was "none: new path"; verdict: ADDED; evidence: _handle_task_notification returns on claim_audit_off before any event;
        # action: run with LAIATH_CLAIM_AUDIT=off.
        sid = "s_notif6"
        aid = "a3cf0285bd86574cd"
        self.write_agent_types(sid, {aid: S.schema()["author_agents"][0]})
        self.assertIsNone(self.notif_hook(self.notif("task-notification-agent-no-handback.prompt"), sid, env={"LAIATH_CLAIM_AUDIT": "off"}))
        self.assertEqual(self.read_events(), [])

    def test_task_notification_path_leaves_head_prefixed_and_ordinary_prompts_unchanged(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the notification branch sits before the HEAD test; an ordinary prompt that merely mentions the tag, and the HEAD form, behave as before;
        # failure was "none: new path"; verdict: ADDED; evidence: main() starts-with test on the stripped prompt;
        # action: a prompt that does not START with the tag stays silent with no event, the HEAD form still annotates.
        sid = "s_notif7"
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"), exist_ok=True)
        self.write_agent_types(sid, {"bg1": S.schema()["author_agents"][0]})
        self.assertIsNone(self.notif_hook("please read <task-notification> in the docs", sid))
        self.assertEqual(self.read_events(), [])
        out = self.notif_hook(HANDBACK.format(agent="bg1"), sid)
        self.assertIn("[NO CLAIM]", out["hookSpecificOutput"]["additionalContext"])

    # ---- agent-message prompt with no HEAD line -----------------------------------------------------

    AGENT_MSG = "agent-message-subagent-handback.prompt"
    AGENT_MSG_AID = "a3d73ea64a7f3cd98"

    def test_agent_message_prompt_without_head_line_is_annotated_and_recorded(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: main() returned for a prompt that starts `<agent-message from="` (a live session delivered every agent message this way), so no hand-back was annotated;
        # failure was "subagent_handback_rows 0 and no UserPromptSubmit row from an agent-message"; verdict: ADDED (new coverage of the new prefix, no old check changed);
        # evidence: tests/fixtures/claim_audit/handback/agent-message-subagent-handback.prompt is a captured live agent-message prompt; action: main() accepts MSG_HEAD.
        sid = "s_amsg1"
        aid = self.AGENT_MSG_AID
        self.write_agent_types(sid, {aid: S.schema()["author_agents"][0]})
        self.claim("s:d1", 2, 2, "agent message claim verified", session=sid, owner=f"{sid}:{aid}", reason="ok")
        prompt = self.notif(self.AGENT_MSG)
        self.assertTrue(prompt.startswith('<agent-message from="'))
        out = self.notif_hook(prompt, sid)
        ctx = out["hookSpecificOutput"]
        self.assertEqual(ctx["hookEventName"], "UserPromptSubmit")
        self.assertIn(f"[claim-result] agent {aid}: 1 claim; PASS 1, open 0;", ctx["additionalContext"])
        self.assertLessEqual(len(ctx["additionalContext"]), 8500)
        rows = [e for e in self.read_events() if e.get("event_name") == "claim.handback_annotated"]
        # HOOK-CHANGE-TRIAGE hook-message-contract: the telemetry row names the sender and shows the owner was found, the canary the gap rows count; failure was "no row"; verdict: ADDED; evidence: _handle_user_prompt FROM_RE sender; action: row pinned.
        self.assertEqual([(r["event"], r["agent_id"], r["owner_found"], r["cause"], r["state_counts"]) for r in rows],
                         [("UserPromptSubmit", aid, True, "owner_found", {"PASS": 1})])

    def test_agent_message_prompt_compares_the_real_report_text_not_only_the_frame(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: on this path `_annotate` gets the whole prompt, so mismatches() reads the report lines behind the `[Subagent hand-back]` frame; the frame itself names no claim id and adds no MISMATCH;
        # failure was "none: new path"; verdict: ADDED; evidence: _handle_user_prompt passes `prompt` to _annotate (claim-handback-ledger.py), unlike _handle_task_notification which only has the `<result>` delivery note;
        # action: the fixture alone prints no MISMATCH, the fixture with its report naming a PASS the ledger does not hold prints one (positive control).
        sid = "s_amsg2"
        aid = self.AGENT_MSG_AID
        self.write_agent_types(sid, {aid: S.schema()["author_agents"][0]})
        cid = self.claim("s:d1", 3, 1, "pending claim of the agent message author", session=sid, owner=f"{sid}:{aid}")
        prompt = self.notif(self.AGENT_MSG)
        text = self.notif_hook(prompt, sid)["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"agent {aid}", text)
        self.assertNotIn("MISMATCH", text)
        forged = prompt.replace("Nothing was run.", f"claim {cid}: PASS")
        self.assertNotEqual(forged, prompt)
        text2 = self.notif_hook(forged, sid)["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"MISMATCH: the hand-back reports PASS for claim {cid}, the ledger state is PENDING", text2)

    def test_agent_message_prefix_leaves_head_leading_space_mode_off_and_mentions_unchanged(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the new prefix test is on the stripped prompt, so a leading newline still matches; mode off stays silent with no row; a prompt that only mentions the tag, or an unknown sender, behaves as before;
        # failure was "none: new path"; verdict: ADDED; evidence: main() startswith((HEAD, MSG_HEAD)) on prompt.lstrip(); action: HEAD form unchanged, no row for a non-matching prompt.
        sid = "s_amsg3"
        aid = self.AGENT_MSG_AID
        self.write_agent_types(sid, {aid: S.schema()["author_agents"][0]})
        prompt = self.notif(self.AGENT_MSG)
        self.assertIn("[NO CLAIM]", self.notif_hook("\n" + prompt, sid)["hookSpecificOutput"]["additionalContext"])
        self.assertIn("[NO CLAIM]", self.notif_hook(HANDBACK.format(agent=aid), sid)["hookSpecificOutput"]["additionalContext"])
        before = len(self.read_events())
        self.assertIsNone(self.notif_hook("see the form <agent-message from=\"" + aid + "\"> in the docs", sid))
        self.assertIsNone(self.notif_hook(prompt, sid, env={"LAIATH_CLAIM_AUDIT": "off"}))
        # HOOK-CHANGE-TRIAGE hook-message-contract: same new-path coverage as the mark at the top of this test (mode off writes no row); verdict: ADDED; evidence: the row count equals the count before the non-matching prompts; action: none.
        self.assertEqual(len(self.read_events()), before)


if __name__ == "__main__":
    unittest.main()
