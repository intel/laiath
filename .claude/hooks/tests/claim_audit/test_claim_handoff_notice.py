#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Author hand-off notices per route (R1, R2, R3, R5, R7), `handed_notice` dedupe, `refuted` disposition, and S3 REFUTED exclusion.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_handoff_notice.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_handoff_notice.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

SESSION = "s1"
AGENT = "a1"
OWNER = f"{SESSION}:{AGENT}"
T0 = 10_000.0
FINDING = {
    1: {"scope": "wording", "impact": "none", "cost": "S"},
    2: {"scope": "core", "impact": "part", "cost": "S"},
    3: {"scope": "core", "impact": "irreversible", "cost": "M"},
}


class Led:
    def __init__(self):
        self.rows = []

    def add(self, kind, cid, at, owner=OWNER, **data):
        self.rows.append({"seq": len(self.rows) + 1, "at": at, "kind": kind, "claim_id": cid, "owner": owner, "data": data})
        return self

    def declared(self, cid, at=T0, owner=OWNER, **kw):
        return self.add("declared", cid, at, owner, **{"claim_kind": "other", "label": cid, "text": f"text of {cid}", "evidence": ["cmd:true"], **kw})

    def pending(self, cid, at=T0, owner=OWNER, **kw):
        self.declared(cid, at, owner, **kw)
        self.add("dispatched", cid, at + 1, owner, round=1)
        return self.add("reviewer_launched", cid, at + 1, owner, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)

    def verdicts(self, cid, at, vs, sev=2, owner=OWNER, rnd=1):
        for i, v in enumerate(vs):
            d = {"round": rnd, "revision": 1, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING[sev]
            self.add("verdict", cid, at + i, owner, **d)
        return self

    def fail(self, cid, sev=2, at=T0, owner=OWNER, **kw):
        self.pending(cid, at, owner, **kw)
        return self.verdicts(cid, at + 2, ["REFUTE", "REFUTE"], sev, owner)


class SpyFs:
    def __init__(self, mtimes=None):
        self.m = dict(mtimes or {"out.md": T0 + 500, "fix.py": T0 + 500, "old.py": T0 - 100})
        self.newer_calls = []

    def exists(self, path):
        return path in self.m

    def newer_than(self, path, ts):
        self.newer_calls.append(path)
        return path in self.m and self.m[path] > ts


def ret(claims=("c1",), disp=(), state="done", artifact="out.md"):
    block = {"claims": list(claims), "claim-dispositions": list(disp), "status": {"state": state, "artifact": artifact}}
    return "Finished.\n\n```json\n" + json.dumps(block) + "\n```\n"


def disp(cid, fid, action="refuted", ref=""):
    return {"claim_id": cid, "finding_id": fid, "action": action, "ref": ref}


def decide(led, report, now=T0 + 600, fs=None, waited=False, background=False, handback=False):
    fs = SpyFs() if fs is None else fs
    fold = F.fold(led.rows, now)
    view = {
        "agent_type": "debug",
        "agent_id": AGENT,
        "session_id": SESSION,
        "report": report,
        "fs": fs,
        "background": background,
        "waited": waited,
        "reconcile_now": False,
        "root": "/x",
        "subagents_dir": None,
        "handback_delivered": handback,
    }
    return A.author_decision(view, led.rows, fold, now)


def _r7_live_ledger():
    """Put c1 into AWAITING_MAIN(handed-timer) via T1 while the hold is closed, then reopen the author's hold with c2."""
    led = Led().pending("c1", at=T0)
    led.add("handed_to_main", None, T0 + 10, OWNER, cause="idle-after-report", claims=["c1"])
    led.verdicts("c1", T0 + 20, ["REFUTE", "REFUTE"], sev=2)
    t_after_t1 = T0 + 21 + S.const("T1_idle_s") + 10
    led.declared("c2", at=t_after_t1)
    led.add("dispatched", "c2", t_after_t1 + 1, OWNER, round=1)
    led.add("reviewer_launched", "c2", t_after_t1 + 1, OWNER, round=1, revision=1, launcher="claim-audit-dispatcher", vote=True)
    led.verdicts("c2", t_after_t1 + 2, ["CONFIRM", "CONFIRM"])
    return led, t_after_t1 + 10


class TestAuthorHandoffNotice(unittest.TestCase):
    def test_author_told_per_route(self):
        """Table-driven across R1, R2, R3, R5, R7: asserts route id, claim ids, and 're-audit owner: main'."""
        cases = ("R1", "R2", "R3", "R5", "R7")
        for route in cases:
            with self.subTest(route=route):
                if route == "R1":
                    led = Led().fail("c1", sev=3)
                    c8 = A._ceiling()
                    now = T0 + 100
                    for _ in range(c8 - 1):
                        _r, sp = decide(led, "", now=now)
                        led.rows = L.pseudo_rows(led.rows, sp, now)
                        now += 1
                    res, _sp = decide(led, "", now=now)
                    self.assertEqual(res["decision"], "block")
                    text = res["reason"]
                    last_stop = A._schema_text("author-last-stop")
                    handoff_next = A._render_handoff_text("author-handoff-next", "R1", ["c1"])
                    self.assertIn(last_stop, text)
                    self.assertIn(handoff_next, text)
                    self.assertLess(text.index(last_stop), text.index(handoff_next))
                elif route == "R2":
                    led = Led().pending("c1", at=T0)
                    now = T0 + 200
                    res, _sp = decide(led, "", now=now, waited=True)
                    self.assertEqual((res["decision"], res["kind"]), ("block", "author-round-open"))
                    text = res["reason"]
                    opened = F.fold(led.rows, now).hold_state(OWNER)["opened"]
                    left_s = max(0, int(S.const("T4_author_wait_s") - (now - opened)))
                    self.assertIn(str(left_s), text)
                elif route == "R3":
                    led = Led().pending("c1", at=T0)
                    res, sp = decide(led, ret(), now=T0 + 150, waited=True, handback=True)
                    self.assertEqual((res["decision"], res["cause"]), ("handed", "idle-after-report"))
                    self.assertIn("notice", res)
                    text = res["notice"]
                    self.assertIn(A._render_handoff_text("author-handoff-next", "R3", ["c1"]), text)
                    with tempfile.TemporaryDirectory() as td:
                        now_real = time.time()
                        L.append(td, SESSION, "declared", "c1", OWNER, {"text": "x", "evidence": ["cmd:true"], "claim_kind": "other", "label": "c1"}, at=now_real - 10)
                        L.append(td, SESSION, "dispatched", "c1", OWNER, {"round": 1}, at=now_real - 9)
                        sub = os.path.join(td, "projects", "p", SESSION, "subagents")
                        os.makedirs(sub, exist_ok=True)
                        tp = os.path.join(sub, f"agent-{AGENT}.jsonl")
                        with open(tp, "w", encoding="utf-8") as fh:
                            fh.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
                                {"type": "tool_use", "name": "SubagentHandback", "input": {"message": ret()}}]}}) + "\n")
                        mod = load_hook("claim-author-hold.py")
                        err = io.StringIO()
                        with contextlib.redirect_stderr(err):
                            out_reason = mod.run({"session_id": SESSION, "hook_event_name": "SubagentStop", "agent_type": "debug",
                                                  "agent_id": AGENT, "cwd": td, "agent_transcript_path": tp})
                        self.assertIsNone(out_reason)
                        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-author-hold.py no longer writes the hand-off notice to stderr (exit-0 SubagentStop stderr reaches no model);
                        # failure was "'R3' not found in ''"; verdict: TEST-WRONG; evidence: SID-009 M3/M4;
                        # action: test edited; the notice text itself is still asserted above on decide()["notice"].
                        self.assertEqual(err.getvalue(), "")
                elif route == "R5":
                    led = Led().fail("c1", sev=2).add("rev_exhausted", "c1", T0 + 10, OWNER, revision=1)
                    res, _sp = decide(led, ret(), now=T0 + 20)
                    self.assertEqual(res["decision"], "allow")
                    text = res["notice"]
                    self.assertIn(A._render_handoff_text("author-handed", "R5", ["c1"]), text)
                elif route == "R7":
                    led, now = _r7_live_ledger()
                    res, _sp = decide(led, ret(claims=("c1", "c2")), now=now)
                    self.assertEqual(res["decision"], "allow")
                    text = res["notice"]
                    self.assertIn(A._render_handoff_text("author-handed", "R7", ["c1"]), text)
                # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-open names no route (R2) or owner; it is a wait block, not a hand-off;
                # failure was "'R2' not found in 'claim-author-hold: blocked (author-round-open) ..."; verdict: TEST-WRONG;
                # evidence: agent text names no internal route, the R1/R3/R5/R7 notices still assert both; action: test edited.
                if route != "R2":
                    self.assertIn(route, text)
                self.assertIn("c1", text)
                if route != "R2":
                    self.assertIn("re-audit owner: main", text)

    def test_author_handed_printed_once(self):
        """After R5 or R7 hand-off while the hold is live, the next stop prints `author-handed` once and dedupes via `handed_notice`."""
        for route in ("R5", "R7"):
            with self.subTest(route=route):
                if route == "R5":
                    led = Led().fail("c1", sev=2).add("rev_exhausted", "c1", T0 + 10, OWNER, revision=1)
                    now = T0 + 20
                    claims = ("c1",)
                else:
                    led, now = _r7_live_ledger()
                    claims = ("c1", "c2")
                res1, sp1 = decide(led, ret(claims=claims, state="waiting", artifact=""), now=now, background=True)
                self.assertEqual(res1["decision"], "allow")
                handed_rows = [s for s in sp1 if s[0] == "handed_to_main" and (s[3] or {}).get("cause") == "handed_notice"]
                self.assertEqual(len(handed_rows), 1)
                self.assertEqual(handed_rows[0][3]["claims"], ["c1"])
                self.assertIn(route, res1["notice"])
                led.rows = L.pseudo_rows(led.rows, sp1, now)
                res2, sp2 = decide(led, ret(claims=claims), now=now + 5)
                self.assertEqual(res2["decision"], "allow")
                self.assertNotIn("notice", res2)
                self.assertFalse(any(s[0] == "handed_to_main" and (s[3] or {}).get("cause") == "handed_notice" for s in sp2))

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "out.md"), "w", encoding="utf-8") as fh:
                fh.write("ok\n")
            t_base = time.time() - 50
            L.append(td, SESSION, "declared", "c1", OWNER, {"text": "x", "evidence": ["cmd:true"], "claim_kind": "other", "label": "c1"}, at=t_base)
            L.append(td, SESSION, "dispatched", "c1", OWNER, {"round": 1}, at=t_base + 1)
            L.append(td, SESSION, "reviewer_launched", "c1", OWNER, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=t_base + 1)
            L.append(td, SESSION, "verdict", "c1", OWNER, {"round": 1, "revision": 1, "seat": "s0", "verdict": "REFUTE", "prompt_ok": True, "finding": FINDING[2]}, at=t_base + 2)
            L.append(td, SESSION, "verdict", "c1", OWNER, {"round": 1, "revision": 1, "seat": "s1", "verdict": "REFUTE", "prompt_ok": True, "finding": FINDING[2]}, at=t_base + 3)
            L.append(td, SESSION, "rev_exhausted", "c1", OWNER, {"revision": 1}, at=t_base + 4)
            mod = load_hook("claim-author-hold.py")
            payload = {"session_id": SESSION, "hook_event_name": "SubagentStop", "agent_type": "debug", "agent_id": AGENT,
                       "cwd": td, "last_assistant_message": ret()}   # no live child: a live one holds the stop (D8-2)
            err1 = io.StringIO()
            with contextlib.redirect_stderr(err1):
                self.assertIsNone(mod.run(payload))
            # HOOK-CHANGE-TRIAGE hook-message-contract: claim-author-hold.py dropped the stderr hand-off notice (user-only channel);
            # failure was "'R5' not found in ''"; verdict: TEST-WRONG; evidence: SID-009 M3/M4; action: test edited
            # (notice text and handed_notice dedupe row are asserted above via decide()).
            self.assertEqual(err1.getvalue(), "")
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                self.assertIsNone(mod.run({**payload, "last_assistant_message": ret()}))
            self.assertEqual(err2.getvalue(), "")

    def test_author_refuted_disposition_closes(self):
        """`refuted` closes grade 1/2 non-blocking FAIL and S3 treats REFUTED as closed."""
        for sev in (1, 2):
            with self.subTest(sev=sev):
                led = Led().fail("c1", sev=sev)
                fids = F.fold(led.rows, T0 + 100).finding_ids("c1")[1]
                d = [disp("c1", fid, "refuted", "") for fid in fids]
                res, sp = decide(led, ret(disp=d), now=T0 + 100)
                self.assertEqual((res["decision"], res["why"]), ("allow", "done"))
                cd = [s for s in sp if s[0] == "closed_disposition"]
                self.assertEqual(len(cd), 1)
                self.assertEqual(cd[0][3]["dispositions"], d)
                folded = F.fold(L.pseudo_rows(led.rows, sp, T0 + 100), T0 + 100)
                self.assertEqual(folded.claims["c1"].state, "REFUTED")
                self.assertFalse(folded.owner_hold_live(OWNER))

        # S3 excludes REFUTED: a resumed author with a REFUTED claim (and a new claim) does not count REFUTED as open or defect.
        led2 = Led().fail("c1", sev=2)
        fids2 = F.fold(led2.rows, T0 + 100).finding_ids("c1")[1]
        d2 = [disp("c1", fid, "refuted", "") for fid in fids2]
        res_w, sp_w = decide(led2, ret(disp=d2, state="waiting", artifact=""), now=T0 + 100, background=True)
        self.assertEqual(res_w["decision"], "allow")
        led2.rows = L.pseudo_rows(led2.rows, sp_w, T0 + 100)
        res_empty, _ = decide(led2, ret(claims=("c1",), disp=()), now=T0 + 110)
        self.assertEqual(res_empty["decision"], "allow")
        res_restate, _ = decide(led2, ret(claims=("c1",), disp=d2), now=T0 + 115)
        self.assertEqual(res_restate["decision"], "allow")

    def test_refuted_disposition_writes_row(self):
        """B5-1 rows: `corrected` still enforces `_ref_ok`; `refuted` writes `closed_disposition` and reads no file."""
        led = Led().fail("c1", sev=2)
        fids = F.fold(led.rows, T0 + 100).finding_ids("c1")[1]
        rows_b5 = [
            ("corrected_unchanged_ref", "corrected", "old.py", "block", "author-corrected-not-allowed", None),
            ("corrected_changed_ref", "corrected", "fix.py", "allow", None, "CORRECTED"),
            ("refuted_with_file_ref", "refuted", "old.py", "allow", None, "REFUTED"),
            ("refuted_with_missing_ref", "refuted", "nonexistent/never_read.py", "allow", None, "REFUTED"),
        ]
        for label, action, ref, want_dec, want_kind, want_state in rows_b5:
            with self.subTest(case=label):
                fs = SpyFs()
                d = [disp("c1", fid, action, ref) for fid in fids]
                res, sp = decide(led, ret(disp=d), now=T0 + 100, fs=fs)
                self.assertEqual(res["decision"], want_dec)
                if want_kind is not None:
                    self.assertEqual(res["kind"], want_kind)
                if action == "refuted":
                    self.assertNotIn(ref, fs.newer_calls)
                    cd = [s for s in sp if s[0] == "closed_disposition"]
                    self.assertEqual(len(cd), 1)
                    self.assertEqual(cd[0][3]["dispositions"], d)
                if want_state is not None:
                    folded = F.fold(L.pseudo_rows(led.rows, sp, T0 + 100), T0 + 100)
                    self.assertEqual(folded.claims["c1"].state, want_state)

    def test_refuted_blocking_disposition_refused(self):
        """`refuted` on a blocking claim (critical, irrev, grade 3, or guarded downstream) is refused."""
        cases = (
            ("critical", {"sev": 2, "critical": True}),
            ("irreversible", {"sev": 2, "irrev": True}),
            ("grade_3", {"sev": 3}),
            ("guarded_downstream", {"sev": 2, "downstream": "kernel-design-impl"}),
        )
        for name, kw in cases:
            with self.subTest(case=name):
                sev = kw.pop("sev")
                led = Led().fail("c1", sev=sev, **kw)
                fids = F.fold(led.rows, T0 + 100).finding_ids("c1")[1]
                d = [disp("c1", fid, "refuted", "") for fid in fids]
                res, sp = decide(led, ret(disp=d), now=T0 + 100)
                self.assertEqual(res["decision"], "block")
                self.assertFalse(any(s[0] == "closed_disposition" for s in sp))
                self.assertEqual(F.fold(led.rows, T0 + 100).claims["c1"].state, "FAIL")


if __name__ == "__main__":
    unittest.main(verbosity=2)
