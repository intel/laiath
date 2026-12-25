#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Boundary tests of the S7 code, each added to kill a mutant the AST mutation pass of the S7 build left alive (the report names the rows):
`_claim_render.render_counted` and `supplement_block` swept over every cap with independent properties (the text fits the cap, the
`omitted` count equals the revision blocks missing from the text, `hard` equals "the middle was cut", each claim is rendered or counted)
and a pinned digest of the whole sweep; the one-line clips (`_clip`, the claim id, the `NOT VERIFIED` fields); the lineage lines;
`pass_ids_for`, `_claim_reason` and `standing_check` on stub folds (clip lengths, non-string downstream); the S7 funnel row rules at the
T1 edges; the transcript-scan cap of `supplement-check`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_boundaries.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_boundaries.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402
from test_claim_pass_gate_decision import NOW, OWNER, T0, TYP, multi_rev, passed  # noqa: E402

sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

MARK = R.MARK
T1 = S.const("T1_idle_s")


def dossiers(n, revs, text_len, **kw):
    led = Led()
    for i in range(n):
        multi_rev(led, f"c{i + 1}", TYP, revs=revs, text_len=text_len, at=T0 + i * 1000, **kw)
    fold = F.fold(led.rows, NOW + 10 * n * 1000)
    return [fold.dossier(f"c{i + 1}") for i in range(n)]


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:16]


class CapSet:
    """Set a schema constant for the length of a `with`; the schema dict is the one `S.const` reads."""

    def __init__(self, **kw):
        self.kw, self.old = kw, {}

    def __enter__(self):
        c = S.schema()["constants"]
        for k, v in self.kw.items():
            self.old[k] = c[k]
            c[k] = v

    def __exit__(self, *a):
        S.schema()["constants"].update(self.old)


class TestRenderCountedSweep(unittest.TestCase):
    def test_every_cap_gives_a_fitting_text_with_a_structured_count(self):
        d = dossiers(1, 4, 70)[0]
        full, om, hard = R.render_counted(d, "downstream", cap=10 ** 6)
        self.assertEqual((om, hard), (0, False))
        self.assertNotIn(MARK, full)
        earlier = [R._revision_block(r, "downstream", S.const("supplement_text_max_chars"), S.const("supplement_item_max_chars"))
                   for r in d["revisions"][:-1]]
        self.assertEqual(len(earlier), 3)
        seen, rows = set(), []
        for cap in range(0, len(full) + 6):
            text, om, hard = R.render_counted(d, "downstream", cap=cap)
            have = sum(1 for b in earlier if b in text)
            self.assertEqual(om, len(earlier) - have, (cap, om, have))               # a structured count, equal to what the text lacks
            self.assertEqual(hard, MARK in text, cap)                                # the middle was cut exactly when the text says so
            if cap >= len(full):
                self.assertEqual((text, om, hard), (full, 0, False), cap)            # a cap the text fits in changes nothing (the `>=` edge)
            elif not hard:
                self.assertLessEqual(len(text), cap, cap)
                self.assertIn(f"{om} earlier revision(s) omitted, see ledger", text)
            if hard and cap >= 300:
                self.assertLessEqual(len(text), cap, cap)
            seen.add((om, hard))
            rows.append([cap, len(text), om, hard, hashlib.sha256(text.encode()).hexdigest()[:8]])
        self.assertIn((0, False), seen)
        self.assertTrue(any(h for _o, h in seen) and any(o and not h for o, h in seen), seen)
        self.assertEqual(digest(rows), PIN_RENDER_SWEEP)

    def test_the_default_includes_the_current_revision_for_the_reviewer(self):
        d = dossiers(1, 2, 20)[0]
        text, _om, _hard = R.render_counted(d, "reviewer")
        self.assertIn("--- current revision ---", text)
        text, _om, _hard = R.render_counted(d, "reviewer", include_current=False)
        self.assertNotIn("--- current revision ---", text)
        self.assertIn("--- current revision ---", R.render(d, "reviewer"))

    def test_the_lineage_lines_of_the_downstream_rendering(self):
        d = dossiers(1, 1, 20)[0]
        for lin, want in (({"supersedes": "c7"}, "corrects an earlier PASS: c7"), ({"ext_ref": "doc-9"}, "corrects an earlier PASS: doc-9"),
                          ({"supersedes": "c7", "ext_ref": "doc-9"}, "corrects an earlier PASS: c7"), ({}, None), (None, None)):
            text = R.render_counted({**d, "lineage": lin}, "downstream")[0]
            if want:
                self.assertIn(want + "\n", text + "\n")
                self.assertEqual(len([x for x in text.split("\n") if x.startswith("corrects an earlier PASS")]), 1)
            else:
                self.assertNotIn("corrects an earlier PASS", text)
        self.assertNotIn("corrects an earlier PASS", R.render_counted(d, "downstream")[0])

    def test_clip_is_exact_at_its_edges(self):
        self.assertEqual(R._clip("abcde", 5), "abcde")
        self.assertEqual(R._clip("abcdef", 5), "abcdef"[:max(0, 5 - len(MARK))] + MARK)
        self.assertEqual(R._clip("abcdef", 2), MARK)                                  # an n under the marker keeps no text, only the marker
        self.assertEqual(R._clip("abcdef", 0), MARK)
        self.assertEqual(R._clip("x " * 50, 100), " ".join(["x"] * 50))
        self.assertEqual(R._clip(None, 5), "")

    def test_the_claim_id_is_clipped_at_80_in_the_head_line(self):
        d = {**dossiers(1, 1, 20)[0], "claim_id": "i" * 100}
        head = R.render_counted(d, "downstream")[0].split("\n")[0]
        self.assertTrue(head.startswith("CLAIM " + "i" * (80 - len(MARK)) + MARK + " ("), head)
        d["claim_id"] = "j" * 80
        self.assertTrue(R.render_counted(d, "downstream")[0].startswith("CLAIM " + "j" * 80 + " ("))


class TestSupplementSweep(unittest.TestCase):
    def test_every_cap_gives_a_bounded_block_that_names_what_it_omits(self):
        rows = []
        nv_sets = [(), (("c9", "unknown to this session"),),
                   (("c8", "state FAIL, not PASS"), ("c9", "PASS is for kernel-implement"), ("c7", "x"), ("c6", "y"))]
        for n in (1, 2, 3):
            ds = dossiers(n, 4, 90)
            for nv in nv_sets:
                for cap in range(150, 3300, 23):
                    with CapSet(supplement_max_chars=cap):
                        text, cut = R.supplement_block(ds, nv)
                    lines = text.split("\n")
                    self.assertTrue(lines[0].startswith("VERIFIED CLAIMS (render_version"), cap)
                    self.assertEqual(lines[-1], R.SUPPLEMENT_END)
                    claims = sum(1 for x in lines if x.startswith("CLAIM c"))
                    om = [x for x in lines if x.endswith("claim(s) omitted, see ledger")]
                    gone = int(om[0].split()[0]) if om else 0
                    fallback = len(lines) > 1 and lines[-2].endswith(MARK)                  # a cap under the fixed lines: the bound wins, the middle is cut
                    if not fallback:
                        self.assertEqual(claims + gone, n, (n, cap, claims, gone))           # each claim is rendered or counted, never lost
                    shown_nv = [x for x in lines if x.startswith("NOT VERIFIED: ")]
                    if not fallback:
                        self.assertEqual(len(shown_nv), min(len(nv), S.const("batch_cap")))
                    self.assertGreaterEqual(cut, max(0, len(nv) - S.const("batch_cap")) + (0 if fallback else gone), (cap, cut))
                    if cap >= 1200:
                        self.assertLessEqual(len(text), cap, (n, cap, len(text)))
                    rows.append([n, len(nv), cap, len(text), cut, hashlib.sha256(text.encode()).hexdigest()[:8]])
        self.assertTrue(any(r[4] == 0 for r in rows) and any(r[4] > 0 for r in rows))
        self.assertEqual(digest(rows), PIN_SUPPLEMENT_SWEEP)

    def test_the_not_verified_fields_are_clipped_at_80_and_120(self):
        ds = dossiers(1, 1, 20)
        text, cut = R.supplement_block(ds, [("i" * 100, "r" * 200)])
        line = [x for x in text.split("\n") if x.startswith("NOT VERIFIED: ")][0]
        self.assertEqual(line, "NOT VERIFIED: " + "i" * (80 - len(MARK)) + MARK + " (" + "r" * (120 - len(MARK)) + MARK + ")")
        line = [x for x in R.supplement_block(ds, [("i" * 80, "r" * 120)])[0].split("\n") if x.startswith("NOT VERIFIED: ")][0]
        self.assertEqual(line, "NOT VERIFIED: " + "i" * 80 + " (" + "r" * 120 + ")")
        self.assertEqual(cut, 0)                                                      # a clipped field names itself and is not counted

    def test_the_cut_counts_each_omission_kind_once(self):
        ds = dossiers(1, 4, 70)
        for cap in (6000, 2500, 1500, 1100, 700):
            text, cut = R.supplement_block(ds)
            with CapSet(supplement_max_chars=cap):
                text, cut = R.supplement_block(ds)
            _t, om, hard = R.render_counted(ds[0], "downstream", cap=max(0, cap - 200)) if cap > 500 else ("", 0, False)
            gone = 1 if "claim(s) omitted" in text else 0
            self.assertGreaterEqual(cut, gone, cap)
        with CapSet(supplement_max_chars=1100):
            text, cut = R.supplement_block(ds)
        self.assertTrue(cut >= 1 and "revision(s) omitted" in text or "claim(s) omitted" in text or MARK in text, (cut, text))
        self.assertEqual(R.supplement_block([], ())[1], 0)
        one = R.supplement_block([], [("a", "b")] * 5)
        self.assertEqual(one[1], 2)                                                   # 5 lines, 3 shown: the 2 past the batch cap are counted
        self.assertEqual(len([x for x in one[0].split("\n") if x.startswith("NOT VERIFIED")]), 3)


    def test_a_cap_that_the_block_exactly_fills_leaves_it_whole_and_a_tiny_cap_keeps_only_the_markers(self):
        ds = dossiers(2, 3, 40)
        nv = [("c9", "unknown to this session")]
        rows = []
        for nvs in ([], nv, nv * 2):
            for cap in range(0, 520):                                                  # every cap, so the edge len == cap is met in each structure
                with CapSet(supplement_max_chars=cap):
                    text, cut = R.supplement_block(ds, nvs)
                rows.append([cap, len(nvs), len(text), cut, hashlib.sha256(text.encode()).hexdigest()[:8]])
        self.assertEqual(digest(rows), PIN_SUPPLEMENT_SMALL)
        for cap in (0, 1, 5, 20, 30):
            with CapSet(supplement_max_chars=cap):
                text, cut3 = R.supplement_block(ds, nv)
            self.assertTrue(text.startswith(MARK) and text.endswith("\n" + R.SUPPLEMENT_END), (cap, text))   # only the marker and the end line remain
            self.assertGreaterEqual(cut3, 1)


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class TestStandingStubs(unittest.TestCase):
    def fold(self, **claims):
        return Obj(claims=claims)

    def test_the_reason_texts_and_their_clips(self):
        ok = Obj(state="PASS", pass_superseded_by=None, downstream=TYP)
        self.assertIsNone(PG._claim_reason(ok, TYP))
        self.assertEqual(PG._claim_reason(None, TYP), "unknown to this session")
        self.assertEqual(PG._claim_reason(Obj(state="S" * 100, pass_superseded_by=None, downstream=TYP), TYP), "state " + "S" * 40 + ", not PASS")
        self.assertEqual(PG._claim_reason(Obj(state="PASS", pass_superseded_by="c" * 100, downstream=TYP), TYP), "PASS superseded by " + "c" * 80)
        self.assertEqual(PG._claim_reason(Obj(state="PASS", pass_superseded_by=None, downstream="d" * 100), TYP), "PASS is for " + "d" * 40)
        for ds in (None, "", 5, ["x"], True, 0):
            self.assertEqual(PG._claim_reason(Obj(state="PASS", pass_superseded_by=None, downstream=ds), TYP), "PASS is for no downstream agent",
                             ds)                                                      # only a non-empty string names a type
        self.assertEqual(PG._one("x" * 200, 80), "x" * 80)
        self.assertEqual(PG._one("a\n b", 80), "a b")

    def test_pass_ids_for_takes_at_most_batch_cap_by_default(self):
        claims = {f"c{i}": Obj(state="PASS", pass_superseded_by=None, downstream=TYP) for i in range(1, 7)}
        claims["c0"] = Obj(state="FAIL", pass_superseded_by=None, downstream=TYP)
        fold = self.fold(**claims)
        self.assertEqual(PG.pass_ids_for(fold, TYP), ["c1", "c2", "c3"][:S.const("batch_cap")])
        self.assertEqual(len(PG.pass_ids_for(fold, TYP)), S.const("batch_cap"))
        self.assertEqual(PG.pass_ids_for(fold, TYP, 2), ["c1", "c2"])
        self.assertEqual(PG.pass_ids_for(fold, TYP, 0), [])
        self.assertEqual(len(PG.pass_ids_for(fold, TYP, 100)), 6)
        self.assertEqual(PG.pass_ids_for(fold, "other"), [])

    def test_standing_check_orders_dedupes_and_skips_foreign_ids(self):
        ok = Obj(state="PASS", pass_superseded_by=None, downstream=TYP)
        bad = Obj(state="FAIL", pass_superseded_by=None, downstream=TYP)
        fold = self.fold(c1=ok, c2=bad)
        self.assertEqual(PG.standing_check(fold, TYP, ["c2", "c1", "c1", "c9", 5, None, ["c1"], "c2"]),
                         (["c1"], [("c2", "state FAIL, not PASS"), ("c9", "unknown to this session")]))


class TestFunnelEdges(unittest.TestCase):
    def reached(self, deny_at, reg_at, owner="o", reg_owner="o", kind="declared"):
        s7, pend = CF._s7_counters(), {}
        CF._s7_row(s7, F.fold([], 0), pend, {"kind": "pass_denied", "at": deny_at, "owner": owner}, {"why": "no_header"})
        CF._s7_reached(s7, pend, {"kind": kind, "at": reg_at, "owner": reg_owner}, T1)
        return s7["denied_then_registered"], pend

    def test_a_registration_at_the_deny_instant_and_at_t1_counts_one_past_it_does_not(self):
        self.assertEqual(self.reached(100, 100)[0], 1)
        self.assertEqual(self.reached(100, 100 + T1)[0], 1)
        self.assertEqual(self.reached(100, 100 + T1 + 1)[0], 0)
        self.assertEqual(self.reached(100, 99)[0], 0)
        self.assertEqual(self.reached(100, 99)[1], {"o": [100]})                        # a row BEFORE the deny leaves it pending
        self.assertEqual(self.reached(100, 100 + T1 + 1)[1], {"o": []})                  # one past T1 drops it
        self.assertEqual(self.reached(100, 105, reg_owner="p")[0], 0)

    def test_a_deny_row_is_pending_only_with_a_finite_time_and_a_string_owner(self):
        for at, owner in (("x", "o"), (None, "o"), (float("nan"), "o"), (5, 5), (5, None), (5, ["o"])):
            s7, pend = CF._s7_counters(), {}
            CF._s7_row(s7, F.fold([], 0), pend, {"kind": "pass_denied", "at": at, "owner": owner}, {"why": "no_header"})
            self.assertEqual(pend, {}, (at, owner))
            self.assertEqual(s7["pass_denied"], 1)
        s7, pend = CF._s7_counters(), {}
        CF._s7_row(s7, F.fold([], 0), pend, {"kind": "pass_denied", "at": 5, "owner": "o"}, {"why": "no_header"})
        self.assertEqual(pend, {"o": [5]})


class TestSupplementCheckRowFilter(unittest.TestCase):
    def test_only_a_well_formed_updated_input_supplement_row_is_checked(self):
        forged = [{"seq": 1, "kind": "pass_denied", "data": {"mode": "updated_input", "block_sha": "a" * 12}},
                  {"seq": 2, "kind": "supplement_injected", "data": 5},
                  {"seq": 3, "kind": "supplement_injected", "data": None},
                  {"seq": 4, "kind": "supplement_injected", "data": {"mode": "pasted", "block_sha": "b" * 12}},
                  {"seq": 5, "kind": "supplement_fallback", "data": {"mode": "updated_input", "block_sha": "c" * 12}},
                  {"seq": 6, "kind": "supplement_injected", "data": {"mode": "updated_input", "block_sha": "d" * 12}},
                  {"seq": 7, "kind": "supplement_injected", "data": {"mode": "updated_input"}}]
        old = CF.L.read_rows
        CF.L.read_rows = lambda root, session: (forged, [])
        try:
            with tempfile.TemporaryDirectory() as sub:
                res = CF.supplement_check("/nonexistent", "s1", sub)
        finally:
            CF.L.read_rows = old
        self.assertEqual([(x["seq"], x["result"]) for x in res["rows"]], [(6, "no_transcript"), (7, "mismatch")])      # a row with no string block_sha is no match


class TestTranscriptScanCap(unittest.TestCase):
    def test_only_the_newest_200_transcripts_are_read(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            sub = os.path.join(root, "subagents")
            os.makedirs(sub)
            led = passed(Led())
            for r in led.rows:
                L.append(root, "s1", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
            rows, _ = L.read_rows(root, "s1")
            block, _cut = R.supplement_block([F.fold(rows, NOW).dossier("c1")])
            L.append(root, "s1", "supplement_injected", None, "s1:main",
                     {"downstream": TYP, "ids": ["c1"], "mode": "updated_input", "block_sha": PG.block_sha(block), "chars": len(block), "cut": 0}, at=NOW)
            for i in range(201):
                path = os.path.join(sub, f"agent-{i:03d}.jsonl")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(json.dumps({"type": "user", "message": {"role": "user", "content": ("x\n\n" + block) if i == 0 else "nothing"}}) + "\n")
                os.utime(path, (1_000_000 + i, 1_000_000 + i))                         # agent-000 is the oldest: the 201st by age
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual([x["result"] for x in res["rows"]], ["unverified"])                   # not "no_transcript": an older transcript may hold it
            os.utime(os.path.join(sub, "agent-000.jsonl"), (2_000_000, 2_000_000))
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual([x["result"] for x in res["rows"]], ["match"])


class TestSupplementCheckRoundOne(unittest.TestCase):
    def listing(self, root, sub, block, n=201, holder=None):
        """`n` transcripts, `agent-000` the oldest; `holder` (an index) holds `block`, the others hold nothing."""
        for i in range(n):
            path = os.path.join(sub, f"agent-{i:03d}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "user", "message": {"role": "user", "content": ("x\n\n" + block) if i == holder else "nothing"}}) + "\n")
            os.utime(path, (1_000_000 + i, 1_000_000 + i))

    def test_r1_a3_a_capped_scan_that_finds_nothing_is_unverified_and_fails_the_check_never_a_mismatch(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            sub = os.path.join(root, "subagents")
            os.makedirs(sub)
            led = passed(Led())
            for r in led.rows:
                L.append(root, "s1", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
            rows, _ = L.read_rows(root, "s1")
            block, _cut = R.supplement_block([F.fold(rows, NOW).dossier("c1")])
            L.append(root, "s1", "supplement_injected", None, "s1:main",
                     {"downstream": TYP, "ids": ["c1"], "mode": "updated_input", "block_sha": PG.block_sha(block), "chars": len(block), "cut": 0}, at=NOW)
            self.listing(root, sub, block, 201, holder=0)
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual((res["capped"], res["unverified"], res["mismatch"], [x["result"] for x in res["rows"]]), (True, 1, 0, ["unverified"]))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = CF.main(["supplement-check", "--session", "s1", "--root", root, "--subagents-dir", sub])
            self.assertEqual(code, 1)                                                              # an unverified row is no pass
            self.assertTrue(json.loads(buf.getvalue())["capped"])
            os.remove(os.path.join(sub, "agent-200.jsonl"))                                         # 200 transcripts: the scan is whole
            self.listing(root, sub, block, 200, holder=0)
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual((res["capped"], res["unverified"], [x["result"] for x in res["rows"]]), (False, 0, ["match"]))

    def test_r1_a3_a_row_whose_dispatch_never_launched_is_no_transcript_not_a_mismatch(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            sub = os.path.join(root, "subagents")
            os.makedirs(sub)
            led = passed(Led())
            passed(led, "c9", TYP, T0 + 500)
            for r in led.rows:
                L.append(root, "s1", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
            rows, _ = L.read_rows(root, "s1")
            f = F.fold(rows, NOW + 600)
            b1, b9 = R.supplement_block([f.dossier("c1")])[0], R.supplement_block([f.dossier("c9")])[0]
            for cid, blk in (("c1", b1), ("c9", b9)):
                L.append(root, "s1", "supplement_injected", None, "s1:main",
                         {"downstream": TYP, "ids": [cid], "mode": "updated_input", "block_sha": PG.block_sha(blk), "chars": len(blk), "cut": 0}, at=NOW)
            self.listing(root, sub, b9, 1, holder=0)                                                 # only the c9 dispatch reached a subagent (c1's was denied by another hook)
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual([x["result"] for x in res["rows"]], ["no_transcript", "match"])
            self.assertEqual((res["mismatch"], res["unverified"], res["capped"]), (0, 0, False))
            with open(os.path.join(sub, "agent-000.jsonl"), "w", encoding="utf-8") as fh:             # the c1 block that reached it is not the one the row hashed
                fh.write(json.dumps({"type": "user", "message": {"role": "user", "content": "x\n\n" + b9.replace("text of c9", "text of c1 changed")}}) + "\n")
            res = CF.supplement_check(root, "s1", sub)
            self.assertEqual([x["result"] for x in res["rows"]], ["no_transcript", "mismatch"])      # the ids of the c9 row name that block: changed text, same claim


PIN_RENDER_SWEEP = "0b2ee0e35c1cae57"
PIN_SUPPLEMENT_SWEEP = "60618ea9c1cdaaa3"
PIN_SUPPLEMENT_SMALL = "1153db61846425e7"

if __name__ == "__main__":
    unittest.main()
