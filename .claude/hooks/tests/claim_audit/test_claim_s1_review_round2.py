#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S1 code review round 2 (fix pass 2): one test per row, each failing with its fix reverted (fix-pass-2-report.json).

 non-list evidence and non-mapping evidence_hash in the fold writers (Fold._amended, Fold._declared)
 FIFO, device and oversized files at every hook-side read and append path (ledger, anchor, gaps, kill switch,
        .current-task, hook-error log): bounded, regular-file-only, never a hang
 `_drain` over gaps.jsonl lines that are no object or carry unhashable fields
 to outcome-table branches and deny-text details that survived a one-line mutant
 a non-object stdin body is a visible HOOK-ERROR with a record, never a silent allow

Run with:
    python3 -I .claude/hooks/tests/claim_audit/test_claim_s1_review_round2.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_s1_review_round2.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
import _safe_io as IO  # noqa: E402
from test_claim_gate_decision import Led, NOW, PROVE, SUB, agent, decide, entry, kinds, passed, skill  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
HANG_S = 12                                   # a hook that is still running after this long is hung on a special file


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.log = os.path.join(self.root, "hook-errors.jsonl")

    def run_hook(self, payload=None, raw=None, env=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "CLAIM_GATE_PROVE")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = self.log
        e.update(env or {})
        try:
            r = subprocess.run([sys.executable, "-I", "-S", HOOK],
                               input=(raw if raw is not None else json.dumps(payload)).encode(),
                               capture_output=True, env=e, timeout=HANG_S)
        except subprocess.TimeoutExpired:
            self.fail("the hook hung on a special file (killed after %d s: no decision, no signal)" % HANG_S)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def records(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log, encoding="utf-8") as f:
            return [json.loads(ln) for ln in f if ln.strip()]


def reg_payload(sid="s1", n=1):
    return {"session_id": sid, "tool_use_id": f"t{n}", "tool_name": "Skill",
            "tool_input": {"skill": "claim-audit", "args": json.dumps([entry()])}}


class TestX1FoldCoercion(unittest.TestCase):
    """every `list(...)` and `dict(...)` over an author or ledger field of the fold goes through `as_list` / `as_dict`."""

    def rows(self, **amend):
        return [{"seq": 1, "at": 1000, "kind": "declared", "claim_id": "c1", "owner": "s1:main",
                 "data": {"text": "t", "label": "l", "evidence": ["cmd:x"], "claim_kind": "other"}},
                {"seq": 2, "at": 1001, "kind": "amended", "claim_id": "c1", "owner": "s1:main",
                 "data": dict({"text": "t2", "reason": "r"}, **amend)}]

    def test_amended_non_list_evidence_is_no_evidence_never_characters_or_a_crash(self):
        for ev in ("abc", 5, True, 1.5, {"a": 1}, None):
            c = F.fold(self.rows(evidence=ev), 1100.0).claims["c1"]
            self.assertEqual((c.revision, c.evidence), (2, []), repr(ev))

    def test_amended_non_mapping_evidence_hash_is_empty_never_a_crash(self):
        for h in ([1], "ab", 5, True, [["a", "b"]]):
            c = F.fold(self.rows(evidence=["cmd:y"], evidence_hash=h), 1100.0).claims["c1"]
            self.assertEqual((c.revision, c.evidence, c.evidence_hash), (2, ["cmd:y"], {}), repr(h))

    def test_declared_non_mapping_evidence_hash_is_empty_never_a_crash(self):
        for h in ([1], "ab", 5, True, [["a", "b"]]):
            rows = self.rows()[:1]
            rows[0]["data"]["evidence_hash"] = h
            self.assertEqual(F.fold(rows, 1100.0).claims["c1"].evidence_hash, {}, repr(h))

    def test_entry_to_data_amendment_that_is_no_object_or_holds_a_non_list_addresses_never_raises(self):
        base = entry(amendment={"reason": "r", "addresses": "abc"})
        self.assertNotIn("addresses", S.entry_to_data(base, "amended"))
        self.assertEqual(S.entry_to_data(dict(base, amendment=[1]), "amended")["reason"], "")
        self.assertEqual(S.entry_to_data(entry(amendment={"reason": "r", "addresses": ["f1"]}), "amended")["addresses"], ["f1"])

    def test_as_dict_is_the_sibling_of_as_list(self):
        self.assertEqual((S.as_dict({"a": 1}), S.as_dict([1]), S.as_dict("x"), S.as_dict(None)), ({"a": 1}, {}, {}, {}))


class TestY1SpecialFiles(HookCase):
    """a FIFO, a device or an oversized file at any hook-side path is a recorded outcome, never a hang."""

    def ledger_dir(self):
        d = L.ledger_dir(self.root)
        os.makedirs(d, exist_ok=True)
        return d

    def fifo(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.mkfifo(path)

    def test_ledger_fifo_fails_open_with_a_visible_hook_error_and_no_hang(self):
        self.fifo(L.ledger_path(self.root, "s1"))
        out = self.run_hook(reg_payload())
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.records()), 1)

    def test_ledger_symlinked_to_a_device_is_read_error_not_an_unbounded_read(self):
        if not os.path.exists("/dev/zero"):
            self.skipTest("no /dev/zero")
        self.ledger_dir()
        os.symlink("/dev/zero", L.ledger_path(self.root, "s1"))
        out = self.run_hook(reg_payload())
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-dispatch-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        rows, problems = L.read_rows(self.root, "s1")
        self.assertEqual((rows, [p.split(":")[0] for p in problems]), ([], ["read_error"]))

    def test_anchor_fifo_is_anchor_unreadable_and_no_hang(self):
        self.run_hook(reg_payload())
        os.unlink(os.path.join(self.ledger_dir(), "s1.anchor"))
        self.fifo(os.path.join(self.ledger_dir(), "s1.anchor"))
        t = time.time()
        rows, problems = self.read_in_subprocess("s1")
        self.assertLess(time.time() - t, HANG_S)
        self.assertEqual(len(rows), 1)
        self.assertIn("anchor_unreadable", problems)

    def read_in_subprocess(self, sid):
        code = ("import sys, json; sys.path.insert(0, %r); import _claim_ledger as L; "
                "r, p = L.read_rows(%r, %r); print(json.dumps([r, p]))" % (HOOKS_DIR, self.root, sid))
        try:
            r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, timeout=HANG_S)
        except subprocess.TimeoutExpired:
            self.fail("read_rows hung on a special file")
        return json.loads(r.stdout.decode())

    def test_kill_switch_file_fifo_is_ignored_and_no_hang(self):
        self.fifo(os.path.join(self.root, ".laiath", ".claim-gates-off"))
        out = json.loads(self.run_hook(reg_payload()))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")      # the gate stays on

    def test_gaps_fifo_does_not_hang_the_session_id_unreadable_path_or_a_decision(self):
        self.fifo(os.path.join(self.ledger_dir(), "gaps.jsonl"))
        bad = {"session_id": None, "tool_use_id": "t1", "tool_name": "Skill",
               "tool_input": {"skill": "claim-audit", "args": "[]"}}
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-dispatch-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_hook(bad), "")                                          # no hang: _spooled and _gap; the lost spool write is in the fault record (R3-Y-3)
        out = json.loads(self.run_hook(reg_payload()))                                    # _drain over the same FIFO
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual([r["kind"] for r in L.read_rows(self.root, "s1")[0]], ["declared"])

    def test_current_task_and_hook_error_log_fifo_do_not_hang_the_error_path(self):
        self.fifo(os.path.join(self.root, ".laiath", ".current-task"))
        self.fifo(os.path.join(self.root, ".laiath", ".hook-errors.jsonl"))
        e = {k: v for k, v in os.environ.items() if k not in ("LAIATH_HOOK_ERROR_LOG", "PYTEST_CURRENT_TEST")}      # PYTEST_CURRENT_TEST redirects the log to a tmp file (_hook_errors.log_path), which would skip the special files this test exists for
        e["CLAUDE_PROJECT_DIR"] = self.root
        try:
            r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=b"[1]", capture_output=True, env=e, timeout=HANG_S)
        except subprocess.TimeoutExpired:
            self.fail("the HOOK-ERROR path hung on a special file")
        self.assertIn("HOOK-ERROR claim-dispatch-gate", r.stdout.decode())

    def test_oversized_ledger_is_read_error_and_nothing_is_appended(self):
        L.append(self.root, "s1", "declared", None, "s1:main", {"text": "t"})
        with open(L.ledger_path(self.root, "s1"), "ab") as f:
            f.truncate(L.LEDGER_MAX_BYTES + 1)
        size = os.path.getsize(L.ledger_path(self.root, "s1"))
        rows, problems = L.read_rows(self.root, "s1")
        self.assertEqual((rows, problems[0].split(":")[0]), ([], "read_error"))
        self.assertIsNone(L.append(self.root, "s1", "declared", None, "s1:main", {"text": "t2"}))
        errs = []
        self.assertEqual(L.transact(self.root, "s1", lambda r, f: (1, []), errors=errs), (None, None))
        self.assertEqual(len(errs), 1)
        self.assertEqual(os.path.getsize(L.ledger_path(self.root, "s1")), size)

    def test_drain_leaves_a_fifo_spool_where_it_is_and_never_moves_it(self):
        gp = os.path.join(self.ledger_dir(), "gaps.jsonl")
        self.fifo(gp)
        moved = []
        real = os.replace
        L.os.replace = lambda a, b: (moved.append(a), real(a, b))[1]
        try:
            L._drain(self.root, "s1", [], [])
        finally:
            L.os.replace = real
        self.assertEqual(moved, [])
        self.assertTrue(stat.S_ISFIFO(os.stat(gp).st_mode))

    def test_truncate_torn_on_a_fifo_or_an_oversized_file_raises_at_once_and_touches_nothing(self):
        p = L.ledger_path(self.root, "s1")
        self.ledger_dir()
        os.mkfifo(p)
        code = ("import sys; sys.path.insert(0, %r); import _claim_ledger as L, _safe_io as IO\n"
                "try: L._truncate_torn(%r)\nexcept IO.NotRegular: print('refused')\n" % (HOOKS_DIR, p))
        try:
            r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, timeout=HANG_S)
        except subprocess.TimeoutExpired:
            self.fail("_truncate_torn hung on a FIFO ledger")
        self.assertEqual(r.stdout.decode().strip(), "refused")
        os.unlink(p)
        with open(p, "wb") as f:
            f.write(b"x")
            f.truncate(L.LEDGER_MAX_BYTES + 1)
        with self.assertRaises(IO.NotRegular):
            L._truncate_torn(p)
        self.assertEqual(os.path.getsize(p), L.LEDGER_MAX_BYTES + 1)

    def test_a_ledger_read_that_fails_after_the_regular_check_is_never_appended_to(self):
        L.append(self.root, "s1", "declared", None, "s1:main", {"text": "t"})
        size = os.path.getsize(L.ledger_path(self.root, "s1"))
        real = L.IO.read_bytes

        def broken(path, n):
            if path.endswith("s1.jsonl"):
                raise OSError(5, "I/O error")
            return real(path, n)
        L.IO.read_bytes = broken
        try:
            errs = []
            self.assertEqual(L.transact(self.root, "s1", lambda r, f: (1, []), errors=errs), (None, None))
            self.assertEqual(len(errs), 1)
            self.assertIsNone(L.append(self.root, "s1", "declared", None, "s1:main", {"text": "t2"}))
        finally:
            L.IO.read_bytes = real
        self.assertEqual(os.path.getsize(L.ledger_path(self.root, "s1")), size)

    def test_gaps_spool_stops_taking_lines_at_its_bound(self):
        os.makedirs(self.ledger_dir(), exist_ok=True)
        with open(os.path.join(self.ledger_dir(), "gaps.jsonl"), "wb") as f:
            f.truncate(L.GAPS_MAX_BYTES)
        L._gap(self.root, "s1", "append_error", attempted="x")
        self.assertEqual(os.path.getsize(os.path.join(self.ledger_dir(), "gaps.jsonl")), L.GAPS_MAX_BYTES)

    def test_safe_io_refuses_fifo_device_and_oversized_and_reads_a_regular_file(self):
        d = self.root
        os.mkfifo(os.path.join(d, "p"))
        with open(os.path.join(d, "ok"), "wb") as f:
            f.write(b"ab\xff")
        with open(os.path.join(d, "big"), "wb") as f:
            f.write(b"x" * 11)
        with self.assertRaises(IO.NotRegular):
            IO.read_bytes(os.path.join(d, "p"), 100)
        with self.assertRaises(IO.NotRegular):
            IO.read_bytes(os.path.join(d, "big"), 10)
        with self.assertRaises(FileNotFoundError):
            IO.read_bytes(os.path.join(d, "none"), 10)
        with self.assertRaises(OSError):                                   # a FIFO without a reader: at once, not a hang
            IO.append_text(os.path.join(d, "p"), "x")
        self.assertEqual(IO.read_text(os.path.join(d, "ok"), 10), "ab�")


class TestY2Drain(unittest.TestCase):
    """gaps.jsonl lines of the wrong shape never fail the deciding call or orphan the spool."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name

    def spool(self, *lines):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def test_non_object_and_unhashable_lines_do_not_raise_and_other_lines_are_mirrored(self):
        mine = json.dumps({"ts": 5, "session": "s1", "kind": "lock_timeout", "claim_id": "c1"})
        other = json.dumps({"ts": 6, "session": "s9", "kind": "lock_timeout"})
        self.spool("[1]", "null", "5", '"str"', json.dumps({"session": "s1", "kind": "field_unreadable", "what": ["x"]}),
                   json.dumps({"session": "s1", "kind": "field_unreadable", "what": {"a": 1}}), other, mine)
        errs = []
        result, written = L.transact(self.root, "s1", lambda rows, fold: ("ok", []), errors=errs)
        self.assertEqual((result, errs), ("ok", []))
        kinds_ = [r["kind"] for r in written]
        self.assertIn("lock_timeout", kinds_)
        self.assertEqual(kinds_.count("hook_gap"), 1)                       # the two unhashable `what` lines are one mirror
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            self.assertEqual([json.loads(x)["session"] for x in f if x.strip()], ["s9"])    # the other session's line stays
        self.assertEqual([n for n in os.listdir(L.ledger_dir(self.root)) if ".drain" in n], [])

    def test_non_number_ts_and_non_string_claim_id_do_not_poison_the_mirror_row(self):
        self.spool(json.dumps({"ts": [1], "session": "s1", "kind": "lock_timeout", "claim_id": ["c1"]}))
        errs = []
        _r, written = L.transact(self.root, "s1", lambda rows, fold: (1, []), errors=errs)
        self.assertEqual((errs, written[0]["claim_id"]), ([], None))
        self.assertIsInstance(written[0]["at"], float)
        self.assertEqual(F.fold(L.read_rows(self.root, "s1")[0], NOW).problems, [])

    def test_forged_unhashable_what_and_problem_in_the_ledger_rows_do_not_raise(self):
        L.append(self.root, "s1", "hook_gap", None, None, {"kind": "field_unreadable", "what": ["x"]})
        L.append(self.root, "s1", "hook_gap", None, None, {"problem": ["p"]})
        self.spool(json.dumps({"session": "s1", "kind": "field_unreadable", "what": "tool_use_id"}))
        errs = []
        result, _w = L.transact(self.root, "s1", lambda rows, fold: ("ok", []), errors=errs)
        self.assertEqual((result, errs), ("ok", []))


class TestY3Y6OutcomeTable(unittest.TestCase):
    """ to the branches and details that survived one-line mutants."""

    # ----
    def test_y3a_uncounted_rev_exhausted_still_denies_and_writes_its_row_while_c2_is_spent(self):
        led = Led().declare()
        for i in range(S.const("C7_amend_cap")):
            led.add("amended", "c1", text=f"v{i + 2}", reason="r", evidence=["cmd:pytest -q"])
        led.refusals(3)
        self.assertTrue(F.c2_state(led.rows)["spent"])
        r, specs = decide(skill([entry(claim="v-final", amendment={"reason": "again"})]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "rev_exhausted", ["rev_exhausted"]))

    def lineage_ledger(self):
        led = passed(Led().declare())
        f = led.fold()
        f.claims["c1"].lineage_len = S.const("C5_lineage_cap")
        return led, f

    def sup(self):
        return skill([entry(label="l2", claim="third link", supersedes="c1", reason_pass_wrong="it was wrong")])

    def test_y3b_ext_ref_whose_target_lineage_is_exactly_the_cap_is_lineage_cap(self):
        other = passed(Led().declare("c1", "o1", owner="o:main"))
        of = other.fold()
        inherit = dict(of.ext_inherit("c1"), lineage_len=S.const("C5_lineage_cap"))
        ext = {"o:c1": (of.dossier("c1"), inherit, None)}
        r, specs = decide(skill([entry(ext_ref="o:c1", reason_pass_wrong="the old claim was wrong")]), ext=ext)
        self.assertEqual((r["kind"], kinds(specs)), ("lineage_cap", ["lineage_cap"]))
        below = dict(inherit, lineage_len=S.const("C5_lineage_cap") - 1)
        r, specs = decide(skill([entry(ext_ref="o:c1", reason_pass_wrong="the old claim was wrong")]),
                          ext={"o:c1": (of.dossier("c1"), below, None)})
        self.assertEqual((r["kind"], kinds(specs)), ("superseded", ["declared"]))

    def test_y3c_lineage_cap_is_a_counted_refusal_bypassed_while_c2_is_spent(self):
        led, f = self.lineage_ledger()
        led.refusals(3)
        f = led.fold()
        f.claims["c1"].lineage_len = S.const("C5_lineage_cap")
        r, specs = G.gate_decision(self.sup(), led.rows, f, NOW, {}, env=PROVE)
        self.assertEqual((r["decision"], kinds(specs), specs[0][3]["kind"]), ("allow", ["bypass"], "lineage_cap"))

    def test_y3c_lineage_cap_in_an_unproved_combination_allows_with_one_gap(self):
        led, f = self.lineage_ledger()
        p = agent([entry(label="l2", claim="third link", supersedes="c1", reason_pass_wrong="it was wrong")], agent_id="a1")      # unproved via dict-only override
        r, specs = G.gate_decision(p, led.rows, f, NOW, {}, env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
        self.assertEqual((r["decision"], kinds(specs), specs[0][3]["kind"]), ("allow", ["hook_gap"], "combo_unproved"))

    # ----
    def test_y4a_dispatch_owner_refusal_carries_the_id_map(self):
        led = Led().declare("c1", "l1", owner="s1:a").declare("c3", "l3", owner="s1:other", text="t3")
        r, _ = decide(agent([{"claim_id": "c1"}, {"claim_id": "c3"}], agent_id="a"), led)
        self.assertEqual(r["kind"], "owner")
        self.assertIn("l1 -> c1 (REGISTERED)", r["text"].split("\n"))
        self.assertIn("l3 -> c3 (REGISTERED)", r["text"].split("\n"))

    def test_y4b_reviewer_blocks_are_printed_for_registered_claims_only(self):
        led = Led().declare().dispatch()                                    # c1 PENDING: its identical resubmission is not registered
        r, specs = decide(skill([entry(), entry(label="l2", claim="a second claim")]), led)
        self.assertEqual((r["kind"], kinds(specs)), ("registered", ["declared"]))
        lines = r["text"].split("\n")
        self.assertIn("l1 -> c1 (PENDING)", lines)
        self.assertEqual(sorted(r["block_files"]), ["c2"])                  # the blocks are hook-written files
        self.assertTrue(r["block_files"]["c2"].startswith("--- claim c2 revision 1 ---"))

    def launch(self, led, prompt, launcher="claim-audit-dispatcher"):
        return {"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": "d1", "agent_type": launcher,
                "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt}}

    def test_y4c_non_vote_launch_rows_carry_the_call(self):
        led = Led().declare().dispatch()
        prompt = R.reviewer_prompt([led.fold().dossier("c1")], 1)
        _r, specs = decide(self.launch(led, prompt, "research"), led)
        self.assertEqual([s[0] for s in specs], ["reviewer_launched", "unmatched"])
        self.assertEqual((specs[0][3]["call"], specs[1][3]["call"]), ("t2", "t2"))
        _r, specs = decide(self.launch(led, prompt + "x"), led, env={"_CLAIM_TEST_UNPROVE": "subagent:Agent"})
        self.assertEqual((specs[0][3]["call"], specs[0][3]["vote"]), ("t2", False))

    def test_y4d_unmatched_row_of_a_parsed_header_names_the_round(self):
        led = Led().declare().dispatch()
        prompt = R.reviewer_prompt([led.fold().dossier("c1")], 1)
        _r, specs = decide(self.launch(led, prompt, "research"), led)
        self.assertEqual(specs[-1][3]["round"], 1)
        _r, specs = decide(self.launch(led, "no header at all", "research"), led)
        self.assertNotIn("round", specs[-1][3])                             # no header: no round to name

    def test_y4e_the_launch_deny_detail_line_is_clipped(self):
        led = Led().declare().dispatch()
        big = "c" * 5000
        prompt = f"claim_ids: {big}\nround: 1\n--- claim {big} revision 1 ---"
        r, _ = decide(self.launch(led, prompt), led)
        self.assertEqual(r["kind"], "round")
        self.assertTrue(all(len(x) <= S.DETAIL_MAX_CHARS + 200 for x in r["text"].split("\n")), "an unbounded line in the deny")
        self.assertLess(len(r["text"]), 4 * S.DETAIL_MAX_CHARS)

    def test_y4f_an_entry_naming_a_claim_id_and_a_different_label_is_refused_label(self):
        led = Led().declare()
        r, specs = decide(skill([dict(entry(label="other", claim="the cache is bounded at 10",
                                            amendment={"reason": "added the bound"}), claim_id="c1")]), led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "label", ["reg_denied"]))
        self.assertIn("disagrees", r["text"])
        r, specs = decide(skill([dict(entry(label="l1", claim="the cache is bounded at 10",
                                            amendment={"reason": "added the bound"}), claim_id="c1")]), led)
        self.assertEqual(r["kind"], "amended")                              # the same label is no disagreement

    # ----
    def test_y6_a_header_that_repeats_an_id_is_no_header(self):
        led = Led().declare().dispatch()
        d = led.fold().dossier("c1")
        prompt = R.reviewer_prompt([d, d], 1)
        self.assertTrue(prompt.startswith("claim_ids: c1,c1\n"))
        self.assertIsNone(R.parse_reviewer_header(prompt))
        r, specs = decide({"session_id": "s1", "tool_use_id": "t2", "tool_name": "Agent", "agent_id": "d1",
                           "agent_type": "claim-audit-dispatcher",
                           "tool_input": {"subagent_type": "claim-reviewer", "prompt": prompt}}, led)
        self.assertEqual((r["decision"], r["kind"], kinds(specs)), ("deny", "header", ["launch_denied"]))


class TestY5HookExtRef(HookCase):
    """the hook shell reads the `ext_ref` targets before the decision, end to end through the real files."""

    def make_other_pass(self):
        led = Led().declare("c1", "o1", owner="s0:main")
        passed(led)
        for r in led.rows:
            L.append(self.root, "s0", r["kind"], r["claim_id"], r["owner"], r["data"], at=r["at"])
        self.assertEqual(L.read_rows(self.root, "s0")[1], [])

    def test_ext_ref_registration_through_the_real_hook_is_inherited_not_refused_unreadable(self):
        self.make_other_pass()
        p = reg_payload("s1")
        p["tool_input"]["args"] = json.dumps([entry(ext_ref="s0:c1", reason_pass_wrong="the old claim was wrong")])
        out = json.loads(self.run_hook(p))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertTrue(out["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-dispatch-gate: denied (superseded) \u2014 "))
        rows = L.read_rows(self.root, "s1")[0]
        self.assertEqual([r["kind"] for r in rows], ["declared"])
        self.assertEqual(rows[0]["data"]["ext_ref"], "s0:c1")
        self.assertIsNotNone(rows[0]["data"]["ext_inherit"]["lineage_len"])

    def test_ext_ref_to_a_missing_ledger_is_refused_unreadable_with_its_gap(self):
        p = reg_payload("s1")
        p["tool_input"]["args"] = json.dumps([entry(ext_ref="s0:c1", reason_pass_wrong="the old claim was wrong")])
        out = json.loads(self.run_hook(p))
        self.assertIn("claim-dispatch-gate: denied (ext_ref) \u2014 ", out["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual([r["kind"] for r in L.read_rows(self.root, "s1")[0]], ["hook_gap", "reg_denied"])


class TestY7NonObjectPayload(HookCase):
    """a stdin body that is valid JSON but not an object is a visible, recorded fail-open, never silent."""

    def test_non_object_bodies_are_hook_errors_with_a_record(self):
        for raw in ("[1]", "null", "5", '"x"', "true"):
            if os.path.exists(self.log):
                os.unlink(self.log)
            out = self.run_hook(raw=raw)
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertEqual(out, "", raw)
            recs = self.records()
            self.assertEqual((len(recs), recs[0]["hook"], recs[0]["mode"]), (1, "claim-dispatch-gate", "open"), raw)
            self.assertIn("not a JSON object", recs[0]["msg"])

    def test_an_unparseable_body_stays_a_hook_error_and_an_object_body_is_still_decided(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_hook(raw="{not json"), "")
        self.assertEqual(len(self.records()), 1)                            # one record per fault, not two
        self.assertEqual(self.run_hook({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": "ls"}}), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
