#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Boundary tests of slice S6 that kill the surviving mutants of the first mutation run (`evidence/mut/r1-alive.txt`): every limit at the value and one
either side (TARGET_CLIP, PATH_MAX, PARSE_MAX, the nesting depth of `bash -c`, the child-row cap of the funnel, SAMPLE_CAP), the tokenizer at the end
of its input, a segment of flags only, `load_key` defaults, the seal-problem naming of seq 0, an anchor with half a tag, the funnel's key file,
the W22 spool filter and the W5 reader over a forged row. Each test names the mutant class it pins.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_boundaries.py -v
"""
from __future__ import annotations

import json
import os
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
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_funnel as CF  # noqa: E402

TYP = "kernel-design-impl"
T0 = 1000.0


def padded(prefix, total, filler="d"):
    """A path under `prefix` of exactly `total` characters, in components short enough for any file system."""
    p = prefix
    while len(p) < total:
        room = total - len(p) - 1
        if room < 2:
            p += "/" + "x" * max(room, 1) if room >= 1 else ""
            break
        p += "/" + filler * min(room, 200)
    return p[:total]


class TestLimits(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.env = {"HOME": self.root}
        self.ledger = os.path.join(self.root, ".laiath", ".claim-ledger")

    def test_the_target_in_a_deny_is_clipped_to_exactly_target_clip(self):
        path = os.path.join(self.ledger, "x" * 300)
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": path}}
        v = I.static_verdict(p, self.root, self.env)
        self.assertEqual((v["kind"], len(v["target"])), ("hit", I.TARGET_CLIP))
        self.assertEqual(I.TARGET_CLIP, 200)

    def test_path_max_is_a_hit_at_the_limit_and_nothing_beyond_it(self):
        at = padded(self.ledger, I.PATH_MAX)
        over = padded(self.ledger, I.PATH_MAX + 1)
        self.assertEqual((len(at), len(over)), (4096, 4097))
        self.assertEqual(I.path_hit(at, self.root, self.root, self.env), "ledger_path")
        self.assertIsNone(I.path_hit(over, self.root, self.root, self.env))
        for n, kind in ((at, "hit"), (over, "gap")):
            v = I.static_verdict({"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": n}}, self.root, self.env)
            self.assertEqual(v["kind"], kind)

    def test_a_path_with_a_nul_names_nothing(self):
        self.assertIsNone(I.path_hit(self.ledger + "/a\0b", self.root, self.root, self.env))
        self.assertIsNone(I.path_hit("", self.root, self.root, self.env))

    def test_the_limits_are_the_documented_numbers(self):
        self.assertEqual((I.TARGET_CLIP, I.PATH_MAX, I.PARSE_MAX), (200, 4096, 262144))

    def test_parse_max_boundary_for_the_write_form_test(self):
        for base, marker in (("cat .claim-ledger ", None), ("cat .claim-ledger 2>&1 ", None), ("rm .claim-ledger ", ".claim-ledger"), ("cat x > .claim-ledger ", ".claim-ledger")):
            at = base + "a" * (I.PARSE_MAX - len(base))
            self.assertEqual(len(at), I.PARSE_MAX)
            for text in (at, at + "a"):                                 # at the limit and beyond it a literal operand naming the marker of an explicit write form is still found
                self.assertEqual(I.bash_verdict(text), {"marker": marker, "ro": marker is None}, base)

    def test_parse_max_boundary_for_the_launch_reader(self):
        head = "claude -p 'claim_ids: c1' --agent kernel-design-impl "
        at = head + " " * (I.PARSE_MAX - len(head))
        self.assertEqual(len(at), I.PARSE_MAX)
        typ, toks = I.launch_type(at)
        self.assertEqual(typ, TYP)
        self.assertIn("claim_ids: c1", toks)                                # quote-aware up to the limit
        typ, toks = I.launch_type(at + " ")
        self.assertEqual((typ, toks), (TYP, []))                            # flat scan beyond it: still a launch, no tokens, so no header can give standing

    def test_non_string_commands(self):
        self.assertEqual(I.bash_verdict(5), {"marker": None, "ro": True})                       # no text, no explicit write form: allowed
        self.assertEqual(I.bash_verdict(None), {"marker": None, "ro": True})
        self.assertIsNone(I.split_command(None))
        self.assertTrue(I._segment_ro([]))

    def test_guard_decision_survives_a_forged_root(self):
        import _claim_fold as F
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": self.root + "/a.py"}}
        for root in (5, ["x"], {"a": 1}, None, ""):
            result, specs = I.guard_decision(p, [], F.fold([], T0), T0, root=root, env={"HOME": self.root, "CLAIM_GATE_PROVE": "main:Write"})
            self.assertEqual((result["decision"], specs), ("allow", []), repr(root))

    def test_the_kill_switch_file_is_matched_exactly_not_as_a_directory(self):
        sw = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.assertEqual(I.path_hit(sw, self.root, self.root, self.env), "kill_switch_file")
        self.assertIsNone(I.path_hit(sw + "/x", self.root, self.root, self.env))

    def test_launch_nesting_is_read_to_the_limit_and_deeper_text_is_scanned_flat(self):
        one = 'bash -c "claude -p x --agent kernel-design-impl"'
        two = "bash -c \"bash -c 'claude -p x --agent kernel-design-impl'\""
        three = "bash -c \"bash -c 'bash -c \\\"claude -p x --agent kernel-design-impl\\\"'\""
        four = "bash -c \"bash -c 'bash -c \\\"eval claude -p x --agent kernel-design-impl\\\"'\""
        self.assertEqual(I.launch_type(one)[0], TYP)
        self.assertEqual(I.launch_type(two)[0], TYP)
        self.assertEqual(I.launch_type(three)[0], TYP)
        self.assertEqual(I.launch_type(four)[0], TYP)
        self.assertEqual(I.launch_type("eval claude -p x --agent kernel-design-impl")[0], TYP)

    def test_an_unknown_program_with_a_launch_inside_is_a_launch_and_claude_dash_c_is_not(self):
        self.assertEqual(I.launch_type('python3 -c "claude -p x --agent kernel-design-impl"')[0], TYP)       # fail closed (DR-S6-16)
        self.assertIsNone(I.launch_type('claude -c "claude --agent kernel-design-impl"')[0])

    def test_a_shell_without_dash_c_and_a_bare_shell_do_not_raise(self):
        self.assertEqual(I.launch_type("bash run.sh claude --agent kernel-design-impl"), (TYP, ["run.sh", "claude", "--agent", TYP]))      # `--agent <guarded type>` in the argv of a program that is not inert is a launch (DR-S6-24)
        self.assertEqual(I.launch_type("bash; claude -p x --agent kernel-design-impl")[0], TYP)
        self.assertEqual(I.launch_type("sh -c; claude --agent kernel-design-impl")[0], TYP)

    def test_a_segment_of_python_flags_only_does_not_raise(self):
        for c in ("python3 -I ; echo .claim-ledger", "python3 -I -S .claim-ledger", "python3 .claim-ledger"):
            self.assertEqual(I.bash_verdict(c), {"marker": None, "ro": True}, c)                  # no explicit write form: allowed
        self.assertEqual(I.bash_verdict("python3 -I -S\nrm .claim-ledger"), {"marker": ".claim-ledger", "ro": False})

    def test_a_funnel_run_without_python_is_not_read_only(self):
        os.makedirs(os.path.join(self.root, ".laiath", "scripts"))
        with open(os.path.join(self.root, ".laiath", "scripts", "claim_funnel.py"), "w") as f:
            f.write("")

        def ro(c):
            return I.bash_verdict(c, self.root, self.root)["ro"]
        self.assertTrue(ro("./.laiath/scripts/claim_funnel.py report .claim-ledger"))          # no explicit write form: allowed whatever the program
        self.assertTrue(ro("python3 -I .laiath/scripts/claim_funnel.py report .claim-ledger"))
        for c in ("rm claim_funnel.py report .claim-ledger", "tee .laiath/scripts/claim_funnel.py integrity .claim-ledger"):
            self.assertFalse(ro(c), c)                                        # an explicit write form naming the marker is denied whatever words come before the script

    def test_the_tokenizer_at_the_end_of_its_input(self):
        self.assertIsNone(I.split_command('"abc\\'))
        self.assertIsNone(I.split_command('"a\\"'))
        self.assertEqual(I.split_command('"a\\""'), [['a"']])
        self.assertEqual(I.split_command(r"echo a\;"), [["echo", "a;"]])
        self.assertEqual(I.split_command("echo a\\"), [["echo", "a"]])
        self.assertEqual(I.split_command("echo a\\\nb"), [["echo", "ab"]])
        self.assertEqual(I.split_command("echo ''"), [["echo", ""]])

    def test_a_comment_ends_at_the_newline_whatever_its_length(self):
        for body in ("a", "ab", "abc", "", " x"):
            self.assertEqual(I.split_command("#%s\nrm -rf x" % body), [["rm", "-rf", "x"]], body)
        self.assertEqual(I.split_command("echo a#b"), [["echo", "a#b"]])
        self.assertEqual(I.split_command("echo a # c"), [["echo", "a"]])


class TestLedgerPieces(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        old = os.environ.get("HOME")
        os.environ["HOME"] = self.root                                              # HOME points into the temporary folder: nothing reaches the real one
        self.addCleanup(lambda: os.environ.__setitem__("HOME", old) if old is not None else os.environ.pop("HOME", None))

    def test_small_int_bounds(self):
        m = L._SMALL_INT
        self.assertEqual([L._small_int(v) for v in (0, 1, m - 1, m, -m, -m + 1, True, 1.0, "1", None)], [True, True, True, False, False, True, False, False, False, False])

    def test_load_key_defaults_to_no_creation_and_creates_into_an_existing_directory(self):
        path = os.path.join(self.root, "d", "seal.key")
        self.assertIsNone(L.load_key(path))
        self.assertFalse(os.path.exists(os.path.dirname(path)))
        os.makedirs(os.path.dirname(path), mode=0o700)
        key = L.load_key(path, create=True)
        self.assertEqual(len(key), 32)
        self.assertEqual(L.load_key(path), key)

    def test_a_key_linked_by_a_racing_creator_between_the_read_and_the_check_is_returned(self):
        path = os.path.join(self.root, "d", "seal.key")
        os.makedirs(os.path.dirname(path))
        real, calls = L._read_key, []

        def racing(p):
            calls.append(p)
            if len(calls) == 1:
                with open(p, "wb") as f:
                    f.write(b"r" * 32)                                              # the other creator links its key right after our first read
                return None
            return real(p)
        L._read_key = racing
        self.addCleanup(lambda: setattr(L, "_read_key", real))
        self.assertEqual(L.load_key(path, create=True), b"r" * 32)
        self.assertEqual(len(calls), 2)

    def test_load_key_on_a_forged_path_never_raises_even_when_asked_to_create(self):
        for bad in (5, ["a"], b"x", {"a": 1}, 2 ** 70, 1.5):
            self.assertIsNone(L.load_key(bad, create=True), repr(bad))

    def test_the_anchor_keeps_the_sealed_from_of_the_old_anchor_unless_the_ledger_is_fresh(self):
        os.makedirs(L.ledger_dir(self.root))
        key = b"k" * 32
        L._write_anchor(self.root, "s1", {"seq": 1, "h": "aa" * 32, "s": "00"}, key=key, first=1, fresh=True)
        L._write_anchor(self.root, "s1", {"seq": 5, "h": "bb" * 32, "s": "00"}, key=key, first=5)
        self.assertEqual(L.read_anchor(self.root, "s1")["sf"], 1)
        L._write_anchor(self.root, "s1", {"seq": 6, "h": "cc" * 32, "s": "00"}, key=key, first=6, fresh=True)
        self.assertEqual(L.read_anchor(self.root, "s1")["sf"], 6)

    def test_the_anchor_of_an_unsealed_row_holds_no_tag_even_with_a_key(self):
        os.makedirs(L.ledger_dir(self.root))
        row = {"seq": 3, "h": "ab" * 32}
        L._write_anchor(self.root, "s1", row, key=b"k" * 32, first=3, fresh=True)
        self.assertEqual(L.read_anchor(self.root, "s1"), {"seq": 3, "h": "ab" * 32})
        L._write_anchor(self.root, "s1", dict(row, s="00"), key=b"k" * 32, first=3, fresh=True)
        a = L.read_anchor(self.root, "s1")
        self.assertEqual((a["sf"], sorted(a)), (3, ["ah", "h", "seq", "sf"]))

    def test_an_anchor_with_half_a_tag_is_a_seal_problem(self):
        key = b"k" * 32
        for a in ({"seq": 1, "h": "x", "ah": "x"}, {"seq": 1, "h": "x", "sf": 1}):
            self.assertEqual(L.verify_seals([], key, a), ["seal_anchor_mismatch"], a)

    def test_a_forged_seq_is_named_by_its_value_only_when_it_is_a_small_non_negative_integer(self):
        key = b"k" * 32
        rows = [{"seq": q, "s": "00"} for q in (0, 1, -1, 2 ** 70, True, "1", None)]
        got = L.verify_seals(rows, key, None)
        self.assertEqual([x for x in got if x.startswith("seal_mismatch")], ["seal_mismatch:seq0", "seal_mismatch:seq1", "seal_mismatch:seq?", "seal_mismatch:seq?",
                                                                            "seal_mismatch:seq?", "seal_mismatch:seq?", "seal_mismatch:seq?"])


class TestFunnelPieces(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.root = os.path.join(base, "proj")
        self.home = os.path.join(base, "home")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.home)
        old = os.environ.get("HOME")
        os.environ["HOME"] = self.home
        self.addCleanup(lambda: os.environ.__setitem__("HOME", old) if old is not None else os.environ.pop("HOME", None))

    def add(self, kind, cid, at, data, session="s1", owner="s1:main"):
        L.append(self.root, session, kind, cid, owner, data, at=at)

    def rows(self, session="s1"):
        return L.read_rows(self.root, session)[0]

    def with_open_claim_and_launches(self, n, session="s1"):
        self.add("declared", "c1", T0, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c1", "downstream": "none"}, session)
        for i in range(n):
            self.add("child_launched", None, T0 + 1 + i, {"tool": "Bash", "child_type": "implement"}, session)

    def test_w1_cap_boundary(self):
        old = CF.CHILD_ROWS_CAP
        CF.CHILD_ROWS_CAP = 2
        self.addCleanup(lambda: setattr(CF, "CHILD_ROWS_CAP", old))
        for n, capped, found in ((0, False, 0), (1, False, 1), (2, False, 2), (3, True, 2)):
            for f in os.listdir(L.ledger_dir(self.root)) if os.path.isdir(L.ledger_dir(self.root)) else ():
                os.remove(os.path.join(L.ledger_dir(self.root), f))
            self.with_open_claim_and_launches(n)
            got, cap = CF._w1(self.rows())
            self.assertEqual((len(got), cap), (found, capped), n)

    def test_w1_counts_only_child_launched_rows_of_a_downstream_type(self):
        self.with_open_claim_and_launches(1)
        rows = self.rows()
        other = [dict(r, kind="reviewer_launched") if r["kind"] == "child_launched" else r for r in rows]
        self.assertEqual(CF._w1(other), ([], False))
        nodata = [dict(r, data="x") if r["kind"] == "child_launched" else r for r in rows]
        self.assertEqual(CF._w1(nodata), ([], False))
        self.assertEqual(len(CF._w1(rows)[0]), 1)
        known = [dict(r, kind="declared") if r["kind"] == "child_launched" else r for r in rows]
        self.assertEqual(CF._w1(known), ([], False))

    def test_cand12_formulas_are_in_the_report_and_the_launch_count_dedupes_blob_echoes(self):
        """CAND-12 (rows M175c, M177c): the report states each count's formula, and one transcript's Agent launches are counted once per
        tool_use id from assistant entries (PI-4: 96 raw rows against 55 unique ids)."""
        self.with_open_claim_and_launches(2)                                    # W1 = 2: implement launches against a claim whose downstream is none
        tp = os.path.join(self.home, "main.jsonl")
        call = lambda i, t: {"type": "tool_use", "id": i, "name": "Agent", "input": {"subagent_type": t}}
        lines = [{"type": "assistant", "message": {"content": [call("t1", "plan"), call("t2", "check")]}},
                 {"type": "assistant", "message": {"content": [call("t1", "plan"), {"type": "tool_use", "id": "t3", "name": "Bash", "input": {}}]}},
                 {"type": "user", "message": {"content": [call("t9", "plan")]}},
                 {"type": "system", "subtype": "api-request", "message": {"content": [call("t1", "plan"), call("t2", "check")]}}]
        with open(tp, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(x) + "\n" for x in lines))
        out = CF.integrity(self.root, transcript=tp, key_file=os.path.join(self.home, "none"))
        self.assertEqual(out["w1"]["count"], 2)
        self.assertEqual(out["launches"], {"transcript_unique": 2, "by_type": {"plan": 1, "check": 1}})
        self.assertEqual(sorted(out["formulas"]), ["launches", "w1", "w2"])
        self.assertIn("F.CLOSED", out["formulas"]["w1"])
        self.assertNotIn("launches", CF.integrity(self.root, key_file=os.path.join(self.home, "none")))

    def test_w1_capped_is_sticky_across_sessions_and_false_when_clean(self):
        old = CF.CHILD_ROWS_CAP
        CF.CHILD_ROWS_CAP = 1
        self.addCleanup(lambda: setattr(CF, "CHILD_ROWS_CAP", old))
        self.with_open_claim_and_launches(2, "s1")
        self.with_open_claim_and_launches(0, "s2")
        out = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
        self.assertTrue(out["w1"]["capped"])
        CF.CHILD_ROWS_CAP = 200
        self.assertFalse(CF.integrity(self.root, key_file=os.path.join(self.home, "none"))["w1"]["capped"])

    def test_w1_sample_cap_across_sessions(self):
        old = CF.SAMPLE_CAP
        CF.SAMPLE_CAP = 1
        self.addCleanup(lambda: setattr(CF, "SAMPLE_CAP", old))
        self.with_open_claim_and_launches(1, "s1")
        self.with_open_claim_and_launches(1, "s2")
        out = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))
        self.assertEqual((out["w1"]["count"], len(out["w1"]["mismatches"])), (2, 1))

    def test_w5_reads_a_forged_row_without_raising(self):
        tp = os.path.join(self.home, "t.jsonl")
        with open(tp, "w") as f:
            f.write(json.dumps({"message": {"content": [{"type": "tool_use", "name": "Agent", "id": "u1", "input": {"subagent_type": "claim-reviewer"}}]}}) + "\n")
        rows = {"s1": [{"kind": "reviewer_launched", "data": "x"}, {"kind": "reviewer_launched", "data": None}, {"kind": "unmatched", "data": {"call": 5}},
                       {"kind": "unmatched", "data": {"call": "u1"}}]}
        w5 = CF._w5(rows, tp)
        self.assertEqual((w5["launches"], w5["matched"], w5["lost"]), (1, 1, 0))

    def test_w22_counts_only_lock_timeouts_of_this_session_in_the_spool(self):
        self.with_open_claim_and_launches(0, "s1")
        self.with_open_claim_and_launches(0, "s2")
        lines = [{"kind": "lock_timeout", "session": "s1"}, {"kind": "lock_timeout", "session": "s1"}, {"kind": "field_unreadable", "session": "s1"},
                 {"kind": "lock_timeout", "session": "s2"}, {"kind": "lock_timeout", "session": "zz"}, {"kind": "other"}, "x", 5]
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
        w = CF.integrity(self.root, key_file=os.path.join(self.home, "none"))["w22"]
        self.assertEqual((w["spooled"], w["starved"]), ({"s1": 2, "s2": 1}, []))

    def test_the_funnel_uses_the_key_file_it_is_given_not_the_default_key(self):
        key = L.load_key(os.path.join(self.root, ".laiath", ".claim-audit", "seal.key"), create=True)
        self.assertEqual(len(key), 32)
        old_seal = S.schema()["integrity"]["seal"]
        self.addCleanup(lambda: S.schema()["integrity"].__setitem__("seal", old_seal))      # the schema is process-wide: restore the real flag, not a literal
        S.schema()["integrity"]["seal"] = True
        try:
            self.with_open_claim_and_launches(0)
        finally:
            S.schema()["integrity"]["seal"] = False
        self.assertEqual(CF.integrity(self.root)["seals"], {})
        out = CF.integrity(self.root, key_file=os.path.join(self.home, "elsewhere.key"))
        self.assertEqual(out["seals"], {"s1": ["seal_key_unavailable"]})
        self.assertFalse(out["seal"]["key_available"])


# ---- fix pass 1 (review round 1): known-answer oracles, linear scans, every limit a decision ---------------------------------------
class TestOraclesAndScans(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.env = {"HOME": self.root}
        self.ledger = os.path.join(self.root, ".laiath", ".claim-ledger")
        os.makedirs(os.path.join(self.root, ".laiath", "scripts"))
        with open(os.path.join(self.root, ".laiath", "scripts", "claim_funnel.py"), "w") as f:
            f.write("")

    def timed(self, fn, *a, bound=1.0):
        t = time.monotonic()
        r = fn(*a)
        self.assertLess(time.monotonic() - t, bound, fn.__name__)
        return r

    # C-1: membership oracles, written by hand
    def test_the_write_programs_are_exactly_these(self):
        for p in ("echo", "printf", "cat", "grep", "egrep", "fgrep", "ls", "head", "tail", "wc", "stat", "which", "type", "test", "diff", "cmp", "true", "false",
                  "cd", "pushd", "popd", "find", "tr", "fold", "sed", "awk", "xargs", "env", "python3", "sh", "bash", "chmod", "less", "more", "man", "git", "file",
                  "du", "df", "tar", "zip", "vi", "nano", "ed", "ex", "perl", "ruby", "node", "curl", "wget", "nc", "script", "time", "sudo", "nohup", "dd", "cp", "ln",
                  "install", "rsync"):                                   # a program name followed by the marker only: no explicit write form with an operand that is a destination
            self.assertEqual(I.bash_verdict("%s .claim-ledger" % p), {"marker": None, "ro": True}, p)
        for p in ("rm", "tee", "mv", "truncate", "touch", "mkdir"):         # WRITE_ALL: every operand is written
            self.assertEqual(I.bash_verdict("%s .claim-ledger" % p), {"marker": ".claim-ledger", "ro": False}, p)
        for c in ("cp x .claim-ledger", "install x .claim-ledger", "rsync x .claim-ledger", "ln -s x .claim-ledger", "dd if=x of=.claim-ledger",
                  "sed -i s/a/b/ .claim-ledger", "find .claim-ledger -delete", "cat x > .claim-ledger", "cat x >> .claim-ledger"):      # WRITE_DEST and the other write forms
            self.assertEqual(I.bash_verdict(c), {"marker": ".claim-ledger", "ro": False}, c)
        for c in ("cp .claim-ledger x", "rsync .claim-ledger x", "dd if=.claim-ledger of=x", "sed s/a/b/ .claim-ledger", "find .claim-ledger -name x", "cat .claim-ledger > x"):
            self.assertEqual(I.bash_verdict(c), {"marker": None, "ro": True}, c)             # the marker is read, not written

    def test_the_funnel_read_subcommands_and_python_flags_are_exactly_these(self):
        self.assertEqual(sorted(I.FUNNEL_READ), ["integrity", "replay", "report", "supplement-check"])
        self.assertEqual(sorted(I.PY_FLAGS_OK), ["-B", "-E", "-I", "-S", "-s", "-u"])
        base = "python3 %s .laiath/scripts/claim_funnel.py %s .claim-ledger"
        for flag in I.PY_FLAGS_OK + ("-c", "-m", "-W", "-x", "-X", "-i"):                   # python flags are no write form: allowed
            self.assertTrue(I.bash_verdict(base % (flag, "report"), self.root, self.root)["ro"], flag)
        for sub in I.FUNNEL_READ + ("--root", "nothing", "REPORT"):                          # the funnel read subcommands are no write form: allowed
            self.assertTrue(I.bash_verdict(base % ("-I", sub), self.root, self.root)["ro"], sub)
        for sub in ("flag", "flag_off"):                                                      # the kill-switch writer run is the one funnel write form
            self.assertEqual(I.bash_verdict(base % ("-I", sub), self.root, self.root), {"marker": "claim_funnel flag", "ro": False}, sub)
        self.assertEqual(I.bash_verdict(base % ("-I", "report;rm"), self.root, self.root), {"marker": ".claim-ledger", "ro": False})     # the rm segment is an explicit write form

    def test_the_funnel_flag_is_the_script_name_directly_followed_by_the_subcommand(self):
        for sep, want in ((" ", True), ("  ", True), ("\t", True), (" " * 1000, True), (".py ", True), ("", False), (" x ", False), ("\n", False), (" -k ", False),
                          (" --root r ", False)):
            self.assertEqual(I._funnel_flag("claim_funnel" + sep + "flag"), want, repr(sep))
            self.assertEqual(I._funnel_flag("claim_funnel" + sep + "flag_off"), want, repr(sep))
        for word in ("flagged", "unflag", "flags", "xflag", "flag2", "flag.txt", "flag-x"):
            self.assertFalse(I._funnel_flag("claim_funnel " + word), word)
        self.assertFalse(I._funnel_flag("flag claim_funnel"))                           # the flag word must follow the script name
        self.assertTrue(I._funnel_flag("claim_funnel x claim_funnel" + " " * 300 + "flag"))
        self.assertTrue(I._funnel_flag("import claim_funnel; claim_funnel.flag('.', 'S1', 60)"))       # the python API of the writer
        self.assertTrue(I._funnel_flag("import claim_funnel as c; c.flag_off('.')"))
        self.assertFalse(I._funnel_flag("claim_funnel -k flag"))
        self.assertFalse(I._funnel_flag("flag('x')"))

    # B-2, B-3, B-4 and the flat scans: linear in the size of the input
    def test_the_launch_reader_is_linear_in_the_number_of_claude_words(self):
        r = self.timed(I.launch_type, "bash " + "claude " * 20000 + "--agent " + TYP)
        self.assertEqual(r[0], TYP)
        r = self.timed(I.launches, "claude " + ("--agent " + TYP + " ") * 9000)           # 243000 characters, under PARSE_MAX: read as tokens, not scanned flat
        self.assertEqual([t for t, _ in r], [TYP])                                      # one launch per type for the repeated flag
        r = self.timed(I.launches, "; ".join(["claude --agent " + TYP] * 5000))                 # under PARSE_MAX: every segment is read and is a launch
        self.assertEqual(len(r), 5000)

    def test_the_funnel_flag_scan_is_linear(self):
        text = "claim_funnel x " * 250000 + " " * 500 + "flag"                  # the flag word is further than the window from every script name
        self.assertFalse(self.timed(I._funnel_flag, text))
        self.assertEqual(self.timed(I.bash_verdict, text)["marker"], None)

    def test_a_long_cwd_is_one_cheap_decision(self):
        cwd = "/" + "a/" * 200000
        self.assertEqual(self.timed(I.path_state, "f.py", cwd, self.root, self.env), ("unreadable", None))
        self.assertEqual(self.timed(I.path_state, "../" * 100000 + "f.py", self.root, self.root, self.env)[0], "none")

    def test_a_path_padded_to_megabytes_is_cut_in_linear_time(self):
        self.assertEqual(self.timed(I.path_state, self.ledger + "/." * 2000000 + "/s1.jsonl", self.root, self.root, self.env), ("hit", "ledger_path"))
        self.assertEqual(self.timed(I.path_state, self.ledger + "/x/.." * 500000 + "/s1.jsonl", self.root, self.root, self.env), ("hit", "ledger_path"))

    def test_a_command_of_megabytes_is_scanned_flat_in_linear_time(self):
        cmd = "claude -p x --agent " + TYP + " " * (8 * 1024 * 1024)
        self.assertEqual(self.timed(I.launches, cmd), [(TYP, [])])
        self.assertEqual(self.timed(I.bash_verdict, cmd), {"marker": None, "ro": True})
        cmd = "rm .claim-ledger" + " x" * (4 * 1024 * 1024)
        self.assertEqual(self.timed(I.bash_verdict, cmd), {"marker": ".claim-ledger", "ro": False})

    def test_a_nested_quote_text_is_read_to_the_nesting_limit_then_scanned_flat(self):
        s = "claude --agent " + TYP
        for _ in range(I.NESTING_MAX + 2):
            s = "bash -c '" + s.replace("'", "'\\''") + "'"
        self.assertEqual(self.timed(I.launch_type, s)[0], TYP)
        self.assertEqual(I.NESTING_MAX, 3)


class TestSurvivorKills(unittest.TestCase):
    """Kills of the survivors of the fix-pass mutation rerun (`evidence/fix-passes/mut/m1-alive.txt`): every test names the mutant class it pins."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.realpath(self._td.name)
        self.env = {"HOME": self.root}
        self.ledger = os.path.join(self.root, ".laiath", ".claim-ledger")

    def test_the_funnel_script_check_is_false_without_a_root_or_a_string_token_and_reads_a_relative_cwd_as_the_root(self):
        rel = ".laiath/scripts/claim_funnel.py"
        os.makedirs(os.path.join(self.root, ".laiath", "scripts"))
        with open(os.path.join(self.root, rel), "w") as f:
            f.write("")
        self.assertTrue(I._is_funnel_script(rel, self.root, None))
        self.assertTrue(I._is_funnel_script(rel, self.root, "sub"))                  # a relative cwd is no base: the root is
        self.assertTrue(I._is_funnel_script(rel, self.root, 5))
        self.assertFalse(I._is_funnel_script(rel, "", None))                          # no root: false, though the token resolves against the process cwd
        self.assertFalse(I._is_funnel_script(rel, None, None))
        for token in (5, None, ["x"]):
            self.assertFalse(I._is_funnel_script(token, self.root, None), token)

    def test_a_leading_tilde_is_read_as_home_only_when_it_stands_alone_or_before_a_slash(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"HOME": "/osh"}):
            self.assertEqual(I._forms("~/x", {"HOME": "/eh"}), ["~/x", "/eh/x", "/osh/x"])
            self.assertEqual(I._forms("~/x", {"HOME": "/osh"}), ["~/x", "/osh/x"])      # no reading twice
            self.assertEqual(I._forms("~", {"HOME": "/eh"}), ["~", "/eh", "/osh"])
            self.assertEqual(I._forms("~nosuchuser-zz", {"HOME": "/eh"}), ["~nosuchuser-zz"])
            self.assertEqual(I._forms("~/x", {"HOME": 5}), ["~/x", "/osh/x"])             # a forged non-string HOME is ignored
            self.assertEqual(I._forms("~/x", {}), ["~/x", "/osh/x"])
            self.assertEqual(I._forms("x", {"HOME": "/eh"}), ["x"])

    def test_a_tilde_name_is_no_home_form_for_the_key_directory(self):
        env = {"HOME": self.root + "/"}                                              # a HOME equal to the project root: `~/.laiath/...` names the key folder, `~.laiath/...` names a user
        key = os.path.join(self.root, ".laiath", ".claim-audit", "seal.key")
        self.assertEqual(I.path_state(key, self.root, self.root, env), ("hit", "seal_key"))
        self.assertEqual(I.path_state("~.laiath/.claim-audit/seal.key", self.root, self.root, env), ("none", None))
        self.assertEqual(I.path_state("~/.laiath/.claim-audit/seal.key", self.root, self.root, env), ("hit", "seal_key"))
        self.assertEqual(I.path_state("~/x", self.root, self.root, {"HOME": 5})[0] in ("none", "hit"), True)

    def test_the_lexical_cut_decides_by_the_normal_form_not_by_the_padded_one(self):
        far = "/a" * 2100 + "/./b"                                                    # a normal form still over the limit: unreadable, never resolved
        self.assertGreater(len(os.path.normpath(far)), I.PATH_MAX)
        self.assertEqual(I.path_state(far, self.root, self.root, self.env), ("unreadable", None))
        n = padded("", I.PATH_MAX)                                                    # a normal form of exactly PATH_MAX characters, written with a `/.` prefix
        self.assertEqual(len(n), I.PATH_MAX)
        self.assertEqual(I.path_state("/." + n, self.root, self.root, self.env), ("none", None))

    def test_a_substitution_of_either_form_inside_quotes_is_read_as_a_command(self):
        self.assertEqual(I.launch_type('echo "$(claude -p x --agent kernel-implement)"')[0], "kernel-implement")
        self.assertEqual(I.launch_type('echo "`claude -p x --agent kernel-implement`"')[0], "kernel-implement")
        self.assertEqual(I.launch_type('echo "see $(date) then `claude -p x --agent kernel-implement`"')[0], "kernel-implement")

    def test_the_nesting_limit_keeps_the_tokens_to_exactly_nesting_max_levels_and_scans_flat_beyond(self):
        import shlex
        inner = "claude -p claim_ids:c1 --agent kernel-implement"
        self.assertEqual(I.NESTING_MAX, 3)
        for kind in ("bash", "inert"):
            s = inner
            for level in range(0, I.NESTING_MAX + 3):
                typ, tokens = I.launch_type(s)
                self.assertEqual(typ, "kernel-implement", (kind, level))
                self.assertEqual(bool(tokens), level <= I.NESTING_MAX, (kind, level))          # levels 0 to 3 keep the tokens (and so a header), level 4 is flat
                s = ("bash -c " + shlex.quote(s)) if kind == "bash" else ("echo " + shlex.quote("$(" + s + ")"))

    def test_the_launch_reader_ignores_a_non_dict_row_and_names_the_launch_type(self):
        v = I.static_verdict({"session_id": "s1", "cwd": self.root, "tool_name": "Bash", "tool_input": {"command": "claude -p x --agent kernel-implement"}}, self.root, self.env)
        self.assertEqual((v["kind"], v["typ"]), ("dispatch", "kernel-implement"))
        import _claim_fold as F
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": os.path.join(self.ledger, "s1.jsonl")}}
        res, specs = I.guard_decision(p, [5, None, [1], "x", {"kind": "other"}], F.fold([], 100.0), 100.0, self.root, None, dict(self.env, CLAIM_GATE_PROVE="main:Write"), None)
        self.assertEqual((res["decision"], len(specs)), ("deny", 1))

    def test_the_guard_denied_cap_is_exactly_one_hundred_rows(self):
        import _claim_fold as F
        self.assertEqual(I.GUARD_DENIED_CAP, 100)
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": os.path.join(self.ledger, "new.jsonl")}}
        for n, want in ((99, ["guard_denied"]), (100, ["hook_gap"])):               # at the cap the deny stands and one gap row records the overflow (R2-A-7)
            rows = [{"kind": "guard_denied", "data": {"tool": "Write", "target": "t%d" % i, "rule": "ledger_path"}} for i in range(n)]
            res, specs = I.guard_decision(p, rows, F.fold([], 100.0), 100.0, self.root, None, dict(self.env, CLAIM_GATE_PROVE="main:Write"), None)
            self.assertEqual((res["decision"], [s[0] for s in specs]), ("deny", want), n)

    def test_the_guard_denied_dedupe_is_per_owner_def_r3a_9(self):
        """An identical deny by another owner is its own row; the same owner's identical deny adds none."""
        import _claim_fold as F
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"file_path": os.path.join(self.ledger, "new.jsonl")}}
        env = dict(self.env, CLAIM_GATE_PROVE="main:Write")
        res, specs = I.guard_decision(p, [], F.fold([], 100.0), 100.0, self.root, None, env, None)
        self.assertEqual([s[0] for s in specs], ["guard_denied"])
        owner, data = specs[0][2], specs[0][3]
        same = [{"kind": "guard_denied", "owner": owner, "data": data}]
        res, specs = I.guard_decision(p, same, F.fold([], 100.0), 100.0, self.root, None, env, None)
        self.assertEqual((res["decision"], specs), ("deny", []))
        other = [{"kind": "guard_denied", "owner": "s1:other-agent", "data": data}]
        res, specs = I.guard_decision(p, other, F.fold([], 100.0), 100.0, self.root, None, env, None)
        self.assertEqual((res["decision"], [s[0] for s in specs]), ("deny", ["guard_denied"]))

    def test_load_key_is_none_for_a_path_that_is_no_string(self):
        for path in (["x"], {"a": 1}, 1.5):
            self.assertIsNone(L.load_key(path), path)


if __name__ == "__main__":
    unittest.main()
