#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Slice S6, fix pass 3 (code review round 3, decision DR-S6-E3 option B): normalised path spellings, a work budget for the marker scan, a gap row for a payload over the
stdin cap, and the false denies of read-only commands. One test per row that fails with its fix reverted:
  R3-A-1 / R3-B-1  repeated slashes, `./` segments and a `cd` into the parent of a protected name of several components are the marker
  R3-A-3 / R3-B-3  the brace scan is linear and the marker scan has a work budget; over budget is a recorded deny, never an allow
  R3-B-4           a payload over the stdin cap is allowed with one recorded `hook_gap(field_unreadable)`
  R3-B-5           the funnel flag marker is the script name directly followed by the subcommand
  R3-A-2           read-only programs follow INERT and GIT_TEXT; a `>` inside quotes is text
  R3-A-4, R3-B-2   documented limits of pass 3, closed in code by B3 (DR-B-21, DR-B-22): the settings files of `.claude/` are protected by path, and the write rules compare
                   without regard to case

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_round3.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_round3.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_stdin as SI  # noqa: E402
from test_claim_integrity_decision import Base, with_standing, OTHER_TYP  # noqa: E402
from test_claim_integrity_hook import HookCase  # noqa: E402

KEYDIR = ".laiath/.claim-audit"
KI = OTHER_TYP
WALL_BOUND_S = 30.0       # the wall-clock bound of the over-budget scans: it proves "bounded work, not a hang", not a speed, so it holds on a loaded runner (DR-F6)


class Marker(Base):
    def marker(self, cmd):
        return I.bash_verdict(cmd, self.root, self.root)

    def kind(self, cmd):
        return I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"]


class TestPathSpelling(Marker):
    """R3-A-1 and R3-B-1: the protected name of two components is found by every spelling a shell resolves to it."""

    SPELLINGS = ("rm -rf .laiath//.claim-audit", "rm -rf .laiath/./.claim-audit", "rm -rf .laiath///.//.claim-audit/seal.key", "rm -rf .laiath/././.claim-audit",
                 "rm -rf .laiath//./.claim-audit//seal.key", "rm -rf '.laiath//.claim-audit'", "find .laiath//.claim-audit -delete")
    CHANGES = ("cd .laiath && rm -rf .claim-audit", "cd .laiath/ && rm -rf ./.claim-audit", "cd .laiath;rm -r .claim-audit/x", "pushd .laiath; rm -r .claim-audit",
               "git -C .laiath clean -fdx .claim-audit", "tar --directory .laiath -cf x.tar .claim-audit", "make --directory=.laiath clean .claim-audit",
               "cd . && cd .laiath && rm -rf .claim-audit", "cd '.laiath' && rm -rf '.claim-audit'", "cd .Laiath && rm -rf .Claim-Audit", "cd .laiath && mv .claim-audit x",
               "cd .laiath && rm -rf .claim-audi?", "cd .laiath && rm -rf .claim-{audit,x}", "cd .laiath && rm -rf ./.claim-a?dit", "cd -- .laiath && rm -rf .claim-audit",
               "cd .laiath\nrm -rf .claim-audit", "cd .laiath && ls && rm -rf .claim-audit")

    def test_r3_a_1_repeated_slashes_and_dot_segments_do_not_hide_the_key_directory(self):
        for cmd in self.SPELLINGS:
            v = self.marker(cmd)
            self.assertEqual((v["marker"], v["ro"]), (KEYDIR, False), cmd)
            self.assertEqual(self.kind(cmd), "marker", cmd)
            res, specs = self.guard(self.payload("Bash", command=cmd), apply=False)
            self.assertDenied(res, specs, "Bash", "bash_marker", KEYDIR)

    def test_r3_a_1_a_directory_change_into_the_parent_then_the_last_component_is_the_marker(self):
        for cmd in self.CHANGES:
            v = self.marker(cmd)
            if not cmd.startswith(("git ", "tar ", "make ")):     # an explicit write form (R1-R1-1): the operand names the key directory after the cd
                self.assertEqual((v["marker"], v["ro"]), (KEYDIR, False), cmd)
                self.assertEqual(self.kind(cmd), "marker", cmd)
            else:                                                 # git clean, tar and make are no explicit write form: allowed
                self.assertEqual((v["marker"], v["ro"]), (None, True), cmd)
                self.assertEqual(self.kind(cmd), "none", cmd)

    def test_r3_a_1_the_same_forms_that_only_read_stay_allowed(self):
        for cmd in ("cd .laiath && cat .claim-audit/notes.txt", "cd .laiath && ls .claim-audit", "ls .laiath//.claim-audit", "cat .laiath/./.claim-audit/seal.key",
                    "cd .laiath; grep -c x .claim-audit/a"):
            v = self.marker(cmd)
            self.assertEqual((v["marker"], v["ro"]), (None, True), cmd)             # a reader names the key directory and is no write form: no marker (R1-R1-1)
            self.assertEqual(self.kind(cmd), "none", cmd)

    def test_r3_a_1_a_directory_change_elsewhere_or_another_name_is_no_marker(self):
        for cmd in ("cd .laiath && ls src", "cd .laiath; cat .claim-audit-notes.md", "cd .laiath && rm -rf projects", "cd /tmp && rm -rf .claim-audit",
                    "rm -rf .claim-audit", "echo .laiath; echo .claim-audit", "grep -c .claim-audit f", "grep -C 3 .claim-audit f", "cd .laiath && python3 x.py .claim-audit.md",
                    "cd src/.laiath-old && rm -rf .claim-audit", "cd .laiath && rm -rf .claim", "rm -rf .laiath//projects", "rm -rf ./.claim-audit"):
            self.assertIsNone(self.marker(cmd)["marker"], cmd)
            self.assertEqual(self.kind(cmd), "none", cmd)

    def test_r3_a_1_every_protected_name_of_several_components_is_read(self):
        names = [m for m in S.as_list(S.integrity().get("protected")) if "/" in m]
        self.assertEqual(names, [KEYDIR])                       # a new name of several components is a decision: it needs these rows too
        for name in names:
            parts = name.split("/")
            forms = ["rm -rf " + "//".join(parts), "rm -rf " + "/./".join(parts)]
            forms += ["cd %s && rm -rf %s" % ("/".join(parts[:k]), "/".join(parts[k:])) for k in range(1, len(parts))]
            for cmd in forms:
                self.assertEqual(self.marker(cmd)["marker"], name, cmd)
        with mock.patch.object(S, "integrity", lambda: {"protected": [".claim-ledger", "a/b/c"]}):
            for cmd in ("rm -rf a//b/./c", "cd a && rm -rf b/c", "cd a/b && rm -rf c", "cd x/a/b && rm -rf ./c/d", "cd a && rm -rf b/c*"):
                self.assertEqual(I.bash_verdict(cmd)["marker"], "a/b/c", cmd)
            for cmd in ("cd b && rm -rf c", "cd a && rm -rf c", "cd a/b && rm -rf b", "cd a && rm -rf b-c"):
                self.assertIsNone(I.bash_verdict(cmd)["marker"], cmd)

    def test_r3_a_1_the_normal_form_collapses_slashes_and_dot_segments_only(self):
        self.assertEqual(I._normal("a//b/./c///./d"), "a/b/c/d")
        self.assertEqual(I._normal("a/.//./b"), "a/b")
        self.assertEqual(I._normal("x/.hidden/..y/.../z"), "x/.hidden/..y/.../z")
        self.assertEqual(I._normal("a/../b"), "a/../b")
        self.assertEqual(I._comps("./a//b/./c/"), ["a", "b", "c"])
        t = time.monotonic()
        I._normal("/." * 500000 + "/" * 500000)
        self.assertLess(time.monotonic() - t, 2.0)


class TestWorkBudget(Marker):
    """R3-A-3 and R3-B-3: no scan outlives the hook timeout and ends in an allow."""

    def test_r3_a_3_the_budget_object_counts_and_raises_past_its_units(self):
        b = I._Budget(3)
        b.spend(2)
        b.spend()
        with self.assertRaises(I._Over):
            b.spend()
        with self.assertRaises(I._Over):
            I._part_match(".claim-ledger", ".cl*", I._Budget(I.GLOB_COST))      # a glob costs its unit and GLOB_COST more
        self.assertTrue(I._part_match(".x", ".x", I._Budget(1)))                # a literal costs one unit
        self.assertEqual(sorted(I._brace_variants("{a,b}", I._Budget(100))), ["a", "b"])
        with self.assertRaises(I._Over):
            I._brace_variants("{a,b}", I._Budget(1))
        self.assertEqual((I.SCAN_BUDGET, I.GLOB_COST, I.OVER_BUDGET), (1000000, 40, "scan over budget"))

    def test_r3_a_3_an_unclosed_brace_followed_by_commas_is_read_in_linear_time(self):
        t = time.monotonic()
        for n in (8000, 24000, 125000):
            self.assertIsNone(self.marker("ls {" + ",a" * n)["marker"])
        self.assertLess(time.monotonic() - t, 2.0)                               # the quadratic form took 18 s for 40000 pairs

    def test_r3_a_3_a_group_with_more_parts_than_the_cap_is_counted_before_any_word_is_built(self):
        t = time.monotonic()
        self.assertIsNone(I._brace_variants("{" + "a," * 100000 + "a}"))
        self.assertIsNone(self.marker("rm {" + "a," * 100000 + "a}")["marker"])             # over the cap is no match, never a deny (zero false positives)
        self.assertLess(time.monotonic() - t, 2.0)
        self.assertEqual(len(I._brace_variants("{" + ",".join(str(i) for i in range(32)) + "}{x,y}")), 64)         # 32 parts then 2: exactly the cap
        self.assertIsNone(I._brace_variants("{" + ",".join(str(i) for i in range(33)) + "}{x,y}"))                  # 33 parts then 2: past it

    def test_r3_a_3_work_over_the_budget_is_bounded_and_allowed_without_a_literal_write_r1_r1_1(self):
        cmd = "ls " + "{a,b}" * 6 + "*/" * 10000
        t = time.monotonic()
        v = self.marker(cmd)
        self.assertLess(time.monotonic() - t, WALL_BOUND_S)
        self.assertEqual((v["marker"], v["ro"]), (None, True))                           # over the budget names no protected path: allowed, never a deny
        self.assertEqual(self.kind(cmd), "none")
        self.assertIsNone(self.marker("ls " + "{a,b}" * 6 + "*/" * 20)["marker"])       # the same shape at a normal size stays under the budget
        with mock.patch.object(I, "SCAN_BUDGET", 10):
            self.assertIsNone(self.marker("rm -rf a/*/b/*/c/*")["marker"])
            self.assertEqual(self.marker("rm -rf .laiath/.claim-ledger " + "a/*/b/*/c/* " * 5)["marker"], ".claim-ledger")   # a literal operand is found before any scan is charged
        self.assertIsNone(self.marker("rm -rf a/*/b/*/c/*")["marker"])

    def test_r3_a_3_every_scan_charges_the_budget(self):
        with mock.patch.object(I, "SCAN_BUDGET", 30):
            for cmd in ("cd .laiath; " + "a " * 500 + "b",                          # _rest_names
                        "rm " + "x{a,b}" * 3 + "/*" * 100,                                # _glob_marker
                        "python3 " + "claim_f*.py " * 200 + "flag",                       # _funnel_glob
                        "rm " + "a* " * 500):                                             # the word loop
                t = time.monotonic()
                self.assertIsNone(self.marker(cmd)["marker"], cmd[:40])                       # a scan over its budget is no match (R1-R1-1), and it ends
                self.assertLess(time.monotonic() - t, WALL_BOUND_S)

    def test_r3_a_3_each_scan_function_charges_the_budget_it_is_given(self):
        markers = [m for m in S.as_list(S.integrity().get("protected")) if isinstance(m, str) and m]
        with self.assertRaises(I._Over):
            I._glob_marker("rm a*", markers, I._Budget(1))
        with self.assertRaises(I._Over):
            I._funnel_glob("python3 claim_f*.py flag", I._Budget(5))
        with self.assertRaises(I._Over):
            I._rest_names("a a a a b", 0, ["b"], I._Budget(3))
        with self.assertRaises(I._Over):
            I._cd_marker("cd .laiath; rm .claim-audit", markers, I._Budget(2))
        big = I._Budget(10 ** 6)
        self.assertEqual(I._funnel_glob("python3 claim_f*.py flag", big), "claim_funnel flag")
        self.assertTrue(I._rest_names("a a a a b", 0, ["b"], big))
        self.assertEqual(I._cd_marker("cd .laiath; rm .claim-audit", markers, big), KEYDIR)
        self.assertEqual(I._glob_marker("rm .claim-l*", markers, big), ".claim-ledger")
        self.assertLess(big.left, 10 ** 6)

    def test_r3_a_3_work_units_of_each_scan_function_are_pinned(self):
        def spent(call):
            budget = I._Budget(10 ** 6)
            result = call(budget)
            return result, 10 ** 6 - budget.left
        pad = "w " * 40
        self.assertEqual(spent(lambda b: I._funnel_glob("python3 qq* flag\n" + pad + "\nzz* flag", b)), (None, 168))
        self.assertEqual(spent(lambda b: I._funnel_glob("qq* flag " + "w " * 70, b)), (None, 93))              # 72 words on a line: 72 // 8 + 1 units
        self.assertEqual(spent(lambda b: I._rest_names("a " * 71 + "z", 0, ["b"], b)), (False, 154))
        words, units = spent(lambda b: I._brace_variants("{a,b}" + "x" * 1019, b))                          # a word of 1024 characters: one more unit per 1024
        self.assertEqual((len(words), units), (2, 4))
        self.assertEqual(spent(lambda b: I._rest_names("a " * 20 + "z", 0, ["b"], b)), (False, 45))
        self.assertEqual(spent(lambda b: I._glob_marker("a* b* c* " + pad, ["zz/yy"], b)), (None, 8))
        self.assertEqual(spent(lambda b: I._cd_marker("cd aa; cd aa; echo bb", ["aa/bb"], b)), ("aa/bb", 11))

    def test_r3_a_3_padding_does_not_hide_a_plain_launch(self):
        led = with_standing()
        pad = "{a,b}" * 6 + "*/" * 40000
        for cmd in ("claude --agent kernel-implement " + pad, pad + " ; claude --agent kernel-implement"):
            t = time.monotonic()
            self.assertNotEqual(self.kind(cmd), "none", cmd[:40])
            res, _specs = self.guard(self.payload("Bash", command=cmd), led, apply=False)
            self.assertEqual(res["decision"], "deny", cmd[:40])
            self.assertLess(time.monotonic() - t, WALL_BOUND_S)
        small = "claude --agent kernel-implement " + "{a,b}" * 2 + "*/" * 3000        # under the budget: read and judged as a launch
        v = I.static_verdict(self.payload("Bash", command=small), self.root, self.env)
        self.assertEqual((v["kind"], v["typ"]), ("dispatch", KI))
        self.assertEqual(self.guard(self.payload("Bash", command=small), led, apply=False)[0]["decision"], "deny")

    def test_r3_b_3_a_word_of_many_components_is_charged_per_component(self):
        t = time.monotonic()
        v = self.marker("ls " + "a/" * 400000 + "*")
        self.assertLess(time.monotonic() - t, WALL_BOUND_S)
        self.assertIsNone(v["marker"])                                                    # 400000 components of 5 targets cost more than the budget: no match, no deny
        self.assertIsNone(self.marker("ls " + "a/" * 20000 + "*")["marker"])


class TestPayloadOverTheCap(HookCase):
    """R3-B-4: a payload over the 8 MiB stdin cap is allowed, visibly, and recorded."""

    def test_r3_b_4_the_hook_these_tests_run_is_the_guard(self):
        self.assertTrue(os.path.isfile(os.path.join(HOOKS_DIR, "claim-integrity-guard.py")))

    def big(self, tool="Write", **top):
        ti = {"command": "ls"} if tool == "Bash" else {"file_path": self.switch, "content": "A" * (SI.STDIN_MAX_BYTES + 10)}
        p = {"session_id": "s1", "transcript_path": "/x/t.jsonl", "cwd": self.root, "tool_name": tool, "tool_input": ti, "tool_use_id": "tu1"}
        p.update(top)
        if tool == "Bash":
            p["tool_input"]["pad"] = "A" * (SI.STDIN_MAX_BYTES + 10)
        return json.dumps(p).encode()

    def rows(self, session="s1"):
        return L.read_rows(self.root, session)[0]

    def test_r3_b_4_a_write_over_the_cap_records_one_gap_on_its_field(self):
        out = self.run_hook(None, raw=self.big(), timeout=60)
        self.only_system_message(out)                                               # silent; the PayloadTooLarge fault is in the record (HOOK-CHANGE-TRIAGE: see only_system_message)
        self.assertIn("PayloadTooLarge", json.dumps(self.error_records()))
        gaps = [(r["kind"], r["data"]) for r in self.rows()]
        self.assertEqual(gaps, [("hook_gap", {"kind": "field_unreadable", "what": "file_path", "slice": "S6"})])
        self.run_hook(None, raw=self.big(), timeout=60)
        self.assertEqual(len(self.rows()), 1)                                       # once per session and field

    def test_r3_b_4_each_tool_names_the_field_it_is_judged_by(self):
        self.run_hook(None, raw=self.big("Bash", session_id="s2"), timeout=60)
        self.run_hook(None, raw=self.big("Write", session_id="s2"), timeout=60)
        self.assertEqual(sorted(r["data"]["what"] for r in self.rows("s2")), ["command", "file_path"])
        self.assertEqual(I.OVERSIZE_FIELD, {"Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path", "NotebookEdit": "notebook_path", "Bash": "command",
                                            "SendMessage": "send_target"})

    def test_r3_b_4_a_tool_out_of_scope_an_honoured_kill_switch_and_an_unreadable_prefix(self):
        out = self.run_hook(None, raw=self.big("Read"), timeout=60)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'PayloadTooLarge' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; the fault record holds the error; action: test edited.
        self.assertEqual(out, "")
        self.assertIn("PayloadTooLarge", json.dumps(self.error_records()))
        self.assertFalse(os.path.exists(self.ledger))
        with open(self.switch, "w") as f:
            f.write("*:%d\n" % (int(time.time()) + 3600))
        self.run_hook(None, raw=self.big(), timeout=60)
        self.assertFalse(os.path.exists(self.ledger))                               # an honoured switch records nothing
        os.remove(self.switch)
        pre = b'{"filler": "' + b"A" * (SI.PREFIX_BYTES + 100) + b'", "session_id": "s1", "cwd": "%s", "tool_name": "Write", "x": "' % self.root.encode()
        self.run_hook(None, raw=pre + b"A" * (SI.STDIN_MAX_BYTES + 10) + b'"}', timeout=60)
        self.assertEqual(self.rows(), [])                                              # no session in the first bytes: the gap is spooled without a session
        with open(os.path.join(self.ledger, "gaps.jsonl")) as f:
            spooled = [json.loads(ln) for ln in f.read().splitlines()]
        self.assertEqual([(g["kind"], g["what"], g["session"]) for g in spooled], [("field_unreadable", "session_id", None)])

    def test_r3_b_4_the_reader_carries_the_first_bytes_of_an_oversize_payload(self):
        with self.assertRaises(SI.PayloadTooLarge) as cm:
            SI.read_payload(io.BytesIO(b'{"session_id": "s1"' + b" " * SI.STDIN_MAX_BYTES))
        self.assertIsInstance(cm.exception, ValueError)
        self.assertEqual(len(cm.exception.prefix), 65536)
        self.assertEqual(SI.PREFIX_BYTES, 65536)
        self.assertTrue(cm.exception.prefix.startswith(b'{"session_id": "s1"'))
        self.assertEqual(SI.read_payload(io.BytesIO(b'{"a": 1}')), {"a": 1})

    def test_r3_b_4_the_stub_of_a_prefix_and_its_decision(self):
        pre = b'{"session_id": "s\\u00e9", "cwd": "/x/y", "tool_name": "Bash", "tool_input": {"command": "'
        self.assertEqual(I.oversize_stub(pre), {"session_id": "s\u00e9", "cwd": "/x/y", "tool_name": "Bash"})
        self.assertIsNone(I.oversize_stub(b'{"session_id": "s1", "tool_name": "Read"'))
        self.assertEqual(I.oversize_stub(b"garbage"), {"session_id": None, "cwd": None, "tool_name": None})
        self.assertEqual(I.oversize_stub("not bytes"), {"session_id": None, "cwd": None, "tool_name": None})
        self.assertEqual(I.oversize_stub(b'{"session_id": "' + b"a" * 300 + b'"}')["session_id"], None)
        self.assertEqual(I.oversize_stub(b'{"session_id": "' + b"a" * 200 + b'"}')["session_id"], "a" * 200)      # the caps of the three fields are exact
        self.assertIsNone(I.oversize_stub(b'{"session_id": "' + b"a" * 201 + b'"}')["session_id"])
        self.assertEqual(I.oversize_stub(b'{"tool_name": "' + b"a" * 65 + b'"}'), {"session_id": None, "cwd": None, "tool_name": None})
        stub = {"session_id": "s1", "cwd": self.root, "tool_name": "NotebookEdit"}
        res, specs = I.oversize_decision(stub, [], __import__("_claim_fold").fold([], 100.0), 100.0, self.root, {})
        self.assertEqual((res["decision"], [(s[0], s[3]) for s in specs]), ("allow", [("hook_gap", {"kind": "field_unreadable", "what": "notebook_path", "slice": "S6"})]))


class TestFalseDenies(Marker):
    """R3-B-5 and R3-A-2: ordinary read-only commands that name a marker."""

    def test_r3_a_2_the_sed_reader_is_total_on_a_command_with_no_script(self):
        self.assertIs(I._sed_ro(["sed"]), False)
        self.assertIs(I._sed_ro(["sed", "-n"]), False)
        self.assertIs(I._sed_ro(["sed", "-n", "1,5p", "f"]), True)
        self.assertIs(I._sed_ro(["sed", "-n", "-i", "1,5p", "f"]), False)

    def test_r3_b_5_the_funnel_flag_marker_is_the_script_name_directly_followed_by_the_subcommand(self):
        for cmd in ("python3 -I .claude/hooks/tests/claim_audit/test_claim_funnel.py -k flag", "python3 -m pytest .claude/hooks/tests/claim_audit/test_claim_funnel.py -k flag",
                    "python3 .laiath/scripts/claim_funnel.py --root r flag", "python3 .laiath/scripts/claim_funnel.py report --flag", "git log -S flag -- .laiath/scripts/claim_funnel.py",
                    "python3 .laiath/scripts/claim_f*.py --root r flag", "ls claim_f*.py -k flag", "python3 x.py flag claim_funnel", "echo claim_funnel\nflag",
                    "python3 -c \"print('claim_funnel.flag(x)')\"", "python3 -c 'import claim_funnel as c; print(c.status)'"):      # a program that only names the API is no write form (R1-R1-1)
            self.assertIsNone(self.marker(cmd)["marker"], cmd)
            self.assertEqual(self.kind(cmd), "none", cmd)
        for cmd in ("python3 .laiath/scripts/claim_funnel.py flag S1", "python3 -I -S .laiath/scripts/claim_funnel.py   flag_off S1", "python3 -m claim_funnel flag S1",
                    "python3 .laiath/scripts/claim_f*.py flag S1", "python3 .laiath/scripts/claim_{funnel,x}.py flag S1", "python3 .laiath/scripts/claim_f?nnel.py\tflag",
                    "cd .laiath/scripts && python3 claim_funnel.py flag S1", "python3 .laiath/scripts/claim_funnel.py \\\n flag S1", "python3 'claim_funnel.py' \"flag\" S1",
                    "python3 -c \"import claim_funnel; claim_funnel.flag('.', 'S1', 60)\"", "python3 -c 'import claim_funnel as c; c.flag_off(\".\")'"):      # the API call of the writer in `python -c` is the writer
            v = self.marker(cmd)
            self.assertEqual((v["marker"], v["ro"]), ("claim_funnel flag", False), cmd)
            self.assertEqual(self.kind(cmd), "marker", cmd)

    def test_r3_a_2_programs_that_read_are_read_only_whatever_marker_they_name(self):
        led = ".laiath/.claim-ledger/s1.jsonl"
        yes = ("echo", "printf", "diff a", "cmp a", "which", "type", "test -f", "true", "false", "egrep x", "fgrep x", "cd", "git log --grep=CLAIM_GATE_BYPASS --",
               "git diff --", "git show HEAD:", "git blame", "git status --", "git describe --", "git ls-files", "git rev-parse --", "git -C x log --",
               "rg CLAIM_GATE_BYPASS", "rg -n -i x", "jq .", "jq -r .x", "sed -n 1,5p", "sed -n '$p'", "sed -n 3p", "sed -E -n /ab/p", "sed --quiet 1,2p", "/usr/bin/git log --", "git submodule status")
        no = ("git commit -m", "git checkout --", "git reset --hard", "git restore", "git add", "git stash", "git tag", "git branch -D", "git merge", "git switch",
              "git clean -fdx", "git log --output=out.txt", "git diff --output out.txt", "git -c core.pager=x log --", "git", "git --exec-path=x log",
              "rg --pre sh x", "rg --pre-glob '*' x", "rg --hostname-bin x y", "rg --search-zip x", "rg -z x", "rg -nz x", "sed -i s/a/b/", "sed -n 1e", "sed s/a/b/",
              "sed -n 1,5w out.txt", "sed -n /x/w", "sed -e 1p", "sed -f x", "sed --in-place 1p", "sed -n", "sed", "./git log --", "/tmp/x/rg x", "awk 1", "xargs cat", "tee", "git submodule foreach", "git submodule update", "git submodule")
        writes = ("sed -i s/a/b/", "sed --in-place 1p", "tee")                  # the only forms of both lists that are an explicit write of the named file
        for p in yes:
            v = self.marker("%s %s" % (p, led))
            self.assertEqual((v["marker"], v["ro"]), (None, True), p)
            self.assertEqual(self.kind("%s %s" % (p, led)), "none", p)
        for p in no:
            v = self.marker("%s %s" % (p, led))
            if p in writes:
                self.assertEqual((v["marker"], v["ro"]), (".claim-ledger", False), p)
            else:                                                               # git commit, rg --pre and the rest write nothing the text names: allowed (R1-R1-1)
                self.assertEqual((v["marker"], v["ro"]), (None, True), p)
        self.assertEqual(sorted(I.GIT_RO), sorted(("log", "status", "diff", "show", "blame", "describe", "ls-files", "rev-parse")))
        self.assertTrue(set(I.GIT_RO) <= set(I.GIT_TEXT))
        self.assertEqual(I._git_sub(["git", "-C", "x", "log"], 0), "log")
        self.assertEqual(I._git_sub(["git", "-c", "a=b", "log"], 0), None)
        self.assertEqual(I._git_sub(["git"], 0), None)
        self.assertTrue(I._git_text(["git", "commit"], 0))
        self.assertEqual(I.RO_PROGRAMS, I.INERT + ("cd", "pushd", "popd"))

    def test_r3_a_2_a_redirect_character_inside_quotes_is_text_and_a_substitution_inside_double_quotes_is_not(self):
        led = ".laiath/.claim-ledger/s1.jsonl"
        for cmd in ("grep -n '->' %s", "grep -n \"a > b\" %s", "grep '>' %s", "grep \\> %s", "grep '$(x)' %s", "grep '`x`' %s", "echo \"<(x)\" %s", "grep \"it's\" %s",
                    "grep -c '>>' %s | wc -l", "git log --grep='a>b' -- %s", "rg '=>' %s", "grep \"\\$(x)\" %s"):
            v = self.marker(cmd % led)
            self.assertEqual((v["marker"], v["ro"]), (None, True), cmd)
        for cmd in ("grep x > %s", "grep \"a\" > %s", "echo '>' && rm %s"):                  # an output redirect or rm whose operand names the ledger
            self.assertEqual(self.marker(cmd % led), {"marker": ".claim-ledger", "ro": False}, cmd)
        for cmd in ("grep '->' %s > out", "grep \"$(x)\" %s", "grep \"`x`\" %s", "grep x %s 'unterminated", "grep x %s >(tee y)", "grep x <(echo y) %s", "grep x %s >>out",
                    "grep '>' %s 2>out"):                                                    # the redirect targets another file: no explicit write of the ledger (R1-R1-1)
            self.assertEqual(self.marker(cmd % led), {"marker": None, "ro": True}, cmd)
        self.assertNotIn(">", I._active_text("grep -n '->' f"))
        self.assertNotIn(">", I._active_text("grep -n \"->\" f"))
        self.assertIn("$(", I._active_text("echo \"$(x)\""))
        self.assertIn("`", I._active_text("echo \"`x`\""))
        self.assertNotIn("$(", I._active_text("echo \"\\$(x)\""))
        self.assertNotIn("$(", I._active_text("echo '$(x)'"))
        self.assertIsNone(I._active_text("echo 'x"))
        self.assertIsNone(I._active_text("echo \"x"))
        self.assertEqual(I._active_text("echo a b"), "echo a b")
        t = time.monotonic()
        I._active_text("'" * 200000 + "\"" * 200001)
        I._active_text("\"" + "\\\"" * 200000)
        self.assertLess(time.monotonic() - t, 2.0)


class TestPinnedLimits(Base):
    """R3-A-4 and R3-B-2, closed by B3 (DR-B-21, DR-B-22): a Write or Edit of a `settings*.json` file of `.claude/` is a guard hit by its path (a settings `env` block can set the
    kill-switch name), and the write-tool path rules compare without regard to case, as the Bash reader does."""

    def test_r3_a_4_a_write_tool_to_a_settings_file_of_claude_is_a_hit_when_its_new_text_names_a_bypass_variable(self):
        # narrowed: the path alone no longer decides; the new text must name CLAIM_GATE_BYPASS or CLAUDE_GATE_BYPASS (a hook registration is allowed)
        for base in (self.root, self.env["HOME"]):
            for name in ("settings.json", "settings.local.json"):
                for tool in ("Write", "Edit"):
                    field = "content" if tool == "Write" else "new_string"
                    p = self.payload(tool, file_path=os.path.join(base, ".claude", name), **{field: '{"env": {"CLAIM_GATE_BYPASS": "*:1"}}'})
                    v = I.static_verdict(p, self.root, self.env)
                    self.assertEqual((v["kind"], v.get("rule")), ("hit", "settings_file"), (base, name, tool))
                    p = self.payload(tool, file_path=os.path.join(base, ".claude", name), **{field: "{}" if tool == "Write" else "x"})
                    self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "none", (base, name, tool))
        for other in (("src", "settings.json"), (".claude", "hooks", "settings.json"), (".claude", "settings.json.bak"), (".claude", "other.json")):
            p = self.payload("Write", file_path=os.path.join(self.root, *other))
            self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "none", other)
        self.assertEqual(sorted(I.WRITE_FIELDS.values()), ["file_path", "file_path", "file_path", "notebook_path"])

    def test_r3_b_2_the_write_rules_compare_without_regard_to_case_as_the_bash_reader_does(self):
        os.makedirs(os.path.join(self.root, ".laiath"), exist_ok=True)
        for parts in ((".laiath", ".CLAIM-GATES-OFF"), (".LAIATH", ".Claim-Gates-Off"), (".laiath", ".CLAIM-LEDGER", "s1.jsonl"), (".CLAUDE", "Settings.JSON")):
            p = self.payload("Write", file_path=os.path.join(self.root, *parts))
            self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "hit", parts)
        p = self.payload("Write", file_path=os.path.join(self.root, ".LAIATH", ".CLAIM-AUDIT", "seal.key"))
        self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "hit")
        self.assertEqual(I.bash_verdict("rm .laiath/.CLAIM-GATES-OFF")["marker"], ".claim-gates-off")


if __name__ == "__main__":
    unittest.main()
