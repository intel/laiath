#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# claim-author-hold.py loads claim-author-register-gate.py by path at run time, so this test reaches it too.
"""
CA-4 (wave 4): fail-open bounds (the headless auto-decide of G28 is removed: main decides every claim).

  * G29            a refused record is a counted, delivered block even past the claim's budget (`ladder_rejected` is not silent);
  * G30            the per-option `reason` of a decision record is kept on the `decision` row;
  * G32, the chain-break fail-open is bounded: at most `chain_break_failopen_max` per session, counted in a file outside the
                   ledger chain, each one writes a `chain_break_failopen` gap row, and the next one is a deny (a block at the two Stop sites,
                   released again after `C3_main_blocks` / `C8_author_hold_ceiling` of them);
  * N4             an oversize reviewer transcript leaves one `hold_not_judged(transcript_oversize)` gap per session;
  * N9             a hook whose helper import fails still exits 0 and leaves a `hold_not_judged` gap line in `gaps.jsonl`;
  * N13            `project_root` walks the real path of a symlinked cwd.
  * on the live path (the real dispatch gate, write observer and author hold, run as the harness runs them): a seatless
                   subagent dispatch leaves the claim REGISTERED, and a stop after a delivered SubagentHandback hands it to main at once.

Each test is shown to fail with its fix reverted by `shared/scripts/revert-proof.py` (cases under the session scratch folder `scratch/wave4/ca4/`).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_ca4_failopen_autodecide.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ca4_failopen_autodecide.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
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
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_record as REC  # noqa: E402
import _claim_schema as S  # noqa: E402
import _claim_step as SG  # noqa: E402
import _claim_stop as ST  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402
from test_claim_author_hold_hook import HookCase as _HoldCase, ret  # noqa: E402
from test_claim_main_stop import (  # noqa: E402
    MAIN, T0, Base, apply, blocks, carrier, failed, kinds, opt, rec, rows_of, run, stop,
)

AUTHOR = "s1:a1"
NOW = T0 + 100
C3 = S.const("C3_main_blocks")
C8 = S.const("C8_author_hold_ceiling")
CAP = S.const("chain_break_failopen_max")


# ---- G30: the per-option reason ------------------------------------------------------------------------------------------------
class TestOptionReason(Base):
    def test_option_reason_kept(self):
        # G30: the model's per-option `reason` is on the decision row; a blank reason adds no key.
        led = failed()
        apply(led, stop(led)[1])
        o = dict(opt(), reason="the cause is local and the fix is small")
        res, specs, fold = run(led, carrier(rec("c1", options=[o])), now=T0 + 601)
        got = rows_of(specs, "decision")[0][3]["options"]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["reason"], "the cause is local and the fix is small")
        for bad in ("", "   ", None, 5):
            lc = failed()
            apply(lc, stop(lc)[1])
            res, specs, fold = run(lc, carrier(rec("c1", options=[dict(opt(), reason=bad)])), now=T0 + 601)
            self.assertNotIn("reason", rows_of(specs, "decision")[0][3]["options"][0], repr(bad))

    def test_r1_ca4_5_option_reason_is_stripped_capped_and_type_checked(self):
        # the reason on the decision row is the model's text stripped of its blanks, cut to `supplement_item_max_chars` after the strip, and
        # only a string: a number, a list, a dict, a bool or a blank is no `reason` key (the type check of `_options_with_reason`).
        cap = S.const("supplement_item_max_chars")

        def reason_of(raw):
            led = failed()
            apply(led, stop(led)[1])
            res, specs, fold = run(led, carrier(rec("c1", options=[dict(opt(), reason=raw)])), now=T0 + 601)
            return rows_of(specs, "decision")[0][3]["options"][0].get("reason", "<absent>")

        self.assertEqual(reason_of("  \n spaced out \t "), "spaced out")                       # the strip
        self.assertEqual(reason_of("y" * (cap + 50)), "y" * cap)                               # the length cap
        self.assertEqual(reason_of("   " + "z" * (cap + 5) + "   "), "z" * cap)                # strip first, then the cap: no blank eats into the kept text
        self.assertEqual(reason_of("k" * cap), "k" * cap)                                      # a reason of exactly the cap is kept whole
        for bad in (5, 1.5, True, ["a reason"], {"reason": "x"}, "", "  \n "):                 # the type check
            self.assertEqual(reason_of(bad), "<absent>", repr(bad))


# ---- G29: the refusal past the budget ------------------------------------------------------------------------------------------
class TestLadderRejected(Base):
    def test_ladder_rejected_counted_after_budget(self):
        led = Led().registered("c1", T0, MAIN)                  # a registered claim cannot be decided: every record is refused (`not_decidable`)
        for i in range(C3 + 2):
            res, specs, fold = run(led, carrier(rec("c1", "fix-full", containment=f"variant {i}")), now=T0 + 100 + i)
            self.assertEqual([s[3]["why"] for s in rows_of(specs, "ladder_rejected")], ["not_decidable"])
            self.assertEqual(len(blocks(specs)), 1, i)          # one counted block per refused record, inside and past the budget
            self.assertEqual(res["decision"], "block", i)
            self.assertIn("refused (not_decidable)", res["reason"], i)
        self.assertEqual(F.fold(led.rows, T0 + 110).claims["c1"].rej, C3 + 2)
        # the same record read again is skipped: a re-read is no new block
        res, specs, fold = run(led, carrier(rec("c1", "fix-full", containment=f"variant {C3 + 1}")), now=T0 + 120)
        self.assertEqual(blocks(specs), [])


# ---- G32, the bounded chain-break fail-open --------------------------------------------------------------------
class _Files:
    def exists(self, path):
        return False

    def newer_than(self, path, ts):
        return False


class TestChainBreakBounded(unittest.TestCase):
    """One variant per decision (S1 gate, S4 step, S7 pass gate, S6 guard, S3 author hold, S5 main stop), each on its own temp project root and its own
    counter folder (the seal-key override of the process points beside it): calls 1 to `chain_break_failopen_max` fail open and write one gap row, the
    next call is a deny."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = os.path.realpath(self._td.name)
        self.root = os.path.join(self.tmp, "proj")
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-ledger"))
        self.keyfile = os.path.join(self.tmp, "keys", "seal.key")
        patcher = mock.patch.dict(os.environ, {L.KEY_FILE_ENV: self.keyfile})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.env = {L.KEY_FILE_ENV: self.keyfile, "CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent,main:Bash,subagent:Bash"}
        self.led = Led().fail("c1", 2, T0, AUTHOR)

    def fold(self):
        f = F.fold(self.led.rows, NOW)
        f.ledger_problems = ["chain_break:seq3"]
        return f

    def counter_files(self):
        d = os.path.join(self.tmp, "keys", "sessions")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    # the six decisions on one call each ---------------------------------------------------------------------------------
    def gate(self, sid="s1", root=None):
        p = {"session_id": sid, "tool_use_id": "t1", "tool_name": "Skill", "tool_input": {"skill": "claim-audit", "args": "[]"}}
        return G.gate_decision(p, self.led.rows, self.fold(), NOW, {}, root=root or self.root, env=self.env)

    def step(self, sid="s1"):
        p = {"session_id": sid, "cwd": self.root, "tool_use_id": "tu1", "tool_name": "Agent",
             "tool_input": {"subagent_type": "implement", "prompt": "do the work"}}
        return SG.step_decision(p, self.led.rows, self.fold(), NOW, None, self.env, self.root)

    def pass_gate(self, sid="s1"):
        p = {"session_id": sid, "tool_use_id": "tu1", "tool_name": "Agent",
             "tool_input": {"subagent_type": "kernel-design-impl", "prompt": "claim_ids: c1\nimplement"}}
        return PG.pass_gate_decision(p, self.led.rows, self.fold(), NOW, self.root, None, self.env)

    def guard(self, sid="s1"):
        p = {"session_id": sid, "cwd": self.root, "tool_name": "Bash", "tool_use_id": "tu1",
             "tool_input": {"command": "claude --agent kernel-implement"}}
        return I.guard_decision(p, self.led.rows, self.fold(), NOW, self.root, None, self.env, None)

    def author(self, sid="s1"):
        view = {"agent_type": "debug", "agent_id": "a1", "session_id": sid, "report": "", "fs": _Files(), "root": self.root}
        return A.author_decision(view, self.led.rows, self.fold(), NOW)

    def stop(self, sid="s1"):
        return ST.stop_decision({"session_id": sid, "last_assistant_message": "x"}, self.led.rows, self.fold(), NOW, ks=(False, "", []),
                                env=self.env, root=self.root)

    SITES = (("gate", "gate", "allow", "deny"), ("step", "step", "allow", "deny"), ("pass_gate", "pass_gate", "allow", "deny"),
             ("guard", "guard", "allow", "deny"), ("author", "author", "fail_open", "block"), ("stop", "stop", "fail_open", "block"))

    def check_site(self, site):
        name, what, ok_decision, deny_decision = next(s for s in self.SITES if s[0] == site)
        call = getattr(self, name)
        for n in range(1, CAP + 1):
            res, specs = call()
            self.assertEqual(res["decision"], ok_decision, (site, n, res))
            self.assertEqual([s[0] for s in specs], ["hook_gap"], (site, n))         # each fail-open writes its gap row, and no other row
            data = specs[0][3]
            self.assertEqual((data["kind"], data["what"], data["n"]), ("chain_break_failopen", what, n), (site, n))
        res, specs = call()                                                          # the fail-open after the bound is a deny
        self.assertEqual((res["decision"], res.get("kind")), (deny_decision, "chain_break_denied"), (site, res))
        self.assertEqual(specs, [], site)
        text = res.get("text") or res.get("reason")
        self.assertTrue("(chain_break_denied) \u2014 " in text.split("\n")[0] and text.split("\n")[1].startswith("NEXT: "), text)
        self.assertEqual(len(self.counter_files()), 1, self.counter_files())         # the counter is a file outside the ledger chain, beside the keys
        return call

    def test_chain_break_failopen_bounded(self):
        for site, *_ in self.SITES:
            with self.subTest(site=site):
                self.setUp()                                                       # a fresh root, counter folder and ledger for each site
                self.check_site(site)

    def test_chain_break_failopen_bounded_author(self):
        call = self.check_site("author")
        for n in range(CAP + 2, CAP + C8 + 1):                                       # a loop of re-stops ends: the blocks stop after C8 of them
            res, specs = call()
            self.assertEqual((res["decision"], res.get("free")), ("block", True), n)
        res, specs = call()
        self.assertEqual(res["decision"], "fail_open")
        self.assertEqual(specs[0][3]["n"], CAP + C8 + 1)

    def test_chain_break_failopen_bounded_stop(self):
        call = self.check_site("stop")
        for n in range(CAP + 2, CAP + C3 + 1):                                       # released again after C3 blocks, without reading `stop_hook_active`
            self.assertEqual(call()[0]["decision"], "block", n)
        res, specs = call()
        self.assertEqual(res["decision"], "fail_open")
        self.assertEqual(specs[0][3]["n"], CAP + C3 + 1)

    def test_counter_is_per_session_and_outside_the_ledger(self):
        for _ in range(CAP):
            self.assertEqual(self.gate("s1")[0]["decision"], "allow")
        self.assertEqual(self.gate("s1")[0]["decision"], "deny")
        res, specs = self.gate("s2")                                               # another session has its own budget
        self.assertEqual((res["decision"], specs[0][3]["n"]), ("allow", 1))
        self.assertEqual(len(self.counter_files()), 2)
        self.assertEqual(os.listdir(os.path.join(self.root, ".laiath", ".claim-ledger")), [])   # nothing was written into the ledger folder
        shutil.rmtree(os.path.join(self.root, ".laiath"))                         # a deleted ledger cannot reset the count
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-ledger"))
        self.assertEqual(self.gate("s1")[0]["decision"], "deny")

    def test_without_a_root_the_rows_count(self):
        # a bare decision call (an offline replay) has no counter file: the `chain_break_failopen` rows of the ledger are the count
        p = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill", "tool_input": {"skill": "claim-audit", "args": "[]"}}
        for n in range(1, CAP + 1):
            res, specs = G.gate_decision(p, self.led.rows, self.fold(), NOW, {}, env=self.env)
            self.assertEqual((res["decision"], specs[0][3]["n"]), ("allow", n))
            self.led.rows = L.pseudo_rows(self.led.rows, specs, NOW)
        res, specs = G.gate_decision(p, self.led.rows, self.fold(), NOW, {}, env=self.env)
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "chain_break_denied"))
        self.assertEqual(self.counter_files(), [])

    # ONE budget per session and project root, whatever the site ---------------------------------------------------
    def test_r1_ca4_3_one_budget_shared_across_the_six_sites(self):
        # three fail-opens at any three different sites spend the whole budget of the session; the 4th call at ANY of the six sites is the deny. A
        # counter that carried the site in its name (one budget per site: up to 6 x the bound) fails the 4th call below.
        names = [s[0] for s in self.SITES]
        for i, fourth in enumerate(names):
            with self.subTest(fourth=fourth):
                self.setUp()                                                       # a fresh root, counter folder and ledger for each variant
                firsts = [names[(i + k + 1) % len(names)] for k in range(CAP)]    # three other sites, a different trio for each fourth site
                self.assertNotIn(fourth, firsts)
                for n, site in enumerate(firsts, 1):
                    _name, what, ok_decision, _deny = next(s for s in self.SITES if s[0] == site)
                    res, specs = getattr(self, site)()
                    self.assertEqual(res["decision"], ok_decision, (site, n, res))
                    self.assertEqual((specs[0][3]["what"], specs[0][3]["n"]), (what, n), (site, n))
                _name, _what, _ok, deny_decision = next(s for s in self.SITES if s[0] == fourth)
                res, specs = getattr(self, fourth)()
                self.assertEqual((res["decision"], res.get("kind")), (deny_decision, "chain_break_denied"), (fourth, firsts, res))
                self.assertEqual(specs, [], fourth)
                self.assertEqual(len(self.counter_files()), 1, self.counter_files())      # one file for the session, not one per site

    # the rows floor and the root tag -------------------------------------------------------------------------------
    def test_r1_ca4_4_counter_file_behind_the_rows_is_floored(self):
        # the three fail-opens are in the ledger as gap rows; the counter file is then reset to 0 (deleted and rewritten behind them): the rows
        # still count, so the next call is the deny. A count that trusted the file alone would be 1 here and allow a 4th fail-open.
        for n in range(1, CAP + 1):
            res, specs = self.gate()
            self.assertEqual((res["decision"], specs[0][3]["n"]), ("allow", n))
            self.led.rows = L.pseudo_rows(self.led.rows, specs, NOW)
        path = L.failopen_counter_path("s1", self.root, self.env)
        self.assertTrue(os.path.isfile(path), path)
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"n": 0}))
        res, specs = self.gate()
        self.assertEqual((res["decision"], res.get("kind")), ("deny", "chain_break_denied"), res)
        self.assertEqual(specs, [])

    def test_r1_ca4_4_two_roots_with_one_session_id_keep_separate_budgets(self):
        # two projects open sessions with the same id: the 8-hex tag of the root keeps their counter files, and so their budgets, apart.
        other = os.path.join(self.tmp, "proj2")
        os.makedirs(os.path.join(other, ".laiath", ".claim-ledger"))
        p1, p2 = L.failopen_counter_path("s1", self.root, self.env), L.failopen_counter_path("s1", other, self.env)
        self.assertNotEqual(p1, p2)
        self.assertEqual(os.path.dirname(p1), os.path.dirname(p2))
        for n in range(1, CAP + 1):
            self.assertEqual((self.gate("s1")[0]["decision"]), "allow", n)
        self.assertEqual(self.gate("s1")[0]["decision"], "deny")                   # the first project spent its budget
        res, specs = self.gate("s1", root=other)                                   # the second project has all of its own
        self.assertEqual((res["decision"], specs[0][3]["n"]), ("allow", 1))
        self.assertEqual(len(self.counter_files()), 2, self.counter_files())

    # the S6 guard covers the counter folder in both key modes --------------------------------------------------------
    def test_r1_ca4_1_counter_folder_guarded_in_seal_key_override_mode(self):
        home = os.path.join(self.tmp, "home")
        os.makedirs(home)
        modes = (("override", self.env), ("default", {"HOME": home, "CLAIM_GATE_PROVE": self.env["CLAIM_GATE_PROVE"]}))
        for mode, env in modes:
            with self.subTest(mode=mode):
                counter = L.failopen_counter_path("s1", self.root, env)
                self.assertTrue(counter and counter.endswith(L.FAILOPEN_SUFFIX), counter)
                self.assertEqual(os.path.basename(os.path.dirname(counter)), L.SESSION_KEY_DIR)
                real = os.path.realpath(counter)                                    # the counter file sits inside a guarded directory of this mode
                self.assertTrue([1 for _r, g, d in I.protected(self.root, env) if d and real.startswith(g + os.sep)], (mode, real))
                for tool, field in (("Write", "file_path"), ("Edit", "file_path"), ("MultiEdit", "file_path")):
                    p = {"session_id": "s1", "cwd": self.root, "tool_name": tool, "tool_use_id": "tu1", "tool_input": {field: counter}}
                    led = Led()
                    res, specs = I.guard_decision(p, led.rows, F.fold(led.rows, NOW), NOW, self.root, None, env, None)
                    self.assertEqual((res["decision"], res["kind"]), ("deny", "guard_denied"), (mode, tool, res))
                    self.assertEqual(specs[0][3]["rule"], "seal_key", (mode, tool))
                    self.assertEqual(specs[0][3]["tool"], tool)

    # the same counter folder is guarded against Bash in both key modes ----------------------------------------
    def bash_modes(self):
        home = os.path.join(self.tmp, "home")
        os.makedirs(home, exist_ok=True)
        return (("override", self.env), ("default", {"HOME": home, "CLAIM_GATE_PROVE": self.env["CLAIM_GATE_PROVE"]}))

    def bash_guard(self, command, env):
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Bash", "tool_use_id": "tu1", "tool_input": {"command": command}}
        led = Led()
        return I.guard_decision(p, led.rows, F.fold(led.rows, NOW), NOW, self.root, None, env, None)

    def bash_forms(self, counter):
        return (
            ("rm", "rm -f %s" % counter),
            ("redirect", "echo 0 > %s" % counter),
            ("append", "echo 0 >> %s" % counter),
            ("mv", "mv %s %s.old" % (counter, os.path.join(self.tmp, "elsewhere"))),
            ("mv_folder", "mv %s %s" % (os.path.dirname(counter), os.path.join(self.tmp, "moved"))),
            ("cp", "cp %s %s" % (os.path.join(self.tmp, "zero"), counter)),
            ("tee", "echo 0 | tee %s" % counter),
            ("truncate", "truncate -s 0 %s" % counter),
            ("heredoc", "cat > %s <<EOF\n0\nEOF" % counter),
        )

    def interpreter_form(self, counter):
        """an interpreter that opens the counter for write is no explicit write form of the closed list (output redirect, tee, sed -i, cp, mv, rm, truncate, dd of=, touch, mkdir,
        install, rsync, ln, find -delete): it is allowed and recorded, zero false positive."""
        return "python3 -c \"open('%s','w').write('0')\"" % counter

    def test_r2_ca4r2_1_bash_forms_on_counter_folder_denied_in_override_mode(self):
        counter = L.failopen_counter_path("s1", self.root, self.env)
        self.assertTrue(counter and os.path.basename(os.path.dirname(counter)) == L.SESSION_KEY_DIR, counter)
        for form, command in self.bash_forms(counter):
            with self.subTest(form=form):
                res, specs = self.bash_guard(command, self.env)
                self.assertEqual((res["decision"], res["kind"]), ("deny", "guard_denied"), (form, res))
                self.assertEqual(specs[0][3]["rule"], "bash_marker", (form, specs[0][3]))
        v = I.bash_verdict("rm -f %s" % counter, self.root, self.root, self.env)         # one owner: the same verdict the guard reads
        self.assertFalse(v["ro"], v)
        self.assertTrue(v["marker"] and os.path.dirname(counter).strip("/").endswith(v["marker"].strip("/")), v)

    def test_r1_r1_1_an_interpreter_write_of_the_counter_is_allowed_in_both_key_modes(self):
        for mode, env in self.bash_modes():
            counter = L.failopen_counter_path("s1", self.root, env)
            with self.subTest(mode=mode):
                command = self.interpreter_form(counter)
                self.assertEqual(I.bash_verdict(command, self.root, self.root, env), {"marker": None, "ro": True})
                res, specs = self.bash_guard(command, env)
                self.assertEqual(res["decision"], "allow", (mode, res))

    def test_r2_ca4r2_2_bash_forms_denied_in_both_key_modes_and_reads_allowed(self):
        for mode, env in self.bash_modes():
            counter = L.failopen_counter_path("s1", self.root, env)
            self.assertTrue(counter and counter.endswith(L.FAILOPEN_SUFFIX), (mode, counter))
            for form, command in self.bash_forms(counter):
                with self.subTest(mode=mode, form=form):
                    res, specs = self.bash_guard(command, env)
                    self.assertEqual((res["decision"], res["kind"]), ("deny", "guard_denied"), (mode, form, res))
                    self.assertEqual(specs[0][3]["rule"], "bash_marker", (mode, form))
            with self.subTest(mode=mode, form="NotebookEdit"):                            # the fourth write tool of the path rule (`WRITE_FIELDS`)
                p = {"session_id": "s1", "cwd": self.root, "tool_name": "NotebookEdit", "tool_use_id": "tu1", "tool_input": {"notebook_path": counter}}
                led = Led()
                res, specs = I.guard_decision(p, led.rows, F.fold(led.rows, NOW), NOW, self.root, None, env, None)
                self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "seal_key"), (mode, res))
            with self.subTest(mode=mode, form="read"):                                    # a read of the count stays allowed: the guard denies writes, not looks
                res, specs = self.bash_guard("cat %s" % counter, env)
                self.assertEqual(res["decision"], "allow", (mode, res))
        custom = os.path.join(self.tmp, "keys2", "run.pem")                                 # an override key file whose name no schema marker holds is guarded like the write tools guard it
        env2 = {**self.env, L.KEY_FILE_ENV: custom}
        for command in ("rm -f %s" % custom, "echo x > %s" % custom, "rm -f %s" % os.path.join(os.path.dirname(custom), L.SESSION_KEY_DIR, "s1.x.failopen")):
            with self.subTest(command=command):
                res, specs = self.bash_guard(command, env2)
                self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "bash_marker"), (command, res))
        res, specs = self.bash_guard("rm -f %s" % self.keyfile, self.env)
        self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "bash_marker"), res)

    # the override-mode Bash guard reads the `..` and `./..` spellings of the key file and the counter folder as the path they name -----------
    def dotted(self, path, how):
        """`path` spelled with a `..` segment: `dd` goes up from its folder and back (`<dir>/../<dirname>/<name>`), `dotdd` does so through a `./..` segment, `sub` through a sub folder
        (`<dir>/sub/../<name>`), `up` and `dotup` through a folder beside it that the spelling leaves again (`<parent>/x/../<dirname>/<name>`, and with `./..`); the last two hold no
        literal prefix of the path, so only the lexical resolution of the `..` segment names it."""
        d, name = os.path.dirname(path), os.path.basename(path)
        pd, bd = os.path.dirname(d), os.path.basename(d)
        return {"dd": "%s/../%s/%s" % (d, bd, name), "dotdd": "%s/./../%s/%s" % (d, bd, name), "sub": "%s/sub/../%s" % (d, name),
                "up": "%s/x/../%s/%s" % (pd, bd, name), "dotup": "%s/x/./../%s/%s" % (pd, bd, name)}[how]

    DOTTED = ("dd", "dotdd", "sub", "up", "dotup")
    DEFAULT_MARKER = ".laiath/.claim-audit"

    def split_marker(self, counter, dot):
        """The default-mode counter path with the `..` segment between the two components of the schema marker (`<root>/.laiath/x/../.claim-audit/sessions/<name>`, with `./..` for `dot`): the
        spelling holds no literal `.laiath/.claim-audit`, so only the fold names it (every `dotted` spelling keeps the literal marker in its prefix, which the literal test reads without a fold)."""
        head, tail = counter.split("/" + self.DEFAULT_MARKER + "/", 1)
        return "%s/.laiath/x/%s../.claim-audit/%s" % (head, "./" if dot else "", tail)

    def test_rn1_rnca_2_bash_forms_include_dotdot_spellings_of_the_counter(self):
        # the ten write forms of `bash_forms` are built from each spelling too: every command holds the `..` segment (so a test cannot pass on a collapsed path) and is denied, and no
        # spelling is the literal path (the reviewer's repro `rm /x/run/../run/key` was allowed before ). Override mode: the five `dotted` spellings (the key file and the
        # `sessions` folder are named by the override markers, which no schema marker holds, so the fold decides every one). Default mode: the `dotted` spellings all keep the literal
        # marker `.laiath/.claim-audit` in their prefix and are denied with or without the fold, so they would prove nothing here; the two `split_marker` spellings hold no
        # literal marker and are denied only through the fold (a mutation of `_marker_in` that stops folding allows them).
        for mode, env in self.bash_modes():
            counter = L.failopen_counter_path("s1", self.root, env)
            spellings = [self.dotted(counter, how) for how in self.DOTTED] if mode == "override" else [self.split_marker(counter, dot) for dot in (False, True)]
            for spelled in spellings:
                self.assertNotEqual(spelled, counter)
                self.assertIn("/..", spelled)
                self.assertEqual(os.path.normpath(spelled), counter)
                if mode == "default":
                    self.assertNotIn(self.DEFAULT_MARKER, spelled)
                forms = self.bash_forms(spelled)
                self.assertEqual(len(forms), len(self.bash_forms(counter)))
                for form, command in forms:
                    with self.subTest(mode=mode, spelled=spelled, form=form):
                        self.assertIn("/..", command)
                        res, specs = self.bash_guard(command, env)
                        self.assertEqual((res["decision"], res["kind"]), ("deny", "guard_denied"), (mode, spelled, form, res))
                        self.assertEqual(specs[0][3]["rule"], "bash_marker", (mode, spelled, form))

    def test_rn1_rnca_3_dotdot_spellings_of_the_counter_are_denied_in_override_mode(self):
        counter = L.failopen_counter_path("s1", self.root, self.env)
        targets = (("counter", counter), ("keyfile", self.keyfile), ("counter_folder", os.path.dirname(counter)))
        for what, target in targets:
            for how in self.DOTTED:
                spelled = self.dotted(target, how)
                for form, command in self.bash_forms(spelled):
                    if what != "counter" and form not in ("rm", "redirect", "mv", "tee"):
                        continue
                    with self.subTest(what=what, how=how, form=form):
                        v = I.bash_verdict(command, self.root, self.root, self.env)
                        self.assertTrue(v["marker"] and not v["ro"], (command, v))
                        res, specs = self.bash_guard(command, self.env)
                        self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "bash_marker"), (command, res))
        # the reviewer's repro, on a made-up key file
        env = {L.KEY_FILE_ENV: "/x/run/key"}
        for command in ("rm /x/run/../run/key", "rm /x/run/./../run/key", "rm /x/run/sub/../key", "echo 0 > /x/run/sub/../sessions/s1.x.failopen"):
            with self.subTest(command=command):
                self.assertTrue(I.bash_verdict(command, "/p", "/p", env)["marker"], command)
        # not refused more than before: a read of a spelled counter, and a `..` spelling of an unrelated path, stay allowed
        for command in ("cat %s" % self.dotted(counter, "dd"), "ls %s/../other" % os.path.dirname(self.keyfile), "rm -f %s/sub/../note.txt" % self.tmp):
            with self.subTest(command=command):
                res, specs = self.bash_guard(command, self.env)
                self.assertEqual(res["decision"], "allow", (command, res))

    GLOBS = ("qmark", "star", "brace")
    GLOB_FORMS = ("rm", "redirect", "mv", "cp", "tee", "truncate")

    def glob_spelled(self, path, how, kind):
        """`path` spelled with a `..` segment (`dotted`) and its last component as a glob (`ke?`, `ke*`) or a comma brace group (`{key,zz}`)."""
        d, name = os.path.split(self.dotted(path, how))
        return "%s/%s" % (d, {"qmark": name[:-1] + "?", "star": name[:-2] + "*", "brace": "{%s,zz}" % name}[kind])

    # the `..` fold feeds the glob, brace, `cd` and `cwd` scans too, not only the literal test ------------------------------------------------
    def custom_key(self):
        """`(key_file, env)` of an override key file whose name no schema marker holds (`run.pem`; the default `seal.key` is a schema marker, which a glob or the name alone would catch), so only the
        override markers (`_override_markers`) name it."""
        kf = os.path.join(self.tmp, "pk", "run.pem")
        return kf, {**self.env, L.KEY_FILE_ENV: kf}

    def test_rn2_rn2ca_1_dotdot_glob_and_brace_spellings_are_denied_in_override_mode(self):
        keyfile, env = self.custom_key()
        counter = L.failopen_counter_path("s1", self.root, env)
        for what, target in (("keyfile", keyfile), ("counter_folder", os.path.dirname(counter)), ("counter", counter)):
            for how in self.DOTTED:
                for kind in self.GLOBS:
                    spelled = self.glob_spelled(target, how, kind)
                    self.assertIn("/..", spelled)
                    self.assertTrue(any(c in os.path.basename(spelled) for c in "?*{"), spelled)
                    forms = dict(self.bash_forms(spelled))
                    for form in self.GLOB_FORMS:
                        command = forms[form]
                        with self.subTest(what=what, how=how, kind=kind, form=form):
                            v = I.bash_verdict(command, self.root, self.root, env)
                            self.assertTrue(v["marker"] and not v["ro"], (command, v))
                            res, specs = self.bash_guard(command, env)
                            self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "bash_marker"), (command, res))
        # the reviewer's repros on a made-up key file, with the `..` built by a brace group too (`_fold_variants`: no single word of the command text holds the segment)
        env_x = {L.KEY_FILE_ENV: "/x/run/key"}
        for command in ("rm /x/run/sub/../ke?", "rm /x/run/sub/../{key,o}", "rm /x/run/./../run/ke?", "echo 0 > /x/run/sub/./../{key,o}", "rm /x/run/{sub/..,s/..}/key",
                        "rm /x/run/{sub/..,s/..}/ke?", "cd /x/run/sub/.. && rm key", "cd /x/run/.. && rm run/key", "pushd /x/run/sub/.. ; rm k*"):
            with self.subTest(command=command):
                v = I.bash_verdict(command, "/p", "/p", env_x)
                self.assertTrue(v["marker"] and not v["ro"], (command, v))
        v = I.bash_verdict("rm key", "/p", "/x/run/sub/..", env_x)                              # the payload `cwd` with a `..` segment reads as the folder it names
        self.assertTrue(v["marker"] and not v["ro"], v)
        # not refused more than before: a read through a glob or brace spelling (the verdict names the marker, the command stays read-only) and a glob or brace spelling of an unrelated path stay allowed
        for command in ("cat %s" % self.glob_spelled(keyfile, "sub", "qmark"), "cat %s" % self.glob_spelled(keyfile, "up", "brace"), "ls %s/../other*" % os.path.dirname(keyfile),
                        "rm -f %s/sub/../n?te.txt" % self.tmp, "rm -f %s/{a,b}/../n*" % self.tmp, "rm -f %s/{sub/..,s/..}/note.txt" % self.tmp):
            with self.subTest(command=command):
                res, specs = self.bash_guard(command, env)
                self.assertEqual(res["decision"], "allow", (command, res))

    def test_rn2_rn2ca_2_symlink_and_relative_dotdot_forms_are_the_accepted_limit(self):
        # accepted design limits (`_override_markers`, residual limit, and ): the fold is lexical and the cd and cwd scans do not cancel a leading `..`. Each pin states a
        # form the guard allows; a change that closes one must update the residual-limit text in `_claim_integrity.py` and in the design record, then this test.
        keyfile, env = self.custom_key()
        keydir, name = os.path.split(keyfile)
        os.makedirs(os.path.join(keydir, "sub"))
        link = os.path.join(self.tmp, "link")
        os.symlink(os.path.join(keydir, "sub"), link)
        symlinked = "rm -f %s/../%s" % (link, name)
        self.assertEqual(os.path.realpath(link + "/../" + name), keyfile)                  # the shell resolves the `..` after the link physically: this names the key file
        # the path scan now resolves the operand against the virtual working directory and the real path, so each of these explicit `rm` forms that really names the key file is a deny
        # (a limit that is closed: the old pin asserted allow)
        for what, command, cwd in (("symlink", symlinked, self.root), ("cd_relative", "cd %s/sub && rm -f ../%s" % (keydir, name), self.root),
                                   ("cwd_relative", "rm -f ../%s" % name, os.path.join(keydir, "sub"))):
            with self.subTest(what=what):
                self.assertTrue(I.bash_verdict(command, self.root, cwd, env)["marker"], command)
        res, specs = self.bash_guard(symlinked, env)
        self.assertEqual(res["decision"], "deny", res)
        for form, command in (("cd_parent", "cd %s/sub/.. && rm -f %s" % (keydir, name)), ("lexical_through_link", "rm -f %s/../%s" % (os.path.join(keydir, "x"), name))):
            with self.subTest(closed=form):                                                      # the neighbours of the limit stay denied
                self.assertTrue(I.bash_verdict(command, self.root, self.root, env)["marker"], command)
        doc = I._override_markers.__doc__.lower()
        for word in ("a path through a symlink (a symbolic link)", "a relative `..`", "payload `cwd`", "a shell variable assembled across assignments", "command substitution", "holds the whole folder path"):
            self.assertIn(word, doc)

    def test_rn1_rnca_3_variable_form_is_the_accepted_limit(self):
        # accepted design limit (`_override_markers`, residual limit): a spelling the shell builds at run time holds no marker in the command text, so it is not caught.
        # This pin states the limit: a change that closes it must update the residual-limit text in `_claim_integrity.py` and in the design record, then this test.
        counter = L.failopen_counter_path("s1", self.root, self.env)
        d, name = os.path.dirname(counter), os.path.basename(counter)
        top, rest = os.path.split(os.path.dirname(d))
        for form, command in (("variable", "a=%s; b=%s; rm -f $a/$b/%s/%s" % (top, rest, os.path.basename(d), name)),
                              ("substitution", "rm -f $(echo %s)/%s/%s/%s" % (top, rest, os.path.basename(d), name))):
            with self.subTest(form=form):
                self.assertIsNone(I.bash_verdict(command, self.root, self.root, self.env)["marker"], command)
                res, specs = self.bash_guard(command, self.env)
                self.assertEqual(res["decision"], "allow", (form, res))
        self.assertIn("residual limit", I._override_markers.__doc__.lower())
        whole = "d=%s; rm -f $d/%s" % (os.path.dirname(counter), os.path.basename(counter))      # a variable that holds the whole folder path is a variable operand too ( pinned a deny; allows it)
        self.assertIsNone(I.bash_verdict(whole, self.root, self.root, self.env)["marker"], whole)     # a variable operand names no path literally, so it is allowed and recorded
        res, specs = self.bash_guard(whole, self.env)
        self.assertEqual(res["decision"], "allow", res)

    # the docstrings that describe the ledger trust seam state the bound, not an unbounded allow ----------------------------
    def test_r2_ca4r2_4_docstrings_state_the_failopen_bound(self):
        for what, doc in (("_claim_pass_gate", PG.__doc__), ("ledger_trust", L.ledger_trust.__doc__)):
            with self.subTest(what=what):
                self.assertIn("chain_break_failopen_max", doc)
                self.assertIn("then", doc.split("chain_break_failopen_max", 1)[1][:80])
                self.assertNotIn("hash-chain break allows", doc)
                self.assertNotIn("the gate allows and writes no refusal", doc)

    # the deny text names only a way out the guards allow ----------------------------------------------------------------
    def test_r1_ca4_2_denied_text_names_only_a_way_out_the_guards_allow(self):
        text = "\n".join(S.schema()["deny_text"]["chain_break_denied"])
        self.assertIn("start a new session", text)
        self.assertNotIn("restore or remove", text)                                # the S6 guard denies an agent edit of the ledger file
        self.assertNotIn("remove the ledger", text)
        self.assertIn("agent edit of it is denied", text)
        self.check_site("gate")                                                    # the rendered deny of a live call carries the same sentences
        res, specs = self.gate()
        self.assertIn("start a new session", res["text"])
        self.assertNotIn("restore or remove", res["text"])


# ---- N4, N9, N13 ------------------------------------------------------------------------------------------------------------
class TestRoutedItems(unittest.TestCase):
    def test_n4_oversize_transcript_leaves_one_gap(self):
        with tempfile.TemporaryDirectory() as td:
            sub = os.path.join(td, "subagents")
            os.makedirs(sub)
            path = os.path.join(sub, "agent-a9.jsonl")
            with open(path, "w") as f:
                f.write(json.dumps({"type": "user", "message": {"role": "user", "content": "x"}}) + "\n")
                f.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "y" * 2000}}) + "\n")
            led = Led().pending("c1", T0, MAIN)
            fold = F.fold(led.rows, T0 + 5000)
            hdr = (["c1"], 1, {"c1": 1})
            patches = (mock.patch.object(REC, "TRANSCRIPT_MAX_BYTES", 100), mock.patch.object(REC, "transcript_facts", lambda p: ("fake prompt", "m")),
                       mock.patch("_claim_render.parse_reviewer_header", lambda prompt: hdr), mock.patch.object(L, "_meta_type", lambda p: REC.REVIEWER))
            for pt in patches:
                pt.start()
                self.addCleanup(pt.stop)
            specs = L.reconcile(td, "s1", fold, T0 + 5000, led.rows, sub)
            gaps = [s for s in specs if s[0] == "hook_gap"]
            self.assertEqual([g[3] for g in gaps], [{"kind": "hold_not_judged", "what": "transcript_oversize"}])
            # once per session: the gap row is in the ledger, a second run adds none
            rows2 = L.pseudo_rows(led.rows, specs, T0 + 5000)
            specs2 = L.reconcile(td, "s1", F.fold(rows2, T0 + 5001), T0 + 5001, rows2, sub)
            self.assertEqual([s for s in specs2 if s[0] == "hook_gap"], [])

    HOOKS = ("claim-author-hold.py", "claim-dispatch-gate.py", "claim-integrity-guard.py", "claim-main-stop.py", "claim-pass-gate.py",
             "claim-step-gate.py", "claim-verdict-recorder.py", "claim-write-observer.py")

    def test_n9_helper_import_failure_leaves_a_gap_line(self):
        with tempfile.TemporaryDirectory() as td:
            hooks = os.path.join(td, "hooks")
            shutil.copytree(HOOKS_DIR, hooks, ignore=shutil.ignore_patterns("tests", "__pycache__"))
            with open(os.path.join(hooks, "_hook_errors.py"), "w") as f:
                f.write("raise ImportError('planted failure of the helper')\n")
            for fname in self.HOOKS:
                name = fname[:-3]
                with self.subTest(hook=name):
                    root = os.path.join(td, "proj-" + name)
                    os.makedirs(os.path.join(root, ".laiath"))
                    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
                    env.update({"CLAUDE_PROJECT_DIR": root, "HOME": td, L.KEY_FILE_ENV: os.path.join(td, "keys", "seal.key")})
                    payload = json.dumps({"session_id": "s1", "cwd": root, "tool_name": "Agent", "tool_input": {}})
                    out = subprocess.run([sys.executable, os.path.join(hooks, fname)], input=payload.encode(), env=env,
                                         capture_output=True, timeout=60)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn(b"HOOK-ERROR", out.stdout)
                    path = os.path.join(root, ".laiath", ".claim-ledger", "gaps.jsonl")
                    self.assertTrue(os.path.exists(path), name)
                    with open(path) as f:
                        lines = [json.loads(ln) for ln in f if ln.strip()]
                    self.assertEqual(len(lines), 1, lines)
                    self.assertEqual((lines[0]["kind"], lines[0]["session"]), ("hold_not_judged", "s1"))
                    self.assertEqual(lines[0]["what"], name.replace("-", "_") + "_helper_import")

    def test_n13_project_root_walks_the_real_path_of_a_symlinked_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            td = os.path.realpath(td)
            proj = os.path.join(td, "a", "proj")
            os.makedirs(os.path.join(proj, ".laiath"))
            os.makedirs(os.path.join(proj, "sub", "deep"))
            os.makedirs(os.path.join(td, "b"))
            link = os.path.join(td, "b", "lnk")
            os.symlink(os.path.join(proj, "sub", "deep"), link)
            env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertEqual(L.project_root(link), proj)
                self.assertEqual(L.project_root(os.path.join(proj, "sub")), proj)
            with mock.patch.dict(os.environ, {**env, "CLAUDE_PROJECT_DIR": os.path.join(td, "b", "..", "a", "proj")}, clear=True):
                self.assertEqual(L.project_root(link), proj)                       # the override is a real path too


# ---- on the live path (this file's covers name every claim hook the test runs) --------------------------------
class TestLiveHandbackAfterASeatlessDispatch(_HoldCase):
    def run_other(self, name, payload):
        """Another claim hook of the same project, run as the harness runs it (`python -I -S`, the payload on stdin)."""
        e = self.env()
        e.pop("CLAIM_GATE_PROVE", None)
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, name)], input=json.dumps(payload).encode(),
                           capture_output=True, env=e, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def test_r2_sfixclaim_1_live_a_seatless_subagent_dispatch_then_a_delivered_handback_goes_to_main_with_no_block(self):
        """ + [T4] on the live path: the author calls `claim-dispatch-gate.py` with a registration batch (`subagent:Agent`
        rewrites `updatedInput` in-flight and opens no round until the first reviewer seat; the real observer logs `child_launched`),
        the dispatcher launches no reviewer, and the author delivers its SubagentHandback. The real hold hands the claim to main at once
        (`idle-after-report`): no block text, no `hold_block` row, the claim ORPHANED never-dispatched, which main can re-audit."""
        batch = [{"label": "cache-bounded", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
                  "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}]
        call = {"session_id": "s1", "tool_use_id": "toolu_D1", "tool_name": "Agent", "agent_id": "a1", "cwd": self.root,
                "hook_event_name": "PreToolUse", "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps(batch)}}
        out = json.loads(self.run_other("claim-dispatch-gate.py", call))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertIn("CLAIM-BLOCKS:", out["hookSpecificOutput"]["updatedInput"]["prompt"])
        self.assertEqual(self.run_other("claim-write-observer.py", call), "")
        self.assertNotIn("dispatched", self.kinds())
        self.assertIn("child_launched", self.kinds())
        self.assertEqual(F.fold(self.rows(), time.time()).claims["c1"].state, "REGISTERED")
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=self.transcript(ret()))), "")
        self.assertNotIn("hold_block", self.kinds())
        handed = [r for r in self.rows() if r["kind"] == "handed_to_main"]
        self.assertEqual([r["data"].get("cause") for r in handed], ["idle-after-report"])
        c = F.fold(self.rows(), time.time()).claims["c1"]
        self.assertEqual((c.state, c.cause), ("ORPHANED", "never-dispatched"))
        self.assertTrue(F.Fold.reaudit_open(c))


if __name__ == "__main__":
    unittest.main()
