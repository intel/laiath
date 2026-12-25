#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Baseline fix pass B3 (slices S6 and S7, review round 4, groups I, J and K): one test per row that fails with its fix reverted (`revert-proof.py` cases in the B3 report).
  R4-K-1  `_sed_ro` reads EVERY argument: GNU sed permutes options, so `sed -n 1p f -i` rewrites the file and is not read-only
  R4-K-2  the payload `cwd` is read as a `cd` before the command: `rm s1.jsonl` run in the ledger directory names a marker
  R4-K-3  the launch reader trusts an inert program the way the read-only side does (a bare name or a system directory), never `./cat`
  R4-K-4  a scan cap (200 launches of W1, 200 transcripts of W2) makes the integrity audit incomplete (exit 3), never a clean one
  R3-A-4  a Write or Edit of a `settings*.json` file of `.claude/` is a guard hit by its path (rule `settings_file`)
  R3-B-2  the write rules compare without regard to case, as the Bash reader does
  R4-I-1  the one-time supplement deny is keyed by (type, prompt sha): a claim that changes state between the deny and the re-dispatch makes no second deny
  R4-I-2  `s7_false_denies` is a promotion criterion of S7 (DR-B-19)
  R4-I-3  `supplement-check`: an unlistable transcript directory is `unverified` with a `listing_error`, not an empty one
  R4-I-4  the `events` counter folds forged kinds into KEY_CAP keys and `other`
  R4-J-2  every `bad_header` branch of the header parser is reached by a test (bracketed unquoted list and the others)

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_b3_s6_s7_fixes.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_b3_s6_s7_fixes.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_pass_gate as PG  # noqa: E402
import _claim_schema as S  # noqa: E402
import claim_funnel as CF  # noqa: E402
import test_claim_integrity_decision as ID  # noqa: E402
import test_claim_integrity_funnel as IF  # noqa: E402
import test_claim_pass_gate_decision as PD  # noqa: E402
import test_claim_pass_gate_funnel as PF  # noqa: E402

LEDGER_FILE = ".laiath/.claim-ledger/s1.jsonl"


class Marker(ID.Base):
    def marker(self, cmd, cwd=None):
        return I.bash_verdict(cmd, self.root, cwd or self.root, self.env)

    def bash(self, cmd, cwd=None):
        p = self.payload("Bash", command=cmd)
        if cwd is not None:
            p["cwd"] = cwd
        return p


class TestSedReadsEveryArgument(Marker):
    def test_r4_k_1_a_sed_option_after_the_script_or_the_file_is_not_read_only(self):
        # GNU sed permutes its options, so `-i` after the script and the file still writes the file: an explicit `sed -i` that names the ledger is a deny
        for cmd in ("sed -n 1p %s -i", "sed -n 1p %s --in-place", "sed -n 1p %s -s -i.bak", "sed 1p -i %s",
                    "sed -n 1p %s -ni", "sed -n 1p %s --follow-symlinks -i",
                    "sed -n 1p %s -i -n", "sed -n 1p %s --in-place=.bak", "sed -n -i 1p %s", "sed -n 1p %s -E -i"):
            m = self.marker(cmd % LEDGER_FILE)
            self.assertEqual((m["marker"], m["ro"]), (".claim-ledger", False), cmd)
            self.assertEqual(self.kind(cmd % LEDGER_FILE), "marker", cmd)

    def test_r1_r1_1_a_sed_that_writes_through_a_script_or_a_read_option_is_no_explicit_write_form(self):
        # `-e 'w out'`, `-z`, `-f script` write another file or nothing: allowed (zero false positive), recorded in the fix report
        for cmd in ("sed -n 1p %s -e 'w out'", "sed -n 1p %s -z", "sed -n 1p %s --expression=w", "sed -n 1p %s -f script.sed"):
            m = self.marker(cmd % LEDGER_FILE)
            self.assertEqual((m["marker"], m["ro"]), (None, True), cmd)
            self.assertEqual(self.kind(cmd % LEDGER_FILE), "none", cmd)

    def kind(self, cmd):
        return I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"]

    def test_r4_k_1_the_plain_print_forms_stay_read_only(self):
        for cmd in ("sed -n 1,5p %s", "sed -n '/x/p' %s", "sed -n 1p %s -n", "sed -n 1p %s -E", "sed -n -E 1p %s",
                    "sed -n 1p -- %s", "sed -n 1p %s --quiet", "sed --silent -r 1p %s"):
            m = self.marker(cmd % LEDGER_FILE)
            self.assertEqual((m["marker"], m["ro"]), (None, True), cmd)
            self.assertEqual(self.kind(cmd % LEDGER_FILE), "none", cmd)

    def test_r4_k_1_after_a_double_dash_a_word_that_starts_with_a_dash_is_a_file(self):
        m = self.marker("sed -n 1p -- %s -i" % LEDGER_FILE)
        self.assertEqual((m["marker"], m["ro"]), (None, True))                      # a `-i` after `--` is a file name, no write form
        self.assertTrue(I._sed_ro(["sed", "-n", "--", "1p", "-i"]))
        self.assertFalse(I._sed_ro(["sed", "-n", "1p", "f", "-i"]))
        self.assertFalse(I._sed_ro(["sed", "-n"]))                                  # no script
        self.assertFalse(I._sed_ro(["sed", "-n", "w x", "f"]))


class TestCwdIsACd(Marker):
    def test_r4_k_2_a_command_run_in_the_ledger_directory_names_the_marker(self):
        for cmd in ("rm s1.jsonl", "truncate -s0 s1.jsonl", "echo x > s1.jsonl", "mv s1.jsonl /dev/null"):
            m = self.marker(cmd, self.ledger)
            self.assertEqual(m["marker"], ".claim-ledger", cmd)
            self.assertFalse(m["ro"], cmd)
        self.assertEqual(self.marker("ls", self.ledger), {"marker": None, "ro": True})       # R1-R1-1: a command with no explicit write form names nothing
        self.assertEqual(self.kind_at("rm s1.jsonl", self.ledger), "marker")
        self.assertEqual(self.kind_at("ls", self.ledger), "none")                    # a read-only command in the ledger directory is allowed
        self.assertEqual(self.kind_at("cat s1.jsonl", self.ledger), "none")
        sub = os.path.join(self.ledger, "x")
        os.makedirs(sub)
        self.assertEqual(self.marker("rm y", sub)["marker"], ".claim-ledger")        # below it too

    def kind_at(self, cmd, cwd):
        return I.static_verdict(self.bash(cmd, cwd), self.root, self.env)["kind"]

    def test_r4_k_2_the_key_directory_and_the_parent_of_a_multi_component_name(self):
        self.assertEqual(self.marker("rm key.bin", self.keydir)["marker"], ".laiath/.claim-audit")
        self.assertEqual(self.marker("rm .claim-audit/k.bin", os.path.join(self.root, ".laiath"))["marker"], ".laiath/.claim-audit")
        os.makedirs(os.path.join(self.root, ".claude"), exist_ok=True)
        self.assertIsNone(self.marker("rm .claim-audit/k.bin", os.path.join(self.root, ".claude"))["marker"])     # a folder of the same name outside `.laiath` is not the key directory
        self.assertEqual(self.kind_at("rm .claim-audit/k.bin", os.path.join(self.root, ".laiath")), "marker")

    def test_r4_k_2_a_cwd_that_is_no_protected_place_adds_no_marker(self):
        os.makedirs(os.path.join(self.root, "src"), exist_ok=True)
        os.makedirs(os.path.join(self.root, ".claude"), exist_ok=True)
        for cwd in (os.path.join(self.root, "src"), self.root, os.path.join(self.root, ".claude"), os.path.join(self.root, ".laiath"), self.ledger + "-old", "rel/dir",
                    "", None, 5, "/nonexistent/x", "a\0b", "/" + "x" * 5000):
            m = self.marker("rm s1.jsonl other.txt", cwd)
            self.assertIsNone(m["marker"], cwd)
        self.assertIsNone(self.marker("rm other", os.path.join(self.root, ".claude"))["marker"])        # the parent of the key directory, a command that does not name it

    def test_r4_k_2_the_hook_decision_denies_it_and_every_hook_gets_the_cwd(self):
        led = ID.with_standing()
        p = self.bash("rm s1.jsonl", self.ledger)
        res, specs = self.guard(p, led, apply=False)
        data = self.assertDenied(res, specs, "Bash", "bash_marker")
        self.assertEqual(data["rule"], "bash_marker")


class TestCwdMarkerBoundaries(Marker):
    """Boundaries of `_cwd_marker` and `settings_dirs` the mutation run showed untested (B3 mutation survivors)."""
    def cm(self, cwd, text="rm y", markers=("x/y",)):
        return I._cwd_marker(cwd, text, list(markers), I._Budget(I.SCAN_BUDGET), self.root, self.env)

    def test_settings_dirs_has_each_directory_once(self):
        self.assertEqual(len(I.settings_dirs(self.root, {"HOME": self.root})), 1)
        self.assertEqual(len(I.settings_dirs(self.root, {"HOME": self.home})), 2)

    def test_a_cwd_of_exactly_the_longest_path_is_read_and_a_longer_one_is_not(self):
        s = "/x"
        while len(s) + 100 <= I.PATH_MAX - 94:
            s = "/" + "a" * 99 + s
        s = "/" + "a" * (I.PATH_MAX - len(s) - 1) + s
        self.assertEqual(len(s), I.PATH_MAX)
        self.assertEqual(self.cm(s), "x/y")
        self.assertIsNone(self.cm("/a" + s))

    def test_the_real_form_of_a_cwd_that_is_a_link_is_read(self):
        real = os.path.join(self.root, "real", "x")
        os.makedirs(real)
        link = os.path.join(self.root, "lnk")
        os.symlink(real, link)
        self.assertEqual(self.cm(link), "x/y")

    def test_a_cwd_with_exactly_the_leading_components_and_a_name_at_the_text_start(self):
        self.assertEqual(self.cm("/x"), "x/y")
        self.assertEqual(self.cm("/x", text="y"), "x/y")
        self.assertIsNone(self.cm("/x", text="z"))


class TestInertIsTrustedByLocation(Marker):
    def test_r4_k_3_a_program_that_is_only_named_like_an_inert_one_launches(self):
        for cmd in ("./cat --agent kernel-design-impl", "/tmp/x/echo --agent kernel-design-impl", "scripts/test --agent kernel-implement",
                    "../grep --agent kernel-implement", "./git commit --agent kernel-implement"):
            self.assertIn(I.launch_type(cmd)[0], (ID.TYP, ID.OTHER_TYP), cmd)
        for cmd in ("cat --agent kernel-design-impl", "/usr/bin/echo --agent kernel-design-impl", "/bin/grep --agent kernel-implement",
                    "git commit -m 'x --agent kernel-implement'"):
            self.assertIsNone(I.launch_type(cmd)[0], cmd)

    def test_r4_k_3_the_decision_denies_the_untrusted_launch(self):
        led = ID.with_standing()
        cmd = "./cat --agent kernel-design-impl"
        res, specs = self.guard(self.payload("Bash", command=cmd), led, apply=False)
        self.assertDenied(res, specs, "Bash", "child_launch", ID.TYP)
        self.assertUntouchedCmd(led, "cat --agent kernel-design-impl")

    def assertUntouchedCmd(self, led, cmd):
        self.assertUntouched(*self.guard(self.payload("Bash", command=cmd), led, apply=False))


class TestSettingsFilesAndCase(Marker):
    """R3-A-4 and R3-B-2: closed in code (DR-B-21, DR-B-22); the pinned pass-3 tests were turned into these checks in `test_claim_integrity_round3.py`."""

    def test_r3_a_4_the_decision_denies_a_write_of_a_settings_file_with_its_own_rule(self):
        led = ID.with_standing()
        for base in (self.root, self.home):
            for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                path = os.path.join(base, ".claude", "settings.local.json")
                p = self.payload(tool, **{I.WRITE_FIELDS[tool]: path})
                res, specs = self.guard(p, led, apply=False)
                self.assertDenied(res, specs, tool, "settings_file", os.path.realpath(path))

    def test_r3_a_4_a_symlink_to_a_settings_file_is_followed(self):
        os.makedirs(os.path.join(self.root, ".claude"), exist_ok=True)
        real = os.path.join(self.root, ".claude", "settings.json")
        link = os.path.join(self.root, "src-link.json")
        open(real, "w").close()
        os.symlink(real, link)
        self.assertEqual(I.path_state(link, self.root, self.root, self.env), ("hit", "settings_file"))
        self.assertEqual(I.path_state("settings.json", os.path.join(self.root, ".claude"), self.root, self.env), ("hit", "settings_file"))

    def test_r3_a_4_the_guard_rule_is_listed_in_the_schema_and_the_deny_text_names_it(self):
        self.assertIn("settings_file", S.schema()["guard_rules"])
        self.assertIn("settings file", S.schema()["deny_text"]["guard_denied"][0])
        self.assertEqual(I.settings_dirs(self.root, self.env), [os.path.realpath(os.path.join(self.root, ".claude")),
                                                                os.path.realpath(os.path.join(self.home, ".claude"))])
        self.assertEqual(I.settings_dirs(None, {"HOME": self.home}), [os.path.realpath(os.path.join(self.home, ".claude"))])
        self.assertEqual(I.settings_dirs(5, {"HOME": 5}), [])

    def test_r3_b_2_a_differently_cased_spelling_of_a_protected_path_is_the_same_path(self):
        led = ID.with_standing()
        for path in (os.path.join(self.root, ".LAIATH", ".Claim-Gates-Off"), os.path.join(self.root, ".laiath", ".CLAIM-LEDGER", "s1.jsonl"),
                     os.path.join(self.root, ".LAIATH", ".Claim-Audit", "seal.key")):
            res, specs = self.guard(self.payload("Write", file_path=path), led, apply=False)
            self.assertEqual(res["decision"], "deny", path)
        for path in (os.path.join(self.root, ".laiath", ".claim-gates-off-x"), os.path.join(self.root, "SRC", "a.py")):
            self.assertUntouched(*self.guard(self.payload("Write", file_path=path), led, apply=False))


    def test_r3_b_2_an_upper_case_letter_in_the_project_or_home_path_does_not_hide_a_protected_path(self):
        root, home = os.path.join(self.tmp, "ProjUP"), os.path.join(self.tmp, "HomeUP")
        for d in (os.path.join(root, ".laiath", ".claim-ledger"), os.path.join(root, ".laiath", ".claim-audit"), os.path.join(root, ".claude"), os.path.join(home, ".claude")):
            os.makedirs(d)
        env = dict(self.env, HOME=home)
        for path, rule in ((root + "/.laiath/.claim-gates-off", "kill_switch_file"), (root + "/.laiath/.claim-ledger/s1.jsonl", "ledger_path"),
                           (root + "/.claude/settings.json", "settings_file"), (root + "/.laiath/.claim-audit/seal.key", "seal_key"),
                           (home + "/.claude/settings.local.json", "settings_file"), (root.upper() + "/.LAIATH/.CLAIM-GATES-OFF", "kill_switch_file")):
            self.assertEqual(I.path_state(path, root, root, env), ("hit", rule), path)
        self.assertEqual(I.path_state(root + "/src/a.py", root, root, env), ("none", None))


class TestIntegrityScanCaps(IF.Case):
    def test_r4_k_4_a_w1_scan_cut_at_the_launch_cap_is_an_incomplete_audit(self):
        self.declare()
        for i in range(CF.CHILD_ROWS_CAP + 5):
            self.add("child_launched", None, IF.T0 + 1 + i, {"tool": "Bash", "child_type": "implement"})
        rc, out, _ = self.cli()
        self.assertTrue(out["w1"]["capped"])
        self.assertEqual((rc, out["incomplete"], out["problems"]), (3, True, 0))

    def test_r4_k_4_a_w2_scan_cut_at_the_transcript_cap_is_an_incomplete_audit(self):
        self.declare()
        sub = os.path.join(self.home, "sub")
        os.makedirs(sub)
        for i in range(CF.SUBAGENT_FILES + 3):
            open(os.path.join(sub, "agent-a%d.jsonl" % i), "w").close()
            with open(os.path.join(sub, "agent-a%d.meta.json" % i), "w") as f:
                json.dump({"agentType": "implement"}, f)
        rc, out, _ = self.cli("--subagents-dir", sub)
        self.assertTrue(any(v.get("capped") is True for v in out["w2"].values()), out["w2"])
        self.assertEqual((rc, out["incomplete"]), (3, True))

    def test_r4_k_4_below_the_caps_the_audit_is_complete_and_a_chain_problem_still_wins(self):
        self.declare()
        for i in range(3):
            self.add("child_launched", None, IF.T0 + 1 + i, {"tool": "Bash", "child_type": "implement"})
        rc, out, _ = self.cli()
        self.assertEqual((rc, out["incomplete"], out["w1"]["capped"]), (0, False, False))


class TestOneTimeDenyKey(unittest.TestCase):
    def test_r4_i_1_a_claim_that_changes_state_between_the_deny_and_the_redispatch_makes_no_second_deny(self):
        led = PD.passed(PD.Led())
        led.registered("c2", PD.T0 + 5, PD.OWNER, downstream=PD.TYP)
        prompt = "claim_ids: c1,c2\nwork"
        res1, specs1 = PD.gate(led, prompt=prompt)
        self.assertEqual(res1["kind"], "supplement_fallback")
        led.add("dispatched", "c2", PD.NOW + 1, PD.OWNER, round=1)
        led.verdicts("c2", PD.NOW + 2, ["REFUTE", "REFUTE"], 2, PD.OWNER)                    # the NOT VERIFIED line of c2 now reads another state
        res2, specs2 = PD.gate(led, prompt=prompt, now=PD.NOW + 20)
        first = [s for s in specs1 if s[0] == "supplement_fallback"][0][3]
        second = [s for s in specs2 if s[0] == "supplement_fallback"][0][3]
        self.assertNotEqual(first["block_sha"], second["block_sha"])                        # the premise: the block moved with the claim state
        self.assertEqual((res2["decision"], second["outcome"]), ("allow", "allowed_without"))
        self.assertEqual(first["prompt_sha"], second["prompt_sha"])

    def test_r4_i_1_another_prompt_or_another_type_is_denied_once_too(self):
        led = PD.passed(PD.Led())
        self.assertEqual(PD.gate(led, prompt="claim_ids: c1\nwork")[0]["kind"], "supplement_fallback")
        self.assertEqual(PD.gate(led, prompt="claim_ids: c1\nother work", agent_id="a2")[0]["kind"], "supplement_fallback")   # another author (R1-rework-7)
        self.assertEqual(PD.gate(led, prompt="claim_ids: c1\nother work")[0]["decision"], "allow")   # the same owner, ids and block: a re-worded retry
        self.assertEqual(PD.gate(led, prompt="claim_ids: c1\nwork")[0]["decision"], "allow")
        self.assertEqual(PG.prompt_sha("a\r\nb  \n"), PG.prompt_sha("a\nb\n"))                  # the comparison form: line endings and trailing spaces do not count


class TestS7FalseDeniesCriterion(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def test_r4_i_2_a_false_deny_fails_the_s7_criterion_and_none_passes_it(self):
        self.assertEqual(S.schema()["promotion"]["s7_false_denies_max"], 0)
        self.assertEqual(CF.CRITERIA["s7_false_denies"], ("s7_false_denies_max", "max", "S7"))
        m = CF.compute(self.root, now=100_000, slice_id="S7")
        self.assertEqual(m["s7_false_denies"], 0)
        self.assertIs(CF.meets(m, "S7")["s7_false_denies"], False)                          # no window yet: no criterion is met on too little data
        m["window"] = dict(m["window"], claims=1000, sessions=1000)
        self.assertIs(CF.meets(m, "S7")["s7_false_denies"], True)
        PF.pass_claim(self.root, "a", "c1", 0)
        PF.denied(self.root, "a", 50, "no_standing", ["c1"])                                 # c1 had standing: a wrong deny
        m = CF.compute(self.root, now=100_000, slice_id="S7")
        m["window"] = dict(m["window"], claims=1000, sessions=1000)
        self.assertEqual(m["s7_false_denies"], 1)
        self.assertIs(CF.meets(m, "S7")["s7_false_denies"], False)
        self.assertEqual(CF.meets(m, "S1")["s7_false_denies"], CF.NA)                        # an earlier slice does not judge a later one's criterion

    def test_r4_i_2_the_schema_threshold_is_read(self):
        m = CF.compute(self.root, now=100_000, slice_id="S7")
        m["s7_false_denies"] = 1
        m["window"] = dict(m["window"], claims=1000, sessions=1000)
        sch = S.schema()
        old = sch["promotion"]["s7_false_denies_max"]
        sch["promotion"]["s7_false_denies_max"] = 1
        try:
            self.assertIs(CF.meets(m, "S7")["s7_false_denies"], True)
        finally:
            sch["promotion"]["s7_false_denies_max"] = old


class TestSupplementCheckListing(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.sub = os.path.join(self.root, "subagents")
        os.makedirs(self.sub)
        PF.pass_claim(self.root, "s1", "c1")
        rows, _ = L.read_rows(self.root, "s1")
        self.block = PF.R.supplement_block([PF.F.fold(rows, 1000).dossier("c1")])[0]
        self.sha = PG.block_sha(self.block)

    def run_cli(self, *args):
        r = subprocess.run([sys.executable, "-I", PF.FUNNEL, "supplement-check", *args], capture_output=True, timeout=60)
        return r.returncode, r.stdout.decode(), r.stderr.decode()

    def test_r4_i_3_an_explicit_directory_that_cannot_be_listed_is_unverified_with_a_listing_error(self):
        PF.injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        for name, make in (("missing", lambda p: None), ("a file", lambda p: open(p, "w").close())):
            bad = os.path.join(self.root, "nosuch-" + name.replace(" ", "-"))
            make(bad)
            code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", bad)
            res = json.loads(out)
            self.assertEqual((code, [x["result"] for x in res["rows"]], res["unverified"]), (1, ["unverified"], 1), name)
            self.assertIn(res["listing_error"], ("FileNotFoundError", "NotADirectoryError"), name)

    def test_r4_i_3_an_unlistable_explicit_directory_fails_the_command_even_with_no_supplement_row(self):
        for bad in (os.path.join(self.root, "nosuch"), os.path.join(self.root, ".laiath")):          # missing, and a directory that holds no transcripts is fine below
            if os.path.basename(bad) == ".laiath":
                bad = os.path.join(self.root, "a-file")
                open(bad, "w").close()
            code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", bad)
            res = json.loads(out)
            self.assertEqual((code, res["rows"], res["unverified"]), (1, [], 0), bad)
            self.assertIn(res["listing_error"], ("FileNotFoundError", "NotADirectoryError"), bad)

    def test_r4_i_3_only_a_missing_default_directory_is_an_empty_one(self):
        PF.injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        with tempfile.TemporaryDirectory() as home:
            old = os.environ.get("HOME")
            os.environ["HOME"] = home
            try:
                res = CF.supplement_check(self.root, "s1")
            finally:
                if old is None:
                    del os.environ["HOME"]
                else:
                    os.environ["HOME"] = old
        self.assertEqual(([x["result"] for x in res["rows"]], res["listing_error"]), (["no_transcript"], None))

    def test_r4_i_3_a_listable_directory_has_no_listing_error(self):
        PF.injected(self.root, "s1", 50, "updated_input", sha=self.sha, chars=len(self.block))
        code, out, _ = self.run_cli("--session", "s1", "--root", self.root, "--subagents-dir", self.sub)
        self.assertEqual((code, json.loads(out)["listing_error"]), (0, None))


class TestEventsAreBounded(unittest.TestCase):
    def test_r4_i_4_forged_kinds_share_key_cap_keys_and_other(self):
        n = CF.KEY_CAP + 40
        rows = [{"kind": f"forged{i}", "at": float(i + 1), "claim_id": None, "owner": "f:main", "data": {}} for i in range(n)]
        rows.append({"kind": "declared", "at": float(n + 1), "claim_id": "c1", "owner": "f:a1", "data": {"claim_kind": "other", "text": "t"}})
        old = (CF.L.read_rows, CF.os.path.isdir, CF.os.listdir)
        CF.L.read_rows = lambda root, session: (rows, [])
        CF.os.path.isdir = lambda p: True
        CF.os.listdir = lambda p: ["f.jsonl"]
        try:
            m = CF.compute("/x", None, 10 ** 6, "S7")
        finally:
            CF.L.read_rows, CF.os.path.isdir, CF.os.listdir = old
        ev = m["events"]
        foreign = {k: v for k, v in ev.items() if k.startswith("forged") or k == CF.KEY_OTHER}
        self.assertLessEqual(len(foreign), CF.KEY_CAP + 1)
        self.assertEqual(sum(foreign.values()), n)
        self.assertEqual(ev["declared"], 1)                                                  # a kind the schema knows keeps its own key


class TestHeaderParserBranches(unittest.TestCase):
    BAD = ("claim_ids: [c1]", "claim_ids: [c1, c2]", "claim_ids: [c1,\"c2\"]", "claim_ids: [", "claim_ids: [\"c1\"", "claim_ids: [1, 2]", "claim_ids: [\"a\", 1]",
           "claim_ids: {\"a\": 1}".replace("{", "[").replace("}", "]"), "claim_ids: " + "[" * 400 + "]" * 400, "claim_ids: c1,,c2", "claim_ids: c1, ", "claim_ids: ,",
           "claim_ids: c 1", "claim_ids: " + "x" * 81, "claim_ids: " + ",".join("c%d" % i for i in range(S.const("cite_cap") + 1)), "claim_ids:")

    def test_r4_j_2_every_bad_header_shape_is_a_bad_header_never_an_error(self):
        for text in self.BAD:
            ids, problem = S.parse_claim_ids_header(text + "\nwork")
            self.assertEqual((ids, problem), ([], "bad_header"), text)

    def test_r4_j_2_the_decision_denies_each_one_as_bad_header(self):
        led = PD.passed(PD.Led())
        for text in self.BAD:
            res, specs = PD.gate(led, apply=False, prompt=text + "\nwork")
            self.assertEqual((res["decision"], res["kind"]), ("deny", "pass_denied"), text)
            self.assertEqual(specs[0][3]["why"], "bad_header", text)

    def test_r4_j_2_the_good_forms_still_parse(self):
        for text, want in (("claim_ids: c1", ["c1"]), ("claim_ids: c1,c2", ["c1", "c2"]), ("claim_ids: [\"c1\",\"c2\"]", ["c1", "c2"]), ("claim_ids: []", [])):
            self.assertEqual(S.parse_claim_ids_header(text + "\nwork"), (want, None), text)


if __name__ == "__main__":
    unittest.main()
