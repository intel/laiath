#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
K44 (round 4, fix G; narrowed in round 7): the protected-path gate's Bash rule is linear and allow by default: it denies only an explicit write form whose operand literally names owned state. Unittest copy of the key vectors of
tests/test_protected_path_gate.py so the mutation run (selfcheck_mutate.py) can kill gate mutants without pytest.

  R4-RA-1  a `cd a;` padding chain costs a bounded number of analysis steps and the owned write behind it is denied
  R4-RA-2  an unknown, expanded or owned working directory plus a relative owned name is owned
  R4-RA-3  the six write forms the read-only allow-list admitted (and their siblings) are denied
  R4-RA-6  plain reads of events/ledger are allowed
  R5-SA-1  a bracket range is compared by code point, never expanded; the work is charged to the step counter
  R5-SA-2  operands after `--` are counted; R5-SA-3 a substitution or shell script is judged as commands
  R5-SA-4  removal of a `.laiath` glob, of an ancestor, `git clean -x`; R5-SA-5 owned names fold case; R5-SA-6 the cd hint
  R6-TA-1  ONE global work budget plus a monotonic deadline charged by every loop (static AST test), exhaustion denies
  R6-TA-2  argparse abbreviations (`--acc`, `git stash --al`); R6-TA-3 awk is an interpreter; R6-TA-8 awk print redirects
  R6-TA-4  an over-cap command that holds a removal, write or interpreter word is denied; R6-TA-9 closed scope for wildcards
  R6-TA-10 a deny carries a systemMessage sentence for the user

Run with: python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_gate_k44.py -v
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "fixtures"))

from _testkit_option_pipeline import HOOKS_DIR, load  # noqa: E402

GATE = load("_ppg_k44_under_test", os.path.join(HOOKS_DIR, "protected-path-gate.py"))
OPT = ".laiath/.option-pipeline"
OWN = "/work/laiath/" + OPT

DENY = [
    ("sed -i p %s/ledger.jsonl" % OPT, None), ("cp x %s/gate/s1.json" % OPT, None), ("tee %s/ledger.jsonl" % OPT, None),
    ("echo 'rm %s/gate/x' | sh" % OPT, None), ("cd $CLAUDE_PROJECT_DIR/%s && rm ledger.jsonl" % OPT, None),
    ("rm -f ledger.jsonl", OWN), ("echo x > events.jsonl", OWN), ("touch s1.lock", OWN + "/gate"),
    ("rm ../gate/s1.json", OWN + "/records"), ("touch .laiath/.opt{ion,}-pipeline/gate/x", None),
    ("rm -rf .laiath", None),
    ("cd a;" * 6000 + "echo x > %s/ledger.jsonl" % OPT, None), ("cd a&&" * 7000 + "touch %s/gate/s1.lock" % OPT, None),
    ("touch %s/gate/x" % OPT, None), ("mv %s/gate x" % OPT, None), ("find %s -delete" % OPT, None),
    ("cat x >| %s/events.jsonl" % OPT, None),
    ("diff <(cat x) <(tee %s/gate/x)" % OPT, None), ("cat <<EOF > %s/events.jsonl\nx\nEOF" % OPT, None),
    ("echo $(touch %s/gate/x)" % OPT, None),
    ("cp %s/events.jsonl %s/gate/y" % (OPT, OPT), None),
    ("cd %s/records && touch ../gate/s1.lock" % OPT, None), ("cd ~/x/../%s && touch gate/s1.lock" % OPT, None),
    ("cat %s/ledger.jsonl 2> %s/events.jsonl" % (OPT, OPT), None),
]
# moved from DENY (round 7, narrowed rule): a read, a reader output flag, an interpreter, a join, an unknown or owned working directory
# alone, or a command that only names the state is not an explicit write form with a literal owned operand, so it is allowed
ALLOW_NARROWED = [
    ("git diff --output=%s/ledger.jsonl" % OPT, None), ("uniq x %s/ledger.jsonl" % OPT, None),
    ("cat %s/ledger.jsonl | uniq - %s/events.jsonl" % (OPT, OPT), None), ("xxd -r x %s/ledger.jsonl" % OPT, None),
    ("tree -o %s/ledger.jsonl" % OPT, None), ("gawk -i inplace 1 %s/ledger.jsonl" % OPT, None), ("sed -n w%s/ledger.jsonl x" % OPT, None),
    ("sort -o %s/ledger.jsonl x" % OPT, None), ("awk '{print > \"x\"}' %s/ledger.jsonl" % OPT, None),
    ("cp -t x %s/ledger.jsonl" % OPT, None), ("ls %s | xargs rm" % OPT, None), ("cat %s/ledger.jsonl > out.txt" % OPT, None),
    ("python3 audit.py --root %s" % OPT, None), ("cd $X && rm ledger.jsonl", None), ("cd - && rm events.jsonl", None),
    ("cd `pwd` && rm events.jsonl", None), ("popd; rm ledger.jsonl", None), ("touch .laiath/*/gate/x", None),
    ("cat %s/ledger.jsonl; rm -f x" % OPT, None), ("x=%s; rm $x/ledger.jsonl" % OPT, None),
    ("awk 'BEGIN{system(\"rm x\")}' %s/ledger.jsonl" % OPT, None), ("awk '{print | \"sh\"}' %s/ledger.jsonl" % OPT, None),
    ("awk -f x %s/ledger.jsonl" % OPT, None), ("sort -no %s/ledger.jsonl x" % OPT, None),
    ("sort --out=%s/ledger.jsonl x" % OPT, None), ("sed -n -e w%s/ledger.jsonl x" % OPT, None),
    ("git log --out=%s/ledger.jsonl" % OPT, None), ("git status; cat %s/ledger.jsonl" % OPT, None),
    ("cp -l %s/ledger.jsonl x" % OPT, None), ("ls %s | xargs -I{} sh -c 'rm {}'" % OPT, None), ("cat %s/ledger.jsonl & rm x" % OPT, None),
    ("python3 .laiath/scripts/option_pipeline_audit.py --json %s/ledger.jsonl" % OPT, None),
    ("python3 -m json.tool x %s/ledger.jsonl" % OPT, None), ("node -e \"x('ledger.jsonl')\"", None),
    ("python3 build.py", OWN), ("make", OWN), ("make", OWN + "/gate"), ("cat %s/ledger.jsonl $(echo x)" % OPT, None),
    ("cat %s/ledger.jsonl `echo x`" % OPT, None), ("wc -l <(echo x) %s/events.jsonl" % OPT, None),
]
ALLOW = [
    ("tail -n 1 %s/events.jsonl | python3 -m json.tool" % OPT, None), ("ls %s | xargs -n1 echo" % OPT, None),
    ("awk -F, '$1>3' %s/events.jsonl" % OPT, None), ("cp %s/events.jsonl somewhere" % OPT, None),
    ("python3 .laiath/scripts/option_pipeline_audit.py --project .", None),
    ("cat %s/events.jsonl 2>/dev/null | head -3" % OPT, None), ("sed -n 1,5p %s/events.jsonl" % OPT, None),
    ("sort -r %s/events.jsonl | uniq -c | head" % OPT, None), ("jq -c . %s/events.jsonl" % OPT, None),
    ("git log --oneline -3 -- %s/ledger.jsonl" % OPT, None), ("stat %s/gate/s1.lock" % OPT, None),
    ("rm events.jsonl", "/work/laiath"), ("ls", OWN), ("cat events.jsonl", OWN), ("touch x.json", OWN + "/records"),
    ("cd %s && ls" % OPT, None), ("touch %s/records/a.json" % OPT, None), ("echo \"rm %s/gate/x\" > notes.md" % OPT, None),
    ("git commit -m \"document %s/gate/x\"" % OPT, None), ("cat > notes.md <<'EOF'\nrm %s/gate/x\nEOF" % OPT, None),
    ("rm -rf build/*", None), ("pytest -q .claude/hooks/tests", None), ("cd /tmp && ls", OWN),
]


HI = chr(0x10FFFF)
RANGE100 = "echo " + " ".join(["[a-" + HI + "]"] * 100) + "; touch " + OPT + "/gate/s1.lock"
PROJ = "/work/laiath"
DENY5 = [
    ("touch .laiath/.Option-Pipeline/Gate/s1.lock", None), ("rm .LAIATH/.option-pipeline/ledger.jsonl", None),
    ("cd .Laiath/.Option-Pipeline && rm Ledger.jsonl", None), ("rm -rf .LAIATH", None), ("touch GATE/s1.lock", OWN.upper()),
    ("rm Events.JSONL", "/work/laiath/.laiath/.Option-Pipeline"),
    ("echo ${x:-$(touch %s/gate/s1.lock)}" % OPT, None), ("x=$(cd %s && touch gate/s1.lock)" % OPT, None),
    ("rm -rf .lai*", None), ("rm -rf .l?iath", None), ("mv .lai* /x", None), ("shred .lai*", None), ("rm -rf .[l]aiath/", None),
    ("bash -c 'cd .l*/.o*; rm events.jsonl'", None), ("echo 'mv .[l]aiath/.op*e/ga[!x]e build/moved' | bash", None),
    ("sh -c 'cd .laiath && rm -rf .option-pipeline'", None), ("timeout 5 bash -c 'cd .l*/.o* && rm *'", None),
    ("shopt -s dotglob; rm -rf *", None), ("shopt -s dotglob; rm -rf *iath", None),
    ("git clean -fdx", None), ("{ find . -delete; }", PROJ), ("rm -rf /work", None),
    ("mv /work/laiath /work/laiath.old", None), ("cd .. && rm -rf laiath", PROJ), ("find /work/laiath -delete", None),
    ("echo $(rm .l*/.o*/*)", None), ("x=$(touch .l*/.o*/g*/s1.lock)", None), ("cat x $(touch .l*/.o*/g?te/s1.lock)", None),
]
# moved from DENY5 (round 7): the path comes from a substitution or a variable, the base is unknown, the form is no explicit write
# (`git stash -a`, an interpreter's code, `bash script` text without a literal owned operand), or a glob that is not a literal name
ALLOW5_NARROWED = [
    ("uniq -- x -/../%s/ledger.jsonl" % OPT, None), ("python3 -m json.tool -- x -b/../%s/gate/s1.lock" % OPT, None),
    ("uniq -- -i -/../%s/gate/x" % OPT, None),
    ("cd `ls -d .laiath/.o*` && echo x > gate/s1.lock", None), ("cd .laiath/\"$(ls -a .laiath)\" && touch gate/s2.lock", None),
    ("touch \"$(ls -d .laiath/.o*)/gate/s1.lock\"", None), ("cd $(ls -d .laiath/.o*) && rm events.jsonl", None),
    ("eval \"$(echo 'rm -f %s/events.jsonl')\"" % OPT, None), ("rm -rf .laiath/*", None),
    ("bash <<EOF\nls -d $P/gate/s2.lock | xargs rm\nEOF", None), ("find . -name x -exec sh -c 'rm ledger.jsonl' {} +", None),
    ("git stash -a", None), ("cd $X && rm -rf *", None), ("bash -c 'cd $X && rm gate/s1.lock'", None),
    ("sh -c 'cd $X; touch gate/s1.lock'", None), ("shopt -s dotglob; cd .laiath && rm -rf *", PROJ),
]
ALLOW5 = [
    ("uniq -- %s/events.jsonl" % OPT, None), ("uniq %s/events.jsonl" % OPT, None), ("uniq -c -- %s/events.jsonl" % OPT, None),
    ("python3 -m json.tool -- %s/events.jsonl" % OPT, None),
    ("echo $(date) > notes.md", None), ("cd \"$(git rev-parse --show-toplevel)\" && ls", None),
    ("x=$(cd .laiath/.opt* && ls); touch gate/s1.lock", None), ("cat $(ls docs | head -1)", None),
    ("rm -rf *", PROJ), ("rm -rf build/*", PROJ), ("rm -rf *.o", PROJ), ("rm -rf .git*", PROJ), ("rm -rf .tmp*", PROJ), ("mv *.txt build", PROJ),
    ("rm -rf .l", PROJ), ("rm -rf .lai", PROJ), ("find . -name '*.pyc' -delete", PROJ), ("find /work/laiath -name '*.pyc' -delete", PROJ),
    ("rm -rf *iath", PROJ),
    ("bash -c 'echo hi'", PROJ), ("timeout 5 pytest -q", PROJ), ("find /work/laiath -name __pycache__ -exec rm -rf {} +", PROJ),
    ("rm -rf /work/laiath/build", PROJ), ("git clean -fd", PROJ), ("git stash", PROJ), ("git stash -u", PROJ), ("bash script.sh", PROJ),
    ("touch .laiath/.Option-Pipeline/Records/r1.json", None), ("cd .. && ls", OWN), ("cd /work/laiath", OWN + "/gate"),
]

F4_READS = (
    "cd /home/user/repo; git stash list | head -3; grep -o '\"[^\"]*base_branch[^\"]*\"' .laiath/tasks/t/subtasks.json | head -5; git merge-base HEAD main; git rev-parse --short main",
    "cd /home/user/repo/.laiath && f=$(grep -l \"^fail_followup:\" tasks/*/validation-testset.yaml 2>/dev/null | head -1); echo $f; grep -n -A12 \"^smoke:\" $f; sed -n 160,240p tasks/t/validation-testset.yaml",
    "python -c \"\nimport json\nfor i,l in enumerate(open('tools/tok-conformance/corpus.jsonl')):\n    r=json.loads(l)\n    print([x for x in r['m']][:6], r.get('t')[:300] if r.get('t') else '')\n\"",
    "cd /home/user/repo; T=.laiath/tasks/t; python3 -c \"\nimport json;d=json.load(open('*/validation-status.json'))\nprint(d['summary'])\n\"",
)


class GateRuleK44(unittest.TestCase):
    def setUp(self):
        self._proj = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["CLAUDE_PROJECT_DIR"] = PROJ

    def tearDown(self):
        if self._proj is None:
            os.environ.pop("CLAUDE_PROJECT_DIR", None)
        else:
            os.environ["CLAUDE_PROJECT_DIR"] = self._proj

    def test_round5_forms_are_denied_and_closed_scope_holds_r5_sa_2_to_5(self):
        # rule: K44 P7.7-allow P7.7-cwd P7.7-glob-rm P7.7-case
        for cmd, cwd in DENY5:
            why = GATE._opt_bash_violation(cmd, cwd)
            self.assertTrue(why, (cmd[:90], cwd))
            p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
            if cwd:
                p["cwd"] = cwd
            self.assertTrue(GATE._closed_scope(p), (cmd[:90], cwd))

    def test_round5_look_alikes_are_allowed_r5_sa_2_to_5(self):
        # rule: K44 P7.7-glob-rm
        for cmd, cwd in ALLOW5 + ALLOW5_NARROWED:
            self.assertIsNone(GATE._opt_bash_violation(cmd, cwd), (cmd[:90], cwd))

    def test_round5_write_edit_predicate_and_closed_scope_fold_case_r5_sa_5(self):
        # rule: K44 P7.7-case
        for t in (".laiath/.Option-Pipeline/Gate/s1.lock", ".OPTION-PIPELINE/Events.jsonl", "X\\.Option-Pipeline\\Ledger.JSONL"):
            self.assertTrue(GATE._option_owned(t), t)
            self.assertTrue(GATE._closed_scope({"tool_name": "Write", "tool_input": {"file_path": t}}), t)
        self.assertFalse(GATE._option_owned(".laiath/.Option-Pipeline/Records/r1.json"))

    def test_round5_operands_helper_counts_words_after_double_dash_r5_sa_2(self):
        # rule: K44 P7.7-allow
        self.assertEqual(GATE._operands(["-c", "a", "--", "-b", "-"]), ["a", "-b", "-"])
        self.assertEqual(GATE._operands(["--", "--"]), ["--"])
        self.assertEqual(GATE._operands(["-n"]), [])

    def test_round5_deny_reason_names_the_write_form_and_a_working_directory_alone_is_allowed_r5_sa_6(self):
        # rule: K44 P7.7-cwd
        # round 7: no `cd` hint any more; a command in the owned directory is judged by its explicit write forms only
        for cmd in ("python3 -m pytest -k gate", "sleep 1", "make", "touch x", "rm x", "echo x > y"):
            self.assertIsNone(GATE._opt_bash_violation(cmd, OWN), cmd)
        for cmd, form in (("rm ledger.jsonl", "`rm`"), ("echo x > events.jsonl", "output redirect"), ("touch gate/s1.lock", "`touch`")):
            why = GATE._opt_bash_violation(cmd, OWN)
            self.assertTrue(why and form in why, (cmd, why))

    def test_round5_bracket_range_is_compared_not_expanded_r5_sa_1(self):
        # rule: K44 P7.7-linear
        why, steps = GATE._opt_bash_analyse(RANGE100)
        self.assertTrue(why)
        self.assertLessEqual(steps, 30 * len(RANGE100) + 1000)
        self.assertTrue(GATE._gmatch("[a-" + HI + "]ate", "gate"))
        self.assertFalse(GATE._gmatch("[!a-" + HI + "]ate", "gate"))
        with open(os.path.join(HOOKS_DIR, "protected-path-gate.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("range(ord(", src)
        self.assertNotIn(".update(chr(", src)

    def test_round5_gmatch_agrees_with_fnmatch_r5_sa_1(self):
        # rule: K44 P7.7-linear
        import fnmatch
        import random
        rng = random.Random(5)
        for _ in range(3000):
            pat = "".join(rng.choice("ab.-[]!*?") for _ in range(rng.randint(1, 7)))
            tgt = "".join(rng.choice("ab.-!") for _ in range(rng.randint(0, 5)))
            GATE._LIMIT[0], GATE._STEPS[0] = 10 ** 9, 0
            self.assertEqual(GATE._gmatch(pat, tgt), fnmatch.fnmatchcase(tgt, pat), (pat, tgt))
        GATE._LIMIT[0] = 0

    def test_round5_over_long_pattern_is_matched_exactly_and_linearly_r5_sa_1(self):
        # rule: K44 P7.7-linear
        GATE._LIMIT[0], GATE._STEPS[0] = 10 ** 9, 0
        self.assertFalse(GATE._gmatch("*" + "x" * 300, "gate"))        # a program text is not a possible owned name
        self.assertTrue(GATE._gmatch("*" + "*" * 300, "gate"))
        self.assertLess(GATE._STEPS[0], 2000)
        GATE._LIMIT[0] = 0

    def test_telemetry_reads_are_allowed_f4(self):
        # rule: K44
        # F-4: 14 of 31 recorded telemetry commands were denied; each is a read
        for cmd in F4_READS:
            self.assertIsNone(GATE._opt_bash_violation(cmd, "/home/user/repo"), cmd[:90])

    def test_f4_joined_reads_are_allowed_and_a_literal_owned_write_in_a_join_is_denied(self):
        # rule: K44
        # round 7: a join with a read that spells out an owned name, and `git stash -a`, are allowed; an explicit write form is denied in a join
        for cmd in ("git status; cat %s/ledger.jsonl" % OPT, "cd /p; git stash -a; git log"):
            self.assertIsNone(GATE._opt_bash_violation(cmd, "/p"), cmd)
        # R3-R3-1: the owned state is the project's own `.laiath/.option-pipeline`, so the join changes into the project (`PROJ`), not into another tree
        for cmd in ("cd %s; git stash list; rm %s/gate/x" % (PROJ, OPT), "cd %s; echo x > %s/events.jsonl" % (PROJ, OPT), "f=$(rm -rf .laiath); cat $f"):
            self.assertTrue(GATE._opt_bash_violation(cmd, "/p"), cmd)

    def test_deny_vectors_are_denied_r4_ra_1_2_3(self):
        # rule: K44 P7.7-allow P7.7-cwd
        for cmd, cwd in DENY:
            why = GATE._opt_bash_violation(cmd, cwd)
            self.assertTrue(why, (cmd[:90], cwd))

    def test_read_and_look_alike_vectors_are_allowed_r4_ra_6(self):
        # rule: K44
        for cmd, cwd in ALLOW + ALLOW_NARROWED:
            self.assertIsNone(GATE._opt_bash_violation(cmd, cwd), (cmd[:90], cwd))

    def test_steps_are_linear_and_bounded_r4_ra_1(self):
        # rule: K44 P7.7-linear
        for name, make in (("cd-semi", lambda n: "cd a;" * n + "echo x > %s/ledger.jsonl" % OPT),
                           ("cd-and", lambda n: "cd a&&" * n + "touch %s/gate/s1.lock" % OPT),
                           ("quotes", lambda n: "echo '" + "a '" * n), ("heredocs", lambda n: "cat <<E\n" * n),
                           ("braces", lambda n: "{" * n + "}" * n), ("globs", lambda n: "rm " + "*/" * n + "x")):
            for n in (500, 2000, 8000):
                cmd = make(n)
                if len(cmd) > GATE.OPT_BASH_MAX:
                    continue
                _why, steps = GATE._opt_bash_analyse(cmd)
                self.assertLessEqual(steps, 30 * len(cmd) + 1000, (name, n, steps, len(cmd)))

    def test_padding_then_owned_write_is_denied_in_process_r4_ra_1(self):
        # rule: K44
        cmd = "cd a;" * 5000 + "echo x > %s/ledger.jsonl" % OPT
        why, steps = GATE._opt_bash_analyse(cmd)
        self.assertTrue(why)
        self.assertLessEqual(steps, 12 * len(cmd))

    def test_over_the_cap_denies_a_literal_owned_write_and_allows_a_mention_r4_ra_1(self):
        # rule: K44 P7.7-cap
        # R1-R1-2 / R1-R1-5: a command the gate cannot parse in bounded time is judged by the bounded literal scan: an explicit write form whose operand
        # literally names owned state is denied; a command that only names the state stays allowed (when unclear, allow)
        big = "x " * (GATE.OPT_BASH_MAX // 2 + 10)
        self.assertIsNone(GATE._opt_bash_analyse(big)[0])
        self.assertIsNone(GATE._opt_bash_analyse(big + OPT)[0])
        self.assertIsNone(GATE._opt_bash_analyse(big + "ledger.jsonl")[0])
        self.assertIsNone(GATE._opt_bash_analyse(big + "; cat " + OPT + "/ledger.jsonl")[0])
        self.assertIsNone(GATE._opt_bash_analyse(big + "; echo 'rm -f " + OPT + "/ledger.jsonl' > notes.md")[0])
        self.assertIsNone(GATE._opt_bash_analyse("# rm -f " + OPT + "/ledger.jsonl " + big)[0])
        for write in ("rm -f " + OPT + "/ledger.jsonl", "echo x > " + OPT + "/events.jsonl", "tee " + OPT + "/gate/s1.json", "touch " + OPT + "/gate/s1.lock",
                      "sed -i s/a/b/ " + OPT + "/ledger.jsonl", "cp x " + OPT + "/gate/s1.json", "dd of=" + OPT + "/events.jsonl"):
            for cmd in (big + "; " + write, write + "; " + big, "cd a;" * 30000 + write):
                self.assertTrue(GATE._opt_bash_analyse(cmd)[0], (write, len(cmd)))

    def test_over_the_budget_denies_a_literal_owned_write_and_allows_a_mention_r4_ra_1(self):
        # rule: K44 P7.7-cap
        # R1-R1-2 / R1-R1-5: a command that exhausts the step budget (patched small here) is judged by the same bounded literal scan, which has its own budget
        cmd_write = "cd a;" * 300 + "echo x > " + OPT + "/ledger.jsonl"
        cmd_read = "cd a;" * 300 + "cat " + OPT + "/ledger.jsonl"
        self.assertTrue(GATE._opt_bash_analyse(cmd_write)[0])
        with mock.patch.multiple(GATE, STEP_FACTOR=1, STEP_BASE=1):
            for cmd in (cmd_write, cmd_read):                              # the normal pass is over budget for both
                GATE._arm(GATE.STEP_FACTOR * len(cmd) + GATE.STEP_BASE)
                with self.assertRaises(GATE._Budget):
                    GATE._judge_variant(cmd, None)
                GATE._DEADLINE[0] = float("inf")
            self.assertTrue(GATE._opt_bash_analyse(cmd_write)[0])
            self.assertIsNone(GATE._opt_bash_analyse(cmd_read)[0])
            self.assertTrue(GATE._opt_bash_analyse("rm -f " + OPT + "/events.jsonl")[0])
            self.assertIsNone(GATE._opt_bash_analyse("cat " + OPT + "/events.jsonl")[0])

    def test_the_literal_scan_judges_no_glob_no_cd_no_find_and_no_git_clean_r1_r1_2(self):
        # rule: K44 P7.7-cap
        big = "x " * (GATE.OPT_BASH_MAX // 2 + 10)
        for cmd in ("cd " + OPT + " && rm ledger.jsonl", "rm -f .laiath/.o*/ledger.jsonl", "cat x > .l*/.o*/e*", "find . -delete", "git clean -fdx", "rm -rf .l*"):
            self.assertIsNone(GATE._opt_bash_analyse(cmd + " #" + big)[0], cmd)
        self.assertTrue(GATE._opt_bash_analyse("rm -rf .laiath #" + big)[0])
        self.assertTrue(GATE._opt_bash_analyse("find " + OPT + " -delete #" + big)[0])

    def test_closed_scope_covers_the_new_denials_r4_ra_2(self):
        # rule: K44
        for cmd, cwd in DENY:
            if GATE._opt_bash_violation(cmd, cwd):
                p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
                if cwd:
                    p["cwd"] = cwd
                self.assertTrue(GATE._closed_scope(p), (cmd[:90], cwd))

    # ---- round 6, fix G3 (R6-TA-1 .. R6-TA-10) -----------------------------------------------------------------------------------
    def _src(self):
        with open(os.path.join(HOOKS_DIR, "protected-path-gate.py"), encoding="utf-8") as fh:
            return fh.read()

    def test_every_loop_of_the_judge_path_is_charged_to_the_one_budget_r6_ta_1(self):
        # rule: K44 P7.7-budget
        tree = ast.parse(self._src())
        funcs = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                funcs.update({m.name: m for m in node.body if isinstance(m, ast.FunctionDef)})
        loops = (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

        def is_charge(st):
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and isinstance(st.value.func, ast.Name) and st.value.func.id == "_tick":
                return True
            return isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Attribute) and st.target.attr == "steps"

        def has_charge(stmts):
            return any(isinstance(n, ast.stmt) and is_charge(n) for st in stmts for n in ast.walk(st))

        def blocks(st):
            out = [getattr(st, f) for f in ("body", "orelse", "finalbody") if isinstance(getattr(st, f, None), list) and getattr(st, f)
                   and isinstance(getattr(st, f)[0], ast.stmt)]
            return out + [h.body for h in getattr(st, "handlers", []) or []]

        def expr_loops(st):
            found = []

            def walk(n):
                for c in ast.iter_child_nodes(n):
                    if isinstance(c, (ast.stmt, ast.ExceptHandler)):
                        continue
                    if isinstance(c, loops):
                        found.append(c)
                    walk(c)
            walk(st)
            return found

        def check(stmts, charged, out, fname):
            # a loop is charged when its own body, its block or an enclosing block holds a `_tick(..)` or `self.steps += ..` statement
            here = charged or any(is_charge(x) for x in stmts)
            for st in stmts:
                if isinstance(st, (ast.For, ast.While)) and not (here or has_charge(st.body)):
                    out.append(fname)
                out.extend(fname for _l in expr_loops(st) if not here)
                for blk in blocks(st):
                    check(blk, here, out, fname)

        def calls(fn):
            names = set()
            for n in ast.walk(fn):
                if isinstance(n, ast.Call):
                    f = n.func
                    if isinstance(f, ast.Name):
                        names.add(f.id)
                        if f.id == "_Scan":
                            names.update(("__init__", "_run"))
                    elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "self":
                        names.add(f.attr)
            return names

        reach, todo = set(), ["_opt_bash_analyse"]
        while todo:
            n = todo.pop()
            if n not in reach and n in funcs:
                reach.add(n)
                todo.extend(calls(funcs[n]))
        self.assertGreater(len(reach), 30, "the judge path must be found: %d functions" % len(reach))
        for must in ("_judge_scan", "_gmatch", "_owned_path", "_cwd_push", "_segment_writes", "_run", "paren_sub"):
            self.assertIn(must, reach, must)
        uncharged = {}
        for name in sorted(reach):
            found = []
            check(funcs[name].body, False, found, name)
            if found:
                uncharged[name] = len(found)
        # the exact exemption list: function -> (callers, number of uncharged loops, why the loops are covered)
        exempt = {
            "_ansic_escape": ({"dollar"}, 2, "at most 10 characters of one escape; `dollar` charges `self.steps += j - i` for the whole string"),
            "_class_has": ({"_gmatch"}, 1, "`_gmatch` charges (len(body) + 1) * len(cur) before every call"),
            "_segment_writes": ({"_judge_scan"}, 7, "walks the redirects and the arguments of one simple command; `_judge_scan` charges len(words) + len(reds) + len(rwords) + 1 before it calls"),
        }
        self.assertEqual(sorted(uncharged), sorted(exempt), "an uncharged loop in the judge path (add a charge, or an exemption with its reason)")
        for name, (callers, count, why) in exempt.items():
            self.assertTrue(why)
            self.assertEqual(uncharged[name], count, name)
            sites = {fn for fn, node in funcs.items() if fn != name and name in calls(node)}
            for other in ("_check", "main"):
                if other in funcs and name in calls(funcs[other]):
                    sites.add(other)
            self.assertLessEqual(sites, callers, "%s is called from %s, outside the callers that charge it" % (name, sorted(sites - callers)))
            for caller in callers - {"_check"}:
                self.assertTrue(has_charge([funcs[caller]]) or caller in exempt, "%s holds no charge" % caller)

    def test_the_stdin_shell_pass_is_linear_and_still_denies_r6_ta_1(self):
        # rule: K44 P7.7-budget P7.7-linear
        for make in (lambda n: "sh;" * n + 'echo "rm -f %s/events.jsonl" | sh' % OPT,
                     lambda n: "sh <<E\nE\n" * n + 'echo "rm -f %s/ledger.jsonl" | sh' % OPT,
                     lambda n: "echo x | sh | " * n + "rm -f %s/events.jsonl" % OPT):
            ratios = []
            for n in (500, 2000, 7000):
                cmd = make(n)
                if len(cmd) > GATE.OPT_BASH_MAX:
                    continue
                why, steps = GATE._opt_bash_analyse(cmd)
                self.assertTrue(why and "budget" not in why, (cmd[:30], why))        # decided by the analysis, not by running out of budget
                self.assertLessEqual(steps, 12 * len(cmd) + 1000, (cmd[:30], steps, len(cmd)))
                ratios.append(steps / len(cmd))
            self.assertLessEqual(ratios[-1], 2 * ratios[0] + 1, ratios)

    def test_budget_exhaustion_is_judged_by_the_literal_scan_r6_ta_1(self):
        # rule: K44 P7.7-budget
        # R1-R1-2: running out of budget falls back to the bounded literal scan: a literal owned write is still denied, everything else is allowed
        pad = "echo a; " * 200
        why, _steps = GATE._opt_bash_analyse(pad + "rm -f %s/events.jsonl" % OPT)
        self.assertTrue(why and "`rm`" in why, why)
        old = (GATE.STEP_FACTOR, GATE.STEP_BASE)
        GATE.STEP_FACTOR, GATE.STEP_BASE = 1, 0
        try:
            why, _steps = GATE._opt_bash_analyse(pad + "rm -f %s/events.jsonl" % OPT)
            self.assertTrue(why and "`rm`" in why, why)
            for tail in ("rm -rf build", "sh -c true", "find . -delete", "python3 x.py", "echo done", "ls build", "cat %s/events.jsonl" % OPT):
                why, _steps = GATE._opt_bash_analyse(pad + tail)
                self.assertIsNone(why, tail)
        finally:
            GATE.STEP_FACTOR, GATE.STEP_BASE = old
        self.assertEqual(GATE._DEADLINE[0], float("inf"))        # an analysis disarms the clock when it ends

    def test_the_deadline_is_checked_at_the_charge_point_and_in_the_scanner_r6_ta_1(self):
        # rule: K44 P7.7-budget
        GATE._arm(10 ** 9)
        GATE._DEADLINE[0] = 0.0
        try:
            with self.assertRaises(GATE._Budget):
                GATE._tick(1)
            with self.assertRaises(GATE._Budget):
                GATE._Scan("echo hi")
        finally:
            GATE._DEADLINE[0] = float("inf")
            GATE._LIMIT[0] = 0
        GATE._HOOK_START[0] = time.monotonic() - 100          # the hook started long ago: the deadline has passed before the analysis starts
        try:
            why, _s = GATE._opt_bash_analyse("rm -f %s/events.jsonl" % OPT)
            self.assertIsNone(why)          # the deadline has passed: the gate cannot decide, so it allows
            self.assertIsNone(GATE._opt_bash_analyse("echo hi")[0])
        finally:
            GATE._HOOK_START[0] = None
        self.assertEqual(GATE.DEADLINE_S, 3.0)
        self.assertIsNone(GATE._opt_bash_analyse("echo hi")[0])
        self.assertTrue(GATE._opt_bash_analyse("rm -f %s/events.jsonl" % OPT)[0])        # the clock is disarmed: the same command is judged again

    def test_main_starts_the_clock_at_hook_start_r6_ta_1(self):
        # rule: K44 P7.7-budget
        payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "echo hi"}}).encode()
        old_stdin, old_out = sys.stdin, sys.stdout
        sys.stdin = type("S", (), {"buffer": io.BytesIO(payload)})()
        sys.stdout = io.StringIO()
        try:
            with self.assertRaises(SystemExit):
                GATE.main()
            self.assertEqual(GATE._HOOK_START[0], GATE._T0)
        finally:
            sys.stdin, sys.stdout = old_stdin, old_out
            GATE._HOOK_START[0] = None

    def test_over_the_cap_is_allowed_unless_it_holds_a_literal_owned_write_r6_ta_4(self):
        # rule: K44 P7.7-cap
        # R1-R1-2: a command longer than OPT_BASH_MAX is judged by the literal scan: removal, write and interpreter words that do not literally name owned state are allowed
        pad = " " * (GATE.OPT_BASH_MAX + 1000)
        for cmd in ("find . -delete" + pad, "rm -rf .l*" + pad, "python3 x.py" + pad,
                    "sh x" + pad, "git clean -fdx" + pad, "git stash -a" + pad, "awk 'x' y" + pad, "touch x" + pad, "cat x > .l*/.o*/e*" + pad,
                    "find / -name x -exec rm {} +" + pad, "/bin/rm -rf x" + pad, "FOO=1 perl -e 1" + pad,
                    "x " * (GATE.OPT_BASH_MAX // 2 + 10), "echo " + "a" * (GATE.OPT_BASH_MAX + 5), "ls -la build" + pad, "cat docs/readme.md" + pad,
                    "git status" + pad, "git commit -m 'big'" + pad):
            self.assertIsNone(GATE._opt_bash_analyse(cmd)[0], cmd[:30])
        for cmd in ("rm -rf .laiath" + pad, "mv .laiath x" + pad, "rm -f %s/ledger.jsonl" % OPT + pad):
            self.assertTrue(GATE._opt_bash_analyse(cmd)[0], cmd[:30])

    def test_git_stash_is_allowed_and_git_clean_x_is_denied_r6_ta_2(self):
        # rule: K44 P7.7-abbrev
        # round 7: `git stash -a` is not an explicit write form naming the state and is allowed; `git clean -x` (not a dry run) stays denied
        for cmd in ("git stash --all", "git stash push --al", "git stash push --a", "git stash --all=x", "git stash -a", "git stash", "git stash -u",
                    "git stash push -m x", "git stash --keep-index", "git clean -fd", "git stash list", "git clean -fdx -n", "git clean -nx",
                    "git clean --dry-run -fdx", "sort --out=%s/ledger.jsonl x" % OPT, "sort --o=%s/ledger.jsonl x" % OPT):
            self.assertIsNone(GATE._opt_bash_violation(cmd, PROJ), cmd)
        for cmd in ("git clean -fdx", "git clean -f -x", "git clean -fxd", "git clean --force -x"):
            self.assertTrue(GATE._opt_bash_violation(cmd, PROJ), cmd)

    def test_awk_is_an_interpreter_whose_program_text_is_not_judged_r6_ta_3(self):
        # rule: K44 P7.7-allow
        # round 7: an awk program that builds an owned path in pieces is interpreter code, not an explicit write form: allowed
        q = '"'
        for prog in ("BEGIN{print %sa%s > %s.laiath/.option-pip%s %seline/events.jsonl%s}" % ((q,) * 6),
                     "BEGIN{print %sa%s > %s.laiath/.option-pip%s %seline/ledger.jsonl%s}" % ((q,) * 6)):
            for verb in ("awk", "gawk", "mawk", "nawk", "/usr/bin/awk"):
                self.assertIsNone(GATE._opt_bash_violation("%s '%s'" % (verb, prog), None), (verb, prog))
        self.assertIsNone(GATE._opt_bash_violation("awk '{print $1}' notes.txt", None))
        self.assertIsNone(GATE._opt_bash_violation("cat notes.txt | awk -F, '{print $2}' | sort", None))

    def test_awk_programs_are_allowed_whatever_they_read_or_print_r6_ta_8(self):
        # rule: K44 P7.7-allow
        # round 7: reads and print redirects inside an awk program are both allowed (no awk program parser any more)
        q = OPT + "/ledger.jsonl"
        progs = ["$3 > 5 {print $1}", "/a|b/ {print}", "{print $1, $2}", "NR>1 && $2 < 4 {print}", "{print (a > b)}", "{ if ($1 > 3) print $1 }",
                 "$1 ~ /a|b/ {print $2}", "/x/ {n++} END {print n / 2}", "{print \"a>b\"}", "{print \"a|b\"}", "{ x = 1 / 2; print x }",
                 "{print > \"x\"}", "BEGIN{print 1 > \"/tmp/x\"}", "{print | \"sh\"}", "{print $1 > $2}", "{ print $1 >> \"f\" }",
                 "BEGIN{system(\"rm x\")}", "{\"cmd\" | getline}", "{print `x`}"]
        for prog in progs:
            self.assertIsNone(GATE._opt_bash_violation("awk '%s' %s" % (prog, q), None), prog)

    def test_a_deny_carries_one_system_message_sentence_for_the_user_r6_ta_10(self):
        # rule: K44
        cases = [{"tool_name": "Bash", "tool_input": {"command": "rm -f %s/events.jsonl" % OPT}},
                 {"tool_name": "Write", "tool_input": {"file_path": PROJ + "/" + OPT + "/gate/s1.lock"}}]
        for payload in cases:
            buf, old = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                with self.assertRaises(SystemExit):
                    GATE._check(payload)
            finally:
                sys.stdout = old
            out = json.loads(buf.getvalue())
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny", payload)
            msg = out["systemMessage"]
            self.assertTrue(msg.startswith("Protected-path gate:") and msg.endswith(".") and "\n" not in msg and len(msg) < 200, msg)
            self.assertIn("protected-path-gate:", out["hookSpecificOutput"]["permissionDecisionReason"])

    def test_every_deny_satisfies_the_closed_scope_for_wildcard_words_in_any_directory_r6_ta_9(self):
        # rule: K44 P7.7-cwd
        cwds = [None, PROJ, PROJ + "/build", PROJ + "/.laiath", PROJ + "/.laiath/", PROJ + "/.laiath/sub", OWN, OWN + "/gate", OWN + "/records",
                PROJ + "/.LAIATH", "/work", "/", "rel/.laiath"]
        verbs = ["rm -rf", "rm -f", "touch", "mv", "cp x", "tee", "sed -i s/a/b/", "truncate -s0", "find", "echo x >", "python3 -c", "install x", "mkdir",
                 "unlink", "cat", "ls", "grep x"]
        words = ["*", "./*", "*/", "?", "[a-z]*", "{a,b}", "$X", "$X/*", "*/*", "~", "~/*", ".", "..", "../*", "./.", "gate/*", "g*", "e*", "l*", ".l*", ".o*",
                 "*/g*", "\"$X\"/*", "'*'", "sub/../*", "../.l*", "./.laiath/*", ".laiath/.o*/*", "`pwd`/*", "$(pwd)/*"]
        denied = missed = 0
        for verb in verbs:
            for word in words:
                for cwd in cwds:
                    cmd = verb + " " + word
                    if GATE._opt_bash_violation(cmd, cwd):
                        denied += 1
                        payload = {"tool_name": "Bash", "tool_input": {"command": cmd}}
                        if cwd:
                            payload["cwd"] = cwd
                        if not GATE._closed_scope(payload):
                            missed += 1
                            self.fail("denied but outside the closed scope: %r in %r" % (cmd, cwd))
        self.assertGreater(denied, 500)
        self.assertEqual(missed, 0)
        for cmd in ("rm -rf *", "rm -rf ./*", "rm -f *"):
            self.assertTrue(GATE._opt_bash_violation(cmd, "/p/proj/.laiath") is None or GATE._closed_scope(
                {"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": "/p/proj/.laiath"}))
            self.assertTrue(GATE._closed_scope({"tool_name": "Bash", "tool_input": {"command": cmd}, "cwd": "/p/proj/.laiath"}), cmd)
        self.assertFalse(GATE._closed_scope({"tool_name": "Bash", "tool_input": {"command": "rm -rf *"}, "cwd": "/p/proj/build"}))

    def test_the_budget_fallback_does_not_raise_out_of_the_handler_r6_ta_1(self):
        # rule: K44 P7.7-budget
        old = (GATE.STEP_FACTOR, GATE.STEP_BASE)
        GATE.STEP_FACTOR, GATE.STEP_BASE = 0, 10
        try:
            why, _ = GATE._opt_bash_analyse("echo a; " * 50 + "echo x > %s/ledger.jsonl" % OPT)          # `_Budget` is caught inside the analysis, never raised out of the handler
        finally:
            GATE.STEP_FACTOR, GATE.STEP_BASE = old
        self.assertTrue(why)            # R1-R1-2: an exhausted budget is judged by the literal scan: a literal owned write is denied

    def test_the_stdin_shell_pass_judges_each_text_once_and_charges_its_index_r6_ta_1(self):
        # rule: K44 P7.7-linear P7.7-budget
        feed = "echo " + "a " * 1500 + " | sh" * 1500                   # one long feed, 1500 shells: judged once per directory, not once per shell
        body = "sh;" * 1500 + "sh <<E\n" + "a\n" * 3000 + "E\n"       # one long heredoc body, 1500 shells on its line
        for cmd in (feed, body):
            why, steps = GATE._opt_bash_analyse(cmd)
            self.assertIsNone(why)
            self.assertLessEqual(steps, 20 * len(cmd), (len(cmd), steps))
        many = "sh;" * 300 + "sh " + "<<E " * 300 + "\n" + "E\n" * 300       # 300 heredocs over 300 segments: the index loop is charged one step each
        self.assertGreaterEqual(GATE._opt_bash_analyse(many)[1], 150000)

    def test_the_deadline_is_disarmed_after_every_analysis_r6_ta_1(self):
        # rule: K44 P7.7-budget
        for fn in (lambda: GATE._opt_bash_analyse("echo a"), lambda: GATE._opt_bash_analyse("x" * 70000)):
            fn()
            self.assertEqual(GATE._DEADLINE[0], float("inf"))

    def test_an_unresolved_cd_with_a_wildcard_word_is_allowed_r6_ta_9(self):
        # rule: K44
        # round 7: the base of the write is unknown, so the operand does not literally name owned state: allowed (no deny, so no closed-scope check)
        for cmd in ('cd "$P" && echo y | printf x | tee led*', "cd `pwd` && tee l?dger.jsonl", 'cd ~ && sh -c "tee e*"'):
            self.assertIsNone(GATE._opt_bash_violation(cmd, PROJ), cmd)


if __name__ == "__main__":
    unittest.main()
