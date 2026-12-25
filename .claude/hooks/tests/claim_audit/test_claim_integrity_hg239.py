#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
HG-239: the integrity guard (`_claim_integrity`, slice S6) denied Bash calls that neither write the claim ledger, the kill-switch file, the seal key or a settings file,
nor launch a guarded agent. Three classes, each with the false-positive commands that are now allowed and the control commands of the same marker that stay denied:

  HEREDOC   the launch scan read the body of a here-document as command lines. A body that is data (a script fed to `python3 -`, a file written by `cat >`, a commit
            message) is no command of the call, so a launch text in it is allowed; a body fed to a shell (`| bash`, `bash <<`, `eval`), a launch outside the body and a
            launch on the command line itself stay denied.
  OPTION    a long option of a program that writes a record (`decide.py record --reason "..."`, `gap_record.py add --observed "..."`) with a value that quotes a launch line
            was read as a nested command. A value of a text option is data; any other option value (`--command`, `--exec`), a positional quoted launch line and a real launch stay denied.
  LOOP      a writer run or a write form after a shell keyword of the same segment (`for a in x; do <cmd>; done`, `if c; then <cmd>`) was read as the program `do` / `then` and let
            through, a variable operand (`flag $a`) included. The command word is now found past the keyword: the run is denied, a headless run included.
  SENTENCE  a quoted positional word that reads as a sentence (`subtasks.py add 'the guard denied claude --agent x'`) was read as a nested command. It is data unless its command
            word runs something (`claude`, a shell, a wrapper, an interpreter given program text) or the text may be fed to a shell; a quoted launch line stays denied.
  MODE      `claim_funnel.py mode` with no `off|full|unset` word only prints the mode (`claim_funnel.py:2329-2337`): allowed. A word that may be the value to write, and every
            run of `flag`, stay denied.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_hg239.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_hg239.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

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
from test_claim_integrity_decision import Base  # noqa: E402

KI = "kernel-design-impl"
LAUNCH = "claude --agent " + KI
FUNNEL = ".laiath/scripts/claim_funnel.py"

# HEREDOC: a here-document body that is data holds a launch text: allowed.
HEREDOC_ALLOWED = [
    "python3 - <<'EOF'\ns=open('t.py').read()\ns=s.replace('''it's''','''%s''')\nEOF" % LAUNCH,                    # the recorded deny: an apostrophe in the body made the scan flat
    "mkdir -p d && cd d && cat > p.py <<'EOF'\nimport subprocess\nsubprocess.run('%s -p it\\'s'.split())\nEOF\npython3 p.py" % LAUNCH,
    "cat > notes.md <<EOF\nit's %s\nEOF" % LAUNCH,                                                              # unquoted delimiter, no substitution in the body
    "git commit -m \"$(cat <<'EOF'\nfix: it's quoted: %s\n\nmore\nEOF\n)\"" % LAUNCH,                          # a commit message through a substitution
    "cat <<-EOF\n\t%s\n\tEOF" % LAUNCH,                                                                          # the `<<-` form with tab-indented delimiter
    "cat <<'EOF'\n%s" % LAUNCH,                                                                                  # unclosed: the shell reads to the end of the text
    "cat <<'A' <<'B'\n%s\nA\n%s\nB" % (LAUNCH, LAUNCH),                                                         # two bodies of one line
    "cat > \"$f\" <<'EOF'\n%s\nEOF" % LAUNCH,                                                                  # a variable file name is no command word
]
# the same texts where the body is, or may be, a command: denied
HEREDOC_DENIED = [
    "cat <<EOF | bash\n%s\nEOF" % LAUNCH,
    "bash <<'EOF'\n%s\nEOF" % LAUNCH,
    "sh <<EOF\n%s\nEOF" % LAUNCH,
    "xargs -0 sh -c <<'EOF'\n%s\nEOF" % LAUNCH,
    "eval \"$(cat <<'EOF'\n%s\nEOF\n)\"" % LAUNCH,
    "cat <<EOF\n$(%s)\nEOF" % LAUNCH,                                                                            # an unquoted body still runs a substitution
    "cat <<EOF\n`%s`\nEOF" % LAUNCH,
    "cat <<'EOF'\nx\nEOF\n%s" % LAUNCH,                                                                          # a launch after the body
    "cat <<EOF\nx\nEOF\n%s -p hi" % LAUNCH,
    "%s <<'EOF'\nprompt\nEOF" % LAUNCH,                                                                          # a launch on the command line of the heredoc
    "echo \"x <<EOF\"\n%s\nEOF" % LAUNCH,                                                                        # `<<` inside a quoted run is no operator
    "echo hi # <<EOF\n%s\nEOF" % LAUNCH,                                                                         # nor in a comment
    "cat <<<x\n%s" % LAUNCH,                                                                                     # a here-string has no body
    "echo $((1<<n))\n%s" % LAUNCH,                                                                              # a shift in arithmetic is no operator
    "(( x=1<<n ))\n%s" % LAUNCH,
    "echo \\<<EOF\n%s\nEOF" % LAUNCH,                                                                          # an escaped `<`
    "cat <<E\"O\"F\nx\nEOF\n%s" % LAUNCH,                                                                       # a delimiter the shell reads differently
    "cat <<'EOF'x\nbody\nEOFx\n%s\nEOF" % LAUNCH,
    "echo 'foo\n<<EOF\n'\n%s\nEOF" % LAUNCH,                                                                   # a quote left open on an earlier line
] + ["cat <<'EOF' | %s\n%s\nEOF" % (x, LAUNCH) for x in ("$SHELL", "${SHELL}", "/bin/ba?h", "ba\"s\"h", "rbash", "env $SHELL")]    # a shell named at run time or spelled with quotes

# OPTION
OPTION_ALLOWED = [
    "python3 .laiath/scripts/decide.py record --id d-x --reason \"the guard denied '%s' text\"" % LAUNCH,
    "python3 .laiath/scripts/gap_record.py add --area hooks --observed \"a heredoc held %s\" --cause c" % LAUNCH,
    "python3 .laiath/scripts/decide.py record --note='%s' --id d-y" % LAUNCH,
    "tool --evidence 'run: %s' --subject 'x'" % LAUNCH,
]
OPTION_DENIED = [
    "tool --command '%s'" % LAUNCH,
    "tool --exec='%s'" % LAUNCH,
    "tool --run '%s'" % LAUNCH,
    "tool --reason ok bash -c '%s'" % LAUNCH,                                                                    # a shell command text after the option
    "ssh host '%s'" % LAUNCH,
    "subtasks.py add '%s'" % LAUNCH,                                                                             # positional quoted text of an unknown program stays read as a command
    "tool --reason x && %s" % LAUNCH,
    "tool --agent=" + KI,
    "tool --reason \"$(%s)\"" % LAUNCH,                                                                        # a substitution in the value is run
    "tool --reason=\"$(%s)\"" % LAUNCH,
    "tool --reason \"`%s`\"" % LAUNCH,
    "tool --reason '$(%s)'" % LAUNCH,                                                                            # the quoted decoy is read as a run too (accepted cost)
]
# MODE
MODE_ALLOWED = [
    "python3 %s mode" % FUNNEL, "python3 -I %s mode" % FUNNEL, "python3 %s mode --root /x/y" % FUNNEL, "python3 %s mode --root=/x" % FUNNEL,
    "python3 %s mode 2>&1 | head -n 4" % FUNNEL, "python3 %s mode >/dev/null 2>&1" % FUNNEL,
    "python3 %s mode >& off" % FUNNEL, "python3 %s mode & off" % FUNNEL,                                          # the query runs; `off` is a file name or the next command
    "git grep -n LAIATH_CLAIM_AUDIT -- CLAUDE.md | head -n 8; echo \"env=${LAIATH_CLAIM_AUDIT:-unset}\"; python3 %s mode 2>&1 | head -n 4" % FUNNEL,
]
MODE_DENIED = [
    "python3 %s mode off" % FUNNEL, "python3 %s mode full" % FUNNEL, "python3 %s mode unset" % FUNNEL, "python3 %s mode $m" % FUNNEL,
    "python3 %s mode \"$m\"" % FUNNEL, "python3 %s mode --root /x off" % FUNNEL, "python3 %s mode --root $d" % FUNNEL,
    "python3 %s mode --root $(pwd) off" % FUNNEL, "python3 %s mode > out.txt" % FUNNEL, "python3 .laiath/scripts/claim_f*nnel.py mode",
    "python3 %s mode `echo off`" % FUNNEL, "python3 %s mode $(echo off)" % FUNNEL, "env LAIATH_X=1 python3 %s mode off" % FUNNEL,
    "python3 %s mode 2>&1 off" % FUNNEL, "python3 %s mode 2>&1 full" % FUNNEL, "python3 %s mode >&2 off" % FUNNEL, "python3 %s mode 1>&2 full" % FUNNEL,
    "python3 %s mode &>/dev/null off" % FUNNEL, "python3 %s mode &> x off" % FUNNEL, "python3 %s mode 2>&1 --root /x off" % FUNNEL,
    "python3 %s mode >&- off" % FUNNEL, "python3 %s mode 2>&- full" % FUNNEL, "python3 %s mode >&$x off" % FUNNEL, "python3 %s mode >&\"2\" off" % FUNNEL,
    "python3 %s mode >&file off" % FUNNEL, "python3 %s mode >&${n} unset" % FUNNEL,                               # the redirection word is joined to `&`; `off` is the value
]
# FLAG and the approval hook: the real writers stay denied; the status poll loop of the approval deny is allowed
FLAG_DENIED = [
    "python3 %s flag status --root $d" % FUNNEL, "python3 %s flag S2 --minutes 5 --reason aaaaaaaaaaaaaaaaaa" % FUNNEL,
    "d=$(mktemp -d); python3 -I %s flag status --root $d" % FUNNEL,
    "for a in \"S2 --minutes 5\"\ndo\npython3 -I %s flag $a --root $D\ndone" % FUNNEL,
    "python3 %s flag off" % FUNNEL, "python3 .claude/hooks/claim-bypass-approval.py < x.json",
]
STATUS_LOOP_ALLOWED = [
    "for i in $(seq 1 45); do st=$(python3 %s status c199 2>&1 | sed -n 2p); case \"$st\" in *REGISTERED*|*PENDING*) sleep 3;; *) break;; esac; done" % FUNNEL,
    "grep -n 'def kill_switch_write' -A25 .claude/hooks/_claim_ledger.py | head -45",
    "git add .claude/hooks/_claim_ledger.py %s" % FUNNEL,
]
# LOOP: a loop or branch body holds the writer run or the write form: denied (the variable operand is unknown at scan time)
LOOP_DENIED = [
    "for a in S6; do python3 -I %s flag $a --minutes 5 --reason aaaaaaaaaaaaa; done" % FUNNEL,
    "for a in x; do python3 %s flag $a --minutes 5 --reason aaaaaaaaaa; done" % FUNNEL,
    "for a in x; do python3 %s flag \"$a\"; done" % FUNNEL,
    "x=1; for a in S6 S2; do python3 %s flag $a; done" % FUNNEL,
    "while true; do python3 %s flag S2; done" % FUNNEL,
    "if true; then python3 %s flag S2 --minutes 5 --reason aaaaaaaaaaaaaaaa; fi" % FUNNEL,
    "{ python3 %s flag S2; }" % FUNNEL,
    "! python3 %s flag S2" % FUNNEL,
]
LOOP_MODE_DENIED = ["for a in x; do python3 %s mode $a; done" % FUNNEL, "if true; then python3 %s mode off; fi" % FUNNEL]
LOOP_WRITE_DENIED = ["for a in x; do rm -rf .laiath/.claim-ledger; done", "if true; then rm -rf .laiath/.claim-ledger; fi", "{ rm -rf .laiath/.claim-ledger; }",
                     "! rm .laiath/.claim-gates-off", "if true; then bash -c 'rm .laiath/.claim-gates-off'; fi"]
LOOP_ALLOWED = ["for a in x; do echo hi; done", "for a in x; do python3 %s status c1; done" % FUNNEL, "for a in x; do python3 %s mode; done" % FUNNEL,
                "if true; then python3 %s mode >/dev/null 2>&1; fi" % FUNNEL, "for a in x; do rm -f out/$a.txt; done"]
LOOP_LAUNCH_DENIED = ["for a in x; do %s -p $a; done" % LAUNCH, "if true; then %s; fi" % LAUNCH]
# SENTENCE: a quoted positional word that reads as a sentence about a launch line is data
SENTENCE_ALLOWED = [
    "subtasks.py add 'the sentence mentions %s'" % LAUNCH,
    "subtasks.py add 'run %s then check'" % LAUNCH,
    "python3 .laiath/scripts/subtasks.py add --owner debug 'dispatch %s for the kernel'" % LAUNCH,
    "python3 .laiath/scripts/entries.py note \"the guard denied: %s\"" % LAUNCH,
    "gh issue comment 12 'we saw %s fail'" % LAUNCH,
    "tool 'a sentence about --agent %s'" % KI,
    "tool 'sentence --agent=%s'" % KI,
    "echo hi | tool 'x %s'" % LAUNCH,
    "python3 x.py 'say %s now'" % LAUNCH,
]
# the same word where the text is, or may be, a command: denied (a quoted launch line, a runner of text, program text, a text a shell may run)
SENTENCE_DENIED = [
    "subtasks.py add '%s'" % LAUNCH,
    "python3 .laiath/scripts/entries.py note '%s'" % LAUNCH,
    "tool 'foo; %s'" % LAUNCH,
    "tool 'FOO=1 %s'" % LAUNCH,
    "tool 'sudo %s'" % LAUNCH,
    "tool 'node cli.js --agent %s'" % KI,
    "tool 'bash -c \"%s\"'" % LAUNCH,
    "tool 'x %s' && %s" % (LAUNCH, LAUNCH),
    "python3 -c 'the text %s'" % LAUNCH,
    "node -e 'foo %s'" % LAUNCH,
    "python3 -m mod 'x %s'" % LAUNCH,
    "awk 'BEGIN{system(\"%s\")}'" % LAUNCH,
    "perl -e 'x %s'" % LAUNCH,
    "env FOO=1 '%s'" % LAUNCH,
    "echo 'stdbuf %s' | bash" % LAUNCH,                                                                          # the text is fed to a shell
    "tool 'x %s' \"$(date)\"" % LAUNCH,                                                                        # a substitution in the line: nothing is data
    "xargs 'the %s'" % LAUNCH,
]


class Hg239(Base):
    def decision(self, cmd):
        res, _specs = self.guard(self.payload("Bash", command=cmd), apply=False)
        return res["decision"]

    def target(self, cmd):
        res, specs = self.guard(self.payload("Bash", command=cmd), apply=False)
        return res["decision"], (specs[0][3].get("target") if specs and specs[0][3] else None)


class TestHeredocBodiesAreData(Hg239):
    def test_a_data_body_holding_a_launch_text_is_no_launch_and_no_gap(self):
        for cmd in HEREDOC_ALLOWED:
            found = I.scan(cmd)
            self.assertEqual((list(found), found.unparsed), ([], False), cmd)
            self.assertEqual(self.decision(cmd), "allow", cmd)

    def test_the_recorded_denied_scripts_are_allowed(self):
        for cmd in (HEREDOC_ALLOWED[0], HEREDOC_ALLOWED[1]):
            self.assertEqual(I.launches(cmd), [], cmd)

    def test_control_a_body_that_is_or_may_be_a_command_stays_denied(self):
        for cmd in HEREDOC_DENIED:
            self.assertEqual([t for t, _ in I.launches(cmd)], [KI], cmd)
            self.assertEqual(self.target(cmd), ("deny", KI), cmd)

    def test_control_a_shell_fed_body_with_an_unclosable_quote_is_still_a_recorded_gap(self):
        cmd = "cat <<EOF | bash\nit's --agent x\nEOF"
        found = I.scan(cmd)
        self.assertEqual((list(found), found.unparsed), ([], True))

    def test_the_view_keeps_the_text_when_nothing_is_dropped(self):
        for cmd in ("ls -la", "cat <<<x", "echo hi # <<EOF\nx\nEOF", "cat <<EOF\n$(date)\nEOF",
                    "echo it's\ncat <<'EOF'\nx\nEOF",                                                          # a quote left open on an earlier line keeps the body (accepted cost)
                    "cat " + "<<a " * (I.HEREDOC_OPS_MAX + 1) + "\nx\na"):                                        # more operators than the cap: scanned flat
            self.assertEqual(I._launch_view(cmd), cmd)

    def test_many_operators_cost_a_flat_scan(self):
        for n in (16000, 62500):                                                                                    # 64 KB and 250 KB, under `PARSE_MAX`
            cmd = "cat " + "<<a " * n + "\nx\na\n--agent x"
            t0 = time.monotonic()
            found = I.scan(cmd)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 5.0, n)
            self.assertIsInstance(found, I._Found)                                                                  # `--agent x` is no guarded type: the call returns


class TestTextOptionValuesAreData(Hg239):
    def test_the_value_of_a_text_option_is_no_nested_command(self):
        for cmd in OPTION_ALLOWED:
            found = I.scan(cmd)
            self.assertEqual((list(found), found.unparsed), ([], False), cmd)
            self.assertEqual(self.decision(cmd), "allow", cmd)

    def test_control_any_other_value_and_a_real_launch_stay_denied(self):
        for cmd in OPTION_DENIED:
            self.assertEqual([t for t, _ in I.launches(cmd)], [KI], cmd)
            self.assertEqual(self.target(cmd), ("deny", KI), cmd)


class TestModeQueryIsReadOnly(Hg239):
    def test_mode_with_no_value_word_only_prints(self):
        for cmd in MODE_ALLOWED:
            self.assertIsNone(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], cmd)
            self.assertEqual(self.decision(cmd), "allow", cmd)

    def test_control_a_word_that_may_be_the_value_and_every_flag_run_stay_denied(self):
        for cmd in MODE_DENIED:
            self.assertEqual(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], "claim_funnel mode", cmd)
            self.assertEqual(self.decision(cmd), "deny", cmd)
        for cmd in FLAG_DENIED:
            self.assertEqual(self.decision(cmd), "deny", cmd)

    def test_the_approval_status_poll_and_plain_reads_are_allowed(self):
        for cmd in STATUS_LOOP_ALLOWED:
            self.assertEqual(self.decision(cmd), "allow", cmd)


class TestLoopBodyIsReadAsACommand(Hg239):
    # HOOK-CHANGE-TRIAGE hook-message-contract: `for a in x; do python3 claim_funnel.py flag $a; done` was allowed because the command word of the segment `do python3 ..` was read as `do`;
    # failure was "allow, expected deny" for the loop form with a variable operand (and with a literal slice, and for `then`, `while`, `{`, `!`); verdict: HOOK-WRONG (test added, no pin changed);
    # evidence: `_verb_index` did not skip the shell keywords that `_command_index` skips, so `_funnel_sub_segment` and `_segment_write` saw the program `do`; action: `_verb_index` skips `LEAD_WORDS`.
    def test_a_writer_run_in_a_loop_or_branch_body_is_denied(self):
        for cmd in LOOP_DENIED:
            self.assertEqual(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], "claim_funnel flag", cmd)
            self.assertEqual(self.decision(cmd), "deny", cmd)

    def test_the_same_loop_stays_denied_in_a_headless_run_for_every_slice(self):
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: a loop body that runs the flag writer is read as a command in a headless run too; verdict: HOOK-WRONG (kept as the contract: the old reading of the loop keyword as the command was the defect);
        # evidence: the loop-body test above, run with the headless variable set; action: test added.
        with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"}):
            for cmd in LOOP_DENIED:
                self.assertEqual(self.decision(cmd), "deny", cmd)
            self.assertEqual(self.decision("python3 %s flag S2 --minutes 5 --reason aaaaaaaaaaaaaaaa" % FUNNEL), "allow")                  # the one simple headless form is unchanged
            self.assertEqual(self.decision("python3 %s flag S6 --minutes 5 --reason aaaaaaaaaaaaaaaa" % FUNNEL), "deny")

    def test_a_mode_writer_or_a_write_form_after_a_keyword_is_denied(self):
        for cmd in LOOP_MODE_DENIED:
            self.assertEqual(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], "claim_funnel mode", cmd)
        for cmd in LOOP_WRITE_DENIED:
            self.assertIn(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], (".claim-ledger", ".claim-gates-off"), cmd)
            self.assertEqual(self.decision(cmd), "deny", cmd)

    # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: a read in a loop body stays allowed and a launch in a loop body is still a launch, while the loop body is now read as a command; verdict: HOOK-WRONG (kept as the contract: the old reading of the loop keyword as the command was the defect);
    # evidence: the loop-body tests above; action: test added.
    def test_control_reads_in_a_loop_stay_allowed(self):
        for cmd in LOOP_ALLOWED:
            self.assertIsNone(I.bash_verdict(cmd, self.root, self.root, self.env)["marker"], cmd)
            self.assertEqual(self.decision(cmd), "allow", cmd)

    def test_control_a_launch_in_a_loop_body_is_still_a_launch(self):
        for cmd in LOOP_LAUNCH_DENIED:
            self.assertEqual([t for t, _ in I.launches(cmd)], [KI], cmd)

    def test_the_command_word_is_found_past_keywords_only_at_the_start(self):
        self.assertEqual(I._verb_index(["do", "python3", "x"]), 1)
        self.assertEqual(I._verb_index(["if", "!", "rm"]), 2)
        self.assertEqual(I._verb_index(["for", "a", "in", "x"]), 0)
        self.assertEqual(I._verb_index(["echo", "do"]), 0)
        self.assertIsNone(I._verb_index(["then"]))


class TestQuotedSentenceIsData(Hg239):
    # HOOK-CHANGE-TRIAGE hook-message-contract: `subtasks.py add 'the sentence mentions claude --agent kernel-design-impl'` was denied: every quoted word with whitespace and `--agent` was read as a command;
    # failure was "deny, expected allow" for a positional sentence; verdict: HOOK-WRONG (test added; the pin `subtasks.py add '<launch line>'` is unchanged and still denied);
    # evidence: the nested text `the sentence mentions ..` has the command word `the`, no program that runs anything; action: `_seg_launches` reads a quoted word of a program that runs nothing as data unless its command word runs something.
    def test_a_sentence_that_mentions_a_launch_is_no_launch(self):
        for cmd in SENTENCE_ALLOWED:
            found = I.scan(cmd)
            self.assertEqual((list(found), found.unparsed), ([], False), cmd)
            self.assertEqual(self.decision(cmd), "allow", cmd)

    def test_control_a_quoted_command_and_a_text_a_shell_may_run_stay_denied(self):
        for cmd in SENTENCE_DENIED:
            self.assertEqual([t for t, _ in I.launches(cmd)], [KI], cmd)
            self.assertEqual(self.target(cmd), ("deny", KI), cmd)

    # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: a plain word as the command word of a quoted text is read as a sentence, and a word that runs something is not; verdict: HOOK-WRONG (kept as the contract: the old reading of every quoted text as a command was the defect);
    # evidence: the checks of the quoted-sentence tests above; action: test added.
    def test_the_command_word_test_reads_a_plain_word_as_a_sentence(self):
        for w in ("the", "run", "We", "denied:", "it's"):
            self.assertTrue(I.PROSE_WORD.fullmatch(w) and not I._is_runner(w), w)
        for w in ("claude", "bash", "env", "xargs", "sudo", "npx", "awk", "node", "python3", "Claude.exe"):
            self.assertTrue(I._is_runner(w) or not I.PROSE_WORD.fullmatch(w), w)
        self.assertFalse(I._runs_args("python3", ["x.py"]))
        self.assertTrue(I._runs_args("python3", ["-c", "x"]))
        self.assertTrue(I._runs_args("node", ["-e", "x"]))


if __name__ == "__main__":
    unittest.main()
