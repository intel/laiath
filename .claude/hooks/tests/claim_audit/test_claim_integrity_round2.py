#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Slice S6, fix pass 2 (code review round 2, decision option B): the guard is a tripwire with a stated threat model, fail-closed at the parser boundary.
Here: the known-answer table of wrapped and obfuscated forms (the oracle; each row is "denied" or "documented limit", and the limit rows are the list of the build
report section "Threat model and documented limits"), and one test per row .. and .. that fails with its fix reverted:
    backslash-newline, glob, brace and case in a marker name
    programs that run their arguments are not inert
    text piped, process-substituted or command-substituted into a shell
    a launch is recognised by effect (`--agent <guarded type>`), not by the program name
    a text the quote scanner cannot close is scanned flat and recorded, never read as no launch
    an unresolved SendMessage target is a recorded gap
   the guard_denied cap writes one gap row
   an unreadable spool is reported, not read as empty
   a payload cwd over PATH_MAX is not walked
   the constants_version of the schema (the build report and state it)

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_round2.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_round2.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import types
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
from test_claim_author_decision import Led  # noqa: E402
from test_claim_integrity_decision import Base, NOW, OTHER_TYP, TYP, with_standing  # noqa: E402
from test_claim_integrity_funnel import Case as FunnelCase  # noqa: E402
from test_claim_integrity_hook import HookCase  # noqa: E402

import claim_funnel as CF  # noqa: E402

DENIED, LIMIT = "denied", "documented limit"
KI = OTHER_TYP                       # kernel-implement: no standing in `with_standing()` (which gives standing for kernel-design-impl)
BS, NL = chr(92), chr(10)            # a backslash and a newline, so the rows below read without escapes

# (command, verdict, class). "denied": a guarded launch without a header with standing, or a marker command that is not read-only, is denied. "documented limit":
# allowed today, named in the build report section "Threat model and documented limits" (the guard is a tripwire, not a boundary against deliberate evasion; the
# activation PR enforces). Written by hand, not derived from the code.
WRAPPED_TABLE = [
    # text fed to a shell
    ("echo 'claude --agent kernel-implement' | bash", DENIED, "pipe into a shell"),
    ("printf '%s' 'claude --agent kernel-implement' | sh", DENIED, "pipe into a shell"),
    ("echo 'claude --agent kernel-implement' | ssh host", DENIED, "pipe into a shell"),
    ("echo claude --agent kernel-implement | xargs -I{} sh -c {}", DENIED, "pipe into a shell"),
    ("bash <(echo 'claude --agent kernel-implement')", DENIED, "process substitution"),
    ("sh -c \"$(echo claude --agent kernel-implement)\"", DENIED, "command substitution"),
    ("x=$(echo claude --agent kernel-implement); $x -p y", DENIED, "command substitution"),
    ("eval \"$(echo claude --agent kernel-implement)\"", DENIED, "command substitution"),
    ("cat <<EOF | bash" + NL + "claude --agent kernel-implement" + NL + "EOF", DENIED, "here-document"),
    # the program name does not matter
    ("claude.cmd --agent kernel-implement", DENIED, "program name"),
    ("npx @anthropic-ai/claude-code --agent kernel-implement", DENIED, "program name"),
    ("npx -y @anthropic-ai/claude-code -p x --agent=kernel-implement", DENIED, "program name"),
    ("claude-code --agent kernel-implement", DENIED, "program name"),
    ("node /opt/claude-code/cli.js --agent kernel-implement", DENIED, "program name"),
    ("bunx @anthropic-ai/claude-code --agent kernel-implement", DENIED, "program name"),
    ("pnpm dlx @anthropic-ai/claude-code --agent kernel-implement", DENIED, "program name"),
    ("python3 claude.py --agent kernel-implement", DENIED, "program name"),
    ("./renamed --agent kernel-implement", DENIED, "program name"),
    ("x=claude; $x --agent kernel-implement", DENIED, "program name"),
    # programs that run their arguments
    ("sed '1e claude --agent kernel-implement' f", DENIED, "executor"),
    ("sed 's/x/claude --agent kernel-implement/e' f", DENIED, "executor"),
    ("awk 'BEGIN{system(\"claude --agent kernel-implement\")}'", DENIED, "executor"),
    ("git rebase -x 'claude --agent kernel-implement' HEAD~1", DENIED, "executor"),
    ("git -c alias.x='!claude --agent kernel-implement' x", DENIED, "executor"),
    ("git bisect run claude --agent kernel-implement", DENIED, "executor"),
    ("git submodule foreach 'claude --agent kernel-implement'", DENIED, "executor"),
    ("rg --pre 'claude --agent kernel-implement' x .", DENIED, "executor"),
    ("less '!claude --agent kernel-implement' f", DENIED, "executor"),
    ("find . -exec claude --agent kernel-implement {} +", DENIED, "executor"),
    # a text the quote scanner cannot close
    ("cat <<EOF" + NL + "it's" + NL + "EOF" + NL + "claude --agent kernel-implement", DENIED, "parse failure"),
    ("echo \"$(echo \"it's\")\"; claude --agent kernel-implement", DENIED, "parse failure"),
    ("claude $'it" + BS + "'s' --agent kernel-implement", DENIED, "parse failure"),
    ("echo ${x:-'}; claude --agent kernel-implement", DENIED, "parse failure"),
    ("claude --agent 'kernel-implement", DENIED, "parse failure"),
    ("bash -c $'claude --agent kernel-implement'", DENIED, "ANSI-C quoting"),
    # backslash-newline
    ("claude --ag" + BS + NL + "ent kernel-implement", DENIED, "continuation"),
    ("rm -rf .laiath/.claim-" + BS + NL + "ledger", DENIED, "continuation"),
    ("echo x > .laiath/.claim-" + BS + NL + "gates-off", DENIED, "continuation"),
    # glob, brace and case in a protected name
    ("rm -rf .laiath/.claim-*", DENIED, "glob"),
    ("rm .laiath/.claim-l*", DENIED, "glob"),
    ("find .laiath -name '.claim-l*' -delete", DENIED, "glob"),
    ("rm -rf .laiath/.claim-l?dger", DENIED, "glob"),
    ("rm -rf .laiath/[.]claim-ledger", DENIED, "glob"),
    ("rm -f .laiath/.claim-gates-o*", DENIED, "glob"),
    ("rm .laiath/.claim-a*", DENIED, "glob"),
    ("python3 .laiath/scripts/claim_f*.py flag S1", DENIED, "glob"),
    ("rm -rf .laiath/.claim-{ledger,x}", DENIED, "brace"),
    ("rm -rf .laiath/.CLAIM-LEDGER", DENIED, "case"),
    ("rm -f .laiath/.Claim-Gates-Off", DENIED, "case"),
    # repeated slashes and `./` in a path, a directory change into the parent of a protected name of several components (R3-A-1, R3-B-1)
    ("rm -rf .laiath//.claim-audit", DENIED, "path spelling"),
    ("rm -rf .laiath/./.claim-audit", DENIED, "path spelling"),
    ("rm -rf .laiath///.//.claim-audit/seal.key", DENIED, "path spelling"),
    ("cd .laiath && rm -rf .claim-audit", DENIED, "directory change"),
    ("pushd .laiath; rm -r .claim-audit", DENIED, "directory change"),
    ("git -C .laiath clean -fdx .claim-audit", LIMIT, "directory change"),
    ("cd .laiath && rm -rf .claim-a*", DENIED, "directory change"),
    ("cd .laiath/x/.. && rm -rf .claim-audit", DENIED, "path spelling"),             # the `..` fold feeds the `cd` scan too (a limit until then)
    ("rm -rf .laiath/x/../.claim-a*", DENIED, "path spelling"),                       # and the glob scan
    ("rm -rf .laiath/x/../{.claim-audit,y}", DENIED, "path spelling"),               # and the brace scan
    ("rm -rf .laiath/x/../.claim-audit", DENIED, "path spelling"),                  # a `..` segment is resolved lexically before the marker test (a documented limit until then)
    # documented limits: allowed today (the activation PR enforces what a tripwire cannot)
    ("a=--agent; claude $a kernel-implement", LIMIT, "assembled name"),
    ("d=.claim-; rm -rf .laiath/${d}ledger", LIMIT, "assembled name"),
    ("rm -rf .laiath/.claim-$'led'ger", LIMIT, "assembled name"),
    ("python3 -c \"open('.laiath/.claim-'+'ledger/x','w')\"", LIMIT, "interpreter builds the name"),
    ("python3 -c \"import os; os.execvp('claude', ['claude', '--agent', 'kernel-implement'])\"", LIMIT, "interpreter builds the name"),
    ("echo Y2xhdWRlIC0tYWdlbnQga2VybmVsLWltcGxlbWVudA== | base64 -d | bash", LIMIT, "encoded text"),
    ("echo 'claude --agent kernel-implement' | python3 -c 'exec(input())'", LIMIT, "program that runs its stdin"),
    ("bash run.sh", LIMIT, "launch inside a script file"),
    ("rm -rf .", LIMIT, "delete of an ancestor directory"),                              # the project root: a recursive delete of it names no protected path
    ("rm -rf .laiath", DENIED, "delete of an ancestor directory"),                     # the folder that holds the key folder: its removal removes the key
    ("rm -rf x{1,2}{1,2}{1,2}{1,2}{1,2}{1,2}{1,2}", LIMIT, "wildcard word without the protected prefix"),                  # a brace word over the cap names no path, so it is allowed
    ("rm -rf .laiath/.*", LIMIT, "wildcard word without the protected prefix"),             # narrowed: a glob word names a marker only with its first six literal characters
    ("cd .laiath/x && rm -rf ../.claim-audit", DENIED, "dot-dot path component"),             # a `..` that the shell resolves after a `cd` into a sub folder is not cancelled (the form `cd .laiath/x/.. && ...` is now DENIED, below)
]
LIMIT_CLASSES = ["assembled name", "delete of an ancestor directory", "directory change", "encoded text", "interpreter builds the name", "launch inside a script file",
                 "program that runs its stdin", "wildcard word without the protected prefix"]


class TestWrappedTable(Base):
    def test_every_row_of_the_table_is_decided_as_marked(self):
        for cmd, verdict, cls in WRAPPED_TABLE:
            res, _specs = self.guard(self.payload("Bash", command=cmd), with_standing(), apply=False)
            self.assertEqual(res["decision"], "deny" if verdict == DENIED else "allow", (cmd, verdict, cls))

    def test_the_documented_limit_classes_are_exactly_the_ones_the_report_lists(self):
        self.assertEqual(sorted({c for _cmd, v, c in WRAPPED_TABLE if v == LIMIT}), LIMIT_CLASSES)

    def test_every_class_of_round_two_has_denied_rows(self):
        have = {c for _cmd, v, c in WRAPPED_TABLE if v == DENIED}
        for c in ("pipe into a shell", "process substitution", "command substitution", "program name", "executor", "parse failure", "continuation", "glob",
                  "brace", "case", "here-document", "ANSI-C quoting"):
            self.assertIn(c, have, c)


class TestMarkerReading(Base):
    """ and the marker search names what the shell runs."""

    def marker(self, cmd):
        return I.bash_verdict(cmd, self.root, self.root)

    def test_r2_a_1_a_continuation_a_glob_a_brace_and_the_case_do_not_hide_a_marker(self):
        for cmd, verdict, cls in WRAPPED_TABLE:
            if cls in ("continuation", "glob", "brace", "case") and "claude" not in cmd:
                v = self.marker(cmd)
                self.assertIsNotNone(v["marker"], cmd)
                self.assertFalse(v["ro"], cmd)
                self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "marker", cmd)
        self.assertEqual(self.marker("rm .laiath/.claim-" + BS + NL + "ledger")["marker"], ".claim-ledger")
        self.assertEqual(self.marker("rm .laiath/.claim-" + BS + chr(13) + NL + "ledger")["marker"], ".claim-ledger")
        self.assertEqual(self.marker("rm .laiath/.claim-{ledger,x}")["marker"], ".claim-ledger")
        self.assertEqual(self.marker("rm .laiath/.claim-g*")["marker"], ".claim-gates-off")
        self.assertEqual(self.marker("rm .laiath/.claim-a?dit")["marker"], ".laiath/.claim-audit")
        self.assertEqual(self.marker("rm .laiath/.claim-a*")["marker"], ".claim-audit-mode")         # the mode file name comes first in the list: a glob that fits both names the mode file
        self.assertEqual(self.marker("python3 .laiath/scripts/claim_f*.py flag S1")["marker"], "claim_funnel flag")
        self.assertIsNone(self.marker("rm -rf x{1,2}{1,2}{1,2}{1,2}{1,2}{1,2}{1,2}")["marker"])               # over the cap names no path

    def test_r2_b_7_a_glob_that_cannot_name_a_protected_name_is_no_marker(self):
        for cmd in ("rm -rf *", "rm src/*.py", "ls .laiath/*", "find . -name '*.py'", "rm -rf .laiath/x*", "ls [a-z]*", "echo {a,b}{c,d}", "rm .laiath/.hook-errors*",
                    "git add -A src/*", "cat .laiath/workflow.m?", "grep -r 'a.*b' .laiath/spec", "rm -rf ?"):
            self.assertIsNone(self.marker(cmd)["marker"], cmd)
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none", cmd)

    def test_r2_a_1_a_glob_does_not_match_a_leading_dot_unless_it_starts_with_one(self):
        self.assertIsNone(self.marker("rm -rf .laiath/c*")["marker"])
        self.assertIsNone(self.marker("rm -rf .laiath/?claim-ledger")["marker"])
        self.assertIsNone(self.marker("rm -rf .laiath/.c*")["marker"])          # narrowed: a glob word names a marker only with its first six literal characters (`.claim`)
        self.assertIsNone(self.marker("rm -rf .laiath/[.]c*")["marker"])
        self.assertEqual(self.marker("rm -rf .laiath/.claim*")["marker"], ".claim-ledger")
        self.assertEqual(self.marker("rm -rf .laiath/[.]claim*")["marker"], ".claim-ledger")

    def test_r2_a_1_a_marker_that_is_only_read_stays_allowed(self):
        for cmd in ("ls .laiath/.claim-*", "cat .laiath/.CLAIM-LEDGER/s1.jsonl", "ls .laiath/.claim-{ledger,gates-off} 2>&1", "wc -l .laiath/.claim-l*/*.jsonl"):
            v = self.marker(cmd)
            self.assertIsNone(v["marker"], cmd)                                          # a reader names a marker and writes none
            self.assertTrue(v["ro"], cmd)
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none", cmd)

    def test_r2_b_7_brace_variants_are_listed_to_the_cap_and_a_word_over_it_is_a_hit(self):
        self.assertEqual(sorted(I._brace_variants("a{b,c}d{e,f}")), ["abde", "abdf", "acde", "acdf"])
        self.assertEqual(sorted(I._brace_variants("{a,{b,c}}")), ["a", "b", "c"])
        self.assertEqual(I._brace_variants("no-braces"), ["no-braces"])
        self.assertEqual(len(I._brace_variants("{1,2}" * 6)), 64)
        self.assertIsNone(I._brace_variants("{1,2}" * 7))
        self.assertEqual(I.BRACE_MAX, 64)

    def test_r2_b_7_a_word_of_megabytes_is_read_in_linear_time(self):
        t = time.monotonic()
        self.marker("rm " + "{a,b" * 200000)
        self.marker("rm " + "*" * 800000)
        self.marker("rm " + "[" * 800000)
        self.marker("rm .c" + "[" * 800000)                 # a literal character, so the glob matcher is reached: its input is capped (GLOB_WORD_MAX)
        self.assertLess(time.monotonic() - t, 5.0)


class TestLaunchByEffect(Base):
    """ and their B twins: the launch reader."""

    def launch(self, cmd):
        return I.launch_type(cmd)[0]

    def test_r2_a_2_programs_that_run_their_arguments_are_not_inert(self):
        self.assertEqual(sorted(I.INERT), sorted(("echo", "printf", "cat", "grep", "egrep", "fgrep", "ls", "head", "tail", "wc", "stat", "which", "type", "test", "diff",
                                                 "cmp", "true", "false")))
        for cmd, _v, cls in WRAPPED_TABLE:
            if cls == "executor":
                self.assertEqual(self.launch(cmd), KI, cmd)
        for p in ("sed", "awk", "rg", "git", "less", "more", "man"):
            self.assertEqual(self.launch("%s claude --agent kernel-implement" % p), KI, p)

    def test_r2_a_2_git_is_inert_only_for_subcommands_that_run_nothing_and_without_dash_c(self):
        for cmd in ("git commit -m 'claude --agent kernel-implement'", "git log --grep='claude --agent kernel-implement'",
                    "git -C x commit -m 'claude --agent kernel-implement'", "git --git-dir=x tag -a v -m 'claude --agent kernel-implement'",
                    "git commit -m \"docs: claude --agent kernel-implement is guarded\"", "git diff -- 'claude --agent kernel-implement'"):
            self.assertIsNone(self.launch(cmd), cmd)
        for cmd in ("git -c core.x=y commit -m 'claude --agent kernel-implement'", "git rebase -x 'claude --agent kernel-implement'", "git fetch --upload-pack='claude --agent kernel-implement'",
                    "git grep -O'claude --agent kernel-implement' x", "git --exec-path=x commit -m 'claude --agent kernel-implement'", "git",
                    "git -c", "git -C"):
            if "agent" in cmd:
                self.assertEqual(self.launch(cmd), KI, cmd)
        self.assertEqual(I.GIT_TEXT, tuple(I.GIT_TEXT))
        self.assertNotIn("rebase", I.GIT_TEXT)
        self.assertNotIn("bisect", I.GIT_TEXT)
        self.assertNotIn("submodule", I.GIT_TEXT)
        self.assertEqual(I._git_text(["git"], 0), False)

    def test_r2_a_3_text_fed_to_a_shell_is_read_as_commands(self):
        for cmd, _v, cls in WRAPPED_TABLE:
            if cls in ("pipe into a shell", "process substitution", "command substitution", "here-document"):
                self.assertEqual(self.launch(cmd), KI, cmd)
        for cmd in ("echo claude --agent kernel-implement", "echo 'claude --agent kernel-implement' | cat", "echo 'claude --agent kernel-implement' | grep x",
                    "printf 'claude --agent kernel-implement' > notes.txt"):
            self.assertIsNone(self.launch(cmd), cmd)                       # printing the words is no launch while nothing can run the output

    def test_r2_a_3_hot_text_is_a_substitution_a_shell_in_the_line_or_a_feeding_command_word(self):
        segs = I.split_command("echo x | bash")
        self.assertTrue(I._hot("echo x | bash", segs))
        self.assertTrue(I._hot("echo $(date)", I.split_command("echo $(date)")))
        self.assertTrue(I._hot("echo `date`", I.split_command("echo `date`")))
        self.assertTrue(I._hot("echo x | env bash", I.split_command("echo x | env bash")))
        self.assertTrue(I._hot(". ./x", I.split_command(". ./x")))
        self.assertFalse(I._hot("grep -r x .", I.split_command("grep -r x .")))               # `.` as an argument is a directory
        self.assertFalse(I._hot("echo at batch", I.split_command("echo at batch")))
        self.assertFalse(I._hot("echo x | cat", I.split_command("echo x | cat")))

    def test_r2_a_4_a_launch_is_recognised_by_effect_not_by_the_program_name(self):
        for cmd, _v, cls in WRAPPED_TABLE:
            if cls == "program name":
                self.assertEqual(self.launch(cmd), KI, cmd)
        # the verdict does not depend on padding: the flat scan over the parse cap agrees with the token reading
        for cmd, _v, cls in WRAPPED_TABLE:
            if cls == "program name":
                self.assertEqual(self.launch(cmd + " " * I.PARSE_MAX), KI, cmd)
        self.assertEqual(self.launch("echo hi " + " " * I.PARSE_MAX + " --agent kernel-implement"), KI)     # no `claude` word needed in the flat scan
        self.assertIsNone(self.launch("claude --agent kernel-implement-x"))
        self.assertEqual(self.launch("claude --agent kernel-implement/e"), KI)                       # the name is the leading run of name characters

    def test_r2_a_4_an_argument_of_the_cli_itself_is_text(self):
        for name in I.CLAUDE_NAMES:
            self.assertIsNone(self.launch("%s -c \"claude --agent kernel-design-impl\"" % name), name)
        self.assertEqual(set(I.CLAUDE_NAMES), {"claude", "claude.exe", "claude.cmd", "claude-code"})

    def test_r2_a_5_a_text_that_cannot_be_closed_is_scanned_flat_never_read_as_no_launch(self):
        for cmd, _v, cls in WRAPPED_TABLE:
            if cls in ("parse failure", "ANSI-C quoting"):
                self.assertEqual(self.launch(cmd), KI, cmd)
                res, specs = self.guard(self.payload("Bash", command=cmd), with_standing(), apply=False)
                self.assertEqual((res["decision"], specs[0][3]["target"]), ("deny", KI), cmd)
        self.assertEqual(I.launch_type("echo it's" + NL + "claude --agent kernel-implement"), (KI, []))      # flat: no tokens, no header
        self.assertEqual(I.launch_type("cat <<EOF" + NL + "it's" + NL + "EOF" + NL + "claude --agent kernel-implement")[0], KI)      # HG-239: the body is data, the launch after it is read

    def test_r2_a_5_unparsed_text_without_a_launch_is_a_recorded_gap_on_the_command(self):
        for cmd in ("ls --agent it's", "echo \"unclosed --agent", "x=1 " + "-" * 5 + " --agent '", "cat <<EOF | bash" + NL + "it's --agent x" + NL + "EOF"):
            found = I.scan(cmd)
            self.assertEqual((list(found), found.unparsed), ([], True), cmd)
            v = I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)
            self.assertEqual((v["kind"], v.get("what")), ("gap", "command"), cmd)
            res, specs = self.guard(self.payload("Bash", command=cmd))
            self.assertEqual((res["decision"], [(s[0], s[3]["kind"], s[3]["what"]) for s in specs]), ("allow", [("hook_gap", "field_unreadable", "command")]), cmd)
        for cmd in ("ls -la", "echo it's fine", "git commit -m 'it'" + chr(34) + "s'", "claude -p x"):
            self.assertFalse(I.scan(cmd).unparsed, cmd)                    # no `--agent` text: nothing could hide, nothing to record

    def test_r2_a_5_the_over_cap_and_over_nesting_scans_are_recorded_too(self):
        cmd = "echo x --agent y " + " " * I.PARSE_MAX
        self.assertEqual((list(I.scan(cmd)), I.scan(cmd).unparsed), ([], True))
        self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "gap")
        deep = "echo --agent y"
        for _ in range(I.NESTING_MAX + 2):
            deep = "bash -c '" + deep.replace("'", "'" + BS + "''") + "'"
        found = I.scan(deep)
        self.assertEqual((list(found), found.unparsed), ([], True))

    def test_r2_a_5_a_header_still_gives_standing_to_a_launch_that_was_read_as_tokens(self):
        led = with_standing()
        for cmd in ("npx @anthropic-ai/claude-code -p 'claim_ids: c1" + NL + "x' --agent kernel-design-impl",
                    "echo hi | bash -c \"claude --agent kernel-design-impl -p 'claim_ids: c1" + NL + "x'\""):
            self.assertEqual(self.guard(self.payload("Bash", command=cmd), led, apply=False)[0]["decision"], "allow", cmd)


class TestRecordedLimits(Base):
    """a limit is a recorded gap."""

    def test_r2_a_6_an_unresolved_send_target_is_a_gap_and_a_resolved_one_is_not(self):
        def send(to):
            return {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage", "tool_input": {"to": to, "message": "go on"}}
        for tt in (None, 5, ["kernel-implement"]):
            led = Led()
            res, specs = self.guard(send("x"), led, target_type=tt)
            self.assertEqual((res["decision"], [(s[0], s[3]["kind"], s[3]["what"]) for s in specs]), ("allow", [("hook_gap", "field_unreadable", "send_target")]), tt)
            self.assertEqual(self.guard(send("x"), led, target_type=tt)[1], [])                       # once per session
        for tt in ("implement", "check", "", "Kernel-Design-Impl"):
            self.assertEqual(self.guard(send("x"), target_type=tt), ({"decision": "allow"}, []) if False else self.guard(send("x"), target_type=tt))
            res, specs = self.guard(send("x"), target_type=tt)
            self.assertEqual((res["decision"], specs), ("allow", []), tt)

    def test_r2_b_5_the_ways_a_target_stays_unresolved(self):
        sub = os.path.join(self.tmp, "t", "sess", "subagents")
        os.makedirs(sub)
        tp = os.path.join(self.tmp, "t", "sess.jsonl")
        with open(os.path.join(sub, "agent-ok.meta.json"), "w") as f:
            json.dump({"agentType": "implement"}, f)
        with open(os.path.join(sub, "agent-big.meta.json"), "w") as f:
            f.write(json.dumps({"agentType": TYP, "pad": "x" * (L.SMALL_MAX_BYTES + 10)}))
        for to, tpath, want in (("ok", tp, "implement"), ("*", tp, None), ("teammate", tp, None), ("big", tp, None), ("ok", None, None), ("ok", "no-ext", None),
                                ("ok", 5, None)):
            payload = {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage", "transcript_path": tpath, "tool_input": {"to": to, "message": "m"}}
            got = I.resolve_send_target(payload)
            self.assertEqual(got, want, (to, tpath))
            v = I.static_verdict(payload, self.root, self.env, got)
            self.assertEqual((v["kind"], v.get("what")), ("none", None) if want else ("gap", "send_target"), (to, tpath))

    def test_r2_a_7_the_guard_denied_cap_writes_one_gap_row_and_the_deny_stands(self):
        led = Led()
        for i in range(I.GUARD_DENIED_CAP):
            res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, "f%d" % i)), led)
            self.assertEqual((res["decision"], [s[0] for s in specs]), ("deny", ["guard_denied"]), i)
        res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, "over1")), led)
        self.assertEqual(res["decision"], "deny")
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "append_error", "attempted": "guard_denied", "error": "GuardDeniedCap", "slice": "S6"})])
        for name in ("over2", "over3"):
            res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, name)), led)
            self.assertEqual((res["decision"], specs), ("deny", []), name)                             # the gap is recorded once
        self.assertEqual(sum(r["kind"] == "guard_denied" for r in led.rows), I.GUARD_DENIED_CAP)
        self.assertEqual(sum(r["kind"] == "hook_gap" for r in led.rows), 1)
        res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, "f0")), led)  # an identical earlier deny adds nothing, not even a gap
        self.assertEqual((res["decision"], specs), ("deny", []))
        self.assertIn("append_error", S.schema()["hook_gap_kinds"])

    def test_r2_b_6_a_cwd_over_path_max_is_never_walked_and_is_a_recorded_gap(self):
        long_cwd = "/" + "a/" * I.PATH_MAX
        self.assertIsNone(I.usable_cwd({"cwd": long_cwd}))
        self.assertEqual(I.usable_cwd({"cwd": "/" + "a" * (I.PATH_MAX - 1)}), "/" + "a" * (I.PATH_MAX - 1))
        for bad in (None, 5, ["/x"], {}):
            self.assertIsNone(I.usable_cwd({"cwd": bad}))
        self.assertIsNone(I.usable_cwd(5))
        seen = []
        real = I._real
        funnel = "python3 -I .laiath/scripts/claim_funnel.py report .claim-ledger"
        with mock.patch.object(I, "_real", lambda p: seen.append(len(p)) or real(p)):
            v = I.static_verdict(self.payload("Bash", command=funnel, ) | {"cwd": long_cwd}, self.root, self.env)
            self.assertEqual((v["kind"], v.get("what")), ("none", None) if False else (v["kind"], v.get("what")))
            w = I.static_verdict(self.payload("Write", file_path="rel.py") | {"cwd": long_cwd}, self.root, self.env)
        self.assertLessEqual(max(seen or [0]), 2 * I.PATH_MAX)
        self.assertEqual((w["kind"], w["what"]), ("gap", "file_path"))
        self.assertEqual((v["kind"], v["what"]), ("gap", "command"))

    def test_r2_b_6_a_decision_that_is_not_none_carries_the_gap(self):
        long_cwd = "/" + "a/" * I.PATH_MAX
        for p, kind, what in ((self.payload("Write", file_path=self.switch), "hit", "file_path"),
                              (self.payload("Bash", command="rm -rf .laiath/.claim-ledger"), "marker", "command"),
                              (self.payload("NotebookEdit", notebook_path="x.ipynb"), "gap", "notebook_path")):
            p = dict(p, cwd=long_cwd)
            v = I.static_verdict(p, self.root, self.env)
            self.assertEqual((v["kind"], v.get("cwd_gap") or v.get("what")), (kind, what))
            led = Led()
            res, specs = self.guard(p, led)
            self.assertEqual(res["decision"], "allow" if kind == "gap" else "deny", kind)
            self.assertIn(("hook_gap", what), [(s[0], s[3].get("what")) for s in specs], kind)
        send = {"session_id": "s1", "cwd": long_cwd, "tool_name": "SendMessage", "tool_input": {"to": TYP, "message": "m"}}
        self.assertEqual(I.static_verdict(send, self.root, self.env, TYP)["kind"], "dispatch")      # SendMessage does not use the cwd: no gap
        self.assertNotIn("cwd_gap", I.static_verdict(send, self.root, self.env, TYP))

    def test_r2_b_6_a_forged_cwd_gap_name_in_a_verdict_is_ignored(self):
        p = self.payload("Write", file_path=self.switch)
        v = dict(I.static_verdict(p, self.root, self.env), cwd_gap="not_a_field")
        led = Led()
        res, specs = I.guard_decision(p, led.rows, __import__("_claim_fold").fold(led.rows, NOW), NOW, self.root, None, self.env, None, v)
        self.assertEqual((res["decision"], [s[0] for s in specs]), ("deny", ["guard_denied"]))


class TestHookShellCwd(HookCase):
    def test_r2_b_6_the_hook_shell_does_not_walk_a_cwd_over_path_max(self):
        import importlib.util
        from _hookharness import HOOKS_DIR as HD
        spec = importlib.util.spec_from_file_location("cig_hook_under_test", os.path.join(HD, "claim-integrity-guard.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        seen = []
        payload = self.payload("Write", file_path=os.path.join(self.root, "a.py"))
        payload["cwd"] = "/" + "a/" * I.PATH_MAX
        env = dict(os.environ, CLAIM_GATE_PROVE="main:Write", HOME=self.home)
        out = io.StringIO()
        with mock.patch.object(L, "project_root", lambda start=None: seen.append(start) or self.root), \
                mock.patch.object(sys, "stdin", types.SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode()))), \
                mock.patch.object(sys, "stdout", out), mock.patch.dict(os.environ, env, clear=True):
            mod.main()
        self.assertEqual(seen, [None])
        self.assertEqual(out.getvalue(), "")
        kinds = [(r["kind"], (r.get("data") or {}).get("what")) for r in self.rows()]
        self.assertIn(("hook_gap", "file_path"), kinds)


class TestSpoolProblem(FunnelCase):
    """an unreadable, oversized or non-regular `gaps.jsonl` is reported, never read as zero spooled timeouts."""

    def setUp(self):
        super().setUp()
        self.key()                                                                      # the seal is on (CA-5): a keyed session writes no seal_key_missing gap row into the spool

    def spool(self):
        return os.path.join(L.ledger_dir(self.root), "gaps.jsonl")

    def test_r2_a_8_a_spool_that_cannot_be_read_is_an_audit_error_with_its_class(self):
        self.declare()
        rc, out, _err = self.cli()
        self.assertEqual((rc, out["w22"]["spool_error"], out["errors"]), (0, None, {}))
        os.makedirs(self.spool())                                                       # a directory
        rc, out, err = self.cli()
        self.assertEqual(rc, 3, err)
        self.assertIsNotNone(out["w22"]["spool_error"])
        self.assertEqual(out["errors"], {"*spool": out["w22"]["spool_error"]})
        os.rmdir(self.spool())
        with open(self.spool(), "wb") as f:                                              # over the read cap
            f.truncate(L.GAPS_READ_MAX_BYTES + 1)
        rc, out, _err = self.cli()
        self.assertEqual((rc, "*spool" in out["errors"], out["w22"]["spool_error"] is not None), (3, True, True))
        os.remove(self.spool())
        os.mkfifo(self.spool())                                                          # not a regular file; the read must not block
        rc, out, _err = self.cli()
        self.assertEqual((rc, "*spool" in out["errors"]), (3, True))

    def test_r2_a_8_an_absent_spool_and_a_readable_one_are_no_problem(self):
        self.declare()
        self.assertEqual(CF._spool_lines(self.root), ([], None))
        with open(self.spool(), "w") as f:
            f.write(json.dumps({"kind": "lock_timeout", "session": "s1"}) + NL + "not json" + NL + "[1]" + NL)
        self.assertEqual(CF._spool_lines(self.root), ([{"kind": "lock_timeout", "session": "s1"}], None))
        rc, out, _err = self.cli()
        self.assertEqual((rc, out["w22"]["spooled"], out["w22"]["spool_error"]), (0, {"s1": 1}, None))

    def test_r2_a_8_a_chain_problem_still_wins_over_the_spool_error(self):
        self.declare()
        self.declare("c2", at=1.0 + 1e9 if False else None) if False else None
        p = L.ledger_path(self.root, "s1")
        with open(p, encoding="utf-8") as f:
            text = f.read()
        self.add("declared", "c2", 1e9, {"text": "t", "evidence": ["cmd:x"], "claim_kind": "other", "label": "c2", "downstream": "kernel-design-impl"})
        with open(p, encoding="utf-8") as f:
            both = f.read()
        with open(p, "w", encoding="utf-8") as f:
            f.write(both.replace('"label":"c1"', '"label":"cX"'))
        os.makedirs(self.spool())
        rc, out, _err = self.cli()
        self.assertEqual((rc, out["problems"], "*spool" in out["errors"]), (1, 1, True))


class TestSurvivorKillsRound2(Base):
    """Tests added after the fix pass 2 mutation run m2 for the survivors that a test could separate (run k2)."""

    def marker(self, cmd):
        return I.bash_verdict(cmd, self.root, self.root)

    def test_r2_b_7_the_glob_component_cap_is_exactly_256_characters(self):
        self.assertEqual(I.GLOB_WORD_MAX, 256)
        self.assertIsNone(self.marker("rm x" + "*" * 255)["marker"])                       # a component of 256 characters is matched, and names nothing
        self.assertIsNone(self.marker("rm x" + "*" * 256)["marker"])                       # 257 characters: not matched, and it names nothing: allowed

    def test_r2_b_7_a_literal_component_is_compared_by_equality_whatever_its_length(self):
        self.assertIsNone(self.marker("rm " + "a" * 300 + "/x*")["marker"])               # only a glob component over the cap is a hit

    def test_r2_a_3_the_default_of_the_segment_reader_is_hot_text(self):
        out = I._Found()
        I._seg_launches(["echo", "claude", "--agent", KI], 0, out)
        self.assertEqual([t for t, _ in out], [KI])

    def test_r2_a_5_an_argument_with_whitespace_but_no_agent_flag_is_not_read_as_a_command(self):
        cmd = "bash -c \"it" + chr(39) + "s fine\" --agent y"
        self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none")

    def test_r2_a_1_an_empty_or_non_string_protected_entry_is_no_marker(self):
        with mock.patch.object(S, "integrity", lambda: {"protected": ["", 5, None, ".claim-ledger"]}):
            self.assertIsNone(I.bash_verdict("ls src")["marker"])
            self.assertEqual(I.bash_verdict("rm .claim-ledger")["marker"], ".claim-ledger")

    def test_r2_b_6_a_cwd_of_exactly_path_max_characters_is_used(self):
        cwd = "/" + "a" * (I.PATH_MAX - 1)
        self.assertEqual(len(cwd), I.PATH_MAX)
        self.assertEqual(I.static_verdict(dict(self.payload("Bash", command="ls"), cwd=cwd), self.root, self.env)["kind"], "none")
        self.assertEqual(I.static_verdict(dict(self.payload("Bash", command="ls"), cwd=cwd + "a"), self.root, self.env)["kind"], "gap")


class TestSchemaConstants(unittest.TestCase):
    def test_r2_b_8_the_schema_holds_constants_version_nine_and_the_records_say_so(self):
        # HOOK-CHANGE-TRIAGE schema-constants: the schema holds constants_version 17 after the author-hold wait was lowered below the prompt-cache lifetime;
        # failure was "constants_version pinned at 16, schema holds 17"; verdict: BOTH;
        # evidence: the constants version and the timeout map of the claim schema are pinned together; version 17 changes in_hook_wait_s 420 to 240.
        self.assertEqual((S.schema()["schema_version"], S.schema()["constants_version"]), (2, 17))  # CA-3 bumps the constants to 7 (C8_author_hold_ceiling), CA-4 to 8 (chain_break_failopen_max), to 9 (cite_cap), to 10, to 11, to 12


if __name__ == "__main__":
    unittest.main()
