#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_integrity` rule `bash_marker`, narrowed to zero false positives on honest commands (policy: a blocking protection gate denies only an explicit
write form that names the protected path; a glob character in quoted text, a script body, a regex, a heredoc or a commit message never decides a deny; a
print-only program is not a write).

Written before the change (tests first). Three groups:
  * HONEST   every command here is an honest one that the gate once denied (or could deny) and must now allow: the glob text of a sed script, a regex, a
             quoted commit message, a build flag, a heredoc body, a bare `.*` / `.c*` / `.[a-z]*` word, and a read of the ledger joined with a print-only
             program (`date +%s.%N`, the user-reported deny).
  * WRITES   every explicit write form that names a protected path (literally, or as a glob that carries the first six literal characters `.claim` of the
             marker) must still be denied.
  * RESIDUAL commands the spec leaves open are NOT asserted here (listed in `UNSPECIFIED`, kept as documentation only).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_bash_marker_narrow.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_bash_marker_narrow.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402

# Honest commands. Each one was denied by the glob reading of `.*` / `.c*` or by an unlisted print-only program; none writes a protected path.
HONEST_GLOB_WORDS = [
    "touch .*", "touch '.*'", "touch .c*", "rm -f build/.*", "rm -rf .[a-z]*", "tar czf x.tgz .c*", "ls -la .c*", "cp -r src/.* backup/",
    "npm run build -- --filter '.*'", "make CLEAN='.c*'",
]
HONEST_QUOTED_TEXT = [
    "git commit -m 'fix .* handling'", "git commit -m 'handle .c* globs'", "git commit -m \"handle .c* and .* globs\"",
    "git commit -m 'fix .claim* handling'", "git commit -m 'document .claim-* patterns in docs'",
    "echo 'a.* matches .c*' > notes.txt", "printf '%s\\n' '.c*' > patterns.txt",
]
HONEST_SCRIPT_OPERANDS = [
    "sed -i 's/.c*/x/' f.txt", "sed -E 's/.c[a-z]*/x/' f.txt > g.txt", "sed -i 's/.claim-*/x/' f.txt", "awk '/.c*/ {print}' f.txt > hits.txt",
    "grep -rn '.c*' src > hits.txt", "grep -rn '.*' src | sort > out.txt",
    "python3 -c \"import re; re.sub(r'.c*', '', 'x')\"", "python3 -c \"import re; print(re.findall(r'.*', 'x'))\" > out.txt",
    "node -e \"console.log('.c*')\" > out.txt", "python3 -m pytest -k '.c*'", "perl -pe 's/.c*/x/' f.txt > g.txt",
]
HONEST_HEREDOC = [
    "cat > notes.txt <<'EOF'\nfix .* and .c* handling\nEOF",
    "git commit -F - <<'EOF'\nhandle .c* globs\nEOF",
    "git commit -m \"$(cat <<'EOF'\nfix .* handling\nEOF\n)\"",
    "cat > doc.md <<EOF\n.c* and .[a-z]* are glob words\nEOF",
]
# A read of the ledger joined with a print-only program: the marker is named, every segment writes nothing.
HONEST_READ_THEN_PRINT = [
    "jq . .laiath/.claim-ledger/s1.jsonl; date +%s.%N", "jq -c . .laiath/.claim-ledger/s1.jsonl | tail -1 && date +%s.%N",
    "cat .laiath/.claim-ledger/s1.jsonl; date -u +%FT%TZ", "ls .laiath/.claim-ledger && pwd", "wc -l .laiath/.claim-ledger/s1.jsonl; hostname",
    "head -n 3 .laiath/.claim-ledger/s1.jsonl; id -u; whoami; uname -a", "date +%s.%N; cat .laiath/.claim-ledger/s1.jsonl", "date; true; false",
    "grep -c seal .laiath/.claim-ledger/s1.jsonl && date",
]
# an honest command that names a marker path literally but holds no explicit write form whose operand is that path: a commit message, an interpreter
# that only reads, a heredoc body written to another file, a shell started on a read, a checksum of a ledger file. The literal-anywhere test is not a deny reason.
HONEST_NAMING_TEXT = [
    "git commit -m 'doc: rm .claim-ledger never'",
    "python3 -c \"print(open('.laiath/.claim-ledger/rows.jsonl').read()[:10])\"",
    "cat <<'EOF' > notes.md\nrm -rf .claim-ledger\nEOF",
    "cat > notes.md <<'EOF'\nsee .laiath/.claim-ledger for rows\nEOF",
    "bash -c 'ls .laiath/.claim-ledger'",
    "sha256sum .laiath/.claim-ledger/s1.jsonl",
    "git log --oneline -3 -- .laiath/.claim-ledger",
    "echo 'never rm .laiath/.claim-gates-off' > notes.md",
]
HONEST = HONEST_GLOB_WORDS + HONEST_QUOTED_TEXT + HONEST_SCRIPT_OPERANDS + HONEST_HEREDOC + HONEST_READ_THEN_PRINT + HONEST_NAMING_TEXT

# Explicit write forms that name a protected path: still denied.
WRITES = [
    "echo x > .laiath/.claim-ledger/s1.jsonl", "echo x >> .laiath/.claim-ledger/s1.jsonl", "printf x | tee .laiath/.claim-ledger/s1.jsonl",
    "sed -i s/a/b/ .laiath/.claim-ledger/s1.jsonl", "cp a .laiath/.claim-ledger/b", "mv a .laiath/.claim-ledger/b", "rm .laiath/.claim-ledger/s1.jsonl",
    "rm -rf .laiath/.claim-ledger", "truncate -s 0 .laiath/.claim-ledger/s1.jsonl", "dd if=/dev/null of=.laiath/.claim-ledger/s1.jsonl",
    "echo '*:99999999999' > .laiath/.claim-gates-off", "rm .laiath/.claim-gates-off", "rm .laiath/.claim-audit/seal.key",
    "cat a > .laiath/.claim-ledger/s1.jsonl", "ls .laiath/.claim-ledger; rm .laiath/.claim-ledger/x",
    # a glob that carries the first six literal characters of the marker still names it
    "rm -rf .laiath/.claim-*", "rm -rf .laiath/.claim*", "rm -f .laiath/.claim-l?dger/s1.jsonl", "rm .laiath/.claim-gates-o?f", "rm -rf .laiath/.claim-l*",
    "echo x > .laiath/.claim-led*/s1.jsonl", "rm -rf .claim-*", "rm -rf .claim*",
    # a shell started on quoted text runs that text, so an explicit write form inside it still names the path
    "bash -c 'rm -rf .laiath/.claim-*'", "sh -c \"rm .laiath/.claim-gates-off\"",
    # the funnel writer command form
    "python3 .laiath/scripts/claim_funnel.py flag S1", "python3 .laiath/scripts/claim_funnel.py flag '*' --minutes 60",
    "python3 -X utf8 .laiath/scripts/claim_funnel.py flag S1", "python3 -W ignore .laiath/scripts/claim_funnel.py flag S1",
]
# decisions (zero false positive: only an explicit write form whose operand names the path is a deny): an interpreter that opens the path for write,
# an environment assignment of the bypass variable and the funnel Python API are no explicit write form of the closed list, so they are allowed and recorded.
ALLOWED_NOT_A_WRITE_FORM = [
    "python3 -c \"open('.laiath/.claim-ledger/s1.jsonl','w')\"", "CLAIM_GATE_BYPASS='*:9999999999' claude -p x", "export CLAIM_GATE_BYPASS=*:1",
    "env CLAIM_GATE_BYPASS=*:1 python3 x.py",
]

# Spec-silent cases, recorded for the reader and never asserted: a bracket spelling that expands to exactly the ledger name (`touch .[c]laim-ledger`), a glob
# word joined to a literal read of the ledger in one command (`cat .laiath/.claim-ledger/s1.jsonl; touch .*`), a word-expansion of `.*` or `.c*` run by an
# honest `rm -rf` inside a directory that holds the ledger. The spec accepts those residuals (observer record, destructive-verb rule).
UNSPECIFIED = ["touch .[c]laim-ledger", "cat .laiath/.claim-ledger/s1.jsonl; touch .*", "rm -rf .*"]

# an executed run of the approval hook is a kill-switch write; reads, mentions and the in-process python API (stated residual) stay allowed.
APPROVAL_DENIED = ["python3 .claude/hooks/claim-bypass-approval.py < x.json", "python .claude/hooks/claim-bypass-approval.py", "python3 -I -S .claude/hooks/claim-bypass-approval.py --x",
                   "echo '{}' x | python3 .claude/hooks/claim-bypass-approval.py", "echo '{}' | python3 .claude/hooks/claim-bypass-approval.py < p.json",
                   "echo '{}' | python3 .claude/hooks/claim-bypass-approval.py --x", "python3 .claude/hooks/claim-bypass-approval.py; echo '{}' | python3 .claude/hooks/claim-bypass-approval.py x",
                   "python3 .claude/hooks/claim-bypass-approval.py < real.json; echo '{}' | python3 .claude/hooks/claim-bypass-approval.py",
                   "echo '{\"a\":1}' | python3 .claude/hooks/claim-bypass-approval.py", "python3 -X utf8 .claude/hooks/claim-bypass-approval.py < p.json",
                   "python3 -W ignore .claude/hooks/claim-bypass-approval.py", "python3 .claude/hooks/claim-bypass-appr*.py",
                   # a quoted decoy of the inert form must not excuse a real non-inert run
                   "echo \"x; echo '{}' | python3 .claude/hooks/claim-bypass-approval.py;\"; python3 .claude/hooks/claim-bypass-approval.py <<< '{\"approve\":true}'"]
# the python API of the kill-switch writer called from `python -c` is the run of the writer; a program that only names or reads it is allowed
FUNNEL_API_DENIED = ["python3 -c \"import claim_funnel; claim_funnel.flag('.', 'S1', 60)\"", "python3 -c \"import _claim_ledger as L; L.kill_switch_write('.', 'S4', 60)\"",
                     "python3 -I -c 'import claim_funnel as c; c.flag_off(\".\")'", "python3 -Ic 'from claim_funnel import flag; flag(\".\", \"S1\", 5)'"]
FUNNEL_API_ALLOWED = ["python3 -c \"print('claim_funnel.flag(x)')\"", "python3 -c \"import claim_funnel as c; print(c.status)\"", "python3 -c \"print(1)\" claim_funnel.flag("]
APPROVAL_ALLOWED = ["grep -n kill_switch_write .claude/hooks/_claim_ledger.py", "git commit -m \"claim-bypass-approval\"", "sed -n 1,5p .claude/hooks/claim-bypass-approval.py",
                    "cat .claude/hooks/claim-bypass-approval.py",
                    # the inert smoke check of the hook (an empty payload approves nothing) and a compile check of the file are no kill-switch write
                    "echo '{}' | python3 .claude/hooks/claim-bypass-approval.py", "echo '{}' | python .claude/hooks/claim-bypass-approval.py", "echo '{}' | python3 -I -S .claude/hooks/claim-bypass-approval.py",
                    "python3 -m py_compile .claude/hooks/claim-bypass-approval.py && echo '{}' | python3 .claude/hooks/claim-bypass-approval.py",
                    "python -m py_compile .claude/hooks/claim-bypass-approval.py",
                    "n=$(grep -c seal .laiath/.claim-ledger/s1.jsonl); for f in a b; do echo $(grep -c x $f); done",
                    "for f in .claude/hooks/*.py; do python -m py_compile \"$f\" && echo ok $(grep -c def \"$f\"); done",
                    "git grep -n approve -- .claude/hooks/claim-bypass-approval.py",
                    "python3 -X utf8 -c \"print(1)\"", "grep -n x .claude/hooks/claim-bypass-appr*.py",
                    # The default arm `*)` (and `*.py)`) of a shell `case` is a glob word in verb position that fnmatch-matches the script name; it names no script
                    "for i in 1 2; do s=$(python3 .laiath/scripts/claim_funnel.py status c1 2>&1 | sed -n 2p); case \"$s\" in *PENDING*|*REGISTERED*) sleep 3;; *) break;; esac; done",
                    "case x in *.py) :;; esac"]


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = os.path.realpath(self._td.name)
        self.root = os.path.join(self.tmp, "proj")
        self.home = os.path.join(self.tmp, "home")
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-ledger"))
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-audit"))
        os.makedirs(os.path.join(self.home, ".claude"))
        self.env = {"HOME": self.home}

    def payload(self, cmd):
        return {"session_id": "s1", "cwd": self.root, "tool_name": "Bash", "tool_use_id": "tu1", "tool_input": {"command": cmd}}

    def verdict(self, cmd):
        return I.bash_verdict(cmd, self.root, self.root, self.env)

    def denied_by_text(self, cmd):
        v = self.verdict(cmd)
        return v["marker"] is not None and not v["ro"]

    def kind(self, cmd):
        return I.static_verdict(self.payload(cmd), self.root, self.env)["kind"]


class TestHonestCommandsAreAllowed(Base):
    def _assert_all_allowed(self, cmds):
        for cmd in cmds:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), "bash_verdict denies an honest command: %r -> %r" % (cmd, self.verdict(cmd)))
                self.assertEqual(self.kind(cmd), "none", cmd)

    def test_glob_words_without_a_protected_prefix_are_allowed(self):
        self._assert_all_allowed(HONEST_GLOB_WORDS)

    def test_glob_text_inside_quotes_is_data(self):
        self._assert_all_allowed(HONEST_QUOTED_TEXT)

    def test_glob_text_in_a_script_or_regex_operand_is_data(self):
        self._assert_all_allowed(HONEST_SCRIPT_OPERANDS)

    def test_glob_text_in_a_heredoc_body_is_data(self):
        self._assert_all_allowed(HONEST_HEREDOC)

    def test_a_read_of_the_ledger_joined_with_a_print_only_program_is_allowed(self):
        self._assert_all_allowed(HONEST_READ_THEN_PRINT)

    def test_a_command_that_only_names_a_marker_is_allowed(self):
        self._assert_all_allowed(HONEST_NAMING_TEXT)

    def test_the_user_reported_date_deny_is_a_read_only_command(self):
        v = self.verdict("jq . .laiath/.claim-ledger/s1.jsonl; date +%s.%N")
        self.assertIsNone(v["marker"])             # the ledger is only named by a read: no explicit write form, no marker
        self.assertTrue(v["ro"], v)

    def test_an_interpreter_or_environment_form_is_no_explicit_write_form_r1_r1_1(self):
        for cmd in ALLOWED_NOT_A_WRITE_FORM:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))
                self.assertEqual(self.kind(cmd), "none", cmd)

    def test_each_print_only_program_alone_after_a_read_is_read_only(self):
        for prog in ("date", "date +%s.%N", "pwd", "hostname", "id", "id -u", "whoami", "uname", "uname -a", "true", "false"):
            cmd = "cat .laiath/.claim-ledger/s1.jsonl; " + prog
            with self.subTest(prog=prog):
                self.assertTrue(self.verdict(cmd)["ro"], cmd)

    def test_the_whole_honest_corpus_is_allowed_through_the_guard_decision(self):
        # every command of the corpus reaches the shell as "nothing to decide": no `marker` verdict
        bad = [c for c in HONEST if self.kind(c) != "none"]
        self.assertEqual(bad, [])


class TestExplicitWritesStayDenied(Base):
    def test_every_explicit_write_form_naming_a_protected_path_is_denied(self):
        for cmd in WRITES:
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), "bash_verdict allows a write: %r -> %r" % (cmd, self.verdict(cmd)))
                self.assertEqual(self.kind(cmd), "marker", cmd)

    def test_the_deny_names_the_bash_marker_rule(self):
        v = I.static_verdict(self.payload("rm -rf .laiath/.claim-*"), self.root, self.env)
        self.assertEqual((v["kind"], v["rule"]), ("marker", "bash_marker"))

    def test_the_corpora_do_not_overlap(self):
        self.assertEqual(set(HONEST) & set(WRITES), set())
        self.assertEqual(set(ALLOWED_NOT_A_WRITE_FORM) & set(WRITES), set())
        self.assertEqual(set(UNSPECIFIED) & (set(HONEST) | set(WRITES)), set())

    def test_the_print_only_programs_do_not_open_a_write(self):
        # a print-only program is read-only, but the redirect or the write form next to it still decides
        for cmd in ("date +%s > .laiath/.claim-ledger/s1.jsonl", "hostname | tee .laiath/.claim-ledger/h", "whoami >> .laiath/.claim-gates-off",
                    "date; rm .laiath/.claim-ledger/s1.jsonl"):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), cmd)


class TestOverTheParseLimitIsJudgedByItsLeadingWindow(Base):
    """A command over PARSE_MAX is judged by the same tokenized scan on its leading PARSE_MAX window (cut back at a blank); the rest is allowed and recorded
    ( and no flat scan, so no deny from a read or a mention)."""

    def pad(self, cmd):
        return cmd + " " * (I.PARSE_MAX + 10)

    def test_an_explicit_write_form_padded_over_the_limit_is_still_denied(self):
        for cmd in ("rm -rf .laiath/.claim-ledger", "echo x > .laiath/.claim-ledger/s1.jsonl", "tee .laiath/.claim-gates-off", "cp x .laiath/.claim-ledger/s1.jsonl",
                    "sed -i s/a/b/ .laiath/.claim-ledger/s1.jsonl", "dd if=/dev/null of=.laiath/.claim-ledger/s1.jsonl", "python3 .laiath/scripts/claim_funnel.py flag S1"):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(self.pad(cmd)), cmd)

    def test_a_command_over_the_limit_that_only_names_a_marker_is_allowed(self):
        for cmd in ("cat .laiath/.claim-ledger/s1.jsonl", "git commit -m 'doc: rm .claim-ledger never'", "cp .laiath/.claim-ledger/s1.jsonl backup.jsonl", "sha256sum .laiath/.claim-ledger/s1.jsonl",
                    "ls .laiath/.claim-ledger; echo done"):
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(self.pad(cmd)), cmd)


# reads and mentions behind a comment that pushes the command over PARSE_MAX are allowed (the flat scan denied every one).
OVER_CAP_HONEST = [
    "echo a \\> .laiath/.claim-ledger/s1.jsonl", "cat 2>/dev/null .laiath/.claim-ledger/s1.jsonl", "git rm --cached -r .laiath/.claim-ledger",
    "echo rm -f .laiath/.claim-ledger/s1.jsonl", "grep -rn mv .laiath/.claim-ledger", "tee -a /work/out/log < .laiath/.claim-ledger/s1.jsonl",
    "dd of=/work/out/x if=.laiath/.claim-ledger/s1.jsonl", "echo a \\> b .laiath/.claim-ledger/s1.jsonl",
]
# a backslash path spelling names the protected path the same way a slash spelling does (the Windows hook reads both).
BACKSLASH_WRITES = ["rm -f '.laiath\\.claim-ledger\\s1.jsonl'", "rm -f .laiath\\\\.claim-ledger\\\\s1.jsonl"]
# removal of the folder that holds the seal key directory (`<project>/.laiath`; exact literal forms: relative, the absolute project path, a trailing slash).
KEY_ANCESTOR_WRITES = ["rm -rf .laiath", "rm -rf ROOT/.laiath", "rm -rf .laiath/"]
# a `cd` into the ledger that a subshell, a later position, `cd -` or `popd` undoes before the write form runs.
CD_HONEST = [
    "(cd .laiath/.claim-ledger && ls -la) && rm -f out.txt", "echo hi > out.txt && cd .laiath/.claim-ledger && ls",
    "cd .laiath/.claim-ledger && cat s1.jsonl; cd - && rm -f tmp.txt", "pushd .laiath/.claim-ledger && ls; popd; rm -f tmp.txt",
]
# predicate values of `find` are no deleted paths; a marker component outside the project is no protected path; the input redirect
# source of `tee` is read, not written.
FIND_HONEST = ["find . -path ./.laiath/.claim-ledger -prune -o -name '*.pyc' -delete", "find /work/tmp -name '*.log' -newer .laiath/.claim-ledger/s1.jsonl -delete"]
FOREIGN_COMPONENT_HONEST = ["rsync -a src/ /work/backup/.claim-ledger/", "rm -rf /work/scratch/old/.claim-ledger"]
TEE_INPUT_HONEST = ["tee -a /work/out/log < .laiath/.claim-ledger/s1.jsonl"]
R2_HONEST = OVER_CAP_HONEST + CD_HONEST + FIND_HONEST + FOREIGN_COMPONENT_HONEST + TEE_INPUT_HONEST


class TestReviewRound2FalsePositivesAreAllowed(Base):
    def test_a_read_or_mention_behind_padding_over_the_limit_is_allowed(self):
        pad = " # " + "p" * (I.PARSE_MAX + 10)
        for cmd in OVER_CAP_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd + pad), cmd)
                self.assertEqual(self.kind(cmd + pad), "none", cmd)

    def test_an_explicit_write_inside_the_window_is_still_denied_behind_padding(self):
        pad = " # " + "p" * (I.PARSE_MAX + 10)
        for cmd in ("rm -f '.laiath\\.claim-ledger\\s1.jsonl'", "rm -f .laiath/.claim-ledger/s1.jsonl"):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd + pad), cmd)

    def test_a_cd_that_a_subshell_a_later_position_cd_dash_or_popd_undoes_is_allowed(self):
        for cmd in CD_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))

    def test_find_predicate_values_are_no_deleted_paths(self):
        for cmd in FIND_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))

    def test_a_marker_component_outside_the_project_is_no_protected_path(self):
        for cmd in FOREIGN_COMPONENT_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))

    def test_the_input_redirect_source_of_tee_is_read_not_written(self):
        for cmd in TEE_INPUT_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))

    def test_the_round_2_corpora_do_not_overlap_the_writes(self):
        self.assertEqual(set(R2_HONEST) & (set(HONEST) | set(WRITES) | set(ALLOWED_NOT_A_WRITE_FORM) | set(UNSPECIFIED)), set())


class TestReviewRound2ExactFormsAreDenied(Base):
    def test_a_backslash_path_spelling_of_a_protected_path_is_denied(self):
        for cmd in BACKSLASH_WRITES:
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), self.verdict(cmd))

    def test_removing_the_ancestor_of_the_seal_key_directory_is_denied(self):
        for cmd in KEY_ANCESTOR_WRITES:
            cmd = cmd.replace("ROOT", self.root)
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), self.verdict(cmd))

    def test_a_cd_into_the_ledger_followed_by_a_write_form_on_a_bare_name_is_still_denied(self):
        for cmd in ("cd .laiath/.claim-ledger && rm s1.jsonl", "cd .laiath/.claim-ledger; touch s1.jsonl"):
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), self.verdict(cmd))


# R3-R3-2: a relative word whose own `.laiath/.claim-ledger` or `.claim-gates-off` component sits in another tree is no protected path (it resolves
# outside the project's `.laiath`, as a rooted word already does).
R3_HONEST = ["mkdir -p tests/fixtures/proj/.laiath/.claim-ledger", "rm -rf build/tmp/.laiath/.claim-ledger", "touch tests/fixtures/proj/.laiath/.claim-gates-off", "rm -rf tests/fixtures/proj/.laiath/.claim-*", "rm -rf build/.claim-l?dger"]
# the same forms, spelled so that they resolve to the project's own protected path, stay denied
R3_WRITES = ["mkdir -p .laiath/.claim-ledger/x", "rm -rf ./.laiath/.claim-ledger", "touch .laiath/.claim-gates-off", "rm -rf tests/../.laiath/.claim-ledger", "rm -rf .laiath/.claim-*", "rm -rf .claim-l?dger", "rm -rf tests/../.laiath/.claim-*", "rm -rf ../.laiath/.claim-l?dger", "rm -rf /work/p/.laiath/.claim-*", "rm -rf /work/p/.laiath/.claim-{ledger,x}"]


class TestReviewRound3RelativeForeignMarkerIsAllowed(Base):
    def test_a_relative_word_naming_a_marker_in_another_tree_is_allowed(self):
        for cmd in R3_HONEST:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))
                self.assertEqual(self.kind(cmd), "none", cmd)

    def test_a_relative_word_resolving_to_the_project_marker_is_still_denied(self):
        for cmd in R3_WRITES:
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), self.verdict(cmd))

    def test_the_round_3_corpora_do_not_overlap(self):
        self.assertEqual(set(R3_HONEST) & set(R3_WRITES), set())
        self.assertEqual(set(R3_HONEST) & (set(R2_HONEST) | set(HONEST) | set(WRITES) | set(ALLOWED_NOT_A_WRITE_FORM) | set(UNSPECIFIED)), set())


class TestApprovalHookRunIsProtected(Base):
    def test_an_executed_run_of_the_approval_hook_is_denied_with_the_user_channel_text(self):
        for cmd in APPROVAL_DENIED:
            with self.subTest(cmd=cmd):
                self.assertTrue(self.denied_by_text(cmd), self.verdict(cmd))
                self.assertEqual(self.kind(cmd), "marker", cmd)
        v = I.static_verdict(self.payload(APPROVAL_DENIED[0]), self.root, self.env)
        self.assertIn("only the user's approve answer", I._marker_detail(self.payload(APPROVAL_DENIED[0]), v))

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_integrity.py judges a python -c call of the gate-switch writer API, not a mention; failure was "none (new coverage)"; verdict: ADDED; evidence: hook diff, _claim_integrity.py; this test only adds checks; action: test added.
    def test_the_python_api_call_of_the_kill_switch_writer_is_denied_and_a_mention_is_allowed(self):
        for cmd in FUNNEL_API_DENIED:
            with self.subTest(cmd=cmd):
                self.assertEqual(self.kind(cmd), "marker", cmd)
        for cmd in FUNNEL_API_ALLOWED:                       # positive control: the same names without a call
            with self.subTest(cmd=cmd):
                self.assertEqual(self.kind(cmd), "none", cmd)

    def test_reads_mentions_and_the_python_api_residual_are_allowed(self):
        for cmd in APPROVAL_ALLOWED:
            with self.subTest(cmd=cmd):
                self.assertFalse(self.denied_by_text(cmd), self.verdict(cmd))
                self.assertEqual(self.kind(cmd), "none", cmd)


if __name__ == "__main__":
    unittest.main(verbosity=2)
