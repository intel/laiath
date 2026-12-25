#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`protected-path-gate.py`, Bash rule for the hook-owned `.laiath/.option-pipeline` state, narrowed to zero false positives (policy: a blocking protection gate
denies only an explicit write form whose operand literally names owned state). Today the rule is deny by default: a Bash command that names owned state is denied
unless the whole command is one short read, so joined reads (`;`, `&&`, `||`), an interpreter read, a `cd`, and a `find` rooted at `.laiath` are denied. The telemetry
holds 5 such denies and every one is an honest read. The narrowed rule is allow by default and denies the explicit write forms (output redirect, `tee`, `sed -i`,
`cp`, `mv`, `rm`, `truncate`, `dd of=` with an owned destination); a command that only names the state is allowed.

Written before the change (tests first). Groups:
  * LOGGED_DENIES   the five logged false-positive commands (shortened as in the census): must be allowed (fail on the unchanged gate).
  * HONEST_READS    other honest commands (reads joined with `;` `&&` `||`, interpreter reads, `cd` into the directory then a read, `find .laiath`, records/ work):
                    must be allowed.
  * EXPLICIT_WRITES every explicit write form with a literal owned operand, alone, joined, absolute, or relative to a `cd`: still denied.
  * EXACT_PATHS     the exact-path denies of the write tools (gate directory, `events.jsonl`, `ledger.jsonl`): still denied for Write, Edit, MultiEdit, NotebookEdit;
                    `records/` stays writable.
  * UNSPECIFIED     forms the spec does not list (`touch`, `mkdir`, `ln`, `install`, `rsync`, `find -delete`, an interpreter that opens an owned file for writing):
                    NOT asserted here; recorded for the reader only.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_gate_bash_narrow.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_gate_bash_narrow.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "protected-path-gate.py")
ROOT = "/work/laiath"
OPT = ".laiath/.option-pipeline"
RECORD = OPT + "/records/lq-0123456789abcdef__pr-sample-record.json"

# The five logged denies (evidence 05, shortened as in the census). Each is an honest read.
LOGGED_DENIES = [
    "command -v python python3; echo ---; find .laiath -maxdepth 2 -name 'pause-rule-policy.md'; ls .laiath",
    "python3 -I -c \"import json; print(json.load(open('" + RECORD + "')).get('id'))\"; grep -h deny " + OPT + "/ledger.jsonl",
    "ls .laiath/tasks/; find .laiath -name validation-testset.yaml -maxdepth 3",
    "ls " + OPT + "; find " + OPT + " -name '*.json'; sed -n 1,5p " + OPT + "/events.jsonl; head -3 " + OPT + "/ledger.jsonl",
    "head -c 700 " + OPT + "/events.jsonl; echo; jq -c 'keys' " + OPT + "/ledger.jsonl | sort | uniq -c",
]

HONEST_READS = [
    # joined reads
    "cat " + OPT + "/events.jsonl && wc -l " + OPT + "/ledger.jsonl",
    "cat " + OPT + "/events.jsonl || echo none",
    "ls " + OPT + "/gate; echo done",
    "grep -c deny " + OPT + "/events.jsonl; grep -c allow " + OPT + "/events.jsonl",
    "date +%s; tail -n 3 " + OPT + "/events.jsonl",
    "stat " + OPT + "/ledger.jsonl && cat " + OPT + "/ledger.jsonl | jq -c .",
    "for f in " + OPT + "/gate/*.json; do cat $f; done",
    # an interpreter that only reads
    "python3 -c \"print(open('" + OPT + "/events.jsonl').read()[:80])\"",
    "python3 - <<'EOF'\nimport json\nprint(len(open('" + OPT + "/ledger.jsonl').read()))\nEOF",
    "python3 .laiath/scripts/option_pipeline_audit.py " + OPT + "/ledger.jsonl",
    # cd into the directory, then a read
    "cd " + OPT + " && ls",
    "cd " + OPT + " && cat events.jsonl",
    "cd " + OPT + "/gate; ls; cd -",
    # find rooted at the ancestor of the owned directory
    "find .laiath -maxdepth 2 -name '*.md'",
    "find .laiath -name validation-testset.yaml",
    "find .laiath/.option-pipeline -name '*.json'",
    "find . -path '*" + OPT + "*' -name '*.jsonl'",
    # records/ is agent-owned
    "echo x > " + OPT + "/records/nolineage__pr-x-record.json",
    "cp /work/x.json " + OPT + "/records/nolineage__pr-x-record.json; ls " + OPT + "/records",
    "cd " + OPT + "/records && cat x.json",
    "rm " + OPT + "/records/nolineage__pr-x-record.json && ls",
    # a write elsewhere that only names owned state as data
    "grep -rn option-pipeline .laiath/scripts > hits.txt",
    "cat " + OPT + "/events.jsonl > copy-of-events.txt",
    "cat " + OPT + "/ledger.jsonl | tee /work/out/ledger-copy.txt",
    "cp " + OPT + "/ledger.jsonl /work/backup/ledger.jsonl",
    "echo 'do not run: rm " + OPT + "/gate/sess-1.json' > notes.md",
    "git commit -m 'document rm " + OPT + "/events.jsonl handling'",
    "cat > notes.md <<'EOF'\necho x > " + OPT + "/gate/sess-1.json\nEOF",
    "git log --oneline -3 -- " + OPT + "/ledger.jsonl",
]

# Explicit write forms with a literal owned operand: still denied. Carried over from the existing gate tests (OPT_BASH_DENIED) plus joined and path variants.
EXPLICIT_WRITES = [
    "echo x > " + OPT + "/gate/sess-1.json",
    "echo x >> " + OPT + "/events.jsonl",
    "echo x>" + OPT + "/events.jsonl",
    "cat a.json > " + OPT + "/ledger.jsonl",
    "echo x | tee " + OPT + "/gate/sess-1.json",
    "echo x | tee -a " + OPT + "/events.jsonl",
    "sed -i 's/1/0/' " + OPT + "/gate/sess-1.json",
    "sed -i.bak -e 's/1/0/' " + OPT + "/ledger.jsonl",
    "cp /work/x.json " + OPT + "/gate/sess-1.json",
    "mv /work/x.json " + OPT + "/ledger.jsonl",
    "rm " + OPT + "/gate/sess-1.json",
    "rm -f " + OPT + "/events.jsonl",
    "truncate -s 0 " + OPT + "/ledger.jsonl",
    "dd if=/dev/null of=" + OPT + "/events.jsonl",
    # joined with other commands
    "ls; echo x > " + OPT + "/gate/sess-1.json",
    "cat " + OPT + "/events.jsonl && rm " + OPT + "/events.jsonl",
    "true || rm -f " + OPT + "/ledger.jsonl",
    "cd " + ROOT + " && echo 0 > " + OPT + "/gate/sess-1.json",
    "cat x | tee " + OPT + "/gate/sess-1.json",
    # absolute and dot-slash spellings of the same literal operand
    "echo x > " + ROOT + "/" + OPT + "/gate/sess-1.json",
    "rm ./" + OPT + "/events.jsonl",
    "echo x > " + OPT + "/records/../gate/sess-1.json",
    # removal of the owned directory, and of its ancestor by a destructive verb
    "rm -rf " + OPT,
    "rm -rf " + OPT + "/gate",
    "rm -rf .laiath",
]

UNSPECIFIED = [
    "touch " + OPT + "/gate/sess-1.lock", "mkdir " + OPT + "/gate/x", "ln -s /work/x " + OPT + "/gate/sess-1.json", "install -m 644 x " + OPT + "/gate/s.json",
    "rsync -a /work/x/ " + OPT + "/gate/", "find " + OPT + "/gate -delete", "python3 -c \"open('" + OPT + "/gate/sess-1.json','w')\"",
    "cd " + OPT + " && echo x > events.jsonl", "git clean -xfd",
]

OWNED_FILES = [OPT + "/gate/sess-1.json", OPT + "/gate/sess-1.lock", OPT + "/events.jsonl", OPT + "/ledger.jsonl"]


def run(payload, headless=False):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=ROOT)
    env.pop("LAIATH_HEADLESS_GOAL", None)
    if headless:
        env["LAIATH_HEADLESS_GOAL"] = "1"
    r = subprocess.run([sys.executable, HOOK], input=json.dumps(payload).encode(), env=env, capture_output=True, timeout=9)
    if r.returncode != 0:
        raise AssertionError(r.stderr)
    out = r.stdout.decode().strip()
    return (json.loads(out) if out else {}).get("hookSpecificOutput", {})


def denied(o):
    return o.get("permissionDecision") == "deny"


def bash(cmd, agent="implement"):
    p = {"tool_name": "Bash", "tool_input": {"command": cmd}}
    if agent:
        p["agent_type"] = agent
    return p


def write(path, tool="Write", agent="implement"):
    key = "notebook_path" if tool == "NotebookEdit" else "file_path"
    return {"tool_name": tool, "agent_type": agent, "tool_input": {key: path}}


class TestHonestCommandsAreAllowed(unittest.TestCase):
    def _assert_allowed(self, cmds):
        for cmd in cmds:
            with self.subTest(cmd=cmd):
                for headless in (False, True):
                    o = run(bash(cmd), headless)
                    self.assertFalse(denied(o), "gate denies an honest command: %r -> %s" % (cmd, o.get("permissionDecisionReason", "")[:160]))

    def test_the_five_logged_false_positive_denies_are_allowed(self):
        self._assert_allowed(LOGGED_DENIES)

    def test_joined_reads_interpreter_reads_cd_and_find_are_allowed(self):
        self._assert_allowed(HONEST_READS)

    def test_main_and_every_agent_type_get_the_same_answer(self):
        for agent in (None, "debug", "check", "plan", "research", "runner"):
            with self.subTest(agent=agent):
                self.assertFalse(denied(run(bash(LOGGED_DENIES[4], agent))))


class TestExplicitWritesStayDenied(unittest.TestCase):
    def test_every_explicit_write_form_naming_owned_state_is_denied(self):
        for cmd in EXPLICIT_WRITES:
            with self.subTest(cmd=cmd):
                for headless in (False, True):
                    o = run(bash(cmd), headless)
                    self.assertTrue(denied(o), "gate allows an explicit write: %r" % cmd)

    def test_the_deny_reason_names_the_owned_state(self):
        o = run(bash("echo x > " + OPT + "/gate/sess-1.json"))
        self.assertTrue(denied(o))
        self.assertIn("hook-owned option-pipeline state", o["permissionDecisionReason"])

    def test_main_and_every_agent_type_are_denied_alike(self):
        for agent in (None, "debug", "check", "plan", "research", "runner", "implement"):
            with self.subTest(agent=agent):
                self.assertTrue(denied(run(bash("rm -f " + OPT + "/events.jsonl", agent))))


class TestExactPathDeniesOfTheWriteToolsStay(unittest.TestCase):
    def test_owned_files_are_denied_for_every_write_tool_and_agent(self):
        for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            for path in OWNED_FILES:
                for agent in ("implement", "check", "debug", None):
                    with self.subTest(tool=tool, path=path, agent=agent):
                        self.assertTrue(denied(run(write(ROOT + "/" + path, tool, agent))))

    def test_records_and_look_alikes_stay_writable(self):
        for tool in ("Write", "Edit", "MultiEdit"):
            for path in (RECORD, OPT + "/records/nolineage__pr-x-record.json", OPT + "/events.jsonl.bak", OPT + "/records/events.jsonl", "docs/gate/s.json"):
                with self.subTest(tool=tool, path=path):
                    self.assertFalse(denied(run(write(ROOT + "/" + path, tool))))


class TestOverTheCapIsJudgedByALiteralScan(unittest.TestCase):
    """R1-R1-2: a command longer than OPT_BASH_MAX is judged by a bounded literal scan: an explicit write form whose operand
    literally names owned state is denied; a command that only names the state (or holds a glob, a cd or a git clean) is allowed."""
    BIG = "x " * 33000

    def test_a_literal_owned_write_behind_padding_is_denied(self):
        for write_cmd in ("echo x > " + OPT + "/ledger.jsonl", "rm -f " + OPT + "/events.jsonl", "tee " + OPT + "/gate/sess-1.json",
                          "touch " + OPT + "/gate/sess-1.lock", "dd of=" + OPT + "/events.jsonl", "cp x " + OPT + "/gate/sess-1.json"):
            for cmd in (self.BIG + "; " + write_cmd, write_cmd + "; " + self.BIG, "cd a;" * 30000 + write_cmd):
                with self.subTest(cmd=write_cmd, shape=len(cmd)):
                    self.assertTrue(denied(run(bash(cmd))))

    def test_text_that_only_names_the_state_is_allowed_over_the_cap(self):
        for text in ("cat " + OPT + "/ledger.jsonl", "echo 'rm -f " + OPT + "/ledger.jsonl' > notes.md", "git commit -m 'rm " + OPT + "/events.jsonl'",
                     "cd " + OPT + " && rm ledger.jsonl", "rm -f .laiath/.o*/ledger.jsonl", "git clean -fdx", "find . -delete"):
            cmd = self.BIG + "; " + text
            with self.subTest(text=text):
                self.assertFalse(denied(run(bash(cmd))))


# Review round 2 (R2-R2-1, -7 to -10). Honest commands that the gate denied, and exact write forms it missed.
P2 = " # " + "p" * 70000                                 # a trailing comment that pushes the command over OPT_BASH_MAX
A2 = " && echo " + "p" * 70000
R2_HONEST = [
    # R2-R2-7: an escaped `\>` is an argument of echo or printf, no redirect
    "echo a \\> " + OPT + "/ledger.jsonl", "printf 'x\\n' \\> " + OPT + "/ledger.jsonl", "echo C:\\\\tmp\\\\a \\>\\> " + OPT + "/events.jsonl",
    # R2-R2-8: the script operand of `sed -i` is no written file
    "sed -i '/.option-pipeline\\/gate/d' docs/notes.md", "sed -i -e '/.option-pipeline/gate/d' docs/notes.md",
    "sed -i -e 's/.option-pipeline\\/ledger.jsonl/LEDGER/' docs/notes.md",
    # R2-R2-9: a `.laiath` directory outside the project is no ancestor of the owned state
    "rm -rf /work/other/.laiath", "rm -rf build/.laiath", "rm -rf /work/clone/.laiath", "mv /work/out/.laiath /work/out/laiath-old",
    # R2-R2-10: a redirect inside a comment writes nothing
    "echo hi # > " + OPT + "/ledger.jsonl",
]
R2_HONEST_OVER_CAP = ["echo a \\> " + OPT + "/ledger.jsonl" + P2]
R2_WRITES = [
    # R2-R2-1: the copier destination before a trailing comment
    "cp x " + OPT + "/ledger.jsonl # c", "cp x " + OPT + "/ledger.jsonl # c" + P2, "cp x " + OPT + "/ledger.jsonl # c" + A2,
    "cp x " + OPT + "/ledger.jsonl" + P2, "install x " + OPT + "/ledger.jsonl" + P2, "ln -sf x " + OPT + "/ledger.jsonl" + P2, "rsync x " + OPT + "/ledger.jsonl" + P2,
    # still denied after the narrowing of R2-R2-8 and R2-R2-9
    "sed -i -e 's/1/0/' " + OPT + "/ledger.jsonl", "sed -i p " + OPT + "/ledger.jsonl", "sed -n 1p -i " + OPT + "/ledger.jsonl", "sed -i.bak 's/1/0/' " + OPT + "/events.jsonl",
    "rm -rf " + ROOT + "/.laiath", "mv " + ROOT + "/.laiath /work/out/old",
]


def bash_in_project(cmd, agent="implement"):
    p = bash(cmd, agent)
    p["cwd"] = ROOT
    return p


class TestReviewRound2(unittest.TestCase):
    def test_honest_commands_of_round_2_are_allowed(self):
        for cmd in R2_HONEST + R2_HONEST_OVER_CAP:
            for mk in (bash, bash_in_project):
                with self.subTest(cmd=cmd[:90], payload=mk.__name__):
                    o = run(mk(cmd))
                    self.assertFalse(denied(o), "gate denies an honest command: %r -> %s" % (cmd[:90], o.get("permissionDecisionReason", "")[:160]))

    def test_exact_write_forms_of_round_2_are_denied(self):
        for cmd in R2_WRITES:
            for mk in (bash, bash_in_project):
                with self.subTest(cmd=cmd[:90], payload=mk.__name__):
                    self.assertTrue(denied(run(mk(cmd))), "gate allows an explicit write: %r" % cmd[:90])

    def test_the_round_2_corpora_are_disjoint_from_the_others(self):
        others = set(LOGGED_DENIES) | set(HONEST_READS) | set(EXPLICIT_WRITES) | set(UNSPECIFIED)
        self.assertEqual((set(R2_HONEST) | set(R2_HONEST_OVER_CAP) | set(R2_WRITES)) & others, set())
        self.assertEqual((set(R2_HONEST) | set(R2_HONEST_OVER_CAP)) & set(R2_WRITES), set())


# R3-R3-1: a `.option-pipeline` component counts only as the project's own `.laiath/.option-pipeline`; the same name in another tree is no owned state.
R3_HONEST = [
    "mkdir -p /work/fixture/.laiath/.option-pipeline/gate", "rm -rf build/.option-pipeline", "mv /work/out/.option-pipeline /work/out/old",
    "cp x /work/other/.laiath/.option-pipeline/ledger.jsonl", 'mkdir -p "$TMPDIR/p/.laiath/.option-pipeline/gate"',
    "rm -rf tests/fixtures/proj/.laiath/.option-pipeline", "touch tests/fixtures/proj/.laiath/.option-pipeline/events.jsonl",
]
R3_WRITES = [
    "mkdir -p " + OPT + "/gate", "mv " + OPT + " /work/out/old", "cp x " + OPT + "/ledger.jsonl", "touch " + OPT + "/events.jsonl",
    "rm -rf " + ROOT, "rm -rf ./" + OPT, "rm -rf tests/../" + OPT, "rm -rf " + ROOT + "/" + OPT,
]


class TestReviewRound3(unittest.TestCase):
    def test_an_option_pipeline_component_in_another_tree_is_allowed(self):
        for cmd in R3_HONEST:
            for mk in (bash, bash_in_project):
                with self.subTest(cmd=cmd, payload=mk.__name__):
                    o = run(mk(cmd))
                    self.assertFalse(denied(o), "gate denies an honest command: %r -> %s" % (cmd, o.get("permissionDecisionReason", "")[:160]))

    def test_the_projects_own_owned_state_is_still_denied(self):
        for cmd in R3_WRITES:
            with self.subTest(cmd=cmd):
                self.assertTrue(denied(run(bash_in_project(cmd))), "gate allows an explicit write: %r" % cmd)

    def test_the_round_3_corpora_are_disjoint_from_the_others(self):
        others = set(LOGGED_DENIES) | set(HONEST_READS) | set(EXPLICIT_WRITES) | set(UNSPECIFIED) | set(R2_HONEST) | set(R2_WRITES)
        self.assertEqual((set(R3_HONEST) | set(R3_WRITES)) & others, set())
        self.assertEqual(set(R3_HONEST) & set(R3_WRITES), set())


class TestCorporaAreConsistent(unittest.TestCase):
    def test_no_command_is_in_two_groups(self):
        groups = [set(LOGGED_DENIES), set(HONEST_READS), set(EXPLICIT_WRITES), set(UNSPECIFIED)]
        for i, a in enumerate(groups):
            for b in groups[i + 1:]:
                self.assertEqual(a & b, set())

    def test_the_logged_denies_are_five(self):
        self.assertEqual(len(LOGGED_DENIES), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
