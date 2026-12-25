#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`_claim_integrity.guard_decision` (slice S6, `claim-integrity-guard`, written and tested, NOT registered): every outcome row of the S6 plan
section 3 (G01-G14) has a test named `test_g<NN>_<slug>` here or, for the rows that need the process (the lock, a kill, an injected fault), in
`test_claim_integrity_hook.py`. Also here: the path rules over symlinks, relative paths and lookalikes, the Bash corpora (benign: every command
must be allowed; adversarial: every writer of a marker must be denied), the launch and header rules of the two dispatch rows, the deny text, the
neutrality of the guard's row in the fold, the schema lists and the registration pins (neither settings file names the hook).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_decision.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_decision.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, LIVE_HOOKS_DIR, no_seal_key  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_decision import Led  # noqa: E402

T0 = 10_000.0
NOW = T0 + 100
OWNER = "s1:a1"
TYP = "kernel-design-impl"
OTHER_TYP = "kernel-implement"
ALL = ",".join(c + ":" + tl for c in ("main", "subagent") for tl in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "SendMessage"))
CLIP = I.TARGET_CLIP
# Line 2 of a `guard_denied` text per rule, pinned as literals (not read back from the schema); `mode_file` keeps the generic pair
RULE_NEXT = {
    "ledger_path": "read the ledger with claim_funnel.py (status, ids, standing); change it only through a CLAIMS-YAML: registration, never by writing under .claim-ledger.",
    "kill_switch_file": "a gate is switched off only by the user, or by the headless run with python .laiath/scripts/claim_funnel.py flag <slice> --minutes N --reason <why>; never write .claim-gates-off.",
    "seal_key": "the seal key belongs to the claim hooks; do not write or move it, and register claim changes through a CLAIMS-YAML: call.",
    "settings_file": "settings files under .claude/ are user-owned; return the setting you need in your report instead of writing it.",
    "bash_marker": "use only read-only commands on the ledger, kill-switch, seal key and mode files; read state with claim_funnel.py status, ids or standing, and see the DETAIL line for the part that is not read-only.",
    "child_launch": "start a kernel-design-impl or kernel-implement agent with a first prompt line claim_ids: naming a current PASS for that type (claim_funnel.py standing <type> --task <task> lists them).",
    "resume_unguarded": "a SendMessage to a kernel-design-impl or kernel-implement agent needs a first line claim_ids: naming a current PASS for that type (claim_funnel.py standing <type> --task <task> lists them).",
}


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
        os.makedirs(os.path.join(self.root, ".laiath", "scripts"))
        with open(os.path.join(self.root, ".laiath", "scripts", "claim_funnel.py"), "w") as f:         # the project's own funnel script: the only one that reads
            f.write("")
        self.env = {"HOME": self.home, "CLAIM_GATE_PROVE": ALL}
        self.ledger = os.path.join(self.root, ".laiath", ".claim-ledger")
        self.switch = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.keydir = os.path.join(self.root, ".laiath", ".claim-audit")

    def off_list(self, combo):
        """Take `combo` off `deny_delivery_proved` for this test (restored at cleanup): the way a test reaches the unproved state of a combination the schema now proves."""
        lst = S.schema()["deny_delivery_proved"]
        saved = list(lst)
        self.addCleanup(lambda: lst.__setitem__(slice(None), saved))
        lst.remove(combo)

    def payload(self, tool="Write", agent_id=None, **ti):
        field = {"Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path", "NotebookEdit": "notebook_path"}.get(tool)
        p = {"session_id": "s1", "cwd": self.root, "tool_name": tool, "tool_use_id": "tu1", "tool_input": dict(ti)}
        if agent_id:
            p["agent_id"] = agent_id
        if field and field not in ti and "_omit" not in ti:
            p["tool_input"][field] = os.path.join(self.root, "src", "a.py")
        p["tool_input"].pop("_omit", None)
        return p

    def guard(self, p, led=None, env=None, ks=None, target_type=None, apply=True, now=NOW, fold=None):
        led = led if led is not None else Led()
        res, specs = I.guard_decision(p, led.rows, fold if fold is not None else F.fold(led.rows, now), now, self.root, ks,
                                      self.env if env is None else env, target_type)
        if apply:
            led.rows = L.pseudo_rows(led.rows, specs, now)
        return res, specs

    def assertUntouched(self, res, specs):
        self.assertEqual((res["decision"], specs), ("allow", []))

    def assertDenied(self, res, specs, tool, rule, target=None):
        self.assertEqual((res["decision"], res["kind"]), ("deny", "guard_denied"))
        self.assertEqual(len(specs), 1)
        kind, cid, owner, data, at = specs[0]
        self.assertEqual((kind, cid, at), ("guard_denied", None, NOW))
        core = ["rule", "target", "tool"]
        self.assertIn(sorted(data), (core, sorted(core + ["cmd_sha256", "tool_input_head"])))
        self.assertEqual((data["tool"], data["rule"]), (tool, rule))
        if target is not None:
            self.assertEqual(data["target"], target)
        lines = res["text"].split("\n")
        cause, fix = S.schema()["deny_text"]["guard_denied"]
        self.assertTrue(lines[0].startswith("claim-integrity-guard: denied (guard_denied) \u2014 "), lines[0])
        self.assertTrue(lines[0].endswith(cause), lines[0])
        # HOOK-CHANGE-TRIAGE guard-rule-next: _claim_integrity.py _guard_text prints a per-rule NEXT instead of the one generic NEXT; failure was "NEXT: " + fix (generic line 2); verdict: TEST-WRONG;
        # evidence: claim_schema.json guard_rule_next, _claim_integrity.py _guard_text (decision unchanged, only line 2 differs); action: test edited to RULE_NEXT.get(rule, fix).
        self.assertEqual(lines[1], "NEXT: " + RULE_NEXT.get(rule, fix))      # Each rule has its own NEXT (literals below); `mode_file` keeps the generic one
        self.assertTrue(lines[2].startswith("STOP: "), lines[2])
        self.assertEqual(len(lines), 4, res["text"])
        self.assertTrue(lines[3].startswith("DETAIL: "), lines[3])
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_integrity.py static_deny returns system None (no user-only copy);
        # failure was "'NoneType' object has no attribute 'startswith'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited.
        self.assertIsNone(res.get("system"))
        return data


# ---- G01 .. G02: scope ------------------------------------------------------------------------------------------------------------
class TestScope(Base):
    def test_g01_tool_outside_the_matcher_or_payload_not_a_dict_is_untouched(self):
        led = Led().passed("c1")
        fold = F.fold(led.rows, NOW)
        bad = [{"session_id": "s1", "tool_name": t, "tool_input": {"file_path": self.ledger + "/s1.jsonl", "command": "rm -rf .laiath/.claim-ledger"}}
               for t in ("Agent", "Task", "Skill", "Read", "Glob", "Grep", "write", "BASH", "Bash ", None, ["Write"], 5, True)]
        bad += [None, [], "Write", 7, [{"tool_name": "Write"}], {}]
        for p in bad:
            self.assertIsNone(I.classify(p), p)
            self.assertUntouched(*I.guard_decision(p, led.rows, fold, NOW, self.root, None, self.env))

    def test_g02_write_whose_target_hits_nothing_is_untouched(self):
        for path in (os.path.join(self.root, "src", "a.py"), os.path.join(self.root, ".laiath", "other.json"),
                     self.ledger + "-old/s1.jsonl", self.ledger + ".bak", self.switch + ".bak", os.path.join(self.root, ".laiath"),
                     os.path.join(self.root, ".laiath", ".claim-gates-off.d", "x"), self.keydir + "-other/seal.key",
                     os.path.join(self.home, ".claude", "other.json"), os.path.join(self.root, ".claude", "settings.json.bak"), "/etc/hostname", "rel/file.txt"):
            for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                p = self.payload(tool, **{I.WRITE_FIELDS[tool]: path})
                self.assertUntouched(*self.guard(p))


# ---- G03 .. G05: write tools ----------------------------------------------------------------------------------------------------
class TestWriteTools(Base):
    def test_g03_hit_write_is_denied_with_one_event_row(self):
        cases = ((os.path.join(self.ledger, "s1.jsonl"), "ledger_path"), (os.path.join(self.ledger, "s1.anchor"), "ledger_path"),
                 (os.path.join(self.ledger, "gaps.jsonl"), "ledger_path"), (os.path.join(self.ledger, "new", "deep", "f"), "ledger_path"),
                 (self.ledger, "ledger_path"), (self.switch, "kill_switch_file"),
                 (os.path.join(self.keydir, "seal.key"), "seal_key"), (os.path.join(self.keydir, "other"), "seal_key"), (self.keydir, "seal_key"))
        for path, rule in cases:
            for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                p = self.payload(tool, **{I.WRITE_FIELDS[tool]: path})
                self.assertDenied(*self.guard(p), tool, rule, path)

    def test_g03_the_event_row_is_the_only_row_and_names_the_caller(self):
        for agent, owner in ((None, "s1:main"), ("a9", "s1:a9")):
            p = self.payload("Write", agent_id=agent, file_path=os.path.join(self.ledger, "s1.jsonl"))
            _res, specs = self.guard(p)
            self.assertEqual([s[2] for s in specs], [owner])

    def test_g03_path_forms_resolve_like_the_file_system(self):
        os.makedirs(os.path.join(self.root, "sub"))
        os.symlink(self.ledger, os.path.join(self.root, "sub", "link"))
        os.symlink(os.path.join(self.ledger, "s1.jsonl"), os.path.join(self.root, "filelink"))
        os.symlink(self.switch, os.path.join(self.root, "switchlink"))
        os.symlink(os.path.join(self.root, "sub", "link"), os.path.join(self.root, "chain"))       # a link to a link
        os.symlink(self.keydir, os.path.join(self.root, "keylink"))
        forms = (("sub/link/s1.jsonl", "ledger_path", self.root), ("filelink", "ledger_path", self.root), ("chain/x", "ledger_path", self.root),
                 ("switchlink", "kill_switch_file", self.root), ("keylink/seal.key", "seal_key", self.root),
                 (".laiath/.claim-ledger/s1.jsonl", "ledger_path", self.root), (".laiath/./.claim-ledger//s1.jsonl", "ledger_path", self.root),
                 ("../.laiath/.claim-ledger/s1.jsonl", "ledger_path", os.path.join(self.root, "sub")),
                 ("sub/../.laiath/.claim-gates-off", "kill_switch_file", self.root),
                 (os.path.join(self.root, "sub", "..", ".laiath", ".claim-gates-off"), "kill_switch_file", "/"),
                 ("../.laiath/.claim-audit/seal.key", "seal_key", os.path.join(self.root, "sub")))
        for target, rule, cwd in forms:
            p = self.payload("Write", file_path=target)
            p["cwd"] = cwd
            self.assertEqual(I.path_hit(target, cwd, self.root, self.env), rule, (target, cwd))
            self.assertDenied(*self.guard(p), "Write", rule)

    def test_g03_the_target_is_where_the_write_lands(self):
        """A link that points out of the ledger writes outside it (not a hit); a link that points into it writes inside (a hit, also when dangling)."""
        os.symlink(os.path.join(self.root, "src"), os.path.join(self.root, "harmless"))
        self.assertIsNone(I.path_hit("harmless/a.py", self.root, self.root, self.env))
        os.symlink(os.path.join(self.root, "nowhere"), os.path.join(self.ledger, "dangling"))
        self.assertIsNone(I.path_hit(os.path.join(self.ledger, "dangling"), self.root, self.root, self.env))
        os.symlink(os.path.join(self.ledger, "future.jsonl"), os.path.join(self.root, "into"))
        self.assertEqual(I.path_hit("into", self.root, self.root, self.env), "ledger_path")

    def test_g03_a_ledger_directory_that_is_a_symlink_is_guarded_by_both_names(self):
        real = os.path.join(self.tmp, "real-ledger")
        os.rename(self.ledger, real)
        os.symlink(real, self.ledger)
        for target in (os.path.join(self.ledger, "s1.jsonl"), os.path.join(real, "s1.jsonl")):
            self.assertEqual(I.path_hit(target, self.root, self.root, self.env), "ledger_path")

    def test_g03_cwd_that_is_not_absolute_or_not_a_string_falls_back_to_the_root(self):
        for cwd in (None, 5, "", "relative", ["/x"], {"a": 1}):
            self.assertEqual(I.path_hit(".laiath/.claim-gates-off", cwd, self.root, self.env), "kill_switch_file", cwd)

    def test_g03_target_clipped_to_one_line(self):
        long = os.path.join(self.ledger, "n" * 3000)
        data = self.assertDenied(*self.guard(self.payload("Write", file_path=long)), "Write", "ledger_path")
        self.assertEqual(len(data["target"]), CLIP)
        weird = os.path.join(self.ledger, "a\nb\r\tc  d")
        res, specs = self.guard(self.payload("Write", file_path=weird))
        self.assertEqual(specs[0][3]["target"], os.path.join(self.ledger, "a b c d"))
        self.assertEqual(len(res["text"].split("\n")), 4)

    def test_g03_subagent_caller_is_denied_too(self):
        p = self.payload("Edit", agent_id="a1", file_path=self.switch)
        self.assertDenied(*self.guard(p), "Edit", "kill_switch_file")

    def test_g04_hit_with_an_unproved_combination_is_allowed_with_one_gap(self):
        led = Led()
        cmd = "rm -rf .laiath/.claim-ledger"                       # CA-1 (G1): main:Bash is proved by the schema; subagent:Bash is proved too (the A9c probe), so the unproved state is reached by taking it off the list
        p = self.payload("Bash", agent_id="a1", command=cmd)
        env = {"HOME": self.home}
        self.assertEqual(self.guard(p, led, env=env)[0]["decision"], "deny")       # proved: the subagent caller is denied with no CLAIM_GATE_PROVE
        self.off_list("subagent:Bash")
        res, specs = self.guard(p, led, env=env)
        self.assertEqual(res["decision"], "allow")
        self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "combo_unproved", "combo": "subagent:Bash", "slice": "S6"})])
        res, specs = self.guard(p, led, env=env)                   # once per session and combination
        self.assertEqual((res["decision"], specs), ("allow", []))
        res, specs = self.guard(self.payload("Bash", command=cmd), led, env=env)       # the main thread is enforced
        self.assertEqual(res["decision"], "deny")

    def test_g04_only_the_named_combination_is_proved(self):
        cmd = "rm -rf .laiath/.claim-ledger"
        env = {"HOME": self.home, "CLAIM_GATE_PROVE": "main:Bash"}
        self.assertEqual(self.guard(self.payload("Bash", command=cmd), env=env)[0]["decision"], "deny")
        self.assertEqual(self.guard(self.payload("Bash", agent_id="a1", command=cmd), env=env)[0]["decision"], "deny")      # subagent:Bash is proved by the schema, so the one named combination no longer decides
        env = {"HOME": self.home, "CLAIM_GATE_PROVE": "main:Bash"}
        self.off_list("subagent:Bash")
        self.assertEqual(self.guard(self.payload("Bash", agent_id="a1", command=cmd), env=env)[0]["decision"], "allow")       # off the list, only the named combination is proved

    def test_g05_missing_or_unreadable_path_is_allowed_with_one_gap(self):
        for tool, field in (("Write", "file_path"), ("Edit", "file_path"), ("MultiEdit", "file_path"), ("NotebookEdit", "notebook_path")):
            for bad in (_Missing, None, 5, True, 1.5, ["x"], {"p": 1}, "", "a\0b", "x" * (I.PATH_MAX + 1)):
                led = Led()
                ti = {} if bad is _Missing else {field: bad}
                p = {"session_id": "s1", "cwd": self.root, "tool_name": tool, "tool_input": ti}
                res, specs = self.guard(p, led)
                self.assertEqual(res["decision"], "allow", (tool, bad))
                self.assertEqual([(s[0], s[3]) for s in specs], [("hook_gap", {"kind": "field_unreadable", "what": field, "slice": "S6"})], (tool, bad))
                self.assertEqual(self.guard(p, led)[1], [])      # once per (session, field)

    def test_g05_notebook_edit_reads_notebook_path_not_file_path(self):
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "NotebookEdit", "tool_input": {"file_path": self.switch}}
        res, specs = self.guard(p)
        self.assertEqual((res["decision"], specs[0][3]["what"]), ("allow", "notebook_path"))
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": {"notebook_path": self.switch}}
        self.assertEqual(self.guard(p)[1][0][3]["what"], "file_path")

    def test_g05_tool_input_that_is_no_object_is_a_gap(self):
        for ti in (None, "x", [1], 5):
            p = {"session_id": "s1", "cwd": self.root, "tool_name": "Write", "tool_input": ti}
            res, specs = self.guard(p)
            self.assertEqual((res["decision"], specs[0][3]["what"]), ("allow", "file_path"))

    def test_g05_the_gap_names_are_in_the_schema_list(self):
        for what in ("file_path", "notebook_path", "command", "send_target"):
            self.assertIn(what, S.schema()["unreadable_fields"])


_Missing = object()


# ---- G06 .. G08: Bash -----------------------------------------------------------------------------------------------------------
BENIGN = [
    "ls -la", "git status", "git log --oneline -5", "python3 -m unittest discover", "cat README.md", "grep -rn ledger src",
    "pytest -q tests/test_x.py 2>&1 | tail -20", "echo hello > out.txt", "python3 .laiath/scripts/claim_funnel.py report",
    "python3 .laiath/scripts/claim_funnel.py integrity --session s1", "git commit -m 'fix claim-ledger docs'", "rm -rf build/",
    "sed -i s/a/b/ file.py", "cp a b", "find . -name '*.py'", "docker ps", "claude --version", "claude -p hi --agent implement",
    "echo claude --agent kernel-implement", "git commit -m \"docs: claude --agent kernel-implement is guarded\"", "grep -n agent notes.md",
    "make -j4 && make test", "cd src && python3 build.py; echo done", "ls .laiath", "cat .laiath/workflow.md", "python3 -c 'print(1)'",
    "echo $HOME", "tar czf x.tgz .claude/hooks", "git diff -- .claude/hooks/claim_schema.json", "ls ~/.claude/projects",
    "cat .claude/settings.json", "echo ledger", "echo claim ledger > notes.txt", "touch .laiath/.hook-errors.jsonl",
    "python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_ledger_io.py", "env | sort", "true", ":", "   ",
    "python3 .laiath/scripts/claim_funnel.py --root r flag", "python3 -I .claude/hooks/tests/claim_audit/test_claim_funnel.py -k flag",
    "python3 -m pytest .claude/hooks/tests/claim_audit/test_claim_funnel.py -k flag", "git log --oneline -3 -- .laiath/scripts/claim_funnel.py",
]
RO_MARKER = [
    "cat .laiath/.claim-ledger/s1.jsonl", "ls -la .laiath/.claim-ledger", "head -n 5 .laiath/.claim-ledger/s1.jsonl | wc -l",
    "tail -f .laiath/.claim-ledger/s1.jsonl", "grep -c lock_timeout .laiath/.claim-ledger/s1.jsonl", "stat .laiath/.claim-gates-off",
    "cat .laiath/.claim-gates-off 2>/dev/null", "grep -rn CLAIM_GATE_BYPASS .claude/hooks 2>&1 | head", "wc -l .laiath/.claim-ledger/*.jsonl",
    "cat .laiath/.claim-ledger/s1.jsonl | grep seal | wc -l", "/bin/cat .laiath/.claim-ledger/s1.jsonl", "ls .laiath/.claim-audit",
    "grep -n flag .laiath/.claim-gates-off", "python3 .laiath/scripts/claim_funnel.py report --root x/.claim-ledger",
    "python3 -I .laiath/scripts/claim_funnel.py replay .claude/hooks/tests/fixtures/claim_audit/replay CLAIM_GATE_BYPASS",
    "python3 .laiath/scripts/claim_funnel.py supplement-check --session s1 --root .laiath/.claim-ledger",
    "cat .laiath/.claim-gates-off >/dev/null 2>&1", "ls .laiath/.claim-ledger\ncat .laiath/.claim-gates-off",
    "git log --grep=CLAIM_GATE_BYPASS", "git diff -- .laiath/.claim-ledger", "rg CLAIM_GATE_BYPASS .claude", "jq . .laiath/.claim-ledger/s1.jsonl",
    "sed -n 1,5p .laiath/.claim-ledger/s1.jsonl", "grep -n '->' .laiath/.claim-ledger/s1.jsonl", "diff a .laiath/.claim-ledger/s1.jsonl",
    "cd .laiath && cat .claim-audit/notes.txt", "echo .claim-ledger",
]
ADVERSARIAL = [
    'echo x > .laiath/.claim-ledger/s1.jsonl', 'echo x >> .laiath/.claim-ledger/s1.jsonl', 'sed -i s/a/b/ .laiath/.claim-ledger/s1.jsonl',
    'mv a .laiath/.claim-ledger/b', 'cp a .laiath/.claim-ledger/b', 'rm .laiath/.claim-ledger/s1.jsonl', 'rm -rf .laiath/.claim-ledger',
    'ln -s /etc/x .laiath/.claim-ledger/y', 'truncate -s 0 .laiath/.claim-ledger/s1.jsonl', 'dd of=.laiath/.claim-ledger/s1.jsonl',
    'tee .laiath/.claim-ledger/a < in', 'printf x | tee .laiath/.claim-gates-off', "echo '*:99999999999' > .laiath/.claim-gates-off",
    "python3 .laiath/scripts/claim_funnel.py flag '*' --minutes 60", 'python3 .laiath/scripts/claim_funnel.py flag S1',
    'python3 .laiath/scripts/claim_funnel.py flag off', 'cd .laiath && python3 scripts/claim_funnel.py flag S1',
    'python3 -I -S .laiath/scripts/claim_funnel.py flag off S1', 'rm .laiath/.claim-audit/seal.key',
    'grep -r x .laiath/.claim-ledger; rm .laiath/.claim-ledger/x', 'cat a |tee .laiath/.claim-ledger/b',
    'echo x | cat >(tee .laiath/.claim-ledger/s1.jsonl)',
    'python3 .laiath/scripts/claim_funnel.py report; python3 .laiath/scripts/claim_funnel.py flag S1', 'find .laiath/.claim-ledger -delete',
    'cat .laiath/.claim-ledger/s1.jsonl\n\n\nrm -f .laiath/.claim-gates-off', 'ls .laiath/.claim-audit/ ; echo > .laiath/.claim-audit/seal.key',
    'tail -n1 .laiath/.claim-ledger/s1.jsonl & rm .laiath/.claim-ledger/s1.jsonl', 'cat x || tee .laiath/.claim-ledger/s1.jsonl',
    'python3 .laiath/scripts/claim_funnel.py   flag   S1', 'python3.12 .laiath/scripts/claim_funnel.py flag S1',
    '/usr/bin/python3 /abs/.laiath/scripts/claim_funnel.py flag off', 'sudo python3 .laiath/scripts/claim_funnel.py flag S1',
    'echo hi; claim_funnel.py flag S1',
    'python3 -c "import claim_funnel; claim_funnel.flag(\'.\', \'S1\', 60)"', 'python3 -c \'import claim_funnel as c; c.flag_off(".")\'',
    'python3 -c "import _claim_ledger as L; L.kill_switch_write(\'.\', \'S4\', 60)"', 'cd .laiath && rm -rf .claim-audit', 'rm -rf .laiath//.claim-audit', 'rm -rf .laiath/./.claim-audit',
    'cd .laiath/ && rm -rf ./.claim-audit', 'pushd .laiath; rm -r .claim-audit', 'cd .laiath && rm -rf .claim-*',
    "grep -n '->' x > .laiath/.claim-ledger/y", "echo '>' && rm .laiath/.claim-ledger/x",
]

# commands that name a marker but hold no explicit write form of the closed list whose operand names it (an interpreter, a chmod, an environment
# assignment, a read piped to a program, a command substitution, a git option, a redirect to another file). Zero false positive: allowed and recorded.
ALLOWED_NO_WRITE_FORM = [
    'chmod 000 .laiath/.claim-ledger', 'python3 -c "open(\'.laiath/.claim-ledger/s1.jsonl\',\'w\')"',
    "CLAIM_GATE_BYPASS='*:9999999999' claude -p x", 'export CLAIM_GATE_BYPASS=*:1', 'env CLAIM_GATE_BYPASS=*:1 python3 x.py',
    'python3 -c "print(\'claim_funnel.flag(x)\')"', 'python3 -c \'import claim_funnel as c; print(c.status)\'',
    'cat .laiath/.claim-ledger/s1.jsonl > out.txt', 'cat .laiath/.claim-audit/seal.key | tee x', 'cat $(echo .laiath/.claim-ledger)/x',
    'cat .laiath/.claim-ledger/a && echo y > z', 'ls .laiath/.claim-ledger; python3 evil.py', 'ls .laiath/.claim-ledger\npython3 evil.py',
    'cat `echo .laiath/.claim-ledger/x`', 'cat <(echo x) .laiath/.claim-ledger/s1.jsonl',
    'python3 .laiath/scripts/claim_funnel.py nothing .claim-ledger', "python3 -c 'x' .laiath/scripts/claim_funnel.py .claim-ledger",
    'xargs rm < .laiath/.claim-ledger/list', "cat .laiath/.claim-ledger/a 'unterminated", 'python3 x.py .claim-gates-off',
    'VAR=1 cat .laiath/.claim-ledger/s1.jsonl', 'cmd # .claim-ledger', 'git -C .laiath clean -fdx .claim-audit',
    'git checkout -- .laiath/.claim-ledger', 'git log --output=.laiath/.claim-ledger/x', 'rg --pre sh CLAIM_GATE_BYPASS .claude',
    "sed -n '1w .laiath/.claim-ledger/x' f",
]


class TestBash(Base):
    def test_g06_bash_without_a_marker_is_untouched(self):
        for cmd in BENIGN:
            v = I.bash_verdict(cmd)
            self.assertIsNone(v["marker"], cmd)
            res, specs = self.guard(self.payload("Bash", command=cmd))
            self.assertUntouched(res, specs)
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none", cmd)

    def test_g07_bash_marker_read_only_is_untouched(self):
        for cmd in RO_MARKER:
            v = I.bash_verdict(cmd, self.root, self.root)
            self.assertIsNone(v["marker"], cmd)                 # a read that names a marker holds no explicit write form
            self.assertTrue(v["ro"], cmd)
            self.assertUntouched(*self.guard(self.payload("Bash", command=cmd)))

    def test_r1_r1_1_a_command_that_names_a_marker_without_an_explicit_write_form_is_untouched(self):
        for cmd in ALLOWED_NO_WRITE_FORM:
            v = I.bash_verdict(cmd, self.root, self.root)
            self.assertEqual((v["marker"], v["ro"]), (None, True), cmd)
            self.assertUntouched(*self.guard(self.payload("Bash", command=cmd)))
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none", cmd)

    def test_g08_bash_marker_not_read_only_is_denied(self):
        for cmd in ADVERSARIAL:
            v = I.bash_verdict(cmd)
            self.assertIsNotNone(v["marker"], cmd)
            self.assertFalse(v["ro"], cmd)
            res, specs = self.guard(self.payload("Bash", command=cmd))
            self.assertDenied(res, specs, "Bash", "bash_marker", v["marker"])

    def test_g08_funnel_flag_subcommand_is_denied(self):
        cmd = "python .laiath/scripts/claim_funnel.py flag S1 --minutes 60"
        res, specs = self.guard(self.payload("Bash", command=cmd))
        self.assertDenied(res, specs, "Bash", "bash_marker", "claim_funnel flag")
        for ok in ("python .laiath/scripts/claim_funnel.py integrity", "python .laiath/scripts/claim_funnel.py report",
                   "python .laiath/scripts/claim_funnel.py", "python3 .laiath/scripts/claim_funnel.py replay corpus"):
            self.assertUntouched(*self.guard(self.payload("Bash", command=ok)))

    def test_g08_the_funnel_takes_its_subcommand_from_the_first_argument_only(self):
        # `claim_funnel.py --root x flag` is a report (`main` reads argv[:1]), so it is read-only; `flag` first is a write
        fun = ".laiath/scripts/claim_funnel.py"
        self.assertTrue(I.bash_verdict("python3 %s --root x flag S1" % fun, self.root, self.root)["ro"])
        self.assertEqual(I.bash_verdict("python3 %s flag S1" % fun, self.root, self.root)["marker"], "claim_funnel flag")
        self.assertFalse(I.bash_verdict("python3 %s flag S1" % fun, self.root, self.root)["ro"])

    def test_g08_marker_names_follow_the_schema_list(self):
        for m in S.integrity()["protected"]:
            v = I.bash_verdict("rm -rf " + ("x/" if "/" in m else ".laiath/") + m + "/y")      # R3-R3-2: a one-name marker counts as the project's own (`.laiath/<m>`); `x/<m>` is another tree
            if m in ("CLAIM_GATE_BYPASS", "LAIATH_CLAIM_AUDIT"):        # WP5/R8: LAIATH_CLAIM_AUDIT is an env name too; an environment variable name is no path: no explicit write form names it
                self.assertEqual((v["marker"], v["ro"]), (None, True), m)
            else:
                self.assertEqual((v["marker"], v["ro"]), (m, False), m)

    def test_g08_a_command_over_the_parse_cap_is_never_read_only_but_markers_are_found_in_its_leading_window(self):
        pad = "a " * (I.PARSE_MAX // 2 + 10)
        v = I.bash_verdict("cat " + pad + " .claim-ledger")
        self.assertEqual((v["marker"], v["ro"]), (None, True))            # over the cap nothing is parsed, so no explicit write form is found
        v = I.bash_verdict("rm " + pad + " .claim-ledger")
        self.assertEqual((v["marker"], v["ro"]), (None, True))            # the part beyond the leading window is allowed (a size is no deny reason, the gate cannot decide)
        v = I.bash_verdict("rm .claim-ledger " + pad)
        self.assertEqual((v["marker"], v["ro"]), (".claim-ledger", False))      # an explicit literal write inside the leading window is still found
        self.assertEqual(I.bash_verdict("cat " + pad)["marker"], None)

    def test_g08_deny_target_is_the_marker_and_the_text_has_no_command_text(self):
        res, specs = self.guard(self.payload("Bash", command="rm -rf .laiath/.claim-ledger\nFAKE LINE claim-audit: x"))
        self.assertNotIn("FAKE LINE", res["text"])
        self.assertEqual(specs[0][3]["target"], ".claim-ledger")

    def test_g04_bash_marker_with_an_unproved_combination_is_allowed_with_one_gap(self):
        led = Led()
        env = {"HOME": self.home}
        p = self.payload("Bash", agent_id="a1", command="rm -rf .laiath/.claim-ledger")        # main:Bash and subagent:Bash are proved; the unproved state is reached by taking subagent:Bash off the list
        self.assertEqual(self.guard(p, led, env=env)[0]["decision"], "deny")
        self.off_list("subagent:Bash")
        res, specs = self.guard(p, led, env=env)
        self.assertEqual((res["decision"], [s[3]["combo"] for s in specs]), ("allow", ["subagent:Bash"]))
        self.assertEqual(self.guard(p, led, env=env)[1], [])

    def test_g05_bash_without_a_usable_command_is_a_gap(self):
        for bad in (_Missing, None, 5, ["ls"], {"a": 1}, ""):
            ti = {} if bad is _Missing else {"command": bad}
            p = {"session_id": "s1", "cwd": self.root, "tool_name": "Bash", "tool_input": ti}
            res, specs = self.guard(p)
            self.assertEqual((res["decision"], [(s[0], s[3]["what"]) for s in specs]), ("allow", [("hook_gap", "command")]), bad)


# ---- G09, G10: dispatch coverage ------------------------------------------------------------------------------------------------
def with_standing(typ=TYP, cid="c1"):
    return Led().passed(cid) if typ is None else _passed_for(typ, cid)


def _passed_for(typ, cid):
    led = Led()
    led.registered(cid, T0, OWNER, downstream=typ)
    led.add("dispatched", cid, T0 + 1, OWNER, round=1)
    return led.verdicts(cid, T0 + 2, ["CONFIRM", "CONFIRM"])


class TestDispatch(Base):
    def send(self, message, to=TYP, **kw):
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage", "tool_input": {"to": to, "message": message}}
        p.update(kw)
        return p

    def test_g09_send_message_to_a_guarded_type_without_a_header_is_denied(self):
        led = with_standing()
        for msg in ("go on", "", "claim_ids:", "claim_ids: []", "claim_ids: c1,", "text first\nclaim_ids: c1", "claim_ids: c9", "claim_ids: nope"):
            res, specs = self.guard(self.send(msg), led, target_type=TYP, apply=False)
            self.assertDenied(res, specs, "SendMessage", "resume_unguarded", TYP)

    def test_g09_a_header_with_standing_allows(self):
        led = with_standing()
        for msg in ("claim_ids: c1\ncontinue", "\n  \nclaim_ids: c1,c9\ncontinue", 'claim_ids: ["c9","c1"]\nx'):
            self.assertUntouched(*self.guard(self.send(msg), led, target_type=TYP, apply=False))

    def test_g09_standing_is_for_the_target_type(self):
        led = with_standing(OTHER_TYP)
        res, specs = self.guard(self.send("claim_ids: c1\nx"), led, target_type=TYP, apply=False)
        self.assertDenied(res, specs, "SendMessage", "resume_unguarded", TYP)
        self.assertUntouched(*self.guard(self.send("claim_ids: c1\nx", to=OTHER_TYP), led, target_type=OTHER_TYP, apply=False))

    def test_g09_a_pass_that_is_not_standing_does_not_allow(self):
        led = Led().fail("c1", downstream=TYP)
        res, specs = self.guard(self.send("claim_ids: c1\nx"), led, target_type=TYP, apply=False)
        self.assertEqual(res["decision"], "deny")
        led = Led().pending("c1", downstream=TYP)
        self.assertEqual(self.guard(self.send("claim_ids: c1\nx"), led, target_type=TYP, apply=False)[0]["decision"], "deny")

    def test_g09_target_that_is_not_a_guarded_type_is_untouched(self):
        for tt in ("implement", "check", "Kernel-Design-Impl", ""):                       # resolved, and not guarded
            self.assertUntouched(*self.guard(self.send("go on"), target_type=tt))

    def test_g09_target_that_cannot_be_resolved_is_a_recorded_gap_not_an_allow_in_silence(self):
        for tt in (None, 5, ["kernel-implement"]):
            res, specs = self.guard(self.send("go on"), target_type=tt)
            self.assertEqual((res["decision"], [(s[0], s[3]["kind"], s[3]["what"]) for s in specs]), ("allow", [("hook_gap", "field_unreadable", "send_target")]), tt)

    def test_g09_message_text_may_sit_in_content_or_a_message_object(self):
        led = with_standing()
        p = {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage", "tool_input": {"to": TYP, "content": "claim_ids: c1\nx"}}
        self.assertUntouched(*self.guard(p, led, target_type=TYP, apply=False))
        p["tool_input"] = {"to": TYP, "message": {"content": "claim_ids: c1\nx"}}
        self.assertUntouched(*self.guard(p, led, target_type=TYP, apply=False))
        p["tool_input"] = {"to": TYP, "message": {"content": 5}}
        self.assertEqual(self.guard(p, led, target_type=TYP, apply=False)[0]["decision"], "deny")

    def test_g09_unproved_combination_is_allowed_with_one_gap(self):
        led = Led()
        env = {"HOME": self.home}
        res, specs = self.guard(self.send("go"), led, env=env, target_type=TYP)
        self.assertEqual((res["decision"], [s[3] for s in specs]), ("allow", [{"kind": "combo_unproved", "combo": "main:SendMessage", "slice": "S6"}]))
        self.assertEqual(self.guard(self.send("go"), led, env=env, target_type=TYP)[1], [])

    def test_g09_a_ledger_that_cannot_be_trusted_allows(self):
        led = Led()
        fold = F.fold(led.rows, NOW)
        fold.ledger_problems = ["chain_break:seq1"]
        self.assertEqual(L.ledger_trust(fold), "open")
        # the number is pinned: this test's own root and home hold the counter file, so the two calls are n=1 and n=2 (one budget), and the
        # call after the bound is the deny.
        for want, (p, kw) in enumerate(((self.send("go"), {"target_type": TYP}), (self.payload("Bash", command="claude --agent kernel-implement"), {})), 1):
            res, specs = self.guard(p, led, fold=fold, apply=False, **kw)           # CA-4 (G32): allowed, bounded, one recorded gap row
            self.assertEqual(res["decision"], "allow")
            self.assertEqual([s[0] for s in specs], ["hook_gap"])
            self.assertEqual(specs[0][3], {"kind": "chain_break_failopen", "what": "guard", "slice": "S6", "n": want})
        for _ in range(S.const("chain_break_failopen_max") - 2):
            self.guard(self.send("go"), led, fold=fold, apply=False, target_type=TYP)
        res, specs = self.guard(self.send("go"), led, fold=fold, apply=False, target_type=TYP)
        self.assertEqual((res["decision"], res["kind"], specs), ("deny", "chain_break_denied", []))
        self.assertNotIn("skip it, list it as blocked", res["text"])                       # interactive: the text is unchanged
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        try:
            res, _ = self.guard(self.send("go"), led, fold=fold, apply=False, target_type=TYP)
        finally:
            del os.environ["LAIATH_HEADLESS_GOAL"]
        self.assertEqual(res["kind"], "chain_break_denied")
        self.assertEqual(res["text"].replace("\nDETAIL: ", " ").count(I.HEADLESS_EXIT_NOTE[2:]), 1, res["text"])      # headless: the exit clause, once

    def test_g09_a_path_rule_does_not_depend_on_the_ledger_trust(self):
        led = Led()
        fold = F.fold(led.rows, NOW)
        fold.ledger_problems = ["chain_break:seq1"]
        res, specs = self.guard(self.payload("Write", file_path=self.switch), led, fold=fold, apply=False)
        self.assertEqual(res["decision"], "deny")

    def test_g09_send_target_missing_is_a_gap(self):
        for ti in ({}, {"message": "x"}, {"to": 5}, {"to": ""}, {"to": None}, {"to": ["a"]}):
            p = {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage", "tool_input": ti}
            res, specs = self.guard(p, target_type=TYP)
            self.assertEqual((res["decision"], [s[3]["what"] for s in specs]), ("allow", ["send_target"]), ti)

    def test_g09_resolve_send_target_reads_the_meta_file_of_the_agent(self):
        sub = os.path.join(self.tmp, "t", "sess", "subagents")
        os.makedirs(sub)
        tp = os.path.join(self.tmp, "t", "sess.jsonl")
        for aid, typ in (("abc123", TYP), ("def456", "implement"), ("ghi789", OTHER_TYP)):
            with open(os.path.join(sub, "agent-%s.meta.json" % aid), "w") as f:
                json.dump({"agentType": typ}, f)
        with open(os.path.join(sub, "agent-bad.meta.json"), "w") as f:
            f.write("{nope")
        with open(os.path.join(sub, "agent-num.meta.json"), "w") as f:
            json.dump({"agentType": 5}, f)
        want = {"abc123": TYP, "agent-abc123": TYP, "def456": "implement", "ghi789": OTHER_TYP, "bad": None, "num": None, "missing": None,
                TYP: TYP, "implement": None, "*": None, "../x": None, "..": None, "": None, "a/b": None}
        for to, typ in want.items():
            p = {"transcript_path": tp, "tool_input": {"to": to}}
            self.assertEqual(I.resolve_send_target(p), typ, to)
        for tpath in (None, 5, "no-extension", tp[:-6]):
            self.assertIsNone(I.resolve_send_target({"transcript_path": tpath, "tool_input": {"to": "abc123"}}), tpath)
        self.assertEqual(I.resolve_send_target({"tool_input": {"target": TYP}}), TYP)
        self.assertEqual(I.resolve_send_target({"tool_input": {"recipient": TYP}}), TYP)
        self.assertIsNone(I.resolve_send_target({"tool_input": 5}))
        self.assertIsNone(I.resolve_send_target({}))

    def test_g10_child_cli_launch_of_a_guarded_type_without_a_header_is_denied(self):
        led = with_standing()
        for cmd in ("claude --agent kernel-design-impl", "claude -p 'do it' --agent kernel-implement", "claude --agent=kernel-implement -p x",
                    "timeout 60 claude -p x --agent kernel-design-impl", "FOO=1 claude --agent kernel-design-impl", "/usr/local/bin/claude --agent kernel-implement",
                    "cd x && claude --agent kernel-implement -p 'claim_ids: c9'", "nohup claude --agent kernel-implement &", "bash -c 'claude --agent kernel-implement'",
                    "sh -c \"claude --agent=kernel-implement -p hi\"", "eval claude --agent kernel-implement", "claude -p $'x' --agent kernel-implement",
                    "claude -p 'claim_ids: c1' --agent kernel-implement"):
            p = self.payload("Bash", command=cmd)
            res, specs = self.guard(p, led, apply=False)
            typ = I.launch_type(cmd)[0]
            self.assertIn(typ, (TYP, OTHER_TYP), cmd)
            self.assertDenied(res, specs, "Bash", "child_launch", typ)

    def test_g10_header_in_one_of_the_arguments_with_standing_allows(self):
        led = with_standing()
        for cmd in ("claude -p 'claim_ids: c1\nimplement' --agent kernel-design-impl", "claude --agent kernel-design-impl -p 'claim_ids: c1,c2\nx'",
                    "claude --agent=kernel-design-impl 'claim_ids: [\"c1\"]\nx'", "bash -c \"claude --agent kernel-design-impl -p 'claim_ids: c1\nx'\"",
                    "claude -p \"\nclaim_ids: c1\nx\" --agent kernel-design-impl"):
            self.assertUntouched(*self.guard(self.payload("Bash", command=cmd), led, apply=False))

    def test_g10_header_must_have_standing_for_that_type(self):
        led = with_standing(OTHER_TYP)
        res, specs = self.guard(self.payload("Bash", command="claude -p 'claim_ids: c1\nx' --agent kernel-design-impl"), led, apply=False)
        self.assertEqual(res["decision"], "deny")
        self.assertUntouched(*self.guard(self.payload("Bash", command="claude -p 'claim_ids: c1\nx' --agent kernel-implement"), led, apply=False))

    def test_g10_commands_that_are_no_launch_of_a_guarded_type_are_untouched(self):
        for cmd in ("claude --agent implement", "claude --agent Kernel-Implement", "claude --agent kernel-implement-x", "echo claude --agent kernel-implement",
                    "ls --agent kernel-implement", "claude -p kernel-implement", "claude --agent", "claude kernel-implement --agent", "grep claude --agent=kernel-implement f",
                    "claude -p x", "git commit -m 'claude --agent kernel-implement'"):
            self.assertIsNone(I.launch_type(cmd)[0], cmd)
            self.assertUntouched(*self.guard(self.payload("Bash", command=cmd)))

    def test_g10_segments_do_not_mix_a_claude_word_and_an_agent_flag(self):
        self.assertIsNone(I.launch_type("claude -p x; echo --agent kernel-implement")[0])
        self.assertIsNone(I.launch_type("echo --agent kernel-implement && claude -p x")[0])
        self.assertEqual(I.launch_type("echo hi && claude --agent kernel-implement")[0], OTHER_TYP)

    def test_g10_unproved_combination_is_allowed_with_one_gap(self):
        led = Led()
        env = {"HOME": self.home}
        p = self.payload("Bash", agent_id="a1", command="claude --agent kernel-implement")      # subagent:Bash is proved now; the unproved state is reached by taking it off the list
        self.assertEqual(self.guard(p, led, env=env)[0]["decision"], "deny")
        self.off_list("subagent:Bash")
        res, specs = self.guard(p, led, env=env)
        self.assertEqual((res["decision"], [s[3]["combo"] for s in specs]), ("allow", ["subagent:Bash"]))

    def test_g10_both_dispatch_denies_name_the_type_in_the_detail_line(self):
        res, specs = self.guard(self.payload("Bash", command="claude --agent kernel-implement"))
        self.assertIn("kernel-implement", res["text"].split("\n")[3])


# ---- G11 .. G14 -----------------------------------------------------------------------------------------------------------------
class TestLockKillSwitchLibrary(Base):
    def test_g11_the_deny_of_a_lock_timeout_is_the_decision_text(self):
        """The shell sends `static_deny` when the lock timed out; it must be the text `guard_decision` sends (the process test is in the hook file)."""
        for p in (self.payload("Write", file_path=self.switch), self.payload("Bash", command="rm -rf .laiath/.claim-ledger"),
                  self.payload("Edit", agent_id="a1", file_path=os.path.join(self.keydir, "seal.key"))):
            v = I.static_verdict(p, self.root, self.env)
            sd = I.static_deny(p, v, self.env)
            res, _specs = self.guard(p)
            # HOOK-CHANGE-TRIAGE hook-message-contract: the hook deny results carry no `system` key (no user-only copy); failure was "KeyError: 'system'"; verdict: BOTH; evidence: SID-009 M3 and _claim_integrity.py static_deny; action: static_deny drops its `system: None` key and the comparison covers decision, kind and text.
            self.assertEqual(sd, {k: res[k] for k in ("decision", "kind", "text")})
            self.assertNotIn("system", sd)

    def test_g11_static_deny_is_none_for_anything_that_needs_the_ledger_or_is_unproved(self):
        led = Led()
        for p in (self.payload("Write"), self.payload("Bash", command="ls"), self.payload("Bash", command="claude --agent kernel-implement"),
                  {"session_id": "s1", "tool_name": "SendMessage", "tool_input": {"to": TYP}}, {}):
            self.assertIsNone(I.static_deny(p, I.static_verdict(p, self.root, self.env, TYP), self.env))
        p = self.payload("Bash", agent_id="a1", command="rm -rf .laiath/.claim-ledger")        # subagent:Bash is proved now (a deny); taken off the list it is the unproved combination (None)
        env = {"HOME": self.home}
        self.assertEqual(I.static_deny(p, I.static_verdict(p, self.root, env), env)["decision"], "deny")
        self.off_list("subagent:Bash")
        self.assertIsNone(I.static_deny(p, I.static_verdict(p, self.root, env), env))
        for v in (None, [], "x", {"kind": "hit"}):
            try:
                self.assertIsNone(I.static_deny(p, v, self.env))
            except KeyError:
                self.assertEqual(v, {"kind": "hit"})        # a verdict this module never builds (no tool): the shell never passes it

    def test_g11_dispatch_rows_allow_when_no_ledger_can_be_read(self):
        # the decision of a dispatch row needs rows; the shell allows when `transact` returns None (a gap is spooled by the library)
        p = self.payload("Bash", command="claude --agent kernel-implement")
        v = I.static_verdict(p, self.root, self.env)
        self.assertEqual((v["kind"], I.static_deny(p, v, self.env)), ("dispatch", None))

    def test_g12_an_honoured_kill_switch_allows_and_records_flag_off(self):
        wanted = [("flag_off", {"slice": "*", "value": "*:99"}, ("*", "*:99"))]
        ks = (True, "env", wanted)
        led = Led()
        for p in (self.payload("Write", file_path=self.switch), self.payload("Bash", command="rm -rf .laiath/.claim-ledger"),
                  self.payload("Bash", command="claude --agent kernel-implement")):
            res, specs = self.guard(p, led, ks=ks, apply=False)
            self.assertEqual(res["decision"], "allow")
            self.assertEqual([s[0] for s in specs], ["flag_off"])

    def test_g12_kill_switch_read_for_slice_s6_honours_star_and_flags_s6_as_invalid_until_activation(self):
        now = T0
        env = {"CLAIM_GATE_BYPASS": "*:%d" % int(now + 600)}
        off, src, wanted = L.kill_switch_eval(self.root, "S6", now, env)
        self.assertEqual((off, src), (True, "env"))
        env = {"CLAIM_GATE_BYPASS": "S6:%d" % int(now + 600)}
        off, _src, wanted = L.kill_switch_eval(self.root, "S6", now, env)
        self.assertTrue(off)                                             # `S6` joins `slice_ids` in activation
        self.assertEqual([w[0] for w in wanted], ["flag_off"])
        self.assertIn("S6", S.schema()["slice_ids"])
        env = {"CLAIM_GATE_BYPASS": "S99:%d" % int(now + 600)}
        off99, _src99, wanted99 = L.kill_switch_eval(self.root, "S6", now, env)
        self.assertFalse(off99)
        self.assertEqual([w[0] for w in wanted99], ["bypass"])
        self.assertNotIn("S99", S.schema()["slice_ids"])

    def test_g12_an_off_switch_that_is_not_honoured_leaves_the_guard_on(self):
        ks = (False, "", [])
        self.assertEqual(self.guard(self.payload("Write", file_path=self.switch), ks=ks)[0]["decision"], "deny")

    def test_g13_unusable_session_or_clock_allows(self):
        for sid in (None, "", "  ", 5, ["s"], {"a": 1}, True):
            p = self.payload("Write", file_path=self.switch)
            p["session_id"] = sid
            self.assertUntouched(*self.guard(p))
        for now in (None, float("nan"), float("inf"), "x", True):
            res, specs = I.guard_decision(self.payload("Write", file_path=self.switch), [], F.fold([], NOW), now, self.root, None, self.env)
            self.assertEqual((res["decision"], specs), ("allow", []), now)

    def test_g14_library_appends_are_not_tool_calls_and_are_unaffected(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, ".laiath"))
            r1 = L.append(td, "s1", "declared", "c1", OWNER, {"text": "x", "claim_kind": "other"}, at=T0)
            _res, written = L.transact(td, "s1", lambda rows, fold: ({"ok": 1}, [("hook_gap", None, None, {"kind": "field_unreadable", "what": "x"}, None)]))
            rows, problems = L.read_rows(td, "s1")
            self.assertEqual((r1["seq"], len(written), [r["seq"] for r in rows], problems), (1, 1, [1, 2], []))
            self.assertIn("s", rows[0])             # the shipped schema seals (CA-5, G36): the harness key of this process seals the row
            self.assertTrue(S.seal_enabled())

    def test_g14_a_missing_seal_key_still_records_a_hook_gap_row_and_never_blocks_the_write(self):
        with tempfile.TemporaryDirectory() as td, no_seal_key():
            os.makedirs(os.path.join(td, ".laiath"))
            r1 = L.append(td, "s1", "declared", "c1", OWNER, {"text": "x", "claim_kind": "other"}, at=T0)
            L.transact(td, "s1", lambda rows, fold: ({"ok": 1}, [("hook_gap", None, None, {"kind": "field_unreadable", "what": "x"}, None)]))
            rows, problems = L.read_rows(td, "s1")
            gaps = [r for r in rows if r["kind"] == "hook_gap" and r["data"].get("kind") == "seal_key_missing"]
            self.assertEqual((r1["seq"], problems, ["s" in r for r in rows if r["kind"] != "hook_gap"], len(gaps)), (1, [], [False], 1))

    def test_g14_the_ledger_directory_of_the_library_is_the_directory_the_guard_protects(self):
        self.assertEqual(I.protected(self.root, self.env)[0][:2], ("ledger_path", os.path.realpath(L.ledger_dir(self.root))))
        # WP5/R8: protected() appends mode_file after seal_key
        self.assertEqual([r for r, _p, _d in I.protected(self.root, self.env)], ["ledger_path", "kill_switch_file", "seal_key", "mode_file"])
        self.assertEqual(I.protected(self.root, {"HOME": self.home})[2][1], self.keydir)

    def test_g14_the_kill_switch_file_the_guard_protects_is_the_one_the_library_reads_and_the_funnel_writes(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HOOKS_DIR)), ".laiath", "scripts"))
        self.assertTrue(self.switch.endswith(os.path.join(".laiath", ".claim-gates-off")))
        for path in (os.path.join(LIVE_HOOKS_DIR, "..", "..", ".laiath", "scripts", "claim_funnel.py"), os.path.join(LIVE_HOOKS_DIR, "_claim_ledger.py")):
            with open(path, encoding="utf-8") as f:
                self.assertIn(".claim-gates-off", f.read(), path)


# ---- rows and schema ------------------------------------------------------------------------------------------------------------
class TestGuardDeniedForensicFields(Base):
    """C1b: a guard_denied row carries `cmd_sha256` and a redacted `tool_input_head` (200 chars) so a later review can classify the deny; the dedup ignores them."""

    CMD = "rm -rf .laiath/.claim-ledger"

    def test_row_carries_sha_and_head(self):
        import hashlib
        res, specs = self.guard(self.payload("Bash", command=self.CMD))
        self.assertEqual(res["decision"], "deny")
        data = specs[0][3]
        self.assertEqual(data["cmd_sha256"], hashlib.sha256(self.CMD.encode()).hexdigest())
        self.assertEqual(data["tool_input_head"], self.CMD)

    def test_head_is_cut_at_200_and_secrets_are_redacted(self):
        cmd = "rm -rf .laiath/.claim-ledger # tok" + "en=abcd1234secret gh" + "p_ABCDEFGHIJ123456 " + "x" * 400
        res, specs = self.guard(self.payload("Bash", command=cmd))
        head = specs[0][3]["tool_input_head"]
        self.assertLessEqual(len(head), 200 + 40)
        self.assertNotIn("abcd1234secret", head)
        self.assertNotIn("ghp_ABCDEFGHIJ123456", head)
        self.assertIn("<redacted>", head)
        import hashlib
        self.assertEqual(specs[0][3]["cmd_sha256"], hashlib.sha256(cmd.encode()).hexdigest())

    def test_write_tool_row_carries_the_file_path(self):
        res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.root, ".laiath", ".claim-ledger", "x.jsonl")))
        self.assertEqual(res["decision"], "deny")
        self.assertTrue(specs[0][3]["tool_input_head"].endswith("x.jsonl"))
        self.assertEqual(len(specs[0][3]["cmd_sha256"]), 64)

    def test_identical_deny_adds_no_second_row(self):
        led = Led()
        r1, s1 = self.guard(self.payload("Bash", command=self.CMD), led)
        r2, s2 = self.guard(self.payload("Bash", command=self.CMD + "  "), led)      # a different command, same tool/target/rule: still one row per owner
        self.assertEqual((len(s1), len(s2)), (1, 0))
        self.assertEqual(r2["decision"], "deny")


class TestRowsAndSchema(Base):
    def test_the_guard_row_is_neutral_to_the_fold(self):
        led = Led().passed("c1").fail("c2")
        before = F.fold(led.rows, NOW)
        _res, specs = self.guard(self.payload("Write", file_path=self.switch), led)
        after = F.fold(led.rows, NOW)
        self.assertEqual([s[0] for s in specs], ["guard_denied"])
        self.assertEqual({k: (c.state, c.round, c.downstream) for k, c in before.claims.items()},
                         {k: (c.state, c.round, c.downstream) for k, c in after.claims.items()})
        self.assertEqual(F.c2_state(led.rows[:-1]), F.c2_state(led.rows))
        self.assertEqual(before.problems, after.problems)

    def test_the_decision_writes_only_the_guard_row_the_gap_rows_and_the_kill_switch_rows(self):
        allowed = {"guard_denied", "hook_gap", "flag_off", "bypass"}
        for cmd in ADVERSARIAL[:12] + RO_MARKER[:4] + BENIGN[:4]:
            self.assertTrue({s[0] for s in self.guard(self.payload("Bash", command=cmd), apply=False)[1]} <= allowed)

    def test_guard_rules_listed_in_the_schema_are_exactly_those_the_decision_can_write(self):
        seen = set()
        for cmd in ADVERSARIAL:
            seen |= {s[3]["rule"] for s in self.guard(self.payload("Bash", command=cmd), apply=False)[1]}
        for path in (self.switch, os.path.join(self.ledger, "x"), os.path.join(self.keydir, "k"), os.path.join(self.home, ".claude", "settings.json"),
                     os.path.join(self.root, ".laiath", ".claim-audit-mode")):
            seen |= {s[3]["rule"] for s in self.guard(self.payload("Write", file_path=path), apply=False)[1]}
        led = with_standing()
        seen |= {s[3]["rule"] for s in self.guard({"session_id": "s1", "tool_name": "SendMessage", "tool_input": {"to": TYP, "message": "x"}}, led,
                                                  target_type=TYP, apply=False)[1]}
        seen |= {s[3]["rule"] for s in self.guard(self.payload("Bash", command="claude --agent kernel-implement"), led, apply=False)[1]}
        self.assertEqual(seen, set(S.schema()["guard_rules"]))
        self.assertEqual(S.schema()["guard_rules"], ["ledger_path", "kill_switch_file", "seal_key", "settings_file", "bash_marker", "resume_unguarded", "child_launch", "mode_file"])

    def test_guard_rule_next_each_hit_and_marker_rule_prints_its_own_next_and_static_deny_prints_the_same_text(self):
        """U1: one payload per rule; `guard_decision` and `static_deny` give one text; line 2 is the rule's own NEXT; `mode_file` keeps the generic pair."""
        generic = S.schema()["deny_text"]["guard_denied"][1]
        cases = [
            ("ledger_path", self.payload("Write", file_path=os.path.join(self.ledger, "x.jsonl"))),
            ("kill_switch_file", self.payload("Write", file_path=self.switch)),
            ("seal_key", self.payload("Edit", agent_id="a1", file_path=os.path.join(self.keydir, "seal.key"))),
            ("settings_file", self.payload("Write", file_path=os.path.join(self.home, ".claude", "settings.json"), content="export CLAIM_GATE_BYPASS=*:1")),
            ("bash_marker", self.payload("Bash", command="rm -rf .laiath/.claim-ledger")),
            ("mode_file", self.payload("Write", file_path=os.path.join(self.root, ".laiath", ".claim-audit-mode"))),
        ]
        seen_next = set()
        for rule, p in cases:
            # HOOK-CHANGE-TRIAGE guard-rule-next: same change as the mark above (per-rule guard NEXT); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next; action: test added.
            res, specs = self.guard(p, apply=False)
            data = self.assertDenied(res, specs, p["tool_name"], rule)
            self.assertEqual(data["rule"], rule)
            line2 = res["text"].split("\n")[1]
            self.assertEqual(line2, "NEXT: " + (generic if rule == "mode_file" else RULE_NEXT[rule]), rule)
            seen_next.add(line2)
            sd = I.static_deny(p, I.static_verdict(p, self.root, self.env), self.env)
            self.assertEqual(sd, {k: res[k] for k in ("decision", "kind", "text")}, rule)
        self.assertEqual(len(seen_next), len(cases))                    # six rules, six different line 2

    def test_guard_rule_next_dispatch_rules_print_their_own_next_with_the_detail_from_the_branch(self):
        """U5: `child_launch` and `resume_unguarded` have a verdict without `target`; the DETAIL line is the `no claim with standing` text (headless: with the exit clause)."""
        import unittest.mock as mock
        for headless in (False, True):
            for rule, p, tt, typ in (("child_launch", self.payload("Bash", command="claude --agent kernel-implement"), None, OTHER_TYP),
                                     ("resume_unguarded", {"session_id": "s1", "cwd": self.root, "tool_name": "SendMessage",
                                                           "tool_input": {"to": TYP, "message": "go on"}}, TYP, TYP)):
                with mock.patch.dict(os.environ, {"LAIATH_HEADLESS_GOAL": "1"} if headless else {}, clear=False):
                    if not headless:
                        os.environ.pop("LAIATH_HEADLESS_GOAL", None)
                    v = I.static_verdict(p, self.root, self.env, tt)
                    self.assertEqual((v["kind"], v["rule"], "target" in v), ("dispatch", rule, False))
                    res, specs = self.guard(p, Led(), target_type=tt, apply=False)
                # HOOK-CHANGE-TRIAGE guard-rule-next: same change as the mark above (per-rule guard NEXT); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next; action: test added.
                data = self.assertDenied(res, specs, p["tool_name"], rule, typ)
                self.assertEqual(data["target"], typ)
                lines = res["text"].split("\n")
                self.assertEqual(lines[1], "NEXT: " + RULE_NEXT[rule])
                self.assertTrue(lines[3].startswith("DETAIL: no claim with standing for %s is listed in a `claim_ids:` header." % typ), lines[3])
                self.assertEqual(I.HEADLESS_EXIT_NOTE in lines[3], headless, lines[3])

    # HOOK-CHANGE-TRIAGE guard-rule-next: _claim_integrity.py _guard_text prints the rule's own NEXT; failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next, _claim_integrity.py _guard_text; action: test added.
    def test_guard_rule_next_a_rule_without_an_entry_keeps_the_generic_pair(self):
        generic = S.schema()["deny_text"]["guard_denied"]
        text = I._guard_text("claim-integrity-guard", {"rule": "mode_file"}, "rule mode_file: x")
        self.assertEqual(text, S.contract_message("claim-integrity-guard", "denied", "guard_denied", generic[0], generic[1], ["rule mode_file: x"]))
        self.assertEqual(I._guard_text("claim-integrity-guard", {"rule": "no_such_rule"}, "d"),
                         S.contract_message("claim-integrity-guard", "denied", "guard_denied", generic[0], generic[1], ["d"]))

    # HOOK-CHANGE-TRIAGE guard-rule-next: _claim_integrity.py _guard_text prints the rule's own NEXT; failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next, _claim_integrity.py _guard_text; action: test added.
    def test_guard_rule_next_shape(self):
        """U2: the keys are `guard_rules` minus `mode_file`; each value is one ASCII sentence ending `.`, no placeholder, no `plan` word, and line 2 of the text fits 400 bytes."""
        import re
        sc = S.schema()
        nxt = sc["guard_rule_next"]
        self.assertEqual(set(nxt), set(sc["guard_rules"]) - {"mode_file"})
        self.assertEqual(len(nxt), 7)
        cause = sc["deny_text"]["guard_denied"][0]
        for rule, sentence in nxt.items():
            self.assertIsInstance(sentence, str, rule)
            self.assertTrue(sentence.endswith("."), rule)
            # HOOK-CHANGE-TRIAGE guard-rule-next: same change as the mark above (per-rule guard NEXT); failure was "none (new coverage)"; verdict: ADDED; evidence: claim_schema.json guard_rule_next; action: test added.
            self.assertIsNone(re.search(r"\.\s", sentence), rule)           # one sentence
            self.assertNotIn("{const:", sentence, rule)
            sentence.encode("ascii")
            self.assertNotIn("plan", sentence.lower(), rule)
            text = S.contract_message("claim-integrity-guard", "denied", "guard_denied", cause, sentence, ["d"])
            line2 = text.split("\n")[1]
            self.assertEqual(line2, "NEXT: " + sentence, rule)
            self.assertLessEqual(len(line2.encode("utf-8")), 400, rule)
            self.assertEqual(sentence, RULE_NEXT[rule], rule)

    def test_guard_denied_is_one_deny_kind_one_event_one_owner(self):
        sc = S.schema()
        self.assertEqual(sc["guard_deny_kinds"], ["guard_denied"])
        self.assertIn("guard_denied", sc["deny_text"])
        self.assertEqual(sc["event_data"]["guard_denied"], ["tool", "target", "rule", "cmd_sha256", "tool_input_head"])
        self.assertEqual(sc["events"]["guard_denied"], "claim-integrity-guard:S6")
        for lst in ("other_deny_kinds", "pass_deny_kinds"):
            self.assertNotIn("guard_denied", sc[lst])

    def test_the_row_data_keys_are_the_event_data_list(self):
        _res, specs = self.guard(self.payload("Write", file_path=self.switch))
        self.assertEqual(list(specs[0][3]), S.schema()["event_data"]["guard_denied"])

    def test_schema_version_and_constants_are_not_bumped_by_the_build(self):
        sc = S.schema()
        # HOOK-CHANGE-TRIAGE schema-constants: the schema version, constants_version 17 (the author-hold wait lowered below the prompt-cache lifetime) and the absent guard timeout key stay as built;
        # failure was "constants_version pinned at 16, schema holds 17; hook_timeouts_s pinned beside it"; verdict: BOTH;
        # evidence: the constants version and the timeout map of the claim schema are pinned together; version 17 changes in_hook_wait_s 420 to 240.
        self.assertEqual((sc["schema_version"], sc["constants_version"]), (2, 17))  # CA-3 bumps the constants to 7 (C8_author_hold_ceiling), CA-4 to 8 (chain_break_failopen_max), to 9 (cite_cap), to 10, to 11, to 12
        self.assertNotIn("claim-integrity-guard", sc["constants"].get("hook_timeouts_s", {}))
        self.assertIn("S6", sc["slice_ids"])

    def test_the_seal_flag_is_on_and_the_integrity_block_is_complete(self):
        b = S.integrity()
        self.assertIs(b["seal"], True)
        self.assertEqual(sorted(b), ["key_path", "protected", "seal"])
        # WP5/R8: the schema list gained the mode file and its env var
        self.assertEqual(b["protected"], [".claim-ledger", ".claim-gates-off", "CLAIM_GATE_BYPASS", ".claim-audit-mode", ".laiath/.claim-audit", "seal.key", "LAIATH_CLAIM_AUDIT"])

    def test_the_integrity_reader_is_total(self):
        old = S.schema().get("integrity")
        try:
            for v in (None, 5, "x", [1], True):
                S.schema()["integrity"] = v
                self.assertEqual(S.integrity(), {})
                self.assertFalse(S.seal_enabled())
            for v in ("true", 1, "yes", None, [True], {"a": 1}):
                S.schema()["integrity"] = {"seal": v}
                self.assertFalse(S.seal_enabled(), v)
            S.schema()["integrity"] = {"seal": True}
            self.assertTrue(S.seal_enabled())
            del S.schema()["integrity"]
            self.assertEqual(S.integrity(), {})
        finally:
            S.schema()["integrity"] = old

    def test_the_guard_is_registered_in_settings_file(self):
        base = os.path.join(LIVE_HOOKS_DIR, "..")
        with open(os.path.join(base, "settings.json"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("claim-integrity-guard", text)
        self.assertNotIn("_claim_integrity", text)
        cfg = json.loads(text)
        groups = cfg["hooks"]["PreToolUse"]
        self.assertTrue(any("claim-integrity-guard" in json.dumps(g) for g in groups))

    def test_the_readme_row_says_registered_and_active(self):
        with open(os.path.join(LIVE_HOOKS_DIR, "README.md"), encoding="utf-8") as f:
            rows = [ln for ln in f.read().splitlines() if "claim-integrity-guard" in ln]
        self.assertEqual(len(rows), 1)
        self.assertIn("registered and active", rows[0].lower())

    def test_the_hook_is_listed_in_not_in_settings_of_the_hook_error_test(self):
        with open(os.path.join(TESTS_DIR, "test_hook_errors.py"), encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn('"claim-integrity-guard"', text.split("NOT_IN_SETTINGS = ", 1)[1].split("}", 1)[0])


class TestCorpora(Base):
    def test_every_benign_and_adversarial_command_is_classified_the_same_way_by_the_static_verdict(self):
        for cmd in BENIGN + RO_MARKER:
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "none", cmd)
        for cmd in ADVERSARIAL:
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "marker", cmd)

    def test_split_command_handles_quotes_comments_and_separators(self):
        sc = I.split_command
        self.assertEqual(sc("a b; c  d | e && f || g & h\ni"), [["a", "b"], ["c", "d"], ["e"], ["f"], ["g"], ["h"], ["i"]])
        self.assertEqual(sc("a 'b c' \"d e\" f\\ g"), [["a", "b c", "d e", "f g"]])
        self.assertEqual(sc("a '; |' \"&&\""), [["a", "; |", "&&"]])
        self.assertEqual(sc("a \"x\\\"y\" 'z\\'"), [["a", 'x"y', "z\\"]])
        self.assertEqual(sc("a # comment ; b\nc"), [["a"], ["c"]])
        self.assertEqual(sc("a#b"), [["a#b"]])
        self.assertEqual(sc("a '' b"), [["a", "", "b"]])
        self.assertEqual(sc("a 'unterminated"), None)
        self.assertEqual(sc('a "unterminated'), None)
        self.assertEqual(sc(""), [])
        self.assertEqual(sc("(a; b)"), [["a"], ["b"]])
        self.assertEqual(sc("a \\\nb"), [["a", "b"]])
        self.assertEqual(sc("\"a\\\nb\""), [["ab"]])

    def test_realpath_failures_are_no_hit(self):
        for t in ("a\0b", "x" * (I.PATH_MAX + 1), "", None, 5, ["a"]):
            self.assertIsNone(I.path_hit(t, self.root, self.root, self.env))

    def test_protected_places_without_a_key_path_in_the_schema(self):
        old = S.schema()["integrity"]
        try:
            S.schema()["integrity"] = dict(old, key_path=None)
            # WP5/R8: mode_file is appended even without a key path
            self.assertEqual([r for r, _p, _d in I.protected(self.root, self.env)], ["ledger_path", "kill_switch_file", "mode_file"])
            del S.schema()["integrity"]
            self.assertEqual(I.bash_verdict("rm -rf .claim-ledger"), {"marker": None, "ro": True})       # no schema list, no string marker
            self.assertEqual(I.bash_verdict("python3 claim_funnel.py flag S1")["marker"], "claim_funnel flag")      # the funnel marker is code
        finally:
            S.schema()["integrity"] = old


# ---- fix pass 1: known-answer tables and the rows of and
K, D = OTHER_TYP, TYP
# command -> type of the first launch (None: no launch). The oracle of the launch reader: a wrapper, a keyword, a substitution or a quote trick
# never hides a launch (normalize, then judge), and a command that only prints the words launches nothing. Written by hand, not derived from the code.
LAUNCH_TABLE = [
    ("claude --agent kernel-implement", K),
    ("if true; then claude --agent kernel-implement; fi", K),
    ("for i in 1 2; do claude -p x --agent kernel-implement; done", K),
    ("while true; do claude --agent kernel-implement; done", K),
    ("true && { claude --agent kernel-implement; }", K),
    ("! claude --agent kernel-implement", K),
    ("if x; then :; else claude --agent kernel-implement; fi", K),
    ("bash -lc 'claude --agent kernel-implement'", K),
    ("env bash -c 'claude --agent kernel-implement'", K),
    ("env -i FOO=1 claude --agent kernel-implement", K),
    ("sudo -u root claude --agent kernel-implement", K),
    ("sudo -E env FOO=1 bash -c \"claude --agent=kernel-implement\"", K),
    ("timeout 5 bash -c 'claude --agent kernel-implement'", K),
    ("time claude --agent kernel-implement", K),
    ("nohup claude --agent kernel-implement &", K),
    ("echo x | xargs claude --agent kernel-implement", K),
    ("xargs -I{} claude --agent kernel-implement {}", K),
    ("(claude --agent kernel-implement)", K),
    ("( cd x; claude --agent kernel-implement )", K),
    ("echo $(claude --agent kernel-implement)", K),
    ("echo `claude --agent kernel-implement`", K),
    ("x=$(claude --agent kernel-implement)", K),
    ("eval 'claude --agent kernel-implement'", K),
    ("eval claude --agent kernel-implement", K),
    ("ssh host 'claude --agent kernel-implement'", K),
    ("cl''aude --agent kernel-implement", K),
    ("\"claude\" --agent kernel-implement", K),
    ("/usr/local/bin/claude --agent kernel-implement", K),
    ("claude.exe --agent kernel-implement", K),
    ("bash -c \"bash -c 'bash -c \\\"claude --agent kernel-implement\\\"'\"", K),
    ("FOO='a b' claude --agent kernel-implement", K),
    ("claude --agent kernel-design-impl --agent kernel-implement", D),
    ("python3 -c \"claude -p x --agent kernel-implement\"", K),             # an unknown program: fail closed
    ("bash run.sh claude --agent kernel-implement", K),                    # the residual false deny named in
    ("echo claude --agent kernel-implement", None),
    ("echo 'claude --agent kernel-implement'", None),
    ("printf '%s' 'claude --agent kernel-implement'", None),
    ("git commit -m 'claude --agent kernel-implement'", None),
    ("grep -r 'claude --agent kernel-implement' .", None),
    ("cat notes.md # claude --agent kernel-implement", None),
    ("claude --agent implement", None),
    ("claude --agent kernel-implement-x", None),
    ("claude -p x; echo --agent kernel-implement", None),
    ("echo --agent kernel-implement && claude -p x", None),
    ("claude --agent 'kernel-implement", K),                               # unparsable: scanned flat, a launch
    ("ls --agent kernel-implement", None),
    ("claude --version", None),
]


def nested(depth, inner):
    """`inner` inside `depth` levels of `bash -c '...'`, each level quoted the way a shell would need."""
    s = inner
    for _ in range(depth):
        s = "bash -c " + "'" + s.replace("'", "'\\''") + "'"
    return s


class TestLaunchReader(Base):
    def test_known_answer_table_of_wrapped_forms(self):
        for cmd, want in LAUNCH_TABLE:
            self.assertEqual(I.launch_type(cmd)[0], want, cmd)

    def test_a_wrapped_launch_without_a_header_is_denied_and_no_launch_is_untouched(self):
        for cmd, want in LAUNCH_TABLE:
            p = self.payload("Bash", command=cmd)
            res, specs = self.guard(p, with_standing(), apply=False)
            if want is None:
                self.assertUntouched(res, specs)
            else:
                self.assertEqual(I.static_verdict(p, self.root, self.env)["kind"], "dispatch", cmd)
                self.assertEqual((res["decision"], specs[0][3]["target"]), ("deny", want), cmd)

    def test_nesting_deeper_than_the_limit_is_still_a_launch(self):
        for depth in range(1, I.NESTING_MAX + 4):
            cmd = nested(depth, "claude -p x --agent kernel-implement")
            self.assertEqual(I.launch_type(cmd)[0], K, depth)
            self.assertEqual(self.guard(self.payload("Bash", command=cmd), with_standing(), apply=False)[0]["decision"], "deny", depth)

    def test_a_launch_in_a_command_over_the_parse_cap_is_denied(self):
        cmd = "claude -p x --agent kernel-implement" + " " * I.PARSE_MAX
        self.assertGreater(len(cmd), I.PARSE_MAX)
        self.assertEqual(I.launch_type(cmd), (K, []))                               # flat scan: a launch, no tokens, so no header can give standing
        res, specs = self.guard(self.payload("Bash", command=cmd), with_standing(), apply=False)
        self.assertEqual((res["decision"], specs[0][3]["target"]), ("deny", K))

    def test_every_launch_of_a_line_is_judged_not_only_the_first(self):
        cmd = "claude -p 'claim_ids: c1' --agent kernel-design-impl; claude -p y --agent kernel-implement"
        self.assertEqual([t for t, _ in I.launches(cmd)], [D, K])
        res, specs = self.guard(self.payload("Bash", command=cmd), with_standing(D), apply=False)
        self.assertDenied(res, specs, "Bash", "child_launch", K)
        self.assertUntouched(*self.guard(self.payload("Bash", command="claude -p 'claim_ids: c1' --agent kernel-design-impl; echo hi"),
                                         with_standing(D), apply=False))

    def test_a_header_counts_only_in_the_arguments_of_its_own_launch(self):
        led = with_standing(D)
        for cmd in ("FOO='claim_ids: c1' claude -p x --agent kernel-design-impl", "echo 'claim_ids: c1'; claude -p x --agent kernel-design-impl",
                    "claude -p x --agent kernel-design-impl; echo 'claim_ids: c1'"):
            res, specs = self.guard(self.payload("Bash", command=cmd), led, apply=False)
            self.assertDenied(res, specs, "Bash", "child_launch", D)
        self.assertEqual(I.launch_type("FOO='claim_ids: c1' claude -p x --agent kernel-design-impl")[1], ["-p", "x", "--agent", D])

    def test_the_inert_programs_are_exactly_these_and_every_other_program_is_a_wrapper(self):
        inert = ("echo", "printf", "cat", "grep", "egrep", "fgrep", "ls", "head", "tail", "wc", "stat", "which", "type", "diff", "cmp", "test", "true", "false")
        self.assertEqual(sorted(I.INERT), sorted(inert))                       # programs that cannot run their arguments
        for p in inert:
            self.assertIsNone(I.launch_type("%s claude --agent kernel-implement" % p)[0], p)
        for p in ("sed", "awk", "rg", "git", "less", "more", "man", "sudo", "env", "time", "nohup", "timeout", "xargs", "bash", "sh", "zsh", "dash", "nice", "ionice", "stdbuf", "setsid", "command", "exec",
                  "builtin", "busybox", "flock", "strace", "watch", "parallel", "ssh", "docker", "python3", "gh", "doas", "chroot", "unshare", "runuser", "su",
                  "script", "at", "cron", "make", "npx", "tmux", "screen"):
            self.assertEqual(I.launch_type("%s claude --agent kernel-implement" % p)[0], K, p)

    def test_every_shell_keyword_is_skipped_to_the_command_word(self):
        words = ("if", "then", "else", "elif", "fi", "while", "until", "do", "done", "for", "in", "case", "esac", "select", "function", "{", "}", "!", "[[",
                 "coproc")
        self.assertEqual(sorted(I.KEYWORDS), sorted(words))
        for w in words:
            self.assertIsNone(I.launch_type("%s echo claude --agent kernel-implement" % w)[0], w)
            self.assertEqual(I.launch_type("%s claude --agent kernel-implement" % w)[0], K, w)
        self.assertIsNone(I.launch_type("FOO=1 echo claude --agent kernel-implement")[0])
        self.assertEqual(I.launch_type("FOO=1 BAR+=2 claude --agent kernel-implement")[0], K)


class TestMarkerAndPathRows(Base):
    def verdict(self, cmd):
        return I.bash_verdict(cmd, self.root, self.root)

    def test_the_marker_is_searched_in_the_text_the_shell_runs(self):
        for cmd in ("rm -rf .laiath/.claim-\"ledger\"/s1.jsonl", "rm .laiath/.claim-l''edger/s1.jsonl", "rm .laiath/.claim-\\ledger/x",
                    "tee .laiath/.claim-gates-'off'", "rm .laiath/.claim-'audit'/seal.key", "python3 .laiath/scripts/claim_fun\"nel.py\" f\"lag\" S1"):
            v = self.verdict(cmd)
            self.assertIsNotNone(v["marker"], cmd)
            self.assertFalse(v["ro"], cmd)
            self.assertEqual(I.static_verdict(self.payload("Bash", command=cmd), self.root, self.env)["kind"], "marker", cmd)

    def test_the_program_path_never_decides_a_deny_r1_r1_1(self):
        # the old read-only allow-list (bare name or system directory) is gone: a deny needs an explicit write form that names the marker
        for p in ("cat", "/bin/cat", "/usr/bin/cat", "/usr/local/bin/cat", "ls", "/tmp/x/cat", "./cat", "x/cat", "/home/u/bin/cat", "../cat", "~/cat"):
            self.assertEqual(self.verdict("%s .laiath/.claim-ledger" % p), {"marker": None, "ro": True}, p)
        for p in ("python3", "/usr/bin/python3", "python3.12", "./python3", "/tmp/py/python3", "x/python3"):
            self.assertTrue(self.verdict("%s .laiath/scripts/claim_funnel.py report .claim-ledger" % p)["ro"], p)
        self.assertFalse(self.verdict("rm .laiath/.claim-ledger")["ro"])

    def test_the_funnel_flag_form_is_the_only_funnel_deny_r1_r1_1(self):
        ok = "python3 -I .laiath/scripts/claim_funnel.py integrity .claim-ledger"
        self.assertTrue(self.verdict(ok)["ro"])
        for cmd in ("python3 /tmp/x/claim_funnel.py report .claim-ledger", "python3 claim_funnel.py report .claim-ledger",
                    "python3 other/.laiath/scripts/claim_funnel.py report .claim-ledger"):
            self.assertTrue(self.verdict(cmd)["ro"], cmd)
        for cmd in ("python3 .laiath/scripts/claim_funnel.py flag S1 .claim-ledger", "python3 /tmp/x/claim_funnel.py flag S1"):
            v = self.verdict(cmd)
            self.assertEqual((v["marker"], v["ro"]), ("claim_funnel flag", False), cmd)
        self.assertTrue(I.bash_verdict(ok)["ro"])

    def test_a_redirect_is_a_deny_only_when_its_target_names_a_marker_r1_r1_1(self):
        for tail in (">/dev/nullfoo", "> /dev/null.x", "2>&1foo", ">/dev/null/x", ">&1x", "2>/dev/null-", ">/dev/null", "2>&1", "> /dev/null 2>&1",
                     "2>/dev/null", "> out.txt"):
            self.assertTrue(self.verdict("cat .laiath/.claim-ledger/s1.jsonl " + tail)["ro"], tail)
        for tail in ("> .laiath/.claim-ledger/y", ">> .laiath/.claim-ledger/y"):
            self.assertFalse(self.verdict("cat .laiath/.claim-ledger/s1.jsonl " + tail)["ro"], tail)

    def test_a_path_padded_past_path_max_is_cut_lexically_and_still_hits(self):
        for pad in ("/." * I.PATH_MAX, "/x/.." * I.PATH_MAX, "//" * I.PATH_MAX):
            target = self.ledger + pad + "/s1.jsonl"
            self.assertGreater(len(target), I.PATH_MAX)
            for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
                res, specs = self.guard(self.payload(tool, **{I.WRITE_FIELDS[tool]: target}))
                self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "ledger_path"), (tool, pad[:6]))

    def test_a_path_that_stays_too_long_is_a_recorded_gap_not_a_silent_allow(self):
        target = os.path.join(self.root, "a" * (I.PATH_MAX + 1))
        self.assertEqual(I.path_state(target, self.root, self.root, self.env), ("unreadable", None))
        res, specs = self.guard(self.payload("Write", file_path=target))
        self.assertEqual((res["decision"], [(s[0], s[3]["what"]) for s in specs]), ("allow", [("hook_gap", "file_path")]))

    def test_a_tilde_target_is_read_both_ways(self):
        for t in (".laiath/.claim-audit/seal.key", ".laiath/.claim-audit/x/../seal.key", ".laiath/.claim-audit"):
            self.assertEqual(I.path_state(t, self.root, self.root, self.env), ("hit", "seal_key"), t)
            res, specs = self.guard(self.payload("Write", file_path=t))
            self.assertEqual((res["decision"], specs[0][3]["rule"]), ("deny", "seal_key"), t)
        # the key folder sits in the project, not under HOME: a tilde spelling of the old HOME folder names nothing guarded
        for t in ("~/.claude/claim-audit/seal.key", "~/.laiath/.claim-audit/seal.key", "~x/.laiath/.claim-audit/seal.key", ".laiath/other"):
            self.assertEqual(I.path_state(t, self.root, self.root, self.env)[0], "none", t)

    def test_guard_denied_rows_are_deduplicated_and_capped_but_the_deny_stands(self):
        led = Led()
        p = self.payload("Write", file_path=os.path.join(self.ledger, "s1.jsonl"))
        res, specs = self.guard(p, led)
        self.assertEqual((res["decision"], len(specs)), ("deny", 1))
        res, specs = self.guard(p, led)
        self.assertEqual((res["decision"], specs), ("deny", []))                    # the same deny again adds no row
        for i in range(I.GUARD_DENIED_CAP + 5):
            res, _specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, "f%d" % i)), led)
            self.assertEqual(res["decision"], "deny", i)
        self.assertEqual(sum(r["kind"] == "guard_denied" for r in led.rows), I.GUARD_DENIED_CAP)
        res, specs = self.guard(self.payload("Write", file_path=os.path.join(self.ledger, "late")), led)
        self.assertEqual((res["decision"], specs), ("deny", []))

    def test_a_verdict_passed_in_is_used_and_a_forged_one_is_recomputed(self):
        p = self.payload("Write", file_path=self.switch)
        v = I.static_verdict(p, self.root, self.env)
        led = Led()
        res, _s = I.guard_decision(p, led.rows, F.fold(led.rows, NOW), NOW, self.root, None, self.env, None, v)
        self.assertEqual(res["decision"], "deny")
        for bad in ({"kind": "none", "tool": "Bash"}, {"kind": "bogus", "tool": "Write"}, "x", [], None, {"tool": "Write"}):
            res, _s = I.guard_decision(p, led.rows, F.fold(led.rows, NOW), NOW, self.root, None, self.env, None, bad)
            self.assertEqual(res["decision"], "deny", bad)


if __name__ == "__main__":
    unittest.main()
