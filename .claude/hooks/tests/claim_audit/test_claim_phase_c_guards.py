#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Phase C: the claim guard reads `sleep`, `cut`, `sort`, `uniq` and plain assignments as read-only (CAND-10) without opening a write path, its deny text names
the part that made a command not read-only, the protected-path gate's deny text names its cause (CAND-OPT-01), and the write observer tags a row `read` or `write` (CAND-08).
Run with: python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_phase_c_guards.py"""
import importlib.util
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _hookharness import HOOKS_DIR  # noqa: E402

sys.path.insert(0, HOOKS_DIR)
import _claim_integrity as I  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS_DIR, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = ".laiath/.claim-ledger"


class ReadOnlyExtras(unittest.TestCase):
    def test_run2_denied_compound_commands_are_read_only_now(self):
        for c in ("sleep 240; ls %s" % L, "ls %s | sort | uniq -c | cut -d: -f1" % L, "x=1; ls %s" % L, "sleep 5 && wc -l %s/s1.jsonl" % L,
                  "sort -u %s/s1.jsonl" % L, "uniq -c %s/s1.jsonl" % L, "cut -d: -f2 %s/s1.jsonl" % L):
            v = I.bash_verdict(c)
            self.assertEqual(v, {"marker": None, "ro": True}, c)           # R1-R1-1: naming the ledger in a read is no deny reason

    def test_no_write_path_is_opened(self):
        for c in ("sleep 1; echo x > %s/a" % L,                       # a redirection still denies
                  "x=1; tee %s/f" % L, "sleep 3 & rm %s/a" % L, "x=$(rm %s/a)" % L, "x=`rm %s/a`" % L, "x=1 rm %s/a" % L):
            self.assertFalse(I.bash_verdict(c)["ro"], c)

    def test_r1_r1_1_a_program_outside_the_closed_write_list_is_no_deny(self):
        # `sort -o`, `uniq in out`, an environment prefix, a program path and an interpreter are not in the closed list of explicit write forms: allowed and recorded
        for c in ("sort -o %s/a f" % L, "sort -uo %s/a f" % L, "sort --output=%s/a f" % L, "sort --out=%s/a f" % L, "sort --compress-program=sh %s/f" % L,
                  "uniq %s/a %s/b" % (L, L), "PATH=/tmp/x; ls %s" % L, "IFS=x; ls %s" % L, "LD_PRELOAD=/tmp/x.so; ls %s" % L, "BASH_ENV=/tmp/x; ls %s" % L,
                  "CLAIM_GATE_BYPASS=1; ls", "/tmp/sleep 1; ls %s" % L, "./sort %s/a" % L, "sleep 1; python3 -c 'x' %s" % L):
            self.assertEqual(I.bash_verdict(c), {"marker": None, "ro": True}, c)

    def test_a_command_that_names_no_protected_string_is_untouched(self):
        self.assertEqual(I.bash_verdict("sleep 3; ls src"), {"marker": None, "ro": True})


class DenyText(unittest.TestCase):
    def _text(self, command):
        payload = {"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": command}, "cwd": "/x"}
        v = {"tool": "Bash", "kind": "marker", "rule": "bash_marker", "target": ".claim-ledger"}
        return I.static_deny(payload, v, {"CLAIM_GATE_PROVE": ""}) or {"text": I._marker_detail(payload, v)}

    def test_the_detail_names_the_part_that_is_not_read_only(self):
        d = I._marker_detail({"tool_input": {"command": "sleep 1; rm %s/a" % L}}, {"rule": "bash_marker", "target": ".claim-ledger"})
        self.assertIn("not read-only: `rm ", d)
        d = I._marker_detail({"tool_input": {"command": "echo x > %s/a" % L}}, {"rule": "bash_marker", "target": ".claim-ledger"})
        self.assertIn("redirection", d)
        self.assertEqual(len(d.splitlines()), 1)

    def test_a_path_rule_detail_is_unchanged(self):
        self.assertEqual(I._marker_detail({}, {"rule": "ledger_path", "target": "x"}), "rule ledger_path: x")


class Observer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = _load("claim_write_observer", "claim-write-observer.py")

    def test_read_commands_are_tagged_read(self):
        for c in ("sleep 240; ls %s" % L, "cat %s/s1.jsonl" % L, "ls %s | sort | uniq -c" % L, "wc -l %s/s1.jsonl" % L):
            kind, data = self.obs.classify({"tool_name": "Bash", "tool_input": {"command": c}})
            self.assertEqual((kind, data["mode"]), ("agent_write_attempt", "read"), c)

    def test_everything_else_is_tagged_write(self):
        for c in ("echo x > %s/a" % L, "sort -o %s/a b" % L, "x=1; tee %s/f" % L, "rm %s/a" % L, "CLAIM_GATE_BYPASS=*:9 python x.py", "touch .laiath/.claim-gates-off",
                  "ls %s | sort -o x" % L, "uniq %s/a %s/b" % (L, L), "cat $(rm %s/a)" % L):
            kind, data = self.obs.classify({"tool_name": "Bash", "tool_input": {"command": c}})
            self.assertEqual((kind, data["mode"]), ("agent_write_attempt", "write"), c)
        kind, data = self.obs.classify({"tool_name": "Write", "tool_input": {"file_path": ".laiath/.claim-gates-off"}})
        self.assertEqual(data["mode"], "write")


class ProtectedPathGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = _load("protected_path_gate_c", "protected-path-gate.py")

    def test_the_deny_text_names_its_cause(self):
        o = ".laiath/.option-pipeline/"
        cases = (("echo x > " + o + "ledger.jsonl", "an output redirect writes it"), ("tee " + o + "events.jsonl", "`tee` writes it"),
                 ("rm -rf " + o + "gate", "`rm` removes or moves it"), ("sed -i s/a/b/ " + o + "ledger.jsonl", "`sed` writes it"))
        for cmd, word in cases:
            why = self.g._opt_bash_analyse(cmd)[0]
            self.assertIn(word, why, cmd)

    def test_reads_that_the_gate_allowed_stay_allowed(self):
        for cmd in ("ls .option-pipeline | sort | uniq", "x=1; ls src", "cut -d: -f1 .option-pipeline/events.jsonl"):
            self.assertIsNone(self.g._opt_bash_analyse(cmd)[0], cmd)

    def test_writes_stay_denied(self):
        o = ".laiath/.option-pipeline/"
        for cmd in ("tee " + o + "events.jsonl", "echo x > " + o + "ledger.jsonl", "cp a " + o + "ledger.jsonl", "mv " + o + "ledger.jsonl y"):
            self.assertIsNotNone(self.g._opt_bash_analyse(cmd)[0], cmd)

    def test_a_reader_output_flag_and_an_interpreter_are_not_judged(self):
        # narrowed: allow by default; the reader flags that write (`sort -o`, `uniq` output operand) are residuals the spec leaves allowed
        o = ".laiath/.option-pipeline/"
        for cmd in ("sort -o " + o + "a b", "uniq a " + o + "b", "python3 .laiath/scripts/option_pipeline_audit.py --json " + o + "ledger.jsonl"):
            self.assertIsNone(self.g._opt_bash_analyse(cmd)[0], cmd)


if __name__ == "__main__":
    unittest.main()
