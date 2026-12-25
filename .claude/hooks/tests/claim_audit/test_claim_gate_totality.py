#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Totality sweep of the S1 gate (R20-A-1, R21-A-1, R21-A-2): every parser and reader the gate reaches takes hostile input
(huge ints, non-UTF-8 bytes, empty, over-long, NUL bytes, wrong types, deep nesting) and either returns a decision or hits
a deliberate fail-open branch, never an uncaught exception. Seeded, so a failure repeats.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_gate_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_gate_totality.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_gate_decision import Led, entry, NOW  # noqa: E402

HUGE = 10 ** 5000
ENV = {"CLAIM_GATE_PROVE": "main:Skill,main:Agent,subagent:Agent,main:Task"}


def dumps(v):
    """JSON text of any junk; a huge int that json refuses to write is spliced in as digits (the reader must refuse it)."""
    try:
        return json.dumps(v, default=str)
    except ValueError:
        return '[{"label": "l1", "claim": ' + "9" * 5000 + "}]"


def junk(rng, depth=0):
    pool = [None, True, False, 0, -1, HUGE, -HUGE, 1e308, float("nan"), "", " ", "x" * 70000, "\x00", "c1", "claim-audit",
            "claim-audit-dispatcher", "claim-reviewer", "\udcff", "9" * 5000, [], {}]
    if depth < 3 and rng.random() < 0.3:
        return [junk(rng, depth + 1) for _ in range(rng.randint(0, 3))] if rng.random() < 0.5 else \
            {rng.choice(["claim_id", "label", "claim", "evidence", "round", "supersedes", "ext_ref"]): junk(rng, depth + 1)}
    return rng.choice(pool)


def payload(rng):
    tool = rng.choice(["Skill", "Agent", "Task", "Bash", junk(rng)])
    ti = {"skill": rng.choice(["claim-audit", "ns:claim-audit", junk(rng)]),
          "args": rng.choice([json.dumps([entry()]), json.dumps([{"claim_id": "c1"}]), junk(rng), "[" * 3000, "{}"]),
          "subagent_type": rng.choice(["claim-audit-dispatcher", "claim-reviewer", junk(rng)]),
          "prompt": rng.choice([dumps([entry(evidence=[junk(rng)])]), dumps([entry(label=junk(rng))]),
                                dumps([entry(supersedes=junk(rng))]), dumps([entry(ext_ref=junk(rng))]),
                                junk(rng), "claim_ids: c1\nround: " + "9" * 5000 + "\n", "[" * 100000])}
    p = {"session_id": rng.choice(["s1", "s1", "s1", junk(rng)]), "tool_name": tool,
         "tool_input": ti if rng.random() < 0.9 else junk(rng), "tool_use_id": rng.choice(["t1", junk(rng)]),
         "agent_id": rng.choice([None, "a1", junk(rng)]), "agent_type": rng.choice([None, "claim-audit-dispatcher", junk(rng)])}
    for k in list(p):
        if rng.random() < 0.08:
            del p[k]
    return p


def ledger(rng):
    led = Led().declare().dispatch()
    for _ in range(rng.randint(0, 4)):
        led.add(rng.choice(["reviewer_launched", "reg_denied", "amended", "verdict", "hook_gap", "dispatched", "bypass",
                            "declared", "rev_exhausted", "lineage_cap"]),
                rng.choice(["c1", "c2", None, junk(rng)]), owner=rng.choice(["s1:main", junk(rng)]),
                **{rng.choice(["round", "revision", "seat", "vote", "call", "kind", "text", "evidence", "label"]): junk(rng)})
    return led


class TestTotality(unittest.TestCase):
    def test_gate_decision_never_raises_on_hostile_payloads_and_ledgers(self):
        rng = random.Random(20261021)
        with tempfile.TemporaryDirectory() as root:
            for i in range(1500):
                led, p = ledger(rng), payload(rng)
                try:
                    fold = led.fold()
                except Exception as e:                                       # the fold is the library's own subject
                    self.fail(f"fold raised {type(e).__name__} on case {i}")
                try:
                    r, specs = G.gate_decision(p, led.rows, fold, NOW, {}, root=rng.choice([None, root]), env=ENV)
                except Exception as e:
                    self.fail(f"gate_decision raised {type(e).__name__}: {e} on case {i}: {str(p)[:300]}")
                self.assertIn(r["decision"], ("allow", "deny"))
                self.assertIsInstance(specs, list)
                for s in specs:
                    self.assertEqual(len(s), 5)
                    json.dumps(s[3])                                         # every row's data is writable
                if r["decision"] == "deny":
                    self.assertRegex(r["text"], r"^claim-dispatch-gate: denied \(")

    def test_every_entry_field_survives_every_wrong_type(self):                     # R1-T1: A-1 class, all fields
        wrong = [None, True, False, 0, 5, 1.5, HUGE, -HUGE, "", " ", "x", "\x00", [], [5], [[1]], [None], {}, {"a": 1}, "9" * 5000]
        fields = ["label", "claim", "claim_kind", "criticality", "irreversible_downstream", "downstream_agent", "evidence",
                  "claim_id", "supersedes", "ext_ref", "reason_pass_wrong", "amendment", "unknown"]
        led = Led().declare().dispatch()
        for tool in ("skill", "agent"):
            for f in fields:
                for v in wrong:
                    e = entry(**{f: v})
                    items = [e, dict(entry(label="l2", claim="other"), **{f: v}), {"claim_id": v}]
                    for batch in ([e], items[1:2], items[2:], [e, items[1]], [items[1], dict(e, claim_id="c1")]):
                        try:
                            text = json.dumps(batch)
                        except ValueError:
                            continue
                        p = ({"session_id": "s1", "tool_use_id": "t", "tool_name": "Skill",
                              "tool_input": {"skill": "claim-audit", "args": text}} if tool == "skill" else
                             {"session_id": "s1", "tool_use_id": "t", "tool_name": "Agent",
                              "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": text}})
                        try:
                            r, specs = G.gate_decision(p, led.rows, led.fold(), NOW, {}, root=None, env=ENV)
                        except Exception as ex:
                            self.fail(f"gate_decision raised {type(ex).__name__}: {ex} for field {f}={str(v)[:40]!r}")
                        self.assertIn(r["decision"], ("allow", "deny"))

    def test_amendment_subfields_survive_every_wrong_type(self):
        led = Led().declare()
        for am in ({"reason": 5}, {"reason": None}, {"reason": "r", "addresses": 5}, {"reason": "r", "addresses": True},
                   {"reason": "r", "addresses": [5]}, {"reason": "r", "addresses": "c1"}, {"reason": "r", "addresses": {"a": 1}},
                   {"reason": HUGE if False else "r", "addresses": [None]}, 5, "x", [], [1]):
            p = {"session_id": "s1", "tool_use_id": "t", "tool_name": "Skill",
                 "tool_input": {"skill": "claim-audit", "args": json.dumps([entry(claim="changed", amendment=am)])}}
            r, _ = G.gate_decision(p, led.rows, led.fold(), NOW, {}, root=None, env=ENV)
            self.assertIn(r["decision"], ("allow", "deny"))

    def test_forged_ledger_row_fields_of_every_type_do_not_raise(self):              # R1-T1: B-2 class
        wrong = [None, True, 5, 1.5, HUGE, "", [1], {"a": 1}, "\x00"]
        for field in ("claim_id", "owner"):
            for v in wrong:
                for kind in ("declared", "dispatched", "verdict", "amended", "reg_denied", "reviewer_launched"):
                    led = Led().declare().dispatch()
                    led.add(kind, "c1", text="t", evidence=["cmd:x"], label="z", claim_kind="other", round=1, seat="s0",
                            verdict="CONFIRM", prompt_ok=True, revision=1)
                    for r_ in led.rows:                                      # every row, the declared one included
                        r_[field] = v if r_["kind"] in ("declared", kind) else r_[field]
                    for payload in ({"session_id": "s1", "tool_use_id": "t", "tool_name": "Skill",
                                     "tool_input": {"skill": "claim-audit", "args": json.dumps(a)}}
                                    for a in ([entry()], [{"claim_id": "c1"}], [entry(label="n", claim="other")])):
                        try:
                            r, _ = G.gate_decision(payload, led.rows, led.fold(), NOW, {}, root=None, env=ENV)
                        except Exception as ex:
                            self.fail(f"raised {type(ex).__name__}: {ex} for forged {kind}.{field}={str(v)[:30]!r}")
                        self.assertIn(r["decision"], ("allow", "deny"))

    def test_classify_and_ext_refs_total_over_any_value(self):
        rng = random.Random(7)
        for _ in range(500):
            p = junk(rng) if rng.random() < 0.3 else payload(rng)
            G.classify(p)
            G.ext_refs(p)

    def test_parsers_total(self):
        rng = random.Random(11)
        for _ in range(300):
            v = junk(rng)
            t = v if isinstance(v, str) else dumps(v)
            S.parse_entries(t)
            R.parse_reviewer_header(t if isinstance(t, str) else "")
        for text in ("", " ", "[" * 100000, "[" + "{" * 100000, '[{"a": ' + "9" * 5000 + "}]", "\x00", "```json\n```",
                     '[{"label": "l1", "claim": ' + "9" * 5000 + "}]", '[{"claim_id": ' + "9" * 5000 + "}]"):
            S.parse_entries(text)
            R.parse_reviewer_header(text)
        self.assertIsNone(R.parse_reviewer_header("claim_ids: c1\nround: " + "9" * 5000 + "\n"))

    def test_hostile_evidence_paths_do_not_raise(self):
        with tempfile.TemporaryDirectory() as root:
            for ev in ("file:" + "a" * 70000, "file:\x00x", "file:../../etc/passwd", "file:/etc/passwd", "file:",
                       "file:" + "\udcff", "cmd:", "cmd:" + "x" * 70000, "ext:" + "9" * 5000):
                led = Led()
                r, specs = G.gate_decision(
                    {"session_id": "s1", "tool_use_id": "t", "tool_name": "Skill",
                     "tool_input": {"skill": "claim-audit", "args": json.dumps([entry(evidence=[ev])])}},
                    led.rows, led.fold(), NOW, {}, root=root, env=ENV)
                self.assertIn(r["decision"], ("allow", "deny"))

    def test_ledger_files_with_hostile_bytes_are_read_without_raising(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(L.ledger_dir(root))
            for i, blob in enumerate((b"", b"\xff\xfe\x00\n", b"{" * 100000, b"\x00" * 5000,
                                      b'{"seq": ' + b"9" * 5000 + b"}\n", b"\n\n\n", b'{"v": 1}\n' * 3)):
                path = L.ledger_path(root, f"h{i}")
                with open(path, "wb") as f:
                    f.write(blob)
                rows, problems = L.read_rows(root, f"h{i}")
                fold = F.fold(rows, NOW)
                r, specs = G.gate_decision(
                    {"session_id": f"h{i}", "tool_use_id": "t", "tool_name": "Skill",
                     "tool_input": {"skill": "claim-audit", "args": json.dumps([entry()])}},
                    rows, fold, NOW, {}, root=root, env=ENV)
                self.assertIn(r["decision"], ("allow", "deny"))

    def test_ext_target_readers_total_over_hostile_refs_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(L.ledger_dir(root))
            with open(L.ledger_path(root, "other"), "wb") as f:
                f.write(b"\xff\xfe\n" + b"9" * 6000)
            for ref in ("other:c1", "", ":", "other:", "x" * 70000 + ":c1", "\x00:c1", "other:" + "9" * 5000, "../x:c1", "a:b:c"):
                d, w = L.ext_target(root, ref)
                i, w2 = L.ext_inherit(root, ref)
                self.assertTrue(d is None or isinstance(d, dict))
                self.assertTrue(w is None or isinstance(w, str))

    def test_kill_switch_eval_total_over_hostile_values(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            for val in ("", "*:" + "9" * 5000, "S1:nan", "S1:inf", "S1:-1", ":", "::", "\x00", "S1:" + "9" * 400,
                        "S1:1e999", "\udcff", "S1:0x10"):
                for env in ({"CLAIM_GATE_BYPASS": val}, {}):
                    with open(os.path.join(root, ".laiath", ".claim-gates-off"), "w", errors="replace") as f:
                        f.write(val + "\n")
                    off, _src, wanted = L.kill_switch_eval(root, "S1", NOW, env)
                    self.assertIsInstance(off, bool)

    def test_hook_process_survives_hostile_stdin(self):
        hook = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            env = {**os.environ, "CLAUDE_PROJECT_DIR": root, "LAIATH_HOOK_ERROR_LOG": os.path.join(root, "e.jsonl")}
            deep = ("[" * 50000).encode()
            for raw in (b"", b"\xff\xfe\xfd", b"\x00" * 10, deep, b'{"session_id": ' + b"9" * 5000 + b"}",
                        json.dumps({"session_id": "s1", "tool_name": "Skill", "tool_input": {"skill": "claim-audit", "args": "[" * 100000}}).encode(),
                        json.dumps({"session_id": "s\x00x/../..", "tool_name": "Skill",
                                    "tool_input": {"skill": "claim-audit", "args": json.dumps([entry()])}}).encode()):
                r = subprocess.run([sys.executable, "-I", "-S", hook], input=raw, capture_output=True, env=env, timeout=30)
                self.assertEqual(r.returncode, 0, (raw[:40], r.stderr.decode()[-400:]))
                self.assertNotIn(b"Traceback", r.stderr)

    def test_hook_process_survives_a_transient_lock_timeout(self):
        """A transient fault (the session lock held past `lock_wait_s`) beside the hostile-stdin row: the hook still exits 0, prints no
        traceback and nothing to the model, and the lock timeout is a deliberate, recorded branch of `transact`: it spools one
        `lock_timeout` line to `.laiath/.claim-ledger/gaps.jsonl` (a deliberate branch, not a hook-error record);
        the same payload without the held lock is the positive control (it denies, so the held lock is what changed the outcome)."""
        hook = os.path.join(HOOKS_DIR, "claim-dispatch-gate.py")
        payload = json.dumps({"session_id": "s1", "tool_use_id": "t1", "tool_name": "Skill",
                              "tool_input": {"skill": "claim-audit", "args": json.dumps([entry()])}}).encode()
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            errlog = os.path.join(root, "e.jsonl")
            env = {**os.environ, "CLAUDE_PROJECT_DIR": root, "LAIATH_HOOK_ERROR_LOG": errlog, "LAIATH_CLAIM_AUDIT": "full"}
            env.pop("CLAIM_GATE_BYPASS", None)
            ctl = subprocess.run([sys.executable, "-I", "-S", hook], input=payload, capture_output=True, env=env, timeout=30)
            self.assertEqual(ctl.returncode, 0, ctl.stderr.decode()[-400:])
            self.assertEqual(json.loads(ctl.stdout)["hookSpecificOutput"]["permissionDecision"], "deny")     # positive control: the registration alone is denied
            os.makedirs(L.ledger_dir(root), exist_ok=True)
            with L._Lock(os.path.join(L.ledger_dir(root), "s1.lock"), 1):                   # held for the whole hook run (its wait is lock_wait_s, 3 s)
                r = subprocess.run([sys.executable, "-I", "-S", hook], input=payload, capture_output=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr.decode()[-400:])
            self.assertNotIn(b"Traceback", r.stderr)
            self.assertEqual(r.stdout, b"")
            # HOOK-CHANGE-TRIAGE lock-timeout-record: a lock timeout writes a gaps.jsonl spool line, not a hook-error record; failure was "FileNotFoundError: .../e.jsonl"; verdict: TEST-WRONG; evidence: _claim_ledger.py:906-908 (`except TimeoutError: _gap(... "lock_timeout")`, no errors.append) and _claim_ledger.py:438 (gaps.jsonl path).
            with open(os.path.join(L.ledger_dir(root), "gaps.jsonl"), encoding="utf-8") as f:
                gaps = [json.loads(x) for x in f if x.strip()]
            self.assertIn(("s1", "lock_timeout"), [(g.get("session"), g.get("kind")) for g in gaps])


if __name__ == "__main__":
    unittest.main()
