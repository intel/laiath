#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Issue 33 cause 2 / change 3A: claim-author-register-gate.py registers per stop, not per owner. A subagent's dispatcher call is never
intercepted (`hook_gap combo_unproved subagent:Agent`), so its claims are registered at its stop. An author that already owns a `declared`
row (a second batch) or already took a block of this gate (a `SendMessage` resume keeps its agent id) must still get the new entries of its
dispatcher calls registered; an entry already declared is never registered twice; a refused set blocks at most once and the gate's blocks of
one owner are capped (no endless hold).

Each test of PerStopRegistration and PerStopBound fails on the gate of a017657af (`decide` returned `allow registered` / `already-blocked` for
such an owner). The later classes answer the review of that change (`.laiath/tasks/claim-audit-stall-fix-review/check-per-stop.md`): each
test of PerStopHoldInterplay, PerStopContent and PerStopBatch, and the m11 guard, fails on the reviewed gate (pin 9e07c918956b); each guard
test of PerStopGuards fails when its guard is reverted.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_register_per_stop.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (TESTS_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402
from test_claim_author_register_gate import INLINE, dispatcher_call  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
GATE = load_hook("claim-author-register-gate.py")
OWNER = "s1:a1"
FIRST, SECOND = INLINE
THIRD = {"claim": "The resumed debug pass found the cache eviction runs oldest first under the size cap", "label": "evict-oldest-first",
         "claim_kind": "verification_result", "criticality": "routine", "irreversible_downstream": False, "downstream_agent": "none",
         "evidence": ["src/state.rs:3"]}


def bad_entry(label):
    e = dict(THIRD, label=label, claim=f"An entry with a bogus criticality named {label}")
    e["criticality"] = "bogus-criticality"
    return e


class Base(unittest.TestCase):
    agent = "debug"

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1"))
        open(os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "w", encoding="utf-8").close()  # a real task dir holds task.json
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "state.rs"), "w", encoding="utf-8") as f:
            f.write("// eos\n" * 20)
        with open(os.path.join(self.root, ".laiath", ".current-task"), "w", encoding="utf-8") as f:
            f.write(".laiath/tasks/t1\n")
        L.append(self.root, "s1", "hook_gap", None, None, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"})
        L.append(self.root, "s1", "child_launched", None, OWNER, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def run_hook(self, transcript, **payload):
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(transcript)
        body = {"session_id": "s1", "agent_id": "a1", "agent_type": self.agent, "cwd": self.root, "agent_transcript_path": tpath, **payload}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=30,
                           env={**os.environ, "CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def declared(self):
        return [r for r in self.rows() if r.get("kind") == "declared"]

    def labels(self):
        return [r["data"]["label"] for r in self.declared()]

    def gate_blocks(self):
        return [r for r in self.rows() if r.get("kind") == "hold_block" and r.get("owner") == OWNER
                and (r.get("data") or {}).get("kind") == "register-gate"]

    def declare(self, entry, cid):
        """The `declared` row the first registration wrote for `entry` (the data the entry guard writes)."""
        L.append(self.root, "s1", "declared", cid, OWNER,
                 S.entry_to_data(entry, "declared", S.evidence_hashes(entry["evidence"], self.root)))


def call(*entries):
    return dispatcher_call(json.dumps(list(entries))) + "\n"


class PerStopRegistration(Base):
    def test_stall_resumed_author_not_registered(self):
        """The issue's test: a `debug` owner that already owns a `declared` row, a transcript with a new dispatcher call, a `combo_unproved`
        gap. On a017657af `decide` returned `allow registered` and no `declared` row was written for the new entry."""
        self.declare(FIRST, "c1")
        verdict, _reason = GATE.decide({"session_id": "s1", "agent_id": "a1", "agent_type": "debug"}, self.root, self.rows(),
                                       call(FIRST) + call(THIRD))
        self.assertEqual(verdict, "register")
        out = json.loads(self.run_hook(call(FIRST) + call(THIRD)))
        self.assertEqual(out["decision"], "block")
        self.assertEqual(self.labels(), [S.norm_text(FIRST["label"]), "evict-oldest-first"])
        self.assertEqual([r["claim_id"] for r in self.declared()], ["c1", "c2"])
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertNotIn(" -> c1 (REGISTERED)", out["reason"])

    def test_prior_hold_block_owner_is_registered(self):
        """An owner this gate already blocked once (a `hold_block register-gate` row) and that owns no claim yet, resumed with a dispatcher
        call: on a017657af the stop was allowed `already-blocked` and nothing was registered."""
        L.append(self.root, "s1", "hold_block", None, OWNER, {"n": 1, "kind": "register-gate", "claims": []})
        L.append(self.root, "s1", "handed_to_main", None, OWNER, {"cause": "register-gate", "claims": []})
        out = json.loads(self.run_hook(call(THIRD)))
        self.assertEqual(out["decision"], "block")
        self.assertEqual(self.labels(), ["evict-oldest-first"])

    def test_next_stop_with_the_same_entries_registers_nothing(self):
        """Idempotence: the stop after the registration, with the same transcript (the dispatcher call is still in it), writes nothing."""
        self.declare(FIRST, "c1")
        t = call(FIRST) + call(THIRD)
        self.assertEqual(json.loads(self.run_hook(t))["decision"], "block")
        n = len(self.rows())
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(len(self.rows()), n)
        self.assertEqual(len(self.declared()), 2)
        self.assertEqual(GATE.decide({"session_id": "s1", "agent_id": "a1", "agent_type": "debug"}, self.root, self.rows(), t),
                         ("allow", "registered"))

    def test_second_batch_registers_only_the_new_entries(self):
        """A second batch that repeats two declared entries and adds one new entry: only the new one is declared."""
        self.declare(FIRST, "c1")
        self.declare(SECOND, "c2")
        out = json.loads(self.run_hook(call(FIRST, SECOND) + call(FIRST, SECOND, THIRD)))
        self.assertEqual(out["decision"], "block")
        self.assertEqual([(r["claim_id"], r["data"]["label"]) for r in self.declared()],
                         [("c1", S.norm_text(FIRST["label"])), ("c2", S.norm_text(SECOND["label"])), ("c3", "evict-oldest-first")])
        self.assertIn("evict-oldest-first -> c3 (REGISTERED)", out["reason"])
        self.assertNotIn(" -> c1 (REGISTERED)", out["reason"])
        self.assertNotIn(" -> c2 (REGISTERED)", out["reason"])
        self.assertEqual([f for f in os.listdir(os.path.join(self.root, ".laiath", "tasks", "t1")) if f.endswith(".json") and f != "task.json"], [])

    def test_a_label_reused_with_other_content_is_named_not_registered(self):
        self.declare(FIRST, "c1")
        changed = dict(FIRST, claim="A changed text under the same label as the first claim of this author")
        out = json.loads(self.run_hook(call(changed)))
        self.assertEqual(out["decision"], "block")
        self.assertIn("already names your claim c1", out["reason"])
        self.assertEqual(len(self.declared()), 1)

    def test_author_and_non_author_unchanged(self):
        self.declare(FIRST, "c1")
        self.assertFalse(hasattr(GATE, "NO_AGENT"))
        self.assertEqual(GATE.decide({"session_id": "s1", "agent_id": "a1", "agent_type": "profiling"}, self.root, self.rows(), call(THIRD))[0],
                         "register")
        self.assertEqual(GATE.decide({"session_id": "s1", "agent_id": "a1", "agent_type": "implement"}, self.root, self.rows(), call(THIRD)),
                         ("allow", "not-author-or-repeat"))

    def test_without_the_unproved_combination_a_registered_owner_is_allowed(self):
        """Only the unproved `subagent:Agent` combination routes registration to the stop; without it the gate is unchanged."""
        rows = [r for r in self.rows() if r.get("kind") != "hook_gap"]
        rows.append({"kind": "declared", "claim_id": "c1", "owner": OWNER, "data": {"text": "t", "label": "x"}})
        self.assertEqual(GATE.decide({"session_id": "s1", "agent_id": "a1", "agent_type": "debug"}, self.root, rows, call(THIRD)),
                         ("allow", "registered"))


class PerStopBound(Base):
    def test_stop_hook_active_still_allows(self):
        self.declare(FIRST, "c1")
        self.assertEqual(self.run_hook(call(THIRD), stop_hook_active=True), "")
        self.assertEqual(len(self.declared()), 1)

    def test_the_same_refused_set_blocks_once(self):
        """A resumed owner whose new entry is refused: one block (a keyed `hold_block register-gate` row), then the same stop is allowed."""
        self.declare(FIRST, "c1")
        t = call(bad_entry("bad-one"))
        out = json.loads(self.run_hook(t))
        self.assertEqual(out["decision"], "block")
        self.assertIn("entry 1 (bad-one): criticality", out["reason"])
        self.assertEqual(len(self.gate_blocks()), 1)
        for _ in range(3):
            self.assertEqual(self.run_hook(t), "")
        self.assertEqual(len(self.gate_blocks()), 1)
        self.assertEqual(len(self.declared()), 1)

    def test_the_gate_blocks_of_one_owner_are_capped(self):
        """Each stop with a new refused set may block, but the gate's blocks of one owner end at `C8_author_hold_ceiling`."""
        self.declare(FIRST, "c1")
        cap = S.const("C8_author_hold_ceiling")
        verdicts = []
        t = ""
        for i in range(cap + 3):
            t += call(bad_entry(f"bad-{i}"))
            out = self.run_hook(t)
            verdicts.append(json.loads(out)["decision"] if out else "allow")
        self.assertEqual(verdicts, ["block"] * cap + ["allow"] * 3)
        self.assertEqual(len(self.gate_blocks()), cap)

    def test_a_valid_entry_beside_a_refused_one_is_registered(self):
        """The partial path on a resume: the valid new entry registers, the refused one is named and recorded once."""
        self.declare(FIRST, "c1")
        t = call(THIRD, bad_entry("bad-one"))
        out = json.loads(self.run_hook(t))
        self.assertIn("NOT registered", out["reason"])
        self.assertIn("this hook registers the new entries at your next stop", out["reason"])
        self.assertNotIn("(or name them in the `" + "claims` array of your return block)", out["reason"])
        self.assertEqual(self.labels(), [S.norm_text(FIRST["label"]), "evict-oldest-first"])
        self.assertEqual(self.run_hook(t), "")      # review v3 FINDING 1: the refused entry was reported and recorded: not blocked again
        self.assertEqual(self.gate_blocks(), [])
        self.assertEqual(len(dropped_rows(self.rows())), 1)
        self.assertEqual(len(self.declared()), 2)


MISSING = dict(THIRD, evidence=["src/missing.rs:1"])        # refused by the entry check: the evidence file does not exist
MALFORMED = dispatcher_call("not json at all [") + "\n"      # a dispatcher call whose prompt the parser refuses (a problem of another call)
PAYLOAD = {"session_id": "s1", "agent_id": "a1", "agent_type": "debug"}


def dropped_rows(rows):
    return [r for r in rows if r.get("kind") == "hook_gap" and (r.get("data") or {}).get("what") == "entry_dropped"]


class PerStopHoldInterplay(Base):
    """Review FINDING 1 (check-per-stop.md): a pending set that registers nothing and that this gate does not block again (the same set, or
    the owner at the cap) must not be claimed by the gate (`register`): `claim-author-hold` steps aside on `register`, so neither hook judged
    the stop. Both hooks run on the same stop; at least one of them must block."""

    def hold(self, transcript):
        mod = load_hook("claim-author-hold.py")
        mod.REGISTER_GATE_ROW_MARGIN_S = 0.0        # the rows of the earlier stops are real prior rows (no 5 s wait in the test)
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(transcript)
        payload = dict(PAYLOAD, cwd=self.root, agent_transcript_path=tpath, hook_event_name="SubagentStop", last_assistant_message="done")
        n = len(self.rows())
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": self.root}):
            reason = mod.run(payload)
        # judged: a block text, or the hold's own record of the stop (at C8 it releases the owner, `handed_to_main` cause `ceiling`);
        # stepping aside for the register gate (`register-gate`) writes no hold row
        own = [r for r in self.rows()[n:] if r.get("owner") == OWNER and r.get("kind") in ("hold_block", "author_released_unverified", "handed_to_main")
               and (r.get("data") or {}).get("kind") != "register-gate" and (r.get("data") or {}).get("cause") != "register-gate"]
        return reason or own

    def test_a_refused_set_blocked_once_is_judged_by_the_hold(self):
        self.declare(FIRST, "c1")                                   # c1 registered, never dispatched: the hold has something to judge
        t = call(FIRST) + call(MISSING)
        self.assertEqual(json.loads(self.run_hook(t))["decision"], "block")      # the gate blocks the refused set once
        gate, hold = self.run_hook(t), self.hold(t)
        self.assertTrue(gate or hold, "neither the register gate nor claim-author-hold judged the stop")
        self.assertEqual(gate, "")                                  # the bound: never twice for the same set
        self.assertNotEqual(GATE.decide(PAYLOAD, self.root, self.rows(), t)[0], "register")
        self.assertEqual(len(self.declared()), 1)

    def test_a_refused_set_at_the_cap_is_recorded_and_judged_by_the_hold(self):
        self.declare(FIRST, "c1")
        for i in range(S.const("C8_author_hold_ceiling")):
            L.append(self.root, "s1", "hold_block", None, OWNER, {"n": i + 1, "kind": "register-gate", "claims": [], "key": f"k{i}"})
        t = call(FIRST) + call(MISSING)
        gate, hold = self.run_hook(t), self.hold(t)
        self.assertTrue(gate or hold, "neither the register gate nor claim-author-hold judged the stop")
        self.assertEqual(gate, "")                                  # the bound: no block past the cap
        self.assertEqual(len(dropped_rows(self.rows())), 1)        # a refused entry is never dropped without a ledger row
        self.assertIn("evict-oldest-first", dropped_rows(self.rows())[0]["data"]["problem"])

    def test_research_stop_without_claim_held_once(self):
        """`research` is an author: `author-no-claim` hold applies once, carries the literal step, and names neither CLAUDE.md nor AGENTS.md."""
        self.assertIn("research", S.schema()["author_agents"])
        tpath = os.path.join(self.root, "agent-r1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write("")
        payload = {"session_id": "s1", "agent_id": "r1", "agent_type": "research",
                   "cwd": self.root, "agent_transcript_path": tpath,
                   "hook_event_name": "SubagentStop", "last_assistant_message": "done"}
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(),
                           capture_output=True, timeout=30, env={**os.environ, "CLAUDE_PROJECT_DIR": self.root})
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(p.stdout.decode())["decision"], "block")

        mod = load_hook("claim-author-hold.py")
        mod.REGISTER_GATE_ROW_MARGIN_S = 0.0
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": self.root}):
            reason = mod.run(payload)
        self.assertIsNotNone(reason)
        self.assertIn("author-no-claim", reason)
        self.assertIn("register a claim with claim-audit-dispatcher", reason)
        self.assertNotIn("CLAUDE.md", reason)
        self.assertNotIn("AGENTS.md", reason)
        hold_rows = [r for r in self.rows() if r.get("kind") == "hold_block" and r.get("owner") == "s1:r1"
                     and (r.get("data") or {}).get("kind") == "author-no-claim"]
        self.assertEqual(len(hold_rows), 1)


class PerStopContent(Base):
    def test_an_amended_claim_entry_is_not_a_clash(self):
        """Review FINDING 2 / mutant M5: after an `amended` row, the original entry still in the transcript is the claim, not a clash."""
        self.declare(FIRST, "c1")
        am = dict(FIRST, claim="Amended text of the first claim after a FAIL", amendment={"reason": "fix", "addresses": []})
        L.append(self.root, "s1", "amended", "c1", OWNER, S.entry_to_data(am, "amended", {}))
        self.assertEqual(GATE.decide(PAYLOAD, self.root, self.rows(), call(FIRST)), ("allow", "registered"))
        self.assertEqual(self.run_hook(call(FIRST)), "")
        am_entry = dict(FIRST, claim="Amended text of the first claim after a FAIL")
        self.assertEqual(GATE.decide(PAYLOAD, self.root, self.rows(), call(FIRST) + call(am_entry)), ("allow", "registered"))

    def test_a_fixed_entry_resent_under_its_label_supersedes_the_broken_one(self):
        """Review FINDING 3: the gate's instruction is followed (the refused entry fixed and sent again under its label). The stop that
        registers the fix does not report the old entry again, and the next stop is not blocked as a clash."""
        self.assertEqual(json.loads(self.run_hook(call(FIRST, MISSING)))["decision"], "block")      # FIRST registered, MISSING dropped
        t = call(FIRST, MISSING) + call(THIRD)
        out = json.loads(self.run_hook(t))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertNotIn("NOT registered", out["reason"])
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(self.gate_blocks(), [])

    def test_a_change_of_criticality_only_is_named(self):
        """Review LOW content-key-partial: a resend that changes only the criticality is named, never skipped silently."""
        self.declare(FIRST, "c1")
        out = json.loads(self.run_hook(call(dict(FIRST, criticality="routine"))))
        self.assertIn("another claim_kind, criticality or irreversible flag", out["reason"])
        self.assertEqual(len(self.declared()), 1)


class PerStopBatch(Base):
    """Review item 6: the entries of several calls are one pending set; the dispatch gate's within-batch rules would refuse the whole set."""

    def test_a_label_resent_in_a_later_call_registers_the_later_entry(self):
        self.declare(FIRST, "c1")
        fixed = dict(THIRD, claim="The resumed debug pass found the cache eviction runs oldest first under the byte cap")
        out = json.loads(self.run_hook(call(THIRD) + call(fixed)))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertNotIn("NOT registered", out["reason"])
        self.assertEqual([r["data"]["text"] for r in self.declared()][1], fixed["claim"])

    def test_a_duplicate_under_another_label_is_named_and_the_first_registers(self):
        self.declare(FIRST, "c1")
        out = json.loads(self.run_hook(call(THIRD) + call(dict(THIRD, label="another-label"))))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertIn("(another-label): duplicate", out["reason"])
        self.assertEqual(len(self.declared()), 2)

    def test_a_label_repeated_inside_one_call_is_named(self):
        self.declare(FIRST, "c1")
        out = json.loads(self.run_hook(call(THIRD, dict(THIRD, claim="Another text under the same label inside one call"))))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertIn("repeats the label of entry 1 in the same dispatcher call", out["reason"])
        self.assertEqual(len(self.declared()), 2)


class PerStopGuards(Base):
    """Review FINDING 4: one test per guard that no test caught when reverted (mutants M9, M10, M11, M13, M14)."""

    def test_m9_a_problems_only_resume_blocks_once(self):
        self.declare(FIRST, "c1")
        t = call(FIRST) + MALFORMED
        self.assertEqual(json.loads(self.run_hook(t))["decision"], "block")
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(len(self.gate_blocks()), 1)

    def test_m10_the_ledger_transaction_dedupes_a_concurrent_registration(self):
        self.declare(FIRST, "c1")
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": self.root}):
            first = GATE._register_claims(self.root, "s1", L, OWNER, [THIRD], None, "dispatcher", [])
            again = GATE._register_claims(self.root, "s1", L, OWNER, [THIRD], None, "dispatcher", [])      # the same pending set, seen by a second stop
        self.assertIsNotNone(first[0])
        self.assertEqual(again, (None, []))
        self.assertEqual(self.labels(), [S.norm_text(FIRST["label"]), "evict-oldest-first"])

    def test_m11_a_dropped_entry_is_recorded_once_even_at_another_position(self):
        self.declare(FIRST, "c1")
        t = call(THIRD, bad_entry("bad-one"))
        self.assertIn("NOT registered", json.loads(self.run_hook(t))["reason"])
        self.assertIn("NOT registered", json.loads(self.run_hook(t + call(SECOND)))["reason"])     # bad-one now entry 1, not entry 2
        self.assertEqual(len([r for r in dropped_rows(self.rows()) if "(bad-one)" in r["data"]["problem"]]), 1)
        self.assertEqual(len(self.declared()), 3)

    def test_m13_problems_of_other_calls_and_clashes_go_with_the_dropped_entries(self):
        self.declare(FIRST, "c1")
        changed = dict(FIRST, claim="A changed text under the same label as the first claim of this author")
        out = json.loads(self.run_hook(call(THIRD) + call(changed) + MALFORMED))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertIn("NOT registered", out["reason"])
        self.assertIn("already names your claim c1", out["reason"])
        self.assertIn("dispatcher call:", out["reason"])

    def test_m14_problems_of_other_calls_go_with_a_refused_set(self):
        self.declare(FIRST, "c1")
        out = json.loads(self.run_hook(call(bad_entry("bad-one")) + MALFORMED))
        self.assertIn("(bad-one): criticality", out["reason"])
        self.assertIn("dispatcher call:", out["reason"])
        self.assertEqual(len(self.declared()), 1)


class PerStopReviewV2(Base):
    """The review of pin 84d6069cacfc (`.laiath/tasks/claim-audit-stall-fix-review/check-per-stop-v2.md`): each test fails on that pin."""

    def run_main(self, transcript):
        """The gate's `main` in this process (so a test can patch a helper), stdout returned."""
        import contextlib
        import io
        tpath = os.path.join(self.root, "agent-a1.jsonl")
        with open(tpath, "w", encoding="utf-8") as f:
            f.write(transcript)
        body = dict(PAYLOAD, cwd=self.root, agent_transcript_path=tpath)
        stdin, out = mock.Mock(), io.StringIO()
        stdin.buffer = io.BytesIO(json.dumps(body).encode())
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": self.root}), mock.patch.object(sys, "stdin", stdin), \
                contextlib.redirect_stdout(out):
            GATE.main()
        return out.getvalue().strip()

    def test_f1_a_set_refused_at_the_first_stop_is_not_blocked_again(self):
        """FINDING 1 bound-double-block: the first stop blocks the refused set; the next fresh stop must not block the same set again."""
        t = call(MISSING)
        self.assertEqual(json.loads(self.run_hook(t))["decision"], "block")
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(len(self.gate_blocks()), 1)

    def test_f1_y_a_register_refused_in_the_transaction_is_keyed_by_its_reason(self):
        """FINDING 1 / mutant Y: a `register` refused inside the transaction blocks under the key `_per_stop` checks for that reason."""
        self.declare(FIRST, "c1")
        refused = ["entry 1 (x): refused inside the transaction"]
        with mock.patch.object(GATE, "_register_claims", return_value=(None, refused)):
            self.assertEqual(json.loads(self.run_main(call(FIRST) + call(THIRD)))["decision"], "block")
        key = GATE._block_key([[], GATE._unintercepted_problems(refused)])
        self.assertEqual([b["data"].get("key") for b in self.gate_blocks()], [key])

    def test_d_e_a_register_refused_in_the_transaction_after_its_block_is_recorded_not_blocked(self):
        """FINDING 5 / mutants D and E (the race path): the same refused set already blocked -> silent, one `entry_dropped` row."""
        self.declare(FIRST, "c1")
        refused = ["entry 1 (x): refused inside the transaction"]
        key = GATE._block_key([[], GATE._unintercepted_problems(refused)])
        L.append(self.root, "s1", "hold_block", None, OWNER, {"n": 1, "kind": "register-gate", "claims": [], "key": key})
        with mock.patch.object(GATE, "_register_claims", return_value=(None, refused)):
            self.assertEqual(self.run_main(call(FIRST) + call(THIRD)), "")
        self.assertEqual([r["data"]["problem"] for r in dropped_rows(self.rows())], refused)
        self.assertEqual(len(self.gate_blocks()), 1)

    def test_f2_an_amend_form_entry_is_named_and_the_others_register(self):
        """FINDING 2 claim-id-entry-crash: an entry with a `claim_id` and no label is named, never passed on (KeyError 'label')."""
        self.declare(FIRST, "c1")
        am = {k: v for k, v in FIRST.items() if k != "label"}
        am.update(claim_id="c1", claim="Changed text of the first claim for an amendment of c1")
        t = call(FIRST) + call(am) + call(THIRD)
        verdict, reason = GATE.decide(PAYLOAD, self.root, self.rows(), t)
        self.assertEqual((verdict, reason[0]), ("register", [THIRD]))
        out = self.run_hook(t)
        self.assertNotIn("HOOK-ERROR", out)
        reason = json.loads(out)["reason"]
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", reason)
        self.assertIn("names the claim c1 by claim_id", reason)
        self.assertIn("CLAIMS-YAML:", reason)
        self.assertNotIn("new label", reason)
        self.assertNotIn("or name it in the `" + "claims` array", reason)
        self.assertEqual([r["claim_id"] for r in self.declared()], ["c1", "c2"])

    def test_f2_an_amend_form_entry_alone_at_the_first_stop_blocks(self):
        am = {k: v for k, v in THIRD.items() if k != "label"}
        am["claim_id"] = "c1"
        out = self.run_hook(call(am))
        self.assertNotIn("HOOK-ERROR", out)
        self.assertEqual(json.loads(out)["decision"], "block")
        self.assertEqual(self.declared(), [])

    def test_f3_a_fix_resent_before_the_first_stop_supersedes_the_broken_entry(self):
        """FINDING 3: the first stop applies supersede: the broken entry is neither registered nor reported again."""
        out = json.loads(self.run_hook(call(MISSING) + call(THIRD)))
        self.assertIn("evict-oldest-first -> c1 (REGISTERED)", out["reason"])
        self.assertNotIn("NOT registered", out["reason"])
        self.assertEqual(dropped_rows(self.rows()), [])

    def test_f3_a_label_resent_before_the_first_stop_does_not_refuse_the_set(self):
        fixed = dict(SECOND, claim=SECOND["claim"] + " (fixed)")
        out = json.loads(self.run_hook(call(FIRST, SECOND) + call(fixed)))
        self.assertIn("-> c2 (REGISTERED)", out["reason"])
        self.assertEqual([r["data"]["text"] for r in self.declared()], [FIRST["claim"], fixed["claim"]])

    def test_f4_two_entries_with_one_supersedes_target_name_the_second(self):
        """FINDING 4: the dispatch gate's `supersedes` rule is applied per entry; the other entries register."""
        self.declare(FIRST, "c1")
        s1 = dict(THIRD, claim="Distinct claim one superseding the first claim", label="sup-1", supersedes="c1", reason_pass_wrong="the pass was wrong because x")
        s2 = dict(THIRD, claim="Distinct claim two superseding the first claim", label="sup-2", supersedes="c1", reason_pass_wrong="the pass was wrong because y")
        out = json.loads(self.run_hook(call(FIRST) + call(s1, s2, THIRD)))
        self.assertIn("sup-1 -> c2 (REGISTERED)", out["reason"])
        self.assertIn("evict-oldest-first -> c3 (REGISTERED)", out["reason"])
        self.assertIn("entry 3 (sup-2): supersedes: entry 3 names the same supersedes as entry 2", out["reason"])

    def test_f4_evidence_order_is_kept_like_the_dispatch_gate(self):
        """FINDING 4: a swapped evidence order under another label is no duplicate for `batch_problems`, so both register."""
        self.declare(FIRST, "c1")
        e1 = dict(THIRD, evidence=["src/state.rs:1", "src/state.rs:2"])
        e2 = dict(e1, label="swapped", evidence=["src/state.rs:2", "src/state.rs:1"])
        self.assertEqual(S.batch_problems([e1, e2]), [])
        out = json.loads(self.run_hook(call(e1) + call(e2)))
        self.assertNotIn("duplicate", out["reason"])
        self.assertEqual(len(self.declared()), 3)

    def test_g_an_exact_repeat_inside_one_call_counts_once(self):
        """FINDING 5 / mutant G: an exact repeat is one entry, not a label repeat."""
        self.declare(FIRST, "c1")
        out = json.loads(self.run_hook(call(THIRD, THIRD)))
        self.assertIn("evict-oldest-first -> c2 (REGISTERED)", out["reason"])
        self.assertNotIn("repeats the label", out["reason"])
        self.assertNotIn("NOT registered", out["reason"])


class PerStopReviewV3(Base):
    """The review of pin b95aba7ad6aa (`.laiath/tasks/claim-audit-stall-fix-review/check-per-stop-v3.md`): each test fails on that pin."""

    def write_yaml(self, body):
        claims_dir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
        os.makedirs(claims_dir, exist_ok=True)
        p = os.path.join(claims_dir, "debug-v3.yaml")
        with open(p, "w", encoding="utf-8") as f:
            f.write("claims:\n" + body)
        return json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "name": "Write", "input": {"file_path": p, "content": "x"}}]}}) + "\n"

    def test_v3_1_a_recorded_drop_of_another_call_is_not_blocked_again(self):
        """FINDING 1 dropped-reblock: a problem recorded as `entry_dropped` at the registration is not blocked at the next stop."""
        t = call(THIRD) + MALFORMED
        self.assertIn("evict-oldest-first -> c1 (REGISTERED)", json.loads(self.run_hook(t))["reason"])
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(self.gate_blocks(), [])

    def test_v3_1_a_recorded_dropped_entry_is_not_blocked_again(self):
        t = call(THIRD, bad_entry("bad-one"))
        self.assertIn("NOT registered", json.loads(self.run_hook(t))["reason"])
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(self.gate_blocks(), [])

    def test_v3_1_a_recorded_clash_is_not_blocked_again(self):
        self.declare(FIRST, "c1")
        changed = dict(FIRST, claim="A changed text under the same label as the first claim of this author")
        t = call(THIRD) + call(changed)
        self.assertIn("already names your claim c1", json.loads(self.run_hook(t))["reason"])
        self.assertEqual(self.run_hook(t), "")
        self.assertEqual(self.gate_blocks(), [])

    def test_v3_1_a_new_problem_beside_a_recorded_one_still_blocks_once(self):
        t = call(THIRD) + MALFORMED
        self.run_hook(t)
        t2 = t + call(bad_entry("bad-two"))
        reason = json.loads(self.run_hook(t2))["reason"]
        self.assertIn("(bad-two): criticality", reason)
        self.assertNotIn("dispatcher call:", reason)
        self.assertEqual(len(self.gate_blocks()), 1)

    def test_v3_2_an_invalid_entry_does_not_shadow_a_fix_under_a_new_label(self):
        """FINDING 2 invalid-entry-shadows-fix: an entry that fails the entry check takes no part in the batch rules."""
        bad = bad_entry("x")
        fixed = dict(bad, label="y", criticality="routine")
        reason = json.loads(self.run_hook(call(bad) + call(fixed)))["reason"]
        self.assertIn("y -> c1 (REGISTERED)", reason)
        self.assertIn("(x): criticality", reason)
        self.assertNotIn("duplicate", reason)
        self.assertEqual(self.labels(), ["y"])

    def test_v3_3_a_claims_yaml_of_claim_id_entries_only_blocks_once(self):
        """FINDING 3 yaml-claim-id-silent: the first stop names the entry, blocks once and records it."""
        w = self.write_yaml("  - claim: The resumed pass found eviction runs oldest first under the cap\n    claim_id: c7\n"
                            "    claim_kind: verification_result\n    criticality: routine\n    irreversible_downstream: false\n"
                            "    downstream_agent: none\n    evidence:\n      - src/state.rs:3\n")
        out = json.loads(self.run_hook(w))
        self.assertEqual(out["decision"], "block")
        self.assertIn("by claim_id", out["reason"])
        self.assertIn("CLAIMS-YAML:", out["reason"])
        self.assertNotIn("new label", out["reason"])
        self.assertNotIn("or name it in the `" + "claims` array", out["reason"])
        self.assertEqual(len(self.gate_blocks()), 1)
        self.assertEqual(len(dropped_rows(self.rows())), 1)
        self.assertEqual(self.run_hook(w), "")
        self.assertEqual(len(self.gate_blocks()), 1)
        self.assertEqual(self.declared(), [])

    def test_v3_3_a_claim_id_entry_beside_a_refused_yaml_entry_is_named(self):
        """The same invariant on the refused path: the clash goes with the refusal, never silent."""
        w = self.write_yaml("  - claim: The resumed pass found eviction runs oldest first under the cap\n    claim_id: c7\n"
                            "    claim_kind: verification_result\n    criticality: routine\n    irreversible_downstream: false\n"
                            "    downstream_agent: none\n    evidence:\n      - src/state.rs:3\n"
                            "  - claim: A claim whose evidence file does not exist in the tree\n    label: gone\n"
                            "    claim_kind: verification_result\n    criticality: routine\n    irreversible_downstream: false\n"
                            "    downstream_agent: none\n    evidence:\n      - src/missing.rs:1\n")
        reason = json.loads(self.run_hook(w))["reason"]
        self.assertIn("by claim_id", reason)
        self.assertIn("CLAIMS-YAML:", reason)
        self.assertNotIn("new label", reason)
        self.assertNotIn("or name it in the `" + "claims` array", reason)
        self.assertIn("(gone)", reason)
        self.assertEqual(self.declared(), [])


def long_bad(label):
    """An entry the entry check refuses with several problems: its dropped-entry problem text runs past the 300 stored characters."""
    e = dict(THIRD, label=label, claim=f"An entry whose evidence files are all missing, named {label}")
    e["criticality"] = "bogus-criticality"
    e["evidence"] = [f"src/missing/module_number_{i}/some_longer_file_name_{i}.rs:1" for i in range(5)]
    return e


class PerStopReviewV4(Base):
    """The review of pin ea01bb08ffc6 (`.laiath/tasks/claim-audit-stall-fix-review/check-per-stop-v4.md`): each test fails on that pin."""

    A2 = "s1:a2"

    def blocks_of(self, owner):
        return [r for r in self.rows() if r.get("kind") == "hold_block" and r.get("owner") == owner
                and (r.get("data") or {}).get("kind") == "register-gate"]

    def test_v4_1_a_long_recorded_drop_is_not_blocked_again_and_recorded_once(self):
        """FINDING 1 dropped-reblock-long: a problem longer than the stored 300 characters matches its stored row."""
        t = call(THIRD, long_bad("long-bad"))
        self.assertIn("evict-oldest-first -> c1 (REGISTERED)", json.loads(self.run_hook(t))["reason"])
        self.assertEqual(len(dropped_rows(self.rows())[0]["data"]["problem"]), 300)
        for _ in range(4):
            self.assertEqual(self.run_hook(t), "")
        self.assertEqual(self.gate_blocks(), [])
        self.assertEqual(len(dropped_rows(self.rows())), 1)

    def test_v4_1_the_ident_is_position_free_and_length_symmetric(self):
        x = "(lab): " + "y" * 400
        for live, stored in (("entry 3 " + x, ("entry 3 " + x)[:300]), ("entry 12 " + x, ("entry 3 " + x)[:300]),
                             ("entry 99999 " + x, ("entry 1 " + x)[:300]), (x, x[:300])):
            self.assertEqual(GATE._drop_ident(live), GATE._drop_ident(stored))
        self.assertNotEqual(GATE._drop_ident("entry 1 (a): z"), GATE._drop_ident("entry 1 (b): z"))

    def test_v4_2_one_authors_recorded_drop_does_not_silence_another_author(self):
        """FINDING 2 cross-owner-drop-suppression: the drop rows carry the owner and the filter reads this owner's rows only."""
        self.run_hook(call(THIRD) + MALFORMED)
        self.assertEqual([r.get("owner") for r in dropped_rows(self.rows())], [OWNER])
        self.declare_for(self.A2, FIRST, "c9")
        out = json.loads(self.run_hook(MALFORMED, agent_id="a2"))
        self.assertEqual(out["decision"], "block")
        self.assertIn("dispatcher call:", out["reason"])
        self.assertEqual(len(self.blocks_of(self.A2)), 1)
        self.assertEqual(self.run_hook(MALFORMED, agent_id="a2"), "")      # the same set is not blocked twice for a2 either
        self.assertEqual(len(self.blocks_of(self.A2)), 1)
        self.assertEqual(sorted(r.get("owner") for r in dropped_rows(self.rows())), [OWNER, self.A2])

    def test_v4_2b_another_authors_drop_does_not_change_the_first_stop_message(self):
        """N2b: a2's first stop names its own dispatcher problem, not "no claim entry found"."""
        self.run_hook(call(THIRD) + MALFORMED)
        L.append(self.root, "s1", "child_launched", None, self.A2, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})
        reason = json.loads(self.run_hook(MALFORMED, agent_id="a2"))["reason"]
        self.assertIn("dispatcher call:", reason)
        self.assertNotIn("no claim entry found", reason)

    def test_v4_2b_own_recorded_drop_without_a_block_row_is_named(self):
        """A drop row of this owner whose block row was never written (a failed `_block_rows`, fail-open): the first stop says so."""
        problem = GATE._prompt_claim_calls(MALFORMED, self.root)[1][0]
        L.append(self.root, "s1", "hook_gap", None, OWNER, {"kind": "hold_not_judged", "what": "entry_dropped", "problem": problem})
        v = GATE.decide(PAYLOAD, self.root, self.rows(), MALFORMED)
        self.assertEqual(v[0], "block")
        self.assertIn("dispatcher call:", v[1])
        self.assertNotIn("no claim entry found", v[1])

    def test_v4_2_an_owner_less_legacy_drop_row_matches_no_owner(self):
        """A row written before the owner slot was filled silences nobody: the problem is reported once more, then recorded for the owner."""
        problem = GATE._prompt_claim_calls(MALFORMED, self.root)[1][0]
        L.append(self.root, "s1", "hook_gap", None, None, {"kind": "hold_not_judged", "what": "entry_dropped", "problem": problem})
        self.declare(THIRD, "c1")
        self.assertEqual(json.loads(self.run_hook(MALFORMED))["decision"], "block")
        self.assertEqual(self.run_hook(MALFORMED), "")
        self.assertEqual(len(self.gate_blocks()), 1)

    def declare_for(self, owner, entry, cid):
        L.append(self.root, "s1", "declared", cid, owner, S.entry_to_data(entry, "declared", S.evidence_hashes(entry["evidence"], self.root)))


if __name__ == "__main__":
    unittest.main()
