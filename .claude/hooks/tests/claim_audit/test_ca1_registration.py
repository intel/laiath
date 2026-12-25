#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
CA-1 tests (rows G1, G2, G10, G12, G15, G16, G22, G40 of the claim-audit fix task): claim schema, registration and the author register gate.

    G1   `main:Agent` and `main:Bash` are in `deny_delivery_proved`, so a registration denial reaches the author
    G2   an empty `claims` array fails registration; a "no claim" claim is validated like any claim (UD-1)
    G10  forward-looking evidence (a path that does not exist yet) supports no claim
    G12  the author list has one owner (`author_agents`); the register gate derives `AUTHORS` from it
    G15  the register gate blocks every author type, and a Bash write or "no claims written" is no way past it
    G16  a block writes a ledger row and a `handed_to_main` row; every fail-open path leaves a gap record: a `hook_gap` row (kill switch,
         missing or unreadable transcript, exception) or a `gaps.jsonl` spool line (no usable session id, the two import-failure exits)
    UD-1 a bare no-claim text is refused: closed negation and filler lists, any run of them written together, blank letters deleted, and a
         content floor (`_CONTENT_FLOOR` distinct content words) on a text with a negation; the length cap runs first
    G22  no registration text lets an author skip the audit
    G40  every step a registration text names exists in the code

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ca1_registration.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_gate as G  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-author-register-gate.py")
NOW = 1100.0
OWNER = "s1:a1"


def _load_gate():
    spec = importlib.util.spec_from_file_location("claim_author_register_gate_under_test", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RG = _load_gate()


def entry(**kw):
    e = {"label": "l1", "claim": "the cache is bounded", "claim_kind": "other", "criticality": "routine",
         "irreversible_downstream": False, "downstream_agent": "none", "evidence": ["cmd:pytest -q"]}
    e.update(kw)
    return e


def agent_call(prompt, **kw):
    p = {"session_id": "s1", "tool_use_id": "t1", "tool_name": "Agent",
         "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": prompt if isinstance(prompt, str) else json.dumps(prompt)}}
    p.update(kw)
    return p


def gate(payload, rows=None, env=None):
    rows = rows or []
    return G.gate_decision(payload, rows, F.fold(rows, NOW), NOW, {}, root=None, ks=None, env={} if env is None else env)


def transcript_line(name, **inp):
    return json.dumps({"message": {"content": [{"type": "tool_use", "name": name, "input": inp}]}})


def feedback_line(reason, head="SubagentStop hook feedback:"):
    """The entry the harness writes for a hook's block feedback (observed shape: a user entry, `isMeta` true, text `<hook> feedback:` + the reason)."""
    return json.dumps({"type": "user", "isMeta": True, "message": {"role": "user", "content": head + "\n" + reason}})


# the bare no-claim spellings of UD-1: none of them states what was checked
BARE_SPELLINGS = (
    "nothing", "not applicable", "No claim declared: none", "no claim at all", "no claim here", "n.a.", "No claim declared: <reason>",
    "No claim: nothing", "no claims necessary", "no claim - n/a", "no\u200bclaim", "no claim", "No claim.", "none", "N/A", "no claims declared",
    "no-claim", "NO CLAIM NEEDED", "Zero claims", "nil", "no claim required", "No claims to make.", "not needed", "n / a", "no_claim",
    "No Claim Declared: N/A", "none at all", "nothing to declare here", "no claim is needed", "\uff4e\uff4f claim", "n\u200b/\u200ba", "no\u00adclaim",
)
# a genuine claim that holds a negation: it says what was checked, so it is registered like any claim
GENUINE_NEGATIONS = (
    "No claim: the change is documentation only and no code path is touched",
    "Checked the three call sites of the cache and the config loader; no other design claim is needed because nothing else changes.",
    "There is no new public API in this plan: the two functions stay private and the tests import neither.",
    "not applicable to the GPU path: the change edits a host-side parser that never reaches a kernel",
)
# probes of the reviewer (all nine were registered as claims) plus the relatives names: each is bare
R2_BARE_PROBES = (
    "no claim whatsoever", "no claim at this time", "no claim has been made", "nope", "nada", "keine", "\u043d\u0435\u0442", "n a", "n\u2215a",
    "nay", "nein", "nichts", "\u043d\u0438\u0447\u0435\u0433\u043e", "ne", "aucun", "rien", "n. a", "n\u2044a", "no claim so far",
    "no claims currently", "nothing yet", "no claim is really needed, just none", "also nothing to declare at this time",
    "no claim: fine", "keine Angabe", "nope, all good", "no claim - see above",
)
# genuine short claims that hold a negation: at least `_CONTENT_FLOOR` content words, so they are registered (round 1's three plus three new)
R2_GENUINE_SHORT = (
    "No claim: the change is documentation only and no code path is touched",
    "none of the three callers reads the field, checked by grep",
    "There is no new public API in this plan: the two functions stay private and the tests import neither.",
    "No caller passes a null handle to the free function",
    "Nothing in the scheduler reads the retired flag",
    "No lock file is created by the parser at startup",
)


class TestDeliveryAndEmptyBatch(unittest.TestCase):
    def test_deny_proved_covers_agent_bash(self):
        """G1 + [T4]: `main:Agent`, `subagent:Agent`, and `main:Bash` are proved without CLAIM_GATE_PROVE; `Agent` registrations rewrite
        via `registration_update_proved` (`allow`), while unproved-update fallback returns `deny` (`registered`)."""
        proved = S.schema()["deny_delivery_proved"]
        self.assertIn("main:Agent", proved)
        self.assertIn("subagent:Agent", proved)
        self.assertIn("main:Bash", proved)
        self.assertTrue(S.combo_proved("main", "Agent", env={}))
        self.assertTrue(S.combo_proved("subagent", "Agent", env={}))
        self.assertTrue(S.combo_proved("main", "Bash", env={}))
        # [T4]: a registration through Agent rewrites in-flight (`allow` + `updated_input`), with zero `combo_unproved` gap;
        # fallback without `registration_update_proved` denies (`registered`).
        r, specs = gate(agent_call([entry()]))
        self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"))
        self.assertIn("updated_input", r)
        self.assertNotIn("combo_unproved", [s[3].get("kind") for s in specs if s[0] == "hook_gap"])
        r_fb, _ = gate(agent_call([entry()]), env={"_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"})
        self.assertEqual((r_fb["decision"], r_fb["kind"]), ("deny", "registered"))

    def test_registration_empty_array_denied(self):
        """G2: `[]` is denied `batch` and the text says to register a claim or a no-claim claim; an author that wrote `claims: []`
        or no claims file at all is blocked by the register gate."""
        r, specs = gate(agent_call([]))
        self.assertEqual((r["decision"], r["kind"]), ("deny", "batch"))
        self.assertIn("register at least one claim, or a no-claim claim", r["text"])
        self.assertTrue(any(s[0] == "reg_denied" for s in specs))          # a counted refusal row, not an allow
        # the register gate: variant `claims: []` and variant "no file written"
        with tempfile.TemporaryDirectory() as td:
            claims_dir = os.path.join(td, ".laiath", "tasks", "t1", "claims")
            os.makedirs(claims_dir, exist_ok=True)
            rel = ".laiath/tasks/t1/claims/plan-batch.yaml"
            with open(os.path.join(td, rel), "w", encoding="utf-8") as f:
                f.write("claims: []\n")
            tr = transcript_line("Write", file_path=rel)
            v, reason = RG.decide({"agent_type": "plan", "session_id": "s1", "agent_id": "a1"}, td, [], tr)
            self.assertEqual((v, reason), ("block", RG.REASON_EMPTY))
            v, reason = RG.decide({"agent_type": "plan", "session_id": "s1", "agent_id": "a1"}, td, [], "")
            self.assertEqual((v, reason), ("block", RG.REASON_NONE))

    def test_no_claim_registered_as_claim(self):
        """UD-1: a no-claim text that states what was checked and why no more is needed is an ordinary claim; the bare string is denied."""
        good = entry(claim="Checked the three call sites of the cache and the config loader; no other design claim is needed because nothing else changes.")
        self.assertEqual(S.validate_claim(good), [])
        r, specs = gate(agent_call([good]))
        self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"))
        self.assertEqual([s[0] for s in specs if s[0] == "declared"], ["declared"])        # registered like any claim
        for bare in ("no claim", "No claim.", "none", "N/A", "no claims declared", "no-claim"):
            self.assertNotEqual(S.validate_claim(entry(claim=bare)), [], bare)
            r, specs = gate(agent_call([entry(claim=bare)]))
            self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"), bare)
            self.assertFalse(any(s[0] == "declared" for s in specs), bare)

    def test_r1_ca1_6_bare_negation_not_registered(self):
        """the check is structural, not a list of spellings. Every bare spelling of the reviewer's probes (and more) is refused at
        the entry guard and registers nothing; a claim that holds a negation but states what was checked is accepted and registered."""
        for bare in BARE_SPELLINGS:
            self.assertTrue(S.is_bare_no_claim(bare), repr(bare))
            self.assertNotEqual(S.validate_claim(entry(claim=bare)), [], repr(bare))
            r, specs = gate(agent_call([entry(claim=bare)]))
            self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"), repr(bare))
            self.assertFalse(any(s[0] == "declared" for s in specs), repr(bare))
        for good in GENUINE_NEGATIONS:
            self.assertFalse(S.is_bare_no_claim(good), good)
            self.assertEqual(S.validate_claim(entry(claim=good)), [], good)
            r, specs = gate(agent_call([entry(claim=good)]))
            self.assertEqual((r["decision"], r["kind"]), ("allow", "registered"), good)
            self.assertEqual([s[0] for s in specs if s[0] == "declared"], ["declared"], good)
        with open(os.path.join(HOOKS_DIR, "_claim_schema.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("_BARE_NO_CLAIM", src)                                  # no spelling denylist is left
        self.assertIn("substantive", src)

    def test_r1_ca1_4_many_bare_negation_spellings(self):
        """the bare-negation test covers a generated matrix, not six fixed strings: every negation word with every filler phrase, in
        three cases and with a zero-width space, a hyphen, an underscore or a trailing punctuation mark, is bare; adding one content word
        to any of them makes it a claim, so the matrix discriminates a denylist from the structural rule."""
        negations = ("no", "not", "none", "nothing", "nil", "zero", "n/a", "n.a.", "na", "null")
        fillers = ("", "claim", "claims", "claim declared", "claims needed", "claim required", "claim necessary", "claim at all", "claim here",
                   "claims to make", "applicable", "declared: none", "declared: <reason>", "at all", "needed", "here")
        seen = 0
        for neg in negations:
            for fill in fillers:
                base = (neg + " " + fill).strip()
                spellings = {base, base.upper(), base.title(), base + ".", base + "!", "- " + base, "(" + base + ")", base.replace(" ", "  "),
                             base.replace(" ", "\u200b"), base.replace(" ", "-"), base.replace(" ", "_"), base.replace("c", "c\u200b")}
                for sp in spellings:
                    seen += 1
                    self.assertTrue(S.is_bare_no_claim(sp), repr(sp))
                    self.assertNotEqual(S.validate_claim(entry(claim=sp)), [], repr(sp))
                self.assertFalse(S.is_bare_no_claim(base + " because the parser is untouched"), base)
        self.assertGreater(seen, 1000)
        for bare in BARE_SPELLINGS:
            self.assertTrue(S.is_bare_no_claim(bare), repr(bare))

    def test_r2_ca1r2_3_filler_and_foreign_negations_are_bare(self):
        """ and the reviewer's nine probes (filler phrases, other-language negations, `n a`, the division
        slash) and their relatives are bare, refused at the entry guard and registered nowhere; a negation text below the content floor
        (`no claim: fine`) is bare by shape; the refusal text states the floor; six genuine short negation claims are registered."""
        self.assertEqual(S._CONTENT_FLOOR, 3)
        for bare in R2_BARE_PROBES:
            self.assertTrue(S.is_bare_no_claim(bare), repr(bare))
            probs = S.validate_claim(entry(claim=bare))
            self.assertTrue(any(p.startswith("claim empty or placeholder: a no-claim claim") for p in probs), (bare, probs))
            self.assertTrue(any("at least %d distinct words" % S._CONTENT_FLOOR in p for p in probs), (bare, probs))
            r, specs = gate(agent_call([entry(claim=bare)]))
            self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"), repr(bare))
            self.assertFalse(any(s[0] == "declared" for s in specs), repr(bare))
        for good in R2_GENUINE_SHORT:
            self.assertFalse(S.is_bare_no_claim(good), good)
            self.assertEqual(S.validate_claim(entry(claim=good)), [], good)
            r, specs = gate(agent_call([entry(claim=good)]))
            self.assertEqual([s[0] for s in specs if s[0] == "declared"], ["declared"], good)
        # a text with no negation is not floored: an ordinary short claim stays a claim
        for plain in ("the cache is bounded", "the parser rejects NaN"):
            self.assertFalse(S.is_bare_no_claim(plain), plain)
        # one more content word lifts a floored text over the floor
        self.assertTrue(S.is_bare_no_claim("no claim: parser cache"))
        self.assertFalse(S.is_bare_no_claim("no claim: parser cache untouched"))

    def test_r2_ca1r2_4_token_cap_and_hangul_fillers_are_bare(self):
        """no token length exempts a run of no-claim words (`no` x40, `noclaim` x10, `no` x500), and the blank letters that a
        `Cf` strip keeps (Hangul fillers U+3164, U+FFA0, U+115F, U+1160, braille blank U+2800) are deleted, so `no<blank>claim` is bare; a
        line or paragraph separator splits words; a long token that is no run stays a content word."""
        for run in ("no" * 40, "noclaim" * 10, "no" * 500, "nothingwhatsoever" * 8):
            self.assertTrue(S.is_bare_no_claim(run), run[:30])
            self.assertNotEqual(S.validate_claim(entry(claim=run)), [], run[:30])
        for blank in ("\u3164", "\uffa0", "\u115f", "\u1160", "\u2800"):
            for text in ("no" + blank + "claim", blank + "none" + blank, "n" + blank + "/a"):
                self.assertTrue(S.is_bare_no_claim(text), repr(text))
                r, specs = gate(agent_call([entry(claim=text)]))
                self.assertEqual((r["decision"], r["kind"]), ("deny", "entry"), repr(text))
        for sep in ("\u2028", "\u2029", "\u2003"):
            self.assertTrue(S.is_bare_no_claim("no" + sep + "claim"), repr(sep))
        self.assertFalse(S.is_bare_no_claim("no claim: the " + "x" * 70 + " parser and cache stay untouched"))
        with open(os.path.join(HOOKS_DIR, "_claim_schema.py"), encoding="utf-8") as f:
            self.assertNotIn("_TOKEN_MAX", f.read())                         # no length cap is left on the run check

    def test_r2_ca1r2_7_oversize_claim_is_refused_for_length_in_bounded_time(self):
        """`validate_claim` runs the length check before the UD-1 check (call-order probe), never calls the UD-1
        check on a claim over the claim cap (refused for length instead), and `is_bare_no_claim` itself never tokenises a text over the cap."""
        cap = S.const("supplement_text_max_chars")
        order = []
        real_len, real_bare = S._length_problems, S.is_bare_no_claim
        with mock.patch.object(S, "_length_problems", side_effect=lambda c: order.append("length") or real_len(c)), \
                mock.patch.object(S, "is_bare_no_claim", side_effect=lambda t: order.append("bare") or real_bare(t)):
            self.assertNotEqual(S.validate_claim(entry(claim="no claim")), [])
            self.assertEqual(order, ["length", "bare"])
            del order[:]
            big = ("no" * 32 + " ") * 40000                                   # about 2.6 MB of filler runs
            probs = S.validate_claim(entry(claim=big))
            self.assertEqual(order, ["length"])                                # the UD-1 check never ran on it
            self.assertIn("entry: claim longer than %d characters" % cap, probs)
        with mock.patch.object(S, "_no_claim_tokens", side_effect=AssertionError("tokenised an over-cap text")):
            self.assertFalse(S.is_bare_no_claim("no " * (cap // 2)))        # over the cap: not judged here, the length check refuses it
        self.assertTrue(S.is_bare_no_claim("no " * (cap // 4)))              # within the cap: judged

    def test_forward_path_not_evidence_for_pass(self):
        """G10: a path that does not exist yet supports no claim, with or without a forward-looking prefix; an existing one does."""
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "src"))
            with open(os.path.join(td, "src", "now.py"), "w", encoding="utf-8") as f:
                f.write("x = 1\n")
            for ev in ("src/later.py:3", "target:src/later.py:3", "future:src/later.py", "planned:docs/new.md"):
                probs = S.validate_claim(entry(evidence=[ev]), root=td)
                self.assertTrue(probs and "evidence path missing" in probs[0], (ev, probs))
            self.assertEqual(S.validate_claim(entry(evidence=["src/now.py:1"]), root=td), [])
            self.assertEqual(S.validate_claim(entry(evidence=["target:src/now.py:1"]), root=td), [])
            self.assertEqual(S.validate_claim(entry(evidence=["cmd:true"]), root=td), [])


class TestRegisterGate(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def run_hook(self, agent="plan", lines=(), claims=None, with_tpath=True, env=None, pad_bytes=0, tpath=None, **payload):
        if claims is not None:
            claims_dir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
            os.makedirs(claims_dir, exist_ok=True)
            with open(os.path.join(claims_dir, f"{agent}-batch.yaml"), "w", encoding="utf-8") as f:
                f.write(claims)
        own = os.path.join(self.root, "agent-a1.jsonl")
        with open(own, "w", encoding="utf-8") as f:
            if pad_bytes:                                           # earlier records the tail read leaves out: valid JSON lines of no meaning
                pad = json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 1000}]}}) + "\n"
                for _ in range(pad_bytes // len(pad) + 1):
                    f.write(pad)
            f.write("\n".join(lines) + "\n")
        body = {"session_id": "s1", "agent_id": "a1", "agent_type": agent, "cwd": self.root, **payload}
        if with_tpath:
            body["agent_transcript_path"] = tpath or own
        e = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_HOOK_ERROR_LOG")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(env or {})
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(body).encode(), capture_output=True, timeout=60, env=e)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def spool(self):
        """The lines of the ledger spool `gaps.jsonl` (the record of a gap that has no ledger to hold a row)."""
        path = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(ln) for ln in f.read().splitlines() if ln.strip()]

    def clear_spool(self):
        path = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        if os.path.exists(path):
            os.remove(path)

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def run_import_broken(self, module, body, env_root=True):
        """Run a copy of the hook in a fresh directory where `module` raises at import (the helper or the schema module), so the hook
        takes that import-failure exit; returns its stdout."""
        hd = tempfile.mkdtemp(dir=self.root)
        hook = os.path.join(hd, os.path.basename(HOOK))
        shutil.copy(HOOK, hook)
        if module == "_claim_schema":
            shutil.copy(os.path.join(HOOKS_DIR, "_hook_errors.py"), hd)
        with open(os.path.join(hd, module + ".py"), "w", encoding="utf-8") as f:
            f.write("raise ImportError('forced import failure')\n")
        e = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HOOK_ERROR_LOG")}
        if env_root:
            e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        p = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(body).encode(), capture_output=True, timeout=60, env=e, cwd=hd)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout.decode().strip()

    def test_r2_ca1r2_1_import_failure_exits_leave_a_gap_record(self):
        """the helper-import and the schema-import exits print the HOOK-ERROR systemMessage, exit 0 (fail open, no block) and
        append exactly one `hold_not_judged` line to the ledger spool `gaps.jsonl` (session id of the payload, `session: null` without one),
        found by the ledger's own path rule (CLAUDE_PROJECT_DIR, else the `.laiath/` ancestor of the payload cwd); the next ledger write
        mirrors the line as a `hook_gap` row."""
        for module, what in (("_hook_errors", "helper-import"), ("_claim_schema", "schema-import")):
            tag = "register_" + what.replace("-", "_")
            self.clear_spool()
            out = self.run_import_broken(module, {"session_id": "s1", "agent_id": "a1", "agent_type": "plan", "cwd": self.root})
            self.assertIn("HOOK-ERROR claim-author-register-gate " + what, json.loads(out)["systemMessage"])
            self.assertNotIn('"decision"', out)
            got = self.spool()
            self.assertEqual(len(got), 1, (what, got))
            self.assertEqual((got[0]["kind"], got[0]["what"], got[0]["session"], got[0]["hook"]),
                             ("hold_not_judged", tag, "s1", "claim-author-register-gate"), what)
            self.assertIn("forced import failure", got[0]["reason"])
            # no usable session id: the `session: null` line; no CLAUDE_PROJECT_DIR: the `.laiath/` ancestor of the payload cwd
            self.clear_spool()
            sub = os.path.join(self.root, "deep", "er")
            os.makedirs(sub, exist_ok=True)
            self.run_import_broken(module, {"agent_type": "plan", "cwd": sub}, env_root=False)
            got = self.spool()
            self.assertEqual([(g["what"], g["session"]) for g in got], [(tag, None)], what)
            # the drain of the next ledger write mirrors a session line as a `hook_gap` row of that session
            self.clear_spool()
            self.run_import_broken(module, {"session_id": "s1", "agent_type": "plan", "cwd": self.root})
            L.transact(self.root, "s1", lambda rows, fold: (None, []))
            mirrored = [(r["data"].get("kind"), r["data"].get("what")) for r in self.rows() if r["kind"] == "hook_gap"]
            self.assertIn(("hold_not_judged", tag), mirrored, what)

    def test_register_gate_covers_all_author_agents(self):
        """G15: every author agent of the schema is gated (an author that wrote no claims is blocked), another type is not."""
        authors = S.schema()["author_agents"]
        self.assertFalse(any(k.startswith("author_no_") for k in S.schema()))
        self.assertTrue(len(authors) > 2)
        for a in authors:
            v, _ = RG.decide({"agent_type": a, "session_id": "s1", "agent_id": "a1"}, self.root, [], "")
            self.assertEqual(v, "block", a)
        out = self.run_hook(agent="kernel-design-impl", agent_id="a-kdi")
        self.assertEqual(json.loads(out)["decision"], "block")
        out = self.run_hook(agent="plan", agent_id="a-plan")
        self.assertEqual(json.loads(out)["decision"], "block")
        self.assertEqual(self.run_hook(agent="implement"), "")
        v, _ = RG.decide({"agent_type": "implement", "session_id": "s1", "agent_id": "a1"}, self.root, [], "")
        self.assertEqual(v, "allow")

    def test_register_gate_set_equality(self):
        """G12: the register gate's AUTHORS and the schema's `author_agents` are one set (the schema is the one owner)."""
        self.assertEqual(set(RG.AUTHORS), set(S.schema()["author_agents"]))
        with open(HOOK, encoding="utf-8") as f:
            src = f.read()
        self.assertNotRegex(src, r'AUTHORS\s*=\s*\(\s*"')                # no literal author list in the hook

    def test_r1_ca1_3_no_literal_author_list_by_structure(self):
        """the hook has no literal author list in ANY shape (tuple, list, set, frozenset or dict of names, split string, a second copy under
        another name): the module is parsed, `AUTHORS` is assigned from an expression that reads `author_agents`, and no collection or string of the
        module holds two or more of the schema's author names outside the docstring."""
        with open(HOOK, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        authors = set(S.schema()["author_agents"])
        assigns = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AUTHORS" for t in n.targets)]
        trys = [n for n in tree.body if isinstance(n, ast.Try)]
        for t in trys:                                                    # the assignment sits in the schema-import `try`
            assigns += [n for n in ast.walk(t) if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "AUTHORS" for x in n.targets)]
        self.assertEqual(len(assigns), 1)
        reads = [n for n in ast.walk(assigns[0].value) if isinstance(n, ast.Constant) and n.value == "author_agents"]
        self.assertTrue(reads, "AUTHORS is not read from `author_agents`")
        doc = tree.body[0]
        for node in ast.walk(tree):
            if node is doc or (isinstance(doc, ast.Expr) and node is doc.value):
                continue
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # every run of name characters is a word (`plan:check`, `plan,check`, `plan|check` split too; a name holds only a-z, 0-9, `-`)
                words = set(re.split(r"[^a-z0-9-]+", node.value.lower())) if len(node.value) < 400 else set()
                self.assertLess(len(words & authors), 2, node.value)          # a split string or a joined one of the names
            if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                vals = {e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
                self.assertLess(len(vals & authors), 2, sorted(vals))
            if isinstance(node, ast.Dict):                                    # keys and values: the names as values are a list too
                for part in (node.keys, node.values):
                    vals = {k.value for k in part if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                    self.assertLess(len(vals & authors), 2, sorted(vals))

    def test_r1_ca1_8_texts_name_all_author_agents(self):
        """the hook docstring derives its author list from `author_agents` in `claim_schema.json` (no hand list),
        the claim-audit paragraph of the child CLAUDE.md names every author agent of `author_agents` (nine), and
        the paragraph no longer says that only the `plan` or `red-team` author makes the dispatcher call."""
        authors = S.schema()["author_agents"]
        self.assertEqual(len(authors), 9)
        with open(HOOK, encoding="utf-8") as f:
            doc = ast.get_docstring(ast.parse(f.read()))
        self.assertIn("`author_agents` in claim_schema.json", doc)
        self.assertNotIn("sev" + "en", doc.lower())
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as f:
            raw_lines = f.read().splitlines()
        para = []
        for idx, ln in enumerate(raw_lines):
            if "Claim Audit Verification & Escalation" in ln:
                parts = [ln]
                for cont in raw_lines[idx + 1:]:
                    if cont.startswith("  ") and not cont.startswith("  1. "):
                        parts.append(cont.strip())
                    else:
                        break
                para.append(" ".join(parts))
        self.assertEqual(len(para), 1)
        for a in authors:
            self.assertIn(a, para[0], a)
        self.assertNotIn("`plan` or `red-team` author", para[0])

    def test_register_gate_blocked_writes_row(self):
        """G16: a block writes a `hold_block` row and a `handed_to_main` row of the owner; an allow writes none."""
        rel = ".laiath/tasks/t1/claims/plan-batch.yaml"
        out = self.run_hook(lines=[transcript_line("Write", file_path=rel)], claims="- claim: the cache is bounded\n")
        self.assertEqual(json.loads(out)["decision"], "block")
        rows = self.rows()
        kinds = [r["kind"] for r in rows]
        self.assertEqual(kinds, ["hold_block", "handed_to_main"])
        self.assertTrue(all(r["owner"] == OWNER for r in rows))
        self.assertEqual((rows[0]["data"]["n"], rows[0]["data"]["kind"]), (1, "register-gate"))
        self.assertEqual(rows[1]["data"]["cause"], "register-gate")
        # the fold ignores both rows for an owner without a live hold (evidence only)
        self.assertEqual(F.fold(rows, time.time()).claims, {})
        # a repeat stop is allowed and writes nothing more (the gate's own `hold_block register-gate` row is in the ledger now, )
        self.assertEqual(self.run_hook(lines=[feedback_line(RG.REASON)]), "")
        self.assertEqual(len(self.rows()), 2)

    def test_register_gate_no_claims_written_blocks(self):
        """G15: an author that wrote no claims (or only wrote one through Bash) is blocked; a Bash author is not invisible."""
        out = json.loads(self.run_hook(lines=[transcript_line("Read", file_path="notes.md")]))
        self.assertEqual(out["decision"], "block")
        self.assertIn("registered no claim and wrote no claim file", out["reason"])
        # a Bash write of a claim file that lists a claim: seen, and blocked with the registration text (a fresh ledger: one block per owner)
        os.remove(os.path.join(L.ledger_dir(self.root), "s1.jsonl"))
        rel = ".laiath/tasks/t1/claims/plan-batch.yaml"
        claims_dir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
        os.makedirs(claims_dir, exist_ok=True)
        with open(os.path.join(self.root, rel), "w", encoding="utf-8") as f:
            f.write("- claim: the cache is bounded\n")
        out = json.loads(self.run_hook(lines=[transcript_line("Bash", command=f"cat > {rel} <<'EOF'\n- claim: the cache is bounded\nEOF")]))
        self.assertEqual(out["decision"], "block")
        self.assertIn("you wrote a claim file", out["reason"])
        # the second stop is allowed: the first block's ledger row counts it, whatever the transcript holds
        self.assertEqual(self.run_hook(lines=[feedback_line(RG.REASON_NONE, head="Stop hook feedback:")]), "")
        # an author that registered is allowed
        L.append(self.root, "s1", "declared", "c1", OWNER, {"text": "t", "claim_kind": "other", "label": "c1"})
        self.assertEqual(self.run_hook(), "")

    def test_r1_ca1_7_quoted_marker_in_tool_output_does_not_skip(self):
        """the "already blocked" skip counts only the gate's own `hold_block register-gate` row of the owner in the ledger. The
        reason prefix quoted in a Bash command, in a file the author read (a tool result), in plain text, in an assistant message, in a user entry
        or in a hook-feedback entry never skips the first block; the row that block wrote skips the second."""
        for reason in (RG.REASON, RG.REASON_EMPTY, RG.REASON_NONE):
            quoted = [
                transcript_line("Bash", command="echo '" + reason[:60] + "' >> notes.txt"),
                json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": reason}]}}),
                json.dumps({"type": "user", "isMeta": True, "message": {"content": [{"type": "tool_result", "tool_use_id": "t2", "content": "Stop hook feedback:\n" + reason}]}}),
                json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Stop hook feedback:\n" + reason}]}}),
                json.dumps({"type": "user", "message": {"content": "Stop hook feedback:\n" + reason}}),            # a human-looking entry: no isMeta
                "plain text " + reason,
                feedback_line("see the text: " + reason),                                                        # feedback of another hook that quotes it
            ]
            out = self.run_hook(lines=quoted + [feedback_line(reason)])
            self.assertEqual(json.loads(out)["decision"], "block", reason[:50])
            self.assertTrue(RG._already_blocked(self.rows(), OWNER))
            self.assertFalse(RG._already_blocked(self.rows(), "s1:other"))
            self.assertEqual(self.run_hook(lines=quoted), "", reason[:50])
            self.assertEqual(len([r for r in self.rows() if r["kind"] == "hold_block"]), 1)               # one block, the repeat wrote nothing
            os.remove(os.path.join(L.ledger_dir(self.root), "s1.jsonl"))
        with open(HOOK, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("any(m in transcript_text for m in MARKERS)", src)
        self.assertNotIn("_feedback_body", src)                 # no transcript scan decides the repeat

    def test_r1_ca1_9_oversize_transcript_read_from_tail_missing_writes_gap(self):
        """a transcript over `TRANSCRIPT_MAX_BYTES` is read from its tail, so the gate still decides (block, and allow on the feedback entry
        at the end); a missing transcript, a directory and any other read error write one `hook_gap` row instead of failing open silently."""
        over = RG.TRANSCRIPT_MAX_BYTES + 1024 * 1024
        out = self.run_hook(lines=[transcript_line("Read", file_path="notes.md")], pad_bytes=over)
        self.assertEqual(json.loads(out)["decision"], "block")
        self.assertEqual([r["kind"] for r in self.rows()], ["hold_block", "handed_to_main"])
        self.assertEqual(self.run_hook(lines=[feedback_line(RG.REASON_NONE)], pad_bytes=over), "")          # the newest record is in the tail
        self.assertEqual(len([r for r in self.rows() if r["kind"] == "hold_block"]), 1)
        self.assertFalse([r for r in self.rows() if r["kind"] == "hook_gap"])                               # a decided oversize one is no gap
        for what_path in (os.path.join(self.root, "no-such-transcript.jsonl"), self.root):                    # missing; a directory (not a regular file)
            gaps_before = len([r for r in self.rows() if r["kind"] == "hook_gap"])
            self.assertEqual(self.run_hook(tpath=what_path), "")
            gaps = [(r["data"]["kind"], r["data"]["what"]) for r in self.rows() if r["kind"] == "hook_gap"]
            self.assertIn(("hold_not_judged", "register_transcript_unreadable"), gaps, what_path)
            self.assertEqual(len(gaps), max(gaps_before, 1), what_path)                                      # once per session

    def test_r1_ca1_1_every_failopen_path_writes_hook_gap(self):
        """every fail-open path of the register gate leaves a gap record. A payload with no usable session id has no ledger: the gap is the
        `session: null` line `field_unreadable/session_id` of `gaps.jsonl` (once). Any exception (here the injected fault) writes a
        `hold_not_judged/register_hook_error` row in the ledger of the session, besides the hook-error record; an unreadable payload writes the
        `session_id` spool line. A non-author agent type is no fail-open path and writes nothing."""
        def sid_lines():
            return [g for g in self.spool() if g.get("kind") == "field_unreadable" and g.get("what") == "session_id" and g.get("session") is None]
        for sid in ("", "   ", None, 7):                                                                   # fresh spool per call: each writes its own line
            self.clear_spool()
            self.assertEqual(self.run_hook(session_id=sid), "", sid)
            self.assertEqual(len(sid_lines()), 1, sid)
        self.assertEqual(self.run_hook(session_id=""), "")
        self.assertEqual(len(sid_lines()), 1)                                                                # bounded: one line, not one per call
        self.assertFalse(os.path.exists(L.ledger_path(self.root, "s1")))                                    # no ledger was minted for it
        out = self.run_hook(env={"LAIATH_HOOK_FAULT": "claim-author-register-gate"})
        self.assertNotIn('"decision"', out)                                                                  # fail open: no block
        gaps = [(r["data"].get("kind"), r["data"].get("what")) for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertEqual(gaps, [("hold_not_judged", "register_hook_error")])
        self.assertTrue(os.path.exists(os.path.join(self.root, "hook-errors.jsonl")))                       # the hook-error record is still written
        self.run_hook(env={"LAIATH_HOOK_FAULT": "claim-author-register-gate"})                              # a repeat fault: the hook-error record repeats
        self.assertEqual(len([r for r in self.rows() if r["kind"] == "hook_gap"]), 1)                       # once per session
        self.clear_spool()                                                                                  # fresh spool: no earlier line can satisfy the check
        p = subprocess.run([sys.executable, "-I", "-S", HOOK], input=b"not json", capture_output=True, timeout=30,
                           env={**os.environ, "CLAUDE_PROJECT_DIR": self.root, "LAIATH_HOOK_ERROR_LOG": os.path.join(self.root, "hook-errors.jsonl")})
        self.assertEqual(p.returncode, 0)
        self.assertEqual(len(sid_lines()), 1)                                                                # the unreadable payload wrote its own line
        self.assertEqual(len(self.spool()), 1)

    def test_register_gate_failopen_writes_hook_gap(self):
        """G16: the kill-switch and the missing-transcript fail-open branches record a `hook_gap` row (once per session), not silence."""
        self.assertEqual(self.run_hook(with_tpath=False), "")
        gaps = [r for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertEqual([(g["data"]["kind"], g["data"]["what"], g["data"]["slice"]) for g in gaps], [("field_unreadable", "agent_transcript_path", "S3")])
        self.assertEqual(self.run_hook(with_tpath=False), "")
        self.assertEqual(len([r for r in self.rows() if r["kind"] == "hook_gap"]), 1)             # once per session
        with open(os.path.join(self.root, ".laiath", ".claim-gates-off"), "w", encoding="utf-8") as f:
            f.write(f"S3:{time.time() + 3600}\n")
        self.assertEqual(self.run_hook(), "")                                                     # switched off: allowed, no block
        got = [(r["data"].get("kind"), r["data"].get("what")) for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertIn(("hold_not_judged", "register_kill_switch"), got)
        self.assertNotIn("hold_block", [r["kind"] for r in self.rows()])


class TestSchemaTexts(unittest.TestCase):
    def texts(self):
        return "\n".join(s for pair in S.schema()["deny_text"].values() for s in pair)

    def test_schema_texts_no_not_audited_exit(self):
        """G22: no deny text offers a way past the audit ("say that it is not audited", "unaudited", "skip")."""
        t = self.texts().lower()
        for phrase in ("not audited", "unaudited", "without audit", "skip the audit", "skip audit"):
            self.assertNotIn(phrase, t, phrase)
        # the refusals that used to end in that exit now name an audited way on
        for kind in ("no_eligible", "rev_exhausted", "not_registered", "lineage_cap"):
            fix = S.schema()["deny_text"][kind][1]
            self.assertRegex(fix, r"declare a new claim|name only ids|supersede|fresh label|amend", kind)
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            raw = f.read().lower()
        self.assertNotIn("say in your reply that it is not audited", raw)

    def test_schema_texts_match_registration_flow(self):
        """G40 + [T4]: single-call `Agent` rewrites via `updated_input`, while fallback registration (`Skill` or unproved update)
        is denied (`registered`) with the id map and the reviewer claim blocks, and a second call with the ids dispatches."""
        deny = S.schema()["deny_text"]
        self.assertNotIn("never dispatches", " ".join(deny["registered"]).lower())
        r_live, _ = gate(agent_call([entry()]))
        self.assertEqual((r_live["decision"], r_live["kind"]), ("allow", "registered"))
        self.assertIn("updated_input", r_live)
        r, specs = gate(agent_call([entry()]), env={"_CLAIM_TEST_UNPROVE_REG_UPDATE": "main:Agent"})
        self.assertEqual(r["kind"], "registered")
        lines = r["text"].splitlines()
        self.assertTrue(lines[0].startswith("claim-dispatch-gate: denied (registered) \u2014 "), lines[0])
        self.assertTrue(lines[0].endswith(deny["registered"][0]), lines[0])
        self.assertEqual(lines[1], "NEXT: " + deny["registered"][1])
        self.assertTrue(any("claim_id" in ln or "c1" in ln for ln in lines[3:]), r["text"])       # the id map
        self.assertTrue(any(ln.startswith("CLAIM-BLOCKS: ") for ln in lines), r["text"])          # the blocks are hook-written files
        # the registered rows are the ones a second call by id dispatches
        rows = [{"seq": i + 1, "at": 1000 + i, "kind": k, "claim_id": c, "owner": "s1:main", "data": d}
                for i, (k, c, _o, d, _a) in enumerate(specs) if k == "declared"]
        cid = rows[0]["claim_id"] or "c1"
        self.assertIn(G.dispatch_prompt(F.fold(rows, NOW), [cid], "s1"), r["text"])     # the reply carries the id-only prompt the second call sends
        self.assertEqual(r["block_files"][cid], R.reviewer_block(F.fold(rows, NOW).dossier(cid)))
        r2, _ = gate(agent_call(G.dispatch_prompt(F.fold(rows, NOW), [cid])), rows)
        self.assertEqual(r2["decision"], "allow")
        r3, _ = gate(agent_call([{"claim_id": cid}]), rows)       # the id array alone carries no block
        self.assertEqual((r3["decision"], r3["kind"]), ("deny", "blocks_missing"))


if __name__ == "__main__":
    unittest.main()
