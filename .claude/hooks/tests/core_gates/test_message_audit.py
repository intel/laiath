#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
T-D message audit: every registered deny/block text source is checked against the hook message
contract (SID-009 M1-M5):

  - line 1 matches `[<hook>: ]denied|blocked (<reason-id>) - <detected value>`;
  - exactly one `NEXT:` line;
  - budgets: every line <= 400 B, the whole first text <= 1300 B (repeat form <= 850 B, owned by `_hook_errors.shape_repeat`);
  - a `systemMessage` companion is <= 200 B and carries no `NEXT:`;
  - no sentence repeated inside one text;
  - every `RC<n>` named resolves to a row of the rule card;
  - no `SKIP_*` / bypass variable names.

Enforce mode (ENFORCE = True): each current violation is printed as a FINDING line and the test fails.
One positive-control test per detector shows the check turns on.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_message_audit.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

# Mode switch (enforce mode; not an env toggle).
# HOOK-CHANGE-TRIAGE test_message_audit.py ENFORCE flip verdict: TEST-WRONG
# The mode switch was left in report mode while the findings were fixed.
ENFORCE = True

LINE_MAX = 400
FIRST_TEXT_MAX = 1300
REPEAT_MAX = 850
SYSTEM_MESSAGE_MAX = 200

M1_RE = re.compile(r"^(?:[\w.-]+: )?(?:denied|blocked) \([\w:.-]+\) [-—–] \S")
RC_RE = re.compile(r"\bRC(\d+)\b")
BYPASS_RE = re.compile(r"\bSKIP_[A-Z_]+\b|CLAIM_GATE_BYPASS|\.claim-gates-off")


def _blen(s):
    return len(s.encode("utf-8", "replace"))


def _load(fname, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS_DIR, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rule_card_ids():
    import _rule_card
    return {ln.get("id") for ln in _rule_card.load().get("lines", []) if isinstance(ln, dict)}


def audit_text(text, field="agent", rc_ids=None):
    """Findings (short strings) for one text. field: `agent` (model-visible reason) or `system` (systemMessage companion)."""
    out = []
    lines = text.split("\n")
    if field == "system":
        if _blen(text) > SYSTEM_MESSAGE_MAX:
            out.append("systemMessage over %d B (%d)" % (SYSTEM_MESSAGE_MAX, _blen(text)))
        if "NEXT:" in text:
            out.append("systemMessage carries NEXT:")
        return out
    if not M1_RE.match(lines[0]):
        out.append("line 1 is not the M1 verdict line: %r" % lines[0][:70])
    nxt = [ln for ln in lines if ln.startswith("NEXT:")]
    if len(nxt) != 1:
        out.append("%d NEXT: lines (want 1)" % len(nxt))
    for ln in lines:
        if _blen(ln) > LINE_MAX:
            out.append("a line is %d B (max %d)" % (_blen(ln), LINE_MAX))
            break
    if _blen(text) > FIRST_TEXT_MAX:
        out.append("text is %d B (max %d)" % (_blen(text), FIRST_TEXT_MAX))
    seen, dup = set(), None
    for sent in re.split(r"(?<=[.;])\s+|\n", text):
        norm = " ".join(sent.split()).lower().rstrip(".;")
        if len(norm) >= 25:
            if norm in seen:
                dup = norm
            seen.add(norm)
    if dup:
        out.append("duplicate sentence: %r" % dup[:60])
    ids = rc_ids if rc_ids is not None else rule_card_ids()
    for n in RC_RE.findall(text):
        if "RC" + n not in ids:
            out.append("RC%s does not resolve in the rule card" % n)
    if BYPASS_RE.search(text):
        out.append("names a bypass/skip variable: %s" % BYPASS_RE.search(text).group(0))
    return out


# ---- registry: (source label, callable -> [(id, field, text)]) -------------------------------------------------------------
def _src_schema_deny_text():
    import _claim_schema as S
    out = []
    for kind, (cause, fix) in S.schema()["deny_text"].items():
        try:
            c, f = cause.format(ids="b1", left=30), fix.format(ids="b1", left=30)
        except Exception:
            c, f = cause, fix
        out.append((kind, "agent", S.contract_message("claim-schema", "denied", kind, c, f)))
    return out


def _src_author_block_text():
    import _claim_author as A
    import _claim_schema as S
    out = []
    for kind in S.schema()["author_block_text"]:
        try:
            out.append((kind, "agent", A.block_text(kind, claim_ids=["c1"], live_ids=["b1"])))
        except Exception:
            continue
    return out


def _src_hook_errors_closed():
    import _hook_errors as H
    rec = {"hook": "demo-gate", "exc_type": "ValueError", "msg": "boom", "key": "hook:demo-gate:abc", "count": 1}
    user, agent = H._text(rec, "closed")
    return [("closed", "agent", agent), ("closed-user", "system", user)]


def _src_bash_background_guard():
    g = _load("bash-background-guard.py", "bbg_audit")
    return [("detached-job", "agent", g.build_deny_text("nohup")),
            ("detached-job-debug", "agent", g.build_deny_text("nohup", debug_agent=True))]


def _src_no_pause_text():
    import _valid_pause as V
    return [("no-pause-sub", "agent", V.no_pause_text("sub")),
            ("no-pause-main-headless", "agent", V.no_pause_text("main-headless", {"entries": ["entry-1"]}))]


def _slg_emission(g, kind, **kw):
    """The permissionDecisionReason `emit_deny` really prints (stdout), first-denial form: repeat state and telemetry off."""
    import contextlib
    import io
    what, nxt = g._text(kind, **kw)
    buf = io.StringIO()
    keep = {k: os.environ.pop(k, None) for k in ("CLAUDE_PROJECT_DIR",)}
    os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
    try:
        with contextlib.redirect_stdout(buf):
            g.emit_deny(kind, what, nxt, {})
    finally:
        os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
        for k, v in keep.items():
            if v is not None:
                os.environ[k] = v
    return json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]


def _src_subagent_live_gate():
    # HOOK-CHANGE-TRIAGE hook-message-contract: this source built the helper text itself (S.contract_message over g._text) and so
    # audited a text the hook never emitted; verdict: TEST-WRONG; evidence: subagent-live-gate.py emit_deny printed f"{what}\nNEXT: {nxt}"
    # (no M1 line 1) while this source passed; action: the source renders emit_deny stdout.
    g = _load("subagent-live-gate.py", "slg_audit")
    return [(kind, "agent", _slg_emission(g, kind, ids="b1", left=30)) for kind in ("upward_background_live", "handback_spent")]


# HOOK-CHANGE-TRIAGE hook-message-contract: DENY_TEXT_SOURCES held none of these non-claim gates, so a deny text without NEXT there passed every test;
# failure was "a non-claim gate deny text without NEXT passes every test"; verdict: TEST-WRONG;
# evidence: DENY_TEXT_SOURCES below listed only claim, bash-background-guard, _valid_pause and subagent-live-gate sources; action: source added, no hook edited.
def _src_plan_write_gate():
    import contextlib
    import io
    old = os.environ.get("LAIATH_HOOK_REPEAT_OFF")
    os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
    out = []
    try:
        for i, rid in enumerate(("plan-allowlist", "no-path")):
            g = _load("plan-write-gate.py", "pwg_audit_%d" % i)
            g.record_deny = None
            g._PAYLOAD = {"agent_type": "plan"}
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    g._deny("laiath/src/x.rs is not an allowed path", rid)
            except SystemExit:
                pass
            out.append(("plan-write-gate." + rid, "agent", json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]))
    finally:
        if old is None:
            os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
        else:
            os.environ["LAIATH_HOOK_REPEAT_OFF"] = old
    return out


def _src_implement_dispatch_gate():
    old = os.environ.get("LAIATH_HOOK_DETAIL_INLINE")
    os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
    out = []
    try:
        g = _load("implement-dispatch-gate.py", "idg_audit")
        g._PAYLOAD = {"tool_input": {"subagent_type": "implement", "prompt": "WP-BRIEF: .laiath/tasks/t/wp/WP1.md"}}
        out.append(("implement-dispatch-gate.subtask-line", "agent", g._deny_text("subtask-line", "this dispatch carries no SUBTASK line.")))
        out.append(("implement-dispatch-gate.brief-missing", "agent", g._deny_text("brief-missing", "the brief .laiath/tasks/t/wp/WP1.md does not exist.")))
    finally:
        if old is None:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        else:
            os.environ["LAIATH_HOOK_DETAIL_INLINE"] = old
    return out


def _src_non_claim_gates():
    out = []
    p = _load("plan-explore-budget.py", "peb_audit")
    out.append(("plan-explore-budget.DENY", "agent", p._tiered(p.DENY)))
    out.append(("plan-explore-budget.ANALYSIS_DENY", "agent", p._tiered(p.ANALYSIS_DENY)))
    out.append(("plan-explore-budget.PRIOR_ART", "agent", p.PRIOR_ART))
    out.extend(_src_plan_write_gate())
    out.extend(_src_implement_dispatch_gate())
    g = _load("gap-file-write-gate.py", "gfw_audit")
    out.append(("gap-file-write-gate.DENY_TEXT", "agent", g.DENY_TEXT.format(path="x")))
    s = _load("secret-literal-gate.py", "slg2_audit")
    out.append(("secret-literal-gate._render", "agent", s._render("a", 1, "k")))
    pp = _load("pre-push-harness-check.py", "pph_audit")
    out.append(("pre-push.binary", "agent", pp.build_binary_reason(["a"])))
    out.append(("pre-push.unindexed", "agent", pp.build_unindexed_reason([("a", "skill")])))
    out.append(("pre-push.timeout", "agent", pp.build_timeout_reason(Exception("t"))))
    k = _load("kernel-validation-gate.py", "kvg_audit")
    out.append(("kernel-validation-gate.build_deny_text", "agent", k.build_deny_text(["k"])))
    it = _load("implement-tests-gate.py", "itg_audit")
    out.append(("implement-tests-gate.RUN_DENY_REASON", "agent", it.RUN_DENY_REASON))
    out.append(("implement-tests-gate.wp-tests", "agent", it._msg(
        "blocked", "wp-tests", "unaccounted validation cases: C1.", it.RC24_NEXT,
        ["C1"], it.RC15_STOP + "; a blocked report is not resent unchanged, add the missing lines.")))
    out.append(("implement-tests-gate.ult-rows", "agent", it._msg(
        "blocked", "ult-rows", "ULT rows unaccounted for: U1.", it.RC24_NEXT,
        ["U1"], it.RC15_STOP + "; a blocked report is not resent unchanged, add the missing rows.")))
    return out


DENY_TEXT_SOURCES = [
    ("claim_schema.deny_text", _src_schema_deny_text),
    ("_claim_author.block_text", _src_author_block_text),
    ("_hook_errors closed mode", _src_hook_errors_closed),
    ("bash-background-guard.build_deny_text", _src_bash_background_guard),
    ("_valid_pause.no_pause_text", _src_no_pause_text),
    ("subagent-live-gate._text", _src_subagent_live_gate),
    ("non-claim gate deny texts", _src_non_claim_gates),
]


def collect_findings(sources=None):
    ids = rule_card_ids()
    findings, sampled = [], 0
    for label, fn in (sources or DENY_TEXT_SOURCES):
        try:
            rows = fn()
        except Exception as e:  # a source that cannot be built is itself a finding
            findings.append("%s: source failed: %s: %s" % (label, type(e).__name__, str(e)[:80]))
            continue
        for rid, field, text in rows:
            sampled += 1
            for f in audit_text(text, field, ids):
                findings.append("%s [%s]: %s" % (label, rid, f))
    return findings, sampled


GOOD = ("demo: denied (some-kind) — the call did X.\nNEXT: run Y once.\nSTOP: report the blocked work.\nRULE: RC15")


class MessageAudit(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: new audit over every registered deny text; no earlier assertion existed, these keep the contract as the check;
    # failure was "a registered text off the M1-M5 shape fails the audit"; verdict: HOOK-WRONG;
    # evidence: hook-script-programming-standard.md section 8 (M1-M5 shape, budgets) and the section 8 M7 line say a text off the contract is fixed in the hook; action: test added, hooks reshaped.
    def test_registry_texts_meet_the_contract(self):
        findings, sampled = collect_findings()
        self.assertGreaterEqual(sampled, 10, "registry yielded too few texts")
        for f in findings:
            print("FINDING [T-D message audit] " + f)
        if ENFORCE:
            self.assertEqual(findings, [], "message contract violations: %s" % findings)

    # HOOK-CHANGE-TRIAGE hook-message-contract: the registry must keep naming the five seed text sources, or the audit would pass with them dropped;
    # failure was "a seed source label missing from DENY_TEXT_SOURCES"; verdict: TEST-WRONG;
    # evidence: the labels asserted below equal the DENY_TEXT_SOURCES entries in this file, so only the test list can drift; action: new test, no hook edited.
    def test_registry_names_the_seed_sources(self):
        labels = {l for l, _ in DENY_TEXT_SOURCES}
        for want in ("_hook_errors closed mode", "bash-background-guard.build_deny_text", "_valid_pause.no_pause_text",
                     "subagent-live-gate._text", "_claim_author.block_text", "non-claim gate deny texts"):
            self.assertIn(want, labels)

    # HOOK-CHANGE-TRIAGE hook-message-contract: each M1-M5 detector must fire on a mutated GOOD text and stay silent on GOOD itself;
    # failure was "a detector that never fires lets a bad hook text pass the audit"; verdict: TEST-WRONG;
    # evidence: audit_text above is the detector under test, and GOOD is a text built to meet M1-M5; action: positive controls added, no hook edited.
    def test_positive_controls_each_detector_turns_on(self):
        ids = {"RC15"}
        self.assertEqual(audit_text(GOOD, "agent", ids), [])
        cases = {
            "M1": GOOD.replace("demo: denied (some-kind)", "BLOCKED:"),
            "NEXT": GOOD.replace("NEXT: run Y once.", "run Y once."),
            "second NEXT": GOOD + "\nNEXT: also Z.",
            "line budget": GOOD + "\nDETAIL: " + "x" * 420,
            "text budget": GOOD + "".join("\nDETAIL: %s" % ("y" * 200) for _ in range(8)),
            "duplicate": GOOD + "\nDETAIL: report the blocked work with the raw log path attached.\nDETAIL: report the blocked work with the raw log path attached.",
            "RC": GOOD.replace("RC15", "RC999"),
            "bypass": GOOD + "\nDETAIL: set SKIP_GATE=1",
        }
        # HOOK-CHANGE-TRIAGE hook-message-contract: the case loop and the systemMessage controls pin the 200 B and no-NEXT limit of M4;
        # failure was "systemMessage over 200 B or carrying NEXT: passes the audit"; verdict: TEST-WRONG;
        # evidence: SYSTEM_MESSAGE_MAX = 200 and the NEXT: check in audit_text (field system) are what these lines drive; action: controls added, no hook edited.
        for name, text in cases.items():
            self.assertTrue(audit_text(text, "agent", ids), name)
        self.assertTrue(audit_text("x" * 201, "system"), "systemMessage budget")
        self.assertTrue(audit_text("NEXT: do it", "system"), "systemMessage NEXT")
        self.assertEqual(audit_text("short plain note", "system"), [])

    # HOOK-CHANGE-TRIAGE hook-message-contract: the live-gate source must read the real emission (live-gate emission audit); positive control: the pre-edit shape
    # f"{what}\nNEXT: {nxt}" fails the M1 detector, the emission passes it; verdict: TEST-WRONG (the source audited a text the hook never printed);
    # evidence: subagent-live-gate.py emit_deny; action: test added.
    def test_live_gate_emission_has_the_m1_line_and_the_old_shape_fails(self):
        g = _load("subagent-live-gate.py", "slg_emit")
        ids = rule_card_ids()
        for kind in ("upward_background_live", "handback_spent"):
            real = _slg_emission(g, kind, ids="b1", left=30)
            self.assertTrue(real.startswith("subagent-live-gate: denied (%s) — " % kind), real)
            self.assertEqual(audit_text(real, "agent", ids), [], kind)
            what, nxt = g._text(kind, ids="b1", left=30)
            old = "%s\nNEXT: %s" % (what, nxt)
            # HOOK-CHANGE-TRIAGE live-gate-deny-contract: same change as the mark above (live-gate emission audit); failure was "the pre-edit shape f\"{what}\\nNEXT: {nxt}\""; verdict: TEST-WRONG; evidence: subagent-live-gate.py emit_deny; action: test added.
            self.assertTrue(any("M1 verdict line" in f for f in audit_text(old, "agent", ids)), kind)

    # HOOK-CHANGE-TRIAGE hook-message-contract: a text source whose builder raises must surface as one finding, not be skipped;
    # failure was "a broken builder silently drops its texts from the audit"; verdict: TEST-WRONG;
    # evidence: collect_findings appends a "source failed" finding in its except branch above; action: control added, no hook edited.
    def test_positive_control_failing_source_is_a_finding(self):
        def bad():
            raise RuntimeError("no builder")
        findings, _ = collect_findings([("broken", bad)])
        self.assertEqual(len(findings), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
