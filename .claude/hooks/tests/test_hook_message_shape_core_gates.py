#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hook message contract, core gates: one shape test per hook (docs/standards/hook-script-programming-standard.md section 8, SID-009).

    python <this file>

Every message-producing path of the hooks below is fired (or its message builder called) and the text is checked mechanically:
line 1 `<hook>: denied|blocked[ again] (<reason id>) - ...`, `NEXT:` on line 2, first message at most 1300 bytes, no line over
400 bytes outside a DETAIL list. R3, R5 and R7 need the cold-read check, not a test.

audit-loop-enforcer has no deny or block text: it emits only non-blocking context (`emit_context`, no `decision` key), so it has no
row here.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import test_check_gate_enforcer as CG  # noqa: E402
import test_debug_capture_gate as TDG  # noqa: E402
import test_capture_first_signals as TCF  # noqa: E402
import test_implement_dispatch_gate as TID  # noqa: E402
import test_implement_tests_gate as TIT  # noqa: E402

FIRST_MAX = 1300
VERDICT_RE = r"^%s: (denied|blocked)( again)? \([\w+.>-]+\) — \S"


def check_shape(tc, hook, text, *, max_bytes=FIRST_MAX, dash="—"):
    """Contract shape of one message: verdict line, NEXT on line 2, byte budget, one NEXT, line length."""
    tc.assertIsInstance(text, str)
    lines = text.split("\n")
    pat = VERDICT_RE % re.escape(hook)
    if dash != "—":
        pat = pat.replace("—", re.escape(dash))
    tc.assertRegex(lines[0], pat, text[:200])
    tc.assertTrue(lines[1].startswith("NEXT: ") and len(lines[1]) > 8, text[:300])
    tc.assertEqual(sum(1 for ln in lines if ln.startswith("NEXT: ")), 1 + sum(1 for ln in lines if ln.startswith("NEXT: debug ")) - sum(
        1 for ln in lines if ln.startswith("NEXT: debug ")) if hook != "debug-capture-gate" else 1 + sum(
        1 for ln in lines if ln.startswith("NEXT: debug ")), text[:300])
    tc.assertLessEqual(len(text.encode("utf-8")), max_bytes, "%d bytes: %s" % (len(text.encode("utf-8")), text[:200]))
    for ln in lines:
        if not ln.startswith(("DETAIL:", "  ")):
            tc.assertLessEqual(len(ln.encode("utf-8")), 400, ln[:120])


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HeadlessMainGateShape(unittest.TestCase):
    def test_every_message(self):
        g = load("hmg_shape", "headless-main-gate.py")
        msgs = {
            "main-orchestrates": g.DENY_REASON, "root-search": g.ROOT_SEARCH_REASON, "verdict-record": g.RECORD_REASON,
            "scope-route": g.ROUTE_REASON, "validation-run": g.RUN_REASON,
            "sleep-over-540": g.sleep_verdict("sleep 600"), "sleep-timeout": g.sleep_verdict("sleep 200", 120000),
            "escalation-resolved": g.record_file_verdict("Write", {"file_path": "x/plan.md", "content": "ESCALATION-RESOLVED"}),
        }
        os.environ["CLAUDE_PROJECT_DIR"] = "/p"
        self.addCleanup(os.environ.pop, "CLAUDE_PROJECT_DIR", None)
        # the same messages through the real decision paths
        paths = {
            "main-orchestrates": g.verdict({"tool_name": "Bash", "tool_input": {"command": "cargo build"}}),
            "root-search": g.verdict({"tool_name": "Grep", "tool_input": {"pattern": "x"}}),
            "verdict-record": g.verdict({"tool_name": "Bash", "tool_input": {"command": "python check_verdict.py record t"}}),
            "scope-route": g.verdict({"tool_name": "Bash", "tool_input": {"command": "python scope_validate.py --seal t"}}),
            "validation-run": g.verdict({"tool_name": "Bash", "tool_input": {"command": "python validation_status.py run t V1"}}),
        }
        for rid, text in {**msgs, **paths}.items():
            with self.subTest(rid=rid):
                check_shape(self, "headless-main-gate", text)
                self.assertIn("(%s)" % rid, text.split("\n")[0])
        self.assertIn("STOP:", msgs["main-orchestrates"])


class AuditRecursionGuardShape(unittest.TestCase):
    def test_every_deny(self):
        g = load("arg_shape", "audit-recursion-guard.py")
        cases = {
            "recursion_forbidden": ("claim-reviewer", "task-done-audit"),
            "hierarchy_violation": ("claim-audit-dispatcher", "implement"),
        }
        for kind, (caller, target) in cases.items():
            with self.subTest(kind=kind):
                res = g.decide({"tool_name": "Agent", "agent_type": caller, "tool_input": {"subagent_type": target}})
                self.assertEqual(res["decision"], "deny")
                self.assertEqual(res["kind"], kind)
                check_shape(self, "audit-recursion-guard", res["text"])
                self.assertIn("STOP:", res["text"])
        res = g.decide({"tool_name": "Agent", "agent_type": "claim-reviewer", "tool_input": {"subagent_type": "research"}})
        check_shape(self, "audit-recursion-guard", res["text"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            g.emit_deny(res["text"], res["kind"])
        out = json.loads(buf.getvalue())
        # HOOK-CHANGE-TRIAGE hook-message-contract: audit-recursion-guard.py no longer prints a user-only systemMessage beside a block/deny;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for a fault note); action: test edited (assert none printed; the reason is shape-checked above/below).
        self.assertEqual(sorted(out), ["hookSpecificOutput"])


class CheckGateEnforcerShape(CG.T):
    def setUp(self):
        super().setUp()
        old = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)  # the harness pins inline; the file mode is the one under test
        if old is not None:
            self.addCleanup(os.environ.__setitem__, "LAIATH_HOOK_DETAIL_INLINE", old)
        # The hook prints the task dir as a repo-relative label (`.laiath/tasks/<task>`); the fixture dir is an absolute temp
        # path that grows with TMPDIR and the runner's nested private temp dirs, and the 400-byte line limit below must not
        # depend on it. Pin the label to a production-shaped one; the limit itself is unchanged.
        orig_label = CG.hook._task_label
        CG.hook._task_label = lambda _d: ".laiath/tasks/shape-fixture"
        self.addCleanup(setattr, CG.hook, "_task_label", orig_label)

    def _reason(self):
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: check-gate-enforcer.py no longer prints a user-only systemMessage beside a block/deny;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for a fault note); action: test edited (assert none printed; the reason is shape-checked above/below).
        self.assertEqual(sorted(out), ["decision", "reason"])
        return out["reason"]

    def test_shape_gate_no_clear(self):
        r = self._reason()
        check_shape(self, "check-gate-enforcer", r)
        self.assertRegex(r.split("\n")[0], r"\((repo-ult\+)?gate-no-clear\)")
        self.assertIn("STOP:", r)

    def test_shape_gate_escalate_and_not_clear(self):
        for verdict, rid in (("escalate", "gate-escalate"), ("not_clear", "gate-not-clear")):
            with self.subTest(verdict=verdict):
                (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
                self.record(verdict)
                r = self._reason()
                check_shape(self, "check-gate-enforcer", r)
                self.assertRegex(r.split("\n")[0], r"\((repo-ult\+)?%s\)" % rid)

    def test_shape_repo_ult(self):
        r = self._reason()  # no repo-ult record: missing
        check_shape(self, "check-gate-enforcer", r)
        self.assertIn("(repo-ult+gate-no-clear)", r.split("\n")[0])
        (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
        self.repo_ult("fail")
        check_shape(self, "check-gate-enforcer", self._reason())

    def test_shape_detail_file_and_inline_fallback(self):
        r = self._reason()
        # HOOK-CHANGE-TRIAGE hook-message-contract: check-gate-enforcer.py DETAIL line now also names the `then:` steps (shortened block text);
        # failure was "Regex didn't match: 'DETAIL: how check records its verdict: see ...hook-detail/...md'"; verdict: TEST-WRONG;
        # evidence: SID-009 M1 (DETAIL line), check-gate-enforcer.py:344-346; action: test edited (still asserts the DETAIL file pointer).
        self.assertRegex(r, r"DETAIL: then steps and how check records its verdict: see \S+hook-detail/\S+\.md")
        (self.td / ".check-gate-blocks.json").unlink(missing_ok=True)
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        inline = self._reason()
        self.assertIn(self.__class__.__mro__[1].__module__ and "check_verdict.py record", inline)
        self.assertEqual(inline.split("\n")[1].split(":")[0], "NEXT")


for _n in [n for n in dir(CG.T) if n.startswith("test_")]:
    setattr(CheckGateEnforcerShape, _n, None) if not _n.startswith("test_shape_") else None


class CheckGatePrReviewShape(CG.TestPrReview):
    def test_shape_pr_review(self):
        self.score("INCOMPLETE", incomplete=["tier0-not-run"])
        out = self.run_hook()
        self.assertEqual(out["decision"], "block")
        check_shape(self, "check-gate-enforcer", out["reason"])
        self.assertIn("(pr-review-score)", out["reason"].split("\n")[0])


for _n in [n for n in dir(CG.TestPrReview) if n.startswith("test_") and n != "test_shape_pr_review"]:
    setattr(CheckGatePrReviewShape, _n, None)


class DebugCaptureGateShape(TCF.TestMomentGate):
    def _check(self, out, rid, again=False):
        self.assertEqual(out["decision"], "block")
        text = out["reason"]
        check_shape(self, "debug-capture-gate", text)
        self.assertRegex(text.split("\n")[0], r"^debug-capture-gate: blocked%s \(%s" % (" again" if again else "", re.escape(rid)))
        # HOOK-CHANGE-TRIAGE hook-message-contract: debug-capture-gate.py no longer prints a user-only systemMessage beside a block/deny;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for a fault note); action: test edited (assert none printed; the reason is shape-checked above/below).
        self.assertEqual(sorted(out), ["decision", "reason"])
        return text

    def test_shape_capture_first_first_and_again(self):
        self._log(TCF.TIMEOUT_LINE)
        recs = [TDG.READ_LIVENESS, TDG.EDIT, TDG.handback("fix")]
        cf = TCF.DISPATCH + "\nLog tail:\n  " + TCF.TIMEOUT_LINE
        t1 = self._check(self.hook(recs, prompt=cf), "CAPTURE-FIRST")
        self.assertIn("STOP:", t1)
        t2 = self._check(self.hook(recs, prompt=cf, active=True), "CAPTURE-FIRST", again=True)
        lines = t2.split("\n")
        i0 = next(i for i, ln in enumerate(lines) if ln.startswith("CAPTURE-FIRST-UNMET:"))
        self.assertRegex(lines[i0 + 1], r"^NEXT: debug \S+ ")

    def test_shape_raw_experiment(self):
        entries = [{"id": "exp-1", "command": TDG.SNAP, "status": "pending"},
                   {"id": "exp-2", "command": "python repro.py --rows 6", "status": "pending"}]
        self._log(TCF.TIMEOUT_LINE)
        g = TDG.use("g1", "Write", {"file_path": "debug-graph-2.json",
                                    "content": json.dumps({"bug": "V10", "experiments": entries})})
        recs = [TDG.use("b1", "Bash", {"command": TDG.SNAP}), TCF.LIVE, g, TDG.handback("fix")]
        self._check(self.hook(recs, prompt=TCF.DISPATCH + "\n" + TCF.TIMEOUT_LINE), "RAW-EXPERIMENT")

    def test_shape_moment_unread_and_teammate_stderr(self):
        prompt = TCF.DISPATCH + "\n" + TCF.MOMENT_OK
        out = self.hook([TDG.EDIT, TDG.handback("fix")], prompt=prompt)
        self._check(out, "MOMENT-UNREAD")
        self._log(TCF.MOMENT_OK + "\n" + TCF.TIMEOUT_LINE)
        saved = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)  # the harness pins inline; the over-budget file mode is under test
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "LAIATH_HOOK_DETAIL_INLINE", saved)
        both = self.hook([TDG.EDIT, TDG.handback("fix")], prompt=prompt + "\n" + TCF.TIMEOUT_LINE)
        btxt = self._check(both, "CAPTURE-FIRST+MOMENT-UNREAD")
        m = re.search(r"DETAIL: see (\S+)$", btxt)
        self.assertTrue(m, btxt)
        with open(os.path.join(self.root, m.group(1)), encoding="utf-8") as f:
            self.assertIn("CAPTURE-FIRST-UNMET: <why no live capture was possible>", f.read())
        r = TCF.TestTeammateAndRawGraph._teammate(self, "debugger", [TDG.EDIT])
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        check_shape(self, "debug-capture-gate", r.stderr.strip(), dash="-")


for _n in [n for n in dir(TCF.TestMomentGate) if n.startswith("test_")]:
    setattr(DebugCaptureGateShape, _n, None)


class ImplementDispatchGateShape(TID.Base):
    def _fire(self, prompt, agent="implement", env_extra=None):
        payload = {"tool_name": "Agent", "tool_input": {"subagent_type": agent, "prompt": prompt}}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_SUBTASKS_FILE=self.ledger_path,
                   LAIATH_HOOK_ERROR_LOG=self.herr_log, **(env_extra or {}))
        env.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        r = subprocess.run([sys.executable, os.path.join(HOOKS, "implement-dispatch-gate.py")], input=json.dumps(payload),
                           text=True, capture_output=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        # HOOK-CHANGE-TRIAGE hook-message-contract: implement-dispatch-gate.py no longer prints a user-only systemMessage beside a deny;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3, implement-dispatch-gate.py (deny is permissionDecisionReason only); action: test edited (assert none printed; the reason is shape-checked by the callers).
        self.assertNotIn("systemMessage", out)
        return out["hookSpecificOutput"]["permissionDecisionReason"]

    def test_shape_dispatch_denies(self):
        self.set_ledger(TID.ledger([(TID.B1, "pending"), (TID.B2, "pending")]))
        cases = {
            "multi-brief": ("WP-BRIEF: %s\nWP-BRIEF: %s\n" % (TID.B1, TID.B2), "implement", None),
            "brief-missing": ("WP-BRIEF: .laiath/tasks/t1/wp/WP9.md\n", "implement", None),
            "no-wp-brief": ("do stuff\n", "implement", None),
            "subtask-line": ("Check the thing.\n", "research", {"LAIATH_HEADLESS_GOAL": "1"}),
        }
        for rid, (prompt, agent, env) in cases.items():
            with self.subTest(rid=rid):
                text = self._fire(prompt, agent, env)
                check_shape(self, "implement-dispatch-gate", text)
                self.assertIn("(%s)" % rid, text.split("\n")[0])
        self.set_ledger(TID.ledger([(TID.B1, "pending")]))
        text = self._fire("WP-BRIEF: %s\n" % TID.B2)
        check_shape(self, "implement-dispatch-gate", text)
        self.assertIn("(brief-unregistered)", text.split("\n")[0])

    def test_shape_oversize_detail_moves_to_file(self):
        g = load("idg_shape", "implement-dispatch-gate.py")
        os.environ["CLAUDE_PROJECT_DIR"] = self.root
        self.addCleanup(os.environ.pop, "CLAUDE_PROJECT_DIR", None)
        saved = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "LAIATH_HOOK_DETAIL_INLINE", saved)
        big = "\n".join("fact %d: " % i + "x" * 80 for i in range(30))
        text = g._deny_text("demo-big", "a cause " + "y" * 400, "do the one thing.", big)
        check_shape(self, "implement-dispatch-gate", text)
        m = re.search(r"DETAIL: see (\S+)$", text)
        self.assertTrue(m, text)
        with open(os.path.join(self.root, m.group(1)), encoding="utf-8") as f:
            body = f.read()
        self.assertIn("fact 29", body)
        self.assertIn("Ledger:", body)  # every fact kept
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        inline = g._deny_text("demo-big", "a cause", "do the one thing.", big)
        self.assertIn("fact 29", inline)


class ImplementTestsGateShape(TIT.Base):
    def _block(self, prompt, msg, **kw):
        out = self.run_hook(prompt, msg, **kw)
        self.assertEqual(out["decision"], "block")
        # HOOK-CHANGE-TRIAGE hook-message-contract: implement-tests-gate.py no longer prints a user-only systemMessage beside a block
        # (implement-tests-gate.py:10 "The block prints no `systemMessage`"); failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
        # evidence: SID-009 M3; action: test edited (assert none printed; the reason text is shape-checked by the callers).
        self.assertNotIn("systemMessage", out)
        return out["reason"]

    def test_shape_wp_tests_and_no_record(self):
        task = os.path.join(self.root, ".laiath", "tasks", "t1")
        t = self._block(TIT.P, "done, V01 written")
        check_shape(self, "implement-tests-gate", t)
        self.assertIn("(wp-tests)", t.split("\n")[0])
        TIT.seed_pass(task)
        with open(os.path.join(task, "validation-pending.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"case": "V02", "outcome": "PASS", "timestamp": TIT.T_AFTER}) + "\n")
        t = self._block(TIT.P, "| V01 | a::b | cmd | PASS |",
                        records=[{"type": "user", "timestamp": TIT.T0, "message": {"content": "x"}}])
        check_shape(self, "implement-tests-gate", t)
        self.assertIn("(no-record)", t.split("\n")[0])

    def test_shape_brief_edited_and_ult_rows(self):
        brief = os.path.join(self.root, TIT.UBRIEF)
        os.makedirs(os.path.dirname(brief), exist_ok=True)
        with open(brief, "w", encoding="utf-8") as f:
            f.write(TIT.ULT_BRIEF)
        t = self._block(TIT.UP, "| U1 | a | c | PASS |")
        check_shape(self, "implement-tests-gate", t)
        self.assertIn("(ult-rows)", t.split("\n")[0])
        t = self._block(TIT.UP, "done", records=[TIT.edit_rec("Edit", "/abs/" + TIT.UBRIEF)])
        check_shape(self, "implement-tests-gate", t)
        self.assertIn("(brief-edited)", t.split("\n")[0])
        self.assertIn("STOP:", t)

    def test_shape_stage_rows(self):
        for rel, text in ((TIT.STAGE, TIT.STAGE_BRIEF),):
            p = os.path.join(self.root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
        t = self._block(TIT.stage_prompt(), "done", records=[TIT.bash("python build.py")])
        check_shape(self, "implement-tests-gate", t)
        self.assertIn("(stage-rows)", t.split("\n")[0])
        self.assertIn("DETAIL: table form:", t)

    def test_shape_run_denied(self):
        g = load("itg_shape", "implement-tests-gate.py")
        check_shape(self, "implement-tests-gate", g.RUN_DENY_REASON)
        self.assertIn("(run-denied)", g.RUN_DENY_REASON.split("\n")[0])
        self.assertIn("STOP:", g.RUN_DENY_REASON)


class AuditLoopEnforcerHasNoDenyText(unittest.TestCase):
    def test_no_block_decision_emitted(self):
        src = open(os.path.join(HOOKS, "audit-loop-enforcer.py"), encoding="utf-8").read()
        code = "\n".join(ln for ln in src.split("\n")[20:] if not ln.lstrip().startswith("#"))  # skip the module docstring
        self.assertNotRegex(code, r"""["']decision["']\s*:\s*["'](block|deny)["']""")
        self.assertNotIn("permissionDecision", code)


if __name__ == "__main__":
    unittest.main(verbosity=1)
