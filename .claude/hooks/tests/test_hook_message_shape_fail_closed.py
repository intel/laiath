# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shape test of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009) for the fail-closed paths:
the fail-closed deny of `_hook_errors.py` (and the two closed paths of protected-path-gate and plan-write-gate that bypass it),
the STOP line of the option-pipeline-dispatch, implement-tests-gate and option-pipeline Stop messages that lacked one, and the
debug-capture-gate size rule for a single cause. Every check measures real bytes of the real message."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = Path(HERE).parent
sys.path.insert(0, HERE)

import test_capture_first_signals as TCF  # noqa: E402
import test_implement_tests_gate as TIT  # noqa: E402
from _hookharness import HOOKS_DIR, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

FIRST_MAX, LINE_MAX = 1300, 400
DASH = "—"


def check_contract(tc, hook, text, verdict="denied", rid=r"[\w+.>-]+", stop=True):
    """Verdict line with reason id, NEXT on line 2, STOP present, first message and every line inside the limits."""
    lines = text.split("\n")
    tc.assertRegex(lines[0], r"^%s: %s( again)? \(%s\) %s \S" % (re.escape(hook), verdict, rid, DASH), lines[0])
    tc.assertTrue(lines[1].startswith("NEXT: "), lines[:2])
    if stop:
        tc.assertTrue(any(ln.startswith("STOP: ") for ln in lines[2:]), text)
    n = len(text.encode("utf-8"))
    tc.assertLessEqual(n, FIRST_MAX, "%d bytes" % n)
    tc.assertTrue(all(len(ln.encode("utf-8")) <= LINE_MAX for ln in lines), [len(ln.encode("utf-8")) for ln in lines])
    return n


def _load_helper():
    spec = importlib.util.spec_from_file_location("_hook_errors_5a", HOOKS / "_hook_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _catch(msg):
    try:
        raise RuntimeError(msg)
    except RuntimeError as e:
        return e


def _env(repo, fault=None):
    env = os.environ.copy()
    for k in ("PYTEST_CURRENT_TEST", "LAIATH_HOOK_ERROR_LOG", "LAIATH_HOOK_FAULT"):
        env.pop(k, None)
    env["CLAUDE_PROJECT_DIR"] = str(repo)
    env["PYTHONIOENCODING"] = "utf-8"
    if fault:
        env["LAIATH_HOOK_FAULT"] = fault
    return env


def _run_hook(hooks_dir, name, payload, env, cwd):
    return subprocess.run([sys.executable, str(Path(hooks_dir) / (name + ".py"))], input=json.dumps(payload), text=True,
                          capture_output=True, env=env, cwd=str(cwd), timeout=60)


def _reason(stdout):
    out = json.loads(stdout)
    hso = out["hookSpecificOutput"]
    assert hso["permissionDecision"] == "deny", stdout
    return hso["permissionDecisionReason"], out.get("systemMessage", "")


class ClosedHookErrorText(unittest.TestCase):
    """R1-census-20: the closed-mode text of `_hook_errors._text` and `hook_error`."""

    def _closed(self, msg, count_runs=1, log=None):
        h = _load_helper()
        tmp = tempfile.mkdtemp()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = log or os.path.join(tmp, "e.jsonl")
        try:
            for _ in range(count_runs):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                    h.hook_error("hk", _catch(msg), {"hook_event_name": "PreToolUse", "tool_name": "Write"}, "closed")
            return _reason(buf.getvalue())
        finally:
            os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)

    def test_shape_and_sizes_short_and_long_exception(self):
        for msg in ("m", "line one\nline two\t" + "x" * 3000, "é中" * 900):
            reason, system = self._closed(msg)
            n = check_contract(self, "hk", reason, rid="hook-error")
            lines = reason.split("\n")
            self.assertTrue(lines[3].startswith("DETAIL: "), lines)
            self.assertIn("denied to be safe", lines[0])
            self.assertIn("HOOK-ERROR hk RuntimeError", reason)          # the visible signal tests and users search for
            self.assertIn("dispatches debug", lines[1])                    # recovery is in the field Claude reads
            self.assertNotIn("dispatches debug", system)
            self.assertLessEqual(len(system.encode("utf-8")), 200, system)
            self.assertTrue(system.startswith("hk: denied (hook-error) "), system)
            print("fail-closed shape: closed hook_error bytes=%d msg_len=%d" % (n, len(msg)))

    def test_repeat_form_and_record_failed(self):
        reason, _ = self._closed("again", count_runs=3)
        check_contract(self, "hk", reason, rid="hook-error")
        self.assertIn("HOOK-ERROR-REPEATED hk", reason)
        self.assertIn("n=3", reason)
        bad_log = tempfile.mkdtemp()                                        # a directory: the record cannot be written
        reason, system = self._closed("m", log=bad_log)
        check_contract(self, "hk", reason, rid="hook-error")
        self.assertIn("record-failed:", reason.split("\n")[3])

    def test_handback_still_recognises_the_closed_deny(self):
        import _handback
        h = _load_helper()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(tempfile.mkdtemp(), "e.jsonl")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
                h.hook_error("hk", _catch("m"), {"hook_event_name": "PreToolUse"}, "closed")
        finally:
            os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
        reason, _ = _reason(buf.getvalue())
        tr = os.path.join(tempfile.mkdtemp(), "t.jsonl")
        with open(tr, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": "u", "is_error": True, "content": reason}]}}) + "\n")
        self.assertTrue(_handback.scan(tr)[1])


class ClosedPathsOfTwoHooks(unittest.TestCase):
    """R1-census-5 and 21: plan-write-gate and protected-path-gate, fault (hook_error) and helper-import paths, run as processes."""

    PWG = "protected-path-gate"
    PLAN = "plan-write-gate"
    PWG_PAYLOAD = {"hook_event_name": "PreToolUse", "tool_name": "Write", "agent_type": "debug",
                   "tool_input": {"file_path": ".laiath/tasks/t/hook-errors.jsonl"}}
    PLAN_PAYLOAD = {"hook_event_name": "PreToolUse", "tool_name": "Write", "agent_type": "plan",
                    "tool_input": {"file_path": ".laiath/tasks/t/plan.md"}}

    def _run(self, hook, payload, mode):
        repo = Path(tempfile.mkdtemp())
        task = repo / ".laiath" / "tasks" / "t"
        task.mkdir(parents=True)
        (repo / ".laiath" / ".current-task").write_text(".laiath/tasks/t", encoding="utf-8")
        env = _env(repo, fault=hook if mode == "fault" else None)
        env["LAIATH_HOOK_ERROR_LOG"] = str(repo / "e.jsonl")
        hooks_dir = HOOKS
        if mode == "import":
            hooks_dir = repo / "hooks"
            hooks_dir.mkdir()
            (hooks_dir / (hook + ".py")).write_text((HOOKS / (hook + ".py")).read_text(encoding="utf-8"), encoding="utf-8")
            (hooks_dir / "_hook_errors.py").write_text("def broken(:\n" + "# " + "e" * 600 + "\n", encoding="utf-8")
        r = _run_hook(hooks_dir, hook, payload, env, repo)
        self.assertEqual(r.returncode, 0, r.stderr[-300:])
        return r.stdout

    def test_closed_denies_follow_the_contract(self):
        for hook, payload in ((self.PWG, self.PWG_PAYLOAD), (self.PLAN, self.PLAN_PAYLOAD)):
            for mode in ("fault", "import"):
                with self.subTest(hook=hook, mode=mode):
                    reason, _system = _reason(self._run(hook, payload, mode))
                    rid = "hook-error" if mode == "fault" else ("helper-import" if hook == self.PWG else "import-failed")
                    n = check_contract(self, hook, reason, rid=rid)
                    self.assertIn("denied to be safe", reason)
                    self.assertIn("HOOK-ERROR " + hook, reason)
                    self.assertIn("debug", reason.split("\n")[1])
                    print("fail-closed shape: closed %s/%s bytes=%d" % (hook, mode, n))


class DispatchStop(unittest.TestCase):
    """R1-census-17: scout-mode-line and reviewer-direction-line carry a STOP line."""

    def test_stop_on_every_reason(self):
        m = load_hook("option-pipeline-dispatch.py")
        cases = {
            "subagent-dispatch": m.violation({"tool_input": {"subagent_type": "option-scout", "prompt": "MODE: T1"}, "agent_id": "a"}),
            "scout-mode-line": m.violation({"tool_input": {"subagent_type": "option-scout", "prompt": "x" * 500}}),
            "reviewer-direction-line": m.violation({"tool_input": {"subagent_type": "option-reviewer", "prompt": "review"}}),
        }
        for rid, text in cases.items():
            with self.subTest(rid=rid):
                check_contract(self, "option-pipeline-dispatch", text, rid=re.escape(rid))
                self.assertEqual(sum(1 for ln in text.split("\n") if ln.startswith("STOP: ")), 1)
        self.assertEqual(len(set(cases.values())), 3)


class ImplementTestsGateStop(TIT.Base):
    """R1-census-3 and 30: stage-rows, ult-rows, no-record and wp-tests carry STOP and stay inside the byte limits."""

    def _block(self, prompt, msg, **kw):
        out = self.run_hook(prompt, msg, **kw)
        self.assertEqual(out["decision"], "block")
        return out["reason"]

    def test_wp_tests_and_no_record(self):
        task = os.path.join(self.root, ".laiath", "tasks", "t1")
        t = self._block(TIT.P, "done, V01 written")
        self.assertIn("(wp-tests)", t.split("\n")[0])
        check_contract(self, "implement-tests-gate", t, verdict="blocked")
        TIT.seed_pass(task)
        with open(os.path.join(task, "validation-pending.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"case": "V02", "outcome": "PASS", "timestamp": TIT.T_AFTER}) + "\n")
        t = self._block(TIT.P, "| V01 | a::b | cmd | PASS |",
                        records=[{"type": "user", "timestamp": TIT.T0, "message": {"content": "x"}}])
        self.assertIn("(no-record)", t.split("\n")[0])
        check_contract(self, "implement-tests-gate", t, verdict="blocked")

    def test_ult_rows(self):
        brief = os.path.join(self.root, TIT.UBRIEF)
        os.makedirs(os.path.dirname(brief), exist_ok=True)
        with open(brief, "w", encoding="utf-8") as f:
            f.write(TIT.ULT_BRIEF)
        t = self._block(TIT.UP, "| U1 | a | c | PASS |")
        self.assertIn("(ult-rows)", t.split("\n")[0])
        check_contract(self, "implement-tests-gate", t, verdict="blocked")

    def test_stage_rows(self):
        p = os.path.join(self.root, TIT.STAGE)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(TIT.STAGE_BRIEF)
        t = self._block(TIT.stage_prompt(), "done", records=[TIT.bash("python build.py")])
        self.assertIn("(stage-rows)", t.split("\n")[0])
        check_contract(self, "implement-tests-gate", t, verdict="blocked")

    def test_dynamic_lists_stay_inside_the_limits(self):
        g = load_hook("implement-tests-gate.py")
        rows = ["  U%d | %s" % (i, "python tool.py --case %d " % i + "z" * 150) for i in range(40)]
        text = g._msg("blocked", "stage-rows", "the report leaves 40 stage ULT row(s) unaccounted for: " + ", ".join("V%d" % i for i in range(300)),
                      "run each command below, then report every key. " + "n" * 600,
                      ["table form: | key | command | result |", "unaccounted rows (key | command):"] + rows, "do not repeat the report unchanged.")
        n = check_contract(self, "implement-tests-gate", text, verdict="blocked", rid="stage-rows")
        self.assertIn("more line(s) cut", text)
        print("fail-closed shape: implement-tests-gate over-long list bytes=%d" % n)
        small = g._msg("blocked", "x", "w", "n", ["d1", "d2"], "s")
        self.assertEqual(small, "implement-tests-gate: blocked (x) %s w\nNEXT: n\nDETAIL: d1\nDETAIL: d2\nSTOP: s" % DASH)


class OptionPipelineStopRules(unittest.TestCase):
    """R1-census-19 and 30: every Stop check code (V3, V4, S3b in the file, no-file and inline forms; S5) carries STOP."""

    VIOLATIONS = {
        "V3": {"code": "V3", "errors": ["e1", "e2"], "key": "k1"},
        "V4": {"code": "V4", "errors": ["e1"], "key": "k1", "detail": (9, 3), "files": ["a", "b"]},
        "S3b": {"code": "S3b", "tools": 30, "subret": 4},
        "S3b-incomplete": {"code": "S3b", "incomplete": True, "records": 9, "units": 19, "prose": 8, "choices": 15, "need": 10},
        "S5": {"code": "S5", "sentence": "Tell me when to continue", "key": "k1"},
    }

    def _texts(self, inline):
        lib = load_hook("_option_pipeline.py")
        old = os.environ.get("LAIATH_HOOK_DETAIL_INLINE")
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1" if inline else "0"
        try:
            for name, v in self.VIOLATIONS.items():
                yield name, lib.stop_reason(v)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
            else:
                os.environ["LAIATH_HOOK_DETAIL_INLINE"] = old

    def test_stop_line_and_size_in_file_and_inline_forms(self):
        for inline in (False, True):
            for name, t in self._texts(inline):
                with self.subTest(code=name, inline=inline):
                    lines = t.split("\n")
                    # HOOK-CHANGE-TRIAGE 2026-11-30 stop block head names the hook: _option_pipeline.py head string;
                    # failure was "Option pipeline: blocked (Stop check (V3|V4|S3b|S5)) %s "; verdict: TEST-WRONG;
                    # evidence: SID-009 M1 (the verdict line starts with the hook name); action: test edited.
                    # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
                    self.assertRegex(lines[0], r"^stop-gate: blocked \(Stop check (V3|V4|S3b|S5)\) %s " % DASH)
                    self.assertTrue(lines[1].startswith("NEXT: "))
                    self.assertEqual(sum(1 for ln in lines if ln.startswith("STOP: ")), 1, t)
                    self.assertLessEqual(len(t.encode("utf-8")), FIRST_MAX, len(t.encode("utf-8")))
                    print("fail-closed shape: stop_reason %s inline=%s bytes=%d" % (name, inline, len(t.encode("utf-8"))))


class DebugCaptureSingleCause(TCF.TestMomentGate):
    """R1-census-32: a single-cause capture-first message over 1300 bytes (or with a line over 400 bytes) moves its DETAIL to the detail file."""

    def test_single_cause_capture_first_fits_the_limit(self):
        saved = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)           # the harness pins inline; the file mode is under test
        if saved is not None:
            self.addCleanup(os.environ.__setitem__, "LAIATH_HOOK_DETAIL_INLINE", saved)
        self._log(TCF.TIMEOUT_LINE)
        recs = [TCF.tdg.READ_LIVENESS, TCF.tdg.EDIT, TCF.tdg.handback("fix")]
        cf = TCF.DISPATCH + "\nLog tail:\n  " + TCF.TIMEOUT_LINE
        out = self.hook(recs, prompt=cf)
        text = out["reason"]
        n = check_contract(self, "debug-capture-gate", text, verdict="blocked", rid="CAPTURE-FIRST")
        print("fail-closed shape: debug-capture-gate single cause bytes=%d" % n)
        m = re.search(r"DETAIL: see (\S+)$", text)
        if m:                                                                # moved: the file exists and holds the detail
            with open(os.path.join(self.root, m.group(1)), encoding="utf-8") as f:
                self.assertIn("CAPTURE-FIRST-UNMET", f.read())
        self.assertTrue(m, "the 432-byte DETAIL line must move to the file (no line over 400 bytes)")
        os.environ["LAIATH_HOOK_DETAIL_INLINE"] = "1"
        try:
            full = self.hook(recs, prompt=cf)["reason"]
        finally:
            os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        print("fail-closed shape: debug-capture-gate single cause inline bytes=%d" % len(full.encode("utf-8")))
        self.assertLess(n, len(full.encode("utf-8")))

    def test_compose_single_cause_over_budget_moves_detail(self):
        g = load_hook("debug-capture-gate.py")
        saved = os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        root = tempfile.mkdtemp()
        old_root = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["CLAUDE_PROJECT_DIR"] = root
        try:
            cases = {"long-total": ["d" * 300] * 5,                 # five lines under 400 B, 1500 B together
                     "long-line": ["l" * 450],                       # one line over 400 B, total under 1300 B
                     "fits": ["short detail"]}
            for name, details in cases.items():
                part = g._part("CAPTURE-FIRST", "what failed.", "do the one action.", details, "stop rule.")
                text = g._compose([part])
                n = check_contract(self, "debug-capture-gate", text, verdict="blocked", rid="CAPTURE-FIRST")
                moved = "DETAIL: see " in text
                self.assertEqual(moved, name != "fits", (name, text))
                print("fail-closed shape: debug-capture-gate _compose %s bytes=%d moved=%s" % (name, n, moved))
                if moved:
                    path = os.path.join(root, text.split("DETAIL: see ")[1].strip())
                    with open(path, encoding="utf-8") as f:
                        self.assertIn(details[0], f.read())
        finally:
            if saved is not None:
                os.environ["LAIATH_HOOK_DETAIL_INLINE"] = saved
            if old_root is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = old_root


for _n in [n for n in dir(TCF.TestMomentGate) if n.startswith("test_")]:
    setattr(DebugCaptureSingleCause, _n, None)

