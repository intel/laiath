#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`nopause_state` takes the user text from the transcript tail first (`last_real_user_text`) and falls back to the
newest typed row of THIS session's entries file (`register_user_text`) only when the tail holds none. Cases cover the tail-first decision matrix, the
accessor, its fail-open paths, session age, a big file and the summary lint. Every case builds a scratch base; no process loops; the one hook run (the summary lint case) is a single subprocess.
Run with: python3 .claude/hooks/tests/run_tests.py --hook test_nopause_register_user_text.py
"""
from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "option_pipeline")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _testkit_option_pipeline import LIB, TB, HookRunner  # noqa

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SID = "sess-nopause"
CLOSING = "The fix is applied and the tests pass."
PAUSE = "pause here and wait for my review"
OPEN_P0 = [{"v": 1, "op": "add", "ts": 1, "id": "X1", "text": "run the second pass", "prio": "P0"}]


def prow(text, ts, **kw):
    r = {"v": 1, "op": "prompt", "pid": "P%d-x" % int(ts * 1000), "ts": ts, "session": SID, "auto": False, "text": text}
    r.update(kw)
    return r


def triage(pid, ts):
    return {"v": 1, "op": "triage", "ts": ts, "pid": pid, "entry": "X1"}


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def build(base, task_rows=OPEN_P0, session_rows=None, sid=SID):
    os.makedirs(os.path.join(base, ".laiath", "scripts"), exist_ok=True)
    shutil.copy(os.path.join(REPO, ".laiath", "scripts", "entries.py"), os.path.join(base, ".laiath", "scripts", "entries.py"))
    tdir = os.path.join(base, ".laiath", "tasks", "t")
    os.makedirs(tdir, exist_ok=True)
    with open(os.path.join(base, ".laiath", ".current-task"), "w") as fh:
        fh.write("/".join((".laiath", "tasks", "t")))
    if task_rows is not None:
        write_rows(os.path.join(tdir, "entries.jsonl"), task_rows)
    sf = os.path.join(base, ".laiath", ".entries", sid + ".jsonl")
    if session_rows is not None:
        write_rows(sf, session_rows)
    return sf


def tail(user=None):
    es = []
    if user is not None:
        es.append(TB._entry("user", user, 1))
    es.append(TB._entry("assistant", [{"type": "text", "text": CLOSING}], 2))
    return es


class RegisterUserTextTests(unittest.TestCase):
    def mk(self, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        sf = build(tmp.name, **kw)
        return tmp.name, sf

    def test_tail_decides_matrix(self):
        # (tail user text, newest row text, expect held)
        cases = [
            ("tail-pause", PAUSE, "continue", False),         # tail pause wins over a plain row
            ("tail-plain", "continue", "why did it fire?", True),   # tail plain wins over a question row
            ("tail-question", "why did it fire?", "continue", False),  # tail question wins over a plain row
            ("row-plain", None, "continue", True),            # no tail text: the row decides, open P0, no live id
            ("row-question", None, "why did it fire?", False),
            ("row-pause", None, PAUSE, False),
        ]
        for name, tail_text, row_text, held in cases:
            with self.subTest(name=name):
                base, _ = self.mk(session_rows=[prow(row_text, 5.0)])
                r = LIB.nopause_state(CLOSING, tail(tail_text), base, SID)
                # HOOK-CHANGE-TRIAGE hook-message-contract: _option_pipeline.py nopause_state gained a fallback to register_user_text when the transcript tail holds no typed text;
                # failure was "no test pinned which source decides when the tail text and the session row disagree"; verdict: BOTH;
                # evidence: _option_pipeline.py nopause_state reads last_real_user_text first and register_user_text only when it is empty, and this matrix (tail wins, row decides only on no tail) asserts that order; action: hook changed and test added.
                self.assertEqual(r is not None, held, (name, r, LIB._NOPAUSE_WHY))
        # a tail-present closing decides identically with and without a session file
        for user in ("continue", PAUSE, "why?"):
            with self.subTest(tail_present=user):
                b1, _ = self.mk(task_rows=OPEN_P0, session_rows=None)
                row = prow("something else", 5.0)
                b2, _ = self.mk(task_rows=OPEN_P0, session_rows=[row, triage(row["pid"], 6.0)])
                self.assertEqual(LIB.nopause_state(CLOSING, tail(user), b1, SID), LIB.nopause_state(CLOSING, tail(user), b2, SID))

    def test_accessor(self):
        base, _ = self.mk(session_rows=[prow("older typed", 1), prow("newer typed", 2)])
        write_rows(os.path.join(base, ".laiath", "tasks", "t", "entries.jsonl"), OPEN_P0 + [prow("task-file prompt", 3)])
        # HOOK-CHANGE-TRIAGE hook-message-contract: register_user_text is a new accessor in _option_pipeline.py that reads this session's entries file, not the task file;
        # failure was "no test pinned newest-row selection, the auto/system-reminder/prefix skips or the corrupt-line skip";  verdict: BOTH;
        # evidence: register_user_text in _option_pipeline.py returns the newest typed row of the session file and skips auto, stripped-empty and prefix-class rows; each assertion below is one of those branches; action: hook changed and test added.
        self.assertEqual(LIB.register_user_text(base, SID), "newer typed")            # session row ts 2, not the task-file ts 3
        write_rows(os.path.join(base, ".laiath", ".entries", SID + ".jsonl"),
                   [prow("typed one", 1), prow("auto one", 2, auto=True)])
        self.assertEqual(LIB.register_user_text(base, SID), "typed one")              # auto skipped
        write_rows(os.path.join(base, ".laiath", ".entries", SID + ".jsonl"),
                   [prow("typed one", 1), prow("<system-reminder>what is this?</system-reminder>", 2)])
        self.assertEqual(LIB.register_user_text(base, SID), "typed one")              # block stripped, empty row skipped, no "?" leaks
        write_rows(os.path.join(base, ".laiath", ".entries", SID + ".jsonl"),
                   # HOOK-CHANGE-TRIAGE hook-message-contract: register_user_text skips rows that match _NOT_TYPED_RE (hook feedback text) and tolerates a corrupt JSON line;
                   # failure was "no test showed a prefix-class row or a half-written line cannot become the user text";  verdict: BOTH;
                   # evidence: register_user_text in _option_pipeline.py continues past _NOT_TYPED_RE matches and past ValueError from json.loads, so the older "typed one" row stands; action: hook changed and test added.
                   [prow("typed one", 1), prow("Stop hook feedback: x", 2)])
        self.assertEqual(LIB.register_user_text(base, SID), "typed one")              # prefix-class row skipped
        # corrupt line is skipped
        with open(os.path.join(base, ".laiath", ".entries", SID + ".jsonl"), "a") as fh:
            fh.write("{not json\n")
        self.assertEqual(LIB.register_user_text(base, SID), "typed one")
        # positive control: the same text without the reminder wrapper does keep its question mark
        write_rows(os.path.join(base, ".laiath", ".entries", SID + ".jsonl"), [prow("what is this?", 1)])
        self.assertEqual(LIB.register_user_text(base, SID), "what is this?")

    def test_none_paths(self):
        base, sf = self.mk(session_rows=[prow("typed one", 1), prow("big " * 10, 2, trunc=True, tail="x")])
        # HOOK-CHANGE-TRIAGE hook-message-contract: register_user_text returns None and sets _NOPAUSE_WHY instead of guessing when the newest qualifying row is truncated or the session has no file;
        # failure was "no test pinned the fail-open None paths or that other sessions' files are never opened";  verdict: BOTH;
        # evidence: _option_pipeline.py sets _NOPAUSE_WHY to row-truncated / no-session-file on those paths (SID-009 M4: fail open silently), and the spy on builtins.open asserts the other session file is not read; action: hook changed and test added.
        self.assertIsNone(LIB.register_user_text(base, SID))                           # newest qualifying row truncated: doubt is free
        self.assertEqual(LIB._NOPAUSE_WHY, "row-truncated")
        base, sf = self.mk(session_rows=[prow("typed one", 1)])
        other = os.path.join(base, ".laiath", ".entries", "other-sess.jsonl")
        write_rows(other, [prow("other typed", 9)])
        opened = []
        real_open = builtins.open

        def spy(f, *a, **k):
            opened.append(str(f))
            return real_open(f, *a, **k)

        # HOOK-CHANGE-TRIAGE hook-message-contract: register_user_text returns None for an empty or unknown session id and opens only that session's own file;
        # failure was "no test showed a missing session id could not fall back to another session's typed text";  verdict: BOTH;
        # evidence: _session_file in _option_pipeline.py returns None for an empty id and register_user_text's docstring says only that file is opened; the spy list below must hold no session path; action: hook changed and test added.
        with mock.patch("builtins.open", spy):
            self.assertIsNone(LIB.register_user_text(base, ""))
            self.assertIsNone(LIB.register_user_text(base, "no-such-sess"))
            self.assertIsNone(LIB.nopause_state(CLOSING, tail(None), base, "no-such-sess"))
        self.assertFalse([p for p in opened if p.endswith("other-sess.jsonl") or p.endswith(SID + ".jsonl")], opened)

    def test_session_age_does_not_change_outcome(self):
        outs = []
        for hours in (23, 30):
            base, sf = self.mk(session_rows=[prow("continue", 5.0)])
            t = time.time() - hours * 3600
            os.utime(sf, (t, t))
            self.assertEqual(LIB.register_user_text(base, SID), "continue")
            outs.append(LIB.nopause_state(CLOSING, tail(None), base, SID) is not None)
        self.assertEqual(outs, [True, True])

    def test_big_file_bounded_and_one_load(self):
        base, sf = self.mk(session_rows=None)
        pad = "x" * 200
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. Was: open(sf, "w") right after mk(session_rows=None), which never creates `.laiath/.entries/`
        # (only write_rows makes it), so the case died with FileNotFoundError before reaching the hook. Now: create the parent dir first.
        os.makedirs(os.path.dirname(sf), exist_ok=True)
        with open(sf, "w", encoding="utf-8") as fh:
            for i in range(22000):                            # about 4.6 MB, above the 4 MiB read bound
                fh.write(json.dumps(prow("filler %d %s" % (i, pad), 1 + i * 0.001)) + "\n")
            fh.write(json.dumps(prow("continue", 100.0)) + "\n")
        self.assertGreater(os.path.getsize(sf), 4 * 1024 * 1024)
        LIB._ENTRIES_MEMO.clear()
        loads = []
        import importlib.machinery as im
        orig = im.SourceFileLoader.exec_module

        def counting(self, module):
            if getattr(module, "__name__", "") == "_entries_stop_register":
                loads.append(1)
            return orig(self, module)

        t0 = time.time()
        with mock.patch.object(im.SourceFileLoader, "exec_module", counting):
            r = LIB.nopause_state(CLOSING, tail(None), base, SID)
            LIB.register_open_state(base, SID)
        # HOOK-CHANGE-TRIAGE hook-message-contract: register_user_text reads at most the last 4 MiB of the entries file and loads entries.py once per process via _ENTRIES_MEMO;
        # failure was "no test bounded the time or the module loads on a file above the read bound";  verdict: BOTH;
        # evidence: the hook-side bound is the 4 MiB read limit in _option_pipeline.py register_user_text, and the assertions here pin one _entries_stop_register load and a 3 s wall bound; action: hook changed and test added.
        self.assertLess(time.time() - t0, 3.0)
        self.assertIsNotNone(r)
        self.assertEqual(len(loads), 1, loads)

    def test_summary_lint_and_silence(self):
        base, _ = self.mk(session_rows=[prow("continue", 5.0)])
        r = LIB.nopause_state(CLOSING, tail(None), base, SID)
        self.assertIsNotNone(r)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the nopause_state summary became a single line of at most 300 B naming the open entry;
        # failure was "no test pinned the summary lint, the M1 shape of the full Stop block or the silence of every fail-open path";  verdict: BOTH;
        # evidence: SID-009 M1 (NEXT on line 2, 400 B lines, 1300 B first text) and M4 (no stdout or stderr on a fail-open path, reason kept in _NOPAUSE_WHY) are what the assertions through the end of this test check; action: hook changed and test added.
        self.assertNotIn("\n", r["summary"])
        self.assertLessEqual(len(r["summary"].encode("utf-8")), 300)
        self.assertIn("X1 P0", r["summary"])
        # the full hook text (M1 shape: line 2 NEXT, lines <= 400 B, first text <= 1300 B)
        hr = HookRunner(base)
        tr = hr.transcript([TB._entry("assistant", [{"type": "text", "text": CLOSING}], 2)])
        payload = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": tr, "stop_hook_active": False,
                   "last_assistant_message": CLOSING, "background_tasks": []}
        _rc, out, _err = hr.run(payload, headless=False)
        # HOOK-CHANGE-TRIAGE hook-message-contract: the nopause Stop block built from nopause_state is now run end to end through the hook in one subprocess;
        # failure was "the block reason had no pinned line-2 NEXT, 400 B line cap or 1300 B first-text cap";  verdict: BOTH;
        # evidence: SID-009 M1 (line 2 starts NEXT:) and M2 (400 B per line, 1300 B first text) in hook-script-programming-standard.md section 8; action: hook changed and test added.
        self.assertEqual((out or {}).get("decision"), "block", out)
        lines = out["reason"].split("\n")
        self.assertTrue(lines[1].startswith("NEXT:"), lines[:2])
        self.assertTrue(all(len(ln.encode("utf-8")) <= 400 for ln in lines), [len(ln) for ln in lines])
        self.assertLessEqual(len(out["reason"].encode("utf-8")), 1300)
        # silence on every fail-open path (M4): no stdout, no stderr, reason kept in _NOPAUSE_WHY
        # HOOK-CHANGE-TRIAGE hook-message-contract: every fail-open path of nopause_state and register_user_text now ends in None with the reason kept in _NOPAUSE_WHY;
        # failure was "no test showed these paths print nothing to stdout or stderr";  verdict: BOTH;
        # evidence: SID-009 M4 (silent pass on every path, skips included) and the _NOPAUSE_WHY comment in _option_pipeline.py (never printed); action: hook changed and test added.
        for name in ("no session file", "no typed row", "trunc row"):
            with self.subTest(name=name):
                b = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, b, True)
                build(b, session_rows=None if name == "no session file" else [prow("x", 1, auto=(name == "no typed row"), **({"trunc": True} if name == "trunc row" else {}))])
                out_b, err_b = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_b), contextlib.redirect_stderr(err_b):
                    res = LIB.nopause_state(CLOSING, tail(None), b, SID)
                self.assertIsNone(res)
                self.assertEqual((out_b.getvalue(), err_b.getvalue()), ("", ""))
                self.assertNotEqual(LIB._NOPAUSE_WHY, "")
        # no open work: also silent and None
        b = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, b, True)
        # HOOK-CHANGE-TRIAGE hook-message-contract: nopause_state returns None with _NOPAUSE_WHY no-open-work when the ledger holds no open entry;
        # failure was "no test showed a typed 'continue' with nothing open is not held";  verdict: BOTH;
        # evidence: nopause_state in _option_pipeline.py returns None when open_work_state is empty (SID-009 M4: silent); the assertion on the next line pins it; action: hook changed and test added.
        build(b, task_rows=None, session_rows=[])
        self.assertIsNone(LIB.nopause_state(CLOSING, tail("continue"), b, SID))


class LastParagraphOnlyTests(unittest.TestCase):
    """GAP-50p: the `?` and live-id checks read the last paragraph only."""

    def _held(self, closing):
        with tempfile.TemporaryDirectory() as b:
            build(b, session_rows=[prow("continue", 5.0)])
            return LIB.nopause_state(closing, tail("continue"), b, SID) is not None

    def test_p1_50p_sha_tier_label_and_question_in_earlier_paragraph_do_not_excuse(self):
        self.assertTrue(self._held("Committed 0123456789abcdef0123456789abcdef01234567.\n\nThe fix is applied."))
        self.assertTrue(self._held("Was it a T1 choice? The user already answered.\n\nThe fix is applied; T2 stays open."))

    def test_p1_50p_last_paragraph_question_or_live_id_still_excuses(self):
        self.assertFalse(self._held("The fix is applied.\n\nWhat next?"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: nopause_state no longer exempts a bare `t<n>` label or a bare d- id;
        # failure was "Waiting on t4 / Recorded as d-pick-model with open work returned None (not held)"; verdict: BOTH;
        # evidence: stop-gate-source-audit.md R-F4 (nothing live and no escalation record stood behind either token); action: the two closings below now assert held,
        # a d- id with its escalation question is exempt through prose_in_scope, a live agent id through live_and_dead.
        self.assertTrue(self._held("The fix is applied.\n\nWaiting on t4 to finish."))
        self.assertTrue(self._held("Applied.\n\nRecorded as d-pick-model."))


if __name__ == "__main__":
    unittest.main()
