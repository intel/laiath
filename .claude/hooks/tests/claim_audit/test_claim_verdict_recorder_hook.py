#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-verdict-recorder.py as the harness runs it (`python -I -S`, SubagentStop payload on stdin, exit 0): the rows reaching the
ledger, stdout empty on every path (a SubagentStop `additionalContext` would loop the agent; only the `hook_error`
systemMessage may appear, on the fail-open branch), the report read only through `_handback`, the model and the prompt read
from the head of the reviewer transcript, fail open on a crash, a lock timeout, a kill and an unreadable source.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_verdict_recorder_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_verdict_recorder_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import fcntl
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, _patched_env, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _handback as HB  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-verdict-recorder.py")
OWNER = "s1:main"
FINDING = "### Finding\nscope: core\nimpact: part\ncost: M\ndetail: the cache is not bounded at a.py:3\n"


def section(cid="c1", verdict="CONFIRM"):
    return (f"### Claim ID: {cid}\n\n### Verdict\n{verdict}\n\n### Reasoning\nbecause store.py:12 says so\n"
            + (FINDING if verdict != "CONFIRM" else ""))


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.sub = os.path.join(self.root, "projects", "p", "s1", "subagents")
        os.makedirs(self.sub)

    def pending(self, cid="c1"):
        t = time.time() - 20
        L.append(self.root, "s1", "declared", cid, OWNER, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"],
                                                          "claim_kind": "other", "label": cid}, at=t)
        L.append(self.root, "s1", "dispatched", cid, OWNER, {"round": 1}, at=t + 1)

    def prompt(self, ids=("c1",), rnd=1):
        f = F.fold(L.read_rows(self.root, "s1")[0], time.time())
        return R.reviewer_prompt([f.dossier(c) for c in ids], rnd)

    def transcript(self, agent="a1", prompt=None, report=None, model="claude-opus-4", tools=None):
        recs = [{"type": "user", "message": {"role": "user", "content": prompt}},
                {"type": "assistant", "message": {"role": "assistant", "model": model, "content": [{"type": "text", "text": "ok"}]}}]
        if report is not None:
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": model, "content": [
                {"type": "tool_use", "name": "SubagentHandback", "input": {"message": report}}]}})
        if tools is not None:                          # the tool list CC writes before the first request
            recs.insert(1, {"type": "api-request-shape", "shape": {"tools": [{"name": n} for n in tools]}})
        path = os.path.join(self.sub, f"agent-{agent}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        return path

    def payload(self, **kw):
        p = {"session_id": "s1", "hook_event_name": "SubagentStop", "agent_type": "claim-reviewer", "agent_id": "a1",
             "cwd": self.root, "stop_hook_active": False}
        p.update(kw)
        return p

    def fault_recs(self, frag=None, mode="open"):
        """The `claim-verdict-recorder` records of the fault log under the test root (the proof the fault happened, now that open mode prints nothing)."""
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == "claim-verdict-recorder" and r["mode"] == mode and (frag is None or frag in r["msg"] or frag in r["exc_type"])]

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(extra or {})
        return e

    def run_hook(self, payload, env=None, raw=None):
        t = time.time()
        r = subprocess.run([sys.executable, "-I", "-S", HOOK],
                           input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=self.env(env), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        self.assertLess(time.time() - t, 15)
        out = r.stdout.decode()
        if out:                                         # the only legal stdout: one systemMessage-only JSON line
            obj = json.loads(out)
            self.assertEqual(list(obj), ["systemMessage"], out)
            self.assertIn("HOOK-ERROR", obj["systemMessage"])
        return out

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def raw(self):
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            return f.read()


class TestRecorderHook(HookCase):
    def test_confirm_with_a_transcript_writes_a_credited_verdict_with_the_model_and_prints_nothing(self):
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=section())
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp)), "")
        rows = self.rows()
        self.assertEqual([r["kind"] for r in rows], ["declared", "dispatched", "verdict"])
        d = rows[-1]["data"]
        self.assertEqual((d["verdict"], d["prompt_ok"], d["seat"], d["model"], d["round"], d["revision"]),
                         ("CONFIRM", True, "a1", "claude-opus-4", 1, 1))
        self.assertEqual(rows[-1]["v"], 2)

    def test_two_confirms_close_the_round_through_the_real_ledger(self):
        self.pending()
        for agent in ("a1", "a2"):
            tp = self.transcript(agent, prompt=self.prompt(), report=section())
            self.assertEqual(self.run_hook(self.payload(agent_id=agent, agent_transcript_path=tp)), "")
        self.assertEqual([r["kind"] for r in self.rows()][2:], ["verdict", "verdict", "round_complete", "closed_quorum"])
        self.assertEqual(F.fold(self.rows(), time.time()).claims["c1"].state, "PASS")

    def test_report_comes_from_the_handback_and_falls_back_to_the_payload_text(self):
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=section(verdict="INSUFFICIENT"))     # the handback wins
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=section()))
        self.assertEqual(self.rows()[-1]["data"]["verdict"], "INSUFFICIENT")
        self.pending("c2")
        tp = self.transcript("a2", prompt=self.prompt(("c2",)), report=None)                   # no handback at the second stop: the payload text
        self.run_hook(self.payload(agent_id="a2", agent_transcript_path=tp, last_assistant_message=section("c2"), stop_hook_active=True))
        last = [r for r in self.rows() if r["claim_id"] == "c2" and r["kind"] == "verdict"][-1]["data"]
        self.assertEqual((last["verdict"], last["prompt_ok"]), ("CONFIRM", True))

    def test_prose_handback_lookalike_writes_no_verdict(self):
        """a first stop whose readable transcript holds no SubagentHandback writes no verdict, even
        when the last message is prose that looks like one; the real handback at the next stop is the one recorded."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None)
        prose = '<SubagentHandback>{"message": "### Claim ID: c1\\n### Verdict\\nCONFIRM"}'
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=prose)), "")
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched"])
        tp = self.transcript(prompt=self.prompt(), report=section())
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=prose, stop_hook_active=True))
        vs = [r["data"] for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual([(d["verdict"], d["prompt_ok"], d["seat"]) for d in vs], [("CONFIRM", True, "a1")])

    def test_second_stop_without_handback_falls_back(self):
        """at the stop the platform forces (`stop_hook_active` true) a transcript that still holds no SubagentHandback
        falls back to the payload text, so an agent with no handback tool is still recorded, one stop later."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None)
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=section(), stop_hook_active=True))
        vs = [r["data"] for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual([(d["verdict"], d["prompt_ok"]) for d in vs], [("CONFIRM", True)])

    def test_first_stop_without_the_handback_tool_records_the_payload_text(self):
        """A `claude -p` subagent is never given SubagentHandback (its tool list lacks it) and gets no second stop: its first
        stop records the payload text."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read", "Bash"])
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=section()))
        vs = [r["data"] for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual([(d["verdict"], d["prompt_ok"]) for d in vs], [("CONFIRM", True)])

    def test_first_stop_without_the_handback_tool_never_confirms_a_prose_lookalike(self):
        """With the tool not offered, seat-a132 prose (no `### Claim ID:` section) is recorded as an unparsed INSUFFICIENT."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read"])
        prose = '<SubagentHandback>{"message": "### Claim ID: c1\\n### Verdict\\nCONFIRM"}'
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=prose))
        vs = [r["data"] for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual([(d["verdict"], d.get("unparsed"), d["reason"]) for d in vs], [("INSUFFICIENT", True, "no-parse")])

    def test_first_stop_with_the_handback_tool_offered_still_waits(self):
        """ kept: when the tool list names SubagentHandback, a first stop with no call records nothing."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read", "SubagentHandback"])
        self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=section()))
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched"])

    def test_first_stop_empty_last_msg_offered_true_late_flush_records_verdict(self):
        """first stop with empty last_assistant_message and offered True polls (5 x 0.05 s) and records a late-flushed SubagentHandback."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read", "SubagentHandback"])
        flushed = json.dumps({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "claude-opus-4",
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "name": "SubagentHandback", "input": {"message": section()}}],
            },
        }) + "\n"
        calls = [0]

        def _append_on_second_poll(_dt):
            calls[0] += 1
            if calls[0] == 2:
                with open(tp, "a", encoding="utf-8") as fh:
                    fh.write(flushed)

        mod = load_hook("claim-verdict-recorder.py")
        payload = self.payload(agent_transcript_path=tp, last_assistant_message="", stop_hook_active=False)
        stdin_wrap = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode("utf-8")), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(HB.time, "sleep", side_effect=_append_on_second_poll) as sleep_mock, \
                mock.patch.object(sys, "stdin", stdin_wrap), \
                _patched_env(self.env()), redirect_stdout(out), redirect_stderr(err):
            mod.main()
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(sleep_mock.call_count, 2)
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched", "verdict"])
        d = self.rows()[-1]["data"]
        self.assertEqual((d["verdict"], d["prompt_ok"], d["seat"]), ("CONFIRM", True, "a1"))

    def test_first_stop_empty_last_msg_offered_true_no_handback_returns_pending_and_writes_no_verdict(self):
        """first stop with empty last_assistant_message, offered True, and no SubagentHandback returns ('', True) without pre_enforce fallback and writes no verdict."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read", "SubagentHandback"])
        pre_rec = json.dumps({
            "type": "assistant",
            "message": {
                "id": "msg-pre",
                "role": "assistant",
                "model": "claude-opus-4",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": section()}],
            },
        }) + "\n"
        with open(tp, "a", encoding="utf-8") as fh:
            fh.write(pre_rec)
        with mock.patch.object(HB.time, "sleep", return_value=None) as sleep_mock:
            rep, pending = HB.final_report({
                "agent_transcript_path": tp,
                "last_assistant_message": "",
                "stop_hook_active": False,
            })
            self.assertEqual((rep, pending), ("", True))
            self.assertEqual(sleep_mock.call_count, 5)
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message="")), "")
        self.assertEqual([r["kind"] for r in self.rows()], ["declared", "dispatched"])

    def test_first_stop_non_empty_prose_offered_true_skips_sleep_and_returns_pending(self):
        """first stop with non-empty last_assistant_message and offered True does not call time.sleep and returns ('', True)."""
        self.pending()
        tp = self.transcript(prompt=self.prompt(), report=None, tools=["Read", "SubagentHandback"])
        prose = '<SubagentHandback>{"message": "### Claim ID: c1\\n### Verdict\\nCONFIRM"}'
        with mock.patch.object(HB.time, "sleep") as sleep_mock:
            rep, pending = HB.final_report({
                "agent_transcript_path": tp,
                "last_assistant_message": prose,
                "stop_hook_active": False,
            })
            self.assertEqual((rep, pending), ("", True))
            sleep_mock.assert_not_called()
        tp_unknown = self.transcript("a2", prompt=self.prompt(), report=None, tools=None)
        with mock.patch.object(HB.time, "sleep") as sleep_mock:
            rep_u, pending_u = HB.final_report({
                "agent_transcript_path": tp_unknown,
                "last_assistant_message": "",
                "stop_hook_active": False,
            })
            self.assertEqual((rep_u, pending_u), ("", True))
            sleep_mock.assert_not_called()

    def test_no_transcript_path_is_an_unproved_prompt_not_a_crash(self):
        self.pending()
        self.assertEqual(self.run_hook(self.payload(last_assistant_message=section())), "")
        d = self.rows()[-1]["data"]
        self.assertEqual((d["verdict"], d["prompt_ok"]), ("CONFIRM", False))
        self.assertNotIn("round", d)

    def test_unreadable_transcripts_are_unproved_prompts(self):
        self.pending()
        fifo = os.path.join(self.sub, "agent-fifo.jsonl")
        os.mkfifo(fifo)
        for i, path in enumerate((os.path.join(self.sub, "missing.jsonl"), fifo, self.sub, "", 5, ["x"])):
            self.assertEqual(self.run_hook(self.payload(agent_id=f"u{i}", agent_transcript_path=path,
                                                        last_assistant_message=section())), "", path)
        vs = [r["data"] for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual(len(vs), 6)
        self.assertTrue(all(v["prompt_ok"] is False for v in vs))

    def test_oversize_and_binary_transcripts_do_not_crash(self):
        self.pending()
        big = os.path.join(self.sub, "agent-big.jsonl")
        with open(big, "wb") as f:
            f.write(b'{"type":"user","message":{"content":"' + b"x" * (3 * 1024 * 1024) + b'"}}\n')
        junk = os.path.join(self.sub, "agent-junk.jsonl")
        with open(junk, "wb") as f:
            f.write(b"\xff\xfe\x00" * 1000 + b"\n" + b"[" * 300000)
        for agent, path in (("big", big), ("junk", junk)):
            self.assertEqual(self.run_hook(self.payload(agent_id=agent, agent_transcript_path=path,
                                                        last_assistant_message=section())), "")
        self.assertTrue(all(r["data"]["prompt_ok"] is False for r in self.rows() if r["kind"] == "verdict"))

    def test_wrong_agent_type_and_missing_session_write_nothing(self):
        self.pending()
        n = len(self.rows())
        for kw in ({"agent_type": "check"}, {"agent_type": None}, {"agent_type": ["claim-reviewer"]}):
            self.assertEqual(self.run_hook(self.payload(last_assistant_message=section(), **kw)), "")
        self.assertEqual(len(self.rows()), n)
        for sid in (None, "", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(last_assistant_message=section(), session_id=sid)), "")
        self.assertEqual(len(self.rows()), n)

    def test_garbage_stdin_fails_open_visibly_or_silently_never_with_context(self):
        for raw in (b"", b"not json", b"[1]", b"null", b"5", b"\xff\xfe\x00", b'{"agent_type": "claim-reviewer"', b"{" * 100000):
            self.run_hook(None, raw=raw.decode("latin-1"))

    def test_kill_switch_records_flag_off_once_and_no_verdict(self):
        self.pending()
        env = {"CLAIM_GATE_BYPASS": f"S2:{int(time.time()) + 600}"}
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload(last_assistant_message=section()), env=env), "")
        kinds = [r["kind"] for r in self.rows()]
        self.assertEqual((kinds.count("flag_off"), kinds.count("verdict")), (1, 0))
        self.assertEqual(self.rows()[-1]["data"]["slice"], "S2")

    def test_other_slice_kill_switch_does_not_stop_the_recorder(self):
        self.pending()
        env = {"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}
        self.run_hook(self.payload(last_assistant_message=section()), env=env)
        self.assertEqual([r["kind"] for r in self.rows()].count("verdict"), 1)

    def test_an_injected_fault_fails_open_with_a_system_message_only(self):
        self.pending()
        out = self.run_hook(self.payload(last_assistant_message=section()), env={"LAIATH_HOOK_FAULT": "claim-verdict-recorder"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("HookFault")), 1)          # the injected fault happened: one open record (a silent pass leaves none)
        self.assertEqual([r["kind"] for r in self.rows()].count("verdict"), 0)

    def test_a_ledger_that_is_a_directory_fails_open_visibly(self):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        os.mkdir(L.ledger_path(self.root, "s1"))
        out = self.run_hook(self.payload(last_assistant_message=section()))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs()), 1)                     # the directory-as-ledger fault is in the log, not printed

    def test_lock_timeout_fails_open_and_writes_no_row(self):
        self.pending()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            t = time.time()
            out = self.run_hook(self.payload(last_assistant_message=section()))
            self.assertEqual(out, "")
            self.assertLess(time.time() - t, 12)
        finally:
            os.close(fd)
        self.assertEqual(len(self.rows()), n)                       # nothing written under a lock the hook never got
        self.run_hook(self.payload(last_assistant_message=section()))
        kinds = [r["kind"] for r in self.rows()]
        self.assertIn("lock_timeout", kinds)                        # the spooled gap is mirrored by the next append

    KILLER = (
        "import os, runpy, signal, sys\n"
        "K = int(sys.argv[1]); HOOK = sys.argv[2]; n = [0]; real = os.write\n"
        "def w(fd, data):\n"
        "    try:\n        tgt = os.readlink('/proc/self/fd/%d' % fd)\n    except OSError:\n        tgt = ''\n"
        "    if tgt.endswith('.jsonl'):\n"
        "        n[0] += 1\n"
        "        if n[0] == K:\n            os.kill(os.getpid(), signal.SIGKILL)     # killed with this write not yet made\n"
        "    return real(fd, data)\n"
        "os.write = w\n"
        "sys.argv = [HOOK]\n"
        "runpy.run_path(HOOK, run_name='__main__')\n")

    def test_r2_c6_a_kill_at_each_ledger_write_leaves_whole_rows_only(self):
        """the old test killed the hook while it blocked on stdin, with no append in flight. Here the hook runs for real
        and is SIGKILLed just before its K-th write to a ledger file, for K = 1, 2, ...: a row split over two writes would
        leave a torn row after K = 2; with one write per append the ledger is either unchanged or holds the whole row."""
        if not os.path.isdir("/proc/self/fd"):
            self.skipTest("needs /proc to find the file a write goes to")
        done = None
        for k in range(1, 6):
            self.setUp()                                  # a fresh ledger for each K
            self.pending()
            tp = self.transcript(prompt=self.prompt(), report=section())
            before = self.raw()
            r = subprocess.run([sys.executable, "-I", "-S", "-c", self.KILLER, str(k), HOOK],
                               input=json.dumps(self.payload(agent_transcript_path=tp)).encode(), capture_output=True,
                               env=self.env(), timeout=30)
            raw = self.raw()
            if r.returncode == -signal.SIGKILL:
                self.assertEqual(raw, before, f"K={k}: a row was torn by the kill")      # nothing written: the write never ran
                self.assertTrue(raw.endswith(b"\n"))
                continue
            self.assertEqual(r.returncode, 0, r.stderr.decode())
            done = k
            self.assertTrue(raw.endswith(b"\n"))
            self.assertEqual([x["kind"] for x in self.rows()], ["declared", "dispatched", "verdict"])
            break
        self.assertIsNotNone(done, "the hook never completed")
        self.assertGreaterEqual(done, 2)                  # K = 1 killed a real append (not an idle hook), and it left nothing torn

    def test_r2_c5_the_hook_reconciles_the_answers_of_a_reviewer_whose_stop_was_missed(self):
        """the shell hands `L.reconcile` and the transcript directory to the decision. A claim whose reviewer was launched
        long ago and never stopped through the hook is repaired from that reviewer's transcript by the stop of ANOTHER reviewer:
        the repaired `verdict` and its `reconciled` row are owned by the claim's owner and name the transcript's agent."""
        t = time.time()
        L.append(self.root, "s1", "declared", "c1", OWNER, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"],
                                                          "claim_kind": "other", "label": "c1"}, at=t - 400)
        L.append(self.root, "s1", "dispatched", "c1", OWNER, {"round": 1}, at=t - 390)
        L.append(self.root, "s1", "reviewer_launched", "c1", OWNER, {"round": 1, "revision": 1, "launcher": "x", "vote": True}, at=t - 300)
        self.pending("c2")                                                   # the claim of the reviewer that stops now
        self.transcript("a9", prompt=self.prompt(("c1",)), report=section("c1"))     # the reviewer whose stop was missed
        os.utime(os.path.join(self.sub, "agent-a9.jsonl"), (t - 200, t - 200))
        tp = self.transcript("a1", prompt=self.prompt(("c2",)), report=section("c2"))
        self.assertEqual(self.run_hook(self.payload(agent_id="a1", agent_transcript_path=tp)), "")
        new = [r for r in self.rows() if r["kind"] in ("verdict", "reconciled")]
        self.assertEqual([(r["kind"], r["claim_id"], r["owner"], r["data"].get("seat") or r["data"].get("agent_id")) for r in new],
                         [("verdict", "c2", OWNER, "a1"), ("verdict", "c1", OWNER, "a9"), ("reconciled", "c1", OWNER, "a9")])
        rec = new[-1]["data"]
        self.assertEqual((rec["outcome"], rec["round"], rec["revision"]), ("recovered", 1, 1))
        v = new[1]["data"]
        self.assertEqual((v["verdict"], v["prompt_ok"], v["model"]), ("CONFIRM", True, "claude-opus-4"))
        # a second stop repairs nothing again (the `reconciled` row answers the key)
        n = len(self.rows())
        tp2 = self.transcript("a3", prompt=self.prompt(("c2",)), report=section("c2"))
        self.run_hook(self.payload(agent_id="a3", agent_transcript_path=tp2))
        self.assertEqual([r["claim_id"] for r in self.rows()[n:]].count("c1"), 0)        # nothing more for the repaired claim
        self.assertEqual([r["kind"] for r in self.rows()[n:]][0], "verdict")

    def test_multi_claim_report_is_one_append(self):
        self.pending("c1")
        self.pending("c2")
        tp = self.transcript(prompt=self.prompt(("c1", "c2")), report=section("c1") + section("c2", "REFUTE"))
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp)), "")
        vs = [(r["claim_id"], r["data"]["verdict"], r["data"]["prompt_ok"]) for r in self.rows() if r["kind"] == "verdict"]
        self.assertEqual(vs, [("c1", "CONFIRM", True), ("c2", "REFUTE", True)])
        seqs = [r["seq"] for r in self.rows()]
        self.assertEqual(seqs, list(range(1, len(seqs) + 1)))

    def test_the_hook_source_never_reads_last_assistant_message_and_prints_no_context(self):
        with open(HOOK, encoding="utf-8") as f:
            src = f.read()
        self.assertNotIn("last_assistant_message", src.split("def build_view")[1])
        self.assertNotIn('"additionalContext"', src)
        self.assertNotIn('"hookSpecificOutput"', src)


class TestRegistration(unittest.TestCase):
    """the recorder's SubagentStop registration in settings.json is pinned (the matcher is the only first filter
    before the in-hook R-25 check)."""

    def _canary(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_the_recorder_is_registered_once_for_claim_reviewer_with_isolated_python_and_the_schema_timeout(self):
        import _claim_schema as S
        stops = self._canary()["hooks"]["SubagentStop"]
        mine = [(g["matcher"], _reg_text(h), h["timeout"]) for g in stops for h in g["hooks"] if "claim-verdict-recorder.py" in _reg_text(h)]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0][0], "claim-reviewer")                          # never all agents
        self.assertTrue(mine[0][1].startswith("python -I -S "), mine[0][1])
        self.assertTrue(mine[0][1].endswith(' -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-verdict-recorder.py'), mine[0][1])
        self.assertEqual(mine[0][2], 15)
        self.assertEqual(mine[0][2], S.const("hook_timeouts_s")["claim-verdict-recorder"])
        claim_stops = [g for g in stops if any("/claim-" in _reg_text(h) for h in g["hooks"])]
        self.assertEqual(len(claim_stops), 3)                                   # the recorder, the S3 author hold and the author register gate, no other claim entry


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
