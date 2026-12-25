#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# claim-author-hold.py loads claim-author-register-gate.py by path at run time, so this test reaches it too.
"""
claim-author-hold.py as the harness runs it (`python -I -S`, SubagentStop payload on stdin, exit 0): the one JSON block of a
held stop and nothing else on stdout (a SubagentStop `additionalContext` would loop the agent), the rows reaching the real
ledger, the in-hook wait for an open round (a fake clock and sleep, in process), fail open on a crash, a lock timeout, a kill,
an unreadable source and garbage on stdin, the report read only through `_handback`, the canary registration.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_author_hold_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_hold_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

try:  # POSIX
    import fcntl
except ImportError:  # Windows: msvcrt byte-range lock, as _claim_ledger.py does
    fcntl = None
    import msvcrt

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_author as A  # noqa: E402
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_render as R  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-author-hold.py")
OWNER = "s1:a1"
FINDING = {"scope": "core", "impact": "part", "cost": "S"}


def section(cid="c1", verdict="CONFIRM"):
    """A reviewer's report section for one claim."""
    return f"### Claim ID: {cid}\n\n### Verdict\n{verdict}\n\n### Reasoning\nbecause store.py:12 says so\n"


def ret(claims=("c1",), disp=(), state="done", artifact="out.md"):
    block = {"claims": list(claims), "claim-dispositions": list(disp), "status": {"state": state, "artifact": artifact}}
    return "Finished.\n\n```json\n" + json.dumps(block) + "\n```\n"


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        with open(os.path.join(self.root, "out.md"), "w", encoding="utf-8") as f:
            f.write("artifact\n")
        self.t0 = time.time() - 100

    def add(self, kind, cid, at, data, owner=OWNER):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def pending(self, cid="c1"):
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        self.add("reviewer_launched", cid, self.t0 + 1, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True})

    def verdicts(self, cid, vs, at):
        for i, v in enumerate(vs):
            d = {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": v, "prompt_ok": True}
            if v != "CONFIRM":
                d["finding"] = FINDING
            self.add("verdict", cid, at + i, d)

    def failed(self, cid="c1"):
        self.pending(cid)
        self.verdicts(cid, ["REFUTE", "REFUTE"], self.t0 + 2)

    def passed(self, cid="c1"):
        self.pending(cid)
        self.verdicts(cid, ["CONFIRM", "CONFIRM"], self.t0 + 2)

    def finding_ids(self, cid="c1"):
        return F.fold(L.read_rows(self.root, "s1")[0], time.time()).finding_ids(cid)[1]

    def transcript(self, report, agent="a1", handback=True):
        sub = os.path.join(self.root, "projects", "p", "s1", "subagents")
        os.makedirs(sub, exist_ok=True)
        recs = [{"type": "user", "message": {"role": "user", "content": "work"}},
                {"type": "assistant", "message": {"role": "assistant", "content": [
                    {"type": "tool_use", "name": "SubagentHandback" if handback else "Read", "input": {"message": report}}]}}]
        path = os.path.join(sub, f"agent-{agent}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        return path

    def payload(self, **kw):
        p = {"session_id": "s1", "hook_event_name": "SubagentStop", "agent_type": "debug", "agent_id": "a1", "cwd": self.root,
             "stop_hook_active": False}
        p.update(kw)
        return p

    def hook(self, script=None):
        mod = load_hook("claim-author-hold.py")
        clock = {"t": 0.0, "n": 0, "sleeps": []}
        mod._monotonic = lambda: clock["t"]
        old = A._monotonic
        A._monotonic = lambda: clock["t"]                       # the clock of every RepoFs: the same fake time
        self.addCleanup(setattr, A, "_monotonic", old)

        def sleep(s):
            clock["t"] += s
            clock["n"] += 1
            clock["sleeps"].append(s)
            if script:
                script(clock["n"])
        mod._sleep = sleep
        return mod, clock


    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(extra or {})
        return e

    def fault_recs(self, frag=None, mode="open"):
        """The `claim-author-hold` records of the fault log under the test root (the proof the fault happened, now that open mode prints nothing)."""
        path = os.path.join(self.root, "hook-errors.jsonl")
        with open(path, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == "claim-author-hold" and r["mode"] == mode and (frag is None or frag in r["msg"] or frag in r["exc_type"])]

    def run_hook(self, payload, env=None, raw=None, timeout=30):
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=self.env(env), timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def block_of(self, out):
        obj = json.loads(out)
        self.assertEqual(sorted(obj), ["decision", "reason"], out)
        self.assertEqual(obj["decision"], "block")
        return obj["reason"]

    def only_system_message(self, out):
        if out:
            obj = json.loads(out)
            self.assertEqual(list(obj), ["systemMessage"], out)
            self.assertIn("HOOK-ERROR", obj["systemMessage"])

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def kinds(self):
        return [r["kind"] for r in self.rows()]


class TestStdout(HookCase):
    def test_a_defect_blocks_with_the_json_block_and_writes_the_hold_rows(self):
        self.failed()
        tp = self.transcript("I am done, nothing else.")
        out = self.run_hook(self.payload(agent_transcript_path=tp))
        self.assertEqual(self.block_of(out), A.block_text("author-grammar"))
        self.assertNotIn("additionalContext", out)
        self.assertNotIn("hookSpecificOutput", out)
        self.assertEqual(self.kinds()[-2:], ["hold_opened_author", "hold_block"])
        blk = self.rows()[-1]
        self.assertEqual((blk["owner"], blk["data"]["n"], blk["data"]["kind"], blk["data"]["claims"]), (OWNER, 1, "author-grammar", ["c1"]))

    def test_an_admissible_return_closes_the_claim_and_prints_nothing(self):
        self.failed()
        d = [{"claim_id": "c1", "finding_id": i, "action": "corrected", "ref": "out.md"} for i in self.finding_ids()]
        os.utime(os.path.join(self.root, "out.md"), (time.time() + 5, time.time() + 5))
        out = self.run_hook(self.payload(agent_transcript_path=self.transcript(ret(disp=d))))
        self.assertEqual(out, "")
        self.assertEqual(self.kinds()[-3:], ["hold_opened_author", "handed_to_main", "closed_disposition"])   # G21: the WARN verdict is handed to main
        notice = self.rows()[-2]
        self.assertEqual((notice["data"]["cause"], [v["grade"] for v in notice["data"]["verdicts"]]), ("verdict-notice", ["WARN", "WARN"]))
        f = F.fold(self.rows(), time.time())
        self.assertEqual(f.claims["c1"].state, "CORRECTED")
        self.assertFalse(f.owner_hold_live(OWNER))
        n = len(self.rows())
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=self.transcript(ret(disp=d)))), "")   # H-28 through the real hook
        self.assertEqual(len(self.rows()), n)

    def test_ceiling_blocks_and_then_the_release_to_the_main_thread(self):
        self.failed()
        tp = self.transcript("no return")
        for n in range(1, S.const("C8_author_hold_ceiling") + 1):                  # CA-3 (G20): the safety ceiling replaces the 3 blocks
            self.block_of(self.run_hook(self.payload(agent_transcript_path=tp)))
            self.assertEqual(self.rows()[-1]["data"]["n"], n)
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp)), "")
        self.assertEqual(self.kinds()[-2:], ["author_released_unverified", "handed_to_main"])
        self.assertEqual(self.rows()[-1]["data"]["cause"], "ceiling")
        self.assertEqual(F.fold(self.rows(), time.time()).claims["c1"].state, "AWAITING_MAIN")
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp)), "")

    def test_h24_stop_hook_active_changes_nothing(self):
        self.failed()
        a = self.run_hook(self.payload(agent_transcript_path=self.transcript("x"), stop_hook_active=True))
        self.assertEqual(json.loads(a)["reason"], A.block_text("author-grammar"))
        self.assertEqual(self.rows()[-1]["data"]["n"], 1)

    def test_h01_an_other_agent_type_writes_nothing_and_an_author_without_a_claim_is_held(self):
        self.passed("c9")
        self.add("declared", "c8", self.t0, {"text": "x", "claim_kind": "other"}, owner="s1:other")
        n = len(self.rows())
        for kw in ({"agent_type": "claim-reviewer"}, {"agent_type": "implement"}, {"agent_type": None}, {"agent_type": ["debug"]}):
            self.assertEqual(self.run_hook(self.payload(last_assistant_message="", **kw)), "", kw)
        self.assertEqual(len(self.rows()), n)
        # CA-3 (G14, G43): an author agent that owns no claim is held like any other until it registers one
        self.assertEqual(self.block_of(self.run_hook(self.payload(last_assistant_message="", agent_id="a7"))), A.block_text("author-no-claim"))
        self.assertEqual(self.kinds()[-2:], ["hold_opened_author", "hold_block"])
        self.assertEqual(self.rows()[-2]["data"]["claims"], [])
        n = len(self.rows())
        for sid in (None, "", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(session_id=sid)), "")
        self.assertEqual(len(self.rows()), n)

    def test_the_report_comes_from_the_handback_and_falls_back_to_the_payload_text(self):
        self.failed()
        d = [{"claim_id": "c1", "finding_id": i, "action": "corrected", "ref": "out.md"} for i in self.finding_ids()]
        os.utime(os.path.join(self.root, "out.md"), (time.time() + 5, time.time() + 5))
        tp = self.transcript("handback says nothing useful")
        self.block_of(self.run_hook(self.payload(agent_transcript_path=tp, last_assistant_message=ret(disp=d))))     # the handback wins
        out = self.run_hook(self.payload(agent_transcript_path=None, last_assistant_message=ret(disp=d)))           # no transcript: the text
        self.assertEqual(out, "")
        self.assertEqual(self.kinds()[-1], "closed_disposition")

    def test_h29_settings_register_the_hold_on_check_next_to_ralph_loop_and_the_two_decide_alone(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            default = json.load(f)
        ralph = [g for g in default["hooks"]["SubagentStop"] if any("ralph-loop.py" in _reg_text(h) for h in g["hooks"])]
        self.assertTrue(ralph and ralph[0]["matcher"] == "check")
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            canary = json.load(f)
        mine = [g for g in canary["hooks"]["SubagentStop"] if any("claim-author-hold.py" in _reg_text(h) for h in g["hooks"])]
        self.assertEqual(len(mine), 1)
        self.assertIn("check", mine[0]["matcher"].split("|"))
        self.failed()
        a = self.run_hook(self.payload(agent_type="check", agent_transcript_path=self.transcript("[ralph-loop] unfinished")))
        self.assertEqual(self.block_of(a), A.block_text("author-grammar"))        # its text never depends on another hook's


class TestFailOpen(HookCase):
    def test_garbage_stdin_fails_open_visibly_or_silently_never_with_context(self):
        for raw in (b"", b"not json", b"[1]", b"null", b"5", b"\xff\xfe\x00", b'{"agent_type": "debug"', b"{" * 100000):
            self.only_system_message(self.run_hook(None, raw=raw.decode("latin-1")))

    def test_an_injected_fault_fails_open_with_a_system_message_only(self):
        self.failed()
        out = self.run_hook(self.payload(), env={"LAIATH_HOOK_FAULT": "claim-author-hold"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("HookFault")), 1)          # the injected fault happened: one open record (a silent pass leaves none)
        self.assertEqual(self.kinds().count("hold_block"), 0)

    def test_a_ledger_that_is_a_directory_fails_open_visibly(self):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        os.mkdir(L.ledger_path(self.root, "s1"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        out = self.run_hook(self.payload())
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs()), 1)                     # the directory-as-ledger fault is in the log, not printed

    def test_h26_a_lock_timeout_allows_writes_no_row_and_is_spooled(self):
        self.failed()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            t = time.time()
            self.assertEqual(self.run_hook(self.payload()), "")
            self.assertLess(time.time() - t, 12)
        finally:
            os.close(fd)
        self.assertEqual(len(self.rows()), n)
        self.block_of(self.run_hook(self.payload()))                        # the lock is free again: the hold decides
        self.assertIn("lock_timeout", self.kinds())                          # the spooled gap is mirrored by the next append

    def test_unreadable_and_hostile_transcripts_give_a_grammar_block_never_a_hang(self):
        self.failed()
        sub = os.path.join(self.root, "projects", "p", "s1", "subagents")
        os.makedirs(sub, exist_ok=True)
        fifo = os.path.join(sub, "agent-fifo.jsonl")
        if hasattr(os, "mkfifo"):  # POSIX only; on Windows the fifo path is a missing file
            os.mkfifo(fifo)
        big = os.path.join(sub, "agent-big.jsonl")
        with open(big, "wb") as f:
            f.write(b'{"type":"user","message":{"content":"' + b"x" * (3 * 1024 * 1024) + b'"}}\n')
        junk = os.path.join(sub, "agent-junk.jsonl")
        with open(junk, "wb") as f:
            f.write(b"\xff\xfe\x00" * 1000 + b"\n" + b"[" * 300000)
        for path in (fifo, os.path.join(sub, "missing.jsonl"), sub, "", 5, ["x"], big, junk):
            for name in os.listdir(L.ledger_dir(self.root)):                        # a fresh ledger: C8_author_hold_ceiling would release after five held stops
                os.remove(os.path.join(L.ledger_dir(self.root), name))
            self.failed()
            out = self.run_hook(self.payload(agent_transcript_path=path), timeout=20)
            self.assertEqual(self.block_of(out), A.block_text("author-grammar"), path)

    def test_h27_a_kill_by_the_timeout_leaves_no_block_and_prints_nothing(self):
        self.pending()                                                       # an open round: the hook waits in its loop
        proc = subprocess.Popen([sys.executable, "-I", "-S", HOOK], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=self.env())
        proc.stdin.write(json.dumps(self.payload(agent_transcript_path=self.transcript(ret()))).encode())
        proc.stdin.close()
        time.sleep(3)
        self.assertIsNone(proc.poll())                                       # still waiting inside its 90 s budget
        proc.kill()
        out = proc.stdout.read().decode()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        self.assertEqual(out, "")
        self.assertEqual(self.kinds().count("hold_block"), 0)
        self.assertTrue(self.rows()[-1]["kind"] in ("hold_opened_author", "dispatched"))
        self.assertTrue(F.fold(self.rows(), time.time()).owner_hold_live(OWNER))                 # nothing was released or counted

    def test_h25_the_kill_switch_allows_and_records_flag_off_once(self):
        self.failed()
        env = {"CLAIM_GATE_BYPASS": f"S3:{int(time.time()) + 600}"}
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload(), env=env), "")
        k = self.kinds()
        self.assertEqual((k.count("flag_off"), k.count("hold_block")), (1, 0))
        self.assertEqual(self.rows()[-1]["data"]["slice"], "S3")
        out = self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"})   # another slice: the hold still decides
        self.block_of(out)
        out = self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": "S3:not-a-time"})
        self.block_of(out)                                                    # an invalid value switches nothing off
        self.assertIn("bypass", self.kinds())


class TestWaitLoop(HookCase):
    """The loop of `run` with a fake clock: each `_sleep(poll_s)` advances it, and a script can act while the hook waits."""

    def test_h15_the_round_completes_during_the_wait_and_the_stop_is_judged_on_the_new_state(self):
        self.pending()
        done = []

        def script(n):
            if n == 3 and not done:
                done.append(1)
                self.verdicts("c1", ["CONFIRM", "CONFIRM"], time.time())
        mod, clock = self.hook(script)
        self.assertIsNone(mod.run(self.payload(agent_transcript_path=self.transcript(ret()))))
        self.assertEqual(clock["sleeps"], [S.const("poll_s")] * 3)
        k = self.kinds()
        self.assertEqual(k[-1], "closed_disposition")
        self.assertLess(k.index("hold_opened_author"), k.index("verdict"))         # the hold opened at the first poll
        self.assertEqual(k.count("hold_opened_author"), 1)
        self.assertFalse(F.fold(self.rows(), time.time()).owner_hold_live(OWNER))

    def test_h16_a_wait_that_ends_with_the_round_open_is_a_free_block_after_the_budget(self):
        self.pending()
        mod, clock = self.hook()
        reason = mod.run(self.payload(last_assistant_message=ret()))                # no delivered handback: RCA fix 2 hands that case to main
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-open says '{seconds}s left before timeout';
        # failure was "unexpectedly None : claim-author-hold: blocked (author-round-open)"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:66 (still names the seconds); action: test edited.
        m_sec = re.search(r"(\d+)s left before timeout", reason or "")
        self.assertIsNotNone(m_sec, reason)
        self.assertEqual(reason, A.block_text("author-round-open", claim_ids=["c1"], seconds_left=int(m_sec.group(1))))
        self.assertEqual(clock["t"], S.const("in_hook_wait_s"))                   # polled for the whole budget, no longer
        self.assertEqual(len(clock["sleeps"]), S.const("in_hook_wait_s") // S.const("poll_s"))
        blk = self.rows()[-1]
        self.assertEqual((blk["kind"], blk["data"]["kind"], blk["data"]["n"]), ("hold_block", "author-round-open", 0))
        self.assertEqual(self.kinds().count("hold_opened_author"), 1)           # one hold row, however many polls
        self.assertEqual(F.fold(self.rows(), time.time()).hold_state(OWNER)["blocks"], 0)

    def test_the_wait_budget_fits_inside_the_hook_timeout_with_slack(self):
        sch = S.schema()["constants"]
        self.assertLessEqual(sch["in_hook_wait_s"] + 15, sch["hook_timeouts_s"]["claim-author-hold"])
        self.assertEqual(sch["in_hook_wait_s"] % sch["poll_s"], 0)

    def test_a_decision_that_fails_open_inside_the_loop_ends_it(self):
        self.pending()
        mod, clock = self.hook()
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            self.assertIsNone(mod.run(self.payload()))
        finally:
            os.close(fd)
        self.assertEqual(clock["sleeps"], [])                                    # no wait on a lock that was never got

    def test_r1_a_1_a_file_check_after_the_wait_has_a_budget_of_its_own(self):
        """The 2 s file budget belongs to ONE decision. The round completes 50 s into the wait; the corrected return is then judged
        with a file check that must not find the budget spent by the wait (it did when the `RepoFs` was built once per hook run)."""
        self.pending()
        done = []

        def script(n):
            if n == 25 and not done:
                done.append(1)
                self.verdicts("c1", ["REFUTE", "REFUTE"], time.time())
        mod, clock = self.hook(script)
        d = [{"claim_id": "c1", "finding_id": i, "action": "corrected", "ref": "out.md"} for i in ("f1.1.1", "f1.1.2")]
        os.utime(os.path.join(self.root, "out.md"), (time.time() + 60, time.time() + 60))
        self.assertIsNone(mod.run(self.payload(agent_transcript_path=self.transcript(ret(disp=d)))))
        self.assertEqual(clock["t"], 50.0)
        self.assertEqual(self.finding_ids(), ["f1.1.1", "f1.1.2"])
        self.assertEqual(self.kinds()[-1], "closed_disposition")
        f = F.fold(self.rows(), time.time())
        self.assertEqual(f.claims["c1"].state, "CORRECTED")
        self.assertFalse(f.owner_hold_live(OWNER))

    def test_r1_a_1_every_decision_of_the_loop_gets_a_new_file_facts_object(self):
        self.pending()
        mod, clock = self.hook()
        seen = []
        real = A.author_decision

        def spy(view, *a, **kw):
            seen.append(view["fs"])
            return real(view, *a, **kw)
        A.author_decision = spy
        try:
            mod.run(self.payload(agent_transcript_path=self.transcript(ret())))
        finally:
            A.author_decision = real
        self.assertGreater(len(seen), 40)
        self.assertEqual(len({id(x) for x in seen}), len(seen))
        self.assertTrue(all(isinstance(x, A.RepoFs) for x in seen))

    def test_r1_c_2_the_wait_loop_scans_on_the_first_poll_every_fifteenth_and_when_the_wait_is_over(self):
        self.pending()
        calls = []
        mod, clock = self.hook()
        real = L.reconcile

        def spy(root, session, fold, now, rows, sub):
            calls.append((clock["t"], sub))
            return real(root, session, fold, now, rows, sub)
        L.reconcile = spy
        try:
            tp = self.transcript(ret())
            mod.run(self.payload(agent_transcript_path=tp))
        finally:
            L.reconcile = real
        w = float(S.const("in_hook_wait_s"))
        self.assertEqual([t for t, _ in calls], [float(x) for x in range(0, int(w), 30)] + [w])   # every 15th poll and the one after the budget
        self.assertEqual({sub for _, sub in calls}, {os.path.dirname(tp)})
        self.assertEqual(mod.RECONCILE_EVERY, 15)
        calls.clear()
        self.rows_cleanup()
        self.pending()
        mod2, _clock2 = self.hook()
        L.reconcile = spy
        try:
            mod2.run(self.payload(agent_transcript_path=None, last_assistant_message=ret()))   # no transcript path: nothing to scan
            self.assertEqual(calls, [])
            os.makedirs(os.path.join(self.root, "elsewhere"), exist_ok=True)
            mod2.run(self.payload(agent_transcript_path=os.path.join(self.root, "elsewhere", "t.jsonl")))   # not an agent-*.jsonl name
        finally:
            L.reconcile = real
        self.assertEqual(calls, [])

    def rows_cleanup(self):
        for name in os.listdir(L.ledger_dir(self.root)):
            os.remove(os.path.join(L.ledger_dir(self.root), name))

    def prompt(self, ids):
        f = F.fold(L.read_rows(self.root, "s1")[0], time.time())
        return R.reviewer_prompt([f.dossier(c) for c in ids], 1)

    def reviewer(self, agent, prompt, report, age):
        recs = [{"type": "user", "message": {"role": "user", "content": prompt}},
                {"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4", "content": [{"type": "text", "text": "ok"}]}}]
        if report is not None:
            recs.append({"type": "assistant", "message": {"role": "assistant", "model": "claude-opus-4", "content": [
                {"type": "tool_use", "name": "SubagentHandback", "input": {"message": report}}]}})
        sub = os.path.join(self.root, "projects", "p", "s1", "subagents")
        os.makedirs(sub, exist_ok=True)
        path = os.path.join(sub, f"agent-{agent}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r) for r in recs) + "\n")
        os.utime(path, (time.time() - age, time.time() - age))
        return path

    def test_h23b_a_missed_reviewer_stop_is_repaired_through_the_real_reconcile_once(self):
        """the recorder of two reviewers never ran; the author stops: the hook's own poll repairs both verdicts from the
        transcripts through the real `L.reconcile`, the quorum closes the round, the claim passes and the hold ends; a rerun writes
        nothing twice."""
        t = time.time()
        self.add("declared", "c1", t - 400, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", t - 390, {"round": 1})
        self.add("reviewer_launched", "c1", t - 300, {"round": 1, "revision": 1, "launcher": "x", "vote": True})
        self.add("reviewer_launched", "c1", t - 299, {"round": 1, "revision": 1, "launcher": "x", "vote": True})
        for agent in ("a8", "a9"):
            self.reviewer(agent, self.prompt(("c1",)), section("c1"), 200)
        mod, clock = self.hook()
        tp = self.transcript(ret())
        self.assertIsNone(mod.run(self.payload(agent_transcript_path=tp)))
        k = self.kinds()
        self.assertEqual(k.count("verdict"), 2)
        self.assertEqual(k.count("reconciled"), 2)
        self.assertEqual(sorted(r["data"]["agent_id"] for r in self.rows() if r["kind"] == "reconciled"), ["a8", "a9"])
        self.assertEqual(k[-1], "closed_disposition")
        self.assertEqual(clock["sleeps"], [])                                              # the repaired round was no wait
        f = F.fold(self.rows(), time.time())
        self.assertEqual(f.claims["c1"].state, "PASS")
        self.assertFalse(f.owner_hold_live(OWNER))
        n = len(self.rows())
        mod2, _c = self.hook()
        self.assertIsNone(mod2.run(self.payload(agent_transcript_path=tp)))
        self.assertEqual(len(self.rows()), n)                                             # H-28: nothing twice

    def test_rca_fix2_a_wait_that_ends_with_the_round_open_after_a_delivered_handback_goes_to_main(self):
        self.pending()
        mod, clock = self.hook()
        self.assertIsNone(mod.run(self.payload(agent_transcript_path=self.transcript(ret()))))        # no free block: nothing left to answer
        handed = [r for r in self.rows() if r["kind"] == "handed_to_main"]
        self.assertEqual([r["data"].get("cause") for r in handed], ["idle-after-report"])
        self.assertNotIn("hold_block", self.kinds())

    def test_h23b_a_transcript_of_an_unreadable_layout_leaves_none_found_once_and_the_round_open(self):
        t = time.time()
        self.add("declared", "c1", t - 400, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", t - 390, {"round": 1})
        self.add("reviewer_launched", "c1", t - 300, {"round": 1, "revision": 1, "launcher": "x", "vote": True})
        self.reviewer("a9", "this prompt has no reviewer header", section("c1"), 200)
        mod, clock = self.hook()
        reason = mod.run(self.payload(agent_transcript_path=self.transcript(ret(), handback=False), last_assistant_message=ret()))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim_schema.json author-round-open says '{seconds}s left before timeout';
        # failure was "unexpectedly None : claim-author-hold: blocked (author-round-open)"; verdict: TEST-WRONG;
        # evidence: claim_schema.json:66; action: test edited.
        m_sec = re.search(r"(\d+)s left before timeout", reason or "")
        self.assertIsNotNone(m_sec, reason)
        self.assertEqual(reason, A.block_text("author-round-open", claim_ids=["c1"], seconds_left=int(m_sec.group(1))))                           # the round never completed: the free block
        rec = [r for r in self.rows() if r["kind"] == "reconciled"]
        self.assertEqual([r["data"]["outcome"] for r in rec], ["none_found"])             # once, however many scans the loop made
        self.assertEqual(self.kinds().count("verdict"), 0)
        self.assertEqual(F.fold(self.rows(), time.time()).claims["c1"].state, "PENDING")

    def test_r1_c_3_a_failed_spool_write_is_a_visible_hook_error_and_the_decision_stands(self):
        self.failed()
        old_log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        self.addCleanup(lambda: os.environ.pop("LAIATH_HOOK_ERROR_LOG", None) if old_log is None else os.environ.__setitem__("LAIATH_HOOK_ERROR_LOG", old_log))
        L.take_failures()
        mod, _clock = self.hook()
        d = [{"claim_id": "c1", "finding_id": i, "action": "corrected", "ref": "out.md"} for i in self.finding_ids()]
        os.utime(os.path.join(self.root, "out.md"), (time.time() + 60, time.time() + 60))
        L.note_failure("gap x", OSError("disk full"))                                         # an earlier spool write of this process failed
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            mod.run(self.payload(agent_transcript_path=self.transcript(ret(disp=d))))
        self.assertEqual(cm.exception.code, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the lost write stays in the fault log; action: test edited.
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(len(self.fault_recs("disk full")), 1)          # the lost spool write is recorded (open mode), not printed
        self.assertEqual(self.kinds()[-1], "closed_disposition")                              # the closure was written before the notice
        self.assertEqual(L.take_failures(), [])

    def test_r1_b_2_a_block_is_printed_even_when_a_spool_write_failed_and_carries_the_notice(self):
        self.failed()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        self.addCleanup(os.environ.pop, "LAIATH_HOOK_ERROR_LOG", None)
        L.take_failures()
        mod, _clock = self.hook()
        self.assertEqual(mod._NOTICE, [])
        L.note_failure("gap x", OSError("disk full"))
        reason = mod.run(self.payload(agent_transcript_path=self.transcript("no return at all")))
        self.assertEqual(reason, A.block_text("author-grammar"))                            # run reached the block: no exit in front of it
        self.assertEqual(self.kinds()[-1], "hold_block")
        self.assertEqual(len(mod._NOTICE), 1)
        self.assertIn("HOOK-ERROR claim-author-hold", mod._NOTICE[0])
        import contextlib
        import io
        out = io.StringIO()
        sys_stdin, sys_mod = sys.stdin, sys.modules
        L.note_failure("gap y", OSError("disk full again"))
        mod._NOTICE[:] = []
        payload = self.payload(agent_transcript_path=self.transcript("still no return"))
        sys.stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode()))
        try:
            with contextlib.redirect_stdout(out):
                mod.main()
        finally:
            sys.stdin = sys_stdin
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 1, lines)                                              # ONE json object: the block with the notice
        obj = json.loads(lines[0])
        self.assertEqual(sorted(obj), ["decision", "reason", "systemMessage"])
        self.assertEqual((obj["decision"], obj["reason"]), ("block", A.block_text("author-grammar")))
        self.assertIn("disk full again", obj["systemMessage"])
        self.assertEqual(self.rows()[-1]["data"]["n"], 2)                                   # both blocks were counted, both were told

    def test_a_block_without_a_failed_write_carries_no_notice(self):
        self.failed()
        mod, _clock = self.hook()
        L.take_failures()
        self.assertEqual(mod.run(self.payload(agent_transcript_path=self.transcript("x"))), A.block_text("author-grammar"))
        self.assertEqual(mod._NOTICE, [])


    def run_visibly(self, mod, payload):
        """`mod.run(payload)` that must end the process (exit 0) after printing one systemMessage: that message."""
        import contextlib
        import io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            mod.run(payload)
        self.assertEqual(cm.exception.code, 0)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value (run_visibly)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out.getvalue(), "")
        return ""

    def test_r1_c_3_a_lost_record_with_no_block_to_print_is_visible_and_ends_the_hook(self):
        """Every `_lost_records` caller that has no block to print (the default) exits with the visible record; only a block
        keeps the process alive for its own JSON."""
        self.failed()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        self.addCleanup(os.environ.pop, "LAIATH_HOOK_ERROR_LOG", None)
        L.take_failures()
        mod, _clock = self.hook()
        mod.decide_once = lambda root, session, view, errs: (None, None)                       # a lock timeout or I/O failure
        L.note_failure("gap x", OSError("disk full"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'disk full' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_visibly(mod, self.payload(agent_transcript_path=self.transcript("r"))), "")
        self.assertEqual(len(self.fault_recs("disk full")), 1)

    def test_r1_c_3_the_notice_of_a_block_is_the_user_text_of_the_record_not_the_agent_text(self):
        self.failed()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        self.addCleanup(os.environ.pop, "LAIATH_HOOK_ERROR_LOG", None)
        L.take_failures()
        mod, _clock = self.hook()
        L.note_failure("gap x", OSError("disk full"))
        mod.run(self.payload(agent_transcript_path=self.transcript("no return at all")))
        self.assertEqual(len(mod._NOTICE), 1)
        self.assertIn("gate NOT enforced for this call (hook internal error; recorded)", mod._NOTICE[0])
        self.assertNotIn("check adjudicates", mod._NOTICE[0])                                    # the agent text is the other half

    def test_r1_c_3_an_unexpected_error_of_the_decision_is_a_visible_hook_error_with_its_own_text(self):
        self.failed()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        self.addCleanup(os.environ.pop, "LAIATH_HOOK_ERROR_LOG", None)
        mod, _clock = self.hook()

        def boom(*a, **k):
            raise RuntimeError("boom in the decision")
        old = A.author_decision
        A.author_decision = boom
        self.addCleanup(setattr, A, "author_decision", old)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'RuntimeError: boom in the decision' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_visibly(mod, self.payload(agent_transcript_path=self.transcript("r"))), "")
        self.assertEqual(len(self.fault_recs("boom in the decision")), 1)


class TestShellFacts(HookCase):
    def test_r1_c_1_the_background_flag_is_a_non_empty_list_of_background_tasks(self):
        mod = load_hook("claim-author-hold.py")
        for bg, want in (([], False), ([{"id": 1}], True), ([1, 2], True), (["x"], True), (None, False), ("x", False), ({"a": 1}, False),
                         (5, False), (0, False), (True, False)):
            self.assertIs(mod.build_view(self.payload(background_tasks=bg), self.root)["background"], want, bg)
        self.assertIs(mod.build_view(self.payload(), self.root)["background"], False)
        self.assertNotIn("fs", mod.build_view(self.payload(), self.root))                      # the file facts are built per decision

    def test_r1_c_1_a_waiting_return_needs_a_background_task_through_the_real_hook(self):
        self.failed()
        d = [{"claim_id": "c1", "finding_id": i, "action": "corrected", "ref": "out.md"} for i in self.finding_ids()]
        tp = self.transcript(ret(disp=d, state="waiting", artifact=""))
        for bg in ([], None, "x"):
            self.assertEqual(self.block_of(self.run_hook(self.payload(agent_transcript_path=tp, background_tasks=bg))),
                             A.block_text("author-waiting-no-child"))
        with open(tp, "a", encoding="utf-8") as f:               # A payload id counts only when this author launched it
            f.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu-b1", "content": "Async agent launched successfully.\nagentId: b1"}]}}) + "\n")
        # D8-2: a live child holds the stop whatever the return says (a FREE block, counted nowhere); the return is still judged first
        mod, clock = self.hook()                       # in-process with a fake clock: the hook waits in_hook_wait_s for the child first
        self.assertEqual(mod.run(self.payload(agent_transcript_path=tp, background_tasks=[{"id": "b1"}])),
                         A.block_text("author-background-live", live_ids=["b1"]))
        self.assertEqual(clock["t"], S.const("in_hook_wait_s"))
        self.assertEqual(self.kinds()[-1], "hold_block")
        self.assertNotIn("closed_disposition", self.kinds())                                  # held before the dispositions are written: the final return of the woken author writes them
        # A sibling's id (not launched here, no meta parent) never holds this author
        mod, _clk = self.hook()
        self.assertNotIn("sib9", mod.run(self.payload(agent_transcript_path=tp, background_tasks=[{"id": "sib9"}])) or "")
        self.assertTrue(F.fold(self.rows(), time.time()).owner_hold_live(OWNER))

    def test_nf03_an_idle_round_after_a_delivered_handback_goes_to_main_through_the_real_hook(self):
        """NF-03: the shell reads the delivered SubagentHandback from the transcript; an idle round (no vote seat, no
        running child) then goes to main at once (`idle-after-report`), with no block the author could not answer."""
        self.add("declared", "c1", self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", self.t0 + 1, {"round": 1})
        tp = self.transcript(ret())
        self.assertEqual(self.run_hook(self.payload(agent_transcript_path=tp)), "")
        handed = [r for r in self.rows() if r["kind"] == "handed_to_main"]
        self.assertEqual([r["data"].get("cause") for r in handed], ["idle-after-report"])
        self.assertNotIn("hold_block", self.kinds())

    def test_r1_c_1_the_shell_constants_and_the_helper_import_failure(self):
        mod = load_hook("claim-author-hold.py")
        self.assertEqual((mod.REPORT_SOURCE_MAX_BYTES, mod.RECONCILE_EVERY), (16 * 1024 * 1024, 15))
        # the hook alone in a directory without `_hook_errors`: a visible message, exit 0 (fail open, never a failed hook)
        import shutil
        with tempfile.TemporaryDirectory() as td:
            alone = os.path.join(td, "claim-author-hold.py")
            shutil.copy(HOOK, alone)
            r = subprocess.run([sys.executable, "-I", "-S", alone], input=b"{}", capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        self.assertIn("HOOK-ERROR claim-author-hold helper-import", json.loads(r.stdout.decode())["systemMessage"])


class TestOneDeciderShell(HookCase):
    """RC-S7 (extra-4, BD-3) through the real hold hook: the author-claims register gate runs in parallel on the same SubagentStop. The hold
    judges that gate's decision on the rows written before this stop began, so it yields in either order of the two hooks (no block text,
    no `hold_block` row) when the gate registers or blocks, and judges the stop itself when the author's claims are older than the stop."""

    CLAIMS = ('claims:\n  - claim: "The cache is bounded by the size cap"\n    label: cache-bounded\n    claim_kind: design_premise\n'
              '    criticality: critical\n    irreversible_downstream: false\n    downstream_agent: "implement"\n    evidence:\n'
              '      - "out.md:1"\n')

    def stop_with_claims_yaml(self):
        claims_rel = ".laiath/tasks/t1/claims/plan-test.yaml"
        claims_abs = os.path.join(self.root, claims_rel)
        os.makedirs(os.path.dirname(claims_abs), exist_ok=True)
        with open(claims_abs, "w", encoding="utf-8") as f:
            f.write(self.CLAIMS)
        sub = os.path.join(self.root, "projects", "p", "s1", "subagents")
        os.makedirs(sub, exist_ok=True)
        tp = os.path.join(sub, "agent-a1.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"message": {"content": [{"type": "tool_use", "name": "Write",
                                                         "input": {"file_path": claims_rel}}]}}) + "\n")
        return self.payload(agent_type="plan", agent_transcript_path=tp)

    def unintercepted(self):
        self.add("hook_gap", None, self.t0, {"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S1"}, owner=None)
        self.add("child_launched", None, self.t0, {"child_type": "claim-audit-dispatcher", "tool": "Agent"})

    def hold_blocks(self):
        return [r for r in self.rows() if r.get("kind") == "hold_block"]

    def test_hold_first_the_hold_yields_to_the_registration(self):
        self.unintercepted()
        self.assertEqual(self.run_hook(self.stop_with_claims_yaml()), "")
        self.assertEqual(self.hold_blocks(), [])

    def test_register_gate_first_the_rows_it_wrote_in_this_stop_do_not_hide_its_decision(self):
        self.unintercepted()
        p = self.stop_with_claims_yaml()
        self.add("declared", "c1", time.time(), {"text": "The cache is bounded by the size cap", "evidence": ["out.md:1"],
                                                 "claim_kind": "design_premise", "label": "cache-bounded"})
        self.assertEqual(self.run_hook(p), "")
        self.assertEqual(self.hold_blocks(), [])

    def test_no_claim_and_a_written_claims_yaml_the_register_gate_owns_the_stop(self):
        self.assertEqual(self.run_hook(self.stop_with_claims_yaml()), "")
        self.assertEqual(self.hold_blocks(), [])

    def test_claims_declared_before_the_stop_the_hold_decides(self):
        p = self.stop_with_claims_yaml()
        self.add("declared", "c1", self.t0, {"text": "The cache is bounded by the size cap", "evidence": ["out.md:1"],
                                            "claim_kind": "design_premise", "label": "cache-bounded"})
        self.block_of(self.run_hook(p))
        self.assertEqual(len(self.hold_blocks()), 1)


class TestSource(unittest.TestCase):
    def test_the_hook_source_prints_no_context_reads_no_prose_key_and_ignores_stop_hook_active(self):
        with open(HOOK, encoding="utf-8") as f:
            src = f.read()
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
        body = code.split('"""', 2)[2]                                            # past the module docstring
        for needle in ("additionalContext", "hookSpecificOutput", "last_assistant_message", "stop_hook_active", "systemMessage\": f\"HOOK"):
            if needle != 'systemMessage": f"HOOK':
                self.assertNotIn(needle, body.split("def build_view")[1], needle)
        self.assertEqual(body.count("print("), 2)                                 # the helper-import notice and the one block
        self.assertIn("_handback", body)

    def test_settings_register_the_hold_once_for_the_author_agents_with_isolated_python_and_the_schema_timeout(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            canary = json.load(f)
        mine = [(g["matcher"], _reg_text(h), h["timeout"]) for g in canary["hooks"]["SubagentStop"] for h in g["hooks"]
                if "claim-author-hold.py" in _reg_text(h)]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0][0], "^(" + "|".join(S.schema()["author_agents"]) + ")$")
        self.assertTrue(mine[0][1].startswith("python -I -S "), mine[0][1])
        self.assertTrue(mine[0][1].endswith(' -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-author-hold.py'), mine[0][1])
        self.assertEqual(mine[0][2], 500)
        self.assertEqual(mine[0][2], S.const("hook_timeouts_s")["claim-author-hold"])


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
