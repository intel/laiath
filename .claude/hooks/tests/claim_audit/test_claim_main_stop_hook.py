#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-main-stop.py as the harness runs it (`python -I -S`, Stop payload on stdin, exit 0): the one JSON block of a held stop
(`decision`, `reason`, `systemMessage`) and nothing else on stdout, the rows reaching the real ledger, the decision carrier read from
the payload text and from the transcript, the fast path (no ledger file: nothing created), fail open on a crash, a lock timeout, a
kill, a ledger that is a directory and garbage on stdin, the canary registration. The hook-level rows of the S5 outcome table (A01
spool, A02, A06, A07, A09, A10, C12, G02) are named by id here; the rest of the table is in `test_claim_main_stop.py`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_main_stop_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_main_stop_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-main-stop.py")
MAIN = "s1:main"
FINDING = {"scope": "core", "impact": "part", "cost": "S"}
OPT = {"option": "fix-full", "risk": "LOW", "income": "FULL", "cost": "S", "reversible": True}


def carrier(*records):
    return "done\n```claim-decisions\n" + json.dumps({"claim_followups": list(records)}) + "\n```\n"


def record(cid="c1", chosen="fix-full"):
    return {"claim_id": cid, "options": [{**OPT, "option": chosen}], "chosen": chosen}


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        self.t0 = time.time() - 100

    def note_events(self, key):
        """The `hook.note` events of `key` the hook recorded under the test root (where the removed allow-path notice now lives)."""
        p = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        if not os.path.exists(p):
            return []
        with open(p, encoding="utf-8") as fh:
            evs = [json.loads(ln) for ln in fh if ln.strip()]
        return [e for e in evs if e.get("event_name") == "hook.note" and e.get("hook") == "claim-main-stop" and e.get("key") == key]

    def add(self, kind, cid, at, data, owner=MAIN):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def failed(self, cid="c1", owner=MAIN):
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid}, owner)
        self.add("dispatched", cid, self.t0 + 1, {"round": 1}, owner)
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                                       "finding": FINDING}, owner)

    def payload(self, **kw):
        p = {"session_id": "s1", "hook_event_name": "Stop", "cwd": self.root, "stop_hook_active": False,
             "last_assistant_message": "I changed some code."}
        p.update(kw)
        return p

    def fault_recs(self, frag=None, mode="open"):
        """The `claim-main-stop` records of the fault log under the test root (the proof the fault happened, now that open mode prints nothing)."""
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == "claim-main-stop" and r["mode"] == mode and (frag is None or frag in r["msg"] or frag in r["exc_type"])]

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HEADLESS_GOAL")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(extra or {})
        return e

    def run_hook(self, payload, env=None, raw=None, timeout=30):
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=self.env(env), timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/allow-note no longer print a user-only systemMessage;
    # failure was "sorted(obj) == ['decision','reason','systemMessage']"; verdict: TEST-WRONG;
    # evidence: SID-009 M3 (systemMessage only on a fault note), M1 (reason line 1 is the head); action: test edited.
    def block_of(self, out, lost_note=False):
        obj = json.loads(out)
        self.assertEqual(sorted(obj), ["decision", "reason", "systemMessage"] if lost_note else ["decision", "reason"], out)
        self.assertEqual(obj["decision"], "block")
        self.assertTrue(obj["reason"].startswith("claim-main-stop: blocked ("), out)
        return obj

    def note_of(self, out):
        """W7 F-16: an accepted decision blocks nothing and prints nothing; the `[exec]` note is recorded as a `hook.note` `allow-note` event."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/allow-note no longer print a user-only systemMessage;
        # failure was "systemMessage object expected, got empty stdout"; verdict: TEST-WRONG;
        # evidence: SID-009 M4 (a pass prints nothing), M3; action: test edited.
        self.assertEqual(out, "")
        evs = self.note_events("allow-note")
        self.assertTrue(evs and "[exec]" in evs[-1]["detail"], evs)
        return evs[-1]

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
    def test_a_pending_claim_blocks_with_the_json_block_and_writes_the_hold_rows(self):
        self.failed()
        obj = self.block_of(self.run_hook(self.payload()))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py block system is None, the shell's fallback systemMessage has no cause;
        # failure was "False is not true : {'decision': 'block', 'reason': 'claim-main-stop: blocked (notice) ..."; verdict: TEST-WRONG;
        # evidence: SID-009 M3, claim-main-stop.py:43; action: test edited.
        self.assertTrue(obj["reason"].startswith("claim-main-stop: blocked (notice)"), obj)
        self.assertIn("c1", obj["reason"])
        self.assertEqual(self.kinds()[-4:], ["handed_to_main", "hold_opened_main", "ladder_requested", "main_block"])
        mb = self.rows()[-1]
        self.assertEqual((mb["owner"], mb["data"]), (MAIN, {"target": "main", "n": 1, "cause": "notice", "headless": False}))
        self.assertNotIn("hookSpecificOutput", json.dumps(obj))
        self.assertEqual(self.block_of(self.run_hook(self.payload()))["reason"].split(" \u2014 ")[0], "claim-main-stop: blocked (reminder)")
        self.assertEqual(self.rows()[-1]["data"]["n"], 2)

    def test_live_background_task_spends_no_block(self):
        self.failed()
        bg = [{"id": "b1", "status": "running"}]
        for _ in range(3):
            self.assertEqual(self.run_hook(self.payload(background_tasks=bg)), "")
        self.assertNotIn("main_block", self.kinds())
        # HOOK-CHANGE-TRIAGE hook-message-contract: the block head line moved from systemMessage into reason (line 1 of the M1 text);
        # failure was "KeyError: 'systemMessage'" at this slice assertion once the hook stopped printing the user-only copy; verdict: TEST-WRONG (the test read the wrong field for the same head text);
        # evidence: claim-main-stop.py:42-44 (out holds decision and reason, systemMessage only for a fault note) and SID-009 M1; action: test edited.
        self.assertEqual(self.block_of(self.run_hook(self.payload(background_tasks=[{"id": "b1", "status": "completed"}])))["reason"][:25], "claim-main-stop: blocked ")
        self.assertEqual(self.kinds().count("main_block"), 1)

    def test_live_background_task_still_records_a_decision(self):
        self.failed()
        self.run_hook(self.payload())
        bg = [{"id": "b1", "status": "running"}]
        self.note_of(self.run_hook(self.payload(background_tasks=bg, last_assistant_message=carrier(record()))))
        self.assertEqual(self.kinds()[-2:], ["decision", "exec_block"])

    def _transcript(self, launches):
        """A main transcript with one launch result per `(agent id, seconds ago)`."""
        path = os.path.join(self.root, "main.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for aid, ago in launches:
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - ago))
                f.write(json.dumps({"type": "user", "timestamp": ts, "message": {"content": [
                    {"type": "tool_result", "content": "Async agent launched successfully.\nagentId: %s" % aid}]}}) + "\n")
        return path

    def test_expired_old_monitor_alone_blocks(self):
        self.failed()
        tp = self._transcript([("bgold", 1900)])
        bg = [{"id": "bgold", "status": "running"}]
        self.block_of(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)))
        self.assertEqual(self.kinds().count("main_block"), 1)

    def test_newer_live_id_keeps_the_skip_past_an_old_monitor(self):
        self.failed()
        tp = self._transcript([("bgold", 1900), ("bgnew", 100)])
        bg = [{"id": "bgold", "status": "running"}, {"id": "bgnew", "status": "running"}]
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)), "")
        self.assertNotIn("main_block", self.kinds())

    def test_old_launch_beyond_default_tail_still_expires(self):
        self.failed()
        tp = self._transcript([("bgold", 1900)])
        with open(tp, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "assistant", "message": {"content": "x" * 900000}}) + "\n")   # > 512 KB after the launch record
        bg = [{"id": "bgold", "status": "running"}]
        self.block_of(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)))
        self.assertEqual(self.kinds().count("main_block"), 1)

    def test_expired_monitor_still_records_a_decision(self):
        self.failed()
        self.run_hook(self.payload())
        tp = self._transcript([("bgold", 1900)])
        bg = [{"id": "bgold", "status": "running"}]
        self.note_of(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp, last_assistant_message=carrier(record()))))
        self.assertEqual(self.kinds()[-2:], ["decision", "exec_block"])

    def test_unreadable_transcript_keeps_the_skip(self):
        self.failed()
        bg = [{"id": "bgold", "status": "running"}]
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=os.path.join(self.root, "missing.jsonl"))), "")
        self.assertNotIn("main_block", self.kinds())

    def _bg_seen_path(self):
        return os.path.join(L.ledger_dir(self.root), "bg-seen.s1.json")

    def test_unknown_launch_skip_is_recorded_and_stamped(self):
        self.failed()
        tp = self._transcript([("other", 10)])               # a transcript that never names `bgx`: its launch time is unknown
        bg = [{"id": "bgx", "status": "running"}]
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)), "")
        evs = self.note_events("allow-note")
        # HOOK-CHANGE-TRIAGE 2026-11-28: claim-main-stop.py records one allow-note when the bg skip rests on an unknown launch time and stamps first-seen;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-main-stop.py _bg_seen and the bg-skip launch-unknown note; action: none, test added.
        self.assertTrue(evs and "bg-skip launch-unknown ids=bgx" in evs[-1]["detail"], evs)
        with open(self._bg_seen_path(), encoding="utf-8") as fh:
            self.assertEqual(list(json.load(fh)), ["bgx"])
        self.assertNotIn("main_block", self.kinds())
        self.run_hook(self.payload(background_tasks=[{"id": "bgx", "status": "completed"}]))
        self.assertIn("main_block", self.kinds())

    def test_unknown_launch_skip_ends_at_the_first_seen_bound(self):
        self.failed()
        tp = self._transcript([("other", 10)])
        bg = [{"id": "bgx", "status": "running"}]
        with open(self._bg_seen_path(), "w", encoding="utf-8") as fh:
            json.dump({"bgx": time.time() - 100}, fh)         # positive control: first seen 100 s ago keeps the skip
        # HOOK-CHANGE-TRIAGE 2026-11-28: claim-main-stop.py carries the first-seen time of the newest running id into the T5_bg_hold_s bound;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: _valid_pause.py bg_bound_left_newest first_seen; action: none, test added.
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)), "")
        self.assertNotIn("main_block", self.kinds())
        with open(self._bg_seen_path(), "w", encoding="utf-8") as fh:
            json.dump({"bgx": time.time() - 1900}, fh)        # first seen past T5_bg_hold_s: the skip ends and the normal C3 path blocks
        self.block_of(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)))
        self.assertEqual(self.kinds().count("main_block"), 1)

    def test_first_seen_state_is_cleared_when_no_task_runs(self):
        self.failed()
        tp = self._transcript([("other", 10)])
        bg = [{"status": "running"}]                          # no id: the positional id `bg#0`
        with open(self._bg_seen_path(), "w", encoding="utf-8") as fh:
            json.dump({"bg#0": time.time() - 1900}, fh)       # stale first-seen time left by an earlier id-less task
        # HOOK-CHANGE-TRIAGE 2026-11-28 check-review: claim-main-stop.py drops bg-seen.<session>.json at a Stop with no running task;
        # failure was "none (new coverage)": a stale `bg#0` entry made the next id-less task's skip end at once; verdict: ADDED;
        # evidence: claim-main-stop.py _bg_seen_clear (state lifecycle); action: none, test added.
        self.run_hook(self.payload(background_tasks=[{"id": "x", "status": "completed"}]))
        self.assertFalse(os.path.exists(self._bg_seen_path()))
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)), "")
        self.assertEqual(self.kinds().count("main_block"), 1)    # only the Stop with no running task blocked; the fresh id-less skip held

    def test_bg_seen_write_prunes_stale_files_of_other_sessions(self):
        self.failed()
        d = L.ledger_dir(self.root)
        stale, fresh = os.path.join(d, "bg-seen.old.json"), os.path.join(d, "bg-seen.new.json")
        for p in (stale, fresh):
            with open(p, "w", encoding="utf-8") as fh:
                json.dump({"bgz": 1}, fh)
        old = time.time() - 8 * 86400
        os.utime(stale, (old, old))                           # past the 7-day bound; `fresh` keeps its current mtime
        tp = self._transcript([("other", 10)])
        bg = [{"id": "bgx", "status": "running"}]
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg, transcript_path=tp)), "")
        # HOOK-CHANGE-TRIAGE 2026-11-28: claim-main-stop.py prunes bg-seen.<other session>.json files older than 7 days when it writes its own;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-main-stop.py _bg_seen_prune; action: none, test added.
        self.assertTrue(os.path.exists(self._bg_seen_path()))     # the current session's own file was written and kept
        self.assertFalse(os.path.exists(stale))
        self.assertTrue(os.path.exists(fresh))

    def test_bg_seen_prune_keeps_the_current_sessions_old_file(self):
        self.failed()
        tp = self._transcript([("other", 10)])
        bg = [{"id": "bgx", "status": "running"}]
        with open(self._bg_seen_path(), "w", encoding="utf-8") as fh:
            json.dump({"bgx": time.time() - 100}, fh)
        old = time.time() - 8 * 86400
        os.utime(self._bg_seen_path(), (old, old))            # the current session's file is old by mtime but is never pruned
        other = os.path.join(L.ledger_dir(self.root), "bg-seen.old.json")
        with open(other, "w", encoding="utf-8") as fh:
            json.dump({"bgz": 1}, fh)
        os.utime(other, (old, old))                           # positive control: the same age on another session's file is pruned
        bg2 = bg + [{"id": "bgy", "status": "running"}]       # a new id changes the state, so the file is written and the prune runs
        self.assertEqual(self.run_hook(self.payload(background_tasks=bg2, transcript_path=tp)), "")
        # HOOK-CHANGE-TRIAGE 2026-11-28: claim-main-stop.py never prunes the file of the current session;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-main-stop.py _bg_seen_prune; action: none, test added.
        self.assertTrue(os.path.exists(self._bg_seen_path()))
        self.assertFalse(os.path.exists(other))

    def test_s5_C12_two_blockers_one_stop(self):
        self.failed()
        out = self.run_hook(self.payload(stop_hook_active=True, last_assistant_message="[ralph-loop] unfinished"))   # another blocker's text
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py fallback systemMessage has no cause after the kind;
        # failure was "False is not true (systemMessage startswith 'claim-main-stop: blocked (notice) '"; verdict: TEST-WRONG;
        # evidence: claim-main-stop.py:43; SID-009 M3; action: test edited.
        self.assertTrue(self.block_of(out)["reason"].startswith("claim-main-stop: blocked (notice)"))
        self.assertEqual(self.kinds().count("main_block"), 1)

    def test_a_decision_in_the_payload_text_is_recorded_and_executed(self):
        self.failed()
        self.run_hook(self.payload())
        self.note_of(self.run_hook(self.payload(last_assistant_message=carrier(record()))))
        self.assertEqual(self.kinds()[-2:], ["decision", "exec_block"])
        f = F.fold(self.rows(), time.time())
        self.assertEqual((f.claims["c1"].decided, f.claims["c1"].state), ("fix-full", "AWAITING_MAIN"))
        self.assertEqual(self.run_hook(self.payload()), "")                                # E04 through the real hook

    def test_the_carrier_falls_back_to_the_transcript_and_a_gap_is_recorded_once(self):
        self.failed()
        self.run_hook(self.payload())
        path = os.path.join(self.root, "t.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": carrier(record())}]}}) + "\n")
        p = self.payload(transcript_path=path)
        del p["last_assistant_message"]
        self.note_of(self.run_hook(p))
        self.assertNotIn("hook_gap", self.kinds())
        self.failed("c2")
        p2 = self.payload()
        del p2["last_assistant_message"]
        self.block_of(self.run_hook(p2))                                                  # no field, no transcript: D02
        self.block_of(self.run_hook(p2))
        gaps = [r for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertEqual([r["data"].get("what") for r in gaps], ["last_assistant_message"])

    def test_headless_runs_record_the_decision_and_do_not_block_for_it(self):
        self.failed()
        self.run_hook(self.payload())
        out = self.run_hook(self.payload(last_assistant_message=carrier(record())), env={"LAIATH_HEADLESS_GOAL": "1"})
        self.assertEqual(out, "")
        self.assertEqual(self.kinds()[-2:], ["decision", "exec_skipped"])
        self.assertTrue(self.rows()[-1]["data"]["headless"])

    def test_s5_G02_allow_prints_nothing(self):
        self.assertEqual(self.run_hook(self.payload()), "")                                   # no ledger at all
        self.failed("c1")
        self.add("declared", "c2", self.t0, {"text": "x", "claim_kind": "other"})
        self.assertEqual(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S5:{int(time.time()) + 600}"}), "")


class TestEntry(HookCase):
    def test_s5_A01_session_id_unreadable_is_spooled_never_in_a_ledger(self):
        self.failed()
        n = len(self.rows())
        for sid in (None, "", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(session_id=sid)), "")
        self.assertEqual(len(self.rows()), n)
        names = os.listdir(L.ledger_dir(self.root))
        self.assertFalse([x for x in names if x.startswith("None") or x.startswith("nosession")], names)
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            gaps = [json.loads(x) for x in f if x.strip()]
        self.assertTrue([g for g in gaps if g.get("kind") == "field_unreadable" and g.get("what") == "session_id" and g.get("session") is None], gaps)

    def test_s5_A02_subagent_stop_is_ignored(self):
        self.failed()
        n = len(self.rows())
        for aid in ("a7", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(agent_id=aid, agent_type="debug")), "")
        self.assertEqual(len(self.rows()), n)

    def test_s5_A09_no_ledger_file_writes_nothing_and_creates_none(self):
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertFalse(os.path.exists(L.ledger_path(self.root, "s1")))
        self.assertFalse(os.path.exists(os.path.join(L.ledger_dir(self.root), "s1.lock")))

    def test_the_kill_switch_allows_and_records_flag_off_once(self):
        self.failed()
        env = {"CLAIM_GATE_BYPASS": f"S5:{int(time.time()) + 600}"}
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload(), env=env), "")
        k = self.kinds()
        self.assertEqual((k.count("flag_off"), k.count("main_block")), (1, 0))
        self.assertEqual(self.rows()[-1]["data"]["slice"], "S5")
        self.block_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}))
        self.block_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": "S5:not-a-time"}))
        self.assertIn("bypass", self.kinds())


class TestFailOpen(HookCase):
    def test_garbage_stdin_fails_open_visibly_or_silently_never_with_context(self):
        for raw in (b"", b"not json", b"[1]", b"null", b"5", b"\xff\xfe\x00", b'{"session_id": "s1"', b"{" * 100000):
            self.only_system_message(self.run_hook(None, raw=raw.decode("latin-1")))

    def test_s5_A10_an_injected_fault_fails_open_with_a_system_message_only(self):
        self.failed()
        out = self.run_hook(self.payload(), env={"LAIATH_HOOK_FAULT": "claim-main-stop"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("HookFault")), 1)          # the injected fault happened: one open record (a silent pass leaves none)
        self.assertEqual(self.kinds().count("main_block"), 0)

    def test_a_ledger_that_is_a_directory_fails_open_visibly(self):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        os.mkdir(L.ledger_path(self.root, "s1"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        out = self.run_hook(self.payload())
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs()), 1)                     # the directory-as-ledger fault is in the log, not printed

    def test_s5_A06_a_lock_timeout_allows_writes_no_row_and_is_spooled(self):
        self.failed()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            t = time.time()
            self.assertEqual(self.run_hook(self.payload()), "")
            self.assertLess(time.time() - t, 12)
        finally:
            os.close(fd)
        self.assertEqual(len(self.rows()), n)
        self.block_of(self.run_hook(self.payload()))
        self.assertIn("lock_timeout", self.kinds())

    def test_s5_A07_a_kill_by_the_timeout_leaves_no_block_and_prints_nothing(self):
        # the runner's timeout kills the hook while it HOLDS the session lock and decides (the decision is paused there): nothing is
        # printed, no row is written, the death releases the lock and the next Stop starts from an intact ledger (R4-F-2)
        self.failed()
        n = len(self.rows())
        wrapper = os.path.join(self.root, "pause_wrapper_a07.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(PAUSE_WRAPPER)
        marker = os.path.join(self.root, "reached-a07")
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        proc = subprocess.Popen([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, "decide", marker, HOOK], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env())
        try:
            proc.stdin.write(json.dumps(self.payload()).encode())
            proc.stdin.close()
            for _ in range(300):
                if os.path.exists(marker) or proc.poll() is not None:
                    break
                time.sleep(0.05)
            self.assertTrue(os.path.exists(marker), proc.stderr.read().decode() if proc.poll() is not None else "no marker")
            self.assertIsNone(proc.poll())
            probe = os.open(lock, os.O_RDWR)
            try:
                with self.assertRaises(BlockingIOError):                              # the hook holds the lock: not a kill while it waits
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        self.assertEqual(out, "")
        self.assertEqual(len(self.rows()), n)
        self.block_of(self.run_hook(self.payload()))                                 # the next Stop starts from an intact ledger

    def test_a_hook_killed_while_it_waits_for_a_held_lock_writes_nothing(self):
        self.failed()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            proc = subprocess.Popen([sys.executable, "-I", "-S", HOOK], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, env=self.env())
            proc.stdin.write(json.dumps(self.payload()).encode())
            proc.stdin.close()
            time.sleep(1)
            self.assertIsNone(proc.poll())                                      # waiting for the lock inside its budget
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        finally:
            os.close(fd)
        self.assertEqual(out, "")
        self.assertEqual(len(self.rows()), n)
        self.block_of(self.run_hook(self.payload()))                             # the next Stop starts from an intact ledger

    def test_a_torn_ledger_tail_is_cut_and_the_hold_still_decides(self):
        self.failed()
        with open(L.ledger_path(self.root, "s1"), "ab") as f:
            f.write(b'{"seq": 99, "kind": "decl')
        self.block_of(self.run_hook(self.payload()))
        self.assertEqual(self.kinds()[-1], "main_block")


PAUSE_WRAPPER = """
import os, runpy, sys, time
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
import _claim_stop as ST
point, marker, hook = sys.argv[2], sys.argv[3], sys.argv[4]
def pause():
    open(marker, "w").close()
    time.sleep(120)
if point == "decide":
    _orig = ST.stop_decision
    def stop_decision(*a, **k):
        pause()
        return _orig(*a, **k)
    ST.stop_decision = stop_decision
else:
    def _write_batch(root, session, last, specs):
        with open(L.ledger_path(root, session), "ab") as f:                # the append is in progress: half of a row is on disk
            f.write(b'{"seq": 99, "kind": "main_bl')
            f.flush()
            os.fsync(f.fileno())
        pause()
    L._write_batch = _write_batch
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""


FAIL_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
def _write_batch(*a, **k):
    raise RuntimeError("boom-xyz")
L._write_batch = _write_batch
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""


class TestRoundOneFixes(HookCase):
    def test_r1_c5_a_blank_agent_id_is_main_and_a_non_blank_one_is_a_subagent(self):
        # R1-C-5: the shell and `_claim_stop._is_subagent` agree on a blank id (main), a str that is not blank, or any other type (a subagent)
        self.failed()
        n = len(self.rows())
        for aid in ("a7", " x ", 0, False, 5, {}, []):
            self.assertEqual(self.run_hook(self.payload(agent_id=aid)), "", repr(aid))
        self.assertEqual(len(self.rows()), n)
        for aid in ("", "  \t\n", None):                                      # a blank or absent id is the main thread
            self.assertEqual(self.block_of(self.run_hook(self.payload(agent_id=aid)))["reason"].split(":")[0], "claim-main-stop", repr(aid))
        self.assertGreater(len(self.rows()), n)

    def test_r1_c5_a_failed_spool_write_is_said_in_the_system_message_of_an_allow(self):
        # R1-C-5: an allow whose spool line could not be written ends in the visible HOOK-ERROR, never in silence
        self.failed()
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        os.mkdir(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))               # the spool is a directory: the append fails
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the lost spool line stays in the fault log and telemetry; action: test edited.
        self.assertEqual(self.run_hook(self.payload(session_id=5)), "")
        self.assertEqual(len(self.fault_recs("gap field_unreadable")), 1)

    def test_r1_c5_a_failed_spool_write_rides_with_the_block_and_the_decision_is_kept(self):
        self.failed()
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        p = self.payload()
        del p["last_assistant_message"]                                           # the carrier is unreadable: the shell spools a gap
        os.mkdir(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/_error_out/allow-note print no user-only text;
        # failure was "KeyError: 'systemMessage' startswith blocked (notice)"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for the fault note, stripped), claim-main-stop.py:43-44; action: test edited.
        obj = self.block_of(self.run_hook(p), lost_note=True)
        self.assertTrue(obj["reason"].startswith("claim-main-stop: blocked (notice)"), obj)
        self.assertTrue(obj["systemMessage"].startswith("HOOK-ERROR claim-main-stop record-lost: "), obj)   # the lost-record note alone, stripped
        self.assertIn("gap field_unreadable", obj["systemMessage"])
        self.assertIn("c1", obj["reason"])                                          # the block itself is whole
        self.assertEqual(self.kinds()[-1], "main_block")

    def test_r1_c1_the_helper_import_failure_exits_zero_and_says_so(self):
        import shutil
        d = os.path.join(self.root, "lonely")
        os.mkdir(d)
        lone = os.path.join(d, "claim-main-stop.py")
        shutil.copy(HOOK, lone)                                                           # no _hook_errors.py beside it: the import fails
        r = subprocess.run([sys.executable, "-I", "-S", lone], input=b"{}", capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        msg = json.loads(r.stdout.decode())["systemMessage"]
        self.assertTrue(msg.startswith("HOOK-ERROR claim-main-stop helper-import "), msg)

    def test_r1_c1_a_failed_append_is_named_in_the_hook_error_and_prints_no_block(self):
        self.failed()
        wrapper = os.path.join(self.root, "fail_wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(FAIL_WRAPPER)
        r = subprocess.run([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK], input=json.dumps(self.payload()).encode(),
                           capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(r.stdout.decode().strip(), "")                                  # fail open: no block, no text
        self.assertEqual(len(self.fault_recs("boom-xyz")), 1)                            # the first error of the transaction is in the fault log

    def one_object(self, out):
        """R1-w7fixa-3: stdout is ONE JSON document (not two lines, each its own object): `json.loads` of the whole text parses."""
        self.assertEqual(len(out.strip().splitlines()), 1, out)
        return json.loads(out)

    def run_in_process(self, fn):
        """Load the hook as a module, run `fn(mod)` with stdout captured and the error log in the temp root; returns the text printed (SystemExit is the hook's exit)."""
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location("claim_main_stop_w7fixa3", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        buf = io.StringIO()
        old = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        old_proj = os.environ.get("CLAUDE_PROJECT_DIR")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        os.environ["CLAUDE_PROJECT_DIR"] = self.root                                   # record_note writes its telemetry event under the project dir
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    fn(mod)
                except SystemExit as e:
                    self.assertEqual(e.code, 0)
        finally:
            if old is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old
            if old_proj is None:
                os.environ.pop("CLAUDE_PROJECT_DIR", None)
            else:
                os.environ["CLAUDE_PROJECT_DIR"] = old_proj
        return buf.getvalue()

    def test_r1_w7fixa_3_a_note_and_a_failed_append_ride_in_one_json_object(self):
        out = self.run_in_process(lambda mod: mod._error_out(RuntimeError("boom-xyz"), {"hook_event_name": "Stop"}, None, "[exec] carry it out"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/_error_out/allow-note print no user-only text;
        # failure was "['systemMessage'] expected, stdout empty"; verdict: TEST-WRONG;
        # evidence: SID-009 M3/M4, claim-main-stop.py:43-44,48-54,57-85; action: test edited.
        self.assertEqual(out, "")                                                           # open-mode fault and note: nothing printed
        evs = self.note_events("allow-note")
        self.assertTrue(evs and "[exec] carry it out" in evs[-1]["detail"], evs)             # the note is kept in telemetry
        self.assertEqual(len(self.fault_recs("boom-xyz")), 1)                                # the error is in the fault log

    def test_r1_w7fixa_3_a_note_and_a_lost_spool_record_ride_in_one_json_object(self):
        import types
        fake = types.SimpleNamespace(take_failures=lambda: ["spool write failed: gaps"])

        def go(mod):
            old = sys.modules.get("_claim_ledger")
            sys.modules["_claim_ledger"] = fake
            try:
                mod._lost_records({"hook_event_name": "Stop"}, None, "[exec] carry it out")
            finally:
                if old is None:
                    sys.modules.pop("_claim_ledger", None)
                else:
                    sys.modules["_claim_ledger"] = old
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/_error_out/allow-note print no user-only text;
        # failure was "['systemMessage'] expected, stdout empty"; verdict: TEST-WRONG;
        # evidence: SID-009 M3/M4, claim-main-stop.py:43-44,48-54,57-85; action: test edited.
        self.assertEqual(self.run_in_process(go), "")
        evs = self.note_events("allow-note")
        self.assertTrue(evs and "[exec] carry it out" in evs[-1]["detail"], evs)
        self.assertEqual(len(self.fault_recs("spool write failed")), 1)

    def test_r1_w7fixa_3_every_output_path_is_one_object_or_nothing(self):
        # the plain allow, the plain note and the block each print exactly one line
        self.failed()
        out = self.run_hook(self.payload())
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/_error_out/allow-note print no user-only text;
        # failure was "['decision','reason','systemMessage'] expected"; verdict: TEST-WRONG;
        # evidence: SID-009 M3/M4, claim-main-stop.py:43-44,48-54,57-85; action: test edited.
        self.assertEqual(sorted(self.one_object(out)), ["decision", "reason"])
        out = self.run_hook(self.payload(last_assistant_message=carrier(record())))
        self.assertEqual(out, "")                                                           # the plain note prints nothing (telemetry)
        self.assertEqual(self.run_hook(self.payload()), "")

    def test_r1_c1_emit_block_says_the_system_message_of_the_decision_else_one_from_the_kind(self):
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location("claim_main_stop_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-main-stop.py emit_block/_error_out/allow-note print no user-only text;
        # failure was "{'decision','reason','systemMessage': want} mismatch"; verdict: TEST-WRONG;
        # evidence: SID-009 M3, claim-main-stop.py:42-44; action: test edited.
        for result, note, want in (({"reason": "r", "kind": "notice"}, "", None),
                                   ({"reason": "r", "kind": "notice", "system": "claim-audit: special"}, " tail", "tail")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.emit_block(result, note)
            exp = {"decision": "block", "reason": "r"}
            if want:
                exp["systemMessage"] = want
            # HOOK-CHANGE-TRIAGE hook-message-contract: emit_block adds systemMessage only when a closed fault note is passed, so the expected dict is built per case;
            # failure was "{'decision','reason'} != {'decision','reason','systemMessage'}" for the case with no note; verdict: TEST-WRONG (the old fixed dict assumed a systemMessage on every block);
            # evidence: claim-main-stop.py:43-44 (note.strip() gate) and SID-009 M3; action: test edited.
            self.assertEqual(json.loads(buf.getvalue()), exp)

    def test_r1_c6_b_truncate_torn_cuts_a_torn_tail_keeps_a_whole_row_and_refuses_a_fifo(self):
        # R1-C-6b: the append guard itself, unit level: an unparseable tail is cut, a whole row without its newline only gets one,
        # and a FIFO at the ledger path raises at once (a plain open would block the hook for good)
        import signal
        d = os.path.join(self.root, "torn")
        os.mkdir(d)
        path = os.path.join(d, "t.jsonl")
        whole = b'{"a":1}\n'
        with open(path, "wb") as f:
            f.write(whole + b'{"seq": 99, "kind": "main_bl')
        L._truncate_torn(path)
        with open(path, "rb") as f:
            self.assertEqual(f.read(), whole)
        fifo = os.path.join(d, "f.jsonl")
        os.mkfifo(fifo)

        def _hang(*_a):
            raise AssertionError("_truncate_torn blocked on a FIFO")
        old = signal.signal(signal.SIGALRM, _hang)
        signal.alarm(5)
        try:
            with self.assertRaises(OSError):
                L._truncate_torn(fifo)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    def test_r1_c6_a_kill_after_the_lock_is_held_leaves_the_ledger_intact(self):
        # R1-C-6: the kill comes while the hook HOLDS the lock, at two points: inside the decision and in the middle of the append
        # (half a row already on disk); the next Stop cuts the torn tail and holds from an intact ledger
        self.failed()
        wrapper = os.path.join(self.root, "pause_wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(PAUSE_WRAPPER)
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        for point in ("decide", "append"):
            n = len(self.rows())
            marker = os.path.join(self.root, "reached-" + point)
            proc = subprocess.Popen([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, point, marker, HOOK], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env())
            try:
                proc.stdin.write(json.dumps(self.payload()).encode())
                proc.stdin.close()
                for _ in range(300):
                    if os.path.exists(marker) or proc.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(os.path.exists(marker), proc.stderr.read().decode() if proc.poll() is not None else "no marker")
                self.assertIsNone(proc.poll())
                probe = os.open(lock, os.O_RDWR)
                try:
                    with self.assertRaises(BlockingIOError):                           # the hook holds the lock: this is not a kill while it waits
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finally:
                    os.close(probe)
                proc.kill()
                out = proc.stdout.read().decode()
                proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
                proc.stderr.close()
            self.assertEqual(out, "", point)
            self.assertEqual(len(self.rows()), n, point)                              # no whole row of the killed Stop (a torn tail is no row)
            probe = os.open(lock, os.O_RDWR)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)                      # the dead process released it
            finally:
                os.close(probe)
        obj = self.block_of(self.run_hook(self.payload()))                           # the next Stop starts from an intact ledger and holds at block 1
        # HOOK-CHANGE-TRIAGE hook-message-contract: _claim_stop.py block system is None, the shell's fallback systemMessage has no cause;
        # failure was "False is not true : {'decision': 'block', 'reason': 'claim-main-stop: blocked (notice) ..."; verdict: TEST-WRONG;
        # evidence: SID-009 M3, claim-main-stop.py:43; action: test edited.
        self.assertTrue(obj["reason"].startswith("claim-main-stop: blocked (notice)"), obj)
        self.assertEqual(self.rows()[-1]["data"]["n"], 1)

    def test_r1_c7_the_real_reconcile_runs_from_the_transcript_path_of_the_payload(self):
        # R1-C-7 and R1-A-7: a launch with no verdict older than reconcile_s is scanned through `<transcript without .jsonl>/subagents`
        old = time.time() - 300                                                   # older than reconcile_s (120), inside the round deadline (600)
        self.add("declared", "c1", old, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", old + 1, {"round": 1})
        self.add("reviewer_launched", "c1", old + 2, {"round": 1, "revision": 1, "launcher": "x", "vote": True})
        transcript = os.path.join(self.root, "main.jsonl")
        os.makedirs(os.path.join(self.root, "main", "subagents"))
        self.run_hook(self.payload(transcript_path=transcript))
        scanned = [r for r in self.rows() if r["kind"] == "reconciled"]
        self.assertTrue(scanned, self.kinds())
        self.assertEqual({r["data"]["outcome"] for r in scanned}, {"none_found"})
        self.assertEqual(len(scanned), len(set((r["claim_id"], r["data"].get("round")) for r in scanned)))

    def test_r1_c7_without_a_transcript_path_nothing_is_scanned(self):
        old = time.time() - 300
        self.add("declared", "c1", old, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", old + 1, {"round": 1})
        self.add("reviewer_launched", "c1", old + 2, {"round": 1, "revision": 1, "launcher": "x", "vote": True})
        os.makedirs(os.path.join(self.root, "main", "subagents"))
        for tp in (None, 5, os.path.join(self.root, "main")):
            self.run_hook(self.payload(transcript_path=tp))
        self.assertNotIn("reconciled", self.kinds())

    def test_r1_a1_a_carrier_with_nothing_pending_writes_nothing_through_the_hook(self):
        self.add("declared", "c1", self.t0, {"text": "x", "claim_kind": "other", "label": "c1"})
        self.add("dispatched", "c1", self.t0 + 1, {"round": 1})
        for i in range(2):
            self.add("verdict", "c1", self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})
        n = len(self.rows())
        for text in (carrier(record("c1")), carrier(record("ghost")), "```claim-decisions\n{broken\n```\n"):
            self.assertEqual(self.run_hook(self.payload(last_assistant_message=text)), "")
        self.assertEqual(len(self.rows()), n)


class TestRepeatKeyFollowsTheLeadKind(HookCase):
    """The repeat shaping keys on the id in line 1 of the block. That id is the lead kind, so two blocks of one cause share a key whatever
    extra sections ride along, and two blocks with different lead kinds keep different keys."""

    BAD = {"claim_id": "c1", "options": [OPT], "chosen": "defer"}                              # chosen is not among the options
    DUPLICATE = {"claim_id": "c1", "options": [OPT, {**OPT, "cost": "M"}], "chosen": "fix-full"}    # one option listed twice
    REPEAT_FILE = os.path.join(REPO_ROOT, ".laiath", ".option-pipeline", "hook-repeat", "claim-main-stop.json")

    def env(self, extra=None):
        e = super().env(extra)
        e["LAIATH_CLAIM_AUDIT"] = "full"
        e["LAIATH_HOOK_REPEAT_OFF"] = "0"                     # run_tests.py switches the repeat form off for every test file; this class needs it on
        e.update(extra or {})
        return e

    def run_steps(self, steps):
        """Run the hook once per step (a callable that prepares the ledger, or None, and the last message text) with one session id and
        one project dir; return the parsed reply of each run (`{}` for an allow)."""
        outs = []
        for prepare, text in steps:
            if prepare:
                prepare()
            raw = self.run_hook(self.payload(last_assistant_message=text))
            outs.append(json.loads(raw) if raw else {})
        return outs

    def unshaped_decisions(self, steps, setup):
        """The decision of each step run in a fresh project dir with the repeat form off: the first-run decision of the same payloads."""
        saved = (self.root, self.env)
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath", "telemetry"))
            self.root = root
            self.env = lambda extra=None: {**HookCase.env(self, extra), "LAIATH_CLAIM_AUDIT": "full", "LAIATH_HOOK_REPEAT_OFF": "1"}
            try:
                setup()
                return [o.get("decision") for o in self.run_steps(steps)]
            finally:
                self.root, self.env = saved

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat-key helper check_case: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the helper asserts the unshaped decisions and the repeat state files;
    # action: tests added, no earlier assertion changed.
    def check_case(self, steps, setup):
        """Run `steps` with the repeat form on and return the replies' text. The checkout's own repeat state is not touched, the project dir's
        is written, and every decision equals the decision of the same payloads run unshaped."""
        before = os.stat(self.REPEAT_FILE).st_mtime_ns if os.path.exists(self.REPEAT_FILE) else None
        want = self.unshaped_decisions(steps, setup)
        setup()
        outs = self.run_steps(steps)
        after = os.stat(self.REPEAT_FILE).st_mtime_ns if os.path.exists(self.REPEAT_FILE) else None
        self.assertEqual(before, after)
        self.assertTrue(os.path.exists(os.path.join(self.root, ".laiath", ".option-pipeline", "hook-repeat", "claim-main-stop.json")))
        self.assertEqual([o.get("decision") for o in outs], want)
        self.assertEqual(want, ["block"] * len(steps))
        return [o["reason"] for o in outs]

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat-key helper assertDelta: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the helper asserts the delta form head, size and one NEXT line;
    # action: tests added, no earlier assertion changed.
    def assertDelta(self, reason, lead):
        self.assertTrue(reason.startswith(f"claim-main-stop: blocked again ({lead}) "), reason)
        self.assertLessEqual(len(reason.encode("utf-8")), 850, reason)
        self.assertEqual(len([ln for ln in reason.splitlines() if ln.startswith("NEXT:")]), 1, reason)

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat-key helper assertFull: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: the helper asserts the full form head and size;
    # action: tests added, no earlier assertion changed.
    def assertFull(self, reason, lead):
        self.assertTrue(reason.startswith(f"claim-main-stop: blocked ({lead}) "), reason)
        self.assertGreater(len(reason.encode("utf-8")), 850, reason)

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat key of a lead kind: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the full or delta form for its block pair;
    # action: tests added, no earlier assertion changed.
    def test_a_blocked_stop_keeps_one_next_line_in_the_repeat_form(self):
        """Two identical blocks: the second is the delta form, within 850 bytes, with one NEXT line (as before the lead kind change)."""
        unknown = {**self.BAD, "claim_id": "c9"}
        first, second = self.check_case([(None, carrier(unknown)), (None, carrier(unknown))], lambda: self.failed())
        self.assertFull(first, "rejected")
        self.assertDelta(second, "rejected")

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat key of a lead kind: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the full or delta form for its block pair;
    # action: tests added, no earlier assertion changed.
    def test_different_lead_kinds_keep_different_repeat_keys(self):
        """A rejected block, then a block whose lead is a notice for a new claim: the second is the full form."""
        first, second = self.check_case([(None, carrier(self.BAD)), (lambda: self.failed("c2"), "I changed some code.")], lambda: self.failed())
        self.assertFull(first, "rejected")
        self.assertFull(second, "notice")

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat key of a lead kind: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the full or delta form for its block pair;
    # action: tests added, no earlier assertion changed.
    def test_one_lead_kind_with_different_extra_sections_shares_one_repeat_key(self):
        """Two blocks led by the refusal, the first with a notice section, the second with other sections after it: the second is the delta form."""
        two = lambda: (self.failed("c1"), self.failed("c2"))                                       # noqa: E731
        refused_c2 = {**self.BAD, "claim_id": "c2"}
        first, second = self.check_case([(None, carrier(self.BAD)), (None, carrier(record("c1"), refused_c2))], two)
        self.assertIn("[notice]", first)
        self.assertFull(first, "rejected")
        self.assertDelta(second, "rejected")

    # HOOK-CHANGE-TRIAGE 2026-11-30 repeat key of a lead kind: _claim_stop.py line 1 of a main stop block now carries the lead kind, which the repeat shaping keys on;
    # failure was "none (new coverage)"; verdict: ADDED; evidence: this test pins the full or delta form for its block pair;
    # action: tests added, no earlier assertion changed.
    def test_one_lead_kind_with_different_refusal_causes_shares_one_repeat_key(self):
        """A second refusal with another cause is the delta form too: its NEXT line stays and its refused-claim payload line is dropped (the existing behaviour)."""
        first, second = self.check_case([(None, carrier(self.BAD)), (None, carrier(self.DUPLICATE))], lambda: self.failed())
        self.assertFull(first, "rejected")
        self.assertDelta(second, "rejected")
        self.assertTrue(any(ln.startswith("c1 refused (chosen_missing)") for ln in first.splitlines()), first)
        self.assertFalse(any(ln.startswith("c1 refused (") for ln in second.splitlines()), second)


class TestRegistration(unittest.TestCase):
    def test_settings_register_the_stop_hook_once(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            canary = json.load(f)
        entries = [h for g in canary["hooks"]["Stop"] for h in g["hooks"] if "claim-main-stop.py" in _reg_text(h)]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["timeout"], S.schema()["constants"]["hook_timeouts_s"]["claim-main-stop"])
        self.assertEqual(entries[0]["timeout"], 20)
        self.assertIn("python -I -S", _reg_text(entries[0]))
        self.assertTrue(_reg_text(entries[0]).endswith(' -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-main-stop.py'), _reg_text(entries[0]))
        self.assertIn("PreToolUse", canary["hooks"])                              # the S1 entries stay


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
