#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run-registry replay: a trimmed slice of a recorded session (`fixtures/run_registry_replay_session.jsonl`) is fed through the REAL recorder
(`run-registry-record.py`, one subprocess per launch/resume/shell/stop event); at every launch and completion time the live set from the
full-history transcript replay (A) must equal the live set from a 20-entry tail plus the registry rows up to that time (B).
Negative control: B without the registry rows differs from A at least once.

Termination: the only loops are over the fixture-derived `events` list (one subprocess each, no re-invocation) and the sorted `cuts`;
each subprocess is the recorder run once with a 60 s `timeout`.
Resume windows (an id resumed by SendMessage, no completion yet) are excluded from both sides: the transcript parsers do not read a
resume result, so A cannot know that run; B reporting it live is the registry's added value (asserted below).
Run with: python3 .claude/hooks/tests/run_tests.py --file .claude/hooks/tests/option_pipeline/test_run_registry_replay.py
"""
from __future__ import annotations

import bisect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as RR  # noqa: E402
import _subagent_live as L  # noqa: E402
import _valid_pause as VP  # noqa: E402

DECLARED = {"fixture_covers_agent_resume_shell_events", "agreement_at_every_cut_truncated_tail", "negative_control_without_registry_reports_diff"}
FIXTURE = os.path.join(TESTS_DIR, "fixtures", "run_registry_replay_session.jsonl")
RECORDER = os.path.join(HOOKS_DIR, "run-registry-record.py")
SID = "sess-rr-replay"
TAIL = 20
_NOTIF = re.compile(r"<task-id>([\w-]+)</task-id><status>([^<]*)</status>")
_STATE = {}


def _blocks(e):
    msg = e.get("message") or {}
    c = msg.get("content")
    return c if isinstance(c, list) else []


def load_entries():
    with open(FIXTURE, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def extract_events(entries):
    """[(ts, kind, id, payload-or-None, shell_text)] kinds: agent, resume, shell, done (a non-running notification)."""
    tumap, events = {}, []
    for e in entries:
        ts = L._epoch(e.get("timestamp"))
        if e.get("type") == "assistant":
            for b in _blocks(e):
                if b.get("type") == "tool_use":
                    tumap[b["id"]] = (b["name"], b.get("input") or {})
        elif e.get("type") == "user":
            for b in _blocks(e):
                if b.get("type") == "tool_result":
                    txt, name_in = b.get("content") or "", tumap.get(b.get("tool_use_id"), ("", {}))
                    m = re.match(r"Async agent launched successfully\.\s*agentId:\s*([\w-]+)", txt)
                    if m:
                        events.append((ts, "agent", m.group(1), {"tool_name": "Agent", "tool_input": name_in[1],
                                                                  "tool_response": {"status": "async_launched", "agentId": m.group(1)}}))
                    elif "resumedAgentId" in txt:
                        rid = json.loads(txt)["resumedAgentId"]
                        events.append((ts, "resume", rid, {"tool_name": "SendMessage", "tool_input": name_in[1],
                                                           "tool_response": {"success": True, "resumedAgentId": rid}}))
                    else:
                        m = re.search(r"ID:\s*([\w-]+)", txt)
                        if m:
                            events.append((ts, "shell", m.group(1), {"tool_name": "Bash", "tool_input": name_in[1], "tool_response": None}))
                elif b.get("type") == "text":
                    for i, st in _NOTIF.findall(b.get("text") or ""):
                        if st.strip().lower() != "running":
                            events.append((ts, "done", i, None))
        elif e.get("type") == "attachment":
            for i, st in _NOTIF.findall((e.get("attachment") or {}).get("prompt") or ""):
                if st.strip().lower() != "running":
                    events.append((ts, "done", i, None))
    return events


def run_recorder(root, payload):
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "SYSTEMROOT")}
    env["CLAUDE_PROJECT_DIR"] = root
    p = subprocess.run([sys.executable, "-I", "-S", RECORDER], input=json.dumps(payload).encode(), env=env, timeout=60,
                       capture_output=True)
    assert p.returncode == 0 and not p.stdout.strip(), (p.returncode, p.stdout, p.stderr)


def build():
    if _STATE:
        return _STATE
    d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
    os.makedirs(d, exist_ok=True)
    root = tempfile.mkdtemp(prefix="p18replay-", dir=d)
    entries = load_entries()
    events = extract_events(entries)
    outdir = os.path.join(root, "out")
    os.makedirs(outdir)
    agents, shells, stamped = set(), set(), []
    path = RR.path_of(root, SID)
    nlines = 0
    for ts, kind, rid, payload in events:               # bounded by len(events); one recorder subprocess per event
        if kind in ("agent", "resume"):
            agents.add(rid)
        if kind == "shell":
            shells.add(rid)
            payload["tool_response"] = {"stdout": "Command did not complete within its 120s timeout and was moved to the background (ID: %s). "
                                        "Output is being written to: %s." % (rid, os.path.join(outdir, rid + ".output")),
                                        "stderr": "", "interrupted": False}
        if kind == "done":
            if rid not in agents:
                continue
            payload = {"hook_event_name": "SubagentStop", "agent_id": rid}
        payload = dict(payload, session_id=SID)
        run_recorder(root, payload)
        n = sum(1 for _ in open(path, "rb")) if os.path.exists(path) else 0
        stamped.extend([ts] * (n - nlines))
        nlines = n
    with open(path, "rb") as f:
        raw = [json.loads(x) for x in f.read().splitlines() if x.strip()]
    assert len(raw) == len(stamped)
    for r, ts in zip(raw, stamped):
        r["ts"] = ts
    _STATE.update(root=root, entries=entries, events=events, rows=raw, outdir=outdir, shells=shells)
    return _STATE


def tearDownModule():
    if _STATE.get("root"):
        shutil.rmtree(_STATE["root"], True)


def live_set(entries, reg, now):
    ids = L.live_children(entries, [], {}, None, None, reg=reg or None)
    reg_ts = {i: r["ts"] for i, r in (reg or {}).items()}
    live, expired = VP._bound_ids(entries, ids, now, reg_ts)
    return set(live), set(expired)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = build()

    def test_declared_names(self):
        have = {n[5:] for n in dir(ReplayTests) if n.startswith("test_")}
        self.assertEqual(have - {"declared_names"}, DECLARED)

    def test_fixture_covers_agent_resume_shell_events(self):
        st = self.st
        kinds = {}
        for _ts, k, *_ in st["events"]:
            kinds[k] = kinds.get(k, 0) + 1
        for k in ("agent", "resume", "shell", "done"):
            self.assertGreaterEqual(kinds.get(k, 0), 1, k)
        self.assertLess(os.path.getsize(FIXTURE), 200 * 1024)
        raw = open(FIXTURE, encoding="utf-8").read()
        self.assertNotIn('"command"', raw)
        stamps = [L._epoch(e["timestamp"]) for e in st["entries"]]
        self.assertEqual(stamps, sorted(stamps))
        self.assertTrue({r["kind"] for r in st["rows"]} >= {"agent", "shell"})
        self.assertTrue(any(r.get("via") == "resume" for r in st["rows"]))
        self.assertTrue(any(r["ev"] == "stop" for r in st["rows"]))

    def _cuts(self):
        return sorted({ts for ts, *_ in self.st["events"]})

    def _compare(self, with_registry):
        st = self.st
        entries, stamps = st["entries"], [L._epoch(e["timestamp"]) for e in st["entries"]]
        events, outdir = st["events"], st["outdir"]
        reg_path = RR.path_of(st["root"], SID)
        shell_done = [(ts, rid) for ts, k, rid, _ in events if k == "done" and rid in st["shells"]]
        diffs, shown_live_resume, applied = [], 0, set()
        for cut in self._cuts():                        # bounded by the number of event timestamps
            for ts, rid in shell_done:
                if ts <= cut and rid not in applied:
                    applied.add(rid)
                    with open(os.path.join(outdir, rid + ".output"), "w") as f:
                        f.write("out\n[exited with code 0]\n")
            n = bisect.bisect_right(stamps, cut)
            full, tail = entries[:n], entries[max(0, n - TAIL):n]
            rows = [r for r in st["rows"] if r["ts"] <= cut]
            with open(reg_path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            a_live, a_exp = live_set(full, None, cut)
            reg = RR.live_rows(st["root"], SID, None, cut) if with_registry else {}
            b_live, b_exp = live_set(tail, reg, cut)
            window = set()
            for ts, k, rid, _ in events:
                if k == "resume" and ts <= cut and not any(k2 == "done" and r2 == rid and ts < t2 <= cut for t2, k2, r2, _ in events):
                    window.add(rid)
            if window & b_live:
                shown_live_resume += 1
            a, b = (a_live - a_exp - window), (b_live - a_exp - window)
            if a != b:
                diffs.append((cut, sorted(a ^ b)))
        return diffs, shown_live_resume

    def test_agreement_at_every_cut_truncated_tail(self):
        diffs, resumed = self._compare(True)
        self.assertEqual(diffs, [])
        self.assertGreaterEqual(resumed, 1)             # the registry sees resumed runs the transcript replay cannot

    def test_negative_control_without_registry_reports_diff(self):
        diffs, _ = self._compare(False)
        self.assertGreaterEqual(len(diffs), 1)


if __name__ == "__main__":
    unittest.main()
