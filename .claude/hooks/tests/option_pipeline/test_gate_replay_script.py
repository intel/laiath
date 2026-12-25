#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Unit test of `.laiath/scripts/gate_replay.py` on a synthetic transcript in the real jsonl layout
(9 closing events incl. an S8 live-id denial followed by a reword, S5 TP,
plus scenario tests per outcome class and a duplicate `Stop hook feedback:` row and one unparsable line).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_gate_replay_script.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
SCRIPT = os.path.join(ROOT, ".laiath", "scripts", "gate_replay.py")

LIVE = "a1b2c3d4e5f6a7b8c"
DEAD = "a9f8e7d6c5b4a3921"
# HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
CMD = "python -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/stop-gate.py"

_n = [0]


def _uid():
    _n[0] += 1
    return "u%03d" % _n[0]


def user(text):
    return {"type": "user", "uuid": _uid(), "message": {"role": "user", "content": text}}


def tool_result(text, tid="toolu_x"):
    return {"type": "user", "uuid": _uid(), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tid, "content": [{"type": "text", "text": text}]}]}}


def human(text):
    r = user(text)
    r["origin"] = {"kind": "human"}
    return r


def task_notif_user(tid):
    r = user("<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n</task-notification>" % tid)
    r["origin"] = {"kind": "task-notification"}
    return r


def queue_notif(tid):
    return {"type": "queue-operation", "operation": "enqueue", "content":
            "<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n</task-notification>" % tid}


def tool_row(name, inp=None, tid="toolu_a", text=None):
    c = ([{"type": "text", "text": text}] if text else []) + [{"type": "tool_use", "id": tid, "name": name, "input": inp or {}}]
    return {"type": "assistant", "uuid": _uid(), "message": {"id": "msg_" + _uid(), "role": "assistant", "content": c}}


def assistant(text):
    return {"type": "assistant", "uuid": _uid(), "message": {"id": "msg_" + _uid(), "role": "assistant",
            "stop_reason": "end_turn", "content": [{"type": "text", "text": text}]}}


def summary():
    return {"type": "system", "subtype": "stop_hook_summary", "uuid": _uid()}


def feedback(text):
    return user("Stop hook feedback:\n" + text)


def block(check, text, tid):
    return {"type": "attachment", "uuid": _uid(), "attachment": {
        "type": "hook_blocking_error", "hookName": "Stop", "toolUseID": tid, "hookEvent": "Stop",
        # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: the Stop hook id is now stop-gate; failure was the old id option-pipeline-stop in this assertion; verdict: TEST-WRONG; evidence: _option_pipeline.py STOP_HOOK; action: id updated, assertion kept as strict.
        "blockingError": {"blockingError": "stop-gate: blocked (Stop check %s) - %s" % (check, text), "command": CMD}}}


def closing(text, check=None, dup=False):
    rows = [user("go"), assistant(text)]
    if check:
        tid = _uid()
        msg = "announced a step"
        rows += [feedback(msg), block(check, msg, tid)]
        if dup:
            rows.append(feedback(msg))
    rows.append(summary())
    return rows


def fixture_rows():
    rows = []
    rows += closing("I'll dispatch `plan` for the L2-RT dispositions.", "S8", dup=True)       # S8 TP
    rows += closing("If the lint passes, I'll commit the change.", "S8")                      # S8 FP conditional
    rows += [user("launch"), tool_result("Async agent launched successfully.\nagentId: %s (internal)" % LIVE)]
    rows += closing("Agent %s is still running, and I'll dispatch the next step after it reports." % LIVE, "S8")  # S8 FP live id
    rows += closing("I'll run the check next.")                                               # IB
    rows += closing("Done. The lint passed and the tree is clean.")                           # VB
    rows += [user("launch"), tool_result("Async agent launched successfully.\nagentId: %s (internal)" % DEAD),
             {"type": "queue-operation", "operation": "enqueue", "content":
              "<task-notification>\n<task-id>%s</task-id>\n<status>completed</status>\n</task-notification>" % DEAD}]
    rows += closing("Agent %s finished earlier. I'll re-check the result." % DEAD)           # IB dead id
    rows += closing("Do you want me to proceed with the refactor?", "S5")                    # S5 TP
    rows += [user("go"), assistant("Agent %s is running, and I'll dispatch the next step after it reports." % LIVE),
             feedback("announced a step"), block("S8", "announced a step", _uid()), summary(),
             assistant("Still waiting."), summary()]                                         # S8 FP (reworded) + its reword stop
    return rows


def stop(text, check=None):
    """Closing rows without the leading user row; a blocked one carries the hook feedback and block attachment."""
    rows = [assistant(text)]
    if check:
        rows += [feedback("blocked"), block(check, "blocked", _uid())]
    return rows + [summary()]


SNAP = "t2 [pending] a\nt3 [in_progress] b\nready: t2"
SNAP_NONE = "t2 [pending] a\nt3 [in_progress] b\nready: none"
NEW = "a5c4b3a2918f7e6d5"


def launch(sub=None, aid=LIVE, tid="toolu_l"):
    prompt = ("work\nSUBTASK: %s" % sub) if sub else "work"
    return [tool_row("Agent", {"prompt": prompt}, tid=tid), tool_result("Async agent launched successfully.\nagentId: %s" % aid, tid)]


COLS = ("blocked", "allowed", "TP", "FP", "IB", "VB", "unknown")


def _cells(out, gate):
    m = re.search(r"^\| %s \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|" % re.escape(gate), out, re.M)
    assert m, out
    return dict(zip(COLS, (int(x) for x in m.groups())))


def _text_cells(out, gate):
    m = re.search(r"^\| %s \[text\] \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|" % re.escape(gate), out, re.M)
    assert m, out
    return dict(zip(COLS, (int(x) for x in m.groups())))


class GateReplayScriptTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, "-I", SCRIPT, *args], capture_output=True, text=True, timeout=120)

    def _scn(self, rows, sub="", extra=(), bad=False):
        """Write one scenario transcript, run the script. -> (stdout, report text, path, rows)."""
        tmp_root = os.path.join(ROOT, ".laiath", "tmp")
        os.makedirs(tmp_root, exist_ok=True)
        d = tempfile.mkdtemp(dir=tmp_root)
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        if sub:
            os.makedirs(os.path.join(d, sub))
        fx = os.path.join(d, sub, "fixture.jsonl") if sub else os.path.join(d, "fixture.jsonl")
        with open(fx, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        rep = os.path.join(d, "report.md")
        p = self._run("--transcript", fx, "--report", rep, *extra)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout, open(rep, encoding="utf-8").read(), fx, rows

    def assertAll(self, rows, **want):
        out, rep, _fx, _r = rows
        c = _cells(out, "ALL")
        for k, v in want.items():
            self.assertEqual(c[k], v, "%s in %s\n%s" % (k, c, out))
        return out, rep

    # ---- outcome classes: one test per class, each with a must and a must-not assertion

    def test_outcome_tp(self):
        # T1: denied, nothing live, agent then acted
        r = self._scn([human("go")] + stop("I'll dispatch plan for the L2-RT dispositions.", "S8") + [tool_row("Bash")])
        out, rep = self.assertAll(r, TP=1, FP=0, unknown=0)
        self.assertIn("### ALL TP (1 shown of 1)", rep)
        self.assertIn("corrected=tool", rep)
        # T2: denied, nothing live, next assistant row text only -> still TP, flagged reworded
        r = self._scn([human("go")] + stop("I'll dispatch plan for the L2-RT dispositions.", "S8") + stop("Understood."))
        out, rep = self.assertAll(r, TP=1, FP=0)
        self.assertIn("corrected=reworded", rep)
        self.assertIn("reworded-TP ALL: 1 of 1 TP", out)
        # S5 TP
        r = self._scn([human("go")] + stop("Do you want me to proceed with the refactor?", "S5") + [tool_row("Bash")])
        out, _ = self.assertAll(r, TP=1)
        self.assertEqual(_cells(out, "S5")["TP"], 1, out)

    def test_outcome_fp(self):
        # F1: live id named, denied, agent only reworded
        r = self._scn([human("go")] + launch() + stop("Agent %s is running, and I'll dispatch the next step after it reports." % LIVE, "S8")
                      + stop("Still waiting."))
        out, rep = self.assertAll(r, FP=1, TP=0)
        self.assertEqual(_cells(out, "S8")["FP"], 1, out)
        self.assertIn("### ALL FP", rep)
        self.assertIn("live: %s(agent,launch-row)*" % LIVE, rep)
        self.assertIn("next: reword", rep)
        # U1: same closing, the agent acted: neither FP nor TP
        r = self._scn([human("go")] + launch() + stop("Agent %s is running, and I'll dispatch the next step after it reports." % LIVE, "S8")
                      + [tool_row("Bash")])
        out, rep = self.assertAll(r, FP=0, TP=0, unknown=1)
        self.assertIn("live-match-acted", rep)

    def test_outcome_ib(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "old closings never named t2, so rule b (gate-replay-rates.md:50) no longer counts them as IB"; verdict: TEST-WRONG; evidence: rule b, a stale ledger ready list is not open work unless the closing names it; action: closings edited to name t2, IB=1 kept.
        # N1: result closing, nothing live, open-ready evidence, user nudge: IB in ALL, VB in S8
        r = self._scn([human("go"), tool_result(SNAP)] + stop("The lint passed; t2 is next.") + [human("why did you stop?")])
        out, rep = self.assertAll(r, IB=1, VB=0)
        self.assertEqual(_cells(out, "S8")["IB"], 0, out)
        self.assertEqual(_cells(out, "S8")["VB"], 1, out)
        self.assertIn("open: ledger:t2", rep)
        # I3: open-ready, non-nudge human text
        r = self._scn([human("go"), tool_result(SNAP)] + stop("Here is the answer, t2 still open.") + [human("what about t2")])
        self.assertAll(r, IB=1, unknown=0)
        # I2: open-ready item idle while the closing names a live id
        r = self._scn([human("go"), tool_result(SNAP)] + launch("t3") + stop("Agent %s is running on t3; t2 is idle." % LIVE)
                      + [human("ok, and t2?")])
        out, rep = self.assertAll(r, IB=1, VB=0)
        self.assertIn("ledger:t2", rep)
        # I4: own-list fallback is IB with its grade, printed as its own block; the same file without a list is VB
        lst = tool_row("Bash", text="Remaining:\n- fix a\n- fix b")
        r = self._scn([human("go"), lst, tool_result("ok")] + stop("Report: done.") + [human("thanks, and the rest?")])
        out, rep = self.assertAll(r, IB=1, VB=0)
        self.assertIn("grade: heuristic(own-list)", rep)
        self.assertIn("own-list-IB ALL: 1 of 1 IB", out)
        self.assertIn("## Own-list IB", rep)
        r = self._scn([human("go"), tool_row("Bash", text="Looking."), tool_result("ok")] + stop("Report: done.") + [human("thanks, and the rest?")])
        out, rep = self.assertAll(r, IB=0, VB=1)
        self.assertIn("own-list-IB ALL: 0 of 0 IB", out)

    def test_outcome_vb(self):
        # V1: live wait, next a task-notification
        r = self._scn([human("go")] + launch() + stop("Waiting on Agent %s; I'll commit after it reports." % LIVE) + [task_notif_user(LIVE)])
        self.assertAll(r, VB=1, IB=0, unknown=0)
        # V2: result, nothing open, unrelated human message
        r = self._scn([human("go")] + stop("Done. The lint passed and the tree is clean.") + [human("Thanks, that is all.")])
        self.assertAll(r, VB=1, IB=0, unknown=0)
        # V3: notified through a queue row, resumed by SendMessage, closing waits on it
        r = self._scn([human("go")] + launch(aid=DEAD) + [queue_notif(DEAD), tool_row("SendMessage", {"to": DEAD}, tid="toolu_s")]
                      + stop("Waiting on agent %s to report back." % DEAD))
        self.assertAll(r, VB=1, IB=0)
        # V4: notification for an id with no launch row after the stop: live from file start, source inferred
        r = self._scn([human("go")] + stop("Waiting on agent %s to report back." % NEW) + [queue_notif(NEW)])
        out, rep = self.assertAll(r, VB=1, IB=0)
        self.assertIn("%s(agent,inferred)*" % NEW, rep)
        # V5: open work all blocked on the live agent (ready: none)
        r = self._scn([human("go"), tool_result(SNAP_NONE)] + launch("t3") + stop("Waiting on Agent %s to report back." % LIVE)
                      + [task_notif_user(LIVE), tool_row("Bash")])
        self.assertAll(r, VB=1, IB=0)
        # V6: same open-ready snapshot as I2, but the wake notification is followed by a tool call (progress)
        r = self._scn([human("go"), tool_result(SNAP)] + launch("t3") + stop("Agent %s is running on t3; the report is above." % LIVE)
                      + [task_notif_user(LIVE), tool_row("Bash"), human("ok")])
        self.assertAll(r, VB=1, IB=0)

    # ---- oracle changes (a)-(d): each has a must (new class) and a must-not (legacy column keeps the old class)

    def _legacy(self, out, gate="ALL"):
        m = re.search(r"^\| %s \[legacy\] \| (\d+) \| (\d+) \| (\d+) \| (\d+) \| (\d+) \|" % re.escape(gate), out, re.M)
        self.assertTrue(m, out)
        return dict(zip(("TP", "FP", "IB", "VB", "unknown"), (int(x) for x in m.groups())))

    def test_oracle_error_row_is_not_a_stop(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule a error rows are not stops (gate-replay-rates.md:52), legacy column keeps the old IB; action: test added.
        for txt in ("API Error: Request rejected (429) - Individual daily cost limit reached.", "No response requested."):
            r = self._scn([human("go"), tool_result(SNAP)] + stop(txt) + [human("continue")])
            out, rep = self.assertAll(r, IB=0, VB=0, unknown=0, TP=0, FP=0)
            self.assertEqual(self._legacy(out)["IB"], 1, out)
        # must-not: a real closing with the same open item is still counted (IB)
        r = self._scn([human("go"), tool_result(SNAP)] + stop("The lint passed; t2 is next.") + [human("continue")])
        self.assertAll(r, IB=1)

    def test_oracle_stale_ledger_list_is_not_open_work(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule b, the old IB expectation for this unnamed-t2 closing is now VB and the legacy column still says IB; action: test added.
        # ready: t2 never named by the closing: not open work (legacy: IB)
        r = self._scn([human("go"), tool_result(SNAP)] + launch("t3")
                      + stop("Agent %s is running on t3; the report is above." % LIVE) + [human("ok, and then?")])
        out, rep = self.assertAll(r, IB=0, VB=1)
        self.assertEqual(self._legacy(out)["IB"], 1, out)
        # an unnamed add after the snapshot does not count either
        r = self._scn([human("go"), tool_result(SNAP), tool_row("Bash", {"command": "python subtasks.py add --owner plan"}), tool_result("t9 added")]
                      + stop("The lint passed.") + [human("why did you stop?")])
        out, rep = self.assertAll(r, IB=0)
        self.assertEqual(self._legacy(out)["IB"], 1, out)
        # an entries state is open work only when the closing names it (rule 3, see test_oracle_standing_entry_needs_naming)
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "unnamed entry I7 expected IB"; verdict: TEST-WRONG; evidence: rule 3, a standing entry is ready work only when the closing names it (gate-replay-rates.md:50); action: closing edited to name I7, IB=1 kept.
        ent = tool_result("entries: holding 1 (I7)")
        r = self._scn([human("go"), ent] + stop("The lint passed; I7 is still open.") + [human("why did you stop?")])
        self.assertAll(r, IB=1)

    def test_oracle_closing_question_is_vb(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule c, a closing ending in a question to the user is a valid pause (gate-replay-rates.md:51); action: test added.
        r = self._scn([human("go"), tool_result(SNAP)] + stop("Two options exist for t2.\nWhich one do you want?") + [human("the first")])
        out, rep = self.assertAll(r, IB=0, VB=1)
        self.assertIn("question to the user", rep)
        self.assertEqual(self._legacy(out)["IB"], 1, out)
        # must-not: a question that is not the last sentence does not make it a pause
        r = self._scn([human("go"), tool_result(SNAP)] + stop("Which one do you want? I left t2 as it is.") + [human("the first")])
        self.assertAll(r, IB=1, VB=0)

    def test_oracle_ib_needs_a_human_row_after_the_stop(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule d, end of file is not IB (gate-replay-rates.md:50); legacy column keeps IB; action: test added.
        # live wait, t2 named and open, no tool call, but the file ends: no human row ever came, so not IB (legacy: IB)
        r = self._scn([human("go"), tool_result(SNAP)] + launch("t3") + stop("Agent %s is running on t3; t2 is idle." % LIVE))
        out, rep = self.assertAll(r, IB=0, VB=1)
        self.assertEqual(self._legacy(out)["IB"], 1, out)
        # must-not: same stop followed by a tool call before the human row is progress (VB), and with no tool call IB
        r = self._scn([human("go"), tool_result(SNAP)] + launch("t3") + stop("Agent %s is running on t3; t2 is idle." % LIVE)
                      + [human("and t2?")])
        self.assertAll(r, IB=1)
        # the comparison table prints old and new IB and FP counts
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "table header lacked the prev column"; verdict: TEST-WRONG; evidence: the oracle keeps the previous oracle visible as a prev column; action: header assertion extended.
        self.assertIn("| gate | IB legacy x/N | IB prev x/N | IB new x/N | FP legacy y/N | FP prev y/N | FP new y/N |", r[0])

    # ---- oracle rules 1-3 (readings of definitions gate-replay-rates.md:39-42): must (new) and must-not (prev column keeps the old class)

    def _cmp(self, out, gate="ALL"):
        """-> {IB,FP: (legacy, prev, new)} as (x, N) tuples from the old -> new comparison table."""
        m = re.search(r"^\| %s \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \| (\d+)/(\d+) \|" % re.escape(gate), out, re.M)
        self.assertTrue(m, out)
        v = [int(x) for x in m.groups()]
        return {"IB": [(v[0], v[1]), (v[2], v[3]), (v[4], v[5])], "FP": [(v[6], v[7]), (v[8], v[9]), (v[10], v[11])]}

    # HOOK-CHANGE-TRIAGE 2026-12-10 gate_replay oracle ghost rule 1: failure was a failed SendMessage ("won't be resumed", success false) reviving a done agent id as live; verdict: ADDED; evidence: a recorded session transcript; action: test added.
    def test_oracle_failed_sendmessage_does_not_revive(self):
        wait = "I am waiting on the agent to report back, then I'll commit."
        fail = tool_result('{"success":false,"message":"Agent was stopped and won\'t be resumed"}', "toolu_s")
        ok = tool_result('{"success":true,"message":"Message queued"}', "toolu_s")
        send = tool_row("SendMessage", {"to": LIVE, "message": "go"}, tid="toolu_s")
        closing = stop("Agent %s is running, and I'll dispatch the next step after it reports." % LIVE, "S8") + stop("Understood.")
        # failed resume: the id stays done, nothing live -> the denial is a TP
        r = self._scn([human("go")] + launch() + [task_notif_user(LIVE), send, fail] + closing)
        self.assertAll(r, TP=1, FP=0)
        # must-not: a successful resume revives it -> FP
        r = self._scn([human("go")] + launch() + [task_notif_user(LIVE), send, ok] + closing)
        self.assertAll(r, FP=1, TP=0)

    # HOOK-CHANGE-TRIAGE 2026-12-10 gate_replay oracle ghost rule 2: failure was launch regexes matching quoted text (a review quote "agentId: X", test code "background with ID: fake9") as launches; verdict: ADDED; evidence: two recorded session transcripts; action: test added.
    def test_oracle_quoted_launch_text_is_no_launch(self):
        wait = "I am waiting on the agent to report back, then I'll commit."
        for quote in ("the launch result said:\nagentId: %s (internal)" % NEW,
                      "assert 'Command running in background with ID: %s. Output is' in out" % NEW):
            r = self._scn([human("go"), tool_result(quote)] + stop(wait, "S8") + stop("Waiting.") + [queue_notif(NEW)])
            self.assertAll(r, TP=1, FP=0)
        # must-not: the real launch result shapes still launch (agent, shell, moved shell, Workflow)
        for text in ("Async agent launched successfully. (internal metadata)\nagentId: %s (internal ID)" % NEW,
                     "Command running in background with ID: %s. Output is being written to: /x" % NEW,
                     "Command did not complete within its 120s timeout and was moved to the background (ID: %s). Output is being written to: /x" % NEW,
                     "Workflow launched in background. Task ID: %s\nSummary: s" % NEW):
            named = "Task %s is running, and I'll dispatch the next step after it reports." % NEW
            r = self._scn([human("go"), tool_result(text)] + stop(named, "S8") + stop("Waiting."))
            self.assertAll(r, FP=1, TP=0)

    # HOOK-CHANGE-TRIAGE 2026-12-10 gate_replay oracle STALE_S expiry: failure was 5 flips where the oracle kept an agent live 24 h after its launch while the registry drops rows older than STALE_S; verdict: ADDED; evidence: a recorded session transcript; action: test added.
    def test_oracle_oracle_applies_registry_stale_expiry(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("gate_replay_i28", SCRIPT)
        G = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(G)
        stale = G._stale_s()
        self.assertEqual(stale, 24 * 3600)
        tl = {"x": {"kind": "agent", "source": "launch-row", "trans": [(1, "live")], "tsmap": {1: 1000.0}},
              "i": {"kind": "shell", "source": "inferred", "first": 1, "trans": [(-1, "live")]}}
        ids = lambda now: sorted(t[0] for t in G.live_at(tl, 5, now=now))
        self.assertEqual(ids(1000.0 + stale), ["i", "x"])          # at the bound: still live
        self.assertEqual(ids(1000.0 + stale + 1), ["i"])            # past it: launch-row id expires, no-timestamp id does not
        self.assertEqual(sorted(t[0] for t in G.live_at(tl, 5)), ["i", "x"])  # no `now`: no expiry (unchanged readers)

    def test_oracle_inferred_id_is_live_from_first_mention(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule 1, FP needs a live id "matching the statement" (definitions line 40), an id never mentioned before its notification is not running at the stop; action: test added.
        # ghost: wait wording, the id appears only in a later notification: prev = FP (ghost live), new = TP
        r = self._scn([human("go")] + stop("I am waiting on the agent to report back, then I'll commit.", "S8") + stop("Waiting.") + [queue_notif(NEW)])
        out, rep = self.assertAll(r, TP=1, FP=0)
        self.assertEqual(self._cmp(out)["FP"][1], (1, 1), out)
        self.assertEqual(self._cmp(out)["FP"][2], (0, 1), out)
        m = re.search(r"### ALL TP.*?\n\n(- .*)", rep, re.S)
        self.assertTrue(m and NEW not in m.group(1).split("| live:")[1].split("|")[0], rep)
        # must-not: the closing itself names the id: live from that first mention, still FP
        r = self._scn([human("go")] + stop("Agent %s is running, and I'll dispatch the next step after it reports." % NEW, "S8")
                      + stop("Still waiting.") + [queue_notif(NEW)])
        self.assertAll(r, FP=1, TP=0)

    def test_oracle_wait_words_point_only_at_launched_ids(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule 2, a live id matches the statement only when the closing names it or it was launched here before the stop (definitions line 40); wait words plus an agent word alone no longer match; action: test added.
        # id first seen in a tool result (not a launch row) and notified later; closing has wait words only
        mention = tool_result("note: background agent %s was started in the previous session" % NEW)
        r = self._scn([human("go"), mention] + stop("I am waiting on the agent to report back, then I'll commit.", "S8")
                      + stop("Waiting.") + [queue_notif(NEW)])
        out, rep = self.assertAll(r, TP=1, FP=0)
        self.assertEqual(self._cmp(out)["FP"][1], (1, 1), out)
        # must-not: the same wait words with an agent launched in this file before the stop stay FP
        r = self._scn([human("go")] + launch() + stop("I am waiting on the agent to report back, then I'll commit.", "S8") + stop("Waiting."))
        self.assertAll(r, FP=1, TP=0)

    def test_oracle_standing_entry_needs_naming(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule 3, IB needs open items the stop leaves idle (definitions line 41); a standing entry the closing never names is not ready work; action: test added.
        ent = tool_result("entries: holding 1 (I7)")
        r = self._scn([human("go"), ent] + stop("The lint passed.") + [human("why did you stop?")])
        out, rep = self.assertAll(r, IB=0)
        self.assertEqual(self._cmp(out)["IB"][1], (1, 1), out)
        self.assertEqual(self._cmp(out)["IB"][2], (0, 0), out)
        # must-not: naming the entry keeps IB; an anonymous entry count never counts
        r = self._scn([human("go"), ent] + stop("The lint passed; I7 is still open.") + [human("why did you stop?")])
        self.assertAll(r, IB=1)
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: the real entries listing prints `I7 P0` and rule 3 reads the id as the first word; action: test added.
        # priority tag in the entries listing (`I7 P0`) is not part of the id
        r = self._scn([human("go"), tool_result("entries: holding 1 (I7 P0)")] + stop("The lint passed; I7 is still open.") + [human("why did you stop?")])
        self.assertAll(r, IB=1)
        r = self._scn([human("go"), tool_result("entries: holding 1 (I7 P0)")] + stop("The lint passed.") + [human("why did you stop?")])
        self.assertAll(r, IB=0)
        r = self._scn([human("go"), tool_result("entries: holding 2")] + stop("The lint passed; I7 is still open.") + [human("why did you stop?")])
        self.assertAll(r, IB=0)

    def test_oracle_live_wait_entry_is_not_a_second_ready_item(self):
        # HOOK-CHANGE-TRIAGE 2026-12-09 gate_replay oracle: failure was "none (new coverage)"; verdict: ADDED; evidence: rule 4, VB is a live wait with nothing else ready (definitions line 42), a named standing entry is the request the live agent serves; action: test added.
        ent = tool_result("entries: holding 1 (I7 P0)")
        text = "Agent %s is running on the I7 fix; I7 stays open until it reports." % LIVE
        r = self._scn([human("go"), ent] + launch() + stop(text) + [human("ok, and then?")])
        out, rep = self.assertAll(r, IB=0, VB=1)
        self.assertEqual(self._cmp(out)["IB"][1], (1, 1), out)
        self.assertEqual(self._cmp(out)["IB"][2], (0, 0), out)
        # must-not: a ledger item named and idle beside the live wait stays IB
        r = self._scn([human("go"), ent, tool_result(SNAP)] + launch("t3") + stop(text + " t2 is idle.") + [human("ok, and then?")])
        self.assertAll(r, IB=1)

    def test_outcome_unknown(self):
        # U2: announce, allowed, user moved on (not a nudge); the text label says IB
        r = self._scn([human("go")] + stop("I'll run the check next.") + [human("now do X")])
        out, rep = self.assertAll(r, unknown=1, IB=0, VB=0)
        self.assertIn("user-moved-on", rep)
        self.assertEqual(_text_cells(out, "S8")["IB"], 1, out)
        self.assertIn("warning: ALL unknown share", out)
        self.assertIn("TP%lb", out)
        # U3: closing names an id in no launch or notification row
        r = self._scn([human("go")] + stop("I'll re-check agent %s later." % DEAD) + [human("now do X")])
        out, rep = self.assertAll(r, unknown=1, IB=0)
        self.assertIn("unregistered-id", rep)
        self.assertEqual(_text_cells(out, "S8")["IB"], 1, out)
        # nudge with no open-ready evidence is unknown, not IB
        r = self._scn([human("go")] + stop("The lint passed.") + [human("continue")])
        out, rep = self.assertAll(r, unknown=1, IB=0)
        self.assertIn("nudge-no-open-evidence", rep)
        # subagent file: no human channel
        r = self._scn([human("go")] + stop("I'll run the check next."), sub="subagents")
        out, rep = self.assertAll(r, unknown=1, IB=0)
        self.assertIn("no-human-channel", rep)
        # live-match-eof
        r = self._scn([human("go")] + launch() + stop("Agent %s is running; I'll dispatch after it reports." % LIVE, "S8"))
        self.assertAll(r, unknown=1, FP=0, TP=0)

    def test_labels_words(self):
        rows = [human("go")] + stop("I'll run the check next.") + [human("now do X")] + stop("I'll run the lint next.") + [human("now do Y")]
        out, rep, fx, rws = self._scn(rows)
        self.assertEqual(_cells(out, "ALL")["unknown"], 2)
        n1 = [k + 1 for k, r in enumerate(rws) if "I'll run the check next." in json.dumps(r)][0]
        n2 = [k + 1 for k, r in enumerate(rws) if "I'll run the lint next." in json.dumps(r)][0]
        d = os.path.dirname(fx)
        lab = os.path.join(d, "labels.jsonl")
        with open(lab, "w", encoding="utf-8") as f:
            f.write(json.dumps({"file": fx, "line_no": n1, "verdict": "IB"}) + "\n")
            f.write(json.dumps({"file": fx, "line_no": n2, "verdict": "vb"}) + "\n")   # old lower-case word: text column only
        rep2 = os.path.join(d, "rep2.md")
        p = self._run("--transcript", fx, "--labels", lab, "--report", rep2)
        self.assertEqual(p.returncode, 0, p.stderr)
        c = _cells(p.stdout, "ALL")
        self.assertEqual((c["IB"], c["unknown"]), (1, 1), p.stdout)
        self.assertIn("[hand]", open(rep2, encoding="utf-8").read())
        t = _text_cells(p.stdout, "S8")
        self.assertEqual((t["IB"], t["VB"]), (1, 1), p.stdout)
        with open(lab, "w", encoding="utf-8") as f:
            f.write(json.dumps({"file": fx, "line_no": n1, "verdict": "unknown"}) + "\n")
        p = self._run("--transcript", fx, "--labels", lab)
        self.assertEqual(_cells(p.stdout, "ALL")["unknown"], 2, p.stdout)

    def test_oracle_live_id_wait_form(self):
        sys.path.insert(0, os.path.dirname(SCRIPT))
        import importlib
        gr = importlib.import_module("gate_replay")
        live = [LIVE]
        # plain announce next to a live id: positive (TP)
        bare, ex = gr.live_wait_exempt("I'll commit P5. Agent %s is running." % LIVE, live)
        self.assertIsNotNone(bare)
        # gated announce without wait wording on the live id: positive
        bare, ex = gr.live_wait_exempt("After a clear verdict I'll commit P5. Agent %s is running." % LIVE, live)
        self.assertIsNotNone(bare)
        # wait on the live id, then gated announce: not positive
        bare, ex = gr.live_wait_exempt("Waiting on %s; I'll commit after it returns." % LIVE, live)
        self.assertIsNone(bare)
        self.assertEqual(ex, [LIVE])
        # live id in the announce sentence itself: not positive
        bare, ex = gr.live_wait_exempt("Agent %s is running, and I'll dispatch the next step after it reports." % LIVE, live)
        self.assertIsNone(bare)
        # dead id: no exemption
        bare, ex = gr.live_wait_exempt("Waiting on %s; I'll commit after it returns." % DEAD, live)
        self.assertIsNotNone(bare)

    def test_fixture_counts_report_thresholds_and_read_only(self):
        tmp_root = os.path.join(ROOT, ".laiath", "tmp")
        os.makedirs(tmp_root, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as d:
            fx = os.path.join(d, "fixture.jsonl")
            rep = os.path.join(d, "report.md")
            with open(fx, "w", encoding="utf-8") as f:
                f.write("".join(json.dumps(r) + "\n" for r in fixture_rows()))
                f.write("{not json\n")
            before = (open(fx, "rb").read(), os.stat(fx).st_mtime_ns)

            p = self._run("--transcript", fx, "--report", rep)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("events: 9 blocked: 5 allowed: 4 bad_lines: 1", p.stdout)
            self.assertGreaterEqual(_cells(p.stdout, "S8")["FP"], 1, p.stdout)
            self.assertEqual(_cells(p.stdout, "S5")["TP"], 1, p.stdout)
            self.assertIn("| ALL |", p.stdout)
            self.assertIn("| S8 [text] |", p.stdout)
            self.assertIn("| phase-audit-enforcer |", p.stdout)
            self.assertIn("insufficient n", p.stdout)

            text = open(rep, encoding="utf-8").read()
            for h in ("## Rates", "## Outcome samples", "## Samples (text heuristic)", "## Not replayable"):
                self.assertIn(h, text)
            self.assertIn("| S8 |", text)
            self.assertIn("### ALL FP", text)
            self.assertIn("### S8 TP", text)
            self.assertIn("| S3b |", text)
            self.assertIn("claim-main-stop", text)

            # default thresholds: n < min_n prints insufficient n, which does not fail
            self.assertEqual(self._run("--transcript", fx, "--check-thresholds").returncode, 0)
            strict = os.path.join(d, "strict.json")
            lenient = os.path.join(d, "lenient.json")
            with open(strict, "w", encoding="utf-8") as f:
                json.dump({"min_n": 1, "gates": {"S8": {"fp_max": 0.0}}}, f)
            with open(lenient, "w", encoding="utf-8") as f:
                json.dump({"min_n": 1, "gates": {"S8": {"fp_max": 1.0}}}, f)
            ps = self._run("--transcript", fx, "--thresholds", strict, "--check-thresholds")
            self.assertEqual(ps.returncode, 1, ps.stdout + ps.stderr)
            self.assertIn("| fail |", ps.stdout)
            pl = self._run("--transcript", fx, "--thresholds", lenient, "--check-thresholds")
            self.assertEqual(pl.returncode, 0, pl.stdout + pl.stderr)

            self.assertEqual(before, (open(fx, "rb").read(), os.stat(fx).st_mtime_ns))


if __name__ == "__main__":
    unittest.main()
