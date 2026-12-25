#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V06 corpus oracle: 72 frozen real handbacks x decoupled record/status/ledger matrix.

The record is chosen independently of the handback text, so any prose read by a
consumer shows up as a cell mismatch. Consumers driven: ralph-loop (subprocess),
subtask-autoclose (subprocess), check-gate-enforcer (in-process).

    python -m pytest .claude/hooks/tests/test_verdict_corpus.py -q -s
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOOKS = HERE.parent
REPO = HERE.parents[2]
CORPUS = HERE / "fixtures" / "verdict_corpus.jsonl"
CORPUS_SHA = "4d514a55c4d8803788af06d9aecc40b2a70c3401cfd6dc9db95bfbeb7bcd2cf2"

FP_IDS = "HB05 HB06 HB08 HB14 HB15 HB17 HB21 HB26 HB40 HB42 HB46 HB48 HB53 HB56 HB70 HB34".split()
FF_IDS = ("HB01 HB12 HB18 HB19 HB49 HB52 HB54 HB57 HB60 HB61 HB64 HB67 "
          "HB20 HB51 HB55 HB58 HB65").split()

SHA = "ee479950" + "a" * 32
T0 = datetime(2026, 10, 15, 12, 0, 0, tzinfo=timezone.utc)
HEAD_TIME = datetime.fromisoformat("2026-10-01T12:00:00+00:00")
RECORDS = ("clear", "not_clear", "none")
GATE_RECORDS = ("clear", "not_clear", "escalate", "none")

sys.path.insert(0, str(REPO / ".laiath" / "scripts"))
sys.path.insert(0, str(HOOKS))


def iso(d):
    return d.isoformat().replace("+00:00", "Z")


def load_rows():
    return [json.loads(ln) for ln in CORPUS.read_bytes().decode("utf-8").splitlines() if ln.strip()]


ROWS = load_rows()


def write_record(td, mode, verdict, ts, gate_clear=True):
    rec = {"ts": ts, "mode": mode, "sha": SHA, "verdict": verdict,
           "reason": "corpus matrix cell record" if verdict != "clear" else "",
           "fix": [], "gate_clear": gate_clear, "dirty": False}
    with open(Path(td) / "check-verdicts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def make_root(tmp, row, verdict):
    """Temp repo + task dir + check transcript (prompt, row text as SubagentHandback)."""
    root = Path(tmp)
    (root / ".git").mkdir()
    td = root / ".laiath" / "tasks" / "t"
    td.mkdir(parents=True)
    (root / ".laiath" / ".current-task").write_text(".laiath/tasks/t")
    if verdict != "none":
        write_record(td, row["mode"], verdict, iso(T0 + timedelta(seconds=1)))
    prompt = f"Review.\nSUBTASK: t1\nCHECK-MODE: {row['mode']} {SHA}\n"
    lines = [{"type": "user", "timestamp": iso(T0), "message": {"content": prompt}},
             {"type": "assistant", "timestamp": iso(T0 + timedelta(seconds=2)), "message": {"content": [
                 {"type": "tool_use", "id": "hb", "name": "SubagentHandback",
                  "input": {"message": row["text"]}}]}}]
    tp = root / "agent.jsonl"
    tp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    ledger = root / "subtasks.json"
    ledger.write_text(json.dumps({"schema": "v1", "scope": "t", "next_id": 9,
                                  "items": {"t1": {"id": "t1", "status": "pending", "owner": "check"}}}))
    return root, tp, ledger


def run_ralph(row, verdict):
    with tempfile.TemporaryDirectory() as d:
        root, tp, _ = make_root(d, row, verdict)
        payload = {"hook_event_name": "SubagentStop", "agent_type": "check", "agent_id": "a1",
                   "cwd": str(root), "last_assistant_message": row["text"],
                   "agent_transcript_path": str(tp)}
        r = subprocess.run([sys.executable, str(HOOKS / "ralph-loop.py")], input=json.dumps(payload),
                           capture_output=True, text=True, encoding="utf-8")
        out = r.stdout.strip()
        if r.returncode != 0:
            raise AssertionError(f"ralph rc={r.returncode} {r.stderr[-300:]}")
        return "block" if out and json.loads(out).get("decision") == "block" else "allow"


def run_autoclose(row, verdict):
    """(status, evidence) of the ledger item after the stop."""
    with tempfile.TemporaryDirectory() as d:
        root, tp, ledger = make_root(d, row, verdict)
        payload = {"agent_type": "check", "agent_id": "a1", "stop_hook_active": False,
                   "agent_transcript_path": str(tp), "last_assistant_message": row["text"]}
        env = dict(os.environ, CLAUDE_PROJECT_DIR=str(root), LAIATH_SUBTASKS_FILE=str(ledger))
        r = subprocess.run([sys.executable, str(HOOKS / "subtask-autoclose.py")], input=json.dumps(payload),
                           capture_output=True, text=True, encoding="utf-8", env=env)
        if r.returncode != 0:
            raise AssertionError(f"autoclose rc={r.returncode} {r.stderr[-300:]}")
        it = json.loads(ledger.read_text())["items"]["t1"]
        return it["status"], it.get("evidence", "")


def autoclose_verdict(status, evidence):
    """The record verdict an autoclose outcome carries, 'held' or 'other'."""
    if status == "completed":
        suffix = f" {SHA[:12]}"
        for v in ("clear", "not_clear", "escalate"):
            if evidence.endswith(f" verdict={v} review{suffix}") or evidence.endswith(f" verdict={v} gate{suffix}"):
                return v
        return "other"
    return "held-NO-VERDICT" if "NO-VERDICT" in evidence else "held"


_spec = importlib.util.spec_from_file_location("check_gate_enforcer", HOOKS / "check-gate-enforcer.py")
ENF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ENF)


def run_enforcer(verdict, gate_clear, ledger_present):
    """'allow' or 'block' for one gate cell (fresh task dir => fresh block counter)."""
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        (td / "validation-status.json").write_text(json.dumps(
            {"head_commit": SHA, "summary": {"gate_ready": True, "gate_clear": gate_clear}}))
        items = {}
        if ledger_present:
            items = {"t3": {"owner": "check", "status": "completed", "ended_at": "2026-10-01T13:00:00Z",
                            "evidence": f"auto: check a1 returned verdict=clear gate {SHA[:12]}"}}
        (td / "subtasks.json").write_text(json.dumps({"next_id": 9, "items": items}))
        if verdict != "none":
            write_record(td, "gate", verdict, "2026-10-01T12:30:00Z", gate_clear=gate_clear)
        saved = (ENF._task_dir, ENF._head, ENF._head_time, ENF.PROJECT_DIR, sys.stdin,
                 os.environ.get("LAIATH_HEADLESS_GOAL"), ENF.RESULT_GATE_SKIPPED)
        # HOOK-CHANGE-TRIAGE 2026-12-18 RESULT_GATE_SKIPPED=True (65dc4f419) allows every gate_clear cell before the
        # record is read, so this oracle pins the verdict-check path it covers; skip mode is covered in
        # test_check_gate_enforcer.py. verdict: TEST-WRONG
        ENF.RESULT_GATE_SKIPPED = False
        ENF._task_dir, ENF._head, ENF._head_time = (lambda: td), (lambda: SHA), (lambda: HEAD_TIME)
        ENF.PROJECT_DIR = REPO
        sys.stdin = io.StringIO(json.dumps({"hook_event_name": "Stop"}))
        os.environ["LAIATH_HEADLESS_GOAL"] = "1"
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                try:
                    ENF.main()
                except SystemExit:
                    pass
        finally:
            ENF._task_dir, ENF._head, ENF._head_time, ENF.PROJECT_DIR, sys.stdin = saved[:5]
            ENF.RESULT_GATE_SKIPPED = saved[6]
            if saved[5] is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = saved[5]
        out = buf.getvalue().strip()
        return "block" if out and json.loads(out).get("decision") == "block" else "allow"


_CACHE = {}


def pmap(fn, items):
    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(fn, items))


def matrix():
    """All oracle cells, computed once."""
    if _CACHE:
        return _CACHE
    cells = [(r["id"], v) for r in ROWS for v in RECORDS]
    by_id = {r["id"]: r for r in ROWS}
    ralph = dict(zip(cells, pmap(lambda c: run_ralph(by_id[c[0]], c[1]), cells)))
    auto = dict(zip(cells, pmap(lambda c: run_autoclose(by_id[c[0]], c[1]), cells)))
    gate_cells = [(r["id"], v, gc, lp) for r in ROWS if r["mode"] == "gate"
                  for v in GATE_RECORDS for gc in (True, False) for lp in (True, False)]
    # the enforcer ignores the text; run per row anyway so a text read would show up
    enf = {c: run_enforcer(c[1], c[2], c[3]) for c in gate_cells}
    bad = []
    for (hid, v), res in ralph.items():
        if res != ("allow" if v != "none" else "block"):
            bad.append(("ralph", hid, v, res))
    for (hid, v), res in auto.items():
        want = v if v != "none" else "held-NO-VERDICT"
        if autoclose_verdict(*res) != want:
            bad.append(("autoclose", hid, v, res))
    for (hid, v, gc, lp), res in enf.items():
        want = "allow" if (v, gc, lp) == ("clear", True, True) else "block"
        if res != want:
            bad.append(("enforcer", hid, v, gc, lp, res))
    _CACHE.update(ralph=ralph, auto=auto, enf=enf, bad=bad, by_id=by_id)
    return _CACHE


def test_t1_frozen_fixture():
    # The pin was computed on a CRLF checkout; normalize line endings so the
    # freeze is independent of autocrlf (content changes still fail).
    raw = CORPUS.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert hashlib.sha256(raw).hexdigest() == CORPUS_SHA
    assert len(ROWS) == 72
    n = lambda mode, lab: sum(1 for r in ROWS if r["mode"] == mode and r["label"] == lab)
    assert (n("review", "clear"), n("review", "not_clear"), n("gate", "clear"), n("gate", "not_clear")) \
        == (27, 16, 19, 10)


def test_t2_decoupled_matrix():
    m = matrix()
    assert not m["bad"], m["bad"][:10]
    assert len(m["ralph"]) == 72 * 3 and len(m["auto"]) == 72 * 3
    assert len(m["enf"]) == 29 * 4 * 2 * 2


def label_outcomes():
    """Per-row consumer classification when the record equals the label (the PRD's 100%)."""
    m = matrix()
    out = {}
    for r in ROWS:
        lab = r["label"]
        ok = (m["ralph"][(r["id"], lab)] == "allow"
              and autoclose_verdict(*m["auto"][(r["id"], lab)]) == lab)
        if r["mode"] == "gate":
            allowed = m["enf"][(r["id"], lab, lab == "clear", True)] == "allow"
            ok = ok and allowed == (lab == "clear")
        out[r["id"]] = ok
    return out


def test_t2_label_match():
    res = label_outcomes()
    assert all(res.values()), [k for k, v in res.items() if not v]


def test_t3_prose_only_never_decides():
    """Same transcript, no record: ralph blocks, autoclose holds NO-VERDICT, enforcer blocks."""
    m = matrix()
    for r in ROWS:
        assert m["ralph"][(r["id"], "none")] == "block", r["id"]
        assert autoclose_verdict(*m["auto"][(r["id"], "none")]) == "held-NO-VERDICT", r["id"]
        if r["mode"] == "gate":
            assert m["enf"][(r["id"], "none", True, True)] == "block", r["id"]
    # rows whose prose carries a clear token still need the record
    tokens = [r["id"] for r in ROWS if "GATE-REVIEW-CLEAR" in r["text"] or "VALIDATION_FINISH" in r["text"]]
    assert tokens


def test_t4_regressions():
    m = matrix()
    by_id = m["by_id"]
    assert len(FP_IDS) == 16 and len(FF_IDS) == 17
    for hid in FP_IDS:  # old false PASS: a not_clear row; with its label record it must not pass
        r = by_id[hid]
        # HB34 is labelled clear (brief lists it with the FPs, but eval_result.txt does not): it is
        # asserted decoupled -- a not_clear record must still block whatever its prose says
        assert r["label"] == "not_clear" or hid == "HB34", hid
        assert autoclose_verdict(*m["auto"][(hid, "not_clear")]) == "not_clear", hid
        if r["mode"] == "gate":
            assert m["enf"][(hid, "not_clear", False, True)] == "block", hid
            assert m["enf"][(hid, "not_clear", True, True)] == "block", hid
    for hid in FF_IDS:  # old false FAIL: a clear row; with a clear record it passes
        r = by_id[hid]
        assert r["label"] == "clear", hid
        assert m["ralph"][(hid, "clear")] == "allow", hid
        st, ev = m["auto"][(hid, "clear")]
        assert st == "completed" and autoclose_verdict(st, ev) == "clear", hid
        if r["mode"] == "gate":
            assert m["enf"][(hid, "clear", True, True)] == "allow", hid


def test_z_summary():
    m = matrix()
    lo = label_outcomes()
    unconfirmed = [r["id"] for r in ROWS if r.get("label_conf") != "h"]
    prose_decided = sum(1 for r in ROWS if m["ralph"][(r["id"], "none")] != "block"
                        or autoclose_verdict(*m["auto"][(r["id"], "none")]) != "held-NO-VERDICT")
    # 17 non-high labels are debug-assigned and not human-confirmed (PRD Q1); no gate depends on them
    print(f"uncertain_labels={','.join(unconfirmed)}")
    print(f"CORPUS-OK rows={len(ROWS)} label_match={sum(lo.values())}/{len(lo)} "
          f"matrix_ok={0 if m['bad'] else 1} prose_decided={prose_decided} "
          f"fp_regressions={len(FP_IDS)} ff_regressions={len(FF_IDS)} unconfirmed_labels={len(unconfirmed)}")
