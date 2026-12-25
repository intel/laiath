# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-ACCEPT-WHY(-2a): `epic.py perf-followup --accept-regression --why-class/--why-evidence/--why-ab` and `--amend-why`.

Pure parse tests, plus the end-to-end refuse/accept/amend scenario of _test_epic_stage.test_perf_followup_run
(real epic fixture, subprocess epic.py; it spawns a bounded number of epic.py calls, no recursion).
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import epic  # noqa: E402

TEXT = "Old and new builds run alternately: no difference"


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A fake project root with a decision ledger and two evidence files."""
    led = tmp_path / ".laiath" / ".option-pipeline"
    led.mkdir(parents=True)
    (led / "ledger.jsonl").write_text(json.dumps({"decision": {"id": "d-keep"}}) + "\n", encoding="utf-8")
    (tmp_path / "graph.json").write_text('{"exp-10": 1}\nline2\n', encoding="utf-8")
    (tmp_path / "exp.json").write_text('{"exp-1": 1}\n', encoding="utf-8")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    return tmp_path


def _a(cls, ev, ab=None):
    return Namespace(why_class=cls, why_evidence=ev, why_ab=ab or [])


def test_accept_regression_why_parse_stores_class_and_sourced_evidence(proj):
    why, bad = epic._parse_why(_a("noise", [f"{TEXT} [src: exp.json exp-1]"]))
    assert bad is None
    assert why == {"class": "noise", "evidence": [{"text": TEXT, "src": "exp.json exp-1"}]}


@pytest.mark.parametrize("cls,ev", [
    ("", ["x [src: y]"]),                       # class missing
    ("bogus", ["x [src: y]"]),                  # class unknown
    ("noise", []),                              # no evidence
    ("noise", ["no source here"]),              # evidence without src
    ("noise", ["[src: y]"]),                    # src without a sentence
    ("noise", ["a [src: b]"] * 4),              # more than three
    ("off-path", [f"{TEXT} [src: y]"]),         # src that resolves nowhere
    ("off-path", ["too short [src: d-keep]"]),  # text under 20 characters
])
def test_accept_regression_why_parse_refuses(proj, cls, ev):
    why, bad = epic._parse_why(_a(cls, ev))
    assert why is None and bad


@pytest.mark.parametrize("src,ok", [
    ("d-keep", True), ("D-Keep", True), ("d-unknown", False),
    ("graph.json", True), ("graph.json:2", True), ("graph.json:9", False),
    ("/etc/passwd", False), ("../x.json", False), ("a\\b.json", False),
    ("graph.json exp-10", True), ("graph.json exp-1", False), ("exp.json exp-1", True),
    ("y", False),
])
def test_why_src_kinds(proj, src, ok):
    assert (epic._src_refusal(src) is None) is ok, src


def test_why_ab_parse(proj):
    ev = [f"{TEXT} [src: exp.json exp-1]"]
    why, bad = epic._parse_why(_a("noise", ev, ["decode_8k -16.90..10.41% A=11.2726 run=10.858"]))
    assert bad is None
    assert why["ab"] == [{"id": "decode_8k", "lo_pct": -16.9, "hi_pct": 10.41, "a_req_median": 11.2726,
                          "a_run_median": 10.858, "unit": "tok/s"}]
    for row in ("decode_8k 5..1% A=1 run=1",            # lo > hi
                "decode_8k -1.9..1.17 A=11.2 run=10.8",  # no % suffix
                "decode_8k -1..1% run=10.8",             # no A=
                "decode_8k -1..1% A=11.2"):              # no run=
        why, bad = epic._parse_why(_a("noise", ev, [row]))
        assert why is None and bad, row
    # --why-ab with another class is refused
    why, bad = epic._parse_why(_a("off-path", [f"{TEXT} [src: d-keep]"], ["decode_8k -1..1% A=1 run=1"]))
    assert why is None and "noise" in bad
    # noise without an `<path> <exp-id>` src is refused
    why, bad = epic._parse_why(_a("noise", [f"{TEXT} [src: d-keep]"]))
    assert why is None and "exp-id" in bad


def _row(pid, pct):
    return {"id": pid, "pct": pct, "measured": 1.0}


@pytest.mark.parametrize("b,a,beyond", [
    (57.8, 57.5, False), (58.0, 57.5, True), (64.2, 63.7, True), (40.0, 39.6, False), (68.5, 69.0, False),
])
def test_why_lost_table(b, a, beyond):
    assert (epic.why_lost([_row("p", b)], [_row("p", a)]) != {}) is beyond
    assert epic.WHY_LOST_PP == 0.5
    if beyond:
        assert epic.why_lost([_row("p", b)], [_row("p", a)]) == {"p": -0.5}


def test_why_lost_no_pct():
    assert epic.why_lost([_row("p", 50.0)], [{"id": "p", "measured": 1.0}]) == {}
    assert epic.why_lost([{"id": "p"}], [_row("p", 1.0)]) == {}


def test_why_ab_gate(proj):
    before, after = [_row("a", 50.0), _row("b", 50.0)], [_row("a", 40.0), _row("b", 49.6)]
    ab = {"id": "a", "lo_pct": -5.0, "hi_pct": 5.0, "a_req_median": 1.0, "a_run_median": 1.0, "unit": "tok/s"}
    assert "a" in epic._why_ab_gate({"class": "noise", "ab": []}, before, after, 2)       # row missing
    assert epic._why_ab_gate({"class": "noise", "ab": [ab]}, before, after, 2) is None
    assert "not lost beyond" in epic._why_ab_gate({"class": "noise", "ab": [ab, dict(ab, id="b")]}, before, after, 2)
    assert "use trade-off" in epic._why_ab_gate({"class": "noise", "ab": [dict(ab, hi_pct=-1.0)]}, before, after, 2)
    assert epic._why_ab_gate({"class": "off-path"}, before, after, 2) is None


def test_accept_regression_amend_why_end_to_end_scenario():
    import _test_epic_stage as t
    t.test_perf_followup_run()


# ---- I12 round window (C-WINDOW / C-SYNC / C-RUNLOG / C-UNMEASURED) -------------------------------------------

import subprocess  # noqa: E402

_TARGETS = ("profile_sha: x\npct: 60\nmetrics:\n  - id: decode\n    higher_is_better: true\n    bound: 30\n    min: 18\n"
            "  - id: prefill\n    higher_is_better: true\n    bound: 900\n    min: 540\n")


def _git(root, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, capture_output=True,
                          text=True, check=True, timeout=60).stdout.strip()


@pytest.fixture
def win(tmp_path, monkeypatch):
    """Git repo with commits A < B < C, a child dir with perf-targets.yaml and a helper writing validation-runs.jsonl."""
    # WP-HARNESS-STAB-2: these records are single runs; one run is a trusted side here (the trust gate has its own tests)
    monkeypatch.setenv("LAIATH_PERF_TRUST_MIN_RUNS", "1")
    _git(tmp_path, "init", "-q")
    shas = []
    for m in "ABC":
        _git(tmp_path, "commit", "--allow-empty", "-q", "-m", m)
        shas.append(_git(tmp_path, "rev-parse", "HEAD"))
    child = tmp_path / "task"
    child.mkdir()
    (child / "perf-targets.yaml").write_text(_TARGETS, encoding="utf-8")

    def write(*recs):
        (child / "validation-runs.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    def rec(commit, dec=21.0, ts="2026-01-01T00:00:01+00:00", name=None, pre=None, **kw):
        perf = [{"metric": "roofline.decode", "value": dec, "base": 30.0}]
        if pre is not None:
            perf.append({"metric": "roofline.prefill", "value": pre, "base": 900.0})
        r = {"case": "P01", "outcome": "PASS", "machine": "gpu", "commit": commit, "remote_commit": commit,
             "timestamp": ts, "artifact": f"D:/x/runs/{name or 'L-' + ts[-14:-6]}.log", "perf": perf}
        r.update(kw)
        return r

    return tmp_path, child, shas, write, rec


def _measure(win, lo, hi, *a, **k):
    root, child, shas, write, rec = win
    return epic._round_window_measure(root, child, child, shas[lo], shas[hi] if hi is not None else None, *a, **k)


def test_window_picks_record_inside_round(win):
    root, child, (A, B, C), write, rec = win
    write(rec(A, 21.0, "2026-01-01T00:00:01+00:00", name="a1"), rec(B, 9.0, "2026-01-01T00:00:05+00:00", name="b"),
          rec(C, 12.0, "2026-01-01T00:00:09+00:00", name="c"))
    pts, bad = _measure(win, 0, 1, allow_unmeasured="prefill not run in this round")
    assert bad is None
    d = {p["id"]: p for p in pts}
    assert d["decode"]["pct"] == 70.0 and d["decode"]["run_log"] == "a1.log"       # B and C records are outside [A, B)
    assert d["prefill"] == {"id": "prefill", "measured": None, "pct": None, "unmeasured": "prefill not run in this round"}
    pts, bad = _measure(win, 0, None, allow_unmeasured="prefill not run in this round")   # open window: newest wins
    assert {p["id"]: p for p in pts}["decode"]["run_log"] == "c.log"
    write(rec(A, 21.0, "2026-01-01T00:00:01+00:00", name="a1"), rec(A, 24.0, "2026-01-01T00:00:02+00:00", name="a2"))
    pts, _ = _measure(win, 0, 1, allow_unmeasured="prefill not run in this round")
    assert {p["id"]: p for p in pts}["decode"]["run_log"] == "a2.log"                # newest by timestamp


@pytest.mark.parametrize("kw", [
    {"outcome": "FAIL"}, {"outcome": "INCONCLUSIVE"}, {"machine": "local"}, {"at_base": True},
    {"remote_commit": "deadbeef"}, {"perf": [{"metric": "roofline.decode", "value": 21.0, "base": 31.0}]},
])
def test_window_skips_ineligible_records(win, kw):
    root, child, (A, B, C), write, rec = win
    write(rec(A, **kw))
    pts, bad = _measure(win, 0, None)
    assert pts is None and "no PASS record of decode" in bad and "NEXT: run P01" in bad and "--allow-unmeasured" in bad


def test_window_sync_record_only_for_the_open_round(win):
    root, child, (A, B, C), write, rec = win
    write(rec(A, sync_commit=C))
    pts, bad = _measure(win, 0, 1)                      # hi set: refused
    assert pts is None and "no PASS record of decode" in bad
    pts, bad = _measure(win, 0, None, allow_unmeasured="prefill not run in this round")   # hi None: admitted
    assert bad is None and {p["id"]: p for p in pts}["decode"]["pct"] == 70.0
    write(rec(A, remote_commit=B, sync_commit=C))        # remote_commit is only checked without a sync record
    assert _measure(win, 0, None, allow_unmeasured="prefill not run in this round")[1] is None


def test_run_log_override_and_refusals(win):
    root, child, (A, B, C), write, rec = win
    write(rec(A, 21.0, "2026-01-01T00:00:01+00:00", name="old", pre=630.0),
          rec(A, 24.0, "2026-01-01T00:00:09+00:00", name="new", pre=720.0),
          rec(A, 3.0, "2026-01-01T00:00:03+00:00", name="bad", outcome="FAIL"),
          rec(B, 15.0, "2026-01-01T00:00:04+00:00", name="late", pre=100.0),
          rec(A, 18.0, "2026-01-01T00:00:05+00:00", name="snap", sync_commit=C))
    pts, bad = _measure(win, 0, 1, ("old.log",))
    d = {p["id"]: p for p in pts}
    assert bad is None and d["decode"]["run_log"] == "old.log" and d["prefill"]["run_log"] == "old.log"
    for name, word in (("ghost.log", "no record"), ("bad.log", "outcome FAIL"), ("late.log", "next round commit"),
                       ("snap.log", "newest round")):
        pts, bad = _measure(win, 0, 1, (name,), allow_unmeasured="prefill not run in this round")
        assert pts is None and word in bad and "NEXT:" in bad, (name, bad)
    pts, bad = _measure(win, 0, None, ("snap.log",), allow_unmeasured="prefill not run in this round")
    assert bad is None and {p["id"]: p for p in pts}["decode"]["pct"] == 60.0     # sync admitted when hi is None


def test_unmeasured_reason_length_and_none_record(win):
    root, child, (A, B, C), write, rec = win
    write(rec(A, pre=630.0))
    pts, bad = _measure(win, 1, 2)                       # nothing in [B, C): refusal names the metric
    assert pts is None and "no PASS record of decode" in bad
    pts, bad = _measure(win, 1, 2, allow_unmeasured="too short")
    assert pts is None and "at least 15 characters" in bad and "NEXT:" in bad
    pts, bad = _measure(win, 1, 2, allow_unmeasured="no run of P01 in this round")
    assert bad is None and all(p["pct"] is None and p["unmeasured"] for p in pts)


def test_round_close_skips_unmeasured_in_regression_check(win):
    root, child, (A, B, C), write, rec = win
    write(rec(A, 9.0, name="x"))                          # decode 30%, prefill unmeasured
    perf = {"targets": "task/perf-targets.yaml"}
    rnd = {"state": "integrated", "commit": A, "regression_accepted": None,
           "before": [{"id": "decode", "measured": 21.0, "pct": 70.0}, {"id": "prefill", "measured": 630.0, "pct": 70.0}]}
    bad, after = epic._round_close(root, child, perf, rnd, None, (), "prefill not run in this round")
    assert after is None and "optimization regressed decode 70% -> 30%" in bad and "NEXT:" in bad
    rnd["before"][0]["pct"] = None                        # an unmeasured point on the before side: no regression
    rnd["before"][1]["pct"] = None
    bad, after = epic._round_close(root, child, perf, rnd, None, (), "prefill not run in this round")
    assert bad is None and [x["pct"] for x in after] == [30.0, None]
