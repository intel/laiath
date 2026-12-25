# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V01: sweep_state scheduler state: roles, rounds, claim rule with tier barrier, round stop verdict.

Pure module; no spawned processes.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402
import sweep_state as SS  # noqa: E402

ALIVE = lambda pid, start: True  # noqa: E731
DEAD = lambda pid, start: False  # noqa: E731


def _dir(name: str = "t") -> Path:
    d = Path(laiath_tmp.mkdtemp("sweep-")) / name
    d.mkdir()
    return d


def _claim(rnd, box, role, allowed=lambda c: True, local=frozenset(), after=None, alive=ALIVE):
    return SS.next_claim(rnd, box, role, allowed, set(local), after or {}, alive)


def test_role_from_box():
    for b in (None, "", "primary"):
        assert SS.role(b) == "primary"
        assert SS.marker_names(b)["job"] == ".validation-job.json"
        assert SS.marker_names(b)["infra_lock"] == "infra.lock"
    assert SS.role("lnl") == "secondary"
    assert SS.marker_names("lnl")["running"] == ".validation-running.lnl.json"
    assert SS.box_slug("ops@10.0.0.2#1") == "ops_10_0_0_2_1"
    m = SS.marker_names("ops@10.0.0.2#1")
    assert m["job"] == ".validation-job.ops_10_0_0_2_1.json"
    assert m["infra"] == "infra.ops_10_0_0_2_1.json"
    d = _dir()
    for b in (None, "lnl", "ops@10.0.0.2#1"):
        n = SS.marker_names(b)
        (d / n["job"]).write_text("{}", encoding="utf-8")
        (d / n["running"]).write_text("{}", encoding="utf-8")
        (d / n["offset"]).write_text("0", encoding="utf-8")
    assert len(SS.job_files(d)) == 3
    assert len(SS.marker_files(d)) == 3
    assert not any(p.name.endswith(".offset") for p in SS.job_files(d))


def _round():
    s = SS.load(_dir())
    return SS.new_round(s, "--tier tier0", "h0", [("A", 0), ("B", 0), ("P", 0), ("L", 0), ("D", 0), ("C", 1)])


def test_after_red_prereq_claims():
    rnd = SS.new_round(SS.load(_dir()), "--tier tier1", "h0", [("A", 1), ("B", 1)])
    after = {"B": ["A"]}
    assert _claim(rnd, None, "primary", after=after) == ("A", "claim")
    SS.set_claim(rnd, "A", None, 1, 1.0)  # A running: B waits
    assert _claim(rnd, None, "primary", after=after) == (None, "none")
    SS.finish_claim(rnd, "A", "INCONCLUSIVE", "la")  # A done red: B is claimed, cmd_run's after gate refuses it
    assert _claim(rnd, None, "primary", after=after) == ("B", "claim")


def test_claim_policy_and_barrier():
    allowed_sec = lambda c: c != "P"  # perf only on primary
    rnd = _round()
    after = {"D": ["A"]}
    # secondary skips P and L; takes A first
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("A", "claim")
    SS.set_claim(rnd, "A", "lnl", 1, 1.0)
    # B next, D waits for A
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("B", "claim")
    SS.set_claim(rnd, "B", "primary", 2, 2.0)
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after)[1] in ("barrier-wait", "barrier-held")
    # D only after A PASS
    SS.finish_claim(rnd, "A", "PASS", "la")
    for cid in ("P", "L"):
        SS.set_claim(rnd, cid, "primary", 3, 3.0)
        SS.finish_claim(rnd, cid, "PASS", "x")
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("D", "claim")
    SS.set_claim(rnd, "D", "lnl", 4, 4.0)
    # C barrier-wait while B running elsewhere
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("C", "barrier-wait")
    # B done FAIL -> tier-gated
    SS.finish_claim(rnd, "B", "FAIL", "lb")
    SS.finish_claim(rnd, "D", "PASS", "ld")
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("C", "tier-gated")
    # MODEL-LIMIT is green (RT-9)
    SS.finish_claim(rnd, "B", "MODEL-LIMIT", "lb")
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("C", "claim")
    # FAIL-FINAL is red (RT-9)
    SS.finish_claim(rnd, "B", "FAIL-FINAL", "lb")
    assert _claim(rnd, "lnl", "secondary", allowed_sec, {"L"}, after) == ("C", "tier-gated")


def test_barrier_held_when_blocker_unclaimed_and_not_allowed():
    s = SS.load(_dir())
    rnd = SS.new_round(s, "k", "h", [("P", 0), ("C", 1)])
    got = _claim(rnd, "lnl", "secondary", lambda c: c != "P")
    assert got == ("C", "barrier-held")
    # primary may take P
    assert _claim(rnd, "primary", "primary") == ("P", "claim")


def test_claim_releases_dead_pid():
    s = SS.load(_dir())
    rnd = SS.new_round(s, "k", "h", [("A", 0)])
    SS.set_claim(rnd, "A", "lnl", 99, 1.0)
    assert _claim(rnd, "primary", "primary", alive=ALIVE) == (None, "none")
    assert _claim(rnd, "primary", "primary", alive=DEAD) == ("A", "released")
    assert rnd["cases"][0]["claim"] is None


def test_claim_released_on_pid_reuse():
    s = SS.load(_dir())
    rnd = SS.new_round(s, "k", "h", [("A", 0)])
    SS.set_claim(rnd, "A", "lnl", 99, 1.0)
    alive = lambda pid, start: not (pid == 99 and start == 1.0)  # same pid now has another start time  # noqa: E731
    assert _claim(rnd, "primary", "primary", alive=alive) == ("A", "released")


def test_load_never_raises():
    d = _dir()
    empty = {"schema": SS.SCHEMA, "rounds": []}
    assert SS.load(d) == empty
    p = d / SS.STATE_FILE
    for text in ("", "not json", json.dumps({"schema": "other", "rounds": []}), "[]"):
        p.write_text(text, encoding="utf-8")
        assert SS.load(d) == empty
    # an old file that still carries the retired `queue` key loads, the key is dropped (DA-30)
    p.write_text(json.dumps({"schema": SS.SCHEMA, "rounds": [{"id": "r1"}], "queue": [{"id": "q1"}]}),
                 encoding="utf-8")
    got = SS.load(d)
    assert got["rounds"] == [{"id": "r1"}] and "queue" not in got


def test_load_without_queue_keeps_rounds():
    d = _dir()
    rnd = {"id": "r1", "state": "open", "cases": [{"id": "A", "rank": 0, "claim": None}]}
    (d / SS.STATE_FILE).write_text(json.dumps({"schema": SS.SCHEMA, "rounds": [rnd]}), encoding="utf-8")
    assert SS.load(d)["rounds"] == [rnd]


def test_closed_round_claims_none():
    for reason, verdict in (("stopped", "stopped"), ("superseded", "closed"), ("complete", "closed")):
        s = SS.load(_dir())
        rnd = SS.new_round(s, "k", "h", [("A", 0), ("B", 1)])
        sb = {"case": "A", "box": "lnl"} if reason == "stopped" else None
        SS.close_round(rnd, reason, stopped_by=sb)
        assert rnd["closed_reason"] == reason
        assert rnd.get("stopped_by") == sb
        for box, r in (("lnl", "secondary"), ("primary", "primary")):
            assert _claim(rnd, box, r) == (None, verdict)


def test_mutate_lock_timeout():
    d = _dir()
    p = d / SS.STATE_FILE
    p.write_bytes(b'{"schema": "laiath.sweep-state/v1", "rounds": []}')
    before = p.read_bytes()

    @contextlib.contextmanager
    def capped():
        yield None

    with pytest.raises(SS.LockTimeout):
        SS.mutate(d, lambda s: SS.new_round(s, "k", "h", [("A", 0)]), capped())
    assert p.read_bytes() == before
    # a held lock writes
    SS.mutate(d, lambda s: SS.new_round(s, "k", "h", [("A", 0)]), contextlib.nullcontext(0.0))
    assert len(SS.load(d)["rounds"]) == 1


def test_round_joined_key_and_missing_reads_empty():
    """WP6b2a: `new_round` writes `joined: {}`; a round file without the key reads as {} through setdefault."""
    d = _dir()
    SS.mutate(d, lambda s: SS.new_round(s, "k", "h", [("A", 0)]), contextlib.nullcontext(0.0))
    rnd = SS.load(d)["rounds"][0]
    assert rnd["joined"] == {}
    old = {"id": "r9", "key": "k", "head": "h", "state": "open", "cases": []}  # a pre-WP6b2a round
    assert old.setdefault("joined", {}) == {}
    p = d / SS.STATE_FILE
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["rounds"].append(old)
    p.write_text(json.dumps(doc), encoding="utf-8")
    assert SS.load(d)["rounds"][1].get("joined", {}) == {}


def _job(d: Path, box: str | None, pid: int) -> None:
    import time as _t
    hb = _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())
    (d / SS.marker_names(box)["job"]).write_text(json.dumps(
        {"pid": pid, "heartbeat_at": hb, "exit_code": None}), encoding="utf-8")


def test_live_job_boxes_exclude_pid():
    """WP6b2a: exclude_pid skips only the job file of that pid; None = every live job file (today's result)."""
    d = _dir()
    _job(d, "b2", 111)
    _job(d, "b3", 222)
    _job(d, None, 333)
    assert SS.live_job_boxes(d) == {"b2", "b3", SS.PRIMARY}
    assert SS.live_job_boxes(d, exclude_pid=None) == {"b2", "b3", SS.PRIMARY}
    assert SS.live_job_boxes(d, exclude_pid=111) == {"b3", SS.PRIMARY}
    assert SS.live_job_boxes(d, exclude_pid=999) == {"b2", "b3", SS.PRIMARY}


def _owned_round(state: str = "running", box: str = "b2", pid: int = 11):
    rnd = SS.new_round(SS.load(_dir()), "--tier tier0", "h0", [("A", 0)])
    SS.set_claim(rnd, "A", box, pid, None)
    rnd["cases"][0]["claim"]["state"] = state
    return rnd


def test_release_claim_owner_matrix():
    rnd = _owned_round()
    assert SS.release_claim(rnd, "A", "other", 11) is False and rnd["cases"][0]["claim"]
    assert SS.release_claim(rnd, "A", "b2", 12) is False and rnd["cases"][0]["claim"]
    assert SS.release_claim(rnd, "A", "b2", 11) is True and rnd["cases"][0]["claim"] is None
    done = _owned_round(state="done")
    assert SS.release_claim(done, "A", "b2", 11) is False and done["cases"][0]["claim"]["state"] == "done"


def test_finish_claim_owner_matrix():
    rnd = _owned_round()
    assert SS.finish_claim(rnd, "A", "PASS", "l", owner=("other", 11)) is False
    assert SS.finish_claim(rnd, "A", "PASS", "l", owner=("b2", 12)) is False
    assert rnd["cases"][0]["claim"]["state"] == "running"
    assert SS.finish_claim(rnd, "A", "PASS", "l", owner=("b2", 11)) is True
    assert rnd["cases"][0]["claim"]["state"] == "done"
    assert SS.finish_claim(rnd, "A", "FAIL", "l2", owner=("b2", 11)) is False  # not running any more
    assert rnd["cases"][0]["claim"]["outcome"] == "PASS"
    assert SS.finish_claim(_owned_round(), "A", "FAIL", None) is True  # owner None: today's unconditional finish
    unclaimed = SS.new_round(SS.load(_dir()), "--tier tier0", "h0", [("A", 0)])
    assert SS.finish_claim(unclaimed, "A", "FAIL", None, owner=("b2", 11)) is False
