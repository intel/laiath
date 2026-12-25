# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Multi-box sweep run (WP2, WP-R2): claims, one stop rule on every box, working-tree runs, JOIN line, one task lock.

Bounds: every spawned process is one `validation_status.py` call or one fixed-count worker
(`range(N)` with a literal N); no process re-invokes itself and no fixture loops on a spawn.
The concurrency fixture waits on a sentinel file with at most 600 x sleep 0.1 and polls with `range(600)`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
import gpu_target as GT  # noqa: E402
import laiath_tmp  # noqa: E402
import sweep_state as SS  # noqa: E402

HAS_BASH = shutil.which("bash") is not None
GPU_EV = "    machine: gpu\n    probe: skip\n    probe_reason: fixture has no box probe"
PROBE_ENV = {"LAIATH_GPU_PROBE": 'echo "[level_zero:gpu] Intel(R) Graphics [0xb080]"', "LAIATH_RUN_SAMPLER": "0"}


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_BOX", "LAIATH_GPU_SELECTOR", "LAIATH_GPU_BDF_PROBE",
              "ONEAPI_DEVICE_SELECTOR", "LAIATH_GPU_MACHINE"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _commit(repo: Path) -> None:
    T._git(repo, "add", "-A")
    T._git(repo, "commit", "-q", "-m", "fixture")


def _local_repo(cases: list[tuple]) -> tuple[Path, Path, Path]:
    """(repo, task, order file): cases are (id, tier, cmd body[, kind[, extra yaml lines]]); each appends its id to the order file."""
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "sw"
    order = repo / "order.txt"
    ys = ""
    for cid, tier, body, *more in cases:
        cmd = f"echo {cid} >> {order.as_posix()}; {body}"
        y = T._tier_case(cid, tier, more[0] if more else "light", cmd)
        if len(more) > 1:
            y = y.replace("    est_min: 1\n", "    est_min: 1\n" + more[1], 1)
        ys += y
    T._testset_with_cases(task, ys)
    _commit(repo)
    return repo, task, order


def _ran(order: Path) -> list[str]:
    return order.read_text(encoding="utf-8").split() if order.is_file() else []


def _wrap(d: Path, name: str) -> str:
    p = d / name
    p.write_text('#!/bin/bash\nexec bash -c "$1"\n', encoding="utf-8", newline="\n")
    return f"bash {p.as_posix()}"


def _gpu_repo(cases: list[tuple[str, str, str]], deps: list[str] | None = None, local: tuple = (),
              files: dict | None = None, extra: dict | None = None) -> tuple[Path, Path, Path]:
    """Two boxes (primary, lnl). `local` ids are `machine: local` cases; `files` are committed before the run;
    `extra` maps a case id to more case yaml lines (e.g. `    boxes: [primary]`)."""
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "sw"
    order = repo / "order.txt"
    for name, text in (files or {}).items():
        (repo / name).write_text(text, encoding="utf-8")
    ys = ""
    for cid, tier, body in cases:
        cmd = f"echo {cid} >> {order.as_posix()}; {body}"
        ev = "    machine: local" if cid in local else GPU_EV
        if deps:
            ev += f"\n    deps: {json.dumps(deps)}"
        if extra and cid in extra:
            ev += "\n" + extra[cid]
        y = T._CASE_WITH_CMD_TMPL.format(cid=cid, cmd=cmd, evidence=ev)
        ys += y.replace("    tier: smoke\n", f"    tier: {tier}\n")
    T._testset_with_cases(task, ys)
    assert GT.main(["set", str(task), "--exec", _wrap(task, "w1.sh")]) == 0
    # lnl syncs: a sync must print `SYNCED <LAIATH_SYNC_COMMIT>` or the run ends INCONCLUSIVE remote-stale.
    # It also writes and names a stamp (`STAMP <path>`): a secondary sweep runs the join preflight first, whose stamp
    # step needs one equal to HEAD (box_join._stamp; design-dynamic-box-join 3.1 step c, RT-31). The stamp lives
    # outside the repo so the tree stays clean.
    stamp = (Path(laiath_tmp.mkdtemp("sweep-stamp-")) / "stamp").as_posix()
    sync = task / "s2.sh"
    sync.write_text(f'#!/bin/bash\necho "$LAIATH_SYNC_COMMIT" > {stamp}\necho "SYNCED $LAIATH_SYNC_COMMIT"\n'
                    f'echo "STAMP {stamp}"\n', encoding="utf-8", newline="\n")
    assert GT.main(["set", str(task), "--name", "lnl", "--exec", _wrap(task, "w2.sh"),
                    "--sync", f"bash {sync.as_posix()}"]) == 0
    _commit(repo)
    return repo, task, order


def _round(task: Path, i: int = 0) -> dict:
    return SS.load(task)["rounds"][i]


# ---- single box: order, stop rows, exit code stay today's ----

def test_single_box_order_equals_today(clean_env):
    # base order: (rank, heavy), an `after:` prerequisite emitted before its case; B1 is listed before its prerequisite A1
    repo, task, order = _local_repo([("C_t2", "tier2", "exit 0"), ("C_t0", "tier0", "exit 0"),
                                     ("C_prep", "prep", "exit 0"), ("H1", "tier1", "exit 0", "heavy"),
                                     ("B1", "tier1", "exit 0", "light", "    after: [A1]\n"),
                                     ("A1", "tier1", "exit 0"), ("C_t1", "tier1", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "all")
    assert rc == 0, (out, err)
    assert _ran(order) == ["C_prep", "C_t0", "A1", "B1", "C_t1", "H1", "C_t2"]


def test_single_box_order_tier0_prefix(clean_env):
    # a tier1-only selection runs the not-fresh tier0 case first (cmd_run tier0-red gate)
    repo, task, order = _local_repo([("L1", "tier1", "exit 0"), ("T0", "tier0", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--remaining", "--tier", "tier1")
    assert rc == 0, (out, err)
    assert _ran(order) == ["T0", "L1"]


def test_single_box_order_remaining_fail_first(clean_env):
    # B FAILs in a single-case run; after a fix commit to B's dep, `--remaining` runs the FAIL case before the
    # never-run C listed ahead of it (without that commit B's FAIL is FAIL-FINAL on the same key and is not re-run)
    flag = Path(laiath_tmp.mkdtemp("sweep-flag-")) / "ok"
    repo, task, order = _local_repo([("C", "tier1", "exit 0"),
                                     ("B", "tier1", f"test -f {flag.as_posix()}", "light", '    deps: ["b.txt"]\n')])
    (repo / "b.txt").write_text("v1\n", encoding="utf-8")
    _commit(repo)
    rc, out, err = T._run(repo, "run", str(task), "B")
    assert rc == 0 and "B FAIL" in out, (rc, out, err)
    flag.write_text("ok\n", encoding="utf-8")
    (repo / "b.txt").write_text("v2 fixed\n", encoding="utf-8")
    _commit(repo)
    rc, out, err = T._run(repo, "run", str(task), "--remaining")
    assert rc == 0, (out, err)
    assert _ran(order) == ["B", "B", "C"]


def test_single_box_after_red_prereq_blocked(clean_env):
    # A ends INCONCLUSIVE (does not stop the sweep); B `after: [A]` is refused by cmd_run's after gate, as at base
    nope = '    evidence_required: [{pattern: "NOPE_NOT_PRESENT", why: "test"}]\n'
    repo, task, order = _local_repo([("A", "tier1", "exit 0", "light", nope),
                                     ("B", "tier1", "exit 0", "light", "    after: [A]\n")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1")
    assert rc == 7, (out, err)
    assert _ran(order) == ["A"], (out, err)
    assert "blocked: B after A" in err, err
    assert any(ln.startswith("B ") and "BLOCKED(5)" in ln for ln in out.splitlines()), out
    rnd = _round(task)
    assert rnd["state"] == "closed" and rnd["closed_reason"] == "complete", rnd


def test_single_box_first_fail_stops_rc7(clean_env):
    repo, task, order = _local_repo([("X", "tier0", "exit 0"), ("Y", "tier0", "exit 1"), ("Z", "tier0", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier0")
    assert rc == 7, (out, err)
    assert _ran(order) == ["X", "Y"]


def test_primary_box_env_is_single_box(clean_env):
    repo, task, order = _local_repo([("X", "tier0", "exit 1"), ("Y", "tier0", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier0", env_extra={"LAIATH_GPU_BOX": "primary"})
    assert rc == 7, (out, err)
    assert _ran(order) == ["X"]


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_primary_fail_stops_same_fixture(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 1"), ("G2", "tier1", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1", env_extra=PROBE_ENV)
    assert rc == 7, (out, err)
    assert _ran(order) == ["G1"]


# ---- one stop rule on every box ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_secondary_fail_stops_round(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 1"), ("G2", "tier1", "exit 0")])
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()

    def seed(state):  # G2 is held by a live process of another box (this test process stays alive)
        rnd = SS.new_round(state, "--tier tier1", head, [("G1", 1), ("G2", 1)])
        SS.set_claim(rnd, "G2", "primary", os.getpid(), None)

    SS.update(task, seed)
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1",
                          env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
    assert rc == 7, (out, err)
    assert _ran(order) == ["G1"], (out, err)
    rnd = _round(task)
    assert rnd["state"] == "closed" and rnd["closed_reason"] == "stopped", rnd
    assert rnd["stopped_by"] == {"case": "G1", "box": "lnl"}, rnd
    assert "LIVE box=primary case=G2" in out, out


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_secondary_fail_final_stops_round(clean_env):
    gate = Path(laiath_tmp.mkdtemp("sweep-go-")) / "go"  # outside every dep of the cases
    wait = (f"i=0; while [ ! -f {gate.as_posix()} ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done; exit 0")
    repo, task, order = _gpu_repo([("P", "tier0", wait), ("F", "tier0", "exit 1")])
    for _ in range(2):  # FAIL, then the one hand re-run FAIL: F is fresh with fail_final
        rc, out, err = T._run(repo, "run", str(task), "F", env_extra=PROBE_ENV)
        # a single-case run records the FAIL and exits 0 (_finalize_run, as at base); exit 7 is a sweep's
        assert rc == 0 and "F FAIL exit=1" in out, (rc, out, err)
    T._run(repo, "build", str(task))
    st = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    ent = T._flat_entries(st)["F"]
    assert ent.get("state") == "fresh" and ent.get("fail_final") is True and not ent.get("model_limit"), ent
    assert _ran(order) == ["F", "F"]
    env = {k: v for k, v in os.environ.items() if k != "LAIATH_HEADLESS_GOAL"}
    env.update(PROBE_ENV)
    env["LAIATH_GPU_BOX"] = "primary"
    prim = subprocess.Popen([sys.executable, str(SCRIPTS / "validation_status.py"), "run", str(task), "--tier", "tier0"],
                            cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8")
    try:
        for _ in range(600):  # fixed bound: until the primary process has started P
            if "P" in _ran(order):
                break
            time.sleep(0.1)
        assert "P" in _ran(order), "primary never started P"
        rc, out, err = T._run(repo, "run", str(task), "--tier", "tier0",
                              env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
        assert rc == 7, (out, err)
        assert "FAIL-FINAL F" in out and "LIVE box=primary case=P" in out, out
        assert _ran(order) == ["F", "F", "P"], "lnl must not run F again"
        rnd = _round(task)
        assert rnd["state"] == "closed" and rnd["closed_reason"] == "stopped", rnd
        assert rnd["stopped_by"] == {"case": "F", "box": "lnl"}, rnd
    finally:
        gate.write_text("go\n", encoding="utf-8")
    pout, _ = prim.communicate(timeout=120)
    assert prim.returncode == 0, pout
    assert f"ROUND-STOPPED {rnd['id']} by F box=lnl" in pout, pout
    assert _ran(order) == ["F", "F", "P"], pout


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_secondary_after_stop_claims_nothing(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 0")])
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()

    def seed(state):
        rnd = SS.new_round(state, "--tier tier1", head, [("G1", 1)])
        SS.close_round(rnd, "stopped", stopped_by={"case": "G0", "box": "primary"})

    SS.update(task, seed)
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1",
                          env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
    assert rc == 6 and "ROUND-STOPPED r1 by G0 box=primary" in out, (rc, out, err)
    assert _ran(order) == [] and len(SS.load(task)["rounds"]) == 1
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1", env_extra=PROBE_ENV)  # primary: a new round
    assert rc == 0, (out, err)
    assert _ran(order) == ["G1"] and len(SS.load(task)["rounds"]) == 2


# ---- cross-box tier gate ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_cross_box_tier_gate(clean_env):
    repo, task, order = _gpu_repo([("G0", "tier0", "exit 0"), ("G1", "tier1", "exit 0"), ("G2", "tier1", "exit 0")])
    # the round is seeded at the real HEAD: a secondary joins only a round at the head its preflight checked (head-moved)
    head = T._git(repo, "rev-parse", "HEAD").stdout.strip()

    def seed(state):
        rnd = SS.new_round(state, "--tier all", head, [("G0", 0), ("G1", 1), ("G2", 1)])
        SS.set_claim(rnd, "G0", "A", 1, None)
        SS.finish_claim(rnd, "G0", "FAIL", None)

    SS.update(task, seed)
    rc, out, err = T._run(repo, "run", str(task), "--tier", "all",
                          env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
    assert "TIER-GATED G1 tier1: G0 tier0 FAIL" in out, (out, err)
    assert _ran(order) == []


# ---- secondary runs the working tree ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_secondary_runs_working_tree(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 0")], deps=["dep.txt"], files={"dep.txt": "a\n"})
    (repo / "dep.txt").write_text("edited\n", encoding="utf-8")  # uncommitted edit in a case dep
    rc, out, err = T._run(repo, "run", str(task), "G1", env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
    assert rc == 0 and _ran(order) == ["G1"], (rc, out, err)
    pend = T._jsonl(task / "validation-pending.jsonl")
    assert pend and all((r.get("box") or {}).get("name") == "lnl" for r in pend), pend
    runs = task / "validation-runs.jsonl"
    assert not (runs.is_file() and any(r.get("case") == "G1" for r in T._jsonl(runs)))


# ---- JOIN line ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_join_line_after_barrier_exit(clean_env):
    # policy split: G0 is `machine: local` (primary only); lnl holds G1 behind it (barrier-held), the primary can claim G0
    repo, task, order = _gpu_repo([("G0", "tier0", "exit 0"), ("G1", "tier1", "exit 0")], local=("G0",))
    rc, out, err = T._run(repo, "run", str(task), "--tier", "all",
                          env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
    assert "BARRIER-HELD G1 by G0" in out, (out, err)
    joins = [l for l in out.splitlines() if l.startswith("JOIN ")]
    assert len(joins) == 1 and joins[0].startswith("JOIN r1 box=primary: run ") and joins[0].endswith("--tier all"), (out, joins)
    # a round closed by a stop prints no JOIN line
    repo2, task2, order2 = _gpu_repo([("G1", "tier1", "exit 1"), ("G2", "tier1", "exit 0")])
    rc, out, err = T._run(repo2, "run", str(task2), "--tier", "tier1", env_extra=PROBE_ENV)
    assert rc == 7 and "JOIN " not in out, (out, err)
    assert _round(task2)["closed_reason"] == "stopped"


# ---- HG-018: the primary claims its pinned cases first, so the other box is never left idle ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_pinned_first_leaves_any_box_case_to_other_box(clean_env):
    # round order A (any box), P, Q (`boxes: [primary]`): before the fix the primary took A first and lnl, allowed
    # only A, sat idle. Now the primary takes P (held open by a gate), lnl runs A, and Q is named SKIPPED(boxes:primary)
    gate = Path(laiath_tmp.mkdtemp("sweep-go-")) / "go"
    wait = f"i=0; while [ ! -f {gate.as_posix()} ] && [ $i -lt 600 ]; do sleep 0.1; i=$((i+1)); done; exit 0"
    pin = "    boxes: [primary]"
    repo, task, order = _gpu_repo([("A", "tier1", "exit 0"), ("P", "tier1", wait), ("Q", "tier1", "exit 0")],
                                  extra={"P": pin, "Q": pin})
    env = {k: v for k, v in os.environ.items() if k != "LAIATH_HEADLESS_GOAL"}
    env.update(PROBE_ENV)
    prim = subprocess.Popen([sys.executable, str(SCRIPTS / "validation_status.py"), "run", str(task), "--tier", "tier1"],
                            cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8")
    try:
        for _ in range(600):  # fixed bound: until the primary process has started its first case
            if _ran(order):
                break
            time.sleep(0.1)
        assert _ran(order) == ["P"], "the primary must claim its pinned case first"
        rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1",
                              env_extra={**PROBE_ENV, "LAIATH_GPU_BOX": "lnl"})
        assert rc == 7, (out, err)  # today's exit for an unclaimed SKIPPED row; the reason is display only
        assert _ran(order) == ["P", "A"], (out, err)
        rows = {l.split()[0]: l.split()[3] for l in out.splitlines() if l[:2] in ("A ", "P ", "Q ")}
        assert rows.get("A") == "PASS" and rows.get("P") == "CLAIMED", (out, rows)
        assert rows.get("Q") == "SKIPPED(boxes:primary)", (out, rows)
        assert not any(l.startswith("JOIN r1 box=lnl") for l in out.splitlines()), out  # lnl can take nothing left
    finally:
        gate.write_text("go\n", encoding="utf-8")
    pout, _ = prim.communicate(timeout=120)
    assert prim.returncode == 0, pout
    assert _ran(order) == ["P", "A", "Q"], pout


# ---- HG-010: an idle configured box is named at round entry and at runner dispatch ----

@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_multibox_idle_line_at_round_entry(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 0"), ("G2", "tier1", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1", env_extra=PROBE_ENV)
    idle = [l for l in out.splitlines() if l.startswith("MULTIBOX-IDLE ")]
    assert len(idle) == 1, (out, err)
    # the scripts stage may name the execution agent (runner or executor); the box command stays
    assert re.match(r"MULTIBOX-IDLE r1 box=lnl: dispatch one (runner|execution agent[^:]*): LAIATH_GPU_BOX=lnl python ", idle[0]), idle
    assert "run .laiath/tasks/sw --tier tier1 --detach" in idle[0] and "section 8" in idle[0], idle
    # a box that can claim nothing (every case `machine: local`, primary only) is not named
    repo2, task2, _ = _gpu_repo([("L1", "tier1", "exit 0")], local=("L1",))
    rc, out, err = T._run(repo2, "run", str(task2), "--tier", "tier1", env_extra=PROBE_ENV)
    assert "MULTIBOX-IDLE" not in out, (out, err)


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_multibox_idle_none_single_box(clean_env):
    repo, task, order = _local_repo([("C1", "tier1", "exit 0")])
    rc, out, err = T._run(repo, "run", str(task), "--tier", "tier1")
    assert rc == 0 and "MULTIBOX-IDLE" not in out, (out, err)


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_live_job_boxes_and_dispatch_note(clean_env):
    repo, task, order = _gpu_repo([("G1", "tier1", "exit 0")])
    rel = task.relative_to(repo).as_posix()
    prompt = f"SUBTASK: t9\nRun `python .laiath/scripts/validation_status.py run {rel} --remaining --detach` then wait."
    note = SS.dispatch_note(repo, prompt)
    assert note.startswith(f"MULTIBOX-DISPATCH {rel} box=lnl: dispatch one more "), note
    assert f"`LAIATH_GPU_BOX=lnl python .laiath/scripts/validation_status.py run {rel} --remaining --detach`" in note, note
    assert "section 8" in note
    # a runner for the secondary names the idle primary (unset LAIATH_GPU_BOX); a single-case run and a live
    # secondary job give no note
    assert SS.dispatch_note(repo, "LAIATH_GPU_BOX=lnl " + prompt).startswith(f"MULTIBOX-DISPATCH {rel} box=primary: ")
    assert SS.dispatch_note(repo, f"validation_status.py run {rel} G1 --detach") == ""
    now = time.time()
    hb = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))
    (task / ".validation-job.lnl.json").write_text(json.dumps({"heartbeat_at": hb, "exit_code": None}), encoding="utf-8")
    assert SS.live_job_boxes(task, now) == {"lnl"}
    assert SS.dispatch_note(repo, prompt) == ""
    # a finished or stale job file names no box
    assert SS.live_job_boxes(task, now + SS.JOB_LIVE_S + 5) == set()
    assert SS.sweep_args("--tier tier1 --detach") == "--tier tier1" and SS.sweep_args("T15 --detach") == ""


# ---- one task lock serialises state writers ----

_WORKER = """
import sys
sys.path.insert(0, sys.argv[1])
import sweep_state as SS, validation_status as VS
from pathlib import Path
task = Path(sys.argv[2]); tag = sys.argv[3]

def done(s, cid):
    rnd = s["rounds"][0]
    SS.set_claim(rnd, cid, "lnl", 1, None)
    SS.finish_claim(rnd, cid, "PASS", None)

for i in range(20):  # fixed bound
    SS.mutate(task, lambda s, c=f"{tag}{i}": done(s, c), VS._sweep_lock(task))
"""


def test_concurrent_writers_no_lost_update():
    td = Path(laiath_tmp.mkdtemp("sweep-lock-"))
    ids = [f"{t}{i}" for t in ("a", "b") for i in range(20)]
    SS.update(td, lambda s: SS.new_round(s, "--tier all", "h", [(c, 0) for c in ids]))
    w = td / "worker.py"
    w.write_text(_WORKER, encoding="utf-8")
    procs = [subprocess.Popen([sys.executable, str(w), str(SCRIPTS), str(td), tag]) for tag in ("a", "b")]
    for p in procs:
        assert p.wait(timeout=120) == 0
    cases = SS.load(td)["rounds"][0]["cases"]
    assert len(cases) == 40 and all(SS._done(c) for c in cases)


# ---- infra state is per box ----

def test_infra_file_per_box():
    assert SS.marker_names("lnl")["infra"] == "infra.lnl.json"
    assert SS.marker_names("primary")["infra"] == "infra.json"
