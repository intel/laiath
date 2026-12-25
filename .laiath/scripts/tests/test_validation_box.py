# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HG-022: run records name the box; freshness keys on the box policy; named boxes in gpu-target.json.

Every spawned process is one bounded `validation_status.py` call (no loops, no re-invocation).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(SCRIPTS))

import _test_validation_status as T  # noqa: E402
import gpu_target as GT  # noqa: E402
import laiath_tmp  # noqa: E402
import validation_status as VS  # noqa: E402

HAS_BASH = shutil.which("bash") is not None


@pytest.fixture
def clean_env(monkeypatch):
    for k in ("LAIATH_GPU_EXEC", "LAIATH_GPU_SYNC", "LAIATH_GPU_BOX", "LAIATH_GPU_SELECTOR", "LAIATH_GPU_BDF_PROBE",
              "ONEAPI_DEVICE_SELECTOR", "LAIATH_GPU_MACHINE"):
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _task(name: str = "t") -> Path:
    d = Path(laiath_tmp.mkdtemp("vbox-")) / name
    d.mkdir()
    return d


def _wrap(d: Path) -> str:
    p = d / "wrap.sh"
    p.write_text('#!/bin/bash\nexec bash -c "$1"\n', encoding="utf-8", newline="\n")
    return f"bash {p.as_posix()}"


def _two_boxes(td: Path) -> None:
    assert GT.main(["set", str(td), "--exec", "python x/remote_test.py --box ops@b1 --workdir /w --",
                    "--sync", "S1"]) == 0
    assert GT.main(["set", str(td), "--name", "lnl", "--exec", "python x/remote_test.py --box ops@b2 --workdir /w --",
                    "--sync", "S2"]) == 0


def _entries(status: dict) -> dict:
    return {e["id"]: e for slugs in status["taxonomy"].values() for es in slugs.values() for e in es}


# ---- R1 ----

def test_r1_exec_id():
    assert GT.exec_id("python .laiath/scripts/remote_test.py --box ops@10.0.0.2 --workdir /w --") == "ops@10.0.0.2"
    assert GT.exec_id("local") == "local"
    assert GT.exec_id("bash /x/wrap.sh") == "bash /x/wrap.sh"
    assert GT.exec_id(None) == ""


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_r1_run_record_carries_box(clean_env):
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-task"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="V1", cmd="echo OK", evidence="    machine: gpu\n    probe: skip\n    probe_reason: fixture has no box probe"))
    assert GT.main(["set", str(task), "--exec", _wrap(task)]) == 0
    rc, out, err = T._run(
        repo, "run", str(task), "V1",
        env_extra={"LAIATH_GPU_PROBE": 'echo "[level_zero:gpu] Intel(R) Graphics [0xb080]"', "LAIATH_RUN_SAMPLER": "0"})
    assert rc == 0, (out, err)
    recs = []
    for f in ("validation-runs.jsonl", "validation-pending.jsonl"):
        p = task / f
        if p.is_file():
            recs += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert recs, (out, err)
    box = recs[-1]["box"]
    assert box["exec"] == GT.exec_id(_wrap(task))
    assert box["host"]
    assert "0xb080" in box["gpu"]
    assert box["name"] == "primary"
    assert " box=" in out


# ---- R2 / R3 ----

def test_r2_policy_and_allowed(clean_env):
    td = _task()
    _two_boxes(td)
    rec_b2 = {"outcome": "PASS", "box": {"exec": "ops@b2"}}
    rec_b1 = {"outcome": "PASS", "box": {"exec": "ops@b1"}}
    assert VS._box_allowed(rec_b2, ["primary"], td) is False
    assert VS._box_allowed(rec_b2, "any", td) is True
    assert VS._box_allowed(rec_b1, ["primary"], td) is True
    assert VS._box_allowed(rec_b2, ["lnl"], td) is True
    assert VS._box_policy({}, "suite/perf/x") == ["primary"]
    assert VS._box_policy({}, "ci/api-test") == "any"
    assert VS._box_policy({"boxes": ["lnl"]}, "suite/perf/x") == ["lnl"]
    assert VS._box_policy({"boxes": "any"}, "suite/perf/x") == "any"


def _status_with_record(clean_env, case_extra: str, mutate, with_target: bool = True, box: str | None = None):
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-status"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="P1", cmd="echo ok", evidence=case_extra))
    if with_target:
        _two_boxes(task)
    rc, out, err = T._run(repo, "run", str(task), "P1", env_extra={"LAIATH_GPU_BOX": box} if box else None)
    assert rc == 0 and "P1 PASS" in out, (rc, out, err)
    runs = task / "validation-runs.jsonl"
    recs = [json.loads(l) for l in runs.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [mutate(r) for r in recs]
    runs.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    clean_env.chdir(repo)
    return VS._compute_status(task, repo, VS._load_testset(task), credit_pending=False)


def test_r2_box2_pass_not_fresh_for_primary_only_case(clean_env):
    st = _status_with_record(clean_env, "    boxes: [primary]", lambda r: {**r, "box": {"exec": "ops@b2"}})
    e = _entries(st)["P1"]
    assert e["state"] == "stale" and "box" in e["stale_reasons"], e
    assert e["box_policy"] == ["primary"]
    assert st["summary"]["gate_ready"] is False
    # the same record counts for a case that allows the second box
    # HOOK-CHANGE-TRIAGE 2026-12-18 HG-019 single-case run now refuses a box the pin excludes; run on lnl. verdict: TEST-WRONG
    st2 = _status_with_record(clean_env, "    boxes: [lnl]", lambda r: {**r, "box": {"exec": "ops@b2"}}, box="lnl")
    e2 = _entries(st2)["P1"]
    assert "box" not in e2["stale_reasons"], e2


def test_hg019_single_run_refuses_box_outside_pin(clean_env):
    """HG-019: `run <task> <id>` refuses (exit 6, no record) when the case's `boxes:` excludes the current box."""
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-refuse"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="P1", cmd="echo ok", evidence="    boxes: [primary]"))
    _two_boxes(task)
    rc, out, err = T._run(repo, "run", str(task), "P1", env_extra={"LAIATH_GPU_BOX": "lnl"})
    assert rc == 6, (rc, out, err)
    assert "REFUSED box-not-allowed: case P1 boxes=primary current box=lnl" in err, err
    assert not (task / "validation-runs.jsonl").exists() and not (task / "validation-pending.jsonl").exists()
    # the pinned box itself still runs the case
    rc, out, err = T._run(repo, "run", str(task), "P1", env_extra={"LAIATH_GPU_BOX": "primary"})
    assert rc == 0 and "P1 PASS" in out, (rc, out, err)


def test_r3_legacy_record_counts_as_primary(clean_env):
    td = _task()
    _two_boxes(td)
    assert VS._box_allowed({"outcome": "PASS"}, ["primary"], td) is True
    assert VS._box_allowed({"outcome": "PASS"}, ["lnl"], td) is False
    legacy = lambda r: {k: v for k, v in r.items() if k != "box"}  # noqa: E731
    st = _status_with_record(clean_env, "    boxes: [primary]", legacy)
    assert "box" not in _entries(st)["P1"]["stale_reasons"]
    # no gpu-target.json: every record is allowed (one box, legacy behaviour)
    st2 = _status_with_record(clean_env, "    boxes: [primary]", lambda r: {**r, "box": {"exec": "ops@b2"}},
                              with_target=False)
    assert "box" not in _entries(st2)["P1"]["stale_reasons"]


# ---- R4 ----

def test_r4_box_env_selects_named_box(clean_env):
    td = _task()
    _two_boxes(td)
    env = {"LAIATH_GPU_BOX": "lnl", "LAIATH_GPU_EXEC": "LAUNCH"}
    assert GT.apply(td, env)
    assert env["LAIATH_GPU_EXEC"].endswith("--box ops@b2 --workdir /w --") and env["LAIATH_GPU_SYNC"] == "S2"
    assert GT.box_error(td, env) is None
    bad = {"LAIATH_GPU_BOX": "nope"}
    assert GT.box_error(td, bad).startswith("BOX-UNKNOWN nope known=lnl,primary")
    assert GT.apply(td, bad) == [] and "LAIATH_GPU_EXEC" not in bad

    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-env"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(cid="P1", cmd="echo ok", evidence=""))
    _two_boxes(task)
    rc, out, err = T._run(repo, "summary", str(task), env_extra={"LAIATH_GPU_BOX": "nope"})
    assert rc == 2 and "BOX-UNKNOWN nope known=lnl,primary" in err, (rc, out, err)


def test_r4_probe_cache_keyed_on_exec():
    stamp: dict = {}
    td = _task()
    VS_STAMP = VS.STAMP_FILE
    VS._probe_cache_set(td, stamp, "gpu", "abc", "ops@b1", "[level_zero:gpu] dev", "host1")
    assert (td / VS_STAMP).is_file()
    assert VS._probe_cache_get(stamp, "gpu", "abc", "ops@b2") is None
    assert VS._probe_cache_get(stamp, "gpu", "abc", "ops@b1") == ("[level_zero:gpu] dev", "host1", None)
    assert VS._probe_cache_get(stamp, "gpu", "other", "ops@b1") is None


# ---- HG-022b: card identity (C1-C3) ----

_NL = chr(10)
_GPU_EVIDENCE = _NL.join(["    machine: gpu", "    probe: skip", "    probe_reason: fixture has no box probe"])
_REMOTE_H ="python x/remote_test.py --box ops@h --workdir /w --"


def _card_boxes(td: Path) -> None:
    assert GT.main(["set", str(td), "--exec", _REMOTE_H, "--sync", "S"]) == 0
    assert GT.main(["set", str(td), "--name", "c0", "--exec", _REMOTE_H, "--card", "level_zero:0"]) == 0
    assert GT.main(["set", str(td), "--name", "c1", "--exec", _REMOTE_H, "--card", "level_zero:1"]) == 0


def test_c1_named_box_pins_card(clean_env, capsys):
    td = _task()
    assert GT.main(["set", str(td), "--exec", _REMOTE_H, "--sync", "S"]) == 0
    assert GT.main(["set", str(td), "--name", "c1", "--exec", _REMOTE_H, "--card", "level_zero:1"]) == 0
    assert GT.boxes(td)["c1"]["LAIATH_GPU_SELECTOR"] == "level_zero:1"
    env = {"LAIATH_GPU_BOX": "c1"}
    assert GT.apply(td, env)
    assert env["LAIATH_GPU_SELECTOR"] == "level_zero:1"
    env = {"LAIATH_GPU_BOX": "primary", "LAIATH_GPU_SELECTOR": "level_zero:1"}
    assert GT.apply(td, env)
    assert "LAIATH_GPU_SELECTOR" not in env
    assert GT.main(["set", str(td), "--name", "c2", "--exec", _REMOTE_H, "--card", "bad sel"]) == 2
    capsys.readouterr()
    assert GT.main(["show", str(td)]) == 0
    assert "card=level_zero:1" in capsys.readouterr().out


def test_c2_cards_do_not_satisfy_each_other(clean_env):
    td = _task()
    _card_boxes(td)

    def rec(sel):
        return {"outcome": "PASS", "box": {"exec": "ops@h", "card": {"index": GT.card_index(sel), "selector": sel, "bdf": None}}}

    r0, r1 = rec("level_zero:0"), rec("level_zero:1")
    assert VS._box_allowed(r0, ["c1"], td) is False
    assert VS._box_allowed(r1, ["c1"], td) is True
    assert VS._box_allowed(r0, ["c0"], td) is True
    assert VS._box_allowed(r0, ["primary"], td) is True
    assert VS._box_allowed(r1, ["primary"], td) is True
    r_old = {"outcome": "PASS", "box": {"exec": "ops@h"}}  # round-1 box: no card
    assert VS._box_allowed(r_old, ["c1"], td) is False
    assert VS._box_allowed(r_old, ["primary"], td) is True
    legacy = {"outcome": "PASS"}  # no box at all: round-1 behaviour (counts as primary)
    assert VS._box_allowed(legacy, ["primary"], td) is True
    assert VS._box_allowed(legacy, ["c1"], td) is False


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
@pytest.mark.parametrize("label", [None, "b70"])
def test_c3_run_exports_selector_and_records_card(clean_env, label):
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-card"
    # box c1 writes its own running marker (sweep_state.marker_names, wp/WP1.md:20)
    cmd = f"echo SEL=$ONEAPI_DEVICE_SELECTOR; cat {task.as_posix()}/.validation-running.c1.json"
    T._testset_with_cases(task, T._CASE_WITH_CMD_TMPL.format(
        cid="V1", cmd=cmd, evidence=_GPU_EVIDENCE))
    assert GT.main(["set", str(task), "--exec", _wrap(task)]) == 0
    assert GT.main(["set", str(task), "--name", "c1", "--exec", _wrap(task), "--card", "level_zero:1"]) == 0
    env_extra = {
        "LAIATH_GPU_BOX": "c1", "LAIATH_RUN_SAMPLER": "0",
        "LAIATH_GPU_PROBE": 'echo "[level_zero:gpu][level_zero:0] Intel(R) Graphics [0xe223] sel=$ONEAPI_DEVICE_SELECTOR"',
        "LAIATH_GPU_BDF_PROBE": "echo 0000:03:00.0",
    }
    if label:
        env_extra["LAIATH_GPU_MACHINE"] = label
    rc, out, err = T._run(repo, "run", str(task), "V1", env_extra=env_extra)
    assert rc == 0, (out, err)
    recs = []
    for f in ("validation-runs.jsonl", "validation-pending.jsonl"):
        p = task / f
        if p.is_file():
            recs += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert recs, (out, err)
    box = recs[-1]["box"]
    assert box["card"] == {"index": 1, "selector": "level_zero:1", "bdf": "0000:03:00.0"}, box
    assert "sel=level_zero:1" in box["gpu"]
    assert box["name"] == "c1"
    assert box["exec"] == GT.exec_id(_wrap(task)), box
    if label:
        assert recs[-1]["machine"] == label, recs[-1]
    log = next((task / "runs").glob("V1-*.log")).read_text(encoding="utf-8")
    assert "SEL=level_zero:1" in log
    marker = json.loads(log[log.index('{"case"'):log.rindex("}") + 1])
    assert marker["box"].startswith("03:00.0@") and marker["box"].endswith(" (c1)"), marker
    assert " box=" in out and "03:00.0@" in out and " (c1)" in out, out


def test_c4_probe_cache_keyed_on_card():
    w = "python x/remote_test.py --box ops@h --workdir /w --"
    k0, k1 = GT.box_key(w, "level_zero:0"), GT.box_key(w, "level_zero:1")
    assert k0 != k1
    stamp: dict = {}
    td = _task()
    VS._probe_cache_set(td, stamp, "gpu", "abc", k0, "[level_zero:gpu] dev", "host1", "0000:03:00.0")
    assert VS._probe_cache_get(stamp, "gpu", "abc", k1) is None
    assert VS._probe_cache_get(stamp, "gpu", "abc", k0) == ("[level_zero:gpu] dev", "host1", "0000:03:00.0")


def test_c4_box_key_wrapper_card_pin():
    """HG-007: a card pin set inside the exec wrapper (`-- env ZE_AFFINITY_MASK=<n>`) is part of the box key."""
    w = "python x/remote_test.py --box usr@h --workdir /w --"
    assert GT.box_key(w, None) == "usr@h"
    k0 = GT.box_key(w + " env ZE_AFFINITY_MASK=0", None)
    k1 = GT.box_key("python x/remote_test.py --box usr@h --workdir /w1 -- env ZE_AFFINITY_MASK=1", None)
    assert k0 == "usr@h#ZE_AFFINITY_MASK=0" and k1 == "usr@h#ZE_AFFINITY_MASK=1" and len({k0, k1, "usr@h"}) == 3
    assert GT.box_key(w + " env ZE_AFFINITY_MASK=0", "level_zero:1") == "usr@h#level_zero:1"  # --card wins
    assert GT.box_key(w + " env ONEAPI_DEVICE_SELECTOR=level_zero:2", "") == "usr@h#ONEAPI_DEVICE_SELECTOR=level_zero:2"
    assert GT.box_key(w + " env ZE_AFFINITY_MASK= FOO=1", None) == "usr@h"  # empty value, other vars: no pin


def test_c5_summary_prints_box_per_case(clean_env):
    repo = T._init_repo()
    task = repo / ".laiath" / "tasks" / "box-sum"
    cases = "".join(T._CASE_WITH_CMD_TMPL.format(cid=c, cmd="echo ok", evidence="") for c in ("P1", "P2", "P3"))
    T._testset_with_cases(task, cases)
    _card_boxes(task)
    for cid in ("P1", "P2"):
        rc, out, err = T._run(repo, "run", str(task), cid)
        assert rc == 0 and f"{cid} PASS" in out, (rc, out, err)
    runs = task / "validation-runs.jsonl"
    recs = [json.loads(l) for l in runs.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in recs:
        if r["case"] == "P1":
            r["box"] = {"exec": "ops@h", "host": "h", "gpu": None, "name": "primary", "card": None}
        else:
            r["box"] = {"exec": "ops@h", "host": "h", "gpu": None, "name": "c1",
                        "card": {"index": 1, "selector": "level_zero:1", "bdf": None}}
    runs.write_text(_NL.join(json.dumps(r) for r in recs) + _NL, encoding="utf-8")
    rc, out, err = T._run(repo, "summary", str(task))
    assert rc == 0, (out, err)
    line = next(l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY "))
    by_case = json.loads(line[len("VALIDATION_SUMMARY "):])["box_by_case"]
    assert by_case["P1"].endswith(" (primary)"), by_case
    assert by_case["P2"].endswith("#1 (c1)"), by_case
    assert by_case["P3"] is None, by_case


_BANNER = "REMOTE-TEST box=ops@192.0.2.12 workdir=/home/user/laiath-s2q tree=eefab1405045"


def test_hg031_probe_ignores_wrapper_banner():
    # HG-031: remote_test.py prints its banner first; the host must come from the marker line, not line 1.
    out = _NL.join([_BANNER, "SYNCED abc", "LAIATH-BOX-HOST b70-host", "LAIATH-BOX-BDF-BEGIN", "SHIP-DIR /w",
                    "0000:03:00.0", ""])
    assert VS._parse_host_card(out, "level_zero:0") == ("b70-host", "0000:03:00.0")
    assert VS._parse_host_card(out, "") == ("b70-host", "0000:03:00.0")  # item 3: the single listed bdf
    assert VS._parse_host_card(_BANNER + _NL, "") == ("", None)  # no marker: no host, never the banner
    box = {"exec": "ops@192.0.2.12", "host": VS._parse_host_card(out, "")[0], "name": "primary",
           "card": {"index": 0, "selector": "level_zero:0", "bdf": "0000:03:00.0"}}
    assert GT.box_label(box) == "03:00.0@192.0.2.12 (primary)"


@pytest.mark.skipif(not HAS_BASH, reason="bash not on PATH")
def test_hg031_probe_host_card_through_banner_wrapper(clean_env):
    td = _task()
    p = td / "bwrap.sh"
    p.write_text(f'#!/bin/bash\necho "{_BANNER}"\nexec bash -c "$1"\n', encoding="utf-8", newline="\n")
    w = f"bash {p.as_posix()}"
    clean_env.setenv("LAIATH_GPU_BDF_PROBE", "echo 0000:03:00.0")
    host, bdf = VS._probe_host_card(w, td, "level_zero:1")
    assert host and not host.startswith("REMOTE-TEST"), host
    assert bdf == "0000:03:00.0"
    host2, bdf2 = VS._probe_host_card(w, td, "")
    assert host2 == host and bdf2 == "0000:03:00.0"  # item 3: no selector lists the bdfs too


def test_c6_box_label():
    assert GT.box_label(None) is None
    assert GT.box_label({"exec": "local", "host": "h"}) == "h"
    assert GT.box_label({"exec": "e", "host": "h", "card": {"index": None, "selector": "opencl:0"}}) == "e#opencl:0"
    assert GT.box_label({"exec": "e", "host": "h", "name": "c1", "card": {"index": 1, "selector": "level_zero:1"}}) == "e#1 (c1)"


def test_l1_short_label():
    host = "REMOTE-TEST box=ops@192.0.2.12 workdir=/home/user/laiath-s2q tree=eefab1405045"
    box = {"exec": "ops@192.0.2.12", "host": host, "bdf": "0000:00:02.0", "card": None, "name": "primary"}
    assert GT.box_label(box) == "00:02.0@192.0.2.12 (primary)"
    assert GT.box_label({k: v for k, v in box.items() if k != "bdf"}) == "192.0.2.12 (primary)"
    card = {"index": 1, "selector": "level_zero:1", "bdf": "0000:03:00.0"}
    assert GT.box_label({"exec": "ops@192.0.2.12", "host": host, "card": card, "name": "c1"}) == "03:00.0@192.0.2.12 (c1)"
    card = {"index": 1, "selector": "level_zero:1", "bdf": None}
    assert GT.box_label({"exec": "ops@192.0.2.12", "host": host, "card": card, "name": "c1"}) == "192.0.2.12#1 (c1)"
    assert GT.box_label({"exec": "local", "host": "h"}) == "h"
    for b in (box, {"exec": "ops@192.0.2.12", "host": host, "card": card, "name": "c1"}):
        assert "workdir=" not in GT.box_label(b) and "tree=" not in GT.box_label(b)


def test_l2_unpinned_bdf():
    ln = ["LAIATH-BOX-HOST h", "LAIATH-BOX-BDF-BEGIN"]
    assert VS._parse_host_card(_NL.join(ln + ["0000:00:02.0", ""]), "") == ("h", "0000:00:02.0")
    assert VS._parse_host_card(_NL.join(ln + ["0000:00:02.0", "0000:03:00.0", ""]), "") == ("h", None)
    td = _task()
    box = VS._box_identity("gpu", "python x/remote_test.py --box ops@192.0.2.12 --workdir /w --", None, "h", td,
                           "0000:00:02.0")
    assert box["bdf"] == "0000:00:02.0" and box["card"] is None, box
    entry = {"LAIATH_GPU_EXEC": "python x/remote_test.py --box ops@192.0.2.12 --workdir /w --"}
    assert GT.record_matches(box, entry)  # matching unchanged: exec only


# ---- HG-006: two GPUs of one host pinned by the wrapper (`-- env ZE_AFFINITY_MASK=<n>`) are two boxes ----
_H6_P = "python .laiath/scripts/remote_test.py --box usr@192.0.2.13 --workdir /home/user-a/w -- env ZE_AFFINITY_MASK=1"
_H6_S = "python .laiath/scripts/remote_test.py --box usr@192.0.2.13 --workdir /home/user-a/w-2 -- env ZE_AFFINITY_MASK=0"


def _h6_task() -> Path:
    td = _task()
    assert GT.main(["set", str(td), "--exec", _H6_P]) == 0
    assert GT.main(["set", str(td), "--name", "secondary", "--exec", _H6_S]) == 0
    return td


def test_hg006_box_key_and_exec_id():
    assert GT.exec_id(_H6_P) == GT.exec_id(_H6_S) == "usr@192.0.2.13"  # exec id stays the host (stored ids)
    assert GT.box_key(_H6_P, None) != GT.box_key(_H6_S, None)
    assert GT.box_key(_H6_P, None) == "usr@192.0.2.13#ZE_AFFINITY_MASK=1"
    assert GT.device_pin(_H6_S, None) == "ZE_AFFINITY_MASK=0" and GT.device_pin(_H6_S, "level_zero:1") == "level_zero:1"
    plain = "python x/remote_test.py --box ops@b1 --workdir /w --"
    assert GT.box_key(plain, None) == GT.exec_id(plain) == "ops@b1" and GT.device_pin(plain, "") == ""  # no pin: unchanged


def test_hg006_record_matches_device():
    p, s = {"LAIATH_GPU_EXEC": _H6_P}, {"LAIATH_GPU_EXEC": _H6_S}
    rp = {"exec": "usr@192.0.2.13", "card": {"index": None, "selector": "ZE_AFFINITY_MASK=1", "bdf": None}}
    rs = {"exec": "usr@192.0.2.13", "card": {"index": None, "selector": "ZE_AFFINITY_MASK=0", "bdf": None}}
    legacy = {"exec": "usr@192.0.2.13", "card": None}  # a record written before the wrapper pin was recorded
    assert GT.record_matches(rp, p) and not GT.record_matches(rp, s)
    assert GT.record_matches(rs, s) and not GT.record_matches(rs, p)
    assert GT.record_matches(legacy, p) and GT.record_matches(legacy, s)  # old records keep matching (exec only)
    plain = {"LAIATH_GPU_EXEC": "python x/remote_test.py --box usr@192.0.2.13 --workdir /w --"}
    assert GT.record_matches(rs, plain) and GT.record_matches(legacy, plain)  # unpinned entry: exec only, as before
    sel = {"LAIATH_GPU_EXEC": _H6_P, "LAIATH_GPU_SELECTOR": "level_zero:1"}
    assert not GT.record_matches(legacy, sel) and not GT.record_matches(rp, sel)  # --card entry: unchanged rule


def test_hg006_box_identity_and_policy(clean_env):
    td = _h6_task()
    prim = VS._box_identity("gpu", _H6_P, None, "h", td)
    assert prim["name"] == "primary" and prim["card"]["selector"] == "ZE_AFFINITY_MASK=1", prim
    sec = VS._box_identity("gpu", _H6_S, None, "h", td)
    assert sec["name"] is None and sec["card"]["selector"] == "ZE_AFFINITY_MASK=0", sec  # not taken for the primary
    assert sec["exec"] == prim["exec"] == "usr@192.0.2.13"
    assert VS._box_allowed({"box": prim}, ["primary"], td)
    assert not VS._box_allowed({"box": sec}, ["primary"], td)  # a perf (primary-only) case is not the secondary's
    assert VS._box_allowed({"box": sec}, ["secondary"], td) and not VS._box_allowed({"box": prim}, ["secondary"], td)
    assert VS._box_allowed({"box": {"exec": "usr@192.0.2.13", "card": None}}, ["primary"], td)  # legacy record


def test_hg006_ra_legacy_record_owner(clean_env):
    td = _h6_task()
    legacy = {"outcome": "ok"}
    kp, ks = VS._ra_box_key_for(td, "primary"), VS._ra_box_key_for(td, "secondary")
    assert kp != ks
    assert VS._ra_prior_for_box(td, "RA-1", {"RA-1": legacy}, {}, kp) is legacy
    assert VS._ra_prior_for_box(td, "RA-1", {"RA-1": legacy}, {}, ks) is None  # the primary's legacy record
