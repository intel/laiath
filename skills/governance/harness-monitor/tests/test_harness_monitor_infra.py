# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Remote-target-loss monitor backend: header.infra, progress timer, runner_work infra, stop reason."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import make_fixture as mf  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

NOW = 1_800_000_000.0
VS = "python .laiath/scripts/validation_status.py"


def _agent(aid, typ, t0=None, t1=None, seq=()):
    return SimpleNamespace(aid=aid, type=typ, t0=t0, t1=t1, seq=[(t, n, i, None) for t, n, i in seq])


def _ctx(td, agents=(), start=NOW - 10000, ended=False):
    run = SimpleNamespace(agents={a.aid: a for a in agents})
    layout = {"resolve_meta": "x"} if ended else {}
    return SimpleNamespace(task_dir=td, now=NOW, mode="dump", layout=layout, run=run, resolve_start=start)


def _infra(td, **kw):
    d = dict(state="ok", kind=None, detail="", host_uptime_s=None, since=mf._iso(NOW - 600), updated=mf._iso(NOW - 10),
             consecutive_failures=0, recover_attempts=0, recover_max=3, last_recover=None, log=None, abort_reason=None)
    d.update(kw)
    mf._wjson(td / "infra.json", d)


def _hdr(ctx):
    h = collect.default_header()
    collect._infra_progress(ctx, h)
    return h


def test_header_infra_states(tmp_path):
    td = tmp_path
    assert _hdr(_ctx(td))["infra"] is None  # no file
    _infra(td)
    assert _hdr(_ctx(td))["infra"] is None  # ok
    for st, kind in (("sync-failed", "sync-failed"), ("target-down", "container-exited"), ("abort", "host-unreachable")):
        _infra(td, state=st, kind=kind, consecutive_failures=4)
        i = _hdr(_ctx(td))["infra"]
        assert i["state"] == st and i["kind"] == kind and i["age_s"] == 600 and i["consecutive_failures"] == 4
    _infra(td, state="recovering", kind="container-exited", updated=mf._iso(NOW - 30))
    assert _hdr(_ctx(td))["infra"]["stale"] is False
    _infra(td, state="recovering", kind="container-exited", updated=mf._iso(NOW - 600))  # 10 min old (A13)
    assert _hdr(_ctx(td))["infra"]["stale"] is True


def test_corrupt_infra_json(tmp_path):
    (tmp_path / "infra.json").write_text('{"state": "target-do', encoding="utf-8")
    assert collect.infra_state(tmp_path) is None
    assert _hdr(_ctx(tmp_path))["infra"] is None
    (tmp_path / "infra.json").write_text('{"state": "weird"}', encoding="utf-8")
    assert collect.infra_state(tmp_path) is None


def _rec(case, outcome, t):
    return dict(case=case, outcome=outcome, timestamp=mf._iso(t))


def test_progress_events(tmp_path):
    td = tmp_path
    start = NOW - 10000
    ctx = _ctx(td, [_agent("MAIN", "main", seq=[(NOW - 5, "Bash", {"command": "sleep 240; tail x"})])], start=start)
    h = _hdr(ctx)
    assert h["progress_age_s"] == 10000 and h["progress_what"] == "resolve start"  # Bash is not progress
    mf._write(td / "validation-runs.jsonl", mf._jl([_rec("V12", "PASS", NOW - 3000), _rec("V13", "INCONCLUSIVE", NOW - 20)]))
    h = _hdr(ctx)
    assert h["progress_age_s"] == 3000 and h["progress_what"] == "run V12 PASS"  # INCONCLUSIVE ignored
    mf._write(td / "validation-pending.jsonl", mf._jl([_rec("V14", "FAIL", NOW - 2000)]))
    assert _hdr(ctx)["progress_what"] == "run V14 FAIL"
    _infra(td, last_recover=dict(ts=mf._iso(NOW - 1500), rc=0, action="noop", log=None))
    assert _hdr(ctx)["progress_age_s"] == 2000  # noop does not reset
    _infra(td, last_recover=dict(ts=mf._iso(NOW - 1000), rc=0, action="started", log=None))
    assert _hdr(ctx)["progress_age_s"] == 1000
    ctx2 = _ctx(td, [_agent("a1", "debug", t0=NOW - 800, t1=NOW - 700), _agent("r1", "runner", t0=NOW - 100, t1=NOW - 50),
                     _agent("MAIN", "main", t0=NOW - 60)], start=start)
    h = _hdr(ctx2)
    assert h["progress_age_s"] == 700 and h["progress_what"] == "debug returned"  # runner / main spawns ignored
    ctx3 = _ctx(td, [_agent("a1", "implement", seq=[(NOW - 100, "Edit", {"file_path": "/x/a.rs"})])], start=start)
    h = _hdr(ctx3)
    assert h["progress_age_s"] == 100 and h["progress_what"] == "Edit a.rs"
    assert _hdr(_ctx(td, ended=True))["progress_age_s"] is None and _hdr(_ctx(td, ended=True))["progress_level"] is None


def _marker(td, age):
    mf._wjson(td / ".validation-running.json", dict(case="V12", started_at=mf._iso(NOW - age), cmd="x"))


def test_progress_levels(tmp_path):
    td = tmp_path
    assert _hdr(_ctx(td, start=NOW - 100))["progress_level"] == "ok"
    assert _hdr(_ctx(td, start=NOW - 1300))["progress_level"] == "warn"
    assert _hdr(_ctx(td, start=NOW - 2800))["progress_level"] == "stall"
    _marker(td, 300)  # live 5-min marker keeps ok
    h = _hdr(_ctx(td, start=NOW - 5000))
    assert h["progress_level"] == "ok" and h["progress_what"] == "case V12 running"
    _marker(td, 3000)  # 50-min marker, no event -> stall
    h = _hdr(_ctx(td, start=NOW - 5000))
    assert h["progress_level"] == "stall" and h["progress_age_s"] == 3000


def test_runner_work_infra(tmp_path):
    sim = hs.Sim(tmp_path / "w", elapsed=4000)
    hs._plan_phase(sim)
    sim.runner(VS + " run .laiath/tasks/x --tier smoke")
    _p, snap = tpos._snap(sim, tmp_path)
    rwk = snap["flow"]["runner_work"]
    assert "infra" not in rwk and all("infra" not in i for i in rwk["items"])
    assert all("infra" not in v for v in rwk["by_for_node"].values())
    assert snap["header"]["infra"] is None
    _infra(sim.td, state="target-down", kind="container-exited", consecutive_failures=22, since=mf._iso(sim.now - 3000))
    _p, snap = tpos._snap(sim, tmp_path)
    rwk = snap["flow"]["runner_work"]
    assert rwk["infra"].startswith("stalled / infrastructure failure: container-exited since ")
    assert "22 consecutive probe/sync failures" in rwk["infra"]
    assert [i["infra"] for i in rwk["items"] if "infra" in i] == [rwk["infra"]]  # newest item (none running)
    assert snap["header"]["infra"]["state"] == "target-down"
    fn = [i["for_node"] for i in rwk["items"] if i.get("for_node")]
    assert all(rwk["by_for_node"][f].get("infra") is True for f in fn)
    _infra(sim.td, state="sync-failed", kind="sync-failed", consecutive_failures=2)  # below 3: no mark
    _p, snap = tpos._snap(sim, tmp_path)
    assert "infra" not in snap["flow"]["runner_work"]
    _infra(sim.td, state="abort", kind="host-unreachable", consecutive_failures=9, abort_reason="budget spent")
    _p, snap = tpos._snap(sim, tmp_path)
    assert snap["flow"]["runner_work"]["infra"].endswith("; aborted: budget spent")


def test_runner_work_recovering_fresh_vs_stale(tmp_path):
    sim = hs.Sim(tmp_path / "w", elapsed=4000)
    hs._plan_phase(sim)
    sim.runner(VS + " run .laiath/tasks/x --tier smoke")
    _infra(sim.td, state="recovering", kind="container-exited", updated=mf._iso(sim.now - 30))
    _p, snap = tpos._snap(sim, tmp_path)
    rwk = snap["flow"]["runner_work"]
    assert "infra" not in rwk and all("infra" not in i for i in rwk["items"])
    assert all("infra" not in v for v in rwk["by_for_node"].values())
    assert snap["header"]["infra"]["stale"] is False
    _infra(sim.td, state="recovering", kind="container-exited", updated=mf._iso(sim.now - 600))
    _p, snap = tpos._snap(sim, tmp_path)
    assert snap["flow"]["runner_work"]["infra"].startswith("stalled / infrastructure failure")
    assert snap["header"]["infra"]["stale"] is True


def test_stop_reason_infra_abort():
    m = {"infra_abort": {"reason": "x", "source": "session"}, "timed_out": True}
    assert collect._stop_reason(m) == "infra_abort"
    assert collect._stop_reason({"stop_reason": "user", "infra_abort": {"a": 1}}) == "user"
    assert collect._stop_reason({"infra_abort": None, "timed_out": True}) == "timeout"


_REBOOT = dict(state="abort", kind="host-rebooted", abort_reason="host-rebooted", detail="boot aaaaaaaa -> bbbbbbbb",
               boot_id="bbbbbbbb-1111-2222-3333-444444444444", boot_id_baseline="aaaaaaaa-1111-2222-3333-444444444444",
               host_uptime_s=95, detected_at="2026-10-18T01:50:00Z", consecutive_failures=1)
_BY = dict(user="usr", **{"from": "<ip-6>"}, at="2026-10-18T01:47:07Z", tty="pts/3", command="systemctl reboot")


def test_infra_reason_host_rebooted(tmp_path):
    _infra(tmp_path, reboot_by=_BY, **_REBOOT)
    r = _rr(tmp_path)
    assert r.startswith("GPU host rebooted by someone else: boot aaaaaaaa -> bbbbbbbb; reboot by usr from <ip-6> at 2026-10-18T01:47:07Z")
    assert r.endswith("run aborted, no recover") and "stalled" not in r
    _infra(tmp_path, reboot_by=dict(unreadable="journal denied"), **_REBOOT)
    assert "reboot origin unreadable: journal denied" in _rr(tmp_path)
    _infra(tmp_path, state="abort", kind="host-unreachable", abort_reason="budget spent", consecutive_failures=9)
    assert _rr(tmp_path).startswith("stalled / infrastructure failure: host-unreachable")


def _rr(td):
    import runner_work
    return runner_work._infra_reason(td, NOW)


def test_header_infra_host_rebooted_fields(tmp_path):
    _infra(tmp_path, reboot_by=_BY, **_REBOOT)
    i = _hdr(_ctx(tmp_path))["infra"]
    assert i["kind"] == "host-rebooted" and i["state"] == "abort"
    for k in ("boot_id", "boot_id_baseline", "host_uptime_s", "detected_at"):
        assert i[k] == _REBOOT[k]
    assert i["reboot_by"]["user"] == "usr" and i["reboot_by"]["from"] == "<ip-6>"


def test_index_banner_host_rebooted_branch():
    html = (Path(__file__).resolve().parents[1] / "scripts" / "static" / "index.html").read_text(encoding="utf-8")
    assert "inf.kind==='host-rebooted'" in html
    assert "'banner infra rebooted'" in html and ".banner.infra.rebooted" in html
    assert "REBOOTED by someone else" in html
