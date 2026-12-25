# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP41 / L59: runner list (flow.runner_work, plan D49a-D49e)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_sim as hs  # noqa: E402
import main_work  # noqa: E402
import runner_work as rw  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

VS = "python .laiath/scripts/validation_status.py"


def _rep(aid, typ, t_end, text):
    return dict(aid=aid, type=typ, t_end=t_end, text=text)


def _run(aid, t, prompt, cmds=(), running=False, nodes=()):
    return dict(aid=aid, t=t, prompt=prompt, cmds=list(cmds), running=running, nodes=list(nodes))


def _one(runner, reports=()):
    return rw.derive([runner], list(reports))[0]


def test_a_waiting_experiment_names_requester():
    rep = _rep("d1", "debug", 10, "x\nWAITING ON EXPERIMENT exp-1 — /g/graph.json\nNEXT: runner exp-1 (... C05 --at-base)")
    it = _one(_run("r1", 20, "Debug-graph experiment exp-1 ... C05 --at-base"), [rep])
    assert it["for"] == "debug" and it["for_aid"] == "d1" and "exp-1" in it["for_why"]


def test_b_second_runner_same_tokens_is_main():
    rep = _rep("d1", "debug", 10, "WAITING ON EXPERIMENT exp-1 — g\nNEXT: runner exp-1 (C05 --at-base)")
    r1, r2 = _run("r1", 20, "exp-1 C05 --at-base"), _run("r2", 30, "again C05 --at-base")
    a, b = rw.derive([r1, r2], [rep])
    assert a["for"] == "debug" and b["for"] == "main" and b["for_aid"] is None and "--at-base" in b["for_why"]


def test_c_shares_nothing_is_unknown():
    rep = _rep("c1", "check", 10, "NEXT: main runs run <task> --stale --target V07")
    it = _one(_run("r1", 20, "do a thing about Z99"), [rep])
    assert it["for"] == "main" and it["for_aid"] is None and it["for_why"]


def test_d_per_token_claim():
    rep = _rep("i1", "implement", 10, "NEXT: GPU cases V03 V04 via runner")
    a, b = rw.derive([_run("r1", 20, "run V03"), _run("r2", 30, "run V04")], [rep])
    assert (a["for"], b["for"]) == ("implement", "implement")


def test_e_stale_target():
    rep = _rep("c1", "check", 10, "NEXT: main runs run <task> --stale --target V07")
    it = _one(_run("r1", 20, "run <task> --stale --target V07"), [rep])
    assert it["for"] == "check" and it["for_aid"] == "c1"


def test_f_candidate_rules():
    req = _rep("d1", "debug", 10, "NEXT: runner C05")
    done = _rep("i1", "implement", 12, "WP3 done")
    assert _one(_run("r1", 20, "C05"), [req, done])["for"] == "debug"  # non-requesting newer report ignored
    old = _rep("d0", "debug", 5, "NEXT: runner C05")
    new = _rep("c1", "check", 10, "NEXT: runner V09")
    assert _one(_run("r1", 20, "C05"), [old, new])["for_aid"] is None  # only the newest requester is used
    late = _rep("d2", "debug", 30, "NEXT: runner C05")
    assert _one(_run("r1", 20, "C05"), [late])["for_aid"] is None  # t_end > r.t ignored
    narr = _rep("d3", "debug", 10, "C05 fails in the narrative\nNEXT: runner V01")
    assert _one(_run("r1", 20, "C05"), [narr])["for_aid"] is None  # narrative case id is not a token


@pytest.mark.parametrize("cmds,running,want", [
    ([("ls", False, False)], True, "running"),
    ([("a", False, False), ("b", True, False)], False, "failed"),
    ([("nohup x &", False, False)], False, "background"),
    ([("x", False, True)], False, "background"),
    ([("x &", False, False)], False, "background"),
    ([("a && b", False, False)], False, "done"),
    ([("cmd > x 2>&1", False, False)], False, "done"),
    ([("nohup x &", False, False)], True, "running"),
    ([("x", True, True)], False, "failed"),
    ([("nohup x 2>/dev/null > .laiath/tmp/s.log &", False, False), ("sleep 9; tail .laiath/tmp/s.log", False, False)], False, "done"),
])
def test_g_status(cmds, running, want):
    assert _one(_run("r", 1, "p", cmds, running))["status"] == want


def test_h_what():
    c = lambda s: (s, False, False)  # noqa: E731
    r = _run("r", 1, "p", [c(VS + " run .laiath/tasks/x C05 --at-base > .laiath/tmp/a.log 2>&1")])
    assert _one(r)["cmd"] == "run <task> C05 --at-base"
    assert _one(r)["what"] == "at-base baseline C05"
    r = _run("r", 1, "p", [c(VS + " probe .laiath/tasks/x"), c(VS + " run .laiath/tasks/x --tier smoke")])
    assert _one(r)["cmd"] == "probe <task> then run <task> --tier smoke"
    assert _one(r)["what"] == "probe then smoke sweep"
    r = _run("r", 1, "p", [c(VS + " probe t"), c(VS + " run t C1"), c(VS + " run t C2"), c(VS + " run t C3")])
    assert _one(r)["cmd"].endswith(" (+1)") and _one(r)["cmd"].count(" then ") == 2
    assert _one(r)["what"].endswith(" (+1)") and _one(r)["what"].count(" then ") == 2
    r = _run("r", 1, "SUBTASK: t3\nWP-BRIEF: x\n" + "L" * 150 + "\nsecond")
    assert _one(r)["what"] == "L" * 60 and _one(r)["cmd"] == ""
    assert _one(_run("r", 1, "p", [c(VS + " run t 2>&1")]))["cmd"] == "run t"


def test_h_what_host_ready():
    """S0b host-readiness facts runner (HOST-READY: line) is labelled apart from the WP-V validation probe."""
    c = lambda s: (s, False, False)  # noqa: E731
    r = _run("r", 1, "SUBTASK: t1\nHOST-READY: .laiath/tasks/x\n1. `id; ls -l /dev/dri`", [c("id; ls -l /dev/dri")])
    assert _one(r)["what"] == "host readiness"
    r = _run("r", 1, "SUBTASK: t1\nRun probe", [c(VS + " probe .laiath/tasks/x")])
    assert _one(r)["what"] != "host readiness"


@pytest.mark.parametrize("cmds,prompt,tiers,want", [
    ([VS + " run t C05 --at-base"], "p", None, "at-base baseline C05"),
    ([VS + " run t --tier smoke"], "p", None, "smoke sweep"),
    ([VS + " run t --tier full"], "p", None, "full sweep"),
    ([VS + " run t --remaining"], "p", None, "remaining sweep"),
    ([VS + " run t --stale"], "p", None, "rerun stale"),
    ([VS + " run t V07"], "p", {"V07": "smoke"}, "run smoke case V07"),
    ([VS + " run t V07"], "p", {"V07": "full"}, "run full case V07"),
    ([VS + " run t V07"], "p", {}, "run case V07"),
    ([VS + " run t V07"], "p", {"V07": "tier1"}, "run tier1 case V07"),
    ([VS + " probe t"], "p", None, "probe"),
    ([VS + " promote t --target V07"], "p", None, "promote for V07"),
    ([VS + " redteam t"], "p", None, "redteam"),
    ([VS + " stamp t", VS + " run t --tier smoke", VS + " lint t", VS + " run t --help"], "p", None, "smoke sweep"),
    ([VS + " run t --tier smoke", VS + " run t --tier smoke", VS + " run t --tier full"], "p", None, "smoke sweep then full sweep"),
    (["cd laiath && cargo build --release --features sycl,http"], "p", None, "build engine"),
    (["bash build-laiath-api.sh"], "p", None, "build engine"),
    (["cargo test -p laiath-api"], "p", None, "cargo test"),
    (["python -m pytest x -q"], "p", None, "pytest"),
    (["ls"], "SUBTASK: t1\nDebug-graph experiment exp-3 of G", None, "experiment exp-3"),
    (["ls"], "run exp-2 now", None, "experiment exp-2"),
    (["ls"], "SUBTASK: t1\nsomething else", None, "something else"),
])
def test_l_label_table(cmds, prompt, tiers, want):
    r = _run("r", 1, prompt, [(c, False, False) for c in cmds])
    assert rw.derive([r], [], tiers=tiers)[0]["what"] == want


def test_h2_j60_shape():
    cmd = ("stamp_x; " + VS + " stamp .laiath/tasks/T ; nohup sh -c 'cd /work/laiath && python .laiath/scripts/validation_status.py "
           "run .laiath/tasks/T --tier smoke' > .laiath/tmp/smoke.log 2>&1 &")
    it = _one(_run("r", 1, "p", [(cmd, False, False)]))
    assert "run <task> --tier smoke" in it["cmd"] and "stamp <task> then run <task> --tier smoke" in it["cmd"]
    assert it["what"] == "smoke sweep" and it["status"] == "background"


@pytest.mark.parametrize("call,want", [
    (VS + " run t --remaining --force", "remaining sweep (forced)"),
    (VS + " run t --tier smoke --force", "smoke sweep (forced)"),
    (VS + " run t --stale --target V07,V08", "rerun stale for V07,V08"),
    (VS + " stamp t", "stamp"),
])
def test_l2_flags(call, want):
    assert _one(_run("r", 1, "p", [(call, False, False)]))["what"] == want


def test_l2_target_cut():
    ids = ",".join("V%02d" % i for i in range(20))
    w = _one(_run("r", 1, "p", [(VS + " run t --stale --target " + ids, False, False)]))["what"]
    assert w == "rerun stale for " + ids[:30]


def test_g2_launch_and_poll():
    L = "nohup sh -c 'x' > .laiath/tmp/smoke.log 2>&1 &"
    P = "sleep 240; tail -5 .laiath/tmp/smoke.log"
    assert _one(_run("r", 1, "p", [(L, False, False), (P, False, False)]))["status"] == "done"
    assert _one(_run("r", 1, "p", [(L, False, False)]))["status"] == "background"
    assert _one(_run("r", 1, "p", [("nohup x &", False, False), (P, False, False)]))["status"] == "done"
    assert _one(_run("r", 1, "p", [(L, False, False), ("wait", False, False)]))["status"] == "done"
    assert _one(_run("r", 1, "p", [(L + "\nsleep 5; tail .laiath/tmp/smoke.log", False, False)]))["status"] == "done"
    assert _one(_run("r", 1, "p", [(L, False, False), ("echo other", False, False)]))["status"] == "background"


def test_g4_poll_not_failed():
    ok = (VS + " run t C1", False, False)
    assert _one(_run("r", 1, "p", [ok, ("grep -c PASS .laiath/tmp/x.log", True, False)]))["status"] == "done"
    assert _one(_run("r", 1, "p", [(VS + " run t C1", True, False), ("grep -c PASS .laiath/tmp/x.log", False, False)]))["status"] == "failed"
    assert _one(_run("r", 1, "p", [("tail x", False, False), ("grep y", True, False)]))["status"] == "failed"


def test_prompt_cut():
    assert len(_one(_run("r", 1, "x" * 900))["prompt"]) == 400


def test_i_cap_and_counts(monkeypatch):
    items = [dict(t=float(i), aid="r%d" % i, status="done", nodes=[], **{"for": "main"}) for i in range(105)]
    monkeypatch.setattr(rw, "derive", lambda runners, reports, **kw: items)
    ctx = SimpleNamespace(layout={}, now=0.0)
    out = rw.block(ctx, {}, {}, [])
    assert len(out["items"]) == 100 and out["truncated"] == 5 and out["count"] == 105
    assert out["items"][0]["t"] == 104.0 and out["items"][-1]["t"] == 5.0
    assert sum(out["by_for"].values()) == 105 and out["by_stage"] == {"": 105}
    assert main_work.MAX_ITEMS == 100


def test_j_nodes_from_acts_and_by_stage(tmp_path):
    sim = hs.Sim(tmp_path / "w", elapsed=4000)
    hs._plan_phase(sim)
    rid = sim.runner(VS + " probe .laiath/tasks/x")
    sim.flush()
    _p, snap = tpos._snap(sim, tmp_path)
    rwk = snap["flow"]["runner_work"]
    assert rwk["count"] == 1 and rwk["items"][0]["aid"] == rid
    assert sum(rwk["by_stage"].values()) >= 1
    nodes = rwk["items"][0]["nodes"]
    assert nodes == [n["id"] for n in snap["flow"]["nodes"] if n["id"] in nodes]  # flow order
    if not nodes:
        assert rwk["by_stage"][""] == 1


def test_k_integration_keys_and_empty(tmp_path):
    sim = hs.Sim(tmp_path / "w", elapsed=4000)
    hs._plan_phase(sim)
    sim.runner(VS + " run .laiath/tasks/x --tier smoke")
    sim.runner(VS + " run .laiath/tasks/x --remaining")
    _p, snap = tpos._snap(sim, tmp_path)
    rwk = snap["flow"]["runner_work"]
    assert set(rwk) == {"count", "truncated", "by_for", "by_status", "by_stage", "by_for_node", "exp_running", "items"}
    assert rwk["count"] == 2 == len(rwk["items"]) and rwk["truncated"] == 0
    assert set(rwk["items"][0]) == {"t", "aid", "for", "for_aid", "for_why", "for_node", "what", "cmd", "status", "nodes", "exp", "exp_running", "prompt"}
    assert rwk["items"][0]["t"] >= rwk["items"][1]["t"]
    sim2 = hs.Sim(tmp_path / "w2", elapsed=4000)
    hs._plan_phase(sim2)
    _p, snap2 = tpos._snap(sim2, tmp_path / "o2")
    e = snap2["flow"]["runner_work"]
    assert e["count"] == 0 and e["items"] == [] and e["by_for"] == {}


# ---- WP41d rows: requester rules, for_node, by_for_node, exp_running ----

def test_m_for_node():
    rep = _rep("d1", "debug", 10, "NEXT: runner C05")
    rn = {"d1": "dbg_debug"}
    kw = dict(report_nodes=rn, node_ids={"main_agent", "dbg_debug"})
    assert rw.derive([_run("r1", 20, "C05")], [rep], **kw)[0]["for_node"] == "dbg_debug"
    assert rw.derive([_run("r1", 20, "zzz")], [rep], **kw)[0]["for_node"] == "main_agent"
    assert rw.derive([_run("r1", 20, "zzz")], [rep], report_nodes=rn, node_ids={"dbg_debug"})[0]["for_node"] is None
    assert rw.derive([_run("r1", 20, "C05")], [rep], report_nodes={}, node_ids={"main_agent"})[0]["for_node"] is None
    it = rw.derive([_run("r1", 20, "")], [rep], **kw)[0]
    assert it["for"] == "unknown" and it["for_node"] is None


def test_m2_tie_node_latest_in_flow_order(tmp_path):
    sim = hs.Sim(tmp_path / "w", elapsed=4000)
    hs._plan_phase(sim)
    _p, snap = tpos._snap(sim, tmp_path)  # real flow node ids
    ids = [n["id"] for n in snap["flow"]["nodes"]]
    a, b = ids[1], ids[3]
    acts = {a: [dict(t=5.0, aid="d1")], b: [dict(t=5.0, aid="d1")]}
    ctx = SimpleNamespace(layout={}, now=0.0)
    a1 = SimpleNamespace(type="debug", t0=1.0, t1=9.0)
    import runner_work as m
    seen = {}
    orig = m.derive
    m.derive = lambda *x, **kw: seen.update(kw) or []
    try:
        orig_c = (m.collect.resolve_ended, m.collect.is_main, m.collect.agent_path, m.collect.agent_running, m.collect.handback)
        m.collect.resolve_ended = lambda c: set()
        m.collect.is_main = lambda x: False
        m.collect.agent_path = lambda c, aid: None
        m.collect.agent_running = lambda *x, **kw: False
        m.collect.handback = lambda x: "NEXT: runner C05"
        m.block(ctx, {"d1": a1}, acts, ids)
    finally:
        m.derive = orig
        (m.collect.resolve_ended, m.collect.is_main, m.collect.agent_path, m.collect.agent_running, m.collect.handback) = orig_c
    assert seen["report_nodes"] == {"d1": b}


def test_n_by_for_node(monkeypatch):
    items = [dict(t=float(i), aid="r%d" % i, status="done", nodes=[], for_node="dbg_debug" if i % 2 else "main_agent",
                  exp_running=False, **{"for": "main"}) for i in range(105)]
    items[1]["status"] = "running"
    items[3].update(status="background", exp_running=True)
    items[4]["for_node"] = None
    monkeypatch.setattr(rw, "derive", lambda runners, reports, **kw: items)
    out = rw.block(SimpleNamespace(layout={}, now=0.0), {}, {}, [])
    d, m = out["by_for_node"]["dbg_debug"], out["by_for_node"]["main_agent"]
    assert d == {"count": 52, "running": 2} and m == {"count": 52, "running": 0}
    assert out["exp_running"] == 1 and len(out["items"]) == 100


_J59 = [
    "NEXT: test-environment fix the GPU env, then dispatch `runner` for validation_status.py run <task> V19",
    "NEXT: plan V08 - TESTSET-WRONG, `validation_status.py run <task> V08` fails",
    "NEXT: plan V19 - TESTSET-WRONG ...",
]


def test_o_j59_next_texts_are_not_requests():
    reps = [_rep("d%d" % i, "debug", 10 + i, t) for i, t in enumerate(_J59)]
    it = rw.derive([_run("r1", 50, "please run V19 now")], reps, case_ids={"V08", "V19"}, node_ids={"main_agent"})[0]
    assert it["for"] == "main" and it["for_node"] == "main_agent" and it["for_aid"] is None


def test_p_request_rules():
    assert rw._request_text("NEXT: implement WP3 (C05 regression)") == ""
    smoke = "NEXT: main proceeds with the smoke sweep (`validation_status.py run <task> --tier smoke`) via `runner`"
    rep = _rep("d1", "debug", 10, smoke)
    assert rw._request_text(smoke) == smoke
    it = _one(_run("r1", 20, "run validation_status.py run t --tier smoke"), [rep])
    assert it["for"] == "debug" and it["for_aid"] == "d1"
    rep = _rep("d2", "debug", 10, "NEXT: runner V77")
    assert _one(_run("r1", 20, "V77"), [rep])["for"] == "debug"
    assert _one(_run("r1", 20, "V77"), [rep])["for_aid"] == "d2"
    assert rw._tokens("NEXT: runner V77 V78", case_ids={"V78"}) == {("case", "V78")}
    assert rw._tokens("NEXT: runner V77", case_ids=set()) == set()
    assert rw._tokens("NEXT: via runner probe") == set()
    assert rw._tokens("NEXT: runner to rerun the sweep") == set()  # `runner <id>` head: a plain word is not an id
    assert rw._tokens("NEXT: runner exp-4 (C05)", case_ids=set()) == {("exp", "exp-4")}


def test_q_waiting_line_start():
    assert rw._request_text("done before WAITING ON EXPERIMENT needed later") == ""
    assert rw._request_text("WAITING ON EXPERIMENT exp-3 — g") != ""
    assert rw._request_text("  WAITING ON EXPERIMENT exp-3") != ""
    assert rw._request_text("WAITING ON EXPERIMENT exp-3 more words") == ""


def test_r_default_main_rules():
    tm = lambda who: '<teammate-message teammate_id="%s" summary="s">go</teammate-message>' % who  # noqa: E731
    assert _one(_run("r1", 20, "something"))["for"] == "main"
    r = _run("r1", 20, tm("team-lead"))
    r["teammate_from"] = "team-lead"
    assert _one(r)["for"] == "main"
    r = _run("r1", 20, tm("worker-2"))
    r["teammate_from"] = "worker-2"
    assert _one(r)["for"] == "unknown"
    assert _one(_run("r1", 20, ""))["for"] == "unknown"


def test_g3_exp_running(tmp_path):
    rep = _rep("d1", "debug", 10, "WAITING ON EXPERIMENT exp-1 — g")
    its = rw.derive([_run("r1", 20, "Debug-graph experiment exp-1", [("nohup x &", False, False)])], [rep],
                    exp_status={"exp-1": "running"}, report_nodes={"d1": "dbg_debug"}, node_ids={"dbg_debug"})
    it = its[0]
    assert it["exp"] == "exp-1" and it["exp_running"] is True and it["status"] == "background"
    assert it["for"] == "debug" and it["for_node"] == "dbg_debug"
    assert rw._exp_status(None) == {}
    (tmp_path / "debug-graph.json").write_text('{"experiments": [{"id": "exp-1", "status": "running"}, {"id": "exp-2", "status": "done"}]}')
    (tmp_path / "debug-graph-b.json").write_text("{bad")
    assert rw._exp_status(tmp_path) == {"exp-1": "running", "exp-2": "done"}


def _frozen_items(var, **kw):
    import os
    from argparse import Namespace
    import collect
    c = os.environ.get(var)
    if not c:
        pytest.skip(var + " unset")
    base = dict(dump=None, work=None, projects_dir=None, task_dir=None, issue=None, build=None, run_url=None, env="local", model=None,
                timeout_h=None, cost_limit=None, out=None, interval=5, max_hours=None, artifacts=None, path_map=None)
    base.update(kw)
    snap = collect.build_snapshot(collect.load_ctx(Namespace(**base)))
    return {it["aid"][:8]: it for it in snap["flow"]["runner_work"]["items"]}


def _external_layout(c, **kw):
    return dict(home=c + "/harness-home", laiath=c + "/laiath-nohistory", artifacts=c + "/artifacts",
                path_map="/work/laiath=%s/laiath-nohistory,/work/home=%s/harness-home,/work/artifacts=%s/artifacts" % (c, c, c), **kw)


def test_t_frozen_j59():
    import os
    items = _frozen_items("HM_J59_COPY", **_external_layout(os.environ.get("HM_J59_COPY", ""), now=1792082366.0, issue="1569", build="59",
                                                    env="ptl-linux", model="sonnet", timeout_h=10.0, cost_limit="80"))
    for k in ("ab6d0111", "aa4fb0b8", "a42d0f73"):
        assert items[k]["for"] == "main"


def test_t_frozen_j60():
    import os
    items = _frozen_items("HM_J60_COPY", **_external_layout(os.environ.get("HM_J60_COPY", ""), now=1792125106.0, issue="1490", build="60",
                                                    env="use-remote-test-client", model="sonnet", timeout_h=10.0, cost_limit="100"))
    for k, who in (("a11d5b29", "ad14b10d"), ("a0a9f6ca", "a7c4c4d1"), ("a90e71c6", "a24ec24b")):
        assert (items[k]["for_aid"] or "").startswith(who)


def test_t_frozen_local():
    import os
    c = os.environ.get("HM_LOCAL_COPY", "")
    if not c:
        pytest.skip("HM_LOCAL_COPY unset")
    items = _frozen_items("HM_LOCAL_COPY", home=c + "/home", laiath=c + "/repo", projects_dir=c + "/proj",
                          task_dir=c + "/repo/.laiath/tasks/10-14-harness-monitor-page", now=float(open(c + "/now.txt").read()))
    tm = [i for i in items.values() if "<teammate-message" in i["prompt"] and 'teammate_id="team-lead"' in i["prompt"]]
    assert tm and all(i["for"] == "main" for i in tm)


@pytest.mark.parametrize("flag", ["smoke", "full", "tier0", "tier1", "tier2", "all"])
def test_tier_labels_new_names(flag):
    c = lambda s: (s, False, False)  # noqa: E731
    for form in ("--tier " + flag, "--tier=" + flag):
        assert _one(_run("r", 1, "p", [c(VS + " run t " + form)]))["what"] == flag + " sweep"
    assert rw._FLAGS["--tier " + flag].search("run <task> --tier " + flag)
    for tier in ("smoke", "full", "tier0", "tier1", "tier2"):
        r = _run("r", 1, "p", [c(VS + " run t V07")])
        assert rw.derive([r], [], tiers={"V07": tier})[0]["what"] == "run %s case V07" % tier


def test_sweep_fail_regex_tier1():
    import flow_state
    for tier in ("tier0", "tier1", "tier2", "smoke", "full"):
        assert flow_state._SWEEP_FAIL.search("V07 %s gpu FAIL 75 /work/p/V07.log" % tier)
    assert not flow_state._SWEEP_FAIL.search("V07 tier3 gpu FAIL 75 /work/p/V07.log")
    assert not flow_state._SWEEP_FAIL.search("V07 tier1 gpu PASS 75 /work/p/V07.log")


def test_prep_runner_flag_and_owner():
    import artifacts
    c = lambda s: (s, False, False)  # noqa: E731
    for form in ("--tier prep", "--tier=prep"):
        assert _one(_run("r", 1, "p", [c(VS + " run t " + form)]))["what"] == "prep sweep"
    assert rw._FLAGS["--tier prep"].search("run <task> --tier prep")
    assert not rw._FLAGS["--tier prep"].search("run <task> --tier prepare")
    r = _run("r", 1, "p", [c(VS + " run t V07")])
    assert rw.derive([r], [], tiers={"V07": "prep"})[0]["what"] == "run prep case V07"
    # a validation-status.json write by a prep act is credited to node `prep`
    vs = {"owner": "smoke"}
    ver = {"writer": {"node": "prep"}}
    assert artifacts.credit(vs, ver) == "prep"
    assert artifacts.credit(vs, {"writer": {"node": "main_agent"}}) == "smoke"
    assert "prep" in artifacts.OWNER_NODES["smoke"] and "prep" in artifacts.RUNS_NODES
