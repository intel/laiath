# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L39/L40: regression pins on frozen copies (env-gated like the sparse test).

HM_J59_COPY   = external run #59 snapshot copy (loader = the run3.py Namespace, now=1792082366.0)
HM_LOCAL_COPY = frozen copy of a local session: proj/ (jsonl + subagents), repo/.laiath/tasks/<task>, now.txt
  Transcripts must keep their source mtimes (agent_running reads file mtime): copy with copy2 / `cp -p`.
"""
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect  # noqa: E402

J59 = os.environ.get("HM_J59_COPY")
LOCAL = os.environ.get("HM_LOCAL_COPY")
TASK = "10-14-harness-monitor-page"


def _snap(args):
    return collect.build_snapshot(collect.load_ctx(Namespace(**args)))


def _common(**kw):
    base = dict(dump=None, work=None, projects_dir=None, task_dir=None, issue=None, build=None, run_url=None,
                env="local", model=None, timeout_h=None, cost_limit=None, out=None, interval=5, max_hours=None,
                artifacts=None, path_map=None)
    base.update(kw)
    return base


def _runs(snap):
    return {n["id"]: n.get("runs") for n in snap["flow"]["nodes"]}


@pytest.mark.skipif(not J59, reason="HM_J59_COPY unset")
def test_j59_pins():
    c = J59
    ctx = collect.load_ctx(Namespace(**_common(
        home=c + "/harness-home", laiath=c + "/laiath-nohistory", artifacts=c + "/artifacts", now=1792082366.0,
        issue="1569", build="59", env="ptl-linux", model="sonnet", timeout_h=10.0, cost_limit="80",
        path_map=f"/work/laiath={c}/laiath-nohistory,/work/home={c}/harness-home,/work/artifacts={c}/artifacts")))
    snap = collect.build_snapshot(ctx)
    ag = snap["header"]["current_agents"]
    assert [(a["type"], a["desc"]) for a in ag] == [("runner", "Runner remaining sweep")]
    # K6 class a/b: only the running case's tier node is lit (no hard-coded {full, tier2} span); the node comes from the copy
    rc = snap["validation"]["running_case"]
    assert rc, "the #59 copy has a running case at its snapshot time"
    node = {"tier0": "smoke", "tier1": "full", "tier2": "tier2"}[collect._case_tiers(ctx.task_dir)[str(rc)]]
    assert set(snap["flow"]["position"]) == {node}
    pr = sorted(snap["problems"], key=lambda p: p["ordinal"])  # ordinal = the compute order the pins were taken in
    assert len(pr) == 4
    assert pr[0]["state"] == "fixed" and pr[0]["cases"] == ["V03"]
    assert pr[1]["state"] == "env" and pr[1]["cases"] == [] and "cargo" in (pr[1].get("title") or "").lower() + str(pr[1].get("root_cause") or "").lower()
    assert [(p["state"], p["cases"]) for p in (pr[2], pr[3])] == [("fixed", ["V08"]), ("fixed", ["V19"])]
    runs = _runs(snap)
    assert runs["plan"] == 1 and runs["fix_plan"] == 3
    # FIX27b: the runner that ran fix-verify, --stale and promote lights all three stages, no bypass over them
    assert runs["dbg_rerun_stale"] == 1 and runs["dbg_promote_commit"] >= 1
    assert not [e for e in snap["flow"]["edges"] if (e["from"], e["to"], e["kind"]) == ("dbg_fix_verify", "dbg_code_gate", "bypass")
                and e["count"]]
    # WP30a (plan D30/D38): edges carry only on evidence; the cargo-fetch debug (no in-flow cause) enters from Main
    ec = {(e["from"], e["to"], e["kind"]): e["count"] for e in snap["flow"]["edges"]}
    # R8: implement NOT-MINE -> debug (2) and implement LINT-TESTSET -> plan (1) no longer have a carrying edge: they enter from Main
    assert ('implement', 'dbg_debug', 'fail') not in ec and ('implement', 'fix_plan', 'return') not in ec
    assert [ec[k] for k in (('smoke', 'dbg_debug', 'fail'), ('main_agent', 'dbg_debug', 'entry'),
                            ('dbg_debug', 'fix_plan', 'return'), ('code_review', 'fix_plan', 'fail'),
                            ('main_agent', 'fix_plan', 'entry'))] == [1, 3, 1, 0, 2]
    rows = {r["id"]: r for r in snap["subtasks"]["rows"]}
    # FIX27a: a research agent carrying SUBTASK + the same WP-BRIEF no longer binds to the implement row
    assert [(rows[i]["started_at"], rows[i]["ended_at"], rows[i]["duration_s"], rows[i]["agent_type"])
            for i in ("t3", "t4", "t5")] == [
        (1792078103.822, 1792078640.999, 537.2, "implement"),
        (1792078142.898, 1792078247.852, 105.0, "implement"),
        (1792078316.78, 1792078411.507, 94.7, "implement")]
    assert not [r for r in rows.values() if "," in (r["agent_type"] or "")]
    assert (rows["t35"]["owner"], rows["t35"]["status"]) == ("runner", "running")
    assert (rows["t34"]["owner"], rows["t34"]["status"]) == ("check", "completed")
    assert (rows["t33"]["owner"], rows["t33"]["status"]) == ("runner", "completed")
    # WP30c (plan D38a-D44): user events, Main hands-on totals, entry cause; stage `hands_on` / item node+why are WP30e's
    nd = {n["id"]: n for n in snap["flow"]["nodes"]}
    assert nd["end_user"]["runs"] == 1
    assert {k: nd["end_user"]["user_events"][k] for k in ("messages", "interrupts", "answers", "last_kind")} == dict(
        messages=1, interrupts=0, answers=0, last_kind="message")
    assert (nd["main_agent"]["hands_on"], nd["main_agent"]["hands_on_denied"]) == (0, 1)
    tk = [e for e in snap["flow"]["edges"] if e["kind"] == "talk"]
    assert [(e["count"], e["state"]) for e in tk] == [(1, "traversed")]
    assert {(e["to"], e["count"], e["by_user"]) for e in snap["flow"]["edges"] if e["kind"] == "entry"} == {
        ("fix_plan", 2, 0), ("dbg_debug", 3, 0), ("full", 0, 0), ("tier2", 0, 0)}
    # K6 class a/b: the entry edge into the running case's tier node is current, the other tier node's is not
    assert {e["to"] for e in snap["flow"]["edges"] if e["kind"] == "entry" and e["into_current"]} == {node} & {"full", "tier2"}
    other = [(e["state"], e["current"]) for e in snap["flow"]["edges"]
             if e["kind"] == "entry" and e["to"] in ("full", "tier2") and e["to"] != node]
    assert other and all(cur is False for _st, cur in other)
    mw = snap["flow"]["main_work"]
    assert mw["status"] == "ok" and mw["truncated"] == 0 and len(mw["items"]) == 1
    assert mw["hook_path"].replace("\\", "/").endswith("laiath-nohistory/.claude/hooks/headless-main-gate.py")
    assert (mw["items"][0]["class"], mw["items"][0]["denied"]) == ("cargo", True)
    # WP30e (plan R5b.3): every #59 hands-on call is denied (D40b) -> no stage badge, no attributed item
    assert [n["id"] for n in snap["flow"]["nodes"] if not n.get("external") and n["hands_on"]] == []
    assert [it for it in mw["items"] if it["node"]] == []
    assert mw["items"][0]["during"] == {"rel": "in", "nodes": ["code_review"]} and mw["during_summary"] == []


@pytest.mark.skipif(not LOCAL, reason="HM_LOCAL_COPY unset")
def test_local_session_pins():
    c = LOCAL
    snap = _snap(_common(
        home=c + "/home", laiath=c + "/repo", projects_dir=c + "/proj",
        task_dir=c + "/repo/.laiath/tasks/" + TASK, now=float(Path(c, "now.txt").read_text())))
    assert [(a["type"], a["desc"], a["running_s"]) for a in snap["header"]["current_agents"]] == [
        ("implement", "Regression pins for monitor", 31.8)]
    assert snap["flow"]["position"] == ["implement"]
    assert [(p["agent_id"], p["state"], p["cases"]) for p in sorted(snap["problems"], key=lambda p: p["ordinal"])] == [
        ("adebug-hm-3da2e6bd337db319", "fixed", []),
        ("adebug-flow-e948bcd91090b52c", "fixed", []),
        ("adebug-rows-d0bc7661067602bb", "open", []),
        ("adebug-xgroup-d1fd924f69049452", "fixed", []),
        ("adebug-time-65ae77abbf04d814", "open", []),
        ("a191390b2cbfee98e", "fixed", []),
        ("a357534a17aa0cb03", "open", []),
        ("a812ce6e9a3611627", "open", ["V19", "V08"]),
        ("a9ceaa18182bb2d76", "open", ["C04"])]
    assert _runs(snap) == dict(
        gguf=0, plan=2, plan_review=0, implement=14, build_ult=0, code_review=8, smoke=0, full=0, tier2=0, result_review=0, finish=2,
        fix_plan=4, fix_plan_review=4, fix_implement=6, dbg_debug=9, dbg_build_ult=0, dbg_fix_verify=0, dbg_rerun_stale=0, dbg_promote_commit=0,
        dbg_code_gate=4, end_user=43, main_agent=0)
    h = snap["header"]
    assert {k: h[k] for k in ("plan_review_fail", "code_review_fail", "result_review_fail", "problems_fixed",
                              "problems_open", "cases_pass", "cases_total", "compactions", "resolve_state")} == dict(
        plan_review_fail=1, code_review_fail=0, result_review_fail=0, problems_fixed=4, problems_open=5,
        cases_pass=0, cases_total=0, compactions=11, resolve_state="running")
    # WP30c: user events of the frozen local session, Main hands-on totals (headless-main-gate loaded from the frozen repo copy)
    nd = {n["id"]: n for n in snap["flow"]["nodes"]}
    ue = nd["end_user"]["user_events"]
    assert (ue["messages"], ue["interrupts"], ue["answers"], ue["last_kind"]) == (43, 0, 3, "message")
    assert (nd["main_agent"]["hands_on"], nd["main_agent"]["hands_on_denied"]) == (38, 1)
    assert [(e["count"], e["state"]) for e in snap["flow"]["edges"] if e["kind"] == "talk"] == [(43, "traversed")]
    assert {e["to"]: (e["count"], e["by_user"]) for e in snap["flow"]["edges"] if e["kind"] == "entry"} == {
        "plan": (2, 2), "implement": (10, 0), "code_review": (1, 1), "fix_plan": (2, 1), "fix_implement": (4, 0), "dbg_debug": (8, 8)}
    assert {e["to"] for e in snap["flow"]["edges"] if e["kind"] == "entry" and e["into_current"]} == {"implement"}
    ed = {(e["from"], e["to"], e["kind"]): e for e in snap["flow"]["edges"]}
    assert (ed[("fix_plan", "fix_plan_review", "next")]["count"], ed[("fix_plan", "fix_plan_review", "next")]["state"]) == (4, "traversed")
    assert (ed[("fix_plan_review", "fix_implement", "next")]["count"], ed[("fix_plan_review", "fix_implement", "next")]["state"]) == (1, "traversed")
    assert (ed[("plan", "implement", "bypass")]["state"], ed[("plan", "implement", "bypass")]["count"]) == ("active", 4)
    assert (nd["plan_review"]["state"], nd["fix_plan_review"]["state"]) == ("unobserved", "done")
    mw = snap["flow"]["main_work"]
    assert mw["status"] == "ok" and mw["truncated"] == 0 and len(mw["items"]) == 39
    assert mw["hook_path"].replace("\\", "/").endswith("hm_local_copy/repo/.claude/hooks/headless-main-gate.py")
    # WP30e (plan R5b.3, user-OKed wp30d-attribution-local.txt): conservative attribution, zero stage badges, 38 unattributed
    assert [n["id"] for n in snap["flow"]["nodes"] if not n.get("external") and n["hands_on"]] == []
    assert [it for it in mw["items"] if it["node"]] == []
    assert sum(1 for it in mw["items"] if not it["node"] and not it["denied"]) == 38
    # WP39a (plan R5d.5 D48): the steps in progress per hands-on call (context only; the stage badges above stay none)
    assert [(d["rel"], d["nodes"], d["count"]) for d in mw["during_summary"]] == [
        ("before", [], 8), ("after", ["code_review"], 7), ("in", ["fix_implement"], 6), ("in", ["fix_plan"], 4),
        ("in", ["dbg_debug"], 3), ("in", ["code_review", "dbg_debug"], 3), ("in", ["implement"], 2), ("in", ["code_review"], 2),
        ("after", ["dbg_debug"], 1), ("in", ["dbg_code_gate"], 1), ("after", ["fix_plan"], 1)]
    assert sum(d["count"] for d in mw["during_summary"]) == 38
    assert [it["during"] for it in mw["items"] if it["denied"]] == [{"rel": "in", "nodes": ["fix_plan"]}]
