#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""epic_tests.py: plan validator, mandatory set, test-state JSON, final holder selector.
Plain script: `python .laiath/scripts/tests/_test_epic_tests.py [validate|mandatory|state|final ...]` (no args = all).
Every subprocess is one bounded call (a single `python -I -c` import check, no loops)."""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
import acceptance_catalog  # noqa: E402
import epic_tests  # noqa: E402


def expect(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)


def sess(k, stage, kind, tiers, run, defer=(), caps=None):
    s = {"k": k, "stage": stage, "session": kind, "title": f"t{k}", "goal": "g", "acceptance": ["a"],
         "out_of_scope": [], "tests": {"tiers": list(tiers), "run": list(run), "defer": list(defer)}}
    if caps is not None:
        s["caps"] = list(caps)
    return s


DEFER_SCOPE = {"user_tests": {"mode": "extend", "entries": [
    {"id": "u-def", "kind": "quality", "bind": {"value": "deferrable", "basis": "test"}}]}}


def base_plan(stages=("S1", "S2", "S3"), caps=(None, None, None)):
    """ME plan: every bound item runs at its owning session (S3 perf runs perf-sweep); S1 defers the deferrable
    user test `u-def` to S2 (light run) and S2 runs it (validate with scope=DEFER_SCOPE)."""
    p = {"schema": epic_tests.PLAN_SCHEMA, "epic": "e", "title": "E", "task_type": "ME",
         "items": [{"id": "heavy-x", "title": "heavy"}],
         "sessions": [sess(1, stages[0], "quality", ["tier0"], [], caps=caps[0]),
                      sess(2, stages[1], "quality", ["tier0", "tier1"], ["heavy-x"], caps=caps[1]),
                      sess(3, stages[2], "perf", ["tier0", "tier2"], [], caps=caps[2])]}
    where = {epic_tests._label(s): i for i, s in enumerate(p["sessions"])}
    for m in epic_tests.mandatory_set(p, "ME", DEFER_SCOPE):
        if m["item"] != "u-def":
            p["sessions"][where[m["first"]]]["tests"]["run"].append(m["item"])
    p["sessions"][0]["tests"]["defer"] = [{"item": "u-def", "to": f"{stages[1]}/quality", "light": "run"}]
    p["sessions"][1]["tests"]["run"].append("u-def")
    return p


def enriched(p):
    return epic_tests.enrich(p, ".laiath/tasks/e", "ME", DEFER_SCOPE)


def codes(findings):
    return {f.split(":", 1)[0] for f in findings}


# --------------------------------------------------------------------------- U1

def test_full_roadmap():
    """Scope-roadmap path (no handoff): order, truncation + not_done, regroup needs deviation_reason, plan-type."""
    rm = [("A", "quality", ["tool_calling"]), ("B", "quality", []), ("C", "perf", [])]
    shape = ("roadmap-mismatch", "plan-type", "plan-schema")

    def rf(p, entries=rm, **kw):
        kw.setdefault("task_type", "ME")
        fs = epic_tests.validate_plan(p, entries, enriched=False, scope=DEFER_SCOPE, full_roadmap=True, **kw)
        return [x for x in fs if x.split(":", 1)[0] in shape]

    def plan(**top):
        p = base_plan(("A", "B", "C"), (["tool_calling"], [], []))
        p.update(top)
        return p

    expect(rf(plan()) == [], f"exact roadmap plan: {rf(plan())}")
    cut = plan()
    cut["sessions"] = cut["sessions"][:2]
    cut["not_done"] = ["C/perf"]
    expect(rf(cut, max_sessions=2) == [], f"truncated plan with not_done: {rf(cut, max_sessions=2)}")
    cut["not_done"] = ["B/perf"]
    expect(any(x.startswith("roadmap-mismatch") for x in rf(cut, max_sessions=2)), "wrong not_done -> mismatch")
    cut["deviation_reason"] = "a reason of well over twenty characters"
    expect(any(x.startswith("roadmap-mismatch") for x in rf(cut, max_sessions=2)),
           "wrong not_done + long reason still mismatch")
    order = plan()
    order["sessions"][0], order["sessions"][1] = order["sessions"][1], order["sessions"][0]
    expect(any(x.startswith("roadmap-mismatch") for x in rf(order)), "wrong order -> mismatch")
    order["deviation_reason"] = "a reason of well over twenty characters"
    expect(any(x.startswith("roadmap-mismatch") for x in rf(order)), "wrong order + long reason still mismatch")
    regroup = base_plan(("A", "B", "C"), (["tool_calling", "thinking"], [], []))
    expect(any(x.startswith("roadmap-mismatch") for x in rf(regroup)), "caps regroup -> mismatch")
    regroup["deviation_reason"] = "short reason"
    expect(any(x.startswith("roadmap-mismatch") for x in rf(regroup)), "caps regroup + short reason -> mismatch")
    regroup["deviation_reason"] = "merged thinking into the first stage"
    expect(rf(regroup) == [], f"caps regroup + 25-char reason ok: {rf(regroup)}")
    nd = base_plan(("S1", "S2", "S3"))
    nd["not_done"] = ["S4/quality"]
    fs = epic_tests.validate_plan(nd, [("S1", "quality", []), ("S2", "quality", []), ("S3", "perf", [])],
                                  enriched=False, scope=DEFER_SCOPE)
    expect(any(x.startswith("plan-schema: not_done needs") for x in fs), f"not_done on handoff path: {fs}")
    for tt in ("general", None):
        p = plan()
        p.pop("task_type")
        fs = rf(p, task_type=tt)
        expect(any(x.startswith("plan-type: ") for x in fs), f"task_type {tt!r} -> plan-type: {fs}")
    bad = plan(not_done="C/perf")
    expect(any(x.startswith("plan-schema") for x in rf(bad)), "not_done must be a list")


def test_validate():
    good = enriched(base_plan())
    expect(epic_tests.validate_plan(good) == [], f"valid generic plan: {epic_tests.validate_plan(good)}")
    expect(epic_tests.validate_plan(base_plan(), enriched=False, scope=DEFER_SCOPE) == [],
           "authored plan valid for --enrich")
    rm_caps = (["tool_calling"], [], [])
    rmp = enriched(base_plan(("A", "B", "C"), rm_caps))
    rm = [("A", "quality", ["tool_calling"]), ("B", "quality", []), ("C", "perf", [])]
    expect(epic_tests.validate_plan(rmp, roadmap_entries=rm) == [],
           f"valid roadmap plan: {epic_tests.validate_plan(rmp, roadmap_entries=rm)}")
    expect(epic_tests.validate_plan(rmp, max_sessions=3, roadmap_entries=rm) == [], "max_sessions=N ok")

    def mut(fn, **kw):
        p = base_plan()
        fn(p)
        return epic_tests.validate_plan(p, enriched=False, scope=DEFER_SCOPE, **kw)

    def first_item(p):
        return p["sessions"][0]["tests"]["defer"][0]["item"]

    table = {}
    table["plan-schema"] = mut(lambda p: p["sessions"][1].__setitem__("k", 5))
    table["plan-schema/max"] = mut(lambda p: None, max_sessions=2)
    table["tier0-missing"] = mut(lambda p: p["sessions"][1]["tests"].__setitem__("tiers", ["tier1"]))
    table["roadmap-mismatch"] = mut(lambda p: None, roadmap_entries=[("S1", "quality", []), ("S2", "quality", [])])
    table["defer-target"] = mut(lambda p: p["sessions"][0]["tests"]["defer"][0].__setitem__("to", "S9/quality"))
    table["defer-target/other-kind"] = mut(lambda p: p["sessions"][0]["tests"]["defer"][0].__setitem__("to", "S3/perf"))

    def dangling(p):
        it = first_item(p)
        p["sessions"][1]["tests"]["run"].remove(it)
    table["defer-dangling"] = mut(dangling)

    def unplaced(p):
        it = first_item(p)
        p["sessions"][1]["tests"]["run"].remove(it)
        p["sessions"][0]["tests"]["defer"] = [d for d in p["sessions"][0]["tests"]["defer"] if d["item"] != it]
    table["mandatory-unplaced"] = mut(unplaced)

    def early(p):
        p["sessions"][2]["tests"]["run"].remove("perf-sweep")
        p["sessions"][0]["tests"]["run"].append("perf-sweep")
    table["mandatory-early"] = mut(early)
    table["light-missing"] = mut(lambda p: p["sessions"][0]["tests"]["defer"][0].pop("light"))
    table["light-missing/short"] = mut(lambda p: p["sessions"][0]["tests"]["defer"][0].__setitem__("light", "none: short"))
    table["waive-forbidden"] = mut(lambda p: p["sessions"][1]["tests"].__setitem__("waive", ["x"]))
    table["waive-forbidden/items"] = mut(lambda p: p["items"][0].__setitem__("not_applicable", True))
    table["item-unknown"] = mut(lambda p: p["sessions"][1]["tests"]["run"].append("nope"))
    for key, fs in table.items():
        code = key.split("/")[0]
        expect(any(f.startswith(code + ": ") for f in fs), f"{key}: expected `{code}: ...`, got {fs}")
    expect(epic_tests.validate_plan(base_plan(), enriched=False, scope=DEFER_SCOPE) == [],
           "mutations did not leak into base_plan")
    ok_none = base_plan()
    ok_none["sessions"][0]["tests"]["defer"][0]["light"] = "none: the heavy rung has no cheap form"
    expect(epic_tests.validate_plan(ok_none, enriched=False, scope=DEFER_SCOPE) == [],
           "light none with a 15+ char reason is valid")

    # bound rule (plan.md §3): a bound item is never deferred and runs at its owning entry
    def bound_defer(p):
        p["sessions"][0]["tests"]["defer"].append({"item": "conf-tier-a", "to": "S2/quality", "light": "run"})
        p["sessions"][1]["tests"]["run"].append("conf-tier-a")
    table_b = mut(bound_defer)
    tier_a = next(e for e in acceptance_catalog.load_catalog() if e.get("id") == "conf-tier-a")
    expect(any(f.startswith("bound-deferred: `conf-tier-a`")
               and f"is bound ({tier_a['bind']['basis']}) and deferred at S1/quality" in f for f in table_b),
           f"bound deferred: {table_b}")

    def bound_late(p):
        p["sessions"][0]["tests"]["run"].remove("conf-tier-a")
        p["sessions"][1]["tests"]["run"].append("conf-tier-a")
    late = mut(bound_late)
    expect(any(f.startswith("bound-deferred: `conf-tier-a`") and "not run at its owning entry `S1/quality`" in f
               for f in late), f"bound run only after its owner: {late}")
    again = base_plan()
    again["sessions"][1]["tests"]["run"].append("conf-tier-a")
    expect(epic_tests.validate_plan(again, enriched=False, scope=DEFER_SCOPE) == [], "owner may be re-run at S2")
    drow = {m["item"]: m for m in epic_tests.mandatory_set(base_plan(), "ME", DEFER_SCOPE)}
    expect(drow["u-def"].get("bind") == "deferrable" and "bind" not in drow["conf-tier-a"],
           f"deferrable user row carries bind, bound rows do not: {drow['u-def']} {drow['conf-tier-a']}")
    expect(epic_tests.validate_plan(good) == [], "deferrable user test deferred with light: run is valid")

    un = copy.deepcopy(good)
    for k in epic_tests.COMPUTED:
        un.pop(k)
    expect(any(f.startswith("plan-unenriched: ") for f in epic_tests.validate_plan(un)), "plan-unenriched")
    expect(epic_tests.validate_plan(un, enriched=False, scope=DEFER_SCOPE) == [], "--enrich input skips plan-unenriched")
    hand = copy.deepcopy(good)
    hand["sessions"][1]["title"] = "edited by hand"
    expect(any(f.startswith("mandatory-drift: ") for f in epic_tests.validate_plan(hand)), "mandatory-drift on hand edit")
    hand2 = copy.deepcopy(good)
    hand2["mandatory"] = hand2["mandatory"][1:]
    expect(any(f.startswith("mandatory-drift: ") for f in epic_tests.validate_plan(hand2)), "mandatory-drift on mandatory edit")
    expect(epic_tests.validate_plan(hand, enriched=False, scope=DEFER_SCOPE) == [], "--enrich input skips mandatory-drift")
    expect(all(": " in f for f in epic_tests.validate_plan(hand)), "finding shape `<code>: <detail>`")

    code = ("import sys; sys.path.insert(0, %r); import epic_tests; "
            "p = epic_tests.load_plan(%r); epic_tests.validate_plan(p); "
            "assert 'yaml' not in sys.modules, 'yaml imported'" % (str(SCRIPTS_DIR), str(_write_tmp(good))))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    expect(r.returncode == 0, f"import/validate pulls no yaml: {r.stderr[-300:]}")
    print("validate OK")


def _write_tmp(obj) -> Path:
    d = Path(tempfile.mkdtemp(prefix="epic_tests_"))
    p = d / "epic-plan.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


# --------------------------------------------------------------------------- U2

def test_mandatory():
    p = base_plan(("S1", "S2", "S3"), (["tool_calling"], [], []))
    ids = {m["item"]: m for m in epic_tests.mandatory_set(p, "ME")}
    for need in ("quality-me-2a", "quality-me-2b", "quality-me-2c", "conf-tier-a", "conf-renderer", "conf-tier-b",
                 "g-render", "g-tools", "perf-sweep"):
        expect(need in ids, f"mandatory has {need}")
    expect("bfcl" not in ids, "bfcl (optional) absent")
    expect("quality-me-row5" not in ids, "row5 absent")
    expect("quality-me-row5" in epic_tests.CONDITIONAL_EXCLUDED, "row5 named in CONDITIONAL_EXCLUDED")
    expect(ids["g-render"]["first"] == "S1/quality" and ids["g-render"]["kind"] == "guard", "guard first stage")
    expect(ids["perf-sweep"]["first"] == "S3/perf", "perf item first is the perf session")
    # guards: first stage only
    p2 = base_plan(("S1", "S2", "S3"), ([], ["tool_calling"], []))
    expect("g-tools" not in {m["item"] for m in epic_tests.mandatory_set(p2, "ME")}, "model-bound guard first stage only")
    # spy: explicit level keyword per session kind; injected row5 / optional rows are dropped
    real = acceptance_catalog.select
    seen = []

    def spy(*a, **kw):
        seen.append(kw)
        rows = real(*a, **kw)
        return rows + [{"id": "quality-me-row5"}, {"id": "x-optional", "optional": True}]
    acceptance_catalog.select = spy
    try:
        got = {m["item"] for m in epic_tests.mandatory_set(p, "ME")}
    finally:
        acceptance_catalog.select = real
    expect([kw.get("level") for kw in seen] == [1, 1, 2], f"select level keyword per session: {seen}")
    expect([kw.get("prior_caps") for kw in seen] == [[], ["tool_calling"], ["tool_calling"]],
           f"prior_caps = cumulative earlier caps per session: {[kw.get('prior_caps') for kw in seen]}")
    expect([kw.get("later_caps") for kw in seen] == [[], [], []], f"later_caps (no later caps in p): {seen}")
    pl = base_plan(("S1", "S2", "S3"), (["ar_decode"], ["radix_cache"], ["mtp_spec"]))
    seen.clear()
    acceptance_catalog.select = spy
    try:
        epic_tests.mandatory_set(pl, "ME")
    finally:
        acceptance_catalog.select = real
    expect([kw.get("prior_caps") for kw in seen] == [[], ["ar_decode"], ["ar_decode", "radix_cache"]],
           f"prior_caps of S1/S2/S3: {[kw.get('prior_caps') for kw in seen]}")
    expect([kw.get("later_caps") for kw in seen] == [["radix_cache", "mtp_spec"], ["mtp_spec"], []],
           f"later_caps of S1/S2/S3: {[kw.get('later_caps') for kw in seen]}")
    ps = base_plan(("S1", "S1", "S2"), (["radix_cache"], ["radix_cache"], ["mtp_spec"]))
    seen.clear()
    acceptance_catalog.select = spy
    try:
        epic_tests.mandatory_set(ps, "ME")
    finally:
        acceptance_catalog.select = real
    expect([kw.get("later_caps") for kw in seen] == [["mtp_spec"], ["mtp_spec"], []],
           f"later_caps counts later stages only: {[kw.get('later_caps') for kw in seen]}")
    expect("quality-me-row5" not in got and "x-optional" not in got, "excluded and optional rows dropped")
    # user tests
    scope = {"user_tests": {"mode": "extend", "entries": [{"id": "u-long", "kind": "quality"}]}}
    ms = epic_tests.mandatory_set(p, "ME", scope=scope)
    u = [m for m in ms if m["item"] == "u-long"]
    expect(len(u) == 1 and u[0]["kind"] == "user" and u[0]["first"] == "S1/quality", f"user test item: {u}")
    # RT-1: a perf user test is owned by the first perf session; quality/e2e/feature by the first quality session
    sc2 = {"user_tests": {"mode": "extend", "entries": [{"id": "u-q", "kind": "quality"}, {"id": "u-e", "kind": "e2e"},
                                                         {"id": "u-p", "kind": "perf"}]}}
    own = {m["item"]: m["first"] for m in epic_tests.mandatory_set(p, "ME", scope=sc2)}
    expect(own["u-p"] == "S3/perf" and own["u-q"] == "S1/quality" and own["u-e"] == "S1/quality", f"user owners: {own}")
    pp = base_plan()
    pp["sessions"][2]["tests"]["run"].append("u-p")
    sc3 = {"user_tests": {"mode": "extend", "entries": [dict(DEFER_SCOPE["user_tests"]["entries"][0]),
                                                         {"id": "u-p", "kind": "perf"}]}}
    ep = epic_tests.enrich(pp, "x", "ME", sc3)
    expect(epic_tests.validate_plan(ep, task_type="ME", scope=sc3) == [], "perf user test run only at the perf session")
    noperf = {"schema": epic_tests.PLAN_SCHEMA, "epic": "e", "title": "E", "task_type": "ME", "items": [],
              "sessions": [sess(1, "S1", "quality", ["tier0"], []), sess(2, "S2", "quality", ["tier0"], [])]}
    expect({m["item"]: m["first"] for m in epic_tests.mandatory_set(noperf, "ME", scope=sc2)}["u-p"] == "S1/quality",
           "no perf session: the perf user test stays at the first session")
    # DA-2: no deferrable row -> rows keep their four keys and the sha of four-key rows
    rows = epic_tests.mandatory_set(p, "ME")
    expect(all(set(m) == {"item", "kind", "source", "first"} for m in rows), "bound rows keep four keys")
    expect(epic_tests.enrich(p, "x", "ME")["mandatory_sha"] == epic_tests.sha(
        [{k: m[k] for k in ("item", "kind", "source", "first")} for m in rows]), "mandatory_sha of four-key rows")
    # per-session parts (plan.md §2 (b)): spy mimics `select`'s parts filter with one injected level-1 part entry
    real2 = acceptance_catalog.select

    def spy_parts(*a, **kw):
        rws = real2(*a, **kw)
        if kw.get("level") == 1 and "P" in (kw.get("parts") or []):
            rws = rws + [{"id": "fe-x", "level": 1, "applies_to": {"parts": ["P"]}}]
        return rws
    acceptance_catalog.select = spy_parts
    try:
        by_roadmap = {m["item"]: m["first"] for m in epic_tests.mandatory_set(
            p, "ME", {"parts": ["Q"], "roadmap": [{"id": "S2", "path_parts": ["P"]}]})}
        by_scope = {m["item"]: m["first"] for m in epic_tests.mandatory_set(p, "ME", {"parts": ["P"]})}
    finally:
        acceptance_catalog.select = real2
    expect(by_roadmap.get("fe-x") == "S2/quality", f"part owner is the session that names it: {by_roadmap}")
    expect(by_scope.get("fe-x") == "S1/quality", f"no roadmap path_parts: scope-wide parts: {by_scope}")
    # sha stable across key order
    e1 = epic_tests.enrich(p, "x", "ME")
    rev = [dict(reversed(list(m.items()))) for m in reversed(e1["mandatory"])]
    expect(epic_tests.sha(sorted(rev, key=lambda m: m["item"])) == epic_tests.sha(sorted(e1["mandatory"], key=lambda m: m["item"])),
           "mandatory_sha ignores row key order")
    expect(epic_tests.sha([dict(reversed(list(m.items()))) for m in e1["mandatory"]]) == e1["mandatory_sha"],
           "mandatory_sha stable across key order")
    expect(e1["parent"] == "x" and e1["plan_sha"] == epic_tests.plan_sha(p), "enrich computed keys")
    m1 = epic_tests.entry_meta(e1, 3, "pf", "tf")
    expect(m1["final"] is True and epic_tests.entry_meta(e1, 1, "pf", "tf")["final"] is False, "entry_meta final")
    expect(set(m1) - {"bound"} == {"parent", "plan_sha", "mandatory_sha", "k", "stage", "session", "final", "tiers", "run",
                                   "defer", "plan_file", "tests_file"}, f"entry_meta keys: {sorted(m1)}")
    nsess = len(e1["sessions"])
    none_owner = None
    for k in range(1, nsess + 1):
        lab = f"{e1['sessions'][k - 1]['stage']}/{e1['sessions'][k - 1]['session']}"
        want_b = [m["item"] for m in e1["mandatory"] if m.get("bind") != "deferrable" and m["first"] == lab]
        expect(epic_tests.entry_meta(e1, k, "pf", "tf").get("bound", []) == want_b, f"entry_meta bound k={k}: {want_b}")
        if not want_b:
            none_owner = k
    if none_owner is None:  # RT-34: add an entry that owns no bound item
        p_n = copy.deepcopy(p)
        p_n["sessions"].append(sess(9, "S9", "quality", ["tier0"], []))
        e_n = epic_tests.enrich(p_n, "x", "ME")
        none_owner = len(e_n["sessions"])
        e1 = e_n
        expect(not [m for m in e1["mandatory"] if m.get("bind") != "deferrable" and m["first"] == "S9/quality"],
               "fixture entry S9 owns no bound item")
    expect("bound" not in epic_tests.entry_meta(e1, none_owner, "pf", "tf"), "no bound item -> no bound key")
    print("mandatory OK")


# --------------------------------------------------------------------------- U3 / U4 fixtures

def entry(cid, outcome="PASS", state="fresh", fresh=1, needed=1, cost=None):
    e = {"id": cid, "state": state, "last_outcome": outcome, "fresh_pass_count": fresh, "passes_needed": needed}
    if cost:
        e["cost"] = cost
    return e


def status(entries, head="H"):
    return {"head_commit": head, "taxonomy": {"ci": {"slug": entries}}}


def holder(root: Path, name, epic_items, st=None, cases=None):
    d = root / name
    d.mkdir(parents=True)
    doc = {"epic_items": epic_items}
    if cases is not None:
        doc["cases"] = cases
    (d / "validation-testset.yaml").write_text(json.dumps(doc), encoding="utf-8")
    if st is not None:
        (d / "validation-status.json").write_text(json.dumps(st), encoding="utf-8")
    return d


def _user_plan_raw(ub_bind=True):
    ub = {"id": "u-b", "kind": "quality"}
    if ub_bind:
        ub["bind"] = {"value": "deferrable", "basis": "test"}
    scope = {"user_tests": {"mode": "extend", "entries": [{"id": "u-a", "kind": "quality"}, ub]}}
    p = {"schema": epic_tests.PLAN_SCHEMA, "epic": "e", "title": "E", "task_type": "none-type",
         "items": [{"id": "heavy", "title": "h"}, {"id": "never", "title": "n"}],
         "sessions": [sess(1, "S1", "quality", ["tier0"], ["u-a"], [{"item": "u-b", "to": "S2/quality", "light": "run"}]),
                      sess(2, "S2", "quality", ["tier0", "tier1"], ["u-b", "heavy", "never"])]}
    return p, scope


def user_plan():
    p, scope = _user_plan_raw()
    e = epic_tests.enrich(p, "x", "none-type", scope)
    expect(epic_tests.validate_plan(e, task_type="none-type", scope=scope) == [], "user plan valid")
    p2, scope2 = _user_plan_raw(ub_bind=False)  # RT-7: the same plan with u-b bound is refused
    got = epic_tests.validate_plan(p2, enriched=False, task_type="none-type", scope=scope2)
    expect(any(f.startswith("bound-deferred: `u-b`") for f in got), f"bound u-b deferred: {got}")
    return e


def test_state():
    p = user_plan()
    expect([m["item"] for m in p["mandatory"]] == ["u-a", "u-b"], f"user mandatory: {p['mandatory']}")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        h1 = holder(root, "t1", {"u-a": ["C1"], "u-b": {"deferred_to": "S2/quality", "light": ["C2"]}},
                    status([entry("C1"), entry("C2")]))
        h2 = holder(root, "t2", {"u-b": ["C3"], "heavy": ["C4"], "never": ["C6"], "zz-other": ["C9"]},
                    status([entry("C3", outcome="FAIL"), entry("C4", state="stale")]))
        s = epic_tests.tests_state(p, {1: h1, 2: h2}, "H")
        expect(set(s) == {"schema", "epic", "head", "plan_sha", "mandatory_sha", "stages", "mandatory", "unrun",
                          "accepted"}, f"top keys: {sorted(s)}")
        expect(s["schema"] == "laiath.epic-tests/v1" and s["head"] == "H" and s["epic"] == "e", "header")
        expect(all(set(x) == {"k", "stage", "session", "task", "tiers", "run", "light", "deferred", "status", "bound", "model_limit"}
                   for x in s["stages"]), "stage keys")
        expect(all(set(x) == {"item", "kind", "source", "placed", "light_in", "state", "bound", "owner"}
                   for x in s["mandatory"]), "mandatory keys")
        expect([m["bound"] for m in s["mandatory"]] == [True, False] and [m["owner"] for m in s["mandatory"]] == [1, 1],
               f"mandatory bound/owner: {s['mandatory']}")
        expect([x["bound"] for x in s["stages"]] == [{"u-a": "pass"}, {}], f"stage bound: {[x['bound'] for x in s['stages']]}")
        # RT-42: the json shape external drivers read
        j = json.loads(json.dumps(epic_tests.tests_state(p, {1: h1, 2: h2}, "H")))
        expect(type(j["stages"][0]["k"]) is int and j["stages"][0]["k"] == 1, "stages[0].k is the int 1")
        expect(all(isinstance(x["bound"], dict) and set(x["bound"].values()) <= {"pass", "fail", "unrun", "stale", "light"}
                   for x in j["stages"]), f"stages[].bound dict of states: {[x['bound'] for x in j['stages']]}")
        expect(j["stages"][1]["bound"] == {}, "an entry owning no bound item has bound == {}")
        st = {m["item"]: m["state"] for m in s["mandatory"]}
        expect(st == {"u-a": "pass", "u-b": "fail"}, f"mandatory states: {st}")
        expect(s["mandatory"][1]["placed"] == 2 and s["mandatory"][1]["light_in"] == [1], "placed/light_in")
        expect([x["status"] for x in s["stages"]] == ["pass", "fail"], f"stage status: {s['stages']}")
        expect(s["unrun"] == ["never"], f"unrun: {s['unrun']}")
        expect(s["accepted"] is False, "not accepted with a fail")
        expect(s["stages"][0]["light"] == ["u-b"] and s["stages"][0]["deferred"] == [{"item": "u-b", "to": "S2/quality"}],
               "light/deferred")
        # stale state of a placed plan item
        h2b = holder(root, "t2b", {"u-b": ["C3"], "heavy": ["C4"]}, status([entry("C3"), entry("C4", state="stale")]))
        sb = epic_tests.tests_state(p, {1: h1, 2: h2b}, "H")
        stage2 = sb["stages"][1]
        expect(stage2["status"] == "unrun" or stage2["status"] == "stale", f"stale/unrun stage: {stage2['status']}")
        # all pass -> accepted
        h2c = holder(root, "t2c", {"u-b": ["C3"], "heavy": ["C4"], "never": ["C6"]},
                     status([entry("C3"), entry("C4"), entry("C6")]))
        sc = epic_tests.tests_state(p, {1: h1, 2: h2c}, "H")
        expect(sc["accepted"] is True and sc["unrun"] == [], f"accepted when all pass: {sc}")
        expect(epic_tests.tests_state(p, {1: h1, 2: h2c}, "OLD")["accepted"] is False, "older head not accepted")
        # early stop: holder 2 absent -> its items unrun
        se = epic_tests.tests_state(p, {1: h1}, "H")
        expect(se["unrun"] == ["u-b", "never", "heavy"] or set(se["unrun"]) == {"u-b", "never", "heavy"},
               f"unrun after early stop: {se['unrun']}")
        expect(se["accepted"] is False and se["stages"][1]["task"] is None, "early stop not accepted")
        # holder with no status file at all
        h3 = holder(root, "t3", {"u-b": ["C3"]})
        expect(epic_tests.tests_state(p, {1: h1, 2: h3}, "H")["stages"][1]["status"] == "unrun", "no status file: unrun")
        # RT-2: a light case never satisfies a bound item (state `light`; full PASS + canary -> the full state)
        cs = [{"id": "C1", "rung": "canary"}, {"id": "C7"}, {"id": "C8", "scale_of": "C7"}]
        hl = holder(root, "tl", {"u-a": ["C1"]}, status([entry("C1")]), cases=cs)
        expect(epic_tests.tests_state(p, {1: hl}, "H")["stages"][0]["bound"] == {"u-a": "light"}, "all-light mapping -> light")
        hm = holder(root, "tm", {"u-a": ["C1", "C7"]}, status([entry("C1"), entry("C7")]), cases=cs)
        expect(epic_tests.tests_state(p, {1: hm}, "H")["stages"][0]["bound"] == {"u-a": "pass"}, "full PASS + canary -> pass")
        hf = holder(root, "tf", {"u-a": ["C1", "C7"]}, status([entry("C1"), entry("C7", outcome="FAIL")]), cases=cs)
        expect(epic_tests.tests_state(p, {1: hf}, "H")["stages"][0]["bound"] == {"u-a": "fail"}, "full FAIL + canary PASS -> fail")
        hs_ = holder(root, "ts", {"u-a": ["C8"]}, status([entry("C8")]), cases=cs)
        expect(epic_tests.tests_state(p, {1: hs_}, "H")["stages"][0]["bound"] == {"u-a": "light"}, "scale_of case is light")
        # DA-5: a `deferred_to` light mapping is not a run mapping
        hd = holder(root, "td", {"u-a": {"deferred_to": "S2/quality", "light": ["C1"]}}, status([entry("C1")]), cases=cs)
        expect(epic_tests.tests_state(p, {1: hd}, "H")["stages"][0]["bound"] == {"u-a": "unrun"}, "deferred_to -> unrun")
    print("state OK")


def test_final():
    p = user_plan()
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        ei1 = {"u-a": ["A1", "A2"], "u-b": {"deferred_to": "S2/quality", "light": ["A3"]}, "zz-other": ["A9"]}
        ei2 = {"u-b": ["B1", "B2"], "heavy": ["B3", "B4"], "never": ["B5"], "zz-other": ["B9"]}
        h1 = holder(root, "t1", ei1)
        h2 = holder(root, "t2", ei2)
        hs = {1: h1, 2: h2}
        st1 = status([entry("A1"), entry("A2", state="stale"), entry("A3", outcome="FAIL"), entry("A9", outcome="FAIL")])
        st2 = status([entry("B1"), entry("B2", fresh=1, needed=2), entry("B3", state="stale", cost="heavy"),
                      entry("B4", outcome="FAIL", state="fresh"), entry("B9", outcome="FAIL")])
        sel = epic_tests.final_selection(p, hs, {1: st1, 2: st2})
        expect(sel == {1: ["A2"], 2: ["B2", "B3", "B4", "B5"]}, f"selection: {sel}")
        # fresh PASS -> not selected; unmapped / light / non-plan items ignored; heavy stale selected
        expect("A1" not in sel[1] and "A3" not in sel[1] and "A9" not in sel[1] and "B9" not in sel[2], "ignored cases")
        expect("B3" in sel[2], "heavy stale selected (heavy not excluded)")
        expect("B5" in sel[2], "mapped case missing from status selected")
        # head older -> all mapped cases of that holder
        old = status([entry("A1"), entry("A2")], head="OLD")
        sh = epic_tests.final_selection(p, hs, {1: old, 2: status([entry(c) for c in ("B1", "B2", "B3", "B4", "B5")])}, head="H")
        expect(sh == {1: ["A1", "A2"]}, f"older head selects all mapped cases: {sh}")
        sn = epic_tests.final_selection(p, hs, {1: st1}, head="H")
        expect(sn.get(2) == ["B1", "B2", "B3", "B4", "B5"], f"missing holder status selects all: {sn}")
        allok = epic_tests.final_selection(
            p, hs, {1: status([entry("A1"), entry("A2")]), 2: status([entry(c) for c in ("B1", "B2", "B3", "B4", "B5")])}, head="H")
        expect(allok == {}, f"all fresh PASS at head -> empty: {allok}")
        expect(epic_tests.status_entries(st1)["A2"]["state"] == "stale" and epic_tests.status_entries({}) == {},
               "status_entries flatten")
        # holders_of
        par = root / "tasks" / "parent"
        par.mkdir(parents=True)
        (root / ".laiath" / "tasks").mkdir(parents=True)
        (root / ".laiath" / "tasks" / "c1").mkdir()
        (par / "epic-sessions.json").write_text(json.dumps({"1": ".laiath/tasks/c1", "2": str(h2)}), encoding="utf-8")
        got = epic_tests.holders_of(par)
        expect(got[2] == h2 and got[1].resolve() == (root / ".laiath" / "tasks" / "c1").resolve() and set(got) == {1, 2},
               f"holders_of: {got}")
        got = epic_tests.holders_of(par, self_k=3, self_dir=root / "me")
        expect(set(got) == {1, 2, 3} and got[3] == root / "me", f"holders_of adds self: {got}")
        expect(epic_tests.holders_of(root / "absent", self_k=2, self_dir=root / "me") == {2: root / "me"},
               "missing file -> only self")
        alt = root / "sessions.json"
        alt.write_text(json.dumps({"1": str(h1)}), encoding="utf-8")
        expect(epic_tests.holders_of(None, sessions_file=alt) == {1: h1}, "explicit sessions_file")
    print("final OK")


FROZEN_FIRST = {
    "quality-me-2a": "S1/quality", "quality-me-2b": "S1/quality", "quality-me-2c": "S1/quality",
    "conf-tier-a": "S1/quality", "conf-renderer": "S1/quality", "conf-tier-b": "S1/quality",
    "l1-eos-stop": "S1/quality", "l1-streaming": "S1/quality",
    "g-render": "S1/quality", "g-tokenizer": "S1/quality", "g-special": "S1/quality", "g-stop": "S1/quality",
    "g-arch-row": "S1/quality", "perf-sweep": "S1/perf", "perf-linux": "S1/perf"}


def test_mandatory_frozen_unchanged():
    """R6: the epic cumulative rule leaves the frozen mandatory set (items, first) of an existing plan identical."""
    p = {"schema": epic_tests.PLAN_SCHEMA, "epic": "e", "title": "E", "task_type": "ME", "items": [],
         "sessions": [sess(1, "S1", "quality", ["tier0"], [], caps=["ar_decode"]),
                      sess(2, "S1", "perf", ["tier0", "tier2"], [], caps=["ar_decode"]),
                      sess(3, "S2", "quality", ["tier0"], [], caps=["radix_cache"])]}
    got = {m["item"]: m["first"] for m in epic_tests.mandatory_set(p, "ME", platforms=[{"os": "linux"}], arch="qwen3")}
    expect(got == FROZEN_FIRST, f"frozen mandatory set changed: {sorted(set(got.items()) ^ set(FROZEN_FIRST.items()))}")
    e = epic_tests.enrich(p, "x", "ME")  # plan frozen with today's rule: its stored mandatory_sha still matches
    expect(not any(f.startswith("mandatory-drift") for f in epic_tests.validate_plan(e, task_type="ME")),
           "validate_plan reports mandatory-drift on a frozen plan")
    print("mandatory_frozen_unchanged OK")


def test_mandatory_user_optional():
    bfcl = next((e for e in acceptance_catalog.load_catalog() if e.get("id") == "bfcl"),
                {"id": "bfcl", "applies_to": {"types": ["feature-enable"], "caps": ["tool_calling"]}})
    p = base_plan(("S1", "S2", "S3"), (["tool_calling"], [], []))
    scope = {"user_tests": {"mode": "extend", "entries": [dict(bfcl, optional=True)]}}
    got = {m["item"]: m for m in epic_tests.mandatory_set(p, "FE", scope=scope)}
    expect("bfcl" in got and got["bfcl"]["kind"] == "user", "user copy of optional bfcl kept as kind user")
    expect("bfcl" not in {m["item"] for m in epic_tests.mandatory_set(p, "FE")}, "bfcl absent without user_tests")
    print("mandatory_user_optional OK")


SUITES = {"validate": test_validate, "full_roadmap": test_full_roadmap,"mandatory": test_mandatory,
          "mandatory_frozen_unchanged": test_mandatory_frozen_unchanged,
          "mandatory_user_optional": test_mandatory_user_optional, "state": test_state, "final": test_final}


def main():
    names = sys.argv[1:] or list(SUITES)
    for n in names:
        expect(n in SUITES, f"unknown suite {n}")
        SUITES[n]()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
