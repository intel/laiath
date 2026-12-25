#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for scope_validate.py (laiath.scope/v1). Rows print `scope_validate <row> ok`."""

import copy
import hashlib
import re
import json
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SCRIPTS_DIR = (HERE / "..").resolve()
sys.path.insert(0, str(SCRIPTS_DIR))

import os  # noqa: E402

import scope_validate as sv  # noqa: E402

os.environ.pop("LAIATH_REF_REPOS_DIR", None)
os.environ.pop("LAIATH_REF_REPOS_LOCK", None)  # RT-45: path check off for the committed r17 fixture

R17 = HERE / "fixtures" / "scope" / "r17"
I1490 = HERE / "fixtures" / "scope" / "i1490"
DEFERRED = HERE / "fixtures" / "scope" / "deferred"
CLI = SCRIPTS_DIR / "scope_validate.py"


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def row(name: str) -> None:
    print(f"scope_validate {name} ok")


def make_task(tmp: Path, scope=None, prd: str | None = None) -> Path:
    """Temp task dir from the r17 fixture; `scope`/`prd` override the fixture copies."""
    t = tmp / "task"
    (t / "scope").mkdir(parents=True)
    prd_text = prd if prd is not None else (R17 / "prd.md").read_text(encoding="utf-8")
    (t / "prd.md").write_bytes(prd_text.encode("utf-8"))
    sc = scope if scope is not None else json.loads((R17 / "scope.json").read_text(encoding="utf-8"))
    if scope is None or "prd_sha256" not in scope:
        sc["prd_sha256"] = hashlib.sha256(prd_text.encode("utf-8")).hexdigest()
    (t / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
    return t


def pin(t: Path, ids) -> None:
    """Write the task pin <t>/scope/reference-repos.json (`ids=[]` -> `repos: []`)."""
    (t / "scope" / "reference-repos.json").write_text(
        json.dumps({"schema": "laiath.reference-repos/v1", "repos": [{"id": i} for i in ids]}), encoding="utf-8")


def fixture() -> dict:
    return json.loads((R17 / "scope.json").read_text(encoding="utf-8"))


def rules(t: Path, **kw) -> list[str]:
    return [r for r, _ in sv.validate(t, **kw)]


def cli(t: Path, *args: str) -> int:
    return subprocess.run([sys.executable, str(CLI), str(t), *args], capture_output=True, text=True).returncode


def test_r17_fixture_valid() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        f = sv.validate(t)
        if f:
            fail(f"r17 fixture should validate: {f}")
        if cli(t) != 0:
            fail("CLI exit != 0 on the r17 fixture")
        sc = sv.load_scope(t)
        gdn = [x for x in sv.deliverables(sc) if x["id"] == "D2"]
        if not gdn or gdn[0]["component"] != "C1" or "GDN" not in gdn[0]["what"]                 or sv.component_ids(sc, "include") != ["C1", "C2"]:
            fail(f"deliverables/component_ids helpers: {gdn}")
        if cli(t, "--print-schema") != 0:
            fail("--print-schema exit != 0")
        c1 = sc["components"][0]
        ds = {x["id"]: x for x in c1["deliverables"]}
        if c1["decision"] != "include" or "KV" not in ds["D1"]["what"] or "GDN" not in ds["D2"]["what"]:
            fail(f"C1 must include D1 (KV) and D2 (GDN): {c1['decision']} {sorted(ds)}")
        req = ds["D1"].get("requires") or []
        if not any(r["on"] == "D2" and "prd.md:59-61" in r["evidence"] for r in req):
            fail(f"D1 must require D2 with prd.md:59-61 evidence: {req}")
        nonreq = sv._nonreq_set(sc)
        if nonreq & {1, 59, 60, 61}:
            fail(f"prd lines 1 and 59-61 must not be non_requirement_lines: {sorted(nonreq & {1, 59, 60, 61})}")
        if sc["components"][1]["ref_research"]["status"] not in ("done", "none-found"):
            fail("C2 ref_research status must be done or none-found")
    row("r17-fixture-valid")


def test_line_unaccounted() -> None:
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        # drop the GDN prd lines (96-98) from every component / non_requirement list
        sc["components"][0]["source"][3] = {"lines": "88-95", "quote": "Add Tier::HostResident to the enum above"}
        t = make_task(Path(d), sc)
        got = sv.validate(t)
        if not any(r == "scope-line-unaccounted" and "prd.md:96" in m for r, m in got):
            fail(f"expected scope-line-unaccounted for prd.md:96, got {got}")
        if cli(t) != 1:
            fail("CLI exit should be 1 on findings")
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        # Move C1's second source span onto its deliverable source only -> still accounted for (no scope-line-unaccounted)
        moved = sc["components"][0]["source"].pop(1)
        sc["components"][0]["deliverables"][0]["source"] = moved
        got = rules(make_task(Path(d), sc))
        if "scope-line-unaccounted" in got:
            fail(f"deliverables[].source lines should satisfy line accounting, got {got}")
    row("line-unaccounted")


def test_quote_mismatch() -> None:
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        sc["components"][1]["source"][0]["quote"] = "nothing like this appears in the issue"
        if "scope-quote-mismatch" not in rules(make_task(Path(d), sc)):
            fail("quote not in prd lines must give scope-quote-mismatch")
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        sc["components"][0]["deliverables"][0]["source"]["quote"] = "invented sentence"
        if "scope-quote-mismatch" not in rules(make_task(Path(d), sc)):
            fail("deliverable quote mismatch must be reported")
    with tempfile.TemporaryDirectory() as d:  # whitespace / markdown normalisation is accepted
        sc = fixture()
        sc["components"][0]["source"][1]["quote"] = "ADD  a formal **host-RAM tier**"
        if rules(make_task(Path(d), sc)):
            fail("normalised quote should validate")
    row("quote-mismatch")


def test_stale_prd() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        with open(t / "prd.md", "ab") as fh:
            fh.write(b"\nA late edit.\n")
        got = rules(t)
        if "scope-stale-prd" not in got:
            fail(f"expected scope-stale-prd, got {got}")
    row("stale-prd")


def test_gate() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        if rules(t, gate=True, headless=True) or cli(t, "--gate", "--headless") != 0:
            fail("clean fixture must pass --gate and --headless")
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        sc["components"][1]["decision"] = "needs-user"
        t = make_task(Path(d), sc)
        if rules(t):
            fail("needs-user alone is valid without --gate")
        g = rules(t, gate=True)
        if "scope-gate-needs-user" not in g or "scope-needs-user-headless" in g:
            fail(f"--gate needs-user: {g}")
        h = rules(t, gate=True, headless=True)
        if "scope-needs-user-headless" not in h or cli(t, "--gate", "--headless") != 1:
            fail(f"--headless needs-user: {h}")
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        sc["open_questions"] = [{"id": "Q1", "component": "C2", "question": "extend?", "blocking": True}]
        t = make_task(Path(d), sc)
        if rules(t) or "scope-gate-blocking-question" not in rules(t, gate=True):
            fail("blocking question must fail only under --gate")
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        sc["open_questions"] = [{"id": "Q1", "component": "C2", "question": "assumed extend", "blocking": False,
                                 "assumed": True}]
        if rules(make_task(Path(d), sc), gate=True, headless=True):
            fail("non-blocking assumed question must pass the gate")
    row("gate")


def test_mark_mode() -> None:
    def mark(doc, *args: str) -> int:
        with tempfile.TemporaryDirectory() as d:
            t = make_task(Path(d))
            (t / "scope" / "scope.json").write_text(json.dumps(doc), encoding="utf-8")
            (t / "scope" / "gguf-input.md").write_text(
                "- candidate: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n"
                "- proposed: acme/Model-7B-GGUF file Model-7B-Q8_0.gguf\n", encoding="utf-8")
            return cli(t, *args)

    if mark({"gguf_analysis": "gguf-analysis.md"}, "--mark") != 0:
        fail("--mark must accept a file whose only key is gguf_analysis with an enum value")
    if mark({"gguf_analysis": "gguf-analysis.md", "conclusions": {}}, "--mark") != 1:
        fail("--mark must reject a file with a key besides gguf_analysis")
    if mark({"gguf_analysis": "x.md"}, "--mark") != 1:
        fail("--mark must reject a gguf_analysis value outside the enum")
    if mark({"gguf_analysis": "gguf-analysis.md"}) != 1:
        fail("plain mode must still reject the mark-pass file")
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "task"
        t.mkdir()
        if cli(t, "--mark") != 1:
            fail("--mark on a missing scope.json must return 1")
        if cli(t, "--mark", "--gate") != 2:
            fail("--mark with --gate is a usage error (2)")
    row("mark_mode")


def test_schema_reject() -> None:
    def mutated(fn) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            sc = fixture()
            fn(sc)
            return rules(make_task(Path(d), sc))

    cases = {
        "acceptance key": (lambda s: s.update({"acceptance_criteria": ["x"]}), "scope-schema"),
        "pass key": (lambda s: s["components"][0].update({"pass": "exit 0"}), "scope-schema"),
        "no deliverables": (lambda s: s["components"][1].update({"deliverables": []}), "scope-deliverable-missing"),
        "dup D": (lambda s: s["components"][1]["deliverables"][0].update({"id": "D1"}), "scope-duplicate-id"),
        "dup C": (lambda s: s["components"][1].update({"id": "C1"}), "scope-duplicate-id"),
        "dup F": (lambda s: s.update({"reference_findings": [
            {"id": "F1", "component": "C1", "repo": "r", "path_line": "a:1", "what": "w", "borrowable": "yes"},
            {"id": "F1", "component": "C2", "repo": "r", "path_line": "a:2", "what": "w", "borrowable": "no"}]}),
                  "scope-duplicate-id"),
        "dup P": (lambda s: s.update({"registry_proposals": [
            {"id": "P1", "kind": "feature", "label": "l", "why": "w"},
            {"id": "P1", "kind": "property", "label": "l2", "why": "w"}]}), "scope-duplicate-id"),
        "dup Q": (lambda s: s.update({"open_questions": [
            {"id": "Q1", "component": "C1", "question": "q", "blocking": False},
            {"id": "Q1", "component": "C2", "question": "q", "blocking": False}]}), "scope-duplicate-id"),
        "no ref_research": (lambda s: s["components"][0].pop("ref_research"), "scope-schema"),
        "bad ref status": (lambda s: s["components"][0]["ref_research"].update({"status": "maybe"}), "scope-schema"),
        "bad decision": (lambda s: s["components"][0].update({"decision": "defer"}), "scope-schema"),
        "bad schema id": (lambda s: s.update({"schema": "laiath.scope/v0"}), "scope-schema"),
        "revision 0": (lambda s: s.update({"revision": 0}), "scope-schema"),
        "long what": (lambda s: s["components"][0]["deliverables"][0].update({"what": "x" * 161}), "scope-schema"),
        "bad id": (lambda s: s["components"][0].update({"id": "X1"}), "scope-schema"),
    }
    for name, (fn, want) in cases.items():
        got = mutated(fn)
        if want not in got:
            fail(f"schema-reject `{name}`: expected {want}, got {got}")
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "task"
        (t / "scope").mkdir(parents=True)
        (t / "prd.md").write_text("x\n")
        if [r for r, _ in sv.validate(t)] != ["scope-json-invalid"]:
            fail("missing scope.json must give scope-json-invalid")
        (t / "scope" / "scope.json").write_text("{not json")
        if [r for r, _ in sv.validate(t)] != ["scope-json-invalid"] or cli(t) != 1:
            fail("unparseable scope.json must give scope-json-invalid")
    if cli(Path("."), "--bogus-flag") != 2:
        fail("usage error must exit 2")
    row("schema-reject")


def test_ref_research_unsupported() -> None:
    def done_no_finding(s):
        s["components"][1]["ref_research"] = {"status": "done", "reason": "searched"}

    def empty_reason(s):
        s["components"][1]["ref_research"]["reason"] = "  "

    def not_needed_ok(s):
        s["components"][1]["kind"] = "harness"
        s["components"][1].pop("laiath_refs", None)
        s["components"][1].pop("engine_refs", None)
        s["components"][1]["ref_research"] = {"status": "not-needed", "reason": "docs-only component"}

    def nf_empty(s):
        s["components"][1]["ref_research"] = {"status": "none-found", "reason": ""}

    def nn_empty(s):
        s["components"][1]["ref_research"] = {"status": "not-needed", "reason": " "}

    if "scope-ref-research-unsupported" not in _mut(done_no_finding):
        fail("done without a finding for the component must be flagged")
    if any("scope-ref-research-unsupported" not in _mut(f) for f in (nf_empty, nn_empty)):
        fail("none-found/not-needed with an empty reason must be flagged")
    if "scope-ref-research-unsupported" not in _mut(empty_reason):
        fail("empty ref_research reason must be flagged")
    got = _mut(not_needed_ok)
    if got:
        fail(f"not-needed with a reason must validate, got {got}")
    row("ref-research-unsupported")


def test_ref_searched() -> None:
    def rr(fn):
        def f(s):
            fn(s["components"][1]["ref_research"], s["components"][1])
        return f

    def drop(r, c): r.pop("searched")
    def bad_repo(r, c): r["searched"] = ["nope:python/"]
    def eng_nn(r, c): r.update(status="not-needed", reason="no analogue"); r.pop("searched")
    def eng_nn_ok(r, c): r.update(status="not-needed", reason="no analogue", searched=["sglang:python/"])
    for fn, msg in ((drop, "none-found without searched"), (bad_repo, "repo id not in the task pin"),
                    (eng_nn, "engine not-needed without searched")):
        if "scope-ref-research-unsupported" not in _mut(rr(fn), pin_ids=["sglang"]):
            fail(f"{msg} must be flagged")
    if _mut(rr(eng_nn_ok), pin_ids=["sglang"]):
        fail("engine not-needed with a pinned searched id must validate")
    if "scope-ref-research-unsupported" in _mut(rr(bad_repo)):
        fail("no pin: searched ids must not be checked")
    # snapshot twin arms (RT-45): temp lock + snapshot
    with tempfile.TemporaryDirectory() as d:
        sha = "c" * 40
        snap = Path(d) / "sglang" / sha
        (snap / "python").mkdir(parents=True)
        (snap / "python" / "a.py").write_text("x")
        lock = Path(d) / "lock.json"
        lock.write_text(json.dumps({"repos": [{"id": "sglang", "sha": sha, "path": f"sglang/{sha}"}]}))

        def with_s(*entries):
            return lambda s: s["components"][1]["ref_research"].update(searched=list(entries))
        if _mut(with_s("sglang:python/", "sglang:python/a.py"), lock=lock):
            fail("existing snapshot paths must validate")
        os.environ["LAIATH_REF_REPOS_LOCK"] = str(lock)
        try:
            if "scope-ref-research-unsupported" not in _mut(with_s("sglang:python/missing.py")):
                fail("path missing from the snapshot (env lock) must be flagged")
            if "scope-ref-research-unsupported" not in _mut(with_s("sglang:python/a.py/")):
                fail("trailing-slash entry that is a file must be flagged")
        finally:
            os.environ.pop("LAIATH_REF_REPOS_LOCK", None)
    # twin arm: lock outside the cache, snapshot in LAIATH_REF_REPOS_DIR
    with tempfile.TemporaryDirectory() as d:
        sha = "d" * 40
        cache = Path(d) / "cache"
        (cache / "sglang" / sha / "python").mkdir(parents=True)
        (cache / "sglang" / sha / "python" / "a.py").write_text("x")
        (Path(d) / "task").mkdir()
        lock = Path(d) / "task" / "lock.json"
        lock.write_text(json.dumps({"repos": [{"id": "sglang", "sha": sha, "path": f"sglang/{sha}"}]}))
        os.environ["LAIATH_REF_REPOS_DIR"] = str(cache)
        try:
            if "scope-ref-research-unsupported" not in _mut(with_s("sglang:no/such/path.py"), lock=lock):
                fail("missing path with the lock outside the cache must be flagged")
            if _mut(with_s("sglang:python/a.py"), lock=lock):
                fail("existing cache snapshot path must validate with the lock outside the cache")
        finally:
            os.environ.pop("LAIATH_REF_REPOS_DIR", None)
    row("ref-searched")


def test_registry_empty() -> None:
    def srch(s): s["components"][1]["ref_research"]["searched"] = ["sglang:python/"]
    if "scope-ref-research-unsupported" not in _mut(srch, pin_ids=[]):
        fail("pin repos [] must flag a searched entry")
    if "scope-ref-research-unsupported" in _mut(srch):
        fail("no pin must not flag a searched entry")

    def skipped(s):
        s["components"][1]["ref_research"] = {"status": "skipped", "reason": "no reference repos configured"}
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        skipped(sc)
        t = make_task(Path(d), sc)
        pin(t, [])
        got = [m for r, m in sv.validate(t, gate=True) if "ref" in r]
        if got:
            fail(f"skipped with a reason and an empty pin must give no ref finding, got {got}")
    row("registry-empty")


def test_pin_isolated() -> None:
    def srch(s): s["components"][1]["ref_research"]["searched"] = ["x:src/"]
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d))
        (root / ".laiath").mkdir(exist_ok=True)
        (root / ".laiath" / "reference-repos.json").write_text(
            json.dumps({"schema": "laiath.reference-repos/v1", "repos": []}), encoding="utf-8")
        sc = fixture()
        srch(sc)
        t = make_task(Path(d), sc)
        pin(t, ["x"])
        got = [r for r, _ in sv.validate(t, gate=True, registry_root=root) if r == "scope-ref-research-unsupported"]
        if got:
            fail("a pinned id must not be checked against the root or registry_root registry")
        pin(t, ["y"])
        if "scope-ref-research-unsupported" not in rules(t, gate=True, registry_root=root):
            fail("an id missing from the pin must be flagged")
    row("pin-isolated")


def test_dependency_self() -> None:
    def own_d(s): s["components"][0]["deliverables"][0]["requires"] = [{"on": "D1", "why": "w", "evidence": ["prd.md:30-31"]}]
    def own_c(s): s["components"][0]["deliverables"][0]["requires"] = [{"on": "C1", "why": "w", "evidence": ["prd.md:30-31"]}]
    for fn in (own_d, own_c):
        if "scope-dependency-self" not in _mut(fn):
            fail("requires on own deliverable/component must give scope-dependency-self")
    if "scope-dependency-self" in rules_of_fixture():
        fail("fixture must not trip scope-dependency-self")
    row("dependency-self")


def rules_of_fixture() -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        return rules(make_task(Path(d)))


def test_malformed_no_crash() -> None:
    muts = [lambda s: s["components"][0].__setitem__("deliverables", "x"),
            lambda s: s["components"][0].__setitem__("deliverables", [1]),
            lambda s: s["components"][0]["deliverables"][0].__setitem__("requires", "x"),
            lambda s: s["components"][0]["deliverables"][0].__setitem__("requires", [3]),
            lambda s: s["components"][0]["deliverables"][0].__setitem__("requires", [{"on": "D2", "why": "w", "evidence": "x"}]),
            lambda s: s["components"][0].__setitem__("evidence", "x"),
            lambda s: s.__setitem__("decision_log", "x"),
            lambda s: s.__setitem__("decision_log", [7])]
    for i, m in enumerate(muts):
        with tempfile.TemporaryDirectory() as d:
            sc = fixture()
            m(sc)
            t = make_task(Path(d), sc)
            try:
                got = rules(t)
            except Exception as e:  # noqa: BLE001
                fail(f"malformed mutation {i} raised {e!r}")
            if "scope-schema" not in got:
                fail(f"malformed mutation {i} must give a schema finding, got {got}")
            r = subprocess.run([sys.executable, str(CLI), str(t)], capture_output=True, text=True)
            if r.returncode != 1 or "Traceback" in r.stderr:
                fail(f"malformed mutation {i}: CLI exit {r.returncode} stderr {r.stderr[-200:]}")
    row("malformed-no-crash")


def test_request_source_title() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        prd = (t / "prd.md").read_bytes()
        (t / "scope" / "request.md").write_bytes(prd)
        (t / "prd.md").unlink()
        first = prd.decode("utf-8").splitlines()[0]
        (t / "task.json").write_text(json.dumps({"title": first.lstrip("# ").strip()}), encoding="utf-8")
        if "scope-request-title" in rules(t):
            fail("request.md line 1 == '# <title>' must pass")
        (t / "task.json").write_text(json.dumps({"title": "a different title"}), encoding="utf-8")
        if "scope-request-title" not in rules(t):
            fail("request.md line 1 != '# <title>' must give scope-request-title")
        (t / "prd.md").write_bytes(prd)
        if "scope-request-title" in rules(t):
            fail("rule applies only when request.md is the source (no prd.md)")
    row("request-source-title")



def test_request_source() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        (t / "scope" / "request.md").write_bytes((t / "prd.md").read_bytes())
        (t / "prd.md").unlink()
        got = rules(t)
        if got:
            fail(f"scope/request.md should stand in for a missing prd.md, got {got}")
        (t / "scope" / "request.md").write_bytes(b"# other\n")
        if "scope-stale-prd" not in rules(t):
            fail("request.md edit must stale the scope")
        (t / "scope" / "request.md").unlink()
        if "scope-stale-prd" not in rules(t):
            fail("neither prd.md nor request.md must be a finding")
    row("request-source")


def _mut(fn, pin_ids=None, **kw) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        fn(sc)
        t = make_task(Path(d), sc)
        if pin_ids is not None:
            pin(t, pin_ids)
        return rules(t, **kw)


def test_title_rules() -> None:
    got = _mut(lambda s: s["non_requirement_lines"].append({"lines": "1", "class": "context"}))
    if "scope-title-nonrequirement" not in got:
        fail(f"title in non_requirement_lines: {got}")
    row("title-nonrequirement")

    def excl(s):
        s["components"][1]["decision"] = "exclude"
    if "scope-title-excluded" not in _mut(excl):
        fail("excluding a title-citing component without a user entry")

    def excl_user(s):
        excl(s)
        s["decision_log"] = [{"rev": 1, "component": "C2", "from": "include", "to": "exclude", "by": "user", "reason": "r"}]
    got = _mut(excl_user)
    if "scope-title-excluded" in got or "scope-title-uncovered" in got:
        fail(f"a user-excluded title part keeps its fragment covered by its source quote: {got}")

    def excl_auto(s):
        excl(s)
        s["decision_log"] = [{"rev": 1, "component": "C2", "from": "include", "to": "exclude", "by": "auto-decide", "reason": "r"}]
    if "scope-title-excluded" not in _mut(excl_auto):
        fail("by auto-decide never counts")
    row("title-excluded")

    def drop_d3(s):
        s["components"][1]["deliverables"][0]["source"] = {"lines": "30-31", "quote": "Then add a pin-mode selector"}
    got = [(r, m) for r, m in _mut_full(drop_d3)]
    if not any(r == "scope-title-uncovered" and "per-pin memory-tier control" in m for r, m in got):
        fail(f"a title fragment no title-sourced deliverable covers: {got}")
    row("title-uncovered")

    def bad_what(s):
        s["components"][1]["deliverables"][0]["what"] = "pin-mode selector for callers"
    if "scope-title-what-mismatch" not in _mut(bad_what):
        fail("what lacking its own title quote")
    row("title-what-mismatch")


def _mut_full(fn) -> list[tuple[str, str]]:
    with tempfile.TemporaryDirectory() as d:
        sc = fixture()
        fn(sc)
        return sv.validate(make_task(Path(d), sc))


def test_dependency_rules() -> None:
    def unanswered(s):
        s["components"][0]["deliverables"][0].pop("requires")
    if "scope-dependency-unanswered" not in _mut(unanswered):
        fail("missing requires")

    def empty_no_reason(s):
        s["components"][0]["deliverables"][1].pop("requires_reason")
    if "scope-dependency-unanswered" not in _mut(empty_no_reason):
        fail("empty requires without a reason")

    def no_evidence(s):
        s["components"][0]["deliverables"][0]["requires"][0]["evidence"] = []
    if "scope-dependency-unanswered" not in _mut(no_evidence):
        fail("requires entry without evidence")

    def out_of_prd(s):
        s["components"][0]["deliverables"][0]["requires"][0]["evidence"] = ["prd.md:900"]
    if "scope-dependency-unanswered" not in _mut(out_of_prd):
        fail("evidence outside prd.md")
    row("dependency-unanswered")

    def req_excluded(s):
        s["components"][1]["decision"] = "exclude"
        s["components"][0]["deliverables"][0]["requires"][0]["on"] = "D3"
    if "scope-dependency-excluded" not in _mut(req_excluded):
        fail("requires on a deliverable of an excluded component")

    def req_missing(s):
        s["components"][0]["deliverables"][0]["requires"][0]["on"] = "D9"
    if "scope-dependency-excluded" not in _mut(req_missing):
        fail("requires on a missing id")

    def req_anchor(s):
        s["components"][0]["deliverables"][0]["requires"][0]["on"] = "laiath/crates/laiath-cache/src/radix.rs:345"
    if "scope-dependency-excluded" in _mut(req_anchor):
        fail("code anchors are not resolved")
    row("dependency-excluded")

    def conflict(s):
        s["non_requirement_lines"].append({"lines": "60", "class": "context"})
    got = _mut_full(conflict)
    if not any(r == "scope-line-class-conflict" and "60" in m for r, m in got):
        fail(f"cited line also non-requirement: {got}")

    def ev_conflict(s):
        s["components"][1]["evidence"] = ["prd.md:101"]
        s["non_requirement_lines"].append({"lines": "101", "class": "context"})
    if "scope-line-class-conflict" not in _mut(ev_conflict):
        fail("evidence line also non-requirement (line 101 is blank: still a class conflict)")
    row("line-class-conflict")


PROPS = {"schema": "laiath.platform-properties/v1", "engine_roots": ["laiath/"],
         "properties": [{"id": "fakeprop", "label": "Fake property", "kind": "platform", "code_refs": ["laiath/x.rs"],
                         "applies_if": "x", "added_by": "t"}]}


def make_root(tmp: Path, props=None, features=("hierarchical-kv", "gdn-hybrid")) -> Path:
    root = tmp / "root"
    (root / "docs" / "features").mkdir(parents=True)
    (root / "docs/features/platform-properties.json").write_text(json.dumps(props if props is not None else PROPS),
                                                                 encoding="utf-8")
    (root / "docs/features/feature-registry.yaml").write_text(
        "features:\n" + "".join(f"  - feature_id: {f}\n    x: 1\n" for f in features), encoding="utf-8")
    return root


def vrules(sc: dict, root_kw=None, **kw) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d), **(root_kw or {}))
        return rules(make_task(Path(d), sc), registry_root=root, **kw)


def test_dims_retired() -> None:
    sc = fixture()
    sc["config_dimensions"] = [{"id": "ghost-dim", "applies": False, "reason": "r"}]
    got = vrules(sc)
    if any(r.startswith("scope-dimension") for r in got) or got:
        fail(f"v1 file with config_dimensions rows must validate without dimension rules: {got}")
    sc = fixture()
    sc["components"][0]["kind"] = "harness"
    if "scope-kind-mismatch" not in vrules(sc):
        fail("harness component with a laiath/ ref must give scope-kind-mismatch (engine_roots from platform-properties)")
    sc["components"][0]["kind"] = "engine"
    if "scope-kind-mismatch" in vrules(sc):
        fail("engine component with a laiath/ ref must pass")
    if cli(Path("."), "--registry") != 2:
        fail("--registry must exit 2 (retired)")
    row("dims-retired")


def test_engine_refs_v2() -> None:
    def v2c(refs, proposals=None):
        sc = v2_fixture()
        sc["components"][0]["kind"] = "engine"
        sc["components"][0]["engine_refs"] = refs
        if proposals:
            sc["registry_proposals"] = proposals
        return vrules(sc)

    got = v2c({"feature_ids": [], "property_ids": ["fakeprop"]})
    if got:
        fail(f"known property id only must give no finding: {got}")
    got = v2c({"feature_ids": [], "property_ids": ["ghostprop"]})
    if got != ["scope-ref-unknown"]:
        fail(f"unknown property id must give scope-ref-unknown: {got}")
    got = v2c({"feature_ids": [], "property_ids": []})
    if got != ["scope-engine-unregistered"]:
        fail(f"no refs and no proposal must give scope-engine-unregistered: {got}")
    got = v2c({"feature_ids": [], "property_ids": []},
              [{"id": "P1", "kind": "property", "label": "newprop", "why": "w", "components": ["C1"]}])
    if got:
        fail(f"a proposal naming the component clears scope-engine-unregistered: {got}")
    sc = fixture()
    sc["components"][0]["engine_refs"] = {"feature_ids": [], "config_dimensions": ["gdn"]}
    if vrules(sc):
        fail("v1 component with only engine_refs.config_dimensions must give no finding")
    row("engine-refs-v2")


def test_engine_unregistered() -> None:
    sc = fixture()
    sc["components"][0]["engine_refs"] = {"feature_ids": [], "config_dimensions": []}
    if "scope-engine-unregistered" not in vrules(sc):
        fail("engine component with empty engine_refs must be flagged")
    sc["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "new-tier", "why": "w", "components": ["C1"]}]
    if vrules(sc):
        fail("a proposal naming the component clears scope-engine-unregistered")
    row("engine-unregistered")


def test_ref_unknown() -> None:
    sc = fixture()
    sc["components"][0]["engine_refs"]["feature_ids"] = ["no-such-feature"]
    sc["components"][1]["engine_refs"]["property_ids"] = ["no-such-prop"]
    got = vrules(sc)
    if got.count("scope-ref-unknown") != 2:
        fail(f"unknown feature and property ids must each give scope-ref-unknown: {got}")
    row("ref-unknown")


def test_kind_mismatch() -> None:
    sc = fixture()
    sc["components"][0]["kind"] = "docs"
    if "scope-kind-mismatch" not in vrules(sc):
        fail("laiath/ path with non-engine kind must give scope-kind-mismatch")
    sc["components"][0]["laiath_refs"] = [".laiath/scripts/x.py"]
    if "scope-kind-mismatch" in vrules(sc):
        fail("non-engine path must not be flagged")
    row("kind-mismatch")


def test_landed() -> None:
    sc = fixture()
    sc["registry_proposals"] = [{"id": "P1", "kind": "config_dimension", "label": "newdim", "why": "w"},
                                {"id": "P2", "kind": "feature", "label": "gdn-hybrid", "why": "w"}]
    if "registry-proposal-unlanded" in vrules(sc):
        fail("unlanded proposals are only checked with landed=True")
    got = vrules(sc, landed=True)
    if got.count("registry-proposal-unlanded") != 1:
        fail(f"exactly the absent proposal must be unlanded: {got}")
    row("landed")
    # id-match: descriptive label with trailing text; its leading token is the registry id
    sc["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "gdn-hybrid (conformance for the new model)", "why": "w"}]
    if vrules(sc, landed=True):
        fail(f"label with a landed leading token must pass --landed: {vrules(sc, landed=True)}")
    sc["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "new-model-enable-conformance (gdn-hybrid)", "why": "w"}]
    if vrules(sc, landed=True) != ["registry-proposal-unlanded"]:
        fail("only the leading token is the id; a landed id inside the label text must not count")
    row("landed:id-match")
    print("ROW landed:id-match OK")  # plan K4 evidence line
    sc["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "absent-id (x)", "why": "w"}]
    if vrules(sc, landed=True) != ["registry-proposal-unlanded"]:
        fail(f"an absent registry id must be reported: {vrules(sc, landed=True)}")
    row("landed:absent-reported")
    print("ROW landed:absent-reported OK")  # plan K4 evidence line
    sc["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "gdn-hybrid Totally different (absentthing) descriptive text", "why": "w"}]
    if vrules(sc, landed=True):
        fail(f"label text must be ignored when the id is registry-shaped: {vrules(sc, landed=True)}")
    row("landed:label-text-ignored")
    print("ROW landed:label-text-ignored OK")  # plan K4 evidence line


def test_landed_property() -> None:
    sc = v2_fixture()
    sc["registry_proposals"] = [{"id": "P1", "kind": "property", "label": "fakeprop", "why": "w"}]
    got = vrules(sc, landed=True)
    if got:
        fail(f"a landed property proposal must pass --landed: {got}")
    sc["registry_proposals"][0]["label"] = "absentprop"
    got = vrules(sc, landed=True)
    if got != ["registry-proposal-unlanded"]:
        fail(f"an absent property proposal must be unlanded: {got}")
    sc["registry_proposals"][0]["kind"] = "config_dimension"
    got = vrules(sc)
    if "scope-schema" not in got:
        fail(f"kind config_dimension in a v2 file must be a schema finding: {got}")
    row("landed-property")


def test_landed_legacy() -> None:
    import contextlib
    import io

    def run(t: Path, *args: str):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sv.main([str(t), *args])
        return rc, buf.getvalue()

    def mk(d, task_json, scope_text=None):
        t = Path(d)
        if task_json is not None:
            (t / "task.json").write_text(json.dumps(task_json), encoding="utf-8")
        if scope_text is not None:
            (t / "scope").mkdir()
            (t / "scope" / "scope.json").write_text(scope_text, encoding="utf-8")
        return t

    cut = sv.SCOPE_STAGE_SINCE
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, {"createdTs": cut}), "--landed")
        if rc != 0 or "scope-legacy:" not in out:
            fail(f"(a) legacy at cutoff: rc={rc} out={out!r}")
        rc, out = run(Path(d), "--landed", "--json")
        if rc != 0 or out.strip() != "[]":
            fail(f"(a) --json: rc={rc} out={out!r}")
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, {"createdAt": "2026-10-16"}), "--landed")
        if rc != 0:
            fail(f"(b) createdAt only: rc={rc} out={out!r}")
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, {"createdTs": "2026-10-17T08:06:13Z"}), "--landed")
        if rc != 1 or "scope-json-invalid" not in out:
            fail(f"(c) after cutoff: rc={rc} out={out!r}")
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, None), "--landed")
        if rc != 1 or "scope-json-invalid" not in out:
            fail(f"(d) no task.json: rc={rc} out={out!r}")
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, {"createdTs": cut}), "--landed", "--gate")
        if rc != 1 or "scope-json-invalid" not in out:
            fail(f"(e) --gate: rc={rc} out={out!r}")
    with tempfile.TemporaryDirectory() as d:
        rc, out = run(mk(d, {"createdTs": cut}, scope_text="{not json"), "--landed")
        if rc != 1 or "scope-json-invalid" not in out:
            fail(f"(f) unparseable scope.json: rc={rc} out={out!r}")
    row("landed-legacy")


def test_ref_sha() -> None:
    sc = fixture()
    sc["reference_engines"] = [{"repo": "llama.cpp", "sha": "a" * 40, "status": "fresh"}]
    with tempfile.TemporaryDirectory() as d:
        lock = Path(d) / "lock.json"
        lock.write_text(json.dumps({"repos": [{"id": "llama.cpp", "sha": "a" * 40, "path": "llama.cpp/" + "a" * 40}]}))
        if "scope-ref-sha" in vrules(sc, lock=lock):
            fail("matching sha must pass")
        sc["reference_engines"][0]["sha"] = "b" * 40
        if "scope-ref-sha" not in vrules(sc, lock=lock):
            fail("sha differing from the lock must give scope-ref-sha")
    row("ref-sha")


def v2_fixture(exclude=()) -> dict:
    """Synthetic v2 scope (fake names) derived from the r17 fixture; `exclude` = component ids turned into not-done."""
    sc = fixture()
    for k in ("config_dimensions", "open_questions"):
        sc.pop(k, None)
    for c in sc["components"]:
        c["engine_refs"].pop("config_dimensions", None)
        if c["id"] in exclude:
            c["decision"] = "exclude"
    inc = [c for c in sc["components"] if c["decision"] == "include"]
    nd = [c for c in sc["components"] if c["decision"] == "exclude"]
    sc["reference_findings"] = [dict(sc["reference_findings"][0], component=inc[0]["id"])]
    ch = {
        "must_do": [{"component": c["id"], "name": c["name"],
                     "deliverables": [{"id": d["id"], "what": d["what"]} for d in c["deliverables"]]} for c in inc],
        "not_done": [{"component": c["id"], "name": c["name"], "reason": "fake reason",
                      "prd": {"lines": [1], "quote": "Add a 3rd (host-RAM) tier"},
                      "no_dependency": {"checked": [m["id"] for m in inc], "how": "function, build, acceptance: none needs it"}}
                     for c in nd],
        "reference": {"used": [{"finding": "F1", "must_do": inc[0]["id"], "how": "fake how"}], "not_used": [],
                      "conclusion": "uses F1"},
        "assumptions": [], "user_questions": [],
    }
    if not nd:
        ch["not_done_note"] = "nothing excluded"
    out = {"conclusions": ch}
    out.update(sc)
    out["schema"] = "laiath.scope/v2"
    return out


def cmatrix(mut, **kw) -> list[str]:
    sc = v2_fixture()
    mut(sc)
    with tempfile.TemporaryDirectory() as d:
        return rules(make_task(Path(d), sc), **kw)


def test_conclusions_matrix() -> None:
    with tempfile.TemporaryDirectory() as d:
        got = rules(make_task(Path(d), v2_fixture()))
        if got:
            fail(f"synthetic v2 fixture must validate: {got}")

    def case(rule, mut, **kw):
        got = cmatrix(mut, **kw)
        if rule not in got:
            fail(f"{rule} not raised: {got}")
        return got

    def drop(s):
        del s["conclusions"]
    case("scope-conclusions-missing", drop)
    case("scope-conclusions-missing", lambda s: s.update({"conclusions": s.pop("conclusions")}))  # moved to the end
    case("scope-v1-key-retired", lambda s: s.update({"config_dimensions": []}))
    case("scope-v1-key-retired", lambda s: s["components"][0]["engine_refs"].update({"config_dimensions": []}))
    case("scope-conclusions-mismatch", lambda s: s["conclusions"]["must_do"].pop())
    case("scope-conclusions-mismatch", lambda s: s["conclusions"]["must_do"][0]["deliverables"][0].update({"what": "changed"}))
    case("scope-conclusions-mismatch", lambda s: s["conclusions"].pop("not_done_note"))
    case("scope-conclusions-mismatch", lambda s: s["components"][1].update({"decision": "exclude"}))
    case("scope-schema", lambda s: s["conclusions"].pop("assumptions"))

    with tempfile.TemporaryDirectory() as d:
        got = rules(make_task(Path(d), v2_fixture(exclude=("C2",))))
        if any(r.startswith(("scope-conclusions", "scope-not-done", "scope-reference")) for r in got):
            fail(f"a well-formed not-done chapter must not raise conclusion rules: {got}")
    for mut in (lambda n: n["no_dependency"].update({"checked": []}),
                lambda n: n["no_dependency"].update({"checked": ["C1", "C1"]}),
                lambda n: n["no_dependency"].update({"how": " "})):
        sc = v2_fixture(exclude=("C2",))
        mut(sc["conclusions"]["not_done"][0])
        with tempfile.TemporaryDirectory() as d:
            if "scope-not-done-unchecked" not in rules(make_task(Path(d), sc)):
                fail("scope-not-done-unchecked not raised")
    case("scope-reference-inconsistent", lambda s: s["conclusions"]["reference"]["used"][0].update({"finding": "F9"}))
    case("scope-reference-inconsistent", lambda s: s["conclusions"]["reference"]["used"][0].update({"must_do": "C9"}))
    case("scope-reference-inconsistent", lambda s: s["reference_findings"][0].update({"borrowable": "no"}))
    case("scope-reference-inconsistent", lambda s: s["conclusions"]["reference"].update({"used": []}))  # unlisted finding + no prefix
    case("scope-reference-inconsistent", lambda s: s["conclusions"]["reference"].update(
        {"used": [], "not_used": [{"finding": "F1", "why": "w"}], "conclusion": "Nothing referenced - short"}))

    def nothing(s):
        s["conclusions"]["reference"].update({"used": [], "not_used": [{"finding": "F1", "why": "w"}],
                                              "conclusion": "Nothing referenced - the finding does not apply here"})
    if any(r.startswith("scope-reference") for r in cmatrix(nothing)):
        fail("Nothing referenced - <reason> with the finding in not_used must pass")

    def auto(s):
        s["decision_log"] = [{"rev": 1, "component": "C2", "from": "needs-user", "to": "include", "by": "auto-decide", "reason": "r"}]
    case("scope-assumption-unrecorded", auto)

    def auto_ok(s):
        auto(s)
        s["conclusions"]["assumptions"] = [{"id": "A1", "component": "C2", "assumption": "a", "by": "auto-decide",
                                            "correct_if_wrong": True}]
    if "scope-assumption-unrecorded" in cmatrix(auto_ok):
        fail("recorded assumption must clear scope-assumption-unrecorded")

    def need(s):
        s["components"][1]["decision"] = "needs-user"
        s["conclusions"]["must_do"].pop()
    case("scope-deferred-form", need)  # a needs-user component is retired in a chapter file
    if "scope-deferred-form" in cmatrix(lambda s: deferred_v2(s)):
        fail("well-formed deferred fixture must pass the form rule")
    case("scope-duplicate-id", lambda s: s["conclusions"]["assumptions"].extend(
        [{"id": "A1", "component": "C1", "assumption": "a", "by": "scope", "correct_if_wrong": True}] * 2))
    row("conclusions-matrix")


_REASON = "the design stage will have the touched file list scope lacks"


def deferred_v2(sc: dict, route_c2="design", route_c3="user", c3=True, **over) -> dict:
    """v2 fixture with C2 (and a cloned C3) deferred; one item each (`over` updates every item)."""
    sc["components"][1]["decision"] = "deferred"
    sc["conclusions"]["must_do"].pop()
    comps = ["C2"]
    if c3:
        c = json.loads(json.dumps(sc["components"][1]))
        c.update({"id": "C3", "name": "fake third", "deliverables": []})
        sc["components"].append(c)
        comps.append("C3")
    items = []
    for i, cid in enumerate(comps, 1):
        route = route_c2 if cid == "C2" else route_c3
        q = {"id": f"Q{i}", "component": cid, "question": "which pin mode applies?", "route": route,
             "missing": "the exact set of pin modes the callers need",
             "why_scope_cannot": "the callers are not named in the prd or the code scope can read",
             "options": ["a", "b"], "default": "a"}
        if route == "design":
            q["design_will_have"] = _REASON
        else:
            q["why_user_only"] = "it is a product intent the prd does not settle either way"
        q.update(over)
        items.append(q)
    sc["conclusions"]["deferred"] = items
    return sc


def drules(mut=None, **kw) -> set[str]:
    sc = deferred_v2(v2_fixture())
    if mut:
        mut(sc)
    with tempfile.TemporaryDirectory() as d:
        return set(rules(make_task(Path(d), sc), **kw)) - {"scope-seal-missing"}  # seal rules: row `seal`


def test_deferred_form() -> None:
    def del_item(s):
        s["conclusions"]["deferred"].pop()

    def noreq(f):
        def m(s):
            for q in s["conclusions"]["deferred"]:
                q.pop(f, None)
        return m

    def only(f, v):
        def m(s):
            s["conclusions"]["deferred"][0][f] = v
        return m

    def dep(s):
        s["components"][0]["deliverables"][0]["requires"] = [{"on": "C2", "why": "w", "evidence": ["prd.md:59"]}]

    def uq(s):
        s["conclusions"]["user_questions"] = [{"id": "Q9", "component": "C2", "question": "q", "missing": "m",
                                               "why_user_only": "w", "options": ["a", "b"], "default": "a"}]

    def boiler(s):
        q = s["conclusions"]["deferred"][0]
        q["why_scope_cannot"] = "  " + q["missing"].upper() + " "

    table = [
        ("ok", None, {}, set()),
        ("no-item", del_item, {}, {"scope-deferred-form"}),
        ("missing-short", only("missing", "too short"), {}, {"scope-deferred-form"}),
        ("design-no-design-will-have", noreq("design_will_have"), {}, {"scope-deferred-form"}),
        ("user-no-why-user-only", noreq("why_user_only"), {}, {"scope-deferred-form"}),
        ("boilerplate", boiler, {}, {"scope-deferred-form"}),
        ("one-option", only("options", ["a"]), {}, {"scope-deferred-form"}),
        ("default-outside", only("default", "z"), {}, {"scope-deferred-form"}),
        ("user-questions", uq, {}, {"scope-deferred-form"}),
        ("headless-user", None, {"headless": True}, {"scope-needs-user-headless"}),
        ("require-deferred", dep, {}, {"scope-dependency-excluded"}),
    ]
    for name, mut, kw, want in table:
        got = drules(mut, **kw)
        if got != want:
            fail(f"deferred-form row {name}: got {sorted(got)}, want {sorted(want)}")
    sc = deferred_v2(v2_fixture(), route_c2="design", c3=False)
    with tempfile.TemporaryDirectory() as d:
        got = rules(make_task(Path(d), sc), headless=True)
    if got:
        fail(f"a route-design item must be legal headless: {got}")
    row("deferred-form")


def test_gate_route() -> None:
    sc = deferred_v2(v2_fixture())
    sc["conclusions"]["user_questions"] = []
    with tempfile.TemporaryDirectory() as d:
        got = rules(make_task(Path(d), sc), gate=True)
    if got:
        fail(f"a chapter file with route-design and route-user deferred items must pass --gate: {got}")
    with tempfile.TemporaryDirectory() as d:  # v1 file, no chapter, one needs-user component: exactly one gate finding
        sc = fixture()
        sc["components"][1]["decision"] = "needs-user"
        got = rules(make_task(Path(d), sc), gate=True)
    if got.count("scope-gate-needs-user") != 1:
        fail(f"v1 needs-user component must give exactly one scope-gate-needs-user: {got}")
    if "scope-user-question-form" in sv.RULES:
        fail("scope-user-question-form must be retired")
    row("gate-route")


def test_plan_decision_form() -> None:
    good = {"choice": "a", "outcome": "include", "basis": "design reads the touched files in plan.md section 3",
            "by": "plan", "revision": 1}

    def pd(**o):
        def m(s):
            d = dict(good)
            d.update(o)
            s["conclusions"]["deferred"][0]["plan_decision"] = d
        return m

    def pd_user_item(**o):
        def m(s):
            d = dict(good)
            d.update(o)
            s["conclusions"]["deferred"][1]["plan_decision"] = d  # Q2 is the route-user item
        return m

    def drop(f):
        def m(s):
            pd()(s)
            del s["conclusions"]["deferred"][0]["plan_decision"][f]
        return m

    def stray(s):
        s["conclusions"]["must_do"][0]["plan_decision"] = dict(good)

    F = {"scope-plan-decision-form"}
    table = [
        ("ok", pd(), {}, set()),
        ("ok-auto", pd(by="auto-decide"), {"headless": True}, set()),
        ("ok-user", pd(by="user"), {}, set()),
        ("missing-field", drop("basis"), {}, F),
        ("choice-outside", pd(choice="z"), {}, F),
        ("outcome", pd(outcome="maybe"), {}, F),
        ("by-enum", pd(by="main"), {}, F),
        ("basis-short", pd(basis="too short"), {}, F),
        ("user-headless", pd(by="user"), {"headless": True}, F),
        ("stray-key", stray, {}, F),
        ("user-item-interactive-plan", pd_user_item(by="plan"), {}, F),
        ("user-item-interactive-auto", pd_user_item(by="auto-decide"), {}, F),
        ("user-item-interactive-user", pd_user_item(by="user"), {}, set()),
        ("user-item-headless-auto", pd_user_item(by="auto-decide"), {"headless": True}, set()),
    ]
    for name, mut, kw, want in table:
        got = drules(mut, **kw)
        if kw.get("headless") and "scope-needs-user-headless" in got:
            got = got - {"scope-needs-user-headless"}  # the route-user item (C3) is a separate headless finding
        if got != want:
            fail(f"plan-decision-form row {name}: got {sorted(got)}, want {sorted(want)}")
    row("plan-decision-form")


def test_not_done_dependency() -> None:
    for on in ("D3", "C2"):
        sc = v2_fixture(exclude=("C2",))
        sc["components"][0]["deliverables"][0]["requires"] = [{"on": on, "why": "w", "evidence": ["prd.md:59"]}]
        with tempfile.TemporaryDirectory() as d:
            got = rules(make_task(Path(d), sc))
        if "scope-dependency-excluded" not in got:
            fail(f"must-do requiring not-done {on} must give scope-dependency-excluded: {got}")
    sc = v2_fixture(exclude=("C2",))
    sc["conclusions"]["not_done"][0]["no_dependency"]["how"] = ""
    with tempfile.TemporaryDirectory() as d:
        if "scope-not-done-unchecked" not in rules(make_task(Path(d), sc)):
            fail("not-done without recorded how must give scope-not-done-unchecked")
    row("not-done-dependency")


def test_not_done_quote() -> None:
    def got(mut) -> list[str]:
        sc = v2_fixture(exclude=("C2",))
        mut(sc["conclusions"]["not_done"][0])
        with tempfile.TemporaryDirectory() as d:
            return rules(make_task(Path(d), sc))
    if "scope-quote-mismatch" in got(lambda n: None) or "scope-conclusions-mismatch" in got(lambda n: None):
        fail(f"correct not-done quote must be clean: {got(lambda n: None)}")
    if "scope-quote-mismatch" not in got(lambda n: n["prd"].__setitem__("lines", [9999])):
        fail("not-done prd lines out of range must give scope-quote-mismatch")
    if "scope-quote-mismatch" not in got(lambda n: n["prd"].__setitem__("quote", "never said this")):
        fail("not-done misquote must give scope-quote-mismatch")
    if "scope-conclusions-mismatch" not in got(lambda n: n.__setitem__("reason", "  ")):
        fail("empty not-done reason must give scope-conclusions-mismatch")
    row("not-done-quote")


def _write_tj(t: Path, ts) -> None:
    (t / "task.json").write_text(json.dumps({"createdTs": ts}), encoding="utf-8")


def test_v1_legacy() -> None:
    new = ("scope-conclusions-missing", "scope-v1-new", "scope-v1-key-retired", "scope-conclusions-mismatch",
           "scope-not-done-unchecked", "scope-reference-inconsistent", "scope-assumption-unrecorded", "scope-deferred-form", "scope-plan-decision-form")
    with tempfile.TemporaryDirectory() as d:  # r17 fixture, no task.json
        got = rules(make_task(Path(d)))
        if got:
            fail(f"r17 v1 fixture without task.json: {got}")
    with tempfile.TemporaryDirectory() as d:  # sibling-shaped v1 file with an old createdTs
        sc = fixture()
        sc["components"][0]["engine_refs"]["config_dimensions"] = ["gdn"]
        sc["open_questions"] = [{"id": "Q1", "component": "C1", "question": "q", "blocking": False, "assumed": True}]
        t = make_task(Path(d), sc)
        _write_tj(t, "2026-10-17T08:06:12Z")
        got = rules(t)
        if any(r in new for r in got):
            fail(f"legacy v1 must raise no conclusions rule: {got}")
    with tempfile.TemporaryDirectory() as d:  # the original newtest18 #1490 v1 file
        prd = (I1490 / "prd.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
        sc = json.loads((I1490 / "scope.v1.json").read_text(encoding="utf-8"))
        t = make_task(Path(d), sc, prd)
        _write_tj(t, "2026-10-17T08:06:12Z")
        got = rules(t)
        bad = [r for r in got if r in new or r not in sv.RULES]
        if bad:
            fail(f"#1490 v1 file: {bad}")
    row("v1-legacy")


def test_i1490_v2() -> None:
    sc = json.loads((I1490 / "scope.json").read_text(encoding="utf-8"))
    if sc.get("schema") != "laiath.scope/v2" or next(iter(sc)) != "conclusions":
        fail("i1490 scope.json must be v2 with conclusions first")
    inc = [c for c in sc["components"] if c.get("decision") == "include"]
    if len(inc) != 11 or [m["component"] for m in sc["conclusions"]["must_do"]] != [c["id"] for c in inc]:
        fail("i1490 must_do != 11 include components")
    prd = (I1490 / "prd.md").read_bytes().decode("utf-8").replace("\r\n", "\n")  # autocrlf-safe, fixture untouched
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc, prd)
        for kw in ({}, {"gate": True}):
            got = rules(t, **kw)
            if got:
                fail(f"i1490 v2 {kw}: {got}")
    row("i1490-v2")


def test_v1_new() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d))
        _write_tj(t, sv.CONCLUSIONS_SINCE)
        if "scope-v1-new" in rules(t):
            fail("createdTs equal to CONCLUSIONS_SINCE must not give scope-v1-new")
        _write_tj(t, "2026-10-18T04:18:27Z")
        if "scope-v1-new" not in rules(t):
            fail("createdTs after CONCLUSIONS_SINCE must give scope-v1-new")
    row("v1-new")


def deferred_task(tmp: Path, seal: bool = True) -> Path:
    """Temp task from the committed deferred fixture; prd written as LF bytes (autocrlf-safe, never shutil.copy)."""
    t = tmp / "task"
    (t / "scope").mkdir(parents=True)
    prd = (DEFERRED / "prd.md").read_bytes().decode("utf-8").replace("\r\n", "\n")
    (t / "prd.md").write_bytes(prd.encode("utf-8"))
    (t / "scope" / "scope.json").write_text((DEFERRED / "scope.json").read_text(encoding="utf-8"), encoding="utf-8")
    if seal:
        (t / "scope" / "scope.seal.json").write_text((DEFERRED / "scope.seal.json").read_text(encoding="utf-8"), encoding="utf-8")
    return t


def run_cli(t: Path, *args: str):
    return subprocess.run([sys.executable, str(CLI), str(t), *args], capture_output=True, text=True)


def revise_what(t: Path, revision: int) -> None:
    """A scope-authored rewrite: one must_do `what` changed (chapter and component) at the given revision."""
    sp = t / "scope" / "scope.json"
    sc = json.loads(sp.read_text(encoding="utf-8"))
    sc["revision"] = revision
    sc["conclusions"]["must_do"][0]["deliverables"][0]["what"] += " (revised)"
    sc["components"][0]["deliverables"][0]["what"] += " (revised)"
    sp.write_text(json.dumps(sc, indent=2), encoding="utf-8")


def write_seal(t: Path, sc: dict, revision=None) -> None:
    (t / "scope" / "scope.seal.json").write_text(json.dumps(
        {"schema": "laiath.scope-seal/v1", "revision": revision or sc["revision"], "digest": sv.scope_authored_digest(sc)}),
        encoding="utf-8")


def _clone(o):
    return json.loads(json.dumps(o))


def test_seal() -> None:
    base = deferred_v2(v2_fixture())
    d0 = sv.scope_authored_digest(base)
    if sv.scope_authored_digest(json.loads(json.dumps(base, indent=2))) != d0:
        fail("digest differs across a json round trip")
    with_pd = _clone(base)
    with_pd["conclusions"]["deferred"][0]["plan_decision"] = {
        "choice": "a", "outcome": "include", "basis": "design reads the touched files in plan.md", "by": "plan", "revision": 1}
    if sv.scope_authored_digest(with_pd) != d0:
        fail("a plan_decision on a deferred item must not change the digest")
    chg = _clone(base)
    chg["conclusions"]["must_do"][0]["deliverables"][0]["what"] += " x"
    if sv.scope_authored_digest(chg) == d0:
        fail("a must_do `what` change must change the digest")
    nd = deferred_v2(v2_fixture(exclude=("C1",)))
    nd2 = _clone(nd)
    nd2["conclusions"]["not_done"].pop()
    if not nd["conclusions"]["not_done"] or sv.scope_authored_digest(nd) == sv.scope_authored_digest(nd2):
        fail("deleting a not_done item must change the digest")
    onc = _clone(base)
    onc["components"][0]["plan_decision"] = {"choice": "a"}
    if sv.scope_authored_digest(onc) == d0:
        fail("a plan_decision on a component must change the digest")

    def vrules(sc, seal_sc=base, seal_rev=None, sealed=True):
        with tempfile.TemporaryDirectory() as d:
            t = make_task(Path(d), _clone(sc))
            if sealed:
                write_seal(t, seal_sc, seal_rev)
            return rules(t)

    if vrules(base) != []:
        fail(f"sealed file must be clean: {vrules(base)}")
    if vrules(with_pd) != []:
        fail(f"an appended plan_decision must give []: {vrules(with_pd)}")
    for name, cur, seal_sc in (("deletion", nd2, nd), ("rewrite", chg, base)):
        got = vrules(cur, seal_sc)
        if "scope-sealed-changed" not in got:
            fail(f"{name} must give scope-sealed-changed: {got}")
    if "scope-sealed-changed" not in vrules(base, base, seal_rev=2):
        fail("a seal revision != scope revision must give scope-sealed-changed")
    if "scope-seal-missing" not in vrules(with_pd, sealed=False):
        fail("a plan_decision with no seal file must give scope-seal-missing")
    if vrules(base, sealed=False) != []:
        fail("no seal and no plan_decision must give no finding")

    # RT-28 renewal, SEAL-REFUSED, idempotent re-seal (CLI on temp copies of the committed fixture)
    with tempfile.TemporaryDirectory() as d:
        t = deferred_task(Path(d))
        revise_what(t, 2)
        r = run_cli(t, "--gate", "--seal")
        seal = json.loads((t / "scope" / "scope.seal.json").read_text(encoding="utf-8"))
        want = sv.scope_authored_digest(json.loads((t / "scope" / "scope.json").read_text(encoding="utf-8")))
        if r.returncode != 0 or "SEALED" not in r.stdout or seal["revision"] != 2 or seal["digest"] != want:
            fail(f"revision bump must renew the seal: rc={r.returncode} out={r.stdout!r} seal={seal}")
        if "scope-sealed-changed" in rules(t):
            fail("after renewal validate must give no scope-sealed-changed")
        before = (t / "scope" / "scope.seal.json").read_bytes()
        r = run_cli(t, "--gate", "--seal")
        if r.returncode != 0 or "SEALED" not in r.stdout or (t / "scope" / "scope.seal.json").read_bytes() != before:
            fail(f"idempotent re-seal must exit 0 and leave the seal byte-identical: {r.returncode} {r.stdout!r}")
    with tempfile.TemporaryDirectory() as d:
        t = deferred_task(Path(d))
        revise_what(t, 1)
        before = (t / "scope" / "scope.seal.json").read_bytes()
        r = run_cli(t, "--gate", "--seal")
        if r.returncode != 1 or "SEAL-REFUSED" not in r.stdout or (t / "scope" / "scope.seal.json").read_bytes() != before:
            fail(f"a change without a revision bump must be refused with the seal untouched: {r.returncode} {r.stdout!r}")
    for label, text in (("not json", "not json"), ("string revision", None)):
        with tempfile.TemporaryDirectory() as d:
            t = deferred_task(Path(d))
            sp = t / "scope" / "scope.seal.json"
            if text is None:
                text = json.dumps({"schema": sv.SEAL_SCHEMA_ID, "revision": "1", "digest": "x"})
            sp.write_text(text, encoding="utf-8")
            before = sp.read_bytes()
            r = run_cli(t, "--gate", "--seal")
            if r.returncode != 1 or "SEAL-REFUSED" not in r.stdout or sp.read_bytes() != before:
                fail(f"a malformed seal ({label}) must be refused with the file untouched: {r.returncode} {r.stdout!r}")
    row("seal")


def test_deferred_fixture() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = deferred_task(Path(d))
        if rules(t) or rules(t, gate=True):
            fail(f"deferred fixture must be clean: {sv.validate(t)} {sv.validate(t, gate=True)}")
        got = rules(t, gate=True, headless=True)
        if got != ["scope-needs-user-headless"]:
            fail(f"headless must fail only on the route-user item: {got}")
        sc = json.loads((t / "scope" / "scope.json").read_text(encoding="utf-8"))
        items = {q["id"]: q for q in sc["conclusions"]["deferred"]}
        if (items["Q1"]["route"] != "design" or "plan_decision" not in items["Q1"]
                or items["Q2"]["route"] != "user" or "plan_decision" in items["Q2"]):
            fail("fixture must hold one decided route-design item and one pending route-user item")
    with tempfile.TemporaryDirectory() as d:
        t = deferred_task(Path(d), seal=False)
        r = run_cli(t, "--gate", "--seal")
        committed = json.loads((DEFERRED / "scope.seal.json").read_text(encoding="utf-8"))
        got = json.loads((t / "scope" / "scope.seal.json").read_text(encoding="utf-8"))
        if r.returncode != 0 or not re.match(r"^SEALED [0-9a-f]{12}$", r.stdout.strip()) or got != committed:
            fail(f"--gate --seal on the fixture must write the committed seal: {r.returncode} {r.stdout!r} {got}")
    row("deferred-fixture")


def test_gguf() -> None:
    """GGUF stage: trigger sources, cutoff, kept-file headings, citation rule (plan.md C1, C2)."""
    base = (R17 / "prd.md").read_text(encoding="utf-8")
    after, before = "2026-10-21T00:00:00Z", sv.GGUF_STAGE_SINCE
    full = "".join(f"## {a}\ntext\n" for a in sv.GGUF_ANALYSIS_ANCHORS)

    def mk(tmp: Path, prd=None, ts=after, key=None, ana=None, sc_extra=None):
        t = make_task(tmp, scope=({**fixture(), **sc_extra} if sc_extra else None), prd=prd)
        if key is not None:
            sc = json.loads((t / "scope" / "scope.json").read_text(encoding="utf-8"))
            sc["gguf_analysis"] = key
            (t / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
        if ts:
            (t / "task.json").write_text(json.dumps({"createdTs": ts}), encoding="utf-8")
        if ana is not None:
            (t / "gguf-analysis.md").write_text(ana, encoding="utf-8")
        return t

    def uncited(t: Path) -> bool:
        return "scope-gguf-uncited" in rules(t)

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d), prd=base + "\nLoad Qwen3-8B-Q4.gguf here\n")
        a = sv.gguf_task(t)
        t2 = mk(Path(d) / "b", prd=base)
        if not (a and not sv.gguf_task(t2)):
            fail("trigger-prd")
    row("trigger-prd")

    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), prd=base)
        (t / "prd.md").unlink()
        (t / "scope" / "request.md").write_text("# T\nuse m-q4.gguf\n", encoding="utf-8")
        if not sv.gguf_task(t):
            fail("trigger-request")
    row("trigger-request")

    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), prd=base)
        (t / "prd.md").unlink()
        (t / "task.json").write_text(json.dumps({"title": "x", "description": "convert m-q4.gguf"}), encoding="utf-8")
        yes = sv.gguf_task(t)
        (t / "task.json").write_text(json.dumps({"title": "x", "description": "plain"}), encoding="utf-8")
        if not (yes and not sv.gguf_task(t)):
            fail("trigger-taskjson")
    row("trigger-taskjson")

    with tempfile.TemporaryDirectory() as d:
        neg = base + "\nread *.gguf, .gguf, gguf-analysis.md and inspect_gguf\n"
        if sv.gguf_task(mk(Path(d), prd=neg, ts=None)):
            fail("trigger-negative")
    row("trigger-negative")

    with tempfile.TemporaryDirectory() as d:
        if not sv.gguf_task(mk(Path(d), prd=base + "\nsmoke test model: tiny-Q4_K_M.gguf\n")):
            fail("trigger-test-model")
    row("trigger-test-model")

    with tempfile.TemporaryDirectory() as d:
        yes = sv.gguf_task(mk(Path(d), prd=base + "\nweights Qwen3-8B-GGUF\n"))
        no = sv.gguf_task(mk(Path(d) / "b", prd=base + "\nthe gguf-before-scope task\n"))
        if not (yes and not no):
            fail("trigger-repo-id")
    row("trigger-repo-id")

    with tempfile.TemporaryDirectory() as d:
        yes = sv.gguf_task(mk(Path(d), key="gguf-analysis.md"))
        no = sv.gguf_task(mk(Path(d) / "b"))
        if not (yes and not no):
            fail("trigger-scope-declared")
    row("trigger-scope-declared")

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d))
        (t / "prd.md").write_bytes(b"# T\n\xff\xfe\x80 bad bytes\n")
        try:
            r = sv.gguf_task(t)
        except Exception as e:  # noqa: BLE001
            fail(f"trigger-undecodable raised {e!r}")
        if r:
            fail("trigger-undecodable")
    row("trigger-undecodable")

    def typed(t: Path, ty: str) -> Path:
        (t / "task.json").write_text(json.dumps({"createdTs": after, "meta": {"task_type": ty}}), encoding="utf-8")
        return t

    with tempfile.TemporaryDirectory() as d:
        t = typed(mk(Path(d), prd=base + "\nrun on x.gguf\n"), "feature-lite")
        if sv.gguf_task(t):
            fail("lite-gguf-file")
    row("lite-gguf-file")

    with tempfile.TemporaryDirectory() as d:
        t = typed(mk(Path(d), prd=base + "\nweights Qwen3-8B-GGUF\n"), "debug")
        if sv.gguf_task(t):
            fail("lite-gguf-repo")
    row("lite-gguf-repo")

    with tempfile.TemporaryDirectory() as d:
        t = typed(mk(Path(d), ana="x\n"), "feature-lite")
        if not sv.gguf_task(t):
            fail("lite-gguf-analysis-optin")
    row("lite-gguf-analysis-optin")

    with tempfile.TemporaryDirectory() as d:
        t = typed(mk(Path(d), prd=base + "\nrun on x.gguf\n"), "model-enable")
        if not sv.gguf_task(t):
            fail("lite-gguf-me-unchanged")
    row("lite-gguf-me-unchanged")

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d), prd=base + "\nuse m-q4.gguf\n", ts=before)
        if sv.gguf_stage_required(t) or not sv.gguf_task(t) or uncited(t):
            fail("cutoff-old-task")
    row("cutoff-old-task")

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d))
        miss = sv.gguf_analysis_findings(t)
        (t / "gguf-analysis.md").write_text("".join(f"## {a}\nx\n" for a in sv.GGUF_ANALYSIS_ANCHORS[:-1]), encoding="utf-8")
        part = sv.gguf_analysis_findings(t)
        (t / "gguf-analysis.md").write_text(full, encoding="utf-8")
        if not (miss and part and "Risks" in part[0] and not sv.gguf_analysis_findings(t)):
            fail("findings-headings")
    row("findings-headings")

    gg = base + "\nuse m-q4.gguf\n"
    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d), prd=gg)
        a = uncited(t)
        t2 = mk(Path(d) / "b", prd=gg, key="gguf-analysis.md")
        if not (a and uncited(t2)):
            fail("cite-required")
    row("cite-required")

    with tempfile.TemporaryDirectory() as d:
        if uncited(mk(Path(d), key="none")):
            fail("cite-not-required")
    row("cite-not-required")

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d), ana=full)
        t2 = mk(Path(d) / "b", ana=full, key="none")
        if not (sv.gguf_task(t) and uncited(t) and sv.gguf_task(t2) and uncited(t2)):
            fail("cite-mark-dropped")
    row("cite-mark-dropped")

    with tempfile.TemporaryDirectory() as d:
        a = uncited(mk(Path(d)))
        b = uncited(mk(Path(d) / "b", key="none"))
        c = uncited(mk(Path(d) / "c", ts=before))
        if not (a and not b and not c):
            fail(f"decide-required {a} {b} {c}")
    row("decide-required")

    with tempfile.TemporaryDirectory() as d:
        if uncited(mk(Path(d), prd=gg, key="gguf-analysis.md", ana=full)):
            fail("cite-ok")
    row("cite-ok")

    with tempfile.TemporaryDirectory() as d:
        t = mk(Path(d), prd=gg, key="gguf-analysis.md", ana=full)
        h = hashlib.sha256((gg.replace("m-q4", "other-q8")).encode("utf-8")).hexdigest()
        (t / "prd.md").write_bytes(gg.replace("m-q4", "other-q8").encode("utf-8"))
        if "scope-stale-prd" not in rules(t) or h == json.loads((t / "scope" / "scope.json").read_text())["prd_sha256"]:
            fail("stale-prd-rescope")
    row("stale-prd-rescope")


def _cap_scope() -> dict:
    sc = fixture()
    sc["capabilities"] = [
        {"id": "ar_decode", "state": "include", "evidence": "gguf tensors"},
        {"id": "radix_cache", "state": "deferred", "evidence": "engine", "stage": "S2"}]
    sc["roadmap"] = [
        {"id": "S1", "title": "AR", "depends_on": [], "exit_criteria": ["x"], "capabilities": ["ar_decode"]},
        {"id": "S2", "title": "radix", "depends_on": ["S1"], "exit_criteria": ["y"], "capabilities": ["radix_cache"]}]
    sc["platforms"] = [{"id": "b580", "kind": "dGFX", "offload_tiers": 2, "source": "user"}]
    return sc


def _schema_hits(sc: dict) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        return [m for r, m in sv.validate(make_task(Path(d), sc)) if r == "scope-schema"]


def test_capabilities_schema() -> None:
    if _schema_hits(_cap_scope()):
        fail("capabilities-schema: valid fixture yields scope-schema")

    def bad(mut, why):
        sc = _cap_scope()
        mut(sc)
        if not _schema_hits(sc):
            fail(f"capabilities-schema: {why} not rejected")
    bad(lambda s: s["capabilities"][0].update(state="maybe"), "bad state")
    bad(lambda s: s["capabilities"][0].pop("evidence"), "missing evidence")
    bad(lambda s: s["platforms"][0].update(kind="tpu"), "bad platform kind")
    bad(lambda s: s["platforms"][0].update(offload_tiers=4), "bad offload_tiers")
    bad(lambda s: s["platforms"][0].update(id="B580"), "bad platform id")
    bad(lambda s: s["roadmap"][0].update(id="stage1"), "bad stage id")
    bad(lambda s: s.update(capabilities="x"), "non-array capabilities")
    row("capabilities-schema")

    sc = _cap_scope()
    sc["capabilities"][1]["id"] = "ar_decode"
    with tempfile.TemporaryDirectory() as d:
        got = [m for r, m in sv.validate(make_task(Path(d), sc)) if r == "scope-duplicate-id"]
    if got != ["id cap:ar_decode occurs more than once"]:
        fail(f"capabilities-dup-id: {got}")
    sc = _cap_scope()
    sc["platforms"][0]["id"] = "ar_decode"
    with tempfile.TemporaryDirectory() as d:
        if "scope-duplicate-id" in rules(make_task(Path(d), sc)):
            fail("capabilities-dup-id: platform id equal to capability id flagged")
    sc = _cap_scope()
    sc["capabilities"] = "xyz"
    with tempfile.TemporaryDirectory() as d:
        sv.validate(make_task(Path(d), sc))  # malformed non-list must not crash
    row("capabilities-dup-id")


def test_platform_os_exec_target() -> None:
    """U-WP18b: os / exec_target accepted and rejected rows; legacy platform row valid."""
    if _schema_hits(_cap_scope()):
        fail("platform-os-exec: legacy platform row (no os/exec_target) flagged")
    for extra in ({"os": "linux"}, {"os": "windows", "exec_target": {"kind": "remote", "ref": "arcbox"}},
                  {"exec_target": {"kind": "local", "ref": "local"}}):
        sc = _cap_scope()
        sc["platforms"][0].update(extra)
        if _schema_hits(sc):
            fail(f"platform-os-exec: valid row rejected {extra}")

    def bad(extra, why):
        sc = _cap_scope()
        sc["platforms"][0].update(extra)
        if not _schema_hits(sc):
            fail(f"platform-os-exec: {why} not rejected")
    bad({"os": "macos"}, "bad os")
    bad({"exec_target": {"kind": "ssh", "ref": "x"}}, "bad exec_target kind")
    bad({"exec_target": {"kind": "remote"}}, "missing ref")
    bad({"exec_target": {"kind": "remote", "ref": ""}}, "empty ref")
    bad({"exec_target": "remote:x"}, "non-object exec_target")
    row("platform-os-exec")


def test_capabilities_subject() -> None:
    def bad(mut, why):
        sc = _cap_scope()
        mut(sc)
        if not _schema_hits(sc):
            fail(f"capabilities-subject: {why} not rejected")
    bad(lambda s: s.update(capabilities_subject={"kind": "arch", "id": "x"}), "bad subject kind")
    bad(lambda s: s.update(capabilities_subject={"kind": "model"}), "subject without id")
    bad(lambda s: s["capabilities"][0].update(evidence_kind="guess"), "bad evidence_kind")
    bad(lambda s: s["capabilities"][0].update(user_quote_source="email"), "bad user_quote_source")
    for ok in ({"kind": "model", "id": "m"}, {"kind": "feature", "id": "f"}):
        sc = _cap_scope()
        sc["capabilities_subject"] = ok
        for k in ("gguf-probe", "engine-graph", "user"):
            sc["capabilities"][0]["evidence_kind"] = k
            sc["capabilities"][0]["user_quote_source"] = "chat"
            if _schema_hits(sc):
                fail(f"capabilities-subject: valid {ok} {k} rejected")
    if _schema_hits(_cap_scope()):
        fail("capabilities-subject: fixture without subject/evidence_kind yields scope-schema")
    row("capabilities-subject")


REPO_ROOT_T = SCRIPTS_DIR.parents[1]
_PRD_EXTRA ="\nplease never support zebra mode\n"


def _full_cap_scope() -> dict:
    graph = json.loads((REPO_ROOT_T / "docs" / "architecture" / "capability-graph.json").read_text(encoding="utf-8"))
    ids = [n["id"] for n in graph["nodes"]]
    sc = fixture()
    sc.pop("prd_sha256", None)
    sc["capabilities"] = [{"id": i, "state": "include", "evidence": "e"} for i in ids]
    next(c for c in sc["capabilities"] if c["id"] == "mtp_spec")["method"] = "mtp"
    sc["roadmap"] = [
        {"id": "S1", "title": "AR", "depends_on": [], "exit_criteria": ["ar passes"], "capabilities": ["ar_decode"]},
        {"id": "S2", "title": "rest", "depends_on": ["S1"], "exit_criteria": ["pass on b580"],
         "capabilities": [i for i in ids if i != "ar_decode"]}]
    sc["platforms"] = [{"id": "b580", "kind": "dGFX", "offload_tiers": 2, "source": "user"}]
    return sc


def _cap_hits(sc: dict, *, prd: str | None = None, request: str | None = None) -> list[tuple[str, str]]:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc, prd=prd)
        if request is not None:
            (t / "scope" / "request.md").write_text(request, encoding="utf-8")
        return [(r, m) for r, m in sv.validate(t) if r.startswith(("scope-capability-", "scope-roadmap-"))]


def _prd_with_extra() -> str:
    return (R17 / "prd.md").read_text(encoding="utf-8") + _PRD_EXTRA


def _guard_hits(sc, *, verdict="__none__", gguf=True, ts="2026-12-01T00:00:00Z", meta=None, strict=True,
                prd=None, request=None, subject="model", device="__ok__", mfacts=None,
                rules=("scope-fit-unsettled", "scope-roadmap-deviation", "scope-device-unknown")) -> list[tuple[str, str]]:
    sc = copy.deepcopy(sc)
    sc["capabilities_subject"] = {"kind": subject, "id": "m"}
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc, prd=prd)
        if request is not None:
            (t / "scope" / "request.md").write_text(request, encoding="utf-8")
        (t / "task.json").write_text(json.dumps({"createdTs": ts, "meta": meta or {}}), encoding="utf-8")
        if gguf:
            (t / "intake.json").write_text(json.dumps({"gguf_path": "x.gguf"}), encoding="utf-8")
        if verdict != "__none__":
            wfj = {"verdict": verdict}
            if device == "__ok__":
                wfj["device"] = {"platform_id": "b580", "gpu_model": "Arc B580", "facts_known": True}
            elif device != "__none__":
                wfj["device"] = device
            (t / "weights-fit.json").write_text(json.dumps(wfj), encoding="utf-8")
        if mfacts is not None:
            (t / "scope" / "machine-facts.json").write_text(json.dumps(mfacts), encoding="utf-8")
        return [(r, m) for r, m in sv.validate(t, strict=strict)
                if r in rules]


_MF_KNOWN = {"facts": {"gpu": {"status": "known"}}}


def test_cap_guards() -> None:
    sc = _full_cap_scope()
    ids = [c["id"] for c in sc["capabilities"]]
    graph = json.loads((REPO_ROOT_T / "docs" / "architecture" / "capability-graph.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(SCRIPTS_DIR))
    import capabilities
    # default _guard_hits ts (2026-12-01) is before ROADMAP_RULES_SINCE: the legacy derivation applies
    derived = capabilities.derive_roadmap(sc["capabilities"], graph, ["b580"], None, stage_rules=False)
    mk = lambda stages: dict(copy.deepcopy(sc), roadmap=stages)
    good = mk(derived)
    prd = _prd_with_extra()
    # R2
    if _guard_hits(good, verdict="fit", prd=prd, mfacts=_MF_KNOWN):
        fail(f"cap-guards: derived roadmap flagged {_guard_hits(good, verdict='fit', prd=prd, mfacts=_MF_KNOWN)}")
    if [h for h in _guard_hits(sc, verdict="fit", prd=prd) if h[0] == "scope-roadmap-deviation"] == []:
        fail("cap-guards: merged stages not flagged")
    merged = copy.deepcopy(sc)
    for st in merged["roadmap"]:
        st["deviation_reason"] = "merged on purpose because these layers ship together"
    if _guard_hits(merged, verdict="fit", prd=prd, mfacts=_MF_KNOWN):
        fail("cap-guards: merged stage with deviation_reason flagged")
    merged["roadmap"][1]["deviation_reason"] = "too short"
    if not [h for h in _guard_hits(merged, verdict="fit", prd=prd) if h[0] == "scope-roadmap-deviation"]:
        fail("cap-guards: short deviation_reason accepted")
    ren = copy.deepcopy(good)
    mp = {s["id"]: f"S{10 + i}" for i, s in enumerate(ren["roadmap"])}
    for s in ren["roadmap"]:
        s["id"] = mp[s["id"]]
        s["depends_on"] = [mp[d] for d in s["depends_on"]]
    for c in ren["capabilities"]:
        pass
    if [h for h in _guard_hits(ren, verdict="fit", prd=prd) if h[0] == "scope-roadmap-deviation"]:
        fail("cap-guards: renumbered stage ids flagged")
    if _guard_hits(sc, verdict="fit", prd=prd, mfacts=_MF_KNOWN, meta={"stage_id": "S2"}) or _guard_hits(sc, verdict="fit", prd=prd, mfacts=_MF_KNOWN, subject="feature"):
        fail("cap-guards: stage child / feature subject not exempt")
    if _guard_hits(sc, verdict="fit", prd=prd, mfacts=_MF_KNOWN, ts="2026-01-01T00:00:00Z"):
        fail("cap-guards: pre-cutoff task not exempt")
    row("roadmap-deviation")
    # post-cutoff task: the new derivation (mtp before batched decode) is the expected roadmap; the legacy one deviates
    post = "2026-12-20T00:00:00Z"
    new_derived = capabilities.derive_roadmap(sc["capabilities"], graph, ["b580"], None)
    if _guard_hits(mk(new_derived), verdict="fit", prd=prd, mfacts=_MF_KNOWN, ts=post):
        fail(f"cap-guards: new derived roadmap flagged post-cutoff {_guard_hits(mk(new_derived), verdict='fit', prd=prd, mfacts=_MF_KNOWN, ts=post)}")
    if new_derived == derived:
        fail("cap-guards: new and legacy derivation identical (the post-cutoff check proves nothing)")
    if not [h for h in _guard_hits(mk(derived), verdict="fit", prd=prd, mfacts=_MF_KNOWN, ts=post) if h[0] == "scope-roadmap-deviation"]:
        fail("cap-guards: legacy roadmap accepted post-cutoff without deviation_reason")
    row("roadmap-deviation-post-cutoff")
    # R1 (roadmap given by derive_roadmap with the same verdict so R2 stays quiet)
    def fit_sc(verdict, **extra):
        return dict(copy.deepcopy(sc), roadmap=capabilities.derive_roadmap(sc["capabilities"], graph, ["b580"], verdict, stage_rules=False), **extra)
    def r1(s, **kw):
        return [m for r, m in _guard_hits(s, prd=prd, **kw) if r == "scope-fit-unsettled"]
    if not r1(fit_sc(None)):
        fail("cap-guards: missing weights-fit.json not flagged")
    if r1(fit_sc(None), verdict="fit"):
        fail("cap-guards: fit verdict flagged")
    if r1(fit_sc(None), verdict="fit", strict=False, gguf=False):
        fail("cap-guards: no GGUF flagged")
    if not r1(fit_sc(None), verdict="no-fit"):
        fail("cap-guards: no-fit without S1 offload not flagged")
    if r1(fit_sc("no-fit"), verdict="no-fit"):
        fail("cap-guards: offload in S1 flagged")
    if r1(fit_sc(None), verdict="no-fit", strict=False):
        fail("cap-guards: non-strict run flagged")
    if not r1(fit_sc(None), verdict="unknown") or "measure the platform first" not in r1(fit_sc(None), verdict="unknown")[0]:
        fail("cap-guards: unknown verdict not flagged with measure-first message")
    if not r1(fit_sc("unknown"), verdict="unknown"):
        fail("cap-guards: unknown verdict passed")
    dense = fit_sc(None)
    for c in dense["capabilities"]:
        if c["id"] == "moe_expert_offload":
            c["state"] = "n/a"
    dense["roadmap"] = capabilities.derive_roadmap(dense["capabilities"], graph, ["b580"], "no-fit", stage_rules=False)
    if not r1(dense, verdict="no-fit"):
        fail("cap-guards: dense n/a no-fit not flagged")
    if r1(fit_sc(None), ts="2026-01-01T00:00:00Z", verdict="no-fit"):
        fail("cap-guards: R1 pre-cutoff task not exempt")
    row("fit-unsettled")
    # rule (b): fit record bound to the declared platform
    mism = r1(fit_sc(None), verdict="fit", device={"platform_id": "other", "gpu_model": "x"})
    if not mism or "re-run machine_facts.py" not in mism[0] or "--platform b580" not in mism[0]:
        fail("cap-guards: platform_id mismatch not flagged with re-run message")
    if not r1(fit_sc(None), verdict="fit", device={"platform_id": None, "gpu_model": "x"}):
        fail("cap-guards: null platform_id passed")
    if not r1(fit_sc(None), verdict="no-fit", device={"platform_id": "other"}):
        fail("cap-guards: no-fit with mismatched platform_id passed")
    if not r1(fit_sc(None), verdict="fit", device={"platform_id": "Arc B580"}):
        fail("cap-guards: legacy weights-fit (GPU model string) passed post-cutoff")
    if r1(fit_sc(None), verdict="fit", device={"platform_id": "other"}, ts="2026-01-01T00:00:00Z"):
        fail("cap-guards: pre-cutoff task not exempt from platform check")
    if r1(fit_sc(None), verdict="fit", device={"platform_id": "other"}, meta={"stage_id": "S2"}):
        fail("cap-guards: stage child not exempt from platform check")
    if r1(fit_sc(None), verdict="fit", device={"platform_id": "other"}, strict=False):
        fail("cap-guards: non-strict run flagged platform mismatch")
    row("fit-platform-bound")
    # rule (c): scope-device-unknown
    def dev(s, **kw):
        return [m for r, m in _guard_hits(s, prd=prd, **kw) if r == "scope-device-unknown"]
    def mf(status, mem="unknown"):
        return {"facts": {"gpu": {"status": status}, "gpu_memory": {"status": mem}}}
    gsc = fit_sc("fit")
    gsc["platforms"][0]["kind"] = "dGFX"
    unk = dev(gsc, verdict="fit", mfacts=mf("unknown"))
    if not unk or "oneAPI bin dirs" not in unk[0]:
        fail("cap-guards: unknown gpu not flagged")
    if not dev(gsc, verdict="fit"):
        fail("cap-guards: absent machine-facts.json not flagged")
    if dev(gsc, verdict="fit", mfacts=mf("known", "unknown")):
        fail("cap-guards: gpu known + gpu_memory unknown flagged")
    nokind = copy.deepcopy(gsc)
    for p_ in nokind["platforms"]:
        p_.pop("kind", None)
    if dev(nokind, verdict="fit"):
        fail("cap-guards: no GPU platform kind flagged")
    if dev(gsc, verdict="fit", strict=False):
        fail("cap-guards: non-strict run evaluated scope-device-unknown")
    if dev(gsc, verdict="fit", ts="2026-01-01T00:00:00Z") or dev(gsc, verdict="fit", meta={"stage_id": "S2"}):
        fail("cap-guards: pre-cutoff / stage child not exempt from device rule")
    row("device-unknown")


def test_capability_rules() -> None:
    if _cap_hits(_full_cap_scope(), prd=_prd_with_extra()):
        fail(f"capability rules: valid full fixture flagged {_cap_hits(_full_cap_scope(), prd=_prd_with_extra())}")
    if _cap_hits(fixture()):
        fail("capability rules: legacy scope without capabilities flagged")

    def got(mut, rule, **kw):
        sc = _full_cap_scope()
        mut(sc)
        return [m for r, m in _cap_hits(sc, **kw) if r == rule]

    def ex(sc, quote=None, **kw):
        sc["capabilities"][1].update(state="excluded", **({"user_quote": quote} if quote else {}), **kw)

    # excluded-quote
    if not got(lambda s: ex(s), "scope-capability-form", prd=_prd_with_extra()):
        fail("capabilities-excluded-quote: empty quote not flagged")
    if not got(lambda s: ex(s, "no such words anywhere"), "scope-capability-quote", prd=_prd_with_extra()):
        fail("capabilities-excluded-quote: quote absent from prd not flagged")
    if got(lambda s: ex(s, "never support ZEBRA mode"), "scope-capability-quote", prd=_prd_with_extra()):
        fail("capabilities-excluded-quote: quote present in prd flagged")
    row("capabilities-excluded-quote")
    # deferred-stage
    if not got(lambda s: s["capabilities"][1].update(state="deferred", stage="S9"), "scope-capability-form"):
        fail("capabilities-deferred-stage: missing stage not flagged")
    if got(lambda s: s["capabilities"][1].update(state="deferred", stage="S2"), "scope-capability-form"):
        fail("capabilities-deferred-stage: existing stage flagged")
    row("capabilities-deferred-stage")
    # incomplete
    m = got(lambda s: s["capabilities"].remove(next(c for c in s["capabilities"] if c["id"] == "vision")),
            "scope-capability-incomplete")
    if len(m) != 1 or not m[0].startswith("vision:"):
        fail(f"capabilities-incomplete: {m}")
    row("capabilities-incomplete")
    # platform override
    ov = lambda **k: (lambda s: s["capabilities"][1].update(platform_overrides=[k]))
    if not got(ov(platform="nope", state="include"), "scope-capability-platform"):
        fail("capabilities-platform-override: undeclared platform not flagged")
    if not got(ov(platform="b580", state="excluded"), "scope-capability-platform"):
        fail("capabilities-platform-override: excluded override without quote not flagged")
    if got(ov(platform="b580", state="include"), "scope-capability-platform"):
        fail("capabilities-platform-override: valid override flagged")
    row("capabilities-platform-override")
    # roadmap order
    def swap(s):
        s["roadmap"][0]["capabilities"] = ["radix_cache"]
        s["roadmap"][1]["capabilities"] = [i for i in s["roadmap"][1]["capabilities"] if i != "radix_cache"] + ["ar_decode"]
    if not got(swap, "scope-roadmap-order"):
        fail("roadmap-order: radix_cache before ar_decode not flagged")
    row("roadmap-order")
    # roadmap platform
    if not got(lambda s: s["roadmap"][1].update(exit_criteria=["all pass"]), "scope-roadmap-platform"):
        fail("roadmap-platform: omitted platform id not flagged")
    row("roadmap-platform")
    # quote source
    q = "customer said skip it"
    prd = _prd_with_extra()
    if _cap_hits(_with(ex, q, user_quote_source="chat"), prd=prd, request="# t\n" + q + "\n") != []:
        fail("capability-quote-source: chat quote in request.md rejected")
    if not [1 for r, _ in _cap_hits(_with(ex, q, user_quote_source="chat"), prd=prd, request="# t\nnothing\n")
            if r == "scope-capability-quote"]:
        fail("capability-quote-source: chat quote in neither text accepted")
    if not [1 for r, _ in _cap_hits(_with(ex, q, user_quote_source="prd"), prd=prd, request="# t\n" + q + "\n")
            if r == "scope-capability-quote"]:
        fail("capability-quote-source: prd-source quote absent from prd.md accepted")
    row("capability-quote-source")
    test_cap_guards()
    # opt-in row (turboquant_kv): include/deferred need a found user_quote; excluded needs none
    post, pre = "2026-12-20T00:00:00Z", "2026-12-01T00:00:00Z"
    def oi(mut, ts=post, cid="turboquant_kv", prd=None, rule="scope-capability-optin"):
        sc = _full_cap_scope()
        mut(next(c for c in sc["capabilities"] if c["id"] == cid))
        # only the row under test, matched by its id prefix
        return [m for r, m in _guard_hits(sc, ts=ts, prd=prd or _prd_with_extra(), strict=False,
                                          rules=(rule,)) if m.startswith((cid + ":", cid + " "))]
    if not oi(lambda c: None):
        fail("opt-in: include without quote not flagged")
    if not oi(lambda c: c.update(state="deferred", stage="S2")):
        fail("opt-in: deferred without quote not flagged")
    if oi(lambda c: None, cid="vision"):
        fail("opt-in: vision (default capability) include without quote flagged")
    if oi(lambda c: c.update(user_quote="never support ZEBRA mode")):
        fail("opt-in: include with a quote found in prd flagged")
    if not oi(lambda c: c.update(user_quote="no such words anywhere")):
        fail("opt-in: quote not found not flagged")
    if oi(lambda c: c.update(user_quote="customer said skip it", user_quote_source="chat")):
        pass  # request.md is absent here: the chat quote cannot be found, so the finding is expected
    else:
        fail("opt-in: chat quote without request.md not flagged")
    if oi(lambda c: c.update(state="excluded")):
        fail("opt-in: excluded without quote flagged")
    if oi(lambda c: c.update(state="excluded"), rule="scope-capability-form"):
        fail("opt-in: excluded without quote flagged by the form rule")
    if not oi(lambda c: c.update(state="excluded"), cid="ar_decode", rule="scope-capability-form"):
        fail("opt-in: non-opt-in excluded without quote not flagged by the form rule")
    if oi(lambda c: None, ts=pre):
        fail("opt-in: pre-cutoff task not exempt")
    if oi(lambda c: None, cid="ar_decode"):
        fail("opt-in: non-opt-in row flagged")
    row("capability-optin")
    # spec method (mtp_spec row): one graph method; not mtp needs a quote or a reason
    def sm(mut, ts=post):
        return oi(mut, ts=ts, cid="mtp_spec", rule="scope-spec-method")
    if not sm(lambda c: c.pop("method")):
        fail("spec-method: include without method not flagged")
    if not sm(lambda c: c.update(method="foo")):
        fail("spec-method: unknown method not flagged")
    if sm(lambda c: c.update(method="mtp")):
        fail("spec-method: mtp flagged")
    if not sm(lambda c: c.update(method="dflash")):
        fail("spec-method: dflash without quote or reason not flagged")
    if sm(lambda c: c.update(method="dflash", method_reason="draft model shipped")):
        fail("spec-method: dflash with method_reason flagged")
    if sm(lambda c: c.update(method="dflash", user_quote="never support ZEBRA mode")):
        fail("spec-method: dflash with a found user_quote flagged")
    if not sm(lambda c: (c.pop("method"), c.update(state="deferred", stage="S2"))):
        fail("spec-method: deferred without method not flagged")
    if sm(lambda c: (c.pop("method"), c.update(state="n/a"))):
        fail("spec-method: n/a without method flagged")
    if sm(lambda c: c.pop("method"), ts=pre):
        fail("spec-method: pre-cutoff task not exempt")
    row("spec-method")
    # perf_session flip (U-WP29b)
    def pf(cid, prd=None, **kw):
        sc = _full_cap_scope()
        next(c for c in sc["capabilities"] if c["id"] == cid).update(kw)
        with tempfile.TemporaryDirectory() as d:
            t = make_task(Path(d), sc, prd=prd)
            return [r for r, _ in sv.validate(t) if r in ("scope-perf-skip-noquote", "scope-capability-quote")]
    if pf("radix_cache", perf_session="skipped") != ["scope-perf-skip-noquote"]:
        fail("perf-skip: skipped over required default without quote not flagged")
    if pf("radix_cache", prd=_prd_with_extra(), perf_session="skipped", perf_session_quote="never support ZEBRA mode"):
        fail("perf-skip: quote present in prd flagged")
    if pf("radix_cache", prd=_prd_with_extra(), perf_session="skipped", perf_session_quote="no such words") != ["scope-capability-quote"]:
        fail("perf-skip: quote absent from prd not flagged scope-capability-quote")
    if pf("thinking", perf_session="skipped") or pf("thinking", perf_session="required") or pf("radix_cache", perf_session="required"):
        fail("perf-skip: default-skipped row or flip to required flagged")
    row("perf-skip-noquote")


def _with(ex, q, **kw) -> dict:
    sc = _full_cap_scope()
    ex(sc, q, **kw)
    return sc


def _score(v=1) -> dict:
    from capabilities import SCORE_ROWS
    return {"rows": [{"row": n, "engine": v, "kernel": v} for n in SCORE_ROWS]}


def _path_scope() -> dict:
    sc = fixture()
    sc["feature_modules"] = ["engine", "kernel"]
    sc["roadmap"] = [
        {"id": "S1", "title": "ar", "depends_on": [], "exit_criteria": ["x"], "capabilities": [],
         "path": "ar", "path_parts": ["ar"], "score": _score()},
        {"id": "S2", "title": "spec", "depends_on": ["S1"], "exit_criteria": ["x"], "capabilities": [],
         "path": "spec_solo", "path_parts": ["spec_solo"], "score": _score()},
        {"id": "S3", "title": "batch", "depends_on": ["S2"], "exit_criteria": ["x"], "capabilities": [],
         "path": "batch", "path_parts": ["cb_ar", "cb_spec"], "score": _score()}]
    return sc


def _path_hits(sc: dict, ts="2026-11-03T00:00:00Z", meta=None, validate=False) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc)
        m = {"task_type": "feature-enable"} if meta is None else meta
        (t / "task.json").write_text(json.dumps({"createdTs": ts, "meta": m}), encoding="utf-8")
        got = sv.validate(t) if validate else sv.path_findings(sc, t)
        return [r for r, _ in got if r.startswith("scope-path-")]


def test_path_rules() -> None:
    def case(name, mut, want, **kw):
        sc = _path_scope()
        mut(sc)
        hits = _path_hits(sc, **kw)
        if want is None and hits:
            fail(f"path-rules {name}: expected clean, got {hits}")
        if want is not None and want not in hits:
            fail(f"path-rules {name}: expected {want}, got {hits}")

    def drop_spec(sc):
        sc["roadmap"].pop(1)
        sc["roadmap"][1]["depends_on"] = ["S1"]
        sc["paths_dropped"] = [{"path": "spec_solo", "reason": "model has no draft"}]

    def swap(sc):
        r = sc["roadmap"]
        r[1], r[2] = r[2], r[1]

    def cap_case(placed):
        def mut(sc):
            sc["capabilities"] = [{"id": "ar_decode", "state": "include", "evidence": "e"}]
            if placed:
                sc["roadmap"][0]["capabilities"] = ["ar_decode"]
        return mut

    case("valid", lambda sc: None, None)
    case("dropped", drop_spec, None)
    case("no-path", lambda sc: sc["roadmap"][1].pop("path"), "scope-path-cover")
    case("path-twice", lambda sc: sc["roadmap"][1].update(path="ar", path_parts=["ar"]), "scope-path-cover")
    case("missing-path", lambda sc: sc["roadmap"].pop(2), "scope-path-cover")
    case("batch-before-ar", swap, "scope-path-order")
    case("wrong-depends", lambda sc: sc["roadmap"][2].update(depends_on=["S1"]), "scope-path-order")
    case("bad-part", lambda sc: sc["roadmap"][0].update(path_parts=["cb_ar"]), "scope-path-form")
    case("score-7", lambda sc: sc["roadmap"][0]["score"]["rows"].pop(), "scope-path-form")
    case("score-neg", lambda sc: sc["roadmap"][0]["score"]["rows"][0].update(engine=-1), "scope-path-form")
    case("score-bool", lambda sc: sc["roadmap"][0]["score"]["rows"][0].update(kernel=True), "scope-path-form")
    case("empty-reason", lambda sc: (drop_spec(sc), sc["paths_dropped"][0].update(reason=" ")), "scope-path-form")
    case("no-modules", lambda sc: sc.pop("feature_modules"), "scope-path-form")
    case("empty-modules", lambda sc: sc.update(feature_modules=[]), "scope-path-form")
    case("dup-modules", lambda sc: sc.update(feature_modules=["a", "a"]), "scope-path-form")
    case("cap-unplaced", cap_case(False), "scope-path-cover")
    case("cap-placed", cap_case(True), None)
    case("no-roadmap", lambda sc: sc.pop("roadmap"), "scope-path-cover")
    case("child", lambda sc: sc.pop("roadmap"), None, meta={"task_type": "feature-enable", "stage_id": "S1"})
    case("pre-cutoff", lambda sc: None, None, ts="2026-10-01T00:00:00Z",
         meta={"task_type": "feature-enable"})
    sc = _path_scope()
    sc["roadmap"] = [{"id": "S1", "title": "layer", "depends_on": [], "exit_criteria": ["x"], "capabilities": []}]
    if _path_hits(sc, ts="2026-10-01T00:00:00Z"):
        fail("path-rules: pre-cutoff FE layer roadmap flagged")
    if _path_hits(sc, meta={"task_type": "model-enable"}) :
        fail("path-rules: model-enable layer roadmap flagged")
    sc = fixture()
    sc.pop("roadmap", None)
    if "scope-path-cover" not in _path_hits(sc, validate=True):
        fail("path-rules: validate() on FE scope without roadmap lacks scope-path-cover")
    row("path-rules")


def _path_rule_hits(sc: dict, rule: str, ts: str, prd: str | None = None) -> list[str]:
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc)
        if prd is not None:
            (t / "prd.md").write_text(prd, encoding="utf-8")
        (t / "task.json").write_text(json.dumps({"createdTs": ts, "meta": {"task_type": "feature-enable"}}), encoding="utf-8")
        return [r for r, _ in sv.path_findings(sc, t) if r == rule]


def test_path_perf_skip_quote() -> None:
    rule, ts = "scope-path-perf-skip-noquote", "2026-11-03T00:00:00Z"
    quote = "no perf session for the spec path"

    def hits(**kw) -> list[str]:
        sc = _path_scope()
        sc["roadmap"][1].update(kw)
        return _path_rule_hits(sc, rule, ts, prd="# prd\n" + quote + "\n")
    if not hits(perf_session="skipped"):
        fail("path-perf-skip: skipped stage without a quote not flagged")
    if not hits(perf_session="skipped", perf_session_quote="words that are not in the prd"):
        fail("path-perf-skip: quote absent from prd not flagged under the path rule id")
    if hits(perf_session="skipped", perf_session_quote=quote):
        fail("path-perf-skip: quote in prd flagged")
    if hits(perf_session="required") or hits():
        fail("path-perf-skip: non-skipped stage flagged")
    sc = _path_scope()
    sc["roadmap"][1].update(perf_session="skipped", perf_session_quote="not in prd")
    with tempfile.TemporaryDirectory() as d:
        t = make_task(Path(d), sc)
        (t / "task.json").write_text(json.dumps({"createdTs": ts, "meta": {"task_type": "feature-enable"}}), encoding="utf-8")
        if "scope-capability-quote" in [r for r, _ in sv.path_findings(sc, t)]:
            fail("path-perf-skip: path quote reported under the capability rule id")
    row("path-perf-skip-quote")


def test_path_drop_evidence() -> None:
    rule, late = "scope-path-drop-evidence", "2026-12-31T00:00:00Z"
    real = "laiath/crates/laiath-api/build.rs"
    n = len((sv.REPO_ROOT / real).read_text(encoding="utf-8", errors="replace").splitlines())

    def drop_spec(reason):
        sc = _path_scope()
        sc["roadmap"].pop(1)
        sc["roadmap"][1]["depends_on"] = ["S1"]
        sc["paths_dropped"] = [{"path": "spec_solo", "reason": reason}]
        return sc

    def hits(sc, ts=late) -> list[str]:
        return _path_rule_hits(sc, rule, ts)
    for name, reason in (("form", "x.md:1"), ("missing", "laiath/crates/none/zz.rs:1"),
                         ("beyond", f"{real}:{n + 1}"), ("zero", f"{real}:0")):
        if not hits(drop_spec(reason)):
            fail(f"path-drop-evidence: {name} anchor not flagged")
    if hits(drop_spec(f"entry hangs off {real}:{n}")) or hits(drop_spec(f"{real}:1")):
        fail("path-drop-evidence: existing file with a valid line flagged")
    if hits(drop_spec("x.md:1"), ts="2026-10-01T00:00:00Z"):
        fail("path-drop-evidence: pre-cutoff task flagged")

    def batch(parts_dropped=None):
        sc = _path_scope()
        sc["roadmap"][2]["path_parts"] = ["cb_spec"]
        if parts_dropped is not None:
            sc["roadmap"][2]["parts_dropped"] = parts_dropped
        return sc
    if not hits(batch()):
        fail("path-drop-evidence: cb_spec-only batch without parts_dropped not flagged")
    if not hits(batch([{"part": "cb_ar", "reason": "x.md:1"}])):
        fail("path-drop-evidence: unanchored parts_dropped not flagged")
    if hits(batch([{"part": "cb_ar", "reason": f"{real}:1"}])):
        fail("path-drop-evidence: anchored parts_dropped flagged")
    if hits(batch(), ts="2026-10-01T00:00:00Z"):
        fail("path-drop-evidence: pre-cutoff batch drop flagged")
    sc = batch([{"part": "cb_spec", "reason": f"{real}:1"}])  # part is in path_parts: form finding
    if not _path_rule_hits(sc, "scope-path-form", late):
        fail("path-drop-evidence: parts_dropped part inside path_parts not a form finding")
    row("path-drop-evidence")


def test_guards_chapter_rules_removed() -> None:
    src = Path(sv.__file__).read_text(encoding="utf-8")
    for tok in ("scope-guard-", "_guard_findings", "GUARDS_SINCE"):
        if re.search(r"(?<![A-Z_])" + re.escape(tok), src):  # CAP_GUARDS_SINCE (cap guards) is not the removed GUARDS_SINCE
            fail(f"scope_validate.py still mentions {tok}")
    if any(k.startswith("scope-guard-") for k in sv.RULES):
        fail("a scope-guard-* rule is still registered")
    if "guards" in sv.SCHEMA.get("properties", {}):
        fail("schema still has a guards property")
    row("guards-chapter-rules-removed")


def test_no_scope_json_carries_guards_chapter() -> None:
    root = Path(__file__).resolve().parents[3]
    out = subprocess.run(["git", "ls-files", ".laiath/tasks/*/scope/scope.json"], cwd=root,
                         capture_output=True, text=True, check=True).stdout.split()
    for f in out:
        data = json.loads((root / f).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "guards" in data:
            fail(f"{f} carries a top-level guards chapter")
    row("no-scope-json-carries-guards-chapter")



def test_deferred_capability_row_with_included_component() -> None:
    """scope.md deferred placement: a later-stage item is a capability row `deferred` with its stage while its component
    stays `include`; the whole validator adds no finding for it (no conclusions.deferred item is needed)."""
    def rules(sc: dict) -> list:
        with tempfile.TemporaryDirectory() as d:
            t = make_task(Path(d), sc, prd=_prd_with_extra())
            return sorted(r for r, _ in sv.validate(t))
    base = rules(_full_cap_scope())
    sc = _full_cap_scope()
    if any(c.get("decision") != "include" for c in sc["components"]):
        fail("deferred-placement: fixture components are not all include")
    sc["capabilities"][1].update(state="deferred", stage="S2")
    if rules(sc) != base:
        fail(f"deferred-placement: include component + deferred capability row adds findings {rules(sc)} vs {base}")
    # control: the same item expressed as a deferred COMPONENT needs a conclusions.deferred item
    sc2 = _full_cap_scope()
    sc2["components"][0]["decision"] = "deferred"
    if "scope-deferred-form" not in rules(sc2):
        fail("deferred-placement: a deferred component without a conclusions item is not flagged (control)")
    # a deferred row naming a stage the roadmap lacks is the failure the placement rule must not hide
    sc3 = _full_cap_scope()
    sc3["capabilities"][1].update(state="deferred", stage="S9")
    if "scope-capability-form" not in rules(sc3):
        fail("deferred-placement: deferred row with a stage missing from the roadmap not flagged")
    row("deferred-placement")


def main() -> None:
    suites = sys.argv[1:] or ["core"]
    if "gguf" in suites:
        test_gguf()
    if "core" in suites:
        test_r17_fixture_valid()
        test_line_unaccounted()
        test_quote_mismatch()
        test_stale_prd()
        test_ref_research_unsupported()
        test_request_source()
        test_ref_searched()
        test_registry_empty()
        test_pin_isolated()
        test_dependency_self()
        test_malformed_no_crash()
        test_request_source_title()
        test_title_rules()
        test_dependency_rules()
        test_gate()
        test_schema_reject()
        test_mark_mode()
        test_engine_unregistered()
        test_ref_unknown()
        test_kind_mismatch()
        test_landed()
        test_landed_legacy()
        test_ref_sha()
        test_dims_retired()
        test_engine_refs_v2()
        test_landed_property()
        test_conclusions_matrix()
        test_deferred_form()
        test_gate_route()
        test_plan_decision_form()
        test_not_done_dependency()
        test_not_done_quote()
        test_v1_legacy()
        test_i1490_v2()
        test_v1_new()
        test_seal()
        test_deferred_fixture()
        test_capabilities_schema()
        test_platform_os_exec_target()
        test_capabilities_subject()
        test_capability_rules()
        test_deferred_capability_row_with_included_component()
        test_path_rules()
        test_path_perf_skip_quote()
        test_path_drop_evidence()
        test_guards_chapter_rules_removed()
        test_no_scope_json_carries_guards_chapter()
    print("SUITE scope_validate OK")
    print("ALL SUITES OK: " + " ".join(suites))


if __name__ == "__main__":
    main()
