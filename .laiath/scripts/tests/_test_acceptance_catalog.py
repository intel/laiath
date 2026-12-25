#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""U-WP20 rows: acceptance_catalog select / feature_entry, user_tests rules, slug drift against S-591 sec.3."""
import csv
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, SCRIPTS_DIR)
REPO = Path(__file__).resolve().parents[3]
import acceptance_catalog as ac  # noqa: E402
import scope_validate as sv  # noqa: E402

R17 = Path(SCRIPTS_DIR) / "tests" / "fixtures" / "scope" / "r17"


def fail(msg):
    print("FAIL: " + msg)
    sys.exit(1)


def row(name):
    print("U-WP20 %s ok" % name)


def table_slugs():
    vt = REPO / ".claude" / "commands" / "laiath" / "validation-testset.md"
    refs = sorted((vt.parent / "references").glob("validation-testset-*.md"))
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in [vt, *refs])
    sec = text.split("| Pool | Enumerate | Stage slug | Run via |", 1)[1].split("\n\n", 1)[0]
    slugs = []
    for line in sec.splitlines()[2:]:
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(cells) >= 3:
            for slug in re.findall(r"`([^`]+)`", cells[2]):
                m = re.search(r"\{([^}]*)\}", slug)
                if m:
                    slugs += [slug[:m.start()] + x + slug[m.end():] for x in m.group(1).split(",")]
                else:
                    slugs.append(slug)
    return slugs


def make_task(tmp, scope_extra, ttype=None):
    d = Path(tmp)
    prd = (R17 / "prd.md").read_bytes()
    (d / "prd.md").write_bytes(prd)
    (d / "scope").mkdir(exist_ok=True)
    sc = json.loads((R17 / "scope.json").read_text(encoding="utf-8"))
    sc.update(prd_sha256=hashlib.sha256(prd).hexdigest(), gguf_analysis="none")
    sc.update(scope_extra)
    (d / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
    (d / "scope" / "request.md").write_text("User said: use my tests.\n", encoding="utf-8")
    if ttype:
        (d / "task.json").write_text(json.dumps({"meta": {"task_type": ttype}}), encoding="utf-8")
    return d


def rules(d):
    return [f[0] for f in sv.validate(str(d), gate=False, headless=False)]


def test_select_feature():
    cat = ac.load_catalog()
    if len(cat) < 12:
        fail("catalog has %d entries" % len(cat))
    me = sorted(e["id"] for e in ac.select("model-enable", ["tool_calling"], []))
    fe = sorted(e["id"] for e in ac.select("feature-enable", ["tool_calling"], []))
    if me == fe:
        fail("selection independent of type")
    if sorted(e["id"] for e in ac.select("model-enable", ["thinking"], [])) == me:
        fail("selection independent of caps")
    if "perf-linux" in me or "perf-linux" not in [e["id"] for e in ac.select("model-enable", [], [{"os": "linux"}])]:
        fail("selection independent of platforms")
    ov = ac.select("feature-enable", [], [], user_tests={"mode": "override", "entries": [{"id": "x", "kind": "quality"}]})
    if [e["id"] for e in ov] != ["x"]:
        fail("override did not replace built-ins")
    ex = ac.select("feature-enable", [], [], user_tests={"mode": "extend", "entries": [{"id": "x", "kind": "quality"}]})
    if "x" not in [e["id"] for e in ex] or len(ex) <= 1:
        fail("extend did not append")
    for m in ("tok_s_decode", "peak_mem_gb"):
        e = ac.feature_entry({"metric": m, "expected": "v", "doc": "d.md"})
        if e["kind"] != "feature" or m not in json.dumps(e):
            fail("feature_entry %s" % m)
    row("select; feature_entry per metric")


def test_parts():
    def ids(t, parts):
        return {e["id"]: e for e in ac.select(t, [], [], parts=parts)}
    cs = ids("feature-enable", ["cb_spec"])
    if "fe-path-cb-spec" not in cs or "fe-path-registry" not in cs or "fe-path-ar" in cs:
        fail("cb_spec parts filter")
    rule = cs["fe-path-cb-spec"]["rule"]
    if not all(k in rule for k in ("rollback", "FA token cap", "R2R")):
        fail("cb_spec rule text")
    if "draft weights" not in ids("feature-enable", ["spec_solo"])["fe-path-spec-solo"]["rule"]:
        fail("spec_solo rule text")
    if any(i.startswith("fe-path-") for i in ids("feature-enable", None)):
        fail("parts=None selected a path entry")
    if any(i.startswith("fe-path-") for i in ids("model-enable", ["cb_spec"])):
        fail("model-enable selected a path entry")
    want = {"spec_solo": {"fe-path-spec-solo-speedup"}, "cb_ar": {"fe-path-cb-scaling"},
            "cb_spec": {"fe-path-cb-scaling", "fe-path-cb-spec-fused-verify"}}
    for part, w in want.items():
        got = {i: e for i, e in ids("feature-enable", [part]).items() if e.get("basis") == "ratio"}
        if set(got) != w or any(e["kind"] != "perf" for e in got.values()):
            fail("ratio entries for %s: %s" % (part, sorted(got)))
    row("parts filter; ratio perf entries")


def test_pr_review():
    got = {e["id"] for e in ac.select("pr-review", [], [], parts=["cb_spec"])}
    for want in ("fe-path-cb-spec", "pr-regress-parity", "pr-regress-perf", "unit-t1", "gpu-smoke", "api-test"):
        if want not in got:
            fail("pr-review cb_spec selection lacks %s: %s" % (want, sorted(got)))
    if got & {"fe-path-ar", "fe-path-spec-solo", "fe-path-cb-ar", "perf-sweep"}:
        fail("pr-review cb_spec selected other parts or the ME/FE perf entry: %s" % sorted(got))
    if "pr-claim-perf" in got or "pr-claim-perf" not in {
            e["id"] for e in ac.select("pr-review", ["perf"], [], parts=["ar"])}:
        fail("pr-claim-perf is not gated on the perf cap")
    fe = {e["id"] for e in ac.select("feature-enable", [], [], parts=["cb_spec"])}
    if any(i.startswith("pr-") for i in fe):
        fail("FE selection picked a pr-review entry: %s" % sorted(fe))
    pool = {e["id"]: e["pool"] for e in ac.load_catalog()}
    if (pool["pr-regress-parity"], pool["pr-regress-perf"], pool["pr-claim-perf"]) != (
            "catalog/none", "suite/perf", "suite/perf"):
        fail("pr-review pools")
    row("pr-review selection; FE selection unchanged")


def test_waive():
    q = {"id": "e", "kind": "e2e", "pool": "catalog/none"}
    with tempfile.TemporaryDirectory() as t:
        if "scope-acceptance-missing" not in rules(make_task(t, {"user_tests": {"mode": "extend", "entries": [q]}})):
            fail("d55 not rejected")
    with tempfile.TemporaryDirectory() as t:
        ut = {"mode": "extend", "entries": [q], "waive": [{"kind": "perf", "reason": "r"}]}
        if "scope-acceptance-waive-noquote" not in rules(make_task(t, {"user_tests": ut})):
            fail("waive without quote accepted")
    with tempfile.TemporaryDirectory() as t:
        ut = {"mode": "extend", "entries": [q], "waive": [{"kind": "perf", "reason": "r", "user_quote": "use my tests"}]}
        r = rules(make_task(t, {"user_tests": ut}))
        if "scope-acceptance-waive-noquote" in r or "scope-acceptance-missing" in r:
            fail("valid waive rejected: %s" % r)
    with tempfile.TemporaryDirectory() as t:
        r = rules(make_task(t, {"user_tests": {"mode": "extend", "entries": [q]}}, ttype="debug"))
        if "scope-acceptance-missing" in r:
            fail("light task checked")
    with tempfile.TemporaryDirectory() as t:
        if any(x.startswith("scope-acceptance") for x in rules(make_task(t, {}))):
            fail("legacy scope without user_tests flagged")
    row("waive without quote rejected; legacy scope valid")


def test_slugs():
    pats = []
    for s in table_slugs():
        pats.append(re.compile(re.sub(r"\\<[^>]*\\>", "[^/]+", re.escape(s))))
    pools = [e["pool"] for e in ac.load_catalog()]
    for p in pools:
        if not any(r.fullmatch(p) for r in pats):
            fail("catalog pool %s not in S-591 sec.3" % p)
    for s, r in zip(table_slugs(), pats):
        if not any(r.fullmatch(p) for p in pools):
            fail("S-591 slug %s has no catalog entry" % s)
    row("catalog slugs equal S-591 sec.3 table")

L1_FEATURES = ["thinking", "chat_template", "tokenizer", "eos_stop", "streaming", "tool_call", "ar_vs_hf", "smoke", "longbench"]
KNOWN_INVARIANTS = {"T1", "T2", "T3", "R1", "R2", "TH1", "S1", "S2", "S3", "P1", "P2", "P3", "P4", "P5", "D1", "F1", "ST1",
                    "N1", "MR", "SM1", "LB1", "RF1", "RF2", "RF3"}


def by_id(cat, i):
    for e in cat:
        if e["id"] == i:
            return e
    fail("catalog entry %s missing" % i)


def cli(*args):
    return subprocess.run([sys.executable, str(Path(SCRIPTS_DIR) / "acceptance_catalog.py"), *args],
                          capture_output=True, text=True, timeout=60, cwd=str(REPO))


def test_select_level_filter():
    cat = ac.load_catalog()
    for lv in (1, 2):
        got = [e["id"] for e in ac.select(None, [], [{"os": "linux"}], level=lv)]
        want = [e["id"] for e in ac.select(None, [], [{"os": "linux"}]) if e.get("level") == lv]
        if got != want or not got:
            fail("select(level=%d) = %s want %s" % (lv, got, want))
    if any(e.get("level") != 1 for e in ac.select("model-enable", ["thinking"], [], level=1)):
        fail("level=1 returned a non-level-1 entry")
    syn = [{"id": "a", "level": 1}, {"id": "b", "level": 2}, {"id": "c"}]
    if [e["id"] for e in ac.select(None, [], [], catalog=syn, level=1)] != ["a"]:
        fail("synthetic level filter")
    if [e["id"] for e in ac.select(None, [], [], catalog=syn)] != ["a", "b", "c"]:
        fail("level=None filtered")
    if not cat:
        fail("empty catalog")
    row("select level filter")


def test_level1_features_complete():
    cat = ac.load_catalog()
    for f in L1_FEATURES:
        es = [e for e in cat if e.get("level") == 1 and e.get("feature") == f]
        if not es:
            fail("no level-1 entry for feature %s" % f)
        for e in es:
            if e.get("design") != ".laiath/acceptance/%s.md" % f:
                fail("%s design %r" % (e["id"], e.get("design")))
    for e in cat:
        if e.get("level") in (1, 2):
            inv = e.get("invariants") or []
            if not inv or not set(inv) <= KNOWN_INVARIANTS:
                fail("%s invariants %s not known" % (e["id"], inv))
            if e["level"] == 1 and not re.search(r"output|compar|equal|inspect", e.get("rule", ""), re.I):
                fail("%s rule names no output inspection" % e["id"])
            if re.fullmatch(r"(?i)\s*(http\s*)?(status|200)[^a-z]*", e.get("rule", "")):
                fail("%s rule is HTTP status alone" % e["id"])
    perf = by_id(cat, "perf-sweep")
    ev = " ".join(perf.get("evidence") or [])
    if not all(k in ev for k in ("RF1", "RF2", "RF3")) or "equal to 0" not in ev:
        fail("perf evidence lacks RF1/RF2/RF3 fallback 0")
    row("level-1 features complete; invariants known")


def _ids(t, caps, plats=None, **kw):
    return [e["id"] for e in ac.select(t, caps, plats if plats is not None else [{"os": "linux"}], **kw)]


def test_bfcl_never_selected():
    cat = ac.load_catalog()
    b = by_id(cat, "bfcl")
    if b.get("optional") is not True or b.get("level") == 1 or b.get("pool") != "bfcl/<category>":
        fail("bfcl entry shape: %s" % b)
    for t in (None, "model-enable", "feature-enable", "pr-review"):
        for plats in ([], [{"os": "linux"}]):
            if "bfcl" in _ids(t, ["tool_calling"], plats):
                fail("bfcl selected for %s %s" % (t, plats))
    out = ac.checklist("feature-enable", ["tool_calling"], [{"os": "linux"}])
    if "opt-in (never auto-selected): bfcl" not in out.splitlines()[-1] or "- bfcl " in out:
        fail("checklist opt-in line: %s" % out.splitlines()[-1])
    ut = {"mode": "extend", "entries": [dict(b)]}
    if _ids("feature-enable", ["tool_calling"], user_tests=ut).count("bfcl") != 1:
        fail("user_tests extend copy of bfcl not returned exactly once")
    row("bfcl never auto-selected; user_tests opt-in kept")


_FIX_HEAD = "id,tier,suite,feature,quant,test_name\n"
_FIX_ROWS = [
    "a,e2e,Nightly,M3-batching;M2-cache-l2;M5-spec-decode,P7,test_wl_07[a]",
    "b,e2e,none,M2-cache-l2,Q-QWEN38,test_wl_07_qwen38[b]",
    "c,e2e,Nightly,M5-spec-decode;VIT,,test_wl_13[c]",
    "d,e2e,none,-,,test_untagged_none",
    "e,e2e,CI;API,tool_call,,test_tool_call_ci",
    "f,e2e,none,M5-spec-decode,,test_none_m5",
]


def _fixture_csv(tmp):
    p = Path(tmp) / "rows.csv"
    p.write_text(_FIX_HEAD + "\n".join(_FIX_ROWS) + "\n", encoding="utf-8")
    return str(p)


def test_feature_select():
    L = [{"os": "linux"}]
    got = _ids("feature-enable", ["tool_calling"])
    want = ["perf-sweep", "perf-linux", "unit-t1", "gpu-smoke", "api-test", "l1-eos-stop", "l1-streaming", "l1-tool-call"]
    if got != want:
        fail("gemma4 tool_calling FE selection %s" % got)
    for caps in ([], ["mtp_spec"], ["radix_cache", "tool_calling"], ["ar_decode", "tool_calling"]):
        g = _ids("feature-enable", caps)
        if "linux-e2e" not in g:
            fail("linux-e2e dropped for caps %s: %s" % (caps, g))
    if "unscheduled" in _ids("feature-enable", ["long_context"]):
        fail("HG-005 regression: unscheduled selected for long_context (only perf-sweep rows matched)")
    if ("unscheduled" not in _ids("feature-enable", [])
            or "unscheduled" not in _ids("feature-enable", ["thinking"])):
        fail("HG-005: unscheduled dropped for empty / thinking caps")
    me = _ids("model-enable", ["tool_calling"])
    for i in ("gpu-smoke", "linux-e2e"):
        if i not in me:
            fail("model-enable lost %s: %s" % (i, me))
    base = [e for e in ac.select("model-enable", ["tool_calling"], L, catalog=[
        x for x in ac.load_catalog() if not x.get("optional")])]
    if me != [e["id"] for e in base]:
        fail("model-enable differs from the unfiltered selection")
    with tempfile.TemporaryDirectory() as t:
        csvp = _fixture_csv(t)
        fe = _ids("feature-enable", ["tool_calling"], csv_path=csvp)
        if "unscheduled" in fe or "gpu-smoke" not in fe:
            fail("fixture tool_calling: %s" % fe)
        fe = _ids("feature-enable", ["mtp_spec"], csv_path=csvp)
        if "unscheduled" not in fe or "gpu-smoke" in fe:
            fail("fixture mtp_spec: %s" % fe)
    row("feature select: gemma4 stage, caps arms, model-enable arm, fixture csv")


def test_pool_rows():
    cat = ac.load_catalog()
    uns, gs = by_id(cat, "unscheduled"), by_id(cat, "gpu-smoke")
    with tempfile.TemporaryDirectory() as t:
        csvp = _fixture_csv(t)
        names = lambda rs: [r["test_name"] for r in rs]
        got = names(ac.pool_rows(uns, ["mtp_spec"], "feature-enable", csvp))
        if got != ["test_untagged_none", "test_none_m5"] or "test_wl_07[a]" in got:
            fail("unscheduled mtp_spec rows %s" % got)
        if names(ac.pool_rows(gs, ["tool_calling"], "feature-enable", csvp)) != ["test_tool_call_ci"]:
            fail("gpu-smoke tool_calling rows")
        allnone = ["test_wl_07_qwen38[b]", "test_untagged_none", "test_none_m5"]
        if (names(ac.pool_rows(uns, [], "feature-enable", csvp)) != allnone
                or names(ac.pool_rows(uns, ["mtp_spec"], "model-enable", csvp)) != allnone):
            fail("no-filter pool rows")
        if ac.pool_rows(by_id(cat, "perf-sweep"), [], None, csvp):
            fail("entry without a rows selector returned rows")
        r = cli("rows", "--entry", "unscheduled", "--type", "feature-enable", "--caps", "mtp_spec", "--csv", csvp)
        if r.returncode != 0 or "d\t-\t-" not in r.stdout:
            fail("rows cli empty-quant row: %r %s" % (r.stdout, r.stderr))
    # HG-005: a perf-sweep driver row never carries suite none (it would land in the unscheduled quality pool)
    ps = "workloads/tests_e2e/test_perf_sweep.py"
    with open(ac.ROWS_CSV, encoding="utf-8", newline="") as fh:
        real = list(csv.DictReader(fh))
    bad = [r["id"] for r in real if r.get("file") == ps
           and "none" in [x.strip() for x in (r.get("suite") or "").split(";")]]
    if bad:
        fail("HG-005: perf-sweep rows with suite none land in the unscheduled quality pool; label them Perf: %s" % bad)
    for i in ("e2e/test_perf_sweep.py::test_perf_sweep_qwen38[32k]",
              "e2e/test_perf_sweep.py::test_perf_sweep_bonsai27b_ar[4k]",
              "e2e/test_perf_sweep.py::test_perf_sweep_bonsai27b_ar[8k]"):
        suites = [x.strip() for r in real if r.get("id") == i for x in (r.get("suite") or "").split(";")]
        if "Perf" not in suites:
            fail("HG-005: %s lacks suite Perf: %s" % (i, suites))
    r = cli("rows", "--entry", "unscheduled", "--type", "feature-enable", "--caps", "thinking")
    firsts = [x.split("\t")[0] for x in r.stdout.splitlines()]
    if (r.returncode != 0
            or "e2e/test_chat_template_minijinja.py::test_omitted_thinking_defers_to_template_default" not in firsts
            or "test_perf_sweep_" in r.stdout):
        fail("rows cli real csv thinking: %r" % r.stdout)
    r = cli("rows", "--entry", "unscheduled", "--type", "feature-enable", "--caps", "radix_cache")
    if "test_perf_sweep_" in r.stdout:
        fail("HG-005 rows cli radix_cache lists perf-sweep rows: %r" % r.stdout)
    both = ["linux-e2e-wl07\tM3-batching;M2-cache-l2;M5-spec-decode\tQ4_K_M-RADIX-MTP-CONCURRENT",
            "linux-e2e-wl13\tVIT;M2-cache-l2;M5-spec-decode\tQ4_K_M-RADIX-MTP-VIT"]
    r = cli("rows", "--entry", "linux-e2e", "--type", "feature-enable", "--caps", "mtp_spec")
    if r.returncode != 0 or r.stdout.splitlines() != both:
        fail("rows cli linux-e2e feature-enable: %r %r" % (r.stdout, r.stderr))
    r = cli("rows", "--entry", "linux-e2e", "--type", "model-enable", "--caps", "ar_decode")
    if r.returncode != 0 or r.stdout.splitlines() != both:
        fail("rows cli linux-e2e model-enable without --prior-caps: %r %r" % (r.stdout, r.stderr))
    r = cli("rows", "--entry", "replay", "--caps", "mtp_spec")
    if r.returncode != 0 or r.stdout or "no in-repo rows selector" not in r.stderr:
        fail("rows cli selector-less entry: %r %r" % (r.stdout, r.stderr))
    if cli("rows", "--entry", "nope").returncode != 2:
        fail("unknown entry exit code")
    row("pool rows; rows cli")


def _fix_catalog():
    rows = lambda **k: {"tier": "e2e", **k}
    return [
        {"id": "onlyb", "rows": rows(quant="QWEN38")},
        {"id": "mixed", "rows": rows(suite="none")},
        {"id": "tagged", "rows": rows(suite="Nightly")},
        {"id": "feat", "applies_to": {"features": ["M5-spec-decode", "VIT"]}},
        {"id": "plain"},
        {"id": "empty", "rows": {"tier": "no-such-tier"}},
    ]


def test_inline_rows():
    inl = [{"id": "x1", "feature": "VIT", "quant": "q"}, {"id": "x2"}, "junk"]
    e = {"id": "i", "rows": {"inline": inl, "tier": "unit", "suite": "Nope"}}
    got = ac._selector_rows(e)
    if got != inl[:2] or got[0] is inl[0]:
        fail("inline rows not returned as copies, tier/suite not ignored: %s" % got)
    if [r["id"] for r in ac.pool_rows(e, ["vision"], "feature-enable")] != ["x1", "x2"]:
        fail("inline rows through pool_rows")
    row("inline rows selector")


def test_epic_cumulative():
    L = [{"os": "linux"}]
    cat = _fix_catalog()
    with tempfile.TemporaryDirectory() as t:
        csvp = _fixture_csv(t)
        sel = lambda caps, prior, later=None: [e["id"] for e in ac.select(
            "model-enable", caps, L, catalog=cat, csv_path=csvp, prior_caps=prior, later_caps=later)]
        # enabled {M5}: subset rule (not intersect); mixed keeps via its untagged row
        if sel(["mtp_spec"], []) != ["mixed", "plain", "empty"]:
            fail("epic stage M5 only: %s" % sel(["mtp_spec"], []))
        # enabled {M5, VIT}: tagged keeps row c only, feat keeps
        if sel(["vision"], ["mtp_spec"]) != ["mixed", "tagged", "feat", "plain", "empty"]:
            fail("epic stage M5+VIT: %s" % sel(["vision"], ["mtp_spec"]))
        tagged = cat[2]
        if [r["id"] for r in ac.pool_rows(tagged, ["vision"], "model-enable", csvp, ["mtp_spec"])] != ["c"]:
            fail("pool_rows subset rule")
        if [r["id"] for r in ac.pool_rows(tagged, ["mtp_spec"], "feature-enable", csvp, ["vision"])] != ["a", "c"]:
            fail("feature-enable must ignore prior_caps (intersect rule)")
        # enabled {M5, VIT, M1, M2}: onlyb enters
        if "onlyb" not in sel(["radix_cache"], ["mtp_spec", "vision"]):
            fail("onlyb after M2")
        if "onlyb" in sel(["mtp_spec"], []):
            fail("onlyb before M2")
        # last carrier: M2 carried by long_context (prior) and radix_cache (later) -> withheld
        if "onlyb" in sel(["tool_calling"], ["long_context"], ["radix_cache"]):
            fail("last-carrier rule did not withhold M2")
        if "onlyb" not in sel(["tool_calling"], ["long_context"]):
            fail("M2 withheld without a later carrier")
        # no prior_caps = today's selection, later_caps alone is ignored
        if sel(["mtp_spec"], None, ["vision"]) != sel(["mtp_spec"], None) or "tagged" not in sel(["mtp_spec"], None):
            fail("prior_caps None must keep the unfiltered selection")
        # feature-enable: prior/later change nothing
        fe = lambda **k: [e["id"] for e in ac.select("feature-enable", ["mtp_spec"], L, catalog=cat, csv_path=csvp, **k)]
        if fe() != fe(prior_caps=["vision"], later_caps=["radix_cache"]):
            fail("feature-enable changed by prior/later caps")
    s1 = _ids("model-enable", ["ar_decode"], prior_caps=[], later_caps=["radix_cache", "mtp_spec"])
    for i in ("replay", "perf-sweep", "perf-linux"):
        if i not in s1:
            fail("%s dropped from an epic first stage: %s" % (i, s1))
    if "linux-e2e" in s1:
        fail("linux-e2e kept in an epic first stage")
    if _ids("model-enable", ["ar_decode"]) != _ids("model-enable", ["ar_decode"], later_caps=["radix_cache"]):
        fail("no-prior_caps selection changed")
    fe = _ids("feature-enable", ["mtp_spec"])
    if fe != _ids("feature-enable", ["mtp_spec"], prior_caps=["ar_decode"], later_caps=["vision"]):
        fail("real-catalog feature-enable changed by prior/later caps")
    if ac.epic_features(["ar_decode"], [], []) != set() or ac.epic_features(["nope"], ["nope2"]) != set():
        fail("epic_features: * and unknown caps must add nothing")
    row("epic cumulative rule")


def test_epic_derived_roadmap():
    import capabilities
    L = [{"os": "linux"}]
    ids = ("ar_decode thinking tool_calling streaming logprobs completions_api long_context radix_cache "
           "batched_decode mtp_spec vision").split()
    stages = capabilities.derive_roadmap([{"id": i, "state": "include"} for i in ids])
    caps = [s["capabilities"] for s in stages]
    if len(caps) < 2 or not caps[0]:
        fail("derived roadmap shape: %s" % caps)
    cf = ac._cap_features()
    latest = {}
    for k, cs in enumerate(caps):
        for c in cs:
            for tag in cf.get(c) or []:
                latest[tag] = k
    cat = ac.load_catalog()
    entries = [e for e in cat if isinstance(e.get("rows"), dict) and "model-enable" in ((e.get("applies_to") or {}).get("types") or ["model-enable"])]
    if not {"gpu-smoke", "linux-e2e", "wl-qwen38"} <= {e["id"] for e in entries}:
        fail("rows entries missing: %s" % [e["id"] for e in entries])
    first = {}
    for k, cs in enumerate(caps):
        prior = [c for p in caps[:k] for c in p]
        later = [c for p in caps[k + 1:] for c in p]
        for e in entries:
            for r in ac.pool_rows(e, cs, "model-enable", None, prior, later):
                first.setdefault((e["id"], r["id"]), k)
                tags = ac.row_tags(r)
                if k == 0 and tags & {"M1-cache-l1", "M2-cache-l2", "M3-batching", "M5-spec-decode", "VIT"}:
                    fail("S1 holds a deferred-feature row: %s %s" % (e["id"], r["id"]))
        sel_ids = _ids("model-enable", cs, prior_caps=prior, later_caps=later)
        if k == 0 and "linux-e2e" in sel_ids:
            fail("linux-e2e selected in S1")
    for e in entries:
        for r in ac._selector_rows(e):
            tags = ac.row_tags(r)
            key = (e["id"], r["id"])
            if tags and not all(t in latest for t in tags):
                if key in first:
                    fail("row with an unreachable tag listed: %s" % (key,))
                continue
            want = max([latest[t] for t in tags], default=0)
            if first.get(key) != want:
                fail("row %s first at stage %s, want %s (tags %s)" % (key, first.get(key), want, sorted(tags)))
    row("epic derived roadmap property")


def test_unenabled_rows():
    L = [{"os": "linux"}]
    import capabilities
    allc = list(capabilities.CAPABILITY_IDS)
    nomtp = [c for c in allc if c != "mtp_spec"]
    got = dict(ac.unenabled_rows("model-enable", nomtp, L))
    if got.get("linux-e2e") != ["linux-e2e-wl07", "linux-e2e-wl13"]:
        fail("no-MTP linux-e2e: %s" % got)
    think = "e2e/test_chat_template_minijinja.py::test_gemma4_thinking_capability_gate"
    if think not in got.get("gpu-smoke", []):
        fail("no-MTP gpu-smoke thinking row missing: %s" % got.get("gpu-smoke"))
    if ac.unenabled_rows("model-enable", allc, L) != []:
        fail("full cap set leaves rows: %s" % ac.unenabled_rows("model-enable", allc, L))
    for t in ("feature-enable", None, "pr-review"):
        if ac.unenabled_rows(t, nomtp, L) != []:
            fail("unenabled_rows non-empty for %s" % t)
    with tempfile.TemporaryDirectory() as t:
        out = ac.unenabled_rows("model-enable", ["tool_calling"], L, catalog=_fix_catalog(), csv_path=_fixture_csv(t))
        if out != [("onlyb", ["b"]), ("mixed", ["b", "f"]), ("tagged", ["a", "c"]), ("feat", [])]:
            fail("fixture unenabled_rows: %s" % out)
    row("unenabled rows")


def test_wl_qwen38_rows():
    e = by_id(ac.load_catalog(), "wl-qwen38")
    rows = ac._selector_rows(e)
    want = [r for r in ac._read_rows(str(ac.ROWS_CSV)) if "QWEN38" in (r.get("quant") or "") and r.get("tier") == "e2e"]
    if len(rows) != 9 or rows != want:
        fail("wl-qwen38 selector returned %d rows" % len(rows))
    row("wl-qwen38 rows selector")


def test_epic_tags_reachable():
    cat = ac.load_catalog()
    carried = set().union(*[set(v) for v in ac._cap_features().values()]) - {"*"}
    for e in cat:
        if not isinstance(e.get("rows"), dict) or "model-enable" not in ((e.get("applies_to") or {}).get("types") or ["model-enable"]):
            continue
        for r in ac._selector_rows(e):
            if not ac.row_tags(r) <= carried:
                fail("%s row %s has tags no cap_features value carries: %s" % (
                    e["id"], r.get("id"), sorted(ac.row_tags(r) - carried)))
    row("epic row tags reachable")


def test_epic_levels_featureless():
    for e in ac.load_catalog():
        if e.get("level") in (1, 2) and (e.get("rows") or (e.get("applies_to") or {}).get("features")):
            fail("level %s entry %s has a feature source" % (e.get("level"), e["id"]))
    row("level 1/2 entries are featureless")


def test_cap_features_complete():
    import capabilities
    if not capabilities.CAPABILITY_IDS:
        fail("CAPABILITY_IDS empty")
    raw = json.loads(Path(ac.CATALOG_PATH).read_text(encoding="utf-8"))
    need = set(capabilities.CAPABILITY_IDS)
    for e in raw["entries"] + raw["guards"]:
        need |= set((e.get("applies_to") or {}).get("caps") or [])
    cf = raw.get("cap_features") or {}
    for c in sorted(need):
        v = cf.get(c)
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            fail("cap_features[%s] = %r" % (c, v))
        if "*" in v and v != ["*"]:
            fail("cap_features[%s] mixes * with tags" % c)
    if (ac.task_features("feature-enable", ["radix_cache", "tool_calling"]) is None
            or ac.task_features("feature-enable", ["perf"]) is not None
            or ac.task_features("model-enable", ["tool_calling"]) is not None):
        fail("task_features rules")
    row("cap_features complete (%d caps)" % len(need))


def test_perf_level2():
    cat = ac.load_catalog()
    import roofline_basis as rb
    p = by_id(cat, "perf-sweep")
    # The rule stopped naming roofline_basis.DEFAULT_PCT in 53a640b43 (per-metric tier-penalized targets;
    # DEFAULT_PCT is kept only for older readers): the rule must state the gate's current per-metric targets.
    want = ["%d percent (AR)" % rb.AR_PCT, "%d percent (speculative)" % rb.SPEC_PCT,
            "max -%d" % rb.BATCH_MAX_DROP, "%d percent of the per-chunk prefill" % rb.PREFILL_PCT, "roofline_basis.py"]
    if p.get("level") != 2 or p.get("feature") != "perf" or not all(w in p["rule"] for w in want):
        fail("perf-sweep level/rule: %r lacks one of %s" % (p["rule"], want))
    row("perf level 2")


def test_checklist_cli():
    r = cli("checklist", "--type", "model-enable", "--caps", "thinking")
    if r.returncode != 0:
        fail("checklist exit %d: %s" % (r.returncode, r.stderr))
    if "feature=thinking" not in r.stdout or ".laiath/acceptance/thinking.md" not in r.stdout:
        fail("checklist lacks thinking + design link")
    r1 = cli("checklist", "--type", "model-enable", "--caps", "thinking", "--level", "2")
    if r1.returncode != 0 or "feature=thinking" in r1.stdout or "feature=perf" not in r1.stdout:
        fail("checklist --level 2")
    row("checklist cli")


def test_2b_rule_unified():
    r = by_id(ac.load_catalog(), "quality-me-2b")["rule"]
    if "KL mean" not in r or "KL p99" not in r or "top-1 Wilson lo95" not in r or "NOT_RUN" not in r or "0.98" in r:
        fail("2b rule: %s" % r)
    row("2b rule unified")


def test_select_base_golden():
    g = json.loads((Path(SCRIPTS_DIR) / "tests" / "golden_select_base.json").read_text(encoding="utf-8"))
    if not g["rows"]:
        fail("empty golden")
    for r in g["rows"]:
        ids = [e["id"] for e in ac.select(r["type"], r["caps"], r["platforms"], level=None)]
        # entries added after the golden (l1-*) are additive; every base entry keeps its order
        if [i for i in ids if not i.startswith("l1-")] != r["ids"]:
            fail("select drift for %s" % json.dumps({k: r[k] for k in ("type", "caps", "platforms")}))
    row("select base golden (%d triples)" % len(g["rows"]))


def test_gate_rules_inspect_output():
    cat = ac.load_catalog()
    a = by_id(cat, "quality-me-2a")["rule"]
    if "generated output text inspected" not in a or "control-marker" not in a:
        fail("2a rule: %s" % a)
    b = by_id(cat, "quality-me-2b")["rule"]
    if "KL mean" not in b or "top-1 Wilson lo95" not in b or "diagnostics" not in b:
        fail("2b rule: %s" % b)
    c = by_id(cat, "quality-me-2c")["rule"]
    if "structural end-to-end" not in c or "no task score" not in c:
        fail("2c rule: %s" % c)
    for r in (a, b, c):
        if re.fullmatch(r"(?i).*http status( code)? (alone|only).*", r) and "never" not in r:
            fail("HTTP-status-only rule: %s" % r)
    if not by_id(cat, "gpu-smoke").get("enumerate"):
        fail("gpu-smoke enumerate empty")
    row("gate rules inspect output")


def test_guards_catalog():
    ids = ["g-render", "g-tokenizer", "g-special", "g-stop", "g-arch-row", "g-tools"]
    got = ac.guards("model-enable", ["tool_calling"], "qwen35moe")
    if [g["id"] for g in got] != ids:
        fail("guards ids %s" % [g["id"] for g in got])
    for g in got:
        if not g.get("ult") or not g.get("marker") or g.get("bound_to") != "registry-row":
            fail("guard %s lacks ult/marker/bound_to" % g["id"])
        if not (REPO / g["design"].split("#")[0]).is_file():
            fail("guard %s design %s missing" % (g["id"], g["design"]))
    if "g-tools" in [g["id"] for g in ac.guards("model-enable", ["thinking"])]:
        fail("g-tools applies without tool_calling")
    if ac.guards("debug", ["tool_calling"]):
        fail("guards apply to a light type")
    base = [e["id"] for e in ac.load_catalog()]
    if any(i.startswith("g-") for i in base) or len(base) < 12:
        fail("load_catalog changed")
    out = ac.checklist("model-enable", ["tool_calling"], [])
    if "new_model_guard.py" not in out or "g-stop" not in out:
        fail("checklist lacks guard list")
    r = cli("guards", "--type", "model-enable", "--caps", "thinking", "--arch", "gemma4")
    if r.returncode != 0 or "g-render" not in r.stdout or "g-tools" in r.stdout:
        fail("guards cli: %s" % r.stdout)
    row("guards catalog")


def test_guard_caps_tags_documented():
    raw = json.loads((REPO / ".laiath" / "acceptance-catalog.json").read_text(encoding="utf-8"))
    for g in raw["guards"]:
        if "caps" not in g.get("applies_to", {}):
            fail("guard %s lacks applies_to.caps" % g["id"])
    caps = {g["id"]: g["applies_to"]["caps"] for g in raw["guards"]}
    bound = [i for i, c in caps.items() if c == []]
    if len(bound) != 5 or caps.get("g-tools") != ["tool_calling"]:
        fail("guard caps tags %s" % caps)
    row("guard caps tags documented")


def test_spec_stop_entry_selected_by_cap():
    spec = [e["id"] for e in ac.select("model-enable", ["mtp_spec"], [])]
    if "l1-eos-stop-spec" not in spec:
        fail("l1-eos-stop-spec not selected for mtp_spec: %s" % spec)
    ar = [e["id"] for e in ac.select("model-enable", ["ar_decode"], [])]
    if "l1-eos-stop-spec" in ar:
        fail("l1-eos-stop-spec selected without mtp_spec")
    row("spec stop entry selected by cap")


def _tmp_catalog(guards_rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
    json.dump({"entries": [], "guards": guards_rows}, f)
    f.close()
    return f.name


def test_select_arch_filter():
    cat = [
        {"id": "a-none", "applies_to": {"types": []}},
        {"id": "a-star", "applies_to": {"types": [], "archs": ["*"]}},
        {"id": "a-q", "applies_to": {"types": [], "archs": ["qwen35moe"]}},
        {"id": "a-empty", "applies_to": {"types": [], "archs": []}},
    ]
    ids = lambda **kw: [e["id"] for e in ac.select(None, [], [], catalog=cat, **kw)]
    if ids() != ["a-none", "a-star", "a-q", "a-empty"] or ids(arch=None) != ids():
        fail("arch None must keep all: %s" % ids())
    if ids(arch="qwen35moe") != ["a-none", "a-star", "a-q", "a-empty"]:
        fail("arch match: %s" % ids(arch="qwen35moe"))
    if ids(arch="nemotron_h") != ["a-none", "a-star", "a-empty"]:
        fail("arch mismatch drops: %s" % ids(arch="nemotron_h"))
    ut = {"mode": "extend", "entries": [{"id": "u1", "applies_to": {"archs": ["zzz"]}}]}
    if "u1" not in [e["id"] for e in ac.select(None, [], [], user_tests=ut, catalog=cat, arch="nemotron_h")]:
        fail("user_tests entry must not be arch-filtered")
    for a in ("qwen35moe", "qwen35", "qwen3.6-35b-a3b", "Qwen3.5-9B", "qwen3-8b", "qwen3.8-x", "QWEN35MOE"):
        if "wl-qwen38" not in [e["id"] for e in ac.select("model-enable", [], [], arch=a)]:
            fail("wl-qwen38 missing for %s" % a)
    for a in ("nemotron-3.5-bolt-74b-a9b", "nemotron-3.5-bolt-74b", "nemotron_h", "gemma-4-E4B"):
        if "wl-qwen38" in [e["id"] for e in ac.select("model-enable", [], [], arch=a)]:
            fail("wl-qwen38 present for %s" % a)
    gcat = [{"id": "g-glob", "applies_to": {"types": [], "caps": [], "archs": ["Qwen*"]}}]
    if [g["id"] for g in ac.guards("model-enable", [], arch="qwen3-8b", catalog_path=_tmp_catalog(gcat))] != ["g-glob"]             or ac.guards("model-enable", [], arch="gemma-4-E4B", catalog_path=_tmp_catalog(gcat)):
        fail("guard archs glob")
    q = [e["id"] for e in ac.select("model-enable", [], [])]
    if q != [e["id"] for e in ac.select("model-enable", [], [], arch="qwen35moe")]:
        fail("qwen selection differs from arch=None")
    row("select arch filter")


# plan.md §0 (bound-cases task): id -> (bind.value, bind.basis, needle on that line)
_M2A = ("bound", "skills/test/modelenable-tier-run.md:14", "2a smoke")
_M2B = ("bound", "skills/test/modelenable-tier-run.md:16", "2b-2 vs BF16")
_M2C = ("bound", "skills/test/modelenable-tier-run.md:17", "2c end to end")
_C = ("bound", "skills/test/new-model-enable-conformance.md:24", "must be GREEN before the model is served")
_E = ("bound", ".laiath/acceptance/eos_stop.md:7", "ends generation at every position")
# perf.md pass bar moved to :14 and restated per metric (53a640b43 ff.); plan.md guard line moved to :351
_P = ("bound", ".laiath/acceptance/perf.md:14", "Pass bar (`.laiath/scripts/roofline_basis.py`): decode >= `AR_PCT`")
_G = ("bound", ".claude/agents/plan.md:351", "applies in the first stage only")
BIND_GOLDEN = {
    "quality-me-2a": _M2A, "quality-me-2b": _M2B, "quality-me-2c": _M2C,
    "conf-tier-a": _C, "conf-renderer": _C, "conf-tier-b": _C,
    "l1-eos-stop": _E, "l1-eos-stop-spec": _E,
    "l1-streaming": ("bound", ".laiath/acceptance/streaming.md:4", "equals the non-stream response"),
    "l1-thinking": ("bound", ".laiath/acceptance/thinking.md:7",
                    "the thinking default is a function of the rendered generation prompt"),
    "l1-tool-call": ("bound", ".laiath/acceptance/tool_call.md:7", "argument types preserved"),
    "perf-sweep": _P, "perf-linux": _P,
    "g-render": _G, "g-tokenizer": _G, "g-special": _G, "g-stop": _G, "g-arch-row": _G, "g-tools": _G,
}


def _bind_basis_ok(basis):
    m = re.fullmatch(r"(.+):(\d+)", basis) if isinstance(basis, str) else None
    if not m:
        return False
    f = REPO / m.group(1)
    return f.is_file() and 1 <= int(m.group(2)) <= len(f.read_text(encoding="utf-8").splitlines())


def test_bind_complete():
    d = json.loads(Path(ac.CATALOG_PATH).read_text(encoding="utf-8"))
    rows = [e for e in d["entries"] if "level" in e] + list(d["guards"])
    if len(rows) != 19:
        fail("expected 19 bind rows (13 level entries + 6 guards), got %d" % len(rows))
    for e in rows:
        b = e.get("bind")
        if not isinstance(b, dict) or b.get("value") not in ("bound", "deferrable"):
            fail("%s bind.value missing or invalid: %r" % (e["id"], b))
        if not _bind_basis_ok(b.get("basis")):
            fail("%s bind.basis is not an existing path:line: %r" % (e["id"], b.get("basis")))
    row("bind complete")


def _bind_mismatches(cat):
    """Mismatches of a catalog dict against BIND_GOLDEN: missing id, other value, other basis, needle not on that line."""
    rows = {e["id"]: e for e in list(cat.get("entries") or []) + list(cat.get("guards") or [])}
    out = []
    for i, (val, basis, needle) in BIND_GOLDEN.items():
        b = (rows.get(i) or {}).get("bind")
        if i not in rows:
            out.append("%s: missing" % i)
        elif not isinstance(b, dict) or b.get("value") != val:
            out.append("%s: value %r != %s" % (i, (b or {}).get("value") if isinstance(b, dict) else b, val))
        elif b.get("basis") != basis:
            out.append("%s: basis %r != %s" % (i, b.get("basis"), basis))
        else:
            path, line = basis.rsplit(":", 1)
            lines = (REPO / path).read_text(encoding="utf-8").splitlines()
            if needle not in lines[int(line) - 1]:
                out.append("%s: needle %r not on %s" % (i, needle, basis))
    return out


def test_bind_golden():
    import copy
    d = json.loads(Path(ac.CATALOG_PATH).read_text(encoding="utf-8"))
    bad = _bind_mismatches(d)
    if bad:
        fail("bind golden: %s" % bad)
    flipped = copy.deepcopy(d)
    by = {e["id"]: e for e in flipped["entries"]}
    by["quality-me-2a"]["bind"]["value"] = "deferrable"
    if not _bind_mismatches(flipped):
        fail("bind golden checker is vacuous: a flipped quality-me-2a was not reported")
    moved = copy.deepcopy(d)
    {e["id"]: e for e in moved["entries"]}["l1-streaming"]["bind"]["basis"] = ".laiath/acceptance/streaming.md:1"
    if not _bind_mismatches(moved):
        fail("bind golden checker is vacuous: a moved basis was not reported")
    row("bind golden")


def main():
    test_select_arch_filter()
    test_guards_catalog()
    test_guard_caps_tags_documented()
    test_spec_stop_entry_selected_by_cap()
    test_select_feature()
    test_parts()
    test_pr_review()
    test_waive()
    test_slugs()
    test_select_level_filter()
    test_level1_features_complete()
    test_bfcl_never_selected()
    test_feature_select()
    test_pool_rows()
    test_inline_rows()
    test_epic_cumulative()
    test_epic_derived_roadmap()
    test_unenabled_rows()
    test_wl_qwen38_rows()
    test_epic_tags_reachable()
    test_epic_levels_featureless()
    test_cap_features_complete()
    test_perf_level2()
    test_checklist_cli()
    test_2b_rule_unified()
    test_select_base_golden()
    test_gate_rules_inspect_output()
    test_bind_complete()
    test_bind_golden()
    print("SUITE acceptance_catalog OK")


if __name__ == "__main__":
    main()
