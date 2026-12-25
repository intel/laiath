#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP25 (C-17): epic.py summary / --check, stage prd Enable + Acceptance, stage context row.
Plain script: `python .laiath/scripts/tests/_test_epic_summary.py`.
Every subprocess is a single bounded call (fixed call count, no loops over spawns)."""
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "tests"))
import epic  # noqa: E402
from _test_epic import expect, session_dirs, setup, stage_dirs  # noqa: E402

HEADINGS = ("Subject", "Platforms", "Directions", "Stages", "Acceptance", "Research")


def section(md, name):
    m = re.search(r"(?ms)^##[ \t]+%s[^\n]*\n(.*?)(?=^##[ \t]|\Z)" % re.escape(name), md)
    return m.group(1) if m else ""


def make_epic(tmp):
    env, root, parent, _, _ = setup(tmp, perf_skip=False)
    for args in (("confirm", str(parent), "--by", "user"), ("create", str(parent))):
        cp = env.epic(*args)
        expect(cp.returncode == 0, f"epic {args[0]}: {cp.stderr}")
    return env, root, parent


def test_summary(env, root, parent):
    cp = env.epic("summary", str(parent))
    expect(cp.returncode == 0, f"summary: {cp.stderr}")
    p = parent / "analysis-summary.md"
    md = p.read_text(encoding="utf-8")
    expect(len(md.encode("utf-8")) <= 12288, "summary over 12 KB")
    for h in HEADINGS:
        expect(re.search(r"(?m)^## %s\b" % h, md), f"heading {h} missing")
    expect(section(md, "Research").strip(), "Research section empty")
    m = epic.SUMMARY_FENCE_RE.search(md)
    expect(m, "no analysis-summary json block")
    d = json.loads(m.group(1))
    expect(d["schema"] == "laiath.analysis-summary/v1", "schema")
    for k in ("subject", "task_type", "directions", "stages", "platforms"):
        expect(k in d, f"json key {k}")
    expect(len(d["stages"]) == 3 and d["directions"], "stages / directions")
    expect(env.epic("summary", str(parent), "--check").returncode == 0, "--check clean tree")
    p.write_text(md.replace("## Stages", "## Stages\n\n- edited", 1), encoding="utf-8")
    cp = env.epic("summary", str(parent), "--check")
    expect(cp.returncode == 1 and "drift" in cp.stderr, f"--check after edit: rc={cp.returncode}")
    print("epic summary ok (headings, json block, --check fails after edit)")


def test_stage_prd(env, root, parent):
    dirs = stage_dirs(root, parent)
    perf_dir = session_dirs(root, parent)[("S1", "perf")]
    prd = (dirs["S1"] / "prd.md").read_text(encoding="utf-8")
    expect("## Enable" in prd, "quality prd lacks Enable")
    prd = (perf_dir / "prd.md").read_text(encoding="utf-8")
    acc = section(prd, "Acceptance")
    perf = [ln for ln in acc.splitlines() if re.search(r"(?i)perf", ln) and "decode_min_tok_s" in ln]
    expect(perf and any(re.search(r"\b60\b", ln) for ln in perf), f"no perf 60% entry: {acc!r}")
    expect(all("platform-derived.json" in ln for ln in perf), "pointer while platform-derived.json absent")
    (perf_dir / "platform-derived.json").write_text(
        json.dumps({"platform": "x", "points": [{"ctx": 1, "decode_min_tok_s": 40.0},
                                                {"ctx": 2, "decode_min_tok_s": 33.5}], "pct": 60}), encoding="utf-8")
    ctx = epic.render_stage_context(perf_dir)
    ctx_perf = [ln for ln in section(ctx, "Acceptance").splitlines() if re.search(r"(?i)perf", ln) and "decode_min_tok_s" in ln]
    expect(ctx_perf and all("33.5" in ln for ln in ctx_perf), f"context perf lines lack 33.5: {ctx_perf}")
    expect(ctx.count("Analysis summary") >= 1, "context lacks summary")
    print("epic stage-prd ok (Enable, Acceptance perf 60, decode_min from platform-derived.json)")


def test_context_row(env, root, parent):
    dirs = stage_dirs(root, parent)
    ctx = epic.render_stage_context(dirs["S2"])
    expect("- S2: Batched" in ctx and "batched passes" in ctx, "S2 row missing")
    expect("radix passes" not in ctx and "ar passes" not in ctx, "another stage's row injected")
    expect(all(t in ctx for t in ("AR", "Batched", "Radix")), "stage titles missing")
    row = ctx.split("Stage prd:")[0]
    expect(len(row.encode("utf-8")) <= 2048 + 1024, "summary context too large")
    print("epic stage-context ok (own row only, titles)")


def test_path_summary():
    from _test_epic_stage import path_scope
    scope = path_scope()
    scope["paths_dropped"] = [{"path": "batch", "reason": "none"}]
    d = epic.summary_data(scope, Path("p"))
    expect(d["paths_dropped"] == scope["paths_dropped"], "paths_dropped in json")
    s1, s3 = d["stages"][0], d["stages"][2]
    expect(s1["path"] == "ar" and s1["path_parts"] == ["ar"] and s1["score_total"] == 24, f"S1 json {s1}")
    expect(s3["path_parts"] == ["cb_ar", "cb_spec"] and s3["score_total"] == 40, f"S3 json {s3}")
    expect(epic.stage_row(s1).endswith(" | path: ar (ar) | score: 24"), "path row suffix")
    text = epic.summary_text(scope, Path("p"))
    expect(len(text.encode("utf-8")) <= 12288, "path summary over 12 KB")
    expect(" | path: batch (cb_ar, cb_spec) | score: 40" in text, "summary text row")
    expect("fe-path-cb-spec" in text, "summary acceptance has union of parts")
    del scope["paths_dropped"]
    expect(epic.summary_data(scope, Path("p"))["paths_dropped"] == [], "empty paths_dropped on path scope")
    model = {"capabilities_subject": {"kind": "model", "id": "m"}, "capabilities": [],
             "roadmap": [{"id": "S1", "title": "AR", "depends_on": [], "exit_criteria": [], "capabilities": []}]}
    md = epic.summary_data(model, Path("p"))
    expect("paths_dropped" not in md and "path" not in md["stages"][0], "model summary gained path keys")
    expect("| path:" not in epic.stage_row(md["stages"][0]), "model row gained path text")
    print("epic path summary ok (row, json keys, model unchanged)")


def test_acceptance_arch():
    import acceptance_catalog
    ids = lambda sc: [e["id"] for e in epic.acceptance_entries(sc, [], "model-enable")]
    base = [e["id"] for e in acceptance_catalog.select("model-enable", [], [])]
    sub = lambda k, i: {"capabilities_subject": {"kind": k, "id": i}}
    for q in ("qwen3.6-35b-a3b", "Qwen3.5-9B", "qwen3-8b", "qwen3.8-x"):
        expect(ids(sub("model", q)) == base, f"qwen subject {q} differs from arch=None")
    for n in ("nemotron-3.5-bolt-74b-a9b", "gemma-4-E4B"):
        expect("wl-qwen38" in base and "wl-qwen38" not in ids(sub("model", n)), f"{n} subject keeps wl-qwen38")
    expect(ids(sub("feature", "x")) == base and ids({}) == base, "feature/no subject must be unfiltered")
    print("  ok acceptance arch filter")


def _scope(*stage_caps, task_type="model-enable"):
    road = [{"id": f"S{i + 1}", "title": f"T{i + 1}", "depends_on": [], "exit_criteria": [], "capabilities": list(c)}
            for i, c in enumerate(stage_caps)]
    return {"task_type": task_type, "platforms": [{"os": "linux"}], "capabilities": [],
            "capabilities_subject": {"kind": "model", "id": "qwen3-8b"}, "roadmap": road}


def _qprd(sc, i):
    return epic.stage_prd(sc["roadmap"][i], [], Path("p"), scope=sc, session="quality", other="perf x")


def test_caps_helpers():
    sc = _scope(["ar_decode"], ["radix_cache"], ["batched_decode", "mtp_spec"])
    expect(epic.prior_caps_of(sc, "S1") == [] and epic.prior_caps_of(sc, "S2") == ["ar_decode"], "prior S1/S2")
    expect(epic.prior_caps_of(sc, "S3") == ["ar_decode", "radix_cache"], "prior S3")
    expect(epic.prior_caps_of(sc, "S3", only={"S2"}) == ["radix_cache"], "prior S3 only={S2}")
    expect(epic.prior_caps_of(sc, "S3", only=set()) == [] and epic.prior_caps_of(sc, "S9") == [], "only=empty / unknown")
    expect(epic.later_caps_of(sc, "S1") == ["radix_cache", "batched_decode", "mtp_spec"], "later S1")
    expect(epic.later_caps_of(sc, "S3") == [] and epic.later_caps_of(sc, "S9") == [], "later S3 / unknown")
    print("  ok prior_caps_of / later_caps_of")


def test_stage_prd_rows():
    sc = _scope(["ar_decode"], ["radix_cache"], ["batched_decode", "mtp_spec"])
    expect("linux-e2e" not in _qprd(sc, 0), "S1 ar_decode prd must not list linux-e2e")
    lines = [ln for ln in _qprd(sc, 2).splitlines() if ln.startswith("- linux-e2e ")]
    expect(len(lines) == 1 and lines[0].endswith("; rows: linux-e2e-wl07"), f"S3 linux-e2e line: {lines}")
    expect("not enabled by any stage" not in _qprd(sc, 0), "R8 line only in the last stage")
    print("  ok stage prd defers linux-e2e rows to the enabling stage")


def test_unenabled_line_no_mtp():
    sc = _scope(["ar_decode", "thinking"], ["radix_cache", "batched_decode"])
    expect("not enabled by any stage" not in _qprd(sc, 0), "R8 line absent in the non-last stage")
    ln = [x for x in _qprd(sc, 1).splitlines() if x.startswith("- not enabled by any stage:")]
    expect(len(ln) == 1, f"one R8 line in the last stage: {ln}")
    for name in ("linux-e2e-wl07", "linux-e2e-wl13", "test_gemma4_thinking_capability_gate"):
        expect(name in ln[0], f"R8 line names {name}: {ln[0]}")
    print("  ok last stage names rows no stage enables")


def test_merged_prd_only_selected():
    sc = _scope(["ar_decode"], ["radix_cache"], ["batched_decode", "mtp_spec"])
    rows = [{"stage": f"S{i + 1}", "session": "quality", "selected": i != 1, "title": f"T{i + 1}",
             "capabilities": sc["roadmap"][i]["capabilities"], "why": "dependency", "reason": "r"} for i in range(3)]
    rec = {"task": "t", "sessions": rows, "selected": [r for r in rows if r["selected"]]}
    md = epic._merged_prd(Path("p"), sc, rec)
    s3 = section(md, "S3 quality")
    expect("### Acceptance (quality)" in s3 and not any(ln.startswith("- linux-e2e ") for ln in s3.splitlines()), f"S3 section lists a row needing S2 caps: {s3!r}")
    expect("- not enabled by any selected stage:" in md and "linux-e2e-wl07" in md, "merged R8 line")
    print("  ok merged prd: prior caps only from selected stages")


def test_me_normalise():
    sc = _scope(["ar_decode"], ["radix_cache"])
    ids = lambda t: [e["id"] for e in epic.acceptance_entries(sc, ["radix_cache"], t, prior_caps=["ar_decode"], later_caps=[])]
    expect(ids("model-enable") and ids("ME") == ids("model-enable"), "ME and model-enable select the same entries")
    print("  ok ME normalised to model-enable")


def main():
    test_acceptance_arch()
    test_caps_helpers()
    test_stage_prd_rows()
    test_unenabled_line_no_mtp()
    test_merged_prd_only_selected()
    test_me_normalise()
    test_path_summary()
    tmp = Path(tempfile.mkdtemp(prefix="epic-summary-"))
    try:
        env, root, parent = make_epic(tmp)
        test_stage_prd(env, root, parent)
        test_summary(env, root, parent)
        test_context_row(env, root, parent)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
