#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_impact.py tests (WP4a U1-U4). Plain script; prints `SUITE pr_impact OK` last.

Each scenario builds a throwaway git repo (base commit + head commit) from the fixture tree, points
LAIATH_PR_CARGO_METADATA at the fixture metadata, and runs `pr_impact.scan` on it. No loops spawn
processes beyond a fixed number of git calls per scenario.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import pr_impact  # noqa: E402

FIX = HERE / "fixtures" / "pr_impact"
CR = "laiath/crates"
EB = f"{CR}/laiath-engine-base/src/model"
FAILS: list[str] = []
TMPS: list[Path] = []

BASE_FILES = {
    f"{EB}/arch/gemma4.rs": 'pub fn gemma4_forward() {}\nconst T: &str = "env::var(\\"LAIATH_FOO_MODE\\")";\n',
    f"{EB}/arch/qwen35moe.rs": "pub fn qwen_forward() {}\n",
    f"{EB}/layers/rope.rs": "pub fn rope() {}\n",
    f"{EB}/forward/dequant.rs": "pub fn dequant() {}\n",
    f"{EB}/drafts/gemma4_mtp.rs": "pub fn mtp_head() {}\n",
    f"{CR}/laiath-engine/src/sched.rs": "pub fn sched() {}\n",
    f"{CR}/laiath-api/src/handlers.rs": "pub fn handle() {}\n",
    f"{CR}/laiath-sampling/src/lib.rs": "pub fn sample() {}\n",
    f"{CR}/laiath-kernels/build.rs": "fn main() {}\n",
    f"{CR}/laiath-kernels/src/lib.rs": "pub fn kern() {}\n",
    f"{CR}/laiath-testkit/src/lib.rs": "pub const D: u8 = 1;\n",
}


def expect(name: str, ok: bool, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def _rm(p: Path) -> None:
    def onerr(fn, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        fn(path)

    shutil.rmtree(p, onerror=onerr)


def git(wt: Path, *args: str) -> str:
    r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(wt), *args],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"git {args}: {r.stderr}")
    return r.stdout.strip()


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def scenario(edits: dict, rv: str | None = None, base_cfg: str | None = None,
             base_registry: str | None = None) -> tuple[Path, Path, dict]:
    """Return (task_dir, worktree, impact) for a head commit that applies `edits` on the base tree."""
    root = Path(tempfile.mkdtemp(prefix="pr_impact_"))
    TMPS.append(root)
    wt, task = root / "wt", root / "task"
    wt.mkdir()
    task.mkdir()
    git(wt, "init", "-q")
    for rel, text in BASE_FILES.items():
        _write(wt, rel, text)
    _write(wt, f"{EB}/config.rs", (FIX / "config.rs").read_text(encoding="utf-8") if base_cfg is None else base_cfg)
    if base_registry != "":
        _write(wt, "docs/features/feature-registry.yaml",
               (FIX / "feature-registry.yaml").read_text(encoding="utf-8") if base_registry is None else base_registry)
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "base")
    base = git(wt, "rev-parse", "HEAD")
    for rel, text in edits.items():
        _write(wt, rel, text)
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "head")
    head = git(wt, "rev-parse", "HEAD")
    meta = (FIX / "metadata.json").read_text(encoding="utf-8").replace("@WT@", wt.as_posix())
    mp = root / "metadata.json"
    mp.write_text(meta, encoding="utf-8")
    os.environ[pr_impact.METADATA_ENV] = str(mp)
    (task / "pr-intake.json").write_text(json.dumps(
        {"head_sha": head, "merge_base": base, "worktree": str(wt), "files": sorted(edits)}), encoding="utf-8")
    if rv is not None:
        (task / "rv-candidates.txt").write_text(rv, encoding="utf-8")
    return task, wt, pr_impact.scan(task)


def keys(imp: dict) -> set[str]:
    return {i["key"] for i in imp["items"]}


def arches_of(imp: dict) -> set[str]:
    return {k.split(":")[0] for k in keys(imp) if not k.startswith("feature:")}


ARCHES = {"Qwen35Moe", "Qwen35Dense", "Gemma4"}
PARTS = {"ar", "spec_solo", "cb_ar", "cb_spec"}


def test_u1_reach() -> None:
    _, _, imp = scenario({f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n"})
    expect("U1 shared file reaches every arch x every part",
           keys(imp) == {f"{a}:{p}" for a in ARCHES for p in PARTS}, str(sorted(keys(imp))))
    _, _, imp = scenario({f"{EB}/arch/gemma4.rs": BASE_FILES[f"{EB}/arch/gemma4.rs"] + "// edit\n"})
    expect("U1 gemma4.rs edit reaches only Gemma4", arches_of(imp) == {"Gemma4"}, str(arches_of(imp)))
    # changed default in a non-served crate: no crate reach, only the readers of the toggle
    _, _, imp = scenario({f"{CR}/laiath-testkit/src/lib.rs": 'pub fn k() { std::env::var("LAIATH_FOO_MODE"); }\n'})
    its = [i for i in imp["items"] if i["key"].startswith("Gemma4:")]
    expect("U1 changed default reaches its readers (Gemma4 via M6)",
           arches_of(imp) == {"Gemma4"} and its and all("M6" in i["sources"] for i in its), str(imp["items"][:2]))
    _, _, imp = scenario({f"{CR}/laiath-kernels/src/lib.rs": "pub fn kern() { 2; }\n"})
    expect("U1 reverse closure from laiath-kernels covers all engine crates",
           {"laiath-kernels", "laiath-engine-base", "laiath-engine", "laiath-api"} <= set(imp["crates"]["reverse_closure"])
           and "laiath-testkit" not in imp["crates"]["reverse_closure"], str(imp["crates"]))


_BASE_REPO: list = []


def _task_for_check(c3_items: list, reach_items: list, c3_head=None, c3_mb=None) -> Path:
    """A check task over one shared real git repo, so base_keys / registry_changes / the item key set re-derive
    cleanly: impact items = the given keys plus every re-derived key (each of those extras gets a kept reach entry)."""
    if not _BASE_REPO:
        t0, wt0, imp0 = scenario({f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n"})
        _BASE_REPO.append((str(wt0), imp0["merge_base"], imp0["base_keys"], imp0["head_sha"], sorted(keys(imp0)),
                           os.environ[pr_impact.METADATA_ENV]))
    wt, mb, bk, head, derived, meta = _BASE_REPO[0]
    os.environ[pr_impact.METADATA_ENV] = meta  # the metadata of this repo, whatever scenario ran last
    extras = [k for k in derived if k not in c3_items]
    d = Path(tempfile.mkdtemp(prefix="pr_impact_chk_"))
    TMPS.append(d)
    (d / "scope").mkdir()
    (d / "pr-intake.json").write_text(json.dumps({"head_sha": head, "merge_base": mb, "worktree": wt}),
                                      encoding="utf-8")
    (d / "impact.json").write_text(json.dumps(
        {"head_sha": c3_head or head, "merge_base": c3_mb or mb, "base_keys": bk, "registry_changes": [],
         "items": [{"key": k} for k in list(c3_items) + extras]}), encoding="utf-8")
    ex = [{"key": k, "claimed": False, "source": "mechanical", "kept": True} for k in extras]
    (d / "scope" / "reach.json").write_text(json.dumps({"items": list(reach_items) + ex}), encoding="utf-8")
    return d


def codes(d: Path) -> list[str]:
    return [c for c, _ in pr_impact.check_findings(d)]


def test_u2_check() -> None:
    kept = lambda k: {"key": k, "claimed": False, "source": "mechanical", "kept": True}  # noqa: E731
    expect("U2 complete reach passes", codes(_task_for_check(["Gemma4:ar"], [kept("Gemma4:ar")])) == [])
    expect("U2 missing item fails", "item-missing" in codes(_task_for_check(["Gemma4:ar", "Gemma4:cb_ar"], [kept("Gemma4:ar")])))
    pr = lambda cite: {"key": "Gemma4:ar", "claimed": False, "source": "judgement", "kept": {"pruned": cite}}  # noqa: E731
    expect("U2 prune without file:line fails", "prune-no-cite" in codes(_task_for_check(["Gemma4:ar"], [pr("unreachable")])))
    expect("U2 multi-line prune fails", "prune-no-cite" in codes(_task_for_check(["Gemma4:ar"], [pr("a.rs:1 x\ny")])))
    expect("U2 prune with one-line cite passes",
           codes(_task_for_check(["Gemma4:ar"], [pr("laiath/x.rs:12 arm returns before the path")])) == [])
    expect("U2 pin mismatch fails", "pin-mismatch" in codes(_task_for_check(["Gemma4:ar"], [kept("Gemma4:ar")], c3_head="X")))
    # a later append supersedes an earlier prune
    d = _task_for_check(["Gemma4:ar"], [pr("laiath/x.rs:12 why"), kept("Gemma4:ar")])
    expect("U2 later kept append supersedes a prune", codes(d) == [])
    # L2: a kept REACH-ADD is never overridden by a later prune of the same key
    d = _task_for_check(["Gemma4:ar"], [kept("Gemma4:ar"), pr("unreachable")])
    expect("U5 kept then later prune stays kept", codes(d) == [])
    expect("U5 effective set keeps the key as kept",
           pr_impact._effective([kept("Gemma4:ar"), pr("unreachable")])["Gemma4:ar"]["kept"] is True)


def test_u3_rv_feeds_reach() -> None:
    rv = "RV-CANDIDATE c1 RV-5 laiath/crates/laiath-engine/src/sched.rs:1 if arch == ModelArch::Gemma4 { fast() }\n"
    _, _, imp = scenario({f"{CR}/laiath-testkit/src/lib.rs": "pub const D: u8 = 2;\n"}, rv=rv)
    g = [i for i in imp["items"] if i["key"].startswith("Gemma4:")]
    expect("U3 RV-5 candidate adds Gemma4:<part> with rv-scan source",
           len(g) == 4 and all("rv-scan" in i["sources"] for i in g) and arches_of(imp) == {"Gemma4"}, str(imp["items"][:1]))
    # add-reach appends and never rewrites
    d = _task_for_check(["Gemma4:ar"], [{"key": "Gemma4:ar", "claimed": False, "source": "mechanical", "kept": True}])
    before = json.loads((d / "scope" / "reach.json").read_text(encoding="utf-8"))["items"]
    pr_impact.add_reach(d, "Qwen35Moe:cb_ar", "rv:RV-5", "laiath/crates/a.rs:9")
    after = json.loads((d / "scope" / "reach.json").read_text(encoding="utf-8"))["items"]
    expect("U3 add-reach appends and keeps earlier items", after[:len(before)] == before and len(after) == len(before) + 1
           and after[-1]["key"] == "Qwen35Moe:cb_ar" and after[-1]["source"] == "rv:RV-5" and after[-1]["kept"] is True)
    bad = 0
    for args in (("Other:ar", "rv:RV-5", "a:1"), ("Gemma4:zz", "rv:RV-5", "a:1"),
                 ("Gemma4:ar", "judgement", "a:1"), ("Gemma4:ar", "rv:RV-5", "noline")):
        try:
            pr_impact.add_reach(d, *args)
        except ValueError:
            bad += 1
    expect("U3 add-reach rejects Other key, bad part, bad source, bad evidence", bad == 4)
    n0 = len(json.loads((d / "scope" / "reach.json").read_text(encoding="utf-8"))["items"])
    rc = pr_impact.main(["add-reach", str(d), "feature:x", "--source", "redteam:RTR-2", "--evidence", "f.rs:3"])
    expect("U3 add-reach CLI appends a feature key", rc == 0 and len(json.loads(
        (d / "scope" / "reach.json").read_text(encoding="utf-8"))["items"]) == n0 + 1)


def test_hg005_set_unrun() -> None:
    d = _task_for_check(["Gemma4:ar"], [{"key": "Gemma4:ar", "claimed": False, "source": "mechanical", "kept": True}])
    rp = d / "scope" / "reach.json"
    (d / "ev.txt").write_text("weights absent on box\n", encoding="utf-8")
    outside = d.parent / "hg005_outside.txt"
    outside.write_text("x", encoding="utf-8")
    before = rp.read_text(encoding="utf-8")
    bad = [("Gemma4:ar", "other", "ev.txt"), ("Gemma4:zz", "model-unavailable", "ev.txt"),
           ("Gemma4:ar", "model-unavailable", "../hg005_outside.txt"),
           ("Gemma4:ar", "model-unavailable", "missing.txt")]
    try:
        rcs = [pr_impact.main(["set-unrun", str(d), k, "--reason", r, "--evidence", e]) for k, r, e in bad]
    finally:
        outside.unlink(missing_ok=True)
    expect("HG-005 set-unrun bad reason/key/outside/missing -> rc 2, file unchanged",
           rcs == [2, 2, 2, 2] and rp.read_text(encoding="utf-8") == before, str(rcs))
    rc = pr_impact.main(["set-unrun", str(d), "Gemma4:ar", "--reason", "model-unavailable", "--evidence", "ev.txt"])
    it = [i for i in json.loads(rp.read_text(encoding="utf-8"))["items"] if i["key"] == "Gemma4:ar"][0]
    expect("HG-005 set-unrun writes unrun_reason and unrun_evidence",
           rc == 0 and it.get("unrun_reason") == "model-unavailable" and it.get("unrun_evidence") == "ev.txt", str(it))
    rc2 = pr_impact.main(["set-unrun", str(d), "Gemma4:ar", "--reason", "driver-unreachable", "--evidence", "ev.txt"])
    it2 = [i for i in json.loads(rp.read_text(encoding="utf-8"))["items"] if i["key"] == "Gemma4:ar"][0]
    expect("set-unrun accepts driver-unreachable with an evidence file",
           rc2 == 0 and it2.get("unrun_reason") == "driver-unreachable", str(it2))
    expect("set-unrun driver-unreachable without an evidence file -> rc 2",
           pr_impact.main(["set-unrun", str(d), "Gemma4:ar", "--reason", "driver-unreachable",
                           "--evidence", "missing.txt"]) == 2)
    expect("HG-005 check_findings raises nothing for the new fields", "item-extra" not in codes(d) and
           not any("unrun" in m for _, m in pr_impact.check_findings(d)), str(pr_impact.check_findings(d)))


def test_u4_blind_spots() -> None:
    all_keys = {f"{a}:{p}" for a in ARCHES for p in PARTS}
    _, _, imp = scenario({f"{CR}/laiath-engine/src/sched.rs": "pub fn sched() { 1; }\n"})
    expect("U4 no-token shared engine file -> 3 arches x 4 parts", keys(imp) == all_keys, str(sorted(keys(imp))))
    _, _, imp = scenario({f"{CR}/laiath-api/src/handlers.rs": "pub fn handle() { 1; }\n"})
    expect("U4 laiath-api-only diff -> every arch", arches_of(imp) == ARCHES and keys(imp) == all_keys)
    _, _, imp = scenario({f"{CR}/laiath-sampling/src/lib.rs": "pub fn sample() { 1; }\n"})
    expect("U4 laiath-sampling diff -> every arch", arches_of(imp) == ARCHES and keys(imp) == all_keys)
    _, _, imp = scenario({f"{CR}/laiath-kernels/build.rs": "fn main() { 1; }\n"})
    expect("U4 build.rs change -> platform_sensitive on items",
           imp["platform_sensitive"] and imp["items"] and all(i.get("platform_sensitive") for i in imp["items"]))
    _, _, imp = scenario({f"{EB}/forward/dequant.rs": "pub fn dequant() { /* Q5_1 block */ }\n"})
    expect("U4 Q5_1 hunk -> quant_sensitive [Q5_1]",
           imp["items"] and all(i.get("quant_sensitive") == ["Q5_1"] for i in imp["items"]), str(imp["items"][:1]))
    # policy `unsupported`: q5-k-m key dropped everywhere; Qwen35Moe loses q8-0 but keeps other quants
    its = [{"key": "feature:quant-q5-k-m", "kind": "feature"},
           {"key": "Qwen35Moe:ar", "quant_sensitive": ["Q8_0"]},
           {"key": "Qwen35Moe:cb_ar", "quant_sensitive": ["Q8_0", "Q5_1"]},
           {"key": "Qwen35Dense:ar", "quant_sensitive": ["Q8_0"]}]
    got = {i["key"]: i for i in pr_impact.apply_unsupported(its, {"quants": ["q5-k-m"],
                                                                  "arch_quants": {"Qwen35Moe": ["q8-0"]}})}
    expect("U4 unsupported: q5 key dropped, Moe q8-0 stripped, others kept",
           "feature:quant-q5-k-m" not in got and "quant_sensitive" not in got["Qwen35Moe:ar"]
           and got["Qwen35Moe:cb_ar"]["quant_sensitive"] == ["Q5_1"]
           and got["Qwen35Dense:ar"]["quant_sensitive"] == ["Q8_0"], str(got))
    expect("U4 shipped policy marks q5-k-m and Qwen35Moe q8-0 unsupported",
           "feature:quant-q5-k-m" in pr_impact.unsupported_quant_keys()
           and pr_impact.unsupported_policy()["arch_quants"] == {"Qwen35Moe": ["q8-0"]})
    _, _, imp = scenario({f"{EB}/drafts/gemma4_mtp.rs": "pub fn mtp_head() { 1; }\n"})
    feat = [i for i in imp["items"] if i["kind"] == "feature"]
    expect("U4 feature item names its model",
           len(feat) == 1 and feat[0]["key"] == "feature:gemma4-mtp-speculative-decoding"
           and feat[0].get("model") == "Gemma4", str(feat))
    expect("U4 no Other: key anywhere", not any(k.startswith("Other:") for k in keys(imp)))
    expect("U4 mtp path hint narrows parts", {i["key"].split(":")[1] for i in imp["items"] if i["kind"] == "model-path"}
           == {"spec_solo", "cb_spec"})


def test_fix4_base_keys() -> None:
    cfg = (FIX / "config.rs").read_text(encoding="utf-8")
    added = cfg.replace('            _ => ModelArch::Other,',
                        '            "newarch" => ModelArch::NewArch,\n            _ => ModelArch::Other,')
    expect("FIX4 fixture edit adds the NewArch arm", added != cfg)
    rope = {f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n", f"{EB}/config.rs": added}
    task, _, imp = scenario(rope)
    expect("FIX4 base_keys.arches are the base variants only",
           imp["base_keys"]["arches"] == ["Qwen35Moe", "Qwen35Dense", "Gemma4"], str(imp.get("base_keys")))
    expect("FIX4 base_keys.features lists the base registry ids",
           imp["base_keys"]["features"] == ["gemma4-mtp-speculative-decoding"], str(imp.get("base_keys")))
    expect("FIX4 items include NewArch:*", any(k.startswith("NewArch:") for k in keys(imp)))
    expect("FIX4 key_at_base NewArch:ar False", pr_impact.key_at_base(imp, "NewArch:ar") is False)
    expect("FIX4 key_at_base Gemma4:cb_spec True", pr_impact.key_at_base(imp, "Gemma4:cb_spec") is True)
    expect("FIX4 key_at_base feature present", pr_impact.key_at_base(imp, "feature:gemma4-mtp-speculative-decoding"))
    expect("FIX4 key_at_base feature absent False", pr_impact.key_at_base(imp, "feature:new-thing") is False)
    expect("FIX4 key_at_base without base_keys is True",
           pr_impact.key_at_base({"items": []}, "NewArch:ar") is True)
    # check: untampered clean, tampered base_keys -> base-keys-mismatch
    (task / "scope").mkdir(exist_ok=True)
    (task / "scope" / "reach.json").write_text(json.dumps({"items": [
        {"key": i["key"], "claimed": False, "source": "mechanical", "kept": True} for i in imp["items"]]}),
        encoding="utf-8")
    expect("FIX4 untampered base_keys check is clean", "base-keys-mismatch" not in codes(task), str(codes(task)))
    tam = json.loads((task / "impact.json").read_text(encoding="utf-8"))
    tam["base_keys"]["arches"].append("NewArch")
    (task / "impact.json").write_text(json.dumps(tam), encoding="utf-8")
    expect("FIX4 tampered base_keys -> base-keys-mismatch", "base-keys-mismatch" in codes(task), str(codes(task)))
    # a head that removes Gemma4 still yields Gemma4:* items (base variants join the arch set)
    removed = "\n".join(l for l in cfg.splitlines() if "ModelArch::Gemma4" not in l) + "\n"
    _, _, imp = scenario({f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n", f"{EB}/config.rs": removed})
    expect("FIX4 removed variant still yields Gemma4:* items", any(k.startswith("Gemma4:") for k in keys(imp)),
           str(sorted(keys(imp))))
    expect("FIX4 removed variant stays in base_keys", "Gemma4" in imp["base_keys"]["arches"])


def _reg_text() -> str:
    return (FIX / "feature-registry.yaml").read_text(encoding="utf-8")


def _fkeys(imp: dict) -> list[str]:
    return sorted(k for k in keys(imp) if k.startswith("feature:"))


def _reach_all(task: Path, imp: dict, kept: bool = True) -> None:
    (task / "scope").mkdir(exist_ok=True)
    (task / "scope" / "reach.json").write_text(json.dumps({"items": [
        {"key": i["key"], "claimed": False, "source": "mechanical", "kept": kept} for i in imp["items"]]}),
        encoding="utf-8")


def test_fix12_fail_closed() -> None:
    rope = {f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n"}
    task, _, imp = scenario(rope)
    ic = json.loads((task / "pr-intake.json").read_text(encoding="utf-8"))
    ic["merge_base"] = "0" * 40
    (task / "pr-intake.json").write_text(json.dumps(ic), encoding="utf-8")
    try:
        pr_impact.scan(task)
        got = ""
    except RuntimeError as e:
        got = str(e)
    expect("FIX12 U1a unreadable merge_base -> scan raises naming merge_base", "merge_base" in got, got)
    try:
        scenario(dict(rope, **{f"{EB}/config.rs": (FIX / "config.rs").read_text(encoding="utf-8")}),
                 base_cfg="pub enum ModelArch { Other }\n")
        got = ""
    except RuntimeError as e:
        got = str(e)
    expect("FIX12 U1b no arms at base -> scan raises `at merge_base`", "at merge_base" in got, got)
    _, _, imp = scenario(rope, base_registry="")
    expect("FIX12 U1c base without registry -> features [] and no raise", imp["base_keys"]["features"] == [],
           str(imp["base_keys"]))
    # U1d check_findings fail closed
    task, _, imp = scenario(rope)
    _reach_all(task, imp)
    expect("FIX12 U1d untampered -> no base-keys-mismatch", "base-keys-mismatch" not in codes(task), str(codes(task)))
    ic = json.loads((task / "pr-intake.json").read_text(encoding="utf-8"))
    bad = dict(ic, merge_base="0" * 40, head_sha=ic["head_sha"])
    (task / "pr-intake.json").write_text(json.dumps(bad), encoding="utf-8")
    expect("FIX12 U1d unreadable merge_base -> base-keys-mismatch", "base-keys-mismatch" in codes(task), str(codes(task)))
    nowt = {k: v for k, v in ic.items() if k != "worktree"}
    (task / "pr-intake.json").write_text(json.dumps(nowt), encoding="utf-8")
    expect("FIX12 U1d no worktree -> base-keys-mismatch", "base-keys-mismatch" in codes(task), str(codes(task)))


def test_fix12_registry_m3() -> None:
    mtp = f"{EB}/drafts/gemma4_mtp.rs"
    old, new = "gemma4-mtp-speculative-decoding", "gemma4-mtp-v2"
    touch = {mtp: "pub fn draft() { 2; }\n"}
    reg = _reg_text()
    _, _, imp = scenario(touch)
    expect("FIX12 U3 CONTROL feature key, no registry change",
           _fkeys(imp) == [f"feature:{old}"] and imp["registry_changes"] == [], str(_fkeys(imp)))
    task, _, imp = scenario(dict(touch, **{"docs/features/feature-registry.yaml": reg.replace(old, new)}))
    expect("FIX12 U3 RENAME keeps the base id and adds the new id",
           _fkeys(imp) == sorted([f"feature:{old}", f"feature:{new}"]), str(_fkeys(imp)))
    expect("FIX12 U3 RENAME key_at_base base True / new False",
           pr_impact.key_at_base(imp, f"feature:{old}") is True and pr_impact.key_at_base(imp, f"feature:{new}") is False)
    expect("FIX12 U3 RENAME registry_changes removed",
           imp["registry_changes"] == [{"feature_id": old, "change": "removed"}], str(imp["registry_changes"]))
    it = [i for i in imp["items"] if i["key"] == f"feature:{old}"][0]
    expect("FIX12 U3 RENAME item carries registry_change", it.get("registry_change") == "removed", str(it))
    _reach_all(task, imp)
    expect("FIX12 U3 RENAME kept reach -> no registry findings",
           not {"base-keys-mismatch", "registry-key-pruned"} & set(codes(task)), str(codes(task)))
    # tampered impact: registry_changes entry deleted
    path = task / "impact.json"
    good = json.loads(path.read_text(encoding="utf-8"))
    tam = dict(good, registry_changes=[])
    path.write_text(json.dumps(tam), encoding="utf-8")
    expect("FIX12 U3 deleted registry_changes -> base-keys-mismatch", "base-keys-mismatch" in codes(task), str(codes(task)))
    path.write_text(json.dumps(good), encoding="utf-8")
    # pruned reach entry for the renamed base key
    (task / "scope" / "reach.json").write_text(json.dumps({"items": [
        {"key": i["key"], "claimed": False, "source": "mechanical",
         "kept": ({"pruned": "laiath/x.rs:12 unreachable"} if i["key"] == f"feature:{old}" else True)}
        for i in good["items"]]}), encoding="utf-8")
    expect("FIX12 U3 pruned renamed base key -> registry-key-pruned", "registry-key-pruned" in codes(task), str(codes(task)))
    # DEREF: code_ref moved
    _, _, imp = scenario(dict(touch, **{"docs/features/feature-registry.yaml":
                                       reg.replace("drafts/gemma4_mtp.rs", "drafts/elsewhere.rs")}))
    ch = imp["registry_changes"]
    expect("FIX12 U3 DEREF base key present", f"feature:{old}" in keys(imp), str(_fkeys(imp)))
    expect("FIX12 U3 DEREF refs-changed with both ref lists",
           len(ch) == 1 and ch[0]["change"] == "refs-changed" and ch[0]["base_refs"] != ch[0]["head_refs"], str(ch))
    # registry-only edit: files of the feature untouched
    _, _, imp = scenario({"docs/features/feature-registry.yaml": reg.replace("drafts/gemma4_mtp.rs", "drafts/elsewhere.rs")})
    expect("FIX12 U3 registry-only re-point still yields the key", f"feature:{old}" in keys(imp), str(_fkeys(imp)))


def test_fix13_producer() -> None:
    rope = {f"{EB}/layers/rope.rs": "pub fn rope() { 1; }\n"}
    # Goal 4: a non-ASCII path and a path containing ' b/' are listed exactly, never dropped
    uni, sp = f"{CR}/laiath-testkit/src/café.rs", f"{CR}/laiath-testkit/src/x b/y.rs"
    try:
        _, _, imp = scenario({uni: "pub fn a() {}\n", sp: "pub fn b() {}\n"})
        expect("FIX13 U3 non-ASCII and ' b/' paths listed exactly", uni in imp["files"] and sp in imp["files"],
               str(imp["files"]))
    except RuntimeError:
        expect("FIX13 U3 odd paths raise instead of dropping", True)
    # a quoted header (a path with a double quote or control char; cannot be a file name on Windows) raises
    orig_run = pr_impact._run
    pr_impact._run = lambda argv, raw=False: (0, 'diff --git "a/q\\"x.rs" "b/q\\"x.rs"\n@@ -1 +1 @@\n+x\n')
    try:
        pr_impact._diff(Path("."), "a" * 40, "b" * 40)
        got = False
    except RuntimeError as e:
        got = "diff header" in str(e)
    finally:
        pr_impact._run = orig_run
    expect("FIX13 U3 quoted header raises", got)
    # Goal 5: duplicated head id (re-pointed copy, then the unchanged copy) -> change duplicate
    reg = _reg_text()
    repointed = reg.replace("drafts/gemma4_mtp.rs", "drafts/elsewhere.rs")
    dup = repointed + reg.split("features:\n", 1)[1]
    old = "gemma4-mtp-speculative-decoding"
    _, _, imp = scenario({"docs/features/feature-registry.yaml": dup})
    expect("FIX13 U3 duplicate head id listed", imp["registry_changes"] == [{"feature_id": old, "change": "duplicate"}],
           str(imp["registry_changes"]))
    # Goal 7: an item and its reach entry deleted from impact.json -> base-keys-mismatch
    task, _, imp = scenario(rope)
    _reach_all(task, imp)
    path = task / "impact.json"
    expect("FIX13 U3 untampered impact clean", "base-keys-mismatch" not in codes(task), str(codes(task)))
    cut = dict(imp, items=[i for i in imp["items"] if i["key"] != "Gemma4:ar"])
    path.write_text(json.dumps(cut), encoding="utf-8")
    _reach_all(task, cut)
    expect("FIX13 U3 deleted model-path item -> base-keys-mismatch", "base-keys-mismatch" in codes(task),
           str(codes(task)))
    # Goal 8 M13: registry_changes id whose feature item is deleted (probe4 shape)
    task, _, imp = scenario(dict({f"{EB}/drafts/gemma4_mtp.rs": "pub fn draft() { 2; }\n"},
                                 **{"docs/features/feature-registry.yaml": reg.replace(old, "gemma4-mtp-v2")}))
    cut = dict(imp, items=[i for i in imp["items"] if i["key"] != f"feature:{old}"])
    (task / "impact.json").write_text(json.dumps(cut), encoding="utf-8")
    _reach_all(task, cut)
    expect("FIX13 M13 deleted feature item of a registry change -> base-keys-mismatch",
           "base-keys-mismatch" in codes(task), str(codes(task)))
    # Goal 8 M10: `git show` rc 128 after a good rev-parse -> scan raises, check_findings gives base-keys-mismatch
    task, _, imp = scenario(rope)
    _reach_all(task, imp)
    orig = pr_impact._run

    def stub(argv, raw=False):
        if "show" in argv and argv[0] == "git":
            return 128, ""
        return orig(argv, raw=raw)

    pr_impact._run = stub
    try:
        try:
            pr_impact.scan(task)
            raised = False
        except RuntimeError:
            raised = True
        got = codes(task)
    finally:
        pr_impact._run = orig
    expect("FIX13 M10 git show rc 128 -> scan raises", raised)
    expect("FIX13 M10 git show rc 128 -> base-keys-mismatch", "base-keys-mismatch" in got, str(got))


def test_fix14_attributes_cannot_hide_hunks() -> None:
    root = Path(tempfile.mkdtemp(prefix="pri-f14-")).resolve()
    TMPS.append(root)
    git(root, "init", "-q", "-b", "main")
    rel = "laiath/crates/m/src/qwen35.rs"
    _write(root, rel, "pub fn a() {}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD")
    _write(root, ".gitattributes", "*.rs -diff\n")
    _write(root, rel, 'pub fn a() {}\nfn shared_helper_x() {}\nlet v = env::var("LAIATH_FOO");\n')
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "head")
    head = git(root, "rev-parse", "HEAD")
    lines = [ln for h in pr_impact._diff(root, base, head).get(rel, []) for ln in h["lines"]]
    expect("FIX14 U1 hunks hold fn and env::var lines despite `*.rs -diff`",
           any("shared_helper_x" in ln for ln in lines) and any("LAIATH_FOO" in ln for ln in lines), str(lines))
    # MUTANT: the HEAD argv (no --text) is hidden by the attribute, so the row above fails on it
    out = subprocess.run(["git", "-C", str(root), "diff", "-U0", "--no-renames", f"{base}..{head}"],
                         capture_output=True, text=True).stdout
    expect("FIX14 U1 mutant argv (no --text) shows no hunk lines", "shared_helper_x" not in out and "Binary" in out,
           out)


def test_fix16_funcname_attribute_cannot_hide_fn() -> None:
    root = Path(tempfile.mkdtemp(prefix="pri-f16-")).resolve()
    TMPS.append(root)
    git(root, "init", "-q", "-b", "main")
    rel = "laiath/crates/m/src/qwen35.rs"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(b"pub fn shared_helper_x(a: u32) -> u32 {\n    let b = a + 1;\n    b\n}\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD")
    (root / rel).write_bytes(b"pub fn shared_helper_x(a: u32) -> u32 {\n    let b = a + 2;\n    b\n}\n")
    (root / ".gitattributes").write_bytes(b"*.rs diff=tex\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "head")
    head = git(root, "rev-parse", "HEAD")
    ctxs = [h["ctx"] for h in pr_impact._diff(root, base, head).get(rel, [])]
    expect("FIX16 U1 hunk ctx holds fn shared_helper_x despite `*.rs diff=tex`",
           any("fn shared_helper_x" in c for c in ctxs), str(ctxs))
    # MUTANT: the same argv without attr.tree lets the PR's .gitattributes pick the driver
    out = subprocess.run(["git", "-C", str(root), "diff", "-U0", "--no-renames", "--text", "--no-ext-diff",
                          "--no-textconv", f"{base}..{head}"], capture_output=True, text=True).stdout
    hdrs = [ln for ln in out.splitlines() if ln.startswith("@@")]
    expect("FIX16 U1 mutant argv (no attr.tree) hunk header has no shared_helper_x",
           hdrs and all("shared_helper_x" not in ln for ln in hdrs), out)


def test_fix19_separators_no_forged_header() -> None:
    """FIX19 U1/U2: a line-separator char inside one PR line never forges a diff header in `_diff`; a key outside
    the intake files raises. Bounded: 6 separators x 4 git calls, no re-invocation."""
    rel = "laiath/crates/laiath-engine-base/src/model/layers/q.rs"
    hid = 'pub fn hidden() { let m = "qwen35"; std::env::var("LAIATH_FOO").ok(); }'
    for sep in ("\x0c", "\x0b", "\x1c", "\x85", "\u2028", "\r"):
        root = Path(tempfile.mkdtemp(prefix="pri-f19-")).resolve()
        TMPS.append(root)
        git(root, "init", "-q", "-b", "main")
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"fn a() {}\n")
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "base")
        base = git(root, "rev-parse", "HEAD")
        (root / rel).write_bytes(
            f"fn a() {{}}\n// x{sep}+++ b/docs/x.md\n// y{sep}diff --git a/docs/y.md b/docs/y.md\n{hid}\n".encode("utf-8"))
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "head")
        head = git(root, "rev-parse", "HEAD")
        h = pr_impact._diff(root, base, head, [rel])
        hidden = [k for k, hs in h.items() for x in hs for ln in x["lines"] if "hidden" in ln]
        expect(f"FIX19 U1 {sep!r}: hidden line under the .rs path, no docs/ key",
               hidden == [rel] and list(h) == [rel], f"{sorted(h)} {hidden}")
        # NEGATIVE CONTROL: the pre-FIX19 decoding (text mode + splitlines) forges the docs/y.md header
        txt = subprocess.run(["git", "-C", str(root), "-c", "core.quotePath=false",
                              "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904", "diff", "-U0",
                              "--no-renames", "--text", "--no-ext-diff", "--no-textconv", f"{base}..{head}"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        expect(f"FIX19 U1 {sep!r} negative control: text-mode splitlines forges a header",
               any(ln.startswith("diff --git a/docs/y.md") for ln in txt.splitlines()), repr(txt))
        try:
            pr_impact._diff(root, base, head, ["other.rs"])
            raised = False
        except RuntimeError as e:
            raised = "intake file list" in str(e)
        expect(f"FIX19 U2 {sep!r}: an extra key raises", raised)


def test_fix20_hunk_counts() -> None:
    """FIX20 U2: `_diff` counts hunk lines. Bounded: one temp repo, 6 git calls, no re-invocation."""
    expect("FIX20 hunk_counts `@@ -1 +1 @@`", pr_impact.hunk_counts("@@ -1 +1 @@") == (1, 1, 1, ""))
    expect("FIX20 hunk_counts `@@ -0,0 +1,3 @@ fn f`",
           pr_impact.hunk_counts("@@ -0,0 +1,3 @@ fn f") == (1, 0, 3, "fn f"))
    expect("FIX20 hunk_counts not a header", pr_impact.hunk_counts("+++ b/x") is None
           and pr_impact.hunk_counts("@@ garbage") is None)
    root = Path(tempfile.mkdtemp(prefix="pri-f20-")).resolve()
    TMPS.append(root)
    git(root, "init", "-q", "-b", "main")
    rel = "laiath/crates/m/src/q.rs"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(b"fn a() {}\nfn old() {}")  # no final newline in base
    (root / "run.sh").write_bytes(b"echo hi\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    base = git(root, "rev-parse", "HEAD")
    (root / rel).write_bytes(b"fn a() {}\nfn old() {}\n/*\n++x\n-- y\n*/\n")
    (root / "empty.txt").write_bytes(b"")
    git(root, "update-index", "--chmod=+x", "run.sh")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "head")
    head = git(root, "rev-parse", "HEAD")
    h = pr_impact._diff(root, base, head)
    lines = [ln for hs in h.get(rel, []) for ln in hs["lines"]]
    expect("FIX20 U2 hunk lines hold `+++x` and `+-- y` (and the no-newline pair)",
           "+++x" in lines and "+-- y" in lines and "-fn old() {}" in lines and "+fn old() {}" in lines, str(lines))
    expect("FIX20 U2 empty-file add and mode-only change yield no content lines",
           not h.get("empty.txt") and not h.get("run.sh"), str(h))
    # NEGATIVE CONTROL: the pre-FIX20 filter drops `+++x` (the row fails if it keeps it)
    old_kept = [ln for ln in lines if not ln.startswith(("+++", "---"))]
    expect("FIX20 U2 negative control: the old filter drops `+++x`", "+++x" not in old_kept and "+-- y" in old_kept,
           str(old_kept))

    real_run = pr_impact._run
    hdr = "diff --git a/x.rs b/x.rs\n--- a/x.rs\n+++ b/x.rs\n"
    try:
        def fake(text):
            return lambda *a, **k: (0, text)

        def diff_err(text):
            pr_impact._run = fake(text)
            try:
                pr_impact._diff(Path("."), "a" * 40, "b" * 40)
            except RuntimeError as e:
                return str(e)
            return ""

        expect("FIX20 U2 truncated hunk raises RuntimeError",
               "truncated hunk" in diff_err(hdr + "@@ -1,2 +1,2 @@\n a\n-b"))
        expect("FIX20 U2 extra content line raises RuntimeError",
               "hunk count mismatch" in diff_err(hdr + "@@ -1 +1 @@\n-a\n x\n"))
        pr_impact._run = fake(hdr + "@@ -1 +1 @@\n-a\n\\ No newline at end of file\n+b\n\\ No newline at end of file\n")
        got = pr_impact._diff(Path("."), "a" * 40, "b" * 40)
        expect("FIX20 U2 `-old` / `\\` / `+new` / `\\` accepted", got["x.rs"][0]["lines"] == ["-a", "+b"], str(got))
    finally:
        pr_impact._run = real_run


def test_fix4_l7_prunes() -> None:
    pr = lambda cite: {"key": "Gemma4:ar", "claimed": False, "source": "judgement", "kept": {"pruned": cite}}  # noqa: E731
    kept = {"key": "Gemma4:ar", "claimed": False, "source": "mechanical", "kept": True}
    good = pr("laiath/x.rs:12 why")
    expect("L7 [bad prune, good prune] -> prune-no-cite",
           "prune-no-cite" in codes(_task_for_check(["Gemma4:ar"], [pr("bad cite"), good])))
    expect("L7 [good, good] clean", codes(_task_for_check(["Gemma4:ar"], [good, good])) == [])
    expect("L7 [kept, bad prune] clean", codes(_task_for_check(["Gemma4:ar"], [kept, pr("bad")])) == [])


def main() -> int:
    try:
        for t in (test_u1_reach, test_u2_check, test_u3_rv_feeds_reach, test_hg005_set_unrun, test_u4_blind_spots,
                  test_fix4_base_keys, test_fix4_l7_prunes, test_fix12_fail_closed, test_fix12_registry_m3, test_fix13_producer,
                  test_fix14_attributes_cannot_hide_hunks, test_fix16_funcname_attribute_cannot_hide_fn,
                  test_fix19_separators_no_forged_header, test_fix20_hunk_counts):
            t()
    finally:
        os.environ.pop(pr_impact.METADATA_ENV, None)
        for p in TMPS:
            _rm(p)
    if FAILS:
        print("FAILED: " + ", ".join(FAILS))
        return 1
    print("SUITE pr_impact OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
