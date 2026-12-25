#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V14 (WP6c part): epic.py shared-decisions copy-down, drift checks, --refresh-shared, thin parent plan.
Plain script: `python .laiath/scripts/tests/_test_epic_split.py`. Every subprocess is a single bounded call
(no loops that spawn, no re-invocation); each test builds its own temp repo."""
import json
import sys
import tempfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import epic  # noqa: E402
from _test_epic import expect, setup, stage_dirs  # noqa: E402

S1 = "SENTINEL-S1-SHARED"
S2 = "SENTINEL-S2-OUTSIDE"


def plan_text(shared=S1, extra_shared="", order=None, trailing_nl=True):
    secs = {
        "Roadmap": f"{S2} roadmap table",
        "Shared decisions": f"{shared}\n- [epic-invariant] keep slot pool{extra_shared}",
        "Baseline inheritance": "each stage measures its own baselines",
        "Platform data": "platforms: toy",
        "Stage exit rule": f"{S2} fill handoff",
    }
    order = order or list(secs)
    text = "# Parent plan\n\n" + "\n\n".join(f"## {n}\n{secs[n]}" for n in order)
    return text + ("\n" if trailing_nl else "")


def write_plan(parent: Path, text: str, crlf=False):
    data = text.replace("\n", "\r\n") if crlf else text
    (parent / "plan.md").write_bytes(data.encode("utf-8"))


def make_epic(tmp: Path, text=None):
    env, root, parent, parent_rel, _ = setup(tmp)
    if text is not None:
        write_plan(parent, text)
    cp = env.epic("confirm", parent_rel, "--by", "user")
    expect(cp.returncode == 0, f"confirm: {cp.stderr}")
    cp = env.epic("create", parent_rel)
    return env, root, parent, parent_rel, cp


def handoff(parent: Path):
    return json.loads((parent / "handoff.json").read_text(encoding="utf-8"))


def validate(env, parent_rel):
    cp = env.epic("validate", parent_rel)
    return cp.returncode, cp.stderr


def test_shared_decisions():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), plan_text())
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        dirs = stage_dirs(root, parent)
        expect(len(dirs) == 3, "three children")
        for sid, d in dirs.items():
            prd = (d / "prd.md").read_text(encoding="utf-8")
            expect(epic.FROZEN_HEADING in prd, f"{sid} prd has frozen heading")
            expect(S1 in prd and S2 not in prd, f"{sid} prd: S1 in, S2 out")
            expect("## Roadmap" not in prd and "## Stage exit rule" not in prd, f"{sid}: only 3 sections copied")
            ctx = epic.render_stage_context(d)
            expect(S1 in ctx and S2 not in ctx, f"{sid} render_stage_context: S1 in, S2 out")
        h = handoff(parent)
        expect(len(h.get("shared_sha", "")) == 12, "root shared_sha")
        expect(all(e.get("shared_sha") == h["shared_sha"] for e in h["stages"]), "entry shared_sha")
    print("epic shared-decisions ok")


def test_no_plan():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t))
        expect(cp.returncode == 0, f"create without plan: {cp.stderr}")
        expect("shared" in cp.stderr, "stderr warning")
        for sid, d in stage_dirs(root, parent).items():
            expect("(none recorded)" in (d / "prd.md").read_text(encoding="utf-8"), f"{sid} none recorded")
    print("epic no-plan ok")


def test_shared_drift():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), plan_text())
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        code, err = validate(env, rel)
        expect(code == 0, f"validate after create: {err}")
        write_plan(parent, plan_text(shared="EDITED-SHARED"))
        code, err = validate(env, rel)
        expect(code == 1 and "shared-decisions-drift" in err, f"drift after edit: {code} {err}")
    print("epic shared-drift ok")


def test_section_edges():
    shas = []
    extra = ("\n### Subheading\nsub body SUBTEXT\n```\n## Platform data\nfenced FENCETEXT\n```")
    with tempfile.TemporaryDirectory() as t:
        text = plan_text(extra_shared=extra, order=["Roadmap", "Shared decisions", "Baseline inheritance",
                                                    "Stage exit rule", "Platform data"], trailing_nl=False)
        text = text.replace("## Stage exit rule", "## Shared decisions and more\nSUFFIXTEXT\n\n## Stage exit rule")
        env, root, parent, rel, cp = make_epic(Path(t), text)
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        for sid, d in stage_dirs(root, parent).items():
            prd = (d / "prd.md").read_text(encoding="utf-8")
            for needle in ("SUBTEXT", "FENCETEXT", "### Subheading", "platforms: toy", S1):
                expect(needle in prd, f"{sid} prd has {needle}")
            expect("SUFFIXTEXT" not in prd and S2 not in prd, f"{sid} nothing outside copied")
            expect(prd.rstrip("\n").endswith("platforms: toy"), f"{sid} last section copied intact")
        shas.append(handoff(parent)["shared_sha"])
    with tempfile.TemporaryDirectory() as t:
        text = plan_text(extra_shared=extra, order=["Platform data", "Stage exit rule", "Baseline inheritance",
                                                    "Shared decisions", "Roadmap"])
        env, root, parent, rel, cp = make_epic(Path(t), text)
        expect(cp.returncode == 0, f"create (reordered): {cp.stderr}")
        shas.append(handoff(parent)["shared_sha"])
    expect(shas[0] == shas[1], f"sha order independent: {shas}")
    print("epic section-edges ok")


def test_hash_stable():
    with tempfile.TemporaryDirectory() as t:
        text = plan_text()
        env, root, parent, rel, cp = make_epic(Path(t), text)
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        write_plan(parent, text, crlf=True)
        code, err = validate(env, rel)
        expect(code == 0, f"CRLF: {err}")
        ws = text.replace(S1, S1 + "   \t").replace("keep slot pool", "keep slot pool  ")
        ws = ws.replace("platforms: toy", "platforms: toy\n   \n\n")
        write_plan(parent, ws)
        code, err = validate(env, rel)
        expect(code == 0, f"trailing whitespace: {err}")
        write_plan(parent, text.replace(f"{S2} roadmap table", "other table").replace(f"{S2} fill handoff", "x"))
        code, err = validate(env, rel)
        expect(code == 0, f"roadmap/stage-exit edit: {err}")
        write_plan(parent, text.replace("keep slot pool", "drop slot pool"))
        code, err = validate(env, rel)
        expect(code == 1 and "shared-decisions-drift" in err, f"inside edit: {code} {err}")
    print("epic hash-stable ok")


def test_child_tamper():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), plan_text())
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        code, err = validate(env, rel)
        expect(code == 0, f"clean: {err}")
        d = stage_dirs(root, parent)["S2"]
        prd = d / "prd.md"
        prd.write_text(prd.read_text(encoding="utf-8").replace(S1, "TAMPERED"), encoding="utf-8")
        code, err = validate(env, rel)
        expect(code == 1 and "shared-decisions-child-drift S2" in err, f"tamper: {code} {err}")
        expect("child-drift S1" not in err and "child-drift S3" not in err, f"only S2 named: {err}")
        expect("shared-decisions-drift:" not in err, "parent not drifted")
    print("epic child-tamper ok")


def test_refresh_shared():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), plan_text())
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        dirs = stage_dirs(root, parent)
        h = handoff(parent)
        h["stages"][0]["status"] = "completed"
        (parent / "handoff.json").write_text(json.dumps(h), encoding="utf-8")
        before = {s: (d / "prd.md").read_text(encoding="utf-8") for s, d in dirs.items()}
        old_sha = h["shared_sha"]
        tasks_before = sorted(p.name for p in (root / ".laiath" / "tasks").iterdir())
        write_plan(parent, plan_text(shared="REFRESHED-SHARED"))
        cp = env.epic("create", rel, "--refresh-shared")
        expect(cp.returncode == 0, f"refresh: {cp.stderr}")
        expect(sorted(p.name for p in (root / ".laiath" / "tasks").iterdir()) == tasks_before, "no task created")
        after = {s: (d / "prd.md").read_text(encoding="utf-8") for s, d in dirs.items()}
        expect(after["S1"] == before["S1"], "done child prd unchanged")
        for s in ("S2", "S3"):
            cut = before[s].index(epic.FROZEN_HEADING)
            expect(after[s][:cut] == before[s][:cut], f"{s} bytes before frozen heading unchanged")
            expect("REFRESHED-SHARED" in after[s] and S1 not in after[s], f"{s} frozen text refreshed")
        h2 = handoff(parent)
        expect(h2["stages"][0]["shared_sha"] == old_sha, "done entry sha unchanged")
        expect(h2["shared_sha"] != old_sha, "root sha updated")
        expect(all(e["shared_sha"] == h2["shared_sha"] for e in h2["stages"][2:] if e["task"] is not None), "rewritten entries updated")
        code, err = validate(env, rel)
        expect(code == 0, f"validate after refresh: {err}")
    print("epic refresh-shared ok")


def test_no_plan_later():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t))
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        h = handoff(parent)
        expect("shared_sha" not in h and all("shared_sha" not in e for e in h["stages"]), "shared_sha absent")
        code, err = validate(env, rel)
        expect(code == 0, f"validate before plan: {err}")
        write_plan(parent, plan_text())
        code, err = validate(env, rel)
        expect(code == 0, f"validate after plan added: {err}")
    print("epic no-plan-later ok")


def sized_plan(nbytes: int) -> str:
    base = plan_text(trailing_nl=False)
    pad = nbytes - len(base.encode("utf-8"))
    expect(pad >= 2, "base plan small enough to pad")
    text = base.replace("platforms: toy", "platforms: toy", 1) + "\n" + "a" * (pad - 1)
    expect(len(text.encode("utf-8")) == nbytes, "exact size")
    return text


def test_parent_plan_size():
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), plan_text())
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        # padding goes after the last section (Stage exit rule is last in plan_text), shared text unchanged
        write_plan(parent, sized_plan(8193))
        code, err = validate(env, rel)
        expect(code == 1 and "parent-plan-thick" in err, f"8193: {code} {err}")
        write_plan(parent, sized_plan(8193), crlf=True)
        code, err = validate(env, rel)
        expect(code == 1 and "parent-plan-thick" in err, f"8193 CRLF: {code} {err}")
        write_plan(parent, sized_plan(8192))
        code, err = validate(env, rel)
        expect(code == 0, f"8192: {err}")
        write_plan(parent, sized_plan(8190), crlf=True)
        code, err = validate(env, rel)
        expect(code == 0, f"8190 LF bytes in CRLF form counts LF-normalised: {err}")
        write_plan(parent, plan_text().replace("## Stage exit rule", "## Stage exit"))
        code, err = validate(env, rel)
        expect(code == 1 and "parent-plan-heading" in err, f"missing heading: {code} {err}")
    with tempfile.TemporaryDirectory() as t:
        env, root, parent, rel, cp = make_epic(Path(t), "# P\n\n## Shared decisions\nonly one heading\n")
        expect(cp.returncode == 1 and "parent-plan-heading" in cp.stderr, f"create refuses thin plan: {cp.stderr}")
    print("epic parent-plan-size ok")


def main() -> int:
    test_shared_decisions()
    test_no_plan()
    test_shared_drift()
    test_section_edges()
    test_hash_stable()
    test_child_tamper()
    test_refresh_shared()
    test_no_plan_later()
    test_parent_plan_size()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
