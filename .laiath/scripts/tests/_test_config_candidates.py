#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/config_candidates.py (V03). Synthetic registries/tasks in temp dirs."""
from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import config_candidates as cc  # noqa: E402

REAL_ROOT = cc.REPO_ROOT


def row(name: str) -> None:
    print(f"config_candidates {name} ok")


def write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def make_root(tmp: Path, feats: dict, props: dict, touch=True) -> Path:
    """feats: id -> list of code_refs (None = no evidence); props: id -> list of code_refs. Creates existing refs."""
    lines = ["features:"]
    for fid, refs in feats.items():
        lines.append(f"  - feature_id: {fid}")
        if refs is not None:
            lines.append("    evidence:")
            lines.append("      code_refs:")
            for r in refs:
                lines.append(f"        - {r}")
    write(tmp / cc.REGISTRY_REL, "\n".join(lines) + "\n")
    plist = [{"id": pid, "label": pid, "kind": "platform", "code_refs": refs, "applies_if": "x",
              "added_by": "t"} for pid, refs in props.items()]
    write(tmp / cc.PROPERTIES_REL, json.dumps({"schema": "laiath.platform-properties/v1",
                                                "engine_roots": ["x/"], "properties": plist}))
    if touch:
        for refs in list(feats.values()) + list(props.values()):
            for r in refs or []:
                if r.endswith("/"):
                    (tmp / r).mkdir(parents=True, exist_ok=True)
                else:
                    write(tmp / r, "")
    return tmp


PLAN = """# Plan
## Ledger
| ID | Req | Deliverable | WP | Files | Cases |
|----|-----|-------------|----|-------|-------|
| R1 | thing | D1 | WP1 | `x/led.py`, `x/dir2/{p,q}.py` | V01 |
| R2 | other | D2 | WP2 | G:/other/ci/File.groovy | V02 |
## Other
| R9 | nope | D9 | WP9 | `not/this.py` | V09 |
"""

BRIEF = """# WP1
## Goal
Edits `not/in/goal.py` somewhere.
## Files
- `x/brief_a.py` - new, mentions `not/desc.py`
- `x/brief_b.py` - second
## Contracts
- `not/contract.py` is read only
Scope additions: `x/extra.py`, `x/{e1,e2}.py`
"""


def test_touched_forms() -> None:
    with tempfile.TemporaryDirectory() as d:
        task = Path(d)
        write(task / "plan.md", PLAN)
        write(task / "wp" / "WP1.md", BRIEF)
        got = cc.touched_files(task)
    want = ["x/led.py", "x/dir2/p.py", "x/dir2/q.py", "G:/other/ci/File.groovy",
            "x/brief_a.py", "x/brief_b.py", "x/extra.py", "x/e1.py", "x/e2.py"]
    assert sorted(got) == sorted(want), got
    row("touched-forms")


def test_match_forms() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d), {"f-a": ["x/a.rs"], "f-b": ["x/dir/"]}, {"p-u": ["x/u.rs"]})
        ids = lambda t: sorted(c["id"] for c in cc.candidates(t, root))  # noqa: E731
        assert ids(["x/a.rs", "x/dir/b.rs", "y/c.py"]) == ["f-a", "f-b"], ids(["x/a.rs", "x/dir/b.rs", "y/c.py"])
        assert ids(["x/"]) == ["f-a", "f-b", "p-u"], ids(["x/"])
        srcs = {c["id"]: c["source"] for c in cc.candidates(["x/"], root)}
        assert srcs == {"f-a": "feature", "f-b": "feature", "p-u": "property"}, srcs
    row("match-forms")


def test_unmapped() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d), {"f-ok": ["x/a.rs"], "f-none": None, "f-empty": []}, {})
        assert cc.unmapped_features(root) == ["f-none", "f-empty"], cc.unmapped_features(root)
        task = write(root / "task" / "plan.md", PLAN).parent
        saved = cc.REPO_ROOT
        cc.REPO_ROOT = root
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cc.main([str(task)])
        finally:
            cc.REPO_ROOT = saved
        assert "UNMAPPED-FEATURES 2: f-none f-empty" in out.getvalue().splitlines(), out.getvalue()
    row("unmapped")


def run_cli(*args: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, str(SCRIPTS / "config_candidates.py"), *args],
                       capture_output=True, text=True, cwd=str(REAL_ROOT))
    return r.returncode, r.stdout


def test_check_registry() -> None:
    errs = [ln for ln in cc.check_registry(REAL_ROOT) if not ln.startswith("STALE-REF")]
    assert not errs, errs
    code, out = run_cli("--check-registry")
    assert code == 0 and "REGISTRY ok" in out, (code, out)
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d), {"f-dup": ["x/a.rs"], "f-miss": ["x/gone.rs"], "shared": ["x/a.rs"]},
                         {"p1": ["x/p.rs"], "shared": ["x/p.rs"], "p-gone": ["x/nope.rs"]}, touch=True)
        # duplicate property id: append a second p1 entry
        pp = root / cc.PROPERTIES_REL
        data = json.loads(pp.read_text(encoding="utf-8"))
        data["properties"].append(dict(data["properties"][0]))
        pp.write_text(json.dumps(data), encoding="utf-8")
        (root / "x" / "gone.rs").unlink(missing_ok=True)
        (root / "x" / "nope.rs").unlink(missing_ok=True)
        lines = cc.check_registry(root)
        errs = [ln for ln in lines if not ln.startswith("STALE-REF")]
        assert any("duplicate property id p1" in e for e in errs), lines
        assert any("property id shared equals a feature_id" in e for e in errs), lines
        assert any("p-gone" in e and "missing" in e for e in errs), lines
        assert "STALE-REF f-miss x/gone.rs" in lines, lines
        assert not any("f-miss" in e for e in errs), lines
        assert "f-miss" in cc.unmapped_features(root)
        saved = cc.REPO_ROOT
        cc.REPO_ROOT = root
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                assert cc.main(["--check-registry"]) == 1
        finally:
            cc.REPO_ROOT = saved
        # only a stale feature ref: warning, exit 0
        root2 = make_root(Path(d) / "r2", {"f-miss": ["x/gone.rs"]}, {"p1": ["x/p.rs"]})
        (root2 / "x" / "gone.rs").unlink(missing_ok=True)
        cc.REPO_ROOT = root2
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                assert cc.main(["--check-registry"]) == 0
        finally:
            cc.REPO_ROOT = saved
    row("check-registry")


def test_no_literal_ids() -> None:
    import yaml

    src = (SCRIPTS / "config_candidates.py").read_text(encoding="utf-8")
    reg = yaml.safe_load((REAL_ROOT / cc.REGISTRY_REL).read_text(encoding="utf-8"))
    ids = [f["feature_id"] for f in reg["features"]]
    ids += [p["id"] for p in json.loads((REAL_ROOT / cc.PROPERTIES_REL).read_text(encoding="utf-8"))["properties"]]
    assert ids
    for i in ids:
        assert not re.search(r"""["']""" + re.escape(i) + r"""["']""", src), f"literal id in source: {i}"
    row("no-literal-ids")


def test_diff_mode() -> None:
    env_git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    with tempfile.TemporaryDirectory() as d:
        root = make_root(Path(d), {"f-a": ["x/a.rs"], "f-b": ["x/dir/"]}, {})
        write(root / "x" / "dir" / "b.rs", "one\n")
        task = root / "task"
        write(task / "plan.md", PLAN.replace("`x/led.py`, `x/dir2/{p,q}.py`", "`x/a.rs`"))
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        subprocess.run(env_git + ["commit", "-q", "-m", "base"], cwd=root, check=True)
        base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
        write(root / "x" / "dir" / "b.rs", "two\n")
        saved = cc.REPO_ROOT
        cc.REPO_ROOT = root
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert cc.main([str(task), "--diff", base]) == 0
            plain = io.StringIO()
            with contextlib.redirect_stdout(plain):
                assert cc.main([str(task)]) == 0
        finally:
            cc.REPO_ROOT = saved
        lines = out.getvalue().splitlines()
        assert any(ln.startswith("CANDIDATE f-b ") for ln in lines), lines
        assert "TOUCHED-DIFF 1" in lines, lines
        assert any(ln.startswith("CANDIDATE f-a ") for ln in plain.getvalue().splitlines()), plain.getvalue()
        assert not any(ln.startswith("CANDIDATE f-b ") for ln in plain.getvalue().splitlines()), plain.getvalue()
    row("diff-mode")


def main() -> int:
    for t in (test_touched_forms, test_match_forms, test_unmapped, test_check_registry,
              test_no_literal_ids, test_diff_mode):
        t()
    print("ALL SUITES OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
