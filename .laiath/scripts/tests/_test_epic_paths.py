#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3c: goal-story end-to-end test of a feature-enable path epic in a temp repo, through the real CLIs
(scope_validate.py, epic.py, stage_io.py). Plain script: `python .laiath/scripts/tests/_test_epic_paths.py`.
Every subprocess is a single bounded call (timeout 120); no loops that spawn, no re-invocation."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from _test_epic import expect, make_repo, Env, session_dirs  # noqa: E402
import _test_scope_validate as tsv  # noqa: E402

SESSIONS = [("S1", "quality"), ("S1", "perf"), ("S2", "quality"), ("S2", "perf"), ("S3", "quality"),
            ("S3", "perf")]


def run_cli(root: Path, script: str, *args: str):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_REF_REPOS")}
    return subprocess.run([sys.executable, str(root / ".laiath" / "scripts" / script), *args], cwd=root,
                          capture_output=True, text=True, env=env, timeout=120)


def fe_scope(prd_text: str) -> dict:
    # a post-cutoff task: v2 schema and a gguf_analysis decision, plus the path roadmap under test
    sc = tsv.v2_fixture()
    sc["roadmap"] = tsv._path_scope()["roadmap"]
    sc["gguf_analysis"] = "none"
    sc["task_type"] = "feature-enable"
    sc["capabilities_subject"] = {"kind": "feature", "id": "toy-feature"}
    sc["feature_modules"] = ["offload", "kv_cache"]
    sc["prd_sha256"] = hashlib.sha256(prd_text.encode("utf-8")).hexdigest()
    return sc


def write_scope(parent: Path, sc: dict):
    (parent / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")


def variant(sc: dict) -> dict:
    sc = json.loads(json.dumps(sc))
    sc["roadmap"].pop(1)
    sc["roadmap"][1]["depends_on"] = ["S1"]
    sc["roadmap"][1]["path_parts"] = ["cb_ar"]
    sc["paths_dropped"] = [{"path": "spec_solo", "reason": "model has no draft head"}]
    return sc


def git_commit(root: Path) -> str:
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "--allow-empty", "-q", "-m",
                    "stage 1"], cwd=root, check=True, timeout=120)
    cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True,
                        timeout=120)
    return cp.stdout.strip()


def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        root = make_repo(tmp)
        # registry files the fixture's feature ids resolve against (same stubs as _test_scope_validate.make_root)
        (root / "docs" / "features").mkdir(parents=True, exist_ok=True)
        (root / "docs" / "features" / "platform-properties.json").write_text(json.dumps(tsv.PROPS), encoding="utf-8")
        (root / "docs" / "features" / "feature-registry.yaml").write_text(
            "features:\n" + "".join(f"  - feature_id: {f}\n    x: 1\n" for f in ("hierarchical-kv", "gdn-hybrid")),
            encoding="utf-8")
        env = Env(root, tmp / "stub.log")
        cp = env.task("create", "Toy FE epic", "--slug", "toy-fe", "--assignee", "tester")
        expect(cp.returncode == 0, f"parent create: {cp.stderr}")
        parent_rel = cp.stdout.strip().splitlines()[-1]
        parent = root / parent_rel
        prd_text = (tsv.R17 / "prd.md").read_text(encoding="utf-8")
        (parent / "prd.md").write_bytes(prd_text.encode("utf-8"))
        (parent / "scope").mkdir(parents=True, exist_ok=True)
        tj = json.loads((parent / "task.json").read_text(encoding="utf-8"))
        tj["createdTs"] = "2026-11-03T00:00:00Z"
        tj.setdefault("meta", {})["task_type"] = "feature-enable"
        (parent / "task.json").write_text(json.dumps(tj), encoding="utf-8")

        # 1. FE scope with the three paths
        sc = fe_scope(prd_text)
        write_scope(parent, sc)
        cp = run_cli(root, "scope_validate.py", parent_rel)
        expect(cp.returncode == 0, f"scope_validate main: {cp.stdout}{cp.stderr}")

        # 2. variant (spec_solo dropped) valid; same scope without roadmap names scope-path-cover
        write_scope(parent, variant(sc))
        cp = run_cli(root, "scope_validate.py", parent_rel)
        expect(cp.returncode == 0, f"scope_validate variant: {cp.stdout}{cp.stderr}")
        neg = json.loads(json.dumps(sc))
        neg.pop("roadmap")
        write_scope(parent, neg)
        cp = run_cli(root, "scope_validate.py", parent_rel)
        expect(cp.returncode != 0 and "scope-path-cover" in cp.stdout + cp.stderr,
               f"no-roadmap must name scope-path-cover: {cp.returncode} {cp.stdout}{cp.stderr}")
        write_scope(parent, sc)
        print("epic-paths scope ok")

        # 3. confirm, create, prompts, stage_io produces, validate
        cp = env.epic("confirm", parent_rel, "--by", "user")
        expect(cp.returncode == 0, f"confirm: {cp.stderr}")
        cp = env.epic("create", parent_rel)
        expect(cp.returncode == 0, f"create: {cp.stderr}")
        h = json.loads((parent / "handoff.json").read_text(encoding="utf-8"))
        expect(len([e for e in h["stages"] if e["task"] is not None]) == 6, "six children")
        sd = session_dirs(root, parent)
        expect(sorted(sd) == sorted(SESSIONS), f"sessions {sorted(sd)}")
        text = (parent / "session-prompts.md").read_text(encoding="utf-8")
        heads = re.findall(r"^## Session (\d+)/6: (S\d \w+)$", text, re.M)
        expect(heads == [(str(k), f"{s} {q}") for k, (s, q) in enumerate(SESSIONS, 1)], f"prompt headings {heads}")
        blocks = re.split(r"^## Session ", text, flags=re.M)[1:]
        for b in blocks:
            i, j = b.find("epic.py context"), b.find("task.py start")
            expect(0 <= i < j, f"context before start in block {b.splitlines()[0]}")
        cp = run_cli(root, "stage_io.py", "check", "S5", parent_rel, "--kind", "produces")
        expect(cp.returncode == 0, f"stage_io S5 produces: {cp.stdout}{cp.stderr}")
        cp = env.epic("validate", parent_rel)
        expect(cp.returncode == 0, f"validate: {cp.stderr}")
        print("epic-paths create ok")

        # 4. out-of-order context exits 3 and leaves .current-task alone
        cur = root / ".laiath" / ".current-task"
        before = cur.read_bytes() if cur.exists() else None
        s1, s2 = sd[("S1", "quality")], sd[("S1", "perf")]
        cp = env.epic("context", s2.relative_to(root).as_posix())
        expect(cp.returncode == 3, f"context session 2 before session 1 exit: {cp.returncode} {cp.stdout}{cp.stderr}")
        after = cur.read_bytes() if cur.exists() else None
        expect(before == after, ".current-task changed by context")

        # 5. stage-exit session 1
        sha = git_commit(root)
        cp = env.epic("stage-exit", s1.relative_to(root).as_posix(), "--commit", sha)
        expect(cp.returncode == 0, f"stage-exit S1: {cp.stdout}{cp.stderr}")
        expect("session 2/6" in cp.stdout, f"stage-exit names prompt 2: {cp.stdout!r}")
        meta = json.loads((s2 / "task.json").read_text(encoding="utf-8"))["meta"]
        expect(meta.get("base_commit") == sha, f"session 2 base_commit {meta.get('base_commit')} != {sha}")

        # 6. context of session 2
        cp = env.epic("context", s2.relative_to(root).as_posix())
        expect(cp.returncode == 0, f"context session 2: {cp.returncode} {cp.stdout}{cp.stderr}")
        for needle in ("Stage session flow:", "## Path", "- score total:"):
            expect(needle in cp.stdout, f"context output lacks {needle!r}")
        print("epic-paths sessions ok")

        # 7. perf prds
        p2 = (sd[("S2", "perf")] / "prd.md").read_text(encoding="utf-8")
        for needle in ("perf-sweep", "fe-path-spec-solo-speedup"):
            expect(needle in p2, f"S2 perf prd lacks {needle}")
        p3 = (sd[("S3", "perf")] / "prd.md").read_text(encoding="utf-8")
        for needle in ("fe-path-cb-scaling", "fe-path-cb-spec-fused-verify"):
            expect(needle in p3, f"S3 perf prd lacks {needle}")
        print("epic-paths perf-prd ok")
    print("ALL OK")


if __name__ == "__main__":
    main()
