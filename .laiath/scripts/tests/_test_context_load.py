#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP15 / C-11 / PROP-01 / PROP-02: decoupled SessionStart workflow context by task type.

Verifies:
- session-start.py emits reproducible operational blocks (<= 8,500 chars) without <workflow>
- inject-workflow-context.py emits bounded <workflow> slices (<= 8,500 chars total, <= 7,500 chars per slice)
  for all task types (heavy, light, untyped, unknown), plus <enable-flow> on heavy/untyped tasks and
  omitting <enable-flow> on light tasks, plus <skill-index> pointers
- context_load.py renders every configured type and untyped/unknown fallback within <= 7,500 chars (0 full:true)
  while `more <topic>` still retrieves omitted headings in full.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OP_HOOK = REPO / ".claude" / "hooks" / "session-start.py"
WF_HOOK = REPO / ".claude" / "hooks" / "inject-workflow-context.py"
CL = REPO / ".laiath" / "scripts" / "context_load.py"
LIGHT = ("debug", "doc", "experiment")
HEAVY = ("model-enable", "feature-enable", "bogus-type")
SLICE_MAX_CHARS = 7500
HOOK_MAX_CHARS = 8500


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def run_hook(hook: Path, proj: Path, task) -> str:
    cur = proj / ".laiath" / ".current-task"
    if task is None:
        cur.unlink(missing_ok=True)
    else:
        cur.write_text(task, encoding="utf-8")
    env = os.environ.copy()
    env["CLAUDE_PROJECT_DIR"] = str(proj)
    for k in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE", "LAIATH_HEADLESS_GOAL", "LAIATH_CONTEXT_TYPES"):
        env.pop(k, None)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([sys.executable, "-I", "-S", str(hook)], input='{"source":"compact"}', capture_output=True,
                       text=True, encoding="utf-8", timeout=60, env=env)
    assert r.returncode == 0, f"hook exit {r.returncode}: {r.stderr}"
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def cli(*args, **kw):
    return subprocess.run([sys.executable, str(CL), *args], capture_output=True, text=True,
                          encoding="utf-8", timeout=60, **kw)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        proj = tmp / "proj"
        (proj / ".laiath" / "tasks").mkdir(parents=True)
        (proj / ".laiath" / "workflow.md").write_bytes((REPO / ".laiath" / "workflow.md").read_bytes())
        (proj / ".laiath" / "context-types.json").write_bytes((REPO / ".laiath" / "context-types.json").read_bytes())
        (proj / ".laiath" / "reference-repos.json").write_text("{}", encoding="utf-8")
        wf = (proj / ".laiath" / "workflow.md").read_text(encoding="utf-8")
        tasks = proj / ".laiath" / "tasks"
        for name, meta in [("untyped-t", None), ("empty-meta-t", {})] + \
                [(f"{t}-t", {"task_type": t}) for t in HEAVY + LIGHT]:
            d = tasks / name
            d.mkdir()
            td = {"title": name, "status": "in_progress"}
            if meta is not None:
                td["meta"] = meta
            (d / "task.json").write_text(json.dumps(td), encoding="utf-8")

        # 1. Operational + workflow hooks stay reproducible and <= 8,500 chars across heavy/untyped scenarios
        scenarios = [None, "no-such-task", "untyped-t", "empty-meta-t"] + [f"{t}-t" for t in HEAVY]
        for sc in scenarios:
            op1 = run_hook(OP_HOOK, proj, sc)
            op2 = run_hook(OP_HOOK, proj, sc)
            assert sha(op1) == sha(op2), f"session-start output not reproducible for {sc}"
            assert len(op1) <= HOOK_MAX_CHARS and "<workflow>\n" not in op1, f"session-start invalid for {sc}"

            w1 = run_hook(WF_HOOK, proj, sc)
            w2 = run_hook(WF_HOOK, proj, sc)
            assert sha(w1) == sha(w2), f"inject-workflow-context not reproducible for {sc}"
            assert len(w1) <= HOOK_MAX_CHARS, f"inject-workflow-context > {HOOK_MAX_CHARS} chars for {sc}: {len(w1)}"
            assert wf not in w1, f"full 50KB workflow.md leaked for {sc}"
            assert "<workflow>" in w1 and "<enable-flow>" in w1 and "<skill-index>" in w1, f"missing blocks for {sc}"
        print("heavy/untyped decoupled & bounded ok")

        # 2. Light task types omit <enable-flow>, render exact slice, and stay <= 7,500 / 8,500 chars
        req = {"debug": ["## Quick Start", "### Lite Tasks", "### Rule 4"], "doc": ["## Quick Reference", "### Rule 1"],
               "experiment": ["### Rule 3", "## Workflow Overview"]}
        for t in LIGHT:
            out = run_hook(WF_HOOK, proj, f"{t}-t")
            assert wf not in out and "<enable-flow>" not in out, f"{t}: unexpected enable-flow or full workflow"
            assert "<workflow>" in out and "</workflow>" in out and len(out) <= HOOK_MAX_CHARS
            for h in req[t]:
                assert h in out, f"{t}: missing heading {h}"
            rendered = cli("render", t, "--state-dir", str(proj / ".laiath")).stdout.strip()
            assert len(rendered) <= SLICE_MAX_CHARS, f"{t}: slice {len(rendered)} > {SLICE_MAX_CHARS}"
            assert out.split("<workflow>")[1].split("</workflow>")[0].strip() == rendered
        print("light bounded slices ok")

        # 3. Every type in context-types.json has zero full:true and renders <= 7,500 chars
        data = json.loads((REPO / ".laiath" / "context-types.json").read_text(encoding="utf-8"))
        for tname, tcfg in data["types"].items():
            assert not tcfg.get("full"), f"{tname}: full:true is prohibited"
            r = cli("render", tname, "--state-dir", str(proj / ".laiath"))
            assert r.returncode == 0 and len(r.stdout) <= SLICE_MAX_CHARS, (tname, len(r.stdout))

        # 4. Data-only custom type edit of a copy of context-types.json
        data["types"]["research"] = {"headings": ["## Summary", "### Rule 2"], "files": []}
        copy = tmp / "types-copy.json"
        copy.write_text(json.dumps(data), encoding="utf-8")
        r = cli("render", "research", "--types", str(copy), "--state-dir", str(proj / ".laiath"))
        assert r.returncode == 0 and "## Summary" in r.stdout and "### Rule 2" in r.stdout and \
            len(r.stdout) < len(wf) * 0.2, r.stderr
        print("sixth type data-only ok")

        # 5. Unknown type falls back to bounded startup slice (<= 7,500 chars, not raw 50KB workflow.md)
        r = cli("render", "no-such-type", "--state-dir", str(proj / ".laiath"))
        startup_r = cli("render", "startup", "--state-dir", str(proj / ".laiath"))
        assert r.returncode == 0 and len(r.stdout) <= SLICE_MAX_CHARS and r.stdout == startup_r.stdout

        # 6. `more <topic>` returns omitted sections in full; unknown topic exits 2 with topic list
        light = cli("render", "debug", "--state-dir", str(proj / ".laiath")).stdout
        r = cli("more", "Session End", "--state-dir", str(proj / ".laiath"))
        assert r.returncode == 0 and r.stdout.strip() and "Pre-end Checklist" in r.stdout \
            and "Pre-end Checklist" not in light
        r = cli("more", "no-such-topic", "--state-dir", str(proj / ".laiath"))
        assert r.returncode == 2 and "Session End" in r.stdout and "architecture" in r.stdout, (r.returncode, r.stdout[:200])
        print("more topic ok")

    print("context byte-equal ok")
    return 0


def test_context_load():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
