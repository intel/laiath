#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for plan-write-gate.py. Run directly; exits non-zero on failure."""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
HOOK = HERE / ".." / "plan-write-gate.py"
REPO_ROOT = HERE / ".." / ".." / ".."
PY = os.environ.get("PYTHON", sys.executable)


_DEFAULT_ROOT: Path | None = None


def _default_root() -> Path:
    """One temp project root (a `.laiath` folder, no task files) shared by every call that names no root."""
    global _DEFAULT_ROOT
    if _DEFAULT_ROOT is None:
        _DEFAULT_ROOT = _temp_root(with_file=False)
    return _DEFAULT_ROOT


def _real_deny_count() -> int:
    """Count plan-write-gate hook.deny lines in the real checkout (a concurrent writer may leave a partial line)."""
    p = REPO_ROOT / ".laiath" / "telemetry" / "events.ndjson"
    if not p.exists():
        return 0
    n = 0
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("event_name") == "hook.deny" and row.get("hook") == "plan-write-gate":
            n += 1
    return n


def _run(agent_type: str | None, tool_name: str, tool_input: dict, root: Path | None = None,
         agent_id: str | None = None, extra_env: dict | None = None) -> tuple[int, str]:
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool_name, "tool_input": tool_input}
    if agent_type is not None:
        payload["agent_type"] = agent_type
    if agent_id is not None:
        payload["agent_id"] = agent_id
    env = os.environ.copy()
    # Never the real checkout: a deny line (record_deny) goes to `<root>/.laiath/telemetry/`, and a run of this
    # suite must not write telemetry into the tree under test.
    env["CLAUDE_PROJECT_DIR"] = str((root or _default_root()).resolve())
    if extra_env:
        env.update(extra_env)
    env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(tempfile.gettempdir(), "laiath-pwg-test-hook-errors.jsonl")
    proc = subprocess.run(
        [PY, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True, text=True, env=env, encoding="utf-8",
    )
    return proc.returncode, proc.stdout


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _decision(out: str) -> str | None:
    if not out.strip():
        return None
    return json.loads(out)["hookSpecificOutput"]["permissionDecision"]


FIXTURE = REPO_ROOT / ".laiath" / "scripts" / "tests" / "fixtures" / "scope" / "deferred" / "scope.json"
SCOPE_REL = ".laiath/tasks/t/scope/scope.json"
PD = {"choice": "exclude", "outcome": "exclude", "by": "plan",
      "basis": "decided in design with enough basis text"}
# Q2 (pending) default line, then its closing brace: unique two-line anchor in the fixture
ANCHOR = '"default": "exclude"\n      }\n    ]'


def _temp_root(crlf: bool = False, with_file: bool = True) -> Path:
    root = Path(tempfile.mkdtemp(prefix="pwg-scope-"))
    atexit.register(shutil.rmtree, root, True)
    (root / ".laiath" / "scripts").mkdir(parents=True)
    shutil.copy(REPO_ROOT / ".laiath" / "scripts" / "scope_validate.py", root / ".laiath" / "scripts")
    (root / ".laiath" / "tasks" / "t" / "scope").mkdir(parents=True)
    if with_file:
        text = FIXTURE.read_bytes().decode("utf-8").replace("\r\n", "\n")
        if crlf:
            text = text.replace("\n", "\r\n")
        (root / SCOPE_REL).write_bytes(text.encode("utf-8"))
    return root


def _denied(agent, tool, ti, root) -> bool:
    rc, out = _run(agent, tool, ti, root)
    return rc == 0 and _decision(out) == "deny"


def _allowed(agent, tool, ti, root) -> bool:
    rc, out = _run(agent, tool, ti, root)
    return rc == 0 and _decision(out) is None


def scope_rows() -> None:
    root = _temp_root()
    text = (root / SCOPE_REL).read_text(encoding="utf-8")
    assert text.count(ANCHOR) == 1
    new = ANCHOR.replace('"exclude"\n', '"exclude",\n        "plan_decision": ' + json.dumps(PD) + "\n", 1)
    ed = {"file_path": SCOPE_REL, "old_string": ANCHOR, "new_string": new}
    expect(_allowed("plan", "Edit", ed, root), "scope append Edit allowed")
    obj = json.loads(text.replace(ANCHOR, new, 1))
    expect(_allowed("plan", "Write", {"file_path": SCOPE_REL, "content": json.dumps(obj, indent=2)}, root),
           "scope append Write allowed")
    d = '"default": "exclude"'
    two = [{"old_string": d + "\n      }", "new_string": d + ',\n        "x": 1\n      }'},
           {"old_string": '"x": 1', "new_string": '"plan_decision": ' + json.dumps(PD)}]
    expect(_allowed("plan", "MultiEdit", {"file_path": SCOPE_REL, "edits": two}, root),
           "scope append MultiEdit allowed")
    print("scope-append-allowed ok")

    def _w(o):
        return {"file_path": SCOPE_REL, "content": json.dumps(o)}
    o = json.loads(text); o["conclusions"]["must_do"][0]["name"] = "changed"
    expect(_denied("plan", "Write", _w(o), root), "must_do rewrite denied")
    o = json.loads(text); o["conclusions"]["deferred"].pop(0)
    expect(_denied("plan", "Write", _w(o), root), "deferred item deletion denied")
    o = json.loads(text); o["conclusions"]["deferred"][1]["default"] = "include"
    expect(_denied("plan", "Write", _w(o), root), "deferred default change denied")
    o = json.loads(text); o["components"][0]["plan_decision"] = PD
    expect(_denied("plan", "Write", _w(o), root), "plan_decision on component denied")
    expect(_denied("plan", "Write", {"file_path": SCOPE_REL, "content": text[:-5]}, root), "invalid JSON denied")
    expect(_denied("plan", "NotebookEdit", {"notebook_path": SCOPE_REL, "new_source": "x"}, root),
           "NotebookEdit denied")
    print("scope-rewrite-denied ok")

    seal = ".laiath/tasks/t/scope/scope.seal.json"
    expect(_denied("plan", "Write", {"file_path": seal, "content": "{}"}, root), "seal Write denied")
    expect(_denied("plan", "Edit", {"file_path": seal, "old_string": "a", "new_string": "b"}, root),
           "seal Edit denied")
    expect(_denied("plan", "Write", {"file_path": ".laiath/tasks/t/scope/other.json", "content": "{}"}, root),
           "other scope json denied")
    print("scope-seal-denied ok")

    def _wj(p):
        return {"file_path": p, "content": "{}"}
    expect(_allowed("plan", "Write", _wj(".laiath/tasks/t/epic-plan.json"), root), "plan epic-plan.json allowed")
    for p in (".laiath/tasks/t/epic-tests.json", ".laiath/tasks/t/task.json", ".laiath/tasks/t/sub/epic-plan.json"):
        expect(_denied("plan", "Write", _wj(p), root), f"plan {p} denied")
    for ag in ("research", "scope", "red-team"):
        expect(_denied(ag, "Write", _wj(".laiath/tasks/t/epic-plan.json"), root), f"{ag} epic-plan.json denied")
    print("epic-plan-allow ok")

    expect(_denied("plan", "Write", {"file_path": SCOPE_REL, "content": text}, _temp_root(with_file=False)),
           "scope create denied")
    expect(_denied("plan", "Edit", {"file_path": SCOPE_REL, "old_string": "NOT-IN-FILE-XYZ", "new_string": "y"}, root),
           "absent old_string denied")
    print("scope-create-denied ok")

    for ag, deny in (("research", True), ("red-team", True), ("scope", False)):
        expect(_denied(ag, "Edit", ed, root) == deny, f"{ag} append decision deny={deny}")
    print("scope-append-other-agents ok")

    spec = importlib.util.spec_from_file_location("sv", REPO_ROOT / ".laiath" / "scripts" / "scope_validate.py")
    sv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sv)
    for crlf in (True, False):
        r = _temp_root(crlf=crlf)
        expect(_allowed("plan", "Edit", ed, r), f"crlf={crlf} two-line Edit allowed")
        cur = (r / SCOPE_REL).read_bytes().decode("utf-8").replace("\r\n", "\n")
        post = json.loads(cur.replace(ANCHOR, new, 1))
        expect(sv.scope_authored_digest(post) == sv.scope_authored_digest(json.loads(cur)),
               f"crlf={crlf} digest equal")
    print("scope-append-crlf ok")


def _brief_text(n_ids: int) -> str:
    ids = ", ".join(f"c{100 + i}" for i in range(n_ids))
    return f"# Brief\n\n## Goal\nx\n\n## Claims\n{ids}\n\n## Files\n- a.py\n"


# HOOK-CHANGE-TRIAGE 2026-11-28: plan-write-gate.py adds the `## Claims` cite_cap check at write;
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: .claude/hooks/_claim_cite.py:135 (cite_cap) and .claude/hooks/implement-dispatch-gate.py:903; action: test added.
def brief_cap_rows() -> None:
    cap = json.loads((HERE / ".." / "claim_schema.json").read_text(encoding="utf-8"))["constants"]["cite_cap"]
    root = _temp_root(with_file=False)
    on, off = {"LAIATH_CLAIM_AUDIT": "full"}, {"LAIATH_CLAIM_AUDIT": "off"}
    brief = ".laiath/tasks/t/wp/WP1.md"

    def w(agent, path, text, env):
        return _run(agent, "Write", {"file_path": path, "content": text}, root, extra_env=env)

    for agent in ("plan", "research", "check"):
        rc, out = w(agent, brief, _brief_text(cap), on)
        expect(rc == 0 and _decision(out) is None, f"brief cap (a): {agent} {cap} ids (at the cap) allowed (got: {out!r})")
    rc, out = w("plan", brief, _brief_text(cap + 1), on)
    expect(rc == 0 and _decision(out) == "deny" and "plan-write-gate" in out, f"brief cap (b): {cap + 1} ids denied (got: {out!r})")
    reason = json.loads(out)["hookSpecificOutput"]["permissionDecisionReason"]
    expect(f"{cap + 1}" in reason and f"cite_cap {cap}" in reason and reason.count("NEXT:") == 1,
           f"brief cap (b): deny names the count, the cap and one NEXT line (got: {reason!r})")
    rc, out = w("check", ".laiath/tasks/t/wp/fix-a.md", _brief_text(cap + 1), on)
    expect(rc == 0 and _decision(out) == "deny", f"brief cap (b): a FIX brief over the cap by check denied (got: {out!r})")
    # an Edit that pushes the section over the cap is denied too; a no-section brief is untouched
    (root / brief).parent.mkdir(parents=True, exist_ok=True)
    (root / brief).write_text(_brief_text(cap), encoding="utf-8")
    ed = {"file_path": brief, "old_string": "c100,", "new_string": "c100, c900, c901,"}
    rc, out = _run("plan", "Edit", ed, root, extra_env=on)
    expect(rc == 0 and _decision(out) == "deny", f"brief cap (b): Edit over the cap denied (got: {out!r})")
    rc, out = w("plan", brief, "# Brief\n\n## Goal\nno claims section\n", on)
    expect(rc == 0 and _decision(out) is None, f"brief cap: a brief with no `## Claims` section allowed (got: {out!r})")
    long_list = _brief_text(cap + 3)
    for agent, p in (("plan", ".laiath/tasks/t/plan.md"), ("research", ".laiath/tasks/t/scope/paper-notes.md"),
                     ("plan", ".laiath/tasks/t/wp/sub/WP1.md")):
        rc, out = w(agent, p, long_list, on)
        expect(rc == 0 and _decision(out) is None, f"brief cap (c): non-brief {p} with a long `## Claims` untouched (got: {out!r})")
    rc, out = w("plan", brief, _brief_text(cap + 1), off)
    expect(rc == 0 and _decision(out) is None, f"brief cap (d): claim-audit mode off allows {cap + 1} ids (got: {out!r})")
    print("brief-cite-cap ok")


def main() -> None:
    real_before = _real_deny_count()
    allowed_paths = [
        ".laiath/tasks/x/validation-testset.yaml",
        ".laiath/tasks/x/plan.md",
        ".laiath/tasks/x/user-directives.md",       # covered by the generic `.laiath/tasks/**/*.md` entry, not a named one
        ".laiath/docs/design/x.md",
    ]
    for p in allowed_paths:
        rc, out = _run("plan", "Write", {"file_path": p, "content": "x"})
        expect(rc == 0, f"allow: rc==0 for {p}")
        expect(_decision(out) is None, f"allow: no deny decision for {p} (got: {out!r})")

    denied_paths = [
        "laiath/crates/laiath-engine/src/lib.rs",
        ".claude/settings.json",
        ".claude/hooks/plan-write-gate.py",
        ".laiath/tasks/x/task.json",
        ".laiath/tasks/x/validation-runs.jsonl",
        ".laiath/tasks/x/validation-status.json",
        "docs/architecture/authoritative-architecture.md",
        "../outside-repo.md",
        "C:\\work\\repo\\laiath\\crates\\laiath-engine\\src\\lib.rs",
        "/g/laiath/LAIATH_3/laiath/crates/laiath-engine/src/lib.rs",
    ]
    for p in denied_paths:
        rc, out = _run("plan", "Write", {"file_path": p, "content": "x"})
        expect(rc == 0, f"deny: rc==0 (block is via stdout JSON) for {p}")
        decision = _decision(out)
        expect(decision == "deny", f"deny: permissionDecision==deny for {p} (got: {out!r})")
        expect("plan-write-gate" in out, f"deny: reason mentions plan-write-gate for {p}")

    # Non-plan agent_type -> passthrough, even for an otherwise-denied path.
    rc, out = _run("implement", "Write", {"file_path": "laiath/crates/laiath-engine/src/lib.rs", "content": "x"})
    expect(rc == 0, "passthrough: rc==0 for non-plan agent_type")
    expect(out.strip() == "", f"passthrough: no output for non-plan agent_type (got: {out!r})")

    # No agent_type field at all (main agent) -> passthrough.
    rc, out = _run(None, "Write", {"file_path": "laiath/crates/laiath-engine/src/lib.rs", "content": "x"})
    expect(rc == 0, "passthrough: rc==0 for absent agent_type")
    expect(out.strip() == "", f"passthrough: no output for absent agent_type (got: {out!r})")

    # research: only .laiath/tasks/<task>/wp/<name>.md
    for tool in ("Edit", "Write"):
        p = ".laiath/tasks/x/wp/WP3.md"
        rc, out = _run("research", tool, {"file_path": p, "content": "x"})
        expect(rc == 0 and _decision(out) is None, f"research: {tool} allowed for {p} (got: {out!r})")

    research_denied = [
        ".laiath/tasks/x/plan.md",
        ".laiath/tasks/x/validation-testset.yaml",
        ".laiath/tasks/x/wp/sub/WP3.md",
        ".laiath/tasks/x/wp/WP3.yaml",
        ".laiath/tasks/x/user-directives.md",       # research writes only briefs, paper-notes, scope/research-* and its claims
        "laiath/crates/a/src/lib.rs",
        ".laiath/tasks/x/wp/../plan.md",
    ]
    for p in research_denied:
        rc, out = _run("research", "Write", {"file_path": p, "content": "x"})
        expect(
            rc == 0 and _decision(out) == "deny" and "plan-write-gate" in out,
            f"research: denied {p} (got: {out!r})",
        )
    rc, out = _run("research", "Write", {"content": "x"})
    expect(_decision(out) == "deny", f"research: denied when file_path missing (got: {out!r})")

    rc, out = _run("plan", "Write", {"file_path": ".laiath/tasks/x/wp/WP3.md", "content": "x"})
    expect(rc == 0 and _decision(out) is None, "plan: still allowed on wp/WP3.md")
    rc, out = _run("implement", "Write", {"file_path": ".laiath/tasks/x/plan.md", "content": "x"})
    expect(rc == 0 and out.strip() == "", "implement: passthrough unchanged")

    for p in (".laiath/tasks/x/testset-redteam.md", ".laiath/tasks/x/testset-redteam-replay-n8.md"):
        rc, out = _run("red-team", "Write", {"file_path": p, "content": "x"})
        expect(rc == 0 and _decision(out) is None, f"red-team: allowed {p} (got: {out!r})")
    for p in (
        ".laiath/tasks/x/plan.md",
        "laiath/crates/a/src/lib.rs",
        ".laiath/tasks/x/testset-redteam.yaml",
    ):
        rc, out = _run("red-team", "Write", {"file_path": p, "content": "x"})
        expect(
            rc == 0 and _decision(out) == "deny" and "plan-write-gate" in out,
            f"red-team: denied {p} (got: {out!r})",
        )

    for p in (".laiath/tasks/x/scope/scope.json", ".laiath/tasks/x/scope/notes.md"):
        rc, out = _run("scope", "Write", {"file_path": p, "content": "x"})
        expect(rc == 0 and _decision(out) is None, f"scope: allowed {p} (got: {out!r})")
    print("scope-allow-json ok")
    for p in (
        ".laiath/tasks/x/plan.md",
        ".laiath/tasks/x/task.json",
        ".laiath/tasks/x/scope/sub/scope.json",
        ".laiath/tasks/x/scope/run.py",
        "laiath/crates/a/src/lib.rs",
    ):
        rc, out = _run("scope", "Write", {"file_path": p, "content": "x"})
        expect(
            rc == 0 and _decision(out) == "deny" and "plan-write-gate" in out,
            f"scope: denied {p} (got: {out!r})",
        )
    rc, out = _run("plan", "Write", {"file_path": ".laiath/tasks/x/scope/scope.json", "content": "x"})
    expect(_decision(out) == "deny", f"plan: denied scope/scope.json (got: {out!r})")
    print("scope-deny-other ok")

    old_top = ".laiath/tasks/x/" + "claims" + ".yaml"
    for ag in ("plan", "research", "red-team", "scope", "profiling"):
        own = f".laiath/tasks/x/claims/{ag}-b1.yaml"
        rc, out = _run(ag, "Write", {"file_path": own, "content": "x"}, agent_id="a1")
        expect(rc == 0 and _decision(out) is None, f"{ag}: allowed own claim prefix {own} (got: {out!r})")
        foreign = ".laiath/tasks/x/claims/" + ("red-team-b1.yaml" if ag != "red-team" else "plan-b1.yaml")
        rc, out = _run(ag, "Write", {"file_path": foreign, "content": "x"}, agent_id="a1")
        expect(rc == 0 and _decision(out) == "deny", f"{ag}: denied foreign claim prefix {foreign} (got: {out!r})")
        rc, out = _run(ag, "Write", {"file_path": old_top, "content": "x"}, agent_id="a1")
        expect(rc == 0 and _decision(out) == "deny", f"{ag}: denied retired top-level claim file (got: {out!r})")
    for p in (".laiath/tasks/x/plan.md", "laiath/crates/a/src/lib.rs"):
        rc, out = _run("profiling", "Write", {"file_path": p, "content": "x"}, agent_id="a1")
        expect(rc == 0 and _decision(out) == "deny", f"profiling: denied non-claim {p} (got: {out!r})")
    print("claim-prefix-and-profiling ok")

    brief_cap_rows()
    scope_rows()

    expect(_real_deny_count() == real_before, "no hook.deny line was written into the real checkout")
    tel = _default_root() / ".laiath" / "telemetry" / "events.ndjson"
    lines = tel.read_text(encoding="utf-8").splitlines() if tel.exists() else []
    expect(len(lines) > 0 and all(json.loads(x)["event_name"] == "hook.deny" for x in lines),
           "the denies were recorded in the temp project root instead")

    print("ALL PASS")


if __name__ == "__main__":
    main()
