#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Plan Write Gate — PreToolUse hook for Write/Edit/MultiEdit/NotebookEdit.

Enforces the S-591 enforcement rule (plan L1): the `plan` agent may write DOCUMENTS only —
    .laiath/tasks/**/*.md
    .laiath/tasks/**/*.{yaml,yml}
    .laiath/docs/design/**/*.md
— never code, hooks, settings, or task/validation-run bookkeeping files
(task.json, *.jsonl, validation-status.json). `plan` still never modifies
`docs/**` (K-articles) — only its own task-scoped design docs.

Only gates calls made BY the `plan` or `plan-lite` agent: the top-level `agent_type` field
(present when the current turn is running inside a subagent, per
docs/standards/hook-script-programming-standard.md:163-164; precedent
audit-loop-enforcer.py:279-281) must be a plan agent type (`plan` or `plan-lite`, `_agent_types`). Any other agent_type
(including the main agent, where the field is absent) passes through
untouched — this hook does not gate anyone else's writes.

Hook input  (stdin JSON): { "agent_type": "plan"|..., "tool_name": "Write"|...,
                            "tool_input": { "file_path": "...", ... } }
Hook output (stdout JSON, only when denying):
  { "hookSpecificOutput": { "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": "...plan-write-gate..." } }
Allow = exit 0 with no output.

Every subagent may write claim files only under `.laiath/tasks/<task>/claims/<agent>-<slug>.yaml` (prefix equals caller; retired top-level claim files are denied).
The `research` agent may Edit/Write ONLY `.laiath/tasks/<task>/wp/<name>.md`, `paper-notes.md`, `scope/research-*.md`, or its own claim files.
The `red-team` agent may Edit/Write ONLY `.laiath/tasks/<task>/testset-redteam*.md`, `.laiath/tasks/<task>/report-redteam*.md`, or its own claim files.
The `scope` agent may Edit/Write ONLY `.laiath/tasks/<task>/scope/*.{json,md}` or its own claim files.
The `profiling` agent may Edit/Write ONLY its own claim files.

The `plan` agent may also change `.laiath/tasks/<task>/scope/scope.json`, append-only: the hook simulates
the edit (CRLF normalised to LF) and allows it only when `scope_validate.scope_authored_digest` is unchanged.

The `plan` and `scope` agents may also write under .laiath/tmp/ and .laiath/cache/ (inside the repo, gitignored), under
$LAIATH_CACHE_DIR (when set) and under the absolute roots listed in env LAIATH_SCRATCH_ROOTS (os.pathsep list) while the current
task's `meta.task_type` is `model-enable`: ad-hoc probe scripts for GGUF analysis (default: .laiath/cache/scratch/<task>/).
No system temp directory and no mount point is granted by default; a path is compared after resolve(), so a checkout that
lives under such a directory grants nothing. Any other task type, agent or path keeps the "path escapes repo root" denial.
Every other caller has no scratch directory: a denied scratch write names, on a DETAIL line, the paths the caller may write, and says a runner does scratch work.

Brief cite cap: any caller writing `.laiath/tasks/<task>/wp/*.md` is denied when the `## Claims` section lists more
claim ids than `cite_cap` (`claim_schema.json`, read at run time); silent when claim-audit mode is off or the schema cannot be read.

Closed-scope rule (plan 2.6, contract C-SCOPE): any internal error while evaluating a call by
plan/research/red-team/scope/profiling (the literal scope `_closed_scope`) denies the write; for every other call
(debug, implement, main, ...) an internal error fails open with a visible HOOK-ERROR. `_closed_scope`
is defined before the helper import so a broken helper can never lock out the fixer.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def is_plan_type(t):
    """Import-failure fallback; replaced by `_agent_types.is_plan_type` once the helper imports."""
    return isinstance(t, str) and t.split("-")[0] == "plan"


PLAN_TYPES = ("plan",)


def _closed_scope(payload):
    """True only for calls made by the plan / research / red-team / scope / profiling agents (C-SCOPE: literal-only)."""
    t = payload.get("agent_type")
    return (isinstance(t, str) and t.split("-")[0] == "plan") or t in ("research", "red-team", "scope", "profiling")   # plan family inline: no module names (dependency-free)


def _bare_record(hook, exc_text, payload, mode):
    """Stdlib-only record for a helper-import failure. Returns the record-failed text or None."""
    try:
        path = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        if not path and os.environ.get("LAIATH_HOOK_TEST_CHECKOUT"):
            root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
            if os.path.realpath(root) == os.path.realpath(os.environ["LAIATH_HOOK_TEST_CHECKOUT"]):
                return None            # a hook run by the hook test suite never writes into the live log of the tree under test
        if not path:
            if os.environ.get("PYTEST_CURRENT_TEST"):
                path = os.path.join(tempfile.gettempdir(), "laiath-hook-errors-test.jsonl")
            else:
                root = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
                path = os.path.join(root, ".laiath", ".hook-errors.jsonl")
        pl = payload if isinstance(payload, dict) else {}
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z",
            "hook": hook,
            "event": pl.get("hook_event_name"),
            "tool": pl.get("tool_name"),
            "agent_type": pl.get("agent_type"),
            "mode": mode,
            "exc_type": "ImportError",
            "msg": str(exc_text)[:2000],
            "tb_sha": "import",
            "key": f"hook:{hook}:import",
            "count": 1,
            "injected": False,
            "payload": payload,
        }
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=True, default=str) + "\n")
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_IMPORT_ERR = None
record_deny = None


def tier_prefix(rid):
    """Import-failure fallback: no rule card line."""
    return ""


def lead_line(hook, verdict, rid, tier, what, limit=400):
    """Import-failure fallback: untiered line 1."""
    return "%s: %s (%s) \u2014 %s" % (hook, verdict, rid, what), None


try:
    from _hook_errors import fault_point, hook_error, record_deny, repeat_form, system_cap, tier_prefix, lead_line
    from _sidechain import is_subagent_payload, resolve_sidechain
    from _agent_types import PLAN_TYPES, is_plan_type
except Exception as _e:  # closed hook: deny plan/research/red-team/scope/profiling calls, allow the rest (see main)
    _IMPORT_ERR = f"{type(_e).__name__}: {_e}"

# (prefix, allowed suffixes) — a path is allowed if its repo-relative posix
# path starts with one of these prefixes AND ends with one of its suffixes.
# "**/" matches zero or more directories, so a file directly under the
# prefix (e.g. .laiath/docs/design/x.md) is allowed, same as a nested one.
# The `.laiath/docs/design/` entry is kept so existing files there stay editable; the deny text (`_ALLOWED_PATHS`, the
# non-document denial) steers NEW design docs to the task dir, so the two are not a contradiction (check review).
ALLOWLIST: list[tuple[str, tuple[str, ...]]] = [
    (".laiath/tasks/", (".md", ".yaml", ".yml")),
    (".laiath/docs/design/", (".md",)),
]

GATED_AGENTS = ("plan", "research", "red-team", "scope", "profiling")  # claim-author gated set; plan-lite is no author (WP4)


def _claim_subpath(agent: str) -> str:
    """Task-relative claim batch regex for `agent`: `claims/<agent>-[a-z0-9-]+\\.yaml`."""
    return rf"claims/{re.escape(agent)}-[a-z0-9-]+\.yaml"


def _claim_re(agent: str) -> re.Pattern[str]:
    """Full repo-relative claim batch regex for `agent`."""
    return re.compile(rf"\.laiath/tasks/[^/]+/{_claim_subpath(agent)}")


def _schema_author_agents() -> frozenset[str]:
    """Read `author_agents` from `claim_schema.json` next to this hook."""
    schema_path = Path(__file__).resolve().parent / "claim_schema.json"
    data = json.loads(schema_path.read_text(encoding="utf-8"))
    return frozenset(str(a) for a in (data.get("author_agents") or ()) if isinstance(a, str))


def _gated_authors() -> frozenset[str]:
    """Gated author set: `claim_schema.json author_agents` intersected with `GATED_AGENTS`."""
    return _schema_author_agents() & frozenset(GATED_AGENTS)


def _gated_claim_regexes() -> dict[str, re.Pattern[str]]:
    """Per-agent claim regexes for the gated authors."""
    return {a: _claim_re(a) for a in _gated_authors()}


# research (level-2 fact cards, paper-notes, per-batch claims): WP brief, scope paper-notes/research-*, or claims/research-<slug>.yaml.
RESEARCH_RE = re.compile(
    rf"\.laiath/tasks/[^/]+/(?:wp/[^/]+\.md|(?:scope/)?paper-notes\.md|scope/research-[\w.-]*\.md|{_claim_subpath('research')})"
)

# red-team (testset / PR review + per-batch claim YAML): testset-redteam*.md, report-redteam*.md, or claims/red-team-<slug>.yaml in a task dir.
REDTEAM_RE = re.compile(
    rf"\.laiath/tasks/[^/]+/(?:(?:testset|report)-redteam[\w.-]*\.md|{_claim_subpath('red-team')})"
)

# scope (up-front scope stage + per-batch claim YAML): scope/*.{json,md} or claims/scope-<slug>.yaml in a task dir.
SCOPE_RE = re.compile(
    rf"\.laiath/tasks/[^/]+/(?:scope/[^/]+\.(?:json|md)|{_claim_subpath('scope')})"
)

# profiling (per-batch claim YAML only): claims/profiling-<slug>.yaml in a task dir.
PROFILING_RE = _claim_re("profiling")

# Retired top-level claim files directly under `<task>/` (any `.yaml`/`.yml` whose filename starts with `claims`).
CLAIMS_TOP_RE = re.compile(r"\.laiath/tasks/[^/]+/claims[^/]*\.ya?ml")

# Any path inside `<task>/claims/` (checked against the caller's own claim regex).
CLAIMS_SUBDIR_RE = re.compile(r"\.laiath/tasks/[^/]+/claims/.+")

# plan may append plan_decision to its task's scope/scope.json (R9b, C-GATE-APPEND); nothing else in scope/.
PLAN_SCOPE_RE = re.compile(r"\.laiath/tasks/[^/]+/scope/scope\.json")

# plan may write the epic plan json of its own task dir (EPIC-PLAN mode); validity is epic.py validate-plan's.
PLAN_EPIC_RE = re.compile(r"\.laiath/tasks/[^/]+/epic-plan\.json")
# plan may write the feature graph json of its own task dir (epic-lite mode); validity is feature_graph.py lint's.
PLAN_FEATURE_GRAPH_RE = re.compile(r"\.laiath/tasks/[^/]+/feature-graph\.json")

DENY_REASON_PREFIX = "plan-write-gate:"


def _msys_to_windows(path_str: str) -> str:
    """Convert a Git-Bash-style /c/... path to C:/... on Windows. No-op otherwise
    (on POSIX a single-letter top-level dir like /w/... is a real path)."""
    if sys.platform != "win32":
        return path_str
    if len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == "/" and path_str[1].isalpha():
        return f"{path_str[1].upper()}:{path_str[2:]}"
    return path_str


def _resolve_keep_tasks(candidate: Path, repo_root: Path) -> Path:
    """Resolve `candidate`, but keep a path lexically under `<repo_root>/.laiath/tasks/` as is.

    A worktree's `.laiath/tasks` is a symlink to the primary checkout's tasks dir, so a plain
    `.resolve()` would leave `repo_root`. A `..` escape normalizes out of the tasks dir lexically
    and is then resolved normally (and denied by the callers).
    """
    abs_c = candidate if candidate.is_absolute() else repo_root / candidate
    lex = Path(os.path.normpath(str(abs_c)))
    tasks = repo_root / ".laiath" / "tasks"
    try:
        lex.relative_to(tasks)
        # trust only the top-level tasks link: a symlink planted below it must not leave the tasks dir
        abs_c.resolve().relative_to(tasks.resolve())
        return lex
    except ValueError:
        pass
    # A path given through the real target of the tasks link (the primary checkout's absolute `.laiath/tasks/...`
    # from a worktree session) is the same file: map it onto the lexical tasks path so it is judged like the link path.
    try:
        real_tasks = tasks.resolve()
        res = abs_c.resolve()
        if real_tasks != tasks:
            return tasks / res.relative_to(real_tasks)
    except (ValueError, OSError):
        pass
    return abs_c.resolve()


def _extract_target_path(tool_input: dict) -> str | None:
    for key in ("file_path", "notebook_path"):
        val = tool_input.get(key)
        if val:
            return str(val)
    return None


def _is_allowed(rel_posix: str, agent: str = "plan") -> bool:
    if agent == "research":
        return RESEARCH_RE.fullmatch(rel_posix) is not None
    if agent == "red-team":
        return REDTEAM_RE.fullmatch(rel_posix) is not None
    if agent == "scope":
        return SCOPE_RE.fullmatch(rel_posix) is not None
    if agent == "profiling":
        return PROFILING_RE.fullmatch(rel_posix) is not None
    return any(
        rel_posix.startswith(prefix) and rel_posix.endswith(suffixes)
        for prefix, suffixes in ALLOWLIST
    )


def scratch_roots(repo_root):
    """Resolved sanctioned scratch roots: .laiath/tmp, .laiath/cache, $LAIATH_CACHE_DIR, absolute roots of $LAIATH_SCRATCH_ROOTS.

    Pinned to `task_laiath.scratch_roots` in .laiath/scripts/task_laiath.py (the same logic, copied: keep both in step)."""
    roots = [Path(repo_root) / ".laiath" / "tmp", Path(repo_root) / ".laiath" / "cache"]
    cache = os.environ.get("LAIATH_CACHE_DIR", "").strip()
    if cache and os.path.isabs(cache):
        roots.append(Path(cache))
    for item in os.environ.get("LAIATH_SCRATCH_ROOTS", "").split(os.pathsep):
        item = item.strip()
        if item and os.path.isabs(item):
            roots.append(Path(item))
    out = []
    for r in roots:
        try:
            out.append(r.resolve())
        except OSError:
            continue
    return out


SCRATCH_AGENTS = ("plan", "scope")


def _current_task_type(repo_root):
    """meta.task_type of the current task, or None when unknown (any read problem counts as unknown)."""
    try:
        import _task_pointer
        rel = (_task_pointer.read_current_task(repo_root) or "").strip()
        if not rel:
            return None
        data = json.loads((repo_root / rel / "task.json").read_text(encoding="utf-8"))
        meta = data.get("meta") if isinstance(data, dict) else None
        t = meta.get("task_type") if isinstance(meta, dict) else None
        return t if isinstance(t, str) else None
    except (OSError, ValueError):
        return None


def _scratch_allowed(resolved, repo_root, agent):
    """True for a plan/scope write under a sanctioned scratch root while the current task is model-enable."""
    if agent not in SCRATCH_AGENTS:
        return False
    if not any(resolved == root or root in resolved.parents for root in scratch_roots(repo_root)):
        return False
    return _current_task_type(repo_root) == "model-enable"


def _lf(text):
    return text.replace("\r\n", "\n") if isinstance(text, str) else text


def _simulate_scope_edit(tool_name, tool_input, current):
    """(post-edit text, None) or (None, reason) when the call cannot be simulated."""
    if tool_name == "Write":
        content = tool_input.get("content")
        if not isinstance(content, str):
            return None, "Write without string content"
        return _lf(content), None
    if tool_name == "Edit":
        edits = [tool_input]
    elif tool_name == "MultiEdit":
        edits = tool_input.get("edits")
        if not isinstance(edits, list) or not edits:
            return None, "MultiEdit without edits"
    else:
        return None, f"{tool_name} cannot edit scope/scope.json (only Write, Edit, MultiEdit)"
    text = current
    for e in edits:
        if not isinstance(e, dict):
            return None, "malformed edit"
        old, new = _lf(e.get("old_string")), _lf(e.get("new_string"))
        if not isinstance(old, str) or not isinstance(new, str) or old == "":
            return None, "edit without old_string/new_string"
        n = text.count(old)
        if n == 0:
            return None, "old_string not found in scope.json"
        if n > 1 and not e.get("replace_all"):
            return None, "old_string is not unique in scope.json"
        text = text.replace(old, new) if e.get("replace_all") else text.replace(old, new, 1)
    return text, None


def _plan_scope_append_check(resolved, repo_root, tool_name, tool_input):
    """None when the edit leaves scope_authored_digest unchanged, else a deny reason."""
    if not resolved.is_file():
        return "scope/scope.json does not exist; plan cannot create it (scope authors it)"
    for root in (repo_root, Path(__file__).resolve().parent.parent.parent):
        sd = root / ".laiath" / "scripts" / "scope_validate.py"
        if sd.is_file():
            sys.path.insert(0, str(sd.parent))
            break
    import scope_validate
    cur_text = _lf(resolved.read_bytes().decode("utf-8"))
    new_text, err = _simulate_scope_edit(tool_name, tool_input, cur_text)
    if err:
        return err
    try:
        before, after = json.loads(cur_text), json.loads(new_text)
    except ValueError as e:
        return f"scope.json is not valid JSON before or after the edit: {e}"
    if not isinstance(before, dict) or not isinstance(after, dict):
        return "scope.json must stay a JSON object"
    if scope_validate.scope_authored_digest(before) != scope_validate.scope_authored_digest(after):
        return "edit changes scope-authored content; plan may only add plan_decision to conclusions.deferred items"
    return None


_PAYLOAD = None


_DENY_STOP = ("STOP: A denied call is never repeated unchanged or routed around: apply its NEXT line once, else report it blocked "
              "(another path, a shell redirect); report the blocked write.")

# NEXT for a plan-type caller on a path id: the RC25 run, as an instruction (a test pins it against the rule card).
_PLAN_PATH_NEXT = ("write only .md, .yaml or .yml files under .laiath/tasks/ (design docs go in the task dir): "
                   "the path pattern the first line names for your agent type (.laiath/tasks/<task>/...), or stop and report the blocked write.")


# Paths each gated agent may write, as shown in a deny text (task-relative; mirrors the regexes above).
_ALLOWED_PATHS = {
    "research": "wp/*.md, scope/paper-notes.md, scope/research-*.md, claims/research-<slug>.yaml",
    "red-team": "testset-redteam*.md, report-redteam*.md, claims/red-team-<slug>.yaml",
    "scope": "scope/*.{json,md}, claims/scope-<slug>.yaml",
    "profiling": "claims/profiling-<slug>.yaml",
    "plan": ".md/.yaml/.yml files under .laiath/tasks/ (design docs go under the task dir, never .laiath/docs/design/; "
            "a research report is <task>/scope/research-<name>.md; "
            "the one json plan may also write is <task>/feature-graph.json)",
}
for _pt in PLAN_TYPES:
    _ALLOWED_PATHS.setdefault(_pt, _ALLOWED_PATHS["plan"])


def _scratch_detail(agent: str) -> str:
    """One sentence naming the paths `agent` may write and saying the role has no scratch directory (a runner does scratch work)."""
    paths = _ALLOWED_PATHS.get(agent)
    if not paths:
        return ""
    where = "" if is_plan_type(agent) else "under .laiath/tasks/<task>/: "
    scratch = f"{agent} has no scratch directory" + (" except on a model-enable task" if agent in SCRATCH_AGENTS else "")
    return f"{agent} may write only {where}{paths}; {scratch}, so ask main to dispatch a runner for scratch work."


RC25_IDS = frozenset({"plan-allowlist", "no-path", "escapes-root", "dotdot"})


def _deny(reason: str, rid: str = "path", nxt: str = "", detail: str = "") -> None:
    """Contract text: line 1 verdict with reason id (and the RC25 rule card line for a plan-type caller on a path id), line 2 NEXT, then STOP (SID-009 M1), then DETAIL lines."""
    nxt = nxt or _PLAN_PATH_NEXT
    tail = f"\nNEXT: {nxt}\n{_DENY_STOP}"
    bare = reason + tail + (f"\nDETAIL: {detail}" if detail else "")
    if record_deny is not None:
        record_deny("plan-write-gate", "deny", _PAYLOAD, bare)
    agent = _PAYLOAD.get("agent_type") if isinstance(_PAYLOAD, dict) else None
    tier = tier_prefix("RC25") if rid in RC25_IDS and is_plan_type(agent) else ""
    line1, over = lead_line("plan-write-gate", "denied", rid, tier, reason)
    text = line1 + tail
    if over:
        text += f"\nDETAIL: {over}"
    if detail:
        text += f"\nDETAIL: {detail}"
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": repeat_form("plan-write-gate", _PAYLOAD, text) if _IMPORT_ERR is None else text,
        }
    }
    print(json.dumps(output, ensure_ascii=False))
    sys.exit(0)


def _import_failed(payload, closed: bool) -> None:
    """Helper import failed: record + visible signal on every call; deny in scope, allow otherwise."""
    name = "plan-write-gate"
    failed = _bare_record(name, _IMPORT_ERR, payload, "closed" if closed else "open")
    def _cut(x, n):  # one line, at most n bytes (contract: no line over 400 B)
        return " ".join(str(x).split()).encode("utf-8", "replace")[:n].decode("utf-8", "ignore")
    txt = f"HOOK-ERROR {name} helper-import {_cut(_IMPORT_ERR, 200)}"
    if failed:
        txt += f" record-failed: {_cut(failed, 100)}"
    if closed:
        _deny(txt + " denied to be safe", "import-failed",
              "stop and report this hook error to main; main dispatches debug (SUBTASK line) to fix the hook")
    txt += " gate NOT enforced for this call"
    print(json.dumps({"systemMessage": txt, "hookSpecificOutput": {
        "hookEventName": "PreToolUse", "additionalContext": txt}}, ensure_ascii=False))
    sys.exit(0)


PR_REVIEW_AGENTS = ("implement", "debug", "check")

# Grader paths of the fix worktree (hooks do not import .laiath/scripts; a test pins these equal to pr_review's).
PR_FIX_GRADER_PATHS = (".laiath/", ".claude/", ".harness/", "skills/", ".github/")
PR_FIX_GRADER_INPUTS = (
    "workloads/perf-sweep/prompts.json",
    "workloads/tests_e2e/server_echo.py",
    "workloads/ci-profiles/resolve_ci_profile.py",
)
PR_FIX_GRADER_INPUT_DIRS = ("workloads/ci-profiles/",)


def _pr_fix_worktree(task_dir):
    """Resolved worktree of an open <task>/pr-fix.json, else None (any read/parse fault: no allowance)."""
    try:
        data = json.loads((task_dir / "pr-fix.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("state") != "open":
            return None
        wt = data.get("worktree")
        if not isinstance(wt, str) or not wt.strip():
            return None
        return Path(os.path.realpath(_msys_to_windows(wt.strip())))
    except Exception:
        return None


def _pr_fix_allowance(payload, task_dir, resolved, target) -> bool:
    """Allow debug (only) a write under the open fix worktree; deny a grader path inside it. Else return."""
    if payload.get("agent_type") != "debug":
        return False
    wt = _pr_fix_worktree(task_dir)
    if wt is None:
        return False
    real = Path(os.path.realpath(str(resolved)))
    try:
        rel = real.relative_to(wt).as_posix()
    except ValueError:
        return False
    if (rel + "/").startswith(PR_FIX_GRADER_PATHS) or rel in PR_FIX_GRADER_INPUTS or \
            (rel + "/").startswith(PR_FIX_GRADER_INPUT_DIRS):
        _deny(f"pr-review fix worktree: {target} is a grader path inside the fix worktree "
              f"({rel}); the fix may not edit what grades it", "pr-review-fix-grader",
              "edit only product code in the fix worktree; report a needed grader change as an open item")
    return True


def _pr_review_rule(payload) -> None:
    """plan.md D5: on a pr-review task implement/debug/check write only under .laiath/tasks/<current task>/.

    Returns (allow, falls through) for any other task type; denies otherwise. Fail-closed on a pr-review task.
    """
    try:
        project_dir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
        repo_root = Path(_msys_to_windows(project_dir)).resolve()
        if _current_task_type(repo_root) != "pr-review":
            return
        fault_point("plan-write-gate")
        import _task_pointer
        rel_task = (_task_pointer.read_current_task(repo_root) or "").strip()
        task_dir = _resolve_keep_tasks(Path(rel_task), repo_root)
        target = _extract_target_path(payload.get("tool_input") or {})
        if not target:
            _deny("pr-review task (plan.md D5): no file_path/notebook_path in tool_input; cannot verify "
                  "the task-dir-only write rule", "pr-review-no-path",
                  "repeat the write with an explicit file_path under the current task directory")
        candidate = Path(_msys_to_windows(target.strip()))
        resolved = _resolve_keep_tasks(candidate, repo_root)
        try:
            resolved.relative_to(task_dir)
            if resolved.name.lower() in ("pr-fix.json", "pr-fix.json.tmp", "pr-publish-confirm.json"):
                _deny(f"pr-review task: {resolved.name} is fix-round state / publish authorization; "
                      f"{payload.get('agent_type')} may not write it", "pr-review-fix-state",
                      "these files are written only by pr_fix.py / pr_preflight.py publish-confirm; run that command")
        except ValueError:
            if not _pr_fix_allowance(payload, task_dir, resolved, target):
                _deny(f"pr-review task (plan.md D5): {payload.get('agent_type')} may write only under "
                      f"{task_dir.relative_to(repo_root).as_posix()}/; {target} is outside it "
                      "(repo code and the review worktree are read-only on a pr-review task)", "pr-review-outside",
                      f"write the file under {task_dir.relative_to(repo_root).as_posix()}/ instead")
    except SystemExit:
        raise
    except Exception as e:  # fail closed for these agents on a pr-review task only
        hook_error("plan-write-gate", e, payload, "closed")


_STAMP_LINE_RE = re.compile(r"^[ \t]*(?:-[ \t]+)?(dispatches|claim_id)[ \t]*:.*$", re.M)


def _claim_stamp_edit(resolved, tool_name, tool_input):
    """Deny reason when an agent tool write adds, removes or changes a `dispatches:` / `claim_id:` line, else None."""
    if tool_name not in ("Write", "Edit", "MultiEdit"):
        return None
    try:
        cur = _lf(resolved.read_bytes().decode("utf-8")) if resolved.is_file() else ""
    except OSError:
        cur = ""
    new, err = _simulate_scope_edit(tool_name, tool_input, cur)
    if err or new is None:
        return None  # the edit itself cannot apply; nothing is written
    def lines(t):
        # (owning entry label, stamp line): moving a stamp line to another entry changes the pair
        out, owner, seq_indent, idx = [], "", None, -1
        pending = []
        def flush():
            out.extend((owner or f"#{idx}", s) for s in pending)
            pending.clear()
        for ln in t.split("\n"):
            head = re.match(r"^([ \t]*)-[ \t]+[A-Za-z_]+[ \t]*:", ln)
            if head and (seq_indent is None or len(head.group(1)) <= seq_indent):
                flush()
                seq_indent, idx, owner = len(head.group(1)), idx + 1, ""
            m_lab = re.match(r"^[ \t]*(?:-[ \t]+)?label[ \t]*:[ \t]*(.*?)[ \t]*$", ln)
            if m_lab and not owner:
                owner = m_lab.group(1)
            if _STAMP_LINE_RE.match(ln):
                pending.append(ln.strip())
        flush()
        return sorted(out)
    if lines(cur) != lines(new):
        return "the edit adds, removes or changes a `dispatches:` or `claim_id:` line"
    return None


def _check_subagent_claim_path(payload: dict, closed: bool) -> None:
    """Enforce `claims/<agent>-<slug>.yaml` and deny retired top-level claim files for every subagent payload (D-11)."""
    if not is_subagent_payload(payload):
        return
    try:
        target = _extract_target_path(payload.get("tool_input") or {})
        if not target:
            return
        pdir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
        rroot = Path(_msys_to_windows(pdir)).resolve()
        cand = Path(_msys_to_windows(target.strip()))
        res = _resolve_keep_tasks(cand, rroot)
        try:
            rel_posix = res.relative_to(rroot).as_posix()
        except ValueError:
            return
        _, _, resolved_agent, _ = resolve_sidechain(payload)
        caller = resolved_agent or ""
        hint = caller or "<agent>"
        if CLAIMS_TOP_RE.fullmatch(rel_posix):
            _deny(
                f"{rel_posix} uses the retired top-level claim layout; write per-batch claims to "
                ".laiath/tasks/<task>/claims/<agent>-<slug>.yaml instead",
                "claims-file-layout",
                f"write your claims batch to .laiath/tasks/<task>/claims/{hint}-<slug>.yaml instead",
            )
        if CLAIMS_SUBDIR_RE.fullmatch(rel_posix):
            rx = _gated_claim_regexes().get(caller) or (_claim_re(caller) if caller else None)
            if rx is None or rx.fullmatch(rel_posix) is None:
                _deny(
                    f"{rel_posix} does not match {hint}'s claim file pattern "
                    f"(.laiath/tasks/<task>/claims/{hint}-[a-z0-9-]+.yaml; claims/<agent>-<slug>.yaml)",
                    "claims-prefix",
                    f"write your claims batch to .laiath/tasks/<task>/claims/{hint}-<slug>.yaml instead",
                )
            why = _claim_stamp_edit(res, payload.get("tool_name"), payload.get("tool_input") or {})
            if why:
                _deny(
                    f"{rel_posix}: {why}; only the dispatch gate and the handback ledger write `dispatches:` and `claim_id:`",
                    "claims-stamp-forgery",
                    "restore every `claim_id:` and `dispatches:` line as stamped; amend a claim by resubmitting its FULL entry (all 7 keys) with its existing "
                    "`claim_id` and `amendment: {reason}`, a new claim as an entry with no `claim_id`; then send `CLAIMS-YAML: <path>` once",
                )
    except SystemExit:
        raise
    except Exception as e:
        hook_error("plan-write-gate", e, payload, "closed" if closed else "open")


# A brief under `.laiath/tasks/<task>/wp/`: its `## Claims` list is checked against `cite_cap` at write.
WP_BRIEF_RE = re.compile(r"\.laiath/tasks/[^/]+/wp/[^/]+\.md")


def _brief_cite_cap_check(payload: dict, closed: bool) -> None:
    """Deny a write of `.laiath/tasks/*/wp/*.md` whose `## Claims` section cites more ids than `cite_cap`.

    The cap is read from `claim_schema.json` at run time and the id and section regexes are those of `_claim_cite`, so the
    write-time count equals the dispatch-time count. Silent when claim audit is off, when the call is not a Write/Edit/MultiEdit
    of such a brief, when the edit cannot be simulated, and when the schema or helpers cannot be read (fail open, logged)."""
    try:
        if payload.get("tool_name") not in ("Write", "Edit", "MultiEdit"):
            return
        tool_input = payload.get("tool_input") or {}
        target = _extract_target_path(tool_input)
        if not target:
            return
        pdir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
        rroot = Path(_msys_to_windows(pdir)).resolve()
        cand = Path(_msys_to_windows(target.strip()))
        res = _resolve_keep_tasks(cand, rroot)
        try:
            rel_posix = res.relative_to(rroot).as_posix()
        except ValueError:
            return
        if WP_BRIEF_RE.fullmatch(rel_posix) is None:
            return
        import _claim_cite
        import _claim_ledger
        import _claim_schema
        if _claim_ledger.claim_audit_off(str(rroot)):
            return                      # the cap binds only when ids are cited
        cap = int(_claim_schema.const("cite_cap"))
        try:
            cur = _lf(res.read_bytes().decode("utf-8")) if res.is_file() else ""
        except OSError:
            cur = ""
        new, err = _simulate_scope_edit(payload["tool_name"], tool_input, cur)
        if err or new is None:
            return                      # the edit cannot apply; nothing is written
        sections = _claim_cite.CLAIMS_SECTION_RE.findall(new)
        ids: list[str] = []
        for sec in sections:
            ids.extend(i for i in _claim_cite.CLAIM_ID_RE.findall(sec) if i not in ids)
        if len(ids) > cap:
            _deny(
                f"{rel_posix}: the `## Claims` section cites {len(ids)} claim ids, over cite_cap {cap} "
                "(a dispatch citing more is denied, and a resolved FIX brief cannot be edited afterwards)",
                "claims-over-cite-cap",
                f"cite at most {cap} ids under `## Claims` (a subset, or the ids a covers_wp claim names), "
                "or put the claims on a FIX brief; then repeat the write",
            )
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - a missing or unparsable schema never blocks a brief
        hook_error("plan-write-gate", e, payload, "open")


def main() -> None:
    try:
        # Decode stdin as UTF-8 explicitly: on Windows the pipe's locale
        # encoding (cp1252/cp936) can raise UnicodeDecodeError on non-ASCII
        # paths, which would crash with a non-blocking exit 1 (= fail open).
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        payload = json.loads(raw)
        try:
            import _task_pointer as _tpp
            _tpp.set_payload(payload)
        except Exception:
            pass
    except (json.JSONDecodeError, OSError) as e:
        if _IMPORT_ERR:
            _import_failed(None, False)
        hook_error("plan-write-gate", e, None, "open")

    if not isinstance(payload, dict):
        sys.exit(0)
    global _PAYLOAD
    _PAYLOAD = payload
    try:
        closed = _closed_scope(payload)
    except Exception as e:
        if _IMPORT_ERR:
            _import_failed(payload, False)
        hook_error("plan-write-gate", e, payload, "open")
    agent = payload.get("agent_type")

    if _IMPORT_ERR:
        _import_failed(payload, closed)
    if agent in PR_REVIEW_AGENTS:
        _pr_review_rule(payload)
    _check_subagent_claim_path(payload, closed)
    _brief_cite_cap_check(payload, closed)      # any caller: plan, research and check write briefs
    if not closed:
        sys.exit(0)

    try:
        fault_point("plan-write-gate")
        tool_input = payload.get("tool_input") or {}
        target = _extract_target_path(tool_input)
        if not target:
            # No resolvable path on a plan-agent write call — fail closed.
            _deny("no file_path/notebook_path in tool_input; cannot verify allowlist", "no-path",
                  _PLAN_PATH_NEXT if is_plan_type(agent) else "repeat the write with an explicit file_path")
            return

        project_dir = os.environ.get("CLAUDE_PROJECT_DIR", os.getcwd())
        repo_root = Path(_msys_to_windows(project_dir)).resolve()

        raw = _msys_to_windows(target.strip())
        candidate = Path(raw)
        resolved = _resolve_keep_tasks(candidate, repo_root)

        try:
            rel = resolved.relative_to(repo_root)
        except ValueError:
            if _scratch_allowed(resolved, repo_root, agent):
                sys.exit(0)
            _deny(f"path escapes repo root: {target}", "escapes-root",
                  "write to a path inside the repo that your role may write", _scratch_detail(agent))
            return

        rel_posix = rel.as_posix()
        if (agent in SCRATCH_AGENTS and ".." not in rel.parts and rel_posix.startswith((".laiath/tmp/", ".laiath/cache/"))
                and _current_task_type(repo_root) == "model-enable"):
            sys.exit(0)  # sanctioned in-repo scratch dirs (.laiath/tmp/, .laiath/cache/)
        if ".." in rel.parts:
            _deny(f"path contains '..' escape: {target}", "dotdot",
                  "repeat the write with a repo-relative path without '..'")
            return

        if agent == "plan" and PLAN_SCOPE_RE.fullmatch(rel_posix):
            why = _plan_scope_append_check(resolved, repo_root, payload.get("tool_name"), tool_input)
            if why:
                _deny(f"{rel_posix}: {why}", "scope-append",
                      "edit scope.json so it only adds plan_decision to conclusions.deferred items")
            sys.exit(0)

        if agent == "plan" and PLAN_EPIC_RE.fullmatch(rel_posix):
            sys.exit(0)

        if agent == "plan" and PLAN_FEATURE_GRAPH_RE.fullmatch(rel_posix):
            sys.exit(0)

        if not _is_allowed(rel_posix, agent):
            if agent == "research":
                _deny(
                    f"{rel_posix} is not a permitted research path (.laiath/tasks/*/wp/*.md, "
                    ".laiath/tasks/*/scope/paper-notes.md, .laiath/tasks/*/scope/research-*.md, or .laiath/tasks/*/claims/research-<slug>.yaml); "
                    "research may only fill a brief's Facts section, write paper-notes or a scope/research-*.md report, or write its own claim files",
                    "research-path",
                    "write to .laiath/tasks/*/wp/*.md, .laiath/tasks/*/scope/paper-notes.md, .laiath/tasks/*/scope/research-*.md (your report), or .laiath/tasks/*/claims/research-<slug>.yaml instead",
                    _scratch_detail(agent),
                )
            elif agent == "red-team":
                _deny(
                    f"{rel_posix} is not a redteam report or per-batch claims artifact "
                    "(.laiath/tasks/*/testset-redteam*.md, .laiath/tasks/*/report-redteam*.md, or .laiath/tasks/*/claims/red-team-<slug>.yaml); "
                    "red-team may only write those files",
                    "redteam-path",
                    "write your review to .laiath/tasks/<task>/testset-redteam*.md or .laiath/tasks/<task>/report-redteam*.md, "
                    "or claims to .laiath/tasks/<task>/claims/red-team-<slug>.yaml instead",
                    _scratch_detail(agent),
                )
            elif agent == "scope":
                _deny(
                    f"{rel_posix} is not a scope artifact "
                    "(.laiath/tasks/*/scope/*.{json,md} or .laiath/tasks/*/claims/scope-<slug>.yaml); scope may only write its scope/ directory or its own claim files",
                    "scope-path",
                    "write to .laiath/tasks/<task>/scope/ or .laiath/tasks/<task>/claims/scope-<slug>.yaml instead",
                    _scratch_detail(agent),
                )
            elif agent == "profiling":
                _deny(
                    f"{rel_posix} is not a permitted profiling claim path "
                    "(.laiath/tasks/*/claims/profiling-[a-z0-9-]+.yaml); profiling may only Write its own claim files",
                    "profiling-path",
                    "write your claims batch to .laiath/tasks/<task>/claims/profiling-<slug>.yaml instead",
                    _scratch_detail(agent),
                )
            else:
                _deny(
                    f"{rel_posix} is not on the plan-agent document allowlist "
                    "(.laiath/tasks/**/*.{md,yaml,yml}); design docs go under the task dir, never .laiath/docs/design/, "
                    "and a research report is .laiath/tasks/<task>/scope/research-<name>.md",
                    "plan-allowlist",
                    _PLAN_PATH_NEXT,
                    _scratch_detail(agent),
                )
            return

        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:  # fail closed for plan-agent calls
        hook_error("plan-write-gate", e, payload, "closed")


if __name__ == "__main__":
    main()
