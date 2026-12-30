#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Multi-Agent Pipeline Context Injection Hook

Core Design Philosophy:
- Dispatch becomes a pure dispatcher, only responsible for "calling subagents"
- Hook injects a starting context; the injected list is a starting set, not a limit, and the
  agent still searches and loads further docs itself (docs/architecture/jit-doc-loading.md)
- Each agent has a dedicated jsonl file defining its context
- No resume needed, no segmentation, behavior controlled by code not prompt

Trigger: PreToolUse on the `Task` / `Agent` tool (before a subagent dispatch)

Hook output (stdout JSON), only when context was built: { "hookSpecificOutput": {
    "hookEventName": "PreToolUse", "permissionDecision": "allow",
    "updatedInput": { ...original tool_input, "prompt": "<context + original prompt>" } } }
Otherwise nothing is printed and the dispatch proceeds unchanged (exit 0).

Context Source: the session pointer (.laiath/.sessions/<sid>.task, `_task_pointer`) points to the task directory (absent for
ad-hoc dispatches). Files read from it:
- implement.jsonl - Implement agent dedicated context
- check.jsonl     - Check agent dedicated context
- finish.jsonl    - Check agent context for the `[finish]` phase
- debug.jsonl     - Debug agent dedicated context
- research.jsonl  - Research agent dedicated context (optional)
- spec.jsonl      - shared fallback when an agent-specific jsonl is missing/empty
- prd.md          - Requirements document
- info.md         - Technical design (implement / kernel-design-impl)
- codex-review-output.txt - Code Review results (debug)
jsonl lines are `{"file": ..., "reason": ...}` or `{"file": <dir>, "type":
"directory"}` (every `.md` in it, up to 20); optional `"mode": "inline"|"read"`
(default inline; `read` entries are listed in a "Required reads" block, never
inlined, and a list file with only read entries does not trigger the fallback).

Decision tree (`main()`):
  stdin not JSON, tool_name not Task/Agent, or no git repo root -> unchanged
  `sync_task_json` runs `.laiath/scripts/task.py sync <task> --agent <type>`
      (needs a task dir; failures ignored) BEFORE the allowlist check, so
      dispatches of other agents (e.g. runner, executor, task-done-audit) also sync
  subagent_type not in `AGENTS_ALL` -> unchanged (allowlist; other agents get
      no injection)
  implement / check / kernel-design-impl: require an existing task dir, else
      unchanged; advance `current_phase` in task.json (forward only;
      kernel-design-impl counts as implement)
  then build the prompt per agent:
    implement           -> implement.jsonl + prd + info + harness skill menu
    kernel-design-impl  -> same context as implement, kernel prompt wrapper
    check               -> `[finish]` in the prompt (case-insensitive): finish
                           context (finish.jsonl, else finish-work.md, + prd);
                           else check context (check.jsonl or fallback, + prd
                           + harness skill menu)
    debug               -> task dir exists: debug context + identity prompt;
                           no task dir: research-style project overview,
                           injected without an identity (ad-hoc, e.g. Task
                           Force). `debug` is in `AGENTS_NO_PHASE_UPDATE`,
                           so it never advances the phase
    research            -> project overview (+ research.jsonl); task dir optional
    red-team            -> project overview + prd if present; task dir optional
    plan                -> research context + prd + harness menu, injected
                           without an identity; task dir optional
  empty context -> unchanged

Harness skill menu (`get_harness_auto_context`): active skill manifests under
`.harness/skills/definitions/` whose `scope.read`/`scope.write` globs match
files from prd.md mentions, `git diff` (working tree + staged) and implement.jsonl;
at most `MAX_AUTO_SKILLS`, omitting sources already injected. The menu lists
skills with a pointer to `.harness/INDEX.md` / `.harness/INDEX-kernel.md`;
it does not inline skill bodies.

Doc loading (`DOC_LOAD_MODE`): for a dispatch with a task dir the hook runs `.laiath/scripts/doc_resolve.py`
in a subprocess (harness python from `.venv`, 2 s timeout: hooks run under `-I -S` without PyYAML), prints nothing from
it in `shadow` mode (and for agents outside implement/check/debug) except (a) the resolver's `DOCS-ADVISORY` banner as the header of the required-reads block and
(b) a `LOAD-FALLBACK <reason>` line when the resolver fails (timeout, yaml-missing, error) or, for implement/check, returns an empty
list. Values: `authoritative` (default): for each agent type in `_AUTHORITATIVE_AGENTS` the resolver's list IS the required-reads block even
when no `<agent>.jsonl` exists (the agent jsonl entries are merged in by the resolver as its step-4 source); other agents behave
as `shadow`, and a resolver failure or empty list falls back to the jsonl block with `LOAD-FALLBACK <reason>`. `shadow`: the
jsonl/spec/channel-A output stays authoritative and the resolver only adds banner, log and fallback line. `legacy`: old header
text, no resolver, no log. The task comes from the
dispatch prompt (`WP-BRIEF:` / `SUBTASK:` line naming `.laiath/tasks/<task>/`) before the session pointer. A SendMessage resume
to a non-author agent reruns the resolver (log row with `event: resume`, plus a `LOAD-FALLBACK` line on failure).

Load-log row (one JSON line per dispatch or resume, appended to `events.ndjson` of the telemetry directory under
`CLAUDE_PROJECT_DIR`, same directories as `_hook_errors`; written only when that variable names an existing directory):
  {"event_name": "doc.load", "timestamp": <epoch s>, "session_id": str, "ts": <ISO-8601 UTC>, "event": "dispatch"|"resume",
   "task": <task dir name>, "agent": <subagent type>, "stage": <task.json meta.phase_name or "">, "wp": <brief stem or "">,
   "docs": [<resolved paths>], "mode": <DOC_LOAD_MODE>, "truncated": [<TRUNCATED notes>], "missing": [<paths>],
   "fallback": <reason or null>, "diff": {"resolver_only": [...], "legacy_only": [...]}}
`diff` compares the resolver paths against the legacy list (agent jsonl entries incl. spec.jsonl fallback, inline and read).
"""

# IMPORTANT: Suppress all warnings FIRST
import warnings
warnings.filterwarnings("ignore")

import fnmatch
import glob as _glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_HOOK_DIR = os.path.dirname(os.path.abspath(__file__))
if _HOOK_DIR not in sys.path:
    sys.path.insert(0, _HOOK_DIR)

try:
    import _claim_schema  # type: ignore[import-not-found]
except Exception:
    _claim_schema = None  # type: ignore[assignment]

from _agent_types import PLAN_TYPES, is_plan_type

# IMPORTANT: Force stdout to use UTF-8 on Windows
# This fixes UnicodeEncodeError when outputting non-ASCII characters
if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# =============================================================================
# Path Constants (change here to rename directories)
# =============================================================================

DIR_WORKFLOW = ".laiath"
DIR_WORKSPACE = "workspace"
DIR_TASKS = "tasks"
FILE_TASK_JSON = "task.json"

# Harness directories
DIR_HARNESS = ".harness"
DIR_HARNESS_SKILLS = os.path.join(DIR_HARNESS, "skills", "definitions")

# Max auto-injected skill files to avoid prompt bloat
MAX_AUTO_SKILLS = 5

# H-KMA HLD §5.6 ingestion policy enforcement (Stage 2 / G-8 default A).
# Authoritative policy lives in .harness/state_machine.yaml::ingestion_policy.
# This hook honors `must_not_load` paths defensively when traversing docs/;
# the CI gate (`.harness/scripts/check_ingestion.py`) is the authoritative check.
INGESTION_MUST_NOT_LOAD_PREFIXES: tuple[str, ...] = ()


def is_ingestion_excluded(path: str) -> bool:
    """Return True if path matches a `must_not_load` prefix from the ingestion policy.

    Defensive guard called by any future docs/ traversal in this hook. Today
    the hook reads task-scoped files only and does not enumerate docs/,
    so this is forward-compatible scaffolding for Stage 3 .harness_env/ work.
    """
    if not path:
        return False
    p = path.lstrip("./").lstrip(".\\")
    return p.startswith(INGESTION_MUST_NOT_LOAD_PREFIXES)

# Agents that don't update phase (can be called at any time)
AGENTS_NO_PHASE_UPDATE = {"debug", "research"} | set(PLAN_TYPES)

# =============================================================================
# Subagent Constants (change here to rename subagent types)
# =============================================================================

AGENT_IMPLEMENT = "implement"
AGENT_CHECK = "check"
# Combined diagnose+fix agent (opus). Does root-cause AND the patch in one pass;
# works with a task dir (in-pipeline) or without one (ad-hoc, e.g. Task Force).
AGENT_DEBUG = "debug"
AGENT_RESEARCH = "research"
AGENT_RED_TEAM = "red-team"
# Design agent (opus). Writes its own task-scoped documents (plan.md,
# validation-testset.yaml) under the plan-write-gate hook — never code.
# Carries its own strong system prompt, doesn't require a task dir, and
# doesn't advance the pipeline phase.
AGENT_PLAN = "plan"
AGENT_SCOPE = "scope"
AGENT_RUNNER = "runner"
# `executor` has the same role as `runner` (same `omitClaudeMd: true`, receives named commands only), so every
# runner branch below also serves it.
AGENT_EXECUTOR = "executor"
# SYCL-ESIMD kernel design/impl agent. It does implement-style work but loads
# only the kernel index; it still needs the task PRD/specs + scope-matched
# (kernel) skills injected, so it is a full member of the injection pipeline.
AGENT_KERNEL = "kernel-design-impl"
AGENT_PROFILING = "profiling"
AGENT_KERNEL_PERF = "kernel-perf-optimization"

_CONST_RE = re.compile(r"\{const:(\w+)\}")


def _note(key, detail):
    """Record a fail-open fault as a hook.note line; never prints (stderr is not a model or user channel)."""
    try:
        from _hook_errors import record_note
        record_note("inject-subagent-context", key, detail)
    except Exception:
        pass


def _resolve_consts(value, consts: dict):
    if isinstance(value, str):
        return _CONST_RE.sub(lambda m: str(consts[m.group(1)]), value)
    if isinstance(value, list):
        return [_resolve_consts(v, consts) for v in value]
    if isinstance(value, dict):
        return {k: _resolve_consts(v, consts) for k, v in value.items()}
    return value


def _load_claim_schema() -> dict:
    """Load claim_schema via `_claim_schema`, falling back to sibling JSON (fail-open)."""
    if _claim_schema is not None:
        return _claim_schema.schema()
    schema_path = os.path.join(_HOOK_DIR, "claim_schema.json")
    try:
        with open(schema_path, encoding="utf-8") as fh:
            data = json.load(fh)
        consts = data.get("constants") or {}
        if "text" in data:
            data["text"] = _resolve_consts(data["text"], consts)
        return data
    except Exception:
        return {}


def _author_agents() -> tuple[str, ...]:
    try:
        authors = _load_claim_schema().get("author_agents") or ()
        return tuple(str(a) for a in authors if isinstance(a, str) and a)
    except Exception:
        return ()


CLAIM_OFF_NOTICE = (
    "## Claim audit: OFF\n\n"
    "Claim audit is off: claim hooks pass silently. Do not write claim files, do not call claim-audit-dispatcher, "
    "and skip every claim step in your card (claim registration, claim_ids headers, claim sections of your report). "
    "It stays off unless the user sets env `LAIATH_CLAIM_AUDIT=full` (or `1`) or runs `claim_funnel.py mode full`; a headless run does not turn it on."
)


_CLAIM_HOLD_TYPES = ("implement", "kernel-design-impl", "kernel-implement")


def _claim_audit_is_off(repo_root) -> bool:
    if repo_root is None:
        return False
    try:
        hd = os.path.dirname(os.path.abspath(__file__))
        if hd not in sys.path:
            sys.path.insert(0, hd)
        import _claim_ledger as _CL
        return bool(_CL.claim_audit_off(str(repo_root)))
    except Exception:
        return False


def author_claim_block(agent: str, repo_root=None) -> str:
    """Render `author-register` and `author-return` from claim_schema for an author agent.

    Returns "" for non-author agents or when schema text is unavailable. When claim audit is off
    (`repo_root` given), returns the short off notice for every agent type instead.
    """
    if agent and _claim_audit_is_off(repo_root):
        return CLAIM_OFF_NOTICE
    if not agent or agent not in _author_agents():
        return ""
    try:
        text_map = _load_claim_schema().get("text") or {}
        reg = text_map.get("author-register") or []
        ret = text_map.get("author-return") or []
        reg_s = "\n".join(str(x) for x in reg) if isinstance(reg, list) else str(reg)
        ret_s = "\n".join(str(x) for x in ret) if isinstance(ret, list) else str(ret)
        parts = [p for p in (reg_s.strip(), ret_s.strip()) if p]
        if not parts:
            return ""
        return f"## Claim-audit rules ({agent})\n\n" + "\n\n".join(parts)
    except Exception:
        return ""


def _claim_requirement_line(repo_root, task_dir, subagent_type) -> str:
    """One line naming the standing claim ids a hold-type dispatch must cite, or the register command when none stand.

    Only with claim audit on, a hold type and a task that has `claims/plan-*.yaml`; "" otherwise (fail-open). The rule itself
    stays in `claim_funnel.py standing` (run as its CLI) and the mode reader `_claim_audit_is_off`.
    """
    try:
        if subagent_type not in _CLAIM_HOLD_TYPES or not task_dir or _claim_audit_is_off(repo_root):
            return ""
        if not _glob.glob(os.path.join(repo_root, task_dir, "claims", "plan-*.yaml")):
            return ""
        script = os.path.join(repo_root, ".laiath", "scripts", "claim_funnel.py")
        if not os.path.isfile(script):
            return ""
        p = subprocess.run([sys.executable, script, "standing", subagent_type, "--task", task_dir, "--root", repo_root],
                           capture_output=True, text=True, timeout=20)
        if p.returncode != 0:
            return ""
        ids = list(dict.fromkeys(ln.split()[0] for ln in p.stdout.splitlines() if ln.strip()))
        if ids:
            return f"Claim gate: cite standing claim ids {','.join(ids)} in the brief's ## Claims or a first line claim_ids: (this dispatch's line 1 stays as sent)."
        return (f"Claim gate: no claim id stands for {subagent_type}; register one with claim_funnel.py ids {task_dir} "
                f"(claims/plan-<slug>.yaml, then CLAIMS-YAML:).")
    except Exception:
        return ""


def _insert_after_first_line(prompt: str, line: str) -> str:
    if not line:
        return prompt
    head, sep, rest = prompt.partition("\n")
    return f"{head}\n{line}\n{rest}" if sep else f"{head}\n{line}"


def _prepend_author_block(context: str, author_block: str) -> str:
    """Emit `author_block` first before any `=== path ===` block, surviving 32K cap."""
    if not author_block:
        return context
    combined = f"{author_block}\n\n{context}" if context else author_block
    return _cap_total_context(combined)[0]


# Agents that require a task directory. debug is intentionally NOT here: the
# combined diagnose+fix agent must also run ad-hoc (Task Force, no task dir).
AGENTS_REQUIRE_TASK = (AGENT_IMPLEMENT, AGENT_CHECK, AGENT_KERNEL)
# All supported agents (existing names + claim_schema author_agents superset)
AGENTS_ALL = tuple(dict.fromkeys((
    AGENT_IMPLEMENT, AGENT_CHECK, AGENT_DEBUG, AGENT_RESEARCH, AGENT_RED_TEAM,
    AGENT_KERNEL, AGENT_PLAN, AGENT_SCOPE, AGENT_RUNNER, AGENT_EXECUTOR,
    AGENT_PROFILING, AGENT_KERNEL_PERF, *PLAN_TYPES, *_author_agents(),
)))


def find_repo_root(start_path: str) -> str | None:
    """
    Find git repo root from start_path upwards

    Returns:
        Repo root path, or None if not found
    """
    current = Path(start_path).resolve()
    while current != current.parent:
        if (current / ".git").exists():
            return str(current)
        current = current.parent
    return None


def get_current_task(repo_root: str) -> str | None:
    """
    Read this session's current task directory path (_task_pointer)

    Returns:
        Task directory relative path (relative to repo_root)
        None if not set
    """
    try:
        import _task_pointer
        return _task_pointer.read_current_task(repo_root) or None
    except Exception:
        return None


def update_current_phase(repo_root: str, task_dir: str, subagent_type: str) -> None:
    """
    Update current_phase in task.json based on subagent_type.

    This ensures phase tracking is always accurate, regardless of whether
    dispatch agent remembers to update it.

    Logic:
    - Read next_action array from task.json
    - Find the next phase whose action matches subagent_type
    - Only move forward, never backward
    - Some agents (debug, research) don't update phase
    """
    if subagent_type in AGENTS_NO_PHASE_UPDATE:
        return

    task_json_path = os.path.join(repo_root, task_dir, FILE_TASK_JSON)
    if not os.path.exists(task_json_path):
        return

    try:
        with open(task_json_path, "r", encoding="utf-8") as f:
            task_data = json.load(f)

        current_phase = task_data.get("current_phase", 0)
        next_actions = task_data.get("next_action", [])

        # Map action names to subagent types
        # "implement" -> "implement", "check" -> "check", "finish" -> "check"
        action_to_agent = {
            "implement": "implement",
            "check": "check",
            "finish": "check",  # finish uses check agent
        }

        # Find the next phase that matches this subagent_type
        new_phase = None
        for action in next_actions:
            phase_num = action.get("phase", 0)
            action_name = action.get("action", "")
            expected_agent = action_to_agent.get(action_name)

            # Only consider phases after current_phase
            if phase_num > current_phase and expected_agent == subagent_type:
                new_phase = phase_num
                break

        if new_phase is not None:
            task_data["current_phase"] = new_phase

            with open(task_json_path, "w", encoding="utf-8") as f:
                json.dump(task_data, f, indent=2, ensure_ascii=False)
    except Exception:
        # Don't fail the hook if phase update fails
        pass


PER_FILE_MAX_CHARS = 12000
TOTAL_INJECT_MAX_CHARS = 32000


def _cap_file_body(file_path: str, content: str) -> str:
    """Cap an inline file body at PER_FILE_MAX_CHARS with a Read pointer."""
    if len(content) <= PER_FILE_MAX_CHARS:
        return content
    note = f"\n\n[Truncated at 12,000 chars — Read {file_path} directly if needed]"
    keep = max(0, PER_FILE_MAX_CHARS - len(note))
    return content[:keep] + note


def _cap_inline_entries(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Enforce PER_FILE_MAX_CHARS per entry and TOTAL_INJECT_MAX_CHARS across entries."""
    out: list[tuple[str, str]] = []
    used = 0
    for file_path, raw_content in entries:
        capped = _cap_file_body(file_path, raw_content)
        header_est = len(f"=== {file_path} ===\n") + (2 if out else 0)
        pointer = f"[Inline budget 32,000 chars reached — Read {file_path} directly with the Read tool]"
        if used + header_est + len(capped) <= TOTAL_INJECT_MAX_CHARS:
            out.append((file_path, capped))
            used += header_est + len(capped)
        elif used + header_est + len(pointer) <= TOTAL_INJECT_MAX_CHARS:
            out.append((file_path, pointer))
            used += header_est + len(pointer)
        else:
            break
    return out


PITFALL_BLOCK_MAX_ROWS = 3
PITFALL_BLOCK_MAX_CHARS = 1200


def pitfall_stage_block(repo_root: str, subagent_type: str, prompt: str) -> str:
    """`## Pitfalls for this stage`: registry rows whose dispatch.agents and dispatch.prompt_re match.

    At most 3 rows and 1,200 chars (whole rows only, formatted by _pitfalls.format_advisory); "" when none.
    Owner doc: docs/harness/pitfall-registry.md. Never raises (the dispatch stays unchanged on any error).
    """
    try:
        import _pitfalls
        head = "## Pitfalls for this stage"
        lines: list[str] = []
        for row in _pitfalls.load(repo_root):
            d = row.get("dispatch")
            if not isinstance(d, dict) or not d.get("prompt_re"):
                continue
            if d.get("agents") and subagent_type not in d["agents"]:
                continue
            if not _pitfalls._search(d["prompt_re"], prompt or ""):
                continue
            line = _pitfalls.format_advisory(row)
            if len(head) + sum(len(x) + 1 for x in lines) + len(line) + 1 > PITFALL_BLOCK_MAX_CHARS:
                break
            lines.append(line)
            if len(lines) >= PITFALL_BLOCK_MAX_ROWS:
                break
        return head + "\n" + "\n".join(lines) if lines else ""
    except Exception:
        return ""


def _append_pitfall_block(context: str, block: str) -> str:
    """Append block only when the whole result stays within TOTAL_INJECT_MAX_CHARS; else drop it whole."""
    if not block:
        return context
    combined = f"{context}\n\n{block}" if context else block
    return combined if len(combined) <= TOTAL_INJECT_MAX_CHARS else context


def _cap_total_context(context: str) -> tuple[str, list[str]]:
    """Enforce TOTAL_INJECT_MAX_CHARS across assembled context sections.

    Returns (bounded_context, overflow_paths). Any `=== <path>... ===` section
    that would push total inline context past TOTAL_INJECT_MAX_CHARS is
    replaced with a short Read-tool pointer (or moved to overflow_paths if
    even the pointer would exceed TOTAL_INJECT_MAX_CHARS).
    """
    if len(context) <= TOTAL_INJECT_MAX_CHARS:
        return context, []

    blocks = re.split(r"\n\n(?==== |# Auto-Matched |## )", context)
    kept: list[str] = []
    overflow_paths: list[str] = []
    used = 0

    for blk in blocks:
        sep = 2 if kept else 0
        if used + sep + len(blk) <= TOTAL_INJECT_MAX_CHARS:
            kept.append(blk)
            used += sep + len(blk)
            continue

        m = re.match(r"^===\s+([^\s=]+)(?:[^\n]*?)===\n", blk)
        if m:
            rel_path = m.group(1)
            overflow_paths.append(rel_path)
            ptr_blk = (
                f"{m.group(0)}[Inline budget 32,000 chars reached — "
                f"Read {rel_path} directly with the Read tool]"
            )
            if used + sep + len(ptr_blk) <= TOTAL_INJECT_MAX_CHARS:
                kept.append(ptr_blk)
                used += sep + len(ptr_blk)
                continue

        remaining = TOTAL_INJECT_MAX_CHARS - used - sep
        tail_note = "\n\n[Inline budget 32,000 chars reached — Read remaining task files directly]"
        if remaining > len(tail_note) + 40:
            kept.append(blk[: remaining - len(tail_note)] + tail_note)
            used = TOTAL_INJECT_MAX_CHARS
        break

    return "\n\n".join(kept), overflow_paths


def read_file_content(base_path: str, file_path: str) -> str | None:
    """Read file content, return None if file doesn't exist"""
    full_path = os.path.join(base_path, file_path)
    if os.path.exists(full_path) and os.path.isfile(full_path):
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return None
    return None


def read_directory_contents(
    base_path: str, dir_path: str, max_files: int = 20
) -> list[tuple[str, str]]:
    """
    Read all .md files in a directory

    Args:
        base_path: Base path (usually repo_root)
        dir_path: Directory relative path
        max_files: Max files to read (prevent huge directories)

    Returns:
        [(file_path, content), ...]
    """
    full_path = os.path.join(base_path, dir_path)
    if not os.path.exists(full_path) or not os.path.isdir(full_path):
        return []

    results = []
    try:
        # Only read .md files, sorted by filename
        md_files = sorted(
            [
                f
                for f in os.listdir(full_path)
                if f.endswith(".md") and os.path.isfile(os.path.join(full_path, f))
            ]
        )

        for filename in md_files[:max_files]:
            file_full_path = os.path.join(full_path, filename)
            relative_path = os.path.join(dir_path, filename)
            try:
                with open(file_full_path, "r", encoding="utf-8") as f:
                    content = _cap_file_body(relative_path, f.read())
                    results.append((relative_path, content))
            except Exception:
                continue
    except Exception:
        pass

    return _cap_inline_entries(results)


def read_jsonl_entries(base_path: str, jsonl_path: str) -> list[tuple[str, str]]:
    """
    Read all file/directory contents referenced in jsonl file

    Schema:
        {"file": "path/to/file.md", "reason": "..."}
        {"file": "path/to/dir/", "type": "directory", "reason": "..."}
        optional "mode": "inline" (default) | "read"; read entries are skipped.

    Returns:
        [(path, content), ...]
    """
    full_path = os.path.join(base_path, jsonl_path)
    if not os.path.exists(full_path):
        return []

    results = []
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    file_path = item.get("file") or item.get("path")
                    entry_type = item.get("type", "file")

                    if not file_path:
                        continue

                    if item.get("mode") == "read":
                        # mode "read": not inlined; listed by
                        # get_required_reads_block instead.
                        continue

                    if entry_type == "directory":
                        # Read all .md files in directory
                        dir_contents = read_directory_contents(base_path, file_path)
                        results.extend(dir_contents)
                    else:
                        # Read single file
                        content = read_file_content(base_path, file_path)
                        if content:
                            results.append((file_path, _cap_file_body(file_path, content)))
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass

    return _cap_inline_entries(results)


def jsonl_has_entries(base_path: str, jsonl_path: str) -> bool:
    """True when the list file holds at least one entry (inline or read).

    A file with only read entries is not empty: callers must not fall back to
    inlining other bodies for it.
    """
    full_path = os.path.join(base_path, jsonl_path)
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and (item.get("file") or item.get("path")):
                    return True
    except Exception:
        pass
    return False


def _path_inside_repo(repo_root: str, path: str) -> bool:
    """False for an absolute path or one that resolves outside repo_root."""
    if os.path.isabs(path):
        return False
    root = os.path.realpath(repo_root)
    target = os.path.realpath(os.path.join(root, path))
    return target == root or target.startswith(root + os.sep)


_SPEC_FALLBACK_LISTS = ("implement.jsonl", "check.jsonl", "debug.jsonl", "runner.jsonl", "scope.jsonl")


_LOOP_CUE = re.compile(r"FIX-READY|FIX-VERIFY|\bFAIL(?:ED)?\b|Traceback|\bfailing\b")
_LOOP_PATH = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)*[\w.-]+\.(?:py|md|c|cc|cpp|h|hpp|cl|sh|yaml|yml|json|toml|ts))\b")
_LOOP_READS_MAX = 8
_READS_HEAD_LEGACY = (
    "## Required reads (open each file with the Read tool before acting "
    "(for a directory, its .md files), then print a line 'Loaded: <paths>')"
)

# Rollback switch: shadow | legacy | authoritative (see the module docstring).
DOC_LOAD_MODE = "authoritative"
# Agents whose required-reads block comes from the resolver in authoritative mode (other agents stay on shadow).
_AUTHORITATIVE_AGENTS = ("implement", "check", "debug", "research", "red-team", "plan", "plan-lite", "scope", "runner", "executor")
DOC_RESOLVER_TIMEOUT_S = 2.0
# Set by main() from the resolver output (first line, `DOCS-ADVISORY: ...`); None keeps the legacy header.
_doc_banner: str | None = None
# Set by shadow_resolve in authoritative mode for a dispatch whose resolver run succeeded; else None.
_auth_reads: str | None = None


def _reads_head() -> str:
    return _doc_banner if (_doc_banner and DOC_LOAD_MODE != "legacy") else _READS_HEAD_LEGACY


_PROMPT_TASK_RE = re.compile(r"^[ \t]*(?:WP-BRIEF|SUBTASK):[^\n]*?(\.laiath/tasks/[\w.\-]+)/", re.M)
_PROMPT_WP_RE = re.compile(r"^[ \t]*WP-BRIEF:[^\n]*?/wp/([\w.\-]+)\.md", re.M)


def task_dir_from_prompt(repo_root: str, prompt: str) -> str | None:
    """Task dir (repo-relative) named by a `WP-BRIEF:` / `SUBTASK:` line of the dispatch prompt, if it exists."""
    try:
        m = _PROMPT_TASK_RE.search(prompt or "")
        if m and os.path.isdir(os.path.join(repo_root, m.group(1))):
            return m.group(1)
    except Exception as exc:  # fail open, visibly
        _note("prompt-task-skipped", repr(exc))
    return None


def _git_common_parent(repo_root: str) -> str:
    """Primary checkout of a linked worktree (its `.git` file names `<common>/worktrees/<name>`), else ''."""
    try:
        with open(os.path.join(repo_root, ".git"), encoding="utf-8") as fh:
            line = fh.readline().strip()
        if not line.startswith("gitdir:"):
            return ""
        gitdir = os.path.normpath(os.path.join(repo_root, line[len("gitdir:"):].strip()))
        return os.path.dirname(os.path.dirname(os.path.dirname(gitdir)))
    except OSError:
        return ""


def _resolver_python(repo_root: str) -> str:
    roots = [repo_root]
    common = _git_common_parent(repo_root)
    if common and common != repo_root:
        roots.append(common)  # a linked worktree without its own .venv uses the primary checkout's
    for root in roots:
        for rel in (os.path.join(".venv", "bin", "python"), os.path.join(".venv", "Scripts", "python.exe")):
            cand = os.path.join(root, rel)
            if os.path.isfile(cand):
                return cand
    return sys.executable


def run_doc_resolver(repo_root: str, task_dir: str, agent: str, prompt: str) -> dict:
    """Run doc_resolve.py; returns {banner, docs, missing, truncated, fallback, wp}. Never raises."""
    res = {"banner": None, "docs": [], "lines": [], "missing": [], "truncated": [], "fallback": None, "wp": ""}
    try:
        m = _PROMPT_WP_RE.search(prompt or "")
        res["wp"] = m.group(1) if m else ""
        script = os.environ.get("LAIATH_DOC_RESOLVER") or os.path.join(repo_root, ".laiath", "scripts", "doc_resolve.py")
        if not os.path.isfile(script):
            res["fallback"] = "resolver-missing"
            return res
        cmd = [_resolver_python(repo_root), script, "--task", task_dir, "--agent", agent]
        if res["wp"]:
            cmd += ["--wp", res["wp"]]
        try:
            proc = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=DOC_RESOLVER_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            res["fallback"] = "timeout"
            return res
        if proc.returncode != 0:
            res["fallback"] = f"resolver-exit-{proc.returncode}"
            return res
        for line in proc.stdout.splitlines():
            if line.startswith("DOCS-ADVISORY:"):
                res["banner"] = line
            elif line.startswith("LOAD-FALLBACK "):
                res["fallback"] = res["fallback"] or line[len("LOAD-FALLBACK "):].strip()[:200]
            elif line.startswith("MISSING "):
                res["missing"].append(line[len("MISSING "):].strip())
            elif line.startswith("TRUNCATED"):
                res["truncated"].append(line.strip())
            elif line.count(" | ") >= 4:
                res["docs"].append(line.split(" | ", 1)[0].strip())
                res["lines"].append("- " + line.strip())
        if not res["banner"] and not res["fallback"]:
            res["fallback"] = "resolver-empty-output"
    except Exception as exc:  # fail open, visibly
        _note("doc-resolver-skipped", repr(exc))
        res["fallback"] = f"hook-error {type(exc).__name__}"
    return res


def _legacy_doc_paths(repo_root: str, task_dir: str, jsonl_name: str) -> set[str]:
    """Paths of the legacy list (agent jsonl, spec.jsonl fallback), inline and read entries."""
    paths: set[str] = set()
    try:
        names = [jsonl_name]
        if jsonl_name in _SPEC_FALLBACK_LISTS and not jsonl_has_entries(repo_root, f"{task_dir}/{jsonl_name}"):
            names.append("spec.jsonl")
        for name in names:
            try:
                with open(os.path.join(repo_root, task_dir, name), "r", encoding="utf-8") as f:
                    for raw in f:
                        try:
                            item = json.loads(raw.strip())
                        except json.JSONDecodeError:
                            continue
                        path = item.get("file") or item.get("path") if isinstance(item, dict) else None
                        if isinstance(path, str) and path:
                            paths.add(os.path.normpath(path))
            except OSError:
                continue
    except Exception as exc:  # fail open, visibly
        _note("legacy-doc-paths-skipped", repr(exc))
    return paths


def _append_load_log(repo_root: str, task_dir: str, agent: str, res: dict, event: str,
                     jsonl_name: str, session_id) -> None:
    """Append one `doc.load` row (schema: module docstring). Never raises."""
    try:
        proj = os.environ.get("CLAUDE_PROJECT_DIR")
        if not proj or not os.path.isdir(proj):
            return
        meta = {}
        try:
            with open(os.path.join(repo_root, task_dir, FILE_TASK_JSON), "r", encoding="utf-8") as f:
                meta = (json.load(f).get("meta") or {})
        except Exception:
            pass
        resolver = {os.path.normpath(p) for p in res["docs"]}
        legacy = _legacy_doc_paths(repo_root, task_dir, jsonl_name)
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc)
        row = {
            "event_name": "doc.load", "timestamp": now.timestamp(),
            "session_id": session_id if isinstance(session_id, str) else "",
            "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "event": event,
            "task": os.path.basename(task_dir.rstrip("/")), "agent": agent,
            "stage": meta.get("phase_name") or "", "wp": res["wp"], "docs": res["docs"],
            "mode": DOC_LOAD_MODE, "truncated": res["truncated"], "missing": res["missing"],
            "fallback": res["fallback"],
            "diff": {"resolver_only": sorted(resolver - legacy), "legacy_only": sorted(legacy - resolver)},
        }
        line = json.dumps(row, ensure_ascii=True, default=str) + "\n"
        dirs = [os.path.join(proj, "telemetry_local"), os.path.join(proj, ".laiath", "telemetry")]
        if not any(os.path.isdir(d) for d in dirs):
            os.makedirs(dirs[1], exist_ok=True)
        for d in dirs:
            if os.path.isdir(d):
                with open(os.path.join(d, "events.ndjson"), "a", encoding="utf-8") as f:
                    f.write(line)
    except Exception as exc:
        _note("load-log-skipped", repr(exc))


def shadow_resolve(repo_root: str, task_dir: str | None, agent: str, prompt: str, jsonl_name: str,
                   session_id, event: str = "dispatch") -> str | None:
    """Run the resolver in shadow mode: set the banner, log one row; return the `LOAD-FALLBACK <reason>` line or None.

    No-op (None) in legacy mode or without a task dir. implement/check with an empty list fall back as `empty`.
    """
    global _doc_banner, _auth_reads
    _auth_reads = None
    if DOC_LOAD_MODE == "legacy" or not task_dir:
        return None
    res = run_doc_resolver(repo_root, task_dir, agent, prompt)
    if (not res["fallback"] and not res["docs"] and agent in (AGENT_IMPLEMENT, AGENT_CHECK)):
        res["fallback"] = "empty"
    if event == "dispatch":
        _doc_banner = res["banner"]
        if (DOC_LOAD_MODE == "authoritative" and agent in _AUTHORITATIVE_AGENTS
                and not res["fallback"] and res["banner"] and res["lines"]):
            out = res["banner"] + "\n" + "\n".join(res["lines"])
            if res["truncated"]:
                out += "\n" + "\n".join(res["truncated"])
            if res["missing"]:
                out += "\nNot found (skipped, report in your Loaded line): " + ", ".join(res["missing"])
            _auth_reads = out
    _append_load_log(repo_root, task_dir, agent, res, event, jsonl_name, session_id)
    return f"LOAD-FALLBACK {res['fallback']}" if res["fallback"] else None


def get_loop_reads_lines(repo_root: str, subagent_type: str, prompt: str, listed: set[str]) -> list[str]:
    """Lines for the files a failure-loop dispatch names (failing test or traceback paths).

    A loop dispatch (debug always; implement or kernel when the prompt carries a failure cue)
    does not pass through `plan`, so its list is the plan-time list or none. This adds the repo
    files the prompt names, skipping paths already listed. Fail-open: any error yields [].
    """
    try:
        if subagent_type not in (AGENT_DEBUG, AGENT_IMPLEMENT, AGENT_KERNEL):
            return []
        if subagent_type != AGENT_DEBUG and not _LOOP_CUE.search(prompt):
            return []
        out: list[str] = []
        for path in _LOOP_PATH.findall(prompt):
            path = os.path.normpath(path)
            if path in listed or not _path_inside_repo(repo_root, path):
                continue
            target = os.path.join(repo_root, path)
            if not os.path.isfile(target):
                continue
            listed.add(path)
            nbytes = os.path.getsize(target)
            hint = " (large file: read targeted sections via Grep + Read offset/limit)" if nbytes > 200_000 else ""
            out.append(f"- {path} | named by the failing check in this dispatch | {nbytes} bytes{hint}")
            if len(out) >= _LOOP_READS_MAX:
                break
        return out
    except Exception as exc:  # fail open, visibly
        _note("loop-reads-skipped", repr(exc))
        return []


def get_required_reads_block(
    repo_root: str, task_dir: str | None, jsonl_names: list[str]
) -> str:
    """One "Required reads" block for the jsonl entries with mode "read".

    Lists path, reason and size (`N bytes` or `directory`); no bodies. Entries
    whose path is missing or outside the repo are dropped with one stderr
    record each. Fail-open: any error yields "" and one visible record on
    stderr.
    """
    if not task_dir:
        return ""
    try:
        lines: list[str] = []
        missing: list[str] = []
        seen: set[str] = set()
        names = list(jsonl_names)
        # mirror the inline fallback: an absent or empty implement/check/debug list reads
        # spec.jsonl (research, plan, red-team and finish inline no spec fallback)
        if (len(names) == 1 and names[0] in _SPEC_FALLBACK_LISTS
                and not jsonl_has_entries(repo_root, f"{task_dir}/{names[0]}")):
            names.append("spec.jsonl")
        for name in names:
            full = os.path.join(repo_root, task_dir, name)
            if not os.path.exists(full):
                continue
            with open(full, "r", encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        item = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(item, dict) or item.get("mode") != "read":
                        continue
                    path = item.get("file") or item.get("path")
                    if not path or path in seen:
                        continue
                    seen.add(path)
                    if not _path_inside_repo(repo_root, path):
                        _note("required-read-outside-repo", path)
                        continue
                    target = os.path.join(repo_root, path)
                    if os.path.isfile(target):
                        nbytes = os.path.getsize(target)
                        hint = " (large file: read targeted sections via Grep + Read offset/limit)" if nbytes > 200_000 else ""
                        size = f"{nbytes} bytes{hint}"
                    elif os.path.isdir(target):
                        size = "directory"
                    else:
                        _note("required-read-missing", path)
                        missing.append(path)
                        continue
                    reason = item.get("reason", "-")
                    lines.append(f"- {path} | {reason} | {size}")
        if not lines and not missing:
            return ""
        out = _reads_head() + "\n" + "\n".join(lines)
        if missing:
            out += "\nNot found (skipped, report in your Loaded line): " + ", ".join(missing)
        return out
    except Exception as exc:  # fail open, visibly
        _note("required-reads-skipped", repr(exc))
        return ""


def get_read_entry_paths(repo_root: str, task_dir: str, jsonl_name: str) -> set[str]:
    """Paths of mode "read" entries the required-reads block lists for this agent
    list (same spec.jsonl fallback), so the skill menu does not repeat them."""
    names = [jsonl_name]
    if jsonl_name in _SPEC_FALLBACK_LISTS and not jsonl_has_entries(repo_root, f"{task_dir}/{jsonl_name}"):
        names.append("spec.jsonl")
    paths: set[str] = set()
    try:
        for name in names:
            try:
                with open(os.path.join(repo_root, task_dir, name), "r", encoding="utf-8") as f:
                    for raw in f:
                        try:
                            item = json.loads(raw.strip())
                        except json.JSONDecodeError:
                            continue
                        if isinstance(item, dict) and item.get("mode") == "read":
                            path = item.get("file") or item.get("path")
                            if isinstance(path, str) and path:
                                paths.add(path)
            except OSError:
                continue
    except Exception as exc:  # fail open, visibly
        _note("read-entry-paths-skipped", repr(exc))
    return paths


def get_agent_context(
    repo_root: str, task_dir: str, agent_type: str
) -> tuple[str, set[str]]:
    """
    Get complete context for specified agent

    Prioritize agent-specific jsonl, fallback to spec.jsonl if not exists.

    Returns:
        (formatted_context, set_of_injected_file_paths)
    """
    context_parts = []
    injected_paths: set[str] = set()

    # 1. Try agent-specific jsonl
    agent_jsonl = f"{task_dir}/{agent_type}.jsonl"
    agent_entries = read_jsonl_entries(repo_root, agent_jsonl)

    # 2. If agent-specific jsonl doesn't exist or empty, fallback to spec.jsonl
    if not agent_entries and not jsonl_has_entries(repo_root, agent_jsonl):
        agent_entries = read_jsonl_entries(repo_root, f"{task_dir}/spec.jsonl")

    # 3. Add all files from jsonl
    for file_path, content in agent_entries:
        context_parts.append(f"=== {file_path} ===\n{content}")
        injected_paths.add(file_path)

    return "\n\n".join(context_parts), injected_paths


def get_implement_context(repo_root: str, task_dir: str) -> str:
    """
    Complete context for Implement Agent

    Read order:
    1. All files in implement.jsonl (dev specs)
    2. prd.md (requirements)
    3. info.md (technical design)
    4. Auto-matched harness skills
    """
    context_parts = []

    # 1. Read implement.jsonl (or fallback to spec.jsonl)
    base_context, injected_paths = get_agent_context(repo_root, task_dir, "implement")
    if base_context:
        context_parts.append(base_context)

    # 2. Requirements document
    prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
    if prd_content:
        prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
        context_parts.append(f"=== {task_dir}/prd.md (Requirements) ===\n{prd_body}")

    # 3. Technical design
    info_content = read_file_content(repo_root, f"{task_dir}/info.md")
    if info_content:
        info_body = _cap_file_body(f"{task_dir}/info.md", info_content)
        context_parts.append(
            f"=== {task_dir}/info.md (Technical Design) ===\n{info_body}"
        )

    # 4. Auto-matched harness context
    harness_ctx = get_harness_auto_context(
        repo_root, task_dir, injected_paths | get_read_entry_paths(repo_root, task_dir, "implement.jsonl")
    )
    if harness_ctx:
        context_parts.append(harness_ctx)

    return _cap_total_context("\n\n".join(context_parts))[0]


def _headless_cap_notice(repo_root: str, task_dir: str):
    """check_verdict.headless_cap_notice for the task, or None (fail-open: any error injects nothing)."""
    try:
        scripts = os.path.join(repo_root, ".laiath", "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import check_verdict  # type: ignore

        return check_verdict.headless_cap_notice(os.path.join(repo_root, task_dir))
    except Exception:
        return None


def get_check_context(repo_root: str, task_dir: str) -> str:
    """
    Complete context for Check Agent

    Read order:
    1. All files in check.jsonl (check specs + dev specs)
    2. prd.md (for understanding task intent)
    3. Auto-matched harness skills
    """
    context_parts = []
    injected_paths: set[str] = set()

    # 0. Headless escalate cap: check reviews to the relaxed bar (check_verdict.HEADLESS_CAP_NOTICE)
    notice = _headless_cap_notice(repo_root, task_dir)
    if notice:
        context_parts.append(f"=== {notice.split(':', 1)[0]} ===\n{notice}")

    # 1. Read check.jsonl (or fallback to spec.jsonl + hardcoded check files)
    check_entries = read_jsonl_entries(repo_root, f"{task_dir}/check.jsonl")

    if check_entries or jsonl_has_entries(repo_root, f"{task_dir}/check.jsonl"):
        for file_path, content in check_entries:
            context_parts.append(f"=== {file_path} ===\n{content}")
            injected_paths.add(file_path)
    else:
        # Fallback: use hardcoded check files + spec.jsonl
        check_files = [
            (".claude/commands/laiath/finish-work.md", "Finish work checklist"),
            (".claude/commands/laiath/code-review.md", "Code review checklist"),
        ]
        for file_path, description in check_files:
            content = read_file_content(repo_root, file_path)
            if content:
                capped = _cap_file_body(file_path, content)
                context_parts.append(f"=== {file_path} ({description}) ===\n{capped}")
                injected_paths.add(file_path)

        # Add spec.jsonl
        spec_entries = read_jsonl_entries(repo_root, f"{task_dir}/spec.jsonl")
        for file_path, content in spec_entries:
            context_parts.append(f"=== {file_path} (Dev spec) ===\n{content}")
            injected_paths.add(file_path)

    # 2. Requirements document (for understanding task intent)
    prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
    if prd_content:
        prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
        context_parts.append(
            f"=== {task_dir}/prd.md (Requirements - for understanding intent) ===\n{prd_body}"
        )

    # 3. Auto-matched harness context
    harness_ctx = get_harness_auto_context(
        repo_root, task_dir, injected_paths | get_read_entry_paths(repo_root, task_dir, "check.jsonl")
    )
    if harness_ctx:
        context_parts.append(harness_ctx)

    return _cap_total_context("\n\n".join(context_parts))[0]


def get_finish_context(repo_root: str, task_dir: str) -> str:
    """
    Complete context for Finish phase (final check before PR)

    Read order:
    1. All files in finish.jsonl (if exists)
    2. Fallback to finish-work.md only (lightweight final check)
    3. prd.md (for verifying requirements are met)
    """
    context_parts = []

    # 0. Headless escalate cap: the finish check reviews to the same relaxed bar
    notice = _headless_cap_notice(repo_root, task_dir)
    if notice:
        context_parts.append(f"=== {notice.split(':', 1)[0]} ===\n{notice}")

    # 1. Try finish.jsonl first
    finish_entries = read_jsonl_entries(repo_root, f"{task_dir}/finish.jsonl")

    if finish_entries or jsonl_has_entries(repo_root, f"{task_dir}/finish.jsonl"):
        for file_path, content in finish_entries:
            context_parts.append(f"=== {file_path} ===\n{content}")
    else:
        # Fallback: only finish-work.md (lightweight)
        finish_work = read_file_content(
            repo_root, ".claude/commands/laiath/finish-work.md"
        )
        if finish_work:
            fw_body = _cap_file_body(".claude/commands/laiath/finish-work.md", finish_work)
            context_parts.append(
                f"=== .claude/commands/laiath/finish-work.md (Finish checklist) ===\n{fw_body}"
            )

    # 2. Requirements document (for verifying requirements are met)
    prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
    if prd_content:
        prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
        context_parts.append(
            f"=== {task_dir}/prd.md (Requirements - verify all met) ===\n{prd_body}"
        )

    return _cap_total_context("\n\n".join(context_parts))[0]


def get_debug_context(repo_root: str, task_dir: str) -> str:
    """
    Complete context for Debug Agent

    Read order:
    1. All files in debug.jsonl (specs needed for fixing)
    2. codex-review-output.txt (Codex Review results)
    3. Auto-matched harness skills
    """
    context_parts = []
    injected_paths: set[str] = set()

    # 1. Read debug.jsonl (or fallback to spec.jsonl + hardcoded check files)
    debug_entries = read_jsonl_entries(repo_root, f"{task_dir}/debug.jsonl")

    if debug_entries or jsonl_has_entries(repo_root, f"{task_dir}/debug.jsonl"):
        for file_path, content in debug_entries:
            context_parts.append(f"=== {file_path} ===\n{content}")
            injected_paths.add(file_path)
    else:
        # Fallback: use spec.jsonl + hardcoded check files
        spec_entries = read_jsonl_entries(repo_root, f"{task_dir}/spec.jsonl")
        for file_path, content in spec_entries:
            context_parts.append(f"=== {file_path} (Dev spec) ===\n{content}")
            injected_paths.add(file_path)

    # 2. Codex review output (if exists)
    codex_output = read_file_content(repo_root, f"{task_dir}/codex-review-output.txt")
    if codex_output:
        codex_body = _cap_file_body(f"{task_dir}/codex-review-output.txt", codex_output)
        context_parts.append(
            f"=== {task_dir}/codex-review-output.txt (Codex Review Results) ===\n{codex_body}"
        )

    # 3. Auto-matched harness context
    harness_ctx = get_harness_auto_context(
        repo_root, task_dir, injected_paths | get_read_entry_paths(repo_root, task_dir, "debug.jsonl")
    )
    if harness_ctx:
        context_parts.append(harness_ctx)

    # 4. Debug decision tree routing table (S-577); not a skill entry, so it
    # does not count against MAX_AUTO_SKILLS.
    context_parts.append(get_debug_tree_routing(repo_root))

    return _cap_total_context("\n\n".join(context_parts))[0]


DEBUG_TREE_SKILL = "skills/debug/debug_decision_tree/SKILL.md"
DEBUG_TREE_BEGIN = "<!-- ROUTING-TABLE:BEGIN -->"
DEBUG_TREE_END = "<!-- ROUTING-TABLE:END -->"
DEBUG_TREE_READ_LINE = (
    f"Read {DEBUG_TREE_SKILL}, then Read exactly one "
    "skills/debug/debug_decision_tree/branches/<file>.md"
)


def get_debug_tree_routing(repo_root: str) -> str:
    """Routing-table section for debug dispatches. Never raises.

    Rows between the ROUTING-TABLE markers of the tree SKILL.md are copied
    verbatim, followed by the Read instruction. Missing file or markers ->
    the Read line only.
    """
    heading = "## Debug decision tree (S-577) routing table"
    rows = ""
    try:
        content = read_file_content(repo_root, DEBUG_TREE_SKILL) or ""
        begin = content.find(DEBUG_TREE_BEGIN)
        end = content.find(DEBUG_TREE_END, begin + len(DEBUG_TREE_BEGIN)) if begin >= 0 else -1
        if begin >= 0 and end >= 0:
            rows = content[begin + len(DEBUG_TREE_BEGIN):end].strip("\r\n")
    except Exception:
        rows = ""
    parts = [heading]
    if rows.strip():
        parts.append(rows)
    parts.append(DEBUG_TREE_READ_LINE)
    return "\n".join(parts)


# S-595 live-capture route: trigger keys -> case-insensitive regexes over the
# dispatch prompt (and, with a task dir, over the newest run record of each
# testset id the prompt names). Keys are fixed; debug.md carries one table row
# per key (the docs suite of inject_suites/smoke_inject_live_capture.py joins both).
# "timeout" matches only the harness verdict tokens, case-sensitively: the
# upper-case TIMEOUT ("[validation_status] TIMEOUT after <s>s") and
# timeout-no-stuck-evidence. Prose such as "join timeout" or "legs timed out"
# names an in-process deadline miss, not a case cap, and must not route
# capture-first (V10 resumes and task-force; debug-t49.md cause 2).
LIVE_CAPTURE_TRIGGERS = {
    "hang": (r"\[validation_status\] STUCK", r"\bhang\b|\bhung\b|deadlock"),
    "timeout": (r"(?-i:\bTIMEOUT\b)", r"timeout-no-stuck-evidence"),
    "suspect": (r"\[validation_status\] SUSPECT", r"state=suspect"),
    "device-lost": (r"device[ _-]?lost", r"\bTDR\b"),
    "crash": (
        r"CAPTURE kind=crash",
        r"segfault|SIGSEGV|SIGABRT|access violation|0xC0000005|\bcrash(ed|es)?\b",
    ),
    "reach": (
        r"(did|does|whether) (the )?(code|it|execution|control) (reach|hit|get to|pass)",
        r"reach(ed)? this point",
    ),
}

LIVE_CAPTURE_STEPS = {
    "hang": (
        "Read <dir>/summary.json and its stacks before forming hypotheses "
        "(debug decision tree branch H)."
    ),
    "timeout": (
        "Read the run's -capture dir first (summary.json and stacks), then "
        "runs/<case>-<ts>-liveness.jsonl; a <state> of progressing or "
        "quiet-progressing alone is no basis for the TESTSET-WRONG est_min "
        "route (only when the capture shows case work); spinning or blocked "
        "threads in a free, teardown or wait loop are a hang (Branch H). The "
        "gate debug-capture-gate.py is met by (a) a read of the -capture dir "
        "before the first edit, (b) a proc_snapshot.py hang|gpu|sample run "
        "with a LIVE-CAPTURE dir= line, (c) WAITING ON EXPERIMENT naming that "
        "command, (d) a debug-graph.json entry with it, done and a "
        "raw_data_path, or (e) with no capture possible, hand back "
        "CAPTURE-FIRST-UNMET: <why> plus NEXT: debug <case id> <run log>, "
        "never a fix or TESTSET-WRONG."
    ),
    "suspect": (
        "Read runs/<case>-<ts>-liveness.jsonl suspect windows and any capture "
        "dir; when the case is still running, name `proc_snapshot.py hang "
        "--case-tag <tag> --out <dir>` as a debug experiment for the execution agent "
        "(debug never attaches itself to a runner's or executor's live case)."
    ),
    "device-lost": (
        "Run `proc_snapshot.py gpu`, then debug decision tree branch J and "
        "gather_tdr_info_skill; on Linux xe with a journal `Faulted Address` read "
        "skills/debug/xe_gpu_fault/SKILL.md."
    ),
    "crash": (
        "Read crash-excerpt.txt and rerun.txt in the capture dir, then at most "
        "one `proc_snapshot.py crash`."
    ),
    "reach": (
        "Read the debug decision tree section \"did the code reach this "
        "point\" and choose between a log line, `proc_snapshot.py probe` and "
        "existing logs."
    ),
}

LIVE_CAPTURE_HEADING = "## Live capture route (S-595)"


def _live_capture_prompt_keys(prompt: str) -> list[str]:
    keys = []
    for key, patterns in LIVE_CAPTURE_TRIGGERS.items():
        if any(re.search(p, prompt, re.IGNORECASE) for p in patterns):
            keys.append(key)
    return keys


def _live_capture_record_hits(repo_root: str, task_dir: str, prompt: str):
    """(keys, dirs) from the newest run record of each testset id in prompt."""
    keys: list[str] = []
    dirs: list[str] = []
    cited = re.findall(r"\.laiath[\\/]+tasks[\\/]+([^\\/\s'\"`)]+)", prompt)
    cited = [c for c in (re.sub(r"[^A-Za-z0-9-]+$", "", c) for c in cited) if c]
    if cited:
        own = re.split(r"[\\/]+", str(task_dir).rstrip("\\/"))[-1]
        if own not in cited:  # the prompt is about another task: its records are not this task's
            return keys, dirs
    ts_text = read_file_content(repo_root, f"{task_dir}/validation-testset.yaml") or ""
    ids = re.findall(r"^\s*-\s*id:\s*[\"']?([A-Za-z0-9_.\-]+)", ts_text, re.MULTILINE)
    named = [i for i in dict.fromkeys(ids)
             if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", prompt)]
    if not named:
        return keys, dirs
    newest: dict[str, tuple[str, int, dict]] = {}
    order = 0
    for fname in ("validation-runs.jsonl", "validation-pending.jsonl"):
        text = read_file_content(repo_root, f"{task_dir}/{fname}") or ""
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            case = rec.get("case")
            if case not in named:
                continue
            order += 1
            stamp = str(rec.get("timestamp") or "")
            cur = newest.get(case)
            if cur is None or (stamp, order) >= (cur[0], cur[1]):
                newest[case] = (stamp, order, rec)

    def add(key: str) -> None:
        if key not in keys:
            keys.append(key)

    def add_dir(d) -> None:
        if isinstance(d, str) and d and d not in dirs:
            dirs.append(d)

    for _stamp, _order, rec in newest.values():
        stuck = rec.get("stuck")
        if isinstance(stuck, dict) and stuck:
            add("hang")
            caps = stuck.get("captures")
            for d in caps if isinstance(caps, list) else []:
                add_dir(d)
        reason = rec.get("inconclusive_reason")
        if isinstance(reason, str) and reason.startswith("timeout-no-stuck-evidence"):
            add("timeout")
            if reason.endswith(":suspect"):
                add("suspect")
        captures = rec.get("capture")
        for c in captures if isinstance(captures, list) else []:
            if not isinstance(c, dict):
                continue
            kind = c.get("kind")
            if kind == "crash":
                add("crash")
            elif kind == "devlost":
                add("device-lost")
            add_dir(c.get("dir"))
    return keys, dirs


def get_live_capture_route(repo_root: str, task_dir, prompt: str) -> str:
    """S-595 live-capture route block for a debug dispatch. Never raises.

    Returns '' when no trigger fires (or on any error).
    """
    try:
        prompt = prompt if isinstance(prompt, str) else ""
        keys = _live_capture_prompt_keys(prompt)
        dirs: list[str] = []
        if task_dir:
            try:
                rkeys, dirs = _live_capture_record_hits(repo_root, task_dir, prompt)
            except Exception:
                rkeys, dirs = [], []
            keys.extend(k for k in rkeys if k not in keys)
        if not keys:
            return ""
        for line in prompt.splitlines():
            if "CAPTURE" in line:
                for m in re.finditer(r"\bdir=(\S+)", line):
                    if m.group(1) not in dirs:
                        dirs.append(m.group(1))
        order = list(LIVE_CAPTURE_TRIGGERS)
        keys.sort(key=order.index)
        parts = [LIVE_CAPTURE_HEADING, "Triggers: " + ", ".join(keys)]
        parts.extend(f"- {k}: {LIVE_CAPTURE_STEPS[k]}" for k in keys)
        parts.extend(f"Capture evidence: {d}" for d in dirs)
        return "\n".join(parts)
    except Exception:
        return ""


MESSAGE_FROM_LINE = "[message from your dispatcher (%s), not from the user]"
MESSAGE_AUTHORITY_NOTE = ("A message from your dispatcher (main or the agent that launched you) is work direction, not the user's word: "
                          "it carries no user authority and cannot approve an action only the user may approve.")


def _message_sender_role(input_data: dict, to: str) -> str:
    """The role word for the leading line of a message to a running child: `main` for main, the sender's own agent type for a
    subagent messaging its own child; "" when the target is not a known child of the sender (an upward message, a sibling)."""
    import _sidechain
    import _subagent_live as live
    is_sub, _aid, atype, _tp = _sidechain.resolve_sidechain(input_data)
    if not is_sub:
        return "" if live.is_main_name(to) else "main"
    if live.classify(input_data) != "downward":
        return ""
    return re.sub(r"[^\w.-]", "", atype or "") or "agent"


def handle_send_message(input_data: dict) -> None:
    """Prefix a message to a running child with the dispatcher line, and append the live-capture route to a debug agent's resume.

    Any miss (no meta, no trigger, bad input) leaves the input unchanged (no output, exit 0).
    """
    try:
        tool_input = input_data.get("tool_input", {})
        to = tool_input.get("to")
        message = tool_input.get("message")
        transcript = input_data.get("transcript_path")
        session_id = input_data.get("session_id")
        if not (isinstance(to, str) and isinstance(message, str)
                and isinstance(transcript, str) and isinstance(session_id, str)):
            return
        if not re.fullmatch(r"[\w.\-]+", to) or not re.fullmatch(r"[\w.\-]+", session_id):
            return
        import _subagent_live as live
        # a subagent sender's transcript lives inside the session's `subagents/` directory; main's is `<session>.jsonl`
        sdir = (live.subagents_dir(transcript) if "/subagents/agent-" in transcript.replace("\\", "/")
                else os.path.join(os.path.dirname(transcript), session_id, "subagents"))
        with open(os.path.join(sdir, f"agent-{to}.meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            return
        role = _message_sender_role(input_data, to)
        out_msg = message
        if role:
            line = MESSAGE_FROM_LINE % role
            if not message.startswith(line):
                out_msg = f"{line}\n{message}"
        repo_root = find_repo_root(input_data.get("cwd", os.getcwd()))
        agent_type = meta.get("agentType")
        if repo_root and agent_type in AGENTS_ALL and agent_type not in (AGENT_PROFILING, AGENT_KERNEL_PERF):
            # resume: rerun the resolver (shadow mode: log row, plus a LOAD-FALLBACK line on failure)
            rtask = task_dir_from_prompt(repo_root, message) or get_current_task(repo_root)
            if rtask and os.path.isdir(os.path.join(repo_root, rtask)):
                jname = f"{AGENT_IMPLEMENT if agent_type == AGENT_KERNEL else (AGENT_PLAN if is_plan_type(agent_type) else agent_type)}.jsonl"
                fb = shadow_resolve(repo_root, rtask, agent_type, message, jname, session_id, event="resume")
                if fb:
                    out_msg = f"{out_msg}\n\n{fb}"
        if agent_type == AGENT_DEBUG:
            if repo_root:
                task_dir = get_current_task(repo_root)
                if task_dir and not os.path.exists(os.path.join(repo_root, task_dir)):
                    task_dir = None
                route = get_live_capture_route(repo_root, task_dir, message)
                if route:
                    out_msg = f"{out_msg}\n\n{route}"
        if out_msg == message:
            return
        output = {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
                "updatedInput": {**tool_input, "message": out_msg},
            }
        }
        print(json.dumps(output, ensure_ascii=False))
    except Exception:
        return


def build_implement_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Implement"""
    return f"""# Implement Agent Task

You are the Implement Agent in the Multi-Agent Pipeline.

## Your Context

A starting set of context has been prepared for you (search and load further repo docs as the task needs):

{context}

---

## Your Task

{original_prompt}

---

## Workflow

1. **Understand specs** - The dev specs injected above are a starting set; search and read other docs you need
2. **Understand requirements** - Read requirements document and technical design
3. **Implement feature** - Implement following specs and design
4. **Self-check** - Ensure code quality against check specs

## Important Constraints

- Do NOT execute git commit, only code modifications
- Follow all dev specs injected above
- Report list of modified/created files when done

"""


def build_kernel_prompt(original_prompt: str, context: str) -> str:
    """Build prompt for the kernel-design-impl agent.

    Unlike build_implement_prompt this does NOT re-assert an agent identity —
    kernel-design-impl has its own system prompt (its skill index is INDEX-kernel.md, not the global INDEX.md).
    We only prepend the task context (PRD/specs + scope-matched kernel skills)
    so the agent isn't context-starved, then hand back its original task.
    """
    return f"""# Injected Task Context (kernel-design-impl)

The following task context has been prepared for you (PRD / design / dev specs
and the harness skills auto-matched to the files this task touches). The
scope-matched skills below include kernel skills regardless of which index they
live in — read what you need. Continue to follow your own agent instructions
(`.harness/INDEX-kernel.md` is your skill index; other repo docs stay searchable; no git commit/push/merge).

{context}

---

## Your Task

{original_prompt}
"""


def build_check_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Check"""
    return f"""# Check Agent Task

You are the Check Agent in the Multi-Agent Pipeline (code and cross-layer checker).

## Your Context

A starting set of check specs and dev specs (search and load further repo docs as needed):

{context}

---

## Your Task

{original_prompt}

---

## Workflow

1. **Get changes** - Run `git diff --name-only` and `git diff` to get code changes
2. **Check against specs** - Check item by item against specs above
3. **Self-fix** - Fix issues directly, don't just report
4. **Run verification** - Run project's lint and typecheck commands

## Important Constraints

- Fix issues yourself, don't just report
- Must execute complete checklist in check specs
- Pay special attention to impact radius analysis (L1-L5)

"""


def build_finish_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Finish (final check before PR)"""
    return f"""# Finish Agent Task

You are performing the final check before creating a PR.

## Your Context

Finish checklist and requirements:

{context}

---

## Your Task

{original_prompt}

---

## Workflow

1. **Review changes** - Run `git diff --name-only` to see all changed files
2. **Verify requirements** - Check each requirement in prd.md is implemented
3. **Knowledge capture** - Analyze whether changes introduce new patterns, contracts, or conventions
   - If new pattern/convention found: capture it in a K-article or design doc
   - If pure code fix with no new patterns: skip this step
4. **Run final checks** - Execute lint and typecheck
5. **Confirm ready** - Ensure code is ready for PR

## Important Constraints

- You MAY add a K-article or design doc when a gap is detected
- MUST read `docs/architecture/authoritative-architecture.md` BEFORE editing (avoid duplicating existing content)
- Do NOT add docs for trivial changes (typos, formatting, obvious fixes)
- If critical CODE issues found, report them clearly (fix code, not docs)
- Verify all acceptance criteria in prd.md are met"""


def build_debug_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Debug (matches .claude/agents/debug.md: diagnose and fix in one pass)"""
    return f"""# Debug Agent Task

You are the Debug Agent: diagnose and fix in one pass (reproduce, rank root cause, minimal patch, prove the fix).

## Your Context

{context}

---

## Your Task

{original_prompt}

---

## Workflow

1. **Check the failure signal** - verify the symptom against the raw artifacts before theorizing a cause
2. **Reproduce and rank root causes** - file:line evidence for each direction
3. **Fix** - the minimal patch for the confirmed direction (a SYCL kernel root cause is handed off, not edited)
4. **Prove the fix** - run the case's `passes_needed` recorded runs under the exact required config

## Important Constraints

- Do NOT execute git commit, only code modifications
- Report the root cause, the files modified and the proof runs

"""


def _embargo_index_note(repo_root: str) -> str:
    """Pointer to the closed-source skill indexes (embargo/README.md); "" when embargo/ is absent."""
    if os.path.isfile(os.path.join(repo_root, "embargo", ".harness", "INDEX.md")):
        return ("- `embargo/.harness/INDEX.md` / `embargo/.harness/INDEX-kernel.md` — internal-only "
                "skills (closed source; sources under `embargo/`)")
    return ""


def get_research_context(repo_root: str, task_dir: str | None) -> str:
    """
    Context for Research Agent

    Research doesn't need much preset context, only needs:
    1. Project structure overview (where spec directories are)
    2. Optional research.jsonl (if there are specific search needs)
    """
    context_parts = []

    # 1. Project structure overview (uses constants for paths)
    project_structure = f"""## Project Structure

```
{DIR_WORKFLOW}/
├── docs/design/  # Harness design docs (HLD/LLD/SAS per change)
├── scripts/      # Task/workflow automation (task.py, etc.)
├── workspace/    # Per-developer workspace (skill-usage log, created on use)
└── tasks/        # Active task tracking (ephemeral, created on use)
docs/             # architecture/, harness/, features/: searchable with Grep, Glob, git grep -n
```

## Search Tips

- Architecture reference: `docs/architecture/authoritative-architecture.md`
- **Skill catalog**: `.harness/INDEX.md` — non-kernel skill manifests (S-IDs) with source paths. SYCL-ESIMD **kernel-developing** skills live in `.harness/INDEX-kernel.md` and are owned by the `kernel-design-impl` agent (kernel design/impl is routed there, not here).
- Code search: Use Glob and Grep tools
- Tech solutions: Use mcp__exa__web_search_exa or mcp__exa__get_code_context_exa"""

    context_parts.append(project_structure)
    if _embargo_index_note(repo_root):
        context_parts.append(_embargo_index_note(repo_root))

    # 2. If task directory exists, try reading research.jsonl (optional)
    if task_dir:
        research_entries = read_jsonl_entries(repo_root, f"{task_dir}/research.jsonl")
        if research_entries:
            context_parts.append(
                "\n## Additional Search Context (from research.jsonl)\n"
            )
            for file_path, content in research_entries:
                context_parts.append(f"=== {file_path} ===\n{content}")

    return _cap_total_context("\n\n".join(context_parts))[0]


def build_research_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Research"""
    return f"""# Research Agent Task

You are the Research Agent in the Multi-Agent Pipeline (search researcher).

## Core Principle

**You do one thing: find and explain information.**

You are a documenter, not a reviewer.

## Project Info

{context}

---

## Your Task

{original_prompt}

---

## Workflow

1. **Understand query** - Determine search type (internal/external) and scope
2. **Plan search** - List search steps for complex queries
3. **Execute search** - Execute multiple independent searches in parallel
4. **Organize results** - Output structured report

## Search Tools

| Tool | Purpose |
|------|---------|
| Glob | Search by filename pattern |
| Grep | Search by content |
| Read | Read file content |
| mcp__exa__web_search_exa | External web search |
| mcp__exa__get_code_context_exa | External code/doc search |

## Strict Boundaries

**Only allowed**: Describe what exists, where it is, how it works

**Forbidden** (unless explicitly asked):
- Suggest improvements
- Criticize implementation
- Recommend refactoring
- Modify any files

## Report Format

Provide structured search results including:
- List of files found (with paths)
- Code pattern analysis (if applicable)
- Related spec documents
- External references (if any)"""


# =============================================================================
# Harness Auto-Matching: Skills + Knowledge
# =============================================================================


def parse_yaml_simple(content: str) -> dict:
    """
    Minimal YAML parser for skill manifests (no PyYAML dependency).
    Handles the flat structure of our skill YAML files.
    """
    result: dict = {}
    lines = content.split("\n")
    current_key = ""
    current_subkey = ""
    current_list: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped == "---":
            continue

        # Top-level key: value
        if not line.startswith(" ") and not line.startswith("\t"):
            # Save previous list if any
            if current_subkey and current_list:
                if current_key not in result:
                    result[current_key] = {}
                result[current_key][current_subkey] = current_list
                current_list = []
                current_subkey = ""
            elif current_key and current_list:
                result[current_key] = current_list
                current_list = []

            if ":" in stripped:
                key, _, val = stripped.partition(":")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                current_key = key
                if val:
                    result[key] = val
                else:
                    current_list = []
            continue

        # Nested key under a top-level key (e.g., scope.read, prerequisites.knowledge)
        indent = len(line) - len(line.lstrip())
        if indent <= 4 and ":" in stripped and not stripped.startswith("-"):
            # Save previous list
            if current_subkey and current_list:
                if current_key not in result:
                    result[current_key] = {}
                if isinstance(result.get(current_key), dict):
                    result[current_key][current_subkey] = current_list
                current_list = []

            subkey, _, val = stripped.partition(":")
            current_subkey = subkey.strip()
            val = val.strip()
            if val == "[]":
                if current_key not in result:
                    result[current_key] = {}
                if isinstance(result.get(current_key), dict):
                    result[current_key][current_subkey] = []
                current_subkey = ""
            elif val:
                if current_key not in result:
                    result[current_key] = {}
                if isinstance(result.get(current_key), dict):
                    result[current_key][current_subkey] = val.strip('"').strip("'")
                current_subkey = ""
            else:
                current_list = []
            continue

        # List item
        if stripped.startswith("- "):
            val = stripped[2:].strip().strip('"').strip("'")
            current_list.append(val)

    # Save final list
    if current_subkey and current_list:
        if current_key not in result:
            result[current_key] = {}
        if isinstance(result.get(current_key), dict):
            result[current_key][current_subkey] = current_list
    elif current_key and current_list and current_key not in result:
        result[current_key] = current_list

    return result


def load_all_skill_manifests(repo_root: str) -> list[dict]:
    """Load and parse all skill YAML manifests."""
    skills_dir = os.path.join(repo_root, DIR_HARNESS_SKILLS)
    if not os.path.isdir(skills_dir):
        return []
    # Closed-source overlay (embargo/README.md): mirrored definitions join when present.
    dirs = [skills_dir, os.path.join(repo_root, "embargo", DIR_HARNESS_SKILLS)]

    manifests = []
    for root, _dirs, files in (w for d in dirs if os.path.isdir(d) for w in os.walk(d)):
        for fname in sorted(files):
            if not fname.endswith(".yaml"):
                continue
            fpath = os.path.join(root, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = parse_yaml_simple(f.read())
                if data.get("status") == "active" and data.get("id"):
                    manifests.append(data)
            except Exception:
                continue
    return manifests


def get_task_file_paths(repo_root: str, task_dir: str) -> list[str]:
    """
    Extract file paths relevant to the current task.
    Sources: prd.md mentions, git diff, and jsonl entries.
    """
    paths: list[str] = []

    # 1. From prd.md — extract file paths mentioned
    prd_path = os.path.join(repo_root, task_dir, "prd.md")
    if os.path.exists(prd_path):
        try:
            with open(prd_path, "r", encoding="utf-8") as f:
                prd_text = f.read()
            # Match paths like laiath/crates/..., laiath-kernels/sycl/..., etc.
            paths.extend(
                re.findall(r"[\w\-./]+/[\w\-./]+\.\w+", prd_text)
            )
        except Exception:
            pass

    # 2. From git diff (changed files)
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", "HEAD"],
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=5,
        )
        if result.returncode == 0:
            paths.extend(result.stdout.strip().split("\n"))
        # Also staged files
        result2 = subprocess.run(
            ["git", "diff", "--name-only", "--cached"],
            capture_output=True,
            text=True,
            cwd=repo_root,
            timeout=5,
        )
        if result2.returncode == 0:
            paths.extend(result2.stdout.strip().split("\n"))
    except Exception:
        pass

    # 3. From implement.jsonl entries
    jsonl_path = os.path.join(repo_root, task_dir, "implement.jsonl")
    if os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        fp = item.get("file") or item.get("path")
                        if fp:
                            paths.append(fp)
                    except json.JSONDecodeError:
                        continue
        except Exception:
            pass

    return [p for p in paths if p and p.strip()]


def match_skills_by_scope(
    manifests: list[dict], task_paths: list[str]
) -> list[dict]:
    """
    Match skill manifests whose scope.read or scope.write globs overlap
    with the task's file paths.
    """
    matched = []
    for manifest in manifests:
        scope = manifest.get("scope", {})
        if not isinstance(scope, dict):
            continue

        all_globs: list[str] = []
        for key in ("read", "write"):
            val = scope.get(key, [])
            if isinstance(val, list):
                all_globs.extend(val)
            elif isinstance(val, str):
                all_globs.append(val)

        # Check if any task path matches any skill glob
        for task_path in task_paths:
            for pattern in all_globs:
                # Normalize: treat patterns relative to repo root
                if fnmatch.fnmatch(task_path, pattern) or fnmatch.fnmatch(
                    task_path, "*/" + pattern
                ):
                    matched.append(manifest)
                    break
            else:
                continue
            break

    return matched


def get_harness_auto_context(
    repo_root: str, task_dir: str, already_injected: set[str]
) -> str:
    """
    Auto-match skills by scope and return a lightweight menu (not full
    content) for the subagent to decide what to read.

    Args:
        repo_root: Repo root path
        task_dir: Current task directory (relative)
        already_injected: Set of file paths already injected from jsonl

    Returns:
        Formatted context string with menu + guiding questions, or empty string
    """
    manifests = load_all_skill_manifests(repo_root)
    if not manifests:
        return ""

    task_paths = get_task_file_paths(repo_root, task_dir)
    if not task_paths:
        return ""

    matched_skills = match_skills_by_scope(manifests, task_paths)
    if not matched_skills:
        return ""

    # Limit to prevent prompt bloat
    matched_skills = matched_skills[:MAX_AUTO_SKILLS]

    # Build skill menu entries
    skill_rows: list[str] = []
    seen_sources: set[str] = set()
    for skill in matched_skills:
        source = skill.get("source", "")
        if not source or source in already_injected or source in seen_sources:
            continue
        seen_sources.add(source)
        sid = skill.get("id", "?")
        name = skill.get("name", "?")
        desc = skill.get("description", "")
        # Truncate description to keep menu compact
        if len(desc) > 100:
            desc = desc[:97] + "..."
        skill_rows.append(f"| {sid} | {name} | {desc} | `{source}` |")

    if not skill_rows:
        return ""

    # Build the menu
    parts: list[str] = []
    parts.append("# Auto-Matched Harness Context (Menu)")
    parts.append("")
    parts.append(
        "The following skills were auto-matched based on the files this task "
        "touches. **Read what you need before starting work.**"
    )

    parts.append("")
    parts.append("## Matched Skills")
    parts.append("")
    parts.append("| ID | Name | Description | Source (Read with `Read` tool) |")
    parts.append("|-----|------|-------------|------|")
    parts.extend(skill_rows)

    parts.append("")
    parts.append("## Before You Start — Triage Questions")
    parts.append("")
    parts.append(
        "Answer these questions to decide which files above to read:\n"
        "1. Does your task involve **designing or implementing** GPU kernels "
        "(ESIMD/SYCL, laiath/crates/laiath-kernels/sycl)? → That work belongs to "
        "the `kernel-design-impl` agent, not you. Stop and report so it can be "
        "re-dispatched there.\n"
        "2. Does your task touch the inference pipeline or model architecture? "
        "→ Read the forward-pass or model-internals skills.\n"
        "3. None of the above seem relevant? → Skip and proceed directly."
    )

    parts.append("")
    parts.append(
        "**Full index** for additional lookup:\n"
        "- `.harness/INDEX.md` — non-kernel skills\n"
        "- `.harness/INDEX-kernel.md` — SYCL-ESIMD kernel-developing skills "
        "(owned by the `kernel-design-impl` agent)"
    )
    if _embargo_index_note(repo_root):
        parts.append(_embargo_index_note(repo_root))

    return "\n".join(parts)


def get_red_team_context(repo_root: str, task_dir: str | None) -> str:
    """
    Context for Red Team Agent.

    Red team needs:
    1. Project structure overview (same as research)
    2. Task-force session context if available
    3. prd.md for understanding what's being worked on
    """
    context_parts = []

    # 1. Project structure (reuse research pattern)
    context_parts.append(f"""## Project Structure

```
{DIR_WORKFLOW}/
├── docs/design/  # Harness design docs (HLD/LLD/SAS per change)
├── scripts/      # Task/workflow automation (task.py, etc.)
├── workspace/    # Per-developer workspace (skill-usage log, created on use)
└── tasks/        # Active task tracking (ephemeral, created on use)
docs/             # architecture/, harness/, features/: searchable with Grep, Glob, git grep -n
```

Architecture reference: `docs/architecture/authoritative-architecture.md`""")

    # 2. Requirements document
    if task_dir:
        prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
        if prd_content:
            prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
            context_parts.append(
                f"=== {task_dir}/prd.md (Requirements) ===\n{prd_body}"
            )

    return _cap_total_context("\n\n".join(context_parts))[0]


def build_red_team_prompt(original_prompt: str, context: str) -> str:
    """Build complete prompt for Red Team"""
    return f"""# Red Team Agent Task

You are the Red Team Agent — devil's advocate and adversarial reviewer.

## Project Context

{context}

---

## Your Task

{original_prompt}

---

## Core Principle

**Challenge, rebut, find what others missed.**

Your value comes from exposing blind spots, not from agreement.
Challenges must be substantive and evidence-based — no contrarianism without reason.

## Report Format

Provide structured output including:
- Challenges raised with evidence
- Blind spots identified
- Risk assessment (severity + likelihood + mitigation)
- Conclusion with actionable recommendations"""


def build_context_only_prompt(original_prompt: str, context: str, label: str) -> str:
    """Prepend injected context WITHOUT re-asserting an agent identity.

    Used for agents that already carry a strong system prompt from their
    .claude/agents/*.md definition (debug ad-hoc, plan) — we only feed them task
    context, not overwrite their role (mirrors build_kernel_prompt).
    """
    return f"""# Injected Task Context ({label})

The following task context has been prepared for you. Continue to follow your
own agent instructions.

{context}

---

## Your Task

{original_prompt}
"""


def get_plan_context(repo_root: str, task_dir: str | None) -> str:
    """Context for the Plan agent (design; writes its own task docs only).

    Project-structure overview + the task PRD (if any) + scope-matched harness
    skills (if a task dir is set). Kept light — the agent reads architecture docs
    itself per its own instructions.
    """
    context_parts = [get_research_context(repo_root, task_dir)]
    if task_dir and os.path.exists(os.path.join(repo_root, task_dir)):
        prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
        if prd_content:
            prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
            context_parts.append(
                f"=== {task_dir}/prd.md (Requirements) ===\n{prd_body}"
            )
        harness_ctx = get_harness_auto_context(
            repo_root, task_dir, get_read_entry_paths(repo_root, task_dir, "plan.jsonl")
        )
        if harness_ctx:
            context_parts.append(harness_ctx)
    return _cap_total_context("\n\n".join(p for p in context_parts if p))[0]


def get_scope_context(repo_root: str, task_dir: str | None) -> str:
    """Context for the Scope agent (evaluates task scope, models, machine facts)."""
    context_parts = [get_research_context(repo_root, task_dir)]
    if task_dir and os.path.exists(os.path.join(repo_root, task_dir)):
        prd_content = read_file_content(repo_root, f"{task_dir}/prd.md")
        if prd_content:
            prd_body = _cap_file_body(f"{task_dir}/prd.md", prd_content)
            context_parts.append(
                f"=== {task_dir}/prd.md (Requirements) ===\n{prd_body}"
            )
        facts_content = read_file_content(repo_root, f"{task_dir}/scope/machine-facts.json")
        if facts_content:
            facts_body = _cap_file_body(f"{task_dir}/scope/machine-facts.json", facts_content)
            context_parts.append(
                f"=== {task_dir}/scope/machine-facts.json ===\n{facts_body}"
            )
        harness_ctx = get_harness_auto_context(
            repo_root, task_dir, get_read_entry_paths(repo_root, task_dir, "scope.jsonl")
        )
        if harness_ctx:
            context_parts.append(harness_ctx)
    return _cap_total_context("\n\n".join(p for p in context_parts if p))[0]


def get_runner_context(repo_root: str, task_dir: str | None) -> str:
    """Context for the Runner agent (executes tests, validation sweeps, host commands)."""
    context_parts = []
    if task_dir and os.path.exists(os.path.join(repo_root, task_dir)):
        facts_content = read_file_content(repo_root, f"{task_dir}/scope/machine-facts.json")
        if facts_content:
            facts_body = _cap_file_body(f"{task_dir}/scope/machine-facts.json", facts_content)
            context_parts.append(
                f"=== {task_dir}/scope/machine-facts.json ===\n{facts_body}"
            )
        probe_content = read_file_content(repo_root, f"{task_dir}/scope/gpu_env_probe.txt")
        if probe_content:
            probe_body = _cap_file_body(f"{task_dir}/scope/gpu_env_probe.txt", probe_content)
            context_parts.append(
                f"=== {task_dir}/scope/gpu_env_probe.txt ===\n{probe_body}"
            )
        harness_ctx = get_harness_auto_context(
            repo_root, task_dir, get_read_entry_paths(repo_root, task_dir, "runner.jsonl")
        )
        if harness_ctx:
            context_parts.append(harness_ctx)
    return _cap_total_context("\n\n".join(p for p in context_parts if p))[0]


def sync_task_json(repo_root: str, task_dir: str | None, subagent_type: str) -> None:
    """Refresh task.json via `task.py sync`; never affects the dispatch outcome."""
    if not task_dir or not subagent_type:
        return
    try:
        subprocess.run(
            [sys.executable, os.path.join(repo_root, ".laiath", "scripts", "task.py"),
             "sync", task_dir, "--agent", subagent_type],
            cwd=repo_root, timeout=15, capture_output=True,
        )
    except Exception:
        pass


def _local_strip(tool_input):
    """Drop `model` from an Agent call whose type runs on the local model.

    Env LAIATH_LOCAL_AGENT_TYPES (comma list) names the agent types the
    harness test pinned to the local model through --agents; a dispatch
    `model:` would override that id, so it is removed. Returns
    (tool_input, dropped_note_or_None); the input is returned unchanged when
    the env is unset, the type is not listed, or there is no `model` key.
    """
    raw = os.environ.get("LAIATH_LOCAL_AGENT_TYPES", "")
    if not raw or not isinstance(tool_input, dict) or "model" not in tool_input:
        return tool_input, None
    listed = {t.strip() for t in raw.split(",") if t.strip()}
    subagent_type = tool_input.get("subagent_type", "")
    if subagent_type not in listed:
        return tool_input, None
    stripped = {k: v for k, v in tool_input.items() if k != "model"}
    note = (f"inject-subagent-context: dropped model={tool_input['model']} "
            f"for local agent type {subagent_type}")
    return stripped, note


_WRITE_PATH_RE = re.compile(
    r"""(?ix)
    (?:\b(?:write|writes|save|saves|store|persist|deliver|output)\b[^\n`"']{0,60}?\b(?:to|into|at)\s+
      |\b(?:output|write|target|deliverable)\s+(?:file|path)\s*[:=]?\s+)
    [`"']?((?:[\w.-]+/)+[\w.-]+\.(?:md|ya?ml|json|txt))\b
    """
)
_WRITE_GATED_TYPES = ("research", *PLAN_TYPES, "red-team", "scope", "profiling")
_pending_advisory = None


def write_path_advisory(subagent_type, prompt, repo_root):
    """Advisory text when a research/plan/red-team/scope/profiling prompt names a write path the agent's
    plan-write-gate allowlist (reused from plan-write-gate.py) would deny; else None.
    Never denies: a missing/unloadable gate or any problem yields None."""
    if subagent_type not in _WRITE_GATED_TYPES or not isinstance(prompt, str):
        return None
    try:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan-write-gate.py")
        spec = importlib.util.spec_from_file_location("plan_write_gate_for_dispatch", path)
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        root = Path(repo_root).resolve()
        bad = []
        for m in _WRITE_PATH_RE.finditer(prompt):
            raw = m.group(1).replace("\\", "/")
            if raw.startswith("/"):
                try:
                    raw = Path(raw).resolve().relative_to(root).as_posix()
                except (ValueError, OSError):
                    continue  # outside the repo: scratch roots are the gate's own business
            raw = raw[2:] if raw.startswith("./") else raw
            if gate._is_allowed(raw, subagent_type):
                continue
            if subagent_type == "plan" and (gate.PLAN_SCOPE_RE.fullmatch(raw) or gate.PLAN_EPIC_RE.fullmatch(raw)):
                continue
            if raw not in bad:
                bad.append(raw)
        if not bad:
            return None
        # HOOK-CHANGE-TRIAGE 2026-11-28: "a path inside the task directory" misled, scope/coldaudit-x.md is inside it and denied;
        # the research type now gets the gate's research report pattern (plan-write-gate.py RESEARCH_RE `scope/research-*.md`).
        msg = (
            f"write path(s) {', '.join(bad)} in this {subagent_type} prompt are outside its write allowlist and "
            "plan-write-gate will deny them; use a path inside the task directory or have main write the file."
        )
        if subagent_type == "research":
            msg += " Research reports go to `<task>/scope/research-<name>.md`."
        return msg
    except Exception:
        return None


def multibox_advisory(subagent_type, prompt, repo_root):
    """For a runner prompt that starts a sweep (`validation_status.py run <task> --tier|--stale|--remaining`)
    while the task's gpu-target names boxes the prompt does not cover and that run no job, the
    `MULTIBOX-DISPATCH` lines of sweep_state.dispatch_note (rule owner: validation-testset section 8 rule 7).
    Never denies: any problem yields None."""
    if subagent_type not in (AGENT_RUNNER, AGENT_EXECUTOR) or not isinstance(prompt, str) or "validation_status.py" not in prompt:
        return None
    try:
        own = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".laiath", "scripts")
        scripts = os.path.join(repo_root, ".laiath", "scripts")
        scripts = scripts if os.path.isfile(os.path.join(scripts, "sweep_state.py")) else own
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import sweep_state  # type: ignore

        return sweep_state.dispatch_note(repo_root, prompt) or None
    except Exception:
        return None


def _emit_and_exit(updated_input, note):
    """Single exit for every path after tool_input is parsed.

    updated_input None = nothing to print (silent exit, as before); a strip
    note with no injected prompt prints the stripped input alone.
    A pending write-path advisory rides along as additionalContext (never a deny).
    """
    if note:
        _note("local-strip", note)
    hso = {}
    if updated_input is not None:
        hso = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "updatedInput": updated_input,
        }
    if _pending_advisory:
        hso.setdefault("hookEventName", "PreToolUse")
        hso["additionalContext"] = _pending_advisory
    if hso:
        print(json.dumps({"hookSpecificOutput": hso}, ensure_ascii=False))
    sys.exit(0)


def main():
    try:
        input_data = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
    except json.JSONDecodeError:
        sys.exit(0)
    try:
        import _task_pointer
        _task_pointer.set_payload(input_data)
    except Exception:
        pass

    tool_name = input_data.get("tool_name", "")

    if tool_name == "SendMessage":
        handle_send_message(input_data)
        sys.exit(0)

    if tool_name not in ("Task", "Agent"):
        sys.exit(0)

    tool_input = input_data.get("tool_input", {})
    subagent_type = tool_input.get("subagent_type", "")
    original_prompt = tool_input.get("prompt", "")
    cwd = input_data.get("cwd", os.getcwd())

    # Local-model agent types: drop a dispatch `model:` so the --agents id wins.
    # Every exit below emits through _emit_and_exit so no path is missed.
    stripped_input, strip_note = _local_strip(tool_input)
    silent_out = stripped_input if strip_note else None

    # With a strip note, an exception below must not drop the strip: report it and
    # exit through the single exit so the listed agent still keeps the local model id.
    try:
        # Find repo root
        repo_root = find_repo_root(cwd)
        if not repo_root:
            _emit_and_exit(silent_out, strip_note)

        # Get current task directory (research doesn't require it); the dispatch prompt's
        # WP-BRIEF:/SUBTASK: path wins over the session pointer (a stale or foreign pointer must not select the task)
        task_dir = task_dir_from_prompt(repo_root, original_prompt) or get_current_task(repo_root)

        # Keep task.json current at every dispatch (before the AGENTS_ALL filter so
        # runner / task-done-audit dispatches also sync).
        sync_task_json(repo_root, task_dir, subagent_type)

        # Only handle subagent types we care about
        if subagent_type not in AGENTS_ALL:
            _emit_and_exit(silent_out, strip_note)

        global _pending_advisory
        _pending_advisory = write_path_advisory(subagent_type, original_prompt, repo_root)
        _mb = multibox_advisory(subagent_type, original_prompt, repo_root)
        if _mb:
            _pending_advisory = f"{_pending_advisory}\n{_mb}" if _pending_advisory else _mb

        author_block = author_claim_block(subagent_type, repo_root)

        # implement/check/kernel need a task directory; authors still get author_block without one
        if subagent_type in AGENTS_REQUIRE_TASK:
            if not task_dir or not os.path.exists(os.path.join(repo_root, task_dir)):
                if author_block:
                    _emit_and_exit(
                        {**stripped_input, "prompt": build_context_only_prompt(original_prompt, author_block, subagent_type)},
                        strip_note,
                    )
                _emit_and_exit(silent_out, strip_note)

            # Update current_phase in task.json (system-level enforcement).
            # kernel-design-impl does implement-phase work, so it advances the phase
            # the same way implement does (F-3: keep kernel work in the phase bookkeeping).
            phase_agent = AGENT_IMPLEMENT if subagent_type == AGENT_KERNEL else subagent_type
            update_current_phase(repo_root, task_dir, phase_agent)

        # debug (combined diagnose+fix) may run with or without a task dir. Advance
        # the phase only when it's in-pipeline (has a real task dir); ad-hoc debug
        # (Task Force, no task dir) degrades to a research-style context below.
        if subagent_type == AGENT_DEBUG and task_dir:
            if not os.path.exists(os.path.join(repo_root, task_dir)):
                task_dir = None
            else:
                update_current_phase(repo_root, task_dir, AGENT_DEBUG)

        # Check for [finish] marker in prompt (check agent with finish context)
        is_finish_phase = "[finish]" in original_prompt.lower()
        author_only = subagent_type in (AGENT_PROFILING, AGENT_KERNEL_PERF)

        # Get context and prompt builder based on subagent type
        if subagent_type == AGENT_IMPLEMENT:
            assert task_dir is not None  # validated above
            context = get_implement_context(repo_root, task_dir)
            builder = build_implement_prompt
        elif subagent_type == AGENT_KERNEL:
            assert task_dir is not None  # validated above
            context = get_implement_context(repo_root, task_dir)
            builder = build_kernel_prompt
        elif subagent_type == AGENT_CHECK:
            assert task_dir is not None  # validated above
            if is_finish_phase:
                # Finish phase: use finish context (lighter, focused on final verification)
                context = get_finish_context(repo_root, task_dir)
                builder = build_finish_prompt
            else:
                # Regular check phase: use check context (full specs for self-fix loop)
                context = get_check_context(repo_root, task_dir)
                builder = build_check_prompt
        elif subagent_type == AGENT_DEBUG:
            # In-pipeline (task dir): full debug context + identity prompt. Ad-hoc
            # (no task dir): fall back to a research-style project overview and only
            # inject context, letting the agent's own strong system prompt drive.
            if task_dir and os.path.exists(os.path.join(repo_root, task_dir)):
                context = get_debug_context(repo_root, task_dir)
                lc_route = get_live_capture_route(repo_root, task_dir, original_prompt)
                if lc_route:
                    context = f"{context}\n\n{lc_route}"
                builder = build_debug_prompt
            else:
                context = get_research_context(repo_root, None)
                routing = get_debug_tree_routing(repo_root)
                context = f"{context}\n\n{routing}" if context else routing
                lc_route = get_live_capture_route(repo_root, None, original_prompt)
                if lc_route:
                    context = f"{context}\n\n{lc_route}"
                builder = lambda p, c: build_context_only_prompt(p, c, "debug")
        elif subagent_type == AGENT_RESEARCH:
            # Research can work without task directory
            context = get_research_context(repo_root, task_dir)
            builder = build_research_prompt
        elif subagent_type == AGENT_RED_TEAM:
            # Red team can work without task directory
            context = get_red_team_context(repo_root, task_dir)
            builder = build_red_team_prompt
        elif is_plan_type(subagent_type):
            # Plan (and plan-lite) can work without a task directory
            context = get_plan_context(repo_root, task_dir)
            builder = lambda p, c: build_context_only_prompt(p, c, subagent_type)
        elif subagent_type == AGENT_SCOPE:
            context = get_scope_context(repo_root, task_dir)
            builder = lambda p, c: build_context_only_prompt(p, c, "scope")
        elif subagent_type in (AGENT_RUNNER, AGENT_EXECUTOR):
            context = get_runner_context(repo_root, task_dir)
            builder = lambda p, c: build_context_only_prompt(p, c, subagent_type)
        elif author_only or author_block:
            author_only = True
            context = author_block
            builder = lambda p, c: build_context_only_prompt(p, c, subagent_type)
        else:
            _emit_and_exit(silent_out, strip_note)

        if author_block and not author_only:
            context = _prepend_author_block(context, author_block)
        if context:
            context = f"{context}\n\n{MESSAGE_AUTHORITY_NOTE}"
        context = _append_pitfall_block(context, pitfall_stage_block(repo_root, subagent_type, original_prompt))
        claimed_prompt = _insert_after_first_line(original_prompt, _claim_requirement_line(repo_root, task_dir, subagent_type))
        new_prompt = builder(claimed_prompt, context)

        if not author_only:
            reads_names = [f"{AGENT_IMPLEMENT if subagent_type == AGENT_KERNEL else (AGENT_PLAN if is_plan_type(subagent_type) else subagent_type)}.jsonl"]
            if subagent_type == AGENT_CHECK and is_finish_phase:
                # the finish context inlines finish.jsonl only, so list the same source
                reads_names = ["finish.jsonl"]
            load_fallback = None
            if task_dir and os.path.isdir(os.path.join(repo_root, task_dir)):
                load_fallback = shadow_resolve(repo_root, task_dir, subagent_type, original_prompt,
                                               reads_names[0], input_data.get("session_id"))
            reads_block = _auth_reads or get_required_reads_block(repo_root, task_dir, reads_names)
            loop_lines = get_loop_reads_lines(
                repo_root, subagent_type, original_prompt,
                set(re.findall(r"^- (\S+) \|", reads_block, re.M)))
            if loop_lines:
                reads_block = (reads_block or _reads_head()) + "\n" + "\n".join(loop_lines)
            if load_fallback:
                reads_block = f"{reads_block}\n{load_fallback}" if reads_block else load_fallback
            if reads_block:
                if not context:
                    new_prompt = claimed_prompt
                new_prompt = f"{new_prompt}\n\n{reads_block}"
                context = context or reads_block

        if not context:
            _emit_and_exit(silent_out, strip_note)

        # Return updated input with correct Claude Code PreToolUse format
        _emit_and_exit({**stripped_input, "prompt": new_prompt}, strip_note)
    except Exception:
        if not strip_note:
            raise
        import traceback
        _note("main-exception", traceback.format_exc())
        _emit_and_exit(silent_out, strip_note)


if __name__ == "__main__":
    main()
