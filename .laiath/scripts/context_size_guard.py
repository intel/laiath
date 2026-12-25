#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Mechanical regression guard for LAIATH context-injection size limits (SID-010).

Enforces checks C-CI01 through C-CI10 across hooks, workflow task-type slices,
PostToolUse warnings, static repo path literals, skill/command/agent metadata,
line lengths, root CLAUDE.md + .claude/rules/, skill entry files, and docs.

Stdlib only. Exit 0 when all checks pass; exit 1 when any check fails.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laiath_tmp  # noqa: E402

HOOK_CHAR_CAP = 8500
HOOK_BYTE_CAP = 9500
SLICE_CHAR_CAP = 7500
POST_TOOL_CHAR_CAP = 4000
SKILL_DESC_CAP = 1024
COMMAND_DESC_CAP = 200
AGENT_DESC_CAP = 600
LINE_LEN_CAP = 500
CLAUDE_MD_LINE_CAP = 200
RULE_CHAR_CAP = 32000
ENTRY_CHAR_CAP = 18000
ENTRY_LINE_CAP = 500
DOC_BYTE_CAP = 90000

EXEMPT_LINE_LEN_RELPATHS = frozenset(
    {
        "docs/standards/hook-script-programming-standard.md",
    }
)

REQUIRED_LEAF_OMIT_CLAUDE_MD = (
    "claim-reviewer",
    "claim-audit-dispatcher",
    "option-scout",
    "option-reviewer",
    "runner",
    "executor",
    "kernel-implement",
)

SESSION_START_INJECTORS = (
    "session-start.py",
    "inject-workflow-context.py",
    "inject-guidelines-context.py",
    "option-pipeline-conduct.py",
    "inject-subtasks-ledger.py",
)

STATIC_REPO_PATH_RE = re.compile(
    r"^(?:"
    r"\.claude/(?:commands|agents|hooks|rules)/[A-Za-z0-9_./-]+"
    r"|\.laiath/(?:scripts/[A-Za-z0-9_./-]+|workflow\.md|context-types\.json)"
    r"|docs/(?:standards|harness|architecture|features)/[A-Za-z0-9_./-]+"
    r"|skills/[A-Za-z0-9_-]+/[A-Za-z0-9_./-]+"
    r")$"
)

OPTIONAL_RUNTIME_PATHS = frozenset(
    {
        ".claude/settings.local.json",
        ".claude/hooks/settings.local.json",
    }
)


def _rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def parse_frontmatter(text: str) -> dict[str, Any] | None:
    """Minimal stdlib YAML frontmatter parser for scalar, folded, literal, and bool keys."""
    if not text.startswith("---\n") and not text.startswith("---\r\n"):
        return None
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return None

    fm_lines = lines[1:end_idx]
    result: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        raw = fm_lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if raw[0].isspace() or ":" not in raw:
            i += 1
            continue
        key, rest = raw.split(":", 1)
        key = key.strip()
        val = rest.strip()
        if val in (">", ">-", ">+", "|", "|-", "|+"):
            fold = val.startswith(">")
            block: list[str] = []
            i += 1
            while i < len(fm_lines):
                nxt = fm_lines[i]
                if nxt.strip() == "":
                    block.append("")
                    i += 1
                    continue
                if len(nxt) > len(nxt.lstrip(" ")):
                    block.append(nxt.strip() if fold else nxt.lstrip(" "))
                    i += 1
                    continue
                break
            if fold:
                paras: list[str] = []
                cur: list[str] = []
                for item in block:
                    if item == "":
                        if cur:
                            paras.append(" ".join(cur))
                            cur = []
                    else:
                        cur.append(item)
                if cur:
                    paras.append(" ".join(cur))
                result[key] = "\n\n".join(paras).strip()
            else:
                result[key] = "\n".join(block).strip()
            continue

        if val == "":
            cont: list[str] = []
            i += 1
            while i < len(fm_lines):
                nxt = fm_lines[i]
                if nxt.strip() == "":
                    i += 1
                    continue
                if len(nxt) > len(nxt.lstrip(" ")) and not nxt.lstrip().startswith("- "):
                    cont.append(nxt.strip())
                    i += 1
                    continue
                break
            result[key] = " ".join(cont).strip()
            continue

        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        if val == "true":
            result[key] = True
        elif val == "false":
            result[key] = False
        else:
            result[key] = val
        i += 1
    return result


def _violation(check_id: str, path: str, detail: str) -> dict[str, str]:
    return {"check_id": check_id, "path": path, "detail": detail}


def _extract_hook_commands(hook_entries: list[dict[str, Any]]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for block in hook_entries:
        if not isinstance(block, dict):
            continue
        matcher = str(block.get("matcher", ""))
        for h in block.get("hooks") or []:
            if not isinstance(h, dict):
                continue
            cmd_parts = [str(h.get("command", ""))] + [
                str(a) for a in (h.get("args") or [])
            ]
            joined = " ".join(cmd_parts)
            found.append((matcher, joined))
    return found


def _build_temp_sandbox(root: Path, hooks_dir: Path, tmp_dir: str) -> Path:
    proj = Path(tmp_dir) / "proj"
    dst_hooks = proj / ".claude" / "hooks"
    dst_hooks.mkdir(parents=True, exist_ok=True)
    if hooks_dir.is_dir():
        for item in hooks_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, dst_hooks / item.name)
    settings_src = root / ".claude" / "settings.json"
    if settings_src.is_file():
        shutil.copy2(settings_src, proj / ".claude" / "settings.json")

    laiath_src = root / ".laiath"
    if laiath_src.is_dir():
        shutil.copytree(
            laiath_src,
            proj / ".laiath",
            ignore=shutil.ignore_patterns(
                "tasks",
                "__pycache__",
                "tests",
                "telemetry",
                "tmp",
                ".option-pipeline",
                ".claim-ledger",
                ".current-task",
                ".sessions",
            ),
        )

    docs_std_src = root / "docs" / "standards"
    if docs_std_src.is_dir():
        (proj / "docs").mkdir(parents=True, exist_ok=True)
        shutil.copytree(docs_std_src, proj / "docs" / "standards")

    harness_dir = proj / ".harness"
    harness_dir.mkdir(parents=True, exist_ok=True)
    (harness_dir / "INDEX.md").write_text("# Non-kernel skill index\n", encoding="utf-8")
    (harness_dir / "INDEX-kernel.md").write_text("# Kernel skill index\n", encoding="utf-8")

    task_rel = ".laiath/tasks/11-14-guard-probe"
    task_dir = proj / task_rel
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "task.json").write_text(
        json.dumps({"status": "in_progress", "meta": {"task_type": "model-enable"}}),
        encoding="utf-8",
    )
    # legacy no-sid pointer: the guard runs without a session id, so the fallback file is what it reads
    (proj / ".laiath" / ".current-task").write_text(task_rel, encoding="utf-8")

    items: dict[str, Any] = {}
    order: list[str] = []
    for idx in range(1, 36):
        sid = f"S{idx:02d}"
        order.append(sid)
        items[sid] = {
            "id": sid,
            "title": f"Subtask item {idx} verifying bounded compaction summary output",
            "status": "in_progress" if idx == 1 else "pending",
            "parent": None,
            "deps": [],
            "notes": "",
        }
    (task_dir / "subtasks.json").write_text(
        json.dumps({"schema": "laiath.subtasks/v1", "order": order, "items": items}),
        encoding="utf-8",
    )

    op_dir = proj / ".laiath" / ".option-pipeline"
    op_dir.mkdir(parents=True, exist_ok=True)
    ledger_rows: list[str] = []
    for idx in range(1, 20):
        row = {
            "session_id": "guard-sess",
            "surface": "SessionStart",
            "decision": {
                "id": f"D-{idx:02d}",
                "topic": f"Bounded lesson topic {idx}",
                "chosen": "A",
                "lesson": (
                    f"Lesson {idx}: keep hook outputs well under the 10,000-character "
                    "truncation boundary with explicit caps."
                ),
                "revisit_trigger": f"Trigger {idx}: hook payload approaches 8,500 chars.",
            },
        }
        ledger_rows.append(json.dumps(row))
    (op_dir / "ledger.jsonl").write_text("\n".join(ledger_rows) + "\n", encoding="utf-8")
    return proj


def _run_hook_probe(
    proj: Path, hook_name: str, payload: dict[str, Any]
) -> tuple[int, str, str]:
    hook_path = proj / ".claude" / "hooks" / hook_name
    if not hook_path.is_file():
        return (127, "", f"missing hook {hook_name}")
    env = os.environ.copy()
    for key in ("CLAUDE_NON_INTERACTIVE", "OPENCODE_NON_INTERACTIVE"):
        env.pop(key, None)
    env["LAIATH_HEADLESS_GOAL"] = "1"
    env["CLAUDE_PROJECT_DIR"] = str(proj)
    proc = subprocess.run(
        [sys.executable, "-I", "-S", str(hook_path)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(proj),
        timeout=60,
    )
    return (proc.returncode, proc.stdout, proc.stderr)


def _extract_emitted_text(stdout: str) -> str:
    raw = stdout.strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return stdout
    if isinstance(parsed, dict):
        hso = parsed.get("hookSpecificOutput")
        if isinstance(hso, dict) and isinstance(hso.get("additionalContext"), str):
            return hso["additionalContext"]
        if isinstance(parsed.get("systemMessage"), str):
            return parsed["systemMessage"]
    return stdout


def check_c_ci01_and_ci03(
    root: Path, hooks_dir: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    v01: list[dict[str, str]] = []
    v03: list[dict[str, str]] = []

    settings_path = root / ".claude" / "settings.json"
    if not settings_path.is_file():
        v01.append(_violation("C-CI01", ".claude/settings.json", "missing .claude/settings.json"))
        v03.append(_violation("C-CI03", ".claude/settings.json", "missing .claude/settings.json"))
        return v01, v03

    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        v01.append(_violation("C-CI01", ".claude/settings.json", f"invalid JSON: {exc}"))
        return v01, v03

    hooks_cfg = (settings.get("hooks") or {}) if isinstance(settings, dict) else {}
    ss_entries = _extract_hook_commands(hooks_cfg.get("SessionStart") or [])
    for matcher in ("startup", "clear", "compact"):
        matched_cmds = [cmd for m, cmd in ss_entries if matcher in m.split("|") or m == matcher]
        for req in (
            "session-start.py",
            "inject-workflow-context.py",
            "inject-guidelines-context.py",
            "option-pipeline-conduct.py",
        ):
            if not any(req in cmd for cmd in matched_cmds):
                v01.append(
                    _violation(
                        "C-CI01",
                        ".claude/settings.json",
                        f"SessionStart[{matcher}] missing decoupled hook {req}",
                    )
                )
    compact_cmds = [cmd for m, cmd in ss_entries if "compact" in m.split("|") or m == "compact"]
    if not any("inject-subtasks-ledger.py" in cmd for cmd in compact_cmds):
        v01.append(
            _violation(
                "C-CI01",
                ".claude/settings.json",
                "SessionStart[compact] missing inject-subtasks-ledger.py",
            )
        )

    for hook_name in SESSION_START_INJECTORS:
        hpath = hooks_dir / hook_name
        if not hpath.is_file():
            v01.append(
                _violation("C-CI01", f".claude/hooks/{hook_name}", "missing injector script")
            )
            continue
        try:
            tree = ast.parse(hpath.read_text(encoding="utf-8"), filename=str(hpath))
        except SyntaxError as exc:
            v01.append(
                _violation("C-CI01", f".claude/hooks/{hook_name}", f"syntax error: {exc}")
            )
            continue
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, int) and not isinstance(node.value.value, bool):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            if tgt.id.endswith("MAX_CHARS") and node.value.value > HOOK_CHAR_CAP:
                                v01.append(
                                    _violation(
                                        "C-CI01",
                                        f".claude/hooks/{hook_name}",
                                        f"{tgt.id}={node.value.value} exceeds {HOOK_CHAR_CAP}",
                                    )
                                )
                            if tgt.id.endswith("MAX_BYTES") and node.value.value > HOOK_BYTE_CAP:
                                v01.append(
                                    _violation(
                                        "C-CI01",
                                        f".claude/hooks/{hook_name}",
                                        f"{tgt.id}={node.value.value} exceeds {HOOK_BYTE_CAP}",
                                    )
                                )

    ptu_entries = _extract_hook_commands(hooks_cfg.get("PostToolUse") or [])
    doc_tier_tools: set[str] = set()
    for matcher, cmd in ptu_entries:
        if "check-doc-tier.py" in cmd:
            for tok in matcher.split("|"):
                tok = tok.strip()
                if tok:
                    doc_tier_tools.add(tok)
    missing_tools = {"Write", "Edit", "MultiEdit"} - doc_tier_tools
    if missing_tools:
        v03.append(
            _violation(
                "C-CI03",
                ".claude/settings.json",
                f"PostToolUse check-doc-tier.py missing matcher tools: {sorted(missing_tools)}",
            )
        )

    with tempfile.TemporaryDirectory(dir=str(laiath_tmp.run_root())) as tmp:
        proj = _build_temp_sandbox(root, hooks_dir, tmp)
        probes = (
            ("session-start.py", {"hook_event_name": "SessionStart", "source": "startup"}),
            (
                "inject-workflow-context.py",
                {"hook_event_name": "SessionStart", "source": "compact"},
            ),
            (
                "inject-guidelines-context.py",
                {"hook_event_name": "SessionStart", "source": "startup"},
            ),
            (
                "option-pipeline-conduct.py",
                {
                    "hook_event_name": "SessionStart",
                    "session_id": "guard-sess",
                    "source": "startup",
                },
            ),
            (
                "inject-subtasks-ledger.py",
                {"hook_event_name": "SessionStart", "source": "compact"},
            ),
        )
        for hook_name, payload in probes:
            if not (proj / ".claude" / "hooks" / hook_name).is_file():
                continue
            rc, out, err = _run_hook_probe(proj, hook_name, payload)
            if rc != 0:
                v01.append(
                    _violation(
                        "C-CI01",
                        f".claude/hooks/{hook_name}",
                        f"exited {rc}: {err.strip()[:200]}",
                    )
                )
                continue
            ctx = _extract_emitted_text(out)
            char_len = len(ctx)
            byte_len = len(ctx.encode("utf-8"))
            if char_len > HOOK_CHAR_CAP or byte_len > HOOK_BYTE_CAP:
                v01.append(
                    _violation(
                        "C-CI01",
                        f".claude/hooks/{hook_name}",
                        f"emitted {char_len} chars / {byte_len} B "
                        f"(cap <= {HOOK_CHAR_CAP} chars / <= {HOOK_BYTE_CAP} B)",
                    )
                )

        if (proj / ".claude" / "hooks" / "check-doc-tier.py").is_file():
            # docs/misc matches no tier rule, so the hook warns (additionalContext); docs/harness is auto-classified silently since the hook message contract
            bad_doc = proj / "docs" / "misc" / "unclassified_probe.md"
            bad_doc.parent.mkdir(parents=True, exist_ok=True)
            bad_doc.write_text("# Unclassified Probe\n\nBody text.\n", encoding="utf-8")
            rc, out, err = _run_hook_probe(
                proj,
                "check-doc-tier.py",
                {
                    "hook_event_name": "PostToolUse",
                    "tool_name": "Edit",
                    "tool_input": {"file_path": str(bad_doc)},
                },
            )
            if rc != 0:
                v03.append(
                    _violation(
                        "C-CI03",
                        ".claude/hooks/check-doc-tier.py",
                        f"exited {rc}: {err.strip()[:200]}",
                    )
                )
            else:
                raw = out.strip()
                try:
                    parsed = json.loads(raw) if raw else None
                except ValueError:
                    parsed = None
                hso = (
                    parsed.get("hookSpecificOutput")
                    if isinstance(parsed, dict)
                    else None
                )
                add_ctx = hso.get("additionalContext") if isinstance(hso, dict) else None
                ev_name = hso.get("hookEventName") if isinstance(hso, dict) else None
                if not isinstance(add_ctx, str) or not add_ctx.strip() or ev_name != "PostToolUse":
                    v03.append(
                        _violation(
                            "C-CI03",
                            ".claude/hooks/check-doc-tier.py",
                            "did not emit JSON hookSpecificOutput.additionalContext for PostToolUse",
                        )
                    )
                elif len(add_ctx) > POST_TOOL_CHAR_CAP:
                    v03.append(
                        _violation(
                            "C-CI03",
                            ".claude/hooks/check-doc-tier.py",
                            f"additionalContext {len(add_ctx)} chars exceeds {POST_TOOL_CHAR_CAP}",
                        )
                    )

    return v01, v03


def check_c_ci02(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    types_path = root / ".laiath" / "context-types.json"
    wf_path = root / ".laiath" / "workflow.md"
    loader_path = root / ".laiath" / "scripts" / "context_load.py"
    if not types_path.is_file():
        return [_violation("C-CI02", ".laiath/context-types.json", "missing file")]
    if not wf_path.is_file():
        return [_violation("C-CI02", ".laiath/workflow.md", "missing file")]
    if not loader_path.is_file():
        return [_violation("C-CI02", ".laiath/scripts/context_load.py", "missing file")]

    try:
        cfg = json.loads(types_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [_violation("C-CI02", ".laiath/context-types.json", f"invalid JSON: {exc}")]

    types_map = cfg.get("types") if isinstance(cfg, dict) else None
    if not isinstance(types_map, dict) or not types_map:
        return [_violation("C-CI02", ".laiath/context-types.json", "missing non-empty 'types'")]

    for tname, spec in sorted(types_map.items()):
        if isinstance(spec, dict) and spec.get("full") is True:
            violations.append(
                _violation(
                    "C-CI02",
                    ".laiath/context-types.json",
                    f"task type {tname!r} sets forbidden 'full': true",
                )
            )

    mod_spec = importlib.util.spec_from_file_location("_guard_context_load", loader_path)
    if mod_spec is None or mod_spec.loader is None:
        return [_violation("C-CI02", ".laiath/scripts/context_load.py", "unable to load module")]
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)

    state_dir = root / ".laiath"
    for tname in sorted(set(types_map.keys()) | {"untyped"}):
        try:
            rendered = mod.render(tname, state_dir=state_dir, types_path=types_path)
        except Exception as exc:
            violations.append(
                _violation("C-CI02", ".laiath/context-types.json", f"render({tname!r}) failed: {exc}")
            )
            continue
        if len(rendered) > SLICE_CHAR_CAP:
            violations.append(
                _violation(
                    "C-CI02",
                    f".laiath/context-types.json#{tname}",
                    f"rendered slice is {len(rendered)} chars (cap <= {SLICE_CHAR_CAP})",
                )
            )
    return violations


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
    return ids


def _path_exists(root: Path, hooks_dir: Path, rel_path: str) -> bool:
    if (root / rel_path).exists():
        return True
    if rel_path.startswith(".claude/hooks/"):
        sub = rel_path[len(".claude/hooks/") :]
        if (hooks_dir / sub).exists():
            return True
    return False


def check_c_ci04(root: Path, hooks_dir: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    types_path = root / ".laiath" / "context-types.json"
    if types_path.is_file():
        try:
            cfg = json.loads(types_path.read_text(encoding="utf-8"))
        except ValueError:
            cfg = None

        def _walk_json(obj: Any) -> None:
            if isinstance(obj, str):
                if (
                    STATIC_REPO_PATH_RE.match(obj)
                    and obj not in OPTIONAL_RUNTIME_PATHS
                    and not _path_exists(root, hooks_dir, obj)
                ):
                    violations.append(
                        _violation(
                            "C-CI04",
                            ".laiath/context-types.json",
                            f"referenced path does not exist: {obj}",
                        )
                    )
            elif isinstance(obj, dict):
                for v in obj.values():
                    _walk_json(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk_json(item)

        _walk_json(cfg)

    if hooks_dir.is_dir():
        for py_file in sorted(hooks_dir.glob("*.py")):
            try:
                src = py_file.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(py_file))
            except (OSError, SyntaxError):
                continue
            doc_ids = _docstring_node_ids(tree)
            parent_fstrings: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    for part in node.values:
                        parent_fstrings.add(id(part))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in doc_ids
                    and id(node) not in parent_fstrings
                ):
                    cand = node.value.strip()
                    if not STATIC_REPO_PATH_RE.match(cand):
                        continue
                    if cand in OPTIONAL_RUNTIME_PATHS:
                        continue
                    # Only enforce concrete file paths with an extension or existing directory
                    leaf = cand.rsplit("/", 1)[-1]
                    if "." not in leaf:
                        continue
                    if not _path_exists(root, hooks_dir, cand):
                        violations.append(
                            _violation(
                                "C-CI04",
                                f".claude/hooks/{py_file.name}:{getattr(node, 'lineno', 1)}",
                                f"referenced repo file does not exist: {cand}",
                            )
                        )
    return violations


def check_c_ci05(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    skills_root = root / "skills"
    flat_skip = {"tests", "fixtures", "__pycache__", "references", "modules", "docs"}
    if skills_root.is_dir():
        for path in sorted(skills_root.rglob("*.md")):
            if not path.is_file():
                continue
            rel_parts = set(path.relative_to(skills_root).parts)
            if rel_parts & {"tests", "fixtures", "__pycache__"}:
                continue
            is_canonical_skill = path.name in ("SKILL.md", "skill.md")
            text = path.read_text(encoding="utf-8")
            if not is_canonical_skill:
                if set(path.relative_to(skills_root).parts[:-1]) & flat_skip:
                    continue
                if not text.startswith("---\n") and not text.startswith("---\r\n"):
                    continue
                fm = parse_frontmatter(text)
                if not fm or not ({"name", "description", "when_to_use"} & set(fm.keys())):
                    continue
            else:
                fm = parse_frontmatter(text)
            rel = _rel(path, root)
            desc = str((fm or {}).get("description") or "").strip()
            wtu = str((fm or {}).get("when_to_use") or "").strip()
            if not desc:
                violations.append(
                    _violation("C-CI05", rel, "missing non-empty frontmatter description")
                )
            elif len(desc) + len(wtu) > SKILL_DESC_CAP:
                violations.append(
                    _violation(
                        "C-CI05",
                        rel,
                        f"description (+ when_to_use) is {len(desc) + len(wtu)} chars "
                        f"(cap <= {SKILL_DESC_CAP})",
                    )
                )

    cmds_dir = root / ".claude" / "commands" / "laiath"
    if cmds_dir.is_dir():
        for path in sorted(cmds_dir.glob("*.md")):
            rel = _rel(path, root)
            fm = parse_frontmatter(path.read_text(encoding="utf-8"))
            desc = str((fm or {}).get("description") or "").strip()
            wtu = str((fm or {}).get("when_to_use") or "").strip()
            if not desc:
                violations.append(
                    _violation("C-CI05", rel, "missing non-empty frontmatter description")
                )
            elif len(desc) + len(wtu) > COMMAND_DESC_CAP:
                violations.append(
                    _violation(
                        "C-CI05",
                        rel,
                        f"command description is {len(desc) + len(wtu)} chars "
                        f"(cap <= {COMMAND_DESC_CAP})",
                    )
                )
    return violations


def check_c_ci06(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    targets: list[Path] = []
    for fixed in (
        root / "CLAUDE.md",
        root / "AGENTS.md",
        root / ".laiath" / "workflow.md",
        root / ".claude" / "hooks" / "AGENTS.md",
    ):
        if fixed.is_file():
            targets.append(fixed)

    rules_dir = root / ".claude" / "rules"
    if rules_dir.is_dir():
        targets.extend(sorted(rules_dir.rglob("*.md")))

    agents_dir = root / ".claude" / "agents"
    if agents_dir.is_dir():
        targets.extend(sorted(agents_dir.rglob("*.md")))

    stds_dir = root / "docs" / "standards"
    if stds_dir.is_dir():
        targets.extend(sorted(stds_dir.glob("*.md")))

    seen: set[Path] = set()
    for path in targets:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        rel = _rel(path, root)
        if rel in EXEMPT_LINE_LEN_RELPATHS:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if len(line) >= LINE_LEN_CAP:
                violations.append(
                    _violation(
                        "C-CI06",
                        f"{rel}:{lineno}",
                        f"line length {len(line)} chars (must be < {LINE_LEN_CAP})",
                    )
                )
    return violations


def check_c_ci07(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    claude_md = root / "CLAUDE.md"
    if not claude_md.is_file():
        violations.append(_violation("C-CI07", "CLAUDE.md", "missing root CLAUDE.md"))
    else:
        n_lines = len(claude_md.read_text(encoding="utf-8").splitlines())
        if n_lines >= CLAUDE_MD_LINE_CAP:
            violations.append(
                _violation(
                    "C-CI07",
                    "CLAUDE.md",
                    f"root CLAUDE.md has {n_lines} lines (must be < {CLAUDE_MD_LINE_CAP})",
                )
            )

    rules_dir = root / ".claude" / "rules"
    rule_files = sorted(rules_dir.rglob("*.md")) if rules_dir.is_dir() else []
    if not rule_files:
        violations.append(
            _violation("C-CI07", ".claude/rules", "missing modular .claude/rules/*.md files")
        )
    for rfile in rule_files:
        rel = _rel(rfile, root)
        n_chars = len(rfile.read_text(encoding="utf-8"))
        if n_chars > RULE_CHAR_CAP:
            violations.append(
                _violation(
                    "C-CI07",
                    rel,
                    f"rule fragment has {n_chars} chars (cap <= {RULE_CHAR_CAP})",
                )
            )
    return violations


def check_c_ci08(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    agents_dir = root / ".claude" / "agents"
    if not agents_dir.is_dir():
        return [_violation("C-CI08", ".claude/agents", "missing .claude/agents directory")]

    parsed_agents: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in agents_dir.iterdir() if p.is_file() and p.suffix == ".md"):
        rel = _rel(path, root)
        fm = parse_frontmatter(path.read_text(encoding="utf-8")) or {}
        parsed_agents[path.stem] = fm
        desc = str(fm.get("description") or "").strip()
        if not desc:
            violations.append(
                _violation("C-CI08", rel, "missing non-empty frontmatter description")
            )
        elif len(desc) > AGENT_DESC_CAP:
            violations.append(
                _violation(
                    "C-CI08",
                    rel,
                    f"agent description is {len(desc)} chars (cap <= {AGENT_DESC_CAP})",
                )
            )

    for leaf in REQUIRED_LEAF_OMIT_CLAUDE_MD:
        rel = f".claude/agents/{leaf}.md"
        if leaf not in parsed_agents:
            violations.append(_violation("C-CI08", rel, "missing required leaf agent file"))
        elif parsed_agents[leaf].get("omitClaudeMd") is not True:
            violations.append(
                _violation("C-CI08", rel, "leaf subagent must set omitClaudeMd: true")
            )
    return violations


def check_c_ci09(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    candidates: list[Path] = []

    skills_root = root / "skills"
    skill_non_entry_dirs = {
        "references",
        "modules",
        "tests",
        "fixtures",
        "vtune-lite",
        "archive",
        "docs",
        "workflow",
        "branches",
        "examples",
        "prompts",
        "templates",
        "scripts",
        "tools",
        "__pycache__",
    }
    if skills_root.is_dir():
        for path in sorted(skills_root.rglob("*.md")):
            if not path.is_file() or path.name in ("README.md", "CLAUDE.md", "AGENTS.md"):
                continue
            rel_parts = path.relative_to(skills_root).parts
            if set(rel_parts[:-1]) & skill_non_entry_dirs:
                continue
            if path.name in ("SKILL.md", "skill.md") or not any(
                skills_root.joinpath(*rel_parts[:i], n).is_file()
                for i in range(1, len(rel_parts))
                for n in ("SKILL.md", "skill.md")
            ):
                candidates.append(path)

    cmds_root = root / ".claude" / "commands"
    if cmds_root.is_dir():
        for path in sorted(cmds_root.rglob("*.md")):
            rel_parts = path.relative_to(cmds_root).parts
            if set(rel_parts[:-1]) & {"references", "modules", "tests", "fixtures"}:
                continue
            if path.name == "README.md":
                continue
            candidates.append(path)

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        rel = _rel(path, root)
        text = path.read_text(encoding="utf-8")
        n_chars = len(text)
        n_lines = len(text.splitlines())
        if n_chars > ENTRY_CHAR_CAP or n_lines >= ENTRY_LINE_CAP:
            violations.append(
                _violation(
                    "C-CI09",
                    rel,
                    f"entry file is {n_chars} chars / {n_lines} lines "
                    f"(cap <= {ENTRY_CHAR_CAP} chars and < {ENTRY_LINE_CAP} lines)",
                )
            )
    return violations


def check_c_ci10(root: Path) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    roots = (
        root / "docs",
        root / "skills" / "governance" / "harness-monitor",
    )
    seen: set[Path] = set()
    for scan_root in roots:
        if not scan_root.is_dir():
            continue
        for path in sorted(scan_root.rglob("*.md")):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            size_b = path.stat().st_size
            if size_b > DOC_BYTE_CAP:
                violations.append(
                    _violation(
                        "C-CI10",
                        _rel(path, root),
                        f"file size {size_b} bytes exceeds {DOC_BYTE_CAP} bytes",
                    )
                )
    return violations


def run_all_checks(root: Path, hooks_dir: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    effective_hooks = (hooks_dir or (root / ".claude" / "hooks")).resolve()
    v01, v03 = check_c_ci01_and_ci03(root, effective_hooks)
    by_check: dict[str, list[dict[str, str]]] = {
        "C-CI01": v01,
        "C-CI02": check_c_ci02(root),
        "C-CI03": v03,
        "C-CI04": check_c_ci04(root, effective_hooks),
        "C-CI05": check_c_ci05(root),
        "C-CI06": check_c_ci06(root),
        "C-CI07": check_c_ci07(root),
        "C-CI08": check_c_ci08(root),
        "C-CI09": check_c_ci09(root),
        "C-CI10": check_c_ci10(root),
    }
    all_violations = [item for items in by_check.values() for item in items]
    return {
        "ok": len(all_violations) == 0,
        "root": str(root),
        "checks": {cid: {"ok": len(items) == 0, "violations": items} for cid, items in by_check.items()},
        "violations": all_violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify LAIATH context-injection size ceilings (SID-010 C-CI01..C-CI10)."
    )
    default_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root path")
    parser.add_argument(
        "--hooks-dir",
        type=Path,
        default=None,
        help="Optional override directory for .claude/hooks snapshot",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    report = run_all_checks(args.root, hooks_dir=args.hooks_dir)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for cid, info in report["checks"].items():
            status = "PASS" if info["ok"] else f"FAIL ({len(info['violations'])})"
            print(f"[{status}] {cid}")
            for v in info["violations"]:
                print(f"  - {v['path']}: {v['detail']}")
        if report["ok"]:
            print("context_size_guard: all 10 checks (C-CI01..C-CI10) passed.")
        else:
            print(
                f"context_size_guard: FAILED with {len(report['violations'])} violation(s).",
                file=sys.stderr,
            )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
