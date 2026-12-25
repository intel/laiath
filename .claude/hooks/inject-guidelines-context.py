#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
SessionStart Hook — Inject `.laiath/spec/` guideline index files under
GUIDELINES_CONTEXT_MAX_CHARS (6000).

Registered in `.claude/settings.json` on `SessionStart` (`startup`, `clear`,
`compact`) alongside `session-start.py` and `inject-workflow-context.py`.
Runs under `python -I -S` (stdlib only). Exits 0 silently with empty stdout
when no `.laiath/spec/**/index.md` exists.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
from io import StringIO
from pathlib import Path

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

HOOK_DIR = Path(__file__).resolve().parent
if str(HOOK_DIR) not in sys.path:
    sys.path.insert(0, str(HOOK_DIR))

GUIDELINES_CONTEXT_MAX_CHARS = 6000
GUIDELINES_CONTEXT_MAX_BYTES = 7000

_HEADER = (
    "<guidelines>\n"
    "Index files only: read the guideline files each index lists before developing.\n\n"
)
_FOOTER = "</guidelines>\n\n"


def should_skip_injection() -> bool:
    return (
        os.environ.get("CLAUDE_NON_INTERACTIVE") == "1"
        or os.environ.get("OPENCODE_NON_INTERACTIVE") == "1"
    )


def read_file(path: Path, fallback: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError, OSError):
        return fallback


def _collect_indexes(spec_dir: Path) -> list[tuple[str, str, str]]:
    """Return [(section_name, repo_rel_path, content)] for `.laiath/spec/` index files."""
    entries: list[tuple[str, str, str]] = []
    if not spec_dir.is_dir():
        return entries
    for sub in sorted(spec_dir.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        index_file = sub / "index.md"
        if index_file.is_file():
            entries.append((sub.name, f".laiath/spec/{sub.name}/index.md", read_file(index_file)))
        else:
            for nested in sorted(sub.iterdir()):
                if not nested.is_dir() or nested.name.startswith("."):
                    continue
                nested_index = nested / "index.md"
                if nested_index.is_file():
                    rel = f".laiath/spec/{sub.name}/{nested.name}/index.md"
                    entries.append((f"{sub.name}/{nested.name}", rel, read_file(nested_index)))
    return entries


def _bounded_guidelines(entries: list[tuple[str, str, str]]) -> str:
    spec_body = StringIO()
    for title, _rel, content in entries:
        spec_body.write(f"## {title}\n")
        spec_body.write(content)
        spec_body.write("\n\n")
    if spec_body.getvalue():
        full = f"{_HEADER}{spec_body.getvalue()}{_FOOTER}"
        if len(full) <= GUIDELINES_CONTEXT_MAX_CHARS and len(full.encode("utf-8")) <= GUIDELINES_CONTEXT_MAX_BYTES:
            return full
        # Over budget: keep complete sections that fit, replace remaining with per-index pointers.
        kept_parts: list[str] = []
        pointers = [f"- Read `{rel}` ({len(content)} chars)" for _t, rel, content in entries]
        reserve = len(_HEADER) + len(_FOOTER) + sum(len(p) + 1 for p in pointers) + 140
        used = 0
        omitted: list[str] = []
        for idx, (title, rel, content) in enumerate(entries):
            chunk = f"## {title}\n{content}\n\n"
            if not omitted and used + len(chunk) + reserve <= GUIDELINES_CONTEXT_MAX_CHARS:
                kept_parts.append(chunk)
                used += len(chunk)
            else:
                omitted.append(f"- Read `{rel}` ({len(content)} chars)")
        pointer_block = "\n".join(omitted) + "\n\n"
        candidate = f"{_HEADER}{''.join(kept_parts)}{pointer_block}{_FOOTER}"
        if len(candidate) <= GUIDELINES_CONTEXT_MAX_CHARS and len(candidate.encode("utf-8")) <= GUIDELINES_CONTEXT_MAX_BYTES:
            return candidate
        # Extreme fallback when the pointer list itself is huge.
        fallback = (
            f"{_HEADER}[inject-guidelines-context] guideline indexes exceeded "
            f"GUIDELINES_CONTEXT_MAX_CHARS ({GUIDELINES_CONTEXT_MAX_CHARS}). "
            f"Read the `index.md` files under `.laiath/spec/`.\n{_FOOTER}"
        )
        return fallback[:GUIDELINES_CONTEXT_MAX_CHARS]
    return ""


def main() -> None:
    if should_skip_injection():
        sys.exit(0)

    try:
        from _sidechain import is_sidechain, read_hook_payload
        if is_sidechain(read_hook_payload()):
            sys.exit(0)
    except ImportError:
        try:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            p = json.loads(raw) if raw.strip() else {}
            tp = str((p.get("transcript_path") if isinstance(p, dict) else "") or "").replace("\\", "/")
            if isinstance(p, dict) and (p.get("agent_id") or "agent_type" in p or "/subagents/agent-" in tp):
                sys.exit(0)
        except Exception:
            pass

    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    spec_dir = project_dir / ".laiath" / "spec"
    entries = _collect_indexes(spec_dir)
    text = _bounded_guidelines(entries)
    if not text:
        sys.exit(0)

    result = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": text,
        }
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
