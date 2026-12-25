#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""H-KMA Stage 2b — doc-tier auto-classifier for `docs/**/*.md`.

PostToolUse hook for `Write|Edit|MultiEdit` (registered in `.claude/settings.json`).
Rule-based inference (no LLM) that writes a missing tier marker (`type:` or
`scope_tag:`) into a doc's frontmatter. NEVER blocks the edit. Tier
definitions: `docs/harness/H-KMA-normative.md`; CI-side counterpart:
`.harness/scripts/check_doc_tier_classification.py`.

Tiers:
  Tier A: `scope_tag: SYSTEM_INVARIANT`
  Tier B: `type: boundary_contract` + `contract_id:`
  Tier C: any other `type:` value (implicit default)

Two modes, selected by whether positional paths are given.

Hook mode (no paths) — `hook_main()`, JSON on stdin. A pass prints nothing; a
path needing feedback emits JSON carrying both `systemMessage` and
`hookSpecificOutput.additionalContext` (`hookEventName: "PostToolUse"`, capped
at `<= 4,000` chars). Every path returns 0:
  stdin not JSON / no tool_input.file_path            -> pass silently
  path not `*.md` or repo-relative not `docs/...`     -> pass silently
  path is not an existing file                        -> pass silently
  `docs/standards/`, `docs/playbooks/` or YAML `standard_id:` (SID-META) -> `already-classified` (pass silently)
  frontmatter already has a tier marker               -> `already-classified` (pass silently)
  rule matched, marker written                        -> JSON `systemMessage` + `additionalContext`
  no rule matched                                     -> JSON `systemMessage` + `additionalContext` WARNING

Standalone mode (paths given):
  python3 .claude/hooks/check-doc-tier.py --apply docs/**/*.md
`--apply` writes; `--dry-run` or bare paths only classify. Non-files are
reported as "not-a-file". Prints a per-status summary (first 30 files each).

Inference precedence, first match wins (`infer_tier_marker`):
  content signal (frontmatter `contract_id:` / `scope_tag: SYSTEM_INVARIANT`)
  > filename pattern (`H-*.md`, `*-roofline.md`, `CTR-*.md`)
  > directory prefix (`DIRECTORY_RULES`, e.g. `docs/contracts/`).

Injection (`apply_marker_to_frontmatter`) is idempotent: no frontmatter ->
a new block is prepended; frontmatter without a marker -> marker lines are
appended inside it; frontmatter with a marker -> unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Directory → tier marker. Most specific match first.
DIRECTORY_RULES = [
    ("docs/contracts/",            {"type": "boundary_contract"}),
    ("docs/architecture/",         {"type": "arch_decision"}),
    ("docs/features/",             {"type": "feature_spec"}),
    ("docs/harness/",              {"type": "reference"}),
    ("docs/external/",             {"type": "reference"}),
    ("docs/agentic/",              {"type": "reference"}),
    ("docs/live-references/",      {"type": "reference"}),
    ("docs/models/",               {"type": "report"}),
    ("docs/superpowers/",          {"type": "reference"}),
]

# Filename pattern → tier marker (overrides directory).
FILENAME_RULES = [
    (re.compile(r"^H-.+\.md$"),         {"type": "hld_normative"}),
    (re.compile(r"-roofline\.md$"),     {"type": "report"}),
    (re.compile(r"^CTR-.+\.md$"),       {"type": "boundary_contract"}),
]

# Content signal → tier marker (overrides filename + directory).
# Each entry: (regex over frontmatter, marker dict).
CONTENT_SIGNALS = [
    (re.compile(r"^contract_id:\s*\S+", re.MULTILINE), {"type": "boundary_contract"}),
    (re.compile(r"^scope_tag:\s*SYSTEM_INVARIANT", re.MULTILINE),
     {"scope_tag": "SYSTEM_INVARIANT"}),
]


def _parse_frontmatter(text: str) -> tuple[str, int, int] | None:
    """Return (frontmatter_text, start_idx, end_idx) or None."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    return (text[4:end], 4, end)


def _has_tier_marker(front: str) -> bool:
    if re.search(r"^scope_tag:\s*SYSTEM_INVARIANT", front, re.MULTILINE):
        return True
    if re.search(r"^type:\s*\S+", front, re.MULTILINE):
        return True
    if re.search(r"^standard_id:\s*\S+", front, re.MULTILINE):
        return True
    return False


def _is_standards_exempt(file_path: Path) -> bool:
    """docs/standards/** (SID-META standards, INDEX, CHANGELOG, provenance) are self-governed."""
    try:
        rel = file_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        rel = file_path.as_posix()
    norm = "/" + rel.replace("\\", "/").lstrip("/")
    return norm.startswith("/docs/standards/") or "/docs/standards/" in norm


def _repo_relative_posix(file_path: Path) -> str:
    """Resolve a repo-relative POSIX path without crashing when outside REPO_ROOT."""
    if not file_path.is_absolute():
        return file_path.as_posix().replace("\\", "/")
    import os as _os
    candidates = [REPO_ROOT]
    env_dir = _os.environ.get("CLAUDE_PROJECT_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir))
    candidates.append(Path.cwd())
    resolved = file_path.resolve()
    for base in candidates:
        try:
            return resolved.relative_to(base.resolve()).as_posix().replace("\\", "/")
        except Exception:
            continue
    posix = file_path.as_posix().replace("\\", "/")
    if "/docs/" in posix:
        return "docs/" + posix.split("/docs/", 1)[1]
    return posix.lstrip("/")


def infer_tier_marker(file_path: Path, text: str) -> tuple[dict, str] | None:
    """Return (marker_dict, rule_source) or None if no rule matches."""
    rel = _repo_relative_posix(file_path)

    front_info = _parse_frontmatter(text)
    front = front_info[0] if front_info else ""

    for regex, marker in CONTENT_SIGNALS:
        if regex.search(front):
            return (marker, f"content-signal: {regex.pattern}")

    filename = file_path.name
    for regex, marker in FILENAME_RULES:
        if regex.search(filename):
            return (marker, f"filename: {regex.pattern}")

    for prefix, marker in DIRECTORY_RULES:
        if rel.startswith(prefix):
            return (marker, f"directory: {prefix}")

    return None


def apply_marker_to_frontmatter(text: str, marker: dict) -> tuple[str, bool]:
    """Inject the tier marker into frontmatter. Returns (new_text, changed)."""
    front_info = _parse_frontmatter(text)
    if not front_info:
        new_lines = ["---"]
        for k, v in marker.items():
            new_lines.append(f"{k}: {v}")
        new_lines.append("---")
        new_lines.append("")
        return ("\n".join(new_lines) + text, True)

    front, start, end = front_info
    if _has_tier_marker(front):
        return (text, False)

    inject_lines = [f"{k}: {v}" for k, v in marker.items()]
    new_front = front.rstrip("\n") + "\n" + "\n".join(inject_lines)
    return (text[:start] + new_front + text[end:], True)


def _is_playbooks_exempt(file_path: Path) -> bool:
    """docs/playbooks/** carry no frontmatter by design (hook-script-playbook.md, 'Compliance-apparatus exemption'); never warn, never write a block."""
    return _repo_relative_posix(file_path).startswith("docs/playbooks/")


def classify_and_apply(file_path: Path, write: bool = True) -> dict:
    """Classify a single file; optionally auto-write the inferred marker."""
    # HOOK-CHANGE-TRIAGE 2026-11-29: playbook directory is an already-classified silent pass;
    # failure was "check-doc-tier: warned (no-tier-rule) after every playbook edit"; verdict: HOOK-WRONG;
    # evidence: docs/playbooks/hook-script-playbook.md:28 (no frontmatter by design); action: hook fixed.
    if _is_standards_exempt(file_path) or _is_playbooks_exempt(file_path):
        return {"file": str(file_path), "status": "already-classified", "marker": None}

    text = file_path.read_text(encoding="utf-8")
    front_info = _parse_frontmatter(text)
    if front_info and _has_tier_marker(front_info[0]):
        return {"file": str(file_path), "status": "already-classified", "marker": None}

    inferred = infer_tier_marker(file_path, text)
    if not inferred:
        return {"file": str(file_path), "status": "no-rule-matched", "marker": None}

    marker, rule = inferred
    if write:
        new_text, changed = apply_marker_to_frontmatter(text, marker)
        if changed:
            file_path.write_text(new_text, encoding="utf-8")
        return {"file": str(file_path), "status": "auto-classified",
                "marker": marker, "rule": rule, "wrote": changed}
    return {"file": str(file_path), "status": "would-classify",
            "marker": marker, "rule": rule}


def _hook_rel_posix(fp: Path, file_path_str: str, payload_cwd: object) -> str | None:
    """Resolve repo-relative POSIX path for hook_main, or None outside known roots."""
    if not fp.is_absolute():
        return posixpath.normpath(file_path_str.replace("\\", "/"))
    candidates: list[Path] = []
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    if isinstance(payload_cwd, str) and payload_cwd:
        candidates.append(Path(payload_cwd))
    candidates.append(REPO_ROOT)
    candidates.append(Path.cwd())
    resolved = fp.resolve()
    for base in candidates:
        try:
            return resolved.relative_to(base.resolve()).as_posix().replace("\\", "/")
        except Exception:
            continue
    return None


def hook_main() -> int:
    """Hook protocol entry — reads JSON from stdin."""
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
    except (json.JSONDecodeError, ValueError):
        # Malformed payload — silently pass; never block the user's edit.
        return 0
    if not isinstance(payload, dict):
        return 0

    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return 0
    file_path_str = tool_input.get("file_path")
    if not file_path_str or not isinstance(file_path_str, str):
        return 0

    fp = Path(file_path_str)
    rel_posix = _hook_rel_posix(fp, file_path_str, payload.get("cwd"))
    if rel_posix is None or not rel_posix.endswith(".md") or not rel_posix.startswith("docs/"):
        return 0

    if not fp.is_file():
        return 0

    result = classify_and_apply(fp, write=True)

    if result["status"] == "auto-classified":
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from _hook_errors import record_note
            record_note("check-doc-tier", "auto-classified",
                        f"auto-wrote {result['marker']} into {fp.name} (rule: {result['rule']})")
        except Exception:  # noqa: BLE001
            pass
    elif result["status"] == "no-rule-matched":
        msg = (f"check-doc-tier: warned (no-tier-rule) - {rel_posix} matches no tier rule. "
               f"NEXT: add frontmatter `type: <tier-type>` (for example `type: reference`) to {rel_posix}.")
        print(
            json.dumps(
                {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": msg}},
                ensure_ascii=False,
            )
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="Standalone mode: classify + write to all paths.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Standalone mode: classify but don't write.")
    ap.add_argument("paths", nargs="*", type=Path)
    args = ap.parse_args()

    if not args.paths:
        # Hook protocol mode.
        return hook_main()

    write = args.apply and not args.dry_run
    results = []
    for p in args.paths:
        if not p.is_file():
            results.append({"file": str(p), "status": "not-a-file"})
            continue
        results.append(classify_and_apply(p, write=write))

    by_status: dict[str, list] = {}
    for r in results:
        by_status.setdefault(r["status"], []).append(r)

    print(f"Processed {len(results)} files. Action: {'WRITE' if write else 'DRY-RUN'}")
    for status, items in sorted(by_status.items()):
        print(f"\n  {status}: {len(items)}")
        for it in items[:30]:
            marker = it.get("marker")
            rule = it.get("rule", "")
            print(f"    {it['file']}  -> {marker or '-'}  ({rule})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
