#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PostToolUse hook: compile check of the registered hooks (harness round 6, plan 2.6 "Compile check").

Every hook registered in .claude/settings.json (plus _hook_errors.py) is compiled. A file that does not
compile (or an unreadable settings.json) is recorded with the calling payload and shown to the calling
agent. Never refuses a call; exit 0 always. Stdlib only, imports no sibling (it must work when the helper
itself is broken).
"""
import json
import os
import re
import sys
import tempfile
import time

HOOK_RE = re.compile(r"[\\/]\.claude[\\/]hooks[\\/]([\w.-]+\.py)")


def _commands(node, out):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "command" and isinstance(v, str):
                out.append(v)
            elif k == "args" and isinstance(v, list):
                out.extend(a for a in v if isinstance(a, str))
            else:
                _commands(v, out)
    elif isinstance(node, list):
        for v in node:
            _commands(v, out)


def _failures(root):
    """List of (stem, exc_type, rel, lineno, msg)."""
    fails = []
    names = {"_hook_errors.py"}
    spath = os.path.join(root, ".claude", "settings.json")
    try:
        with open(spath, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
        cmds = []
        _commands(data, cmds)
        for c in cmds:
            names.update(HOOK_RE.findall(c))
    except Exception as e:  # noqa: BLE001
        fails.append(("settings", type(e).__name__, ".claude/settings.json", getattr(e, "lineno", 0) or 0, str(e)))
    for name in sorted(names):
        path = os.path.join(root, ".claude", "hooks", name)
        rel = ".claude/hooks/" + name
        try:
            with open(path, "rb") as f:
                src = f.read()
            compile(src, path, "exec", dont_inherit=True)
        except SyntaxError as e:
            fails.append((name[:-3], "SyntaxError", rel, e.lineno or 0, e.msg or str(e)))
        except (ValueError, UnicodeDecodeError, OSError) as e:
            fails.append((name[:-3], type(e).__name__, rel, 0, str(e)))
    return fails


def _log_path(root):
    path = os.environ.get("LAIATH_HOOK_ERROR_LOG")
    if path:
        return path
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.path.join(tempfile.gettempdir(), "laiath-hook-errors-test.jsonl")
    return os.path.join(root, ".laiath", ".hook-errors.jsonl")


def _record(path, stem, exc_type, rel, lineno, msg, payload):
    """Append one bare record. Returns the record-failed text or None."""
    try:
        pl = payload if isinstance(payload, dict) else {}
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z",
            "hook": stem,
            "event": pl.get("hook_event_name"),
            "tool": pl.get("tool_name"),
            "agent_type": pl.get("agent_type"),
            "mode": "open",
            "exc_type": exc_type,
            "msg": f"{rel}:{lineno}: {msg}"[:2000],
            "tb_sha": "compile",
            "key": f"hook:{stem}:compile",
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


def main():
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        payload = json.loads(_raw)
    except Exception:  # noqa: BLE001
        payload = None
    root = os.environ.get("CLAUDE_PROJECT_DIR")
    if not root:
        # a run from `.claude/hooks` without the variable wrote a stray `.claude/hooks/.laiath/`; use the nearest ancestor with `.laiath`
        root = d = os.getcwd()
        while not os.path.isdir(os.path.join(d, ".laiath")) and os.path.dirname(d) != d:
            d = os.path.dirname(d)
        if os.path.isdir(os.path.join(d, ".laiath")):
            root = d
    fails = _failures(root)
    if not fails:
        return
    log = _log_path(root)
    lines = []
    for stem, exc_type, rel, lineno, msg in fails:
        err = _record(log, stem, exc_type, rel, lineno, msg, payload)
        text = f"hook-compile-check: failed (compile) - {rel}:{lineno} {msg}; the hook is not enforced. NEXT: fix the syntax error, then run py_compile {rel}."
        if err:
            text += f" record-failed: {err}"
        lines.append(" ".join(text.split()))
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "\n".join(lines)}}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"systemMessage": f"HOOK-ERROR hook-compile-check {exc}"}))
    sys.exit(0)
