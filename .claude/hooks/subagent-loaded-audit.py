#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook: audit the `Loaded:` line of a returning agent against its required reads.

The required reads are the `- <path> | <reason> | <bytes> | <mode> | <verified>` rows of the dispatch prompt
(the resolver's list, docs/architecture/jit-doc-loading.md). The audit warns when the report has no `Loaded:`
line while reads were required, or when a read whose `docs/_doc-index.yaml` class is `normative` is not named
in it. A warning is one `doc.load` row (event `audit`, level `WARN`) in `events.ndjson` plus a one-line
`systemMessage`. Every `HARNESS-GAP:` line of the report is surfaced in the same notice so main records it with
`gap_record.py add`. A clean report prints nothing. `NORMATIVE_MISS_ACTION` is `"warn"`; `"block"` is the
documented one-constant flip (a block reply, not enabled). An interim stop (live background work) is not audited.
Fails open.
"""

import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import _handback
    from _hook_errors import append_event, fault_point, hook_error
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR subagent-loaded-audit helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "subagent-loaded-audit"
NORMATIVE_MISS_ACTION = "warn"  # the only shipped value; "block" is the one-constant flip
INDEX_REL = "docs/_doc-index.yaml"
NOTICE_MAX = 600
# resolver row: `path | reason | bytes | mode | verified` (doc_resolve.format_output)
ROW_RE = re.compile(r"^- (\S+) \| .* \| (?:\d+|directory) \| (?:read|inline) \| (?:\d{4}-\d{2}-\d{2}|-)\r?$", re.M)
LOADED_RE = re.compile(r"^[\s>*_`-]*Loaded:\s*(.*)$", re.M | re.I)
GAP_RE = re.compile(r"^[\s>*_`-]*HARNESS-GAP:\s*(.+)$", re.M)
_PAYLOAD = None


def _first_user_prompt(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or rec.get("type") != "user":
                continue
            content = (rec.get("message") or {}).get("content", rec.get("content"))
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(b.get("text", "") for b in content
                                 if isinstance(b, dict) and b.get("type") == "text")
            return ""
    return ""


def _normative_paths(root):
    """Paths of `class: normative` entries of the doc index (no YAML parser under `-I -S`)."""
    out = set()
    try:
        with open(os.path.join(root, INDEX_REL), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return out
    for block in re.split(r"^- path:", text, flags=re.M)[1:]:
        lines = block.splitlines()
        path = lines[0].strip().strip("\"'") if lines else ""
        if path and re.search(r"^\s+class:\s*normative\b", block, re.M):
            out.add(os.path.normpath(path))
    return out


def _loaded_text(report):
    """Text of the report's `Loaded:` line(s), with the bullet lines that follow each one."""
    chunks = []
    lines = report.splitlines()
    for i, line in enumerate(lines):
        m = LOADED_RE.match(line)
        if not m:
            continue
        chunk = [m.group(1)]
        for nxt in lines[i + 1:i + 40]:
            if not nxt.strip() or not re.match(r"^\s*[-*]\s", nxt):
                break
            chunk.append(nxt)
        chunks.append("\n".join(chunk))
    return "\n".join(chunks) if chunks else None


def _read_evidence(tpath, required):
    """Required paths the agent touched with a tool call (Read, Grep, Bash), streamed line by line.

    Returns None when the transcript cannot be read (fail open: the audit then uses `Loaded:` only).
    """
    wanted = {p: os.path.normpath(p).replace("\\", "/") for p in required}
    found = set()
    try:
        with open(tpath, encoding="utf-8", errors="replace") as f:
            for line in f:
                if '"tool_use"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                msg = rec.get("message") if isinstance(rec, dict) else None
                content = msg.get("content") if isinstance(msg, dict) else None
                for b in content if isinstance(content, list) else []:
                    if not isinstance(b, dict) or b.get("type") != "tool_use" or b.get("name") not in ("Read", "Grep", "Bash"):
                        continue
                    inp = b.get("input") if isinstance(b.get("input"), dict) else {}
                    text = " ".join(str(inp.get(k, "")) for k in ("file_path", "path", "command")).replace("\\", "/")
                    found.update(p for p, norm in wanted.items() if norm in text)
    except OSError:
        return None
    return found


def _named(path, loaded):
    norm = os.path.normpath(path)
    return norm in loaded.replace("\\", "/") or os.path.basename(norm) in loaded


def audit(prompt, report, normative, evidence=None):
    """(missing_loaded, missed_normative, gaps, claimed_only) for one return.

    `evidence` is the set of required paths with a tool call in the transcript, or None when unknown.
    A required doc counts as loaded when it is named in `Loaded:` or has tool-call evidence; a normative
    doc named in `Loaded:` with no tool-call evidence is `claimed_only` (INFO, never WARN).
    """
    required = [m.group(1).strip("`") for m in ROW_RE.finditer(prompt or "")]
    gaps = [g.strip()[:120] for g in GAP_RE.findall(report or "")]
    loaded = _loaded_text(report or "")
    if not required:
        return False, [], gaps, []
    if loaded is None:
        return True, [], gaps, []
    seen = evidence or set()
    norm_req = [p for p in required if os.path.normpath(p) in normative]
    missed = [p for p in norm_req if not _named(p, loaded) and p not in seen]
    claimed = [p for p in norm_req if evidence is not None and _named(p, loaded) and p not in seen]
    return False, missed, gaps, claimed


def _has_live_work(p):
    try:
        import _subagent_live
        return bool(_subagent_live.stop_live_ids(p))
    except Exception:
        return False


def _notice(agent, no_loaded, missed, gaps):
    parts = []
    if no_loaded:
        parts.append("report has no `Loaded:` line")
    if missed:
        parts.append("normative read not named in `Loaded:`: " + ", ".join(missed[:3]))
    if gaps:
        parts.append("HARNESS-GAP: " + " / ".join(gaps[:2]) + " (record each with `gap_record.py add`)")
    return f"{NAME}: {agent}: " + "; ".join(parts)[:NOTICE_MAX]


def main():
    global _PAYLOAD
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        if not raw.strip():
            sys.exit(0)
        p = json.loads(raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    fault_point(NAME)
    if not isinstance(p, dict):
        return
    tpath = p.get("agent_transcript_path")
    if not tpath or not os.path.isfile(tpath):
        return
    root = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(HERE))
    agent = p.get("agent_type") or "agent"
    report = _handback.report_text(p)
    prompt = _first_user_prompt(tpath)
    required = [m.group(1).strip("`") for m in ROW_RE.finditer(prompt or "")]
    evidence = _read_evidence(tpath, required) if required else None
    no_loaded, missed, gaps, claimed = audit(prompt, report, _normative_paths(root), evidence)
    if not (no_loaded or missed or gaps or claimed):
        return
    if _has_live_work(p):
        return  # interim stop: not a return
    msg = _notice(agent, no_loaded, missed, gaps)
    if no_loaded or missed or claimed:
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc)
        append_event(os.environ.get("CLAUDE_PROJECT_DIR"), {
            "event_name": "doc.load", "timestamp": now.timestamp(), "ts": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_id": p.get("session_id") if isinstance(p.get("session_id"), str) else "",
            # WARN only when a listed normative doc was not named; a report with no `Loaded:` line is one INFO row (no load evidence recorded)
            "event": "audit", "level": "WARN" if missed else "INFO", "agent": agent, "missing_loaded": no_loaded,
            "missed_normative": missed, "claimed_only": claimed, "action": NORMATIVE_MISS_ACTION})
    if not (no_loaded or missed or gaps):
        return  # claimed_only alone is an INFO row without a notice
    out = {"systemMessage": msg}
    if NORMATIVE_MISS_ACTION == "block" and (no_loaded or missed):
        out = {"decision": "block", "reason": msg, "systemMessage": msg}
    print(json.dumps(out))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
