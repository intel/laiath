#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""SubagentStop hook: flip the debug-graph entry a returning `runner` or `executor` ran.

Acts only for agent type `runner` or `executor` whose dispatch prompt names `experiment <id> in <graph>`.
The entry must be `running` with no `conclusion`. Decision by log existence, not exit code:
the first `exp-*.log` path of the final report that exists on disk -> `done` + `raw_data_path`
(as written); none -> `failed` + `failure_reason`. Atomic write (temp file + os.replace).
Skipped (one `record_note("skipped")`) when the prompt names no graph ref or the entry is not
flippable; an interim stop (live background work) flips nothing. Never blocks; fails open.
"""

import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import _handback
    from _hook_errors import fault_point, hook_error, record_note
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR debug-graph-autoflip helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "debug-graph-autoflip"
# same shape as implement-dispatch-gate.py GRAPH_REF_RE
GRAPH_REF_RE = re.compile(r"experiment\s+(\S+)\s+in\s+(\S*debug-graph(?:-\d+)?\.json)")
LOG_RE = re.compile(r"[\w./\:~-]*exp-[\w.-]*?\.log\b")
_PAYLOAD = None


def _gate():
    spec = importlib.util.spec_from_file_location(
        "implement_tests_gate", os.path.join(HERE, "implement-tests-gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_live_work(p):
    try:
        import _subagent_live
        return bool(_subagent_live.stop_live_ids(p))
    except Exception:
        return False


def _existing_log(report, root, graph_dir):
    for m in LOG_RE.finditer(report):
        raw = m.group(0).strip("`'\"")
        for base in (None, root, graph_dir):
            cand = raw if base is None else os.path.join(base, raw)
            if os.path.isfile(cand):
                return raw
    return None


def main():
    global _PAYLOAD
    try:
        _raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        if not _raw.strip():
            sys.exit(0)                            # empty/blank stdin: no payload, a silent no-op
        p = json.loads(_raw)
    except Exception as e:
        hook_error(NAME, e, None, "open")
    _PAYLOAD = p
    fault_point(NAME)
    if not isinstance(p, dict) or p.get("agent_type") not in ("runner", "executor"):
        return
    tpath = p.get("agent_transcript_path")
    if not tpath or not os.path.isfile(tpath):
        return
    g = _gate()
    prompt = g._first_user_prompt(tpath)
    m = GRAPH_REF_RE.search(prompt.replace("\\", "/"))
    sid = p.get("session_id")
    if not m:
        if re.search(r"debug-graph(?:-\d+)?\.json", prompt):
            record_note(NAME, "skipped", "prompt names a graph but no `experiment <id> in <graph>`", sid)
        return
    if _has_live_work(p):
        return  # interim stop: nothing flipped
    entry_id, ref = m.group(1).strip("`'\".,;"), m.group(2)
    root = g._root()
    gpath = ref if os.path.isabs(ref) else os.path.join(root, ref)
    if not os.path.isfile(gpath):
        record_note(NAME, "skipped", f"graph {ref} not found", sid)
        return
    with open(gpath, encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("experiments") if isinstance(data, dict) else None
    if entries is None and isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                entries = v
                break
    entry = next((e for e in (entries or []) if isinstance(e, dict) and e.get("id") == entry_id), None)
    if entry is None:
        record_note(NAME, "skipped", f"{entry_id} not in {ref}", sid)
        return
    if entry.get("status") != "running" or entry.get("conclusion"):
        record_note(NAME, "skipped", f"{entry_id} status={entry.get('status')} not flippable", sid)
        return
    report = _handback.report_text(p)
    log = _existing_log(report, root, os.path.dirname(gpath))
    if log:
        entry["status"] = "done"
        entry["raw_data_path"] = log
    else:
        entry["status"] = "failed"
        entry["failure_reason"] = ("auto: " + str(p.get("agent_type")) + " returned no existing log; report: "
                                   + " ".join(report.split())[:160])
    tmp = gpath + ".autoflip.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, gpath)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, _PAYLOAD if isinstance(_PAYLOAD, dict) else None, "open")
    sys.exit(0)
