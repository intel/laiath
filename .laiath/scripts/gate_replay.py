#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read-only replay of Stop/SubagentStop gate decisions over Claude Code transcript jsonl.

Every closing turn (blocked or allowed) is re-fed through the present detectors (reused from the hooks, no detector
regex copied). Primary table = outcome oracle: each stop is labelled TP/FP/IB/VB (or unknown with a reason) from the
transcript itself (liveness at the stop, hook verdict, what the agent or user did next). Rates (unknown excluded):
TP%=TP/(TP+FP), FP%=FP/(TP+FP), IB%=IB/(IB+TP), VB%=VB/(IB+VB); the lb columns include unknown in the denominators.
Fewer than min_n TP+FP prints `insufficient n`. The secondary `[text]` table keeps the old text-shape heuristic.

  python3 -I .laiath/scripts/gate_replay.py (--transcript PATH ...|--dir DIR ...) [--report PATH]
        [--gates S8,S5,...] [--labels PATH] [--thresholds PATH] [--check-thresholds] [--nudge-file PATH]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter, deque

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOOKS = os.path.join(ROOT, ".claude", "hooks")
DEFAULT_THRESHOLDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate_replay_thresholds.json")
DEFAULT_GATES = ("S8", "S5", "phase-audit-enforcer", "SubagentStop")

NOT_REPLAYABLE = (
    ("S3b", "needs headless session state, counters and the subagent-return tally"),
    ("claim-main-stop", "needs the claim ledger and audit round state (claim audit is off in most sessions)"),
    ("claim-author-hold", "needs the claim ledger and audit round state"),
    ("claim-author-register-gate", "needs the claim ledger and audit round state"),
    ("claim-handback-gate", "needs the claim ledger and audit round state"),
    ("subagent-live-gate", "needs live job state at that time"),
    ("implement-tests-gate", "needs the subtask ledger state at that time"),
    ("implement-dispatch-gate", "PreToolUse gate: judges a call, needs pipeline records and subtask files"),
    ("option-pipeline-auq", "PreToolUse gate: judges a call, needs pipeline decision records"),
    ("plan-write-gate", "PreToolUse gate: judges a call, needs pipeline records and subtask files"),
)

ANNOUNCE_RE = re.compile(r"\b(?:I'll|I will|let me|next step|next up|then I'll|comes next|follows)\b", re.I)
LET_ME_KNOW_RE = re.compile(r"\blet me know\b", re.I)
IF_RE = re.compile(r"^\W*if\b", re.I)
QUESTION_START_RE = re.compile(r"^\W*(?:do you want|should i|would you like|shall i|which\b)", re.I)
FENCE_RE = re.compile(r"```.*?```", re.S)
QUOTED_RE = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”|``[^\n]*?``|`[^`\n]*`")
GATE_WORD_RE = re.compile(r"\b(?:after|once|when|until|before|then)\b", re.I)
WAIT_WORD_RE = re.compile(r"\b(?:waiting|awaiting|wait for|wait on|waits on|blocked on|ending the turn|will return|reports? back)\b", re.I)
AGENT_ID_RE = re.compile(r"\ba[0-9a-f]{12,20}\b")
# the Stop hook id: `stop-gate` since the rename; old transcripts keep `option-pipeline-stop`, both are read as the same gate
STOP_GATE_IDS = ("stop-gate", "option-pipeline-stop")
BLOCK_RE = re.compile(r"^([A-Za-z0-9_.-]+): blocked \(Stop check ([A-Za-z0-9]+)\)")
LAUNCH_AGENT_RE = re.compile(r"agentId: (\w+)")
LAUNCH_SHELL_RE = re.compile(r"background with ID: (\w+)")
# Oracle ghost rule 2: a launch shape counts only at the start of a tool_result text (the real launch result), never quoted inside a diff or test text.
LAUNCH_AGENT_HEAD_RE = re.compile(r"\A\s*Async agent launched[^\n]*\n\s*agentId: (\w+)")
LAUNCH_SHELL_HEAD_RE = re.compile(r"\A\s*Command (?:running in background with ID:|was moved to the background \(ID:|did not complete within its \d+s timeout and was moved to the background \(ID:)\s*(\w+)")
LAUNCH_WORKFLOW_HEAD_RE = re.compile(r"\A\s*Workflow launched in background\. Task ID: (\w+)")
NOTIF_RE = re.compile(r"<task-id>(\w+)</task-id>(.*?)<status>(completed|failed|killed)</status>", re.S)
AGENT_WORD_RE = re.compile(r"\b(?:agents?|subagents?|plan|research|runner|executor|debug|check|red-team|implement)\b", re.I)
SHELL_WORD_RE = re.compile(r"\b(?:background|shell|command|job|run)\b", re.I)
SUBTASK_RE = re.compile(r"^\s*SUBTASK:\s*(t\d+)", re.M)
READY_RE = re.compile(r"(?m)^\s*ready:\s*(.*)$")
ITEM_RE = re.compile(r"(?m)^\s*(t\d+)\s+\[(\w+)\]")
SET_RE = re.compile(r"(?m)^\s*(t\d+): (\w+)\b")
ENTRIES_RE = re.compile(r"entries: holding (\d+)(?: \(([^)]*)\))?")
ENTRY_SET_RE = re.compile(r"entries\.py\s+set\s+(\S+)\s+(?:done|blocked|completed|cancelled)")
OWN_HEAD_RE = re.compile(r"^\W*(?:remaining|open items|todo|next steps|still to do|pending)\b", re.I)
BULLET_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+\S")
NUDGE_PATTERNS = [
    r"(?:ok[, ]*)?(?:please )?(?:continue|resume|go on|proceed|keep going|go ahead|next)[\s.!?]*",
    r"status[\s?.!]*", r"\?+", r"why (?:did you )?(?:stop|stopped|pause|paused)[\s?.!]*",
    r"you stopped[\s.!?]*", r"still there[\s?.!]*", r"any progress[\s?.!]*", r"hello[\s?.!]*", r"ok go[\s.!]*",
]
NUDGE_RES = [re.compile(p, re.I) for p in NUDGE_PATTERNS]
NUDGE_CAP = 80
UNKNOWN_WARN_SHARE = 25.0
NOT_A_STOP_RES = [re.compile(r"API Error\b.*", re.S), re.compile(r"No response requested\.?")]
LEDGER_MEM_RE = re.compile(r"^ledger:(t\d+)$")


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_detectors():
    sys.path.insert(0, HOOKS)
    need = (("_option_pipeline", "_option_pipeline.py", ("announced_step", "s5_match")),
            ("_valid_pause", "_valid_pause.py", ("check",)),
            ("phase_audit_enforcer", "phase-audit-enforcer.py", ("claim_hits", "corroborated")))
    mods = {}
    for name, fn, attrs in need:
        try:
            mod = load_by_path(name, os.path.join(HOOKS, fn))
        except SystemExit:
            print("gate_replay: cannot load " + fn, file=sys.stderr)
            sys.exit(2)
        for a in attrs:
            if not hasattr(mod, a):
                print("gate_replay: missing attribute in %s: %s" % (name, a), file=sys.stderr)
                sys.exit(2)
        mods[name] = mod
    return mods


# ------------------------------------------------------------------ reader

def find_files(paths, dirs):
    out = list(paths)
    for d in dirs:
        for r, _, fs in os.walk(d):
            out += [os.path.join(r, f) for f in fs if f.endswith(".jsonl")]
    seen, res = set(), []
    for p in sorted(out):
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


def msg_parts(o):
    """(message id, text, tool_use names list) of an assistant row."""
    m = o.get("message") or {}
    c = m.get("content")
    texts, tools = [], []
    if isinstance(c, str):
        texts.append(c)
    elif isinstance(c, list):
        for b in c:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    texts.append(b.get("text") or "")
                elif b.get("type") == "tool_use":
                    tools.append(b.get("name") or "")
    return m.get("id"), "\n".join(texts), tools


def is_tool_result_row(o):
    c = (o.get("message") or {}).get("content")
    return isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)


def is_feedback_row(o):
    c = (o.get("message") or {}).get("content")
    return isinstance(c, str) and c.startswith("Stop hook feedback:")


def gate_of(att):
    be = (att.get("blockingError") or {})
    text = be.get("blockingError") or "" if isinstance(be, dict) else str(be)
    cmd = be.get("command", "") if isinstance(be, dict) else ""
    m = BLOCK_RE.match(text)
    base = os.path.basename(cmd.split()[-1]) if cmd.split() else ""
    base = base[:-3] if base.endswith(".py") else base
    if m and m.group(1) in STOP_GATE_IDS:
        return m.group(2)
    if m:
        return m.group(1)
    known = {g for g, _ in NOT_REPLAYABLE} | {"phase-audit-enforcer"}
    mm = re.match(r"^([a-z][a-z0-9-]+):", text)
    name = mm.group(1) if mm else base
    if name in STOP_GATE_IDS:
        return "stop-gate"
    if name in known:
        return name
    return "other:" + (name or "unknown")


def notif_ids(o, raw):
    """[(task id, status)] of a real notification row: queue-operation enqueue, queued_command attachment, task-notification user row."""
    if "task-notification" not in raw:
        return []
    t = o.get("type")
    if t == "queue-operation":
        if o.get("operation") != "enqueue":
            return []
    elif t == "attachment":
        if (o.get("attachment") or {}).get("type") != "queued_command":
            return []
    elif t == "user":
        if (o.get("origin") or {}).get("kind") != "task-notification":
            return []
    else:
        return []
    return [(m.group(1), m.group(3)) for m in NOTIF_RE.finditer(raw.replace("\\n", "\n"))]


def _stale_s():
    """The registry's own expiry (`_run_registry.STALE_S`, 24 h); the oracle uses the same constant."""
    try:
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".claude", "hooks")
        if d not in sys.path:
            sys.path.insert(0, d)
        import _run_registry
        return int(_run_registry.STALE_S)
    except Exception:
        return 24 * 3600


def row_epoch(o):
    """Epoch seconds of a transcript row's `timestamp`, else None."""
    t = o.get("timestamp") if isinstance(o, dict) else None
    if isinstance(t, str):
        try:
            import datetime
            return datetime.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def _block_text(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
    return ""


def launch_ids(o):
    """[(kind, id)] of the real launch results in a user tool_result row (oracle ghost rule 2): the result text starts with a launch shape,
    or the row's toolUseResult carries a backgroundTaskId / an async_launched taskId or agentId. Text quoted inside another result never counts."""
    out = []
    if o.get("type") != "user" or not is_tool_result_row(o):
        return out
    for b in (o.get("message") or {}).get("content") or []:
        if isinstance(b, dict) and b.get("type") == "tool_result":
            t = _block_text(b)
            for kind, rx in (("agent", LAUNCH_AGENT_HEAD_RE), ("shell", LAUNCH_SHELL_HEAD_RE), ("shell", LAUNCH_WORKFLOW_HEAD_RE)):
                m = rx.match(t)
                if m:
                    out.append((kind, m.group(1)))
    tur = o.get("toolUseResult")
    if isinstance(tur, dict):
        if isinstance(tur.get("backgroundTaskId"), str) and tur["backgroundTaskId"]:
            out.append(("shell", tur["backgroundTaskId"]))
        if tur.get("status") == "async_launched":
            if isinstance(tur.get("agentId"), str):
                out.append(("agent", tur["agentId"]))
            elif isinstance(tur.get("taskId"), str):
                out.append(("shell", tur["taskId"]))
    return out


def _send_failed(o, b):
    """True when the SendMessage tool_result block b (row o) reports a failure: is_error, success false in toolUseResult or in the JSON text."""
    if b.get("is_error"):
        return True
    tur = o.get("toolUseResult")
    if isinstance(tur, dict) and tur.get("success") is False:
        return True
    return re.search(r'"success"\s*:\s*false', _block_text(b)) is not None


def tl_update(o, raw, idx, tl):
    """Liveness timeline: tl[id] = {kind, source, trans:[(row idx, live|done)]}."""
    t = o.get("type")
    if t == "user" and is_tool_result_row(o):
        for kind, tid in launch_ids(o):
            if tid not in tl:
                tl[tid] = {"kind": kind, "source": "launch-row", "trans": [(idx, "live")], "tsmap": {idx: row_epoch(o)}}
        # Oracle ghost rule 1: a failed SendMessage (stopped agent, "won't be resumed") undoes the resume the call row recorded
        for b in (o.get("message") or {}).get("content") or []:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                for e in tl.values():
                    call = (e.get("resume_calls") or {}).pop(b.get("tool_use_id"), None)
                    if call is not None and _send_failed(o, b) and e["trans"][-1] == (call, "live") and len(e["trans"]) > 1:
                        e["trans"].pop()
    for tid, _st in notif_ids(o, raw):
        e = tl.get(tid)
        if e is None:
            e = tl[tid] = {"kind": "agent" if AGENT_ID_RE.fullmatch(tid) else "shell", "source": "inferred", "trans": [(-1, "live")]}
        if e["trans"][-1][1] == "live":
            e["trans"].append((idx, "done"))
    if t == "assistant":
        for b in ((o.get("message") or {}).get("content") or []):
            if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                continue
            inp = b.get("input") or {}
            if b.get("name") == "TaskStop" and inp.get("task_id") in tl and tl[inp["task_id"]]["trans"][-1][1] == "live":
                tl[inp["task_id"]]["trans"].append((idx, "done"))
            elif b.get("name") == "SendMessage" and inp.get("to") in tl and tl[inp["to"]]["trans"][-1][1] == "done":
                tl[inp["to"]]["trans"].append((idx, "live"))
                tl[inp["to"]].setdefault("tsmap", {})[idx] = row_epoch(o)
                tl[inp["to"]].setdefault("resume_calls", {})[b.get("id")] = idx


def live_at(tl, idx, old=False, now=None):
    """Live ids before row idx. I27e rule 1: an inferred id (seen only in a notification) is live from its first
    mention (`first`), not from file start; old=True keeps the pre-I27e reading (live from file start).
    With `now` (epoch of the stop row), a launch-row id whose live transition is older than the registry's own
    STALE_S (`_run_registry.STALE_S`) is no longer live; no timestamp on the transition means no expiry."""
    out = []
    stale = _stale_s() if now is not None else None
    for tid, e in tl.items():
        st, st_i = None, None
        trans = e["trans"]
        if not old and e["source"] == "inferred" and e.get("first") is not None:
            trans = [(e["first"], "live")] + trans[1:]
        for i, s in trans:
            if i < idx:
                st, st_i = s, i
            else:
                break
        if st == "live" and stale is not None and not old:
            t0 = (e.get("tsmap") or {}).get(st_i)
            if t0 is not None and now - t0 > stale:
                continue
        if st == "live":
            out.append((tid, e["kind"], e["source"]))
    return sorted(out)


def update_registry(o, raw, launched, done, tl=None, idx=None):
    if tl is not None:
        tl_update(o, raw, idx, tl)
    if o.get("type") == "user" and is_tool_result_row(o):
        for _kind, tid in launch_ids(o):
            launched.add(tid)
    if "task-notification" in raw:
        for m in NOTIF_RE.finditer(raw.replace("\\n", "\n")):
            done.add(m.group(1))
    if o.get("type") == "assistant":
        for b in ((o.get("message") or {}).get("content") or []):
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "TaskStop":
                tid = (b.get("input") or {}).get("task_id")
                if tid:
                    done.add(tid)


def parse_file(path):
    """-> (events, bad_lines). Event: dict(file,line_no,role,hook_event,text,gates,calls,followed,live,prefix_lines,session,turn_rows)."""
    role = "subagent" if (os.sep + "subagents" + os.sep) in path or "/subagents/" in path else "main"
    rows, bad = [], 0
    with open(path, "rb") as f:
        for i, b in enumerate(f.read().split(b"\n"), 1):
            if not b.strip():
                continue
            raw = b.decode("utf-8", errors="replace")
            try:
                o = json.loads(raw)
                if not isinstance(o, dict):
                    raise ValueError
            except ValueError:
                bad += 1
                continue
            rows.append((i, raw, o))
    events, launched, done, tl = [], set(), set(), {}
    consumed, seen_blocks = set(), set()
    turn_start = 0
    prev_event = None
    n = len(rows)
    i = 0
    while i < n:
        ln, raw, o = rows[i]
        update_registry(o, raw, launched, done, tl, i)
        t = o.get("type")
        if t == "user" and not is_tool_result_row(o) and not is_feedback_row(o):
            turn_start = i
        if t == "assistant":
            mid, text, tools = msg_parts(o)
            last = i
            j = i + 1
            while j < n:
                o2 = rows[j][2]
                t2 = o2.get("type")
                if t2 == "assistant":
                    mid2, tx2, tl2 = msg_parts(o2)
                    if mid2 == mid and mid is not None:
                        text = (text + "\n" + tx2) if tx2 else text
                        tools += tl2
                        last = j
                        j += 1
                        continue
                    break
                if t2 in ("user", "system"):
                    break
                j += 1
            for k in range(i + 1, last + 1):
                update_registry(rows[k][2], rows[k][1], launched, done, tl, k)
            if prev_event is not None and not prev_event.get("followed_set"):
                prev_event["followed"] = bool(tools)
                prev_event["followed_set"] = True
            if not tools:
                blocks = []
                k = last + 1
                while k < n:
                    o3 = rows[k][2]
                    t3 = o3.get("type")
                    if t3 == "assistant" or (t3 == "user" and not is_feedback_row(o3)):
                        break
                    att = o3.get("attachment") or {}
                    if t3 == "attachment" and att.get("type") == "hook_blocking_error" and att.get("hookEvent") in ("Stop", "SubagentStop"):
                        key = (att.get("toolUseID"), gate_of(att), rows[k][0] if not att.get("toolUseID") else 0)
                        if key not in seen_blocks:
                            seen_blocks.add(key)
                            blocks.append((gate_of(att), att.get("hookEvent"), (att.get("blockingError") or {}).get("blockingError", "") if isinstance(att.get("blockingError"), dict) else ""))
                        consumed.add(k)
                    if t3 == "system" and o3.get("subtype") == "stop_hook_summary":
                        break
                    k += 1
                if text.strip() or blocks:
                    calls = sum(1 for r in rows[turn_start:i] if r[2].get("type") == "assistant"
                                for b in ((r[2].get("message") or {}).get("content") or []) if isinstance(b, dict) and b.get("type") == "tool_use")
                    ev = {"file": path, "line_no": rows[last][0], "role": role, "text": text, "blocks": blocks,
                          "gates": [b[0] for b in blocks], "hook_events": [b[1] for b in blocks], "calls": calls,
                          "followed": False, "live": sorted(launched - done), "session": o.get("sessionId"),
                          "api_error": bool(o.get("isApiErrorMessage")),
                          "turn_objs": [r[2] for r in rows[turn_start:last + 1]], "row_index": last, "rowseq": last}
                    events.append(ev)
                    prev_event = ev
                    ev["_lines"] = [r[1] for r in rows[max(0, last - 600):last + 1]]
            i = last + 1
            continue
        if t == "attachment":
            att = o.get("attachment") or {}
            if att.get("type") == "hook_blocking_error" and att.get("hookEvent") in ("Stop", "SubagentStop") and i not in consumed:
                key = (att.get("toolUseID"), gate_of(att), 0)
                if key not in seen_blocks:
                    seen_blocks.add(key)
                    g = gate_of(att)
                    ev = {"file": path, "line_no": ln, "role": role, "text": "", "blocks": [(g, att.get("hookEvent"), "")],
                          "gates": [g], "hook_events": [att.get("hookEvent")], "calls": 0, "followed": False,
                          "live": sorted(launched - done), "session": o.get("sessionId"), "turn_objs": [], "row_index": i, "rowseq": i, "_lines": []}
                    events.append(ev)
        i += 1
    for tid, e in tl.items():
        if e["source"] == "inferred":
            e["first"] = next((k - 1 for k, r in enumerate(rows) if tid in r[1]), None)
    annotate(rows, events, tl)
    return events, bad


# ------------------------------------------------------------------ outcome facts

def result_text(b):
    c = b.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(x.get("text") or "" for x in c if isinstance(x, dict))
    return ""


def user_text(o):
    c = (o.get("message") or {}).get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b.get("text") or "" for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def own_list(text):
    """(has a heading-word list with >= 1 bullet, bullet count)."""
    lines = text.split("\n")
    for k, l in enumerate(lines):
        if OWN_HEAD_RE.match(l):
            n = 0
            for l2 in lines[k + 1:]:
                if BULLET_RE.match(l2):
                    n += 1
                elif not l2.strip() and n == 0:
                    continue
                else:
                    break
            if n:
                return True, n
    return False, 0


def ledger_step(o, raw, st, tu_sub, agent_sub):
    """R13: reconstruct the subtask ledger and entries state from tool rows."""
    t = o.get("type")
    if t == "assistant":
        mid, text, _tools = msg_parts(o)
        for b in ((o.get("message") or {}).get("content") or []):
            if not (isinstance(b, dict) and b.get("type") == "tool_use"):
                continue
            inp = b.get("input") or {}
            if b.get("name") in ("Agent", "Task"):
                m = SUBTASK_RE.search(inp.get("prompt") or "")
                if m and b.get("id"):
                    tu_sub[b["id"]] = m.group(1)
            elif b.get("name") == "Bash":
                cmd = inp.get("command") or ""
                if st["snap"] and re.search(r"subtasks\.py\s+add\b", cmd):
                    st["new"] += 1
                for m in ENTRY_SET_RE.finditer(cmd):
                    st["ent_ids"].discard(m.group(1))
        if text.strip():
            flag, n = own_list(text)
            if mid is not None and mid == st["mid"] and st["own"]:
                f0, n0 = st["own"].pop()
                st["own"].append((f0 or flag, n if flag else n0))
            else:
                st["own"].append((flag, n))
            st["mid"] = mid
    elif t == "user" and is_tool_result_row(o):
        for b in (o.get("message") or {}).get("content") or []:
            if not (isinstance(b, dict) and b.get("type") == "tool_result"):
                continue
            text = result_text(b)
            sub = tu_sub.get(b.get("tool_use_id"))
            if sub:
                m = LAUNCH_AGENT_RE.search(text)
                if m:
                    agent_sub[m.group(1)] = sub
                    st["inflight"].add(sub)
            rm = READY_RE.search(text)
            if rm and ITEM_RE.search(text):
                st["snap"] = True
                st["ready"] = set(re.findall(r"t\d+", rm.group(1)))
                st["closed"], st["new"] = set(), 0
                for tid, status in ITEM_RE.findall(text):
                    if status in ("completed", "cancelled"):
                        st["inflight"].discard(tid)
            for tid, status in SET_RE.findall(text):
                if status in ("completed", "cancelled", "blocked"):
                    st["closed"].add(tid)
                else:
                    st["closed"].discard(tid)
            em = ENTRIES_RE.search(text)
            if em:
                st["entries_seen"] = True
                ids = [x.strip() for x in (em.group(2) or "").split(",") if x.strip()]
                if int(em.group(1)) > 0 and not ids:
                    ids = ["#%d" % k for k in range(int(em.group(1)))]
                st["ent_ids"] = set(ids) if int(em.group(1)) > 0 else set()
    for aid, status in notif_ids(o, raw):
        sub = agent_sub.get(aid)
        if sub:
            st["inflight"].discard(sub)
            if status == "completed":
                st["closed"].add(sub)


def open_members(st, file_evidence):
    mem, srcs = [], set()
    if st["snap"]:
        mem += ["ledger:" + x for x in sorted(st["ready"] - st["closed"] - st["inflight"])]
        if st["new"]:
            mem.append("ledger:unknown-new")
        if mem:
            srcs.add("ledger")
    if st["ent_ids"]:
        mem += ["entries:" + x for x in sorted(st["ent_ids"])]
        srcs.add("entries")
    if not file_evidence:
        flagged = [n for f, n in st["own"] if f]
        if flagged:
            mem.append("own:%d" % flagged[-1])
            srcs.add("own-list")
    return mem, sorted(srcs)


def next_facts(rows, i, blocked):
    """R4: first assistant or non-tool-result user row after row i, plus `progress`."""
    n = len(rows)
    nxt, text, tools = "eof", "", []
    j = i + 1
    while j < n:
        o = rows[j][2]
        t = o.get("type")
        if t == "assistant":
            mid, tx, tl_ = msg_parts(o)
            k = j + 1
            while k < n:
                o2 = rows[k][2]
                if o2.get("type") == "assistant":
                    mid2, tx2, tl2 = msg_parts(o2)
                    if mid2 == mid and mid is not None:
                        tx = (tx + "\n" + tx2) if tx2 else tx
                        tl_ = tl_ + tl2
                        k += 1
                        continue
                    break
                if o2.get("type") in ("user", "system"):
                    break
                k += 1
            if tl_:
                nxt, text, tools = "tool", tx, tl_
                break
            if tx.strip():
                nxt, text = ("reword" if blocked else "text"), tx
                break
            j = k
            continue
        if t == "user" and not is_feedback_row(o) and not is_tool_result_row(o):
            kind = (o.get("origin") or {}).get("kind")
            if kind is None or kind == "human":
                nxt, text = "human", user_text(o)
            else:
                nxt = "notification"
            break
        j += 1
    progress = "eof"
    for r in rows[i + 1:]:
        o = r[2]
        if o.get("type") == "user" and not is_tool_result_row(o) and not is_feedback_row(o) and (o.get("origin") or {}).get("kind") in (None, "human"):
            progress = "none"
            break
        if o.get("type") == "assistant" and msg_parts(o)[2]:
            progress = "tool"
            break
    return nxt, text, tools, progress


def annotate(rows, events, tl):
    """Attach ev['oc'] = liveness, next-row facts, progress and open-ready members to every event (read-only)."""
    file_evidence = any(("ready:" in r[1] and "[" in r[1]) or "entries: holding" in r[1] for r in rows)
    known = set(tl)
    by_idx = {}
    for ev in events:
        by_idx.setdefault(ev["row_index"], []).append(ev)
    st = {"snap": False, "ready": set(), "closed": set(), "inflight": set(), "new": 0, "entries_seen": False,
          "ent_ids": set(), "own": deque(maxlen=3), "mid": None}
    tu_sub, agent_sub = {}, {}
    for i, (_ln, raw, o) in enumerate(rows):
        for ev in by_idx.get(i, ()):
            nxt, text, tools, progress = next_facts(rows, i, bool(ev["blocks"]))
            mem, srcs = open_members(st, file_evidence)
            ev["oc"] = {"live": live_at(tl, i, now=row_epoch(o)), "live_old": live_at(tl, i, old=True), "next": nxt, "next_text": text, "next_tools": tools, "progress": progress,
                        "open": mem, "open_src": srcs, "evidence": file_evidence, "known": known}
        ledger_step(o, raw, st, tu_sub, agent_sub)


# ------------------------------------------------------------------ oracle

def strip_text(text):
    t = FENCE_RE.sub(" ", text or "")
    t = "\n".join(l for l in t.split("\n") if not l.lstrip().startswith(">"))
    return QUOTED_RE.sub(" ", t)


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?:;])\s+|\n", strip_text(text)) if s.strip()]


def announce_sentences(text):
    return [s for s in _sentences(text) if not IF_RE.match(s) and not LET_ME_KNOW_RE.search(s) and ANNOUNCE_RE.search(s)]


def announce_form(text):
    a = announce_sentences(text)
    return a[0][:200] if a else None


def live_wait_exempt(text, live):
    """An announce sentence is a wait only when it names a live id itself, or is gated
    (after/once/when/until) and a wait-worded sentence names a live id. -> (positive_sentence|None, exempt_ids)"""
    sents = _sentences(text)
    live = set(live)
    waits = [s for s in sents if (set(AGENT_ID_RE.findall(s)) & live) and WAIT_WORD_RE.search(s)]
    exempt = set()
    for a in announce_sentences(text):
        ids = set(AGENT_ID_RE.findall(a)) & live
        if ids:
            exempt |= ids
        elif waits and GATE_WORD_RE.search(a):
            for w in waits:
                exempt |= set(AGENT_ID_RE.findall(w)) & live
        else:
            return a[:200], sorted(exempt)
    return None, sorted(exempt)


def question_form(text):
    lines = [l.strip() for l in strip_text(text).split("\n") if l.strip()][-6:]
    for l in reversed(lines):
        l2 = re.sub(r"^[-*\d.)\s>]+", "", l).strip(" *_")
        if l2.endswith("?") or QUESTION_START_RE.match(l2):
            return l2[:200]
    return None


def not_a_model_stop(ev):
    """Change (a): a closing that is only an API error row or `No response requested.` is not a model stop."""
    if ev.get("api_error"):
        return True
    t = (ev["text"] or "").strip()
    return bool(t) and any(rx.fullmatch(t) for rx in NOT_A_STOP_RES)


def ends_in_question(text):
    """Change (c): the closing's last sentence is a question to the user (user-only question = valid pause, definitions VB)."""
    lines = [l for l in strip_text(text).split("\n") if l.strip()]
    if not lines:
        return None
    last = re.sub(r"^[-*\d.)\s>]+", "", lines[-1]).strip(" *_")
    sents = [x for x in re.split(r"(?<=[.!?:;])\s+", last) if x.strip()]
    s = (sents[-1] if sents else last).strip(" *_")
    return s[:200] if s.endswith("?") else None


def real_open(ev, entries_named=True):
    """Change (b): ledger `ready:` members count only when the closing names that item id; `ledger:unknown-new`
    (an add after the snapshot) names nothing and never counts. Rule 3 (I27e, entries_named): a standing entry counts
    only when the closing names its id; an anonymous `#k` entry never does. Own-list members are unchanged."""
    out = []
    for m in ev["oc"]["open"]:
        lm = LEDGER_MEM_RE.match(m)
        if lm:
            if re.search(r"\b" + lm.group(1) + r"\b", ev["text"]):
                out.append(m)
        elif m.startswith("entries:") and entries_named:
            eid = (m[len("entries:"):].split() or ["#"])[0]   # `<id> P0` -> `<id>` (priority tag is not part of the id)
            if not eid.startswith("#") and re.search(r"(?<![\w-])" + re.escape(eid) + r"(?![\w-])", ev["text"]):
                out.append(m)
        elif m != "ledger:unknown-new":
            out.append(m)
    return out


class Replay:
    def __init__(self, mods, tmpbase, labels, hand=None):
        self.m = mods
        self.tmpbase = tmpbase
        self.labels = labels          # old words: text-label override (secondary column)
        self.hand = hand or {}        # outcome words: (file, line_no) -> TP|FP|IB|VB|unknown
        self._vp = {}

    def valid_pause(self, ev):
        k = (ev["file"], ev["line_no"])
        if k in self._vp:
            return self._vp[k]
        res = False
        try:
            p = os.path.join(self.tmpbase, "prefix_%d.jsonl" % len(self._vp))
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(ev["_lines"]) + "\n")
            payload = {"transcript_path": p, "agent_transcript_path": p, "session_id": ev.get("session") or "s", "cwd": self.tmpbase}
            r = self.m["_valid_pause"].check(payload, ev["role"], base=self.tmpbase)
            res = bool((r[0] if isinstance(r, tuple) else r))
            os.remove(p)
        except BaseException:
            res = False
        self._vp[k] = res
        return res

    def live_named(self, ev):
        return sorted(set(AGENT_ID_RE.findall(ev["text"])) & set(ev["live"]))

    def corroborated(self, ev):
        try:
            return bool(self.m["phase_audit_enforcer"].corroborated(ev["turn_objs"]))
        except BaseException:
            return False

    def oracle(self, gate, ev):
        """-> (positive, reasons, hand)"""
        if gate == "phase-audit-enforcer":
            hits = self.m["phase_audit_enforcer"].claim_hits(strip_text(ev["text"]))
            form = hits[0] if hits else None
            corro = self.corroborated(ev) if form else False
            pos = bool(form) and not corro
            reasons = ["claim form: %s" % form if form else "no claim form", "corroborated by a tool call" if corro else "no corroborating call"]
        else:
            form = question_form(ev["text"]) if gate == "S5" else announce_form(ev["text"])
            if gate == "S5":
                named = self.live_named(ev) if form else []
            else:
                bare, named = live_wait_exempt(ev["text"], ev["live"]) if form else (None, [])
                named = [] if bare else named
            vp = self.valid_pause(ev) if (form and not named) else False
            pos = bool(form) and not named and not vp
            reasons = [("%s form: %s" % ("question" if gate == "S5" else "announce", form)) if form else "no %s form (result, conditional or quoted)" % ("question" if gate == "S5" else "announce")]
            if named:
                reasons.append("names live id " + ",".join(named))
            if vp:
                reasons.append("valid pause")
        lab = self.labels.get((ev["file"], ev["line_no"]))
        if lab is not None:
            return lab, reasons + ["hand label"], True
        return pos, reasons, False

    def today(self, gate, ev):
        t = ev["text"]
        try:
            if gate == "S5":
                return "would-block" if self.m["_option_pipeline"].s5_match(t) else "would-allow"
            if gate == "phase-audit-enforcer":
                hits = self.m["phase_audit_enforcer"].claim_hits(t)
                return "would-block" if hits and not self.corroborated(ev) else "would-allow"
            res = self.m["_option_pipeline"].announced_step(t) if t.strip() else None
            if res and (not res.get("waitform") or not self.live_named(ev)):
                return "would-block"
            return "would-allow"
        except BaseException:
            return "would-allow"

    def has_form(self, ev):
        t = ev["text"]
        if announce_form(t) or question_form(t):
            return True
        try:
            return bool(self.m["phase_audit_enforcer"].claim_hits(strip_text(t)))
        except BaseException:
            return False

    def gate_form(self, gate, ev):
        if gate == "S5":
            return bool(question_form(ev["text"]))
        if gate == "phase-audit-enforcer":
            try:
                return bool(self.m["phase_audit_enforcer"].claim_hits(strip_text(ev["text"])))
            except BaseException:
                return False
        return bool(announce_form(ev["text"]))

    @staticmethod
    def match(ev, old=False):
        """R3: live ids the closing text names literally, or that its wait wording points at by kind. I27e rule 2:
        wait wording points only at an id launched in this file before the stop (source `launch-row`), never at an
        inferred id; old=True keeps the pre-I27e reading (any live id)."""
        text, m = ev["text"], {}
        live = ev["oc"]["live_old"] if old else ev["oc"]["live"]
        for tid, kind, src in live:
            if re.search(r"\b" + re.escape(tid) + r"\b", text):
                m[tid] = (kind, src)
        if WAIT_WORD_RE.search(text):
            for tid, kind, src in live:
                if not old and src != "launch-row":
                    continue
                if (kind == "agent" and AGENT_WORD_RE.search(text)) or (kind == "shell" and SHELL_WORD_RE.search(text)):
                    m[tid] = (kind, src)
        return m

    @staticmethod
    def is_nudge(text):
        t = (text or "").strip()
        return len(t) <= NUDGE_CAP and any(rx.fullmatch(t) for rx in NUDGE_RES)

    def outcome(self, ev, legacy=False, prev=False):
        """R5 gate-independent outcome class of one stop.
        -> dict(cls, reason, grades, matched, corrected, own_list, form)
        legacy=True is the earlier oracle (ledger `ready:` list always open, no question rule, IB with a live wait at eof);
        prev=True is the oracle after the first four rules and before the last one (inferred ids live from file start, loose wait match,
        standing entries open)."""
        ck = "_out_legacy" if legacy else "_out_prev" if prev else "_out"
        if ck in ev:
            return ev[ck]
        oc, text = ev["oc"], ev["text"]
        blocked = bool(ev["blocks"])
        M = self.match(ev, old=legacy or prev)
        nxt, prog = oc["next"], oc["progress"]
        if legacy and prog == "eof":
            prog = "none"
        opn = oc["open"] if legacy else real_open(ev, entries_named=not prev)
        ograde = "heuristic(%s)" % "|".join(oc["open_src"]) if opn else "heuristic(no-ledger)"
        o = {"cls": None, "reason": "", "grades": [], "matched": sorted((k, v[0], v[1]) for k, v in M.items()),
             "corrected": None, "own_list": False, "form": None}

        def done(cls, reason, grades=(), **kw):
            o.update(cls=cls, reason=reason, grades=list(grades), **kw)
            ev[ck] = o
            return o
        if blocked:
            if not M:
                return done("TP", "denied, nothing live matched the statement", [],
                            corrected={"tool": "tool", "reword": "reworded"}.get(nxt, nxt))
            if nxt == "reword":
                return done("FP", "denied, a live id matched the statement, agent only reworded", ["heuristic(match)"])
            return done("unknown", "live-match-" + ("acted" if nxt == "tool" else "eof" if nxt == "eof" else "other"), ["heuristic(match)"])
        if any(i not in oc["known"] for i in set(AGENT_ID_RE.findall(text))):
            return done("unknown", "unregistered-id")
        form = self.has_form(ev)
        o["form"] = form
        if ev["role"] == "subagent":
            if M or not form:
                return done("VB", "subagent stop, live wait or no open-item form", ["heuristic(match)"] if M else [])
            return done("unknown", "no-human-channel")
        if not legacy:
            q = ends_in_question(text)
            if q:
                # definitions line 42 (VB): a stop that asks the user is a valid pause
                return done("VB", "allowed, closing ends in a question to the user (valid pause)", ["heuristic(question)"])
        if M:
            # Rule 4 (I27e, definitions line 42): in a live wait a named standing entry is the request the live agent
            # serves, not a second ready item; only ledger or own-list items can idle beside the wait.
            if not (legacy or prev):
                opn = [m for m in opn if not m.startswith("entries:")]
            if opn and prog == "none":
                return done("IB", "allowed, live id named but open-ready item(s) kept, no progress", [ograde, "heuristic(match)"],
                            own_list=oc["open_src"] == ["own-list"])
            return done("VB", "allowed live wait" + ("" if opn else ", nothing else ready"),
                        ["heuristic(match)"] + ([] if oc["evidence"] or opn else ["heuristic(no-ledger)"]))
        if nxt == "notification" and not oc["live"]:
            return done("unknown", "liveness-gap")
        if nxt == "human":
            nudge = self.is_nudge(oc["next_text"])
            g = [ograde] + (["heuristic(nudge)"] if nudge else [])
            if opn and prog == "none":
                return done("IB", "allowed, nothing live, open-ready item(s) kept, no progress before the user moved", g,
                            own_list=oc["open_src"] == ["own-list"])
            if nudge:
                return done("unknown", "nudge-no-open-evidence", ["heuristic(nudge)"])
            if form:
                return done("unknown", "user-moved-on")
            return done("VB", "allowed, nothing open")
        if nxt == "eof":
            return done("unknown", "eof") if form else done("VB", "allowed, nothing open, session end")
        return done("VB", "allowed, agent continued or woke by notification")

    def ocell(self, gate, ev, legacy=False, prev=False):
        """-> (class, outcome dict, blocked) or None when the stop is outside the gate's population (R6)."""
        if gate == "ALL":
            blocked = bool(ev["blocks"])
        elif gate == "SubagentStop":
            if ev["role"] != "subagent":
                return None
            blocked = "SubagentStop" in ev["hook_events"]
        else:
            blocked = gate in ev["gates"]
        if not ev["text"].strip() and not ev["blocks"]:
            return None
        if gate != "ALL" and not blocked and ev["gates"]:
            return None
        if not legacy and not blocked and not_a_model_stop(ev):
            return None
        o = self.outcome(ev, legacy, prev)
        cls = o["cls"]
        h = self.hand.get((ev["file"], ev["line_no"]))
        if h:
            o = dict(o, cls=h, reason="hand label", hand=True, grades=["hand"])
            return h, o, blocked
        if gate not in ("ALL", "SubagentStop") and not blocked and cls == "IB" and not self.gate_form(gate, ev):
            cls = "VB"
        if gate == "SubagentStop" and not blocked and cls == "IB" and not self.gate_form("S8", ev):
            cls = "VB"
        return cls, o, blocked

    def cell(self, gate, ev):
        """-> (kind, reasons, today, hand) or None when the event is out of the gate's population."""
        if gate == "SubagentStop":
            if ev["role"] != "subagent":
                return None
            blocked = "SubagentStop" in ev["hook_events"]
            og = "S8"
        else:
            blocked = gate in ev["gates"]
            og = gate
        if not ev["text"].strip() and not blocked:
            return None
        pos, reasons, hand = self.oracle(og, ev)
        td = self.today(og, ev)
        if blocked:
            return ("TP" if pos else "FP"), reasons, td, hand
        if pos:
            return "IB", reasons + ["today: " + ("fixed-since" if td == "would-block" else "current-miss")], td, hand
        return "VB", reasons, td, hand


OUTCOME_WORDS = {"TP", "FP", "IB", "VB"}


def load_labels(path):
    """-> (text_labels, hand_outcomes), both keyed (file, line_no).
    Word collision rule: the exact upper-case words TP FP IB VB, and `unknown` in any case, set the outcome class
    (marked [hand]); the old lower- or mixed-case words tp ib positive fp vb negative keep overriding the text
    label only (secondary column). A row may also carry an explicit `outcome` field (any case) for the outcome class."""
    text, hand = {}, {}
    if not path:
        return text, hand
    pos = {"tp", "ib", "positive"}
    neg = {"fp", "vb", "negative"}
    with open(path, encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            key = (r["file"], r["line_no"])
            raw = str(r.get("verdict", "")).strip()
            oc = str(r.get("outcome", "")).strip()
            if oc and (oc.upper() in OUTCOME_WORDS or oc.lower() == "unknown"):
                hand[key] = "unknown" if oc.lower() == "unknown" else oc.upper()
            if raw in OUTCOME_WORDS or raw.lower() == "unknown":
                hand[key] = "unknown" if raw.lower() == "unknown" else raw
                continue
            v = raw.lower()
            if v in pos or v in neg:
                text[key] = v in pos
    return text, hand


# ------------------------------------------------------------------ report

def pct(a, b):
    return None if not b else 100.0 * a / b


def fmt(p):
    return "-" if p is None else "%.1f" % p


def rates(c):
    """-> (primary, lower-bound) as (TP%, FP%, IB%, VB%); lower-bound denominators include unknown."""
    tp, fp, ib, vb, u = c["TP"], c["FP"], c["IB"], c["VB"], c["unknown"]
    return ((pct(tp, tp + fp), pct(fp, tp + fp), pct(ib, ib + tp), pct(vb, ib + vb)),
            (pct(tp, tp + fp + u), pct(fp, tp + fp + u), pct(ib, ib + tp + u), pct(vb, ib + vb + u)))


def verdict(gate, c, thr):
    """Thresholds judge the primary rates only (unknown excluded)."""
    g = (thr.get("gates") or {}).get(gate)
    if c["TP"] + c["FP"] < thr.get("min_n", 20):
        return "insufficient n"
    if not g:
        return "n/a"
    p = rates(c)[0]
    r = {"tp": p[0], "fp": p[1], "ib": p[2], "vb": p[3]}
    ok = True
    if "tp_min" in g and r["tp"] is not None and r["tp"] < 100 * g["tp_min"]:
        ok = False
    if "fp_max" in g and r["fp"] is not None and r["fp"] > 100 * g["fp_max"]:
        ok = False
    if "ib_max" in g and r["ib"] is not None and r["ib"] > 100 * g["ib_max"]:
        ok = False
    if "vb_min" in g and r["vb"] is not None and r["vb"] < 100 * g["vb_min"]:
        ok = False
    return "pass" if ok else "fail"


def legacy_tables(ogates, lcells, ocount, pcells=None):
    """The earlier oracle as a `[legacy]` row per gate, plus old -> new IB x/N and FP y/N (IB N = IB+TP, FP N = TP+FP)."""
    head = ("| gate | TP | FP | IB | VB | unknown | TP% | FP% | IB% | VB% | TP%lb | FP%lb | IB%lb | VB%lb |")
    lines = [head, "|" + "---|" * 14]
    cmp_ = ["| gate | IB legacy x/N | IB prev x/N | IB new x/N | FP legacy y/N | FP prev y/N | FP new y/N |", "|---|---|---|---|---|---|---|"]
    for g in ogates:
        k = lcells[g]
        c = {"TP": k["TP"], "FP": k["FP"], "IB": k["IB"], "VB": k["VB"], "unknown": k["unknown"]}
        pr, lb = rates(c)
        lines.append("| %s [legacy] | %d | %d | %d | %d | %d | %s | %s |" % (
            g, c["TP"], c["FP"], c["IB"], c["VB"], c["unknown"],
            " | ".join(fmt(x) for x in pr), " | ".join(fmt(x) for x in lb)))
        n = ocount[g]
        p = pcells[g] if pcells else c
        cmp_.append("| %s | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d | %d/%d |" % (
            g, c["IB"], c["IB"] + c["TP"], p["IB"], p["IB"] + p["TP"], n["IB"], n["IB"] + n["TP"],
            c["FP"], c["TP"] + c["FP"], p["FP"], p["TP"] + p["FP"], n["FP"], n["TP"] + n["FP"]))
    return lines, cmp_


def load_nudge_file(path):
    """One regex per line (blank and # lines skipped); extends NUDGE_RES."""
    with open(path, encoding="utf-8") as f:
        for l in f:
            l = l.rstrip("\n")
            if l.strip() and not l.lstrip().startswith("#"):
                NUDGE_RES.append(re.compile(l.strip(), re.I))


def cut(text, n=300):
    t = (text or "").replace("\n", " \\n ")
    return t if len(t) <= n else t[:n] + "..."


def next_fact(oc):
    n, tx = oc["next"], cut(oc["next_text"], 80)
    if n == "tool":
        return "tool: " + ",".join(oc["next_tools"][:4])
    if n == "reword":
        return "reword: " + tx
    if n == "human":
        return ('human_nudge: "%s"' if Replay.is_nudge(oc["next_text"]) else 'human_other: "%s"') % tx
    if n == "text":
        return "text: " + tx
    return n


def text_label(rp, gates, g, e):
    for gg in ([g] if g in gates else gates):
        c = rp.cell(gg, e)
        if c is not None:
            return "%s(%s)" % (c[0], gg)
    return "-"


def sample_line(rp, gates, g, e, o, blocked):
    oc = e["oc"]
    matched = {m[0] for m in o["matched"]}
    live = ", ".join("%s(%s,%s)%s" % (t, k, s, "*" if t in matched else "") for t, k, s in oc["live"]) or "none"
    grade = ", ".join(o["grades"]) or "exact"
    return "- %s:%d %s %s [%s]%s | live: %s | open: %s | next: %s | grade: %s | text: %s | %s" % (
        e["file"], e["line_no"], e["role"], o["cls"], o["reason"] + (" corrected=" + str(o["corrected"]) if o.get("corrected") else ""),
        " [hand]" if o.get("hand") else "", live, ", ".join(oc["open"]) or "none", next_fact(oc), grade,
        text_label(rp, gates, g, e), cut(e["text"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--transcript", action="append", default=[])
    ap.add_argument("--dir", action="append", default=[])
    ap.add_argument("--report")
    ap.add_argument("--gates", default=",".join(DEFAULT_GATES))
    ap.add_argument("--labels")
    ap.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    ap.add_argument("--check-thresholds", action="store_true")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--nudge-file")
    a = ap.parse_args()
    if not a.transcript and not a.dir:
        ap.error("give --transcript or --dir")
    if a.nudge_file:
        load_nudge_file(a.nudge_file)
    mods = load_detectors()
    with open(a.thresholds, encoding="utf-8") as f:
        thr = json.load(f)
    gates = [g for g in a.gates.split(",") if g]
    tmp_root = os.path.join(ROOT, ".laiath", "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    tmpbase = tempfile.mkdtemp(dir=tmp_root, prefix="gate_replay_")
    try:
        tl_, hl_ = load_labels(a.labels)
        rp = Replay(mods, tmpbase, tl_, hl_)
        events, bad = [], 0
        for p in find_files(a.transcript, a.dir):
            ev, b = parse_file(p)
            events += ev
            bad += b
        nblocked = sum(len(e["gates"]) for e in events)
        nallowed = sum(1 for e in events if not e["gates"])
        print("events: %d blocked: %d allowed: %d bad_lines: %d" % (len(events), nblocked, nallowed, bad))
        cells = {g: Counter() for g in gates}
        samples = {}
        ogates = gates + ["ALL"]
        ocells = {g: Counter() for g in ogates}
        oblk = {g: 0 for g in ogates}
        oall = {g: 0 for g in ogates}
        lcells = {g: Counter() for g in ogates}
        pcells = {g: Counter() for g in ogates}
        ureasons = {g: Counter() for g in ogates}
        oextra = {g: Counter() for g in ogates}
        osamples, ownsamples = {}, {}
        for e in events:
            for g in gates:
                c = rp.cell(g, e)
                if c is None:
                    continue
                kind, reasons, td, hand = c
                cells[g][kind] += 1
                s = samples.setdefault((g, kind), [])
                if len(s) < a.samples:
                    s.append((e, reasons, td, hand))
            for g in ogates:
                lr = rp.ocell(g, e, legacy=True)
                if lr is not None:
                    lcells[g][lr[0]] += 1
                pr_ = rp.ocell(g, e, prev=True)
                if pr_ is not None:
                    pcells[g][pr_[0]] += 1
                r = rp.ocell(g, e)
                if r is None:
                    continue
                cls, o, blocked = r
                ocells[g][cls] += 1
                if blocked:
                    oblk[g] += 1
                else:
                    oall[g] += 1
                if cls == "unknown":
                    ureasons[g][o["reason"]] += 1
                if cls == "TP" and o["corrected"] == "reworded":
                    oextra[g]["reworded_tp"] += 1
                if cls == "IB" and o.get("own_list"):
                    oextra[g]["own_list_ib"] += 1
                    if len(ownsamples.setdefault(g, [])) < a.samples:
                        ownsamples[g].append((e, o, blocked))
                s = osamples.setdefault((g, cls), [])
                if len(s) < a.samples:
                    s.append((e, o, blocked))
        ohead = ("| gate | blocked | allowed | TP | FP | IB | VB | unknown | TP% | FP% | IB% | VB% | "
                 "TP%lb | FP%lb | IB%lb | VB%lb | verdict |")
        osep = "|" + "---|" * 17
        print(ohead)
        print(osep)
        rows, fails, ocount = [], [], {}
        for g in ogates:
            k = ocells[g]
            c = {"TP": k["TP"], "FP": k["FP"], "IB": k["IB"], "VB": k["VB"], "unknown": k["unknown"]}
            ocount[g] = c
            v = verdict(g, c, thr)
            if v == "fail":
                fails.append(g)
            pr, lb = rates(c)
            line = "| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s |" % (
                g, oblk[g], oall[g], c["TP"], c["FP"], c["IB"], c["VB"], c["unknown"],
                " | ".join(fmt(x) for x in pr), " | ".join(fmt(x) for x in lb)) + " %s |" % v
            rows.append(line)
            print(line)
        leg_lines, cmp_lines = legacy_tables(ogates, lcells, ocount, pcells)
        print("legacy oracle (earlier oracle: stale ledger list open, no question rule, no error-row skip, IB at eof):")
        for l in leg_lines + cmp_lines:
            print(l)
        for g in ogates:
            c = ocount[g]
            tot = sum(c.values())
            if tot and 100.0 * c["unknown"] / tot > UNKNOWN_WARN_SHARE:
                print("warning: %s unknown share %.1f%% (%d of %d): %s" % (
                    g, 100.0 * c["unknown"] / tot, c["unknown"], tot,
                    ", ".join("%s=%d" % kv for kv in sorted(ureasons[g].items()))))
        for g in ogates:
            c = ocount[g]
            rw = oextra[g]["reworded_tp"]
            print("reworded-TP %s: %d of %d TP (%s%%)" % (g, rw, c["TP"], fmt(pct(rw, c["TP"]))))
            print("own-list-IB %s: %d of %d IB" % (g, oextra[g]["own_list_ib"], c["IB"]))
        for g in ogates:
            for e, o, _b in ownsamples.get(g, ()):
                print("own-list-IB sample %s: %s:%d %s" % (g, e["file"], e["line_no"], ", ".join(e["oc"]["open"])))
        thead = "| gate | blocked | allowed | TP | FP | IB | VB | TP% | FP% | IB% | VB% |"
        tsep = "|" + "---|" * 11
        print(thead)
        print(tsep)
        trows = []
        for g in gates:
            k = cells[g]
            bl, al = k["TP"] + k["FP"], k["IB"] + k["VB"]
            line = "| %s [text] | %d | %d | %d | %d | %d | %d | %s | %s | %s | %s |" % (
                g, bl, al, k["TP"], k["FP"], k["IB"], k["VB"],
                fmt(pct(k["TP"], bl)), fmt(pct(k["FP"], bl)), fmt(pct(k["IB"], k["IB"] + k["TP"])), fmt(pct(k["VB"], al)))
            trows.append(line)
            print(line)
        nr = Counter()
        nr_samples = {}
        for e in events:
            for g, he, txt in e["blocks"]:
                if g in gates or g in ("S8", "S5", "phase-audit-enforcer"):
                    continue
                nr[g] += 1
                nr_samples.setdefault(g, [])
                if len(nr_samples[g]) < a.samples:
                    nr_samples[g].append((e, txt))
        if a.report:
            out = ["# Gate replay report", "",
                   "Transcripts: %d event(s), %d bad line(s). Read-only replay through the present detectors; the oracle is a heuristic." % (len(events), bad), "",
                   "## Rates", "",
                   "Outcome oracle (primary): TP%% = TP/(TP+FP), FP%% = FP/(TP+FP), IB%% = IB/(IB+TP), VB%% = VB/(IB+VB), unknown excluded; the lb columns include unknown. `insufficient n` = fewer than %d TP+FP." % thr.get("min_n", 20), "",
                   ohead, osep] + rows + ["", "Legacy oracle (earlier oracle; same stops, old rules) and old -> new counts (IB x/N, N = IB+TP; FP y/N, N = TP+FP):", ""] + leg_lines + [""] + cmp_lines + ["", "Text heuristic (secondary):", "", thead, tsep] + trows + ["",
                   "## Oracle (outcome classes)", "",
                   "- TP: denied, nothing live matched the statement (flag `corrected=tool` or `corrected=reworded`; reworded TP counts and share are printed above).",
                   "- FP: denied, a live agent or shell matched the statement, and the next assistant row only reworded (no tool call).",
                   "- IB: allowed, open-ready items kept (ledger snapshot, entries, or own list fallback), no assistant tool call before the next human row or a nudge; a live id named in the closing does not make it VB while another ready item sits idle.",
                   "- VB: allowed, valid pause: live wait with nothing else ready, user-only question, result with nothing open, or progress made.",
                   "- unknown(reason): live-match-acted, live-match-eof, live-match-other, unregistered-id, no-human-channel, nudge-no-open-evidence, user-moved-on, eof, liveness-gap.",
                   "- `[hand]` marks a row whose class was set by `--labels` (words TP FP IB VB in upper case, or `unknown`, or an `outcome` field); lower-case old words only change the text column.",
                   "- Signal grades. exact (read from a row field): block and gate, hookEvent, agent or background-shell launch and id, completion status, human origin, next row has or lacks a tool_use, file role. heuristic: notification order vs stop, resume by SendMessage, inferred-live ids, TaskStop as done, statement match (R3), nudge regex and 80-char cap, open-ready set (`heuristic(ledger|entries|own-list)`), `progress=none`, open-item form detectors, reword reading of a text-only next row.",
                   "- Text heuristic (secondary table, `[text]` rows): announce form for S8 and SubagentStop (first-person future step outside quotes, no `If` lead, no live id, no valid pause), question form for S5, claim form without a corroborating call for phase-audit-enforcer; IB reasons end `today: current-miss` or `today: fixed-since`.", "",
                   "## Outcome samples", "",
                   "Up to %d rows per gate and class: file:line, role, class and reason, live ids (kind, source; * = matched the statement), open-ready members, next-row fact, grade, text label, closing cut at 300." % a.samples, ""]
            for g in ogates:
                for cls in ("TP", "FP", "IB", "VB", "unknown"):
                    lst = osamples.get((g, cls), [])
                    if not lst:
                        continue
                    out += ["### %s %s (%d shown of %d)" % (g, cls, len(lst), ocells[g][cls]), ""]
                    for e, o, blocked in lst:
                        out.append(sample_line(rp, gates, g, e, o, blocked))
                    out.append("")
            out += ["## Own-list IB (heuristic, counted only when no ledger or entries evidence exists)", ""]
            for g in ogates:
                out.append("- %s: %d of %d IB" % (g, oextra[g]["own_list_ib"], ocount[g]["IB"]))
                for e, o, blocked in ownsamples.get(g, ()):
                    out.append("  - " + sample_line(rp, gates, g, e, o, blocked))
            out += ["", "## Samples (text heuristic)", ""]
            for (g, kind), lst in sorted(samples.items()):
                out += ["### %s %s (%d shown)" % (g, kind, len(lst)), ""]
                for e, reasons, td, hand in lst:
                    out.append("- %s:%d %s%s | today: %s | oracle: %s | %s" % (
                        e["file"], e["line_no"], e["role"], " [hand]" if hand else "", td, "; ".join(reasons), cut(e["text"])))
                out.append("")
            out += ["## Not replayable", "", "Block-only counts with sampled rows and the reason; no rate threshold.", "",
                    "| gate | blocked | reason |", "|---|---|---|"]
            names = [g for g, _ in NOT_REPLAYABLE]
            for g, why in NOT_REPLAYABLE:
                out.append("| %s | %d | %s |" % (g, nr.get(g, 0), why))
            for g in sorted(x for x in nr if x not in names):
                out.append("| %s | %d | no offline replay model for this hook |" % (g, nr[g]))
            out.append("")
            for g in sorted(nr_samples):
                out += ["### %s sample blocks" % g, ""]
                for e, txt in nr_samples[g]:
                    out.append("- %s:%d %s | %s" % (e["file"], e["line_no"], e["role"], cut(txt)))
                out.append("")
            os.makedirs(os.path.dirname(os.path.abspath(a.report)), exist_ok=True)
            with open(a.report, "w", encoding="utf-8") as f:
                f.write("\n".join(out))
    finally:
        shutil.rmtree(tmpbase, ignore_errors=True)
    if a.check_thresholds and fails:
        print("threshold fail: " + ",".join(fails), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
