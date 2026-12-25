# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure helpers for the upward live-work hold: message classification and the live background set of a subagent.

Stdlib plus `_option_pipeline` (imports `entry_live`, the launch/notification regexes and `_result_text`; `live_work` here is the
transcript scan of the live set, stricter than `_option_pipeline.live_work`: see its docstring). No I/O besides the
small meta-file reads of `read_meta`. Every function is total: a value it cannot read contributes nothing (fail-open per signal).
"""

import datetime
import json
import os
import re

AUDIT_TYPES = ("claim-audit-dispatcher", "claim-reviewer")
SEND_TARGET_FIELDS = ("to", "target", "recipient")
MAIN_NAMES = ("main", "team-lead", "user")
T5_DEFAULT = 1800
_ID = re.compile(r"[A-Za-z0-9_-]{1,120}")
_SUB_TRANSCRIPT = re.compile(r"^(.*)/subagents/agent-[A-Za-z0-9_-]+\.jsonl$")
_HERE = os.path.dirname(os.path.abspath(__file__))


def target_of(ti):
    ti = ti if isinstance(ti, dict) else {}
    return next((ti[f] for f in SEND_TARGET_FIELDS if isinstance(ti.get(f), str) and ti[f].strip()), None)


def ident(to):
    t = to.strip()
    return t[len("agent-"):] if t.startswith("agent-") else t


def is_main_name(to):
    return to.strip().lower() in MAIN_NAMES


def subagents_dir(tp):
    """The session's `subagents/` directory from a transcript path (main's or a subagent's own), else None."""
    if not isinstance(tp, str) or not tp.strip():
        return None
    norm = tp.replace("\\", "/")
    m = _SUB_TRANSCRIPT.match(norm)
    if m:
        return m.group(1) + "/subagents"
    if norm.endswith(".jsonl"):
        return norm[:-len(".jsonl")] + "/subagents"
    return None


def read_meta(sdir, aid):
    if not sdir or not _ID.fullmatch(aid or ""):
        return None
    try:
        with open(os.path.join(sdir, "agent-%s.meta.json" % aid), encoding="utf-8", errors="replace") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except Exception:
        return None


def dispatcher_of(sdir, aid):
    """`"main"`, a parent agent id, or None when unknown."""
    meta = read_meta(sdir, aid)
    if meta is None:
        return None
    parent = meta.get("parentAgentId")
    if isinstance(parent, str) and parent.strip():
        return parent.strip()
    if meta.get("spawnDepth") == 1:
        return "main"
    return None


def classify(payload):
    """`downward` (target is a direct child of the sender), `upward` (target is the sender's dispatcher or main, or a hand-back with
    no recipient), `other` (sibling, grandparent, grandchild) or `unknown` (not a subagent, or no meta to judge by)."""
    try:
        import _sidechain
        is_sub, aid, _t, tp = _sidechain.resolve_sidechain(payload)
        if not is_sub or not aid:
            return "unknown"
        ti = payload.get("tool_input")
        to = target_of(ti)
        sdir = subagents_dir(tp or payload.get("transcript_path")) or subagents_dir(payload.get("transcript_path"))
        parent = dispatcher_of(sdir, aid)
        if to is None:
            return "upward" if payload.get("tool_name") == "SubagentHandback" else "unknown"
        if parent is None:
            return "unknown"
        if (is_main_name(to) and parent == "main") or ident(to) == parent:
            return "upward"
        tmeta = read_meta(sdir, ident(to))
        if tmeta is not None and tmeta.get("parentAgentId") == aid:
            return "downward"
        return "other"
    except Exception:
        return "unknown"


def _bg_ids(payload_bg):
    ids = []
    for i, e in enumerate(payload_bg or ()):
        try:
            from _option_pipeline import entry_live
            if not entry_live(e):
                continue
        except Exception:
            continue
        got = None
        if isinstance(e, dict):
            got = next((e[k] for k in ("id", "task_id", "agent_id", "agentId") if isinstance(e.get(k), str) and e[k]), None)
        ids.append(got or "bg#%d" % i)
    return ids


def _payload_audit_ids(payload_bg):
    """Ids of payload entries whose own type field names an audit type (no meta needed)."""
    out = set()
    for e in payload_bg or ():
        if not isinstance(e, dict):
            continue
        if not any(e.get(k) in AUDIT_TYPES for k in ("agent_type", "subagent_type", "agentType", "type")):
            continue
        got = next((e[k] for k in ("id", "task_id", "agent_id", "agentId") if isinstance(e.get(k), str) and e[k]), None)
        if got:
            out.add(got)
    return out


def _audit_launch_ids(entries):
    """Ids of background agents the transcript shows launched with an audit `subagent_type` (a Agent/Task tool_use whose launch
    result names the id). Needs no meta file and no delivered SubagentHandback: a finished dispatcher never holds a stop. Total."""
    tuids, ids = set(), set()
    try:
        from _option_pipeline import _BG_AGENT_LAUNCH_RE, _result_text
    except Exception:
        return ids
    for e in entries or ():
        msg = e.get("message") if isinstance(e, dict) else None
        c = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(c, list):
            continue
        for b in c:
            if not isinstance(b, dict):
                continue
            inp = b.get("input")
            if b.get("type") == "tool_use" and b.get("name") in ("Agent", "Task") and isinstance(inp, dict) \
                    and inp.get("subagent_type") in AUDIT_TYPES and isinstance(b.get("id"), str):
                tuids.add(b["id"])
            elif b.get("type") == "tool_result" and b.get("tool_use_id") in tuids:
                m = _BG_AGENT_LAUNCH_RE.search(_result_text(b))
                if m:
                    ids.add(m.group(1))
    return ids


def _notification_texts(e):
    """Text blocks of one transcript record that can carry a `<task-notification>`: a user record's string or text blocks, and a
    platform `attachment/queued_command` prompt (a notification delivered while the agent ran arrives only in that form)."""
    if e.get("type") == "attachment":
        a = e.get("attachment")
        p = a.get("prompt") if isinstance(a, dict) and a.get("type") == "queued_command" else None
        if isinstance(p, str):
            return [p]
        if isinstance(p, list):
            return [b["text"] for b in p if isinstance(b, dict) and isinstance(b.get("text"), str)]
        return []
    return []


_SHELL_LINE_RE = re.compile(r"(?m)^Command did not complete within its \d+s timeout and was moved to the background \(ID:\s*([\w-]+)\)\.?(?:[ \t]*Output is being written to:[^\n]*)?(?:\n(?:Session cwd remains|Shell cwd was reset)[^\n]*)*\s*\Z")
# The current harness wording for a command it moved to the background: the last line of the output (only the cwd lines may follow).
_MOVED_LINE_RE = re.compile(r"(?m)^Command was moved to the background \(ID:\s*([\w-]+)\) after running for \d+s\.[^\n]*(?:\n(?:Session cwd remains|Shell cwd was reset)[^\n]*)*\s*\Z")


def _launch_ids_in(result_text, moved_line=False):
    """Ids a launch `tool_result` text names. An agent launch counts at the start of the text; the Bash tool's own timeout-move line counts at the start of ANY line when it is the LAST line of the text (the harness appends it; a quoted line followed by more text is no launch):
    it appends its `Command did not complete within its Ns timeout and was moved to the background (ID: x)` line to the output the command
    had printed so far (the start-anchored match missed it, so a moved shell read as no child and the author hold judged the report). Every other
    shell phrase stays start-anchored, and a phrase quoted inside a line (a grep hit, a source line) still counts for nothing.
    `moved_line` (default False) also reads the current `Command was moved to the background (ID: x) after running for Ns.` wording when it is the last
    line of the text. Only the callers that let a stop pass on a live id opt in; a gate that holds or denies on a live id keeps the default, so the new wording opens no new hold. Total."""
    try:
        rt = (result_text or "").lstrip()
        from _option_pipeline import _BG_AGENT_LAUNCH_RE, _BG_SHELL_LAUNCH_RE
        out = []
        for rx in (_BG_AGENT_LAUNCH_RE, _BG_SHELL_LAUNCH_RE):
            m = rx.match(rt)
            if m:
                out.append(m.group(1))
        out.extend(x.group(1) for x in _SHELL_LINE_RE.finditer(rt))
        if moved_line:
            out.extend(x.group(1) for x in _MOVED_LINE_RE.finditer(rt) if x.group(1) not in out)
        return out
    except Exception:
        return []


def live_work(entries, moved_line=False):
    """Ids of background agents or shells launched in `entries` and not closed by a `<task-notification>` (status != 'running').
    Differs from `_option_pipeline.live_work` in two ways (verify-u1c-live-set: 93 of 93 matched `upward_background_live` denies were
    false positives): a `queued_command` attachment closes an id, and a launch phrase counts only when the `tool_result` text STARTS with
    it (a real launch result does; a Read or Bash result that merely shows a test fixture or source line holding the phrase does not).
    Total: an unreadable record contributes nothing."""
    try:
        from _option_pipeline import (_BG_AGENT_LAUNCH_RE, _BG_SHELL_LAUNCH_RE, _TASK_NOTIF_RE, _TASK_ID_RE, _TASK_STATUS_RE,
                                      _result_text)
    except Exception:
        return []
    live = {}
    for e in entries or ():
        if not isinstance(e, dict):
            continue
        texts = _notification_texts(e)
        if e.get("type") == "user":
            msg = e.get("message")
            c = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        for lid in _launch_ids_in(_result_text(b), moved_line=moved_line):
                            live[lid] = True
                    elif b.get("type") == "text" and isinstance(b.get("text"), str):
                        texts.append(b["text"])
        for txt in texts:
            if "<task-notification" not in txt:
                continue
            for nm in _TASK_NOTIF_RE.finditer(txt):
                blk = nm.group(0)
                idm = _TASK_ID_RE.search(blk)
                stm = _TASK_STATUS_RE.search(blk)
                if idm and stm and stm.group(1).strip().lower() != "running":
                    live.pop(idm.group(1), None)
    return list(live)


def _notified_closed(entries):
    """`{id: epoch}` of the latest non-running `<task-notification>` of `entries` per id (the closing half of `live_work`, launches
    ignored); an entry with no readable timestamp counts as infinitely late. Total."""
    out = {}
    try:
        from _option_pipeline import _TASK_NOTIF_RE, _TASK_ID_RE, _TASK_STATUS_RE
        for e in entries or ():
            if not isinstance(e, dict):
                continue
            ets = _epoch(e.get("timestamp"))
            ets = float("inf") if ets is None else ets
            texts = _notification_texts(e)
            if e.get("type") == "user":
                msg = e.get("message")
                c = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(c, str):
                    texts.append(c)
                elif isinstance(c, list):
                    texts.extend(b["text"] for b in c if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
            for txt in texts:
                if "<task-notification" not in txt:
                    continue
                for nm in _TASK_NOTIF_RE.finditer(txt):
                    blk = nm.group(0)
                    idm, stm = _TASK_ID_RE.search(blk), _TASK_STATUS_RE.search(blk)
                    if idm and stm and stm.group(1).strip().lower() != "running":
                        out[idm.group(1)] = max(ets, out.get(idm.group(1), ets))
    except Exception:
        pass
    return out


def _launched_ids(entries, moved_line=False):
    """Every id a launch `tool_result` of `entries` names (background agent or shell), closed or not. Total."""
    out = set()
    try:
        from _option_pipeline import _BG_AGENT_LAUNCH_RE, _BG_SHELL_LAUNCH_RE, _result_text
        for e in entries or ():
            msg = e.get("message") if isinstance(e, dict) else None
            c = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(c, list):
                continue
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    out.update(_launch_ids_in(_result_text(b), moved_line=moved_line))
    except Exception:
        pass
    return out


_OUT_PATH_RE = re.compile(r"Output is being written to:\s*(\S+?)\.?(?=\s|$)")
_EXIT_MARK_RE = re.compile(r"\[exited with code -?\d+\]\s*\Z")
_EXIT_TAIL_BYTES = 4096


def _shell_output_paths(entries):
    """Map shell task id -> its output file path, from a launch `tool_result` that names both ("... with ID: x. Output is being written to: <path>"). Total."""
    out = {}
    try:
        from _option_pipeline import _BG_SHELL_LAUNCH_RE, _result_text
        for e in entries or ():
            msg = e.get("message") if isinstance(e, dict) else None
            c = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(c, list):
                continue
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    t = (_result_text(b) or "").lstrip()
                    m, pm = _BG_SHELL_LAUNCH_RE.search(t), _OUT_PATH_RE.search(t)
                    if m and pm:
                        out[m.group(1)] = pm.group(1)
    except Exception:
        pass
    return out


def shell_out_from_transcript(paths, rid):
    """Output file path of shell task `rid`, read from the launch `tool_result` in the tail (last 512 KiB) of the first readable transcript
    of `paths`; None when absent or on any error. Total."""
    try:
        for p in paths or ():
            if not isinstance(p, str) or not os.path.isfile(p):
                continue
            with open(p, "rb") as f:
                f.seek(0, os.SEEK_END)
                n = f.tell()
                start = max(0, n - 524288)
                f.seek(start)
                text = f.read().decode("utf-8", "replace")
            lines = text.split("\n")
            if start > 0:
                lines = lines[1:]
            entries = []
            for ln in lines:
                try:
                    entries.append(json.loads(ln))
                except Exception:
                    continue
            got = _shell_output_paths(entries).get(rid)
            if got:
                return got
    except Exception:
        pass
    return None


def shell_task_exited(path):
    """True when the shell task output file at `path` ends with the harness exit marker `[exited with code N]` (the real task state: the
    platform appends it when the process ended, whether or not a completion notification reached this transcript). Only a readable file whose
    last non-blank text is that marker counts; a missing, unreadable or still-growing file is not exited (a running task keeps holding). Total."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            n = f.tell()
            f.seek(max(0, n - _EXIT_TAIL_BYTES))
            tail = f.read().decode("utf-8", "replace")
        return bool(_EXIT_MARK_RE.search(tail))
    except Exception:
        return False


def stop_live_ids(payload, now=None):
    """Ids of live non-audit children or background tasks of the stopping subagent of a SubagentStop `payload`, bounded by `T5_bg_hold_s`.
    `[]` when none, when the launch time is unknown, when the bound is spent, or on any error (fail-open). Shared by the SubagentStop
    gates that block on report content (ralph-loop, implement-tests-gate, debug-capture-gate, claim-author-register-gate): a report
    judged while a child still runs is premature, so those gates let the stop pass to the hold hooks instead of blocking on it."""
    try:
        import time as _t
        tp = payload.get("agent_transcript_path") if isinstance(payload, dict) else None
        if not isinstance(tp, str) or not tp or not os.path.isfile(tp):
            return []
        sdir = os.path.dirname(tp) if os.path.basename(tp).startswith("agent-") else None
        from _option_pipeline import read_tail
        entries = read_tail(tp)[0]
        bg = payload.get("background_tasks")
        bg = bg if isinstance(bg, list) else []
        own = payload.get("agent_id") if isinstance(payload.get("agent_id"), str) else None
        # these gates let a stop pass on a live id, so they read the current moved-command wording too (the hold readers keep the default)
        ids = live_children(entries, bg, {}, sdir, own, moved_line=True)
        ids = live_children(entries, bg, {i: read_meta(sdir, i) for i in ids}, sdir, own, moved_line=True)
        if not ids:
            return []
        ts = launch_ts(entries, ids)
        if ts is None:
            ts = launch_ts(entries, ids, loose=True)
        if ts is None or bound_left(ts, _t.time() if now is None else now) <= 0:
            return []
        return list(ids)
    except Exception:
        return []


def live_children(entries, payload_bg, meta_by_id, sdir=None, own_id=None, moved_line=False, reg=None):
    """Ids of live non-audit background children: the Stop-payload `background_tasks` union the transcript-derived `live_work`.
    `meta_by_id` maps an id to its meta dict (or None); a type in `AUDIT_TYPES` excludes the id, an unknown type counts live.
    `reg`: `_run_registry.live_rows` result, see C6. A payload entry typed as an audit type is excluded, and with `sdir` an id whose `agent-<id>.jsonl` holds a delivered
    hand-back is finished (unreadable = still live). `own_id` (the caller's own agent id) is never its own child."""
    ids = list(_bg_ids(payload_bg))
    if own_id:
        # The Stop payload also lists sibling agents' tasks; keep an id only when this transcript launched it
        # or its meta `parentAgentId` is `own_id`.
        mine = _launched_ids(entries, moved_line=moved_line)
        keep = []
        for i in ids:
            m = (meta_by_id or {}).get(i)
            if m is None:
                m = read_meta(sdir, i)
            if i in mine or (isinstance(m, dict) and m.get("parentAgentId") == own_id):
                keep.append(i)
        ids = keep
    audit_ids = _payload_audit_ids(payload_bg) | _audit_launch_ids(entries)
    try:
        for i in live_work(entries, moved_line=moved_line):
            if i not in ids:
                ids.append(i)
    except Exception:
        pass
    if reg:
        # a registry id whose launch is not in the tail and that no tail notification closed, or whose registry row is newer than the
        # tail's closing notification (a resume restarts the run); ids launched in the tail and not closed keep the transcript answer
        try:
            in_tail, closed = _launched_ids(entries, moved_line=moved_line), _notified_closed(entries)
            def _newer(i):
                ts = reg[i].get("ts")
                return i in closed and closed[i] < (ts if isinstance(ts, (int, float)) else 0)
            ids.extend(i for i in reg if i not in ids and (_newer(i) or (i not in closed and i not in in_tail)))
        except Exception:
            pass
    out = []
    shell_paths = _shell_output_paths(entries) if ids else {}
    for i in ids:
        if own_id and i == own_id:
            continue
        if i in shell_paths and shell_task_exited(shell_paths[i]):
            continue                    # the task ended (exit marker in its output), even though no closing notification reached this transcript
        meta = (meta_by_id or {}).get(i)
        if isinstance(meta, dict) and meta.get("agentType") in AUDIT_TYPES:
            continue
        if i in audit_ids:
            continue
        if sdir and _ID.fullmatch(i) and _handback_delivered(os.path.join(sdir, "agent-%s.jsonl" % i)):
            continue
        out.append(i)
    return out


def _epoch(ts):
    try:
        return datetime.datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def launch_ts(entries, ids, loose=False):
    """Oldest record timestamp (epoch seconds) of the transcript record that names one of `ids` in a launch result, else None.
    `loose`: any user record whose message names an id counts (no launch phrase)."""
    best = None
    want = set(ids or ())
    for e in entries or ():
        if not isinstance(e, dict) or e.get("type") != "user":
            continue
        ts = _epoch(e.get("timestamp"))
        if ts is None:
            continue
        try:
            blob = json.dumps(e.get("message"))
        except Exception:
            continue
        if (loose or "Async agent launched" in blob or "running in background" in blob) and any(i in blob for i in want):
            best = ts if best is None else min(best, ts)
    return best


def t5():
    try:
        with open(os.path.join(_HERE, "claim_schema.json"), encoding="utf-8") as f:
            v = json.load(f)["constants"]["T5_bg_hold_s"]
        return v if isinstance(v, (int, float)) and v > 0 else T5_DEFAULT
    except Exception:
        return T5_DEFAULT


def bound_left(oldest_launch_ts, now, bound=None):
    """Seconds left of the wall bound `T5_bg_hold_s`, floor 0; an unknown launch time leaves the whole bound."""
    b = t5() if bound is None else bound
    if oldest_launch_ts is None:
        return b
    return max(0, b - (now - oldest_launch_ts))


# ---- Dispatcher liveness: is a claim-audit-dispatcher still running for a claim -------------------------------------------
DEFAULTS_E72 = {"T_bind_s": 60, "T6_dispatcher_wall_s": 1320, "T6_idle_s": 600}


def const_e72(name):
    """Dispatcher-liveness bound from `claim_schema.json` `constants`, else its default (a wall clock in seconds, never a count)."""
    try:
        with open(os.path.join(_HERE, "claim_schema.json"), encoding="utf-8") as f:
            v = json.load(f)["constants"][name]
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else DEFAULTS_E72[name]
    except Exception:
        return DEFAULTS_E72[name]


def _file_mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return None


def _handback_delivered(path):
    try:
        import _handback
        return _handback.delivery(path, strict=False)["state"] == "delivered"
    except Exception:
        return False


def dispatcher_live(claim_id, now, items=None, caller_entries=None, payload_bg=None, sdir=None, mtime=None, delivered=None,
                    t_bind=None, t6_wall=None, t6_idle=None):
    """`(live, dead)` for claim `claim_id` whose `dispatches:` list is `items` (dicts `{tool_use_id, at, dispatcher_agent_id, caller}`).
    `live` is True when an item shows a dispatcher still running. `dead` lists `(agent id, idle seconds, bound seconds)` of the bound items
    presumed dead by a bound (empty when `live`, and for an item that ended by a signal: it needs no extra text).
    Unbound item (`dispatcher_agent_id` null): live for `t_bind` after `at`. Bound item: ended when the Stop payload's running list is non-empty
    and lacks the id, or (no such list) the caller transcript shows the id launched with a closing task-notification, or the dispatcher
    transcript holds a delivered hand-back; else live while `now - at < t6_wall` and the dispatcher transcript was written less than `t6_idle` ago.
    Total: a value it cannot read counts as not live (the existing policy then applies). `mtime`/`delivered` are injectable (path -> value)."""
    t_bind = const_e72("T_bind_s") if t_bind is None else t_bind
    t6_wall = const_e72("T6_dispatcher_wall_s") if t6_wall is None else t6_wall
    t6_idle = const_e72("T6_idle_s") if t6_idle is None else t6_idle
    mtime = _file_mtime if mtime is None else mtime
    delivered = _handback_delivered if delivered is None else delivered
    dead = []
    for it in items or ():
        try:
            if not isinstance(it, dict):
                continue
            at = _epoch(it.get("at"))
            if at is None:
                continue
            aid = it.get("dispatcher_agent_id")
            if not (isinstance(aid, str) and aid.strip()):
                if now - at < t_bind:
                    return True, []
                continue
            aid = aid.strip()
            running = [x for x in (_bg_ids(payload_bg) if payload_bg else [])]
            if running:
                if aid in running:
                    return True, []
                continue
            if launch_ts(caller_entries, [aid]) is not None:
                try:
                    if aid not in live_work(caller_entries):
                        continue                    # launched and closed by a task-notification
                except Exception:
                    pass
            path = os.path.join(sdir, "agent-%s.jsonl" % aid) if sdir and _ID.fullmatch(aid) else None
            if path and delivered(path):
                continue
            seen = mtime(path) if path else None
            last = max(at, seen) if seen is not None else at
            idle = now - last
            if now - at >= t6_wall:
                dead.append((aid, int(max(idle, 0)), int(t6_wall)))
            elif idle >= t6_idle:
                dead.append((aid, int(idle), int(t6_idle)))
            else:
                return True, []
        except Exception:
            continue
    return False, dead
