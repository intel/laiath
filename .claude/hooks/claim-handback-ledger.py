#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""UserPromptSubmit and PostToolUse(Agent) hook: hand-back claim ledger annotation (registered in `.claude/settings.json`).

Main learns what a subagent's claims actually hold from the fold, never from the agent's prose alone:
  - UserPromptSubmit: on an agent-message prompt (`Another Claude session sent a message:` then `<agent-message from="<id>">`, or a
    prompt that starts with `<agent-message from="` and has no such first line: the form a build delivers),
    resolves the sender's type from `<ledger dir>/agent-types.<session>.json` and annotates `additionalContext` (cap 8,500 chars).
  - UserPromptSubmit: on a completed-agent `<task-notification>` prompt (a build whose Agent tool always returns `Async agent launched`
    delivers each result this way): the agent id is its `<task-id>`, the text its `<result>`, the sender type comes from
    the same map; a `<task-id>` with no map entry (a background shell) or a status other than `completed` is not annotated and
    records its own `cause`; same cap and same `_annotate` path.
  - PostToolUse(Agent): when `tool_response.status == "async_launched"`, writes `{agent_id: subagent_type}` into
    `<ledger dir>/agent-types.<session>.json` via `_safe_io` atomic replace (at most 200 entries) and emits nothing;
    when `tool_response.status == "completed"`, annotates `additionalContext` (cap 4,000 chars, never `updatedToolOutput`).

Output has two independent sections:
  - Section A: dispatcher ledger table (`table()`, `mismatches()`) for senders that own `reviewer_launched` rows.
  - Section B: per-owner claim summary (`_claim_render.handback_lines`) for every sender whose type is in `author_agents`
    or that owns a `declared` row (or author hold/needs-main), with `[NO CLAIM]` for an author type with zero rows;
    senders in `audit_agents` (`claim-reviewer`, `claim-audit-dispatcher`) receive Section A only.

Writes `<ledger dir>/agent-types.<session>.json` (on `async_launched`) and one telemetry event `claim.handback_annotated`
via `_hook_errors.append_event` per qualifying firing only (an agent-message prompt, a `<task-notification>` prompt or a `PostToolUse(Agent)`), never per
ordinary prompt. Never blocks; its one claim-ledger write is the `dispatcher_bound` row of a bound dispatcher launch. Stdlib only. Fails open: any exception prints nothing.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FROM_RE = re.compile(r'<agent-message\s+from="([A-Za-z0-9_-]{1,120})"')
NOTIF_HEAD = "<task-notification"
TASK_ID_RE = re.compile(r"<task-id>\s*([A-Za-z0-9_-]{1,120})\s*</task-id>")
TASK_STATUS_RE = re.compile(r"<status>\s*([^<]{0,40}?)\s*</status>")
TASK_RESULT_RE = re.compile(r"<result>(.*?)</result>", re.S)
HEAD = "Another Claude session sent a message:"
MSG_HEAD = '<agent-message from="'        # the form a build delivers with no `HEAD` line (a live session delivered every agent message this way)
UNDECIDED = ("REGISTERED", "PENDING")      # the states in which the claim's seats may still answer: shown INTERIM
ROWS_MAX = 20
LABEL_MAX_CHARS = 60
LABEL_MATCH_MIN = 16                      # a label shorter than this is too generic to identify a claim in a hand-back line


def _cell(x, n):
    return " ".join(str(x if x is not None else "").split()).replace("|", "/")[:n]


PASS_WORDS = ("PASS", "CONFIRM", "CONFIRMED")
FAIL_WORDS = ("FAIL", "REFUTE", "REFUTED")


def mismatches(fold, ids, text):
    """Flag lines for a hand-back verdict the ledger does not hold (I-02): a line of `text` that names a claim id of `ids`
    and a decided verdict word (PASS or CONFIRM, FAIL or REFUTE) while the claim's ledger state is not that decision. A claim is named by its id or, in a table
    row without ids, by its label (at least `LABEL_MATCH_MIN` characters).
    Pure; the ledger table wins over the hand-back text."""
    out = []
    for line in str(text or "").splitlines():
        words = set(re.findall(r"[A-Za-z]+", line.upper()))
        for cid in ids:
            c = fold.claims.get(cid)
            if c is None:
                continue
            by_id = re.search(r"(?<![A-Za-z0-9_-])" + re.escape(cid) + r"(?![A-Za-z0-9_-])", line)
            label = " ".join(str(c.label or "").split()).lower()
            by_label = len(label) >= LABEL_MATCH_MIN and label in " ".join(line.split()).lower()      # a table row that names the claim by its label, no id
            if not (by_id or by_label):
                continue
            for want, ws in (("PASS", PASS_WORDS), ("FAIL", FAIL_WORDS)):
                hit = sorted(words & set(ws))
                if hit and c.state != want:
                    out.append(f"MISMATCH: the hand-back reports {hit[0]} for claim {_cell(cid, 80)}, the ledger state is "
                               f"{_cell(c.state, 20)}; the ledger table above is authoritative.")
    return list(dict.fromkeys(out))


ATTENTION_STATES = ("REGISTERED", "PENDING", "UNRESOLVED", "FAIL", "AWAITING_MAIN", "ORPHANED")


def table(rows, fold, owner, agent, text=""):
    """The context text for hand-back sender `owner`, or "" when it launched no reviewer in this ledger and its text contradicts no claim of another owner. Pure."""
    import _claim_fold as F
    ids = []
    for r in F.usable_rows(rows):
        cid = r.get("claim_id")
        if r.get("kind") == "reviewer_launched" and r.get("owner") == owner and isinstance(cid, str) and cid not in ids:
            ids.append(cid)
    if not ids:
        # CF:498: a sender that launched no reviewer owns no table, but its text may still contradict the ledger on a claim of another owner:
        # only the MISMATCH lines print (its own claims are the section B check of `_annotate`).
        mm0 = mismatches(fold, [cid for cid, c in fold.claims.items() if c.owner != owner], text)
        if not mm0:
            return ""
        return "\n".join([f"[claim-handback-ledger] Claim ledger check of the hand-back of agent {agent} (built from the ledger, not from the hand-back text):"] + mm0)
    # R2/R3 (SID-009 M1): the table is a state report; when every claim is PASS (or closed otherwise) nothing needs attention.
    # I-02: the ledger wins over the hand-back text, so a mismatch also prints the table.
    mm = mismatches(fold, ids, text)
    if not mm and all(fold.claims.get(cid) is not None and fold.claims[cid].state not in ATTENTION_STATES for cid in ids):
        return ""
    lines = [f"[claim-handback-ledger] Claim ledger state of the {len(ids)} claim(s) agent {agent} launched reviewers for "
             "(built from the ledger, not from the hand-back text; INTERIM = not decided yet, seats still pending):",
             "| claim | label | state | verdict |", "| :-- | :-- | :-- | :-- |"]
    for cid in ids[:ROWS_MAX]:
        c = fold.claims.get(cid)
        if c is None:
            lines.append(f"| {_cell(cid, 80)} | | unknown | |")
            continue
        if c.state not in UNDECIDED:
            verdict = c.state
        else:
            answered = sum(1 for (rnd, _s), v in c.seats.items() if rnd == c.round and v != "NOSEAT")
            launched = len(c.launchers.get(c.round, []))
            verdict = f"INTERIM: {answered} of {launched} seats answered in round {c.round}"
        lines.append(f"| {_cell(cid, 80)} | {_cell(c.label, LABEL_MAX_CHARS)} | {_cell(c.state, 20)} | {verdict} |")
    if len(ids) > ROWS_MAX:
        lines.append(f"({len(ids) - ROWS_MAX} more; `python .laiath/scripts/claim_funnel.py states`)")
    lines.extend(mm)
    return "\n".join(lines)


CAP_USER_PROMPT = 8500
CAP_POST_TOOL_USE = 4000
AGENT_TYPES_MAX = 200
AGENT_TYPES_MAX_BYTES = 64 * 1024


def _agent_types_path(root, session):
    import _claim_ledger as L
    return os.path.join(L.ledger_dir(root), f"agent-types.{L._safe(session)}.json")


def _read_agent_types(root, session):
    try:
        import _safe_io as IO
        raw = IO.read_text(_agent_types_path(root, session), AGENT_TYPES_MAX_BYTES)
        data = json.loads(raw)
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}
    except Exception:
        pass
    return {}


def _write_agent_type(root, session, agent_id, subagent_type):
    if not (isinstance(agent_id, str) and agent_id.strip() and isinstance(subagent_type, str) and subagent_type.strip()):
        return
    try:
        import _safe_io as IO
        path = _agent_types_path(root, session)
        mapping = _read_agent_types(root, session)
        mapping.pop(agent_id, None)
        mapping[agent_id] = subagent_type
        while len(mapping) > AGENT_TYPES_MAX:
            mapping.pop(next(iter(mapping)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        IO.replace_text(path, json.dumps(mapping, ensure_ascii=True))
    except Exception:
        pass


def _emit_event(root, session, event_name, agent_id_present, owner_found, state_counts, tool_name=None, cause=None, agent_id=None):
    try:
        import time
        import _hook_errors as HE
        HE.append_event(root, {
            "event_name": "claim.handback_annotated",
            "timestamp": time.time(),
            "session_id": session,
            "event": event_name,
            "agent_id_present": bool(agent_id_present),
            "agent_id": agent_id if isinstance(agent_id, str) and agent_id else None,
            "owner_found": bool(owner_found),
            "state_counts": dict(state_counts),
            "tool_name": tool_name if isinstance(tool_name, str) else None,
            "cause": cause,
        })
    except Exception:
        pass


def _clip_lines(text, cap):
    if len(text) <= cap:
        return text
    kept = []
    total = 0
    for ln in text.splitlines():
        add = len(ln) + (1 if kept else 0)
        if total + add > cap:
            break
        kept.append(ln)
        total += add
    return "\n".join(kept) if kept else text[:cap]


def _build_output(sec_a, fold, owner, sender_type, want_b, mm_b, cap, R):
    if not want_b:
        return _clip_lines(sec_a, cap) if sec_a else ""
    if not sec_a and not mm_b:
        return "\n".join(R.handback_lines(fold, owner, author_type=sender_type, cap=cap))
    parts = []
    rem = cap
    if sec_a:
        a_part = _clip_lines(sec_a, max(1, cap // 2))
        parts.append(a_part)
        rem -= len(a_part) + 2
    mm_text = ""
    if mm_b:
        mm_text = _clip_lines("\n".join(mm_b), max(1, rem // 2))
        rem -= len(mm_text) + 1
    b_lines = R.handback_lines(fold, owner, author_type=sender_type, cap=max(1, rem))
    if b_lines:
        parts.append("\n".join(b_lines))
    if mm_text:
        if parts and b_lines:
            parts[-1] = parts[-1] + "\n" + mm_text
        else:
            parts.append(mm_text)
    return _clip_lines("\n\n".join(parts), cap)


def _annotate(root, session, agent_id, sender_type, resp_text, cap):
    import time
    import _claim_fold as F
    import _claim_ledger as L
    import _claim_render as R
    import _claim_schema as S

    schema = S.schema()
    author_agents = set(schema.get("author_agents") or ())
    audit_agents = set(schema.get("audit_agents") or ())
    owner = L.owner_key(session, agent_id)
    rows, _problems = L.read_rows(root, session)

    is_audit = sender_type in audit_agents
    is_author = sender_type in author_agents

    if not rows:
        if is_audit or not is_author:
            return "", False, {}, "no_ledger_rows"
        fold = F.fold([], time.time())
        b_lines = R.handback_lines(fold, owner, author_type=sender_type, cap=cap)
        return "\n".join(b_lines), False, {}, "no_ledger_rows"

    fold = F.fold(rows, time.time())
    usable = F.usable_rows(rows)
    owned = [c for c in fold.claims.values() if c.owner == owner]
    state_counts = {}
    for c in owned:
        state_counts[c.state] = state_counts.get(c.state, 0) + 1
    owner_found = bool(
        owned
        or owner in fold.holds
        or owner in fold.needs_main
        or any(r.get("owner") == owner for r in usable)
    )

    sec_a = table(rows, fold, owner, agent_id, resp_text)
    notice = _c2_bypass_notice(usable, sender_type, sec_a, resp_text)
    if notice:
        sec_a = f"{notice}\n{sec_a}" if sec_a else notice
    owns_declared = bool(owned) or any(
        r.get("kind") == "declared" and r.get("owner") == owner for r in usable
    )
    want_b = (not is_audit) and (
        is_author or owns_declared or owner in fold.holds or owner in fold.needs_main
    )
    mm_b = mismatches(fold, [c.claim_id for c in owned], resp_text) if (want_b and owned and resp_text) else []
    out_text = _build_output(sec_a, fold, owner, sender_type, want_b, mm_b, cap, R)
    return out_text, owner_found, state_counts, ("owner_found" if owner_found else "owner_not_in_ledger")


def _response_text(tr):
    c = tr.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = [x.get("text", "") for x in c if isinstance(x, dict) and isinstance(x.get("text"), str)]
        return "\n".join(parts)
    out = tr.get("output")
    return out if isinstance(out, str) else ""


def _bind_dispatcher(root, session, payload, agent_id):
    """Bind the launched dispatcher's agent id to the `dispatches:` items of this call (by `tool_use_id`) and append one `dispatcher_bound`
    ledger row; no matching item writes nothing. Fail-open."""
    try:
        tuid = payload.get("tool_use_id")
        if not (isinstance(tuid, str) and tuid.strip()):
            return
        import _claim_ledger as L
        import _claim_register as CR
        tuid = tuid.strip()[:200]
        bound = CR.bind_dispatcher(root, tuid, agent_id)
        if bound:
            L.append_dispatcher_bound(root, session, L.owner_key(session, payload.get("agent_id")), bound, agent_id, tuid)
    except Exception:
        pass


def _handle_post_tool_use(payload):
    import _claim_ledger as L

    session = payload.get("session_id")
    if not L.session_ok(session):
        return
    root = L.project_root(payload.get("cwd"))
    off = L.claim_audit_off(root)
    ti = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else {}
    tr = payload.get("tool_response") if isinstance(payload.get("tool_response"), dict) else {}
    status = tr.get("status")
    tool = payload.get("tool_name")
    raw_aid = tr.get("agentId")
    agent_id = raw_aid.strip()[:120] if isinstance(raw_aid, str) and raw_aid.strip() else ""
    raw_type = ti.get("subagent_type")
    subagent_type = raw_type.strip() if isinstance(raw_type, str) and raw_type.strip() else None

    if status == "async_launched":
        if agent_id and subagent_type:
            _write_agent_type(root, session, agent_id, subagent_type)
        if off:                                    # mode off: agent-types stays (seat isolation reads it); no bind, no event
            return
        if agent_id and subagent_type == "claim-audit-dispatcher":
            _bind_dispatcher(root, session, payload, agent_id)
        _emit_event(root, session, "PostToolUse", bool(agent_id), False, {}, tool, "async_launched", agent_id)
        return

    if off:                                        # mode off: no event, no annotation, no additionalContext
        return

    if status != "completed":
        _emit_event(root, session, "PostToolUse", bool(agent_id), False, {}, tool, f"status_not_completed:{str(status)[:40]}", agent_id)
        return

    if not agent_id:
        _emit_event(root, session, "PostToolUse", False, False, {}, tool, "no_agent_id")
        return

    if subagent_type is None:
        subagent_type = _read_agent_types(root, session).get(agent_id)

    out_text, owner_found, state_counts, cause = _annotate(
        root, session, agent_id, subagent_type, _response_text(tr), CAP_POST_TOOL_USE
    )
    _emit_event(root, session, "PostToolUse", True, owner_found, state_counts, tool, cause, agent_id)
    if out_text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": out_text}}))


def _handle_user_prompt(payload, prompt):
    import _claim_ledger as L

    session = payload.get("session_id")
    if not L.session_ok(session):
        return
    root = L.project_root(payload.get("cwd"))
    if L.claim_audit_off(root):                    # mode off: render head not annotated (entry capture in main stays)
        return
    m = FROM_RE.search(prompt[:2000])
    if m is None:
        _emit_event(root, session, "UserPromptSubmit", False, False, {}, None, "no_from_header")
        return
    agent_id = m.group(1)
    sender_type = _read_agent_types(root, session).get(agent_id)
    out_text, owner_found, state_counts, cause = _annotate(
        root, session, agent_id, sender_type, prompt, CAP_USER_PROMPT
    )
    _emit_event(root, session, "UserPromptSubmit", True, owner_found, state_counts, None, cause, agent_id)
    if out_text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": out_text}}))


def _handle_task_notification(payload, prompt):
    """A `<task-notification>` prompt: annotate a completed agent's result through the same `_annotate` path as an agent-message.
    `<task-id>` is the agent id; only an id the `agent-types` map holds is an agent (a background shell's id is not)."""
    import _claim_ledger as L

    session = payload.get("session_id")
    if not L.session_ok(session):
        return
    root = L.project_root(payload.get("cwd"))
    if L.claim_audit_off(root):                    # mode off: no event, no annotation
        return
    m = TASK_ID_RE.search(prompt[:4000])
    if m is None:
        _emit_event(root, session, "UserPromptSubmit", False, False, {}, None, "no_task_id")
        return
    agent_id = m.group(1)
    st = TASK_STATUS_RE.search(prompt[:4000])
    status = st.group(1) if st else ""
    if status != "completed":
        _emit_event(root, session, "UserPromptSubmit", True, False, {}, None, f"notification_status_not_completed:{status[:40]}", agent_id)
        return
    sender_type = _read_agent_types(root, session).get(agent_id)
    if sender_type is None:
        _emit_event(root, session, "UserPromptSubmit", True, False, {}, None, "task_id_not_agent", agent_id)
        return
    rm = TASK_RESULT_RE.search(prompt)
    out_text, owner_found, state_counts, cause = _annotate(
        root, session, agent_id, sender_type, rm.group(1) if rm else "", CAP_USER_PROMPT
    )
    _emit_event(root, session, "UserPromptSubmit", True, owner_found, state_counts, None, cause, agent_id)
    if out_text:
        print(json.dumps({"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": out_text}}))


def main():
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return
        ev = payload.get("hook_event_name")
        if ev == "PostToolUse":
            if payload.get("tool_name") != "Agent":
                return
            _handle_post_tool_use(payload)
            return
        if ev not in (None, "UserPromptSubmit"):
            return
        try:
            from _entry_capture import capture  # task-entry register (RC21): silent, fail open
            capture(payload)
        except Exception:
            pass
        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            return
        if prompt.lstrip().startswith(NOTIF_HEAD):
            _handle_task_notification(payload, prompt.lstrip())
            return
        if not (prompt.lstrip().startswith(HEAD) or prompt.lstrip().startswith(MSG_HEAD)):
            return
        _handle_user_prompt(payload, prompt)
    except Exception:
        return


def _c2_bypass_notice(usable, sender_type, sec_a, resp_text):
    """Return a single-line C2-BYPASS WARNING for claim-audit-dispatcher when active spent-C2 bypass rows exist."""
    if sender_type != "claim-audit-dispatcher":
        return ""
    bypasses = [
        r for r in usable
        if r.get("kind") == "bypass"
        and (r.get("data") if isinstance(r.get("data"), dict) else {}).get("kind") != "flag-invalid"
    ]
    if not bypasses or (sec_a and "NOT_AUDITED" not in (resp_text or "")):
        return ""
    kinds = ", ".join(sorted({
        str((r.get("data") if isinstance(r.get("data"), dict) else {}).get("kind") or "unknown")
        for r in bypasses
    }))
    return (
        f"[claim-handback-ledger] C2-BYPASS WARNING: {len(bypasses)} spent-C2 registration "
        f"bypass(es) in session ({kinds}); bypassed batch was NOT audited \u2014 fix entry/call and re-register."
    )


if __name__ == "__main__":
    main()
    sys.exit(0)
