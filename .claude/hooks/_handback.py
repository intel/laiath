# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared SubagentHandback extraction for SubagentStop hooks (no prose verdict logic here)."""

import json
import re
import time

import _safe_io as IO

HEAD_MAX_BYTES = 1024 * 1024                 # the head `offered` reads for the tool list
TRANSCRIPT_MAX_BYTES = 16 * 1024 * 1024      # the tail of a transcript `scan` reads: a bound of its own, so every caller is bounded (R2-B-3)

CHECK_MODE_RE = re.compile(r"^[^\S\n]*CHECK-MODE:\s*(review|gate|pr-review)\b", re.M)
_CLAIM_ID_RE = re.compile(r"^#{3,4}[ \t]+Claim ID:", re.I | re.M)
_CLAIM_BLOCKS_LINE_RE = re.compile(r"^CLAIM-BLOCKS:[ \t]*")
_MSG_ID_CACHE_MAX = 64
# a hook deny of `claim-handback-gate` as the CLI shows it: `PreToolUse:<Tool> hook error: <hook>: denied (<id>) ...`, or the repeat form `denied again (`
_HANDBACK_DENY_RE = re.compile(r"(?:^|\s)(?:claim-handback-gate: denied|subagent-live-gate: (?:held|denied))(?: again)? \(")
# an inbound message to a finished-or-working subagent (SendMessage resume), as the CLI writes it into the agent transcript: a user record
# whose text (not a tool_result) opens `The coordinator|The user|Another Claude session sent a [new] message while you were ...`
_RESUME_RE = re.compile(r"\A\s*(?:The coordinator|The user|Another Claude session) sent a(?: new)? message while you were\b")
_FENCE_SCAN_CHARS = 8_000_000
_FENCE_JSON_MAX_CHARS = 262_144


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(b["text"] for b in c if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str))
    return ""


def _scan_turns(tpath, skip_id=None):
    """`(handback, sibling_text, pre_enforce_text, post_end_turn, deny)` over the bounded tail of `tpath`.
    - `handback`: last accepted `SubagentHandback` `input.message` string or None (a call whose paired tool_result is an `is_error` deny
      of `claim-handback-gate` is not accepted: it was not delivered).
    - `sibling_text`: non-empty `text` blocks emitted in the SAME assistant response (`message.id` or same `content` list)
      as that last `SubagentHandback` call, for split multi-block responses.
    - `pre_enforce_text`: last `end_turn` assistant text carrying `_CLAIM_ID_RE` emitted BEFORE `SubagentHandback`
      (when Turn 1 emitted the full structured report before `handback-send-enforce` forced Turn 2).
    - `post_end_turn`: non-blank `text` of a later `type == "assistant"` record with `stop_reason == "end_turn"` emitted AFTER
      the last `SubagentHandback` (when a `SubagentStop` hook blocked an agent after its one-shot `SubagentHandback` was spent).
    - `deny`: whether any `tool_result` with `is_error` True carries a HOOK-ERROR safe-deny line."""
    handback, handback_msg_id, sibling_text, pre_enforce_text, post_end_turn, deny = None, None, "", "", None, False
    by_id = {}
    calls = []                                      # accepted SubagentHandback calls in order: {id, msg, msg_id, sibling}
    raw, cut = IO.read_tail(tpath, TRANSCRIPT_MAX_BYTES)
    if cut:                                         # the tail starts mid-record: its first line is never parsed
        nl = raw.find(b"\n")
        raw = raw[nl + 1:] if nl >= 0 else b""
    for line in raw.split(b"\n"):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        if not isinstance(rec, dict):
            continue
        msg_obj = rec.get("message")
        if not isinstance(msg_obj, dict):
            continue
        is_assistant = rec.get("type") in (None, "assistant")
        content = msg_obj.get("content")
        msg_id = msg_obj.get("id")
        msg_id = msg_id if isinstance(msg_id, str) and msg_id else None
        local_texts = []
        saw_handback = False
        if isinstance(content, list):
            for b in content:
                if not isinstance(b, dict):
                    continue
                if is_assistant and b.get("type") == "text" and isinstance(b.get("text"), str) and b.get("text").strip():
                    local_texts.append(b["text"])
                elif is_assistant and b.get("type") == "tool_use" and b.get("name") == "SubagentHandback" \
                        and not (skip_id and b.get("id") == skip_id):
                    inp = b.get("input")
                    msg = inp.get("message") if isinstance(inp, dict) else None
                    if isinstance(msg, str):
                        calls.append({"id": b.get("id"), "msg": msg, "msg_id": msg_id, "sibling": ""})
                        handback, handback_msg_id = msg, msg_id
                        post_end_turn = None
                        saw_handback = True
                elif b.get("type") == "tool_result" and b.get("is_error") is True:
                    t = _text(b.get("content")).lstrip()
                    first = t.split("\n", 1)[0]
                    # the legacy one-line text, or the contract text of `_hook_errors._text` (line 1 `<hook>: denied (hook-error) - ...`)
                    if (t.startswith("HOOK-ERROR") or ": denied (hook-error) " in first) and "denied to be safe" in t:
                        deny = True
                    tuid = b.get("tool_use_id")
                    if calls and isinstance(tuid, str) and _HANDBACK_DENY_RE.search(first):
                        for i, c in enumerate(calls):
                            if c["id"] == tuid:
                                del calls[i]        # a denied call is not a delivered handback
                                post_end_turn = None
                                if calls:
                                    handback, handback_msg_id, sibling_text = calls[-1]["msg"], calls[-1]["msg_id"], calls[-1]["sibling"]
                                else:
                                    handback, handback_msg_id, sibling_text = None, None, ""
                                break
        if is_assistant and msg_id is not None and local_texts:
            if msg_id not in by_id and len(by_id) >= _MSG_ID_CACHE_MAX:
                by_id.pop(next(iter(by_id)))
            by_id.setdefault(msg_id, []).extend(local_texts)
        if saw_handback:
            parts = by_id.get(msg_id, []) if msg_id is not None else local_texts
            sibling_text = "\n\n".join(parts)
            calls[-1]["sibling"] = sibling_text
        elif is_assistant and msg_id is not None and msg_id == handback_msg_id and local_texts and handback is not None and post_end_turn is None:
            sibling_text = "\n\n".join(by_id.get(handback_msg_id, []))
            if calls:
                calls[-1]["sibling"] = sibling_text
        if not saw_handback and handback is None and rec.get("type") == "assistant" and msg_obj.get("stop_reason") == "end_turn":
            cand = "\n\n".join(by_id.get(msg_id, [])) if msg_id is not None and by_id.get(msg_id) else _text(content)
            if cand and _CLAIM_ID_RE.search(cand):
                pre_enforce_text = cand
        if (
            not saw_handback
            and handback is not None
            and (msg_id is None or msg_id != handback_msg_id)
            and rec.get("type") == "assistant"
            and msg_obj.get("stop_reason") == "end_turn"
        ):
            end_txt = _text(content)
            if end_txt.strip():
                post_end_turn = end_txt
    return handback, sibling_text, pre_enforce_text, post_end_turn, deny


def scan(tpath, skip_id=None):
    """(last SubagentHandback message or None, any is_error HOOK-ERROR deny result). A record that cannot be read (not JSON,
    nested deeper than the parser allows, a `message` or `input` that is not an object) is skipped, never an error of the
    whole transcript: one odd record must not lose the report that follows it (every caller of this module). OSError
    when the file cannot be opened or is not a regular file (a FIFO is refused at once, never read). A transcript of ANY size
    is read (transcript read is tail-windowed rather than rejected on total size, so `subtask-autoclose` cannot fail open on large transcripts): the last `TRANSCRIPT_MAX_BYTES` bytes, from the first line after the window start, one fstat-checked,
    non-blocking `_safe_io.read_tail`. The `SubagentHandback` is the last message, so the tail holds it; a HOOK-ERROR
    deny result older than the window is not seen. `skip_id`: a tool_use id not counted (a PreToolUse hook judging its own pending call)."""
    handback, _sibling, _pre, _post, deny = _scan_turns(tpath, skip_id)
    return handback, deny


def delivery(tpath, skip_id=None, strict=True):
    """`{"state": "none"|"inflight"|"delivered", "id", "msg"}` for the SubagentHandback calls of `tpath` (same bounded tail as `scan`).
    A call whose paired tool_result is `is_error` is not delivered (any error, not only a hook deny). `delivered`: the last call
    whose result exists and is not an error; with `strict=False` an unpaired call (no result yet) also counts as delivered (the
    Stop-side reading: the run has ended). `inflight` (strict only): no delivered call, and an unpaired call or the `skip_id` call
    (a PreToolUse hook judging its own pending call) exists. OSError when the file cannot be read."""
    raw, cut = IO.read_tail(tpath, TRANSCRIPT_MAX_BYTES)
    if cut:
        nl = raw.find(b"\n")
        raw = raw[nl + 1:] if nl >= 0 else b""
    calls, results, skipped = [], {}, False
    for line in raw.split(b"\n"):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        msg_obj = rec.get("message") if isinstance(rec, dict) else None
        content = msg_obj.get("content") if isinstance(msg_obj, dict) else None
        if isinstance(rec, dict) and rec.get("type") == "user":
            rtext = _text(content)
            if rtext and _RESUME_RE.match(rtext):
                calls, skipped = [], False          # a resume starts a new delivery epoch
                continue
        if not isinstance(content, list):
            continue
        is_assistant = rec.get("type") in (None, "assistant")
        for b in content:
            if not isinstance(b, dict):
                continue
            if is_assistant and b.get("type") == "tool_use" and b.get("name") == "SubagentHandback":
                if skip_id and b.get("id") == skip_id:
                    skipped = True
                    continue
                inp = b.get("input")
                msg = inp.get("message") if isinstance(inp, dict) else None
                if isinstance(msg, str):
                    calls.append((b.get("id"), msg))
            elif b.get("type") == "tool_result" and isinstance(b.get("tool_use_id"), str):
                results[b["tool_use_id"]] = b.get("is_error") is True
    unpaired = False
    for cid, msg in reversed(calls):
        paired = isinstance(cid, str) and cid in results
        if paired and results[cid]:
            continue                                # an errored result: not delivered
        if paired or not strict:
            return {"state": "delivered", "id": cid, "msg": msg}
        unpaired = True
    return {"state": "inflight" if (unpaired or skipped) and strict else "none", "id": None, "msg": None}


def offered(tpath):
    """Whether the agent was given the SubagentHandback tool: True when an `api-request-shape` record's `shape.tools` or a
    `deferred_tools_delta` attachment names it, False when the head holds at least one `api-request-shape` record and none
    names it (a `claude -p` subagent has no such tool), None when no tool list is seen or the file cannot be read (unknown).
    Only the head of the file is read (`HEAD_MAX_BYTES`): the tool list is written before the first request."""
    try:
        raw, cut = IO.read_head(tpath, HEAD_MAX_BYTES)
    except (OSError, ValueError, TypeError):
        return None
    lines = raw.split(b"\n")
    if cut and lines:
        lines = lines[:-1]
    seen = False
    for line in lines:
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        if not isinstance(rec, dict):
            continue
        names = []
        if rec.get("type") == "api-request-shape":
            shape = rec.get("shape")
            tools = shape.get("tools") if isinstance(shape, dict) else None
            if isinstance(tools, list):
                seen = True
                names = [t.get("name") for t in tools if isinstance(t, dict)]
        elif rec.get("type") == "attachment" and isinstance(rec.get("attachment"), dict):
            att = rec["attachment"]
            added = att.get("addedNames") if att.get("type") == "deferred_tools_delta" else None
            names = added if isinstance(added, list) else []
        if "SubagentHandback" in names:
            return True
    return False if seen else None


def last_text(tpath):
    """The text of the last assistant record of a transcript when that record ended the turn (`stop_reason` `end_turn`), else
    None (no such record, still running, or blank text). Read from the same tail as `scan`; OSError when the file cannot be
    read. The one transcript prose read (the reconcile scan of an agent never offered the tool, `offered` False)."""
    raw, cut = IO.read_tail(tpath, TRANSCRIPT_MAX_BYTES)
    if cut:
        nl = raw.find(b"\n")
        raw = raw[nl + 1:] if nl >= 0 else b""
    last = None
    for line in raw.split(b"\n"):
        try:
            rec = json.loads(line.decode("utf-8", errors="replace"))
        except (ValueError, RecursionError):
            continue
        if isinstance(rec, dict) and rec.get("type") == "assistant":
            last = rec.get("message") if isinstance(rec.get("message"), dict) else {}
    if last is None or last.get("stop_reason") != "end_turn":
        return None
    text = _text(last.get("content"))
    return text if text.strip() else None


def _dedup_claim_blocks(text):
    lines = text.splitlines(keepends=True)
    cb_indices = [i for i, ln in enumerate(lines) if _CLAIM_BLOCKS_LINE_RE.match(ln)]
    if len(cb_indices) <= 1:
        return text
    drop = set(cb_indices[:-1])
    kept = []
    for i, ln in enumerate(lines):
        if i in drop:
            if kept and not kept[-1].strip() and (i + 1 >= len(lines) or not lines[i + 1].strip()):
                kept.pop()
            continue
        kept.append(ln)
    return "".join(kept)


def _combine_handback(handback, sibling_text, pre_enforce_text):
    if not _CLAIM_ID_RE.search(handback):
        if sibling_text and _CLAIM_ID_RE.search(sibling_text):
            return _dedup_claim_blocks(sibling_text + "\n\n" + handback)
        if pre_enforce_text and _CLAIM_ID_RE.search(pre_enforce_text):
            return _dedup_claim_blocks(pre_enforce_text + "\n\n" + handback)
    return _dedup_claim_blocks(handback)


def _poll_handback(tpath):
    """Bounded poll (5 x 0.05 s) for a late-flushed SubagentHandback in `tpath`."""
    handback, sibling_text, pre_enforce_text = None, "", ""
    for _ in range(5):
        time.sleep(0.05)
        try:
            handback, sibling_text, pre_enforce_text, _post, _ = _scan_turns(tpath)
        except (OSError, ValueError):
            break
        if handback is not None:
            return handback, sibling_text, pre_enforce_text
    return None, sibling_text, pre_enforce_text


def final_report(payload):
    """`(text, pending)` for a verdict recorder (R1-rework-9): the SubagentHandback message of a readable transcript; a readable
    transcript with no SubagentHandback at a first stop (`stop_hook_active` not true) is `("", True)`, a report not sent yet,
    because the last message may be prose that only looks like one (seat a132) and the platform forces a second stop; at that
    second stop, or with no transcript or an unreadable one, the `last_assistant_message` text. When `not last_msg.strip()`
    and `offered(tpath)` is true, a bounded poll (`_poll_handback`, 5 x 0.05 s) waits for a late-flushed `SubagentHandback` on
    both first stop (returning `("", True)` if still absent, never polling on non-empty prose or `offered` None and never falling
    back to `pre_enforce_text` or `last_assistant_message`) and second stop (falling back to `pre_enforce_text` or
    `last_assistant_message` if still absent). An agent whose transcript shows it was never given the tool (`offered` False: a
    headless `claude -p` subagent, which gets no second stop either) has no handback to wait for: its first stop is final and
    records the `last_assistant_message` text."""
    tpath = payload.get("agent_transcript_path")
    last_msg = payload.get("last_assistant_message") or ""
    if tpath:
        try:
            handback, sibling_text, pre_enforce_text, _post, _ = _scan_turns(tpath)
        except (OSError, ValueError):
            handback, sibling_text, pre_enforce_text = None, "", ""
        else:
            if handback is not None:
                return _combine_handback(handback, sibling_text, pre_enforce_text), False
            off = offered(tpath)
            if payload.get("stop_hook_active") is not True and off is not False:
                if not last_msg.strip() and off is True:
                    handback, sibling_text, polled_pre = _poll_handback(tpath)
                    if handback is not None:
                        return _combine_handback(handback, sibling_text, polled_pre), False
                return "", True
            # Bounded poll (5 x 0.05 s), only on stop_hook_active with an empty last message and offered(tpath) True.
            if payload.get("stop_hook_active") is True and not last_msg.strip() and off is True:
                handback, sibling_text, polled_pre = _poll_handback(tpath)
                if handback is not None:
                    return _combine_handback(handback, sibling_text, polled_pre), False
                pre_enforce_text = polled_pre or pre_enforce_text
                if pre_enforce_text:
                    return pre_enforce_text, False
    return last_msg, False


def _has_fenced_json_block(text):
    if not isinstance(text, str) or len(text) > _FENCE_SCAN_CHARS or "```" not in text:
        return False
    n, pos, last, body, info, n_open = len(text), 0, None, None, "", 0
    while True:
        i = text.find("```", pos)
        if i < 0:
            break
        ls = text.rfind("\n", 0, i) + 1
        le = text.find("\n", i)
        le = n if le < 0 else le
        pos = le + 1
        s = text[ls:le].strip()
        ticks = len(s) - len(s.lstrip("`"))
        if body is None:
            cand_info = s[ticks:].strip()
            if "`" not in cand_info:
                body, info, n_open = min(le + 1, n), cand_info, ticks
        elif ticks >= n_open and ticks == len(s):
            block = text[body:ls - 1] if ls - 1 > body else ""
            last = (info, block)
            body = None
    if last is None:
        return False
    last_info, last_body = last
    if last_info.lower() == "json":
        return True
    if not last_info and len(last_body) <= _FENCE_JSON_MAX_CHARS:
        try:
            return isinstance(json.loads(last_body), dict)
        except (ValueError, RecursionError):
            return False
    return False


def report_text(payload):
    """The agent's final report: a post-handback `end_turn` assistant message when the agent resumed after its one-shot
    SubagentHandback was spent (preferred only when it holds the final fenced json block or is at least as long as the
    handback), else the SubagentHandback message, else last_assistant_message."""
    tpath = payload.get("agent_transcript_path")
    handback, post_end_turn = None, None
    if tpath:
        try:
            handback, _sibling, _pre, post_end_turn, _ = _scan_turns(tpath)
        except (OSError, ValueError):
            handback, post_end_turn = None, None
    if post_end_turn is not None and (handback is None or _has_fenced_json_block(post_end_turn) or len(post_end_turn) >= len(handback)):
        return post_end_turn
    return handback if handback is not None else (payload.get("last_assistant_message") or "")
