# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared valid-pause check for every Stop / SubagentStop gate (RC22).

`valid_pause(payload, role)` returns a `Pause(kind, ids, left_s, source, extra)` when ending the turn is a legitimate pause, else None
(the gate then runs its own deny check, so the old behaviour is the floor). Pure stdlib; total: any exception returns None.
`check(...)` returns `(pause, expired_ids)`: the caller that emits the engine `DEADLINE-MISS` moment (as `subagent-live-hold.py`
does for `subagent_bg_hold`) reads `expired_ids` (ids whose own T5 launch bound is spent or whose launch is unknown), before it denies.

Roles: "main", "main-headless", "subagent", "author". Kinds, in order:
 1 user-pause (main; once per typed message)   2 own-claim-round (author, main; from `extra`)    3 live-agent (T5 per id)
 4 live-shell (not main-headless, G2; T5 per id)   5 validation-job (main, main-headless)   6 wait-line (names a live id)
 7 escalated-open (main)   8 handback-delivered (subagent, author)   9 claim-handed (main)
Kinds 7 and 9 are reserved: no gate supplies `extra["escalated_open"]` or `extra["claims_handed"]` at HEAD.
Kind 1 is bound to the closing that answers one typed message: `user_msg_release` keys the last typed message
(sha1 of entry uuid + text) and releases it for the first closing that sees it (and for re-reads of that same transcript state by sibling
gates); a later closing with another transcript state is not released. No key or unreadable state releases (fail open).
`Pause.extra` = `{"open_work": int|None, "user_msg": key}` for the `valid_pause.hit` telemetry event.
Kind 10 (open items) is no pause: `no_pause_text` carries it.
Own-session cap `T5_pause_cap` (default 8, PROXY: no measured value, tunable in `claim_schema.json` `constants`): after that many
consecutive live-only pause hits (kinds 3, 4, 6) with no other pause kind between them the next closing is
not a valid pause and the count resets. Counted once per transcript state (size), so several gates in one Stop count once.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import namedtuple

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

Pause = namedtuple("Pause", "kind ids left_s source extra", defaults=({},))
MSGS_CAP = 16
ROLES = ("main", "main-headless", "subagent", "author")
CAP_DEFAULT = 8
LIVE_ONLY = ("live-agent", "live-shell", "wait-line")
_SHELL_TYPES = ("shell", "local_bash", "bash")
_SID = re.compile(r"[A-Za-z0-9_.-]{1,120}")


def pause_cap():
    """`T5_pause_cap` from `claim_schema.json` constants, else `CAP_DEFAULT`."""
    try:
        with open(os.path.join(HERE, "claim_schema.json"), encoding="utf-8") as f:
            v = json.load(f)["constants"]["T5_pause_cap"]
        return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else CAP_DEFAULT
    except Exception:
        return CAP_DEFAULT


# ---- per-session counter (own file under .laiath/.option-pipeline; not the gate state, whose validator is strict) ----------
def _counter_path(base, sid):
    if not (isinstance(base, str) and base and isinstance(sid, str) and _SID.fullmatch(sid)):
        return None
    return os.path.join(base, ".laiath", ".option-pipeline", "valid-pause", sid + ".json")


def _read_counter(path):
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        if isinstance(v, dict) and isinstance(v.get("run"), int) and v["run"] >= 0:
            return v
    except Exception:
        pass
    return {"run": 0, "sig": None, "last": None}


def _write_counter(path, v):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(v, f, separators=(",", ":"))
        os.replace(tmp, path)
    except Exception:
        pass


def _put(p, v, new):
    """Write `new` counter fields, keeping the `msgs` map of the value read."""
    if isinstance(v.get("msgs"), dict):
        new["msgs"] = v["msgs"]
    _write_counter(p, new)


def _tsig(tp):
    """Transcript size, the state signature of one Stop (several gates of one Stop read the same value). None when unknown."""
    try:
        return os.stat(tp).st_size if tp else None
    except OSError:
        return None


def entries_sig(entries):
    """Signature of the transcript state from its last entry (uuid, else timestamp); None when the tail has none (fail open)."""
    try:
        for e in reversed(entries or []):
            if isinstance(e, dict):
                for k in ("uuid", "timestamp"):
                    if isinstance(e.get(k), str) and e[k]:
                        return e[k]
                break
    except Exception:
        pass
    return None


def user_msg_release(base, sid, entries, sig):
    """`(released, key, text)`: whether the last typed user message may still release a pause for this closing.
    `key` = sha1(entry uuid or timestamp + "|" + text)[:16] of that message (None when the tail holds none). An unseen key is recorded
    with `sig` and released; the same key with the same `sig` is released again (sibling gates, a re-asked Stop); the same key with
    another `sig` was used by an earlier closing and is not released. No key, sid, base or `sig`, or unreadable/unwritable state: released."""
    text = None
    try:
        import _option_pipeline as OP
        text, ent = OP.last_real_user_entry(entries)
        if text is None or not isinstance(ent, dict):
            return True, None, text
        ident = ent.get("uuid") if isinstance(ent.get("uuid"), str) and ent.get("uuid") else (
            ent.get("timestamp") if isinstance(ent.get("timestamp"), str) else "")
        key = hashlib.sha1(((ident or "") + "|" + text).encode("utf-8")).hexdigest()[:16]
        p = _counter_path(base, sid)
        if not p or sig is None:
            return True, key, text
        v = _read_counter(p)
        msgs = v.get("msgs") if isinstance(v.get("msgs"), dict) else {}
        if key in msgs:
            return msgs[key] == sig, key, text
        msgs = dict(msgs)
        msgs[key] = sig
        while len(msgs) > MSGS_CAP:
            msgs.pop(next(iter(msgs)))
        v = dict(v)
        v["msgs"] = msgs
        _write_counter(p, v)
        return True, key, text
    except Exception:
        return True, None, text


def _apply_cap(base, sid, kind, sig, cap):
    """True when the live-only hit is within the cap. Non-live kinds reset the count. Same `sig` re-asked returns the same answer."""
    p = _counter_path(base, sid)
    if not p:
        return True
    v = _read_counter(p)
    if kind not in LIVE_ONLY:
        if v["run"]:
            _put(p, v, {"run": 0, "sig": sig, "last": True})
        return True
    if sig is not None and v.get("sig") == sig and v.get("last") is not None:
        return bool(v["last"])
    if v["run"] >= cap:
        _put(p, v, {"run": 0, "sig": sig, "last": False})
        return False
    _put(p, v, {"run": v["run"] + 1, "sig": sig, "last": True})
    return True


# ---- inputs ------------------------------------------------------------------------------------------------------------------
def _tpath(payload, role):
    key = "agent_transcript_path" if role in ("subagent", "author") else "transcript_path"
    tp = payload.get(key)
    return tp if isinstance(tp, str) and tp and os.path.isfile(tp) else None


def _entry_id(e):
    if isinstance(e, dict):
        for k in ("id", "task_id", "agent_id", "agentId"):
            if isinstance(e.get(k), str) and e[k]:
                return e[k]
    return None


def _shell_ids(bg, entries, reg=None):
    """Ids that are background shells: payload entries typed shell, plus shell launch results of the transcript tail."""
    out = set(i for i, r in (reg or {}).items() if isinstance(r, dict) and r.get("kind") == "shell")
    for e in bg or ():
        if isinstance(e, dict) and str(e.get("type")) in _SHELL_TYPES and _entry_id(e):
            out.add(_entry_id(e))
    try:
        import _option_pipeline as OP
        import _subagent_live as L
        for e in entries or ():
            msg = e.get("message") if isinstance(e, dict) else None
            c = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(c, list):
                continue
            for b in c:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    t = OP._result_text(b)
                    out.update(x for x in L._SHELL_LINE_RE.findall(t) if x)
                    out.update(OP._BG_SHELL_LAUNCH_RE.findall(t))
    except Exception:
        pass
    return out


def _bound_ids(entries, ids, now, reg_ts=None):
    """(live {id: left_s}, expired [id]) with one `launch_ts` call per id from the id's OWN launch; unknown launch
    = spent (`subagent-live-hold.py:108-111`); never `bound_left(None)`."""
    import _subagent_live as L
    live, expired = {}, []
    for i in ids:
        ts = L.launch_ts(entries, [i])
        if ts is None:
            ts = L.launch_ts(entries, [i], loose=True)
        if reg_ts and isinstance(reg_ts.get(i), (int, float)):
            # the recorder saw the launch the truncated tail lost; a later registry launch row is a resume, and the resumed run's
            # bound starts there, not at the tail's original launch
            ts = reg_ts[i] if ts is None else max(ts, reg_ts[i])
        if ts is None:
            expired.append(i)
            continue
        left = L.bound_left(ts, now)
        if left <= 0:
            expired.append(i)
        else:
            live[i] = left
    return live, expired


def _children(payload, role, entries, tp, reg=None):
    """Live non-audit child ids (agents and shells) of the stopper, before the T5 bound."""
    import _subagent_live as L
    bg = payload.get("background_tasks")
    bg = bg if isinstance(bg, list) else []
    sdir = L.subagents_dir(tp) if role in ("main", "main-headless") else (
        os.path.dirname(tp) if tp and os.path.basename(tp).startswith("agent-") else None)
    own = payload.get("agent_id") if role in ("subagent", "author") and isinstance(payload.get("agent_id"), str) else None
    ids = L.live_children(entries, bg, {}, sdir, own, reg=reg)
    ids = L.live_children(entries, bg, {i: L.read_meta(sdir, i) for i in ids}, sdir, own, reg=reg)
    return ids, bg


def _live_job_import():
    spec = importlib.util.spec_from_file_location("headless_goal_guard_for_pause", os.path.join(HERE, "headless-goal-guard.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._live_job


def _last_assistant_text(entries):
    for e in reversed(entries or []):
        if isinstance(e, dict) and e.get("type") == "assistant" and not e.get("isSidechain"):
            msg = e.get("message")
            c = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                t = "\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
                return t
    return ""


# ---- the check -----------------------------------------------------------------------------------------------------------------
def check(payload, role, *, now=None, base=None, extra=None):
    """`(Pause | None, expired_ids)`. `extra` (gate-supplied, optional): `escalated_open` bool, `claim_ids` + `dispatcher_pred`
    (`claim id -> (live, dead)`), `claims_handed` bool. Total."""
    expired = []
    try:
        if not isinstance(payload, dict) or role not in ROLES:
            return None, expired
        extra = extra if isinstance(extra, dict) else {}
        now = time.time() if now is None else now
        base = base or os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd")
        sid = payload.get("session_id")
        tp = _tpath(payload, role)
        entries = []
        if tp:
            import _option_pipeline as OP
            entries = OP.read_tail(tp)[0]
        sig = _tsig(tp)
        cap = pause_cap()
        released, umsg, _utext = True, None, None
        if role in ("main", "main-headless"):
            released, umsg, _utext = user_msg_release(base, sid, entries, entries_sig(entries))

        def _open_work():
            try:
                import _option_pipeline as OP
                st = OP.open_work_state(base, sid)
                return (len(st["items"]) + len(st["untriaged"]) + len(st["gaps"])) if st else 0
            except Exception:
                return None

        def hit(kind, ids=(), left=0, source=""):
            if not _apply_cap(base, sid, kind, sig, cap):
                return None
            return Pause(kind, tuple(ids), left, source, {"open_work": _open_work(), "user_msg": umsg or ""})

        # 1 user pause / opinion (main), cap USER_PAUSE_CAP via the gate state counter
        if role in ("main", "main-headless"):
            import _option_pipeline as OP
            if released and OP.USER_PAUSE_RE.search(OP.last_real_user_text(entries) or ""):
                used = 0
                try:
                    st, status = OP.read_state(os.path.join(base, ".laiath", ".option-pipeline"), sid)
                    used = (st or {}).get("stop_keys", {}).get(OP.USER_PAUSE_KEY, 0) if status == "ok" else 0
                except Exception:
                    used = 0
                if used < OP.USER_PAUSE_CAP:
                    return hit("user-pause", source="USER_PAUSE_RE"), expired
        # 2 own claim round live (own walls T4/T6 live in the predicate)
        pred, cids = extra.get("dispatcher_pred"), extra.get("claim_ids")
        if role in ("author", "main", "main-headless") and callable(pred) and cids:
            try:
                live = [c for c in cids if pred(c)[0]]
            except Exception:
                live = []
            if live:
                return hit("claim-round", live, source="dispatcher_live"), expired
        # 3/4 live children, T5 per id
        live_agents, live_shells = {}, {}
        if tp or payload.get("background_tasks"):
            reg = {}
            try:
                import _run_registry as RR
                own_id = payload.get("agent_id") if role in ("subagent", "author") and isinstance(payload.get("agent_id"), str) else None
                reg = RR.live_rows(base, sid, own_id, now)
            except Exception:
                reg = {}
            reg_ts = {i: r["ts"] for i, r in reg.items() if isinstance(r.get("ts"), (int, float))}
            ids, bg = _children(payload, role, entries, tp, reg)
            shells = _shell_ids(bg, entries, reg)
            agent_ids = [i for i in ids if i not in shells]
            shell_ids = [i for i in ids if i in shells]
            live_agents, ex = _bound_ids(entries, agent_ids, now, reg_ts)
            expired += ex
            if role != "main-headless":          # G2: the shell is killed at end_turn under headless
                live_shells, ex = _bound_ids(entries, shell_ids, now, reg_ts)
                expired += ex
        if live_agents:
            return hit("live-agent", sorted(live_agents), min(live_agents.values()), "background_tasks+launch"), expired
        if live_shells:
            return hit("live-shell", sorted(live_shells), min(live_shells.values()), "background_tasks+launch"), expired
        # 5 detached validation job (own identity wall, not T5)
        if role in ("main", "main-headless"):
            try:
                job = _live_job_import()({"cwd": base})
            except Exception:
                job = None
            if job:
                return hit("validation-job", [str(job.get("_task_dir"))], 0, "headless-goal-guard._live_job"), expired
        # 6 wait-form closing line naming a live id (bounded set only)
        live_all = {**live_agents, **live_shells}
        if live_all:
            import _option_pipeline as OP
            ann = OP.announced_step(_last_assistant_text(entries))
            if ann and ann.get("waitform") and any(i in ann["line"] for i in live_all):
                return hit("wait-line", sorted(live_all), 0, "announced_step"), expired
        # 7 option-pipeline state
        if role in ("main", "main-headless") and extra.get("escalated_open"):
            return hit("escalated-open", source="escalated_open"), expired
        # 8 hand-back delivered
        if role in ("subagent", "author") and tp:
            import _handback
            try:
                if _handback.delivery(tp, strict=False)["state"] == "delivered":
                    return hit("handback-delivered", source="_handback.delivery"), expired
            except (OSError, ValueError):
                pass
        # 9 claim state handed to main
        if role in ("main", "main-headless") and extra.get("claims_handed"):
            return hit("claim-handed", source="HANDBACK_STATES"), expired
        # no pause: a first-class miss must not leave a stale live-only run; the run counts only consecutive hits
        return None, expired
    except Exception:
        return None, expired


def valid_pause(payload, role, *, now=None, base=None, extra=None):
    """`Pause | None` (None: no valid pause, the gate runs its own deny check). Total."""
    try:
        return check(payload, role, now=now, base=base, extra=extra)[0]
    except Exception:
        return None


def no_pause_text(role, open_state=None):
    """The one valid-pause deny text: verdict line (hook message contract M1), an optional state line, one `NEXT:` line, rule id.
    `open_state`: dict with optional `entries` (open entry labels), `cap_hit` bool, `expired` (ids).
    It is the reference deny text pinned by tests; no gate calls it."""
    st = open_state if isinstance(open_state, dict) else {}
    ents = st.get("entries") or []
    head = "blocked (no-valid-pause) — the closing has no valid pause (checked: user pause, own claim round, live child agent, live background task%s, detached validation job, user-only question)." % (
        "" if role == "main-headless" else " or shell")
    state = []
    if ents:
        state.append("Open entries: %s." % ", ".join(str(x) for x in ents))
    if st.get("cap_hit"):
        state.append("The pause cap (%d consecutive pauses with no progress) is spent." % pause_cap())
    if st.get("expired"):
        state.append("Wait bound spent for: %s." % ", ".join(str(x) for x in st["expired"]))
    nxt = "NEXT: start the next open entry with a tool call, or set it blocked with a reason" + (
        " (headless: wait only with validation_status.py wait or a live agent id)." if role == "main-headless" else ".")
    lines = [head] + ([" ".join(state)] if state else []) + [nxt, "Rule RC22."]
    return "\n".join(lines)


# ---- bound arithmetic of three liveness gates, moved verbatim (no pause kind, no cap, no audit-type change) -------
_BG_TAIL_BYTES = 16 * 1048576


def bg_first_seen(prev, bg, now):
    """`{id: first-seen epoch}` for the running background ids of `bg` (`claim-main-stop` state, one entry per running id): an id in `prev` keeps
    its stored time (a stored time later than `now` is a clock step and becomes `now`), a new id gets `now`, an id no longer running is dropped.
    Pure and total ({} on any failure)."""
    try:
        import _subagent_live as SL
        prev = prev if isinstance(prev, dict) else {}
        out = {}
        for i in SL._bg_ids(bg) or ["bg#0"]:
            t = prev.get(i)
            out[i] = t if isinstance(t, (int, float)) and not isinstance(t, bool) and t <= now else now
        return out
    except Exception:
        return {}


def _first_seen_left(bg, now, first_seen, unknown):
    """The bound left when the transcript gave no launch time: `T5_bg_hold_s` minus the age of the first-seen time of the NEWEST running id, 1
    (keep the skip) when no usable first-seen time is carried. Appends the ids it could not time to `unknown`. Total."""
    try:
        import _subagent_live as SL
        ids = SL._bg_ids(bg) or ["bg#0"]
        if unknown is not None:
            unknown.extend(ids)
        if not isinstance(first_seen, dict) or not first_seen:
            return 1
        return max(SL.bound_left(first_seen.get(i), now) for i in ids)
    except Exception:
        return 1


def bg_bound_left_newest(payload, bg, now, first_seen=None, unknown=None):
    """`claim-main-stop` bound (moved verbatim): seconds left of `T5_bg_hold_s` for the NEWEST running background id of a main Stop (an old
    monitor must not end the skip while a newer live audit round runs). Total. Not `check`: unknown = whole bound here, spent in `_bound_ids`.
    Tail limit: the launch time is read from the last `_BG_TAIL_BYTES` (16 MB) of the transcript only, so a launch older than that tail
    reads as UNKNOWN and, with no `first_seen`, keeps the whole bound (an id whose launch time is unknown keeps the whole bound; a transcript
    that cannot be read keeps the skip, returns 1). `first_seen` (`{id: epoch}` from `bg_first_seen`, the Stop that first saw the id) is the
    fallback launch time for an unknown id and for an unreadable transcript, so such a skip ends `T5_bg_hold_s` after the first Stop that saw the
    id instead of never; `unknown` (a list) receives the ids whose launch time the transcript did not give, so the caller can record the skip."""
    try:
        import _subagent_live as SL
        from _option_pipeline import read_tail
        ids = SL._bg_ids(bg) or ["bg#0"]
        entries = read_tail(payload.get("transcript_path"), _BG_TAIL_BYTES)[0]
        fs = first_seen if isinstance(first_seen, dict) else {}
        best = 0
        for i in ids:
            ts = SL.launch_ts(entries, [i])
            if ts is None:
                ts = SL.launch_ts(entries, [i], loose=True)
            if ts is None:
                if unknown is not None:
                    unknown.append(i)
                ts = fs.get(i)
            best = max(best, SL.bound_left(ts, now))
        return best
    except Exception:
        return _first_seen_left(bg, now, first_seen, unknown)


def set_bound(entries, bg, sub, own_id, now, *, loose):
    """`(ids, ts, left)` for the gates that hold on ONE `launch_ts` over the whole live child id set (oldest): `ids` = the two-pass
    `live_children` (meta pass included); `ts` = `launch_ts(entries, ids)`, plus the `loose=True` retry when `loose`; `left` =
    `bound_left(ts, now)`, None for an unknown `ts`. Empty `ids` -> `([], None, None)`. Raises like the old inline code (callers keep their except)."""
    import _subagent_live as SL
    bg = bg if isinstance(bg, list) else []
    ids = SL.live_children(entries, bg, {}, sub, own_id)
    if not ids:
        return [], None, None
    metas = {i: SL.read_meta(sub, i) for i in ids}
    ids = SL.live_children(entries, bg, metas, sub, own_id)
    if not ids:
        return [], None, None
    ts = SL.launch_ts(entries, ids)
    if ts is None and loose:
        ts = SL.launch_ts(entries, ids, loose=True)
    return ids, ts, (None if ts is None else SL.bound_left(ts, now))
