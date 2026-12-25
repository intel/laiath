# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared hook-internal-error helper (contract C-HERR, plan 10-02-harness-round6 section 2.6).

A gate hook that crashes must never silently switch its gate off. This module gives every
gate hook one way to (1) show a visible HOOK-ERROR signal, (2) append a record that
`validation_status.py integrity` reads, and (3) apply its policy: `open` (exit 0, call proceeds)
or `closed` (deny). The helper never raises into its caller (it catches BaseException except
SystemExit) and uses only the standard library.

API
  fault_point(hook)                          raise HookFault when hook is in LAIATH_HOOK_FAULT (comma list)
  record_hook_error(hook, exc, payload, mode) -> dict   append one record; mode "note" is record-only
  hook_error(hook, exc, payload, mode)       record + emit + sys.exit(0); mode "open" | "closed"
  log_path() -> str                          where records go
  record_deny(hook, kind, payload, reason)   append one `hook.deny` telemetry line per deny or block decision
  append_event(root, obj)                    append one JSON event object to existing telemetry directories (no mkdir)
  shape_repeat(hook, text) -> str            the delta form for a denial the caller knows is a repeat
  repeat_form(hook, payload, text) -> str    the first-denial text, or on a repeat of the same hook + reason id + lineage the delta form (<= 850 B)
  system_cap(text) -> str                    the user `systemMessage` cut to at most SYSTEM_MAX_BYTES (200 B)

Adoption pattern (4 steps; copy it into each gate hook). NAME is the file stem.

  1. Guarded import, with a bare visible fallback (closed hooks follow plan section 2.6
     closed-scope rule, contract C-SCOPE: a literal `_closed_scope`/`_self_repair` defined before
     the import; deny on error only when in scope and not self-repair):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            from _hook_errors import fault_point, hook_error
        except Exception as _e:
            print(json.dumps({"systemMessage": f"HOOK-ERROR NAME helper-import {type(_e).__name__}: {_e}"}))
            sys.exit(0)
  2. The stdin parse handler:  except Exception as e: hook_error(NAME, e, None, "open")
  3. The guarded block starts with fault_point(NAME). Closed hooks place it after their own
     "is this call mine" scope filter, so out-of-scope calls are never affected.
  4. The top-level catch-all:  except SystemExit: raise
                               except Exception as e: hook_error(NAME, e, payload, <"open"|"closed">)

Module-imported variant (a hook that other modules import, e.g. implement-dispatch-gate is loaded
by subtask-autoclose): the import must not exit at module level. On import failure bind
`_herr = None` and keep the error text; main() prints the bare `HOOK-ERROR NAME helper-import ...`
systemMessage and exits 0. Inner "cannot evaluate -> allow" sites use a 2-line local
`_note(e)` that does nothing when `_herr is None` and otherwise calls
`_herr.record_hook_error(NAME, e, None, "note")`.

Record field `frame`: the innermost traceback frame as `<basename>:<lineno>:<function>` ("" when the exception has no traceback),
beside `tb_sha` (a hash that cannot be traced back to a line once the hook source changes); `tb_sha`, `key` and `count` are unchanged.

Log location: LAIATH_HOOK_ERROR_LOG; else, under pytest (PYTEST_CURRENT_TEST set), a tmp file;
else <repo>/<session pointer task>/hook-errors.jsonl; else <repo>/.laiath/.hook-errors.jsonl.
Rate limit: every occurrence is recorded; the visible signal is emitted at count 1, 3 and every
10th (closed denies always carry it). From count 3 the prefix is HOOK-ERROR-REPEATED.
Telemetry: every record_hook_error call also appends one `hook.error` line (event_name, timestamp, session_id,
hook, mode, key, count) to `events.ndjson` of the telemetry directory (docs/harness/telemetry-files.md); a failure
there is ignored. Every deny or block decision of a gate hook calls record_deny, which appends one `hook.deny` line
(no command, no file content; reason cut to DENY_REASON_MAX characters) to the same file.
"""
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import time
import traceback


def _open_regular(path, flags):
    """Non-blocking open that insists on a regular file (a FIFO would block the hook until the harness kills it, R2-Y-1).
    This module is copied on its own into hook directories, so it carries its own copy of the `_safe_io` rule."""
    fd = os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0), 0o644)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError("not a regular file: " + str(path))
    return fd


def _read_text(path, max_bytes):
    fd = _open_regular(path, os.O_RDONLY)
    try:
        data = b""
        while len(data) <= max_bytes:
            chunk = os.read(fd, 65536)
            if not chunk:
                return data.decode("utf-8", errors="replace")
            data += chunk
        raise OSError("larger than %d bytes: %s" % (max_bytes, path))
    finally:
        os.close(fd)


def _append_text(path, text, max_size=None):
    """Append to a regular file; a file already at `max_size` bytes is refused with OSError and nothing is written (R3-X-4)."""
    fd = _open_regular(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        if max_size is not None and os.fstat(fd).st_size >= max_size:
            raise OSError("hook-error log is full (%d bytes): %s" % (max_size, path))
        view = memoryview(text.encode("utf-8"))
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


class HookFault(Exception):
    """Injected fault (LAIATH_HOOK_FAULT)."""


def _fault_set():
    return {x.strip() for x in os.environ.get("LAIATH_HOOK_FAULT", "").split(",") if x.strip()}


def fault_point(hook):
    if hook in _fault_set():
        raise HookFault(f"injected fault in {hook}")


def _repo_root():
    return os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()


def _is_test_checkout(root):
    """True when `root` is the checkout that `run_tests.py` names in LAIATH_HOOK_TEST_CHECKOUT: a hook run by the
    hook test suite never writes a telemetry line into the tree under test (a test that needs the line points
    CLAUDE_PROJECT_DIR at a temp folder). False when the variable is unset or on any error."""
    try:
        guard = os.environ.get("LAIATH_HOOK_TEST_CHECKOUT")
        return bool(guard) and os.path.realpath(root) == os.path.realpath(guard)
    except Exception:
        return False


_LOG_MAX = 16 * 1024 * 1024           # the hook-error log is bounded: at this size a record is refused (record-failed, always visible)
#                                       and the file stops growing; the reader never reads more than this (R3-X-4)


def log_path(payload=None):
    p = os.environ.get("LAIATH_HOOK_ERROR_LOG")
    if p:
        return p
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return os.path.join(tempfile.gettempdir(), "laiath-hook-errors-test.jsonl")
    root = _repo_root()
    try:
        try:
            import _task_pointer as _tp
            rel = (_tp.read_current_task(root, payload) or "").replace("\\", "/")
        except ImportError:
            sid_known = any(os.environ.get(k, "").strip() for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID"))
            rel = "" if sid_known else _read_text(os.path.join(root, ".laiath", ".current-task"), 4096).strip().replace("\\", "/")
        if rel:
            return os.path.join(root, rel, "hook-errors.jsonl")
    except Exception:
        pass
    return os.path.join(root, ".laiath", ".hook-errors.jsonl")


def _tb_sha(exc):
    parts = [type(exc).__name__]
    try:
        for fr in traceback.extract_tb(exc.__traceback__):
            parts.append(f"{os.path.basename(fr.filename)}:{fr.lineno}:{fr.name}")
    except Exception:
        pass
    return hashlib.sha256("\n".join(parts).encode("utf-8", "replace")).hexdigest()[:12]


# HOOK-CHANGE-TRIAGE hook-message-contract: the fault row names the failing frame; failure was "UnboundLocalError row with only tb_sha"; verdict: HOOK-WRONG; evidence: a fixed hook's fault could not be traced to a line without the frame.
def _frame(exc):
    """Innermost traceback frame as `<basename>:<lineno>:<function>`; "" when there is none or it cannot be read. Never raises."""
    try:
        frames = traceback.extract_tb(exc.__traceback__)
        if not frames:
            return ""
        fr = frames[-1]
        return f"{os.path.basename(fr.filename)}:{fr.lineno}:{fr.name}"
    except Exception:
        return ""


def _count_existing(path, key):
    n = 0
    try:
        for line in _read_text(path, _LOG_MAX).splitlines():
            try:
                if json.loads(line).get("key") == key:
                    n += 1
            except Exception:
                continue
    except Exception:
        pass
    return n


def _telemetry_line(hook, mode, pl, key, count):
    """Append one `hook.error` line to `events.ndjson` of every telemetry directory that exists
    (`<repo>/telemetry_local`, `<repo>/.laiath/telemetry`), creating `.laiath/telemetry` when neither does: the same
    choice `_claim_ledger._emit_telemetry` makes for the claim rows (read, not imported: this helper is copied alone
    into hook directories). Under pytest nothing is written without CLAUDE_PROJECT_DIR, or when LAIATH_HOOK_ERROR_LOG
    is set; with LAIATH_HOOK_ERROR_LOG set and no CLAUDE_PROJECT_DIR nothing is written either, pytest or not (a test that redirects the record has not redirected the telemetry directory). Never raises: a failure here
    changes neither the record nor the hook's exit code."""
    try:
        if os.environ.get("PYTEST_CURRENT_TEST") and (not os.environ.get("CLAUDE_PROJECT_DIR")
                                                      or os.environ.get("LAIATH_HOOK_ERROR_LOG")):
            return
        if os.environ.get("LAIATH_HOOK_ERROR_LOG") and not os.environ.get("CLAUDE_PROJECT_DIR"):
            return          # a redirected record with no project is a test; the cwd fallback below would write a cwd-relative `.laiath`
        root = _repo_root()
        if _is_test_checkout(root):
            return
        dirs = [os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")]
        if not any(os.path.isdir(d) for d in dirs):
            os.makedirs(dirs[1], exist_ok=True)
        sid = pl.get("session_id")
        line = json.dumps({"event_name": "hook.error", "timestamp": time.time(),
                           "session_id": sid if isinstance(sid, str) else "", "hook": hook, "mode": mode,
                           "key": key, "count": count}, ensure_ascii=True, default=str) + "\n"
        for d in dirs:
            if os.path.isdir(d):
                with open(os.path.join(d, "events.ndjson"), "a", encoding="utf-8") as f:
                    f.write(line)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise


DENY_REASON_MAX = 160


def record_deny(hook, kind, payload, reason, rule=None, token=None, sha=None):
    """Append one `hook.deny` line (event_name, timestamp, session_id, agent_id, agent_type, tool_name, hook, kind,
    the first DENY_REASON_MAX characters of the reason) to `events.ndjson` of every telemetry directory that exists,
    creating `.laiath/telemetry` when neither does and `<project>/.laiath` exists. Optional `rule`, `token` and `sha`
    (a caller-computed sha256 of the judged command, never the command) are written when given. Never the command, the
    file content or any other tool_input field. Writes only when CLAUDE_PROJECT_DIR names an existing directory (a hook run
    outside Claude Code or a test without a project writes nothing); under pytest nothing is written when
    LAIATH_HOOK_ERROR_LOG is set, as for `_telemetry_line`; with LAIATH_HOOK_REPLAY set (a replay of recorded commands) nothing
    is written. Returns None and never raises."""
    try:
        if os.environ.get("LAIATH_HOOK_REPLAY"):
            return None
        if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("LAIATH_HOOK_ERROR_LOG"):
            return None
        root = os.environ.get("CLAUDE_PROJECT_DIR")
        if not root or not os.path.isdir(root) or _is_test_checkout(root):
            return None
        dirs = [os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")]
        if not any(os.path.isdir(d) for d in dirs):
            if not os.path.isdir(os.path.join(root, ".laiath")):
                return None
            os.makedirs(dirs[1], exist_ok=True)
        pl = payload if isinstance(payload, dict) else {}

        def _s(k):
            v = pl.get(k)
            return v if isinstance(v, str) else ""

        row = {"event_name": "hook.deny", "timestamp": time.time(), "session_id": _s("session_id"),
               "agent_id": _s("agent_id"), "agent_type": _s("agent_type"), "tool_name": _s("tool_name"),
               "hook": str(hook), "kind": str(kind), "reason": str(reason or "")[:DENY_REASON_MAX]}
        for k, v in (("rule", rule), ("token", token), ("sha", sha)):
            if isinstance(v, str) and v:
                row[k] = v[:160]
        line = json.dumps(row, ensure_ascii=True) + "\n"
        for d in dirs:
            if os.path.isdir(d):
                with open(os.path.join(d, "events.ndjson"), "a", encoding="utf-8") as f:
                    f.write(line)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise
    return None


def append_event(root, obj):
    """Append one JSON object `obj` as a line to `events.ndjson` in every existing telemetry directory under `root`
    (`<root>/telemetry_local`, `<root>/.laiath/telemetry`). Never creates directories, skips the checkout under test
    (LAIATH_HOOK_TEST_CHECKOUT), and never raises (except SystemExit)."""
    try:
        if not isinstance(root, str) or not root or not os.path.isdir(root) or _is_test_checkout(root):
            return None
        if not isinstance(obj, dict):
            return None
        dirs = [os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")]
        if not any(os.path.isdir(d) for d in dirs):
            return None
        line = json.dumps(obj, ensure_ascii=True, default=str) + "\n"
        for d in dirs:
            if os.path.isdir(d):
                _append_text(os.path.join(d, "events.ndjson"), line)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise
    return None


def record_note(hook, key, detail, session_id=None):
    """Append one `hook.note` line (hook, key, detail cut to DENY_REASON_MAX; `session_id` when the caller has it (else CLAUDE_CODE_SESSION_ID / CLAUDE_SESSION_ID from the environment), so the run_tests telemetry-leak
    guard can tell a live session's own note from a test leak) through `append_event`. Writes only when
    CLAUDE_PROJECT_DIR names an existing directory; never into the checkout under test. Never raises."""
    try:
        if os.environ.get("LAIATH_HOOK_REPLAY"):
            return None
        row = {"event_name": "hook.note", "timestamp": time.time(), "hook": str(hook),
               "key": str(key)[:160], "detail": str(detail or "")[:DENY_REASON_MAX]}
        if not (isinstance(session_id, str) and session_id):
            # a caller without the payload still tags the note with the live session (the id the harness exports to hooks).
            session_id = next((v for v in (os.environ.get("CLAUDE_CODE_SESSION_ID"), os.environ.get("CLAUDE_SESSION_ID")) if v), None)
        if isinstance(session_id, str) and session_id:
            row["session_id"] = session_id
        append_event(os.environ.get("CLAUDE_PROJECT_DIR"), row)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise
    return None


# SID-009 M2 (docs/standards/hook-script-programming-standard.md section 8): a repeat denial of the same input is the delta only and stays within
# REPEAT_MAX_BYTES; the user `systemMessage` stays within SYSTEM_MAX_BYTES. One owner for every denying hook (the claim family and the
# option pipeline keep their own builders but call the same `repeat_form` / `system_cap`).
REPEAT_MAX_BYTES = 850
SYSTEM_MAX_BYTES = 200
REPEAT_KEYS_MAX = 100           # remembered (reason id, lineage) pairs per hook; the oldest is dropped first, so the file never grows without bound
_HEAD_RE = re.compile(r"^(?P<hook>[^\s:]+): (?P<verdict>denied|blocked)(?: again)? \((?P<rid>[^)]*)\) \u2014 (?P<what>.*)$")


def system_cap(text, limit=SYSTEM_MAX_BYTES, tail=""):
    """The user `systemMessage` text cut to at most `limit` bytes (default SYSTEM_MAX_BYTES) on a word boundary; the text as it is when it fits.
    `tail` (a notice that must stay whole, for example a lost-record notice) is appended after the cut, the text giving up the room."""
    if tail:
        tl = " ".join(str(tail).split())
        room = max(limit - len(tl.encode("utf-8", "replace")) - 1, 20)
        return (system_cap(text, room) + " " + tl) if len(tl.encode("utf-8", "replace")) + 21 <= limit else system_cap(str(text) + " " + tl, limit)
    t = " ".join(str(text).split())
    if len(t.encode("utf-8", "replace")) <= limit:
        return t
    cut = _cut_bytes(t, limit - 3)
    sp = cut.rfind(" ")
    if sp > limit // 2:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-") + "..."


def _lineage(payload):
    pl = payload if isinstance(payload, dict) else {}
    parts = [pl.get(k) for k in ("session_id", "agent_id")]
    parts = [x for x in parts if isinstance(x, str) and x]
    if not parts:
        parts = [x for x in (pl.get("agent_transcript_path"), pl.get("transcript_path")) if isinstance(x, str) and x][:1]
    return "|".join(parts)[:160] or "main"


def _repeat_touch(hook, rid, lineage):
    """True when this (reason id, lineage) was denied before by this hook; records the denial. State: `<project>/.laiath/.option-pipeline/
    hook-repeat/<hook>.json` (the directory of the option-pipeline state and of the hook-detail files), at most REPEAT_KEYS_MAX keys.
    No project directory, or any failure: False (the first-denial text)."""
    root = os.environ.get("CLAUDE_PROJECT_DIR")
    if not root or not os.path.isdir(root) or os.environ.get("LAIATH_HOOK_REPEAT_OFF") == "1":
        return False
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(hook))[:60]
    path = os.path.join(root, ".laiath", ".option-pipeline", "hook-repeat", safe + ".json")
    key = rid + "|" + lineage
    try:
        try:
            with _open_text(path) as fh:
                state = json.loads(fh.read(65536) or "{}")
        except (OSError, ValueError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        seen = key in state
        n = state.pop(key, 0)
        state[key] = (n if isinstance(n, int) else 0) + 1
        while len(state) > REPEAT_KEYS_MAX:
            state.pop(next(iter(state)))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".%d.tmp" % os.getpid()
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(state))
        os.replace(tmp, path)
        return seen
    except OSError:
        return False


def _open_text(path):
    return open(path, "r", encoding="utf-8")


def _blen(s):
    return len(s.encode("utf-8", "replace"))


_TIER_RE = re.compile(r"^(?:CRITICAL-GATE|CRITICAL|IMPORTANT|NOTE|TIP) RULE RC\d+: .*?\.(?=\s|$)")


def tier_sentence(what):
    """The leading rule-card tier sentence of `what` (`CRITICAL-GATE RULE RC23: ...`), else ""."""
    try:
        m = _TIER_RE.match(str(what))
        return m.group(0) if m else ""
    except Exception:
        return ""


def tier_prefix(rid):
    """`_rule_card.tiered_line(rid)`; "" on any error or unknown id. Never raises."""
    try:
        import _rule_card
        return _rule_card.tiered_line(rid) or ""
    except Exception:
        return ""


def lead_line(hook, verdict, rid, tier, what, limit=400):
    """`(line1, overflow)`: line 1 is `<hook>: <verdict> (<rid>) \u2014 <tier> <what>` when it fits `limit` bytes, else head + tier and the
    `what` as overflow (for a DETAIL line). No `tier`: `(head + what, None)`."""
    head = "%s: %s (%s) \u2014 " % (hook, verdict, rid)
    if not tier:
        return head + what, None
    full = head + tier + " " + what
    if _blen(full) <= limit:
        return full, None
    return head + tier, what


def _shape_repeat(lines, m):
    """The delta form of a first-denial `lines`: line 1 says `again` and the earlier reason, then NEXT and STOP, then the hand-back template, ALSO and DETAIL
    sections while they fit REPEAT_MAX_BYTES (REF and payload lines are dropped: the agent has them from the first denial)."""
    hook, verdict, rid, what = m.group("hook"), m.group("verdict"), m.group("rid"), m.group("what")
    ts = tier_sentence(what)
    if ts:
        what = what[len(ts):].lstrip()
    short = "%s: %s again (%s) \u2014 %s before for reason %s" % (hook, verdict, rid, verdict, rid)
    long_ = short if not what else short + "; " + (what[:1].lower() + what[1:] if len(what) > 1 and what[1].islower() else what)
    secs, cur, prev_hand = [], None, False                 # a label line plus its continuation lines is one section, kept or dropped whole
    for x in lines[1:]:
        if re.match(r"^(NEXT|STOP|ALSO|DETAIL|REF): ", x) and not (prev_hand and x.startswith("NEXT: ")):
            cur = [x]
            secs.append(cur)
            prev_hand = False
        elif re.match(r"^[A-Z][A-Z-]{3,}: ", x) and not re.match(r"^(NEXT|STOP|ALSO|DETAIL|REF): ", x):           # a hand-back template (`CAPTURE-FIRST-UNMET: <why>` + its `NEXT:` line) stays whole
            cur = [x]
            secs.append(cur)
            prev_hand = True
        elif cur is not None:
            cur.append(x)
            prev_hand = False
    def pick(label):
        return ["\n".join(c) for c in secs if c[0].startswith(label + ": ")]
    nxt = [x.split("\n")[0] for x in pick("NEXT")][:1]
    stop = [x.split("\n")[0] for x in pick("STOP")]
    also = pick("ALSO")
    hand = ["\n".join(c) for c in secs if re.match(r"^[A-Z][A-Z-]{3,}: ", c[0]) and not re.match(r"^(NEXT|STOP|ALSO|DETAIL|REF): ", c[0])]
    det = pick("DETAIL")
    tl = [ts] if ts else []
    budget = REPEAT_MAX_BYTES + len(ts.encode("utf-8", "replace"))
    base = [short] + tl + nxt + stop
    if _blen("\n".join(base)) > budget:                    # a long NEXT plus STOP: keep the first sentence of STOP, then cut NEXT last
        stop = [_cut_bytes(x, 160) for x in stop]
        base = [short] + tl + nxt + stop
        over = _blen("\n".join(base)) - budget
        if over > 0 and nxt:
            nxt = [_cut_bytes(nxt[0], _blen(nxt[0]) - over - 4).rstrip() + " ..."]
            base = [short] + tl + nxt + stop
    out = base
    if _blen("\n".join([long_] + base[1:])) <= budget and _blen(long_) <= 380:
        out = [long_] + base[1:]
    for x in hand + also + det:
        if _blen("\n".join(out + [x])) <= budget and max(_blen(y) for y in x.split("\n")) <= 400:
            out = out + [x]
    return "\n".join(out)


def shape_repeat(hook, text):
    """The delta form (<= REPEAT_MAX_BYTES) of a denial the caller already knows is a repeat (`stop_hook_active`, a stored block count); `text`
    as it is when it is not a `<hook>: denied|blocked (<id>) \u2014 ...` verdict text or already fits. Never raises."""
    try:
        t = str(text)
        m = _HEAD_RE.match(t.split("\n")[0])
        if not m or m.group("hook") != hook or _blen(t) <= REPEAT_MAX_BYTES + _blen(tier_sentence(m.group("what"))):
            return text
        return _shape_repeat(t.split("\n"), m)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise
        return text


def repeat_form(hook, payload, text):
    """`text` for the first denial of this (hook, reason id, lineage), the delta form (<= REPEAT_MAX_BYTES) for a repeat. Lineage = session id and
    agent id of the payload. Text that is not a `<hook>: denied|blocked (<id>) \u2014 ...` verdict line is returned as it is. Never raises."""
    try:
        t = str(text)
        lines = t.split("\n")
        m = _HEAD_RE.match(lines[0])
        if not m or m.group("hook") != hook:
            return text
        if not _repeat_touch(hook, m.group("rid"), _lineage(payload)):
            return text
        return _shape_repeat(lines, m)
    except BaseException as e:  # noqa: BLE001 - never raise
        if isinstance(e, SystemExit):
            raise
        return text


def record_hook_error(hook, exc, payload, mode):
    """Append one record; return it. A write failure is reported via rec['_record_failed']
    (not persisted). Never raises."""
    try:
        sha = _tb_sha(exc)
        key = f"hook:{hook}:{sha}"
        path = log_path(payload)
        pl = payload if isinstance(payload, dict) else {}
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z",
            "hook": hook,
            "event": pl.get("hook_event_name"),
            "tool": pl.get("tool_name"),
            "agent_type": pl.get("agent_type"),
            "mode": mode,
            "exc_type": type(exc).__name__,
            "msg": str(exc)[:2000],
            "tb_sha": sha,
            "frame": _frame(exc),
            "key": key,
            "count": _count_existing(path, key) + 1,
            "injected": isinstance(exc, HookFault) or hook in _fault_set(),
            "payload": payload,
        }
        rec["_log"] = path
        try:
            if not os.environ.get("LAIATH_HOOK_ERROR_LOG") and _is_test_checkout(_repo_root()):
                rec["_record_skipped"] = "test-checkout"       # a hook run by the hook test suite never writes into the live log of the tree under test
                _telemetry_line(hook, mode, pl, key, rec["count"])
                return rec
            line = json.dumps({k: v for k, v in rec.items() if k != "_log"}, ensure_ascii=True, default=str)
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            _append_text(path, line + "\n", _LOG_MAX)
        except BaseException as e:  # noqa: BLE001 - never raise
            if isinstance(e, SystemExit):
                raise
            rec["_record_failed"] = f"{type(e).__name__}: {e}"
        _telemetry_line(hook, mode, pl, key, rec["count"])
        return rec
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        return {"hook": hook, "mode": mode, "exc_type": type(exc).__name__, "msg": str(exc)[:300],
                "key": f"hook:{hook}:unknown", "count": 1, "_log": "?", "_record_failed": f"{type(e).__name__}: {e}"}


def _visible(count):
    return count in (1, 3) or (count > 3 and count % 10 == 0)


CLOSED_MSG_MAX = 300            # exception text kept in the closed deny's DETAIL line (characters, then cut by bytes)
CLOSED_DETAIL_MAX = 380         # the DETAIL line of the closed deny, in bytes (contract: no line over 400 B)


def _cut_bytes(text, limit):
    """`text` cut to at most `limit` bytes of UTF-8 on a character boundary."""
    b = str(text).encode("utf-8", "replace")
    return b.decode("utf-8", "ignore") if len(b) <= limit else b[:limit].decode("utf-8", "ignore")


def _one_line(text, limit):
    """`text` on one line (whitespace runs collapsed), cut to `limit` bytes."""
    return _cut_bytes(" ".join(str(text).split()), limit)


def _text(rec, mode):
    """Return `(user_txt, agent_txt)`. `user_txt` is the short plain statement of what happened
    (goes to `systemMessage`); `agent_txt` is the same plus the recovery steps (goes to the
    field Claude reads: `permissionDecisionReason` when denying, `additionalContext` otherwise)."""
    hook, count = rec.get("hook"), rec.get("count", 1)
    repeated = count >= 3
    prefix = "HOOK-ERROR-REPEATED" if repeated else "HOOK-ERROR"
    head = f"{prefix} {hook} {rec.get('exc_type')}: {str(rec.get('msg'))[:300]} [key={rec.get('key')} n={count}]"
    failed = rec.get("_record_failed")
    if mode == "closed":
        # Hook message contract (SID-009 M1): verdict line, NEXT on line 2, STOP, DETAIL; no line over 400 B, the whole text
        # well under 1300 B. The exception text is one DETAIL line cut to CLOSED_DETAIL_MAX bytes (the record holds all 2000 characters).
        label = f"{prefix} {hook} {rec.get('exc_type')}"
        detail = f"key={rec.get('key')} n={count}; {_one_line(rec.get('msg'), CLOSED_MSG_MAX)}"
        if failed:
            detail += f" record-failed: {_one_line(failed, 120)}"
        agent_txt = "\n".join([
            f"{hook}: denied (hook-error) \u2014 {_cut_bytes(label, 200)}: the gate failed inside, so this call is denied to be safe",
            f"NEXT: stop and report this hook error to main; main dispatches debug (SUBTASK line) to fix .claude/hooks/{hook}.py",
            "STOP: a denied call is not retried unchanged or routed around (another tool, a shell redirect); report the hook error.",
            "DETAIL: " + _cut_bytes(detail, CLOSED_DETAIL_MAX - len("DETAIL: ")),
        ])
        user_txt = _cut_bytes(f"{hook}: denied (hook-error) \u2014 {label}, denied to be safe (hook internal error).", 200)
    else:
        agent_txt = (f"{head} gate NOT enforced for this call; recorded in {rec.get('_log')}; "
                     f"check adjudicates (validation_status.py integrity)")
        if repeated:
            agent_txt += f". Repeated: dispatch debug to fix .claude/hooks/{hook}.py (PROTECTED-EDIT)"
        user_txt = f"{head} gate NOT enforced for this call (hook internal error; recorded)."
    if failed and mode != "closed":
        agent_txt += f" record-failed: {failed}"
        user_txt += f" record-failed: {failed}"
    return user_txt, agent_txt


def hook_error(hook, exc, payload, mode):
    """Record, emit the visible signal, exit 0. mode: 'open' | 'closed'. Never raises."""
    try:
        rec = record_hook_error(hook, exc, payload, mode)
        user_txt, agent_txt = _text(rec, mode)
        out = None
        if mode == "closed":
            # Claude reads `permissionDecisionReason`, so it carries the full recovery; the
            # user gets the short notice in `systemMessage`.
            out = {"systemMessage": system_cap(user_txt),
                   "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                          "permissionDecisionReason": repeat_form(hook, payload, agent_txt)}}
        # Open mode prints nothing to the model: the fault log and the `hook.error` telemetry line (written by
        # record_hook_error) are the debug visibility. Only a failed record stays a user-only fault line.
        elif rec.get("_record_failed"):
            out = {"systemMessage": user_txt}
        if out is not None:
            sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")
            sys.stdout.flush()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - last resort, still visible
        try:
            sys.stdout.write(json.dumps({"systemMessage": f"HOOK-ERROR {hook} record-failed: helper fault"}) + "\n")
        except BaseException:  # noqa: BLE001
            pass
    sys.exit(0)
