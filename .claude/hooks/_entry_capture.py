# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task-entry register capture (rule RC21).

`capture(payload)` appends one `prompt` row for a typed UserPromptSubmit prompt to the hook-owned session file
`.laiath/.entries/<session>.jsonl` and stamps `.laiath/.entries/.canary`. It never prints, never blocks or edits the
prompt, reads no transcript, runs no subprocess, writes only under `.laiath/.entries/`, and fails open: any error goes
to `_hook_errors.record_hook_error` (mode "note") and the call returns None. Typed secrets are redacted before the row
is built; files are mode 0600. Called from `claim-handback-ledger.py` main(); stdlib only.
"""
import hashlib
import json
import os
import re
import time

HOOK = "entry-capture"
HEAD_BYTES = 8192
TAIL_BYTES = 2048
ROW_MAX = 12288
_SESSION_RE = re.compile(r"[^A-Za-z0-9_-]")

# kind, pattern; the first match order is irrelevant, each is replaced in turn.
_REDACT = (
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?")),
    ("token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{8,}|AKIA[A-Z0-9]{8,})")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I)),
    ("password", re.compile(r"\b(?:password|passwd|secret|token)\s*[:=]\s*\S+", re.I)),
)
# prefix class of non-typed prompts (same classes `last_real_user_text` excludes)
_AUTO_PREFIXES = ("<task-notification", "<system-reminder", "<agent-message", "another claude session sent a message")


def redact(text):
    for kind, rx in _REDACT:
        text = rx.sub("[REDACTED:%s]" % kind, text)
    return text


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _within(path, root):
    try:
        p = os.path.realpath(path)
        r = os.path.realpath(root)
        return p == r or p.startswith(r + os.sep)
    except Exception:
        return False


def _is_auto(text):
    return text.lstrip().lower().startswith(_AUTO_PREFIXES)


def _row(prompt, session, payload):
    text = redact(prompt)
    raw = text.encode("utf-8", errors="replace")
    sha = hashlib.sha256(raw).hexdigest()
    ts = time.time()
    row = {
        "v": 1, "op": "prompt", "pid": "P%d-%s" % (int(ts * 1000), sha[:8]),
        "ts": round(ts, 3), "session": session, "len": len(raw), "sha": sha,
        "payload_keys": sorted(str(k) for k in payload), "auto": _is_auto(text),
    }
    head, tail = HEAD_BYTES, TAIL_BYTES
    while True:
        if len(raw) > head + tail:
            row["trunc"] = True
            row["text"] = raw[:head].decode("utf-8", errors="ignore")
            row["tail"] = raw[-tail:].decode("utf-8", errors="ignore")
        else:
            row["text"] = raw.decode("utf-8", errors="replace")
            row.pop("trunc", None)
            row.pop("tail", None)
        line = json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n"
        if len(line.encode("utf-8")) <= ROW_MAX or head <= 256:
            return line if len(line.encode("utf-8")) <= ROW_MAX else None
        head, tail = head // 2, tail // 2
        if len(raw) <= head + tail:
            raw = raw[: head + tail]


def _append(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


ALT_SUFFIX = ".alt.jsonl"   # sanitized session ids hold no ".", so `<sid>.alt.jsonl` never names another session's file


def session_path(d, session):
    """The live session file: `<session>.alt.jsonl` once it exists (sticky, see `_append_session`), else `<session>.jsonl`.
    Readers (`entries.py`, `_option_pipeline._session_file`) use the same rule."""
    alt = os.path.join(d, session + ALT_SUFFIX)
    return alt if os.path.isfile(alt) else os.path.join(d, session + ".jsonl")


def _append_session(d, session, data):
    """Append to the live session file; when `<session>.jsonl` cannot be opened (PermissionError: a per-file access
    denial seen on Windows, where even the owner gets ACCESS_DENIED), switch to `<session>.alt.jsonl` for good."""
    path = session_path(d, session)
    try:
        _append(path, data)
    except PermissionError:
        if path.endswith(ALT_SUFFIX):
            raise
        _append(os.path.join(d, session + ALT_SUFFIX), data)


def capture(payload, root=None):
    """Append the prompt row. Returns the row line on success, None otherwise. Never raises, never prints."""
    try:
        if not isinstance(payload, dict):
            return None
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            return None
        root = root or _repo_root()
        cwd = payload.get("cwd")
        if isinstance(cwd, str) and cwd and not _within(cwd, root):
            return None
        session = _SESSION_RE.sub("", str(payload.get("session_id") or ""))[:64] or "unknown"
        line = _row(prompt, session, payload)
        if line is None:
            return None
        d = os.path.join(root, ".laiath", ".entries")
        os.makedirs(d, mode=0o700, exist_ok=True)
        _append_session(d, session, line.encode("utf-8"))
        _append(os.path.join(d, ".canary"), (str(int(time.time())) + "\n").encode("ascii"))
        return line
    except BaseException as e:  # fail open, record the error
        if isinstance(e, (SystemExit, KeyboardInterrupt)):
            raise
        try:
            from _hook_errors import record_hook_error
            record_hook_error(HOOK, e, payload if isinstance(payload, dict) else None, "note")
        except Exception:
            pass
        return None
