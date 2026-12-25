# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Append-only claim ledger (claim-audit plan sections 2, 4.0 and S0): one JSONL file per session.

Hooks are the only writers. Rows carry `seq`, a hash chain (`prev`, `h`) and are mirrored by an anchor file.
Stdlib only; no hook may import a third-party package. Functions never raise into a hook for I/O trouble:
they return None / record a gap and the caller fails open (plan principle 5).

Layout under `<root>/.laiath/.claim-ledger/`: `<session>.jsonl`, `<session>.lock`, `<session>.anchor`,
`gaps.jsonl` (events that could not be written).
"""
import errno
import hashlib
import hmac
import json
import math
import os
import re
import sys
import threading
import time

try:  # POSIX
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

import _claim_fold as F
import _claim_schema as S
import _safe_io as IO

ZERO = "0" * 64
_TEXT = "utf-8"       # every TEXT reader of a hook-written file reads it with `errors="replace"` and catches ValueError too:
#                      non-UTF-8 bytes (an operator edit, a forged file) decide by rule and never raise (R21-A-2)
# Bounds of the hook-side files (R2-Y-1): every read and append goes through `_safe_io` (regular files only, never a FIFO
# or device, bounded), so a replaced or oversized file is a recorded outcome and never a hang or a memory run.
LEDGER_MAX_BYTES = 64 * 1024 * 1024     # one session ledger: over this it is a `read_error` and nothing is appended to it
GAPS_MAX_BYTES = 1024 * 1024            # gaps.jsonl stops taking lines at this size (a drain empties it)
GAPS_READ_MAX_BYTES = 4 * GAPS_MAX_BYTES
SMALL_MAX_BYTES = 1024 * 1024           # anchor and kill-switch files


# ---- paths -------------------------------------------------------------------
def project_root(start=None):
    """CLAUDE_PROJECT_DIR if set, else the nearest ancestor of `start` (default cwd) holding `.laiath/`.

    Worktree-safe: a task worktree is its own project dir and owns its own ledger directory."""
    env = os.environ.get("CLAUDE_PROJECT_DIR")
    if env:
        return os.path.realpath(env)
    start = start if isinstance(start, str) and start else None        # a payload `cwd` of any other type (a forged field) is no start (R1-B-3)
    d = os.path.realpath(start or os.getcwd())        # the real path: a symlinked cwd is walked from where it points, not along its link name (N13, R1-ca4-5)
    while True:
        if os.path.isdir(os.path.join(d, ".laiath")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.realpath(start or os.getcwd())
        d = parent


def ledger_dir(root):
    return os.path.join(root, ".laiath", ".claim-ledger")


class SessionUnreadable(ValueError):
    """The hook payload has no usable `session_id` (the field is unprobed, plan section 0). There is no shared fallback
    ledger and no `None:main` owner: a writer fails open and records `hook_gap(field_unreadable, what=session_id)`."""


def session_ok(session):
    """A usable session id: a non-blank string."""
    return isinstance(session, str) and bool(session.strip())


def _safe(session):
    if not session_ok(session):
        raise SessionUnreadable(repr(session))
    s = re.sub(r"[^A-Za-z0-9_.-]", "_", session.strip())
    return s[:120]


def ledger_path(root, session):
    return os.path.join(ledger_dir(root), _safe(session) + ".jsonl")


def owner_key(session, agent_id=None):
    if not session_ok(session):
        raise SessionUnreadable(repr(session))
    if agent_id and not isinstance(agent_id, str):        # an `agent_id` of another type is still a subagent: never `main`
        agent_id = "agent-unreadable"
    return f"{session}:{(agent_id or 'main')[:120]}"


def call_id(payload):
    """The `data.call` of a hook call: the payload's `tool_use_id` when it is a non-blank string, else None (the field is
    unprobed: rows without `call` are each their own call in the funnel and C2, and the hook records
    `hook_gap(field_unreadable, what=tool_use_id)` once for the call, see `unreadable`)."""
    v = payload.get("tool_use_id") if isinstance(payload, dict) else None
    return v if isinstance(v, str) and v.strip() else None


def unreadable(root, session, what):
    """Record that a hook input field was unreadable, never raising: with a usable `session` the gap is mirrored into
    that ledger as `hook_gap(field_unreadable, what)` (the next `transact` or `append` drains it); without one (what is
    `session_id`) it stays in `gaps.jsonl` with `session: null`, never in a shared `nosession` ledger. `what` is one of
    the schema list `unreadable_fields`. BOUNDED: one line per (session, what) in the spool at a time, and the drain
    mirrors one `hook_gap` per (session, what) in a ledger, so a field that is unreadable on every call adds nothing
    after the first (the spool holds at most four `session: null` lines for good: one per field)."""
    sess = session if session_ok(session) else None
    if _spooled(root, sess, "field_unreadable", what):
        return
    _gap(root, sess, "field_unreadable", what=what)


IMPORT_STDIN_MAX_BYTES = 1024 * 1024


def import_gap(hook, what, exc, stdin=None):
    """The gap record of a claim hook that exits because its helper module failed to import (N9). The shell has not read stdin yet, so
    this reads it (at most `IMPORT_STDIN_MAX_BYTES`) for the `session_id` and `cwd`, and spools ONE `hold_not_judged` line whose `what` is
    `<hook name with _>_<what>` (for example `claim_main_stop_helper_import`) to `gaps.jsonl` of the project root, with the sanitised
    session id (None when the payload has none); the next ledger write of that session mirrors it as a `hook_gap` row. Never raises, so
    the caller's fail-open exit is unchanged; it needs only this module, which does not import the helper that failed
    (`claim-author-register-gate.py` keeps its own stdlib-only copy because it must also survive a failure of this module)."""
    try:
        try:
            raw = (stdin or sys.stdin.buffer).read(IMPORT_STDIN_MAX_BYTES)
            payload = json.loads(raw.decode("utf-8", "replace"))
        except Exception:
            payload = None
        payload = payload if isinstance(payload, dict) else {}
        sid = payload.get("session_id")
        root = project_root(payload.get("cwd"))
        _gap(root, sid if isinstance(sid, str) else None, "hold_not_judged",
             what=(re.sub(r"[^A-Za-z0-9]", "_", str(hook)) + "_" + re.sub(r"[^A-Za-z0-9]", "_", str(what)))[:80])
    except Exception:
        pass


def _spooled(root, session, kind, what):
    """Does `gaps.jsonl` already hold a line of this (session, kind, what)? Never raises (False when unreadable)."""
    want = _safe(session) if session_ok(session) else None
    try:
        text = IO.read_text(os.path.join(ledger_dir(root), "gaps.jsonl"), GAPS_READ_MAX_BYTES)
        for ln in text.splitlines():
            try:
                g = json.loads(ln)
            except (ValueError, RecursionError):
                continue
            if (isinstance(g, dict) and g.get("kind") == kind and g.get("session") == want
                    and g.get("what") == what):
                return True
    except (OSError, ValueError):                      # ValueError: a text reader that still met undecodable bytes (R21-A-2)
        pass
    return False


def is_headless(env=None):
    """Same contract as `headless-main-gate.py::_is_headless` (that hook's file name is hyphenated and cannot
    be imported): headless goal runs set LAIATH_HEADLESS_GOAL=1."""
    return (env if env is not None else os.environ).get("LAIATH_HEADLESS_GOAL") == "1"


# ---- hashing -----------------------------------------------------------------
def _canon(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _hash(prev, row_wo_h):
    return hashlib.sha256((prev + _canon(row_wo_h)).encode("utf-8")).hexdigest()


# ---- keyed seals (slice S6, active: the shipped schema sets `integrity.seal` true, DR-S2-1, claim_schema.json:65) ------------
# A sealed row carries `s`, the HMAC-SHA256 of the canonical row without `s` and `h` (so the seal binds `prev`, the chain
# position). `s` is part of the hashed row (`h = _hash(prev, row with s)`), so a sealed row is still an ordinary chain link:
# `read_rows` reports no problem for it and `row_problem` ignores the key. The anchor of a sealed ledger gains `sf` (the `seq` of
# the first sealed row) and `ah` (the HMAC over the tail `seq`, the tail `h` and `sf`): a truncated tail, a stripped ledger and a
# moved boundary then disagree with a tag only the key holder can write. The key is 32 random bytes under `<project root>/.laiath/.claim-audit/`, never under HOME;
# a same-user agent can read it, so the seal raises the cost of a forgery and is not a boundary.
SEAL_KEY_BYTES = 32
KEY_FILE_ENV = "CLAIM_AUDIT_SEAL_KEY_FILE"      # names a per-run seal key file (P4); the hook that provisions it and the guard that protects it read it here
SEAL_PROBLEM_CAP = 16          # rows named per problem head: a ledger of forged rows names the first few, not every one
_SMALL_INT = 2 ** 62


def _small_int(v):
    return isinstance(v, int) and not isinstance(v, bool) and -_SMALL_INT < v < _SMALL_INT


def key_path(env=None, session=None, root=None):
    """The seal key file. Without `session`: schema `integrity.key_path`, a relative one read from the project root (`<root>/.laiath/.claim-audit/seal.key`),
    a leading `~` read from `HOME` of `env` (default the process environment); None when the schema names none, or when the default location has no
    project root that holds a `.laiath` directory (the key is never put anywhere else, HOME included). With a `session` id (UD-8, G38): the per-session
    key file `<safe session id>.key` inside `session_key_dir(env, root)`, so parallel conversation sessions never share or overwrite a key; None for an
    unusable session id or when no key folder can be named. A non-empty `CLAIM_AUDIT_SEAL_KEY_FILE` of `env` names a per-run key file instead and wins
    in both forms (CI and headless runs: the run wrapper sets it to a file under the run directory; the same code path, a different file).
    `root` is the project root (default `project_root()`, which reads `CLAUDE_PROJECT_DIR` of `env`)."""
    over = (os.environ if env is None else env).get(KEY_FILE_ENV)
    if isinstance(over, str) and over and "\0" not in over:
        return over
    if session is None:
        return _global_key_path(env, root)
    if not session_ok(session):
        return None
    d = session_key_dir(env, root)
    return os.path.join(d, _safe(session) + ".key") if d else None


def guarded_key_path(env=None, root=None):
    """The key file the S6 guard protects: `key_path(env, root=root)` with the same override rule, but the default location is named even where `root` holds no
    `.laiath` folder yet (a model must not be able to plant the key folder before the folder exists). None only when the schema names no key file."""
    over = (os.environ if env is None else env).get(KEY_FILE_ENV)
    if isinstance(over, str) and over and "\0" not in over:
        return over
    return _global_key_path(env, root, exists=False)


def _key_root(env=None, root=None, exists=True):
    """The project root the default key folder sits under: `root`, else the project root of `env` (its `CLAUDE_PROJECT_DIR`, else the nearest ancestor of the
    working directory that holds `.laiath`). With `exists` (the default) None unless that root holds a `.laiath` directory: nothing is created, and no key is looked up, anywhere else."""
    if not (isinstance(root, str) and root and "\0" not in root):
        cp = (os.environ if env is None else env).get("CLAUDE_PROJECT_DIR")
        try:
            root = os.path.realpath(cp) if isinstance(cp, str) and cp and "\0" not in cp else project_root()
        except (OSError, ValueError):
            return None
    return root if not exists or os.path.isdir(os.path.join(root, ".laiath")) else None


def _global_key_path(env=None, root=None, exists=True):
    p = S.integrity().get("key_path")
    if not isinstance(p, str) or not p:
        return None
    if p.startswith("~"):
        home = (os.environ if env is None else env).get("HOME")
        return home + p[1:] if isinstance(home, str) and home else os.path.expanduser(p)
    if os.path.isabs(p):
        return p
    r = _key_root(env, root, exists)
    return os.path.join(r, p) if r else None


SESSION_KEY_DIR = "sessions"      # the folder of the per-session key files, a child of the folder of `integrity.key_path`


def session_key_dir(env=None, root=None):
    """The directory of the per-session seal keys (and of any per-session state that must sit outside the ledger chain, DR-F3):
    `<folder of integrity.key_path>/sessions`, so the S6 guard's protection of the key folder covers it. None when the schema names no key file
    or the project root holds no `.laiath` directory."""
    g = _global_key_path(env, root)
    return os.path.join(os.path.dirname(g), SESSION_KEY_DIR) if g else None


def _read_key(path):
    try:
        raw = IO.read_bytes(path, SEAL_KEY_BYTES + 1, binary=True)
    except FileNotFoundError:
        return None
    return raw if len(raw) == SEAL_KEY_BYTES else None


def load_key(path=None, create=False):
    """The 32-byte seal key at `path` (default `key_path()`), or None: no file, a file that is no regular file of exactly 32 bytes (a
    FIFO, a directory, a short or long file: never replaced), unreadable, or its folder not writable when `create` is true. `create`
    writes a fresh key (directory 0700, file 0600, written beside the target and linked in, so a racing creator never sees a
    half-written key and the first link wins). Never raises."""
    path = path or key_path()
    if not isinstance(path, str) or not path:
        return None
    try:
        key = _read_key(path)
        if key is not None or not create:
            return key
        if os.path.lexists(path):                  # a racing creator linked it since the read above: read again (a non-key file stays None, never replaced)
            return _read_key(path)
        d = os.path.dirname(path)
        missing = []                                # every directory this call creates is owner-only (`makedirs` gives the mode to the leaf alone: the per-session key folder sits under the key folder)
        p = d
        while p and not os.path.isdir(p) and os.path.dirname(p) != p:
            missing.append(p)
            p = os.path.dirname(p)
        for m in reversed(missing):
            try:
                os.mkdir(m, 0o700)
            except FileExistsError:
                pass
        os.makedirs(d, mode=0o700, exist_ok=True)
        tmp = os.path.join(d, ".seal.key.%d.%s.tmp" % (os.getpid(), os.urandom(6).hex()))
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | IO.BINARY, 0o600)
        try:
            os.write(fd, os.urandom(SEAL_KEY_BYTES))
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp)
        return _read_key(path)
    except (OSError, ValueError, TypeError):
        return None


def _seal_hex(key, row):
    body = {k: v for k, v in row.items() if k not in ("s", "h")}
    return hmac.new(key, _canon(body).encode("utf-8"), hashlib.sha256).hexdigest()


def seal_row(key, row):
    """`row` (without `h`) with its seal `s`. The writers call it before the hash, only while `integrity.seal` is on."""
    return dict(row, s=_seal_hex(key, row))


def _tag(key, seq, h, sf):
    return hmac.new(key, ("%d|%s|%d" % (seq, h, sf)).encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()      # a forged `h` with a lone surrogate is a mismatch, never an exception


def _same(a, b):
    return isinstance(a, str) and isinstance(b, str) and hmac.compare_digest(a.encode("utf-8", "replace"), b.encode("utf-8", "replace"))


def _anchor_tag_ok(key, anchor):
    a = anchor if isinstance(anchor, dict) else {}
    return (_small_int(a.get("seq")) and isinstance(a.get("h"), str) and _small_int(a.get("sf"))
            and _same(a.get("ah"), _tag(key, a["seq"], a["h"], a["sf"])))


def read_anchor(root, session):
    """The anchor object of a session, or None (no file, unreadable, no object). Never raises."""
    try:
        a = json.loads(IO.read_text(os.path.join(ledger_dir(root), _safe(session) + ".anchor"), SMALL_MAX_BYTES))
    except (OSError, ValueError, RecursionError, TypeError):
        return None
    return a if isinstance(a, dict) else None


def verify_seals(rows, key, anchor):
    """The seal problems of a ledger (names of the schema list `seal_problems`, each `<name>` or `<name>:seq<n>`, at most `SEAL_PROBLEM_CAP`
    rows per head). `rows` are the rows `read_rows` returned (with `h`), `key` the seal key (None: unavailable), `anchor` the anchor
    object (None: no anchor). A ledger with no sealed row and an anchor with no `sf` or `ah` is a pre-activation ledger and has no problem
    (accepted residual: a forger without the key can recompute the unkeyed chain, so such a ledger is not detected). Otherwise
      seal_key_unavailable   the ledger is sealed but there is no key;
      seal_mismatch          a row's `s` is not the HMAC of the row (a flipped bit, a replaced, reordered or deleted row changes `prev`, a key swap);
      seal_missing           a row at or after `sealed_from` carries no `s`; `sealed_from` is the anchor's `sf` when its tag verifies, else the
                             first sealed row (rows before it are the pre-activation prefix and are tolerated);
      seal_anchor_mismatch   the anchor has no valid tag, its `sf` is not the first sealed row, or its tail is not the ledger's tail
                             (a truncated or stripped ledger, a replaced anchor, a moved boundary).
    Pure and total over any rows (a forged field type, a huge integer, a non-string seal)."""
    rows = [r for r in S.as_list(rows) if isinstance(r, dict)]
    a = anchor if isinstance(anchor, dict) else {}
    sealed = [r for r in rows if "s" in r]
    if not (sealed or "ah" in a or "sf" in a):
        return []
    if key is None:
        return ["seal_key_unavailable"]
    seqs = [r["seq"] for r in sealed if _small_int(r.get("seq"))]
    first = min(seqs) if seqs else None
    tail = rows[-1] if rows else None
    tag_ok = _anchor_tag_ok(key, a)
    anchor_ok = tag_ok and a["sf"] == first and (tail is None or (a["seq"] == tail.get("seq") and a["h"] == tail.get("h")))
    boundary = a["sf"] if tag_ok else first
    bad, missing = [], []
    for r in rows:
        seq = r.get("seq")
        txt = "seq%d" % seq if _small_int(seq) and seq >= 0 else "seq?"
        if "s" in r:
            if not _same(r["s"], _seal_hex(key, r)) and len(bad) < SEAL_PROBLEM_CAP:
                bad.append("seal_mismatch:" + txt)
        elif boundary is not None and _small_int(seq) and seq >= boundary and len(missing) < SEAL_PROBLEM_CAP:
            missing.append("seal_missing:" + txt)
    return bad + missing + ([] if anchor_ok else ["seal_anchor_mismatch"])


# ---- locking -----------------------------------------------------------------
def _lock_site():
    """`file:function` of the first caller outside this module (the lock holder's call site), else the nearest function here."""
    try:
        f, here, inner = sys._getframe(2), __file__, None
        while f is not None:
            if f.f_code.co_filename != here:
                return f"{os.path.basename(f.f_code.co_filename)}:{f.f_code.co_name}"
            inner = inner or f.f_code.co_name
            f = f.f_back
        return f"_claim_ledger.py:{inner}"
    except Exception:
        return "unknown"


LAST_LOCK = {}     # telemetry of the last lock of this process: wait_ms, hold_ms, site (read by tests and the gap rows)


class _Lock:
    """Per-session ledger lock. Telemetry only (wait, hold, holder call site); the wait bound and fail-open are unchanged.
    The holder writes `<site> <epoch>` into the lock file while it holds the lock, so a timed-out waiter can name it."""
    def __init__(self, path, wait):
        self.path, self.wait, self.fh, self.ticket = path, wait, None, None
        self.site, self.t_wait, self.t_held = _lock_site(), None, None

    def _holder(self):
        try:
            self.fh.seek(0)
            site, _, ts = self.fh.read(512).strip().rpartition(" ")
            return site or None, (int(max(0.0, time.time() - float(ts)) * 1000) if ts else None)
        except Exception:
            return None, None

    def _drop_ticket(self):
        if self.ticket:
            try:
                os.unlink(self.ticket)
            except OSError:
                pass
            self.ticket = None

    def _my_turn(self):
        """FIFO fairness: True when this waiter's ticket is the oldest live one. Any OSError disables the queue (plain polling)."""
        try:
            qdir = self.path + ".q"
            stale = time.time() - max(self.wait, 1) * 2
            live = []
            for name in os.listdir(qdir):
                try:
                    if os.stat(os.path.join(qdir, name)).st_mtime < stale:
                        os.unlink(os.path.join(qdir, name))
                        continue
                except OSError:
                    continue
                live.append(name)
            return not live or min(live) == os.path.basename(self.ticket)
        except OSError:
            self.ticket = None
            return True

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "a+")
        self.t_wait = time.monotonic()
        deadline = self.t_wait + self.wait
        try:
            os.makedirs(self.path + ".q", exist_ok=True)
            self.ticket = os.path.join(self.path + ".q", f"{time.time_ns():020d}-{os.getpid()}-{threading.get_ident()}")
            open(self.ticket, "w").close()
        except OSError:
            self.ticket = None
        while True:
            try:
                if self.ticket and not self._my_turn():
                    raise BlockingIOError
                if fcntl:
                    fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                self.t_held = time.monotonic()
                self._drop_ticket()
                LAST_LOCK.clear()
                LAST_LOCK.update(wait_ms=int((self.t_held - self.t_wait) * 1000), site=self.site)
                if fcntl:                                  # byte 0 is the byte-range lock on Windows: holder note is POSIX only
                    try:
                        self.fh.seek(0)
                        self.fh.truncate()
                        self.fh.write(f"{self.site} {time.time():.3f}")
                        self.fh.flush()
                    except Exception:
                        pass
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    h_site, h_ms = self._holder() if fcntl else (None, None)
                    err = TimeoutError("claim ledger lock wait exceeded")
                    err.telemetry = {"wait_ms": int((time.monotonic() - self.t_wait) * 1000), "waiter_site": self.site,
                                     "holder_site": h_site, "holder_hold_ms": h_ms}
                    self._drop_ticket()
                    self.fh.close()
                    self.fh = None
                    raise err
                time.sleep(0.02)

    def __exit__(self, *exc):
        if self.fh is not None:
            try:
                if self.t_held is not None:
                    LAST_LOCK["hold_ms"] = int((time.monotonic() - self.t_held) * 1000)
                if fcntl:
                    try:
                        self.fh.seek(0)
                        self.fh.truncate()
                    except Exception:
                        pass
                    fcntl.flock(self.fh, fcntl.LOCK_UN)
                else:
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self.fh.close()
        return False


def _lock_fields(exc):
    """Telemetry fields a `lock_timeout` gap carries (wait_ms, waiter_site, holder_site, holder_hold_ms); empty when absent."""
    t = getattr(exc, "telemetry", None)
    return dict(t) if isinstance(t, dict) else {}


_FAILED = []     # spool writes that failed in this process (R3-Y-3): the hook shell turns them into a visible HOOK-ERROR


class GapNotRecorded(OSError):
    """An event that had to be recorded in `gaps.jsonl` could not be (the spool is a FIFO, is full or unwritable)."""


def note_failure(what, exc):
    """Remember a swallowed write so the hook shell can say so; never raises."""
    if len(_FAILED) < 8:
        _FAILED.append(GapNotRecorded(f"{what}: {exc.__class__.__name__}: {exc}"[:300]))


def take_failures():
    """The swallowed writes of this process so far, cleared."""
    out = list(_FAILED)
    del _FAILED[:]
    return out


def _gap(root, session, kind, **extra):
    """Record an event that could not be written; never raises. Returns True when the spool line was written. A failed
    spool write is not silent: it is remembered (`take_failures`) and the hook shell raises the visible HOOK-ERROR (R3-Y-3)."""
    try:
        os.makedirs(ledger_dir(root), exist_ok=True)
        row = {"ts": time.time(), "session": _safe(session) if session_ok(session) else None, "kind": kind}
        row.update(extra)
        IO.append_text(os.path.join(ledger_dir(root), "gaps.jsonl"), _canon(row) + "\n", max_size=GAPS_MAX_BYTES)
        return True
    except Exception as e:
        note_failure("gap " + str(kind), e)
        return False


# ---- reading -----------------------------------------------------------------
def _parse_row(line):
    """The row of one ledger line, or None when the line is not a row (not JSON, not an object, no `h` or `seq`). The one
    definition of "a complete line": `read_rows` keeps such a line even when it lacks the trailing newline and
    `_truncate_torn` keeps it too (it only adds the newline); a line that fails here is the torn tail of a crash."""
    try:
        row = json.loads(line.decode("utf-8"))
    except Exception:
        return None
    return row if isinstance(row, dict) and "h" in row and "seq" in row else None


def read_rows(root, session):
    """Returns (rows, problems). Rows are the valid chain; a torn last line is ignored silently; every other
    defect (corrupt line, seq gap, chain break, anchor mismatch) is listed in `problems` and the rows keep
    their order. A chain break does not stop the fold; the gates fail open on it only a bounded number of times: at most `chain_break_failopen_max`
    per session, counted by `chain_break_gate` (the one rule of the six decisions; `root` selects its counter file), and the next call is a deny."""
    if not session_ok(session):
        return [], []                                  # no ledger without a session id (a writer records the gap)
    path = ledger_path(root, session)
    rows, problems = [], []
    try:
        raw = IO.read_bytes(path, LEDGER_MAX_BYTES)
    except FileNotFoundError:
        return rows, problems
    except OSError as e:
        return rows, [f"read_error:{e.__class__.__name__}"]
    lines = raw.split(b"\n")
    torn = bool(lines and lines[-1])          # no trailing newline: last line may be partial
    if not torn:
        lines = lines[:-1]
    st = _Scan()
    _scan_lines(lines, st, torn)
    return st.rows, st.problems + _anchor_problems(root, session, st.rows)


class _Scan:
    """The state of a ledger scan: the valid rows, the problems found so far, the chain head (`prev`, `last_seq`) and the number
    of lines already consumed. `read_rows` runs one over the whole file; the pre-lock read of `transact`/`append` runs one over the
    complete lines it saw and the locked section continues it over the lines appended since (`_extend`)."""
    __slots__ = ("rows", "problems", "prev", "last_seq", "nlines", "nbytes", "tail", "fold")

    def __init__(self):
        self.rows, self.problems, self.prev, self.last_seq, self.nlines = [], [], ZERO, 0, 0
        self.nbytes, self.tail, self.fold = 0, b"", None


def _scan_lines(lines, st, torn):
    """Consume ledger lines into `st` (the one chain/seq/corrupt-line definition of `read_rows`); `torn`: the last of `lines` has
    no trailing newline and is tolerated when it does not parse."""
    rows, problems, prev, last_seq = st.rows, st.problems, st.prev, st.last_seq
    for j, ln in enumerate(lines):
        i = st.nlines + j
        row = _parse_row(ln)
        if row is None:
            if torn and j == len(lines) - 1:
                continue                      # tolerated: torn last line
            problems.append(f"corrupt_line:{i + 1}")
            continue
        h = row.pop("h")
        if row.get("prev") != prev or _hash(row.get("prev", ""), row) != h:
            problems.append(f"chain_break:seq{row.get('seq')}")
        if not isinstance(row["seq"], int) or isinstance(row["seq"], bool):
            # a forged row: its `seq` cannot be ordered. It is not a usable row (the next appender would do arithmetic on
            # it) but a hash-chain break (the gates fail open on it at most `chain_break_failopen_max` times per session, `chain_break_gate`); the chain goes on from its hash
            if not problems or not problems[-1].startswith(f"chain_break:seq{row['seq']}"):
                problems.append(f"chain_break:seq{row['seq']}")
            prev = h
            continue
        if row["seq"] != last_seq + 1:
            problems.append(f"seq_gap:{last_seq}->{row['seq']}")
        row["h"] = h
        prev, last_seq = h, row["seq"]
        rows.append(row)
    st.prev, st.last_seq = prev, last_seq
    st.nlines += len(lines)


def _anchor_problems(root, session, rows):
    """The anchor problems of `read_rows` for `rows` (the last row must match the anchor file)."""
    problems = []
    try:
        a = json.loads(IO.read_text(os.path.join(ledger_dir(root), _safe(session) + ".anchor"), SMALL_MAX_BYTES))
        if rows and (a.get("seq") != rows[-1]["seq"] or a.get("h") != rows[-1]["h"]):
            problems.append("anchor_mismatch")
    except FileNotFoundError:
        if rows:
            problems.append("anchor_missing")
    except Exception:
        problems.append("anchor_unreadable")
    return problems


def _preread(root, session, with_fold):
    """Read the ledger BEFORE the lock is taken: the scan (and, for `transact`, the fold) of the complete lines seen now, so the locked
    section only continues it over the lines appended meanwhile (`_extend`) instead of re-reading and re-folding the whole file (the lock
    hold was read + fold, about 0.5 s on a 4 MB ledger, against `lock_wait_s`). Returns a `_Scan` or None; never raises (None = take the
    full read under the lock, the previous behaviour). Nothing from it is trusted without `_extend`'s tail check."""
    try:
        if not session_ok(session):
            return None
        raw = IO.read_bytes(ledger_path(root, session), LEDGER_MAX_BYTES)
        cut = raw.rfind(b"\n") + 1
        if cut == 0:
            return None
        st = _Scan()
        _scan_lines(raw[:cut].split(b"\n")[:-1], st, False)
        st.nbytes = cut
        st.tail = raw[raw.rfind(b"\n", 0, cut - 1) + 1:cut]
        if with_fold:
            st.fold = F.Fold()
            for row in st.rows:
                st.fold.apply(row)
        return st
    except Exception:
        return None


def _extend(root, session, pre):
    """Under the lock: continue the pre-lock scan `pre` over the lines appended since. Returns `(rows, problems, fold or None, new_rows)`
    equal to what `read_rows` (and `F.fold` before its final expiry) would give for the whole file, or None when that cannot be shown
    (the file shrank or its last pre-read line changed, an unterminated tail, an unreadable file): the caller then does the full read."""
    try:
        path = ledger_path(root, session)
        IO.check_regular(path, LEDGER_MAX_BYTES)
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size < pre.nbytes or size > LEDGER_MAX_BYTES:
                return None
            f.seek(pre.nbytes - len(pre.tail))
            buf = f.read()
        if not buf.startswith(pre.tail):
            return None
        delta = buf[len(pre.tail):]
        if delta and not delta.endswith(b"\n"):
            return None
        before = len(pre.rows)
        _scan_lines(delta.split(b"\n")[:-1] if delta else [], pre, False)
        new_rows = pre.rows[before:]
        if pre.fold is not None:
            for row in new_rows:
                pre.fold.apply(row)
        return pre.rows, list(pre.problems) + _anchor_problems(root, session, pre.rows), pre.fold, new_rows
    except Exception:
        return None


def _ext_read(root, ref):
    """`(fold, claim_id, None)` of the target of an `ext_ref`, or `(None, None, what)`; the one read of the other ledger."""
    sess, sep, cid = str(ref or "").partition(":")
    if not sep or not session_ok(sess) or not cid.strip() or ":" in cid:
        return None, None, "format"
    if not os.path.exists(ledger_path(root, sess)):
        return None, None, "no_ledger"
    rows, problems = read_rows(root, sess)
    if any(p.startswith("read_error") for p in problems):
        return None, None, "read_error"
    f = F.fold(rows)
    if cid not in f.claims:
        return None, None, "no_claim"
    return f, cid, None


def ext_target(root, ref):
    """Reader of another session's ledger for an `ext_ref` (R19-C-5): `(dossier, None)` for the claim `<session>:<claim id>`
    as that session's ledger folds it, or `(None, what)` with `what` one of `format` (not `<session>:<claim id>`),
    `no_ledger` (no ledger of that session), `read_error`, `no_claim`. It reads and never writes or locks (a read-only look
    at the other file, outside the own lock hold); the S1 gate calls it before `gate_decision` and passes the result in as
    the decision's `ext` input, a replay case carries it as its `ext` map; the guard then applies `ext_target_problems`
    to the dossier (an unreadable target is `ext_ref`, with `hook_gap(ext_ref_unreadable, what)`)."""
    f, cid, what = _ext_read(root, ref)
    return (None, what) if f is None else (f.dossier(cid), None)


def ext_inherit(root, ref):
    """The same read as `ext_target`, answering the successor's `ext_inherit` object instead of the dossier: `(object, None)`
    or `(None, what)` (R20-A-2). This is the only producer of the `declared` row's `ext_inherit` (`Fold.ext_inherit`: floor from
    `sev_floor`, `lineage_len` from the target's own lineage), so the C5 cap across an `ext_ref` chain is reachable; the S1 gate
    writes it into the successor's row and denies `lineage_cap` when its `lineage_len` is already C5."""
    f, cid, what = _ext_read(root, ref)
    return (None, what) if f is None else (f.ext_inherit(cid), None)


# ---- writing -----------------------------------------------------------------
def append_dispatcher_bound(root, session, owner, claim_ids, agent_id, tool_use_id):
    """The `dispatcher_bound` row of a launched dispatcher bound to the `dispatches:` items of its call (written by `claim-handback-ledger.py`)."""
    return append(root, session, "dispatcher_bound", None, owner, {"claim_ids": claim_ids, "agent_id": agent_id, "tool_use_id": tool_use_id})


def append(root, session, kind, claim_id=None, owner=None, data=None, at=None, wait=None):
    """Append one row under the lock. Returns the row, or None when the lock timed out or I/O failed (the
    caller fails open; the failure is written to gaps.jsonl). `declared` with no claim_id gets `c<seq>`.

    `at` is the event time used by timers (back-dated deadline for lazily written events); `ts` is the write time."""
    wait = S.const("lock_wait_s") if wait is None else wait
    if not session_ok(session):
        unreadable(root, None, "session_id")           # fail open: no shared `nosession` ledger, no `None:main` owner
        return None
    path = ledger_path(root, session)
    try:
        pre = _preread(root, session, False)
        with _Lock(os.path.join(ledger_dir(root), _safe(session) + ".lock"), wait):
            ext = _extend(root, session, pre) if pre is not None else None
            rows, problems = (ext[0], ext[1]) if ext is not None else read_rows(root, session)
            _refuse_unreadable(problems)
            # a torn tail (crash mid-write) is cut under the lock so the new row starts on its own line
            _truncate_torn(path)
            last = rows[-1] if rows else None
            seq = (last["seq"] if last else 0) + 1
            row = {"v": S.schema()["schema_version"], "seq": seq, "ts": time.time(),
                   "at": time.time() if at is None else at, "kind": kind,
                   "claim_id": claim_id or (f"c{seq}" if kind == "declared" else None),
                   "owner": owner, "data": data or {}, "prev": last["h"] if last else ZERO}
            key = _sealer(root, session)
            if key is not None:
                row["s"] = _seal_hex(key, row)
            row["h"] = _hash(row["prev"], row)
            IO.append_text(path, _canon(row) + "\n", fsync=True)
            _write_anchor(root, session, row, key, row["seq"], last is None)
            _emit_telemetry(root, session, [row])      # the single-row path mirrors too (observer and guard rows; TEL-1)
            return row
    except TimeoutError as e:
        _gap(root, session, "lock_timeout", attempted=kind, claim_id=claim_id, **_lock_fields(e))
        return None
    except Exception as e:  # fail open
        _gap(root, session, "append_error", attempted=kind, error=e.__class__.__name__)
        return None


def _refuse_unreadable(problems):
    """A ledger that could not be read (`read_error`: a FIFO, device, directory, oversized or unreadable file) must not be
    appended to: the rows are unknown, so a new row would start a second chain. The OSError is the fail-open branch of the
    caller (`transact` hands it to `errors`, the hook raises the visible HOOK-ERROR; `append` spools `append_error`)."""
    bad = next((p for p in problems if p.startswith("read_error")), None)
    if bad:
        raise IO.NotRegular(errno.EIO, "ledger unreadable: " + bad)


def _write_batch(root, session, last, specs):
    """Append `specs` (kind, claim_id, owner, data, at) as ONE buffer after row `last`; returns the rows.
    Caller holds the lock. A torn tail of the buffer can only drop the unterminated last row."""
    path = ledger_path(root, session)
    rows, prev, seq, buf = [], (last["h"] if last else ZERO), (last["seq"] if last else 0), []
    key = _sealer(root, session) if specs else None
    for kind, claim_id, owner, data, at in specs:
        seq += 1
        now = time.time()
        row = {"v": S.schema()["schema_version"], "seq": seq, "ts": now, "at": now if at is None else at,
               "kind": kind, "claim_id": claim_id or (f"c{seq}" if kind == "declared" else None),
               "owner": owner, "data": data or {}, "prev": prev}
        if key is not None:
            row["s"] = _seal_hex(key, row)
        row["h"] = _hash(prev, row)
        prev = row["h"]
        buf.append(_canon(row) + "\n")
        rows.append(row)
    if rows:
        IO.append_text(path, "".join(buf), fsync=True)
        _write_anchor(root, session, rows[-1], key, rows[0]["seq"], last is None)
        _emit_telemetry(root, session, rows)
    return rows


def _emit_telemetry(root, session, rows):
    """Mirror each written row to `events.ndjson` as a `claim.<kind>` event (TEL-1; decision: the file mirror is the telemetry sink, an
    OTLP endpoint on localhost:4318 is out of scope). The directory `.laiath/telemetry` is created by the first write; one that
    exists (`telemetry_local` or `.laiath/telemetry`) is used as it is. A write that fails is only noted (`note_failure`): the ledger is
    the record and never waits on its mirror."""
    t_dirs = [os.path.join(root, "telemetry_local"), os.path.join(root, ".laiath", "telemetry")]
    if not any(os.path.isdir(td) for td in t_dirs):
        try:
            os.makedirs(t_dirs[1], exist_ok=True)
        except OSError as e:
            note_failure("telemetry directory", e)
    for td in t_dirs:
        if os.path.isdir(td):
            try:
                ep = os.path.join(td, "events.ndjson")
                lines = []
                for r in rows:
                    evt = {
                        "event_name": f"claim.{r['kind']}",
                        "timestamp": r["ts"],
                        "session_id": session,
                        "seq": r["seq"],
                        "claim_id": r.get("claim_id"),
                        "owner": r.get("owner"),
                        "data": r.get("data"),
                    }
                    lines.append(json.dumps(evt) + "\n")
                if lines:
                    with open(ep, "a", encoding="utf-8") as f:
                        f.writelines(lines)
            except Exception as e:
                note_failure("telemetry events", e)


def emit_custom_telemetry(root, session, event_name, ts, owner, data):
    """Append a non-ledger operational telemetry event (e.g. `claim.dedupe_hit`) to `events.ndjson` without mutating the
    sealed claim ledger via `_hook_errors.append_event` (never creates directories). Fails softly via `note_failure`."""
    if not isinstance(root, str) or not root:
        return
    try:
        import _hook_errors as HE
        HE.append_event(root, {
            "event_name": event_name,
            "timestamp": ts,
            "session_id": session,
            "seq": None,
            "claim_id": None,
            "owner": owner,
            "data": data,
        })
    except Exception as e:
        note_failure("telemetry events", e)


_KEY_GAP_SEEN = set()            # (root, session) pairs this process already spooled `seal_key_missing` for


def _sealer(root=None, session=None):
    """The key the rows about to be written are sealed with: only while the schema flag `integrity.seal` is true (the library cannot be
    activated by stealth: no environment variable switches it), and only when the key can be loaded or created. No key (no project root with `.laiath`, folder not
    writable, a missing, unreadable or short key file): None, the rows are written unsealed and the write is never blocked; one
    `hook_gap(seal_key_missing)` per session (spooled, mirrored once by `_drain`) and a stderr line say so (P4), and
    `claim_funnel.py integrity` reports `seal: unverifiable`."""
    if not S.seal_enabled():
        return None
    key = load_key(key_path(session=session, root=root), create=False)      # a writer never mints a key (UD-8): the SessionStart provisioner creates it, per session
    if key is None and root is not None and (root, session) not in _KEY_GAP_SEEN:
        _KEY_GAP_SEEN.add((root, session))
        try:
            sys.stderr.write("claim-audit: seal key missing, unreadable or short; rows are written unsealed (seal: unverifiable)\n")
        except Exception:
            pass
        _gap(root, session, "seal_key_missing", what="seal_key")
    return key


def _drain(root, session, rows, problems):
    """Specs mirroring the spooled gaps of this session (`lock_timeout`, I/O errors) and the detected ledger
    problems (`hook_gap`, once per problem string). Returns (specs, restore) where `restore` puts back the
    gap lines that were taken, should the write fail."""
    specs, taken, keep = [], [], []
    fields_seen = {w for w in ((r.get("data") or {}).get("what") for r in F.usable_rows(rows)
                               if r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == "field_unreadable")
                   if isinstance(w, str)}
    key_gap_seen = any(r.get("kind") == "hook_gap" and (r.get("data") or {}).get("kind") == "seal_key_missing" for r in F.usable_rows(rows))
    gp = os.path.join(ledger_dir(root), "gaps.jsonl")
    tmp = gp + f".drain{os.getpid()}"
    moved = False
    try:
        IO.check_regular(gp, GAPS_READ_MAX_BYTES)       # a FIFO or oversized spool is left alone, never moved and never read
        os.replace(gp, tmp)
        moved = True
        lines = [ln for ln in IO.read_text(tmp, GAPS_READ_MAX_BYTES).split("\n") if ln]
        for ln in lines:
            try:
                g = json.loads(ln)
            except (ValueError, RecursionError):
                continue
            if not isinstance(g, dict):                  # a line that is no object belongs to no session: dropped (R2-Y-2)
                continue
            if g.get("session") != _safe(session):
                keep.append(ln)
                continue
            taken.append(ln)
            extra = {k: v for k, v in g.items() if k not in ("ts", "session", "kind", "claim_id")}
            what = g.get("what") if isinstance(g.get("what"), str) else None      # a list or object is no field name
            if g.get("kind") == "field_unreadable":
                if what in fields_seen:
                    continue                         # one mirror per (session, field): the ledger already says it
                fields_seen.add(what)
            if g.get("kind") == "seal_key_missing":
                if key_gap_seen:
                    continue                         # one mirror per session
                key_gap_seen = True
            ts = g.get("ts") if S.finite_number(g.get("ts")) else None          # a non-finite ts would expire every claim (R3-X-3)
            cid = g.get("claim_id") if isinstance(g.get("claim_id"), str) else None
            if g.get("kind") == "lock_timeout":
                specs.append(("lock_timeout", cid, None, extra, ts))
            else:
                specs.append(("hook_gap", None, None, {"kind": g.get("kind"), **extra}, ts))
        os.remove(tmp)
        moved = False
        if keep:
            IO.append_text(gp, "\n".join(keep) + "\n")
    except Exception:                                    # never raises into the decision; the spool is put back, not orphaned
        if moved:
            try:
                if not os.path.exists(gp):
                    os.replace(tmp, gp)
            except OSError as e2:
                note_failure("gap spool put back", e2)
        specs, taken = [], []
    seen = {p for p in ((r.get("data") or {}).get("problem") for r in F.usable_rows(rows) if r.get("kind") == "hook_gap")
            if isinstance(p, str)}
    for p in problems:
        if p not in seen:
            specs.append(("hook_gap", None, None, {"problem": p}, None))
            seen.add(p)

    def restore():
        if taken:
            try:
                IO.append_text(gp, "\n".join(taken) + "\n")
            except OSError as e:
                note_failure("gap spool restore", e)
    return specs, restore


_HELD = threading.local()      # the lock paths this thread holds inside `transact` (a nested `transact` must fail fast)


def transact(root, session, decide, wait=None, now=None, errors=None):
    """Read, decide and append under ONE lock hold (plan section 5.1: registration lookup, `open_round`, seat cap
    and ceiling are check-then-append and must not race). `decide(rows, fold)` gets the valid rows and their fold at
    `now` (with `fold.ledger_problems`, the problems of `read_rows`, and `fails_open(fold)`) and returns `(result, specs)`; `specs` are (kind, claim_id, owner, data, at) tuples written as one buffer
    (a torn write can leave a prefix of whole rows, never a partial one), after the mirror rows of this session's
    spooled gaps, newly detected ledger problems and the fold's problems (`unknown_version:seq5`, ... each once).
    Returns `(result, rows_written)`; on a lock timeout or I/O failure it returns `(None, None)` after spooling a gap
    (the caller fails open). `decide` must not wait, poll or call a model, and must not call a library function that opens
    its own `transact` (`open_round`, `kill_switch`): a second flock on a new descriptor of a lock this thread holds is
    never granted, so such a call is refused at once (`(None, None)` after one `hook_gap(append_error, error=
    NestedTransact)` spool line, the caller fails open) instead of waiting out `lock_wait_s`. Inside `decide` use the pure
    variants `plan_open_round` and `kill_switch_specs` on the `fold` and `rows` it was given.
    `errors` (a list, optional): an unexpected exception of the fail-open branch is appended to it, so the caller can raise
    the visible HOOK-ERROR signal (a lock timeout is a deliberate, recorded branch and is not appended; R1-T2)."""
    wait = S.const("lock_wait_s") if wait is None else wait
    restore = None
    if not session_ok(session):
        unreadable(root, None, "session_id")           # fail open (None, None): the caller allows, nothing is written
        return None, None
    lock_path = os.path.join(ledger_dir(root), _safe(session) + ".lock")
    held = _HELD.__dict__.setdefault("paths", set())
    if lock_path in held:
        _gap(root, session, "append_error", attempted="transact", error="NestedTransact")
        return None, None
    try:
        pre = _preread(root, session, True)       # read and fold outside the lock; the locked part only continues it over the new lines
        with _Lock(lock_path, wait):
            held.add(lock_path)
            ext = _extend(root, session, pre) if pre is not None else None
            if ext is not None:
                rows, problems, fold0, _new = ext
                _refuse_unreadable(problems)
                _truncate_torn(ledger_path(root, session))
                fold = F.fold_finish(fold0, time.time() if now is None else now)
            else:
                rows, problems = read_rows(root, session)
                _refuse_unreadable(problems)
                _truncate_torn(ledger_path(root, session))
                fold = F.fold(rows, time.time() if now is None else now)
            fold.ledger_problems = list(problems)           # the decision sees what `read_rows` found (fails_open)
            drained, restore = _drain(root, session, rows, problems + fold.problems)
            result, specs = decide(rows, fold)
            batch = [(k, cid, own, d, now if (at is None and now is not None) else at)
                     for k, cid, own, d, at in (drained + list(specs or []))]
            written = _write_batch(root, session, rows[-1] if rows else None, batch)
            restore = None
            return result, written
    except TimeoutError as e:
        _gap(root, session, "lock_timeout", attempted="transact", **_lock_fields(e))
        return None, None
    except Exception as e:  # fail open
        if errors is not None:
            errors.append(e)
        if restore:
            restore()
        _gap(root, session, "append_error", attempted="transact", error=e.__class__.__name__)
        return None, None
    finally:
        held.discard(lock_path)


def fails_open(fold):
    """Must a gate decision fail open (allow, write no refusal) because the ledger cannot be trusted? True when
    `read_rows` found a hash-chain break (`ledger_fail_open` of the schema): the rows may be forged, so no
    refusal rests on them. This is only the detection: the fail-open itself is bounded, at most `chain_break_failopen_max` per session,
    and the next call is a deny (`chain_break_gate` is the one rule). Every other ledger or fold problem is only recorded and surfaced (`hook_gap`) and the gates
    keep deciding. `fold` is the one `transact` hands to `decide`."""
    heads = {p.split(":", 1)[0] for p in getattr(fold, "ledger_problems", [])}
    return bool(heads & set(S.schema()["ledger_fail_open"]))


def ledger_trust(fold):
    """How far a POSITIVE gate (S7) may rest on the rows of this ledger: `trusted`, or `open` (no refusal rests on these rows: the call is let through only while `chain_break_gate` has fail-opens left, at most
    `chain_break_failopen_max` per session, then it is a deny). Today `open` exactly when `fails_open(fold)`. The seam of the S6 activation, which returns a third value for a seal problem and adds the deny row for it
    to `pass_gate_decision`; S7 itself never sees another value."""
    return "open" if fails_open(fold) else "trusted"


FAILOPEN_SUFFIX = ".failopen"      # the per-session counter file of the bounded chain-break fail-open (DR-F2, DR-F3)


def failopen_counter_path(session, root=None, env=None):
    """The counter file of the chain-break fail-opens of one session (DR-F3): `<per-session key folder>/<safe session id>.<8 hex of the ledger
    root>.failopen`, a file OUTSIDE the ledger chain beside the seal keys (the S6 guard protects the key folder, which covers it, and a forged or
    deleted ledger cannot reset it). The 8 hex of the root keep two project roots that reuse one session id apart. With `CLAIM_AUDIT_SEAL_KEY_FILE`
    set the folder is `sessions` beside that file, and the S6 guard (`protected`) lists that folder as a guarded directory too (R1-ca4-1), and `bash_verdict` names it as a protected string (R2-ca4r2-1), so a model cannot write the count with a file tool or a Bash command. None for an unusable session id, no project root (an offline replay or a bare decision call counts the rows only) or when no folder can be named."""
    if not session_ok(session) or not isinstance(root, str) or not root:       # no project root (an offline replay, a bare decision call): no file, the rows count
        return None
    over = (os.environ if env is None else env).get(KEY_FILE_ENV)
    if isinstance(over, str) and over and "\0" not in over:
        d = os.path.join(os.path.dirname(over), SESSION_KEY_DIR)
    else:
        d = session_key_dir(env, root)
    if not d:
        return None
    tag = hashlib.sha256(root.encode("utf-8", errors="replace")).hexdigest()[:8]
    return os.path.join(d, "%s.%s%s" % (_safe(session), tag, FAILOPEN_SUFFIX))


def _failopen_count(path):
    """The count in the counter file, or None when it cannot be read as one (absent file: 0)."""
    try:
        raw = IO.read_bytes(path, 256)
    except FileNotFoundError:
        return 0
    except (OSError, ValueError):
        return None
    try:
        n = json.loads(raw.decode("utf-8", errors="replace")).get("n")
    except (ValueError, AttributeError):
        return None
    return n if _small_int(n) and n >= 0 else None


def chain_break_gate(fold, session, site, rows=(), root=None, env=None, slice_id=None, release_after=None):
    """The ONE rule of the bounded chain-break fail-open (DR-F2, DR-F3), shared by the six decisions (S1 gate, S4 step, S7 pass gate, S6 guard, S3 author
    hold, S5 main stop). Returns `(verdict, specs)`:
      `("intact", [])`   no chain break in `fold`: the caller decides on the rows as before;
      `("allow", specs)` a chain break and this is fail-open number `n` of at most `chain_break_failopen_max`: the caller allows, and `specs` is the one
                         `hook_gap(chain_break_failopen, what=<site>, n=<n>)` row to append;
      `("deny", [])`     a chain break and the bound is spent: the caller denies with `deny_text["chain_break_denied"]`.
    The count is a per-session counter file outside the chain (`failopen_counter_path`), raised once per call under the caller's ledger lock. When the
    file cannot be read or written the count falls back to the `chain_break_failopen` gap rows of `rows` (a ledger that is broken keeps its valid
    prefix) and, at the bound, to the same deny: the helper never raises and never allows past the bound on a counter it can see. `site` is one of
    `SITES`. `release_after` (the two Stop sites, whose deny is a block that a loop of re-stops would repeat for good: the main stop passes `C3_main_blocks`,
    the author hold `C8_author_hold_ceiling`) turns the deny into one more recorded fail-open (`n` above the bound) once that many blocks were sent
    (`n` above `chain_break_failopen_max + release_after`): the counter rises on every call, so a loop of re-stops ends without reading `stop_hook_active`."""
    if not fails_open(fold):
        return "intact", []
    cap = S.const("chain_break_failopen_max")
    path = failopen_counter_path(session, root, env)
    n = None
    if path:
        prior = _failopen_count(path)
        if prior is not None:
            n = prior + 1
            try:
                d = os.path.dirname(path)
                os.makedirs(d, mode=0o700, exist_ok=True)
                IO.replace_text(path, json.dumps({"n": n}))
            except (OSError, ValueError):
                pass                                   # the count stays n for this call; the next call reads the old file (fallback below takes the larger)
    seen = sum(1 for r in F.usable_rows(rows) if isinstance(r, dict) and r.get("kind") == "hook_gap"
               and (r.get("data") or {}).get("kind") == "chain_break_failopen")
    if n is None or n <= seen:                         # no counter file: the rows count; a file behind the rows (a reset file) never lowers the count
        n = seen + 1
    if n > cap and (release_after is None or n <= cap + release_after):
        return "deny", []
    data = {"kind": "chain_break_failopen", "what": site, "n": n}
    if slice_id:
        data["slice"] = slice_id
    return "allow", [("hook_gap", None, None, data, None)]


SITES = ("gate", "step", "pass_gate", "guard", "author", "handback", "stop")      # the `what` of a `chain_break_failopen` row: the decision that failed open


def _truncate_torn(path):
    """Make the file end on a newline before an append. A last line that is complete (`_parse_row`, the predicate
    `read_rows` keeps it by) only lacks its newline: the newline is added and the row stays, so the next row chains to it.
    Only an unparseable tail (a crash mid-write) is cut."""
    try:
        IO.check_regular(path, LEDGER_MAX_BYTES)          # a FIFO would block the read below for good (R2-Y-1)
        with open(path, "rb+") as f:
            raw = f.read()
            if raw and not raw.endswith(b"\n"):
                cut = raw.rfind(b"\n") + 1
                if _parse_row(raw[cut:]) is not None:
                    f.seek(0, os.SEEK_END)
                    f.write(b"\n")
                else:
                    f.truncate(cut)
    except FileNotFoundError:
        pass


def _sealed_from(root, session, key, first, fresh):
    """`sealed_from` for the anchor about to be written: `first` (the `seq` of the first row of this write) when the ledger was empty before it
    (`fresh`); else the `sf` of the existing anchor while its keyed tag verifies; else the `seq` of the first sealed row of the ledger (a
    scan, only after a crash between a row and its anchor, or a forged anchor), else `first`. Computed from the ledger, never taken from an
    anchor whose tag fails, so a forged anchor cannot make the writer sign a forged `sf`. Caller holds the lock."""
    if fresh:
        return first
    old = read_anchor(root, session)
    if old is not None and _anchor_tag_ok(key, old):
        return old["sf"]
    rows, _problems = read_rows(root, session)
    seqs = [r["seq"] for r in rows if "s" in r and _small_int(r.get("seq"))]
    return min(seqs) if seqs else first


def _write_anchor(root, session, row, key=None, first=None, fresh=False):
    """The anchor mirrors the tail row. With a seal `key` and a sealed tail it also holds `sf` (`sealed_from`, see `_sealed_from`) and `ah`, the
    keyed tag over tail seq, tail hash and `sf`. A wrong `sf` is no escape: `verify_seals` compares it with the first sealed row."""
    p = os.path.join(ledger_dir(root), _safe(session) + ".anchor")
    out = {"seq": row["seq"], "h": row["h"]}
    if key is not None and "s" in row:
        sf = _sealed_from(root, session, key, first, fresh)
        out.update(sf=sf, ah=_tag(key, row["seq"], row["h"], sf))
    IO.replace_text(p, json.dumps(out))


# ---- kill switch (plan 4.0) --------------------------------------------------
KILL_SWITCH_LINES_MAX = 32        # lines of `.laiath/.claim-gates-off` that are read: each is a candidate whose once-row the decision checks (R4-G-3)
def _ks_parts(line):
    """`(slice, expiry text, sid or None)` of a kill-switch line `<slice>:<expiry>[:<sid>]` (a session id has no `:`)."""
    parts = line.split(":")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    who, _, exp = line.rpartition(":")
    return who, exp, None


_KS_SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def kill_switch_write(root, slice_id, minutes, now=None, allow_star=False, sid=None):
    """The one writer of `.laiath/.claim-gates-off` (plan 19.2 item 3): writes the line `<slice>:<expiry epoch>[:<sid>]`, replacing an
    earlier line of the same slice and the same binding (bound to `sid`, or unbound = checkout-wide), other lines kept. `minutes` is 1..240 (the 4 h bound of the reader); `*` only when `allow_star`.
    Returns the written line. A non-regular file at the path raises `OSError` and nothing is written (R3-X-2)."""
    if not (allow_star and slice_id == "*") and slice_id not in S.schema()["slice_ids"]:
        raise ValueError(f"unknown slice {slice_id!r}")
    if not 0 < minutes <= S.const("kill_switch_max_ahead_s") // 60:
        raise ValueError(f"minutes must be 1..{S.const('kill_switch_max_ahead_s') // 60}")
    now = time.time() if now is None else now
    path = os.path.join(root, ".laiath", ".claim-gates-off")
    try:
        old = [ln.strip() for ln in IO.read_text(path, 16 * 1024 * 1024).splitlines() if ln.strip()]
    except FileNotFoundError:
        old = []
    if sid is not None:                                  # an odd raw sid is sanitized the way the reader compares it, never raised on
        sid = re.sub(r"[^A-Za-z0-9_-]", "_", str(sid))[:64] or None
    line = f"{slice_id}:{int(now + minutes * 60)}" + (f":{sid}" if sid else "")
    keep = [ln for ln in old if not (_ks_parts(ln)[0] == slice_id and _ks_parts(ln)[2] == (sid or None))] + [line]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    IO.replace_text(path, "\n".join(keep) + "\n")         # tmp file renamed over it: a FIFO planted there is never opened (R3-X-2)
    return line


def payload_sid(payload):
    """The session id a hook payload stands for (`_task_pointer.session_id`: the parent sid for a sidechain payload), else None; never raises.
    Hooks pass it as `sid=` to `kill_switch_eval` so a session-bound bypass line is matched against the payload, not only the env."""
    try:
        import _task_pointer as _TPS
        return _TPS.session_id(payload if isinstance(payload, dict) else None)
    except Exception:
        return None


def kill_switch_eval(root, slice_name, now=None, env=None, sid=None):
    """Pure evaluation of the kill switch of `slice_name` (plan 4.0, R59; no ledger access). Returns
    `(off, src, wanted)`: `wanted` are the (kind, data, key) rows to record once (see `kill_switch_specs`).

    Env `CLAIM_GATE_BYPASS=<slice or *>:<expiry-epoch>` or file `.laiath/.claim-gates-off` holding one such value per
    line (`<slice>:<expiry>[:<sid>]`: a sid-bound line applies only to that session, an unbound or two-field line is checkout-wide). THREE outcomes per value, stated here once: HONOURED (well formed, now before the expiry, the expiry at most 4 h ahead,
    a slice token of the schema or `*`): the gate is off, `flag_off` once per (session, slice, value); EXPIRED (well
    formed: a slice token of the schema or `*` and a finite expiry; the expiry has passed): ignored silently, no row (the
    normal end of a switch); INVALID (anything else: malformed, slice-less, unknown slice, non-finite or too far ahead,
    whatever the number, so the validity checks run BEFORE the expiry test): ignored, `bypass(flag-invalid)` once per (session, value). An
    ignored value never switches anything off: the gates stay on. There is no use counter."""
    now = time.time() if now is None else now
    env = os.environ if env is None else env
    if sid is None:                                      # the caller's own session: payload/env sid (`_task_pointer`), else none
        try:
            import _task_pointer as _TPS
            sid = _TPS.session_id()
        except Exception:
            sid = None
        if sid is None:                                  # `claim_funnel flag` also binds on env `SESSION_ID`: read it the same way
            vals = {str(env.get(k, "")).strip() for k in ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID", "SESSION_ID", "LAIATH_SESSION_ID")}
            vals.discard("")
            sid = vals.pop() if len(vals) == 1 else None
    cands = []
    v = env.get("CLAIM_GATE_BYPASS", "").strip()
    if v:
        cands.append(("env", v))
    try:
        text = IO.read_text(os.path.join(root, ".laiath", ".claim-gates-off"), SMALL_MAX_BYTES)
        cands.extend(("file", ln.strip()) for ln in text.splitlines()[:KILL_SWITCH_LINES_MAX] if ln.strip())
    except (OSError, ValueError):
        pass
    horizon = S.const("kill_switch_max_ahead_s")
    wanted, off, why = [], False, ""
    for src, val in cands:
        who, exp, bound = _ks_parts(val)
        try:
            expiry = float(exp)
        except ValueError:
            expiry = None
        # validity first: only a WELL FORMED value (a slice token of the schema or `*`, a finite expiry, an optional session id) can be EXPIRED
        if expiry is None or not math.isfinite(expiry) or not _slice_token_ok(who) or (bound is not None and not _KS_SID_RE.match(bound)):
            wanted.append(("bypass", {"kind": "flag-invalid", "source": src, "value": val}, ("flag-invalid", val)))
            continue
        if expiry <= now:
            continue                                     # EXPIRED: not an error, nothing recorded
        if expiry > now + horizon:
            wanted.append(("bypass", {"kind": "flag-invalid", "source": src, "value": val}, ("flag-invalid", val)))
            continue
        if bound is not None and bound != str(sid or "") and bound != re.sub(r"[^A-Za-z0-9_-]", "_", str(sid or ""))[:64]:
            continue                                     # a line bound to another session never switches this one off
        if who in ("*", slice_name):
            wanted.append(("flag_off", {"slice": slice_name, "source": src, "value": val}, (slice_name, val)))
            off, why = True, src
            break
    return off, why, wanted


MODE_FILE = ".claim-audit-mode"   # under `<root>/.laiath/`: user-written, no expiry (written by `claim_funnel.py mode`)
CLAIM_MODES = ("off", "full")
MODE_ON_WORDS = ("full", "1", "true", "on", "yes")
MODE_OFF_WORDS = ("off", "0", "false", "no")


def _mode_word(value, source):
    """`(mode, source)` for one setting value, or None when it is blank. A recognised word gives its mode with `source`; any
    other value gives `("off", source + "-invalid")`."""
    w = str(value).strip().lower()
    if not w:
        return None
    if w in MODE_ON_WORDS:
        return "full", source
    if w in MODE_OFF_WORDS:
        return "off", source
    return "off", source + "-invalid"


def claim_mode(root, env=None):
    """The one resolver of the claim-audit mode. Returns `(mode, source)`, `mode` in `CLAIM_MODES`. Claim audit is off unless
    the user turns it on by hand. Precedence: env `LAIATH_CLAIM_AUDIT`, then the first non-blank line of `.laiath/.claim-audit-mode`,
    else `("off", "default")`. A value is compared after `strip().lower()`: `full`, `1`, `true`, `on`, `yes` mean `full`; `off`, `0`,
    `false`, `no` mean `off`; any other value means `off` (source `env-invalid` / `file-invalid`). A blank env value falls through to the
    file, an unreadable file is absent, and a headless run changes nothing. Any exception means `("off", "default")`. Pure and stdlib
    only: no lock, no ledger row; never raises."""
    try:
        env = os.environ if env is None else env
        got = _mode_word(env.get("LAIATH_CLAIM_AUDIT", ""), "env")
        if got:
            return got
        try:
            text = IO.read_text(os.path.join(root, ".laiath", MODE_FILE), SMALL_MAX_BYTES)
        except (OSError, ValueError):
            text = ""
        line = next((ln for ln in text.splitlines() if ln.strip()), "")
        return _mode_word(line, "file") or ("off", "default")
    except Exception:
        return "off", "default"


def claim_audit_off(root, env=None):
    """True when the effective claim-audit mode is `off`."""
    return claim_mode(root, env)[0] == "off"


def kill_switch_specs(rows, wanted):
    """Ledger specs for the `wanted` kill-switch rows that `rows` do not hold yet. Pure: the S1 gate calls it inside
    its own `transact` decision, so check and append share the decision's one lock hold (R57). One pass over `rows` whatever the number
    of wanted rows (`KILL_SWITCH_LINES_MAX` bounds that number): the once-only test is a key `(kind, slice or kind, value)` over a set."""
    out, have = [], set()
    if wanted:
        for r in F.usable_rows(rows):
            d = r.get("data") or {}
            k = hashable_key(r["kind"], d.get("slice") or d.get("kind"), d.get("value"))
            if k is not None:
                have.add(k)
    for kind, data, key in wanted:
        k = hashable_key(kind, *key)
        if k is None or k not in have:
            out.append((kind, None, None, data, None))
            if k is not None:
                have.add(k)
    return out


def kill_switch(root, session, slice_name, now=None, env=None):
    """Is the gate of `slice_name` switched off? Returns (off, why). For hooks that have no decision of their own: one
    `transact` (read, check, append under one lock hold) records the once-only rows; a lock timeout or I/O failure
    fails open and the switch is still honoured."""
    off, why, wanted = kill_switch_eval(root, slice_name, now, env, sid=session if session_ok(session) else None)
    if wanted:
        transact(root, session, lambda rows, fold: (None, kill_switch_specs(rows, wanted)), now=now)
    return off, why


def _slice_token_ok(tok):
    """`*` or a slice id of the schema (`slice_ids`: S0 S1 S2 S3 S4 S5 S6 S7); the empty (slice-less) form and any other
    token (a hook name, S-1) is invalid."""
    return tok == "*" or tok in S.schema()["slice_ids"]


# ---- round opening (the single entry, plan step 3 and 6) --------------------
def _charge_key(c):
    """C4 open audit debt key `(audit_owner, task)` for claim `c`."""
    return (c.audit_owner, c.task or "")


def plan_open_round(fold, claim_id, rnd, now, second=False, taken=None):
    """Pure decision of `open_round` for use inside `transact`: returns (result, specs). `result` is 'opened' (specs
    hold `dispatched`), 'exists' (the fold already has that round: idempotent, nothing written; this is always the
    answer for round 2, which only the fold derives and never has a row), 'round_cap' (at C4 open audit debt
    per `(audit_owner, task)` via `fold.at_cap`; refusal only, no `ceiling` row is written), 'ceiling' (replay-compat
    for a historic ORPHANED(ceiling) claim: nothing written), 'refused' (a round other than 1 that the fold has not
    opened), 'ignored' (round 1 of a claim that is not REGISTERED: only a REGISTERED claim is eligible, plan step 3;
    nothing is written, so no `dispatched` row exists for the fold to ignore and C2 cannot reset on it) or 'unknown'
    (no such claim). `second` marks the author's second dispatch (`dispatched.second`, the funnel's compliance
    numerator)."""
    c = fold.claims.get(claim_id)
    if c is None:
        return "unknown", []
    if rnd in c.opened:
        return "exists", []
    if rnd != 1:
        return "refused", []
    if c.state == "ORPHANED" and c.cause == "ceiling":
        return "ceiling", []
    if c.state != "REGISTERED":
        return "ignored", []
    delta = taken if taken is not None else {}
    if fold.at_cap(c, delta):
        return "round_cap", []
    k = _charge_key(c)
    if taken is not None:
        taken[k] = taken.get(k, 0) + 1
        for kc, amt in (c.carried or {}).items():
            taken[kc] = taken.get(kc, 0) - amt
    data = {"round": rnd, **({"second": True} if second else {})}
    return "opened", [("dispatched", claim_id, k[0], data, now)]


def plan_open_batch(fold, claim_ids, now, second=False):
    """Pure decision of a dispatch batch (plan step 3), round 1 of each id in order on the state the earlier ids leave: returns
    `(results, specs)`, one `plan_open_round` result per id and all specs in order. `taken` tracks the net batch delta per
    charge key `(audit_owner, task)` (+1 per opened claim on its key, minus any `carried` amounts released on their keys),
    decided through `fold.at_cap`, so a key at `C4_rounds_per_owner - 1` with 3 REGISTERED ids gets `opened, round_cap,
    round_cap`."""
    taken, results, specs = {}, [], []
    for cid in claim_ids:
        r, sp = plan_open_round(fold, cid, 1, now, second, taken)
        results.append(r)
        specs.extend(sp)
    return results, specs


def open_round(root, session, claim_id, rnd, now=None, second=False):
    """Open round `rnd` of a claim through the C4 debt check (`fold.at_cap`) in one lock hold: the entry for a caller that
    holds no lock (a hook with no decision of its own, a test). It opens its own `transact`, so a decide function must call
    `plan_open_round(fold, ...)` on the fold it was given and append the specs it returns; called from inside a decide
    function this returns 'gap' at once (nested `transact`, see there). Returns one of 'opened', 'exists', 'round_cap',
    'ceiling' (historic replay-compat only), 'refused', 'ignored', 'unknown' (see plan_open_round) or 'gap' (could not write)."""
    now = time.time() if now is None else now
    result, written = transact(root, session, lambda rows, fold: plan_open_round(fold, claim_id, rnd, now, second),
                               now=now)
    return "gap" if result is None else result


# ---- lazy rows and reconcile (slice S2, plan sections 3 R-20, R-20b, R-21 and 4) ---------------------------------------
def pseudo_rows(rows, specs, now=None):
    """The ledger rows `specs` would become, appended to `rows` in memory (no hash, no write): lets a pure decision fold the
    state its own rows lead to (the recorder derives `round_complete`, `closed_quorum` and `late_quorum` from the claim before
    and after its `verdict` row, so the fold stays the only judge). `seq` continues the last row; `at` None is `now`."""
    out = list(rows)
    seq = max((r.get("seq", 0) for r in out if isinstance(r, dict) and isinstance(r.get("seq"), int)), default=0)
    for kind, claim_id, owner, data, at in specs:
        seq += 1
        out.append({"v": S.schema()["schema_version"], "seq": seq, "ts": now, "at": now if at is None else at,
                    "kind": kind, "claim_id": claim_id, "owner": owner, "data": data or {}})
    return out


def hashable_key(*vals):
    """`vals` as a tuple when every value is hashable, else None: the idempotence sets of a ledger the hooks did not write (a
    forged row can hold a list or an object where a number belongs) skip such a row instead of raising."""
    try:
        hash(vals)
    except TypeError:
        return None
    return vals


def due_t2(fold):
    """The rounds whose T2 deadline has passed with missing seats, as seen by `fold` (R-20): a list of
    `(claim_id, round, deadline, slots, answered)` in claim and round order; `slots` are the `__noseat<i>` names that the fold
    wrote for the round and `answered` the seats that did answer. A slot a late verdict took is gone from the fold, so a round
    whose every slot was taken has no entry."""
    out, t2 = [], S.const("T2_round_s")
    for cid, c in fold.claims.items():
        for rnd in sorted({r for (r, _s), v in c.seats.items() if v == "NOSEAT"}):
            if rnd not in c.opened:
                continue
            slots = sorted(s for (r, s), v in c.seats.items() if r == rnd and v == "NOSEAT")
            answered = sum(1 for (r, _s), v in c.seats.items() if r == rnd and v != "NOSEAT")
            out.append((cid, rnd, c.opened[rnd] + t2, slots, answered))
    return out


ORPHAN_CAUSES = ("never-dispatched", "no-decision", "fix-unregistered")     # the T1 and C3 rests that have an `orphaned` evidence row


def write_due_rows(fold, now, rows):
    """Specs of the lazy rows that are due and not yet in `rows` (R-20, R-20b): a back-dated `no_seat {round, seat}` per
    missing vote slot of a round past T2 (`at` = the T2 deadline), and `orphaned {cause}` for a claim the fold orphaned by T1
    (`never-dispatched`, `no-decision`, S5: `fix-unregistered`, also the C3 end of a main hold; `at` = its deadline; a ceiling orphan has its own `ceiling` row). Pure and idempotent: a row
    already written is not repeated. A `no_seat` row is the same row when claim, round, seat AND deadline agree (the row has no
    revision field: an amended claim reopens round 1 with a later deadline, so its slots are due again, R1-A-3). `round_complete` is the recorder's own event and is not returned here. `now` is unused
    by the rows (they carry the deadlines) and kept for the callers that name it. S3, S4 and S5 call this inside their own
    `decide` with the `rows` they were given."""
    out = []
    have = {k for k in (hashable_key(r.get("claim_id"), (r.get("data") or {}).get("round"), (r.get("data") or {}).get("seat"),
                                     r.get("at"))
                        for r in F.usable_rows(rows) if r.get("kind") == "no_seat") if k is not None}
    for cid, rnd, deadline, slots, _answered in due_t2(fold):
        c = fold.claims[cid]
        for seat in slots:
            if (cid, rnd, seat, deadline) not in have:     # the deadline is the revision: an amendment reopens round 1 later
                have.add((cid, rnd, seat, deadline))
                out.append(("no_seat", cid, c.owner, {"round": rnd, "seat": seat}, deadline))
    done = {k for k in (hashable_key(r.get("claim_id"), (r.get("data") or {}).get("cause"), r.get("at"))
                        for r in F.usable_rows(rows) if r.get("kind") == "orphaned") if k is not None}
    for cid, c in fold.claims.items():
        if c.state == "ORPHANED" and c.cause in ORPHAN_CAUSES and (cid, c.cause, c.last_ts) not in done:
            out.append(("orphaned", cid, c.owner, {"cause": c.cause}, c.last_ts))
    return out


def mode_off_release_specs(fold):
    """Specs that release every open dispatch-step HOLD when the claim-audit mode turns `off`: per claim and per step hold with
    `state == "open"`, `hold_expired {type, cause: mode_off}` and `gate_released {type}`. Pure; idempotent because the fold ends the
    hold on the `hold_expired` row (`_hold_expired`), so a released hold is not open again. Written in the same `transact` as the
    `audit_mode` row whose mode is `off`."""
    out = []
    for cid, c in fold.claims.items():
        for typ, h in c.step.items():
            if h.get("state") == "open":
                out.append(("hold_expired", cid, c.owner, {"type": typ, "cause": "mode_off"}, None))
                out.append(("gate_released", cid, c.owner, {"type": typ}, None))
    return out


def lazy_step_specs(fold, now, rows):
    """Specs of the lazy rows of the dispatch-step HOLDs and of the T1 main hand-offs that the fold derived and `rows` do not hold
    yet (slice S5, DR-S5-4: the library writes them, the S5 Stop calls this inside its own `decide` next to `write_due_rows`, so the
    event owner of `hold_expired`, `gate_released`, `step_dropped`, `step_released` is `library:S5`). Back-dated like every lazy row
    (`at` = the deadline): a step HOLD that T3 ended gives `hold_expired {type, cause: t3}` and `gate_released {type}` (`step_dropped
    {type, cause: t3}` for an irreversible claim); one that the claim's close released gives `step_released {type, cause: closed}`;
    an idle FAIL or UNRESOLVED claim that T1 moved gives `handed_to_main {cause: timer}` or `closed_hook_rule {rule: t1-idle}`; an open
    main hold that T1 ended gives `discuss {cause: t1}`. A C3 end is written by the Stop itself at the moment. Pure and idempotent
    (a row with the same claim, kind, type, cause and deadline, or the same claim, kind and time, is not repeated: a second hold of one
    claim and type, opened by a hold-step decision, has its own deadline and its own rows); the fold never reads these
    rows for state (they are evidence), except that a T3 or close end is already in the fold when the row is written."""
    out = []
    have = set()
    for r in F.usable_rows(rows):
        d = r.get("data") if isinstance(r.get("data"), dict) else {}
        k = hashable_key(r.get("claim_id"), r.get("kind"), d.get("type"), d.get("cause"), r.get("at"))
        if k is not None:
            have.add(k)
            have.add((k[0], k[1], k[4]))
    for cid, c in fold.claims.items():
        for typ, h in c.step.items():
            if h["state"] == "open":
                continue
            kinds = []                                                  # (kind, data, at)
            if h["cause"] == "closed":
                kinds.append(("step_released", {"type": typ, "cause": "closed"}, h["at"]))
            elif h["cause"] == "t3":
                kinds += [("hold_expired", {"type": typ, "cause": "t3"}, h["at"]),
                          ("step_dropped", {"type": typ, "cause": "t3"}, h["at"]) if h["state"] == "dropped"
                          else ("gate_released", {"type": typ}, h["at"])]
            if h.get("closed_at") is not None:                          # a STEP-DROPPED HOLD the claim's close ended (plan row C06, R1-A-1)
                kinds.append(("step_released", {"type": typ, "cause": "closed"}, h["closed_at"]))
            for kind, data, at in kinds:
                key = (cid, kind, typ, data.get("cause"), at)      # the time is part of the key: a second hold of the same type has its own
                if key not in have:
                    have.add(key)
                    out.append((kind, cid, c.owner, data, at))
        timed = []
        if c.state == "AWAITING_MAIN" and c.cause == "handed-timer":
            timed.append(("handed_to_main", {"cause": "timer", "claims": [cid]}))
        elif c.state == "DEFERRED" and c.cause == "hook-rule":
            timed.append(("closed_hook_rule", {"rule": "t1-idle"}))
        for kind, data in timed:
            key = (cid, kind, c.last_ts)
            if key not in have:
                have.add(key)
                out.append((kind, cid, c.owner, data, c.last_ts))
        if c.t1_end is not None and (cid, "discuss", c.t1_end) not in have:
            have.add((cid, "discuss", c.t1_end))
            out.append(("discuss", cid, c.owner, {"cause": "t1"}, c.t1_end))
    return out


SUBAGENT_FILES_MAX = 200          # transcripts one reconcile scan reads: the most recently modified ones (a cap on age, not on name)
RECONCILE_WALL_S = 2.0            # wall-clock budget of one reconcile scan: it runs under the session lock, whose other waiters give up after `lock_wait_s` (3 s; R2-B-1)
RECONCILE_BYTES_MAX = 64 * 1024 * 1024    # bytes one scan reads in all (heads and reports): a count budget next to the per-file caps (R2-B-1)
_monotonic = time.monotonic       # the scan's clock (a test replaces it)
SUBAGENT_SLACK_S = 60             # a reviewer transcript is created after its launch: files older than the earliest due launch minus this are not looked at


def _launch_keys(rows, fold, now, age_s=None):
    """The (claim, revision, round) keys that have more due `reviewer_launched` rows than distinct answered seats (verdict,
    completion and recovered agents) for a current-revision claim with that round open (R-21), as `{key: earliest launch time}`.
    `age_s=None` uses `S.const("reconcile_s")`; `0` removes the launch-age floor."""
    age = S.const("reconcile_s") if age_s is None or not S.finite_number(age_s) else age_s
    urows = F.usable_rows(rows)
    seats, done = {}, set()
    for r in urows:
        kind = r.get("kind")
        d = r.get("data") if isinstance(r.get("data"), dict) else {}
        k = hashable_key(r.get("claim_id"), d.get("revision"), d.get("round"))
        if k is None:
            continue
        if kind == "verdict":
            seat = d.get("seat")
            if isinstance(seat, str) and seat.strip():
                seats.setdefault(k, set()).add(seat)
        elif kind == "reconciled":
            if d.get("outcome") == "recovered":
                ag = d.get("agent_id")
                if isinstance(ag, str) and ag.strip():
                    seats.setdefault(k, set()).add(ag)
            elif d.get("outcome") == "none_found":
                done.add(k)
        elif kind in ("closed_quorum", "late_quorum") or (kind == "round_complete" and d.get("outcome") == "quorum"):
            if kind == "late_quorum":
                seat = d.get("seat")
                if isinstance(seat, str) and seat.strip():
                    seats.setdefault(k, set()).add(seat)
            done.add(k)
    launched, earliest = {}, {}
    for r in urows:
        d = r.get("data") if isinstance(r.get("data"), dict) else {}
        c = fold.claims.get(r.get("claim_id"))
        at = r.get("at")
        if r.get("kind") != "reviewer_launched" or c is None or not S.finite_number(at):
            continue
        if age > 0 and now - at <= age:
            continue
        rev, rnd = d.get("revision", c.revision), d.get("round", c.round)
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in (rev, rnd)) or rev != c.revision \
                or rnd not in c.opened:
            continue
        k = (c.claim_id, rev, rnd)
        launched[k] = launched.get(k, 0) + 1
        earliest[k] = min(at, earliest.get(k, at))
    return {k: earliest[k] for k, n in launched.items() if k not in done and len(seats.get(k, ())) < n}


def reconcile(root, session, fold, now, rows, subagents_dir, age_s=None, wall_s=None):
    """Repair the verdicts a missed SubagentStop left out (R-10, R-21): returns the specs, writes nothing. Due keys are the
    launches older than `age_s` (default `reconcile_s`; `0` removes the launch-age floor) with fewer distinct answered seats
    than launches. `wall_s` overrides `RECONCILE_WALL_S` (default 2.0) when given. `subagents_dir` is the directory of the
    session's subagent transcripts, `<main transcript without .jsonl>/subagents` (a hook with no reviewer transcript of its own
    derives it from its payload `transcript_path`; a value that is not a string cannot be scanned and gives no row at all). The
    scan reads the `SUBAGENT_FILES_MAX` most recently modified `agent-*.jsonl` (`_safe_io.newest_names`; with a due key only
    files modified since its launch), the head of each, and for one whose header names a due key (or a round no dispatch
    opened) rebuilds the answer from its final `SubagentHandback` report exactly as the live recorder would
    (`_claim_record.section_specs`): the repaired `verdict` rows (with their completion rows) and a
    `reconciled {agent_id, outcome:"recovered", round, revision}` per recovered agent. A due key gets a final
    `reconciled {outcome:"none_found"}` only when the whole candidate set was listed and scanned (a directory that cannot be
    listed gives no row at all; the scan stops at `wall_s` seconds (counted from before the directory listing)
    or `RECONCILE_BYTES_MAX` bytes and counts as capped: it runs under the session lock; a candidate that cannot be
    opened, or that names a due key and cannot be read in full, counts as capped too, it may hold the answer) and no
    transcript of it answers the key AND no transcript that names it is still being written (a transcript with no
    `SubagentHandback` that was modified within `reconcile_s` is a reviewer that is still running); a key the scan
    could not cover (cap hit) or that a running reviewer holds gets no row yet and is looked at again by the next run.
    Totality: a missing directory, an unreadable or oversize transcript or a transcript with no final report is skipped, never
    an error (an oversize one, over `TRANSCRIPT_MAX_BYTES`, also leaves ONE `hook_gap(hold_not_judged, what=transcript_oversize)`
    per session, N4). `root` and `session` are kept for the callers (the files are found through `subagents_dir`)."""
    import _claim_record as REC                     # lazy: `_claim_record` imports this module
    import _claim_render as R
    if not isinstance(subagents_dir, str) or not subagents_dir:
        return []
    keys = _launch_keys(rows, fold, now, age_s=age_s)
    floor = min(keys.values()) - SUBAGENT_SLACK_S if keys else None
    wall = RECONCILE_WALL_S if wall_s is None or not S.finite_number(wall_s) else wall_s
    t0 = _monotonic()                                   # the wall budget covers the directory listing too (R4-A-6)
    try:
        names, capped = IO.newest_names(subagents_dir, "agent-", ".jsonl", SUBAGENT_FILES_MAX, floor)
    except (OSError, TypeError, ValueError):
        return []                                       # an unlistable directory is not a scanned one: no row, due again next run (R2-A-1)
    specs, cur_rows, cur_fold, recovered, running = [], list(rows), fold, {}, set()
    quiet = S.const("reconcile_s")
    seen = REC._seen_keys(rows)
    oversize_gap = False
    spent = 0
    for name in names:
        path = os.path.join(subagents_dir, name)
        size = _size(path)
        head = min(size, REC.HEAD_MAX_BYTES)
        if _monotonic() - t0 > wall or spent + head > RECONCILE_BYTES_MAX:
            capped = True                               # the budget is spent: the rest is not scanned, so nothing is final (R2-B-1)
            break
        spent += head
        try:
            IO.check_regular(path)                      # an entry that cannot be opened (or is no regular file) is not a scanned one
        except (OSError, ValueError):
            capped = True
            continue
        agent = name[len("agent-"):-len(".jsonl")]
        prompt, model = REC.transcript_facts(path)
        hdr = R.parse_reviewer_header(prompt) if prompt is not None else None
        if hdr is None:
            continue
        ids, rnd, revs = hdr
        want = set()
        for cid in ids:
            c = cur_fold.claims.get(cid)
            k = (cid, revs.get(cid), rnd)
            if c is not None and revs.get(cid) == c.revision and ((k in keys and (cid, revs.get(cid), rnd, agent) not in seen) or rnd not in c.opened):
                want.add(k)
        if not want or _meta_type(path) not in (None, REC.REVIEWER):
            continue
        if spent + size > RECONCILE_BYTES_MAX:
            capped = True
            break
        spent += size
        try:
            report = REC.transcript_report(path)
        except (OSError, ValueError):
            capped = True                               # a transcript that names a due key and cannot be read in full may hold its answer
            if size > REC.TRANSCRIPT_MAX_BYTES and not oversize_gap and not any(
                    r.get("kind") == "hook_gap" and (r.get("data") or {}).get("what") == "transcript_oversize"
                    for r in F.usable_rows(rows)):
                oversize_gap = True                     # N4: an over-cap transcript is skipped, and said so once per session
                specs.append(("hook_gap", None, None, {"kind": "hold_not_judged", "what": "transcript_oversize"}, None))
            continue
        if report is None:
            try:
                fresh = now - os.stat(path).st_mtime <= quiet
            except OSError:
                fresh = False
            if fresh:                                   # no handback yet and still being written: running, not lost
                running |= want
            continue
        view = {"agent_type": REC.REVIEWER, "agent_id": agent, "session_id": session, "report": report,
                "prompt": prompt, "model": model}
        got, outcome = REC.section_specs(view, cur_rows, cur_fold, now, only=want)
        for k in sorted(want, key=repr):
            if "verdict" in outcome.get(k[0], []) and k in keys:
                seen_ag = recovered.setdefault(k, [])
                if agent not in seen_ag:
                    seen_ag.append(agent)
        specs += got
        cur_rows = pseudo_rows(rows, specs, now)
        cur_fold = F.fold(cur_rows, now)
    for k in sorted(keys, key=repr):
        c = fold.claims[k[0]]
        if k in recovered:
            for agent_id in recovered[k]:
                specs.append(("reconciled", k[0], c.owner,
                              {"outcome": "recovered", "agent_id": agent_id, "round": k[2], "revision": k[1]}, now))
        elif capped or k in running:
            continue                                    # not scanned in full, or its reviewer is still running: not final
        else:
            specs.append(("reconciled", k[0], c.owner,
                          {"outcome": "none_found", "round": k[2], "revision": k[1]}, now))
    return specs


def _size(path):
    """The size of a file for the scan budget; 0 when it cannot be stat'ed (the read that follows reports the error)."""
    try:
        return os.stat(path).st_size
    except OSError:
        return 0


def _meta_type(path):
    """`agentType` of the `.meta.json` next to a transcript, or None (no file, unreadable, no such key)."""
    try:
        meta = json.loads(IO.read_text(path[:-len(".jsonl")] + ".meta.json", SMALL_MAX_BYTES))
    except (OSError, ValueError, RecursionError):
        return None
    t = meta.get("agentType") if isinstance(meta, dict) else None
    return t if isinstance(t, str) else None
