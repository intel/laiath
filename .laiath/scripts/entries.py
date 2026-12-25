#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task-entry register: append-only event log, fail-open fold, completeness predicate, derived views.

Rule RC21.

Entries are typed user prompts; plan phases live in `subtasks.py` and are not entries by design (F-32).

Data: `<task>/entries.jsonl` (entries, triage, status events) and the hook-owned session file
`.laiath/.entries/<session>.jsonl` (`prompt` rows from `_entry_capture`). One JSON object per line, `v:1`.

  entries.py add --text T [--prio P0..P3] [--origin-kind user|agent|hook] [--pid P] [--excerpt X]
                 [--intent direct|indirect|derived] [--group G] [--depends-on I1,I2] [--ref R] [--why W]
                 [--arrival initial|intermediate]
  entries.py triage <pid> (--entry I<n> | --no-entry "<kind>[:ref] <reason>")
  entries.py set <id> <open|in_progress|blocked|closed|dropped> [--evidence E] [--reason R]
      (blocked: --reason "<class>: <text>", class credential|secret|resource-access|authorization|external|platform, and --evidence required; dropped: --reason and --evidence required)
  entries.py attempt <id> [--cap N]
  entries.py merge <id> --into <id> | supersede <new> <old> | note <text> [--mark-intermediate]
  entries.py list [--open|--untriaged|--json] | status | render | import-status

Global options: --task <dir> --session-file <path> --root <repo>. `status` exits 0 complete, 1 holding.
Hooks import this file with importlib.util.spec_from_file_location and call `complete()` / `state_hash()`.
Stdlib only. Reads fail open (a named note), nothing here raises into a hook.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:  # Windows: lock skipped, named in notes
    fcntl = None

MAX_BYTES = 4 * 1024 * 1024
SESSION_AGE_S = 24 * 3600
BUCKET_S = 1800
DEFAULT_CAP = 3
OPS = ("prompt", "add", "triage", "set", "attempt", "merge", "supersede", "note")
BLOCKER_CLASSES = ("credential", "secret", "resource-access", "authorization", "external", "platform")
STATUSES = ("open", "in_progress", "blocked", "closed", "dropped")
PRIOS = ("P0", "P1", "P2", "P3")
NO_ENTRY_KINDS = ("duplicate", "out-of-scope", "question", "ack", "auto")
CLOSED_LIKE = ("closed", "dropped", "merged", "superseded")
_SCRIPT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------- reading / folding

def _read_rows(path):
    """(rows, notes). Fail open: missing, too big, unreadable file or a bad line never raises."""
    rows, notes = [], []
    if not path:
        return rows, notes
    try:
        if not os.path.exists(path):
            notes.append("missing-file: %s" % path)
            return rows, notes
        if os.path.getsize(path) > MAX_BYTES:
            notes.append("file-too-big (> 4 MB, ignored): %s" % path)
            return rows, notes
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError as e:
        notes.append("unreadable: %s (%s)" % (path, type(e).__name__))
        return rows, notes
    bad = 0
    unknown = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(obj, dict) or obj.get("v") != 1 or not isinstance(obj.get("op"), str):
            bad += 1
            continue
        if obj["op"] not in OPS:
            unknown += 1
            continue
        rows.append(obj)
    if bad:
        notes.append("skipped %d invalid line(s) in %s" % (bad, path))
    if unknown:
        notes.append("skipped %d unknown-op line(s) in %s" % (unknown, path))
    return rows, notes


def fold(rows):
    """Fold event rows (file order) into {entries: {id: dict}, order: [ids], prompts: [...], triage: {pid: row}, ...}."""
    st = {"entries": {}, "order": [], "prompts": [], "triage": {}, "notes": [], "intermediate": False}
    for r in rows:
        op = r["op"]
        try:
            if op == "prompt":
                if isinstance(r.get("pid"), str):
                    st["prompts"].append(r)
            elif op == "add":
                eid = r.get("id")
                if not isinstance(eid, str) or eid in st["entries"]:
                    continue
                origin = r.get("origin") if isinstance(r.get("origin"), dict) else {}
                st["entries"][eid] = {
                    "id": eid, "text": str(r.get("text", "")), "origin": origin,
                    "prio": r.get("prio") if r.get("prio") in PRIOS else "P2",
                    "group": r.get("group") or "", "depends_on": list(r.get("depends_on") or []),
                    "ref": r.get("ref") or "", "status": "open", "evidence": "", "reason": "",
                    "attempts": 0, "cap": False, "merged_into": None, "superseded_by": None,
                    "arrival": origin.get("arrival") if origin.get("arrival") in ("initial", "intermediate") else "initial",
                }
                st["order"].append(eid)
            elif op == "triage":
                if isinstance(r.get("pid"), str):
                    st["triage"][r["pid"]] = r
            elif op == "set":
                e = st["entries"].get(r.get("id"))
                if e and r.get("status") in STATUSES:
                    e["status"] = r["status"]
                    e["evidence"] = r.get("evidence") or ""
                    e["reason"] = r.get("reason") or ""
                    e["cap"] = bool(r.get("cap"))
            elif op == "attempt":
                e = st["entries"].get(r.get("id"))
                if e:
                    e["attempts"] += 1
            elif op == "merge":
                e = st["entries"].get(r.get("id"))
                if e and r.get("duplicate_of") in st["entries"]:
                    e["status"] = "merged"
                    e["merged_into"] = r["duplicate_of"]
            elif op == "supersede":
                e = st["entries"].get(r.get("supersedes"))
                if e and r.get("id") in st["entries"]:
                    e["status"] = "superseded"
                    e["superseded_by"] = r["id"]
            elif op == "note":
                if r.get("mark") == "intermediate":
                    st["intermediate"] = True
                st["notes"].append(r)
        except (TypeError, AttributeError):
            continue
    return st


def _sibling_triage(session_file, own_file, pids):
    """`{pid: triage row}` for `pids` found in the registers of OTHER tasks (`.laiath/tasks/*/entries.jsonl`, the archive
    below it) modified within the session age. Prompt capture is per session while triage is per task, so a task switch, an
    archive or an absent active task would otherwise read every earlier prompt of the session as untriaged. Fail open: {}."""
    out = {}
    try:
        ent = os.path.dirname(os.path.abspath(session_file))
        if os.path.basename(ent) != ".entries":
            return out
        tasks = os.path.join(os.path.dirname(ent), "tasks")
        own = os.path.abspath(own_file) if own_file else None
        cands = []
        for pat in (("*", "entries.jsonl"), ("archive", "*", "*", "entries.jsonl")):
            cands.extend(glob.glob(os.path.join(tasks, *pat)))
        now = time.time()
        for f in sorted(cands, key=lambda x: -os.path.getmtime(x)):
            if own and os.path.abspath(f) == own or now - os.path.getmtime(f) > SESSION_AGE_S:
                continue
            rows, _ = _read_rows(f)
            for r in rows:
                if r["op"] == "triage" and r.get("pid") in pids and r["pid"] not in out:
                    out[r["pid"]] = r
            if len(out) == len(pids):
                break
    except OSError:
        pass
    return out


def load(task_file, session_file=None):
    """(state, notes). Folds the task file and, when fresh, the session file (prompt/triage rows); a prompt with no triage
    in this register takes the triage row of another task of the same session (`_sibling_triage`)."""
    rows, notes = _read_rows(task_file)
    state = fold(rows)
    if session_file:
        try:
            age = time.time() - os.path.getmtime(session_file)
        except OSError:
            age = None
        if age is not None and age > SESSION_AGE_S:
            notes.append("session-file idle > 24 h, ignored: %s" % session_file)
        elif age is not None:
            srows, snotes = _read_rows(session_file)
            notes.extend(snotes)
            sst = fold([r for r in srows if r["op"] in ("prompt", "triage")])
            state["prompts"] = sst["prompts"] + state["prompts"]
            for pid, t in sst["triage"].items():
                state["triage"].setdefault(pid, t)
            want = {p["pid"] for p in state["prompts"] if not p.get("auto") and p["pid"] not in state["triage"]}
            if want:
                for pid, t in _sibling_triage(session_file, task_file, want).items():
                    state["triage"].setdefault(pid, t)
    return state, notes


def _sorted_ids(state):
    idx = {eid: i for i, eid in enumerate(state["order"])}
    ent = state["entries"]
    return sorted(state["order"], key=lambda i: (PRIOS.index(ent[i]["prio"]),
                                                 0 if ent[i]["arrival"] == "initial" else 1, idx[i]))


# ---------------------------------------------------------------- predicate

def complete(task_file, session_file=None):
    """The completeness predicate: {ok, holding[], untriaged[], notes[]}. Fail open, never raises."""
    try:
        state, notes = load(task_file, session_file)
    except Exception as e:  # defensive: a gate must never crash on the register
        return {"ok": True, "holding": [], "untriaged": [], "notes": ["fold-error: %s" % type(e).__name__]}
    holding = []
    for eid in _sorted_ids(state):
        e = state["entries"][eid]
        if e["prio"] == "P3" or e["status"] in ("merged", "superseded", "dropped"):
            continue
        if e["status"] in ("open", "in_progress"):
            holding.append({"id": eid, "prio": e["prio"], "status": e["status"], "reason": ""})
        elif e["status"] == "closed" and not e["evidence"]:
            holding.append({"id": eid, "prio": e["prio"], "status": "closed", "reason": "no-evidence"})
        elif e["status"] == "blocked" and e["cap"] and e["prio"] in ("P0", "P1"):
            holding.append({"id": eid, "prio": e["prio"], "status": "blocked", "reason": "cap-blocked"})
    untriaged = [p["pid"] for p in state["prompts"] if not p.get("auto") and p["pid"] not in state["triage"]]
    return {"ok": not holding and not untriaged, "holding": holding, "untriaged": untriaged, "notes": notes}


def state_hash(result, now=None):
    """Hold-once key: untriaged pids + holding ids + statuses + a 30 min bucket while a P0/P1 entry holds."""
    parts = ["u:" + ",".join(sorted(result.get("untriaged", [])))]
    hot = False
    for h in sorted(result.get("holding", []), key=lambda x: x["id"]):
        parts.append("h:%s:%s:%s" % (h["id"], h["status"], h.get("reason", "")))
        hot = hot or h["prio"] in ("P0", "P1")
    if hot:
        parts.append("b:%d" % int((now if now is not None else time.time()) // BUCKET_S))
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- writing

def _append(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


@contextlib.contextmanager
def _lock(path):
    """flock on `<path>.lock` around read-fold-append (id allocation, attempt count). No fcntl: skipped, named."""
    if fcntl is None:
        sys.stderr.write("entries: note: no fcntl, lock skipped\n")
        yield
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fh = open(path + ".lock", "a")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


def _row(op, **kw):
    d = {"v": 1, "op": op, "ts": round(time.time(), 3)}
    d.update(kw)
    return d


def _norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# ---------------------------------------------------------------- evidence / enum checks

def _decide_ids(root):
    path = os.path.join(root, ".laiath", ".option-pipeline", "ledger.jsonl")
    ids = set()
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(r, dict):
                    continue
                rid = r.get("id")
                if not isinstance(rid, str):
                    d = r.get("decision")
                    rid = d.get("id") if isinstance(d, dict) else None
                if isinstance(rid, str):
                    ids.add(rid)
    except OSError:
        pass
    return ids


def _claim_exists(root, cid):
    d = os.path.join(root, ".laiath", ".claim-ledger")
    pat = re.compile(r'"claim_id"\s*:\s*"%s"' % re.escape(cid))
    try:
        for name in os.listdir(d):
            if name.endswith(".jsonl"):
                with open(os.path.join(d, name), "r", encoding="utf-8", errors="replace") as fh:
                    if pat.search(fh.read()):
                        return True
    except OSError:
        pass
    return False


def resolve_evidence(root, ev):
    """True when the evidence pointer resolves: path (optional :line), git sha, d- id or c<n> claim id."""
    ev = ev.strip()
    if not ev:
        return False
    if re.fullmatch(r"d-[a-z0-9][a-z0-9-]{2,63}", ev):
        return ev in _decide_ids(root)
    if re.fullmatch(r"c\d+", ev):
        return _claim_exists(root, ev)
    p = re.sub(r":\d+(-\d+)?$", "", ev)
    cand = p if os.path.isabs(p) else os.path.join(root, p)
    if os.path.exists(cand):
        return True
    if re.fullmatch(r"[0-9a-f]{7,40}", ev):
        try:
            return subprocess.run(["git", "-C", root, "cat-file", "-e", ev + "^{commit}"],
                                  capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    return False


# ---------------------------------------------------------------- context

def _default_root():
    """This checkout, or the primary when run from a linked worktree that holds no harness state (`common.paths.harness_state_root`)."""
    sd = os.path.dirname(os.path.abspath(__file__))
    if sd not in sys.path:
        sys.path.insert(0, sd)
    from common.paths import harness_state_root
    return str(harness_state_root(_SCRIPT_ROOT))


class Ctx:
    def __init__(self, args):
        self.root = os.path.abspath(args.root or os.environ.get("LAIATH_ENTRIES_ROOT") or _default_root())
        self.task = args.task or self._active_task()
        self.task_file = os.path.join(self.task, "entries.jsonl") if self.task else None
        self.session_file = args.session_file or self._session_file()

    @staticmethod
    def _sid():
        vals = {os.environ.get(v, "").strip() for v in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")}
        vals.discard("")
        return vals.pop() if len(vals) == 1 else ""

    def _active_task(self):
        sid = self._sid()
        if sid:  # known session: only its own pointer, never the legacy file
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", sid)[:64]
            ptr = os.path.join(self.root, ".laiath", ".sessions", safe + ".task")
        else:
            ptr = os.path.join(self.root, ".laiath", ".current-task")
        try:
            with open(ptr, "r", encoding="utf-8") as fh:
                rel = fh.read().strip()
        except OSError:
            return None
        if not rel:
            return None
        p = os.path.realpath(os.path.join(self.root, rel))
        real = os.path.realpath(self.root)
        if not (p == real or p.startswith(real + os.sep)) or not os.path.isdir(p):
            return None
        return p

    def _session_file(self):
        d = os.path.join(self.root, ".laiath", ".entries")
        raw = self._sid()
        sid = re.sub(r"[^A-Za-z0-9_-]", "", raw)[:64]
        for name in ((sid + ".alt.jsonl", sid + ".jsonl") if sid else ()):  # alt first (`_entry_capture.session_path`)
            if os.path.exists(os.path.join(d, name)):
                return os.path.join(d, name)
        if sid:  # known session without a file yet: never borrow another session's newest file
            return None
        try:
            files = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".jsonl")]
        except OSError:
            return None
        return max(files, key=os.path.getmtime) if files else None

    def need_task(self):
        if not self.task_file:
            die("no active task: pass --task <dir> (no session task pointer; run task.py start)")
        return self.task_file


def die(msg, code=2):
    sys.stderr.write("entries: %s\n" % msg)
    sys.exit(code)


# ---------------------------------------------------------------- commands

def cmd_add(c, a):
    tf = c.need_task()
    if a.prio not in PRIOS:
        die("prio must be one of P0..P3")
    if a.prio == "P3" and not a.why:
        die("a P3 add needs --why")
    if a.intent == "direct" and a.prio == "P3":
        die("an entry with intent direct (user-stated) is at least P2")
    with _lock(tf):
        state, _ = load(tf)
        norm = _norm(a.text)
        for eid in state["order"]:
            e = state["entries"][eid]
            if e["status"] not in CLOSED_LIKE and _norm(e["text"]) == norm:
                print("duplicate of %s (use merge)" % eid)
                sys.exit(2)
        deps = [d for d in (a.depends_on or "").split(",") if d]
        for d in deps:
            if d not in state["entries"]:
                die("depends_on %s does not exist" % d)
        nums = [int(i[1:]) for i in state["order"] if re.fullmatch(r"I\d+", i)]
        eid = "I%d" % (max(nums) + 1 if nums else 1)
        arrival = a.arrival or ("intermediate" if state["intermediate"] else "initial")
        row = _row("add", id=eid, text=a.text, prio=a.prio, group=a.group or "", depends_on=deps,
                   ref=a.ref or "", origin={"kind": a.origin_kind, "pid": a.pid, "excerpt": (a.excerpt or "")[:200],
                                            "intent": a.intent, "arrival": arrival})
        if a.why:
            row["why"] = a.why
        _append(tf, row)
    print(eid)


def _find_prompt(c, pid):
    for f in (c.task_file, c.session_file):
        rows, _ = _read_rows(f)
        for r in rows:
            if r["op"] == "prompt" and r.get("pid") == pid:
                return r
    return None


def cmd_triage(c, a):
    tf = c.need_task()
    p = _find_prompt(c, a.pid)
    if not p:
        die("no prompt row %s in the task or session file" % a.pid)
    if bool(a.entry) == bool(a.no_entry):
        die("give exactly one of --entry I<n> or --no-entry \"<kind>[:ref] <reason>\"")
    if a.entry:
        state, _ = load(tf)
        if a.entry not in state["entries"]:
            die("entry %s does not exist" % a.entry)
        _append(tf, _row("triage", pid=a.pid, entry=a.entry))
        print("triaged %s -> %s" % (a.pid, a.entry))
        return
    m = re.match(r"^(\S+)\s*(.*)$", a.no_entry.strip(), re.S)
    head, reason = (m.group(1), m.group(2).strip()) if m else ("", "")
    kind, _, ref = head.partition(":")
    if kind not in NO_ENTRY_KINDS:
        die("--no-entry kind must be one of %s (got %r)" % (", ".join(NO_ENTRY_KINDS), kind))
    if not reason:
        die("--no-entry needs a reason after the kind")
    text = p.get("text", "")
    if kind == "duplicate":
        state, _ = load(tf)
        if ref not in state["entries"]:
            die("duplicate:%s names no existing entry" % ref)
    elif kind == "out-of-scope":
        if ref not in _decide_ids(c.root):
            die("out-of-scope:%s is not in the decide ledger" % ref)
    elif kind == "question":
        if "?" not in text and "\uff1f" not in text and len(text) > 200:
            die("question needs a prompt with '?' or at most 200 chars")
    elif kind == "ack":
        # an acknowledgement is short and asks nothing; a prompt with a question mark needs an entry or `question`
        if "?" in text or "\uff1f" in text or len(text) > 200:
            die("ack needs a prompt of at most 200 chars with no '?' (a question is answered with --entry I<n> or question)")
    elif kind == "auto":
        if not p.get("auto"):
            die("auto needs a prompt row captured with auto:true")
    _append(tf, _row("triage", pid=a.pid, no_entry=head, reason=reason, excerpt=text[:200]))
    print("dismissed %s as %s" % (a.pid, head))


def _record_attempt(tf, state, eid, cap):
    e = state["entries"][eid]
    n = e["attempts"] + 1
    _append(tf, _row("attempt", id=eid, n=n))
    if n >= cap:
        _append(tf, _row("set", id=eid, status="blocked", reason="cap: %d attempts" % n, evidence="", cap=True))
        return "blocked (cap: %d attempts)" % n
    return "attempt %d/%d" % (n, cap)


def cmd_set(c, a):
    tf = c.need_task()
    if a.status not in STATUSES:
        die("status must be one of %s" % ", ".join(STATUSES))
    with _lock(tf):
        state, _ = load(tf)
        e = state["entries"].get(a.id)
        if not e:
            die("entry %s does not exist" % a.id)
        if e["status"] in ("merged", "superseded"):
            die("entry %s is %s; set its replacement" % (a.id, e["status"]))
        # F-27: class prefix and non-empty evidence are enforced; only `closed` resolves the pointer,
        # because a block or drop names something that may not exist yet.
        if a.status == "blocked":
            ex = 'entries.py set %s blocked --reason "platform: <what blocks>" --evidence <path-or-pointer>' % a.id
            cls = (a.reason or "").split(":", 1)[0].strip()
            if ":" not in (a.reason or "") or cls not in BLOCKER_CLASSES or not (a.reason.split(":", 1)[1].strip()):
                die('blocked needs --reason "<class>: <text>" with class one of %s; example: %s' % (", ".join(BLOCKER_CLASSES), ex))
            if not (a.evidence or "").strip():
                die("blocked needs a non-empty --evidence pointer; example: %s" % ex)
        elif a.status == "dropped":
            ex = 'entries.py set %s dropped --reason "<why>" --evidence <path-or-pointer>' % a.id
            if not a.reason:
                die("dropped needs --reason; example: %s" % ex)
            if not (a.evidence or "").strip():
                die("dropped needs a non-empty --evidence pointer; example: %s" % ex)
        if a.status == "closed":
            if not a.evidence or not resolve_evidence(c.root, a.evidence):
                die("closed needs --evidence that resolves (path, git sha, d-id or c<n> claim id)")
        if a.status == "in_progress" or (e["status"] in ("closed", "blocked", "dropped") and a.status == "open"):
            msg = _record_attempt(tf, state, a.id, DEFAULT_CAP)
            if msg.startswith("blocked"):
                print("%s %s" % (a.id, msg))
                return
        _append(tf, _row("set", id=a.id, status=a.status, evidence=a.evidence or "", reason=a.reason or ""))
    print("%s -> %s" % (a.id, a.status))


def cmd_attempt(c, a):
    tf = c.need_task()
    with _lock(tf):
        state, _ = load(tf)
        if a.id not in state["entries"]:
            die("entry %s does not exist" % a.id)
        print("%s %s" % (a.id, _record_attempt(tf, state, a.id, a.cap)))


def cmd_merge(c, a):
    tf = c.need_task()
    with _lock(tf):
        state, _ = load(tf)
        if a.id not in state["entries"] or a.into not in state["entries"] or a.id == a.into:
            die("merge needs two distinct existing entries")
        _append(tf, _row("merge", id=a.id, duplicate_of=a.into))
    print("%s merged into %s" % (a.id, a.into))


def cmd_supersede(c, a):
    tf = c.need_task()
    with _lock(tf):
        state, _ = load(tf)
        if a.new not in state["entries"] or a.old not in state["entries"] or a.new == a.old:
            die("supersede needs two distinct existing entries")
        _append(tf, _row("supersede", id=a.new, supersedes=a.old))
    print("%s supersedes %s" % (a.new, a.old))


def cmd_note(c, a):
    tf = c.need_task()
    row = _row("note", text=a.text)
    if a.mark_intermediate:
        row["mark"] = "intermediate"
    _append(tf, row)
    print("noted")


def _after(state, e):
    unmet = [d for d in e["depends_on"] if d in state["entries"]
             and state["entries"][d]["status"] not in ("closed", "dropped", "merged", "superseded")]
    return unmet


def cmd_list(c, a):
    tf = c.need_task()
    state, notes = load(tf, c.session_file)
    if a.untriaged:
        res = complete(tf, c.session_file)
        if a.json:
            print(json.dumps(res["untriaged"]))
        else:
            for pid in res["untriaged"]:
                p = next((x for x in state["prompts"] if x["pid"] == pid), {})
                print("%s  %s" % (pid, (p.get("text", "") or "")[:100].replace("\n", " ")))
        return
    rows = []
    for eid in _sorted_ids(state):
        e = state["entries"][eid]
        if a.open and e["status"] not in ("open", "in_progress"):
            continue
        rows.append(e)
    if a.json:
        print(json.dumps([dict(e, after=_after(state, e)) for e in rows]))
        return
    for e in rows:
        after = _after(state, e)
        print("%s %s %s [%s]%s %s" % (e["id"], e["prio"], e["status"], e["group"] or "-",
                                      " after " + ",".join(after) if after else "", e["text"]))


def _capture_line(c):
    canary = os.path.join(c.root, ".laiath", ".entries", ".canary")
    try:
        age = int(time.time() - os.path.getmtime(canary))
        last = "%ds" % age if age < 120 else ("%dm" % (age // 60) if age < 7200 else "%dh" % (age // 3600))
    except OSError:
        last = "never"
    log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
    if not log:
        log = os.path.join(c.task, "hook-errors.jsonl") if c.task and os.path.exists(os.path.join(c.task, "hook-errors.jsonl")) \
            else os.path.join(c.root, ".laiath", ".hook-errors.jsonl")
    errs = 0
    try:
        if os.path.getsize(log) <= 16 * MAX_BYTES:
            with open(log, "r", encoding="utf-8", errors="replace") as fh:
                errs = sum(1 for line in fh if "entry-capture" in line)
    except OSError:
        pass
    return "capture: last %s, errors %d" % (last, errs)


def cmd_status(c, a):
    tf = c.need_task()
    res = complete(tf, c.session_file)
    state, _ = load(tf, c.session_file)
    dismissed = sum(1 for t in state["triage"].values() if "no_entry" in t)
    if res["ok"]:
        print("entries: complete (holding 0, untriaged 0)")
    else:
        hold = ", ".join("%s %s%s" % (h["id"], h["prio"], " " + h["reason"] if h["reason"] else "") for h in res["holding"])
        print("entries: holding %d (%s), untriaged %d (%s)" % (len(res["holding"]), hold or "-",
                                                              len(res["untriaged"]), ",".join(res["untriaged"]) or "-"))
    print("dismissals: %d" % dismissed)
    print(_capture_line(c))
    for n in res["notes"]:
        print("note: %s" % n)
    sys.exit(0 if res["ok"] else 1)


def render_text(state, notes):
    lines = ["# Open items (derived from entries.jsonl, never hand edited)", ""]
    ids = _sorted_ids(state)
    opens = [state["entries"][i] for i in ids if state["entries"][i]["status"] in ("open", "in_progress")]
    for e in opens:
        after = _after(state, e)
        lines.append("- (open) %s %s %s%s%s %s" % (e["id"], e["prio"], e["status"],
                                                   " [group %s]" % e["group"] if e["group"] else "",
                                                   " after " + ",".join(after) if after else "", e["text"]))
    if not opens:
        lines.append("(no open entries)")
    others = [state["entries"][i] for i in ids if state["entries"][i]["status"] == "blocked"]
    if others:
        lines += ["", "## Blocked", ""]
        lines += ["* (blocked) %s %s: %s" % (e["id"], e["prio"], e["reason"]) for e in others]
    dism = [t for t in state["triage"].values() if "no_entry" in t]
    if dism:
        lines += ["", "## Dismissed prompts", ""]
        lines += ["* %s %s: %s | %s" % (t["pid"], t["no_entry"], t.get("reason", ""),
                                        (t.get("excerpt") or "").replace("\n", " ")[:120]) for t in dism]
    if notes:
        lines += ["", "## Notes", ""] + ["* %s" % n for n in notes]
    return "\n".join(lines) + "\n"


def cmd_render(c, a):
    tf = c.need_task()
    state, notes = load(tf, c.session_file)
    out = os.path.join(c.task, "reports", "OPEN-ITEMS.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(render_text(state, notes))
    os.replace(tmp, out)
    print(out)


def cmd_import_status(c, a):
    tf = c.need_task()
    src = os.path.join(c.task, "reports", "STATUS.md")
    try:
        with open(src, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        die("no %s" % src)
    items, level, inside = [], 0, False
    for ln in lines:
        m = re.match(r"^(#+)\s*(.*)$", ln)
        if m:
            if inside and len(m.group(1)) <= level:
                break
            if not inside and re.match(r"^10[.\s)]", m.group(2)):
                inside, level = True, len(m.group(1))
            continue
        m = re.match(r"^\s*-\s*\[ \]\s+(.+)$", ln)
        if inside and m:
            items.append(m.group(1).strip())
    added = 0
    with _lock(tf):
        state, _ = load(tf)
        seen = {_norm(e["text"]) for e in state["entries"].values() if e["status"] not in CLOSED_LIKE}
        nums = [int(i[1:]) for i in state["order"] if re.fullmatch(r"I\d+", i)]
        n = max(nums) if nums else 0
        for text in items:
            if _norm(text) in seen:
                continue
            n += 1
            seen.add(_norm(text))
            _append(tf, _row("add", id="I%d" % n, text=text, prio="P2", group="", depends_on=[], ref="STATUS-10",
                             origin={"kind": "agent", "pid": None, "excerpt": text[:200], "intent": "derived",
                                     "arrival": "intermediate" if state["intermediate"] else "initial"}))
            added += 1
    print("imported %d of %d STATUS section 10 item(s)" % (added, len(items)))


# ---------------------------------------------------------------- CLI

def build_parser():
    p = argparse.ArgumentParser(prog="entries.py", description=__doc__.split("\n")[0])
    p.add_argument("--task")
    p.add_argument("--session-file")
    p.add_argument("--root")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("add")
    s.add_argument("--text", required=True)
    s.add_argument("--prio", default="P2")
    s.add_argument("--origin-kind", default="agent", choices=("user", "agent", "hook"))
    s.add_argument("--pid")
    s.add_argument("--excerpt")
    s.add_argument("--intent", default="derived", choices=("direct", "indirect", "derived"))
    s.add_argument("--group")
    s.add_argument("--depends-on")
    s.add_argument("--ref")
    s.add_argument("--why")
    s.add_argument("--arrival", choices=("initial", "intermediate"))
    s.set_defaults(fn=cmd_add)
    s = sub.add_parser("triage")
    s.add_argument("pid")
    s.add_argument("--entry")
    s.add_argument("--no-entry")
    s.set_defaults(fn=cmd_triage)
    s = sub.add_parser("set")
    s.add_argument("id")
    s.add_argument("status")
    s.add_argument("--evidence")
    s.add_argument("--reason")
    s.set_defaults(fn=cmd_set)
    s = sub.add_parser("attempt")
    s.add_argument("id")
    s.add_argument("--cap", type=int, default=DEFAULT_CAP)
    s.set_defaults(fn=cmd_attempt)
    s = sub.add_parser("merge")
    s.add_argument("id")
    s.add_argument("--into", required=True)
    s.set_defaults(fn=cmd_merge)
    s = sub.add_parser("supersede")
    s.add_argument("new")
    s.add_argument("old")
    s.set_defaults(fn=cmd_supersede)
    s = sub.add_parser("note")
    s.add_argument("text")
    s.add_argument("--mark-intermediate", action="store_true")
    s.set_defaults(fn=cmd_note)
    s = sub.add_parser("list")
    s.add_argument("--open", action="store_true")
    s.add_argument("--untriaged", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_list)
    for name, fn in (("status", cmd_status), ("render", cmd_render), ("import-status", cmd_import_status)):
        sub.add_parser(name).set_defaults(fn=fn)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(Ctx(a), a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
