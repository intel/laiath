# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Platform-neutral core of the live-capture skill.

Parsers for gdb / eu-stack / py-spy / cdb output, the attach-failed table, thread
classification, grouping, and the `--stdout-bundle` framing shared by the writer
(proc_snapshot) and the reader (validation_status).  Pure stdlib, Python >= 3.9.
"""
import base64
import re
from dataclasses import dataclass, field
from pathlib import Path

BUNDLE_MAX_BYTES = 20 * 1024 * 1024


@dataclass
class Target:
    pid: int
    image: str
    cmdline: list = field(default_factory=list)
    is_python: bool = False
    exe: str = ""


# ---------------------------------------------------------------- decoding

def decode_tool_output(b: bytes) -> str:
    """Decode raw tool output: BOM, else mixed 8-bit prefix + UTF-16LE body, else UTF-8/cp936."""
    if b.startswith(b"\xff\xfe"):
        text = b[2:].decode("utf-16-le", "replace")
    elif b.startswith(b"\xfe\xff"):
        text = b[2:].decode("utf-16-be", "replace")
    elif b.startswith(b"\xef\xbb\xbf"):
        text = b.decode("utf-8-sig", "replace")
    elif b"\x00" in b:
        k = max(b.index(b"\x00") - 1, 0)
        text = _decode_plain(b[:k]) + b[k:].decode("utf-16-le", "replace")
    else:
        text = _decode_plain(b)
    return text.replace("\x00", "")


def _decode_plain(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("cp936", "replace")


# ------------------------------------------------------------ attach table

_GDB_FAIL = re.compile(r"Could not attach|ptrace: |No threads\.")
_GDB_HEADER = re.compile(r"^Thread \d+ ", re.M)
_EU_FAIL = re.compile(r"Operation not permitted|dwfl_thread_getframes|dwfl_linux_proc_attach|no matching")
_PYSPY_FAIL = re.compile(r"^Error:|Failed to (?:open|find|copy)", re.M)
_CDB_FAIL = re.compile(r"Win32 error 0n\d+|Unable to examine process|Cannot debug pid")


def attach_failed(tool: str, rc, text: str):
    """Decide attach success from the tool output text, never from the exit code alone.

    Returns (failed, reason); a success is (False, "-").  First matching rule wins.
    """
    text = text or ""
    if tool == "gdb":
        if _GDB_FAIL.search(text):
            return True, "attach-denied"
        if not _GDB_HEADER.search(text):
            return True, "no-stack"
        return False, "-"
    if tool == "eu-stack":
        if _EU_FAIL.search(text) or rc != 0:
            return True, "attach-denied"
        return False, "-"
    if tool == "py-spy":
        if "Permission denied" in text:
            return True, "permission"
        if rc != 0 or _PYSPY_FAIL.search(text):
            return True, "attach-denied"
        return False, "-"
    if tool == "cdb":
        if _CDB_FAIL.search(text):
            return True, "attach-denied"
        return False, "-"
    if tool == "procdump":
        if isinstance(rc, int) and rc >= 2 ** 31:
            rc -= 2 ** 32
        if rc == 1 or "Dump 1 complete" in text:
            return False, "-"
        if rc == -2 or "0x00000005" in text:
            return True, "privilege"
        return True, "tool-rc-%s" % rc
    return (rc != 0), ("-" if rc == 0 else "tool-rc-%s" % rc)


# ----------------------------------------------------------------- parsers

def _strip_trailing_parens(s: str) -> str:
    """Remove one trailing balanced '(...)' group (the gdb argument list)."""
    s = s.rstrip()
    if not s.endswith(")"):
        return s
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        c = s[i]
        if c == ")":
            depth += 1
        elif c == "(":
            depth -= 1
            if depth == 0:
                return s[:i].rstrip()
    return s


_GDB_THREAD = re.compile(r"^Thread (\d+) \((.*)\):\s*$")
_GDB_FRAME = re.compile(r"^#\d+\s+(.*)$")


def _gdb_frame(rest: str) -> str:
    rest = re.sub(r"^0x[0-9a-fA-F]+ in ", "", rest.strip())
    loc = None
    m = re.search(r"\s+at\s+(\S+)$", rest)
    if m:
        loc = m.group(1)
        rest = rest[:m.start()]
    else:
        m = re.search(r"\s+from\s+\S+$", rest)
        if m:
            rest = rest[:m.start()]
    name = _strip_trailing_parens(rest) or "??"
    return name + (" at " + loc if loc else "")


def parse_gdb(text: str):
    threads, cur = [], None
    for line in text.splitlines():
        line = line.rstrip("\r")
        m = _GDB_THREAD.match(line)
        if m:
            inner = m.group(2)
            lwp = re.search(r"LWP (\d+)", inner) or re.search(r"process (\d+)", inner)
            name = re.search(r'"(.*)"', inner)
            cur = {"tid": lwp.group(1) if lwp else m.group(1),
                   "name": name.group(1) if name else None, "frames": []}
            threads.append(cur)
            continue
        if line.startswith("[Inferior "):
            cur = None
            continue
        m = _GDB_FRAME.match(line)
        if m and cur is not None:
            cur["frames"].append(_gdb_frame(m.group(1)))
    return threads


_EU_THREAD = re.compile(r"^TID (\d+):")
_EU_FRAME = re.compile(r"^#\d+\s+0x[0-9a-fA-F]+\s*(.*)$")


def parse_eustack(text: str):
    threads, cur = [], None
    for line in text.splitlines():
        line = line.rstrip("\r")
        m = _EU_THREAD.match(line)
        if m:
            cur = {"tid": m.group(1), "name": None, "frames": []}
            threads.append(cur)
            continue
        m = _EU_FRAME.match(line)
        if m and cur is not None:
            rest = m.group(1).strip()
            if not rest or rest.startswith("-"):
                cur["frames"].append("??")
                continue
            loc = re.search(r"\(?(\S+:\d+)\)?\s*$", rest)
            name = rest.split()[0]
            if loc and loc.group(1) != name:
                name += " at " + loc.group(1)
            cur["frames"].append(name)
    return threads


# py-spy prints `: "name"` only when it knows the thread name (no `threading` import: `Thread 123 (active+gil)`)
_PYSPY_THREAD = re.compile(r'^Thread\s+(\S+)\s+\(([^)]*)\)(?::\s*(?:"(.*)")?)?\s*$')
_PYSPY_FRAME = re.compile(r"^\s+(.+?)\s+\((.+):(\d+)\)\s*$")


def parse_pyspy(text: str):
    threads, cur = [], None
    for line in text.splitlines():
        line = line.rstrip("\r")
        m = _PYSPY_THREAD.match(line)
        if m:
            cur = {"tid": m.group(1), "name": m.group(3), "frames": []}
            threads.append(cur)
            continue
        if cur is None or not line.startswith((" ", "\t")) or not line.strip():
            continue
        m = _PYSPY_FRAME.match(line)
        cur["frames"].append("%s at %s:%s" % m.group(1, 2, 3) if m else line.strip())
    return threads


_HEX_ADDR = r"[0-9a-fA-F]{8}`[0-9a-fA-F]{8}"
_CDB_HEADER = re.compile(r'^[.#\s]*\d+\s+Id:\s+([0-9a-fA-F]+\.[0-9a-fA-F]+)\b.*?(?:"(.*)")?\s*$')
_CDB_FRAME = re.compile(
    r"^(?:\d{2,3}\s+)?(?:\(Inline Function\)|" + _HEX_ADDR + r")\s+(?:" + _HEX_ADDR + r"|-{8}`-{8})\s+(\S.*?)\s*$")
_CDB_SRC = re.compile(r"^(.*?)\s+\[(.*) @ (\d+)\]$")


def parse_cdb(text: str):
    threads, cur = [], None
    for line in text.splitlines():
        line = line.rstrip("\r")
        m = _CDB_HEADER.match(line)
        if m:
            cur = {"tid": m.group(1), "name": m.group(2), "frames": []}
            threads.append(cur)
            continue
        m = _CDB_FRAME.match(line)
        if not m:
            continue
        site = m.group(1)
        s = _CDB_SRC.match(site)
        if s:
            site = "%s at %s:%s" % s.group(1, 2, 3)
        if cur is None:
            cur = {"tid": "?", "name": None, "frames": []}
            threads.append(cur)
        cur["frames"].append(site)
    return threads


# ---------------------------------------------------------------- classify

_GPU_WAIT = re.compile(
    r"urEventWait|zeEventHostSynchronize|zeCommandListHostSynchronize|queueFinish|piEventsWait"
    r"|appendUSMMemcpy|sycl::.*wait")
# `read` only as a whole word-part: `start_thread` / `BaseThreadInitThunk` must not match.
_BLOCKED = re.compile(
    r"futex|poll|epoll_wait|nanosleep|(?:^|[^A-Za-z])read(?:64|v)?(?![A-Za-z])|WaitForSingleObject"
    r"|WaitForMultipleObjects|NtWait|SleepConditionVariable|RtlSleep")


def classify(thread_samples) -> str:
    """Class of ONE thread from its samples (oldest first, `{"state", "frames"}`)."""
    samples = list(thread_samples or [])
    if not samples:
        return "unknown"
    for s in samples:
        if any(_GPU_WAIT.search(f) for f in (s.get("frames") or [])[:12]):
            return "gpu-wait"
    last = samples[-1]
    if last.get("state", "?") in ("S", "D", "?") and any(
            _BLOCKED.search(f) for f in (last.get("frames") or [])[:3]):
        return "blocked"
    states = [s.get("state", "?") for s in samples]
    if states.count("R") >= 2:
        return "spinning"
    if states.count("?") >= 2:
        tops = {(s.get("frames") or [""])[0] for s in samples if s.get("state", "?") == "?"}
        if len(tops) > 1:
            return "spinning"
    return "unknown"


# ------------------------------------------------------------------- group

def _strip_frame(f: str) -> str:
    f = re.sub(r"\s+at\s+\S+$", "", f)
    return re.sub(r"\+0x[0-9a-fA-F]+$", "", f)


def group(threads):
    """Group threads with the same (class, top 8 frames) -> [{count, class, top, tids}]."""
    groups = {}
    for t in threads:
        top = tuple(_strip_frame(f) for f in (t.get("frames") or [])[:8])
        key = (t.get("class", "unknown"), top)
        g = groups.setdefault(key, {"count": 0, "class": key[0], "top": list(top), "tids": []})
        g["count"] += 1
        g["tids"].append(t.get("tid"))
    return sorted(groups.values(), key=lambda g: (-g["count"], g["class"]))


# ------------------------------------------------------------------ bundle

def write_bundle(dir, stream):
    """Print every file under `dir` (recursive, sorted by posix relpath) in the C1 framing."""
    root = Path(dir)
    files = sorted((p for p in root.rglob("*") if p.is_file()),
                   key=lambda p: p.relative_to(root).as_posix())
    sent = 0
    for p in files:
        rel = p.relative_to(root).as_posix()
        size = p.stat().st_size
        if size > BUNDLE_MAX_BYTES:
            stream.write("=== SKIP %s %d too-large ===\n" % (rel, size))
            continue
        data = p.read_bytes()
        stream.write("=== FILE %s %d b64 ===\n" % (rel, len(data)))
        b64 = base64.b64encode(data).decode("ascii")
        for i in range(0, len(b64), 76):
            stream.write(b64[i:i + 76] + "\n")
        sent += 1
    stream.write("=== END %d ===\n" % sent)


_BUNDLE_FILE = re.compile(r"^=== FILE (.+) (\d+) b64 ===$")
_BUNDLE_OTHER = re.compile(r"^=== (?:SKIP .+ \d+ too-large|END \d+) ===$")
_B64_LINE = re.compile(r"^[A-Za-z0-9+/=]+$")


def _safe_relpath(rel: str) -> bool:
    if rel.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", rel):
        return False
    return ".." not in re.split(r"[/\\]", rel)


def split_bundle(text: str, dest):
    """Write the files of a bundle under `dest`; return the written posix relpaths."""
    dest = Path(dest)
    written = []
    cur = None  # (relpath, nbytes, [b64 lines])

    def finish():
        nonlocal cur
        if cur is None:
            return
        rel, nbytes, lines = cur
        cur = None
        if not _safe_relpath(rel):
            return
        try:
            data = base64.b64decode("".join(lines), validate=True)
        except ValueError:
            return
        if len(data) != nbytes:
            return
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        written.append(rel)

    for line in text.splitlines():
        line = line.rstrip("\r")
        m = _BUNDLE_FILE.match(line)
        if m:
            finish()
            cur = (m.group(1), int(m.group(2)), [])
        elif _BUNDLE_OTHER.match(line):
            finish()
        elif cur is not None and _B64_LINE.match(line):
            cur[2].append(line)
    finish()
    return written
