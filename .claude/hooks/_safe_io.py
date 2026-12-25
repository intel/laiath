# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The one bounded, regular-file-only I/O of a hook (R2-Y-1).

A hook reads and appends to files an operator or an earlier run may have replaced with a FIFO, a device, a huge sparse file
or a symlink to one (`/dev/zero`). `open()` on a FIFO blocks until the harness kills the hook, and a killed hook is no
decision: the gate fails open with neither HOOK-ERROR nor a recorded gap. Every reader and appender of a ledger, anchor,
gaps, kill-switch, `.current-task` or hook-error file therefore goes through this module: the file is opened non-blocking,
`fstat` must say regular, the size is bounded, and a refusal is an `OSError` (`NotRegular`) that the callers' existing
`except OSError` branches already turn into a recorded outcome. Stdlib only.
"""
import errno
import heapq
import os
import stat

_FLAGS = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_CLOEXEC", 0)
BINARY = getattr(os, "O_BINARY", 0)   # Windows: `os.open` defaults to text mode (0x1A ends a read, LF is written as CRLF); 0 on POSIX


class NotRegular(OSError):
    """The path is not a regular file, or it is larger than the bound of the call. Never a hang."""


def _open(path, flags):
    return os.open(path, flags | _FLAGS, 0o644)


def _regular(fd, path, max_bytes):
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise NotRegular(errno.EINVAL, "not a regular file", str(path))
    if max_bytes is not None and st.st_size > max_bytes:
        raise NotRegular(errno.EFBIG, f"larger than {max_bytes} bytes", str(path))
    return st


def check_regular(path, max_bytes=None):
    """Raise unless `path` is a regular file of at most `max_bytes` (FileNotFoundError when absent). Opens non-blocking."""
    fd = _open(path, os.O_RDONLY)
    try:
        _regular(fd, path, max_bytes)
    finally:
        os.close(fd)


def read_bytes(path, max_bytes, binary=False):
    """The bytes of a regular file of at most `max_bytes`. FileNotFoundError when absent; `NotRegular` for a FIFO, device,
    directory-like or oversized file (also when it grew past the bound while it was read); other OSError as `open` raises.
    `binary` reads the raw bytes on Windows too (a key file), never the text-mode translation."""
    fd = _open(path, os.O_RDONLY | (BINARY if binary else 0))
    try:
        _regular(fd, path, max_bytes)
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > max_bytes:
                raise NotRegular(errno.EFBIG, f"larger than {max_bytes} bytes", str(path))
            chunks.append(chunk)
    finally:
        os.close(fd)


def read_head(path, max_bytes):
    """The first `max_bytes` bytes of a regular file of ANY size (the head of a transcript, whose later records are not
    needed): `(bytes, truncated)`. FileNotFoundError when absent; `NotRegular` for a FIFO, device or directory-like path;
    other OSError as `open` raises. Opened non-blocking, so a FIFO is an error at once, never a hang."""
    fd = _open(path, os.O_RDONLY)
    try:
        _regular(fd, path, None)
        chunks, total = [], 0
        while total <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            chunks.append(chunk)
        data = b"".join(chunks)
        return data[:max_bytes], len(data) > max_bytes
    finally:
        os.close(fd)


def read_tail(path, max_bytes):
    """The last `max_bytes` bytes of a regular file of ANY size (the end of a transcript, where the newest records are):
    `(bytes, truncated)`, `truncated` true when earlier bytes were left out. FileNotFoundError when absent; `NotRegular` for a
    FIFO, device or directory-like path; other OSError as `open` raises. Opened non-blocking, so a FIFO is an error at once."""
    fd = _open(path, os.O_RDONLY)
    try:
        st = _regular(fd, path, None)
        start = max(0, st.st_size - max_bytes)
        if start:
            os.lseek(fd, start, os.SEEK_SET)
        chunks, total = [], 0
        while total < max_bytes:
            chunk = os.read(fd, min(65536, max_bytes - total))
            if not chunk:
                break
            total += len(chunk)
            chunks.append(chunk)
        return b"".join(chunks), start > 0
    finally:
        os.close(fd)


LIST_ENTRIES_MAX = 20000      # directory entries `newest_names` looks at (a longer listing is reported as capped, never ordered by name)


def newest_names(dirpath, prefix, suffix, cap, min_mtime=None):
    """`(names, capped)`: the names in `dirpath` that start with `prefix` and end with `suffix`, the `cap` most recently
    modified ones first (ties by name), each with a modification time of at least `min_mtime` when that is given. `capped` is
    true when a matching name was left out because of `cap` or because the directory has more than `LIST_ENTRIES_MAX`
    entries. A bound on a directory scan is a bound on AGE, never on the name: an identifier such as `agent-<random hex>`
    carries no order, so a cap that keeps the first names keeps an arbitrary subset (R1-A-5, R1-B-2). Memory is O(cap).
    OSError when the directory cannot be listed (a missing directory included); an entry that cannot be stat'ed counts as
    modified at time 0. Opens nothing, so a FIFO among the entries is only listed."""
    heap, kept, capped, seen = [], 0, False, 0
    with os.scandir(dirpath) as it:
        for ent in it:
            seen += 1
            if seen > LIST_ENTRIES_MAX:
                capped = True
                break
            if not (ent.name.startswith(prefix) and ent.name.endswith(suffix)):
                continue
            try:
                mt = ent.stat().st_mtime
            except OSError:
                mt = 0.0
            if min_mtime is not None and mt < min_mtime:
                continue
            kept += 1
            item = (mt, _Rev(ent.name))
            if len(heap) < cap:
                heapq.heappush(heap, item)
            else:
                heapq.heappushpop(heap, item)
    capped = capped or kept > len(heap)
    return [n.name for _mt, n in sorted(heap, reverse=True)], capped


class _Rev:
    """A name that sorts in reverse, so the heap drops the oldest and, among equal times, the name that sorts last."""
    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __lt__(self, other):
        return self.name > other.name


def read_text(path, max_bytes):
    """`read_bytes` decoded as UTF-8 with `errors="replace"` (undecodable bytes decide by rule, never raise)."""
    return read_bytes(path, max_bytes).decode("utf-8", errors="replace")


def append_text(path, text, max_size=None, fsync=False):
    """Append `text` to a regular file (created when absent). Opened non-blocking, so a FIFO without a reader is an
    OSError at once, never a hang; a file that is not regular, or already holds `max_size` bytes or more, is `NotRegular`
    and nothing is written."""
    fd = _open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise NotRegular(errno.EINVAL, "not a regular file", str(path))
        if max_size is not None and st.st_size >= max_size:
            raise NotRegular(errno.EFBIG, f"already {max_size} bytes or more", str(path))
        data = text.encode("utf-8")
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def replace_text(path, text):
    """Write `text` as the whole content of `path` through a unique temporary file (`<basename>.<pid>.<rand>.tmp`)
    created exclusively (`O_EXCL`, mode 0o644), fsynced, and renamed over it. Never follows a symlink (`O_EXCL`), never
    collides with a leftover `<path>.tmp` or concurrent writer, and unlinks the temporary file on any `BaseException`."""
    path_str = os.fspath(path)
    parent, base = os.path.split(path_str)
    data = text.encode("utf-8")
    for _ in range(16):
        tmp = os.path.join(parent, f"{base}.{os.getpid()}.{os.urandom(8).hex()}.tmp")
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FLAGS, 0o644)
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(errno.EEXIST, "could not allocate unique temp file", path_str)
    try:
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path_str)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
