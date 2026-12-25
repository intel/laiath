#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stuck / quiet fixture targets for the harness liveness judge (Linux).

  stuck.py zombie                 a worker thread spins while the main thread issues the raw exit syscall of the
                                  leader only, so the leader becomes Z with a live thread
  stuck.py gpubusy <fdinfo_root>  writes <root>/<pid>/fdinfo/9 with a drm-cycles-ccs line that grows every 0.5 s;
                                  no stdout, no CPU spin
  stuck.py slowserver <port> [secs]  accepts and never replies; with secs it closes every connection after
                                  secs seconds and exits 0
  stuck.py recvwait <port> [secs]  connects and blocks in recv; exits 0 when the server closes. Safety bound: the
                                  recv times out after secs + 30 s (default secs 60) and exits 3

Every mode writes READY to the file named by env READY once it is in its steady state. There is no periodic
stdout/heartbeat output: it would count as output progress and mask a stuck verdict.
Termination: zombie / gpubusy / slowserver (no secs) run until the harness kills them; recvwait is bounded
as above.
"""
import ctypes
import os
import platform
import socket
import sys
import threading
import time

_SYS_EXIT = {"x86_64": 60, "aarch64": 93}


def _ready():
    path = os.environ.get("READY")
    if path:
        with open(path, "w") as f:
            f.write("READY")


def _spin():
    n = 0
    while True:
        n += 1


def mode_zombie():
    if not sys.platform.startswith("linux"):
        print("zombie mode is Linux only", file=sys.stderr)
        return 2
    nr = _SYS_EXIT.get(platform.machine())
    if nr is None:
        print("no SYS_exit number for %s" % platform.machine(), file=sys.stderr)
        return 2
    threading.Thread(target=_spin, name="spin-worker").start()
    time.sleep(0.5)
    _ready()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall(nr, 0)  # SYS_exit: ends only this (leader) thread; the process lives on in the spinner
    return 0


def mode_gpubusy(root):
    pid = os.getpid()
    fdinfo_dir = os.path.join(root, str(pid), "fdinfo")
    os.makedirs(fdinfo_dir, exist_ok=True)
    final = os.path.join(fdinfo_dir, "9")
    tmp = os.path.join(root, str(pid), "fdinfo9.tmp")  # outside fdinfo/ so a reader never sums it twice
    cycles = 0
    first = True
    while True:
        cycles += 100000
        with open(tmp, "w") as f:
            f.write("drm-driver:\txe\ndrm-cycles-ccs:\t%d\n" % cycles)
        os.replace(tmp, final)
        if first:
            _ready()
            first = False
        time.sleep(0.5)


def mode_slowserver(port, secs):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(8)
    _ready()
    conns = []
    deadline = None
    while True:
        if deadline is not None:
            left = deadline - time.time()
            if left <= 0:
                for c in conns:
                    c.close()
                return 0
            srv.settimeout(left)
        try:
            c, _ = srv.accept()
        except socket.timeout:
            continue
        conns.append(c)
        if secs is not None and deadline is None:
            deadline = time.time() + secs


def mode_recvwait(port, secs):
    bound = (secs if secs is not None else 60) + 30
    s = None
    for _ in range(50):
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            break
        except OSError:
            time.sleep(0.2)
    if s is None:
        print("recvwait: cannot connect to 127.0.0.1:%d" % port, file=sys.stderr)
        return 3
    s.settimeout(bound)
    _ready()
    try:
        s.recv(1)  # blocks in recv until the server closes
    except socket.timeout:
        return 3
    return 0


def main(argv):
    mode = argv[1] if len(argv) > 1 else ""
    if mode == "zombie":
        return mode_zombie()
    if mode == "gpubusy" and len(argv) > 2:
        return mode_gpubusy(argv[2])
    if mode in ("slowserver", "recvwait") and len(argv) > 2:
        secs = float(argv[3]) if len(argv) > 3 else None
        port = int(argv[2])
        return mode_slowserver(port, secs) if mode == "slowserver" else mode_recvwait(port, secs)
    print("usage: stuck.py zombie | gpubusy <fdinfo_root> | slowserver <port> [secs] | recvwait <port> [secs]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
