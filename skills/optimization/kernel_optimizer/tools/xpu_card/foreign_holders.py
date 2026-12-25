#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Foreign GPU holders of the given DRM cards, active vs idle (TP preflight item 2).

    python3 tools/xpu_card/foreign_holders.py --cards 3 4 [--window 5] [--vram-mib 256] [--self-pid PID ...]

Matches every /proc/<pid>/fd by DEVICE NUMBER (st_rdev), so processes inside containers are
found too (their /dev/dri nodes are other inodes; fuser / lsof miss them). For each holder fd on
a rank card it reads /proc/<pid>/fdinfo twice, --window seconds apart:
  busy   = delta of drm-cycles-<engine> (busy time; drm-total-cycles-* are timestamp totals)
  vram   = drm-resident-vram0
A holder is ACTIVE when any busy delta > 0 or vram > --vram-mib on that card, else IDLE.

Prints one line per holder and card:
  FOREIGN_HOLDER pid=<pid> comm=<comm> card=<n> busy_delta=<cycles> vram_kib=<k> state=ACTIVE|IDLE
and a summary:
  FOREIGN_ACTIVE=<count> FOREIGN_IDLE=<count>
  FOREIGN_HOLDERS_OK=1|0     (0 = at least one ACTIVE holder -> refuse)
Runs in about --window seconds plus well under a second of /proc scanning.
"""
import argparse
import os
import re
import time


def card_rdevs(cards):
    """map st_rdev -> card number for /dev/dri/cardN and its renderD node."""
    out = {}
    for c in cards:
        dev = f"/sys/class/drm/card{c}/device/drm"
        names = [f"card{c}"]
        if os.path.isdir(dev):
            names += [n for n in os.listdir(dev) if n.startswith("renderD")]
        for n in names:
            p = f"/dev/dri/{n}"
            try:
                out[os.stat(p).st_rdev] = c
            except OSError:
                pass
    return out


def scan(rdevs, skip):
    """[(pid, fd, card)] of every fd on a rank card."""
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in skip:
            continue
        d = f"/proc/{pid}/fd"
        try:
            fds = os.listdir(d)
        except OSError:
            continue
        for fd in fds:
            try:
                st = os.stat(f"{d}/{fd}")
            except OSError:
                continue
            if st.st_rdev in rdevs and (st.st_mode & 0o170000) == 0o020000:
                hits.append((int(pid), fd, rdevs[st.st_rdev]))
    return hits


def fdinfo(pid, fd):
    busy, vram = {}, 0
    try:
        for line in open(f"/proc/{pid}/fdinfo/{fd}"):
            m = re.match(r"drm-cycles-(\w+):\s+(\d+)", line)
            if m:
                busy[m.group(1)] = int(m.group(2))
            m = re.match(r"drm-resident-vram0:\s+(\d+)\s*KiB", line)
            if m:
                vram = int(m.group(1))
    except OSError:
        pass
    return busy, vram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, nargs="+", required=True, help="DRM card numbers of the ranks")
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--vram-mib", type=float, default=256.0)
    ap.add_argument("--self-pid", type=int, nargs="*", default=[], help="pids to ignore (our own jobs)")
    a = ap.parse_args()
    skip = set(a.self_pid) | {os.getpid()}
    rdevs = card_rdevs(a.cards)
    hits = scan(rdevs, skip)
    first = {(p, fd): fdinfo(p, fd) for p, fd, _ in hits}
    time.sleep(a.window)
    agg = {}
    for p, fd, c in hits:
        b0, _ = first[(p, fd)]
        b1, v1 = fdinfo(p, fd)
        delta = sum(max(0, b1.get(k, 0) - b0.get(k, 0)) for k in b1)
        e = agg.setdefault((p, c), [0, 0])
        e[0] += delta
        e[1] += v1
    n_act = n_idle = 0
    for (p, c), (delta, vram) in sorted(agg.items()):
        try:
            comm = open(f"/proc/{p}/comm").read().strip()
        except OSError:
            comm = "?"
        active = delta > 0 or vram > a.vram_mib * 1024
        n_act += active
        n_idle += not active
        print(f"FOREIGN_HOLDER pid={p} comm={comm} card={c} busy_delta={delta} vram_kib={vram} "
              f"state={'ACTIVE' if active else 'IDLE'}")
    print(f"FOREIGN_ACTIVE={n_act} FOREIGN_IDLE={n_idle}")
    print(f"FOREIGN_HOLDERS_OK={0 if n_act else 1}")


if __name__ == "__main__":
    main()
