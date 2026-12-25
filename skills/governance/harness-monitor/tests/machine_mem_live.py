# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GPU memory verification driver for the harness monitor (plan.md 24.2 C-MEMLIVE, 24.11 / 24.12 C-MEMSHOT).

    machine_mem_live.py run --label L --exec "<wrapper>" --out-dir D [--max-s 150] [--expect-pci P]
                            [--expect-class integrated|discrete] [--expect-pool dedicated|shared|unknown]
                            [--expect-reason ok|<prefix>] [--expect-total N] [--shot]
    machine_mem_live.py hop --log F --exec W -- <arg>        (internal: the forwarding hop `run` installs as LAIATH_GPU_EXEC)
    machine_mem_live.py selftest [--browser --out-dir D]

`run` starts the existing `validation_status.py machine-watch` with the remote leg pointed at a logging hop, freezes the
file at the write that meets the gate, serves it through the real harness-monitor server.py (harness_sim S4 roots),
renders /api/state with node, and with --shot judges one seeded headless-Chrome session (layout, PNG, layout re-read)
of the same served state. Stdlib only. Never starts Chrome on an unseeded profile; kills only its own process trees.
Termination: the watcher is bounded by --until-pid (this process) and an explicit kill, the wait for the file by --max-s,
the server poll by 60 polls, the browser session by a 90 s limit; the hop spawns one child and never re-invokes itself
(it drops LAIATH_GPU_EXEC from the child environment).
"""
import argparse
import base64
import copy
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from collections import Counter
from datetime import datetime, timezone
from decimal import Context, Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
SELF = Path(__file__).resolve()
HM = HERE.parent
REPO = HERE.parents[3]
SERVER = HM / 'scripts' / 'server.py'
VSTATUS = REPO / '.laiath' / 'scripts' / 'validation_status.py'
LIVE_CAPTURE = REPO / 'skills' / 'debug' / 'live_capture'
SHOT_PY = (Path(os.environ['LAIATH_HEADLESS_SHOT']) / 'shot.py' if os.environ.get('LAIATH_HEADLESS_SHOT')
           else Path('LAIATH_HEADLESS_SHOT-unset') / 'shot.py')  # opt-in: unset -> missing -> tests skip

SIM_TASK = '10-14-sim-task'
GIB = 1073741824
CLASS_PREFIXES = ('counter not readable: ', 'total unknown: ', 'no permission: ')
BAD_PORTS = ()  # ports the live probe must not use (none)
MID = '\u00b7'
TS_FMT = '%Y-%m-%dT%H:%M:%SZ'
VIEW_W, VIEW_H = 1600, 3200
SESSION_LIMIT_S = 90.0
CHECK_ORDER = ('pct', 'gib', 'title', 'pool', 'reason', 'nosoftware', 'english', 'visible', 'inframe', 'titlefit',
               'memarc', 'aligned', 'panels', 'pixels', 'stale')
IDLE_FILL = 'rgb(107, 118, 131)'  # computed fill of an idle .g-arc (--idle #6b7683)
RUN_FILL = 'rgb(232, 163, 23)'  # computed fill of a busy .g-arc (--run #e8a317)
LONG_TITLE = 30  # a CPU / GPU title this long cannot fit one line at the 120 px gauge width (12 px bold)
NODE_CHECKS = ('pct', 'gib', 'title', 'pool', 'reason', 'nosoftware', 'english', 'visible', 'stale')
CLASS_POOL = {'integrated': 'shared', 'discrete': 'dedicated'}  # entry class -> pool word; any other valid class -> unknown
CLASSES = ('integrated', 'discrete', 'unknown')

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # a proxy env must never catch 127.0.0.1


def out(line):
    print(line, flush=True)


def one_line(s, n=400):
    return re.sub(r'\s+', ' ', str(s)).strip()[:n]


def full_title(text, attr):
    """The gauge title text is the whole name its tooltip starts with: the tooltip is the title itself, or the title
    plus a ` · ` note (R11: a harness-host CPU tooltip adds the harness-load note after the name)."""
    return bool(text) and (attr == text or attr.startswith(text + ' · '))


def iso(t):
    return time.strftime(TS_FMT, time.gmtime(t))


def parse_iso(s):
    return datetime.strptime(s, TS_FMT).replace(tzinfo=timezone.utc).timestamp()


def http_get(url, timeout=5.0):
    with OPENER.open(url, timeout=timeout) as r:
        return r.read()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def spawn(cmd, **kw):
    if os.name != 'nt':
        kw['start_new_session'] = True
    return subprocess.Popen(cmd, **kw)


def kill_tree(p):
    """Kill only the process tree of `p` (never another process of the user)."""
    if p is None or p.poll() is not None:
        return
    try:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30)
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        p.wait(timeout=10)
    except subprocess.SubprocessError:
        pass


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


# --------------------------------------------------------------------------------------------- number formats

def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def jsr(x):
    return int(math.floor(x + 0.5))  # JS Math.round


def exp_pct(used, total):
    """floor(100*used/total + 0.5), exact in integers (JS Math.round on the percentage); not clamped: a soft limit
    reading with used > total shows its true percentage (plan 24.14.9 decision 1)."""
    return max(0, (200 * used + total) // (2 * total))


def gib_text(n):
    """(n / 2^30).toFixed(1): the exact quotient rounded half up to one decimal."""
    q = Context(prec=60).divide(Decimal(n), Decimal(GIB))
    return str(q.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))


def reading(e):
    u, t = e.get('used'), e.get('total')
    return (e.get('reason') == 'ok' and isinstance(u, int) and isinstance(t, int) and not isinstance(u, bool)
            and not isinstance(t, bool) and t > 0 and u >= 0)


def mach_of(label):
    return (label or '').split(' (')[0]


def skip_machine(m):
    return bool(m.get('stale')) or m.get('reachable') is False


def mem_title(m, e):
    return f"{m['machine']} {MID} {e.get('name') or 'GPU name unknown'} {MID} {e.get('pool')} memory"


def is_mem(r):
    return (r.get('title') or '').endswith(' memory')


_CJK = []


def cjk_ranges():
    """The normalised test_harness_monitor_gpumem.CJK_RANGES (the one definition, DA-66). Raises when it cannot be
    imported: the english check then fails, there is no copy to fall back on."""
    if not _CJK:
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import test_harness_monitor_gpumem as T
        got = []
        for lo, hi in T.CJK_RANGES:
            got.append((ord(lo) if isinstance(lo, str) else int(lo), ord(hi) if isinstance(hi, str) else int(hi)))
        _CJK.extend(got)
    return _CJK


def is_cjk(ch):
    c = ord(ch)
    return any(lo <= c <= hi for lo, hi in cjk_ranges())


# --------------------------------------------------------------------------------------------- hop

def cmd_hop(argv):
    """hop --log F --exec W -- <arg>: log <arg>, run `bash -c "W <quoted arg>"` (the _run_gpu_exec contract), return its rc."""
    log = wrapper = None
    rest = []
    i = 0
    while i < len(argv):
        t = argv[i]
        if t == '--':
            rest = argv[i + 1:]
            break
        if t == '--log' and i + 1 < len(argv):
            log = argv[i + 1]
            i += 2
        elif t == '--exec' and i + 1 < len(argv):
            wrapper = argv[i + 1]
            i += 2
        else:
            i += 1
    if log is None or wrapper is None or len(rest) != 1:
        print('usage: hop --log F --exec W -- <arg>', file=sys.stderr)
        return 2
    arg = rest[0]
    with open(log, 'a', encoding='utf-8') as f:
        f.write(json.dumps(arg) + '\n')
    env = {k: v for k, v in os.environ.items() if k != 'LAIATH_GPU_EXEC'}  # the hop never re-enters a hop
    bash = shutil.which('bash') or 'bash'
    return subprocess.run([bash, '-c', f'{wrapper} {shlex.quote(arg)}'], env=env).returncode


def live_mod(name):
    if str(LIVE_CAPTURE) not in sys.path:
        sys.path.insert(0, str(LIVE_CAPTURE))
    return __import__(name)


def hop_py():
    try:
        return live_mod('liveness').HOP_PY
    except Exception:  # noqa: BLE001
        return None


def classify_arg(arg, hp):
    if 'proc_snapshot.py' in arg and ' machine' in arg:
        return 'posix'
    if hp:
        for form in ('python', 'python3'):
            if arg == f'{form} -c "{hp}"':
                return form
    return None


def readonly_report(L, hoplog):
    args = []
    try:
        for ln in Path(hoplog).read_text(encoding='utf-8').splitlines():
            if ln.strip():
                args.append(json.loads(ln))
    except (OSError, ValueError):
        pass
    hp = hop_py()
    forms, other = set(), None
    for arg in args:
        f = classify_arg(str(arg), hp)
        if f:
            forms.add(f)
        elif other is None:
            other = str(arg)
    if other is not None:
        out(f'GPUMEM-READONLY {L} FAIL arg={one_line(other, 300)}')
        return False
    if not args:
        out(f'GPUMEM-READONLY {L} FAIL arg=<no forwarded command logged>')
        return False
    out(f"GPUMEM-READONLY {L} forms={','.join(sorted(forms))} n={len(args)}")
    return True


# --------------------------------------------------------------------------------------------- verdict / expect

def entries_verdict(entries, reason):
    """Problems of the gpu machine's gpu_mem list: a reading or a class reason per entry, or an exact reason."""
    if not entries and not (reason and reason != 'ok'):
        return ['no gpu_mem entry and no reason']
    bad = []
    for e in entries:
        if e.get('reason') == 'ok':
            if not reading(e):  # a soft limit entry with used > total is a reading (24.14.9 decision 1)
                bad.append(f"{e.get('id')}: reading out of range used={e.get('used')} total={e.get('total')}")
        elif not str(e.get('reason') or '').startswith(CLASS_PREFIXES):
            bad.append(f"{e.get('id')}: reason outside the three classes: {one_line(e.get('reason'), 80)}")
    return bad


def expect_check(entries, a):
    """(ok, why) for the --expect-* flags (RT-R13-04): the DUT entry is the pci match, else the pool match, else the
    class match."""
    if a.expect_pci:
        cand = [e for e in entries if e.get('pci') == a.expect_pci]
        how = f'pci {a.expect_pci}'
    elif a.expect_pool:
        cand = [e for e in entries if e.get('pool') == a.expect_pool]
        how = f'pool {a.expect_pool}'
    elif a.expect_class:
        cand = [e for e in entries if e.get('class') == a.expect_class]
        how = f'class {a.expect_class}'
    else:
        cand, how = list(entries), 'any entry'
    if len(cand) != 1:
        return False, f'{len(cand)} entries match {how} (need exactly 1)'
    e = cand[0]
    if a.expect_class and e.get('class') != a.expect_class:
        return False, f"class {e.get('class')} != {a.expect_class}"
    if a.expect_pool and e.get('pool') != a.expect_pool:
        return False, f"pool {e.get('pool')} != {a.expect_pool}"
    if a.expect_reason:
        if a.expect_reason == 'ok':
            if not (e.get('reason') == 'ok' and reading(e) and e['used'] > 0):
                return False, f"reason {one_line(e.get('reason'), 80)!r} used={e.get('used')} is not a reading > 0"
        elif not str(e.get('reason') or '').startswith(a.expect_reason):
            return False, f"reason {one_line(e.get('reason'), 80)!r} does not start with {a.expect_reason!r}"
    if a.expect_total is not None:
        t = e.get('total')
        if not isinstance(t, int) or abs(t - a.expect_total) > 0.01 * a.expect_total:
            return False, f'total {t} not within 1% of {a.expect_total}'
    return True, ''


def gate_met(f):
    g = ((f or {}).get('machines') or {}).get('gpu')
    if not isinstance(g, dict) or not g.get('reachable'):
        return False
    mem = g.get('gpu_mem')
    return (isinstance(mem, list) and len(mem) > 0) or bool(g.get('gpu_mem_reason'))


# --------------------------------------------------------------------------------------------- PNG codec

PNG_SIG = b'\x89PNG\r\n\x1a\n'


class PngError(Exception):
    pass


class Png:
    """8-bit RGB / RGBA non-interlaced PNG, rows unfiltered on demand (filters 0-4)."""

    def __init__(self, data):
        if data[:8] != PNG_SIG:
            raise PngError('png format: bad signature')
        pos, idat, hdr = 8, [], None
        while pos + 8 <= len(data):
            n, typ = struct.unpack('>I4s', data[pos:pos + 8])
            body = data[pos + 8:pos + 8 + n]
            pos += 12 + n
            if typ == b'IHDR':
                hdr = struct.unpack('>IIBBBBB', body)
            elif typ == b'IDAT':
                idat.append(body)
            elif typ == b'IEND':
                break
        if hdr is None:
            raise PngError('png format: no IHDR')
        w, h, depth, ctype, comp, flt, ilace = hdr
        if depth != 8 or ctype not in (2, 6) or ilace != 0 or comp != 0 or flt != 0:
            raise PngError(f'png format: depth={depth} colortype={ctype} interlace={ilace}')
        self.w, self.h, self.ch = w, h, (3 if ctype == 2 else 4)
        try:
            self.raw = zlib.decompress(b''.join(idat))
        except zlib.error as exc:
            raise PngError(f'png format: {exc}')
        self.stride = 1 + w * self.ch
        if len(self.raw) < h * self.stride:
            raise PngError('png format: short pixel data')
        self.rows = []
        self.prev = bytes(w * self.ch)

    def decode_to(self, n):
        n = min(n, self.h)
        while len(self.rows) < n:
            y = len(self.rows)
            ft = self.raw[y * self.stride]
            line = self.raw[y * self.stride + 1:(y + 1) * self.stride]
            row = _unfilter(ft, line, self.prev, self.ch)
            self.rows.append(row)
            self.prev = row

    def at(self, x, y):
        if not (0 <= x < self.w and 0 <= y < len(self.rows)):
            return None
        i = x * self.ch
        row = self.rows[y]
        return (row[i], row[i + 1], row[i + 2])

    def distinct(self, cap=64):
        seen = set()
        for y in range(0, len(self.rows), 3):
            row = self.rows[y]
            for x in range(0, self.w, 3):
                i = x * self.ch
                seen.add((row[i], row[i + 1], row[i + 2]))
                if len(seen) >= cap:
                    return len(seen)
        return len(seen)


def _unfilter(ft, line, prev, bpp):
    if ft == 0:
        return bytes(line)
    o = bytearray(line)
    if ft == 1:
        for i in range(bpp, len(o)):
            o[i] = (o[i] + o[i - bpp]) & 255
    elif ft == 2:
        o = bytearray((a + b) & 255 for a, b in zip(line, prev))
    elif ft == 3:
        for i in range(len(o)):
            left = o[i - bpp] if i >= bpp else 0
            o[i] = (o[i] + ((left + prev[i]) >> 1)) & 255
    elif ft == 4:
        for i in range(len(o)):
            a = o[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            o[i] = (o[i] + pr) & 255
    else:
        raise PngError(f'png format: filter type {ft}')
    return bytes(o)


def encode_png(w, h, rows):
    raw = b''.join(b'\x00' + bytes(r) for r in rows)

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return (PNG_SIG + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 1)) + chunk(b'IEND', b''))


# --------------------------------------------------------------------------------------------- pixel checks

def cdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def parse_rgb(s):
    m = re.match(r'rgba?\(\s*(\d+),\s*(\d+),\s*(\d+)', s or '')
    return tuple(int(g) for g in m.groups()) if m else None


def ring_samples(png, cx, cy, rad):
    pts = []
    for k in range(360):
        a = math.radians(-90 + k + 0.5)
        pts.append(png.at(int(math.floor(cx + rad * math.cos(a))), int(math.floor(cy + rad * math.sin(a)))))
    return pts


def ink_problem(png, rect, name):
    if not rect:
        return [f'{name} rect missing']
    x0, y0 = max(0, int(math.floor(rect[0]))), max(0, int(math.floor(rect[1])))
    x1, y1 = min(png.w, int(math.ceil(rect[2]))), min(len(png.rows), int(math.ceil(rect[3])))
    if x1 <= x0 or y1 <= y0:
        return [f'{name} crop empty']
    lo, hi = [255, 255, 255], [0, 0, 0]
    for y in range(y0, y1):
        row = png.rows[y]
        for x in range(x0, x1):
            i = x * png.ch
            for k in range(3):
                v = row[i + k]
                if v < lo[k]:
                    lo[k] = v
                if v > hi[k]:
                    hi[k] = v
    if max(hi[k] - lo[k] for k in range(3)) <= 48:
        return [f'{name} crop holds no ink']
    return []


def px_gauge(png, r, p):
    """Problems of one memory gauge in the PNG; p = expected percent of a reading (may exceed 100 for a soft limit
    reading: the arc is then full, fraction min(p, 100)/100), None for a `?` gauge."""
    svg = r.get('svg')
    if not svg or svg[2] - svg[0] <= 0:
        return ['svg rect missing']
    s = (svg[2] - svg[0]) / 88.0
    cx, cy = svg[0] + 44 * s, svg[1] + 44 * s
    s33 = ring_samples(png, cx, cy, 33 * s)
    if None in s33:
        return ['gauge outside the PNG']
    probs = []
    if p is not None:
        ring = parse_rgb(r.get('ring'))
        if ring is None:
            probs.append('ring fill unreadable')
        else:
            arc = sum(1 for c in s33 if cdiff(c, ring) > 24)
            ok = arc <= 10 if p == 0 else abs(arc / 360.0 - min(p, 100) / 100.0) <= 0.03
            if not ok:
                probs.append(f'arc {arc}/360 samples vs {p}%')
    else:
        mode = Counter(s33).most_common(1)[0][0]
        near = sum(1 for c in s33 if cdiff(c, mode) <= 24)
        if near < 342:
            probs.append(f'arc drawn on a ? gauge ({360 - near}/360 samples off the ground colour)')
        s40 = ring_samples(png, cx, cy, 40 * s)
        if None in s40:
            probs.append('dashed ring outside the PNG')
        else:
            dash = sum(1 for c in s40 if cdiff(c, mode) > 24)
            if dash < 72:
                probs.append(f'no dashed ring ({dash}/360 samples)')
    probs += ink_problem(png, r.get('pctr'), 'pct text')
    probs += ink_problem(png, r.get('titr'), 'title')
    return probs


# --------------------------------------------------------------------------------------------- checks

def pair_up(recs, machines):
    """Memory gauges of each served machine matched to its gpu_mem entries: by full title, then by order.
    -> (pairs [(machine, entry, rec | None)], extras [(machine, rec)])."""
    by_row = {}
    for r in recs:
        by_row.setdefault(mach_of(r.get('row')), []).append(r)
    pairs, extras = [], []
    for m in machines:
        ents = [e for e in (m.get('gpu_mem') or []) if isinstance(e, dict)]
        gs = [r for r in by_row.get(m['machine'], []) if is_mem(r)]
        used, slot, left_e = set(), {}, []
        for i, e in enumerate(ents):
            want = f'{exp_pct(e["used"], e["total"])}%' if reading(e) else '?'
            cands = [j for j, r in enumerate(gs) if j not in used and r.get('title') == mem_title(m, e)]
            j = next((j for j in cands if gs[j].get('pct') == want), cands[0] if cands else None)
            if j is None:
                left_e.append(i)
            else:
                used.add(j)
                slot[i] = j
        left_g = [j for j in range(len(gs)) if j not in used]
        for i in left_e:
            if left_g:
                slot[i] = left_g.pop(0)
        for i, e in enumerate(ents):
            pairs.append((m, e, gs[slot[i]] if i in slot else None))
        extras += [(m, gs[j]) for j in left_g]
    return pairs, extras


def verdict(bad):
    if not bad:
        return True, ''
    more = f' (+{len(bad) - 3} more)' if len(bad) > 3 else ''
    return False, '; '.join(bad[:3]) + more


def run_checks(lay, machines, png=None, geom=True, shot_s=0.0):
    """name -> (ok, why) for the checks of C-MEMSHOT; geom=False runs the node-render subset (no rects, no PNG)."""
    res = {}
    live = [m for m in machines if not skip_machine(m)]
    names = {m['machine'] for m in live}
    recs = lay.get('gauges') or []
    live_recs = [r for r in recs if mach_of(r.get('row')) in names]
    pairs, extras = pair_up(recs, live)
    lines = {mach_of(r.get('row')): r.get('lines') or [] for r in (lay.get('rows') or [])}
    mem_recs = [r for r in live_recs if is_mem(r)]

    bad = []
    for m, e, r in pairs:
        if reading(e):
            want = f'{exp_pct(e["used"], e["total"])}%'
            if r is None:
                bad.append(f"{m['machine']} {e.get('id')}: no memory gauge")
            elif r.get('pct') != want:
                bad.append(f"{m['machine']} {e.get('id')}: pct {r.get('pct')!r} != {want!r}")
    for m, r in extras:
        bad.append(f"{m['machine']}: extra memory gauge {r.get('title')!r}")
    res['pct'] = verdict(bad)

    bad = []
    for m, e, r in pairs:
        if reading(e) and r is not None:
            want = f'{gib_text(e["used"])} / {gib_text(e["total"])} GiB'
            if r.get('sub') != want:
                bad.append(f"{m['machine']} {e.get('id')}: sub {r.get('sub')!r} != {want!r}")
    res['gib'] = verdict(bad)

    bad = []
    for m, e, r in pairs:
        if r is None:
            continue
        t = r.get('title') or ''
        for part in (m['machine'], e.get('name') or 'GPU name unknown', f"{e.get('pool')} memory"):
            if part not in t:
                bad.append(f"{m['machine']} {e.get('id')}: title {t!r} lacks {part!r}")
    for r in mem_recs:  # memory donuts only: busy, CPU and NPU titles may hold luid_ (24.14.9 decision 3)
        for k in ('title', 'tattr', 'aria'):
            if 'luid_' in (r.get(k) or ''):
                bad.append(f"luid_ in gauge {k}: {one_line(r.get(k), 80)!r}")
    res['title'] = verdict(bad)

    bad = []
    for m, e, r in pairs:
        cls = e.get('class')
        who = f"{m['machine']} {e.get('id')}"
        if cls not in CLASSES:
            bad.append(f'{who}: entry class {cls!r} is not one of {"/".join(CLASSES)}')
            continue
        want = CLASS_POOL.get(cls, 'unknown')
        if e.get('pool') != want:
            bad.append(f"{who}: class {cls} pool {e.get('pool')!r} != {want!r}")
        elif r is not None and not (r.get('title') or '').endswith(f'{want} memory'):
            bad.append(f"{who}: class {cls} title {one_line(r.get('title'), 80)!r} does not end with {want + ' memory'!r}")
    res['pool'] = verdict(bad)

    bad = []
    for m, e, r in pairs:
        if reading(e):
            continue
        if r is None:
            bad.append(f"{m['machine']} {e.get('id')}: reason entry has no memory gauge")
            continue
        if r.get('pct') == '0%':
            bad.append(f"{m['machine']} {e.get('id')}: reason entry shows 0%")
        elif r.get('pct') != '?':
            bad.append(f"{m['machine']} {e.get('id')}: reason entry pct {r.get('pct')!r} != '?'")
        first = str(e.get('reason') or '')[:40]
        if first not in (r.get('sub') or ''):
            bad.append(f"{m['machine']} {e.get('id')}: sub {one_line(r.get('sub'), 60)!r} lacks the reason")
    for m in live:
        if [e for e in (m.get('gpu_mem') or []) if isinstance(e, dict)]:
            continue
        if 'gpu_mem_reason' not in m:
            want = 'GPU memory unknown (sampler does not report GPU memory)'
        elif m['gpu_mem_reason'] and m['gpu_mem_reason'] != 'ok':
            want = f"GPU memory unknown ({m['gpu_mem_reason']})"
        else:
            continue
        if want not in lines.get(m['machine'], []):
            bad.append(f"{m['machine']}: line {one_line(want, 80)!r} missing")
    res['reason'] = verdict(bad)

    bad = []
    for m in live:
        gp = m.get('gpus') or []
        sw = [g for g in gp if g.get('kind') == 'software']
        mine = [r for r in live_recs if mach_of(r.get('row')) == m['machine']]
        busy = [r for r in mine if not is_mem(r) and (r.get('title') or '').startswith(f"{m['machine']} {MID} GPU ")]
        if len(busy) != len(gp) - len(sw):
            bad.append(f"{m['machine']}: {len(busy)} busy GPU gauges for {len(gp) - len(sw)} non-software rows")
        blob = ' \n'.join(str(r.get(k) or '') for r in mine for k in ('pct', 'title', 'tattr', 'sub', 'aria'))
        for g in sw:
            for key in (g.get('id'), g.get('name')):
                if key and str(key) in blob:
                    bad.append(f"{m['machine']}: software row {one_line(key, 60)!r} shown")
        if gp and len(sw) == len(gp) and 'GPU n/a (software adapter only)' not in lines.get(m['machine'], []):
            bad.append(f"{m['machine']}: software-only line missing")
    res['nosoftware'] = verdict(bad)

    try:
        cjk_ranges()
    except Exception as exc:  # noqa: BLE001 - the one range list is missing: the check fails, it never passes on a copy
        res['english'] = (False, f'CJK_RANGES not importable ({type(exc).__name__})')
    else:
        cj = [(t, ch) for t in (lay.get('texts') or []) for ch in t if is_cjk(ch)]
        res['english'] = verdict([f'U+{ord(ch):04X} in {one_line(t, 60)!r}' for t, ch in cj[:3]])

    bad = []
    if lay.get('sec_hidden'):
        bad.append('section#s-gauge is hidden')
    for r in live_recs:
        if r.get('hidden'):
            bad.append(f"gauge hidden: {one_line(r.get('title'), 60)!r}")
    ymax = 64
    if geom and png is not None:
        for _, _, r in pairs:
            if r is not None:
                for k in ('svg', 'pctr', 'titr'):
                    if r.get(k):
                        ymax = max(ymax, int(math.ceil(r[k][3])) + 2)
        png.decode_to(ymax)
        if png.distinct() < 16:
            bad.append('PNG is blank (< 16 distinct colours)')
    res['visible'] = verdict(bad)

    if geom:
        W, H = lay.get('w') or VIEW_W, lay.get('h') or VIEW_H
        bad = []
        for r in mem_recs:
            rc = r.get('rect')
            if not rc or rc[0] < -0.5 or rc[1] < -0.5 or rc[2] > W + 0.5 or rc[3] > H + 0.5:
                bad.append(f"gauge {one_line(r.get('title'), 50)!r} rect {rc} outside [0,{W}]x[0,{H}]")
        res['inframe'] = verdict(bad)

        bad, n_cpu, n_gpu, n_mem, n_wrap = [], 0, 0, 0, 0
        for r in live_recs:  # every gauge title: CPU, busy GPU and memory (C-TITLEFIT)
            t = one_line(r.get('title'), 50)
            tr = r.get('titr')
            memg = is_mem(r)
            if memg and 'g-memg' not in (r.get('cls') or []):
                bad.append(f'{t!r}: class g-memg missing')
            if None in (r.get('sw'), r.get('cw'), r.get('sh'), r.get('ch')):
                bad.append(f'{t!r}: title sizes missing')
                continue
            if memg:
                n_mem += 1
            elif r.get('aria') == 'CPU':
                n_cpu += 1
            elif (r.get('aria') or '').startswith('GPU '):
                n_gpu += 1
            if r['sw'] > r['cw'] + 1 or r['sh'] > r['ch'] + 1:
                bad.append(f"{t!r}: title clipped scroll {r['sw']}x{r['sh']} > client {r['cw']}x{r['ch']}")
            if not tr or tr[0] < -0.5 or tr[1] < -0.5 or tr[2] > W + 0.5 or tr[3] > H + 0.5:
                bad.append(f'{t!r}: title rect {tr} outside the frame')
            if not memg and len(r.get('title') or '') >= LONG_TITLE:
                # a long CPU / GPU name wraps onto a second line and shows in full (not a smaller font, not cut)
                lh = r.get('lh')
                if not lh:
                    bad.append(f'{t!r}: line height missing')
                elif r['ch'] + 1 < 2 * lh:
                    bad.append(f"{t!r}: long title not wrapped, client height {r['ch']} < 2 x line height {lh}")
                elif not full_title(r.get('title') or '', r.get('tattr') or ''):
                    bad.append(f"{t!r}: title text differs from its title attribute")
                else:
                    n_wrap += 1
        for kind, n in (('CPU', n_cpu), ('GPU', n_gpu), ('memory', n_mem)):
            if n < 1:
                bad.append(f'no {kind} gauge title measured')
        if n_wrap < 2:
            bad.append(f'only {n_wrap} long CPU / GPU titles wrapped onto a second line (need >= 2)')
        res['titlefit'] = verdict(bad)

        bad, n_arc, fills = [], 0, {'busy': [], 'idle': []}
        for r in live_recs:
            f = parse_rgb(r.get('arc'))
            if f is not None and not is_mem(r):
                for st in fills:
                    if f'g-{st}' in (r.get('cls') or []):
                        fills[st].append(f)
        run = fills['busy'][0] if fills['busy'] else None
        if run is None:
            bad.append('no busy gauge arc to compare the memory arc with')
        for r in mem_recs:
            if 'g-mem' not in (r.get('cls') or []) or r.get('arc') is None:
                continue  # stale / `?` / 0% donuts draw no arc
            n_arc += 1
            f, t = parse_rgb(r.get('arc')), one_line(r.get('title'), 50)
            if f is None or f != run or f == parse_rgb(IDLE_FILL) or any(f == x for x in fills['idle']):
                bad.append(f"{t!r}: memory arc fill {r.get('arc')!r} is not the busy arc fill {RUN_FILL!r}")
        if n_arc < 1:
            bad.append('no memory arc measured')
        res['memarc'] = verdict(bad)
        out(f'GPUMEM-TITLEFIT cpu={n_cpu} gpu={n_gpu} mem={n_mem} wrapped={n_wrap} memarc={n_arc}')

        bad, by_row = [], {}
        for r in live_recs:
            if not r.get('hidden'):
                by_row.setdefault(r.get('row'), []).append(r)
        for label, gs in by_row.items():
            lines_ = []  # visual lines: gauges of the row whose outer rects overlap vertically (D128, D133)
            for i, r in enumerate(gs):
                rc, sv = r.get('rect'), r.get('svg')
                if not rc or not sv:
                    bad.append(f'row {label} gauge {i} rect or svg missing')
                    continue
                line = next((ln for ln in lines_ if any(rc[1] < o[1][3] and rc[3] > o[1][1] for o in ln)), None)
                if line is None:
                    lines_.append([(i, rc, sv)])
                else:
                    line.append((i, rc, sv))
            for ln in lines_:
                y0 = ln[0][2][1]
                for i, _, sv in ln[1:]:
                    if abs(sv[1] - y0) > 1.0:
                        bad.append(f'row {label} gauge {i} svg top {sv[1]:g} != {y0:g}')
        res['aligned'] = verdict(bad)

        res['panels'] = (True, '') if SIM_TASK in (lay.get('body') or '') else (False, f'body lacks {SIM_TASK}')

        if png is None:
            res['pixels'] = (False, 'no PNG')
        else:
            bad = []
            try:
                for m, e, r in pairs:
                    if r is None:
                        continue
                    p = exp_pct(e['used'], e['total']) if reading(e) else None
                    for pr in px_gauge(png, r, p):
                        bad.append(f"{m['machine']} {e.get('id')}: {pr}")
            except PngError as exc:
                bad.append(str(exc))
            res['pixels'] = verdict(bad)

    stale = [m['machine'] for m in machines if m.get('stale')] + [mach_of(r.get('row')) for r in recs
                                                                  if 'g-stale' in (r.get('cls') or [])]
    res['stale'] = (False, f'stale during shots shot_s={shot_s:.1f}') if stale else (True, '')
    return res


def check_changed(frozen, after_machines):
    """frozen {machine: last_sample} against the after-session /api/state header (decision 7)."""
    now = {m.get('machine'): m.get('last_sample') for m in after_machines}
    bad = [k for k, v in frozen.items() if now.get(k) != v]
    return (False, 'state changed during shots') if bad else (True, '')


# --------------------------------------------------------------------------------------------- page records

def gauges_mod():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import test_harness_monitor_gauges as G
    return G


def lay_from_tree(tree):
    """node-rendered #gauges tree (the gauges test's DOM stub dump) -> layout dict without geometry."""
    G = gauges_mod()
    recs, rows, texts = [], [], []
    for n in G._walk(tree):
        if n.get('text'):
            texts.append(n['text'])
        for k in ('title', 'aria-label', 'alt'):
            v = (n.get('attrs') or {}).get(k)
            if v:
                texts.append(v)
    for row in (n for n in G._walk(tree) if 'g-row' in G._tok(n)):
        label, lines = '', []
        for k in row['kids']:
            if 'g-label' in G._tok(k):
                label = G._text(k)
            elif 'gauge' in G._tok(k):
                part = lambda c, k=k: G._part(k, c)  # noqa: E731
                pt, ti, su = part('g-pct'), part('g-title'), part('g-sub')
                svg = next((x for x in G._walk(k) if x.get('tag') == 'svg'), None)
                recs.append({'row': None, 'cls': G._tok(k), 'pct': G._text(pt) if pt else None,
                             'title': G._text(ti) if ti else None,
                             'tattr': (ti.get('attrs') or {}).get('title') if ti else None,
                             'sub': G._text(su) if su else None,
                             'aria': (svg.get('attrs') or {}).get('aria-label') if svg else None})
            else:
                lines.append(G._text(k))
        for r in recs:
            if r['row'] is None:
                r['row'] = label
        rows.append({'row': label, 'lines': lines})
    return {'w': VIEW_W, 'h': VIEW_H, 'dpr': 1, 'sec_hidden': False, 'gauges': recs, 'rows': rows, 'texts': texts,
            'body': ''}


LAYOUT_JS = r"""(function(){
function rc(e){if(!e)return null;var r=e.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom];}
function hid(e){for(var n=e;n&&n.nodeType===1;n=n.parentElement){if(n.hasAttribute('hidden'))return true;
 if(getComputedStyle(n).display==='none')return true;}return false;}
function tx(e){return e?e.textContent:null;}
var sec=document.getElementById('s-gauge');
var gs=[].slice.call(document.querySelectorAll('#gauges .gauge')).map(function(e){
 var row=e.closest('.g-row'),lab=row?row.querySelector('.g-label'):null,svg=e.querySelector('svg'),
 pt=e.querySelector('.g-pct'),ti=e.querySelector('.g-title'),su=e.querySelector('.g-sub'),
 ring=e.querySelector('.g-ring'),arc=e.querySelector('.g-arc'),lh=null;
 if(ti){var pr=ti.cloneNode(false);pr.textContent='x';ti.parentNode.insertBefore(pr,ti.nextSibling);lh=pr.clientHeight;
  ti.parentNode.removeChild(pr);}
 return {row:tx(lab),cls:[].slice.call(e.classList),pct:tx(pt),title:tx(ti),tattr:ti?ti.getAttribute('title'):null,
  sub:tx(su),aria:svg?svg.getAttribute('aria-label'):null,hidden:hid(e),rect:rc(e),svg:rc(svg),pctr:rc(pt),titr:rc(ti),
  sw:ti?ti.scrollWidth:null,cw:ti?ti.clientWidth:null,sh:ti?ti.scrollHeight:null,ch:ti?ti.clientHeight:null,lh:lh,
  ring:ring?getComputedStyle(ring).fill:null,arc:arc?getComputedStyle(arc).fill:null};});
var rows=[].slice.call(document.querySelectorAll('#gauges .g-row')).map(function(r){
 return {row:tx(r.querySelector('.g-label')),lines:[].slice.call(r.children).filter(function(c){
  return !c.classList.contains('gauge')&&!c.classList.contains('g-label');}).map(function(c){return c.textContent;})};});
var texts=[document.title],tw=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT),n;
while((n=tw.nextNode())){var p=n.parentElement;if(p&&/^(SCRIPT|STYLE|NOSCRIPT)$/.test(p.tagName))continue;
 var t=n.nodeValue.trim();if(t)texts.push(t);}
[].slice.call(document.querySelectorAll('[title],[aria-label],[alt]')).forEach(function(e){
 ['title','aria-label','alt'].forEach(function(a){var v=e.getAttribute(a);if(v)texts.push(v);});});
return JSON.stringify({w:innerWidth,h:innerHeight,dpr:devicePixelRatio,sec_hidden:sec?hid(sec):true,gauges:gs,rows:rows,
 texts:texts,body:document.body.innerText});
})()"""


def core(lay):
    """the part of a layout that must not change between the two reads (page clocks in other texts may tick)."""
    return json.dumps({k: lay.get(k) for k in ('w', 'h', 'dpr', 'sec_hidden', 'gauges', 'rows')}, sort_keys=True)


# --------------------------------------------------------------------------------------------- CDP session

class ShotErr(Exception):
    pass


class WS:
    """Minimal stdlib websocket client for the Chrome DevTools protocol (masked text frames, no Origin header)."""

    def __init__(self, url, timeout=30.0):
        hp, path = url[5:].split('/', 1)
        host, port = hp.split(':')
        # Chrome DevTools only speaks cleartext ws://; it is never sent off this machine.
        if host not in ('127.0.0.1', 'localhost', '::1'):
            raise ShotErr(f'refusing cleartext websocket to non-loopback host {host!r}')
        self.k = socket.create_connection((host, int(port)), timeout=timeout)
        self.k.settimeout(timeout)
        self.b = bytearray()
        self.n = 0
        hs_nonce = base64.b64encode(os.urandom(16)).decode()
        self.k.sendall((f'GET /{path} HTTP/1.1\r\nHost: {hp}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                        f'Sec-WebSocket-Key: {hs_nonce}\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
        while b'\r\n\r\n' not in self.b:
            c = self.k.recv(4096)
            if not c:
                raise EOFError('websocket closed in handshake')
            self.b += c
        if bytes(self.b[:12]) != b'HTTP/1.1 101':
            raise ShotErr(f'websocket handshake refused: {bytes(self.b[:60])!r}')
        del self.b[:self.b.index(b'\r\n\r\n') + 4]

    def rd(self, n):
        while len(self.b) < n:
            c = self.k.recv(1 << 20)
            if not c:
                raise EOFError('websocket closed')
            self.b += c
        d = bytes(self.b[:n])
        del self.b[:n]
        return d

    def call(self, method, params=None):
        self.n += 1
        pl = json.dumps({'id': self.n, 'method': method, 'params': params or {}}).encode()
        mask, n = os.urandom(4), len(pl)
        if n < 126:
            hd = bytes([0x81, 0x80 | n])
        elif n < 65536:
            hd = bytes([0x81, 0xFE]) + struct.pack('>H', n)
        else:
            hd = bytes([0x81, 0xFF]) + struct.pack('>Q', n)
        self.k.sendall(hd + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(pl)))
        while True:
            msg = b''
            while True:
                b0, b1 = self.rd(2)
                ln = b1 & 0x7F
                ln = struct.unpack('>H', self.rd(2))[0] if ln == 126 else (struct.unpack('>Q', self.rd(8))[0]
                                                                          if ln == 127 else ln)
                msg += self.rd(ln)
                if b0 & 0x80:
                    break
            if (b0 & 0x0F) not in (1, 2):
                continue  # control frame: ignore
            r = json.loads(msg)
            if r.get('id') == self.n:
                if 'error' in r:
                    raise ShotErr(f'{method}: {one_line(r["error"], 120)}')
                return r.get('result', r)

    def close(self):
        try:
            self.k.close()
        except OSError:
            pass


def load_shot():
    if not SHOT_PY.is_file():
        return None
    try:
        spec = importlib.util.spec_from_file_location('lch_shot', str(SHOT_PY))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # defines helpers only; main() is never run
        return mod
    except Exception:  # noqa: BLE001
        return None


def shot_env(L):
    """-> the shot.py module, or None after printing GPUMEM-ENV-MISSING (the caller exits 3 before any launch)."""
    sh = load_shot()
    if sh is None or not isinstance(sh._load_seed(), dict):
        out(f'GPUMEM-ENV-MISSING {L} shot seed missing')
        return None
    if not os.path.isfile(sh.BROWSERS['chrome']):
        out(f'GPUMEM-ENV-MISSING {L} chrome not found')
        return None
    return sh


def shot_session(sh, url, limit=SESSION_LIMIT_S):
    """One seeded headless-Chrome session: viewport override, readiness poll, layout, PNG, layout again, HTML.
    -> dict(l1, l2, png, html). Only this session's browser tree is killed; the seed is saved back."""
    t_end = time.time() + limit

    def tick():
        if time.time() > t_end:
            raise ShotErr(f'session limit {int(limit)} s')
    seed = sh._load_seed()
    os.makedirs(sh.PROFILE_ROOT, exist_ok=True)
    prof = os.path.join(sh.PROFILE_ROOT, 'lch_mem_%d_%d' % (os.getpid(), time.time_ns()))
    os.makedirs(prof)
    with open(os.path.join(prof, 'Local State'), 'w', encoding='utf-8') as f:  # seeded BEFORE the first launch
        json.dump({'password_manager': seed}, f)
    ch = ws = None
    try:
        flags = ['--headless=new', '--disable-gpu', '--no-sandbox', '--no-first-run', '--no-default-browser-check',
                 '--user-data-dir=' + prof, f'--window-size={VIEW_W},{VIEW_H}', '--remote-debugging-port=0']
        ch = spawn([sh.BROWSERS['chrome']] + flags + [url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dport = None
        for _ in range(80):
            tick()
            time.sleep(0.25)
            if ch.poll() is not None:
                raise ShotErr(f'browser exited rc={ch.returncode}')
            try:
                dport = int(open(os.path.join(prof, 'DevToolsActivePort')).read().split()[0])
                break
            except (OSError, ValueError, IndexError):
                pass
        if dport is None:
            raise ShotErr('no DevToolsActivePort')
        tg = None
        for _ in range(80):
            tick()
            try:
                tl = json.loads(http_get(f'http://127.0.0.1:{dport}/json/list', 10))
                tg = next((t for t in tl if t.get('type') == 'page' and t.get('webSocketDebuggerUrl')), None)
            except (OSError, ValueError):
                tg = None
            if tg:
                break
            time.sleep(0.25)
        if tg is None:
            raise ShotErr('no page target')
        ws = WS(tg['webSocketDebuggerUrl'])
        ws.call('Emulation.setDeviceMetricsOverride',
                {'width': VIEW_W, 'height': VIEW_H, 'deviceScaleFactor': 1, 'mobile': False})

        def ev(expr):
            r = ws.call('Runtime.evaluate', {'expression': expr, 'returnByValue': True, 'awaitPromise': True})
            if r.get('exceptionDetails'):
                raise ShotErr(f'page script: {one_line(r["exceptionDetails"], 160)}')
            return (r.get('result') or {}).get('value')
        n = 0
        for _ in range(120):
            tick()
            n = ev("document.querySelectorAll('#gauges .gauge').length") or 0
            if n:
                break
            time.sleep(0.25)
        if not n:
            raise ShotErr('gauges not rendered')
        ev('document.fonts.ready.then(function(){return 1;})')
        l1 = json.loads(ev(LAYOUT_JS))
        png = base64.b64decode(ws.call('Page.captureScreenshot', {'format': 'png'})['data'])
        l2 = json.loads(ev(LAYOUT_JS))
        html = ev('document.documentElement.outerHTML') or ''
        return {'l1': l1, 'l2': l2, 'png': png, 'html': html}
    except (OSError, ValueError, KeyError, EOFError, TypeError) as exc:
        raise ShotErr(f'session {type(exc).__name__}: {one_line(exc, 160)}')
    finally:
        if ws is not None:
            ws.close()
        kill_tree(ch)
        time.sleep(1)
        sh._save_seed_from(prof)
        shutil.rmtree(prof, ignore_errors=True)


def state_machines(st):
    return [m for m in (((st or {}).get('header') or {}).get('machines') or []) if isinstance(m, dict)]


def counts(machines):
    live = [m for m in machines if not skip_machine(m)]
    ents = [e for m in live for e in (m.get('gpu_mem') or []) if isinstance(e, dict)]
    rd = sum(1 for e in ents if reading(e))
    sw = sum(1 for m in live for g in (m.get('gpus') or []) if g.get('kind') == 'software')
    return rd, len(ents) - rd, sw


def shot_leg(sh, L, D, port, st1, t_freeze):
    """The C-MEMSHOT leg over the served state `st1` (the frozen /api/state): -> True when every check is ok."""
    D = Path(D)
    machines = state_machines(st1)
    frozen = {m.get('machine'): m.get('last_sample') for m in machines}
    try:
        sess = shot_session(sh, f'http://127.0.0.1:{port}/')
    except ShotErr as exc:
        out(f'GPUMEM-SHOT {L} FAIL {exc}')
        return False
    try:
        after = state_machines(json.loads(http_get(f'http://127.0.0.1:{port}/api/state', 10)))
    except (OSError, ValueError):
        out(f'GPUMEM-SHOT {L} FAIL state unreadable after shots')
        return False
    shot_s = time.time() - t_freeze  # freeze -> after-GET: the number RA-29 bounds below 3 * interval_s
    png_path, lay_path, html_path = (D / f'shot-{L}.png', D / f'shot-{L}.layout.json', D / f'shot-{L}.html')
    png_path.write_bytes(sess['png'])
    lay_path.write_text(json.dumps(sess['l1'], indent=1), encoding='utf-8')
    html_path.write_text(sess['html'], encoding='utf-8')
    lay = sess['l1']
    if core(lay) != core(sess['l2']):
        out(f'GPUMEM-SHOT {L} FAIL render changed during shot')
        return False
    try:
        png = Png(sess['png'])
    except PngError as exc:
        out(f'GPUMEM-SHOT {L} FAIL {exc}')
        return False
    want = (jsr(lay['w'] * lay['dpr']), jsr(lay['h'] * lay['dpr']))
    if (png.w, png.h) != (VIEW_W, VIEW_H) or (png.w, png.h) != want:
        out(f"GPUMEM-SHOT {L} FAIL png size {png.w}x{png.h} vs layout {want[0]}x{want[1]} (need {VIEW_W}x{VIEW_H})")
        return False
    out(f'GPUMEM-SHOT-PNG {L} path={png_path.as_posix()} bytes={len(sess["png"])} size={VIEW_W}x{VIEW_H}')
    pairs, _ = pair_up(lay['gauges'], [m for m in machines if not skip_machine(m)])
    for m, e, r in pairs:
        if r is not None:
            out(f"GPUMEM-SHOT-GAUGE {L} machine={m['machine']} title={one_line(r.get('title'), 120)} "
                f"pct={r.get('pct')} sub={one_line(r.get('sub'), 120)}")
    res = run_checks(lay, machines, png, True, shot_s)
    res['changed'] = check_changed(frozen, after)
    first = None
    for name in CHECK_ORDER + ('changed',):
        ok, why = res[name]
        out(f'GPUMEM-SHOT-CHECK {L} {name} ok' if ok else f'GPUMEM-SHOT-CHECK {L} {name} FAIL {why}')
        if not ok and first is None:
            first = why if name in ('stale', 'changed') else f'{name} {why}'
    if first is not None:
        out(f'GPUMEM-SHOT {L} FAIL {first}')
        return False
    rd, rs, sw = counts(machines)
    updated = max([v for v in frozen.values() if v] or [''])
    out(f'GPUMEM-SHOT {L} ok png={png_path.as_posix()} layout={lay_path.as_posix()} updated={updated} '
        f'reading={rd} reason={rs} sw={sw} shot_s={shot_s:.1f}')
    return True


# --------------------------------------------------------------------------------------------- serving

def start_server(D, sim, port):
    (Path(D) / 'out').mkdir(parents=True, exist_ok=True)
    cmd = ([sys.executable, str(SERVER)] + sim.args() + ['--host', '127.0.0.1', '--port', str(port), '--out',
                                                         str(Path(D) / 'out'), '--interval', '5', '--max-hours', '0.25'])
    return spawn(cmd, cwd=str(REPO), stdout=open(Path(D) / 'server.log', 'wb'), stderr=subprocess.STDOUT)


def wait_state(port, server):
    """Poll /api/state (<= 60 polls) until the gpu machine carries gpu_mem and gpu_mem_reason. -> (state, why)."""
    why = 'state not ready'
    for _ in range(60):
        if server.poll() is not None:
            return None, f'server exited rc={server.returncode}'
        try:
            st = json.loads(http_get(f'http://127.0.0.1:{port}/api/state', 5))
            g = next((m for m in state_machines(st) if m.get('machine') == 'gpu'), None)
            if g is not None and 'gpu_mem' in g and 'gpu_mem_reason' in g:
                return st, ''
            why = 'header.machines.gpu lacks gpu_mem / gpu_mem_reason' if g is not None else 'no gpu machine in header'
        except (OSError, ValueError):
            pass
        time.sleep(1)
    return None, why


def sim_module():
    spec = importlib.util.spec_from_file_location('lch_harness_sim', str(HERE / 'harness_sim.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------- run

def finish(L, fails):
    if fails:
        out(f'GPUMEM-VERDICT {L} FAIL {"; ".join(fails[:3])}')
        return 1
    out(f'GPUMEM-VERDICT {L} ok')
    return 0


def cmd_run(a):
    L = a.label
    if not shutil.which('node'):
        out(f'GPUMEM-ENV-MISSING {L} node not on PATH')
        return 3
    sh = None
    if a.shot:
        sh = shot_env(L)
        if sh is None:
            return 3
    D = Path(a.out_dir).resolve()
    for sub in ('artifacts', 'sim', 'out', 'node'):
        shutil.rmtree(D / sub, ignore_errors=True)
    (D / 'artifacts').mkdir(parents=True, exist_ok=True)
    hoplog, mlf = D / 'hop.log', D / 'artifacts' / 'machine-liveness.json'
    hoplog.write_text('', encoding='utf-8')
    py = Path(sys.executable).as_posix()
    env = dict(os.environ)
    env['LAIATH_GPU_EXEC'] = (f'{shlex.quote(py)} {shlex.quote(SELF.as_posix())} hop --log '
                              f'{shlex.quote(hoplog.as_posix())} --exec {shlex.quote(a.wrapper)} --')
    env['LAIATH_DBG_AUTOINSTALL'] = '0'
    fails = []
    watcher = server = None
    try:
        watcher = spawn([sys.executable, str(VSTATUS), 'machine-watch', '--out', str(mlf), '--interval', '20',
                         '--until-pid', str(os.getpid())], cwd=str(REPO), env=env,
                        stdout=open(D / 'machine-watch.log', 'wb'), stderr=subprocess.STDOUT)
        frozen, why, deadline = None, '', time.time() + a.max_s
        while time.time() < deadline:
            f = read_json(mlf)
            if gate_met(f):
                frozen = f
                break
            if watcher.poll() is not None:
                why = f'machine-watch exited rc={watcher.returncode}'
                break
            time.sleep(1)
        kill_tree(watcher)  # stop at the write that met the gate: one frozen sample for PNG and layout
        if frozen is None:
            g = (read_json(mlf) or {}).get('machines', {}).get('gpu') or {}
            fails.append(why or f"no gpu entry with gpu_mem or a reason within {a.max_s:g} s "
                                f"(reachable={g.get('reachable')} reason={one_line(g.get('gpu_reason') or g.get('host_reason'), 80)})")
            return finish(L, fails)
        frozen = read_json(mlf) if gate_met(read_json(mlf)) else frozen
        t_freeze = time.time()
        age = t_freeze - parse_iso(frozen['updated'])
        out(f"GPUMEM-FROZEN {L} updated={frozen['updated']} age_s={age:.1f}")
        sim = sim_module().build_scenario('S4', D / 'sim')
        sim.art.mkdir(parents=True, exist_ok=True)
        (sim.art / 'machine-liveness.json').write_text(json.dumps(frozen), encoding='utf-8')
        port = free_port()
        if port in BAD_PORTS:
            out(f'GPUMEM-PORT {L} FAIL {port}')
            fails.append(f'port {port} reserved')
            return finish(L, fails)
        server = start_server(D, sim, port)
        st1, why = wait_state(port, server)
        if st1 is None:
            out(f'GPUMEM-SERVE {L} FAIL {why}')
            fails.append(f'serve: {why}')
            return finish(L, fails)
        out(f'GPUMEM-SERVE {L} port={port} state=ok')
        machines = state_machines(st1)
        gm = next(m for m in machines if m.get('machine') == 'gpu')
        entries = [e for e in (gm.get('gpu_mem') or []) if isinstance(e, dict)]
        if not entries:
            out(f"GPUMEM {L} entries=0 gpu_mem_reason={one_line(gm.get('gpu_mem_reason'), 200)}")
        for e in entries:
            out(f"GPUMEM {L} id={e.get('id')} pci={e.get('pci')} name={e.get('name')} class={e.get('class')} "
                f"pool={e.get('pool')} "
                f"used={e.get('used')} total={e.get('total')} reason={one_line(e.get('reason'), 300)}")
        fails += entries_verdict(entries, gm.get('gpu_mem_reason'))
        try:
            tree = gauges_mod()._render(D / 'node', st1)
            lay = lay_from_tree(tree)
            for r in lay['gauges']:
                if is_mem(r):
                    out(f"GPUMEM-PAGE {L} title={one_line(r.get('title'), 160)} pct={r.get('pct')} "
                        f"sub={one_line(r.get('sub'), 200)}")
            for name, (ok, w) in run_checks(lay, machines, None, False).items():
                if not ok:
                    out(f'GPUMEM-PAGE-CHECK {L} {name} FAIL {w}')
                    fails.append(f'page {name}: {w}')
        except Exception as exc:  # noqa: BLE001 - a render failure is a FAIL line, never a traceback
            out(f'GPUMEM-PAGE-CHECK {L} render FAIL {type(exc).__name__}: {one_line(exc, 200)}')
            fails.append(f'page render: {one_line(exc, 100)}')
        if not readonly_report(L, hoplog):
            fails.append('read-only forwarded commands')
        if a.expect_pci or a.expect_class or a.expect_pool or a.expect_reason or a.expect_total is not None:
            ok, w = expect_check(entries, a)
            out(f'GPUMEM-EXPECT {L} ok' if ok else f'GPUMEM-EXPECT {L} FAIL {w}')
            if not ok:
                fails.append(f'expect: {w}')
        if a.shot and not shot_leg(sh, L, D, port, st1, t_freeze):
            fails.append('shot')
        return finish(L, fails)
    finally:
        kill_tree(server)
        kill_tree(watcher)


# --------------------------------------------------------------------------------------------- synthetic data

def base_file(updated, interval=60.0):
    """Synthetic laiath.machine-liveness/v1: one reading, one entry per reason class, one software row, one
    machine with an empty gpu_mem and a reason. Entries carry `class` / `pool` as C-GPUCLASS reports them; the card3
    name is >= 60 characters so its title wraps in the browser selftest (the `aligned` check bites on it). The local CPU and
    busy GPU names are long too: at the 120 px gauge width their titles wrap onto a second line (C-TITLEFIT)."""
    def ent(os_, gpus, mem, reason, cpu, st, cpu_name):
        return dict(last_sample=updated, reachable=True, target=None, uptime_s=1000.0, cpu_busy_pct=cpu, cpu_state=st,
                    load1=0.1, gpus=gpus, gpu_reason='', npus=[], os=os_, via=None, host_reason='', dut=None,
                    dut_reason='', cpu_name=cpu_name, gpu_mem=mem, gpu_mem_reason=reason)

    def row(i, name, state, pct, kind='gpu'):
        return dict(id=i, state=state, busy_pct=pct, name=name, kind=kind, card=None, pci=None, dut=False)

    def me(i, name, cls, pool, pci, used, total, reason='ok'):
        return dict(id=i, name=name, **{'class': cls}, pool=pool, pci=pci, used=used, total=total, reason=reason)
    local = ent('windows', [row('luid_0_1_phys_0', 'Intel(R) Arc(TM) A770 Graphics Test Long Name', 'busy', 55.0),
                            row('luid_0_2_phys_0', 'Test Basic Render Driver', 'idle', 0.0, 'software')],
                [me('luid_0_1_phys_0', 'Test Arc A770', 'discrete', 'dedicated', None, 4 * GIB, 16 * GIB),
                 me('luid_0_3_phys_0', 'Test Xe iGPU', 'integrated', 'shared', None, 10 * GIB, 30 * GIB)], 'ok', 12.0,
                'busy',
                'Intel(R) Core(TM) i7-10700 CPU @ 2.90GHz Test Long Name')
    gpu = ent('linux', [row('card0', 'Test Xe card0', 'busy', 40.0)],
              [me('card0', 'card0 e20b', 'discrete', 'dedicated', '0000:03:00.0', 12 * GIB, 16 * GIB),
               me('card1', 'card1 e20c', 'discrete', 'dedicated', '0000:04:00.0', None, 34242297856,
                  'no permission: Sysman reports no device memory use (free == size) to this process '
                  '(CapEff=0x0, no CAP_PERFMON / CAP_SYS_ADMIN)'),
               me('card2', None, 'unknown', 'unknown', '0000:05:00.0', None, None,
                  'counter not readable: Sysman reports only the system memory pool (loc=system) for this GPU'),
               me('card3', 'card3 e20d Test Intel Arc Pro Workstation Graphics Adapter 24GB Edition', 'discrete',
                  'dedicated', '0000:06:00.0', 1 * GIB, None,
                  'total unknown: Sysman reports size 0')], 'ok', 30.0, 'busy', 'Test CPU B')
    third = ent('linux', [], [], 'counter not readable: no Intel GPU card', 3.0, 'idle', 'Test CPU C')
    return {'schema': 'laiath.machine-liveness/v1', 'updated': updated, 'writer_pid': os.getpid(),
            'interval_s': interval, 'machines': {'local': local, 'gpu': gpu, 'ptl': third}}


def header_machines(f):
    return [dict(m, machine=name, stale=False, age_s=1.0) for name, m in f['machines'].items()]


def pos_machines(used, total, idx=0):
    f = base_file(iso(time.time()))
    f['machines']['local']['gpu_mem'][idx]['used'] = used
    f['machines']['local']['gpu_mem'][idx]['total'] = total
    return header_machines(f)


def synth_layout(machines):
    """The page model: what renderGauges draws for these served machines, with fixed geometry."""
    gauges, rows = [], []
    for mi, m in enumerate(machines):
        name = m['machine']
        label = name + (f" ({m['os']})" if m.get('os') else '')
        top, col, stale, lines = 300 + 200 * mi, [0], bool(m.get('stale')), []

        def add(cls, pct, title, sub, aria, wide=False, p=None, unknown=False):
            gl, gw = 200 + col[0] * 190, (176 if wide else 120)
            lh, nl = 15, (2 if wide else -(-len(title) // 17))  # the title wraps: ~17 chars per line at 120 px, 12 px bold
            ch = 30 if wide else lh * max(1, nl)
            col[0] += 1
            sl = gl + (gw - 88) // 2
            cx, cy = sl + 44, top + 48
            if stale:
                cls, pct, sub = ['gauge', 'g-stale'] + (['g-memg'] if wide else []), 'stale', f'stale {MID} last 5m 0s ago'
                ring, arc = 'rgb(42, 49, 59)', None
            elif unknown:
                ring, arc = None, None
            else:
                busy = 'g-busy' in cls or 'g-mem' in cls  # the page: .g-busy .g-arc / .g-mem .g-arc run colour, else idle
                ring, arc = 'rgb(34, 43, 54)', ((RUN_FILL if busy else IDLE_FILL) if p else None)
            gauges.append({'row': label, 'cls': cls, 'pct': pct, 'title': title, 'tattr': title, 'sub': sub,
                           'aria': aria, 'hidden': False, 'rect': [gl, top, gl + gw, top + 150],
                           'svg': [sl, top + 4, sl + 88, top + 92], 'pctr': [cx - 14, cy - 9, cx + 14, cy + 9],
                           'titr': [gl, top + 96, gl + gw, top + 96 + ch], 'sw': gw, 'cw': gw, 'sh': ch, 'ch': ch,
                           'lh': lh, 'ring': ring, 'arc': arc})
        cpu, st = m.get('cpu_busy_pct'), m.get('cpu_state') or 'unknown'
        pc = max(0, min(100, jsr(cpu)))
        add(['gauge', 'g-' + st], f'{pc}%', f"{name} {MID} {m.get('cpu_name') or 'CPU name unknown'}", st, 'CPU', p=pc)
        gp = m.get('gpus') or []
        for g in gp:
            if g.get('kind') == 'software':
                continue
            nm = g.get('name') or g.get('id')
            bp = max(0, min(100, jsr(g.get('busy_pct') or 0)))
            add(['gauge', 'g-' + (g.get('state') or 'unknown')], f'{bp}%', f'{name} {MID} GPU {nm}',
                g.get('state') or '', f'GPU {nm}', p=bp)
        mem = [e for e in (m.get('gpu_mem') or []) if isinstance(e, dict)]
        for e in mem:
            title = mem_title(m, e)
            if reading(e):
                p = exp_pct(e['used'], e['total'])
                add(['gauge', 'g-mem', 'g-memg'], f'{p}%', title, f"{gib_text(e['used'])} / {gib_text(e['total'])} GiB",
                    title, wide=True, p=p)
            else:
                rs, u, t = e.get('reason') or '', e.get('used'), e.get('total')
                if rs.startswith('total unknown:') and isinstance(u, int):
                    sub = f'used {gib_text(u)} GiB / total unknown ({rs})'
                else:
                    sub = f'unknown ({rs})' + (f' {MID} {gib_text(t)} GiB total' if isinstance(t, int) else '')
                add(['gauge', 'g-unknown', 'g-memg'], '?', title, sub, title, wide=True, unknown=True)
        if gp and all(g.get('kind') == 'software' for g in gp):
            lines.append('GPU n/a (software adapter only)')
        elif not gp:
            lines.append('GPU n/a')
        if not mem:
            if 'gpu_mem_reason' not in m:
                lines.append('GPU memory unknown (sampler does not report GPU memory)')
            elif m['gpu_mem_reason'] and m['gpu_mem_reason'] != 'ok':
                lines.append(f"GPU memory unknown ({m['gpu_mem_reason']})")
        rows.append({'row': label, 'lines': lines})
    return {'w': VIEW_W, 'h': VIEW_H, 'dpr': 1, 'sec_hidden': False, 'gauges': gauges, 'rows': rows, 'texts': [],
            'body': ''}


def finalize(lay):
    t = ['Machines']
    for r in lay['rows']:
        t.append(r['row'])
        t += r['lines']
    for g in lay['gauges']:
        t += [g.get('row'), g.get('pct'), g.get('title'), g.get('tattr'), g.get('sub'), g.get('aria')]
    lay['texts'] = [x for x in t if x]
    lay['body'] = '\n'.join(lay['texts']) + '\n' + SIM_TASK


BG, RING, ARC, HOLE, DIM, INK = (13, 17, 23), (34, 43, 54), (232, 163, 23), (22, 27, 34), (135, 147, 161), (230, 237, 243)


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rows = [bytearray(bytes(BG) * w) for _ in range(h)]
        for x in range(w):  # a gradient strip: a real page holds many colours, the blank-PNG rule needs them
            self.put(x, 0, (x % 256, 90, 90 + (x // 256) * 7))

    def put(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.rows[y][x * 3:x * 3 + 3] = bytes(c)

    def fill(self, l, t, r, b, c):
        l, r = max(0, int(l)), min(self.w, int(r))
        for y in range(max(0, int(t)), min(self.h, int(b))):
            self.rows[y][l * 3:r * 3] = bytes(c) * max(0, r - l)


def draw_gauge(cv, r, p, unknown=False):
    l, t, rr, b = r['svg']
    cx, cy = l + 44, t + 44
    for y in range(t, b):
        for x in range(l, rr):
            dx, dy = x + 0.5 - cx, y + 0.5 - cy
            d = math.hypot(dx, dy)
            frac = (math.atan2(dy, dx) + math.pi / 2) % (2 * math.pi)
            if d <= 26:
                c = HOLE
            elif unknown:
                c = DIM if (39 <= d <= 41 and (frac * 40) % 7 < 4) else BG
            elif d <= 40:
                c = ARC if (p and frac / (2 * math.pi) < p / 100.0) else RING
            else:
                continue
            cv.put(x, y, c)
    px = r['pctr']
    cv.fill(cx - 8, cy - 5, cx + 8, cy + 5, INK)
    tl = r['titr']
    cv.fill(tl[0] + 8, tl[1] + 10, tl[2] - 8, tl[1] + 14, INK)


def render_png(lay, mut=None):
    cv = Canvas(VIEW_W, VIEW_H)
    for r in lay['gauges']:
        m = re.fullmatch(r'(\d+)%', r.get('pct') or '')
        draw_gauge(cv, r, int(m.group(1)) if m else None, 'g-unknown' in r['cls'])
    if mut:
        mut(cv, lay)
    return encode_png(VIEW_W, VIEW_H, cv.rows)


_BASE_PNG = {}


def make_fixture(png_key, machines_fn, mach_mut=None, lay_mut=None, png_mut=None, after_mut=None, post=None):
    """-> (layout, served machines, after-GET machines, PNG bytes). The PNG is drawn from the page model of the
    UNMUTATED machines, so a fixture changes only what its own check reads."""
    base = machines_fn()
    if png_mut is not None:
        png = render_png(synth_layout(base), png_mut)
    else:
        if png_key not in _BASE_PNG:
            _BASE_PNG[png_key] = render_png(synth_layout(base))
        png = _BASE_PNG[png_key]
    machines = machines_fn()
    if mach_mut:
        mach_mut(machines)
    lay = synth_layout(machines)
    if lay_mut:
        lay_mut(lay)
    finalize(lay)
    if post:
        post(lay)
    after = copy.deepcopy(machines)
    if after_mut:
        after_mut(after)
    return lay, machines, after, png


def eval_fixture(fx, shot_s=5.0):
    lay, machines, after, pngb = fx
    frozen = {m['machine']: m.get('last_sample') for m in machines}
    res = run_checks(lay, machines, Png(pngb), True, shot_s)
    res['changed'] = check_changed(frozen, after)
    return res


def _g(lay, title_part, pct=None):
    return next(r for r in lay['gauges'] if title_part in (r.get('title') or '') and (pct is None or r['pct'] == pct))


def neg_fixtures():
    bm = lambda: header_machines(base_file(iso(time.time())))  # noqa: E731

    def cpu(lay):
        return next(r for r in lay['gauges'] if r['aria'] == 'CPU')

    def english(lay):
        # a short-title CPU gauge (ptl): a long one would also fail the titlefit text == title attribute proof
        r = next(r for r in lay['gauges'] if r['aria'] == 'CPU' and r['title'].startswith('ptl'))
        r['tattr'] += ' \u4e2d\u6587'

    def reason0(lay):
        next(r for r in lay['gauges'] if is_mem(r) and r['pct'] == '?')['pct'] = '0%'

    def gib(lay):
        _g(lay, A770)['sub'] = '4.0 / 17.0 GiB'

    def software(lay):
        c = copy.deepcopy(cpu(lay))
        c['cls'], c['title'], c['tattr'], c['aria'] = (['gauge', 'g-busy'], f'local {MID} GPU Test Basic Render Driver',
                                                       f'local {MID} GPU Test Basic Render Driver',
                                                       'GPU Test Basic Render Driver')
        lay['gauges'].insert(2, c)

    def luid(lay):  # a memory donut titled by its LUID (the title check still covers memory gauges)
        r = _g(lay, A770)
        t = f'local {MID} luid_0_1_phys_0 {MID} dedicated memory'
        r['title'] = r['tattr'] = r['aria'] = t

    def nopct(lay):
        _g(lay, A770)['pct'] = ''

    def hidden(lay):
        lay['sec_hidden'] = True

    def px_single(cv, lay):
        r = _g(lay, 'card0 e20b', '75%')
        cv.fill(r['svg'][0], r['svg'][1], r['svg'][2], r['svg'][3], RING)

    def px_arc75(cv, lay):
        draw_gauge(cv, _g(lay, A770, '25%'), 75)

    def px_unknown(cv, lay):
        draw_gauge(cv, _g(lay, 'card1 e20c', '?'), 40)

    def clipped(lay):
        r = _g(lay, 'card0 e20b', '75%')
        r['sw'] = r['cw'] + 50

    def clipped_busy(lay):  # a busy GPU title (not a memory one) clipped
        r = next(g for g in lay['gauges'] if (g.get('aria') or '').startswith('GPU '))
        r['sw'] = r['cw'] + 50

    def arc_grey(lay):  # a memory donut with a percent whose used arc is the idle fill
        _g(lay, 'card0 e20b', '75%')['arc'] = IDLE_FILL

    def outside(lay):
        r = _g(lay, 'card0 e20b', '75%')
        r['rect'] = [r['rect'][0], 3300, r['rect'][2], 3450]

    def stale_m(ms):
        ms[2]['stale'], ms[2]['age_s'] = True, 300.0

    def changed(ms):
        ms[1]['last_sample'] = '2000-01-01T00:00:00Z'

    def nopanel(lay):
        lay['body'] = lay['body'].replace(SIM_TASK, '')

    def shifted(lay):  # one svg 6 px lower than the others of its visual line
        sv = cpu(lay)['svg']
        cpu(lay)['svg'] = [sv[0], sv[1] + 6, sv[2], sv[3] + 6]

    def integrated_dedicated(ms):  # an integrated entry whose pool and title say dedicated
        next(e for e in ms[1]['gpu_mem'] if e['id'] == 'card0')['class'] = 'integrated'
    N = 'neg'
    A770 = 'Test Arc A770 ' + MID + ' dedicated memory'
    return [
        ('english', 'english', make_fixture(N, bm, lay_mut=english)),
        ('reason', 'reason', make_fixture(N, bm, lay_mut=reason0)),
        ('gib', 'gib', make_fixture(N, bm, lay_mut=gib)),
        ('nosoftware', 'nosoftware', make_fixture(N, bm, lay_mut=software)),
        ('title', 'title', make_fixture(N, bm, lay_mut=luid)),
        ('pct', 'pct', make_fixture(N, bm, lay_mut=nopct)),
        ('visible', 'visible', make_fixture(N, bm, lay_mut=hidden)),
        ('pixels-single-colour', 'pixels', make_fixture(N, bm, png_mut=px_single)),
        ('pixels-arc75-under-25', 'pixels', make_fixture(N, bm, png_mut=px_arc75)),
        ('pixels-arc-on-unknown', 'pixels', make_fixture(N, bm, png_mut=px_unknown)),
        ('titlefit', 'titlefit', make_fixture(N, bm, lay_mut=clipped)),
        ('titlefit-busy', 'titlefit', make_fixture(N, bm, lay_mut=clipped_busy)),
        ('memarc-grey', 'memarc', make_fixture(N, bm, lay_mut=arc_grey)),
        ('inframe', 'inframe', make_fixture(N, bm, lay_mut=outside)),
        ('stale', 'stale', make_fixture(N, bm, mach_mut=stale_m)),
        ('changed', 'changed', make_fixture(N, bm, after_mut=changed)),
        ('panels', 'panels', make_fixture(N, bm, post=nopanel)),
        ('aligned-shift', 'aligned', make_fixture(N, bm, lay_mut=shifted)),
        ('integrated-titled-dedicated', 'pool', make_fixture(N, bm, mach_mut=integrated_dedicated)),
    ]


def busy_luid(ms):
    """The local busy GPU row has no name: its donut title falls back to the adapter id (a luid_ id)."""
    g = ms[0]['gpus'][0]
    g['id'], g['name'] = 'luid_0x0_0xd1e2_phys_0', None


def pos_fixtures():
    return [
        ('42MB-of-34.2GB-shows-0pct', make_fixture('pos1', lambda: pos_machines(42_000_000, 34242297856))),
        ('tie-reading-shows-3pct-0.3GiB', make_fixture('pos2', lambda: pos_machines(268435456, 10 * GIB))),
        ('busy-title-with-luid-is-not-a-memory-donut',
         make_fixture('pos3', lambda: header_machines(base_file(iso(time.time()))), mach_mut=busy_luid)),
        ('soft-limit-105pct-full-arc', make_fixture('pos4', lambda: pos_machines(30 * GIB * 105 // 100, 30 * GIB, 1))),
    ]


# --------------------------------------------------------------------------------------------- selftest

def selftest_file_part():
    """Verdict, expect, gate and read-only code over the synthetic machine-liveness file. -> list of problems."""
    bad = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'machine-liveness.json'
        p.write_text(json.dumps(base_file(iso(time.time()))), encoding='utf-8')
        f = read_json(p)
        if not gate_met(f):
            bad.append('gate not met on the synthetic file')
        pend = copy.deepcopy(f)
        pend['machines']['gpu'].update(reachable=False, gpu_mem=None, gpu_mem_reason='')
        if gate_met(pend):
            bad.append('gate met on a pending gpu entry')
        gm = f['machines']['gpu']
        if entries_verdict(gm['gpu_mem'], gm['gpu_mem_reason']):
            bad.append(f"verdict rejects the synthetic entries: {entries_verdict(gm['gpu_mem'], gm['gpu_mem_reason'])}")
        junk = copy.deepcopy(gm['gpu_mem'])
        junk[0]['reason'] = 'weird: not a class'
        if not entries_verdict(junk, 'ok'):
            bad.append('verdict accepts a reason outside the three classes')
        def ns(**kw):
            return argparse.Namespace(**{'expect_pci': None, 'expect_class': None, 'expect_pool': None,
                                         'expect_reason': None, 'expect_total': None, **kw})
        rows = [(ns(expect_pci='0000:03:00.0', expect_pool='dedicated', expect_reason='ok', expect_total=16 * GIB), True),
                (ns(expect_pci='0000:04:00.0', expect_reason='no permission: '), True),
                (ns(expect_pci='0000:04:00.0', expect_reason='ok'), False),
                (ns(expect_pool='shared'), False),
                (ns(expect_pci='0000:03:00.0', expect_total=1000), False),
                (ns(expect_pci='0000:03:00.0', expect_class='discrete', expect_pool='dedicated'), True),
                (ns(expect_pci='0000:03:00.0', expect_class='integrated'), False),
                (ns(expect_class='integrated'), False)]
        for i, (args, want) in enumerate(rows):
            ok, why = expect_check(gm['gpu_mem'], args)
            if ok != want:
                bad.append(f'expect row {i} gave {ok} ({why}), wanted {want}')
        ok, why = expect_check(f['machines']['local']['gpu_mem'], ns(expect_class='integrated', expect_pool='shared',
                                                                      expect_reason='ok'))
        if not ok:
            bad.append(f'expect by class alone rejects the integrated entry: {why}')
        soft = {'id': 'x', 'reason': 'ok', 'used': 11, 'total': 10}
        if not reading(soft) or entries_verdict([soft], 'ok') or exp_pct(11, 10) != 110:
            bad.append('a used > total entry with reason ok is not a soft-limit reading')
        if reading(dict(soft, total=0)) or reading(dict(soft, used=-1)):
            bad.append('total 0 or used < 0 counted as a reading')
    try:  # DA-66: the one CJK range list is the gpumem test module's, imported, never copied
        got = cjk_ranges()  # also puts the tests dir on sys.path
        import test_harness_monitor_gpumem as T
        want = [(ord(lo) if isinstance(lo, str) else int(lo), ord(hi) if isinstance(hi, str) else int(hi))
                for lo, hi in T.CJK_RANGES]
        if got != want:
            bad.append(f'cjk_ranges() {got} != CJK_RANGES {want}')
    except Exception as exc:  # noqa: BLE001
        bad.append(f'CJK_RANGES not importable ({type(exc).__name__})')
    hp = hop_py()
    if hp is None:
        bad.append('liveness.HOP_PY not importable')
    posix = 'export LAIATH_CAPTURE=1; d=$(mktemp -d) && base64 -d | tar -xz -C "$d" && python3 "$d/proc_snapshot.py" machine'
    got = [classify_arg(posix, hp), classify_arg(f'python3 -c "{hp}"', hp), classify_arg('rm -rf /', hp)]
    if got != ['posix', 'python3', None]:
        bad.append(f'read-only classifier gave {got}')
    return bad


def selftest_tree_part():
    """The node-render converter over one hand-written stub tree (no node needed)."""
    def node(tag, cls='', text='', attrs=None, kids=()):
        return {'tag': tag, 'cls': cls, 'attrs': attrs or {}, 'text': text, 'width': None, 'kids': list(kids)}
    g = node('div', 'gauge g-mem g-memg', kids=[
        node('svg', 'g-pie', attrs={'aria-label': 'A'}, kids=[node('text', 'g-pct', '25%')]),
        node('div', 'g-title', 'T', {'title': 'T'}), node('div', 'g-sub', '4.0 / 16.0 GiB')])
    tree = node('div', '', kids=[node('div', 'g-machines', kids=[node('div', 'g-row', kids=[
        node('span', 'g-label', 'local (windows)'), g, node('div', 'g-none', 'GPU n/a')])])])
    lay = lay_from_tree(tree)
    r = lay['gauges'][0]
    want = {'row': 'local (windows)', 'cls': ['gauge', 'g-mem', 'g-memg'], 'pct': '25%', 'title': 'T', 'tattr': 'T',
            'sub': '4.0 / 16.0 GiB', 'aria': 'A'}
    bad = [] if r == want else [f'tree converter gave {r}']
    if lay['rows'] != [{'row': 'local (windows)', 'lines': ['GPU n/a']}]:
        bad.append(f"tree rows gave {lay['rows']}")
    return bad


def cmd_selftest(a):
    if a.browser:
        return selftest_browser(a)
    t0 = time.time()
    bad = selftest_file_part() + selftest_tree_part()
    base = make_fixture('base', lambda: header_machines(base_file(iso(time.time()))))
    for name, (ok, why) in eval_fixture(base).items():
        if not ok:
            bad.append(f'base fixture fails {name}: {why}')
    if bad:
        out(f'GPUMEM-SELFTEST FAIL {"; ".join(bad[:3])}')
        return 1
    out('GPUMEM-SELFTEST ok')
    neg_bad, neg = 0, neg_fixtures()
    for fid, want, fx in neg:
        failed = sorted(k for k, (ok, _) in eval_fixture(fx).items() if not ok)
        if failed == [want]:
            out(f'GPUMEM-SELFTEST-NEG {fid} ok')
        else:
            neg_bad += 1
            out(f'GPUMEM-SELFTEST-NEG {fid} FAIL failed checks {failed}, wanted [{want!r}]')
    out(f'GPUMEM-SELFTEST-NEG all={len(neg)} ok' if not neg_bad else f'GPUMEM-SELFTEST-NEG FAIL {neg_bad}/{len(neg)}')
    pos_bad, pos = 0, pos_fixtures()
    for fid, fx in pos:
        failed = sorted(k for k, (ok, _) in eval_fixture(fx).items() if not ok)
        if failed:
            pos_bad += 1
            out(f'GPUMEM-SELFTEST-POS {fid} FAIL failed checks {failed}')
        else:
            out(f'GPUMEM-SELFTEST-POS {fid} ok')
    out(f'GPUMEM-SELFTEST-POS all={len(pos)} ok' if not pos_bad else f'GPUMEM-SELFTEST-POS FAIL {pos_bad}/{len(pos)}')
    out(f'GPUMEM-SELFTEST-TIME {time.time() - t0:.1f}s')
    return 1 if (neg_bad or pos_bad) else 0


def selftest_browser(a):
    L = 'selftest'
    sh = shot_env(L)
    if sh is None:
        return 3
    if not a.out_dir:
        print('selftest --browser needs --out-dir', file=sys.stderr)
        return 2
    D = Path(a.out_dir).resolve()
    for sub in ('sim', 'out'):
        shutil.rmtree(D / sub, ignore_errors=True)
    D.mkdir(parents=True, exist_ok=True)
    server = None
    try:
        sim = sim_module().build_scenario('S4', D / 'sim')
        sim.art.mkdir(parents=True, exist_ok=True)
        (sim.art / 'machine-liveness.json').write_text(json.dumps(base_file(iso(time.time()), 60.0)), encoding='utf-8')
        t_freeze = time.time()
        port = free_port()
        if port in BAD_PORTS:
            out(f'GPUMEM-SELFTEST-SHOT FAIL port {port} reserved')
            return 1
        server = start_server(D, sim, port)
        st1, why = wait_state(port, server)
        if st1 is None:
            out(f'GPUMEM-SELFTEST-SHOT FAIL serve: {why}')
            return 1
        if shot_leg(sh, L, D, port, st1, t_freeze):
            out('GPUMEM-SELFTEST-SHOT ok')
            return 0
        out('GPUMEM-SELFTEST-SHOT FAIL see the GPUMEM-SHOT lines above')
        return 1
    finally:
        kill_tree(server)


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except (AttributeError, ValueError):
        pass
    if len(sys.argv) > 1 and sys.argv[1] == 'hop':
        return cmd_hop(sys.argv[2:])
    ap = argparse.ArgumentParser(description='GPU memory verification driver (harness monitor)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--label', required=True)
    r.add_argument('--exec', dest='wrapper', required=True)
    r.add_argument('--out-dir', required=True)
    r.add_argument('--max-s', type=float, default=150.0)
    r.add_argument('--expect-pci')
    r.add_argument('--expect-class', choices=('integrated', 'discrete'))
    r.add_argument('--expect-pool', choices=('dedicated', 'shared', 'unknown'))
    r.add_argument('--expect-reason')
    r.add_argument('--expect-total', type=int)
    r.add_argument('--shot', action='store_true')
    s = sub.add_parser('selftest')
    s.add_argument('--browser', action='store_true')
    s.add_argument('--out-dir')
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == 'run' else cmd_selftest(a)


if __name__ == '__main__':
    sys.exit(main())
