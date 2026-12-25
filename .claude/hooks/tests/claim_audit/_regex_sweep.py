# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Timing sweep of every regular expression literal in `.claude/hooks` and `.laiath/scripts` (R1-B-1 class: a pattern with
two adjacent or nested quantifiers over whitespace backtracks quadratically (or worse) on a long line of blanks, and a hook
that reads model-written text then hangs while it holds a lock).

`literals(root)` collects the constant patterns (`re.compile(P, flags)`, `re.search/match/fullmatch/findall/finditer/sub/subn/
split(P, ...)`, with P a string constant or a sum of them); `sweep(patterns)` runs each in a child process against hostile inputs
and returns the ids whose match took longer than LIMIT_S (or never ended: killed at KILL_S). Pure stdlib; the child is capped
by the caller's prlimit (the test runs it under `timeout`)."""
import ast
import json
import os
import re
import select
import subprocess
import sys
import time

N = 20000
LIMIT_S = 0.5          # a match of one hostile input of N characters slower than this is a finding
RATIO = 3.2            # time at 2N over time at N above this (and above RATIO_MIN_S) is super-linear growth: also a finding
RATIO_MIN_S = 0.08
KILL_S = 6.0
FUNCS = {"compile", "search", "match", "fullmatch", "findall", "finditer", "sub", "subn", "split"}
FLAGS = {"I": re.I, "M": re.M, "S": re.S, "X": re.X, "A": re.A, "U": re.U, "IGNORECASE": re.I, "MULTILINE": re.M, "DOTALL": re.S,
         "VERBOSE": re.X, "ASCII": re.A, "UNICODE": re.U}


def _const(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return n.value
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
        a, b = _const(n.left), _const(n.right)
        return a + b if a is not None and b is not None else None
    return None


def _flags(n):
    if n is None:
        return 0
    if isinstance(n, ast.Attribute) and getattr(n.value, "id", "") == "re" and n.attr in FLAGS:
        return int(FLAGS[n.attr])
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        a, b = _flags(n.left), _flags(n.right)
        return None if a is None or b is None else a | b
    return None


def literals(dirs, only=None):
    """[(id "<dir name>/<path under it>:line", pattern, flags int, mode)] over the python files under the directories `dirs`
    (absolute), and the count of calls whose pattern is not a constant. `mode` is `match` for a direct `re.match` or
    `re.fullmatch` call (one start position: linear where the same pattern searched is not), else `search`."""
    out, skipped = [], 0
    for base in dirs:
        for dp, _dn, fn in os.walk(base):
            if {"tests", "__pycache__"} & set(os.path.relpath(dp, base).split(os.sep)):
                continue
            for f in sorted(fn):
                if not f.endswith(".py") or (only is not None and not only(f)):
                    continue
                p = os.path.join(dp, f)
                try:
                    with open(p, encoding="utf-8") as fh:
                        tree = ast.parse(fh.read())
                except (SyntaxError, OSError, ValueError):
                    continue
                for c in ast.walk(tree):
                    if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in FUNCS
                            and getattr(c.func.value, "id", "") == "re" and c.args):
                        continue
                    pat = _const(c.args[0])
                    if pat is None:
                        skipped += 1
                        continue
                    fl = None
                    for kw in c.keywords:
                        if kw.arg == "flags":
                            fl = kw.value
                    if fl is None and c.func.attr == "compile" and len(c.args) > 1:
                        fl = c.args[1]
                    flags = _flags(fl)
                    if flags is None:
                        flags = re.M | re.I | re.S
                    out.append((f"{os.path.basename(base)}/{os.path.relpath(p, base)}:{c.lineno}", pat, int(flags),
                                c.func.attr if c.func.attr in ("match", "fullmatch") else "search"))
    return out, skipped


def inputs(n=N):
    """Pairs (text of n/2, text of n) of the hostile shapes: runs of blanks, tabs, newlines, mixed blanks, one long token, runs of
    separators, lines of one blank, and a keyword followed by blanks."""
    def shapes(k):
        return [" " * k + "x", "\t" * k + "x", "\n" * k + "x", " \t" * (k // 2) + "x", "a" * k, "-" * k + "x",
                ("- " * (k // 2)) + "x", "\n".join([" "] * k) + "x", "### " + " " * k, "key:" + " " * k, "a/" * (k // 2) + "x",
                "." * k, "|" * k, "\n|" + " |" * (k // 2)]
    return list(zip(shapes(n // 2), shapes(n)))


WORKER = r"""
import json, re, sys, time
RATIO, RATIO_MIN_S = %r, %r
items = json.loads(sys.stdin.readline())
ins = json.loads(sys.stdin.readline())
def run(rx, mode, t):
    a = time.perf_counter()
    try:
        getattr(rx, mode)(t)
    except Exception:
        pass
    return time.perf_counter() - a

for ident, pat, flags, mode in items:
    print("S " + ident, flush=True)
    try:
        rx = re.compile(pat, flags)
    except Exception:
        print("K " + ident + " 0 0", flush=True)
        continue
    worst, growth = 0.0, 0.0
    for half, full in ins:
        t1, t2 = run(rx, mode, half), run(rx, mode, full)
        worst = max(worst, t2)
        if t2 > RATIO_MIN_S and t1 > 0 and t2 / t1 > RATIO:
            growth = max(growth, t2 / t1)
    print("K " + ident + " " + repr(worst) + " " + repr(growth), flush=True)
"""


def sweep(patterns, n=N, limit=LIMIT_S, kill=KILL_S):
    """{id: seconds or None (killed)} of the patterns slower than `limit` on a hostile input or whose time more than
    triples when the input doubles."""
    slow, todo = {}, list(patterns)
    ins = inputs(n)
    while todo:
        p = subprocess.Popen([sys.executable, "-I", "-B", "-c", WORKER % (RATIO, RATIO_MIN_S)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        p.stdin.write(json.dumps(todo) + "\n" + json.dumps(ins) + "\n")
        p.stdin.flush()
        done, cur, last = 0, None, time.time()
        killed = False
        while True:
            r, _, _ = select.select([p.stdout], [], [], 0.5)
            if r:
                line = p.stdout.readline()
                if not line:
                    break
                last = time.time()
                if line.startswith("S "):
                    cur = line[2:].strip()
                elif line.startswith("K "):
                    _k, ident, secs, growth = line.split()
                    done += 1
                    cur = None
                    if float(secs) > limit or float(growth) > 0:
                        slow[ident] = float(secs)
            elif time.time() - last > kill:
                p.kill()
                killed = True
                break
        p.wait()
        if killed and cur is not None:
            slow[cur] = None
            done += 1
        todo = todo[done:]
        if not killed:
            break
    return slow
