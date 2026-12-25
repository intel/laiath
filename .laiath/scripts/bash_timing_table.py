#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-category Bash command timing tables (aggregates only).

Inputs (untracked, passed by argument):
  --local  list of {file, agent, tool, t0, dur, cmd, bg, bgid} (Claude transcript extract)
  --otel   list of {ts, name, attrs} (tool_result events; only attrs.tool_name,
           attrs.duration_ms and the `command` (else `full_command`) key of attrs.tool_parameters are read)

Output: category names, counts, percentiles (nearest-rank), shares. Never a
command, user, host or id field. `--write-doc` replaces only the text between
the BEGIN/END GENERATED markers of the target file.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path

BEGIN = "<!-- BEGIN GENERATED -->"
END = "<!-- END GENERATED -->"
TRIM_MAX_S = 605.0
SHARE_A = 150.0
SHARE_B = 240.0

CATEGORIES = [
    "validation-wait", "validation-run", "cargo", "remote", "harness-tests",
    "git", "sleep", "server-http", "readonly", "python-script", "other",
]

_PREFIX = re.compile(
    r"^\s*(?:(?:cd\s+\S+|\.\s+\S+|source\s+\S+)\s*&&\s*|[A-Za-z_][A-Za-z0-9_]*=\S*\s+)+"
)
_RULES = [
    ("validation-wait", re.compile(r"validation_status\.py\s+wait\b")),
    ("validation-run", re.compile(r"validation_status\.py\s+(?:run|probe|ra|repo-ult)\b")),
    ("cargo", re.compile(r"\bcargo\s+(?:build|check|test|clippy|run)\b")),
    ("remote", re.compile(r"^(?:ssh|scp|rsync)\b|\bremote_test\.py\b")),
    ("harness-tests", re.compile(r"\brun_tests\.py\b|\bpytest\b|\b_test_\w*\.py\b|\bunittest\b")),
    ("git", re.compile(r"^git\b(?!\s+grep\b)")),
    ("sleep", re.compile(r"^sleep\b")),
    ("server-http", re.compile(r"^(?:curl|wget)\b|\blaiath-api\b")),
    ("readonly", re.compile(r"^(?:git\s+grep|grep|rg|find|ls|cat|head|tail|sed|wc|stat)\b")),
    ("python-script", re.compile(r"^python3?\b")),
]


def classify(cmd: str) -> str:
    if not cmd:
        return "other"
    s = _PREFIX.sub("", cmd, count=1).strip()
    for name, rx in _RULES:
        # unanchored rules (those without ^) also look at the whole command
        if rx.pattern.startswith("^"):
            if rx.search(s):
                return name
        elif rx.search(cmd):
            return name
    return "other"


def pct(sorted_vals, p):
    """Nearest-rank percentile on a sorted list."""
    if not sorted_vals:
        return None
    k = max(1, math.ceil(p / 100.0 * len(sorted_vals)))
    return sorted_vals[k - 1]


def load_local(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out, trimmed, bg = [], 0, 0
    t_lo = t_hi = None
    for r in rows:
        if r.get("tool") != "Bash":
            continue
        if r.get("bg"):
            bg += 1
            continue
        d = r.get("dur")
        if d is None or d < 0 or d > TRIM_MAX_S:
            trimmed += 1
            continue
        t0 = r.get("t0")
        if isinstance(t0, (int, float)):
            t_lo = t0 if t_lo is None else min(t_lo, t0)
            t_hi = t0 if t_hi is None else max(t_hi, t0)
        out.append((r.get("agent") or "unknown", classify(r.get("cmd") or ""), float(d)))
    return out, trimmed, bg, (t_lo, t_hi)


def load_otel(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out, trimmed = [], 0
    t_lo = t_hi = None
    for r in rows:
        a = r.get("attrs") or {}
        if a.get("tool_name") != "Bash":
            continue
        try:
            d = float(a.get("duration_ms")) / 1000.0
        except (TypeError, ValueError):
            trimmed += 1
            continue
        if d < 0 or d > TRIM_MAX_S:
            trimmed += 1
            continue
        cmd = ""
        tp = a.get("tool_parameters")
        if isinstance(tp, str):
            try:
                j = json.loads(tp)
                v = j.get("command") or j.get("full_command")
                cmd = v if isinstance(v, str) else ""
            except (ValueError, AttributeError):
                cmd = ""
        ts = r.get("ts")
        if isinstance(ts, (int, float)):
            t = ts / 1e9
            t_lo = t if t_lo is None else min(t_lo, t)
            t_hi = t if t_hi is None else max(t_hi, t)
        out.append(("fleet", classify(cmd), d))
    return out, trimmed, (t_lo, t_hi)


def stats(vals):
    v = sorted(vals)
    n = len(v)
    return {
        "n": n, "p50": pct(v, 50), "p90": pct(v, 90), "p99": pct(v, 99), "max": v[-1],
        "sa": sum(1 for x in v if x > SHARE_A) / n, "sb": sum(1 for x in v if x > SHARE_B) / n,
    }


def _fmt(x):
    return f"{x:.1f}"


def _row(label, s):
    return (f"| {label} | {s['n']} | {_fmt(s['p50'])} | {_fmt(s['p90'])} | {_fmt(s['p99'])} | "
            f"{_fmt(s['max'])} | {s['sa'] * 100:.1f}% | {s['sb'] * 100:.1f}% |")


_HDR = ("| {k} | n | p50 s | p90 s | p99 s | max s | share > 150 s | share > 240 s |\n"
        "|---|---|---|---|---|---|---|---|")


def table_all(rows, label_key="category"):
    by = {}
    for _, cat, d in rows:
        by.setdefault(cat, []).append(d)
    lines = [_HDR.format(k=label_key)]
    for cat in CATEGORIES:
        if cat in by:
            lines.append(_row(cat, stats(by[cat])))
    if rows:
        lines.append(_row("ALL", stats([d for _, _, d in rows])))
    return "\n".join(lines)


def table_role(rows, min_n):
    by = {}
    for role, cat, d in rows:
        by.setdefault((role, cat), []).append(d)
    roles = sorted({r for r, _ in by})
    lines = [_HDR.format(k="role / category")]
    for role in roles:
        for cat in CATEGORIES:
            v = by.get((role, cat))
            if not v:
                continue
            label = f"{role} / {cat}"
            if len(v) < min_n:
                lines.append(f"| {label} | n<{min_n} ({len(v)}) | - | - | - | - | - | - |")
            else:
                lines.append(_row(label, stats(v)))
    return "\n".join(lines)


def _date(rng):
    lo, hi = rng
    if lo is None:
        return "n/a"
    f = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d")
    return f"{f(lo)} to {f(hi)}"


def build(local_rows, l_trim, l_bg, l_rng, otel_rows, o_trim, o_rng, min_n):
    parts = [
        "Percentile: nearest-rank on the sorted durations. Shares are over the category's n. "
        "Durations are seconds, tool_use to tool_result.",
        "",
        f"Stamp: local rows {len(local_rows)} (trimmed {l_trim}, background excluded {l_bg}), "
        f"dates {_date(l_rng)}; fleet rows {len(otel_rows)} (trimmed {o_trim}), dates {_date(o_rng)}.",
        "",
        "### Table 1: local transcripts, all roles",
        "",
        table_all(local_rows) if local_rows else "(no local input)",
        "",
        "### Table 2: fleet telemetry",
        "",
        table_all(otel_rows) if otel_rows else "(no telemetry input)",
        "",
        "### Table 3: local transcripts, role by category",
        "",
        table_role(local_rows, min_n) if local_rows else "(no local input)",
    ]
    return "\n".join(parts)


def write_doc(path, block):
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    i, j = text.find(BEGIN), text.find(END)
    if i < 0 or j < i:
        raise SystemExit(f"markers missing in {path}")
    new = text[: i + len(BEGIN)] + "\n" + block + "\n" + text[j:]
    p.write_text(new, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", required=True)
    ap.add_argument("--otel")
    ap.add_argument("--write-doc")
    ap.add_argument("--min-n", type=int, default=30)
    a = ap.parse_args(argv)
    lr, lt, lb, lrng = load_local(a.local)
    orows, ot, orng = ([], 0, (None, None))
    if a.otel:
        orows, ot, orng = load_otel(a.otel)
    block = build(lr, lt, lb, lrng, orows, ot, orng, a.min_n)
    print(block)
    if a.write_doc:
        write_doc(a.write_doc, block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
