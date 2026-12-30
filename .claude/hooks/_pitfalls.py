#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Frozen pitfall registry reader (stdlib only; runs under `python -I -S`).

Owner doc: docs/harness/pitfall-registry.md. Registry: docs/harness/pitfalls.yaml (one JSON object).
API: load, match_command, match_write, match_output, format_advisory, lint, main (--lint).
"""
from __future__ import annotations

import json
import os
import re
import sys

SCHEMA = "laiath.pitfalls/v1"
REGISTRY = os.path.join("docs", "harness", "pitfalls.yaml")
STAGES = ("server-launch", "probe", "long-run", "remote-box", "build", "disk", "device")
FROZEN_BY = ("twice", "cost-30min")
REQUIRED = ("id", "stages", "trigger", "prevention", "fix", "evidence", "frozen_by", "owner_doc", "owner_test",
            "sample_trigger")
ID_RE = re.compile(r"^P-[A-Z0-9-]+$")
MAX_TEXT = 240
MAX_ADVISORY = 480


def _default_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load(root=None):
    """Return the list of rows; an unreadable or wrong-schema registry gives an empty list (hooks stay silent)."""
    path = os.path.join(root or _default_root(), REGISTRY)
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("pitfalls"), list):
        return []
    return [r for r in doc["pitfalls"] if isinstance(r, dict) and isinstance(r.get("trigger"), dict)]


def _search(pattern, text):
    try:
        return re.search(pattern, text, re.M) is not None
    except re.error:
        return False


def _agent_ok(trigger, agent_type):
    agents = trigger.get("agents") or []
    return not agents or (agent_type or "main") in agents


def match_command(rows, cmd, agent_type=None):
    """Rows whose Bash trigger matches cmd and whose absent_re (an invocation form of the loader) does not."""
    out = []
    for r in rows:
        t = r["trigger"]
        if t.get("tool") != "Bash" or not t.get("command_re") or not _agent_ok(t, agent_type):
            continue
        if not _search(t["command_re"], cmd or ""):
            continue
        if t.get("absent_re") and _search(t["absent_re"], cmd or ""):
            continue
        out.append(r)
    return out


def match_write(rows, path, content, agent_type=None):
    """Rows whose Write/Edit trigger matches the target path and the written content."""
    out = []
    for r in rows:
        t = r["trigger"]
        if t.get("tool") not in ("Write", "Edit") or not t.get("path_re") or not _agent_ok(t, agent_type):
            continue
        if not _search(t["path_re"], path or "") or not _search(t.get("content_re") or "", content or ""):
            continue
        if t.get("absent_re") and _search(t["absent_re"], content or ""):
            continue
        out.append(r)
    return out


def match_output(rows, text):
    """Rows whose failure signature occurs in tool output."""
    return [r for r in rows if r.get("signature") and _search(r["signature"], text or "")]


def format_advisory(row):
    """`PITFALL <id> [<stage>]: <prevention> | If it already failed: <fix> | Owner: <owner_doc>`, <= 480 chars."""
    stage = (row.get("stages") or [""])[0]
    text = "PITFALL %s [%s]: %s | If it already failed: %s | Owner: %s" % (
        row["id"], stage, row["prevention"], row["fix"], row["owner_doc"])
    return text if len(text) <= MAX_ADVISORY else text[:MAX_ADVISORY - 3] + "..."


def lint(root=None):
    """Return a list of problem strings; empty means the registry is valid."""
    root = root or _default_root()
    path = os.path.join(root, REGISTRY)
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as exc:
        return ["registry unreadable: %s" % exc]
    if doc.get("schema") != SCHEMA:
        return ["schema is not %s" % SCHEMA]
    rows = doc.get("pitfalls")
    if not isinstance(rows, list) or not rows:
        return ["pitfalls is not a non-empty list"]
    errs, seen = [], set()
    for i, r in enumerate(rows):
        rid = r.get("id", "#%d" % i) if isinstance(r, dict) else "#%d" % i
        if not isinstance(r, dict):
            errs.append("%s: row is not an object" % rid)
            continue
        for k in REQUIRED:
            if k not in r:
                errs.append("%s: missing key %s" % (rid, k))
        if not ID_RE.match(str(rid)):
            errs.append("%s: id does not match P-[A-Z0-9-]+" % rid)
        if rid in seen:
            errs.append("%s: duplicate id" % rid)
        seen.add(rid)
        st = r.get("stages")
        if not isinstance(st, list) or not st or any(s not in STAGES for s in st):
            errs.append("%s: stages must be a non-empty subset of %s" % (rid, ", ".join(STAGES)))
        if r.get("frozen_by") not in FROZEN_BY:
            errs.append("%s: frozen_by must be one of %s" % (rid, ", ".join(FROZEN_BY)))
        for k in ("prevention", "fix"):
            v = r.get(k)
            if not isinstance(v, str) or not v or "\n" in v or len(v) > MAX_TEXT:
                errs.append("%s: %s must be one line of at most %d chars" % (rid, k, MAX_TEXT))
        ev = r.get("evidence")
        if not isinstance(ev, list) or not ev or any(
                not isinstance(e, dict) or not all(e.get(k) for k in ("task", "date", "note")) for e in ev):
            errs.append("%s: evidence needs entries with task, date, note" % rid)
        t = r.get("trigger") if isinstance(r.get("trigger"), dict) else {}
        regexes = [k for k in ("command_re", "path_re", "content_re", "absent_re") if t.get(k)]
        if t.get("tool") not in ("Bash", "Write", "Edit"):
            errs.append("%s: trigger.tool must be Bash, Write or Edit" % rid)
        elif t["tool"] == "Bash" and not t.get("command_re"):
            errs.append("%s: Bash trigger needs command_re" % rid)
        elif t["tool"] != "Bash" and not (t.get("path_re") and t.get("content_re")):
            errs.append("%s: Write/Edit trigger needs path_re and content_re" % rid)
        patterns = [(k, t[k]) for k in regexes]
        if r.get("signature"):
            patterns.append(("signature", r["signature"]))
        if isinstance(r.get("dispatch"), dict) and r["dispatch"].get("prompt_re"):
            patterns.append(("dispatch.prompt_re", r["dispatch"]["prompt_re"]))
        for k, p in patterns:
            try:
                re.compile(p, re.M)
            except re.error as exc:
                errs.append("%s: %s does not compile: %s" % (rid, k, exc))
        if errs and any(e.startswith(rid + ":") and "compile" in e for e in errs):
            continue
        st_ = r.get("sample_trigger") if isinstance(r.get("sample_trigger"), dict) else {}
        if t.get("tool") == "Bash":
            if not match_command([r], st_.get("command", ""), None):
                errs.append("%s: sample_trigger does not match trigger" % rid)
        elif t.get("tool") in ("Write", "Edit"):
            if not match_write([r], st_.get("path", ""), st_.get("content", ""), None):
                errs.append("%s: sample_trigger does not match trigger" % rid)
        if r.get("signature") and not _search(r["signature"], str(r.get("sample_signature", ""))):
            errs.append("%s: sample_signature does not match signature" % rid)
        for k in ("owner_doc", "owner_test"):
            if not isinstance(r.get(k), str) or not os.path.isfile(os.path.join(root, r[k])):
                errs.append("%s: %s file does not exist: %s" % (rid, k, r.get(k)))
    return errs


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--lint" in argv:
        i = argv.index("--lint") + 1
        root = argv[i] if i < len(argv) else None  # optional checkout root (default: this file's checkout)
        errs = lint(root)
        for e in errs:
            print("PITFALLS-LINT %s" % e)
        if not errs:
            print("PITFALLS-LINT ok (%d rows)" % len(load(root)))
        return 1 if errs else 0
    print("usage: _pitfalls.py --lint [root]")
    return 2


if __name__ == "__main__":
    sys.exit(main())
