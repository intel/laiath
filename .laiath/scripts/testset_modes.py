#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Testset `modes:` axis: expand a case into per-mode-combo instances `<id>@<combo>`, add a
mode-engagement assertion, and scan an instance for conflicting argv or request words.

Pure: reads files, writes nothing. A finding is `(rule, id, message)`.
CLI: `testset_modes.py expand <task-dir> [--json]` (exit 1 when an error finding exists).
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import re
import shlex
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

CATALOG_REL = "docs/features/feature-obligation-catalog.yaml"
TESTSET_FILE = "validation-testset.yaml"
_ARGV_EXPORT_RE = re.compile(r"\b(\w*_ARGV)=(\"[^\"]*\"|'[^']*'|\S+)")


def load_catalog(path=None) -> dict:
    p = Path(path) if path else Path(__file__).resolve().parents[2] / CATALOG_REL
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def combo_key(s) -> str:
    parts = s if isinstance(s, (list, tuple, set)) else str(s).split("+")
    return "+".join(sorted(p.strip() for p in parts if p.strip()))


def case_modes(case: dict) -> list[str]:
    raw = case.get("modes") or []
    out: list[str] = []
    for m in raw:
        if isinstance(m, str) and m.strip():
            k = combo_key(m)
            if k not in out:
                out.append(k)
    return out


def driver_modes(texts) -> set[str] | None:
    found: set[str] | None = None
    for text in texts:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(t, ast.Name) and t.id == "MODES_SUPPORTED" for t in node.targets):
                continue
            try:
                val = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(val, (tuple, list)) and all(isinstance(v, str) for v in val):
                found = (found or set()) | set(val)
    return found


def _ge_regex(m: int) -> str:
    """Regex for a decimal integer n >= m (no leading zeros)."""
    if m <= 0:
        return r"\d+"
    d = str(m)
    alts = [rf"[1-9]\d{{{len(d)},}}"]
    for i, c in enumerate(d):
        if int(c) < 9:
            alts.append(d[:i] + f"[{int(c) + 1}-9]" + rf"\d{{{len(d) - i - 1}}}")
    alts.append(d)
    return "(?:" + "|".join(alts) + ")"


def _engagement_item(mode: str, counters: dict) -> dict:
    body = r"\s+(?:.*\s)?".join(rf"{k}=({_ge_regex(int(v))})(?!\d)" for k, v in counters.items())
    mins = " ".join(f"{k}>={v}" for k, v in counters.items())
    return {"pattern": rf"^MODE-ENGAGED {re.escape(mode)} (?:.*\s)?{body}",
            "why": f"prints only when the driver counted {mins} in {mode} mode"}


def expand_case(case: dict, catalog: dict, supported) -> tuple[list[dict], list[tuple]]:
    cid = str(case.get("id"))
    combos = case_modes(case)
    if not combos:
        return [], []
    if supported is None:
        return [], [("mode-unsupported", cid,
                     "case has `modes:` but no reachable driver declares MODES_SUPPORTED; nothing expanded")]
    out, findings = [], []
    cat_modes = catalog.get("modes") or {}
    margs = case.get("mode_args") or {}
    for combo in combos:
        parts = combo.split("+")
        if not all(p in supported for p in parts):
            findings.append(("mode-unsupported", cid,
                             f"combo {combo} is not declared in the driver's MODES_SUPPORTED; skipped"))
            continue
        inst = copy.deepcopy(case)
        inst.pop("modes", None)
        inst["id"] = f"{cid}@{combo}"
        inst["mode"] = combo
        extra: list[str] = []
        for p in parts:
            extra += [str(a) for a in (margs.get(p) or [])]
        if extra:
            srv = inst.setdefault("server", {})
            srv["argv"] = list(srv.get("argv") or []) + extra
        run = inst.setdefault("run", {})
        prefix = f"export LAIATH_VALIDATION_MODE={combo} LAIATH_MODE_ARGV={shlex.quote(' '.join(extra))}; "
        run["cmd"] = prefix + str(run.get("cmd") or "")
        ev = list(inst.get("evidence_required") or [])
        for p in parts:
            counters = (cat_modes.get(p) or {}).get("engagement") or {}
            if counters:
                ev.append(_engagement_item(p, counters))
        if ev:
            inst["evidence_required"] = ev
        out.append(inst)
    return out, findings


def _tokens(s: str) -> list[str]:
    try:
        return shlex.split(s)
    except ValueError:
        return s.split()


def conflicts(instance: dict, catalog: dict) -> list[str]:
    cat_modes = catalog.get("modes") or {}
    argv = [str(a) for a in ((instance.get("server") or {}).get("argv") or [])]
    cmd = str((instance.get("run") or {}).get("cmd") or "")
    exported: list[str] = []
    for _name, val in _ARGV_EXPORT_RE.findall(cmd):
        # shell-unquote the value first, then split it into argv words
        exported += [t for v in _tokens(val) for t in _tokens(v)]
    words = {t.lstrip("-") for t in _tokens(cmd)}
    out: list[str] = []
    for mode in str(instance.get("mode") or "").split("+"):
        c = (cat_modes.get(mode) or {}).get("conflicts") or {}
        for tok in c.get("argv") or []:
            for where, toks in (("server.argv", argv), ("exported *_ARGV in run.cmd", exported)):
                if any(a == tok or a.startswith(tok + "=") for a in toks):
                    out.append(f"mode {mode} conflicts with {tok} in {where}")
        for w in c.get("request") or []:
            if w.lstrip("-") in words:
                out.append(f"mode {mode} conflicts with request word {w} in run.cmd")
    return out


def expand_testset(task_dir, catalog=None) -> tuple[list[dict], list[tuple]]:
    import validation_lint as vl

    task_dir = Path(task_dir)
    p = task_dir / TESTSET_FILE
    if not p.is_file():
        return [], []
    ts = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    catalog = catalog if catalog is not None else load_catalog()
    cases = ts.get("cases") or []
    if isinstance(cases, dict):
        cases = [dict(v, id=k) if isinstance(v, dict) and "id" not in v else v for k, v in cases.items()]
    insts: list[dict] = []
    findings: list[tuple] = []
    for case in cases:
        if not isinstance(case, dict) or not case_modes(case):
            continue
        texts: list[str] = []
        for _k, cmd in vl._case_cmds(case):
            texts += vl._driver_texts(cmd, task_dir, imports=True)[1:]
        new, f = expand_case(case, catalog, driver_modes(texts))
        findings += f
        for inst in new:
            for msg in conflicts(inst, catalog):
                findings.append(("mode-conflict", inst["id"], msg))
        insts += new
    return insts, findings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("expand")
    e.add_argument("dir")
    e.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    insts, findings = expand_testset(a.dir)
    if a.json:
        print(json.dumps({"instances": insts, "findings": [list(f) for f in findings]}, indent=2))
    else:
        for i in insts:
            print(f"instance {i['id']}")
        for rule, cid, msg in findings:
            print(f"{'ERROR' if rule == 'mode-conflict' else 'WARN'} {rule} {cid}: {msg}")
    return 1 if any(f[0] == "mode-conflict" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
