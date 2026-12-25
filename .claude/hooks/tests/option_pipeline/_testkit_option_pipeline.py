# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the option-pipeline library and hook tests (not collected: no test_ prefix).

Loads the fixture oracle (`reference_impl`, `transcript_builder`), the schema checker and the library under
test, builds pipeline records, and drives a hook as a subprocess the way the platform does
(`python -I -S <hook>` with a Stop or PreToolUse payload on stdin). Stdlib only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402  (snapshot of .claude/hooks/ taken once per process)

FX = os.path.join(HERE, "fixtures")
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SCHEMA_DIR = os.path.join(REPO_ROOT, ".laiath", "schemas", "option-pipeline")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REF = load("reference_impl", os.path.join(FX, "reference_impl.py"))
TB = load("transcript_builder", os.path.join(FX, "transcript_builder.py"))
CHK = load("check_schemas", os.path.join(SCHEMA_DIR, "check_schemas.py"))
LIB = load("_option_pipeline_under_test", os.path.join(HOOKS_DIR, "_option_pipeline.py"))


def access_probe_for(reason, subject):
    """R1-rework-3 (check C10): the failed access probe `decide.py record --probe` writes into a credential, secret or resource-access
    record, None for another reason. Its target holds the longest token of the subject, which a question that asks the subject names."""
    if reason not in LIB.CLASS_U_REASONS:
        return None
    import time
    word = max(LIB.token_set(subject) or ["x"], key=len)
    kind = {"credential": "git", "secret": "http", "resource-access": "path"}[reason]
    target = "/nonexistent/" + word if kind == "path" else "https://example.invalid/" + word
    return {"kind": kind, "target": target, "exit": 128, "at": time.time()}


def fx(name):
    with open(os.path.join(FX, name), encoding="utf-8") as fh:
        return json.load(fh)


def valid_record(record_id, session_id, tier="T1", lineage=None, chosen=None, agent_ids=True):
    """A schema-valid pipeline record (T1 with a general review, T2 with the three directions). By default it names a scout and a
    reviewer agent id per review (NF-08), and write_record (or write_runs) adds their run rows, so it resolves; pass
    agent_ids=False for a record with no ids (test_record_provenance.py)."""
    dirs = ["general"] if tier == "T1" else ["feasibility", "reversibility-blast", "intent-scope"]
    rec = {
        "v": 1, "record_id": record_id, "session_id": session_id, "tier": tier,
        "scout": {"candidates": [{"id": "rename", "summary": "rename in place", "reversibility": "R0"},
                                 {"id": "keep", "summary": "keep the name", "reversibility": "R0"}]},
        "reviews": [{"direction": d, "risk": "low", "evidence_for": ["tests cover callers"], "evidence_against": [],
                     "verdict": "support"} for d in dirs],
        "synthesis": {"chosen": "rename", "why_operable_now": "small and reversible change",
                      "overturn_evidence": ["a caller outside the module fails"], "cheapest_next_check": "run the module tests"},
        "safe_fallback": "keep the current name",
    }
    if chosen:
        rec["scout"]["candidates"][0]["id"] = chosen
        rec["synthesis"]["chosen"] = chosen
    if lineage:
        rec["lineage_id"] = lineage
    if agent_ids:
        rec["scout"]["agent_id"] = "tkscout-" + record_id
        for i, r in enumerate(rec["reviews"]):
            r["agent_id"] = "tkrev%d-%s" % (i, record_id)
    return rec


def write_runs(root, rec):
    """Append the run rows (runs.jsonl, NF-08) of the scout and reviewer agent ids `rec` names, as stop-gate writes them
    for real option-scout and option-reviewer runs of the record's session."""
    if not isinstance(rec, dict):
        return
    sid = rec.get("session_id")
    scout = (rec.get("scout") or {}).get("agent_id")
    if scout:
        LIB.append_run(root, sid, scout, "option-scout", "testkit scout run")
    for r in rec.get("reviews") or []:
        if isinstance(r, dict) and r.get("agent_id"):
            LIB.append_run(root, sid, r["agent_id"], "option-reviewer", "testkit reviewer run")


def write_record(root, rec, lineage=None, raw=None, runs=True):
    """Write `rec` (or `raw`) to records/; with runs=True also the run rows of the agent ids it names (write_runs)."""
    d = os.path.join(root, "records")
    os.makedirs(d, exist_ok=True)
    name = "%s__%s.json" % (lineage or "nolineage", rec["record_id"])
    with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
        fh.write(raw if raw is not None else json.dumps(rec))
    if runs and raw is None:
        write_runs(root, rec)
    return os.path.join(d, name)


def write_ref_records(root, built, session_id):
    """Write a valid record for every pipeline_ref the built blocks cite (so V3 resolution succeeds)."""
    for blk in built["decision_blocks"]:
        ref = blk.get("pipeline_ref")
        if ref:
            tier = blk["tier"]["level"]
            write_record(root, valid_record(ref, session_id, tier if tier in ("T1", "T2") else "T1", chosen=blk.get("chosen")))


def write_transcript(path, entries):
    with open(path, "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")


def stop_reason_full(v):
    """Full text of an S3b Stop block: the inline message plus the DETAIL file it points at (playbook R12), written in a scratch project dir."""
    import tempfile
    saved = {k: os.environ.get(k) for k in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_DETAIL_INLINE")}
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["CLAUDE_PROJECT_DIR"] = tmp
        os.environ.pop("LAIATH_HOOK_DETAIL_INLINE", None)
        try:
            t = LIB.stop_reason(v)
            for ln in t.splitlines():
                if ln.startswith("DETAIL: see "):
                    with open(os.path.join(tmp, ln[len("DETAIL: see "):].split(" ", 1)[0]), encoding="utf-8") as fh:
                        t += "\n" + fh.read()
            return t
        finally:
            for k, val in saved.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val


class HookRunner:
    """Drive one hook as a subprocess. `base` is a scratch directory owned by the test; state lives under
    `base/.laiath/.option-pipeline`."""

    # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
    def __init__(self, base, hook="stop-gate.py", hooks_dir=None):
        self.base = base
        self.hook = os.path.join(hooks_dir or HOOKS_DIR, hook)
        self.root = os.path.join(base, ".laiath", ".option-pipeline")
        self.err_log = os.path.join(base, "hook-errors.jsonl")
        self.tr_seq = 0

    def env(self, headless, extra=None):
        env = {"PATH": os.environ.get("PATH", ""), "CLAUDE_PROJECT_DIR": self.base,
               "LAIATH_HOOK_ERROR_LOG": self.err_log, "PYTHONDONTWRITEBYTECODE": "1",
               "LAIATH_HOOK_DETAIL_INLINE": "1"}      # tests that pin the full text see it inline; test_hook_detail_file.py runs the file mode
        if headless:
            env["LAIATH_HEADLESS_GOAL"] = "1"
        env.update(extra or {})
        return env

    def transcript(self, entries):
        self.tr_seq += 1
        p = os.path.join(self.base, "tr%d.jsonl" % self.tr_seq)
        write_transcript(p, entries)
        return p

    def run(self, payload, headless=True, extra_env=None, stdin=None):
        p = subprocess.run([sys.executable, "-I", "-S", self.hook], input=stdin if stdin is not None else json.dumps(payload),
                           capture_output=True, text=True, timeout=60, env=self.env(headless, extra_env))
        out = p.stdout.strip()
        return p.returncode, (json.loads(out) if out else None), p.stderr

    def events(self):
        return LIB.read_jsonl(os.path.join(self.root, "events.jsonl"))

    def ledger(self):
        return LIB.read_jsonl(os.path.join(self.root, "ledger.jsonl"))

    def state(self, sid):
        p = os.path.join(self.root, "gate", sid + ".json")
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def state_file(self, sid):
        return os.path.join(self.root, "gate", sid + ".json")

    def lock_file(self, sid):
        return os.path.join(self.root, "gate", sid + ".lock")
