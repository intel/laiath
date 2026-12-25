#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Drift guard: the hook twin `.claude/hooks/_tmp_layout.py` and `.laiath/scripts/laiath_tmp.py` must compute the same
constants, the same session/task directories and the same `.owner` key set for the same inputs (env session id, payload
session id, conflicting env names, no id, odd id characters, task pointer present or absent).

Positive control: a twin whose `SID_LEN` is mutated must be reported as drifted by the same comparison.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file meta/test_tmp_layout_drift.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE.parent
sys.path.insert(0, str(TESTS_DIR))
import _hookharness as H  # noqa: E402  (snapshot-backed HOOKS_DIR)

SCRIPTS = Path(H.REPO_ROOT) / ".laiath" / "scripts"
sys.path.append(str(SCRIPTS))
import laiath_tmp  # noqa: E402

_ENV_KEYS = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID", "LAIATH_HEADLESS_GOAL", "LAIATH_TMP_ROOT")


def _load_twin():
    spec = importlib.util.spec_from_file_location("_tmp_layout_twin", os.path.join(H.HOOKS_DIR, "_tmp_layout.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (name, env, payload, pointer text or None for "no pointer file")
CASES = [
    ("env-sid", {"CLAUDE_CODE_SESSION_ID": "envsid-1234-abcd"}, None, None),
    ("payload-only", {}, {"session_id": "payloadsid-99"}, None),
    ("env-beats-payload", {"CLAUDE_SESSION_ID": "fromenv-777"}, {"session_id": "frompayload"}, None),
    ("conflicting-env", {"CLAUDE_CODE_SESSION_ID": "one-aaa", "LAIATH_SESSION_ID": "two-bbb"}, {"session_id": "pl-ccc"}, None),
    ("conflicting-env-no-payload", {"CLAUDE_CODE_SESSION_ID": "one-aaa", "LAIATH_SESSION_ID": "two-bbb"}, None, None),
    ("no-sid", {}, None, None),
    ("odd-chars", {}, {"session_id": "a/b c:d\\e-" + "x" * 90}, None),
    ("pointer", {}, {"session_id": "ptrsid01-rest"}, ".laiath/tasks/12-24-demo-task\n"),
    ("pointer-odd-name", {}, {"session_id": "ptrsid01-rest"}, ".laiath/tasks/we ird:name\n"),
    ("pointer-dotdot", {}, {"session_id": "ptrsid01-rest"}, "..\n"),
    ("pointer-headless-legacy", {"LAIATH_HEADLESS_GOAL": "1"}, {"session_id": "ptrsid01-rest"}, None),
]


def _prepare(co: Path, name: str, payload, pointer):
    (co / ".laiath" / ".sessions").mkdir(parents=True, exist_ok=True)
    if pointer is not None:
        (co / ".laiath" / ".sessions" / "ptrsid01-rest.task").write_text(pointer)
    if name == "no-sid" or name == "pointer-headless-legacy":
        (co / ".laiath" / ".current-task").write_text(".laiath/tasks/legacy-task\n")


def compare(twin, cases=CASES):
    """Return a list of drift descriptions (empty = no drift) for `twin` against `laiath_tmp`."""
    out = []
    if (twin.SID_LEN, twin.OWNER_NAME, twin.NO_TASK_PREFIX) != (laiath_tmp.SID_LEN, laiath_tmp.OWNER_NAME, laiath_tmp.NO_TASK_PREFIX):
        out.append("constants")
    for name, env, payload, pointer in cases:
        with tempfile.TemporaryDirectory(prefix="t-drift-", dir=str(laiath_tmp.run_root())) as td:
            co = Path(td)
            _prepare(co, name, payload, pointer)
            saved = {k: os.environ.pop(k, None) for k in _ENV_KEYS}
            try:
                os.environ.update(env)
                os.environ["LAIATH_TMP_ROOT"] = str(co / ".laiath" / "tmp")
                a_s, b_s = laiath_tmp.session_dir(payload), twin.session_dir(co, payload)
                a_t, b_t = laiath_tmp.task_dir(co, payload), twin.task_dir(co, payload)
                if (a_s, a_t) != (b_s, b_t):
                    out.append(f"{name}: paths {(a_s, a_t)} != {(b_s, b_t)}")
                keys = [set(json.loads((d / ".owner").read_text())) for d in (a_s, b_s, a_t, b_t)]
                if any(k != {"v", "pid", "sid", "start", "pid_start"} for k in keys):
                    out.append(f"{name}: owner keys {keys}")
            finally:
                for k in _ENV_KEYS:
                    os.environ.pop(k, None)
                    if saved[k] is not None:
                        os.environ[k] = saved[k]
    return out


class TmpLayoutDrift(unittest.TestCase):
    def test_twin_equals_laiath_tmp(self):
        self.assertEqual(compare(_load_twin()), [])

    def test_matrix_is_not_vacuous(self):
        twin = _load_twin()
        names = {c[0] for c in CASES}
        self.assertTrue({"env-sid", "payload-only", "conflicting-env", "no-sid", "odd-chars", "pointer"} <= names)
        with tempfile.TemporaryDirectory(prefix="t-drift-", dir=str(laiath_tmp.run_root())) as td:
            co = Path(td)
            _prepare(co, "pointer", None, ".laiath/tasks/12-24-demo-task\n")
            saved = {k: os.environ.pop(k, None) for k in _ENV_KEYS}
            try:
                os.environ["LAIATH_TMP_ROOT"] = str(co / ".laiath" / "tmp")
                self.assertEqual(twin.task_dir(co, {"session_id": "ptrsid01-rest"}).name, "12-24-demo-task")
                self.assertTrue(twin.task_dir(co, {"session_id": "nosuchsid-1"}).name.startswith("no-task-"))
            finally:
                os.environ.pop("LAIATH_TMP_ROOT", None)
                for k, v in saved.items():
                    if v is not None:
                        os.environ[k] = v

    def test_positive_control_mutated_twin_drifts(self):
        twin = _load_twin()
        twin.SID_LEN = 6                      # mutation: the comparison must now report drift
        drift = compare(twin)
        self.assertTrue(drift and "constants" in drift, drift)


if __name__ == "__main__":
    unittest.main()
