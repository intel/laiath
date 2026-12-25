#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# HOOK-CHANGE-TRIAGE 2026-11-28: run_tests.py now discovers this script (moved from tests/ into inject_suites/ and renamed);
# failure was "none (new coverage)"; verdict: ADDED;
# evidence: the suite moved one directory deeper; action: test edited (paths re-anchored for inject_suites/ depth).
"""Smoke tests for inject-subtasks-ledger.py. Run directly; exits non-zero on failure."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
HOOK = HERE / ".." / ".." / "inject-subtasks-ledger.py"
PY = os.environ.get("PYTHON", sys.executable)


def _run(ledger_path: Path | None, env_extra: dict | None = None) -> tuple[int, str, str]:
    env = os.environ.copy()
    if ledger_path is not None:
        env["LAIATH_SUBTASKS_FILE"] = str(ledger_path)
    else:
        env.pop("LAIATH_SUBTASKS_FILE", None)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [PY, str(HOOK)],
        input="{}", capture_output=True, text=True, env=env, encoding="utf-8",
    )
    return proc.returncode, proc.stdout, proc.stderr


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # Case 1: no ledger file -> no-op, no output.
        missing = tmp_path / "no-ledger" / "subtasks.json"
        rc, out, err = _run(missing)
        expect(rc == 0, "case1: rc==0 (no ledger)")
        expect(out.strip() == "", f"case1: no output (got: {out!r})")

        # Case 2: empty ledger file -> no-op.
        empty = tmp_path / "empty" / "subtasks.json"
        _write(empty, "")
        rc, out, err = _run(empty)
        expect(rc == 0, "case2: rc==0 (empty file)")
        expect(out.strip() == "", f"case2: no output (got: {out!r})")

        # Case 3: malformed JSON -> no-op.
        malformed = tmp_path / "malformed" / "subtasks.json"
        _write(malformed, "{not valid json")
        rc, out, err = _run(malformed)
        expect(rc == 0, "case3: rc==0 (malformed json)")
        expect(out.strip() == "", f"case3: no output (got: {out!r})")

        # Case 4: valid ledger with a pending item -> injects additionalContext.
        with_items = tmp_path / "with-items" / "subtasks.json"
        _write(with_items, json.dumps({
            "schema": "laiath.subtasks/v1",
            "scope": "with-items",
            "next_id": 2,
            "updated_at": "2026-01-01T00:00:00+00:00",
            "items": {
                "t1": {
                    "id": "t1", "title": "do the thing", "parent": None,
                    "depends_on": [], "status": "pending", "owner": "main",
                    "inputs": [], "outputs": [], "pass_criteria": [],
                    "evidence": None, "note": None,
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "started_at": None, "ended_at": None,
                    "updated_at": "2026-01-01T00:00:00+00:00",
                },
            },
        }))
        rc, out, err = _run(with_items)
        expect(rc == 0, "case4: rc==0 (ledger with pending item)")
        expect(out.strip() != "", f"case4: output present (got: {out!r})")
        payload = json.loads(out)
        ctx = payload["hookSpecificOutput"]["additionalContext"]
        expect("subtask ledger" in ctx.lower(), "case4: mentions subtask ledger")
        # HOOK-CHANGE-TRIAGE: was `"subtasks.py" in ctx`; verdict: HOOK-WRONG (the instruction paragraph was dropped, heading + summary kept);
        # evidence: inject-subtasks-ledger.py _build_bounded_context prefix is the heading only.
        expect("```" in ctx, "case4: summary is fenced")
        expect("t1" in ctx, "case4: includes item id")

        # Case 5: valid ledger with zero items -> no-op (nothing to inject).
        no_items = tmp_path / "no-items" / "subtasks.json"
        _write(no_items, json.dumps({
            "schema": "laiath.subtasks/v1", "scope": "no-items",
            "next_id": 1, "updated_at": "2026-01-01T00:00:00+00:00", "items": {},
        }))
        rc, out, err = _run(no_items)
        expect(rc == 0, "case5: rc==0 (no items)")
        expect(out.strip() == "", f"case5: no output (got: {out!r})")

    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
