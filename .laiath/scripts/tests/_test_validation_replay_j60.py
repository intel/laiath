#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Replay of the recorded j60 CI records (fixture j60_keys) under the key-pending semantics.

Task 10-16-validation-uncommitted-driver-edits, case V02 (R2/R3a/R3b/R4/R8).
In-process: _tree_diff / _snapshot are patched (the record trees
are not in this repo; every record has `sources: {}`).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import validation_status as vs  # noqa: E402

FIXTURE = HERE / "fixtures" / "j60_keys"
POST_TREE = "f" * 40


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"{msg} ... ok")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8")


def _init_repo() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="vreplay-j60-"))
    (tmp / ".laiath").mkdir()
    _git(tmp, "init", "-q")
    _git(tmp, "config", "core.fsmonitor", "false")
    _git(tmp, "config", "user.email", "test@example.com")
    _git(tmp, "config", "user.name", "test")
    (tmp / "README.md").write_text("hello\n", encoding="utf-8")
    _git(tmp, "add", "-A")
    _git(tmp, "commit", "-q", "-m", "init")
    return tmp


def _quiet(fn, *a):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*a)
    return rc, out.getvalue(), err.getvalue()


def _view(task: Path, repo: Path, ref: str) -> tuple[dict, dict]:
    testset = vs._load_testset(task)
    if ref == "HEAD":
        st = vs._compute_status(task, repo, testset)
    else:
        st = vs._verify_status(task, repo, testset, ref)
    return st, vs._entries_by_id(st)


def _fresh_pass(entries: dict) -> list[str]:
    return sorted(c for c, e in entries.items() if e.get("state") == "fresh" and e.get("last_outcome") == "PASS")


def _append(task: Path, case: dict, base: dict) -> None:
    """A post-edit PASS record for `case`: the newest committed record with the CURRENT key and a new tree."""
    rec = dict(base)
    rec.update(
        outcome="PASS", tree=POST_TREE, timestamp="2026-10-17T00:00:00+00:00",
        def_hash=vs._case_def_hash(case), drivers=vs._driver_hash(case, task),
        evidence=base.get("evidence") or {"replay": "ok"},
    )
    for k in ("pending", "promoted_at", "pending_reason", "inconclusive_reason"):
        rec.pop(k, None)
    ns = argparse.Namespace(task_dir=str(task), record=json.dumps(rec))
    rc, out, err = _quiet(vs.cmd_append, ns)
    expect(rc == 0 and "(PASS)" in out, f"append {case['id']} PASS record (rc={rc}) {out.strip()[-100:]} {err.strip()[-160:]}")


def main() -> None:
    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "10-16-issue-1490"
    shutil.copytree(FIXTURE, task, ignore=shutil.ignore_patterns("README.md"))
    os.chdir(repo)
    vs._tree_diff = lambda *a, **k: (0, [], "", [], [])
    vs._snapshot = lambda *a, **k: POST_TREE

    testset = vs._load_testset(task)
    cases = {c["id"]: c for c in testset["cases"]}
    runs = vs._read_runs(task)
    expect(len(runs) == 60 and not (task / vs.KEYS_FILE).exists(), "fixture: 60 records, no keys file")

    # The edited set is computed: current _driver_hash != the drivers of the newest committed record.
    newest: dict[str, dict] = {}
    for r in runs:
        if not r.get("at_base") and r["case"] in cases:
            if r["case"] not in newest or vs._run_ts_key(r) > vs._run_ts_key(newest[r["case"]]):
                newest[r["case"]] = r
    edited = sorted(
        cid for cid, r in newest.items() if "drivers" in r and vs._driver_hash(cases[cid], task) != r["drivers"]
    )
    for cid in ("V07", "V10", "V11", "V12", "V13"):
        expect(cid in edited, f"computed edited set contains {cid}")

    # R3b: the committed view keeps the promoted PASS set.
    st, entries = _view(task, repo, "HEAD")
    passing = _fresh_pass(entries)
    expect(passing == [f"V{i:02d}" for i in range(1, 13)], f"committed view fresh PASS = V01-V12 (got {passing})")
    keyed = st["summary"]["key_edits"]
    expect(sorted(keyed) == edited, f"summary.key_edits == computed set (got {keyed})")
    expect(not st["summary"]["gate_ready"], "committed view gate_ready false")
    print(f"REPLAY-J60 committed_pass={len(passing)} key_edits={','.join(sorted(keyed))}")

    # Verify view: the working tree has the edited drivers -> stale driver.
    _vst, ventries = _view(task, repo, POST_TREE)
    for cid in ("V10", "V11", "V12"):
        e = ventries[cid]
        expect(e["state"] == "stale" and "driver" in e["stale_reasons"], f"verify view {cid} stale driver")

    # R3a: a post-edit V10 record routes to pending with reason [driver].
    _append(task, cases["V10"], newest["V10"])
    pend = vs._read_runs(task, vs.PENDING_FILE)
    expect(len(pend) == 1 and pend[0]["case"] == "V10" and pend[0].get("pending_reason") == ["driver"],
           f"V10 record pending with reason [driver] (got {[p.get('pending_reason') for p in pend]})")
    expect(len(vs._read_runs(task)) == 60, "committed runs file unchanged")

    # R4: promote --target V13 is refused while the other edited cases are in to_run.
    pns = argparse.Namespace(task_dir=str(task), target="V13")
    rc, out, err = _quiet(vs.cmd_promote, pns)
    to_run = next((ln for ln in out.splitlines() if ln.startswith("to_run:")), "")
    expect(rc == 3 and "refused" in err, f"promote --target V13 refused (rc={rc}) {out.strip()[-200:]}")
    for cid in ("V11", "V12", "V07"):
        expect(cid in to_run, f"to_run names {cid} ({to_run})")
    expect(not (task / vs.KEYS_FILE).exists(), "refused promote wrote no keys file")

    # Pending PASS records for every other edited committed-PASS case, then V13.
    for cid in edited:
        if cid in ("V10", "V13") or entries.get(cid, {}).get("last_outcome") != "PASS":
            continue
        _append(task, cases[cid], newest[cid])
    _append(task, cases["V13"], newest["V13"])
    rc, out, err = _quiet(vs.cmd_promote, pns)
    expect(rc == 0 and "PROMOTED " in out, f"promote --target V13 succeeds (rc={rc}) {out.strip()[-200:]} {err.strip()[-200:]}")
    expect((task / vs.KEYS_FILE).is_file(), "validation-keys.json written")
    keys = json.loads((task / vs.KEYS_FILE).read_text(encoding="utf-8"))["cases"]
    expect(keys["V10"]["drivers"] == vs._driver_hash(cases["V10"], task), "keys file holds the current V10 driver hash")
    _st2, e2 = _view(task, repo, "HEAD")
    passing2 = _fresh_pass(e2)
    expect(len(passing2) == 13, f"committed view 13 fresh PASS after promote (got {passing2})")
    print("REPLAY-J60 promoted committed_pass=13")
    print("SUITE replay-j60 OK")


if __name__ == "__main__":
    main()
