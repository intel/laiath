# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_status.py does not pin files outside the repo; old run records and status files that carry
`sources` / `source_dirs` / entry `ext_dirs` are read without error and those fields are ignored.

Synthetic git repos under `tmp_path`. Every spawned process is one bounded `validation_status.py` call
(no loops, no re-invocation).
"""
import json
import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent))

import _test_validation_status as T  # noqa: E402
import validation_status as vs  # noqa: E402


def _task(repo: Path, cases: list[tuple[str, str]], name: str = "pin-task") -> Path:
    """`cases`: (id, deps json list or "")."""
    task = repo / ".laiath" / "tasks" / name
    yaml = ""
    for cid, deps in cases:
        ev = f"    deps: {deps}" if deps else ""
        yaml += T._CASE_WITH_CMD_TMPL.format(cid=cid, cmd="echo ok", evidence=ev)
    T._testset_with_cases(task, yaml)
    return task


def _entries(status: dict) -> dict:
    return {e["id"]: e for slugs in status["taxonomy"].values() for es in slugs.values() for e in es}


def _status(repo: Path, task: Path, monkeypatch) -> dict:
    monkeypatch.chdir(repo)
    return vs._compute_status(task, repo, vs._load_testset(task), credit_pending=False)


def _runs(task: Path) -> list[dict]:
    p = task / "validation-runs.jsonl"
    assert p.is_file(), "no committed run record"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _run_ok(repo: Path, task: Path, cid: str) -> str:
    rc, out, err = T._run(repo, "run", str(task), cid)
    assert rc == 0 and f"{cid} PASS" in out, (rc, out, err)
    return err


def test_old_records_and_status_file_are_ignored(tmp_path, monkeypatch):
    repo = T._init_repo()
    task = _task(repo, [("S", "")])
    _run_ok(repo, task, "S")
    recs = []
    for r in _runs(task):
        r["sources"] = {"legacy_a": "deadbeef"}
        r["source_dirs"] = {"legacy_a": (tmp_path / "gone_checkout").as_posix()}
        recs.append(json.dumps(r))
    (task / "validation-runs.jsonl").write_text("\n".join(recs) + "\n", encoding="utf-8")
    st = _status(repo, task, monkeypatch)
    e = _entries(st)["S"]
    assert e["state"] == "fresh" and e["stale_reasons"] == [], e
    assert "ext_dirs" not in e and "sources" not in st, (e, list(st))
    # an old status file with a top-level `sources` key and an entry `ext_dirs`
    rc, out, err = T._run(repo, "build", str(task))
    assert rc == 0, (out, err)
    status_path = task / "validation-status.json"
    data = json.loads(status_path.read_text(encoding="utf-8"))
    data["sources"] = {"legacy_a": {"dir": "x", "origin": "testset", "sha": "deadbeef"}}
    for slugs in data["taxonomy"].values():
        for es in slugs.values():
            for en in es:
                en["ext_dirs"] = {"legacy_a": {"recorded": "x", "now": "y"}}
    status_path.write_text(json.dumps(data), encoding="utf-8")
    rc, out, err = T._run(repo, "summary", str(task))
    assert rc == 0, (rc, out, err)
    line = [l for l in out.splitlines() if l.startswith("VALIDATION_SUMMARY ")]
    assert len(line) == 1, out
    s = json.loads(line[0][len("VALIDATION_SUMMARY "):])
    assert s["file_current"] is True and s["outdated"] == [], s
    assert "SUMMARY-FILE-OUTDATED" not in out and "sources" not in s, (out, s)


def test_new_run_record_has_no_source_keys(tmp_path):
    repo = T._init_repo()
    task = _task(repo, [("S", "")])
    _run_ok(repo, task, "S")
    for r in _runs(task):
        assert "sources" not in r and "source_dirs" not in r, r


def test_abs_deps_note_printed_once(tmp_path, monkeypatch, capsys):
    repo = T._init_repo()
    dep = (tmp_path / "outside" / "x.py").as_posix()
    task = _task(repo, [("S", json.dumps([dep]))])
    vs._EXT_NOTES_PRINTED.clear()
    _status(repo, task, monkeypatch)
    _status(repo, task, monkeypatch)
    err = capsys.readouterr().err
    lines = [l for l in err.splitlines() if l.startswith("ABS-DEPS-UNPINNED")]
    assert lines == ["ABS-DEPS-UNPINNED 1: absolute testset deps are not pinned"], err


def test_pin_helpers_removed():
    for name in ("_ext_dirs", "_external_shas", "_gpu_runs_ext", "_export_ext_dirs"):
        assert not hasattr(vs, name), name
