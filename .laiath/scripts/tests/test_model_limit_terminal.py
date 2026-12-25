# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP2b: `validation_status.py terminal`, summary.terminal, the NEXT line after FAIL-FINAL, MODEL-LIMIT rows, the
epic gate and the sweep order (plan.md 13.1 A7/A10, 13.4 A14/A16). Built on the shared fixture of WP2a.

Every spawned process is one bounded script call (no loop, no re-invocation)."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _model_limit_fixture as fx  # noqa: E402
from _model_limit_fixture import CASE_2B, CASE_2C, SCRIPTS  # noqa: E402

sys.path.insert(0, str(SCRIPTS))
import validation_status as vs  # noqa: E402


def _head(repo: Path) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout.strip()


def _terminal(repo: Path, task: Path) -> tuple[int, str, str]:
    return fx.run_vs(repo, "terminal", str(task))


def _fail_final_task(tmp_path: Path) -> tuple[Path, Path]:
    """A task whose V15 (no model_limit block) is FAIL-FINAL at HEAD; each step is asserted."""
    repo, task = fx.make_task(tmp_path, block=None)
    for _ in range(2):  # a first FAIL allows one re-run: at most two runs make it final
        fx.run_case(repo, task, CASE_2C)
        if fx.entry(fx.status(repo, task), CASE_2C).get("fail_final"):
            break
    assert fx.entry(fx.status(repo, task), CASE_2C).get("fail_final") is True
    return repo, task


def _record_fail(repo: Path, task: Path, ids: str = CASE_2C) -> tuple[int, str]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "check_verdict.py"), "record", str(task), "--mode", "gate",
         "--sha", _head(repo), "--verdict", "fail", "--reason", f"VALIDATION_FAIL {ids}: engine cannot fix"],
        cwd=repo, capture_output=True, text=True, encoding="utf-8")
    return proc.returncode, proc.stdout + proc.stderr


def _patch_repo(monkeypatch, repo: Path) -> None:
    monkeypatch.setattr(vs, "get_repo_root", lambda: repo)


def test_terminal_outputs(tmp_path, monkeypatch, capsys):
    repo, task = _fail_final_task(tmp_path / "a")
    rc, out, _ = _terminal(repo, task)
    assert (rc, out.strip()) == (1, "TERMINAL NONE")  # FAIL-FINAL with no gate verdict
    rc, msg = _record_fail(repo, task)
    assert rc == 0, msg
    rc, out, err = _terminal(repo, task)
    assert rc == 0, (out, err)
    assert out.strip() == f"TERMINAL VALIDATION-FAIL {_head(repo)[:12]} {CASE_2C}"

    # model limit held: MODEL-LIMIT lines first, then exactly one TERMINAL line
    repo2, task2 = fx.prepare(tmp_path / "b")
    rc, out, _ = fx.accept(repo2, task2)
    assert rc == 0, out
    rc, out, err = _terminal(repo2, task2)
    lines = out.strip().splitlines()
    assert lines[0].startswith(f"MODEL-LIMIT {CASE_2C} evidence="), out
    assert len(lines) == 2 and lines[1].startswith("TERMINAL "), out
    assert rc == (0 if lines[1].startswith("TERMINAL GATE-CLEAR") else 1), (rc, out)

    # gate clear -> GATE-CLEAR exit 0 (status_now stubbed to a clear status)
    _patch_repo(monkeypatch, repo)
    monkeypatch.setattr(vs, "status_now", lambda d, ref="HEAD": {
        "head_commit": "a" * 40, "taxonomy": {}, "summary": {"gate_clear": True, "model_limits": []}})
    args = type("A", (), {"task_dir": str(task)})()
    assert vs.cmd_terminal(args) == 0
    assert capsys.readouterr().out.strip() == "TERMINAL GATE-CLEAR " + "a" * 12


def test_terminal_ignores_status_file(tmp_path):
    repo, task = _fail_final_task(tmp_path)
    p = task / "validation-status.json"
    st = json.loads(p.read_text(encoding="utf-8"))
    st["summary"]["terminal"] = "VALIDATION-FAIL"
    st["summary"]["terminal_ids"] = [CASE_2C]
    p.write_text(json.dumps(st), encoding="utf-8")
    rc, out, _ = _terminal(repo, task)
    assert (rc, out.strip()) == (1, "TERMINAL NONE")


@pytest.mark.parametrize("site", ["impact", "stale", "sweep"])
def test_fail_final_prints_next(tmp_path, site):
    repo, task = _fail_final_task(tmp_path)
    args = {"impact": ("impact", str(task), "--target", CASE_2C),
            "stale": ("run", str(task), "--stale", "--target", CASE_2C),
            "sweep": ("run", str(task), "--tier", "tier0")}[site]
    _rc, out, err = fx.run_vs(repo, *args)
    lines = out.splitlines()
    idx = [i for i, ln in enumerate(lines) if ln.strip() == f"FAIL-FINAL {CASE_2C}"]
    assert idx, (site, out, err)
    nxt = lines[idx[0] + 1]
    assert re.fullmatch(rf"NEXT: debug {CASE_2C} \S+; after debug returns CANNOT-FIX {CASE_2C}: "
                        rf"check CHECK-MODE: gate {_head(repo)[:12]}", nxt), nxt


def test_model_limit_row_not_red(tmp_path):
    repo, task = fx.prepare(tmp_path)
    rc, out, _ = fx.accept(repo, task)
    assert rc == 0, out
    _rc, out, err = fx.run_vs(repo, "impact", str(task), "--target", CASE_2C)
    assert f"MODEL-LIMIT {CASE_2C} evidence=" in out and "FAIL-FINAL" not in out, (out, err)
    assert "NEXT: debug" not in out
    rc, out, err = fx.run_vs(repo, "run", str(task), "--tier", "tier0")
    assert f"MODEL-LIMIT {CASE_2C} evidence=" in out, (out, err)
    assert "FAIL-FINAL" not in out and "TIER-GATED" not in out and "NEXT: debug" not in out, out
    assert rc == 0, (rc, out, err)


def test_epic_gate_accepts_model_limit(tmp_path):
    repo, task = fx.make_task(tmp_path)
    em = {"run": ["2c"], "final": False, "k": 1, "stage": "s1", "session": "quality"}
    testset = {"epic_items": {"2c": [CASE_2C]}}

    def entries(parity_outcome):
        return {
            CASE_2C: {"id": CASE_2C, "state": "fresh", "last_outcome": "FAIL", "fail_final": True,
                      "model_limit": {"parity_case": CASE_2B, "evidence": "x"}},
            CASE_2B: {"id": CASE_2B, "state": "fresh", "last_outcome": parity_outcome,
                      "fresh_pass_count": 1, "passes_needed": 1},
        }
    ok, summ = vs._epic_gate(em, task, repo, testset, entries("PASS"), {}, "h")
    assert ok is True and summ["run_items"] == {"2c": "model-limit"}, summ
    ok, summ = vs._epic_gate(em, task, repo, testset, entries("FAIL"), {}, "h")  # control: parity not PASS
    assert ok is False and summ["run_items"] == {"2c": "fail"}, summ


def test_terminal_malformed_verdicts(tmp_path, monkeypatch):
    repo, task = _fail_final_task(tmp_path)
    rc, msg = _record_fail(repo, task)
    assert rc == 0, msg
    _patch_repo(monkeypatch, repo)
    st = vs.status_now(task)
    assert st["summary"]["terminal"] == "VALIDATION-FAIL"  # control: the valid record gives a terminal
    assert st["summary"]["terminal_ids"] == [CASE_2C]
    vfile = task / "check-verdicts.jsonl"
    # (a) the import fails
    monkeypatch.setitem(sys.modules, "check_verdict", None)
    st = vs.status_now(task)
    assert st["summary"]["terminal"] is None and st["summary"]["terminal_ids"] == []
    monkeypatch.delitem(sys.modules, "check_verdict")
    # (b) a non-JSON line; the CLI prints NONE and no traceback
    with open(vfile, "a", encoding="utf-8") as fh:
        fh.write("{not json\n")
    st = vs.status_now(task)
    assert st["summary"]["terminal"] is None and st["summary"]["terminal_ids"] == []
    rc, out, err = _terminal(repo, task)
    assert (rc, out.strip()) == (1, "TERMINAL NONE") and "Traceback" not in err, (rc, out, err)


def test_sweep_runs_parity_first(tmp_path):
    def table_order(repo, task):
        _rc, out, err = fx.run_vs(repo, "run", str(task), "--tier", "tier0")
        rows = [ln.split()[0] for ln in out.splitlines() if re.match(r"^(V10|V15) tier0 \S+ \S+ ", ln)]  # the sweep table rows, not the per-case progress lines
        assert sorted(rows) == [CASE_2B, CASE_2C], (out, err)
        return rows
    repo, task = fx.make_task(tmp_path / "a")  # testset lists V15 (model_limit) before its parity case V10
    assert table_order(repo, task) == [CASE_2B, CASE_2C]
    repo, task = fx.make_task(tmp_path / "b", block=None)  # control: no model_limit block keeps the order
    assert table_order(repo, task) == [CASE_2C, CASE_2B]


def test_incident_replay(tmp_path):
    repo, task = fx.prepare(tmp_path)  # V15 7/12 FAIL, V10 PASS, oracle-run (engine == oracle)
    rc, out, _ = fx.accept(repo, task)
    assert rc == 0, out
    st = fx.status(repo, task)
    assert st["summary"]["gate_ready"] is True and st["summary"]["model_limits"] == [CASE_2C], st["summary"]
    ent = fx.entry(st, CASE_2C)
    assert ent["last_outcome"] == "FAIL" and ent["fail_final"] is True and ent["model_limit"]
    ok, summ = vs._epic_gate({"run": ["2c"], "final": False, "k": 1}, task, repo,
                             {"epic_items": {"2c": [CASE_2C]}}, vs._entries_by_id(st), st["taxonomy"], st["head_commit"])
    assert ok is True and summ["run_items"] == {"2c": "model-limit"}, summ
    rc, out, _ = _terminal(repo, task)
    assert out.splitlines()[0].startswith(f"MODEL-LIMIT {CASE_2C} evidence=")
