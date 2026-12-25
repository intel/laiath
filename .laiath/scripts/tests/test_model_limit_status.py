# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Model-limit accept in `validation_status.py` (plan.md 13.1 A1-A4, 13.4 A15, WP2a).

Every record is written by `validation_status.py run` / `oracle-run` of the fixture module `_model_limit_fixture.py`
(the 2c driver is a fixture script printing the MCQ line contract). Every spawned process is one bounded script call;
the only repeat is the `wait` retry of the detach row, bounded by `range(3)`.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _model_limit_fixture as fx  # noqa: E402
from _model_limit_fixture import CASE_2B, CASE_2C, SCRIPTS  # noqa: E402


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _accept_ok(repo: Path, task: Path) -> None:
    rc, out, err = fx.accept(repo, task)
    assert rc == 0 and f"INTEGRITY-ACCEPTED model-limit:{CASE_2C}" in out, (rc, out, err)


def test_accept_model_limit_ok(tmp_path: Path) -> None:
    repo, task = fx.prepare(tmp_path)
    _accept_ok(repo, task)
    fail = fx.latest_record(task, CASE_2C)
    acc = fx.read_jsonl(task / "testset-integrity.jsonl")[-1]
    row = fx.read_jsonl(task / "oracle-runs.jsonl")[-1]
    assert acc["key"] == f"model-limit:{CASE_2C}"
    assert acc["sha"] == _sha(row["log"]) and acc["evidence"] == row["log"]
    assert acc["fail_log_sha"] == _sha(fail["artifact"]) and acc["run_ts"] == fail["timestamp"]
    st = fx.status(repo, task)
    e = fx.entry(st, CASE_2C)
    assert e["last_outcome"] == "FAIL" and e.get("fail_final") is True  # the record stays FAIL
    assert e["model_limit"] == {"evidence": row["log"], "run_ts": fail["timestamp"], "parity_case": CASE_2B}
    assert st["summary"]["model_limits"] == [CASE_2C]
    assert st["summary"]["gate_ready"] is True


def _append_fail(repo: Path, task: Path) -> None:
    rec = {**fx.latest_record(task, CASE_2C), "timestamp": "2999-01-01T00:00:00+00:00"}
    fx.run_vs(repo, "append", str(task), json.dumps(rec))


def _edit_fail_log(repo: Path, task: Path) -> None:
    with open(fx.latest_record(task, CASE_2C)["artifact"], "a", encoding="utf-8") as f:
        f.write("edited by hand\n")


_NO_MODEL_ID = {"parity_case": CASE_2B, "floor": 9, "oracle": {"cmd": "echo x"}}
_REFUSALS = [
    # (id, prepare kwargs, mutate, expected stderr token)
    ("empty-block", dict(block={}, do_oracle=False), None, "ML-NOT-ELIGIBLE"),
    ("no-model-id", dict(block=_NO_MODEL_ID, do_oracle=False), None, "ML-NOT-ELIGIBLE"),
    ("not-fail-final", dict(variants={"c": "pass"}, do_oracle=False, expect_fail=False), None, "ML-NOT-FAIL-FINAL"),
    ("appended-fail", {}, _append_fail, "ML-NOT-RUN-RECORD"),
    ("edited-log", {}, _edit_fail_log, "ML-LOG-EDITED"),
    ("hand-written-oracle-log", {}, "hand-oracle", "ML-EVIDENCE-MISMATCH"),
    ("rows-incomplete", dict(variants={"o": "rows=11"}), None, "ML-ROWS-INCOMPLETE"),
    ("n-error", dict(variants={"c": "err=1"}), None, "ML-NOT-SCORE-ONLY n_error"),
    ("marker", dict(variants={"c": "marker=q4"}), None, "ML-NOT-SCORE-ONLY marker"),
    ("finish", dict(variants={"c": "finish=q4"}), None, "ML-NOT-SCORE-ONLY finish"),
    ("f1-samples", dict(variants={"c": "f1=50"}), None, "ML-NOT-SCORE-ONLY f1_samples"),
    ("oracle-model", dict(variants={"o": "model=other/model"}), None, "ML-ORACLE-PROVENANCE"),
    ("oracle-proxy", dict(variants={"o": "proxy=1"}), None, "ML-ORACLE-PROVENANCE"),
    ("oracle-rc", dict(variants={"o": "rc=3"}), None, "ML-ORACLE-PROVENANCE"),
    ("parity-mismatch", dict(variants={"o": "flip=q3"}), None, "ML-PARITY-MISMATCH q3"),
    ("no-2b-pass", dict(variants={"b": "fail"}), None, "ML-NO-2B-PASS"),
    ("2b-proxy", dict(proxy_2b=True), None, "ML-2B-PROXY"),
]


@pytest.mark.parametrize("name,kwargs,mutate,token", _REFUSALS, ids=[r[0] for r in _REFUSALS])
def test_accept_refusals(tmp_path: Path, name, kwargs, mutate, token) -> None:
    repo, task = fx.prepare(tmp_path, **kwargs)
    evidence = None
    if not kwargs.get("do_oracle", True):
        evidence = str(repo / "no-oracle.log")
    elif mutate == "hand-oracle":
        hand = repo / "hand-oracle.log"  # same text as the real oracle log, but not written by `oracle-run`
        hand.write_text(Path(fx.oracle_log(task)).read_text(encoding="utf-8"), encoding="utf-8")
        evidence = str(hand)
    elif mutate is not None:
        evidence = fx.oracle_log(task)
        mutate(repo, task)
    rc, out, err = fx.accept(repo, task, evidence)
    assert rc == 2 and f"MODEL-LIMIT-REFUSED {token}" in err, (name, rc, out, err)
    assert "INTEGRITY-ACCEPTED" not in out
    assert not [r for r in fx.read_jsonl(task / "testset-integrity.jsonl") if str(r.get("key", "")).startswith("model-limit:")]


@pytest.mark.parametrize("mode", ["local", "detach", "gpu"])
def test_oracle_run_records(tmp_path: Path, monkeypatch, mode: str) -> None:
    if mode == "gpu":
        # a machine:gpu case goes through `_gpu_wrapped_cmd` (the routing of `cmd_run`); the wrapper is a recorder
        repo, task = fx.make_task(tmp_path, machine="gpu")
        sys.path.insert(0, str(SCRIPTS))
        import validation_status as vs
        seen: list = []
        monkeypatch.setattr(vs, "_ml_status_entry", lambda st, cid: {"state": "fresh", "fail_final": True})
        monkeypatch.setattr(vs, "_gpu_wrapped_cmd", lambda w, tag, role, cmd: (seen.append((w, cmd)) or cmd))
        monkeypatch.setenv("LAIATH_GPU_EXEC", "local")
        monkeypatch.chdir(repo)
        rc = vs.main(["oracle-run", str(task), CASE_2C])
        assert rc == 0 and len(seen) == 1 and seen[0][0] == "local" and "ml_driver.py o" in seen[0][1], (rc, seen)
    else:
        repo, task = fx.prepare(tmp_path, do_oracle=False)
        if mode == "local":
            rc, out, err = fx.oracle_run(repo, task)
            assert rc == 0 and "ORACLE-RUN" in out, (rc, out, err)
        else:
            rc, out, err = fx.oracle_run(repo, task, "--detach", "--max", "100")
            for _ in range(3):  # bounded wait retries
                if rc != 9:
                    break
                rc, out, err = fx.run_vs(repo, "wait", str(task), "--max", "100")
            assert rc == 0 and "WAIT-DONE" in out, (rc, out, err)
    rows = fx.read_jsonl(task / "oracle-runs.jsonl")
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == {"case", "commit", "ts", "log", "rc", "log_sha256"}
    assert row["case"] == CASE_2C and row["rc"] == 0 and row["commit"]
    assert Path(row["log"]).parent.name == CASE_2C and Path(row["log"]).name.startswith("oracle-")
    assert row["log_sha256"] == _sha(row["log"])
    assert "ORACLE-PROVENANCE" in Path(row["log"]).read_text(encoding="utf-8")


def test_oracle_run_refusals(tmp_path: Path) -> None:
    repo, task = fx.make_task(tmp_path)
    rc, out, err = fx.oracle_run(repo, task)  # not run yet: not FAIL-FINAL
    assert rc == 2 and "MODEL-LIMIT-REFUSED ML-NOT-FAIL-FINAL" in err, (rc, out, err)
    repo2, task2 = fx.make_task(tmp_path / "b", block={})
    rc, out, err = fx.oracle_run(repo2, task2)
    assert rc == 2 and "MODEL-LIMIT-REFUSED ML-NOT-ELIGIBLE" in err, (rc, out, err)


def _rerun(repo: Path, task: Path) -> None:
    fx.run_case(repo, task, CASE_2C)


def _edit_accepted_log_only(repo: Path, task: Path) -> None:
    _edit_fail_log(repo, task)


def _edit_accepted_log_then_rerun(repo: Path, task: Path) -> None:
    _edit_fail_log(repo, task)
    _rerun(repo, task)


def _preds_differ(repo: Path, task: Path) -> None:
    fx.set_variants(repo, {"c": "flip=q3"})
    _rerun(repo, task)


def _newer_pass(repo: Path, task: Path) -> None:
    fx.set_variants(repo, {"c": "pass"})
    _rerun(repo, task)


def _no_2b_pass(repo: Path, task: Path) -> None:
    (repo / "b.txt").write_text("v2\n", encoding="utf-8")  # the 2b case goes stale at HEAD
    fx.git(repo, "add", "b.txt")
    fx.git(repo, "commit", "-q", "-m", "b v2")
    _rerun(repo, task)


_HOLDS = [
    ("same-record", None, True),
    ("identical-newer-fail-with-2b-pass", _rerun, True),
    ("different-preds", _preds_differ, False),
    ("newer-pass", _newer_pass, False),
    ("no-2b-pass", _no_2b_pass, False),
    ("A15-accepted-log-edited", _edit_accepted_log_only, False),
    ("A15-accepted-log-edited-then-newer-fail", _edit_accepted_log_then_rerun, False),
]


@pytest.mark.parametrize("name,step,held", _HOLDS, ids=[h[0] for h in _HOLDS])
def test_hold_and_carry(tmp_path: Path, name, step, held: bool) -> None:
    repo, task = fx.prepare(tmp_path)
    _accept_ok(repo, task)
    accepted_ts = fx.latest_record(task, CASE_2C)["timestamp"]
    evidence = fx.oracle_log(task)
    if step is not None:
        step(repo, task)
    st = fx.status(repo, task)
    e = fx.entry(st, CASE_2C)
    if held:
        assert e["model_limit"] == {"evidence": evidence, "run_ts": accepted_ts, "parity_case": CASE_2B}, (name, e)
        assert e["last_outcome"] == "FAIL" and e.get("fail_final") is True
        assert st["summary"]["model_limits"] == [CASE_2C] and st["summary"]["gate_ready"] is True
    else:
        assert "model_limit" not in e, (name, e)
        assert st["summary"]["model_limits"] == [] and st["summary"]["gate_ready"] is False


def test_integrity_open_ignores_model_limit(tmp_path: Path) -> None:
    repo, task = fx.prepare(tmp_path)
    _accept_ok(repo, task)
    rc, out, err = fx.run_vs(repo, "integrity", str(task))
    assert "model-limit:" not in out, (rc, out, err)
    assert not [k for k in fx.status(repo, task)["integrity_pending"] if str(k).startswith("model-limit:")]


def _find_run_record(task: Path, case: str, writer: str) -> dict:
    recs = [r for n in ("validation-runs.jsonl", "validation-pending.jsonl") for r in fx.read_jsonl(task / n)
            if r.get("case") == case and r.get("writer") == writer]
    assert recs, (case, writer)
    return recs[-1]


def test_writer_stamp(tmp_path: Path) -> None:
    repo, task = fx.make_task(tmp_path)
    # (1) `run` stamps writer + log sha of its own log
    fx.run_case(repo, task, CASE_2B)
    rec = _find_run_record(task, CASE_2B, "run")
    assert rec["log_sha256"] == _sha(rec["artifact"])
    # (2) `append` with a given writer: run -> stored writer: append
    given = {"case": CASE_2B, "outcome": "PASS", "writer": "run", "log_sha256": "0" * 64}
    fx.run_vs(repo, "append", str(task), json.dumps(given))
    assert _find_run_record(task, CASE_2B, "append")["outcome"] == "PASS"
    assert not [r for n in ("validation-runs.jsonl", "validation-pending.jsonl") for r in fx.read_jsonl(task / n)
                if r.get("log_sha256") == "0" * 64 and r.get("writer") == "run"]
    # (3) a `run` on the working tree writes pending; `promote` keeps writer and log_sha256 verbatim
    (repo / "b.txt").write_text("v2\n", encoding="utf-8")  # uncommitted dep edit
    rc, out, err = fx.run_case(repo, task, CASE_2B)
    assert "uncommitted: pending" in out, (rc, out, err)
    pend = fx.read_jsonl(task / "validation-pending.jsonl")[-1]
    assert pend["writer"] == "run" and pend["log_sha256"] == _sha(pend["artifact"])
    rc, out, err = fx.run_vs(repo, "promote", str(task), "--target", CASE_2B)
    assert rc == 0 and "PROMOTED" in out, (rc, out, err)
    promoted = [r for r in fx.read_jsonl(task / "validation-runs.jsonl") if r.get("timestamp") == pend["timestamp"]]
    assert len(promoted) == 1 and promoted[0]["writer"] == "run" and promoted[0]["log_sha256"] == pend["log_sha256"]


def test_model_limit_edit_opens_def_item(tmp_path: Path) -> None:
    import validation_lint
    assert "model_limit" not in validation_lint._COSMETIC_KEYS
    assert "model_limit" not in validation_lint._HANDLED_KEYS
    repo, task = fx.make_task(tmp_path, block=None)  # a case with no block
    rc, out, err = fx.run_case(repo, task, CASE_2C)
    assert f"{CASE_2C} FAIL" in out, (rc, out, err)
    fx.write_testset(task, fx.testset_doc("default"))  # the block is added after the first record
    rc, out, err = fx.run_vs(repo, "integrity", str(task))
    assert f"INTEGRITY def:{CASE_2C} " in out and "field-changed:model_limit." in out, (rc, out, err)
