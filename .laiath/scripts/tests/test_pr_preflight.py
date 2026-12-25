# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""pr_preflight: closed ASK set, GAP vs ASK split, confirm binding, env record, fix allowlist.

Hand-written temp task dirs; every process spawn goes through the monkeypatched `pr_preflight._run`
(no pip, cargo or git runs, no network, no GPU). No loops beyond fixed lists.
"""
import hashlib
import json
import os
import shlex
import struct
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import pr_preflight as pp  # noqa: E402

HEAD = "a" * 40


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")


class Fake:
    """Stands in for pr_preflight._run: records every argv, answers from a table."""

    def __init__(self, **o):
        self.calls = []
        self.o = o

    def __call__(self, argv, cwd=None, env=None, timeout=0):
        self.calls.append(list(argv))
        if "ls-files" in argv:
            return 0, "\n".join(self.o.get("files", []))
        if "import yaml, jsonschema" in argv:
            return self.o.get("py_rc", 0), ""
        if argv[:2] == ["cargo", "fetch"]:
            return self.o.get("cargo_rc", 0), self.o.get("cargo_out", "")
        return 0, ""


def _gguf(path: Path, file_type: int) -> None:
    key = b"general.file_type"
    body = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 1)
    body += struct.pack("<Q", len(key)) + key + struct.pack("<I", 4) + struct.pack("<I", file_type)
    path.write_bytes(body)


def _w(p: Path, obj) -> None:
    p.write_text(json.dumps(obj), encoding="utf-8")


def _task(tmp_path, *, models=True, confirm=True, host="local", diff="", testset="", ft=15, cands=(),
          failures=()):
    t = tmp_path / "task"
    t.mkdir()
    wt = tmp_path / "wt"
    (wt / "laiath").mkdir(parents=True)
    _w(t / "task.json", {"meta": {"task_type": "pr-review"}})
    _w(t / "pr-intake.json", {"head_sha": HEAD, "worktree": str(wt)})
    if diff:
        (t / "pr.diff").write_text(diff, encoding="utf-8")
    if testset:
        (t / "validation-testset.yaml").write_text(testset, encoding="utf-8")
    if host:
        _w(t / "host-ready.json", {"target": {"os": "linux", "exec": host, "ref": "local" if host == "local" else "box1",
                                              "source": "test"}})
    rec = {"schema": "laiath.model-source/v1", "endpoint": "https://hf-mirror.com", "models": [],
           "failures": list(failures)}
    if models:
        mdir = t / "model-source" / "m"
        mdir.mkdir(parents=True)
        cfg = mdir / "config.json"
        cfg.write_text("{}", encoding="utf-8")
        g = tmp_path / "m.gguf"
        _gguf(g, ft)
        rec["models"].append({
            "name": "m", "given": "https://hf-mirror.com/o/r", "configs": [{
                "name": "config.json", "path": "model-source/m/config.json",
                "sha256": hashlib.sha256(cfg.read_bytes()).hexdigest()}],
            "gguf": {"path": str(g), "sha256": hashlib.sha256(g.read_bytes()).hexdigest()},
            "gguf_candidates": [{"name": c, "size": 1, "url": "u"} for c in cands],
            "gguf_local_candidates": [], "needs": []})
    if models or failures:
        _w(t / "model-source.json", rec)
    if confirm:
        assert pp.confirm(t, "confirm", "yes run it", "ask") == 0
    return t


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(pp, "_run", f)
    monkeypatch.setattr(pp, "_find_tool", lambda n: (f"/opt/oneapi/{n}", False))
    return f


def _ids(items):
    return [i[0] for i in items]


def test_ask_ids_closed_set(tmp_path, fake):
    assert pp.ASK_IDS == ("run-confirm", "model-source", "gguf-source", "config-source", "target-box",
                          "fix-publish")
    t = _task(tmp_path, models=False, confirm=False, host="", diff="+use decision_config.json\n")
    asks, gaps = pp.check(t, "r4")
    assert asks
    for i in _ids(asks):
        assert i.split(":")[0] in pp.ASK_IDS
    assert {"model-source", "run-confirm", "target-box"} <= set(_ids(asks))


def test_env_gap_is_never_ask(tmp_path, monkeypatch):
    f = Fake(py_rc=1, cargo_rc=101, cargo_out="the lock file needs to be updated but --locked was passed")
    monkeypatch.setattr(pp, "_run", f)
    monkeypatch.setattr(pp, "_find_tool", lambda n: (None, False) if n != "cargo" else ("/c/cargo", True))
    t = _task(tmp_path)
    asks, gaps = pp.check(t, "r4")
    assert asks == []
    g = set(_ids(gaps))
    assert {"py-deps", "oneapi-tools", "cargo-lock-stale"} <= g
    assert "llguidance" not in g
    assert "cargo-fetch" not in g
    row = next(x for x in gaps if x[0] == "cargo-lock-stale")
    assert row[2] == pp.LOCK_FIX
    # a plain cargo failure is cargo-fetch, still no ASK
    f2 = Fake(cargo_rc=101, cargo_out="network unreachable")
    monkeypatch.setattr(pp, "_run", f2)
    asks, gaps = pp.check(t, "r4")
    assert asks == [] and "cargo-fetch" in _ids(gaps)


def test_ask_only_for_decisions(tmp_path, fake):
    fail = {"name": "m", "given": "https://hf-mirror.com/o/r", "ts": "t"}
    # (a) network failure and proxy 403 -> GAP, zero ASK
    for row in ({"status": None, "kind": "network", "detail": "https://hf-mirror.com/api: timed out"},
                {"status": 403, "kind": "http", "detail": "https://hf-mirror.com/api: proxy denied"}):
        d = tmp_path / f"a{row['kind']}"
        d.mkdir()
        asks, gaps = pp.check(_task(d, models=False, failures=[dict(fail, **row)]), "r1")
        assert "model-source-fetch" in _ids(gaps)
        assert not [a for a in asks if a[0] == "model-source"]
    # (b) 404 / 401 -> ASK model-source naming status and URL
    for st in (404, 401):
        d = tmp_path / f"b{st}"
        d.mkdir()
        row = dict(fail, status=st, kind="http", detail=f"https://hf-mirror.com/api/models/o/r: HTTP {st}")
        asks, gaps = pp.check(_task(d, models=False, failures=[row]), "r1")
        q = [a for a in asks if a[0] == "model-source"]
        assert len(q) == 1 and str(st) in q[0][1] and "https://hf-mirror.com/api/models/o/r" in q[0][1]
        assert "model-source-fetch" not in _ids(gaps)
    # (c) no record and no failure -> ASK model-source
    d = tmp_path / "c"
    d.mkdir()
    asks, _ = pp.check(_task(d, models=False), "r1")
    assert "model-source" in _ids(asks)
    # (d) PR-named configs: shipped / directory part / recorded -> no ASK; unknown decision_config.json -> ASK
    d = tmp_path / "d"
    d.mkdir()
    fake.o["files"] = ["tsconfig.json", "pkg/shipped.json"]
    diff = ("+++ b/x\n+import tsconfig.json\n+.laiath/foo_config.json\n+see config.json\n+shipped.json\n"
            "+load decision_config.json\n")
    asks, _ = pp.check(_task(d, diff=diff), "r1")
    cfg = [a[0] for a in asks if a[0].startswith("config-source")]
    assert cfg == ["config-source:decision_config.json"]


def test_quant_candidate_is_gap_fix(tmp_path, fake):
    ts = ("cases:\n  - id: V1\n    reach: [feature:quant-q8-0]\n"
          "  - id: V2\n    reach: [feature:quant-q4-k-m]\n")
    t = _task(tmp_path, ft=15, testset=ts, cands=["M-Q4_K_M.gguf", "M-Q8_0.gguf"])
    asks, gaps = pp.check(t, "r4")
    q = [g for g in gaps if g[0].startswith("model-quant")]
    assert [g[0] for g in q] == ["model-quant:q8-0"]   # q4 is recorded (file type 15)
    assert "model_source.py intake" in q[0][2] and "--name m-q8-0" in q[0][2] and "--gguf-file M-Q8_0.gguf" in q[0][2]
    assert asks == []
    assert pp.unavailable_quants(t) == []   # q4 recorded, q8 has a candidate
    # no candidate -> neither GAP nor ASK
    d = tmp_path / "n"
    d.mkdir()
    nt = _task(d, ft=15, testset=ts, cands=["M-Q4_K_M.gguf"])
    asks, gaps = pp.check(nt, "r4")
    assert not [g for g in gaps if g[0].startswith("model-quant")] and asks == []
    assert pp.unavailable_quants(nt) == ["q8-0"]
    e = tmp_path / "e"
    e.mkdir()
    assert pp.unavailable_quants(e) == []   # no model-source.json
    # a quant mention in free text (why:) is not a reach key: no GAP
    w = tmp_path / "w"
    w.mkdir()
    why_ts = ("cases:\n  - id: V1\n    why: compare against quant-q8-0 behaviour\n"
              "    reach: [feature:other]\n")
    asks, gaps = pp.check(_task(w, ft=15, testset=why_ts, cands=["M-Q8_0.gguf"]), "r4")
    assert not [g for g in gaps if g[0].startswith("model-quant")] and asks == []
    # the same quant in a case's reach keys does open the GAP
    r = tmp_path / "r"
    r.mkdir()
    reach_ts = "cases:\n  - id: V1\n    reach: [feature:quant-q8-0]\n"
    asks, gaps = pp.check(_task(r, ft=15, testset=reach_ts, cands=["M-Q8_0.gguf"]), "r4")
    assert [g[0] for g in gaps if g[0].startswith("model-quant")] == ["model-quant:q8-0"]


def test_confirm_binds_head(tmp_path, fake):
    t = _task(tmp_path, confirm=False)
    assert "run-confirm" in _ids(pp.check(t, "r1")[0])
    assert pp.confirm(t, "confirm", "   ", "ask") == 2          # empty quote refused
    assert pp.confirm(t, "confirm", "go ahead", "start-prompt") == 0
    assert "run-confirm" not in _ids(pp.check(t, "r1")[0])
    rec = json.loads((t / "pr-run-confirm.json").read_text(encoding="utf-8"))
    assert rec["head_sha"] == HEAD and rec["schema"] == "laiath.pr-run-confirm/v1" and rec["source"] == "start-prompt"
    _w(t / "pr-intake.json", {"head_sha": "b" * 40, "worktree": str(tmp_path / "wt")})
    assert "run-confirm" in _ids(pp.check(t, "r1")[0])


def _fork_intake(t, tmp_path, cross, head=HEAD):
    _w(t / "pr-intake.json", {"head_sha": head, "worktree": str(tmp_path / "wt"), "number": 7,
                              "head_ref": "feat", "head_repo": "c/r", "base_repo": "org/repo",
                              "cross_repository": cross, "maintainer_can_modify": True})


def test_fix_publish_ask_and_confirm(tmp_path, fake, monkeypatch):
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    t = _task(tmp_path)
    assert "fix-publish" not in _ids(pp.check(t, "r1")[0])        # unknown mode: nothing to ask
    _fork_intake(t, tmp_path, False)
    asks = {a[0]: a for a in pp.check(t, "r1")[0]}
    q = asks["fix-publish"]
    assert "to PR #7 branch feat" in q[1] and "comment on / close PR #7" in q[1]
    assert "publish-confirm" in q[2] and "--source ask" in q[2] and "allow|decline" in q[2]
    _fork_intake(t, tmp_path, True)
    assert "as a new PR in org/repo" in {a[0]: a for a in pp.check(t, "r1")[0]}["fix-publish"][1]
    # start-prompt record: no ask afterwards; file binds PR and head
    assert pp.publish_confirm(t, "allow", "   ", "start-prompt") == 2
    assert pp.publish_confirm(t, "allow", "FIX-PUBLISH: yes", "start-prompt") == 0
    rec = json.loads((t / "pr-publish-confirm.json").read_text(encoding="utf-8"))
    assert rec["pr_number"] == 7 and rec["head_sha"] == HEAD and rec["mode"] == "new-pr"
    assert rec["answer"] == "allow" and rec["source"] == "start-prompt"
    assert rec["schema"] == "laiath.pr-publish-confirm/v1"
    assert "fix-publish" not in _ids(pp.check(t, "r1")[0])
    # missing PR number / head -> refused
    _w(t / "pr-intake.json", {"head_sha": HEAD, "worktree": str(tmp_path / "wt")})
    assert pp.publish_confirm(t, "allow", "x", "ask") == 2
    # headless: no ASK, and the headless source needs the env
    _fork_intake(t, tmp_path, False)
    (t / "pr-publish-confirm.json").unlink()
    assert pp.publish_confirm(t, "allow", "x", "headless") == 2
    assert not (t / "pr-publish-confirm.json").exists()
    monkeypatch.setenv("LAIATH_HEADLESS_GOAL", "1")
    assert "fix-publish" not in _ids(pp.check(t, "r1")[0])
    assert pp.main(["publish-confirm", str(t), "--answer", "allow", "--quote", "run", "--source", "headless"]) == 0
    assert json.loads((t / "pr-publish-confirm.json").read_text(encoding="utf-8"))["mode"] == "push"


def test_publish_confirm_binds_original_head(tmp_path, fake, monkeypatch):
    monkeypatch.delenv("LAIATH_HEADLESS_GOAL", raising=False)
    t = _task(tmp_path)
    _fork_intake(t, tmp_path, False)
    rec_path = t / "pr-publish-confirm.json"
    # no pr-fix.json: the intake head
    assert pp.publish_confirm(t, "allow", "x", "ask") == 0
    assert json.loads(rec_path.read_text(encoding="utf-8"))["head_sha"] == HEAD
    # the intake head moved to a fix head: the original head is bound
    ORIG, FIXH = "c" * 40, "d" * 40
    c1 = json.loads((t / "pr-intake.json").read_text(encoding="utf-8"))
    c1["head_sha"] = FIXH
    _w(t / "pr-intake.json", c1)
    _w(t / "pr-fix.json", {"original_head_sha": ORIG})
    assert pp.publish_confirm(t, "allow", "x", "ask") == 0
    assert json.loads(rec_path.read_text(encoding="utf-8"))["head_sha"] == ORIG
    # pr-fix.json without original_head_sha: falls back to the intake head
    _w(t / "pr-fix.json", {})
    assert pp.publish_confirm(t, "allow", "x", "ask") == 0
    assert json.loads(rec_path.read_text(encoding="utf-8"))["head_sha"] == FIXH
    # headless source without the env is still refused
    assert pp.publish_confirm(t, "allow", "x", "headless") == 2


def test_confirm_fix_round(tmp_path, fake):
    t = _task(tmp_path, confirm=False)
    NEW = "b" * 40
    assert pp.confirm(t, "confirm", "yes run it", "fix-round", carried_from=HEAD) == 2   # no confirm yet
    assert pp.confirm(t, "confirm", "yes run it", "ask") == 0
    assert pp.confirm(t, "confirm", "yes run it", "fix-round", carried_from=HEAD) == 2   # no pr-fix.json
    _w(t / "pr-fix.json", {"original_head_sha": HEAD, "rounds": [{"n": 1, "fix_head": NEW}]})
    _w(t / "pr-intake.json", {"head_sha": NEW, "worktree": str(tmp_path / "wt")})
    assert pp.confirm(t, "confirm", "other words", "fix-round", carried_from=HEAD) == 2  # other quote
    assert pp.confirm(t, "confirm", "yes run it", "fix-round", carried_from="c" * 40) == 2  # other head
    assert pp.confirm(t, "decline", "yes run it", "fix-round", carried_from=HEAD) == 2   # never carried
    assert json.loads((t / "pr-run-confirm.json").read_text(encoding="utf-8"))["head_sha"] == HEAD  # untouched
    assert pp.confirm(t, "confirm", "yes run it", "fix-round", carried_from=HEAD) == 0
    rec = json.loads((t / "pr-run-confirm.json").read_text(encoding="utf-8"))
    assert rec["head_sha"] == NEW and rec["carried_from"] == HEAD and rec["source"] == "fix-round"
    # carried_from must be the original head or a round fix_head
    _w(t / "pr-fix.json", {"original_head_sha": "d" * 40, "rounds": []})
    assert pp.confirm(t, "confirm", "yes run it", "fix-round", carried_from=NEW) == 2


def test_decline_is_gap(tmp_path, fake):
    t = _task(tmp_path, confirm=False)
    assert pp.confirm(t, "decline", "no", "ask") == 0
    asks, gaps = pp.check(t, "r1")
    assert "run-confirm" not in _ids(asks)
    row = next(g for g in gaps if g[0] == "run-declined")
    assert "R4 and R5 are skipped" in row[2] and "scored static-only" in row[2]
    assert "INCOMPLETE-HUMAN" not in row[2]


def test_confirm_quote_dash_led_cli(tmp_path, fake):
    # the user's words go in `--quote '<answer>'`: a dash-led quote is recorded verbatim, an empty one refused (exit 2)
    t = _task(tmp_path, confirm=False)
    assert pp.main(["confirm", str(t), "--answer", "confirm", "--quote", "-- yes, go", "--source", "ask"]) == 0
    assert json.loads((t / "pr-run-confirm.json").read_text(encoding="utf-8"))["quote"] == "-- yes, go"
    assert pp.main(["confirm", str(t), "--answer", "confirm", "--quote", "", "--source", "ask"]) == 2


def test_target_unnamed_asks(tmp_path, fake):
    for host in ("", "unnamed"):
        d = tmp_path / ("h" + (host or "none"))
        d.mkdir()
        asks, _ = pp.check(_task(d, host=host), "r1")
        assert "target-box" in _ids(asks)
    d = tmp_path / "ok"
    d.mkdir()
    assert "target-box" not in _ids(pp.check(_task(d, host="local"), "r1")[0])


def test_pr_named_config_missing_asks(tmp_path, fake):
    t = _task(tmp_path, diff="+++ b/f\n+x = 'decision_config.json'\n-old_config.json\n")
    asks, _ = pp.check(t, "r1")
    names = [a[0] for a in asks if a[0].startswith("config-source")]
    assert names == ["config-source:decision_config.json"]    # removed lines are not PR-named
    assert pp.main(["check", str(t), "--for", "r1"]) == 1


def test_ask_lines_name_record_command(tmp_path, fake, capsys):
    ms = "python .laiath/scripts/model_source.py"
    rel = ".laiath/tasks/x"
    # five ids: run-confirm, target-box, config-source (PR-named), model-source (none recorded)
    t = _task(tmp_path, models=False, confirm=False, host="", diff="+use decision_config.json\n")
    asks, _ = pp.check(t, "r1", rel)
    assert {"model-source", "run-confirm", "target-box"} <= set(_ids(asks))
    # gguf-source:<n> and config-source:<n> from a recorded model with needs; PR-named config on a model task
    d = tmp_path / "g"
    d.mkdir()
    tg = _task(d, diff="+use decision_config.json\n")
    rec = json.loads((tg / "model-source.json").read_text(encoding="utf-8"))
    rec["models"][0]["gguf"] = None
    rec["models"][0]["needs"] = ["gguf-source"]
    _w(tg / "model-source.json", rec)
    asks_g, _ = pp.check(tg, "r1", rel)
    assert "gguf-source:m" in _ids(asks_g) and "config-source:decision_config.json" in _ids(asks_g)
    d2 = tmp_path / "c"
    d2.mkdir()
    tc = _task(d2)
    rec = json.loads((tc / "model-source.json").read_text(encoding="utf-8"))
    rec["models"][0]["configs"] = []
    rec["models"][0]["needs"] = ["config-source"]
    _w(tc / "model-source.json", rec)
    asks_c, _ = pp.check(tc, "r1", rel)
    assert "config-source:m" in _ids(asks_c)
    want = {
        "run-confirm": f"python .laiath/scripts/pr_preflight.py confirm {rel} --answer confirm|decline "
                       "--quote '<answer>' --source ask",
        "model-source": f"{ms} intake {rel} '<answer>'",
        "gguf-source:m": f"{ms} intake {rel} https://hf-mirror.com/o/r --name m --gguf '<answer>'",
        "config-source:m": f"{ms} add-config {rel} m '<answer>'",
        "config-source:decision_config.json": f"{ms} add-config {rel} decision_config.json '<answer>'",
        "target-box": f"python .laiath/scripts/pr_preflight.py target {rel} --answer '<answer>'",
    }
    seen = {}
    for a in asks + asks_g + asks_c:
        seen[a[0]] = a
    assert set(want) <= set(seen), set(want) - set(seen)
    for k, cmd in want.items():
        assert seen[k][2] == cmd, (k, seen[k])
        assert " | record:" not in seen[k][1]
    # the printed line ends with the record suffix, and the id/question part precedes it
    assert pp.main(["check", str(t), "--for", "r1"]) == 1
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("ASK ")]
    assert lines
    for ln in lines:
        head, sep, rec_cmd = ln.partition(" | record: ")
        assert sep and rec_cmd.startswith("python .laiath/scripts/"), ln
    tb = next(ln for ln in lines if ln.startswith("ASK target-box "))
    assert tb.endswith(f"pr_preflight.py target {shlex.quote(str(t))} --answer '<answer>'")
    # running the target-box command's effect (host-ready.json with exec=local) removes the ASK
    _w(t / "host-ready.json", {"target": {"os": "linux", "exec": "local", "ref": "local", "source": "answer"}})
    assert "target-box" not in _ids(pp.check(t, "r1", rel)[0])


def test_failure_ask_records_by_name(tmp_path, fake):
    rel = ".laiath/tasks/x"
    fail = {"name": "Qwen-Bad", "given": "https://hf-mirror.com/o/Qwen-Bad", "ts": "t", "status": 404, "kind": "http",
            "detail": "https://hf-mirror.com/api/models/o/Qwen-Bad: HTTP 404"}
    t = _task(tmp_path, models=False, failures=[fail])
    asks, _ = pp.check(t, "r1", rel)
    q = [a for a in asks if a[0] == "model-source"]
    assert len(q) == 1
    assert q[0][2].endswith("--name Qwen-Bad"), q[0][2]
    assert q[0][2] == ("python .laiath/scripts/model_source.py intake .laiath/tasks/x '<answer>' --name Qwen-Bad")
    # the answer's effect (model_source intake --name removes the failure row by name, records the model): no ASK
    rec = json.loads((t / "model-source.json").read_text(encoding="utf-8"))
    rec["failures"] = []
    rec["models"] = [{"name": "Qwen-Bad", "given": "x", "configs": [], "gguf": None, "needs": ["config-source"]}]
    _w(t / "model-source.json", rec)
    assert not [a for a in pp.check(t, "r1", rel)[0] if a[0] == "model-source"]
    # negative control: the old command shape (no --name) leaves the failure row, so the ASK repeats
    rec["failures"] = [fail]
    rec["models"] = [{"name": "Qwen-Good", "given": "y", "configs": [], "gguf": None, "needs": ["config-source"]}]
    _w(t / "model-source.json", rec)
    assert [a for a in pp.check(t, "r1", rel)[0] if a[0] == "model-source"]


def _host_writer(monkeypatch, task_dir, items):
    """Stands in for `_run`: records argv; a host_ready.py call writes host-ready.json from its --exec spec."""
    calls = []

    def run(argv, cwd=None, env=None, timeout=0):
        calls.append(list(argv))
        spec = argv[argv.index("--exec") + 1]
        kind, _, ref = spec.partition(":")
        # host_ready.build_record appends the controller items: git always, ssh ok for a remote spec
        ctrl = [{"id": "git", "status": "ok"}] + ([{"id": "ssh", "status": "ok"}] if kind != "local" else [])
        _w(task_dir / "host-ready.json", {"target": {"os": "linux", "exec": kind, "ref": ref or "local", "source": "--exec"},
                                          "items": items + ctrl})
        return 0, "host_ready: wrote"
    monkeypatch.setattr(pp, "_run", run)
    return calls


def test_target_answer_routes(tmp_path, monkeypatch, capsys):
    t = tmp_path / "tk"
    t.mkdir()
    ok = [{"id": "cargo", "status": "ok"}]
    calls = _host_writer(monkeypatch, t, ok)
    assert pp.main(["target", str(t), "--answer", "local"]) == 0
    assert calls[-1][-2:] == ["--exec", "local"]
    assert pp.main(["target", str(t), "--answer", "my-gpu-box"]) == 0
    assert calls[-1][-2:] == ["--exec", "remote:my-gpu-box"]
    rec = json.loads((t / "host-ready.json").read_text(encoding="utf-8"))
    assert rec["target"]["answer"] == "my-gpu-box"
    assert pp.main(["target", str(t), "--answer", "remote:u@h"]) == 0
    assert calls[-1][-2:] == ["--exec", "remote:u@h"]
    # refused answers: exit 2, _run not called, no host-ready.json
    r = tmp_path / "refused"
    r.mkdir()
    calls2 = _host_writer(monkeypatch, r, ok)
    capsys.readouterr()
    for bad in ("ssh my box", "-oProxy", "", "{x}", "remote:-o"):
        assert pp.main(["target", str(r), "--answer", bad]) == 2
        assert "PR-TARGET-REFUSED" in capsys.readouterr().out
    assert calls2 == [] and not (r / "host-ready.json").exists()
    # remote box with every item unknown: exit 3, PR-TARGET-UNREACHABLE, check gives the GAP and no target-box ASK
    u = tmp_path / "unreach"
    u.mkdir()
    _host_writer(monkeypatch, u, [{"id": "cargo", "status": "unknown"}])
    capsys.readouterr()
    assert pp.main(["target", str(u), "--answer", "my-gpu-box"]) == 3
    assert "PR-TARGET-UNREACHABLE" in capsys.readouterr().out
    _w(u / "pr-intake.json", {"head_sha": HEAD, "worktree": str(tmp_path / "wt")})
    monkeypatch.setattr(pp, "_run", Fake())
    asks, gaps = pp.check(u, "r1", ".laiath/tasks/x")
    assert "target-unreachable" in _ids(gaps) and "target-box" not in _ids(asks)


def test_unreachable_from_real_record(tmp_path, fake):
    import exec_adapter
    import host_ready

    def gaps_for(sub, rec):
        t = _task(tmp_path / sub, host="")
        _w(t / "host-ready.json", rec)
        return t, _ids(pp.check(t, "r1", ".laiath/tasks/x")[1])

    for sub, target in (("remote", exec_adapter.make_target("remote:nohost")),
                        ("wrapper", exec_adapter.from_gpu_exec("my-gpu-box"))):
        (tmp_path / sub).mkdir()
        rec = host_ready.build_record(target, "--exec", "unknown", "", "", sub == "remote",
                                      have_ssh=True, have_git=True)
        # the real record holds ok controller items (git, ssh) and no probed ok item
        assert any(i["id"] == "git" and i["status"] == "ok" for i in rec["items"])
        t, gaps = gaps_for(sub, rec)
        assert not pp._has_ok_item(t)
        assert "target-unreachable" in gaps
    # positive control: one probed ok line makes the box reachable
    (tmp_path / "probed").mkdir()
    rec = host_ready.build_record(exec_adapter.make_target("remote:nohost"), "--exec", "unknown",
                                  "PROBE cargo ok /usr/bin/cargo\n", "", True, have_ssh=True, have_git=True)
    t, gaps = gaps_for("probed", rec)
    assert pp._has_ok_item(t)
    assert "target-unreachable" not in gaps


def test_record_commands_shell_safe(tmp_path, fake):
    given = "C:/my models/x"
    name = "a&b"
    t = _task(tmp_path, models=False, confirm=False, host="")
    rec = json.loads((t / "model-source.json").read_text(encoding="utf-8")) if (t / "model-source.json").exists() else {
        "schema": "laiath.model-source/v1", "endpoint": "https://hf-mirror.com", "failures": []}
    rec["models"] = [{"name": name, "given": given, "configs": [{"name": "config.json", "path": "p", "sha256": "0" * 64}],
                      "gguf": None, "needs": ["gguf-source"]}]
    _w(t / "model-source.json", rec)
    asks, _ = pp.check(t, "r1", ".laiath/tasks/x")
    cmd = next(a[2] for a in asks if a[0] == f"gguf-source:{name}")
    parts = shlex.split(cmd)
    assert given in parts and name in parts and parts[-1] == "<answer>"
    # the documented substitution: user words inside the quotes, each ' written as '\''
    words = "it's a&b"
    sub = cmd.replace("'<answer>'", "'" + words.replace("'", "'\\''") + "'")
    assert shlex.split(sub)[-1] == words
    assert words in shlex.split(sub)


def test_extra_config_recorded_no_ask(tmp_path, fake):
    t = _task(tmp_path, diff="+++ b/f\n+x = 'decision_config.json'\n")
    assert "config-source:decision_config.json" in _ids(pp.check(t, "r1")[0])
    rec = json.loads((t / "model-source.json").read_text(encoding="utf-8"))
    rec["extra_configs"] = [{"name": "decision_config.json", "path": "model-source/decision_config.json/decision_config.json",
                             "sha256": "0" * 64}]
    _w(t / "model-source.json", rec)
    assert not [a for a in pp.check(t, "r1")[0] if a[0].startswith("config-source")]
    # recorded under a different entry name: the basename of its path still drops it
    rec["extra_configs"][0]["name"] = "dc"
    _w(t / "model-source.json", rec)
    assert not [a for a in pp.check(t, "r1")[0] if a[0].startswith("config-source")]


def test_env_record_local_sync(tmp_path, fake):
    t = _task(tmp_path, host="local")
    rec = pp.write_env(t)
    assert rec["schema"] == "laiath.pr-run-env/v1"
    e = rec["env"]
    assert e["LAIATH_GPU_EXEC"] == "local"
    assert "local_sync.py" in e["LAIATH_GPU_SYNC"] and Path(sys.executable).as_posix() in e["LAIATH_GPU_SYNC"]
    assert e["LAIATH_GPU_PROBE"].endswith("sycl-ls")
    assert e["PYTHONUTF8"] == "1" and e["PYTHONIOENCODING"] == "utf-8"
    assert rec["path_prepend"]
    on_disk = json.loads((t / "pr-run-env.json").read_text(encoding="utf-8"))
    assert on_disk["env"] == e
    # remote target: wrapper string, no LAIATH_GPU_SYNC
    d = tmp_path / "r"
    d.mkdir()
    rt = _task(d, host="remote")
    e2 = pp.write_env(rt)["env"]
    assert e2["LAIATH_GPU_EXEC"] == pp.exec_adapter.to_gpu_exec("remote:box1") and "LAIATH_GPU_SYNC" not in e2  # HG-008
    # r4 check rewrites the record
    os.remove(t / "pr-run-env.json")
    pp.check(t, "r4")
    assert (t / "pr-run-env.json").is_file()


def test_env_record_remote_hooks(tmp_path, fake, monkeypatch):
    """HG-004: exec=remote writes LAIATH_GPU_SYNC (task-local box_stage.py --sync, run locally) and a box-side
    LAIATH_GPU_PROBE (in_box.sh from the trusted copy); the controller sycl-ls path is not used for a remote box."""
    monkeypatch.setattr(pp, "TRUSTED_ROOT", tmp_path)
    t = _task(tmp_path, host="remote")
    (t / "scenarios").mkdir()
    (t / "scenarios" / "box_stage.py").write_text("print('x')\n", encoding="utf-8")
    (t / "scenarios" / "in_box.sh").write_text("echo x\n", encoding="utf-8")
    rec = pp.write_env(t)
    e = rec["env"]
    assert e["LAIATH_GPU_EXEC"] == ("ssh -o BatchMode=yes box1 "  # HG-008: env.sh prefix of exec_adapter.to_gpu_exec
                                    "'[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh >/dev/null 2>&1;'")
    sync = shlex.split(e["LAIATH_GPU_SYNC"])
    assert sync[0] == Path(sys.executable).as_posix() and sync[1:] == [
        (t / "scenarios" / "box_stage.py").resolve().as_posix(), "--sync"], sync
    assert e["LAIATH_GPU_PROBE"] == f"bash {tmp_path.resolve().as_posix()}/task/scenarios/in_box.sh -- sycl-ls"
    assert "/opt/oneapi" not in e["LAIATH_GPU_PROBE"]
    assert rec["evidence"]["remote_hooks"] == ["LAIATH_GPU_PROBE", "LAIATH_GPU_SYNC"]
    _, gaps = pp.check(t, "r4")
    assert "remote-hook" not in _ids(gaps)
    # NEGATIVE CONTROL: no hook files -> neither key, and r4 lists one remote-hook GAP per missing key
    os.remove(t / "scenarios" / "box_stage.py")
    os.remove(t / "scenarios" / "in_box.sh")
    (t / "scenarios" / "box_stage.py").mkdir()  # a directory is not a hook
    e2 = pp.write_env(t)["env"]
    assert "LAIATH_GPU_SYNC" not in e2 and "LAIATH_GPU_PROBE" not in e2
    _, gaps2 = pp.check(t, "r4")
    assert _ids(gaps2).count("remote-hook") == 2
    # a hook path that escapes the task dir is refused
    (tmp_path / "outside.py").write_text("x\n", encoding="utf-8")
    assert pp._task_hook(t, "../outside.py") is None
    assert pp._task_hook(t, "task.json") == (t / "task.json").resolve()


def test_fix_runs_only_listed_remedies(tmp_path, monkeypatch):
    f = Fake(py_rc=1, cargo_rc=101, cargo_out="network unreachable")
    monkeypatch.setattr(pp, "_run", f)
    monkeypatch.setattr(pp, "_find_tool", lambda n: (f"/opt/oneapi/{n}", False))
    ts = "cases:\n  - id: V1\n    reach: [feature:quant-q8-0]\n"
    t = _task(tmp_path, ft=15, testset=ts, cands=["M-Q8_0.gguf"])
    wt = str(tmp_path / "wt")
    pp.fix(t)
    intake = [sys.executable, str(SCRIPTS / "model_source.py"), "intake", str(t), "https://hf-mirror.com/o/r",
              "--name", "m-q8-0", "--gguf-file", "M-Q8_0.gguf"]
    remedies = [pp.PIP_ARGV, pp.CARGO_ARGV, intake]
    probes = [[sys.executable, "-I", "-c", "import yaml, jsonschema"], ["cargo", "fetch", "--locked", "--offline"]]
    for argv in f.calls:
        assert argv in remedies or argv in probes or "ls-files" in argv, argv
    for r in remedies:
        assert r in f.calls, r
    assert pp.PIP_ARGV[:5] == [sys.executable, "-m", "pip", "install", "--no-user"]
