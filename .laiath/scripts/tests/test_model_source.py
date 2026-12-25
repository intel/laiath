# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for model_source.py URL and fetch layer (WP6a). No real network: fake HF server on 127.0.0.1."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures" / "fake_hf"))

import model_source as ms  # noqa: E402
from fake_hf_server import REPOS, FakeHF  # noqa: E402

MIRROR = "https://hf-mirror.com"

_PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


@pytest.fixture
def hf(monkeypatch):
    for v in _PROXY_VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost,::1")
    srv = FakeHF().start()
    monkeypatch.setenv("HF_ENDPOINT", srv.url)
    yield srv
    srv.stop()


MIRROR_TABLE = [
    ("https://huggingface.co/org/repo", f"{MIRROR}/org/repo"),
    ("https://www.huggingface.co/org/repo/tree/dev", f"{MIRROR}/org/repo/tree/dev"),
    ("https://hf.co/org/repo/blob/main/a.gguf", f"{MIRROR}/org/repo/blob/main/a.gguf"),
    ("http://huggingface.co/org/repo/resolve/v1/x/y.json", f"{MIRROR}/org/repo/resolve/v1/x/y.json"),
    (f"{MIRROR}/org/repo", f"{MIRROR}/org/repo"),
    ("https://example.com/m/a.gguf", "https://example.com/m/a.gguf"),
    ("org/repo", f"{MIRROR}/org/repo"),
]


def test_mirror_rewrite_table():
    for given, want in MIRROR_TABLE:
        assert ms.mirror_url(given, MIRROR) == want, given


def test_mirror_rewrite_custom_endpoint():
    assert ms.mirror_url("https://huggingface.co/o/r", "http://127.0.0.1:9") == "http://127.0.0.1:9/o/r"


def test_parse_source_forms():
    p = ms.parse_source("https://huggingface.co/org/repo/blob/dev/sub/m.gguf", MIRROR)
    assert (p["kind"], p["repo"], p["revision"], p["file"]) == ("hf", "org/repo", "dev", "sub/m.gguf")
    assert p["mirror_url"] == f"{MIRROR}/org/repo/blob/dev/sub/m.gguf"
    p = ms.parse_source("https://hf-mirror.com/org/repo/tree/main", MIRROR)
    assert (p["kind"], p["repo"], p["revision"]) == ("hf", "org/repo", "main")
    p = ms.parse_source("org/repo", MIRROR)
    assert (p["kind"], p["repo"], p["revision"]) == ("hf", "org/repo", "main")
    p = ms.parse_source("https://example.com/x/m.gguf", MIRROR)
    assert (p["kind"], p["mirror_url"]) == ("url-gguf", None)
    with pytest.raises(ValueError):
        ms.parse_source("https://example.com/page", MIRROR)


def test_mirror_url_cli(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert ms.main(["mirror-url", "https://huggingface.co/org/repo"]) == 0
    assert buf.getvalue().strip() == f"{MIRROR}/org/repo"


def test_redirect_followed(hf, tmp_path):
    ep = ms.endpoint()
    assert ep == hf.url
    opener = ms.make_opener(ep, env={}, git=lambda e: "")
    url = ms.resolve_url(ep, "org/st-model", "main", "config.json")
    want = REPOS["org/st-model"]["config.json"]
    assert ms.fetch(url, opener) == want
    dest = tmp_path / "out" / "config.json"
    assert ms.fetch(url, opener, dest=dest) == dest
    assert dest.read_bytes() == want
    paths = [p for p, _ in hf.requests]
    assert any(p.startswith("/api/resolve-cache/org/st-model/") for p in paths)
    assert all(h.get("User-Agent") == "Mozilla/5.0" for _, h in hf.requests)
    tree = ms.list_tree(ep, "org/gg-model", "main", opener)
    assert {t["path"] for t in tree} == set(REPOS["org/gg-model"])
    assert all(t["size"] == len(REPOS["org/gg-model"][t["path"]]) for t in tree)


def test_fetch_errors(hf):
    ep = ms.endpoint()
    opener = ms.make_opener(ep, env={}, git=lambda e: "")
    hf.set_status("/api/models/org/st-model/tree/main", 500)
    with pytest.raises(ms.FetchError) as ei:
        ms.list_tree(ep, "org/st-model", "main", opener)
    assert (ei.value.status, ei.value.kind) == (500, "http")
    with pytest.raises(ms.FetchError) as ei:
        ms.list_tree(ep, "org/none", "main", opener)
    assert ei.value.status == 404
    hf.stop()
    with pytest.raises(ms.FetchError) as ei:
        ms.fetch(ep + "/org/st-model/resolve/main/config.json", opener)
    assert (ei.value.status, ei.value.kind) == (None, "network")


class _Resp:
    def __init__(self, body):
        self._b = body
        self.status = 200

    def read(self, n=-1):
        b, self._b = self._b, b""
        return b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _StubOpener:
    def __init__(self):
        self.urls = []

    def open(self, req, timeout=None):
        url = getattr(req, "full_url", req)
        self.urls.append(url)
        return _Resp(b"[]" if "/api/models/" in url else b"{}")


class _ListStub(_StubOpener):
    def open(self, req, timeout=None):
        url = getattr(req, "full_url", req)
        self.urls.append(url)
        if "/api/models/" in url:
            return _Resp(json.dumps([{"type": "file", "path": "config.json", "size": 2}]).encode())
        return _Resp(b"{}")


def _yaml_root(tmp_path, body):
    d = tmp_path / "yroot" / ".laiath"
    d.mkdir(parents=True)
    (d / "worktree.yaml").write_text(body, encoding="utf-8")
    return d.parent


def test_endpoint_env_wins_over_yaml(tmp_path):
    root = _yaml_root(tmp_path, f"hf_endpoint: {MIRROR}\n")
    assert ms.endpoint({"HF_ENDPOINT": "https://hf.example.com/"}, root) == "https://hf.example.com"


def test_endpoint_yaml_used_when_env_unset(tmp_path):
    root = _yaml_root(tmp_path, f"base: a/b\nhf_endpoint: {MIRROR}  # internal\n")
    assert ms.endpoint({}, root) == MIRROR


def test_endpoint_public_default_when_neither(tmp_path):
    root = _yaml_root(tmp_path, "base: a/b\n")
    assert ms.endpoint({}, root) == "https://huggingface.co" == ms.DEFAULT_ENDPOINT
    assert ms.endpoint({}, tmp_path / "no-such-root") == ms.DEFAULT_ENDPOINT


def test_default_endpoint_no_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_ROOT", _yaml_root(tmp_path, f"hf_endpoint: {MIRROR}\n"))
    assert ms.endpoint({}) == MIRROR
    assert ms.endpoint({"HF_ENDPOINT": "http://127.0.0.1:1/"}) == "http://127.0.0.1:1"
    ep = ms.endpoint({})
    parsed = ms.parse_source("https://huggingface.co/org/repo", ep)
    assert parsed["mirror_url"] == f"{MIRROR}/org/repo"
    op = _StubOpener()
    ms.list_tree(ep, parsed["repo"], parsed["revision"], op)
    ms.fetch(ms.resolve_url(ep, parsed["repo"], parsed["revision"], "config.json"), op)
    assert op.urls == [
        "https://hf-mirror.com/api/models/org/repo/tree/main?recursive=true",
        "https://hf-mirror.com/org/repo/resolve/main/config.json",
    ]
    # the intake path, no HF_ENDPOINT: same two requests, record on the mirror host
    stub = _ListStub()
    task = tmp_path / "task"
    rc, entry = ms.intake(
        task, "https://huggingface.co/org/repo", opener=stub,
        env={"LAIATH_MODEL_DIR": str(tmp_path / "models")},
    )
    assert rc == 3  # no GGUF in the listing
    assert stub.urls == [
        "https://hf-mirror.com/api/models/org/repo/tree/main?recursive=true",
        "https://hf-mirror.com/org/repo/resolve/main/config.json",
    ]
    rec = _rec(task)
    assert rec["endpoint"] == MIRROR
    assert rec["models"][0]["mirror_url"] == f"{MIRROR}/org/repo"
    assert rec["models"][0]["given"] == "https://huggingface.co/org/repo"


def _rec(task):
    return json.loads((Path(task) / "model-source.json").read_text(encoding="utf-8"))


def _opener():
    return ms.make_opener(ms.endpoint(), env={}, git=lambda e: "")


def _local_gguf(tmp_path, name="fake.gguf"):
    p = tmp_path / "local" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"GGUF" + b"x" * 32)
    return p


@pytest.fixture
def mdir(hf, tmp_path, monkeypatch):
    d = tmp_path / "models"
    monkeypatch.setenv("LAIATH_MODEL_DIR", str(d))
    return d


def _proxy_of(opener):
    for h in opener.handlers:
        if isinstance(h, ms.urllib.request.ProxyHandler):
            return h.proxies
    return None


def test_proxy_from_git_config():
    calls = []

    def git(ep):
        calls.append(ep)
        return "http://gitproxy:8080\n"

    op = ms.make_opener(MIRROR, env={}, git=git)
    assert calls == [MIRROR]
    assert _proxy_of(op)["https"] == "http://gitproxy:8080"
    assert ("User-Agent", "Mozilla/5.0") in op.addheaders
    # env proxy wins; git is not consulted
    calls.clear()
    op = ms.make_opener(MIRROR, env={"https_proxy": "http://envproxy:1"}, git=git)
    assert calls == []
    assert _proxy_of(op)["https"] == "http://envproxy:1"
    # empty git answer = no explicit proxy handler
    op = ms.make_opener(MIRROR, env={}, git=lambda e: "")
    assert _proxy_of(op) is None or "https" not in _proxy_of(op) or _proxy_of(op)["https"] != "http://gitproxy:8080"


def test_download_resume_and_skip(hf, tmp_path):
    ep = ms.endpoint()
    opener = ms.make_opener(ep, env={}, git=lambda e: "")
    name = "gg-model-Q4_K_M.gguf"
    full = REPOS["org/gg-model"][name]
    url = ms.resolve_url(ep, "org/gg-model", "main", name)
    dest = tmp_path / "m" / name
    dest.parent.mkdir(parents=True)
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(full[:40])
    assert ms.fetch(url, opener, dest=dest, resume=True) == dest
    assert dest.read_bytes() == full
    assert not part.exists()
    ranges = [h.get("Range") for p, h in hf.requests if p.startswith("/api/resolve-cache/")]
    assert ranges == ["bytes=40-"]
    # a fresh download (no .part) sends no Range header
    dest2 = tmp_path / "m" / "again.gguf"
    hf.requests.clear()
    ms.fetch(url, opener, dest=dest2, resume=True)
    assert dest2.read_bytes() == full
    assert [h.get("Range") for p, h in hf.requests if p.startswith("/api/resolve-cache/")] == [None]
    # an existing complete file is the caller's skip: size from the listing matches
    sizes = {t["path"]: t["size"] for t in ms.list_tree(ep, "org/gg-model", "main", opener)}
    assert dest.stat().st_size == sizes[name]


def test_bad_json_not_written(mdir, tmp_path, capsys):
    task = tmp_path / "task"
    rc, entry = ms.intake(task, "org/bad-json", opener=_opener())
    assert rc == 2 and entry is None
    assert "MODEL-SOURCE-BAD-JSON config.json" in capsys.readouterr().out
    assert not (task / "model-source.json").exists()
    assert list(task.rglob("config.json")) == []


def test_non_gguf_repo_needs_gguf_source(mdir, tmp_path, capsys):
    cand = mdir / "st-model-GGUF" / "st-model-Q4_K_M.gguf"
    cand.parent.mkdir(parents=True)
    cand.write_bytes(b"GGUF" + b"y" * 16)
    task = tmp_path / "task"
    rc, entry = ms.intake(task, "org/st-model", opener=_opener())
    out = capsys.readouterr().out
    assert rc == 3
    assert "MODEL-SOURCE-NEED st-model gguf-source" in out
    assert f"MODEL-SOURCE-CANDIDATE {cand.as_posix()}" in out
    m = _rec(task)["models"][0]
    assert m["needs"] == ["gguf-source"] and m["gguf"] is None and m["gguf_repo"] is False
    assert [c["name"] for c in m["configs"]] == ["config.json", "decision_config.json"]
    assert m["gguf_local_candidates"] == [cand.as_posix()]
    for c in m["configs"]:
        data = (task / c["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == c["sha256"] and len(data) == c["bytes"]
    # --gguf names an existing GGUF: the same repo then records needs []
    rc, entry = ms.intake(task, "org/st-model", gguf=str(cand), opener=_opener())
    assert rc == 0 and entry["needs"] == [] and entry["gguf"]["reason"] == "--gguf path"


def test_gguf_repo_choice_rule(mdir, tmp_path, hf):
    # Q4_K_M among several quants; mmproj never chosen or downloaded
    rc, entry = ms.intake(tmp_path / "t1", "org/multi-quant", opener=_opener())
    assert rc == 0
    g = entry["gguf"]
    assert g["path"] == (mdir / "multi-quant" / "mq-Q4_K_M.gguf").as_posix()
    assert "Q4_K_M" in g["reason"] and g["sha256"] and g["bytes"] > 0
    assert not any("mmproj" in p for p, _ in hf.requests if "resolve-cache" in p)
    assert [c["name"] for c in entry["gguf_candidates"]] == ["mq-Q2_K.gguf", "mq-Q4_K_M.gguf", "mq-Q8_0.gguf"]
    # --gguf-file wins over the rule
    rc, entry = ms.intake(tmp_path / "t2", "org/multi-quant", gguf_files=["mq-Q2_K.gguf"], opener=_opener())
    assert rc == 0 and entry["gguf"]["path"].endswith("mq-Q2_K.gguf") and "--gguf-file" in entry["gguf"]["reason"]
    # exactly one candidate
    rc, entry = ms.intake(tmp_path / "t3", "org/gg-model", opener=_opener())
    assert rc == 0 and entry["gguf"]["reason"] == "only gguf in repo"
    # nested quant dirs are candidates like root files
    rc, entry = ms.intake(tmp_path / "t4", "org/nested-quant", opener=_opener())
    assert rc == 0
    assert entry["gguf"]["path"] == (mdir / "nested-quant" / "Q4_K_M" / "nq-Q4_K_M.gguf").as_posix()
    # split shards: one candidate, every shard downloaded, gguf.path = shard 1
    hf.requests.clear()
    rc, entry = ms.intake(tmp_path / "t5", "org/shard-model", opener=_opener())
    assert rc == 0
    s1 = (mdir / "shard-model" / "shard-Q8_0-00001-of-00002.gguf").as_posix()
    s2 = (mdir / "shard-model" / "shard-Q8_0-00002-of-00002.gguf").as_posix()
    assert entry["gguf"]["path"] == s1 and entry["gguf"]["shards"] == [s1, s2]
    assert Path(s1).is_file() and Path(s2).is_file()
    assert [c["name"] for c in entry["gguf_candidates"]] == ["shard-Q8_0-00001-of-00002.gguf"]
    # root config.json is fetched too (D1 configs rule); the GGUF downloads are exactly the two shards
    got = {p for p, _ in hf.requests if p.startswith("/api/resolve-cache/") and p.endswith(".gguf")}
    assert got == {
        "/api/resolve-cache/org/shard-model/shard-Q8_0-00001-of-00002.gguf",
        "/api/resolve-cache/org/shard-model/shard-Q8_0-00002-of-00002.gguf",
    }
    # the pure rule
    ents = [{"name": "a-Q8_0.gguf", "size": 9}, {"name": "a-q4_k_m.gguf", "size": 5}, {"name": "a-Q2_K.gguf", "size": 2}]
    assert ms.choose_gguf(ents, ())[0] == "a-q4_k_m.gguf"
    assert ms.choose_gguf([ents[0], ents[2]], ()) == ("a-Q2_K.gguf", "smallest of 2 candidates")
    assert ms.choose_gguf(ents, ["a-Q8_0.gguf"])[0] == "a-Q8_0.gguf"
    assert ms.choose_gguf(ents, ["nope"])[0] is None


def test_size_cap_skips_large_json(mdir, tmp_path, hf):
    task = tmp_path / "task"
    rc, entry = ms.intake(task, "org/st-model", opener=_opener())
    assert rc == 3
    assert "tokenizer.json" not in [c["name"] for c in entry["configs"]]
    assert not list(task.rglob("tokenizer.json"))
    assert not any("tokenizer.json" in p for p, _ in hf.requests)


def _check_out(task, capsys):
    capsys.readouterr()
    rc = ms.main(["check", str(task)])
    return rc, capsys.readouterr().out


def test_check_exit_codes(mdir, tmp_path, capsys):
    task = tmp_path / "task"
    gf = _local_gguf(tmp_path)
    rc, _ = ms.intake(task, "org/st-model", name="stm", gguf=str(gf), opener=_opener())
    assert rc == 0
    assert _check_out(task, capsys) == (0, "")
    # decision_config.json deleted while config.json is intact
    (task / "model-source" / "stm" / "decision_config.json").unlink()
    rc, out = _check_out(task, capsys)
    assert rc == 1
    assert "MODEL-SOURCE-CONFIG-MISSING stm model-source/stm/decision_config.json" in out
    assert "CONFIG-CHANGED" not in out
    # config.json changed
    (task / "model-source" / "stm" / "config.json").write_bytes(b"{}")
    rc, out = _check_out(task, capsys)
    assert rc == 1 and "MODEL-SOURCE-CONFIG-CHANGED stm model-source/stm/config.json" in out
    # gguf magic gone, then gguf gone
    gf.write_bytes(b"XXXX" + b"x" * 32)
    rc, out = _check_out(task, capsys)
    assert rc == 1 and "MODEL-SOURCE-GGUF-BAD-MAGIC stm" in out
    gf.unlink()
    rc, out = _check_out(task, capsys)
    assert rc == 1 and "MODEL-SOURCE-GGUF-MISSING stm" in out
    # a model that still needs a GGUF source
    t2 = tmp_path / "task2"
    assert ms.intake(t2, "org/st-model", opener=_opener())[0] == 3
    rc, out = _check_out(t2, capsys)
    assert rc == 1 and "MODEL-SOURCE-NEEDS st-model gguf-source" in out
    # an extra_configs file edited
    rec2 = _rec(t2)
    ex = tmp_path / "ex.json"
    ex.write_text("{}", encoding="utf-8")
    assert ms.add_config(t2, "extra", str(ex), opener=_opener()) == 0
    (t2 / "model-source" / "extra" / "ex.json").write_bytes(b'{"a": 1}')
    rc, out = _check_out(t2, capsys)
    assert rc == 1 and "MODEL-SOURCE-CONFIG-CHANGED extra model-source/extra/ex.json" in out
    # no record at all
    rc, out = _check_out(tmp_path / "none", capsys)
    assert rc == 1 and out.strip() == "MODEL-SOURCE-MISSING - no model-source.json"
    # identity without sha256: bytes + mtime_ns
    t3 = tmp_path / "task3"
    gf2 = _local_gguf(tmp_path, "two.gguf")
    assert ms.intake(t3, "org/st-model", gguf=str(gf2), opener=_opener())[0] == 0
    rec = _rec(t3)
    rec["models"][0]["gguf"]["sha256"] = None
    (t3 / "model-source.json").write_text(json.dumps(rec), encoding="utf-8")
    assert _check_out(t3, capsys)[0] == 0
    gf2.write_bytes(b"GGUF" + b"z" * 40)
    rc, out = _check_out(t3, capsys)
    assert rc == 1 and "MODEL-SOURCE-GGUF-CHANGED" in out


def test_partial_fetch_rolls_back(mdir, tmp_path, hf, capsys):
    task = tmp_path / "task"
    hf.set_status("/org/three-cfg/resolve/main/generation_config.json", 500)
    rc, entry = ms.intake(task, "org/three-cfg", opener=_opener())
    assert rc == 2 and entry is None
    assert "MODEL-SOURCE-FETCH-FAIL" in capsys.readouterr().out
    rec = _rec(task)
    assert rec["models"] == []
    assert not (task / "model-source" / "three-cfg").exists()
    assert [p.name for p in task.rglob("*.json")] == ["model-source.json"]
    (row,) = rec["failures"]
    assert (row["name"], row["status"], row["kind"]) == ("three-cfg", 500, "http")
    assert row["given"] == "org/three-cfg" and row["detail"] and row["ts"]
    # a later successful intake of that name clears the row
    hf.overrides.clear()
    rc, entry = ms.intake(task, "org/three-cfg", opener=_opener())
    assert rc == 3
    rec = _rec(task)
    assert rec["failures"] == [] and [m["name"] for m in rec["models"]] == ["three-cfg"]
    assert len(entry["configs"]) == 3


def test_rerun_replaces_entry(mdir, tmp_path, capsys):
    task = tmp_path / "task"
    assert ms.intake(task, "org/st-model", name="m1", opener=_opener())[0] == 3
    assert ms.intake(task, "org/gg-model", name="other", opener=_opener())[0] == 0
    before = _rec(task)
    other_before = json.dumps(before["models"][1], sort_keys=True)
    assert before["models"][0]["needs"] == ["gguf-source"]
    rc, entry = ms.intake(task, "org/st-model", name="m1", gguf=str(_local_gguf(tmp_path)), opener=_opener())
    assert rc == 0 and entry["needs"] == []
    after = _rec(task)
    assert [m["name"] for m in after["models"]] == ["m1", "other"]
    assert after["models"][0]["needs"] == [] and after["models"][0]["gguf"]["path"].endswith("fake.gguf")
    assert json.dumps(after["models"][1], sort_keys=True) == other_before
    assert _check_out(task, capsys) == (0, "")


def test_add_config_routes(mdir, tmp_path, hf, capsys):
    task = tmp_path / "task"
    gf = _local_gguf(tmp_path)
    rc, entry = ms.intake(task, str(gf), name="mm", opener=_opener())
    assert rc == 3 and entry["needs"] == ["config-source"]
    capsys.readouterr()
    # a named model: the json lands in its configs, `config-source` is satisfied
    cfg = tmp_path / "src" / "decision_config.json"
    cfg.parent.mkdir()
    cfg.write_text('{"d": 1}', encoding="utf-8")
    assert ms.add_config(task, "mm", str(cfg), opener=_opener()) == 0
    out = capsys.readouterr().out
    assert out.startswith("MODEL-SOURCE-CONFIG mm decision_config.json sha256=")
    rec = _rec(task)
    (m,) = rec["models"]
    assert m["needs"] == [] and [c["name"] for c in m["configs"]] == ["decision_config.json"]
    data = (task / m["configs"][0]["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == m["configs"][0]["sha256"]
    assert _check_out(task, capsys) == (0, "")
    # a name that is no model, a folder with only the json: extra_configs, no new model/need
    only = tmp_path / "only"
    only.mkdir()
    (only / "decision_config.json").write_text('{"x": 2}', encoding="utf-8")
    assert ms.add_config(task, "decision_config.json", str(only), opener=_opener()) == 0
    rec = _rec(task)
    assert [x["name"] for x in rec["models"]] == ["mm"] and rec["models"][0]["needs"] == []
    (ex,) = rec["extra_configs"]
    assert ex["name"] == "decision_config.json" and (task / ex["path"]).is_file()
    assert ex["sha256"] == hashlib.sha256(b'{"x": 2}').hexdigest() and ex["bytes"] == 8
    assert not any(n.get("needs") for n in rec["models"]) and rec["failures"] == []
    # HF file URL on the fake mirror: fetched through the mirror host
    hf.requests.clear()
    url = "https://huggingface.co/org/st-model/blob/main/decision_config.json"
    assert ms.add_config(task, "stm", url, opener=_opener()) == 0
    paths = [p for p, _ in hf.requests]
    assert any(p.endswith("/org/st-model/resolve/main/decision_config.json") for p in paths)
    assert [x["name"] for x in _rec(task)["extra_configs"]] == ["decision_config.json", "stm"]
    # bad json: exit 2, nothing written for the call
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "a.json").write_text("{}", encoding="utf-8")
    (bad / "b.json").write_text("{nope", encoding="utf-8")
    before = (task / "model-source.json").read_text(encoding="utf-8")
    capsys.readouterr()
    assert ms.add_config(task, "badname", str(bad), opener=_opener()) == 2
    assert "MODEL-SOURCE-BAD-JSON b.json" in capsys.readouterr().err
    assert (task / "model-source.json").read_text(encoding="utf-8") == before
    assert not (task / "model-source" / "badname").exists()
    # empty dir: MODEL-SOURCE-NO-CONFIG
    empty = tmp_path / "empty"
    empty.mkdir()
    assert ms.add_config(task, "e", str(empty), opener=_opener()) == 2
    assert f"MODEL-SOURCE-NO-CONFIG {empty}" in capsys.readouterr().err
    # the CLI route
    assert ms.main(["add-config", str(task), "mm", str(cfg)]) == 0


def test_json_source_points_to_add_config(mdir, tmp_path, capsys):
    task = tmp_path / "task"
    x = tmp_path / "x.json"
    x.write_text("{}", encoding="utf-8")
    capsys.readouterr()
    rc, entry = ms.intake(task, str(x), opener=_opener())
    cap = capsys.readouterr()
    assert rc == 2 and entry is None
    assert "MODEL-SOURCE-USE-ADD-CONFIG" in cap.err
    assert "bad magic" not in cap.out + cap.err
    assert not (task / "model-source.json").exists()
