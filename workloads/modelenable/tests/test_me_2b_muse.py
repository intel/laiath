#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests of the muse_glimmer extensions of me_hf_ref.py (cache-only mode, box-independent per-sequence cache key) and
me_2b.py (ppl ratio, past-window region gate, --quant-key, refseq flattening). Torch-free: the reference module is a
stub that writes deterministic rows. Each cache test runs me_hf_ref.py from a private copy of the module directory in a
child process, so a box is a directory plus a cwd.

    python -m pytest -q workloads/modelenable/tests/test_me_2b_muse.py
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
MODELENABLE = HERE.parent
sys.path.insert(0, str(MODELENABLE))
import me_2b  # noqa: E402
import me_hf_ref  # noqa: E402
import me_metrics  # noqa: E402

VOCAB, LAYERS = 16, 2
STUB = '''\
"""Stub of hf_ref_muse_glimmer: deterministic rows, no torch."""
import sys
import numpy as np
if "--mark-torch" in sys.argv:  # positive control: a module that pulls torch in when it is loaded
    sys.modules.setdefault("torch", object())


class Cfg:
    vocab = %d


def available(hf_dir):
    return None


def load_cfg(hf_dir):
    return Cfg()


def weights_source_id(weights):
    return "bf16"


def iter_logits(hf_dir, seqs, weights):
    for j, s in enumerate(seqs):
        rng = np.random.default_rng(sum(s) + len(s))
        logits = rng.standard_normal((len(s), %d)).astype("float32")
        hidden = [np.full(4, float(i + len(s)), dtype="float32") for i in range(%d)]
        yield j, logits, hidden, 1 << 20
''' % (VOCAB, VOCAB, LAYERS)

DRIVER = '''\
import json, sys
box = sys.argv[1]
sys.path.insert(0, box)
if len(sys.argv) > 3 and sys.argv[3] == "mark":
    sys.argv.append("--mark-torch")
import me_hf_ref
rc = me_hf_ref.main(json.loads(sys.argv[2]))
print("TORCH_IMPORTED=%d" % int("torch" in sys.modules or "transformers" in sys.modules))
sys.exit(rc)
'''


@pytest.fixture()
def scratch():
    root = MODELENABLE.parent.parent / ".laiath" / "tmp" / "run"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as d:
        yield Path(d)


def make_box(root, name, eol):
    """A directory with me_hf_ref.py and the stub module, the stub written with the given line end."""
    box = root / name
    box.mkdir()
    shutil.copy2(MODELENABLE / "me_hf_ref.py", box / "me_hf_ref.py")
    (box / "hf_ref_muse_glimmer.py").write_bytes(STUB.replace("\n", eol).encode("utf-8"))
    (box / "driver.py").write_text(DRIVER, encoding="utf-8")
    return box


def run_ref(box, argv, cache, cwd, only=False, weights="bf16", mark=False):
    import os
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_ME_REF")}
    env.update({"LAIATH_ME_REF_CACHE": str(cache), "LAIATH_ME_REF_WEIGHTS": weights})
    if only:
        env["LAIATH_ME_REF_CACHE_ONLY"] = "1"
    r = subprocess.run([sys.executable, str(box / "driver.py"), str(box), json.dumps(argv)] + (["mark"] if mark else []),
                       cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout, r.stderr


def make_hf(root):
    d = root / "hf"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}), encoding="utf-8")
    return d


SEQS = [[1, 2, 3, 4], [5, 6, 7], [8, 9, 10, 11, 12]]


def test_cache_hit_miss_and_no_torch(scratch):
    box = make_box(scratch, "boxA", "\n")
    hf, cache = make_hf(scratch), scratch / "cache"
    cache.mkdir()
    ids = json.dumps(SEQS)
    rc, out, err = run_ref(box, ["logits", "--hf-dir", str(hf), "--ids", ids, "--out", str(scratch / "o1")], cache, scratch)
    assert rc == 0 and out.count("HF_REF cache-written") == 3, (out, err)
    # the MG16 evidence form: key and weight source on every written line
    assert len(re.findall(r"HF_REF cache-written key=[0-9a-f]{64} weights=bf16$", out, re.M)) == 3, out
    assert len([p for p in cache.iterdir() if (p / "summary.json").is_file()]) == 3  # one entry per sequence
    summary = json.loads(next(cache.glob("*/summary.json")).read_text(encoding="utf-8"))
    assert summary["config_sha256"] and summary["weights_source_id"] == "bf16"
    # cache-only hit: rows equal the written ones, the stub module is never loaded (positive control below)
    rc, out, err = run_ref(box, ["logits", "--hf-dir", "-", "--ids", ids, "--out", str(scratch / "o2")], cache, scratch, only=True)
    assert rc == 0 and "HF_REF level=full reason=cache" in out and "cache-miss" not in out, (out, err)
    assert len(re.findall(r"HF_REF level=full reason=cache [0-9a-f]{64} weights=bf16$", out, re.M)) == 3, out
    assert "TORCH_IMPORTED=0" in out
    for j in range(3):
        a = np.fromfile(scratch / "o1" / str(j) / "logits.bin", dtype="<f4")
        b = np.fromfile(scratch / "o2" / str(j) / "logits.bin", dtype="<f4")
        assert a.size == len(SEQS[j]) * VOCAB and (a == b).all()
    # positive control: the same driver with the module loaded (a miss outside cache-only mode) reports TORCH_IMPORTED=1
    rc, out, err = run_ref(box, ["logits", "--hf-dir", str(hf), "--ids", json.dumps([[40, 41, 42]]),
                                 "--out", str(scratch / "o3")], cache, scratch, mark=True)
    assert rc == 0 and "TORCH_IMPORTED=1" in out, (out, err)
    # miss: the decision line, rc 0, no output written
    rc, out, err = run_ref(box, ["logits", "--hf-dir", "-", "--ids", json.dumps([[7, 7, 7]]), "--out", str(scratch / "o4")],
                           cache, scratch, only=True)
    assert rc == 0 and re.search(r"HF_REF level=none reason=cache-miss [0-9a-f]{64}", out), out
    assert not (scratch / "o4").exists()
    rc, out, _ = run_ref(box, ["available", "--hf-dir", "-"], cache, scratch, only=True)
    assert "HF_REF level=full reason=cache" in out and "TORCH_IMPORTED=0" in out
    rc, out, _ = run_ref(box, ["available", "--hf-dir", "-"], scratch / "empty", scratch, only=True)
    assert "HF_REF level=none" in out


def test_cross_box_key_and_eol(scratch):
    boxa = make_box(scratch, "boxA", "\r\n")  # a Windows checkout: CRLF module text
    boxb = make_box(scratch, "boxB", "\n")  # the LF blob shipped to the other box (remote_test.py)
    (scratch / "cwdA").mkdir()
    (scratch / "cwdB").mkdir()
    hf, cache = make_hf(scratch), scratch / "cache"
    cache.mkdir()
    rc, out, err = run_ref(boxa, ["logits", "--hf-dir", str(hf), "--ids", json.dumps(SEQS), "--out", str(scratch / "wa")],
                           cache, scratch / "cwdA")
    assert rc == 0, (out, err)
    shutil.rmtree(hf)  # cache-only reads nothing from the checkpoint dir
    subset = [SEQS[2], SEQS[0]]
    rc, out, err = run_ref(boxb, ["logits", "--hf-dir", "-", "--ids", json.dumps(subset), "--out", str(scratch / "rb")],
                           cache, scratch / "cwdB", only=True)
    assert rc == 0 and out.count("HF_REF level=full reason=cache") == 2 and "cache-miss" not in out, (out, err)
    first = [json.loads(l) for l in (scratch / "rb" / "0" / "logits.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(first) == len(SEQS[2]) and {r["seq"] for r in first} == {0}  # entry of sequence 2 served as sequence 0
    # control: a changed module text is a different key (a miss), so the key does depend on the module
    (boxb / "hf_ref_muse_glimmer.py").write_text(STUB + "\n# edited\n", encoding="utf-8")
    rc, out, _ = run_ref(boxb, ["logits", "--hf-dir", "-", "--ids", json.dumps(subset), "--out", str(scratch / "rc")],
                         cache, scratch / "cwdB", only=True)
    assert "reason=cache-miss" in out
    # another weights source is another key
    rc, out, _ = run_ref(boxa, ["logits", "--hf-dir", "-", "--ids", json.dumps(subset), "--out", str(scratch / "rd")],
                         cache, scratch / "cwdA", only=True, weights="gguf:/x/y.gguf")
    assert "reason=cache-miss" in out


def test_weights_id_ignores_directory():
    assert me_hf_ref.weights_id("bf16") == "bf16"
    assert me_hf_ref.weights_id("gguf:C:/a/b/m.gguf") == me_hf_ref.weights_id("gguf:/z/m.gguf") == "gguf:m.gguf"
    assert me_hf_ref.weights_id("gguf:C:\\a\\m.gguf") == "gguf:m.gguf"
    with pytest.raises(me_hf_ref.RefError):
        me_hf_ref.weights_id("fp16")


def test_normalize_ids_flattens_refseq_entries():
    refseq = {"sequences": [{"prompt_id": "a", "prompt_ids": [1, 2], "continuation_ids": [3, 4]},
                            {"prompt_id": "b", "prompt_ids": [5], "continuation_ids": [6]}]}
    got = me_hf_ref.normalize_ids(refseq)
    assert got == [[1, 2, 3, 4], [5, 6]]
    # the same flattening as the `full` list of me_2b's 2b2 loop (the source line is pinned so a change of one side fails)
    src = (MODELENABLE / "me_2b.py").read_text(encoding="utf-8")
    assert 'full = s["prompt_ids"] + s["continuation_ids"]' in src
    assert got == [s["prompt_ids"] + s["continuation_ids"] for s in refseq["sequences"]]
    assert me_hf_ref.normalize_ids([1, 2]) == [[1, 2]]  # legacy shapes unchanged


def _rows(n, pos0, flip):
    rng = np.random.default_rng(3)
    ref, eng = {}, {}
    for i in range(n):
        r = rng.standard_normal(8) * 3
        ref[pos0 + i] = r
        eng[pos0 + i] = r[::-1].copy() * 1.0 if flip else r.copy()
    return ref, eng


def test_past_window_defect_hidden_by_pooled_mean_fails_region_gate():
    clean_ref, clean_eng = _rows(400, 0, flip=False)
    bad_ref, bad_eng = _rows(8, me_2b.SLIDING_WINDOW, flip=True)
    ref, eng = [{**clean_ref, **bad_ref}], [{**clean_eng, **bad_eng}]
    bounds = {"kl_mean": 0.6, "kl_p99": 100.0, "top1_lo95": 0.0, "top1_expected": 0.843}
    pooled = me_2b.compare(ref, eng)
    assert pooled["kl_mean"] <= bounds["kl_mean"], pooled["kl_mean"]  # the pooled mean hides the defect
    ok, st, line = me_2b.past_window_check(ref, eng, bounds)
    assert not ok and "region=past_window positions=8" in line and "ok=false" in line, line
    # controls: the same positions without the defect pass; 7 usable positions fail on the count alone
    good_ref, good_eng = _rows(8, me_2b.SLIDING_WINDOW, flip=False)
    ok, _, line = me_2b.past_window_check([good_ref], [good_eng], {"kl_mean": 0.6, "kl_p99": 1.0, "top1_lo95": 0.6,
                                                                   "top1_expected": 0.843})
    assert ok and "ok=true" in line, line
    ok, _, line = me_2b.past_window_check([dict(list(good_ref.items())[:7])], [dict(list(good_eng.items())[:7])],
                                          {"kl_mean": 0.6, "kl_p99": 1.0, "top1_lo95": 0.0})
    assert not ok and "positions=7" in line
    ok, _, line = me_2b.past_window_check([clean_ref], [clean_eng], bounds)
    assert not ok and "positions=0" in line  # no sequence reaches the window


def _agree_rows(n, k, pos0=0):
    """n rows where the first k agree on the argmax and the rest disagree (identical distributions otherwise close)."""
    ref, eng = {}, {}
    for i in range(n):
        r = np.zeros(8)
        r[0] = 5.0
        e = r.copy()
        if i >= k:
            e[0], e[1] = 0.0, 5.0
        ref[pos0 + i], eng[pos0 + i] = r, e
    return ref, eng


REGION_RE = re.compile(r"ME_2B2 region=past_window positions=([89]|[1-9]\d+) kl_mean=[0-9.eE+-]+ kl_p99=[0-9.eE+-]+ "
                       r"top1=[0-9.]+ bound_top1=[0-9.]+ min_positions=8 ok=true")


@pytest.mark.parametrize("p0,k,want", [(0.843, 10, True), (0.843, 9, False), (0.99, 14, True), (0.99, 13, False)])
def test_region_binomial_boundary_n16(p0, k, want):
    ref, eng = _agree_rows(16, k, me_2b.SLIDING_WINDOW)
    ok, st, line = me_2b.past_window_check([ref], [eng], {"kl_mean": 1e9, "kl_p99": 1e9, "top1_lo95": 0.0,
                                                           "top1_expected": p0})
    assert ok is want and f"ok={str(want).lower()}" in line and f"k={k} p0={p0:g} alpha=0.01" in line, line
    assert st["k_min"] == (10 if p0 == 0.843 else 14)
    assert bool(REGION_RE.match(line)) is want, line


@pytest.mark.parametrize("k,want", [(98, True), (97, False)])
def test_pooled_binomial_boundary_n128(k, want):
    rows = {"2b2.q.top1_lo95": {"value": 0.74}, "2b2.q.top1_expected": {"value": 0.843}}
    ok, k_min = me_2b.top1_gate(k, 128, rows, "q")
    assert ok is want and k_min == 98


def test_top1_gate_without_expected_is_wilson():
    rows = {"2b2.q.top1_lo95": {"value": 0.8}}
    for n in (16, 128):
        for k in range(n + 1):
            ok, k_min = me_2b.top1_gate(k, n, rows, "q")
            assert ok == (me_metrics.wilson_lo95(k, n) >= 0.8) and ok == (k >= k_min)


def test_shape_check_uses_binomial_when_expected_given():
    ref, eng = _agree_rows(16, 9)
    bounds = {"kl_mean": 1e9, "kl_p99": 1e9, "top1_lo95": 0.0, "top1_expected": 0.843}
    sc = me_2b.shape_check([ref], [eng], [eng], 1e9, bounds)
    assert not sc["ok"] and sc["k"] == 9 and sc["k_min"] == 10, sc
    ref, eng = _agree_rows(16, 10)
    assert me_2b.shape_check([ref], [eng], [eng], 1e9, bounds)["ok"]


def test_ppl_stats_and_ratio():
    rng = np.random.default_rng(5)
    full = [1, 2, 3, 4, 5, 6]
    ref = {p: rng.standard_normal(8) for p in range(5)}
    pe, pr, ratio, n = me_2b.ppl_stats([full], [ref], [ref])
    assert n == 5 and abs(ratio - 1.0) < 1e-12 and pe == pr
    # the value equals exp(mean NLL) computed by hand and the ratio is engine over reference
    eng = {p: -v for p, v in ref.items()}
    pe, pr, ratio, n = me_2b.ppl_stats([full], [ref], [eng])
    want = math.exp(-np.mean([me_metrics.log_softmax(eng[p])[full[p + 1]] for p in range(5)]))
    assert abs(pe - want) < 1e-9 and abs(ratio - pe / pr) < 1e-12 and ratio != 1.0
    assert me_2b.ppl_stats([full], [{}], [{}]) is None
    # the last row has no next token in the ids and is not scored
    assert me_2b.ppl_stats([full], [{5: ref[0]}], [{5: ref[0]}]) is None


def test_quant_key_rows_exist_and_missing_row_is_threshold_error(scratch, monkeypatch, capsys):
    rows = me_metrics.load_thresholds()
    for k in ("iq3_xxs", "muse_glimmer_dequant"):
        for m in ("kl_mean", "kl_p99", "top1_lo95", "ppl_ratio"):
            r = rows[f"2b2.{k}.{m}"]
            assert r["source"].strip() and r["source"].startswith("PROXY:"), r
    assert rows["2b2.muse_glimmer_dequant.ppl_ratio"]["value"] == 1.03
    # --quant-key names a row set with no row: SystemExit naming the missing keys, before any server starts
    monkeypatch.setattr(me_2b, "hf_level", lambda a, m, n: ("full", "cache", {"sequences": []}))
    monkeypatch.setattr(me_2b, "start_server", lambda *a, **k: pytest.fail("server started"))
    args = type("A", (), {"hf_dir": "-", "out": str(scratch), "quant_key": "nokey", "shape_chunk": None})()
    with pytest.raises(SystemExit) as e:
        me_2b.run_2b2(args, {"model": "m", "gguf_sha256": "x", "quant_key": "iq3_xxs"}, rows, None)
    assert "threshold error" in str(e.value) and "2b2.nokey.ppl_ratio" in str(e.value)
    # the manifest quant key without --quant-key: a model with no ppl_ratio row keeps its old gate (strict is False)
    args.quant_key = None
    with pytest.raises(SystemExit) as e:  # no --quant-key and no ppl_ratio row: only the kl/top-1 rows are required
        me_2b.run_2b2(args, {"model": "m", "gguf_sha256": "x", "quant_key": "absent_k"}, rows, None)
    assert "2b2.absent_k.kl_mean" in str(e.value) and "ppl_ratio" not in str(e.value)


def test_cli_options_registered():
    with pytest.raises(SystemExit) as e:
        me_2b.main(["--tier", "2b1", "--quant-key", "k", "--gguf", "g", "--manifest", "m", "--out", "o"])
    assert e.value.code == 2  # --quant-key is a 2b2 option
    with pytest.raises(SystemExit) as e:
        me_2b.main(["--tier", "2b2", "--long-prompt", "9", "--gguf", "g", "--manifest", "m", "--out", "o"])
    assert e.value.code == 2  # --long-prompt is a refseq option


def test_dflash2_draft_legs_send_disable_mtp(scratch, monkeypatch):
    """A --dflash2-draft in LAIATH_ME_EXTRA_ARGV stays loaded on the 2b servers, and every leg request carries
    engine.disable_mtp so it takes the AR route, the one that writes C-LOGITS rows. The refseq server and a run without
    the drafter (positive control) send the body unchanged."""
    started = iter(range(1, 10))

    class FakeServer:
        def __init__(self, exe, gguf, argv, env, out_dir):
            self.argv, self.env, self.base = argv, env, f"http://srv{next(started)}"

        def start(self):
            pass

    sent = []
    monkeypatch.setattr(me_2b.me_client, "Server", FakeServer)
    monkeypatch.setattr(me_2b.me_client, "http_json", lambda url, body: (sent.append(body) or 200, {"choices": [{}]}))
    monkeypatch.setattr(me_2b, "AR_BASES", set())
    a = type("A", (), {"env_allow": [], "max_ctx": "4096", "pool_blocks": None, "mmproj": None, "mtp": False, "exe": "e", "gguf": "g"})()
    man = {"server_args": [], "max_ctx": "4096"}
    body = {"prompt": "x", "max_tokens": 1}

    monkeypatch.setenv("LAIATH_ME_EXTRA_ARGV", "--dflash2-draft d.gguf")
    s1 = me_2b.start_server(a, man, scratch, "s1", {"LAIATH_DUMP_LOGITS": str(scratch)})
    ref = me_2b.start_server(a, man, scratch, "refseq", {})
    assert "--no-dflash2" not in s1.argv, "the drafter stays loaded"
    me_2b.post(s1.base, "/v1/completions", body)
    me_2b.post(ref.base, "/v1/completions", body)
    assert sent[0]["extras"] == {"engine.disable_mtp": "1"} and sent[0]["prompt"] == "x"
    assert "extras" not in sent[1], "the refseq server keeps the spec route"
    assert "extras" not in body, "the caller's body is not mutated"

    monkeypatch.delenv("LAIATH_ME_EXTRA_ARGV")
    plain = me_2b.start_server(a, man, scratch, "s1", {"LAIATH_DUMP_LOGITS": str(scratch)})
    me_2b.post(plain.base, "/v1/completions", body)
    assert "extras" not in sent[2], "no drafter: body unchanged"
