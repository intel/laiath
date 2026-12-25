#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline self-tests of the WP-V2a vision driver edits (no GPU, no server, no GGUF): the 2b-1 chunk-boundary picker,
the 2c image-leg fill and ptok_ok rules on canned usage, the `--cases` parser and the `--mmproj` server argv.
Every verdict test carries a mutated input that must flip it."""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
import longctx_needle as ln  # noqa: E402
import me_2b  # noqa: E402
import me_2c_e2e as e2e  # noqa: E402
import me_2c_e2e_thought_budget as tb  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def test_image_span_and_crossing_boundary():
    ids = [1] * 10 + [e2e.IMAGE_TOKEN_ID] * 144 + [2] * 5
    sp = me_2b.image_span(ids)
    assert sp == (10, 154, 144)
    assert me_2b.crossing_boundary(sp, 64) == 64  # 64 lies inside [10, 154)
    # mutation: rows aligned to the chunk grid, [64, 128): both boundaries sit on the span edges, none inside
    assert me_2b.crossing_boundary((64, 128, 64), 64) is None
    assert me_2b.image_span([1, 2, 3]) is None


def test_pick_crossing_places_boundary_inside_image_rows():
    spans = {"img256": (20, 84, 64), "img576": (20, 164, 144), "img1024": (20, 276, 256)}
    pick = me_2b.pick_crossing(spans, 64)
    assert pick == "img576"  # the median crossing fixture (testset V02 expects image_tokens=144)
    s, e, _ = spans[pick]
    b = me_2b.crossing_boundary(spans[pick], 64)
    assert s < b < e and b % 64 == 0
    # mutation: the median fixture sits on the chunk grid, so it drops out and another one is picked
    assert me_2b.pick_crossing(dict(spans, img576=(64, 128, 144)), 64) in ("img256", "img1024")
    assert me_2b.pick_crossing({"x": (64, 128, 64)}, 64) is None


def test_image_fill_matches_expected_values():
    old = (e2e.ANSWER_TOKENS, e2e.TEMPLATE_OVERHEAD)
    try:
        e2e.ANSWER_TOKENS, e2e.TEMPLATE_OVERHEAD = 2048, 256  # the thought-budget wrapper values
        assert e2e.image_fill(8192, 8192, 64) == 5822  # §C-EXPECT E3
        assert e2e.image_fill(65536, 65536, 64) == 63166
        assert e2e.image_fill(2048, 8192, 64) == 2048  # ctx below the cap
        assert e2e.image_fill(8192, 8192, 0) != 5822  # mutation: no image rows subtracted
    finally:
        e2e.ANSWER_TOKENS, e2e.TEMPLATE_OVERHEAD = old


def test_ptok_ok_range():
    lo, hi = ln.prompt_tokens_range(5822 + 66, 8192)
    assert e2e.image_ptok_ok(lo, 5822, 64, 8192) and e2e.image_ptok_ok(hi, 5822, 64, 8192)
    assert not e2e.image_ptok_ok(lo - 1, 5822, 64, 8192)  # mutation: below the range
    assert not e2e.image_ptok_ok(hi + 1, 5822, 64, 8192)  # mutation: above the range
    assert not e2e.image_ptok_ok(None, 5822, 64, 8192)


def test_count_image_tokens_from_dump_and_fallback():
    with _tmp() as d:
        p = Path(d) / "ids.jsonl"
        rows = [{"i": 0, "n": 3, "ids": [1, 2, 3]}, {"i": 1, "n": 6, "ids": [1] + [e2e.IMAGE_TOKEN_ID] * 5}]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        assert e2e.count_image_tokens(str(p), 64) == 5  # last row of the dump
        assert e2e.count_image_tokens(str(Path(d) / "none.jsonl"), 64) == 64  # no dump: n_merged
        assert e2e.count_image_tokens(None, 64) == 64


def test_cases_parser():
    assert e2e.parse_cases("image", True) == ["image"]
    assert e2e.parse_cases("continuation,image", True) == ["continuation", "image"]
    assert e2e.parse_cases("all", True) == list(e2e.CASES) + ["image"]
    assert e2e.parse_cases("all", False) == list(e2e.CASES)  # all without fixtures: no image
    with pytest.raises(ValueError, match="image needs --fixtures"):
        e2e.parse_cases("image", False)
    with pytest.raises(ValueError, match="image needs --fixtures"):
        e2e.parse_cases("continuation,image", False)
    with pytest.raises(ValueError, match="unknown case"):
        e2e.parse_cases("bogus", True)


def test_report_line_one_sample_subset(capsys):
    """T03 `--cases image`: one sample on PASS writes no tier report (needs >= 2) and still prints ME_2C PASS."""
    one = [{"prompt_id": "image@-", "text": "KEY"}]
    with _tmp() as d:
        assert e2e.report_line(d, True, one, model="m") == "ME_2C PASS"
        assert not (Path(d) / "me_2c.json").exists()
        assert "ME_2C report=none samples=1" in capsys.readouterr().out
        # mutation: two samples -> a real tier report is written
        assert e2e.report_line(d, True, one * 2, model="m") == "ME_2C PASS"
        assert json.loads((Path(d) / "me_2c.json").read_text(encoding="utf-8"))["verdict"] == "PASS"
    with _tmp() as d:  # mutation: a one-sample FAIL still writes its FAIL report
        fails = [{"prompt_id": "image", "position": None, "layer": None, "reason": "no-key"}]
        assert e2e.report_line(d, False, one, model="m", failures=fails) == "ME_2C FAIL"
        assert json.loads((Path(d) / "me_2c.json").read_text(encoding="utf-8"))["verdict"] == "FAIL"


def test_image_without_fixtures_fails_before_any_server(capsys):
    rc = e2e.main(["--gguf", "g", "--manifest", str(ME / "manifests" / "inkling2_mini.json"), "--ctx", "10",
                   "--cases", "image", "--out", str(SCRATCH / "v2a-nofix")])
    assert rc == 1
    assert "ME_2C FAIL image needs --fixtures" in capsys.readouterr().out


def test_case_image_line_fields_from_canned_usage(monkeypatch):
    needle_box = {}

    def fake_build(words, fill, depth=0.5, seed=0):
        needle_box["fill"] = fill
        return "PROMPT", "KEY-1234"

    def fake_http(url, body=None):
        needle_box["body"] = body
        return 200, {"choices": [{"message": {"content": "KEY-1234"}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": ptok[0]}}

    with _tmp() as d:
        png = Path(d) / "img256.png"
        png.write_bytes(b"\x89PNG-test")
        fx = [{"name": "img256", "path": str(png), "prompt": "p"}]
        monkeypatch.setattr(ln, "build_prompt", fake_build)
        monkeypatch.setattr(ln, "needle_in_answer", lambda text, needle: needle in text)
        monkeypatch.setattr(e2e.me_client, "http_json", fake_http)
        monkeypatch.setattr(e2e, "ANSWER_TOKENS", 2048)
        ptok = [5888]  # inside prompt_tokens_range(5822 + 66, 8192)
        r = e2e.case_image("http://x", [], 8192, 8192, [], fx)
        assert (r["ok"], r["fill"], r["image_tokens"], r["ptok_ok"], r["max_ctx"]) == (True, 5822, 64, 1, 8192)
        parts = needle_box["body"]["messages"][0]["content"]
        assert parts[0]["type"] == "image_url" and parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
        ptok[0] = 9000  # mutation: served prompt_tokens outside the range
        r = e2e.case_image("http://x", [], 8192, 8192, [], fx)
        assert (r["ok"], r["ptok_ok"]) == (False, 0)


def test_thought_budget_wrapper_exposes_constants(monkeypatch):
    seen = {}
    monkeypatch.setattr(e2e, "main", lambda argv=None: seen.update(a=e2e.ANSWER_TOKENS, t=e2e.TEMPLATE_OVERHEAD) or 0)
    monkeypatch.setattr(e2e, "ANSWER_TOKENS", 48)
    monkeypatch.setattr(e2e, "case_continuation", e2e.case_continuation)  # restored by monkeypatch after main()
    monkeypatch.setattr(e2e, "case_logprobs", e2e.case_logprobs)
    monkeypatch.setattr(e2e, "filler_words", e2e.filler_words)
    assert tb.main([]) == 0
    assert seen == {"a": tb.ANSWER_TOKENS, "t": ln.TEMPLATE_OVERHEAD}


class _FakeServer:
    def __init__(self, exe, gguf, argv, env, out):
        self.argv, self.env = list(argv), dict(env)
        _FakeServer.last = self

    def start(self):
        pass


def _args(**kw):
    d = dict(env_allow=[], max_ctx=8192, pool_blocks=136, exe="e", gguf="g", mmproj=None)
    d.update(kw)
    return types.SimpleNamespace(**d)


def test_server_argv_carries_mmproj(monkeypatch):
    monkeypatch.setattr(me_2b.me_client, "Server", _FakeServer)
    manifest = {"server_args": ["--device", "0"], "max_ctx": 8192}
    me_2b.start_server(_args(mmproj="/m/mmproj-BF16.gguf"), manifest, "out", "s1", {}, chunk=64)
    argv = [str(x) for x in _FakeServer.last.argv]
    assert argv[argv.index("--mmproj") + 1] == "/m/mmproj-BF16.gguf"
    me_2b.start_server(_args(), manifest, "out", "s1", {}, chunk=64)  # mutation: no --mmproj given
    assert "--mmproj" not in [str(x) for x in _FakeServer.last.argv]


def test_s1_chunk_helper_and_argv_without_chunk(monkeypatch):  # WP-V2g U1 (a)
    m = {"server_args": [], "max_ctx": 8192}
    assert me_2b.s1_chunk(_args(s1_arch_chunk=True), m) is None
    assert me_2b.s1_chunk(_args(s1_arch_chunk=False, max_ctx=4096), m) == 4096
    assert me_2b.s1_chunk(_args(max_ctx=None), m) == 8192  # no attribute: today's value
    assert me_2b.s1_chunk(types.SimpleNamespace(max_ctx=None), m) == 8192
    monkeypatch.setattr(me_2b.me_client, "Server", _FakeServer)
    me_2b.start_server(_args(mmproj="/m/p.gguf"), m, "out", "s1", {}, chunk=me_2b.s1_chunk(_args(s1_arch_chunk=True), m))
    argv = [str(x) for x in _FakeServer.last.argv]
    assert "--prefill-chunk-size" not in argv and argv[-2:] == ["--mmproj", "/m/p.gguf"]
    me_2b.start_server(_args(), m, "out", "s1", {}, chunk=64)  # mutation: a chunk adds the option
    assert "--prefill-chunk-size" in [str(x) for x in _FakeServer.last.argv]
    # the parser is built inline in main(): check the flag is declared as a store_true option
    src = Path(me_2b.__file__).read_text(encoding="utf-8")
    assert re.search(r'add_argument\("--s1-arch-chunk",\s*action="store_true"', src)


def test_s1_chunk_wiring_in_run_2b1(monkeypatch, capsys):  # WP-V2g U1 (b)
    chunks = {}
    rc, out = _vrun(monkeypatch, capsys, _three(), chunks=chunks, s1_arch_chunk=True)
    assert rc == 0 and chunks == {"s1": None, "s2": 64}, chunks
    assert "ME_2B1 s1_chunk=arch_default" in out.splitlines()
    chunks = {}
    rc, out = _vrun(monkeypatch, capsys, _three(), chunks=chunks)
    assert chunks == {"s1": 8192, "s2": 64}, chunks
    assert "ME_2B1 s1_chunk=8192" in out.splitlines()


def test_2b_vision_needs_fixtures_and_mmproj():
    with pytest.raises(SystemExit):
        me_2b.main(["--tier", "2b1", "--gguf", "g", "--manifest", "m", "--vision", "--out", str(SCRATCH / "v2a-2b")])


# ---- WP-V2c: --vision 2b1 compares decode rows over an unchunked (s1) vs a chunked (s2) prefill (plan.md §26, §27) ----
import itertools  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import me_metrics  # noqa: E402
import numpy as np  # noqa: E402

V = 16
_SEQ = itertools.count(1)
_THRESH = me_metrics.load_thresholds()
_MANIFEST = {"model": "inkling2_mini", "gguf_sha256": "0" * 64, "max_ctx": 8192, "server_args": []}


class _Srv:
    def __init__(self, tag):
        self.base, self.lines = tag, []

    def wait_ready(self):
        return True

    def stop(self):
        pass

    def exit_code(self):
        return 0


class _Detok:
    def decode(self, ids):
        return "x"


def conf_rows(n, shift=0):
    """n rows over V=16 whose argmax logit is ln(15), the rest 0: p1 = 0.5 on every row."""
    out = np.zeros((n, V), dtype=np.float32)
    for i in range(n):
        out[i, (i * 3 + shift) % V] = math.log(15)
    return out


def argmaxes(rows):
    return [int(r.argmax()) for r in rows]


def vspec(pid, n_rows=12, **kw):
    a = kw.pop("a", None)
    a = conf_rows(n_rows) if a is None else a
    d = dict(pid=pid, a=a, a_ch=argmaxes(a), c=a, c_ch=None, img_s1=True, edit=None)
    d.update(kw)
    if d["c_ch"] is None:
        d["c_ch"] = list(d["a_ch"])[:len(d["c"])]
    return d


def _append_dump(dump, ids, rows, ch, nb):
    d_dir, d_ids = dump
    Path(d_dir).mkdir(parents=True, exist_ok=True)
    with open(d_ids, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ids": ids}) + "\n")
    binp = Path(d_dir) / "logits.bin"
    first = binp.stat().st_size // (4 * V) if binp.exists() else 0
    with open(binp, "ab") as f:
        f.write(np.asarray(rows, dtype="<f4").tobytes())
    seq = next(_SEQ)
    with open(Path(d_dir) / "logits.jsonl", "a", encoding="utf-8") as f:
        for i in range(len(rows)):
            f.write(json.dumps({"seq": seq, "phase": "prefill" if i == 0 else "decode", "pos": nb - 1 + i,
                                "chosen": int(ch[i]), "row": first + i, "n_vocab": V}) + "\n")


def _vargs(out, **kw):
    d = dict(vision=True, fixtures="f", mmproj="m", positions=16, chunk=64, b_reps=1, r2r=False, bc_ids=None,
             selfref=False, mtp=False, max_new=None, out=str(out), max_ctx=None, prompts="all", env_allow=[])
    d.update(kw)
    return types.SimpleNamespace(**d)


def _vrun(monkeypatch, capsys, specs, chunks=None, **vkw):
    """run_2b1 --vision on canned dumps: fake servers (tag s1 / s2), a fake chat post writing the C-LOGITS and prompt-ids dumps."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=SCRATCH))
    by = {s["pid"]: s for s in specs}
    dumps = {}

    def fake_start(a, manifest, o, tag, d, chunk=None):
        dumps[tag] = (d["LAIATH_DUMP_LOGITS"], d["LAIATH_DUMP_PROMPT_IDS"])
        if chunks is not None:
            chunks[tag] = chunk
        return _Srv(tag)

    def fake_chat(base, messages, n):
        s = by[messages[0]["pid"]]
        n_img = e2e.N_MERGED[s["pid"]]
        nb = 20 + n_img + 5
        mid = [e2e.IMAGE_TOKEN_ID] * n_img if (s["img_s1"] or base != "s1") else [3] * n_img
        ids = [1] * 20 + mid + [2] * 5
        if base == "s2" and s["edit"]:
            ids[s["edit"][0]] = s["edit"][1]
        rows, ch = (s["a"], s["a_ch"]) if base == "s1" else (s["c"], s["c_ch"])
        _append_dump(dumps[base], ids, rows, ch, nb)
        return "x"

    monkeypatch.setattr(me_2b, "start_server", fake_start)
    monkeypatch.setattr(me_2b, "chat_text", fake_chat)
    monkeypatch.setattr(me_2b, "vision_prompts", lambda d: [{"id": s["pid"], "messages": [{"pid": s["pid"]}]} for s in specs])
    rc = me_2b.run_2b1(_vargs(out, **vkw), _MANIFEST, _THRESH, _Detok())
    return rc, capsys.readouterr().out


def _three(**over):
    base = {pid: vspec(pid) for pid in ("img256", "img576", "img1024")}
    base.update(over)
    return list(base.values())


def _vline(out, pid):
    return next(l for l in out.splitlines() if l.startswith(f"ME_2B1 vision prompt_id={pid} image_tokens="))


def test_vision_equal_ids_scores_every_row(monkeypatch, capsys):  # U1 (a)
    rc, out = _vrun(monkeypatch, capsys, _three())
    assert rc == 0 and "ME_2B1 PASS" in out, out
    for pid, n in (("img256", 64), ("img576", 144), ("img1024", 256)):
        l = _vline(out, pid)
        assert f"image_tokens={n} rows_a=12 rows_c=12 first_div=none div_margin=none scored=12 " in l, l
    assert "ME_2B1 prompts=3 positions=36 drifted=0" in out
    assert "ME_2B1 leg=decode image_path=prefill images=3" in out and "ME_2B1 leg=chunked image_path=prefill images=3" in out
    assert "leg=prefill" not in out
    assert re.search(r"ME_2B1 pair=a-cd .* ok=true", out), out


def _dspec(pid, n_rows, k, margin, pre_d=0.0):
    """A spec whose chosen ids first differ at row k: the a-row there is a two-token tie of the given margin (tokens 4, 5),
    the c-row flips it; `pre_d` adds that much to the top logit of c on rows before k (a per-row KL on the pre rows)."""
    a = conf_rows(n_rows)
    c = a.copy()
    for i in range(k):
        if pre_d:
            c[i, int(a[i].argmax())] += pre_d
    a[k] = 0.0
    a[k, 4] = margin
    c[k] = 0.0
    c[k, 5] = margin
    a_ch, c_ch = argmaxes(a), argmaxes(c)
    assert a_ch[k] != c_ch[k]
    return vspec(pid, a=a, c=c, a_ch=a_ch, c_ch=c_ch)


def _first_div(pid, k):
    return 20 + e2e.N_MERGED[pid] + 5 - 1 + k


def test_vision_divergence_cuts_scored_rows(monkeypatch, capsys):  # U1 (b), refixtured to a near-tie at row j >= 8
    spec = _dspec("img256", 12, 10, 0.054)
    rc, out = _vrun(monkeypatch, capsys, _three(img256=spec))
    nb = 20 + 64 + 5
    l = _vline(out, "img256")
    assert f"first_div={nb - 1 + 10} " in l and "scored=11 " in l and "rows_a=12" in l, l  # rows 0..10 scored, 11 not
    assert f"near_tie_div={nb - 1 + 10} margin=0.054 " in out and "prompt_id=img256 kl_mean=0.000000 rows=10" in out, out
    assert rc == 0 and "ME_2B1 PASS" in out
    # mutation: no divergence -> all 12 rows are scored
    _, out2 = _vrun(monkeypatch, capsys, _three())
    assert "scored=12 " in _vline(out2, "img256")


def test_vision_prompt_id_drift_is_a_failure(monkeypatch, capsys):  # U1 (c)
    rc, out = _vrun(monkeypatch, capsys, _three(img576=vspec("img576", edit=(7, 77))))
    assert rc == 1 and "ME_2B1 PASS" not in out
    assert "vision render drift: first differing index 7" in out, out
    assert "ME_2B1 positions prompt_id=img576 requested=16 usable=0 drifted=1" in out
    assert "ME_2B1 prompts=2 positions=24 drifted=1" in out
    assert "prompt_id=img576 image_tokens" not in out  # the drifted rec is not scored


def test_vision_too_few_rows_at_confident_row_is_a_usable_failure(monkeypatch, capsys):  # U1 (d)
    a = conf_rows(12)
    rc, out = _vrun(monkeypatch, capsys, _three(img1024=vspec("img1024", a=a, c=a[:5])))
    assert rc == 1 and "ME_2B1 PASS" not in out
    assert "usable positions 5 of 16" in out, out
    assert "near_tie_div" not in out


def _pair_run(capsys, a_rows, c_rows):
    rows = _THRESH
    bnd = me_2b.resolve_2b1_bounds(rows, "inkling2_mini", 64, True)
    assert rows[bnd["a-cd"]]["value"] == 0.015 and rows[bnd["kl_max"]]["value"] == 1.8
    metrics, failures = {"pairs": {}}, []
    seqs = {"a": [dict(enumerate(a_rows))], "c": [dict(enumerate(c_rows))]}
    ok = me_2b.pair_gates(_vargs("o"), rows, bnd, [{"id": "p"}], seqs, [[]], 1, metrics, failures, None, 0, me_2b.VISION_PAIRS)
    return ok, failures, capsys.readouterr().out


def test_vision_pair_gate_negative_control_and_vision_only_lines(capsys):  # U1 (e), (f)
    a = conf_rows(16)
    assert all(0.4 <= float(np.exp(me_metrics.log_softmax(r)).max()) <= 0.6 for r in a)  # control validity: p1 in [0.4, 0.6]
    c = a.copy()
    for i in range(3, 16):
        c[i, int(a[i].argmax())] += 2.0
    ok, failures, out = _pair_run(capsys, a, c)
    assert not ok and re.search(r"ME_2B1 pair=a-cd .* ok=false", out), out
    assert "kl_mean" in failures[0]["reason"]
    # mutation (unperturbed): the same comparison passes
    ok2, failures2, out2 = _pair_run(capsys, a, a.copy())
    assert ok2 and not failures2 and re.search(r"ME_2B1 pair=a-cd .* ok=true", out2), out2
    # (f) vision pair_gates prints only the vision pairs line and pair=a-cd
    assert "ME_2B1 vision pairs=a-cd ref=decode bound=prefill_pair" in out2
    assert not re.search(r"pair=(a-b|a-c|b-c)\b", out2), out2


def test_vision_pair_gate_confident_opposite_argmax_names_kl_max(capsys):  # U1 (e2)
    a = conf_rows(16)
    c = a.copy()
    a[9] = 0.0
    a[9, 3] = 10.0
    c[9] = 0.0
    c[9, 5] = 10.0
    assert float(np.exp(me_metrics.log_softmax(a[9])).max()) >= 0.99 and float(np.exp(me_metrics.log_softmax(c[9])).max()) >= 0.99
    ok, failures, out = _pair_run(capsys, a, c)
    assert not ok and "kl_max" in failures[0]["reason"], failures


def _tie_rows(logits_a, logits_c):
    a = conf_rows(12)
    a[2] = 0.0
    a[2, 4], a[2, 5] = logits_a
    c = a.copy()
    c[2] = 0.0
    c[2, 4], c[2, 5] = logits_c
    a_ch, c_ch = argmaxes(a), argmaxes(c)
    assert a_ch[2] != c_ch[2]
    return a, c, a_ch, c_ch


def test_vision_divergence_at_confident_row_fails(monkeypatch, capsys):  # U1 (e3)
    a, c, a_ch, c_ch = _tie_rows((10.0, 0.0), (0.0, 10.0))  # a-row margin 10 > 3.5
    rc, out = _vrun(monkeypatch, capsys, _three(img256=vspec("img256", a=a, c=c, a_ch=a_ch, c_ch=c_ch)))
    assert rc == 1 and "ME_2B1 PASS" not in out and "INCONCLUSIVE" not in out
    assert f"confident divergence at {_first_div('img256', 2)} margin 10.000" in out and "near_tie_div" not in out, out


def test_vision_divergence_at_near_tie_ends_that_prompt(monkeypatch, capsys):  # U1 (e4)
    a, c, a_ch, c_ch = _tie_rows((2.0, 1.5), (1.5, 2.0))  # a-row margin 0.5 <= 3.5, KL tiny
    rc, out = _vrun(monkeypatch, capsys, _three(img256=vspec("img256", a=a, c=c, a_ch=a_ch, c_ch=c_ch)))
    assert rc == 0 and "ME_2B1 PASS" in out and "INCONCLUSIVE" not in out, out
    assert "near_tie_div=" in out and "ME_2B1 vision floor scored=27 need=24 short=img256 full=2" in out, out


def _kl_at(spec, k):
    return float(me_metrics.kl(spec["a"][k], spec["c"][k]))


def test_vision_near_tie_matrix_n1_n3b(monkeypatch, capsys):  # U1 (n1), (n2), (n3), (n3b)
    # (n1) the 054637Z shape: near-tie at the 4th row of img256, 53 and 47 equal rows
    rc, out = _vrun(monkeypatch, capsys, [_dspec("img256", 20, 3, 0.054), vspec("img576", 53), vspec("img1024", 47)])
    assert rc == 0 and "ME_2B1 PASS" in out, out
    assert f"near_tie_div={_first_div('img256', 3)} margin=0.054 " in out, out
    assert out.count(" kl_mean=") >= 3 and "prompt_id=img256 kl_mean=0.000000 rows=3" in out, out
    assert "ME_2B1 vision floor scored=104 need=24 short=img256 full=2" in out and "ME_2B1 prompts=3 " in out, out
    assert re.search(r"ME_2B1 pair=a-cd .* ok=true", out), out
    # (n2) all three near-tie at row 2 -> too few rows, clean pair
    rc, out = _vrun(monkeypatch, capsys, [_dspec(p, 12, 2, 0.054) for p in ("img256", "img576", "img1024")])
    assert rc == 75 and "full=0" in out and "ME_2B1 INCONCLUSIVE near-tie" in out and "ME_2B1 PASS" not in out, out
    # (n3) every rec near-tie at row 9 (not short): 27 >= 24 -> PASS
    rc, out = _vrun(monkeypatch, capsys, [_dspec(p, 12, 8, 0.054) for p in ("img256", "img576", "img1024")])
    assert rc == 0 and "ME_2B1 PASS" in out and "vision floor scored=27 need=24 short=none full=3" in out, out
    # (n3b) one rec, near-tie at row 3: 3 < need 8
    rc, out = _vrun(monkeypatch, capsys, [_dspec("img256", 12, 2, 0.054)])
    assert rc == 75 and "vision floor scored=3 need=8 " in out and "ME_2B1 PASS" not in out, out


def test_vision_near_tie_matrix_n4_n6(monkeypatch, capsys):  # U1 (n4), (n5), (n6)
    # (n4) divergent-row KL 1.7 on a short near-tie, the others KL 0 over 10 rows -> pooled kl_mean over the bound
    d = _dspec("img256", 12, 4, 3.05)
    assert 1.6 <= _kl_at(d, 4) <= 1.8 and 3.05 <= me_2b.NEAR_TIE_MARGIN
    rc, out = _vrun(monkeypatch, capsys, [d, vspec("img576", 10), vspec("img1024", 10)])
    assert rc == 1 and re.search(r"ME_2B1 pair=a-cd .* ok=false", out) and "ME_2B1 PASS" not in out, out
    assert "INCONCLUSIVE" not in out, out
    # (n5) confident divergence (margin 5.0) at row 12: failure, the rec is not in the pair
    rc, out = _vrun(monkeypatch, capsys, _three(img256=_dspec("img256", 20, 12, 5.0)))
    assert rc == 1 and f"confident divergence at {_first_div('img256', 12)} margin 5.000" in out, out
    assert "prompt_id=img256 kl_mean=" not in out and "ME_2B1 prompts=2 " in out, out
    # (n6) near-tie margin but KL > kl_max at the divergent row -> confident failure
    d = _dspec("img256", 20, 12, 3.3)
    assert _kl_at(d, 12) > 1.8
    rc, out = _vrun(monkeypatch, capsys, _three(img256=d))
    assert rc == 1 and "confident divergence at" in out and "near_tie_div" not in out, out


def test_vision_near_tie_matrix_n7_n10(monkeypatch, capsys):  # U1 (n7), (n8), (n9), (n10)
    # (n7) RT-103: 4 pre-divergence rows of KL ~0.33 on a short prompt; pooled over all rows alone would PASS
    d = _dspec("img256", 12, 4, 0.054, pre_d=1.7)
    assert _kl_at(d, 0) > 0.1
    rc, out = _vrun(monkeypatch, capsys, [d, vspec("img576", 50), vspec("img1024", 50)])
    m = re.search(r"prompt_id=img256 kl_mean=(\d\.\d+) rows=4", out)
    assert rc == 1 and m and float(m.group(1)) > 0.015 and "prompt kl_mean" in out, out
    assert re.search(r"ME_2B1 pair=a-cd .* ok=true", out) and "ME_2B1 PASS" not in out and "INCONCLUSIVE" not in out, out
    # (n8) RT-104: two short near-ties plus one full prompt -> INCONCLUSIVE
    rc, out = _vrun(monkeypatch, capsys, [_dspec("img256", 12, 0, 0.054), _dspec("img576", 12, 0, 0.054), vspec("img1024", 53)])
    assert rc == 75 and re.search(r"short=img256,img576 full=1", out) and "ME_2B1 PASS" not in out, out
    assert "prompt_id=img256 kl_mean=none rows=0" in out, out
    # (n9) RT-105: all three short near-ties with divergent-row KL 1.7 -> pair breach wins over INCONCLUSIVE
    specs = [_dspec(p, 12, 2, 3.05) for p in ("img256", "img576", "img1024")]
    rc, out = _vrun(monkeypatch, capsys, specs)
    assert rc == 1 and re.search(r"ME_2B1 pair=a-cd .* ok=false", out) and "INCONCLUSIVE" not in out, out
    assert "vision floor scored=9 need=24" in out, out
    # (n10) one confident divergence plus two short near-ties -> FAIL, not INCONCLUSIVE
    rc, out = _vrun(monkeypatch, capsys, [_dspec("img256", 20, 12, 5.0), _dspec("img576", 12, 0, 0.054),
                                          _dspec("img1024", 12, 0, 0.054)])
    assert rc == 1 and "INCONCLUSIVE" not in out and "confident divergence at" in out, out


@pytest.mark.parametrize("extra", [["--b-reps", "2"], ["--selfref"], ["--mtp"]])
def test_vision_arg_check_refuses_b_reps_selfref_mtp(extra, capsys):  # U1 (g), (g2)
    base = ["--tier", "2b1", "--gguf", "g", "--manifest", "m", "--vision", "--fixtures", "f", "--mmproj", "p",
            "--out", str(SCRATCH / "v2c-arg")]
    with pytest.raises(SystemExit) as e:
        me_2b.main(base + extra)
    assert e.value.code == 2 and "--vision does not combine with --b-reps > 1, --selfref or --mtp" in capsys.readouterr().err


def test_vision_image_rows_mismatch_is_a_failure(monkeypatch, capsys):  # U1 (h)
    rc, out = _vrun(monkeypatch, capsys, _three(img256=vspec("img256", img_s1=False)))
    assert rc == 1 and "ME_2B1 PASS" not in out
    assert "image rows 0 != 64" in out, out
    assert "ME_2B1 leg=decode image_path=prefill images=2" in out
    assert "prompt_id=img256 image_tokens" not in out
