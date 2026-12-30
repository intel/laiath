#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftests of the model-enable harness on synthetic fixtures (no GPU, no GGUF, no server).
Prints MANIFEST_SELFTEST / REPORT_SELFTEST / MARKER_SELFTEST lines; exit 0 when every assertion holds."""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import me_baseline  # noqa: E402
import me_2b  # noqa: E402
import me_client  # noqa: E402
import me_manifest  # noqa: E402
import me_metrics  # noqa: E402
def bcids_selftest():
    import types
    np = me_metrics.np
    here = Path(__file__).resolve().parent.parent
    scratch = here.parent.parent / ".laiath" / "tmp" / "run"
    scratch.mkdir(parents=True, exist_ok=True)
    man = {"model": "m1", "gguf_sha256": "abc"}
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        fx = {"model": "m1", "gguf_sha256": "abc", "generated_by": "engine", "source": "t",
              "sequences": [{"prompt_id": "p0", "ids": [1, 2, 3], "positions": [0, 2]}]}
        path = Path(d) / "fx.json"
        path.write_text(json.dumps(fx), encoding="utf-8")
        assert me_2b.load_bc_ids(path, man) == fx["sequences"]
        for field, bad in (("gguf_sha256", "zzz"), ("model", "other")):
            path.write_text(json.dumps(fx | {field: bad}), encoding="utf-8")
            try:
                me_2b.load_bc_ids(path, man)
            except ValueError as e:
                assert f"bc-ids fixture {field} mismatch (fixture {bad}, manifest {man[field]})" in str(e), e
            else:
                raise AssertionError(f"{field} mismatch accepted")
    # the committed fixture
    committed = json.loads((here / "refseq" / "qwen4_35b_a3b.bc_ids.json").read_text(encoding="utf-8"))
    ref = json.loads((here / "refseq" / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    assert committed["model"] == ref["model"] and committed["gguf_sha256"] == ref["gguf_sha256"]
    seqs = committed["sequences"]
    assert len(seqs) == 16 and [s["prompt_id"] for s in seqs] == [p["id"] for p in me_2b.prompts_2b()]
    for s in seqs:
        pos = s["positions"]
        assert len(pos) == 16 and all(x < y for x, y in zip(pos, pos[1:])) and pos[-1] == len(s["ids"]) - 1, s["prompt_id"]
    # pair_gates: b-c on the fixture rows, a-b / a-c on the live rows
    rows = me_metrics.load_thresholds()
    bnd = me_2b.resolve_2b1_bounds(rows, "qwen4_35b_a3b", 64)
    a_seqs, rng = _syn_seqs(n_seq=2, n_pos=200)
    live_b, live_c = _noisy(a_seqs, rng, 1.0), _noisy(a_seqs, rng, 1.0)
    fx_b, _ = _syn_seqs(n_seq=2, n_pos=200, seed=7)
    done = [{"id": "live-0"}, {"id": "live-1"}]
    args = types.SimpleNamespace(chunk=64)

    def gates(fx_c):
        metrics, failures = {"pairs": {}}, []
        bc = {"b": [fx_b], "c": fx_c, "ids": ["fx-0", "fx-1"], "path": "x.json"}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            me_2b.pair_gates(args, rows, bnd, done, {"a": a_seqs, "c": live_c}, [live_b], 1, metrics, failures, bc)
        return metrics, failures, buf.getvalue()

    m, f, _ = gates([{p: r.copy() for p, r in s.items()} for s in fx_b])
    assert m["pairs"]["b-c"]["kl_mean"] < 1e-9 and m["pairs"]["b-c"]["ok"] and m["pairs"]["b-c"]["source"] == "fixture:x.json", m
    live = me_2b.compare(a_seqs, live_b)
    assert abs(m["pairs"]["a-b"]["kl_mean"] - live["kl_mean"]) < 1e-12 and "source" not in m["pairs"]["a-b"]
    assert not any(x["prompt_id"].startswith("fx-") for x in f), f
    bad_c = [{p: r.copy() for p, r in s.items()} for s in fx_b]
    bad_c[1][3] = bad_c[1][3] + np.random.default_rng(1).normal(size=bad_c[1][3].shape) * 20.0
    m, f, _ = gates(bad_c)
    assert not m["pairs"]["b-c"]["ok"] and [x["prompt_id"] for x in f if "b-c" in x["reason"]] == ["fx-1"], f
    # --bc-ids is 2b1 only and not with --r2r
    for extra in (["--tier", "2b1", "--r2r", "--b-reps", "2"], ["--tier", "2b2"]):
        argv = ["--bc-ids", "x", "--gguf", "g", "--manifest", "m", "--out", "o"] + extra
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                me_2b.main(argv)
        except SystemExit as e:
            assert e.code == 2 and "--bc-ids" in err.getvalue(), err.getvalue()
        else:
            raise AssertionError(f"--bc-ids accepted with {extra}")
    print("BCIDS_SELFTEST PASS")


import me_report  # noqa: E402

TEMPLATE = ("{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}"
            "<think></think>{{- '<|im_end|>' }}")


def manifest_selftest():
    # ids: 0 <unk> (unknown), 1/2 think pair, 3 <|im_end|> (eos and turn end), 4 <|tool|>, 5 <|extra_end|> (not in the template), 6 text
    meta = {"tokenizer.ggml.tokens": ["<unk>", "<think>", "</think>", "<|im_end|>", "<|tool|>", "<|extra_end|>", "hello"],
            "tokenizer.ggml.token_type": [2, 3, 3, 3, 3, 3, 1],
            "tokenizer.ggml.eos_token_id": 3, "tokenizer.ggml.bos_token_id": 0, "tokenizer.chat_template": TEMPLATE}
    kw = dict(model="m", gguf_sha256="x", layer_kinds="MA", quant="q4_k", max_ctx=8, server_args=[], refseq="r.json")
    m = me_manifest.build(meta, hf_eos=[6], **kw)
    assert m["stop_ids"] == [3, 6], m["stop_ids"]
    assert m["control_markers"] == ["<|im_end|>", "<|tool|>", "<|extra_end|>"], m["control_markers"]
    assert m["think_markers"] == ["<think>", "</think>"] and m["thinking_default"] is True
    off = me_manifest.build(dict(meta, **{"tokenizer.chat_template": TEMPLATE.replace("else True", "else False")}), **kw)
    assert off["thinking_default"] is False and off["stop_ids"] == [3]
    plain = me_manifest.build(dict(meta, **{"tokenizer.chat_template": "{{- '<|im_end|>' }}"}), **kw)
    assert plain["think_markers"] == [] and plain["thinking_default"] is False
    # quant_key: dense fallback (type 12 = q4_k larger than type 14 = q6_k), MoE path unchanged, empty -> ValueError
    dense = [("blk.0.attn_q.weight", [4096, 4096], 12), ("blk.0.ffn_up.weight", [256, 256], 14),
             ("blk.0.attn_norm.weight", [4096], 0), ("token_embd.weight", [8, 4096], 14)]
    assert me_manifest.quant_key(dense) == "q4_k"
    moe = dense + [("blk.0.ffn_up_exps.weight", [256, 256, 4], 14)]
    assert me_manifest.quant_key(moe) == "q6_k"
    try:
        me_manifest.quant_key([("token_embd.weight", [8, 8], 14)])
    except ValueError as e:
        assert "no blk weight tensors" in str(e), str(e)
    else:
        raise AssertionError("quant_key accepted infos with no blk weights")
    # ggml type 42 (Q2_0, 64 elems / 18 bytes; Flash Next down experts) is sized, not a KeyError
    q2 = [("blk.0.ffn_gate_exps.weight", [256, 64, 4], 17), ("blk.0.ffn_down_exps.weight", [64, 256, 4], 42)]
    assert me_manifest.quant_key(q2) == "iq2_xs"  # 74 B/256 beats 72 B/256
    assert me_manifest.quant_key(q2[1:]) == "q2_0"
    # ggml type 40 (NVFP4, 64 elems / 36 bytes; Inkling-2-Mini experts) is sized and named
    nv = [("blk.0.ffn_up_exps.weight", [256, 64, 4], 40), ("blk.0.ffn_down_exps.weight", [64, 64, 4], 8)]
    assert me_manifest.quant_key(nv) == "nvfp4"  # 36864 B NVFP4 vs 17408 B Q8_0
    assert me_manifest.quant_key(nv[:1]) == "nvfp4"
    # Inkling-style template: <|content_thinking|> block, reasoning_effort default 0.9; <|end_message|> is not a stop id
    ik_tokens = ["<|content_model_end_sampling|>", "<|content_thinking|>", "<|end_message|>", "a"]
    ik_meta = {"tokenizer.ggml.tokens": ik_tokens, "tokenizer.ggml.token_type": [3, 3, 3, 1],
               "tokenizer.ggml.eos_token_id": 0,
               "tokenizer.chat_template": "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"
                                          "<|content_thinking|><|end_message|><|content_model_end_sampling|>"}
    ik = me_manifest.build(ik_meta, **kw)
    assert ik["think_markers"] == ["<|content_thinking|>"] and ik["thinking_default"] is True, ik
    # Muse-Glimmer-style template: reasoning_effort default level, reasoning as a `to=self` header turn, no think markers
    mg_tpl = ("{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}"
              "<|start|>assistant to=self<|message|><|eom|><|eot|>")
    mg_meta = {"tokenizer.ggml.tokens": ["<|eot|>", "<|eom|>", "a"], "tokenizer.ggml.token_type": [3, 3, 1],
               "tokenizer.ggml.eos_token_id": 0, "tokenizer.chat_template": mg_tpl}
    mg = me_manifest.build(mg_meta, **kw)
    assert mg["think_markers"] == [] and mg["thinking_default"] is True, mg
    mg_off = me_manifest.build(dict(mg_meta, **{"tokenizer.chat_template": mg_tpl.replace("'xhigh'", "'none'")}), **kw)
    assert mg_off["thinking_default"] is False, mg_off
    assert ik["stop_ids"] == [0], ik["stop_ids"]
    assert "<|end_message|>" in ik["control_markers"]
    print("MANIFEST_SELFTEST PASS")


def report_selftest():
    sample = [{"prompt_id": "a", "text": "x"}, {"prompt_id": "b", "text": "y"}]
    with tempfile.TemporaryDirectory() as d:
        for verdict in ("PASS", "FAIL"):
            line = me_report.write(d, "2a", verdict, model="m", samples=sample, metrics={"k": 1},
                                   failures=[{"prompt_id": "a", "position": None, "layer": None, "reason": "r"}],
                                   thresholds=[{"name": "t", "value": 1, "source": "s"}])
            r = json.loads((Path(d) / "me_2a.json").read_text(encoding="utf-8"))
            assert line == f"ME_2A {verdict}" and r["verdict"] == verdict and r["samples"] == sample
            # commit comes from `git rev-parse HEAD`; a synced tree without .git (remote /work) records ""
            assert r["thresholds"][0]["source"] == "s" and r["commit"] == me_report.git_commit()
        line = me_report.write(d, "2b2", "NOT_RUN", reference_level="none")
        r = json.loads((Path(d) / "me_2b2.json").read_text(encoding="utf-8"))
        assert line == "ME_2B2 NOT_RUN" and r["verdict"] != "PASS" and r["reference_level"] == "none"
        for bad, kw in (("PASS", {"samples": sample[:1]}), ("FAIL", {"samples": sample})):
            try:
                me_report.write(d, "2c", bad, **kw)
            except ValueError:
                continue
            raise AssertionError(f"an invalid {bad} report was written: {kw}")
    print("REPORT_SELFTEST PASS")


def marker_selftest():
    markers = ["<|im_end|>", "<eos>"]
    gram = "one two three four five six seven eight"
    table = [("plain answer", None),
             (f"text {markers[0]} text", "leaked control token '<|im_end|>'"),
             (f"{gram} " * 4, "8-word n-gram repeated 4 or more times"),
             (f"{gram} " * 3 + "nine", None)]
    for text, want in table:
        assert me_client.degeneracy_reason(text, markers) == want, (text, want)
    assert me_client.degeneracy_reason(f"{gram} " * 4 + markers[1], markers).startswith("leaked"), "marker is checked first"
    print(f"MARKER_SELFTEST planted={markers[0]} verdict="
          f"{'FAIL' if me_client.degeneracy_reason('x <|im_end|>', markers) else 'PASS'}")


def _synth_run(out, kl=0.01, content="forty-two", n_cells=2, nr_2b2=False, bad_2c=False):
    """A passing run in `out`: me_2a (n_cells cells, run 1 and 2), me_2b1, me_2b2, me_2c."""
    cells = [{"prompt_id": f"p{i}", "thinking": "off", "run": r, "content": f"{content}{i}", "reasoning": ""}
             for i in range(n_cells) for r in (1, 2)]
    samples = [{"prompt_id": "a", "text": "x"}, {"prompt_id": "b", "text": "y"}]
    me_report.write(out, "2a", "PASS", model="qwen36_35b_a3b", cells=cells, samples=samples)
    me_report.write(out, "2b1", "PASS", metrics={"kl_mean": kl, "top1_agreement": 0.9, "positions": 100}, samples=samples)
    if nr_2b2:
        me_report.write(out, "2b2", "NOT_RUN", reference_level="none")
    else:
        me_report.write(out, "2b2", "PASS", reference_level="full", metrics={"kl_mean": kl, "top1_lo95": 0.7}, samples=samples)
    me_report.write(out, "2c", "NOT_RUN" if bad_2c else "PASS", samples=samples)


def _row5(out, base_dir):
    """(exit code, printed text) of me_baseline.check."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = me_baseline.check("qwen36_35b_a3b", out, base_dir)
    return code, buf.getvalue()


def baseline_selftest():
    commit = me_report.git_commit()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _synth_run(d / "ok")
        _synth_run(d / "nr", nr_2b2=True)
        _synth_run(d / "bad", bad_2c=True)
        _synth_run(d / "worse", kl=0.02)
        with contextlib.redirect_stdout(io.StringIO()):
            assert me_baseline.promote("qwen36_35b_a3b", d / "bad", commit, d / "b_bad") == 1, "NOT_RUN 2c promoted"
            assert me_baseline.promote("qwen36_35b_a3b", d / "ok", "0" * 40, d / "b_bad") == 1, "another commit promoted"
            assert not (d / "b_bad").exists()
            assert me_baseline.promote("qwen36_35b_a3b", d / "ok", commit, d / "b_ok") == 0
            assert me_baseline.promote("qwen36_35b_a3b", d / "nr", commit, d / "b_nr") == 0
        assert json.loads((d / "b_nr" / "qwen36_35b_a3b.json").read_text(encoding="utf-8"))["2b2"] is None
        assert _row5(d / "ok", d / "b_ok")[0] == 0, "equal run must pass"
        code, text = _row5(d / "worse", d / "b_ok")
        assert code == 1 and "2b1 kl_mean" in text, text
    print("BASELINE_SELFTEST PASS")


def row5_selftest():
    commit = me_report.git_commit()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _synth_run(d / "base")
        with contextlib.redirect_stdout(io.StringIO()):
            me_baseline.promote("qwen36_35b_a3b", d / "base", commit, d / "b")
        _synth_run(d / "same")
        _synth_run(d / "byte", content="forty-twp")
        _synth_run(d / "missing", n_cells=1)
        code, text = _row5(d / "same", d / "b")
        assert code == 0 and "p0:off: IDENTICAL" in text and ": DIVERGED" not in text, text
        code, text = _row5(d / "byte", d / "b")
        assert code == 1 and "p0:off: DIVERGED" in text, text
        code, text = _row5(d / "missing", d / "b")
        assert code == 1 and "p1:off: ERROR" in text, text
        code, text = _row5(d / "same", d / "none")
        r = json.loads((d / "same" / "me_row5.json").read_text(encoding="utf-8"))
        assert code == 0 and text.strip() == "ME_ROW5 NOT_RUN" and r["verdict"] == "NOT_RUN", text
    print("ROW5_SELFTEST PASS")


def thresh_selftest():
    rows = me_metrics.load_thresholds()
    want = {"2b1.kl_mean.decode_pair", "2b1.kl_mean.prefill_pair", "2b1.kl_max", "2b2.iq2_xxs.kl_mean",
            "2b2.iq2_xxs.top1_lo95", "2b2.iq2_xxs.kl_p99",
            "2b2.q4_k.kl_mean", "2b2.q4_k.kl_p99", "2b2.q4_k.top1_lo95",
            "2b2.q5_k.kl_mean", "2b2.q5_k.kl_p99", "2b2.q5_k.top1_lo95",
            "2b2.q3_k.kl_mean", "2b2.q3_k.kl_p99", "2b2.q3_k.top1_lo95"}
    assert want <= set(rows), sorted(want - set(rows))
    for key, row in rows.items():
        assert row["value"] is not None and row["source"].strip(), key
        assert me_metrics.report_row(row)["proxy"] == row["source"].startswith("PROXY:"), key
    assert [k for k, r in rows.items() if me_metrics.report_row(r)["proxy"]] == [
        "2b1.kl_max", "2b1.qwen4_35b_a3b.kl_mean.prefill_pair", "2b1.qwen4_35b_a3b.kl_mean.decode_pair",
        "2b1.qwen4_35b_a3b.kl_max", "2b1.qwen4_35b_a3b.trim_rows",
        "2b1.qwen4_35b_a3b.c64.kl_mean.prefill_pair", "2b1.qwen4_35b_a3b.c64.kl_max",
        "2b1.qwen4_35b_a3b.c64.kl_max_confident", "2b2.iq2_xxs.kl_p99", "2b2.q4_k.kl_mean", "2b2.q4_k.kl_p99", "2b2.q4_k.top1_lo95",
        "2b2.q5_k.kl_mean", "2b2.q5_k.kl_p99", "2b2.q5_k.top1_lo95", "2b2.q3_k.kl_mean", "2b2.q3_k.kl_p99", "2b2.q3_k.top1_lo95",
        "2b2.qwen4_35b_a3b.shape_frac", "2b1.inkling2_mini.kl_mean.prefill_pair", "2b1.inkling2_mini.kl_max",
        "2b2.nvfp4.kl_mean", "2b2.nvfp4.kl_p99", "2b2.nvfp4.top1_lo95",
        # Muse-Glimmer PROXY rows appended to thresholds.json (iq3_xxs and dequant-parity 2b2 bounds)
        "2b2.iq3_xxs.kl_mean", "2b2.iq3_xxs.kl_p99", "2b2.iq3_xxs.top1_lo95", "2b2.iq3_xxs.ppl_ratio", "2b2.iq3_xxs.top1_expected",
        "2b2.muse_glimmer_dequant.kl_mean", "2b2.muse_glimmer_dequant.kl_p99",
        "2b2.muse_glimmer_dequant.top1_lo95", "2b2.muse_glimmer_dequant.ppl_ratio",
        "2b2.muse_glimmer_dequant.top1_expected"]
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "t.json"
        bad.write_text(json.dumps([{"key": "k", "value": 1, "source": " "}]), encoding="utf-8")
        try:
            me_metrics.load_thresholds(bad)
        except ValueError:
            print("THRESH_SELFTEST PASS")
            return
    raise AssertionError("a threshold row without a source was accepted")


def _trow(key, value):
    return {"key": key, "value": value, "source": "synthetic"}


def thresh_scope_selftest():
    sk = me_2b.scoped_key
    syn = {k: _trow(k, 1.0) for k in ("2b1.kl_max", "2b1.m1.kl_max", "2b1.m1.c64.kl_max")}
    assert sk(syn, "2b1.kl_max", "m1", 64) == "2b1.m1.c64.kl_max"
    assert sk(syn, "2b1.kl_max", "m1", 16) == "2b1.m1.kl_max"
    assert sk(syn, "2b1.kl_max", "m1", None) == "2b1.m1.kl_max"
    assert sk(syn, "2b1.kl_max", "m2", 64) == "2b1.kl_max"
    assert sk(syn, "2b1.kl_max_confident", "m1", 64) is None  # exact lookup: no partial match
    glob = {k: _trow(k, 0.5) for k in ("2b1.kl_max", "2b1.kl_mean.decode_pair", "2b1.kl_mean.prefill_pair")}
    scoped = glob | {k: _trow(k, 0.2) for k in ("2b1.m1.c64.kl_max", "2b1.m1.c64.kl_max_confident",
                                                "2b1.m1.c64.kl_mean.prefill_pair")}
    b = me_2b.resolve_2b1_bounds(scoped, "m1", 64)
    assert b == {"kl_max": "2b1.m1.c64.kl_max", "kl_max_confident": "2b1.m1.c64.kl_max_confident",
                 "a-b": "2b1.kl_mean.decode_pair", "a-c": "2b1.kl_mean.decode_pair",
                 "b-c": "2b1.m1.c64.kl_mean.prefill_pair"}, b
    assert me_2b.resolve_2b1_bounds(scoped, "m1", 16)["b-c"] == "2b1.kl_mean.prefill_pair"  # no c64 fall-through to c16
    real = me_metrics.load_thresholds()
    b2 = me_2b.resolve_2b1_bounds(real, "m2", 64)
    assert b2["kl_max_confident"] is None, b2
    keys = list(dict.fromkeys(k for k in (b2["kl_max"], b2["kl_max_confident"], b2["a-b"], b2["a-c"], b2["b-c"]) if k))
    assert keys == ["2b1.kl_max", "2b1.kl_mean.decode_pair", "2b1.kl_mean.prefill_pair"], keys
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        me_2b.thresholds_used("2b1", real, keys)
    assert [l.split()[2] for l in buf.getvalue().splitlines()] == [f"key={k}" for k in keys], buf.getvalue()
    pend = scoped | {"2b1.m1.c64.kl_max": _trow("2b1.m1.c64.kl_max", "VALUE PENDING")}
    try:
        me_2b.resolve_2b1_bounds(pend, "m1", 64)
    except ValueError:
        pass
    else:
        raise AssertionError("a VALUE PENDING row resolved")
    fr = real["2b2.qwen4_35b_a3b.shape_frac"]
    assert fr["value"] == 0.5 and fr["source"].startswith("PROXY:"), fr
    assert [real[k]["value"] for k in ("2b1.kl_mean.decode_pair", "2b1.kl_mean.prefill_pair", "2b1.kl_max")] == [0.01, 0.002, 0.1]
    m = "2b1.qwen4_35b_a3b"
    want_v = {f"{m}.kl_mean.prefill_pair": 0.015, f"{m}.kl_mean.decode_pair": 0.019, f"{m}.kl_max": 1.8, f"{m}.c64.kl_mean.prefill_pair": 0.0086,
              f"{m}.c64.kl_max": 1.8, f"{m}.c64.kl_max_confident": 1.8}
    for k, v in want_v.items():
        assert real[k]["value"] == v and isinstance(real[k]["value"], float) and v > 0, k
        assert real[k]["source"].startswith("PROXY:"), k
    assert f"{m}.kl_max_confident" not in real
    assert sorted(k for k in real if k.startswith(f"{m}.c")) == sorted(k for k in want_v if ".c64." in k)
    q64 = me_2b.resolve_2b1_bounds(real, "qwen4_35b_a3b", 64)
    assert q64 == {"kl_max": f"{m}.c64.kl_max", "kl_max_confident": f"{m}.c64.kl_max_confident",
                   "a-b": f"{m}.kl_mean.decode_pair", "a-c": f"{m}.kl_mean.decode_pair",
                   "b-c": f"{m}.c64.kl_mean.prefill_pair"}, q64
    q16 = me_2b.resolve_2b1_bounds(real, "qwen4_35b_a3b", 16)
    assert q16 == {"kl_max": f"{m}.kl_max", "kl_max_confident": None,
                   "a-b": f"{m}.kl_mean.decode_pair", "a-c": f"{m}.kl_mean.decode_pair",
                   "b-c": f"{m}.kl_mean.prefill_pair"}, q16
    print("THRESH_SCOPE_SELFTEST PASS")


def _pstat(kl_max, n_conf=100, kl_mean=0.001, conf=0.0001, top1=0.99):
    return {"positions": 10, "missing": [], "kl_mean": kl_mean, "kl_max": kl_max, "kl_max_confident": conf,
            "n_confident": n_conf, "top1": top1, "worst": (0, 3)}


def median_selftest():
    agg = me_2b.aggregate_reps([_pstat(0.9), _pstat(0.1), _pstat(0.1)])
    assert agg["kl_max"] == 0.1 and agg["worst_rep"] in (1, 2), agg
    assert me_2b.pair_check(agg, 0.01, 0.2)[0]
    tail = me_2b.aggregate_reps([_pstat(0.9)] * 3)  # positive control: every rep carries the tail -> not ok
    ok, why = me_2b.pair_check(tail, 0.01, 0.2)
    assert not ok and "kl_max" in why, why
    one = me_2b.aggregate_reps([_pstat(0.3)])
    assert one["kl_max"] == 0.3 and one["n_confident"] == 100 and one["reps"] == 1, one
    assert me_2b.aggregate_reps([_pstat(0.1, n_conf=7), _pstat(0.1, n_conf=3)])["n_confident"] == 3
    print("MEDIAN_SELFTEST PASS")


def _syn_seqs(n_seq=2, n_pos=200, vocab=50, seed=0):
    rng = me_metrics.np.random.default_rng(seed)
    return [{p: rng.normal(size=vocab) * 2.0 for p in range(n_pos)} for _ in range(n_seq)], rng


def _noisy(seqs, rng, sd):
    return [{p: r + rng.normal(size=r.shape) * sd for p, r in s.items()} for s in seqs]


def _bump(seqs, si, pos, rng, scale):
    """Copy of `seqs` with row (si, pos) replaced by a row `scale` standard deviations away."""
    out = [dict(s) for s in seqs]
    out[si][pos] = rng.normal(size=out[si][pos].shape) * scale
    return out


def rowtrim_selftest():
    import re
    import types
    kl = me_metrics.kl
    real = me_metrics.load_thresholds()
    m = "2b1.qwen4_35b_a3b.trim_rows"
    assert me_2b.resolve_2b1_trim(real, "qwen4_35b_a3b", 16) == (m, 2)
    assert me_2b.resolve_2b1_trim(real, "qwen4_35b_a3b", 64) == (m, 2)
    assert me_2b.resolve_2b1_trim(real, "minicpm5_15b_a25b", 16) == (None, 0)
    for bad in (True, -1, 2.0):
        try:
            me_2b.resolve_2b1_trim({"2b1.trim_rows": _trow("2b1.trim_rows", bad)}, "m1", 16)
        except ValueError:
            pass
        else:
            raise AssertionError(f"trim value {bad!r} resolved")
    # (iv) drop_top_rows
    ref, rng = _syn_seqs(n_seq=2, n_pos=128, vocab=50, seed=3)
    cand = _noisy(ref, rng, 0.02)
    cand = _bump(cand, 1, 17, rng, 6.0)
    ref_copy, cand_copy = [dict(s) for s in ref], [dict(s) for s in cand]
    r2, c2, cut = me_2b.drop_top_rows(ref, cand, 2)
    assert [len(s) for s in ref] == [128, 128] and all(ref[i].keys() == ref_copy[i].keys() for i in (0, 1)), "input mutated"
    assert all(cand[i].keys() == cand_copy[i].keys() for i in (0, 1)), "input mutated"
    assert len(cut) == 2 and cut[0][2] >= cut[1][2] and (cut[0][0], cut[0][1]) == (1, 17), cut
    assert [r.keys() for r in r2] == [r.keys() for r in c2], cut
    assert sum(len(s) for s in r2) == 254 and sum(len(s) for s in c2) == 254
    assert (1, 17) not in {(i, p) for i, s in enumerate(r2) for p in s}
    z = me_2b.drop_top_rows(ref, cand, 0)
    assert z[0] is ref and z[1] is cand and z[2] == []
    # (ii) one sensitive row: fails untrimmed, passes trimmed, `trimmed=` names it
    one = _bump(_noisy(ref, rng, 0.02), 0, 43, rng, 8.0)
    assert float(kl(ref[0][43], one[0][43])) >= 2.5
    rows = {"2b1.kl_max": _trow("2b1.kl_max", 1.8), "2b1.kl_mean.decode_pair": _trow("2b1.kl_mean.decode_pair", 0.015),
            "2b1.kl_mean.prefill_pair": _trow("2b1.kl_mean.prefill_pair", 0.015)}
    bnd = me_2b.resolve_2b1_bounds(rows, "m1", 16)
    done = [{"id": "w-0"}, {"id": "w-1"}]
    args = types.SimpleNamespace(chunk=16)

    def gates(x, trim, c=None):
        metrics, failures = {"pairs": {}}, []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = me_2b.pair_gates(args, rows, bnd, done, {"a": ref, "c": x if c is None else c}, [x], 1, metrics, failures, None, trim)
        return ok, metrics, failures, buf.getvalue()

    ok0, m0, f0, out0 = gates(one, 0)
    assert not ok0, out0
    ok2, m2, f2, out2 = gates(one, 2)
    assert ok2 and not f2, out2
    assert m2["pairs"]["a-b"]["trim"] == 2 and m2["pairs"]["a-b"]["trimmed"].startswith("w-0:43;"), m2["pairs"]["a-b"]
    assert m2["pairs"]["a-b"]["raw_kl_max"] >= 2.5 and "trim" not in m0["pairs"]["a-b"]
    # (v) printed format
    assert not any("trim=" in l for l in out0.splitlines())
    pat = re.compile(r"kl_max_bound=\S+ .* trim=2 raw_kl_mean=\S+ raw_kl_max=\S+ trimmed=\S+ ok=(true|false)$")
    pair_lines = [l for l in out2.splitlines() if l.startswith("ME_2B1 pair=")]
    assert len(pair_lines) == 3 and all(pat.search(l) for l in pair_lines), out2
    # (iii) gross-defect negatives at trim 2
    five = _noisy(ref, rng, 0.02)
    for p in (3, 9, 27, 50, 99):
        five = _bump(five, 1, p, rng, 8.0)
    assert all(float(kl(ref[1][p], five[1][p])) >= 1.74 for p in (3, 9, 27, 50, 99))
    assert not gates(five, 2)[0]
    three = _noisy(ref, rng, 0.02)
    for p in (3, 9, 27):
        three = _bump(three, 0, p, rng, 8.0)
    assert all(float(kl(ref[0][p], three[0][p])) >= 2.5 for p in (3, 9, 27))
    ok3, m3, f3, out3 = gates(three, 2)
    assert not ok3 and "kl_max" in f3[0]["reason"], f3
    shifted = _noisy(ref, rng, 1.0)
    assert me_2b.compare(ref, shifted)["kl_mean"] >= 0.02 and not gates(shifted, 2)[0]
    print("ROWTRIM_SELFTEST PASS")


def shape_selftest():
    ref, rng = _syn_seqs()
    loose = {"kl_mean": 10.0, "kl_p99": 10.0, "top1_lo95": 0.0}
    dflt = _noisy(ref, rng, 0.1)
    # (i) shape error far above the default arm's: only the delta clause fails
    r1 = me_2b.shape_check(ref, dflt, _noisy(ref, rng, 1.0), 0.5, loose)
    assert not r1["ok"] and len(r1["reasons"]) == 1 and "delta_bound" in r1["reasons"][0], r1
    assert r1["delta"] > max(0.5 * r1["kl_default"], me_2b.SHAPE_DELTA_FLOOR)
    # (ii) shape equal to the default arm (delta 0) but over a tight kl_mean bound: only the arm clause fails
    kl_d = me_2b.compare(ref, dflt)["kl_mean"]
    r2 = me_2b.shape_check(ref, dflt, [dict(s) for s in dflt], 0.5, loose | {"kl_mean": 0.5 * kl_d})
    assert not r2["ok"] and r2["delta"] == 0.0 and len(r2["reasons"]) == 1 and "shape kl_mean" in r2["reasons"][0], r2
    assert r2["ratio"] == float("inf")
    # (iii) two independent equal-size noises under the bounds
    a_arm, b_arm = _noisy(ref, rng, 0.3), _noisy(ref, rng, 0.3)
    r3 = me_2b.shape_check(ref, a_arm, b_arm, 0.5, loose)
    assert r3["ok"] and 0.0 < r3["ratio"] < float("inf"), r3
    print(f"SHAPE_SELFTEST ratio={r3['ratio']:.4g} delta={r3['delta']:.4g} delta_bound={r3['delta_bound']:.4g}")
    # (iv) one position missing from the shape arm: only the common positions are used
    gap = [dict(s) for s in b_arm]
    del gap[0][7]
    r4 = me_2b.shape_check(ref, a_arm, gap, 0.5, loose)
    assert r4["ok"] and r4["positions"] == r3["positions"] - 1, r4
    print("SHAPE_SELFTEST PASS")


def r2r_selftest():
    np = me_metrics.np
    base = {("p", i): np.arange(8, dtype=np.float32) + i for i in range(5)}
    got = me_2b.r2r_identity([base, {k: v.copy() for k, v in base.items()}, dict(base)])
    assert got == (5, 5, True, None), got
    bumped = {k: v.copy() for k, v in base.items()}
    bumped[("p", 2)][3] = np.nextafter(bumped[("p", 2)][3], np.float32(np.inf))
    got = me_2b.r2r_identity([base, bumped])
    assert got == (5, 4, False, ("p", 2)), got
    assert me_2b.r2r_identity([{}, {}])[2] is False and me_2b.r2r_identity([])[2] is False
    short = {k: v for k, v in base.items() if k != ("p", 0)}  # a row held by one rep only is not identical
    assert me_2b.r2r_identity([base, short])[1:3] == (4, False)
    print("R2R_SELFTEST PASS")


def confident_selftest():
    np = me_metrics.np

    def lg(probs):
        return np.log(np.asarray(probs, dtype=np.float64))

    ref_hi = lg([0.95] + [0.05 / 7] * 7)
    cand_flat = lg([0.3] + [0.1] * 7)  # cand p1 0.3: the row stays in the stratum through the ref side
    # both p1 < 0.9 (0.476, 0.632); KL(lo_a||lo_b) ~1.67 exceeds the confident row's ~0.96
    lo_a, lo_b = lg([0.5, 0.3, 0.2, 0.01, 0.01, 0.01, 0.01, 0.01]), lg([0.05] * 7 + [0.6])
    ref, cand = [{0: ref_hi, 1: lo_a}], [{0: cand_flat, 1: lo_b}]
    mx, n = me_2b.confident_max(ref, cand)
    assert n == 1 and abs(mx - float(me_metrics.kl(ref_hi, cand_flat))) < 1e-12, (mx, n)
    assert float(me_metrics.kl(lo_a, lo_b)) > mx  # the excluded row has the larger KL, so exclusion decides the max
    mx0, n0 = me_2b.confident_max(ref, cand, p1_min=0.0)  # positive control: without the cut the row is included
    assert n0 == 2 and mx0 > mx, (mx0, n0)
    assert me_2b.confident_max([{1: lo_a}], [{1: lo_b}]) == (0.0, 0)
    agg = me_2b.aggregate_reps([_pstat(0.01, n_conf=0)])
    assert not me_2b.pair_check(agg, 0.01, 0.1, 0.1)[0]
    assert me_2b.pair_check(agg, 0.01, 0.1, None)[0]
    print("CONFIDENT_SELFTEST PASS")


def kl_selftest():
    np = me_metrics.np
    uniform = np.zeros(4)
    q = np.log([0.5, 0.25, 0.125, 0.125])
    assert abs(me_metrics.kl(uniform, q) - 0.25 * math.log(2)) < 1e-12
    assert me_metrics.kl(uniform, uniform) == 0.0
    assert abs(me_metrics.kl(q + 1000.0, q + 10.0)) < 1e-12, "log-softmax must be shift invariant"
    assert me_metrics.kl(uniform, np.array([2.0, 0, 0, 0])) > 0.01, "a shifted distribution must exceed the 2b1 bound"
    assert abs(me_metrics.p99(range(1, 101)) - 99.01) < 1e-9
    assert abs(me_metrics.wilson_lo95(8, 10) - 0.4902) < 5e-4 and me_metrics.wilson_lo95(0, 0) == 0.0
    assert me_metrics.wilson_lo95(10, 10) < 1.0 and me_metrics.wilson_lo95(0, 10) == 0.0
    assert abs(me_metrics.nmse([1, 2], [1, 1]) - 0.2) < 1e-12 and me_metrics.nmse([0, 0], [0, 0]) == 0.0
    dp = me_metrics.dp_stats([uniform], [np.log([0.5, 0.25, 0.125, 0.125])])
    assert abs(dp["mean_dp"] - 0.25) < 1e-12 and abs(dp["rms_dp"] - 0.25) < 1e-12 and abs(dp["p50"] - 0.25) < 1e-12
    with tempfile.TemporaryDirectory() as d:
        mat = np.arange(24, dtype="<f4").reshape(3, 8)
        mat.tofile(Path(d) / "logits.bin")
        lines = [{"phase": "prefill", "seq": 0, "pos": 0, "row": 0, "n_vocab": 8, "chunk": 0, "chosen": None},
                 {"phase": "prefill", "seq": 0, "pos": 1, "row": 2, "n_vocab": 8, "chunk": 0, "chosen": None},
                 {"phase": "decode", "seq": 0, "pos": 2, "row": None, "n_vocab": 8, "chunk": None, "chosen": 5}]
        (Path(d) / "logits.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines), encoding="utf-8")
        got = me_metrics.read_logits(d)
        assert [g[0] for g in got] == lines and got[2][1] is None
        assert (got[0][1] == mat[0]).all() and (got[1][1] == mat[2]).all()
        del got  # the rows are memmap views; Windows cannot delete a mapped file
        with open(Path(d) / "logits.bin", "ab") as f:  # a row still being written by the server (unindexed, partial)
            np.arange(5, dtype="<f4").tofile(f)
        got = me_metrics.read_logits(d)
        assert [g[0] for g in got] == lines and (got[1][1] == mat[2]).all(), "a partial trailing row must not break the read"
        del got
        assert me_metrics.read_logits(Path(d) / "absent") == []
    print("KL_SELFTEST PASS")


def layerdiag_selftest():
    np = me_metrics.np
    zero = np.zeros(4)
    assert abs(me_metrics.cosine_similarity(np.ones(4), 3 * np.ones(4)) - 1.0) < 1e-12
    assert me_metrics.cosine_similarity(np.array([1.0, 0]), np.array([0, 1.0])) == 0.0
    assert me_metrics.cosine_similarity(zero, np.ones(4)) == 0.0

    def dump(d, eps, size=16):
        rng = np.random.default_rng(7)
        hf = [rng.standard_normal(size).astype("<f4") for _ in eps]
        (d / "hf").mkdir(parents=True), (d / "eng").mkdir(parents=True)
        for i, (h, e) in enumerate(zip(hf, eps)):
            h.tofile(d / "hf" / f"layer_{i}.f32")
            (h * (1 + e)).astype("<f4").tofile(d / "eng" / f"layer_{i}.f32")
        return d / "hf", d / "eng"

    kinds, eps = "MEAMEA", [0.01, 0.01, 0.01, 0.01, 0.01 * math.sqrt(10), 0.01]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        res = me_metrics.layer_diag(*dump(d / "jump", eps), kinds)
        assert res["first_jump_layer"] == 4 and not res["warnings"], res
        assert [r["layer"] for r in res["by_kind"]["E"]] == [1, 4] and len(res["staircase"]) == 6
        assert all(abs(r["cosine"] - 1) < 1e-3 for r in res["staircase"]) and "status" not in res
        flat = me_metrics.layer_diag(*dump(d / "flat", [0.01] * 6), kinds)
        assert flat["first_jump_layer"] is None, "no planted jump must give no jump layer"
        hf, eng = dump(d / "shape", [0.01] * 6)
        np.zeros(8, dtype="<f4").tofile(eng / "layer_2.f32")
        res = me_metrics.layer_diag(hf, eng, kinds)
        assert any("layer 2: shape mismatch" in w for w in res["warnings"]) and res["staircase"][2]["cosine"] is None
        assert not {"status", "verdict"} & set(res) and all(not {"status", "verdict"} & set(r) for r in res["staircase"])
        (eng / "layer_5.f32").unlink()
        assert any("layer-count mismatch" in w for w in me_metrics.layer_diag(hf, eng, kinds)["warnings"])
    print("LAYERDIAG_SELFTEST PASS")


def positions_selftest():
    assert me_2b.sample_positions(10, 30, 4) == [9, 16, 22, 29]
    assert me_2b.sample_positions(10, 12, 50) == [9, 10, 11]
    assert me_2b.sample_positions(5, 5, 3) == [4]
    ok, why = me_2b.usable_ok(16, 7, 9)
    assert not ok and why == "usable positions 7 of 16 (drifted 9)", why
    assert me_2b.usable_ok(16, 8)[0] and not me_2b.usable_ok(4, 3)[0] and me_2b.usable_ok(4, 4)[0]
    seq = [{"prompt_id": "p", "prompt_ids": [1, 2], "continuation_ids": [3], "text": "x"}]
    rec = me_2b.refseq_record("m", "sha", 8, seq)
    assert set(rec) == {"model", "gguf_sha256", "generated_by", "max_new", "sequences"} and rec["generated_by"] == "engine"
    assert rec["sequences"] == [{"prompt_id": "p", "prompt_ids": [1, 2], "continuation_ids": [3]}]
    np = me_metrics.np
    flat, peak = np.zeros(4), np.array([5.0, 0, 0, 0])
    s = me_2b.compare([{1: flat, 2: flat}, {3: flat, 65: flat}], [{1: flat, 2: flat}, {3: flat, 65: peak}])
    assert s["worst"] == (1, 65) and s["positions"] == 4 and not s["missing"], s
    with tempfile.TemporaryDirectory() as d:
        fails = [me_2b.failure("p", "pair a-b over bound")]
        samples = [{"prompt_id": "a", "text": "x"}, {"prompt_id": "b", "text": "y"}]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            me_2b.write_report(d, "2b1", False, fails, samples=samples)
        r = json.loads((Path(d) / "me_2b1.json").read_text(encoding="utf-8"))
        assert buf.getvalue().strip() == "ME_2B1 FAIL: pair a-b over bound" and r["failures"] == fails, buf.getvalue()

    class Det:
        decode = staticmethod(lambda ids: "".join(map(chr, ids)))

    class Srv:
        base, bos_id = "http://x", None

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        logits, ids_file = d / "logits", d / "ids.jsonl"
        logits.mkdir()

        def fake_prefill(base, text, max_tokens=1):
            ids = [ord(c) for c in text]
            if len(ids) == 3:  # retokenization drift at position 2
                ids = ids + [0]
            n = me_2b.n_lines(logits)
            with open(logits / "logits.bin", "ab") as f:
                np.full(4, len(ids), dtype="<f4").tofile(f)
            with open(logits / "logits.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"phase": "prefill", "seq": 0, "pos": len(ids) - 1, "row": n, "n_vocab": 4,
                                    "chunk": 0, "chosen": None}) + "\n")
            with open(ids_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ids": ids}) + "\n")
            return ""

        real, me_2b.raw_prefill = me_2b.raw_prefill, fake_prefill
        try:
            rows, drifted = me_2b.prefix_rows(Srv, (logits, ids_file), [65, 66, 67, 68, 69], [1, 2, 4], Det)
        finally:
            me_2b.raw_prefill = real
        assert drifted == [2] and sorted(rows) == [1, 4], (drifted, sorted(rows))
        assert float(rows[4][0]) == 5.0 and float(rows[1][0]) == 2.0
        del rows

        # canonical prefix (RT-30/31/35): fake raw_prefill whose engine ids come from `retok_fn(ids)`
        ids = list(range(65, 81))
        nb, bound = 3, 0.1  # bound = thresholds.json 2b1.kl_max
        state = {}

        def canon_prefill(base, text, max_tokens=1):
            with open(ids_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"ids": state["fn"]([ord(c) for c in text])}) + "\n")
            return ""

        def canon(fn):
            state["fn"] = fn
            return me_2b.canonical_len(Srv, (logits, ids_file), ids, Det)

        me_2b.raw_prefill = canon_prefill
        try:
            # (a) backward merge: retok merges ids[5:7]
            m, retok = canon(lambda t: t[:5] + [999] + t[7:])
            assert m == 5, m
            pos = me_2b.sample_positions(nb, min(len(ids) - 1, m + 1), 16)
            assert pos == [2, 3, 4, 5], pos
            assert me_2b.canon_region(nb, len(ids), m) == len(pos) == 4
            clean = {k: flat for k in pos}
            spike = dict(clean) | {5: peak}
            s = me_2b.compare([spike], [clean])
            assert s["kl_max"] > bound and s["worst"] == (0, 5), s
            # positive control: a spike past the sampled region is not seen
            late = dict(clean) | {8: peak}
            assert me_2b.compare([{k: late[k] for k in pos}], [clean])["kl_max"] <= bound
            # (b) forward split: retok splits ids[7] into two ids
            m, retok = canon(lambda t: t[:7] + [998, 997] + t[8:])
            assert m == 7, m
            pos = me_2b.sample_positions(nb, min(len(ids) - 1, m + 1), 16)
            assert pos[-1] == 7 and me_2b.canon_region(nb, len(ids), m) == 7 - nb + 2, pos
            # (c) no split
            m, retok = canon(lambda t: t)
            assert m == len(ids) and me_2b.sample_positions(nb, min(len(ids) - 1, m + 1), 16) == \
                me_2b.sample_positions(nb, len(ids) - 1, 16)
            # (d) merge at index 1 ends inside the prompt
            m, retok = canon(lambda t: t[:1] + [996] + t[2:])
            assert m < nb, m
            reason = (f"canonical prefix ends inside the prompt ({m} of {nb} ids; engine "
                      f"ids[{nb-1}:{nb+1}]={ids[nb-1:nb+1]} retokenized={retok[nb-1:nb+1]})")
            assert str(ids[nb - 1:nb + 1]) in reason and str(retok[nb - 1:nb + 1]) in reason
            # request error is named as a canonical probe failure
            def boom(base, text, max_tokens=1):
                raise RuntimeError("HTTP 500")
            me_2b.raw_prefill = boom
            try:
                me_2b.canonical_len(Srv, (logits, ids_file), ids, Det)
                raise AssertionError("no error")
            except RuntimeError as e:
                assert str(e) == "canonical probe: HTTP 500", str(e)
        finally:
            me_2b.raw_prefill = real
        # (e) per-prompt guard: region 4 rows, --positions 16, continuation 13
        good, why = me_2b.region_guard(4, 13, 16)
        assert not good and "region 4 rows < min(--positions 16, continuation 13)" in why, why
        assert me_2b.region_guard(13, 13, 16)[0] and me_2b.region_guard(16, 40, 16)[0]
        # (f) aggregate guard: regions 2 + 2 of continuations 13 + 13
        frac = (2 + 2) / (13 + 13)
        assert frac < me_2b.CANON_FRAC_MIN and not frac >= me_2b.CANON_FRAC_MIN
        assert (13 + 13) / (13 + 13) >= me_2b.CANON_FRAC_MIN
    print("POSITIONS_SELFTEST PASS")


def test_kv_pool_tee():
    """C-KVLINE consumer side: Server._pump prints a line starting [kv_pool] to stdout unchanged, and not other lines."""
    import subprocess
    line = "[kv_pool] pool_blocks=136 block_bytes=1835008 kv_mb=238"
    code = f"print({line!r}); print('plain log line')"
    with tempfile.TemporaryDirectory() as d:
        srv = object.__new__(me_client.Server)
        srv.lines, srv._lock = [], __import__("threading").Lock()
        srv.log_path = Path(d) / "server.log"
        srv.proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            srv._pump()
        srv.proc.wait()
        assert buf.getvalue().splitlines() == [line], buf.getvalue()
        assert srv.lines == [line, "plain log line"], srv.lines
    print("KV_POOL_SELFTEST PASS")


def test_kv_pool_tee_kv_failure_lines():
    """K2: a FATAL line and the Inkling2 load one-shots print; an INKLING2-RADIX line and a plain line do not."""
    import subprocess
    bridged = ("2026-12-16T05:07:33.123456Z ERROR laiath_engine_bridge: [LAIATH] run_prefill_chunk FATAL "
               "(defer-not-kill): kind=other err=boom real_target=\"laiath_engine::state::driver\"")
    shown = [bridged,
             "INKLING2-KV-POOL blocks=40 logical=32 cushion=8 block_bytes=2097152 max_concurrent=4 source=formula",
             "INKLING2-KV-BACKING ranks=48 page=64", "INKLING2-CONV-POOL slots=4"]
    hidden = ["INKLING2-RADIX hit=1", "plain log line"]
    code = "; ".join(f"print({x!r})" for x in shown + hidden)
    def pump(d):
        srv = object.__new__(me_client.Server)
        srv.lines, srv._lock = [], __import__("threading").Lock()
        srv.log_path = Path(d) / "server.log"
        srv.proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            srv._pump()
        srv.proc.wait()
        return buf.getvalue().splitlines()

    with tempfile.TemporaryDirectory() as d:
        assert pump(d) == shown
        # negative control: without the substring tuple the bridged line is not printed
        saved = me_client.TEE_SUBSTRINGS
        me_client.TEE_SUBSTRINGS = ()
        try:
            assert pump(d) == shown[1:]
        finally:
            me_client.TEE_SUBSTRINGS = saved
    print("KV_FAILURE_TEE_SELFTEST PASS")


def test_wait_ready_server_tail():
    """K2: wait_ready False + exited process prints SERVER_EXIT and SERVER_TAIL lines; a ready server prints none."""
    import subprocess
    import threading
    text = "load refused: pool 40 is below the minimum 129"

    def make(d, code):
        srv = object.__new__(me_client.Server)
        srv.lines, srv._lock = [], threading.Lock()
        srv.log_path = Path(d) / "server.log"
        srv.base, srv.phase, srv.t0, srv.env = "http://127.0.0.1:1", "p", 0.0, {}
        srv.proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8")
        srv._th = threading.Thread(target=srv._pump, daemon=True)
        srv._th.start()
        srv.proc.wait()
        return srv

    real = (me_client.wait_ready, me_client.echo_phase, me_client.http_json)
    try:
        with tempfile.TemporaryDirectory() as d:
            me_client.wait_ready = lambda base, proc: False
            srv = make(d, f"import sys; print({text!r}); sys.exit(1)")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert srv.wait_ready() is False
            out = buf.getvalue().splitlines()
            assert "SERVER_EXIT code=1" in out, out
            assert f"SERVER_TAIL {text}" in out, out
        with tempfile.TemporaryDirectory() as d:  # negative control: ready server
            me_client.wait_ready = lambda base, proc: True
            me_client.echo_phase = lambda *a, **k: None
            me_client.http_json = lambda *a, **k: (404, None)
            srv = make(d, f"print({text!r})")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert srv.wait_ready() is True
            assert "SERVER_TAIL" not in buf.getvalue() and "SERVER_EXIT" not in buf.getvalue(), buf.getvalue()
        with tempfile.TemporaryDirectory() as d:  # cause line first, even when an unrelated line ends the log
            me_client.wait_ready = lambda base, proc: False
            code = ("import sys; print('engine_init failed: Error: draft load'); print('unrelated tail line'); "
                    "sys.exit(1)")
            srv = make(d, code)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                assert srv.wait_ready() is False
            out = buf.getvalue().splitlines()
            assert out.index("SERVER_CAUSE engine_init failed: Error: draft load") < out.index(
                "SERVER_TAIL unrelated tail line"), out
        with tempfile.TemporaryDirectory() as d:  # positive control: no failure line, no cause line
            me_client.wait_ready = lambda base, proc: False
            srv = make(d, "import sys; print('plain'); sys.exit(1)")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                srv.wait_ready()
            assert "SERVER_CAUSE" not in buf.getvalue(), buf.getvalue()
    finally:
        me_client.wait_ready, me_client.echo_phase, me_client.http_json = real
    print("SERVER_TAIL_SELFTEST PASS")


def test_tool_thinking():
    """2c tool_call / stream_eq: thinking on iff the manifest lists think_markers, else the key is omitted."""
    import me_2c_e2e
    on = {"think_markers": ["<think>", "</think>"]}
    assert me_2c_e2e.tool_thinking(on) is True
    assert me_2c_e2e.tool_thinking({"think_markers": []}) is None
    assert me_2c_e2e.tool_thinking({}) is None
    prompt = {"messages": [{"role": "user", "content": "x"}]}
    body = me_2c_e2e.chat(prompt, "tool", me_2c_e2e.tool_thinking(on), max_tokens=512)
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["temperature"] == 0 and body["max_tokens"] == 512
    assert "chat_template_kwargs" not in me_2c_e2e.chat(prompt, "tool", me_2c_e2e.tool_thinking({}), max_tokens=512)
    print("TOOL_THINKING_SELFTEST PASS")


def test_runtime_path_keeps_systemroot():
    """On Windows a server env built from {} carries SystemRoot, so a child's socket bind does not fail 10106."""
    import os
    import subprocess
    if os.name != "nt":
        return
    env = me_client.runtime_path({})
    assert any(k.upper() == "SYSTEMROOT" for k in env), sorted(env)
    code = "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print('BIND-OK')"
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "BIND-OK" in r.stdout, r.stdout + r.stderr
    print("SYSTEMROOT_SELFTEST PASS")


def refseq_chunk_selftest():
    """run_refseq launches its server at the engine default prefill chunk (no chunk argument)."""
    import argparse
    calls = []

    class FakeServer:
        def wait_ready(self):
            return False

        def stop(self):
            pass

        def exit_code(self):
            return 0

    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeServer()

    real = me_2b.start_server
    base = me_client.REPO / ".laiath" / "tmp" / "run"
    base.mkdir(parents=True, exist_ok=True)
    me_2b.start_server = stub
    try:
        with tempfile.TemporaryDirectory(dir=base) as out:
            a = argparse.Namespace(out=out, max_ctx=None, max_new=None, sequences="all")
            manifest = {"refseq": "r.json", "max_ctx": 8, "model": "m", "gguf_sha256": "s"}
            with contextlib.redirect_stdout(io.StringIO()):
                rc = me_2b.run_refseq(a, manifest, None)
            assert rc == 1, rc
            assert not (Path(out) / "r.json").exists() and not (me_client.REPO / "r.json").exists()
    finally:
        me_2b.start_server = real
    assert len(calls) == 1, calls
    args, kwargs = calls[0]
    assert len(args) == 5, args
    assert kwargs.get("chunk") is None, kwargs
    print("REFSEQ_CHUNK_SELFTEST PASS")


def env_echo_selftest():
    """ME_ENV lines are read from the server's env (srv.env); the knob reaches it or the line says unset; margin_lines."""
    import argparse
    import os
    import me_2c_e2e
    knob = "LAIATH_PREFILL_ONEDNN_DETERMINISTIC"
    captured = []

    class StubServer:
        def __init__(self, exe, gguf, argv, env, out_dir):
            self.env = dict(env)
            captured.append(self.env)

        def start(self):
            pass

    real_server, saved = me_client.Server, os.environ.get(knob)
    me_client.Server = StubServer
    try:
        for value, want in (("1", "1"), (None, "unset")):
            if value is None:
                os.environ.pop(knob, None)
            else:
                os.environ[knob] = value
            for tag, run_it in (("s1", "2b"), ("2c", "2c")):
                a = argparse.Namespace(env_allow=[knob], max_ctx=None, pool_blocks=None, exe="e", gguf="g")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    if run_it == "2b":
                        me_2b.start_server(a, {"server_args": [], "max_ctx": 8}, "out", tag, {})
                    else:
                        me_2c_e2e.env_echo(tag, StubServer("e", "g", [], me_client.strip_env(os.environ, [knob]), "o"), [knob])
                line = f"ME_ENV server={tag} {knob}={want}"
                assert line in buf.getvalue().splitlines(), (buf.getvalue(), line)
                assert (knob in captured[-1]) == (value is not None), captured[-1]
        a = argparse.Namespace(env_allow=[], max_ctx=None, pool_blocks=None, exe="e", gguf="g")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            me_2b.start_server(a, {"server_args": [], "max_ctx": 8}, "out", "s1", {})
            me_2c_e2e.env_echo("2c", StubServer("e", "g", [], {}, "o"), [])
        assert "ME_ENV" not in buf.getvalue(), buf.getvalue()
    finally:
        me_client.Server = real_server
        if saved is None:
            os.environ.pop(knob, None)
        else:
            os.environ[knob] = saved
    lines = me_2b.margin_lines("a-b", {"kl_mean": 0.002, "kl_max": 0.5, "kl_max_confident": 0.1},
                               {"kl_mean": 0.004, "kl_max": 1.0, "kl_max_confident": None})
    assert lines == ["ME_2B1 margin pair=a-b stat=kl_mean value=0.002 bound=0.004 ratio=0.5",
                     "ME_2B1 margin pair=a-b stat=kl_max value=0.5 bound=1 ratio=0.5"], lines
    print("ENV_ECHO_SELFTEST PASS")


def test_me2b_mtp_flag():
    """--mtp keeps MTP on for server s1 only; mtp_counts sums the `[q4m_mtp] done` lines; --mtp is refused off 2b1."""
    import argparse
    captured = []

    class StubServer:
        def __init__(self, exe, gguf, argv, env, out_dir):
            self.env = dict(env)
            captured.append(list(argv))

        def start(self):
            pass

    real = me_client.Server
    me_client.Server = StubServer
    try:
        man = {"server_args": [], "max_ctx": 8}
        for mtp, tag, want in ((False, "s1", True), (True, "s1", False), (True, "s2", True)):
            a = argparse.Namespace(env_allow=[], max_ctx=None, pool_blocks=None, exe="e", gguf="g", mtp=mtp)
            me_2b.start_server(a, man, "out", tag, {})
            assert ("--no-mtp" in captured[-1]) == want, (mtp, tag, captured[-1])
        a = argparse.Namespace(env_allow=[], max_ctx=None, pool_blocks=None, exe="e", gguf="g")  # no mtp attr
        me_2b.start_server(a, man, "out", "s1", {})
        assert "--no-mtp" in captured[-1], captured[-1]
    finally:
        me_client.Server = real
    lines = ["[q4m_mtp] route=mtp", "[q4m_mtp] done rounds=3 drafted=6 accepted=4 k=2 finish=stop", "noise",
             "[q4m_mtp] done rounds=5 drafted=10 accepted=7 k=2 finish=length"]
    assert me_2b.mtp_counts(lines) == (16, 11), me_2b.mtp_counts(lines)
    assert me_2b.mtp_counts(["[q4m_mtp] route=ar reason=x"]) == (0, 0)  # drafted 0 -> ME_2B1 FAIL mtp-not-used
    try:
        me_2b.main(["--tier", "2b2", "--mtp", "--gguf", "g", "--manifest", "m", "--out", "o"])
    except SystemExit as e:
        assert e.code == 2, e.code
    else:
        raise AssertionError("--mtp accepted with --tier 2b2")
    print("ME2B_MTP_SELFTEST PASS")


def test_me2b_refseq_dspark_keeps_spec():
    """--no-mtp is dropped only for the refseq server when LAIATH_ME_EXTRA_ARGV carries --dspark-draft (C-ARGV)."""
    import argparse
    import os
    captured = []

    class StubServer:
        def __init__(self, exe, gguf, argv, env, out_dir):
            self.env = dict(env)
            captured.append(list(argv))

        def start(self):
            pass

    real, saved = me_client.Server, os.environ.get("LAIATH_ME_EXTRA_ARGV")
    me_client.Server = StubServer
    try:
        a = argparse.Namespace(env_allow=[], max_ctx=None, pool_blocks=None, exe="e", gguf="g", tier="refseq")
        man = {"server_args": [], "max_ctx": 8}
        cases = (("", "refseq", True), ("--foo 1", "refseq", True), ("--dspark-draft /m/d.gguf", "refseq", False),
                 ("--x --dspark-draft d", "refseq", False), ("--dspark-draft d", "s1", True), ("--dspark-draft d", "s2", True))
        for extra, tag, want in cases:
            os.environ["LAIATH_ME_EXTRA_ARGV"] = extra
            me_2b.start_server(a, man, "out", tag, {})
            assert ("--no-mtp" in captured[-1]) == want, (extra, tag, captured[-1])
            # --no-mtp leaves a DSpark draft loaded: a non-refseq server with a draft must carry --no-dspark (AR rows)
            assert ("--no-dspark" in captured[-1]) == ("--dspark-draft" in extra and tag != "refseq"), (extra, tag)
        os.environ.pop("LAIATH_ME_EXTRA_ARGV", None)
        me_2b.start_server(a, man, "out", "refseq", {})
        assert "--no-mtp" in captured[-1] and "--no-dspark" not in captured[-1], captured[-1]
    finally:
        me_client.Server = real
        if saved is None:
            os.environ.pop("LAIATH_ME_EXTRA_ARGV", None)
        else:
            os.environ["LAIATH_ME_EXTRA_ARGV"] = saved


def test_radix_spec_greedy_leg():
    """chat(logprobs=False) sends no logprobs; count_spec_rounds counts per window; the leg fails on 0 rounds or an AR diff."""
    import me_radix_hit as rh
    sent = []

    class Srv:
        base = "http://x"

        def snapshot(self):
            return []

    real = me_client.http_json
    real_await = rh.await_route
    me_client.http_json = lambda url, body: (sent.append(body) or (200, {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}))
    rh.await_route = lambda srv, n_r, n_c: (None, [])
    try:
        rh.chat(Srv(), [{"role": "user", "content": "q"}], logprobs=False)
        rh.chat(Srv(), [{"role": "user", "content": "q"}])
    finally:
        me_client.http_json, rh.await_route = real, real_await
    assert "logprobs" not in sent[0] and "top_logprobs" not in sent[0], sent[0]
    assert sent[1].get("logprobs") is True and sent[1].get("top_logprobs") == 5, sent[1]
    with tempfile.TemporaryDirectory(dir=_tmp_root()) as d:
        log = Path(d) / "server.log"
        l1 = "INKLING2-SPEC round=1 drafted=3\nnoise\n"
        l2 = "\x1b[2mINKLING2-SPEC round=2\x1b[0m\nINKLING2-SPEC round=3\n"
        log.write_bytes((l1 + l2).encode("utf-8"))
        n1, n2 = len(l1.encode()), len((l1 + l2).encode())
        assert rh.count_spec_rounds(log, 0, n1) == 1
        assert rh.count_spec_rounds(log, n1, n2) == 2
        assert rh.count_spec_rounds(log, 0, 0) == 0

    def r(text, fin="stop"):
        return {"text": text, "finish": fin}

    plan = [({"name": "t"}, [None, None])]
    ar, tw = {"t": [r("a"), r("b")]}, {"t": [r("a"), r("b")]}
    good = rh.spec_leg_stats(plan, {"t": [r("a"), r("b")]}, {"t": [2, 1]}, tw, ar)
    assert good["pass"] and (good["n"], good["equal"], good["ar_equal"], good["with_rounds"], good["rounds"]) == (2, 2, 2, 2, 3)
    assert not rh.spec_leg_stats(plan, {"t": [r("a"), r("b")]}, {"t": [2, 0]}, tw, ar)["pass"]  # a turn with 0 rounds
    assert not rh.spec_leg_stats(plan, {"t": [r("a"), r("x")]}, {"t": [1, 1]}, tw, ar)["pass"]  # differs from twin and AR
    assert not rh.spec_leg_stats(plan, {"t": [r("a"), r("b")]}, {"t": [1, 1]}, tw, {"t": [r("a"), r("z")]})["pass"]  # AR diff only
    assert not rh.spec_leg_stats(plan, {"t": [r("a"), r("b", "length")]}, {"t": [1, 1]}, tw, ar)["pass"]  # finish differs
    assert (good["ar_tie"], good["ar_ok"]) == (0, 2)
    # one near-tie turn counts as ar_ok; a non-tie replacement fails
    tie_ar = _tie_resp(["The", " town"], [None, 0.159], "The town")
    sp_tie = {"text": "The city", "reasoning": "", "finish": "stop"}
    tw2 = {"t": [r("a"), sp_tie]}
    st = rh.spec_leg_stats(plan, {"t": [r("a"), sp_tie]}, {"t": [1, 1]}, tw2, {"t": [r("a"), tie_ar]})
    assert st["pass"] and (st["ar_equal"], st["ar_tie"], st["ar_ok"]) == (1, 1, 2), st
    wide = _tie_resp(["The", " town"], [None, 0.30], "The town")
    assert not rh.spec_leg_stats(plan, {"t": [r("a"), sp_tie]}, {"t": [1, 1]}, tw2, {"t": [r("a"), wide]})["pass"]
    # a reasoning divergence takes its dump result: a dump tie passes, a mismatch / missing entry fails
    ar_r = dict(r("a"), reasoning="r1")
    sp_r = dict(r("b"), reasoning="r2")
    tw3 = {"t": [r("a"), sp_r]}
    dtie = {"k": 3, "margin": 0.159, "ar_tok": "x", "sp_tok": "y", "src": "dump"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = rh.spec_leg_stats(plan, {"t": [r("a"), sp_r]}, {"t": [1, 1]}, tw3, {"t": [r("a"), ar_r]}, dump={("t", 1): (dtie, "")})
    assert st["pass"] and (st["ar_equal"], st["ar_tie"], st["ar_ok"]) == (1, 1, 2), st
    assert "TIE transcript=t turn=1 src=dump k=3" in buf.getvalue(), buf.getvalue()
    for dmp in ({("t", 1): (None, "dump-mismatch")}, {}, None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st = rh.spec_leg_stats(plan, {"t": [r("a"), sp_r]}, {"t": [1, 1]}, tw3, {"t": [r("a"), ar_r]}, dump=dmp)
        assert not st["pass"] and st["ar_ok"] == 1, st
        assert "AR-DIVERGE transcript=t turn=1 reason=" + ("dump-mismatch" if dmp else "reasoning") in buf.getvalue()


def _tie_resp(tokens, margins, text, reasoning="", finish="stop", marker=False, alts=None):
    """AR reply whose token i has rank-2 ' city' (margin margins[i]; None = no near alternative: margin 5)."""
    lp = []
    if marker:
        lp.append((("</think>", None, json.dumps(-0.1)), ()))
    for tok, m in zip(tokens, margins):
        b = tuple(tok.encode())
        base = 5.0 if m is None else m
        # alts: optional (token, extra margin) list replacing the single rank-2 " city" alternative (rank 2, rank 3, ...)
        alt_l = alts if alts is not None and m is not None else [(" city", 0.0)]
        tops = [(tok, b, json.dumps(-1.0))]
        tops += [(a, tuple(a.encode()), json.dumps(-1.0 - base - d)) for a, d in alt_l]
        lp.append(((tok, b, json.dumps(-1.0)), tuple(tops)))
    return {"text": text, "reasoning": reasoning, "finish": finish, "lp": lp}


def test_ar_tie():
    import me_radix_hit as rh
    assert rh.TIE_TOL == 0.25
    sp = {"text": "The city", "reasoning": "", "finish": "stop"}
    ar = _tie_resp(["The", " town"], [None, 0.159], "The town")
    t = rh.ar_tie(ar, sp)
    assert t is not None and t["k"] == 1 and abs(t["margin"] - 0.159) < 1e-9 and (t["ar_tok"], t["sp_tok"]) == (" town", " city"), t
    # a marker token (reasoning close) is skipped in the walk
    ar_m = _tie_resp(["The", " town"], [None, 0.159], "The town", marker=True)
    assert rh.ar_tie(ar_m, sp) is not None
    assert rh.ar_tie(_tie_resp(["The", " town"], [None, 0.30], "The town"), sp) is None  # margin too wide
    assert rh.ar_tie(ar, {"text": "The dog", "reasoning": "", "finish": "stop"}) is None  # spec token is not rank 2
    assert rh.ar_tie({"text": "The town", "reasoning": "", "finish": "stop"}, sp) is None  # no lp: unalignable
    assert rh.ar_tie(ar, dict(sp, text="The town", finish="length")) is None  # finish-only difference
    # spec token is rank 3 (rank 2 is another token, margin to rank 2 within TIE_TOL): not a tie
    ar3 = _tie_resp(["The", " town"], [None, 0.159], "The town", alts=[(" town2", 0.0), (" city", 0.05)])
    assert rh.ar_tie(ar3, sp) is None
    # equal NON-EMPTY reasoning: the walk is in content coordinates (the lp covers content tokens only)
    ar_r = _tie_resp(["The", " town"], [None, 0.159], "The town", reasoning="think")
    sp_r = {"text": "The city", "reasoning": "think", "finish": "stop"}
    t = rh.ar_tie(ar_r, sp_r)
    assert t is not None and t["k"] == 1 and t["src"] == "api" and abs(t["margin"] - 0.159) < 1e-9, t
    assert rh._ar_tie(ar_r, dict(sp_r, reasoning="other")) == (None, "reasoning")


def test_dump_tie():
    import numpy as np
    import me_radix_hit as rh
    # ids: 0 "The", 1 " town", 2 " city", 3 " dog", 4 marker (no bytes), 5 "think"
    table = {0: b"The", 1: b" town", 2: b" city", 3: b" dog", 4: b"", 5: b"think"}
    piece = table.__getitem__
    s_ar = b"think town" + b"The"  # the flip token " town" is inside the reasoning bytes
    s_sp = b"think city" + b"The"

    def rows(margin, top=1, second=2, pos0=3, gap=False):
        out = []
        for n, ch in enumerate([5, 1, 4, 0]):
            row = np.full(6, -10.0, dtype=np.float32)
            if n == 1:
                row[top], row[second] = 2.0, 2.0 - margin
            else:
                row[ch] = 5.0
            pos = pos0 + n + (1 if gap and n == 2 else 0)
            out.append(({"phase": "prefill" if n == 0 else "decode", "seq": 7, "pos": pos, "chosen": ch}, row))
        return out

    t, why = rh._dump_tie(s_ar, s_sp, rows(0.159), piece)
    assert why == "" and t["k"] == 1 and t["src"] == "dump" and abs(t["margin"] - 0.159) < 1e-4, (t, why)
    assert (t["ar_tok"], t["sp_tok"]) == (" town", " city"), t
    assert rh._dump_tie(s_ar, s_sp, rows(0.30), piece) == (None, "margin")
    assert rh._dump_tie(s_ar, b"think dog" + b" The", rows(0.159), piece) == (None, "rank2")  # spec on a non-rank-2 token
    assert rh._dump_tie(s_ar, s_sp, rows(0.159, top=2, second=1), piece) == (None, "rank")  # argmax != chosen
    assert rh._dump_tie(s_ar, s_ar + b"x", rows(0.159), piece) == (None, "align")  # the difference lies past every token
    assert rh._dump_tie(s_ar, s_sp, rows(0.159, gap=True), piece) == (None, "dump-rows")
    assert rh._dump_tie(s_ar, s_sp, [], piece) == (None, "dump-rows")
    assert rh._dump_tie(s_ar, s_sp, rows(0.159, second=4), piece) == (None, "rank2")  # rank 2 is a marker token
    assert rh.TIE_TOL == 0.25
    # V13c (LAIATH_ME_BG_LOAD=3): filler seqs with ids-only rows interleave before the AR re-run in the same dump;
    # the first row's seq is a filler, so the judge must take the seq whose pieces walk s_ar
    filler = [({"phase": "prefill" if n == 0 else "decode", "seq": 2, "pos": 29 + n, "chosen": 3}, None) for n in range(4)]
    mixed = filler[:2] + rows(0.159)[:2] + filler[2:] + rows(0.159)[2:]
    picked = rh._dump_seq_rows(mixed, s_ar, piece)
    assert [ln["seq"] for ln, _ in picked] == [7, 7, 7, 7], picked
    t, why = rh._dump_tie(s_ar, s_sp, picked, piece)
    assert why == "" and t["src"] == "dump" and abs(t["margin"] - 0.159) < 1e-4, (t, why)
    assert rh._dump_seq_rows([], s_ar, piece) == []
    assert [ln["seq"] for ln, _ in rh._dump_seq_rows(filler, s_ar, piece)] == [2] * 4  # no AR seq: first seq, judge says why


def _tmp_root():
    base = me_client.REPO / ".laiath" / "tmp" / "run"
    base.mkdir(parents=True, exist_ok=True)
    return base


def test_perf_mtp_line():
    """judge() carries laiath_metrics.features; mtp_line sums drafted/accepted, `PERF_MTP none` when absent."""
    import me_perf_roofline as pr
    resp = {"choices": [{"message": {"content": "hello"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 8},
            "laiath_metrics": {"actual_prefill_tokens": 100, "prefill_ms": 10.0, "decode_tps": 50.0,
                               "features": {"m5_mtp_drafted": 6, "m5_mtp_accepted": 3}}}
    r1 = pr.judge(resp, 100, 8, [])
    assert r1["features"] == {"m5_mtp_drafted": 6, "m5_mtp_accepted": 3}, r1["features"]
    resp2 = json.loads(json.dumps(resp))
    resp2["laiath_metrics"]["features"] = {"m5_mtp_drafted": 2, "m5_mtp_accepted": 1}
    r2 = pr.judge(resp2, 100, 8, [])
    assert pr.mtp_line([r1, r2]) == "PERF_MTP drafted=8 accepted=4 accept_rate=0.5", pr.mtp_line([r1, r2])
    del resp["laiath_metrics"]["features"]
    r3 = pr.judge(resp, 100, 8, [])
    assert r3["features"] == {} and pr.mtp_line([r3, pr.failed_record("x")]) == "PERF_MTP none"
    print("PERF_MTP_SELFTEST PASS")


def test_baseline_dir():
    """promote/check keep their output lines with --baseline-dir; --manifest supplies a manifest with no committed file."""
    commit = me_report.git_commit()
    model = "stub_nomanifest_model"
    assert not (me_baseline.HERE / "manifests" / f"{model}.json").exists()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        man = d / "man.json"
        man.write_text(json.dumps({"gguf_sha256": "x", "server_args": ["--a"]}), encoding="utf-8")
        for name, nr, want in (("rec", False, "2b2=recorded"), ("nr", True, "2b2=absent")):
            _synth_run(d / name, nr_2b2=nr)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = me_baseline.main(["promote", "--model", model, "--from", str(d / name), "--commit", commit,
                                         "--baseline-dir", str(d / f"b_{name}"), "--manifest", str(man)])
            out = buf.getvalue().strip()
            path = d / f"b_{name}" / f"{model}.json"
            assert code == 0 and out == f"ME_BASELINE promoted {path} cells=2 {want}", out
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = me_baseline.main(["check", "--model", model, "--from", str(d / name),
                                         "--baseline-dir", str(d / f"b_{name}")])
            lines = buf.getvalue().splitlines()
            assert code == 0 and "2/2 IDENTICAL, 0/2 DIVERGED" in lines, lines
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                me_baseline.main(["promote", "--model", model, "--from", str(d / "rec"), "--commit", commit,
                                  "--baseline-dir", str(d / "b_default")])
        except FileNotFoundError as e:
            assert f"manifests" in str(e) and model in str(e), str(e)
        else:
            raise AssertionError("default manifest path was not read")
    print("BASELINE_DIR_SELFTEST PASS")


def test_tierb_args_and_dump_filter():
    """V09c / C-BGLOAD: me_tierb args default to the old server values; the dump filter drops foreign lines."""
    import me_tierb
    src = (Path(me_tierb.__file__)).read_text(encoding="utf-8")
    assert '"--max-concurrent", str(a.max_concurrent)' in src and "default=520" in src and "default=32768" in src
    lines = [json.dumps({"i": i, "n": n, "ids": [0] * n}, separators=(",", ":")) for i, n in enumerate([5, 9, 7, 9, 3])]
    kept = me_tierb.filter_dump(lines, [5, 7, 3])  # 9, 9 are background fillers
    recs = [json.loads(k) for k in kept]
    assert [r["n"] for r in recs] == [5, 7, 3] and [r["i"] for r in recs] == [0, 1, 2], recs
    assert me_tierb.filter_dump(lines, [5, 9, 7, 9, 3]) == lines  # nothing foreign: unchanged
    # positive control: an own request with no matching line, or an unknown count, never silently drops lines
    assert me_tierb.filter_dump(lines, [5, 42]) == lines
    assert me_tierb.filter_dump(lines, [5, None]) == lines
    print("TIERB_FILTER_SELFTEST PASS")


def test_me2b_bgload_filter():
    """V07c / C-BGLOAD: me_2b drops filler rows from the prompt-ids dump and attributes C-LOGITS lines by seq."""
    import inspect
    filler = "Filler 2: write a short story about a lighthouse keeper."
    src = inspect.getsource(me_client)
    assert 'f"Filler {i}: write a short story about a lighthouse keeper."' in src, \
        "me_client._bg_filler text changed: update me_2b.BG_FILLER_RE"
    assert me_2b.BG_FILLER_RE.search(filler) and not me_2b.BG_FILLER_RE.search("Count to three.")

    class Det:  # ids are code points
        def decode(self, ids):
            return "".join(chr(i) for i in ids)
    det = Det()
    enc = lambda s: [ord(c) for c in s]  # noqa: E731
    own_a, own_b = enc("<u>Count to three.</u>"), enc("<u>Count to three.</u><a>One")
    fill = enc("<u>" + filler + "</u>")
    tmp_root = me_client.REPO / ".laiath" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as d:
        p = Path(d) / "ids.jsonl"
        rows = [fill, own_a, fill, fill, own_b, fill]
        p.write_text("".join(json.dumps({"i": i, "n": len(r), "ids": r}) + "\n" for i, r in enumerate(rows)),
                     encoding="utf-8")
        assert me_2b.read_ids(p) == rows  # no detok: positional rows unchanged
        assert me_2b.read_ids(p, det) == [own_a, own_b]
        assert me_2b.read_ids(Path(d) / "missing.jsonl", det) == []

    def line(seq, phase, pos, chosen):
        return ({"phase": phase, "seq": seq, "pos": pos, "row": 0, "chosen": chosen}, None)
    gen = "Hi!"
    rows = [line(7, "decode", 40, 1),                     # filler already decoding before this request
            line(9, "prefill", 29, ord("x")),             # filler prefill at another pos
            line(8, "prefill", 12, ord("H")),             # own prefill
            line(9, "decode", 30, ord("y")),
            line(8, "decode", 13, ord("i")),
            line(10, "prefill", 12, ord("Q")),            # filler with the same prompt length
            line(8, "decode", 14, ord("!")),
            line(10, "decode", 13, ord("q"))]
    assert me_2b.own_seq(rows, 0, 12, det, gen) == [2, 4, 6]
    assert me_2b.own_seq(rows, 3, 12) == [5, 7]  # n0 past the own prefill: seq 8 starts on a decode line here
    try:
        me_2b.own_seq(rows, 0, 12)  # same-pos tie, no text to break it: never a guess
    except RuntimeError as e:
        assert "2 seqs" in str(e), e
    else:
        raise AssertionError("same-pos tie without text was attributed")
    try:
        me_2b.own_seq(rows, 0, 99, det, gen)
    except RuntimeError as e:
        assert "0 seqs" in str(e), e
    else:
        raise AssertionError("no prefill at pos attributed")
    print("ME2B_BGLOAD_FILTER_SELFTEST PASS")


def torn_tail_selftest():
    """V07c 20261219T042059Z: a C-BGLOAD filler line still being written (no newline yet) is left out by every
    reader of a server-appended file; complete files, absent files, blank lines and a bad middle line behave as before."""
    import numpy as np
    tmp_root = me_client.REPO / ".laiath" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as d:
        d = Path(d)
        p = d / "ids.jsonl"
        done = "".join(json.dumps({"i": i, "n": 2, "ids": [i, i + 1]}) + "\n" for i in range(3))
        p.write_text(done + "\n" + '{"i": 3, "n": 3, "ids": [7, 8', encoding="utf-8")  # blank line + torn tail
        assert me_metrics.read_jsonl(p) == [{"i": i, "n": 2, "ids": [i, i + 1]} for i in range(3)]
        assert me_2b.read_ids(p) == [[0, 1], [1, 2], [2, 3]]
        p.write_text(done + json.dumps({"i": 3, "n": 1, "ids": [9]}), encoding="utf-8")  # complete, no newline: kept
        assert me_2b.read_ids(p)[-1] == [9]
        p.write_bytes(done.encode() + b'{"i": 3, "s": "\xe4\xb8')  # multi-byte character cut in half
        assert len(me_metrics.read_jsonl(p)) == 3
        p.write_text(done + "{bad\n" + done, encoding="utf-8")
        try:
            me_metrics.read_jsonl(p)
        except ValueError:
            pass
        else:
            raise AssertionError("a bad middle line was skipped")
        assert me_metrics.read_jsonl(d / "missing.jsonl") == []

        ld = d / "logits"
        ld.mkdir()
        nv = 4
        np.arange(3 * nv, dtype="<f4").tofile(ld / "logits.bin")
        idx = "".join(json.dumps({"phase": "decode", "seq": 1, "pos": i, "row": i, "n_vocab": nv, "chosen": 0}) + "\n"
                      for i in range(2))
        (ld / "logits.jsonl").write_text(idx + '{"phase": "decode", "seq": 2, "po', encoding="utf-8")
        assert me_2b.n_lines(ld) == 2
        rows = me_metrics.read_logits(ld)
        assert len(rows) == 2 and float(rows[1][1][0]) == nv
        del rows  # Windows: release the memmap before the dir is removed
        import gc
        gc.collect()
    print("TORN_TAIL_SELFTEST PASS")


def test_manifest_server_args_no_max_ctx():
    """me_2a_smoke / me_2b / me_2c_e2e append --max-ctx from the manifest `max_ctx` key; the server's clap parser
    refuses a second --max-ctx (exit 2), so no committed manifest may carry it in `server_args`."""
    mdir = Path(__file__).resolve().parents[1] / "manifests"
    for p in sorted(mdir.glob("*.json")):
        args = [str(x) for x in json.loads(p.read_text(encoding="utf-8")).get("server_args", [])]
        assert "--max-ctx" not in args, f"{p.name}: --max-ctx in server_args (set the max_ctx key instead)"
    print("MANIFEST_ARGS_SELFTEST PASS")


if __name__ == "__main__":
    env_echo_selftest()
    manifest_selftest()
    report_selftest()
    marker_selftest()
    baseline_selftest()
    row5_selftest()
    thresh_selftest()
    thresh_scope_selftest()
    rowtrim_selftest()
    median_selftest()
    shape_selftest()
    r2r_selftest()
    confident_selftest()
    kl_selftest()
    layerdiag_selftest()
    positions_selftest()
    test_kv_pool_tee()
    test_kv_pool_tee_kv_failure_lines()
    test_wait_ready_server_tail()
    refseq_chunk_selftest()
    bcids_selftest()
    test_me2b_bgload_filter()
    torn_tail_selftest()
    test_manifest_server_args_no_max_ctx()
