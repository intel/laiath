#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline self-tests of the S3 spec drivers (no GPU, no server, no GGUF): the numpy draft oracle helpers and the
C-ARGV hook in me_client."""
from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "spec"))
import dspark_draft_oracle as orc  # noqa: E402
import me_client  # noqa: E402
import numpy as np  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def _write_safetensors(path, tensors):
    """tensors: {name: (dtype str, shape, raw bytes)}"""
    hdr, off = {}, 0
    for n, (dt, shape, raw) in tensors.items():
        hdr[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, _, raw in tensors.values():
            f.write(raw)


# ---------------------------------------------------------------- oracle

def test_safetensors_header_and_bf16_decode():
    vals = np.array([1.0, -2.5, 0.15625, 3.0e4], dtype=np.float32)
    bf = (vals.view(np.uint32) >> 16).astype(np.uint16)  # exact: these values have <= 8 mantissa bits
    f32 = np.arange(6, dtype=np.float32).reshape(2, 3)
    with _tmp() as d:
        p = Path(d) / "t.safetensors"
        _write_safetensors(p, {"a.bf": ("BF16", (2, 2), bf.tobytes()), "b.f32": ("F32", (2, 3), f32.tobytes())})
        hdr, base = orc.read_header(p)
        assert set(hdr) == {"a.bf", "b.f32"} and base == 8 + len(json.dumps(hdr).encode())
        st = orc.Safetensors([p])
        assert st.shape("a.bf") == (2, 2)
        got = st.get("a.bf")
        expected = (vals.view(np.uint32) & 0xFFFF0000).view(np.float32)
        assert got.dtype == np.float32 and np.array_equal(got.reshape(-1), expected)
        assert np.array_equal(st.get("b.f32"), f32)
        assert st.get("b.f32", rows=1).shape == (1, 3)
        # positive control: a decode without the 16-bit shift must differ
        assert not np.array_equal(bf.astype(np.float32), got.reshape(-1))


def test_bf16_round_nearest_even():
    one = np.float32(1.0)
    up = np.float32(1.0 + 2.0 ** -8 + 2.0 ** -12)  # above the half-way point: rounds up
    tie = np.float32(1.0 + 2.0 ** -8)               # exactly half-way, even mantissa: rounds down
    r = orc.bf16_round(np.array([one, up, tie], dtype=np.float32))
    assert r[0] == 1.0 and r[1] == np.float32(1.0 + 2.0 ** -7) and r[2] == 1.0


def test_softmax_fuse_hand_value():
    a = orc.softmax(np.zeros((4, 4), dtype=np.float32), axis=-1)
    assert np.allclose(a, 0.25)
    row = orc.softmax(np.array([[0.0, math.log(3.0)]]), axis=-1)  # e^0 : e^ln3 = 1 : 3
    assert np.allclose(row, [[0.25, 0.75]], atol=1e-7)
    # as-is (no softmax) differs by far more than FUSE_TOL: the check can fail
    assert abs(math.log(3.0) - 0.75) > orc.FUSE_TOL


def test_hidden_tol_formula():
    assert orc.hidden_tol(0.0) == 0.02 and orc.hidden_tol(0.001) == 0.02
    assert abs(orc.hidden_tol(0.01) - 0.04) < 1e-12
    assert orc.hidden_tol(0.02) == 0.05 and orc.hidden_tol(5.0) == 0.05


def test_rope_and_rms_basics():
    x = np.random.RandomState(0).randn(3, 2, 8).astype(np.float32)
    assert np.allclose(orc.rope(x, [0, 0, 0]), x)
    y = orc.rope(x, [5, 6, 7])
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-5)  # a rotation
    z = orc.rms(np.full((1, 4), 2.0, dtype=np.float32), np.ones(4, dtype=np.float32), orc.ident)
    assert np.allclose(z, 1.0, atol=1e-4)


def test_markov_gate_hand_value():
    class W:  # zero joint projection: gate = 0.5, cand = 0, markov = 0 -> state halves, y = bias
        w1 = np.zeros((4, orc.RANK), np.float32)
        joint_w = np.zeros((3 * orc.RANK, orc.RANK * 2 + 2 * orc.EMBD), np.float32)
        joint_b = np.zeros(3 * orc.RANK, np.float32)
        hid_w = np.zeros((orc.EMBD, orc.RANK), np.float32)
        hid_b = np.full(orc.EMBD, 2.0, np.float32)
    state = np.full(orc.RANK, 4.0, np.float32)
    s2, v = orc.markov_step(W, state, 1, np.ones(orc.EMBD, np.float32), np.zeros(orc.EMBD, np.float32))
    assert np.allclose(s2, 2.0) and np.allclose(v, 3.0)


def test_p01_formatters_match_testset_patterns():
    pats = {
        "fuse": r"^P01 FUSE-ALPHA max_abs=\S+ tol=0\.004 form=(softmax|as-is) ok$",
        "self": r"^P01 SELFCHECK rel_l2=\S+ top1=\S+$",
        "tap": r"^P01 TAP48 rows=(\d+) equal=\1 ok$",
        "first": r"^P01 ORACLE block=first rel_l2=\S+ tol=\S+ ok$",
        "last": r"^P01 ORACLE block=last rel_l2=\S+ tol=\S+ ok$",
    }
    t = lambda s: s.replace("{tag}", "P01")
    assert re.match(pats["fuse"], t(orc.fmt_fuse(0.001, "softmax", True)))
    assert re.match(pats["self"], t(orc.fmt_selfcheck(0.004, 1.0)))
    assert re.match(pats["tap"], t(orc.fmt_tap48(80, 80)))
    assert re.match(pats["first"], t(orc.fmt_block("first", 0.01, 0.02)))
    assert re.match(pats["last"], t(orc.fmt_block("last", 0.01, 0.02)))
    assert re.match(r"^P01 ORACLE top1 agree=\d+/\d+ floor=0\.97 ok$", t(orc.fmt_top1(7, 7)))
    assert re.match(r"^P01 ENDQ agree=\d+/(6[4-9]|[7-9]\d|\d{3,}) floor=0\.30 ok$", t(orc.fmt_endq(40, 64)))
    # positive controls: a mutated input loses `ok`
    assert not t(orc.fmt_fuse(0.3, "softmax", False)).endswith(" ok")
    assert not t(orc.fmt_tap48(80, 79)).endswith(" ok")
    assert not t(orc.fmt_block("last", 0.2, 0.02)).endswith(" ok")
    assert not t(orc.fmt_top1(6, 7)).endswith(" ok")
    assert not t(orc.fmt_endq(40, 63)).endswith(" ok") and not t(orc.fmt_endq(10, 64)).endswith(" ok")


def test_oracle_runs_isolated_without_torch():
    src = (ME / "spec" / "dspark_draft_oracle.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*(import|from)\s+torch", src, re.M)
    r = subprocess.run([sys.executable, "-I", str(ME / "spec" / "dspark_draft_oracle.py"), "--help"],
                       capture_output=True, text=True, timeout=120)  # one spawn, no recursion
    assert r.returncode == 0 and "--weights" in r.stdout


# ---------------------------------------------------------------- C-ARGV (me_client)

def test_extra_argv_split_and_append_once():
    old = os.environ.get("LAIATH_ME_EXTRA_ARGV")
    os.environ["LAIATH_ME_EXTRA_ARGV"] = '--no-dspark --tag "a b"'
    try:
        with _tmp() as d:
            s = me_client.Server("x.exe", "g.gguf", ["--device", "0"], {}, d)
        assert s.argv[-5:] == ["--device", "0", "--no-dspark", "--tag", "a b"]
        assert s.argv.count("--no-dspark") == 1
        os.environ["LAIATH_ME_EXTRA_ARGV"] = ""
        with _tmp() as d:
            s = me_client.Server("x.exe", "g.gguf", ["--device", "0"], {}, d)
        assert s.argv[-2:] == ["--device", "0"]
    finally:
        if old is None:
            os.environ.pop("LAIATH_ME_EXTRA_ARGV", None)
        else:
            os.environ["LAIATH_ME_EXTRA_ARGV"] = old


def test_strip_env_keeps_tap_dump():
    env = {"LAIATH_INKLING2_TAP_DUMP": "/d", "LAIATH_OTHER": "1", "PATH": "p"}
    out = me_client.strip_env(env)
    assert out == {"LAIATH_INKLING2_TAP_DUMP": "/d", "PATH": "p"}


def test_pinned_weight_names():
    names = orc.DraftWeights.required()
    assert len(names) == 54 and len(set(names)) == 54
    assert "layers.2.self_attn.k_norm_ctx.weight" in names and "markov_head.markov_w1.weight" in names
    with _tmp() as d:
        p = Path(d) / "m.safetensors"
        _write_safetensors(p, {"fuse_weight": ("F32", (4, 4), np.zeros((4, 4), np.float32).tobytes())})
        try:
            orc.DraftWeights(orc.Safetensors([p]))
        except orc.OracleError as e:  # positive control: missing names are reported, not guessed
            assert "missing tensor names" in str(e) and "mask_embed" in str(e)
        else:
            raise AssertionError("missing names accepted")


if __name__ == "__main__":
    sys.exit(subprocess.run([sys.executable, "-m", "pytest", "-q", __file__]).returncode)
