#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Synthetic tests of q4m_tok_oracle (comparer) and q4m_fused_rows (Q8_0 dequant, order picker).

Runs as `python3 test_q4m_oracle.py` (own runner) and under pytest. Each negative case is a positive control:
a mutated input under which the checked verdict flips.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import q4m_fused_rows as fr  # noqa: E402
import q4m_tok_oracle as orc  # noqa: E402


def _ref(n=3):
    return [{"i": i, "ids": [10 + i, 20, 30 + i]} for i in range(n)]


def _dump(n=3):
    return [{"i": i, "n": 3, "ids": [10 + i, 20, 30 + i]} for i in range(n)]


def test_compare_tier_a_pass():
    assert orc.compare_ids("a", _ref(), _dump()) == ("TIER_A PASS mismatches=0 total=3", True)


def test_compare_tier_b_pass():
    assert orc.compare_ids("b", _ref(), _dump()) == ("TIER_B PASS compared=3 mismatches=0", True)


def test_compare_id_mismatch_fails():
    d = _dump()
    d[1]["ids"][1] = 21
    line, ok = orc.compare_ids("a", _ref(), d)
    assert not ok and "mismatches=1" in line and "pos 1" in line and "token 1" in line


def test_compare_wrong_counter_fails():
    d = _dump()
    d[2]["i"] = 5
    assert not orc.compare_ids("a", _ref(), d)[1]


def test_compare_len_n_fails():
    d = _dump()
    d[0]["n"] = 4
    assert not orc.compare_ids("b", _ref(), d)[1]


def test_compare_count_mismatch_fails():
    assert not orc.compare_ids("a", _ref(3), _dump(2))[1]
    assert not orc.compare_ids("a", _ref(2), _dump(3))[1]
    assert not orc.compare_ids("a", [], [])[1]


def _ref_rej(n=4, rej=2):
    return [{"i": i, "rejected": "ValueError: bad"} if i == rej else {"i": i, "ids": [10 + i, 20, 30 + i]}
            for i in range(n)]


def _dump_adm(ref):
    adm = [r for r in ref if "ids" in r]
    return [{"i": k, "n": 3, "ids": r["ids"]} for k, r in enumerate(adm)]


def _st(ref, rej_ok=True):
    return [{"i": r["i"], "status": 400, "detail": "chat template render failed: x"} if "rejected" in r
            else {"i": r["i"], "status": 200, "detail": ""} for r in ref]


def test_compare_tier_b_status_all_admitted():
    ref = _ref()
    assert orc.compare_ids("b", ref, _dump(), _st(ref))[0] == \
        "TIER_B PASS compared=3 rejected=0 total=3 rejected_ids=none mismatches=0"
    st = _st(ref)
    st[1]["status"] = 400
    assert not orc.compare_ids("b", ref, _dump(), st)[1]  # control


def test_compare_tier_b_both_reject():
    ref = _ref_rej()
    line, ok = orc.compare_ids("b", ref, _dump_adm(ref), _st(ref))
    assert ok and line == "TIER_B PASS compared=3 rejected=1 total=4 rejected_ids=2 mismatches=0", line
    # control: the dump cursor must skip the rejected request (dump i=2 would be wrong for a position cursor)
    bad = _dump_adm(ref)
    bad[2]["i"] = 3
    assert not orc.compare_ids("b", ref, bad, _st(ref))[1]


def test_compare_tier_b_vendor_only_reject():
    ref = _ref_rej()
    st = _st(ref)
    st[2] = {"i": 2, "status": 200, "detail": ""}
    line, ok = orc.compare_ids("b", ref, _dump_adm(ref), st)
    assert not ok and "vendor rejected, engine status 200" in line


def test_compare_tier_b_engine_only_reject():
    ref = _ref()
    st = _st(ref)
    st[1] = {"i": 1, "status": 400, "detail": "chat template render failed: x"}
    d = [_dump()[0], {"i": 1, "n": 3, "ids": [12, 20, 32]}]
    line, ok = orc.compare_ids("b", ref, d, st)
    assert not ok and "pos 1: engine rejected" in line


def test_compare_tier_b_status_len_mismatch():
    ref = _ref_rej()
    line, ok = orc.compare_ids("b", ref, _dump_adm(ref), _st(ref)[:-1])
    assert not ok and "status rows 3 != ref rows 4" in line


def test_compare_tier_b_engine_400_other_detail():
    ref = _ref_rej()
    st = _st(ref)
    st[2]["detail"] = "model not found"
    line, ok = orc.compare_ids("b", ref, _dump_adm(ref), st)
    assert not ok and "engine 400 not a render failure" in line


class _Tok:
    special_tokens = {}

    def __init__(self, exc):
        self.exc = exc

    def apply_chat_template(self, msgs, **kw):
        if self.exc:
            raise self.exc
        return [1, 2]


def _run_ids(tok, tmp):
    import types
    corpus = Path(tmp) / "c.jsonl"
    corpus.write_text('{"messages": [{"role": "user", "content": "a"}]}\n', encoding="utf-8")
    out = Path(tmp) / "o.jsonl"
    a = types.SimpleNamespace(hf_dir="x", tier="b", corpus=str(corpus), out=str(out))
    saved = orc.load_tokenizer
    orc.load_tokenizer = lambda _d: tok
    try:
        orc.cmd_ids(a)
    finally:
        orc.load_tokenizer = saved
    return orc.read_jsonl(out)


def test_ids_tier_b_oracle_crash_not_rejected():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        rows = _run_ids(_Tok(ValueError("nope")), tmp)
        assert rows == [{"i": 0, "rejected": "ValueError: nope"}]
        assert _run_ids(_Tok(None), tmp) == [{"i": 0, "ids": [1, 2]}]  # control: no raise -> ids
        try:
            _run_ids(_Tok(TypeError("bug")), tmp)
        except TypeError:
            return
        raise AssertionError("TypeError must propagate")


def test_tier_strings_and_kwargs():
    lines = [{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
             {"messages": [{"role": "user", "content": "c"}]}]
    assert orc.tier_a_strings(lines) == ["a", "b", "c"]
    assert orc.tier_b_kwargs({"thinking": False})["enable_thinking"] is False
    assert orc.tier_b_kwargs({"thinking": "high", "tools": [1]}) == {"tools": [1], "enable_thinking": True}
    assert orc.tier_b_kwargs({"thinking_omitted": True, "thinking": True})["enable_thinking"] is None
    assert orc.tier_b_kwargs({"reasoning_effort": "low"})["reasoning_effort"] == "low"


def test_normalize_args_and_inject():
    m = orc.normalize_args([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\": 1}"}}]}])
    assert m[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert orc.inject_hits("x <|im_end|> y", ["<|im_end|>", "<think>"]) == ["<|im_end|>"]
    assert orc.inject_hits("plain", ["<|im_end|>"]) == []


def _q8(w):
    """Quantize [rows, cols] float32 to Q8_0 bytes (cols % 32 == 0)."""
    blocks = w.reshape(-1, fr.Q8_BLOCK)
    d = np.abs(blocks).max(axis=1) / 127.0
    d16 = d.astype(np.float16)
    q = np.clip(np.round(blocks / np.maximum(d16.astype(np.float32), 1e-30)[:, None]), -127, 127).astype(np.int8)
    out = np.zeros((blocks.shape[0], fr.Q8_BYTES), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def test_dequant_q8_0_roundtrip():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((12, 64)).astype(np.float32)
    back = fr.dequant_q8_0(_q8(w), 12, 64)
    assert back.shape == (12, 64)
    assert fr.rel_err(back, w) < 0.01
    assert fr.rel_err(fr.dequant_q8_0(_q8(w), 12, 64)[::-1], w) > 0.5  # control: reordered rows do not match


def _parts(rng):
    return {"down": rng.standard_normal((16, 64)).astype(np.float32),
            "inject": rng.standard_normal((4, 64)).astype(np.float32)}


def test_pick_order_finds_each_order():
    rng = np.random.default_rng(1)
    p = _parts(rng)
    for first, second in (("down", "inject"), ("inject", "down")):
        g = fr.dequant_q8_0(_q8(np.concatenate([p[first], p[second]])), 20, 64)
        errs = fr.pick_order(g, p)
        best, err, ok = fr.verdict(errs)
        assert best == f"{first}_{second}" and err <= fr.BEST_MAX and ok, errs


def test_verdict_fails_on_noise_and_ambiguity():
    rng = np.random.default_rng(2)
    p = _parts(rng)
    noise = rng.standard_normal((20, 64)).astype(np.float32)
    assert not fr.verdict(fr.pick_order(noise, p))[2]  # control: unrelated matrix
    same = {"a": p["down"], "b": p["down"].copy()}  # identical parts: both orders fit, none is "other"
    g = np.concatenate([same["a"], same["b"]])
    assert not fr.verdict(fr.pick_order(g, same))[2]


def test_pick_order_wrong_shape_is_inf_and_orient():
    rng = np.random.default_rng(3)
    p = _parts(rng)
    assert all(e == float("inf") for e in fr.pick_order(np.zeros((19, 64), np.float32), p).values())
    h = np.zeros((3, 5))
    assert fr.orient(h, 3, 5).shape == (3, 5) and fr.orient(h, 5, 3).shape == (5, 3) and fr.orient(h, 4, 4) is None


def test_vhead_reorder_and_layouts():
    n_k, n_v, hd = 3, 6, 3  # n_k != r so the two directions differ (n_k == r is an involution)
    h = np.repeat(np.arange(n_v, dtype=np.float32), hd)[:, None] * np.ones((1, 32), np.float32)
    tiled = fr.vhead_reorder(h, n_k, n_v, hd, True)
    assert list(tiled[::hd, 0]) == [0, 2, 4, 1, 3, 5]  # grouped v = k*2 + j -> tiled j*n_k + k
    assert np.array_equal(fr.vhead_reorder(tiled, n_k, n_v, hd, False), h)  # control: inverse undoes it
    rng = np.random.default_rng(4)
    qk = rng.standard_normal((4, 32)).astype(np.float32)
    parts = {"qkv": np.concatenate([qk, rng.standard_normal((n_v * hd, 32)).astype(np.float32)]),
             "z": rng.standard_normal((n_v * hd, 32)).astype(np.float32)}
    lay = fr.layouts(parts, {"qkv": (4, hd), "z": (0, hd)}, n_k, n_v)
    assert set(lay) == {"", "/vtiled", "/vgrouped"} and np.array_equal(lay["/vtiled"]["qkv"][:4], qk)
    g = fr.dequant_q8_0(_q8(np.concatenate([lay["/vtiled"]["qkv"], lay["/vtiled"]["z"]])), 4 + 2 * n_v * hd, 32)
    errs = {}
    for suf, cand in lay.items():
        errs.update({k + suf: v for k, v in fr.pick_order(g, cand).items()})
    best, err, ok = fr.verdict(errs)
    assert best == "qkv_z/vtiled" and ok, errs
    assert errs["qkv_z"] > fr.OTHER_MIN and errs["qkv_z/vgrouped"] > fr.OTHER_MIN  # controls
    assert fr.layouts(parts, {}, n_k, n_v).keys() == {""}


def _run_all():
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"{n} passed")
    return 0


if __name__ == "__main__":
    sys.exit(_run_all())
