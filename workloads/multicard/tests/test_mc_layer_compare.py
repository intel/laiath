# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of mc_layer_compare (WP6b U1): bounds, dump reader, dequant blocks, floor schema, GGUF lens."""
import json
import multiprocessing
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mc_layer_compare as mc  # noqa: E402

H = 8            # hidden of the synthetic dumps
V = 50           # vocab of the synthetic lens
RANK = 3         # low rank of the synthetic lens


def synth_lens(seed=0):
    r = np.random.default_rng(seed)
    return mc.Lens(r.uniform(0.5, 1.5, mc.HC * H), r.normal(size=(RANK, mc.HC * H)) * 0.3,
                   r.normal(size=(mc.HC * H, RANK)) * 0.3, r.normal(size=(V, H)), 1e-6)


def write_dump(root, layers, calls, seed, perturb=None, name="hidden"):
    """calls = [(pos0, m)]; returns the dump root. perturb = {(layer, tensor): noise scale}."""
    rng = np.random.default_rng(seed)
    base = np.random.default_rng(1234)  # the same underlying values for golden and candidate
    d = Path(root) / name
    (d / "rank0").mkdir(parents=True, exist_ok=True)
    lens, rows = {}, []
    for ci, (pos0, m) in enumerate(calls):
        for layer in layers:
            for tensor, width in (("mixer", H), ("moe", H), ("res", mc.HC * H)):
                data = base.normal(size=(m, width)).astype("<f4")
                scale = (perturb or {}).get((layer, tensor), 0.0)
                if scale:
                    data = data + rng.normal(size=data.shape).astype("<f4") * scale
                rel = f"rank0/l{layer:02d}.{tensor}.f32"
                off = lens.get(rel, 0)
                with open(d / rel, "ab") as fh:
                    fh.write(data.tobytes())
                lens[rel] = off + data.nbytes
                rows.append({"call": ci, "rank": 0, "layer": layer, "tensor": tensor, "pos0": pos0, "m": m,
                             "file": rel, "offset": off, "n": data.size})
    (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return Path(root)


CALLS = [(0, 5), (5, 1), (6, 1)]


def run(golden, cand, floor, layers):
    out = []
    ok = mc.run_gate(golden, cand, synth_lens(), floor, layers, out=out.append)
    return ok, out


def test_bounds_formula(tmp_path):
    layers = [0, 1, 2]
    g = write_dump(tmp_path / "g", layers, CALLS, 0)
    same = write_dump(tmp_path / "same", layers, CALLS, 1)
    ok, out = run(g, same, None, layers)
    assert ok, out
    assert any(l.startswith("MC-LAYER-SUMMARY PASS failed_layers=none") for l in out)
    # positive control: one perturbed layer fails and is named
    bad = write_dump(tmp_path / "bad", layers, CALLS, 2, perturb={(1, "res"): 3.0})
    ok, out = run(g, bad, None, layers)
    assert not ok
    assert any(l.startswith("MC-LAYER-SUMMARY FAIL failed_layers=1") for l in out), out
    # bound arithmetic: the floor row widens the bound by the factor, the minimum gaps otherwise
    b0 = mc.bounds({})
    assert b0["cos"] == pytest.approx(1 - mc.COS_MIN_GAP) and b0["cosmin"] == pytest.approx(1 - mc.COS_MINPOS_GAP)
    assert b0["kl"] == mc.KL_MEAN_MIN and b0["klmax"] == mc.KL_MAX_MIN
    b1 = mc.bounds({"c_mean": 0.99, "c_min": 0.98, "k_mean": 0.01, "k_max": 0.1})
    assert b1["cos"] == pytest.approx(1 - 4 * 0.01) and b1["cosmin"] == pytest.approx(1 - 4 * 0.02)
    assert b1["kl"] == pytest.approx(0.04) and b1["klmax"] == pytest.approx(0.4)
    # the perturbed layer passes under a floor that measured the same gap (floor = its own stats)
    stats = mc.layer_stats(mc.Dump(g), mc.Dump(bad), synth_lens(), layers)
    floor = mc.make_floor([stats], [None], 3)
    _, failed = mc.evaluate(stats, floor, layers)
    assert failed == []


def test_final_bounds_floor(tmp_path, monkeypatch):
    th = {mc.KEY_PREFILL: {"value": 0.015}, mc.KEY_DECODE: {"value": 0.019}}
    assert mc.final_bounds(None, th) == (0.015, 0.019)                                       # (a) no floor
    bp, bd = mc.final_bounds({"final": {"prefill_kl_mean": 0.0101050, "decode_kl_mean": 0.0318503}}, th)
    assert bp == pytest.approx(0.0151575) and bd == pytest.approx(0.04777545)                # (b) 1.5 x floor
    assert mc.final_bounds({"final": {"prefill_kl_mean": 0.0, "decode_kl_mean": 0.2}}, th)[1] == mc.HFREF_KL_MAX  # (c) cap
    assert mc.final_bounds({"final": {"decode_kl_mean": None}}, th)[1] == 0.019              # (d) missing floor value
    # (e) run_gate: decode KL 0.03 lies between the thresholds row (0.019) and the floor bound (0.0478)
    layers = [0]
    g = write_dump(tmp_path / "g", layers, CALLS, 0)
    c = write_dump(tmp_path / "c", layers, CALLS, 1)
    monkeypatch.setattr(mc, "final_kl", lambda a, b: {"all": 0.02, "prefill": 0.01, "decode": 0.03, "n": 3})

    def gate(floor):
        out = []
        ok = mc.run_gate(g, c, synth_lens(), floor, layers, thresholds=th, out=out.append)
        return ok, [l for l in out if l.startswith("MC-FINAL")]

    ok, fin = gate(None)                                                                     # no floor: 0.03 > row 0.019
    assert not ok and fin[0].startswith("MC-FINAL FAIL") and "bound_decode=0.019" in fin[0], fin
    ok, fin = gate({"final": {"prefill_kl_mean": 0.01, "decode_kl_mean": 0.0318503}})
    assert ok and len(fin) == 1 and fin[0].startswith("MC-FINAL PASS kl_mean="), fin
    assert "floor_prefill=0.01 floor_decode=0.0318503" in fin[0]
    ok, fin = gate({"final": {"prefill_kl_mean": 0.0, "decode_kl_mean": 0.0}})               # positive control
    assert not ok and fin[0].startswith("MC-FINAL FAIL kl_mean="), fin


def test_dump_reader(tmp_path):
    g = write_dump(tmp_path / "g", [0], [(0, 2), (2, 1), (0, 3), (3, 1)], 0)
    d = mc.Dump(g)
    keys, data = d.read(0, "mixer")
    assert [(k[0], k[1], k[2]) for k in keys] == [(0, 0, "prefill"), (0, 1, "prefill"), (0, 2, "decode"),
                                                   (1, 0, "prefill"), (1, 1, "prefill"), (1, 2, "prefill"),
                                                   (1, 3, "decode")]
    assert data.shape == (7, H)
    # rows come from the byte offsets of index.jsonl: re-read call 1 by hand
    rows = [json.loads(l) for l in (g / "hidden" / "index.jsonl").read_text().splitlines()]
    r = next(r for r in rows if r["call"] == 1 and r["tensor"] == "mixer")
    assert r["offset"] == 2 * H * 4
    raw = np.fromfile(g / "hidden" / r["file"], dtype="<f4", count=r["n"], offset=r["offset"])
    assert np.array_equal(data[2], raw)
    # positive control: a wrong offset does not give that row
    assert not np.array_equal(data[2], np.fromfile(g / "hidden" / r["file"], dtype="<f4", count=H, offset=0))
    # a dump with index.jsonl directly in the root is accepted
    assert mc.Dump(g / "hidden").layers() == [0]


# ------------------------------------------------------------------------------------ scalar dequant references
def _smk(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def ref_q4k(b):
    d, dmin = np.frombuffer(b[0:2], "<f2")[0].astype(np.float32), np.frombuffer(b[2:4], "<f2")[0].astype(np.float32)
    sc, qs = list(b[4:16]), b[16:144]
    y, off, is_ = [], 0, 0
    for _ in range(4):
        (s1, m1), (s2, m2) = _smk(is_, sc), _smk(is_ + 1, sc)
        y += [d * s1 * (qs[off + l] & 0xF) - dmin * m1 for l in range(32)]
        y += [d * s2 * (qs[off + l] >> 4) - dmin * m2 for l in range(32)]
        off, is_ = off + 32, is_ + 2
    return np.array(y, np.float32)


def ref_q5k(b):
    d, dmin = np.frombuffer(b[0:2], "<f2")[0].astype(np.float32), np.frombuffer(b[2:4], "<f2")[0].astype(np.float32)
    sc, qh, ql = list(b[4:16]), b[16:48], b[48:176]
    y, off, is_, u1, u2 = [], 0, 0, 1, 2
    for _ in range(4):
        (s1, m1), (s2, m2) = _smk(is_, sc), _smk(is_ + 1, sc)
        y += [d * s1 * ((ql[off + l] & 0xF) + (16 if qh[l] & u1 else 0)) - dmin * m1 for l in range(32)]
        y += [d * s2 * ((ql[off + l] >> 4) + (16 if qh[l] & u2 else 0)) - dmin * m2 for l in range(32)]
        off, is_, u1, u2 = off + 32, is_ + 2, u1 << 2, u2 << 2
    return np.array(y, np.float32)


def ref_q6k(b):
    ql, qh = b[0:128], b[128:192]
    sc = np.frombuffer(b[192:208], np.int8).astype(np.int32)
    d = np.frombuffer(b[208:210], "<f2")[0].astype(np.float32)
    y = np.zeros(256, np.float32)
    for n in range(2):
        for l in range(32):
            i = l // 16
            a, c, e = ql[64 * n + l], ql[64 * n + l + 32], qh[32 * n + l]
            q1 = ((a & 0xF) | (((e >> 0) & 3) << 4)) - 32
            q2 = ((c & 0xF) | (((e >> 2) & 3) << 4)) - 32
            q3 = ((a >> 4) | (((e >> 4) & 3) << 4)) - 32
            q4 = ((c >> 4) | (((e >> 6) & 3) << 4)) - 32
            s = 8 * n
            y[128 * n + l] = d * sc[s + i] * q1
            y[128 * n + l + 32] = d * sc[s + i + 2] * q2
            y[128 * n + l + 64] = d * sc[s + i + 4] * q3
            y[128 * n + l + 96] = d * sc[s + i + 6] * q4
    return y


def _block(rng, nbytes, f16_at):
    b = bytearray(rng.integers(0, 256, nbytes, dtype=np.uint8).tobytes())
    for at, v in f16_at:
        b[at:at + 2] = np.float16(v).tobytes()
    return bytes(b)


def test_dequant_blocks():
    rng = np.random.default_rng(7)
    # F32 / F16 / BF16
    x = rng.normal(size=16).astype(np.float32)
    assert np.array_equal(mc.dequant_blocks(np.frombuffer(x.tobytes(), np.uint8), mc.T_F32), x)
    h = x.astype(np.float16)
    assert np.array_equal(mc.dequant_blocks(np.frombuffer(h.tobytes(), np.uint8), mc.T_F16), h.astype(np.float32))
    bf = (x.view(np.uint32) >> 16).astype("<u2")  # truncation to bf16
    want = (bf.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(mc.dequant_blocks(np.frombuffer(bf.tobytes(), np.uint8), mc.T_BF16), want)
    # Q8_0: f16 scale + 32 int8
    q = rng.integers(-128, 128, 32, dtype=np.int8)
    blk = np.float16(0.25).tobytes() + q.tobytes()
    assert np.array_equal(mc.dequant_blocks(np.frombuffer(blk, np.uint8), mc.T_Q8_0), np.float32(0.25) * q.astype(np.float32))
    # K quants: two blocks each, against the scalar transliteration of ggml's dequantize_row_*
    for ty, nbytes, f16s, ref in ((mc.T_Q4_K, 144, [(0, 0.5), (2, 0.125)], ref_q4k),
                                  (mc.T_Q5_K, 176, [(0, 0.5), (2, 0.125)], ref_q5k),
                                  (mc.T_Q6_K, 210, [(208, 0.0625)], ref_q6k)):
        blocks = [_block(rng, nbytes, f16s) for _ in range(2)]
        got = mc.dequant_blocks(np.frombuffer(b"".join(blocks), np.uint8), ty)
        want = np.concatenate([ref(b) for b in blocks])
        assert got.shape == want.shape and np.allclose(got, want, rtol=1e-5, atol=1e-3), ty
        # positive control: flipping one byte of the quants changes the result
        bad = bytearray(blocks[0])
        bad[20] ^= 0xFF
        assert not np.allclose(mc.dequant_blocks(np.frombuffer(bytes(bad), np.uint8), ty), ref(blocks[0]))
    with pytest.raises(ValueError):
        mc.dequant_blocks(np.zeros(10, np.uint8), mc.T_Q8_0)


def test_floor_schema(tmp_path):
    layers = [0, 1, 2]
    g = write_dump(tmp_path / "g", layers, CALLS, 0)
    a = write_dump(tmp_path / "a", layers, CALLS, 1, perturb={(1, "res"): 0.05, (2, "mixer"): 0.05})
    b = write_dump(tmp_path / "b", layers, CALLS, 2, perturb={(1, "res"): 0.5})
    out_path = tmp_path / "floor.json"
    out = []
    ok = mc.run_floor(g, [("knoboff", a), ("loopback", b)], synth_lens(), out_path, n_layers=3, out=out.append)
    assert ok
    assert "MC-FLOOR written layers=3" in out and "MC-FLOOR decode measured=yes loopback=yes" in out
    f = json.loads(out_path.read_text())
    assert f["schema"] == "mc-floor/v1" and f["factor"] == mc.FLOOR_FACTOR
    assert set(f["tensors"]) == {"res", "mixer", "moe"}
    for t in f["tensors"].values():
        assert set(t) == {"prefill", "decode"} and all(len(rows) == 3 for rows in t.values())
    assert "k_mean" in f["tensors"]["res"]["prefill"][0] and "k_mean" not in f["tensors"]["mixer"]["prefill"][0]
    assert set(f["final"]) == {"prefill_kl_mean", "decode_kl_mean"}
    # max over comparisons: the floor row of res layer 1 equals the worse (b) comparison
    sa = mc.layer_stats(mc.Dump(g), mc.Dump(a), synth_lens(), layers)
    sb = mc.layer_stats(mc.Dump(g), mc.Dump(b), synth_lens(), layers)
    row = next(r for r in f["tensors"]["res"]["prefill"] if r["layer"] == 1)
    assert row["c_mean"] == pytest.approx(min(sa[("res", "prefill")][1]["c_mean"], sb[("res", "prefill")][1]["c_mean"]))
    assert row["k_max"] == pytest.approx(max(sa[("res", "prefill")][1]["k_max"], sb[("res", "prefill")][1]["k_max"]))
    assert sb[("res", "prefill")][1]["c_mean"] < sa[("res", "prefill")][1]["c_mean"]
    # decode unmeasured and no loopback label are reported
    p = tmp_path / "pre"
    write_dump(p, layers, [(0, 5)], 0)
    out2 = []
    mc.run_floor(g, [("knoboff", p)], synth_lens(), tmp_path / "f2.json", n_layers=3, out=out2.append)
    assert "MC-FLOOR decode measured=no loopback=no" in out2


# ------------------------------------------------------------------------------------ synthetic GGUF
def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, eps):
    """tensors = [(name, numpy shape, ggml type, raw bytes)]; GGUF dims are the reversed numpy shape."""
    kv = _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    kv += _s("qwen4moe.attention.layer_norm_rms_epsilon") + struct.pack("<I", 6) + struct.pack("<f", eps)
    kv += _s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 2) + _s("a") + _s("bb")
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 3) + kv
    off, infos, data = 0, b"", b""
    for name, shape, ty, raw in tensors:
        infos += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        infos += struct.pack("<I", ty) + struct.pack("<Q", off)
        pad = (-len(raw)) % 32
        data += raw + b"\0" * pad
        off += len(raw) + pad
    pre = head + infos
    pre += b"\0" * ((-len(pre)) % 32)
    Path(path).write_bytes(pre + data)


def test_gguf_plus1_not_doubled(tmp_path):
    hid, rank, vocab, eps = 32, 4, 40, 1e-6
    r = np.random.default_rng(3)
    gamma = r.uniform(0.5, 1.5, mc.HC * hid).astype(np.float32)   # as stored in the GGUF (already w + 1)
    down = (r.normal(size=(rank, mc.HC * hid)) * 0.2).astype(np.float32)
    up = (r.normal(size=(mc.HC * hid, rank)) * 0.2).astype(np.float32)
    q = r.integers(-100, 100, (vocab, hid), dtype=np.int8)
    blocks = b"".join(np.float16(0.05).tobytes() + q[i, j:j + 32].tobytes() for i in range(vocab) for j in range(0, hid, 32))
    head = np.float32(np.float16(0.05)) * q.astype(np.float32)
    p = tmp_path / "m-00001-of-00001.gguf"
    write_gguf(p, [("output_hc_norm.weight", gamma.shape, mc.T_F32, gamma.tobytes()),
                   ("output_hc_down.weight", down.shape, mc.T_F32, down.tobytes()),
                   ("output_hc_up.weight", up.shape, mc.T_F32, up.tobytes()),
                   ("output.weight", head.shape, mc.T_Q8_0, blocks)], eps)
    meta, tensors = mc.read_gguf_all(p)
    assert tensors["output_hc_down.weight"]["dims"] == [mc.HC * hid, rank] and "tokenizer.ggml.tokens" not in meta
    lens = mc.Lens.from_gguf(p)
    assert np.array_equal(lens.head, head) and np.array_equal(lens.gamma, gamma) and lens.eps == pytest.approx(eps)

    res = r.normal(size=(3, mc.HC * hid)).astype(np.float32)

    def reference(g):
        x = res.reshape(3, mc.HC, hid).astype(np.float64)
        xn = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * g.reshape(mc.HC, hid)
        flat = xn.reshape(3, -1)
        z = flat @ down.T.astype(np.float64) / mc.HC
        lo = z / (1 + np.exp(-z))
        gate = (lo @ up.T.astype(np.float64)).reshape(3, mc.HC, hid)
        mixed = (xn / (1 + np.exp(-gate))).sum(1) / mc.HC
        return mixed @ head.T.astype(np.float64)

    got = lens.logits(res)
    assert np.allclose(got, reference(gamma), rtol=1e-3, atol=1e-3)
    # +1 applied a second time gives a different answer (positive control): the lens does not add 1
    assert not np.allclose(got, reference(gamma + 1.0), rtol=1e-3, atol=1e-3)
    # absent output.weight falls back to token_embd.weight
    p2 = tmp_path / "t-00001-of-00001.gguf"
    write_gguf(p2, [("output_hc_norm.weight", gamma.shape, mc.T_F32, gamma.tobytes()),
                    ("output_hc_down.weight", down.shape, mc.T_F32, down.tobytes()),
                    ("output_hc_up.weight", up.shape, mc.T_F32, up.tobytes()),
                    ("token_embd.weight", head.shape, mc.T_Q8_0, blocks)], eps)
    assert np.array_equal(mc.Lens.from_gguf(p2).head, head)


def test_lens_kl_pool_equals_serial():
    """_lens_kl through the fork pool equals the serial _kl_rows exactly (70 rows: not a multiple of workers or LENS_CHUNK)."""
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("no os.sched_getaffinity: _lens_kl falls back to _kl_rows")
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("fewer than 2 CPUs: _lens_kl falls back to _kl_rows")
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("no fork start method: _lens_kl falls back to _kl_rows")
    lens = synth_lens(5)
    rng = np.random.default_rng(11)
    g = rng.normal(size=(70, mc.HC * H)).astype(np.float32)
    c = (g + rng.normal(size=g.shape).astype(np.float32) * 0.1).astype(np.float32)
    try:
        pooled = mc._lens_kl(lens, g, c)
        serial = mc._kl_rows(lens, g, c)
        assert len(pooled) == 70
        assert pooled == serial
        c2 = c.copy()
        c2[37] += 1.0
        assert mc._lens_kl(lens, g, c2) != serial  # negative control: the comparison can fail
    finally:
        if mc._POOL["pool"] is not None:
            mc._POOL["pool"].close()
            mc._POOL["pool"].join()
        mc._POOL = {"lens": None, "pool": None}
