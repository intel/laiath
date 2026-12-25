# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline self-tests of the WP-V2b vision drivers (no GPU, no server, no GGUF): tier A/B conformance verdicts,
the stop/stream verdict on canned dump rows, the vision replay hit-vs-span verdicts and the replay file schema.
Each verdict is checked on a passing input and on a mutated input that must fail (positive control)."""
from __future__ import annotations

import json
import re
import subprocess  # noqa: F401  (hf_reference_ids spawns one bounded worker; see test_hf_worker_failure)
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "vision"))
import me_client  # noqa: E402
import me_radix_hit as rh  # noqa: E402
import me_vision_conf as conf  # noqa: E402
import me_vision_stream as vs  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"
STOP = [200006]


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


# ---------------------------------------------------------------- tier A

def test_tier_a_compare_and_lines():
    eng = [[1, 2, 200054, 200054, 3], [1, 4, 5]]
    ref = [[1, 2, 200054, 200054, 3], [1, 4, 5]]
    eq, detail, st = conf.compare_ids(eng, ref)
    assert eq == 2 and all(p is None for _, p in detail) and st == 0
    lines = conf.tier_a_lines(2, eq, "hf")
    assert re.fullmatch(r"ME_CONF tierA images=2 equal=2 ref=hf", lines[0]) and lines[-1] == "ME_CONF tierA PASS"
    # positive control: one image-token count differs (a padded-geometry mismatch) -> not PASS
    bad = [[1, 2, 200054, 3], [1, 4, 5]]
    eq2, detail2, _ = conf.compare_ids(bad, ref)
    assert eq2 == 1 and detail2[0] == (0, 3)
    assert conf.tier_a_lines(2, eq2, "hf")[-1] == "ME_CONF tierA FAIL"


def test_compare_ids_served_tail_matrix():
    T = (200001,)
    r = [1, 2, 3, 4, 5]

    def one(e, rr, tail):
        eq, detail, st = conf.compare_ids([e], [rr], tail)
        return eq, detail[0][1], st

    assert one(r, r, ()) == (1, None, 0)                                   # t1
    assert one(r + [200001], r, T) == (1, None, 1)                         # t2
    assert one(r + [200001], r, ()) == (0, len(r), 0)                      # t3 strict default
    assert one(r + [200001, 200001], r, T)[0] == 0                         # t4
    assert one(r, r, T) == (1, None, 0)                                    # t5
    r2 = [1, 2, 3, 9, 5]
    assert one(r2 + [200001], r, T) == (0, 3, 0)                           # t6
    assert one(r + [200002], r, T) == (0, len(r), 0)                       # t7
    rt = [1, 2, 3, 200001]
    assert one(rt[:-1], rt, T)[0] == 0                                     # t8 never strip the HF side
    assert one(r[:2] + [200001] + r[2:], r, T) == (0, 2, 0)                # t9 suffix only
    assert one(r + [200001, 200010], r, (200010, 200001))[0] == 0          # t10 suffix order
    assert one(r + [200010, 200001], r, (200010, 200001)) == (1, None, 1)  # t10 control: right order passes
    assert one([200001], [], T)[0] == 0 and one([], [], T)[0] == 0         # t11 empty is never equal
    assert one([], [], ())[0] == 0


def test_tier_a_ref_is_hf_only():
    # a self-written port never satisfies tier A (RT-32)
    assert conf.tier_a_lines(5, 5, "port")[-1] == "ME_CONF tierA FAIL"
    assert conf.tier_a_lines(0, 0, "hf")[-1] == "ME_CONF tierA FAIL"


def test_hf_worker_failure_is_ref_unavailable():
    # one bounded spawn (no loop): a missing HF config dir makes the worker write an error, never a port fallback
    with _tmp() as d:
        ids, err = conf.hf_reference_ids([{"path": "x.png", "text": "t"}], d, str(Path(d) / "no-such-cfg"), sys.executable)
        assert ids is None and err


def _table(names):
    return [{"name": n, "path": f"/f/{n}.png", "prompt": f"p-{n}"} for n in names]


def test_tier_a_spec_order(monkeypatch):
    import pytest
    sys.path.insert(0, str(conf.ME))
    import me_client  # the fixture paths are fake: stub the file read (engine_message uses data_url)
    monkeypatch.setattr(me_client, "data_url", lambda path: "data:image/png;base64,stub")
    table = _table(["img256", "img576", "img1024"])
    geo = [{"name": "img_pad", "path": "/g/img_pad.png"}, {"name": "img_rgba", "path": "/g/img_rgba.png"}]
    specs = conf.tier_a_specs(table, geo)
    assert [s["name"] for s in specs] == ["img256", "img576", "img1024", "img_pad", "img_rgba", "mix_text_first", "multi"]
    assert specs[3]["parts"][1]["text"] == conf.GEOMETRY_PROMPT and specs[4]["parts"][0]["mode"] == "RGBA"
    kinds = {"text": "text", "image": "image_url"}
    for s in specs:
        em = conf.engine_message(s)["content"]
        hc = conf.hf_conversation(s, lambda p, m: p)[0]["content"]
        assert [c["type"] for c in em] == [kinds[p["type"]] for p in s["parts"]]
        assert [c["type"] for c in hc] == [p["type"] for p in s["parts"]]
        assert [c.get("text") for c in em if c["type"] == "text"] == [c["text"] for c in hc if c["type"] == "text"]
    multi = next(s for s in specs if s["name"] == "multi")
    assert [p["path"] for p in multi["parts"] if p["type"] == "image"] == ["/f/img256.png", "/f/img576.png"]
    assert next(s for s in specs if s["name"] == "mix_text_first")["parts"][0]["type"] == "text"
    with pytest.raises(KeyError):  # positive control: a missing img576 fails closed
        conf.tier_a_specs(_table(["img256", "img1024"]), geo)


def test_tier_a_hf_effort_kwarg():
    assert conf.hf_template_kwargs() == {"add_generation_prompt": True, "tokenize": False, "enable_thinking": False,
                                         "reasoning_effort": "none"}
    calls = []

    class Fake:
        def apply_chat_template(self, conv, **kw):
            calls.append(("tpl", kw))
            return "...Thinking effort level: 0<|end_message|>..."

        def __call__(self, **kw):
            calls.append(("call", kw))
            return {"input_ids": [[1, 2]]}

    table = _table(["img256", "img576", "img1024"])
    specs = conf.tier_a_specs(table, [])
    pick = [s for s in specs if s["name"] in ("multi", "img256")]
    with _tmp() as d:
        sp, op = Path(d) / "spec.json", Path(d) / "out.json"
        sp.write_text(json.dumps(pick), encoding="utf-8")
        rc = conf.hf_worker(str(sp), str(op), "cfg", load_image=lambda p, m: ("IMG", p), make_processor=lambda cfg: Fake())
        res = json.loads(op.read_text(encoding="utf-8"))
    assert rc == 0 and res == {"ids": [[1, 2], [1, 2]], "effort": ["0", "0"]}
    assert [c[0] for c in calls] == ["tpl", "call", "tpl", "call"]
    for tag, kw in calls:
        if tag == "tpl":
            assert kw == conf.hf_template_kwargs()
        else:
            assert "reasoning_effort" not in kw and "enable_thinking" not in kw and kw["add_special_tokens"] is False
    assert calls[1][1]["images"] == [("IMG", "/f/img256.png")]  # img256 spec (specs order)
    assert calls[3][1]["images"] == [("IMG", "/f/img256.png"), ("IMG", "/f/img576.png")]  # multi, part order


# ---------------------------------------------------------------- tier B

def test_tier_b_cell_and_limit():
    markers = ["<|content_image|>"]
    loop = me_client.ngram_loop
    scan = me_client.scan_markers
    good = [("The colour is red.", "stop"), ("The colour is red.", "stop")]
    assert conf.tier_b_cell_ok(good, r"(?i)\bred\b", markers, loop, scan) == (True, "")
    assert not conf.tier_b_cell_ok([("red", "stop"), ("Red", "stop")], r"(?i)\bred\b", markers, loop, scan)[0]  # not byte-equal
    assert not conf.tier_b_cell_ok([("blue", "stop")] * 2, r"(?i)\bred\b", markers, loop, scan)[0]
    assert not conf.tier_b_cell_ok([("red", "length")] * 2, r"red", markers, loop, scan)[0]
    assert not conf.tier_b_cell_ok([("red <|content_image|>", "stop")] * 2, r"red", markers, loop, scan)[0]
    rows = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    assert [r["name"] for r in conf.select_prompts(rows, 1)] == ["a"] and len(conf.select_prompts(rows, None)) == 3
    assert conf.tier_b_lines(3, 3) == ["ME_CONF tierB compared=3 ok=3", "ME_CONF tierB PASS"]
    assert conf.tier_b_lines(3, 2)[-1] == "ME_CONF tierB FAIL"


def test_new_id_lines_and_server_argv():
    assert conf.new_id_lines([{"ids": [1]}, {"ids": [2]}, {"ids": [3]}], 1) == [[2], [3]]
    a = Namespace(max_ctx="8192", pool_blocks="136", mmproj="/m/mmproj.gguf")
    argv = conf.server_argv({"server_args": ["--device", "0"], "max_ctx": 65536}, a)
    assert argv == ["--device", "0", "--max-ctx", "8192", "--pool-blocks", "136", "--mmproj", "/m/mmproj.gguf"]


# ---------------------------------------------------------------- stream / stop

def _rows(*chosen_phase):
    return [{"phase": ph, "seq": 7, "pos": i, "row": None, "n_vocab": 0, "chunk": None, "chosen": c}
            for i, (c, ph) in enumerate(chosen_phase)]


def test_stop_only_on_last_row():
    ok, phase, _ = vs.stop_verdict(_rows((11, "prefill"), (12, "decode"), (200006, "decode")), STOP)
    assert ok and phase == "decode"
    # a stop on the first emitted row is the prefill-site emission (RT-46)
    ok, phase, _ = vs.stop_verdict(_rows((200006, "prefill")), STOP)
    assert ok and phase == "prefill"
    # positive control: an early stop id, or no stop at the end, is not ok
    assert not vs.stop_verdict(_rows((200006, "prefill"), (12, "decode"), (200006, "decode")), STOP)[0]
    assert not vs.stop_verdict(_rows((11, "prefill"), (12, "decode")), STOP)[0]
    assert not vs.stop_verdict([], STOP)[0]


def test_request_rows_one_seq():
    assert vs.request_rows(_rows((1, "prefill"), (2, "decode")))[1] == ""
    mixed = _rows((1, "prefill")) + [dict(r, seq=8) for r in _rows((2, "prefill"))]
    assert vs.request_rows(mixed)[0] == [] and vs.request_rows(mixed)[1]


def test_judge_and_summary_lines():
    ns = {"text": "red", "reasoning": "", "finish": "stop"}
    rows = _rows((11, "prefill"), (200006, "decode"))
    scan = me_client.scan_markers
    ok, phase, why, n = vs.judge_prompt(ns, dict(ns), rows, rows, STOP, ["<|content_image|>"], scan)
    assert ok and phase == "decode" and n == 2, why
    assert not vs.judge_prompt(ns, dict(ns, text="re"), rows, rows, STOP, [], scan)[0]  # stream differs
    assert not vs.judge_prompt(dict(ns, finish="length"), dict(ns, finish="length"), rows, rows, STOP, [], scan)[0]
    assert not vs.judge_prompt(dict(ns, text="x <|content_image|>"), dict(ns, text="x <|content_image|>"),
                               rows, rows, STOP, ["<|content_image|>"], scan)[0]
    lines = vs.summary_lines([(True, "decode", 2), (True, "prefill", 1), (True, "decode", 5)], 1)
    assert lines[0] == "ME_STREAM prompt=0 stop_phase=decode" and lines[1] == "ME_STREAM prompt=1 stop_phase=prefill"
    assert lines[3] == "ME_STREAM prompts=3 positions=8 stop_ids=1 fired=3 decode_site=2 prefill_site=1 ok"
    assert lines[-1] == "ME_STREAM PASS"
    bad = vs.summary_lines([(True, "decode", 2), (False, "decode", 2)], 1)
    assert not bad[-2].endswith(" ok") and bad[-1] == "ME_STREAM FAIL"


def test_assemble_sse():
    chunks = [{"choices": [{"delta": {"content": "re"}}]}, {"choices": [{"delta": {"content": "d"}, "finish_reason": "stop"}]}]
    assert vs.assemble(chunks) == ("red", "", "stop")


# ---------------------------------------------------------------- replay hit vs span

def test_image_span_and_verdicts():
    ids = [1, 2, 3] + [200054] * 64 + [4, 5]
    span = rh.image_span(ids)
    assert span == (3, 67) and rh.image_span([1, 2]) is None

    def rec(text="red", finish="stop", route="hit", matched=0, snap=0, reason=None, sp=(100, 200)):
        r = {"route": route, "matched": matched, "snap_pos": snap}
        if reason:
            r["reason"] = reason
        return {"text": text, "finish": finish, "route": r, "span": sp}

    def same(t1, t2):
        return rh.vision_verdict("vision-same", [t1, t2], None)

    cold = rec(route="cold")
    # v1
    ok, line = same(cold, rec(matched=520, snap=512))
    assert ok and line == ("ME_RADIX transcript=vision-same hit_len=520 snap_pos=512 span_end=200 covers_image=1 "
                           "text_equal=1")
    # v2 matched-only control: matched covers the image but the restored rung does not
    assert not same(cold, rec(matched=900, snap=64))[0]
    # v3 turn 2 cold
    assert not same(cold, rec(route="cold"))[0]

    def diff(t2, twin):
        return rh.vision_verdict("vision-diff", [rec(route="cold"), t2], twin)

    twin = rec(route="cold", reason="disabled")
    # v4
    ok, line = diff(rec(matched=100, snap=512 - 412), twin)
    assert ok and line == ("ME_RADIX transcript=vision-diff hit_len=100 snap_pos=100 span_start=100 "
                           "stops_before_image=1 text_equal=1")
    # v5 matched enters the image
    assert not diff(rec(matched=101, snap=64), twin)[0]
    # v6 snap 0, v7 snap beyond span_start
    assert not diff(rec(matched=100, snap=0), twin)[0]
    assert not diff(rec(matched=100, snap=101), twin)[0]
    # v8 texts differ (RT-113)
    ok, line = same(cold, rec(text="blue", matched=520, snap=512))
    assert not ok and "text_equal=0" in line
    # v9 both empty, v10 finish length
    assert not same(rec(text="", route="cold"), rec(text="", matched=520, snap=512))[0]
    assert not same(rec(route="cold", finish="length"), rec(finish="length", matched=520, snap=512))[0]
    # v11 twin text differs, v12 twin not disabled, v13 twin missing
    assert not diff(rec(matched=100, snap=64), rec(text="other", route="cold", reason="disabled"))[0]
    assert not diff(rec(matched=100, snap=64), rec(route="hit", reason=None))[0]
    assert not diff(rec(matched=100, snap=64), None)[0]
    ok, line = diff(rec(matched=100, snap=64), rec(text="other", route="cold", reason="disabled"))
    assert not ok and "text_equal=0" in line and "twin_route=cold" in line and "twin_reason=disabled" in line
    assert diff(rec(matched=100, snap=64), twin)[0]  # control: the unmutated diff row is ok


def test_hit_len_from_clog_matched():
    lines = ["2026-12-20 INKLING2-RADIX route=hit matched=128 snap_pos=128 restored_bytes=1",
             "INKLING2-RADIX route=cold matched=0"]
    recs = rh.parse_clog(lines)["radix"]
    assert recs[0][1]["route"] == "hit" and recs[0][1]["matched"] == 128 and recs[1][1]["route"] == "cold"


def test_replay_file_schema_and_expansion():
    data = json.loads((ME / "replay" / "inkling2_mini_vision.json").read_text(encoding="utf-8"))
    assert [t["name"] for t in data] == ["vision-same", "vision-diff"] and rh.is_vision_replay(data)
    assert all("max_tokens" not in t for t in data)  # RT-113 (c): the driver default budget applies
    names = [[p["image"] for turn in t["turns"] for m in turn["append"] for p in m["content"] if "image" in p] for t in data]
    assert names[0][0] == names[0][1]  # same image twice
    assert names[1] == ["img576", "img576r"]  # image A then the same-geometry recoloured image
    texts = [[p["text"] for turn in t["turns"] for m in turn["append"] for p in m["content"] if p.get("type") == "text"] for t in data]
    assert texts[0][0] == texts[0][1] and texts[1][0] == texts[1][1]  # same text
    order = [[["image" if "image" in p else "passage" if p.get("passage") else "text" for p in turn["append"][0]["content"]]
              for turn in t["turns"]] for t in data]
    assert order[0] == [["image", "passage", "text"]] * 2  # same: image before the passage
    assert order[1] == [["passage", "image", "text"]] * 2  # diff: passage before the image
    assert len(rh.PASSAGE) >= 4500  # RT-117: about 1138 tokens, so the prompt passes the 512 chunk (RA-16)
    # the text-only replay file is not a vision replay
    text = json.loads((ME / "replay" / "inkling2_mini.json").read_text(encoding="utf-8"))
    assert not rh.is_vision_replay(text)
    with _tmp() as d:
        png = Path(d) / "a.png"
        png.write_bytes(b"\x89PNG\r\n\x1a\nxx")
        out = rh.expand_images(data[0]["turns"][0]["append"], {"img256": str(png)})
        content = out[0]["content"]
        assert content[0]["type"] == "image_url" and content[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content[1] == {"type": "text", "text": rh.PASSAGE}
        assert content[2]["type"] == "text"
        assert data[0]["turns"][0]["append"][0]["content"][0] == {"image": "img256"}  # input not mutated
        assert data[0]["turns"][0]["append"][0]["content"][1] == {"passage": True}


def test_derived_fixture():
    import struct
    import make_fixtures as mf
    with _tmp() as d:
        path = Path(rh.derived_fixture(d))
        assert path == Path(d) / "replay_fix" / "img576r.png"
        raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", raw[16:24])
    assert (w, h) == (480, 480)
    assert raw != mf.png_bytes(mf.draw_seven(480))  # RT-115: different pixels, same geometry
