#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests of me_vision_conc (WP-V3 U2): the plan.md C-VCONC verdict on canned runs, the served-device choice by core
uuid, the image span and chunk judge, the ESSAY line, the spec list, DISABLE_RADIX on every request and the --mmproj argv.
Each failing term has its own mutated input (positive control)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "vision"))
import me_client  # noqa: E402
import me_concurrent_eq as ce  # noqa: E402
import me_vision_conc as vc  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"
GOOD_STATS = (4, 2, 2, 1)
GIB = 1 << 30


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def _t(equal=4, ties=0, diff=0):
    return {"rows": equal + ties + diff, "equal": equal, "ties": ties, "diff": diff, "max_margin": 0.0}


# ---------------------------------------------------------------- verdict (pass + one mutation per term)

def test_verdict_passes_and_each_term_fails():
    assert vc.verdict(_t(), 3, GOOD_STATS, True) == (True, [])
    assert vc.verdict(_t(), 4, GOOD_STATS, True)[0]
    ok, bad = vc.verdict(_t(equal=3, diff=1), 3, GOOD_STATS, True)
    assert not ok and "diff" in bad
    ok, bad = vc.verdict(_t(), 2, GOOD_STATS, True)  # max_batch 2 passes passes() (MIN_BATCH) but not the leg
    assert not ok and bad == ["max_batch3"]
    assert vc.verdict(_t(), 3, (1, 1, 1, 1), True)[1] == ["img_chunks"]
    assert vc.verdict(_t(), 3, (4, 0, 2, 0), True)[1] == ["interleaved", "span_interleaved"]
    assert vc.verdict(_t(), 3, GOOD_STATS, False)[1] == ["devmem"]


def test_tie_rule_one_tie_passes_two_fail():
    assert vc.verdict(_t(equal=3, ties=1), 3, GOOD_STATS, True)[0]  # ties <= CHUNK_TIES_MAX
    ok, bad = vc.verdict(_t(equal=2, ties=2), 3, GOOD_STATS, True)
    assert not ok and "ties" in bad


# ---------------------------------------------------------------- devmem

def test_devmem_floor_and_sample_count():
    assert vc.devmem_verdict(1, 2, [3 * GIB, 3 * GIB, 3 * GIB], 9)[0]
    ok, line = vc.devmem_verdict(1, 2, [3 * GIB, GIB, 3 * GIB], 9)  # floor below 2 GiB
    assert not ok and "ok=0" in line and f"min_free={GIB}" in line
    assert not vc.devmem_verdict(1, 2, [3 * GIB, 3 * GIB], 9)[0]  # under 3 samples
    assert not vc.devmem_verdict(-1, 2, [3 * GIB] * 5, 9)[0]  # no served device
    assert vc.devmem_verdict(0, 1, [], 0)[1] == "dev=0 devices=1 samples=0 min_free=0 size=0 ok=0"


HW2 = """HW 0 name A
HW 0 uuid aaaa
HW 1 name B
HW 1 uuid bbbb
HW - drv0.api 1.3
HW - drv0.gpu0 bbbb
MEM 0 loc=device free=900 size=1000
MEM 1 loc=device free=100 size=1000
"""


def test_device_choice_by_uuid_not_by_free_memory():
    # the non-served device (index 0) shows more free memory; the uuid-matched one (index 1) is picked
    assert vc.choose_device(HW2, 0) == (1, 2)
    assert vc.mem_of(HW2, 1) == (100, 1000)
    assert vc.mem_of(HW2, 5) is None
    # no uuid match
    assert vc.choose_device(HW2.replace("gpu0 bbbb", "gpu0 cccc"), 0) == (-1, 2)
    # two sysman entries carry the uuid
    assert vc.choose_device(HW2.replace("HW 0 uuid aaaa", "HW 0 uuid bbbb"), 0) == (-1, 2)
    # no core line for the device
    assert vc.choose_device(HW2, 1) == (-1, 2)
    assert vc.choose_device("", 0) == (-1, 0)


# ---------------------------------------------------------------- span and chunks

def _row(n_img, lead=10, total=400):
    ids = [1] * lead + [vc.IMAGE_ID] * n_img + [2] * (total - lead - n_img)
    return {"i": 0, "n": len(ids), "ids": ids}


def test_span_ignores_solo_row_and_takes_last_after_snapshot():
    solo = _row(256, lead=7)  # solo img1024 row written before the snapshot
    other = _row(64, lead=5)
    conc = _row(256, lead=3000, total=3600)
    rows = [solo, other, conc]
    assert vc.image_span(rows, 1) == (3000, 3256)  # snapshot after the solo row
    assert vc.image_span(rows, 0) == (3000, 3256)  # still the last matching row
    assert vc.image_span([solo, other], 1) is None  # solo row only, ignored
    assert vc.image_span([], 0) is None


def _chunk(sess, start, ln, inter):
    return {"sess": sess, "start": start, "len": ln, "interleaved": inter}


def test_vconc_line_parsed_from_canned_chunk_lines():
    log = ["INKLING2-CHUNK sess=7 start=0 len=2048 interleaved=0",
           "INKLING2-CHUNK sess=7 start=2048 len=2048 interleaved=1",
           "INKLING2-CHUNK sess=7 start=4096 len=2048 interleaved=1",
           "INKLING2-CHUNK sess=9 start=0 len=100 interleaved=0"]
    chunks = ce.parse_log(log)["chunks"]
    span = (3000, 3256)  # covers chunks 2048..4096 only
    st = vc.vconc_stats(chunks, span)
    assert st == (3, 2, 1, 1)
    assert vc.vconc_line("T", st) == "T VCONC img_chunks=3 interleaved=2 span_chunks=1 img_span_chunk_interleaved=1"
    # only a non-span chunk is interleaved: the span chunk has interleaved=0 -> flag 0, and the verdict fails
    log2 = [log[0].replace("interleaved=0", "interleaved=1"), log[1].replace("interleaved=1", "interleaved=0"), log[2]]
    st2 = vc.vconc_stats(ce.parse_log(log2)["chunks"], (3000, 3256))
    assert st2[1] >= 1 and st2[3] == 0
    assert "span_interleaved" in vc.verdict(_t(), 3, st2, True)[1]
    # no span known: flag 0
    assert vc.vconc_stats(chunks, None)[3] == 0
    assert vc.vconc_stats([], span) == (0, 0, 0, 0)


# ---------------------------------------------------------------- lines, specs, argv

def test_essay_line():
    conc = [{"completion_tokens": 600}, {"completion_tokens": 143}, {}, {}]
    assert vc.essay_line("T", conc) == "T ESSAY completion_tokens=600,143"


def _fx(d):
    d = Path(d)
    for n in ("img256", "img576", "img1024"):
        (d / f"{n}.png").write_bytes(b"\x89PNG" + n.encode())
    (d / "fixtures.json").write_text(json.dumps(
        [{"name": n, "prompt": f"describe {n}", "expect_regex": "x"} for n in ("img256", "img576", "img1024")]),
        encoding="utf-8")
    return vc.load_fixtures(d)


def test_specs_order_and_radix_off_on_every_request():
    with _tmp() as d:
        fx = _fx(d)
        specs = vc.build_specs(fx, "FILLER")
        assert len(specs) == 4
        assert [s["max_tokens"] for s in specs[:2]] == [600, 600]
        assert specs[0]["messages"] != specs[1]["messages"]  # two topics
        assert specs[2]["delay"] == 0.5 and specs[3]["delay"] == 1.0
        img1024_text = specs[3]["messages"][0]["content"][0]["text"]
        assert "FILLER" in img1024_text and "describe img1024" in img1024_text
        assert specs[2]["messages"][0]["content"][1]["type"] == "image_url"
        assert all(s["extras"] == ce.DISABLE_RADIX for s in specs)
        # the request body of every spec carries the extras (solo and concurrent share ce._body)
        assert all(ce._body(s)["extras"] == {"engine.disable_radix": "1"} for s in specs)
        # control: a spec list built without extras is caught by the same check
        assert any("extras" not in ce._body(s) for s in vc.build_specs(fx, "F", extras={}))


def test_server_argv_gets_mmproj_through_extra_argv_env():
    assert vc.server_env_extra("/m/mp.gguf") == "--mmproj /m/mp.gguf"
    old = os.environ.get("LAIATH_ME_EXTRA_ARGV")
    os.environ["LAIATH_ME_EXTRA_ARGV"] = vc.server_env_extra("/m/mp.gguf")
    try:
        srv = me_client.Server("laiath-api", "m.gguf", ["--max-ctx", "8192"], {}, SCRATCH / "unused")
        assert srv.argv[-2:] == ["--mmproj", "/m/mp.gguf"]
    finally:
        if old is None:
            os.environ.pop("LAIATH_ME_EXTRA_ARGV", None)
        else:
            os.environ["LAIATH_ME_EXTRA_ARGV"] = old
    assert "--mmproj" not in me_client.Server("laiath-api", "m.gguf", [], {}, SCRATCH / "unused").argv
