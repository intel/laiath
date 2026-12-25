#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline tests of me_linux_e2e (WP-V3 U1): row builders, log-derived echo lines, per-row verdicts on canned responses and
the PASS rule. Each verdict term is paired with a mutated input under which it must fail (positive control)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ME = HERE.parent
REPO = ME.parents[1]
sys.path.insert(0, str(ME))
import me_linux_e2e as le  # noqa: E402

SCRATCH = REPO / ".laiath" / "tmp" / "run"
MARKERS = ["<|end_message|>", "<|content_image|>"]


def _tmp():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=SCRATCH)


def _ok(text="Section 1", finish="stop", status=200):
    return {"status": status, "finish": finish, "text": text}


# ---------------------------------------------------------------- row builders

def test_wl07_prefix_fits_max_ctx():
    lo, hi = le.wl07_prefix_range(8192)
    assert (lo, hi) == (2048, 2111)
    # prefix + question + answer budget fit (the sized prefix is at most hi tokens, plus the answer budget)
    assert hi + 256 + le.MAX_TOKENS <= 8192
    assert le.wl07_prefix_range(4096)[1] < le.wl07_prefix_range(8192)[0]  # scales with max_ctx


def test_wl07_sessions_share_prefix_with_own_question():
    s = le.wl07_sessions("PREFIXTEXT", "n-1")
    assert len(s) == 4
    texts = [x["messages"][0]["content"] for x in s]
    assert all("PREFIXTEXT" in t for t in texts)
    assert len(set(texts)) == 4  # own question each
    assert s[0]["regex"] == "n\\-1"  # the nonce is escaped
    assert len(le.wl07_sessions("P", "n", limit=1)) == 1  # --limit caps the sessions


def test_wl07_document_holds_every_asked_section():
    # served prefix of V11 at max_ctx 8192 was 2060 tokens (about 8200 characters): the third section must be inside
    text = le.wl07_text(2048 * 4 + 400, "wl07-1")[:2048 * 4]
    assert le.wl07_missing_headings(text, le.SESSIONS) == []
    assert text.startswith("Document id wl07-1.\n## Section 1\n")
    # positive control: the old 5147-character sections leave the third section out of the same window
    old = le.rh.build_text(2048 * 4 + 400, "wl07-1")[:2048 * 4]
    assert le.wl07_missing_headings(old, le.SESSIONS) == [3]
    assert le.wl07_missing_headings("no headings", 2) == [1]  # only the questions asked count


def test_wl13_one_request_per_fixture():
    with _tmp() as d:
        d = Path(d)
        for n in ("img256", "img576"):
            (d / f"{n}.png").write_bytes(b"\x89PNG-" + n.encode())
        (d / "fixtures.json").write_text(json.dumps(
            [{"name": "img256", "prompt": "what colour?", "expect_regex": "red"},
             {"name": "img576", "prompt": "what shape?", "expect_regex": "(?i)circle"}]), encoding="utf-8")
        fx = le.me_client.read_fixture_table(d)
        assert [f["name"] for f in fx] == ["img256", "img576"]
        msgs = [le.wl13_messages(f) for f in fx]
        assert len(msgs) == 2
        part = msgs[0][0]["content"][1]
        assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")
        assert msgs[1][0]["content"][0] == {"type": "text", "text": "what shape?"}


def test_rows_and_limit_parsing():
    assert le.parse_rows("wl07,wl13") == ["wl07", "wl13"]
    assert le.parse_rows("wl13") == ["wl13"]
    for bad in ("wl01", "", "wl07,x"):
        try:
            le.parse_rows(bad)
        except Exception:  # argparse.ArgumentTypeError
            continue
        raise AssertionError(f"{bad!r} accepted")


def test_server_argv_max_concurrent_only_when_given():
    ns = type("N", (), dict(max_ctx="8192", pool_blocks="520", max_concurrent=None, mmproj="mp.gguf"))
    argv = le.server_argv(ns)
    assert "--max-concurrent" not in argv and argv[-2:] == ["--mmproj", "mp.gguf"]
    ns.max_concurrent = "4"
    argv = le.server_argv(ns)
    assert argv[argv.index("--max-concurrent") + 1] == "4" and "--pool-blocks" in argv


# ---------------------------------------------------------------- log-derived lines

def test_slots_line_from_canned_log():
    log = ["x", "2026 INFO INKLING2-SLOTS mc=4 kv_blocks=520 swa_slots=4 conv_slots=8 bytes=9 ceiling=9 fit=1"]
    assert le.slots_line(log) == "ME_LINUX_E2E slots mc=4 kv_blocks=520 fit=1"
    log0 = [log[1].replace("fit=1", "fit=0")]
    assert le.slots_line(log0).endswith("fit=0")  # control: fit is copied, not assumed
    assert le.slots_line(["nothing"]) == "ME_LINUX_E2E slots mc=none kv_blocks=none fit=0"


def test_wl07_echo_batch_max_from_step_lines():
    log = ["INKLING2-BATCH step n=2 x=1", "INKLING2-BATCH step n=4 x=1", "INKLING2-BATCH step n=3 x=1", "other n=9"]
    assert le.wl07_echo(4, None, log) == "ME_LINUX_E2E row=wl07 concurrent=4 max_concurrent=4 batch_max=4"
    assert le.wl07_echo(1, "2", log[:1]) == "ME_LINUX_E2E row=wl07 concurrent=1 max_concurrent=2 batch_max=2"
    assert le.wl07_echo(4, None, []).endswith("batch_max=0")


# ---------------------------------------------------------------- verdict

def test_judge_terms_each_fail_under_mutation():
    assert le.judge(_ok(), MARKERS, r"Section 1") is None
    assert "HTTP 500" in le.judge(_ok(status=500), MARKERS, "x")
    assert "finish_reason" in le.judge(_ok(finish="length"), MARKERS, "Section")
    assert "leaked control token" in le.judge(_ok(text="Section 1 <|end_message|>"), MARKERS, "Section")
    assert "n-gram" in le.judge(_ok(text="Section 1 " + "a b c d e f g h " * 5), MARKERS, "Section")
    assert "does not match" in le.judge(_ok(text="nothing"), MARKERS, "Section 1")


def test_row_verdict_all_or_nothing():
    good = [_ok("red"), _ok("circle")]
    assert le.row_verdict(good, MARKERS, ["red", "circle"]) == (True, "all requests ok")
    ok, why = le.row_verdict(good, MARKERS, ["red", "square"])
    assert not ok and why.startswith("request 1")
    assert le.row_verdict([], MARKERS, []) == (False, "no requests")


def test_pass_line_only_when_ok_equals_rows_and_positive():
    assert le.summary_lines({"wl07": True, "wl13": True}) == ["ME_LINUX_E2E rows=2 ok=2", "ME_LINUX_E2E PASS"]
    assert le.summary_lines({"wl07": True, "wl13": False}) == ["ME_LINUX_E2E rows=2 ok=1"]
    assert le.summary_lines({}) == ["ME_LINUX_E2E rows=0 ok=0"]
    assert le.row_line("wl07", True, "all requests ok") == "ME_LINUX_E2E row=wl07 ok=1 reason=all requests ok"
