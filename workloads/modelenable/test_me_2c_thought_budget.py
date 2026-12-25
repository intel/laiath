# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python tests of me_2c_e2e_thought_budget.py: fake http_json, fake filler words (no GPU, no gguf)."""
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import me_2c_e2e  # noqa: E402
import me_client  # noqa: E402
import me_2c_e2e_thought_budget as drv  # noqa: E402

WORDS = [f"w{chr(97 + i)}{chr(97 + j)}x" for i in range(26) for j in range(26)]
KEY_RE = re.compile(r"The secret passphrase is (\S+?)\.(?: |\n)")


def key_of(body):
    return KEY_RE.search(body["messages"][0]["content"]).group(1)


def install(monkeypatch, make, bodies=None):
    def fake(url, body=None):
        if bodies is not None:
            bodies.append(body)
        return 200, {"choices": [make(key_of(body))], "usage": {"prompt_tokens": 2100, "completion_tokens": 7}}
    monkeypatch.setattr(me_client, "http_json", fake)


def choice(content, reasoning="", finish="stop"):
    return lambda key: {"message": {"content": content(key) if callable(content) else content,
                                    "reasoning_content": reasoning}, "finish_reason": finish}


def run(ctx=2048, max_ctx=8192):
    return drv.case_continuation("http://fake", WORDS, ctx, max_ctx, [])


@pytest.mark.parametrize("name, make, ok, frag", [
    ("a", choice(lambda k: k), True, "-"),
    ("a2", choice(lambda k: f" {k}.\n"), True, "-"),
    ("b", choice("", finish="length"), False, "finish_reason=length"),
    ("b2", choice("", finish="length"), False, "answer_budget=2048"),
    ("c1", choice("no idea"), False, "is not exactly the key"),
    ("f", choice(lambda k: k, reasoning="x"), False, "reasoning returned with thinking off"),
    ("g", choice(lambda k: f"The secret passphrase is {k}. {k}"), False, "is not exactly the key"),
])
def test_continuation_table(monkeypatch, name, make, ok, frag):
    install(monkeypatch, make)
    res = run()
    assert len(res) == len(me_2c_e2e.DEPTHS)
    for r in res:
        assert r["ok"] is ok, (name, r["reason"])
        assert frag in r["reason"] or (ok and r["reason"] == "-")


def test_fill(monkeypatch):
    install(monkeypatch, choice(lambda k: k))
    assert run(65536, 65536)[0]["fill"] == 63232
    assert run(8192, 8192)[0]["fill"] == 5888
    assert run(2048, 8192)[0]["fill"] == 2048


def test_request_body(monkeypatch):
    bodies = []
    install(monkeypatch, choice(lambda k: k), bodies)
    run()
    assert bodies and all(b["max_tokens"] == 2048 and b["chat_template_kwargs"]["enable_thinking"] is False for b in bodies)


def test_main_installs_override(monkeypatch, capsys):
    seen = {}

    def stub(argv=None):
        seen["fn"] = me_2c_e2e.case_continuation
        seen["lp"] = me_2c_e2e.case_logprobs
        return 0

    monkeypatch.setattr(me_2c_e2e, "main", stub)
    monkeypatch.setattr(me_2c_e2e, "case_continuation", me_2c_e2e.case_continuation)
    monkeypatch.setattr(me_2c_e2e, "case_logprobs", me_2c_e2e.case_logprobs)
    monkeypatch.setattr(me_2c_e2e, "filler_words", me_2c_e2e.filler_words)
    assert drv.main([]) == 0
    assert seen["fn"] is drv.case_continuation
    assert seen["lp"] is drv.case_logprobs
    assert me_2c_e2e.filler_words is drv.bpe_single_token_words
    assert capsys.readouterr().out.splitlines()[0] == "ME_2C answer_tokens=2048 answer_rule=exact"


def test_bpe_single_token_words_drops_unreachable(monkeypatch, capsys):
    import me_manifest
    # 'Ġcat' is built by the merges, 'Ġwarthog' is a vocab entry the merges stop short of (V10 log, t270)
    merges = ["Ġ c", "a t", "Ġc at", "Ġ w", "a r", "Ġw ar", "t h", "th o"]
    seen = {}

    def fake_read(path):
        seen["keep"] = me_manifest.KEEP_ARRAYS
        return {"tokenizer.ggml.merges": merges}, []

    monkeypatch.setattr(me_manifest, "read_gguf", fake_read)
    monkeypatch.setattr(drv, "SHARED_FILLER_WORDS", lambda g, m: ["cat", "warthog"])
    keep = me_manifest.KEEP_ARRAYS
    assert drv.bpe_single_token_words("x.gguf", {}) == ["cat"]
    assert "tokenizer.ggml.merges" in seen["keep"] and me_manifest.KEEP_ARRAYS == keep
    assert drv.bpe_pieces("Ġwarthog", {tuple(m.split(" ")): i for i, m in enumerate(merges)}) == ["Ġwar", "tho", "g"]
    assert "ME_2C filler_bpe merges=8 words=2 single_token=1" in capsys.readouterr().out


def lp_entry(tok, top=5):
    return {"token": tok, "logprob": -0.1,
            "top_logprobs": [{"token": tok if i == 0 else f"{tok}{i}", "logprob": -0.1 - i} for i in range(top)]}


def lp_install(monkeypatch, content, toks, finish="stop", reasoning="", n=200, top=5, bodies=None):
    def fake(url, body=None):
        if bodies is not None:
            bodies.append(body)
        ch = {"message": {"content": content, "reasoning_content": reasoning}, "finish_reason": finish,
              "logprobs": {"content": [lp_entry(t, top) for t in toks]}}
        return 200, {"choices": [ch], "usage": {"completion_tokens": n}}
    monkeypatch.setattr(me_client, "http_json", fake)


TOKS = ["1", "\n", "2", "\n", "3"]


@pytest.mark.parametrize("name, kw, ok, frag", [
    ("a", {}, True, "-"),
    ("b", {"finish": "length", "toks": []}, False, "finish_reason=length"),
    ("b2", {"finish": "length", "toks": []}, False, "answer_budget=2048"),
    ("c", {"toks": []}, False, "no logprobs.content"),
    ("d", {"toks": TOKS + ["4"], "n": 5}, False, "logprob entries for 5 completion tokens"),
    ("e", {"top": 4}, False, "top_logprobs not 5"),
    ("f", {"toks": ["Hmm"] + TOKS}, False, "joined != content"),
    ("g", {"reasoning": "x"}, False, "reasoning returned with thinking off"),
    ("i", {"content": "", "toks": [""]}, False, "empty content"),
    ("j", {"toks": ["\n"] + TOKS}, False, "joined != content"),
])
def test_logprobs_table(monkeypatch, name, kw, ok, frag):
    kw = dict(kw)
    content = kw.pop("content", "1\n2\n3")
    toks = kw.pop("toks", TOKS)
    lp_install(monkeypatch, content, toks, **kw)
    r = drv.case_logprobs("http://fake", [])
    assert r["ok"] is ok, (name, r["reason"])
    assert frag in r["reason"] or (ok and r["reason"] == "-")


def test_logprobs_request_body(monkeypatch):
    bodies = []
    lp_install(monkeypatch, "1\n2\n3", TOKS, bodies=bodies)
    drv.case_logprobs("http://fake", [])
    b = bodies[0]
    assert b["max_tokens"] == 2048 and b["logprobs"] is True and b["top_logprobs"] == 5
    assert b["chat_template_kwargs"]["enable_thinking"] is False
    assert "enable_thinking" not in b
