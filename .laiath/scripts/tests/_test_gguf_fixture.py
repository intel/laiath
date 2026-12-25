# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import capability_probe  # noqa: E402
from gguf_fixture import Typed, tokenizer_meta, write_gguf  # noqa: E402


def _rt(tmp_path, meta):
    p = write_gguf(tmp_path / "m.gguf", meta, ["token_embd.weight"])
    return capability_probe.read_gguf_info(p)[0]


def test_scalars_round_trip(tmp_path):
    m = _rt(tmp_path, {"a": Typed("i32", -7), "b": Typed("f32", 0.5), "c": Typed("u64", 2**40), "d": 5})
    assert m["a"] == -7 and m["b"] == 0.5 and m["c"] == 2**40 and m["d"] == 5


def test_typed_arrays_round_trip(tmp_path):
    m = _rt(tmp_path, {"a": Typed("i32", [-1, 2]), "b": Typed("u32", [9]), "c": [3]})
    assert m["a"] == [-1, 2] and m["b"] == [9] and m["c"] == [3]


def test_tokenizer_meta_round_trip(tmp_path):
    meta = tokenizer_meta(["a", "b", "c"], [1, 3, 3], 0, [1, 2], 2, None, True, False, "qwen2", "{{ x }}")
    m = _rt(tmp_path, meta)
    assert m["tokenizer.ggml.tokens"] == ["a", "b", "c"]
    assert m["tokenizer.ggml.token_type"] == [1, 3, 3]
    assert m["tokenizer.ggml.bos_token_id"] == 0
    assert m["tokenizer.ggml.eos_token_id"] == [1, 2]
    assert m["tokenizer.ggml.padding_token_id"] == 2
    assert "tokenizer.ggml.eot_token_id" not in m
    assert m["tokenizer.ggml.add_bos_token"] is True and m["tokenizer.ggml.add_eos_token"] is False
    assert m["tokenizer.ggml.pre"] == "qwen2" and m["tokenizer.chat_template"] == "{{ x }}"
